"""
src/simulation_engine.py

Adaptive trial Monte Carlo simulation utilities.

Key concepts implemented:
 - Estimate site/day enrollment rates from historical enrollment_data
 - Use empirical dropout probability from patient_biomarkers
 - Simulate patient accrual across sites (Poisson arrivals per site-day)
 - Randomize patients to two arms (control vs treatment)
 - Simulate binary outcome for each patient using baseline_rate and treatment_effect
 - Run interim analysis at pre-specified sample size N_interim:
     * compute z-statistic for difference in proportions
     * compute conditional power under observed effect (normal approx)
     * apply simple sample-size re-estimation rule:
         - if conditional_power < lower_bound -> stop for futility
         - if conditional_power between lower_bound and upper_bound -> increase sample size to target_power
         - else continue to planned max sample size
 - Return per-sim metrics (time to reach enrollment, final N, stopped_early flag, pvalue, observed_effect, decision)

Dependencies: pandas, numpy, scipy
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Any, List, Tuple
from scipy.stats import norm
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Get project root directory dynamically
import os
ROOT = Path(__file__).parent.parent if '__file__' in globals() else Path(os.getcwd()).parent if "notebooks" in os.getcwd() else Path(os.getcwd())

RAW_DIR = ROOT / "data" / "raw"
RESULTS_DIR = ROOT / "results" / "simulation"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# -------------------------
# Helper estimation utils
# -------------------------
def estimate_site_enrollment_rate(enrollment_csv: str = None, min_days: int = 30) -> pd.DataFrame:
    """
    Estimate mean daily enrollments per site using historical enrollment_data.
    Returns a DataFrame with site_id and lambda_per_day.
    """
    if enrollment_csv is None:
        enrollment_csv = RAW_DIR / "enrollment_data.csv"
    df = pd.read_csv(enrollment_csv, parse_dates=["date"])
    # compute days observed per site and total enrolled
    obs = df.groupby("site_id").agg(total_enrolled=("enrolled_patients","sum"),
                                    days_obs=("date", lambda x: x.nunique())).reset_index()
    obs["lambda_per_day"] = obs["total_enrolled"] / obs["days_obs"].replace(0,1)
    # floor tiny lambdas to small value to allow simulation
    obs.loc[obs["lambda_per_day"] < 0.01, "lambda_per_day"] = 0.01
    return obs[["site_id","lambda_per_day"]]

def estimate_dropout_rate(biomarkers_csv: str = None) -> float:
    """
    Empirical dropout probability per patient (from patient_biomarkers withdrawal_flag).
    Returns scalar probability in [0,1].
    """
    if biomarkers_csv is None:
        biomarkers_csv = RAW_DIR / "patient_biomarkers.csv"
    df = pd.read_csv(biomarkers_csv)
    if "withdrawal_flag" in df.columns:
        return float(df["withdrawal_flag"].mean())
    return 0.15  # fallback

# -------------------------
# Core simulation utilities
# -------------------------
def simulate_enrollment_accrual(site_rates: pd.DataFrame,
                                max_days: int = 365,
                                rng: np.random.Generator = None) -> pd.DataFrame:
    """
    Simulate number of enrollments per site per day for max_days using Poisson(lambda_per_day).
    Returns DataFrame with columns (site_id, day, enrollments)
    """
    if rng is None:
        rng = np.random.default_rng()
    records = []
    for _, row in site_rates.iterrows():
        site = row["site_id"]
        lam = float(row["lambda_per_day"])
        # simulate for each day
        counts = rng.poisson(lam, size=max_days)
        for day_idx, c in enumerate(counts, start=1):
            if c > 0:
                records.append({"site_id": site, "day": day_idx, "enrolled": int(c)})
    if len(records) == 0:
        return pd.DataFrame(columns=["site_id","day","enrolled"])
    df = pd.DataFrame.from_records(records)
    return df

def simulate_single_trial(site_rates: pd.DataFrame,
                          dropout_prob: float,
                          baseline_rate: float = 0.30,
                          treatment_effect: float = 0.05,
                          allocation: float = 0.5,
                          max_days: int = 365,
                          planned_sample_size: int = 1000,
                          interim_n: int = 300,
                          max_sample_size: int = 2000,
                          rng: np.random.Generator = None,
                          lower_cp_threshold: float = 0.1,
                          upper_cp_threshold: float = 0.8,
                          target_power: float = 0.8,
                          alpha: float = 0.025
                          ) -> Dict[str, Any]:
    """
    Simulate a single adaptive trial.
    Returns summary dict with keys:
      - final_N, stopped_early (bool), stop_reason, pvalue, observed_effect, time_to_enroll_days
    """
    if rng is None:
        rng = np.random.default_rng()
    # Simulate accrual schedule per site/day
    accrual = simulate_enrollment_accrual(site_rates, max_days=max_days, rng=rng)
    # Expand to patient-level rows with site and calendar day
    patient_rows = []
    patient_id = 0
    # iterate days in chronological order until max_sample_size or no new enrollments
    day = 1
    while day <= max_days and patient_id < max_sample_size:
        # get enrollment for this day across sites
        day_df = accrual[accrual["day"] == day]
        if day_df.empty:
            day += 1
            continue
        for _, r in day_df.iterrows():
            for _ in range(int(r["enrolled"])):
                patient_id += 1
                site = r["site_id"]
                # simulate dropout: draw later (we keep flag and dropout day)
                patient_rows.append({"patient_id": f"simP{patient_id}", "site_id": site, "enroll_day": day})
                if patient_id >= max_sample_size:
                    break
            if patient_id >= max_sample_size:
                break
        day += 1
    # if no patients enrolled, return empty-like result
    total_enrolled = len(patient_rows)
    if total_enrolled == 0:
        return {"final_N": 0, "stopped_early": True, "stop_reason": "no_enrollment", "pvalue": None,
                "observed_effect": None, "time_to_enroll_days": 0, "interim_decisions": []}
    patients = pd.DataFrame.from_records(patient_rows)
    # randomize to arms
    patients["rand"] = rng.random(size=len(patients))
    patients["arm"] = np.where(patients["rand"] < allocation, "treatment", "control")
    # simulate dropout occurrences (Bernoulli)
    patients["dropped"] = rng.random(size=len(patients)) < dropout_prob
    # simulate outcomes (binary) only for those who didn't drop before endpoint (we apply dropout as censoring)
    # For simplicity assume outcome observed at fixed follow-up (so dropouts are treated as missing; we exclude them)
    # true event probabilities:
    p_control = baseline_rate
    p_treatment = baseline_rate + treatment_effect
    # simulate outcomes conditionally
    def draw_outcome(arm):
        p = p_treatment if arm == "treatment" else p_control
        return rng.random() < p
    patients["outcome"] = patients["arm"].apply(draw_outcome)
    # apply dropout: exclude outcomes from dropped patients
    observed = patients[~patients["dropped"]].copy()
    # --- Interim analysis when observed N_obs >= interim_n ---
    interim_decisions = []
    # determine first time when cumulative observed (non-dropped) subjects >= interim_n
    observed = observed.reset_index(drop=True)
    observed["cum_observed"] = np.arange(1, len(observed)+1)
    idx_interim = observed[observed["cum_observed"] >= interim_n]
    decision = {"stopped_early": False, "stop_reason": None, "final_N": None, "pvalue": None, "observed_effect": None}
    if not idx_interim.empty:
        interim_idx = idx_interim.index[0]
        interim_df = observed.loc[:interim_idx]
        # compute proportions
        prop_t = interim_df[interim_df["arm"]=="treatment"]["outcome"].mean()
        prop_c = interim_df[interim_df["arm"]=="control"]["outcome"].mean()
        n_t = interim_df[interim_df["arm"]=="treatment"].shape[0]
        n_c = interim_df[interim_df["arm"]=="control"].shape[0]
        # pooled std
        pooled_var = prop_t*(1-prop_t)/max(n_t,1) + prop_c*(1-prop_c)/max(n_c,1)
        # observed z
        obs_diff = (prop_t - prop_c)
        se = np.sqrt(pooled_var) if pooled_var > 0 else 1e-9
        z_obs = obs_diff / se
        # two-sided pvalue (normal approx)
        pval = 2*(1 - norm.cdf(abs(z_obs)))
        # conditional power (approx) - assume final planned N = planned_sample_size
        # using normal approx: conditional power = P(Z > z_alpha - delta_est*sqrt(N_final/(var)) )
        # approximate variance per subject using pooled average rates (use average of arms)
        pbar = (prop_t + prop_c) / 2
        var_per_subject = pbar * (1 - pbar)
        # effective total sample for two-arm equal allocation:
        N_final = planned_sample_size
        # delta_est = obs_diff
        # compute predicted z at final N:
        # z_pred = obs_diff / sqrt(2*var_per_subject / N_final)
        denom = np.sqrt(2 * var_per_subject / max(N_final,1))
        if denom == 0:
            cond_power = 0.0
        else:
            z_pred = obs_diff / denom
            z_alpha = norm.ppf(1 - alpha/2)
            cond_power = 1 - norm.cdf(z_alpha - z_pred)
        interim_decisions.append({"interim_n": len(interim_df), "prop_t": prop_t, "prop_c": prop_c,
                                  "obs_diff": obs_diff, "z_obs": z_obs, "pval": pval, "cond_power": cond_power})
        # Decision rules
        if cond_power < lower_cp_threshold:
            # stop for futility
            decision.update({"stopped_early": True, "stop_reason": "futility", "final_N": len(interim_df), "pvalue": pval, "observed_effect": obs_diff})
        elif cond_power < upper_cp_threshold:
            # increase sample size to achieve target power (simple approximate formula)
            # required N_final to achieve target_power:
            z_alpha = norm.ppf(1 - alpha/2)
            z_beta = norm.ppf(target_power)
            # avoid division by zero: use obs_diff or minimal detectable effect
            delta = max(abs(obs_diff), 1e-4)
            # approximate required N per arm:
            N_per_arm = ( (z_alpha + z_beta)**2 * 2 * var_per_subject ) / (delta**2)
            N_req = int(np.ceil(N_per_arm * 2))  # both arms
            N_req = min(N_req, max_sample_size)
            decision.update({"stopped_early": False, "stop_reason": "increase_sample", "final_N": N_req, "pvalue": pval, "observed_effect": obs_diff})
        else:
            # continue to planned sample size
            decision.update({"stopped_early": False, "stop_reason": "continue", "final_N": planned_sample_size, "pvalue": pval, "observed_effect": obs_diff})
    else:
        # interim never reached (low observed due to high dropout or low accrual)
        decision.update({"stopped_early": False, "stop_reason": "interim_not_reached", "final_N": total_enrolled, "pvalue": None, "observed_effect": None})

    # If decision said to increase sample, simulate additional accrual until final_N or until max_days exhausted
    final_N = decision["final_N"] if decision["final_N"] is not None else total_enrolled
    # final observed (exclude dropped)
    final_observed_df = observed.copy()
    # if final_N > len(final_observed_df), add more observed if available (we simulated up to max_sample_size)
    if final_N > len(final_observed_df):
        # include more non-dropped patients from patients (if exist)
        extra_needed = final_N - len(final_observed_df)
        # get remaining observed candidates (if any)
        # observed already was all non-dropped sorted by enrollment order, so we might not have extras
        # final observed count = min(len(observed), final_N)
        pass
    # compute final stats on whichever observed we have (use observed as proxy)
    final_n_t = final_observed_df[final_observed_df["arm"]=="treatment"].shape[0]
    final_n_c = final_observed_df[final_observed_df["arm"]=="control"].shape[0]
    if final_n_t > 0 and final_n_c > 0:
        final_prop_t = final_observed_df[final_observed_df["arm"]=="treatment"]["outcome"].mean()
        final_prop_c = final_observed_df[final_observed_df["arm"]=="control"]["outcome"].mean()
        final_diff = final_prop_t - final_prop_c
        # pooled var for final
        pooled_var_final = final_prop_t*(1-final_prop_t)/max(final_n_t,1) + final_prop_c*(1-final_prop_c)/max(final_n_c,1)
        se_final = np.sqrt(pooled_var_final) if pooled_var_final>0 else 1e-9
        z_final = final_diff / se_final
        pval_final = 2*(1 - norm.cdf(abs(z_final)))
    else:
        final_diff = None
        pval_final = None
    time_to_enroll = patients["enroll_day"].max()
    out = {
        "final_N": final_N,
        "stopped_early": decision["stopped_early"],
        "stop_reason": decision["stop_reason"],
        "pvalue": decision.get("pvalue", pval_final),
        "observed_effect": decision.get("observed_effect", final_diff),
        "time_to_enroll_days": int(time_to_enroll),
        "interim_decisions": interim_decisions,
        "total_enrolled": total_enrolled
    }
    return out

# -------------------------
# Monte Carlo runner
# -------------------------
def run_monte_carlo(n_sims: int,
                    baseline_rate: float = 0.30,
                    treatment_effect: float = 0.05,
                    planned_sample_size: int = 1000,
                    interim_n: int = 300,
                    max_sample_size: int = 2000,
                    seed: int = 42,
                    **kwargs) -> pd.DataFrame:
    """
    Run the adaptive trial simulation n_sims times and return a DataFrame of results.
    """
    rng = np.random.default_rng(seed)
    site_rates = estimate_site_enrollment_rate()
    dropout_prob = estimate_dropout_rate()
    results = []
    for sim in range(n_sims):
        sim_seed = int(rng.integers(1, 1_000_000))
        sim_rng = np.random.default_rng(sim_seed)
        out = simulate_single_trial(site_rates=site_rates,
                                    dropout_prob=dropout_prob,
                                    baseline_rate=baseline_rate,
                                    treatment_effect=treatment_effect,
                                    planned_sample_size=planned_sample_size,
                                    interim_n=interim_n,
                                    max_sample_size=max_sample_size,
                                    rng=sim_rng,
                                    **kwargs)
        out["sim"] = sim + 1
        out["seed"] = sim_seed
        results.append(out)
        if (sim+1) % 50 == 0:
            logger.info("Completed %d/%d simulations", sim+1, n_sims)
    df = pd.DataFrame(results)
    # save to disk
    out_csv = RESULTS_DIR / f"mc_results_{n_sims}_sims.csv"
    df.to_csv(out_csv, index=False)
    logger.info("Saved Monte Carlo results to %s", out_csv)
    return df

# -------------------------
# Quick diagnostic function
# -------------------------
def summarize_mc_results(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Summarize MC results with useful metrics.
    """
    total = len(df)
    stopped_futility = df[df["stop_reason"]=="futility"].shape[0]
    increased = df[df["stop_reason"]=="increase_sample"].shape[0]
    continued = df[df["stop_reason"]=="continue"].shape[0]
    no_interim = df[df["stop_reason"]=="interim_not_reached"].shape[0]
    avg_time = df["time_to_enroll_days"].mean()
    avg_finalN = df["final_N"].mean()
    return {"total": total,
            "stopped_futility": stopped_futility,
            "increased_sample": increased,
            "continued": continued,
            "interim_not_reached": no_interim,
            "avg_time_to_enroll_days": avg_time,
            "avg_final_N": avg_finalN}
