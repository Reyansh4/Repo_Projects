"""
src/biomarker_analysis.py

Biomarker analysis utilities:
 - Exploratory summaries (distributions, group differences)
 - Longitudinal plotting (if repeated measures: requires 'timepoint' or 'visit_day' column)
 - Mixed-effects model for longitudinal biomarker trends (statsmodels MixedLM)
 - Kaplan-Meier & CoxPH survival analysis linking biomarker (baseline or time-varying) to event (withdrawal)
 - Save plots and model summaries to results/

Inputs expected (from data/raw/):
 - patient_biomarkers.csv with columns:
     patient_id, trial_id, age, gender, biomarker_A, biomarker_B, treatment_arm,
     response_score, withdrawal_flag, withdrawal_days
   Optionally (for longitudinal): visit_day or timepoint and repeated biomarker columns (or biomarker_value & biomarker_type)

Outputs:
 - results/figures/*.png
 - results/metrics/cox_summary.csv, mixedlm_summary.txt, biomarker_group_summary.csv
"""

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import logging
from lifelines import KaplanMeierFitter, CoxPHFitter

# mixed effects
try:
    import statsmodels.formula.api as smf
    from statsmodels.regression.mixed_linear_model import MixedLM
    STATS_MODELS_AVAILABLE = True
except Exception:
    STATS_MODELS_AVAILABLE = False

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Get project root directory dynamically
import os
ROOT = Path(__file__).parent.parent if '__file__' in globals() else Path(os.getcwd()).parent if "notebooks" in os.getcwd() else Path(os.getcwd())

RAW_DIR = ROOT / "data" / "raw"
RESULTS_FIG = ROOT / "results" / "figures"
RESULTS_METRICS = ROOT / "results" / "metrics"
RESULTS_FIG.mkdir(parents=True, exist_ok=True)
RESULTS_METRICS.mkdir(parents=True, exist_ok=True)


# -------------------------
# Loading & basic preprocessing
# -------------------------
def load_biomarker_data(path: str = None) -> pd.DataFrame:
    if path is None:
        path = RAW_DIR / "patient_biomarkers.csv"
    
    # Convert to Path object if it's a string
    if isinstance(path, str):
        path = Path(path)
    
    logger.info(f"Loading biomarker data from: {path}")
    logger.info(f"File exists: {path.exists()}")
    
    if not path.exists():
        logger.error(f"Biomarker data file not found at: {path}")
        logger.info(f"Project root: {ROOT}")
        logger.info(f"Available files in {RAW_DIR}: {list(RAW_DIR.glob('*.csv')) if RAW_DIR.exists() else 'Directory not found'}")
        raise FileNotFoundError(f"Biomarker data file not found at: {path}")
    
    df = pd.read_csv(path)
    # Harmonize column names
    df.columns = [c.strip() for c in df.columns]
    # Ensure expected columns exist
    for c in ["patient_id", "treatment_arm", "withdrawal_flag", "withdrawal_days"]:
        if c not in df.columns:
            logger.warning("Expected column '%s' not found in biomarker data.", c)
    return df


def baseline_biomarker_summary(df: pd.DataFrame, biomarker_cols: list = None) -> pd.DataFrame:
    """
    Summary stats for specified biomarker columns (by treatment arm).
    """
    if biomarker_cols is None:
        # autodetect numeric biomarker-like columns
        candidate = [c for c in df.columns if c.lower().startswith("biomarker") or c.lower().startswith("response")]
        biomarker_cols = candidate if candidate else ["biomarker_A", "biomarker_B", "response_score"]
    # compute groupwise summaries
    summary = []
    for b in biomarker_cols:
        if b not in df.columns:
            continue
        grp = df.groupby("treatment_arm")[b].agg(["count", "mean", "std", "median", "min", "max"]).reset_index()
        grp["biomarker"] = b
        summary.append(grp)
    if len(summary) == 0:
        return pd.DataFrame()
    out = pd.concat(summary).reset_index(drop=True)
    out = out[["biomarker", "treatment_arm", "count", "mean", "std", "median", "min", "max"]]
    out.to_csv(RESULTS_METRICS / "biomarker_group_summary.csv", index=False)
    logger.info("Saved biomarker group summary to %s", RESULTS_METRICS / "biomarker_group_summary.csv")
    return out


# -------------------------
# Exploratory plots
# -------------------------
def plot_biomarker_distributions(df: pd.DataFrame, biomarker: str = "biomarker_A", hue: str = "treatment_arm"):
    """
    Violin + boxplot of biomarker by treatment arm.
    Saves PNG to results/figures.
    """
    if biomarker not in df.columns:
        logger.warning("%s not found in dataframe columns.", biomarker)
        return None
    plt.figure(figsize=(8,5))
    sns.violinplot(data=df, x=hue, y=biomarker, inner=None, cut=0)
    sns.boxplot(data=df, x=hue, y=biomarker, width=0.12, showcaps=True, boxprops={'zorder':2,'facecolor':'white'})
    plt.title(f"{biomarker} distribution by {hue}")
    out = RESULTS_FIG / f"{biomarker}_by_{hue}_violin.png"
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()
    logger.info("Saved distribution plot to %s", out)
    return out


# -------------------------
# Longitudinal plotting & mixed effects
# -------------------------
def detect_longitudinal_structure(df: pd.DataFrame) -> bool:
    """
    Returns True if the data appears longitudinal (has a timepoint column like 'visit_day' or 'timepoint').
    """
    time_cols = [c for c in df.columns if c.lower() in ("visit_day", "visit", "timepoint", "day", "day_since_enroll")]
    return len(time_cols) > 0


def plot_longitudinal_biomarker(df: pd.DataFrame, biomarker_col: str = "biomarker_A", time_col: str = "visit_day", group_col: str = "treatment_arm", sample_n_patients: int = 50):
    """
    Plot individual trajectories (sample) and mean trend by treatment arm.
    """
    if biomarker_col not in df.columns:
        logger.warning("%s not in data", biomarker_col)
        return None
    if time_col not in df.columns:
        logger.warning("No time column '%s' found for longitudinal plot.", time_col)
        return None
    plt.figure(figsize=(10,6))
    # sample patients
    patient_ids = df["patient_id"].unique()
    if len(patient_ids) > sample_n_patients:
        sampled = np.random.choice(patient_ids, sample_n_patients, replace=False)
    else:
        sampled = patient_ids
    sub = df[df["patient_id"].isin(sampled)].copy()
    # plot spaghetti
    for pid, grp in sub.groupby("patient_id"):
        plt.plot(grp[time_col], grp[biomarker_col], color="gray", alpha=0.4, linewidth=0.8)
    # plot mean trends by group
    mean_trends = df.groupby([group_col, time_col])[biomarker_col].mean().reset_index()
    sns.lineplot(data=mean_trends, x=time_col, y=biomarker_col, hue=group_col, linewidth=2.5)
    plt.title(f"Longitudinal trajectories of {biomarker_col} (sampled patients)")
    plt.xlabel(time_col)
    plt.ylabel(biomarker_col)
    out = RESULTS_FIG / f"{biomarker_col}_longitudinal_{time_col}.png"
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()
    logger.info("Saved longitudinal plot to %s", out)
    return out


def fit_mixed_effects_model(df: pd.DataFrame, biomarker_col: str = "biomarker_A", time_col: str = "visit_day", group_col: str = "treatment_arm"):
    """
    Fit a linear mixed effects model:
      biomarker ~ time + treatment_arm + time:treatment_arm + (1 + time | patient_id)
    Requires statsmodels to be installed.
    Saves summary text to results/metrics/mixedlm_summary.txt
    """
    if not STATS_MODELS_AVAILABLE:
        logger.warning("statsmodels not available. Skipping MixedLM.")
        return None
    if biomarker_col not in df.columns or time_col not in df.columns:
        logger.warning("Required columns for MixedLM not present.")
        return None
    # prepare dataframe: drop NA
    mod_df = df[[ "patient_id", time_col, biomarker_col, group_col]].dropna().copy()
    # ensure numeric time
    mod_df[time_col] = pd.to_numeric(mod_df[time_col], errors="coerce")
    mod_df = mod_df.dropna(subset=[time_col, biomarker_col])
    # formula using patsy-like syntax via statsmodels.formula.api
    # create categorical if needed
    mod_df[group_col] = mod_df[group_col].astype("category")
    formula = f"{biomarker_col} ~ {time_col} * C({group_col})"
    try:
        md = smf.mixedlm(formula, mod_df, groups=mod_df["patient_id"], re_formula="~" + time_col)
        mdf = md.fit(reml=False, method="lbfgs", maxiter=200)
        summary_text = mdf.summary().as_text()
        with open(RESULTS_METRICS / "mixedlm_summary.txt", "w") as f:
            f.write(summary_text)
        logger.info("Saved MixedLM summary to %s", RESULTS_METRICS / "mixedlm_summary.txt")
        return mdf
    except Exception as e:
        logger.exception("MixedLM failed: %s", e)
        return None


# -------------------------
# Survival analysis linking biomarker to withdrawal or event
# -------------------------
def kaplan_meier_by_biomarker_quantile(df: pd.DataFrame, biomarker_col: str = "biomarker_A", event_col: str = "withdrawal_flag", duration_col: str = "withdrawal_days", q: int = 4):
    """
    Stratify patients by biomarker quantiles and plot KM curves.
    Saves PNG and returns kmf objects.
    """
    if biomarker_col not in df.columns or event_col not in df.columns or duration_col not in df.columns:
        logger.warning("Required columns missing for Kaplan-Meier.")
        return None
    df2 = df[[ "patient_id", biomarker_col, event_col, duration_col, "treatment_arm" ]].dropna().copy()
    df2["quantile"] = pd.qcut(df2[biomarker_col], q=q, labels=[f"Q{i+1}" for i in range(q)])
    kmf = KaplanMeierFitter()
    plt.figure(figsize=(8,6))
    for qlab in sorted(df2["quantile"].unique()):
        sub = df2[df2["quantile"] == qlab]
        kmf.fit(sub[duration_col], event_observed=sub[event_col], label=str(qlab))
        kmf.plot_survival_function(ci_show=True)
    plt.title(f"Kaplan-Meier by {biomarker_col} quantiles")
    plt.xlabel("Days")
    plt.ylabel("Survival probability (not withdrawn)")
    out = RESULTS_FIG / f"km_by_{biomarker_col}_quantiles.png"
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()
    logger.info("Saved KM figure to %s", out)
    return out


def fit_coxph_with_biomarkers(df: pd.DataFrame, biomarker_cols: list = None, duration_col: str = "withdrawal_days", event_col: str = "withdrawal_flag", covariates: list = None):
    """
    Fit a CoxPH model using biomarker columns + optional covariates (age, gender, treatment_arm).
    Saves summary CSV to results/metrics/cox_summary.csv
    """
    if biomarker_cols is None:
        biomarker_cols = [c for c in df.columns if c.lower().startswith("biomarker") or c.lower().startswith("response")]
    # required columns present?
    required = [duration_col, event_col] + biomarker_cols
    if not all([c in df.columns for c in required]):
        logger.warning("Missing required columns for CoxPH. Required subset: %s", required)
        # try to proceed with intersection
        biomarker_cols = [c for c in biomarker_cols if c in df.columns]
    cox_df = df[[duration_col, event_col] + biomarker_cols].dropna().copy()
    
    # Handle categorical covariates by encoding them
    if covariates:
        for c in covariates:
            if c in df.columns:
                cox_df[c] = df[c]
                # Check if column is categorical (string/object type)
                if cox_df[c].dtype == 'object' or cox_df[c].dtype.name == 'category':
                    logger.info(f"Encoding categorical variable '{c}' for CoxPH model")
                    # Use pandas get_dummies for one-hot encoding
                    encoded = pd.get_dummies(cox_df[c], prefix=c, drop_first=True)
                    # Drop original categorical column and add encoded ones
                    cox_df = cox_df.drop(columns=[c])
                    cox_df = pd.concat([cox_df, encoded], axis=1)
                    logger.info(f"Encoded '{c}' into columns: {list(encoded.columns)}")
    
    # Ensure all columns are numeric
    non_numeric_cols = cox_df.select_dtypes(exclude=[np.number]).columns.tolist()
    if non_numeric_cols:
        logger.warning(f"Non-numeric columns found: {non_numeric_cols}. Attempting to convert...")
        for col in non_numeric_cols:
            try:
                cox_df[col] = pd.to_numeric(cox_df[col], errors='coerce')
            except Exception as e:
                logger.warning(f"Could not convert column '{col}' to numeric: {e}")
                cox_df = cox_df.drop(columns=[col])
    
    logger.info(f"CoxPH model will use columns: {list(cox_df.columns)}")
    
    # lifelines CoxPH
    try:
        cph = CoxPHFitter()
        cph.fit(cox_df, duration_col=duration_col, event_col=event_col)
        # save summary
        summary = cph.summary.reset_index().rename(columns={"index":"covariate"})
        summary.to_csv(RESULTS_METRICS / "cox_summary.csv", index=False)
        # also save text
        with open(RESULTS_METRICS / "cox_summary.txt", "w") as f:
            f.write(str(cph.summary))
        logger.info("Saved CoxPH summary to %s", RESULTS_METRICS / "cox_summary.csv")
        return cph
    except Exception as e:
        logger.exception("CoxPH fitting failed: %s", e)
        return None


# -------------------------
# Convenience pipeline
# -------------------------
def run_biomarker_analysis_pipeline(biomarker_path: str = None):
    df = load_biomarker_data(biomarker_path)
    # Baseline summary
    baseline_biomarker_summary(df)
    # Distribution plots for common biomarkers found
    candidate = [c for c in df.columns if c.lower().startswith("biomarker") or c.lower().startswith("response")]
    for b in candidate:
        plot_biomarker_distributions(df, biomarker=b)
    # Longitudinal & mixed model if timepoint exists
    time_cols = [c for c in df.columns if c.lower() in ("visit_day","visit","timepoint","day_since_enroll","day")]
    if len(time_cols) > 0:
        # choose first matched time col
        time_col = time_cols[0]
        # if biomarker stored in long format (biomarker_type/value), handle separately
        if "biomarker_value" in df.columns and "biomarker_type" in df.columns:
            # aggregate pivot etc. (not implemented here)
            pass
        # attempt longitudinal plots for each biomarker column
        for b in candidate:
            if time_col in df.columns:
                try:
                    plot_longitudinal_biomarker(df, biomarker_col=b, time_col=time_col)
                except Exception as e:
                    logger.debug("Longitudinal plot failed for %s: %s", b, e)
        # mixed effects
        if STATS_MODELS_AVAILABLE:
            fit_mixed_effects_model(df, biomarker_col=candidate[0] if candidate else "biomarker_A", time_col=time_col)
    # Survival analysis
    kaplan_meier_by_biomarker_quantile(df, biomarker_col=candidate[0] if candidate else "biomarker_A")
    fit_coxph_with_biomarkers(df, biomarker_cols=candidate, covariates=["age", "gender", "treatment_arm"])
    return True
