"""
src/regulatory_automation.py

Regulatory automation utilities:
 - Map raw clinical datasets to CDISC-like SDTM domains: DM, AE, LB, VS (basic)
 - Derive ADaM-like analysis datasets: ADSL (subject-level), ADAE (analysis AE), ADLB (analysis labs)
 - Simple de-identification (remove/transform direct PHI)
 - Basic validation checks (required variables, uniqueness, missingness)
 - Export CSVs (submission-like) and data dictionary.

Notes:
 - This is a lightweight Python implementation to create submission-like files for demonstration.
 - It is NOT a replacement for full CDISC toolkits; consider using SAS with CDISC macros or OpenCDISC for production.
"""

from pathlib import Path
import pandas as pd
import numpy as np
import hashlib
import json
import logging
from typing import Dict, List

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Get project root directory dynamically
import os
ROOT = Path(__file__).parent.parent if '__file__' in globals() else Path(os.getcwd()).parent if "notebooks" in os.getcwd() else Path(os.getcwd())

RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
RESULTS_REG = ROOT / "results" / "regulatory"
RESULTS_REG.mkdir(parents=True, exist_ok=True)

# ---------------------------------------
# Utility helpers
# ---------------------------------------
def hash_id(value: str, salt: str = "site_salt", length: int = 12) -> str:
    """Deterministic hashed id for de-identification (hex truncated)."""
    if pd.isna(value):
        return ""
    h = hashlib.sha256(f"{value}_{salt}".encode("utf-8")).hexdigest()
    return h[:length]

def deidentify_df(df: pd.DataFrame, id_cols: List[str] = None, drop_cols: List[str] = None, hash_salt: str = "salt"):
    """
    De-identify dataframe:
      - Hash specified id_cols (e.g., patient_id, site_id)
      - Drop direct PHI columns listed in drop_cols
    Returns new df and mapping dict (original -> hashed) for traceability stored locally.
    """
    df = df.copy()
    id_cols = id_cols or []
    drop_cols = drop_cols or []
    mapping = {}
    for c in id_cols:
        if c in df.columns:
            mapping[c] = {}
            df[c + "_orig"] = df[c].astype(str).fillna("")
            df[c] = df[c].astype(str).fillna("").apply(lambda x: hash_id(x, salt=hash_salt))
            # store small mapping for reproducibility (do NOT commit mapping containing PHI)
            unique_vals = df[c + "_orig"].unique()
            for v in unique_vals[:1000]:
                mapping[c][str(v)] = hash_id(str(v), salt=hash_salt)
            # optionally drop original
            df.drop(columns=[c + "_orig"], inplace=True)
    # Drop columns flagged as PHI
    for c in drop_cols:
        if c in df.columns:
            df.drop(columns=[c], inplace=True)
    return df, mapping

def ensure_cols(df: pd.DataFrame, cols_with_defaults: Dict[str, object]):
    """Ensure columns exist; if missing, create with default."""
    df = df.copy()
    for c, default in cols_with_defaults.items():
        if c not in df.columns:
            df[c] = default
    return df

# ---------------------------------------
# SDTM-like domain creators (lightweight)
# ---------------------------------------
def create_dm_domain(subject_df: pd.DataFrame, study_id: str = "STUDY1", subject_id_col: str = "patient_id"):
    """
    Create a CDISC-like DM (Demographics) domain.
    Minimal variables: STUDYID, USUBJID, SUBJID, AGE, SEX, RACE (if available), ARM, ARMCD
    """
    df = subject_df.copy()
    df = ensure_cols(df, {
        "age": np.nan, "gender": np.nan, "treatment_arm": np.nan
    })
    # create IDs
    df["STUDYID"] = study_id
    # USUBJID: stable study-specific unique subject identifier
    df["USUBJID"] = df[subject_id_col].astype(str)
    df["SUBJID"] = df[subject_id_col].astype(str)
    df["AGE"] = df["age"].astype(float).round(0)
    df["SEX"] = df["gender"].replace({"Male":"M","Female":"F"}).fillna("U")
    df["ARM"] = df["treatment_arm"].fillna("UNASSIGNED")
    # short arm code
    df["ARMCD"] = df["ARM"].str.replace(r"\s+","_").str.upper().str[:8]
    dm = df[["STUDYID","USUBJID","SUBJID","AGE","SEX","ARM","ARMCD"]].drop_duplicates().reset_index(drop=True)
    dm.to_csv(RESULTS_REG / "DM.csv", index=False)
    logger.info("Created DM domain with %d rows", len(dm))
    return dm

def create_ae_domain(adverse_events_df: pd.DataFrame, subject_id_col: str = "patient_id"):
    """
    Create a CDISC-like AE domain from adverse events input.
    Minimal variables: STUDYID, USUBJID, AETERM, AEBODSYS (if available), AESEV, AEOUT, AESTDTC (onset)
    """
    df = adverse_events_df.copy()
    df = ensure_cols(df, {
        "event_type": np.nan, "severity_grade": np.nan, "onset_day": np.nan, "resolved_day": np.nan, "serious_flag": 0
    })
    df["STUDYID"] = "STUDY1"
    df["USUBJID"] = df[subject_id_col].astype(str)
    # map fields
    df["AETERM"] = df["event_type"]
    df["AESEV"] = df["severity_grade"].apply(lambda x: {1:"MILD",2:"MILD",3:"MODERATE",4:"SEVERE",5:"SEVERE"}.get(x, "UNKW"))
    df["AESTDTC"] = pd.to_datetime("2020-01-01") + pd.to_timedelta(df["onset_day"].fillna(0).astype(int), unit="D")
    df["AEENDTC"] = pd.to_datetime("2020-01-01") + pd.to_timedelta(df["resolved_day"].fillna(0).astype(int), unit="D")
    df["AESER"] = df["serious_flag"].apply(lambda x: "Y" if int(x)==1 else "N")
    ae = df[["STUDYID","USUBJID","AETERM","AESEV","AESTDTC","AEENDTC","AESER"]].reset_index(drop=True)
    ae.to_csv(RESULTS_REG / "AE.csv", index=False)
    logger.info("Created AE domain with %d records", len(ae))
    return ae

def create_lb_domain(biomarker_df: pd.DataFrame, subject_id_col: str = "patient_id"):
    """
    Create a CDISC-like LB (Laboratory) domain from biomarker-like data.
    Expect columns: biomarker_A, biomarker_B or long format biomarker_type/biomarker_value
    Minimal variables: STUDYID, USUBJID, LBTEST, LBORRES, LBDTC
    """
    df = biomarker_df.copy()
    # if data is wide (biomarker_A, biomarker_B), melt to long format
    biomarker_cols = [c for c in df.columns if c.lower().startswith("biomarker")]
    if len(biomarker_cols) >= 1:
        long = df.melt(id_vars=[subject_id_col], value_vars=biomarker_cols,
                       var_name="LBTEST", value_name="LBORRES")
        long["STUDYID"] = "STUDY1"
        long["USUBJID"] = long[subject_id_col].astype(str)
        long["LBDTC"] = pd.to_datetime("2020-01-01")  # placeholder if no date available
        lb = long[["STUDYID","USUBJID","LBTEST","LBORRES","LBDTC"]].dropna(subset=["LBORRES"]).reset_index(drop=True)
        lb.to_csv(RESULTS_REG / "LB.csv", index=False)
        logger.info("Created LB domain (wide->long) with %d records", len(lb))
        return lb
    # if already long format with columns biomarker_type/biomarker_value:
    if "biomarker_type" in df.columns and "biomarker_value" in df.columns:
        df2 = df.rename(columns={"biomarker_type":"LBTEST","biomarker_value":"LBORRES"})
        df2["STUDYID"]="STUDY1"
        df2["USUBJID"] = df2[subject_id_col].astype(str)
        df2["LBDTC"] = pd.to_datetime("2020-01-01")
        lb = df2[["STUDYID","USUBJID","LBTEST","LBORRES","LBDTC"]].reset_index(drop=True)
        lb.to_csv(RESULTS_REG / "LB.csv", index=False)
        logger.info("Created LB domain (long) with %d records", len(lb))
        return lb
    # no biomarker columns
    logger.warning("No biomarker columns found to create LB domain")
    return pd.DataFrame()

def create_vs_domain(vitals_df: pd.DataFrame, subject_id_col: str = "patient_id"):
    """
    Create a basic VS (vital signs) domain if vital columns exist (not likely in our mock).
    Search for columns like 'systolic', 'diastolic', 'heart_rate', 'weight', 'height'
    """
    df = vitals_df.copy()
    vit_cols = [c for c in df.columns if c.lower() in ("systolic","diastolic","heart_rate","hr","weight","height")]
    if len(vit_cols) == 0:
        logger.info("No vital sign columns found; skipping VS domain creation.")
        return pd.DataFrame()
    # melt
    long = df.melt(id_vars=[subject_id_col], value_vars=vit_cols, var_name="VSTEST", value_name="VSORRES")
    long["STUDYID"] = "STUDY1"
    long["USUBJID"] = long[subject_id_col].astype(str)
    long["VSDTC"] = pd.to_datetime("2020-01-01")
    vs = long[["STUDYID","USUBJID","VSTEST","VSORRES","VSDTC"]].reset_index(drop=True)
    vs.to_csv(RESULTS_REG / "VS.csv", index=False)
    logger.info("Created VS domain with %d records", len(vs))
    return vs

# ---------------------------------------
# ADaM-like analysis datasets
# ---------------------------------------
def create_adsl(dm_df: pd.DataFrame, biomarker_df: pd.DataFrame = None, ae_df: pd.DataFrame = None):
    """
    Create ADSL (subject-level analysis dataset) combining DM + baseline biomarker and AE flags.
    Variables: STUDYID, USUBJID, AGE, SEX, ARM, ARMCD, TRTAN, TRTANCD, RANDDT (placeholder), FLAG_DISCONT (dropout)
    """
    dm = dm_df.copy()
    dm = ensure_cols(dm, {"AGE": np.nan, "SEX":"U", "ARM":"UNASSIGNED"})
    adsl = dm.rename(columns={"USUBJID":"USUBJID","ARM":"ARM"}).copy()
    # baseline biomarker: compute per-subject mean of biomarker_A if available
    if biomarker_df is not None:
        b = biomarker_df.copy()
        biomarker_cols = [c for c in b.columns if c.lower().startswith("biomarker")]
        if len(biomarker_cols) > 0:
            baseline = b.groupby("patient_id")[biomarker_cols].first().reset_index()
            baseline = baseline.rename(columns={"patient_id":"USUBJID"})
            adsl = adsl.merge(baseline, left_on="USUBJID", right_on="USUBJID", how="left")
    # dropout flag from AE or biomarker df
    if biomarker_df is not None and "withdrawal_flag" in biomarker_df.columns:
        wf = biomarker_df[["patient_id","withdrawal_flag"]].drop_duplicates().rename(columns={"patient_id":"USUBJID"})
        adsl = adsl.merge(wf, on="USUBJID", how="left")
        adsl["FLAG_DISCONT"] = adsl["withdrawal_flag"].fillna(0).astype(int)
        adsl.drop(columns=["withdrawal_flag"], inplace=True, errors="ignore")
    else:
        adsl["FLAG_DISCONT"] = 0
    # simple treatment coding
    adsl["TRTAN"] = adsl["ARM"]
    adsl["TRTANCD"] = adsl["ARMCD"]
    # generate RANDDT placeholder
    adsl["RANDDT"] = pd.to_datetime("2020-01-01")
    # minimal ADSL columns
    keep = ["STUDYID","USUBJID","AGE","SEX","ARM","ARMCD","TRTAN","TRTANCD","RANDDT","FLAG_DISCONT"]
    # include any baseline biomarker columns if present
    baseline_cols = [c for c in adsl.columns if c.lower().startswith("biomarker")]
    keep.extend(baseline_cols)
    adsl = adsl[[c for c in keep if c in adsl.columns]]
    adsl.to_csv(RESULTS_REG / "ADSL.csv", index=False)
    logger.info("Created ADSL with %d subjects", len(adsl))
    return adsl

def create_adam_adae(ae_df: pd.DataFrame, adsl_df: pd.DataFrame):
    """
    Create ADAE (analysis-grade AE dataset) linking AE records to ADaM subject-level dataset.
    Adds treatment info from ADSL and analysis flags (e.g., SAEs).
    """
    ae = ae_df.copy()
    if "USUBJID" not in ae.columns:
        if "patient_id" in ae.columns:
            ae["USUBJID"] = ae["patient_id"].astype(str)
        else:
            logger.warning("AE dataset missing patient identifier; returning empty ADAE")
            return pd.DataFrame()
    ae = ae.merge(adsl_df[["USUBJID","TRTAN","TRTANCD"]], on="USUBJID", how="left")
    # analysis flags
    ae["SAE_FLAG"] = ae.get("AESER", "N").apply(lambda x: 1 if x=="Y" else 0)
    # create analysis start/end dates if available
    ae["ANLSEV"] = ae.get("AESEV")
    # ADAE columns
    cols = ["USUBJID","TRTAN","TRTANCD","AETERM","AESEV","ANLSEV","AESER","SAE_FLAG","AESTDTC","AEENDTC"]
    ada = ae[[c for c in cols if c in ae.columns]].reset_index(drop=True)
    ada.to_csv(RESULTS_REG / "ADAE.csv", index=False)
    logger.info("Created ADAE with %d records", len(ada))
    return ada

def create_adam_adlb(lb_df: pd.DataFrame, adsl_df: pd.DataFrame):
    """
    Create ADLB (analysis labs) linking labs with ADSL and deriving baseline and change from baseline.
    """
    lb = lb_df.copy()
    if "USUBJID" not in lb.columns and "patient_id" in lb.columns:
        lb["USUBJID"] = lb["patient_id"].astype(str)
    lb = lb.merge(adsl_df[["USUBJID","TRTAN"]], on="USUBJID", how="left")
    # assume LBDTC exists, compute baseline per subject/test as the first record
    if "LBDTC" in lb.columns:
        lb["LBDTC"] = pd.to_datetime(lb["LBDTC"])
        lb_sorted = lb.sort_values(["USUBJID","LBTEST","LBDTC"])
        baseline = lb_sorted.groupby(["USUBJID","LBTEST"]).first().reset_index().rename(columns={"LBORRES":"BASE"})
        lb = lb.merge(baseline[["USUBJID","LBTEST","BASE"]], on=["USUBJID","LBTEST"], how="left")
        lb["CHG"] = pd.to_numeric(lb["LBORRES"], errors="coerce") - pd.to_numeric(lb["BASE"], errors="coerce")
    else:
        lb["BASE"] = np.nan
        lb["CHG"] = np.nan
    # columns for ADLB
    cols = ["USUBJID","TRTAN","LBTEST","LBORRES","BASE","CHG","LBDTC"]
    adlb = lb[[c for c in cols if c in lb.columns]].reset_index(drop=True)
    adlb.to_csv(RESULTS_REG / "ADLB.csv", index=False)
    logger.info("Created ADLB with %d records", len(adlb))
    return adlb

# ---------------------------------------
# Validation utilities
# ---------------------------------------
def validate_required_vars(df: pd.DataFrame, domain_name: str, required_vars: List[str]) -> Dict[str, object]:
    """
    Check presence of required variables and report missing.
    Returns a dict with summary.
    """
    missing = [v for v in required_vars if v not in df.columns]
    result = {
        "domain": domain_name,
        "n_rows": len(df),
        "required_vars_present": [v for v in required_vars if v in df.columns],
        "required_vars_missing": missing
    }
    logger.info("Validation %s: %d missing required vars", domain_name, len(missing))
    return result

def uniqueness_check(df: pd.DataFrame, keys: List[str], domain_name: str) -> Dict[str, object]:
    """
    Ensure combination of keys is unique (no duplicates).
    """
    dup_count = df.duplicated(subset=keys).sum()
    return {"domain": domain_name, "keys": keys, "duplicate_count": int(dup_count)}

def missingness_report(df: pd.DataFrame, domain_name: str, threshold: float = 0.2) -> Dict[str, object]:
    """
    Report columns with missingness > threshold.
    """
    miss = df.isna().mean().to_dict()
    high = {k:v for k,v in miss.items() if v > threshold}
    return {"domain": domain_name, "high_missing_cols": high}

def generate_data_dictionary(datasets: Dict[str, pd.DataFrame], out_csv: Path = None):
    """
    Create a simple data dictionary: domain, variable, dtype, n_missing, unique_vals (sample)
    """
    rows = []
    for name, df in datasets.items():
        for col in df.columns:
            rows.append({
                "domain": name,
                "variable": col,
                "dtype": str(df[col].dtype),
                "n_missing": int(df[col].isna().sum()),
                "pct_missing": float(df[col].isna().mean()),
                "n_unique": int(df[col].nunique()),
                "sample_values": "|".join([str(x) for x in list(df[col].dropna().unique()[:5])])
            })
    dd = pd.DataFrame(rows)
    if out_csv is None:
        out_csv = RESULTS_REG / "data_dictionary.csv"
    dd.to_csv(out_csv, index=False)
    logger.info("Saved data dictionary to %s", out_csv)
    return dd

# ---------------------------------------
# End-to-end orchestration
# ---------------------------------------
def run_regulatory_automation(deidentify=True, hash_salt="salt"):
    """
    End-to-end run:
      - load raw files
      - de-identify
      - create SDTM-like domains (DM, AE, LB, VS)
      - create ADaM-like datasets (ADSL, ADAE, ADLB)
      - run validations and save reports
    """
    # load raw
    enroll = pd.read_csv(RAW_DIR / "enrollment_data.csv", parse_dates=["date"])
    biomarker = pd.read_csv(RAW_DIR / "patient_biomarkers.csv")
    ae = pd.read_csv(RAW_DIR / "adverse_events.csv")
    site = pd.read_csv(RAW_DIR / "site_metrics.csv")

    # de-identify subject and site ids if requested
    if deidentify:
        biomarker, map1 = deidentify_df(biomarker, id_cols=["patient_id"], drop_cols=["patient_name","contact_info"] if "patient_name" in biomarker.columns else [], hash_salt=hash_salt)
        ae, map2 = deidentify_df(ae, id_cols=["patient_id"], drop_cols=[], hash_salt=hash_salt)
        enroll, map3 = deidentify_df(enroll, id_cols=["site_id","trial_id"], drop_cols=[], hash_salt=hash_salt)
        site, map4 = deidentify_df(site, id_cols=["site_id"], drop_cols=[], hash_salt=hash_salt)
        # Save mappings locally (small) for traceability (do NOT commit these)
        try:
            with open(RESULTS_REG / "id_mappings.json", "w") as f:
                json.dump({"biomarker_map": map1, "ae_map": map2, "enroll_map": map3, "site_map": map4}, f)
            logger.info("Saved id_mappings.json (sensitive - do not commit)")
        except Exception:
            pass

    # create DM from biomarker/admission list - create one row per subject
    subj_df = biomarker[["patient_id","age","gender","treatment_arm"]].drop_duplicates().rename(columns={"patient_id":"patient_id"})
    dm = create_dm_domain(subj_df, study_id="STUDY1", subject_id_col="patient_id")
    # AE domain
    ae_dom = create_ae_domain(ae, subject_id_col="patient_id")
    # LB domain
    lb_dom = create_lb_domain(biomarker, subject_id_col="patient_id")
    # VS domain - attempt
    vs_dom = create_vs_domain(biomarker, subject_id_col="patient_id")

    # ADaM datasets
    adsl = create_adsl(dm, biomarker_df=biomarker, ae_df=ae)
    adae = create_adam_adae(ae_dom, adsl)
    adlb = create_adam_adlb(lb_dom, adsl)

    # validations
    validations = []
    validations.append(validate_required_vars(dm, "DM", ["STUDYID","USUBJID","AGE","SEX","ARM"]))
    validations.append(validate_required_vars(ae_dom, "AE", ["STUDYID","USUBJID","AETERM","AESTDTC"]))
    validations.append(validate_required_vars(lb_dom, "LB", ["STUDYID","USUBJID","LBTEST","LBORRES"]))
    validations.append(uniqueness_check(dm, ["USUBJID"], "DM"))
    validations.append(missingness_report(dm, "DM"))
    # save validations
    pd.DataFrame(validations).to_csv(RESULTS_REG / "validation_report.csv", index=False)
    logger.info("Saved validation_report.csv")

    # data dictionary
    datasets = {"DM":dm, "AE":ae_dom, "LB":lb_dom, "VS":vs_dom, "ADSL":adsl, "ADAE":adae, "ADLB":adlb}
    dd = generate_data_dictionary(datasets, out_csv=RESULTS_REG / "data_dictionary.csv")

    # create a JSON manifest of exported files
    manifest = {k: str((RESULTS_REG / (k + ".csv")).resolve()) for k in datasets.keys()}
    with open(RESULTS_REG / "export_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    logger.info("Saved export manifest to %s", RESULTS_REG / "export_manifest.json")

    return {"domains": list(datasets.keys()), "records": {k:len(v) for k,v in datasets.items()}}
