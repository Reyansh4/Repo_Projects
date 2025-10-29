"""
src/anomaly_detection.py

Anomaly Detection utilities for clinical trial monitoring.

Detects anomalies across:
  1. Site-level metrics (operational performance)
  2. Patient-level biomarkers (biological outliers)
  3. Adverse event frequencies (safety signal detection)

Uses IsolationForest and z-score methods for unsupervised detection.

Dependencies: pandas, numpy, scikit-learn, matplotlib
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Get project root directory dynamically
import os
ROOT = Path(__file__).parent.parent if '__file__' in globals() else Path(os.getcwd()).parent if "notebooks" in os.getcwd() else Path(os.getcwd())

RAW_DIR = ROOT / "data" / "raw"
RESULTS_DIR = ROOT / "results" / "anomalies"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# -------------------------
# Utility Functions
# -------------------------
def load_data():
    """Load all relevant raw data for anomaly detection."""
    site = pd.read_csv(RAW_DIR / "site_metrics.csv")
    bio = pd.read_csv(RAW_DIR / "patient_biomarkers.csv")
    ae = pd.read_csv(RAW_DIR / "adverse_events.csv")
    return site, bio, ae


# -------------------------
# 1️⃣ Site-Level Anomaly Detection
# -------------------------
def detect_site_anomalies(site_df: pd.DataFrame,
                          features=None,
                          contamination=0.1,
                          random_state=42):
    """
    Detect anomalies in site-level performance using IsolationForest.

    Input: site_metrics.csv columns:
       ['site_id', 'investigator_experience_years', 'prior_trials', 'avg_patient_retention',
        'avg_query_resolution_time', 'region', 'socioeconomic_index']
    """
    if features is None:
        features = ['investigator_experience_years', 'prior_trials', 'avg_patient_retention',
                    'avg_query_resolution_time', 'socioeconomic_index']

    df = site_df.copy()
    df = df.dropna(subset=features)
    X = df[features].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = IsolationForest(contamination=contamination, random_state=random_state)
    model.fit(X_scaled)  # Fit the model first
    df["anomaly_score"] = model.decision_function(X_scaled)
    df["is_anomaly"] = model.predict(X_scaled)
    df["is_anomaly"] = df["is_anomaly"].map({1: 0, -1: 1})

    n_anomalies = df["is_anomaly"].sum()
    logger.info(f"Detected {n_anomalies} site anomalies out of {len(df)} sites")

    out_path = RESULTS_DIR / "site_anomalies.csv"
    df.to_csv(out_path, index=False)
    logger.info(f"Saved site anomaly report to {out_path}")

    return df


# -------------------------
# 2️⃣ Patient-Level Biomarker Anomalies
# -------------------------
def detect_biomarker_anomalies(bio_df: pd.DataFrame, z_thresh=3.5):
    """
    Detect abnormal biomarker values using z-scores per biomarker type.
    Flags if any biomarker value deviates beyond z_thresh.

    Expected columns: ['patient_id', 'biomarker_A', 'biomarker_B', 'response_score']
    """
    df = bio_df.copy()
    
    # Check which biomarker columns exist
    biomarker_cols = [col for col in ['biomarker_A', 'biomarker_B', 'response_score'] if col in df.columns]
    
    if not biomarker_cols:
        logger.warning("No biomarker columns found in the data")
        df["is_anomaly"] = 0
        return df
    
    # Calculate z-scores for each biomarker
    anomaly_flags = []
    for col in biomarker_cols:
        if df[col].dtype in ['int64', 'float64']:  # Only numeric columns
            z_scores = (df[col] - df[col].mean()) / (df[col].std() + 1e-6)
            anomaly_flags.append((z_scores.abs() > z_thresh).astype(int))
    
    if anomaly_flags:
        df["is_anomaly"] = pd.concat(anomaly_flags, axis=1).max(axis=1)
    else:
        df["is_anomaly"] = 0

    anomaly_counts = df["is_anomaly"].sum()
    logger.info(f"Detected {anomaly_counts} abnormal biomarker readings")

    out_path = RESULTS_DIR / "biomarker_anomalies.csv"
    df.to_csv(out_path, index=False)
    logger.info(f"Saved biomarker anomaly report to {out_path}")

    return df


# -------------------------
# 3️⃣ Adverse Event Anomalies
# -------------------------
def detect_ae_anomalies(ae_df: pd.DataFrame, patient_col="patient_id", event_col="event_type"):
    """
    Detect unusual frequency of specific adverse events per patient.
    Uses deviation from mean event count across patients.
    """
    df = ae_df.copy()
    ae_counts = df.groupby([patient_col, event_col]).size().reset_index(name="event_count")

    # Mean + 3SD rule
    stats = ae_counts.groupby(event_col)["event_count"].agg(['mean', 'std']).reset_index()
    merged = ae_counts.merge(stats, on=event_col)
    merged["zscore"] = (merged["event_count"] - merged["mean"]) / (merged["std"] + 1e-6)
    merged["is_anomaly"] = (merged["zscore"].abs() > 3).astype(int)

    anomalies = merged[merged["is_anomaly"] == 1]
    logger.info(f"Detected {len(anomalies)} AE anomalies")

    out_path = RESULTS_DIR / "adverse_event_anomalies.csv"
    merged.to_csv(out_path, index=False)
    logger.info(f"Saved AE anomaly report to {out_path}")

    return merged


# -------------------------
# 4️⃣ Combined summary
# -------------------------
def summarize_anomalies(site_anom, bio_anom, ae_anom):
    """Create a summary of anomaly counts."""
    summary = {
        "site_anomalies": int(site_anom["is_anomaly"].sum()),
        "biomarker_anomalies": int(bio_anom["is_anomaly"].sum()),
        "ae_anomalies": int(ae_anom["is_anomaly"].sum()),
        "sites_flagged": site_anom[site_anom["is_anomaly"] == 1]["site_id"].tolist()
    }
    summary_path = RESULTS_DIR / "anomaly_summary.json"
    import json
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    logger.info(f"Saved anomaly summary to {summary_path}")
    return summary


# -------------------------
# 5️⃣ Run all
# -------------------------
def run_all_anomaly_detection():
    """Pipeline to execute all anomaly detections."""
    site, bio, ae = load_data()
    site_anom = detect_site_anomalies(site)
    bio_anom = detect_biomarker_anomalies(bio)
    ae_anom = detect_ae_anomalies(ae)
    summary = summarize_anomalies(site_anom, bio_anom, ae_anom)
    return summary
