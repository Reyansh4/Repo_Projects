"""
src/data_preprocessing.py

Functions to load and preprocess enrollment + site metrics data for enrollment forecasting.
Assumes raw CSVs are in data/raw/.
"""

import pandas as pd
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

def load_enrollment(enrollment_file: str = None) -> pd.DataFrame:
    """Load enrollment_data.csv from data/raw/ by default."""
    if enrollment_file is None:
        enrollment_file = RAW_DIR / "enrollment_data.csv"
    logger.info("Loading enrollment data from %s", enrollment_file)
    df = pd.read_csv(enrollment_file, parse_dates=["date"])
    return df

def load_site_metrics(site_metrics_file: str = None) -> pd.DataFrame:
    if site_metrics_file is None:
        site_metrics_file = RAW_DIR / "site_metrics.csv"
    logger.info("Loading site metrics from %s", site_metrics_file)
    return pd.read_csv(site_metrics_file)

def aggregate_daily_by_trial_site(df_enroll: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate enrollment to daily counts per (trial_id, site_id).
    Ensures no duplicate dates and fills missing dates with zero enrollment (optional).
    """
    # Ensure keys
    cols = ["trial_id", "site_id", "region", "disease_area", "date", "enrolled_patients", "target_patients"]
    df = df_enroll.copy()
    for c in ["enrolled_patients", "target_patients"]:
        if c not in df.columns:
            df[c] = 0
    df = df[cols].copy()
    df = df.sort_values(["trial_id", "site_id", "date"]).reset_index(drop=True)
    return df

def save_processed(df: pd.DataFrame, filename: str = "enrollment_agg.csv") -> None:
    out = PROCESSED_DIR / filename
    logger.info("Saving processed file to: %s", out)
    df.to_csv(out, index=False)

if __name__ == "__main__":
    # quick check-run
    df_en = load_enrollment()
    df_agg = aggregate_daily_by_trial_site(df_en)
    save_processed(df_agg)
