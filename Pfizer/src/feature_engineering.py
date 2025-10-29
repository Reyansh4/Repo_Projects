"""
src/feature_engineering.py

Create time features, rolling features, site-level aggregated features, and prepare
the dataset for model training (Prophet expects ds/y; tree models expect X/y).
"""

import pandas as pd
import numpy as np
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

PROCESSED_DIR = Path("data/processed")
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

def create_time_features(df: pd.DataFrame, date_col: str = "date") -> pd.DataFrame:
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    df["year"] = df[date_col].dt.year
    df["month"] = df[date_col].dt.month
    df["day"] = df[date_col].dt.day
    df["weekday"] = df[date_col].dt.weekday
    df["weekofyear"] = df[date_col].dt.isocalendar().week.astype(int)
    return df

def create_lag_rolling_features(df: pd.DataFrame,
                                group_cols: list = ["trial_id","site_id"],
                                target_col: str = "enrolled_patients",
                                lags: list = [1,7,14],
                                windows: list = [7,14,28]) -> pd.DataFrame:
    df = df.copy().sort_values(group_cols + ["date"])
    # Lag features
    for lag in lags:
        df[f"lag_{lag}"] = df.groupby(group_cols)[target_col].shift(lag).fillna(0)
    # Rolling statistics
    for w in windows:
        # Calculate rolling statistics within groups using a simpler approach
        grouped = df.groupby(group_cols)[target_col].shift(1)
        df[f"rolling_mean_{w}"] = grouped.rolling(w, min_periods=1).mean().fillna(0)
        df[f"rolling_std_{w}"] = grouped.rolling(w, min_periods=1).std().fillna(0)
    return df

def aggregate_site_level_features(df_enroll: pd.DataFrame, df_site: pd.DataFrame) -> pd.DataFrame:
    """
    Merge site-level features from site_metrics and compute simple historical site-level aggregates.
    """
    df = df_enroll.copy()
    # historical average enrollment per site
    hist = df.groupby("site_id")["enrolled_patients"].agg(["mean", "median", "max"]).reset_index().rename(columns={"mean":"site_hist_mean","median":"site_hist_median","max":"site_hist_max"})
    df = df.merge(hist, on="site_id", how="left")
    df = df.merge(df_site, on="site_id", how="left")
    return df

def prepare_training_data(enrollment_agg_file: str = None, site_metrics_file: str = None) -> pd.DataFrame:
    if enrollment_agg_file is None:
        enrollment_agg_file = PROCESSED_DIR / "enrollment_agg.csv"
    if site_metrics_file is None:
        site_metrics_file = Path("data/raw") / "site_metrics.csv"
    df = pd.read_csv(enrollment_agg_file, parse_dates=["date"])
    df_site = pd.read_csv(site_metrics_file)
    df = create_time_features(df, date_col="date")
    df = create_lag_rolling_features(df, group_cols=["trial_id","site_id"], target_col="enrolled_patients")
    df = aggregate_site_level_features(df, df_site)
    # Fill NA, keep sensible types
    df = df.fillna(0)
    return df

if __name__ == "__main__":
    df_train = prepare_training_data()
    df_train.to_csv(PROCESSED_DIR / "enrollment_features.csv", index=False)
    logger.info("Saved enrollment_features.csv")
