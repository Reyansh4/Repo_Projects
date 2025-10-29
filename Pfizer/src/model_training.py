"""
src/model_training.py

Train and evaluate:
 - Prophet model (time-series forecasting on aggregated series)
 - RandomForest (or XGBoost) for per-site/day forecasting using engineered features

Saves trained models to results/models/
"""

import pandas as pd
import numpy as np
from pathlib import Path
import logging
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, root_mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
import matplotlib.pyplot as plt

# prophet import with graceful error for environment
try:
    from prophet import Prophet
except Exception as e:
    Prophet = None

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

PROCESSED_DIR = Path("data/processed")
RESULTS_DIR = Path("results")
MODELS_DIR = RESULTS_DIR / "models"
FIG_DIR = RESULTS_DIR / "figures"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

def time_based_train_test_split(df: pd.DataFrame, date_col="date", test_period_days: int = 30):
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    max_date = df[date_col].max()
    cutoff = max_date - pd.Timedelta(days=test_period_days)
    train = df[df[date_col] <= cutoff].copy()
    test = df[df[date_col] > cutoff].copy()
    logger.info("Train size: %s, Test size: %s, cutoff: %s", len(train), len(test), cutoff.date())
    return train, test

# ---------------------------
# Prophet model (aggregated)
# ---------------------------
def prepare_prophet_df(df: pd.DataFrame, agg_by: list = ["date"], target_col: str = "enrolled_patients"):
    """
    Aggregate globally or by trial to create (ds,y) for Prophet.
    Example: aggregate across trials to forecast total daily enrollments.
    """
    if isinstance(agg_by, list) and agg_by == ["date"]:
        series = df.groupby("date")[target_col].sum().reset_index().rename(columns={"date":"ds", target_col:"y"})
    else:
        # if agg_by contains 'trial_id' or similar, user can loop externally
        series = df.groupby(agg_by + ["date"])[target_col].sum().reset_index().rename(columns={agg_by[0]:"group", "date":"ds", target_col:"y"})
    return series

def train_prophet(df_series: pd.DataFrame, yearly_seasonality=True, weekly_seasonality=True):
    if Prophet is None:
        raise ImportError("prophet package not installed. Install 'prophet' from PyPI.")
    logger.info("Training Prophet model on series with %d rows", len(df_series))
    m = Prophet(yearly_seasonality=yearly_seasonality, weekly_seasonality=weekly_seasonality, daily_seasonality=False)
    m.fit(df_series.rename(columns={"ds":"ds","y":"y"}))
    return m

def forecast_prophet(model, periods: int = 30, freq: str = "D"):
    future = model.make_future_dataframe(periods=periods, freq=freq)
    forecast = model.predict(future)
    return forecast

# ---------------------------
# Random Forest on features
# ---------------------------
def train_random_forest(X_train: pd.DataFrame, y_train: pd.Series, n_estimators: int = 200, random_state: int = 42):
    logger.info("Training RandomForest with %d samples", len(X_train))
    rf = RandomForestRegressor(n_estimators=n_estimators, n_jobs=-1, random_state=random_state)
    rf.fit(X_train, y_train)
    return rf

def evaluate_regression(y_true, y_pred, prefix=""):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = root_mean_squared_error(y_true, y_pred)
    logger.info("%s MAE: %.4f, RMSE: %.4f", prefix, mae, rmse)
    return {"mae": mae, "rmse": rmse}

def save_model(obj, filename: str):
    p = MODELS_DIR / filename
    joblib.dump(obj, p)
    logger.info("Saved model to %s", p)

def plot_series(train_series, test_series, forecast_series=None, filename="prophet_forecast.png"):
    plt.figure(figsize=(12,5))
    plt.plot(train_series["ds"], train_series["y"], label="train")
    plt.plot(test_series["ds"], test_series["y"], label="test")
    if forecast_series is not None:
        plt.plot(forecast_series["ds"], forecast_series["yhat"], label="forecast")
    plt.legend()
    plt.title("Enrollment Series: Train/Test/Forecast")
    plt.tight_layout()
    out = FIG_DIR / filename
    plt.savefig(out, dpi=150)
    logger.info("Saved figure to %s", out)
    plt.close()

# ---------------------------
# Example pipeline
# ---------------------------
def run_prophet_pipeline(processed_enrollment_file: str = None, test_period_days: int = 30, forecast_periods: int = 30):
    if processed_enrollment_file is None:
        processed_enrollment_file = PROCESSED_DIR / "enrollment_agg.csv"
    df = pd.read_csv(processed_enrollment_file, parse_dates=["date"])
    series = prepare_prophet_df(df, agg_by=["date"])
    # split by time
    cutoff = series["ds"].max() - pd.Timedelta(days=test_period_days)
    train = series[series["ds"] <= cutoff].rename(columns={"ds":"ds","y":"y"})
    test = series[series["ds"] > cutoff].rename(columns={"ds":"ds","y":"y"})
    # train
    model = train_prophet(train)
    forecast = forecast_prophet(model, periods=forecast_periods)
    # evaluation: compare overlap region forecast vs test
    merged = test.merge(forecast[["ds","yhat"]], on="ds", how="left")
    eval_stats = evaluate_regression(merged["y"], merged["yhat"], prefix="Prophet")
    plot_series(train, test, forecast, filename="prophet_forecast.png")
    save_model(model, "prophet_model.joblib")
    return model, forecast, eval_stats

def run_rf_pipeline(features_file: str = None, test_period_days: int = 30, feature_cols: list = None):
    """
    Train a RandomForest on the engineered features to predict enrolled_patients.
    """
    if features_file is None:
        features_file = PROCESSED_DIR / "enrollment_features.csv"
    df = pd.read_csv(features_file, parse_dates=["date"])
    # time-based split
    train_df, test_df = time_based_train_test_split(df, date_col="date", test_period_days=test_period_days)
    # choose feature columns if not passed
    if feature_cols is None:
        # select all numeric columns except the target
        numeric_cols = train_df.select_dtypes(include=[np.number]).columns.tolist()
        feature_cols = [c for c in numeric_cols if c not in ["enrolled_patients"]]
    X_train = train_df[feature_cols]
    y_train = train_df["enrolled_patients"]
    X_test = test_df[feature_cols]
    y_test = test_df["enrolled_patients"]
    # train
    rf = train_random_forest(X_train, y_train)
    y_pred = rf.predict(X_test)
    eval_stats = evaluate_regression(y_test, y_pred, prefix="RandomForest")
    # save model and feature list
    save_model(rf, "rf_enrollment.joblib")
    joblib.dump(feature_cols, MODELS_DIR / "rf_feature_cols.joblib")
    # save a simple feature importance plot
    importances = rf.feature_importances_
    idx = np.argsort(importances)[-30:]  # top 30 for visibility
    import matplotlib.pyplot as plt
    plt.figure(figsize=(8, max(4, len(idx) * 0.25)))
    plt.barh(np.array(feature_cols)[idx], importances[idx])
    plt.title("RandomForest Feature Importances (top)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "rf_feature_importance.png", dpi=150)
    plt.close()
    return rf, eval_stats

if __name__ == "__main__":
    # quick run (will error if prophet not installed)
    try:
        run_prophet_pipeline(test_period_days=30, forecast_periods=30)
    except Exception as e:
        logger.warning("Prophet pipeline skipped: %s", e)
    try:
        run_rf_pipeline(test_period_days=30)
    except Exception as e:
        logger.exception("RF pipeline failed: %s", e)
