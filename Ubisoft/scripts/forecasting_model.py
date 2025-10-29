"""
forecasting_model.py
--------------------
Forecasts game revenue trends using Prophet (or ARIMA if Prophet is not installed).
"""

import pandas as pd
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt
import os

# Optional: Prophet (comment out if not installed)
try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except ImportError:
    from statsmodels.tsa.arima.model import ARIMA
    PROPHET_AVAILABLE = False

def load_data(path=None):
    if path is None:
        # Get the directory of this script and construct absolute path
        script_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(script_dir)
        path = os.path.join(project_root, "data", "raw", "transactions.csv")
    
    df = pd.read_csv(path, parse_dates=["date"])
    df = df.groupby("date", as_index=False)["real_money_spent"].sum()
    df.rename(columns={"date": "ds", "real_money_spent": "y"}, inplace=True)
    return df

def forecast_revenue(df, periods=60):
    # Get script directory for saving plots
    script_dir = os.path.dirname(os.path.abspath(__file__))
    dashboards_dir = os.path.join(script_dir, "..", "dashboards")
    
    if PROPHET_AVAILABLE:
        model = Prophet(daily_seasonality=True, weekly_seasonality=True)
        model.fit(df)
        future = model.make_future_dataframe(periods=periods)
        forecast = model.predict(future)
        
        # Create plot manually since model.plot() doesn't work well for saving
        plt.figure(figsize=(12, 6))
        plt.plot(df["ds"], df["y"], label="Actual", color="blue")
        plt.plot(forecast["ds"], forecast["yhat"], label="Forecast", color="red")
        plt.fill_between(forecast["ds"], forecast["yhat_lower"], forecast["yhat_upper"], 
                        alpha=0.3, color="red", label="Confidence Interval")
        plt.title("Revenue Forecast (Prophet)")
        plt.xlabel("Date")
        plt.ylabel("Revenue ($)")
        plt.legend()
        
        plot_path = os.path.join(dashboards_dir, "revenue_forecast_prophet.png")
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Prophet forecast plot saved to: {plot_path}")
        return forecast
    else:
        model = ARIMA(df["y"], order=(2,1,2))
        fit = model.fit()
        pred = fit.forecast(periods)
        
        plt.figure(figsize=(12, 6))
        plt.plot(np.arange(len(df)), df["y"], label="Actual", color="blue")
        plt.plot(np.arange(len(df), len(df)+periods), pred, label="Forecast", color="red")
        plt.title("Revenue Forecast (ARIMA)")
        plt.xlabel("Days")
        plt.ylabel("Revenue ($)")
        plt.legend()
        
        plot_path = os.path.join(dashboards_dir, "revenue_forecast_arima.png")
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"ARIMA forecast plot saved to: {plot_path}")
        return pred

if __name__ == "__main__":
    df = load_data()
    forecast_revenue(df)
