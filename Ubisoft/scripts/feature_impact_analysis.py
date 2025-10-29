"""
feature_impact_analysis.py
--------------------------
Performs A/B testing analysis for CRM campaign effectiveness.
"""

import pandas as pd
from scipy import stats
import numpy as np
import os

def load_data(path=None):
    if path is None:
        # Get the directory of this script and construct absolute path
        script_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(script_dir)
        path = os.path.join(project_root, "data", "raw", "crm_campaigns.csv")
    
    df = pd.read_csv(path)
    return df

def ab_test(df):
    results = []
    for campaign in df["campaign_name"].unique():
        subset = df[df["campaign_name"] == campaign]
        control = subset[subset["variant"] == "control"]["response"]
        treatment = subset[subset["variant"] == "treatment"]["response"]

        t_stat, p_val = stats.ttest_ind(treatment, control, equal_var=False)
        uplift = treatment.mean() - control.mean()
        results.append({
            "campaign": campaign,
            "control_rate": round(control.mean(), 3),
            "treatment_rate": round(treatment.mean(), 3),
            "uplift": round(uplift, 3),
            "p_value": round(p_val, 4)
        })
    return pd.DataFrame(results)

if __name__ == "__main__":
    df = load_data()
    results = ab_test(df)
    print(results)
