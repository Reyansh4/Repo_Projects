"""
player_segmentation.py
----------------------
Performs KMeans clustering to identify player segments.
"""

import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import os

def load_data(sessions_path=None, tx_path=None):
    # Get the directory of this script and construct absolute paths
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    
    if sessions_path is None:
        sessions_path = os.path.join(project_root, "data", "raw", "sessions.csv")
    if tx_path is None:
        tx_path = os.path.join(project_root, "data", "raw", "transactions.csv")
    sessions = pd.read_csv(sessions_path, parse_dates=["session_start", "session_end"])
    tx = pd.read_csv(tx_path)
    
    session_summary = sessions.groupby("player_id").agg(
        sessions_played=("session_id","count"),
        avg_session_xp=("xp_earned","mean"),
        avg_currency_earned=("currency_earned","mean")
    ).reset_index()

    tx_summary = tx.groupby("player_id").agg(
        total_spent=("real_money_spent","sum"),
        num_purchases=("transaction_id","count")
    ).reset_index()

    merged = session_summary.merge(tx_summary, on="player_id", how="left").fillna(0)
    return merged

def segment_players(df, k=4):
    features = ["sessions_played", "avg_session_xp", "avg_currency_earned", "total_spent", "num_purchases"]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[features])
    
    model = KMeans(n_clusters=k, random_state=42)
    df["segment"] = model.fit_predict(X_scaled)
    
    # Visualize (2D projection)
    plt.figure(figsize=(10, 6))
    plt.scatter(df["sessions_played"], df["total_spent"], c=df["segment"], cmap="viridis")
    plt.xlabel("Sessions Played"); plt.ylabel("Total Spent ($)")
    plt.title("Player Segments")
    plt.colorbar(label="Segment")
    
    # Save plot instead of showing it
    script_dir = os.path.dirname(os.path.abspath(__file__))
    plot_path = os.path.join(script_dir, "..", "dashboards", "player_segments.png")
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Plot saved to: {plot_path}")
    return df

if __name__ == "__main__":
    df = load_data()
    seg_df = segment_players(df)
    print(seg_df.groupby("segment")[["sessions_played","total_spent"]].mean())
