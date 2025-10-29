"""
src/geo_mapping.py

Geospatial Recruitment Mapping utilities.

Inputs (data/raw/):
 - geo_sites.csv         (site_id, lat, lon, region, avg_travel_time_hr, nearby_population_density, minority_percentage)
 - enrollment_data.csv   (trial_id, site_id, region, disease_area, date, enrolled_patients, ...)
 - site_metrics.csv      (site_id, investigator_experience_years, prior_trials, ...)

Outputs (results/):
 - results/maps/<interactive folium maps>.html
 - results/figures/<static plots>.png
 - results/maps/site_recruitment_summary.csv

Dependencies:
 - geopandas, pandas, folium, branca, shapely, plotly, matplotlib
"""

from pathlib import Path
import pandas as pd
import geopandas as gpd
import folium
from folium.plugins import MarkerCluster, HeatMap
import matplotlib.pyplot as plt
import plotly.express as px
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Get project root directory dynamically
import os
ROOT = Path(__file__).parent.parent if '__file__' in globals() else Path(os.getcwd()).parent if "notebooks" in os.getcwd() else Path(os.getcwd())

RAW = ROOT / "data" / "raw"
RESULTS_MAPS = ROOT / "results" / "maps"
RESULTS_FIG = ROOT / "results" / "figures"
RESULTS_MAPS.mkdir(parents=True, exist_ok=True)
RESULTS_FIG.mkdir(parents=True, exist_ok=True)


def load_inputs():
    geo = pd.read_csv(RAW / "geo_sites.csv")
    enroll = pd.read_csv(RAW / "enrollment_data.csv", parse_dates=["date"])
    site = pd.read_csv(RAW / "site_metrics.csv")
    return geo, enroll, site


def summarize_site_recruitment(geo_df: pd.DataFrame, enroll_df: pd.DataFrame, site_df: pd.DataFrame):
    """
    Create a site-level summary with:
      - total_enrolled
      - avg_enrolled_per_day
      - active_days
      - enrollment_velocity (enrolled / active_days)
      - combine with geo & site metrics
    Saves CSV to results/maps/site_recruitment_summary.csv
    """
    # aggregate enrollment
    agg = enroll_df.groupby("site_id").agg(
        total_enrolled=("enrolled_patients", "sum"),
        active_days=("date", lambda x: x.nunique())
    ).reset_index()
    agg["avg_enrolled_per_day"] = agg["total_enrolled"] / agg["active_days"].replace(0, 1)
    agg["enrollment_velocity"] = agg["total_enrolled"] / agg["active_days"].replace(0, 1)
    # merge
    merged = geo_df.merge(agg, on="site_id", how="left").merge(site_df, on="site_id", how="left")
    # fillna for sites with no enrollment
    merged[["total_enrolled","active_days","avg_enrolled_per_day","enrollment_velocity"]] = merged[["total_enrolled","active_days","avg_enrolled_per_day","enrollment_velocity"]].fillna(0)
    out_csv = RESULTS_MAPS / "site_recruitment_summary.csv"
    merged.to_csv(out_csv, index=False)
    logger.info("Saved site recruitment summary to %s", out_csv)
    return merged


def create_sites_geodataframe(site_summary_df: pd.DataFrame, crs_epsg: int = 4326):
    """
    Convert summary DataFrame (with lat/lon) to GeoDataFrame.
    """
    gdf = gpd.GeoDataFrame(
        site_summary_df,
        geometry=gpd.points_from_xy(site_summary_df["lon"], site_summary_df["lat"]),
        crs=f"EPSG:{crs_epsg}"
    )
    return gdf


def make_folium_cluster_map(site_gdf: gpd.GeoDataFrame, map_center: tuple = None, tiles: str = "OpenStreetMap"):
    """
    Create an interactive cluster map with circle markers sized by total_enrolled
    and color-coded by enrollment_velocity.
    """
    if map_center is None:
        # compute center as mean lat/lon
        map_center = (site_gdf["lat"].mean(), site_gdf["lon"].mean())

    m = folium.Map(location=map_center, zoom_start=3, tiles=tiles)
    marker_cluster = MarkerCluster().add_to(m)

    # normalize sizes and velocity
    max_enrolled = max(site_gdf["total_enrolled"].max(), 1)
    max_vel = max(site_gdf["enrollment_velocity"].max(), 1)

    for _, r in site_gdf.iterrows():
        radius = 4 + (r["total_enrolled"] / max_enrolled) * 12  # radius between 4-16
        velocity_scaled = r["enrollment_velocity"] / max_vel
        # color scale: low->blue, high->red using simple interpolation
        # convert velocity_scaled to hex via matplotlib colormap
        try:
            import matplotlib
            cmap = matplotlib.colormaps["RdYlBu_r"]
            color = matplotlib.colors.rgb2hex(cmap(velocity_scaled))
        except Exception:
            color = "blue"
        popup_html = f"""
        <b>Site:</b> {r['site_id']}<br/>
        <b>Region:</b> {r.get('region','')}<br/>
        <b>Total Enrolled:</b> {int(r['total_enrolled'])}<br/>
        <b>Avg/day:</b> {round(r['avg_enrolled_per_day'],2)}<br/>
        <b>Travel hrs:</b> {r.get('avg_travel_time_hr','NA')}<br/>
        <b>Minority%:</b> {r.get('minority_percentage','NA')}
        """
        folium.CircleMarker(
            location=(r["lat"], r["lon"]),
            radius=radius,
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.7,
            popup=folium.Popup(popup_html, max_width=300)
        ).add_to(marker_cluster)

    out_html = RESULTS_MAPS / "site_cluster_map.html"
    m.save(str(out_html))
    logger.info("Saved folium cluster map to %s", out_html)
    return m


def make_folium_heatmap(site_gdf: gpd.GeoDataFrame, map_center: tuple = None, tiles: str = "OpenStreetMap"):
    """
    Create a heatmap of enrollment density using Folium HeatMap plugin
    """
    if map_center is None:
        map_center = (site_gdf["lat"].mean(), site_gdf["lon"].mean())
    m = folium.Map(location=map_center, zoom_start=3, tiles=tiles)
    # prepare heat data as list of [lat, lon, weight]
    heat_data = [[row["lat"], row["lon"], row["total_enrolled"]] for idx, row in site_gdf.iterrows() if row["total_enrolled"] > 0]
    if len(heat_data) == 0:
        logger.warning("No enrollment data to create heatmap.")
    else:
        HeatMap(heat_data, radius=25, blur=15, max_zoom=6).add_to(m)

    out_html = RESULTS_MAPS / "site_enrollment_heatmap.html"
    m.save(str(out_html))
    logger.info("Saved folium heatmap to %s", out_html)
    return m


def plot_recruitment_vs_travel(site_summary_df: pd.DataFrame):
    """
    Static plot: enrollment_velocity vs avg_travel_time_hr, colored by minority_percentage.
    Saves PNG to results/figures/.
    """
    df = site_summary_df.copy()
    df["minority_pct_bin"] = pd.qcut(df["minority_percentage"].fillna(0), q=4, duplicates="drop")
    fig = px = None
    try:
        import plotly.express as px
        fig = px.scatter(df, x="avg_traveled_time_hr" if "avg_traveled_time_hr" in df.columns else "avg_travel_time_hr",
                         y="enrollment_velocity",
                         size="total_enrolled",
                         color="minority_percentage",
                         hover_data=["site_id", "region", "investigator_experience_years"])
        out_png = RESULTS_FIG / "recruitment_vs_travel_plotly.png"
        fig.write_image(str(out_png), scale=2)
        logger.info("Saved plotly figure to %s", out_png)
    except Exception:
        # fallback to matplotlib
        plt.figure(figsize=(8,6))
        sc = plt.scatter(df["avg_travel_time_hr"], df["enrollment_velocity"], s=(df["total_enrolled"]+1)*5,
                         c=df["minority_percentage"].fillna(0), cmap="viridis", alpha=0.8)
        plt.colorbar(sc, label="minority_percentage")
        plt.xlabel("Avg travel time (hrs)")
        plt.ylabel("Enrollment velocity (avg/day)")
        plt.title("Enrollment velocity vs travel time (site-level)")
        out_png = RESULTS_FIG / "recruitment_vs_travel.png"
        plt.tight_layout()
        plt.savefig(out_png, dpi=150)
        plt.close()
        logger.info("Saved matplotlib figure to %s", out_png)
    return out_png


def create_site_buffers(site_gdf: gpd.GeoDataFrame, buffer_km: float = 50.0, crs_equal_area: int = 3857):
    """
    Create catchment buffers (approx.) around sites, returning a GeoDataFrame of buffers.
    Uses projected CRS for meter-based buffering.
    """
    gdf = site_gdf.to_crs(epsg=crs_equal_area)  # project to meters
    # buffer_km kilometers -> meters
    gdf["geometry"] = gdf.geometry.buffer(buffer_km * 1000)
    # revert to lat/lon
    gdf = gdf.to_crs(epsg=4326)
    out_path = RESULTS_MAPS / "site_buffers.geojson"
    gdf.to_file(out_path, driver="GeoJSON")
    logger.info("Saved site buffers to %s", out_path)
    return gdf


if __name__ == "__main__":
    # quick demo run if executed
    geo_df, enroll_df, site_df = load_inputs()
    summary = summarize_site_recruitment(geo_df, enroll_df, site_df)
    gdf = create_sites_geodataframe(summary)
    make_folium_cluster_map(gdf)
    make_folium_heatmap(gdf)
    plot_recruitment_vs_travel(summary)
    create_site_buffers(gdf, buffer_km=50)
