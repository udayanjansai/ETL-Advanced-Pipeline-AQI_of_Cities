# etl_analysis_fixed.py
"""
Fixed ETL analysis and plotting for Air Quality pipeline.

Saves:
 - data/processed/summary_metrics.csv
 - data/processed/city_risk_distribution.csv
 - data/processed/pollution_trends.csv
Plots (data/processed/plots/):
 - hist_pm2_5.png
 - risk_flags_per_city_stacked.png
 - hourly_pm2_5_per_city/<city>.png  (one file per city)
 - hourly_pm2_5_top_cities.png (combined top N)
 - severity_vs_pm2_5.png

Run:
    python etl_analysis_fixed.py
"""
from __future__ import annotations
import os
import logging
from pathlib import Path
from typing import Optional

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from dotenv import load_dotenv

# Optional supabase client (used if USE_STAGED=False)
try:
    from supabase import create_client
except Exception:
    create_client = None

load_dotenv()

# -------- config ----------
USE_STAGED = os.getenv("USE_STAGED", "False").lower() in ("1", "true", "yes")
STAGED_DIR = Path(os.getenv("STAGED_DIR", "data/staged"))
PROCESSED_DIR = Path(os.getenv("PROCESSED_DIR", "data/processed"))
PLOTS_DIR = PROCESSED_DIR / "plots"
PER_CITY_PLOTS_DIR = PLOTS_DIR / "hourly_pm2_5_per_city"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)
PER_CITY_PLOTS_DIR.mkdir(parents=True, exist_ok=True)

SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")
SUPABASE_TABLE = os.getenv("SUPABASE_TABLE", "air_quality")

sns.set(style="whitegrid", rc={"figure.dpi": 150})
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

# pollutants we expect (target)
POLLUTANTS = ["pm2_5", "pm10", "ozone", "carbon_monoxide", "nitrogen_dioxide", "sulphur_dioxide", "uv_index"]

# ---------- helpers ----------
def load_from_staged() -> pd.DataFrame:
    files = sorted(STAGED_DIR.glob("air_quality_t_*.csv"))
    if not files:
        raise FileNotFoundError(f"No staged files found in {STAGED_DIR}")
    path = files[-1]
    logging.info("Loading staged CSV: %s", path)
    df = pd.read_csv(path, parse_dates=["time"], infer_datetime_format=True)
    return df

def load_from_supabase(limit: Optional[int] = None) -> pd.DataFrame:
    if create_client is None:
        raise RuntimeError("supabase client not installed; set USE_STAGED=True or install supabase package")
    if not SUPABASE_URL or not SUPABASE_KEY:
        raise RuntimeError("SUPABASE_URL and SUPABASE_KEY must be set")
    supabase = create_client(SUPABASE_URL, SUPABASE_KEY)
    q = supabase.table(SUPABASE_TABLE).select("*")
    if limit:
        q = q.limit(limit)
    res = q.execute()
    # handle response shapes
    data = getattr(res, "data", None) or (res.get("data") if isinstance(res, dict) else None) or res
    df = pd.DataFrame(data)
    if "time" in df.columns:
        df["time"] = pd.to_datetime(df["time"], errors="coerce")
    return df

def load_data() -> pd.DataFrame:
    if USE_STAGED:
        return load_from_staged()
    else:
        return load_from_supabase()

def ensure_schema_and_clean(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize city/time, coerce pollutants, compute severity/risk if missing."""
    df = df.copy()

    # Normalize city names (strip, lowercase) but keep original-case for display if needed
    if "city" in df.columns:
        df["city"] = df["city"].astype(str).str.strip().str.lower()
    else:
        df["city"] = "unknown"

    # Parse time to timezone-aware UTC if possible
    if "time" in df.columns:
        df["time"] = pd.to_datetime(df["time"], errors="coerce", utc=True)
    else:
        df["time"] = pd.NaT

    # Ensure pollutant columns exist and are numeric
    for p in POLLUTANTS:
        if p not in df.columns:
            df[p] = np.nan
        df[p] = pd.to_numeric(df[p], errors="coerce")

    # severity calculation (if missing or all NaN)
    if "severity" not in df.columns or df["severity"].isna().all():
        logging.info("Computing severity from pollutant weights.")
        df["severity"] = (
            df["pm2_5"].fillna(0) * 5.0
            + df["pm10"].fillna(0) * 3.0
            + df["nitrogen_dioxide"].fillna(0) * 4.0
            + df["sulphur_dioxide"].fillna(0) * 4.0
            + df["carbon_monoxide"].fillna(0) * 2.0
            + df["ozone"].fillna(0) * 3.0
        )

    # risk_class (ensure consistent labels)
    if "risk_class" not in df.columns or df["risk_class"].isna().all():
        df["risk_class"] = df["severity"].apply(lambda s: "High Risk" if s > 400 else ("Moderate Risk" if s > 200 else "Low Risk"))

    # aqi_pm25 categorical if needed
    if "aqi_pm25" not in df.columns or df["aqi_pm25"].isna().all():
        def aqi_label(v):
            try:
                if pd.isna(v): return "Unknown"
                v = float(v)
            except Exception:
                return "Unknown"
            if v <= 50: return "Good"
            if 51 <= v <= 100: return "Moderate"
            if 101 <= v <= 200: return "Unhealthy"
            if 201 <= v <= 300: return "Very Unhealthy"
            return "Hazardous"
        df["aqi_pm25"] = df["pm2_5"].apply(aqi_label)

    return df

# ---------- diagnostics ----------
def run_diagnostics(df: pd.DataFrame):
    logging.info("DIAGNOSTICS: total rows=%d", len(df))
    logging.info("DIAGNOSTICS: city counts:\n%s", df["city"].value_counts(dropna=False).to_string())
    logging.info("DIAGNOSTICS: unique city list: %s", list(df["city"].unique()))
    logging.info("DIAGNOSTICS: time range: min=%s max=%s", df["time"].min(), df["time"].max())
    # show samples
    for city in df["city"].unique()[:6]:
        sample = df.loc[df["city"]==city, ["time","pm2_5","pm10","ozone"]].sort_values("time").head(3)
        logging.info("Sample rows for %s:\n%s", city, sample.to_string(index=False))

# ---------- KPI computations ----------
def compute_kpis(df: pd.DataFrame) -> dict:
    # ensure numeric
    df = df.copy()
    for c in POLLUTANTS + ["severity"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    # city with highest avg pm2_5
    by_city_pm25 = df.groupby("city")["pm2_5"].mean().dropna()
    top_city_pm25 = by_city_pm25.idxmax() if not by_city_pm25.empty else None
    top_city_pm25_val = float(by_city_pm25.max()) if not by_city_pm25.empty else None
    # city with highest severity
    by_city_sev = df.groupby("city")["severity"].mean().dropna()
    top_city_sev = by_city_sev.idxmax() if not by_city_sev.empty else None
    top_city_sev_val = float(by_city_sev.max()) if not by_city_sev.empty else None
    # risk percentages overall
    risk_counts = df["risk_class"].value_counts(dropna=True)
    total = risk_counts.sum() if len(risk_counts)>0 else 0
    pct = {cls: float(risk_counts.get(cls,0)/total*100) if total>0 else 0.0 for cls in ["High Risk","Moderate Risk","Low Risk"]}
    # hour of day worst AQI (pm2_5)
    if df["time"].notna().any():
        temp = df[df["time"].notna()].copy()
        temp["hour"] = temp["time"].dt.hour
        hour_avg = temp.groupby("hour")["pm2_5"].mean().dropna()
        worst_hour = int(hour_avg.idxmax()) if not hour_avg.empty else None
        worst_hour_val = float(hour_avg.max()) if not hour_avg.empty else None
    else:
        worst_hour = None
        worst_hour_val = None

    kpis = {
        "city_highest_avg_pm2_5": top_city_pm25,
        "city_highest_avg_pm2_5_value": top_city_pm25_val,
        "city_highest_severity": top_city_sev,
        "city_highest_severity_value": top_city_sev_val,
        "risk_percentages": pct,
        "hour_with_worst_avg_pm2_5": worst_hour,
        "hour_with_worst_avg_pm2_5_value": worst_hour_val,
    }
    return kpis

# ---------- reporting tables ----------
def build_city_risk_distribution(df: pd.DataFrame) -> pd.DataFrame:
    counts = df.groupby(["city","risk_class"]).size().unstack(fill_value=0)
    # ensure required columns exist
    for col in ["High Risk","Moderate Risk","Low Risk"]:
        if col not in counts.columns:
            counts[col] = 0
    counts = counts.reset_index()
    counts["total_hours"] = counts[["High Risk","Moderate Risk","Low Risk"]].sum(axis=1)
    counts["pct_high"] = counts["High Risk"] / counts["total_hours"] * 100
    counts["pct_moderate"] = counts["Moderate Risk"] / counts["total_hours"] * 100
    counts["pct_low"] = counts["Low Risk"] / counts["total_hours"] * 100
    cols = ["city","High Risk","Moderate Risk","Low Risk","total_hours","pct_high","pct_moderate","pct_low"]
    for c in cols:
        if c not in counts.columns:
            counts[c] = 0
    return counts[cols]

def build_pollution_trends(df: pd.DataFrame) -> pd.DataFrame:
    df2 = df.copy()
    # ensure time parsed
    df2["time"] = pd.to_datetime(df2["time"], errors="coerce")
    cols = ["city","time","pm2_5","pm10","ozone"]
    for c in cols:
        if c not in df2.columns:
            df2[c] = np.nan
    # aggregate mean for duplicates
    grouped = df2.groupby(["city","time"], as_index=False).agg({"pm2_5":"mean","pm10":"mean","ozone":"mean"})
    return grouped.sort_values(["city","time"])

# ---------- plotting helpers ----------
def plot_histogram_pm25(df: pd.DataFrame, out_path: Path):
    plt.figure(figsize=(8,5))
    sns.histplot(df["pm2_5"].dropna(), bins=40, kde=False)
    plt.xlabel("PM2.5 (µg/m³)")
    plt.title("Histogram of PM2.5")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    logging.info("Saved histogram: %s", out_path)

def plot_risk_flags_per_city_stacked(city_risk_df: pd.DataFrame, out_path: Path):
    dfp = city_risk_df.copy().set_index("city")
    # keep order by total_hours descending
    dfp = dfp.sort_values("total_hours", ascending=False)
    ax = dfp[["High Risk","Moderate Risk","Low Risk"]].plot(kind="bar", stacked=True, figsize=(12,6), colormap="tab20")
    plt.ylabel("Hours")
    plt.title("Risk flags per city (counts of hours)")
    plt.xlabel("City")
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    logging.info("Saved stacked bar chart: %s", out_path)

def plot_hourly_pm25_per_city(trends_df: pd.DataFrame, city: str, out_path: Path):
    city_df = trends_df[trends_df["city"] == city].copy()
    if city_df.empty:
        logging.warning("No trend data for city %s", city)
        return
    city_df = city_df.sort_values("time").set_index("time")
    # resample only pm2_5 (numeric)
    series = city_df["pm2_5"].resample("h").mean()
    plt.figure(figsize=(10,4))
    plt.plot(series.index, series.values, label=city)
    plt.title(f"Hourly PM2.5 — {city}")
    plt.xlabel("time")
    plt.ylabel("PM2.5 (µg/m³)")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    logging.info("Saved per-city pm2_5 plot: %s", out_path)

def plot_hourly_pm25_top_cities(trends_df: pd.DataFrame, out_path: Path, top_n: int = 6):
    counts = trends_df["city"].value_counts().head(top_n).index.tolist()
    plt.figure(figsize=(12,6))
    for city in counts:
        city_df = trends_df[trends_df["city"]==city].copy().set_index("time").sort_index()
        if city_df.empty: continue
        series = city_df["pm2_5"].resample("h").mean()
        plt.plot(series.index, series.values, label=city)
    plt.legend()
    plt.title("Hourly PM2.5 trends (top cities)")
    plt.xlabel("time")
    plt.ylabel("PM2.5 (µg/m³)")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    logging.info("Saved combined pm2_5 trends: %s", out_path)

def plot_severity_vs_pm25(df: pd.DataFrame, out_path: Path):
    sample = df[["pm2_5","severity","city"]].dropna().sample(min(len(df), 2000), random_state=1)
    plt.figure(figsize=(8,6))
    sns.scatterplot(x="pm2_5", y="severity", hue="city", data=sample, legend='brief', s=40)
    plt.xlabel("PM2.5 (µg/m³)")
    plt.ylabel("Severity score")
    plt.title("Severity vs PM2.5 (sampled)")
    plt.legend(bbox_to_anchor=(1.05,1), loc='upper left', ncol=1)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    logging.info("Saved scatter severity vs pm2_5: %s", out_path)

# ---------- main ----------
def run_etl_analysis(limit: Optional[int] = None):
    logging.info("Starting fixed ETL analysis. USE_STAGED=%s", USE_STAGED)
    df = load_data() if USE_STAGED else load_from_supabase(limit=limit)
    logging.info("Loaded rows: %d", len(df))

    # normalize and clean
    df = ensure_schema_and_clean(df)

    # diagnostics to help detect transform issues
    run_diagnostics(df)

    # compute KPIs
    kpis = compute_kpis(df)
    # write summary metrics
    summary = {
        "metric": [
            "city_highest_avg_pm2_5",
            "city_highest_avg_pm2_5_value",
            "city_highest_severity",
            "city_highest_severity_value",
            "hour_with_worst_avg_pm2_5",
            "hour_with_worst_avg_pm2_5_value",
        ],
        "value": [
            kpis["city_highest_avg_pm2_5"],
            kpis["city_highest_avg_pm2_5_value"],
            kpis["city_highest_severity"],
            kpis["city_highest_severity_value"],
            kpis["hour_with_worst_avg_pm2_5"],
            kpis["hour_with_worst_avg_pm2_5_value"],
        ],
    }
    summary_df = pd.DataFrame(summary)
    summary_csv = PROCESSED_DIR / "summary_metrics.csv"
    summary_df.to_csv(summary_csv, index=False)
    logging.info("Saved summary metrics to %s", summary_csv)

    # city risk distribution
    city_risk_df = build_city_risk_distribution(df)
    city_risk_csv = PROCESSED_DIR / "city_risk_distribution.csv"
    city_risk_df.to_csv(city_risk_csv, index=False)
    logging.info("Saved city risk distribution to %s", city_risk_csv)

    # pollution trends
    trends_df = build_pollution_trends(df)
    trends_csv = PROCESSED_DIR / "pollution_trends.csv"
    trends_df.to_csv(trends_csv, index=False)
    logging.info("Saved pollution trends to %s", trends_csv)

    # PLOTS:
    # 1) histogram of pm2_5
    plot_histogram_pm25(df, PLOTS_DIR / "hist_pm2_5.png")

    # 2) stacked bar of risk flags per city
    plot_risk_flags_per_city_stacked(city_risk_df, PLOTS_DIR / "risk_flags_per_city_stacked.png")

    # 3) per-city hourly PM2.5 plots (one file per city)
    cities = trends_df["city"].unique()
    for city in cities:
        safe_name = city.replace(" ", "_")
        out = PER_CITY_PLOTS_DIR / f"pm2_5_{safe_name}.png"
        plot_hourly_pm25_per_city(trends_df, city, out)

    # 4) combined top cities plot
    plot_hourly_pm25_top_cities(trends_df, PLOTS_DIR / "hourly_pm2_5_top_cities.png", top_n=6)

    # 5) severity vs pm2_5 scatter
    plot_severity_vs_pm25(df, PLOTS_DIR / "severity_vs_pm2_5.png")

    logging.info("Fixed ETL analysis finished. Processed outputs: %s", PROCESSED_DIR)

if __name__ == "__main__":
    run_etl_analysis()
