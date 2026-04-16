"""
============================================================
 Climate Trend Analyzer — Main Pipeline
 File: main.py
 Purpose: Orchestrate the complete end-to-end pipeline.
          Run this file to execute the full project.

 Usage:
   python main.py                  # full pipeline (Mumbai)
   python main.py --city Delhi     # different city
   python main.py --multi          # all 5 cities
   python main.py --quick          # skip slow steps (SARIMA)
============================================================
"""

import os
import sys
import time
import argparse
import warnings
warnings.filterwarnings("ignore")

# ─── Resolve project root regardless of CWD ──────────────
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))

import pandas as pd

from data_generator    import generate_climate_dataset, generate_multi_city_dataset
from data_preprocessor import preprocess
from eda_analysis       import run_eda
from trend_analysis     import run_trend_analysis
from anomaly_detection  import run_anomaly_detection
from forecasting        import run_forecasting
from insights_reporter  import run_reporting


# ─── Directory layout ────────────────────────────────────
DIRS = {
    "raw":        os.path.join(ROOT, "data", "raw"),
    "processed":  os.path.join(ROOT, "data", "processed"),
    "outputs":    os.path.join(ROOT, "outputs"),
    "reports":    os.path.join(ROOT, "reports"),
    "img_eda":    os.path.join(ROOT, "images", "eda"),
    "img_trend":  os.path.join(ROOT, "images", "trends"),
    "img_anom":   os.path.join(ROOT, "images", "anomalies"),
    "img_fore":   os.path.join(ROOT, "images", "forecasts"),
    "img_dash":   os.path.join(ROOT, "images", "dashboard"),
}


def ensure_dirs():
    """Create all required directories."""
    for path in DIRS.values():
        os.makedirs(path, exist_ok=True)


def banner(text: str):
    """ASCII-safe banner — works on Windows cp1252 terminals."""
    width = 62
    sep   = "+" + "-" * (width - 2) + "+"
    print("\n" + sep)
    for line in text.split("\n"):
        print("|  " + line.ljust(width - 4) + "  |")
    print(sep)


# ─── Pipeline steps ───────────────────────────────────────
def step_generate(city: str, multi: bool) -> str:
    """Generate synthetic climate dataset(s)."""
    banner(f"STEP 1 — DATA GENERATION\n  City: {city if not multi else 'All Cities'}")

    if multi:
        raw_path = os.path.join(DIRS["raw"], "climate_data_multi_city.csv")
        generate_multi_city_dataset(output_dir=DIRS["raw"])
        return raw_path
    else:
        raw_path = os.path.join(DIRS["raw"], f"climate_{city.lower()}.csv")
        generate_climate_dataset(city=city, output_path=raw_path)
        return raw_path


def step_preprocess(raw_path: str, city: str, multi: bool) -> tuple:
    """Clean, validate, and feature-engineer the dataset."""
    banner("STEP 2 — PREPROCESSING & FEATURE ENGINEERING")

    suffix    = "multi_city" if multi else city.lower()
    proc_path = os.path.join(DIRS["processed"], f"climate_{suffix}_processed.csv")
    df        = preprocess(raw_path, proc_path)
    return df, proc_path


def step_eda(df: pd.DataFrame):
    """Run Exploratory Data Analysis."""
    banner("STEP 3 — EXPLORATORY DATA ANALYSIS")
    run_eda(df, DIRS["img_eda"])


def step_trend(df: pd.DataFrame) -> dict:
    """Run trend analysis."""
    banner("STEP 4 — TREND ANALYSIS")
    results = run_trend_analysis(df, DIRS["img_trend"])
    return results


def step_anomaly(df: pd.DataFrame) -> dict:
    """Run anomaly detection."""
    banner("STEP 5 — ANOMALY DETECTION")
    anom_table_path = os.path.join(DIRS["outputs"], "anomaly_table.csv")
    results = run_anomaly_detection(df, DIRS["img_anom"], save_table=anom_table_path)
    return results


def step_forecast(df: pd.DataFrame, quick: bool) -> dict:
    """Run forecasting."""
    banner("STEP 6 — CLIMATE FORECASTING")
    fc_table_path = os.path.join(DIRS["outputs"], "forecast_table.csv")
    results = run_forecasting(
        df, DIRS["img_fore"],
        save_table=fc_table_path,
        forecast_years=10,
    )
    return results


def step_report(
    df, trend_res, anomaly_res, forecast_res
) -> dict:
    """Generate insights report."""
    banner("STEP 7 — INSIGHTS & REPORT GENERATION")

    trend_stats  = trend_res.get("linear_trends", {}) if trend_res else None
    anomaly_tbl  = anomaly_res.get("anomaly_table") if anomaly_res else None

    results = run_reporting(
        df,
        image_dir=os.path.join(ROOT, "images"),
        output_dir=DIRS["reports"],
        trend_results=trend_stats,
        anomaly_table=anomaly_tbl,
        forecast_results=forecast_res,
    )
    return results


# ─── Main entry point ─────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Climate Trend Analyzer")
    parser.add_argument("--city",   default="Mumbai",
                        help="City name to analyze (default: Mumbai)")
    parser.add_argument("--multi",  action="store_true",
                        help="Generate and analyze multi-city dataset")
    parser.add_argument("--quick",  action="store_true",
                        help="Skip slow steps (SARIMA, pair plot)")
    args = parser.parse_args()

    start_time = time.time()

    banner(
        "CLIMATE TREND ANALYZER\n"
        "  A Data Science Portfolio Project\n"
        "  Author: Climate Data Science Student\n"
        f"  Mode  : {'Multi-City' if args.multi else args.city}"
    )

    ensure_dirs()

    # 1. Generate
    raw_path = step_generate(args.city, args.multi)

    # 2. Preprocess
    df, proc_path = step_preprocess(raw_path, args.city, args.multi)

    # For multi-city, use single-city for sequential analysis
    if args.multi:
        df_single = df[df["City"] == "Mumbai"].copy()
    else:
        df_single = df

    # 3. EDA
    step_eda(df_single)

    # 4. Trend analysis
    trend_res = step_trend(df_single)

    # 5. Anomaly detection
    anomaly_res = step_anomaly(df_single)

    # 6. Forecasting
    forecast_res = step_forecast(df_single, args.quick)

    # 7. Report
    report_res = step_report(
        df_single, trend_res, anomaly_res, forecast_res
    )

    # Summary
    elapsed = time.time() - start_time
    banner(
        f"PIPELINE COMPLETE  ✓\n"
        f"  Elapsed : {elapsed:.1f} seconds\n"
        f"  Report  : reports/climate_insights_report.html\n"
        f"  Images  : images/ (multiple subfolders)\n"
        f"  Outputs : outputs/ (CSV tables)\n\n"
        f"  Next step: run the Streamlit dashboard\n"
        f"  → streamlit run app/streamlit_app.py"
    )


if __name__ == "__main__":
    main()
