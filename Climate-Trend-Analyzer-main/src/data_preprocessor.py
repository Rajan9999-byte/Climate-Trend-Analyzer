"""
============================================================
 Climate Trend Analyzer — Data Preprocessor
 File: src/data_preprocessor.py
 Purpose: Load, validate, clean, and feature-engineer
          the raw climate CSV before analysis.
============================================================
"""

import os
import pandas as pd
import numpy as np


# ─── Constants ────────────────────────────────────────────
EXPECTED_COLUMNS = [
    "Date", "City", "Year", "Month", "Day",
    "Season", "Temperature", "Rainfall",
    "Humidity", "Wind_Speed", "Pressure",
]

VALID_RANGES = {
    "Temperature": (-20, 55),
    "Rainfall":    (0, 500),
    "Humidity":    (0, 100),
    "Wind_Speed":  (0, 150),
    "Pressure":    (950, 1060),
}


# ─── Loader ───────────────────────────────────────────────
def load_data(path: str) -> pd.DataFrame:
    """Read a CSV and parse the Date column immediately."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")
    df = pd.read_csv(path, parse_dates=["Date"])
    print(f"[OK] Loaded '{os.path.basename(path)}'")
    print(f"     Shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
    return df


# ─── Validation ───────────────────────────────────────────
def validate_columns(df: pd.DataFrame) -> None:
    """Check that all required columns are present."""
    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    print("[OK] Column validation passed.")


def validate_ranges(df: pd.DataFrame) -> pd.DataFrame:
    """Clip out-of-range numeric values and add Out_of_Range flag."""
    df = df.copy()
    out_flag = pd.Series(False, index=df.index)
    for col, (lo, hi) in VALID_RANGES.items():
        if col in df.columns:
            bad = (df[col] < lo) | (df[col] > hi)
            if bad.sum():
                print(f"  [!] {col}: {bad.sum()} out-of-range values clipped.")
            df[col] = df[col].clip(lo, hi)
            out_flag |= bad
    df["Out_of_Range"] = out_flag
    return df


# ─── Missing Value Handling ────────────────────────────────
def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Numeric  → 7-day rolling median, then global median fallback.
    Category → forward-fill then back-fill.
    """
    df = df.copy()
    total = df.isnull().sum().sum()
    print(f"\n[>>] Missing cells before cleaning: {total}")

    for col in df.select_dtypes(include=np.number).columns:
        if df[col].isnull().any():
            df[col] = df[col].fillna(
                df[col].rolling(7, min_periods=1, center=True).median()
            )
            df[col] = df[col].fillna(df[col].median())

    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].ffill().bfill()

    print(f"[OK] Missing cells after  cleaning: {df.isnull().sum().sum()}")
    return df


# ─── Duplicate Removal ────────────────────────────────────
def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Drop duplicate (Date, City) pairs."""
    before = len(df)
    df = df.drop_duplicates(subset=["Date", "City"])
    removed = before - len(df)
    if removed:
        print(f"[!] Removed {removed} duplicate rows.")
    else:
        print("[OK] No duplicates found.")
    return df


# ─── Feature Engineering ──────────────────────────────────
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add derived time and climate features.

    Uses .transform() throughout instead of groupby().apply() to
    avoid a Pandas 2.x issue where the group-key column (City) can
    be dropped from the result of apply().

    New columns
    -----------
    Week_of_Year, Quarter, Decade
    Temp_7day_MA, Temp_30day_MA, Rain_7day_Sum
    Temp_Anomaly_Std, Rain_Anomaly_Std
    Heat_Index, Is_Rainy_Day, Is_Extreme_Rain, Dry_Spell
    """
    df = df.copy().sort_values(["City", "Date"]).reset_index(drop=True)

    # ── 1. Time features ──────────────────────────────────
    df["Week_of_Year"] = df["Date"].dt.isocalendar().week.astype(int)
    df["Quarter"]      = df["Date"].dt.quarter
    df["Decade"]       = (df["Year"] // 10) * 10

    # ── 2. Rolling metrics (transform = no column-loss risk) ─
    city_grp = df.groupby("City", sort=False)

    df["Temp_7day_MA"]  = city_grp["Temperature"].transform(
        lambda x: x.rolling(7,  min_periods=1).mean())
    df["Temp_30day_MA"] = city_grp["Temperature"].transform(
        lambda x: x.rolling(30, min_periods=1).mean())
    df["Rain_7day_Sum"] = city_grp["Rainfall"].transform(
        lambda x: x.rolling(7,  min_periods=1).sum())

    # ── 3. Monthly anomaly scores ─────────────────────────
    group_cols = ["City", "Month"] if "City" in df.columns else ["Month"]

    monthly = (
        df.groupby(group_cols)[["Temperature", "Rainfall"]]
        .agg(["mean", "std"])
        .reset_index()
    )
    if "City" in df.columns:
        monthly.columns = [
            "City", "Month",
            "Temp_Monthly_Mean", "Temp_Monthly_Std",
            "Rain_Monthly_Mean", "Rain_Monthly_Std",
        ]
    else:
        monthly.columns = [
            "Month",
            "Temp_Monthly_Mean", "Temp_Monthly_Std",
            "Rain_Monthly_Mean", "Rain_Monthly_Std",
        ]

    df = df.merge(monthly, on=group_cols, how="left")

    df["Temp_Anomaly_Std"] = (
        (df["Temperature"] - df["Temp_Monthly_Mean"])
        / df["Temp_Monthly_Std"].replace(0, np.nan)
    ).round(3)

    df["Rain_Anomaly_Std"] = (
        (df["Rainfall"] - df["Rain_Monthly_Mean"])
        / df["Rain_Monthly_Std"].replace(0, np.nan)
    ).round(3)

    # ── 4. Heat Index (Rothfusz simplified, °C) ───────────
    T = df["Temperature"]
    H = df["Humidity"]
    df["Heat_Index"] = (
        -8.78469475556
        + 1.61139411      * T
        + 2.33854883889   * H
        - 0.14611605      * T * H
        - 0.012308094     * T ** 2
        - 0.0164248277778 * H ** 2
        + 0.002211732     * T ** 2 * H
        + 0.00072546      * T * H ** 2
        - 0.000003582     * T ** 2 * H ** 2
    ).round(2)

    # ── 5. Binary flags ───────────────────────────────────
    df["Is_Rainy_Day"]    = (df["Rainfall"] > 2.5).astype(int)
    df["Is_Extreme_Rain"] = (df["Rainfall"] > 100).astype(int)

    # ── 6. Dry spell counter (transform = City-safe) ──────
    def _dry_spell(rain_series: pd.Series) -> pd.Series:
        counter, streak = [], 0
        for rain in rain_series:
            streak = streak + 1 if rain <= 1.0 else 0
            counter.append(streak)
        return pd.Series(counter, index=rain_series.index)

    df["Dry_Spell"] = df.groupby("City", sort=False)["Rainfall"].transform(
        _dry_spell)

    print(f"[OK] Feature engineering complete. Shape: {df.shape}")
    return df


# ─── Main preprocessing pipeline ─────────────────────────
def preprocess(path: str, save_path: str = None) -> pd.DataFrame:
    """
    Full pipeline: Load → Validate → Clip → Missing → Deduplicate → Features
    """
    print("\n" + "=" * 55)
    print("  PREPROCESSING PIPELINE")
    print("=" * 55)

    df = load_data(path)
    validate_columns(df)
    df = validate_ranges(df)
    df = handle_missing_values(df)
    df = remove_duplicates(df)
    df = engineer_features(df)

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        df.to_csv(save_path, index=False)
        print(f"\n[OK] Processed data saved -> {save_path}")

    print("\n[Summary after preprocessing]")
    print(df[["Temperature", "Rainfall", "Humidity", "Heat_Index"]].describe().round(2))
    return df


# ── Standalone run ────────────────────────────────────────
if __name__ == "__main__":
    BASE      = os.path.dirname(os.path.dirname(__file__))
    raw_path  = os.path.join(BASE, "data", "raw",       "climate_mumbai.csv")
    proc_path = os.path.join(BASE, "data", "processed", "climate_mumbai_processed.csv")

    df = preprocess(raw_path, proc_path)
    print("\n[First 5 rows of processed data]")
    print(df.head().to_string())
