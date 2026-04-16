"""
============================================================
 Climate Trend Analyzer — Synthetic Dataset Generator
 File: src/data_generator.py
 Purpose: Generate realistic synthetic climate data for
          analysis, trend detection, and forecasting.
============================================================
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import os

# ─── Reproducibility ─────────────────────────────────────
np.random.seed(42)


def generate_climate_dataset(
    start_year: int = 2000,
    end_year: int = 2026,
    city: str = "Mumbai",
    output_path: str = None,
) -> pd.DataFrame:
    """
    Generate a daily synthetic climate dataset that mimics
    real-world patterns:
      • Long-term global warming trend (+0.03 °C/year)
      • Seasonal temperature cycles (sine wave)
      • Monsoon / dry season rainfall regime
      • Humidity correlated with rainfall
      • Realistic noise on every variable
      • Injected climate anomalies (heat waves, droughts, floods)

    Parameters
    ----------
    start_year : int  — First year of data
    end_year   : int  — Last year of data (inclusive)
    city       : str  — Label for the location column
    output_path: str  — If given, saves CSV to this path

    Returns
    -------
    pd.DataFrame  — One row per day
    """

    # ── 1. Date range ─────────────────────────────────────
    dates = pd.date_range(
        start=f"{start_year}-01-01",
        end=f"{end_year}-12-31",
        freq="D",
    )
    n = len(dates)

    # ── 2. Helper arrays ──────────────────────────────────
    day_of_year = np.array([d.timetuple().tm_yday for d in dates])
    year_fraction = np.array(
        [(d - dates[0]).days / 365.25 for d in dates]
    )  # years elapsed since start

    # ── 3. Temperature (°C) ───────────────────────────────
    base_temp = 27.0                          # baseline mean (Mumbai-like)
    warming_trend = 0.03 * year_fraction      # ~0.03 °C/year warming signal
    seasonal_cycle = 6.0 * np.sin(           # ±6 °C seasonal swing
        2 * np.pi * (day_of_year - 15) / 365
    )
    temp_noise = np.random.normal(0, 1.5, n) # daily random noise

    temperature = base_temp + warming_trend + seasonal_cycle + temp_noise
    temperature = np.clip(temperature, 10, 48)  # physical bounds

    # ── 4. Rainfall (mm) ──────────────────────────────────
    # Monsoon peaks June–September (day 152–273)
    monsoon_signal = np.where(
        (day_of_year >= 152) & (day_of_year <= 273),
        np.random.exponential(8, n),          # heavy monsoon rains
        np.random.exponential(0.5, n),        # dry season drizzle
    )
    rainfall = np.clip(monsoon_signal, 0, 300)

    # ── 5. Humidity (%) ───────────────────────────────────
    base_humidity = 70.0
    humidity_from_rain = 0.08 * rainfall      # rain raises humidity
    humidity_seasonal = 10 * np.sin(         # seasonal swing
        2 * np.pi * (day_of_year - 60) / 365
    )
    humidity_noise = np.random.normal(0, 4, n)
    humidity = base_humidity + humidity_from_rain + humidity_seasonal + humidity_noise
    humidity = np.clip(humidity, 20, 100)

    # ── 6. Wind Speed (km/h) ──────────────────────────────
    wind_speed = np.abs(np.random.normal(18, 7, n))
    wind_speed = np.clip(wind_speed, 0, 80)

    # ── 7. Pressure (hPa) ────────────────────────────────
    pressure = np.random.normal(1010, 8, n)
    pressure = np.clip(pressure, 970, 1040)

    # ── 8. Inject Anomalies ───────────────────────────────
    anomaly_flag = np.zeros(n, dtype=int)

    # --- Heat waves (sustained high temp) ----------------
    heat_wave_starts = [
        "2003-05-15", "2007-06-01", "2010-05-20",
        "2015-05-28", "2019-06-10", "2022-04-25",
    ]
    for hw in heat_wave_starts:
        try:
            idx = dates.get_loc(hw)
            duration = np.random.randint(7, 18)
            temperature[idx: idx + duration] += np.random.uniform(4, 8)
            anomaly_flag[idx: idx + duration] = 1
        except KeyError:
            pass

    # --- Drought periods (near-zero rain for weeks) ------
    drought_starts = ["2002-07-01", "2009-08-15", "2017-07-20"]
    for ds in drought_starts:
        try:
            idx = dates.get_loc(ds)
            duration = np.random.randint(14, 30)
            rainfall[idx: idx + duration] *= 0.05
            anomaly_flag[idx: idx + duration] = 2
        except KeyError:
            pass

    # --- Flood events (extreme rainfall) -----------------
    flood_starts = ["2005-07-26", "2013-06-15", "2020-08-05"]
    for fs in flood_starts:
        try:
            idx = dates.get_loc(fs)
            duration = np.random.randint(3, 7)
            rainfall[idx: idx + duration] += np.random.uniform(80, 200)
            anomaly_flag[idx: idx + duration] = 3
        except KeyError:
            pass

    # ── 9. Derived columns ───────────────────────────────
    season_map = {1: "Winter", 2: "Winter", 3: "Spring",
                  4: "Spring",  5: "Summer", 6: "Monsoon",
                  7: "Monsoon", 8: "Monsoon", 9: "Monsoon",
                  10: "Autumn", 11: "Autumn", 12: "Winter"}
    season = [season_map[d.month] for d in dates]

    anomaly_label_map = {0: "Normal", 1: "Heat Wave",
                         2: "Drought",  3: "Flood Event"}
    anomaly_label = [anomaly_label_map[a] for a in anomaly_flag]

    # ── 10. Assemble DataFrame ────────────────────────────
    df = pd.DataFrame({
        "Date":          dates,
        "City":          city,
        "Year":          [d.year  for d in dates],
        "Month":         [d.month for d in dates],
        "Day":           [d.day   for d in dates],
        "Season":        season,
        "Temperature":   np.round(temperature, 2),
        "Rainfall":      np.round(rainfall,    2),
        "Humidity":      np.round(humidity,    1),
        "Wind_Speed":    np.round(wind_speed,  1),
        "Pressure":      np.round(pressure,    1),
        "Anomaly_Flag":  anomaly_flag,
        "Anomaly_Label": anomaly_label,
    })

    # ── 11. Optional save ─────────────────────────────────
    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        df.to_csv(output_path, index=False)
        print(f"[✓] Dataset saved → {output_path}")
        print(f"    Rows: {len(df):,} | Columns: {df.shape[1]}")

    return df


def generate_multi_city_dataset(
    cities: list = None,
    start_year: int = 2000,
    end_year: int = 2026,
    output_dir: str = None,
) -> pd.DataFrame:
    """
    Generate climate data for multiple cities across India and
    concatenate into a single DataFrame.
    """
    if cities is None:
        cities = [
            "Mumbai", "Delhi", "Chennai", "Kolkata", "Bangalore",
            "Hyderabad", "Pune", "Ahmedabad", "Surat", "Jaipur",
            "Lucknow", "Kanpur", "Nagpur", "Indore", "Bhopal",
            "Patna", "Vadodara", "Ghaziabad", "Ludhiana", "Agra",
            "Nashik", "Faridabad", "Meerut", "Rajkot", "Srinagar",
            "Guwahati", "Kochi", "Bhubaneswar", "Dehradun"
        ]

    # City-specific temperature offsets (°C from Mumbai baseline)
    city_offsets = {
        "Mumbai":    0.0,
        "Delhi":     2.5,   # Hotter summers, colder winters 
        "Chennai":   1.5,
        "Kolkata":   0.5,
        "Bangalore": -4.0,  # Cooler due to elevation
        "Hyderabad": 0.5,
        "Pune":      -2.0,
        "Ahmedabad": 3.0,
        "Surat":     1.0,
        "Jaipur":    4.0,   # Desert proximity
        "Lucknow":   1.5,
        "Kanpur":    1.5,
        "Nagpur":    2.5,
        "Indore":    -0.5,
        "Bhopal":    -0.5,
        "Patna":     1.0,
        "Vadodara":  2.0,
        "Ghaziabad": 2.2,
        "Ludhiana":  1.8,
        "Agra":      2.5,
        "Nashik":    -1.5,
        "Faridabad": 2.3,
        "Meerut":    1.5,
        "Rajkot":    3.5,
        "Srinagar":  -12.0, # Himalayan climate
        "Guwahati":  -2.5,  # North East
        "Kochi":     0.5,   # Coastal South
        "Bhubaneswar": 1.0,
        "Dehradun":  -5.0,  # Foothills
    }

    all_dfs = []
    for city in cities:
        print(f"[>>] Generating data for {city}...")
        df = generate_climate_dataset(start_year, end_year, city)
        offset = city_offsets.get(city, 0.0)
        df["Temperature"] = np.round(df["Temperature"] + offset, 2)
        all_dfs.append(df)

    combined = pd.concat(all_dfs, ignore_index=True)

    if output_dir:
        path = os.path.join(output_dir, "climate_data_multi_city.csv")
        os.makedirs(output_dir, exist_ok=True)
        combined.to_csv(path, index=False)
        print(f"\n[✓] Multi-city dataset saved → {path}")
        print(f"    Total rows: {len(combined):,}")

    return combined


# ── Run standalone ────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("  Climate Trend Analyzer — Data Generator")
    print("=" * 55)

    output_dir = os.path.join(
        os.path.dirname(__file__), "..", "data", "raw"
    )

    # Single city dataset
    df_single = generate_climate_dataset(
        start_year=2000,
        end_year=2026,
        city="Mumbai",
        output_path=os.path.join(output_dir, "climate_mumbai.csv"),
    )

    # Multi-city dataset
    df_multi = generate_multi_city_dataset(
        output_dir=output_dir
    )

    print("\n[Sample — first 5 rows]")
    print(df_single.head().to_string())
    print("\n[Data Types]")
    print(df_single.dtypes)
    print("\n[Basic Statistics]")
    print(df_single[["Temperature", "Rainfall", "Humidity"]].describe())
