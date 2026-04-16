"""
============================================================
 Climate Trend Analyzer — Anomaly Detection Module
 File: src/anomaly_detection.py
 Purpose: Detect climate anomalies using Z-score, IQR,
          Isolation Forest, and rolling-window methods.
          Generates anomaly tables and visualizations.
============================================================
"""

import os
import warnings
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

plt.rcParams.update({
    "figure.dpi": 150, "figure.facecolor": "#0d1117",
    "axes.facecolor": "#161b22", "axes.edgecolor": "#30363d",
    "axes.labelcolor": "#c9d1d9", "axes.titlecolor": "#e6edf3",
    "xtick.color": "#8b949e", "ytick.color": "#8b949e",
    "grid.color": "#21262d", "grid.linewidth": 0.6,
    "text.color": "#c9d1d9", "legend.facecolor": "#161b22",
    "legend.edgecolor": "#30363d", "legend.labelcolor": "#c9d1d9",
})
COLORS = {
    "normal":     "#58a6ff",
    "heat":       "#f78166",
    "drought":    "#ffa657",
    "flood":      "#3fb950",
    "iso_forest": "#d2a8ff",
    "zscore":     "#79c0ff",
    "iqr":        "#56d364",
}


def _save(fig, output_dir, filename):
    os.makedirs(output_dir, exist_ok=True)
    p = os.path.join(output_dir, filename)
    fig.savefig(p, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  [✓] Saved → {filename}")
    return p


# ──────────────────────────────────────────────────────────
# 1. Z-Score Anomaly Detection
# ──────────────────────────────────────────────────────────
def detect_zscore_anomalies(
    df: pd.DataFrame,
    column: str = "Temperature",
    threshold: float = 3.0,
) -> pd.DataFrame:
    """
    Flag rows where |Z-score| > threshold.

    Parameters
    ----------
    df        : processed DataFrame
    column    : variable to test
    threshold : Z-score cutoff (default 3.0 = 99.7% CI)

    Returns
    -------
    DataFrame with added 'Z_Score' and 'Z_Anomaly' columns.
    """
    df = df.copy()
    mu  = df[column].mean()
    sig = df[column].std()
    df[f"{column}_Z"]       = ((df[column] - mu) / sig).round(3)
    df[f"{column}_Z_Anom"]  = (df[f"{column}_Z"].abs() > threshold).astype(int)

    n_anom = df[f"{column}_Z_Anom"].sum()
    print(f"  [Z-Score | {column}] threshold=±{threshold} → {n_anom} anomalies "
          f"({100*n_anom/len(df):.2f}%)")
    return df


# ──────────────────────────────────────────────────────────
# 2. IQR-Based Anomaly Detection
# ──────────────────────────────────────────────────────────
def detect_iqr_anomalies(
    df: pd.DataFrame,
    column: str = "Rainfall",
    k: float = 1.5,
) -> pd.DataFrame:
    """
    Flag values outside [Q1 - k·IQR, Q3 + k·IQR].
    """
    df = df.copy()
    Q1  = df[column].quantile(0.25)
    Q3  = df[column].quantile(0.75)
    IQR = Q3 - Q1
    lo, hi = Q1 - k * IQR, Q3 + k * IQR

    df[f"{column}_IQR_Anom"] = (
        (df[column] < lo) | (df[column] > hi)
    ).astype(int)

    n_anom = df[f"{column}_IQR_Anom"].sum()
    print(f"  [IQR | {column}] bounds=[{lo:.2f}, {hi:.2f}] → "
          f"{n_anom} anomalies ({100*n_anom/len(df):.2f}%)")
    return df


# ──────────────────────────────────────────────────────────
# 3. Isolation Forest (multivariate)
# ──────────────────────────────────────────────────────────
def detect_isolation_forest(
    df: pd.DataFrame,
    features: list = None,
    contamination: float = 0.03,
) -> pd.DataFrame:
    """
    Multivariate anomaly detection using Isolation Forest.
    Adds 'IF_Anomaly' column (1=anomaly, 0=normal).

    Parameters
    ----------
    features      : list of numeric columns to use
    contamination : expected fraction of anomalies (default 3%)
    """
    if features is None:
        features = ["Temperature", "Rainfall", "Humidity",
                    "Wind_Speed", "Pressure"]

    available = [f for f in features if f in df.columns]
    X = df[available].dropna()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    iso = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        random_state=42,
        n_jobs=-1,
    )
    preds = iso.fit_predict(X_scaled)          # −1 = anomaly, 1 = normal
    scores = iso.decision_function(X_scaled)   # more negative = more anomalous

    df = df.copy()
    df.loc[X.index, "IF_Anomaly"]      = (preds == -1).astype(int)
    df.loc[X.index, "IF_Score"]        = scores.round(4)
    df["IF_Anomaly"] = df["IF_Anomaly"].fillna(0).astype(int)

    n_anom = df["IF_Anomaly"].sum()
    print(f"  [Isolation Forest] features={available} "
          f"→ {n_anom} anomalies detected ({100*n_anom/len(df):.2f}%)")
    return df


# ──────────────────────────────────────────────────────────
# 4. Rolling Z-Score (adaptive window)
# ──────────────────────────────────────────────────────────
def detect_rolling_anomaly(
    df: pd.DataFrame,
    column: str = "Temperature",
    window: int = 30,
    threshold: float = 2.5,
) -> pd.DataFrame:
    """
    Flag days where value deviates > threshold standard deviations
    from the rolling mean (captures local context).
    """
    df = df.copy().sort_values("Date")
    roll_mean = df[column].rolling(window, min_periods=1).mean()
    roll_std  = df[column].rolling(window, min_periods=1).std().replace(0, np.nan)

    df[f"{column}_Roll_Z"]    = ((df[column] - roll_mean) / roll_std).round(3)
    df[f"{column}_Roll_Anom"] = (df[f"{column}_Roll_Z"].abs() > threshold).astype(int)

    n_anom = df[f"{column}_Roll_Anom"].sum()
    print(f"  [Rolling Z | {column}] window={window}d, "
          f"threshold=±{threshold} → {n_anom} anomalies")
    return df


# ──────────────────────────────────────────────────────────
# 5. Build Anomaly Summary Table
# ──────────────────────────────────────────────────────────
def build_anomaly_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compile all detected anomalies (from any method)
    into a clean summary table, sorted by date.
    """
    flag_cols = [c for c in df.columns if c.endswith("_Anom") or c == "IF_Anomaly"]
    if not flag_cols:
        print("  [!] No anomaly columns found. Run detection first.")
        return pd.DataFrame()

    # Union of all anomaly flags
    anom_mask = df[flag_cols].any(axis=1)
    anom_df = df[anom_mask].copy()

    keep = ["Date", "City", "Year", "Month", "Season",
            "Temperature", "Rainfall", "Humidity"]
    if "Anomaly_Label" in df.columns:
        keep.append("Anomaly_Label")
    keep += flag_cols

    keep = [c for c in keep if c in anom_df.columns]
    anom_df = anom_df[keep].sort_values("Date").reset_index(drop=True)

    print(f"\n[Anomaly Summary] Total anomalous days: {len(anom_df):,} "
          f"({100*len(anom_df)/len(df):.2f}% of dataset)")
    return anom_df


# ──────────────────────────────────────────────────────────
# 6. Visualisations
# ──────────────────────────────────────────────────────────
def plot_zscore_anomalies(df: pd.DataFrame, output_dir: str) -> str:
    """Time-series with Z-score anomalies highlighted."""
    col = "Temperature"
    flag = f"{col}_Z_Anom"
    if flag not in df.columns:
        print(f"  [!] Run detect_zscore_anomalies first.")
        return None

    d = df.sort_values("Date")
    fig, axes = plt.subplots(2, 1, figsize=(16, 8), sharex=True)
    fig.suptitle("Z-Score Anomaly Detection — Temperature",
                 fontsize=13, fontweight="bold", color="#e6edf3")

    # Top: temperature with anomalies
    ax = axes[0]
    ax.plot(d["Date"], d[col], color="#30363d", linewidth=0.5, alpha=0.7)
    ax.scatter(d[d[flag] == 1]["Date"],
               d[d[flag] == 1][col],
               color=COLORS["heat"], s=12, zorder=5, label="Anomaly")
    ax.set_ylabel("Temperature (°C)", fontsize=10)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.2)

    # Bottom: Z-score series
    ax2 = axes[1]
    z_col = f"{col}_Z"
    ax2.plot(d["Date"], d[z_col], color=COLORS["zscore"],
             linewidth=0.7, alpha=0.85)
    ax2.axhline(3,  color=COLORS["heat"], linestyle="--",
                linewidth=1.2, label="+3σ")
    ax2.axhline(-3, color=COLORS["heat"], linestyle="--", linewidth=1.2)
    ax2.axhline(0,  color="#8b949e", linestyle="-",  linewidth=0.5)
    ax2.set_ylabel("Z-Score", fontsize=10)
    ax2.set_xlabel("Date", fontsize=11)
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.2)

    fig.tight_layout()
    return _save(fig, output_dir, "anomaly_01_zscore.png")


def plot_isolation_forest(df: pd.DataFrame, output_dir: str) -> str:
    """Scatter plot coloured by Isolation Forest decision."""
    if "IF_Anomaly" not in df.columns:
        print("  [!] Run detect_isolation_forest first.")
        return None

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Isolation Forest — Multivariate Anomaly Detection",
                 fontsize=13, fontweight="bold", color="#e6edf3")

    for ax, (xcol, ycol) in zip(
        axes, [("Temperature", "Rainfall"), ("Humidity", "Temperature")]
    ):
        normal = df[df["IF_Anomaly"] == 0]
        anom   = df[df["IF_Anomaly"] == 1]
        ax.scatter(normal[xcol], normal[ycol],
                   c=COLORS["normal"], s=4, alpha=0.35, label="Normal")
        ax.scatter(anom[xcol], anom[ycol],
                   c=COLORS["iso_forest"], s=18, alpha=0.9, label="Anomaly", zorder=5)
        ax.set_xlabel(xcol, fontsize=10)
        ax.set_ylabel(ycol, fontsize=10)
        ax.set_title(f"{xcol} vs {ycol}", fontsize=11)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.2)

    fig.tight_layout()
    return _save(fig, output_dir, "anomaly_02_isolation_forest.png")


def plot_anomaly_calendar(df: pd.DataFrame, output_dir: str) -> str:
    """
    Bar chart: number of anomalous days per year,
    stacked by event type (if Anomaly_Label exists).
    """
    if "Anomaly_Label" in df.columns:
        yearly = (
            df[df["Anomaly_Label"] != "Normal"]
            .groupby(["Year", "Anomaly_Label"])
            .size()
            .unstack(fill_value=0)
            .reset_index()
        )
        labels = [c for c in ["Heat Wave", "Drought", "Flood Event"]
                  if c in yearly.columns]
        clrs   = [COLORS["heat"], COLORS["drought"], COLORS["flood"]]

        fig, ax = plt.subplots(figsize=(14, 5))
        bottom  = np.zeros(len(yearly))
        for lbl, clr in zip(labels, clrs):
            if lbl in yearly.columns:
                ax.bar(yearly["Year"], yearly[lbl],
                       bottom=bottom, color=clr,
                       alpha=0.85, label=lbl, edgecolor="#0d1117", linewidth=0.4)
                bottom += yearly[lbl].values

        ax.set_title("Annual Anomalous Event Count by Type",
                     fontsize=13, fontweight="bold")
        ax.set_ylabel("Days with Anomaly", fontsize=10)
        ax.set_xlabel("Year", fontsize=10)
        ax.legend(fontsize=9)
        ax.grid(True, axis="y", alpha=0.3)
        fig.tight_layout()
    else:
        # Generic Union anomaly bar chart
        flag_cols = [c for c in df.columns if c.endswith("_Anom") or c == "IF_Anomaly"]
        anom_mask = df[flag_cols].any(axis=1)
        yearly = df[anom_mask].groupby("Year").size().reset_index(name="Anomaly_Count")

        fig, ax = plt.subplots(figsize=(14, 5))
        ax.bar(yearly["Year"], yearly["Anomaly_Count"],
               color=COLORS["iso_forest"], alpha=0.85, edgecolor="#0d1117")
        ax.set_title("Annual Anomaly Count", fontsize=13, fontweight="bold")
        ax.set_ylabel("Days with Anomaly", fontsize=10)
        ax.grid(True, axis="y", alpha=0.3)
        fig.tight_layout()

    return _save(fig, output_dir, "anomaly_03_annual_events.png")


def plot_temperature_extremes(df: pd.DataFrame, output_dir: str) -> str:
    """
    Violin plot: temperature distribution per year,
    highlighting extreme quantiles.
    """
    years = sorted(df["Year"].unique())
    data_by_year = [df[df["Year"] == y]["Temperature"].dropna().values
                    for y in years]

    fig, ax = plt.subplots(figsize=(18, 6))
    parts = ax.violinplot(data_by_year, positions=list(range(len(years))),
                          showmedians=True, showextrema=True)

    for i, pc in enumerate(parts["bodies"]):
        pc.set_facecolor(PALETTE_GRAD(i / len(years)))
        pc.set_alpha(0.7)

    ax.set_xticks(range(len(years)))
    ax.set_xticklabels([str(y) for y in years], rotation=45, fontsize=8)
    ax.set_title("Temperature Distribution Per Year (Violin)",
                 fontsize=13, fontweight="bold")
    ax.set_ylabel("Temperature (°C)", fontsize=10)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    return _save(fig, output_dir, "anomaly_04_temp_violin.png")


def PALETTE_GRAD(t):
    """Blue → red gradient from t ∈ [0,1]."""
    r = int(88 + (247 - 88) * t)
    g = int(166 - (166 - 129) * t)
    b = int(255 - (255 - 102) * t)
    return f"#{r:02x}{g:02x}{b:02x}"


# ──────────────────────────────────────────────────────────
# Full anomaly detection pipeline
# ──────────────────────────────────────────────────────────
def run_anomaly_detection(
    df: pd.DataFrame,
    output_dir: str,
    save_table: str = None,
) -> dict:
    """
    Run all anomaly detection methods and save outputs.

    Returns
    -------
    dict with enriched DataFrame and anomaly summary table.
    """
    print("\n" + "="*55)
    print("  ANOMALY DETECTION")
    print("="*55)

    print("\n[Method 1] Z-Score (Temperature):")
    df = detect_zscore_anomalies(df, "Temperature", threshold=3.0)

    print("\n[Method 2] IQR (Rainfall):")
    df = detect_iqr_anomalies(df, "Rainfall", k=1.5)

    print("\n[Method 3] Isolation Forest (multivariate):")
    df = detect_isolation_forest(df, contamination=0.03)

    print("\n[Method 4] Rolling Z-Score (Temperature, 30d):")
    df = detect_rolling_anomaly(df, "Temperature", window=30, threshold=2.5)

    print("\n[Building anomaly summary table…]")
    anom_table = build_anomaly_table(df)

    if save_table:
        os.makedirs(os.path.dirname(save_table), exist_ok=True)
        anom_table.to_csv(save_table, index=False)
        print(f"[✓] Anomaly table saved → {save_table}")

    print("\n[Generating anomaly plots…]")
    saved = []
    saved.append(plot_zscore_anomalies(df, output_dir))
    saved.append(plot_isolation_forest(df, output_dir))
    saved.append(plot_anomaly_calendar(df, output_dir))
    saved.append(plot_temperature_extremes(df, output_dir))

    print(f"\n[✓] Anomaly detection complete — {len([s for s in saved if s])} figures saved.")
    return {"df_with_flags": df, "anomaly_table": anom_table}


# ── Standalone ────────────────────────────────────────────
if __name__ == "__main__":
    BASE  = os.path.dirname(os.path.dirname(__file__))
    proc  = os.path.join(BASE, "data", "processed", "climate_mumbai_processed.csv")
    imgs  = os.path.join(BASE, "images", "anomalies")
    table = os.path.join(BASE, "outputs",  "anomaly_table.csv")

    df = pd.read_csv(proc, parse_dates=["Date"])
    results = run_anomaly_detection(df, imgs, save_table=table)
    print(results["anomaly_table"].head(10).to_string())
