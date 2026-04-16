"""
============================================================
 Climate Trend Analyzer — Trend Analysis Module
 File: src/trend_analysis.py
 Purpose: Long-term trend detection using linear regression,
          Mann-Kendall test, decade comparisons, rolling
          averages, and seasonal decomposition.
============================================================
"""

import os
import warnings
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import stats

warnings.filterwarnings("ignore")

# ─── Style shared with eda_analysis (dark theme) ─────────
plt.rcParams.update({
    "figure.dpi": 150, "figure.facecolor": "#0d1117",
    "axes.facecolor": "#161b22", "axes.edgecolor": "#30363d",
    "axes.labelcolor": "#c9d1d9", "axes.titlecolor": "#e6edf3",
    "xtick.color": "#8b949e", "ytick.color": "#8b949e",
    "grid.color": "#21262d", "grid.linewidth": 0.6,
    "text.color": "#c9d1d9", "legend.facecolor": "#161b22",
    "legend.edgecolor": "#30363d", "legend.labelcolor": "#c9d1d9",
})
PALETTE = ["#58a6ff", "#3fb950", "#f78166", "#d2a8ff",
           "#ffa657", "#79c0ff", "#56d364"]


def _save(fig, output_dir, filename):
    os.makedirs(output_dir, exist_ok=True)
    p = os.path.join(output_dir, filename)
    fig.savefig(p, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  [✓] Saved → {filename}")
    return p


# ──────────────────────────────────────────────────────────
# 1. Linear Trend Analysis
# ──────────────────────────────────────────────────────────
def linear_trend(df: pd.DataFrame) -> dict:
    """
    Fit OLS linear regression  y = a·year + b  for
    Temperature, Rainfall, and Humidity.

    Returns dict with slope, intercept, R², p-value.
    """
    yearly = df.groupby("Year").agg(
        Temp=("Temperature", "mean"),
        Rain=("Rainfall",    "sum"),
        Hum=("Humidity",     "mean"),
    ).reset_index()

    results = {}
    for col in ["Temp", "Rain", "Hum"]:
        x = yearly["Year"].values
        y = yearly[col].values
        slope, intercept, r, p, se = stats.linregress(x, y)
        results[col] = {
            "slope":     round(slope, 5),
            "intercept": round(intercept, 3),
            "r_squared": round(r**2, 4),
            "p_value":   round(p, 6),
            "std_err":   round(se, 6),
            "significant": p < 0.05,
        }
        direction = "↑ increasing" if slope > 0 else "↓ decreasing"
        sig       = "✔ significant" if p < 0.05 else "✘ not significant"
        print(f"  [{col}] slope={slope:+.4f}/yr | R²={r**2:.3f} | p={p:.4f} | {direction} | {sig}")

    return results, yearly


def plot_linear_trends(df: pd.DataFrame, output_dir: str) -> str:
    """Plot yearly averages with OLS trend line for 3 variables."""
    _, yearly = linear_trend(df)

    variables = [
        ("Temp", "Mean Temperature (°C)",  PALETTE[0]),
        ("Rain", "Total Rainfall (mm)",    PALETTE[1]),
        ("Hum",  "Mean Humidity (%)",       PALETTE[2]),
    ]
    fig, axes = plt.subplots(3, 1, figsize=(14, 11), sharex=True)
    fig.suptitle("Long-Term Climate Trend Analysis (Linear OLS)",
                 fontsize=14, fontweight="bold", color="#e6edf3")

    for ax, (col, ylabel, color) in zip(axes, variables):
        x, y = yearly["Year"].values, yearly[col].values
        slope, intercept, r, p, _ = stats.linregress(x, y)

        ax.plot(x, y, color=color, linewidth=2,
                marker="o", markersize=5, alpha=0.9, label="Observed")
        ax.fill_between(x, y, y.min() * 0.95,
                        alpha=0.15, color=color)
        ax.plot(x, slope * x + intercept, "--",
                color="#f78166", linewidth=1.8,
                label=f"Trend: {slope:+.4f}/yr  |  R²={r**2:.3f}  |  p={p:.4f}")
        ax.set_ylabel(ylabel, fontsize=10)
        ax.legend(fontsize=8.5)
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Year", fontsize=11)
    fig.tight_layout()
    return _save(fig, output_dir, "trend_01_linear_trends.png")


# ──────────────────────────────────────────────────────────
# 2. Mann-Kendall Trend Test (non-parametric)
# ──────────────────────────────────────────────────────────
def mann_kendall_test(series: np.ndarray) -> dict:
    """
    Non-parametric monotonic trend test.
    Returns: trend direction, Sen's slope, p-value, z-score.
    """
    n = len(series)
    s = 0
    for i in range(n - 1):
        for j in range(i + 1, n):
            diff = series[j] - series[i]
            if diff > 0:
                s += 1
            elif diff < 0:
                s -= 1

    # Variance
    var_s = n * (n - 1) * (2 * n + 5) / 18
    if s > 0:
        z = (s - 1) / np.sqrt(var_s)
    elif s < 0:
        z = (s + 1) / np.sqrt(var_s)
    else:
        z = 0.0

    p_value = 2 * (1 - stats.norm.cdf(abs(z)))

    # Sen's slope (median of all pair-wise slopes)
    slopes = []
    for i in range(n - 1):
        for j in range(i + 1, n):
            slopes.append((series[j] - series[i]) / (j - i))
    sen_slope = float(np.median(slopes))

    if p_value < 0.05:
        trend = "increasing" if s > 0 else "decreasing"
    else:
        trend = "no significant trend"

    return {"s": s, "z": round(z, 3), "p_value": round(p_value, 5),
            "sen_slope": round(sen_slope, 5), "trend": trend}


def run_mann_kendall(df: pd.DataFrame) -> pd.DataFrame:
    """Run Mann-Kendall test on yearly temperature and rainfall."""
    yearly = df.groupby("Year").agg(
        Temp=("Temperature", "mean"),
        Rain=("Rainfall",    "sum"),
    ).reset_index()

    rows = []
    for col in ["Temp", "Rain"]:
        res = mann_kendall_test(yearly[col].values)
        res["Variable"] = col
        rows.append(res)

    mk_df = pd.DataFrame(rows)[
        ["Variable", "trend", "sen_slope", "z", "p_value", "s"]
    ]
    print("\n[Mann-Kendall Test Results]")
    print(mk_df.to_string(index=False))
    return mk_df


# ──────────────────────────────────────────────────────────
# 3. Decade-wise Comparison
# ──────────────────────────────────────────────────────────
def plot_decade_comparison(df: pd.DataFrame, output_dir: str) -> str:
    """Compare mean temperature and rainfall across decades."""
    if "Decade" not in df.columns:
        df = df.copy()
        df["Decade"] = (df["Year"] // 10) * 10

    decade_stats = df.groupby("Decade").agg(
        Avg_Temp=("Temperature", "mean"),
        Total_Rain=("Rainfall", "sum"),
        Avg_Hum=("Humidity", "mean"),
    ).reset_index()
    decade_stats["Decade_Label"] = decade_stats["Decade"].astype(str) + "s"

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Decade-wise Climate Comparison",
                 fontsize=14, fontweight="bold", color="#e6edf3")

    for ax, col, label, color in zip(
        axes,
        ["Avg_Temp", "Total_Rain", "Avg_Hum"],
        ["Avg Temperature (°C)", "Total Rainfall (mm)", "Avg Humidity (%)"],
        PALETTE[:3],
    ):
        bars = ax.bar(decade_stats["Decade_Label"],
                      decade_stats[col],
                      color=color, alpha=0.8, edgecolor="#30363d", width=0.55)
        ax.set_title(label, fontsize=11, fontweight="bold")
        ax.set_ylabel(label, fontsize=9)
        ax.grid(True, axis="y", alpha=0.3)
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + bar.get_height() * 0.01,
                    f"{bar.get_height():.1f}",
                    ha="center", va="bottom", fontsize=8, color="#8b949e")

    fig.tight_layout()
    return _save(fig, output_dir, "trend_02_decade_comparison.png")


# ──────────────────────────────────────────────────────────
# 4. Rolling Average Smoothing
# ──────────────────────────────────────────────────────────
def plot_rolling_averages(df: pd.DataFrame, output_dir: str) -> str:
    """
    Plot raw daily temperature with 30-day and 365-day
    rolling mean overlaid to reveal long-term signal.
    """
    city = df["City"].iloc[0]
    d = df.set_index("Date").sort_index()

    daily_temp   = d["Temperature"]
    roll_30      = daily_temp.rolling(30,  min_periods=1).mean()
    roll_365     = daily_temp.rolling(365, min_periods=1).mean()

    fig, ax = plt.subplots(figsize=(16, 5))
    ax.plot(daily_temp.index, daily_temp.values,
            color="#30363d", linewidth=0.4, alpha=0.7, label="Daily")
    ax.plot(roll_30.index, roll_30.values,
            color=PALETTE[0], linewidth=1.2, alpha=0.9, label="30-day MA")
    ax.plot(roll_365.index, roll_365.values,
            color=PALETTE[2], linewidth=2.2, label="365-day MA")

    ax.set_title(f"Temperature Rolling Averages — {city}",
                 fontsize=13, fontweight="bold")
    ax.set_ylabel("Temperature (°C)", fontsize=11)
    ax.set_xlabel("Date", fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    return _save(fig, output_dir, "trend_03_rolling_averages.png")


# ──────────────────────────────────────────────────────────
# 5. Seasonal Trend (month-wise year-over-year)
# ──────────────────────────────────────────────────────────
def plot_seasonal_trend(df: pd.DataFrame, output_dir: str) -> str:
    """
    Heatmap of mean temperature: rows = months, columns = years.
    """
    pivot = df.pivot_table(
        values="Temperature", index="Month", columns="Year", aggfunc="mean"
    )
    month_labels = ["Jan","Feb","Mar","Apr","May","Jun",
                    "Jul","Aug","Sep","Oct","Nov","Dec"]

    import matplotlib.colors as mcolors
    cmap = plt.cm.RdYlBu_r

    fig, ax = plt.subplots(figsize=(18, 6))
    im = ax.imshow(pivot.values, aspect="auto", cmap=cmap,
                   origin="upper", interpolation="nearest")

    ax.set_yticks(range(12))
    ax.set_yticklabels(month_labels, fontsize=9)
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns.tolist(), fontsize=8, rotation=45)
    ax.set_title("Monthly Mean Temperature Heatmap by Year",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Year", fontsize=11)
    ax.set_ylabel("Month", fontsize=11)

    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label("Mean Temp (°C)", fontsize=10)
    fig.tight_layout()
    return _save(fig, output_dir, "trend_04_seasonal_heatmap.png")


# ──────────────────────────────────────────────────────────
# 6. City comparison (multi-city data)
# ──────────────────────────────────────────────────────────
def plot_city_comparison(df: pd.DataFrame, output_dir: str) -> str:
    """Line chart comparing yearly mean temperature across cities."""
    if df["City"].nunique() < 2:
        print("  [!] Only one city — skipping city comparison plot.")
        return None

    yearly_city = df.groupby(["Year", "City"]).agg(
        Avg_Temp=("Temperature", "mean")
    ).reset_index()

    fig, ax = plt.subplots(figsize=(14, 6))
    for i, city in enumerate(sorted(yearly_city["City"].unique())):
        sub = yearly_city[yearly_city["City"] == city]
        ax.plot(sub["Year"], sub["Avg_Temp"],
                color=PALETTE[i % len(PALETTE)],
                linewidth=2, marker="o", markersize=4, label=city)

    ax.set_title("Yearly Mean Temperature — City Comparison",
                 fontsize=13, fontweight="bold")
    ax.set_ylabel("Mean Temperature (°C)", fontsize=11)
    ax.set_xlabel("Year", fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return _save(fig, output_dir, "trend_05_city_comparison.png")


# ──────────────────────────────────────────────────────────
# Run complete trend analysis
# ──────────────────────────────────────────────────────────
def run_trend_analysis(df: pd.DataFrame, output_dir: str) -> dict:
    """Execute all trend analysis steps and return results dict."""
    print("\n" + "="*55)
    print("  TREND ANALYSIS")
    print("="*55)

    print("\n[1] Linear Regression Trends:")
    results, _ = linear_trend(df)

    print("\n[2] Mann-Kendall Non-Parametric Test:")
    mk_results = run_mann_kendall(df)

    print("\n[3] Generating trend plots…")
    saved = []
    saved.append(plot_linear_trends(df, output_dir))
    saved.append(plot_decade_comparison(df, output_dir))
    saved.append(plot_rolling_averages(df, output_dir))
    saved.append(plot_seasonal_trend(df, output_dir))
    saved.append(plot_city_comparison(df, output_dir))

    print(f"\n[✓] Trend analysis complete — {len([s for s in saved if s])} figures saved.")
    return {
        "linear_trends":  results,
        "mann_kendall":   mk_results.to_dict("records"),
        "figures_saved":  saved,
    }


# ── Standalone ────────────────────────────────────────────
if __name__ == "__main__":
    BASE = os.path.dirname(os.path.dirname(__file__))
    proc = os.path.join(BASE, "data", "processed", "climate_mumbai_processed.csv")
    imgs = os.path.join(BASE, "images", "trends")

    df = pd.read_csv(proc, parse_dates=["Date"])
    run_trend_analysis(df, imgs)
