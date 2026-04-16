"""
============================================================
 Climate Trend Analyzer — EDA Module
 File: src/eda_analysis.py
 Purpose: Exploratory Data Analysis — distributions,
          correlations, seasonal patterns, yearly averages.
============================================================
"""

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")          # headless rendering
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

# ─── Style ────────────────────────────────────────────────
plt.rcParams.update({
    "figure.dpi":        150,
    "figure.facecolor":  "#0d1117",
    "axes.facecolor":    "#161b22",
    "axes.edgecolor":    "#30363d",
    "axes.labelcolor":   "#c9d1d9",
    "axes.titlecolor":   "#e6edf3",
    "xtick.color":       "#8b949e",
    "ytick.color":       "#8b949e",
    "grid.color":        "#21262d",
    "grid.linewidth":    0.6,
    "text.color":        "#c9d1d9",
    "legend.facecolor":  "#161b22",
    "legend.edgecolor":  "#30363d",
    "legend.labelcolor": "#c9d1d9",
    "font.family":       "DejaVu Sans",
})
PALETTE = ["#58a6ff", "#3fb950", "#f78166", "#d2a8ff",
           "#ffa657", "#79c0ff", "#56d364"]


def save_fig(fig, output_dir: str, filename: str) -> str:
    """Save figure and return full path."""
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, filename)
    fig.savefig(path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  [✓] Saved → {filename}")
    return path


# ──────────────────────────────────────────────────────────
# 1. Dataset Summary
# ──────────────────────────────────────────────────────────
def print_summary(df: pd.DataFrame) -> dict:
    """Print and return key dataset statistics."""
    summary = {
        "rows":            len(df),
        "date_range":      f"{df['Date'].min().date()} → {df['Date'].max().date()}",
        "cities":          df["City"].unique().tolist(),
        "years":           sorted(df["Year"].unique().tolist()),
        "missing_values":  df.isnull().sum().sum(),
        "anomaly_counts":  df["Anomaly_Label"].value_counts().to_dict()
                           if "Anomaly_Label" in df.columns else {},
    }
    print("\n" + "="*55)
    print("  DATASET SUMMARY")
    print("="*55)
    for k, v in summary.items():
        print(f"  {k:<22}: {v}")
    print("\n[Descriptive Statistics]")
    print(df[["Temperature","Rainfall","Humidity","Wind_Speed","Pressure"]].describe().round(2))
    return summary


# ──────────────────────────────────────────────────────────
# 2. Distribution Plots
# ──────────────────────────────────────────────────────────
def plot_distributions(df: pd.DataFrame, output_dir: str) -> str:
    """Histogram + KDE for all key numeric variables."""
    cols   = ["Temperature", "Rainfall", "Humidity", "Wind_Speed", "Pressure"]
    titles = ["Temperature (°C)", "Rainfall (mm)",
              "Humidity (%)", "Wind Speed (km/h)", "Pressure (hPa)"]
    colors = PALETTE[:len(cols)]

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    fig.suptitle("Climate Variable Distributions", fontsize=16,
                 fontweight="bold", color="#e6edf3", y=1.01)
    axes = axes.flatten()

    for i, (col, title, clr) in enumerate(zip(cols, titles, colors)):
        ax = axes[i]
        data = df[col].dropna()
        ax.hist(data, bins=60, color=clr, alpha=0.55,
                density=True, edgecolor="none")
        data.plot.kde(ax=ax, color=clr, linewidth=2)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel(title, fontsize=9)
        ax.set_ylabel("Density", fontsize=9)
        ax.axvline(data.mean(), color="#f78166", linestyle="--",
                   linewidth=1.5, label=f"Mean: {data.mean():.1f}")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.4)

    axes[-1].set_visible(False)
    fig.tight_layout()
    return save_fig(fig, output_dir, "eda_01_distributions.png")


# ──────────────────────────────────────────────────────────
# 3. Correlation Heatmap
# ──────────────────────────────────────────────────────────
def plot_correlation_heatmap(df: pd.DataFrame, output_dir: str) -> str:
    """Pearson correlation matrix for numeric features."""
    num_cols = ["Temperature", "Rainfall", "Humidity",
                "Wind_Speed", "Pressure", "Heat_Index",
                "Temp_Anomaly_Std", "Rain_Anomaly_Std"]
    available = [c for c in num_cols if c in df.columns]
    corr = df[available].corr()

    fig, ax = plt.subplots(figsize=(10, 8))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)  # show lower triangle
    cmap = sns.diverging_palette(220, 10, as_cmap=True)
    sns.heatmap(
        corr, mask=mask, cmap=cmap, annot=True, fmt=".2f",
        center=0, square=True, linewidths=0.5,
        cbar_kws={"shrink": 0.8},
        annot_kws={"size": 9}, ax=ax,
    )
    ax.set_title("Feature Correlation Matrix", fontsize=14,
                 fontweight="bold", pad=12)
    fig.tight_layout()
    return save_fig(fig, output_dir, "eda_02_correlation_heatmap.png")


# ──────────────────────────────────────────────────────────
# 4. Seasonal Box Plots
# ──────────────────────────────────────────────────────────
def plot_seasonal_boxplots(df: pd.DataFrame, output_dir: str) -> str:
    """Box plots of Temperature and Rainfall split by Season."""
    season_order = ["Winter", "Spring", "Summer", "Monsoon", "Autumn"]
    available    = [s for s in season_order if s in df["Season"].values]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Seasonal Climate Patterns", fontsize=14,
                 fontweight="bold", color="#e6edf3")

    for ax, (col, title, unit) in zip(
        axes,
        [("Temperature", "Temperature", "°C"),
         ("Rainfall",    "Rainfall",    "mm")],
    ):
        data_by_season = [df[df["Season"] == s][col].dropna().values
                          for s in available]
        bp = ax.boxplot(
            data_by_season, patch_artist=True, notch=True,
            medianprops=dict(color="#e6edf3", linewidth=2),
        )
        for patch, clr in zip(bp["boxes"], PALETTE):
            patch.set_facecolor(clr)
            patch.set_alpha(0.75)

        ax.set_xticks(range(1, len(available) + 1))
        ax.set_xticklabels(available, fontsize=9)
        ax.set_title(f"{title} by Season", fontsize=12, fontweight="bold")
        ax.set_ylabel(f"{title} ({unit})", fontsize=10)
        ax.grid(True, alpha=0.35, axis="y")

    fig.tight_layout()
    return save_fig(fig, output_dir, "eda_03_seasonal_boxplots.png")


# ──────────────────────────────────────────────────────────
# 5. Monthly Average Bar Charts
# ──────────────────────────────────────────────────────────
def plot_monthly_averages(df: pd.DataFrame, output_dir: str) -> str:
    """Bar charts of mean temperature and total rainfall per month."""
    monthly = df.groupby("Month").agg(
        Avg_Temp=("Temperature", "mean"),
        Total_Rain=("Rainfall", "sum"),
    ).reset_index()

    month_labels = ["Jan","Feb","Mar","Apr","May","Jun",
                    "Jul","Aug","Sep","Oct","Nov","Dec"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Monthly Climate Averages", fontsize=14,
                 fontweight="bold", color="#e6edf3")

    # Temperature
    bars1 = ax1.bar(monthly["Month"], monthly["Avg_Temp"],
                    color=PALETTE[0], alpha=0.85, edgecolor="#30363d")
    ax1.set_xticks(range(1, 13))
    ax1.set_xticklabels(month_labels, fontsize=9)
    ax1.set_ylabel("Mean Temperature (°C)", fontsize=10)
    ax1.set_title("Average Monthly Temperature", fontsize=11)
    ax1.grid(True, axis="y", alpha=0.3)
    for bar in bars1:
        ax1.text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + 0.2,
                 f"{bar.get_height():.1f}",
                 ha="center", va="bottom", fontsize=7, color="#8b949e")

    # Rainfall
    bars2 = ax2.bar(monthly["Month"], monthly["Total_Rain"],
                    color=PALETTE[1], alpha=0.85, edgecolor="#30363d")
    ax2.set_xticks(range(1, 13))
    ax2.set_xticklabels(month_labels, fontsize=9)
    ax2.set_ylabel("Total Rainfall (mm)", fontsize=10)
    ax2.set_title("Total Monthly Rainfall", fontsize=11)
    ax2.grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    return save_fig(fig, output_dir, "eda_04_monthly_averages.png")


# ──────────────────────────────────────────────────────────
# 6. Yearly Trend Overview
# ──────────────────────────────────────────────────────────
def plot_yearly_trends(df: pd.DataFrame, output_dir: str) -> str:
    """Line chart of yearly mean temperature and total rainfall."""
    yearly = df.groupby("Year").agg(
        Avg_Temp=("Temperature", "mean"),
        Total_Rain=("Rainfall", "sum"),
        Avg_Humidity=("Humidity", "mean"),
    ).reset_index()

    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
    fig.suptitle("Yearly Climate Trends", fontsize=15,
                 fontweight="bold", color="#e6edf3")

    datasets = [
        (yearly["Avg_Temp"],   "Mean Temperature (°C)",  PALETTE[0]),
        (yearly["Total_Rain"], "Total Rainfall (mm)",     PALETTE[1]),
        (yearly["Avg_Humidity"],"Mean Humidity (%)",       PALETTE[2]),
    ]
    for ax, (series, ylabel, color) in zip(axes, datasets):
        ax.plot(yearly["Year"], series, color=color,
                linewidth=2, marker="o", markersize=5, alpha=0.9)
        ax.fill_between(yearly["Year"], series,
                        series.min() * 0.97,
                        alpha=0.18, color=color)
        # Trend line
        z = np.polyfit(yearly["Year"], series, 1)
        p = np.poly1d(z)
        ax.plot(yearly["Year"], p(yearly["Year"]),
                "--", color="#f78166", linewidth=1.5,
                label=f"Trend: {z[0]:+.3f}/yr")
        ax.set_ylabel(ylabel, fontsize=10)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Year", fontsize=11)
    fig.tight_layout()
    return save_fig(fig, output_dir, "eda_05_yearly_trends.png")


# ──────────────────────────────────────────────────────────
# 7. Pair Plot (sampled for speed)
# ──────────────────────────────────────────────────────────
def plot_pairplot(df: pd.DataFrame, output_dir: str) -> str:
    """Seaborn pair plot for core variables (sampled)."""
    sample = df[["Temperature", "Rainfall", "Humidity",
                 "Wind_Speed", "Season"]].dropna().sample(
        min(3000, len(df)), random_state=42
    )
    g = sns.pairplot(
        sample, hue="Season",
        palette=dict(zip(
            ["Winter","Spring","Summer","Monsoon","Autumn"],
            PALETTE,
        )),
        plot_kws={"alpha": 0.4, "s": 10},
        diag_kind="kde",
    )
    g.figure.suptitle("Pair Plot — Core Climate Variables",
                      y=1.01, fontsize=13, fontweight="bold",
                      color="#e6edf3")
    path = os.path.join(output_dir, "eda_06_pairplot.png")
    g.figure.savefig(path, bbox_inches="tight",
                     facecolor="#0d1117")
    plt.close()
    print(f"  [✓] Saved → eda_06_pairplot.png")
    return path


# ──────────────────────────────────────────────────────────
# Run full EDA pipeline
# ──────────────────────────────────────────────────────────
def run_eda(df: pd.DataFrame, output_dir: str) -> list:
    """
    Execute all EDA visualizations and return list of saved paths.
    """
    print("\n" + "="*55)
    print("  EXPLORATORY DATA ANALYSIS")
    print("="*55)

    print_summary(df)
    saved = []

    print("\n[Generating EDA plots…]")
    saved.append(plot_distributions(df, output_dir))
    saved.append(plot_correlation_heatmap(df, output_dir))
    saved.append(plot_seasonal_boxplots(df, output_dir))
    saved.append(plot_monthly_averages(df, output_dir))
    saved.append(plot_yearly_trends(df, output_dir))
    saved.append(plot_pairplot(df, output_dir))

    print(f"\n[✓] EDA complete — {len(saved)} figures saved to '{output_dir}'")
    return saved


# ── Standalone run ────────────────────────────────────────
if __name__ == "__main__":
    BASE = os.path.dirname(os.path.dirname(__file__))
    proc = os.path.join(BASE, "data", "processed", "climate_mumbai_processed.csv")
    imgs = os.path.join(BASE, "images", "eda")

    df = pd.read_csv(proc, parse_dates=["Date"])
    run_eda(df, imgs)
