#!/usr/bin/env python
# coding: utf-8
# =============================================================
#  Climate Trend Analyzer — Complete Jupyter Notebook (as .py)
#  File: notebooks/climate_analysis_notebook.py
#
#  This file can be run cell-by-cell in VS Code / Jupyter
#  by adding  # %%  markers.
#  Or convert to .ipynb with:
#    pip install jupytext
#    jupytext --to notebook notebooks/climate_analysis_notebook.py
# =============================================================

# %% [markdown]
# # 🌍 Climate Trend Analyzer
# **Author:** Data Science Student
# **Purpose:** End-to-end climate data analysis portfolio project
#
# ## Sections
# 1. Environment Setup
# 2. Dataset Generation
# 3. Data Preprocessing
# 4. Exploratory Data Analysis
# 5. Trend Analysis
# 6. Anomaly Detection
# 7. Forecasting
# 8. Key Insights

# %% [markdown]
# ## 1️⃣ Environment Setup

# %%
import os, sys, warnings
warnings.filterwarnings("ignore")

# Add src to path
ROOT = os.path.abspath(os.path.join(os.getcwd(), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
import seaborn as sns
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

# Dark style for notebook plots
plt.style.use("dark_background")
plt.rcParams.update({
    "figure.dpi": 120,
    "axes.facecolor": "#161b22",
    "figure.facecolor": "#0d1117",
    "axes.edgecolor": "#30363d",
    "grid.color": "#21262d",
    "text.color": "#c9d1d9",
    "axes.labelcolor": "#c9d1d9",
    "xtick.color": "#8b949e",
    "ytick.color": "#8b949e",
})
PALETTE = ["#58a6ff", "#3fb950", "#f78166", "#d2a8ff", "#ffa657"]
print("✓ Environment ready")

# %% [markdown]
# ## 2️⃣ Dataset Generation
# We generate a synthetic 24-year daily climate dataset for Mumbai.
# The dataset includes temperature, rainfall, humidity, wind speed,
# pressure, seasonal labels, and injected anomalies (heat waves,
# droughts, flood events).

# %%
from data_generator import generate_climate_dataset, generate_multi_city_dataset

# Generate single-city dataset
RAW_DIR  = os.path.join(ROOT, "data", "raw")
os.makedirs(RAW_DIR, exist_ok=True)

df_raw = generate_climate_dataset(
    start_year=2000,
    end_year=2026,
    city="Mumbai",
    output_path=os.path.join(RAW_DIR, "climate_mumbai.csv"),
)

print(f"\nDataset shape : {df_raw.shape}")
print(f"Date range    : {df_raw['Date'].min().date()} → {df_raw['Date'].max().date()}")
df_raw.head(3)

# %%
# Multi-city dataset
df_multi = generate_multi_city_dataset(output_dir=RAW_DIR)
print(f"\nMulti-city shape: {df_multi.shape}")
df_multi.groupby("City")["Temperature"].mean().round(2)

# %% [markdown]
# ## 3️⃣ Data Preprocessing

# %%
from data_preprocessor import preprocess

PROC_DIR  = os.path.join(ROOT, "data", "processed")
os.makedirs(PROC_DIR, exist_ok=True)

df = preprocess(
    path=os.path.join(RAW_DIR, "climate_mumbai.csv"),
    save_path=os.path.join(PROC_DIR, "climate_mumbai_processed.csv"),
)

print(f"\nProcessed shape: {df.shape}")
print(f"New columns added: {[c for c in df.columns if c not in df_raw.columns]}")
df.head(3)

# %% [markdown]
# ## 4️⃣ Exploratory Data Analysis

# %%
# -- 4.1 Descriptive Statistics
print("=== Descriptive Statistics ===")
df[["Temperature","Rainfall","Humidity","Wind_Speed","Pressure"]].describe().round(2)

# %%
# -- 4.2 Distribution plots
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
fig.suptitle("Climate Variable Distributions", fontsize=14, fontweight="bold")
axes = axes.flatten()
cols   = ["Temperature","Rainfall","Humidity","Wind_Speed","Pressure"]
colors = PALETTE[:5]
for i, (col, clr) in enumerate(zip(cols, colors)):
    data = df[col].dropna()
    axes[i].hist(data, bins=60, color=clr, alpha=0.55,
                 density=True, edgecolor="none")
    data.plot.kde(ax=axes[i], color=clr, linewidth=2)
    axes[i].axvline(data.mean(), color="#f78166", linestyle="--",
                    linewidth=1.5, label=f"Mean: {data.mean():.1f}")
    axes[i].set_title(col, fontsize=11, fontweight="bold")
    axes[i].legend(fontsize=8)
    axes[i].grid(True, alpha=0.3)
axes[-1].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(ROOT,"images","eda","eda_01_distributions.png"),
            bbox_inches="tight")
plt.show()
print("✓ Saved: eda_01_distributions.png")

# %%
# -- 4.3 Correlation heatmap
fig, ax = plt.subplots(figsize=(9, 7))
num_cols = ["Temperature","Rainfall","Humidity","Wind_Speed","Pressure","Heat_Index"]
corr = df[[c for c in num_cols if c in df.columns]].corr()
sns.heatmap(corr, annot=True, fmt=".2f",
            cmap=sns.diverging_palette(220,10,as_cmap=True),
            center=0, square=True, linewidths=0.5,
            cbar_kws={"shrink":0.8}, annot_kws={"size":9}, ax=ax)
ax.set_title("Pearson Correlation Matrix", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(ROOT,"images","eda","eda_02_correlation_heatmap.png"),
            bbox_inches="tight")
plt.show()

# %%
# -- 4.4 Seasonal temperature pattern
season_order = ["Winter","Spring","Summer","Monsoon","Autumn"]
available    = [s for s in season_order if s in df["Season"].values]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("Seasonal Climate Patterns", fontsize=13, fontweight="bold")
for ax, col, unit in [(ax1,"Temperature","°C"), (ax2,"Rainfall","mm")]:
    data = [df[df["Season"]==s][col].dropna().values for s in available]
    bp = ax.boxplot(data, patch_artist=True, notch=True,
                    medianprops=dict(color="#e6edf3",linewidth=2))
    for patch, clr in zip(bp["boxes"], PALETTE):
        patch.set_facecolor(clr); patch.set_alpha(0.75)
    ax.set_xticks(range(1,len(available)+1))
    ax.set_xticklabels(available, fontsize=9)
    ax.set_title(f"{col} by Season", fontsize=11, fontweight="bold")
    ax.set_ylabel(f"{col} ({unit})", fontsize=10)
    ax.grid(True, alpha=0.3, axis="y")
plt.tight_layout()
plt.savefig(os.path.join(ROOT,"images","eda","eda_03_seasonal_boxplots.png"),
            bbox_inches="tight")
plt.show()

# %%
# -- 4.5 Yearly overview
yearly = df.groupby("Year").agg(
    Avg_Temp=("Temperature","mean"),
    Total_Rain=("Rainfall","sum"),
    Avg_Hum=("Humidity","mean"),
).reset_index()

fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=True)
fig.suptitle("Yearly Climate Trends", fontsize=13, fontweight="bold")
for ax,(col,lbl,clr) in zip(axes,[
    ("Avg_Temp","Mean Temp (°C)",PALETTE[0]),
    ("Total_Rain","Total Rain (mm)",PALETTE[1]),
    ("Avg_Hum","Mean Humidity (%)",PALETTE[2]),
]):
    ax.plot(yearly["Year"], yearly[col], color=clr,
            linewidth=2, marker="o", markersize=4)
    ax.fill_between(yearly["Year"],yearly[col],
                    yearly[col].min()*0.97, alpha=0.15, color=clr)
    z = np.polyfit(yearly["Year"], yearly[col], 1)
    ax.plot(yearly["Year"], np.poly1d(z)(yearly["Year"]),
            "--", color="#f78166", linewidth=1.5,
            label=f"Trend: {z[0]:+.3f}/yr")
    ax.set_ylabel(lbl, fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.25)
axes[-1].set_xlabel("Year", fontsize=11)
plt.tight_layout()
plt.savefig(os.path.join(ROOT,"images","eda","eda_05_yearly_trends.png"),
            bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 5️⃣ Trend Analysis

# %%
# -- 5.1 Linear OLS trend
x = yearly["Year"].values
y = yearly["Avg_Temp"].values
slope, intercept, r, p, se = stats.linregress(x, y)

print("=== OLS Linear Regression — Temperature ===")
print(f"  Slope    : {slope:+.4f} °C/year")
print(f"  Intercept: {intercept:.3f}")
print(f"  R²       : {r**2:.4f}")
print(f"  p-value  : {p:.6f}  {'✔ Significant' if p<0.05 else '✘ Not significant'}")

fig, ax = plt.subplots(figsize=(13, 5))
ax.plot(x, y, "o-", color=PALETTE[0], linewidth=2, markersize=5, label="Observed")
ax.fill_between(x, y, y.min()*0.96, alpha=0.12, color=PALETTE[0])
ax.plot(x, slope*x + intercept, "--", color=PALETTE[2], linewidth=2,
        label=f"Trend: {slope:+.4f} °C/yr | R²={r**2:.3f} | p={p:.5f}")
ax.set_title("Yearly Mean Temperature — OLS Linear Trend",
             fontsize=12, fontweight="bold")
ax.set_ylabel("Mean Temp (°C)", fontsize=11)
ax.set_xlabel("Year", fontsize=11)
ax.legend(fontsize=9)
ax.grid(True, alpha=0.25)
plt.tight_layout()
plt.savefig(os.path.join(ROOT,"images","trends","trend_01_linear_trends.png"),
            bbox_inches="tight")
plt.show()

# %%
# -- 5.2 Monthly temperature heatmap
pivot = df.pivot_table(values="Temperature", index="Month",
                       columns="Year", aggfunc="mean")
month_labels = ["Jan","Feb","Mar","Apr","May","Jun",
                "Jul","Aug","Sep","Oct","Nov","Dec"]

fig, ax = plt.subplots(figsize=(16, 5))
im = ax.imshow(pivot.values, aspect="auto", cmap="RdYlBu_r",
               origin="upper", interpolation="nearest")
ax.set_yticks(range(12))
ax.set_yticklabels(month_labels, fontsize=9)
ax.set_xticks(range(len(pivot.columns)))
ax.set_xticklabels(pivot.columns.tolist(), fontsize=7, rotation=45)
ax.set_title("Monthly Mean Temperature Heatmap (Year × Month)",
             fontsize=12, fontweight="bold")
ax.set_xlabel("Year", fontsize=11)
ax.set_ylabel("Month", fontsize=11)
fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02).set_label("°C", fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(ROOT,"images","trends","trend_04_seasonal_heatmap.png"),
            bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 6️⃣ Anomaly Detection

# %%
# -- 6.1 Z-score detection
df2 = df.copy().sort_values("Date")
mu, sig = df2["Temperature"].mean(), df2["Temperature"].std()
df2["Z_Score"] = (df2["Temperature"] - mu) / sig
df2["Z_Anomaly"] = (df2["Z_Score"].abs() > 3.0).astype(int)

n_anom = df2["Z_Anomaly"].sum()
print(f"Z-Score anomalies: {n_anom} ({100*n_anom/len(df2):.2f}%)")

fig, axes = plt.subplots(2, 1, figsize=(15, 7), sharex=True)
axes[0].plot(df2["Date"], df2["Temperature"],
             color="#30363d", linewidth=0.4, alpha=0.7, label="Temperature")
axes[0].scatter(df2[df2["Z_Anomaly"]==1]["Date"],
                df2[df2["Z_Anomaly"]==1]["Temperature"],
                color=PALETTE[2], s=10, zorder=5, label="Z-Score Anomaly")
axes[0].set_ylabel("Temperature (°C)", fontsize=10)
axes[0].legend(fontsize=8)
axes[0].set_title("Temperature with Z-Score Anomalies Highlighted",
                  fontsize=11, fontweight="bold")
axes[0].grid(True, alpha=0.2)

axes[1].plot(df2["Date"], df2["Z_Score"],
             color=PALETTE[0], linewidth=0.6)
axes[1].axhline(3,  color=PALETTE[2], linestyle="--", linewidth=1.2, label="+3σ")
axes[1].axhline(-3, color=PALETTE[2], linestyle="--", linewidth=1.2)
axes[1].axhline(0,  color="#8b949e", linewidth=0.5)
axes[1].set_ylabel("Z-Score", fontsize=10)
axes[1].set_xlabel("Date", fontsize=10)
axes[1].legend(fontsize=8)
axes[1].grid(True, alpha=0.2)
plt.tight_layout()
plt.savefig(os.path.join(ROOT,"images","anomalies","anomaly_01_zscore.png"),
            bbox_inches="tight")
plt.show()

# %%
# -- 6.2 Isolation Forest
features = ["Temperature","Rainfall","Humidity","Wind_Speed","Pressure"]
X = df[[c for c in features if c in df.columns]].dropna()
X_sc = StandardScaler().fit_transform(X)

iso = IsolationForest(n_estimators=200, contamination=0.03, random_state=42, n_jobs=-1)
preds = iso.fit_predict(X_sc)

df_if = df.copy()
df_if.loc[X.index, "IF_Anomaly"] = (preds == -1).astype(int)
df_if["IF_Anomaly"] = df_if["IF_Anomaly"].fillna(0).astype(int)

print(f"\nIsolation Forest anomalies: {df_if['IF_Anomaly'].sum()}")

fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Isolation Forest — Multivariate Anomaly Detection",
             fontsize=12, fontweight="bold")
for ax, (xc, yc) in zip([a1,a2], [("Temperature","Rainfall"),("Humidity","Temperature")]):
    norm = df_if[df_if["IF_Anomaly"]==0]
    anom = df_if[df_if["IF_Anomaly"]==1]
    ax.scatter(norm[xc], norm[yc], c=PALETTE[0], s=4, alpha=0.3, label="Normal")
    ax.scatter(anom[xc], anom[yc], c=PALETTE[3], s=18, alpha=0.9, label="Anomaly")
    ax.set_xlabel(xc, fontsize=9); ax.set_ylabel(yc, fontsize=9)
    ax.set_title(f"{xc} vs {yc}", fontsize=10)
    ax.legend(fontsize=8); ax.grid(True, alpha=0.2)
plt.tight_layout()
plt.savefig(os.path.join(ROOT,"images","anomalies","anomaly_02_isolation_forest.png"),
            bbox_inches="tight")
plt.show()

# %%
# -- 6.3 Anomaly summary table
if "Anomaly_Label" in df.columns:
    anom_summary = df[df["Anomaly_Label"] != "Normal"][
        ["Date","Year","Month","Season","Temperature","Rainfall","Anomaly_Label"]
    ].copy()
    print(f"\nAnomalous days: {len(anom_summary):,}")
    anom_summary.to_csv(os.path.join(ROOT,"outputs","anomaly_table.csv"), index=False)
    print("✓ Saved: outputs/anomaly_table.csv")
    anom_summary.head(10)

# %% [markdown]
# ## 7️⃣ Climate Forecasting

# %%
# -- 7.1 Polynomial Linear Regression Forecast (Temperature)
horizon = 10
X_yr  = yearly["Year"].values.reshape(-1,1)
X2_yr = np.column_stack([X_yr, X_yr**2])
y_yr  = yearly["Avg_Temp"].values

model = LinearRegression().fit(X2_yr, y_yr)
y_pred = model.predict(X2_yr)

mae  = mean_absolute_error(y_yr, y_pred)
rmse = np.sqrt(mean_squared_error(y_yr, y_pred))
r2   = r2_score(y_yr, y_pred)
std_r = (y_yr - y_pred).std()

print(f"Training metrics — MAE: {mae:.3f} | RMSE: {rmse:.3f} | R²: {r2:.3f}")

fut_yr = np.arange(yearly["Year"].max()+1, yearly["Year"].max()+horizon+1)
X_fut  = np.column_stack([fut_yr.reshape(-1,1), fut_yr.reshape(-1,1)**2])
y_fut  = model.predict(X_fut)

fig, ax = plt.subplots(figsize=(13, 5))
ax.plot(yearly["Year"], y_yr, "o-", color=PALETTE[0],
        linewidth=2, markersize=5, label="Observed")
ax.plot(yearly["Year"], y_pred, "--", color="#8b949e",
        linewidth=1.5, label="Model Fit")
ax.plot(fut_yr, y_fut, "o-", color=PALETTE[2],
        linewidth=2.2, markersize=6, label="Forecast")
ax.fill_between(fut_yr, y_fut-1.96*std_r, y_fut+1.96*std_r,
                color=PALETTE[2], alpha=0.18, label="95% CI")
ax.axvline(yearly["Year"].max()+0.5, color="#30363d",
           linestyle=":", linewidth=1.5)
ax.set_title("Temperature Forecast — Polynomial Regression",
             fontsize=12, fontweight="bold")
ax.set_ylabel("Mean Temp (°C)", fontsize=11)
ax.set_xlabel("Year", fontsize=11)
ax.legend(fontsize=9)
ax.grid(True, alpha=0.25)
plt.tight_layout()
plt.savefig(os.path.join(ROOT,"images","forecasts","forecast_01_temp_linear.png"),
            bbox_inches="tight")
plt.show()

# Forecast table
fc_df = pd.DataFrame({
    "Year":     fut_yr,
    "Forecast": y_fut.round(3),
    "CI_Lower": (y_fut - 1.96*std_r).round(3),
    "CI_Upper": (y_fut + 1.96*std_r).round(3),
})
fc_df.to_csv(os.path.join(ROOT,"outputs","forecast_table.csv"), index=False)
print("✓ Saved: outputs/forecast_table.csv")
fc_df

# %% [markdown]
# ## 8️⃣ Key Insights

# %%
print("=" * 60)
print("  CLIMATE TREND ANALYZER — KEY INSIGHTS SUMMARY")
print("=" * 60)
print(f"  Dataset period  : {df['Year'].min()} – {df['Year'].max()}")
print(f"  Total records   : {len(df):,} daily observations")
print(f"  Mean temperature: {df['Temperature'].mean():.2f} °C")
print(f"  Max temperature : {df['Temperature'].max():.2f} °C")
print(f"  Min temperature : {df['Temperature'].min():.2f} °C")
print(f"  OLS trend slope : {slope:+.4f} °C/year")
print(f"  R² (goodness)   : {r**2:.4f}")
print(f"  p-value         : {p:.6f} ({'Significant' if p<0.05 else 'Not significant'})")
print(f"  Total Rain/Year : {df.groupby('Year')['Rainfall'].sum().mean():.0f} mm avg")
if "Anomaly_Label" in df.columns:
    ac = df["Anomaly_Label"].value_counts()
    print(f"  Heat Wave days  : {ac.get('Heat Wave',0)}")
    print(f"  Drought days    : {ac.get('Drought',0)}")
    print(f"  Flood days      : {ac.get('Flood Event',0)}")
print(f"  10-yr forecast  : {y_fut[-1]:.2f} °C (by {fut_yr[-1]})")
print("=" * 60)
print("\n✅ Notebook execution complete!")
print("   Next: streamlit run app/streamlit_app.py")
