"""
============================================================
 Climate Trend Analyzer — Forecasting Module
 File: src/forecasting.py
 Purpose: Forecast temperature and rainfall using
          Linear Regression, SARIMA, and (optionally) Prophet.
          Outputs forecast tables and visualizations.
============================================================
"""

import os
import warnings
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit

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
PALETTE = ["#58a6ff", "#3fb950", "#f78166", "#d2a8ff", "#ffa657"]


def _save(fig, output_dir, filename):
    os.makedirs(output_dir, exist_ok=True)
    p = os.path.join(output_dir, filename)
    fig.savefig(p, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  [✓] Saved → {filename}")
    return p


# ──────────────────────────────────────────────────────────
# Utility: Aggregate to yearly
# ──────────────────────────────────────────────────────────
def _yearly_agg(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby("Year").agg(
        Temp=("Temperature", "mean"),
        Rain=("Rainfall",    "sum"),
        Hum=("Humidity",     "mean"),
    ).reset_index()


# ──────────────────────────────────────────────────────────
# 1. Linear Regression Forecast
# ──────────────────────────────────────────────────────────
def linear_regression_forecast(
    df: pd.DataFrame,
    target: str = "Temp",
    forecast_years: int = 10,
) -> pd.DataFrame:
    """
    Fit a linear regression on yearly aggregates and forecast
    the next `forecast_years` years.

    Features: Year, Year², Year³  (polynomial expansion)

    Returns
    -------
    DataFrame with columns [Year, Observed, Predicted, CI_Low, CI_High, Type]
    """
    yearly = _yearly_agg(df)
    X_raw = yearly["Year"].values.reshape(-1, 1)
    y     = yearly[target].values

    # Polynomial features (degree 2)
    X_poly = np.column_stack([X_raw, X_raw**2])

    model = LinearRegression()
    model.fit(X_poly, y)
    y_pred = model.predict(X_poly)

    # Metrics on training data
    mae  = mean_absolute_error(y, y_pred)
    rmse = np.sqrt(mean_squared_error(y, y_pred))
    r2   = r2_score(y, y_pred)
    print(f"  [Linear Reg | {target}] MAE={mae:.3f} | RMSE={rmse:.3f} | R²={r2:.3f}")

    # Confidence interval (simple residual std)
    residuals = y - y_pred
    std_res   = residuals.std()

    # Build forecast for future years
    last_year    = int(yearly["Year"].max())
    future_years = np.arange(last_year + 1, last_year + forecast_years + 1)
    X_fut        = np.column_stack([future_years.reshape(-1,1),
                                    future_years.reshape(-1,1)**2])
    y_fut        = model.predict(X_fut)

    # Combine history + forecast
    hist_df = pd.DataFrame({
        "Year":      yearly["Year"].values,
        "Observed":  y,
        "Predicted": y_pred.round(3),
        "CI_Low":    (y_pred - 1.96 * std_res).round(3),
        "CI_High":   (y_pred + 1.96 * std_res).round(3),
        "Type":      "Historical",
    })
    fut_df = pd.DataFrame({
        "Year":      future_years,
        "Observed":  np.nan,
        "Predicted": y_fut.round(3),
        "CI_Low":    (y_fut - 1.96 * std_res).round(3),
        "CI_High":   (y_fut + 1.96 * std_res).round(3),
        "Type":      "Forecast",
    })
    forecast_df = pd.concat([hist_df, fut_df], ignore_index=True)
    forecast_df["Target"] = target
    forecast_df["Method"] = "LinearRegression"
    return forecast_df, {"MAE": mae, "RMSE": rmse, "R2": r2}


# ──────────────────────────────────────────────────────────
# 2. SARIMA Forecast (via statsmodels)
# ──────────────────────────────────────────────────────────
def sarima_forecast(
    df: pd.DataFrame,
    target: str = "Temperature",
    periods: int = 24,
    order: tuple = (1, 1, 1),
    seasonal_order: tuple = (1, 1, 1, 12),
) -> pd.DataFrame:
    """
    Monthly SARIMA forecast for temperature or rainfall.
    Falls back gracefully if statsmodels is unavailable.

    Parameters
    ----------
    periods        : number of months to forecast
    order          : (p,d,q) ARIMA order
    seasonal_order : (P,D,Q,m) seasonal order

    Returns
    -------
    DataFrame with columns [Date, Observed, Forecast, CI_Low, CI_High]
    """
    try:
        from statsmodels.tsa.statespace.sarimax import SARIMAX
    except ImportError:
        print("  [!] statsmodels not installed — skipping SARIMA.")
        return pd.DataFrame()

    # Monthly aggregation
    monthly = df.groupby(["Year", "Month"])[target].mean().reset_index()
    monthly["Date"] = pd.to_datetime(
        monthly["Year"].astype(str) + "-" + monthly["Month"].astype(str) + "-01"
    )
    monthly = monthly.sort_values("Date").set_index("Date")
    ts = monthly[target].dropna()

    try:
        model = SARIMAX(ts, order=order, seasonal_order=seasonal_order,
                        enforce_stationarity=False, enforce_invertibility=False)
        result = model.fit(disp=False, maxiter=200)

        pred   = result.get_forecast(steps=periods)
        fc     = pred.predicted_mean
        ci     = pred.conf_int()

        hist_df = pd.DataFrame({
            "Date":     ts.index,
            "Observed": ts.values,
            "Forecast": np.nan,
            "CI_Low":   np.nan,
            "CI_High":  np.nan,
            "Type":     "Historical",
        })
        fut_df = pd.DataFrame({
            "Date":     fc.index,
            "Observed": np.nan,
            "Forecast": fc.values.round(3),
            "CI_Low":   ci.iloc[:, 0].values.round(3),
            "CI_High":  ci.iloc[:, 1].values.round(3),
            "Type":     "Forecast",
        })
        sarima_df = pd.concat([hist_df, fut_df], ignore_index=True)
        sarima_df["Target"] = target
        sarima_df["Method"] = "SARIMA"

        aic = result.aic
        print(f"  [SARIMA | {target}] AIC={aic:.2f} | {periods}-month forecast complete.")
        return sarima_df

    except Exception as e:
        print(f"  [!] SARIMA failed: {e}")
        return pd.DataFrame()


# ──────────────────────────────────────────────────────────
# 3. Cross-Validation Evaluation
# ──────────────────────────────────────────────────────────
def cross_validate_forecast(
    df: pd.DataFrame,
    target: str = "Temp",
    n_splits: int = 5,
) -> pd.DataFrame:
    """
    Time-series cross-validation for the linear regression model.
    Returns DataFrame with fold-wise MAE, RMSE, R².
    """
    yearly = _yearly_agg(df)
    X_raw  = yearly["Year"].values.reshape(-1, 1)
    X_poly = np.column_stack([X_raw, X_raw**2])
    y      = yearly[target].values

    tscv   = TimeSeriesSplit(n_splits=n_splits)
    rows   = []
    for fold, (train_idx, test_idx) in enumerate(tscv.split(X_poly), 1):
        X_tr, X_te = X_poly[train_idx], X_poly[test_idx]
        y_tr, y_te = y[train_idx],      y[test_idx]
        mdl = LinearRegression().fit(X_tr, y_tr)
        y_pr = mdl.predict(X_te)
        rows.append({
            "Fold": fold,
            "MAE":  round(mean_absolute_error(y_te, y_pr), 4),
            "RMSE": round(np.sqrt(mean_squared_error(y_te, y_pr)), 4),
            "R2":   round(r2_score(y_te, y_pr) if len(y_te) > 1 else np.nan, 4),
        })

    cv_df = pd.DataFrame(rows)
    print(f"\n[Cross-Validation Results | {target}]")
    print(cv_df.to_string(index=False))
    print(f"  Avg MAE : {cv_df['MAE'].mean():.4f}")
    print(f"  Avg RMSE: {cv_df['RMSE'].mean():.4f}")
    return cv_df


# ──────────────────────────────────────────────────────────
# 4. Forecast Plots
# ──────────────────────────────────────────────────────────
def plot_linear_forecast(forecast_df: pd.DataFrame, output_dir: str) -> str:
    """
    Plot historical observations + linear regression forecast
    with confidence interval shading.
    """
    target  = forecast_df["Target"].iloc[0]
    label_map = {"Temp": "Mean Temperature (°C)",
                 "Rain": "Total Rainfall (mm)",
                 "Hum":  "Mean Humidity (%)"}
    ylabel = label_map.get(target, target)

    hist = forecast_df[forecast_df["Type"] == "Historical"]
    futR = forecast_df[forecast_df["Type"] == "Forecast"]

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(hist["Year"], hist["Observed"], "o-",
            color=PALETTE[0], linewidth=2, markersize=5,
            label="Observed")
    ax.plot(hist["Year"], hist["Predicted"], "--",
            color="#8b949e", linewidth=1.5, label="Model Fit")
    ax.plot(futR["Year"], futR["Predicted"], "o-",
            color=PALETTE[2], linewidth=2.2, markersize=6,
            label="Forecast")
    ax.fill_between(futR["Year"],
                    futR["CI_Low"], futR["CI_High"],
                    color=PALETTE[2], alpha=0.2,
                    label="95% CI")
    ax.axvline(hist["Year"].max() + 0.5, color="#30363d",
               linestyle=":", linewidth=1.5)
    ax.set_title(f"Climate Forecast — {ylabel}", fontsize=13, fontweight="bold")
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_xlabel("Year", fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fn = f"forecast_01_{target.lower()}_linear.png"
    return _save(fig, output_dir, fn)


def plot_sarima_forecast(sarima_df: pd.DataFrame, output_dir: str) -> str:
    """Plot SARIMA monthly forecast with CI shading."""
    if sarima_df.empty:
        return None

    target = sarima_df["Target"].iloc[0]
    hist   = sarima_df[sarima_df["Type"] == "Historical"]
    futR   = sarima_df[sarima_df["Type"] == "Forecast"]

    fig, ax = plt.subplots(figsize=(16, 6))
    ax.plot(hist["Date"], hist["Observed"],
            color=PALETTE[0], linewidth=1.2, label="Observed", alpha=0.85)
    ax.plot(futR["Date"], futR["Forecast"],
            color=PALETTE[2], linewidth=2, label="SARIMA Forecast")
    ax.fill_between(futR["Date"],
                    futR["CI_Low"], futR["CI_High"],
                    color=PALETTE[2], alpha=0.2, label="95% CI")
    ax.axvline(hist["Date"].max(), color="#30363d",
               linestyle=":", linewidth=1.5)
    ax.set_title(f"SARIMA Monthly Forecast — {target}",
                 fontsize=13, fontweight="bold")
    ax.set_ylabel(f"{target}", fontsize=11)
    ax.set_xlabel("Date", fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return _save(fig, output_dir, f"forecast_02_{target.lower()}_sarima.png")


def plot_forecast_comparison(results: dict, output_dir: str) -> str:
    """
    Side-by-side bar chart comparing forecast metrics
    (MAE, RMSE) across models.
    """
    if not results:
        return None

    models = list(results.keys())
    maes   = [v.get("MAE",  0) for v in results.values()]
    rmses  = [v.get("RMSE", 0) for v in results.values()]

    x = np.arange(len(models))
    w = 0.35

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - w/2, maes,  w, color=PALETTE[0], alpha=0.85, label="MAE",  edgecolor="#0d1117")
    ax.bar(x + w/2, rmses, w, color=PALETTE[2], alpha=0.85, label="RMSE", edgecolor="#0d1117")
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=10)
    ax.set_ylabel("Error (°C or mm)", fontsize=10)
    ax.set_title("Forecast Model Performance Comparison",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    return _save(fig, output_dir, "forecast_03_model_comparison.png")


# ──────────────────────────────────────────────────────────
# Full forecasting pipeline
# ──────────────────────────────────────────────────────────
def run_forecasting(
    df: pd.DataFrame,
    output_dir: str,
    save_table: str = None,
    forecast_years: int = 10,
) -> dict:
    """
    Execute all forecasting steps and return results dict.
    """
    print("\n" + "="*55)
    print("  FORECASTING MODULE")
    print("="*55)

    all_forecasts, metrics = {}, {}

    # ── Linear Regression – Temperature ──────────────────
    print("\n[1] Linear Regression — Temperature:")
    lr_temp, m_temp = linear_regression_forecast(df, "Temp", forecast_years)
    all_forecasts["LR_Temp"] = lr_temp
    metrics["LR_Temp"] = m_temp
    plot_linear_forecast(lr_temp, output_dir)

    # ── Linear Regression – Rainfall ─────────────────────
    print("\n[2] Linear Regression — Rainfall:")
    lr_rain, m_rain = linear_regression_forecast(df, "Rain", forecast_years)
    all_forecasts["LR_Rain"] = lr_rain
    metrics["LR_Rain"] = m_rain
    plot_linear_forecast(lr_rain, output_dir)

    # ── Cross-validation ─────────────────────────────────
    print("\n[3] Time-Series Cross-Validation:")
    cv_df = cross_validate_forecast(df, "Temp")
    all_forecasts["CV_Temp"] = cv_df

    # ── SARIMA ────────────────────────────────────────────
    print("\n[4] SARIMA Monthly Forecast — Temperature:")
    sarima_df = sarima_forecast(df, "Temperature", periods=24)
    if not sarima_df.empty:
        all_forecasts["SARIMA_Temp"] = sarima_df
        plot_sarima_forecast(sarima_df, output_dir)

    # ── Model comparison chart ────────────────────────────
    plot_forecast_comparison(metrics, output_dir)

    # ── Save forecast table ───────────────────────────────
    combined_fc = pd.concat(
        [v for v in all_forecasts.values() if isinstance(v, pd.DataFrame)
         and "Predicted" in v.columns],
        ignore_index=True,
    )
    if save_table:
        os.makedirs(os.path.dirname(save_table), exist_ok=True)
        combined_fc.to_csv(save_table, index=False)
        print(f"\n[✓] Forecast table saved → {save_table}")

    print(f"\n[✓] Forecasting complete.")
    return {"forecasts": all_forecasts, "metrics": metrics}


# ── Standalone ────────────────────────────────────────────
if __name__ == "__main__":
    BASE  = os.path.dirname(os.path.dirname(__file__))
    proc  = os.path.join(BASE, "data", "processed", "climate_mumbai_processed.csv")
    imgs  = os.path.join(BASE, "images", "forecasts")
    table = os.path.join(BASE, "outputs",  "forecast_table.csv")

    df = pd.read_csv(proc, parse_dates=["Date"])
    run_forecasting(df, imgs, save_table=table)
