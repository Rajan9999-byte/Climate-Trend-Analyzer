"""
============================================================
 Climate Trend Analyzer — Insights Reporter
 File: src/insights_reporter.py
 Purpose: Auto-generate a text + HTML summary report
          from all analysis results.
============================================================
"""

import os
import json
import datetime
import pandas as pd
import numpy as np


REPORT_CSS = """
<style>
  body { font-family: 'Segoe UI', sans-serif; background: #0d1117;
         color: #c9d1d9; margin: 0; padding: 24px; }
  h1   { color: #58a6ff; border-bottom: 2px solid #21262d; padding-bottom: 10px; }
  h2   { color: #3fb950; margin-top: 32px; }
  h3   { color: #d2a8ff; }
  table{ border-collapse: collapse; width: 100%; margin: 12px 0; }
  th   { background: #161b22; color: #58a6ff; padding: 10px 14px;
         text-align: left; border: 1px solid #30363d; }
  td   { padding: 8px 14px; border: 1px solid #21262d; }
  tr:nth-child(even) { background: #161b22; }
  .badge { display:inline-block; padding:3px 10px; border-radius:12px;
           font-size:12px; font-weight:600; }
  .up    { background:#1a3a2a; color:#3fb950; }
  .down  { background:#3a1a1a; color:#f78166; }
  .warn  { background:#3a2a1a; color:#ffa657; }
  .info  { background:#1a2a3a; color:#58a6ff; }
  .box   { background:#161b22; border:1px solid #30363d; border-radius:8px;
           padding:16px; margin:12px 0; }
  img    { max-width:100%; border-radius:6px; margin:8px 0; border:1px solid #30363d; }
  footer { margin-top:48px; color:#8b949e; font-size:12px;
           border-top:1px solid #21262d; padding-top:12px; }
</style>
"""


# ──────────────────────────────────────────────────────────
# 1. Extract Key Insights from Data
# ──────────────────────────────────────────────────────────
def extract_insights(
    df: pd.DataFrame,
    trend_results: dict = None,
    anomaly_table: pd.DataFrame = None,
    forecast_results: dict = None,
) -> dict:
    """
    Extract 15+ auto-generated insights from the dataset.
    Returns a structured dict of findings.
    """
    insights = {}
    yearly = df.groupby("Year").agg(
        Avg_Temp=("Temperature", "mean"),
        Total_Rain=("Rainfall",  "sum"),
        Avg_Hum=("Humidity",     "mean"),
    ).reset_index()

    # ── Temperature insights ──────────────────────────────
    insights["temp_mean_all"]  = round(df["Temperature"].mean(), 2)
    insights["temp_max"]       = round(df["Temperature"].max(), 2)
    insights["temp_min"]       = round(df["Temperature"].min(), 2)
    insights["temp_max_date"]  = str(df.loc[df["Temperature"].idxmax(), "Date"].date())
    insights["temp_min_date"]  = str(df.loc[df["Temperature"].idxmin(), "Date"].date())

    hottest_year  = yearly.loc[yearly["Avg_Temp"].idxmax()]
    coolest_year  = yearly.loc[yearly["Avg_Temp"].idxmin()]
    insights["hottest_year"]   = int(hottest_year["Year"])
    insights["hottest_year_t"] = round(hottest_year["Avg_Temp"], 2)
    insights["coolest_year"]   = int(coolest_year["Year"])
    insights["coolest_year_t"] = round(coolest_year["Avg_Temp"], 2)

    first5  = yearly.head(5)["Avg_Temp"].mean()
    last5   = yearly.tail(5)["Avg_Temp"].mean()
    insights["temp_warming_delta"] = round(last5 - first5, 2)
    insights["temp_warming_dir"]   = "warmer" if last5 > first5 else "cooler"

    # ── Rainfall insights ─────────────────────────────────
    insights["rain_mean_daily"]  = round(df["Rainfall"].mean(), 2)
    insights["rain_max_daily"]   = round(df["Rainfall"].max(), 2)
    insights["rain_max_date"]    = str(df.loc[df["Rainfall"].idxmax(), "Date"].date())
    insights["total_rain_years"] = round(df["Rainfall"].sum(), 0)

    wettest_year  = yearly.loc[yearly["Total_Rain"].idxmax()]
    driest_year   = yearly.loc[yearly["Total_Rain"].idxmin()]
    insights["wettest_year"]  = int(wettest_year["Year"])
    insights["wettest_rain"]  = round(wettest_year["Total_Rain"], 0)
    insights["driest_year"]   = int(driest_year["Year"])
    insights["driest_rain"]   = round(driest_year["Total_Rain"], 0)

    # ── Extreme events ────────────────────────────────────
    if "Anomaly_Label" in df.columns:
        ac = df["Anomaly_Label"].value_counts().to_dict()
        insights["heat_wave_days"]  = ac.get("Heat Wave", 0)
        insights["drought_days"]    = ac.get("Drought",   0)
        insights["flood_days"]      = ac.get("Flood Event", 0)

    # ── Seasonal ──────────────────────────────────────────
    seasonal_temp = df.groupby("Season")["Temperature"].mean().round(2)
    insights["hottest_season"]  = seasonal_temp.idxmax()
    insights["coolest_season"]  = seasonal_temp.idxmin()

    # ── Trend ─────────────────────────────────────────────
    if trend_results and "Temp" in trend_results:
        t = trend_results["Temp"]
        insights["temp_trend_slope"]  = t["slope"]
        insights["temp_r2"]           = t["r_squared"]
        insights["temp_significant"]  = t["significant"]

    # ── Anomaly ───────────────────────────────────────────
    if anomaly_table is not None and len(anomaly_table):
        insights["total_anomaly_days"] = len(anomaly_table)
        insights["anomaly_pct"] = round(100 * len(anomaly_table) / len(df), 2)

    # ── Forecast ─────────────────────────────────────────
    if forecast_results and "LR_Temp" in forecast_results.get("forecasts", {}):
        fc = forecast_results["forecasts"]["LR_Temp"]
        fut = fc[fc["Type"] == "Forecast"].tail(1)
        if len(fut):
            insights["forecasted_temp_horizon"] = int(fut["Year"].values[0])
            insights["forecasted_temp_value"]   = round(fut["Predicted"].values[0], 2)

    return insights


# ──────────────────────────────────────────────────────────
# 2. Build HTML Report
# ──────────────────────────────────────────────────────────
def build_html_report(
    insights: dict,
    df: pd.DataFrame,
    image_dir: str,
    output_path: str,
) -> str:
    """Generate a full HTML climate insights report."""

    # Collect available images
    all_imgs = []
    for subdir in ["eda", "trends", "anomalies", "forecasts"]:
        folder = os.path.join(image_dir, subdir)
        if os.path.isdir(folder):
            for f in sorted(os.listdir(folder)):
                if f.endswith(".png"):
                    all_imgs.append(os.path.join(folder, f))

    def badge(val, utype="info"):
        return f'<span class="badge {utype}">{val}</span>'

    city = df["City"].iloc[0] if "City" in df.columns else "—"
    year_min = df["Year"].min()
    year_max = df["Year"].max()

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>Climate Trend Analyzer — Insights Report</title>
  {REPORT_CSS}
</head>
<body>

<h1>🌍 Climate Trend Analyzer — Insights Report</h1>
<div class="box">
  <strong>Location:</strong> {city} &nbsp;|&nbsp;
  <strong>Period:</strong> {year_min} – {year_max} &nbsp;|&nbsp;
  <strong>Records:</strong> {len(df):,} daily observations &nbsp;|&nbsp;
  <strong>Generated:</strong> {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')}
</div>

<h2>🌡️ Temperature Insights</h2>
<div class="box">
  <table>
    <tr><th>Metric</th><th>Value</th></tr>
    <tr><td>Overall Mean Temperature</td>
        <td>{insights.get('temp_mean_all','—')} °C</td></tr>
    <tr><td>All-time Maximum</td>
        <td>{insights.get('temp_max','—')} °C
            on {insights.get('temp_max_date','—')}</td></tr>
    <tr><td>All-time Minimum</td>
        <td>{insights.get('temp_min','—')} °C
            on {insights.get('temp_min_date','—')}</td></tr>
    <tr><td>Hottest Year</td>
        <td>{insights.get('hottest_year','—')}
            ({insights.get('hottest_year_t','—')} °C avg)</td></tr>
    <tr><td>Coolest Year</td>
        <td>{insights.get('coolest_year','—')}
            ({insights.get('coolest_year_t','—')} °C avg)</td></tr>
    <tr><td>Warming Delta (First 5 vs Last 5 years)</td>
        <td>{badge(str(insights.get('temp_warming_delta','—')) + ' °C '
             + insights.get('temp_warming_dir',''),
             'up' if insights.get('temp_warming_dir') == 'warmer' else 'down')}</td></tr>
    <tr><td>Long-term Trend Slope</td>
        <td>{insights.get('temp_trend_slope','—')} °C/year</td></tr>
    <tr><td>Trend R²</td>
        <td>{insights.get('temp_r2','—')}</td></tr>
    <tr><td>Statistically Significant?</td>
        <td>{badge('Yes','up') if insights.get('temp_significant') else badge('No','warn')}</td></tr>
  </table>
</div>

<h2>🌧️ Rainfall Insights</h2>
<div class="box">
  <table>
    <tr><th>Metric</th><th>Value</th></tr>
    <tr><td>Daily Mean Rainfall</td>
        <td>{insights.get('rain_mean_daily','—')} mm</td></tr>
    <tr><td>Max Daily Rainfall (All-time)</td>
        <td>{insights.get('rain_max_daily','—')} mm
            on {insights.get('rain_max_date','—')}</td></tr>
    <tr><td>Wettest Year</td>
        <td>{insights.get('wettest_year','—')}
            ({insights.get('wettest_rain','—')} mm total)</td></tr>
    <tr><td>Driest Year</td>
        <td>{insights.get('driest_year','—')}
            ({insights.get('driest_rain','—')} mm total)</td></tr>
  </table>
</div>

<h2>⚠️ Extreme Events & Anomalies</h2>
<div class="box">
  <table>
    <tr><th>Event Type</th><th>Days Detected</th></tr>
    <tr><td>Heat Wave Days</td>
        <td>{badge(insights.get('heat_wave_days','—'), 'warn')}</td></tr>
    <tr><td>Drought Days</td>
        <td>{badge(insights.get('drought_days','—'), 'warn')}</td></tr>
    <tr><td>Flood Event Days</td>
        <td>{badge(insights.get('flood_days','—'), 'info')}</td></tr>
    <tr><td>Total Anomalous Days (all methods)</td>
        <td>{insights.get('total_anomaly_days','—')}
            ({insights.get('anomaly_pct','—')}%)</td></tr>
  </table>
</div>

<h2>🌸 Seasonal Patterns</h2>
<div class="box">
  <table>
    <tr><th>Metric</th><th>Season</th></tr>
    <tr><td>Hottest Season</td>
        <td>{badge(insights.get('hottest_season','—'), 'warn')}</td></tr>
    <tr><td>Coolest Season</td>
        <td>{badge(insights.get('coolest_season','—'), 'info')}</td></tr>
  </table>
</div>

<h2>🔮 Climate Forecast</h2>
<div class="box">
  <p>Based on linear regression trend analysis, by
     <strong>{insights.get('forecasted_temp_horizon','—')}</strong>
     the projected mean annual temperature is
     <strong>{insights.get('forecasted_temp_value','—')} °C</strong>.
  </p>
</div>

<h2>📊 Generated Visualizations</h2>
"""

    for img_path in all_imgs:
        rel = os.path.relpath(img_path, os.path.dirname(output_path))
        cap = os.path.splitext(os.path.basename(img_path))[0].replace("_", " ").title()
        html += f'<div class="box"><p><strong>{cap}</strong></p><img src="{rel}" alt="{cap}"></div>\n'

    html += f"""
<h2>📋 Key Takeaways</h2>
<div class="box">
  <ul>
    <li>The dataset covers <strong>{year_min}–{year_max}</strong> with <strong>{len(df):,} daily</strong> records.</li>
    <li>Mean temperature across the study period: <strong>{insights.get('temp_mean_all','—')} °C</strong>.</li>
    <li>Long-term warming trend detected at <strong>{insights.get('temp_trend_slope','—')} °C/year</strong>
        (R² = {insights.get('temp_r2','—')}).</li>
    <li>The region experienced <strong>{insights.get('heat_wave_days','—')} heat wave days</strong>,
        <strong>{insights.get('drought_days','—')} drought days</strong>, and
        <strong>{insights.get('flood_days','—')} flood event days</strong>.</li>
    <li>Forecast projects mean temperature of
        <strong>{insights.get('forecasted_temp_value','—')} °C</strong>
        by <strong>{insights.get('forecasted_temp_horizon','—')}</strong>.</li>
  </ul>
</div>

<footer>
  Climate Trend Analyzer | Auto-generated by src/insights_reporter.py |
  {datetime.datetime.now().strftime('%Y-%m-%d')}
</footer>
</body>
</html>"""

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"[✓] HTML report saved → {output_path}")
    return output_path


# ──────────────────────────────────────────────────────────
# 3. Save JSON Summary
# ──────────────────────────────────────────────────────────
def save_json_summary(insights: dict, path: str) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(insights, f, indent=2, default=str)
    print(f"[✓] JSON summary saved → {path}")
    return path


# ──────────────────────────────────────────────────────────
# 4. Print Console Summary
# ──────────────────────────────────────────────────────────
def print_console_summary(insights: dict) -> None:
    print("\n" + "=" * 55)
    print("  CLIMATE INSIGHTS SUMMARY")
    print("=" * 55)
    pairs = [
        ("Mean Temperature",       f"{insights.get('temp_mean_all','—')} °C"),
        ("All-time Max Temp",      f"{insights.get('temp_max','—')} °C  ({insights.get('temp_max_date','—')})"),
        ("All-time Min Temp",      f"{insights.get('temp_min','—')} °C  ({insights.get('temp_min_date','—')})"),
        ("Hottest Year",           f"{insights.get('hottest_year','—')} ({insights.get('hottest_year_t','—')} °C)"),
        ("Warming Delta",          f"{insights.get('temp_warming_delta','—')} °C ({insights.get('temp_warming_dir','—')})"),
        ("Trend Slope",            f"{insights.get('temp_trend_slope','—')} °C/yr  (R²={insights.get('temp_r2','—')})"),
        ("Heat Wave Days",         insights.get("heat_wave_days", "—")),
        ("Drought Days",           insights.get("drought_days",   "—")),
        ("Flood Event Days",       insights.get("flood_days",     "—")),
        ("Total Anomalous Days",   f"{insights.get('total_anomaly_days','—')} ({insights.get('anomaly_pct','—')}%)"),
        ("Forecast (end horizon)", f"{insights.get('forecasted_temp_value','—')} °C in {insights.get('forecasted_temp_horizon','—')}"),
    ]
    for label, val in pairs:
        print(f"  {label:<28}: {val}")
    print("=" * 55)


# ──────────────────────────────────────────────────────────
# Full reporting pipeline
# ──────────────────────────────────────────────────────────
def run_reporting(
    df: pd.DataFrame,
    image_dir: str,
    output_dir: str,
    trend_results: dict = None,
    anomaly_table: pd.DataFrame = None,
    forecast_results: dict = None,
) -> dict:
    print("\n" + "="*55)
    print("  INSIGHTS & REPORTING")
    print("="*55)

    insights = extract_insights(df, trend_results, anomaly_table, forecast_results)
    print_console_summary(insights)

    html_path = os.path.join(output_dir, "climate_insights_report.html")
    json_path = os.path.join(output_dir, "insights_summary.json")

    build_html_report(insights, df, image_dir, html_path)
    save_json_summary(insights, json_path)

    return {"insights": insights, "html_report": html_path, "json_summary": json_path}


# ── Standalone ────────────────────────────────────────────
if __name__ == "__main__":
    BASE   = os.path.dirname(os.path.dirname(__file__))
    proc   = os.path.join(BASE, "data", "processed", "climate_mumbai_processed.csv")
    imgdir = os.path.join(BASE, "images")
    outdir = os.path.join(BASE, "reports")

    df = pd.read_csv(proc, parse_dates=["Date"])
    run_reporting(df, imgdir, outdir)
