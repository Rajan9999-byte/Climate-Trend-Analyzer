"""
============================================================
 Climate Trend Analyzer — Streamlit Dashboard
 File: app/streamlit_app.py
 Purpose: Interactive single-page dashboard for climate
          trend analysis, anomaly detection & forecasting.

 Run: streamlit run app/streamlit_app.py
============================================================
"""

import os
import sys
import warnings
warnings.filterwarnings("ignore")

# ─── Path resolution ─────────────────────────────────────
APP_DIR  = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(APP_DIR)
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import streamlit as st
from scipy import stats

# ─── Page config ─────────────────────────────────────────
st.set_page_config(
    page_title="Climate Trend Analyzer",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ──────────────────────────────────────────
st.markdown("""
<style>
  /* Base */
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');
  html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

  /* Background */
  .stApp { background: #0d1117; color: #c9d1d9; }

  /* Sidebar */
  [data-testid="stSidebar"] {
    background: #161b22;
    border-right: 1px solid #21262d;
  }
  [data-testid="stSidebar"] * { color: #c9d1d9 !important; }

  /* Cards */
  .metric-card {
    background: linear-gradient(135deg, #161b22 0%, #1c2128 100%);
    border: 1px solid #30363d;
    border-radius: 12px;
    padding: 18px 22px;
    text-align: center;
    transition: transform 0.2s, box-shadow 0.2s;
  }
  .metric-card:hover {
    transform: translateY(-3px);
    box-shadow: 0 8px 24px rgba(88,166,255,0.15);
  }
  .metric-value {
    font-size: 2rem;
    font-weight: 700;
    color: #58a6ff;
    margin: 4px 0;
  }
  .metric-label {
    font-size: 0.78rem;
    color: #8b949e;
    text-transform: uppercase;
    letter-spacing: 0.06em;
  }
  .metric-delta {
    font-size: 0.85rem;
    margin-top: 4px;
  }
  .up   { color: #f78166; }
  .down { color: #3fb950; }

  /* Section headers */
  .section-header {
    background: linear-gradient(90deg, #1f6feb22, transparent);
    border-left: 3px solid #58a6ff;
    padding: 10px 16px;
    border-radius: 0 8px 8px 0;
    margin: 20px 0 14px 0;
    font-size: 1.05rem;
    font-weight: 600;
    color: #e6edf3;
  }

  /* Insight box */
  .insight-box {
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 8px;
    padding: 14px 18px;
    margin: 8px 0;
    line-height: 1.7;
  }
  .insight-box ul { margin: 0; padding-left: 20px; }
  .insight-box li { color: #c9d1d9; font-size: 0.9rem; }

  /* Badges */
  .badge {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 12px;
    font-size: 0.75rem;
    font-weight: 600;
  }
  .badge-red   { background: #3a1a1a; color: #f78166; }
  .badge-green { background: #1a3a2a; color: #3fb950; }
  .badge-blue  { background: #1a2a3a; color: #58a6ff; }
  .badge-gold  { background: #3a2a1a; color: #ffa657; }

  /* Divider */
  hr { border-color: #21262d; }

  /* Hide Streamlit branding */
  #MainMenu, footer, header { visibility: hidden; }
  .block-container { padding-top: 1rem; padding-bottom: 2rem; }
</style>
""", unsafe_allow_html=True)

# ─── Matplotlib dark theme ───────────────────────────────
plt.rcParams.update({
    "figure.dpi": 120, "figure.facecolor": "#161b22",
    "axes.facecolor": "#0d1117", "axes.edgecolor": "#30363d",
    "axes.labelcolor": "#c9d1d9", "axes.titlecolor": "#e6edf3",
    "xtick.color": "#8b949e", "ytick.color": "#8b949e",
    "grid.color": "#21262d", "grid.linewidth": 0.6,
    "text.color": "#c9d1d9", "legend.facecolor": "#161b22",
    "legend.edgecolor": "#30363d", "legend.labelcolor": "#c9d1d9",
})
PALETTE = ["#58a6ff", "#3fb950", "#f78166", "#d2a8ff",
           "#ffa657", "#79c0ff", "#56d364"]

MONTH_LABELS = ["Jan","Feb","Mar","Apr","May","Jun",
                "Jul","Aug","Sep","Oct","Nov","Dec"]
SEASON_ORDER = ["Winter","Spring","Summer","Monsoon","Autumn"]


# ══════════════════════════════════════════════════════════
# DATA LOADING & CACHING
# ══════════════════════════════════════════════════════════
@st.cache_data(show_spinner=False)
def load_or_generate(city: str) -> pd.DataFrame:
    """Load processed CSV or generate + process on first run."""
    if city == "multi_city":
        proc_path = os.path.join(ROOT_DIR, "data", "processed", "climate_data_multi_city.csv")
        # Wait, the output of preprocessing saves as data_multi_city.csv or climate_multi_city_processed.csv?
        # Let's check main.py. preprocessing saves it as what is passed.
    
    # Just looking for the processed file
    if city == "multi_city":
        proc_path = os.path.join(ROOT_DIR, "data", "processed", "climate_multi_city_processed.csv")
    else:
        proc_path = os.path.join(ROOT_DIR, "data", "processed", f"climate_{city.lower()}_processed.csv")

    if os.path.exists(proc_path):
        df = pd.read_csv(proc_path, parse_dates=["Date"])
    else:
        # Fallback to Mumbai if multi_city doesn't exist yet
        fallback_path = os.path.join(ROOT_DIR, "data", "processed", "climate_mumbai_processed.csv")
        if os.path.exists(fallback_path):
            st.warning("Multi-city dataset not found yet. Showing Mumbai data. Run `python main.py --multi` to generate all cities.")
            df = pd.read_csv(fallback_path, parse_dates=["Date"])
        else:
            st.error("Data not found. Run `python main.py` first.")
            st.stop()
    return df


def apply_filters(df, year_range, seasons, cities_sel):
    mask = (
        (df["Year"] >= year_range[0]) &
        (df["Year"] <= year_range[1])
    )
    if seasons:
        mask &= df["Season"].isin(seasons)
    if cities_sel and "City" in df.columns:
        mask &= df["City"].isin(cities_sel)
    return df[mask].copy()


# ══════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════
def render_sidebar(df: pd.DataFrame):
    with st.sidebar:
        st.markdown("""
        <div style='text-align:center; padding:16px 0 8px'>
          <span style='font-size:2.2rem'>🌍</span><br>
          <span style='font-size:1.1rem; font-weight:700;
                       color:#58a6ff'>Climate Trend Analyzer</span><br>
          <span style='font-size:0.75rem; color:#8b949e'>
            Data Science Portfolio Project
          </span>
        </div>
        <hr>
        """, unsafe_allow_html=True)

        st.markdown("### ⚙️ Filters")

        # Year range
        min_yr, max_yr = int(df["Year"].min()), int(df["Year"].max())
        year_range = st.slider(
            "Year Range", min_yr, max_yr, (min_yr, max_yr),
            help="Filter data to a specific time window"
        )

        # Season filter
        all_seasons = [s for s in SEASON_ORDER if s in df["Season"].unique()]
        seasons = st.multiselect(
            "Seasons", all_seasons, default=all_seasons
        )

        # City filter
        cities_avail = sorted(df["City"].unique().tolist()) if "City" in df.columns else []
        cities_sel = st.multiselect(
            "Cities", cities_avail,
            default=cities_avail[:1] if cities_avail else []
        )

        st.markdown("---")
        st.markdown("### 📂 Dataset Info")
        st.info(
            f"**Records:** {len(df):,}\n\n"
            f"**Period:** {df['Year'].min()} – {df['Year'].max()}\n\n"
            f"**Cities:** {', '.join(df['City'].unique())}"
        )

        st.markdown("---")
        st.markdown(
            "<div style='font-size:0.72rem; color:#8b949e; text-align:center'>"
            "Built with Python • Pandas • Statsmodels<br>"
            "Scikit-learn • Matplotlib • Streamlit"
            "</div>",
            unsafe_allow_html=True,
        )

    return year_range, seasons, cities_sel


# ══════════════════════════════════════════════════════════
# HEADER
# ══════════════════════════════════════════════════════════
def render_header():
    st.markdown("""
    <div style='padding:20px 0 8px'>
      <h1 style='margin:0; color:#e6edf3; font-size:1.9rem; font-weight:700'>
        🌍 Climate Trend Analyzer
      </h1>
      <p style='color:#8b949e; margin:6px 0 0; font-size:0.9rem'>
        Long-term climate trend analysis • Anomaly detection • Temperature forecasting
      </p>
    </div>
    <hr>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════
# KPI CARDS
# ══════════════════════════════════════════════════════════
def render_kpis(df: pd.DataFrame):
    st.markdown('<div class="section-header">📊 Key Climate Metrics</div>',
                unsafe_allow_html=True)

    yearly = df.groupby("Year")["Temperature"].mean()
    first5 = yearly.head(5).mean()
    last5  = yearly.tail(5).mean()
    delta  = round(last5 - first5, 2)
    delta_cls = "up" if delta > 0 else "down"
    delta_ico = "🔺" if delta > 0 else "🔻"

    anom_days = (
        df["Anomaly_Label"].value_counts().get("Normal", 0)
        if "Anomaly_Label" in df.columns else 0
    )
    total_anom = len(df) - anom_days if "Anomaly_Label" in df.columns else "—"

    extreme_rain = (df["Rainfall"] > 100).sum()

    metrics = [
        ("🌡️ Mean Temp",       f"{df['Temperature'].mean():.1f} °C",
         f"{delta:+.2f} °C vs early years", delta_cls),
        ("🔥 Max Temp",        f"{df['Temperature'].max():.1f} °C",
         f"On {df.loc[df['Temperature'].idxmax(),'Date'].strftime('%d %b %Y')}",
         "up"),
        ("🌧️ Avg Daily Rain",  f"{df['Rainfall'].mean():.1f} mm",
         f"Max: {df['Rainfall'].max():.0f} mm", "blue"),
        ("💧 Avg Humidity",    f"{df['Humidity'].mean():.1f} %",
         f"Min: {df['Humidity'].min():.0f}%  Max: {df['Humidity'].max():.0f}%",
         "blue"),
        ("⚠️ Anomaly Days",    str(total_anom),
         "Detected by injected labels", "up"),
        ("🌊 Extreme Rain Days", str(extreme_rain),
         "Rainfall > 100 mm/day", "up"),
    ]

    cols = st.columns(3)
    for i, (label, val, sub, cls) in enumerate(metrics):
        with cols[i % 3]:
            st.markdown(f"""
            <div class="metric-card">
              <div class="metric-label">{label}</div>
              <div class="metric-value">{val}</div>
              <div class="metric-delta {cls}">{sub}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════
# TAB 1 — OVERVIEW / EDA
# ══════════════════════════════════════════════════════════
def tab_overview(df: pd.DataFrame):
    st.markdown('<div class="section-header">📈 Yearly Climate Overview</div>',
                unsafe_allow_html=True)

    yearly = df.groupby("Year").agg(
        Avg_Temp=("Temperature", "mean"),
        Total_Rain=("Rainfall", "sum"),
        Avg_Humidity=("Humidity", "mean"),
    ).reset_index()

    fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True)
    fig.suptitle("Yearly Climate Trends", fontsize=13,
                 fontweight="bold", color="#e6edf3", y=1.01)

    for ax, col, label, clr in zip(
        axes,
        ["Avg_Temp", "Total_Rain", "Avg_Humidity"],
        ["Mean Temp (°C)", "Total Rainfall (mm)", "Mean Humidity (%)"],
        PALETTE[:3],
    ):
        ax.plot(yearly["Year"], yearly[col], color=clr,
                linewidth=2, marker="o", markersize=4, alpha=0.9)
        ax.fill_between(yearly["Year"], yearly[col],
                        yearly[col].min() * 0.97, alpha=0.15, color=clr)
        z = np.polyfit(yearly["Year"], yearly[col], 1)
        ax.plot(yearly["Year"], np.poly1d(z)(yearly["Year"]),
                "--", color="#f78166", linewidth=1.5,
                label=f"Trend: {z[0]:+.3f}/yr")
        ax.set_ylabel(label, fontsize=9)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.25)

    axes[-1].set_xlabel("Year", fontsize=10)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    # Monthly averages
    st.markdown('<div class="section-header">📅 Monthly Climate Patterns</div>',
                unsafe_allow_html=True)

    monthly = df.groupby("Month").agg(
        Avg_Temp=("Temperature", "mean"),
        Total_Rain=("Rainfall",  "sum"),
    ).reset_index()

    fig2, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4))
    a1.bar(monthly["Month"], monthly["Avg_Temp"],
           color=PALETTE[0], alpha=0.85, edgecolor="#0d1117")
    a1.set_xticks(range(1, 13)); a1.set_xticklabels(MONTH_LABELS, fontsize=8)
    a1.set_title("Avg Monthly Temperature (°C)", fontsize=10, fontweight="bold")
    a1.grid(True, axis="y", alpha=0.3)

    a2.bar(monthly["Month"], monthly["Total_Rain"],
           color=PALETTE[1], alpha=0.85, edgecolor="#0d1117")
    a2.set_xticks(range(1, 13)); a2.set_xticklabels(MONTH_LABELS, fontsize=8)
    a2.set_title("Total Monthly Rainfall (mm)", fontsize=10, fontweight="bold")
    a2.grid(True, axis="y", alpha=0.3)

    fig2.tight_layout()
    st.pyplot(fig2)
    plt.close(fig2)

    # Correlation
    st.markdown('<div class="section-header">🔗 Feature Correlation Matrix</div>',
                unsafe_allow_html=True)

    num_cols = ["Temperature", "Rainfall", "Humidity",
                "Wind_Speed", "Pressure"]
    avail = [c for c in num_cols if c in df.columns]
    corr  = df[avail].corr()

    fig3, ax3 = plt.subplots(figsize=(8, 6))
    sns.heatmap(corr, annot=True, fmt=".2f",
                cmap=sns.diverging_palette(220, 10, as_cmap=True),
                center=0, square=True, linewidths=0.5,
                cbar_kws={"shrink": 0.8},
                annot_kws={"size": 9}, ax=ax3)
    ax3.set_title("Pearson Correlation", fontsize=11, fontweight="bold")
    fig3.tight_layout()
    st.pyplot(fig3)
    plt.close(fig3)


# ══════════════════════════════════════════════════════════
# TAB 2 — TREND ANALYSIS
# ══════════════════════════════════════════════════════════
def tab_trends(df: pd.DataFrame):
    st.markdown('<div class="section-header">📉 Long-term Temperature Trend (OLS)</div>',
                unsafe_allow_html=True)

    yearly = df.groupby("Year").agg(
        Temp=("Temperature", "mean"),
        Rain=("Rainfall",    "sum"),
    ).reset_index()

    x, y = yearly["Year"].values, yearly["Temp"].values
    slope, intercept, r, p, _ = stats.linregress(x, y)

    col1, col2, col3 = st.columns(3)
    col1.metric("Slope",   f"{slope:+.4f} °C/yr")
    col2.metric("R²",      f"{r**2:.4f}")
    col3.metric("p-value", f"{p:.5f}",
                delta="Significant ✔" if p < 0.05 else "Not significant ✘")

    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(x, y, "o-", color=PALETTE[0], linewidth=2,
            markersize=5, label="Observed")
    ax.fill_between(x, y, y.min() * 0.96, alpha=0.12, color=PALETTE[0])
    ax.plot(x, slope * x + intercept, "--", color=PALETTE[2],
            linewidth=2, label=f"Trend: {slope:+.4f} °C/yr  |  R²={r**2:.3f}")
    ax.set_title("Yearly Mean Temperature — OLS Linear Trend",
                 fontsize=12, fontweight="bold")
    ax.set_ylabel("Mean Temp (°C)", fontsize=10)
    ax.set_xlabel("Year", fontsize=10)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    # Seasonal heatmap
    st.markdown('<div class="section-header">🗓️ Monthly Temperature Heatmap (Year × Month)</div>',
                unsafe_allow_html=True)

    pivot = df.pivot_table(
        values="Temperature", index="Month", columns="Year", aggfunc="mean"
    )
    fig2, ax2 = plt.subplots(figsize=(16, 5))
    im = ax2.imshow(pivot.values, aspect="auto", cmap="RdYlBu_r",
                    origin="upper", interpolation="nearest")
    ax2.set_yticks(range(12)); ax2.set_yticklabels(MONTH_LABELS, fontsize=8)
    ax2.set_xticks(range(len(pivot.columns)))
    ax2.set_xticklabels(pivot.columns.tolist(), fontsize=7, rotation=45)
    ax2.set_xlabel("Year", fontsize=10)
    ax2.set_ylabel("Month", fontsize=10)
    ax2.set_title("Monthly Mean Temperature Heatmap", fontsize=11, fontweight="bold")
    fig2.colorbar(im, ax=ax2, fraction=0.025, pad=0.02).set_label("°C", fontsize=9)
    fig2.tight_layout()
    st.pyplot(fig2)
    plt.close(fig2)

    # Decade comparison
    st.markdown('<div class="section-header">🏛️ Decade-wise Comparison</div>',
                unsafe_allow_html=True)

    df2 = df.copy()
    df2["Decade"] = (df2["Year"] // 10) * 10
    dec = df2.groupby("Decade").agg(
        Avg_Temp=("Temperature", "mean"),
        Total_Rain=("Rainfall",  "sum"),
    ).reset_index()
    dec["Label"] = dec["Decade"].astype(str) + "s"

    fig3, (d1, d2) = plt.subplots(1, 2, figsize=(12, 4))
    d1.bar(dec["Label"], dec["Avg_Temp"],
           color=PALETTE[0], alpha=0.85, edgecolor="#0d1117")
    d1.set_title("Avg Temperature by Decade", fontsize=10, fontweight="bold")
    d1.grid(True, axis="y", alpha=0.3)
    d2.bar(dec["Label"], dec["Total_Rain"],
           color=PALETTE[1], alpha=0.85, edgecolor="#0d1117")
    d2.set_title("Total Rainfall by Decade", fontsize=10, fontweight="bold")
    d2.grid(True, axis="y", alpha=0.3)
    fig3.tight_layout()
    st.pyplot(fig3)
    plt.close(fig3)


# ══════════════════════════════════════════════════════════
# TAB 3 — ANOMALY DETECTION
# ══════════════════════════════════════════════════════════
def tab_anomalies(df: pd.DataFrame):
    st.markdown('<div class="section-header">🚨 Climate Anomaly Detection</div>',
                unsafe_allow_html=True)

    method = st.selectbox(
        "Detection Method",
        ["Z-Score (Temperature)", "IQR (Rainfall)", "Injected Labels"],
        help="Choose the anomaly detection method to visualize"
    )
    threshold = st.slider("Z-Score / IQR Threshold", 1.0, 4.0, 3.0, 0.1)

    df2 = df.copy().sort_values("Date")

    if method == "Z-Score (Temperature)":
        mu, sig = df2["Temperature"].mean(), df2["Temperature"].std()
        df2["Z"] = (df2["Temperature"] - mu) / sig
        df2["Anomaly"] = df2["Z"].abs() > threshold

        fig, axes = plt.subplots(2, 1, figsize=(14, 7), sharex=True)
        norm = df2[~df2["Anomaly"]]
        anom = df2[df2["Anomaly"]]

        axes[0].plot(df2["Date"], df2["Temperature"],
                     color="#30363d", linewidth=0.4, alpha=0.7)
        axes[0].scatter(anom["Date"], anom["Temperature"],
                        color=PALETTE[2], s=10, zorder=5, label=f"Anomaly (|Z|>{threshold})")
        axes[0].set_ylabel("Temperature (°C)", fontsize=9)
        axes[0].legend(fontsize=8)
        axes[0].grid(True, alpha=0.2)
        axes[0].set_title("Temperature with Z-Score Anomalies", fontsize=10, fontweight="bold")

        axes[1].plot(df2["Date"], df2["Z"],
                     color=PALETTE[0], linewidth=0.6, alpha=0.8)
        axes[1].axhline(threshold,  color=PALETTE[2], linestyle="--", linewidth=1.2)
        axes[1].axhline(-threshold, color=PALETTE[2], linestyle="--", linewidth=1.2)
        axes[1].axhline(0, color="#8b949e", linewidth=0.5)
        axes[1].set_ylabel("Z-Score", fontsize=9)
        axes[1].set_xlabel("Date", fontsize=9)
        axes[1].grid(True, alpha=0.2)

        n_anom = df2["Anomaly"].sum()
        st.info(f"**{n_anom}** anomalous days detected ({100*n_anom/len(df2):.2f}% of data)")

    elif method == "IQR (Rainfall)":
        Q1 = df2["Rainfall"].quantile(0.25)
        Q3 = df2["Rainfall"].quantile(0.75)
        IQR = Q3 - Q1
        hi  = Q3 + threshold * IQR
        df2["Anomaly"] = df2["Rainfall"] > hi

        fig, ax = plt.subplots(figsize=(14, 5))
        ax.plot(df2["Date"], df2["Rainfall"],
                color=PALETTE[1], linewidth=0.5, alpha=0.7, label="Rainfall")
        ax.scatter(df2[df2["Anomaly"]]["Date"],
                   df2[df2["Anomaly"]]["Rainfall"],
                   color=PALETTE[2], s=15, zorder=5, label="Extreme Rainfall")
        ax.axhline(hi, color=PALETTE[3], linestyle="--",
                   linewidth=1.5, label=f"IQR threshold ({hi:.1f} mm)")
        ax.set_ylabel("Rainfall (mm)", fontsize=9)
        ax.set_xlabel("Date", fontsize=9)
        ax.set_title("Rainfall with IQR-Based Anomalies", fontsize=10, fontweight="bold")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.2)

        n_anom = df2["Anomaly"].sum()
        st.info(f"**{n_anom}** extreme rainfall days detected ({100*n_anom/len(df2):.2f}%)")

    else:  # Injected Labels
        if "Anomaly_Label" not in df2.columns:
            st.warning("Anomaly labels not found. Run `python main.py` first.")
            return

        counts = df2["Anomaly_Label"].value_counts().reset_index()
        counts.columns = ["Event", "Days"]

        col1, col2 = st.columns([2, 1])
        with col1:
            fig, ax = plt.subplots(figsize=(12, 4))
            colors = [PALETTE[0], PALETTE[2], PALETTE[4], PALETTE[1]]
            wedges, texts, autotexts = ax.pie(
                counts["Days"], labels=counts["Event"],
                colors=colors[:len(counts)], autopct="%1.1f%%",
                startangle=90, pctdistance=0.82,
                wedgeprops=dict(width=0.55, edgecolor="#0d1117"),
            )
            for t in texts:    t.set_color("#c9d1d9")
            for a in autotexts: a.set_color("#0d1117"); a.set_fontweight("bold")
            ax.set_title("Event Type Distribution", fontsize=11, fontweight="bold")
        with col2:
            st.dataframe(counts, use_container_width=True)

    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    # Annual event bar chart
    if "Anomaly_Label" in df.columns:
        st.markdown('<div class="section-header">📆 Annual Climate Events</div>',
                    unsafe_allow_html=True)
        yearly_ev = (
            df[df["Anomaly_Label"] != "Normal"]
            .groupby(["Year", "Anomaly_Label"]).size()
            .unstack(fill_value=0).reset_index()
        )
        event_types = [c for c in ["Heat Wave","Drought","Flood Event"]
                       if c in yearly_ev.columns]
        fig2, ax2 = plt.subplots(figsize=(13, 4))
        bottom = np.zeros(len(yearly_ev))
        clrs   = [PALETTE[2], PALETTE[4], PALETTE[1]]
        for evt, clr in zip(event_types, clrs):
            if evt in yearly_ev.columns:
                ax2.bar(yearly_ev["Year"], yearly_ev[evt],
                        bottom=bottom, color=clr, alpha=0.85,
                        label=evt, edgecolor="#0d1117", linewidth=0.3)
                bottom += yearly_ev[evt].values
        ax2.set_title("Anomalous Event Days per Year", fontsize=10, fontweight="bold")
        ax2.set_ylabel("Days", fontsize=9)
        ax2.legend(fontsize=8)
        ax2.grid(True, axis="y", alpha=0.3)
        fig2.tight_layout()
        st.pyplot(fig2)
        plt.close(fig2)


# ══════════════════════════════════════════════════════════
# TAB 4 — FORECASTING
# ══════════════════════════════════════════════════════════
def tab_forecasting(df: pd.DataFrame):
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    st.markdown('<div class="section-header">🔮 Climate Forecasting</div>',
                unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    target_label = col1.selectbox(
        "Forecast Target",
        ["Temperature", "Rainfall", "Humidity"]
    )
    horizon = col2.slider("Forecast Horizon (years)", 5, 20, 10)

    target_map = {"Temperature": "mean", "Rainfall": "sum", "Humidity": "mean"}
    agg_fn = target_map[target_label]

    yearly = df.groupby("Year")[target_label].agg(agg_fn).reset_index()
    yearly.columns = ["Year", "Value"]

    X = yearly["Year"].values.reshape(-1, 1)
    X2 = np.column_stack([X, X**2])
    y  = yearly["Value"].values

    model = LinearRegression().fit(X2, y)
    y_pred = model.predict(X2)
    mae  = mean_absolute_error(y, y_pred)
    rmse = np.sqrt(mean_squared_error(y, y_pred))
    r2   = r2_score(y, y_pred)

    fut_years = np.arange(yearly["Year"].max()+1,
                          yearly["Year"].max()+horizon+1)
    X_fut = np.column_stack([fut_years.reshape(-1,1), fut_years.reshape(-1,1)**2])
    y_fut = model.predict(X_fut)
    std_r  = (y - y_pred).std()

    c1, c2, c3 = st.columns(3)
    c1.metric("MAE",  f"{mae:.3f}")
    c2.metric("RMSE", f"{rmse:.3f}")
    c3.metric("R²",   f"{r2:.3f}")

    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(yearly["Year"], y, "o-",
            color=PALETTE[0], linewidth=2, markersize=5, label="Observed")
    ax.plot(yearly["Year"], y_pred, "--",
            color="#8b949e", linewidth=1.5, label="Model Fit")
    ax.plot(fut_years, y_fut, "o-",
            color=PALETTE[2], linewidth=2.2, markersize=6, label="Forecast")
    ax.fill_between(fut_years,
                    y_fut - 1.96 * std_r,
                    y_fut + 1.96 * std_r,
                    color=PALETTE[2], alpha=0.18, label="95% CI")
    ax.axvline(yearly["Year"].max() + 0.5,
               color="#30363d", linestyle=":", linewidth=1.5)
    ax.set_title(
        f"{target_label} Forecast — Polynomial Regression ({horizon}-yr horizon)",
        fontsize=11, fontweight="bold"
    )
    ax.set_ylabel(target_label, fontsize=10)
    ax.set_xlabel("Year", fontsize=10)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    # Forecast table
    st.markdown('<div class="section-header">📋 Forecast Values Table</div>',
                unsafe_allow_html=True)
    fc_df = pd.DataFrame({
        "Year":      fut_years,
        "Forecast":  y_fut.round(3),
        "CI Lower":  (y_fut - 1.96*std_r).round(3),
        "CI Upper":  (y_fut + 1.96*std_r).round(3),
    })
    st.dataframe(fc_df.style.format(precision=2), use_container_width=True)


# ══════════════════════════════════════════════════════════
# TAB 5 — DATA EXPLORER
# ══════════════════════════════════════════════════════════
def tab_data_explorer(df: pd.DataFrame):
    st.markdown('<div class="section-header">🔎 Raw Data Explorer</div>',
                unsafe_allow_html=True)

    st.markdown("**Dataset Preview**")
    rows = st.slider("Rows to display", 10, 200, 50)
    st.dataframe(df.head(rows), use_container_width=True)

    st.markdown("**Descriptive Statistics**")
    num_cols = ["Temperature", "Rainfall", "Humidity", "Wind_Speed", "Pressure"]
    avail = [c for c in num_cols if c in df.columns]
    st.dataframe(df[avail].describe().round(3), use_container_width=True)

    st.markdown("**Missing Values**")
    missing = df.isnull().sum().reset_index()
    missing.columns = ["Column", "Missing Count"]
    missing["Missing %"] = (missing["Missing Count"] / len(df) * 100).round(2)
    st.dataframe(missing, use_container_width=True)

    st.markdown("**Anomaly Label Distribution**")
    if "Anomaly_Label" in df.columns:
        ac = df["Anomaly_Label"].value_counts().reset_index()
        ac.columns = ["Label", "Count"]
        ac["Percent"] = (ac["Count"] / len(df) * 100).round(2)
        st.dataframe(ac, use_container_width=True)

    # Download button
    csv_bytes = df.to_csv(index=False).encode()
    st.download_button(
        "⬇️ Download Filtered Dataset (CSV)",
        data=csv_bytes,
        file_name="climate_data_filtered.csv",
        mime="text/csv",
    )


# ══════════════════════════════════════════════════════════
# MAIN APP
# ══════════════════════════════════════════════════════════
def main():
    render_header()

    # Load data
    with st.spinner("Loading climate dataset…"):
        df_full = load_or_generate("multi_city")

    # Sidebar filters
    year_range, seasons, cities_sel = render_sidebar(df_full)

    # Apply filters
    df = apply_filters(df_full, year_range,
                       seasons if seasons else df_full["Season"].unique().tolist(),
                       cities_sel if cities_sel else df_full["City"].unique().tolist())

    if df.empty:
        st.warning("No data matches the current filters. Please broaden your selection.")
        st.stop()

    # KPI cards
    render_kpis(df)

    # Tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 Overview & EDA",
        "📉 Trend Analysis",
        "🚨 Anomaly Detection",
        "🔮 Forecasting",
        "🔎 Data Explorer",
    ])

    with tab1: tab_overview(df)
    with tab2: tab_trends(df)
    with tab3: tab_anomalies(df)
    with tab4: tab_forecasting(df)
    with tab5: tab_data_explorer(df)


if __name__ == "__main__":
    main()
