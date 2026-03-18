"""
app.py  –  Sales Forecasting Dashboard
═══════════════════════════════════════
Streamlit entry-point that wires together:
  data_loader  →  feature_engineering  →  model  →  visualizations

Run:
    streamlit run app.py
"""

from __future__ import annotations

import time
import numpy as np
import pandas as pd
import streamlit as st

# ── Page config (must be first Streamlit call) ───────────────────────────────
st.set_page_config(
    page_title="Sales Forecasting Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Local modules ────────────────────────────────────────────────────────────
import data_loader          as dl
import feature_engineering  as fe
import model                as md
import visualizations       as vz

# ── Helpers ──────────────────────────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def load_data():
    """Load and cache the raw dataset (generate if missing)."""
    from pathlib import Path
    if not (Path("data") / "store_sales.csv").exists():
        import generate_data  # noqa: F401 – runs as side-effect
    return dl.load_raw()


@st.cache_data(show_spinner=False)
def get_series(store: int, dept: int | None):
    raw = load_data()
    agg = dl.aggregate(raw, store=store, dept=dept)
    return dl.fill_missing(agg)


@st.cache_data(show_spinner=False)
def run_pipeline(store: int, dept: int | None, poly_degree: int, alpha: float,
                 test_frac: float, decomp_model: str, n_forecast: int):
    series_df = get_series(store, dept)

    # Feature engineering
    feat_df = fe.build_features(series_df, target="Weekly_Sales")

    # Decomposition
    decomp = fe.decompose(series_df["Weekly_Sales"], model=decomp_model)

    # Train
    result = md.train(
        feat_df,
        target="Weekly_Sales",
        poly_degree=poly_degree,
        alpha=alpha,
        test_frac=test_frac,
    )

    # Forecast
    fc_df = md.forecast(result, feat_df, target="Weekly_Sales", n_weeks=n_forecast)

    return series_df, feat_df, decomp, result, fc_df


# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("⚙️ Configuration")
    st.markdown("---")

    raw_data = load_data()
    stores   = dl.get_stores(raw_data)
    depts    = dl.get_depts(raw_data)

    st.subheader("📦 Data Selection")
    store_sel = st.selectbox("Store", stores, index=0)
    dept_mode = st.radio("Department", ["All (aggregated)", "Specific"], horizontal=True)
    dept_sel  = None
    if dept_mode == "Specific":
        dept_sel = st.selectbox("Dept ID", depts, index=0)

    st.markdown("---")
    st.subheader("🔬 Model Hyperparameters")
    poly_degree   = st.slider("Polynomial Degree", 1, 3, 2)
    alpha         = st.select_slider("Ridge α (regularisation)",
                                     options=[0.01, 0.1, 1.0, 10.0, 100.0], value=1.0)
    test_frac     = st.slider("Test Set Size (%)", 10, 35, 20) / 100
    decomp_model  = st.radio("Decomposition Model", ["additive", "multiplicative"], horizontal=True)

    st.markdown("---")
    st.subheader("🔮 Forecast Horizon")
    n_forecast = st.slider("Weeks to forecast", 4, 52, 26)

    st.markdown("---")
    run_btn = st.button("🚀 Run Pipeline", use_container_width=True, type="primary")


# ── Session state ────────────────────────────────────────────────────────────
if "pipeline_ran" not in st.session_state:
    st.session_state.pipeline_ran = False

if run_btn:
    st.session_state.pipeline_ran = True
    st.session_state.cfg = dict(
        store=store_sel, dept=dept_sel,
        poly_degree=poly_degree, alpha=alpha,
        test_frac=test_frac, decomp_model=decomp_model,
        n_forecast=n_forecast,
    )

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown(
    """
    <h1 style='text-align:center; font-size:2.4rem; margin-bottom:0'>
        📈 Sales Forecasting Dashboard
    </h1>
    <p style='text-align:center; color:#aaa; margin-top:4px'>
        Inventory Planning & Business Intelligence  •  Powered by Scikit-learn & Plotly
    </p>
    <hr>
    """,
    unsafe_allow_html=True,
)

# ── Landing state ─────────────────────────────────────────────────────────────
if not st.session_state.pipeline_ran:
    st.info(
        "👈  **Select your store / department and model settings from the sidebar, "
        "then hit *Run Pipeline* to start.**",
        icon="ℹ️",
    )
    st.markdown("### What this dashboard does")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(
            """
            **📊 Data Pipeline**
            - Loads Walmart-style weekly sales data
            - Handles missing values (MarkDown columns)
            - Filters by store and department
            """
        )
    with col2:
        st.markdown(
            """
            **🧠 ML Pipeline**
            - Lag features & rolling statistics
            - Polynomial feature expansion
            - Ridge Regression (regularised LR)
            - Chronological train/test split
            """
        )
    with col3:
        st.markdown(
            """
            **📈 Forecasting**
            - Recursive multi-step prediction
            - ±10 % confidence band
            - Up to 52 weeks ahead
            - Interactive Plotly charts
            """
        )
    st.stop()


# ── Run pipeline ──────────────────────────────────────────────────────────────
cfg = st.session_state.cfg
with st.spinner("Running ML pipeline…"):
    t0 = time.time()
    series_df, feat_df, decomp, result, fc_df = run_pipeline(**cfg)
    elapsed = time.time() - t0

dept_label = f"Dept {cfg['dept']}" if cfg['dept'] else "All Departments"
st.caption(f"Store {cfg['store']}  •  {dept_label}  •  pipeline finished in {elapsed:.1f}s")


# ══════════════════════════════════════════════════════════════════════════════
# TAB LAYOUT
# ══════════════════════════════════════════════════════════════════════════════
tabs = st.tabs([
    "📊 Overview",
    "🔍 Decomposition",
    "🤖 Model Performance",
    "🔮 Forecast",
    "📉 Residuals",
    "🔢 Feature Importance",
    "📋 Data Explorer",
])

# ─── TAB 0 : Overview ────────────────────────────────────────────────────────
with tabs[0]:
    st.subheader("Dataset Summary")
    info = dl.describe_data(series_df)
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Weeks", f"{info['rows']:,}")
    c2.metric("Date Range", info["date_range"])
    c3.metric("Total Sales", info["total_sales"])
    c4.metric("Avg Weekly Sales", info["avg_weekly_sales"])
    c5.metric("Missing Data", info["missing_pct"])

    st.markdown("#### Weekly Sales History")
    fig_hist = vz.sales_history(
        series_df["Weekly_Sales"],
        title=f"Store {cfg['store']} — {dept_label} Weekly Sales",
    )
    st.plotly_chart(fig_hist, use_container_width=True)

    st.markdown("#### Rolling Moving Averages")
    fig_roll = vz.rolling_stats_chart(series_df["Weekly_Sales"])
    st.plotly_chart(fig_roll, use_container_width=True)


# ─── TAB 1 : Decomposition ───────────────────────────────────────────────────
with tabs[1]:
    st.subheader("Time-Series Decomposition")
    st.markdown(
        f"> **{cfg['decomp_model'].capitalize()} decomposition** — "
        "separates the sales signal into trend, seasonality, and residual noise."
    )
    fig_decomp = vz.decomposition_chart(
        decomp,
        title=f"{cfg['decomp_model'].capitalize()} Decomposition — Store {cfg['store']}",
    )
    st.plotly_chart(fig_decomp, use_container_width=True)

    st.markdown("#### Engineered Feature Preview")
    preview_cols = [
        "Weekly_Sales", "trend_idx",
        "sin_week", "cos_week",
        "lag_1", "lag_4", "lag_52",
        "roll_mean_4", "roll_mean_13",
    ]
    avail = [c for c in preview_cols if c in feat_df.columns]
    st.dataframe(feat_df[avail].tail(20).style.format("{:.2f}"), use_container_width=True)


# ─── TAB 2 : Model Performance ───────────────────────────────────────────────
with tabs[2]:
    st.subheader("Model Performance")

    # Metric indicators
    fig_kpi = vz.metrics_indicators(result.metrics)
    st.plotly_chart(fig_kpi, use_container_width=True)

    # Metrics table
    m_train = result.metrics["train"]
    m_test  = result.metrics["test"]
    metrics_df = pd.DataFrame(
        {"Metric": list(m_train.keys()),
         "Train": list(m_train.values()),
         "Test":  list(m_test.values())}
    )
    st.dataframe(metrics_df.set_index("Metric"), use_container_width=True)

    st.markdown("#### Actual vs Predicted")
    fig_avp = vz.actual_vs_predicted(
        result.y_train, result.y_pred_train,
        result.y_test,  result.y_pred_test,
    )
    st.plotly_chart(fig_avp, use_container_width=True)

    st.markdown("#### Model Configuration")
    st.json({
        "polynomial_degree": cfg["poly_degree"],
        "ridge_alpha":       cfg["alpha"],
        "test_fraction":     cfg["test_frac"],
        "n_train_samples":   len(result.X_train),
        "n_test_samples":    len(result.X_test),
        "n_features_raw":    len(result.feature_cols),
        "n_features_poly":   len(result.coef_df),
    })


# ─── TAB 3 : Forecast ────────────────────────────────────────────────────────
with tabs[3]:
    st.subheader(f"Recursive {cfg['n_forecast']}-Week Forecast")
    fig_fc = vz.forecast_chart(
        series_df["Weekly_Sales"],
        fc_df,
        title=f"Store {cfg['store']} — {dept_label}  |  {cfg['n_forecast']}-Week Forecast",
    )
    st.plotly_chart(fig_fc, use_container_width=True)

    # Summary stats
    fc_mean  = fc_df["Forecast"].mean()
    fc_total = fc_df["Forecast"].sum()
    fc_max   = fc_df["Forecast"].max()
    fc_min   = fc_df["Forecast"].min()
    cc1, cc2, cc3, cc4 = st.columns(4)
    cc1.metric("Avg Weekly Forecast", f"${fc_mean:,.0f}")
    cc2.metric("Total Forecast Revenue", f"${fc_total:,.0f}")
    cc3.metric("Peak Week Forecast", f"${fc_max:,.0f}")
    cc4.metric("Low Week Forecast", f"${fc_min:,.0f}")

    st.markdown("#### Forecast Table")
    fc_display = fc_df.copy()
    fc_display["Forecast ($)"] = fc_display["Forecast"].map("${:,.0f}".format)
    fc_display["Upper (+10%)"] = (fc_df["Forecast"] * 1.10).map("${:,.0f}".format)
    fc_display["Lower (-10%)"] = (fc_df["Forecast"] * 0.90).map("${:,.0f}".format)
    st.dataframe(fc_display[["Forecast ($)", "Upper (+10%)", "Lower (-10%)"]],
                 use_container_width=True)


# ─── TAB 4 : Residuals ───────────────────────────────────────────────────────
with tabs[4]:
    st.subheader("Residual Analysis (Test Set)")
    fig_res = vz.residuals_chart(
        result.y_test.values, result.y_pred_test,
        title="Test Set Residuals",
    )
    st.plotly_chart(fig_res, use_container_width=True)

    # Stats
    residuals = result.y_test.values - result.y_pred_test
    rc1, rc2, rc3, rc4 = st.columns(4)
    rc1.metric("Mean Residual", f"${residuals.mean():,.0f}")
    rc2.metric("Std Residual",  f"${residuals.std():,.0f}")
    rc3.metric("Max Residual",  f"${residuals.max():,.0f}")
    rc4.metric("Min Residual",  f"${residuals.min():,.0f}")


# ─── TAB 5 : Feature Importance ──────────────────────────────────────────────
with tabs[5]:
    st.subheader("Polynomial Feature Importance")
    st.markdown(
        "Ridge regression coefficients after polynomial expansion. "
        "Green = positive effect, red = negative effect."
    )
    top_n = st.slider("Top N features", 10, min(50, len(result.coef_df)), 20)
    fig_fi = vz.feature_importance_chart(result.coef_df, top_n=top_n)
    st.plotly_chart(fig_fi, use_container_width=True)

    st.markdown("#### Full Coefficient Table")
    st.dataframe(
        result.coef_df.style.background_gradient(subset=["coefficient"], cmap="RdYlGn"),
        use_container_width=True, height=300,
    )


# ─── TAB 6 : Data Explorer ────────────────────────────────────────────────────
with tabs[6]:
    st.subheader("Raw Aggregated Data")

    # Date range filter
    min_d = series_df.index.min().date()
    max_d = series_df.index.max().date()
    d_range = st.date_input("Date range", value=(min_d, max_d),
                            min_value=min_d, max_value=max_d)
    if len(d_range) == 2:
        mask = (series_df.index.date >= d_range[0]) & (series_df.index.date <= d_range[1])
        filtered = series_df.loc[mask]
    else:
        filtered = series_df

    st.dataframe(filtered.style.format("{:.2f}"), use_container_width=True)

    # Download
    csv = filtered.to_csv().encode("utf-8")
    st.download_button(
        "⬇️ Download filtered data as CSV",
        data=csv,
        file_name=f"store{cfg['store']}_{dept_label.replace(' ', '_')}.csv",
        mime="text/csv",
    )


# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<p style='text-align:center;color:#555;font-size:0.8rem'>"
    "Sales Forecasting Dashboard  •  Python · Pandas · Scikit-learn · Plotly · Streamlit"
    "</p>",
    unsafe_allow_html=True,
)
