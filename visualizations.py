"""
visualizations.py
──────────────────
All interactive Plotly charts for the Sales Forecasting Dashboard.

Charts
------
1.  sales_history        – Raw weekly sales over time + holiday markers
2.  decomposition        – Trend / Seasonal / Residual components (subplots)
3.  actual_vs_predicted  – Train & test actuals vs. model predictions
4.  forecast_chart       – Historical actuals + future forecast w/ confidence band
5.  residuals_chart      – Residuals distribution + Q-Q plot
6.  feature_importance   – Horizontal bar: top-N polynomial feature coefficients
7.  rolling_stats        – Rolling mean + std over time
8.  metrics_gauge        – KPI cards rendered as indicator traces
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# ── Colour palette ────────────────────────────────────────────────────────────
C_ACTUAL    = "#4C9BE8"
C_TRAIN     = "#2ECC71"
C_TEST      = "#F39C12"
C_FORECAST  = "#E74C3C"
C_BAND      = "rgba(231,76,60,0.15)"
C_TREND     = "#9B59B6"
C_SEASONAL  = "#1ABC9C"
C_RESIDUAL  = "#E67E22"
TEMPLATE    = "plotly_dark"

# ── 1. Sales History ─────────────────────────────────────────────────────────

def sales_history(series: pd.Series, title: str = "Weekly Sales History") -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=series.index, y=series.values,
        mode="lines", name="Weekly Sales",
        line=dict(color=C_ACTUAL, width=1.5),
        fill="tozeroy", fillcolor="rgba(76,155,232,0.10)",
    ))
    fig.update_layout(
        title=title, template=TEMPLATE,
        xaxis_title="Date", yaxis_title="Sales ($)",
        hovermode="x unified",
        margin=dict(l=40, r=20, t=50, b=40),
    )
    return fig


# ── 2. Decomposition ─────────────────────────────────────────────────────────

def decomposition_chart(decomp_result, title: str = "Time-Series Decomposition") -> go.Figure:
    """Works with both statsmodels DecomposeResult and STLFit."""
    observed = decomp_result.observed if hasattr(decomp_result, "observed") else decomp_result.endog
    trend    = decomp_result.trend
    seasonal = decomp_result.seasonal
    resid    = decomp_result.resid

    idx = observed.index if hasattr(observed, "index") else pd.RangeIndex(len(observed))

    fig = make_subplots(
        rows=4, cols=1,
        shared_xaxes=True,
        subplot_titles=["Observed", "Trend", "Seasonal", "Residual"],
        vertical_spacing=0.06,
    )

    def _add(y, row, color, name):
        fig.add_trace(
            go.Scatter(x=idx, y=np.array(y), mode="lines",
                       name=name, line=dict(color=color, width=1.5)),
            row=row, col=1,
        )

    _add(observed, 1, C_ACTUAL,   "Observed")
    _add(trend,    2, C_TREND,    "Trend")
    _add(seasonal, 3, C_SEASONAL, "Seasonal")
    _add(resid,    4, C_RESIDUAL, "Residual")

    fig.update_layout(
        title=title, template=TEMPLATE, height=700,
        showlegend=False,
        margin=dict(l=40, r=20, t=60, b=40),
    )
    return fig


# ── 3. Actual vs Predicted ────────────────────────────────────────────────────

def actual_vs_predicted(
    y_train: pd.Series, y_pred_train: np.ndarray,
    y_test: pd.Series,  y_pred_test: np.ndarray,
    title: str = "Actual vs Predicted Sales",
) -> go.Figure:
    fig = go.Figure()

    # Train actuals
    fig.add_trace(go.Scatter(
        x=y_train.index, y=y_train.values,
        mode="lines", name="Train Actual",
        line=dict(color=C_ACTUAL, width=1.5),
    ))
    # Train predictions
    fig.add_trace(go.Scatter(
        x=y_train.index, y=y_pred_train,
        mode="lines", name="Train Predicted",
        line=dict(color=C_TRAIN, width=1.5, dash="dot"),
    ))
    # Test actuals
    fig.add_trace(go.Scatter(
        x=y_test.index, y=y_test.values,
        mode="lines", name="Test Actual",
        line=dict(color=C_ACTUAL, width=2),
    ))
    # Test predictions
    fig.add_trace(go.Scatter(
        x=y_test.index, y=y_pred_test,
        mode="lines", name="Test Predicted",
        line=dict(color=C_TEST, width=2, dash="dash"),
    ))

    # Vertical separator via shape (avoids Plotly annotation bug on datetime axes)
    split_date = str(y_test.index[0].date())
    fig.add_shape(
        type="line", xref="x", yref="paper",
        x0=split_date, x1=split_date, y0=0, y1=1,
        line=dict(color="white", width=1, dash="dash"),
    )
    fig.add_annotation(
        x=split_date, y=1, xref="x", yref="paper",
        text="Train | Test", showarrow=False,
        xanchor="left", yanchor="top",
        font=dict(color="white", size=11),
    )

    fig.update_layout(
        title=title, template=TEMPLATE,
        xaxis_title="Date", yaxis_title="Sales ($)",
        hovermode="x unified",
        margin=dict(l=40, r=20, t=50, b=40),
    )
    return fig


# ── 4. Forecast Chart ────────────────────────────────────────────────────────

def forecast_chart(
    history: pd.Series,
    forecast_df: pd.DataFrame,
    title: str = "Sales Forecast",
    ci_pct: float = 0.10,          # ±10 % confidence band
) -> go.Figure:
    fc_vals  = forecast_df["Forecast"].values
    fc_upper = fc_vals * (1 + ci_pct)
    fc_lower = fc_vals * (1 - ci_pct)

    fig = go.Figure()

    # Historical
    fig.add_trace(go.Scatter(
        x=history.index, y=history.values,
        mode="lines", name="Historical",
        line=dict(color=C_ACTUAL, width=1.5),
    ))

    # Confidence band (filled area)
    fig.add_trace(go.Scatter(
        x=list(forecast_df.index) + list(forecast_df.index[::-1]),
        y=list(fc_upper) + list(fc_lower[::-1]),
        fill="toself", fillcolor=C_BAND,
        line=dict(color="rgba(0,0,0,0)"),
        hoverinfo="skip", name="±10% CI",
    ))

    # Forecast line
    fig.add_trace(go.Scatter(
        x=forecast_df.index, y=fc_vals,
        mode="lines+markers", name="Forecast",
        line=dict(color=C_FORECAST, width=2.5),
        marker=dict(size=4),
    ))

    fc_start = str(history.index[-1].date())
    fig.add_shape(
        type="line", xref="x", yref="paper",
        x0=fc_start, x1=fc_start, y0=0, y1=1,
        line=dict(color="grey", width=1, dash="dash"),
    )
    fig.add_annotation(
        x=fc_start, y=1, xref="x", yref="paper",
        text="Forecast start", showarrow=False,
        xanchor="left", yanchor="top",
        font=dict(color="grey", size=11),
    )

    fig.update_layout(
        title=title, template=TEMPLATE,
        xaxis_title="Date", yaxis_title="Sales ($)",
        hovermode="x unified",
        margin=dict(l=40, r=20, t=50, b=40),
    )
    return fig


# ── 5. Residuals ─────────────────────────────────────────────────────────────

def residuals_chart(
    y_true: np.ndarray, y_pred: np.ndarray,
    title: str = "Residual Analysis",
) -> go.Figure:
    residuals = y_true - y_pred

    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=["Residuals Distribution", "Residuals Over Predictions"],
    )

    fig.add_trace(
        go.Histogram(x=residuals, nbinsx=40, name="Residuals",
                     marker_color=C_RESIDUAL, opacity=0.75),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(x=y_pred, y=residuals, mode="markers", name="Residuals",
                   marker=dict(color=C_TEST, size=5, opacity=0.6)),
        row=1, col=2,
    )
    # Zero line
    fig.add_hline(y=0, line_dash="dash", line_color="white", row=1, col=2)

    fig.update_layout(
        title=title, template=TEMPLATE, height=400,
        showlegend=False,
        margin=dict(l=40, r=20, t=60, b=40),
    )
    fig.update_xaxes(title_text="Residual ($)", row=1, col=1)
    fig.update_xaxes(title_text="Predicted Sales ($)", row=1, col=2)
    fig.update_yaxes(title_text="Count", row=1, col=1)
    fig.update_yaxes(title_text="Residual ($)", row=1, col=2)
    return fig


# ── 6. Feature Importance ─────────────────────────────────────────────────────

def feature_importance_chart(coef_df: pd.DataFrame, top_n: int = 20) -> go.Figure:
    df = coef_df.head(top_n).copy()
    df["abs_coef"] = df["coefficient"].abs()
    df = df.sort_values("abs_coef")

    colors = [C_TRAIN if v >= 0 else C_FORECAST for v in df["coefficient"]]

    fig = go.Figure(go.Bar(
        x=df["coefficient"], y=df["feature"],
        orientation="h",
        marker_color=colors,
    ))
    fig.update_layout(
        title=f"Top {top_n} Feature Coefficients (Polynomial Expanded)",
        template=TEMPLATE, height=max(350, top_n * 22),
        xaxis_title="Coefficient Value",
        margin=dict(l=200, r=20, t=50, b=40),
    )
    return fig


# ── 7. Rolling Stats ──────────────────────────────────────────────────────────

def rolling_stats_chart(series: pd.Series, windows: list[int] = [4, 13, 26]) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=series.index, y=series.values,
        mode="lines", name="Actual", opacity=0.5,
        line=dict(color=C_ACTUAL, width=1),
    ))
    palette = [C_TREND, C_SEASONAL, C_TEST]
    for w, col in zip(windows, palette):
        fig.add_trace(go.Scatter(
            x=series.index, y=series.rolling(w).mean(),
            mode="lines", name=f"{w}-week MA",
            line=dict(color=col, width=2),
        ))
    fig.update_layout(
        title="Rolling Moving Averages", template=TEMPLATE,
        xaxis_title="Date", yaxis_title="Sales ($)",
        hovermode="x unified",
        margin=dict(l=40, r=20, t=50, b=40),
    )
    return fig


# ── 8. Metrics Gauges ────────────────────────────────────────────────────────

def metrics_indicators(metrics: dict) -> go.Figure:
    """Display MAE, RMSE, MAPE, R² as big-number indicators."""
    test = metrics.get("test", metrics)
    labels = ["MAE ($)", "RMSE ($)", "MAPE (%)", "R²"]
    values = [test["MAE"], test["RMSE"], test["MAPE"], test["R²"]]

    fig = make_subplots(
        rows=1, cols=4,
        specs=[[{"type": "indicator"}] * 4],
    )
    colors = [C_TEST, C_TEST, C_FORECAST, C_TRAIN]
    for i, (lbl, val, col) in enumerate(zip(labels, values, colors), start=1):
        fig.add_trace(
            go.Indicator(
                mode="number",
                value=val,
                title={"text": lbl, "font": {"size": 14}},
                number={"font": {"size": 32, "color": col}},
            ),
            row=1, col=i,
        )
    fig.update_layout(
        template=TEMPLATE, height=160,
        margin=dict(l=10, r=10, t=30, b=10),
    )
    return fig
