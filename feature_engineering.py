"""
feature_engineering.py
───────────────────────
Time-series decomposition + feature creation for the sales forecasting model.

Steps
-----
1. STL / classical decomposition (via statsmodels)
2. Calendar features  (week, month, quarter, year, day-of-year)
3. Lag features       (t-1, t-2, t-4, t-8, t-52)
4. Rolling statistics (mean & std over 4, 8, 13, 26-week windows)
5. Trend index        (integer counter normalised to [0, 1])
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import seasonal_decompose, STL


# ── Decomposition ────────────────────────────────────────────────────────────

def decompose(series: pd.Series, period: int = 52, model: str = "additive"):
    """
    Classical multiplicative / additive decomposition.

    Returns the statsmodels DecomposeResult object (trend, seasonal, resid).
    """
    result = seasonal_decompose(series, model=model, period=period, extrapolate_trend="freq")
    return result


def stl_decompose(series: pd.Series, period: int = 52):
    """Robust STL decomposition (handles outliers better than classical)."""
    stl = STL(series, period=period, robust=True)
    return stl.fit()


# ── Feature Engineering ──────────────────────────────────────────────────────

def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    idx = df.index
    df["week"]       = idx.isocalendar().week.astype(int)
    df["month"]      = idx.month
    df["quarter"]    = idx.quarter
    df["year"]       = idx.year
    df["day_of_year"]= idx.day_of_year
    # Fourier terms to capture annual seasonality smoothly
    df["sin_week"]   = np.sin(2 * np.pi * df["week"] / 52)
    df["cos_week"]   = np.cos(2 * np.pi * df["week"] / 52)
    df["sin_week2"]  = np.sin(4 * np.pi * df["week"] / 52)
    df["cos_week2"]  = np.cos(4 * np.pi * df["week"] / 52)
    return df


def add_lag_features(df: pd.DataFrame, target: str = "Weekly_Sales") -> pd.DataFrame:
    df = df.copy()
    for lag in [1, 2, 4, 8, 52]:
        df[f"lag_{lag}"] = df[target].shift(lag)
    return df


def add_rolling_features(df: pd.DataFrame, target: str = "Weekly_Sales") -> pd.DataFrame:
    df = df.copy()
    for window in [4, 8, 13, 26]:
        df[f"roll_mean_{window}"] = df[target].shift(1).rolling(window).mean()
        df[f"roll_std_{window}"]  = df[target].shift(1).rolling(window).std()
    return df


def add_trend_index(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    n = len(df)
    df["trend_idx"] = np.arange(n) / max(n - 1, 1)
    return df


def build_features(df: pd.DataFrame, target: str = "Weekly_Sales") -> pd.DataFrame:
    """
    Full feature-engineering pipeline.

    Returns a DataFrame with all engineered columns.
    NaN rows (from lag/rolling) are dropped.
    """
    df = add_trend_index(df)
    df = add_calendar_features(df)
    df = add_lag_features(df, target)
    df = add_rolling_features(df, target)
    df = df.dropna()
    return df


def get_feature_columns(df: pd.DataFrame, target: str = "Weekly_Sales") -> list[str]:
    """Return all feature column names (everything except the target)."""
    exclude = {target}
    return [c for c in df.columns if c not in exclude]
