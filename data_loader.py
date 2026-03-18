"""
data_loader.py
──────────────
Load and preprocess the store sales CSV.
Returns a clean, date-indexed DataFrame aggregated to the chosen granularity.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path


DATA_PATH = Path(__file__).parent / "data" / "store_sales.csv"


# ── Public API ───────────────────────────────────────────────────────────────

def load_raw(path: str | Path = DATA_PATH) -> pd.DataFrame:
    """Load the raw CSV and parse dates."""
    df = pd.read_csv(path, parse_dates=["Date"])
    df.sort_values("Date", inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


def get_stores(df: pd.DataFrame) -> list[int]:
    return sorted(df["Store"].unique().tolist())


def get_depts(df: pd.DataFrame) -> list[int]:
    return sorted(df["Dept"].unique().tolist())


def aggregate(
    df: pd.DataFrame,
    store: int | None = None,
    dept: int | None = None,
) -> pd.DataFrame:
    """
    Filter by store / dept and aggregate weekly sales.

    Returns a DataFrame indexed by Date with columns:
        Weekly_Sales, IsHoliday, Temperature, Fuel_Price,
        MarkDown1, MarkDown2, CPI, Unemployment
    """
    if store is not None:
        df = df[df["Store"] == store]
    if dept is not None:
        df = df[df["Dept"] == dept]

    agg = (
        df.groupby("Date")
        .agg(
            Weekly_Sales=("Weekly_Sales", "sum"),
            IsHoliday=("IsHoliday", "max"),
            Temperature=("Temperature", "mean"),
            Fuel_Price=("Fuel_Price", "mean"),
            MarkDown1=("MarkDown1", "mean"),
            MarkDown2=("MarkDown2", "mean"),
            CPI=("CPI", "mean"),
            Unemployment=("Unemployment", "mean"),
        )
        .sort_index()
    )
    agg.index = pd.DatetimeIndex(agg.index)
    return agg


def fill_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Forward-fill then backward-fill remaining NaNs (e.g. MarkDown cols)."""
    return df.ffill().bfill()


def describe_data(df: pd.DataFrame) -> dict:
    """Return summary statistics dict for display in the UI."""
    return {
        "rows": len(df),
        "date_range": f"{df.index.min().date()} → {df.index.max().date()}",
        "total_sales": f"${df['Weekly_Sales'].sum():,.0f}",
        "avg_weekly_sales": f"${df['Weekly_Sales'].mean():,.0f}",
        "missing_pct": f"{df.isnull().mean().mean() * 100:.1f}%",
    }
