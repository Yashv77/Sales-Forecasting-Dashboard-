"""
Generate a synthetic Walmart-style store sales dataset.
Run once to create data/store_sales.csv
"""
import numpy as np
import pandas as pd
from pathlib import Path

np.random.seed(42)

# ── Config ──────────────────────────────────────────────────────────────────
START   = "2019-01-01"
END     = "2023-12-31"
STORES  = [1, 2, 3, 4, 5]
DEPTS   = [1, 2, 3, 7, 9, 11, 16, 28, 38, 40]

dates = pd.date_range(START, END, freq="W-FRI")   # weekly, like Walmart data

rows = []
for store in STORES:
    store_scale = np.random.uniform(0.7, 1.5)     # each store has a size factor
    for dept in DEPTS:
        dept_base = np.random.uniform(8_000, 35_000)
        for date in dates:
            # ── Trend ──────────────────────────────────────────────────────
            t = (date - dates[0]).days / 365
            trend = dept_base * store_scale * (1 + 0.03 * t)

            # ── Seasonality ─────────────────────────────────────────────
            week = date.isocalendar().week
            seasonal = (
                0.15 * np.sin(2 * np.pi * week / 52)     # annual cycle
                + 0.08 * np.cos(4 * np.pi * week / 52)   # bi-annual bump
            )

            # ── Holiday spikes ──────────────────────────────────────────
            is_holiday = int(week in (48, 49, 50, 51, 52, 1))   # Nov-Jan
            is_backschool = int(week in (31, 32, 33))            # Aug

            holiday_lift = (
                0.30 * is_holiday
                + 0.12 * is_backschool
                + np.random.choice([0, 0.20], p=[0.95, 0.05])   # random promo
            )

            # ── IsHoliday flag (Walmart dataset feature) ────────────────
            is_holiday_flag = int(week in (47, 51, 6, 36))

            # ── Promotional markdown (simulated) ────────────────────────
            markdown1 = max(0, np.random.normal(5_000, 3_000)) if np.random.rand() < 0.3 else np.nan
            markdown2 = max(0, np.random.normal(2_500, 1_500)) if np.random.rand() < 0.2 else np.nan

            # ── Temperature / Fuel price (macro features) ───────────────
            temperature = 55 + 30 * np.sin(2 * np.pi * (week - 14) / 52) + np.random.normal(0, 5)
            fuel_price  = 3.0 + 0.5 * np.sin(2 * np.pi * week / 52) + np.random.normal(0, 0.15)
            cpi         = 200 + 0.5 * t * 52 + np.random.normal(0, 1)
            unemployment = max(3.5, 9.0 - 0.8 * t + np.random.normal(0, 0.3))

            # ── Final sales ─────────────────────────────────────────────
            sales = trend * (1 + seasonal + holiday_lift) * np.random.uniform(0.92, 1.08)
            sales = max(0, sales)

            rows.append({
                "Date":         date.date(),
                "Store":        store,
                "Dept":         dept,
                "Weekly_Sales": round(sales, 2),
                "IsHoliday":    is_holiday_flag,
                "Temperature":  round(temperature, 2),
                "Fuel_Price":   round(fuel_price, 3),
                "MarkDown1":    round(markdown1, 2) if not np.isnan(markdown1) else np.nan,
                "MarkDown2":    round(markdown2, 2) if not np.isnan(markdown2) else np.nan,
                "CPI":          round(cpi, 3),
                "Unemployment": round(unemployment, 3),
            })

df = pd.DataFrame(rows)
Path("data").mkdir(exist_ok=True)
df.to_csv("data/store_sales.csv", index=False)
print(f"Dataset saved -> data/store_sales.csv  ({len(df):,} rows)")
