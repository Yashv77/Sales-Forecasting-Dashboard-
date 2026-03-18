"""
model.py
────────
Train a Linear Regression pipeline with polynomial feature expansion.

Pipeline
--------
  StandardScaler → PolynomialFeatures → LinearRegression

The module also provides:
  • train_test_split_by_date  – time-aware split (no data leakage)
  • evaluate                  – MAE, RMSE, MAPE, R²
  • forecast                  – recursive multi-step future predictions
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ── Data structures ──────────────────────────────────────────────────────────

@dataclass
class TrainResult:
    pipeline:     Pipeline
    feature_cols: list[str]
    X_train:      pd.DataFrame
    X_test:       pd.DataFrame
    y_train:      pd.Series
    y_test:       pd.Series
    y_pred_train: np.ndarray
    y_pred_test:  np.ndarray
    metrics:      dict = field(default_factory=dict)
    coef_df:      pd.DataFrame = field(default_factory=pd.DataFrame)


# ── Helpers ──────────────────────────────────────────────────────────────────

def train_test_split_by_date(
    df: pd.DataFrame,
    target: str,
    feature_cols: list[str],
    test_frac: float = 0.20,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Chronological split — test set is always the most recent `test_frac`."""
    n_test = max(1, int(len(df) * test_frac))
    train, test = df.iloc[:-n_test], df.iloc[-n_test:]
    return train[feature_cols], test[feature_cols], train[target], test[target]


def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mask = y_true != 0
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "MAE":  round(mean_absolute_error(y_true, y_pred), 2),
        "RMSE": round(np.sqrt(mean_squared_error(y_true, y_pred)), 2),
        "MAPE": round(mape(y_true, y_pred), 2),
        "R²":   round(r2_score(y_true, y_pred), 4),
    }


# ── Training ─────────────────────────────────────────────────────────────────

def build_pipeline(poly_degree: int = 2, alpha: float = 1.0) -> Pipeline:
    """
    StandardScaler → PolynomialFeatures → Ridge (regularised LR).
    Ridge avoids blow-up from high-degree polynomial terms.
    """
    return Pipeline([
        ("scaler", StandardScaler()),
        ("poly",   PolynomialFeatures(degree=poly_degree, include_bias=False)),
        ("model",  Ridge(alpha=alpha)),
    ])


def train(
    df: pd.DataFrame,
    target: str = "Weekly_Sales",
    feature_cols: list[str] | None = None,
    poly_degree: int = 2,
    alpha: float = 1.0,
    test_frac: float = 0.20,
) -> TrainResult:
    """Full training run. Returns a TrainResult with pipeline + metrics."""
    from feature_engineering import get_feature_columns

    if feature_cols is None:
        feature_cols = get_feature_columns(df, target)

    X_train, X_test, y_train, y_test = train_test_split_by_date(
        df, target, feature_cols, test_frac
    )

    pipeline = build_pipeline(poly_degree, alpha)
    pipeline.fit(X_train, y_train)

    y_pred_train = pipeline.predict(X_train)
    y_pred_test  = pipeline.predict(X_test)

    # ── Coefficient table (after poly expansion) ─────────────────────────
    poly_step  = pipeline.named_steps["poly"]
    model_step = pipeline.named_steps["model"]
    poly_names = poly_step.get_feature_names_out(feature_cols)
    coef_df = (
        pd.DataFrame({"feature": poly_names, "coefficient": model_step.coef_})
        .reindex(columns=["feature", "coefficient"])
        .sort_values("coefficient", key=abs, ascending=False)
        .reset_index(drop=True)
    )

    result = TrainResult(
        pipeline=pipeline,
        feature_cols=feature_cols,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        y_pred_train=y_pred_train,
        y_pred_test=y_pred_test,
        metrics={
            "train": evaluate(y_train.values, y_pred_train),
            "test":  evaluate(y_test.values, y_pred_test),
        },
        coef_df=coef_df,
    )
    return result


# ── Forecasting ──────────────────────────────────────────────────────────────

def make_future_dates(last_date: pd.Timestamp, n_weeks: int) -> pd.DatetimeIndex:
    return pd.date_range(last_date + pd.Timedelta(weeks=1), periods=n_weeks, freq="W-FRI")


def forecast(
    result: TrainResult,
    full_df: pd.DataFrame,
    target: str = "Weekly_Sales",
    n_weeks: int = 26,
) -> pd.DataFrame:
    """
    Recursive multi-step forecast.

    For each future week we build a feature row by:
      • appending the latest predicted value to a running history Series
      • recomputing lag & rolling features from that growing Series
      • computing calendar / trend features for the future date
    Then predict and repeat.
    """
    import feature_engineering as fe

    # Working copy of the full series (actuals + predicted as we go)
    history = full_df[target].copy().astype(float)
    exog = full_df.drop(columns=[target])          # exogenous columns
    last_exog = exog.iloc[-1]                       # carry-forward for future
    n_hist = len(history)

    future_dates = make_future_dates(history.index[-1], n_weeks)
    predictions: list[float] = []

    for i, fdate in enumerate(future_dates):
        # ── 1. Build extended df including the new date ───────────────────
        new_exog = pd.DataFrame([last_exog], index=[fdate])
        extended_exog = pd.concat([exog, new_exog])

        # Append a temporary placeholder (last known value) so dropna keeps row
        placeholder = history.iloc[-1]
        extended_target = pd.concat([history, pd.Series([placeholder], index=[fdate])])
        extended_target.index = pd.DatetimeIndex(extended_target.index)

        tmp_df = extended_exog.copy()
        tmp_df[target] = extended_target
        tmp_df = tmp_df[[target] + [c for c in tmp_df.columns if c != target]]

        # ── 2. Feature engineering (dropna won't remove fdate now) ───────
        feat_df = fe.build_features(tmp_df, target)

        if fdate not in feat_df.index:
            # Fallback: use seasonal naive (same week last year)
            pred = float(history.iloc[-52]) if len(history) >= 52 else float(history.iloc[-1])
        else:
            row = feat_df.loc[[fdate], result.feature_cols]
            pred = float(result.pipeline.predict(row)[0])

        pred = max(0, pred)

        # ── 3. Record prediction and add to history ───────────────────────
        predictions.append(pred)
        history.loc[fdate] = pred
        history.index = pd.DatetimeIndex(history.index)

    return pd.DataFrame(
        {"Date": future_dates, "Forecast": predictions}
    ).set_index("Date")
