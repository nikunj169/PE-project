"""
src/models/prophet_model.py  —  v7
────────────────────────────────────
Root cause of zero-floor forecasts
────────────────────────────────────
Every previous attempt used seasonality_mode='multiplicative'. With
multiplicative mode, yhat = trend × (1 + seasonal_effect). At 3am the
model learns seasonal_effect ≈ -0.95, so yhat = 1534 × 0.05 = 77 — near
zero. Any trend drift toward zero compounds this catastrophically.

Fix: growth='flat' + seasonality_mode='additive'
──────────────────────────────────────────────────
  yhat = flat_baseline + daily_offset + weekly_offset + regressor_effect

With additive mode there is NO multiplication, so a -1200 nightly seasonal
offset simply means yhat = 1534 - 1200 = 334 req/min at 3am. The forecast
can never go below (baseline - max_seasonal_offset) and crucially, a flat
trend CANNOT extrapolate to zero regardless of what the end of training
looks like.

Other choices
─────────────
  daily fourier_order=15  :  more Fourier terms → sharper intraday peaks
  weekly_seasonality=True :  kept; even with 3.3 days the model can learn
                             Mon-Fri pattern from partial observation
  yearly_seasonality=False:  no signal with only 30 days of data
  seasonality_prior_scale=20: slightly loose to let real patterns through
"""

from typing import Iterable, Optional
import pandas as pd
from prophet import Prophet


def _auto_regressors(df: pd.DataFrame, candidates: Iterable[str]) -> list:
    return [c for c in candidates if c in df.columns]


def train_prophet(
    df: pd.DataFrame,
    regressor_cols: Optional[Iterable[str]] = None,
) -> Prophet:
    if regressor_cols is None:
        regressor_cols = _auto_regressors(df, ["is_event"])

    pdf = df.rename(columns={"timestamp": "ds", "req_per_min": "y"}).copy()

    m = Prophet(
        growth="flat",                  # no trend extrapolation
        seasonality_mode="additive",    # yhat = baseline + offset (never ×0)
        seasonality_prior_scale=20.0,
        daily_seasonality=False,        # replaced below with higher Fourier order
        weekly_seasonality=True,
        yearly_seasonality=False,
        interval_width=0.80,
    )

    # Custom daily seasonality: fourier_order=15 captures sharper
    # morning ramp-up and evening wind-down than the default order=4.
    m.add_seasonality(
        name="daily",
        period=1,
        fourier_order=15,
        mode="additive",
    )

    for col in regressor_cols:
        if col in pdf.columns:
            m.add_regressor(col)

    m.fit(pdf)
    return m


def forecast_prophet(
    model: Prophet,
    df: pd.DataFrame,
    horizon_minutes: int = 0,
    freq: str = "min",
    future_regressors: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    regressor_cols = list(getattr(model, "extra_regressors", {}).keys())

    if horizon_minutes == 0:
        pdf = df.rename(columns={"timestamp": "ds", "req_per_min": "y"}).copy()
        for col in regressor_cols:
            if col not in pdf.columns:
                pdf[col] = 0
        return model.predict(pdf)[["ds", "yhat", "yhat_lower", "yhat_upper"]]

    future = model.make_future_dataframe(periods=horizon_minutes, freq=freq)

    if regressor_cols:
        if future_regressors is not None:
            fr = future_regressors.copy()
            if "ds" not in fr.columns and "timestamp" in fr.columns:
                fr = fr.rename(columns={"timestamp": "ds"})
            keep = ["ds"] + [c for c in regressor_cols if c in fr.columns]
            fr   = fr[keep].copy()
        else:
            fr = pd.DataFrame({"ds": future["ds"]})
            for col in regressor_cols:
                fr[col] = 0

        future = future.merge(fr, on="ds", how="left")
        for col in regressor_cols:
            if col not in future.columns:
                future[col] = 0
            future[col] = future[col].fillna(0)

    return model.predict(future)[["ds", "yhat", "yhat_lower", "yhat_upper"]]
