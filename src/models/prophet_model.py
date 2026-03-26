"""
src/models/prophet_model.py  —  v9
────────────────────────────────────
Stable Seasonal Forecasting
────────────────────────────────────
Previous 'v8' crashed because:
1. growth='linear' extrapolated the Friday dip into Saturday.
2. weekly_seasonality fitted a garbage cycle from only 4 days of data.
3. is_event regressor 'stole' signal from the daily seasonality.

New Strategy:
1. growth='flat' : Guarantees a stable baseline for short-horizon forecasting.
2. weekly_seasonality=False : Prevents incorrect weekend-to-weekday projections.
3. mode='multiplicative' : Allows peaks to scale correctly with baseline volume.
4. fourier_order=30 : Maximum detail for tracking intraday transitions.
5. No Regressors : Let seasonality handle all periodic patterns.
"""

from typing import Iterable, Optional
import numpy as np
import pandas as pd
from prophet import Prophet


def _auto_regressors(df: pd.DataFrame, candidates: Iterable[str]) -> list:
    # Defaulting to empty to avoid 'signal theft' from seasonality
    return []


def train_prophet(
    df: pd.DataFrame,
    regressor_cols: Optional[Iterable[str]] = None,
) -> Prophet:
    # We ignore regressor_cols by default now for stability
    if regressor_cols is None:
        regressor_cols = []

    pdf = df.rename(columns={"timestamp": "ds", "req_per_min": "y"}).copy()
    
    m = Prophet(
        growth="flat",                  # STABLE: No extrapolation risk
        seasonality_mode="multiplicative", 
        changepoint_prior_scale=0.01,    # RIGID: Force stability on short data
        daily_seasonality=False,        
        weekly_seasonality=False,       # CRITICAL: 4 days is not enough for weekly
        yearly_seasonality=False,
        interval_width=0.80,
    )

    # High-detail daily seasonality
    m.add_seasonality(
        name="daily",
        period=1,
        fourier_order=30,
        mode="multiplicative",
        prior_scale=25.0,               # FLEXIBLE: Let seasonality do the work
    )

    for col in regressor_cols:
        if col in pdf.columns:
            m.add_regressor(col)

    m.fit(pdf)
    
    # Store a robust safety floor (10% of training mean)
    m._safety_floor = max(50, pdf["y"].mean() * 0.1) 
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
        forecast = model.predict(pdf)
    else:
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
        forecast = model.predict(future)

    # Apply Safety Floor
    floor = getattr(model, "_safety_floor", 50)
    for col in ["yhat", "yhat_lower", "yhat_upper"]:
        if col in forecast.columns:
            forecast[col] = np.maximum(forecast[col], floor)

    return forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]]
