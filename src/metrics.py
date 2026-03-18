"""src/metrics.py – Forecasting error metrics."""

import numpy as np


def mae(y: np.ndarray, yhat: np.ndarray) -> float:
    """Mean Absolute Error."""
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(yhat))))


def rmse(y: np.ndarray, yhat: np.ndarray) -> float:
    """Root Mean Squared Error."""
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(yhat)) ** 2)))


def mape(y: np.ndarray, yhat: np.ndarray, eps: float = 1.0) -> float:
    """
    Mean Absolute Percentage Error.
    eps guards against division by near-zero actuals (default 1.0 req/min floor).
    """
    y = np.asarray(y, dtype=float)
    yhat = np.asarray(yhat, dtype=float)
    return float(np.mean(np.abs((y - yhat) / np.maximum(np.abs(y), eps))) * 100)


def smape(y: np.ndarray, yhat: np.ndarray, eps: float = 1e-8) -> float:
    """Symmetric Mean Absolute Percentage Error."""
    y = np.asarray(y, dtype=float)
    yhat = np.asarray(yhat, dtype=float)
    denom = (np.abs(y) + np.abs(yhat)) / 2.0 + eps
    return float(np.mean(np.abs(y - yhat) / denom) * 100)
