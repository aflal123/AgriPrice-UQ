"""Forecasting evaluation metrics and multi-series aggregation utilities."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from agriprice_uq.forecasting.base import ForecastingError


def _validate_pair(
    y_true: np.ndarray | list[float],
    y_pred: np.ndarray | list[float],
) -> tuple[np.ndarray, np.ndarray]:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.ndim != 1 or yp.ndim != 1 or len(yt) != len(yp):
        raise ForecastingError(
            f"y_true and y_pred must be 1D arrays of equal length, got {yt.shape} and {yp.shape}."
        )
    if len(yt) == 0:
        raise ForecastingError("Evaluation arrays cannot be empty.")
    if not (np.all(np.isfinite(yt)) and np.all(np.isfinite(yp))):
        raise ForecastingError("Evaluation arrays contain NaN or non-finite values.")
    return yt, yp


def compute_mae(
    y_true: np.ndarray | list[float],
    y_pred: np.ndarray | list[float],
) -> float:
    """Compute Mean Absolute Error (MAE)."""
    yt, yp = _validate_pair(y_true, y_pred)
    return float(np.mean(np.abs(yt - yp)))


def compute_rmse(
    y_true: np.ndarray | list[float],
    y_pred: np.ndarray | list[float],
) -> float:
    """Compute Root Mean Squared Error (RMSE)."""
    yt, yp = _validate_pair(y_true, y_pred)
    return float(np.sqrt(np.mean((yt - yp) ** 2)))


def compute_smape(
    y_true: np.ndarray | list[float],
    y_pred: np.ndarray | list[float],
) -> float:
    """Compute Symmetric Mean Absolute Percentage Error (sMAPE in %, range [0, 200])."""
    yt, yp = _validate_pair(y_true, y_pred)
    denom = np.abs(yt) + np.abs(yp)
    num = 200.0 * np.abs(yt - yp)
    ratios = np.divide(num, denom, out=np.zeros_like(num, dtype=np.float64), where=denom != 0.0)
    return float(np.mean(ratios))


def _resolve_mase_lag(mase_lag: int = 1, seasonal_period: int | None = None) -> int:
    effective_lag = int(seasonal_period) if seasonal_period is not None else int(mase_lag)
    if effective_lag < 1:
        raise ForecastingError(f"mase_lag must be >= 1, got {effective_lag!r}.")
    return effective_lag


def compute_mase(
    y_true: np.ndarray | list[float],
    y_pred: np.ndarray | list[float],
    y_train: np.ndarray | list[float],
    mase_lag: int = 1,
    seasonal_period: int | None = None,
) -> float | None:
    """Compute Mean Absolute Scaled Error (MASE) using strictly in-sample training scale.

    Uses ``mean(|y_train[lag:] - y_train[:-lag]|)`` where ``lag = mase_lag`` (default ``1``
    for 1-step in-sample naive scaling per the Project Bible, or configurable via
    ``seasonal_period``/``mase_lag``). Returns ``None`` when ``len(y_train) <= lag`` or
    the in-sample scale equals zero.
    """
    effective_lag = _resolve_mase_lag(mase_lag=mase_lag, seasonal_period=seasonal_period)
    yt, yp = _validate_pair(y_true, y_pred)
    train_arr = np.asarray(y_train, dtype=np.float64)
    if train_arr.ndim != 1 or not np.all(np.isfinite(train_arr)):
        raise ForecastingError("y_train must be a finite 1D array for MASE scaling.")
    if len(train_arr) <= effective_lag:
        return None
    naive_diffs = np.abs(train_arr[effective_lag:] - train_arr[:-effective_lag])
    scale = float(np.mean(naive_diffs))
    if scale == 0.0 or not np.isfinite(scale):
        return None
    return float(np.mean(np.abs(yt - yp)) / scale)


def compute_forecast_metrics(
    y_true: np.ndarray | list[float],
    y_pred: np.ndarray | list[float],
    y_train: np.ndarray | list[float],
    mase_lag: int = 1,
    seasonal_period: int | None = None,
) -> dict[str, float | int | None]:
    """Compute primary (MAE, MASE) and auxiliary (RMSE, sMAPE) metrics."""
    effective_lag = _resolve_mase_lag(mase_lag=mase_lag, seasonal_period=seasonal_period)
    mae = compute_mae(y_true, y_pred)
    rmse = compute_rmse(y_true, y_pred)
    smape = compute_smape(y_true, y_pred)
    mase = compute_mase(y_true, y_pred, y_train=y_train, mase_lag=effective_lag)
    return {
        "mae": round(mae, 6),
        "mase": None if mase is None else round(mase, 6),
        "rmse": round(rmse, 6),
        "smape": round(smape, 6),
        "mase_scaling_lag": effective_lag,
    }


def aggregate_series_metrics(series_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-series evaluation metrics overall, by vegetable, and by market."""
    if series_df.empty:
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []

    def _summarize(group_df: pd.DataFrame, level: str, group_value: str) -> dict[str, Any]:
        ok = group_df.loc[group_df["status"] == "success"]
        failed_count = int((group_df["status"] != "success").sum())
        mase_vals = pd.to_numeric(ok["mase"], errors="coerce").dropna()
        return {
            "target": str(group_df["target"].iloc[0]),
            "aggregation_level": level,
            "group_value": group_value,
            "model": str(group_df["model"].iloc[0]),
            "num_series_evaluated": int(len(ok)),
            "num_series_failed": failed_count,
            "num_mase_undefined": int(len(ok) - len(mase_vals)),
            "num_predictions": int(ok["num_predictions"].sum()) if len(ok) else 0,
            "mean_mae": round(float(ok["mae"].mean()), 4) if len(ok) else None,
            "median_mae": round(float(ok["mae"].median()), 4) if len(ok) else None,
            "mean_mase": round(float(mase_vals.mean()), 4) if len(mase_vals) else None,
            "median_mase": round(float(mase_vals.median()), 4) if len(mase_vals) else None,
            "mean_rmse": round(float(ok["rmse"].mean()), 4) if len(ok) else None,
            "median_rmse": round(float(ok["rmse"].median()), 4) if len(ok) else None,
            "mean_smape": round(float(ok["smape"].mean()), 4) if len(ok) else None,
            "median_smape": round(float(ok["smape"].median()), 4) if len(ok) else None,
        }

    for (target, model), grp in series_df.groupby(["target", "model"], sort=True):
        rows.append(_summarize(grp, level="overall", group_value="ALL"))
        for veg, v_grp in grp.groupby("vegetable_type", sort=True):
            rows.append(_summarize(v_grp, level="vegetable", group_value=str(veg)))
        for mkt, m_grp in grp.groupby("retail_market", sort=True):
            rows.append(_summarize(m_grp, level="market", group_value=str(mkt)))

    return pd.DataFrame(rows)
