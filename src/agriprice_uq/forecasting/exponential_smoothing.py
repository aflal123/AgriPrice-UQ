"""Exponential smoothing baseline forecasters (SES, Holt, Holt-Winters)."""

from __future__ import annotations

import warnings

import numpy as np
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.holtwinters import (
    ExponentialSmoothing,
    Holt,
    SimpleExpSmoothing,
)

from agriprice_uq.forecasting.base import (
    BaseForecaster,
    ForecastingError,
    validate_horizon,
    validate_training_series,
)


class SimpleExponentialSmoothingForecaster(BaseForecaster):
    """Simple Exponential Smoothing (level-only state) baseline forecaster."""

    model_name = "simple_exponential_smoothing"
    min_train_length = 2

    def __init__(self) -> None:
        super().__init__()
        self._fit_result = None

    def fit(
        self, y_train: np.ndarray | list[float]
    ) -> "SimpleExponentialSmoothingForecaster":
        arr = validate_training_series(y_train, min_length=self.min_train_length)
        self._y_train = arr
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            warnings.simplefilter("ignore", RuntimeWarning)
            model = SimpleExpSmoothing(arr, initialization_method="estimated")
            res = model.fit(optimized=True)
        self._fit_result = res
        alpha = res.params.get("smoothing_level")
        self._fitted_params = {
            "smoothing_level": None if alpha is None else round(float(alpha), 6),
        }
        return self

    def predict(self, horizon: int) -> np.ndarray:
        h = validate_horizon(horizon)
        if self._fit_result is None:
            raise ForecastingError(
                "SimpleExponentialSmoothingForecaster must be fitted before predict()."
            )
        preds = np.asarray(self._fit_result.forecast(h), dtype=np.float64)
        if not np.all(np.isfinite(preds)):
            raise RuntimeError("SES produced non-finite forecasts.")
        return preds


class HoltExponentialSmoothingForecaster(BaseForecaster):
    """Holt's linear (or damped) trend exponential smoothing forecaster."""

    model_name = "holt_linear"
    min_train_length = 4

    def __init__(self, damped_trend: bool = False) -> None:
        super().__init__()
        self.damped_trend = bool(damped_trend)
        self._fit_result = None

    def fit(
        self, y_train: np.ndarray | list[float]
    ) -> "HoltExponentialSmoothingForecaster":
        arr = validate_training_series(y_train, min_length=self.min_train_length)
        self._y_train = arr
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            warnings.simplefilter("ignore", RuntimeWarning)
            model = Holt(
                arr,
                damped_trend=self.damped_trend,
                initialization_method="estimated",
            )
            res = model.fit(optimized=True)
        self._fit_result = res
        alpha = res.params.get("smoothing_level")
        beta = res.params.get("smoothing_trend")
        phi = res.params.get("damping_trend")
        self._fitted_params = {
            "damped_trend": self.damped_trend,
            "smoothing_level": None if alpha is None else round(float(alpha), 6),
            "smoothing_trend": None if beta is None else round(float(beta), 6),
            "damping_trend": None if phi is None else round(float(phi), 6),
        }
        return self

    def predict(self, horizon: int) -> np.ndarray:
        h = validate_horizon(horizon)
        if self._fit_result is None:
            raise ForecastingError(
                "HoltExponentialSmoothingForecaster must be fitted before predict()."
            )
        preds = np.asarray(self._fit_result.forecast(h), dtype=np.float64)
        if not np.all(np.isfinite(preds)):
            raise RuntimeError("Holt Exponential Smoothing produced non-finite forecasts.")
        return preds


class HoltWintersForecaster(BaseForecaster):
    """Holt-Winters seasonal exponential smoothing forecaster."""

    model_name = "holt_winters"

    def __init__(
        self,
        seasonal_period: int = 52,
        trend: str | None = "add",
        seasonal: str = "add",
        damped_trend: bool = False,
    ) -> None:
        if seasonal_period < 2:
            raise ForecastingError(
                f"seasonal_period must be >= 2 for Holt-Winters, got {seasonal_period!r}."
            )
        if seasonal not in ("add", "mul"):
            raise ForecastingError(
                f"seasonal must be 'add' or 'mul', got {seasonal!r}."
            )
        super().__init__()
        self.seasonal_period = int(seasonal_period)
        self.trend = trend
        self.seasonal = seasonal
        self.damped_trend = bool(damped_trend)
        self.min_train_length = 2 * self.seasonal_period
        self._fit_result = None

    def fit(self, y_train: np.ndarray | list[float]) -> "HoltWintersForecaster":
        arr = validate_training_series(y_train, min_length=self.min_train_length)
        if self.seasonal == "mul" and np.any(arr <= 0):
            raise ForecastingError(
                "Multiplicative Holt-Winters requires strictly positive training observations."
            )
        self._y_train = arr
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            warnings.simplefilter("ignore", RuntimeWarning)
            model = ExponentialSmoothing(
                arr,
                trend=self.trend,
                damped_trend=self.damped_trend if self.trend is not None else False,
                seasonal=self.seasonal,
                seasonal_periods=self.seasonal_period,
                initialization_method="estimated",
            )
            res = model.fit(optimized=True)
        self._fit_result = res
        self._fitted_params = {
            "seasonal_period": self.seasonal_period,
            "trend": self.trend,
            "seasonal": self.seasonal,
            "damped_trend": self.damped_trend,
            "smoothing_level": _safe_param(res.params.get("smoothing_level")),
            "smoothing_trend": _safe_param(res.params.get("smoothing_trend")),
            "smoothing_seasonal": _safe_param(res.params.get("smoothing_seasonal")),
        }
        return self

    def predict(self, horizon: int) -> np.ndarray:
        h = validate_horizon(horizon)
        if self._fit_result is None:
            raise ForecastingError(
                "HoltWintersForecaster must be fitted before predict()."
            )
        preds = np.asarray(self._fit_result.forecast(h), dtype=np.float64)
        if not np.all(np.isfinite(preds)):
            raise RuntimeError("Holt-Winters produced non-finite forecasts.")
        return preds


def _safe_param(value: object) -> float | None:
    if value is None:
        return None
    val = float(value)
    return round(val, 6) if np.isfinite(val) else None
