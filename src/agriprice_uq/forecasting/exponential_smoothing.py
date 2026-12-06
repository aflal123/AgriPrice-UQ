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
    validate_observed_history,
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

    def predict_from_history(
        self,
        y_history: np.ndarray | list[float],
        horizon: int = 1,
    ) -> np.ndarray:
        """Advance SES level state using fixed training-fitted alpha without refitting."""
        h = validate_horizon(horizon)
        if self._fit_result is None:
            raise ForecastingError(
                "SimpleExponentialSmoothingForecaster must be fitted before predict_from_history()."
            )
        _, new_obs = validate_observed_history(
            self._y_train, y_history, min_length=self.min_train_length
        )
        if len(new_obs) == 0:
            return self.predict(h)
        alpha = float(self._fit_result.params["smoothing_level"])
        level = float(self._fit_result.level[-1])
        for obs in new_obs:
            level = alpha * float(obs) + (1.0 - alpha) * level
        preds = np.full(h, level, dtype=np.float64)
        if not np.all(np.isfinite(preds)):
            raise RuntimeError("SES produced non-finite forecasts after state update.")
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

    def predict_from_history(
        self,
        y_history: np.ndarray | list[float],
        horizon: int = 1,
    ) -> np.ndarray:
        """Advance Holt level/trend state with fixed training-fitted parameters."""
        h = validate_horizon(horizon)
        if self._fit_result is None:
            raise ForecastingError(
                "HoltExponentialSmoothingForecaster must be fitted before predict_from_history()."
            )
        _, new_obs = validate_observed_history(
            self._y_train, y_history, min_length=self.min_train_length
        )
        if len(new_obs) == 0:
            return self.predict(h)
        alpha = float(self._fit_result.params["smoothing_level"])
        beta = float(self._fit_result.params["smoothing_trend"])
        phi = _param_or_default(self._fit_result.params.get("damping_trend"), 1.0)
        level = float(self._fit_result.level[-1])
        trend = float(self._fit_result.trend[-1])
        for obs in new_obs:
            prev_level = level
            level = alpha * float(obs) + (1.0 - alpha) * (prev_level + phi * trend)
            trend = beta * (level - prev_level) + (1.0 - beta) * phi * trend
        preds = np.empty(h, dtype=np.float64)
        phi_sum = 0.0
        for step in range(1, h + 1):
            phi_sum += phi**step
            preds[step - 1] = level + phi_sum * trend
        if not np.all(np.isfinite(preds)):
            raise RuntimeError("Holt produced non-finite forecasts after state update.")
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

    def predict_from_history(
        self,
        y_history: np.ndarray | list[float],
        horizon: int = 1,
    ) -> np.ndarray:
        """Advance Holt-Winters level/trend/seasonal state with fixed training params."""
        h = validate_horizon(horizon)
        if self._fit_result is None:
            raise ForecastingError(
                "HoltWintersForecaster must be fitted before predict_from_history()."
            )
        _, new_obs = validate_observed_history(
            self._y_train, y_history, min_length=self.min_train_length
        )
        if len(new_obs) == 0:
            return self.predict(h)
        alpha = float(self._fit_result.params["smoothing_level"])
        beta = _param_or_default(self._fit_result.params.get("smoothing_trend"), 0.0)
        gamma = float(self._fit_result.params["smoothing_seasonal"])
        phi = _param_or_default(self._fit_result.params.get("damping_trend"), 1.0)
        level = float(self._fit_result.level[-1])
        trend = float(self._fit_result.trend[-1]) if self.trend is not None else 0.0
        seasons = list(np.asarray(self._fit_result.season[-self.seasonal_period :], dtype=np.float64))

        for obs in new_obs:
            val = float(obs)
            s_m = seasons.pop(0)
            prev_level = level
            trend_term = phi * trend if self.trend is not None else 0.0
            if self.seasonal == "add":
                level = alpha * (val - s_m) + (1.0 - alpha) * (prev_level + trend_term)
                s_new = gamma * (val - prev_level - trend_term) + (1.0 - gamma) * s_m
            else:
                denom_s = s_m if abs(s_m) > 1e-12 else 1e-12
                level = alpha * (val / denom_s) + (1.0 - alpha) * (prev_level + trend_term)
                denom_lt = (prev_level + trend_term) if abs(prev_level + trend_term) > 1e-12 else 1e-12
                s_new = gamma * (val / denom_lt) + (1.0 - gamma) * s_m
            if self.trend is not None:
                trend = beta * (level - prev_level) + (1.0 - beta) * trend_term
            seasons.append(s_new)

        preds = np.empty(h, dtype=np.float64)
        phi_sum = 0.0
        for step in range(1, h + 1):
            if self.trend is not None:
                phi_sum += phi**step
                base_val = level + phi_sum * trend
            else:
                base_val = level
            s_step = seasons[(step - 1) % self.seasonal_period]
            preds[step - 1] = base_val + s_step if self.seasonal == "add" else base_val * s_step
        if not np.all(np.isfinite(preds)):
            raise RuntimeError("Holt-Winters produced non-finite forecasts after state update.")
        return preds


def _param_or_default(value: object, default: float) -> float:
    if value is None:
        return default
    val = float(value)
    return val if np.isfinite(val) else default


def _safe_param(value: object) -> float | None:
    if value is None:
        return None
    val = float(value)
    return round(val, 6) if np.isfinite(val) else None
