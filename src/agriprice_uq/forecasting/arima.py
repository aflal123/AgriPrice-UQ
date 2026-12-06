"""ARIMA and SARIMA statistical baseline forecasters."""

from __future__ import annotations

import warnings

import numpy as np
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX

from agriprice_uq.forecasting.base import (
    BaseForecaster,
    ForecastingError,
    validate_horizon,
    validate_observed_history,
    validate_training_series,
)


class ARIMAForecaster(BaseForecaster):
    """Non-seasonal ARIMA(p, d, q) baseline forecaster."""

    model_name = "arima"

    def __init__(self, order: tuple[int, int, int] = (1, 1, 1)) -> None:
        if len(order) != 3 or any(x < 0 for x in order):
            raise ForecastingError(f"Invalid ARIMA order: {order!r}.")
        super().__init__()
        self.order = tuple(int(x) for x in order)
        self.min_train_length = max(10, sum(self.order) + 2)
        self._fit_result = None

    def fit(self, y_train: np.ndarray | list[float]) -> "ARIMAForecaster":
        arr = validate_training_series(y_train, min_length=self.min_train_length)
        self._y_train = arr
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            warnings.simplefilter("ignore", UserWarning)
            warnings.simplefilter("ignore", RuntimeWarning)
            model = ARIMA(
                arr,
                order=self.order,
                enforce_stationarity=False,
                enforce_invertibility=False,
            )
            res = model.fit()
        self._fit_result = res
        mle_retvals = getattr(res, "mle_retvals", {}) or {}
        aic_val = getattr(res, "aic", np.nan)
        self._fitted_params = {
            "order": list(self.order),
            "aic": round(float(aic_val), 4) if np.isfinite(aic_val) else None,
            "converged": bool(mle_retvals.get("converged", True)),
        }
        return self

    def predict(self, horizon: int) -> np.ndarray:
        h = validate_horizon(horizon)
        if self._fit_result is None:
            raise ForecastingError("ARIMAForecaster must be fitted before predict().")
        preds = np.asarray(self._fit_result.forecast(steps=h), dtype=np.float64)
        if not np.all(np.isfinite(preds)):
            raise RuntimeError("ARIMA produced non-finite forecasts.")
        return preds

    def predict_from_history(
        self,
        y_history: np.ndarray | list[float],
        horizon: int = 1,
    ) -> np.ndarray:
        """Advance Kalman state with newly observed weeks using fixed training MLE params."""
        h = validate_horizon(horizon)
        if self._fit_result is None:
            raise ForecastingError(
                "ARIMAForecaster must be fitted before predict_from_history()."
            )
        _, new_obs = validate_observed_history(
            self._y_train, y_history, min_length=self.min_train_length
        )
        if len(new_obs) == 0:
            return self.predict(h)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            warnings.simplefilter("ignore", RuntimeWarning)
            extended_res = self._fit_result.extend(new_obs)
            preds = np.asarray(extended_res.forecast(steps=h), dtype=np.float64)
        if not np.all(np.isfinite(preds)):
            raise RuntimeError("ARIMA produced non-finite forecasts after state extension.")
        return preds


class SARIMAForecaster(BaseForecaster):
    """Seasonal ARIMA(p, d, q)(P, D, Q)[m] baseline forecaster."""

    model_name = "sarima"

    def __init__(
        self,
        order: tuple[int, int, int] = (1, 0, 0),
        seasonal_order: tuple[int, int, int, int] = (1, 1, 0, 52),
        maxiter: int = 30,
    ) -> None:
        if len(order) != 3 or any(x < 0 for x in order):
            raise ForecastingError(f"Invalid SARIMA order: {order!r}.")
        if len(seasonal_order) != 4 or any(x < 0 for x in seasonal_order[:3]) or seasonal_order[3] < 2:
            raise ForecastingError(f"Invalid SARIMA seasonal_order: {seasonal_order!r}.")
        if maxiter < 1:
            raise ForecastingError(f"maxiter must be >= 1, got {maxiter!r}.")
        super().__init__()
        self.order = tuple(int(x) for x in order)
        self.seasonal_order = tuple(int(x) for x in seasonal_order)
        self.maxiter = int(maxiter)
        self.min_train_length = max(
            2 * self.seasonal_order[3],
            self.seasonal_order[3] * (self.seasonal_order[0] + self.seasonal_order[1]) + 10,
        )
        self._fit_result = None

    def fit(self, y_train: np.ndarray | list[float]) -> "SARIMAForecaster":
        arr = validate_training_series(y_train, min_length=self.min_train_length)
        self._y_train = arr
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            warnings.simplefilter("ignore", UserWarning)
            warnings.simplefilter("ignore", RuntimeWarning)
            model = SARIMAX(
                arr,
                order=self.order,
                seasonal_order=self.seasonal_order,
                enforce_stationarity=False,
                enforce_invertibility=False,
            )
            res = model.fit(disp=False, maxiter=self.maxiter)
        self._fit_result = res
        mle_retvals = getattr(res, "mle_retvals", {}) or {}
        aic_val = getattr(res, "aic", np.nan)
        self._fitted_params = {
            "order": list(self.order),
            "seasonal_order": list(self.seasonal_order),
            "aic": round(float(aic_val), 4) if np.isfinite(aic_val) else None,
            "converged": bool(mle_retvals.get("converged", True)),
        }
        return self

    def extend_observations(self, new_observations: np.ndarray | list[float]) -> "SARIMAForecaster":
        """Causally advance the Kalman state with newly observed weeks without refitting MLE."""
        if self._fit_result is None:
            raise ForecastingError("SARIMAForecaster must be fitted before extend_observations().")
        arr = validate_training_series(new_observations, min_length=1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            warnings.simplefilter("ignore", RuntimeWarning)
            self._fit_result = self._fit_result.extend(arr)
        return self

    def predict(self, horizon: int) -> np.ndarray:
        h = validate_horizon(horizon)
        if self._fit_result is None:
            raise ForecastingError("SARIMAForecaster must be fitted before predict().")
        preds = np.asarray(self._fit_result.forecast(steps=h), dtype=np.float64)
        if not np.all(np.isfinite(preds)):
            raise RuntimeError("SARIMA produced non-finite forecasts.")
        return preds

    def predict_from_history(
        self,
        y_history: np.ndarray | list[float],
        horizon: int = 1,
    ) -> np.ndarray:
        """Advance Kalman state with newly observed weeks using fixed training MLE params."""
        h = validate_horizon(horizon)
        if self._fit_result is None:
            raise ForecastingError(
                "SARIMAForecaster must be fitted before predict_from_history()."
            )
        _, new_obs = validate_observed_history(
            self._y_train, y_history, min_length=self.min_train_length
        )
        if len(new_obs) == 0:
            return self.predict(h)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            warnings.simplefilter("ignore", RuntimeWarning)
            extended_res = self._fit_result.extend(new_obs)
            preds = np.asarray(extended_res.forecast(steps=h), dtype=np.float64)
        if not np.all(np.isfinite(preds)):
            raise RuntimeError("SARIMA produced non-finite forecasts after state extension.")
        return preds
