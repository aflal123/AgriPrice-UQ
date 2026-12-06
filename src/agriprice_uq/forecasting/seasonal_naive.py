"""Seasonal naive baseline forecaster for weekly agricultural series."""

from __future__ import annotations

import numpy as np

from agriprice_uq.forecasting.base import (
    BaseForecaster,
    ForecastingError,
    validate_horizon,
    validate_observed_history,
    validate_training_series,
)


class SeasonalNaiveForecaster(BaseForecaster):
    """Seasonal persistence forecaster repeating values from ``seasonal_period`` lags back."""

    model_name = "seasonal_naive"

    def __init__(self, seasonal_period: int = 52) -> None:
        if seasonal_period < 1:
            raise ForecastingError(
                f"seasonal_period must be >= 1, got {seasonal_period!r}."
            )
        super().__init__()
        self.seasonal_period = int(seasonal_period)
        self.min_train_length = self.seasonal_period

    def fit(self, y_train: np.ndarray | list[float]) -> "SeasonalNaiveForecaster":
        arr = validate_training_series(y_train, min_length=self.min_train_length)
        self._y_train = arr
        self._fitted_params = {"seasonal_period": self.seasonal_period}
        return self

    def predict(self, horizon: int) -> np.ndarray:
        h = validate_horizon(horizon)
        if self._y_train is None:
            raise ForecastingError(
                "SeasonalNaiveForecaster must be fitted before predict()."
            )
        m = self.seasonal_period
        seasonal_tail = self._y_train[-m:]
        return np.array(
            [seasonal_tail[step % m] for step in range(h)], dtype=np.float64
        )

    def predict_from_history(
        self,
        y_history: np.ndarray | list[float],
        horizon: int = 1,
    ) -> np.ndarray:
        """Predict from trailing ``seasonal_period`` cycle of ``y_history`` without refitting."""
        h = validate_horizon(horizon)
        hist, _ = validate_observed_history(
            self._y_train, y_history, min_length=self.min_train_length
        )
        m = self.seasonal_period
        seasonal_tail = hist[-m:]
        return np.array(
            [seasonal_tail[step % m] for step in range(h)], dtype=np.float64
        )
