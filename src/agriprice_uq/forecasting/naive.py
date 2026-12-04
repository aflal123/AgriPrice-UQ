"""Naive (random-walk persistence) baseline forecaster."""

from __future__ import annotations

import numpy as np

from agriprice_uq.forecasting.base import (
    BaseForecaster,
    ForecastingError,
    validate_horizon,
    validate_training_series,
)


class NaiveForecaster(BaseForecaster):
    """Persistence forecaster predicting the last observed training value."""

    model_name = "naive"
    min_train_length = 1

    def fit(self, y_train: np.ndarray | list[float]) -> "NaiveForecaster":
        arr = validate_training_series(y_train, min_length=self.min_train_length)
        self._y_train = arr
        self._fitted_params = {"last_value": float(arr[-1])}
        return self

    def predict(self, horizon: int) -> np.ndarray:
        h = validate_horizon(horizon)
        if self._y_train is None:
            raise ForecastingError("NaiveForecaster must be fitted before predict().")
        return np.full(h, float(self._y_train[-1]), dtype=np.float64)
