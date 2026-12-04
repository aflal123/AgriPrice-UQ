"""Moving-average baseline forecaster."""

from __future__ import annotations

import numpy as np

from agriprice_uq.forecasting.base import (
    BaseForecaster,
    ForecastingError,
    validate_horizon,
    validate_training_series,
)


class MovingAverageForecaster(BaseForecaster):
    """Trailing simple moving-average forecaster over the last ``window`` weeks."""

    model_name = "moving_average"

    def __init__(self, window: int = 4) -> None:
        if window < 1:
            raise ForecastingError(f"window must be >= 1, got {window!r}.")
        super().__init__()
        self.window = int(window)
        self.min_train_length = self.window
        self._window_mean: float | None = None

    def fit(self, y_train: np.ndarray | list[float]) -> "MovingAverageForecaster":
        arr = validate_training_series(y_train, min_length=self.min_train_length)
        self._y_train = arr
        self._window_mean = float(np.mean(arr[-self.window :]))
        self._fitted_params = {
            "window": self.window,
            "window_mean": round(self._window_mean, 6),
        }
        return self

    def predict(self, horizon: int) -> np.ndarray:
        h = validate_horizon(horizon)
        if self._window_mean is None:
            raise ForecastingError(
                "MovingAverageForecaster must be fitted before predict()."
            )
        return np.full(h, self._window_mean, dtype=np.float64)
