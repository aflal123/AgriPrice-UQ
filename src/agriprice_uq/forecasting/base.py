"""Base interfaces and common validation utilities for E1 baseline forecasters."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np


class ForecastingError(ValueError):
    """Raised when forecasting inputs or configuration are invalid."""


@dataclass(frozen=True)
class ForecastResult:
    """Standardized output structure returned by all E1 forecasting models."""

    model_name: str
    predictions: np.ndarray
    params: dict[str, Any] = field(default_factory=dict)
    status: str = "success"
    error_message: str | None = None


def validate_horizon(horizon: int) -> int:
    """Validate that forecast horizon is a positive integer."""
    if not isinstance(horizon, (int, np.integer)) or isinstance(horizon, bool) or horizon < 1:
        raise ForecastingError(f"Forecast horizon must be an integer >= 1, got {horizon!r}.")
    return int(horizon)


def validate_training_series(
    y_train: np.ndarray | list[float] | Any,
    min_length: int = 1,
) -> np.ndarray:
    """Convert and validate a 1D chronological numeric training series."""
    arr = np.asarray(y_train, dtype=np.float64)
    if arr.ndim != 1:
        raise ForecastingError(f"Training series must be 1D, got shape {arr.shape}.")
    if len(arr) < min_length:
        raise ForecastingError(
            f"Insufficient training observations: need at least {min_length}, got {len(arr)}."
        )
    if not np.all(np.isfinite(arr)):
        raise ForecastingError(
            "Training series contains NaN or non-finite values; silent imputation is disallowed."
        )
    return arr


def validate_observed_history(
    y_train: np.ndarray | None,
    y_history: np.ndarray | list[float] | Any,
    min_length: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate observed history ending at forecast origin and extract post-train tail."""
    if y_train is None:
        raise ForecastingError("Forecaster must be fitted before predict_from_history().")
    hist = validate_training_series(y_history, min_length=max(min_length, len(y_train)))
    if not np.allclose(hist[: len(y_train)], y_train, rtol=1e-12, atol=1e-12):
        raise ForecastingError(
            "Observed history prefix must match the fitted training series."
        )
    return hist, hist[len(y_train) :]


class BaseForecaster(ABC):
    """Abstract base class for statistical time-series baseline forecasters."""

    model_name: str = "base"
    min_train_length: int = 1

    def __init__(self) -> None:
        self._y_train: np.ndarray | None = None
        self._fitted_params: dict[str, Any] = {}

    @abstractmethod
    def fit(self, y_train: np.ndarray | list[float]) -> "BaseForecaster":
        """Fit the forecaster on strictly chronological training observations."""

    @abstractmethod
    def predict(self, horizon: int) -> np.ndarray:
        """Generate ``horizon``-step-ahead point forecasts."""

    def fit_predict(
        self,
        y_train: np.ndarray | list[float],
        horizon: int,
    ) -> ForecastResult:
        """Fit on ``y_train`` and predict ``horizon`` steps, capturing model metadata."""
        h = validate_horizon(horizon)
        try:
            self.fit(y_train)
            preds = self.predict(h)
        except ForecastingError:
            raise
        except Exception as exc:  # pragma: no cover - defensive runtime capture
            return ForecastResult(
                model_name=self.model_name,
                predictions=np.full(h, np.nan, dtype=np.float64),
                params=dict(self._fitted_params),
                status="failed",
                error_message=str(exc),
            )

        return ForecastResult(
            model_name=self.model_name,
            predictions=np.asarray(preds, dtype=np.float64),
            params=dict(self._fitted_params),
            status="success",
            error_message=None,
        )

    def predict_from_history(
        self,
        y_history: np.ndarray | list[float],
        horizon: int = 1,
    ) -> np.ndarray:
        """Forecast ``horizon`` steps ahead from ``y_history`` using training-fitted params."""
        validate_observed_history(self._y_train, y_history, min_length=self.min_train_length)
        return self.predict(horizon)
