"""E1 baseline agricultural price forecasting modules for AgriPrice-UQ."""

from agriprice_uq.forecasting.arima import ARIMAForecaster, SARIMAForecaster
from agriprice_uq.forecasting.base import (
    BaseForecaster,
    ForecastResult,
    ForecastingError,
    validate_horizon,
    validate_training_series,
)
from agriprice_uq.forecasting.evaluation import (
    aggregate_series_metrics,
    compute_forecast_metrics,
    compute_mae,
    compute_mase,
    compute_rmse,
    compute_smape,
)
from agriprice_uq.forecasting.exponential_smoothing import (
    HoltExponentialSmoothingForecaster,
    HoltWintersForecaster,
    SimpleExponentialSmoothingForecaster,
)
from agriprice_uq.forecasting.moving_average import MovingAverageForecaster
from agriprice_uq.forecasting.naive import NaiveForecaster
from agriprice_uq.forecasting.pipeline import (
    E1_PIPELINE_VERSION,
    load_e1_config,
    run_e1_baseline_pipeline,
)
from agriprice_uq.forecasting.seasonal_naive import SeasonalNaiveForecaster
from agriprice_uq.forecasting.validation import (
    TemporalSplitConfig,
    assess_series_eligibility,
    compute_seasonal_strength_eta2,
    generate_expanding_origins,
    prepare_sequential_panel,
    run_adf_stationarity_check,
)

__all__ = [
    "ARIMAForecaster",
    "BaseForecaster",
    "E1_PIPELINE_VERSION",
    "ForecastResult",
    "ForecastingError",
    "HoltExponentialSmoothingForecaster",
    "HoltWintersForecaster",
    "MovingAverageForecaster",
    "NaiveForecaster",
    "SARIMAForecaster",
    "SeasonalNaiveForecaster",
    "SimpleExponentialSmoothingForecaster",
    "TemporalSplitConfig",
    "aggregate_series_metrics",
    "assess_series_eligibility",
    "compute_forecast_metrics",
    "compute_mae",
    "compute_mase",
    "compute_rmse",
    "compute_seasonal_strength_eta2",
    "compute_smape",
    "generate_expanding_origins",
    "load_e1_config",
    "prepare_sequential_panel",
    "run_adf_stationarity_check",
    "run_e1_baseline_pipeline",
    "validate_horizon",
    "validate_training_series",
]
