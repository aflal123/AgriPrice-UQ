"""E1 baseline agricultural price forecasting modules for AgriPrice-UQ."""

from agriprice_uq.forecasting.arima import ARIMAForecaster, SARIMAForecaster
from agriprice_uq.forecasting.base import (
    BaseForecaster,
    ForecastResult,
    ForecastingError,
    validate_horizon,
    validate_training_series,
)
from agriprice_uq.forecasting.entity_feature_sensitivity import (
    ENTITY_SENSITIVITY_VERSION,
    load_entity_sensitivity_config,
    run_dev_entity_feature_sensitivity,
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
from agriprice_uq.forecasting.pooled_lgbm import (
    PooledFeatureSpec,
    PooledLightGBMForecaster,
    compute_pre_origin_feature_row,
    verify_booster_predictions_match,
)
from agriprice_uq.forecasting.seasonal_naive import SeasonalNaiveForecaster
from agriprice_uq.forecasting.validation import (
    TemporalSplitConfig,
    assess_series_eligibility,
    build_split_manifest,
    compute_seasonal_strength_eta2,
    generate_dev_origins,
    generate_expanding_origins,
    prepare_sequential_panel,
    run_adf_stationarity_check,
    split_config_from_dict,
)

__all__ = [
    "ARIMAForecaster",
    "BaseForecaster",
    "E1_PIPELINE_VERSION",
    "ENTITY_SENSITIVITY_VERSION",
    "ForecastResult",
    "ForecastingError",
    "HoltExponentialSmoothingForecaster",
    "HoltWintersForecaster",
    "MovingAverageForecaster",
    "NaiveForecaster",
    "PooledFeatureSpec",
    "PooledLightGBMForecaster",
    "SARIMAForecaster",
    "SeasonalNaiveForecaster",
    "SimpleExponentialSmoothingForecaster",
    "TemporalSplitConfig",
    "aggregate_series_metrics",
    "assess_series_eligibility",
    "build_split_manifest",
    "compute_forecast_metrics",
    "compute_mae",
    "compute_mase",
    "compute_pre_origin_feature_row",
    "compute_rmse",
    "compute_seasonal_strength_eta2",
    "compute_smape",
    "generate_dev_origins",
    "generate_expanding_origins",
    "load_e1_config",
    "load_entity_sensitivity_config",
    "prepare_sequential_panel",
    "run_adf_stationarity_check",
    "run_dev_entity_feature_sensitivity",
    "run_e1_baseline_pipeline",
    "split_config_from_dict",
    "validate_horizon",
    "validate_training_series",
    "verify_booster_predictions_match",
]
