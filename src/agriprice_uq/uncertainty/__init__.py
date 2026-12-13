"""Uncertainty quantification and conformal prediction modules for AgriPrice-UQ."""

from agriprice_uq.uncertainty.aci import (
    CANDIDATE_GAMMAS,
    compute_clipped_conformal_rank,
    compute_unclipped_conformal_rank,
    run_series_aci,
    select_aci_gamma_dev,
    summarize_aci_diagnostics,
)
from agriprice_uq.uncertainty.adaptive_conformal_evaluation import (
    ADAPTIVE_CONFORMAL_EVAL_VERSION,
    load_adaptive_conformal_config,
    run_adaptive_conformal_evaluation,
)
from agriprice_uq.uncertainty.calibration_history_comparison import (
    CALIBRATION_HISTORY_VERSION,
    load_calibration_history_config,
    run_calibration_history_comparison,
)
from agriprice_uq.uncertainty.conformal_lower_bound_sensitivity import (
    LOWER_BOUND_SENSITIVITY_VERSION,
    load_lower_bound_sensitivity_config,
    run_lower_bound_sensitivity,
)
from agriprice_uq.uncertainty.metrics import (
    compute_absolute_coverage_error,
    compute_empirical_coverage,
    compute_interval_scores,
    compute_mean_interval_score,
    compute_mean_interval_width,
    compute_signed_coverage_error,
    evaluate_uncertainty_intervals,
    summarize_interval_slice,
    validate_interval_arrays,
)
from agriprice_uq.uncertainty.pipeline import (
    STATIC_CONFORMAL_VERSION,
    load_static_conformal_config,
    run_static_conformal_pipeline,
)
from agriprice_uq.uncertainty.static_conformal import (
    UncertaintyError,
    calibrate_static_conformal,
    compute_conformal_rank,
    compute_series_conformal_quantile,
)

__all__ = [
    "ADAPTIVE_CONFORMAL_EVAL_VERSION",
    "CALIBRATION_HISTORY_VERSION",
    "CANDIDATE_GAMMAS",
    "LOWER_BOUND_SENSITIVITY_VERSION",
    "STATIC_CONFORMAL_VERSION",
    "UncertaintyError",
    "calibrate_static_conformal",
    "compute_absolute_coverage_error",
    "compute_clipped_conformal_rank",
    "compute_conformal_rank",
    "compute_empirical_coverage",
    "compute_interval_scores",
    "compute_unclipped_conformal_rank",
    "compute_mean_interval_score",
    "compute_mean_interval_width",
    "compute_series_conformal_quantile",
    "compute_signed_coverage_error",
    "evaluate_uncertainty_intervals",
    "load_adaptive_conformal_config",
    "load_calibration_history_config",
    "load_lower_bound_sensitivity_config",
    "load_static_conformal_config",
    "run_adaptive_conformal_evaluation",
    "run_calibration_history_comparison",
    "run_lower_bound_sensitivity",
    "run_series_aci",
    "run_static_conformal_pipeline",
    "select_aci_gamma_dev",
    "summarize_aci_diagnostics",
    "summarize_interval_slice",
    "validate_interval_arrays",
]
