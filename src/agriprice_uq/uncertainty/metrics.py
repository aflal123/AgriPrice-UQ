"""Proper uncertainty evaluation metrics for prediction intervals."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from agriprice_uq.uncertainty.static_conformal import UncertaintyError
from agriprice_uq.experiment_protocol_validation import parse_strict_bool_series


def validate_interval_arrays(
    actual: np.ndarray | list[float],
    lower: np.ndarray | list[float],
    upper: np.ndarray | list[float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate aligned 1D finite actual, lower, and upper bound arrays."""
    act = np.asarray(actual, dtype=np.float64)
    lo = np.asarray(lower, dtype=np.float64)
    hi = np.asarray(upper, dtype=np.float64)

    if act.ndim != 1 or lo.ndim != 1 or hi.ndim != 1:
        raise UncertaintyError("actual, lower, and upper arrays must be 1D.")
    if not (len(act) == len(lo) == len(hi)):
        raise UncertaintyError(
            f"Array lengths must match: actual={len(act)}, lower={len(lo)}, upper={len(hi)}."
        )
    if len(act) == 0:
        raise UncertaintyError("Interval evaluation arrays must not be empty.")
    if not (np.all(np.isfinite(act)) and np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))):
        raise UncertaintyError("Interval evaluation arrays contain NaN or infinite values.")
    if np.any(lo > hi):
        bad_idx = int(np.argmax(lo > hi))
        raise UncertaintyError(
            f"Invalid interval bound lower > upper at index {bad_idx}: "
            f"lower={lo[bad_idx]} > upper={hi[bad_idx]}."
        )
    return act, lo, hi


def compute_empirical_coverage(
    actual: np.ndarray | list[float],
    lower: np.ndarray | list[float],
    upper: np.ndarray | list[float],
) -> float:
    """Compute empirical prediction-interval coverage using inclusive bounds ``lower <= actual <= upper``."""
    act, lo, hi = validate_interval_arrays(actual, lower, upper)
    return float(np.mean((act >= lo) & (act <= hi)))


def compute_signed_coverage_error(
    empirical_coverage: float,
    nominal_coverage: float = 0.90,
) -> float:
    """Compute signed coverage error ``empirical_coverage - nominal_coverage``."""
    return float(empirical_coverage - nominal_coverage)


def compute_absolute_coverage_error(
    empirical_coverage: float,
    nominal_coverage: float = 0.90,
) -> float:
    """Compute absolute coverage error ``abs(empirical_coverage - nominal_coverage)``."""
    return float(abs(empirical_coverage - nominal_coverage))


def compute_mean_interval_width(
    lower: np.ndarray | list[float],
    upper: np.ndarray | list[float],
) -> float:
    """Compute mean interval width ``mean(upper - lower)``."""
    lo = np.asarray(lower, dtype=np.float64)
    hi = np.asarray(upper, dtype=np.float64)
    if lo.ndim != 1 or hi.ndim != 1 or len(lo) != len(hi) or len(lo) == 0:
        raise UncertaintyError("lower and upper must be matching non-empty 1D arrays.")
    if not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))) or np.any(lo > hi):
        raise UncertaintyError("Invalid or inverted interval bounds encountered.")
    return float(np.mean(hi - lo))


def compute_interval_scores(
    actual: np.ndarray | list[float],
    lower: np.ndarray | list[float],
    upper: np.ndarray | list[float],
    alpha: float = 0.10,
) -> np.ndarray:
    """Compute Winkler / Gneiting-Raftery interval score for each forecast."""
    if not isinstance(alpha, (int, float, np.floating)) or isinstance(alpha, bool):
        raise UncertaintyError(f"alpha must be a float in (0, 1), got {alpha!r}.")
    alpha_f = float(alpha)
    if not np.isfinite(alpha_f) or alpha_f <= 0.0 or alpha_f >= 1.0:
        raise UncertaintyError(f"alpha must lie strictly inside (0, 1), got {alpha!r}.")

    act, lo, hi = validate_interval_arrays(actual, lower, upper)
    width = hi - lo
    below_penalty = np.where(act < lo, (2.0 / alpha_f) * (lo - act), 0.0)
    above_penalty = np.where(act > hi, (2.0 / alpha_f) * (act - hi), 0.0)
    return width + below_penalty + above_penalty


def compute_mean_interval_score(
    actual: np.ndarray | list[float],
    lower: np.ndarray | list[float],
    upper: np.ndarray | list[float],
    alpha: float = 0.10,
) -> float:
    """Compute mean Winkler / Gneiting-Raftery interval score."""
    scores = compute_interval_scores(actual, lower, upper, alpha=alpha)
    return float(np.mean(scores))


def summarize_interval_slice(
    df: pd.DataFrame,
    *,
    alpha: float = 0.10,
) -> dict[str, Any]:
    """Compute standard uncertainty metrics dictionary over a slice of ``prediction_intervals``."""
    if df.empty:
        raise UncertaintyError("Cannot summarize uncertainty metrics on an empty slice.")
    act = df["actual"].to_numpy(dtype=np.float64)
    lo = df["lower"].to_numpy(dtype=np.float64)
    hi = df["upper"].to_numpy(dtype=np.float64)

    nominal = 1.0 - float(alpha)
    validate_interval_arrays(act, lo, hi)
    recomputed_cov = (act >= lo) & (act <= hi)
    if "covered" in df.columns:
        try:
            saved_cov = parse_strict_bool_series(df["covered"], "covered")
        except ValueError as exc:
            raise UncertaintyError(str(exc)) from exc
        if not np.array_equal(saved_cov, recomputed_cov):
            mismatches = int(np.sum(saved_cov != recomputed_cov))
            raise UncertaintyError(
                f"Saved 'covered' indicator disagrees with recomputed inclusive bounds (lower <= actual <= upper) on {mismatches} row(s)."
            )
    cov = float(np.mean(recomputed_cov))
    signed_err = compute_signed_coverage_error(cov, nominal)
    abs_err = compute_absolute_coverage_error(cov, nominal)
    widths = hi - lo
    scores = compute_interval_scores(act, lo, hi, alpha=alpha)
    raw_lo = (
        df["lower_raw"].to_numpy(dtype=np.float64)
        if "lower_raw" in df.columns
        else lo
    )
    neg_count = int(np.sum(raw_lo < 0.0))
    n_forecasts = int(len(df))
    n_series = int(df[["vegetable_type", "retail_market"]].drop_duplicates().shape[0])

    return {
        "nominal_coverage": round(nominal, 6),
        "empirical_coverage": round(cov, 6),
        "signed_coverage_error": round(signed_err, 6),
        "absolute_coverage_error": round(abs_err, 6),
        "mean_interval_width": round(float(np.mean(widths)), 4),
        "median_interval_width": round(float(np.median(widths)), 4),
        "mean_interval_score": round(float(np.mean(scores)), 4),
        "median_interval_score": round(float(np.median(scores)), 4),
        "negative_lower_bound_count": neg_count,
        "negative_lower_bound_rate": round(neg_count / n_forecasts, 6),
        "num_forecasts": n_forecasts,
        "num_series": n_series,
    }


def evaluate_uncertainty_intervals(
    intervals_df: pd.DataFrame,
    *,
    alpha: float = 0.10,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute overall/grouped and per-series uncertainty evaluation tables."""
    required = {
        "model",
        "vegetable_type",
        "retail_market",
        "actual",
        "lower",
        "upper",
    }
    missing = sorted(required - set(intervals_df.columns))
    if missing:
        raise UncertaintyError(f"intervals_df missing required columns: {missing}")

    overall_rows: list[dict[str, Any]] = []
    series_rows: list[dict[str, Any]] = []

    for model_name, m_grp in intervals_df.groupby("model", sort=True):
        summary = summarize_interval_slice(m_grp, alpha=alpha)
        overall_rows.append(
            {
                "model": str(model_name),
                "aggregation_level": "overall",
                "group_value": "ALL",
                **summary,
                "statistical_uncertainty_status": "OUTSTANDING_BLOCK_BOOTSTRAP_NOT_RUN",
            }
        )
        for veg, v_grp in m_grp.groupby("vegetable_type", sort=True):
            overall_rows.append(
                {
                    "model": str(model_name),
                    "aggregation_level": "vegetable",
                    "group_value": str(veg),
                    **summarize_interval_slice(v_grp, alpha=alpha),
                    "statistical_uncertainty_status": "OUTSTANDING_BLOCK_BOOTSTRAP_NOT_RUN",
                }
            )
        for mkt, k_grp in m_grp.groupby("retail_market", sort=True):
            overall_rows.append(
                {
                    "model": str(model_name),
                    "aggregation_level": "market",
                    "group_value": str(mkt),
                    **summarize_interval_slice(k_grp, alpha=alpha),
                    "statistical_uncertainty_status": "OUTSTANDING_BLOCK_BOOTSTRAP_NOT_RUN",
                }
            )

        for (veg, mkt), s_grp in m_grp.groupby(["vegetable_type", "retail_market"], sort=True):
            s_summary = summarize_interval_slice(s_grp, alpha=alpha)
            row: dict[str, Any] = {
                "model": str(model_name),
                "vegetable_type": str(veg),
                "retail_market": str(mkt),
            }
            if "conformal_quantile" in s_grp.columns:
                row["conformal_quantile"] = round(float(s_grp["conformal_quantile"].iloc[0]), 6)
            if "n_calibration" in s_grp.columns:
                row["n_calibration"] = int(s_grp["n_calibration"].iloc[0])
            row.update(s_summary)
            series_rows.append(row)

    return pd.DataFrame(overall_rows), pd.DataFrame(series_rows)
