"""Chronological splitting, origin generation, eligibility, and diagnostic checks."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import warnings
from typing import Any

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller

from agriprice_uq.forecasting.base import ForecastingError


@dataclass(frozen=True)
class TemporalSplitConfig:
    """Chronological split boundaries indexed on contiguous 52-week ``sequential_index``."""

    weeks_per_year: int = 52
    seasonal_period: int = 52
    train_start_seq_idx: int = 0
    train_end_seq_idx: int = 259
    val_start_seq_idx: int = 260
    val_end_seq_idx: int = 311
    test_start_seq_idx: int = 312
    test_end_seq_idx: int = 363
    horizon: int = 4
    origin_step: int = 4
    evaluation_mode: str = "expanding_window"

    def __post_init__(self) -> None:
        if self.weeks_per_year < 1 or self.seasonal_period < 1:
            raise ForecastingError("weeks_per_year and seasonal_period must be >= 1.")
        if self.horizon < 1 or self.origin_step < 1:
            raise ForecastingError("horizon and origin_step must be >= 1.")
        if not (
            0
            <= self.train_start_seq_idx
            <= self.train_end_seq_idx
            < self.val_start_seq_idx
            <= self.val_end_seq_idx
            < self.test_start_seq_idx
            <= self.test_end_seq_idx
        ):
            raise ForecastingError(
                f"Invalid chronological split boundaries: {asdict(self)}"
            )
        if self.evaluation_mode != "expanding_window":
            raise ForecastingError(
                f"Unsupported evaluation_mode '{self.evaluation_mode}'; expected 'expanding_window'."
            )


def generate_expanding_origins(
    eval_start_seq_idx: int,
    eval_end_seq_idx: int,
    horizon: int,
    origin_step: int,
) -> list[tuple[int, list[int]]]:
    """Generate strict leak-free ``(origin_seq_idx, target_seq_indices)`` pairs.

    For each origin ``o``, training uses observations ``<= o`` and evaluation targets
    strictly cover ``[o + 1, ..., o + horizon]`` within ``[eval_start_seq_idx, eval_end_seq_idx]``.
    """
    if horizon < 1 or origin_step < 1:
        raise ForecastingError("horizon and origin_step must be >= 1.")
    if eval_start_seq_idx < 1 or eval_start_seq_idx > eval_end_seq_idx:
        raise ForecastingError(
            f"Invalid evaluation window [{eval_start_seq_idx}, {eval_end_seq_idx}]."
        )

    first_origin = eval_start_seq_idx - 1
    last_valid_origin = eval_end_seq_idx - horizon
    if first_origin > last_valid_origin:
        raise ForecastingError(
            f"Evaluation window [{eval_start_seq_idx}, {eval_end_seq_idx}] is shorter "
            f"than forecast horizon {horizon}."
        )

    origins: list[tuple[int, list[int]]] = []
    for origin in range(first_origin, last_valid_origin + 1, origin_step):
        targets = list(range(origin + 1, origin + horizon + 1))
        origins.append((origin, targets))
    return origins


def prepare_sequential_panel(
    df: pd.DataFrame,
    weeks_per_year: int = 52,
) -> pd.DataFrame:
    """Validate and sort cleaned panel data with explicit ``sequential_index``."""
    required = ("vegetable_type", "retail_market", "year", "week_number", "year_week")
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ForecastingError(f"Missing required panel columns: {missing}")

    out = df.copy()
    base_year = int(out["year"].min())
    out["sequential_index"] = (
        (out["year"].astype(int) - base_year) * weeks_per_year
        + (out["week_number"].astype(int) - 1)
    ).astype("int64")
    out = out.sort_values(
        ["vegetable_type", "retail_market", "sequential_index"], kind="mergesort"
    ).reset_index(drop=True)
    return out


def assess_series_eligibility(
    panel_df: pd.DataFrame,
    target_column: str,
    expected_start_seq_idx: int = 0,
    expected_end_seq_idx: int = 363,
) -> tuple[dict[tuple[str, str], pd.DataFrame], list[dict[str, Any]]]:
    """Identify eligible complete series and document excluded series explicitly."""
    if target_column not in panel_df.columns:
        raise ForecastingError(f"Target column '{target_column}' not found.")

    expected_count = expected_end_seq_idx - expected_start_seq_idx + 1
    expected_seq = np.arange(expected_start_seq_idx, expected_end_seq_idx + 1, dtype=np.int64)

    eligible: dict[tuple[str, str], pd.DataFrame] = {}
    excluded: list[dict[str, Any]] = []

    for (veg, mkt), grp in panel_df.groupby(
        ["vegetable_type", "retail_market"], sort=True, observed=True
    ):
        grp_sorted = grp.sort_values("sequential_index", kind="mergesort").reset_index(drop=True)
        seq_vals = grp_sorted["sequential_index"].to_numpy(dtype=np.int64)
        missing_target = int(grp_sorted[target_column].isna().sum())
        total_rows = int(len(grp_sorted))
        has_exact_grid = (
            total_rows == expected_count and np.array_equal(seq_vals, expected_seq)
        )

        if has_exact_grid and missing_target == 0:
            eligible[(str(veg), str(mkt))] = grp_sorted
            continue

        if missing_target == total_rows:
            reason = "completely_missing_target"
        elif not has_exact_grid:
            reason = "incomplete_or_duplicated_panel_sequence"
        elif (missing_target / total_rows) >= 0.5:
            reason = "highly_incomplete_target"
        else:
            reason = "partially_missing_target"

        excluded.append(
            {
                "target": target_column,
                "vegetable_type": str(veg),
                "retail_market": str(mkt),
                "total_rows": total_rows,
                "expected_rows": expected_count,
                "missing_target_count": missing_target,
                "missing_target_percentage": round((missing_target / total_rows) * 100.0, 4),
                "reason": reason,
            }
        )

    return eligible, excluded


def compute_seasonal_strength_eta2(
    y_train: np.ndarray,
    week_numbers: np.ndarray,
) -> float:
    """Compute detrended seasonal variance ratio eta^2 on training observations only."""
    if len(y_train) < 4:
        return 0.0
    t = np.arange(len(y_train), dtype=np.float64)
    slope, intercept = np.polyfit(t, y_train, 1)
    detrended = y_train - (slope * t + intercept)
    ss_total = float(np.sum((detrended - np.mean(detrended)) ** 2))
    if ss_total == 0.0:
        return 0.0
    wk_means = (
        pd.Series(detrended).groupby(np.asarray(week_numbers)).transform("mean").to_numpy()
    )
    ss_between = float(np.sum((wk_means - np.mean(detrended)) ** 2))
    return round(min(max(ss_between / ss_total, 0.0), 1.0), 6)


def run_adf_stationarity_check(y_train: np.ndarray, maxlag: int = 8) -> dict[str, Any]:
    """Run Augmented Dickey-Fuller test on training observations only."""
    if len(y_train) < 15 or float(np.std(y_train)) == 0.0:
        return {"adf_stat": None, "p_value": None, "stationary_at_5pct": None}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        stat, pval, usedlag, *_ = adfuller(y_train, maxlag=min(maxlag, len(y_train) // 3))
    return {
        "adf_stat": round(float(stat), 4),
        "p_value": round(float(pval), 6),
        "used_lag": int(usedlag),
        "stationary_at_5pct": bool(pval < 0.05),
    }
