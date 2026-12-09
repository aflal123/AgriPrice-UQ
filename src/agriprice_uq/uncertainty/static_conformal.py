"""Series-specific static split conformal prediction for 1-week-ahead forecasts."""

from __future__ import annotations

from decimal import Decimal
import math
from typing import Any, Sequence

import numpy as np
import pandas as pd

from agriprice_uq.validation_utils import (
    parse_strict_bool_series,
    resolve_calibration_window,
)


VALID_NEGATIVE_BOUND_POLICIES: tuple[str, ...] = ("preserve_and_count", "zero_clipped")


class UncertaintyError(ValueError):
    """Raised when uncertainty calibration inputs, bounds, or parameters are invalid."""


def compute_conformal_rank(n_calibration: int, alpha: float = 0.10) -> int:
    """Compute the exact finite-sample conformal order-statistic rank ``k``.

    Uses exact decimal arithmetic for ``ceil((n + 1) * (1 - alpha))`` so boundary
    cases such as ``n=52, alpha=0.10 -> k=48`` and ``n=26, alpha=0.10 -> k=25``
    cannot suffer binary floating-point rounding drift.
    """
    if (
        isinstance(n_calibration, bool)
        or not isinstance(n_calibration, (int, np.integer))
        or int(n_calibration) < 1
    ):
        raise UncertaintyError(
            f"n_calibration must be an integer >= 1, got {n_calibration!r}."
        )
    if not isinstance(alpha, (int, float, np.floating)) or isinstance(alpha, bool):
        raise UncertaintyError(f"alpha must be a float in (0, 1), got {alpha!r}.")
    alpha_f = float(alpha)
    if not np.isfinite(alpha_f) or alpha_f <= 0.0 or alpha_f >= 1.0:
        raise UncertaintyError(f"alpha must lie strictly inside (0, 1), got {alpha!r}.")

    n_int = int(n_calibration)
    dec_alpha = Decimal(str(alpha_f))
    target_pos = (Decimal(n_int) + Decimal("1")) * (Decimal("1") - dec_alpha)
    k = int(math.ceil(target_pos))
    if k < 1 or k > n_int:
        raise UncertaintyError(
            f"Insufficient calibration samples n={n_int} for nominal coverage {1.0 - alpha_f:.2f}: "
            f"required rank k={k} exceeds n={n_int}."
        )
    return k


def compute_series_conformal_quantile(
    residuals: np.ndarray | list[float],
    *,
    alpha: float = 0.10,
    min_calibration_samples: int = 10,
) -> tuple[float, int, int, int]:
    """Select the exact ``k``-th smallest calibration residual without interpolation.

    Returns ``(quantile_q, rank_k, n_calibration, num_ties_at_q)``.
    """
    if min_calibration_samples < 1:
        raise UncertaintyError(
            f"min_calibration_samples must be >= 1, got {min_calibration_samples!r}."
        )
    arr = np.asarray(residuals, dtype=np.float64)
    if arr.ndim != 1 or len(arr) == 0:
        raise UncertaintyError("Calibration residuals must be a non-empty 1D array.")
    if not np.all(np.isfinite(arr)):
        raise UncertaintyError("Calibration residuals contain NaN or infinite values.")
    if np.any(arr < 0.0):
        raise UncertaintyError("Calibration residuals |y - yhat| must be non-negative.")

    n = int(len(arr))
    if n < min_calibration_samples:
        raise UncertaintyError(
            f"Insufficient calibration observations: need >= {min_calibration_samples}, got {n}."
        )

    k = compute_conformal_rank(n, alpha=alpha)
    sorted_scores = np.sort(arr, kind="mergesort")
    q = float(sorted_scores[k - 1])
    num_ties = int(np.sum(sorted_scores == q))
    return q, k, n, num_ties


def calibrate_static_conformal(
    predictions_df: pd.DataFrame,
    *,
    models: Sequence[str] | None = None,
    alpha: float = 0.10,
    expected_calibration_samples: int = 52,
    available_calibration_range: tuple[int, int] | None = None,
    expected_calibration_range: tuple[int, int] | None = None,
    expected_test_range: tuple[int, int] | None = None,
    calibration_selection_mode: str = "latest_chronological",
    negative_bound_policy: str = "preserve_and_count",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[dict[str, Any]]]:
    """Fit series-specific static conformal quantiles and construct test prediction intervals.

    Calibration residuals ``|actual - predicted|`` are computed strictly from the
    selected chronological ``calibration`` window per ``(model, vegetable_type, retail_market)``
    without pooling across series or using test observations. Enforces an exact requested
    calibration budget (e.g. ``52`` full or ``26`` latest chronological weeks) within the
    available source calibration range without mutating upstream files or backfilling
    missing/failed observations.
    """
    if negative_bound_policy not in VALID_NEGATIVE_BOUND_POLICIES:
        raise UncertaintyError(
            f"Unsupported negative_bound_policy={negative_bound_policy!r}; "
            f"must be one of {list(VALID_NEGATIVE_BOUND_POLICIES)}."
        )
    if (
        isinstance(expected_calibration_samples, bool)
        or not isinstance(expected_calibration_samples, (int, np.integer))
        or int(expected_calibration_samples) < 1
    ):
        raise UncertaintyError(
            f"expected_calibration_samples must be an integer >= 1, got {expected_calibration_samples!r}."
        )
    exp_cal = int(expected_calibration_samples)
    compute_conformal_rank(exp_cal, alpha=alpha)

    if available_calibration_range is not None:
        try:
            cal_win = resolve_calibration_window(
                available_calibration_range,
                calibration_budget=exp_cal,
                selection_mode=calibration_selection_mode,
            )
        except ValueError as exc:
            raise UncertaintyError(str(exc)) from exc
        effective_cal_range: tuple[int, int] | None = tuple(cal_win["selected_calibration_range"])  # type: ignore[arg-type]
    elif expected_calibration_range is not None:
        try:
            resolve_calibration_window(
                None,
                calibration_budget=exp_cal,
                selection_mode=calibration_selection_mode,
            )
        except ValueError as exc:
            raise UncertaintyError(str(exc)) from exc
        cal_start, cal_end = int(expected_calibration_range[0]), int(expected_calibration_range[1])
        cal_span = cal_end - cal_start + 1
        if cal_span != exp_cal:
            raise UncertaintyError(
                f"Calibration range [{cal_start}, {cal_end}] has length {cal_span}, "
                f"incompatible with expected_calibration_samples={exp_cal}."
            )
        effective_cal_range = (cal_start, cal_end)
    else:
        try:
            resolve_calibration_window(
                None,
                calibration_budget=exp_cal,
                selection_mode=calibration_selection_mode,
            )
        except ValueError as exc:
            raise UncertaintyError(str(exc)) from exc
        effective_cal_range = None

    if expected_test_range is not None:
        test_start, test_end = int(expected_test_range[0]), int(expected_test_range[1])
        if test_end < test_start:
            raise UncertaintyError(f"Invalid expected_test_range [{test_start}, {test_end}].")
        if effective_cal_range is not None and int(effective_cal_range[1]) >= test_start:
            raise UncertaintyError(
                f"Selected calibration range {effective_cal_range} overlaps expected test range {expected_test_range}."
            )

    required = {
        "evaluation_split",
        "model",
        "vegetable_type",
        "retail_market",
        "origin_seq_idx",
        "target_seq_idx",
        "actual",
        "predicted",
        "status",
        "included_in_common_eval",
    }
    missing_cols = sorted(required - set(predictions_df.columns))
    if missing_cols:
        raise UncertaintyError(f"Predictions DataFrame missing required columns: {missing_cols}")

    work_df = predictions_df.copy()
    if models is not None:
        requested = [str(m) for m in models]
        work_df = work_df.loc[work_df["model"].isin(requested)].copy()
        if work_df.empty:
            raise UncertaintyError(f"No prediction rows matched requested models={requested}.")

    # Strict duplicate checks across ALL rows BEFORE filtering failed rows
    target_key_cols = [
        "evaluation_split",
        "model",
        "vegetable_type",
        "retail_market",
        "target_seq_idx",
    ]
    if work_df.duplicated(subset=target_key_cols).any():
        dup_count = int(work_df.duplicated(subset=target_key_cols).sum())
        raise UncertaintyError(
            f"Duplicate model-series-target keys detected before calibration ({dup_count})."
        )
    origin_key_cols = [
        "evaluation_split",
        "model",
        "vegetable_type",
        "retail_market",
        "origin_seq_idx",
        "target_seq_idx",
    ]
    if work_df.duplicated(subset=origin_key_cols).any():
        dup_count = int(work_df.duplicated(subset=origin_key_cols).sum())
        raise UncertaintyError(
            f"Duplicate forecast origin-target keys detected before calibration ({dup_count})."
        )

    origin_arr = pd.to_numeric(work_df["origin_seq_idx"], errors="coerce")
    target_arr = pd.to_numeric(work_df["target_seq_idx"], errors="coerce")
    if origin_arr.isna().any() or target_arr.isna().any():
        raise UncertaintyError("origin_seq_idx and target_seq_idx must be valid integers.")
    if np.any((target_arr - origin_arr) != 1):
        raise UncertaintyError(
            "Calibration expects strictly 1-step-ahead forecasts (target_seq_idx - origin_seq_idx == 1)."
        )

    try:
        common_eval_bool = parse_strict_bool_series(
            work_df["included_in_common_eval"], "included_in_common_eval"
        )
    except ValueError as exc:
        raise UncertaintyError(str(exc)) from exc

    work_df["_actual_num"] = pd.to_numeric(work_df["actual"], errors="coerce")
    work_df["_pred_num"] = pd.to_numeric(work_df["predicted"], errors="coerce")
    finite_mask = (
        np.isfinite(work_df["_actual_num"].to_numpy(dtype=np.float64))
        & np.isfinite(work_df["_pred_num"].to_numpy(dtype=np.float64))
    )
    valid_mask = (work_df["status"] == "success") & common_eval_bool & finite_mask

    all_series_models = sorted(
        {
            (str(r.model), str(r.vegetable_type), str(r.retail_market))
            for r in work_df[["model", "vegetable_type", "retail_market"]]
            .drop_duplicates()
            .itertuples(index=False)
        }
    )

    work_cal = work_df.loc[work_df["evaluation_split"] == "calibration"]
    work_test = work_df.loc[work_df["evaluation_split"] == "test"]
    elig_cal = work_df.loc[(work_df["evaluation_split"] == "calibration") & valid_mask].copy()
    elig_test = work_df.loc[(work_df["evaluation_split"] == "test") & valid_mask].copy()

    if work_cal.empty:
        raise UncertaintyError("No calibration-split rows available in predictions.")
    if work_test.empty:
        raise UncertaintyError("No test-split rows available in predictions.")

    if effective_cal_range is None:
        avail_span = (
            int(work_cal["target_seq_idx"].min()),
            int(work_cal["target_seq_idx"].max()),
        )
        try:
            cal_win = resolve_calibration_window(
                avail_span,
                calibration_budget=exp_cal,
                selection_mode=calibration_selection_mode,
            )
        except ValueError as exc:
            raise UncertaintyError(str(exc)) from exc
        effective_cal_range = tuple(cal_win["selected_calibration_range"])  # type: ignore[arg-type]

    sel_cal_start, sel_cal_end = int(effective_cal_range[0]), int(effective_cal_range[1])

    if not elig_cal.empty and not elig_test.empty:
        cal_max_target = int(elig_cal["target_seq_idx"].max())
        test_min_target = int(elig_test["target_seq_idx"].min())
        if cal_max_target >= test_min_target:
            raise UncertaintyError(
                f"Calibration targets (max={cal_max_target}) overlap or follow test targets (min={test_min_target})."
            )

    if not elig_cal.empty:
        elig_cal["actual"] = elig_cal["_actual_num"].astype(np.float64)
        elig_cal["predicted"] = elig_cal["_pred_num"].astype(np.float64)
        elig_cal["residual"] = np.abs(
            elig_cal["actual"].to_numpy(dtype=np.float64)
            - elig_cal["predicted"].to_numpy(dtype=np.float64)
        )
    if not elig_test.empty:
        elig_test["actual"] = elig_test["_actual_num"].astype(np.float64)
        elig_test["predicted"] = elig_test["_pred_num"].astype(np.float64)

    work_cal_groups = {
        k: grp for k, grp in work_cal.groupby(["model", "vegetable_type", "retail_market"], sort=True)
    }
    work_test_groups = {
        k: grp for k, grp in work_test.groupby(["model", "vegetable_type", "retail_market"], sort=True)
    }
    cal_groups = {
        k: grp for k, grp in elig_cal.groupby(["model", "vegetable_type", "retail_market"], sort=True)
    }
    test_groups = {
        k: grp for k, grp in elig_test.groupby(["model", "vegetable_type", "retail_market"], sort=True)
    }

    quantile_rows: list[dict[str, Any]] = []
    interval_frames: list[pd.DataFrame] = []
    exclusions: list[dict[str, Any]] = []
    cal_keep_frames: list[pd.DataFrame] = []

    for model_name, veg, mkt in all_series_models:
        key = (model_name, veg, mkt)
        raw_c = work_cal_groups.get(key)
        raw_t = work_test_groups.get(key)
        c_grp = cal_groups.get(key)
        t_grp = test_groups.get(key)

        total_cal = 0 if raw_c is None else int(len(raw_c))
        valid_cal = 0 if c_grp is None else int(len(c_grp))
        failed_cal = total_cal - valid_cal
        total_test = 0 if raw_t is None else int(len(raw_t))
        valid_test = 0 if t_grp is None else int(len(t_grp))
        failed_test = total_test - valid_test

        def _record_exclusion(reason: str, missing_weeks: list[int] | None = None) -> None:
            exclusions.append(
                {
                    "model": model_name,
                    "vegetable_type": veg,
                    "retail_market": mkt,
                    "expected_calibration_samples": exp_cal,
                    "total_calibration_rows": total_cal,
                    "valid_calibration_rows": valid_cal,
                    "failed_or_excluded_calibration_rows": failed_cal,
                    "total_test_rows": total_test,
                    "valid_test_rows": valid_test,
                    "failed_or_excluded_test_rows": failed_test,
                    "missing_calibration_weeks": missing_weeks or [],
                    "reason": reason,
                }
            )

        if valid_cal == 0 or c_grp is None:
            _record_exclusion(
                "no_successful_calibration_forecasts"
                if total_cal > 0
                else "missing_calibration_residuals"
            )
            continue

        c_sorted = c_grp.sort_values("target_seq_idx", kind="mergesort").copy()
        if available_calibration_range is not None or effective_cal_range is not None:
            # Slice strictly to the selected chronological calibration window (no backfilling from earlier weeks)
            c_in_window = c_sorted.loc[
                (c_sorted["target_seq_idx"] >= sel_cal_start)
                & (c_sorted["target_seq_idx"] <= sel_cal_end)
            ].copy()
            if (
                available_calibration_range is None
                and expected_calibration_range is None
                and c_sorted["target_seq_idx"].max() <= sel_cal_end
            ):
                # When inferred directly from raw work_cal, enforce exact membership across [sel_cal_start..sel_cal_end]
                pass
            c_sorted = c_in_window

        valid_cal_in_window = int(len(c_sorted))
        cal_targets = c_sorted["target_seq_idx"].astype(int).tolist()
        expected_weeks = list(range(sel_cal_start, sel_cal_end + 1))
        observed_set = set(cal_targets)
        missing_weeks = [w for w in expected_weeks if w not in observed_set]
        if valid_cal_in_window == 0:
            _record_exclusion(
                f"no_valid_calibration_observations_in_selected_window [{sel_cal_start}..{sel_cal_end}]",
                missing_weeks=missing_weeks,
            )
            continue
        if missing_weeks:
            _record_exclusion(
                f"calibration_sample_count_mismatch: expected {exp_cal} contiguous weeks [{sel_cal_start}..{sel_cal_end}], got {valid_cal_in_window} (missing {len(missing_weeks)} weeks)",
                missing_weeks=missing_weeks,
            )
            continue

        if valid_cal_in_window != exp_cal:
            _record_exclusion(
                f"calibration_sample_count_mismatch: expected exact {exp_cal}, got {valid_cal_in_window}"
            )
            continue

        if valid_test == 0 or t_grp is None:
            _record_exclusion(
                "no_successful_test_forecasts"
                if total_test > 0
                else "missing_test_predictions"
            )
            continue

        t_sorted = t_grp.sort_values("target_seq_idx", kind="mergesort").copy()
        if expected_test_range is not None:
            t_start, t_end = int(expected_test_range[0]), int(expected_test_range[1])
            bad_t = t_sorted.loc[
                (t_sorted["target_seq_idx"] < t_start) | (t_sorted["target_seq_idx"] > t_end),
                "target_seq_idx",
            ].astype(int).tolist()
            if bad_t:
                _record_exclusion(
                    f"test_targets_outside_expected_range [{t_start}, {t_end}]: {bad_t[:5]}"
                )
                continue

        residuals = c_sorted["residual"].to_numpy(dtype=np.float64)
        try:
            q, rank_k, n_cal, num_ties = compute_series_conformal_quantile(
                residuals,
                alpha=alpha,
                min_calibration_samples=exp_cal,
            )
        except UncertaintyError as exc:
            _record_exclusion(str(exc))
            continue

        sorted_res = np.sort(residuals, kind="mergesort")
        c_copy = c_sorted.drop(columns=["_actual_num", "_pred_num"]).copy()
        c_copy["alpha"] = float(alpha)
        c_copy["nominal_coverage"] = 1.0 - float(alpha)
        cal_keep_frames.append(c_copy)

        quantile_rows.append(
            {
                "model": model_name,
                "vegetable_type": veg,
                "retail_market": mkt,
                "n_calibration": n_cal,
                "conformal_rank_k": rank_k,
                "alpha": float(alpha),
                "nominal_coverage": round(1.0 - float(alpha), 6),
                "quantile_q": q,
                "min_residual": float(sorted_res[0]),
                "median_residual": float(np.median(sorted_res)),
                "max_residual": float(sorted_res[-1]),
                "num_ties_at_quantile": num_ties,
            }
        )

        t_clean = t_sorted.drop(columns=["_actual_num", "_pred_num"]).copy()
        pred_vals = t_clean["predicted"].to_numpy(dtype=np.float64)
        actual_vals = t_clean["actual"].to_numpy(dtype=np.float64)
        lower_raw = pred_vals - q
        upper_vals = pred_vals + q
        if negative_bound_policy == "zero_clipped":
            lower_vals = np.maximum(lower_raw, 0.0)
        else:
            lower_vals = lower_raw
        t_clean["alpha"] = float(alpha)
        t_clean["nominal_coverage"] = 1.0 - float(alpha)
        t_clean["n_calibration"] = n_cal
        t_clean["conformal_rank_k"] = rank_k
        t_clean["conformal_quantile"] = q
        t_clean["lower_raw"] = lower_raw
        t_clean["lower"] = lower_vals
        t_clean["upper"] = upper_vals
        t_clean["interval_width"] = upper_vals - lower_vals
        t_clean["covered"] = (lower_vals <= actual_vals) & (actual_vals <= upper_vals)
        t_clean["negative_lower_bound"] = lower_raw < 0.0
        t_clean["negative_bound_policy"] = negative_bound_policy
        interval_frames.append(t_clean)

    if not interval_frames:
        raise UncertaintyError(
            "No series produced valid static conformal prediction intervals."
        )

    calibration_residuals_df = pd.concat(cal_keep_frames, ignore_index=True)
    calibration_quantiles_df = pd.DataFrame(quantile_rows)
    prediction_intervals_df = pd.concat(interval_frames, ignore_index=True)
    return (
        calibration_residuals_df,
        calibration_quantiles_df,
        prediction_intervals_df,
        exclusions,
    )
