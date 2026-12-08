"""Series-specific static split conformal prediction for 1-week-ahead forecasts."""

from __future__ import annotations

from decimal import Decimal
import math
from typing import Any, Sequence

import numpy as np
import pandas as pd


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
    min_calibration_samples: int = 10,
    negative_bound_policy: str = "preserve_and_count",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[dict[str, Any]]]:
    """Fit series-specific static conformal quantiles and construct test prediction intervals.

    Calibration residuals ``|actual - predicted|`` are computed strictly from the
    ``calibration`` split per ``(model, vegetable_type, retail_market)`` without pooling
    across series or using test observations. The frozen quantile ``q`` is then applied
    to the ``test`` split as ``[predicted - q, predicted + q]``.
    """
    if negative_bound_policy != "preserve_and_count":
        raise UncertaintyError(
            f"Unsupported negative_bound_policy={negative_bound_policy!r}; "
            "silent bound clipping is disallowed pending decision resolution."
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

    key_cols = [
        "evaluation_split",
        "model",
        "vegetable_type",
        "retail_market",
        "origin_seq_idx",
        "target_seq_idx",
    ]
    if work_df.duplicated(subset=key_cols).any():
        dup_count = int(work_df.duplicated(subset=key_cols).sum())
        raise UncertaintyError(
            f"Duplicate forecast prediction keys detected before calibration ({dup_count})."
        )

    eligible_mask = (
        (work_df["status"] == "success")
        & (work_df["included_in_common_eval"].astype(bool))
    )
    elig_df = work_df.loc[eligible_mask].copy()
    if elig_df.empty:
        raise UncertaintyError("No eligible successful common-origin forecasts available.")

    elig_df["actual"] = pd.to_numeric(elig_df["actual"], errors="coerce")
    elig_df["predicted"] = pd.to_numeric(elig_df["predicted"], errors="coerce")
    if not np.all(np.isfinite(elig_df["actual"])) or not np.all(np.isfinite(elig_df["predicted"])):
        raise UncertaintyError("Eligible forecasts contain non-finite actual or predicted values.")

    cal_df = elig_df.loc[elig_df["evaluation_split"] == "calibration"].copy()
    test_df = elig_df.loc[elig_df["evaluation_split"] == "test"].copy()
    if cal_df.empty:
        raise UncertaintyError("No calibration-split rows available for conformal calibration.")
    if test_df.empty:
        raise UncertaintyError("No test-split rows available for interval construction.")

    cal_max_target = int(cal_df["target_seq_idx"].max())
    test_min_target = int(test_df["target_seq_idx"].min())
    if cal_max_target >= test_min_target:
        raise UncertaintyError(
            f"Calibration targets (max={cal_max_target}) overlap or follow test targets (min={test_min_target})."
        )

    cal_df["residual"] = np.abs(
        cal_df["actual"].to_numpy(dtype=np.float64) - cal_df["predicted"].to_numpy(dtype=np.float64)
    )
    cal_df = cal_df.sort_values(
        ["model", "vegetable_type", "retail_market", "target_seq_idx"], kind="mergesort"
    ).reset_index(drop=True)

    cal_groups = {
        k: grp for k, grp in cal_df.groupby(["model", "vegetable_type", "retail_market"], sort=True)
    }
    test_groups = {
        k: grp for k, grp in test_df.groupby(["model", "vegetable_type", "retail_market"], sort=True)
    }
    all_keys = sorted(set(cal_groups.keys()) | set(test_groups.keys()))

    quantile_rows: list[dict[str, Any]] = []
    interval_frames: list[pd.DataFrame] = []
    exclusions: list[dict[str, Any]] = []
    cal_keep_frames: list[pd.DataFrame] = []

    for model_name, veg, mkt in all_keys:
        c_grp = cal_groups.get((model_name, veg, mkt))
        t_grp = test_groups.get((model_name, veg, mkt))

        if c_grp is None or c_grp.empty:
            exclusions.append(
                {
                    "model": model_name,
                    "vegetable_type": veg,
                    "retail_market": mkt,
                    "n_calibration": 0,
                    "n_test": 0 if t_grp is None else int(len(t_grp)),
                    "reason": "missing_calibration_residuals",
                }
            )
            continue

        if t_grp is None or t_grp.empty:
            exclusions.append(
                {
                    "model": model_name,
                    "vegetable_type": veg,
                    "retail_market": mkt,
                    "n_calibration": int(len(c_grp)),
                    "n_test": 0,
                    "reason": "missing_test_predictions",
                }
            )
            continue

        residuals = c_grp["residual"].to_numpy(dtype=np.float64)
        try:
            q, rank_k, n_cal, num_ties = compute_series_conformal_quantile(
                residuals,
                alpha=alpha,
                min_calibration_samples=min_calibration_samples,
            )
        except UncertaintyError as exc:
            exclusions.append(
                {
                    "model": model_name,
                    "vegetable_type": veg,
                    "retail_market": mkt,
                    "n_calibration": int(len(c_grp)),
                    "n_test": int(len(t_grp)),
                    "reason": str(exc),
                }
            )
            continue

        sorted_res = np.sort(residuals, kind="mergesort")
        c_copy = c_grp.copy()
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

        t_sorted = t_grp.sort_values("target_seq_idx", kind="mergesort").copy()
        pred_vals = t_sorted["predicted"].to_numpy(dtype=np.float64)
        actual_vals = t_sorted["actual"].to_numpy(dtype=np.float64)
        lower_vals = pred_vals - q
        upper_vals = pred_vals + q
        t_sorted["alpha"] = float(alpha)
        t_sorted["nominal_coverage"] = 1.0 - float(alpha)
        t_sorted["n_calibration"] = n_cal
        t_sorted["conformal_rank_k"] = rank_k
        t_sorted["conformal_quantile"] = q
        t_sorted["lower"] = lower_vals
        t_sorted["upper"] = upper_vals
        t_sorted["interval_width"] = upper_vals - lower_vals
        t_sorted["covered"] = (lower_vals <= actual_vals) & (actual_vals <= upper_vals)
        t_sorted["negative_lower_bound"] = lower_vals < 0.0
        t_sorted["negative_bound_policy"] = negative_bound_policy
        interval_frames.append(t_sorted)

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
