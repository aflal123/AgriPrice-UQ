"""Adaptive Conformal Inference (ACI) using fixed calibration residual pools.

Implements the provisional causal ACI update rule with explicit quantile-rank clipping:
    alpha_next = alpha_current + gamma * (alpha_target - error_t)
Note: Clipped-rank ACI does not automatically inherit original unclipped theoretical
asymptotic guarantees, and whether ``alpha`` state is maintained per series or globally
remains an OPEN methodological decision.
"""

from __future__ import annotations

from decimal import Decimal
import math
from typing import Any, Sequence

import numpy as np
import pandas as pd

from agriprice_uq.uncertainty.metrics import summarize_interval_slice
from agriprice_uq.uncertainty.static_conformal import UncertaintyError


CANDIDATE_GAMMAS: tuple[float, ...] = (0.005, 0.01, 0.02, 0.05)


def compute_clipped_conformal_rank(alpha_current: float, n_calibration: int) -> int:
    """Compute quantile rank ``k`` clipped strictly inside ``[1, n_calibration]``.

    Handles floating-point boundary precision via ``Decimal`` arithmetic before taking
    ``ceil((n + 1) * (1 - alpha_current))`` and clamping to ``[1, n_calibration]``.
    """
    if isinstance(n_calibration, bool) or not isinstance(n_calibration, (int, np.integer)) or int(n_calibration) < 1:
        raise UncertaintyError(f"n_calibration must be an integer >= 1, got {n_calibration!r}.")
    n_int = int(n_calibration)
    alpha_f = float(alpha_current)
    if not np.isfinite(alpha_f):
        raise UncertaintyError(f"alpha_current must be finite, got {alpha_current!r}.")

    target_pos = (Decimal(n_int) + Decimal("1")) * (Decimal("1") - Decimal(f"{alpha_f:.12g}"))
    k_raw = int(math.ceil(target_pos))
    return max(1, min(k_raw, n_int))


def run_series_aci(
    predicted: np.ndarray | list[float],
    actual: np.ndarray | list[float],
    calibration_residuals: np.ndarray | list[float],
    *,
    gamma: float,
    alpha_target: float = 0.10,
    alpha_init: float | None = None,
) -> pd.DataFrame:
    """Run causal online Adaptive Conformal Inference over a chronological single series.

    At each time step ``t``:
      1. Construct symmetric interval using current ``alpha_t`` BEFORE observing ``actual[t]``.
      2. Observe ``actual[t]`` and compute ``error_t = 1`` if outside interval else ``0``.
      3. Update ``alpha_{t+1} = alpha_t + gamma * (alpha_target - error_t)``.
    """
    pred_arr = np.asarray(predicted, dtype=np.float64)
    act_arr = np.asarray(actual, dtype=np.float64)
    cal_arr = np.asarray(calibration_residuals, dtype=np.float64)

    if pred_arr.ndim != 1 or act_arr.ndim != 1 or len(pred_arr) != len(act_arr) or len(pred_arr) == 0:
        raise UncertaintyError("predicted and actual must be matching non-empty 1D arrays.")
    if cal_arr.ndim != 1 or len(cal_arr) == 0:
        raise UncertaintyError("calibration_residuals must be a non-empty 1D array.")
    if not (np.all(np.isfinite(pred_arr)) and np.all(np.isfinite(act_arr)) and np.all(np.isfinite(cal_arr))):
        raise UncertaintyError("ACI inputs contain NaN or infinite values.")
    if np.any(cal_arr < 0.0):
        raise UncertaintyError("calibration_residuals must be non-negative.")
    if gamma <= 0.0 or not np.isfinite(gamma):
        raise UncertaintyError(f"gamma must be positive and finite, got {gamma!r}.")
    if alpha_target <= 0.0 or alpha_target >= 1.0:
        raise UncertaintyError(f"alpha_target must lie strictly in (0, 1), got {alpha_target!r}.")

    sorted_cal = np.sort(cal_arr, kind="mergesort")
    n_cal = len(sorted_cal)
    alpha_curr = float(alpha_target if alpha_init is None else alpha_init)

    rows: list[dict[str, Any]] = []
    for step_idx in range(len(pred_arr)):
        # Step 1: Build prediction interval strictly BEFORE observing act_arr[step_idx]
        rank_k = compute_clipped_conformal_rank(alpha_curr, n_cal)
        q_t = float(sorted_cal[rank_k - 1])
        p_t = float(pred_arr[step_idx])
        lo_t = p_t - q_t
        hi_t = p_t + q_t

        # Step 2: Reveal observed price and evaluate miscoverage error
        y_t = float(act_arr[step_idx])
        covered_t = (lo_t <= y_t) and (y_t <= hi_t)
        err_t = 0 if covered_t else 1

        # Step 3: Causal alpha update for step t + 1
        alpha_next = float(Decimal(f"{alpha_curr:.12g}") + Decimal(f"{gamma:.12g}") * (Decimal(f"{alpha_target:.12g}") - Decimal(err_t)))

        rows.append(
            {
                "step_index": step_idx,
                "alpha_before_update": alpha_curr,
                "alpha_after_update": alpha_next,
                "conformal_rank_k": rank_k,
                "quantile_q": q_t,
                "predicted": p_t,
                "actual": y_t,
                "lower": lo_t,
                "upper": hi_t,
                "interval_width": hi_t - lo_t,
                "covered": covered_t,
                "miscoverage_error": err_t,
                "negative_lower_bound": lo_t < 0.0,
            }
        )
        alpha_curr = alpha_next

    return pd.DataFrame(rows)


def select_aci_gamma_dev(
    dev_series_records: list[dict[str, Any]],
    *,
    candidate_gammas: Sequence[float] = CANDIDATE_GAMMAS,
    alpha_target: float = 0.10,
    scope: str = "per_series",
) -> tuple[float, pd.DataFrame]:
    """Select ACI learning rate ``gamma`` strictly on pre-test development calibration histories.

    Each element in ``dev_series_records`` provides ``vegetable_type``, ``retail_market``,
    ``predicted``, ``actual``, and ``calibration_residuals`` strictly preceding the test period.
    Note: ``scope='per_series'`` is explicitly provisional (decision OPEN).
    """
    if scope != "per_series":
        raise UncertaintyError(
            f"Unsupported ACI scope={scope!r}; per_series vs global remains OPEN."
        )
    if not dev_series_records:
        raise UncertaintyError("dev_series_records must not be empty for gamma selection.")

    eval_rows: list[dict[str, Any]] = []
    for gamma in candidate_gammas:
        frames: list[pd.DataFrame] = []
        for rec in dev_series_records:
            df_s = run_series_aci(
                predicted=rec["predicted"],
                actual=rec["actual"],
                calibration_residuals=rec["calibration_residuals"],
                gamma=float(gamma),
                alpha_target=alpha_target,
            )
            df_s["vegetable_type"] = str(rec["vegetable_type"])
            df_s["retail_market"] = str(rec["retail_market"])
            frames.append(df_s)
        pooled = pd.concat(frames, ignore_index=True)
        summary = summarize_interval_slice(pooled, alpha=alpha_target)
        eval_rows.append(
            {
                "gamma": float(gamma),
                "scope": scope,
                "scope_decision_status": "OPEN_PROVISIONAL_PER_SERIES",
                **summary,
            }
        )

    table = pd.DataFrame(eval_rows).sort_values(
        ["mean_interval_score", "absolute_coverage_error", "gamma"],
        ascending=[True, True, True],
    ).reset_index(drop=True)
    best_gamma = float(table.iloc[0]["gamma"])
    return best_gamma, table
