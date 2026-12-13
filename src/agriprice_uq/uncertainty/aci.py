"""Module: adaptive_conformal_inference (`src/agriprice_uq/uncertainty/aci.py`).

Purpose:
    Implements causal online Adaptive Conformal Inference (ACI) over a fixed
    calibration residual pool with explicit quantile-rank clipping and full
    boundary/saturation diagnostics.

Main Responsibilities:
    - Validate ACI parameters (``alpha_target``, ``alpha_init``, ``gamma``) and
      residual/prediction/outcome inputs strictly before interval generation.
    - Distinguish the **unclipped adaptive alpha state** (updated causally via
      ``alpha_{t+1} = alpha_t + gamma * (alpha_target - err_t)``), **unclipped
      conformal rank** (``ceil((n + 1) * (1 - alpha_t))``), **clipped quantile
      rank** (``[1, n]``), **rank saturation** at fixed-pool boundaries, and
      **alpha-state excursions** outside ``(0, 1)``.
    - Provide per-series causal rollout (`run_series_aci`), pooled development-only
      learning-rate selection (`select_aci_gamma_dev`), and boundary/saturation
      summaries (`summarize_aci_diagnostics`).

Important Functions & Constants:
    - ``CANDIDATE_GAMMAS``: Predeclared learning-rate grid ``(0.005, 0.01, 0.02, 0.05)``.
    - ``compute_unclipped_conformal_rank``
    - ``compute_clipped_conformal_rank``
    - ``run_series_aci``
    - ``summarize_aci_diagnostics``
    - ``select_aci_gamma_dev``

Expected Inputs:
    - Strictly 1D finite point-forecast and observed-price sequences ordered in time.
    - Non-empty, finite, non-negative 1D calibration residual pool from a prior
      chronological partition (never mutated or expanded using test observations).

Generated Outputs:
    - Per-step DataFrame containing causal pre-observation interval bounds,
      adaptive ``alpha`` states before and after update, unclipped/clipped ranks,
      and rank-saturation / alpha-excursion indicators.
    - Development-only candidate ``gamma`` comparison table and saturation summary.

Research Experiment & Methodological Component:
    - Supports **FR06 / E5 (Adaptive Conformal Inference)** and Decision **D-08**
      under ``PROPOSED PROTOCOL`` (`per_series` alpha state vs global state remains
      an **OPEN** methodological decision).
    - **Theoretical Saturation Caveat:** Because this implementation uses a fixed
      calibration pool of size ``n`` and clamps the order-statistic rank to ``[1, n]``
      rather than allowing infinite bounds when ``alpha_t <= 0``, it does **not**
      automatically inherit the asymptotic coverage guarantees of unclipped ACI
      (Gibbs & Candes, 2021). Repeated miscoverage can drive ``alpha_t < 0`` while
      interval half-widths remain capped at ``max(calibration_residuals)``.
"""

from __future__ import annotations

from decimal import Decimal
import math
from typing import Any, Sequence

import numpy as np
import pandas as pd

from agriprice_uq.experiment_protocol_validation import parse_strict_positive_int
from agriprice_uq.uncertainty.metrics import summarize_interval_slice
from agriprice_uq.uncertainty.static_conformal import (
    VALID_NEGATIVE_BOUND_POLICIES,
    UncertaintyError,
)


CANDIDATE_GAMMAS: tuple[float, ...] = (0.005, 0.01, 0.02, 0.05)


def _validate_strict_float(value: Any, field_name: str) -> float:
    """Validate a finite numeric scalar and reject booleans, strings, and NaNs."""
    if isinstance(value, (bool, np.bool_)) or isinstance(value, (str, bytes)):
        raise UncertaintyError(
            f"{field_name} must be a finite real number (got {value!r}, {type(value).__name__})."
        )
    if not isinstance(value, (int, float, np.integer, np.floating)):
        raise UncertaintyError(
            f"{field_name} must be a finite real number (got {value!r}, {type(value).__name__})."
        )
    val = float(value)
    if not np.isfinite(val):
        raise UncertaintyError(f"{field_name} must be finite, got {value!r}.")
    return val


def _validate_alpha_probability(value: Any, field_name: str) -> float:
    """Validate nominal or initial miscoverage probability strictly in ``(0, 1)``."""
    val = _validate_strict_float(value, field_name)
    if val <= 0.0 or val >= 1.0:
        raise UncertaintyError(f"{field_name} must lie strictly in (0, 1), got {val!r}.")
    return val


def _validate_gamma(value: Any, field_name: str = "gamma") -> float:
    """Validate ACI learning rate ``gamma > 0`` strictly without boolean coercion."""
    val = _validate_strict_float(value, field_name)
    if val <= 0.0:
        raise UncertaintyError(f"{field_name} must be strictly positive (> 0), got {val!r}.")
    return val


def _validate_1d_finite_float_array(
    values: Any,
    field_name: str,
    *,
    non_negative: bool = False,
) -> np.ndarray:
    """Validate non-empty 1D finite numeric float array rejecting booleans and strings."""
    if values is None or isinstance(values, (str, bytes)):
        raise UncertaintyError(f"{field_name} must be a non-empty 1D numeric sequence.")
    raw = np.asarray(values)
    if raw.ndim != 1 or len(raw) == 0:
        raise UncertaintyError(
            f"{field_name} must be a non-empty 1D array, got shape {raw.shape}."
        )
    if np.issubdtype(raw.dtype, np.bool_):
        raise UncertaintyError(f"{field_name} cannot contain boolean values.")
    if raw.dtype == object:
        for item in raw.tolist():
            if isinstance(item, (bool, np.bool_, str, bytes)) or item is None:
                raise UncertaintyError(
                    f"{field_name} contains invalid element {item!r} ({type(item).__name__})."
                )
    try:
        arr = raw.astype(np.float64)
    except (TypeError, ValueError) as exc:
        raise UncertaintyError(f"{field_name} must contain numeric values: {exc}") from exc

    if not np.all(np.isfinite(arr)):
        raise UncertaintyError(f"{field_name} contains NaN or infinite values.")
    if non_negative and np.any(arr < 0.0):
        raise UncertaintyError(f"{field_name} must contain only non-negative values (>= 0).")
    return arr


def compute_unclipped_conformal_rank(alpha_current: float, n_calibration: int) -> int:
    """Compute exact unclipped order-statistic rank ``ceil((n + 1) * (1 - alpha_current))``.

    Parameters:
        alpha_current: Current adaptive miscoverage state (finite real value; may lie
            outside ``(0, 1)`` after causal ACI updates, never silently clipped here).
        n_calibration: Fixed calibration pool size (strict integer ``>= 1``).

    Returns:
        Unclipped integer rank prior to fixed-pool ``[1, n_calibration]`` clamping.
    """
    try:
        n_int = parse_strict_positive_int(n_calibration, "n_calibration")
    except ValueError as exc:
        raise UncertaintyError(str(exc)) from exc
    alpha_f = _validate_strict_float(alpha_current, "alpha_current")

    target_pos = (Decimal(n_int) + Decimal("1")) * (
        Decimal("1") - Decimal(f"{alpha_f:.12g}")
    )
    return int(math.ceil(target_pos))


def compute_clipped_conformal_rank(alpha_current: float, n_calibration: int) -> int:
    """Compute quantile rank ``k`` clamped strictly inside ``[1, n_calibration]``.

    Uses exact ``Decimal`` arithmetic for ``ceil((n + 1) * (1 - alpha_current))`` and
    clamps the resulting integer rank (not ``alpha_current``) to ``[1, n_calibration]``.
    """
    try:
        n_int = parse_strict_positive_int(n_calibration, "n_calibration")
    except ValueError as exc:
        raise UncertaintyError(str(exc)) from exc
    k_raw = compute_unclipped_conformal_rank(alpha_current, n_int)
    return max(1, min(k_raw, n_int))


def run_series_aci(
    predicted: np.ndarray | list[float],
    actual: np.ndarray | list[float],
    calibration_residuals: np.ndarray | list[float],
    *,
    gamma: float,
    alpha_target: float = 0.10,
    alpha_init: float | None = None,
    negative_bound_policy: str = "preserve_and_count",
) -> pd.DataFrame:
    """Run causal online Adaptive Conformal Inference over a chronological single series.

    Parameters:
        predicted: Pre-origin point forecasts for chronological steps ``0 .. T-1``.
        actual: Observed prices for chronological steps ``0 .. T-1``.
        calibration_residuals: Non-negative fixed calibration residual pool.
        gamma: Strictly positive finite ACI step size (rejects booleans).
        alpha_target: Target miscoverage rate strictly in ``(0, 1)`` (default ``0.10``).
        alpha_init: Optional initial miscoverage rate; defaults to ``alpha_target``, and
            when supplied explicitly must lie strictly in ``(0, 1)``.
        negative_bound_policy: ``"preserve_and_count"`` (raw symmetric) or ``"zero_clipped"``.

    Returns:
        DataFrame with one row per chronological step tracing pre-update intervals,
        post-observation miscoverage errors, unclipped ``alpha`` trajectories, and
        clipped/unclipped rank saturation indicators.

    Causal Ordering Guarantee:
        At every time step ``t``:
          1. Compute rank and prediction interval from ``alpha_t`` BEFORE observing ``actual[t]``.
          2. Reveal ``actual[t]`` and record ``error_t = 1`` if outside interval else ``0``.
          3. Update ``alpha_{t+1} = alpha_t + gamma * (alpha_target - error_t)`` (unclipped).
    """
    pred_arr = _validate_1d_finite_float_array(predicted, "predicted", non_negative=False)
    act_arr = _validate_1d_finite_float_array(actual, "actual", non_negative=False)
    if len(pred_arr) != len(act_arr):
        raise UncertaintyError(
            f"predicted ({len(pred_arr)}) and actual ({len(act_arr)}) must have equal length."
        )
    cal_arr = _validate_1d_finite_float_array(
        calibration_residuals, "calibration_residuals", non_negative=True
    )
    gamma_val = _validate_gamma(gamma, "gamma")
    alpha_tgt = _validate_alpha_probability(alpha_target, "alpha_target")
    alpha_curr = (
        alpha_tgt
        if alpha_init is None
        else _validate_alpha_probability(alpha_init, "alpha_init")
    )
    if negative_bound_policy not in VALID_NEGATIVE_BOUND_POLICIES:
        raise UncertaintyError(
            f"Unsupported negative_bound_policy={negative_bound_policy!r}; "
            f"expected one of {list(VALID_NEGATIVE_BOUND_POLICIES)}."
        )

    # Sort a private copy so the caller's fixed calibration residual pool is never modified
    sorted_cal = np.sort(cal_arr.copy(), kind="mergesort")
    n_cal = len(sorted_cal)

    rows: list[dict[str, Any]] = []
    for step_idx in range(len(pred_arr)):
        # Step 1: Build prediction interval strictly BEFORE observing act_arr[step_idx]
        raw_rank_k = compute_unclipped_conformal_rank(alpha_curr, n_cal)
        rank_k = max(1, min(raw_rank_k, n_cal))
        q_t = float(sorted_cal[rank_k - 1])
        p_t = float(pred_arr[step_idx])
        lo_raw = p_t - q_t
        lo_t = max(lo_raw, 0.0) if negative_bound_policy == "zero_clipped" else lo_raw
        hi_t = p_t + q_t

        # Step 2: Reveal observed price and evaluate inclusive miscoverage error
        y_t = float(act_arr[step_idx])
        covered_t = (lo_t <= y_t) and (y_t <= hi_t)
        err_t = 0 if covered_t else 1

        # Step 3: Causal unclipped alpha update for step t + 1
        alpha_next = float(
            Decimal(f"{alpha_curr:.12g}")
            + Decimal(f"{gamma_val:.12g}") * (Decimal(f"{alpha_tgt:.12g}") - Decimal(err_t))
        )

        rows.append(
            {
                "step_index": step_idx,
                "alpha_before_update": alpha_curr,
                "alpha_after_update": alpha_next,
                "unclipped_rank_k": raw_rank_k,
                "conformal_rank_k": rank_k,
                "rank_clipped_low": raw_rank_k < 1,
                "rank_clipped_high": raw_rank_k > n_cal,
                "rank_at_lower_boundary": rank_k == 1,
                "rank_at_upper_boundary": rank_k == n_cal,
                "alpha_below_zero": alpha_curr <= 0.0,
                "alpha_above_one": alpha_curr >= 1.0,
                "alpha_outside_unit_interval": (alpha_curr <= 0.0) or (alpha_curr >= 1.0),
                "quantile_q": q_t,
                "predicted": p_t,
                "actual": y_t,
                "lower_raw": lo_raw,
                "lower": lo_t,
                "upper": hi_t,
                "interval_width": hi_t - lo_t,
                "covered": covered_t,
                "miscoverage_error": err_t,
                "negative_lower_bound": lo_raw < 0.0,
                "negative_bound_policy": negative_bound_policy,
            }
        )
        alpha_curr = alpha_next

    return pd.DataFrame(rows)


def _max_miscoverage_streak_single(errors: Sequence[int]) -> int:
    best = 0
    curr = 0
    for e in errors:
        if int(e) == 1:
            curr += 1
            if curr > best:
                best = curr
        else:
            curr = 0
    return best


def summarize_aci_diagnostics(aci_df: pd.DataFrame) -> dict[str, Any]:
    """Compute alpha-state trajectories, rank saturation, and miscoverage-streak statistics.

    Separates:
      - Unclipped ``alpha_before_update`` excursions outside ``(0, 1)``.
      - Fixed-pool clamping events (``unclipped_rank_k < 1`` or ``> n_cal``).
      - Boundary saturation (proportion of steps operating at ``rank == 1`` or ``rank == n_cal``).
      - Longest consecutive miscoverage run within individual chronological series.
    """
    if aci_df.empty:
        raise UncertaintyError("Cannot summarize ACI diagnostics on an empty DataFrame.")

    required = {
        "alpha_before_update",
        "conformal_rank_k",
        "miscoverage_error",
        "rank_at_lower_boundary",
        "rank_at_upper_boundary",
        "rank_clipped_low",
        "rank_clipped_high",
        "alpha_below_zero",
        "alpha_above_one",
        "alpha_outside_unit_interval",
    }
    missing = sorted(required - set(aci_df.columns))
    if missing:
        raise UncertaintyError(f"aci_df missing required diagnostic columns: {missing}")

    alphas = aci_df["alpha_before_update"].to_numpy(dtype=np.float64)
    ranks = aci_df["conformal_rank_k"].to_numpy(dtype=np.int64)
    n_steps = int(len(aci_df))

    if {"vegetable_type", "retail_market"}.issubset(aci_df.columns):
        order_cols = (
            ["target_seq_idx"]
            if "target_seq_idx" in aci_df.columns
            else ["step_index"]
        )
        max_streak = 0
        for _, grp in aci_df.groupby(["vegetable_type", "retail_market"], sort=True):
            gs = grp.sort_values(order_cols, kind="mergesort")
            max_streak = max(
                max_streak,
                _max_miscoverage_streak_single(gs["miscoverage_error"].astype(int).tolist()),
            )
    else:
        max_streak = _max_miscoverage_streak_single(
            aci_df["miscoverage_error"].astype(int).tolist()
        )

    unique_ranks, counts = np.unique(ranks, return_counts=True)
    rank_dist = {int(r): int(c) for r, c in zip(unique_ranks, counts)}

    low_sat = int(aci_df["rank_at_lower_boundary"].astype(bool).sum())
    high_sat = int(aci_df["rank_at_upper_boundary"].astype(bool).sum())
    return {
        "num_steps": n_steps,
        "mean_alpha_state": round(float(np.mean(alphas)), 6),
        "min_alpha_state": round(float(np.min(alphas)), 6),
        "max_alpha_state": round(float(np.max(alphas)), 6),
        "alpha_below_zero_count": int(aci_df["alpha_below_zero"].astype(bool).sum()),
        "alpha_above_one_count": int(aci_df["alpha_above_one"].astype(bool).sum()),
        "alpha_outside_unit_interval_count": int(
            aci_df["alpha_outside_unit_interval"].astype(bool).sum()
        ),
        "lower_rank_clip_count": int(aci_df["rank_clipped_low"].astype(bool).sum()),
        "upper_rank_clip_count": int(aci_df["rank_clipped_high"].astype(bool).sum()),
        "lower_rank_saturation_count": low_sat,
        "upper_rank_saturation_count": high_sat,
        "lower_rank_saturation_rate": round(low_sat / n_steps, 6),
        "upper_rank_saturation_rate": round(high_sat / n_steps, 6),
        "max_consecutive_miscoverage_streak": max_streak,
        "rank_distribution": rank_dist,
    }


def select_aci_gamma_dev(
    dev_series_records: list[dict[str, Any]],
    *,
    candidate_gammas: Sequence[float] = CANDIDATE_GAMMAS,
    alpha_target: float = 0.10,
    scope: str = "per_series",
    negative_bound_policy: str = "preserve_and_count",
) -> tuple[float, pd.DataFrame]:
    """Select one global ACI learning rate ``gamma`` strictly on pre-test development data.

    Parameters:
        dev_series_records: Sequence of series dicts, each supplying ``vegetable_type``,
            ``retail_market``, ``predicted``, ``actual``, and ``calibration_residuals``
            constructed strictly prior to calibration/test evaluation.
        candidate_gammas: Non-empty sequence of distinct positive finite candidate step sizes.
        alpha_target: Nominal miscoverage level strictly inside ``(0, 1)``.
        scope: Adaptive alpha-state scope (``"per_series"`` provisional; global state OPEN).
        negative_bound_policy: Interval lower-bound policy applied identically across candidates.

    Returns:
        Tuple ``(selected_gamma, candidate_evaluation_table)`` sorted by lowest pooled
        development mean Winkler interval score, then smallest absolute coverage error,
        then smallest ``gamma``.
    """
    if scope != "per_series":
        raise UncertaintyError(
            f"Unsupported ACI alpha_state_scope={scope!r}; per_series vs global remains OPEN."
        )
    if not dev_series_records:
        raise UncertaintyError("dev_series_records must not be empty for gamma selection.")

    alpha_tgt = _validate_alpha_probability(alpha_target, "alpha_target")
    if not isinstance(candidate_gammas, Sequence) or isinstance(candidate_gammas, (str, bytes)):
        raise UncertaintyError("candidate_gammas must be a non-empty sequence of positive floats.")
    if len(candidate_gammas) == 0:
        raise UncertaintyError("candidate_gammas must not be empty.")

    validated_gammas: list[float] = []
    seen: set[float] = set()
    for idx, g_raw in enumerate(candidate_gammas):
        g_val = _validate_gamma(g_raw, f"candidate_gammas[{idx}]")
        if g_val in seen:
            raise UncertaintyError(f"Duplicate candidate gamma value detected: {g_val!r}.")
        seen.add(g_val)
        validated_gammas.append(g_val)

    eval_rows: list[dict[str, Any]] = []
    for gamma_val in validated_gammas:
        frames: list[pd.DataFrame] = []
        for rec in dev_series_records:
            df_s = run_series_aci(
                predicted=rec["predicted"],
                actual=rec["actual"],
                calibration_residuals=rec["calibration_residuals"],
                gamma=gamma_val,
                alpha_target=alpha_tgt,
                negative_bound_policy=negative_bound_policy,
            )
            df_s["vegetable_type"] = str(rec["vegetable_type"])
            df_s["retail_market"] = str(rec["retail_market"])
            frames.append(df_s)
        pooled = pd.concat(frames, ignore_index=True)
        summary = summarize_interval_slice(pooled, alpha=alpha_tgt)
        diag = summarize_aci_diagnostics(pooled)
        eval_rows.append(
            {
                "gamma": gamma_val,
                "gamma_selection_scope": "global_pooled_dev",
                "alpha_state_scope": scope,
                "scope_decision_status": "OPEN_PROVISIONAL_PER_SERIES",
                **summary,
                "mean_alpha_state": diag["mean_alpha_state"],
                "min_alpha_state": diag["min_alpha_state"],
                "max_alpha_state": diag["max_alpha_state"],
                "lower_rank_saturation_count": diag["lower_rank_saturation_count"],
                "upper_rank_saturation_count": diag["upper_rank_saturation_count"],
                "alpha_outside_unit_interval_count": diag["alpha_outside_unit_interval_count"],
            }
        )

    table = (
        pd.DataFrame(eval_rows)
        .sort_values(
            ["mean_interval_score", "absolute_coverage_error", "gamma"],
            ascending=[True, True, True],
        )
        .reset_index(drop=True)
    )
    best_gamma = float(table.iloc[0]["gamma"])
    return best_gamma, table
