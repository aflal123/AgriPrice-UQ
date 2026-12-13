"""Module: test_adaptive_conformal_inference (`tests/test_adaptive_conformal_inference.py`).

Purpose:
    Deterministic unit and boundary-validation tests for Adaptive Conformal Inference
    (FR06 / E5 / D-08) over fixed calibration residual pools.

Main Responsibilities:
    - Verify hand-calculated causal update arithmetic across multiple steps and tied
      calibration residuals.
    - Verify interval-before-observation ordering and invariance to future outcomes.
    - Verify strict separation of adaptive alpha state, unclipped rank, clipped rank
      (``[1, n]``), rank saturation at fixed-pool boundaries, and alpha-state excursions
      outside ``(0, 1)``.
    - Verify independent per-series adaptive state and fixed calibration pool immutability.
    - Verify strict rejection of malformed scalars (booleans, strings, NaNs, infs, out-of-range
      probabilities/gammas) and malformed input arrays.
    - Verify deterministic pooled development-only ``gamma`` selection metadata.

Expected Inputs / Outputs:
    - Self-contained synthetic numpy arrays only (no real datasets modified or inspected).

Research Experiment & Methodological Component:
    - Software verification layer for **E5 / FR06 (Adaptive Conformal Inference)** and **D-08**.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from agriprice_uq.uncertainty import (
    CANDIDATE_GAMMAS,
    UncertaintyError,
    compute_clipped_conformal_rank,
    compute_unclipped_conformal_rank,
    run_series_aci,
    select_aci_gamma_dev,
    summarize_aci_diagnostics,
)


def test_aci_validation_rejects_booleans_nans_and_malformed_inputs() -> None:
    preds = np.array([100.0, 105.0])
    acts = np.array([101.0, 104.0])
    cal = np.array([1.0, 2.0, 3.0, 4.0])

    # Malformed scalar gamma
    for bad_gamma in (True, False, 0.0, -0.05, float("nan"), float("inf"), "0.05", None):
        with pytest.raises(UncertaintyError, match="gamma"):
            run_series_aci(preds, acts, cal, gamma=bad_gamma)  # type: ignore[arg-type]

    # Malformed alpha_target
    for bad_alpha in (True, False, 0.0, 1.0, -0.1, 1.2, float("nan"), "0.10"):
        with pytest.raises(UncertaintyError, match="alpha_target"):
            run_series_aci(preds, acts, cal, gamma=0.05, alpha_target=bad_alpha)  # type: ignore[arg-type]

    # Malformed alpha_init
    for bad_init in (True, False, 0.0, 1.0, -0.01, 1.01, float("nan"), float("inf"), "0.10"):
        with pytest.raises(UncertaintyError, match="alpha_init"):
            run_series_aci(preds, acts, cal, gamma=0.05, alpha_init=bad_init)  # type: ignore[arg-type]

    # Malformed n_calibration in rank functions
    for bad_n in (True, False, 0, -5, 52.0, 26.5, "52"):
        with pytest.raises(UncertaintyError, match="n_calibration"):
            compute_unclipped_conformal_rank(0.10, bad_n)  # type: ignore[arg-type]
        with pytest.raises(UncertaintyError, match="n_calibration"):
            compute_clipped_conformal_rank(0.10, bad_n)  # type: ignore[arg-type]

    # Malformed arrays (empty, 2D, mismatched, NaN, boolean, negative calibration residual)
    with pytest.raises(UncertaintyError):
        run_series_aci([], [], cal, gamma=0.05)
    with pytest.raises(UncertaintyError):
        run_series_aci([[100.0]], [[100.0]], cal, gamma=0.05)  # type: ignore[arg-type]
    with pytest.raises(UncertaintyError):
        run_series_aci([100.0, 101.0], [100.0], cal, gamma=0.05)
    with pytest.raises(UncertaintyError):
        run_series_aci([100.0, np.nan], [100.0, 101.0], cal, gamma=0.05)
    with pytest.raises(UncertaintyError):
        run_series_aci(preds, [True, False], cal, gamma=0.05)  # type: ignore[arg-type]
    with pytest.raises(UncertaintyError, match="non-negative"):
        run_series_aci(preds, acts, [-1.0, 2.0, 3.0], gamma=0.05)
    with pytest.raises(UncertaintyError, match="negative_bound_policy"):
        run_series_aci(preds, acts, cal, gamma=0.05, negative_bound_policy="invalid")


def test_aci_exact_causal_update_future_invariance_and_tied_residuals() -> None:
    # Calibration residuals contain ties and are unsorted to verify deterministic mergesort + pool immutability
    cal_orig = np.array([15.0, 5.0, 10.0, 10.0, 20.0, 25.0, 30.0, 35.0, 40.0])  # n = 9
    cal_snapshot = cal_orig.copy()
    # n = 9, alpha = 0.10 -> ceil(10 * 0.90) = 9 -> q = 40.0
    assert compute_unclipped_conformal_rank(0.10, 9) == 9
    assert compute_clipped_conformal_rank(0.10, 9) == 9

    # Step 0: alpha=0.10, rank=9, q=40.0, pred=100 -> [60, 140], actual=150 (miss -> err=1)
    #   alpha_1 = 0.10 + 0.25 * (0.10 - 1) = -0.125 (MUST NOT clip alpha state!)
    # Step 1: alpha=-0.125 -> unclipped_rank = ceil(10 * 1.125) = 12, clipped_rank = 9, q=40.0
    #   actual=100 (covered -> err=0) -> alpha_2 = -0.125 + 0.25 * 0.10 = -0.100
    preds = np.array([100.0, 100.0, 100.0])
    acts = np.array([150.0, 100.0, 105.0])
    df = run_series_aci(preds, acts, cal_orig, gamma=0.25, alpha_target=0.10)

    # Caller residual pool untouched
    np.testing.assert_array_equal(cal_orig, cal_snapshot)

    assert df.loc[0, "alpha_before_update"] == pytest.approx(0.10)
    assert int(df.loc[0, "unclipped_rank_k"]) == 9
    assert int(df.loc[0, "conformal_rank_k"]) == 9
    assert df.loc[0, "quantile_q"] == pytest.approx(40.0)
    assert int(df.loc[0, "miscoverage_error"]) == 1
    assert df.loc[0, "alpha_after_update"] == pytest.approx(-0.125)

    # Step 1 shows unclipped alpha < 0 while clipped rank saturates at n=9
    assert df.loc[1, "alpha_before_update"] == pytest.approx(-0.125)
    assert int(df.loc[1, "unclipped_rank_k"]) == 12
    assert int(df.loc[1, "conformal_rank_k"]) == 9
    assert bool(df.loc[1, "rank_clipped_high"]) is True
    assert bool(df.loc[1, "rank_at_upper_boundary"]) is True
    assert bool(df.loc[1, "alpha_below_zero"]) is True
    assert bool(df.loc[1, "alpha_outside_unit_interval"]) is True
    assert df.loc[1, "alpha_after_update"] == pytest.approx(-0.10)

    # Future observation perturbation invariant: changing actual[2] cannot change steps 0..1 OR step 2's interval
    df_pert = run_series_aci(
        preds, np.array([150.0, 100.0, 99999.0]), cal_orig, gamma=0.25, alpha_target=0.10
    )
    pd.testing.assert_frame_equal(df.iloc[:2], df_pert.iloc[:2])
    assert df.loc[2, "lower"] == pytest.approx(df_pert.loc[2, "lower"])
    assert df.loc[2, "upper"] == pytest.approx(df_pert.loc[2, "upper"])
    assert df.loc[2, "alpha_before_update"] == pytest.approx(df_pert.loc[2, "alpha_before_update"])


def test_aci_rank_saturation_alpha_excursions_and_independent_series_state() -> None:
    cal = np.linspace(1.0, 10.0, 10)  # n = 10

    # Force repeated miscoverages (gamma=0.20 -> step 0: 0.10 -> -0.08 -> -0.26 -> -0.44 -> -0.62)
    df_under = run_series_aci(
        predicted=np.zeros(5),
        actual=np.full(5, 100.0),
        calibration_residuals=cal,
        gamma=0.20,
        alpha_target=0.10,
    )
    diag_u = summarize_aci_diagnostics(df_under)
    assert diag_u["num_steps"] == 5
    assert diag_u["min_alpha_state"] == pytest.approx(-0.62)
    assert diag_u["max_alpha_state"] == pytest.approx(0.10)
    assert diag_u["alpha_below_zero_count"] == 4
    assert diag_u["alpha_above_one_count"] == 0
    assert diag_u["upper_rank_clip_count"] == 4
    assert diag_u["upper_rank_saturation_count"] == 5  # step 0 rank=10 unclipped + steps 1..4 clipped to 10
    assert diag_u["max_consecutive_miscoverage_streak"] == 5
    assert diag_u["rank_distribution"] == {10: 5}

    # Force repeated overcoverage driving alpha >= 1.0 and lower rank clipping (k -> 1)
    df_over = run_series_aci(
        predicted=np.zeros(20),
        actual=np.zeros(20),
        calibration_residuals=cal,
        gamma=0.50,
        alpha_target=0.10,
        alpha_init=0.80,
    )
    diag_o = summarize_aci_diagnostics(df_over)
    assert diag_o["alpha_above_one_count"] > 0
    assert diag_o["lower_rank_clip_count"] > 0
    assert diag_o["lower_rank_saturation_count"] > 0
    assert diag_o["max_consecutive_miscoverage_streak"] == 0

    # Zero-clipped interval lower bound policy check (does not change residuals)
    df_clip = run_series_aci(
        predicted=np.array([2.0, 2.0]),
        actual=np.array([0.5, 0.5]),
        calibration_residuals=cal,
        gamma=0.05,
        negative_bound_policy="zero_clipped",
    )
    assert (df_clip["lower_raw"] < 0.0).all()
    assert np.all(df_clip["lower"].to_numpy() == 0.0)


def test_select_aci_gamma_dev_validates_grid_and_reports_scopes() -> None:
    cal = np.linspace(1.0, 20.0, 20)
    dev_records = [
        {
            "vegetable_type": "CARROT",
            "retail_market": "Colombo",
            "predicted": np.full(12, 100.0),
            "actual": np.array([100, 130, 102, 98, 140, 101, 99, 135, 104, 96, 100, 102], dtype=float),
            "calibration_residuals": cal,
        },
        {
            "vegetable_type": "TOMATOES",
            "retail_market": "Kandy",
            "predicted": np.full(12, 80.0),
            "actual": np.array([80, 81, 79, 80, 82, 78, 80, 81, 79, 80, 81, 79], dtype=float),
            "calibration_residuals": cal,
        },
    ]

    best_1, tbl_1 = select_aci_gamma_dev(
        dev_records, candidate_gammas=CANDIDATE_GAMMAS, alpha_target=0.10, scope="per_series"
    )
    best_2, tbl_2 = select_aci_gamma_dev(
        dev_records, candidate_gammas=CANDIDATE_GAMMAS, alpha_target=0.10, scope="per_series"
    )
    assert best_1 == best_2
    assert best_1 in CANDIDATE_GAMMAS
    pd.testing.assert_frame_equal(tbl_1, tbl_2)
    assert (tbl_1["gamma_selection_scope"] == "global_pooled_dev").all()
    assert (tbl_1["alpha_state_scope"] == "per_series").all()
    assert (tbl_1["scope_decision_status"] == "OPEN_PROVISIONAL_PER_SERIES").all()

    # Reject unsupported scope, duplicate/empty/invalid candidate gammas cleanly
    with pytest.raises(UncertaintyError, match="alpha_state_scope"):
        select_aci_gamma_dev(dev_records, scope="global")
    with pytest.raises(UncertaintyError, match="not be empty"):
        select_aci_gamma_dev(dev_records, candidate_gammas=[])
    with pytest.raises(UncertaintyError, match="Duplicate candidate gamma"):
        select_aci_gamma_dev(dev_records, candidate_gammas=[0.01, 0.01])
    with pytest.raises(UncertaintyError, match="candidate_gammas"):
        select_aci_gamma_dev(dev_records, candidate_gammas=[0.01, True])  # type: ignore[list-item]
