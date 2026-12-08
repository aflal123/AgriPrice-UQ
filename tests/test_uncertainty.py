"""Unit tests for static split conformal prediction and uncertainty evaluation metrics."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from agriprice_uq.uncertainty import (
    UncertaintyError,
    calibrate_static_conformal,
    compute_absolute_coverage_error,
    compute_conformal_rank,
    compute_empirical_coverage,
    compute_interval_scores,
    compute_mean_interval_score,
    compute_mean_interval_width,
    compute_series_conformal_quantile,
    compute_signed_coverage_error,
    evaluate_uncertainty_intervals,
    run_static_conformal_pipeline,
)


def _build_synthetic_predictions_df(
    *,
    n_cal: int = 52,
    n_test: int = 20,
    cal_offset_a: float = 2.0,
    cal_offset_b: float = 10.0,
    test_actual_shift: float = 0.0,
) -> pd.DataFrame:
    rows = []
    # Two series evaluated over identical calibration and test windows for two models
    for model_name, mult in (("pooled_lgbm", 1.0), ("naive", 1.5)):
        for veg, mkt, off in (("CARROT", "Colombo", cal_offset_a), ("BEANS", "Kandy", cal_offset_b)):
            for i in range(n_cal):
                pred = 100.0 + i * 0.2
                # Strictly known deterministic residuals on calibration
                res = off * mult * ((i % 4) + 1)
                act = pred + (res if i % 2 == 0 else -res)
                rows.append(
                    {
                        "target": "retail_price",
                        "evaluation_split": "calibration",
                        "vegetable_type": veg,
                        "retail_market": mkt,
                        "model": model_name,
                        "origin_seq_idx": 99 + i,
                        "target_seq_idx": 100 + i,
                        "origin_year_week": f"2018-W{(i % 52) + 1:02d}",
                        "target_year_week": f"2018-W{(i % 52) + 1:02d}",
                        "actual": act,
                        "predicted": pred,
                        "status": "success",
                        "included_in_common_eval": True,
                    }
                )
            for j in range(n_test):
                t_idx = 100 + n_cal + j
                pred = 110.0 + j * 0.3
                act = pred + ((j % 3) - 1) * off + test_actual_shift
                rows.append(
                    {
                        "target": "retail_price",
                        "evaluation_split": "test",
                        "vegetable_type": veg,
                        "retail_market": mkt,
                        "model": model_name,
                        "origin_seq_idx": t_idx - 1,
                        "target_seq_idx": t_idx,
                        "origin_year_week": f"2019-W{(j % 52) + 1:02d}",
                        "target_year_week": f"2019-W{(j % 52) + 1:02d}",
                        "actual": act,
                        "predicted": pred,
                        "status": "success",
                        "included_in_common_eval": True,
                    }
                )
    return pd.DataFrame(rows)


def test_exact_conformal_rank_and_non_interpolated_quantiles() -> None:
    assert compute_conformal_rank(52, alpha=0.10) == 48
    assert compute_conformal_rank(26, alpha=0.10) == 25

    with pytest.raises(UncertaintyError, match="exceeds"):
        compute_conformal_rank(5, alpha=0.10)

    # Known 52 residuals: 1..52 -> 48th smallest is exact 48.0 (not interpolated 46.9!)
    scores = np.arange(52.0, 0.0, -1.0)
    q, rank_k, n_cal, ties = compute_series_conformal_quantile(scores, alpha=0.10)
    assert (q, rank_k, n_cal, ties) == (48.0, 48, 52, 1)

    # Zero residuals edge case
    q0, r0, n0, t0 = compute_series_conformal_quantile(np.zeros(26), alpha=0.10)
    assert (q0, r0, n0, t0) == (0.0, 25, 26, 26)

    # Tied residuals at boundary rank
    tied = np.array([1.0] * 10 + [5.0] * 10 + [9.0] * 6)
    qt, kt, nt, tt = compute_series_conformal_quantile(tied, alpha=0.10)
    assert (qt, kt, nt, tt) == (9.0, 25, 26, 6)


def test_uncertainty_metrics_exact_inclusive_bounds_and_interval_score() -> None:
    # Inclusive boundary checks: exact hits at lower and upper must count as covered
    actual = np.array([90.0, 110.0, 100.0, 85.0, 116.0])
    lower = np.array([90.0, 90.0, 90.0, 90.0, 90.0])
    upper = np.array([110.0, 110.0, 110.0, 110.0, 110.0])

    cov = compute_empirical_coverage(actual, lower, upper)
    assert cov == pytest.approx(3.0 / 5.0)
    assert compute_signed_coverage_error(cov, 0.90) == pytest.approx(-0.30)
    assert compute_absolute_coverage_error(cov, 0.90) == pytest.approx(0.30)
    assert compute_mean_interval_width(lower, upper) == pytest.approx(20.0)

    # Hand-calculated Winkler interval score for alpha = 0.10 (2/alpha = 20.0):
    # i=0..2: inside -> 20.0 each
    # i=3: actual=85 < 90 -> 20 + 20 * (90 - 85) = 120.0
    # i=4: actual=116 > 110 -> 20 + 20 * (116 - 110) = 140.0
    # mean = (20 + 20 + 20 + 120 + 140) / 5 = 320 / 5 = 64.0
    scores = compute_interval_scores(actual, lower, upper, alpha=0.10)
    np.testing.assert_allclose(scores, [20.0, 20.0, 20.0, 120.0, 140.0])
    assert compute_mean_interval_score(actual, lower, upper, alpha=0.10) == pytest.approx(64.0)

    # Reject invalid / inverted intervals
    with pytest.raises(UncertaintyError, match="lower > upper"):
        compute_empirical_coverage([100.0], [105.0], [100.0])
    with pytest.raises(UncertaintyError, match="NaN"):
        compute_interval_scores([100.0], [np.nan], [105.0], alpha=0.10)


def test_series_specific_quantiles_no_leakage_and_exclusions() -> None:
    df_clean = _build_synthetic_predictions_df(test_actual_shift=0.0)
    df_pert = _build_synthetic_predictions_df(test_actual_shift=50000.0)

    _, q_clean, int_clean, excl_clean = calibrate_static_conformal(df_clean, alpha=0.10)
    _, q_pert, _, _ = calibrate_static_conformal(df_pert, alpha=0.10)
    assert excl_clean == []

    # Calibration quantiles must remain bit-for-bit invariant when test actuals are perturbed
    pd.testing.assert_frame_equal(q_clean, q_pert)

    # Series-specific quantiles must differ across different residual magnitudes
    lgbm_q = q_clean.loc[q_clean["model"] == "pooled_lgbm"].set_index("vegetable_type")["quantile_q"]
    assert float(lgbm_q["CARROT"]) != float(lgbm_q["BEANS"])

    # Negative lower bound preservation and counting without clipping
    low_pred = df_clean.copy()
    low_pred.loc[low_pred["evaluation_split"] == "test", "predicted"] = 1.0
    _, _, low_int, _ = calibrate_static_conformal(low_pred, alpha=0.10)
    assert bool((low_int["lower"] < 0.0).any())
    assert int(low_int["negative_lower_bound"].sum()) == len(low_int)

    # Overlapping calibration/test window rejected
    bad_overlap = df_clean.copy()
    bad_overlap.loc[bad_overlap["evaluation_split"] == "test", "target_seq_idx"] = 120
    with pytest.raises(UncertaintyError, match="overlap"):
        calibrate_static_conformal(bad_overlap, alpha=0.10)

    # Insufficient calibration sample triggers explicit exclusion without silent shrinking/pooling
    drop_mask = (
        (df_clean["evaluation_split"] == "calibration")
        & (df_clean["vegetable_type"] == "BEANS")
        & (df_clean["origin_seq_idx"] >= 105)
    )
    df_short = df_clean.loc[~drop_mask].copy()
    _, q_short, int_short, excl_short = calibrate_static_conformal(
        df_short, alpha=0.10, min_calibration_samples=10
    )
    assert len(excl_short) == 2  # BEANS excluded for both models
    assert all(e["n_calibration"] == 6 for e in excl_short)
    assert set(q_short["vegetable_type"].unique()) == {"CARROT"}
    assert set(int_short["vegetable_type"].unique()) == {"CARROT"}


def test_static_conformal_pipeline_outputs_gate_and_cli(tmp_path: Path) -> None:
    preds_df = _build_synthetic_predictions_df(n_cal=52, n_test=20)
    preds_csv = tmp_path / "forecast_predictions.csv"
    preds_df.to_csv(preds_csv, index=False)

    meta_json = tmp_path / "run_metadata.json"
    meta_json.write_text(
        json.dumps(
            {
                "run_id": "synth_e1_run",
                "split_manifest": {"split_approved": False, "split_status": "PROPOSED"},
                "dataset": {"sha256_before": "dummy_sha"},
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(UncertaintyError, match="gate blocked"):
        run_static_conformal_pipeline(
            predictions_csv=preds_csv,
            source_metadata_json=meta_json,
            output_dir=tmp_path / "blocked",
            allow_proposed_split=False,
        )

    out_dir = tmp_path / "sc_out"
    ov_df, paths = run_static_conformal_pipeline(
        predictions_csv=preds_csv,
        source_metadata_json=meta_json,
        output_dir=out_dir,
        dpi=100,
        allow_proposed_split=True,
    )
    assert not ov_df.empty
    for p in paths.values():
        assert p.is_file() and p.stat().st_size > 0

    meta_saved = json.loads(paths["run_metadata_json"].read_text(encoding="utf-8"))
    assert meta_saved["protocol_label"] == "PROPOSED PROTOCOL — DIAGNOSTIC RESEARCH RESULTS"
    assert meta_saved["source_forecast_run_id"] == "synth_e1_run"

    # Overwrite protection on existing run directory
    with pytest.raises(UncertaintyError, match="Overwrite protection"):
        run_static_conformal_pipeline(
            predictions_csv=preds_csv,
            source_metadata_json=meta_json,
            output_dir=out_dir,
            allow_proposed_split=True,
        )

    # CLI check
    repo_root = Path(__file__).resolve().parent.parent
    proc = subprocess.run(
        [
            sys.executable,
            str(repo_root / "experiments" / "run_static_conformal.py"),
            "--predictions-csv",
            str(preds_csv),
            "--source-metadata",
            str(meta_json),
            "--output-dir",
            str(tmp_path / "sc_cli"),
            "--allow-proposed-split",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "AgriPrice-UQ Static Split Conformal Summary" in proc.stdout


def test_aci_update_order_rank_clipping_and_dev_gamma_selection() -> None:
    from agriprice_uq.uncertainty import (
        CANDIDATE_GAMMAS,
        compute_clipped_conformal_rank,
        run_series_aci,
        select_aci_gamma_dev,
    )

    assert compute_clipped_conformal_rank(0.10, 52) == 48
    assert compute_clipped_conformal_rank(-0.25, 52) == 52  # upper clip
    assert compute_clipped_conformal_rank(1.20, 52) == 1    # lower clip

    cal_res = np.arange(1.0, 53.0)
    # Step 0: alpha_init=0.10 -> rank 48 -> q=48.0 -> interval [52, 148]
    # Actual at step 0 = 200.0 (miscoverage error=1) -> alpha_next = 0.10 + 0.05*(0.10 - 1) = 0.055
    # Step 1: alpha_curr=0.055 -> ceil(53*0.945)=51 -> q=51.0 -> interval [49, 151]
    # Actual at step 1 = 100.0 (covered, error=0) -> alpha_next = 0.055 + 0.05*(0.10 - 0) = 0.060
    aci_df = run_series_aci(
        predicted=[100.0, 100.0],
        actual=[200.0, 100.0],
        calibration_residuals=cal_res,
        gamma=0.05,
        alpha_target=0.10,
    )
    assert aci_df.loc[0, "alpha_before_update"] == pytest.approx(0.10)
    assert aci_df.loc[0, "quantile_q"] == pytest.approx(48.0)
    assert int(aci_df.loc[0, "miscoverage_error"]) == 1
    assert aci_df.loc[0, "alpha_after_update"] == pytest.approx(0.055)

    assert aci_df.loc[1, "alpha_before_update"] == pytest.approx(0.055)
    assert int(aci_df.loc[1, "conformal_rank_k"]) == 51
    assert aci_df.loc[1, "quantile_q"] == pytest.approx(51.0)
    assert int(aci_df.loc[1, "miscoverage_error"]) == 0
    assert aci_df.loc[1, "alpha_after_update"] == pytest.approx(0.060)

    # Perturbing step 1 actual cannot alter step 0 interval or alpha_before_update
    aci_pert = run_series_aci(
        predicted=[100.0, 100.0],
        actual=[200.0, 99999.0],
        calibration_residuals=cal_res,
        gamma=0.05,
        alpha_target=0.10,
    )
    pd.testing.assert_series_equal(aci_df.iloc[0], aci_pert.iloc[0])

    # Development-only gamma selection over official candidate grid
    best_gamma, tbl = select_aci_gamma_dev(
        [
            {
                "vegetable_type": "CARROT",
                "retail_market": "Colombo",
                "predicted": np.full(10, 100.0),
                "actual": np.array([100.0, 160.0, 105.0, 95.0, 170.0, 100.0, 90.0, 110.0, 155.0, 100.0]),
                "calibration_residuals": cal_res,
            }
        ],
        candidate_gammas=CANDIDATE_GAMMAS,
        alpha_target=0.10,
    )
    assert best_gamma in CANDIDATE_GAMMAS
    assert len(tbl) == len(CANDIDATE_GAMMAS)
