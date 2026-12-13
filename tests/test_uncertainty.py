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
    summarize_interval_slice,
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

    # Overlapping calibration/test window rejected (distinct test weeks inside cal [100..151])
    bad_overlap = df_clean.copy()
    test_mask = bad_overlap["evaluation_split"] == "test"
    bad_overlap.loc[test_mask, "target_seq_idx"] = (
        bad_overlap.loc[test_mask, "target_seq_idx"] - 40
    )
    bad_overlap.loc[test_mask, "origin_seq_idx"] = (
        bad_overlap.loc[test_mask, "target_seq_idx"] - 1
    )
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
        df_short, alpha=0.10, expected_calibration_samples=52
    )
    assert len(excl_short) == 2  # BEANS excluded for both models
    assert all(e["valid_calibration_rows"] == 6 for e in excl_short)
    assert set(q_short["vegetable_type"].unique()) == {"CARROT"}
    assert set(int_short["vegetable_type"].unique()) == {"CARROT"}


def test_exact_sample_count_26_and_52_zero_success_group_and_strict_bools(tmp_path: Path) -> None:
    # 52-week requirement rejects 51-week partial calibration and preserves 0-success groups in exclusions
    df_52 = _build_synthetic_predictions_df(n_cal=52, n_test=10)
    # Mark all calibration rows for BEANS under pooled_lgbm as failed (0 successful calibration forecasts)
    fail_mask = (
        (df_52["evaluation_split"] == "calibration")
        & (df_52["vegetable_type"] == "BEANS")
        & (df_52["model"] == "pooled_lgbm")
    )
    df_52.loc[fail_mask, "status"] = "failed"
    # Remove 1 calibration week for BEANS under naive (51 rows != expected 52)
    drop_51_mask = (
        (df_52["evaluation_split"] == "calibration")
        & (df_52["vegetable_type"] == "BEANS")
        & (df_52["model"] == "naive")
        & (df_52["target_seq_idx"] == 151)
    )
    df_52_bad = df_52.loc[~drop_51_mask].copy()
    _, _, _, excl = calibrate_static_conformal(
        df_52_bad,
        alpha=0.10,
        expected_calibration_samples=52,
        expected_calibration_range=(100, 151),
    )
    assert len(excl) == 2
    zero_group = next(e for e in excl if e["model"] == "pooled_lgbm")
    assert zero_group["valid_calibration_rows"] == 0
    assert zero_group["failed_or_excluded_calibration_rows"] == 52
    assert zero_group["reason"] == "no_successful_calibration_forecasts"
    partial_group = next(e for e in excl if e["model"] == "naive")
    assert partial_group["missing_calibration_weeks"] == [151]
    assert partial_group["valid_calibration_rows"] == 51

    # Explicit 26-observation future experiment config computes exact rank k=25
    df_26 = _build_synthetic_predictions_df(n_cal=26, n_test=10)
    _, q_26, _, excl_26 = calibrate_static_conformal(
        df_26, alpha=0.10, expected_calibration_samples=26
    )
    assert excl_26 == []
    assert set(q_26["n_calibration"].unique()) == {26}
    assert set(q_26["conformal_rank_k"].unique()) == {25}

    # Strict boolean checks: malformed included_in_common_eval rejected
    bad_bool_df = df_26.copy()
    bad_bool_df["included_in_common_eval"] = "false"
    with pytest.raises(UncertaintyError, match="strict booleans"):
        calibrate_static_conformal(bad_bool_df, alpha=0.10, expected_calibration_samples=26)

    # Round-trip float CSV precision + saved covered disagreement detection
    tie_df = pd.DataFrame(
        [
            {
                "model": "seasonal_naive",
                "vegetable_type": "BRINJALS",
                "retail_market": "Colombo",
                "target_seq_idx": 335,
                "actual": 124.24,
                "predicted": 203.33,
                "lower": 203.33 - 79.09,
                "upper": 203.33 + 79.09,
                "covered": (203.33 - 79.09) <= 124.24 <= (203.33 + 79.09),
            }
        ]
    )
    csv_tie = tmp_path / "tie.csv"
    tie_df.to_csv(csv_tie, index=False)
    rt_df = pd.read_csv(csv_tie, float_precision="round_trip")
    summary_rt = summarize_interval_slice(rt_df, alpha=0.10)
    assert summary_rt["num_forecasts"] == 1

    # Disagreement between saved 'covered' and recomputed bounds raises UncertaintyError
    corrupted = rt_df.copy()
    corrupted["covered"] = not bool(corrupted["covered"].iloc[0])
    with pytest.raises(UncertaintyError, match="disagrees with recomputed inclusive bounds"):
        summarize_interval_slice(corrupted, alpha=0.10)

    corrupted_str = rt_df.copy()
    corrupted_str["covered"] = "False"
    with pytest.raises(UncertaintyError, match="strict booleans"):
        summarize_interval_slice(corrupted_str, alpha=0.10)


def test_provenance_mismatches_and_strict_config_bools_rejected(tmp_path: Path) -> None:
    preds_df = _build_synthetic_predictions_df(n_cal=52, n_test=10)
    preds_csv = tmp_path / "preds.csv"
    preds_df.to_csv(preds_csv, index=False)

    # Spoofed protocol_label vs split_approved=false rejected
    spoof_meta = tmp_path / "spoof_meta.json"
    spoof_meta.write_text(
        json.dumps(
            {
                "run_id": "bad_run",
                "protocol_label": "APPROVED PROTOCOL — OFFICIAL RESULTS",
                "split_manifest": {
                    "split_approved": False,
                    "calibration_range": {"start": 100, "end": 151, "length": 52},
                    "test_range": {"start": 152, "end": 161, "length": 10},
                },
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(UncertaintyError, match="Provenance mismatch"):
        run_static_conformal_pipeline(
            predictions_csv=preds_csv,
            source_metadata_json=spoof_meta,
            output_dir=tmp_path / "bad_out1",
            allow_proposed_split=True,
        )

    # Invalid budget > available calibration_range length (53 > 52) rejected cleanly
    valid_meta = tmp_path / "valid_meta.json"
    valid_meta.write_text(
        json.dumps(
            {
                "run_id": "ok_run",
                "protocol_label": "PROPOSED PROTOCOL — DIAGNOSTIC RESEARCH RESULTS",
                "split_manifest": {
                    "split_approved": False,
                    "calibration_range": {"start": 100, "end": 151, "length": 52},
                    "test_range": {"start": 152, "end": 161, "length": 10},
                },
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(UncertaintyError, match="exceeds available source calibration"):
        run_static_conformal_pipeline(
            predictions_csv=preds_csv,
            config={"alpha": 0.10, "calibration_budget": 53},
            source_metadata_json=valid_meta,
            output_dir=tmp_path / "bad_out2",
            allow_proposed_split=True,
        )

    # Zero, negative, tiny (k > n), fractional, boolean, and random selection mode rejected cleanly
    for bad_cfg, pat in (
        ({"alpha": 0.10, "calibration_budget": 0}, ">= 1"),
        ({"alpha": 0.10, "calibration_budget": 26.5}, "integer"),
        ({"alpha": 0.10, "calibration_budget": True}, "bool"),
        ({"alpha": 0.10, "calibration_budget": 5}, "exceeds n=5"),
        ({"alpha": 0.10, "calibration_budget": 26, "calibration_selection_mode": "random"}, "latest_chronological"),
    ):
        with pytest.raises(UncertaintyError, match=pat):
            run_static_conformal_pipeline(
                predictions_csv=preds_csv,
                config=bad_cfg,
                source_metadata_json=valid_meta,
                output_dir=tmp_path / f"bad_mode_{bad_cfg.get('calibration_budget')}_{bad_cfg.get('calibration_selection_mode', 'chron')}",
                allow_proposed_split=True,
            )

    # Recorded output_files_sha256 mismatch rejected cleanly
    bad_sha_meta = tmp_path / "bad_sha_meta.json"
    bad_sha_meta.write_text(
        json.dumps(
            {
                "run_id": "ok_run",
                "protocol_label": "PROPOSED PROTOCOL — DIAGNOSTIC RESEARCH RESULTS",
                "split_manifest": {
                    "split_approved": False,
                    "calibration_range": {"start": 100, "end": 151, "length": 52},
                    "test_range": {"start": 152, "end": 161, "length": 10},
                },
                "output_files_sha256": {"forecast_predictions_csv": "0" * 64},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(UncertaintyError, match="Provenance SHA-256 mismatch"):
        run_static_conformal_pipeline(
            predictions_csv=preds_csv,
            source_metadata_json=bad_sha_meta,
            output_dir=tmp_path / "bad_sha_out",
            allow_proposed_split=True,
        )

    # Missing source metadata cannot authorize an official approved run
    with pytest.raises(UncertaintyError, match="cannot authorize an official approved"):
        run_static_conformal_pipeline(
            predictions_csv=preds_csv,
            config={"alpha": 0.10, "split_approved": True},
            source_metadata_json=tmp_path / "nonexistent_meta.json",
            output_dir=tmp_path / "missing_meta_approved",
            allow_proposed_split=True,
        )

    # String boolean in config ("false") rejected rather than parsed truthy
    with pytest.raises(UncertaintyError, match="explicit boolean"):
        run_static_conformal_pipeline(
            predictions_csv=preds_csv,
            config={"alpha": 0.10, "evaluate_all_models": "false"},
            source_metadata_json=valid_meta,
            output_dir=tmp_path / "bad_out3",
            allow_proposed_split=True,
        )


def test_controlled_available_vs_selected_calibration_52_vs_26_and_zero_clip(tmp_path: Path) -> None:
    from agriprice_uq.data.preprocessing import compute_file_sha256

    # Source 52-week run on proposed indices [260..311] and test [312..363]
    rows = []
    for model_name, mult in (("pooled_lgbm", 1.0), ("naive", 1.2)):
        for veg, mkt, off in (("CARROT", "Colombo", 3.0), ("BEANS", "Kandy", 8.0)):
            for seq in range(260, 312):
                pred = 120.0 + (seq - 260) * 0.25
                # Make latest 26 weeks (286..311) distinct in residual magnitude from earlier 26 (260..285)
                res = (off * mult * 0.5) if seq < 286 else (off * mult * 3.0)
                act = pred + (res if seq % 2 == 0 else -res)
                rows.append(
                    {
                        "target": "retail_price",
                        "evaluation_split": "calibration",
                        "vegetable_type": veg,
                        "retail_market": mkt,
                        "model": model_name,
                        "origin_seq_idx": seq - 1,
                        "target_seq_idx": seq,
                        "origin_year_week": f"2018-W{(seq - 260) + 1:02d}",
                        "target_year_week": f"2018-W{(seq - 260) + 1:02d}",
                        "actual": act,
                        "predicted": pred,
                        "status": "success",
                        "included_in_common_eval": True,
                    }
                )
            for seq in range(312, 364):
                pred = 25.0 + (seq - 312) * 0.5
                act = pred + ((seq % 5) - 2) * off
                rows.append(
                    {
                        "target": "retail_price",
                        "evaluation_split": "test",
                        "vegetable_type": veg,
                        "retail_market": mkt,
                        "model": model_name,
                        "origin_seq_idx": seq - 1,
                        "target_seq_idx": seq,
                        "origin_year_week": f"2019-W{(seq - 312) + 1:02d}",
                        "target_year_week": f"2019-W{(seq - 312) + 1:02d}",
                        "actual": act,
                        "predicted": pred,
                        "status": "success",
                        "included_in_common_eval": True,
                    }
                )
    src_df = pd.DataFrame(rows)
    src_csv = tmp_path / "source_preds.csv"
    src_df.to_csv(src_csv, index=False)
    src_csv_sha_before = compute_file_sha256(src_csv)

    src_meta = tmp_path / "source_meta.json"
    meta_payload = {
        "run_id": "e1_source_52",
        "protocol_label": "PROPOSED PROTOCOL — DIAGNOSTIC RESEARCH RESULTS",
        "split_manifest": {
            "split_approved": False,
            "horizon": 1,
            "calibration_range": {"start": 260, "end": 311, "length": 52},
            "test_range": {"start": 312, "end": 363, "length": 52},
        },
        "output_files_sha256": {"forecast_predictions_csv": src_csv_sha_before},
    }
    src_meta.write_text(json.dumps(meta_payload), encoding="utf-8")
    src_meta_sha_before = compute_file_sha256(src_meta)

    # Run 52-week full calibration & 26-week latest chronological calibration on SAME source CSV
    _, paths_52 = run_static_conformal_pipeline(
        predictions_csv=src_csv,
        config={"alpha": 0.10, "calibration_budget": 52, "calibration_selection_mode": "latest_chronological"},
        source_metadata_json=src_meta,
        output_dir=tmp_path / "run_52",
        dpi=80,
        allow_proposed_split=True,
    )
    _, paths_26 = run_static_conformal_pipeline(
        predictions_csv=src_csv,
        config={"alpha": 0.10, "calibration_budget": 26, "calibration_selection_mode": "latest_chronological"},
        source_metadata_json=src_meta,
        output_dir=tmp_path / "run_26",
        dpi=80,
        allow_proposed_split=True,
    )

    # Original 52-week source files MUST remain completely unmodified
    assert compute_file_sha256(src_csv) == src_csv_sha_before
    assert compute_file_sha256(src_meta) == src_meta_sha_before

    meta_52 = json.loads(paths_52["run_metadata_json"].read_text(encoding="utf-8"))
    meta_26 = json.loads(paths_26["run_metadata_json"].read_text(encoding="utf-8"))
    assert meta_52["calibration_history_manifest"]["available_calibration_range"] == [260, 311]
    assert meta_52["calibration_history_manifest"]["selected_calibration_range"] == [260, 311]
    assert meta_26["calibration_history_manifest"]["available_calibration_range"] == [260, 311]
    assert meta_26["calibration_history_manifest"]["available_calibration_samples"] == 52
    assert meta_26["calibration_history_manifest"]["requested_calibration_budget"] == 26
    assert meta_26["calibration_history_manifest"]["selected_calibration_range"] == [286, 311]

    cal_res_26 = pd.read_csv(paths_26["calibration_residuals_csv"], float_precision="round_trip")
    assert int(cal_res_26["target_seq_idx"].min()) == 286
    assert int(cal_res_26["target_seq_idx"].max()) == 311

    q_52 = pd.read_csv(paths_52["calibration_quantiles_csv"], float_precision="round_trip")
    q_26 = pd.read_csv(paths_26["calibration_quantiles_csv"], float_precision="round_trip")
    assert set(q_52["conformal_rank_k"]) == {48}
    assert set(q_26["conformal_rank_k"]) == {25}

    # Identical test forecasts, origins, and actuals preserved across budgets
    int_52 = pd.read_csv(paths_52["prediction_intervals_csv"], float_precision="round_trip")
    int_26 = pd.read_csv(paths_26["prediction_intervals_csv"], float_precision="round_trip")
    key_eval_cols = ["model", "vegetable_type", "retail_market", "origin_seq_idx", "target_seq_idx", "actual", "predicted"]
    pd.testing.assert_frame_equal(int_52[key_eval_cols], int_26[key_eval_cols])

    # Zero leakage for 26-week selection: perturbing 2019 test actuals leaves 26-week quantiles unchanged
    pert_df = src_df.copy()
    pert_df.loc[pert_df["evaluation_split"] == "test", "actual"] = 99999.0
    _, q_26_pert, _, _ = calibrate_static_conformal(
        pert_df,
        alpha=0.10,
        expected_calibration_samples=26,
        available_calibration_range=(260, 311),
    )
    pd.testing.assert_frame_equal(q_26[["model", "vegetable_type", "retail_market", "quantile_q"]], q_26_pert[["model", "vegetable_type", "retail_market", "quantile_q"]])

    # Missing week inside selected [286..311] excludes series cleanly (NEVER backfills from week 285!)
    missing_in_26 = src_df.loc[
        ~(
            (src_df["evaluation_split"] == "calibration")
            & (src_df["vegetable_type"] == "BEANS")
            & (src_df["model"] == "naive")
            & (src_df["target_seq_idx"] == 300)
        )
    ].copy()
    _, q_m26, _, excl_m26 = calibrate_static_conformal(
        missing_in_26,
        alpha=0.10,
        expected_calibration_samples=26,
        available_calibration_range=(260, 311),
    )
    assert len(excl_m26) == 1
    assert excl_m26[0]["missing_calibration_weeks"] == [300]
    assert len(q_m26) == 3

    # Negative bound policy zero_clipped clips lower >= 0 while preserving negative_lower_bound counts
    _, paths_clip = run_static_conformal_pipeline(
        predictions_csv=src_csv,
        config={"alpha": 0.10, "calibration_budget": 26, "negative_bound_policy": "zero_clipped"},
        source_metadata_json=src_meta,
        output_dir=tmp_path / "run_26_clipped",
        dpi=80,
        allow_proposed_split=True,
    )
    int_clip = pd.read_csv(paths_clip["prediction_intervals_csv"], float_precision="round_trip")
    assert float(int_clip["lower"].min()) >= 0.0
    assert int(int_clip["negative_lower_bound"].sum()) > 0
    assert bool((int_clip["lower_raw"] < 0.0).any())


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
