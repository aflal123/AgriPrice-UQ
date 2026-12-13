"""Verification tests for the calibration-history comparative runner (52w vs latest 26w)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from agriprice_uq.data.preprocessing import compute_file_sha256
from agriprice_uq.regimes.seasonal import MAHA_WEEKS
from agriprice_uq.uncertainty import (
    UncertaintyError,
    run_calibration_history_comparison,
    run_static_conformal_pipeline,
)
from agriprice_uq.experiment_protocol_validation import (
    parse_strict_positive_int,
    resolve_protocol_gate,
)


def _build_synthetic_panel_and_predictions(
    tmp_path: Path,
    *,
    perturb_test_actuals: bool = False,
    drop_week_in_26: tuple[str, str, int] | None = None,
    duplicate_key: bool = False,
) -> tuple[Path, Path, Path, dict[str, str]]:
    rng = np.random.default_rng(77)
    panel_rows = []
    pred_rows = []
    series_defs = (("CARROT", "Colombo", 100.0, 2.5), ("BEANS", "Kandy", 160.0, 7.0))

    # Build 7 years (364 weeks: 0..259 train, 260..311 cal, 312..363 test)
    for veg, mkt, base, err_scale in series_defs:
        prices = [base]
        for s in range(1, 364):
            prices.append(prices[-1] * float(np.exp(rng.normal(0.0, 0.03))))
        prices_arr = np.asarray(prices, dtype=np.float64)

        for s in range(364):
            yr = 2013 + (s // 52)
            wk = (s % 52) + 1
            seas_lbl = "Maha Season" if wk in MAHA_WEEKS else "Yala Season"
            yw = f"{yr}-W{wk:02d}"
            act_val = float(prices_arr[s])
            panel_rows.append(
                {
                    "vegetable_type": veg,
                    "retail_market": mkt,
                    "year": yr,
                    "week_number": wk,
                    "sequential_index": s,
                    "year_week": yw,
                    "seasonality": seas_lbl,
                    "retail_price": act_val,
                }
            )

        for model_name, mult in (("pooled_lgbm", 1.0), ("naive", 1.25)):
            for s in range(260, 364):
                yr = 2013 + (s // 52)
                wk = (s % 52) + 1
                yw = f"{yr}-W{wk:02d}"
                yw_prev = f"{2013 + ((s - 1) // 52)}-W{((s - 1) % 52) + 1:02d}"
                split_name = "calibration" if s <= 311 else "test"
                pred_val = float(prices_arr[s - 1])
                if split_name == "calibration":
                    # Make latest 26 weeks [286..311] clearly wider residuals than [260..285]
                    res = err_scale * mult * (1.0 if s < 286 else 3.0)
                    act_row = pred_val + (res if s % 2 == 0 else -res)
                else:
                    act_row = float(prices_arr[s]) + (50000.0 if perturb_test_actuals else 0.0)

                if (
                    drop_week_in_26 is not None
                    and split_name == "calibration"
                    and (model_name, veg, s) == drop_week_in_26
                ):
                    continue

                pred_rows.append(
                    {
                        "target": "retail_price",
                        "evaluation_split": split_name,
                        "vegetable_type": veg,
                        "retail_market": mkt,
                        "model": model_name,
                        "origin_seq_idx": s - 1,
                        "target_seq_idx": s,
                        "origin_year_week": yw_prev,
                        "target_year_week": yw,
                        "actual": act_row,
                        "predicted": pred_val,
                        "status": "success",
                        "included_in_common_eval": True,
                    }
                )

    if duplicate_key:
        pred_rows.append(dict(pred_rows[-1]))

    panel_csv = tmp_path / "panel_cleaned.csv"
    preds_csv = tmp_path / "forecast_predictions.csv"
    meta_json = tmp_path / "run_metadata.json"
    pd.DataFrame(panel_rows).to_csv(panel_csv, index=False)
    pd.DataFrame(pred_rows).to_csv(preds_csv, index=False)

    panel_sha = compute_file_sha256(panel_csv)
    preds_sha = compute_file_sha256(preds_csv)
    meta_json.write_text(
        json.dumps(
            {
                "run_id": "synth_e1_52w",
                "git_commit": "0" * 40,
                "protocol_label": "PROPOSED PROTOCOL — DIAGNOSTIC RESEARCH RESULTS",
                "dataset": {
                    "sha256_before": panel_sha,
                    "sha256_after": panel_sha,
                    "source_unmodified": True,
                },
                "split_manifest": {
                    "split_approved": False,
                    "horizon": 1,
                    "calibration_range": {"start": 260, "end": 311, "length": 52},
                    "test_range": {"start": 312, "end": 363, "length": 52},
                },
                "output_files_sha256": {"forecast_predictions_csv": preds_sha},
            }
        ),
        encoding="utf-8",
    )
    return panel_csv, preds_csv, meta_json, {"panel_sha": panel_sha, "preds_sha": preds_sha}


def test_strict_positive_int_and_incomplete_provenance_official_gate(tmp_path: Path) -> None:
    for bad in (True, False, 26.5, 26.0, -1, 0, "26", None):
        with pytest.raises(ValueError):
            parse_strict_positive_int(bad, "calibration_budget")
    assert parse_strict_positive_int(52, "calibration_budget") == 52
    assert parse_strict_positive_int(np.int64(26), "calibration_budget") == 26

    # Incomplete provenance prevents official approved experiment labelling
    with pytest.raises(ValueError, match="incomplete source provenance"):
        resolve_protocol_gate(
            {"run_id": "legacy_run", "split_approved": True},
            cfg_split_approved=True,
            allow_proposed_split=True,
            source_metadata_present=True,
            incomplete_provenance_reasons=["Missing recorded forecast_predictions_csv SHA-256"],
        )

    panel_csv, preds_csv, _, _ = _build_synthetic_panel_and_predictions(tmp_path)
    legacy_meta = tmp_path / "legacy_approved_attempt.json"
    legacy_meta.write_text(
        json.dumps(
            {
                "run_id": "legacy_no_sha",
                "protocol_label": "APPROVED PROTOCOL — OFFICIAL RESULTS",
                "split_manifest": {
                    "split_approved": True,
                    "horizon": 1,
                    "calibration_range": {"start": 260, "end": 311, "length": 52},
                    "test_range": {"start": 312, "end": 363, "length": 52},
                },
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(UncertaintyError, match="incomplete source provenance"):
        run_static_conformal_pipeline(
            predictions_csv=preds_csv,
            source_metadata_json=legacy_meta,
            output_dir=tmp_path / "sc_legacy_blocked",
            allow_proposed_split=True,
        )
    with pytest.raises(UncertaintyError, match="incomplete source provenance"):
        run_calibration_history_comparison(
            predictions_csv=preds_csv,
            panel_csv=panel_csv,
            source_metadata_json=legacy_meta,
            output_dir=tmp_path / "ch_legacy_blocked",
            allow_proposed_split=True,
        )


def test_comparative_runner_52w_vs_26w_matched_controls_deltas_and_repro(tmp_path: Path) -> None:
    panel_csv, preds_csv, meta_json, hashes = _build_synthetic_panel_and_predictions(tmp_path)
    meta_sha = compute_file_sha256(meta_json)

    # Gate blocks without allow_proposed_split
    with pytest.raises(UncertaintyError, match="gate blocked"):
        run_calibration_history_comparison(
            predictions_csv=preds_csv,
            panel_csv=panel_csv,
            source_metadata_json=meta_json,
            output_dir=tmp_path / "blocked",
            allow_proposed_split=False,
        )

    ov_1, reg_1, paths_1 = run_calibration_history_comparison(
        predictions_csv=preds_csv,
        panel_csv=panel_csv,
        source_metadata_json=meta_json,
        output_dir=tmp_path / "ch_run_1",
        dpi=90,
        allow_proposed_split=True,
    )
    ov_2, reg_2, paths_2 = run_calibration_history_comparison(
        predictions_csv=preds_csv,
        panel_csv=panel_csv,
        source_metadata_json=meta_json,
        output_dir=tmp_path / "ch_run_2",
        dpi=90,
        allow_proposed_split=True,
    )

    # Reproducibility & source integrity
    pd.testing.assert_frame_equal(ov_1, ov_2)
    pd.testing.assert_frame_equal(reg_1, reg_2)
    assert compute_file_sha256(panel_csv) == hashes["panel_sha"]
    assert compute_file_sha256(preds_csv) == hashes["preds_sha"]
    assert compute_file_sha256(meta_json) == meta_sha
    for p in paths_1.values():
        assert p.is_file() and p.stat().st_size > 0

    meta_out = json.loads(paths_1["run_metadata_json"].read_text(encoding="utf-8"))
    assert meta_out["full_conformal_rank_k"] == 48
    assert meta_out["reduced_conformal_rank_k"] == 25
    assert meta_out["full_calibration_manifest"]["selected_calibration_range"] == [260, 311]
    assert meta_out["reduced_calibration_manifest"]["selected_calibration_range"] == [286, 311]
    assert meta_out["calibration_window_composition"]["full"]["maha_weeks"] == 31
    assert meta_out["calibration_window_composition"]["full"]["yala_weeks"] == 21
    assert meta_out["calibration_window_composition"]["reduced"]["maha_weeks"] == 18
    assert meta_out["calibration_window_composition"]["reduced"]["yala_weeks"] == 8

    # Identical forecasts, actuals, regimes, and frozen thresholds across conditions
    int_52 = pd.read_csv(paths_1["prediction_intervals_full_csv"], float_precision="round_trip")
    int_26 = pd.read_csv(paths_1["prediction_intervals_reduced_csv"], float_precision="round_trip")
    for col in ("model", "vegetable_type", "retail_market", "origin_seq_idx", "target_seq_idx", "actual", "predicted", "seasonal_regime", "volatility_regime", "volatility_threshold"):
        assert (int_52[col] == int_26[col]).all()

    # Exact paired differences (reduced - full)
    for _, r in ov_1.iterrows():
        assert r["delta_empirical_coverage"] == pytest.approx(
            r["empirical_coverage_reduced"] - r["empirical_coverage_full"], abs=1e-6
        )
        assert r["delta_mean_interval_width"] == pytest.approx(
            r["mean_interval_width_reduced"] - r["mean_interval_width_full"], abs=1e-6
        )
        assert r["delta_mean_interval_score"] == pytest.approx(
            r["mean_interval_score_reduced"] - r["mean_interval_score_full"], abs=1e-6
        )

    # Future-information isolation: perturbing test actuals leaves 52w and 26w quantiles unchanged
    pert_dir = tmp_path / "pert"
    pert_dir.mkdir()
    _, pert_preds_csv, pert_meta_json, _ = _build_synthetic_panel_and_predictions(
        pert_dir, perturb_test_actuals=True
    )
    _, _, paths_pert = run_calibration_history_comparison(
        predictions_csv=pert_preds_csv,
        panel_csv=pert_dir / "panel_cleaned.csv",
        source_metadata_json=pert_meta_json,
        output_dir=tmp_path / "ch_pert",
        dpi=90,
        allow_proposed_split=True,
    )
    pd.testing.assert_frame_equal(
        pd.read_csv(paths_1["calibration_quantiles_full_csv"], float_precision="round_trip"),
        pd.read_csv(paths_pert["calibration_quantiles_full_csv"], float_precision="round_trip"),
    )
    pd.testing.assert_frame_equal(
        pd.read_csv(paths_1["calibration_quantiles_reduced_csv"], float_precision="round_trip"),
        pd.read_csv(paths_pert["calibration_quantiles_reduced_csv"], float_precision="round_trip"),
    )


def test_comparative_exclusions_duplicates_checksum_and_cli(tmp_path: Path) -> None:
    # Missing week inside [286..311] causes both full & reduced exclusion cleanly
    d_miss = tmp_path / "miss"
    d_miss.mkdir()
    panel_m, preds_m, meta_m, _ = _build_synthetic_panel_and_predictions(
        d_miss, drop_week_in_26=("pooled_lgbm", "BEANS", 300)
    )
    ov_m, _, paths_m = run_calibration_history_comparison(
        predictions_csv=preds_m,
        panel_csv=panel_m,
        source_metadata_json=meta_m,
        output_dir=tmp_path / "ch_miss",
        dpi=80,
        allow_proposed_split=True,
    )
    lgbm_ov = ov_m.loc[ov_m["model"] == "pooled_lgbm"].iloc[0]
    assert int(lgbm_ov["num_series"]) == 1  # BEANS excluded under both 52w & 26w
    excl_json = json.loads(paths_m["exclusions_json"].read_text(encoding="utf-8"))
    assert len(excl_json["full_calibration_exclusions"]) == 1
    assert len(excl_json["reduced_calibration_exclusions"]) == 1
    assert excl_json["unmatched_between_conditions"] == []

    # Missing week inside [260..285] only (week 270) triggers 52w exclusion while 26w succeeds -> common alignment excludes 52 unmatched rows
    d_asym = tmp_path / "asym"
    d_asym.mkdir()
    panel_a, preds_a, meta_a, _ = _build_synthetic_panel_and_predictions(
        d_asym, drop_week_in_26=("pooled_lgbm", "BEANS", 270)
    )
    ov_a, _, paths_a = run_calibration_history_comparison(
        predictions_csv=preds_a,
        panel_csv=panel_a,
        source_metadata_json=meta_a,
        output_dir=tmp_path / "ch_asym",
        dpi=80,
        allow_proposed_split=True,
    )
    lgbm_ov_a = ov_a.loc[ov_a["model"] == "pooled_lgbm"].iloc[0]
    assert int(lgbm_ov_a["num_series"]) == 1
    excl_asym = json.loads(paths_a["exclusions_json"].read_text(encoding="utf-8"))
    assert len(excl_asym["full_calibration_exclusions"]) == 1
    assert excl_asym["reduced_calibration_exclusions"] == []
    assert len(excl_asym["unmatched_between_conditions"]) == 52

    # Duplicate key rejected cleanly
    d_dup = tmp_path / "dup"
    d_dup.mkdir()
    panel_d, preds_d, meta_d, _ = _build_synthetic_panel_and_predictions(d_dup, duplicate_key=True)
    with pytest.raises(UncertaintyError, match="Duplicate"):
        run_calibration_history_comparison(
            predictions_csv=preds_d,
            panel_csv=panel_d,
            source_metadata_json=meta_d,
            output_dir=tmp_path / "ch_dup",
            allow_proposed_split=True,
        )

    # Fractional/invalid budget rejected before int cast
    for bad_budget in (26.5, True, 0, 53):
        with pytest.raises(UncertaintyError):
            run_calibration_history_comparison(
                predictions_csv=preds_m,
                config={
                    "alpha": 0.10,
                    "full_calibration_budget": 52,
                    "reduced_calibration_budget": bad_budget,
                    "calibration_selection_mode": "latest_chronological",
                    "negative_bound_policy": "preserve_and_count",
                },
                panel_csv=panel_m,
                source_metadata_json=meta_m,
                output_dir=tmp_path / f"bad_b_{bad_budget}",
                allow_proposed_split=True,
            )

    # Mismatched prediction checksum rejected
    bad_meta = tmp_path / "bad_sha.json"
    meta_obj = json.loads(meta_m.read_text(encoding="utf-8"))
    meta_obj["output_files_sha256"]["forecast_predictions_csv"] = "f" * 64
    bad_meta.write_text(json.dumps(meta_obj), encoding="utf-8")
    with pytest.raises(UncertaintyError, match="Provenance SHA-256 mismatch"):
        run_calibration_history_comparison(
            predictions_csv=preds_m,
            panel_csv=panel_m,
            source_metadata_json=bad_meta,
            output_dir=tmp_path / "ch_bad_sha",
            allow_proposed_split=True,
        )

    # Standalone CLI execution without PYTHONPATH
    d_ok = tmp_path / "ok"
    d_ok.mkdir()
    panel_ok, preds_ok, meta_ok, _ = _build_synthetic_panel_and_predictions(d_ok)
    clean_env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    repo_root = Path(__file__).resolve().parent.parent
    proc = subprocess.run(
        [
            sys.executable,
            str(repo_root / "experiments" / "run_calibration_history_comparison.py"),
            "--config",
            str(repo_root / "configs" / "calibration_history_comparison.yaml"),
            "--predictions-csv",
            str(preds_ok),
            "--panel-csv",
            str(panel_ok),
            "--source-metadata",
            str(meta_ok),
            "--output-dir",
            str(tmp_path / "ch_cli"),
            "--allow-proposed-split",
        ],
        cwd=tmp_path,
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "AgriPrice-UQ Calibration-History Comparative Summary" in proc.stdout
