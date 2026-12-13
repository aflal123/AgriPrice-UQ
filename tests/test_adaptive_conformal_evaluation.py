"""Module: test_adaptive_conformal_evaluation (`tests/test_adaptive_conformal_evaluation.py`).

Purpose:
    End-to-end integration, chronological leakage-prevention, provenance, and
    exclusion regression tests for Experiment E5 (`adaptive_conformal_evaluation.py`
    and `experiments/run_adaptive_conformal.py`).

Main Responsibilities:
    - Verify chronological separation across the three pre-test development blocks
      (``train``, ``calibration``, ``validation``) and reject overlapping ranges.
    - Verify strict hyperparameter-selection isolation (`train_start..train_end`)
      so observations beyond `train_end` cannot alter LGBM tuning or fit.
    - Verify zero leakage from `260..363` (evaluation calibration & test) into
      development `gamma` selection and development residual pools.
    - Verify matched Static vs Adaptive evaluation keys, sequential per-series
      ``alpha`` updates, deterministic reproducibility, SHA-256 provenance checks,
      missing-observation exclusion logging, and isolated CLI execution.

Expected Inputs / Outputs:
    - Self-contained synthetic panels & synthetic E1 artifacts inside `tmp_path`.

Research Experiment & Methodological Component:
    - Integration verification for **FR06 / E5 (Adaptive Conformal Inference)** and **D-08**.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from agriprice_uq.experiment_protocol_validation import compute_sha256
from agriprice_uq.forecasting.pipeline import run_e1_baseline_pipeline
from agriprice_uq.uncertainty import (
    UncertaintyError,
    load_adaptive_conformal_config,
    run_adaptive_conformal_evaluation,
)


def _make_synthetic_panel_e5(
    n_weeks: int = 364,
    *,
    perturb_eval_from: int | None = None,
    perturb_post_train_from: int | None = None,
) -> pd.DataFrame:
    """Create deterministic 4-series weekly dataset (2013-W01 .. 2019-W52)."""
    rows: list[dict[str, object]] = []
    for v_idx, veg in enumerate(("TOMATOES", "CARROT")):
        for m_idx, mkt in enumerate(("Colombo", "Kandy")):
            base = 110.0 + 35.0 * v_idx + 15.0 * m_idx
            for seq_idx in range(n_weeks):
                year = 2013 + (seq_idx // 52)
                wk = (seq_idx % 52) + 1
                seasonality = "Maha Season" if (wk <= 13 or wk >= 35) else "Yala Season"
                price = (
                    base
                    + 0.12 * seq_idx
                    + 16.0 * np.sin(2.0 * np.pi * (wk - 1) / 52.0)
                    + 4.5 * np.cos(0.5 * seq_idx + v_idx - m_idx)
                )
                if perturb_post_train_from is not None and seq_idx >= perturb_post_train_from:
                    price += 1200.0 + 9.0 * (seq_idx - perturb_post_train_from)
                if perturb_eval_from is not None and seq_idx >= perturb_eval_from:
                    price += 4500.0 + 20.0 * (seq_idx - perturb_eval_from)
                rows.append(
                    {
                        "year": year,
                        "week_number": wk,
                        "year_week": f"{year}-W{wk:02d}",
                        "week_start_date": f"{year}-01-07",
                        "seasonality": seasonality,
                        "vegetable_type": veg,
                        "retail_market": mkt,
                        "retail_price": round(float(price), 6),
                    }
                )
    return pd.DataFrame(rows)


def _build_synthetic_e5_setup(
    tmp_path: Path,
    panel_df: pd.DataFrame,
    *,
    tag: str = "a",
) -> tuple[Path, Path, Path, dict[str, object]]:
    panel_csv = tmp_path / f"panel_{tag}.csv"
    panel_df.to_csv(panel_csv, index=False)

    e1_cfg = {
        "experiment_id": "e1_e5_test",
        "primary_target": "retail_price",
        "evaluate_secondary_target": False,
        "random_seed": 42,
        "split_approved": False,
        "split_status": "PROPOSED",
        "mase_scaling_lag": 1,
        "temporal_design": {
            "weeks_per_year": 52,
            "seasonal_period": 52,
            "train_start_seq_idx": 0,
            "train_end_seq_idx": 259,
            "calibration_start_seq_idx": 260,
            "calibration_end_seq_idx": 311,
            "test_start_seq_idx": 312,
            "test_end_seq_idx": 363,
            "horizon": 1,
            "origin_step": 1,
            "evaluation_mode": "fixed_fit_one_step_rolling_inputs",
            "dev_validation_folds": 26,
        },
        "models": {
            "pooled_lgbm": {
                "enabled": True,
                "include_entity_features": False,
                "lags": [1, 2, 4, 13, 52],
                "rolling_windows": [4, 13],
                "n_jobs": 1,
                "candidate_params": [
                    {
                        "n_estimators": 20,
                        "learning_rate": 0.05,
                        "num_leaves": 7,
                        "min_child_samples": 5,
                        "subsample": 0.8,
                        "colsample_bytree": 0.8,
                    }
                ],
            }
        },
    }
    e1_dir = tmp_path / f"e1_{tag}"
    _, e1_paths = run_e1_baseline_pipeline(
        config=e1_cfg,
        input_csv=panel_csv,
        output_dir=e1_dir,
        n_jobs=1,
        allow_proposed_split=True,
    )

    e5_cfg = {
        "experiment_id": "e5_test",
        "nominal_coverage": 0.90,
        "alpha": 0.10,
        "alpha_init": 0.10,
        "split_approved": False,
        "split_status": "PROPOSED",
        "primary_base_model": "pooled_lgbm",
        "evaluate_all_models": False,
        "calibration_budget": 52,
        "calibration_selection_mode": "latest_chronological",
        "negative_bound_policy": "preserve_and_count",
        "gamma_selection_scope": "global_pooled_dev",
        "alpha_state_scope": "per_series",
        "development_gamma_selection": {
            "target_column": "retail_price",
            "weeks_per_year": 52,
            "horizon": 1,
            "origin_step": 1,
            "mase_scaling_lag": 1,
            "random_seed": 42,
            "train_start_seq_idx": 0,
            "train_end_seq_idx": 155,
            "inner_dev_validation_folds": 26,
            "calibration_start_seq_idx": 156,
            "calibration_end_seq_idx": 207,
            "validation_start_seq_idx": 208,
            "validation_end_seq_idx": 259,
            "candidate_gammas": [0.005, 0.01, 0.02, 0.05],
            "lgbm_config": {
                "include_entity_features": False,
                "lags": [1, 2, 4, 13, 52],
                "rolling_windows": [4, 13],
                "n_jobs": 1,
                "candidate_params": [
                    {
                        "n_estimators": 20,
                        "learning_rate": 0.05,
                        "num_leaves": 7,
                        "min_child_samples": 5,
                        "subsample": 0.8,
                        "colsample_bytree": 0.8,
                    },
                    {
                        "n_estimators": 30,
                        "learning_rate": 0.05,
                        "num_leaves": 15,
                        "min_child_samples": 5,
                        "subsample": 0.8,
                        "colsample_bytree": 0.8,
                    },
                ],
            },
        },
        "regime_config": {
            "target_column": "retail_price",
            "weeks_per_year": 52,
            "window_returns": 13,
            "ddof": 1,
            "train_start_seq_idx": 0,
            "train_end_seq_idx": 259,
            "include_exploratory_intersections": True,
        },
    }
    return panel_csv, e1_paths["forecast_predictions_csv"], e1_paths["run_metadata_json"], e5_cfg


def test_e5_config_chronological_separation_and_overlap_rejection(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    real_cfg = load_adaptive_conformal_config(repo_root / "configs" / "e5_adaptive_conformal.yaml")
    dev_b = real_cfg["development_gamma_selection"]
    assert (dev_b["train_start_seq_idx"], dev_b["train_end_seq_idx"]) == (0, 155)
    assert (dev_b["calibration_start_seq_idx"], dev_b["calibration_end_seq_idx"]) == (156, 207)
    assert (dev_b["validation_start_seq_idx"], dev_b["validation_end_seq_idx"]) == (208, 259)
    assert real_cfg["split_approved"] is False

    # Overlapping calibration & validation windows must raise UncertaintyError
    bad_cfg_path = tmp_path / "overlap.yaml"
    bad_cfg_path.write_text(
        "\n".join(
            [
                "development_gamma_selection:",
                "  train_start_seq_idx: 0",
                "  train_end_seq_idx: 155",
                "  calibration_start_seq_idx: 156",
                "  calibration_end_seq_idx: 208",
                "  validation_start_seq_idx: 208",
                "  validation_end_seq_idx: 259",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(UncertaintyError, match="chronological blocks"):
        load_adaptive_conformal_config(bad_cfg_path)


def test_e5_hyperparam_and_gamma_leakage_invariance_reproducibility_and_matched_keys(
    tmp_path: Path,
) -> None:
    df_base = _make_synthetic_panel_e5(364)
    df_pert_eval = _make_synthetic_panel_e5(364, perturb_eval_from=260)
    df_pert_post_tr = _make_synthetic_panel_e5(364, perturb_post_train_from=156)

    p_base, pred_base, meta_base, cfg = _build_synthetic_e5_setup(tmp_path, df_base, tag="base")
    p_eval, pred_eval, meta_eval, _ = _build_synthetic_e5_setup(tmp_path, df_pert_eval, tag="eval")
    p_ptr, pred_ptr, meta_ptr, _ = _build_synthetic_e5_setup(tmp_path, df_pert_post_tr, tag="ptr")

    _, _, paths_1 = run_adaptive_conformal_evaluation(
        predictions_csv=pred_base,
        config=cfg,
        panel_csv=p_base,
        source_metadata_json=meta_base,
        output_dir=tmp_path / "e5_run_1",
        allow_proposed_split=True,
    )
    _, _, paths_2 = run_adaptive_conformal_evaluation(
        predictions_csv=pred_base,
        config=cfg,
        panel_csv=p_base,
        source_metadata_json=meta_base,
        output_dir=tmp_path / "e5_run_2",
        allow_proposed_split=True,
    )
    _, _, paths_pert_eval = run_adaptive_conformal_evaluation(
        predictions_csv=pred_eval,
        config=cfg,
        panel_csv=p_eval,
        source_metadata_json=meta_eval,
        output_dir=tmp_path / "e5_pert_eval",
        allow_proposed_split=True,
    )
    _, _, paths_pert_ptr = run_adaptive_conformal_evaluation(
        predictions_csv=pred_ptr,
        config=cfg,
        panel_csv=p_ptr,
        source_metadata_json=meta_ptr,
        output_dir=tmp_path / "e5_pert_ptr",
        allow_proposed_split=True,
    )

    # 1. Verify all 13 outputs created & non-empty
    assert len(paths_1) == 13
    for p in paths_1.values():
        assert p.is_file() and p.stat().st_size > 0

    # 2. Verify exact determinism across repeated runs
    for csv_key in (
        "gamma_selection_results_csv",
        "development_calibration_residuals_csv",
        "development_gamma_validation_csv",
        "static_prediction_intervals_csv",
        "adaptive_prediction_intervals_csv",
        "comparative_overall_metrics_csv",
        "comparative_regime_metrics_csv",
        "adaptive_state_traces_csv",
    ):
        assert compute_sha256(paths_1[csv_key]) == compute_sha256(paths_2[csv_key])

    # 3. Perturbing 260..363 produces bit-identical dev gamma selection, dev calibration pool, and dev validation
    for dev_key in (
        "gamma_selection_results_csv",
        "development_calibration_residuals_csv",
        "development_gamma_validation_csv",
    ):
        assert compute_sha256(paths_1[dev_key]) == compute_sha256(paths_pert_eval[dev_key])

    # 4. Perturbing >= 156 cannot alter inner LGBM selection or dev model fitted on 0..155
    m1 = json.loads(paths_1["run_metadata_json"].read_text(encoding="utf-8"))
    m_ptr = json.loads(paths_pert_ptr["run_metadata_json"].read_text(encoding="utf-8"))
    assert m1["development_gamma_selection_details"]["dev_lgbm_selection_table"] == (
        m_ptr["development_gamma_selection_details"]["dev_lgbm_selection_table"]
    )
    assert m1["development_gamma_selection_details"]["dev_fitted_metadata"] == (
        m_ptr["development_gamma_selection_details"]["dev_fitted_metadata"]
    )
    assert m1["split_approved"] is False
    assert m1["d08_governance_status"] == "PROPOSED / OPEN"
    assert m1["provenance_warnings"] == []

    # 5. Matched Static & Adaptive keys and independent per-series alpha states
    st_df = pd.read_csv(paths_1["static_prediction_intervals_csv"], float_precision="round_trip")
    ad_df = pd.read_csv(paths_1["adaptive_prediction_intervals_csv"], float_precision="round_trip")
    keys = ["model", "vegetable_type", "retail_market", "origin_seq_idx", "target_seq_idx"]
    assert st_df[keys].equals(ad_df[keys])
    assert np.allclose(st_df["predicted"], ad_df["predicted"], atol=0.0, rtol=0.0)
    assert np.allclose(st_df["actual"], ad_df["actual"], atol=0.0, rtol=0.0)

    # Confirm different series follow independent alpha trajectories when their coverage histories differ
    alpha_by_series = {
        (v, m): g["alpha_after_update"].tolist()
        for (v, m), g in ad_df.groupby(["vegetable_type", "retail_market"], sort=True)
    }
    assert len(alpha_by_series) == 4
    assert len({tuple(vals) for vals in alpha_by_series.values()}) > 1


def test_e5_exclusions_provenance_rejection_and_isolated_cli(tmp_path: Path) -> None:
    df = _make_synthetic_panel_e5(364)
    p_csv, pred_csv, meta_json, cfg = _build_synthetic_e5_setup(tmp_path, df, tag="excl")

    # Tampered E1 forecast CSV SHA-256 rejected cleanly
    bad_preds = tmp_path / "tampered_preds.csv"
    bad_preds.write_text(pred_csv.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(UncertaintyError, match="SHA-256 mismatch"):
        run_adaptive_conformal_evaluation(
            predictions_csv=bad_preds,
            config=cfg,
            panel_csv=p_csv,
            source_metadata_json=meta_json,
            output_dir=tmp_path / "bad_sha",
            allow_proposed_split=True,
        )

    # Missing split approval without opt-in rejected cleanly
    with pytest.raises(UncertaintyError, match="split_approved=false"):
        run_adaptive_conformal_evaluation(
            predictions_csv=pred_csv,
            config=cfg,
            panel_csv=p_csv,
            source_metadata_json=meta_json,
            output_dir=tmp_path / "bad_gate",
            allow_proposed_split=False,
        )

    # Inject 1 failed calibration week on (TOMATOES, Colombo) -> series must be cleanly excluded
    # from BOTH Static and Adaptive while keeping the other 3 series valid!
    pred_df = pd.read_csv(pred_csv, float_precision="round_trip")
    drop_mask = (
        (pred_df["evaluation_split"] == "calibration")
        & (pred_df["vegetable_type"] == "TOMATOES")
        & (pred_df["retail_market"] == "Colombo")
        & (pred_df["target_seq_idx"] == 265)
    )
    pred_df.loc[drop_mask, ["status", "included_in_common_eval"]] = ["failed", False]
    pred_df.loc[drop_mask, "predicted"] = np.nan
    pred_miss_csv = tmp_path / "preds_missing.csv"
    pred_df.to_csv(pred_miss_csv, index=False)

    # Update temp source metadata with missing CSV hash so provenance check passes cleanly
    meta_dict = json.loads(meta_json.read_text(encoding="utf-8"))
    meta_dict["output_files_sha256"]["forecast_predictions_csv"] = compute_sha256(pred_miss_csv)
    meta_miss_json = tmp_path / "meta_miss.json"
    meta_miss_json.write_text(json.dumps(meta_dict), encoding="utf-8")

    ov_m, _, paths_m = run_adaptive_conformal_evaluation(
        predictions_csv=pred_miss_csv,
        config=cfg,
        panel_csv=p_csv,
        source_metadata_json=meta_miss_json,
        output_dir=tmp_path / "e5_missing_out",
        allow_proposed_split=True,
    )
    assert int(ov_m.loc[0, "num_series"]) == 3
    assert int(ov_m.loc[0, "num_forecasts"]) == 3 * 52
    excl = json.loads(paths_m["exclusions_json"].read_text(encoding="utf-8"))
    assert len(excl["evaluation_calibration_exclusions"]) == 1
    assert excl["evaluation_calibration_exclusions"][0]["vegetable_type"] == "TOMATOES"
    assert excl["evaluation_calibration_exclusions"][0]["retail_market"] == "Colombo"

    # CLI execution from isolated working directory
    import yaml

    cfg_yaml = tmp_path / "e5_cli.yaml"
    cfg_yaml.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    repo_root = Path(__file__).resolve().parents[1]
    clean_env = dict(os.environ)
    clean_env.pop("PYTHONPATH", None)
    proc = subprocess.run(
        [
            sys.executable,
            str(repo_root / "experiments" / "run_adaptive_conformal.py"),
            "--config",
            str(cfg_yaml),
            "--predictions-csv",
            str(pred_csv),
            "--panel-csv",
            str(p_csv),
            "--source-metadata",
            str(meta_json),
            "--output-dir",
            str(tmp_path / "e5_cli_out"),
            "--allow-proposed-split",
        ],
        cwd=tmp_path,
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "AgriPrice-UQ E5 Static vs Adaptive Conformal Summary" in proc.stdout
