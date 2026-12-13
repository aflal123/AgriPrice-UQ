"""Regression tests for P0.1: booster persistence, training boundaries, D-03, and D-06."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from agriprice_uq.forecasting.base import ForecastingError
from agriprice_uq.forecasting.entity_feature_sensitivity import run_dev_entity_feature_sensitivity
from agriprice_uq.forecasting.pipeline import run_e1_baseline_pipeline
from agriprice_uq.forecasting.pooled_lgbm import (
    PooledLightGBMForecaster,
    verify_booster_predictions_match,
)
from agriprice_uq.uncertainty.conformal_lower_bound_sensitivity import run_lower_bound_sensitivity
from agriprice_uq.uncertainty.static_conformal import UncertaintyError


def _make_synthetic_panel_df(
    n_weeks: int = 364,
    *,
    perturb_after: int | None = None,
    perturb_before: int | None = None,
) -> pd.DataFrame:
    """Create a deterministic multi-series weekly panel CSV DataFrame."""
    rows: list[dict[str, object]] = []
    vegs = ("TOMATOES", "CARROT")
    mkts = ("Colombo", "Kandy")
    for v_idx, veg in enumerate(vegs):
        for m_idx, mkt in enumerate(mkts):
            base_price = 100.0 + 30.0 * v_idx + 12.0 * m_idx
            for seq_idx in range(n_weeks):
                year = 2013 + (seq_idx // 52)
                wk = (seq_idx % 52) + 1
                seasonality = "Maha Season" if (wk <= 13 or wk >= 35) else "Yala Season"
                price = (
                    base_price
                    + 0.15 * seq_idx
                    + 18.0 * np.sin(2.0 * np.pi * (wk - 1) / 52.0)
                    + 3.0 * np.cos(0.4 * seq_idx + v_idx)
                )
                if perturb_after is not None and seq_idx >= perturb_after:
                    price += 5000.0 + 25.0 * (seq_idx - perturb_after)
                if perturb_before is not None and seq_idx < perturb_before:
                    price += 7000.0 + 17.0 * seq_idx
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


def _df_to_series_records(df: pd.DataFrame) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for (veg, mkt), grp in df.groupby(["vegetable_type", "retail_market"], sort=True):
        grp_s = grp.sort_values(["year", "week_number"], kind="mergesort")
        records.append(
            {
                "vegetable_type": str(veg),
                "retail_market": str(mkt),
                "y": grp_s["retail_price"].to_numpy(dtype=np.float64),
                "week_numbers": grp_s["week_number"].to_numpy(dtype=np.int64),
                "year_weeks": grp_s["year_week"].astype(str).tolist(),
            }
        )
    return records


def test_booster_persistence_feature_order_sha256_tamper_and_roundtrip_1e10(tmp_path: Path) -> None:
    df = _make_synthetic_panel_df(n_weeks=180)
    records = _df_to_series_records(df)

    forecaster = PooledLightGBMForecaster(
        lags=(1, 2, 4, 13, 52),
        rolling_windows=(4, 13),
        include_entity_features=False,
        random_seed=42,
        n_jobs=1,
        lgbm_params={"n_estimators": 25, "num_leaves": 7, "min_child_samples": 5},
    )
    forecaster.fit_pooled(records, train_end_seq_idx=139, train_start_seq_idx=0)

    pred_rows = []
    for rec in records:
        for origin in range(140, 179):
            t = origin + 1
            pred = forecaster.predict_one_step(
                y_history=rec["y"][: origin + 1],
                target_week_number=int(rec["week_numbers"][t]),
            )
            pred_rows.append(
                {
                    "model": "pooled_lgbm",
                    "status": "success",
                    "vegetable_type": rec["vegetable_type"],
                    "retail_market": rec["retail_market"],
                    "origin_seq_idx": origin,
                    "target_seq_idx": t,
                    "predicted": pred,
                }
            )
    preds_df = pd.DataFrame(pred_rows)

    m_path = tmp_path / "booster.txt"
    meta_path = tmp_path / "booster_meta.json"
    info = forecaster.save_artifact(m_path, meta_path)
    assert info["feature_columns"] == forecaster.fitted_metadata["feature_columns"]
    assert m_path.is_file() and meta_path.is_file()

    reloaded = PooledLightGBMForecaster.load_artifact(m_path, meta_path, verify_sha256=True)
    rt = verify_booster_predictions_match(reloaded, records, preds_df, tolerance=1e-10)
    assert rt["verified"] is True
    assert rt["max_abs_diff"] <= 1e-10
    assert rt["num_predictions_verified"] == len(preds_df)

    # Feature-column order tamper must fail cleanly
    meta_bad_feat = tmp_path / "bad_feat_meta.json"
    meta_dict = json.loads(meta_path.read_text(encoding="utf-8"))
    meta_dict["feature_columns"] = list(reversed(meta_dict["feature_columns"]))
    meta_bad_feat.write_text(json.dumps(meta_dict), encoding="utf-8")
    with pytest.raises(ForecastingError, match="feature ordering mismatch"):
        PooledLightGBMForecaster.load_artifact(m_path, meta_bad_feat, verify_sha256=True)

    # SHA-256 tamper must fail cleanly
    m_path.write_text(m_path.read_text(encoding="utf-8") + "\n# tampered\n", encoding="utf-8")
    with pytest.raises(ForecastingError, match="SHA-256 mismatch"):
        PooledLightGBMForecaster.load_artifact(m_path, meta_path, verify_sha256=True)


def test_build_training_table_start_idx_boundaries_warmup_and_zero_leakage() -> None:
    df_base = _make_synthetic_panel_df(n_weeks=180)
    df_pert_before = _make_synthetic_panel_df(n_weeks=180, perturb_before=20)
    df_pert_after = _make_synthetic_panel_df(n_weeks=180, perturb_after=140)
    rec_base = _df_to_series_records(df_base)
    rec_pert_before = _df_to_series_records(df_pert_before)
    rec_pert_after = _df_to_series_records(df_pert_after)

    spec_kwargs = dict(
        lags=(1, 2, 4, 13),
        rolling_windows=(4,),
        include_entity_features=False,
        random_seed=42,
        n_jobs=1,
        lgbm_params={"n_estimators": 20, "num_leaves": 7, "min_child_samples": 5},
    )
    f0 = PooledLightGBMForecaster(**spec_kwargs)
    X0, y0, m0 = f0.build_training_table(rec_base, max_target_seq_idx=120, train_start_seq_idx=0)
    # 121 nominal weeks [0..120], 13 warm-up [0..12], targets [13..120] => 108/series
    assert f0.fitted_metadata["training_boundary"]["nominal_history_length"] == 121
    assert f0.fitted_metadata["training_boundary"]["effective_supervised_targets_per_series"] == 108
    assert len(X0) == 4 * 108
    assert int(m0["target_seq_idx"].min()) == 13
    assert int(m0["target_seq_idx"].max()) == 120

    # Strict window start=20, allow_pre_window_warmup=False:
    # Perturbing [0..19] and [140..179] must produce bit-identical design matrices & targets
    f1 = PooledLightGBMForecaster(**spec_kwargs)
    f2 = PooledLightGBMForecaster(**spec_kwargs)
    f3 = PooledLightGBMForecaster(**spec_kwargs)
    X1, y1, m1 = f1.build_training_table(
        rec_base, max_target_seq_idx=139, train_start_seq_idx=20, allow_pre_window_warmup=False
    )
    X2, y2, _ = f2.build_training_table(
        rec_pert_before, max_target_seq_idx=139, train_start_seq_idx=20, allow_pre_window_warmup=False
    )
    X3, y3, _ = f3.build_training_table(
        rec_pert_after, max_target_seq_idx=139, train_start_seq_idx=20, allow_pre_window_warmup=False
    )
    pd.testing.assert_frame_equal(X1, X2)
    pd.testing.assert_frame_equal(X1, X3)
    np.testing.assert_array_equal(y1, y2)
    np.testing.assert_array_equal(y1, y3)
    assert f1.fitted_metadata["training_boundary"]["nominal_history_length"] == 120
    assert f1.fitted_metadata["training_boundary"]["effective_supervised_targets_per_series"] == 107
    assert int(m1["target_seq_idx"].min()) == 33
    assert int(m1["origin_seq_idx"].min()) == 32

    # allow_pre_window_warmup=True uses pre-start [7..19] for warm-up -> supervised targets [20..139] (120/series)
    fw = PooledLightGBMForecaster(**spec_kwargs)
    Xw, yw, mw = fw.build_training_table(
        rec_base, max_target_seq_idx=139, train_start_seq_idx=20, allow_pre_window_warmup=True
    )
    assert fw.fitted_metadata["training_boundary"]["nominal_history_length"] == 120
    assert fw.fitted_metadata["training_boundary"]["effective_supervised_targets_per_series"] == 120
    assert int(mw["target_seq_idx"].min()) == 20
    assert len(Xw) == 4 * 120 and len(yw) == 4 * 120

    # Invalid boundaries rejected strictly (bool, float, negative, inverted, too short)
    for bad_start, bad_end, pat in (
        (True, 100, "strict integer"),
        (1.0, 100, "strict integer"),
        (-1, 100, ">= 0"),
        (101, 100, "must be <= max_target_seq_idx"),
        (100, 110, "insufficient for min_history_length"),
    ):
        with pytest.raises(ForecastingError, match=pat):
            f0.build_training_table(rec_base, max_target_seq_idx=bad_end, train_start_seq_idx=bad_start)


def test_dev_entity_feature_sensitivity_zero_future_leakage_and_cli(tmp_path: Path) -> None:
    df_base = _make_synthetic_panel_df(n_weeks=160)
    df_future_pert = _make_synthetic_panel_df(n_weeks=160, perturb_after=100)
    csv_a = tmp_path / "clean_a.csv"
    csv_b = tmp_path / "clean_b.csv"
    df_base.to_csv(csv_a, index=False)
    df_future_pert.to_csv(csv_b, index=False)

    cfg_path = tmp_path / "dev_entity_cfg.yaml"
    cfg_path.write_text(
        "\n".join(
            [
                "experiment_id: dev_entity_test",
                "primary_target: retail_price",
                "random_seed: 42",
                "split_approved: false",
                "mase_scaling_lag: 1",
                "weeks_per_year: 52",
                "horizon: 1",
                "origin_step: 1",
                "train_start_seq_idx: 0",
                "train_end_seq_idx: 99",
                "dev_validation_folds: 10",
                "conditions: [false, true]",
                "lags: [1, 2, 4, 13, 52]",
                "rolling_windows: [4, 13]",
                "n_jobs: 1",
                "candidate_params:",
                "  - n_estimators: 25",
                "    learning_rate: 0.05",
                "    num_leaves: 7",
                "    min_child_samples: 5",
                "    subsample: 0.8",
                "    colsample_bytree: 0.8",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    out_a = tmp_path / "out_a"
    out_b = tmp_path / "out_b"
    overall_a, _ = run_dev_entity_feature_sensitivity(
        input_csv=csv_a, config_path=cfg_path, output_dir=out_a, allow_proposed_split=True
    )
    overall_b, _ = run_dev_entity_feature_sensitivity(
        input_csv=csv_b, config_path=cfg_path, output_dir=out_b, allow_proposed_split=True
    )
    # Perturbing >= 100 must yield identical dev sensitivity metrics (test_period_touched=False)
    pd.testing.assert_frame_equal(overall_a, overall_b)
    meta_a = json.loads((out_a / "run_metadata.json").read_text(encoding="utf-8"))
    assert meta_a["test_period_touched"] is False
    assert meta_a["max_seq_idx_accessed"] == 99
    assert meta_a["split_approved"] is False

    # CLI execution from outside repo root
    repo_root = Path(__file__).resolve().parents[1]
    clean_env = dict(os.environ)
    clean_env.pop("PYTHONPATH", None)
    proc = subprocess.run(
        [
            sys.executable,
            str(repo_root / "experiments" / "run_dev_entity_feature_sensitivity.py"),
            "--config",
            str(cfg_path),
            "--input",
            str(csv_a),
            "--output-dir",
            str(tmp_path / "cli_es"),
            "--allow-proposed-split",
        ],
        cwd=tmp_path,
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "Development-Only Entity Feature Sensitivity" in proc.stdout


def test_lower_bound_sensitivity_invariant_controls_and_cli(tmp_path: Path) -> None:
    # Build tiny synthetic panel + E1 run so D-06 executes end-to-end with verified provenance
    df = _make_synthetic_panel_df(n_weeks=180)
    # Force low prices in late window so raw symmetric lower bounds go negative while actuals >= 0
    df.loc[(df["year"] == 2015) & (df["week_number"] > 35), "retail_price"] = 10.0
    panel_csv = tmp_path / "panel.csv"
    df.to_csv(panel_csv, index=False)

    e1_cfg = {
        "experiment_id": "e1_lb_test",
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
            "train_end_seq_idx": 115,
            "calibration_start_seq_idx": 116,
            "calibration_end_seq_idx": 141,
            "test_start_seq_idx": 142,
            "test_end_seq_idx": 179,
            "horizon": 1,
            "origin_step": 1,
            "evaluation_mode": "fixed_fit_one_step_rolling_inputs",
            "dev_validation_folds": 8,
        },
        "models": {
            "naive": {"enabled": True},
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
                    }
                ],
            },
        },
    }
    e1_out = tmp_path / "e1_run"
    _, e1_paths = run_e1_baseline_pipeline(
        config=e1_cfg,
        input_csv=panel_csv,
        output_dir=e1_out,
        n_jobs=1,
        allow_proposed_split=True,
    )
    e1_meta = json.loads(e1_paths["run_metadata_json"].read_text(encoding="utf-8"))
    assert "pooled_lgbm_model_txt" in e1_meta["output_files_sha256"]
    assert e1_meta["model_artifacts"]["pooled_lgbm"]["roundtrip_verification"]["verified"] is True

    lb_cfg_path = tmp_path / "lb_cfg.yaml"
    lb_cfg_path.write_text(
        "\n".join(
            [
                "experiment_id: lower_bound_test",
                "nominal_coverage: 0.90",
                "alpha: 0.10",
                "calibration_budget: 26",
                "calibration_selection_mode: latest_chronological",
                "primary_base_model: pooled_lgbm",
                "evaluate_all_models: true",
                "policies: [preserve_and_count, zero_clipped]",
                "regime_config:",
                "  target_column: retail_price",
                "  weeks_per_year: 52",
                "  window_returns: 13",
                "  ddof: 1",
                "  train_start_seq_idx: 0",
                "  train_end_seq_idx: 115",
                "  include_exploratory_intersections: false",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    overall_df, _, lb_paths = run_lower_bound_sensitivity(
        predictions_csv=e1_paths["forecast_predictions_csv"],
        config_path=lb_cfg_path,
        panel_csv=panel_csv,
        source_metadata_json=e1_paths["run_metadata_json"],
        output_dir=tmp_path / "lb_out",
        allow_proposed_split=True,
    )
    assert len(overall_df) == 2
    assert (overall_df["delta_mean_interval_width"] <= 0.0).all()
    assert (overall_df["delta_mean_interval_score"] <= 0.0).all()
    lb_meta = json.loads(lb_paths["run_metadata_json"].read_text(encoding="utf-8"))
    assert lb_meta["provenance_warnings"] == []
    assert lb_meta["default_proposed_policy_unchanged"] == "preserve_and_count"
    assert lb_meta["split_approved"] is False

    # Rejected if policies ordering is invalid
    bad_cfg_path = tmp_path / "bad_lb.yaml"
    bad_cfg_path.write_text("policies: [zero_clipped]\n", encoding="utf-8")
    with pytest.raises(UncertaintyError, match="D-06 requires"):
        run_lower_bound_sensitivity(
            predictions_csv=e1_paths["forecast_predictions_csv"],
            config_path=bad_cfg_path,
            panel_csv=panel_csv,
            source_metadata_json=e1_paths["run_metadata_json"],
            output_dir=tmp_path / "lb_bad",
            allow_proposed_split=True,
        )

    # CLI check
    repo_root = Path(__file__).resolve().parents[1]
    clean_env = dict(os.environ)
    clean_env.pop("PYTHONPATH", None)
    proc = subprocess.run(
        [
            sys.executable,
            str(repo_root / "experiments" / "run_conformal_lower_bound_sensitivity.py"),
            "--config",
            str(lb_cfg_path),
            "--predictions-csv",
            str(e1_paths["forecast_predictions_csv"]),
            "--panel-csv",
            str(panel_csv),
            "--source-metadata",
            str(e1_paths["run_metadata_json"]),
            "--output-dir",
            str(tmp_path / "lb_cli"),
            "--allow-proposed-split",
        ],
        cwd=tmp_path,
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "Lower-Bound Sensitivity Comparison (D-06" in proc.stdout
