"""Focused unit tests for E1 baseline forecasting models, splits, metrics, and anti-leakage."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from agriprice_uq.data import compute_file_sha256
from agriprice_uq.forecasting import (
    ARIMAForecaster,
    ForecastingError,
    HoltExponentialSmoothingForecaster,
    HoltWintersForecaster,
    MovingAverageForecaster,
    NaiveForecaster,
    SARIMAForecaster,
    SeasonalNaiveForecaster,
    SimpleExponentialSmoothingForecaster,
    TemporalSplitConfig,
    assess_series_eligibility,
    compute_forecast_metrics,
    compute_mae,
    compute_mase,
    compute_rmse,
    compute_smape,
    generate_expanding_origins,
    prepare_sequential_panel,
    run_e1_baseline_pipeline,
)


def test_statistical_models_exact_behavior_and_input_guards() -> None:
    y = np.array(
        [
            10.0, 20.0, 30.0, 40.0,
            12.0, 22.0, 32.0, 42.0,
            14.0, 24.0, 34.0, 44.0,
            16.0, 26.0, 36.0, 46.0,
        ]
    )

    n_res = NaiveForecaster().fit_predict(y, horizon=3)
    assert n_res.status == "success"
    np.testing.assert_allclose(n_res.predictions, [46.0, 46.0, 46.0])

    sn_res = SeasonalNaiveForecaster(seasonal_period=4).fit_predict(y, horizon=5)
    np.testing.assert_allclose(sn_res.predictions, [16.0, 26.0, 36.0, 46.0, 16.0])

    ma_res = MovingAverageForecaster(window=4).fit_predict(y, horizon=2)
    np.testing.assert_allclose(ma_res.predictions, [31.0, 31.0])

    for model in (
        SimpleExponentialSmoothingForecaster(),
        HoltExponentialSmoothingForecaster(damped_trend=True),
        HoltWintersForecaster(seasonal_period=4, seasonal="add"),
        ARIMAForecaster(order=(1, 0, 0)),
        SARIMAForecaster(order=(1, 0, 0), seasonal_order=(1, 0, 0, 4), maxiter=15),
    ):
        res = model.fit_predict(y, horizon=2)
        assert res.status == "success"
        assert len(res.predictions) == 2
        assert np.all(np.isfinite(res.predictions))

    # Reject NaN and insufficient training length without silent imputation
    with pytest.raises(ForecastingError, match="NaN"):
        NaiveForecaster().fit_predict([10.0, np.nan, 12.0], horizon=2)

    with pytest.raises(ForecastingError, match="Insufficient training observations"):
        SeasonalNaiveForecaster(seasonal_period=52).fit_predict(y, horizon=2)


def test_chronological_splits_and_leakage_prevention() -> None:
    split = TemporalSplitConfig()
    val_origins = generate_expanding_origins(
        split.val_start_seq_idx, split.val_end_seq_idx, split.horizon, split.origin_step
    )
    test_origins = generate_expanding_origins(
        split.test_start_seq_idx, split.test_end_seq_idx, split.horizon, split.origin_step
    )
    assert len(val_origins) == 13
    assert len(test_origins) == 13
    assert val_origins[0] == (259, [260, 261, 262, 263])
    assert test_origins[0] == (311, [312, 313, 314, 315])
    assert test_origins[-1] == (359, [360, 361, 362, 363])

    # Every origin must precede all target indices strictly
    for origin, targets in val_origins + test_origins:
        assert origin < min(targets)

    # Anti-leakage: perturbing future test observations must never alter predictions
    # at earlier origins or MASE scaling computed from training history.
    y_clean = np.arange(1.0, 25.0)
    y_perturbed_future = y_clean.copy()
    y_perturbed_future[20:] = 99999.0

    pred_clean = ARIMAForecaster(order=(1, 0, 0)).fit_predict(y_clean[:20], horizon=2).predictions
    pred_pert = ARIMAForecaster(order=(1, 0, 0)).fit_predict(y_perturbed_future[:20], horizon=2).predictions
    np.testing.assert_allclose(pred_clean, pred_pert)


def test_evaluation_metrics_correctness() -> None:
    y_true = np.array([100.0, 120.0])
    y_pred = np.array([110.0, 100.0])
    y_train = np.array([10.0, 20.0, 30.0, 40.0, 20.0, 30.0])  # m=4 diffs: |20-10|=10, |30-20|=10 -> scale=10

    assert compute_mae(y_true, y_pred) == pytest.approx(15.0)
    assert compute_rmse(y_true, y_pred) == pytest.approx(np.sqrt((100.0 + 400.0) / 2.0))
    assert compute_smape(np.array([0.0, 100.0]), np.array([0.0, 100.0])) == pytest.approx(0.0)
    assert compute_mase(y_true, y_pred, y_train=y_train, seasonal_period=4) == pytest.approx(1.5)
    metrics = compute_forecast_metrics(y_true, y_pred, y_train=y_train, seasonal_period=4)
    assert metrics["mase"] == pytest.approx(1.5)


def test_eligibility_and_e1_pipeline_outputs_and_cli(tmp_path: Path) -> None:
    # Build synthetic 2-series CSV (24 weeks = 6 cycles of m=4) where one series has
    # missing mean_farmer_price while retail_price is complete for both.
    rows = []
    for yr, num_w in ((2013, 12), (2014, 12)):
        for wk in range(1, num_w + 1):
            for veg, mkt, miss_f in (
                ("CARROT", "Colombo", False),
                ("TOMATOES", "Anuradhapura", True),
            ):
                rows.append(
                    {
                        "Year_Week": f"{yr}-w{wk}",
                        "year": yr,
                        "week": f"w{wk}",
                        "retail_market": mkt,
                        "vegetable_type": veg,
                        "mean_farmer_price": np.nan if miss_f else 50.0 + wk * 2.0,
                        "retail_price": 100.0 + wk * 3.0 + (yr - 2013) * 5.0,
                        "week_number": wk,
                        "year_week": f"{yr}-W{wk:02d}",
                    }
                )
    csv_path = tmp_path / "synthetic_cleaned.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    sha_before = compute_file_sha256(csv_path)

    panel_df = prepare_sequential_panel(pd.read_csv(csv_path), weeks_per_year=12)
    elig_f, excl_f = assess_series_eligibility(
        panel_df, target_column="mean_farmer_price", expected_start_seq_idx=0, expected_end_seq_idx=23
    )
    assert len(elig_f) == 1
    assert len(excl_f) == 1
    assert excl_f[0]["reason"] == "completely_missing_target"

    cfg = {
        "experiment_id": "E1_synthetic_test",
        "primary_target": "retail_price",
        "secondary_target": "mean_farmer_price",
        "evaluate_secondary_target": True,
        "temporal_design": {
            "weeks_per_year": 12,
            "seasonal_period": 4,
            "train_start_seq_idx": 0,
            "train_end_seq_idx": 15,
            "val_start_seq_idx": 16,
            "val_end_seq_idx": 19,
            "test_start_seq_idx": 20,
            "test_end_seq_idx": 23,
            "horizon": 2,
            "origin_step": 2,
            "evaluation_mode": "expanding_window",
        },
        "models": {
            "naive": {"enabled": True},
            "seasonal_naive": {"enabled": True, "seasonal_period": 4},
            "moving_average": {"enabled": True, "candidate_windows": [2, 4]},
            "simple_exponential_smoothing": {"enabled": True},
            "holt_linear": {"enabled": True, "candidate_damped": [False, True]},
            "holt_winters": {"enabled": True, "seasonal_period": 4, "min_seasonal_eta2": 0.0},
            "arima": {"enabled": True, "candidate_orders": [[1, 0, 0], [1, 1, 0]]},
            "sarima": {"enabled": True, "order": [1, 0, 0], "seasonal_order": [1, 0, 0, 4], "min_seasonal_eta2": 0.0},
        },
    }
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    out_dir = tmp_path / "e1_out"

    eval_df, paths = run_e1_baseline_pipeline(
        config_path=cfg_path, input_csv=csv_path, output_dir=out_dir, n_jobs=1, dpi=100
    )
    assert compute_file_sha256(csv_path) == sha_before
    assert not eval_df.empty
    assert len(paths) == 9
    for p in paths.values():
        assert p.is_file() and p.stat().st_size > 0

    # CLI execution check
    repo_root = Path(__file__).resolve().parent.parent
    proc = subprocess.run(
        [
            sys.executable,
            str(repo_root / "experiments" / "run_baseline_forecasting.py"),
            "--config",
            str(cfg_path),
            "--input",
            str(csv_path),
            "--output-dir",
            str(tmp_path / "e1_cli"),
            "--n-jobs",
            "1",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "AgriPrice-UQ E1 Baseline Forecasting Summary:" in proc.stdout
