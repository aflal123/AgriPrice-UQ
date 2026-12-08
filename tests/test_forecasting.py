"""Verification tests for E1 1-week-ahead point baselines, non-refit updates, metrics, and anti-leakage."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from statsmodels.tsa.holtwinters import Holt

from agriprice_uq.data import compute_file_sha256
from agriprice_uq.forecasting import (
    ARIMAForecaster,
    ForecastingError,
    HoltExponentialSmoothingForecaster,
    HoltWintersForecaster,
    NaiveForecaster,
    PooledFeatureSpec,
    PooledLightGBMForecaster,
    SeasonalNaiveForecaster,
    SimpleExponentialSmoothingForecaster,
    TemporalSplitConfig,
    assess_series_eligibility,
    build_split_manifest,
    compute_forecast_metrics,
    compute_mae,
    compute_mase,
    compute_pre_origin_feature_row,
    generate_dev_origins,
    generate_expanding_origins,
    prepare_sequential_panel,
    run_e1_baseline_pipeline,
)


def _make_synthetic_panel_csv(
    csv_path: Path,
    *,
    years: tuple[int, ...] = (2013, 2014, 2015, 2016, 2017, 2018),
    weeks_per_year: int = 12,
    miss_second_farmer: bool = False,
) -> Path:
    rng = np.random.default_rng(123)
    rows = []
    for yr in years:
        for wk in range(1, weeks_per_year + 1):
            t_idx = (yr - years[0]) * weeks_per_year + (wk - 1)
            seasonal = 15.0 * np.sin(2.0 * np.pi * wk / weeks_per_year)
            for veg, mkt, base, miss_f in (
                ("CARROT", "Colombo", 120.0, False),
                ("BEANS", "Kandy", 180.0, miss_second_farmer),
            ):
                noise = float(rng.normal(0.0, 1.5))
                retail = round(base + 0.4 * t_idx + seasonal + noise, 4)
                rows.append(
                    {
                        "Year_Week": f"{yr}-w{wk}",
                        "year": yr,
                        "week": f"w{wk}",
                        "retail_market": mkt,
                        "vegetable_type": veg,
                        "mean_farmer_price": np.nan if miss_f else round(retail * 0.6, 4),
                        "retail_price": retail,
                        "week_number": wk,
                        "year_week": f"{yr}-W{wk:02d}",
                    }
                )
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    return csv_path


def test_01_naive_baseline_exact_and_non_refit() -> None:
    model = NaiveForecaster().fit([10.0, 12.0, 15.0, 20.0])
    np.testing.assert_allclose(model.predict(1), [20.0])
    # Updating history advances origin prediction strictly to latest observed value
    np.testing.assert_allclose(
        model.predict_from_history([10.0, 12.0, 15.0, 20.0, 27.5], horizon=1),
        [27.5],
    )


def test_02_seasonal_naive_exact_52_week_lag_and_cycle() -> None:
    y = np.arange(100.0, 160.0)  # length 60; indices 0..59
    model = SeasonalNaiveForecaster(seasonal_period=52).fit(y[:55])
    # Predicting index 55 uses y[55 - 52] = y[3] = 103.0
    np.testing.assert_allclose(model.predict(1), [103.0])
    # Predicting index 58 from observed y[:58] uses y[58 - 52] = y[6] = 106.0
    np.testing.assert_allclose(model.predict_from_history(y[:58], horizon=1), [106.0])


def test_03_arima_and_ets_fixed_param_non_refit_state_updates() -> None:
    rng = np.random.default_rng(7)
    y = 100.0 + np.sin(np.arange(32) * 2.0 * np.pi / 4.0) * 8.0 + np.arange(32) * 0.5 + rng.normal(0.0, 1.0, 32)
    y_train = y[:24]
    y_hist = y[:28]

    arima = ARIMAForecaster(order=(1, 1, 0)).fit(y_train)
    params_before = arima._fit_result.params.copy()
    pred_arima = arima.predict_from_history(y_hist, horizon=1)
    assert pred_arima.shape == (1,) and np.all(np.isfinite(pred_arima))
    # Parameters must remain unchanged (no MLE refitting occurred)
    np.testing.assert_allclose(arima._fit_result.params, params_before)

    ses = SimpleExponentialSmoothingForecaster().fit(y_train)
    holt = HoltExponentialSmoothingForecaster(damped_trend=True).fit(y_train)
    hw = HoltWintersForecaster(seasonal_period=4, trend="add", seasonal="add", damped_trend=False).fit(y_train)

    # Verify Holt fixed-parameter state recursion matches statsmodels known-init exact math
    holt_ref = Holt(
        y_hist,
        damped_trend=True,
        initialization_method="known",
        initial_level=float(holt._fit_result.params["initial_level"]),
        initial_trend=float(holt._fit_result.params["initial_trend"]),
    ).fit(
        smoothing_level=float(holt._fit_result.params["smoothing_level"]),
        smoothing_trend=float(holt._fit_result.params["smoothing_trend"]),
        damping_trend=float(holt._fit_result.params["damping_trend"]),
        optimized=False,
    )
    np.testing.assert_allclose(holt.predict_from_history(y_hist, horizon=1), holt_ref.forecast(1), atol=1e-10)
    assert np.all(np.isfinite(ses.predict_from_history(y_hist, horizon=1)))
    assert np.all(np.isfinite(hw.predict_from_history(y_hist, horizon=1)))


def test_04_pooled_lightgbm_train_predict_and_entity_feature_toggle() -> None:
    rng = np.random.default_rng(11)
    recs = []
    for veg, mkt, offset in (("CARROT", "Colombo", 50.0), ("BEANS", "Kandy", 120.0)):
        t = np.arange(40, dtype=np.float64)
        y = offset + 1.5 * t + 6.0 * np.sin(2.0 * np.pi * t / 12.0) + rng.normal(0.0, 0.5, 40)
        recs.append(
            {
                "vegetable_type": veg,
                "retail_market": mkt,
                "y": y,
                "week_numbers": (t % 12).astype(np.int64) + 1,
            }
        )

    m_no_id = PooledLightGBMForecaster(
        lags=(1, 2, 4, 12),
        rolling_windows=(4, 12),
        weeks_per_year=12,
        include_entity_features=False,
        random_seed=42,
    ).fit_pooled(recs, train_end_seq_idx=35)
    assert "vegetable_code" not in m_no_id._feature_columns
    assert "market_code" not in m_no_id._feature_columns
    pred_no_id = m_no_id.predict_one_step(recs[0]["y"][:36], target_week_number=int(recs[0]["week_numbers"][36]))
    assert np.isfinite(pred_no_id)

    m_with_id = PooledLightGBMForecaster(
        lags=(1, 2, 4, 12),
        rolling_windows=(4, 12),
        weeks_per_year=12,
        include_entity_features=True,
        random_seed=42,
    ).fit_pooled(recs, train_end_seq_idx=35)
    assert "vegetable_code" in m_with_id._feature_columns
    assert "market_code" in m_with_id._feature_columns
    pred_with_id = m_with_id.predict_one_step(
        recs[0]["y"][:36],
        target_week_number=int(recs[0]["week_numbers"][36]),
        vegetable_type="CARROT",
        retail_market="Colombo",
    )
    assert np.isfinite(pred_with_id)


def test_05_06_07_exact_mae_mase_and_zero_denominator_handling() -> None:
    y_true = np.array([100.0, 120.0])
    y_pred = np.array([110.0, 100.0])
    # Hand-calculated MAE = (|100-110| + |120-100|) / 2 = (10 + 20) / 2 = 15.0
    assert compute_mae(y_true, y_pred) == pytest.approx(15.0)

    # Hand-calculated MASE with mase_lag=1:
    # y_train = [10, 15, 13, 18] -> diffs = |5|, |2|, |5| -> mean = 4.0 -> MASE = 15.0 / 4.0 = 3.75
    y_train_1 = np.array([10.0, 15.0, 13.0, 18.0])
    assert compute_mase(y_true, y_pred, y_train=y_train_1, mase_lag=1) == pytest.approx(3.75)

    # Hand-calculated MASE with mase_lag=4:
    # y_train = [10, 20, 30, 40, 20, 30] -> lag-4 diffs = |20-10|=10, |30-20|=10 -> mean=10 -> MASE=1.5
    y_train_4 = np.array([10.0, 20.0, 30.0, 40.0, 20.0, 30.0])
    assert compute_mase(y_true, y_pred, y_train=y_train_4, mase_lag=4) == pytest.approx(1.5)
    metrics = compute_forecast_metrics(y_true, y_pred, y_train=y_train_1, mase_lag=1)
    assert metrics["mae"] == pytest.approx(15.0)
    assert metrics["mase"] == pytest.approx(3.75)
    assert metrics["mase_scaling_lag"] == 1

    # Zero MASE denominator (constant training series) must return None cleanly, never crash/NaN
    y_const = np.full(10, 50.0)
    assert compute_mase(y_true, y_pred, y_train=y_const, mase_lag=1) is None
    assert compute_forecast_metrics(y_true, y_pred, y_train=y_const, mase_lag=1)["mase"] is None


def test_08_chronological_split_boundaries_and_approval_gate(tmp_path: Path) -> None:
    split = TemporalSplitConfig()
    assert split.horizon == 1 and split.origin_step == 1
    assert split.split_approved is False

    dev_origins = generate_dev_origins(split.train_start_seq_idx, split.train_end_seq_idx, min_train_history=52, n_folds=26, horizon=1)
    cal_origins = generate_expanding_origins(split.calibration_start_seq_idx, split.calibration_end_seq_idx, horizon=1, origin_step=1)
    test_origins = generate_expanding_origins(split.test_start_seq_idx, split.test_end_seq_idx, horizon=1, origin_step=1)

    manifest = build_split_manifest(split, dev_origins=dev_origins, calibration_origins=cal_origins, test_origins=test_origins)
    assert manifest["disjointness_verified"] is True
    assert max(t[0] for _, t in dev_origins) <= split.train_end_seq_idx
    assert min(t[0] for _, t in cal_origins) >= split.calibration_start_seq_idx
    assert max(t[0] for _, t in cal_origins) <= split.calibration_end_seq_idx
    assert min(t[0] for _, t in test_origins) >= split.test_start_seq_idx
    assert max(t[0] for _, t in test_origins) <= split.test_end_seq_idx

    # Overlapping boundaries must raise ForecastingError
    with pytest.raises(ForecastingError, match="Invalid chronological split"):
        TemporalSplitConfig(train_end_seq_idx=260, calibration_start_seq_idx=260)

    # Approval gate blocks execution unless split_approved=True or allow_proposed_split=True
    csv_path = _make_synthetic_panel_csv(tmp_path / "gate_panel.csv")
    cfg_blocked = {
        "experiment_id": "E1_gate_test",
        "primary_target": "retail_price",
        "evaluate_secondary_target": False,
        "split_approved": False,
        "split_status": "PROPOSED",
        "mase_scaling_lag": 1,
        "temporal_design": {
            "weeks_per_year": 12,
            "seasonal_period": 12,
            "train_start_seq_idx": 0,
            "train_end_seq_idx": 47,
            "calibration_start_seq_idx": 48,
            "calibration_end_seq_idx": 59,
            "test_start_seq_idx": 60,
            "test_end_seq_idx": 71,
            "horizon": 1,
            "origin_step": 1,
            "dev_validation_folds": 6,
        },
        "models": {"naive": {"enabled": True}},
    }
    with pytest.raises(ForecastingError, match="Chronological split approval gate"):
        run_e1_baseline_pipeline(config=cfg_blocked, input_csv=csv_path, output_dir=tmp_path / "blocked", allow_proposed_split=False)


def test_09_future_perturbation_zero_feature_and_forecast_leakage() -> None:
    y_clean = np.arange(50.0, 120.0) + np.sin(np.arange(70)) * 4.0
    y_pert = y_clean.copy()
    cutoff_origin = 55
    # Overwrite all post-origin future prices with huge sentinel
    y_pert[cutoff_origin + 1 :] = 999999.0

    spec = PooledFeatureSpec(lags=(1, 2, 4, 12), rolling_windows=(4, 12), weeks_per_year=12, include_entity_features=False)
    feat_clean = compute_pre_origin_feature_row(y_clean[: cutoff_origin + 1], target_week_number=9, spec=spec)
    feat_pert = compute_pre_origin_feature_row(y_pert[: cutoff_origin + 1], target_week_number=9, spec=spec)
    assert feat_clean == feat_pert

    arima = ARIMAForecaster(order=(1, 0, 0)).fit(y_clean[:40])
    np.testing.assert_allclose(
        arima.predict_from_history(y_clean[: cutoff_origin + 1], horizon=1),
        arima.predict_from_history(y_pert[: cutoff_origin + 1], horizon=1),
    )


def test_10_common_origin_alignment_and_11_missing_data_rejection(tmp_path: Path) -> None:
    # Missing-data guards in models and MASE without silent imputation
    with pytest.raises(ForecastingError, match="NaN"):
        NaiveForecaster().fit([10.0, np.nan, 12.0])
    with pytest.raises(ForecastingError, match="finite"):
        compute_mase([10.0], [10.0], y_train=[10.0, np.nan, 12.0], mase_lag=1)

    # Panel eligibility excludes incomplete target without silent imputation
    csv_path = _make_synthetic_panel_csv(tmp_path / "missing_panel.csv", miss_second_farmer=True)
    panel_df = prepare_sequential_panel(pd.read_csv(csv_path), weeks_per_year=12)
    elig, excl = assess_series_eligibility(panel_df, target_column="mean_farmer_price", expected_start_seq_idx=0, expected_end_seq_idx=71)
    assert len(elig) == 1 and len(excl) == 1
    assert excl[0]["reason"] == "completely_missing_target"

    # Common-origin alignment excludes an origin for ALL models if any enabled model fails there
    monkeypatch_csv = _make_synthetic_panel_csv(tmp_path / "partial_fail.csv")
    cfg_partial = {
        "experiment_id": "partial_fail_test",
        "primary_target": "retail_price",
        "evaluate_secondary_target": False,
        "split_approved": True,
        "temporal_design": {
            "weeks_per_year": 12,
            "seasonal_period": 12,
            "train_start_seq_idx": 0,
            "train_end_seq_idx": 47,
            "calibration_start_seq_idx": 48,
            "calibration_end_seq_idx": 59,
            "test_start_seq_idx": 60,
            "test_end_seq_idx": 71,
            "horizon": 1,
            "origin_step": 1,
            "dev_validation_folds": 4,
        },
        "models": {
            "naive": {"enabled": True},
            "statistical_single": {
                "enabled": True,
                "candidate_specs": [{"family": "ets", "variant": "ses"}],
            },
        },
    }
    orig_predict = NaiveForecaster.predict_from_history

    def _fail_at_origin_65(self: NaiveForecaster, y_history, horizon: int = 1):
        if len(y_history) - 1 == 65:
            raise RuntimeError("Injected single-origin failure")
        return orig_predict(self, y_history, horizon=horizon)

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(NaiveForecaster, "predict_from_history", _fail_at_origin_65)
    try:
        _, partial_paths = run_e1_baseline_pipeline(
            config=cfg_partial, input_csv=monkeypatch_csv, output_dir=tmp_path / "partial_out", n_jobs=1, dpi=80
        )
    finally:
        monkeypatch.undo()
    partial_preds = pd.read_csv(partial_paths["forecast_predictions_csv"])
    orig65 = partial_preds.loc[partial_preds["origin_seq_idx"] == 65]
    # Both naive AND statistical_single must have origin 65 excluded cleanly
    assert len(orig65) == 4
    assert not bool(orig65["included_in_common_eval"].any())
    common_test_counts = (
        partial_preds.loc[
            (partial_preds["evaluation_split"] == "test") & (partial_preds["included_in_common_eval"])
        ]
        .groupby("model")
        .size()
        .to_dict()
    )
    assert common_test_counts == {"naive": 22, "statistical_single": 22}

    # Pipeline blocks unapproved secondary target
    with pytest.raises(ForecastingError, match="Secondary targets are disallowed"):
        run_e1_baseline_pipeline(
            config={
                "experiment_id": "bad_sec",
                "primary_target": "retail_price",
                "evaluate_secondary_target": True,
                "split_approved": True,
                "temporal_design": {
                    "weeks_per_year": 12,
                    "seasonal_period": 12,
                    "train_start_seq_idx": 0,
                    "train_end_seq_idx": 47,
                    "calibration_start_seq_idx": 48,
                    "calibration_end_seq_idx": 59,
                    "test_start_seq_idx": 60,
                    "test_end_seq_idx": 71,
                    "horizon": 1,
                    "origin_step": 1,
                },
                "models": {"naive": {"enabled": True}},
            },
            input_csv=csv_path,
            output_dir=tmp_path / "sec_fail",
        )


def test_12_end_to_end_reproducibility_common_origins_and_cli(tmp_path: Path) -> None:
    csv_path = _make_synthetic_panel_csv(tmp_path / "e1_synth.csv")
    sha_before = compute_file_sha256(csv_path)

    cfg = {
        "experiment_id": "E1_synth_repro",
        "primary_target": "retail_price",
        "evaluate_secondary_target": False,
        "random_seed": 42,
        "split_approved": False,
        "split_status": "PROPOSED",
        "mase_scaling_lag": 1,
        "temporal_design": {
            "weeks_per_year": 12,
            "seasonal_period": 12,
            "train_start_seq_idx": 0,
            "train_end_seq_idx": 47,
            "calibration_start_seq_idx": 48,
            "calibration_end_seq_idx": 59,
            "test_start_seq_idx": 60,
            "test_end_seq_idx": 71,
            "horizon": 1,
            "origin_step": 1,
            "evaluation_mode": "fixed_fit_one_step_rolling_inputs",
            "dev_validation_folds": 6,
        },
        "models": {
            "naive": {"enabled": True},
            "seasonal_naive": {"enabled": True, "seasonal_period": 12},
            "statistical_single": {
                "enabled": True,
                "candidate_specs": [
                    {"family": "arima", "order": [1, 0, 0]},
                    {"family": "ets", "variant": "ses"},
                    {"family": "ets", "variant": "holt_linear", "damped_trend": True},
                ],
            },
            "pooled_lgbm": {
                "enabled": True,
                "include_entity_features": False,
                "lags": [1, 2, 4, 12],
                "rolling_windows": [4, 12],
                "n_jobs": 1,
                "candidate_params": [
                    {"n_estimators": 20, "learning_rate": 0.1, "num_leaves": 7, "min_child_samples": 5},
                    {"n_estimators": 30, "learning_rate": 0.05, "num_leaves": 7, "min_child_samples": 5},
                ],
            },
        },
    }

    eval_1, paths_1 = run_e1_baseline_pipeline(
        config=cfg, input_csv=csv_path, output_dir=tmp_path / "run_1", n_jobs=1, dpi=100, allow_proposed_split=True
    )
    eval_2, paths_2 = run_e1_baseline_pipeline(
        config=cfg, input_csv=csv_path, output_dir=tmp_path / "run_2", n_jobs=1, dpi=100, allow_proposed_split=True
    )
    assert compute_file_sha256(csv_path) == sha_before

    # Bit-for-bit identical evaluation and predictions across same-seed runs
    pd.testing.assert_frame_equal(eval_1, eval_2)
    preds_1 = pd.read_csv(paths_1["forecast_predictions_csv"])
    preds_2 = pd.read_csv(paths_2["forecast_predictions_csv"])
    pd.testing.assert_frame_equal(preds_1, preds_2)

    # Identical common-origin prediction counts across all 4 models on test split
    test_common = preds_1.loc[(preds_1["evaluation_split"] == "test") & (preds_1["included_in_common_eval"])]
    counts_by_model = test_common.groupby("model").size().to_dict()
    assert set(counts_by_model.keys()) == {"naive", "seasonal_naive", "statistical_single", "pooled_lgbm"}
    assert len(set(counts_by_model.values())) == 1
    assert next(iter(counts_by_model.values())) == 2 * 12

    # CLI check (requires --allow-proposed-split when split_approved=false)
    import yaml

    cfg_yaml = tmp_path / "e1_cfg.yaml"
    cfg_yaml.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    repo_root = Path(__file__).resolve().parent.parent
    cli_blocked = subprocess.run(
        [sys.executable, str(repo_root / "experiments" / "run_baseline_forecasting.py"), "--config", str(cfg_yaml), "--input", str(csv_path), "--output-dir", str(tmp_path / "cli_blocked"), "--n-jobs", "1"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert cli_blocked.returncode == 1

    cli_ok = subprocess.run(
        [sys.executable, str(repo_root / "experiments" / "run_baseline_forecasting.py"), "--config", str(cfg_yaml), "--input", str(csv_path), "--output-dir", str(tmp_path / "cli_ok"), "--n-jobs", "1", "--allow-proposed-split"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert cli_ok.returncode == 0
    assert "AgriPrice-UQ E1 Point-Forecast Baselines Summary (Test Window):" in cli_ok.stdout

    # Strict boolean config guard: string "false" must NOT coerce to True
    with pytest.raises(ForecastingError, match="explicit boolean"):
        run_e1_baseline_pipeline(
            config={**cfg, "split_approved": "false"},
            input_csv=csv_path,
            output_dir=tmp_path / "bad_bool_e1",
        )
