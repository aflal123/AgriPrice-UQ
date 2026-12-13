"""Independent metric-reconstruction regression tests from saved raw CSV/model files (Objective 5).

Every test computes point errors, quantiles, interval coverages, widths, and Winkler interval
scores directly from saved CSV outputs using standalone NumPy/pandas arithmetic (independent
of internal metric-evaluation helpers) to prevent circular self-validation.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from agriprice_uq.forecasting.pooled_lgbm import PooledLightGBMForecaster
from agriprice_uq.uncertainty.static_conformal import calibrate_static_conformal


REPO_ROOT = Path(__file__).resolve().parents[1]
CLEANED_CSV = REPO_ROOT / "data" / "processed" / "agricultural_prices_cleaned.csv"

E1_LEGACY_RUN = (
    REPO_ROOT / "results" / "forecasting" / "e1" / "runs" / "e1_20261208T130738Z_76261cc7_9ef7d2"
)
E1_HARDENED_RUN = (
    REPO_ROOT / "results" / "forecasting" / "e1" / "runs" / "e1_20261213T094119Z_76261cc7_9e364c"
)
E2_RUN = (
    REPO_ROOT / "results" / "uncertainty" / "static_conformal" / "runs" / "sc_20261208T131127Z_f768b6"
)
E3_RUN = (
    REPO_ROOT / "results" / "regimes" / "regime_evaluation" / "runs" / "rg_20261208T131229Z_e54dc3"
)
E4B_RUN = (
    REPO_ROOT / "results" / "uncertainty" / "calibration_history" / "runs" / "ch_20261209T090607Z_629bba"
)


def _standalone_uncertainty_slice(df: pd.DataFrame, alpha: float = 0.10) -> dict[str, float | int]:
    act = df["actual"].to_numpy(dtype=np.float64)
    lo = df["lower"].to_numpy(dtype=np.float64)
    hi = df["upper"].to_numpy(dtype=np.float64)
    raw_lo = df["lower_raw"].to_numpy(dtype=np.float64) if "lower_raw" in df.columns else lo
    cov_vec = (lo <= act) & (act <= hi)
    width = hi - lo
    below = np.where(act < lo, (2.0 / alpha) * (lo - act), 0.0)
    above = np.where(act > hi, (2.0 / alpha) * (act - hi), 0.0)
    iscore = width + below + above
    emp_cov = float(np.mean(cov_vec))
    return {
        "empirical_coverage": round(emp_cov, 6),
        "signed_coverage_error": round(emp_cov - (1.0 - alpha), 6),
        "absolute_coverage_error": round(abs(emp_cov - (1.0 - alpha)), 6),
        "mean_interval_width": round(float(np.mean(width)), 4),
        "median_interval_width": round(float(np.median(width)), 4),
        "mean_interval_score": round(float(np.mean(iscore)), 4),
        "median_interval_score": round(float(np.median(iscore)), 4),
        "negative_lower_bound_count": int(np.sum(raw_lo < 0.0)),
        "num_forecasts": int(len(df)),
        "num_series": int(df[["vegetable_type", "retail_market"]].drop_duplicates().shape[0]),
    }


def _reconstruct_and_verify_e1_run(run_dir: Path) -> None:
    preds = pd.read_csv(run_dir / "forecast_predictions.csv", float_precision="round_trip")
    series_saved = pd.read_csv(run_dir / "series_level_metrics.csv", float_precision="round_trip")
    eval_saved = pd.read_csv(run_dir / "model_evaluation.csv", float_precision="round_trip")
    cleaned = pd.read_csv(CLEANED_CSV, float_precision="round_trip")

    # Independent training MASE scaling denominator from cleaned CSV indices [0..259]
    base_year = int(cleaned["year"].min())
    cleaned["sequential_index"] = (
        (cleaned["year"].astype(int) - base_year) * 52 + (cleaned["week_number"].astype(int) - 1)
    )
    train_scale: dict[tuple[str, str], float] = {}
    for (veg, mkt), grp in cleaned.groupby(["vegetable_type", "retail_market"], sort=True):
        y_tr = (
            grp.loc[grp["sequential_index"] <= 259]
            .sort_values("sequential_index", kind="mergesort")["retail_price"]
            .to_numpy(dtype=np.float64)
        )
        train_scale[(str(veg), str(mkt))] = float(np.mean(np.abs(y_tr[1:] - y_tr[:-1])))

    common_preds = preds.loc[preds["included_in_common_eval"].astype(bool)].copy()
    assert int((~preds["included_in_common_eval"].astype(bool)).sum()) == 0

    reconstructed_rows = []
    for (split_name, veg, mkt, model_name), grp in common_preds.groupby(
        ["evaluation_split", "vegetable_type", "retail_market", "model"], sort=True
    ):
        a = grp["actual"].to_numpy(dtype=np.float64)
        p = grp["predicted"].to_numpy(dtype=np.float64)
        err = a - p
        mae = float(np.mean(np.abs(err)))
        rmse = float(np.sqrt(np.mean(err ** 2)))
        denom = np.abs(a) + np.abs(p)
        smape_terms = np.where(denom == 0.0, 0.0, 200.0 * np.abs(err) / denom)
        smape = float(np.mean(smape_terms))
        mase = mae / train_scale[(str(veg), str(mkt))]
        reconstructed_rows.append(
            {
                "evaluation_split": str(split_name),
                "vegetable_type": str(veg),
                "retail_market": str(mkt),
                "model": str(model_name),
                "num_predictions": int(len(grp)),
                "mae": round(mae, 6),
                "mase": round(mase, 6),
                "rmse": round(rmse, 6),
                "smape": round(smape, 6),
            }
        )
    recon_series = pd.DataFrame(reconstructed_rows)
    merged_s = recon_series.merge(
        series_saved,
        on=["evaluation_split", "vegetable_type", "retail_market", "model"],
        suffixes=("_recon", "_saved"),
        validate="one_to_one",
    )
    assert len(merged_s) == len(series_saved) == 1344
    for col in ("mae", "mase", "rmse", "smape"):
        assert np.allclose(merged_s[f"{col}_recon"], merged_s[f"{col}_saved"], atol=1e-6, rtol=0.0)
    assert (merged_s["num_predictions_recon"] == merged_s["num_predictions_saved"]).all()

    # Reconstruct overall aggregation in eval_saved directly from series_saved exact values
    overall_saved = eval_saved.loc[eval_saved["aggregation_level"] == "overall"]
    for row in overall_saved.itertuples(index=False):
        sub = recon_series.loc[
            (recon_series["evaluation_split"] == row.evaluation_split)
            & (recon_series["model"] == row.model)
        ]
        assert int(row.num_series_evaluated) == 168
        assert int(row.num_series_failed) == 0
        assert int(row.num_predictions) == 8736
        assert abs(float(row.mean_mae) - float(sub["mae"].mean())) <= 1e-4
        assert abs(float(row.median_mae) - float(sub["mae"].median())) <= 1e-4
        assert abs(float(row.mean_mase) - float(sub["mase"].mean())) <= 1e-4
        assert abs(float(row.median_mase) - float(sub["mase"].median())) <= 1e-4


def test_independent_reconstruction_e1_saved_runs_and_booster_artifact() -> None:
    _reconstruct_and_verify_e1_run(E1_LEGACY_RUN)
    _reconstruct_and_verify_e1_run(E1_HARDENED_RUN)

    # Verify independent booster reload against hardened E1 predictions within 1e-10
    cleaned = pd.read_csv(CLEANED_CSV, float_precision="round_trip")
    base_year = int(cleaned["year"].min())
    cleaned["sequential_index"] = (
        (cleaned["year"].astype(int) - base_year) * 52 + (cleaned["week_number"].astype(int) - 1)
    )
    series_map = {}
    for (veg, mkt), grp in cleaned.groupby(["vegetable_type", "retail_market"], sort=True):
        gs = grp.sort_values("sequential_index", kind="mergesort")
        series_map[(str(veg), str(mkt))] = (
            gs["retail_price"].to_numpy(dtype=np.float64),
            gs["week_number"].to_numpy(dtype=np.int64),
        )

    reloaded = PooledLightGBMForecaster.load_artifact(
        E1_HARDENED_RUN / "pooled_lgbm_model.txt",
        E1_HARDENED_RUN / "pooled_lgbm_artifact.json",
        verify_sha256=True,
    )
    preds = pd.read_csv(E1_HARDENED_RUN / "forecast_predictions.csv", float_precision="round_trip")
    lgbm_preds = preds.loc[(preds["model"] == "pooled_lgbm") & (preds["status"] == "success")]
    assert len(lgbm_preds) == 17472

    max_diff = 0.0
    for row in lgbm_preds.itertuples(index=False):
        y, wks = series_map[(str(row.vegetable_type), str(row.retail_market))]
        yhat = reloaded.predict_one_step(
            y_history=y[: int(row.origin_seq_idx) + 1],
            target_week_number=int(wks[int(row.target_seq_idx)]),
        )
        max_diff = max(max_diff, abs(yhat - float(row.predicted)))
    assert max_diff <= 1e-10


def test_independent_reconstruction_e2_static_conformal() -> None:
    res_df = pd.read_csv(E2_RUN / "calibration_residuals.csv", float_precision="round_trip")
    q_saved = pd.read_csv(E2_RUN / "calibration_quantiles.csv", float_precision="round_trip")
    int_df = pd.read_csv(E2_RUN / "prediction_intervals.csv", float_precision="round_trip")
    overall_saved = pd.read_csv(E2_RUN / "uncertainty_metrics.csv", float_precision="round_trip")
    series_saved = pd.read_csv(E2_RUN / "series_uncertainty_metrics.csv", float_precision="round_trip")

    # 1. Independently reconstruct conformal rank k=48 and sorted residual quantiles
    recon_q = []
    for (model_name, veg, mkt), grp in res_df.groupby(
        ["model", "vegetable_type", "retail_market"], sort=True
    ):
        n_cal = len(grp)
        rank_k = math.ceil((n_cal + 1) * 0.90)
        assert n_cal == 52 and rank_k == 48
        sorted_r = np.sort(grp["residual"].to_numpy(dtype=np.float64), kind="mergesort")
        recon_q.append(
            {
                "model": str(model_name),
                "vegetable_type": str(veg),
                "retail_market": str(mkt),
                "q_recon": float(sorted_r[rank_k - 1]),
            }
        )
    merged_q = pd.DataFrame(recon_q).merge(
        q_saved, on=["model", "vegetable_type", "retail_market"], validate="one_to_one"
    )
    assert len(merged_q) == 672
    assert np.allclose(merged_q["q_recon"], merged_q["quantile_q"], atol=1e-12, rtol=0.0)

    # 2. Verify interval bounds match inclusive coverage without mismatches
    recomputed_cov = (int_df["lower"] <= int_df["actual"]) & (int_df["actual"] <= int_df["upper"])
    assert np.array_equal(recomputed_cov.to_numpy(dtype=bool), int_df["covered"].to_numpy(dtype=bool))

    # 3. Verify overall metrics match saved uncertainty_metrics.csv
    ov_rows = overall_saved.loc[overall_saved["aggregation_level"] == "overall"]
    for row in ov_rows.itertuples(index=False):
        recon = _standalone_uncertainty_slice(int_df.loc[int_df["model"] == row.model], alpha=0.10)
        for k, v in recon.items():
            assert getattr(row, k) == v, f"E2 mismatch for {row.model}.{k}: {getattr(row, k)} != {v}"

    # 4. Verify series-level metrics match series_uncertainty_metrics.csv
    for row in series_saved.itertuples(index=False):
        sub = int_df.loc[
            (int_df["model"] == row.model)
            & (int_df["vegetable_type"] == row.vegetable_type)
            & (int_df["retail_market"] == row.retail_market)
        ]
        recon = _standalone_uncertainty_slice(sub, alpha=0.10)
        for k, v in recon.items():
            assert getattr(row, k) == v


def test_independent_reconstruction_e3_regime_evaluation() -> None:
    int_df = pd.read_csv(E2_RUN / "prediction_intervals.csv", float_precision="round_trip")
    reg_labels = pd.read_csv(E3_RUN / "regime_labels.csv", float_precision="round_trip")
    reg_eval_saved = pd.read_csv(E3_RUN / "regime_evaluation.csv", float_precision="round_trip")
    excl_saved = json.loads((E3_RUN / "exclusions.json").read_text(encoding="utf-8"))

    assert excl_saved["join_exclusions"] == []
    joined = int_df.merge(
        reg_labels[
            [
                "vegetable_type",
                "retail_market",
                "target_seq_idx",
                "seasonal_regime",
                "volatility_regime",
            ]
        ],
        on=["vegetable_type", "retail_market", "target_seq_idx"],
        how="inner",
        validate="many_to_one",
    )
    assert len(joined) == len(int_df) == 34944

    for row in reg_eval_saved.itertuples(index=False):
        sub = joined.loc[joined["model"] == row.model]
        if row.regime_dimension == "seasonal":
            sub = sub.loc[sub["seasonal_regime"] == row.regime_label]
        elif row.regime_dimension == "volatility":
            sub = sub.loc[sub["volatility_regime"] == row.regime_label]
        elif row.regime_dimension == "exploratory_intersection":
            s_lbl, v_lbl = [x.strip() for x in row.regime_label.split("|")]
            sub = sub.loc[(sub["seasonal_regime"] == s_lbl) & (sub["volatility_regime"] == v_lbl)]
        recon = _standalone_uncertainty_slice(sub, alpha=0.10)
        for k, v in recon.items():
            assert getattr(row, k) == v


def test_independent_reconstruction_e4b_calibration_history() -> None:
    p52 = pd.read_csv(E4B_RUN / "prediction_intervals_52w.csv", float_precision="round_trip")
    p26 = pd.read_csv(E4B_RUN / "prediction_intervals_26w.csv", float_precision="round_trip")
    q52 = pd.read_csv(E4B_RUN / "calibration_quantiles_52w.csv", float_precision="round_trip")
    q26 = pd.read_csv(E4B_RUN / "calibration_quantiles_26w.csv", float_precision="round_trip")
    ov_saved = pd.read_csv(E4B_RUN / "comparative_overall_metrics.csv", float_precision="round_trip")
    reg_saved = pd.read_csv(E4B_RUN / "comparative_regime_metrics.csv", float_precision="round_trip")
    pq_saved = pd.read_csv(E4B_RUN / "paired_quantile_differences.csv", float_precision="round_trip")

    assert len(p52) == len(p26) == 34944

    for row in ov_saved.itertuples(index=False):
        r_full = _standalone_uncertainty_slice(p52.loc[p52["model"] == row.model], alpha=0.10)
        r_red = _standalone_uncertainty_slice(p26.loc[p26["model"] == row.model], alpha=0.10)
        assert row.empirical_coverage_full == r_full["empirical_coverage"]
        assert row.empirical_coverage_reduced == r_red["empirical_coverage"]
        assert row.mean_interval_width_full == r_full["mean_interval_width"]
        assert row.mean_interval_width_reduced == r_red["mean_interval_width"]
        assert row.mean_interval_score_full == r_full["mean_interval_score"]
        assert row.mean_interval_score_reduced == r_red["mean_interval_score"]
        assert abs(row.delta_empirical_coverage - (r_red["empirical_coverage"] - r_full["empirical_coverage"])) <= 1e-6
        assert abs(row.delta_mean_interval_width - (r_red["mean_interval_width"] - r_full["mean_interval_width"])) <= 1e-4
        assert abs(row.delta_mean_interval_score - (r_red["mean_interval_score"] - r_full["mean_interval_score"])) <= 1e-4

    # Reconstruct core seasonal & volatility regime metrics independently
    for row in reg_saved.loc[reg_saved["regime_dimension"].isin(["seasonal", "volatility"])].itertuples(index=False):
        col = "seasonal_regime" if row.regime_dimension == "seasonal" else "volatility_regime"
        r_full = _standalone_uncertainty_slice(
            p52.loc[(p52["model"] == row.model) & (p52[col] == row.regime_label)], alpha=0.10
        )
        r_red = _standalone_uncertainty_slice(
            p26.loc[(p26["model"] == row.model) & (p26[col] == row.regime_label)], alpha=0.10
        )
        assert row.empirical_coverage_full == r_full["empirical_coverage"]
        assert row.empirical_coverage_reduced == r_red["empirical_coverage"]
        assert row.mean_interval_score_full == r_full["mean_interval_score"]
        assert row.mean_interval_score_reduced == r_red["mean_interval_score"]

    # Verify paired quantile shifts (q_26w - q_52w)
    mq = q52.merge(
        q26,
        on=["model", "vegetable_type", "retail_market"],
        suffixes=("_f", "_r"),
        validate="one_to_one",
    ).merge(pq_saved, on=["model", "vegetable_type", "retail_market"], validate="one_to_one")
    assert np.allclose(mq["quantile_q_r"] - mq["quantile_q_f"], mq["delta_quantile_q"], atol=1e-6)


def test_independent_reconstruction_with_missing_pairs_and_excluded_series() -> None:
    """Verify reconstruction explicitly tracks excluded series and missing forecast pairs."""
    rows = []
    # Series A (valid 26 calibration + 5 test) and Series B (25 valid calibration -> excluded!)
    for veg, n_valid_cal in (("TOMATOES", 26), ("CARROT", 25)):
        for idx in range(26):
            target = 100 + idx
            ok = idx < n_valid_cal
            rows.append(
                {
                    "evaluation_split": "calibration",
                    "model": "naive",
                    "vegetable_type": veg,
                    "retail_market": "Colombo",
                    "origin_seq_idx": target - 1,
                    "target_seq_idx": target,
                    "actual": 100.0 + idx,
                    "predicted": 98.0 + idx if ok else np.nan,
                    "status": "success" if ok else "failed",
                    "included_in_common_eval": ok,
                }
            )
        for idx in range(5):
            target = 126 + idx
            ok_test = not (veg == "TOMATOES" and idx == 2)  # 1 failed test pair on valid series
            rows.append(
                {
                    "evaluation_split": "test",
                    "model": "naive",
                    "vegetable_type": veg,
                    "retail_market": "Colombo",
                    "origin_seq_idx": target - 1,
                    "target_seq_idx": target,
                    "actual": 120.0 + idx,
                    "predicted": 119.0 + idx if ok_test else np.nan,
                    "status": "success" if ok_test else "failed",
                    "included_in_common_eval": ok_test,
                }
            )

    preds_df = pd.DataFrame(rows)
    cal_res, cal_q, intervals, exclusions = calibrate_static_conformal(
        preds_df,
        expected_calibration_samples=26,
        available_calibration_range=(100, 125),
        expected_test_range=(126, 130),
    )

    assert len(exclusions) == 1
    assert exclusions[0]["vegetable_type"] == "CARROT"
    assert exclusions[0]["valid_calibration_rows"] == 25
    assert exclusions[0]["failed_or_excluded_calibration_rows"] == 1
    assert len(cal_q) == 1
    assert len(cal_res) == 26
    # TOMATOES has 4 valid test predictions (5 total - 1 excluded pair)
    assert len(intervals) == 4
    recon = _standalone_uncertainty_slice(intervals, alpha=0.10)
    assert recon["num_forecasts"] == 4
    assert recon["num_series"] == 1
