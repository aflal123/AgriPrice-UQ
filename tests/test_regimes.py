"""Unit tests for Maha/Yala seasonal regimes, past-only volatility, and strict joins."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from agriprice_uq.regimes import (
    MAHA_WEEKS,
    YALA_WEEKS,
    RegimeError,
    classify_seasonal_regimes,
    compute_series_volatility_regimes,
    evaluate_regime_conditional_uncertainty,
    join_intervals_with_regimes,
    run_regime_evaluation_pipeline,
)


def _make_panel_and_intervals(
    *,
    n_weeks: int = 104,
    train_end: int = 63,
    perturb_seq_idx: int | None = None,
    perturb_value: float = 99999.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(99)
    panel_rows = []
    int_rows = []

    for veg, mkt, base in (("CARROT", "Colombo", 120.0), ("BEANS", "Kandy", 180.0)):
        # Create shifting return variance across time
        prices = [base]
        for s in range(1, n_weeks):
            scale = 0.02 if (s % 26) < 13 else 0.08
            prices.append(prices[-1] * float(np.exp(rng.normal(0.0, scale))))
        prices = np.asarray(prices, dtype=np.float64)
        if perturb_seq_idx is not None:
            prices[perturb_seq_idx:] = perturb_value

        for s in range(n_weeks):
            yr = 2013 + (s // 52)
            wk = (s % 52) + 1
            seas_lbl = "Maha Season" if wk in MAHA_WEEKS else "Yala Season"
            yw = f"{yr}-W{wk:02d}"
            panel_rows.append(
                {
                    "vegetable_type": veg,
                    "retail_market": mkt,
                    "year": yr,
                    "week_number": wk,
                    "sequential_index": s,
                    "year_week": yw,
                    "seasonality": seas_lbl,
                    "retail_price": float(prices[s]),
                }
            )
            if s > train_end + 12:
                pred = float(prices[s - 1])
                q = 15.0
                lo, hi = pred - q, pred + q
                act = float(prices[s])
                int_rows.append(
                    {
                        "model": "pooled_lgbm",
                        "vegetable_type": veg,
                        "retail_market": mkt,
                        "origin_seq_idx": s - 1,
                        "target_seq_idx": s,
                        "target_year_week": yw,
                        "actual": act,
                        "predicted": pred,
                        "conformal_quantile": q,
                        "lower": lo,
                        "upper": hi,
                        "covered": lo <= act <= hi,
                    }
                )
    return pd.DataFrame(panel_rows), pd.DataFrame(int_rows)


def test_seasonal_maha_yala_mapping_and_validation() -> None:
    panel_df, _ = _make_panel_and_intervals()
    seas_df, info = classify_seasonal_regimes(panel_df)
    assert info["deterministic_by_target_week_number"] is True
    assert info["source_labels_preserved"] is True

    maha_wks = set(seas_df.loc[seas_df["seasonal_regime"] == "Maha", "week_number"].astype(int))
    yala_wks = set(seas_df.loc[seas_df["seasonal_regime"] == "Yala", "week_number"].astype(int))
    assert maha_wks == set(MAHA_WEEKS)
    assert yala_wks == set(YALA_WEEKS)

    # Reject corrupted seasonality label
    bad_df = panel_df.copy()
    bad_df.loc[bad_df["week_number"] == 20, "seasonality"] = "Maha Season"
    with pytest.raises(RegimeError, match="violated expected Maha"):
        classify_seasonal_regimes(bad_df)


def test_past_only_volatility_leakage_threshold_and_frozen_invariance() -> None:
    panel_clean, _ = _make_panel_and_intervals(n_weeks=104, train_end=63)
    target_t = 80
    panel_pert_target_and_future, _ = _make_panel_and_intervals(
        n_weeks=104, train_end=63, perturb_seq_idx=target_t, perturb_value=500000.0
    )

    vol_clean, thresh_clean, excl_clean = compute_series_volatility_regimes(
        panel_clean, window_returns=13, train_start_seq_idx=0, train_end_seq_idx=63
    )
    vol_pert, _, _ = compute_series_volatility_regimes(
        panel_pert_target_and_future,
        window_returns=13,
        train_start_seq_idx=0,
        train_end_seq_idx=63,
    )
    assert excl_clean == []

    # Perturbing P[t] and P[t+1:] must NEVER change volatility or classification at t
    c_t = vol_clean.loc[vol_clean["target_seq_idx"] == target_t].reset_index(drop=True)
    p_t = vol_pert.loc[vol_pert["target_seq_idx"] == target_t].reset_index(drop=True)
    pd.testing.assert_frame_equal(c_t, p_t)

    # Requires 14 prior prices -> seq_idx 0..13 have insufficient_history; seq_idx 14 is first valid
    early_status = set(
        vol_clean.loc[vol_clean["target_seq_idx"] < 14, "volatility_status"].unique()
    )
    assert early_status == {"insufficient_history"}
    assert set(vol_clean.loc[vol_clean["target_seq_idx"] == 14, "volatility_status"]) == {"valid"}

    # Equal-to-threshold boundary rule -> Low Volatility (each series matched to its own threshold)
    eq_thresh = {
        (str(r.vegetable_type), str(r.retail_market)): float(r.rolling_volatility)
        for r in c_t.itertuples(index=False)
    }
    vol_eq, _, _ = compute_series_volatility_regimes(
        panel_clean,
        window_returns=13,
        train_start_seq_idx=0,
        train_end_seq_idx=63,
        frozen_thresholds=eq_thresh,
    )
    assert set(vol_eq.loc[vol_eq["target_seq_idx"] == target_t, "volatility_regime"]) == {
        "Low Volatility"
    }

    # Frozen threshold invariance across reduced history budget (dropping earliest 30 weeks)
    panel_reduced = panel_clean.loc[panel_clean["sequential_index"] >= 30].copy()
    vol_red, thresh_red, _ = compute_series_volatility_regimes(
        panel_reduced,
        window_returns=13,
        train_start_seq_idx=30,
        train_end_seq_idx=63,
        frozen_thresholds=thresh_clean,
    )
    np.testing.assert_allclose(
        thresh_red["volatility_threshold"].to_numpy(),
        thresh_clean["volatility_threshold"].to_numpy(),
    )
    sub_orig = vol_clean.loc[vol_clean["target_seq_idx"] >= 70].reset_index(drop=True)
    sub_red = vol_red.loc[vol_red["target_seq_idx"] >= 70].reset_index(drop=True)
    pd.testing.assert_frame_equal(sub_orig, sub_red)


def test_strict_regime_join_evaluation_and_cli(tmp_path: Path) -> None:
    panel_df, int_df = _make_panel_and_intervals(n_weeks=104, train_end=63)
    seas_df, _ = classify_seasonal_regimes(panel_df)
    vol_df, _, _ = compute_series_volatility_regimes(
        panel_df, window_returns=13, train_start_seq_idx=0, train_end_seq_idx=63
    )

    joined_df, join_excl = join_intervals_with_regimes(int_df, seas_df, vol_df)
    assert join_excl == []
    eval_df = evaluate_regime_conditional_uncertainty(joined_df, alpha=0.10)
    core_labels = set(
        eval_df.loc[
            eval_df["regime_dimension"].isin(["overall", "seasonal", "volatility"]),
            "regime_label",
        ]
    )
    assert core_labels == {"All", "Maha", "Yala", "Low Volatility", "High Volatility"}

    # Reject duplicate keys & unmatched interval keys
    dup_int = pd.concat([int_df, int_df.iloc[[0]]], ignore_index=True)
    with pytest.raises(RegimeError, match="Duplicate interval keys"):
        join_intervals_with_regimes(dup_int, seas_df, vol_df)

    unmatched_int = int_df.copy()
    unmatched_int.loc[0, "target_seq_idx"] = 999
    with pytest.raises(RegimeError, match="Unmatched records"):
        join_intervals_with_regimes(unmatched_int, seas_df, vol_df)

    # Full pipeline + CLI gate check
    panel_csv = tmp_path / "panel.csv"
    int_csv = tmp_path / "intervals.csv"
    meta_json = tmp_path / "sc_meta.json"
    cfg_yaml = tmp_path / "rg_cfg.yaml"
    panel_df.to_csv(panel_csv, index=False)
    int_df.to_csv(int_csv, index=False)
    meta_json.write_text(
        json.dumps(
            {
                "run_id": "sc_synth",
                "source_forecast_run_id": "e1_synth",
                "split_approved": False,
                "alpha": 0.10,
            }
        ),
        encoding="utf-8",
    )
    cfg_yaml.write_text(
        "primary_base_model: pooled_lgbm\nwindow_returns: 13\nddof: 1\ntrain_start_seq_idx: 0\ntrain_end_seq_idx: 63\n",
        encoding="utf-8",
    )

    with pytest.raises(RegimeError, match="gate blocked"):
        run_regime_evaluation_pipeline(
            intervals_csv=int_csv,
            config_path=cfg_yaml,
            panel_csv=panel_csv,
            source_metadata_json=meta_json,
            output_dir=tmp_path / "rg_blocked",
            allow_proposed_split=False,
        )

    out_dir = tmp_path / "rg_out"
    res_df, paths = run_regime_evaluation_pipeline(
        intervals_csv=int_csv,
        config_path=cfg_yaml,
        panel_csv=panel_csv,
        source_metadata_json=meta_json,
        output_dir=out_dir,
        dpi=100,
        allow_proposed_split=True,
    )
    assert not res_df.empty
    for p in paths.values():
        assert p.is_file() and p.stat().st_size > 0

    repo_root = Path(__file__).resolve().parent.parent
    proc = subprocess.run(
        [
            sys.executable,
            str(repo_root / "experiments" / "run_regime_evaluation.py"),
            "--config",
            str(cfg_yaml),
            "--intervals-csv",
            str(int_csv),
            "--panel-csv",
            str(panel_csv),
            "--source-metadata",
            str(meta_json),
            "--output-dir",
            str(tmp_path / "rg_cli"),
            "--allow-proposed-split",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "AgriPrice-UQ Regime-Conditional Uncertainty Summary:" in proc.stdout


def test_regime_provenance_checks_and_isolated_cli_import(tmp_path: Path) -> None:
    panel_df, int_df = _make_panel_and_intervals(n_weeks=104, train_end=63)
    panel_csv = tmp_path / "panel.csv"
    int_csv = tmp_path / "intervals.csv"
    panel_df.to_csv(panel_csv, index=False)
    int_df.to_csv(int_csv, index=False)

    # Mismatched dataset SHA-256 rejected
    bad_sha_meta = tmp_path / "bad_sha.json"
    bad_sha_meta.write_text(
        json.dumps(
            {
                "run_id": "sc_bad_sha",
                "split_approved": False,
                "alpha": 0.10,
                "source_dataset_sha256": "0" * 64,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(RegimeError, match="Provenance mismatch"):
        run_regime_evaluation_pipeline(
            intervals_csv=int_csv,
            config={"train_start_seq_idx": 0, "train_end_seq_idx": 63, "alpha": 0.10},
            panel_csv=panel_csv,
            source_metadata_json=bad_sha_meta,
            output_dir=tmp_path / "bad_sha_out",
            allow_proposed_split=True,
        )

    # Non-constant conformal_quantile within a series rejected
    bad_q_int = int_df.copy()
    bad_q_int.iloc[0, bad_q_int.columns.get_loc("conformal_quantile")] = 999.0
    bad_q_csv = tmp_path / "bad_q_int.csv"
    bad_q_int.to_csv(bad_q_csv, index=False)
    ok_meta = tmp_path / "ok_meta.json"
    ok_meta.write_text(
        json.dumps({"run_id": "sc_ok", "split_approved": False, "alpha": 0.10}),
        encoding="utf-8",
    )
    with pytest.raises(RegimeError, match="multiple conformal_quantile values"):
        run_regime_evaluation_pipeline(
            intervals_csv=bad_q_csv,
            config={"train_start_seq_idx": 0, "train_end_seq_idx": 63, "alpha": 0.10},
            panel_csv=panel_csv,
            source_metadata_json=ok_meta,
            output_dir=tmp_path / "bad_q_out",
            allow_proposed_split=True,
        )

    # String boolean rejected
    with pytest.raises(RegimeError, match="explicit boolean"):
        run_regime_evaluation_pipeline(
            intervals_csv=int_csv,
            config={
                "train_start_seq_idx": 0,
                "train_end_seq_idx": 63,
                "include_exploratory_intersections": "yes",
            },
            panel_csv=panel_csv,
            source_metadata_json=ok_meta,
            output_dir=tmp_path / "bad_bool_out",
            allow_proposed_split=True,
        )

    # CLI works from clean working directory even with PYTHONPATH stripped
    import os

    clean_env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    repo_root = Path(__file__).resolve().parent.parent
    proc_help = subprocess.run(
        [sys.executable, str(repo_root / "experiments" / "run_regime_evaluation.py"), "--help"],
        cwd=tmp_path,
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_help.returncode == 0
    assert "Evaluate calibrated prediction intervals" in proc_help.stdout

    # Output intervals SHA-256 mismatch rejected
    bad_int_sha_meta = tmp_path / "bad_int_sha.json"
    bad_int_sha_meta.write_text(
        json.dumps(
            {
                "run_id": "sc_bad_int_sha",
                "split_approved": False,
                "alpha": 0.10,
                "output_files_sha256": {"prediction_intervals_csv": "f" * 64},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(RegimeError, match="Provenance SHA-256 mismatch"):
        run_regime_evaluation_pipeline(
            intervals_csv=int_csv,
            config={"train_start_seq_idx": 0, "train_end_seq_idx": 63, "alpha": 0.10},
            panel_csv=panel_csv,
            source_metadata_json=bad_int_sha_meta,
            output_dir=tmp_path / "bad_int_sha_out",
            allow_proposed_split=True,
        )

    # Identical regime labels & thresholds across 52-week vs 26-week conformal intervals
    int_alt = int_df.copy()
    int_alt["conformal_quantile"] = 22.0
    int_alt["lower"] = int_alt["predicted"] - 22.0
    int_alt["upper"] = int_alt["predicted"] + 22.0
    int_alt["covered"] = (int_alt["lower"] <= int_alt["actual"]) & (int_alt["actual"] <= int_alt["upper"])
    int_alt_csv = tmp_path / "int_alt.csv"
    int_alt.to_csv(int_alt_csv, index=False)

    _, p_reg_a = run_regime_evaluation_pipeline(
        intervals_csv=int_csv,
        config={"train_start_seq_idx": 0, "train_end_seq_idx": 63, "alpha": 0.10},
        panel_csv=panel_csv,
        source_metadata_json=ok_meta,
        output_dir=tmp_path / "reg_budget_a",
        dpi=80,
        allow_proposed_split=True,
    )
    _, p_reg_b = run_regime_evaluation_pipeline(
        intervals_csv=int_alt_csv,
        config={"train_start_seq_idx": 0, "train_end_seq_idx": 63, "alpha": 0.10},
        panel_csv=panel_csv,
        source_metadata_json=ok_meta,
        output_dir=tmp_path / "reg_budget_b",
        dpi=80,
        allow_proposed_split=True,
    )
    pd.testing.assert_frame_equal(
        pd.read_csv(p_reg_a["regime_labels_csv"], float_precision="round_trip"),
        pd.read_csv(p_reg_b["regime_labels_csv"], float_precision="round_trip"),
    )
    pd.testing.assert_frame_equal(
        pd.read_csv(p_reg_a["regime_thresholds_csv"], float_precision="round_trip"),
        pd.read_csv(p_reg_b["regime_thresholds_csv"], float_precision="round_trip"),
    )
