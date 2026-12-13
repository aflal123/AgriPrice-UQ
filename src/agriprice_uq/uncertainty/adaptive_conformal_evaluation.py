"""Module: adaptive_conformal_evaluation (`src/agriprice_uq/uncertainty/adaptive_conformal_evaluation.py`).

Purpose:
    Implements the complete reproducible Experiment E5 pipeline comparing
    Static Split Conformal Prediction against Adaptive Conformal Inference (ACI)
    using strictly pre-260 development-only learning-rate (``gamma``) selection.

Main Responsibilities:
    - Validate E5 YAML/JSON configuration files, strict chronological partition
      disjointness across development fit/calibration/validation windows, and
      candidate ``gamma`` grids without touching evaluation partitions.
    - Execute strictly pre-260 development-only Pooled LightGBM tuning/fitting,
      development residual pool generation, and global ``gamma`` selection over
      a non-overlapping sequential validation block.
    - Generate Static and Adaptive conformal prediction intervals over identical
      saved E1 forecast origins, actual observations, per-series calibration residual
      pools, and frozen market-regime classifications.
    - Persist 13 reproducible artefacts including step-level ``alpha`` trajectories,
      rank-saturation diagnostics, overall and regime comparative tables, SHA-256
      provenance digests, exclusion logs, and Markdown summaries.

Important Functions & Constants:
    - ``ADAPTIVE_CONFORMAL_EVAL_VERSION``: Semantic pipeline version string.
    - ``load_adaptive_conformal_config``: Strict YAML/JSON loader and validator.
    - ``run_development_gamma_selection``: Pre-260 development-only ``gamma`` selector.
    - ``run_adaptive_conformal_evaluation``: Full E5 Static vs ACI benchmark runner.

Expected Inputs:
    - Saved E1 ``forecast_predictions.csv`` and matching ``run_metadata.json``.
    - Cleaned panel dataset CSV (`data/processed/agricultural_prices_cleaned.csv`).
    - E5 configuration YAML (`configs/e5_adaptive_conformal.yaml`).

Generated Outputs:
    - Versioned directory `results/uncertainty/adaptive_conformal/runs/<run_id>/`
      containing `gamma_selection_results.csv`, `development_calibration_residuals.csv`,
      `development_gamma_validation.csv`, `static_prediction_intervals.csv`,
      `adaptive_prediction_intervals.csv`, `comparative_overall_metrics.csv`,
      `comparative_regime_metrics.csv`, `adaptive_state_traces.csv`,
      `saturation_diagnostics.json`, `exclusions.json`, `config_snapshot.yaml`,
      `run_metadata.json`, and `e5_experiment_summary.md`.

Research Experiment & Methodological Component:
    - Supports **FR06 / E5 (Static vs Adaptive Conformal Inference)** and Decision
      **D-08** (`PROPOSED / OPEN`, `split_approved: false`). Rank clipping `[1, n]`
      over fixed residual pools does not inherit unclipped asymptotic ACI coverage
      guarantees.
"""

from __future__ import annotations

from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Any
import uuid

import numpy as np
import pandas as pd
import yaml

from agriprice_uq.data.preprocessing import compute_file_sha256
from agriprice_uq.experiment_protocol_validation import (
    VALID_CALIBRATION_SELECTION_MODES,
    compute_sha256,
    parse_strict_bool,
    parse_strict_non_negative_int,
    parse_strict_positive_int,
    resolve_calibration_window,
    resolve_protocol_gate,
    verify_file_provenance_sha256,
)
from agriprice_uq.forecasting.base import ForecastingError
from agriprice_uq.forecasting.pipeline import _select_lgbm_params_dev
from agriprice_uq.forecasting.pooled_lgbm import PooledLightGBMForecaster
from agriprice_uq.forecasting.validation import (
    assess_series_eligibility,
    generate_dev_origins,
    generate_expanding_origins,
    prepare_sequential_panel,
)
from agriprice_uq.uncertainty.aci import (
    CANDIDATE_GAMMAS,
    _validate_alpha_probability,
    _validate_gamma,
    run_series_aci,
    select_aci_gamma_dev,
    summarize_aci_diagnostics,
)
from agriprice_uq.uncertainty.metrics import summarize_interval_slice
from agriprice_uq.uncertainty.static_conformal import (
    VALID_NEGATIVE_BOUND_POLICIES,
    UncertaintyError,
    calibrate_static_conformal,
)


ADAPTIVE_CONFORMAL_EVAL_VERSION = "1.0.0-e5-aci"
DEFAULT_CONFIG_PATH = Path("configs") / "e5_adaptive_conformal.yaml"
DEFAULT_CLEANED_CSV = Path("data") / "processed" / "agricultural_prices_cleaned.csv"
DEFAULT_OUTPUT_ROOT = Path("results") / "uncertainty" / "adaptive_conformal"


def _to_json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if np.isfinite(val) else None
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def _collect_git_and_packages() -> dict[str, Any]:
    pkgs: dict[str, str] = {}
    for pkg in ("pandas", "numpy", "pyyaml", "lightgbm", "statsmodels"):
        try:
            pkgs[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            pkgs[pkg] = "not_installed"
    git_commit: str | None = None
    git_dirty: bool | None = None
    try:
        git_commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
        dirty = subprocess.check_output(
            ["git", "status", "--short"], text=True, stderr=subprocess.DEVNULL
        ).strip()
        git_dirty = bool(dirty)
    except Exception:
        pass
    return {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "package_versions": pkgs,
        "git_commit": git_commit,
        "git_dirty": git_dirty,
    }


def load_adaptive_conformal_config(
    config_path: Path | str | None = None,
) -> dict[str, Any]:
    """Load and strictly validate E5 Adaptive Conformal Inference YAML/JSON config.

    Parameters:
        config_path: Path to YAML/JSON config file (defaults to
            ``configs/e5_adaptive_conformal.yaml``).

    Returns:
        Normalized configuration dictionary with validated integer boundaries,
        strict boolean gates, finite probability parameters, and candidate gammas.

    Raises:
        UncertaintyError: When required blocks are missing, booleans/integers are
            malformed, or development windows overlap/invert chronologically.
    """
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    if not path.is_file():
        raise UncertaintyError(f"E5 config file not found: {path}")
    raw = path.read_text(encoding="utf-8")
    cfg = (
        yaml.safe_load(raw)
        if path.suffix.lower() in (".yaml", ".yml")
        else json.loads(raw)
    )
    if not isinstance(cfg, dict):
        raise UncertaintyError(f"Config at {path} must deserialize to a mapping.")

    alpha = _validate_alpha_probability(cfg.get("alpha", 0.10), "alpha")
    alpha_init = _validate_alpha_probability(cfg.get("alpha_init", alpha), "alpha_init")

    try:
        cal_budget = parse_strict_positive_int(
            cfg.get("calibration_budget", 52), "calibration_budget"
        )
        evaluate_all = parse_strict_bool(
            cfg.get("evaluate_all_models", False), "evaluate_all_models"
        )
        split_approved = (
            parse_strict_bool(cfg["split_approved"], "split_approved")
            if "split_approved" in cfg
            else False
        )
    except ValueError as exc:
        raise UncertaintyError(str(exc)) from exc

    cal_mode = str(cfg.get("calibration_selection_mode", "latest_chronological"))
    if cal_mode not in VALID_CALIBRATION_SELECTION_MODES:
        raise UncertaintyError(
            f"Unsupported calibration_selection_mode={cal_mode!r}; "
            f"expected one of {list(VALID_CALIBRATION_SELECTION_MODES)}."
        )
    neg_policy = str(cfg.get("negative_bound_policy", "preserve_and_count"))
    if neg_policy not in VALID_NEGATIVE_BOUND_POLICIES:
        raise UncertaintyError(
            f"Unsupported negative_bound_policy={neg_policy!r}; "
            f"expected one of {list(VALID_NEGATIVE_BOUND_POLICIES)}."
        )
    alpha_scope = str(cfg.get("alpha_state_scope", "per_series"))
    if alpha_scope != "per_series":
        raise UncertaintyError(
            f"Unsupported alpha_state_scope={alpha_scope!r}; per_series vs global remains OPEN."
        )
    gamma_scope = str(cfg.get("gamma_selection_scope", "global_pooled_dev"))
    if gamma_scope != "global_pooled_dev":
        raise UncertaintyError(
            f"Unsupported gamma_selection_scope={gamma_scope!r}; expected 'global_pooled_dev'."
        )

    dev_raw = cfg.get("development_gamma_selection")
    if not isinstance(dev_raw, dict):
        raise UncertaintyError("Config must define 'development_gamma_selection' mapping.")
    if str(dev_raw.get("target_column", "retail_price")) != "retail_price":
        raise UncertaintyError("development_gamma_selection.target_column must be 'retail_price'.")

    try:
        dev_wks = parse_strict_positive_int(
            dev_raw.get("weeks_per_year", 52), "development_gamma_selection.weeks_per_year"
        )
        dev_horizon = parse_strict_positive_int(
            dev_raw.get("horizon", 1), "development_gamma_selection.horizon"
        )
        dev_step = parse_strict_positive_int(
            dev_raw.get("origin_step", 1), "development_gamma_selection.origin_step"
        )
        dev_mase_lag = parse_strict_positive_int(
            dev_raw.get("mase_scaling_lag", 1), "development_gamma_selection.mase_scaling_lag"
        )
        dev_seed = parse_strict_non_negative_int(
            dev_raw.get("random_seed", 42), "development_gamma_selection.random_seed"
        )
        dev_tr_s = parse_strict_non_negative_int(
            dev_raw.get("train_start_seq_idx", 0), "development_gamma_selection.train_start_seq_idx"
        )
        dev_tr_e = parse_strict_non_negative_int(
            dev_raw.get("train_end_seq_idx", 155), "development_gamma_selection.train_end_seq_idx"
        )
        dev_inner_folds = parse_strict_positive_int(
            dev_raw.get("inner_dev_validation_folds", 26),
            "development_gamma_selection.inner_dev_validation_folds",
        )
        dev_cal_s = parse_strict_non_negative_int(
            dev_raw.get("calibration_start_seq_idx", 156),
            "development_gamma_selection.calibration_start_seq_idx",
        )
        dev_cal_e = parse_strict_non_negative_int(
            dev_raw.get("calibration_end_seq_idx", 207),
            "development_gamma_selection.calibration_end_seq_idx",
        )
        dev_val_s = parse_strict_non_negative_int(
            dev_raw.get("validation_start_seq_idx", 208),
            "development_gamma_selection.validation_start_seq_idx",
        )
        dev_val_e = parse_strict_non_negative_int(
            dev_raw.get("validation_end_seq_idx", 259),
            "development_gamma_selection.validation_end_seq_idx",
        )
    except ValueError as exc:
        raise UncertaintyError(str(exc)) from exc

    if dev_horizon != 1 or dev_step != 1:
        raise UncertaintyError(
            f"E5 development_gamma_selection requires horizon=1 and origin_step=1, got {(dev_horizon, dev_step)}."
        )
    if not (0 <= dev_tr_s <= dev_tr_e < dev_cal_s <= dev_cal_e < dev_val_s <= dev_val_e):
        raise UncertaintyError(
            "Invalid or overlapping development_gamma_selection chronological blocks: "
            f"train=[{dev_tr_s}, {dev_tr_e}], cal=[{dev_cal_s}, {dev_cal_e}], val=[{dev_val_s}, {dev_val_e}]."
        )

    raw_gammas = dev_raw.get("candidate_gammas", list(CANDIDATE_GAMMAS))
    if not isinstance(raw_gammas, list) or len(raw_gammas) == 0:
        raise UncertaintyError("development_gamma_selection.candidate_gammas must be a non-empty list.")
    cand_gammas: list[float] = []
    seen_g: set[float] = set()
    for idx, g_item in enumerate(raw_gammas):
        g_val = _validate_gamma(g_item, f"development_gamma_selection.candidate_gammas[{idx}]")
        if g_val in seen_g:
            raise UncertaintyError(f"Duplicate candidate gamma in config: {g_val!r}.")
        seen_g.add(g_val)
        cand_gammas.append(g_val)

    lgbm_raw = dev_raw.get("lgbm_config") or {}
    if not isinstance(lgbm_raw, dict):
        raise UncertaintyError("development_gamma_selection.lgbm_config must be a mapping.")
    try:
        lgbm_entity = parse_strict_bool(
            lgbm_raw.get("include_entity_features", False),
            "development_gamma_selection.lgbm_config.include_entity_features",
        )
        lgbm_jobs = parse_strict_positive_int(
            lgbm_raw.get("n_jobs", 1),
            "development_gamma_selection.lgbm_config.n_jobs",
        )
    except ValueError as exc:
        raise UncertaintyError(str(exc)) from exc

    reg_cfg = cfg.get("regime_config") or {}
    if not isinstance(reg_cfg, dict):
        raise UncertaintyError("regime_config must be a mapping when provided.")
    try:
        if "include_exploratory_intersections" in reg_cfg:
            reg_cfg["include_exploratory_intersections"] = parse_strict_bool(
                reg_cfg["include_exploratory_intersections"],
                "regime_config.include_exploratory_intersections",
            )
    except ValueError as exc:
        raise UncertaintyError(str(exc)) from exc

    normalized_dev = {
        "target_column": "retail_price",
        "weeks_per_year": dev_wks,
        "horizon": dev_horizon,
        "origin_step": dev_step,
        "mase_scaling_lag": dev_mase_lag,
        "random_seed": dev_seed,
        "train_start_seq_idx": dev_tr_s,
        "train_end_seq_idx": dev_tr_e,
        "inner_dev_validation_folds": dev_inner_folds,
        "calibration_start_seq_idx": dev_cal_s,
        "calibration_end_seq_idx": dev_cal_e,
        "validation_start_seq_idx": dev_val_s,
        "validation_end_seq_idx": dev_val_e,
        "candidate_gammas": cand_gammas,
        "lgbm_config": {
            "include_entity_features": lgbm_entity,
            "lags": [int(x) for x in lgbm_raw.get("lags", [1, 2, 4, 13, 52])],
            "rolling_windows": [int(w) for w in lgbm_raw.get("rolling_windows", [4, 13])],
            "n_jobs": lgbm_jobs,
            "candidate_params": [dict(p) for p in lgbm_raw.get("candidate_params", [])],
        },
    }

    return {
        "experiment_id": str(cfg.get("experiment_id", "e5_adaptive_conformal")),
        "nominal_coverage": round(1.0 - alpha, 6),
        "alpha": alpha,
        "alpha_init": alpha_init,
        "split_approved": split_approved,
        "split_status": str(cfg.get("split_status", "PROPOSED")),
        "primary_base_model": str(cfg.get("primary_base_model", "pooled_lgbm")),
        "evaluate_all_models": evaluate_all,
        "models": cfg.get("models"),
        "calibration_budget": cal_budget,
        "calibration_selection_mode": cal_mode,
        "negative_bound_policy": neg_policy,
        "gamma_selection_scope": gamma_scope,
        "alpha_state_scope": alpha_scope,
        "development_gamma_selection": normalized_dev,
        "regime_config": reg_cfg,
    }


def run_development_gamma_selection(
    panel_df: pd.DataFrame,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Select global ACI ``gamma`` strictly within pre-260 development windows.

    Methodological Separation (No Leakage):
        1. Truncates ``panel_df`` immediately to ``[train_start .. validation_end]``
           (default ``0..259``) so observations beyond ``validation_end`` (2018–2019)
           cannot enter eligibility checks, features, tuning, calibration residuals, or
           gamma validation.
        2. Slices series strictly to ``[train_start .. train_end]`` (default ``0..155``)
           for Pooled LightGBM inner hyperparameter selection and base-model fitting;
           neither ``calibration_start..calibration_end`` nor ``validation_start..validation_end``
           can influence model parameters.
        3. Generates 1-step-ahead fixed-fit rolling-input forecasts on
           ``[calibration_start .. calibration_end]`` (default ``156..207``) to form
           fixed per-series development calibration residual pools.
        4. Evaluates candidate ``gamma`` values causally on ``[validation_start .. validation_end]``
           (default ``208..259``) without updating the development residual pool.
    """
    dev_cfg = cfg["development_gamma_selection"]
    tr_s = int(dev_cfg["train_start_seq_idx"])
    tr_e = int(dev_cfg["train_end_seq_idx"])
    cal_s = int(dev_cfg["calibration_start_seq_idx"])
    cal_e = int(dev_cfg["calibration_end_seq_idx"])
    val_s = int(dev_cfg["validation_start_seq_idx"])
    val_e = int(dev_cfg["validation_end_seq_idx"])
    alpha = float(cfg["alpha"])
    alpha_init = float(cfg.get("alpha_init", alpha))
    neg_policy = str(cfg["negative_bound_policy"])
    alpha_scope = str(cfg["alpha_state_scope"])
    target_col = str(dev_cfg["target_column"])
    wks_per_yr = int(dev_cfg["weeks_per_year"])

    if "sequential_index" not in panel_df.columns:
        panel_work = prepare_sequential_panel(panel_df, weeks_per_year=wks_per_yr)
    else:
        panel_work = panel_df.copy()

    # CRITICAL LEAKAGE GUARD: Discard all observations > val_e (e.g. 260..363) immediately.
    panel_dev = panel_work.loc[
        (panel_work["sequential_index"] >= tr_s)
        & (panel_work["sequential_index"] <= val_e)
    ].copy()
    if panel_dev.empty:
        raise UncertaintyError(
            f"No rows available inside development window [{tr_s}, {val_e}]."
        )
    max_seq_accessed = int(panel_dev["sequential_index"].max())

    eligible, dev_excluded = assess_series_eligibility(
        panel_dev,
        target_column=target_col,
        expected_start_seq_idx=tr_s,
        expected_end_seq_idx=val_e,
    )
    if not eligible:
        raise UncertaintyError("No eligible complete series inside E5 development window.")

    dev_fit_len = tr_e - tr_s + 1
    fit_records: list[dict[str, Any]] = []
    full_dev_records: list[dict[str, Any]] = []
    for (veg, mkt), grp in sorted(eligible.items()):
        gs = grp.sort_values("sequential_index", kind="mergesort").reset_index(drop=True)
        y_all = gs[target_col].to_numpy(dtype=np.float64)
        wk_all = gs["week_number"].to_numpy(dtype=np.int64)
        yw_all = gs["year_week"].astype(str).tolist()
        fit_records.append(
            {
                "vegetable_type": veg,
                "retail_market": mkt,
                "y": y_all[:dev_fit_len].copy(),
                "week_numbers": wk_all[:dev_fit_len].copy(),
                "year_weeks": yw_all[:dev_fit_len],
            }
        )
        full_dev_records.append(
            {
                "vegetable_type": veg,
                "retail_market": mkt,
                "y": y_all,
                "week_numbers": wk_all,
                "year_weeks": yw_all,
                "seq_idx": gs["sequential_index"].to_numpy(dtype=np.int64),
            }
        )

    lgbm_cfg = dict(dev_cfg["lgbm_config"])
    lags = tuple(int(x) for x in lgbm_cfg["lags"])
    roll_wins = tuple(int(w) for w in lgbm_cfg["rolling_windows"])
    min_hist = max(max(lags), max(roll_wins) if roll_wins else 1, 2)

    try:
        inner_dev_origins = generate_dev_origins(
            0,
            dev_fit_len - 1,
            min_train_history=min_hist + 1,
            n_folds=int(dev_cfg["inner_dev_validation_folds"]),
            horizon=1,
            origin_step=1,
        )
        selected_params, lgbm_selection_table = _select_lgbm_params_dev(
            series_records=fit_records,
            lgbm_cfg=lgbm_cfg,
            dev_origins=inner_dev_origins,
            weeks_per_year=wks_per_yr,
            random_seed=int(dev_cfg["random_seed"]),
            mase_lag=int(dev_cfg["mase_scaling_lag"]),
            train_start_seq_idx=0,
        )
        dev_forecaster = PooledLightGBMForecaster(
            lags=lags,
            rolling_windows=roll_wins,
            weeks_per_year=wks_per_yr,
            include_entity_features=bool(lgbm_cfg["include_entity_features"]),
            random_seed=int(dev_cfg["random_seed"]),
            n_jobs=int(lgbm_cfg["n_jobs"]),
            lgbm_params=selected_params,
        )
        dev_forecaster.fit_pooled(
            series_records=fit_records,
            train_end_seq_idx=dev_fit_len - 1,
            train_start_seq_idx=0,
        )
    except ForecastingError as exc:
        raise UncertaintyError(f"Development LightGBM fitting failed: {exc}") from exc

    dev_cal_origins = generate_expanding_origins(cal_s, cal_e, horizon=1, origin_step=1)
    dev_val_origins = generate_expanding_origins(val_s, val_e, horizon=1, origin_step=1)

    cal_rows: list[dict[str, Any]] = []
    dev_aci_records: list[dict[str, Any]] = []
    for rec in full_dev_records:
        veg = rec["vegetable_type"]
        mkt = rec["retail_market"]
        y = rec["y"]
        wks = rec["week_numbers"]
        yws = rec["year_weeks"]

        cal_res_list: list[float] = []
        for origin, targets in dev_cal_origins:
            t_idx = int(targets[0])
            o_local = origin - tr_s
            t_local = t_idx - tr_s
            yhat = dev_forecaster.predict_one_step(
                y_history=y[: o_local + 1],
                target_week_number=int(wks[t_local]),
                vegetable_type=veg,
                retail_market=mkt,
            )
            act_v = float(y[t_local])
            res_v = abs(act_v - float(yhat))
            cal_res_list.append(res_v)
            cal_rows.append(
                {
                    "model": "pooled_lgbm_dev",
                    "vegetable_type": veg,
                    "retail_market": mkt,
                    "origin_seq_idx": int(origin),
                    "target_seq_idx": int(t_idx),
                    "origin_year_week": str(yws[o_local]),
                    "target_year_week": str(yws[t_local]),
                    "actual": act_v,
                    "predicted": float(yhat),
                    "residual": res_v,
                }
            )

        val_preds: list[float] = []
        val_acts: list[float] = []
        val_meta_rows: list[dict[str, Any]] = []
        for origin, targets in dev_val_origins:
            t_idx = int(targets[0])
            o_local = origin - tr_s
            t_local = t_idx - tr_s
            yhat = dev_forecaster.predict_one_step(
                y_history=y[: o_local + 1],
                target_week_number=int(wks[t_local]),
                vegetable_type=veg,
                retail_market=mkt,
            )
            act_v = float(y[t_local])
            val_preds.append(float(yhat))
            val_acts.append(act_v)
            val_meta_rows.append(
                {
                    "origin_seq_idx": int(origin),
                    "target_seq_idx": int(t_idx),
                    "origin_year_week": str(yws[o_local]),
                    "target_year_week": str(yws[t_local]),
                }
            )

        dev_aci_records.append(
            {
                "vegetable_type": veg,
                "retail_market": mkt,
                "predicted": np.asarray(val_preds, dtype=np.float64),
                "actual": np.asarray(val_acts, dtype=np.float64),
                "calibration_residuals": np.asarray(cal_res_list, dtype=np.float64),
                "meta_rows": val_meta_rows,
            }
        )

    best_gamma, gamma_table = select_aci_gamma_dev(
        dev_aci_records,
        candidate_gammas=dev_cfg["candidate_gammas"],
        alpha_target=alpha,
        scope=alpha_scope,
        negative_bound_policy=neg_policy,
    )

    val_trace_frames: list[pd.DataFrame] = []
    for rec in dev_aci_records:
        df_s = run_series_aci(
            predicted=rec["predicted"],
            actual=rec["actual"],
            calibration_residuals=rec["calibration_residuals"],
            gamma=best_gamma,
            alpha_target=alpha,
            alpha_init=alpha_init,
            negative_bound_policy=neg_policy,
        )
        meta_df = pd.DataFrame(rec["meta_rows"])
        df_s["model"] = "pooled_lgbm_dev"
        df_s["vegetable_type"] = rec["vegetable_type"]
        df_s["retail_market"] = rec["retail_market"]
        df_s["gamma"] = float(best_gamma)
        for col in ("origin_seq_idx", "target_seq_idx", "origin_year_week", "target_year_week"):
            df_s[col] = meta_df[col]
        val_trace_frames.append(df_s)

    dev_gamma_val_df = pd.concat(val_trace_frames, ignore_index=True)
    dev_cal_res_df = pd.DataFrame(cal_rows)
    selection_timestamp_utc = datetime.now(timezone.utc).isoformat()

    return {
        "selected_gamma": float(best_gamma),
        "gamma_selection_table": gamma_table,
        "dev_cal_residuals_df": dev_cal_res_df,
        "dev_gamma_validation_df": dev_gamma_val_df,
        "dev_selected_lgbm_params": selected_params,
        "dev_lgbm_selection_table": lgbm_selection_table,
        "dev_fitted_metadata": dev_forecaster.fitted_metadata,
        "max_seq_idx_accessed": max_seq_accessed,
        "dev_excluded_series": dev_excluded,
        "selection_timestamp_utc": selection_timestamp_utc,
        "dev_boundaries": {
            "train_range": [tr_s, tr_e],
            "calibration_range": [cal_s, cal_e],
            "validation_range": [val_s, val_e],
            "inner_dev_fit_range": [tr_s, tr_s + inner_dev_origins[0][0]],
            "inner_dev_eval_range": [tr_s + inner_dev_origins[0][1][0], tr_s + inner_dev_origins[-1][1][0]],
            "num_cal_residuals_per_series": int(cal_e - cal_s + 1),
            "num_val_steps_per_series": int(val_e - val_s + 1),
        },
    }


def _build_static_vs_adaptive_tables(
    joined_static: pd.DataFrame,
    joined_adaptive: pd.DataFrame,
    *,
    alpha: float,
    selected_gamma: float,
    include_exploratory_intersections: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute matched overall & regime comparisons (`delta = adaptive - static`)."""
    join_cols = [
        "model",
        "vegetable_type",
        "retail_market",
        "origin_seq_idx",
        "target_seq_idx",
    ]
    s_sorted = joined_static.sort_values(join_cols, kind="mergesort").reset_index(drop=True)
    a_sorted = joined_adaptive.sort_values(join_cols, kind="mergesort").reset_index(drop=True)

    if len(s_sorted) != len(a_sorted):
        raise UncertaintyError(
            f"Static ({len(s_sorted)}) and Adaptive ({len(a_sorted)}) interval counts differ."
        )
    for col in join_cols:
        if not s_sorted[col].equals(a_sorted[col]):
            raise UncertaintyError(f"Key alignment mismatch on '{col}' between Static and ACI.")
    for inv_col in ("predicted", "actual"):
        if not np.allclose(
            s_sorted[inv_col].to_numpy(dtype=np.float64),
            a_sorted[inv_col].to_numpy(dtype=np.float64),
            atol=0.0,
            rtol=0.0,
        ):
            raise UncertaintyError(f"Invariant column '{inv_col}' differs between Static and ACI.")
    for reg_col in ("seasonal_regime", "volatility_regime"):
        if not s_sorted[reg_col].equals(a_sorted[reg_col]):
            raise UncertaintyError(f"Regime label '{reg_col}' differs between Static and ACI.")

    def _pair_metrics(df_stat: pd.DataFrame, df_adapt: pd.DataFrame) -> dict[str, Any]:
        ms = summarize_interval_slice(df_stat, alpha=alpha)
        ma = summarize_interval_slice(df_adapt, alpha=alpha)
        diag = summarize_aci_diagnostics(df_adapt)
        return {
            "nominal_coverage": ms["nominal_coverage"],
            "selected_gamma": float(selected_gamma),
            "num_forecasts": ms["num_forecasts"],
            "num_series": ms["num_series"],
            "empirical_coverage_static": ms["empirical_coverage"],
            "signed_coverage_error_static": ms["signed_coverage_error"],
            "absolute_coverage_error_static": ms["absolute_coverage_error"],
            "mean_interval_width_static": ms["mean_interval_width"],
            "median_interval_width_static": ms["median_interval_width"],
            "mean_interval_score_static": ms["mean_interval_score"],
            "median_interval_score_static": ms["median_interval_score"],
            "negative_lower_bound_count_static": ms["negative_lower_bound_count"],
            "empirical_coverage_adaptive": ma["empirical_coverage"],
            "signed_coverage_error_adaptive": ma["signed_coverage_error"],
            "absolute_coverage_error_adaptive": ma["absolute_coverage_error"],
            "mean_interval_width_adaptive": ma["mean_interval_width"],
            "median_interval_width_adaptive": ma["median_interval_width"],
            "mean_interval_score_adaptive": ma["mean_interval_score"],
            "median_interval_score_adaptive": ma["median_interval_score"],
            "negative_lower_bound_count_adaptive": ma["negative_lower_bound_count"],
            "delta_empirical_coverage": round(
                ma["empirical_coverage"] - ms["empirical_coverage"], 6
            ),
            "delta_signed_coverage_error": round(
                ma["signed_coverage_error"] - ms["signed_coverage_error"], 6
            ),
            "delta_absolute_coverage_error": round(
                ma["absolute_coverage_error"] - ms["absolute_coverage_error"], 6
            ),
            "delta_mean_interval_width": round(
                ma["mean_interval_width"] - ms["mean_interval_width"], 4
            ),
            "delta_mean_interval_score": round(
                ma["mean_interval_score"] - ms["mean_interval_score"], 4
            ),
            "mean_alpha_state": diag["mean_alpha_state"],
            "min_alpha_state": diag["min_alpha_state"],
            "max_alpha_state": diag["max_alpha_state"],
            "lower_rank_saturation_count": diag["lower_rank_saturation_count"],
            "upper_rank_saturation_count": diag["upper_rank_saturation_count"],
            "alpha_outside_unit_interval_count": diag["alpha_outside_unit_interval_count"],
            "statistical_significance_status": "DESCRIPTIVE_ONLY_NO_BLOCK_BOOTSTRAP",
        }

    overall_rows: list[dict[str, Any]] = []
    regime_rows: list[dict[str, Any]] = []
    for model_name in sorted(s_sorted["model"].astype(str).unique()):
        gs = s_sorted.loc[s_sorted["model"] == model_name]
        ga = a_sorted.loc[a_sorted["model"] == model_name]
        ov = _pair_metrics(gs, ga)
        overall_rows.append(
            {"model": model_name, "aggregation_level": "overall", "group_value": "ALL", **ov}
        )
        regime_rows.append(
            {"model": model_name, "regime_dimension": "overall", "regime_label": "All", **ov}
        )
        for s_lbl in ("Maha", "Yala"):
            ss = gs.loc[gs["seasonal_regime"] == s_lbl]
            sa = ga.loc[ga["seasonal_regime"] == s_lbl]
            if not ss.empty:
                regime_rows.append(
                    {
                        "model": model_name,
                        "regime_dimension": "seasonal",
                        "regime_label": s_lbl,
                        **_pair_metrics(ss, sa),
                    }
                )
        for v_lbl in ("Low Volatility", "High Volatility"):
            vs = gs.loc[gs["volatility_regime"] == v_lbl]
            va = ga.loc[ga["volatility_regime"] == v_lbl]
            if not vs.empty:
                regime_rows.append(
                    {
                        "model": model_name,
                        "regime_dimension": "volatility",
                        "regime_label": v_lbl,
                        **_pair_metrics(vs, va),
                    }
                )
        if include_exploratory_intersections:
            for s_lbl in ("Maha", "Yala"):
                for v_lbl in ("Low Volatility", "High Volatility"):
                    ist = gs.loc[
                        (gs["seasonal_regime"] == s_lbl) & (gs["volatility_regime"] == v_lbl)
                    ]
                    iad = ga.loc[
                        (ga["seasonal_regime"] == s_lbl) & (ga["volatility_regime"] == v_lbl)
                    ]
                    if not ist.empty:
                        regime_rows.append(
                            {
                                "model": model_name,
                                "regime_dimension": "exploratory_intersection",
                                "regime_label": f"{s_lbl} | {v_lbl}",
                                **_pair_metrics(ist, iad),
                            }
                        )

    return pd.DataFrame(overall_rows), pd.DataFrame(regime_rows)


def run_adaptive_conformal_evaluation(
    *,
    predictions_csv: Path | str,
    config_path: Path | str | None = None,
    config: dict[str, Any] | None = None,
    panel_csv: Path | str | None = None,
    source_metadata_json: Path | str | None = None,
    output_dir: Path | str | None = None,
    allow_proposed_split: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Path]]:
    """Run reproducible Experiment E5: development ``gamma`` selection + Static vs ACI evaluation.

    Parameters:
        predictions_csv: Saved E1 ``forecast_predictions.csv`` path.
        config_path: Optional YAML/JSON E5 configuration file path.
        config: Optional pre-validated E5 config dict (takes precedence over ``config_path``).
        panel_csv: Cleaned panel CSV path (`data/processed/agricultural_prices_cleaned.csv`).
        source_metadata_json: Saved E1 ``run_metadata.json`` path (auto-discovered if omitted).
        output_dir: Target output directory (defaults to a unique timestamped run folder).
        allow_proposed_split: Explicit CLI/API opt-in required when ``split_approved=false``.

    Returns:
        Tuple ``(overall_metrics_df, regime_metrics_df, output_paths_dict)``.
    """
    t0 = time.perf_counter()
    if config is not None:
        cfg = dict(config)
    else:
        cfg_file = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
        cfg = load_adaptive_conformal_config(cfg_file)
    cfg_sha256 = (
        compute_sha256(config_path if config_path is not None else DEFAULT_CONFIG_PATH)
        if config is None and Path(config_path if config_path is not None else DEFAULT_CONFIG_PATH).is_file()
        else None
    )

    pred_path = Path(predictions_csv)
    if not pred_path.is_file():
        raise UncertaintyError(f"Forecast predictions CSV not found: {pred_path}")
    dataset_path = Path(panel_csv) if panel_csv is not None else DEFAULT_CLEANED_CSV
    if not dataset_path.is_file():
        raise UncertaintyError(f"Cleaned panel dataset CSV not found: {dataset_path}")

    if source_metadata_json is not None:
        meta_path = Path(source_metadata_json)
    else:
        cand = pred_path.parent / "run_metadata.json"
        meta_path = cand if cand.is_file() else None

    source_meta: dict[str, Any] = {}
    meta_present = bool(meta_path is not None and meta_path.is_file())
    if meta_present and meta_path is not None:
        source_meta = json.loads(meta_path.read_text(encoding="utf-8"))

    expected_preds_sha = (source_meta.get("output_files_sha256") or {}).get(
        "forecast_predictions_csv"
    )
    try:
        preds_sha, sha_warnings = verify_file_provenance_sha256(
            pred_path, expected_preds_sha, label="forecast_predictions_csv"
        )
    except ValueError as exc:
        raise UncertaintyError(str(exc)) from exc

    dataset_sha_before = compute_file_sha256(dataset_path)
    src_dataset = source_meta.get("dataset", {})
    incomplete_reasons: list[str] = list(sha_warnings)
    if meta_present:
        if not isinstance(src_dataset, dict) or not src_dataset.get("sha256_before"):
            incomplete_reasons.append("Source metadata missing dataset sha256_before checksum.")
        else:
            if str(src_dataset["sha256_before"]) != str(dataset_sha_before):
                raise UncertaintyError(
                    f"Provenance mismatch: source dataset sha256={src_dataset['sha256_before']} "
                    f"differs from panel CSV sha256={dataset_sha_before}."
                )
            if src_dataset.get("sha256_after") and src_dataset["sha256_before"] != src_dataset["sha256_after"]:
                raise UncertaintyError("Source metadata reports mismatched dataset SHA-256 digests.")

    try:
        split_approved, protocol_label, gate_warnings = resolve_protocol_gate(
            source_meta,
            cfg_split_approved=cfg.get("split_approved") if "split_approved" in cfg else None,
            allow_proposed_split=allow_proposed_split,
            source_metadata_present=meta_present,
            incomplete_provenance_reasons=incomplete_reasons,
        )
        cal_budget = parse_strict_positive_int(
            cfg.get("calibration_budget", 52), "calibration_budget"
        )
        evaluate_all = parse_strict_bool(
            cfg.get("evaluate_all_models", False), "evaluate_all_models"
        )
    except ValueError as exc:
        raise UncertaintyError(str(exc)) from exc

    alpha = _validate_alpha_probability(cfg.get("alpha", 0.10), "alpha")
    alpha_init = _validate_alpha_probability(cfg.get("alpha_init", alpha), "alpha_init")
    cal_mode = str(cfg.get("calibration_selection_mode", "latest_chronological"))
    neg_policy = str(cfg.get("negative_bound_policy", "preserve_and_count"))
    primary_model = str(cfg.get("primary_base_model", "pooled_lgbm"))
    requested_models = cfg.get("models")
    if requested_models is None:
        requested_models = None if evaluate_all else [primary_model]

    split_manifest = source_meta.get("split_manifest", {})
    avail_cal_range: tuple[int, int] | None = None
    test_range: tuple[int, int] | None = None
    if isinstance(split_manifest, dict):
        if "horizon" in split_manifest and int(split_manifest["horizon"]) != 1:
            raise UncertaintyError(
                f"Incompatible source horizon={split_manifest['horizon']!r}; expected 1."
            )
        cal_dict = split_manifest.get("calibration_range")
        if isinstance(cal_dict, dict) and {"start", "end"}.issubset(cal_dict):
            avail_cal_range = (int(cal_dict["start"]), int(cal_dict["end"]))
        tst_dict = split_manifest.get("test_range")
        if isinstance(tst_dict, dict) and {"start", "end"}.issubset(tst_dict):
            test_range = (int(tst_dict["start"]), int(tst_dict["end"]))

    predictions_df = pd.read_csv(pred_path, float_precision="round_trip")
    if "target" in predictions_df.columns:
        targets_present = sorted(set(predictions_df["target"].astype(str)))
        if targets_present != ["retail_price"]:
            raise UncertaintyError(
                f"Expected primary target ['retail_price'] in predictions, got {targets_present}."
            )
    if avail_cal_range is None:
        cal_rows = predictions_df.loc[
            predictions_df["evaluation_split"] == "calibration", "target_seq_idx"
        ]
        if cal_rows.empty:
            raise UncertaintyError("Predictions CSV contains no calibration observations.")
        avail_cal_range = (int(cal_rows.min()), int(cal_rows.max()))

    dev_val_end = int(cfg["development_gamma_selection"]["validation_end_seq_idx"])
    if dev_val_end >= avail_cal_range[0]:
        raise UncertaintyError(
            f"Development gamma validation end ({dev_val_end}) must strictly precede "
            f"evaluation calibration window {avail_cal_range}."
        )

    try:
        cal_manifest = resolve_calibration_window(
            avail_cal_range, calibration_budget=cal_budget, selection_mode=cal_mode
        )
    except ValueError as exc:
        raise UncertaintyError(str(exc)) from exc

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"aci_{stamp}_{uuid.uuid4().hex[:6]}"
    out_dir = Path(output_dir) if output_dir is not None else DEFAULT_OUTPUT_ROOT / "runs" / run_id
    if (out_dir / "run_metadata.json").exists():
        raise UncertaintyError(
            f"Overwrite protection: existing run_metadata.json found in {out_dir}."
        )
    out_dir.mkdir(parents=True, exist_ok=True)

    panel_df = pd.read_csv(dataset_path, float_precision="round_trip")
    if "sequential_index" not in panel_df.columns:
        wks = int(cfg["development_gamma_selection"]["weeks_per_year"])
        base_year = int(panel_df["year"].min())
        panel_df["sequential_index"] = (
            (panel_df["year"].astype(int) - base_year) * wks
            + (panel_df["week_number"].astype(int) - 1)
        ).astype("int64")

    # Step 1: Select global gamma strictly inside pre-260 development window
    dev_sel = run_development_gamma_selection(panel_df, cfg)
    selected_gamma = float(dev_sel["selected_gamma"])

    # Step 2: Run Static Split Conformal on exact eligible calibration & test predictions
    cal_residuals_df, _, static_intervals_df, static_exclusions = calibrate_static_conformal(
        predictions_df,
        models=requested_models,
        alpha=alpha,
        expected_calibration_samples=cal_budget,
        available_calibration_range=avail_cal_range,
        expected_test_range=test_range,
        calibration_selection_mode=cal_mode,
        negative_bound_policy=neg_policy,
    )

    # Step 3: Run Adaptive Conformal Inference over exact SAME eligible series, fixed
    # calibration residuals, and chronological test forecast origins
    adaptive_frames: list[pd.DataFrame] = []
    for (model_name, veg, mkt), test_grp in static_intervals_df.groupby(
        ["model", "vegetable_type", "retail_market"], sort=True
    ):
        cal_grp = cal_residuals_df.loc[
            (cal_residuals_df["model"] == model_name)
            & (cal_residuals_df["vegetable_type"] == veg)
            & (cal_residuals_df["retail_market"] == mkt)
        ].sort_values("target_seq_idx", kind="mergesort")
        test_sorted = test_grp.sort_values("target_seq_idx", kind="mergesort").reset_index(drop=True)

        aci_out = run_series_aci(
            predicted=test_sorted["predicted"].to_numpy(dtype=np.float64),
            actual=test_sorted["actual"].to_numpy(dtype=np.float64),
            calibration_residuals=cal_grp["residual"].to_numpy(dtype=np.float64),
            gamma=selected_gamma,
            alpha_target=alpha,
            alpha_init=alpha_init,
            negative_bound_policy=neg_policy,
        )
        merged = test_sorted[
            [
                col
                for col in (
                    "target",
                    "evaluation_split",
                    "vegetable_type",
                    "retail_market",
                    "model",
                    "origin_seq_idx",
                    "target_seq_idx",
                    "origin_year_week",
                    "target_year_week",
                    "status",
                    "error_message",
                    "included_in_common_eval",
                )
                if col in test_sorted.columns
            ]
        ].copy()
        merged["method"] = "adaptive_conformal_inference"
        merged["gamma"] = float(selected_gamma)
        merged["alpha"] = float(alpha)
        merged["alpha_init"] = float(alpha_init)
        merged["nominal_coverage"] = round(1.0 - alpha, 6)
        merged["n_calibration"] = int(len(cal_grp))
        for col in aci_out.columns:
            merged[col] = aci_out[col].to_numpy()
        adaptive_frames.append(merged)

    adaptive_intervals_df = pd.concat(adaptive_frames, ignore_index=True)

    # Step 4: Join both Static and Adaptive intervals with frozen pre-test market regimes
    reg_cfg = cfg.get("regime_config") or {}
    train_start = int(reg_cfg.get("train_start_seq_idx", 0))
    train_end = int(reg_cfg.get("train_end_seq_idx", 259))
    win_ret = int(reg_cfg.get("window_returns", 13))
    ddof = int(reg_cfg.get("ddof", 1))
    include_expl = bool(reg_cfg.get("include_exploratory_intersections", True))

    if int(static_intervals_df["target_seq_idx"].min()) <= train_end:
        raise UncertaintyError(
            f"Evaluation targets overlap training volatility cutoff {train_end}."
        )

    from agriprice_uq.regimes.evaluation import join_intervals_with_regimes
    from agriprice_uq.regimes.seasonal import classify_seasonal_regimes
    from agriprice_uq.regimes.volatility import compute_series_volatility_regimes

    seasonal_df, seasonal_val = classify_seasonal_regimes(panel_df)
    vol_df, _, vol_excl = compute_series_volatility_regimes(
        panel_df,
        target_column=str(reg_cfg.get("target_column", "retail_price")),
        window_returns=win_ret,
        ddof=ddof,
        train_start_seq_idx=train_start,
        train_end_seq_idx=train_end,
    )
    joined_static, join_excl_static = join_intervals_with_regimes(
        static_intervals_df, seasonal_df, vol_df
    )
    joined_adaptive, join_excl_adaptive = join_intervals_with_regimes(
        adaptive_intervals_df, seasonal_df, vol_df
    )
    if join_excl_static or join_excl_adaptive:
        raise UncertaintyError(
            f"Unexpected unmatched regime records: static={len(join_excl_static)}, aci={len(join_excl_adaptive)}."
        )

    overall_df, regime_df = _build_static_vs_adaptive_tables(
        joined_static,
        joined_adaptive,
        alpha=alpha,
        selected_gamma=selected_gamma,
        include_exploratory_intersections=include_expl,
    )

    trace_cols = [
        c
        for c in (
            "model",
            "vegetable_type",
            "retail_market",
            "origin_seq_idx",
            "target_seq_idx",
            "origin_year_week",
            "target_year_week",
            "seasonal_regime",
            "volatility_regime",
            "step_index",
            "gamma",
            "alpha_before_update",
            "alpha_after_update",
            "unclipped_rank_k",
            "conformal_rank_k",
            "rank_clipped_low",
            "rank_clipped_high",
            "rank_at_lower_boundary",
            "rank_at_upper_boundary",
            "alpha_below_zero",
            "alpha_above_one",
            "alpha_outside_unit_interval",
            "quantile_q",
            "covered",
            "miscoverage_error",
        )
        if c in joined_adaptive.columns
    ]
    traces_df = joined_adaptive[trace_cols].copy()

    # Build rich saturation diagnostics across overall & regimes
    sat_overall = summarize_aci_diagnostics(joined_adaptive)
    sat_by_season = {
        lbl: summarize_aci_diagnostics(
            joined_adaptive.loc[joined_adaptive["seasonal_regime"] == lbl]
        )
        for lbl in ("Maha", "Yala")
        if not joined_adaptive.loc[joined_adaptive["seasonal_regime"] == lbl].empty
    }
    sat_by_vol = {
        lbl: summarize_aci_diagnostics(
            joined_adaptive.loc[joined_adaptive["volatility_regime"] == lbl]
        )
        for lbl in ("Low Volatility", "High Volatility")
        if not joined_adaptive.loc[joined_adaptive["volatility_regime"] == lbl].empty
    }
    series_diag_rows: list[dict[str, Any]] = []
    for (m_name, veg, mkt), grp in joined_adaptive.groupby(
        ["model", "vegetable_type", "retail_market"], sort=True
    ):
        sd = summarize_aci_diagnostics(grp)
        series_diag_rows.append(
            {
                "model": str(m_name),
                "vegetable_type": str(veg),
                "retail_market": str(mkt),
                "min_alpha_state": sd["min_alpha_state"],
                "max_alpha_state": sd["max_alpha_state"],
                "upper_rank_saturation_count": sd["upper_rank_saturation_count"],
                "lower_rank_saturation_count": sd["lower_rank_saturation_count"],
                "alpha_below_zero_count": sd["alpha_below_zero_count"],
                "max_consecutive_miscoverage_streak": sd["max_consecutive_miscoverage_streak"],
            }
        )
    series_diag_rows.sort(
        key=lambda r: (
            -r["max_consecutive_miscoverage_streak"],
            -r["upper_rank_saturation_count"],
            r["min_alpha_state"],
        )
    )
    saturation_payload = _to_json_safe(
        {
            "overall": sat_overall,
            "by_seasonal_regime": sat_by_season,
            "by_volatility_regime": sat_by_vol,
            "series_with_alpha_below_zero": sum(
                1 for r in series_diag_rows if r["alpha_below_zero_count"] > 0
            ),
            "series_with_upper_saturation": sum(
                1 for r in series_diag_rows if r["upper_rank_saturation_count"] > 0
            ),
            "top_repeated_undercoverage_series": series_diag_rows[:15],
        }
    )

    dataset_sha_after = compute_file_sha256(dataset_path)
    if dataset_sha_before != dataset_sha_after:
        raise UncertaintyError("Cleaned panel dataset SHA-256 changed unexpectedly.")

    # Write all 13 required output files
    p_gamma_sel = out_dir / "gamma_selection_results.csv"
    p_dev_cal = out_dir / "development_calibration_residuals.csv"
    p_dev_val = out_dir / "development_gamma_validation.csv"
    p_static_int = out_dir / "static_prediction_intervals.csv"
    p_adapt_int = out_dir / "adaptive_prediction_intervals.csv"
    p_overall = out_dir / "comparative_overall_metrics.csv"
    p_regime = out_dir / "comparative_regime_metrics.csv"
    p_traces = out_dir / "adaptive_state_traces.csv"
    p_sat = out_dir / "saturation_diagnostics.json"
    p_excl = out_dir / "exclusions.json"
    p_cfg = out_dir / "config_snapshot.yaml"
    p_meta = out_dir / "run_metadata.json"
    p_summary = out_dir / "e5_experiment_summary.md"

    dev_sel["gamma_selection_table"].to_csv(p_gamma_sel, index=False)
    dev_sel["dev_cal_residuals_df"].to_csv(p_dev_cal, index=False)
    dev_sel["dev_gamma_validation_df"].to_csv(p_dev_val, index=False)
    joined_static.to_csv(p_static_int, index=False)
    joined_adaptive.to_csv(p_adapt_int, index=False)
    overall_df.to_csv(p_overall, index=False)
    regime_df.to_csv(p_regime, index=False)
    traces_df.to_csv(p_traces, index=False)
    p_cfg.write_text(yaml.safe_dump(_to_json_safe(cfg), sort_keys=False), encoding="utf-8")

    exclusions_payload = _to_json_safe(
        {
            "development_excluded_series": dev_sel["dev_excluded_series"],
            "evaluation_calibration_exclusions": static_exclusions,
            "volatility_threshold_exclusions": vol_excl,
            "join_exclusions_static": join_excl_static,
            "join_exclusions_adaptive": join_excl_adaptive,
        }
    )
    with p_sat.open("w", encoding="utf-8") as handle:
        json.dump(saturation_payload, handle, indent=2, allow_nan=False)
        handle.write("\n")
    with p_excl.open("w", encoding="utf-8") as handle:
        json.dump(exclusions_payload, handle, indent=2, allow_nan=False)
        handle.write("\n")

    md_lines = [
        f"# AgriPrice-UQ — E5 Static vs Adaptive Conformal Inference ({protocol_label})",
        "",
        f"- **Run ID:** `{run_id}` (v`{ADAPTIVE_CONFORMAL_EVAL_VERSION}`)",
        f"- **Governance Status:** `split_approved={split_approved}` | `D-08 = PROPOSED / OPEN`",
        f"- **Source Forecast Run:** `{source_meta.get('run_id', 'UNKNOWN')}` (`primary_base_model={primary_model}`)",
        f"- **Pre-260 Dev Boundaries:** `train={dev_sel['dev_boundaries']['train_range']}`, `cal_pool={dev_sel['dev_boundaries']['calibration_range']}`, `gamma_val={dev_sel['dev_boundaries']['validation_range']}` (`max_seq_idx_accessed={dev_sel['max_seq_idx_accessed']}`)",
        f"- **Selected Global Gamma:** `{selected_gamma}` (`gamma_selection_scope=global_pooled_dev`, `alpha_state_scope={cfg['alpha_state_scope']}`)",
        "- **Theoretical Caveat:** Because fixed `52`-residual pools clamp conformal ranks strictly inside `[1, 52]`, this ACI implementation does not automatically inherit unclipped Gibbs & Candès (2021) asymptotic coverage guarantees.",
        "",
        "## Development Gamma Selection (`208..259`)",
        "",
        "| Gamma | Coverage | Abs Cov Error | Mean Width | Mean Interval Score | Alpha `[min, max]` | Upper Saturation Count |",
        "| ---: | ---: | ---: | ---: | ---: | --- | ---: |",
    ]
    for row in dev_sel["gamma_selection_table"].to_dict(orient="records"):
        md_lines.append(
            f"| {row['gamma']:.3f} | {row['empirical_coverage']:.6f} | {row['absolute_coverage_error']:.6f} | "
            f"{row['mean_interval_width']:.4f} | {row['mean_interval_score']:.4f} | "
            f"[{row['min_alpha_state']:.4f}, {row['max_alpha_state']:.4f}] | {row['upper_rank_saturation_count']} |"
        )
    md_lines.extend(
        [
            "",
            "## Static vs Adaptive Test Comparison (`delta = adaptive - static`, `312..363`)",
            "",
            "| Model | Regime | N | Cov (Static) | Cov (ACI) | Delta Cov | Width (Static) | Width (ACI) | Delta Width | IS (Static) | IS (ACI) | Delta IS |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in regime_df.loc[
        regime_df["regime_dimension"].isin(["overall", "seasonal", "volatility"])
    ].to_dict(orient="records"):
        md_lines.append(
            f"| `{row['model']}` | `{row['regime_label']}` | {row['num_forecasts']} | "
            f"{row['empirical_coverage_static']:.6f} | {row['empirical_coverage_adaptive']:.6f} | "
            f"{row['delta_empirical_coverage']:+.6f} | {row['mean_interval_width_static']:.4f} | "
            f"{row['mean_interval_width_adaptive']:.4f} | {row['delta_mean_interval_width']:+.4f} | "
            f"{row['mean_interval_score_static']:.4f} | {row['mean_interval_score_adaptive']:.4f} | "
            f"{row['delta_mean_interval_score']:+.4f} |"
        )
    p_summary.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    runtime_seconds = round(time.perf_counter() - t0, 4)
    all_warnings = list(gate_warnings)
    run_meta = _to_json_safe(
        {
            "run_id": run_id,
            "pipeline_version": ADAPTIVE_CONFORMAL_EVAL_VERSION,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "protocol_label": protocol_label,
            "split_approved": split_approved,
            "d08_governance_status": "PROPOSED / OPEN",
            "allow_proposed_split_override": bool(allow_proposed_split),
            "config_sha256": cfg_sha256,
            "source_forecast_run_id": source_meta.get("run_id"),
            "source_git_commit": source_meta.get("git_commit"),
            "source_predictions_csv": str(pred_path),
            "source_predictions_sha256": preds_sha,
            "source_metadata_json": str(meta_path) if meta_present and meta_path is not None else None,
            "source_metadata_sha256": (
                compute_file_sha256(meta_path) if meta_present and meta_path is not None else None
            ),
            "dataset_csv": str(dataset_path),
            "dataset_sha256": dataset_sha_before,
            "dataset_unmodified": dataset_sha_before == dataset_sha_after,
            "alpha": alpha,
            "alpha_init": alpha_init,
            "nominal_coverage": round(1.0 - alpha, 6),
            "primary_base_model": primary_model,
            "negative_bound_policy": neg_policy,
            "gamma_selection_scope": cfg["gamma_selection_scope"],
            "alpha_state_scope": cfg["alpha_state_scope"],
            "selected_gamma": selected_gamma,
            "selection_timestamp_utc": dev_sel["selection_timestamp_utc"],
            "development_gamma_selection_details": {
                "boundaries": dev_sel["dev_boundaries"],
                "max_seq_idx_accessed": dev_sel["max_seq_idx_accessed"],
                "dev_prediction_source": "PooledLightGBMForecaster(fitted strictly on development train_range [0..155], rolling pre-origin inputs)",
                "dev_calibration_residuals_source": "development_calibration_residuals.csv (residuals from sequential targets [156..207])",
                "candidate_gammas": cfg["development_gamma_selection"]["candidate_gammas"],
                "selection_metric_order": [
                    "mean_interval_score",
                    "absolute_coverage_error",
                    "gamma",
                ],
                "dev_selected_lgbm_params": dev_sel["dev_selected_lgbm_params"],
                "dev_lgbm_selection_table": dev_sel["dev_lgbm_selection_table"],
                "dev_fitted_metadata": dev_sel["dev_fitted_metadata"],
            },
            "evaluation_boundaries": {
                "calibration_manifest": cal_manifest,
                "test_range": list(test_range)
                if test_range is not None
                else [
                    int(joined_static["target_seq_idx"].min()),
                    int(joined_static["target_seq_idx"].max()),
                ],
            },
            "seasonal_validation": seasonal_val,
            "provenance_warnings": all_warnings,
            "runtime_seconds": runtime_seconds,
            **_collect_git_and_packages(),
            "output_files_sha256": {
                "gamma_selection_results_csv": compute_file_sha256(p_gamma_sel),
                "development_calibration_residuals_csv": compute_file_sha256(p_dev_cal),
                "development_gamma_validation_csv": compute_file_sha256(p_dev_val),
                "static_prediction_intervals_csv": compute_file_sha256(p_static_int),
                "adaptive_prediction_intervals_csv": compute_file_sha256(p_adapt_int),
                "comparative_overall_metrics_csv": compute_file_sha256(p_overall),
                "comparative_regime_metrics_csv": compute_file_sha256(p_regime),
                "adaptive_state_traces_csv": compute_file_sha256(p_traces),
                "saturation_diagnostics_json": compute_file_sha256(p_sat),
                "exclusions_json": compute_file_sha256(p_excl),
                "config_snapshot_yaml": compute_file_sha256(p_cfg),
                "e5_experiment_summary_md": compute_file_sha256(p_summary),
            },
        }
    )
    with p_meta.open("w", encoding="utf-8") as handle:
        json.dump(run_meta, handle, indent=2, allow_nan=False)
        handle.write("\n")

    output_paths = {
        "gamma_selection_results_csv": p_gamma_sel,
        "development_calibration_residuals_csv": p_dev_cal,
        "development_gamma_validation_csv": p_dev_val,
        "static_prediction_intervals_csv": p_static_int,
        "adaptive_prediction_intervals_csv": p_adapt_int,
        "comparative_overall_metrics_csv": p_overall,
        "comparative_regime_metrics_csv": p_regime,
        "adaptive_state_traces_csv": p_traces,
        "saturation_diagnostics_json": p_sat,
        "exclusions_json": p_excl,
        "config_snapshot_yaml": p_cfg,
        "run_metadata_json": p_meta,
        "e5_experiment_summary_md": p_summary,
    }
    return overall_df, regime_df, output_paths
