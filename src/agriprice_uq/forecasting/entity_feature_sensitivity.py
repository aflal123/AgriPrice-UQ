"""Development-only sensitivity comparison for Pooled LightGBM entity identifiers (D-03).

Evaluates ``include_entity_features=False`` vs ``include_entity_features=True`` strictly inside
pre-test training indices ``[train_start_seq_idx .. train_end_seq_idx]`` (default ``0..259``).
Observations beyond ``train_end_seq_idx`` (including 2018 calibration and 2019 test) never
enter eligibility checks, feature construction, parameter tuning, or comparison metrics.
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

from agriprice_uq.data.preprocessing import InvalidDatasetError
from agriprice_uq.forecasting.base import ForecastingError
from agriprice_uq.forecasting.evaluation import compute_forecast_metrics
from agriprice_uq.forecasting.pipeline import _select_lgbm_params_dev
from agriprice_uq.forecasting.pooled_lgbm import PooledLightGBMForecaster
from agriprice_uq.forecasting.validation import (
    assess_series_eligibility,
    generate_dev_origins,
    prepare_sequential_panel,
)
from agriprice_uq.experiment_protocol_validation import (
    PROTOCOL_APPROVED_LABEL,
    PROTOCOL_PROPOSED_LABEL,
    compute_sha256,
    parse_strict_bool,
    parse_strict_non_negative_int,
    parse_strict_positive_int,
)


ENTITY_SENSITIVITY_VERSION = "1.0.0-dev-entity-sensitivity"
DEFAULT_CONFIG_PATH = Path("configs") / "dev_entity_feature_sensitivity.yaml"
DEFAULT_CLEANED_CSV = Path("data") / "processed" / "agricultural_prices_cleaned.csv"
DEFAULT_OUTPUT_ROOT = Path("results") / "forecasting" / "dev_entity_sensitivity"


def _to_json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return None if not np.isfinite(val) else val
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _collect_git_and_packages() -> dict[str, Any]:
    pkg_versions: dict[str, str] = {}
    for pkg in ("pandas", "numpy", "lightgbm", "pyyaml"):
        try:
            pkg_versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            pkg_versions[pkg] = "not_installed"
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
        "package_versions": pkg_versions,
        "git_commit": git_commit,
        "git_dirty": git_dirty,
    }


def load_entity_sensitivity_config(config_path: Path | str | None = None) -> dict[str, Any]:
    """Load and strictly validate YAML/JSON config for pre-test entity sensitivity."""
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    if not path.is_file():
        raise ForecastingError(f"Entity sensitivity config not found: {path}")
    raw_text = path.read_text(encoding="utf-8")
    cfg = (
        yaml.safe_load(raw_text)
        if path.suffix.lower() in (".yaml", ".yml")
        else json.loads(raw_text)
    )
    if not isinstance(cfg, dict):
        raise ForecastingError(f"Config at {path} must deserialize to a mapping.")
    if str(cfg.get("primary_target", "")) != "retail_price":
        raise ForecastingError("Entity sensitivity primary_target must be 'retail_price'.")

    try:
        split_approved = parse_strict_bool(cfg.get("split_approved", False), "split_approved")
        weeks_per_year = parse_strict_positive_int(cfg.get("weeks_per_year", 52), "weeks_per_year")
        horizon = parse_strict_positive_int(cfg.get("horizon", 1), "horizon")
        origin_step = parse_strict_positive_int(cfg.get("origin_step", 1), "origin_step")
        train_start = parse_strict_non_negative_int(
            cfg.get("train_start_seq_idx", 0), "train_start_seq_idx"
        )
        train_end = parse_strict_non_negative_int(
            cfg.get("train_end_seq_idx", 259), "train_end_seq_idx"
        )
        dev_folds = parse_strict_positive_int(
            cfg.get("dev_validation_folds", 26), "dev_validation_folds"
        )
        mase_lag = parse_strict_positive_int(cfg.get("mase_scaling_lag", 1), "mase_scaling_lag")
        seed = parse_strict_non_negative_int(cfg.get("random_seed", 42), "random_seed")
        n_jobs = parse_strict_positive_int(cfg.get("n_jobs", 1), "n_jobs")
    except ValueError as exc:
        raise ForecastingError(str(exc)) from exc

    if horizon != 1 or origin_step != 1:
        raise ForecastingError(f"Requires horizon=1 and origin_step=1, got {(horizon, origin_step)}.")
    if train_start >= train_end:
        raise ForecastingError(
            f"train_start_seq_idx ({train_start}) must be < train_end_seq_idx ({train_end})."
        )

    raw_conditions = cfg.get("conditions", [False, True])
    if not isinstance(raw_conditions, list) or len(raw_conditions) != 2:
        raise ForecastingError("conditions must be a 2-element list [false, true].")
    try:
        parsed_conds = [parse_strict_bool(c, f"conditions[{i}]") for i, c in enumerate(raw_conditions)]
    except ValueError as exc:
        raise ForecastingError(str(exc)) from exc
    if set(parsed_conds) != {False, True}:
        raise ForecastingError(f"conditions must contain both False and True, got {parsed_conds!r}.")

    return {
        "experiment_id": str(cfg.get("experiment_id", "dev_entity_feature_sensitivity")),
        "primary_target": "retail_price",
        "split_approved": split_approved,
        "split_status": str(cfg.get("split_status", "PROPOSED")),
        "weeks_per_year": weeks_per_year,
        "horizon": horizon,
        "origin_step": origin_step,
        "train_start_seq_idx": train_start,
        "train_end_seq_idx": train_end,
        "dev_validation_folds": dev_folds,
        "mase_scaling_lag": mase_lag,
        "random_seed": seed,
        "lags": [int(x) for x in cfg.get("lags", [1, 2, 4, 13, 52])],
        "rolling_windows": [int(w) for w in cfg.get("rolling_windows", [4, 13])],
        "n_jobs": n_jobs,
        "candidate_params": list(cfg.get("candidate_params", [])),
        "conditions": [False, True],
    }


def _evaluate_condition_dev(
    *,
    series_records: list[dict[str, Any]],
    dev_origins: list[tuple[int, list[int]]],
    cfg: dict[str, Any],
    include_entity_features: bool,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run strictly pre-test hyperparameter selection and evaluation for one entity toggle."""
    lags = tuple(cfg["lags"])
    rolling_windows = tuple(cfg["rolling_windows"])
    weeks_per_year = int(cfg["weeks_per_year"])
    random_seed = int(cfg["random_seed"])
    mase_lag = int(cfg["mase_scaling_lag"])
    n_jobs = int(cfg["n_jobs"])
    train_start = int(cfg["train_start_seq_idx"])

    lgbm_cfg = {
        "lags": list(lags),
        "rolling_windows": list(rolling_windows),
        "include_entity_features": bool(include_entity_features),
        "n_jobs": n_jobs,
        "candidate_params": cfg["candidate_params"],
    }
    selected_params, selection_table = _select_lgbm_params_dev(
        series_records=series_records,
        lgbm_cfg=lgbm_cfg,
        dev_origins=dev_origins,
        weeks_per_year=weeks_per_year,
        random_seed=random_seed,
        mase_lag=mase_lag,
        train_start_seq_idx=train_start,
    )

    dev_fit_end = int(dev_origins[0][0])
    forecaster = PooledLightGBMForecaster(
        lags=lags,
        rolling_windows=rolling_windows,
        weeks_per_year=weeks_per_year,
        include_entity_features=include_entity_features,
        random_seed=random_seed,
        n_jobs=n_jobs,
        lgbm_params=selected_params,
    )
    forecaster.fit_pooled(
        series_records=series_records,
        train_end_seq_idx=dev_fit_end,
        train_start_seq_idx=train_start,
    )

    pred_rows: list[dict[str, Any]] = []
    series_rows: list[dict[str, Any]] = []
    for rec in series_records:
        veg = str(rec["vegetable_type"])
        mkt = str(rec["retail_market"])
        y = rec["y"]
        wk_nums = rec["week_numbers"]
        yr_wks = rec["year_weeks"]

        y_true_vals: list[float] = []
        y_pred_vals: list[float] = []
        for origin, targets in dev_origins:
            t_idx = int(targets[0])
            yhat = forecaster.predict_one_step(
                y_history=y[: origin + 1],
                target_week_number=int(wk_nums[t_idx]),
                vegetable_type=veg,
                retail_market=mkt,
            )
            actual_val = float(y[t_idx])
            y_true_vals.append(actual_val)
            y_pred_vals.append(float(yhat))
            pred_rows.append(
                {
                    "condition_entity_features": bool(include_entity_features),
                    "vegetable_type": veg,
                    "retail_market": mkt,
                    "origin_seq_idx": int(origin),
                    "target_seq_idx": int(t_idx),
                    "origin_year_week": str(yr_wks[origin]),
                    "target_year_week": str(yr_wks[t_idx]),
                    "actual": actual_val,
                    "predicted": float(yhat),
                    "abs_error": abs(actual_val - float(yhat)),
                }
            )

        metrics = compute_forecast_metrics(
            np.asarray(y_true_vals, dtype=np.float64),
            np.asarray(y_pred_vals, dtype=np.float64),
            y_train=y[train_start : dev_fit_end + 1],
            mase_lag=mase_lag,
        )
        series_rows.append(
            {
                "condition_entity_features": bool(include_entity_features),
                "vegetable_type": veg,
                "retail_market": mkt,
                "num_predictions": len(y_true_vals),
                "mae": metrics["mae"],
                "mase": metrics["mase"],
                "rmse": metrics["rmse"],
                "smape": metrics["smape"],
                "mase_scaling_lag": mase_lag,
            }
        )

    sel_df = pd.DataFrame(selection_table)
    preds_df = pd.DataFrame(pred_rows)
    series_df = pd.DataFrame(series_rows)
    info = {
        "include_entity_features": bool(include_entity_features),
        "selected_params": dict(selected_params),
        "fitted_metadata": forecaster.fitted_metadata,
        "dev_fit_end_seq_idx": dev_fit_end,
        "num_dev_predictions": int(len(preds_df)),
        "num_series": int(len(series_df)),
    }
    return info, sel_df, preds_df, series_df


def run_dev_entity_feature_sensitivity(
    *,
    input_csv: Path | str | None = None,
    config_path: Path | str | None = None,
    output_dir: Path | str | None = None,
    run_id: str | None = None,
    allow_proposed_split: bool = False,
) -> tuple[pd.DataFrame, dict[str, Path]]:
    """Compare ``include_entity_features=False`` vs ``True`` strictly inside pre-test development indices."""
    t0 = time.perf_counter()
    cfg = load_entity_sensitivity_config(config_path)

    if not cfg["split_approved"] and not allow_proposed_split:
        raise ForecastingError(
            "Chronological split_approved=false; pass allow_proposed_split=True / --allow-proposed-split "
            "for diagnostic development-only sensitivity execution."
        )
    protocol_label = (
        PROTOCOL_APPROVED_LABEL if cfg["split_approved"] else PROTOCOL_PROPOSED_LABEL
    )

    csv_path = Path(input_csv) if input_csv is not None else DEFAULT_CLEANED_CSV
    if not csv_path.is_file():
        raise InvalidDatasetError(f"Input cleaned dataset not found: {csv_path}")
    sha_before = compute_sha256(csv_path)

    raw_df = pd.read_csv(csv_path, float_precision="round_trip")
    if raw_df.empty:
        raise InvalidDatasetError(f"Cleaned dataset is empty: {csv_path}")
    if cfg["primary_target"] not in raw_df.columns:
        raise ForecastingError(f"Target column {cfg['primary_target']!r} missing from {csv_path}.")
    panel_full = prepare_sequential_panel(raw_df, weeks_per_year=cfg["weeks_per_year"])

    train_start = int(cfg["train_start_seq_idx"])
    train_end = int(cfg["train_end_seq_idx"])

    # CRITICAL LEAKAGE GUARD: Discard all observations beyond train_end_seq_idx BEFORE
    # eligibility checks, scaling, feature generation, or development rolling validation.
    panel_dev_only = panel_full.loc[
        (panel_full["sequential_index"] >= train_start)
        & (panel_full["sequential_index"] <= train_end)
    ].copy()
    if panel_dev_only.empty:
        raise ForecastingError(
            f"No rows present in pre-test development window [{train_start}, {train_end}]."
        )
    max_seq_accessed = int(panel_dev_only["sequential_index"].max())

    eligible, excluded_series = assess_series_eligibility(
        panel_dev_only,
        target_column=cfg["primary_target"],
        expected_start_seq_idx=train_start,
        expected_end_seq_idx=train_end,
    )
    if not eligible:
        raise ForecastingError("No eligible series available for development sensitivity analysis.")

    series_records: list[dict[str, Any]] = []
    for (veg, mkt), grp in sorted(eligible.items()):
        series_records.append(
            {
                "vegetable_type": veg,
                "retail_market": mkt,
                "seq_idx": grp["sequential_index"].to_numpy(dtype=np.int64),
                "week_numbers": grp["week_number"].to_numpy(dtype=np.int64),
                "year_weeks": grp["year_week"].astype(str).tolist(),
                "y": grp[cfg["primary_target"]].to_numpy(dtype=np.float64),
            }
        )

    min_hist = max(max(cfg["lags"]), max(cfg["rolling_windows"]) if cfg["rolling_windows"] else 1, 2)
    dev_origins = generate_dev_origins(
        train_start,
        train_end,
        min_train_history=min_hist + 1,
        n_folds=cfg["dev_validation_folds"],
        horizon=cfg["horizon"],
        origin_step=cfg["origin_step"],
    )

    info_false, sel_false, preds_false, series_false = _evaluate_condition_dev(
        series_records=series_records,
        dev_origins=dev_origins,
        cfg=cfg,
        include_entity_features=False,
    )
    info_true, sel_true, preds_true, series_true = _evaluate_condition_dev(
        series_records=series_records,
        dev_origins=dev_origins,
        cfg=cfg,
        include_entity_features=True,
    )

    # Verify exact forecast-origin alignment and identical actual observations across conditions
    join_cols = ["vegetable_type", "retail_market", "origin_seq_idx", "target_seq_idx"]
    paired_preds = preds_false.merge(
        preds_true,
        on=join_cols,
        how="inner",
        suffixes=("_entity_false", "_entity_true"),
        validate="one_to_one",
    )
    if len(paired_preds) != len(preds_false) or len(paired_preds) != len(preds_true):
        raise ForecastingError(
            "Development prediction alignment mismatch between entity_false and entity_true."
        )
    if not np.allclose(
        paired_preds["actual_entity_false"].to_numpy(dtype=np.float64),
        paired_preds["actual_entity_true"].to_numpy(dtype=np.float64),
        atol=0.0,
        rtol=0.0,
    ):
        raise ForecastingError("Actual values differ between entity_false and entity_true.")

    paired_series = series_false.merge(
        series_true,
        on=["vegetable_type", "retail_market"],
        how="inner",
        suffixes=("_entity_false", "_entity_true"),
        validate="one_to_one",
    )
    for metric in ("mae", "mase", "rmse", "smape"):
        paired_series[f"delta_{metric}"] = (
            paired_series[f"{metric}_entity_true"] - paired_series[f"{metric}_entity_false"]
        ).round(6)

    overall_rows: list[dict[str, Any]] = []
    for label, sdf in (("entity_false", series_false), ("entity_true", series_true)):
        mase_valid = sdf["mase"].dropna().astype(float)
        overall_rows.append(
            {
                "condition": label,
                "include_entity_features": label == "entity_true",
                "num_series": int(len(sdf)),
                "num_predictions": int(sdf["num_predictions"].sum()),
                "mean_mae": round(float(sdf["mae"].mean()), 6),
                "median_mae": round(float(sdf["mae"].median()), 6),
                "mean_mase": round(float(mase_valid.mean()), 6) if not mase_valid.empty else None,
                "median_mase": round(float(mase_valid.median()), 6) if not mase_valid.empty else None,
                "mean_rmse": round(float(sdf["rmse"].mean()), 6),
                "median_rmse": round(float(sdf["rmse"].median()), 6),
                "mean_smape": round(float(sdf["smape"].mean()), 6),
                "median_smape": round(float(sdf["smape"].median()), 6),
            }
        )
    r_f, r_t = overall_rows[0], overall_rows[1]
    overall_rows.append(
        {
            "condition": "delta_true_minus_false",
            "include_entity_features": None,
            "num_series": r_t["num_series"],
            "num_predictions": r_t["num_predictions"],
            "mean_mae": round(r_t["mean_mae"] - r_f["mean_mae"], 6),
            "median_mae": round(r_t["median_mae"] - r_f["median_mae"], 6),
            "mean_mase": round(r_t["mean_mase"] - r_f["mean_mase"], 6)
            if r_t["mean_mase"] is not None and r_f["mean_mase"] is not None
            else None,
            "median_mase": round(r_t["median_mase"] - r_f["median_mase"], 6)
            if r_t["median_mase"] is not None and r_f["median_mase"] is not None
            else None,
            "mean_rmse": round(r_t["mean_rmse"] - r_f["mean_rmse"], 6),
            "median_rmse": round(r_t["median_rmse"] - r_f["median_rmse"], 6),
            "mean_smape": round(r_t["mean_smape"] - r_f["mean_smape"], 6),
            "median_smape": round(r_t["median_smape"] - r_f["median_smape"], 6),
        }
    )
    overall_df = pd.DataFrame(overall_rows)

    sha_after = compute_sha256(csv_path)
    if sha_before != sha_after:
        raise InvalidDatasetError("Input dataset checksum changed during development entity sensitivity.")

    if run_id is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run_id = f"es_{stamp}_{uuid.uuid4().hex[:6]}"
    out_root = Path(output_dir) if output_dir is not None else DEFAULT_OUTPUT_ROOT / "runs" / run_id
    if out_root.exists() and any(out_root.iterdir()):
        raise ForecastingError(f"Output directory {out_root} already exists and is non-empty.")
    out_root.mkdir(parents=True, exist_ok=True)

    cfg_snapshot_path = out_root / "config_snapshot.yaml"
    cfg_false_path = out_root / "config_entity_false.yaml"
    cfg_true_path = out_root / "config_entity_true.yaml"
    sel_false_path = out_root / "dev_selection_entity_false.csv"
    sel_true_path = out_root / "dev_selection_entity_true.csv"
    preds_false_path = out_root / "dev_predictions_entity_false.csv"
    preds_true_path = out_root / "dev_predictions_entity_true.csv"
    overall_path = out_root / "entity_sensitivity_overall.csv"
    series_path = out_root / "entity_sensitivity_series.csv"
    summary_path = out_root / "entity_sensitivity_summary.md"
    meta_path = out_root / "run_metadata.json"

    cfg_snapshot_path.write_text(yaml.safe_dump(_to_json_safe(cfg), sort_keys=False), encoding="utf-8")
    cfg_false_path.write_text(
        yaml.safe_dump(_to_json_safe({**cfg, "include_entity_features": False}), sort_keys=False),
        encoding="utf-8",
    )
    cfg_true_path.write_text(
        yaml.safe_dump(_to_json_safe({**cfg, "include_entity_features": True}), sort_keys=False),
        encoding="utf-8",
    )
    sel_false.to_csv(sel_false_path, index=False)
    sel_true.to_csv(sel_true_path, index=False)
    preds_false.to_csv(preds_false_path, index=False)
    preds_true.to_csv(preds_true_path, index=False)
    overall_df.to_csv(overall_path, index=False)
    paired_series.to_csv(series_path, index=False)

    dev_targets = [t[0] for _, t in dev_origins]
    improved_mae = int((paired_series["delta_mae"] < 0.0).sum())
    worsened_mae = int((paired_series["delta_mae"] > 0.0).sum())
    summary_lines = [
        f"# AgriPrice-UQ — Development-Only Entity-Feature Sensitivity ({protocol_label})",
        "",
        f"- **Run ID:** `{run_id}` (v`{ENTITY_SENSITIVITY_VERSION}`)",
        f"- **Strictly Pre-Test Window:** `sequential_index` `{train_start}..{train_end}` (`max_seq_idx_accessed = {max_seq_accessed}`, `test_period_touched = False`)",
        f"- **Development Fit Window:** `{train_start}..{dev_origins[0][0]}` | **Dev Eval Targets:** `{dev_targets[0]}..{dev_targets[-1]}` (`{len(dev_targets)}` folds × `{len(series_records)}` series = `{len(paired_preds)}` pairs)",
        f"- **Decision Reference:** `D-03` (`configs/e1_point_baselines.yaml` unchanged; `include_entity_features` remains configurable/OPEN without supervisor sign-off).",
        "",
        "## Overall Development Performance (`delta = entity_true - entity_false`)",
        "",
        "| Condition | Mean MAE | Median MAE | Mean MASE | Median MASE | Mean RMSE | Mean sMAPE |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in overall_rows:
        summary_lines.append(
            f"| `{row['condition']}` | {row['mean_mae']:.4f} | {row['median_mae']:.4f} | "
            f"{row['mean_mase']:.4f} | {row['median_mase']:.4f} | {row['mean_rmse']:.4f} | {row['mean_smape']:.4f} |"
        )
    summary_lines.extend(
        [
            "",
            f"- **Series MAE comparison (`entity_true` vs `entity_false`):** `{improved_mae}` improved (`delta_mae < 0`), `{worsened_mae}` worsened (`delta_mae > 0`), `{len(paired_series) - improved_mae - worsened_mae}` tied.",
            f"- **Selected params (`entity_false`):** `{info_false['selected_params']}`",
            f"- **Selected params (`entity_true`):** `{info_true['selected_params']}`",
        ]
    )
    summary_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    runtime_seconds = round(time.perf_counter() - t0, 4)
    run_meta = _to_json_safe(
        {
            "run_id": run_id,
            "pipeline_version": ENTITY_SENSITIVITY_VERSION,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "protocol_label": protocol_label,
            "split_approved": bool(cfg["split_approved"]),
            "test_period_touched": False,
            "max_seq_idx_accessed": max_seq_accessed,
            "dataset_csv": str(csv_path),
            "dataset_sha256": sha_before,
            "dataset_unmodified": sha_before == sha_after,
            "train_start_seq_idx": train_start,
            "train_end_seq_idx": train_end,
            "dev_fit_end_seq_idx": int(dev_origins[0][0]),
            "dev_target_range": [int(dev_targets[0]), int(dev_targets[-1])],
            "num_eligible_series": len(series_records),
            "num_excluded_series": len(excluded_series),
            "common_dev_pairs": int(len(paired_preds)),
            "condition_entity_false": info_false,
            "condition_entity_true": info_true,
            "series_mae_improved_with_entity": improved_mae,
            "series_mae_worsened_with_entity": worsened_mae,
            "runtime_seconds": runtime_seconds,
            **_collect_git_and_packages(),
            "output_files_sha256": {
                "dev_selection_entity_false_csv": compute_sha256(sel_false_path),
                "dev_selection_entity_true_csv": compute_sha256(sel_true_path),
                "dev_predictions_entity_false_csv": compute_sha256(preds_false_path),
                "dev_predictions_entity_true_csv": compute_sha256(preds_true_path),
                "entity_sensitivity_overall_csv": compute_sha256(overall_path),
                "entity_sensitivity_series_csv": compute_sha256(series_path),
            },
        }
    )
    with meta_path.open("w", encoding="utf-8") as handle:
        json.dump(run_meta, handle, indent=2, allow_nan=False)
        handle.write("\n")

    output_paths = {
        "config_snapshot_yaml": cfg_snapshot_path,
        "config_entity_false_yaml": cfg_false_path,
        "config_entity_true_yaml": cfg_true_path,
        "dev_selection_entity_false_csv": sel_false_path,
        "dev_selection_entity_true_csv": sel_true_path,
        "dev_predictions_entity_false_csv": preds_false_path,
        "dev_predictions_entity_true_csv": preds_true_path,
        "entity_sensitivity_overall_csv": overall_path,
        "entity_sensitivity_series_csv": series_path,
        "entity_sensitivity_summary_md": summary_path,
        "run_metadata_json": meta_path,
    }
    return overall_df, output_paths
