"""End-to-end chronological E1 baseline point-forecasting pipeline (1-week-ahead)."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Any
import uuid
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from agriprice_uq.experiment_protocol_validation import parse_strict_bool

from agriprice_uq.data.preprocessing import (
    InvalidDatasetError,
    compute_file_sha256,
)
from agriprice_uq.forecasting.arima import ARIMAForecaster
from agriprice_uq.forecasting.base import BaseForecaster, ForecastingError
from agriprice_uq.forecasting.evaluation import (
    aggregate_series_metrics,
    compute_forecast_metrics,
    compute_mae,
    compute_mase,
)
from agriprice_uq.forecasting.exponential_smoothing import (
    HoltExponentialSmoothingForecaster,
    HoltWintersForecaster,
    SimpleExponentialSmoothingForecaster,
)
from agriprice_uq.forecasting.naive import NaiveForecaster
from agriprice_uq.forecasting.pooled_lgbm import (
    PooledLightGBMForecaster,
    verify_booster_predictions_match,
)
from agriprice_uq.forecasting.seasonal_naive import SeasonalNaiveForecaster
from agriprice_uq.forecasting.validation import (
    TemporalSplitConfig,
    assess_series_eligibility,
    build_split_manifest,
    compute_seasonal_strength_eta2,
    generate_dev_origins,
    generate_expanding_origins,
    prepare_sequential_panel,
    run_adf_stationarity_check,
    split_config_from_dict,
)


E1_PIPELINE_VERSION = "2.0.0-e1-point"
DEFAULT_CONFIG_PATH = Path("configs") / "e1_point_baselines.yaml"
DEFAULT_CLEANED_CSV = Path("data") / "processed" / "agricultural_prices_cleaned.csv"
DEFAULT_OUTPUT_ROOT = Path("results") / "forecasting" / "e1"
OFFICIAL_BASELINE_MODELS: tuple[str, ...] = (
    "naive",
    "seasonal_naive",
    "statistical_single",
    "pooled_lgbm",
)


def load_e1_config(config_path: Path | str | None = None) -> dict[str, Any]:
    """Load and validate an E1 YAML or JSON forecasting configuration."""
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    if not path.is_file():
        raise ForecastingError(f"E1 config file not found: {path}")

    raw_text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in (".yaml", ".yml"):
        cfg = yaml.safe_load(raw_text)
    else:
        cfg = json.loads(raw_text)
    if not isinstance(cfg, dict):
        raise ForecastingError(f"Config at {path} must deserialize to a mapping.")

    required_keys = ("experiment_id", "primary_target", "temporal_design", "models")
    missing = [k for k in required_keys if k not in cfg]
    if missing:
        raise ForecastingError(f"Missing required config keys: {missing}")

    if str(cfg["primary_target"]) != "retail_price":
        raise ForecastingError(
            f"E1 primary_target must be 'retail_price', got {cfg['primary_target']!r}."
        )
    try:
        eval_secondary = parse_strict_bool(
            cfg.get("evaluate_secondary_target", False), "evaluate_secondary_target"
        )
        split_approved = parse_strict_bool(
            cfg.get("split_approved", False), "split_approved"
        )
    except ValueError as exc:
        raise ForecastingError(str(exc)) from exc

    if eval_secondary:
        raise ForecastingError(
            "Secondary targets (e.g. mean_farmer_price) are disallowed in E1 until missingness/timing provenance is verified."
        )

    split = split_config_from_dict(
        cfg["temporal_design"],
        split_approved=split_approved,
        split_status=str(cfg.get("split_status", "PROPOSED")),
    )
    if split.horizon != 1 or split.origin_step != 1:
        raise ForecastingError(
            f"E1 point baselines strictly require horizon=1 and origin_step=1, "
            f"got horizon={split.horizon}, origin_step={split.origin_step}."
        )

    mase_lag = int(cfg.get("mase_scaling_lag", 1))
    if mase_lag < 1:
        raise ForecastingError(f"mase_scaling_lag must be >= 1, got {mase_lag!r}.")
    cfg["mase_scaling_lag"] = mase_lag
    cfg["random_seed"] = int(cfg.get("random_seed", 42))
    return cfg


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


def _candidate_label(spec: dict[str, Any]) -> str:
    family = str(spec["family"]).lower()
    if family == "arima":
        order = "".join(str(x) for x in spec["order"])
        return f"arima_{order}"
    if family == "ets":
        variant = str(spec["variant"]).lower()
        if variant == "holt_linear":
            return "ets_holt_damped" if spec.get("damped_trend") else "ets_holt_add"
        return f"ets_{variant}"
    raise ForecastingError(f"Unsupported statistical candidate family: {spec['family']!r}.")


def _build_statistical_forecaster(spec: dict[str, Any]) -> BaseForecaster:
    family = str(spec["family"]).lower()
    if family == "arima":
        order = tuple(int(x) for x in spec["order"])
        if len(order) != 3:
            raise ForecastingError(f"ARIMA order must have 3 elements, got {spec['order']!r}.")
        return ARIMAForecaster(order=order)
    if family == "ets":
        variant = str(spec["variant"]).lower()
        if variant == "ses":
            return SimpleExponentialSmoothingForecaster()
        if variant == "holt_linear":
            return HoltExponentialSmoothingForecaster(
                damped_trend=parse_strict_bool(spec.get("damped_trend", False), "damped_trend")
            )
        if variant == "holt_winters":
            return HoltWintersForecaster(
                seasonal_period=int(spec.get("seasonal_period", 52)),
                trend=spec.get("trend", "add"),
                seasonal=str(spec.get("seasonal", "add")),
                damped_trend=parse_strict_bool(spec.get("damped_trend", False), "damped_trend"),
            )
        raise ForecastingError(f"Unsupported ETS variant: {variant!r}.")
    raise ForecastingError(f"Unsupported statistical candidate family: {family!r}.")


def _eval_statistical_candidate_on_series(task: dict[str, Any]) -> dict[str, Any]:
    """Fit one statistical candidate once on dev training prefix and score dev origins."""
    y: np.ndarray = task["y"]
    dev_origins: list[tuple[int, list[int]]] = task["dev_origins"]
    fit_end = dev_origins[0][0]
    y_dev_fit = y[: fit_end + 1]
    spec = task["spec"]
    mase_lag = int(task["mase_lag"])

    model = _build_statistical_forecaster(spec)
    if len(y_dev_fit) < model.min_train_length:
        return {
            "vegetable_type": task["vegetable_type"],
            "retail_market": task["retail_market"],
            "status": "skipped",
            "reason": f"insufficient_dev_fit_length:{len(y_dev_fit)}<{model.min_train_length}",
            "preds": [],
        }

    try:
        model.fit(y_dev_fit)
        preds: list[dict[str, Any]] = []
        for origin, targets in dev_origins:
            target_idx = targets[0]
            yhat = float(model.predict_from_history(y[: origin + 1], horizon=1)[0])
            preds.append(
                {
                    "origin_seq_idx": origin,
                    "target_seq_idx": target_idx,
                    "actual": float(y[target_idx]),
                    "predicted": yhat,
                }
            )
        maes = [abs(p["actual"] - p["predicted"]) for p in preds]
        y_t = [p["actual"] for p in preds]
        y_p = [p["predicted"] for p in preds]
        mase_val = compute_mase(y_t, y_p, y_train=y_dev_fit, mase_lag=mase_lag)
        return {
            "vegetable_type": task["vegetable_type"],
            "retail_market": task["retail_market"],
            "status": "success",
            "reason": None,
            "mae": float(np.mean(maes)),
            "mase": mase_val,
            "preds": preds,
        }
    except Exception as exc:
        return {
            "vegetable_type": task["vegetable_type"],
            "retail_market": task["retail_market"],
            "status": "failed",
            "reason": str(exc),
            "preds": [],
        }


def _select_single_statistical_model_dev(
    series_records: list[dict[str, Any]],
    candidate_specs: list[dict[str, Any]],
    dev_origins: list[tuple[int, list[int]]],
    mase_lag: int,
    n_jobs: int = 1,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Select ONE justified statistical model (ARIMA or ETS) strictly on dev training folds."""
    if not candidate_specs:
        raise ForecastingError("statistical_single.candidate_specs must not be empty.")
    if not dev_origins:
        raise ForecastingError("dev_origins must not be empty for statistical model selection.")

    selection_table: list[dict[str, Any]] = []
    for spec in candidate_specs:
        label = _candidate_label(spec)
        tasks = [
            {
                "vegetable_type": rec["vegetable_type"],
                "retail_market": rec["retail_market"],
                "y": rec["y"],
                "dev_origins": dev_origins,
                "spec": spec,
                "mase_lag": mase_lag,
            }
            for rec in series_records
        ]
        if n_jobs > 1 and len(tasks) > 8:
            with ProcessPoolExecutor(max_workers=n_jobs) as pool:
                res_list = list(pool.map(_eval_statistical_candidate_on_series, tasks, chunksize=8))
        else:
            res_list = [_eval_statistical_candidate_on_series(t) for t in tasks]

        ok = [r for r in res_list if r["status"] == "success"]
        skipped_or_failed = len(res_list) - len(ok)
        if len(ok) == len(series_records):
            mean_mae = round(float(np.mean([r["mae"] for r in ok])), 6)
            mase_vals = [r["mase"] for r in ok if r["mase"] is not None]
            mean_mase = round(float(np.mean(mase_vals)), 6) if mase_vals else None
        else:
            mean_mae = None
            mean_mase = None

        selection_table.append(
            {
                "label": label,
                "family": str(spec["family"]).lower(),
                "spec": dict(spec),
                "series_succeeded": len(ok),
                "series_excluded_or_failed": skipped_or_failed,
                "eligible_for_full_panel": len(ok) == len(series_records),
                "dev_mean_mae": mean_mae,
                "dev_mean_mase": mean_mase,
            }
        )

    valid_candidates = [c for c in selection_table if c["eligible_for_full_panel"] and c["dev_mean_mae"] is not None]
    if not valid_candidates:
        raise ForecastingError(
            "No statistical candidate succeeded across all series during development-only selection."
        )

    best = min(
        valid_candidates,
        key=lambda c: (
            float(c["dev_mean_mae"]),
            float(c["dev_mean_mase"]) if c["dev_mean_mase"] is not None else float("inf"),
        ),
    )
    return dict(best["spec"]), selection_table


def _select_lgbm_params_dev(
    series_records: list[dict[str, Any]],
    lgbm_cfg: dict[str, Any],
    dev_origins: list[tuple[int, list[int]]],
    weeks_per_year: int,
    random_seed: int,
    mase_lag: int,
    *,
    train_start_seq_idx: int = 0,
    allow_pre_window_warmup: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Tune Pooled LightGBM hyperparameters strictly inside the training window."""
    candidate_params = list(lgbm_cfg.get("candidate_params", []))
    if not candidate_params:
        candidate_params = [{}]

    lags = tuple(int(x) for x in lgbm_cfg.get("lags", (1, 2, 4, 13, 52)))
    rolling_windows = tuple(int(w) for w in lgbm_cfg.get("rolling_windows", (4, 13)))
    include_entity = parse_strict_bool(
        lgbm_cfg.get("include_entity_features", False),
        "models.pooled_lgbm.include_entity_features",
    )
    n_jobs = int(lgbm_cfg.get("n_jobs", 1))
    dev_fit_end = dev_origins[0][0]

    selection_table: list[dict[str, Any]] = []
    for idx, params in enumerate(candidate_params):
        forecaster = PooledLightGBMForecaster(
            lags=lags,
            rolling_windows=rolling_windows,
            weeks_per_year=weeks_per_year,
            include_entity_features=include_entity,
            random_seed=random_seed,
            n_jobs=n_jobs,
            lgbm_params=dict(params),
        )
        forecaster.fit_pooled(
            series_records=series_records,
            train_end_seq_idx=dev_fit_end,
            train_start_seq_idx=train_start_seq_idx,
            allow_pre_window_warmup=allow_pre_window_warmup,
        )

        series_maes: list[float] = []
        series_mases: list[float] = []
        for rec in series_records:
            y = rec["y"]
            wk_nums = rec["week_numbers"]
            y_true: list[float] = []
            y_pred: list[float] = []
            for origin, targets in dev_origins:
                target_idx = targets[0]
                pred = forecaster.predict_one_step(
                    y_history=y[: origin + 1],
                    target_week_number=int(wk_nums[target_idx]),
                    vegetable_type=str(rec["vegetable_type"]),
                    retail_market=str(rec["retail_market"]),
                )
                y_true.append(float(y[target_idx]))
                y_pred.append(pred)
            series_maes.append(compute_mae(y_true, y_pred))
            mase_val = compute_mase(
                y_true,
                y_pred,
                y_train=y[train_start_seq_idx : dev_fit_end + 1],
                mase_lag=mase_lag,
            )
            if mase_val is not None:
                series_mases.append(mase_val)

        selection_table.append(
            {
                "candidate_idx": idx,
                "params": dict(params),
                "include_entity_features": include_entity,
                "dev_mean_mae": round(float(np.mean(series_maes)), 6),
                "dev_mean_mase": round(float(np.mean(series_mases)), 6)
                if series_mases
                else None,
                "training_boundary": forecaster.fitted_metadata.get("training_boundary", {}),
            }
        )

    best = min(
        selection_table,
        key=lambda c: (
            float(c["dev_mean_mae"]),
            float(c["dev_mean_mase"]) if c["dev_mean_mase"] is not None else float("inf"),
        ),
    )
    return dict(best["params"]), selection_table


def _evaluate_local_series_worker(task: dict[str, Any]) -> dict[str, Any]:
    """Fit local models ONCE on [train_start..train_end] and forecast calibration & test fixed-fit."""
    veg: str = task["vegetable_type"]
    mkt: str = task["retail_market"]
    y: np.ndarray = task["y"]
    week_numbers: np.ndarray = task["week_numbers"]
    year_weeks: list[str] = task["year_weeks"]
    split: TemporalSplitConfig = task["split"]
    enabled_local_models: list[str] = task["enabled_local_models"]
    selected_stat_spec: dict[str, Any] | None = task["selected_stat_spec"]
    cal_origins: list[tuple[int, list[int]]] = task["cal_origins"]
    test_origins: list[tuple[int, list[int]]] = task["test_origins"]

    y_train = y[: split.train_end_seq_idx + 1]
    wk_train = week_numbers[: split.train_end_seq_idx + 1]
    seasonal_eta2 = compute_seasonal_strength_eta2(y_train, week_numbers=wk_train)
    adf_diag = run_adf_stationarity_check(y_train)

    local_specs: list[tuple[str, BaseForecaster]] = []
    if "naive" in enabled_local_models:
        local_specs.append(("naive", NaiveForecaster()))
    if "seasonal_naive" in enabled_local_models:
        local_specs.append(
            ("seasonal_naive", SeasonalNaiveForecaster(seasonal_period=split.seasonal_period))
        )
    if "statistical_single" in enabled_local_models and selected_stat_spec is not None:
        local_specs.append(
            ("statistical_single", _build_statistical_forecaster(selected_stat_spec))
        )

    prediction_rows: list[dict[str, Any]] = []
    fit_metadata: dict[str, Any] = {}

    for model_key, model in local_specs:
        try:
            model.fit(y_train)
            fit_metadata[model_key] = {
                "status": "success",
                "params": dict(model._fitted_params),
                "error_message": None,
            }
        except Exception as exc:
            fit_metadata[model_key] = {
                "status": "failed",
                "params": {},
                "error_message": str(exc),
            }
            for split_name, origins in (("calibration", cal_origins), ("test", test_origins)):
                for origin, targets in origins:
                    t_idx = targets[0]
                    prediction_rows.append(
                        {
                            "target": "retail_price",
                            "evaluation_split": split_name,
                            "vegetable_type": veg,
                            "retail_market": mkt,
                            "model": model_key,
                            "origin_seq_idx": origin,
                            "target_seq_idx": t_idx,
                            "origin_year_week": year_weeks[origin],
                            "target_year_week": year_weeks[t_idx],
                            "actual": float(y[t_idx]),
                            "predicted": np.nan,
                            "status": "failed",
                            "error_message": str(exc),
                        }
                    )
            continue

        for split_name, origins in (("calibration", cal_origins), ("test", test_origins)):
            for origin, targets in origins:
                t_idx = targets[0]
                try:
                    yhat = float(model.predict_from_history(y[: origin + 1], horizon=1)[0])
                    status = "success" if np.isfinite(yhat) else "failed"
                    err_msg = None if status == "success" else "Non-finite forecast."
                except Exception as exc:
                    yhat = np.nan
                    status = "failed"
                    err_msg = str(exc)

                prediction_rows.append(
                    {
                        "target": "retail_price",
                        "evaluation_split": split_name,
                        "vegetable_type": veg,
                        "retail_market": mkt,
                        "model": model_key,
                        "origin_seq_idx": origin,
                        "target_seq_idx": t_idx,
                        "origin_year_week": year_weeks[origin],
                        "target_year_week": year_weeks[t_idx],
                        "actual": float(y[t_idx]),
                        "predicted": yhat,
                        "status": status,
                        "error_message": err_msg,
                    }
                )

    return {
        "predictions": prediction_rows,
        "diagnostics": {
            "target": "retail_price",
            "vegetable_type": veg,
            "retail_market": mkt,
            "train_length": int(len(y_train)),
            "train_seasonal_eta2": round(seasonal_eta2, 6),
            "train_adf": adf_diag,
            "model_fits": fit_metadata,
        },
    }


def _collect_runtime_metadata(
    *,
    run_id: str,
    seed: int,
    runtime_seconds: float,
    warnings_captured: list[str],
    split_manifest: dict[str, Any],
    sha_before: str,
    sha_after: str,
    csv_path: Path,
) -> dict[str, Any]:
    pkg_versions: dict[str, str] = {}
    for pkg in ("pandas", "numpy", "statsmodels", "lightgbm", "pyyaml", "matplotlib"):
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
        dirty_out = subprocess.check_output(
            ["git", "status", "--short"], text=True, stderr=subprocess.DEVNULL
        ).strip()
        git_dirty = bool(dirty_out)
    except Exception:
        pass

    return {
        "run_id": run_id,
        "e1_pipeline_version": E1_PIPELINE_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "package_versions": pkg_versions,
        "random_seed": seed,
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "dataset": {
            "path": str(csv_path),
            "sha256_before": sha_before,
            "sha256_after": sha_after,
            "source_unmodified": sha_before == sha_after,
        },
        "split_manifest": split_manifest,
        "runtime_seconds": round(float(runtime_seconds), 4),
        "warnings_captured": warnings_captured,
    }


def _save_forecast_comparison_figure(
    test_eval_df: pd.DataFrame,
    output_path: Path,
    dpi: int = 300,
    protocol_label: str = "PROPOSED PROTOCOL — DIAGNOSTIC RESEARCH RESULTS",
) -> None:
    overall = test_eval_df.loc[test_eval_df["aggregation_level"] == "overall"].copy()
    if overall.empty:
        return
    overall = overall.sort_values("median_mase", ascending=True, na_position="last")

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0), constrained_layout=True)
    y_pos = np.arange(len(overall))

    axes[0].barh(y_pos, overall["median_mae"].astype(float), color="#1f6f8b", alpha=0.9)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(overall["model"])
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Median Series MAE (LKR/kg)")
    axes[0].set_title("Test Period 1-Week-Ahead Median MAE")
    axes[0].grid(axis="x", linestyle="--", alpha=0.4)

    mase_vals = overall["median_mase"].fillna(0.0).astype(float)
    colors = ["#2a9d8f" if v < 1.0 else "#c84b31" for v in mase_vals]
    axes[1].barh(y_pos, mase_vals, color=colors, alpha=0.9)
    axes[1].axvline(1.0, color="#222222", linestyle="--", linewidth=1.1, label="In-sample scale (1.0)")
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(overall["model"])
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Median Series MASE")
    axes[1].set_title("Test Period 1-Week-Ahead Median MASE")
    axes[1].legend(loc="lower right", frameon=True)
    axes[1].grid(axis="x", linestyle="--", alpha=0.4)

    fig.suptitle(
        f"AgriPrice-UQ — 1-Week-Ahead Point Baselines ({protocol_label})",
        fontsize=12.0,
        fontweight="bold",
    )
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _save_actual_vs_predicted_figure(
    predictions_df: pd.DataFrame,
    test_eval_df: pd.DataFrame,
    output_path: Path,
    dpi: int = 300,
    protocol_label: str = "PROPOSED PROTOCOL — DIAGNOSTIC RESEARCH RESULTS",
) -> None:
    test_preds = predictions_df.loc[
        (predictions_df["evaluation_split"] == "test")
        & (predictions_df["included_in_common_eval"])
    ].copy()
    if test_preds.empty:
        return

    overall = test_eval_df.loc[test_eval_df["aggregation_level"] == "overall"].sort_values(
        "median_mase", ascending=True, na_position="last"
    )
    top_models = overall["model"].head(4).tolist()
    sample_series = (
        test_preds[["vegetable_type", "retail_market"]]
        .drop_duplicates()
        .sort_values(["vegetable_type", "retail_market"])
        .head(3)
        .to_records(index=False)
    )
    if len(sample_series) == 0:
        return

    fig, axes = plt.subplots(
        len(sample_series),
        1,
        figsize=(12.0, 3.6 * len(sample_series)),
        constrained_layout=True,
    )
    if len(sample_series) == 1:
        axes = [axes]

    palette = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd"]
    for ax, (veg, mkt) in zip(axes, sample_series):
        sub = test_preds.loc[
            (test_preds["vegetable_type"] == veg) & (test_preds["retail_market"] == mkt)
        ].sort_values("target_seq_idx")
        actual_sub = sub[["target_seq_idx", "actual"]].drop_duplicates().sort_values("target_seq_idx")
        ax.plot(
            actual_sub["target_seq_idx"],
            actual_sub["actual"],
            color="#111111",
            linewidth=2.0,
            label="Actual retail_price",
        )
        for m_idx, m_name in enumerate(top_models):
            m_sub = sub.loc[sub["model"] == m_name].sort_values("target_seq_idx")
            if not m_sub.empty:
                ax.plot(
                    m_sub["target_seq_idx"],
                    m_sub["predicted"],
                    linewidth=1.35,
                    linestyle="--",
                    color=palette[m_idx % len(palette)],
                    label=m_name,
                )
        ax.set_title(f"{veg} — {mkt} (1-Week-Ahead Test Forecasts)")
        ax.set_xlabel("Sequential Week Index")
        ax.set_ylabel("Retail Price (LKR/kg)")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="best", ncol=3, fontsize=8.5)

    fig.suptitle(
        f"Actual vs Predicted Retail Price ({protocol_label})",
        fontsize=12.0,
        fontweight="bold",
    )
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _render_forecasting_summary_md(
    *,
    cfg: dict[str, Any],
    run_meta: dict[str, Any],
    split_manifest: dict[str, Any],
    test_eval_df: pd.DataFrame,
    stat_selection_table: list[dict[str, Any]],
    selected_stat_spec: dict[str, Any] | None,
    lgbm_selection_table: list[dict[str, Any]],
    common_origin_stats: dict[str, Any],
) -> str:
    gate_label = (
        "APPROVED PROTOCOL — OFFICIAL RESULTS"
        if split_manifest["split_approved"]
        else "PROPOSED PROTOCOL — DIAGNOSTIC RESEARCH RESULTS"
    )
    overall = test_eval_df.loc[test_eval_df["aggregation_level"] == "overall"].sort_values(
        "median_mase", ascending=True, na_position="last"
    )

    lines = [
        f"# AgriPrice-UQ — Point-Forecast Baselines Summary ({gate_label})",
        "",
        f"- **Run ID:** `{run_meta['run_id']}` (Pipeline `{E1_PIPELINE_VERSION}`)",
        f"- **Experiment ID:** `{cfg['experiment_id']}`",
        f"- **Target:** `{cfg['primary_target']}` (horizon = `1`, origin_step = `1`)",
        f"- **Protocol Status:** **{gate_label}** (`split_approved={split_manifest['split_approved']}`, `split_status={split_manifest['split_status']}`)",
        f"- **Evaluation Mode:** `{split_manifest['evaluation_mode']}` (fit once on `0..{split_manifest['train_range']['end']}`; zero refitting on calibration/test)",
        f"- **MASE Scaling Lag:** `{cfg.get('mase_scaling_lag', 1)}` (strictly training window `0..{split_manifest['train_range']['end']}`)",
        f"- **Random Seed:** `{cfg.get('random_seed', 42)}`",
        "",
        "## Test Period Overall Performance (Common Eligible Origins)",
        "",
        f"- **Test Common Origins:** `{common_origin_stats['test_unique_common_origins']}` unique series-origin pairs (`{common_origin_stats['test_common_origin_rows']}` model-prediction rows; excluded `{common_origin_stats['test_excluded_origin_rows']}` rows)",
        f"- **Calibration Common Origins Saved:** `{common_origin_stats['calibration_unique_common_origins']}` unique series-origin pairs (`{common_origin_stats['calibration_common_origin_rows']}` model-prediction rows)",
        "",
        "| Model | Series Evaluated | MASE Undefined | Predictions | Mean MAE | Median MAE | Mean MASE | Median MASE |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, row in overall.iterrows():
        lines.append(
            f"| `{row['model']}` | {int(row['num_series_evaluated'])} | "
            f"{int(row['num_mase_undefined'])} | {int(row['num_predictions'])} | "
            f"{row['mean_mae']} | {row['median_mae']} | {row['mean_mase']} | {row['median_mase']} |"
        )

    if selected_stat_spec is not None and stat_selection_table:
        lines.extend(
            [
                "",
                "## E1.3 Development-Only Selection (Inside Training Window Only)",
                "",
                f"- **Selected Single Statistical Model:** `{_candidate_label(selected_stat_spec)}` (`{selected_stat_spec}`)",
                "",
                "| Candidate | Family | Full Panel Eligible | Dev Mean MAE | Dev Mean MASE |",
                "| --- | --- | --- | ---: | ---: |",
            ]
        )
        for cand in stat_selection_table:
            lines.append(
                f"| `{cand['label']}` | `{cand['family']}` | {cand['eligible_for_full_panel']} | "
                f"{cand['dev_mean_mae']} | {cand['dev_mean_mase']} |"
            )

    if lgbm_selection_table:
        lines.extend(
            [
                "",
                "## E1.4 Pooled LightGBM Development-Only Tuning (Inside Training Window Only)",
                "",
                "| Candidate # | Entity Features | Dev Mean MAE | Dev Mean MASE | Params |",
                "| ---: | --- | ---: | ---: | --- |",
            ]
        )
        for cand in lgbm_selection_table:
            lines.append(
                f"| {cand['candidate_idx']} | `{cand['include_entity_features']}` | "
                f"{cand['dev_mean_mae']} | {cand['dev_mean_mase']} | `{json.dumps(cand['params'])}` |"
            )

    return "\n".join(lines) + "\n"


def run_e1_baseline_pipeline(
    *,
    config_path: Path | str | None = None,
    config: dict[str, Any] | None = None,
    input_csv: Path | str | None = None,
    output_dir: Path | str | None = None,
    n_jobs: int = 4,
    dpi: int = 300,
    allow_proposed_split: bool = False,
) -> tuple[pd.DataFrame, dict[str, Path]]:
    """Run the 1-week-ahead E1 baseline point-forecasting pipeline."""
    start_time = time.perf_counter()
    cfg = dict(config) if config is not None else load_e1_config(config_path)

    if str(cfg.get("primary_target")) != "retail_price":
        raise ForecastingError(
            f"E1 primary_target must be 'retail_price', got {cfg.get('primary_target')!r}."
        )
    try:
        eval_secondary = parse_strict_bool(
            cfg.get("evaluate_secondary_target", False), "evaluate_secondary_target"
        )
        split_approved = parse_strict_bool(
            cfg.get("split_approved", False), "split_approved"
        )
    except ValueError as exc:
        raise ForecastingError(str(exc)) from exc

    if eval_secondary:
        raise ForecastingError(
            "Secondary targets are disallowed in E1 until upstream provenance/timing is verified."
        )

    split = split_config_from_dict(
        cfg["temporal_design"],
        split_approved=split_approved,
        split_status=str(cfg.get("split_status", "PROPOSED")),
    )
    if split.horizon != 1 or split.origin_step != 1:
        raise ForecastingError(
            f"E1 baseline forecasting strictly requires horizon=1 and origin_step=1, "
            f"got horizon={split.horizon}, origin_step={split.origin_step}."
        )
    if not split.split_approved and not allow_proposed_split:
        raise ForecastingError(
            "Chronological split approval gate blocked execution: split_approved=false "
            f"(split_status={split.split_status}). Obtain supervisor approval first or pass "
            "allow_proposed_split=True (--allow-proposed-split) explicitly for diagnostic/development use."
        )

    seed = int(cfg.get("random_seed", 42))
    mase_lag = int(cfg.get("mase_scaling_lag", 1))
    if mase_lag < 1:
        raise ForecastingError(f"mase_scaling_lag must be >= 1, got {mase_lag!r}.")
    cfg["random_seed"] = seed
    cfg["mase_scaling_lag"] = mase_lag
    csv_path = Path(input_csv) if input_csv is not None else DEFAULT_CLEANED_CSV
    if not csv_path.is_file():
        raise ForecastingError(f"Cleaned dataset not found: {csv_path}")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    cfg_digest = hashlib.sha256(
        json.dumps(_to_json_safe(cfg), sort_keys=True).encode("utf-8")
    ).hexdigest()[:8]
    run_id = f"e1_{stamp}_{cfg_digest}_{uuid.uuid4().hex[:6]}"
    protocol_label = (
        "APPROVED PROTOCOL — OFFICIAL RESULTS"
        if split.split_approved
        else "PROPOSED PROTOCOL — DIAGNOSTIC RESEARCH RESULTS"
    )

    if output_dir is not None:
        out_dir = Path(output_dir)
    else:
        out_dir = DEFAULT_OUTPUT_ROOT / "runs" / run_id
    if (out_dir / "run_metadata.json").exists():
        raise ForecastingError(
            f"Overwrite protection: existing run_metadata.json found in {out_dir}."
        )
    out_dir.mkdir(parents=True, exist_ok=True)

    sha_before = compute_file_sha256(csv_path)
    raw_df = pd.read_csv(csv_path)
    target_col = str(cfg["primary_target"])
    if raw_df.empty:
        raise InvalidDatasetError(f"Cleaned dataset is empty: {csv_path}")
    if target_col not in raw_df.columns:
        raise ForecastingError(f"Target column '{target_col}' missing from dataset: {csv_path}")
    panel_df = prepare_sequential_panel(raw_df, weeks_per_year=split.weeks_per_year)
    elig_map, excluded_series = assess_series_eligibility(
        panel_df,
        target_column=target_col,
        expected_start_seq_idx=split.train_start_seq_idx,
        expected_end_seq_idx=split.test_end_seq_idx,
    )
    if not elig_map:
        raise ForecastingError("No eligible series available across full chronological span.")

    series_records: list[dict[str, Any]] = []
    for (veg, mkt), s_df in sorted(elig_map.items()):
        series_records.append(
            {
                "vegetable_type": veg,
                "retail_market": mkt,
                "y": s_df[target_col].to_numpy(dtype=np.float64),
                "week_numbers": s_df["week_number"].to_numpy(dtype=np.int64),
                "year_weeks": s_df["year_week"].astype(str).tolist(),
            }
        )

    models_cfg = cfg["models"]
    unknown_models = sorted(k for k in models_cfg.keys() if k not in OFFICIAL_BASELINE_MODELS)
    if unknown_models:
        raise ForecastingError(
            f"Unapproved model keys found in E1 config: {unknown_models}. "
            f"Allowed E1 models: {list(OFFICIAL_BASELINE_MODELS)}."
        )

    enabled_models = [
        m
        for m in OFFICIAL_BASELINE_MODELS
        if parse_strict_bool(models_cfg.get(m, {}).get("enabled", False), f"models.{m}.enabled")
    ]
    if not enabled_models:
        raise ForecastingError("At least one official E1 model must be enabled.")

    cal_origins = generate_expanding_origins(
        split.calibration_start_seq_idx,
        split.calibration_end_seq_idx,
        horizon=1,
        origin_step=1,
    )
    test_origins = generate_expanding_origins(
        split.test_start_seq_idx,
        split.test_end_seq_idx,
        horizon=1,
        origin_step=1,
    )

    dev_folds = int(cfg["temporal_design"].get("dev_validation_folds", 26))
    lgbm_cfg = models_cfg.get("pooled_lgbm", {})
    if "pooled_lgbm" in enabled_models:
        lags_cfg = tuple(int(x) for x in lgbm_cfg.get("lags", (1, 2, 4, 13, 52)))
        roll_cfg = tuple(int(w) for w in lgbm_cfg.get("rolling_windows", (4, 13)))
        min_hist_needed = max([max(lags_cfg), max(roll_cfg) if roll_cfg else 2, 2])
    else:
        lags_cfg = ()
        roll_cfg = ()
        min_hist_needed = 2
    dev_origins = generate_dev_origins(
        split.train_start_seq_idx,
        split.train_end_seq_idx,
        min_train_history=max(2, min_hist_needed),
        n_folds=dev_folds,
        horizon=1,
        origin_step=1,
    )
    split_manifest = build_split_manifest(
        split,
        dev_origins=dev_origins,
        calibration_origins=cal_origins,
        test_origins=test_origins,
    )

    captured_warning_msgs: list[str] = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")

        selected_stat_spec: dict[str, Any] | None = None
        stat_selection_table: list[dict[str, Any]] = []
        if "statistical_single" in enabled_models:
            stat_cfg = models_cfg["statistical_single"]
            selected_stat_spec, stat_selection_table = _select_single_statistical_model_dev(
                series_records=series_records,
                candidate_specs=list(stat_cfg.get("candidate_specs", [])),
                dev_origins=dev_origins,
                mase_lag=mase_lag,
                n_jobs=n_jobs,
            )

        selected_lgbm_params: dict[str, Any] = {}
        lgbm_selection_table: list[dict[str, Any]] = []
        if "pooled_lgbm" in enabled_models:
            selected_lgbm_params, lgbm_selection_table = _select_lgbm_params_dev(
                series_records=series_records,
                lgbm_cfg=lgbm_cfg,
                dev_origins=dev_origins,
                weeks_per_year=split.weeks_per_year,
                random_seed=seed,
                mase_lag=mase_lag,
                train_start_seq_idx=split.train_start_seq_idx,
            )

        enabled_local = [m for m in enabled_models if m in ("naive", "seasonal_naive", "statistical_single")]
        local_tasks = [
            {
                "vegetable_type": rec["vegetable_type"],
                "retail_market": rec["retail_market"],
                "y": rec["y"],
                "week_numbers": rec["week_numbers"],
                "year_weeks": rec["year_weeks"],
                "split": split,
                "enabled_local_models": enabled_local,
                "selected_stat_spec": selected_stat_spec,
                "cal_origins": cal_origins,
                "test_origins": test_origins,
            }
            for rec in series_records
        ]
        if enabled_local:
            if n_jobs > 1 and len(local_tasks) > 8:
                with ProcessPoolExecutor(max_workers=n_jobs) as pool:
                    local_results = list(pool.map(_evaluate_local_series_worker, local_tasks, chunksize=8))
            else:
                local_results = [_evaluate_local_series_worker(t) for t in local_tasks]
        else:
            local_results = [
                {
                    "predictions": [],
                    "diagnostics": {
                        "target": target_col,
                        "vegetable_type": rec["vegetable_type"],
                        "retail_market": rec["retail_market"],
                        "train_length": int(split.train_end_seq_idx + 1),
                        "train_seasonal_eta2": round(
                            compute_seasonal_strength_eta2(
                                rec["y"][: split.train_end_seq_idx + 1],
                                week_numbers=rec["week_numbers"][: split.train_end_seq_idx + 1],
                            ),
                            6,
                        ),
                        "train_adf": run_adf_stationarity_check(
                            rec["y"][: split.train_end_seq_idx + 1]
                        ),
                        "model_fits": {},
                    },
                }
                for rec in series_records
            ]

        all_pred_rows: list[dict[str, Any]] = []
        diag_series: list[dict[str, Any]] = []
        for res in local_results:
            all_pred_rows.extend(res["predictions"])
            diag_series.append(res["diagnostics"])

        lgbm_fit_meta: dict[str, Any] = {}
        lgbm_model: PooledLightGBMForecaster | None = None
        if "pooled_lgbm" in enabled_models:
            lgbm_model = PooledLightGBMForecaster(
                lags=lags_cfg,
                rolling_windows=roll_cfg,
                weeks_per_year=split.weeks_per_year,
                include_entity_features=parse_strict_bool(
                    lgbm_cfg.get("include_entity_features", False),
                    "models.pooled_lgbm.include_entity_features",
                ),
                random_seed=seed,
                n_jobs=int(lgbm_cfg.get("n_jobs", 1)),
                lgbm_params=selected_lgbm_params,
            )
            # Fitted ONCE strictly on training window [train_start_seq_idx..train_end_seq_idx]
            lgbm_model.fit_pooled(
                series_records=series_records,
                train_end_seq_idx=split.train_end_seq_idx,
                train_start_seq_idx=split.train_start_seq_idx,
            )
            lgbm_fit_meta = lgbm_model.fitted_metadata
            for rec in series_records:
                veg = rec["vegetable_type"]
                mkt = rec["retail_market"]
                y = rec["y"]
                wk_nums = rec["week_numbers"]
                yr_wks = rec["year_weeks"]
                for split_name, origins in (("calibration", cal_origins), ("test", test_origins)):
                    for origin, targets in origins:
                        t_idx = targets[0]
                        try:
                            yhat = lgbm_model.predict_one_step(
                                y_history=y[: origin + 1],
                                target_week_number=int(wk_nums[t_idx]),
                                vegetable_type=veg,
                                retail_market=mkt,
                            )
                            status = "success"
                            err_msg = None
                        except Exception as exc:
                            yhat = np.nan
                            status = "failed"
                            err_msg = str(exc)
                        all_pred_rows.append(
                            {
                                "target": target_col,
                                "evaluation_split": split_name,
                                "vegetable_type": veg,
                                "retail_market": mkt,
                                "model": "pooled_lgbm",
                                "origin_seq_idx": origin,
                                "target_seq_idx": t_idx,
                                "origin_year_week": yr_wks[origin],
                                "target_year_week": yr_wks[t_idx],
                                "actual": float(y[t_idx]),
                                "predicted": yhat,
                                "status": status,
                                "error_message": err_msg,
                            }
                        )

        for w in caught:
            captured_warning_msgs.append(f"{w.category.__name__}: {w.message}")

    sha_after = compute_file_sha256(csv_path)
    if sha_before != sha_after:
        raise InvalidDatasetError("Input dataset checksum changed unexpectedly during E1.")

    predictions_df = pd.DataFrame(all_pred_rows)
    pred_key_cols = [
        "evaluation_split",
        "model",
        "vegetable_type",
        "retail_market",
        "origin_seq_idx",
        "target_seq_idx",
    ]
    if predictions_df.duplicated(subset=pred_key_cols).any():
        dup_cnt = int(predictions_df.duplicated(subset=pred_key_cols).sum())
        raise ForecastingError(
            f"Duplicate model-series-origin forecast keys detected ({dup_cnt} duplicates)."
        )
    # Enforce IDENTICAL forecast origins across all enabled models within each split
    key_cols = [
        "evaluation_split",
        "vegetable_type",
        "retail_market",
        "origin_seq_idx",
        "target_seq_idx",
    ]
    n_models = len(enabled_models)
    valid_mask = (
        (predictions_df["status"] == "success")
        & np.isfinite(pd.to_numeric(predictions_df["predicted"], errors="coerce"))
        & np.isfinite(pd.to_numeric(predictions_df["actual"], errors="coerce"))
    )
    success_counts = (
        predictions_df.assign(_ok=valid_mask)
        .groupby(key_cols, sort=False)["_ok"]
        .transform("sum")
    )
    predictions_df["included_in_common_eval"] = valid_mask & (success_counts == n_models)

    series_lookup = {
        (rec["vegetable_type"], rec["retail_market"]): rec["y"][
            split.train_start_seq_idx : split.train_end_seq_idx + 1
        ]
        for rec in series_records
    }
    series_rows: list[dict[str, Any]] = []
    for (split_name, veg, mkt, model_name), grp in predictions_df.groupby(
        ["evaluation_split", "vegetable_type", "retail_market", "model"], sort=True
    ):
        common_grp = grp.loc[grp["included_in_common_eval"]]
        y_train_scale = series_lookup[(veg, mkt)]
        if common_grp.empty:
            series_rows.append(
                {
                    "target": target_col,
                    "evaluation_split": split_name,
                    "vegetable_type": veg,
                    "retail_market": mkt,
                    "model": model_name,
                    "status": "failed",
                    "error_message": "No common valid origins evaluated across all enabled models.",
                    "num_predictions": 0,
                    "mae": None,
                    "mase": None,
                    "rmse": None,
                    "smape": None,
                    "mase_scaling_lag": mase_lag,
                }
            )
            continue

        metrics = compute_forecast_metrics(
            common_grp["actual"].to_numpy(dtype=np.float64),
            common_grp["predicted"].to_numpy(dtype=np.float64),
            y_train=y_train_scale,
            mase_lag=mase_lag,
        )
        series_rows.append(
            {
                "target": target_col,
                "evaluation_split": split_name,
                "vegetable_type": veg,
                "retail_market": mkt,
                "model": model_name,
                "status": "success",
                "error_message": None,
                "num_predictions": int(len(common_grp)),
                "mae": metrics["mae"],
                "mase": metrics["mase"],
                "rmse": metrics["rmse"],
                "smape": metrics["smape"],
                "mase_scaling_lag": metrics["mase_scaling_lag"],
            }
        )

    series_df = pd.DataFrame(series_rows)
    eval_frames: list[pd.DataFrame] = []
    for split_name, s_grp in series_df.groupby("evaluation_split", sort=True):
        agg = aggregate_series_metrics(s_grp)
        if not agg.empty:
            agg.insert(1, "evaluation_split", split_name)
            eval_frames.append(agg)
    eval_df = pd.concat(eval_frames, ignore_index=True) if eval_frames else pd.DataFrame()
    test_eval_df = (
        eval_df.loc[eval_df["evaluation_split"] == "test"].copy()
        if not eval_df.empty
        else pd.DataFrame()
    )

    origin_cols = ["vegetable_type", "retail_market", "origin_seq_idx", "target_seq_idx"]
    test_pred_rows = predictions_df.loc[predictions_df["evaluation_split"] == "test"]
    cal_pred_rows = predictions_df.loc[predictions_df["evaluation_split"] == "calibration"]
    test_common_df = test_pred_rows.loc[test_pred_rows["included_in_common_eval"]]
    cal_common_df = cal_pred_rows.loc[cal_pred_rows["included_in_common_eval"]]
    common_origin_stats = {
        "test_total_origin_rows": int(len(test_pred_rows)),
        "test_common_origin_rows": int(len(test_common_df)),
        "test_excluded_origin_rows": int((~test_pred_rows["included_in_common_eval"]).sum()),
        "test_unique_common_origins": int(
            len(test_common_df[origin_cols].drop_duplicates())
        ),
        "calibration_total_origin_rows": int(len(cal_pred_rows)),
        "calibration_common_origin_rows": int(len(cal_common_df)),
        "calibration_excluded_origin_rows": int(
            (~cal_pred_rows["included_in_common_eval"]).sum()
        ),
        "calibration_unique_common_origins": int(
            len(cal_common_df[origin_cols].drop_duplicates())
        ),
    }

    runtime_seconds = time.perf_counter() - start_time
    run_meta = _to_json_safe(
        _collect_runtime_metadata(
            run_id=run_id,
            seed=seed,
            runtime_seconds=runtime_seconds,
            warnings_captured=sorted(set(captured_warning_msgs)),
            split_manifest=split_manifest,
            sha_before=sha_before,
            sha_after=sha_after,
            csv_path=csv_path,
        )
    )
    run_meta["protocol_label"] = protocol_label
    run_meta["open_decisions"] = {
        "split_approved": bool(split.split_approved),
        "split_status": split.split_status,
        "allow_proposed_split_override": bool(allow_proposed_split),
        "mase_scaling_lag": mase_lag,
        "lgbm_include_entity_features": parse_strict_bool(
            lgbm_cfg.get("include_entity_features", False),
            "models.pooled_lgbm.include_entity_features",
        ),
    }

    split_report = _to_json_safe(
        {
            "run_id": run_id,
            "experiment_id": cfg["experiment_id"],
            "split_manifest": split_manifest,
            "eligible_series_count": len(series_records),
            "excluded_series_count": len(excluded_series),
            "excluded_series": excluded_series,
            "common_origin_alignment": common_origin_stats,
        }
    )

    eta2_vals = [d["train_seasonal_eta2"] for d in diag_series]
    diagnostics = _to_json_safe(
        {
            "run_id": run_id,
            "e1_pipeline_version": E1_PIPELINE_VERSION,
            "enabled_models": enabled_models,
            "selected_statistical_single": selected_stat_spec,
            "statistical_dev_selection": stat_selection_table,
            "pooled_lgbm_fit": lgbm_fit_meta,
            "pooled_lgbm_dev_selection": lgbm_selection_table,
            "training_diagnostics_summary": {
                "total_eligible_series": len(diag_series),
                "adf_stationary_count": sum(
                    1 for d in diag_series if d["train_adf"].get("stationary_at_5pct") is True
                ),
                "seasonal_eta2_min": round(float(min(eta2_vals)), 6),
                "seasonal_eta2_median": round(float(np.median(eta2_vals)), 6),
                "seasonal_eta2_max": round(float(max(eta2_vals)), 6),
            },
            "series_diagnostics": diag_series,
        }
    )

    cfg_out_path = out_dir / "forecasting_config.yaml"
    meta_out_path = out_dir / "run_metadata.json"
    split_out_path = out_dir / "train_test_split_report.json"
    eval_out_path = out_dir / "model_evaluation.csv"
    series_out_path = out_dir / "series_level_metrics.csv"
    preds_out_path = out_dir / "forecast_predictions.csv"
    diag_out_path = out_dir / "model_diagnostics.json"
    summary_md_path = out_dir / "forecasting_summary.md"
    comp_png_path = out_dir / "forecast_comparison.png"
    avp_png_path = out_dir / "actual_vs_predicted.png"

    cfg_out_path.write_text(
        yaml.safe_dump(_to_json_safe(cfg), sort_keys=False), encoding="utf-8"
    )
    for j_path, payload in (
        (meta_out_path, run_meta),
        (split_out_path, split_report),
        (diag_out_path, diagnostics),
    ):
        with j_path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, allow_nan=False)
            handle.write("\n")

    eval_df.to_csv(eval_out_path, index=False)
    series_df.to_csv(series_out_path, index=False)
    predictions_df.to_csv(preds_out_path, index=False)
    output_sha256: dict[str, str] = {
        "model_evaluation_csv": compute_file_sha256(eval_out_path),
        "series_level_metrics_csv": compute_file_sha256(series_out_path),
        "forecast_predictions_csv": compute_file_sha256(preds_out_path),
    }
    model_artifacts: dict[str, Any] = {}
    extra_artifact_paths: dict[str, Path] = {}
    if lgbm_model is not None:
        lgbm_model_path = out_dir / "pooled_lgbm_model.txt"
        lgbm_meta_path = out_dir / "pooled_lgbm_artifact.json"
        save_info = lgbm_model.save_artifact(lgbm_model_path, lgbm_meta_path)
        reloaded_lgbm = PooledLightGBMForecaster.load_artifact(
            lgbm_model_path, lgbm_meta_path, verify_sha256=True
        )
        roundtrip_info = verify_booster_predictions_match(
            reloaded_lgbm, series_records, predictions_df, tolerance=1e-10
        )
        output_sha256["pooled_lgbm_model_txt"] = str(save_info["booster_sha256"])
        output_sha256["pooled_lgbm_artifact_json"] = str(save_info["metadata_sha256"])
        model_artifacts["pooled_lgbm"] = {
            "model_file": "pooled_lgbm_model.txt",
            "model_path": str(lgbm_model_path),
            "model_sha256": str(save_info["booster_sha256"]),
            "artifact_metadata_file": "pooled_lgbm_artifact.json",
            "artifact_metadata_path": str(lgbm_meta_path),
            "artifact_metadata_sha256": str(save_info["metadata_sha256"]),
            "feature_columns": list(save_info["feature_columns"]),
            "num_trees": int(save_info["num_trees"]),
            "roundtrip_verification": roundtrip_info,
        }
        extra_artifact_paths["pooled_lgbm_model_txt"] = lgbm_model_path
        extra_artifact_paths["pooled_lgbm_artifact_json"] = lgbm_meta_path

    run_meta["output_files_sha256"] = output_sha256
    run_meta["model_artifacts"] = _to_json_safe(model_artifacts)
    with meta_out_path.open("w", encoding="utf-8") as handle:
        json.dump(run_meta, handle, indent=2, allow_nan=False)
        handle.write("\n")
    summary_md_path.write_text(
        _render_forecasting_summary_md(
            cfg=cfg,
            run_meta=run_meta,
            split_manifest=split_manifest,
            test_eval_df=test_eval_df,
            stat_selection_table=stat_selection_table,
            selected_stat_spec=selected_stat_spec,
            lgbm_selection_table=lgbm_selection_table,
            common_origin_stats=common_origin_stats,
        ),
        encoding="utf-8",
    )
    _save_forecast_comparison_figure(
        test_eval_df,
        output_path=comp_png_path,
        dpi=dpi,
        protocol_label=protocol_label,
    )
    _save_actual_vs_predicted_figure(
        predictions_df,
        test_eval_df=test_eval_df,
        output_path=avp_png_path,
        dpi=dpi,
        protocol_label=protocol_label,
    )

    output_paths = {
        "forecasting_config_yaml": cfg_out_path,
        "run_metadata_json": meta_out_path,
        "train_test_split_report_json": split_out_path,
        "model_evaluation_csv": eval_out_path,
        "series_level_metrics_csv": series_out_path,
        "forecast_predictions_csv": preds_out_path,
        "model_diagnostics_json": diag_out_path,
        "forecasting_summary_md": summary_md_path,
        "forecast_comparison_png": comp_png_path,
        "actual_vs_predicted_png": avp_png_path,
        **extra_artifact_paths,
    }
    return eval_df, output_paths
