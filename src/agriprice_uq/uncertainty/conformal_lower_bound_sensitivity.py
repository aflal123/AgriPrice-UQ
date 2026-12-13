"""Controlled static conformal lower-bound sensitivity comparison (D-06).

Compares unmodified raw symmetric prediction intervals (``preserve_and_count``)
against non-negative domain-clipped lower bounds (``zero_clipped``, i.e.
``lower = max(0, predicted - q)``) across identical saved point forecasts,
calibration residuals, exact conformal quantiles, test origins, and regimes.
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
from agriprice_uq.uncertainty.metrics import summarize_interval_slice
from agriprice_uq.uncertainty.static_conformal import (
    UncertaintyError,
    calibrate_static_conformal,
)
from agriprice_uq.experiment_protocol_validation import (
    VALID_CALIBRATION_SELECTION_MODES,
    parse_strict_bool,
    parse_strict_positive_int,
    resolve_calibration_window,
    resolve_protocol_gate,
    verify_file_provenance_sha256,
)


LOWER_BOUND_SENSITIVITY_VERSION = "1.0.0-lower-bound-sensitivity"
DEFAULT_CONFIG_PATH = Path("configs") / "conformal_lower_bound_sensitivity.yaml"
DEFAULT_CLEANED_CSV = Path("data") / "processed" / "agricultural_prices_cleaned.csv"
DEFAULT_OUTPUT_ROOT = Path("results") / "uncertainty" / "lower_bound_sensitivity"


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


def load_lower_bound_sensitivity_config(
    config_path: Path | str | None = None,
) -> dict[str, Any]:
    """Load and validate YAML/JSON config for D-06 lower-bound sensitivity."""
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    if not path.is_file():
        raise UncertaintyError(f"Lower-bound sensitivity config not found: {path}")
    raw = path.read_text(encoding="utf-8")
    cfg = yaml.safe_load(raw) if path.suffix.lower() in (".yaml", ".yml") else json.loads(raw)
    if not isinstance(cfg, dict):
        raise UncertaintyError(f"Config at {path} must deserialize to a mapping.")

    alpha = float(cfg.get("alpha", 0.10))
    if not np.isfinite(alpha) or alpha <= 0.0 or alpha >= 1.0:
        raise UncertaintyError(f"alpha must lie strictly in (0, 1), got {alpha!r}.")
    cfg["alpha"] = alpha

    try:
        cal_budget = parse_strict_positive_int(
            cfg.get("calibration_budget", 52), "calibration_budget"
        )
        if "evaluate_all_models" in cfg:
            cfg["evaluate_all_models"] = parse_strict_bool(
                cfg["evaluate_all_models"], "evaluate_all_models"
            )
        if "split_approved" in cfg:
            cfg["split_approved"] = parse_strict_bool(cfg["split_approved"], "split_approved")
    except ValueError as exc:
        raise UncertaintyError(str(exc)) from exc

    sel_mode = str(cfg.get("calibration_selection_mode", "latest_chronological"))
    if sel_mode not in VALID_CALIBRATION_SELECTION_MODES:
        raise UncertaintyError(
            f"Unsupported calibration_selection_mode={sel_mode!r}; expected one of {list(VALID_CALIBRATION_SELECTION_MODES)}."
        )

    policies = cfg.get("policies", ["preserve_and_count", "zero_clipped"])
    if policies != ["preserve_and_count", "zero_clipped"]:
        raise UncertaintyError(
            f"D-06 requires exact policy comparison ['preserve_and_count', 'zero_clipped'], got {policies!r}."
        )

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

    cfg["calibration_budget"] = cal_budget
    cfg["calibration_selection_mode"] = sel_mode
    cfg["primary_base_model"] = str(cfg.get("primary_base_model", "pooled_lgbm"))
    cfg["regime_config"] = reg_cfg
    return cfg


def _build_lower_bound_comparison_tables(
    joined_raw: pd.DataFrame,
    joined_clip: pd.DataFrame,
    *,
    alpha: float,
    include_exploratory_intersections: bool,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute overall, regime, and per-series tables comparing raw vs zero_clipped."""
    join_cols = [
        "model",
        "vegetable_type",
        "retail_market",
        "origin_seq_idx",
        "target_seq_idx",
    ]
    a_sorted = joined_raw.sort_values(join_cols, kind="mergesort").reset_index(drop=True)
    b_sorted = joined_clip.sort_values(join_cols, kind="mergesort").reset_index(drop=True)

    if len(a_sorted) != len(b_sorted):
        raise UncertaintyError("Raw and zero_clipped interval counts differ unexpectedly.")
    for col in join_cols:
        if not a_sorted[col].equals(b_sorted[col]):
            raise UncertaintyError(f"Key alignment mismatch on column '{col}' between policies.")
    for inv_col in ("predicted", "actual", "conformal_quantile", "lower_raw", "upper"):
        if not np.allclose(
            a_sorted[inv_col].to_numpy(dtype=np.float64),
            b_sorted[inv_col].to_numpy(dtype=np.float64),
            atol=0.0,
            rtol=0.0,
        ):
            raise UncertaintyError(
                f"Invariant column '{inv_col}' differs between preserve_and_count and zero_clipped."
            )
    for reg_col in ("seasonal_regime", "volatility_regime"):
        if not a_sorted[reg_col].equals(b_sorted[reg_col]):
            raise UncertaintyError(f"Regime assignment '{reg_col}' differs between policies.")

    def _pair_metrics(df_a: pd.DataFrame, df_b: pd.DataFrame) -> dict[str, Any]:
        s_raw = summarize_interval_slice(df_a, alpha=alpha)
        s_clip = summarize_interval_slice(df_b, alpha=alpha)
        clip_amounts = np.maximum(0.0, -df_a["lower_raw"].to_numpy(dtype=np.float64))
        clipped_mask = clip_amounts > 0.0
        clipped_count = int(np.sum(clipped_mask))
        mean_clip_clipped_only = (
            float(np.mean(clip_amounts[clipped_mask])) if clipped_count > 0 else 0.0
        )
        return {
            "nominal_coverage": s_raw["nominal_coverage"],
            "num_forecasts": s_raw["num_forecasts"],
            "num_series": s_raw["num_series"],
            "clipped_interval_count": clipped_count,
            "clipped_interval_rate": round(clipped_count / len(df_a), 6),
            "mean_lower_clip_amount": round(float(np.mean(clip_amounts)), 4),
            "mean_clip_among_clipped": round(mean_clip_clipped_only, 4),
            "empirical_coverage_raw": s_raw["empirical_coverage"],
            "signed_coverage_error_raw": s_raw["signed_coverage_error"],
            "absolute_coverage_error_raw": s_raw["absolute_coverage_error"],
            "mean_interval_width_raw": s_raw["mean_interval_width"],
            "median_interval_width_raw": s_raw["median_interval_width"],
            "mean_interval_score_raw": s_raw["mean_interval_score"],
            "median_interval_score_raw": s_raw["median_interval_score"],
            "empirical_coverage_zero_clipped": s_clip["empirical_coverage"],
            "signed_coverage_error_zero_clipped": s_clip["signed_coverage_error"],
            "absolute_coverage_error_zero_clipped": s_clip["absolute_coverage_error"],
            "mean_interval_width_zero_clipped": s_clip["mean_interval_width"],
            "median_interval_width_zero_clipped": s_clip["median_interval_width"],
            "mean_interval_score_zero_clipped": s_clip["mean_interval_score"],
            "median_interval_score_zero_clipped": s_clip["median_interval_score"],
            "delta_empirical_coverage": round(
                s_clip["empirical_coverage"] - s_raw["empirical_coverage"], 6
            ),
            "delta_signed_coverage_error": round(
                s_clip["signed_coverage_error"] - s_raw["signed_coverage_error"], 6
            ),
            "delta_absolute_coverage_error": round(
                s_clip["absolute_coverage_error"] - s_raw["absolute_coverage_error"], 6
            ),
            "delta_mean_interval_width": round(
                s_clip["mean_interval_width"] - s_raw["mean_interval_width"], 4
            ),
            "delta_median_interval_width": round(
                s_clip["median_interval_width"] - s_raw["median_interval_width"], 4
            ),
            "delta_mean_interval_score": round(
                s_clip["mean_interval_score"] - s_raw["mean_interval_score"], 4
            ),
            "delta_median_interval_score": round(
                s_clip["median_interval_score"] - s_raw["median_interval_score"], 4
            ),
        }

    overall_rows: list[dict[str, Any]] = []
    regime_rows: list[dict[str, Any]] = []
    series_rows: list[dict[str, Any]] = []

    models = sorted(a_sorted["model"].astype(str).unique())
    for model_name in models:
        ga = a_sorted.loc[a_sorted["model"] == model_name]
        gb = b_sorted.loc[b_sorted["model"] == model_name]
        m_all = _pair_metrics(ga, gb)
        overall_rows.append(
            {
                "model": model_name,
                "aggregation_level": "overall",
                "group_value": "ALL",
                **m_all,
            }
        )
        regime_rows.append(
            {
                "model": model_name,
                "regime_dimension": "overall",
                "regime_label": "All",
                **m_all,
            }
        )

        for label in ("Maha", "Yala"):
            sa = ga.loc[ga["seasonal_regime"] == label]
            sb = gb.loc[gb["seasonal_regime"] == label]
            if not sa.empty:
                regime_rows.append(
                    {
                        "model": model_name,
                        "regime_dimension": "seasonal",
                        "regime_label": label,
                        **_pair_metrics(sa, sb),
                    }
                )
        for label in ("Low Volatility", "High Volatility"):
            va = ga.loc[ga["volatility_regime"] == label]
            vb = gb.loc[gb["volatility_regime"] == label]
            if not va.empty:
                regime_rows.append(
                    {
                        "model": model_name,
                        "regime_dimension": "volatility",
                        "regime_label": label,
                        **_pair_metrics(va, vb),
                    }
                )
        if include_exploratory_intersections:
            for s_lbl in ("Maha", "Yala"):
                for v_lbl in ("Low Volatility", "High Volatility"):
                    ia = ga.loc[
                        (ga["seasonal_regime"] == s_lbl) & (ga["volatility_regime"] == v_lbl)
                    ]
                    ib = gb.loc[
                        (gb["seasonal_regime"] == s_lbl) & (gb["volatility_regime"] == v_lbl)
                    ]
                    if not ia.empty:
                        regime_rows.append(
                            {
                                "model": model_name,
                                "regime_dimension": "exploratory_intersection",
                                "regime_label": f"{s_lbl} | {v_lbl}",
                                **_pair_metrics(ia, ib),
                            }
                        )

        for (veg, mkt), s_a in ga.groupby(["vegetable_type", "retail_market"], sort=True):
            s_b = gb.loc[(gb["vegetable_type"] == veg) & (gb["retail_market"] == mkt)]
            series_rows.append(
                {
                    "model": model_name,
                    "vegetable_type": str(veg),
                    "retail_market": str(mkt),
                    **_pair_metrics(s_a, s_b),
                }
            )

    return pd.DataFrame(overall_rows), pd.DataFrame(regime_rows), pd.DataFrame(series_rows)


def run_lower_bound_sensitivity(
    *,
    predictions_csv: Path | str,
    config_path: Path | str | None = None,
    config: dict[str, Any] | None = None,
    panel_csv: Path | str | None = None,
    source_metadata_json: Path | str | None = None,
    output_dir: Path | str | None = None,
    allow_proposed_split: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Path]]:
    """Run controlled D-06 comparison of raw symmetric vs zero_clipped conformal intervals."""
    t0 = time.perf_counter()
    cfg = dict(config) if config is not None else load_lower_bound_sensitivity_config(config_path)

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
            cfg.get("evaluate_all_models", True), "evaluate_all_models"
        )
    except ValueError as exc:
        raise UncertaintyError(str(exc)) from exc

    alpha = float(cfg.get("alpha", 0.10))
    if not np.isfinite(alpha) or alpha <= 0.0 or alpha >= 1.0:
        raise UncertaintyError(f"alpha must lie strictly in (0, 1), got {alpha!r}.")
    cal_mode = str(cfg.get("calibration_selection_mode", "latest_chronological"))
    primary_model = str(cfg.get("primary_base_model", "pooled_lgbm"))
    requested_models = cfg.get("models")
    if requested_models is None and not evaluate_all:
        requested_models = [primary_model]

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

    try:
        cal_manifest = resolve_calibration_window(
            avail_cal_range, calibration_budget=cal_budget, selection_mode=cal_mode
        )
    except ValueError as exc:
        raise UncertaintyError(str(exc)) from exc

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"lb_{stamp}_{uuid.uuid4().hex[:6]}"
    out_dir = Path(output_dir) if output_dir is not None else DEFAULT_OUTPUT_ROOT / "runs" / run_id
    if (out_dir / "run_metadata.json").exists():
        raise UncertaintyError(
            f"Overwrite protection: existing run_metadata.json found in {out_dir}."
        )
    out_dir.mkdir(parents=True, exist_ok=True)

    _, q_raw_df, int_raw_df, excl_raw = calibrate_static_conformal(
        predictions_df,
        models=requested_models,
        alpha=alpha,
        expected_calibration_samples=cal_budget,
        available_calibration_range=avail_cal_range,
        expected_test_range=test_range,
        calibration_selection_mode=cal_mode,
        negative_bound_policy="preserve_and_count",
    )
    _, q_clip_df, int_clip_df, excl_clip = calibrate_static_conformal(
        predictions_df,
        models=requested_models,
        alpha=alpha,
        expected_calibration_samples=cal_budget,
        available_calibration_range=avail_cal_range,
        expected_test_range=test_range,
        calibration_selection_mode=cal_mode,
        negative_bound_policy="zero_clipped",
    )

    q_a = q_raw_df.sort_values(["model", "vegetable_type", "retail_market"], kind="mergesort").reset_index(drop=True)
    q_b = q_clip_df.sort_values(["model", "vegetable_type", "retail_market"], kind="mergesort").reset_index(drop=True)
    if not np.allclose(
        q_a["quantile_q"].to_numpy(dtype=np.float64),
        q_b["quantile_q"].to_numpy(dtype=np.float64),
        atol=0.0,
        rtol=0.0,
    ):
        raise UncertaintyError("Calibration quantiles diverged unexpectedly between lower-bound policies.")

    reg_cfg = cfg.get("regime_config") or {}
    weeks_per_yr = int(reg_cfg.get("weeks_per_year", 52))
    train_start = int(reg_cfg.get("train_start_seq_idx", 0))
    train_end = int(reg_cfg.get("train_end_seq_idx", 259))
    win_ret = int(reg_cfg.get("window_returns", 13))
    ddof = int(reg_cfg.get("ddof", 1))
    include_expl = bool(reg_cfg.get("include_exploratory_intersections", True))

    panel_df = pd.read_csv(dataset_path, float_precision="round_trip")
    if "sequential_index" not in panel_df.columns:
        base_year = int(panel_df["year"].min())
        panel_df["sequential_index"] = (
            (panel_df["year"].astype(int) - base_year) * weeks_per_yr
            + (panel_df["week_number"].astype(int) - 1)
        ).astype("int64")

    if int(int_raw_df["target_seq_idx"].min()) <= train_end:
        raise UncertaintyError(
            f"Evaluation targets (min={int(int_raw_df['target_seq_idx'].min())}) overlap training cutoff {train_end}."
        )

    from agriprice_uq.regimes.evaluation import join_intervals_with_regimes
    from agriprice_uq.regimes.seasonal import classify_seasonal_regimes
    from agriprice_uq.regimes.volatility import compute_series_volatility_regimes

    seasonal_df, seasonal_val = classify_seasonal_regimes(panel_df)
    vol_df, thresholds_df, vol_excl = compute_series_volatility_regimes(
        panel_df,
        target_column=str(reg_cfg.get("target_column", "retail_price")),
        window_returns=win_ret,
        ddof=ddof,
        train_start_seq_idx=train_start,
        train_end_seq_idx=train_end,
    )
    joined_raw, join_excl_raw = join_intervals_with_regimes(int_raw_df, seasonal_df, vol_df)
    joined_clip, join_excl_clip = join_intervals_with_regimes(int_clip_df, seasonal_df, vol_df)
    if join_excl_raw or join_excl_clip:
        raise UncertaintyError(
            f"Unexpected unmatched regime records: raw={len(join_excl_raw)}, clip={len(join_excl_clip)}."
        )

    overall_df, regime_df, series_df = _build_lower_bound_comparison_tables(
        joined_raw,
        joined_clip,
        alpha=alpha,
        include_exploratory_intersections=include_expl,
    )

    dataset_sha_after = compute_file_sha256(dataset_path)
    if dataset_sha_before != dataset_sha_after:
        raise UncertaintyError("Cleaned panel dataset SHA-256 changed unexpectedly.")

    cfg_path_out = out_dir / "config_snapshot.yaml"
    q_out = out_dir / "calibration_quantiles.csv"
    raw_out = out_dir / "prediction_intervals_raw.csv"
    clip_out = out_dir / "prediction_intervals_zero_clipped.csv"
    overall_out = out_dir / "comparative_overall_metrics.csv"
    regime_out = out_dir / "comparative_regime_metrics.csv"
    series_out = out_dir / "paired_series_comparison.csv"
    excl_out = out_dir / "exclusions.json"
    summary_out = out_dir / "lower_bound_sensitivity_summary.md"
    meta_out = out_dir / "run_metadata.json"

    cfg_path_out.write_text(yaml.safe_dump(_to_json_safe(cfg), sort_keys=False), encoding="utf-8")
    q_a.to_csv(q_out, index=False)
    joined_raw.to_csv(raw_out, index=False)
    joined_clip.to_csv(clip_out, index=False)
    overall_df.to_csv(overall_out, index=False)
    regime_df.to_csv(regime_out, index=False)
    series_df.to_csv(series_out, index=False)

    exclusions_payload = {
        "raw_calibration_exclusions": excl_raw,
        "zero_clipped_calibration_exclusions": excl_clip,
        "volatility_threshold_exclusions": vol_excl,
        "join_exclusions_raw": join_excl_raw,
        "join_exclusions_zero_clipped": join_excl_clip,
    }
    with excl_out.open("w", encoding="utf-8") as handle:
        json.dump(_to_json_safe(exclusions_payload), handle, indent=2, allow_nan=False)
        handle.write("\n")

    lines = [
        f"# AgriPrice-UQ — Static Conformal Lower-Bound Sensitivity ({protocol_label})",
        "",
        f"- **Run ID:** `{run_id}` (v`{LOWER_BOUND_SENSITIVITY_VERSION}`)",
        f"- **Source Forecast Run ID:** `{source_meta.get('run_id', 'UNKNOWN')}`",
        f"- **Primary Base Forecaster (`OPEN`):** `{primary_model}`",
        f"- **Comparison (`D-06`):** `preserve_and_count` (`[yhat - q, yhat + q]`) vs `zero_clipped` (`[max(0, yhat - q), yhat + q]`)",
        "- **Trade-off Note:** Zero clipping enforces non-negativity of retail price bounds (`LKR/kg >= 0`), reduces interval width and Winkler interval score whenever `lower_raw < 0` and observed prices are non-negative, and leaves `upper` and calibration quantiles unchanged — at the cost of breaking residual-symmetry around `yhat` and shifting `signed_coverage_error` when `lower_raw < 0 <= actual`. Proposed default policy in `configs/e2_static_conformal.yaml` remains `preserve_and_count` (`OPEN`).",
        "",
        "## Overall Test Comparison (`delta = zero_clipped - raw_symmetric`)",
        "",
        "| Model | N | Clipped N | Cov (Raw) | Cov (Clipped) | Delta Cov | Width (Raw) | Width (Clipped) | Delta Width | IS (Raw) | IS (Clipped) | Delta IS |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in overall_df.to_dict(orient="records"):
        lines.append(
            f"| `{row['model']}` | {row['num_forecasts']} | {row['clipped_interval_count']} | "
            f"{row['empirical_coverage_raw']:.6f} | {row['empirical_coverage_zero_clipped']:.6f} | "
            f"{row['delta_empirical_coverage']:+.6f} | {row['mean_interval_width_raw']:.4f} | "
            f"{row['mean_interval_width_zero_clipped']:.4f} | {row['delta_mean_interval_width']:+.4f} | "
            f"{row['mean_interval_score_raw']:.4f} | {row['mean_interval_score_zero_clipped']:.4f} | "
            f"{row['delta_mean_interval_score']:+.4f} |"
        )
    summary_out.write_text("\n".join(lines) + "\n", encoding="utf-8")

    runtime_seconds = round(time.perf_counter() - t0, 4)
    all_warnings = list(gate_warnings)
    run_meta = _to_json_safe(
        {
            "run_id": run_id,
            "pipeline_version": LOWER_BOUND_SENSITIVITY_VERSION,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "protocol_label": protocol_label,
            "split_approved": split_approved,
            "allow_proposed_split_override": bool(allow_proposed_split),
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
            "nominal_coverage": round(1.0 - alpha, 6),
            "calibration_manifest": cal_manifest,
            "primary_base_model": primary_model,
            "default_proposed_policy_unchanged": "preserve_and_count",
            "policies_compared": ["preserve_and_count", "zero_clipped"],
            "seasonal_validation": seasonal_val,
            "provenance_warnings": all_warnings,
            "runtime_seconds": runtime_seconds,
            **_collect_git_and_packages(),
            "output_files_sha256": {
                "calibration_quantiles_csv": compute_file_sha256(q_out),
                "prediction_intervals_raw_csv": compute_file_sha256(raw_out),
                "prediction_intervals_zero_clipped_csv": compute_file_sha256(clip_out),
                "comparative_overall_metrics_csv": compute_file_sha256(overall_out),
                "comparative_regime_metrics_csv": compute_file_sha256(regime_out),
                "paired_series_comparison_csv": compute_file_sha256(series_out),
            },
        }
    )
    with meta_out.open("w", encoding="utf-8") as handle:
        json.dump(run_meta, handle, indent=2, allow_nan=False)
        handle.write("\n")

    output_paths = {
        "config_snapshot_yaml": cfg_path_out,
        "calibration_quantiles_csv": q_out,
        "prediction_intervals_raw_csv": raw_out,
        "prediction_intervals_zero_clipped_csv": clip_out,
        "comparative_overall_metrics_csv": overall_out,
        "comparative_regime_metrics_csv": regime_out,
        "paired_series_comparison_csv": series_out,
        "exclusions_json": excl_out,
        "lower_bound_sensitivity_summary_md": summary_out,
        "run_metadata_json": meta_out,
    }
    return overall_df, regime_df, output_paths
