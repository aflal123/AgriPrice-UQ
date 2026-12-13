"""End-to-end static split conformal calibration pipeline consuming saved E1 forecasts."""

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

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from agriprice_uq.data.preprocessing import compute_file_sha256
from agriprice_uq.uncertainty.metrics import evaluate_uncertainty_intervals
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


STATIC_CONFORMAL_VERSION = "1.0.0-static-conformal"
DEFAULT_CONFIG_PATH = Path("configs") / "e2_static_conformal.yaml"
DEFAULT_OUTPUT_ROOT = Path("results") / "uncertainty" / "static_conformal"
DEFAULT_PRESELECTED_SERIES: tuple[tuple[str, str], ...] = (
    ("CARROT", "Colombo"),
    ("GREEN CHILLIES", "Pettah"),
    ("TOMATOES", "Dambulla"),
)


def load_static_conformal_config(config_path: Path | str | None = None) -> dict[str, Any]:
    """Load and validate static split conformal YAML/JSON config."""
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    if not path.is_file():
        raise UncertaintyError(f"Static conformal config file not found: {path}")
    raw = path.read_text(encoding="utf-8")
    cfg = yaml.safe_load(raw) if path.suffix.lower() in (".yaml", ".yml") else json.loads(raw)
    if not isinstance(cfg, dict):
        raise UncertaintyError(f"Config at {path} must deserialize to a mapping.")
    alpha = float(cfg.get("alpha", 0.10))
    if alpha <= 0.0 or alpha >= 1.0:
        raise UncertaintyError(f"alpha must lie in (0, 1), got {alpha!r}.")
    cfg["alpha"] = alpha
    budget_val = cfg.get("calibration_budget", cfg.get("expected_calibration_samples", 52))
    try:
        budget_int = parse_strict_positive_int(budget_val, "calibration_budget")
    except ValueError as exc:
        raise UncertaintyError(str(exc)) from exc
    sel_mode = str(cfg.get("calibration_selection_mode", "latest_chronological"))
    if sel_mode not in VALID_CALIBRATION_SELECTION_MODES:
        raise UncertaintyError(
            f"Unsupported calibration_selection_mode={sel_mode!r}; "
            f"expected one of {list(VALID_CALIBRATION_SELECTION_MODES)}."
        )
    cfg["calibration_budget"] = budget_int
    cfg["expected_calibration_samples"] = budget_int
    cfg["calibration_selection_mode"] = sel_mode
    cfg["primary_base_model"] = str(cfg.get("primary_base_model", "pooled_lgbm"))
    cfg["negative_bound_policy"] = str(cfg.get("negative_bound_policy", "preserve_and_count"))
    try:
        if "evaluate_all_models" in cfg:
            cfg["evaluate_all_models"] = parse_strict_bool(
                cfg["evaluate_all_models"], "evaluate_all_models"
            )
        if "split_approved" in cfg:
            cfg["split_approved"] = parse_strict_bool(
                cfg["split_approved"], "split_approved"
            )
        aci_cfg = cfg.get("aci_controls")
        if isinstance(aci_cfg, dict) and "enabled" in aci_cfg:
            aci_cfg["enabled"] = parse_strict_bool(aci_cfg["enabled"], "aci_controls.enabled")
    except ValueError as exc:
        raise UncertaintyError(str(exc)) from exc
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


def _collect_git_and_packages() -> dict[str, Any]:
    pkgs: dict[str, str] = {}
    for pkg in ("pandas", "numpy", "pyyaml", "matplotlib", "lightgbm", "statsmodels"):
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


def _select_plot_series(
    intervals_df: pd.DataFrame,
    preselected: tuple[tuple[str, str], ...] = DEFAULT_PRESELECTED_SERIES,
    max_series: int = 3,
) -> list[tuple[str, str]]:
    available = {
        (str(r.vegetable_type), str(r.retail_market))
        for r in intervals_df[["vegetable_type", "retail_market"]].drop_duplicates().itertuples(index=False)
    }
    chosen: list[tuple[str, str]] = [pair for pair in preselected if pair in available]
    if len(chosen) < max_series:
        for pair in sorted(available):
            if pair not in chosen:
                chosen.append(pair)
            if len(chosen) >= max_series:
                break
    return chosen[:max_series]


def _save_intervals_figure(
    intervals_df: pd.DataFrame,
    *,
    primary_model: str,
    output_path: Path,
    dpi: int = 300,
    protocol_label: str = "PROPOSED PROTOCOL — DIAGNOSTIC RESEARCH RESULTS",
) -> None:
    model_df = intervals_df.loc[intervals_df["model"] == primary_model].copy()
    if model_df.empty:
        first_model = sorted(intervals_df["model"].astype(str).unique())[0]
        model_df = intervals_df.loc[intervals_df["model"] == first_model].copy()
        plot_model = first_model
    else:
        plot_model = primary_model

    chosen = _select_plot_series(model_df)
    if not chosen:
        return

    fig, axes = plt.subplots(
        len(chosen),
        1,
        figsize=(12.0, 3.7 * len(chosen)),
        constrained_layout=True,
    )
    if len(chosen) == 1:
        axes = [axes]

    for ax, (veg, mkt) in zip(axes, chosen):
        sub = model_df.loc[
            (model_df["vegetable_type"] == veg) & (model_df["retail_market"] == mkt)
        ].sort_values("target_seq_idx")
        x = sub["target_seq_idx"].to_numpy(dtype=np.int64)
        y_act = sub["actual"].to_numpy(dtype=np.float64)
        y_pred = sub["predicted"].to_numpy(dtype=np.float64)
        lo = sub["lower"].to_numpy(dtype=np.float64)
        hi = sub["upper"].to_numpy(dtype=np.float64)
        q_val = float(sub["conformal_quantile"].iloc[0])
        cov = float(sub["covered"].mean()) * 100.0

        ax.fill_between(
            x,
            lo,
            hi,
            color="#4a90e2",
            alpha=0.22,
            label=f"90% Static Conformal PI (q = ±{q_val:.2f})",
        )
        ax.plot(x, y_pred, color="#1f6f8b", linestyle="--", linewidth=1.4, label=f"Predicted ({plot_model})")
        ax.plot(x, y_act, color="#111111", linewidth=1.8, label="Actual retail_price")
        miss_mask = ~sub["covered"].to_numpy(dtype=bool)
        if np.any(miss_mask):
            ax.scatter(
                x[miss_mask],
                y_act[miss_mask],
                color="#c84b31",
                s=28,
                zorder=5,
                label="Outside interval",
            )
        ax.set_title(f"{veg} — {mkt} | Test Coverage = {cov:.1f}% ({int(sub['covered'].sum())}/{len(sub)})")
        ax.set_xlabel("Sequential Week Index")
        ax.set_ylabel("Retail Price (LKR/kg)")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="best", ncol=2, fontsize=8.5)

    fig.suptitle(
        f"Static Split Conformal Intervals ({plot_model})\n{protocol_label}",
        fontsize=11.5,
        fontweight="bold",
    )
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _render_summary_md(
    *,
    run_meta: dict[str, Any],
    overall_df: pd.DataFrame,
    quantiles_df: pd.DataFrame,
    exclusions: list[dict[str, Any]],
) -> str:
    ov = overall_df.loc[overall_df["aggregation_level"] == "overall"].sort_values("model")
    q_med = quantiles_df.groupby("model")["quantile_q"].agg(["count", "min", "median", "max"])

    lines = [
        f"# AgriPrice-UQ — Static Split Conformal Prediction ({run_meta['protocol_label']})",
        "",
        f"- **Run ID:** `{run_meta['run_id']}`",
        f"- **Source Forecast Run ID:** `{run_meta['source_forecast_run_id']}`",
        f"- **Primary Base Model (Predeclared Diagnostic / OPEN):** `{run_meta['primary_base_model']}`",
        f"- **Nominal Coverage / Alpha:** `90%` (`alpha = {run_meta['alpha']}`)",
        f"- **Negative Bound Policy (OPEN):** `{run_meta['negative_bound_policy']}`",
        f"- **Excluded Series-Model Pairs:** `{len(exclusions)}`",
        "",
        "## Test Period Uncertainty Metrics (Static Series-Specific Conformal)",
        "",
        "| Model | Forecasts | Series | Empirical Coverage | Signed Err | Abs Err | Mean Width | Mean Interval Score | Neg Lower Bounds |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, r in ov.iterrows():
        lines.append(
            f"| `{r['model']}` | {int(r['num_forecasts'])} | {int(r['num_series'])} | "
            f"{r['empirical_coverage']:.4f} | {r['signed_coverage_error']:+.4f} | "
            f"{r['absolute_coverage_error']:.4f} | {r['mean_interval_width']:.2f} | "
            f"{r['mean_interval_score']:.2f} | {int(r['negative_lower_bound_count'])} |"
        )

    lines.extend(
        [
            "",
            "## Series-Specific Calibration Thresholds (`q` Summary Across Series)",
            "",
            "| Model | Series Count | Min `q` | Median `q` | Max `q` |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for model_name, row in q_med.iterrows():
        lines.append(
            f"| `{model_name}` | {int(row['count'])} | {row['min']:.2f} | "
            f"{row['median']:.2f} | {row['max']:.2f} |"
        )

    lines.extend(
        [
            "",
            "> **Methodological Note:** Panel rows across markets/vegetables exhibit temporal and cross-sectional dependence; "
            "finite-sample conformal calibration does not guarantee 90% conditional coverage across dependent time-series regimes. "
            "Contemporaneous block-bootstrap uncertainty intervals remain `OUTSTANDING`.",
        ]
    )
    return "\n".join(lines) + "\n"


def run_static_conformal_pipeline(
    *,
    predictions_csv: Path | str,
    config_path: Path | str | None = None,
    config: dict[str, Any] | None = None,
    source_metadata_json: Path | str | None = None,
    output_dir: Path | str | None = None,
    dpi: int = 300,
    allow_proposed_split: bool = False,
) -> tuple[pd.DataFrame, dict[str, Path]]:
    """Run static split conformal calibration on saved baseline forecast outputs."""
    t0 = time.perf_counter()
    cfg = dict(config) if config is not None else load_static_conformal_config(config_path)

    pred_path = Path(predictions_csv)
    if not pred_path.is_file():
        raise UncertaintyError(f"Forecast predictions CSV not found: {pred_path}")

    if source_metadata_json is not None:
        meta_path = Path(source_metadata_json)
    else:
        candidate = pred_path.parent / "run_metadata.json"
        meta_path = candidate if candidate.is_file() else None

    source_meta: dict[str, Any] = {}
    meta_present = bool(meta_path is not None and meta_path.is_file())
    if meta_present and meta_path is not None:
        source_meta = json.loads(meta_path.read_text(encoding="utf-8"))

    split_manifest = source_meta.get("split_manifest", {})
    if split_manifest and not isinstance(split_manifest, dict):
        raise UncertaintyError("source_meta['split_manifest'] must be a mapping.")

    expected_preds_sha = (source_meta.get("output_files_sha256") or {}).get("forecast_predictions_csv")
    try:
        preds_sha, sha_warnings = verify_file_provenance_sha256(
            pred_path, expected_preds_sha, label="forecast_predictions_csv"
        )
    except ValueError as exc:
        raise UncertaintyError(str(exc)) from exc

    incomplete_reasons: list[str] = list(sha_warnings)
    src_dataset = source_meta.get("dataset", {})
    if meta_present and (not isinstance(src_dataset, dict) or not src_dataset.get("sha256_before")):
        incomplete_reasons.append("Source metadata missing recorded dataset sha256_before checksum.")

    try:
        split_approved, protocol_label, gate_warnings = resolve_protocol_gate(
            source_meta,
            cfg_split_approved=cfg.get("split_approved") if "split_approved" in cfg else None,
            allow_proposed_split=allow_proposed_split,
            source_metadata_present=meta_present,
            incomplete_provenance_reasons=incomplete_reasons,
        )
        evaluate_all = parse_strict_bool(
            cfg.get("evaluate_all_models", True), "evaluate_all_models"
        )
        cal_budget = parse_strict_positive_int(
            cfg.get("calibration_budget", cfg.get("expected_calibration_samples", 52)),
            "calibration_budget",
        )
    except ValueError as exc:
        raise UncertaintyError(str(exc)) from exc

    if isinstance(src_dataset, dict) and src_dataset:
        if "source_unmodified" in src_dataset:
            try:
                src_unmod = parse_strict_bool(
                    src_dataset["source_unmodified"], "source_meta.dataset.source_unmodified"
                )
            except ValueError as exc:
                raise UncertaintyError(str(exc)) from exc
            if not src_unmod:
                raise UncertaintyError("Source dataset marked modified in source run metadata.")
        if (
            src_dataset.get("sha256_before")
            and src_dataset.get("sha256_after")
            and src_dataset["sha256_before"] != src_dataset["sha256_after"]
        ):
            raise UncertaintyError("Source metadata reports mismatched dataset SHA-256 digests.")

    alpha = float(cfg.get("alpha", 0.10))
    cal_mode = str(cfg.get("calibration_selection_mode", "latest_chronological"))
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

    try:
        cal_history_manifest = resolve_calibration_window(
            avail_cal_range,
            calibration_budget=cal_budget,
            selection_mode=cal_mode,
        )
    except ValueError as exc:
        raise UncertaintyError(str(exc)) from exc

    provenance_warnings = gate_warnings

    primary_model = str(cfg.get("primary_base_model", "pooled_lgbm"))
    neg_policy = str(cfg.get("negative_bound_policy", "preserve_and_count"))
    requested_models = cfg.get("models")
    if requested_models is None and not evaluate_all:
        requested_models = [primary_model]

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"sc_{stamp}_{uuid.uuid4().hex[:6]}"
    out_dir = Path(output_dir) if output_dir is not None else DEFAULT_OUTPUT_ROOT / "runs" / run_id
    if (out_dir / "run_metadata.json").exists():
        raise UncertaintyError(
            f"Overwrite protection: existing run_metadata.json found in {out_dir}."
        )
    out_dir.mkdir(parents=True, exist_ok=True)

    meta_sha = compute_file_sha256(meta_path) if meta_path is not None and meta_path.is_file() else None
    predictions_df = pd.read_csv(pred_path, float_precision="round_trip")
    if "target" in predictions_df.columns:
        targets_present = sorted(set(predictions_df["target"].astype(str)))
        if targets_present != ["retail_price"]:
            raise UncertaintyError(
                f"Expected primary target ['retail_price'] in predictions, got {targets_present}."
            )

    cal_res_df, cal_quant_df, intervals_df, exclusions = calibrate_static_conformal(
        predictions_df,
        models=requested_models,
        alpha=alpha,
        expected_calibration_samples=cal_budget,
        available_calibration_range=avail_cal_range,
        expected_test_range=test_range,
        calibration_selection_mode=cal_mode,
        negative_bound_policy=neg_policy,
    )
    overall_df, series_df = evaluate_uncertainty_intervals(intervals_df, alpha=alpha)

    env_info = _collect_git_and_packages()
    runtime_sec = time.perf_counter() - t0
    run_meta = _to_json_safe(
        {
            "run_id": run_id,
            "pipeline_version": STATIC_CONFORMAL_VERSION,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "protocol_label": protocol_label,
            "split_approved": split_approved,
            "allow_proposed_split_override": bool(allow_proposed_split),
            "source_forecast_run_id": source_meta.get("run_id"),
            "source_git_commit": source_meta.get("git_commit"),
            "source_predictions_csv": str(pred_path),
            "source_predictions_sha256": preds_sha,
            "source_metadata_json": str(meta_path) if meta_path is not None else None,
            "source_metadata_sha256": meta_sha,
            "source_dataset_sha256": source_meta.get("dataset", {}).get("sha256_before"),
            "alpha": alpha,
            "nominal_coverage": 1.0 - alpha,
            "expected_calibration_samples": cal_budget,
            "calibration_history_manifest": cal_history_manifest,
            "provenance_warnings": provenance_warnings,
            "primary_base_model": primary_model,
            "base_model_decision_status": "OPEN",
            "negative_bound_policy": neg_policy,
            "negative_bound_decision_status": "OPEN",
            "exclusions_count": len(exclusions),
            "runtime_seconds": round(float(runtime_sec), 4),
            **env_info,
        }
    )

    cfg_path = out_dir / "config_snapshot.yaml"
    meta_out = out_dir / "run_metadata.json"
    cal_res_out = out_dir / "calibration_residuals.csv"
    cal_q_out = out_dir / "calibration_quantiles.csv"
    int_out = out_dir / "prediction_intervals.csv"
    ov_out = out_dir / "uncertainty_metrics.csv"
    ser_out = out_dir / "series_uncertainty_metrics.csv"
    excl_out = out_dir / "exclusions.json"
    md_out = out_dir / "static_conformal_summary.md"
    fig_out = out_dir / "prediction_intervals_sample_series.png"

    cfg_path.write_text(yaml.safe_dump(_to_json_safe(cfg), sort_keys=False), encoding="utf-8")
    meta_out.write_text(json.dumps(run_meta, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    excl_out.write_text(
        json.dumps(_to_json_safe(exclusions), indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    cal_res_df.to_csv(cal_res_out, index=False)
    cal_quant_df.to_csv(cal_q_out, index=False)
    intervals_df.to_csv(int_out, index=False)
    overall_df.to_csv(ov_out, index=False)
    series_df.to_csv(ser_out, index=False)
    run_meta["output_files_sha256"] = {
        "calibration_residuals_csv": compute_file_sha256(cal_res_out),
        "calibration_quantiles_csv": compute_file_sha256(cal_q_out),
        "prediction_intervals_csv": compute_file_sha256(int_out),
        "uncertainty_metrics_csv": compute_file_sha256(ov_out),
        "series_uncertainty_metrics_csv": compute_file_sha256(ser_out),
    }
    meta_out.write_text(json.dumps(run_meta, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    md_out.write_text(
        _render_summary_md(
            run_meta=run_meta,
            overall_df=overall_df,
            quantiles_df=cal_quant_df,
            exclusions=exclusions,
        ),
        encoding="utf-8",
    )
    _save_intervals_figure(
        intervals_df,
        primary_model=primary_model,
        output_path=fig_out,
        dpi=dpi,
        protocol_label=protocol_label,
    )

    return overall_df, {
        "config_snapshot_yaml": cfg_path,
        "run_metadata_json": meta_out,
        "calibration_residuals_csv": cal_res_out,
        "calibration_quantiles_csv": cal_q_out,
        "prediction_intervals_csv": int_out,
        "uncertainty_metrics_csv": ov_out,
        "series_uncertainty_metrics_csv": ser_out,
        "exclusions_json": excl_out,
        "static_conformal_summary_md": md_out,
        "prediction_intervals_figure_png": fig_out,
    }
