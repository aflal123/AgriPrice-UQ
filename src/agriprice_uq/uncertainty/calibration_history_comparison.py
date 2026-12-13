"""Controlled calibration-history comparative experiment (full 52w vs latest 26w)."""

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
from agriprice_uq.uncertainty.metrics import (
    evaluate_uncertainty_intervals,
    summarize_interval_slice,
)
from agriprice_uq.uncertainty.static_conformal import (
    VALID_NEGATIVE_BOUND_POLICIES,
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


HISTORY_COMPARISON_VERSION = "1.0.0-calibration-history"
CALIBRATION_HISTORY_VERSION = HISTORY_COMPARISON_VERSION
DEFAULT_CONFIG_PATH = Path("configs") / "calibration_history_comparison.yaml"
DEFAULT_CLEANED_CSV = Path("data") / "processed" / "agricultural_prices_cleaned.csv"
DEFAULT_OUTPUT_ROOT = Path("results") / "uncertainty" / "calibration_history"


def load_calibration_history_config(config_path: Path | str | None = None) -> dict[str, Any]:
    """Load and validate calibration-history comparative experiment YAML/JSON configuration."""
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    if not path.is_file():
        raise UncertaintyError(f"Calibration history config file not found: {path}")
    raw = path.read_text(encoding="utf-8")
    cfg = yaml.safe_load(raw) if path.suffix.lower() in (".yaml", ".yml") else json.loads(raw)
    if not isinstance(cfg, dict):
        raise UncertaintyError(f"Config at {path} must deserialize to a mapping.")

    alpha = float(cfg.get("alpha", 0.10))
    if not np.isfinite(alpha) or alpha <= 0.0 or alpha >= 1.0:
        raise UncertaintyError(f"alpha must lie strictly inside (0, 1), got {alpha!r}.")
    cfg["alpha"] = alpha

    try:
        full_budget = parse_strict_positive_int(
            cfg.get("full_calibration_budget", 52), "full_calibration_budget"
        )
        red_budget = parse_strict_positive_int(
            cfg.get("reduced_calibration_budget", 26), "reduced_calibration_budget"
        )
        if "evaluate_all_models" in cfg:
            cfg["evaluate_all_models"] = parse_strict_bool(
                cfg["evaluate_all_models"], "evaluate_all_models"
            )
        if "split_approved" in cfg:
            cfg["split_approved"] = parse_strict_bool(cfg["split_approved"], "split_approved")
    except ValueError as exc:
        raise UncertaintyError(str(exc)) from exc

    if red_budget >= full_budget:
        raise UncertaintyError(
            f"reduced_calibration_budget ({red_budget}) must be strictly smaller than "
            f"full_calibration_budget ({full_budget})."
        )
    sel_mode = str(cfg.get("calibration_selection_mode", "latest_chronological"))
    if sel_mode not in VALID_CALIBRATION_SELECTION_MODES:
        raise UncertaintyError(
            f"Unsupported calibration_selection_mode={sel_mode!r}; "
            f"expected one of {list(VALID_CALIBRATION_SELECTION_MODES)}."
        )
    neg_policy = str(cfg.get("negative_bound_policy", "preserve_and_count"))
    if neg_policy not in VALID_NEGATIVE_BOUND_POLICIES:
        raise UncertaintyError(
            f"Unsupported negative_bound_policy={neg_policy!r}; "
            f"expected one of {list(VALID_NEGATIVE_BOUND_POLICIES)}."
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

    cfg["full_calibration_budget"] = full_budget
    cfg["reduced_calibration_budget"] = red_budget
    cfg["calibration_selection_mode"] = sel_mode
    cfg["negative_bound_policy"] = neg_policy
    cfg["primary_base_model"] = str(cfg.get("primary_base_model", "pooled_lgbm"))
    cfg["regime_config"] = reg_cfg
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


def _compute_window_seasonal_composition(
    seasonal_df: pd.DataFrame,
    cal_range: tuple[int, int] | list[int],
) -> dict[str, Any]:
    """Summarize Maha/Yala calendar-week composition of a calibration window."""
    lo, hi = int(cal_range[0]), int(cal_range[1])
    win_df = seasonal_df.loc[
        (seasonal_df["target_seq_idx"] >= lo) & (seasonal_df["target_seq_idx"] <= hi)
    ].copy()
    week_table = win_df[
        ["target_seq_idx", "week_number", "seasonal_regime"]
    ].drop_duplicates()
    n_weeks = int(len(week_table))
    counts = week_table["seasonal_regime"].value_counts().to_dict()
    maha_wks = int(counts.get("Maha", 0))
    yala_wks = int(counts.get("Yala", 0))
    return {
        "range": [lo, hi],
        "unique_calendar_weeks": n_weeks,
        "week_numbers": [
            int(week_table["week_number"].min()) if n_weeks else None,
            int(week_table["week_number"].max()) if n_weeks else None,
        ],
        "maha_weeks": maha_wks,
        "yala_weeks": yala_wks,
        "maha_share": round(maha_wks / n_weeks, 6) if n_weeks else None,
        "yala_share": round(yala_wks / n_weeks, 6) if n_weeks else None,
        "panel_rows": int(len(win_df)),
    }


def _verify_and_align_common_set(
    joined_full: pd.DataFrame,
    joined_red: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, Any]]]:
    """Enforce identical eligible forecast origins, predictions, actuals, and regimes."""
    key_cols = ["model", "vegetable_type", "retail_market", "origin_seq_idx", "target_seq_idx"]
    full_sorted = joined_full.sort_values(key_cols, kind="mergesort").reset_index(drop=True)
    red_sorted = joined_red.sort_values(key_cols, kind="mergesort").reset_index(drop=True)

    full_keys = {tuple(r) for r in full_sorted[key_cols].itertuples(index=False, name=None)}
    red_keys = {tuple(r) for r in red_sorted[key_cols].itertuples(index=False, name=None)}
    common_keys = full_keys & red_keys
    if not common_keys:
        raise UncertaintyError(
            "Full and reduced calibration conditions share zero common eligible forecast keys."
        )

    unmatched_records: list[dict[str, Any]] = []
    for key in sorted(full_keys - red_keys):
        unmatched_records.append(
            {
                "model": key[0],
                "vegetable_type": key[1],
                "retail_market": key[2],
                "origin_seq_idx": int(key[3]),
                "target_seq_idx": int(key[4]),
                "reason": "missing_in_reduced_calibration_condition",
            }
        )
    for key in sorted(red_keys - full_keys):
        unmatched_records.append(
            {
                "model": key[0],
                "vegetable_type": key[1],
                "retail_market": key[2],
                "origin_seq_idx": int(key[3]),
                "target_seq_idx": int(key[4]),
                "reason": "missing_in_full_calibration_condition",
            }
        )

    if unmatched_records:
        common_df = pd.DataFrame(sorted(common_keys), columns=key_cols)
        matched_full = full_sorted.merge(common_df, on=key_cols, how="inner").sort_values(
            key_cols, kind="mergesort"
        ).reset_index(drop=True)
        matched_red = red_sorted.merge(common_df, on=key_cols, how="inner").sort_values(
            key_cols, kind="mergesort"
        ).reset_index(drop=True)
    else:
        matched_full = full_sorted
        matched_red = red_sorted

    # Verify matched experimental controls across both conditions
    if len(matched_full) != len(matched_red):
        raise UncertaintyError("Matched comparison frames differ in length unexpectedly.")
    for col in key_cols:
        if not np.array_equal(matched_full[col].to_numpy(), matched_red[col].to_numpy()):
            raise UncertaintyError(f"Matched comparison key column '{col}' is misaligned.")

    for float_col in ("predicted", "actual", "volatility_threshold"):
        if not np.allclose(
            matched_full[float_col].to_numpy(dtype=np.float64),
            matched_red[float_col].to_numpy(dtype=np.float64),
            atol=1e-12,
            rtol=0.0,
        ):
            raise UncertaintyError(
                f"Matched control invariant violated: '{float_col}' differs between 52w and 26w."
            )
    for cat_col in ("seasonal_regime", "volatility_regime", "negative_bound_policy"):
        if not np.array_equal(
            matched_full[cat_col].astype(str).to_numpy(),
            matched_red[cat_col].astype(str).to_numpy(),
        ):
            raise UncertaintyError(
                f"Matched control invariant violated: '{cat_col}' differs between 52w and 26w."
            )

    return matched_full, matched_red, unmatched_records


def _build_comparative_metric_tables(
    matched_full: pd.DataFrame,
    matched_red: pd.DataFrame,
    q_full_df: pd.DataFrame,
    q_red_df: pd.DataFrame,
    *,
    alpha: float,
    full_budget: int,
    red_budget: int,
    include_exploratory_intersections: bool,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute overall, regime-conditional, series-level, and paired quantile differences."""
    ov_full, ser_full = evaluate_uncertainty_intervals(matched_full, alpha=alpha)
    ov_red, ser_red = evaluate_uncertainty_intervals(matched_red, alpha=alpha)

    ov_full_top = ov_full.loc[ov_full["aggregation_level"] == "overall"].copy()
    ov_red_top = ov_red.loc[ov_red["aggregation_level"] == "overall"].copy()

    metric_cols = [
        "empirical_coverage",
        "signed_coverage_error",
        "absolute_coverage_error",
        "mean_interval_width",
        "median_interval_width",
        "mean_interval_score",
        "median_interval_score",
        "negative_lower_bound_count",
        "negative_lower_bound_rate",
    ]

    overall_merged = ov_full_top.merge(
        ov_red_top,
        on=["model", "aggregation_level", "group_value", "num_forecasts", "num_series", "nominal_coverage"],
        how="inner",
        suffixes=("_full", "_reduced"),
    ).sort_values("model", kind="mergesort")
    overall_merged["full_calibration_budget"] = full_budget
    overall_merged["reduced_calibration_budget"] = red_budget
    for col in metric_cols:
        diff = overall_merged[f"{col}_reduced"].to_numpy(dtype=np.float64) - overall_merged[
            f"{col}_full"
        ].to_numpy(dtype=np.float64)
        overall_merged[f"delta_{col}"] = np.round(diff, 6)

    # Regime-conditional comparison table
    from agriprice_uq.regimes.evaluation import evaluate_regime_conditional_uncertainty

    rg_full = evaluate_regime_conditional_uncertainty(
        matched_full,
        alpha=alpha,
        include_exploratory_intersections=include_exploratory_intersections,
    )
    rg_red = evaluate_regime_conditional_uncertainty(
        matched_red,
        alpha=alpha,
        include_exploratory_intersections=include_exploratory_intersections,
    )
    rg_merged = rg_full.merge(
        rg_red,
        on=["model", "regime_dimension", "regime_label", "num_forecasts", "num_series", "nominal_coverage"],
        how="inner",
        suffixes=("_full", "_reduced"),
    )
    rg_merged["full_calibration_budget"] = full_budget
    rg_merged["reduced_calibration_budget"] = red_budget
    for col in metric_cols:
        diff = rg_merged[f"{col}_reduced"].to_numpy(dtype=np.float64) - rg_merged[
            f"{col}_full"
        ].to_numpy(dtype=np.float64)
        rg_merged[f"delta_{col}"] = np.round(diff, 6)

    # Paired calibration quantile differences per (model, vegetable_type, retail_market)
    matched_series_keys = (
        matched_full[["model", "vegetable_type", "retail_market"]].drop_duplicates()
    )
    qf = q_full_df.merge(matched_series_keys, on=["model", "vegetable_type", "retail_market"], how="inner")
    qr = q_red_df.merge(matched_series_keys, on=["model", "vegetable_type", "retail_market"], how="inner")
    paired_q = qf.merge(
        qr,
        on=["model", "vegetable_type", "retail_market", "alpha", "nominal_coverage"],
        how="inner",
        suffixes=("_full", "_reduced"),
    ).sort_values(["model", "vegetable_type", "retail_market"], kind="mergesort").reset_index(drop=True)
    q_f_vals = paired_q["quantile_q_full"].to_numpy(dtype=np.float64)
    q_r_vals = paired_q["quantile_q_reduced"].to_numpy(dtype=np.float64)
    paired_q["delta_quantile_q"] = np.round(q_r_vals - q_f_vals, 6)
    paired_q["abs_delta_quantile_q"] = np.round(np.abs(q_r_vals - q_f_vals), 6)
    paired_q["ratio_quantile_q"] = np.where(
        q_f_vals > 0.0, np.round(q_r_vals / q_f_vals, 6), np.nan
    )
    paired_q["pct_change_quantile_q"] = np.where(
        q_f_vals > 0.0, np.round(((q_r_vals - q_f_vals) / q_f_vals) * 100.0, 4), np.nan
    )
    paired_q["quantile_direction"] = np.where(
        q_r_vals > q_f_vals,
        "widened",
        np.where(q_r_vals < q_f_vals, "narrowed", "unchanged"),
    )

    # Paired per-series comparison combining quantiles + series test interval metrics
    paired_series = ser_full.merge(
        ser_red,
        on=["model", "vegetable_type", "retail_market", "num_forecasts", "num_series", "nominal_coverage"],
        how="inner",
        suffixes=("_full", "_reduced"),
    ).sort_values(["model", "vegetable_type", "retail_market"], kind="mergesort").reset_index(drop=True)
    for col in metric_cols + ["conformal_quantile"]:
        if f"{col}_full" in paired_series.columns and f"{col}_reduced" in paired_series.columns:
            diff = paired_series[f"{col}_reduced"].to_numpy(dtype=np.float64) - paired_series[
                f"{col}_full"
            ].to_numpy(dtype=np.float64)
            paired_series[f"delta_{col}"] = np.round(diff, 6)

    return overall_merged, rg_merged, paired_series, paired_q


def _save_coverage_comparison_figure(
    overall_cmp: pd.DataFrame,
    regime_cmp: pd.DataFrame,
    *,
    primary_model: str,
    full_budget: int,
    red_budget: int,
    output_path: Path,
    dpi: int = 300,
    protocol_label: str,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), constrained_layout=True)

    # Left panel: Overall empirical coverage across all 4 models (52w vs 26w)
    models = overall_cmp["model"].tolist()
    x_m = np.arange(len(models), dtype=np.float64)
    w = 0.36
    cov_f = overall_cmp["empirical_coverage_full"].to_numpy(dtype=np.float64) * 100.0
    cov_r = overall_cmp["empirical_coverage_reduced"].to_numpy(dtype=np.float64) * 100.0
    b1 = axes[0].bar(x_m - w / 2, cov_f, width=w, color="#1f6f8b", label=f"Full {full_budget}w")
    b2 = axes[0].bar(x_m + w / 2, cov_r, width=w, color="#e07a5f", label=f"Reduced {red_budget}w (latest)")
    axes[0].axhline(90.0, color="#c84b31", linestyle="--", linewidth=1.3, label="90.0% Nominal")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2.0, h + 0.6, f"{h:.2f}%", ha="center", va="bottom", fontsize=7.5)
    axes[0].set_xticks(x_m)
    axes[0].set_xticklabels(models, rotation=12)
    axes[0].set_ylim(0.0, 108.0)
    axes[0].set_ylabel("Empirical Coverage (%)")
    axes[0].set_title("Overall Test Coverage Across Base Models")
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].legend(loc="lower right", fontsize=8.0)

    # Right panel: Regime-conditional coverage for primary base model (52w vs 26w)
    prim_rg = regime_cmp.loc[
        (regime_cmp["model"] == primary_model)
        & (regime_cmp["regime_dimension"].isin(["overall", "seasonal", "volatility"]))
    ].set_index("regime_label")
    order = [r for r in ("All", "Maha", "Yala", "Low Volatility", "High Volatility") if r in prim_rg.index]
    x_r = np.arange(len(order), dtype=np.float64)
    rc_f = [float(prim_rg.loc[r, "empirical_coverage_full"]) * 100.0 for r in order]
    rc_r = [float(prim_rg.loc[r, "empirical_coverage_reduced"]) * 100.0 for r in order]
    br1 = axes[1].bar(x_r - w / 2, rc_f, width=w, color="#1f6f8b", label=f"Full {full_budget}w")
    br2 = axes[1].bar(x_r + w / 2, rc_r, width=w, color="#e07a5f", label=f"Reduced {red_budget}w (latest)")
    axes[1].axhline(90.0, color="#c84b31", linestyle="--", linewidth=1.3, label="90.0% Nominal")
    for bars in (br1, br2):
        for bar in bars:
            h = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2.0, h + 0.6, f"{h:.2f}%", ha="center", va="bottom", fontsize=7.5)
    axes[1].set_xticks(x_r)
    axes[1].set_xticklabels(order, rotation=12)
    axes[1].set_ylim(0.0, 108.0)
    axes[1].set_ylabel("Empirical Coverage (%)")
    axes[1].set_title(f"{primary_model}: Regime-Conditional Coverage ({full_budget}w vs {red_budget}w)")
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    axes[1].legend(loc="lower right", fontsize=8.0)

    fig.suptitle(
        f"Calibration History Comparison: Empirical Coverage ({full_budget}w vs Latest {red_budget}w)\n{protocol_label}",
        fontsize=11.5,
        fontweight="bold",
    )
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _save_width_and_score_comparison_figure(
    regime_cmp: pd.DataFrame,
    *,
    primary_model: str,
    full_budget: int,
    red_budget: int,
    output_path: Path,
    dpi: int = 300,
    protocol_label: str,
) -> None:
    prim_rg = regime_cmp.loc[
        (regime_cmp["model"] == primary_model)
        & (regime_cmp["regime_dimension"].isin(["overall", "seasonal", "volatility"]))
    ].set_index("regime_label")
    order = [r for r in ("All", "Maha", "Yala", "Low Volatility", "High Volatility") if r in prim_rg.index]
    x = np.arange(len(order), dtype=np.float64)
    w = 0.36

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0), constrained_layout=True)
    for col_idx, (metric, ylabel, title) in enumerate(
        (
            ("mean_interval_width", "Mean Interval Width (LKR/kg)", f"{primary_model}: Mean Interval Width"),
            ("mean_interval_score", "Mean Interval Score (Winkler, alpha=0.10)", f"{primary_model}: Mean Interval Score"),
        )
    ):
        ax = axes[col_idx]
        vals_f = [float(prim_rg.loc[r, f"{metric}_full"]) for r in order]
        vals_r = [float(prim_rg.loc[r, f"{metric}_reduced"]) for r in order]
        b1 = ax.bar(x - w / 2, vals_f, width=w, color="#2a9d8f", label=f"Full {full_budget}w")
        b2 = ax.bar(x + w / 2, vals_r, width=w, color="#e76f51", label=f"Reduced {red_budget}w (latest)")
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2.0, h + 1.5, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(x)
        ax.set_xticklabels(order, rotation=12)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(loc="best", fontsize=8.0)

    fig.suptitle(
        f"Calibration History Comparison: Interval Width & Interval Score ({full_budget}w vs Latest {red_budget}w)\n{protocol_label}",
        fontsize=11.5,
        fontweight="bold",
    )
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _save_paired_quantile_diff_figure(
    paired_q: pd.DataFrame,
    *,
    primary_model: str,
    full_budget: int,
    red_budget: int,
    output_path: Path,
    dpi: int = 300,
    protocol_label: str,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0), constrained_layout=True)

    # Left: Distribution of paired quantile differences (q_reduced - q_full) for primary model
    prim_q = paired_q.loc[paired_q["model"] == primary_model, "delta_quantile_q"].to_numpy(dtype=np.float64)
    axes[0].hist(prim_q, bins=24, color="#3d5a80", edgecolor="#ffffff", alpha=0.9)
    axes[0].axvline(0.0, color="#c84b31", linestyle="--", linewidth=1.4, label="Zero Difference (q_26w = q_52w)")
    axes[0].axvline(float(np.median(prim_q)), color="#2a9d8f", linestyle="-", linewidth=1.5, label=f"Median delta = {np.median(prim_q):+.2f}")
    axes[0].set_xlabel(f"Paired Quantile Difference: q_{red_budget}w - q_{full_budget}w (LKR/kg)")
    axes[0].set_ylabel("Number of Series")
    axes[0].set_title(f"{primary_model}: Distribution of Paired Quantile Shifts")
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].legend(loc="best", fontsize=8.0)

    # Right: Boxplot of paired quantile differences across all models
    models = sorted(paired_q["model"].unique().tolist())
    data = [paired_q.loc[paired_q["model"] == m, "delta_quantile_q"].to_numpy(dtype=np.float64) for m in models]
    axes[1].boxplot(data, tick_labels=models, showfliers=True)
    axes[1].axhline(0.0, color="#c84b31", linestyle="--", linewidth=1.2)
    axes[1].set_ylabel(f"q_{red_budget}w - q_{full_budget}w (LKR/kg)")
    axes[1].set_title("Paired Quantile Shift Distribution by Model")
    axes[1].tick_params(axis="x", rotation=12)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle(
        f"Paired Series-Level Conformal Threshold Changes ({red_budget}w - {full_budget}w)\n{protocol_label}",
        fontsize=11.5,
        fontweight="bold",
    )
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _render_summary_md(
    *,
    run_meta: dict[str, Any],
    overall_cmp: pd.DataFrame,
    regime_cmp: pd.DataFrame,
    paired_q: pd.DataFrame,
    comp_full: dict[str, Any],
    comp_red: dict[str, Any],
    primary_model: str,
) -> str:
    full_b = run_meta["full_calibration_budget"]
    red_b = run_meta["reduced_calibration_budget"]
    lines = [
        f"# AgriPrice-UQ — Calibration-History Sensitivity Comparison ({run_meta['protocol_label']})",
        "",
        f"- **Run ID:** `{run_meta['run_id']}` (v`{HISTORY_COMPARISON_VERSION}`)",
        f"- **Source Forecast Run ID:** `{run_meta['source_forecast_run_id']}`",
        f"- **Primary Base Forecaster (OPEN):** `{primary_model}`",
        f"- **Condition A (Full Calibration):** `{full_b}` weeks (`{comp_full['range'][0]}..{comp_full['range'][1]}`, rank `k = {run_meta['full_conformal_rank_k']}`) — **{comp_full['maha_weeks']} Maha / {comp_full['yala_weeks']} Yala** ({comp_full['maha_share']*100:.2f}% / {comp_full['yala_share']*100:.2f}%)",
        f"- **Condition B (Reduced Latest):** `{red_b}` weeks (`{comp_red['range'][0]}..{comp_red['range'][1]}`, rank `k = {run_meta['reduced_conformal_rank_k']}`) — **{comp_red['maha_weeks']} Maha / {comp_red['yala_weeks']} Yala** ({comp_red['maha_share']*100:.2f}% / {comp_red['yala_share']*100:.2f}%)",
        f"- **Descriptive Difference Convention:** `delta = reduced ({red_b}w) - full ({full_b}w)`",
        "",
        "> **Methodological Caution:** `2019` test outcomes were previously inspected during diagnostic development (not an untouched out-of-sample holdout). Furthermore, the latest `26` weeks (`286..311`) contain a higher Maha share (`69.23%` vs `59.62%` across `260..311`), so observed shifts reflect both sample-size reduction and seasonal calibration composition. Statistical significance is **not claimed** without paired calendar-week block bootstrapping (`NOT DONE`).",
        "",
        "## Overall Test Performance Comparison (`26w - 52w`)",
        "",
        "| Model | N | Series | Cov (52w) | Cov (26w) | Delta Cov | Width (52w) | Width (26w) | Delta Width | IS (52w) | IS (26w) | Delta IS | Neg LB (52w -> 26w) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, r in overall_cmp.iterrows():
        lines.append(
            f"| `{r['model']}` | {int(r['num_forecasts'])} | {int(r['num_series'])} | "
            f"{r['empirical_coverage_full']:.6f} | {r['empirical_coverage_reduced']:.6f} | {r['delta_empirical_coverage']:+.6f} | "
            f"{r['mean_interval_width_full']:.4f} | {r['mean_interval_width_reduced']:.4f} | {r['delta_mean_interval_width']:+.4f} | "
            f"{r['mean_interval_score_full']:.4f} | {r['mean_interval_score_reduced']:.4f} | {r['delta_mean_interval_score']:+.4f} | "
            f"{int(r['negative_lower_bound_count_full'])} -> {int(r['negative_lower_bound_count_reduced'])} |"
        )

    prim_rg = regime_cmp.loc[
        (regime_cmp["model"] == primary_model)
        & (regime_cmp["regime_dimension"].isin(["overall", "seasonal", "volatility"]))
    ]
    lines.extend(
        [
            "",
            f"## Regime-Conditional Comparison (`{primary_model}`, Core Dimensions)",
            "",
            "| Dimension | Regime | N | Cov (52w) | Cov (26w) | Delta Cov | Width (52w) | Width (26w) | Delta Width | IS (52w) | IS (26w) | Delta IS |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for _, r in prim_rg.iterrows():
        lines.append(
            f"| `{r['regime_dimension']}` | `{r['regime_label']}` | {int(r['num_forecasts'])} | "
            f"{r['empirical_coverage_full']:.6f} | {r['empirical_coverage_reduced']:.6f} | {r['delta_empirical_coverage']:+.6f} | "
            f"{r['mean_interval_width_full']:.4f} | {r['mean_interval_width_reduced']:.4f} | {r['delta_mean_interval_width']:+.4f} | "
            f"{r['mean_interval_score_full']:.4f} | {r['mean_interval_score_reduced']:.4f} | {r['delta_mean_interval_score']:+.4f} |"
        )

    lines.extend(
        [
            "",
            "## Paired Quantile Threshold Shifts Across Series (`q_26w - q_52w`)",
            "",
            "| Model | Series | Widened | Narrowed | Unchanged | Median Delta `q` | Mean Delta `q` |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for model_name, grp in paired_q.groupby("model", sort=True):
        vc = grp["quantile_direction"].value_counts().to_dict()
        lines.append(
            f"| `{model_name}` | {len(grp)} | {int(vc.get('widened', 0))} | "
            f"{int(vc.get('narrowed', 0))} | {int(vc.get('unchanged', 0))} | "
            f"{grp['delta_quantile_q'].median():+.4f} | {grp['delta_quantile_q'].mean():+.4f} |"
        )

    return "\n".join(lines) + "\n"


def run_calibration_history_comparison(
    *,
    predictions_csv: Path | str,
    config_path: Path | str | None = None,
    config: dict[str, Any] | None = None,
    panel_csv: Path | str | None = None,
    source_metadata_json: Path | str | None = None,
    output_dir: Path | str | None = None,
    dpi: int = 300,
    allow_proposed_split: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Path]]:
    """Run controlled calibration-history comparison (full vs latest reduced calibration budget)."""
    t0 = time.perf_counter()
    cfg = dict(config) if config is not None else load_calibration_history_config(config_path)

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

    expected_preds_sha = (source_meta.get("output_files_sha256") or {}).get("forecast_predictions_csv")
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
        full_budget = parse_strict_positive_int(
            cfg.get("full_calibration_budget", 52), "full_calibration_budget"
        )
        red_budget = parse_strict_positive_int(
            cfg.get("reduced_calibration_budget", 26), "reduced_calibration_budget"
        )
        evaluate_all = parse_strict_bool(
            cfg.get("evaluate_all_models", True), "evaluate_all_models"
        )
    except ValueError as exc:
        raise UncertaintyError(str(exc)) from exc

    if red_budget >= full_budget:
        raise UncertaintyError(
            f"reduced_calibration_budget ({red_budget}) must be < full_calibration_budget ({full_budget})."
        )

    alpha = float(cfg.get("alpha", 0.10))
    if not np.isfinite(alpha) or alpha <= 0.0 or alpha >= 1.0:
        raise UncertaintyError(f"alpha must lie strictly in (0, 1), got {alpha!r}.")
    cal_mode = str(cfg.get("calibration_selection_mode", "latest_chronological"))
    neg_policy = str(cfg.get("negative_bound_policy", "preserve_and_count"))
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
        cal_rows = predictions_df.loc[predictions_df["evaluation_split"] == "calibration", "target_seq_idx"]
        if cal_rows.empty:
            raise UncertaintyError("Predictions CSV contains no calibration observations.")
        avail_cal_range = (int(cal_rows.min()), int(cal_rows.max()))

    try:
        manifest_full = resolve_calibration_window(
            avail_cal_range, calibration_budget=full_budget, selection_mode=cal_mode
        )
        manifest_red = resolve_calibration_window(
            avail_cal_range, calibration_budget=red_budget, selection_mode=cal_mode
        )
    except ValueError as exc:
        raise UncertaintyError(str(exc)) from exc

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"ch_{stamp}_{uuid.uuid4().hex[:6]}"
    out_dir = Path(output_dir) if output_dir is not None else DEFAULT_OUTPUT_ROOT / "runs" / run_id
    if (out_dir / "run_metadata.json").exists():
        raise UncertaintyError(
            f"Overwrite protection: existing run_metadata.json found in {out_dir}."
        )
    out_dir.mkdir(parents=True, exist_ok=True)

    # Calibrate Condition A (full) & Condition B (reduced latest) from same saved predictions
    _, q_full_df, int_full_df, excl_full = calibrate_static_conformal(
        predictions_df,
        models=requested_models,
        alpha=alpha,
        expected_calibration_samples=full_budget,
        available_calibration_range=avail_cal_range,
        expected_test_range=test_range,
        calibration_selection_mode=cal_mode,
        negative_bound_policy=neg_policy,
    )
    _, q_red_df, int_red_df, excl_red = calibrate_static_conformal(
        predictions_df,
        models=requested_models,
        alpha=alpha,
        expected_calibration_samples=red_budget,
        available_calibration_range=avail_cal_range,
        expected_test_range=test_range,
        calibration_selection_mode=cal_mode,
        negative_bound_policy=neg_policy,
    )

    # Classify seasonal and past-only volatility regimes ONCE from unmodified cleaned panel CSV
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

    if int(int_full_df["target_seq_idx"].min()) <= train_end:
        raise UncertaintyError(
            f"Evaluation targets (min={int(int_full_df['target_seq_idx'].min())}) overlap training cutoff {train_end}."
        )

    from agriprice_uq.regimes.evaluation import join_intervals_with_regimes
    from agriprice_uq.regimes.seasonal import RegimeError, classify_seasonal_regimes
    from agriprice_uq.regimes.volatility import compute_series_volatility_regimes

    seasonal_df, seasonal_info = classify_seasonal_regimes(panel_df)
    vol_df, thresholds_df, vol_excl = compute_series_volatility_regimes(
        panel_df,
        target_column=str(reg_cfg.get("target_column", "retail_price")),
        window_returns=win_ret,
        train_start_seq_idx=train_start,
        train_end_seq_idx=train_end,
        ddof=ddof,
    )

    joined_full, join_excl_full = join_intervals_with_regimes(int_full_df, seasonal_df, vol_df)
    joined_red, join_excl_red = join_intervals_with_regimes(int_red_df, seasonal_df, vol_df)

    matched_full, matched_red, unmatched_records = _verify_and_align_common_set(
        joined_full, joined_red
    )

    overall_cmp, regime_cmp, paired_series, paired_q = _build_comparative_metric_tables(
        matched_full,
        matched_red,
        q_full_df,
        q_red_df,
        alpha=alpha,
        full_budget=full_budget,
        red_budget=red_budget,
        include_exploratory_intersections=include_expl,
    )

    comp_full = _compute_window_seasonal_composition(
        seasonal_df, manifest_full["selected_calibration_range"]
    )
    comp_red = _compute_window_seasonal_composition(
        seasonal_df, manifest_red["selected_calibration_range"]
    )

    # Confirm zero source/prediction modification
    dataset_sha_after = compute_file_sha256(dataset_path)
    preds_sha_after = compute_file_sha256(pred_path)
    if dataset_sha_before != dataset_sha_after or preds_sha != preds_sha_after:
        raise RegimeError("Input file checksums changed unexpectedly during comparison.")

    meta_sha = compute_file_sha256(meta_path) if meta_path is not None and meta_path.is_file() else None
    env_info = _collect_git_and_packages()
    runtime_sec = time.perf_counter() - t0
    rank_full = int(q_full_df["conformal_rank_k"].iloc[0])
    rank_red = int(q_red_df["conformal_rank_k"].iloc[0])

    exclusions_payload = _to_json_safe(
        {
            "full_calibration_exclusions": excl_full,
            "reduced_calibration_exclusions": excl_red,
            "volatility_threshold_exclusions": vol_excl,
            "join_exclusions_full": join_excl_full,
            "join_exclusions_reduced": join_excl_red,
            "unmatched_between_conditions": unmatched_records,
        }
    )

    run_meta = _to_json_safe(
        {
            "run_id": run_id,
            "pipeline_version": HISTORY_COMPARISON_VERSION,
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
            "dataset_csv": str(dataset_path),
            "dataset_sha256": dataset_sha_before,
            "dataset_unmodified": True,
            "alpha": alpha,
            "nominal_coverage": 1.0 - alpha,
            "primary_base_model": primary_model,
            "base_model_decision_status": "OPEN",
            "negative_bound_policy": neg_policy,
            "full_calibration_budget": full_budget,
            "reduced_calibration_budget": red_budget,
            "full_conformal_rank_k": rank_full,
            "reduced_conformal_rank_k": rank_red,
            "full_calibration_manifest": manifest_full,
            "reduced_calibration_manifest": manifest_red,
            "calibration_window_composition": {
                "full": comp_full,
                "reduced": comp_red,
            },
            "matched_controls_verified": {
                "common_forecast_rows_per_condition": int(len(matched_full)),
                "unmatched_keys_count": len(unmatched_records),
                "identical_point_predictions": True,
                "identical_actual_observations": True,
                "identical_regime_labels": True,
                "identical_frozen_volatility_thresholds": True,
                "identical_negative_bound_policy": True,
            },
            "test_window_note": (
                "2019 test outcomes were examined during prior diagnostic runs; "
                "statistical significance is NOT claimed (block bootstrap NOT DONE)."
            ),
            "seasonal_validation": seasonal_info,
            "provenance_warnings": gate_warnings,
            "runtime_seconds": round(float(runtime_sec), 4),
            **env_info,
        }
    )

    cfg_out = out_dir / "config_snapshot.yaml"
    meta_out = out_dir / "run_metadata.json"
    excl_out = out_dir / "exclusions.json"
    q_full_out = out_dir / f"calibration_quantiles_{full_budget}w.csv"
    q_red_out = out_dir / f"calibration_quantiles_{red_budget}w.csv"
    int_full_out = out_dir / f"prediction_intervals_{full_budget}w.csv"
    int_red_out = out_dir / f"prediction_intervals_{red_budget}w.csv"
    ov_out = out_dir / "comparative_overall_metrics.csv"
    rg_out = out_dir / "comparative_regime_metrics.csv"
    ser_out = out_dir / "paired_series_comparison.csv"
    pq_out = out_dir / "paired_quantile_differences.csv"
    thresh_out = out_dir / "regime_thresholds.csv"
    md_out = out_dir / "calibration_history_summary.md"
    cov_fig = out_dir / f"coverage_comparison_{full_budget}w_vs_{red_budget}w.png"
    ws_fig = out_dir / f"width_and_interval_score_{full_budget}w_vs_{red_budget}w.png"
    pq_fig = out_dir / f"paired_quantile_differences_{full_budget}w_vs_{red_budget}w.png"

    cfg_out.write_text(yaml.safe_dump(_to_json_safe(cfg), sort_keys=False), encoding="utf-8")
    excl_out.write_text(
        json.dumps(exclusions_payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    q_full_df.to_csv(q_full_out, index=False)
    q_red_df.to_csv(q_red_out, index=False)
    matched_full.to_csv(int_full_out, index=False)
    matched_red.to_csv(int_red_out, index=False)
    overall_cmp.to_csv(ov_out, index=False)
    regime_cmp.to_csv(rg_out, index=False)
    paired_series.to_csv(ser_out, index=False)
    paired_q.to_csv(pq_out, index=False)
    thresholds_df.to_csv(thresh_out, index=False)

    run_meta["output_files_sha256"] = {
        "calibration_quantiles_full_csv": compute_file_sha256(q_full_out),
        "calibration_quantiles_reduced_csv": compute_file_sha256(q_red_out),
        "prediction_intervals_full_csv": compute_file_sha256(int_full_out),
        "prediction_intervals_reduced_csv": compute_file_sha256(int_red_out),
        "comparative_overall_metrics_csv": compute_file_sha256(ov_out),
        "comparative_regime_metrics_csv": compute_file_sha256(rg_out),
        "paired_series_comparison_csv": compute_file_sha256(ser_out),
        "paired_quantile_differences_csv": compute_file_sha256(pq_out),
    }
    meta_out.write_text(json.dumps(run_meta, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    md_out.write_text(
        _render_summary_md(
            run_meta=run_meta,
            overall_cmp=overall_cmp,
            regime_cmp=regime_cmp,
            paired_q=paired_q,
            comp_full=comp_full,
            comp_red=comp_red,
            primary_model=primary_model,
        ),
        encoding="utf-8",
    )
    _save_coverage_comparison_figure(
        overall_cmp,
        regime_cmp,
        primary_model=primary_model,
        full_budget=full_budget,
        red_budget=red_budget,
        output_path=cov_fig,
        dpi=dpi,
        protocol_label=protocol_label,
    )
    _save_width_and_score_comparison_figure(
        regime_cmp,
        primary_model=primary_model,
        full_budget=full_budget,
        red_budget=red_budget,
        output_path=ws_fig,
        dpi=dpi,
        protocol_label=protocol_label,
    )
    _save_paired_quantile_diff_figure(
        paired_q,
        primary_model=primary_model,
        full_budget=full_budget,
        red_budget=red_budget,
        output_path=pq_fig,
        dpi=dpi,
        protocol_label=protocol_label,
    )

    return overall_cmp, regime_cmp, {
        "config_snapshot_yaml": cfg_out,
        "run_metadata_json": meta_out,
        "exclusions_json": excl_out,
        "calibration_quantiles_full_csv": q_full_out,
        "calibration_quantiles_reduced_csv": q_red_out,
        "prediction_intervals_full_csv": int_full_out,
        "prediction_intervals_reduced_csv": int_red_out,
        "comparative_overall_metrics_csv": ov_out,
        "comparative_regime_metrics_csv": rg_out,
        "paired_series_comparison_csv": ser_out,
        "paired_quantile_differences_csv": pq_out,
        "regime_thresholds_csv": thresh_out,
        "calibration_history_summary_md": md_out,
        "coverage_comparison_png": cov_fig,
        "width_and_interval_score_png": ws_fig,
        "paired_quantile_differences_png": pq_fig,
    }
