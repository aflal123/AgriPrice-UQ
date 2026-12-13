"""Regime-conditional uncertainty evaluation joining static conformal intervals and market regimes."""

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
from agriprice_uq.regimes.seasonal import RegimeError, classify_seasonal_regimes
from agriprice_uq.regimes.volatility import compute_series_volatility_regimes
from agriprice_uq.uncertainty.metrics import summarize_interval_slice
from agriprice_uq.experiment_protocol_validation import (
    parse_strict_bool,
    resolve_protocol_gate,
    verify_file_provenance_sha256,
)


REGIME_EVAL_VERSION = "1.0.0-regime-eval"
DEFAULT_CONFIG_PATH = Path("configs") / "e3_regime_evaluation.yaml"
DEFAULT_CLEANED_CSV = Path("data") / "processed" / "agricultural_prices_cleaned.csv"
DEFAULT_OUTPUT_ROOT = Path("results") / "regimes" / "regime_evaluation"


def load_regime_eval_config(config_path: Path | str | None = None) -> dict[str, Any]:
    """Load and validate regime-conditional uncertainty evaluation config."""
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    if not path.is_file():
        raise RegimeError(f"Regime evaluation config not found: {path}")
    raw = path.read_text(encoding="utf-8")
    cfg = yaml.safe_load(raw) if path.suffix.lower() in (".yaml", ".yml") else json.loads(raw)
    if not isinstance(cfg, dict):
        raise RegimeError(f"Config at {path} must deserialize to a mapping.")
    cfg["window_returns"] = int(cfg.get("window_returns", 13))
    cfg["ddof"] = int(cfg.get("ddof", 1))
    cfg["train_start_seq_idx"] = int(cfg.get("train_start_seq_idx", 0))
    cfg["train_end_seq_idx"] = int(cfg.get("train_end_seq_idx", 259))
    cfg["weeks_per_year"] = int(cfg.get("weeks_per_year", 52))
    cfg["alpha"] = float(cfg.get("alpha", 0.10))
    cfg["primary_base_model"] = str(cfg.get("primary_base_model", "pooled_lgbm"))
    try:
        if "include_exploratory_intersections" in cfg:
            cfg["include_exploratory_intersections"] = parse_strict_bool(
                cfg["include_exploratory_intersections"], "include_exploratory_intersections"
            )
        if "split_approved" in cfg:
            cfg["split_approved"] = parse_strict_bool(
                cfg["split_approved"], "split_approved"
            )
    except ValueError as exc:
        raise RegimeError(str(exc)) from exc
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
    for pkg in ("pandas", "numpy", "pyyaml", "matplotlib"):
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


def join_intervals_with_regimes(
    intervals_df: pd.DataFrame,
    seasonal_df: pd.DataFrame,
    volatility_df: pd.DataFrame,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Strictly join interval predictions with seasonal and past-only volatility labels.

    Joins on ``['vegetable_type', 'retail_market', 'target_seq_idx']``, rejects duplicate keys
    and unexpected unmatched records, and verifies ``target_year_week`` consistency.
    """
    req_int = {"model", "vegetable_type", "retail_market", "target_seq_idx", "actual", "lower", "upper"}
    miss_int = sorted(req_int - set(intervals_df.columns))
    if miss_int:
        raise RegimeError(f"intervals_df missing required columns: {miss_int}")
    if intervals_df.empty:
        raise RegimeError("intervals_df must not be empty.")

    int_key = ["model", "vegetable_type", "retail_market", "target_seq_idx"]
    if intervals_df.duplicated(subset=int_key).any():
        dup = int(intervals_df.duplicated(subset=int_key).sum())
        raise RegimeError(f"Duplicate interval keys detected ({dup}).")

    reg_key = ["vegetable_type", "retail_market", "target_seq_idx"]
    if seasonal_df.duplicated(subset=reg_key).any():
        raise RegimeError("Duplicate series-week keys detected in seasonal_df.")
    if volatility_df.duplicated(subset=reg_key).any():
        raise RegimeError("Duplicate series-week keys detected in volatility_df.")

    seas_cols = ["vegetable_type", "retail_market", "target_seq_idx", "seasonal_regime", "source_seasonality"]
    if "target_year_week" in seasonal_df.columns:
        seas_cols.append("target_year_week")
    seas_sub = seasonal_df[seas_cols].rename(
        columns={"target_year_week": "_seas_year_week"}
    )

    vol_cols = [
        "vegetable_type",
        "retail_market",
        "target_seq_idx",
        "rolling_volatility",
        "volatility_threshold",
        "volatility_regime",
        "volatility_status",
    ]
    if "target_year_week" in volatility_df.columns:
        vol_cols.append("target_year_week")
    vol_sub = volatility_df[vol_cols].rename(
        columns={"target_year_week": "_vol_year_week"}
    )

    joined = intervals_df.merge(seas_sub, on=reg_key, how="left", validate="many_to_one")
    joined = joined.merge(vol_sub, on=reg_key, how="left", validate="many_to_one")

    if joined["seasonal_regime"].isna().any():
        n_miss = int(joined["seasonal_regime"].isna().sum())
        raise RegimeError(
            f"Unmatched records without seasonal_regime after join ({n_miss} rows)."
        )
    if joined["volatility_status"].isna().any():
        n_miss = int(joined["volatility_status"].isna().sum())
        raise RegimeError(
            f"Unmatched records without volatility classification after join ({n_miss} rows)."
        )

    if "target_year_week" in joined.columns:
        if "_seas_year_week" in joined.columns:
            mismatch_s = joined["target_year_week"].astype(str) != joined["_seas_year_week"].astype(str)
            if mismatch_s.any():
                raise RegimeError(
                    f"target_year_week mismatch against seasonal_df ({int(mismatch_s.sum())} rows)."
                )
        if "_vol_year_week" in joined.columns:
            mismatch_v = joined["target_year_week"].astype(str) != joined["_vol_year_week"].astype(str)
            if mismatch_v.any():
                raise RegimeError(
                    f"target_year_week mismatch against volatility_df ({int(mismatch_v.sum())} rows)."
                )

    drop_tmp = [c for c in ("_seas_year_week", "_vol_year_week") if c in joined.columns]
    if drop_tmp:
        joined = joined.drop(columns=drop_tmp)

    excluded_mask = joined["volatility_status"] != "valid"
    join_exclusions: list[dict[str, Any]] = []
    if excluded_mask.any():
        for rec in joined.loc[
            excluded_mask,
            ["model", "vegetable_type", "retail_market", "target_seq_idx", "volatility_status"],
        ].to_dict(orient="records"):
            join_exclusions.append({**rec, "reason": f"volatility:{rec['volatility_status']}"})
        joined = joined.loc[~excluded_mask].copy()

    if joined.empty:
        raise RegimeError("No valid rows remained after excluding invalid volatility history.")
    return joined.reset_index(drop=True), join_exclusions


def evaluate_regime_conditional_uncertainty(
    joined_df: pd.DataFrame,
    *,
    alpha: float = 0.10,
    num_exclusions_by_model: dict[str, int] | None = None,
    include_exploratory_intersections: bool = True,
) -> pd.DataFrame:
    """Evaluate empirical coverage, width, and interval score across market regimes."""
    req = {
        "model",
        "vegetable_type",
        "retail_market",
        "actual",
        "lower",
        "upper",
        "seasonal_regime",
        "volatility_regime",
    }
    missing = sorted(req - set(joined_df.columns))
    if missing:
        raise RegimeError(f"joined_df missing required columns: {missing}")

    rows: list[dict[str, Any]] = []
    excl_map = num_exclusions_by_model or {}

    for model_name, m_grp in joined_df.groupby("model", sort=True):
        m_str = str(model_name)
        m_excl = int(excl_map.get(m_str, 0))

        slices: list[tuple[str, str, pd.DataFrame]] = [("overall", "All", m_grp)]
        for s_lbl in ("Maha", "Yala"):
            s_grp = m_grp.loc[m_grp["seasonal_regime"] == s_lbl]
            if not s_grp.empty:
                slices.append(("seasonal", s_lbl, s_grp))
        for v_lbl in ("Low Volatility", "High Volatility"):
            v_grp = m_grp.loc[m_grp["volatility_regime"] == v_lbl]
            if not v_grp.empty:
                slices.append(("volatility", v_lbl, v_grp))
        if include_exploratory_intersections:
            for s_lbl in ("Maha", "Yala"):
                for v_lbl in ("Low Volatility", "High Volatility"):
                    sv_grp = m_grp.loc[
                        (m_grp["seasonal_regime"] == s_lbl)
                        & (m_grp["volatility_regime"] == v_lbl)
                    ]
                    if not sv_grp.empty:
                        slices.append(("exploratory_intersection", f"{s_lbl} | {v_lbl}", sv_grp))

        for dim, lbl, sub in slices:
            stats = summarize_interval_slice(sub, alpha=alpha)
            rows.append(
                {
                    "model": m_str,
                    "regime_dimension": dim,
                    "regime_label": lbl,
                    **stats,
                    "num_exclusions": m_excl,
                    "statistical_significance_status": "DESCRIPTIVE_ONLY_NO_BLOCK_BOOTSTRAP",
                }
            )

    return pd.DataFrame(rows)


def _save_regime_coverage_figure(
    eval_df: pd.DataFrame,
    *,
    output_path: Path,
    dpi: int = 300,
    protocol_label: str = "PROPOSED PROTOCOL — DIAGNOSTIC RESEARCH RESULTS",
) -> None:
    core = eval_df.loc[
        eval_df["regime_dimension"].isin(["overall", "seasonal", "volatility"])
    ].copy()
    if core.empty:
        return

    regime_order = ["All", "Maha", "Yala", "Low Volatility", "High Volatility"]
    models = sorted(core["model"].unique().tolist())
    x = np.arange(len(regime_order), dtype=np.float64)
    width = 0.8 / max(1, len(models))

    fig, ax = plt.subplots(figsize=(12.0, 5.2), constrained_layout=True)
    palette = ["#1f77b4", "#2ca02c", "#9467bd", "#ff7f0e"]

    for idx, model_name in enumerate(models):
        m_sub = core.loc[core["model"] == model_name].set_index("regime_label")
        vals = [
            float(m_sub.loc[r, "empirical_coverage"]) * 100.0 if r in m_sub.index else np.nan
            for r in regime_order
        ]
        offset = (idx - (len(models) - 1) / 2.0) * width
        bars = ax.bar(
            x + offset,
            vals,
            width=width * 0.92,
            color=palette[idx % len(palette)],
            alpha=0.9,
            label=model_name,
        )
        for bar, val in zip(bars, vals):
            if np.isfinite(val):
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    val + 0.8,
                    f"{val:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=7.2,
                    rotation=90 if len(models) >= 3 else 0,
                )

    ax.axhline(90.0, color="#c84b31", linestyle="--", linewidth=1.4, label="90.0% Nominal Target")
    ax.set_xticks(x)
    ax.set_xticklabels(regime_order)
    ax.set_ylim(0.0, 108.0)
    ax.set_ylabel("Empirical Coverage (%)")
    ax.set_title(f"Empirical 90% Static Conformal Coverage by Market Regime\n{protocol_label}")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", ncol=3, fontsize=8.5)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _save_regime_width_and_score_figure(
    eval_df: pd.DataFrame,
    *,
    output_path: Path,
    dpi: int = 300,
    protocol_label: str = "PROPOSED PROTOCOL — DIAGNOSTIC RESEARCH RESULTS",
) -> None:
    core = eval_df.loc[
        eval_df["regime_dimension"].isin(["seasonal", "volatility"])
    ].copy()
    if core.empty:
        return

    regime_order = ["Maha", "Yala", "Low Volatility", "High Volatility"]
    models = sorted(core["model"].unique().tolist())
    x = np.arange(len(regime_order), dtype=np.float64)
    width = 0.8 / max(1, len(models))
    palette = ["#1f77b4", "#2ca02c", "#9467bd", "#ff7f0e"]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0), constrained_layout=True)
    for col_idx, (metric, ylabel, title) in enumerate(
        (
            ("mean_interval_width", "Mean Interval Width (LKR/kg)", "Mean Interval Width by Regime"),
            ("mean_interval_score", "Mean Interval Score (Winkler, alpha=0.10)", "Mean Interval Score by Regime"),
        )
    ):
        ax = axes[col_idx]
        for idx, model_name in enumerate(models):
            m_sub = core.loc[core["model"] == model_name].set_index("regime_label")
            vals = [
                float(m_sub.loc[r, metric]) if r in m_sub.index else np.nan
                for r in regime_order
            ]
            offset = (idx - (len(models) - 1) / 2.0) * width
            ax.bar(
                x + offset,
                vals,
                width=width * 0.92,
                color=palette[idx % len(palette)],
                alpha=0.9,
                label=model_name,
            )
        ax.set_xticks(x)
        ax.set_xticklabels(regime_order, rotation=12)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(loc="best", fontsize=8.0)

    fig.suptitle(
        f"Static Conformal Interval Width & Interval Score Across Market Regimes\n{protocol_label}",
        fontsize=11.5,
        fontweight="bold",
    )
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _render_summary_md(
    *,
    run_meta: dict[str, Any],
    eval_df: pd.DataFrame,
    primary_model: str,
    seasonal_info: dict[str, Any],
) -> str:
    core = eval_df.loc[
        eval_df["regime_dimension"].isin(["overall", "seasonal", "volatility"])
    ].copy()
    prim = core.loc[core["model"] == primary_model] if primary_model in core["model"].values else core

    lines = [
        f"# AgriPrice-UQ — Regime-Conditional Uncertainty Evaluation ({run_meta['protocol_label']})",
        "",
        f"- **Run ID:** `{run_meta['run_id']}`",
        f"- **Source Conformal Run ID:** `{run_meta['source_conformal_run_id']}`",
        f"- **Source Forecast Run ID:** `{run_meta['source_forecast_run_id']}`",
        f"- **Primary Base Model (OPEN):** `{primary_model}` (same static quantile per series preserved across all regimes)",
        f"- **Seasonal Mapping Note:** `{seasonal_info['documentation_discrepancy_note']}`",
        "",
        f"## Regime-Conditional Results (`{primary_model}`)",
        "",
        "| Dimension | Regime | Forecasts | Series | Coverage | Signed Err | Abs Err | Mean Width | Mean Interval Score |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, r in prim.iterrows():
        lines.append(
            f"| `{r['regime_dimension']}` | `{r['regime_label']}` | {int(r['num_forecasts'])} | "
            f"{int(r['num_series'])} | {r['empirical_coverage']:.4f} | {r['signed_coverage_error']:+.4f} | "
            f"{r['absolute_coverage_error']:.4f} | {r['mean_interval_width']:.2f} | {r['mean_interval_score']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## All Models Across Core Regimes",
            "",
            "| Model | Regime | Forecasts | Coverage | Signed Err | Mean Width | Mean Interval Score |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for _, r in core.iterrows():
        lines.append(
            f"| `{r['model']}` | `{r['regime_label']}` | {int(r['num_forecasts'])} | "
            f"{r['empirical_coverage']:.4f} | {r['signed_coverage_error']:+.4f} | "
            f"{r['mean_interval_width']:.2f} | {r['mean_interval_score']:.2f} |"
        )

    lines.extend(
        [
            "",
            "> **Note on Statistical Uncertainty:** Differences between regimes are reported descriptively; "
            "statistical significance across contemporaneous dependent series is not claimed without block resampling (`OUTSTANDING`).",
        ]
    )
    return "\n".join(lines) + "\n"


def run_regime_evaluation_pipeline(
    *,
    intervals_csv: Path | str,
    config_path: Path | str | None = None,
    config: dict[str, Any] | None = None,
    panel_csv: Path | str | None = None,
    source_metadata_json: Path | str | None = None,
    output_dir: Path | str | None = None,
    dpi: int = 300,
    allow_proposed_split: bool = False,
) -> tuple[pd.DataFrame, dict[str, Path]]:
    """Run market-regime classification and regime-conditional uncertainty evaluation."""
    t0 = time.perf_counter()
    cfg = dict(config) if config is not None else load_regime_eval_config(config_path)

    int_path = Path(intervals_csv)
    if not int_path.is_file():
        raise RegimeError(f"prediction_intervals.csv not found: {int_path}")

    dataset_path = Path(panel_csv) if panel_csv is not None else DEFAULT_CLEANED_CSV
    if not dataset_path.is_file():
        raise RegimeError(f"Cleaned panel dataset CSV not found: {dataset_path}")

    if source_metadata_json is not None:
        meta_path = Path(source_metadata_json)
    else:
        cand = int_path.parent / "run_metadata.json"
        meta_path = cand if cand.is_file() else None

    source_meta: dict[str, Any] = {}
    meta_present = bool(meta_path is not None and meta_path.is_file())
    if meta_present and meta_path is not None:
        source_meta = json.loads(meta_path.read_text(encoding="utf-8"))

    expected_int_sha = (source_meta.get("output_files_sha256") or {}).get("prediction_intervals_csv")
    try:
        int_sha, sha_warnings = verify_file_provenance_sha256(
            int_path, expected_int_sha, label="prediction_intervals_csv"
        )
    except ValueError as exc:
        raise RegimeError(str(exc)) from exc

    incomplete_reasons: list[str] = list(sha_warnings)
    if meta_present and not source_meta.get("source_dataset_sha256"):
        incomplete_reasons.append("Source conformal metadata missing source_dataset_sha256 checksum.")

    try:
        split_approved, protocol_label, gate_warnings = resolve_protocol_gate(
            source_meta,
            cfg_split_approved=cfg.get("split_approved") if "split_approved" in cfg else None,
            allow_proposed_split=allow_proposed_split,
            source_metadata_present=meta_present,
            incomplete_provenance_reasons=incomplete_reasons,
        )
        include_exploratory = parse_strict_bool(
            cfg.get("include_exploratory_intersections", True),
            "include_exploratory_intersections",
        )
    except ValueError as exc:
        raise RegimeError(str(exc)) from exc

    cfg_alpha = float(cfg.get("alpha", 0.10))
    src_alpha = source_meta.get("alpha")
    if src_alpha is not None and abs(float(src_alpha) - cfg_alpha) > 1e-12:
        raise RegimeError(
            f"Provenance mismatch: regime config alpha={cfg_alpha} disagrees with conformal source alpha={src_alpha}."
        )
    alpha = float(src_alpha) if src_alpha is not None else cfg_alpha
    primary_model = str(cfg.get("primary_base_model", "pooled_lgbm"))
    provenance_warnings = gate_warnings

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"rg_{stamp}_{uuid.uuid4().hex[:6]}"
    out_dir = Path(output_dir) if output_dir is not None else DEFAULT_OUTPUT_ROOT / "runs" / run_id
    if (out_dir / "run_metadata.json").exists():
        raise RegimeError(
            f"Overwrite protection: existing run_metadata.json found in {out_dir}."
        )
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset_sha_before = compute_file_sha256(dataset_path)
    src_ds_sha = source_meta.get("source_dataset_sha256")
    if src_ds_sha is not None and str(src_ds_sha) != str(dataset_sha_before):
        raise RegimeError(
            f"Provenance mismatch: source conformal run used dataset sha256={src_ds_sha}, "
            f"but current panel CSV has sha256={dataset_sha_before}."
        )
    meta_sha = compute_file_sha256(meta_path) if meta_path is not None and meta_path.is_file() else None

    intervals_df = pd.read_csv(int_path, float_precision="round_trip")
    if "target" in intervals_df.columns:
        targets_present = sorted(set(intervals_df["target"].astype(str)))
        if targets_present != ["retail_price"]:
            raise RegimeError(
                f"Expected primary target ['retail_price'] in intervals, got {targets_present}."
            )
    if "alpha" in intervals_df.columns:
        alpha_vals = pd.to_numeric(intervals_df["alpha"], errors="coerce")
        if alpha_vals.isna().any() or not np.allclose(alpha_vals.to_numpy(dtype=np.float64), alpha, atol=1e-12, rtol=0.0):
            raise RegimeError(
                f"Intervals CSV contains alpha values inconsistent with configured alpha={alpha}."
            )
    if "conformal_quantile" in intervals_df.columns:
        q_nunique = intervals_df.groupby(["model", "vegetable_type", "retail_market"])["conformal_quantile"].nunique()
        if int(q_nunique.max()) > 1:
            raise RegimeError(
                "Intervals CSV has multiple conformal_quantile values within a single model-series group (violates static single-quantile invariant)."
            )
    train_end = int(cfg.get("train_end_seq_idx", 259))
    if int(intervals_df["target_seq_idx"].min()) <= train_end:
        raise RegimeError(
            f"Intervals target_seq_idx min={int(intervals_df['target_seq_idx'].min())} overlaps training cutoff {train_end}."
        )
    panel_df = pd.read_csv(dataset_path, float_precision="round_trip")
    if "sequential_index" not in panel_df.columns:
        base_year = int(panel_df["year"].min())
        panel_df["sequential_index"] = (
            (panel_df["year"].astype(int) - base_year) * int(cfg.get("weeks_per_year", 52))
            + (panel_df["week_number"].astype(int) - 1)
        ).astype("int64")

    seasonal_df, seasonal_info = classify_seasonal_regimes(panel_df)
    vol_df, thresholds_df, vol_exclusions = compute_series_volatility_regimes(
        panel_df,
        target_column=str(cfg.get("target_column", "retail_price")),
        window_returns=int(cfg.get("window_returns", 13)),
        train_start_seq_idx=int(cfg.get("train_start_seq_idx", 0)),
        train_end_seq_idx=int(cfg.get("train_end_seq_idx", 259)),
        ddof=int(cfg.get("ddof", 1)),
    )

    joined_df, join_exclusions = join_intervals_with_regimes(
        intervals_df, seasonal_df, vol_df
    )
    excl_by_model: dict[str, int] = {}
    for rec in join_exclusions:
        m = str(rec.get("model", "unknown"))
        excl_by_model[m] = excl_by_model.get(m, 0) + 1

    eval_df = evaluate_regime_conditional_uncertainty(
        joined_df,
        alpha=alpha,
        num_exclusions_by_model=excl_by_model,
        include_exploratory_intersections=include_exploratory,
    )

    # Export test-period/joined series-week regime labels cleanly (deduplicated across models)
    regime_labels_df = (
        seasonal_df.merge(
            vol_df,
            on=["vegetable_type", "retail_market", "target_seq_idx", "target_year_week"],
            how="inner",
            validate="one_to_one",
        )
        .sort_values(["vegetable_type", "retail_market", "target_seq_idx"], kind="mergesort")
        .reset_index(drop=True)
    )

    dataset_sha_after = compute_file_sha256(dataset_path)
    if dataset_sha_before != dataset_sha_after:
        raise RegimeError("Cleaned dataset checksum changed unexpectedly during regime evaluation.")

    env_info = _collect_git_and_packages()
    runtime_sec = time.perf_counter() - t0
    all_exclusions = {
        "volatility_threshold_exclusions": vol_exclusions,
        "join_exclusions": join_exclusions,
    }
    run_meta = _to_json_safe(
        {
            "run_id": run_id,
            "pipeline_version": REGIME_EVAL_VERSION,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "protocol_label": protocol_label,
            "split_approved": split_approved,
            "allow_proposed_split_override": bool(allow_proposed_split),
            "source_conformal_run_id": source_meta.get("run_id"),
            "source_forecast_run_id": source_meta.get("source_forecast_run_id"),
            "source_git_commit": source_meta.get("git_commit"),
            "calibration_history_manifest": source_meta.get("calibration_history_manifest"),
            "provenance_warnings": provenance_warnings,
            "source_intervals_csv": str(int_path),
            "source_intervals_sha256": int_sha,
            "source_metadata_json": str(meta_path) if meta_path is not None else None,
            "source_metadata_sha256": meta_sha,
            "dataset_csv": str(dataset_path),
            "dataset_sha256": dataset_sha_before,
            "dataset_unmodified": True,
            "alpha": alpha,
            "primary_base_model": primary_model,
            "seasonal_validation": seasonal_info,
            "volatility_methodology": {
                "formula": "r_t = log(P_t) - log(P_{t-1}); std(r_{t-13..t-1}, ddof=1)",
                "window_returns": int(cfg.get("window_returns", 13)),
                "required_historical_prices": int(cfg.get("window_returns", 13)) + 1,
                "ddof": int(cfg.get("ddof", 1)),
                "threshold_window": [
                    int(cfg.get("train_start_seq_idx", 0)),
                    int(cfg.get("train_end_seq_idx", 259)),
                ],
                "boundary_rule": "High Volatility (> median); Low Volatility (<= median)",
            },
            "runtime_seconds": round(float(runtime_sec), 4),
            **env_info,
        }
    )

    cfg_out = out_dir / "config_snapshot.yaml"
    meta_out = out_dir / "run_metadata.json"
    labels_out = out_dir / "regime_labels.csv"
    thresh_out = out_dir / "regime_thresholds.csv"
    eval_out = out_dir / "regime_evaluation.csv"
    excl_out = out_dir / "exclusions.json"
    md_out = out_dir / "regime_evaluation_summary.md"
    cov_fig_out = out_dir / "regime_coverage_comparison.png"
    ws_fig_out = out_dir / "regime_width_and_interval_score.png"

    cfg_out.write_text(yaml.safe_dump(_to_json_safe(cfg), sort_keys=False), encoding="utf-8")
    meta_out.write_text(json.dumps(run_meta, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    excl_out.write_text(
        json.dumps(_to_json_safe(all_exclusions), indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    regime_labels_df.to_csv(labels_out, index=False)
    thresholds_df.to_csv(thresh_out, index=False)
    eval_df.to_csv(eval_out, index=False)
    run_meta["output_files_sha256"] = {
        "regime_labels_csv": compute_file_sha256(labels_out),
        "regime_thresholds_csv": compute_file_sha256(thresh_out),
        "regime_evaluation_csv": compute_file_sha256(eval_out),
    }
    meta_out.write_text(json.dumps(run_meta, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    md_out.write_text(
        _render_summary_md(
            run_meta=run_meta,
            eval_df=eval_df,
            primary_model=primary_model,
            seasonal_info=seasonal_info,
        ),
        encoding="utf-8",
    )
    _save_regime_coverage_figure(
        eval_df, output_path=cov_fig_out, dpi=dpi, protocol_label=protocol_label
    )
    _save_regime_width_and_score_figure(
        eval_df, output_path=ws_fig_out, dpi=dpi, protocol_label=protocol_label
    )

    return eval_df, {
        "config_snapshot_yaml": cfg_out,
        "run_metadata_json": meta_out,
        "regime_labels_csv": labels_out,
        "regime_thresholds_csv": thresh_out,
        "regime_evaluation_csv": eval_out,
        "exclusions_json": excl_out,
        "regime_evaluation_summary_md": md_out,
        "regime_coverage_comparison_png": cov_fig_out,
        "regime_width_and_interval_score_png": ws_fig_out,
    }
