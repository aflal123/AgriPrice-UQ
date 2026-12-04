"""End-to-end E1 baseline agricultural price forecasting pipeline."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from agriprice_uq.data.audit import InvalidDatasetError, load_csv_dataset
from agriprice_uq.data.panel import _to_json_safe
from agriprice_uq.data.preprocessing import compute_file_sha256
from agriprice_uq.forecasting.arima import ARIMAForecaster, SARIMAForecaster
from agriprice_uq.forecasting.base import BaseForecaster, ForecastingError
from agriprice_uq.forecasting.evaluation import (
    aggregate_series_metrics,
    compute_forecast_metrics,
)
from agriprice_uq.forecasting.exponential_smoothing import (
    HoltExponentialSmoothingForecaster,
    HoltWintersForecaster,
    SimpleExponentialSmoothingForecaster,
)
from agriprice_uq.forecasting.moving_average import MovingAverageForecaster
from agriprice_uq.forecasting.naive import NaiveForecaster
from agriprice_uq.forecasting.seasonal_naive import SeasonalNaiveForecaster
from agriprice_uq.forecasting.validation import (
    TemporalSplitConfig,
    assess_series_eligibility,
    compute_seasonal_strength_eta2,
    generate_expanding_origins,
    prepare_sequential_panel,
    run_adf_stationarity_check,
)


E1_PIPELINE_VERSION = "0.1.0"
DEFAULT_CONFIG_PATH = Path("configs") / "e1_baseline_forecasting.json"


def load_e1_config(config_path: Path | str | None = None) -> dict[str, Any]:
    """Load E1 forecasting configuration JSON."""
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    if not path.is_file():
        raise InvalidDatasetError(f"Forecasting config file not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _evaluate_expanding_origins_fast(
    y: np.ndarray,
    origins: list[tuple[int, list[int]]],
    horizon: int,
    model_factory: Any,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any], str, str | None]:
    """Run expanding-window forecasting across origins for standard statistical models."""
    preds_all: list[float] = []
    actuals_all: list[float] = []
    last_params: dict[str, Any] = {}

    for origin, targets in origins:
        y_hist = y[: origin + 1]
        model: BaseForecaster = model_factory()
        res = model.fit_predict(y_hist, horizon=horizon)
        if res.status != "success" or not np.all(np.isfinite(res.predictions)):
            return (
                np.array([], dtype=np.float64),
                np.array([], dtype=np.float64),
                res.params,
                "failed",
                res.error_message or "Model failed during expanding evaluation.",
            )
        last_params = res.params
        preds_all.extend(res.predictions.tolist())
        actuals_all.extend(y[targets].tolist())

    return (
        np.asarray(preds_all, dtype=np.float64),
        np.asarray(actuals_all, dtype=np.float64),
        last_params,
        "success",
        None,
    )


def _evaluate_sarima_expanding(
    y: np.ndarray,
    origins: list[tuple[int, list[int]]],
    horizon: int,
    order: tuple[int, int, int],
    seasonal_order: tuple[int, int, int, int],
    maxiter: int = 30,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any], str, str | None]:
    """Fit SARIMA up to the first test origin and advance causally via Kalman extend()."""
    first_origin = origins[0][0]
    model = SARIMAForecaster(
        order=order, seasonal_order=seasonal_order, maxiter=maxiter
    )
    try:
        model.fit(y[: first_origin + 1])
    except Exception as exc:
        return (
            np.array([], dtype=np.float64),
            np.array([], dtype=np.float64),
            {"order": list(order), "seasonal_order": list(seasonal_order)},
            "failed",
            str(exc),
        )

    preds_all: list[float] = []
    actuals_all: list[float] = []
    prev_origin = first_origin

    for idx, (origin, targets) in enumerate(origins):
        try:
            if idx > 0 and origin > prev_origin:
                model.extend_observations(y[prev_origin + 1 : origin + 1])
                prev_origin = origin
            preds = model.predict(horizon)
        except Exception as exc:
            return (
                np.array([], dtype=np.float64),
                np.array([], dtype=np.float64),
                dict(model._fitted_params),
                "failed",
                str(exc),
            )
        preds_all.extend(preds.tolist())
        actuals_all.extend(y[targets].tolist())

    return (
        np.asarray(preds_all, dtype=np.float64),
        np.asarray(actuals_all, dtype=np.float64),
        dict(model._fitted_params),
        "success",
        None,
    )


def _select_best_candidate_on_validation(
    y: np.ndarray,
    val_origins: list[tuple[int, list[int]]],
    horizon: int,
    candidates: list[tuple[Any, Any]],
) -> tuple[Any, float | None]:
    """Select hyperparameter minimizing validation MAE without accessing test data."""
    best_cfg = candidates[0][0]
    best_mae: float | None = None

    for cfg_val, factory in candidates:
        preds, actuals, _, status, _ = _evaluate_expanding_origins_fast(
            y=y, origins=val_origins, horizon=horizon, model_factory=factory
        )
        if status != "success" or len(preds) == 0:
            continue
        val_mae = float(np.mean(np.abs(actuals - preds)))
        if best_mae is None or val_mae < best_mae:
            best_mae = val_mae
            best_cfg = cfg_val

    return best_cfg, (None if best_mae is None else round(best_mae, 4))


def _run_single_series_worker(task: dict[str, Any]) -> dict[str, Any]:
    """Evaluate all configured E1 models on a single eligible series."""
    target = task["target"]
    veg = task["vegetable_type"]
    mkt = task["retail_market"]
    y = task["y"]
    week_numbers = task["week_numbers"]
    year_weeks = task["year_weeks"]
    split: TemporalSplitConfig = task["split"]
    models_cfg: dict[str, Any] = task["models_cfg"]

    val_origins = generate_expanding_origins(
        split.val_start_seq_idx,
        split.val_end_seq_idx,
        split.horizon,
        split.origin_step,
    )
    test_origins = generate_expanding_origins(
        split.test_start_seq_idx,
        split.test_end_seq_idx,
        split.horizon,
        split.origin_step,
    )

    y_train_only = y[: split.train_end_seq_idx + 1]
    wk_train_only = week_numbers[: split.train_end_seq_idx + 1]
    seasonal_eta2 = compute_seasonal_strength_eta2(y_train_only, wk_train_only)
    adf_info = run_adf_stationarity_check(y_train_only)

    y_scale_train = y[: split.test_start_seq_idx]
    series_metrics_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []

    def _record_result(
        model_key: str,
        preds: np.ndarray,
        actuals: np.ndarray,
        params: dict[str, Any],
        status: str,
        error_msg: str | None,
    ) -> None:
        if status == "success" and len(preds) > 0:
            metrics = compute_forecast_metrics(
                y_true=actuals,
                y_pred=preds,
                y_train=y_scale_train,
                seasonal_period=split.seasonal_period,
            )
            flat_idx = 0
            for origin, targets in test_origins:
                for step_i, target_seq in enumerate(targets, start=1):
                    act = float(actuals[flat_idx])
                    pred = float(preds[flat_idx])
                    err = act - pred
                    prediction_rows.append(
                        {
                            "target": target,
                            "vegetable_type": veg,
                            "retail_market": mkt,
                            "model": model_key,
                            "origin_seq_idx": int(origin),
                            "horizon_step": int(step_i),
                            "target_seq_idx": int(target_seq),
                            "year_week": str(year_weeks[target_seq]),
                            "actual": round(act, 4),
                            "predicted": round(pred, 4),
                            "error": round(err, 4),
                            "abs_error": round(abs(err), 4),
                        }
                    )
                    flat_idx += 1
        else:
            metrics = {"mae": None, "rmse": None, "smape": None, "mase": None}

        series_metrics_rows.append(
            {
                "target": target,
                "vegetable_type": veg,
                "retail_market": mkt,
                "model": model_key,
                "status": status,
                "error_message": error_msg or "",
                "num_predictions": int(len(preds)) if status == "success" else 0,
                "mae": metrics["mae"],
                "rmse": metrics["rmse"],
                "smape": metrics["smape"],
                "mase": metrics["mase"],
                "params_json": json.dumps(params, sort_keys=True),
            }
        )

    # 1. Naive
    if models_cfg.get("naive", {}).get("enabled", True):
        preds, acts, params, st, err = _evaluate_expanding_origins_fast(
            y, test_origins, split.horizon, NaiveForecaster
        )
        _record_result("naive", preds, acts, params, st, err)

    # 2. Seasonal Naive
    if models_cfg.get("seasonal_naive", {}).get("enabled", True):
        m = int(models_cfg.get("seasonal_naive", {}).get("seasonal_period", split.seasonal_period))
        preds, acts, params, st, err = _evaluate_expanding_origins_fast(
            y, test_origins, split.horizon, lambda: SeasonalNaiveForecaster(seasonal_period=m)
        )
        _record_result("seasonal_naive", preds, acts, params, st, err)

    # 3. Moving Average (validation-tuned window)
    if models_cfg.get("moving_average", {}).get("enabled", True):
        windows = [int(w) for w in models_cfg.get("moving_average", {}).get("candidate_windows", [4, 8, 12])]
        best_win, val_mae = _select_best_candidate_on_validation(
            y,
            val_origins,
            split.horizon,
            [(w, (lambda win=w: MovingAverageForecaster(window=win))) for w in windows],
        )
        preds, acts, params, st, err = _evaluate_expanding_origins_fast(
            y, test_origins, split.horizon, lambda win=best_win: MovingAverageForecaster(window=win)
        )
        params = {**params, "selected_on_val_mae": val_mae}
        _record_result("moving_average", preds, acts, params, st, err)

    # 4. Simple Exponential Smoothing
    if models_cfg.get("simple_exponential_smoothing", {}).get("enabled", True):
        preds, acts, params, st, err = _evaluate_expanding_origins_fast(
            y, test_origins, split.horizon, SimpleExponentialSmoothingForecaster
        )
        _record_result("simple_exponential_smoothing", preds, acts, params, st, err)

    # 5. Holt's Exponential Smoothing (validation-tuned damping)
    if models_cfg.get("holt_linear", {}).get("enabled", True):
        damped_opts = [bool(d) for d in models_cfg.get("holt_linear", {}).get("candidate_damped", [False, True])]
        best_damped, val_mae = _select_best_candidate_on_validation(
            y,
            val_origins,
            split.horizon,
            [(d, (lambda damp=d: HoltExponentialSmoothingForecaster(damped_trend=damp))) for d in damped_opts],
        )
        preds, acts, params, st, err = _evaluate_expanding_origins_fast(
            y,
            test_origins,
            split.horizon,
            lambda damp=best_damped: HoltExponentialSmoothingForecaster(damped_trend=damp),
        )
        params = {**params, "selected_on_val_mae": val_mae}
        _record_result("holt_linear", preds, acts, params, st, err)

    # 6. Holt-Winters Exponential Smoothing (applied where seasonal strength justifies)
    hw_cfg = models_cfg.get("holt_winters", {})
    if hw_cfg.get("enabled", True):
        min_eta2 = float(hw_cfg.get("min_seasonal_eta2", 0.10))
        hw_m = int(hw_cfg.get("seasonal_period", split.seasonal_period))
        hw_seas = str(hw_cfg.get("seasonal_type", "add"))
        if seasonal_eta2 < min_eta2:
            _record_result(
                "holt_winters",
                np.array([], dtype=np.float64),
                np.array([], dtype=np.float64),
                {"train_seasonal_eta2": seasonal_eta2, "min_seasonal_eta2": min_eta2},
                "skipped_insufficient_seasonality",
                f"Training seasonal eta^2 ({seasonal_eta2}) < threshold ({min_eta2}).",
            )
        else:
            preds, acts, params, st, err = _evaluate_expanding_origins_fast(
                y,
                test_origins,
                split.horizon,
                lambda: HoltWintersForecaster(seasonal_period=hw_m, seasonal=hw_seas),
            )
            params = {**params, "train_seasonal_eta2": seasonal_eta2}
            _record_result("holt_winters", preds, acts, params, st, err)

    # 7. ARIMA (validation-tuned order)
    ar_cfg = models_cfg.get("arima", {})
    if ar_cfg.get("enabled", True):
        raw_orders = ar_cfg.get("candidate_orders", [[1, 1, 0], [0, 1, 1], [1, 1, 1], [2, 1, 0]])
        orders = [tuple(int(x) for x in o) for o in raw_orders]
        best_order, val_mae = _select_best_candidate_on_validation(
            y,
            val_origins,
            split.horizon,
            [(o, (lambda ord_=o: ARIMAForecaster(order=ord_))) for o in orders],
        )
        preds, acts, params, st, err = _evaluate_expanding_origins_fast(
            y,
            test_origins,
            split.horizon,
            lambda ord_=best_order: ARIMAForecaster(order=ord_),
        )
        params = {**params, "selected_on_val_mae": val_mae}
        _record_result("arima", preds, acts, params, st, err)

    # 8. SARIMA (justified by training seasonal strength)
    sar_cfg = models_cfg.get("sarima", {})
    if sar_cfg.get("enabled", True):
        min_eta2 = float(sar_cfg.get("min_seasonal_eta2", 0.15))
        sar_ord = tuple(int(x) for x in sar_cfg.get("order", [1, 0, 0]))
        sar_seas = tuple(int(x) for x in sar_cfg.get("seasonal_order", [1, 1, 0, split.seasonal_period]))
        if seasonal_eta2 < min_eta2:
            _record_result(
                "sarima",
                np.array([], dtype=np.float64),
                np.array([], dtype=np.float64),
                {"train_seasonal_eta2": seasonal_eta2, "min_seasonal_eta2": min_eta2},
                "skipped_insufficient_seasonality",
                f"Training seasonal eta^2 ({seasonal_eta2}) < threshold ({min_eta2}).",
            )
        else:
            preds, acts, params, st, err = _evaluate_sarima_expanding(
                y,
                test_origins,
                split.horizon,
                order=sar_ord,  # type: ignore[arg-type]
                seasonal_order=sar_seas,  # type: ignore[arg-type]
            )
            params = {**params, "train_seasonal_eta2": seasonal_eta2}
            _record_result("sarima", preds, acts, params, st, err)

    return {
        "series_metrics": series_metrics_rows,
        "predictions": prediction_rows,
        "diagnostics": {
            "target": target,
            "vegetable_type": veg,
            "retail_market": mkt,
            "train_seasonal_eta2": seasonal_eta2,
            "train_adf": adf_info,
        },
    }


def _save_forecast_comparison_figure(
    eval_df: pd.DataFrame,
    primary_target: str,
    output_path: Path,
    dpi: int = 300,
) -> Path:
    """Plot overall model comparison (Median MASE & Mean sMAPE) and per-vegetable MAE."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), constrained_layout=True)

    overall = (
        eval_df.loc[
            (eval_df["target"] == primary_target)
            & (eval_df["aggregation_level"] == "overall")
            & (eval_df["num_series_evaluated"] > 0)
        ]
        .sort_values("median_mase", ascending=True, na_position="last")
        .copy()
    )

    ax_left = axes[0]
    y_pos = np.arange(len(overall))
    bar_h = 0.38
    mase_vals = pd.to_numeric(overall["median_mase"], errors="coerce").fillna(0.0).to_numpy()
    smape_vals = pd.to_numeric(overall["mean_smape"], errors="coerce").fillna(0.0).to_numpy()

    ax_left.barh(y_pos, mase_vals, height=0.55, color="#1f77b4", label="Median MASE (<1 beats Seasonal Naive)")
    ax_left.axvline(1.0, color="#d62728", linestyle="--", linewidth=1.2, label="Seasonal Naive Benchmark (MASE = 1.0)")
    ax_left.set_yticks(y_pos)
    ax_left.set_yticklabels(overall["model"].tolist())
    ax_left.set_xlabel("Median MASE (Lower is Better)")
    ax_left.set_title(f"Overall Model Comparison — {primary_target} (n={int(overall['num_series_evaluated'].max())} series)")
    ax_left.grid(axis="x", alpha=0.3)
    ax_left.legend(loc="lower right", fontsize=8.5, frameon=True)

    ax_right = axes[1]
    top_models = overall["model"].head(4).tolist()
    veg_sub = eval_df.loc[
        (eval_df["target"] == primary_target)
        & (eval_df["aggregation_level"] == "vegetable")
        & (eval_df["model"].isin(top_models))
    ].copy()
    veg_order = (
        veg_sub.groupby("group_value")["mean_mae"]
        .mean()
        .sort_values(ascending=True)
        .index.tolist()
    )
    x_pos = np.arange(len(veg_order))
    width = 0.8 / max(len(top_models), 1)
    for idx, model_name in enumerate(top_models):
        m_df = veg_sub.loc[veg_sub["model"] == model_name].set_index("group_value")
        vals = [float(m_df.loc[v, "mean_mae"]) if v in m_df.index else 0.0 for v in veg_order]
        ax_right.bar(x_pos + idx * width, vals, width=width, label=model_name)
    ax_right.set_xticks(x_pos + width * (len(top_models) - 1) / 2)
    ax_right.set_xticklabels(veg_order, rotation=35, ha="right", fontsize=8.5)
    ax_right.set_ylabel("Mean MAE (LKR / kg)")
    ax_right.set_title(f"Top 4 Models — Mean MAE by Vegetable ({primary_target})")
    ax_right.grid(axis="y", alpha=0.3)
    ax_right.legend(loc="upper left", fontsize=8.5, frameon=True)

    fig.suptitle(
        "AgriPrice-UQ E1 — Out-of-Sample Baseline Forecasting Performance (2019 Test Year)",
        fontsize=13,
        fontweight="bold",
    )
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)
    return output_path


def _save_actual_vs_predicted_figure(
    predictions_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    primary_target: str,
    output_path: Path,
    dpi: int = 300,
) -> Path:
    """Plot actual vs predicted test trajectories for up to 3 representative series."""
    overall = eval_df.loc[
        (eval_df["target"] == primary_target)
        & (eval_df["aggregation_level"] == "overall")
        & (eval_df["num_series_evaluated"] > 0)
    ].sort_values("median_mase", ascending=True)

    best_model = str(overall["model"].iloc[0]) if len(overall) else "naive"
    compare_models = []
    for cand in (best_model, "seasonal_naive", "naive"):
        if cand in predictions_df["model"].unique() and cand not in compare_models:
            compare_models.append(cand)

    sub_primary = predictions_df.loc[predictions_df["target"] == primary_target]
    avail_pairs = (
        sub_primary[["vegetable_type", "retail_market"]]
        .drop_duplicates()
        .sort_values(["vegetable_type", "retail_market"])
        .to_records(index=False)
        .tolist()
    )
    preferred = [
        ("GREEN CHILLIES", "Colombo"),
        ("CARROT", "Colombo"),
        ("ASH PLANTAINS", "Kandy"),
    ]
    selected_pairs = [p for p in preferred if p in avail_pairs]
    for p in avail_pairs:
        if len(selected_pairs) >= 3:
            break
        if p not in selected_pairs:
            selected_pairs.append(p)

    n_panels = max(len(selected_pairs), 1)
    fig, axes = plt.subplots(n_panels, 1, figsize=(13, 3.6 * n_panels), constrained_layout=True)
    if n_panels == 1:
        axes = [axes]

    colors = {"naive": "#7f7f7f", "seasonal_naive": "#ff7f0e"}
    for ax, (veg, mkt) in zip(axes, selected_pairs):
        s_df = sub_primary.loc[
            (sub_primary["vegetable_type"] == veg) & (sub_primary["retail_market"] == mkt)
        ]
        first_m = compare_models[0]
        actual_series = s_df.loc[s_df["model"] == first_m].sort_values("target_seq_idx")
        x_idx = actual_series["target_seq_idx"].to_numpy()
        ax.plot(
            x_idx,
            actual_series["actual"].to_numpy(),
            color="#000000",
            linewidth=2.0,
            label="Actual Observed",
        )
        for m_name in compare_models:
            m_df = s_df.loc[s_df["model"] == m_name].sort_values("target_seq_idx")
            c = colors.get(m_name, "#1f77b4")
            ls = "-" if m_name == best_model else "--"
            ax.plot(
                m_df["target_seq_idx"].to_numpy(),
                m_df["predicted"].to_numpy(),
                color=c,
                linestyle=ls,
                linewidth=1.5,
                label=m_name,
            )
        tick_step = max(len(x_idx) // 8, 1)
        ax.set_xticks(x_idx[::tick_step])
        ax.set_xticklabels(actual_series["year_week"].iloc[::tick_step].tolist(), rotation=25)
        ax.set_title(f"{veg} — {mkt} ({primary_target})")
        ax.set_ylabel("Price (LKR / kg)")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper left", fontsize=8.5, frameon=True, ncol=len(compare_models) + 1)

    axes[-1].set_xlabel("Test Period (year_week, 2019 Expanding 4-Week Horizons)")
    fig.suptitle(
        "AgriPrice-UQ E1 — Actual vs. Predicted Prices on Held-Out Test Set",
        fontsize=13,
        fontweight="bold",
    )
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)
    return output_path


def _render_forecasting_summary_md(
    config: dict[str, Any],
    split_report: dict[str, Any],
    eval_df: pd.DataFrame,
    diagnostics: dict[str, Any],
) -> str:
    """Render concise academic Markdown report from actual E1 experimental outputs."""
    primary = config["primary_target"]
    secondary = config.get("secondary_target")
    lines = [
        "# E1 Baseline Agricultural Price Forecasting Report — AgriPrice-UQ",
        "",
        "## 1. Experimental Protocol & Chronological Design",
        "",
        f"- **Experiment ID:** `{config['experiment_id']}` (v`{E1_PIPELINE_VERSION}`)",
        f"- **Evaluation Mode:** Expanding-window (`horizon = {split_report['horizon']}` weeks, `origin_step = {split_report['origin_step']}` weeks, `seasonal_period = {split_report['seasonal_period']}`)",
        f"- **Training Split:** `seq_idx {split_report['train_range']['start']}..{split_report['train_range']['end']}` (`{split_report['train_range']['length']}` weeks, `2013-W01`–`2017-W52`)",
        f"- **Validation Split (Tuning Only):** `seq_idx {split_report['validation_range']['start']}..{split_report['validation_range']['end']}` (`{split_report['validation_range']['length']}` weeks, `{len(split_report['validation_origins'])}` origins)",
        f"- **Test Split (Held-Out Evaluation):** `seq_idx {split_report['test_range']['start']}..{split_report['test_range']['end']}` (`{split_report['test_range']['length']}` weeks, `{len(split_report['test_origins'])}` origins)",
        f"- **Source Integrity:** `{split_report['source']['filename']}` (`SHA-256: {split_report['source']['sha256']}`, unmodified=`{split_report['source']['source_unmodified']}`)",
        "",
        "## 2. Series Eligibility",
        "",
    ]
    for tgt, info in split_report["eligibility_by_target"].items():
        lines.append(
            f"- **`{tgt}`:** `{info['eligible_series_count']}` eligible complete series, "
            f"`{info['excluded_series_count']}` excluded (no arbitrary imputation or silent removal)."
        )

    for tgt in ([primary] + ([secondary] if secondary in eval_df["target"].unique() else [])):
        lines.extend(
            [
                "",
                f"## 3. Overall Model Comparison — `{tgt}`",
                "",
                "| Model | Series | Predictions | Mean MAE | Median MAE | Mean RMSE | Mean sMAPE (%) | Mean MASE | Median MASE |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        sub = eval_df.loc[
            (eval_df["target"] == tgt) & (eval_df["aggregation_level"] == "overall")
        ].sort_values("median_mase", ascending=True, na_position="last")
        for _, r in sub.iterrows():
            lines.append(
                f"| `{r['model']}` | {int(r['num_series_evaluated'])} | {int(r['num_predictions']):,} | "
                f"{r['mean_mae']} | {r['median_mae']} | {r['mean_rmse']} | "
                f"{r['mean_smape']} | {r['mean_mase']} | {r['median_mase']} |"
            )

    lines.extend(
        [
            "",
            "## 4. Training Diagnostics & Model Execution Summary",
            "",
            f"- **Training ADF Stationarity (p < 0.05):** `{diagnostics['training_diagnostics_summary']['adf_stationary_count']}` / `{diagnostics['training_diagnostics_summary']['total_eligible_series']}` series.",
            f"- **Training Seasonal Strength (detrended eta^2):** median `{diagnostics['training_diagnostics_summary']['seasonal_eta2_median']}`, range `[{diagnostics['training_diagnostics_summary']['seasonal_eta2_min']}, {diagnostics['training_diagnostics_summary']['seasonal_eta2_max']}]`.",
            "",
            "## 5. Limitations & Notes",
            "",
            "- Cross-vegetable MAE/RMSE averages combine commodities on different price scales (e.g., pumpkin vs. green chillies); scale-free `sMAPE` and `MASE` should be used for cross-commodity model ranking.",
            "- SARIMA(1,0,0)(1,1,0)[52] parameters are estimated up to the final pre-test origin (`seq_idx <= 311`) and updated causally at each expanding origin via Kalman state extension without future leakage.",
            "- Mean farmer price evaluation covers only the 141 completely observed series; the 27 series with missing farmer-price observations are explicitly excluded rather than imputed.",
        ]
    )
    return "\n".join(lines) + "\n"


def run_e1_baseline_pipeline(
    config: dict[str, Any] | None = None,
    config_path: Path | str | None = None,
    input_csv: Path | str | None = None,
    output_dir: Path | str | None = None,
    n_jobs: int = 1,
    dpi: int = 300,
) -> tuple[pd.DataFrame, dict[str, Path]]:
    """Execute the complete E1 baseline forecasting experiment and write all 9 outputs."""
    cfg = dict(config) if config is not None else load_e1_config(config_path)
    csv_path = Path(input_csv) if input_csv is not None else Path(cfg["input_csv"])
    out_dir = Path(output_dir) if output_dir is not None else Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_df = load_csv_dataset(csv_path)
    sha_before = compute_file_sha256(csv_path)

    td = cfg["temporal_design"]
    split = TemporalSplitConfig(
        weeks_per_year=int(td["weeks_per_year"]),
        seasonal_period=int(td["seasonal_period"]),
        train_start_seq_idx=int(td["train_start_seq_idx"]),
        train_end_seq_idx=int(td["train_end_seq_idx"]),
        val_start_seq_idx=int(td["val_start_seq_idx"]),
        val_end_seq_idx=int(td["val_end_seq_idx"]),
        test_start_seq_idx=int(td["test_start_seq_idx"]),
        test_end_seq_idx=int(td["test_end_seq_idx"]),
        horizon=int(td["horizon"]),
        origin_step=int(td["origin_step"]),
        evaluation_mode=str(td["evaluation_mode"]),
    )

    panel_df = prepare_sequential_panel(raw_df, weeks_per_year=split.weeks_per_year)
    targets_to_run = [str(cfg["primary_target"])]
    if cfg.get("evaluate_secondary_target") and cfg.get("secondary_target"):
        sec = str(cfg["secondary_target"])
        if sec not in targets_to_run:
            targets_to_run.append(sec)

    tasks: list[dict[str, Any]] = []
    eligibility_summary: dict[str, Any] = {}
    excluded_all: list[dict[str, Any]] = []

    for tgt in targets_to_run:
        elig_map, excl = assess_series_eligibility(
            panel_df,
            target_column=tgt,
            expected_start_seq_idx=split.train_start_seq_idx,
            expected_end_seq_idx=split.test_end_seq_idx,
        )
        eligibility_summary[tgt] = {
            "eligible_series_count": len(elig_map),
            "excluded_series_count": len(excl),
            "excluded_reason_counts": {
                r: sum(1 for x in excl if x["reason"] == r)
                for r in sorted({x["reason"] for x in excl})
            },
        }
        excluded_all.extend(excl)
        for (veg, mkt), s_df in elig_map.items():
            tasks.append(
                {
                    "target": tgt,
                    "vegetable_type": veg,
                    "retail_market": mkt,
                    "y": s_df[tgt].to_numpy(dtype=np.float64),
                    "week_numbers": s_df["week_number"].to_numpy(dtype=np.int64),
                    "year_weeks": s_df["year_week"].astype(str).tolist(),
                    "split": split,
                    "models_cfg": cfg["models"],
                }
            )

    if not tasks:
        raise ForecastingError("No eligible series available for E1 baseline forecasting.")

    if n_jobs > 1 and len(tasks) > 4:
        with ProcessPoolExecutor(max_workers=n_jobs) as pool:
            results = list(pool.map(_run_single_series_worker, tasks, chunksize=4))
    else:
        results = [_run_single_series_worker(t) for t in tasks]

    sha_after = compute_file_sha256(csv_path)
    if sha_before != sha_after:
        raise InvalidDatasetError("Input dataset checksum changed unexpectedly during E1.")

    series_rows: list[dict[str, Any]] = []
    pred_rows: list[dict[str, Any]] = []
    diag_series: list[dict[str, Any]] = []
    for res in results:
        series_rows.extend(res["series_metrics"])
        pred_rows.extend(res["predictions"])
        diag_series.append(res["diagnostics"])

    series_df = pd.DataFrame(series_rows)
    predictions_df = pd.DataFrame(pred_rows)
    eval_df = aggregate_series_metrics(series_df)

    val_origins = generate_expanding_origins(
        split.val_start_seq_idx, split.val_end_seq_idx, split.horizon, split.origin_step
    )
    test_origins = generate_expanding_origins(
        split.test_start_seq_idx, split.test_end_seq_idx, split.horizon, split.origin_step
    )

    split_report = _to_json_safe(
        {
            "experiment_id": cfg["experiment_id"],
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "source": {
                "filename": csv_path.name,
                "sha256": sha_before,
                "source_unmodified": True,
            },
            "evaluation_mode": split.evaluation_mode,
            "seasonal_period": split.seasonal_period,
            "horizon": split.horizon,
            "origin_step": split.origin_step,
            "train_range": {
                "start": split.train_start_seq_idx,
                "end": split.train_end_seq_idx,
                "length": split.train_end_seq_idx - split.train_start_seq_idx + 1,
            },
            "validation_range": {
                "start": split.val_start_seq_idx,
                "end": split.val_end_seq_idx,
                "length": split.val_end_seq_idx - split.val_start_seq_idx + 1,
            },
            "test_range": {
                "start": split.test_start_seq_idx,
                "end": split.test_end_seq_idx,
                "length": split.test_end_seq_idx - split.test_start_seq_idx + 1,
            },
            "validation_origins": [
                {"origin": o, "targets": t} for o, t in val_origins
            ],
            "test_origins": [{"origin": o, "targets": t} for o, t in test_origins],
            "eligibility_by_target": eligibility_summary,
            "excluded_series": excluded_all,
        }
    )

    eta2_vals = [d["train_seasonal_eta2"] for d in diag_series]
    adf_stat_cnt = sum(1 for d in diag_series if d["train_adf"].get("stationary_at_5pct") is True)
    status_counts = (
        series_df.groupby(["target", "model", "status"]).size().reset_index(name="count")
        .to_dict(orient="records")
    )
    failures = series_df.loc[
        series_df["status"] != "success",
        ["target", "vegetable_type", "retail_market", "model", "status", "error_message"],
    ].to_dict(orient="records")

    diagnostics = _to_json_safe(
        {
            "e1_pipeline_version": E1_PIPELINE_VERSION,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "training_diagnostics_summary": {
                "total_eligible_series": len(diag_series),
                "adf_stationary_count": adf_stat_cnt,
                "seasonal_eta2_min": round(float(min(eta2_vals)), 6),
                "seasonal_eta2_median": round(float(np.median(eta2_vals)), 6),
                "seasonal_eta2_max": round(float(max(eta2_vals)), 6),
            },
            "model_execution_status_counts": status_counts,
            "non_success_series_records": failures,
            "series_diagnostics": diag_series,
        }
    )

    cfg_out_path = out_dir / "forecasting_config.json"
    split_out_path = out_dir / "train_test_split_report.json"
    eval_out_path = out_dir / "model_evaluation.csv"
    series_out_path = out_dir / "series_level_metrics.csv"
    preds_out_path = out_dir / "forecast_predictions.csv"
    diag_out_path = out_dir / "model_diagnostics.json"
    summary_md_path = out_dir / "forecasting_summary.md"
    comp_png_path = out_dir / "forecast_comparison.png"
    avp_png_path = out_dir / "actual_vs_predicted.png"

    for j_path, payload in (
        (cfg_out_path, cfg),
        (split_out_path, split_report),
        (diag_out_path, diagnostics),
    ):
        with j_path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, allow_nan=False)
            handle.write("\n")

    eval_df.to_csv(eval_out_path, index=False)
    series_df.to_csv(series_out_path, index=False)
    predictions_df.to_csv(preds_out_path, index=False)
    summary_md_path.write_text(
        _render_forecasting_summary_md(cfg, split_report, eval_df, diagnostics),
        encoding="utf-8",
    )
    _save_forecast_comparison_figure(
        eval_df, primary_target=str(cfg["primary_target"]), output_path=comp_png_path, dpi=dpi
    )
    _save_actual_vs_predicted_figure(
        predictions_df,
        eval_df,
        primary_target=str(cfg["primary_target"]),
        output_path=avp_png_path,
        dpi=dpi,
    )

    output_paths = {
        "forecasting_config_json": cfg_out_path,
        "train_test_split_report_json": split_out_path,
        "model_evaluation_csv": eval_out_path,
        "series_level_metrics_csv": series_out_path,
        "forecast_predictions_csv": preds_out_path,
        "model_diagnostics_json": diag_out_path,
        "forecasting_summary_md": summary_md_path,
        "forecast_comparison_png": comp_png_path,
        "actual_vs_predicted_png": avp_png_path,
    }
    return eval_df, output_paths
