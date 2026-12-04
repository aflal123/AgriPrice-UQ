"""Exploratory data analysis (EDA) and research visualisation utilities for AgriPrice-UQ."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from agriprice_uq.data.audit import InvalidDatasetError, load_csv_dataset
from agriprice_uq.data.panel import (
    TARGET_COLUMNS,
    _prepare_validated_panel_frame,
    _to_json_safe,
)
from agriprice_uq.data.preprocessing import compute_file_sha256
from agriprice_uq.data.temporal import DEFAULT_WEEKS_PER_YEAR


EDA_VERSION = "0.1.0"
DEFAULT_ROLLING_WINDOW = 4
DEFAULT_IQR_MULTIPLIER = 1.5
DEFAULT_FIGURE_DPI = 300


def _compute_series_stats(series: pd.Series) -> dict[str, float | int | None]:
    """Compute descriptive statistics for a numeric Series preserving NaNs."""
    total_count = int(len(series))
    valid = series.dropna().astype("float64")
    count = int(len(valid))
    missing_count = int(total_count - count)

    if count == 0:
        return {
            "count": 0,
            "missing_count": missing_count,
            "mean": None,
            "std": None,
            "cv_pct": None,
            "min": None,
            "q25": None,
            "median": None,
            "q75": None,
            "max": None,
            "iqr": None,
            "skewness": None,
        }

    mean_val = float(valid.mean())
    std_val = float(valid.std(ddof=1)) if count >= 2 else None
    cv_val = (
        round((std_val / mean_val) * 100.0, 4)
        if (std_val is not None and mean_val > 0.0)
        else None
    )
    q25 = float(valid.quantile(0.25))
    median_val = float(valid.quantile(0.50))
    q75 = float(valid.quantile(0.75))
    skew_val = float(valid.skew()) if count >= 3 and std_val and std_val > 0.0 else None

    return {
        "count": count,
        "missing_count": missing_count,
        "mean": round(mean_val, 4),
        "std": round(std_val, 4) if std_val is not None else None,
        "cv_pct": cv_val,
        "min": round(float(valid.min()), 4),
        "q25": round(q25, 4),
        "median": round(median_val, 4),
        "q75": round(q75, 4),
        "max": round(float(valid.max()), 4),
        "iqr": round(q75 - q25, 4),
        "skewness": round(skew_val, 4) if skew_val is not None else None,
    }


def compute_descriptive_statistics(
    df: pd.DataFrame,
    weeks_per_year: int = DEFAULT_WEEKS_PER_YEAR,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute descriptive distributions overall and by vegetable, market, and series."""
    validated = _prepare_validated_panel_frame(df, weeks_per_year=weeks_per_year)
    rows: list[dict[str, Any]] = []

    overall_summary: dict[str, Any] = {}
    for target in TARGET_COLUMNS:
        stats = _compute_series_stats(validated[target])
        overall_summary[target] = stats
        rows.append(
            {
                "level": "overall",
                "vegetable_type": "ALL",
                "retail_market": "ALL",
                "target": target,
                **stats,
            }
        )

    by_vegetable: dict[str, dict[str, Any]] = {t: {} for t in TARGET_COLUMNS}
    for veg, grp in validated.groupby("vegetable_type", sort=True, observed=True):
        for target in TARGET_COLUMNS:
            stats = _compute_series_stats(grp[target])
            by_vegetable[target][str(veg)] = stats
            rows.append(
                {
                    "level": "vegetable",
                    "vegetable_type": str(veg),
                    "retail_market": "ALL",
                    "target": target,
                    **stats,
                }
            )

    by_market: dict[str, dict[str, Any]] = {t: {} for t in TARGET_COLUMNS}
    for mkt, grp in validated.groupby("retail_market", sort=True, observed=True):
        for target in TARGET_COLUMNS:
            stats = _compute_series_stats(grp[target])
            by_market[target][str(mkt)] = stats
            rows.append(
                {
                    "level": "market",
                    "vegetable_type": "ALL",
                    "retail_market": str(mkt),
                    "target": target,
                    **stats,
                }
            )

    for (veg, mkt), grp in validated.groupby(
        ["vegetable_type", "retail_market"], sort=True, observed=True
    ):
        for target in TARGET_COLUMNS:
            stats = _compute_series_stats(grp[target])
            rows.append(
                {
                    "level": "series",
                    "vegetable_type": str(veg),
                    "retail_market": str(mkt),
                    "target": target,
                    **stats,
                }
            )

    stats_df = pd.DataFrame(rows)
    for col in ("count", "missing_count"):
        stats_df[col] = stats_df[col].astype("int64")

    summary = {
        "overall": overall_summary,
        "by_vegetable": by_vegetable,
        "by_market": by_market,
        "total_series_count": int(
            validated.groupby(["vegetable_type", "retail_market"], observed=True).ngroups
        ),
    }
    return stats_df, summary


def compute_price_trends(
    df: pd.DataFrame,
    weeks_per_year: int = DEFAULT_WEEKS_PER_YEAR,
) -> dict[str, Any]:
    """Compute weekly, yearly, vegetable-level, and market-level price trends."""
    validated = _prepare_validated_panel_frame(df, weeks_per_year=weeks_per_year)

    weekly_cols = ["year", "week_number", "year_week"]
    if "week_start_date" in validated.columns:
        weekly_cols.append("week_start_date")

    weekly_df = (
        validated.groupby(weekly_cols, sort=True, observed=True)
        .agg(
            farmer_count=("mean_farmer_price", "count"),
            farmer_mean=("mean_farmer_price", "mean"),
            farmer_median=("mean_farmer_price", "median"),
            retail_count=("retail_price", "count"),
            retail_mean=("retail_price", "mean"),
            retail_median=("retail_price", "median"),
        )
        .reset_index()
        .sort_values(["year", "week_number"], kind="mergesort")
        .reset_index(drop=True)
    )

    yearly_df = (
        validated.groupby("year", sort=True, observed=True)
        .agg(
            farmer_count=("mean_farmer_price", "count"),
            farmer_mean=("mean_farmer_price", "mean"),
            farmer_median=("mean_farmer_price", "median"),
            farmer_std=("mean_farmer_price", "std"),
            retail_count=("retail_price", "count"),
            retail_mean=("retail_price", "mean"),
            retail_median=("retail_price", "median"),
            retail_std=("retail_price", "std"),
        )
        .reset_index()
        .sort_values("year", kind="mergesort")
    )
    yearly_df["farmer_mean_yoy_pct"] = (yearly_df["farmer_mean"].pct_change() * 100.0).round(4)
    yearly_df["retail_mean_yoy_pct"] = (yearly_df["retail_mean"].pct_change() * 100.0).round(4)

    veg_yearly_df = (
        validated.groupby(["year", "vegetable_type"], sort=True, observed=True)
        .agg(
            farmer_mean=("mean_farmer_price", "mean"),
            retail_mean=("retail_price", "mean"),
            retail_median=("retail_price", "median"),
        )
        .reset_index()
    )

    mkt_yearly_df = (
        validated.groupby(["year", "retail_market"], sort=True, observed=True)
        .agg(
            farmer_mean=("mean_farmer_price", "mean"),
            retail_mean=("retail_price", "mean"),
            retail_median=("retail_price", "median"),
        )
        .reset_index()
    )

    return {
        "weekly_trends_df": weekly_df,
        "yearly_trends": yearly_df.round(4).to_dict(orient="records"),
        "vegetable_yearly_df": veg_yearly_df,
        "market_yearly_df": mkt_yearly_df,
    }


def compute_seasonality_analysis(
    df: pd.DataFrame,
    weeks_per_year: int = DEFAULT_WEEKS_PER_YEAR,
) -> dict[str, Any]:
    """Analyze weekly, agricultural-season, and calendar-month patterns."""
    validated = _prepare_validated_panel_frame(df, weeks_per_year=weeks_per_year)

    weekly_seasonal = (
        validated.groupby("week_number", sort=True, observed=True)
        .agg(
            farmer_mean=("mean_farmer_price", "mean"),
            farmer_median=("mean_farmer_price", "median"),
            retail_mean=("retail_price", "mean"),
            retail_median=("retail_price", "median"),
        )
        .reset_index()
        .round(4)
        .to_dict(orient="records")
    )

    season_summary: list[dict[str, Any]] = []
    year_season_summary: list[dict[str, Any]] = []
    if "seasonality" in validated.columns and validated["seasonality"].notna().all():
        season_summary = (
            validated.groupby("seasonality", sort=True, observed=True)
            .agg(
                row_count=("retail_price", "size"),
                farmer_count=("mean_farmer_price", "count"),
                farmer_mean=("mean_farmer_price", "mean"),
                farmer_median=("mean_farmer_price", "median"),
                retail_mean=("retail_price", "mean"),
                retail_median=("retail_price", "median"),
            )
            .reset_index()
            .round(4)
            .to_dict(orient="records")
        )
        year_season_summary = (
            validated.groupby(["year", "seasonality"], sort=True, observed=True)
            .agg(
                farmer_mean=("mean_farmer_price", "mean"),
                retail_mean=("retail_price", "mean"),
                retail_median=("retail_price", "median"),
            )
            .reset_index()
            .round(4)
            .to_dict(orient="records")
        )

    monthly_summary: list[dict[str, Any]] = []
    monthly_available = False
    if "week_start_date" in validated.columns:
        parsed = pd.to_datetime(validated["week_start_date"], format="%Y-%m-%d")
        monthly_available = True
        monthly_df = validated.assign(_month=parsed.dt.month)
        monthly_summary = (
            monthly_df.groupby("_month", sort=True)
            .agg(
                row_count=("retail_price", "size"),
                farmer_mean=("mean_farmer_price", "mean"),
                farmer_median=("mean_farmer_price", "median"),
                retail_mean=("retail_price", "mean"),
                retail_median=("retail_price", "median"),
            )
            .reset_index()
            .rename(columns={"_month": "month_from_iso_week_start"})
            .round(4)
            .to_dict(orient="records")
        )

    return {
        "weekly_seasonal_profile": weekly_seasonal,
        "agricultural_season_comparison": season_summary,
        "year_by_season_comparison": year_season_summary,
        "monthly_from_iso_proxy_available": monthly_available,
        "monthly_from_iso_proxy": monthly_summary,
        "monthly_caveat": (
            "Monthly aggregates are derived from week_start_date (ISO-8601 Monday proxy) "
            "and represent approximate calendar months for weekly periods."
            if monthly_available
            else "week_start_date column unavailable; monthly aggregation skipped."
        ),
    }


def compute_volatility_analysis(
    df: pd.DataFrame,
    rolling_window: int = DEFAULT_ROLLING_WINDOW,
    weeks_per_year: int = DEFAULT_WEEKS_PER_YEAR,
) -> dict[str, Any]:
    """Compute separated within-series temporal volatility and cross-sectional variation.

    Explicitly distinguishes:
    - Within-series temporal volatility (std, CV %, and rolling std computed inside
      each chronologically sorted ``(vegetable_type, retail_market)`` series).
    - Between-market variation (std across market means for each vegetable).
    - Between-vegetable variation (std across vegetable means for each market).
    - Pooled dispersion (std/CV across pooled observations combining time and space).
    """
    if rolling_window < 2:
        raise InvalidDatasetError("rolling_window must be >= 2.")

    validated = _prepare_validated_panel_frame(df, weeks_per_year=weeks_per_year)
    sorted_df = validated.sort_values(
        ["vegetable_type", "retail_market", "year", "week_number"], kind="mergesort"
    ).reset_index(drop=True)

    for target in TARGET_COLUMNS:
        sorted_df[f"{target}_roll_std"] = (
            sorted_df.groupby(["vegetable_type", "retail_market"], sort=False, observed=True)[
                target
            ]
            .rolling(window=rolling_window, min_periods=rolling_window)
            .std()
            .reset_index(level=[0, 1], drop=True)
        )

    series_records: list[dict[str, Any]] = []
    for (veg, mkt), grp in sorted_df.groupby(
        ["vegetable_type", "retail_market"], sort=True, observed=True
    ):
        f_stats = _compute_series_stats(grp["mean_farmer_price"])
        r_stats = _compute_series_stats(grp["retail_price"])
        f_roll = grp["mean_farmer_price_roll_std"].dropna()
        r_roll = grp["retail_price_roll_std"].dropna()
        series_records.append(
            {
                "vegetable_type": str(veg),
                "retail_market": str(mkt),
                "farmer_mean": f_stats["mean"],
                "farmer_temporal_std": f_stats["std"],
                "farmer_temporal_cv_pct": f_stats["cv_pct"],
                "farmer_mean_rolling_std": (
                    float(f_roll.mean()) if len(f_roll) else np.nan
                ),
                "retail_mean": r_stats["mean"],
                "retail_temporal_std": r_stats["std"],
                "retail_temporal_cv_pct": r_stats["cv_pct"],
                "retail_mean_rolling_std": (
                    float(r_roll.mean()) if len(r_roll) else np.nan
                ),
                "retail_max_rolling_std": (
                    float(r_roll.max()) if len(r_roll) else np.nan
                ),
            }
        )
    series_vol_df = pd.DataFrame(series_records)

    def _safe_mean(series: pd.Series) -> float | None:
        valid = pd.to_numeric(series, errors="coerce").dropna()
        return round(float(valid.mean()), 4) if len(valid) else None

    def _safe_std(series: pd.Series) -> float | None:
        valid = pd.to_numeric(series, errors="coerce").dropna()
        return round(float(valid.std(ddof=1)), 4) if len(valid) >= 2 else None

    def _safe_max(series: pd.Series) -> float | None:
        valid = pd.to_numeric(series, errors="coerce").dropna()
        return round(float(valid.max()), 4) if len(valid) else None

    def _group_volatility(group_col: str, cross_label: str) -> list[dict[str, Any]]:
        records = []
        for key, grp in sorted_df.groupby(group_col, sort=True, observed=True):
            f_pooled = _compute_series_stats(grp["mean_farmer_price"])
            r_pooled = _compute_series_stats(grp["retail_price"])
            sub_series = series_vol_df.loc[series_vol_df[group_col] == str(key)]
            records.append(
                {
                    group_col: str(key),
                    "retail_within_series_mean_std": _safe_mean(
                        sub_series["retail_temporal_std"]
                    ),
                    "retail_within_series_mean_cv_pct": _safe_mean(
                        sub_series["retail_temporal_cv_pct"]
                    ),
                    "retail_mean_rolling_std": _safe_mean(
                        sub_series["retail_mean_rolling_std"]
                    ),
                    "retail_max_rolling_std": _safe_max(
                        sub_series["retail_max_rolling_std"]
                    ),
                    f"retail_between_{cross_label}_std": _safe_std(
                        sub_series["retail_mean"]
                    ),
                    "retail_pooled_std": r_pooled["std"],
                    "retail_pooled_cv_pct": r_pooled["cv_pct"],
                    "farmer_within_series_mean_std": _safe_mean(
                        sub_series["farmer_temporal_std"]
                    ),
                    "farmer_within_series_mean_cv_pct": _safe_mean(
                        sub_series["farmer_temporal_cv_pct"]
                    ),
                    "farmer_mean_rolling_std": _safe_mean(
                        sub_series["farmer_mean_rolling_std"]
                    ),
                    f"farmer_between_{cross_label}_std": _safe_std(
                        sub_series["farmer_mean"]
                    ),
                    "farmer_pooled_std": f_pooled["std"],
                    "farmer_pooled_cv_pct": f_pooled["cv_pct"],
                }
            )
        return sorted(
            records,
            key=lambda x: (
                x["retail_within_series_mean_cv_pct"] is None,
                -(x["retail_within_series_mean_cv_pct"] or 0.0),
            ),
        )

    weekly_roll_cols = ["year", "week_number", "year_week"]
    if "week_start_date" in sorted_df.columns:
        weekly_roll_cols.append("week_start_date")

    weekly_rolling_df = (
        sorted_df.groupby(weekly_roll_cols, sort=True, observed=True)
        .agg(
            farmer_mean_rolling_std=("mean_farmer_price_roll_std", "mean"),
            retail_mean_rolling_std=("retail_price_roll_std", "mean"),
        )
        .reset_index()
        .sort_values(["year", "week_number"], kind="mergesort")
        .reset_index(drop=True)
    )

    return {
        "rolling_window_weeks": int(rolling_window),
        "decomposition_note": (
            "Within-series temporal volatility averages std/CV computed inside each "
            "(vegetable_type, retail_market) series over time, separating temporal "
            "variation from between-market and between-vegetable cross-sectional spread."
        ),
        "by_vegetable": _group_volatility("vegetable_type", cross_label="market"),
        "by_market": _group_volatility("retail_market", cross_label="vegetable"),
        "weekly_rolling_df": weekly_rolling_df,
    }


def _safe_correlations(x: pd.Series, y: pd.Series) -> tuple[float | None, float | None]:
    """Compute Pearson and Spearman correlations using pandas/NumPy only."""
    if len(x) < 2:
        return None, None
    if float(x.std(ddof=1)) == 0.0 or float(y.std(ddof=1)) == 0.0:
        return None, None
    pearson = float(x.corr(y))
    spearman = float(x.rank().corr(y.rank()))
    return (
        round(pearson, 4) if np.isfinite(pearson) else None,
        round(spearman, 4) if np.isfinite(spearman) else None,
    )


def compute_farmer_retail_relationships(
    df: pd.DataFrame,
    weeks_per_year: int = DEFAULT_WEEKS_PER_YEAR,
) -> dict[str, Any]:
    """Analyze spread, ratio, correlation, and farmer > retail price anomalies."""
    validated = _prepare_validated_panel_frame(df, weeks_per_year=weeks_per_year)
    paired = validated.dropna(subset=["mean_farmer_price", "retail_price"]).copy()
    unpaired_count = int(len(validated) - len(paired))

    if paired.empty:
        return {
            "paired_observations_count": 0,
            "unpaired_missing_farmer_count": unpaired_count,
            "spread_statistics": _compute_series_stats(pd.Series(dtype="float64")),
            "ratio_statistics": _compute_series_stats(pd.Series(dtype="float64")),
            "invalid_ratio_non_positive_farmer_count": 0,
            "overall_correlation": {"pearson_r": None, "spearman_rho": None},
            "correlation_by_vegetable": [],
            "correlation_by_market": [],
            "farmer_exceeds_retail": {"count": 0, "percentage_of_paired": 0.0},
        }

    paired["price_spread"] = paired["retail_price"] - paired["mean_farmer_price"]
    positive_farmer_mask = paired["mean_farmer_price"] > 0.0
    invalid_ratio_count = int((~positive_farmer_mask).sum())
    ratios = (
        paired.loc[positive_farmer_mask, "retail_price"]
        / paired.loc[positive_farmer_mask, "mean_farmer_price"]
    )

    pearson_all, spearman_all = _safe_correlations(
        paired["mean_farmer_price"], paired["retail_price"]
    )

    corr_by_veg = []
    for veg, grp in paired.groupby("vegetable_type", sort=True, observed=True):
        p_r, s_r = _safe_correlations(grp["mean_farmer_price"], grp["retail_price"])
        corr_by_veg.append(
            {
                "vegetable_type": str(veg),
                "paired_count": int(len(grp)),
                "mean_spread": round(float(grp["price_spread"].mean()), 4),
                "median_spread": round(float(grp["price_spread"].median()), 4),
                "pearson_r": p_r,
                "spearman_rho": s_r,
            }
        )

    corr_by_mkt = []
    for mkt, grp in paired.groupby("retail_market", sort=True, observed=True):
        p_r, s_r = _safe_correlations(grp["mean_farmer_price"], grp["retail_price"])
        corr_by_mkt.append(
            {
                "retail_market": str(mkt),
                "paired_count": int(len(grp)),
                "mean_spread": round(float(grp["price_spread"].mean()), 4),
                "median_spread": round(float(grp["price_spread"].median()), 4),
                "pearson_r": p_r,
                "spearman_rho": s_r,
            }
        )

    gt_mask = paired["mean_farmer_price"] > paired["retail_price"]
    gt_rows = paired.loc[gt_mask]
    gt_count = int(len(gt_rows))

    return {
        "paired_observations_count": int(len(paired)),
        "unpaired_missing_farmer_count": unpaired_count,
        "spread_statistics": _compute_series_stats(paired["price_spread"]),
        "ratio_statistics": _compute_series_stats(ratios),
        "invalid_ratio_non_positive_farmer_count": invalid_ratio_count,
        "overall_correlation": {
            "pearson_r": pearson_all,
            "spearman_rho": spearman_all,
            "causality_note": "Correlation measures linear/monotonic association only and does not establish causality.",
        },
        "correlation_by_vegetable": corr_by_veg,
        "correlation_by_market": corr_by_mkt,
        "farmer_exceeds_retail": {
            "count": gt_count,
            "percentage_of_paired": round((gt_count / len(paired)) * 100.0, 4),
            "by_vegetable_type": {
                str(k): int(v)
                for k, v in gt_rows["vegetable_type"].astype(str).value_counts().items()
            },
            "by_retail_market": {
                str(k): int(v)
                for k, v in gt_rows["retail_market"].astype(str).value_counts().items()
            },
            "by_year": {
                str(k): int(v)
                for k, v in gt_rows["year"].value_counts().sort_index().items()
            },
            "min_negative_spread": (
                round(float(gt_rows["price_spread"].min()), 4) if gt_count > 0 else None
            ),
            "median_negative_spread": (
                round(float(gt_rows["price_spread"].median()), 4) if gt_count > 0 else None
            ),
        },
    }


def _iqr_outlier_summary(
    series: pd.Series,
    iqr_multiplier: float = DEFAULT_IQR_MULTIPLIER,
) -> dict[str, Any]:
    """Flag Tukey IQR outliers on a numeric Series without removing any observations."""
    valid = series.dropna().astype("float64")
    n = int(len(valid))
    if n == 0:
        return {
            "observed_count": 0,
            "q25": None,
            "q75": None,
            "iqr": None,
            "lower_fence": None,
            "upper_fence": None,
            "outlier_count": 0,
            "outlier_percentage": 0.0,
            "low_outlier_count": 0,
            "high_outlier_count": 0,
        }

    q25 = float(valid.quantile(0.25))
    q75 = float(valid.quantile(0.75))
    iqr = q75 - q25
    lower = q25 - iqr_multiplier * iqr
    upper = q75 + iqr_multiplier * iqr
    low_count = int((valid < lower).sum())
    high_count = int((valid > upper).sum())
    total_outliers = low_count + high_count

    return {
        "observed_count": n,
        "q25": round(q25, 4),
        "q75": round(q75, 4),
        "iqr": round(iqr, 4),
        "lower_fence": round(lower, 4),
        "upper_fence": round(upper, 4),
        "outlier_count": total_outliers,
        "outlier_percentage": round((total_outliers / n) * 100.0, 4),
        "low_outlier_count": low_count,
        "high_outlier_count": high_count,
    }


def detect_price_outliers_iqr(
    df: pd.DataFrame,
    iqr_multiplier: float = DEFAULT_IQR_MULTIPLIER,
    weeks_per_year: int = DEFAULT_WEEKS_PER_YEAR,
) -> dict[str, Any]:
    """Identify extreme prices globally and within-vegetable using Tukey IQR fences."""
    if iqr_multiplier <= 0.0:
        raise InvalidDatasetError("iqr_multiplier must be positive.")

    validated = _prepare_validated_panel_frame(df, weeks_per_year=weeks_per_year)
    global_summary = {
        target: _iqr_outlier_summary(validated[target], iqr_multiplier=iqr_multiplier)
        for target in TARGET_COLUMNS
    }

    within_veg: dict[str, list[dict[str, Any]]] = {t: [] for t in TARGET_COLUMNS}
    for veg, grp in validated.groupby("vegetable_type", sort=True, observed=True):
        for target in TARGET_COLUMNS:
            info = _iqr_outlier_summary(grp[target], iqr_multiplier=iqr_multiplier)
            within_veg[target].append(
                {
                    "vegetable_type": str(veg),
                    **info,
                    "max_observed": (
                        round(float(grp[target].max()), 4)
                        if grp[target].notna().any()
                        else None
                    ),
                }
            )

    return {
        "method": f"Tukey IQR ({iqr_multiplier} * IQR)",
        "observations_removed": 0,
        "note": "Outliers are flagged diagnostically only and retained intact.",
        "global": global_summary,
        "within_vegetable": within_veg,
    }


def _compute_shared_histogram_bins(
    retail_vals: pd.Series,
    farmer_vals: pd.Series,
    num_bins: int = 40,
) -> np.ndarray:
    """Compute common histogram bin edges spanning both retail and farmer prices."""
    combined = pd.concat([retail_vals.dropna(), farmer_vals.dropna()], ignore_index=True)
    if combined.empty:
        return np.linspace(0.0, 1.0, num_bins + 1)
    lo = float(combined.min())
    hi = float(combined.max())
    if lo == hi:
        return np.array([lo - 0.5, hi + 0.5], dtype=float)
    return np.linspace(lo, hi, num_bins + 1)


def _save_price_distribution_figure(
    df: pd.DataFrame,
    output_path: Path,
    dpi: int = DEFAULT_FIGURE_DPI,
) -> Path:
    """Save 2-panel price distribution figure (shared-bin histograms + vegetable boxplots)."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), constrained_layout=True)

    farmer_vals = df["mean_farmer_price"].dropna()
    retail_vals = df["retail_price"].dropna()

    ax_hist = axes[0]
    shared_bins = _compute_shared_histogram_bins(retail_vals, farmer_vals, num_bins=40)
    bin_width = float(shared_bins[1] - shared_bins[0])
    if len(retail_vals) > 0:
        ax_hist.hist(
            retail_vals,
            bins=shared_bins,
            alpha=0.55,
            color="#1f77b4",
            label=f"Retail Price (n={len(retail_vals):,}, median={retail_vals.median():.1f})",
        )
    if len(farmer_vals) > 0:
        ax_hist.hist(
            farmer_vals,
            bins=shared_bins,
            alpha=0.60,
            color="#ff7f0e",
            label=f"Farmer Price (n={len(farmer_vals):,}, median={farmer_vals.median():.1f})",
        )
    ax_hist.set_title(
        f"Overall Farmer vs. Retail Price Distributions (Shared Bin Width = {bin_width:.1f} LKR)"
    )
    ax_hist.set_xlabel("Price (LKR / kg)")
    ax_hist.set_ylabel("Observation Count")
    ax_hist.grid(axis="y", alpha=0.3)
    if ax_hist.get_legend_handles_labels()[0]:
        ax_hist.legend(loc="upper right", frameon=True)

    ax_box = axes[1]
    med_order = (
        df.groupby("vegetable_type", observed=True)["retail_price"]
        .median()
        .sort_values(ascending=True)
        .index.tolist()
    )
    box_data = [
        df.loc[df["vegetable_type"] == veg, "retail_price"].dropna().to_numpy()
        for veg in med_order
    ]
    ax_box.boxplot(
        box_data,
        orientation="horizontal",
        tick_labels=[str(v) for v in med_order],
        flierprops={"marker": "o", "markersize": 2.5, "alpha": 0.35},
    )
    ax_box.set_title("Retail Price Distribution by Vegetable (Ordered by Median)")
    ax_box.set_xlabel("Retail Price (LKR / kg)")
    ax_box.set_ylabel("Vegetable Type")
    ax_box.grid(axis="x", alpha=0.3)

    fig.suptitle(
        "AgriPrice-UQ — Price Distributions Across Sri Lankan Markets",
        fontsize=13,
        fontweight="bold",
    )
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)
    return output_path


def _save_price_trends_figure(
    df: pd.DataFrame,
    trends: dict[str, Any],
    output_path: Path,
    dpi: int = DEFAULT_FIGURE_DPI,
) -> Path:
    """Save 2-panel price trends figure (weekly aggregate series + yearly by vegetable)."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), constrained_layout=True)

    weekly_df = trends["weekly_trends_df"].copy()
    ax_week = axes[0]
    if "week_start_date" in weekly_df.columns:
        x_vals = pd.to_datetime(weekly_df["week_start_date"])
        x_label = "Date (ISO Week-Start Proxy)"
        use_date_axis = True
    else:
        x_vals = np.arange(len(weekly_df))
        x_label = "Sequential Weekly Period"
        use_date_axis = False

    ax_week.plot(
        x_vals,
        weekly_df["retail_mean"],
        color="#1f77b4",
        linewidth=1.5,
        label="Mean Retail Price",
    )
    ax_week.plot(
        x_vals,
        weekly_df["retail_median"],
        color="#1f77b4",
        linewidth=1.1,
        linestyle="--",
        alpha=0.8,
        label="Median Retail Price",
    )
    if weekly_df["farmer_mean"].notna().any():
        ax_week.plot(
            x_vals,
            weekly_df["farmer_mean"],
            color="#ff7f0e",
            linewidth=1.5,
            label="Mean Farmer Price (Observed)",
        )
    if use_date_axis:
        ax_week.xaxis.set_major_locator(mdates.YearLocator())
        ax_week.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax_week.set_title(
        "Aggregate Weekly Price Trajectory (Pooled Across Markets & Vegetables)"
    )
    ax_week.set_xlabel(x_label)
    ax_week.set_ylabel("Price (LKR / kg)")
    ax_week.grid(True, alpha=0.3)
    ax_week.legend(loc="upper left", frameon=True)

    ax_veg = axes[1]
    veg_yr_df = trends["vegetable_yearly_df"]
    top_vegs = (
        df.groupby("vegetable_type", observed=True)["retail_price"]
        .mean()
        .sort_values(ascending=False)
        .head(6)
        .index.tolist()
    )
    for veg in top_vegs:
        sub = veg_yr_df.loc[veg_yr_df["vegetable_type"] == veg].sort_values("year")
        ax_veg.plot(
            sub["year"],
            sub["retail_mean"],
            marker="o",
            linewidth=1.6,
            label=str(veg),
        )
    ax_veg.set_title("Yearly Mean Retail Price — Top 6 Vegetables by Mean Price")
    ax_veg.set_xlabel("Year")
    ax_veg.set_ylabel("Mean Retail Price (LKR / kg)")
    ax_veg.set_xticks(sorted(veg_yr_df["year"].unique().tolist()))
    ax_veg.grid(True, alpha=0.3)
    ax_veg.legend(loc="upper left", fontsize=8.5, frameon=True)

    fig.suptitle(
        "AgriPrice-UQ — Temporal Price Trends (2013–2019)\n"
        "Note: Weekly aggregates pool heterogeneous commodities/markets; farmer means reflect observed non-null rows only.",
        fontsize=11.5,
        fontweight="bold",
    )
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)
    return output_path


def _save_volatility_figure(
    volatility: dict[str, Any],
    output_path: Path,
    dpi: int = DEFAULT_FIGURE_DPI,
) -> Path:
    """Save 2-panel volatility figure (within-series temporal CV + weekly rolling std)."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), constrained_layout=True)

    veg_vol = pd.DataFrame(volatility["by_vegetable"]).sort_values(
        "retail_within_series_mean_cv_pct", ascending=True, na_position="first"
    )
    ax_cv = axes[0]
    y_pos = np.arange(len(veg_vol))
    bar_h = 0.38
    retail_cvs = (
        pd.to_numeric(veg_vol["retail_within_series_mean_cv_pct"], errors="coerce")
        .fillna(0.0)
        .to_numpy()
    )
    farmer_cvs = (
        pd.to_numeric(veg_vol["farmer_within_series_mean_cv_pct"], errors="coerce")
        .fillna(0.0)
        .to_numpy()
    )
    ax_cv.barh(
        y_pos - bar_h / 2,
        retail_cvs,
        height=bar_h,
        color="#1f77b4",
        label="Retail Mean Within-Series CV (%)",
    )
    ax_cv.barh(
        y_pos + bar_h / 2,
        farmer_cvs,
        height=bar_h,
        color="#ff7f0e",
        label="Farmer Mean Within-Series CV (%)",
    )
    ax_cv.set_yticks(y_pos)
    ax_cv.set_yticklabels(veg_vol["vegetable_type"].tolist())
    ax_cv.set_title("Mean Within-Series Temporal CV (%) by Vegetable")
    ax_cv.set_xlabel("Mean Within-Series Temporal CV (%)")
    ax_cv.set_ylabel("Vegetable Type")
    ax_cv.grid(axis="x", alpha=0.3)
    ax_cv.legend(loc="lower right", frameon=True)

    ax_roll = axes[1]
    roll_df = volatility["weekly_rolling_df"].copy()
    window = volatility["rolling_window_weeks"]
    if "week_start_date" in roll_df.columns:
        x_vals = pd.to_datetime(roll_df["week_start_date"])
        x_label = "Date (ISO Week-Start Proxy)"
        use_date_axis = True
    else:
        x_vals = np.arange(len(roll_df))
        x_label = "Sequential Weekly Period"
        use_date_axis = False

    max_roll_y = 0.0
    if roll_df["retail_mean_rolling_std"].notna().any():
        max_roll_y = max(max_roll_y, float(roll_df["retail_mean_rolling_std"].max()))
        ax_roll.plot(
            x_vals,
            roll_df["retail_mean_rolling_std"],
            color="#1f77b4",
            linewidth=1.5,
            label=f"Retail {window}-Week Rolling Std",
        )
    if roll_df["farmer_mean_rolling_std"].notna().any():
        max_roll_y = max(max_roll_y, float(roll_df["farmer_mean_rolling_std"].max()))
        ax_roll.plot(
            x_vals,
            roll_df["farmer_mean_rolling_std"],
            color="#ff7f0e",
            linewidth=1.5,
            label=f"Farmer {window}-Week Rolling Std",
        )
    if max_roll_y > 0.0:
        ax_roll.set_ylim(top=max_roll_y * 1.18)
    if use_date_axis:
        ax_roll.xaxis.set_major_locator(mdates.YearLocator())
        ax_roll.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax_roll.set_title(f"Mean {window}-Week Within-Series Rolling Volatility Over Time")
    ax_roll.set_xlabel(x_label)
    ax_roll.set_ylabel("Rolling Std Dev (LKR / kg)")
    ax_roll.grid(True, alpha=0.3)
    if ax_roll.get_legend_handles_labels()[0]:
        ax_roll.legend(loc="upper left", frameon=True)

    fig.suptitle(
        "AgriPrice-UQ — Within-Series Temporal Price Volatility",
        fontsize=13,
        fontweight="bold",
    )
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)
    return output_path


def render_eda_summary_markdown(report: dict[str, Any]) -> str:
    """Render an academic Markdown EDA summary strictly from measured findings."""
    src = report["source"]
    dims = report["dataset_dimensions"]
    desc = report["descriptive_statistics"]["overall"]
    trends = report["price_trends"]["yearly_trends"]
    season = report["seasonality"]
    vol = report["volatility"]
    rel = report["farmer_retail_relationships"]
    outliers = report["outliers"]

    f_ov = desc["mean_farmer_price"]
    r_ov = desc["retail_price"]
    gt = rel["farmer_exceeds_retail"]

    lines = [
        "# Exploratory Data Analysis (EDA) Summary — AgriPrice-UQ",
        "",
        "## 1. Execution & Source Provenance",
        "",
        f"- **EDA Version:** `{report['eda_version']}`",
        f"- **Generated (UTC):** `{report['generated_at_utc']}`",
        f"- **Input Dataset:** `{src.get('filename') or 'in-memory DataFrame'}`",
        f"- **SHA-256 Checksum:** `{src.get('sha256') or 'unavailable'}`",
        f"- **Source Modified:** `False` (read-only analysis; zero values imputed or deleted)",
        f"- **Dimensions:** `{dims['num_rows']:,}` rows × `{dims['num_columns']}` columns",
        "",
        "## 2. Overall Price Distributions (LKR / kg)",
        "",
        "| Target Variable | Observed | Missing | Mean | Std | CV (%) | Min | Q25 | Median | Q75 | Max | Skewness |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        (
            f"| `mean_farmer_price` | {f_ov['count']:,} | {f_ov['missing_count']:,} | "
            f"{f_ov['mean']} | {f_ov['std']} | {f_ov['cv_pct']} | {f_ov['min']} | "
            f"{f_ov['q25']} | {f_ov['median']} | {f_ov['q75']} | {f_ov['max']} | {f_ov['skewness']} |"
        ),
        (
            f"| `retail_price` | {r_ov['count']:,} | {r_ov['missing_count']:,} | "
            f"{r_ov['mean']} | {r_ov['std']} | {r_ov['cv_pct']} | {r_ov['min']} | "
            f"{r_ov['q25']} | {r_ov['median']} | {r_ov['q75']} | {r_ov['max']} | {r_ov['skewness']} |"
        ),
        "",
        "## 3. Yearly Price Trends",
        "",
        "| Year | Farmer Mean | Farmer Median | Retail Mean | Retail Median | Retail YoY (%) |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for yr in trends:
        yoy = yr.get("retail_mean_yoy_pct")
        yoy_str = f"{yoy:+.2f}%" if yoy is not None and not pd.isna(yoy) else "—"
        lines.append(
            f"| {yr['year']} | {yr['farmer_mean']} | {yr['farmer_median']} | "
            f"{yr['retail_mean']} | {yr['retail_median']} | {yoy_str} |"
        )
    lines.extend(
        [
            "",
            f"> **Aggregate Trend Caveat:** {report['price_trends']['aggregate_trend_note']}",
        ]
    )

    lines.extend(["", "## 4. Seasonality & Agricultural Seasons", ""])
    if season["agricultural_season_comparison"]:
        lines.extend(
            [
                "| Season | Rows | Farmer Mean | Farmer Median | Retail Mean | Retail Median |",
                "| --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for s in season["agricultural_season_comparison"]:
            lines.append(
                f"| {s['seasonality']} | {s['row_count']:,} | {s['farmer_mean']} | "
                f"{s['farmer_median']} | {s['retail_mean']} | {s['retail_median']} |"
            )
    lines.append(f"- **Monthly Proxy Note:** {season['monthly_caveat']}")

    lines.extend(
        [
            "",
            f"## 5. Volatility Decomposition (Window = {vol['rolling_window_weeks']} Weeks)",
            "",
            f"- **Methodology:** {vol['decomposition_note']}",
            "",
            "| Vegetable | Retail Within-Series Std | Retail Within-Series CV (%) | Retail 4-Wk Rolling Std | Retail Between-Market Std | Retail Pooled Std | Farmer Within-Series CV (%) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in vol["by_vegetable"]:
        lines.append(
            f"| {row['vegetable_type']} | {row['retail_within_series_mean_std']} | "
            f"{row['retail_within_series_mean_cv_pct']} | {row['retail_mean_rolling_std']} | "
            f"{row['retail_between_market_std']} | {row['retail_pooled_std']} | "
            f"{row['farmer_within_series_mean_cv_pct']} |"
        )

    spread = rel["spread_statistics"]
    ratio = rel["ratio_statistics"]
    corr = rel["overall_correlation"]
    lines.extend(
        [
            "",
            "## 6. Farmer–Retail Price Relationships",
            "",
            f"- **Paired Observed Rows:** `{rel['paired_observations_count']:,}` (`{rel['unpaired_missing_farmer_count']:,}` rows excluded from pair calculations due to missing `mean_farmer_price`).",
            f"- **Retail − Farmer Spread (LKR/kg):** mean `{spread['mean']}`, median `{spread['median']}`, min `{spread['min']}`, max `{spread['max']}`.",
            f"- **Retail / Farmer Ratio:** mean `{ratio['mean']}`, median `{ratio['median']}`, min `{ratio['min']}`, max `{ratio['max']}` (invalid non-positive farmer prices: `{rel['invalid_ratio_non_positive_farmer_count']}`).",
            f"- **Overall Association:** Pearson `r = {corr['pearson_r']}`, Spearman `rho = {corr['spearman_rho']}` ({corr['causality_note']}).",
            f"- **Farmer Price > Retail Price Anomaly:** `{gt['count']}` rows (`{gt['percentage_of_paired']}%` of paired observations), retained without modification for domain investigation.",
            "",
            "## 7. Outlier Investigation (Tukey IQR — Diagnostic Only)",
            "",
            f"- **Method:** `{outliers['method']}` — {outliers['note']}",
            (
                f"- **Global `retail_price` outliers:** `{outliers['global']['retail_price']['outlier_count']:,}` "
                f"(`{outliers['global']['retail_price']['outlier_percentage']}%`, upper fence `{outliers['global']['retail_price']['upper_fence']}` LKR/kg)."
            ),
            (
                f"- **Global `mean_farmer_price` outliers:** `{outliers['global']['mean_farmer_price']['outlier_count']:,}` "
                f"(`{outliers['global']['mean_farmer_price']['outlier_percentage']}%`, upper fence `{outliers['global']['mean_farmer_price']['upper_fence']}` LKR/kg)."
            ),
            "",
            "## 8. Limitations & Analytical Caveats",
            "",
            "- Cross-vegetable global IQR flags reflect genuine commodity price-level differences (e.g., green chillies vs. pumpkin) as well as extreme shocks; within-vegetable IQR diagnostics are therefore reported alongside global counts.",
            "- Aggregate weekly means mask market-specific and missing-farmer-price heterogeneity (e.g., `Anuradhapura` and `Thambuththegama` have zero observed `mean_farmer_price` for `TOMATOES`).",
            "- Statistical associations and descriptive volatility measures in this report do not establish causality, regime boundaries, or forecasting model suitability.",
        ]
    )

    return "\n".join(lines) + "\n"


def analyze_eda_dataframe(
    df: pd.DataFrame,
    source_name: str | None = None,
    source_sha256: str | None = None,
    rolling_window: int = DEFAULT_ROLLING_WINDOW,
    iqr_multiplier: float = DEFAULT_IQR_MULTIPLIER,
    weeks_per_year: int = DEFAULT_WEEKS_PER_YEAR,
) -> tuple[dict[str, Any], pd.DataFrame, dict[str, Any], dict[str, Any]]:
    """Run all EDA computations on a validated DataFrame."""
    stats_df, desc_summary = compute_descriptive_statistics(
        df, weeks_per_year=weeks_per_year
    )
    trends = compute_price_trends(df, weeks_per_year=weeks_per_year)
    seasonality = compute_seasonality_analysis(df, weeks_per_year=weeks_per_year)
    volatility = compute_volatility_analysis(
        df, rolling_window=rolling_window, weeks_per_year=weeks_per_year
    )
    relationships = compute_farmer_retail_relationships(
        df, weeks_per_year=weeks_per_year
    )
    outliers = detect_price_outliers_iqr(
        df, iqr_multiplier=iqr_multiplier, weeks_per_year=weeks_per_year
    )

    report = _to_json_safe(
        {
            "eda_version": EDA_VERSION,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "source": {
                "filename": source_name,
                "sha256": source_sha256,
            },
            "dataset_dimensions": {
                "num_rows": int(df.shape[0]),
                "num_columns": int(df.shape[1]),
            },
            "descriptive_statistics": desc_summary,
            "price_trends": {
                "yearly_trends": trends["yearly_trends"],
                "weekly_periods_count": int(len(trends["weekly_trends_df"])),
                "aggregate_trend_note": (
                    "Aggregate weekly and yearly trends pool heterogeneous vegetables "
                    "and 14 retail markets; farmer-price aggregates are computed over "
                    "observed non-null observations only (unbalanced across missing series) "
                    "and should not be interpreted as individual series trajectories."
                ),
            },
            "seasonality": seasonality,
            "volatility": {
                "rolling_window_weeks": volatility["rolling_window_weeks"],
                "decomposition_note": volatility["decomposition_note"],
                "by_vegetable": volatility["by_vegetable"],
                "by_market": volatility["by_market"],
            },
            "farmer_retail_relationships": relationships,
            "outliers": outliers,
        }
    )

    return report, stats_df, trends, volatility


def run_eda_pipeline(
    csv_path: Path | str,
    output_dir: Path | str = Path("results") / "eda",
    rolling_window: int = DEFAULT_ROLLING_WINDOW,
    iqr_multiplier: float = DEFAULT_IQR_MULTIPLIER,
    dpi: int = DEFAULT_FIGURE_DPI,
    weeks_per_year: int = DEFAULT_WEEKS_PER_YEAR,
) -> tuple[dict[str, Any], dict[str, Path]]:
    """Load CSV read-only, run EDA, save tables, figures, and Markdown summary."""
    input_path = Path(csv_path)
    df = load_csv_dataset(input_path)
    sha_before = compute_file_sha256(input_path)

    report, stats_df, trends, volatility = analyze_eda_dataframe(
        df=df,
        source_name=input_path.name,
        source_sha256=sha_before,
        rolling_window=rolling_window,
        iqr_multiplier=iqr_multiplier,
        weeks_per_year=weeks_per_year,
    )

    sha_after = compute_file_sha256(input_path)
    if sha_before != sha_after:
        raise InvalidDatasetError("Source CSV checksum changed unexpectedly during EDA.")
    report["source"]["source_unmodified"] = True

    if not isinstance(output_dir, (Path, str)) or not str(output_dir).strip():
        raise InvalidDatasetError("Output directory must be a non-empty string or Path.")
    out_dir = Path(output_dir)
    if out_dir.exists() and not out_dir.is_dir():
        raise InvalidDatasetError(f"Output path is not a directory: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    stats_csv_path = out_dir / "descriptive_statistics.csv"
    dist_png_path = out_dir / "price_distribution.png"
    trends_png_path = out_dir / "price_trends.png"
    vol_png_path = out_dir / "volatility_analysis.png"
    summary_md_path = out_dir / "eda_summary.md"
    eda_json_path = out_dir / "eda_report.json"

    stats_df.to_csv(stats_csv_path, index=False)
    _save_price_distribution_figure(df, dist_png_path, dpi=dpi)
    _save_price_trends_figure(df, trends, trends_png_path, dpi=dpi)
    _save_volatility_figure(volatility, vol_png_path, dpi=dpi)
    summary_md_path.write_text(render_eda_summary_markdown(report), encoding="utf-8")
    with eda_json_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")

    output_paths = {
        "descriptive_statistics_csv": stats_csv_path,
        "price_distribution_png": dist_png_path,
        "price_trends_png": trends_png_path,
        "volatility_analysis_png": vol_png_path,
        "eda_summary_md": summary_md_path,
        "eda_report_json": eda_json_path,
    }
    return report, output_paths


def format_eda_summary(report: dict[str, Any]) -> str:
    """Format a concise console summary of EDA findings."""
    dims = report["dataset_dimensions"]
    desc = report["descriptive_statistics"]["overall"]
    rel = report["farmer_retail_relationships"]
    outliers = report["outliers"]

    f_ov = desc["mean_farmer_price"]
    r_ov = desc["retail_price"]
    corr = rel["overall_correlation"]
    gt = rel["farmer_exceeds_retail"]

    lines = [
        f"AgriPrice-UQ Exploratory Data Analysis v{report.get('eda_version', EDA_VERSION)}",
        f"Source: {report['source'].get('filename') or 'in-memory DataFrame'} ({dims['num_rows']} rows x {dims['num_columns']} cols)",
        (
            f"mean_farmer_price (n={f_ov['count']}, missing={f_ov['missing_count']}): "
            f"mean={f_ov['mean']}, median={f_ov['median']}, std={f_ov['std']}, range=[{f_ov['min']}, {f_ov['max']}]"
        ),
        (
            f"retail_price (n={r_ov['count']}, missing={r_ov['missing_count']}): "
            f"mean={r_ov['mean']}, median={r_ov['median']}, std={r_ov['std']}, range=[{r_ov['min']}, {r_ov['max']}]"
        ),
        (
            f"Farmer-Retail Relationship (paired={rel['paired_observations_count']}): "
            f"mean_spread={rel['spread_statistics']['mean']}, pearson_r={corr['pearson_r']}, "
            f"spearman_rho={corr['spearman_rho']}, farmer>retail={gt['count']} ({gt['percentage_of_paired']}%)"
        ),
        (
            f"IQR Outliers (flagged only): retail={outliers['global']['retail_price']['outlier_count']}, "
            f"farmer={outliers['global']['mean_farmer_price']['outlier_count']}"
        ),
    ]
    return "\n".join(lines)
