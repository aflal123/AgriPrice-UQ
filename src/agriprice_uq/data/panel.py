"""Reusable panel completeness and target availability analysis for AgriPrice-UQ."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from agriprice_uq.data.audit import InvalidDatasetError, load_csv_dataset
from agriprice_uq.data.preprocessing import compute_file_sha256
from agriprice_uq.data.temporal import (
    DEFAULT_WEEKS_PER_YEAR,
    _extract_validated_temporal_frame,
)


PANEL_ANALYSIS_VERSION = "0.1.0"
PANEL_ID_COLUMNS: tuple[str, str] = ("vegetable_type", "retail_market")
TARGET_COLUMNS: tuple[str, str] = ("mean_farmer_price", "retail_price")

ELIGIBILITY_COMPLETE = "complete_target_observations"
ELIGIBILITY_PARTIAL = "partially_missing_target_observations"
ELIGIBILITY_HIGHLY_INCOMPLETE = "highly_incomplete_target_observations"
ELIGIBILITY_COMPLETELY_MISSING = "completely_missing_target_observations"


@dataclass(frozen=True)
class EligibilityThresholds:
    """Configurable diagnostic thresholds for target availability classification."""

    highly_incomplete_missing_pct: float = 50.0

    def __post_init__(self) -> None:
        if not (0.0 < self.highly_incomplete_missing_pct < 100.0):
            raise InvalidDatasetError(
                "highly_incomplete_missing_pct must be strictly between 0 and 100."
            )


def _prepare_validated_panel_frame(
    df: pd.DataFrame,
    weeks_per_year: int = DEFAULT_WEEKS_PER_YEAR,
    required_targets: tuple[str, ...] = TARGET_COLUMNS,
) -> pd.DataFrame:
    """Validate temporal, panel-identifier, and target columns without mutating ``df``."""
    validated = _extract_validated_temporal_frame(df, weeks_per_year=weeks_per_year)

    missing_panel_cols = [col for col in PANEL_ID_COLUMNS if col not in validated.columns]
    if missing_panel_cols:
        raise InvalidDatasetError(
            f"Missing required panel identifier columns: {missing_panel_cols}"
        )

    missing_target_cols = [col for col in required_targets if col not in validated.columns]
    if missing_target_cols:
        raise InvalidDatasetError(
            f"Missing required target columns: {missing_target_cols}"
        )

    for col in PANEL_ID_COLUMNS:
        series = validated[col]
        if series.isna().any():
            raise InvalidDatasetError(
                f"Panel identifier column '{col}' contains missing values."
            )
        cleaned = series.astype(str).str.strip().str.replace(r"\s+", " ", regex=True)
        if (cleaned == "").any():
            raise InvalidDatasetError(
                f"Panel identifier column '{col}' contains empty/whitespace-only values."
            )
        validated[col] = cleaned.astype("string")

    for target_col in required_targets:
        try:
            numeric = pd.to_numeric(validated[target_col], errors="raise")
        except (TypeError, ValueError) as exc:
            raise InvalidDatasetError(
                f"Target column '{target_col}' contains non-numeric values: {exc}"
            ) from exc
        non_null = numeric.dropna()
        if not np.all(np.isfinite(non_null)):
            raise InvalidDatasetError(
                f"Target column '{target_col}' contains non-finite values (+/-inf)."
            )
        validated[target_col] = numeric.astype("float64")

    return validated


def _resolve_expected_year_bounds(
    validated: pd.DataFrame,
    expected_start_year: int | None,
    expected_end_year: int | None,
) -> tuple[int, int]:
    """Resolve expected start and end years and validate against observed years."""
    observed_min_year = int(validated["year"].min())
    observed_max_year = int(validated["year"].max())
    base_year = observed_min_year if expected_start_year is None else int(expected_start_year)
    end_year = observed_max_year if expected_end_year is None else int(expected_end_year)
    if base_year > end_year:
        raise InvalidDatasetError(
            f"expected_start_year ({base_year}) cannot exceed expected_end_year ({end_year})."
        )
    if observed_min_year < base_year or observed_max_year > end_year:
        raise InvalidDatasetError(
            f"Observed years [{observed_min_year}, {observed_max_year}] fall outside "
            f"expected range [{base_year}, {end_year}]."
        )
    return base_year, end_year


def _longest_consecutive_true_run(mask: pd.Series) -> int:
    """Compute the longest consecutive True run in a boolean Series."""
    longest = 0
    current = 0
    for flag in mask.to_numpy(dtype=bool):
        if flag:
            current += 1
            if current > longest:
                longest = current
        else:
            current = 0
    return longest


def classify_series_eligibility(
    available_observations: int,
    missing_observations: int,
    missing_percentage: float,
    thresholds: EligibilityThresholds = EligibilityThresholds(),
) -> str:
    """Assign a diagnostic availability category to a single series for one target."""
    if available_observations == 0:
        return ELIGIBILITY_COMPLETELY_MISSING
    if missing_observations == 0:
        return ELIGIBILITY_COMPLETE
    if missing_percentage >= thresholds.highly_incomplete_missing_pct:
        return ELIGIBILITY_HIGHLY_INCOMPLETE
    return ELIGIBILITY_PARTIAL


def analyze_panel_structure(
    df: pd.DataFrame,
    weeks_per_year: int = DEFAULT_WEEKS_PER_YEAR,
    expected_start_year: int | None = None,
    expected_end_year: int | None = None,
) -> dict[str, Any]:
    """Analyze overall panel dimensions, series counts, and duplicate panel keys."""
    validated = _prepare_validated_panel_frame(df, weeks_per_year=weeks_per_year)
    base_year, end_year = _resolve_expected_year_bounds(
        validated, expected_start_year, expected_end_year
    )

    vegetables = sorted(validated["vegetable_type"].astype(str).unique().tolist())
    markets = sorted(validated["retail_market"].astype(str).unique().tolist())

    series_counts = (
        validated.groupby(["vegetable_type", "retail_market"], observed=True)
        .size()
        .astype(int)
    )
    observed_pairs = {
        (str(veg), str(mkt)) for veg, mkt in series_counts.index.tolist()
    }
    theoretical_pairs = [(veg, mkt) for veg in vegetables for mkt in markets]
    unobserved_pairs = [
        {"vegetable_type": veg, "retail_market": mkt}
        for veg, mkt in theoretical_pairs
        if (veg, mkt) not in observed_pairs
    ]

    expected_weekly_periods = int((end_year - base_year + 1) * weeks_per_year)
    observed_weekly_periods = int(validated["year_week"].nunique())

    dup_mask = validated.duplicated(
        subset=["year_week", "retail_market", "vegetable_type"], keep="first"
    )
    dup_count = int(dup_mask.sum())
    sample_dups = (
        validated.loc[dup_mask, ["year_week", "retail_market", "vegetable_type"]]
        .head(10)
        .to_dict(orient="records")
    )

    return {
        "num_unique_vegetables": len(vegetables),
        "vegetables": vegetables,
        "num_unique_markets": len(markets),
        "markets": markets,
        "observed_series_count": int(len(series_counts)),
        "theoretical_cartesian_combinations": len(theoretical_pairs),
        "unobserved_cartesian_combinations_count": len(unobserved_pairs),
        "unobserved_cartesian_combinations": unobserved_pairs,
        "observations_per_series": {
            "min": int(series_counts.min()),
            "max": int(series_counts.max()),
            "mean": round(float(series_counts.mean()), 4),
            "median": round(float(series_counts.median()), 4),
        },
        "expected_weekly_periods": expected_weekly_periods,
        "observed_weekly_periods": observed_weekly_periods,
        "duplicate_panel_keys": {
            "key_columns": ["year_week", "retail_market", "vegetable_type"],
            "duplicate_count": dup_count,
            "duplicate_percentage": round((dup_count / len(validated)) * 100.0, 4),
            "sample_duplicates": sample_dups,
        },
    }


def analyze_panel_completeness(
    df: pd.DataFrame,
    weeks_per_year: int = DEFAULT_WEEKS_PER_YEAR,
    expected_start_year: int | None = None,
    expected_end_year: int | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute structural panel completeness metrics for each observed series."""
    validated = _prepare_validated_panel_frame(df, weeks_per_year=weeks_per_year)
    base_year, end_year = _resolve_expected_year_bounds(
        validated, expected_start_year, expected_end_year
    )
    expected_weekly_observations = int((end_year - base_year + 1) * weeks_per_year)

    validated = validated.assign(
        _seq_idx=(
            (validated["year"] - base_year) * weeks_per_year
            + (validated["week_number"] - 1)
        ).astype("int64")
    )

    rows: list[dict[str, Any]] = []
    grouped = validated.groupby(
        ["vegetable_type", "retail_market"], sort=True, observed=True
    )

    for (veg, mkt), grp in grouped:
        grp_sorted = grp.sort_values(["year", "week_number"], kind="mergesort")
        total_obs = int(len(grp_sorted))
        unique_seq = grp_sorted["_seq_idx"].drop_duplicates().to_numpy(dtype=np.int64)
        observed_unique = int(len(unique_seq))
        duplicate_periods = int(total_obs - observed_unique)
        missing_periods = int(expected_weekly_observations - observed_unique)
        coverage_pct = round((observed_unique / expected_weekly_observations) * 100.0, 4)

        obs_min_idx = int(unique_seq[0])
        obs_max_idx = int(unique_seq[-1])
        expected_span = int(obs_max_idx - obs_min_idx + 1)
        missing_internal_periods = int(expected_span - observed_unique)
        is_observed_continuous = missing_internal_periods == 0
        is_full_sequence_continuous = (
            missing_periods == 0 and duplicate_periods == 0 and is_observed_continuous
        )

        rows.append(
            {
                "vegetable_type": str(veg),
                "retail_market": str(mkt),
                "total_observations": total_obs,
                "expected_weekly_observations": expected_weekly_observations,
                "observed_weekly_observations": observed_unique,
                "missing_weekly_periods": missing_periods,
                "missing_internal_periods": missing_internal_periods,
                "duplicate_periods": duplicate_periods,
                "panel_coverage_percentage": coverage_pct,
                "first_observed_period": str(grp_sorted["year_week"].iloc[0]),
                "last_observed_period": str(grp_sorted["year_week"].iloc[-1]),
                "is_observed_sequence_continuous": is_observed_continuous,
                "is_sequence_continuous": is_full_sequence_continuous,
            }
        )

    summary_df = pd.DataFrame(rows)
    incomplete_series = summary_df.loc[
        (summary_df["missing_weekly_periods"] > 0) | (summary_df["duplicate_periods"] > 0),
        [
            "vegetable_type",
            "retail_market",
            "total_observations",
            "expected_weekly_observations",
            "observed_weekly_observations",
            "missing_weekly_periods",
            "duplicate_periods",
            "panel_coverage_percentage",
            "is_sequence_continuous",
        ],
    ].to_dict(orient="records")

    completeness_summary = {
        "total_series": int(len(summary_df)),
        "expected_weekly_observations_per_series": expected_weekly_observations,
        "fully_complete_continuous_series_count": int(
            summary_df["is_sequence_continuous"].sum()
        ),
        "series_with_missing_periods_count": int(
            (summary_df["missing_weekly_periods"] > 0).sum()
        ),
        "series_with_duplicate_periods_count": int(
            (summary_df["duplicate_periods"] > 0).sum()
        ),
        "coverage_percentage_stats": {
            "min": round(float(summary_df["panel_coverage_percentage"].min()), 4),
            "max": round(float(summary_df["panel_coverage_percentage"].max()), 4),
            "mean": round(float(summary_df["panel_coverage_percentage"].mean()), 4),
            "median": round(float(summary_df["panel_coverage_percentage"].median()), 4),
        },
        "incomplete_or_duplicated_series": incomplete_series,
    }
    return summary_df, completeness_summary


def analyze_target_availability(
    df: pd.DataFrame,
    target_column: str,
    thresholds: EligibilityThresholds = EligibilityThresholds(),
    weeks_per_year: int = DEFAULT_WEEKS_PER_YEAR,
    expected_start_year: int | None = None,
    expected_end_year: int | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Analyze series-level and aggregate availability for a single price target."""
    if target_column not in df.columns:
        raise InvalidDatasetError(f"Target column '{target_column}' not found.")

    validated = _prepare_validated_panel_frame(
        df, weeks_per_year=weeks_per_year, required_targets=(target_column,)
    )
    base_year, end_year = _resolve_expected_year_bounds(
        validated, expected_start_year, expected_end_year
    )
    validated = validated.assign(
        _seq_idx=(
            (validated["year"] - base_year) * weeks_per_year
            + (validated["week_number"] - 1)
        ).astype("int64")
    )

    series_rows: list[dict[str, Any]] = []
    grouped = validated.groupby(
        ["vegetable_type", "retail_market"], sort=True, observed=True
    )

    for (veg, mkt), grp in grouped:
        grp_sorted = grp.sort_values(["year", "week_number"], kind="mergesort")
        total_obs = int(len(grp_sorted))
        unique_seq = grp_sorted["_seq_idx"].drop_duplicates().to_numpy(dtype=np.int64)
        observed_unique = int(len(unique_seq))
        duplicate_periods = int(total_obs - observed_unique)
        missing_internal_periods = int((unique_seq[-1] - unique_seq[0] + 1) - observed_unique)

        is_missing_mask = grp_sorted[target_column].isna()
        missing_obs = int(is_missing_mask.sum())
        available_obs = int(total_obs - missing_obs)
        missing_pct = round((missing_obs / total_obs) * 100.0, 4)
        availability_pct = round(100.0 - missing_pct, 4)

        observed_rows = grp_sorted.loc[~is_missing_mask]
        first_obs_period = (
            str(observed_rows["year_week"].iloc[0]) if available_obs > 0 else None
        )
        last_obs_period = (
            str(observed_rows["year_week"].iloc[-1]) if available_obs > 0 else None
        )

        # Longest consecutive missing target run is reliably measurable only when
        # the observed sequential timeline has no duplicates and no internal gaps.
        measurable = duplicate_periods == 0 and missing_internal_periods == 0
        longest_missing_run: int | None = (
            _longest_consecutive_true_run(is_missing_mask) if measurable else None
        )

        is_completely_missing = available_obs == 0
        is_partially_observed = 0 < available_obs < total_obs
        eligibility = classify_series_eligibility(
            available_observations=available_obs,
            missing_observations=missing_obs,
            missing_percentage=missing_pct,
            thresholds=thresholds,
        )

        series_rows.append(
            {
                "vegetable_type": str(veg),
                "retail_market": str(mkt),
                "total_observations": total_obs,
                "available_observations": available_obs,
                "missing_observations": missing_obs,
                "missing_percentage": missing_pct,
                "availability_percentage": availability_pct,
                "first_observed_period": first_obs_period,
                "last_observed_period": last_obs_period,
                "longest_consecutive_missing_observations": longest_missing_run,
                "longest_missing_measurable": measurable,
                "is_completely_missing": is_completely_missing,
                "is_partially_observed": is_partially_observed,
                "eligibility_category": eligibility,
            }
        )

    target_df = (
        pd.DataFrame(series_rows)
        .sort_values(
            ["missing_observations", "vegetable_type", "retail_market"],
            ascending=[False, True, True],
            kind="mergesort",
        )
        .reset_index(drop=True)
    )
    target_df["longest_consecutive_missing_observations"] = target_df[
        "longest_consecutive_missing_observations"
    ].astype("Int64")

    total_rows = int(len(validated))
    total_missing = int(validated[target_column].isna().sum())
    total_available = int(total_rows - total_missing)

    def _missing_breakdown(col: str) -> dict[str, int]:
        if total_missing == 0:
            return {}
        counts = validated.loc[validated[target_column].isna(), col].astype(str).value_counts()
        return {str(k): int(v) for k, v in counts.items()}

    category_counts = {
        cat: int((target_df["eligibility_category"] == cat).sum())
        for cat in (
            ELIGIBILITY_COMPLETE,
            ELIGIBILITY_PARTIAL,
            ELIGIBILITY_HIGHLY_INCOMPLETE,
            ELIGIBILITY_COMPLETELY_MISSING,
        )
    }

    completely_missing_records = target_df.loc[
        target_df["is_completely_missing"],
        ["vegetable_type", "retail_market", "total_observations", "missing_observations"],
    ].to_dict(orient="records")

    highly_incomplete_records = target_df.loc[
        target_df["eligibility_category"] == ELIGIBILITY_HIGHLY_INCOMPLETE,
        [
            "vegetable_type",
            "retail_market",
            "total_observations",
            "available_observations",
            "missing_observations",
            "missing_percentage",
            "first_observed_period",
            "last_observed_period",
            "longest_consecutive_missing_observations",
        ],
    ].to_dict(orient="records")

    partially_missing_records = target_df.loc[
        target_df["eligibility_category"] == ELIGIBILITY_PARTIAL,
        [
            "vegetable_type",
            "retail_market",
            "total_observations",
            "available_observations",
            "missing_observations",
            "missing_percentage",
            "longest_consecutive_missing_observations",
        ],
    ].to_dict(orient="records")

    summary = {
        "target_column": target_column,
        "total_observations": total_rows,
        "available_observations": total_available,
        "missing_observations": total_missing,
        "missing_percentage": round((total_missing / total_rows) * 100.0, 4),
        "availability_percentage": round((total_available / total_rows) * 100.0, 4),
        "series_counts_by_eligibility": category_counts,
        "missing_by_vegetable_type": _missing_breakdown("vegetable_type"),
        "missing_by_retail_market": _missing_breakdown("retail_market"),
        "missing_by_year": _missing_breakdown("year"),
        "completely_missing_series": completely_missing_records,
        "highly_incomplete_series": highly_incomplete_records,
        "partially_missing_series": partially_missing_records,
    }
    return target_df, summary


def _build_joint_eligibility_assessment(
    completeness_df: pd.DataFrame,
    farmer_df: pd.DataFrame,
    retail_df: pd.DataFrame,
    thresholds: EligibilityThresholds,
) -> dict[str, Any]:
    """Combine structural panel completeness with separate farmer/retail availability."""
    merged = (
        completeness_df[
            [
                "vegetable_type",
                "retail_market",
                "missing_weekly_periods",
                "duplicate_periods",
                "is_sequence_continuous",
            ]
        ]
        .merge(
            farmer_df[
                [
                    "vegetable_type",
                    "retail_market",
                    "missing_observations",
                    "missing_percentage",
                    "eligibility_category",
                ]
            ].rename(
                columns={
                    "missing_observations": "farmer_missing_observations",
                    "missing_percentage": "farmer_missing_percentage",
                    "eligibility_category": "farmer_eligibility",
                }
            ),
            on=["vegetable_type", "retail_market"],
        )
        .merge(
            retail_df[
                [
                    "vegetable_type",
                    "retail_market",
                    "missing_observations",
                    "missing_percentage",
                    "eligibility_category",
                ]
            ].rename(
                columns={
                    "missing_observations": "retail_missing_observations",
                    "missing_percentage": "retail_missing_percentage",
                    "eligibility_category": "retail_eligibility",
                }
            ),
            on=["vegetable_type", "retail_market"],
        )
    )

    both_complete_continuous = int(
        (
            merged["is_sequence_continuous"]
            & (merged["farmer_eligibility"] == ELIGIBILITY_COMPLETE)
            & (merged["retail_eligibility"] == ELIGIBILITY_COMPLETE)
        ).sum()
    )

    return {
        "diagnostic_only": True,
        "thresholds": {
            "complete_missing_pct": 0.0,
            "partial_missing_pct_range": f"(0.0, {thresholds.highly_incomplete_missing_pct})",
            "highly_incomplete_missing_pct_range": f"[{thresholds.highly_incomplete_missing_pct}, 100.0)",
            "completely_missing_pct": 100.0,
        },
        "mean_farmer_price_series_counts": {
            cat: int((merged["farmer_eligibility"] == cat).sum())
            for cat in (
                ELIGIBILITY_COMPLETE,
                ELIGIBILITY_PARTIAL,
                ELIGIBILITY_HIGHLY_INCOMPLETE,
                ELIGIBILITY_COMPLETELY_MISSING,
            )
        },
        "retail_price_series_counts": {
            cat: int((merged["retail_eligibility"] == cat).sum())
            for cat in (
                ELIGIBILITY_COMPLETE,
                ELIGIBILITY_PARTIAL,
                ELIGIBILITY_HIGHLY_INCOMPLETE,
                ELIGIBILITY_COMPLETELY_MISSING,
            )
        },
        "structurally_continuous_and_both_targets_complete_count": both_complete_continuous,
        "note": (
            "Classifications are strictly diagnostic indicators of observed target and "
            "panel availability. They do not automatically exclude any series or "
            "establish suitability for forecasting without stationarity, regime, and "
            "error evaluation."
        ),
    }


def _to_json_safe(obj: Any) -> Any:
    """Recursively replace NaN/numpy scalars with standard JSON-safe Python values."""
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_json_safe(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return None if (np.isnan(val) or np.isinf(val)) else val
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if pd.isna(obj):
        return None
    return obj


def analyze_panel_dataframe(
    df: pd.DataFrame,
    source_name: str | None = None,
    source_sha256: str | None = None,
    thresholds: EligibilityThresholds = EligibilityThresholds(),
    weeks_per_year: int = DEFAULT_WEEKS_PER_YEAR,
    expected_start_year: int | None = None,
    expected_end_year: int | None = None,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run complete panel structure, completeness, and target availability analysis."""
    structure = analyze_panel_structure(
        df,
        weeks_per_year=weeks_per_year,
        expected_start_year=expected_start_year,
        expected_end_year=expected_end_year,
    )
    panel_df, completeness = analyze_panel_completeness(
        df,
        weeks_per_year=weeks_per_year,
        expected_start_year=expected_start_year,
        expected_end_year=expected_end_year,
    )
    farmer_df, farmer_summary = analyze_target_availability(
        df,
        target_column="mean_farmer_price",
        thresholds=thresholds,
        weeks_per_year=weeks_per_year,
        expected_start_year=expected_start_year,
        expected_end_year=expected_end_year,
    )
    retail_df, retail_summary = analyze_target_availability(
        df,
        target_column="retail_price",
        thresholds=thresholds,
        weeks_per_year=weeks_per_year,
        expected_start_year=expected_start_year,
        expected_end_year=expected_end_year,
    )

    eligibility = _build_joint_eligibility_assessment(
        completeness_df=panel_df,
        farmer_df=farmer_df,
        retail_df=retail_df,
        thresholds=thresholds,
    )

    report = _to_json_safe(
        {
            "panel_analysis_version": PANEL_ANALYSIS_VERSION,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "source": {
                "filename": source_name,
                "sha256": source_sha256,
            },
            "dataset_dimensions": {
                "num_rows": int(df.shape[0]),
                "num_columns": int(df.shape[1]),
            },
            "panel_dimensions": {
                "num_unique_vegetables": structure["num_unique_vegetables"],
                "num_unique_markets": structure["num_unique_markets"],
                "observed_series_count": structure["observed_series_count"],
                "theoretical_cartesian_combinations": structure[
                    "theoretical_cartesian_combinations"
                ],
                "unobserved_cartesian_combinations_count": structure[
                    "unobserved_cartesian_combinations_count"
                ],
                "observations_per_series": structure["observations_per_series"],
                "expected_weekly_periods": structure["expected_weekly_periods"],
                "observed_weekly_periods": structure["observed_weekly_periods"],
                "vegetables": structure["vegetables"],
                "markets": structure["markets"],
            },
            "coverage_statistics": completeness,
            "duplicate_key_findings": structure["duplicate_panel_keys"],
            "farmer_price_availability": farmer_summary,
            "retail_price_availability": retail_summary,
            "incomplete_series": {
                "structurally_incomplete_or_duplicated_series": completeness[
                    "incomplete_or_duplicated_series"
                ],
                "farmer_price_completely_missing_series": farmer_summary[
                    "completely_missing_series"
                ],
                "farmer_price_highly_incomplete_series": farmer_summary[
                    "highly_incomplete_series"
                ],
                "retail_price_completely_missing_series": retail_summary[
                    "completely_missing_series"
                ],
                "retail_price_highly_incomplete_series": retail_summary[
                    "highly_incomplete_series"
                ],
            },
            "research_eligibility_classifications": eligibility,
            "methodological_assumptions": [
                (
                    "Observed (vegetable_type, retail_market) series are evaluated as "
                    "observed in the dataset without assuming every theoretical "
                    "Cartesian market-vegetable pair must exist."
                ),
                (
                    "Structural panel completeness (presence of weekly rows) is strictly "
                    "distinguished from target-variable availability within present rows "
                    "(non-null mean_farmer_price or retail_price)."
                ),
                (
                    "Farmer prices (mean_farmer_price) and retail prices (retail_price) "
                    "are analyzed independently without cross-imputation or modification."
                ),
                (
                    "Longest consecutive missing target runs are computed over sorted "
                    "weekly observations only when a series has zero duplicate periods "
                    "and zero internal structural gaps."
                ),
                (
                    "Expected weekly periods follow the dataset's 52-week-per-year "
                    "(w1..w52) sequential convention validated in Temporal Analysis "
                    "Increment 1."
                ),
            ],
            "validation_results": {
                "status": "passed",
                "panel_identifiers_valid": True,
                "targets_numeric_finite_valid": True,
                "duplicate_panel_keys_found": structure["duplicate_panel_keys"][
                    "duplicate_count"
                ],
            },
        }
    )

    return report, panel_df, farmer_df, retail_df


def render_panel_summary_markdown(report: dict[str, Any]) -> str:
    """Render an academic Markdown summary strictly from measured report findings."""
    src = report["source"]
    dims = report["dataset_dimensions"]
    pdims = report["panel_dimensions"]
    cov = report["coverage_statistics"]
    dups = report["duplicate_key_findings"]
    farmer = report["farmer_price_availability"]
    retail = report["retail_price_availability"]
    elig = report["research_eligibility_classifications"]

    lines = [
        "# Panel Completeness & Target Availability Summary — AgriPrice-UQ",
        "",
        "## 1. Execution & Source Provenance",
        "",
        f"- **Analysis Version:** `{report['panel_analysis_version']}`",
        f"- **Generated (UTC):** `{report['generated_at_utc']}`",
        f"- **Input File:** `{src.get('filename') or 'in-memory DataFrame'}`",
        f"- **SHA-256 Checksum:** `{src.get('sha256') or 'unavailable'}`",
        f"- **Source Modified:** `False` (read-only inspection)",
        f"- **Dataset Dimensions:** `{dims['num_rows']:,}` rows × `{dims['num_columns']}` columns",
        "",
        "## 2. Panel Structure & Structural Completeness",
        "",
        f"- **Unique Vegetables:** `{pdims['num_unique_vegetables']}`",
        f"- **Unique Retail Markets:** `{pdims['num_unique_markets']}`",
        f"- **Observed Vegetable–Market Series:** `{pdims['observed_series_count']}` "
        f"(theoretical Cartesian combinations: `{pdims['theoretical_cartesian_combinations']}`, "
        f"unobserved pairs: `{pdims['unobserved_cartesian_combinations_count']}`)",
        f"- **Observations per Series:** min `{pdims['observations_per_series']['min']}`, "
        f"max `{pdims['observations_per_series']['max']}`, "
        f"mean `{pdims['observations_per_series']['mean']}`, "
        f"median `{pdims['observations_per_series']['median']}`",
        f"- **Weekly Periods:** `{pdims['observed_weekly_periods']}` observed / "
        f"`{pdims['expected_weekly_periods']}` expected (`w1`–`w52` convention)",
        f"- **Duplicate Panel Keys (`year_week`, `retail_market`, `vegetable_type`):** "
        f"`{dups['duplicate_count']}` (`{dups['duplicate_percentage']}%`)",
        f"- **Structurally Continuous Complete Series:** "
        f"`{cov['fully_complete_continuous_series_count']}` / `{cov['total_series']}` "
        f"(coverage range: `{cov['coverage_percentage_stats']['min']}%`–"
        f"`{cov['coverage_percentage_stats']['max']}%`)",
        "",
        "## 3. Target-Variable Availability Comparison",
        "",
        "| Target Variable | Total Rows | Available | Missing | Missing (%) | Complete Series | Partial (<50%) | Highly Incomplete (>=50%) | Completely Missing (100%) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        (
            f"| `mean_farmer_price` | {farmer['total_observations']:,} | "
            f"{farmer['available_observations']:,} | {farmer['missing_observations']:,} | "
            f"{farmer['missing_percentage']:.4f}% | "
            f"{farmer['series_counts_by_eligibility'][ELIGIBILITY_COMPLETE]} | "
            f"{farmer['series_counts_by_eligibility'][ELIGIBILITY_PARTIAL]} | "
            f"{farmer['series_counts_by_eligibility'][ELIGIBILITY_HIGHLY_INCOMPLETE]} | "
            f"{farmer['series_counts_by_eligibility'][ELIGIBILITY_COMPLETELY_MISSING]} |"
        ),
        (
            f"| `retail_price` | {retail['total_observations']:,} | "
            f"{retail['available_observations']:,} | {retail['missing_observations']:,} | "
            f"{retail['missing_percentage']:.4f}% | "
            f"{retail['series_counts_by_eligibility'][ELIGIBILITY_COMPLETE]} | "
            f"{retail['series_counts_by_eligibility'][ELIGIBILITY_PARTIAL]} | "
            f"{retail['series_counts_by_eligibility'][ELIGIBILITY_HIGHLY_INCOMPLETE]} | "
            f"{retail['series_counts_by_eligibility'][ELIGIBILITY_COMPLETELY_MISSING]} |"
        ),
        "",
        "## 4. Completely Missing & Highly Incomplete Farmer-Price Series",
        "",
        "### Completely Missing (`mean_farmer_price` = 100% missing)",
    ]

    if not farmer["completely_missing_series"]:
        lines.append("- None.")
    else:
        lines.extend(
            [
                "",
                "| Retail Market | Vegetable | Rows | Missing |",
                "| --- | --- | ---: | ---: |",
            ]
        )
        for rec in farmer["completely_missing_series"]:
            lines.append(
                f"| {rec['retail_market']} | {rec['vegetable_type']} | "
                f"{rec['total_observations']} | {rec['missing_observations']} |"
            )

    lines.extend(["", "### Highly Incomplete (`mean_farmer_price` >= 50% and < 100% missing)"])
    if not farmer["highly_incomplete_series"]:
        lines.append("- None.")
    else:
        lines.extend(
            [
                "",
                "| Retail Market | Vegetable | Available | Missing | Missing (%) | First Observed | Last Observed | Longest Missing Run |",
                "| --- | --- | ---: | ---: | ---: | --- | --- | ---: |",
            ]
        )
        for rec in farmer["highly_incomplete_series"]:
            longest_run = (
                rec["longest_consecutive_missing_observations"]
                if rec["longest_consecutive_missing_observations"] is not None
                else "unavailable"
            )
            lines.append(
                f"| {rec['retail_market']} | {rec['vegetable_type']} | "
                f"{rec['available_observations']} | {rec['missing_observations']} | "
                f"{rec['missing_percentage']:.4f}% | "
                f"{rec['first_observed_period'] or 'unavailable'} | "
                f"{rec['last_observed_period'] or 'unavailable'} | "
                f"{longest_run} |"
            )

    lines.extend(
        [
            "",
            "## 5. Research Eligibility & Methodological Limitations",
            "",
            f"- **Diagnostic Classification Only:** `{elig['diagnostic_only']}` — {elig['note']}",
            (
                "- **Both Targets Complete & Structurally Continuous:** "
                f"`{elig['structurally_continuous_and_both_targets_complete_count']}` / "
                f"`{cov['total_series']}` series."
            ),
            "",
            "### Methodological Assumptions",
        ]
    )
    for assumption in report["methodological_assumptions"]:
        lines.append(f"- {assumption}")

    return "\n".join(lines) + "\n"


def run_panel_analysis(
    csv_path: Path | str,
    output_dir: Path | str = Path("results") / "eda",
    thresholds: EligibilityThresholds = EligibilityThresholds(),
    weeks_per_year: int = DEFAULT_WEEKS_PER_YEAR,
    expected_start_year: int | None = None,
    expected_end_year: int | None = None,
) -> tuple[dict[str, Any], dict[str, Path]]:
    """Load CSV read-only, execute panel completeness analysis, and write all artefacts."""
    input_path = Path(csv_path)
    df = load_csv_dataset(input_path)
    sha_before = compute_file_sha256(input_path)

    report, panel_df, farmer_df, retail_df = analyze_panel_dataframe(
        df=df,
        source_name=input_path.name,
        source_sha256=sha_before,
        thresholds=thresholds,
        weeks_per_year=weeks_per_year,
        expected_start_year=expected_start_year,
        expected_end_year=expected_end_year,
    )

    sha_after = compute_file_sha256(input_path)
    if sha_before != sha_after:
        raise InvalidDatasetError(
            "Source CSV checksum changed unexpectedly during panel analysis."
        )
    report["source"]["source_unmodified"] = True

    if not isinstance(output_dir, (Path, str)) or not str(output_dir).strip():
        raise InvalidDatasetError("Output directory must be a non-empty string or Path.")
    out_dir = Path(output_dir)
    if out_dir.exists() and not out_dir.is_dir():
        raise InvalidDatasetError(f"Output path is not a directory: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    report_json_path = out_dir / "panel_completeness_report.json"
    panel_csv_path = out_dir / "panel_series_summary.csv"
    farmer_csv_path = out_dir / "missing_farmer_price_analysis.csv"
    retail_csv_path = out_dir / "missing_retail_price_analysis.csv"
    summary_md_path = out_dir / "panel_analysis_summary.md"

    with report_json_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")

    panel_df.to_csv(panel_csv_path, index=False)
    farmer_df.to_csv(farmer_csv_path, index=False)
    retail_df.to_csv(retail_csv_path, index=False)
    summary_md_path.write_text(
        render_panel_summary_markdown(report), encoding="utf-8"
    )

    output_paths = {
        "report_json": report_json_path,
        "panel_series_csv": panel_csv_path,
        "missing_farmer_csv": farmer_csv_path,
        "missing_retail_csv": retail_csv_path,
        "summary_md": summary_md_path,
    }
    return report, output_paths


def format_panel_summary(report: dict[str, Any]) -> str:
    """Format a concise console summary of panel completeness results."""
    pdims = report["panel_dimensions"]
    cov = report["coverage_statistics"]
    dups = report["duplicate_key_findings"]
    farmer = report["farmer_price_availability"]
    retail = report["retail_price_availability"]

    lines = [
        f"AgriPrice-UQ Panel Completeness Analysis v{report.get('panel_analysis_version', PANEL_ANALYSIS_VERSION)}",
        f"Source: {report['source'].get('filename') or 'in-memory DataFrame'}",
        (
            f"Panel Structure: {pdims['num_unique_vegetables']} vegetables x "
            f"{pdims['num_unique_markets']} markets -> "
            f"{pdims['observed_series_count']} observed series "
            f"(obs/series: {pdims['observations_per_series']['min']}..{pdims['observations_per_series']['max']})"
        ),
        (
            f"Structural Completeness: {cov['fully_complete_continuous_series_count']} / "
            f"{cov['total_series']} continuous full-range series | "
            f"Duplicate Panel Keys: {dups['duplicate_count']}"
        ),
        (
            f"mean_farmer_price: {farmer['available_observations']}/{farmer['total_observations']} "
            f"available ({farmer['missing_observations']} missing, {farmer['missing_percentage']:.4f}%) | "
            f"completely_missing_series={farmer['series_counts_by_eligibility'][ELIGIBILITY_COMPLETELY_MISSING]}, "
            f"highly_incomplete_series={farmer['series_counts_by_eligibility'][ELIGIBILITY_HIGHLY_INCOMPLETE]}"
        ),
        (
            f"retail_price: {retail['available_observations']}/{retail['total_observations']} "
            f"available ({retail['missing_observations']} missing, {retail['missing_percentage']:.4f}%) | "
            f"completely_missing_series={retail['series_counts_by_eligibility'][ELIGIBILITY_COMPLETELY_MISSING]}"
        ),
    ]
    return "\n".join(lines)
