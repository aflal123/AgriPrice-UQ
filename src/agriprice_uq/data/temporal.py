"""Temporal coverage, sequential indexing, and transition analysis for AgriPrice-UQ."""

from __future__ import annotations

from datetime import date, datetime, timezone
import json
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd

from agriprice_uq.data.audit import InvalidDatasetError, load_csv_dataset
from agriprice_uq.data.preprocessing import compute_file_sha256


TEMPORAL_ANALYSIS_VERSION = "0.1.0"
DEFAULT_WEEKS_PER_YEAR = 52
WEEK_PATTERN = re.compile(r"^[wW](\d+)$")
YEAR_WEEK_PATTERN = re.compile(r"^(\d{4})-[wW](\d+)$")


def _extract_validated_temporal_frame(
    df: pd.DataFrame,
    weeks_per_year: int = DEFAULT_WEEKS_PER_YEAR,
) -> pd.DataFrame:
    """Validate core temporal columns and return a copy with canonical fields.

    Requires ``Year_Week``, ``year``, and ``week`` columns. Preserves input rows
    and row order without modifying ``df`` or inserting artificial rows.
    """
    if not isinstance(df, pd.DataFrame):
        raise InvalidDatasetError(
            f"Expected a pandas.DataFrame, got {type(df).__name__}."
        )
    if df.empty:
        raise InvalidDatasetError("Cannot run temporal analysis on an empty DataFrame.")
    if weeks_per_year < 1 or weeks_per_year > 53:
        raise InvalidDatasetError("weeks_per_year must be between 1 and 53.")

    required = ("Year_Week", "year", "week")
    missing_cols = [col for col in required if col not in df.columns]
    if missing_cols:
        raise InvalidDatasetError(
            f"Missing required temporal columns: {missing_cols}"
        )

    out_df = df.copy()
    for col in required:
        if out_df[col].isna().any():
            raise InvalidDatasetError(f"Temporal column '{col}' contains missing values.")

    try:
        years_num = pd.to_numeric(out_df["year"], errors="raise")
    except (TypeError, ValueError) as exc:
        raise InvalidDatasetError(f"Column 'year' contains non-numeric values: {exc}") from exc

    if not np.all(np.isfinite(years_num)) or not np.all(years_num == np.floor(years_num)):
        raise InvalidDatasetError("Column 'year' contains non-integer values.")

    years = years_num.astype("int64")
    if ((years < 1900) | (years > 2100)).any():
        bad_years = sorted(years[(years < 1900) | (years > 2100)].unique().tolist())
        raise InvalidDatasetError(f"Out-of-range year values detected: {bad_years}")

    week_str = out_df["week"].astype(str).str.strip()
    week_match = week_str.str.extract(WEEK_PATTERN, expand=False)
    if week_match.isna().any():
        bad_weeks = week_str[week_match.isna()].unique().tolist()[:10]
        raise InvalidDatasetError(f"Invalid week format values detected: {bad_weeks}")

    week_numbers = week_match.astype("int64")
    invalid_wk_range = (week_numbers < 1) | (week_numbers > weeks_per_year)
    if invalid_wk_range.any():
        bad_nums = sorted(week_numbers[invalid_wk_range].unique().tolist())
        raise InvalidDatasetError(
            f"Week numbers out of valid range [1, {weeks_per_year}]: {bad_nums}"
        )

    if "week_number" in out_df.columns:
        try:
            existing_wn = pd.to_numeric(out_df["week_number"], errors="raise").astype("int64")
        except (TypeError, ValueError) as exc:
            raise InvalidDatasetError(f"Invalid 'week_number' column: {exc}") from exc
        if (existing_wn != week_numbers).any():
            raise InvalidDatasetError(
                "Column 'week_number' is inconsistent with 'week'."
            )

    year_week_str = out_df["Year_Week"].astype(str).str.strip()
    yw_invalid = ~year_week_str.str.match(YEAR_WEEK_PATTERN)
    if yw_invalid.any():
        bad_yw = year_week_str[yw_invalid].unique().tolist()[:10]
        raise InvalidDatasetError(f"Invalid Year_Week format values detected: {bad_yw}")

    expected_yw = years.astype(str) + "-" + week_str.str.lower()
    inconsistent_yw = year_week_str.str.lower() != expected_yw
    if inconsistent_yw.any():
        sample = out_df.loc[
            inconsistent_yw, ["Year_Week", "year", "week"]
        ].head(5).to_dict(orient="records")
        raise InvalidDatasetError(
            f"Inconsistent Year_Week vs (year, week) values detected: {sample}"
        )

    canonical_yw = years.astype(str) + "-W" + week_numbers.astype(str).str.zfill(2)
    if "year_week" in out_df.columns:
        existing_canon = out_df["year_week"].astype(str).str.strip()
        if (existing_canon != canonical_yw).any():
            raise InvalidDatasetError(
                "Column 'year_week' is inconsistent with (year, week)."
            )

    if "week_start_date" in out_df.columns:
        if out_df["week_start_date"].isna().any():
            raise InvalidDatasetError("Column 'week_start_date' contains missing values.")
        parsed_dates = pd.to_datetime(
            out_df["week_start_date"], format="%Y-%m-%d", errors="coerce"
        )
        if parsed_dates.isna().any():
            raise InvalidDatasetError(
                "Column 'week_start_date' contains invalid YYYY-MM-DD date values."
            )

    out_df["year"] = years
    out_df["week_number"] = week_numbers
    out_df["year_week"] = canonical_yw.astype("string")
    return out_df


def sort_chronologically_deterministic(
    df: pd.DataFrame,
    weeks_per_year: int = DEFAULT_WEEKS_PER_YEAR,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Sort observations deterministically in panel-chronological order.

    Primary ordering uses ``['vegetable_type', 'retail_market', 'year', 'week_number']``
    when panel columns are present, or ``['year', 'week_number']`` otherwise.
    When duplicate primary sort keys exist, remaining columns (sorted lexicographically
    by column name) act as deterministic tie-breakers so complete row ordering is
    invariant to input row permutations.
    """
    validated = _extract_validated_temporal_frame(df, weeks_per_year=weeks_per_year)
    primary_cols = (
        ["vegetable_type", "retail_market", "year", "week_number"]
        if {"vegetable_type", "retail_market"}.issubset(validated.columns)
        else ["year", "week_number"]
    )
    tie_breaker_cols = sorted(
        str(col) for col in validated.columns if col not in primary_cols
    )
    duplicate_key_rows = int(
        validated.duplicated(subset=primary_cols, keep=False).sum()
    )
    sort_cols = primary_cols + tie_breaker_cols if duplicate_key_rows > 0 else primary_cols

    sorted_validated = validated.sort_values(
        sort_cols, kind="mergesort", na_position="last"
    )
    sorted_original = df.loc[sorted_validated.index].reset_index(drop=True)

    metadata = {
        "primary_sort_keys": primary_cols,
        "tie_breaker_keys_applied": tie_breaker_cols if duplicate_key_rows > 0 else [],
        "duplicate_primary_sort_key_rows": duplicate_key_rows,
    }
    return sorted_original, metadata


def validate_temporal_fields(
    df: pd.DataFrame,
    weeks_per_year: int = DEFAULT_WEEKS_PER_YEAR,
) -> dict[str, Any]:
    """Validate temporal columns and verify complete-row deterministic sorting."""
    validated = _extract_validated_temporal_frame(df, weeks_per_year=weeks_per_year)
    order_check = check_chronological_order(validated, weeks_per_year=weeks_per_year)

    sorted_original, sort_meta = sort_chronologically_deterministic(
        validated, weeks_per_year=weeks_per_year
    )
    sorted_reversed, _ = sort_chronologically_deterministic(
        validated.iloc[::-1].reset_index(drop=True), weeks_per_year=weeks_per_year
    )
    sorted_shuffled, _ = sort_chronologically_deterministic(
        validated.sample(frac=1.0, random_state=42).reset_index(drop=True),
        weeks_per_year=weeks_per_year,
    )
    reproducible_sort = bool(
        sorted_original.equals(sorted_reversed)
        and sorted_original.equals(sorted_shuffled)
    )

    return {
        "status": "passed",
        "validated_rows": int(len(validated)),
        "weeks_per_year_convention": int(weeks_per_year),
        "sort_keys": sort_meta["primary_sort_keys"],
        "tie_breaker_keys_applied": sort_meta["tie_breaker_keys_applied"],
        "duplicate_primary_sort_key_rows": sort_meta["duplicate_primary_sort_key_rows"],
        "reproducible_chronological_sort": reproducible_sort,
        "full_row_equality_verified": reproducible_sort,
        "input_ordering": order_check,
    }


def check_chronological_order(
    df: pd.DataFrame,
    weeks_per_year: int = DEFAULT_WEEKS_PER_YEAR,
) -> dict[str, Any]:
    """Check whether observations are chronologically ordered (within series if grouped)."""
    validated = _extract_validated_temporal_frame(df, weeks_per_year=weeks_per_year)
    min_year = int(validated["year"].min())
    seq_idx = (validated["year"] - min_year) * weeks_per_year + (validated["week_number"] - 1)

    has_series_cols = {"vegetable_type", "retail_market"}.issubset(validated.columns)
    if has_series_cols:
        series_df = validated.assign(_seq_idx=seq_idx)
        out_of_order_count = 0
        for _, grp in series_df.groupby(["vegetable_type", "retail_market"], sort=False):
            diffs = grp["_seq_idx"].diff().dropna()
            out_of_order_count += int((diffs < 0).sum())
        scope = "within_(vegetable_type, retail_market)_series"
    else:
        diffs = seq_idx.diff().dropna()
        out_of_order_count = int((diffs < 0).sum())
        scope = "global_rows"

    return {
        "scope": scope,
        "is_chronologically_ordered": out_of_order_count == 0,
        "out_of_order_transitions": out_of_order_count,
    }


def build_sequential_week_index(
    df: pd.DataFrame,
    weeks_per_year: int = DEFAULT_WEEKS_PER_YEAR,
    expected_start_year: int | None = None,
    expected_end_year: int | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Construct an explicit 0-based sequential index from ``(year, week_number)``.

    Validates the complete expected range ``[base_year:W01, end_year:W<weeks_per_year>]``
    under the configured ``weeks_per_year`` convention without inserting artificial rows.

    Sequential index formula:
        ``sequential_index = (year - base_year) * weeks_per_year + (week_number - 1)``
    """
    validated = _extract_validated_temporal_frame(df, weeks_per_year=weeks_per_year)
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

    cols = ["year", "week_number", "year_week"]
    if "week_start_date" in validated.columns:
        cols.append("week_start_date")

    periods = (
        validated[cols]
        .drop_duplicates(subset=["year", "week_number"])
        .sort_values(["year", "week_number"], kind="mergesort")
        .reset_index(drop=True)
    )
    periods["sequential_index"] = (
        (periods["year"] - base_year) * weeks_per_year + (periods["week_number"] - 1)
    ).astype("int64")

    expected_min_idx = 0
    expected_max_idx = (end_year - base_year + 1) * weeks_per_year - 1
    observed_min_idx = int(periods["sequential_index"].min())
    observed_max_idx = int(periods["sequential_index"].max())
    observed_set = set(int(x) for x in periods["sequential_index"])

    missing_indices = [
        idx for idx in range(expected_min_idx, expected_max_idx + 1) if idx not in observed_set
    ]
    missing_leading = [idx for idx in missing_indices if idx < observed_min_idx]
    missing_internal = [
        idx for idx in missing_indices if observed_min_idx < idx < observed_max_idx
    ]
    missing_trailing = [idx for idx in missing_indices if idx > observed_max_idx]

    observed_years = set(int(y) for y in periods["year"].unique())
    missing_years = [
        yr for yr in range(base_year, end_year + 1) if yr not in observed_years
    ]

    seq_diffs = periods["sequential_index"].diff().dropna().astype(int)
    step_counts = {
        str(int(step)): int(count)
        for step, count in seq_diffs.value_counts().sort_index().items()
    }

    index_summary = {
        "formula": f"(year - {base_year}) * {weeks_per_year} + (week_number - 1)",
        "base_year": base_year,
        "max_year": end_year,
        "weeks_per_year": int(weeks_per_year),
        "observed_period_count": int(len(periods)),
        "expected_contiguous_period_count": int(expected_max_idx - expected_min_idx + 1),
        "expected_min_sequential_index": expected_min_idx,
        "expected_max_sequential_index": expected_max_idx,
        "observed_min_sequential_index": observed_min_idx,
        "observed_max_sequential_index": observed_max_idx,
        "min_sequential_index": observed_min_idx,
        "max_sequential_index": observed_max_idx,
        "missing_first_period": expected_min_idx not in observed_set,
        "missing_final_period": expected_max_idx not in observed_set,
        "missing_leading_indices": missing_leading,
        "missing_internal_indices": missing_internal,
        "missing_trailing_indices": missing_trailing,
        "missing_years": missing_years,
        "missing_sequential_indices_count": len(missing_indices),
        "missing_sequential_indices": missing_indices,
        "consecutive_step_counts": step_counts,
        "is_internally_contiguous": len(missing_internal) == 0,
        "is_strictly_contiguous": len(missing_indices) == 0,
    }
    return periods, index_summary


def analyze_temporal_coverage(
    df: pd.DataFrame,
    weeks_per_year: int = DEFAULT_WEEKS_PER_YEAR,
    expected_start_year: int | None = None,
    expected_end_year: int | None = None,
) -> dict[str, Any]:
    """Analyze year/week coverage, counts, missing periods, and duplicate periods."""
    validated = _extract_validated_temporal_frame(df, weeks_per_year=weeks_per_year)
    observed_min_year = int(validated["year"].min())
    observed_max_year = int(validated["year"].max())
    min_year = observed_min_year if expected_start_year is None else int(expected_start_year)
    max_year = observed_max_year if expected_end_year is None else int(expected_end_year)
    if min_year > max_year:
        raise InvalidDatasetError(
            f"expected_start_year ({min_year}) cannot exceed expected_end_year ({max_year})."
        )
    if observed_min_year < min_year or observed_max_year > max_year:
        raise InvalidDatasetError(
            f"Observed years [{observed_min_year}, {observed_max_year}] fall outside "
            f"expected range [{min_year}, {max_year}]."
        )

    obs_per_year = {
        str(int(yr)): int(cnt)
        for yr, cnt in validated["year"].value_counts().sort_index().items()
    }
    unique_weeks_per_year = {
        str(int(yr)): int(cnt)
        for yr, cnt in validated.groupby("year")["week_number"].nunique().sort_index().items()
    }
    obs_per_week = {
        str(int(wk)): int(cnt)
        for wk, cnt in validated["week_number"].value_counts().sort_index().items()
    }

    expected_periods = [
        f"{yr}-W{wk:02d}"
        for yr in range(min_year, max_year + 1)
        for wk in range(1, weeks_per_year + 1)
    ]
    observed_periods_set = set(validated["year_week"].astype(str).tolist())
    missing_periods = [p for p in expected_periods if p not in observed_periods_set]
    observed_years = sorted(int(y) for y in validated["year"].unique())
    missing_years = [yr for yr in range(min_year, max_year + 1) if yr not in observed_years]

    period_counts = validated["year_week"].value_counts().sort_index()
    multi_row_periods = period_counts[period_counts > 1]

    has_series_cols = {"vegetable_type", "retail_market"}.issubset(validated.columns)
    if has_series_cols:
        within_series_dup_mask = validated.duplicated(
            subset=["year_week", "retail_market", "vegetable_type"], keep="first"
        )
        within_series_dup_count = int(within_series_dup_mask.sum())
        sample_within_series_dups = (
            validated.loc[
                within_series_dup_mask,
                ["year_week", "retail_market", "vegetable_type"],
            ]
            .head(10)
            .to_dict(orient="records")
        )
    else:
        within_series_dup_mask = validated.duplicated(subset=["year_week"], keep="first")
        within_series_dup_count = int(within_series_dup_mask.sum())
        sample_within_series_dups = [
            {"year_week": str(yw)}
            for yw in validated.loc[within_series_dup_mask, "year_week"].head(10).tolist()
        ]

    return {
        "year_coverage": {
            "min_year": min_year,
            "max_year": max_year,
            "num_years_spanned": int(max_year - min_year + 1),
            "observed_years": observed_years,
            "missing_years": missing_years,
        },
        "observed_unique_periods_count": len(observed_periods_set),
        "expected_full_grid_periods_count": len(expected_periods),
        "period_coverage_percentage": round(
            (len(observed_periods_set) / len(expected_periods)) * 100.0, 4
        ),
        "observations_per_year": obs_per_year,
        "unique_weeks_per_year": unique_weeks_per_year,
        "observations_per_encoded_week": obs_per_week,
        "missing_year_week_periods": {
            "count": len(missing_periods),
            "periods": missing_periods,
        },
        "duplicate_year_week_periods": {
            "periods_with_multiple_observations_count": int(len(multi_row_periods)),
            "observations_per_period_min": int(period_counts.min()),
            "observations_per_period_max": int(period_counts.max()),
            "within_series_or_unkeyed_duplicate_count": within_series_dup_count,
            "duplicate_detection_scope": (
                "within_(year_week, retail_market, vegetable_type)"
                if has_series_cols
                else "global_year_week"
            ),
            "sample_duplicates": sample_within_series_dups,
        },
    }


def analyze_temporal_transitions(
    df: pd.DataFrame,
    weeks_per_year: int = DEFAULT_WEEKS_PER_YEAR,
) -> dict[str, Any]:
    """Analyze sequential and calendar-date transitions across unique observed periods."""
    periods, _ = build_sequential_week_index(df, weeks_per_year=weeks_per_year)
    has_week_start = "week_start_date" in periods.columns

    # Always compute ISO-Monday reference dates so calendar vs sequential comparison
    # is available even if input has no pre-derived week_start_date column.
    if has_week_start:
        cal_dates = pd.to_datetime(periods["week_start_date"], format="%Y-%m-%d")
        calendar_source = "observed_week_start_date"
    else:
        cal_dates = pd.to_datetime(
            [
                date.fromisocalendar(int(yr), int(wk), 1).isoformat()
                for yr, wk in zip(periods["year"], periods["week_number"], strict=True)
            ]
        )
        calendar_source = "derived_iso_monday_reference"

    periods = periods.assign(_cal_date=cal_dates)
    sequential_gaps: list[dict[str, Any]] = []
    year_boundaries: list[dict[str, Any]] = []
    irregular_calendar_transitions: list[dict[str, Any]] = []
    cal_day_diffs: list[int] = []

    for idx in range(1, len(periods)):
        prev_row = periods.iloc[idx - 1]
        curr_row = periods.iloc[idx]
        seq_step = int(curr_row["sequential_index"] - prev_row["sequential_index"])
        cal_days = int((curr_row["_cal_date"] - prev_row["_cal_date"]).days)
        cal_day_diffs.append(cal_days)

        if seq_step != 1:
            sequential_gaps.append(
                {
                    "from_year_week": str(prev_row["year_week"]),
                    "to_year_week": str(curr_row["year_week"]),
                    "sequential_step": seq_step,
                    "missing_weeks_count": seq_step - 1,
                    "calendar_days_diff": cal_days,
                }
            )

        if int(curr_row["year"]) != int(prev_row["year"]):
            year_boundaries.append(
                {
                    "from_year_week": str(prev_row["year_week"]),
                    "to_year_week": str(curr_row["year_week"]),
                    "from_calendar_date": prev_row["_cal_date"].date().isoformat(),
                    "to_calendar_date": curr_row["_cal_date"].date().isoformat(),
                    "sequential_step": seq_step,
                    "calendar_days_diff": cal_days,
                    "matches_uniform_7_day_step": cal_days == 7,
                }
            )

        if seq_step == 1 and cal_days != 7:
            irregular_calendar_transitions.append(
                {
                    "from_year_week": str(prev_row["year_week"]),
                    "to_year_week": str(curr_row["year_week"]),
                    "from_calendar_date": prev_row["_cal_date"].date().isoformat(),
                    "to_calendar_date": curr_row["_cal_date"].date().isoformat(),
                    "sequential_step": seq_step,
                    "calendar_days_diff": cal_days,
                    "explanation": (
                        "Sequential encoded index advances by 1 week, whereas derived "
                        "ISO-8601 calendar Mondays differ by 14 days because the "
                        "preceding ISO year contains 53 weeks (W53 skipped)."
                    ),
                }
            )

    cal_step_series = pd.Series(cal_day_diffs, dtype="int64")
    cal_step_counts = {
        str(int(days)): int(cnt)
        for days, cnt in cal_step_series.value_counts().sort_index().items()
    }

    return {
        "total_period_transitions": max(len(periods) - 1, 0),
        "sequential_gaps_count": len(sequential_gaps),
        "sequential_gaps": sequential_gaps,
        "year_boundary_transitions_count": len(year_boundaries),
        "year_boundary_transitions": year_boundaries,
        "calendar_date_intervals": {
            "calendar_source": calendar_source,
            "step_day_counts": cal_step_counts,
            "irregular_calendar_transitions_count": len(irregular_calendar_transitions),
            "irregular_calendar_transitions": irregular_calendar_transitions,
        },
    }


def analyze_temporal_dataframe(
    df: pd.DataFrame,
    source_name: str | None = None,
    source_sha256: str | None = None,
    weeks_per_year: int = DEFAULT_WEEKS_PER_YEAR,
    expected_start_year: int | None = None,
    expected_end_year: int | None = None,
) -> dict[str, Any]:
    """Run the full Increment 1 temporal analysis pipeline on a DataFrame."""
    validation = validate_temporal_fields(df, weeks_per_year=weeks_per_year)
    coverage = analyze_temporal_coverage(
        df,
        weeks_per_year=weeks_per_year,
        expected_start_year=expected_start_year,
        expected_end_year=expected_end_year,
    )
    _, seq_summary = build_sequential_week_index(
        df,
        weeks_per_year=weeks_per_year,
        expected_start_year=expected_start_year,
        expected_end_year=expected_end_year,
    )
    transitions = analyze_temporal_transitions(df, weeks_per_year=weeks_per_year)

    return {
        "temporal_analysis_version": TEMPORAL_ANALYSIS_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": {
            "filename": source_name,
            "sha256": source_sha256,
        },
        "dimensions": {
            "num_rows": int(df.shape[0]),
            "num_columns": int(df.shape[1]),
        },
        "year_coverage": coverage["year_coverage"],
        "observed_weekly_period_count": coverage["observed_unique_periods_count"],
        "expected_full_grid_periods_count": coverage["expected_full_grid_periods_count"],
        "period_coverage_percentage": coverage["period_coverage_percentage"],
        "observations_per_year": coverage["observations_per_year"],
        "unique_weeks_per_year": coverage["unique_weeks_per_year"],
        "observations_per_encoded_week": coverage["observations_per_encoded_week"],
        "missing_weekly_periods": coverage["missing_year_week_periods"],
        "duplicate_weekly_periods": coverage["duplicate_year_week_periods"],
        "sequential_index_validation": seq_summary,
        "year_boundary_transitions": {
            "count": transitions["year_boundary_transitions_count"],
            "transitions": transitions["year_boundary_transitions"],
            "sequential_gaps_count": transitions["sequential_gaps_count"],
            "sequential_gaps": transitions["sequential_gaps"],
        },
        "calendar_date_intervals": transitions["calendar_date_intervals"],
        "validation_status": validation,
        "research_assumptions_and_limitations": [
            (
                "Source dataset encodes exactly 52 weekly slots (w1..w52) per year "
                "from 2013 to 2019; no observations are fabricated or inserted for "
                "ISO-8601 week 53."
            ),
            (
                "Analytical sequential indexing uses (year - base_year) * 52 + "
                "(week_number - 1) so forecasting lags operate on consecutive encoded "
                "weekly periods rather than assuming uniform 7-day spacing in derived "
                "ISO week_start_date values."
            ),
            (
                "Derived week_start_date values are ISO-8601 Monday proxy dates and "
                "exhibit a 14-day jump across the 2015->2016 boundary (2015-12-21 to "
                "2016-01-04) due to ISO week 2015-W53."
            ),
            (
                "Increment 1 evaluates temporal coverage and period continuity only; "
                "panel completeness across markets/commodities, price missingness, "
                "and volatility/regime dynamics are out of scope for this report."
            ),
        ],
    }


def run_temporal_analysis(
    csv_path: Path | str,
    output_dir: Path | str = Path("results") / "eda",
    report_filename: str = "temporal_coverage_report.json",
    weeks_per_year: int = DEFAULT_WEEKS_PER_YEAR,
) -> tuple[dict[str, Any], Path]:
    """Load a CSV read-only, execute temporal analysis, and save the JSON report."""
    input_path = Path(csv_path)
    df = load_csv_dataset(input_path)
    sha_before = compute_file_sha256(input_path)

    report = analyze_temporal_dataframe(
        df=df,
        source_name=input_path.name,
        source_sha256=sha_before,
        weeks_per_year=weeks_per_year,
    )

    sha_after = compute_file_sha256(input_path)
    if sha_before != sha_after:
        raise InvalidDatasetError("Source CSV checksum changed unexpectedly during analysis.")
    report["source"]["source_unmodified"] = True

    if not isinstance(output_dir, (Path, str)) or not str(output_dir).strip():
        raise InvalidDatasetError("Output directory must be a non-empty string or Path.")
    out_dir = Path(output_dir)
    if out_dir.exists() and not out_dir.is_dir():
        raise InvalidDatasetError(f"Output path is not a directory: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    filename = report_filename if report_filename.endswith(".json") else f"{report_filename}.json"
    out_path = out_dir / filename
    with out_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")

    return report, out_path


def format_temporal_summary(report: dict[str, Any]) -> str:
    """Format a concise human-readable temporal analysis summary."""
    dims = report["dimensions"]
    yc = report["year_coverage"]
    missing = report["missing_weekly_periods"]
    dups = report["duplicate_weekly_periods"]
    seq = report["sequential_index_validation"]
    cal = report["calendar_date_intervals"]
    val = report["validation_status"]

    lines = [
        f"AgriPrice-UQ Temporal Analysis v{report.get('temporal_analysis_version', TEMPORAL_ANALYSIS_VERSION)}",
        f"Source: {report['source'].get('filename') or 'in-memory DataFrame'}",
        f"Dimensions: {dims['num_rows']} rows x {dims['num_columns']} columns",
        f"Year Coverage: {yc['min_year']} to {yc['max_year']} ({yc['num_years_spanned']} years)",
        (
            f"Observed Weekly Periods: {report['observed_weekly_period_count']} / "
            f"{report['expected_full_grid_periods_count']} "
            f"({report['period_coverage_percentage']:.2f}%)"
        ),
        f"Missing Weekly Periods: {missing['count']}",
        (
            f"Duplicate Weekly Periods ({dups['duplicate_detection_scope']}): "
            f"{dups['within_series_or_unkeyed_duplicate_count']} "
            f"(occurrences/period: {dups['observations_per_period_min']}.."
            f"{dups['observations_per_period_max']})"
        ),
        (
            f"Sequential Index Contiguous: {seq['is_strictly_contiguous']} "
            f"(range {seq['min_sequential_index']}..{seq['max_sequential_index']}, "
            f"steps={seq['consecutive_step_counts']})"
        ),
        (
            f"Calendar Date Intervals ({cal['calendar_source']}): "
            f"step_days={cal['step_day_counts']}, "
            f"irregular_transitions={cal['irregular_calendar_transitions_count']}"
        ),
        (
            f"Validation Status: {val['status']} | "
            f"Input Chronologically Ordered: {val['input_ordering']['is_chronologically_ordered']}"
        ),
    ]
    return "\n".join(lines)
