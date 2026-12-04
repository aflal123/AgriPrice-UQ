"""Automated tests for Temporal Analysis (Increment 1) using synthetic datasets."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pandas as pd
import pytest

from agriprice_uq.data import (
    DatasetFileNotFoundError,
    InvalidDatasetError,
    TEMPORAL_ANALYSIS_VERSION,
    analyze_temporal_coverage,
    analyze_temporal_dataframe,
    analyze_temporal_transitions,
    build_sequential_week_index,
    check_chronological_order,
    compute_file_sha256,
    run_temporal_analysis,
    sort_chronologically_deterministic,
    validate_temporal_fields,
)


def _make_full_year_df(year: int = 2013, num_weeks: int = 52) -> pd.DataFrame:
    rows = []
    for wk in range(1, num_weeks + 1):
        rows.append(
            {
                "Year_Week": f"{year}-w{wk}",
                "year": year,
                "week": f"w{wk}",
                "retail_market": "Colombo",
                "vegetable_type": "TOMATOES",
                "week_number": wk,
                "year_week": f"{year}-W{wk:02d}",
            }
        )
    return pd.DataFrame(rows)


def test_complete_weekly_coverage_and_sequential_index() -> None:
    df = _make_full_year_df(year=2014, num_weeks=52)
    report = analyze_temporal_dataframe(df, source_name="synthetic_2014.csv")

    assert report["temporal_analysis_version"] == TEMPORAL_ANALYSIS_VERSION
    assert report["year_coverage"] == {
        "min_year": 2014,
        "max_year": 2014,
        "num_years_spanned": 1,
        "observed_years": [2014],
        "missing_years": [],
    }
    assert report["observed_weekly_period_count"] == 52
    assert report["expected_full_grid_periods_count"] == 52
    assert report["period_coverage_percentage"] == pytest.approx(100.0)
    assert report["observations_per_year"] == {"2014": 52}
    assert report["missing_weekly_periods"] == {"count": 0, "periods": []}
    assert report["duplicate_weekly_periods"]["within_series_or_unkeyed_duplicate_count"] == 0
    assert report["sequential_index_validation"]["is_strictly_contiguous"] is True
    assert report["sequential_index_validation"]["missing_first_period"] is False
    assert report["sequential_index_validation"]["missing_final_period"] is False
    assert report["sequential_index_validation"]["missing_years"] == []
    assert report["sequential_index_validation"]["min_sequential_index"] == 0
    assert report["sequential_index_validation"]["max_sequential_index"] == 51
    assert report["validation_status"]["input_ordering"]["is_chronologically_ordered"] is True
    assert report["validation_status"]["full_row_equality_verified"] is True


def test_sequential_index_detects_missing_first_final_internal_and_whole_years() -> None:
    full_2014 = _make_full_year_df(year=2014, num_weeks=52)

    # 1. Missing first weekly period (2014-W01)
    no_first = full_2014.loc[full_2014["week_number"] != 1].reset_index(drop=True)
    periods_no_first, seq_no_first = build_sequential_week_index(no_first)
    assert len(periods_no_first) == 51
    assert seq_no_first["missing_first_period"] is True
    assert seq_no_first["missing_final_period"] is False
    assert seq_no_first["missing_leading_indices"] == [0]
    assert seq_no_first["missing_internal_indices"] == []
    assert seq_no_first["is_internally_contiguous"] is True
    assert seq_no_first["is_strictly_contiguous"] is False

    # 2. Missing final weekly period (2014-W52)
    no_last = full_2014.loc[full_2014["week_number"] != 52].reset_index(drop=True)
    periods_no_last, seq_no_last = build_sequential_week_index(no_last)
    assert len(periods_no_last) == 51
    assert seq_no_last["missing_first_period"] is False
    assert seq_no_last["missing_final_period"] is True
    assert seq_no_last["missing_trailing_indices"] == [51]
    assert seq_no_last["is_internally_contiguous"] is True
    assert seq_no_last["is_strictly_contiguous"] is False

    # 3. Entire missing internal year (2013 and 2015 present, 2014 completely absent)
    df_2013_2015 = pd.concat(
        [_make_full_year_df(year=2013, num_weeks=52), _make_full_year_df(year=2015, num_weeks=52)],
        ignore_index=True,
    )
    periods_gap_yr, seq_gap_yr = build_sequential_week_index(df_2013_2015)
    assert len(periods_gap_yr) == 104
    assert seq_gap_yr["missing_years"] == [2014]
    assert seq_gap_yr["missing_internal_indices"] == list(range(52, 104))
    assert seq_gap_yr["missing_sequential_indices_count"] == 52
    assert seq_gap_yr["is_strictly_contiguous"] is False

    # 4. Missing boundary years when expected range is explicitly supplied
    _, seq_bound_yr = build_sequential_week_index(
        full_2014, expected_start_year=2013, expected_end_year=2015
    )
    assert seq_bound_yr["missing_years"] == [2013, 2015]
    assert seq_bound_yr["missing_first_period"] is True
    assert seq_bound_yr["missing_final_period"] is True
    assert seq_bound_yr["missing_leading_indices"] == list(range(0, 52))
    assert seq_bound_yr["missing_trailing_indices"] == list(range(104, 156))
    assert seq_bound_yr["missing_sequential_indices_count"] == 104


def test_missing_weekly_periods_are_detected_without_fabrication() -> None:
    df = _make_full_year_df(year=2014, num_weeks=52)
    # Drop weeks 10 and 11
    gapped_df = df.loc[~df["week_number"].isin([10, 11])].reset_index(drop=True)

    coverage = analyze_temporal_coverage(gapped_df)
    periods_df, seq_summary = build_sequential_week_index(gapped_df)
    transitions = analyze_temporal_transitions(gapped_df)

    # No artificial rows inserted
    assert len(periods_df) == 50
    assert coverage["missing_year_week_periods"]["count"] == 2
    assert coverage["missing_year_week_periods"]["periods"] == ["2014-W10", "2014-W11"]
    assert seq_summary["is_strictly_contiguous"] is False
    assert seq_summary["missing_sequential_indices"] == [9, 10]
    assert transitions["sequential_gaps_count"] == 1
    assert transitions["sequential_gaps"][0]["from_year_week"] == "2014-W09"
    assert transitions["sequential_gaps"][0]["to_year_week"] == "2014-W12"
    assert transitions["sequential_gaps"][0]["missing_weeks_count"] == 2


def test_duplicate_year_week_periods_detected_both_ungrouped_and_grouped() -> None:
    # Ungrouped single series with duplicated week 2
    ungrouped = pd.DataFrame(
        {
            "Year_Week": ["2014-w1", "2014-w2", "2014-w2"],
            "year": [2014, 2014, 2014],
            "week": ["w1", "w2", "w2"],
        }
    )
    cov_ungrouped = analyze_temporal_coverage(ungrouped)
    assert cov_ungrouped["duplicate_year_week_periods"]["duplicate_detection_scope"] == "global_year_week"
    assert cov_ungrouped["duplicate_year_week_periods"]["within_series_or_unkeyed_duplicate_count"] == 1
    assert cov_ungrouped["duplicate_year_week_periods"]["sample_duplicates"] == [
        {"year_week": "2014-W02"}
    ]

    # Grouped series with duplicate within Colombo/TOMATOES
    grouped = pd.DataFrame(
        {
            "Year_Week": ["2014-w1", "2014-w1", "2014-w1"],
            "year": [2014, 2014, 2014],
            "week": ["w1", "w1", "w1"],
            "retail_market": ["Colombo", "Colombo", "Kandy"],
            "vegetable_type": ["TOMATOES", "TOMATOES", "TOMATOES"],
        }
    )
    cov_grouped = analyze_temporal_coverage(grouped)
    assert (
        cov_grouped["duplicate_year_week_periods"]["duplicate_detection_scope"]
        == "within_(year_week, retail_market, vegetable_type)"
    )
    assert cov_grouped["duplicate_year_week_periods"]["within_series_or_unkeyed_duplicate_count"] == 1


def test_invalid_week_numbers_and_temporal_combinations_raise_errors() -> None:
    base = _make_full_year_df(year=2014, num_weeks=3)

    # Week out of range (w0 and w53 under 52-week convention)
    bad_w0 = base.copy()
    bad_w0.loc[0, "week"] = "w0"
    bad_w0.loc[0, "Year_Week"] = "2014-w0"
    with pytest.raises(InvalidDatasetError, match="out of valid range"):
        validate_temporal_fields(bad_w0)

    bad_w53 = base.copy()
    bad_w53.loc[0, "week"] = "w53"
    bad_w53.loc[0, "Year_Week"] = "2014-w53"
    with pytest.raises(InvalidDatasetError, match="out of valid range"):
        validate_temporal_fields(bad_w53)

    # Non-numeric week string
    bad_fmt = base.copy()
    bad_fmt.loc[0, "week"] = "wk1"
    with pytest.raises(InvalidDatasetError, match="Invalid week format"):
        validate_temporal_fields(bad_fmt)

    # Inconsistent Year_Week vs (year, week)
    bad_yw = base.copy()
    bad_yw.loc[1, "Year_Week"] = "2015-w2"
    with pytest.raises(InvalidDatasetError, match="Inconsistent Year_Week"):
        validate_temporal_fields(bad_yw)

    # Inconsistent week_number column
    bad_wn = base.copy()
    bad_wn["week_number"] = [1, 9, 3]
    with pytest.raises(InvalidDatasetError, match="inconsistent with 'week'"):
        validate_temporal_fields(bad_wn)

    # Out-of-range year
    bad_year = base.copy()
    bad_year.loc[0, "year"] = 1800
    bad_year.loc[0, "Year_Week"] = "1800-w1"
    with pytest.raises(InvalidDatasetError, match="Out-of-range year"):
        validate_temporal_fields(bad_year)


def test_incorrect_chronological_ordering_is_flagged_and_sorting_is_reproducible() -> None:
    unsorted_df = pd.DataFrame(
        {
            "Year_Week": ["2014-w3", "2014-w1", "2014-w2"],
            "year": [2014, 2014, 2014],
            "week": ["w3", "w1", "w2"],
            "retail_market": ["Colombo", "Colombo", "Colombo"],
            "vegetable_type": ["TOMATOES", "TOMATOES", "TOMATOES"],
            "retail_price": [130.0, 110.0, 120.0],
        }
    )
    order_info = check_chronological_order(unsorted_df)
    assert order_info["is_chronologically_ordered"] is False
    assert order_info["out_of_order_transitions"] == 1

    val_info = validate_temporal_fields(unsorted_df)
    assert val_info["reproducible_chronological_sort"] is True
    assert val_info["full_row_equality_verified"] is True

    # Duplicate sort keys with differing non-key payload columns must still sort
    # into the exact same complete row order across shuffled permutations.
    dup_key_df = pd.DataFrame(
        {
            "Year_Week": ["2014-w2", "2014-w1", "2014-w1", "2014-w1"],
            "year": [2014, 2014, 2014, 2014],
            "week": ["w2", "w1", "w1", "w1"],
            "retail_market": ["Colombo", "Colombo", "Colombo", "Kandy"],
            "vegetable_type": ["TOMATOES", "TOMATOES", "TOMATOES", "BEANS"],
            "retail_price": [150.0, 200.0, 100.0, 90.0],
            "mean_farmer_price": [95.0, 120.0, 60.0, 50.0],
        }
    )
    dup_val = validate_temporal_fields(dup_key_df)
    assert dup_val["duplicate_primary_sort_key_rows"] == 2
    assert "retail_price" in dup_val["tie_breaker_keys_applied"]
    assert dup_val["reproducible_chronological_sort"] is True
    assert dup_val["full_row_equality_verified"] is True

    sorted_orig, _ = sort_chronologically_deterministic(dup_key_df)
    sorted_shuf, _ = sort_chronologically_deterministic(
        dup_key_df.sample(frac=1.0, random_state=99).reset_index(drop=True)
    )
    assert sorted_orig.equals(sorted_shuf)
    # Intended panel order (BEANS/Kandy then TOMATOES/Colombo w1 [100.0, 200.0] then w2)
    assert sorted_orig["vegetable_type"].tolist() == ["BEANS", "TOMATOES", "TOMATOES", "TOMATOES"]
    assert sorted_orig["retail_price"].tolist() == [90.0, 100.0, 200.0, 150.0]


def test_year_boundary_transitions_capture_53_week_iso_14_day_step() -> None:
    # 2014-w52 -> 2015-w01 (7 days) and 2015-w52 -> 2016-w01 (14 days because 2015 has 53 ISO weeks)
    boundary_df = pd.DataFrame(
        {
            "Year_Week": ["2014-w52", "2015-w1", "2015-w52", "2016-w1"],
            "year": [2014, 2015, 2015, 2016],
            "week": ["w52", "w1", "w52", "w1"],
            "week_start_date": ["2014-12-22", "2014-12-29", "2015-12-21", "2016-01-04"],
        }
    )
    transitions = analyze_temporal_transitions(boundary_df)
    assert transitions["year_boundary_transitions_count"] == 2
    t0, t1 = transitions["year_boundary_transitions"]
    assert t0["from_year_week"] == "2014-W52"
    assert t0["to_year_week"] == "2015-W01"
    assert t0["sequential_step"] == 1
    assert t0["calendar_days_diff"] == 7

    assert t1["from_year_week"] == "2015-W52"
    assert t1["to_year_week"] == "2016-W01"
    assert t1["sequential_step"] == 1
    assert t1["calendar_days_diff"] == 14

    cal = transitions["calendar_date_intervals"]
    assert cal["irregular_calendar_transitions_count"] == 1
    assert cal["irregular_calendar_transitions"][0]["calendar_days_diff"] == 14


def test_run_temporal_analysis_json_source_preservation_and_cli(tmp_path: Path) -> None:
    df = _make_full_year_df(year=2013, num_weeks=4)
    csv_path = tmp_path / "synthetic_cleaned.csv"
    df.to_csv(csv_path, index=False)
    sha_before = compute_file_sha256(csv_path)
    out_dir = tmp_path / "eda_out"

    report, report_path = run_temporal_analysis(csv_path=csv_path, output_dir=out_dir)
    assert report_path == out_dir / "temporal_coverage_report.json"
    assert report_path.is_file()
    assert compute_file_sha256(csv_path) == sha_before
    assert report["source"]["source_unmodified"] is True

    parsed = json.loads(report_path.read_text(encoding="utf-8"))
    assert parsed["observed_weekly_period_count"] == 4

    # CLI execution (success + missing input error)
    repo_root = Path(__file__).resolve().parent.parent
    cli_script = repo_root / "experiments" / "run_temporal_analysis.py"

    ok_proc = subprocess.run(
        [
            sys.executable,
            str(cli_script),
            "--input",
            str(csv_path),
            "--output-dir",
            str(tmp_path / "cli_eda"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ok_proc.returncode == 0
    assert "Observed Weekly Periods: 4 / 52" in ok_proc.stdout
    assert (tmp_path / "cli_eda" / "temporal_coverage_report.json").is_file()

    err_proc = subprocess.run(
        [
            sys.executable,
            str(cli_script),
            "--input",
            str(tmp_path / "missing.csv"),
            "--output-dir",
            str(tmp_path / "cli_eda"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert err_proc.returncode == 1
    assert "Error:" in err_proc.stderr

    with pytest.raises(DatasetFileNotFoundError):
        run_temporal_analysis(tmp_path / "missing.csv", output_dir=out_dir)
