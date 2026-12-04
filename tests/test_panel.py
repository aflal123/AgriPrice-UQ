"""Automated tests for Panel Completeness Analysis (Increment 2) using synthetic data."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pandas as pd
import pytest

from agriprice_uq.data import (
    DatasetFileNotFoundError,
    ELIGIBILITY_COMPLETE,
    ELIGIBILITY_COMPLETELY_MISSING,
    ELIGIBILITY_HIGHLY_INCOMPLETE,
    ELIGIBILITY_PARTIAL,
    EmptyDatasetError,
    EligibilityThresholds,
    InvalidDatasetError,
    PANEL_ANALYSIS_VERSION,
    analyze_panel_dataframe,
    compute_file_sha256,
    run_panel_analysis,
)


def _make_synthetic_panel(
    num_weeks: int = 4,
    year: int = 2013,
) -> pd.DataFrame:
    rows = []
    for veg in ("CARROT", "TOMATOES"):
        for mkt in ("Colombo", "Kandy"):
            for wk in range(1, num_weeks + 1):
                rows.append(
                    {
                        "Year_Week": f"{year}-w{wk}",
                        "year": year,
                        "week": f"w{wk}",
                        "retail_market": mkt,
                        "vegetable_type": veg,
                        "mean_farmer_price": 50.0 + wk,
                        "retail_price": 90.0 + wk,
                        "week_number": wk,
                        "year_week": f"{year}-W{wk:02d}",
                    }
                )
    return pd.DataFrame(rows)


def test_complete_panel_reports_full_availability() -> None:
    df = _make_synthetic_panel(num_weeks=52, year=2014)
    report, panel_df, farmer_df, retail_df = analyze_panel_dataframe(
        df, source_name="complete_panel.csv"
    )

    assert report["panel_analysis_version"] == PANEL_ANALYSIS_VERSION
    assert report["panel_dimensions"]["num_unique_vegetables"] == 2
    assert report["panel_dimensions"]["num_unique_markets"] == 2
    assert report["panel_dimensions"]["observed_series_count"] == 4
    assert report["panel_dimensions"]["observations_per_series"] == {
        "min": 52,
        "max": 52,
        "mean": 52.0,
        "median": 52.0,
    }
    assert report["coverage_statistics"]["fully_complete_continuous_series_count"] == 4
    assert report["duplicate_key_findings"]["duplicate_count"] == 0
    assert report["farmer_price_availability"]["missing_observations"] == 0
    assert report["retail_price_availability"]["missing_observations"] == 0
    assert (panel_df["is_sequence_continuous"]).all()
    assert (farmer_df["eligibility_category"] == ELIGIBILITY_COMPLETE).all()
    assert (retail_df["eligibility_category"] == ELIGIBILITY_COMPLETE).all()


def test_farmer_price_partial_highly_incomplete_and_completely_missing_series() -> None:
    df = _make_synthetic_panel(num_weeks=6, year=2014)

    # 1) CARROT / Colombo: 100% completely missing farmer prices
    df.loc[
        (df["vegetable_type"] == "CARROT") & (df["retail_market"] == "Colombo"),
        "mean_farmer_price",
    ] = float("nan")

    # 2) TOMATOES / Colombo: 4 of 6 missing (66.67% >= 50% -> highly incomplete);
    # observed only at weeks 2 and 3 -> longest missing run = 3 (weeks 4,5,6).
    mask_tom_col = (df["vegetable_type"] == "TOMATOES") & (df["retail_market"] == "Colombo")
    df.loc[mask_tom_col & df["week_number"].isin([1, 4, 5, 6]), "mean_farmer_price"] = float("nan")

    # 3) TOMATOES / Kandy: 2 of 6 missing (33.33% < 50% -> partially missing), weeks 2..3
    mask_tom_kan = (df["vegetable_type"] == "TOMATOES") & (df["retail_market"] == "Kandy")
    df.loc[mask_tom_kan & df["week_number"].isin([2, 3]), "mean_farmer_price"] = float("nan")

    # 4) CARROT / Kandy: missing retail_price at week 5 (farmer stays complete!)
    mask_car_kan = (df["vegetable_type"] == "CARROT") & (df["retail_market"] == "Kandy")
    df.loc[mask_car_kan & (df["week_number"] == 5), "retail_price"] = float("nan")

    report, _, farmer_df, retail_df = analyze_panel_dataframe(
        df, thresholds=EligibilityThresholds(highly_incomplete_missing_pct=50.0)
    )

    f_idx = farmer_df.set_index(["vegetable_type", "retail_market"])
    assert f_idx.loc[("CARROT", "Colombo"), "eligibility_category"] == ELIGIBILITY_COMPLETELY_MISSING
    assert bool(f_idx.loc[("CARROT", "Colombo"), "is_completely_missing"]) is True
    assert pd.isna(f_idx.loc[("CARROT", "Colombo"), "first_observed_period"])
    assert f_idx.loc[("CARROT", "Colombo"), "longest_consecutive_missing_observations"] == 6

    assert f_idx.loc[("TOMATOES", "Colombo"), "eligibility_category"] == ELIGIBILITY_HIGHLY_INCOMPLETE
    assert f_idx.loc[("TOMATOES", "Colombo"), "first_observed_period"] == "2014-W02"
    assert f_idx.loc[("TOMATOES", "Colombo"), "last_observed_period"] == "2014-W03"
    assert f_idx.loc[("TOMATOES", "Colombo"), "longest_consecutive_missing_observations"] == 3

    assert f_idx.loc[("TOMATOES", "Kandy"), "eligibility_category"] == ELIGIBILITY_PARTIAL
    assert bool(f_idx.loc[("TOMATOES", "Kandy"), "is_partially_observed"]) is True
    assert f_idx.loc[("TOMATOES", "Kandy"), "longest_consecutive_missing_observations"] == 2

    # Retail price availability must remain completely separate from farmer price.
    r_idx = retail_df.set_index(["vegetable_type", "retail_market"])
    assert r_idx.loc[("CARROT", "Colombo"), "eligibility_category"] == ELIGIBILITY_COMPLETE
    assert r_idx.loc[("CARROT", "Kandy"), "eligibility_category"] == ELIGIBILITY_PARTIAL
    assert r_idx.loc[("CARROT", "Kandy"), "missing_observations"] == 1
    assert report["retail_price_availability"]["missing_observations"] == 1
    assert (
        report["research_eligibility_classifications"][
            "structurally_continuous_and_both_targets_complete_count"
        ]
        == 0
    )


def test_missing_weekly_periods_and_duplicate_panel_keys_are_reported() -> None:
    # Full year 2014 (52 weeks) for 2 series, then remove internal week 10 for CARROT/Colombo
    # and duplicate week 5 for TOMATOES/Kandy, and drop CARROT/Kandy completely (not Cartesian-assumed).
    df = _make_synthetic_panel(num_weeks=52, year=2014)
    df = df.loc[
        ~((df["vegetable_type"] == "CARROT") & (df["retail_market"] == "Kandy"))
    ].reset_index(drop=True)
    df = df.loc[
        ~((df["vegetable_type"] == "CARROT") & (df["retail_market"] == "Colombo") & (df["week_number"] == 10))
    ].reset_index(drop=True)
    dup_row = df.loc[
        (df["vegetable_type"] == "TOMATOES") & (df["retail_market"] == "Kandy") & (df["week_number"] == 5)
    ]
    df = pd.concat([df, dup_row], ignore_index=True)

    report, panel_df, farmer_df, _ = analyze_panel_dataframe(df)

    # Observed vs theoretical Cartesian distinction
    assert report["panel_dimensions"]["observed_series_count"] == 3
    assert report["panel_dimensions"]["theoretical_cartesian_combinations"] == 4
    assert report["panel_dimensions"]["unobserved_cartesian_combinations_count"] == 1

    # Duplicate key reported without crashing
    assert report["duplicate_key_findings"]["duplicate_count"] == 1

    p_idx = panel_df.set_index(["vegetable_type", "retail_market"])
    assert p_idx.loc[("CARROT", "Colombo"), "missing_weekly_periods"] == 1
    assert bool(p_idx.loc[("CARROT", "Colombo"), "is_observed_sequence_continuous"]) is False
    assert bool(p_idx.loc[("CARROT", "Colombo"), "is_sequence_continuous"]) is False

    assert p_idx.loc[("TOMATOES", "Kandy"), "duplicate_periods"] == 1
    assert bool(p_idx.loc[("TOMATOES", "Kandy"), "is_sequence_continuous"]) is False

    # Longest consecutive missing run is marked not reliably measurable when structural
    # gaps or duplicate periods exist.
    f_idx = farmer_df.set_index(["vegetable_type", "retail_market"])
    assert bool(f_idx.loc[("CARROT", "Colombo"), "longest_missing_measurable"]) is False
    assert pd.isna(f_idx.loc[("CARROT", "Colombo"), "longest_consecutive_missing_observations"])
    assert bool(f_idx.loc[("TOMATOES", "Kandy"), "longest_missing_measurable"]) is False
    assert pd.isna(f_idx.loc[("TOMATOES", "Kandy"), "longest_consecutive_missing_observations"])


def test_invalid_panel_identifiers_thresholds_and_empty_inputs() -> None:
    base = _make_synthetic_panel(num_weeks=2, year=2014)

    bad_mkt = base.copy()
    bad_mkt.loc[0, "retail_market"] = "   "
    with pytest.raises(InvalidDatasetError, match="empty/whitespace-only"):
        analyze_panel_dataframe(bad_mkt)

    missing_veg = base.copy()
    missing_veg.loc[0, "vegetable_type"] = None
    with pytest.raises(InvalidDatasetError, match="missing values"):
        analyze_panel_dataframe(missing_veg)

    with pytest.raises(InvalidDatasetError, match="Missing required panel"):
        analyze_panel_dataframe(base.drop(columns=["retail_market"]))

    with pytest.raises(InvalidDatasetError, match="between 0 and 100"):
        EligibilityThresholds(highly_incomplete_missing_pct=100.0)

    with pytest.raises(InvalidDatasetError, match="empty DataFrame"):
        analyze_panel_dataframe(pd.DataFrame())


def test_outputs_source_preservation_and_cli_execution(tmp_path: Path) -> None:
    df = _make_synthetic_panel(num_weeks=4, year=2014)
    df.loc[0, "mean_farmer_price"] = float("nan")
    csv_path = tmp_path / "synthetic_cleaned.csv"
    df.to_csv(csv_path, index=False)
    sha_before = compute_file_sha256(csv_path)

    out_dir = tmp_path / "eda_panel"
    report, paths = run_panel_analysis(csv_path=csv_path, output_dir=out_dir)

    assert compute_file_sha256(csv_path) == sha_before
    assert report["source"]["source_unmodified"] is True

    expected_files = {
        "report_json": out_dir / "panel_completeness_report.json",
        "panel_series_csv": out_dir / "panel_series_summary.csv",
        "missing_farmer_csv": out_dir / "missing_farmer_price_analysis.csv",
        "missing_retail_csv": out_dir / "missing_retail_price_analysis.csv",
        "summary_md": out_dir / "panel_analysis_summary.md",
    }
    assert paths == expected_files
    for p in expected_files.values():
        assert p.is_file()

    parsed_json = json.loads(paths["report_json"].read_text(encoding="utf-8"))
    assert parsed_json["panel_dimensions"]["observed_series_count"] == 4
    assert len(pd.read_csv(paths["panel_series_csv"])) == 4
    assert len(pd.read_csv(paths["missing_farmer_csv"])) == 4
    assert len(pd.read_csv(paths["missing_retail_csv"])) == 4
    assert "Panel Completeness" in paths["summary_md"].read_text(encoding="utf-8")

    # CLI execution
    repo_root = Path(__file__).resolve().parent.parent
    cli_script = repo_root / "experiments" / "run_panel_analysis.py"

    ok_proc = subprocess.run(
        [
            sys.executable,
            str(cli_script),
            "--input",
            str(csv_path),
            "--output-dir",
            str(tmp_path / "cli_panel"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ok_proc.returncode == 0
    assert "AgriPrice-UQ Panel Completeness Analysis" in ok_proc.stdout
    assert (tmp_path / "cli_panel" / "panel_completeness_report.json").is_file()

    err_proc = subprocess.run(
        [
            sys.executable,
            str(cli_script),
            "--input",
            str(tmp_path / "missing.csv"),
            "--output-dir",
            str(tmp_path / "cli_panel"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert err_proc.returncode == 1
    assert "Error:" in err_proc.stderr

    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_bytes(b"")
    with pytest.raises(EmptyDatasetError):
        run_panel_analysis(empty_csv, output_dir=out_dir)

    with pytest.raises(DatasetFileNotFoundError):
        run_panel_analysis(tmp_path / "missing.csv", output_dir=out_dir)
