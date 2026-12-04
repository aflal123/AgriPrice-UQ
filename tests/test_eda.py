"""Automated tests for Exploratory Data Analysis (EDA) using synthetic datasets."""

from __future__ import annotations

from datetime import date
import json
from pathlib import Path
import subprocess
import sys

import pandas as pd
import pytest

from agriprice_uq.data.eda import _compute_shared_histogram_bins
from agriprice_uq.data import (
    DatasetFileNotFoundError,
    EDA_VERSION,
    EmptyDatasetError,
    InvalidDatasetError,
    analyze_eda_dataframe,
    compute_descriptive_statistics,
    compute_farmer_retail_relationships,
    compute_file_sha256,
    compute_price_trends,
    compute_seasonality_analysis,
    compute_volatility_analysis,
    detect_price_outliers_iqr,
    run_eda_pipeline,
)


def _make_synthetic_eda_df(num_weeks: int = 8) -> pd.DataFrame:
    rows = []
    for veg, base_f, base_r in (("CARROT", 60.0, 110.0), ("TOMATOES", 40.0, 80.0)):
        for mkt, mkt_offset in (("Colombo", 5.0), ("Kandy", 0.0)):
            for wk in range(1, num_weeks + 1):
                season = "Maha Season" if wk <= num_weeks // 2 else "Yala Season"
                farmer_val = base_f + mkt_offset + wk * 2.0
                retail_val = base_r + mkt_offset + wk * 3.0
                rows.append(
                    {
                        "Year_Week": f"2014-w{wk}",
                        "year": 2014,
                        "week": f"w{wk}",
                        "retail_market": mkt,
                        "vegetable_type": veg,
                        "seasonality": season,
                        "mean_farmer_price": farmer_val,
                        "retail_price": retail_val,
                        "week_number": wk,
                        "year_week": f"2014-W{wk:02d}",
                        "week_start_date": date.fromisocalendar(2014, wk, 1).isoformat(),
                    }
                )
    return pd.DataFrame(rows)


def test_descriptive_stats_and_missing_preservation() -> None:
    df = _make_synthetic_eda_df(num_weeks=6)
    # Make TOMATOES/Colombo 100% missing farmer price; never impute.
    mask_100 = (df["vegetable_type"] == "TOMATOES") & (df["retail_market"] == "Colombo")
    df.loc[mask_100, "mean_farmer_price"] = float("nan")

    stats_df, summary = compute_descriptive_statistics(df)

    assert summary["overall"]["mean_farmer_price"]["count"] == 18
    assert summary["overall"]["mean_farmer_price"]["missing_count"] == 6
    assert summary["overall"]["retail_price"]["count"] == 24
    assert summary["overall"]["retail_price"]["missing_count"] == 0
    assert "CARROT" in summary["by_vegetable"]["retail_price"]
    assert "Colombo" in summary["by_market"]["retail_price"]

    series_row = stats_df.loc[
        (stats_df["level"] == "series")
        & (stats_df["vegetable_type"] == "TOMATOES")
        & (stats_df["retail_market"] == "Colombo")
        & (stats_df["target"] == "mean_farmer_price")
    ].iloc[0]
    assert series_row["count"] == 0
    assert series_row["missing_count"] == 6
    assert pd.isna(series_row["mean"])


def test_trends_seasonality_and_volatility_calculations() -> None:
    df = _make_synthetic_eda_df(num_weeks=8)
    trends = compute_price_trends(df)
    assert len(trends["weekly_trends_df"]) == 8
    assert len(trends["yearly_trends"]) == 1
    assert trends["yearly_trends"][0]["year"] == 2014

    season = compute_seasonality_analysis(df)
    assert len(season["weekly_seasonal_profile"]) == 8
    assert len(season["agricultural_season_comparison"]) == 2
    assert season["monthly_from_iso_proxy_available"] is True

    vol = compute_volatility_analysis(df, rolling_window=4)
    assert vol["rolling_window_weeks"] == 4
    assert len(vol["by_vegetable"]) == 2
    assert len(vol["by_market"]) == 2
    # Linear step of +3.0/week over 4 consecutive weeks -> rolling std = std([0,3,6,9]) = sqrt(15) ~ 3.873
    assert vol["by_vegetable"][0]["retail_mean_rolling_std"] == pytest.approx(3.873, abs=1e-2)


def test_volatility_distinguishes_temporal_from_cross_sectional_variation() -> None:
    # Constant prices over time within each market (temporal std = 0),
    # but Colombo = 200.0 vs Kandy = 100.0 (between-market std > 0, pooled std > 0).
    rows = []
    for mkt, r_price, f_price in (("Colombo", 200.0, 120.0), ("Kandy", 100.0, 60.0)):
        for wk in range(1, 5):
            rows.append(
                {
                    "Year_Week": f"2014-w{wk}",
                    "year": 2014,
                    "week": f"w{wk}",
                    "retail_market": mkt,
                    "vegetable_type": "CARROT",
                    "mean_farmer_price": f_price,
                    "retail_price": r_price,
                    "week_number": wk,
                    "year_week": f"2014-W{wk:02d}",
                }
            )
    df = pd.DataFrame(rows)
    vol = compute_volatility_analysis(df, rolling_window=4)
    veg = vol["by_vegetable"][0]

    assert veg["retail_within_series_mean_std"] == pytest.approx(0.0)
    assert veg["retail_within_series_mean_cv_pct"] == pytest.approx(0.0)
    assert veg["retail_mean_rolling_std"] == pytest.approx(0.0)
    assert veg["retail_between_market_std"] > 0.0
    assert veg["retail_pooled_std"] > 0.0

    # Shared histogram bin edges span combined min..max with uniform width
    edges = _compute_shared_histogram_bins(df["retail_price"], df["mean_farmer_price"], num_bins=10)
    assert len(edges) == 11
    assert edges[0] == pytest.approx(60.0)
    assert edges[-1] == pytest.approx(200.0)
    assert pd.Series(edges).diff().dropna().nunique() == 1


def test_farmer_retail_relationships_and_outlier_flagging() -> None:
    df = _make_synthetic_eda_df(num_weeks=6)
    # Inject: (a) missing farmer price, (b) non-positive farmer price, (c) farmer > retail, (d) extreme retail spike
    df.loc[0, "mean_farmer_price"] = float("nan")
    df.loc[1, "mean_farmer_price"] = 0.0
    df.loc[2, "mean_farmer_price"] = 200.0
    df.loc[2, "retail_price"] = 120.0
    df.loc[3, "retail_price"] = 5000.0

    rel = compute_farmer_retail_relationships(df)
    assert rel["paired_observations_count"] == 23
    assert rel["unpaired_missing_farmer_count"] == 1
    assert rel["invalid_ratio_non_positive_farmer_count"] == 1
    assert rel["farmer_exceeds_retail"]["count"] == 1
    assert rel["overall_correlation"]["pearson_r"] is not None
    assert rel["overall_correlation"]["spearman_rho"] is not None

    outliers = detect_price_outliers_iqr(df, iqr_multiplier=1.5)
    # All observations are preserved intact, spike 5000.0 is flagged.
    assert outliers["observations_removed"] == 0
    assert outliers["global"]["retail_price"]["high_outlier_count"] >= 1


def test_invalid_inputs_raise_clear_errors(tmp_path: Path) -> None:
    df = _make_synthetic_eda_df(num_weeks=4)

    with pytest.raises(InvalidDatasetError, match="rolling_window"):
        compute_volatility_analysis(df, rolling_window=1)

    with pytest.raises(InvalidDatasetError, match="iqr_multiplier"):
        detect_price_outliers_iqr(df, iqr_multiplier=0.0)

    with pytest.raises(InvalidDatasetError, match="empty DataFrame"):
        analyze_eda_dataframe(pd.DataFrame())

    with pytest.raises(InvalidDatasetError, match="Missing required target"):
        analyze_eda_dataframe(df.drop(columns=["retail_price"]))

    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_bytes(b"")
    with pytest.raises(EmptyDatasetError):
        run_eda_pipeline(empty_csv, output_dir=tmp_path / "out")

    with pytest.raises(DatasetFileNotFoundError):
        run_eda_pipeline(tmp_path / "missing.csv", output_dir=tmp_path / "out")


def test_eda_pipeline_outputs_images_and_cli_execution(tmp_path: Path) -> None:
    df = _make_synthetic_eda_df(num_weeks=8)
    df.loc[0, "mean_farmer_price"] = float("nan")
    csv_path = tmp_path / "synthetic_eda.csv"
    df.to_csv(csv_path, index=False)
    sha_before = compute_file_sha256(csv_path)

    out_dir = tmp_path / "eda_outputs"
    report, paths = run_eda_pipeline(csv_path=csv_path, output_dir=out_dir, dpi=120)

    assert report["eda_version"] == EDA_VERSION
    assert report["source"]["source_unmodified"] is True
    assert compute_file_sha256(csv_path) == sha_before

    for key in (
        "descriptive_statistics_csv",
        "price_distribution_png",
        "price_trends_png",
        "volatility_analysis_png",
        "eda_summary_md",
        "eda_report_json",
    ):
        assert paths[key].is_file()
        assert paths[key].stat().st_size > 0

    # PNG magic header check
    for png_key in ("price_distribution_png", "price_trends_png", "volatility_analysis_png"):
        assert paths[png_key].read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    parsed_json = json.loads(paths["eda_report_json"].read_text(encoding="utf-8"))
    assert parsed_json["dataset_dimensions"] == {"num_rows": 32, "num_columns": 11}
    assert len(pd.read_csv(paths["descriptive_statistics_csv"])) > 0

    # CLI execution
    repo_root = Path(__file__).resolve().parent.parent
    cli_script = repo_root / "experiments" / "run_eda.py"

    ok_proc = subprocess.run(
        [
            sys.executable,
            str(cli_script),
            "--input",
            str(csv_path),
            "--output-dir",
            str(tmp_path / "cli_eda"),
            "--dpi",
            "100",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ok_proc.returncode == 0
    assert "AgriPrice-UQ Exploratory Data Analysis" in ok_proc.stdout
    assert (tmp_path / "cli_eda" / "eda_summary.md").is_file()
    assert (tmp_path / "cli_eda" / "price_distribution.png").is_file()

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
