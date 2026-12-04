"""Automated tests for the Milestone 3 data preprocessing pipeline using synthetic data."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pandas as pd
import pytest

from agriprice_uq.data import (
    DatasetFileNotFoundError,
    EmptyDatasetError,
    InvalidDatasetError,
    PREPROCESSING_VERSION,
    apply_missing_value_strategy,
    compute_file_sha256,
    preprocess_dataframe,
    run_preprocessing_pipeline,
)


def _synthetic_csv_text() -> str:
    # Includes trailing commas (Unnamed: 15), unpadded weeks (w10 before w2),
    # extra categorical whitespace, missing farmer price, and a 100%-missing group.
    return (
        "Year_Week,year,week,retail_market,code,vegetable_type,no_of_holidays,"
        "vegetable_zone,seasonality,lanka_auto_diesel_price,"
        "mean_apparent_temperature,rain_sum,usd_exchange_rate,"
        "mean_farmer_price,retail_price,\n"
        "2013-w10,2013,w10, Colombo ,302,TOMATOES,0,UP Country,Maha Season,"
        "115.0,27.5,12.0,127.0,90.0,150.0,\n"
        "2013-w1,2013,w1,Colombo,302,TOMATOES,1,UP Country,Maha Season,"
        "115.0,26.5,20.0,126.5,,140.0,\n"
        "2013-w2,2013,w2,Colombo,302,TOMATOES,0,UP Country,Maha Season,"
        "115.0,26.8,10.0,126.8,80.0,145.0,\n"
        "2013-w3,2013,w3,Colombo,302,TOMATOES,0,UP Country,Maha Season,"
        "115.0,27.0,5.0,126.9,,148.0,\n"
        "2013-w1,2013,w1,Anuradhapura,302,TOMATOES,1,UP Country,Maha Season,"
        "115.0,28.5,15.0,126.5,,130.0,\n"
        "2013-w2,2013,w2,Anuradhapura,302,TOMATOES,0,UP Country,Maha Season,"
        "115.0,28.8,8.0,126.8,,135.0,\n"
    )


def _write_csv(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def test_pipeline_preserve_strategy_outputs_and_source_integrity(tmp_path: Path) -> None:
    raw_text = _synthetic_csv_text()
    csv_path = _write_csv(tmp_path / "synthetic_raw.csv", raw_text)
    sha_before = compute_file_sha256(csv_path)
    out_dir = tmp_path / "processed"

    cleaned_df, report, output_paths = run_preprocessing_pipeline(
        csv_path=csv_path,
        output_dir=out_dir,
        missing_strategy="preserve",
    )

    # Raw CSV must remain byte-for-byte identical.
    assert csv_path.read_text(encoding="utf-8") == raw_text
    assert compute_file_sha256(csv_path) == sha_before
    assert report["source"]["sha256_before"] == sha_before
    assert report["source"]["sha256_after"] == sha_before
    assert report["source"]["source_unmodified"] is True

    # Outputs exist and report is valid JSON.
    assert output_paths["cleaned_csv"] == out_dir / "agricultural_prices_cleaned.csv"
    assert output_paths["report_json"] == out_dir / "preprocessing_report.json"
    assert output_paths["log_csv"] == out_dir / "preprocessing_log.csv"
    for path in output_paths.values():
        assert path.is_file()

    parsed_report = json.loads(output_paths["report_json"].read_text(encoding="utf-8"))
    assert parsed_report["preprocessing_version"] == PREPROCESSING_VERSION
    assert parsed_report["cleaning"]["dropped_empty_columns"] == ["Unnamed: 15"]
    assert parsed_report["cleaning"]["categorical_whitespace_fixes"]["retail_market"] == 1
    assert parsed_report["validation"]["status"] == "passed"

    # Empty trailing-comma column removed; temporal and indicator columns added.
    assert "Unnamed: 15" not in cleaned_df.columns
    assert {"week_number", "year_week", "week_start_date", "mean_farmer_price_is_imputed"}.issubset(
        cleaned_df.columns
    )

    # Sorted chronologically within (vegetable_type, retail_market): Anuradhapura w1, w2 then Colombo w1, w2, w3, w10.
    colombo_weeks = cleaned_df.loc[
        cleaned_df["retail_market"] == "Colombo", "week_number"
    ].tolist()
    assert colombo_weeks == [1, 2, 3, 10]

    # Preserve strategy leaves all 4 missing farmer prices untouched and marks none imputed.
    assert parsed_report["missing_value_handling"]["missing_before"] == 4
    assert parsed_report["missing_value_handling"]["missing_after"] == 4
    assert parsed_report["missing_value_handling"]["num_imputed"] == 0
    assert not cleaned_df["mean_farmer_price_is_imputed"].any()

    # Processing log CSV has recorded all pipeline steps.
    log_df = pd.read_csv(output_paths["log_csv"])
    assert len(log_df) >= 7
    assert "drop_empty_unnamed_columns" in log_df["action"].tolist()


def test_configurable_missing_strategies_avoid_future_leakage(tmp_path: Path) -> None:
    csv_path = _write_csv(tmp_path / "synthetic_raw.csv", _synthetic_csv_text())
    raw_df = pd.read_csv(csv_path)

    # 1) Causal forward-fill: fills Colombo w3 from w2 (80.0), but NEVER backfills
    # Colombo w1 from w2, and leaves 100%-missing Anuradhapura untouched.
    ffill_df, ffill_report, _ = preprocess_dataframe(raw_df, missing_strategy="group_ffill")
    colombo_rows = ffill_df.loc[ffill_df["retail_market"] == "Colombo"].set_index("week_number")
    assert pd.isna(colombo_rows.loc[1, "mean_farmer_price"])
    assert colombo_rows.loc[1, "mean_farmer_price_is_imputed"] == False  # noqa: E712
    assert colombo_rows.loc[3, "mean_farmer_price"] == pytest.approx(80.0)
    assert colombo_rows.loc[3, "mean_farmer_price_is_imputed"] == True  # noqa: E712
    assert ffill_df.loc[ffill_df["retail_market"] == "Anuradhapura", "mean_farmer_price"].isna().all()
    assert ffill_report["missing_value_handling"]["num_imputed"] == 1
    assert ffill_report["missing_value_handling"]["missing_after"] == 3

    # 2) Group median: fills Colombo w1 & w3 with median(80, 90)=85.0; Anuradhapura remains NaN.
    med_df, med_report, _ = preprocess_dataframe(raw_df, missing_strategy="group_median")
    colombo_med = med_df.loc[med_df["retail_market"] == "Colombo"].set_index("week_number")
    assert colombo_med.loc[1, "mean_farmer_price"] == pytest.approx(85.0)
    assert colombo_med.loc[3, "mean_farmer_price"] == pytest.approx(85.0)
    assert med_report["missing_value_handling"]["num_imputed"] == 2
    assert med_report["missing_value_handling"]["missing_after"] == 2

    # 3) Exclude missing: drops the 4 rows with missing mean_farmer_price.
    excl_df, excl_report, _ = preprocess_dataframe(raw_df, missing_strategy="exclude_missing")
    assert len(excl_df) == 2
    assert excl_report["missing_value_handling"]["num_excluded"] == 4
    assert excl_report["missing_value_handling"]["missing_after"] == 0


def test_non_empty_unnamed_column_is_not_dropped(tmp_path: Path) -> None:
    df = pd.read_csv(_write_csv(tmp_path / "synthetic_raw.csv", _synthetic_csv_text()))
    df.loc[0, "Unnamed: 15"] = 99.9
    with pytest.raises(InvalidDatasetError, match="non-null values"):
        preprocess_dataframe(df)


def test_duplicate_panel_keys_and_invalid_dates_raise_errors(tmp_path: Path) -> None:
    base_df = pd.read_csv(_write_csv(tmp_path / "synthetic_raw.csv", _synthetic_csv_text()))

    # Duplicate panel key (Year_Week, retail_market, vegetable_type)
    dup_df = pd.concat([base_df, base_df.iloc[[1]]], ignore_index=True)
    with pytest.raises(InvalidDatasetError, match="duplicate panel keys"):
        preprocess_dataframe(dup_df)

    # Duplicate panel key via case difference ("2013-w1" vs "2013-W1")
    dup_case_df = base_df.copy()
    dup_case_df.loc[0, "Year_Week"] = "2013-W1"
    dup_case_df.loc[0, "week"] = "W1"
    with pytest.raises(InvalidDatasetError, match="duplicate panel keys"):
        preprocess_dataframe(dup_case_df)

    # Inconsistent Year_Week vs (year, week)
    bad_yw_df = base_df.copy()
    bad_yw_df.loc[0, "Year_Week"] = "2014-w10"
    with pytest.raises(InvalidDatasetError, match="Inconsistent Year_Week"):
        preprocess_dataframe(bad_yw_df)

    # Invalid week format
    bad_week_df = base_df.copy()
    bad_week_df.loc[0, "week"] = "week10"
    with pytest.raises(InvalidDatasetError, match="Invalid week format"):
        preprocess_dataframe(bad_week_df)

    # Invalid ISO week (2019 has 52 ISO weeks, not 53)
    bad_iso_df = base_df.copy()
    bad_iso_df.loc[0, "year"] = 2019
    bad_iso_df.loc[0, "week"] = "w53"
    bad_iso_df.loc[0, "Year_Week"] = "2019-w53"
    with pytest.raises(InvalidDatasetError, match="Invalid ISO calendar week"):
        preprocess_dataframe(bad_iso_df)


def test_dtype_and_invalid_input_validation(tmp_path: Path) -> None:
    base_df = pd.read_csv(_write_csv(tmp_path / "synthetic_raw.csv", _synthetic_csv_text()))

    # Missing required column
    with pytest.raises(InvalidDatasetError, match="Missing required dataset columns"):
        preprocess_dataframe(base_df.drop(columns=["retail_price"]))

    # Non-numeric retail_price
    bad_float_df = base_df.copy()
    bad_float_df["retail_price"] = bad_float_df["retail_price"].astype(object)
    bad_float_df.loc[0, "retail_price"] = "bad_price"
    with pytest.raises(InvalidDatasetError, match="non-numeric values"):
        preprocess_dataframe(bad_float_df)

    # Missing integer column value
    bad_int_df = base_df.copy()
    bad_int_df.loc[0, "no_of_holidays"] = float("nan")
    with pytest.raises(InvalidDatasetError, match="missing values"):
        preprocess_dataframe(bad_int_df)

    # Invalid strategy / max_ffill_gap
    with pytest.raises(InvalidDatasetError, match="Unsupported missing-value strategy"):
        preprocess_dataframe(base_df, missing_strategy="mean")  # type: ignore[arg-type]

    with pytest.raises(InvalidDatasetError, match="max_ffill_gap"):
        preprocess_dataframe(base_df, missing_strategy="group_ffill", max_ffill_gap=0)

    # Empty/whitespace-only or missing categorical key must fail explicitly
    empty_cat_df = base_df.copy()
    empty_cat_df.loc[0, "retail_market"] = "   "
    with pytest.raises(InvalidDatasetError, match="empty/whitespace-only"):
        preprocess_dataframe(empty_cat_df)

    missing_cat_df = base_df.copy()
    missing_cat_df.loc[0, "vegetable_type"] = None
    with pytest.raises(InvalidDatasetError, match="missing values"):
        preprocess_dataframe(missing_cat_df)

    # Standalone group_ffill on an unsorted DataFrame must still avoid future leakage
    unsorted_df = pd.DataFrame(
        {
            "vegetable_type": ["TOMATOES", "TOMATOES", "TOMATOES"],
            "retail_market": ["Colombo", "Colombo", "Colombo"],
            "year": [2013, 2013, 2013],
            "week_number": [3, 1, 2],
            "mean_farmer_price": [float("nan"), float("nan"), 80.0],
        }
    )
    ffill_standalone, _ = apply_missing_value_strategy(
        unsorted_df, strategy="group_ffill"
    )
    # Row at week 3 gets 80.0 from week 2; row at week 1 stays NaN (never backfilled from week 2).
    assert ffill_standalone.loc[0, "mean_farmer_price"] == pytest.approx(80.0)
    assert pd.isna(ffill_standalone.loc[1, "mean_farmer_price"])

    # Empty DataFrame and missing CSV
    with pytest.raises(InvalidDatasetError, match="empty DataFrame"):
        preprocess_dataframe(pd.DataFrame())

    with pytest.raises(DatasetFileNotFoundError):
        run_preprocessing_pipeline(tmp_path / "does_not_exist.csv", output_dir=tmp_path / "out")

    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_bytes(b"")
    with pytest.raises(EmptyDatasetError):
        run_preprocessing_pipeline(empty_csv, output_dir=tmp_path / "out")


def test_cli_script_runs_and_handles_errors(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    script_path = repo_root / "experiments" / "run_preprocessing.py"

    csv_path = _write_csv(tmp_path / "cli_input.csv", _synthetic_csv_text())
    out_dir = tmp_path / "cli_processed"

    ok_proc = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--input",
            str(csv_path),
            "--output-dir",
            str(out_dir),
            "--missing-strategy",
            "preserve",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ok_proc.returncode == 0
    assert "Validation Status: passed" in ok_proc.stdout
    assert (out_dir / "agricultural_prices_cleaned.csv").is_file()
    assert (out_dir / "preprocessing_report.json").is_file()
    assert (out_dir / "preprocessing_log.csv").is_file()

    err_proc = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--input",
            str(tmp_path / "nonexistent.csv"),
            "--output-dir",
            str(out_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert err_proc.returncode == 1
    assert "Error:" in err_proc.stderr
