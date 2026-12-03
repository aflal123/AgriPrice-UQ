"""Automated tests for Dataset Audit v0.1 using synthetic datasets."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pandas as pd
import pytest

from agriprice_uq.data import (
    AUDIT_VERSION,
    DatasetFileNotFoundError,
    EmptyDatasetError,
    InvalidDatasetError,
    audit_csv_file,
    audit_dataframe,
    format_audit_summary,
    load_csv_dataset,
    save_audit_report,
)


def _write_synthetic_csv(path: Path, content: str) -> Path:
    path.write_text(content, encoding="utf-8")
    return path


def test_audit_csv_file_reports_all_metrics_and_preserves_source(tmp_path: Path) -> None:
    csv_content = (
        "date,commodity,market,price_lkr,volume_kg\n"
        "2024-01-01,Rice,Dambulla,210.0,100\n"
        "2024-01-01,Rice,Dambulla,210.0,100\n"
        "2024-01-02,Onion,Pettah,,150\n"
        "2024-01-03,Potato,,320.0,\n"
        "2024-01-04,Carrot,Dambulla,400.0,250\n"
    )
    csv_path = _write_synthetic_csv(tmp_path / "synthetic_prices.csv", csv_content)
    output_dir = tmp_path / "audit_outputs"

    report, saved_path = audit_csv_file(csv_path, output_dir=output_dir)

    assert saved_path == output_dir / "synthetic_prices_audit.json"
    assert saved_path.is_file()
    # Source CSV must remain completely unmodified.
    assert csv_path.read_text(encoding="utf-8") == csv_content

    assert report["audit_version"] == AUDIT_VERSION
    assert report["source"] == "synthetic_prices.csv"
    assert report["dimensions"] == {"num_rows": 5, "num_columns": 5}

    column_names = [col["name"] for col in report["columns"]]
    assert column_names == ["date", "commodity", "market", "price_lkr", "volume_kg"]
    assert all("dtype" in col and col["dtype"] for col in report["columns"])

    missing = report["missing_values"]
    assert missing["total_missing_cells"] == 3
    assert missing["total_missing_percentage"] == pytest.approx(12.0)
    assert missing["by_column"]["market"] == {"count": 1, "percentage": 20.0}
    assert missing["by_column"]["price_lkr"] == {"count": 1, "percentage": 20.0}
    assert missing["by_column"]["volume_kg"] == {"count": 1, "percentage": 20.0}
    assert missing["by_column"]["date"] == {"count": 0, "percentage": 0.0}

    duplicates = report["duplicates"]
    assert duplicates["duplicate_row_count"] == 1
    assert duplicates["duplicate_row_percentage"] == pytest.approx(20.0)
    assert duplicates["total_rows_in_duplicate_groups"] == 2
    assert duplicates["sample_duplicate_row_indices"] == [1]

    price_stats = report["numerical_statistics"]["price_lkr"]
    assert price_stats["count"] == 4
    assert price_stats["min"] == pytest.approx(210.0)
    assert price_stats["median"] == pytest.approx(265.0)
    assert price_stats["max"] == pytest.approx(400.0)
    assert price_stats["mean"] == pytest.approx(285.0)

    loaded_json = json.loads(saved_path.read_text(encoding="utf-8"))
    assert loaded_json == report


def test_audit_handles_non_numeric_and_nan_numeric_columns(tmp_path: Path) -> None:
    text_only_df = pd.DataFrame(
        {"commodity": ["Rice", "Chilli"], "market": ["Kandy", "Galle"]}
    )
    text_report = audit_dataframe(text_only_df, source_name="text_only")
    assert text_report["numerical_statistics"] == {}

    sparse_df = pd.DataFrame(
        {"all_missing": [float("nan"), float("nan")], "single_val": [42.0, float("nan")]}
    )
    sparse_report = audit_dataframe(sparse_df, source_name="sparse")
    out_file = save_audit_report(sparse_report, tmp_path / "sparse_audit.json")

    parsed = json.loads(out_file.read_text(encoding="utf-8"))
    assert parsed["numerical_statistics"]["all_missing"]["count"] == 0
    assert parsed["numerical_statistics"]["all_missing"]["mean"] is None
    assert parsed["numerical_statistics"]["single_val"]["std"] is None
    assert parsed["numerical_statistics"]["single_val"]["mean"] == pytest.approx(42.0)


def test_missing_and_empty_inputs_raise_clear_errors(tmp_path: Path) -> None:
    missing_path = tmp_path / "does_not_exist.csv"
    with pytest.raises(DatasetFileNotFoundError, match="Dataset file not found"):
        load_csv_dataset(missing_path)

    zero_byte_csv = tmp_path / "empty.csv"
    zero_byte_csv.write_bytes(b"")
    with pytest.raises(EmptyDatasetError, match="empty"):
        load_csv_dataset(zero_byte_csv)

    header_only_csv = _write_synthetic_csv(tmp_path / "header_only.csv", "date,price\n")
    with pytest.raises(EmptyDatasetError, match="zero rows"):
        load_csv_dataset(header_only_csv)

    with pytest.raises(EmptyDatasetError):
        audit_dataframe(pd.DataFrame())


def test_invalid_inputs_raise_clear_errors(tmp_path: Path) -> None:
    with pytest.raises(InvalidDatasetError, match="not a file"):
        load_csv_dataset(tmp_path)

    with pytest.raises(InvalidDatasetError, match="non-empty string or Path"):
        load_csv_dataset("   ")

    bad_utf8_csv = tmp_path / "bad_bytes.csv"
    bad_utf8_csv.write_bytes(b"\xff\xfe\x00\x00")
    with pytest.raises(InvalidDatasetError, match="Failed to parse CSV file"):
        load_csv_dataset(bad_utf8_csv)

    with pytest.raises(InvalidDatasetError, match="Expected a pandas.DataFrame"):
        audit_dataframe(["not", "a", "dataframe"])  # type: ignore[arg-type]

    dup_cols_df = pd.DataFrame([[1, 2]], columns=["price", "price"])
    with pytest.raises(InvalidDatasetError, match="duplicate column names"):
        audit_dataframe(dup_cols_df)

    valid_csv = _write_synthetic_csv(tmp_path / "valid.csv", "a,b\n1,2\n")
    file_instead_of_dir = tmp_path / "not_a_dir.txt"
    file_instead_of_dir.write_text("occupied", encoding="utf-8")
    with pytest.raises(InvalidDatasetError, match="not a directory"):
        audit_csv_file(valid_csv, output_dir=file_instead_of_dir)

    with pytest.raises(InvalidDatasetError):
        save_audit_report({}, tmp_path / "empty_report.json")


def test_format_audit_summary_contains_expected_sections() -> None:
    df = pd.DataFrame({"commodity": ["Tomato", "Tomato"], "price": [150.0, 150.0]})
    report = audit_dataframe(df, source_name="tomato.csv")
    summary = format_audit_summary(report)

    assert "Dimensions: 2 rows x 2 columns" in summary
    assert "commodity (object" in summary or "commodity (str" in summary
    assert "price (float64)" in summary
    assert "Completely Duplicated Rows: 1 (50.00%)" in summary
    assert "Numerical Descriptive Statistics:" in summary


def test_cli_script_success_and_error_exit_codes(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    script_path = repo_root / "experiments" / "run_dataset_audit.py"

    csv_path = _write_synthetic_csv(
        tmp_path / "cli_sample.csv",
        "date,commodity,price\n2024-02-01,Beans,280.5\n2024-02-02,Beans,300.0\n",
    )
    out_dir = tmp_path / "cli_reports"

    success_proc = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--input",
            str(csv_path),
            "--output-dir",
            str(out_dir),
            "--report-name",
            "custom_report.json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert success_proc.returncode == 0
    assert "Dimensions: 2 rows x 3 columns" in success_proc.stdout
    report_file = out_dir / "custom_report.json"
    assert report_file.is_file()
    report_data = json.loads(report_file.read_text(encoding="utf-8"))
    assert report_data["dimensions"] == {"num_rows": 2, "num_columns": 3}

    fail_proc = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--input",
            str(tmp_path / "missing.csv"),
            "--output-dir",
            str(out_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert fail_proc.returncode == 1
    assert "Error: Dataset file not found" in fail_proc.stderr
