"""Reusable dataset auditing utilities for AgriPrice-UQ."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from numbers import Integral
from pathlib import Path
from typing import Any

import pandas as pd


AUDIT_VERSION = "0.1.0"
DEFAULT_SAMPLE_DUPLICATE_LIMIT = 20


class DatasetAuditError(Exception):
    """Base exception for dataset auditing failures."""


class DatasetFileNotFoundError(DatasetAuditError, FileNotFoundError):
    """Raised when the target CSV file does not exist or is not a file."""


class EmptyDatasetError(DatasetAuditError, ValueError):
    """Raised when a dataset has no rows or no columns."""


class InvalidDatasetError(DatasetAuditError, ValueError):
    """Raised when input data or paths cannot be parsed or validated."""


def _to_json_number(value: Any) -> float | int | None:
    """Convert a scalar numeric value into a strictly JSON-safe number or None."""
    if value is None:
        return None
    if isinstance(value, bool):
        return int(value)
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(numeric) or math.isinf(numeric):
        return None
    if isinstance(value, Integral):
        return int(value)
    return round(numeric, 6)


def _validate_csv_path(csv_path: Path | str) -> Path:
    """Validate that the input path points to an existing readable file."""
    if not isinstance(csv_path, (Path, str)) or not str(csv_path).strip():
        raise InvalidDatasetError("CSV path must be a non-empty string or Path.")

    path = Path(csv_path)
    if not path.exists():
        raise DatasetFileNotFoundError(f"Dataset file not found: {path}")
    if not path.is_file():
        raise InvalidDatasetError(f"Dataset path is not a file: {path}")
    return path


def load_csv_dataset(csv_path: Path | str, **read_csv_kwargs: Any) -> pd.DataFrame:
    """Load a CSV dataset into a pandas DataFrame without modifying the source file.

    Args:
        csv_path: Path to the input CSV file.
        **read_csv_kwargs: Optional keyword arguments forwarded to ``pandas.read_csv``.

    Returns:
        Loaded ``pandas.DataFrame``.

    Raises:
        DatasetFileNotFoundError: If ``csv_path`` does not exist.
        EmptyDatasetError: If the CSV file is empty or has zero rows/columns.
        InvalidDatasetError: If the path is invalid or the CSV cannot be parsed.
    """
    path = _validate_csv_path(csv_path)

    if path.stat().st_size == 0:
        raise EmptyDatasetError(f"Dataset file is empty (0 bytes): {path}")

    try:
        df = pd.read_csv(path, **read_csv_kwargs)
    except pd.errors.EmptyDataError as exc:
        raise EmptyDatasetError(f"Dataset file contains no data or headers: {path}") from exc
    except (pd.errors.ParserError, UnicodeDecodeError, ValueError) as exc:
        raise InvalidDatasetError(f"Failed to parse CSV file '{path}': {exc}") from exc
    except OSError as exc:
        raise InvalidDatasetError(f"Unable to read CSV file '{path}': {exc}") from exc

    if df.shape[1] == 0:
        raise EmptyDatasetError(f"Dataset contains zero columns: {path}")
    if df.shape[0] == 0:
        raise EmptyDatasetError(f"Dataset contains zero rows: {path}")

    return df


def compute_dimensions(df: pd.DataFrame) -> dict[str, int]:
    """Return row and column counts for a DataFrame."""
    return {
        "num_rows": int(df.shape[0]),
        "num_columns": int(df.shape[1]),
    }


def extract_column_schema(df: pd.DataFrame) -> list[dict[str, str]]:
    """Return ordered column names and pandas data types."""
    return [
        {"name": str(column), "dtype": str(dtype)}
        for column, dtype in df.dtypes.items()
    ]


def compute_missing_values(df: pd.DataFrame) -> dict[str, Any]:
    """Compute per-column and overall missing-value counts and percentages."""
    num_rows = len(df)
    num_cols = len(df.columns)
    total_cells = num_rows * num_cols

    per_column: dict[str, dict[str, float | int]] = {}
    total_missing = 0

    for column in df.columns:
        missing_count = int(df[column].isna().sum())
        total_missing += missing_count
        missing_pct = round((missing_count / num_rows) * 100.0, 4) if num_rows > 0 else 0.0
        per_column[str(column)] = {
            "count": missing_count,
            "percentage": missing_pct,
        }

    overall_pct = round((total_missing / total_cells) * 100.0, 4) if total_cells > 0 else 0.0
    return {
        "total_missing_cells": total_missing,
        "total_missing_percentage": overall_pct,
        "by_column": per_column,
    }


def compute_duplicate_rows(
    df: pd.DataFrame,
    sample_limit: int = DEFAULT_SAMPLE_DUPLICATE_LIMIT,
) -> dict[str, Any]:
    """Identify completely duplicated rows across all columns.

    Args:
        df: Input DataFrame.
        sample_limit: Maximum number of 0-based duplicate row indices to include.

    Returns:
        Dictionary with duplicate row count, percentage, total rows belonging to
        duplicate groups, and up to ``sample_limit`` sample indices.
    """
    if sample_limit < 0:
        raise InvalidDatasetError("sample_limit must be non-negative.")

    num_rows = len(df)
    duplicate_mask = df.duplicated(keep="first")
    duplicate_count = int(duplicate_mask.sum())
    duplicate_pct = round((duplicate_count / num_rows) * 100.0, 4) if num_rows > 0 else 0.0
    total_in_groups = int(df.duplicated(keep=False).sum())
    sample_indices = [
        pos for pos, is_dup in enumerate(duplicate_mask.to_numpy()) if is_dup
    ][:sample_limit]

    return {
        "duplicate_row_count": duplicate_count,
        "duplicate_row_percentage": duplicate_pct,
        "total_rows_in_duplicate_groups": total_in_groups,
        "sample_duplicate_row_indices": sample_indices,
    }


def compute_numerical_summary(df: pd.DataFrame) -> dict[str, dict[str, float | int | None]]:
    """Compute basic descriptive statistics for numerical columns."""
    numeric_df = df.select_dtypes(include="number")
    if numeric_df.shape[1] == 0:
        return {}

    summary: dict[str, dict[str, float | int | None]] = {}
    for column in numeric_df.columns:
        series = numeric_df[column]
        stats = series.describe(percentiles=[0.25, 0.5, 0.75])
        summary[str(column)] = {
            "count": int(series.count()),
            "mean": _to_json_number(stats.get("mean")),
            "std": _to_json_number(stats.get("std")),
            "min": _to_json_number(stats.get("min")),
            "q25": _to_json_number(stats.get("25%")),
            "median": _to_json_number(stats.get("50%")),
            "q75": _to_json_number(stats.get("75%")),
            "max": _to_json_number(stats.get("max")),
        }
    return summary


def audit_dataframe(
    df: pd.DataFrame,
    source_name: str | None = None,
    sample_duplicate_limit: int = DEFAULT_SAMPLE_DUPLICATE_LIMIT,
) -> dict[str, Any]:
    """Run all structural and quality audit checks on a DataFrame.

    Args:
        df: Non-empty ``pandas.DataFrame`` to audit.
        source_name: Optional label or relative filename for metadata.
        sample_duplicate_limit: Maximum duplicate row indices to record.

    Returns:
        JSON-serializable dictionary containing the full dataset audit report.

    Raises:
        InvalidDatasetError: If ``df`` is not a ``pandas.DataFrame``.
        EmptyDatasetError: If ``df`` has zero rows or zero columns.
    """
    if not isinstance(df, pd.DataFrame):
        raise InvalidDatasetError(f"Expected a pandas.DataFrame, got {type(df).__name__}.")
    if df.shape[1] == 0:
        raise EmptyDatasetError("Cannot audit a DataFrame with zero columns.")
    if df.shape[0] == 0:
        raise EmptyDatasetError("Cannot audit a DataFrame with zero rows.")
    if df.columns.duplicated().any():
        raise InvalidDatasetError("Cannot audit a DataFrame with duplicate column names.")

    return {
        "audit_version": AUDIT_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": source_name,
        "dimensions": compute_dimensions(df),
        "columns": extract_column_schema(df),
        "missing_values": compute_missing_values(df),
        "duplicates": compute_duplicate_rows(df, sample_limit=sample_duplicate_limit),
        "numerical_statistics": compute_numerical_summary(df),
    }


def save_audit_report(report: dict[str, Any], output_path: Path | str) -> Path:
    """Persist an audit report dictionary as a formatted JSON file.

    Args:
        report: Audit report produced by ``audit_dataframe``.
        output_path: Destination JSON file path.

    Returns:
        Resolved ``Path`` where the report was written.

    Raises:
        InvalidDatasetError: If ``report`` or ``output_path`` is invalid.
    """
    if not isinstance(report, dict) or not report:
        raise InvalidDatasetError("Audit report must be a non-empty dictionary.")
    if not isinstance(output_path, (Path, str)) or not str(output_path).strip():
        raise InvalidDatasetError("Output path must be a non-empty string or Path.")

    target = Path(output_path)
    if target.exists() and target.is_dir():
        raise InvalidDatasetError(f"Output path points to a directory, expected a file: {target}")

    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2, allow_nan=False)
            handle.write("\n")
    except (OSError, TypeError, ValueError) as exc:
        raise InvalidDatasetError(f"Failed to write audit report to '{target}': {exc}") from exc

    return target


def audit_csv_file(
    csv_path: Path | str,
    output_dir: Path | str | None = None,
    report_filename: str | None = None,
    read_csv_kwargs: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], Path | None]:
    """Load a CSV dataset, run the audit, and optionally save a JSON report.

    Args:
        csv_path: Path to the input CSV file.
        output_dir: Optional directory in which to save the JSON report.
        report_filename: Optional filename override for the saved JSON report.
        read_csv_kwargs: Optional extra keyword arguments passed to ``pandas.read_csv``.

    Returns:
        Tuple of ``(report_dict, saved_report_path)`` where ``saved_report_path``
        is ``None`` if ``output_dir`` is not provided.
    """
    path = _validate_csv_path(csv_path)
    df = load_csv_dataset(path, **(read_csv_kwargs or {}))
    report = audit_dataframe(df, source_name=path.name)

    saved_path: Path | None = None
    if output_dir is not None:
        if not isinstance(output_dir, (Path, str)) or not str(output_dir).strip():
            raise InvalidDatasetError("Output directory must be a non-empty string or Path.")
        out_dir = Path(output_dir)
        if out_dir.exists() and not out_dir.is_dir():
            raise InvalidDatasetError(f"Output directory path is not a directory: {out_dir}")
        filename = report_filename or f"{path.stem}_audit.json"
        if not filename.endswith(".json"):
            filename = f"{filename}.json"
        saved_path = save_audit_report(report, out_dir / filename)

    return report, saved_path


def format_audit_summary(report: dict[str, Any]) -> str:
    """Format an audit report dictionary into a concise human-readable summary."""
    dims = report["dimensions"]
    missing = report["missing_values"]
    duplicates = report["duplicates"]
    num_stats = report["numerical_statistics"]

    lines = [
        f"AgriPrice-UQ Dataset Audit v{report.get('audit_version', AUDIT_VERSION)}",
        f"Source: {report.get('source') or 'in-memory DataFrame'}",
        f"Dimensions: {dims['num_rows']} rows x {dims['num_columns']} columns",
        "",
        "Columns & Data Types:",
    ]

    for col_info in report["columns"]:
        col_name = col_info["name"]
        col_dtype = col_info["dtype"]
        col_missing = missing["by_column"][col_name]
        lines.append(
            f"  - {col_name} ({col_dtype}): "
            f"missing={col_missing['count']} ({col_missing['percentage']:.2f}%)"
        )

    lines.extend(
        [
            "",
            (
                f"Total Missing Cells: {missing['total_missing_cells']} "
                f"({missing['total_missing_percentage']:.2f}%)"
            ),
            (
                f"Completely Duplicated Rows: {duplicates['duplicate_row_count']} "
                f"({duplicates['duplicate_row_percentage']:.2f}%)"
            ),
            "",
            "Numerical Descriptive Statistics:",
        ]
    )

    if not num_stats:
        lines.append("  (none)")
    else:
        for col_name, stats in num_stats.items():
            lines.append(
                f"  - {col_name}: count={stats['count']}, mean={stats['mean']}, "
                f"std={stats['std']}, min={stats['min']}, median={stats['median']}, "
                f"max={stats['max']}"
            )

    return "\n".join(lines)
