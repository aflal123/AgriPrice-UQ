"""CLI entry point for AgriPrice-UQ Panel Completeness Analysis (Increment 2)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Sequence

from agriprice_uq.data import (
    DatasetAuditError,
    EligibilityThresholds,
    format_panel_summary,
    run_panel_analysis,
)


DEFAULT_INPUT_PATH = Path("data") / "processed" / "agricultural_prices_cleaned.csv"
DEFAULT_OUTPUT_DIR = Path("results") / "eda"


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line argument parser for panel completeness analysis."""
    parser = argparse.ArgumentParser(
        description=(
            "Run AgriPrice-UQ Panel Completeness & Target Availability Analysis "
            "(Increment 2) without modifying raw or cleaned datasets."
        )
    )
    parser.add_argument(
        "-i",
        "--input",
        default=DEFAULT_INPUT_PATH,
        type=Path,
        help=f"Path to the cleaned CSV dataset (default: {DEFAULT_INPUT_PATH}).",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        default=DEFAULT_OUTPUT_DIR,
        type=Path,
        help=f"Directory where JSON, CSV, and Markdown outputs are saved (default: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--highly-incomplete-threshold",
        default=50.0,
        type=float,
        help=(
            "Diagnostic missingness percentage threshold [0 < x < 100] above which "
            "a series is labelled highly incomplete (default: 50.0)."
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Execute panel completeness analysis from CLI arguments."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        thresholds = EligibilityThresholds(
            highly_incomplete_missing_pct=args.highly_incomplete_threshold
        )
        report, output_paths = run_panel_analysis(
            csv_path=args.input,
            output_dir=args.output_dir,
            thresholds=thresholds,
        )
    except DatasetAuditError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(format_panel_summary(report))
    print(f"\nSaved panel completeness report to: {output_paths['report_json']}")
    print(f"Saved panel series summary to: {output_paths['panel_series_csv']}")
    print(f"Saved farmer price analysis to: {output_paths['missing_farmer_csv']}")
    print(f"Saved retail price analysis to: {output_paths['missing_retail_csv']}")
    print(f"Saved panel analysis summary to: {output_paths['summary_md']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
