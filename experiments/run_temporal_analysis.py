"""CLI entry point for AgriPrice-UQ Temporal Analysis (Increment 1)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Sequence

from agriprice_uq.data import (
    DatasetAuditError,
    format_temporal_summary,
    run_temporal_analysis,
)


DEFAULT_INPUT_PATH = Path("data") / "processed" / "agricultural_prices_cleaned.csv"
DEFAULT_OUTPUT_DIR = Path("results") / "eda"


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line argument parser for temporal analysis."""
    parser = argparse.ArgumentParser(
        description=(
            "Run AgriPrice-UQ Temporal Coverage & Continuity Analysis (Increment 1) "
            "without modifying raw or processed datasets."
        )
    )
    parser.add_argument(
        "-i",
        "--input",
        default=DEFAULT_INPUT_PATH,
        type=Path,
        help=f"Path to the input CSV dataset (default: {DEFAULT_INPUT_PATH}).",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        default=DEFAULT_OUTPUT_DIR,
        type=Path,
        help=f"Directory for JSON output (default: {DEFAULT_OUTPUT_DIR}).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Execute temporal coverage analysis from CLI arguments."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        report, out_path = run_temporal_analysis(
            csv_path=args.input,
            output_dir=args.output_dir,
        )
    except DatasetAuditError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(format_temporal_summary(report))
    print(f"\nSaved temporal coverage report to: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
