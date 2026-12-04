"""CLI entry point for the AgriPrice-UQ Milestone 3 data preprocessing pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Sequence

from agriprice_uq.data import (
    DatasetAuditError,
    VALID_MISSING_STRATEGIES,
    format_preprocessing_summary,
    run_preprocessing_pipeline,
)


DEFAULT_INPUT_PATH = Path("data") / "raw" / "sri-lanka-weekly-vegetable-retail-farmer-price-dataset.csv"
DEFAULT_OUTPUT_DIR = Path("data") / "processed"


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line argument parser for preprocessing."""
    parser = argparse.ArgumentParser(
        description=(
            "Run the reproducible AgriPrice-UQ data preprocessing pipeline "
            "without modifying the raw input dataset."
        )
    )
    parser.add_argument(
        "-i",
        "--input",
        default=DEFAULT_INPUT_PATH,
        type=Path,
        help=(
            "Path to the raw CSV dataset "
            f"(default: {DEFAULT_INPUT_PATH})."
        ),
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        default=DEFAULT_OUTPUT_DIR,
        type=Path,
        help=(
            "Directory where cleaned CSV, JSON report, and CSV log are saved "
            f"(default: {DEFAULT_OUTPUT_DIR})."
        ),
    )
    parser.add_argument(
        "--missing-strategy",
        default="preserve",
        choices=list(VALID_MISSING_STRATEGIES),
        help=(
            "Missing-value treatment for mean_farmer_price (default: preserve). "
            "'preserve': keep NaNs; 'group_ffill': causal forward-fill within "
            "(vegetable_type, retail_market); 'group_median': group median "
            "(non-causal over full sample); 'exclude_missing': drop missing rows."
        ),
    )
    parser.add_argument(
        "--max-ffill-gap",
        default=None,
        type=int,
        help=(
            "Optional maximum consecutive weeks to forward-fill when "
            "--missing-strategy=group_ffill."
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Execute the preprocessing pipeline from CLI arguments."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        _, report, output_paths = run_preprocessing_pipeline(
            csv_path=args.input,
            output_dir=args.output_dir,
            missing_strategy=args.missing_strategy,
            max_ffill_gap=args.max_ffill_gap,
        )
    except DatasetAuditError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(format_preprocessing_summary(report))
    print(f"\nSaved cleaned dataset to: {output_paths['cleaned_csv']}")
    print(f"Saved preprocessing report to: {output_paths['report_json']}")
    print(f"Saved preprocessing log to: {output_paths['log_csv']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
