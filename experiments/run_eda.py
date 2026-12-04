"""CLI entry point for AgriPrice-UQ Exploratory Data Analysis (EDA)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Sequence

from agriprice_uq.data import (
    DEFAULT_FIGURE_DPI,
    DEFAULT_IQR_MULTIPLIER,
    DEFAULT_ROLLING_WINDOW,
    DatasetAuditError,
    format_eda_summary,
    run_eda_pipeline,
)


DEFAULT_INPUT_PATH = Path("data") / "processed" / "agricultural_prices_cleaned.csv"
DEFAULT_OUTPUT_DIR = Path("results") / "eda"


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line argument parser for EDA."""
    parser = argparse.ArgumentParser(
        description=(
            "Run AgriPrice-UQ Exploratory Data Analysis (EDA) on the cleaned "
            "agricultural price dataset without modifying source files."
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
        help=f"Directory for CSV, PNG, Markdown, and JSON outputs (default: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--rolling-window",
        default=DEFAULT_ROLLING_WINDOW,
        type=int,
        help=f"Rolling window in weeks for volatility calculation (default: {DEFAULT_ROLLING_WINDOW}).",
    )
    parser.add_argument(
        "--iqr-multiplier",
        default=DEFAULT_IQR_MULTIPLIER,
        type=float,
        help=f"Tukey IQR fence multiplier for diagnostic outlier flagging (default: {DEFAULT_IQR_MULTIPLIER}).",
    )
    parser.add_argument(
        "--dpi",
        default=DEFAULT_FIGURE_DPI,
        type=int,
        help=f"Resolution (DPI) for saved figures (default: {DEFAULT_FIGURE_DPI}).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Execute EDA from CLI arguments."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        report, output_paths = run_eda_pipeline(
            csv_path=args.input,
            output_dir=args.output_dir,
            rolling_window=args.rolling_window,
            iqr_multiplier=args.iqr_multiplier,
            dpi=args.dpi,
        )
    except DatasetAuditError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(format_eda_summary(report))
    print(f"\nSaved descriptive statistics CSV: {output_paths['descriptive_statistics_csv']}")
    print(f"Saved price distribution figure: {output_paths['price_distribution_png']}")
    print(f"Saved price trends figure: {output_paths['price_trends_png']}")
    print(f"Saved volatility analysis figure: {output_paths['volatility_analysis_png']}")
    print(f"Saved EDA summary markdown: {output_paths['eda_summary_md']}")
    print(f"Saved EDA JSON report: {output_paths['eda_report_json']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
