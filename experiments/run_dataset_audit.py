"""CLI entry point for running Dataset Audit v0.1 on a CSV dataset."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Sequence

from agriprice_uq.data import DatasetAuditError, audit_csv_file, format_audit_summary


DEFAULT_OUTPUT_DIR = Path("results") / "audits"


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line argument parser."""
    parser = argparse.ArgumentParser(
        description="Run AgriPrice-UQ Dataset Audit v0.1 on a CSV dataset."
    )
    parser.add_argument(
        "-i",
        "--input",
        required=True,
        type=Path,
        help="Path to the input CSV dataset.",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        default=DEFAULT_OUTPUT_DIR,
        type=Path,
        help="Directory where the JSON audit report will be saved (default: results/audits).",
    )
    parser.add_argument(
        "--report-name",
        default=None,
        help="Optional output JSON filename (defaults to <csv_stem>_audit.json).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Execute the dataset audit workflow from CLI arguments."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        report, saved_path = audit_csv_file(
            csv_path=args.input,
            output_dir=args.output_dir,
            report_filename=args.report_name,
        )
    except DatasetAuditError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(format_audit_summary(report))
    if saved_path is not None:
        print(f"\nSaved JSON audit report to: {saved_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
