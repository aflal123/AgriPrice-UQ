"""Module: run_adaptive_conformal (`experiments/run_adaptive_conformal.py`).

Purpose:
    Command-line entrypoint for executing Experiment E5 (development-only
    gamma selection and Static vs Adaptive Conformal Inference comparison).

Main Responsibilities:
    - Parse CLI paths (`--config`, `--predictions-csv`, `--panel-csv`,
      `--source-metadata`, `--output-dir`) and the explicit diagnostic split gate
      (`--allow-proposed-split`).
    - Invoke `run_adaptive_conformal_evaluation` without mutating source data or
      earlier experiment runs.
    - Print a concise Static vs Adaptive comparative summary to stdout.

Expected Inputs:
    - Configuration YAML (`configs/e5_adaptive_conformal.yaml`).
    - Hardened E1 ``forecast_predictions.csv`` and matching ``run_metadata.json``.
    - Cleaned panel dataset (`data/processed/agricultural_prices_cleaned.csv`).

Generated Outputs:
    - All 13 E5 artefacts under `results/uncertainty/adaptive_conformal/runs/<run_id>/`.

Research Experiment & Methodological Component:
    - CLI runner for **FR06 / E5 (Adaptive Conformal Inference)** and **D-08**.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from agriprice_uq.uncertainty.adaptive_conformal_evaluation import (
    DEFAULT_CLEANED_CSV,
    DEFAULT_CONFIG_PATH,
    run_adaptive_conformal_evaluation,
)
from agriprice_uq.uncertainty.static_conformal import UncertaintyError


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for E5 Adaptive Conformal Inference evaluation."""
    parser = argparse.ArgumentParser(
        description=(
            "Run Experiment E5: pre-260 development-only gamma selection followed by "
            "matched Static Conformal vs per-series Adaptive Conformal Inference."
        )
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--predictions-csv", required=True)
    parser.add_argument("--panel-csv", default=str(DEFAULT_CLEANED_CSV))
    parser.add_argument("--source-metadata", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument(
        "--allow-proposed-split",
        action="store_true",
        help="Allow diagnostic execution when split_approved=false.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Execute the E5 comparative experiment from CLI arguments."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        overall_df, _, paths = run_adaptive_conformal_evaluation(
            predictions_csv=args.predictions_csv,
            config_path=args.config,
            panel_csv=args.panel_csv,
            source_metadata_json=args.source_metadata,
            output_dir=args.output_dir,
            allow_proposed_split=args.allow_proposed_split,
        )
    except (UncertaintyError, OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print("AgriPrice-UQ E5 Static vs Adaptive Conformal Summary (Test Window):")
    print(overall_df.to_string(index=False))
    print(f"\nSaved outputs to: {paths['run_metadata_json'].parent}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
