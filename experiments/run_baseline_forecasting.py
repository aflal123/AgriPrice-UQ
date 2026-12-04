"""CLI entry point for AgriPrice-UQ E1 Baseline Agricultural Price Forecasting."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Sequence

from agriprice_uq.data.audit import DatasetAuditError
from agriprice_uq.forecasting import (
    ForecastingError,
    run_e1_baseline_pipeline,
)


DEFAULT_CONFIG_PATH = Path("configs") / "e1_baseline_forecasting.json"


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for E1 baseline forecasting."""
    parser = argparse.ArgumentParser(
        description="Execute E1 Baseline Agricultural Price Forecasting experiments."
    )
    parser.add_argument(
        "-c",
        "--config",
        default=DEFAULT_CONFIG_PATH,
        type=Path,
        help=f"Path to E1 config JSON (default: {DEFAULT_CONFIG_PATH}).",
    )
    parser.add_argument(
        "-i",
        "--input",
        default=None,
        type=Path,
        help="Optional override path for cleaned CSV dataset.",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        default=None,
        type=Path,
        help="Optional override directory for E1 outputs.",
    )
    parser.add_argument(
        "--n-jobs",
        default=4,
        type=int,
        help="Number of worker processes for parallel series evaluation (default: 4).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the E1 baseline forecasting experiment from CLI arguments."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        eval_df, output_paths = run_e1_baseline_pipeline(
            config_path=args.config,
            input_csv=args.input,
            output_dir=args.output_dir,
            n_jobs=max(1, int(args.n_jobs)),
        )
    except (DatasetAuditError, ForecastingError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    overall = eval_df.loc[eval_df["aggregation_level"] == "overall"].sort_values(
        ["target", "median_mase"], ascending=[True, True], na_position="last"
    )
    print("AgriPrice-UQ E1 Baseline Forecasting Summary:")
    print(
        overall[
            [
                "target",
                "model",
                "num_series_evaluated",
                "mean_mae",
                "median_mae",
                "mean_smape",
                "median_mase",
            ]
        ].to_string(index=False)
    )
    print(f"\nSaved E1 outputs to: {output_paths['forecasting_summary_md'].parent}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
