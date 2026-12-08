"""CLI entry point for Static Split Conformal Prediction."""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
import sys
from typing import Sequence

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if importlib.util.find_spec("agriprice_uq") is None and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from agriprice_uq.uncertainty import (
    UncertaintyError,
    run_static_conformal_pipeline,
)


DEFAULT_CONFIG_PATH = Path("configs") / "e2_static_conformal.yaml"


def build_parser() -> argparse.ArgumentParser:
    """Create CLI parser for static split conformal prediction."""
    parser = argparse.ArgumentParser(
        description="Run series-specific static split conformal prediction on saved baseline forecasts."
    )
    parser.add_argument(
        "-c",
        "--config",
        default=DEFAULT_CONFIG_PATH,
        type=Path,
        help=f"Path to conformal YAML/JSON config (default: {DEFAULT_CONFIG_PATH}).",
    )
    parser.add_argument(
        "-p",
        "--predictions-csv",
        required=True,
        type=Path,
        help="Path to saved forecast_predictions.csv from the baseline forecasting run.",
    )
    parser.add_argument(
        "-m",
        "--source-metadata",
        default=None,
        type=Path,
        help="Optional path to source run_metadata.json (defaults to sibling of predictions-csv).",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        default=None,
        type=Path,
        help="Optional explicit output directory for versioned run outputs.",
    )
    parser.add_argument(
        "--allow-proposed-split",
        action="store_true",
        help="Explicit opt-in to run when chronological split_approved=false.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run static split conformal prediction from CLI arguments."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        overall_df, paths = run_static_conformal_pipeline(
            predictions_csv=args.predictions_csv,
            config_path=args.config,
            source_metadata_json=args.source_metadata,
            output_dir=args.output_dir,
            allow_proposed_split=bool(args.allow_proposed_split),
        )
    except UncertaintyError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    ov = overall_df.loc[overall_df["aggregation_level"] == "overall"].sort_values("model")
    print("AgriPrice-UQ Static Split Conformal Summary (Test Window):")
    print(
        ov[
            [
                "model",
                "num_forecasts",
                "num_series",
                "empirical_coverage",
                "signed_coverage_error",
                "mean_interval_width",
                "mean_interval_score",
                "negative_lower_bound_count",
            ]
        ].to_string(index=False)
    )
    print(f"\nSaved outputs to: {paths['run_metadata_json'].parent}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
