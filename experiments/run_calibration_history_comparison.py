"""CLI entry point for Calibration-History Comparative Experiment (52w vs latest 26w)."""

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
    run_calibration_history_comparison,
)


DEFAULT_CONFIG_PATH = Path("configs") / "calibration_history_comparison.yaml"


def build_parser() -> argparse.ArgumentParser:
    """Create CLI parser for controlled calibration-history sensitivity comparison."""
    parser = argparse.ArgumentParser(
        description=(
            "Compare full 52-week vs latest 26-week static conformal calibration "
            "using identical saved point forecasts and market regimes."
        )
    )
    parser.add_argument(
        "-c",
        "--config",
        default=DEFAULT_CONFIG_PATH,
        type=Path,
        help=f"Path to calibration-history comparison YAML/JSON config (default: {DEFAULT_CONFIG_PATH}).",
    )
    parser.add_argument(
        "-p",
        "--predictions-csv",
        required=True,
        type=Path,
        help="Path to saved forecast_predictions.csv from the baseline forecasting run.",
    )
    parser.add_argument(
        "-d",
        "--panel-csv",
        default=None,
        type=Path,
        help="Optional override path for cleaned CSV dataset.",
    )
    parser.add_argument(
        "-m",
        "--source-metadata",
        default=None,
        type=Path,
        help="Optional path to source forecasting run_metadata.json.",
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
    """Run controlled calibration-history sensitivity experiment from CLI arguments."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        overall_cmp, regime_cmp, paths = run_calibration_history_comparison(
            predictions_csv=args.predictions_csv,
            config_path=args.config,
            panel_csv=args.panel_csv,
            source_metadata_json=args.source_metadata,
            output_dir=args.output_dir,
            allow_proposed_split=bool(args.allow_proposed_split),
        )
    except UncertaintyError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print("AgriPrice-UQ Calibration-History Comparative Summary (Overall Test Window):")
    print(
        overall_cmp[
            [
                "model",
                "num_forecasts",
                "empirical_coverage_full",
                "empirical_coverage_reduced",
                "delta_empirical_coverage",
                "mean_interval_width_full",
                "mean_interval_width_reduced",
                "delta_mean_interval_width",
                "mean_interval_score_full",
                "mean_interval_score_reduced",
                "delta_mean_interval_score",
            ]
        ].to_string(index=False)
    )
    print(f"\nSaved outputs to: {paths['run_metadata_json'].parent}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
