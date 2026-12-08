"""CLI entry point for Market-Regime Conditional Uncertainty Evaluation."""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
import sys
from typing import Sequence

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if importlib.util.find_spec("agriprice_uq") is None and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from agriprice_uq.regimes import (
    RegimeError,
    run_regime_evaluation_pipeline,
)


DEFAULT_CONFIG_PATH = Path("configs") / "e3_regime_evaluation.yaml"


def build_parser() -> argparse.ArgumentParser:
    """Create CLI parser for regime-conditional uncertainty evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate calibrated prediction intervals across Maha/Yala and volatility regimes."
    )
    parser.add_argument(
        "-c",
        "--config",
        default=DEFAULT_CONFIG_PATH,
        type=Path,
        help=f"Path to regime evaluation YAML/JSON config (default: {DEFAULT_CONFIG_PATH}).",
    )
    parser.add_argument(
        "-i",
        "--intervals-csv",
        required=True,
        type=Path,
        help="Path to saved prediction_intervals.csv from static conformal prediction.",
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
        help="Optional path to conformal run_metadata.json.",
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
    """Run market-regime conditional uncertainty evaluation from CLI arguments."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        eval_df, paths = run_regime_evaluation_pipeline(
            intervals_csv=args.intervals_csv,
            config_path=args.config,
            panel_csv=args.panel_csv,
            source_metadata_json=args.source_metadata,
            output_dir=args.output_dir,
            allow_proposed_split=bool(args.allow_proposed_split),
        )
    except RegimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    core = eval_df.loc[eval_df["regime_dimension"].isin(["overall", "seasonal", "volatility"])]
    print("AgriPrice-UQ Regime-Conditional Uncertainty Summary:")
    print(
        core[
            [
                "model",
                "regime_dimension",
                "regime_label",
                "num_forecasts",
                "empirical_coverage",
                "signed_coverage_error",
                "mean_interval_width",
                "mean_interval_score",
            ]
        ].to_string(index=False)
    )
    print(f"\nSaved outputs to: {paths['run_metadata_json'].parent}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
