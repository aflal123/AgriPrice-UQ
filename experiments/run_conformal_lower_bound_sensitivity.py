"""CLI runner for static conformal lower-bound sensitivity comparison (D-06)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from agriprice_uq.uncertainty.conformal_lower_bound_sensitivity import (
    DEFAULT_CLEANED_CSV,
    DEFAULT_CONFIG_PATH,
    run_lower_bound_sensitivity,
)
from agriprice_uq.uncertainty.static_conformal import UncertaintyError


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compare preserve_and_count (raw symmetric) vs zero_clipped static conformal "
            "intervals on identical saved forecasts, quantiles, and regimes (D-06)."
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
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        overall_df, _, paths = run_lower_bound_sensitivity(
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

    print("AgriPrice-UQ Lower-Bound Sensitivity Comparison (D-06: zero_clipped - raw):")
    print(overall_df.to_string(index=False))
    print(f"\nSaved outputs to: {paths['run_metadata_json'].parent}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
