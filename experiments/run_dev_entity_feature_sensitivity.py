"""CLI runner for development-only Pooled LightGBM entity-feature sensitivity (D-03)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from agriprice_uq.data.preprocessing import InvalidDatasetError
from agriprice_uq.forecasting.base import ForecastingError
from agriprice_uq.forecasting.entity_feature_sensitivity import (
    DEFAULT_CLEANED_CSV,
    DEFAULT_CONFIG_PATH,
    run_dev_entity_feature_sensitivity,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run strictly pre-test (indices 0..259) Pooled LightGBM sensitivity "
            "comparing include_entity_features=false vs true."
        )
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--input", default=str(DEFAULT_CLEANED_CSV))
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--run-id", default=None)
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
        overall_df, paths = run_dev_entity_feature_sensitivity(
            input_csv=args.input,
            config_path=args.config,
            output_dir=args.output_dir,
            run_id=args.run_id,
            allow_proposed_split=args.allow_proposed_split,
        )
    except (ForecastingError, InvalidDatasetError, OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print("AgriPrice-UQ Development-Only Entity Feature Sensitivity (D-03):")
    print(overall_df.to_string(index=False))
    print(f"\nSaved outputs to: {paths['run_metadata_json'].parent}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
