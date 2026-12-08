"""CLI entry point for AgriPrice-UQ E1 Baseline Agricultural Price Forecasting."""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
import sys
from typing import Sequence

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if importlib.util.find_spec("agriprice_uq") is None and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from agriprice_uq.data.audit import DatasetAuditError
from agriprice_uq.forecasting import (
    ForecastingError,
    run_e1_baseline_pipeline,
)


DEFAULT_CONFIG_PATH = Path("configs") / "e1_point_baselines.yaml"


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for E1 baseline forecasting."""
    parser = argparse.ArgumentParser(
        description="Execute E1 Baseline Agricultural Price Forecasting (1-week-ahead)."
    )
    parser.add_argument(
        "-c",
        "--config",
        default=DEFAULT_CONFIG_PATH,
        type=Path,
        help=f"Path to E1 config YAML/JSON (default: {DEFAULT_CONFIG_PATH}).",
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
        help="Optional override directory for versioned E1 outputs.",
    )
    parser.add_argument(
        "--n-jobs",
        default=4,
        type=int,
        help="Number of worker processes for parallel series evaluation (default: 4).",
    )
    parser.add_argument(
        "--allow-proposed-split",
        action="store_true",
        help="Explicit opt-in to run when split_approved=false (marked PROPOSED/unapproved).",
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
            allow_proposed_split=bool(args.allow_proposed_split),
        )
    except (DatasetAuditError, ForecastingError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    overall = eval_df.loc[
        (eval_df["evaluation_split"] == "test")
        & (eval_df["aggregation_level"] == "overall")
    ].sort_values(["median_mase"], ascending=[True], na_position="last")
    print("AgriPrice-UQ E1 Point-Forecast Baselines Summary (Test Window):")
    print(
        overall[
            [
                "target",
                "model",
                "num_series_evaluated",
                "mean_mae",
                "median_mae",
                "mean_mase",
                "median_mase",
            ]
        ].to_string(index=False)
    )
    print(f"\nSaved E1 outputs to: {output_paths['forecasting_summary_md'].parent}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
