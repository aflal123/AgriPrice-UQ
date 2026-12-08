"""Deterministic seasonal market-regime classification (Maha / Yala) for Sri Lankan data."""

from __future__ import annotations

from typing import Any

import pandas as pd


class RegimeError(ValueError):
    """Raised when market-regime classification inputs, keys, or joins are invalid."""


MAHA_WEEKS: frozenset[int] = frozenset(list(range(1, 14)) + list(range(35, 53)))
YALA_WEEKS: frozenset[int] = frozenset(range(14, 35))
SOURCE_SEASON_TO_CANONICAL: dict[str, str] = {
    "Maha Season": "Maha",
    "Yala Season": "Yala",
    "Maha": "Maha",
    "Yala": "Yala",
}


def classify_seasonal_regimes(
    panel_df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate and classify Sri Lankan agricultural seasons from observed dataset metadata.

    Revalidates that the cleaned dataset's ``seasonality`` column maps deterministically
    via ``week_number`` (Maha: weeks 1–13 and 35–52; Yala: weeks 14–34), preserves the
    raw ``source_seasonality`` label unchanged, and guarantees seasonal regime labels are
    strictly knowable at forecast origin without using future target prices.
    """
    required = {"vegetable_type", "retail_market", "week_number", "year_week", "seasonality"}
    missing = sorted(required - set(panel_df.columns))
    if missing:
        raise RegimeError(f"Panel DataFrame missing required seasonal columns: {missing}")

    if panel_df.empty:
        raise RegimeError("Panel DataFrame is empty; cannot classify seasonal regimes.")

    work = panel_df.copy()
    if work["seasonality"].isna().any() or work["week_number"].isna().any():
        raise RegimeError("seasonality and week_number columns must not contain missing values.")

    if "sequential_index" not in work.columns:
        if "year" not in work.columns:
            raise RegimeError(
                "Panel DataFrame must contain sequential_index or year to index weeks chronologically."
            )
        base_year = int(work["year"].min())
        work["sequential_index"] = (
            (work["year"].astype(int) - base_year) * 52
            + (work["week_number"].astype(int) - 1)
        ).astype("int64")

    work["source_seasonality"] = work["seasonality"].astype(str)
    unknown_labels = sorted(set(work["source_seasonality"]) - set(SOURCE_SEASON_TO_CANONICAL))
    if unknown_labels:
        raise RegimeError(
            f"Unexpected seasonality labels encountered in dataset: {unknown_labels}."
        )

    work["seasonal_regime"] = work["source_seasonality"].map(SOURCE_SEASON_TO_CANONICAL)
    wk_series = work["week_number"].astype(int)

    invalid_maha = work.loc[(work["seasonal_regime"] == "Maha") & (~wk_series.isin(MAHA_WEEKS))]
    invalid_yala = work.loc[(work["seasonal_regime"] == "Yala") & (~wk_series.isin(YALA_WEEKS))]
    if not invalid_maha.empty or not invalid_yala.empty:
        raise RegimeError(
            "Dataset seasonality mapping violated expected Maha (weeks 1-13, 35-52) / "
            "Yala (weeks 14-34) schedule."
        )

    nunique_per_week = int(work.groupby("week_number")["seasonal_regime"].nunique().max())
    if nunique_per_week != 1:
        raise RegimeError(
            f"seasonality is not deterministic per week_number (max regimes/week={nunique_per_week})."
        )

    cols = [
        "vegetable_type",
        "retail_market",
        "sequential_index",
        "year_week",
        "week_number",
        "source_seasonality",
        "seasonal_regime",
    ]
    out_df = (
        work[cols]
        .rename(
            columns={
                "sequential_index": "target_seq_idx",
                "year_week": "target_year_week",
            }
        )
        .sort_values(["vegetable_type", "retail_market", "target_seq_idx"], kind="mergesort")
        .reset_index(drop=True)
    )

    if out_df.duplicated(subset=["vegetable_type", "retail_market", "target_seq_idx"]).any():
        raise RegimeError("Duplicate (vegetable_type, retail_market, target_seq_idx) keys in seasonal output.")

    validation_info = {
        "source_labels_preserved": True,
        "deterministic_by_target_week_number": True,
        "knowable_at_forecast_origin": True,
        "maha_weeks": sorted(MAHA_WEEKS),
        "yala_weeks": sorted(YALA_WEEKS),
        "counts": out_df["seasonal_regime"].value_counts().to_dict(),
        "documentation_discrepancy_note": (
            "Dataset seasonality encodes Maha Season = weeks 1-13 & 35-52 and "
            "Yala Season = weeks 14-34 deterministically by week_number, differing "
            "slightly from approximate calendar-month descriptions in research docs; "
            "source labels are preserved unchanged."
        ),
    }
    return out_df, validation_info
