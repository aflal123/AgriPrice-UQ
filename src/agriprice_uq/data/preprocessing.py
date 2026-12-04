"""Reusable data preprocessing pipeline for AgriPrice-UQ."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date, datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Literal

import numpy as np
import pandas as pd

from agriprice_uq.data.audit import (
    InvalidDatasetError,
    _to_json_number,
    load_csv_dataset,
)


PREPROCESSING_VERSION = "0.1.0"
MissingStrategy = Literal["preserve", "group_ffill", "group_median", "exclude_missing"]
VALID_MISSING_STRATEGIES: tuple[MissingStrategy, ...] = (
    "preserve",
    "group_ffill",
    "group_median",
    "exclude_missing",
)

EXPECTED_CORE_COLUMNS: tuple[str, ...] = (
    "Year_Week",
    "year",
    "week",
    "retail_market",
    "code",
    "vegetable_type",
    "no_of_holidays",
    "vegetable_zone",
    "seasonality",
    "lanka_auto_diesel_price",
    "mean_apparent_temperature",
    "rain_sum",
    "usd_exchange_rate",
    "mean_farmer_price",
    "retail_price",
)

INT_COLUMNS: tuple[str, ...] = ("year", "code", "no_of_holidays")
FLOAT_COLUMNS: tuple[str, ...] = (
    "lanka_auto_diesel_price",
    "mean_apparent_temperature",
    "rain_sum",
    "usd_exchange_rate",
    "mean_farmer_price",
    "retail_price",
)
CATEGORICAL_COLUMNS: tuple[str, ...] = (
    "retail_market",
    "vegetable_type",
    "vegetable_zone",
    "seasonality",
)
PANEL_KEY_COLUMNS: tuple[str, ...] = ("year_week", "retail_market", "vegetable_type")
RAW_PANEL_KEY_COLUMNS: tuple[str, ...] = ("Year_Week", "retail_market", "vegetable_type")
WEEK_PATTERN = re.compile(r"^[wW]([1-9]|[1-4][0-9]|5[0-3])$")
YEAR_WEEK_PATTERN = re.compile(r"^(\d{4})-[wW]([1-9]|[1-4][0-9]|5[0-3])$")


@dataclass(frozen=True)
class ProcessingLogEntry:
    """Single reproducible transformation or validation record."""

    step_order: int
    stage: str
    action: str
    details: str
    rows_before: int
    rows_after: int
    columns_before: int
    columns_after: int


class ProcessingLogger:
    """Collects ordered preprocessing log entries."""

    def __init__(self) -> None:
        self._entries: list[ProcessingLogEntry] = []

    def record(
        self,
        stage: str,
        action: str,
        details: str,
        rows_before: int,
        rows_after: int,
        columns_before: int,
        columns_after: int,
    ) -> None:
        """Append a structured log entry."""
        self._entries.append(
            ProcessingLogEntry(
                step_order=len(self._entries) + 1,
                stage=stage,
                action=action,
                details=details,
                rows_before=int(rows_before),
                rows_after=int(rows_after),
                columns_before=int(columns_before),
                columns_after=int(columns_after),
            )
        )

    @property
    def entries(self) -> list[dict[str, Any]]:
        """Return log entries as JSON-serializable dictionaries."""
        return [asdict(entry) for entry in self._entries]

    def to_dataframe(self) -> pd.DataFrame:
        """Convert log entries to a pandas DataFrame."""
        return pd.DataFrame(self.entries)


def compute_file_sha256(file_path: Path | str) -> str:
    """Compute the SHA-256 hex digest of a file without modifying it."""
    path = Path(file_path)
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_required_columns(
    df: pd.DataFrame,
    required_columns: tuple[str, ...] = EXPECTED_CORE_COLUMNS,
) -> list[str]:
    """Verify all expected core columns are present and column names are valid."""
    if df.columns.duplicated().any():
        duplicates = df.columns[df.columns.duplicated()].tolist()
        raise InvalidDatasetError(f"Duplicate column names detected: {duplicates}")

    missing_cols = [col for col in required_columns if col not in df.columns]
    if missing_cols:
        raise InvalidDatasetError(
            f"Missing required dataset columns: {missing_cols}"
        )
    return [str(col) for col in df.columns]


def remove_empty_unnamed_columns(
    df: pd.DataFrame,
    logger: ProcessingLogger | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Drop completely empty ``Unnamed:*`` columns after verifying 100% nullness.

    Raises:
        InvalidDatasetError: If an ``Unnamed:*`` column contains non-null values.
    """
    rows_before, cols_before = df.shape
    dropped: list[str] = []
    out_df = df.copy()

    for col in list(out_df.columns):
        if str(col).startswith("Unnamed:"):
            non_null_count = int(out_df[col].notna().sum())
            if non_null_count > 0:
                raise InvalidDatasetError(
                    f"Column '{col}' has {non_null_count} non-null values and cannot "
                    "be safely dropped as an empty trailing-comma artifact."
                )
            out_df = out_df.drop(columns=[col])
            dropped.append(str(col))

    if logger is not None:
        if dropped:
            logger.record(
                stage="cleaning",
                action="drop_empty_unnamed_columns",
                details=f"Removed completely empty column(s) {dropped} (100% missing).",
                rows_before=rows_before,
                rows_after=out_df.shape[0],
                columns_before=cols_before,
                columns_after=out_df.shape[1],
            )
        else:
            logger.record(
                stage="cleaning",
                action="check_empty_unnamed_columns",
                details="No empty Unnamed:* columns present.",
                rows_before=rows_before,
                rows_after=out_df.shape[0],
                columns_before=cols_before,
                columns_after=out_df.shape[1],
            )

    return out_df, dropped


def standardize_categorical_columns(
    df: pd.DataFrame,
    columns: tuple[str, ...] = CATEGORICAL_COLUMNS,
    logger: ProcessingLogger | None = None,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Trim outer whitespace and collapse repeated internal spaces in text columns."""
    out_df = df.copy()
    modified_counts: dict[str, int] = {}

    for col in columns:
        if col not in out_df.columns:
            continue
        series = out_df[col]
        if series.isna().any():
            raise InvalidDatasetError(
                f"Categorical column '{col}' contains missing values."
            )
        cleaned = (
            series.astype(str)
            .str.strip()
            .str.replace(r"\s+", " ", regex=True)
        )
        if (cleaned == "").any():
            raise InvalidDatasetError(
                f"Categorical column '{col}' contains empty/whitespace-only values."
            )
        changed = int((series.astype(str) != cleaned).sum())
        modified_counts[col] = changed
        out_df[col] = cleaned.astype("string")

    if logger is not None:
        total_changed = sum(modified_counts.values())
        logger.record(
            stage="transformation",
            action="standardize_categorical_columns",
            details=(
                f"Trimmed/normalized whitespace across {list(modified_counts.keys())}; "
                f"values modified={total_changed}."
            ),
            rows_before=df.shape[0],
            rows_after=out_df.shape[0],
            columns_before=df.shape[1],
            columns_after=out_df.shape[1],
        )

    return out_df, modified_counts


def enforce_numerical_dtypes(
    df: pd.DataFrame,
    int_columns: tuple[str, ...] = INT_COLUMNS,
    float_columns: tuple[str, ...] = FLOAT_COLUMNS,
    logger: ProcessingLogger | None = None,
) -> pd.DataFrame:
    """Validate and enforce numeric dtypes for integer and floating-point columns."""
    out_df = df.copy()

    for col in int_columns:
        if col not in out_df.columns:
            continue
        if out_df[col].isna().any():
            raise InvalidDatasetError(
                f"Integer column '{col}' contains missing values and cannot be cast to int64."
            )
        numeric = pd.to_numeric(out_df[col], errors="raise")
        if not np.all(np.isfinite(numeric)) or not np.all(numeric == np.floor(numeric)):
            raise InvalidDatasetError(
                f"Integer column '{col}' contains non-integer values."
            )
        out_df[col] = numeric.astype("int64")

    for col in float_columns:
        if col not in out_df.columns:
            continue
        try:
            numeric = pd.to_numeric(out_df[col], errors="raise")
        except (TypeError, ValueError) as exc:
            raise InvalidDatasetError(
                f"Float column '{col}' contains non-numeric values: {exc}"
            ) from exc
        non_null = numeric.dropna()
        if not np.all(np.isfinite(non_null)):
            raise InvalidDatasetError(
                f"Float column '{col}' contains non-finite values (+/-inf)."
            )
        out_df[col] = numeric.astype("float64")

    if logger is not None:
        logger.record(
            stage="transformation",
            action="enforce_numerical_dtypes",
            details=(
                f"Validated int64 columns {list(int_columns)} and "
                f"float64 columns {list(float_columns)}."
            ),
            rows_before=df.shape[0],
            rows_after=out_df.shape[0],
            columns_before=df.shape[1],
            columns_after=out_df.shape[1],
        )

    return out_df


def validate_and_derive_temporal_columns(
    df: pd.DataFrame,
    logger: ProcessingLogger | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate ``year``, ``week``, and ``Year_Week`` and add canonical temporal columns.

    Adds ``week_number`` (``int64``), ``year_week`` (zero-padded ``YYYY-Www``),
    and ``week_start_date`` (ISO ``YYYY-MM-DD`` Monday of the ISO week).
    """
    out_df = df.copy()

    years = out_df["year"]
    if ((years < 1900) | (years > 2100)).any():
        bad_years = sorted(years[(years < 1900) | (years > 2100)].unique().tolist())
        raise InvalidDatasetError(f"Out-of-range year values detected: {bad_years}")

    week_str = out_df["week"].astype(str).str.strip()
    invalid_week_mask = ~week_str.str.match(WEEK_PATTERN)
    if invalid_week_mask.any():
        bad_weeks = week_str[invalid_week_mask].unique().tolist()[:10]
        raise InvalidDatasetError(f"Invalid week format values detected: {bad_weeks}")

    year_week_raw = out_df["Year_Week"].astype(str).str.strip()
    invalid_yw_mask = ~year_week_raw.str.match(YEAR_WEEK_PATTERN)
    if invalid_yw_mask.any():
        bad_yw = year_week_raw[invalid_yw_mask].unique().tolist()[:10]
        raise InvalidDatasetError(f"Invalid Year_Week format values detected: {bad_yw}")

    expected_yw = years.astype(str) + "-" + week_str.str.lower()
    inconsistent_mask = year_week_raw.str.lower() != expected_yw
    if inconsistent_mask.any():
        sample_bad = out_df.loc[
            inconsistent_mask, ["Year_Week", "year", "week"]
        ].head(5).to_dict(orient="records")
        raise InvalidDatasetError(
            f"Inconsistent Year_Week vs (year, week) values detected: {sample_bad}"
        )

    week_numbers = week_str.str.slice(1).astype("int64")
    unique_pairs = (
        pd.DataFrame({"year": years, "week_number": week_numbers})
        .drop_duplicates()
        .itertuples(index=False, name=None)
    )
    pair_to_iso_date: dict[tuple[int, int], str] = {}
    for yr, wk in unique_pairs:
        try:
            pair_to_iso_date[(int(yr), int(wk))] = date.fromisocalendar(
                int(yr), int(wk), 1
            ).isoformat()
        except ValueError as exc:
            raise InvalidDatasetError(
                f"Invalid ISO calendar week ({yr}, {wk}): {exc}"
            ) from exc

    out_df["Year_Week"] = year_week_raw.astype("string")
    out_df["week"] = week_str.str.lower().astype("string")
    out_df["week_number"] = week_numbers
    out_df["year_week"] = (
        years.astype(str) + "-W" + week_numbers.astype(str).str.zfill(2)
    ).astype("string")
    out_df["week_start_date"] = pd.Series(
        [
            pair_to_iso_date[(int(yr), int(wk))]
            for yr, wk in zip(years, week_numbers, strict=True)
        ],
        index=out_df.index,
        dtype="string",
    )

    unique_dates = pd.to_datetime(
        out_df["week_start_date"].drop_duplicates()
    ).sort_values()
    step_days = unique_dates.diff().dropna().dt.days.astype(int)
    step_day_counts = {
        str(int(days)): int(count)
        for days, count in step_days.value_counts().sort_index().items()
    }

    temporal_summary = {
        "min_year": int(years.min()),
        "max_year": int(years.max()),
        "min_week_number": int(week_numbers.min()),
        "max_week_number": int(week_numbers.max()),
        "unique_year_weeks": int(out_df["year_week"].nunique()),
        "min_week_start_date": str(out_df["week_start_date"].min()),
        "max_week_start_date": str(out_df["week_start_date"].max()),
        "week_start_date_step_days_counts": step_day_counts,
        "calendar_proxy_note": (
            "week_start_date is derived as the ISO-8601 Monday for (year, week_number). "
            "Because ISO years such as 2015 contain 53 weeks while the raw dataset "
            "encodes weeks w1..w52 per year, year boundaries after 53-week ISO years "
            "exhibit a 14-day step in week_start_date."
        ),
        "invalid_or_inconsistent_rows": 0,
    }

    if logger is not None:
        logger.record(
            stage="validation_and_transformation",
            action="validate_and_derive_temporal_columns",
            details=(
                "Validated year, week, and Year_Week consistency; added "
                "week_number, year_week, and week_start_date."
            ),
            rows_before=df.shape[0],
            rows_after=out_df.shape[0],
            columns_before=df.shape[1],
            columns_after=out_df.shape[1],
        )

    return out_df, temporal_summary


def detect_duplicate_panel_keys(
    df: pd.DataFrame,
    key_columns: tuple[str, ...] | None = None,
    logger: ProcessingLogger | None = None,
) -> dict[str, Any]:
    """Detect duplicate panel keys without silently dropping any observations."""
    resolved_keys = key_columns or (
        PANEL_KEY_COLUMNS if "year_week" in df.columns else RAW_PANEL_KEY_COLUMNS
    )
    for col in resolved_keys:
        if col not in df.columns:
            raise InvalidDatasetError(f"Panel key column '{col}' not found.")

    dup_mask = df.duplicated(subset=list(resolved_keys), keep="first")
    dup_count = int(dup_mask.sum())
    sample_duplicates = (
        df.loc[dup_mask, list(resolved_keys)].head(10).to_dict(orient="records")
    )

    result = {
        "key_columns": list(resolved_keys),
        "duplicate_panel_key_count": dup_count,
        "duplicate_panel_key_percentage": round((dup_count / len(df)) * 100.0, 4),
        "sample_duplicate_keys": sample_duplicates,
    }

    if logger is not None:
        logger.record(
            stage="validation",
            action="detect_duplicate_panel_keys",
            details=(
                f"Checked uniqueness of panel key {list(resolved_keys)}: "
                f"{dup_count} duplicate key row(s) found."
            ),
            rows_before=df.shape[0],
            rows_after=df.shape[0],
            columns_before=df.shape[1],
            columns_after=df.shape[1],
        )

    return result


def inspect_numerical_plausibility(
    df: pd.DataFrame,
    logger: ProcessingLogger | None = None,
) -> dict[str, Any]:
    """Identify potentially implausible numerical values for investigation only."""
    farmer = df["mean_farmer_price"]
    retail = df["retail_price"]
    both_valid = farmer.notna() & retail.notna()

    findings = {
        "non_positive_mean_farmer_price_count": int((farmer.dropna() <= 0).sum()),
        "non_positive_retail_price_count": int((retail.dropna() <= 0).sum()),
        "farmer_exceeds_retail_price_count": int(
            (farmer[both_valid] > retail[both_valid]).sum()
        ),
        "farmer_equals_retail_price_count": int(
            (farmer[both_valid] == retail[both_valid]).sum()
        ),
        "negative_rain_sum_count": int((df["rain_sum"].dropna() < 0).sum()),
        "negative_no_of_holidays_count": int((df["no_of_holidays"].dropna() < 0).sum()),
        "non_positive_diesel_price_count": int(
            (df["lanka_auto_diesel_price"].dropna() <= 0).sum()
        ),
        "non_positive_usd_exchange_rate_count": int(
            (df["usd_exchange_rate"].dropna() <= 0).sum()
        ),
    }

    if logger is not None:
        logger.record(
            stage="validation",
            action="inspect_numerical_plausibility",
            details=(
                "Checked price and covariate plausibility without removing rows: "
                f"non_positive_farmer={findings['non_positive_mean_farmer_price_count']}, "
                f"non_positive_retail={findings['non_positive_retail_price_count']}, "
                f"farmer_gt_retail={findings['farmer_exceeds_retail_price_count']}."
            ),
            rows_before=df.shape[0],
            rows_after=df.shape[0],
            columns_before=df.shape[1],
            columns_after=df.shape[1],
        )

    return findings


def analyze_missingness(
    df: pd.DataFrame,
    target_column: str = "mean_farmer_price",
) -> dict[str, Any]:
    """Analyze missingness across columns and group dimensions for ``target_column``."""
    num_rows = len(df)
    by_column = {
        str(col): {
            "count": int(df[col].isna().sum()),
            "percentage": round((int(df[col].isna().sum()) / num_rows) * 100.0, 4),
        }
        for col in df.columns
    }

    if target_column not in df.columns:
        raise InvalidDatasetError(f"Target missingness column '{target_column}' not found.")

    missing_mask = df[target_column].isna()
    missing_rows = df.loc[missing_mask]
    total_target_missing = int(missing_mask.sum())

    def _group_breakdown(group_col: str) -> dict[str, int]:
        if group_col not in missing_rows.columns or total_target_missing == 0:
            return {}
        counts = missing_rows[group_col].astype(str).value_counts()
        return {str(k): int(v) for k, v in counts.items()}

    pair_stats = (
        df.assign(_is_missing=missing_mask)
        .groupby(["retail_market", "vegetable_type"], observed=True)["_is_missing"]
        .agg(total_rows="size", missing_rows="sum")
        .reset_index()
    )
    pair_stats["missing_rows"] = pair_stats["missing_rows"].astype(int)
    pair_stats["missing_percentage"] = (
        pair_stats["missing_rows"] / pair_stats["total_rows"] * 100.0
    ).round(4)

    fully_missing_groups = pair_stats.loc[
        pair_stats["missing_rows"] == pair_stats["total_rows"],
        ["retail_market", "vegetable_type", "total_rows", "missing_rows"],
    ].to_dict(orient="records")

    partially_missing_groups = (
        pair_stats.loc[
            (pair_stats["missing_rows"] > 0)
            & (pair_stats["missing_rows"] < pair_stats["total_rows"]),
            [
                "retail_market",
                "vegetable_type",
                "total_rows",
                "missing_rows",
                "missing_percentage",
            ],
        ]
        .sort_values("missing_rows", ascending=False)
        .to_dict(orient="records")
    )

    week_col = "week_number" if "week_number" in missing_rows.columns else "week"

    return {
        "by_column": by_column,
        "target_column": target_column,
        "target_missing_count": total_target_missing,
        "target_missing_percentage": round((total_target_missing / num_rows) * 100.0, 4),
        "by_vegetable_type": _group_breakdown("vegetable_type"),
        "by_retail_market": _group_breakdown("retail_market"),
        "by_year": _group_breakdown("year"),
        "by_week": _group_breakdown(week_col),
        "fully_missing_series_count": len(fully_missing_groups),
        "fully_missing_series": fully_missing_groups,
        "partially_missing_series_count": len(partially_missing_groups),
        "partially_missing_series": partially_missing_groups,
    }


def sort_panel_chronologically(
    df: pd.DataFrame,
    logger: ProcessingLogger | None = None,
) -> pd.DataFrame:
    """Sort rows deterministically by ``vegetable_type``, ``retail_market``, ``year``, ``week_number``."""
    sort_cols = ["vegetable_type", "retail_market", "year", "week_number"]
    out_df = df.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)

    if logger is not None:
        logger.record(
            stage="transformation",
            action="sort_panel_chronologically",
            details=f"Sorted dataset deterministically by {sort_cols}.",
            rows_before=df.shape[0],
            rows_after=out_df.shape[0],
            columns_before=df.shape[1],
            columns_after=out_df.shape[1],
        )

    return out_df


def apply_missing_value_strategy(
    df: pd.DataFrame,
    strategy: MissingStrategy = "preserve",
    target_column: str = "mean_farmer_price",
    max_ffill_gap: int | None = None,
    logger: ProcessingLogger | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Apply a configurable missing-value strategy to ``target_column``.

    Strategies:
        - ``preserve``: Keep all missing values intact (default, leak-free).
        - ``group_ffill``: Causal forward-fill within chronologically sorted
          ``(vegetable_type, retail_market)`` groups; leading NaNs and
          100%-missing groups remain missing.
        - ``group_median``: Impute within ``(vegetable_type, retail_market)``
          using group medians (non-causal over full sample; for split-level
          experiments, fit medians on training splits only).
        - ``exclude_missing``: Drop rows where ``target_column`` is missing.
    """
    if strategy not in VALID_MISSING_STRATEGIES:
        raise InvalidDatasetError(
            f"Unsupported missing-value strategy '{strategy}'. "
            f"Choose one of: {list(VALID_MISSING_STRATEGIES)}."
        )
    if max_ffill_gap is not None and max_ffill_gap < 1:
        raise InvalidDatasetError("max_ffill_gap must be >= 1 when provided.")

    out_df = df.copy()
    before_missing_mask = out_df[target_column].isna()
    missing_before = int(before_missing_mask.sum())
    affected_before = {
        "by_vegetable_type": {
            str(k): int(v)
            for k, v in out_df.loc[before_missing_mask, "vegetable_type"]
            .astype(str)
            .value_counts()
            .items()
        },
        "by_retail_market": {
            str(k): int(v)
            for k, v in out_df.loc[before_missing_mask, "retail_market"]
            .astype(str)
            .value_counts()
            .items()
        },
    }

    imputed_flag_col = f"{target_column}_is_imputed"
    out_df[imputed_flag_col] = False
    num_imputed = 0
    num_excluded = 0

    if strategy == "preserve":
        justification = (
            "Conservative default: preserves original missingness without imputation "
            "because missingness is systematic (e.g., series with 100% missing farmer "
            "prices) and avoids introducing synthetic bias or data leakage prior to "
            "train/validation splitting."
        )
    elif strategy == "group_ffill":
        for req_col in ("vegetable_type", "retail_market", "year", "week_number"):
            if req_col not in out_df.columns:
                raise InvalidDatasetError(
                    f"Column '{req_col}' is required for chronological group_ffill."
                )
        # Sort chronologically internally before forward-filling so standalone calls
        # cannot accidentally leak future observations into earlier weeks.
        ordered = out_df.sort_values(
            ["vegetable_type", "retail_market", "year", "week_number"],
            kind="mergesort",
        )
        filled = (
            ordered.groupby(
                ["vegetable_type", "retail_market"], sort=False, observed=True
            )[target_column]
            .ffill(limit=max_ffill_gap)
            .reindex(out_df.index)
        )
        imputed_mask = before_missing_mask & filled.notna()
        out_df[target_column] = filled
        out_df[imputed_flag_col] = imputed_mask
        num_imputed = int(imputed_mask.sum())
        justification = (
            "Causal forward-fill within chronologically sorted (vegetable_type, "
            "retail_market) groups using only past observations (<= t). Leading NaNs "
            "and completely missing series remain NaN."
        )
    elif strategy == "group_median":
        group_medians = out_df.groupby(
            ["vegetable_type", "retail_market"], sort=False, observed=True
        )[target_column].transform("median")
        imputed_mask = before_missing_mask & group_medians.notna()
        out_df.loc[imputed_mask, target_column] = group_medians.loc[imputed_mask]
        out_df[imputed_flag_col] = imputed_mask
        num_imputed = int(imputed_mask.sum())
        justification = (
            "Group-level median imputation within (vegetable_type, retail_market) "
            "groups; series with 100% missing values remain NaN. Note: full-sample "
            "medians are non-causal and should be refit on training splits only in "
            "forecasting evaluation."
        )
    else:  # exclude_missing
        out_df = out_df.loc[~before_missing_mask].reset_index(drop=True)
        num_excluded = missing_before
        justification = (
            "Explicit exclusion of rows with missing target_column values when "
            "complete farmer-price observations are required by downstream analysis."
        )

    missing_after = int(out_df[target_column].isna().sum())

    summary = {
        "target_column": target_column,
        "imputed_indicator_column": imputed_flag_col,
        "method": strategy,
        "max_ffill_gap": max_ffill_gap if strategy == "group_ffill" else None,
        "missing_before": missing_before,
        "missing_after": missing_after,
        "num_imputed": num_imputed,
        "num_excluded": num_excluded,
        "justification": justification,
        "affected_observations": affected_before,
    }

    if logger is not None:
        logger.record(
            stage="missing_value_handling",
            action=f"apply_missing_strategy_{strategy}",
            details=(
                f"Strategy='{strategy}' on '{target_column}': "
                f"missing_before={missing_before}, missing_after={missing_after}, "
                f"imputed={num_imputed}, excluded={num_excluded}."
            ),
            rows_before=df.shape[0],
            rows_after=out_df.shape[0],
            columns_before=df.shape[1],
            columns_after=out_df.shape[1],
        )

    return out_df, summary


def validate_processed_dataframe(
    df: pd.DataFrame,
    raw_row_count: int,
    missing_strategy: MissingStrategy,
    expected_excluded_rows: int,
    logger: ProcessingLogger | None = None,
) -> dict[str, Any]:
    """Run post-processing validation checks on the cleaned DataFrame."""
    if any(str(col).startswith("Unnamed:") for col in df.columns):
        raise InvalidDatasetError("Processed DataFrame still contains Unnamed:* columns.")

    if df.duplicated(subset=list(PANEL_KEY_COLUMNS)).any():
        raise InvalidDatasetError("Processed DataFrame contains duplicate panel keys.")

    expected_rows = raw_row_count - expected_excluded_rows
    if len(df) != expected_rows:
        raise InvalidDatasetError(
            f"Row count mismatch: expected {expected_rows}, got {len(df)}."
        )

    if df["retail_price"].isna().any():
        raise InvalidDatasetError("Processed DataFrame contains missing retail_price values.")

    if missing_strategy == "exclude_missing" and df["mean_farmer_price"].isna().any():
        raise InvalidDatasetError(
            "Processed DataFrame still contains missing mean_farmer_price after exclusion."
        )

    if not pd.api.types.is_integer_dtype(df["week_number"]):
        raise InvalidDatasetError("week_number must have an integer dtype.")

    if not pd.api.types.is_bool_dtype(df["mean_farmer_price_is_imputed"]):
        raise InvalidDatasetError("mean_farmer_price_is_imputed must have a bool dtype.")

    validation_report = {
        "status": "passed",
        "rows_before_processing": int(raw_row_count),
        "rows_after_processing": int(len(df)),
        "columns_after_processing": int(df.shape[1]),
        "duplicate_panel_keys_after_processing": 0,
        "missing_counts_after_processing": {
            str(col): int(df[col].isna().sum()) for col in df.columns
        },
        "dtypes_after_processing": {
            str(col): str(dtype) for col, dtype in df.dtypes.items()
        },
        "price_summary_after_processing": {
            "mean_farmer_price": {
                "count": int(df["mean_farmer_price"].count()),
                "min": _to_json_number(df["mean_farmer_price"].min()),
                "max": _to_json_number(df["mean_farmer_price"].max()),
            },
            "retail_price": {
                "count": int(df["retail_price"].count()),
                "min": _to_json_number(df["retail_price"].min()),
                "max": _to_json_number(df["retail_price"].max()),
            },
        },
    }

    if logger is not None:
        logger.record(
            stage="post_validation",
            action="validate_processed_dataframe",
            details=(
                f"All post-processing validation checks passed "
                f"(rows={len(df)}, cols={df.shape[1]})."
            ),
            rows_before=df.shape[0],
            rows_after=df.shape[0],
            columns_before=df.shape[1],
            columns_after=df.shape[1],
        )

    return validation_report


def preprocess_dataframe(
    raw_df: pd.DataFrame,
    missing_strategy: MissingStrategy = "preserve",
    max_ffill_gap: int | None = None,
    source_name: str | None = None,
    source_sha256: str | None = None,
) -> tuple[pd.DataFrame, dict[str, Any], pd.DataFrame]:
    """Run the full preprocessing pipeline on a raw DataFrame.

    Returns:
        Tuple of ``(processed_df, report_dict, log_df)``.
    """
    if not isinstance(raw_df, pd.DataFrame):
        raise InvalidDatasetError(
            f"Expected a pandas.DataFrame, got {type(raw_df).__name__}."
        )
    if raw_df.empty:
        raise InvalidDatasetError("Cannot preprocess an empty DataFrame.")

    logger = ProcessingLogger()
    raw_rows, raw_cols = raw_df.shape
    logger.record(
        stage="ingestion",
        action="validate_raw_input",
        details=f"Loaded raw dataset '{source_name or 'in-memory DataFrame'}'.",
        rows_before=raw_rows,
        rows_after=raw_rows,
        columns_before=raw_cols,
        columns_after=raw_cols,
    )

    validate_required_columns(raw_df)
    df, dropped_unnamed = remove_empty_unnamed_columns(raw_df, logger=logger)
    df, categorical_changes = standardize_categorical_columns(df, logger=logger)
    df = enforce_numerical_dtypes(df, logger=logger)
    df, temporal_summary = validate_and_derive_temporal_columns(df, logger=logger)

    duplicate_findings = detect_duplicate_panel_keys(df, logger=logger)
    if duplicate_findings["duplicate_panel_key_count"] > 0:
        raise InvalidDatasetError(
            f"Detected {duplicate_findings['duplicate_panel_key_count']} duplicate "
            f"panel keys for {PANEL_KEY_COLUMNS}."
        )

    plausibility_findings = inspect_numerical_plausibility(df, logger=logger)
    missingness_analysis = analyze_missingness(df, target_column="mean_farmer_price")

    df = sort_panel_chronologically(df, logger=logger)
    df, missing_handling_summary = apply_missing_value_strategy(
        df,
        strategy=missing_strategy,
        target_column="mean_farmer_price",
        max_ffill_gap=max_ffill_gap,
        logger=logger,
    )

    validation_report = validate_processed_dataframe(
        df,
        raw_row_count=raw_rows,
        missing_strategy=missing_strategy,
        expected_excluded_rows=missing_handling_summary["num_excluded"],
        logger=logger,
    )

    report = {
        "preprocessing_version": PREPROCESSING_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": {
            "filename": source_name,
            "sha256_before": source_sha256,
            "raw_dimensions": {"num_rows": int(raw_rows), "num_columns": int(raw_cols)},
        },
        "cleaning": {
            "dropped_empty_columns": dropped_unnamed,
            "categorical_whitespace_fixes": categorical_changes,
            "duplicate_panel_keys": duplicate_findings,
            "temporal_validation": temporal_summary,
            "numerical_plausibility_flags": plausibility_findings,
        },
        "missingness_analysis": missingness_analysis,
        "missing_value_handling": missing_handling_summary,
        "validation": validation_report,
        "processing_log": logger.entries,
    }

    return df, report, logger.to_dataframe()


def run_preprocessing_pipeline(
    csv_path: Path | str,
    output_dir: Path | str = Path("data") / "processed",
    missing_strategy: MissingStrategy = "preserve",
    max_ffill_gap: int | None = None,
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, Path]]:
    """Execute end-to-end preprocessing on a CSV file and write outputs.

    Writes:
        - ``agricultural_prices_cleaned.csv``
        - ``preprocessing_report.json``
        - ``preprocessing_log.csv``
    """
    input_path = Path(csv_path)
    raw_df = load_csv_dataset(input_path)
    sha_before = compute_file_sha256(input_path)

    processed_df, report, log_df = preprocess_dataframe(
        raw_df=raw_df,
        missing_strategy=missing_strategy,
        max_ffill_gap=max_ffill_gap,
        source_name=input_path.name,
        source_sha256=sha_before,
    )

    sha_after = compute_file_sha256(input_path)
    if sha_before != sha_after:
        raise InvalidDatasetError("Source CSV checksum changed unexpectedly during processing.")
    report["source"]["sha256_after"] = sha_after
    report["source"]["source_unmodified"] = True

    if not isinstance(output_dir, (Path, str)) or not str(output_dir).strip():
        raise InvalidDatasetError("Output directory must be a non-empty string or Path.")
    out_dir = Path(output_dir)
    if out_dir.exists() and not out_dir.is_dir():
        raise InvalidDatasetError(f"Output path is not a directory: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    cleaned_csv_path = out_dir / "agricultural_prices_cleaned.csv"
    report_json_path = out_dir / "preprocessing_report.json"
    log_csv_path = out_dir / "preprocessing_log.csv"

    processed_df.to_csv(cleaned_csv_path, index=False)
    log_df.to_csv(log_csv_path, index=False)
    with report_json_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")

    output_paths = {
        "cleaned_csv": cleaned_csv_path,
        "report_json": report_json_path,
        "log_csv": log_csv_path,
    }
    return processed_df, report, output_paths


def format_preprocessing_summary(report: dict[str, Any]) -> str:
    """Format a concise human-readable summary of a preprocessing run."""
    src = report["source"]
    cleaning = report["cleaning"]
    missing = report["missing_value_handling"]
    validation = report["validation"]

    lines = [
        f"AgriPrice-UQ Data Preprocessing v{report.get('preprocessing_version', PREPROCESSING_VERSION)}",
        f"Source: {src.get('filename') or 'in-memory DataFrame'}",
        (
            f"Raw Dimensions: {src['raw_dimensions']['num_rows']} rows x "
            f"{src['raw_dimensions']['num_columns']} columns"
        ),
        (
            f"Processed Dimensions: {validation['rows_after_processing']} rows x "
            f"{validation['columns_after_processing']} columns"
        ),
        f"Dropped Empty Columns: {cleaning['dropped_empty_columns']}",
        (
            f"Duplicate Panel Keys: "
            f"{cleaning['duplicate_panel_keys']['duplicate_panel_key_count']}"
        ),
        (
            f"Missing '{missing['target_column']}' Strategy: {missing['method']} "
            f"(before={missing['missing_before']}, after={missing['missing_after']}, "
            f"imputed={missing['num_imputed']}, excluded={missing['num_excluded']})"
        ),
        (
            f"Plausibility Flags (retained): "
            f"farmer_gt_retail={cleaning['numerical_plausibility_flags']['farmer_exceeds_retail_price_count']}, "
            f"non_positive_farmer={cleaning['numerical_plausibility_flags']['non_positive_mean_farmer_price_count']}, "
            f"non_positive_retail={cleaning['numerical_plausibility_flags']['non_positive_retail_price_count']}"
        ),
        f"Validation Status: {validation['status']}",
    ]
    return "\n".join(lines)
