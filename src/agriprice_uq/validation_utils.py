"""Shared strict boolean and provenance validation helpers."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def parse_strict_bool(value: Any, field_name: str) -> bool:
    """Validate and return a strict Python boolean value.

    Rejects strings (e.g. ``"false"``), integers (``0``/``1``), ``None``,
    and other non-boolean types so misconfigured flags cannot silently coerce
    via ``bool(...)``.
    """
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    raise ValueError(
        f"Configuration field '{field_name}' must be an explicit boolean (true/false), "
        f"got {value!r} ({type(value).__name__})."
    )


def parse_strict_bool_series(series: pd.Series, column_name: str) -> np.ndarray:
    """Validate and convert a DataFrame column containing strictly boolean values.

    Accepts ``bool`` dtype directly or object columns whose every element is an
    actual ``bool`` / ``np.bool_``. Rejects missing values, strings (``"False"``,
    ``"yes"``), numeric ``0``/``1``, or mixed types instead of coercing with
    ``.astype(bool)``.
    """
    if pd.api.types.is_bool_dtype(series.dtype):
        return series.to_numpy(dtype=bool)
    if series.isna().any():
        bad = int(series.isna().sum())
        raise ValueError(
            f"Column '{column_name}' contains {bad} missing values; expected strict booleans."
        )
    out = np.empty(len(series), dtype=bool)
    for idx, val in enumerate(series.tolist()):
        if isinstance(val, (bool, np.bool_)):
            out[idx] = bool(val)
        else:
            raise ValueError(
                f"Column '{column_name}' contains non-boolean value {val!r} "
                f"({type(val).__name__}) at position {idx}; expected strict booleans."
            )
    return out
