"""Shared strict boolean, provenance, and calibration-window validation helpers."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


VALID_CALIBRATION_SELECTION_MODES: tuple[str, ...] = ("latest_chronological",)
PROTOCOL_APPROVED_LABEL = "APPROVED PROTOCOL — OFFICIAL RESULTS"
PROTOCOL_PROPOSED_LABEL = "PROPOSED PROTOCOL — DIAGNOSTIC RESEARCH RESULTS"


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


def parse_strict_positive_int(value: Any, field_name: str) -> int:
    """Validate a strict positive integer before any numeric cast.

    Rejects booleans (``True``/``False``), floats (including whole-valued floats
    like ``26.0`` or fractional ``26.5``), strings, ``None``, zero, and negatives.
    """
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(
            f"Configuration field '{field_name}' must be a strict integer >= 1, "
            f"got {value!r} ({type(value).__name__})."
        )
    int_val = int(value)
    if int_val < 1:
        raise ValueError(
            f"Configuration field '{field_name}' must be >= 1, got {int_val!r}."
        )
    return int_val


def parse_strict_non_negative_int(value: Any, field_name: str) -> int:
    """Validate a strict non-negative integer before any numeric cast.

    Rejects booleans, floats (including ``0.0`` or ``1.5``), strings, ``None``, and negatives.
    """
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(
            f"Field '{field_name}' must be a strict integer >= 0, "
            f"got {value!r} ({type(value).__name__})."
        )
    int_val = int(value)
    if int_val < 0:
        raise ValueError(
            f"Field '{field_name}' must be >= 0, got {int_val!r}."
        )
    return int_val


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


def compute_sha256(file_path: Path | str) -> str:
    """Compute hex SHA-256 digest of a file cleanly."""
    path = Path(file_path)
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_file_provenance_sha256(
    file_path: Path | str,
    expected_sha256: str | None,
    *,
    label: str,
) -> tuple[str, list[str]]:
    """Verify a file's SHA-256 against recorded provenance when available."""
    actual_sha = compute_sha256(file_path)
    if expected_sha256 is not None:
        if str(expected_sha256) != actual_sha:
            raise ValueError(
                f"Provenance SHA-256 mismatch for {label}: "
                f"expected {expected_sha256}, actual {actual_sha}."
            )
        return actual_sha, []
    return actual_sha, [
        f"Legacy provenance notice: source metadata lacked recorded {label} SHA-256; "
        "restricted to diagnostic evaluation."
    ]


def resolve_protocol_gate(
    source_meta: dict[str, Any] | None,
    *,
    cfg_split_approved: bool | None = None,
    allow_proposed_split: bool = False,
    source_metadata_present: bool = False,
    incomplete_provenance_reasons: list[str] | tuple[str, ...] | None = None,
) -> tuple[bool, str, list[str]]:
    """Validate protocol approval status and ensure missing/incomplete metadata stays diagnostic-only."""
    warnings_out: list[str] = list(incomplete_provenance_reasons or [])
    if cfg_split_approved is not None:
        cfg_flag = parse_strict_bool(cfg_split_approved, "split_approved")
    else:
        cfg_flag = None

    has_valid_meta = bool(
        source_metadata_present
        and isinstance(source_meta, dict)
        and str(source_meta.get("run_id", "")).strip()
    )

    if has_valid_meta and isinstance(source_meta, dict):
        split_manifest_chk = source_meta.get("split_manifest")
        chk_approved: bool | None = None
        if isinstance(split_manifest_chk, dict) and "split_approved" in split_manifest_chk:
            chk_approved = parse_strict_bool(
                split_manifest_chk["split_approved"], "source_meta.split_manifest.split_approved"
            )
        elif "split_approved" in source_meta:
            chk_approved = parse_strict_bool(
                source_meta["split_approved"], "source_meta.split_approved"
            )
        src_protocol_chk = source_meta.get("protocol_label")
        if chk_approved is not None and src_protocol_chk is not None:
            upper_p = str(src_protocol_chk).upper()
            if not chk_approved and "APPROVED" in upper_p and "UNAPPROVED" not in upper_p:
                raise ValueError(
                    f"Provenance mismatch: source protocol_label={src_protocol_chk!r} claims approved while split_approved=false."
                )
            if chk_approved and "PROPOSED" in upper_p:
                raise ValueError(
                    f"Provenance mismatch: source protocol_label={src_protocol_chk!r} claims proposed while split_approved=true."
                )

    if not has_valid_meta or warnings_out:
        if not has_valid_meta:
            warnings_out.append(
                "Source run metadata is missing or incomplete; execution restricted to diagnostic protocol."
            )
        if cfg_flag is True or (
            has_valid_meta
            and isinstance(source_meta, dict)
            and (
                (isinstance(source_meta.get("split_manifest"), dict) and source_meta["split_manifest"].get("split_approved") is True)
                or source_meta.get("split_approved") is True
            )
        ):
            raise ValueError(
                "Missing or incomplete source provenance cannot authorize an official approved experiment "
                f"(reasons: {warnings_out})."
            )
        if not allow_proposed_split:
            raise ValueError(
                "Chronological split gate blocked execution: source metadata missing/incomplete or unapproved. "
                "Pass allow_proposed_split=True (--allow-proposed-split) explicitly for diagnostic runs."
            )
        return False, PROTOCOL_PROPOSED_LABEL, warnings_out

    assert source_meta is not None
    split_manifest = source_meta.get("split_manifest")
    if isinstance(split_manifest, dict) and "split_approved" in split_manifest:
        split_approved = parse_strict_bool(
            split_manifest["split_approved"], "source_meta.split_manifest.split_approved"
        )
    elif "split_approved" in source_meta:
        split_approved = parse_strict_bool(
            source_meta["split_approved"], "source_meta.split_approved"
        )
    else:
        raise ValueError(
            "Source metadata missing explicit boolean split_approved status."
        )

    if cfg_flag is True and not split_approved:
        raise ValueError(
            "Provenance mismatch: config split_approved=true conflicts with source metadata split_approved=false."
        )

    src_protocol = source_meta.get("protocol_label")
    if src_protocol is not None:
        upper_p = str(src_protocol).upper()
        if not split_approved and "APPROVED" in upper_p and "UNAPPROVED" not in upper_p:
            raise ValueError(
                f"Provenance mismatch: source protocol_label={src_protocol!r} claims approved while split_approved=false."
            )
        if split_approved and "PROPOSED" in upper_p:
            raise ValueError(
                f"Provenance mismatch: source protocol_label={src_protocol!r} claims proposed while split_approved=true."
            )

    if not split_approved and not allow_proposed_split:
        raise ValueError(
            "Chronological split gate blocked execution: split_approved=false in source metadata. "
            "Pass allow_proposed_split=True (--allow-proposed-split) explicitly for diagnostic evaluation."
        )

    label = PROTOCOL_APPROVED_LABEL if split_approved else PROTOCOL_PROPOSED_LABEL
    return split_approved, label, warnings_out


def resolve_calibration_window(
    available_range: tuple[int, int] | None,
    *,
    calibration_budget: int,
    selection_mode: str = "latest_chronological",
) -> dict[str, Any]:
    """Select an explicit chronological calibration window without mutating source history."""
    if selection_mode not in VALID_CALIBRATION_SELECTION_MODES:
        raise ValueError(
            f"Unsupported calibration_selection_mode={selection_mode!r}; "
            f"must be one of {list(VALID_CALIBRATION_SELECTION_MODES)}."
        )
    budget = parse_strict_positive_int(calibration_budget, "calibration_budget")

    if available_range is None:
        return {
            "available_calibration_range": None,
            "available_calibration_samples": None,
            "requested_calibration_budget": budget,
            "selected_calibration_range": None,
            "calibration_selection_mode": selection_mode,
        }

    avail_start, avail_end = int(available_range[0]), int(available_range[1])
    if avail_end < avail_start:
        raise ValueError(
            f"Invalid available calibration range [{avail_start}, {avail_end}]."
        )
    avail_samples = avail_end - avail_start + 1
    if budget > avail_samples:
        raise ValueError(
            f"Requested calibration_budget={budget} exceeds available source calibration "
            f"samples={avail_samples} in [{avail_start}, {avail_end}]."
        )

    sel_start = avail_end - budget + 1
    sel_end = avail_end
    return {
        "available_calibration_range": [avail_start, avail_end],
        "available_calibration_samples": avail_samples,
        "requested_calibration_budget": budget,
        "selected_calibration_range": [sel_start, sel_end],
        "calibration_selection_mode": selection_mode,
    }
