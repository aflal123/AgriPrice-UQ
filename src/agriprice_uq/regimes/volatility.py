"""Past-only rolling log-return volatility regime classification."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd

from agriprice_uq.regimes.seasonal import RegimeError


def compute_series_volatility_regimes(
    panel_df: pd.DataFrame,
    *,
    target_column: str = "retail_price",
    window_returns: int = 13,
    train_start_seq_idx: int = 0,
    train_end_seq_idx: int = 259,
    ddof: int = 1,
    frozen_thresholds: Mapping[tuple[str, str], float] | pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, Any]]]:
    """Classify Low/High Volatility regimes strictly from past weekly log-returns.

    For a forecast targeting week ``t``, computes weekly log-price returns
    ``r_s = log(P_s) - log(P_{s-1})`` and takes the sample standard deviation (``ddof=1``)
    over the preceding ``window_returns = 13`` returns ``[r_{t-13}, ..., r_{t-1}]``.
    This strictly depends only on the 14 historical prices ``P_{t-14}..P_{t-1}`` and never
    touches ``P_t`` or any future observation.

    Per-series median thresholds are computed strictly across eligible observations in
    ``[train_start_seq_idx, train_end_seq_idx]`` (or reused unchanged when
    ``frozen_thresholds`` is supplied). Observations with ``volatility > threshold`` are
    labeled ``"High Volatility"`` and ``volatility <= threshold`` are labeled
    ``"Low Volatility"``.
    """
    if window_returns < 2:
        raise RegimeError(f"window_returns must be >= 2, got {window_returns!r}.")
    if ddof not in (0, 1):
        raise RegimeError(f"ddof must be 0 or 1, got {ddof!r}.")
    if train_start_seq_idx < 0 or train_end_seq_idx < train_start_seq_idx:
        raise RegimeError(
            f"Invalid training range [{train_start_seq_idx}, {train_end_seq_idx}]."
        )

    required = {"vegetable_type", "retail_market", "year_week", target_column}
    missing = sorted(required - set(panel_df.columns))
    if missing:
        raise RegimeError(f"Panel DataFrame missing required volatility columns: {missing}")

    work = panel_df.copy()
    if "sequential_index" not in work.columns:
        if "year" not in work.columns or "week_number" not in work.columns:
            raise RegimeError(
                "Panel DataFrame requires sequential_index (or year & week_number)."
            )
        base_year = int(work["year"].min())
        work["sequential_index"] = (
            (work["year"].astype(int) - base_year) * 52
            + (work["week_number"].astype(int) - 1)
        ).astype("int64")

    if work.duplicated(subset=["vegetable_type", "retail_market", "sequential_index"]).any():
        raise RegimeError(
            "Duplicate (vegetable_type, retail_market, sequential_index) keys encountered."
        )

    frozen_map: dict[tuple[str, str], float] | None = None
    if frozen_thresholds is not None:
        if isinstance(frozen_thresholds, pd.DataFrame):
            req_t = {"vegetable_type", "retail_market", "volatility_threshold"}
            if not req_t.issubset(frozen_thresholds.columns):
                raise RegimeError(
                    f"frozen_thresholds DataFrame missing required columns: {sorted(req_t)}"
                )
            frozen_map = {
                (str(r.vegetable_type), str(r.retail_market)): float(r.volatility_threshold)
                for r in frozen_thresholds.itertuples(index=False)
            }
        else:
            frozen_map = {(str(k[0]), str(k[1])): float(v) for k, v in frozen_thresholds.items()}

    required_history_prices = window_returns + 1  # e.g., 14 prices -> 13 contiguous returns
    label_rows: list[dict[str, Any]] = []
    threshold_rows: list[dict[str, Any]] = []
    exclusions: list[dict[str, Any]] = []

    for (veg, mkt), grp in work.groupby(["vegetable_type", "retail_market"], sort=True):
        veg_s, mkt_s = str(veg), str(mkt)
        grp_sorted = grp.sort_values("sequential_index", kind="mergesort").reset_index(drop=True)
        seq = grp_sorted["sequential_index"].to_numpy(dtype=np.int64)
        prices = pd.to_numeric(grp_sorted[target_column], errors="coerce").to_numpy(dtype=np.float64)
        yr_wks = grp_sorted["year_week"].astype(str).tolist()

        # Map seq_idx -> position for strict O(1) contiguous lookback verification
        seq_to_pos = {int(s): idx for idx, s in enumerate(seq)}
        vols = np.full(len(grp_sorted), np.nan, dtype=np.float64)
        statuses: list[str] = []

        for idx, target_seq in enumerate(seq):
            t_int = int(target_seq)
            needed_seqs = [t_int - offset for offset in range(required_history_prices, 0, -1)]
            if any(s not in seq_to_pos for s in needed_seqs):
                statuses.append("insufficient_history")
                continue

            hist_prices = np.array(
                [prices[seq_to_pos[s]] for s in needed_seqs],
                dtype=np.float64,
            )
            if not np.all(np.isfinite(hist_prices)) or np.any(hist_prices <= 0.0):
                statuses.append("invalid_price_history")
                continue

            log_returns = np.diff(np.log(hist_prices))
            vol_val = float(np.std(log_returns, ddof=ddof))
            if not np.isfinite(vol_val):
                statuses.append("invalid_volatility")
                continue

            vols[idx] = vol_val
            statuses.append("valid")

        if frozen_map is not None:
            if (veg_s, mkt_s) not in frozen_map:
                exclusions.append(
                    {
                        "vegetable_type": veg_s,
                        "retail_market": mkt_s,
                        "reason": "missing_frozen_threshold",
                    }
                )
                continue
            threshold = float(frozen_map[(veg_s, mkt_s)])
            threshold_source = "frozen_reference"
            train_eligible_cnt = int(
                np.sum(
                    (seq >= train_start_seq_idx)
                    & (seq <= train_end_seq_idx)
                    & np.isfinite(vols)
                )
            )
        else:
            train_mask = (
                (seq >= train_start_seq_idx)
                & (seq <= train_end_seq_idx)
                & np.isfinite(vols)
            )
            train_vols = vols[train_mask]
            train_eligible_cnt = int(len(train_vols))
            if train_eligible_cnt == 0:
                exclusions.append(
                    {
                        "vegetable_type": veg_s,
                        "retail_market": mkt_s,
                        "reason": "no_eligible_training_volatility_observations",
                    }
                )
                continue
            threshold = float(np.median(train_vols))
            threshold_source = "training_window_median"

        equal_cnt = 0
        for idx, target_seq in enumerate(seq):
            v = vols[idx]
            st = statuses[idx]
            if st == "valid" and np.isfinite(v):
                if v == threshold:
                    equal_cnt += 1
                regime = "High Volatility" if v > threshold else "Low Volatility"
            else:
                regime = "Excluded"
            label_rows.append(
                {
                    "vegetable_type": veg_s,
                    "retail_market": mkt_s,
                    "target_seq_idx": int(target_seq),
                    "target_year_week": yr_wks[idx],
                    "rolling_volatility": None if not np.isfinite(v) else float(v),
                    "volatility_threshold": threshold,
                    "volatility_regime": regime,
                    "volatility_status": st,
                }
            )

        threshold_rows.append(
            {
                "vegetable_type": veg_s,
                "retail_market": mkt_s,
                "train_start_seq_idx": int(train_start_seq_idx),
                "train_end_seq_idx": int(train_end_seq_idx),
                "window_returns": int(window_returns),
                "required_history_prices": int(required_history_prices),
                "ddof": int(ddof),
                "eligible_training_observations": train_eligible_cnt,
                "volatility_threshold": threshold,
                "threshold_source": threshold_source,
                "equal_threshold_boundary_rule": "Low Volatility (<= threshold)",
                "equal_threshold_count_across_span": equal_cnt,
            }
        )

    labels_df = pd.DataFrame(label_rows)
    thresholds_df = pd.DataFrame(threshold_rows)
    if not labels_df.empty:
        labels_df = labels_df.sort_values(
            ["vegetable_type", "retail_market", "target_seq_idx"], kind="mergesort"
        ).reset_index(drop=True)
    return labels_df, thresholds_df, exclusions
