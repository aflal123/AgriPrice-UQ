"""Pooled LightGBM one-week-ahead baseline forecaster for E1."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd

from agriprice_uq.forecasting.base import ForecastingError, validate_training_series
from agriprice_uq.experiment_protocol_validation import (
    compute_sha256,
    parse_strict_bool,
    parse_strict_non_negative_int,
)


DEFAULT_LAGS: tuple[int, ...] = (1, 2, 4, 13, 52)
DEFAULT_ROLLING_WINDOWS: tuple[int, ...] = (4, 13)
DEFAULT_LGBM_PARAMS: dict[str, Any] = {
    "n_estimators": 200,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_child_samples": 20,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
}


@dataclass(frozen=True)
class PooledFeatureSpec:
    """Feature configuration for pre-origin pooled LightGBM forecasting."""

    lags: tuple[int, ...] = DEFAULT_LAGS
    rolling_windows: tuple[int, ...] = DEFAULT_ROLLING_WINDOWS
    weeks_per_year: int = 52
    include_entity_features: bool = False

    def __post_init__(self) -> None:
        if not self.lags or any(int(k) < 1 for k in self.lags):
            raise ForecastingError(f"lags must be non-empty positive integers, got {self.lags!r}.")
        if any(int(w) < 2 for w in self.rolling_windows):
            raise ForecastingError(
                f"rolling_windows must all be >= 2, got {self.rolling_windows!r}."
            )
        if int(self.weeks_per_year) < 1:
            raise ForecastingError(f"weeks_per_year must be >= 1, got {self.weeks_per_year!r}.")

    @property
    def min_history_length(self) -> int:
        """Minimum pre-origin history length required to compute all features without NaNs."""
        max_lag = max(int(k) for k in self.lags)
        max_win = max(int(w) for w in self.rolling_windows) if self.rolling_windows else 1
        return max(max_lag, max_win, 2)


def compute_pre_origin_feature_row(
    y_history: np.ndarray | list[float],
    target_week_number: int,
    spec: PooledFeatureSpec,
    *,
    vegetable_code: int | None = None,
    market_code: int | None = None,
) -> dict[str, float | int]:
    """Compute strictly pre-origin tabular features for 1-step-ahead target ``o + 1``.

    Args:
        y_history: Strictly observed target values up to and including forecast origin ``o``.
            No observations beyond ``o`` may be supplied.
        target_week_number: Known calendar week number (1..weeks_per_year) of target ``o + 1``.
        spec: Feature specification controlling lags, rolling windows, and entity IDs.
        vegetable_code: Deterministic encoded integer ID for ``vegetable_type`` when enabled.
        market_code: Deterministic encoded integer ID for ``retail_market`` when enabled.
    """
    hist = validate_training_series(y_history, min_length=spec.min_history_length)
    row: dict[str, float | int] = {}

    for lag in sorted({int(k) for k in spec.lags}):
        row[f"lag_{lag}"] = float(hist[-lag])

    row["diff_1"] = float(hist[-1] - hist[-2])

    for win in sorted({int(w) for w in spec.rolling_windows}):
        window_slice = hist[-win:]
        row[f"roll_mean_{win}"] = float(np.mean(window_slice))
        row[f"roll_std_{win}"] = float(np.std(window_slice, ddof=0))

    wk = int(target_week_number)
    angle = 2.0 * np.pi * float(wk - 1) / float(spec.weeks_per_year)
    row["target_week_number"] = wk
    row["target_week_sin"] = float(np.sin(angle))
    row["target_week_cos"] = float(np.cos(angle))

    if spec.include_entity_features:
        if vegetable_code is None or market_code is None:
            raise ForecastingError(
                "vegetable_code and market_code are required when include_entity_features=True."
            )
        row["vegetable_code"] = int(vegetable_code)
        row["market_code"] = int(market_code)

    return row


class PooledLightGBMForecaster:
    """Global pooled LightGBM 1-week-ahead point forecaster trained on pre-origin features."""

    model_name: str = "pooled_lgbm"

    def __init__(
        self,
        lags: tuple[int, ...] = DEFAULT_LAGS,
        rolling_windows: tuple[int, ...] = DEFAULT_ROLLING_WINDOWS,
        weeks_per_year: int = 52,
        include_entity_features: bool = False,
        random_seed: int = 42,
        n_jobs: int = 1,
        lgbm_params: dict[str, Any] | None = None,
    ) -> None:
        self.spec = PooledFeatureSpec(
            lags=tuple(int(x) for x in lags),
            rolling_windows=tuple(int(x) for x in rolling_windows),
            weeks_per_year=int(weeks_per_year),
            include_entity_features=bool(include_entity_features),
        )
        self.random_seed = int(random_seed)
        self.n_jobs = max(1, int(n_jobs))
        merged = dict(DEFAULT_LGBM_PARAMS)
        if lgbm_params:
            merged.update(lgbm_params)
        self.lgbm_params = merged

        self._model: lgb.Booster | None = None
        self._feature_columns: list[str] = []
        self._vegetable_mapping: dict[str, int] = {}
        self._market_mapping: dict[str, int] = {}
        self._train_row_count: int = 0
        self._training_boundary_summary: dict[str, Any] = {}

    def _fit_entity_encoders(self, series_records: list[dict[str, Any]]) -> None:
        vegetables = sorted({str(rec["vegetable_type"]) for rec in series_records})
        markets = sorted({str(rec["retail_market"]) for rec in series_records})
        self._vegetable_mapping = {v: idx for idx, v in enumerate(vegetables)}
        self._market_mapping = {m: idx for idx, m in enumerate(markets)}

    def build_training_table(
        self,
        series_records: list[dict[str, Any]],
        max_target_seq_idx: int,
        *,
        train_start_seq_idx: int = 0,
        allow_pre_window_warmup: bool = False,
    ) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
        """Construct pooled strictly pre-origin design matrix inside training boundaries.

        Args:
            series_records: Input series records ordered sequentially from index 0.
            max_target_seq_idx: Inclusive upper bound for both training features and targets.
            train_start_seq_idx: Inclusive lower bound for supervised training targets (or the
                entire accessible history when ``allow_pre_window_warmup=False``).
            allow_pre_window_warmup: When ``False`` (default), observations ``< train_start_seq_idx``
                never enter feature computation; the first ``min_history_length`` observations inside
                ``[train_start_seq_idx .. max_target_seq_idx]`` serve only as historical feature warm-up.
                When ``True``, supervised targets span ``[max(train_start_seq_idx, min_history_length) .. max_target_seq_idx]``
                and lag warm-up draws strictly from earlier training observations ``[max(0, first_target - min_history_length) ..]``
                without touching any index ``> max_target_seq_idx``.
        """
        if not series_records:
            raise ForecastingError("series_records must not be empty for PooledLightGBMForecaster.")
        try:
            start_idx = parse_strict_non_negative_int(train_start_seq_idx, "train_start_seq_idx")
            end_idx = parse_strict_non_negative_int(max_target_seq_idx, "max_target_seq_idx")
            use_pre_warmup = parse_strict_bool(allow_pre_window_warmup, "allow_pre_window_warmup")
        except ValueError as exc:
            raise ForecastingError(str(exc)) from exc

        if start_idx > end_idx:
            raise ForecastingError(
                f"train_start_seq_idx ({start_idx}) must be <= max_target_seq_idx ({end_idx})."
            )

        min_hist = self.spec.min_history_length
        nominal_history_length = int(end_idx - start_idx + 1)

        if use_pre_warmup:
            first_supervised_target = max(start_idx, min_hist)
            if first_supervised_target > end_idx:
                raise ForecastingError(
                    f"No supervised targets in [{start_idx}, {end_idx}] after warm-up={min_hist}."
                )
            history_start_idx = max(0, first_supervised_target - min_hist)
            warmup_start_idx = history_start_idx
            warmup_end_idx = first_supervised_target - 1
        else:
            history_start_idx = start_idx
            first_supervised_target = start_idx + min_hist
            if first_supervised_target > end_idx:
                raise ForecastingError(
                    f"Window [{start_idx}, {end_idx}] has length {nominal_history_length}, "
                    f"which is insufficient for min_history_length={min_hist} + 1 target "
                    f"(requires >= {min_hist + 1})."
                )
            warmup_start_idx = start_idx
            warmup_end_idx = start_idx + min_hist - 1

        self._fit_entity_encoders(series_records)

        feature_rows: list[dict[str, float | int]] = []
        targets: list[float] = []
        meta_rows: list[dict[str, Any]] = []
        per_series_counts: list[int] = []

        for rec in series_records:
            y = np.asarray(rec["y"], dtype=np.float64)
            week_nums = np.asarray(rec["week_numbers"], dtype=np.int64)
            if len(y) != len(week_nums):
                raise ForecastingError("Series y and week_numbers lengths must match.")
            if end_idx >= len(y):
                raise ForecastingError(
                    f"max_target_seq_idx={end_idx} exceeds series length {len(y)}."
                )

            # Strictly slice series to [history_start_idx, end_idx]; values outside
            # [history_start_idx, end_idx] never enter feature or target construction.
            y_allowed = validate_training_series(
                y[history_start_idx : end_idx + 1],
                min_length=min_hist + 1,
            )
            veg = str(rec["vegetable_type"])
            mkt = str(rec["retail_market"])
            v_code = self._vegetable_mapping[veg] if self.spec.include_entity_features else None
            m_code = self._market_mapping[mkt] if self.spec.include_entity_features else None

            series_rows = 0
            for target_idx in range(first_supervised_target, end_idx + 1):
                origin = target_idx - 1
                local_history_end = origin - history_start_idx + 1
                local_target_pos = target_idx - history_start_idx
                row = compute_pre_origin_feature_row(
                    y_history=y_allowed[:local_history_end],
                    target_week_number=int(week_nums[target_idx]),
                    spec=self.spec,
                    vegetable_code=v_code,
                    market_code=m_code,
                )
                feature_rows.append(row)
                targets.append(float(y_allowed[local_target_pos]))
                meta_rows.append(
                    {
                        "vegetable_type": veg,
                        "retail_market": mkt,
                        "origin_seq_idx": origin,
                        "target_seq_idx": target_idx,
                    }
                )
                series_rows += 1
            per_series_counts.append(series_rows)

        if not feature_rows:
            raise ForecastingError(
                "No valid pooled LightGBM training rows could be constructed within training bounds."
            )

        X_df = pd.DataFrame(feature_rows)
        y_arr = np.asarray(targets, dtype=np.float64)
        meta_df = pd.DataFrame(meta_rows)
        self._training_boundary_summary = {
            "train_start_seq_idx": start_idx,
            "train_end_seq_idx": end_idx,
            "history_access_start_seq_idx": history_start_idx,
            "allow_pre_window_warmup": use_pre_warmup,
            "feature_warmup_length": int(min_hist),
            "warmup_seq_range": [int(warmup_start_idx), int(warmup_end_idx)],
            "nominal_history_length": nominal_history_length,
            "first_supervised_target_seq_idx": int(first_supervised_target),
            "last_supervised_target_seq_idx": int(end_idx),
            "effective_supervised_targets_per_series": int(per_series_counts[0]),
            "num_series": int(len(series_records)),
            "train_row_count": int(len(X_df)),
        }
        return X_df, y_arr, meta_df

    def fit_pooled(
        self,
        series_records: list[dict[str, Any]],
        train_end_seq_idx: int,
        *,
        train_start_seq_idx: int = 0,
        allow_pre_window_warmup: bool = False,
    ) -> "PooledLightGBMForecaster":
        """Fit a single global LightGBM regressor strictly within ``[train_start_seq_idx, train_end_seq_idx]``."""
        X_df, y_arr, _ = self.build_training_table(
            series_records=series_records,
            max_target_seq_idx=train_end_seq_idx,
            train_start_seq_idx=train_start_seq_idx,
            allow_pre_window_warmup=allow_pre_window_warmup,
        )
        self._feature_columns = list(X_df.columns)
        self._train_row_count = int(len(X_df))

        cat_cols = (
            ["vegetable_code", "market_code"]
            if self.spec.include_entity_features
            else []
        )

        params = dict(self.lgbm_params)
        num_boost_round = int(params.pop("n_estimators", 200))
        train_params: dict[str, Any] = {
            "objective": "regression",
            "metric": "l1",
            "device_type": "cpu",
            "deterministic": True,
            "force_col_wise": True,
            "seed": self.random_seed,
            "feature_fraction_seed": self.random_seed,
            "bagging_seed": self.random_seed,
            "data_random_seed": self.random_seed,
            "num_threads": self.n_jobs,
            "verbose": -1,
            **params,
        }
        if float(train_params.get("subsample", 1.0)) < 1.0 and "bagging_freq" not in train_params:
            train_params["bagging_freq"] = 1

        dtrain = lgb.Dataset(
            X_df,
            label=y_arr,
            categorical_feature=cat_cols if cat_cols else "auto",
            free_raw_data=False,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            booster = lgb.train(
                train_params,
                dtrain,
                num_boost_round=num_boost_round,
            )
        self._model = booster
        return self

    def build_origin_features(
        self,
        y_history: np.ndarray | list[float],
        target_week_number: int,
        vegetable_type: str | None = None,
        retail_market: str | None = None,
    ) -> pd.DataFrame:
        """Build a 1-row DataFrame of strictly pre-origin features for forecast origin ``o``."""
        v_code: int | None = None
        m_code: int | None = None
        if self.spec.include_entity_features:
            if vegetable_type is None or retail_market is None:
                raise ForecastingError(
                    "vegetable_type and retail_market must be provided when include_entity_features=True."
                )
            if vegetable_type not in self._vegetable_mapping:
                raise ForecastingError(f"Unseen vegetable_type '{vegetable_type}' at prediction.")
            if retail_market not in self._market_mapping:
                raise ForecastingError(f"Unseen retail_market '{retail_market}' at prediction.")
            v_code = self._vegetable_mapping[vegetable_type]
            m_code = self._market_mapping[retail_market]

        row = compute_pre_origin_feature_row(
            y_history=y_history,
            target_week_number=target_week_number,
            spec=self.spec,
            vegetable_code=v_code,
            market_code=m_code,
        )
        ordered = {col: row[col] for col in self._feature_columns} if self._feature_columns else row
        return pd.DataFrame([ordered])

    def predict_one_step(
        self,
        y_history: np.ndarray | list[float],
        target_week_number: int,
        vegetable_type: str | None = None,
        retail_market: str | None = None,
    ) -> float:
        """Generate a 1-week-ahead point forecast from observed history without refitting."""
        if self._model is None:
            raise ForecastingError("PooledLightGBMForecaster must be fitted via fit_pooled() first.")
        X_one = self.build_origin_features(
            y_history=y_history,
            target_week_number=target_week_number,
            vegetable_type=vegetable_type,
            retail_market=retail_market,
        )
        pred = float(np.asarray(self._model.predict(X_one), dtype=np.float64)[0])
        if not np.isfinite(pred):
            raise RuntimeError("PooledLightGBMForecaster produced non-finite prediction.")
        return pred

    def save_artifact(
        self,
        model_path: Path | str,
        metadata_path: Path | str,
    ) -> dict[str, Any]:
        """Persist exact LightGBM booster text file, feature ordering, and SHA-256 metadata."""
        if self._model is None:
            raise ForecastingError("Cannot save PooledLightGBMForecaster before fitting.")

        m_path = Path(model_path)
        meta_path = Path(metadata_path)
        m_path.parent.mkdir(parents=True, exist_ok=True)
        meta_path.parent.mkdir(parents=True, exist_ok=True)

        booster_features = [str(f) for f in self._model.feature_name()]
        if booster_features != list(self._feature_columns):
            raise ForecastingError(
                f"Booster feature_name() {booster_features} disagrees with fitted feature_columns {self._feature_columns}."
            )

        self._model.save_model(str(m_path), num_iteration=int(self._model.current_iteration()))
        booster_sha256 = compute_sha256(m_path)

        payload = {
            "model_name": self.model_name,
            "booster_file": m_path.name,
            "booster_sha256": booster_sha256,
            "feature_columns": list(self._feature_columns),
            "booster_feature_names": booster_features,
            "spec": {
                "lags": [int(x) for x in self.spec.lags],
                "rolling_windows": [int(w) for w in self.spec.rolling_windows],
                "weeks_per_year": int(self.spec.weeks_per_year),
                "include_entity_features": bool(self.spec.include_entity_features),
            },
            "vegetable_mapping": {str(k): int(v) for k, v in self._vegetable_mapping.items()},
            "market_mapping": {str(k): int(v) for k, v in self._market_mapping.items()},
            "random_seed": int(self.random_seed),
            "n_jobs": int(self.n_jobs),
            "lgbm_params": dict(self.lgbm_params),
            "training_boundary": dict(self._training_boundary_summary),
            "train_row_count": int(self._train_row_count),
            "num_trees": int(self._model.num_trees()),
        }
        with meta_path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, allow_nan=False)
            handle.write("\n")

        meta_sha256 = compute_sha256(meta_path)
        return {
            "model_path": str(m_path),
            "metadata_path": str(meta_path),
            "booster_sha256": booster_sha256,
            "metadata_sha256": meta_sha256,
            "feature_columns": list(self._feature_columns),
            "num_trees": int(self._model.num_trees()),
        }

    @classmethod
    def load_artifact(
        cls,
        model_path: Path | str,
        metadata_path: Path | str,
        *,
        verify_sha256: bool = True,
    ) -> "PooledLightGBMForecaster":
        """Reload fitted LightGBM booster and verify feature ordering and SHA-256."""
        m_path = Path(model_path)
        meta_path = Path(metadata_path)
        if not m_path.is_file():
            raise ForecastingError(f"Saved LightGBM booster file not found: {m_path}")
        if not meta_path.is_file():
            raise ForecastingError(f"Saved LightGBM metadata file not found: {meta_path}")

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if not isinstance(meta, dict):
            raise ForecastingError(f"Invalid LightGBM metadata JSON: {meta_path}")

        expected_sha = str(meta.get("booster_sha256", "")).strip()
        if verify_sha256:
            if not expected_sha:
                raise ForecastingError(f"Metadata missing 'booster_sha256': {meta_path}")
            actual_sha = compute_sha256(m_path)
            if actual_sha != expected_sha:
                raise ForecastingError(
                    f"LightGBM booster SHA-256 mismatch for {m_path}: expected {expected_sha}, got {actual_sha}."
                )

        spec_dict = dict(meta.get("spec", {}))
        instance = cls(
            lags=tuple(int(x) for x in spec_dict["lags"]),
            rolling_windows=tuple(int(w) for w in spec_dict.get("rolling_windows", ())),
            weeks_per_year=int(spec_dict["weeks_per_year"]),
            include_entity_features=parse_strict_bool(
                spec_dict["include_entity_features"], "spec.include_entity_features"
            ),
            random_seed=int(meta["random_seed"]),
            n_jobs=int(meta.get("n_jobs", 1)),
            lgbm_params=dict(meta.get("lgbm_params", {})),
        )

        booster = lgb.Booster(model_file=str(m_path))
        expected_features = [str(c) for c in meta["feature_columns"]]
        booster_features = [str(c) for c in booster.feature_name()]
        if booster_features != expected_features:
            raise ForecastingError(
                f"Reloaded LightGBM feature ordering mismatch: booster has {booster_features}, metadata expects {expected_features}."
            )

        instance._model = booster
        instance._feature_columns = expected_features
        instance._vegetable_mapping = {
            str(k): int(v) for k, v in dict(meta.get("vegetable_mapping", {})).items()
        }
        instance._market_mapping = {
            str(k): int(v) for k, v in dict(meta.get("market_mapping", {})).items()
        }
        instance._train_row_count = int(meta.get("train_row_count", 0))
        instance._training_boundary_summary = dict(meta.get("training_boundary", {}))
        return instance

    @property
    def fitted_metadata(self) -> dict[str, Any]:
        """Return structured metadata describing fitted pooled LightGBM configuration."""
        return {
            "model_name": self.model_name,
            "include_entity_features": self.spec.include_entity_features,
            "lags": list(self.spec.lags),
            "rolling_windows": list(self.spec.rolling_windows),
            "weeks_per_year": self.spec.weeks_per_year,
            "random_seed": self.random_seed,
            "lgbm_params": dict(self.lgbm_params),
            "feature_columns": list(self._feature_columns),
            "train_row_count": self._train_row_count,
            "training_boundary": dict(self._training_boundary_summary),
        }


def verify_booster_predictions_match(
    loaded_forecaster: PooledLightGBMForecaster,
    series_records: list[dict[str, Any]],
    predictions_df: pd.DataFrame,
    *,
    tolerance: float = 1e-10,
) -> dict[str, Any]:
    """Verify reloaded LightGBM booster reproduces saved ``pooled_lgbm`` predictions within tolerance."""
    if tolerance < 0.0 or not np.isfinite(tolerance):
        raise ForecastingError(f"tolerance must be finite and >= 0, got {tolerance!r}.")
    if predictions_df.empty:
        raise ForecastingError("predictions_df cannot be empty for booster round-trip verification.")

    lgbm_rows = predictions_df.loc[
        (predictions_df["model"] == "pooled_lgbm")
        & (predictions_df["status"] == "success")
    ].copy()
    if lgbm_rows.empty:
        raise ForecastingError("No successful pooled_lgbm rows found in predictions_df.")

    series_map = {
        (str(rec["vegetable_type"]), str(rec["retail_market"])): rec
        for rec in series_records
    }
    max_abs_diff = 0.0
    checked = 0
    for row in lgbm_rows.itertuples(index=False):
        key = (str(row.vegetable_type), str(row.retail_market))
        if key not in series_map:
            raise ForecastingError(f"Series {key} missing from series_records during round-trip check.")
        rec = series_map[key]
        origin = int(row.origin_seq_idx)
        target = int(row.target_seq_idx)
        reconstructed = loaded_forecaster.predict_one_step(
            y_history=rec["y"][: origin + 1],
            target_week_number=int(rec["week_numbers"][target]),
            vegetable_type=key[0],
            retail_market=key[1],
        )
        diff = abs(float(reconstructed) - float(row.predicted))
        if diff > max_abs_diff:
            max_abs_diff = diff
        checked += 1

    if max_abs_diff > tolerance:
        raise ForecastingError(
            f"Reloaded LightGBM booster predictions diverged by max_abs_diff={max_abs_diff:.3e} "
            f"(tolerance={tolerance:.3e})."
        )
    return {
        "num_predictions_verified": checked,
        "max_abs_diff": float(max_abs_diff),
        "tolerance": float(tolerance),
        "verified": True,
    }
