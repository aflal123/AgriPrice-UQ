"""Pooled LightGBM one-week-ahead baseline forecaster for E1."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd

from agriprice_uq.forecasting.base import ForecastingError, validate_training_series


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

    def _fit_entity_encoders(self, series_records: list[dict[str, Any]]) -> None:
        vegetables = sorted({str(rec["vegetable_type"]) for rec in series_records})
        markets = sorted({str(rec["retail_market"]) for rec in series_records})
        self._vegetable_mapping = {v: idx for idx, v in enumerate(vegetables)}
        self._market_mapping = {m: idx for idx, m in enumerate(markets)}

    def build_training_table(
        self,
        series_records: list[dict[str, Any]],
        max_target_seq_idx: int,
    ) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
        """Construct pooled strictly pre-origin design matrix inside training boundary."""
        if not series_records:
            raise ForecastingError("series_records must not be empty for PooledLightGBMForecaster.")
        self._fit_entity_encoders(series_records)

        feature_rows: list[dict[str, float | int]] = []
        targets: list[float] = []
        meta_rows: list[dict[str, Any]] = []
        min_hist = self.spec.min_history_length

        for rec in series_records:
            y = np.asarray(rec["y"], dtype=np.float64)
            week_nums = np.asarray(rec["week_numbers"], dtype=np.int64)
            if len(y) != len(week_nums):
                raise ForecastingError("Series y and week_numbers lengths must match.")
            if max_target_seq_idx >= len(y):
                raise ForecastingError(
                    f"max_target_seq_idx={max_target_seq_idx} exceeds series length {len(y)}."
                )

            # Strictly slice series to [0, max_target_seq_idx]; future points never enter builder.
            y_train = validate_training_series(y[: max_target_seq_idx + 1], min_length=min_hist + 1)
            veg = str(rec["vegetable_type"])
            mkt = str(rec["retail_market"])
            v_code = self._vegetable_mapping[veg] if self.spec.include_entity_features else None
            m_code = self._market_mapping[mkt] if self.spec.include_entity_features else None

            for origin in range(min_hist - 1, max_target_seq_idx):
                target_idx = origin + 1
                row = compute_pre_origin_feature_row(
                    y_history=y_train[: origin + 1],
                    target_week_number=int(week_nums[target_idx]),
                    spec=self.spec,
                    vegetable_code=v_code,
                    market_code=m_code,
                )
                feature_rows.append(row)
                targets.append(float(y_train[target_idx]))
                meta_rows.append(
                    {
                        "vegetable_type": veg,
                        "retail_market": mkt,
                        "origin_seq_idx": origin,
                        "target_seq_idx": target_idx,
                    }
                )

        if not feature_rows:
            raise ForecastingError(
                "No valid pooled LightGBM training rows could be constructed within training bounds."
            )

        X_df = pd.DataFrame(feature_rows)
        y_arr = np.asarray(targets, dtype=np.float64)
        meta_df = pd.DataFrame(meta_rows)
        return X_df, y_arr, meta_df

    def fit_pooled(
        self,
        series_records: list[dict[str, Any]],
        train_end_seq_idx: int,
    ) -> "PooledLightGBMForecaster":
        """Fit a single global LightGBM regressor strictly on observations ``<= train_end_seq_idx``."""
        X_df, y_arr, _ = self.build_training_table(
            series_records=series_records,
            max_target_seq_idx=int(train_end_seq_idx),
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
        }
