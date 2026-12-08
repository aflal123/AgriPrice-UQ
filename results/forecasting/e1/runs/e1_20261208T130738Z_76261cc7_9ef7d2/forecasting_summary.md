# AgriPrice-UQ — Point-Forecast Baselines Summary (PROPOSED PROTOCOL — DIAGNOSTIC RESEARCH RESULTS)

- **Run ID:** `e1_20261208T130738Z_76261cc7_9ef7d2` (Pipeline `2.0.0-e1-point`)
- **Experiment ID:** `E1_point_baselines`
- **Target:** `retail_price` (horizon = `1`, origin_step = `1`)
- **Protocol Status:** **PROPOSED PROTOCOL — DIAGNOSTIC RESEARCH RESULTS** (`split_approved=False`, `split_status=PROPOSED`)
- **Evaluation Mode:** `fixed_fit_one_step_rolling_inputs` (fit once on `0..259`; zero refitting on calibration/test)
- **MASE Scaling Lag:** `1` (strictly training window `0..259`)
- **Random Seed:** `42`

## Test Period Overall Performance (Common Eligible Origins)

- **Test Common Origins:** `8736` unique series-origin pairs (`34944` model-prediction rows; excluded `0` rows)
- **Calibration Common Origins Saved:** `8736` unique series-origin pairs (`34944` model-prediction rows)

| Model | Series Evaluated | MASE Undefined | Predictions | Mean MAE | Median MAE | Mean MASE | Median MASE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `naive` | 168 | 0 | 8736 | 18.7024 | 15.3191 | 1.2573 | 1.2271 |
| `statistical_single` | 168 | 0 | 8736 | 19.0185 | 15.6434 | 1.2811 | 1.2495 |
| `pooled_lgbm` | 168 | 0 | 8736 | 20.6114 | 15.9424 | 1.3786 | 1.3289 |
| `seasonal_naive` | 168 | 0 | 8736 | 58.5713 | 42.0659 | 4.0808 | 3.9363 |

## E1.3 Development-Only Selection (Inside Training Window Only)

- **Selected Single Statistical Model:** `ets_ses` (`{'family': 'ets', 'variant': 'ses'}`)

| Candidate | Family | Full Panel Eligible | Dev Mean MAE | Dev Mean MASE |
| --- | --- | --- | ---: | ---: |
| `arima_100` | `arima` | True | 19.365454 | 1.325907 |
| `arima_110` | `arima` | True | 18.800992 | 1.270287 |
| `arima_111` | `arima` | True | 18.993034 | 1.284989 |
| `arima_011` | `arima` | True | 18.795267 | 1.272569 |
| `ets_ses` | `ets` | True | 18.681928 | 1.265538 |
| `ets_holt_add` | `ets` | True | 18.792178 | 1.271408 |
| `ets_holt_damped` | `ets` | True | 18.807836 | 1.272495 |
| `ets_holt_winters` | `ets` | True | 20.773688 | 1.395159 |

## E1.4 Pooled LightGBM Development-Only Tuning (Inside Training Window Only)

| Candidate # | Entity Features | Dev Mean MAE | Dev Mean MASE | Params |
| ---: | --- | ---: | ---: | --- |
| 0 | `False` | 20.013604 | 1.376562 | `{"n_estimators": 150, "learning_rate": 0.05, "num_leaves": 15, "min_child_samples": 20, "subsample": 0.8, "colsample_bytree": 0.8}` |
| 1 | `False` | 21.144748 | 1.455565 | `{"n_estimators": 250, "learning_rate": 0.05, "num_leaves": 31, "min_child_samples": 20, "subsample": 0.8, "colsample_bytree": 0.8}` |
| 2 | `False` | 20.441833 | 1.395378 | `{"n_estimators": 200, "learning_rate": 0.03, "num_leaves": 31, "min_child_samples": 30, "subsample": 0.9, "colsample_bytree": 0.9}` |
