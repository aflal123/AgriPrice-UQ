# AgriPrice-UQ — Static Split Conformal Prediction (PROPOSED PROTOCOL — DIAGNOSTIC RESEARCH RESULTS)

- **Run ID:** `sc_20261208T131127Z_f768b6`
- **Source Forecast Run ID:** `e1_20261208T130738Z_76261cc7_9ef7d2`
- **Primary Base Model (Predeclared Diagnostic / OPEN):** `pooled_lgbm`
- **Nominal Coverage / Alpha:** `90%` (`alpha = 0.1`)
- **Negative Bound Policy (OPEN):** `preserve_and_count`
- **Excluded Series-Model Pairs:** `0`

## Test Period Uncertainty Metrics (Static Series-Specific Conformal)

| Model | Forecasts | Series | Empirical Coverage | Signed Err | Abs Err | Mean Width | Mean Interval Score | Neg Lower Bounds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `naive` | 8736 | 168 | 0.9136 | +0.0136 | 0.0136 | 107.12 | 149.88 | 89 |
| `pooled_lgbm` | 8736 | 168 | 0.9000 | -0.0000 | 0.0000 | 102.75 | 153.51 | 63 |
| `seasonal_naive` | 8736 | 168 | 0.8736 | -0.0264 | 0.0264 | 246.14 | 320.91 | 2117 |
| `statistical_single` | 8736 | 168 | 0.9088 | +0.0088 | 0.0088 | 107.30 | 149.93 | 86 |

## Series-Specific Calibration Thresholds (`q` Summary Across Series)

| Model | Series Count | Min `q` | Median `q` | Max `q` |
| --- | ---: | ---: | ---: | ---: |
| `naive` | 168 | 8.00 | 40.00 | 220.00 |
| `pooled_lgbm` | 168 | 8.70 | 40.53 | 189.84 |
| `seasonal_naive` | 168 | 20.00 | 98.16 | 500.00 |
| `statistical_single` | 168 | 8.00 | 41.42 | 221.61 |

> **Methodological Note:** Panel rows across markets/vegetables exhibit temporal and cross-sectional dependence; finite-sample conformal calibration does not guarantee 90% conditional coverage across dependent time-series regimes. Contemporaneous block-bootstrap uncertainty intervals remain `OUTSTANDING`.
