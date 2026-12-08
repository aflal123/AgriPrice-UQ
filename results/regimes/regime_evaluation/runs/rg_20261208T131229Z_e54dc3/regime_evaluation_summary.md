# AgriPrice-UQ — Regime-Conditional Uncertainty Evaluation (PROPOSED PROTOCOL — DIAGNOSTIC RESEARCH RESULTS)

- **Run ID:** `rg_20261208T131229Z_e54dc3`
- **Source Conformal Run ID:** `sc_20261208T131127Z_f768b6`
- **Source Forecast Run ID:** `e1_20261208T130738Z_76261cc7_9ef7d2`
- **Primary Base Model (OPEN):** `pooled_lgbm` (same static quantile per series preserved across all regimes)
- **Seasonal Mapping Note:** `Dataset seasonality encodes Maha Season = weeks 1-13 & 35-52 and Yala Season = weeks 14-34 deterministically by week_number, differing slightly from approximate calendar-month descriptions in research docs; source labels are preserved unchanged.`

## Regime-Conditional Results (`pooled_lgbm`)

| Dimension | Regime | Forecasts | Series | Coverage | Signed Err | Abs Err | Mean Width | Mean Interval Score |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `overall` | `All` | 8736 | 168 | 0.9000 | -0.0000 | 0.0000 | 102.75 | 153.51 |
| `seasonal` | `Maha` | 5208 | 168 | 0.8842 | -0.0158 | 0.0158 | 102.75 | 168.88 |
| `seasonal` | `Yala` | 3528 | 168 | 0.9232 | +0.0232 | 0.0232 | 102.75 | 130.82 |
| `volatility` | `Low Volatility` | 4158 | 167 | 0.9074 | +0.0074 | 0.0074 | 97.35 | 140.55 |
| `volatility` | `High Volatility` | 4578 | 164 | 0.8932 | -0.0068 | 0.0068 | 107.66 | 165.28 |

## All Models Across Core Regimes

| Model | Regime | Forecasts | Coverage | Signed Err | Mean Width | Mean Interval Score |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `naive` | `All` | 8736 | 0.9136 | +0.0136 | 107.12 | 149.88 |
| `naive` | `Maha` | 5208 | 0.9003 | +0.0003 | 107.12 | 161.59 |
| `naive` | `Yala` | 3528 | 0.9331 | +0.0331 | 107.12 | 132.58 |
| `naive` | `Low Volatility` | 4158 | 0.9240 | +0.0240 | 101.73 | 139.94 |
| `naive` | `High Volatility` | 4578 | 0.9041 | +0.0041 | 112.01 | 158.90 |
| `pooled_lgbm` | `All` | 8736 | 0.9000 | -0.0000 | 102.75 | 153.51 |
| `pooled_lgbm` | `Maha` | 5208 | 0.8842 | -0.0158 | 102.75 | 168.88 |
| `pooled_lgbm` | `Yala` | 3528 | 0.9232 | +0.0232 | 102.75 | 130.82 |
| `pooled_lgbm` | `Low Volatility` | 4158 | 0.9074 | +0.0074 | 97.35 | 140.55 |
| `pooled_lgbm` | `High Volatility` | 4578 | 0.8932 | -0.0068 | 107.66 | 165.28 |
| `seasonal_naive` | `All` | 8736 | 0.8736 | -0.0264 | 246.14 | 320.91 |
| `seasonal_naive` | `Maha` | 5208 | 0.8994 | -0.0006 | 246.14 | 313.89 |
| `seasonal_naive` | `Yala` | 3528 | 0.8356 | -0.0644 | 246.14 | 331.26 |
| `seasonal_naive` | `Low Volatility` | 4158 | 0.8915 | -0.0085 | 238.07 | 301.18 |
| `seasonal_naive` | `High Volatility` | 4578 | 0.8574 | -0.0426 | 253.46 | 338.83 |
| `statistical_single` | `All` | 8736 | 0.9088 | +0.0088 | 107.30 | 149.93 |
| `statistical_single` | `Maha` | 5208 | 0.8967 | -0.0033 | 107.30 | 161.28 |
| `statistical_single` | `Yala` | 3528 | 0.9266 | +0.0266 | 107.30 | 133.18 |
| `statistical_single` | `Low Volatility` | 4158 | 0.9182 | +0.0182 | 101.93 | 140.24 |
| `statistical_single` | `High Volatility` | 4578 | 0.9002 | +0.0002 | 112.17 | 158.73 |

> **Note on Statistical Uncertainty:** Differences between regimes are reported descriptively; statistical significance across contemporaneous dependent series is not claimed without block resampling (`OUTSTANDING`).
