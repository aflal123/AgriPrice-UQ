# E1 Baseline Agricultural Price Forecasting Report — AgriPrice-UQ

## 1. Experimental Protocol & Chronological Design

- **Experiment ID:** `E1_baseline_forecasting` (v`0.1.0`)
- **Evaluation Mode:** Expanding-window (`horizon = 4` weeks, `origin_step = 4` weeks, `seasonal_period = 52`)
- **Training Split:** `seq_idx 0..259` (`260` weeks, `2013-W01`–`2017-W52`)
- **Validation Split (Tuning Only):** `seq_idx 260..311` (`52` weeks, `13` origins)
- **Test Split (Held-Out Evaluation):** `seq_idx 312..363` (`52` weeks, `13` origins)
- **Source Integrity:** `agricultural_prices_cleaned.csv` (`SHA-256: c10d95dc8dabb6092383020ad7ab1a5e675112d1eb7058d4de7d4c338ffbab91`, unmodified=`True`)

## 2. Series Eligibility

- **`retail_price`:** `168` eligible complete series, `0` excluded (no arbitrary imputation or silent removal).
- **`mean_farmer_price`:** `141` eligible complete series, `27` excluded (no arbitrary imputation or silent removal).

## 3. Overall Model Comparison — `retail_price`

| Model | Series | Predictions | Mean MAE | Median MAE | Mean RMSE | Mean sMAPE (%) | Mean MASE | Median MASE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `naive` | 168 | 8,736 | 31.3005 | 26.7339 | 45.5432 | 17.9927 | 0.5734 | 0.5488 |
| `arima` | 168 | 8,736 | 31.4862 | 26.868 | 45.5775 | 18.0649 | 0.5728 | 0.5531 |
| `simple_exponential_smoothing` | 168 | 8,736 | 31.495 | 26.9351 | 45.6662 | 18.1088 | 0.5774 | 0.5605 |
| `holt_linear` | 168 | 8,736 | 31.6558 | 26.6581 | 45.8304 | 18.1534 | 0.5781 | 0.5626 |
| `holt_winters` | 168 | 8,736 | 33.9224 | 29.3986 | 45.4507 | 20.9314 | 0.6358 | 0.6112 |
| `sarima` | 166 | 8,632 | 34.3646 | 28.6512 | 46.2843 | 20.4057 | 0.6443 | 0.6275 |
| `moving_average` | 168 | 8,736 | 37.3628 | 31.6454 | 51.244 | 21.4545 | 0.6879 | 0.6531 |
| `seasonal_naive` | 168 | 8,736 | 58.5713 | 42.0659 | 73.7392 | 33.1493 | 1.0547 | 1.0336 |

## 3. Overall Model Comparison — `mean_farmer_price`

| Model | Series | Predictions | Mean MAE | Median MAE | Mean RMSE | Mean sMAPE (%) | Mean MASE | Median MASE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `naive` | 141 | 7,332 | 22.232 | 21.4423 | 32.0692 | 28.7012 | 0.595 | 0.54 |
| `holt_linear` | 141 | 7,332 | 22.3222 | 21.595 | 32.136 | 29.0048 | 0.5967 | 0.5404 |
| `simple_exponential_smoothing` | 141 | 7,332 | 22.3199 | 21.6058 | 32.1784 | 28.7948 | 0.5967 | 0.5406 |
| `arima` | 141 | 7,332 | 22.3917 | 21.8551 | 32.0127 | 28.7817 | 0.5907 | 0.5544 |
| `sarima` | 141 | 7,332 | 24.6548 | 20.4526 | 33.592 | 33.7777 | 0.666 | 0.585 |
| `holt_winters` | 141 | 7,332 | 23.8858 | 20.0457 | 32.2637 | 35.6705 | 0.6428 | 0.6253 |
| `moving_average` | 141 | 7,332 | 26.3081 | 20.6192 | 36.5161 | 32.8232 | 0.6936 | 0.68 |
| `seasonal_naive` | 141 | 7,332 | 42.51 | 29.3487 | 54.3532 | 50.6923 | 1.0931 | 1.0538 |

## 4. Training Diagnostics & Model Execution Summary

- **Training ADF Stationarity (p < 0.05):** `263` / `309` series.
- **Training Seasonal Strength (detrended eta^2):** median `0.291544`, range `[0.112409, 0.565488]`.

## 5. Limitations & Notes

- Cross-vegetable MAE/RMSE averages combine commodities on different price scales (e.g., pumpkin vs. green chillies); scale-free `sMAPE` and `MASE` should be used for cross-commodity model ranking.
- SARIMA(1,0,0)(1,1,0)[52] parameters are estimated up to the final pre-test origin (`seq_idx <= 311`) and updated causally at each expanding origin via Kalman state extension without future leakage.
- Mean farmer price evaluation covers only the 141 completely observed series; the 27 series with missing farmer-price observations are explicitly excluded rather than imputed.
