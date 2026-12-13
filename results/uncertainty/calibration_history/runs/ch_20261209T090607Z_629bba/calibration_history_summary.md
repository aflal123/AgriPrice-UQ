# AgriPrice-UQ — Calibration-History Sensitivity Comparison (PROPOSED PROTOCOL — DIAGNOSTIC RESEARCH RESULTS)

- **Run ID:** `ch_20261209T090607Z_629bba` (v`1.0.0-calibration-history`)
- **Source Forecast Run ID:** `e1_20261208T130738Z_76261cc7_9ef7d2`
- **Primary Base Forecaster (OPEN):** `pooled_lgbm`
- **Condition A (Full Calibration):** `52` weeks (`260..311`, rank `k = 48`) — **31 Maha / 21 Yala** (59.62% / 40.38%)
- **Condition B (Reduced Latest):** `26` weeks (`286..311`, rank `k = 25`) — **18 Maha / 8 Yala** (69.23% / 30.77%)
- **Descriptive Difference Convention:** `delta = reduced (26w) - full (52w)`

> **Methodological Caution:** `2019` test outcomes were previously inspected during diagnostic development (not an untouched out-of-sample holdout). Furthermore, the latest `26` weeks (`286..311`) contain a higher Maha share (`69.23%` vs `59.62%` across `260..311`), so observed shifts reflect both sample-size reduction and seasonal calibration composition. Statistical significance is **not claimed** without paired calendar-week block bootstrapping (`NOT DONE`).

## Overall Test Performance Comparison (`26w - 52w`)

| Model | N | Series | Cov (52w) | Cov (26w) | Delta Cov | Width (52w) | Width (26w) | Delta Width | IS (52w) | IS (26w) | Delta IS | Neg LB (52w -> 26w) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `naive` | 8736 | 168 | 0.913576 | 0.930975 | +0.017399 | 107.1169 | 131.8313 | +24.7144 | 149.8759 | 162.0862 | +12.2103 | 89 -> 292 |
| `pooled_lgbm` | 8736 | 168 | 0.899954 | 0.923191 | +0.023237 | 102.7522 | 128.0125 | +25.2603 | 153.5091 | 162.3780 | +8.8689 | 63 -> 260 |
| `seasonal_naive` | 8736 | 168 | 0.873626 | 0.873512 | -0.000114 | 246.1376 | 277.1390 | +31.0014 | 320.9087 | 346.4984 | +25.5897 | 2117 -> 2377 |
| `statistical_single` | 8736 | 168 | 0.908768 | 0.926397 | +0.017629 | 107.2986 | 132.6606 | +25.3620 | 149.9331 | 162.8615 | +12.9284 | 86 -> 284 |

## Regime-Conditional Comparison (`pooled_lgbm`, Core Dimensions)

| Dimension | Regime | N | Cov (52w) | Cov (26w) | Delta Cov | Width (52w) | Width (26w) | Delta Width | IS (52w) | IS (26w) | Delta IS |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `overall` | `All` | 8736 | 0.899954 | 0.923191 | +0.023237 | 102.7522 | 128.0125 | +25.2603 | 153.5091 | 162.3780 | +8.8689 |
| `seasonal` | `Maha` | 5208 | 0.884217 | 0.911866 | +0.027649 | 102.7522 | 128.0125 | +25.2603 | 168.8823 | 173.2960 | +4.4137 |
| `seasonal` | `Yala` | 3528 | 0.923186 | 0.939909 | +0.016723 | 102.7522 | 128.0125 | +25.2603 | 130.8155 | 146.2608 | +15.4453 |
| `volatility` | `Low Volatility` | 4158 | 0.907407 | 0.928812 | +0.021405 | 97.3477 | 123.4909 | +26.1432 | 140.5479 | 152.0419 | +11.4940 |
| `volatility` | `High Volatility` | 4578 | 0.893185 | 0.918087 | +0.024902 | 107.6609 | 132.1193 | +24.4584 | 165.2813 | 171.7658 | +6.4845 |

## Paired Quantile Threshold Shifts Across Series (`q_26w - q_52w`)

| Model | Series | Widened | Narrowed | Unchanged | Median Delta `q` | Mean Delta `q` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `naive` | 168 | 108 | 19 | 41 | +4.0450 | +12.3572 |
| `pooled_lgbm` | 168 | 129 | 24 | 15 | +6.2047 | +12.6302 |
| `seasonal_naive` | 168 | 96 | 51 | 21 | +4.0000 | +15.5007 |
| `statistical_single` | 168 | 124 | 23 | 21 | +5.1994 | +12.6810 |
