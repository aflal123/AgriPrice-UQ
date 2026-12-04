# Exploratory Data Analysis (EDA) Summary — AgriPrice-UQ

## 1. Execution & Source Provenance

- **EDA Version:** `0.1.0`
- **Generated (UTC):** `2026-12-04T12:31:40.814833+00:00`
- **Input Dataset:** `agricultural_prices_cleaned.csv`
- **SHA-256 Checksum:** `c10d95dc8dabb6092383020ad7ab1a5e675112d1eb7058d4de7d4c338ffbab91`
- **Source Modified:** `False` (read-only analysis; zero values imputed or deleted)
- **Dimensions:** `61,152` rows × `19` columns

## 2. Overall Price Distributions (LKR / kg)

| Target Variable | Observed | Missing | Mean | Std | CV (%) | Min | Q25 | Median | Q75 | Max | Skewness |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mean_farmer_price` | 58,795 | 2,357 | 74.0205 | 70.458 | 95.1872 | 5.8 | 34.8 | 54.14 | 87.0 | 834.5 | 3.7281 |
| `retail_price` | 61,152 | 0 | 147.4376 | 104.7487 | 71.0461 | 22.5 | 88.0 | 120.0 | 168.0 | 1400.0 | 3.5577 |

## 3. Yearly Price Trends

| Year | Farmer Mean | Farmer Median | Retail Mean | Retail Median | Retail YoY (%) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2013 | 48.9891 | 37.8 | 104.5653 | 88.0 | — |
| 2014 | 61.1004 | 43.9 | 123.0384 | 96.0 | +17.67% |
| 2015 | 79.3435 | 51.8 | 159.4048 | 124.0 | +29.56% |
| 2016 | 76.8556 | 55.6 | 154.4704 | 124.0 | -3.10% |
| 2017 | 85.7797 | 66.6 | 164.1959 | 137.5 | +6.30% |
| 2018 | 85.1455 | 65.84 | 166.0887 | 140.0 | +1.15% |
| 2019 | 79.3021 | 58.0 | 160.2999 | 132.0 | -3.49% |

> **Aggregate Trend Caveat:** Aggregate weekly and yearly trends pool heterogeneous vegetables and 14 retail markets; farmer-price aggregates are computed over observed non-null observations only (unbalanced across missing series) and should not be interpreted as individual series trajectories.

## 4. Seasonality & Agricultural Seasons

| Season | Rows | Farmer Mean | Farmer Median | Retail Mean | Retail Median |
| --- | ---: | ---: | ---: | ---: | ---: |
| Maha Season | 36,456 | 73.1319 | 53.2 | 146.0994 | 118.7771 |
| Yala Season | 24,696 | 75.3347 | 55.3 | 149.4131 | 124.0 |
- **Monthly Proxy Note:** Monthly aggregates are derived from week_start_date (ISO-8601 Monday proxy) and represent approximate calendar months for weekly periods.

## 5. Volatility Decomposition (Window = 4 Weeks)

- **Methodology:** Within-series temporal volatility averages std/CV computed inside each (vegetable_type, retail_market) series over time, separating temporal variation from between-market and between-vegetable cross-sectional spread.

| Vegetable | Retail Within-Series Std | Retail Within-Series CV (%) | Retail 4-Wk Rolling Std | Retail Between-Market Std | Retail Pooled Std | Farmer Within-Series CV (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GREEN CHILLIES | 208.7043 | 58.4412 | 60.1485 | 16.0754 | 209.6962 | 75.1395 |
| TOMATOES | 59.0137 | 47.1725 | 20.0979 | 14.8291 | 60.8532 | 67.6734 |
| LEEKS | 65.6948 | 43.915 | 15.4841 | 13.2297 | 67.01 | 70.7976 |
| BRINJALS | 45.63 | 41.697 | 14.8858 | 13.6545 | 47.5572 | 60.9346 |
| BEETROOT | 54.0332 | 40.2613 | 15.8003 | 14.701 | 56.2059 | 56.1356 |
| CARROT | 71.2853 | 38.9702 | 20.8705 | 15.5378 | 72.8932 | 53.4827 |
| CABBAGE | 43.4384 | 38.2786 | 12.3645 | 15.1096 | 45.8878 | 60.9444 |
| GREEN BEANS | 64.8456 | 36.0888 | 26.0657 | 15.6504 | 66.6076 | 46.2737 |
| PUMPKIN | 29.8345 | 33.89 | 8.6968 | 10.2119 | 31.534 | 58.7175 |
| SNAKE GOURD | 36.7729 | 32.6246 | 10.78 | 14.8516 | 39.5834 | 45.9758 |
| LADIES FINGERS | 32.8714 | 31.0358 | 10.5975 | 12.7195 | 35.1254 | 47.7323 |
| ASH PLANTAINS | 21.8365 | 21.8228 | 5.6135 | 15.3521 | 26.5619 | 26.7677 |

## 6. Farmer–Retail Price Relationships

- **Paired Observed Rows:** `58,795` (`2,357` rows excluded from pair calculations due to missing `mean_farmer_price`).
- **Retail − Farmer Spread (LKR/kg):** mean `74.1665`, median `64.9`, min `-282.6667`, max `790.0`.
- **Retail / Farmer Ratio:** mean `2.4149`, median `2.1705`, min `0.5352`, max `17.9271` (invalid non-positive farmer prices: `0`).
- **Overall Association:** Pearson `r = 0.9271`, Spearman `rho = 0.8605` (Correlation measures linear/monotonic association only and does not establish causality.).
- **Farmer Price > Retail Price Anomaly:** `252` rows (`0.4286%` of paired observations), retained without modification for domain investigation.

## 7. Outlier Investigation (Tukey IQR — Diagnostic Only)

- **Method:** `Tukey IQR (1.5 * IQR)` — Outliers are flagged diagnostically only and retained intact.
- **Global `retail_price` outliers:** `4,157` (`6.7978%`, upper fence `288.0` LKR/kg).
- **Global `mean_farmer_price` outliers:** `4,394` (`7.4734%`, upper fence `165.3` LKR/kg).

## 8. Limitations & Analytical Caveats

- Cross-vegetable global IQR flags reflect genuine commodity price-level differences (e.g., green chillies vs. pumpkin) as well as extreme shocks; within-vegetable IQR diagnostics are therefore reported alongside global counts.
- Aggregate weekly means mask market-specific and missing-farmer-price heterogeneity (e.g., `Anuradhapura` and `Thambuththegama` have zero observed `mean_farmer_price` for `TOMATOES`).
- Statistical associations and descriptive volatility measures in this report do not establish causality, regime boundaries, or forecasting model suitability.
