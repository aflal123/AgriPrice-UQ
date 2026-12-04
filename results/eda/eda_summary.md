# Exploratory Data Analysis (EDA) Summary — AgriPrice-UQ

## 1. Execution & Source Provenance

- **EDA Version:** `0.1.0`
- **Generated (UTC):** `2026-12-04T12:13:03.050117+00:00`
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

## 4. Seasonality & Agricultural Seasons

| Season | Rows | Farmer Mean | Farmer Median | Retail Mean | Retail Median |
| --- | ---: | ---: | ---: | ---: | ---: |
| Maha Season | 36,456 | 73.1319 | 53.2 | 146.0994 | 118.7771 |
| Yala Season | 24,696 | 75.3347 | 55.3 | 149.4131 | 124.0 |
- **Monthly Proxy Note:** Monthly aggregates are derived from week_start_date (ISO-8601 Monday proxy) and represent approximate calendar months for weekly periods.

## 5. Volatility Comparison (Window = 4 Weeks)

| Vegetable | Retail Std | Retail CV (%) | Retail Mean Rolling Std | Farmer Std | Farmer CV (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| GREEN CHILLIES | 209.6962 | 58.7204 | 60.1485 | 148.6139 | 75.0119 |
| TOMATOES | 60.8532 | 48.1935 | 20.0979 | 42.5981 | 67.9767 |
| LEEKS | 67.01 | 44.5228 | 15.4841 | 51.4365 | 70.7069 |
| BRINJALS | 47.5572 | 43.0379 | 14.8858 | 32.4477 | 61.0958 |
| BEETROOT | 56.2059 | 41.8348 | 15.8003 | 34.0912 | 56.0649 |
| CABBAGE | 45.8878 | 40.0028 | 12.3645 | 29.1217 | 60.8706 |
| CARROT | 72.8932 | 39.6414 | 20.8705 | 53.9431 | 53.4485 |
| GREEN BEANS | 66.6076 | 36.9068 | 26.0657 | 48.5363 | 46.2102 |
| PUMPKIN | 31.534 | 35.6158 | 8.6968 | 22.2326 | 58.7842 |
| SNAKE GOURD | 39.5834 | 34.8205 | 10.78 | 24.517 | 46.0539 |
| LADIES FINGERS | 35.1254 | 32.7379 | 10.5975 | 22.689 | 47.8448 |
| ASH PLANTAINS | 26.5619 | 26.0576 | 5.6135 | 13.0082 | 27.6814 |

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
