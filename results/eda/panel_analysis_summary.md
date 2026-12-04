# Panel Completeness & Target Availability Summary — AgriPrice-UQ

## 1. Execution & Source Provenance

- **Analysis Version:** `0.1.0`
- **Generated (UTC):** `2026-12-04T11:49:34.624939+00:00`
- **Input File:** `agricultural_prices_cleaned.csv`
- **SHA-256 Checksum:** `c10d95dc8dabb6092383020ad7ab1a5e675112d1eb7058d4de7d4c338ffbab91`
- **Source Modified:** `False` (read-only inspection)
- **Dataset Dimensions:** `61,152` rows × `19` columns

## 2. Panel Structure & Structural Completeness

- **Unique Vegetables:** `12`
- **Unique Retail Markets:** `14`
- **Observed Vegetable–Market Series:** `168` (theoretical Cartesian combinations: `168`, unobserved pairs: `0`)
- **Observations per Series:** min `364`, max `364`, mean `364.0`, median `364.0`
- **Weekly Periods:** `364` observed / `364` expected (`w1`–`w52` convention)
- **Duplicate Panel Keys (`year_week`, `retail_market`, `vegetable_type`):** `0` (`0.0%`)
- **Structurally Continuous Complete Series:** `168` / `168` (coverage range: `100.0%`–`100.0%`)

## 3. Target-Variable Availability Comparison

| Target Variable | Total Rows | Available | Missing | Missing (%) | Complete Series | Partial (<50%) | Highly Incomplete (>=50%) | Completely Missing (100%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mean_farmer_price` | 61,152 | 58,795 | 2,357 | 3.8543% | 141 | 22 | 3 | 2 |
| `retail_price` | 61,152 | 61,152 | 0 | 0.0000% | 168 | 0 | 0 | 0 |

## 4. Completely Missing & Highly Incomplete Farmer-Price Series

### Completely Missing (`mean_farmer_price` = 100% missing)

| Retail Market | Vegetable | Rows | Missing |
| --- | --- | ---: | ---: |
| Anuradhapura | TOMATOES | 364 | 364 |
| Thambuththegama | TOMATOES | 364 | 364 |

### Highly Incomplete (`mean_farmer_price` >= 50% and < 100% missing)

| Retail Market | Vegetable | Available | Missing | Missing (%) | First Observed | Last Observed | Longest Missing Run |
| --- | --- | ---: | ---: | ---: | --- | --- | ---: |
| Puttalam | TOMATOES | 15 | 349 | 95.8791% | 2018-W11 | 2018-W25 | 270 |
| Embilipitiya | TOMATOES | 153 | 211 | 57.9670% | 2017-W04 | 2019-W52 | 211 |
| Hambanthota | TOMATOES | 153 | 211 | 57.9670% | 2017-W04 | 2019-W52 | 211 |

## 5. Research Eligibility & Methodological Limitations

- **Diagnostic Classification Only:** `True` — Classifications are strictly diagnostic indicators of observed target and panel availability. They do not automatically exclude any series or establish suitability for forecasting without stationarity, regime, and error evaluation.
- **Both Targets Complete & Structurally Continuous:** `141` / `168` series.

### Methodological Assumptions
- Observed (vegetable_type, retail_market) series are evaluated as observed in the dataset without assuming every theoretical Cartesian market-vegetable pair must exist.
- Structural panel completeness (presence of weekly rows) is strictly distinguished from target-variable availability within present rows (non-null mean_farmer_price or retail_price).
- Farmer prices (mean_farmer_price) and retail prices (retail_price) are analyzed independently without cross-imputation or modification.
- Longest consecutive missing target runs are computed over sorted weekly observations only when a series has zero duplicate periods and zero internal structural gaps.
- Expected weekly periods follow the dataset's 52-week-per-year (w1..w52) sequential convention validated in Temporal Analysis Increment 1.
