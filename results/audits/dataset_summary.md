# Dataset Audit Summary — Sri Lankan Vegetable Price Dataset

## 1. Audit Execution Status

- **Status:** Completed successfully (exit code `0`)
- **Audit Tool:** `agriprice_uq.data.audit` v0.1.0 via `experiments/run_dataset_audit.py`
- **Python Environment:** Python 3.12.16 (`.venv`)
- **Execution Timestamp (UTC):** `2026-12-03T15:35:11.126733+00:00`
- **Source Integrity:** Verified unmodified via SHA-256 before and after audit execution.

## 2. Dataset File Information & Provenance

- **Dataset Source:** Hugging Face Hub — `teamSynapse/sri-lanka-weekly-vegetable-retail-farmer-price-dataset` (`https://huggingface.co/datasets/teamSynapse/sri-lanka-weekly-vegetable-retail-farmer-price-dataset`)
- **License (from Hugging Face metadata):** `cc-by-4.0`
- **Actual Downloaded Filename:** `sri-lanka-weekly-vegetable-retail-farmer-price-dataset.csv`
- **Local Path:** `data/raw/sri-lanka-weekly-vegetable-retail-farmer-price-dataset.csv`
- **File Format:** CSV (comma-separated values, UTF-8 text with trailing comma on rows)
- **File Size:** `6,077,460` bytes (~5.8 MiB)
- **SHA-256 Checksum:** `bf41410af704319d87edd0f06528337a0ae6ea7e6e9bc4848be4840109679578`
- **Contains Farmer & Retail Prices:** Yes — `mean_farmer_price` and `retail_price`.
- **Contains Dates, Vegetable Names & Market Information:** Yes — `Year_Week`, `year`, `week`, `vegetable_type`, `code`, `vegetable_zone`, `seasonality`, and `retail_market`.

## 3. Dataset Dimensions & Duplication

- **Number of Rows:** `61,152`
- **Number of Columns:** `16`
- **Total Cells:** `978,432`
- **Total Missing Cells:** `63,509` (`6.4909%`)
- **Completely Duplicated Rows:** `0` (`0.0%`)
- **Total Rows in Duplicate Groups:** `0`

## 4. Column Schema & Missing Values

| Column Name | Data Type (`pandas`) | Missing Count | Missing (%) |
| --- | --- | ---: | ---: |
| `Year_Week` | `object` | 0 | 0.0000% |
| `year` | `int64` | 0 | 0.0000% |
| `week` | `object` | 0 | 0.0000% |
| `retail_market` | `object` | 0 | 0.0000% |
| `code` | `int64` | 0 | 0.0000% |
| `vegetable_type` | `object` | 0 | 0.0000% |
| `no_of_holidays` | `int64` | 0 | 0.0000% |
| `vegetable_zone` | `object` | 0 | 0.0000% |
| `seasonality` | `object` | 0 | 0.0000% |
| `lanka_auto_diesel_price` | `float64` | 0 | 0.0000% |
| `mean_apparent_temperature` | `float64` | 0 | 0.0000% |
| `rain_sum` | `float64` | 0 | 0.0000% |
| `usd_exchange_rate` | `float64` | 0 | 0.0000% |
| `mean_farmer_price` | `float64` | 2,357 | 3.8543% |
| `retail_price` | `float64` | 0 | 0.0000% |
| `Unnamed: 15` | `float64` | 61,152 | 100.0000% |

> **Observed Formatting Artifact:** Every line in the raw CSV ends with a trailing comma (e.g., `...,retail_price,`), causing `pandas.read_csv` to parse a 16th empty column named `Unnamed: 15` with `61,152` missing values (`100.0%`).

## 5. Numerical Descriptive Statistics (Including Minimum & Maximum Values)

| Column Name | Count | Mean | Std | Min | 25% | Median | 75% | Max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `year` | 61,152 | 2016.000000 | 2.000016 | 2013.0 | 2014.0000 | 2016.000 | 2018.0000 | 2019.00 |
| `code` | 61,152 | 315.166667 | 10.589652 | 302.0 | 304.7500 | 314.500 | 323.7500 | 331.00 |
| `no_of_holidays` | 61,152 | 0.478022 | 0.664704 | 0.0 | 0.0000 | 0.000 | 1.0000 | 3.00 |
| `lanka_auto_diesel_price` | 61,152 | 105.044313 | 11.022114 | 95.0 | 95.0000 | 103.145 | 118.0000 | 123.00 |
| `mean_apparent_temperature` | 61,152 | 27.656030 | 3.614712 | 14.82 | 25.0375 | 28.420 | 30.4500 | 35.43 |
| `rain_sum` | 61,152 | 38.989881 | 47.158595 | 0.0 | 10.0400 | 25.025 | 51.6625 | 540.47 |
| `usd_exchange_rate` | 61,152 | 147.972775 | 17.279816 | 125.45 | 131.2200 | 145.885 | 155.9050 | 182.94 |
| `mean_farmer_price` | 58,795 | 74.020521 | 70.458040 | 5.80 | 34.8000 | 54.140 | 87.0000 | 834.50 |
| `retail_price` | 61,152 | 147.437624 | 104.748667 | 22.50 | 88.0000 | 120.000 | 168.0000 | 1400.00 |
| `Unnamed: 15` | 0 | unavailable | unavailable | unavailable | unavailable | unavailable | unavailable | unavailable |

*Note: Non-numeric (`object`) columns (`Year_Week`, `week`, `retail_market`, `vegetable_type`, `vegetable_zone`, `seasonality`) are excluded from numerical descriptive statistics; cardinality/frequency distributions for categorical columns are unavailable in Dataset Audit v0.1.*

## 6. Research Integrity Notes & Outstanding Analyses

1. **Structural Audit Scope Only:** Structural auditing alone does not establish suitability of this dataset for forecasting, regime detection, uncertainty calibration, or explainability, nor does it prove any research gaps.
2. **Temporal Coverage & Continuity Not Yet Audited:** Although `year` has a measured minimum of `2013.0` and maximum of `2019.0` (note: the Hugging Face repository README mentions an additional 2024 period, which is not present in the `year` range of the downloaded CSV file), Dataset Audit v0.1 does not inspect weekly continuity, missing calendar weeks, or market-vegetable panel completeness.
3. **Volatility & Regimes Not Yet Calculated:** Price volatility, structural breaks/regimes, seasonal distributions, and farmer-to-retail spread dynamics have not been computed in this milestone.
4. **Data Cleaning Items Identified for Future Preprocessing:**
   - Trailing-comma artifact (`Unnamed: 15`, 100% missing) must be handled cleanly during ingestion/preprocessing without altering `data/raw/`.
   - Missingness in `mean_farmer_price` (`2,357` rows / `3.8543%`) requires targeted pattern analysis (e.g., whether missingness clusters by market, vegetable, or week).
   - Categorical cardinality and key uniqueness (e.g., `(Year_Week, retail_market, vegetable_type)`) remain to be checked in a subsequent panel-validation step.
