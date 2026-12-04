# AgriPrice-UQ

**Reusable Regime-Aware, Uncertainty-Calibrated and Explainable Framework for Agricultural Price Forecasting in Sri Lanka**

## 1. Current Research & Implementation Status

| Stage / Component | Module & CLI | Status | Summary |
| --- | --- | --- | --- |
| Dataset Audit | `src/agriprice_uq/data/audit.py`, `experiments/run_dataset_audit.py` | **VERIFIED** | Audits `61,152 × 16` raw CSV (`0` exact duplicates, `2,357` missing `mean_farmer_price`, `61,152` missing `Unnamed: 15`). |
| Data Preprocessing | `src/agriprice_uq/data/preprocessing.py`, `experiments/run_preprocessing.py` | **VERIFIED** | Removes 100%-empty `Unnamed: 15`, validates schema/types/dates, sorts chronologically, preserves missingness (`61,152 × 19`). |
| Temporal Analysis (Increment 1) | `src/agriprice_uq/data/temporal.py`, `experiments/run_temporal_analysis.py` | **VERIFIED** | Confirms `364` contiguous weekly periods (`2013-W01`–`2019-W52`, sequential index `0..363`) and 14-day ISO jump at `2015-W52 → 2016-W01`. |
| Panel Completeness (Increment 2) | `src/agriprice_uq/data/panel.py`, `experiments/run_panel_analysis.py` | **VERIFIED** | Confirms `168` continuous series (`12` vegetables × `14` markets), `0` duplicate keys, `100%` `retail_price` availability, and `2` completely missing + `3` highly incomplete `mean_farmer_price` series. |
| Exploratory Data Analysis (EDA) | `src/agriprice_uq/data/eda.py`, `experiments/run_eda.py` | **VERIFIED** | Computes grouped distributions, trends, seasonality, separated within-series vs cross-market volatility, farmer–retail spreads/correlations, Tukey IQR flags (`0` deleted), and 300-DPI figures. |
| Chronological Split Protocol | `configs/e1_baseline_forecasting.json` | **VERIFIED** | Strict expanding-window split on `sequential_index`: train `0..259` (`2013`–`2017`), validation `260..311` (`2018`), test `312..363` (`2019`), `horizon=4`. |
| Baseline Forecasting (E1) | `src/agriprice_uq/forecasting/`, `experiments/run_baseline_forecasting.py` | **VERIFIED** | Evaluates 8 statistical baselines across `168` `retail_price` and `141` complete `mean_farmer_price` series; outputs saved under `results/forecasting/e1/`. |
| Regimes, Uncertainty, Explainability (E2+) | `regimes/`, `uncertainty/`, `explainability/` | **NOT DONE** | Package stubs only; deferred to subsequent milestones. |

## 2. Dataset Provenance & Attribution

- **Dataset:** Sri Lankan Weekly Vegetable Retail & Farmer Price Dataset (`teamSynapse/sri-lanka-weekly-vegetable-retail-farmer-price-dataset` on Hugging Face Hub: `https://huggingface.co/datasets/teamSynapse/sri-lanka-weekly-vegetable-retail-farmer-price-dataset`)
- **Curators:** Ranuga Weerasekara, Heshan Nethmina, Manuja Ranathunga, Vinma Wettasinghe, and Dinithi Navodya — Department of Computer Science & Engineering, University of Moratuwa, Sri Lanka.
- **License:** Creative Commons Attribution 4.0 International (`CC-BY-4.0`).
- **Local Raw Copy:** `data/raw/sri-lanka-weekly-vegetable-retail-farmer-price-dataset.csv` (`6,077,460` bytes; SHA-256 `bf41410af704319d87edd0f06528337a0ae6ea7e6e9bc4848be4840109679578`). Never modified by any script.
- **Coverage Note:** Measured `year` values in the downloaded CSV span `2013`–`2019` (`364` weeks, `w1`–`w52` per year). Any `2024` period mentioned in external repository notes is not present in this CSV file.

## 3. Installation & Tested Environment

Requires **Python 3.12+**. Tested with Python `3.12.16`, `pandas 2.3.3`, `numpy 2.5.5`, `matplotlib 3.11.2`, `statsmodels 0.15.0`, and `pytest 9.2.0`.

```bash
source .venv/bin/activate
pip install -e ".[dev]"
```

## 4. Reproducible Execution Commands

All commands use project-relative paths and leave `data/raw/` and `data/processed/` unmodified during read-only analyses.

### Stage 1: Dataset Audit
```bash
python experiments/run_dataset_audit.py \
  --input data/raw/sri-lanka-weekly-vegetable-retail-farmer-price-dataset.csv \
  --output-dir results/audits \
  --report-name dataset_audit.json
```
Outputs in `results/audits/`: `dataset_audit.json`, `dataset_summary.md`, `data_quality_report.csv`.

### Stage 2: Data Preprocessing
```bash
python experiments/run_preprocessing.py \
  --input data/raw/sri-lanka-weekly-vegetable-retail-farmer-price-dataset.csv \
  --output-dir data/processed \
  --missing-strategy preserve
```
Outputs in `data/processed/`: `agricultural_prices_cleaned.csv` (`61,152 × 19`), `preprocessing_report.json`, `preprocessing_log.csv`.

### Stage 3: Temporal Coverage & Continuity Analysis
```bash
python experiments/run_temporal_analysis.py \
  --input data/processed/agricultural_prices_cleaned.csv \
  --output-dir results/eda
```
Output in `results/eda/`: `temporal_coverage_report.json`.

### Stage 4: Panel Completeness & Target Availability Analysis
```bash
python experiments/run_panel_analysis.py \
  --input data/processed/agricultural_prices_cleaned.csv \
  --output-dir results/eda
```
Outputs in `results/eda/`: `panel_completeness_report.json`, `panel_series_summary.csv`, `missing_farmer_price_analysis.csv`, `missing_retail_price_analysis.csv`, `panel_analysis_summary.md`.

### Stage 5: Exploratory Data Analysis (EDA)
```bash
python experiments/run_eda.py \
  --input data/processed/agricultural_prices_cleaned.csv \
  --output-dir results/eda
```
Outputs in `results/eda/`: `descriptive_statistics.csv`, `eda_report.json`, `eda_summary.md`, `price_distribution.png`, `price_trends.png`, `volatility_analysis.png`.

### Stage 6: E1 Baseline Agricultural Price Forecasting
```bash
python experiments/run_baseline_forecasting.py \
  --config configs/e1_baseline_forecasting.json \
  --n-jobs 6
```
Outputs in `results/forecasting/e1/`: `forecasting_config.json`, `train_test_split_report.json`, `model_evaluation.csv`, `series_level_metrics.csv`, `forecast_predictions.csv`, `model_diagnostics.json`, `forecasting_summary.md`, `forecast_comparison.png`, `actual_vs_predicted.png`.

**E1 Methodology & Verified Findings:**
- **Implemented Algorithms (8):** Naive, Seasonal Naive (`m=52`), Moving Average (validation-tuned window in `{4, 8, 12}`), Simple Exponential Smoothing, Holt's Exponential Smoothing (validation-tuned damping), Holt-Winters (`m=52`, additive, gated by training seasonal $\eta^2 \ge 0.10$), ARIMA (validation-tuned order), and SARIMA `(1,0,0)(1,1,0)[52]` (gated by training seasonal $\eta^2 \ge 0.15$, causally updated via Kalman `extend()`).
- **Eligibility & Metrics:** Evaluated `168/168` `retail_price` series (`8,736` test predictions/model) and `141/168` complete `mean_farmer_price` series (`27` incomplete/missing series explicitly excluded without imputation) using `MAE`, `RMSE`, `sMAPE`, and in-sample-scaled `MASE`.
- **Key Findings:** On `retail_price` (`2019` test year, `h=4`), short-memory persistence (`naive`: Mean MAE `31.30`, Mean sMAPE `17.99%`, Median MASE `0.5488`), validation-tuned `arima` (Mean MAE `31.49`, Median MASE `0.5531`), `simple_exponential_smoothing` (Mean MAE `31.50`), and `holt_linear` (lowest Median MAE `26.66`) outperformed `seasonal_naive` (`58.57` MAE, `1.0336` Median MASE). However, no single baseline dominated every commodity: `holt_winters` led on `GREEN CHILLIES`, `sarima` led on `BEETROOT`, `arima` led on `BRINJALS`/`GREEN BEANS`/`PUMPKIN`, and `naive` led on the remaining 7 vegetables.
- **Limitations:** Cross-commodity MAE averages mix price scales (use `sMAPE`/`MASE` for aggregate ranking); `27` incomplete `mean_farmer_price` series remain excluded; baseline point forecasts lack regime awareness and calibrated uncertainty intervals (addressed in later milestones).

## 5. Running Automated Tests

All unit and CLI tests use isolated synthetic datasets in temporary directories and do not modify `data/raw/` or `data/processed/`.

```bash
pytest -v
```

## 6. Key Methodological Decisions & Known Limitations

- **Conservative Missing-Value Preservation:** Default preprocessing (`--missing-strategy preserve`) retains all `2,357` missing `mean_farmer_price` entries without imputation. Missingness is systematic (e.g., `Anuradhapura`–`TOMATOES` and `Thambuththegama`–`TOMATOES` have `0/364` observed farmer prices; `Puttalam`–`TOMATOES` has `15/364`), so global imputation prior to splitting would introduce bias or future-to-past leakage.
- **Sequential Weekly Indexing vs ISO Calendar Dates:** `week_start_date` is an ISO-8601 Monday proxy and exhibits a `14`-day jump between `2015-W52` (`2015-12-21`) and `2016-W01` (`2016-01-04`) because ISO year `2015` has `53` weeks whereas the source encodes `w1`–`w52` per year. Downstream lag features should index on the contiguous `52`-week `sequential_index` (`0..363`).
- **Flagged Anomalies Retained:** `252` rows where `mean_farmer_price > retail_price` and Tukey `1.5 × IQR` extreme price observations are flagged diagnostically and retained without deletion.
- **Volatility Separation:** EDA reports within-series temporal volatility separately from between-market and between-vegetable cross-sectional variation, and uses shared histogram bin edges (`34.9 LKR`) when comparing farmer and retail distributions.

## 7. AI-Assisted Development Disclosure

AI-assisted software engineering tools were used during development for modular code scaffolding, automated test drafting, and technical code review under the student's direction. All research design decisions, dataset inspections, verification runs, and final code reviews remain the responsibility of the student author, who should adapt this statement to match any university-specific declaration form required for final submission.
