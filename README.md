# AgriPrice-UQ

**A Reusable Regime-Aware, Uncertainty-Calibrated and Explainable Framework for Agricultural Price Forecasting in Sri Lanka.**

## About the Project

AgriPrice-UQ is a final-year Computer Science research project investigating the reliability of uncertainty estimates in Sri Lankan weekly agricultural price forecasting.

Rather than focusing solely on point-forecast accuracy, this research investigates whether prediction intervals remain reliable across different agricultural market conditions and limited historical-data settings.

The project focuses on:

- **Agricultural Price Forecasting:** Forecasting weekly vegetable prices in Sri Lanka.
- **Uncertainty Quantification:** Generating prediction intervals around price forecasts.
- **Uncertainty Calibration:** Evaluating whether prediction intervals achieve their intended empirical coverage.
- **Market Regime Analysis:** Investigating uncertainty reliability across Maha and Yala seasons and low- and high-volatility conditions.
- **Limited-History Evaluation:** Examining how reduced training and calibration histories affect forecasting and uncertainty reliability.
- **Explainability:** Investigating the reliability and stability of model explanations.
- **Framework Reusability:** Supporting reproducible experiments through configurable research components.

## Research Objective

The primary objective is to design, develop and evaluate a configurable research framework that investigates the reliability of agricultural price prediction intervals under changing market regimes and limited historical-data conditions.

## Technology

- Python
- Pandas and NumPy
- Scikit-learn
- LightGBM
- Statistical forecasting methods
- Conformal Prediction
- SHAP / TreeSHAP
- Pytest

## Research Focus

The project evaluates forecasting performance, prediction-interval coverage, interval width, uncertainty calibration and explanation reliability using reproducible chronological experiments.

## 1. Current Research & Implementation Status

| Stage / Component | Module & CLI | Status | Summary |
| --- | --- | --- | --- |
| Dataset Audit | `src/agriprice_uq/data/audit.py`, `experiments/run_dataset_audit.py` | **VERIFIED** | Audits `61,152 × 16` raw CSV (`0` exact duplicates, `2,357` missing `mean_farmer_price`, `61,152` missing `Unnamed: 15`). |
| Data Preprocessing | `src/agriprice_uq/data/preprocessing.py`, `experiments/run_preprocessing.py` | **VERIFIED** | Removes 100%-empty `Unnamed: 15`, validates schema/types/dates, sorts chronologically, preserves missingness (`61,152 × 19`). |
| Temporal Analysis (Increment 1) | `src/agriprice_uq/data/temporal.py`, `experiments/run_temporal_analysis.py` | **VERIFIED** | Confirms `364` contiguous weekly periods (`2013-W01`–`2019-W52`, sequential index `0..363`) and 14-day ISO jump at `2015-W52 → 2016-W01`. |
| Panel Completeness (Increment 2) | `src/agriprice_uq/data/panel.py`, `experiments/run_panel_analysis.py` | **VERIFIED** | Confirms `168` continuous series (`12` vegetables × `14` markets), `0` duplicate keys, `100%` `retail_price` availability, and `2` completely missing + `3` highly incomplete `mean_farmer_price` series. |
| Exploratory Data Analysis (EDA) | `src/agriprice_uq/data/eda.py`, `experiments/run_eda.py` | **VERIFIED** | Computes grouped distributions, trends, seasonality, separated within-series vs cross-market volatility, farmer–retail spreads/correlations, Tukey IQR flags (`0` deleted), and 300-DPI figures. |
| Chronological Split Protocol | `configs/e1_point_baselines.yaml` | **OPEN (PROPOSED)** | Proposed 260 / 52 (`2018`) / 52 (`2019`) split on `sequential_index`, `horizon=1`, `origin_step=1`; gated (`split_approved: false`) pending supervisor confirmation. |
| Baseline Forecasting (E1) | `src/agriprice_uq/forecasting/`, `experiments/run_baseline_forecasting.py` | **VERIFIED (DIAGNOSTIC) / OPEN (APPROVAL)** | Executes 1-week-ahead Naive, Seasonal Naive, single dev-selected ARIMA/ETS (`ets_ses`), and Pooled LightGBM (`pooled_lgbm_model.txt` persisted with `1e-10` round-trip check & `output_files_sha256`) across `168` series (`8,736` test predictions/model) plus pre-test D-03 entity sensitivity. |
| Static Conformal Prediction & Metrics | `src/agriprice_uq/uncertainty/static_conformal.py`, `metrics.py`, `experiments/run_static_conformal.py` | **VERIFIED (DIAGNOSTIC)** | Series-specific exact conformal rank (`k=48` for `n=52, alpha=0.10`), unmodified symmetric intervals (`preserve_and_count`), empirical coverage, width, and Winkler interval score across `168` series. |
| Market-Regime Evaluation | `src/agriprice_uq/regimes/`, `experiments/run_regime_evaluation.py` | **VERIFIED (DIAGNOSTIC)** | Maha/Yala seasonal labels and past-only 13-return log-volatility (`14` prior prices, frozen training median threshold) joined strictly to static intervals for G01 evaluation. |
| Calibration-History Sensitivity (G02) | `src/agriprice_uq/uncertainty/calibration_history_comparison.py`, `experiments/run_calibration_history_comparison.py` | **VERIFIED (DIAGNOSTIC) / OPEN (APPROVAL)** | Controlled `52`-week (`k=48`) vs latest `26`-week (`k=25`) conformal comparison across `34,944` matched intervals (`8,736`/model) and regimes (`delta = 26w - 52w`); seasonal window imbalance documented. |
| Adaptive Conformal Inference (Stretch) | `src/agriprice_uq/uncertainty/aci.py` | **VERIFIED (SW) / OPEN (SCOPE)** | Implements causal online update rule (`alpha_next = alpha_curr + gamma*(0.10 - err)`), rank clipping `[1, n]`, and dev-only gamma selection; formal comparison awaits `OPEN` per-series vs global decision. |
| Explainability & Limited-History Studies | `explainability/` | **NOT DONE** | Package stub only; deferred to subsequent milestones. |

## 2. Dataset Provenance & Attribution

- **Dataset:** Sri Lankan Weekly Vegetable Retail & Farmer Price Dataset (`teamSynapse/sri-lanka-weekly-vegetable-retail-farmer-price-dataset` on Hugging Face Hub: `https://huggingface.co/datasets/teamSynapse/sri-lanka-weekly-vegetable-retail-farmer-price-dataset`)
- **Curators:** Ranuga Weerasekara, Heshan Nethmina, Manuja Ranathunga, Vinma Wettasinghe, and Dinithi Navodya — Department of Computer Science & Engineering, University of Moratuwa, Sri Lanka.
- **License:** Creative Commons Attribution 4.0 International (`CC-BY-4.0`).
- **Local Raw Copy:** `data/raw/sri-lanka-weekly-vegetable-retail-farmer-price-dataset.csv` (`6,077,460` bytes; SHA-256 `bf41410af704319d87edd0f06528337a0ae6ea7e6e9bc4848be4840109679578`). Never modified by any script.
- **Coverage Note:** Measured `year` values in the downloaded CSV span `2013`–`2019` (`364` weeks, `w1`–`w52` per year). Any `2024` period mentioned in external repository notes is not present in this CSV file.

## 3. Installation & Tested Environment

Requires **Python 3.12+** (and `libomp` on macOS for LightGBM). Tested with Python `3.12.16`, `pandas 2.3.3`, `numpy 2.5.5`, `lightgbm 4.7.0`, `pyyaml 6.0.4`, `matplotlib 3.11.2`, `statsmodels 0.15.0`, and `pytest 9.2.0`.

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

### Stage 6: E1 Baseline Agricultural Price Forecasting (1-Week-Ahead)
```bash
# Blocked unless split_approved: true (once supervisor confirms boundaries):
python experiments/run_baseline_forecasting.py \
  --config configs/e1_point_baselines.yaml \
  --n-jobs 4
```
For explicit diagnostic execution before formal split approval, add `--allow-proposed-split` (outputs are labeled `PROPOSED PROTOCOL — DIAGNOSTIC RESEARCH RESULTS` and written into versioned folders under `results/forecasting/e1/runs/<run_id>/`).

### Stage 7: Static Split Conformal Prediction (`PROPOSED PROTOCOL`)
```bash
python experiments/run_static_conformal.py \
  --config configs/e2_static_conformal.yaml \
  --predictions-csv results/forecasting/e1/runs/<e1_run_id>/forecast_predictions.csv \
  --allow-proposed-split
```
Outputs in `results/uncertainty/static_conformal/runs/<run_id>/`: `calibration_residuals.csv`, `calibration_quantiles.csv`, `prediction_intervals.csv`, `uncertainty_metrics.csv`, `series_uncertainty_metrics.csv`, `exclusions.json`, `static_conformal_summary.md`, `prediction_intervals_sample_series.png`, `run_metadata.json`.

### Stage 8: Regime-Conditional Uncertainty Evaluation (`PROPOSED PROTOCOL`)
```bash
python experiments/run_regime_evaluation.py \
  --config configs/e3_regime_evaluation.yaml \
  --intervals-csv results/uncertainty/static_conformal/runs/<sc_run_id>/prediction_intervals.csv \
  --allow-proposed-split
```
Outputs in `results/regimes/regime_evaluation/runs/<run_id>/`: `regime_labels.csv`, `regime_thresholds.csv`, `regime_evaluation.csv`, `exclusions.json`, `regime_evaluation_summary.md`, `regime_coverage_comparison.png`, `regime_width_and_interval_score.png`, `run_metadata.json`.

### Stage 9: Calibration-History Sensitivity Comparison (`PROPOSED PROTOCOL`)
```bash
python experiments/run_calibration_history_comparison.py \
  --config configs/calibration_history_comparison.yaml \
  --predictions-csv results/forecasting/e1/runs/<e1_run_id>/forecast_predictions.csv \
  --source-metadata results/forecasting/e1/runs/<e1_run_id>/run_metadata.json \
  --allow-proposed-split
```
Outputs in `results/uncertainty/calibration_history/runs/<run_id>/`: `prediction_intervals_52w.csv`, `prediction_intervals_26w.csv`, `calibration_quantiles_52w.csv`, `calibration_quantiles_26w.csv`, `comparative_overall_metrics.csv`, `comparative_regime_metrics.csv`, `paired_series_comparison.csv`, `paired_quantile_differences.csv`, `exclusions.json`, `calibration_history_summary.md`, comparison PNG figures, `run_metadata.json`.

### Pre-Test D-03 & D-06 Sensitivity Runners (`PROPOSED PROTOCOL`)
```bash
python experiments/run_dev_entity_feature_sensitivity.py \
  --config configs/dev_entity_feature_sensitivity.yaml \
  --allow-proposed-split

python experiments/run_conformal_lower_bound_sensitivity.py \
  --config configs/conformal_lower_bound_sensitivity.yaml \
  --predictions-csv results/forecasting/e1/runs/<e1_run_id>/forecast_predictions.csv \
  --source-metadata results/forecasting/e1/runs/<e1_run_id>/run_metadata.json \
  --allow-proposed-split
```

**E1 Methodology & Open Gates:**
- **Approved E1 Models (`horizon = 1`, `retail_price` only):** `naive`, `seasonal_naive` (`m=52`), ONE statistical model (`arima` vs `ets` selected strictly inside the training window via development rolling origins), and `pooled_lgbm` (CPU-only, fixed `random_seed=42`, strictly pre-origin lagged/rolling/calendar features).
- **Non-Refit Protocol:** Parameters are fitted **once** on `train` (`0..259`); calibration and test origins advance state/lag features strictly from observed pre-origin values without refitting parameters.
- **Open Decisions:** (1) Chronological split approval (`split_approved: false`, proposed `260/52/52`); (2) Pooled LightGBM entity identifier features (`O04` / `OM-5`, `include_entity_features: false` configurable); (3) `MASE` scaling lag (`mase_scaling_lag: 1` per Project Bible p.18–19 vs seasonal lag `52` in earlier code).
- **Legacy Notice:** Earlier flat files in `results/forecasting/e1/` from `bea990a` (`horizon=4`, 8 models, per-origin refit) are marked superseded in `results/forecasting/e1/SUPERSEDED_NOTICE.md`.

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
