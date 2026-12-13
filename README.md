<div align="center">

# AgriPrice-UQ

**A Reusable Regime-Aware, Uncertainty-Calibrated and Explainable Framework for Agricultural Price Forecasting in Sri Lanka**

*Final-year Computer Science research investigating prediction-interval reliability across agricultural market regimes and constrained historical-data settings.*

![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![Status](https://img.shields.io/badge/Stage-Research%20Prototype-4C6B8A?style=flat-square)
![Protocol](https://img.shields.io/badge/Chronological%20Protocol-Proposed%20(Diagnostic)-B45309?style=flat-square)
![Coverage](https://img.shields.io/badge/Dataset-2013--2019%20(364%20Weeks)-2E6F40?style=flat-square)
![Dataset Licence](https://img.shields.io/badge/Dataset%20Licence-CC--BY--4.0-555555?style=flat-square)

</div>

---

## Table of Contents

- [Project Overview](#project-overview)
- [Dataset Overview](#dataset-overview)
- [Research Architecture](#research-architecture)
- [Research Implementation Status](#research-implementation-status)
- [Exploratory Visualisations](#exploratory-visualisations)
- [Installation and Environment](#installation-and-environment)
- [Reproducible Execution](#reproducible-execution)
- [Automated Testing](#automated-testing)
- [Methodological Decisions and Limitations](#methodological-decisions-and-limitations)
- [Dataset Provenance and Attribution](#dataset-provenance-and-attribution)
- [AI-Assisted Development Disclosure](#ai-assisted-development-disclosure)

---

## Project Overview

Agricultural retail prices in Sri Lanka experience pronounced seasonal cycles and volatility shifts across commodities and regional markets. Standard point forecasts omit the magnitude and reliability of forecast uncertainty, limiting downstream risk assessment for policy, supply-chain planning, and market monitoring.

**AgriPrice-UQ** is a final-year Computer Science research framework built to design, implement, and evaluate configurable, leakage-controlled experiments examining whether conformal prediction intervals maintain nominal calibration across changing market regimes and reduced historical-data budgets.

### Research Scope

- **Agricultural Price Forecasting:** One-week-ahead forecasting (`horizon = 1`) of Sri Lankan weekly vegetable retail prices under strict non-refit chronological controls.
- **Uncertainty Quantification & Calibration:** Finite-sample distribution-free prediction intervals via split conformal prediction (`90%` nominal coverage, `alpha = 0.10`), evaluated via empirical coverage, coverage error, interval width, and Winkler interval score.
- **Market-Regime Analysis:** Stratification across Maha and Yala seasonal regimes and past-only 13-return log-volatility regimes (Low vs High volatility relative to frozen reference-training medians).
- **Limited-History Sensitivity:** Controlled empirical investigation of calibration-history reduction (`52` vs latest `26` weeks) and planned training-history scarcity (`52`, `104`, `208` weeks).
- **Explainability & Statistical Comparison (In Progress):** Planned TreeSHAP attribution, Spearman rank stability, block-perturbation faithfulness, and paired calendar-week block bootstrap inference.
- **Framework Reusability:** Configuration-driven pipelines (`configs/*.yaml`) separating validated data preparation, forecasting, uncertainty calibration, and regime analysis.

### Core Technology Stack

| Layer | Implemented in Active Environment | Planned / Extension Scope |
| --- | --- | --- |
| **Data & Numerics** | Python `3.12+`, `pandas`, `numpy`, `pyyaml` | — |
| **Forecasting** | `statsmodels` (ARIMA/ETS), `lightgbm` (Pooled LightGBM), Naive / Seasonal Naive baselines | `scikit-learn` (optional utilities) |
| **Uncertainty & Regimes** | Custom finite-sample split conformal, ACI core (`src/agriprice_uq/uncertainty/`), seasonal/volatility regime modules | Paired calendar-week block bootstrap |
| **Visualisation & Testing** | `matplotlib`, `pytest` (`64` automated regression & reconstruction tests) | `shap` / TreeSHAP (`explainability/`) |

---

## Dataset Overview

Verified characteristics measured directly on the curated weekly dataset (`data/processed/agricultural_prices_cleaned.csv`):

| Characteristic | Verified Measurement | Integrity Notes |
| --- | --- | --- |
| **Total Observations** | `61,152` rows × `19` columns (cleaned) | Raw dataset `61,152 × 16` (`Unnamed: 15` was `100%` empty and removed) |
| **Commodities & Markets** | `12` vegetables × `14` retail markets = `168` series | `0` duplicate `(vegetable_type, retail_market, year_week)` keys |
| **Temporal Coverage** | `2013`–`2019` (`364` contiguous weekly periods) | `52` encoded weeks/year (`0..363`); `14`-day ISO transition at `2015-W52 -> 2016-W01` |
| **Primary Target (`retail_price`)** | `61,152 / 61,152` (`100%` complete) | `168` continuous series eligible for point forecasting and conformal calibration |
| **Secondary Field (`mean_farmer_price`)** | `58,795` observed (`2,357` missing preserved) | Excluded from forecasting; `2` series `100%` missing (`Anuradhapura` & `Thambuththegama` Tomatoes) |

---

## Research Architecture

The pipeline enforces strict chronological boundaries (`2013–2017` train `0..259`, `2018` calibration `260..311`, `2019` test `312..363` under `split_approved: false`) and SHA-256 provenance verification across artefacts.

```mermaid
flowchart TD
    D["1. Agricultural Dataset<br/>Sri Lanka Weekly Vegetable Prices (2013-2019, 61,152 rows)"]:::verified
    DP["2. Dataset Audit and Preprocessing<br/>Schema checks, 0 duplicates, missing farmer prices preserved"]:::verified
    EDA["3. Temporal, Panel and Exploratory Analysis<br/>364 contiguous weeks, 168 series, volatility and distribution EDA"]:::verified
    E1["4. Baseline Point Forecasting (E1 + D-03)<br/>Naive, Seasonal Naive, Dev ARIMA/ETS, Pooled LightGBM + Booster"]:::diagnostic
    E2["5. Static Split Conformal Prediction (E2 + D-06)<br/>Series-specific finite-sample quantiles (k=48 for n=52, alpha=0.10)"]:::diagnostic
    E3["6. Market-Regime Evaluation (E3 / G01)<br/>Maha/Yala seasonality and past-only 13-return frozen volatility"]:::diagnostic
    E4B["7. Calibration-History Comparison (E4B / G02)<br/>52w (k=48) vs latest 26w (k=25) with seasonal composition audit"]:::diagnostic
    E5["8. Adaptive Conformal Inference (E5 / FR06)<br/>Pre-260 dev gamma=0.02, Static vs per-series ACI (8,736 intervals)"]:::diagnostic
    P1["9. Explainability (TreeSHAP), Training Scarcity (E4A) and Block Bootstrap<br/>FR07 training budgets, FR09 statistical inference, FR10 E6"]:::planned

    D --> DP --> EDA --> E1 --> E2
    E2 --> E3
    E1 --> E4B
    E3 --> E4B
    E1 -. "Pre-test gamma selection (OPEN scope)" .-> E5
    E2 -. "Static vs ACI benchmark" .-> E5
    E4B -. "Needs block bootstrap (FR09)" .-> P1
    E5 -. "Next milestone (P0.2+)" .-> P1

    classDef verified fill:#E8F5E9,stroke:#2E7D32,color:#1B5E20,stroke-width:1.5px;
    classDef diagnostic fill:#FFF8E1,stroke:#B45309,color:#78350F,stroke-width:1.5px;
    classDef partial fill:#E3F2FD,stroke:#1565C0,color:#0D47A1,stroke-width:1.5px;
    classDef planned fill:#F3F4F6,stroke:#6B7280,color:#374151,stroke-width:1.5px,stroke-dasharray: 4 3;
```

*Status legend: **Green** = `VERIFIED` deterministic data pipeline · **Amber** = `VERIFIED (DIAGNOSTIC)` executed under `PROPOSED PROTOCOL` (`split_approved: false`) · **Dashed Grey** = `NOT DONE`.*

---

## Research Implementation Status

Formal governance status, open methodological decisions, and provenance disclosures are tracked in [docs/methodological_decision_register.md](docs/methodological_decision_register.md) and [docs/statistical_comparison_protocol.md](docs/statistical_comparison_protocol.md).

| Stage / Component | Module & Runner | Status | Verified Scope & Qualifications |
| --- | --- | --- | --- |
| **Dataset Audit** | `src/agriprice_uq/data/audit.py`<br/>`experiments/run_dataset_audit.py` | **VERIFIED** | Audits `61,152 × 16` raw CSV (`0` exact duplicates, `2,357` missing `mean_farmer_price`, `61,152` missing `Unnamed: 15`). |
| **Data Preprocessing** | `src/agriprice_uq/data/preprocessing.py`<br/>`experiments/run_preprocessing.py` | **VERIFIED** | Drops 100%-empty `Unnamed: 15`, validates schema/types/dates, sorts chronologically, preserves missingness (`61,152 × 19`). |
| **Temporal Analysis** | `src/agriprice_uq/data/temporal.py`<br/>`experiments/run_temporal_analysis.py` | **VERIFIED** | Confirms `364` contiguous weekly periods (`2013-W01`–`2019-W52`, `0..363`) and the `14`-day ISO jump at `2015-W52 -> 2016-W01`. |
| **Panel Completeness** | `src/agriprice_uq/data/panel.py`<br/>`experiments/run_panel_analysis.py` | **VERIFIED** | Confirms `168` continuous series (`12 × 14`), `0` duplicate keys, `100%` `retail_price` completeness, and `2` completely empty + `3` sparse `mean_farmer_price` series. |
| **Exploratory Data Analysis** | `src/agriprice_uq/data/eda.py`<br/>`experiments/run_eda.py` | **VERIFIED** | Computes grouped stats, trends, seasonality, separated within-series vs cross-market volatility, farmer–retail spreads, Tukey IQR flags (`0` deleted), and 300-DPI plots. |
| **Chronological Split Gate** | `configs/e1_point_baselines.yaml`<br/>`src/agriprice_uq/experiment_protocol_validation.py` | **OPEN** | Proposed `260 / 52 (2018) / 52 (2019)` split on `sequential_index` (`horizon = 1`, `origin_step = 1`); gated (`split_approved: false`) pending supervisor approval. |
| **Baseline Forecasting (E1 & D-03)** | `src/agriprice_uq/forecasting/`<br/>`experiments/run_baseline_forecasting.py`<br/>`experiments/run_dev_entity_feature_sensitivity.py` | **VERIFIED (DIAGNOSTIC) · OPEN** | Executes 1-week-ahead Naive, Seasonal Naive (`m = 52`), dev-selected ARIMA/ETS (`ets_ses`), and Pooled LightGBM (`pooled_lgbm_model.txt` persisted with `1e-10` round-trip verification & SHA-256) across `168` series (`8,736` test predictions/model), plus pre-test (`0..259`) entity-feature sensitivity (`D-03`). |
| **Static Conformal Prediction (E2 & D-06)** | `src/agriprice_uq/uncertainty/static_conformal.py`<br/>`experiments/run_static_conformal.py`<br/>`experiments/run_conformal_lower_bound_sensitivity.py` | **VERIFIED (DIAGNOSTIC) · OPEN** | Computes series-specific exact rank quantiles (`k = 48` for `n = 52`, `alpha = 0.10`), unmodified symmetric intervals (`preserve_and_count`), Winkler interval scores, and controlled `preserve_and_count` vs `zero_clipped` comparison (`D-06`). |
| **Market-Regime Evaluation (E3 / G01)** | `src/agriprice_uq/regimes/`<br/>`experiments/run_regime_evaluation.py` | **VERIFIED (DIAGNOSTIC)** | Joins preserved Maha/Yala labels and past-only 13-return log-volatility (`14` prior prices, frozen `0..259` median thresholds) to static conformal intervals (`34,944` matched intervals). |
| **Calibration-History Sensitivity (E4B / G02)** | `src/agriprice_uq/uncertainty/calibration_history_comparison.py`<br/>`experiments/run_calibration_history_comparison.py` | **VERIFIED (DIAGNOSTIC) · OPEN** | Compares `52`-week (`k = 48`, `31 Maha / 21 Yala`) vs latest `26`-week (`k = 25`, `18 Maha / 8 Yala`) windows across `34,944` identical test pairs (`delta = 26w - 52w`). |
| **Adaptive Conformal Inference (E5)** | `src/agriprice_uq/uncertainty/aci.py`<br/>`src/agriprice_uq/uncertainty/adaptive_conformal_evaluation.py`<br/>`experiments/run_adaptive_conformal.py` | **VERIFIED (DIAGNOSTIC) · OPEN** | Pre-260 dev gamma selection (`0..155 / 156..207 / 208..259` -> `gamma = 0.02`) and Static vs per-series ACI executed (`8,736` matched `pooled_lgbm` intervals); `[1, n]` clipped-pool caveat & `per_series` vs global `OPEN` status preserved (`D-08`). |
| **Limited Training History, Statistical Bootstrap & Explainability** | `explainability/` (stub)<br/>`docs/statistical_comparison_protocol.md` | **NOT DONE** | FR07 training-history experiments (`52/104/208` weeks), FR09 paired calendar-week block bootstrap CIs, TreeSHAP (`E6`), and E7 multi-config orchestration are not yet implemented. |

---

## Exploratory Visualisations

Generated directly from the cleaned Sri Lankan dataset (`data/processed/agricultural_prices_cleaned.csv`) via `experiments/run_eda.py` (all observations and missing-value indicators preserved):

### 1. Farmer and Retail Price Distributions

![AgriPrice-UQ Farmer vs Retail Price Distributions](results/eda/price_distribution.png)

*Left:* Farmer (`n = 58,795`, median `54.1 LKR/kg`) vs retail (`n = 61,152`, median `120.0 LKR/kg`) histograms plotted on shared `34.9 LKR/kg` bin edges, showing right-skewed price tails. *Right:* Retail price distributions across all `12` vegetables ordered by median, highlighting severe upper-tail dispersion in `GREEN CHILLIES` compared with `PUMPKIN` and `ASH PLANTAINS`.

### 2. Temporal Price Trajectories (2013–2019)

![AgriPrice-UQ Temporal Price Trends 2013-2019](results/eda/price_trends.png)

*Left:* Weekly mean/median retail prices alongside mean observed farmer prices pooled across markets and vegetables (descriptive aggregate proxy only). *Right:* Annual mean retail price trajectories for the top `6` highest-priced vegetables showing shared multi-year co-movements and peaks around late `2014–2015`, `2017`, and `2018–2019`.

### 3. Within-Series Temporal Volatility Analysis

![AgriPrice-UQ Within-Series Temporal Price Volatility](results/eda/volatility_analysis.png)

*Left:* Mean within-series temporal coefficient of variation (`CV%`) by vegetable, separated from between-market cross-sectional dispersion, showing higher relative volatility in `GREEN CHILLIES`, `TOMATOES`, and `LEEKS` than `ASH PLANTAINS`. *Right:* Mean 4-week within-series rolling standard deviation (`LKR/kg`) for retail and farmer prices over `2013–2019`, illustrating pronounced volatility clustering across agricultural seasons.

---

## Installation and Environment

Requires **Python 3.12+** (plus `libomp` on macOS for LightGBM CPU execution). Verified environment versions: Python `3.12.16`, `pandas 2.3.3`, `numpy 2.5.5`, `lightgbm 4.7.0`, `pyyaml 6.0.4`, `matplotlib 3.11.2`, `statsmodels 0.15.0`, and `pytest 9.2.0`.

```bash
source .venv/bin/activate
pip install -e ".[dev]"
```

*(Note: `shap` and `scikit-learn` are listed in the broader research stack for planned explainability/evaluation stages and are not yet installed in the minimal `.venv` runtime.)*

---

## Reproducible Execution

All runners use project-relative paths, protect historical run folders against overwrites, and leave `data/raw/` and `data/processed/` unmodified during evaluation stages.

> **Chronological Approval Gate:** Downstream forecasting and uncertainty scripts enforce `split_approved: false`. Formal execution requires supervisor approval; diagnostic execution explicitly passes `--allow-proposed-split` and stamps every output `PROPOSED PROTOCOL — DIAGNOSTIC RESEARCH RESULTS`.

<details>
<summary><strong>Stages 1–5: Data Audit, Preprocessing, Temporal, Panel &amp; EDA Pipelines (VERIFIED)</strong></summary>

#### Stage 1: Dataset Audit
```bash
python experiments/run_dataset_audit.py \
  --input data/raw/sri-lanka-weekly-vegetable-retail-farmer-price-dataset.csv \
  --output-dir results/audits \
  --report-name dataset_audit.json
```
Outputs in `results/audits/`: `dataset_audit.json`, `dataset_summary.md`, `data_quality_report.csv`.

#### Stage 2: Data Preprocessing
```bash
python experiments/run_preprocessing.py \
  --input data/raw/sri-lanka-weekly-vegetable-retail-farmer-price-dataset.csv \
  --output-dir data/processed \
  --missing-strategy preserve
```
Outputs in `data/processed/`: `agricultural_prices_cleaned.csv` (`61,152 × 19`), `preprocessing_report.json`, `preprocessing_log.csv`.

#### Stage 3: Temporal Coverage & Continuity Analysis
```bash
python experiments/run_temporal_analysis.py \
  --input data/processed/agricultural_prices_cleaned.csv \
  --output-dir results/eda
```
Output in `results/eda/`: `temporal_coverage_report.json`.

#### Stage 4: Panel Completeness & Target Availability Analysis
```bash
python experiments/run_panel_analysis.py \
  --input data/processed/agricultural_prices_cleaned.csv \
  --output-dir results/eda
```
Outputs in `results/eda/`: `panel_completeness_report.json`, `panel_series_summary.csv`, `missing_farmer_price_analysis.csv`, `missing_retail_price_analysis.csv`, `panel_analysis_summary.md`.

#### Stage 5: Exploratory Data Analysis (EDA)
```bash
python experiments/run_eda.py \
  --input data/processed/agricultural_prices_cleaned.csv \
  --output-dir results/eda
```
Outputs in `results/eda/`: `descriptive_statistics.csv`, `eda_report.json`, `eda_summary.md`, `price_distribution.png`, `price_trends.png`, `volatility_analysis.png`.

</details>

<details>
<summary><strong>Stage 6 &amp; D-03: Baseline Point Forecasting &amp; Pre-Test Entity Sensitivity (PROPOSED PROTOCOL)</strong></summary>

#### Stage 6: E1 Baseline Agricultural Price Forecasting (1-Week-Ahead)
```bash
# Blocked unless split_approved: true (add --allow-proposed-split for diagnostic runs):
python experiments/run_baseline_forecasting.py \
  --config configs/e1_point_baselines.yaml \
  --n-jobs 4 \
  --allow-proposed-split
```
Outputs in `results/forecasting/e1/runs/<run_id>/`: `forecast_predictions.csv`, `model_evaluation.csv`, `series_level_metrics.csv`, `model_diagnostics.json`, `train_test_split_report.json`, `pooled_lgbm_model.txt`, `pooled_lgbm_artifact.json`, `forecasting_summary.md`, `forecast_comparison.png`, `actual_vs_predicted.png`, `run_metadata.json`.

#### Pre-Test D-03: Pooled LightGBM Entity-Feature Sensitivity (`0..259` Only)
```bash
python experiments/run_dev_entity_feature_sensitivity.py \
  --config configs/dev_entity_feature_sensitivity.yaml \
  --allow-proposed-split
```

**E1 Methodology & Open Gates:**
- **Approved E1 Models (`horizon = 1`, `retail_price` only):** `naive`, `seasonal_naive` (`m = 52`), ONE statistical model (`arima` vs `ets` selected strictly inside the training window via development rolling origins), and `pooled_lgbm` (CPU-only, `random_seed = 42`, strictly pre-origin lagged/rolling/calendar features).
- **Non-Refit Protocol:** Parameters are fitted **once** on `train` (`0..259`); calibration and test origins advance state/lag features strictly from observed pre-origin values without refitting.
- **Open Decisions:** (1) Chronological split approval (`split_approved: false`, proposed `260/52/52`); (2) Pooled LightGBM entity identifier features (`O04` / `OM-5`, `include_entity_features: false` default preserved); (3) `MASE` scaling lag (`mase_scaling_lag: 1` per Project Bible p.18–19 vs seasonal lag `52` in earlier code).
- **Superseded Notice:** Earlier flat files in `results/forecasting/e1/` from `bea990a` (`horizon = 4`, 8 models, per-origin refit) are marked superseded in [results/forecasting/e1/SUPERSEDED_NOTICE.md](results/forecasting/e1/SUPERSEDED_NOTICE.md).

</details>

<details>
<summary><strong>Stages 7–9 &amp; D-06: Conformal Prediction, Market Regimes &amp; Sensitivity Experiments (PROPOSED PROTOCOL)</strong></summary>

#### Stage 7: Static Split Conformal Prediction (`E2`)
```bash
python experiments/run_static_conformal.py \
  --config configs/e2_static_conformal.yaml \
  --predictions-csv results/forecasting/e1/runs/<e1_run_id>/forecast_predictions.csv \
  --allow-proposed-split
```
Outputs in `results/uncertainty/static_conformal/runs/<run_id>/`: `calibration_residuals.csv`, `calibration_quantiles.csv`, `prediction_intervals.csv`, `uncertainty_metrics.csv`, `series_uncertainty_metrics.csv`, `exclusions.json`, `static_conformal_summary.md`, `prediction_intervals_sample_series.png`, `run_metadata.json`.

#### Pre-Test / Diagnostic D-06: Lower-Bound Sensitivity (`preserve_and_count` vs `zero_clipped`)
```bash
python experiments/run_conformal_lower_bound_sensitivity.py \
  --config configs/conformal_lower_bound_sensitivity.yaml \
  --predictions-csv results/forecasting/e1/runs/<e1_run_id>/forecast_predictions.csv \
  --source-metadata results/forecasting/e1/runs/<e1_run_id>/run_metadata.json \
  --allow-proposed-split
```

#### Stage 8: Regime-Conditional Uncertainty Evaluation (`E3 / G01`)
```bash
python experiments/run_regime_evaluation.py \
  --config configs/e3_regime_evaluation.yaml \
  --intervals-csv results/uncertainty/static_conformal/runs/<sc_run_id>/prediction_intervals.csv \
  --allow-proposed-split
```
Outputs in `results/regimes/regime_evaluation/runs/<run_id>/`: `regime_labels.csv`, `regime_thresholds.csv`, `regime_evaluation.csv`, `exclusions.json`, `regime_evaluation_summary.md`, `regime_coverage_comparison.png`, `regime_width_and_interval_score.png`, `run_metadata.json`.

#### Stage 9: Calibration-History Sensitivity Comparison (`E4B / G02`)
```bash
python experiments/run_calibration_history_comparison.py \
  --config configs/calibration_history_comparison.yaml \
  --predictions-csv results/forecasting/e1/runs/<e1_run_id>/forecast_predictions.csv \
  --source-metadata results/forecasting/e1/runs/<e1_run_id>/run_metadata.json \
  --allow-proposed-split
```
Outputs in `results/uncertainty/calibration_history/runs/<run_id>/`: `prediction_intervals_52w.csv`, `prediction_intervals_26w.csv`, `calibration_quantiles_52w.csv`, `calibration_quantiles_26w.csv`, `comparative_overall_metrics.csv`, `comparative_regime_metrics.csv`, `paired_series_comparison.csv`, `paired_quantile_differences.csv`, `exclusions.json`, `calibration_history_summary.md`, comparison PNG figures, `run_metadata.json`.

#### Stage 10: Adaptive Conformal Inference (`E5 / FR06`)
```bash
python experiments/run_adaptive_conformal.py \
  --config configs/e5_adaptive_conformal.yaml \
  --predictions-csv results/forecasting/e1/runs/<e1_run_id>/forecast_predictions.csv \
  --source-metadata results/forecasting/e1/runs/<e1_run_id>/run_metadata.json \
  --allow-proposed-split
```
Outputs in `results/uncertainty/adaptive_conformal/runs/<run_id>/`: `gamma_selection_results.csv`, `development_calibration_residuals.csv`, `development_gamma_validation.csv`, `static_prediction_intervals.csv`, `adaptive_prediction_intervals.csv`, `comparative_overall_metrics.csv`, `comparative_regime_metrics.csv`, `adaptive_state_traces.csv`, `saturation_diagnostics.json`, `exclusions.json`, `config_snapshot.yaml`, `run_metadata.json`, `e5_experiment_summary.md`.

</details>

---

## Automated Testing

All automated tests run on isolated synthetic datasets in temporary directories or verify saved artefacts read-only without modifying `data/raw/`, `data/processed/`, or historical results.

```bash
./.venv/bin/python -m pytest -v
```

- Covers data auditing, preprocessing leakage prevention, temporal discontinuity checks, panel completeness, EDA metrics, baseline forecasting algorithms, LightGBM booster artifact persistence (`<= 1e-10`), static conformal finite-sample math, regime classification, calibration-history controls, and standalone metric reconstruction (`test_saved_experiment_metric_reconstruction.py`).

---

## Methodological Decisions and Limitations

- **Chronological Split Approval & Prior 2019 Exposure:** The proposed `260 / 52 / 52` split remains unapproved (`split_approved: false`). Weekly `2019` test metrics have been inspected during diagnostic runs (`e1_...`, `sc_...`, `rg_...`, `ch_...`, `lb_...`), so `2019` cannot be treated as an untouched out-of-sample holdout and model tuning remains strictly restricted to `0..259`.
- **Conservative Missing-Value Preservation:** Preprocessing (`--missing-strategy preserve`) retains all `2,357` missing `mean_farmer_price` entries without imputation because missingness is systematic (`Anuradhapura`–`TOMATOES` and `Thambuththegama`–`TOMATOES` have `0/364` observed farmer prices; `Puttalam`–`TOMATOES` has `15/364`).
- **Sequential Weekly Indexing vs ISO Calendar Dates:** `week_start_date` is an ISO-8601 Monday proxy exhibiting a `14`-day jump between `2015-W52` (`2015-12-21`) and `2016-W01` (`2016-01-04`) because ISO year `2015` has `53` weeks while the source encodes `w1`–`w52` per year. Lag features and splits index on contiguous `sequential_index` (`0..363`).
- **Seasonal Calibration Composition Confounding (`E4B`):** The latest `26` calibration weeks (`286..311`) contain `69.23%` Maha weeks (`18 Maha / 8 Yala`) compared with `59.62%` (`31 Maha / 21 Yala`) across full `52` weeks (`260..311`), meaning `26w - 52w` shifts reflect both sample-size reduction and seasonal mix.
- **Statistical Significance Outstanding (`FR09`):** Because weekly agricultural prices across `168` series exhibit strong contemporaneous cross-sectional and serial correlation, inferential claims are withheld until the paired calendar-week block bootstrap (`docs/statistical_comparison_protocol.md`) is implemented.
- **Flagged Anomalies & Volatility Separation:** All `252` rows with `mean_farmer_price > retail_price` and Tukey `1.5 × IQR` extremes are flagged diagnostically without deletion. EDA separates within-series temporal volatility from cross-market dispersion and uses shared `34.9 LKR` histogram bin edges.

---

## Dataset Provenance and Attribution

- **Dataset:** Sri Lankan Weekly Vegetable Retail & Farmer Price Dataset ([`teamSynapse/sri-lanka-weekly-vegetable-retail-farmer-price-dataset`](https://huggingface.co/datasets/teamSynapse/sri-lanka-weekly-vegetable-retail-farmer-price-dataset))
- **Curators:** Ranuga Weerasekara, Heshan Nethmina, Manuja Ranathunga, Vinma Wettasinghe, and Dinithi Navodya — Department of Computer Science & Engineering, University of Moratuwa, Sri Lanka.
- **Dataset Licence:** Creative Commons Attribution 4.0 International (`CC-BY-4.0`) *(applies strictly to the source dataset, not project software licensing).*
- **Local Raw File:** `data/raw/sri-lanka-weekly-vegetable-retail-farmer-price-dataset.csv` (`6,077,460` bytes; SHA-256 `bf41410af704319d87edd0f06528337a0ae6ea7e6e9bc4848be4840109679578`). Never modified by any script.
- **Observed Coverage Note:** Measured `year` values in the downloaded CSV span `2013`–`2019` (`364` weeks, `w1`–`w52` per year). Any `2024` coverage referenced externally is absent from this file.

---

## AI-Assisted Development Disclosure

AI-assisted software engineering tools were used during development for modular code scaffolding, automated test drafting, documentation structuring, and technical code review under the student researcher's direction. All research design decisions, dataset inspections, experimental verification runs, and final code reviews remain the responsibility of the student author, who will align this statement with the university's formal declaration requirements upon submission.
