# AgriPrice-UQ

**Reusable Regime-Aware, Uncertainty-Calibrated and Explainable Framework for Agricultural Price Forecasting in Sri Lanka**

## Current Milestone: Dataset Audit v0.1

Dataset Audit v0.1 provides a reusable data inspection module (`src/agriprice_uq/data/audit.py`) and CLI script (`experiments/run_dataset_audit.py`) to inspect any user-supplied CSV dataset without modifying the original file.

Implemented capabilities:
- Load a CSV dataset using `pandas`
- Report dataset dimensions (row and column counts)
- Display column names and data types
- Calculate per-column and overall missing-value counts and percentages
- Identify completely duplicated rows
- Generate basic numerical descriptive statistics
- Save structured audit results to a JSON report
- Handle missing files, empty datasets, and invalid inputs gracefully

## Real-Data Audit Evidence

An initial structural audit (`Dataset Audit v0.1`) has been executed on the public Sri Lankan vegetable price dataset (`teamSynapse/sri-lanka-weekly-vegetable-retail-farmer-price-dataset` on Hugging Face, stored under `data/raw/`), with generated audit artefacts saved under `results/audits/`:

- `results/audits/dataset_audit.json` — machine-readable JSON audit report (`61,152` rows × `16` columns, `0` duplicate rows)
- `results/audits/dataset_summary.md` — structured summary of schema, missingness, numerical statistics, provenance, and limitations
- `results/audits/data_quality_report.csv` — column-level data quality table

Automated unit and CLI tests in `tests/test_dataset_audit.py` continue to use isolated synthetic datasets only.

## Installation (Python 3.12)

Activate the existing virtual environment and install the package in editable mode with development dependencies:

```bash
source .venv/bin/activate
pip install -e ".[dev]"
```

## Running the Dataset Audit

Using the dataset CSV in `data/raw/`:

```bash
python experiments/run_dataset_audit.py \
  --input data/raw/sri-lanka-weekly-vegetable-retail-farmer-price-dataset.csv \
  --output-dir results/audits \
  --report-name dataset_audit.json
```

Optional flags:
- `-i`, `--input`: Path to the input CSV file (required)
- `-o`, `--output-dir`: Directory where the JSON report is saved (default: `results/audits`)
- `--report-name`: Optional output JSON filename (defaults to `<csv_stem>_audit.json`)

## Running Automated Tests

```bash
pytest
```

## Milestone 3: Data Preprocessing Pipeline

The reusable preprocessing module (`src/agriprice_uq/data/preprocessing.py`) and CLI script (`experiments/run_preprocessing.py`) validate, clean, and structure the raw dataset without modifying `data/raw/`.

```bash
python experiments/run_preprocessing.py \
  --input data/raw/sri-lanka-weekly-vegetable-retail-farmer-price-dataset.csv \
  --output-dir data/processed \
  --missing-strategy preserve
```

Generated artefacts under `data/processed/`:
- `agricultural_prices_cleaned.csv` — cleaned and chronologically sorted panel (`61,152` rows × `19` columns)
- `preprocessing_report.json` — full validation, missingness analysis, temporal step diagnostics, plausibility flags, and raw SHA-256 checksums
- `preprocessing_log.csv` — step-by-step transformation log

Key preprocessing decisions & caveats:
- Default missing-value strategy is `preserve` (no imputation), retaining all `2,357` missing `mean_farmer_price` entries because missingness is systematic (including two 100%-missing series: `Anuradhapura`–`TOMATOES` and `Thambuththegama`–`TOMATOES`) and avoiding future-to-past data leakage.
- `week_start_date` is derived as the ISO-8601 Monday for `(year, week_number)`, which exhibits a 14-day step between `2015-w52` (`2015-12-21`) and `2016-w1` (`2016-01-04`) because ISO year 2015 has 53 weeks while the raw CSV encodes `w1`–`w52` per year.
- `252` observations where `mean_farmer_price > retail_price` are flagged in `preprocessing_report.json` and retained without modification for domain investigation.

## Temporal Analysis (Increment 1)

The temporal coverage and continuity module (`src/agriprice_uq/data/temporal.py`) and CLI script (`experiments/run_temporal_analysis.py`) validate temporal fields, construct a 0-based sequential index `(year - base_year) * 52 + (week_number - 1)` without inserting artificial observations, detect missing/duplicate weekly periods across the complete expected range, and compare sequential steps with derived ISO-8601 `week_start_date` intervals.

```bash
python experiments/run_temporal_analysis.py \
  --input data/processed/agricultural_prices_cleaned.csv \
  --output-dir results/eda
```

Generated artefact under `results/eda/`:
- `temporal_coverage_report.json` — covers `2013`–`2019` (`364` observed weekly periods, `0` aggregate missing periods, `0` duplicate panel keys, contiguous sequential index `0..363`, and `1` irregular 14-day ISO calendar transition between `2015-W52` and `2016-W01`).

> **Scope Caveat:** Aggregate temporal coverage (`364` observed periods across the dataset) does **not** establish per-series panel completeness or price availability across individual `(retail_market, vegetable_type)` series.
