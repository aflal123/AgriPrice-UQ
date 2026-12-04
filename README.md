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

An initial structural audit (`Dataset Audit v0.1`) has been executed on the public Sri Lankan vegetable price dataset (`teamSynapse/sri-lanka-weekly-vegetable-retail-farmer-price-dataset` on Hugging Face). Per repository data-management rules, raw dataset files in `data/raw/` are excluded from version control via `.gitignore`, while the generated audit artefacts are preserved under `results/audits/`:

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

Place the dataset CSV in `data/raw/` (ignored by git) and run:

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
- `preprocessing_report.json` — full validation, missingness analysis, plausibility flags, and checksums
- `preprocessing_log.csv` — step-by-step transformation log
