# Loan Dataset Preprocessing

This workspace includes a production-style preprocessing script for **loan prediction (binary classification)**.

## What it does (high level)

- Initial inspection (shape, dtypes, preview, numeric vs categorical)
- Missing values
  - Drop columns with **> 40%** missing values
  - Median imputation for numeric, mode imputation for categorical (inside the sklearn pipeline)
- Cleaning
  - Standardize/normalize text categories (case/whitespace/special characters)
  - Standardize gender-like columns
  - Convert employment length strings (e.g., `"10+ years"`, `"< 1 year"`) to numeric
- Outliers
  - IQR-based capping for numeric features
- Encoding & scaling
  - One-hot encoding for nominal categorical variables
  - Ordinal encoding for a few common ordinal columns (if present)
  - StandardScaler for numeric features
- Feature selection
  - Drop highly correlated numeric features (absolute correlation > 0.95)
- Target processing
  - Ensures the target is binary `{0,1}`
- Train/test split
  - 80/20 with stratification when possible

## How to run

1) Put your raw dataset file (CSV/XLSX/Parquet) into this folder (or reference it by path).

2) Install dependencies:

```bash
pip install -r requirements.txt
```

3) Run preprocessing:

```bash
python preprocess.py --input "path/to/your_dataset.csv" --target "loan_status"
```

If you omit `--target`, the script tries to infer common target names.

## Outputs

The script writes:

- `data/processed/X_train.csv`
- `data/processed/X_test.csv`
- `data/processed/y_train.csv`
- `data/processed/y_test.csv`
- `data/processed/meta.json` (feature names + dropped columns + caps)

