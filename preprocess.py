from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler


@dataclass(frozen=True)
class PreprocessConfig:
    target: str
    test_size: float = 0.2
    random_state: int = 42
    missing_drop_threshold: float = 0.40
    outlier_iqr_k: float = 1.5
    corr_drop_threshold: float = 0.95


def _normalize_text_series(s: pd.Series) -> pd.Series:
    """
    Standardize text values: trim, collapse whitespace, remove special chars.
    Keeps letters/numbers/spaces/._+-/& (common in categories).
    """
    s2 = s.astype("string")
    s2 = s2.str.strip()
    s2 = s2.str.replace(r"\s+", " ", regex=True)
    s2 = s2.str.replace(r"[^0-9A-Za-z\s\.\_\+\-\/\&]", "", regex=True)
    s2 = s2.str.strip()
    return s2


def _standardize_gender_like(s: pd.Series) -> pd.Series:
    s2 = _normalize_text_series(s).str.lower()
    mapping = {
        "m": "male",
        "male": "male",
        "man": "male",
        "f": "female",
        "female": "female",
        "woman": "female",
        "other": "other",
        "nonbinary": "other",
        "non-binary": "other",
        "nb": "other",
        "prefer not to say": "unknown",
        "unknown": "unknown",
    }
    return s2.map(lambda x: mapping.get(x, x))


_EMP_LEN_RE = re.compile(r"^\s*(?P<num>\d+)\s*\+?\s*(?:years?|yrs?)\s*$", flags=re.IGNORECASE)


def _parse_employment_length(v: object) -> float:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return np.nan
    s = str(v).strip().lower()
    if s in {"", "nan", "none", "null", "n/a", "na", "unknown"}:
        return np.nan
    if s.startswith("<"):
        # "< 1 year" -> 0
        return 0.0
    if s.startswith("10+"):
        return 10.0
    m = _EMP_LEN_RE.match(s)
    if m:
        return float(m.group("num"))
    # Try to extract first number if present (e.g., "3 years 2 months")
    m2 = re.search(r"(\d+)", s)
    if m2:
        return float(m2.group(1))
    return np.nan


def _identify_feature_types(df: pd.DataFrame, target: str) -> tuple[list[str], list[str]]:
    features = [c for c in df.columns if c != target]
    numeric = [c for c in features if pd.api.types.is_numeric_dtype(df[c])]
    categorical = [c for c in features if c not in numeric]
    return numeric, categorical


def _drop_high_missing_columns(df: pd.DataFrame, threshold: float) -> tuple[pd.DataFrame, list[str]]:
    missing_frac = df.isna().mean()
    to_drop = missing_frac[missing_frac > threshold].index.tolist()
    return df.drop(columns=to_drop), to_drop


def _clean_inconsistent_text(df: pd.DataFrame, categorical_cols: Iterable[str]) -> pd.DataFrame:
    df = df.copy()
    for c in categorical_cols:
        if not pd.api.types.is_object_dtype(df[c]) and not pd.api.types.is_string_dtype(df[c]):
            continue

        name = c.lower()
        if any(k in name for k in ["gender", "sex"]):
            df[c] = _standardize_gender_like(df[c])
        else:
            df[c] = _normalize_text_series(df[c]).str.lower()

    # Convert employment length-like columns to numeric
    for c in list(df.columns):
        name = c.lower()
        if ("emp" in name and "len" in name) or ("employment" in name and "length" in name):
            df[c] = df[c].map(_parse_employment_length).astype("float32")
    return df


def _cap_outliers_iqr(df: pd.DataFrame, numeric_cols: Iterable[str], k: float) -> tuple[pd.DataFrame, dict[str, tuple[float, float]]]:
    """
    Cap numeric columns using IQR fences. Skips near-binary / very-low-unique columns.
    Returns (df_capped, caps_per_column).
    """
    df2 = df.copy()
    caps: dict[str, tuple[float, float]] = {}

    for c in numeric_cols:
        s = df2[c]
        if not pd.api.types.is_numeric_dtype(s):
            continue
        non_null = s.dropna()
        if non_null.empty:
            continue
        # Skip binary-ish columns (common for flags)
        if non_null.nunique() <= 3 and set(non_null.unique()).issubset({0, 1, 0.0, 1.0}):
            continue

        q1 = float(non_null.quantile(0.25))
        q3 = float(non_null.quantile(0.75))
        iqr = q3 - q1
        if iqr == 0:
            continue
        lo = q1 - k * iqr
        hi = q3 + k * iqr
        df2[c] = s.clip(lower=lo, upper=hi)
        caps[c] = (lo, hi)

    return df2, caps


def _apply_caps(df: pd.DataFrame, caps: dict[str, tuple[float, float]]) -> pd.DataFrame:
    df2 = df.copy()
    for c, (lo, hi) in caps.items():
        if c in df2.columns and pd.api.types.is_numeric_dtype(df2[c]):
            df2[c] = df2[c].clip(lower=lo, upper=hi)
    return df2


def _drop_highly_correlated_numeric(df: pd.DataFrame, numeric_cols: list[str], threshold: float) -> tuple[pd.DataFrame, list[str]]:
    """
    Drop one of each pair of highly correlated numeric features.
    Uses absolute Pearson correlation computed on available rows.
    """
    if not numeric_cols:
        return df, []

    corr = df[numeric_cols].corr(numeric_only=True).abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    to_drop = [col for col in upper.columns if any(upper[col] > threshold)]
    return df.drop(columns=to_drop), to_drop


def _infer_target_column(df: pd.DataFrame) -> str | None:
    candidates = [
        "target",
        "label",
        "y",
        "loan_status",
        "loanstatus",
        "default",
        "is_default",
        "approved",
        "loan_approved",
    ]
    lower_to_actual = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand in lower_to_actual:
            return lower_to_actual[cand]
    return None


def _encode_binary_target(y: pd.Series) -> pd.Series:
    """
    Ensure target is binary {0,1}. Tries common mappings.
    """
    if pd.api.types.is_numeric_dtype(y):
        uniq = sorted(pd.unique(y.dropna()))
        if len(uniq) == 2 and set(uniq) <= {0, 1}:
            return y.astype("int64")
        # If already 2 unique numeric values (e.g. {1,2} or {-1,1}), map to {0,1}
        if len(uniq) == 2:
            mapping = {uniq[0]: 0, uniq[1]: 1}
            return y.map(mapping).astype("int64")

    y2 = y.astype("string").str.strip().str.lower()
    mapping = {
        "y": 1,
        "yes": 1,
        "true": 1,
        "t": 1,
        "1": 1,
        "approved": 1,
        "fully paid": 1,
        "paid": 1,
        "good": 1,
        "no": 0,
        "n": 0,
        "false": 0,
        "f": 0,
        "0": 0,
        "rejected": 0,
        "default": 0,
        "charged off": 0,
        "bad": 0,
    }
    encoded = y2.map(mapping)
    if encoded.isna().any():
        # Fall back: if exactly 2 categories, label encode deterministically
        cats = sorted(pd.unique(y2.dropna()))
        if len(cats) == 2:
            m2 = {cats[0]: 0, cats[1]: 1}
            encoded = y2.map(m2)
    return encoded.astype("int64")


def build_preprocessor(
    X: pd.DataFrame,
    numeric_cols: list[str],
    categorical_cols: list[str],
    ordinal_schemas: dict[str, list[str]] | None = None,
) -> tuple[ColumnTransformer, list[str]]:
    ordinal_schemas = ordinal_schemas or {}
    ordinal_cols = [c for c in categorical_cols if c in ordinal_schemas]
    nominal_cols = [c for c in categorical_cols if c not in ordinal_cols]

    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    nominal_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    ordinal_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "ordinal",
                OrdinalEncoder(
                    categories=[ordinal_schemas[c] for c in ordinal_cols],
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
            ),
        ]
    )

    transformers = []
    if numeric_cols:
        transformers.append(("num", numeric_pipe, numeric_cols))
    if nominal_cols:
        transformers.append(("nom", nominal_pipe, nominal_cols))
    if ordinal_cols:
        transformers.append(("ord", ordinal_pipe, ordinal_cols))

    ct = ColumnTransformer(transformers=transformers, remainder="drop", verbose_feature_names_out=False)

    # Ask for pandas output so we can save clean CSVs with column names
    ct.set_output(transform="pandas")

    # Pre-compute feature names after fit with get_feature_names_out; placeholder for now
    return ct, ordinal_cols


def default_ordinal_schemas(df: pd.DataFrame) -> dict[str, list[str]]:
    """
    Heuristic ordinal schemas for common loan datasets.
    Extend this dict if your dataset uses different labels.
    """
    schemas: dict[str, list[str]] = {}
    lower = {c.lower(): c for c in df.columns}

    # Example: credit grade A < B < ... < G
    for key in ["grade", "credit_grade", "risk_grade"]:
        if key in lower:
            schemas[lower[key]] = list("ABCDEFG")

    # Education level
    for key in ["education", "education_level"]:
        if key in lower:
            schemas[lower[key]] = [
                "no high school",
                "high school",
                "some college",
                "bachelors",
                "masters",
                "phd",
            ]
    return schemas


def inspect(df: pd.DataFrame, target: str) -> None:
    print("=== 1) Initial Inspection ===")
    print(f"Shape: {df.shape}")
    print("\nColumns:")
    print(list(df.columns))
    print("\nDtypes:")
    print(df.dtypes.sort_index())
    print("\nFirst 5 rows:")
    print(df.head(5))
    num, cat = _identify_feature_types(df, target)
    print(f"\nNumerical features ({len(num)}): {num}")
    print(f"Categorical features ({len(cat)}): {cat}")


def preprocess(df: pd.DataFrame, cfg: PreprocessConfig) -> dict[str, object]:
    """
    Full preprocessing:
    - drop >40% missing columns
    - clean text / standardize inconsistencies
    - cap outliers with IQR
    - encode + scale via sklearn pipeline
    - remove highly correlated numeric features
    - binary target encoding
    - stratified train/test split
    """
    if cfg.target not in df.columns:
        raise ValueError(f"Target column '{cfg.target}' not found. Columns: {list(df.columns)}")

    # 2) Missing values: drop high-missing columns
    print("\n=== 2) Handle Missing Values ===")
    missing_counts = df.isna().sum().sort_values(ascending=False)
    print("Missing values per column:")
    print(missing_counts[missing_counts > 0])

    df2, dropped_missing = _drop_high_missing_columns(df, cfg.missing_drop_threshold)
    if dropped_missing:
        print(f"Dropped columns >{int(cfg.missing_drop_threshold*100)}% missing: {dropped_missing}")
    else:
        print("No columns dropped for high missingness.")

    # 3) Clean inconsistent data
    print("\n=== 3) Clean Inconsistent Data ===")
    num_cols, cat_cols = _identify_feature_types(df2, cfg.target)
    df2 = _clean_inconsistent_text(df2, cat_cols)
    # Recompute types after potential conversions (employment length, etc.)
    num_cols, cat_cols = _identify_feature_types(df2, cfg.target)
    print(f"Post-cleaning: {len(num_cols)} numeric, {len(cat_cols)} categorical features.")

    # 8) Target variable processing
    print("\n=== 8) Target Variable Processing ===")
    y = _encode_binary_target(df2[cfg.target])
    if set(pd.unique(y)) - {0, 1}:
        raise ValueError("Target encoding failed to produce binary {0,1}.")
    print("Target distribution (0/1):")
    print(y.value_counts(dropna=False).sort_index())

    X = df2.drop(columns=[cfg.target])
    num_cols, cat_cols = _identify_feature_types(df2, cfg.target)

    # 9) Train-test split (stratify if possible)
    print("\n=== 9) Train-Test Split ===")
    can_stratify = y.nunique(dropna=False) == 2
    strat = y if can_stratify else None
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=cfg.test_size,
        random_state=cfg.random_state,
        stratify=strat,
    )
    print(f"Split: train={X_train.shape}, test={X_test.shape}, stratified={can_stratify}")

    # 4) Outlier detection & treatment (IQR capping) - fit on train only to avoid leakage
    print("\n=== 4) Outlier Detection & Treatment ===")
    num_cols_train = [c for c in num_cols if c in X_train.columns]
    X_train_capped, outlier_caps = _cap_outliers_iqr(X_train, num_cols_train, cfg.outlier_iqr_k)
    X_test_capped = _apply_caps(X_test, outlier_caps)
    print(f"Capped outliers (IQR) in {len(outlier_caps)} numeric columns (fit on train).")

    # 7) Feature selection: drop highly correlated numeric features - fit on train only
    print("\n=== 7) Feature Selection (Correlation) ===")
    tmp = X_train_capped.copy()
    if num_cols_train:
        tmp[num_cols_train] = SimpleImputer(strategy="median").fit_transform(tmp[num_cols_train])
    _, dropped_corr = _drop_highly_correlated_numeric(tmp, num_cols_train, cfg.corr_drop_threshold)
    X_train_fs = X_train_capped.drop(columns=dropped_corr, errors="ignore")
    X_test_fs = X_test_capped.drop(columns=dropped_corr, errors="ignore")
    if dropped_corr:
        print(f"Dropped highly correlated numeric columns (>{cfg.corr_drop_threshold}) (fit on train): {dropped_corr}")
    else:
        print("No numeric columns dropped for high correlation.")

    # Recompute types after feature selection
    num_cols_fs = [c for c in X_train_fs.columns if pd.api.types.is_numeric_dtype(X_train_fs[c])]
    cat_cols_fs = [c for c in X_train_fs.columns if c not in num_cols_fs]

    # 5) Feature encoding + 6) Feature scaling (via pipeline)
    print("\n=== 5) Feature Encoding & 6) Feature Scaling ===")
    ord_schemas = default_ordinal_schemas(df2)
    preprocessor, ordinal_cols = build_preprocessor(X_train_fs, num_cols_fs, cat_cols_fs, ord_schemas)
    if ordinal_cols:
        print(f"Ordinal-encoded columns: {ordinal_cols}")
    nominal_cols = [c for c in cat_cols_fs if c not in ordinal_cols]
    print(f"One-hot columns: {nominal_cols}")

    # Fit on train only to avoid leakage
    X_train_p = preprocessor.fit_transform(X_train_fs)
    X_test_p = preprocessor.transform(X_test_fs)

    # 10) Final output checks
    print("\n=== 10) Final Output ===")
    if X_train_p.isna().any().any() or X_test_p.isna().any().any():
        raise RuntimeError("Missing values remain after preprocessing.")

    print(f"Final processed shapes: X_train={X_train_p.shape}, X_test={X_test_p.shape}")

    meta = {
        "config": cfg.__dict__,
        "dropped_columns_high_missing": dropped_missing,
        "dropped_columns_high_corr": dropped_corr,
        "outlier_caps_iqr": outlier_caps,
        "numeric_columns": num_cols_fs,
        "categorical_columns": cat_cols_fs,
        "ordinal_columns": ordinal_cols,
        "feature_names": list(X_train_p.columns),
    }

    return {
        "X_train": X_train_p,
        "X_test": X_test_p,
        "y_train": y_train.reset_index(drop=True),
        "y_test": y_test.reset_index(drop=True),
        "meta": meta,
    }


def _read_dataframe(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    if path.suffix.lower() in {".parquet"}:
        return pd.read_parquet(path)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    raise ValueError(f"Unsupported file type: {path.suffix}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Loan dataset preprocessing pipeline.")
    parser.add_argument("--input", required=True, help="Path to raw dataset file (csv/xlsx/parquet).")
    parser.add_argument(
        "--target",
        default=None,
        help="Target column name. If omitted, tries to infer common target names.",
    )
    parser.add_argument("--output-dir", default="data/processed", help="Directory to write outputs.")
    parser.add_argument("--test-size", type=float, default=0.2, help="Test size fraction (default 0.2).")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    in_path = Path(args.input)
    if not in_path.exists():
        raise FileNotFoundError(f"Input file not found: {in_path}")

    df = _read_dataframe(in_path)
    target = args.target or _infer_target_column(df)
    if not target:
        raise ValueError(
            "Could not infer target column. Re-run with --target <column_name>. "
            f"Columns: {list(df.columns)}"
        )

    cfg = PreprocessConfig(target=target, test_size=args.test_size, random_state=args.random_state)

    # 1) Initial inspection
    inspect(df, cfg.target)

    # Full preprocess
    result = preprocess(df, cfg)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    result["X_train"].to_csv(out_dir / "X_train.csv", index=False)
    result["X_test"].to_csv(out_dir / "X_test.csv", index=False)
    result["y_train"].to_csv(out_dir / "y_train.csv", index=False, header=[cfg.target])
    result["y_test"].to_csv(out_dir / "y_test.csv", index=False, header=[cfg.target])
    (out_dir / "meta.json").write_text(json.dumps(result["meta"], indent=2), encoding="utf-8")

    print("\nSaved outputs to:", str(out_dir.resolve()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

