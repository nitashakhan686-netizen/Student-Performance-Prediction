"""Data cleaning: missing values, duplicates, outlier detection, dtype fixes, and encoding.

Produces data/student_clean.csv from the raw UCI data/student-mat.csv. Feature
selection down to the project's 4 modeling features + target happens later, in
feature_engineering.py (Phase 3) — this module cleans the *full* dataset.
"""

from pathlib import Path

import pandas as pd

RAW_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "student-mat.csv"
CLEAN_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "student_clean.csv"

# Columns whose IQR-based outliers are reported (not removed) — see module docstring.
NUMERIC_OUTLIER_COLS = ["age", "absences", "G1", "G2", "G3"]

# Two-level columns mapped directly to 0/1.
BINARY_MAPS = {
    "school": {"GP": 0, "MS": 1},
    "sex": {"F": 0, "M": 1},
    "address": {"U": 0, "R": 1},
    "famsize": {"LE3": 0, "GT3": 1},
    "Pstatus": {"T": 0, "A": 1},
    "schoolsup": {"no": 0, "yes": 1},
    "famsup": {"no": 0, "yes": 1},
    "paid": {"no": 0, "yes": 1},
    "activities": {"no": 0, "yes": 1},
    "nursery": {"no": 0, "yes": 1},
    "higher": {"no": 0, "yes": 1},
    "internet": {"no": 0, "yes": 1},
    "romantic": {"no": 0, "yes": 1},
}

# Multi-level nominal columns — one-hot encoded to avoid inventing false ordinal relationships.
NOMINAL_COLS = ["Mjob", "Fjob", "reason", "guardian"]


def load_raw_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the raw, semicolon-delimited UCI dataset."""
    return pd.read_csv(path, sep=";")


def report_missing_values(df: pd.DataFrame) -> pd.Series:
    """Count nulls per column. Verified zero in Phase 1 for this dataset; kept as an
    explicit check so the pipeline still behaves correctly if the input ever changes."""
    return df.isnull().sum()


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Median-impute numeric columns, mode-impute categorical columns. No-op on the
    current dataset (no missing values), included so the pipeline is not silently
    broken by a future data refresh that does have gaps."""
    df = df.copy()
    for col in df.columns:
        if df[col].isnull().any():
            if pd.api.types.is_numeric_dtype(df[col]):
                df[col] = df[col].fillna(df[col].median())
            else:
                df[col] = df[col].fillna(df[col].mode().iloc[0])
    return df


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Drop exact duplicate rows."""
    return df.drop_duplicates().reset_index(drop=True)


def detect_outliers_iqr(df: pd.DataFrame, columns: list[str] = NUMERIC_OUTLIER_COLS) -> pd.DataFrame:
    """Report (do not remove) rows outside 1.5 * IQR per column.

    Outliers here (e.g. very high absences, very low grades) are the at-risk
    students this project is meant to flag — removing them would bias the model
    away from the exact cases it needs to learn.
    """
    summary = []
    for col in columns:
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_outliers = int(((df[col] < lower) | (df[col] > upper)).sum())
        summary.append(
            {"column": col, "lower_bound": lower, "upper_bound": upper, "n_outliers": n_outliers}
        )
    return pd.DataFrame(summary)


def encode_binary_columns(df: pd.DataFrame, mapping: dict = BINARY_MAPS) -> pd.DataFrame:
    """Map two-level categorical columns to 0/1."""
    df = df.copy()
    for col, value_map in mapping.items():
        df[col] = df[col].map(value_map)
    return df


def encode_nominal_columns(df: pd.DataFrame, columns: list[str] = NOMINAL_COLS) -> pd.DataFrame:
    """One-hot encode multi-level nominal columns."""
    return pd.get_dummies(df, columns=columns, drop_first=False)


def clean_dataset(raw_path: Path = RAW_DATA_PATH, output_path: Path = CLEAN_DATA_PATH) -> pd.DataFrame:
    """Run the full cleaning pipeline and write the result to output_path."""
    df = load_raw_data(raw_path)
    df = handle_missing_values(df)
    df = remove_duplicates(df)
    df = encode_binary_columns(df)
    df = encode_nominal_columns(df)
    df.to_csv(output_path, index=False)
    return df


if __name__ == "__main__":
    cleaned = clean_dataset()
    print(f"Cleaned dataset written to {CLEAN_DATA_PATH} — shape={cleaned.shape}")
