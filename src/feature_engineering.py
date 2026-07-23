"""Feature engineering: Attendance derivation, Pass/Fail target, feature selection, and scaling.

Feature *scaling* is defined here as a reusable function but is deliberately not
applied to the whole dataset in this module. Fitting a scaler before the
train/test split (Phase 5) would leak test-set statistics into training.
`scale_features` is meant to be called from src/train.py after the split,
fitting only on the training set.
"""

from pathlib import Path

import pandas as pd
from sklearn.preprocessing import StandardScaler

CLEAN_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "student_clean.csv"
FEATURES_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "student_features.csv"

FEATURE_COLUMNS = ["Study_Hours", "Attendance", "Previous_Grade", "Assignment_Score"]
TARGET_COLUMN = "Result"


def calculate_attendance(df: pd.DataFrame) -> pd.DataFrame:
    """Derive an Attendance percentage proxy from `absences`.

    The dataset has no true attendance record, so this approximates it as
    Attendance% = 100 - absences, clipped to [0, 100]. A simplification, but
    monotonically inverse to absences, bounded, and stable across datasets
    (0 absences always means 100%), unlike min-max scaling by the observed
    absence range which would shift meaning if the data changed.
    """
    df = df.copy()
    df["Attendance"] = (100 - df["absences"]).clip(lower=0, upper=100)
    return df


def generate_target(df: pd.DataFrame, pass_threshold: int = 10) -> pd.DataFrame:
    """Create the binary Result target: Pass (1) if G3 >= pass_threshold else Fail (0)."""
    df = df.copy()
    df[TARGET_COLUMN] = (df["G3"] >= pass_threshold).astype(int)
    return df


def select_features(df: pd.DataFrame) -> pd.DataFrame:
    """Rename and narrow the cleaned dataset down to the project's modeling columns."""
    df = df.rename(
        columns={
            "studytime": "Study_Hours",
            "G1": "Previous_Grade",
            "G2": "Assignment_Score",
        }
    )
    return df[FEATURE_COLUMNS + [TARGET_COLUMN]]


def build_feature_dataset(
    clean_path: Path = CLEAN_DATA_PATH, output_path: Path = FEATURES_DATA_PATH
) -> pd.DataFrame:
    """Run the full feature engineering pipeline and persist the result."""
    df = pd.read_csv(clean_path)
    df = calculate_attendance(df)
    df = generate_target(df)
    df = select_features(df)
    df.to_csv(output_path, index=False)
    return df


def scale_features(
    X_train: pd.DataFrame, X_test: pd.DataFrame, scaler: StandardScaler | None = None
) -> tuple[pd.DataFrame, pd.DataFrame, StandardScaler]:
    """Fit a StandardScaler on X_train only, transform both train and test.

    Fitting on train-only avoids leaking test-set mean/variance into the
    transformation. Call this from src/train.py, after the train/test split.
    """
    scaler = scaler or StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train), columns=X_train.columns, index=X_train.index
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test), columns=X_test.columns, index=X_test.index
    )
    return X_train_scaled, X_test_scaled, scaler


if __name__ == "__main__":
    features = build_feature_dataset()
    print(f"Feature dataset written to {FEATURES_DATA_PATH} — shape={features.shape}")
