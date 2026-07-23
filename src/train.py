"""Model training: Decision Tree, Random Forest, Logistic Regression baselines.

Scope is deliberately limited to Phase 5 of the project plan: train/test split
and fitting each model with starting hyperparameters. Hyperparameter tuning,
cross-validation, and full evaluation (metrics, confusion matrix, ROC) happen
in Phase 6 (evaluate.py) — this keeps training and evaluation separated.
"""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.feature_engineering import (
    FEATURE_COLUMNS,
    FEATURES_DATA_PATH,
    TARGET_COLUMN,
    scale_features,
)

RANDOM_STATE = 42
TEST_SIZE = 0.2
MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "best_model.pkl"


def load_features(path: Path = FEATURES_DATA_PATH) -> pd.DataFrame:
    """Load the Phase 3 feature-engineered dataset."""
    return pd.read_csv(path)


def split_data(
    df: pd.DataFrame, test_size: float = TEST_SIZE, random_state: int = RANDOM_STATE
):
    """Stratified train/test split.

    stratify=y keeps the Pass/Fail ratio consistent between train and test —
    without it, an unlucky split could leave the test set with a noticeably
    different (and misleading) class balance than training.
    """
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)


def get_models(random_state: int = RANDOM_STATE) -> dict:
    """Baseline models with starting hyperparameters — no tuning yet (Phase 6)."""
    return {
        "Decision Tree": DecisionTreeClassifier(random_state=random_state),
        "Random Forest": RandomForestClassifier(random_state=random_state),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=random_state),
    }


def train_models(X_train: pd.DataFrame, y_train: pd.Series, models: dict | None = None) -> dict:
    """Fit each model in `models` on the training data, returning the fitted models."""
    models = models or get_models()
    for model in models.values():
        model.fit(X_train, y_train)
    return models


def run_training_pipeline(features_path: Path = FEATURES_DATA_PATH) -> dict:
    """Full Phase 5 pipeline: load -> split -> scale -> train.

    Returns everything Phase 6 needs for evaluation (fitted models, the scaled
    train/test splits, and the fitted scaler).
    """
    df = load_features(features_path)
    X_train, X_test, y_train, y_test = split_data(df)
    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)
    models = train_models(X_train_scaled, y_train)
    return {
        "models": models,
        "X_train": X_train_scaled,
        "X_test": X_test_scaled,
        "y_train": y_train,
        "y_test": y_test,
        "scaler": scaler,
    }


def save_model(
    model,
    scaler: StandardScaler,
    model_name: str,
    feature_columns: list[str] = FEATURE_COLUMNS,
    path: Path = MODEL_PATH,
) -> None:
    """Persist the fitted model bundled with its fitted scaler, feature order,
    and name.

    Bundling all of this into one dict (rather than separate model/scaler
    files) avoids a mismatched pair ever being loaded together by accident,
    and keeps the artifact to the single models/best_model.pkl file the
    project structure specifies. Including `model_name` lets any downstream
    consumer (predict.py, the Phase 8 app) report which algorithm produced a
    given prediction without hardcoding a name that could go stale after a
    retrain swaps in a different winner.
    """
    bundle = {
        "model": model,
        "scaler": scaler,
        "feature_columns": feature_columns,
        "model_name": model_name,
    }
    joblib.dump(bundle, path)


if __name__ == "__main__":
    result = run_training_pipeline()
    print(
        f"Trained {len(result['models'])} models on {len(result['X_train'])} rows; "
        f"holding out {len(result['X_test'])} for evaluation."
    )
