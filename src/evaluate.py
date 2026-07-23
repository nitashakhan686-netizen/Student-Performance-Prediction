"""Model evaluation: metrics, confusion matrix, ROC/AUC, cross-validation, comparison.

Precision/recall/F1 are computed with Fail (0) as the class of interest — the
project's goal is catching at-risk students before the final exam, so a false
negative (predicting Pass for a student who actually fails) is the costly
error, not the reverse. ROC-AUC is reported too and is unaffected by this
choice, since it's symmetric regardless of which class is called "positive."
"""

from __future__ import annotations

import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FAIL_LABEL = 0
PASS_LABEL = 1


def evaluate_model(model, X_test, y_test) -> dict:
    """Accuracy, per-class precision/recall/F1, and ROC-AUC for one fitted model."""
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "fail_precision": precision_score(y_test, y_pred, pos_label=FAIL_LABEL, zero_division=0),
        "fail_recall": recall_score(y_test, y_pred, pos_label=FAIL_LABEL, zero_division=0),
        "fail_f1": f1_score(y_test, y_pred, pos_label=FAIL_LABEL, zero_division=0),
        "pass_precision": precision_score(y_test, y_pred, pos_label=PASS_LABEL, zero_division=0),
        "pass_recall": recall_score(y_test, y_pred, pos_label=PASS_LABEL, zero_division=0),
        "pass_f1": f1_score(y_test, y_pred, pos_label=PASS_LABEL, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_proba),
    }


def get_confusion_matrix(model, X_test, y_test):
    """Confusion matrix with rows/columns ordered [Fail, Pass] for readable axes."""
    y_pred = model.predict(X_test)
    return confusion_matrix(y_test, y_pred, labels=[FAIL_LABEL, PASS_LABEL])


def get_roc_curve(model, X_test, y_test):
    """FPR, TPR, thresholds for plotting one model's ROC curve."""
    y_proba = model.predict_proba(X_test)[:, 1]
    return roc_curve(y_test, y_proba)


def cross_validate_model(model, X_train_raw, y_train, cv: int = 5) -> dict:
    """5-fold CV accuracy on the training set only.

    Scaling is fit fresh inside each fold via Pipeline, so no fold's validation
    slice ever influences another fold's scaling — avoids leaking information
    across folds the way a single pre-fit scaler would.
    """
    pipeline = make_pipeline(StandardScaler(), clone(model))
    scores = cross_val_score(pipeline, X_train_raw, y_train, cv=cv, scoring="accuracy")
    return {"cv_accuracy_mean": scores.mean(), "cv_accuracy_std": scores.std()}


def compare_models(
    models: dict, X_train_raw, X_test, y_train, y_test, cv: int = 5
) -> pd.DataFrame:
    """Full comparison table: one row per model, every metric as a column."""
    rows = {}
    for name, model in models.items():
        row = evaluate_model(model, X_test, y_test)
        row.update(cross_validate_model(model, X_train_raw, y_train, cv=cv))
        rows[name] = row
    return pd.DataFrame(rows).T


def select_best_model(comparison_df: pd.DataFrame) -> str:
    """Best model by Fail-class recall first (catch the most at-risk students),
    breaking ties with Fail-class F1, then ROC-AUC (ranking quality across all
    thresholds), then CV accuracy mean (stability across folds).

    A tie through all four columns falls back to row order — unlikely in
    practice, but `kind="stable"` keeps that fallback deterministic rather than
    dependent on the sort algorithm's default tie behavior.
    """
    ranked = comparison_df.sort_values(
        by=["fail_recall", "fail_f1", "roc_auc", "cv_accuracy_mean"],
        ascending=False,
        kind="stable",
    )
    return ranked.index[0]
