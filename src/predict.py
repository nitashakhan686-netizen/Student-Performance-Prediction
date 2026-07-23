"""Load the saved best model and predict Pass/Fail for new student data."""

from pathlib import Path

import joblib
import pandas as pd

from src.train import MODEL_PATH


def load_model(path: Path = MODEL_PATH) -> dict:
    """Load the {model, scaler, feature_columns} bundle saved by train.save_model."""
    return joblib.load(path)


def predict(student: dict, bundle: dict | None = None) -> dict:
    """Predict Pass/Fail and both class probabilities for one student.

    `student` keys must match the project's 4 features: Study_Hours,
    Attendance, Previous_Grade, Assignment_Score.
    """
    bundle = bundle or load_model()
    model, scaler, feature_columns = bundle["model"], bundle["scaler"], bundle["feature_columns"]

    X = pd.DataFrame([student])[feature_columns]
    X_scaled = pd.DataFrame(scaler.transform(X), columns=feature_columns)
    prediction = model.predict(X_scaled)[0]
    proba = model.predict_proba(X_scaled)[0]

    return {
        "prediction": "Pass" if prediction == 1 else "Fail",
        "pass_probability": round(float(proba[1]), 4),
        "fail_probability": round(float(proba[0]), 4),
    }


def predict_batch(students: pd.DataFrame, bundle: dict | None = None) -> pd.DataFrame:
    """Predict Pass/Fail and probabilities for a DataFrame of students at once."""
    bundle = bundle or load_model()
    model, scaler, feature_columns = bundle["model"], bundle["scaler"], bundle["feature_columns"]

    X = students[feature_columns]
    X_scaled = pd.DataFrame(scaler.transform(X), columns=feature_columns, index=X.index)
    predictions = model.predict(X_scaled)
    probas = model.predict_proba(X_scaled)

    result = students.copy()
    result["prediction"] = ["Pass" if p == 1 else "Fail" for p in predictions]
    result["pass_probability"] = probas[:, 1].round(4)
    result["fail_probability"] = probas[:, 0].round(4)
    return result


if __name__ == "__main__":
    sample_student = {
        "Study_Hours": 2,
        "Attendance": 85,
        "Previous_Grade": 11,
        "Assignment_Score": 10,
    }
    print(predict(sample_student))
