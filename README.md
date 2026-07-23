# Student Performance Prediction

Predicts whether a student will **Pass** or **Fail** their final examination, using
early-warning signals a teacher would actually have on hand: attendance, study habits,
and prior grades. Built on the UCI "Student Performance" dataset (`student-mat.csv`).

## Problem

Teachers often can't tell which students are at risk until it's too late — after the
final exam. This project trains a binary classifier that flags at-risk students early,
using:

- **Attendance** (derived from `absences`)
- **Study Hours** (`studytime`)
- **Previous Grade** (`G1`)
- **Assignment Score** (`G2`)

Target: `Result` = Pass (1) if `G3 >= 10`, else Fail (0).

## Project status

Being built in phases. Currently: **Phase 1 — Dataset Collection & Understanding**.

## Project structure

```
├── data/               raw and cleaned datasets
├── notebooks/          exploratory analysis (EDA.ipynb)
├── src/                pipeline modules (preprocess, feature_engineering, train, evaluate, predict, utils)
├── models/             serialized best model (.pkl)
├── reports/            generated figures and result tables
├── app.py              Streamlit prediction app (added in a later phase)
├── main.py             pipeline entry point
└── requirements.txt
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

Place `student-mat.csv` (UCI Student Performance dataset, math course) into `data/`
before running the notebook.

## Algorithms compared

Decision Tree, Random Forest, Logistic Regression — evaluated on accuracy, precision,
recall, F1, confusion matrix, ROC-AUC, and cross-validation score.
