"""Streamlit prediction app.

A teacher enters a student's Attendance, Study Hours, Previous Grade, and
Assignment Score, and gets a Pass/Fail prediction with probability — the
Phase 8 deployment of the model trained and saved in earlier phases.
"""

import streamlit as st

from src.predict import load_model, predict
from src.train import MODEL_PATH
from src.utils import FAIL_COLOR, PASS_COLOR

st.set_page_config(page_title="Student Performance Prediction", page_icon="🎓")


@st.cache_resource
def get_model_bundle():
    return load_model()


st.title("Student Performance Prediction")
st.write(
    "Enter a student's attendance, study habits, and recent grades to predict "
    "whether they're on track to pass the final exam or at risk of failing."
)

if not MODEL_PATH.exists():
    st.error(
        f"No trained model found at `{MODEL_PATH}`. Run the project notebook "
        "(`notebooks/EDA.ipynb`) through Phase 7 first to train and save a model."
    )
    st.stop()

bundle = get_model_bundle()
st.caption(f"Model in use: **{bundle['model_name']}**")

col1, col2 = st.columns(2)
with col1:
    study_hours = st.select_slider(
        "Study Hours (weekly)",
        options=[1, 2, 3, 4],
        value=2,
        format_func=lambda x: {1: "< 2 hours", 2: "2-5 hours", 3: "5-10 hours", 4: "> 10 hours"}[x],
    )
    attendance = st.slider("Attendance (%)", min_value=0, max_value=100, value=90)
with col2:
    previous_grade = st.slider("Previous Grade (0-20)", min_value=0, max_value=20, value=11)
    assignment_score = st.slider("Assignment Score (0-20)", min_value=0, max_value=20, value=11)

if st.button("Predict", type="primary"):
    student = {
        "Study_Hours": study_hours,
        "Attendance": attendance,
        "Previous_Grade": previous_grade,
        "Assignment_Score": assignment_score,
    }
    result = predict(student, bundle=bundle)

    if result["prediction"] == "Pass":
        st.markdown(f"<h2 style='color:{PASS_COLOR}'>Prediction: PASS</h2>", unsafe_allow_html=True)
    else:
        st.markdown(
            f"<h2 style='color:{FAIL_COLOR}'>Prediction: FAIL (at risk)</h2>", unsafe_allow_html=True
        )

    st.progress(result["pass_probability"])
    st.caption(
        f"Pass probability: {result['pass_probability'] * 100:.1f}% | "
        f"Fail probability: {result['fail_probability'] * 100:.1f}%"
    )
