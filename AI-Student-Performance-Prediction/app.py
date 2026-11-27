"""Streamlit dashboard for student performance and placement prediction."""
from pathlib import Path
import pickle
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.pkl"
DATA_PATH = BASE_DIR / "students.csv"

st.set_page_config(page_title="Student Placement Predictor", page_icon="🎓", layout="wide")

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        # Train the model automatically on first launch.
        import subprocess, sys
        subprocess.run([sys.executable, str(BASE_DIR / "train_model.py")], check=True)
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)

model = load_model()
data = pd.read_csv(DATA_PATH)

st.title("🎓 AI-Based Student Performance & Placement Prediction")
st.caption("A learning/demo project using a Random Forest machine-learning model.")
st.info("Demo notice: The included dataset is small and illustrative. Predictions are not real hiring decisions and should not be used to judge students.")

tab1, tab2 = st.tabs(["🔍 Predict placement", "📊 Dataset insights"])

with tab1:
    st.subheader("Enter student details")
    c1, c2 = st.columns(2)
    with c1:
        cgpa = st.slider("CGPA", 0.0, 10.0, 7.5, 0.1)
        attendance = st.slider("Attendance (%)", 0, 100, 80)
    with c2:
        aptitude = st.slider("Aptitude score (%)", 0, 100, 70)
        skills = st.slider("Technical skills score (%)", 0, 100, 70)

    if st.button("Predict placement", type="primary"):
        sample = pd.DataFrame([[cgpa, attendance, aptitude, skills]],
                              columns=["CGPA", "Attendance", "Aptitude", "Technical_Skills"])
        prediction = int(model.predict(sample)[0])
        probability = float(model.predict_proba(sample)[0][1])
        if prediction == 1:
            st.success(f"Model prediction: Placement likely (estimated model probability: {probability:.1%})")
        else:
            st.warning(f"Model prediction: Placement less likely (estimated model probability: {probability:.1%})")
        st.caption("This is a model estimate from illustrative training data, not a guarantee.")
        suggestions = []
        if cgpa < 7.0: suggestions.append("Work on core subjects and improve academic consistency.")
        if attendance < 75: suggestions.append("Try to maintain attendance above 75%.")
        if aptitude < 65: suggestions.append("Practice quantitative, logical-reasoning and verbal aptitude.")
        if skills < 65: suggestions.append("Build practical skills through projects and coding practice.")
        if suggestions:
            st.markdown("**Suggested improvement areas**")
            for item in suggestions:
                st.write("• " + item)
        else:
            st.write("Good work! Continue building projects and preparing for interviews.")

with tab2:
    st.subheader("Sample dataset overview")
    a, b, c = st.columns(3)
    a.metric("Students in sample", len(data))
    b.metric("Placed labels", int(data["Placement"].sum()))
    c.metric("Not placed labels", int((data["Placement"] == 0).sum()))
    st.write("Average values in the illustrative dataset")
    st.bar_chart(data[["CGPA", "Attendance", "Aptitude", "Technical_Skills"]].mean())
    st.write("Dataset preview")
    st.dataframe(data, use_container_width=True)
    st.caption("Placement: 1 = placed label; 0 = not placed label. These are sample labels created for demonstrating the workflow.")
