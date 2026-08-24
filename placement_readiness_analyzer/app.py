from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from readiness import readiness_breakdown, recommendations


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "readiness_model.joblib"

st.set_page_config(page_title="Placement Readiness Analyzer", page_icon="🎯", layout="wide")
st.title("🎯 Placement Readiness Analyzer")
st.caption("Understand your preparation, find weak areas and get a focused seven-day plan.")
st.info("Educational prototype: the included ML model uses synthetic data. Its probability is experimental, not a hiring guarantee.")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


with st.sidebar:
    st.header("Student profile")
    cgpa = st.slider("CGPA", 4.0, 10.0, 7.5, 0.1)
    dsa = st.number_input("DSA problems solved", 0, 1000, 150, 10)
    coding = st.slider("Coding test score", 0, 100, 60)
    aptitude = st.slider("Aptitude score", 0, 100, 60)
    communication = st.slider("Communication score", 0.0, 10.0, 6.0, 0.5)
    technical = st.slider("Technical score", 0, 100, 60)
    resume = st.slider("Resume score", 0.0, 10.0, 6.0, 0.5)
    projects = st.number_input("Projects", 0, 10, 2)
    internships = st.number_input("Internships", 0, 5, 0)
    certifications = st.number_input("Certifications", 0, 15, 2)
    mocks = st.number_input("Mock interviews", 0, 20, 1)
    hours = st.slider("Study hours per week", 0, 60, 15)
    consistency = st.slider("Consistency score", 0.0, 10.0, 6.0, 0.5)
    backlogs = st.number_input("Active backlogs", 0, 10, 0)
    assess = st.button("Analyze readiness", type="primary", use_container_width=True)

profile = {
    "cgpa": cgpa,
    "dsa_problems_solved": dsa,
    "coding_test_score": coding,
    "aptitude_score": aptitude,
    "communication_score": communication,
    "technical_score": technical,
    "resume_score": resume,
    "projects_count": projects,
    "internships_count": internships,
    "certifications_count": certifications,
    "mock_interviews": mocks,
    "study_hours_weekly": hours,
    "consistency_score": consistency,
    "backlogs": backlogs,
}

if not assess:
    st.subheader("How it works")
    st.write("Complete your profile in the sidebar and select **Analyze readiness**. You will receive a transparent score, skill chart, experimental model estimate and an action plan.")
else:
    result = readiness_breakdown(profile)
    bundle = load_model()
    frame = pd.DataFrame([profile])[bundle["features"]]
    probability = float(bundle["model"].predict_proba(frame)[0, 1]) * 100

    left, middle, right = st.columns(3)
    left.metric("Readiness score", f"{result['score']}/100")
    middle.metric("Readiness level", result["level"])
    right.metric("Experimental placement estimate", f"{probability:.1f}%")

    chart_data = pd.DataFrame({
        "Area": [key.replace("_percent", "").replace("_score", "").replace("_", " ").title() for key in result["skills"]],
        "Score": list(result["skills"].values()),
    }).set_index("Area")
    st.subheader("Skill breakdown")
    st.bar_chart(chart_data, horizontal=True)

    st.subheader("Your focused action plan")
    for index, item in enumerate(recommendations(profile, result["skills"]), start=1):
        st.write(f"**{index}.** {item}")

    st.subheader("Score calculation")
    st.caption("Coding 25% · Aptitude 20% · Technical 20% · Communication 15% · Resume 10% · Consistency 10%")
