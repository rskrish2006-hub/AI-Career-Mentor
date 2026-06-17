import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(page_title="AI Career Mentor", page_icon="🎯", layout="wide")

np.random.seed(42)
data = []

for _ in range(500):
    cgpa = np.random.uniform(5, 10)
    projects = np.random.randint(0, 8)
    internships = np.random.randint(0, 4)
    dsa = np.random.randint(20, 101)
    aptitude = np.random.randint(20, 101)
    communication = np.random.randint(20, 101)
    certifications = np.random.randint(0, 6)

    score = (
        cgpa * 8
        + projects * 5
        + internships * 8
        + dsa * 0.25
        + aptitude * 0.2
        + communication * 0.15
        + certifications * 4
    )

    placed = 1 if score >= 105 else 0
    data.append([cgpa, projects, internships, dsa, aptitude, communication, certifications, placed])

df = pd.DataFrame(
    data,
    columns=[
        "CGPA",
        "Projects",
        "Internships",
        "DSA Score",
        "Aptitude Score",
        "Communication Score",
        "Certifications",
        "Placed",
    ],
)

X = df.drop("Placed", axis=1)
y = df["Placed"]

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X, y)

st.title("🎯 AI Career Mentor & Placement Predictor")
st.write("Predict placement chances, analyze skill gaps, and get career recommendations.")

col1, col2 = st.columns(2)

with col1:
    cgpa = st.slider("CGPA", 5.0, 10.0, 7.5, 0.1)
    projects = st.slider("Number of Projects", 0, 10, 3)
    internships = st.slider("Internships", 0, 5, 1)
    certifications = st.slider("Certifications", 0, 8, 2)

with col2:
    dsa = st.slider("DSA Score", 0, 100, 60)
    aptitude = st.slider("Aptitude Score", 0, 100, 65)
    communication = st.slider("Communication Score", 0, 100, 70)

input_data = pd.DataFrame(
    [[cgpa, projects, internships, dsa, aptitude, communication, certifications]],
    columns=X.columns,
)

prediction = model.predict(input_data)[0]
probability = model.predict_proba(input_data)[0][1] * 100

st.divider()

m1, m2, m3 = st.columns(3)

m1.metric("Placement Probability", f"{probability:.1f}%")
m2.metric("Prediction", "Likely Placed" if prediction == 1 else "Needs Improvement")

profile_score = (
    cgpa * 8
    + projects * 4
    + internships * 7
    + dsa * 0.25
    + aptitude * 0.20
    + communication * 0.15
    + certifications * 3
)

if profile_score >= 130:
    package = "10-15 LPA"
elif profile_score >= 115:
    package = "8-12 LPA"
elif profile_score >= 100:
    package = "5-8 LPA"
elif profile_score >= 85:
    package = "3-5 LPA"
else:
    package = "Needs Improvement"

m3.metric("Expected Package Range", package)

st.divider()

st.subheader("📌 Skill Gap Analysis")

weak_skills = []

if dsa < 70:
    weak_skills.append("DSA")
if aptitude < 70:
    weak_skills.append("Aptitude")
if communication < 70:
    weak_skills.append("Communication")
if projects < 3:
    weak_skills.append("Projects")
if internships < 1:
    weak_skills.append("Internships")
if certifications < 2:
    weak_skills.append("Certifications")

if weak_skills:
    st.warning("Improve these areas: " + ", ".join(weak_skills))
else:
    st.success("Great profile! Your placement readiness is strong.")

st.subheader("💼 Recommended Career Roles")

roles = []

if projects >= 3 and dsa >= 60:
    roles.append("Full Stack Developer")
if dsa >= 75 and aptitude >= 70:
    roles.append("Software Developer")
if projects >= 2 and communication >= 70:
    roles.append("Frontend Developer")
if certifications >= 2 and aptitude >= 65:
    roles.append("Data Analyst")

if not roles:
    roles.append("Build more projects and improve DSA first")

for role in roles:
    st.write("✅", role)

st.subheader("📊 Feature Importance")

importance = pd.DataFrame(
    {
        "Feature": X.columns,
        "Importance": model.feature_importances_,
    }
).sort_values(by="Importance", ascending=False)

st.bar_chart(importance.set_index("Feature"))