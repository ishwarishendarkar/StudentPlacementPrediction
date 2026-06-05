import streamlit as st
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import csv
import os

from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import CountVectorizer

from resume_parser import (
    extract_text_from_pdf,
    extract_skills
)

# =====================================
# Load Model and Dataset
# =====================================

model = pickle.load(
    open(
        "model.pkl",
        "rb"
    )
)

data = pd.read_csv(
    "data/placement.csv"
)

feature_data = pd.read_csv(
    "data/feature_importance.csv"
)

# =====================================
# Streamlit Config
# =====================================

st.set_page_config(
    page_title="AI Recruitment Intelligence Platform",
    page_icon="🎓",
    layout="wide"
)

# =====================================
# Title
# =====================================

st.title(
    "🎓 AI Recruitment Intelligence Platform"
)

st.write(
    "Machine Learning + Resume Analysis + Placement Intelligence"
)

st.divider()

# =====================================
# Sidebar Inputs
# =====================================

st.sidebar.header(
    "📋 Student Information"
)

cgpa = st.sidebar.number_input(
    "CGPA",
    min_value=0.0,
    max_value=10.0,
    value=7.0
)

internships = st.sidebar.number_input(
    "Internships",
    min_value=0,
    value=1
)

projects = st.sidebar.number_input(
    "Projects",
    min_value=0,
    value=1
)

communication = st.sidebar.slider(
    "Communication Skills",
    1,
    10,
    6
)

certifications = st.sidebar.number_input(
    "Certifications",
    min_value=0,
    value=1
)

hackathons = st.sidebar.number_input(
    "Hackathons",
    min_value=0,
    value=0
)

leadership = st.sidebar.selectbox(
    "Leadership Experience",
    ["No", "Yes"]
)

leadership_value = 1 if leadership == "Yes" else 0

st.divider()

# =====================================
# Resume Upload
# =====================================

st.subheader(
    "📄 Upload Resume"
)

uploaded_file = st.file_uploader(
    "Upload Resume PDF",
    type=["pdf"]
)

detected_skills = []

python_value = 0
sql_value = 0
ml_value = 0
dsa_value = 0

resume_text = ""

if uploaded_file is not None:

    resume_text = extract_text_from_pdf(
        uploaded_file
    )

    detected_skills = extract_skills(
        resume_text
    )

    st.success(
        "Resume Uploaded Successfully"
    )

    st.write(
        "### 🔍 Detected Skills"
    )

    st.write(
        detected_skills
    )

    # Convert Skills to ML Features

    if "python" in detected_skills:
        python_value = 1

    if "sql" in detected_skills:
        sql_value = 1

    if "machine learning" in detected_skills:
        ml_value = 1

    if "dsa" in detected_skills:
        dsa_value = 1

    # Resume Score

    resume_score = len(
        detected_skills
    )

    st.metric(
        "Resume Skill Score",
        resume_score
    )

st.divider()

# =====================================
# Job Description Matching
# =====================================

st.subheader(
    "📝 Job Description Matching"
)

job_description = st.text_area(
    "Paste Job Description"
)

if uploaded_file is not None and job_description != "":

    documents = [
        resume_text,
        job_description
    ]

    cv = CountVectorizer()

    matrix = cv.fit_transform(
        documents
    )

    similarity = cosine_similarity(
        matrix
    )

    match_score = similarity[0][1] * 100

    st.metric(
        "Resume Match Score",
        f"{match_score:.2f}%"
    )

    # Missing Skills

    jd_text = job_description.lower()

    missing_skills = []

    important_skills = [

        "python",
        "sql",
        "machine learning",
        "deep learning",
        "power bi",
        "excel",
        "dsa"

    ]

    for skill in important_skills:

        if skill in jd_text and skill not in detected_skills:

            missing_skills.append(
                skill
            )

    if len(missing_skills) > 0:

        st.warning(
            f"Missing Skills: {missing_skills}"
        )

    else:

        st.success(
            "Excellent Resume Match"
        )

st.divider()

# =====================================
# Student Profile
# =====================================

st.subheader(
    "📋 Student Profile Summary"
)

col1, col2, col3 = st.columns(3)

with col1:

    st.metric(
        "CGPA",
        cgpa
    )

with col2:

    st.metric(
        "Internships",
        internships
    )

with col3:

    st.metric(
        "Projects",
        projects
    )

st.write(
    f"Communication Score: {communication}/10"
)

st.write(
    f"Certifications: {certifications}"
)

st.write(
    f"Hackathons: {hackathons}"
)

st.write(
    f"Leadership Experience: {leadership}"
)

st.divider()

# =====================================
# Prediction Section
# =====================================

if st.button(
    "Predict Placement"
):

    features = np.array(
        [[
            cgpa,
            internships,
            projects,
            communication,
            python_value,
            sql_value,
            ml_value,
            dsa_value,
            certifications,
            hackathons,
            leadership_value
        ]]
    )

    prediction = model.predict(
        features
    )

    probability = model.predict_proba(
        features
    )[0][1]

    percentage = probability * 100

    st.subheader(
        "📊 Placement Prediction"
    )

    st.progress(
        int(percentage)
    )

    st.metric(
        "Placement Probability",
        f"{percentage:.2f}%"
    )

    # Placement Status

    if percentage >= 80:

        st.success(
            "✅ Highly Likely to be Placed"
        )

    elif percentage >= 60:

        st.success(
            "✅ Likely to be Placed"
        )

    elif percentage >= 40:

        st.warning(
            "⚠ Moderate Placement Chances"
        )

    else:

        st.error(
            "❌ Placement Risk"
        )

    # =====================================
    # Explainable AI Insights
    # =====================================

    st.subheader(
        "🧠 AI Insights"
    )

    insights = []

    if cgpa >= 8:
        insights.append(
            "High CGPA positively impacted prediction"
        )

    if internships >= 2:
        insights.append(
            "Internship experience improved placement chances"
        )

    if ml_value == 1:
        insights.append(
            "Machine Learning skills increased technical score"
        )

    if dsa_value == 1:
        insights.append(
            "DSA skills improved placement probability"
        )

    if communication < 5:
        insights.append(
            "Low communication score negatively affected prediction"
        )

    for insight in insights:

        st.info(
            insight
        )

    # =====================================
    # Company Recommendations
    # =====================================

    st.subheader(
        "🏢 Company Recommendations"
    )

    if percentage >= 85:

        st.success(
            "Google, Microsoft, Amazon"
        )

    elif percentage >= 70:

        st.success(
            "Infosys, TCS, Accenture"
        )

    elif percentage >= 60:

        st.success(
            "Cognizant, Capgemini, Wipro"
        )

    else:

        st.warning(
            "Focus on improving skills before placements"
        )

    # =====================================
    # Skill Gap Analysis
    # =====================================

    st.subheader(
        "📌 Skill Gap Analysis"
    )

    recommendations = []

    if python_value == 0:
        recommendations.append("Learn Python")

    if sql_value == 0:
        recommendations.append("Learn SQL")

    if ml_value == 0:
        recommendations.append("Learn Machine Learning")

    if dsa_value == 0:
        recommendations.append("Practice DSA")

    if communication < 6:
        recommendations.append("Improve communication skills")

    if len(recommendations) == 0:

        st.success(
            "Strong placement profile detected"
        )

    else:

        for item in recommendations:

            st.warning(
                item
            )

# =====================================
# Dashboard
# =====================================

st.divider()

st.subheader(
    "📈 Placement Analytics Dashboard"
)

col1, col2, col3 = st.columns(3)

# Placement Distribution

with col1:

    fig1, ax1 = plt.subplots()

    placement_counts = data["Placed"].value_counts()

    placement_counts.index = [
        "Placed",
        "Not Placed"
    ]

    placement_counts.plot(
        kind="bar",
        color=["green", "red"],
        ax=ax1
    )

    ax1.set_title(
        "Placement Distribution"
    )

    st.pyplot(
        fig1
    )

# CGPA Distribution

with col2:

    fig2, ax2 = plt.subplots()

    data["CGPA"].hist(
        ax=ax2
    )

    ax2.set_title(
        "CGPA Distribution"
    )

    st.pyplot(
        fig2
    )

# Pie Chart

with col3:

    fig3, ax3 = plt.subplots()

    data["Placed"].value_counts().plot(
        kind="pie",
        autopct="%1.1f%%",
        colors=["green", "red"],
        ax=ax3
    )

    ax3.set_ylabel("")

    ax3.set_title(
        "Placement Ratio"
    )

    st.pyplot(
        fig3
    )

# =====================================
# Feature Importance Graph
# =====================================

st.divider()

st.subheader(
    "🧠 ML Feature Importance"
)

fig4, ax4 = plt.subplots()

ax4.barh(
    feature_data["Feature"],
    feature_data["Importance"]
)

ax4.set_xlabel(
    "Importance"
)

ax4.set_title(
    "Feature Impact on Placement"
)

st.pyplot(
    fig4
)