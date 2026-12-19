import joblib
import pandas as pd
import streamlit as st

#Streamlit
st.title("Salary Prediction")

scaler = joblib.load("scaler.pkl")
model = joblib.load("salary_model.pkl")
feature_cols = joblib.load("feature_columns.pkl")

age = st.number_input("Age", min_value=18, max_value=70, value=28)
exp = st.number_input("Years of Experience", min_value=0.0, max_value=45.0, value=3.0, step=0.5)

# Human-readable labels mapped to your ordinal encoding
edu_map = {
    "High School": 0,
    "Bachelor's": 1,
    "Master's": 2,
    "PhD": 3,
}
edu_label = st.selectbox("Education Level", list(edu_map.keys()))
edu = edu_map[edu_label]

gender = st.selectbox("Gender", ["Female", "Male"])
job_level = st.selectbox("Job Level", ["Junior / Entry", "Mid", "Senior / Manager"])

# Build 1-row DataFrame matching exact training columns
input_df = pd.DataFrame(0.0, index=[0], columns=feature_cols)

if "Age" in input_df.columns:
    input_df["Age"] = age
if "Years of Experience" in input_df.columns:
    input_df["Years of Experience"] = exp
if "Education Level" in input_df.columns:
    input_df["Education Level"] = edu

# Gender one-hot (adjust if your column is named differently)
if "Gender_Male" in input_df.columns and gender == "Male":
    input_df["Gender_Male"] = 1.0

# Job level one-hot (matches the column names from your feature importance chart)
job_col_map = {
    "Junior / Entry": "Job_Level_Junior/Entry",
    "Mid": "Job_Level_Mid",
    "Senior / Manager": "Job_Level_Senior/Manager",
}
selected_job_col = job_col_map[job_level]
if selected_job_col in input_df.columns:
    input_df[selected_job_col] = 1.0

if st.button("Predict Salary"):
    input_scaled = scaler.transform(input_df)
    pred = model.predict(input_scaled)[0]
    st.success(f"Estimated Salary: {pred:,.2f}")