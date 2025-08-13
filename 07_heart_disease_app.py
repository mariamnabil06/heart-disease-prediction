import streamlit as st
import pandas as pd
import numpy as np
import joblib
import seaborn as sns
import matplotlib.pyplot as plt


# Load the trained model
model = joblib.load("final_model.pkl")
trained_cols = model.feature_names_in_

# App setup
st.set_page_config(page_title="Heart Disease Predictor", layout="centered")
st.image("https://cdn-icons-png.flaticon.com/512/833/833472.png", width=80)
st.title("💓 Heart Disease Prediction App")
st.markdown("Use this simple tool to assess the likelihood of heart disease based on clinical inputs.")

# --- User Input ---
st.header("🧾 Patient Information")

age = st.number_input("Age", min_value=1, max_value=120, value=45)
sex = st.selectbox("Sex", ["Male", "Female"])
cp = st.selectbox("Chest Pain Type (0 = Typical, 1 = Atypical, 2 = Non-anginal, 3 = Asymptomatic)", [0, 1, 2, 3])
trestbps = st.slider("Resting Blood Pressure (mm Hg)", 80, 200, 120)
chol = st.slider("Cholesterol Level (mg/dl)", 100, 600, 250)
fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl? (1 = Yes, 0 = No)", [0, 1])
restecg = st.selectbox("Resting ECG Results (0 = Normal, 1 = Abnormal, 2 = Probable LVH)", [0, 1, 2])
thalach = st.slider("Maximum Heart Rate Achieved", 60, 250, 150)
exang = st.selectbox("Exercise Induced Angina (1 = Yes, 0 = No)", [0, 1])
oldpeak = st.slider("ST Depression (Oldpeak)", 0.0, 6.0, 1.0, step=0.1)
slope = st.selectbox("Slope of ST Segment (0 = Downsloping, 1 = Flat, 2 = Upsloping)", [0, 1, 2])
ca = st.selectbox("Number of Major Vessels (0–4)", [0, 1, 2, 3, 4])
thal = st.selectbox("Thalassemia (1 = Normal, 2 = Fixed Defect, 3 = Reversible Defect)", [0, 1, 2, 3])

# Convert inputs
sex = 1 if sex == "Male" else 0

# Prepare input
input_data = pd.DataFrame([[
    age, sex, cp, trestbps, chol, fbs, restecg,
    thalach, exang, oldpeak, slope, ca, thal
]], columns=[
    'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
    'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal'
])

# One-hot encode categorical variables
input_data = pd.get_dummies(input_data)

# Ensure input has all trained columns
for col in trained_cols:
    if col not in input_data.columns:
        input_data[col] = 0

# Reorder columns
input_data = input_data[trained_cols]

# --- Prediction ---
# 📍 مكان الإضافة: تحت آخر جزء من التوقع (prediction)

# --- 📊 بيانات مرئية (Visualization) ---
st.markdown("---")
st.subheader("📊 Heart Disease Insights")

# تحميل الداتا لو مش موجودة
import os
if os.path.exists("cleaned_heart.csv"):
    df = pd.read_csv("cleaned_heart.csv")

    # 1️⃣ توزيع الهدف (المرض / لا مرض)
    st.markdown("### 💓 Heart Disease Distribution")
    fig1, ax1 = plt.subplots()
    sns.countplot(x='target', data=df, ax=ax1)
    ax1.set_title("Target Distribution (0 = No Disease, 1 = Disease)")
    ax1.set_xlabel("Target")
    ax1.set_ylabel("Count")
    st.pyplot(fig1)

    # 2️⃣ Correlation Heatmap
    st.markdown("### 🧠 Feature Correlation Heatmap")
    fig2, ax2 = plt.subplots(figsize=(10, 8))
    sns.heatmap(df.corr(), annot=True, cmap="coolwarm", ax=ax2)
    st.pyplot(fig2)
else:
    st.warning("📂 cleaned_heart.csv not found. Please make sure the file exists to view charts.")



