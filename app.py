import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

# Train model in background
df = pd.read_csv("student_performance.csv")
df = df.dropna()
df['Extracurricular_Activities'] = df['Extracurricular_Activities'].map({'Yes': 1, 'No': 0})

features = ['Hours_Studied','Previous_Scores','Sleep_Hours','Tutoring_Sessions','Extracurricular_Activities']
X = df[features]
y = df['Exam_Score']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LinearRegression()
model.fit(X_train, y_train)

# ── Web App UI ──
st.title("🎓 Student Exam Score Predictor")
st.write("Fill in the details below to predict the exam score!")

hours = st.slider("📚 Hours Studied per week", 1, 20, 7)
prev_score = st.slider("📝 Previous Exam Score", 40, 100, 75)
sleep = st.slider("😴 Sleep Hours per day", 4, 10, 7)
tutoring = st.slider("👨‍🏫 Tutoring Sessions per month", 0, 10, 2)
extra = st.selectbox("⚽ Extracurricular Activities?", ["Yes", "No"])

extra_encoded = 1 if extra == "Yes" else 0

if st.button("🔮 Predict Score"):
    input_data = pd.DataFrame([{
        'Hours_Studied': hours,
        'Previous_Scores': prev_score,
        'Sleep_Hours': sleep,
        'Tutoring_Sessions': tutoring,
        'Extracurricular_Activities': extra_encoded
    }])
    prediction = model.predict(input_data)[0]
    st.success(f"🎯 Predicted Exam Score: **{prediction:.2f}**")
    
    if prediction >= 70:
        st.balloons()
        st.write("🌟 Great performance expected!")
    elif prediction >= 60:
        st.write("📈 Good performance — keep studying!")
    else:
        st.write("💪 Need more effort — try studying more hours!")