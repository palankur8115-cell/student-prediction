import streamlit as st
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
# Load trained model
# Initialize Prediction History

if "history" not in st.session_state:
    st.session_state.history = []
saved = joblib.load("student_model.pkl")
df=pd.read_csv("dataset/student-mat.csv", sep=';')
model = saved["model"]
features = saved["features"]

# App Title
st.title("Student Performance Prediction 🎓")

st.write("Predict Student Final Marks (G3)")

st.header("📊 Model Performance")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Best Model", "Gradient Boosting")

with col2:
    st.metric("MAE", "1.10")

with col3:
    st.metric("R² Score", "0.8526")

st.header("Student Performance Detail")

st.subheader("Enter Student Details")

age = st.number_input("Student Age", 15, 25, 17)

studytime = st.selectbox(
    "Study Time",
    [1, 2, 3, 4]
)

failures = st.selectbox(
    "Past Failures",
    [0, 1, 2, 3]
)

absences = st.number_input(
    "Absences",
    min_value=0,
    max_value=100,
    value=0
)

G1 = st.number_input(
    "First Period Marks (G1)",
    0, 20, 10
)

G2 = st.number_input(
    "Second Period Marks (G2)",
    0, 20, 10
)

if st.button("Predict Marks"):
    input_data=pd.DataFrame([[age,studytime,failures,absences,G1,G2]],columns=features)
    prediction=model.predict(input_data)[0]
    prediction = max(0, min(20, prediction))
    st.session_state["history"].append({
        "Age": age,
        "Study Time": studytime,
        "Failures": failures,
        "Absences": absences,
        "G1 Marks": G1,
        "G2 Marks": G2,
        "Predicted Marks": round(prediction, 2),
        "Status": "PASS" if prediction >= 10 else "FAIL"
    })


    input_data = pd.DataFrame(
        [[age, studytime, failures, absences, G1, G2]],
        columns=features
    )

    prediction = model.predict(input_data)[0]
    prediction = max(0, min(20, prediction))

    st.success(f"Predicted Final Marks: {prediction:.2f}/20")

    if prediction >= 10:
        st.success("Student Status: PASS")
    else:
        st.error("Student Status: FAIL")


st.header("📊 Student Data Analysis")

st.subheader("1. Final Grade Distribution")

st.bar_chart(df["G3"].value_counts().sort_index())

st.subheader("2. Study Time vs Final Grade")

study_data = df.groupby("studytime")["G3"].mean()
st.line_chart(study_data)

st.subheader("3. Absences vs Final Grade")

absence_data = df.groupby("absences")["G3"].mean()
st.line_chart(absence_data)


st.header("🤖 Model Analysis")

st.subheader("Best Machine Learning Model")
st.info("Gradient Boosting Regressor")

st.subheader("Model Evaluation Metrics")

col1, col2 = st.columns(2)

with col1:
    st.metric("Mean Absolute Error (MAE)", "1.10")

with col2:
    st.metric("R2 Score", "0.8526")

st.success("Model trained and evaluated successfully!")

# Prediction History

st.divider()

st.header("📋 Prediction History")

if st.session_state.history:

    history_df = pd.DataFrame(st.session_state.history)

    st.dataframe(history_df, use_container_width=True)

    csv = history_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download Prediction History",
        data=csv,
        file_name="student_prediction_history.csv",
        mime="text/csv"
    )

else:
    st.info("No prediction history available yet.")


