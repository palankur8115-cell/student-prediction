import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

st.title("Student Performance Prediction")
st.write("Enter student details to predict Final Grade (G3)")

URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00320/student-mat.csv"
df = pd.read_csv(URL, sep=";")

features = ["school","sex","age","address","famsize","Pstatus","Medu","Fedu","Mjob","Fjob","reason","guardian","traveltime","studytime","failures","schoolsup","famsup","paid","activities","nursery","higher","internet","romantic","famrel","freetime","goout","Dalc","Walc","health","absences","G1","G2"]
X = pd.get_dummies(df[features], drop_first=True)
y = df["G3"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LinearRegression()
model.fit(X_train, y_train)

st.sidebar.header("Enter Student Details")
school = st.sidebar.selectbox("School", ["GP","MS"])
sex = st.sidebar.selectbox("Gender", ["F","M"])
age = st.sidebar.slider("Age", 15, 22, 17)
address = st.sidebar.selectbox("Address", ["U","R"])
famsize = st.sidebar.selectbox("Family Size", ["LE3","GT3"])
Pstatus = st.sidebar.selectbox("Parent Status", ["T","A"])
Medu = st.sidebar.slider("Mother Education (0-4)", 0, 4, 2)
Fedu = st.sidebar.slider("Father Education (0-4)", 0, 4, 2)
Mjob = st.sidebar.selectbox("Mother Job", ["teacher","health","services","at_home","other"])
Fjob = st.sidebar.selectbox("Father Job", ["teacher","health","services","at_home","other"])
reason = st.sidebar.selectbox("Reason", ["home","reputation","course","other"])
guardian = st.sidebar.selectbox("Guardian", ["mother","father","other"])
traveltime = st.sidebar.slider("Travel Time (1-4)", 1, 4, 1)
studytime = st.sidebar.slider("Study Time (1-4)", 1, 4, 2)
failures = st.sidebar.slider("Failures", 0, 3, 0)
schoolsup = st.sidebar.selectbox("School Support", ["yes","no"])
famsup = st.sidebar.selectbox("Family Support", ["yes","no"])
paid = st.sidebar.selectbox("Paid Classes", ["yes","no"])
activities = st.sidebar.selectbox("Activities", ["yes","no"])
nursery = st.sidebar.selectbox("Nursery", ["yes","no"])
higher = st.sidebar.selectbox("Wants Higher Education", ["yes","no"])
internet = st.sidebar.selectbox("Internet", ["yes","no"])
romantic = st.sidebar.selectbox("Romantic", ["yes","no"])
famrel = st.sidebar.slider("Family Relation (1-5)", 1, 5, 4)
freetime = st.sidebar.slider("Free Time (1-5)", 1, 5, 3)
goout = st.sidebar.slider("Going Out (1-5)", 1, 5, 3)
Dalc = st.sidebar.slider("Workday Alcohol (1-5)", 1, 5, 1)
Walc = st.sidebar.slider("Weekend Alcohol (1-5)", 1, 5, 1)
health = st.sidebar.slider("Health (1-5)", 1, 5, 3)
absences = st.sidebar.slider("Absences", 0, 30, 0)
G1 = st.sidebar.slider("G1 Marks", 0, 20, 10)
G2 = st.sidebar.slider("G2 Marks", 0, 20, 10)

if st.button("Predict Final Grade (G3)"):
    user_data = pd.DataFrame([{
        "school":school,"sex":sex,"age":age,"address":address,"famsize":famsize,
        "Pstatus":Pstatus,"Medu":Medu,"Fedu":Fedu,"Mjob":Mjob,"Fjob":Fjob,
        "reason":reason,"guardian":guardian,"traveltime":traveltime,"studytime":studytime,
        "failures":failures,"schoolsup":schoolsup,"famsup":famsup,"paid":paid,
        "activities":activities,"nursery":nursery,"higher":higher,"internet":internet,
        "romantic":romantic,"famrel":famrel,"freetime":freetime,"goout":goout,
        "Dalc":Dalc,"Walc":Walc,"health":health,"absences":absences,"G1":G1,"G2":G2
    }])
    user_data = pd.get_dummies(user_data)
    user_data = user_data.reindex(columns=X.columns, fill_value=0)
    pred = model.predict(user_data)[0]
    st.success(f"Predicted Final Grade (G3): {pred:.2f} / 20")

st.subheader("Model Performance")
y_pred = model.predict(X_test)
st.write(f"MSE: {mean_squared_error(y_test, y_pred):.2f}")
st.write(f"R2 Score: {r2_score(y_test, y_pred):.2f}")
# st.write(f"MSE: ...")
#    st.write(f"R2 Score: ...")
