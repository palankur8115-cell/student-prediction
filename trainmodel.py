import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
df=pd.read_csv("dataset/student-mat.csv",sep=";")
print(df.head())
print(df.shape)
print("Missing Values:")
print(df.isnull().sum())
print("Duplicated")
print(df.duplicated().sum())

print("Data Visualation ")
plt.figure(figsize=(8,5))
plt.hist(df["G3"],bins=10,edgecolor="black")
plt.title("Student final grade Distribution")
plt.xlabel("Final Marks(G3)")
plt.show()

# Step 6: Correlation Analysis

# Select Numerical Columns
numeric_df = df.select_dtypes(include=np.number)

# Calculate Correlation
correlation = numeric_df.corr()

print("Correlation with Final Grade (G3):")

print(correlation['G3'].sort_values(ascending=False))

# Create Heatmap

plt.figure(figsize=(12, 8))

plt.imshow(correlation, cmap='coolwarm', aspect='auto')

plt.colorbar()

plt.xticks(
    range(len(correlation.columns)),
    correlation.columns,
    rotation=90
)

plt.yticks(
    range(len(correlation.columns)),
    correlation.columns
)

plt.title("Student Performance Correlation Heatmap")

plt.tight_layout()

plt.show()

X=df.drop("G3",axis=1)
Y=df["G3"]

X=pd.get_dummies(X,drop_first=True)
from sklearn.model_selection import train_test_split

X_train,X_test,Y_train,Y_test=train_test_split(X,Y,test_size=0.2,random_state=42)

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np
import streamlit as st


# 1. Model banao
model = LinearRegression()

# 2. Model ko train karo
model.fit(X_train, Y_train)

# 3. Test data pe predict karo
Y_pred = model.predict(X_test)

# 4. Result dekho
print("MAE:", mean_absolute_error(Y_test, Y_pred))
print("RMSE:", np.sqrt(mean_squared_error(Y_test, Y_pred)))
print("R2 Score:", r2_score(Y_test, Y_pred))


st.title("Student Performance Prediction")

st.write("MAE:", mean_absolute_error(Y_test, Y_pred))
st.write("RMSE:", np.sqrt(mean_squared_error(Y_test, Y_pred)))
st.write("R2 Score:", r2_score(Y_test, Y_pred))

# Graph - Actual vs Predicted
fig, ax = plt.subplots()
ax.scatter(Y_test, Y_pred, alpha=0.5)
ax.plot([Y_test.min(), Y_test.max()], [Y_test.min(), Y_test.max()], 'r--')
ax.set_xlabel("Actual Marks (G3)")
ax.set_ylabel("Predicted Marks (G3)")
ax.set_title("Actual vs Predicted")
st.pyplot(fig)