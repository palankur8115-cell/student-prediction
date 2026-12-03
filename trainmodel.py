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
# 1. Features select karo

features = [
    "age",
    "studytime",
    "failures",
    "absences",
    "G1",
    "G2"
]

X = df[features]
Y = df["G3"]


# 2. Data split karo

from sklearn.model_selection import train_test_split

X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y,
    test_size=0.2,
    random_state=42
)


# 3. Different models import karo

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    ExtraTreesRegressor
)

from sklearn.model_selection import cross_val_score
from sklearn.metrics import r2_score, mean_absolute_error
import joblib


# 4. Models compare karo

models = {
    "Linear Regression": LinearRegression(),

    "Random Forest": RandomForestRegressor(
        n_estimators=200,
        random_state=42
    ),

    "Gradient Boosting": GradientBoostingRegressor(
        random_state=42
    ),

    "Extra Trees": ExtraTreesRegressor(
        n_estimators=200,
        random_state=42
    )
}


best_score = -float("inf")
best_model = None
best_name = None

for name, model in models.items():

    scores = cross_val_score(
        model, X_train, Y_train,
        cv=5,
        scoring="r2"
    )

    print(name, "CV R2:", scores.mean())

    if scores.mean() > best_score:
        best_score = scores.mean()
        best_model = model
        best_name = name


# 5. Best model train karo

best_model.fit(X_train, Y_train)

Y_pred = best_model.predict(X_test)


# 6. Result

print("\nBest Model:", best_name)

print("MAE:", mean_absolute_error(Y_test, Y_pred))

print("R2 Score:", r2_score(Y_test, Y_pred))


# 7. Model save karo

joblib.dump(
    {
        "model": best_model,
        "features": features
    },
    "student_model.pkl"
)

print("Model Saved Successfully!")


# Step 8: Feature Importance Visualization

if hasattr(best_model, "feature_importances_"):

    importance = best_model.feature_importances_

elif hasattr(best_model, "coef_"):

    importance = np.abs(best_model.coef_)

else:

    importance = None


if importance is not None:

    importance_df = pd.DataFrame({

        "Feature": features,

        "Importance": importance

    })

    importance_df = importance_df.sort_values(

        by="Importance",

        ascending=False

    )

    plt.figure(figsize=(8, 5))

    sns.barplot(

        data=importance_df,

        x="Importance",

        y="Feature"

    )

    plt.title("Student Performance Feature Importance")

    plt.xlabel("Importance Score")

    plt.ylabel("Student Features")

    plt.tight_layout()

    plt.show()

else:

    print("Feature Importance is not available")

# Step 9: Actual vs Predicted Marks Visualization

plt.figure(figsize=(8, 5))

plt.scatter(
    Y_test,
    Y_pred,
    alpha=0.7
)

plt.plot(
    [0, 20],
    [0, 20],
    linestyle="--"
)

plt.xlabel("Actual Marks")

plt.ylabel("Predicted Marks")

plt.title("Actual vs Predicted Student Marks")

plt.xlim(0, 20)

plt.ylim(0, 20)

plt.tight_layout()

plt.show()


