# ==============================================
# AI-ML Assignment 1
# Medical Insurance Cost Prediction
# Multiple Linear Regression
# ==============================================

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# -----------------------------
# Task 1 : Data Understanding
# -----------------------------

df = pd.read_csv("insurance.csv")

print("First Five Records\n")
print(df.head())

print("\nNumerical Features:")
print(df.select_dtypes(include=['int64', 'float64']).columns.tolist())

print("\nCategorical Features:")
print(df.select_dtypes(include=['object']).columns.tolist())

print("\nTarget Variable:")
print("charges")

# -----------------------------
# Task 2 : Data Preprocessing
# -----------------------------

print("\nMissing Values:")
print(df.isnull().sum())

encoder = LabelEncoder()

df["sex"] = encoder.fit_transform(df["sex"])
df["smoker"] = encoder.fit_transform(df["smoker"])
df["region"] = encoder.fit_transform(df["region"])

X = df.drop("charges", axis=1)
y = df["charges"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# -----------------------------
# Task 3 : Model Development
# -----------------------------

model = LinearRegression()

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

# -----------------------------
# Task 4 : Evaluation
# -----------------------------

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

r2 = r2_score(y_test, y_pred)

print("\nModel Performance")
print("---------------------------")

print("Mean Absolute Error :", mae)
print("Mean Squared Error  :", mse)
print("R2 Score            :", r2)

# Scatter Plot

plt.figure(figsize=(7,6))

plt.scatter(y_test, y_pred)

plt.xlabel("Actual Charges")

plt.ylabel("Predicted Charges")

plt.title("Actual vs Predicted Charges")

plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    color="red"
)

plt.tight_layout()

plt.savefig("actual_vs_predicted.png")

plt.show()

print("\nObservations:")
print("1. Model predicts insurance charges reasonably well.")
print("2. Smoking, BMI and Age significantly affect insurance cost.")
print("3. Some prediction error still exists because Linear Regression assumes linear relationships.")
