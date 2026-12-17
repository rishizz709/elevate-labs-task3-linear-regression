
import os
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Create folders
os.makedirs("data", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

print("=" * 55)
print("ELEVATE LABS - TASK 3: LINEAR REGRESSION")
print("=" * 55)

# 1. Load dataset
dataset = load_diabetes(as_frame=True)
df = dataset.frame.copy()

df.to_csv("data/diabetes_dataset.csv", index=False)

print("\n1. DATASET INFORMATION")
print("Dataset shape:", df.shape)
print(df.head())
print("\nMissing values:", df.isnull().sum().sum())

# 2. Simple Linear Regression
print("\n2. SIMPLE LINEAR REGRESSION")

X_simple = df[["bmi"]]
y = df["target"]

X_train_s, X_test_s, y_train_s, y_test_s = train_test_split(
    X_simple, y, test_size=0.2, random_state=42
)

simple_model = LinearRegression()
simple_model.fit(X_train_s, y_train_s)

simple_predictions = simple_model.predict(X_test_s)

print("Feature: BMI")
print("Coefficient:", simple_model.coef_[0])
print("Intercept:", simple_model.intercept_)

# Evaluate simple regression
simple_metrics = {
    "Model": "Simple Linear Regression",
    "MAE": mean_absolute_error(y_test_s, simple_predictions),
    "MSE": mean_squared_error(y_test_s, simple_predictions),
    "R2": r2_score(y_test_s, simple_predictions)
}

# Simple regression visualization
plot_data = pd.DataFrame({
    "BMI": X_test_s["bmi"],
    "Actual": y_test_s,
    "Predicted": simple_predictions
}).sort_values("BMI")

plt.figure(figsize=(9, 6))
plt.scatter(plot_data["BMI"], plot_data["Actual"],
            label="Actual values")
plt.plot(plot_data["BMI"], plot_data["Predicted"],
         color="red", label="Regression line")

plt.xlabel("BMI")
plt.ylabel("Disease Progression")
plt.title("Simple Linear Regression")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("outputs/simple_regression.png", dpi=300)
plt.close()

# 3. Multiple Linear Regression
print("\n3. MULTIPLE LINEAR REGRESSION")

X = df.drop(columns=["target"])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

multiple_model = LinearRegression()
multiple_model.fit(X_train, y_train)

predictions = multiple_model.predict(X_test)

multiple_metrics = {
    "Model": "Multiple Linear Regression",
    "MAE": mean_absolute_error(y_test, predictions),
    "MSE": mean_squared_error(y_test, predictions),
    "R2": r2_score(y_test, predictions)
}

# 4. Print evaluation results
print("\n4. MODEL EVALUATION")

results = pd.DataFrame([simple_metrics, multiple_metrics])

print(results.to_string(index=False))
results.to_csv("outputs/model_metrics.csv", index=False)

# 5. Feature coefficients
print("\n5. FEATURE COEFFICIENTS")

coefficients = pd.DataFrame({
    "Feature": X.columns,
    "Coefficient": multiple_model.coef_
})

coefficients["Absolute Importance"] = coefficients["Coefficient"].abs()
coefficients = coefficients.sort_values(
    "Absolute Importance", ascending=False
)

print(coefficients.to_string(index=False))
coefficients.to_csv("outputs/feature_coefficients.csv", index=False)

# 6. Actual vs predicted visualization
plt.figure(figsize=(8, 6))
plt.scatter(y_test, predictions, alpha=0.7)

low = min(y_test.min(), predictions.min())
high = max(y_test.max(), predictions.max())

plt.plot([low, high], [low, high],
         color="red", linestyle="--", label="Perfect prediction")

plt.xlabel("Actual Values")
plt.ylabel("Predicted Values")
plt.title("Multiple Linear Regression")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("outputs/multiple_regression.png", dpi=300)
plt.close()

# 7. Save predictions
prediction_df = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": predictions
})

prediction_df.to_csv("outputs/predictions.csv", index=False)

# 8. Final summary
print("\n6. PROJECT SUMMARY")
print("Simple Regression R2:", round(simple_metrics["R2"], 4))
print("Multiple Regression R2:", round(multiple_metrics["R2"], 4))
print("\nDataset saved in data/")
print("Graphs and reports saved in outputs/")
print("TASK 3 COMPLETED SUCCESSFULLY!")
print("=" * 55)
