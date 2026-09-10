# House Price Prediction with Python

A compact machine-learning project for exploring an end-to-end **regression workflow** in Python: data inspection, preprocessing, feature preparation, model training and evaluation.

The repository is designed as a practical learning example rather than a production forecasting service.

## What the project covers

- loading and inspecting tabular housing data with pandas;
- handling missing values and data types;
- encoding categorical variables;
- scaling numerical features when appropriate;
- splitting data into training and test sets;
- training regression models;
- evaluating predictions with metrics such as **R²** and **Mean Squared Error**;
- interpreting feature coefficients for linear models.

## Models explored

The project is intended to compare common regression approaches, including:

- Linear Regression
- Decision Trees
- Random Forest

## Example workflow

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Load data
df = pd.read_csv("house_prices.csv")

# Define features and target
X = df[[
    "Square_Footage",
    "Num_Bedrooms",
    "Num_Bathrooms",
    "Year_Built",
    "Lot_Size",
    "Garage_Size",
    "Neighborhood_Quality",
]]
y = df["House_Price"]

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train
model = LinearRegression()
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
print("R²:", r2_score(y_test, y_pred))
print("MSE:", mean_squared_error(y_test, y_pred))
```

## Why this repository is useful

The objective is to keep the ML pipeline understandable from beginning to end. It is useful for demonstrating the relationship between **data preparation, model selection and evaluation**, without hiding those steps behind a large framework.

## Context

This project complements my work teaching and experimenting with **Artificial Intelligence, machine learning and data analysis**. My production engineering background is primarily in backend and distributed systems; repositories like this one document the applied-ML side of my work.

## Author

**Yamil Emmanuel Fajouri** — Software Engineering Lead, Senior .NET Engineer and university lecturer in Artificial Intelligence.

[LinkedIn](https://www.linkedin.com/in/emmanuelfajouri) · [GitHub profile](https://github.com/fajouri)
