import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import BayesianRidge
from sklearn.metrics import mean_squared_error, r2_score

### 📥 Step 1: Load Data
def load_data(data_file):
    """Load data from a CSV file into a Pandas DataFrame."""
    data = pd.read_csv(data_file)
    return data

df = load_data('house_price_regression_dataset.csv')
print(df.head())
print(df.info())

### 🧼 Step 2: Clean and Prepare the Data
df.dropna(inplace=True)

### 🎯 Step 3: Define Features and Target
X = df[['Square_Footage']]
y = df['House_Price']

### 📊 Step 4: Split the Data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

### 📈 Step 5: Train the Bayesian Ridge Model
model = BayesianRidge()
model.fit(X_train, y_train)

### 🧪 Step 6: Evaluate the Model
y_pred, y_std = model.predict(X_test, return_std=True)

print("R² Score:", r2_score(y_test, y_pred))
print("MSE:", mean_squared_error(y_test, y_pred))
print(f"Estimated noise precision (alpha_): {model.alpha_:.4f}")
print(f"Estimated weight precision (lambda_): {model.lambda_:.4f}")

### 🔍 Step 7: Interpret Coefficients
print(f"\nCoefficient (Square_Footage): {model.coef_[0]:.4f}")
print(f"Intercept: {model.intercept_:.4f}")

### 📊 Step 8: Plot with Uncertainty
X_test_sorted = X_test.sort_values('Square_Footage')
y_pred_sorted, y_std_sorted = model.predict(X_test_sorted, return_std=True)

plt.scatter(X_test, y_test, label="Actual", alpha=0.6)
plt.plot(X_test_sorted, y_pred_sorted, color='red', label="Predicted (Bayesian Ridge)")
plt.fill_between(
    X_test_sorted['Square_Footage'],
    y_pred_sorted - y_std_sorted,
    y_pred_sorted + y_std_sorted,
    alpha=0.2,
    color='red',
    label="Uncertainty (±1 std)"
)
plt.xlabel("Square Footage")
plt.ylabel("House Price")
plt.title("Bayesian Ridge Regression - House Price Prediction")
plt.legend()
plt.show()

### 🏠 Step 9: Predict for New Houses with Uncertainty
new_data = pd.DataFrame({'Square_Footage': [1000, 1500, 2000, 2500]})
predicted_prices, predicted_std = model.predict(new_data, return_std=True)

for sqft, price, std in zip(new_data['Square_Footage'], predicted_prices, predicted_std):
    print(f"🏠 {sqft} sqft -> Predicted Price: ${price:,.2f} ± ${std:,.2f}")

### 💾 Step 10: Save the Model
joblib.dump(model, 'house_price_model_bayesian.pkl')
print("\nModel saved to house_price_model_bayesian.pkl")
