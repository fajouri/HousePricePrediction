import pandas as pd
import sklearn as skl
import matplotlib.pyplot as plt

import joblib

def load_data(data_file):
    """Load data from a CSV file into a Pandas DataFrame."""
    data = pd.read_csv(data_file)
    return data 

# print(load_data('house_price_regression_dataset.csv').head())

df = load_data('house_price_regression_dataset.csv')
print(df.head())
print(df.info())

### 🧼 Step 2: Clean and Prepare the Data
# Handle missing values
df.dropna(inplace=True)


### 🎯 Step 3: Define Features and Target
X = df[['Square_Footage']]
y = df['House_Price']

### 📊 Step 4: Split the Data
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

### 📈 Step 5: Train the Model
from sklearn.linear_model import LinearRegression

model = LinearRegression()
model.fit(X_train, y_train)

### 🧪 Step 6: Evaluate the Model
from sklearn.metrics import mean_squared_error, r2_score

y_pred = model.predict(X_test)
print("R² Score:", r2_score(y_test, y_pred))
print("MSE:", mean_squared_error(y_test, y_pred))


### 🔍 Step 7: Interpret Coefficients
coefficients = pd.DataFrame({
    'Feature': X.columns,
    'Coefficient': model.coef_
})
print(coefficients)



plt.scatter(X_test, y_test, label="Actual")
plt.plot(X_test, y_pred, color='red', label="Predicted")
plt.xlabel("Square Footage")
plt.ylabel("House Price")
plt.legend()
plt.show()

# Example: predict for new houses
new_data = pd.DataFrame({'Square_Footage': [1000, 1500, 2000, 2500]})
predicted_prices = model.predict(new_data)

for sqft, price in zip(new_data['Square_Footage'], predicted_prices):
    print(f"🏠 {sqft} sqft -> Predicted Price: ${price:,.2f}")


joblib.dump(model, 'house_price_model.pkl')

