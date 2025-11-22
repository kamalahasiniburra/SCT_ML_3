import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# --- Create a Synthetic Dataset (mimicking sales data) ---
np.random.seed(42)
n_samples = 100
df = pd.DataFrame({
    'Advertising_Spend': np.random.uniform(50, 300, n_samples).round(2),
    'Promotional_Days': np.random.randint(0, 10, n_samples),
    'Sales': (500 + 1.5 * np.random.uniform(50, 300, n_samples) + 
              20 * np.random.randint(0, 10, n_samples) + 
              np.random.normal(0, 50, n_samples)).round(2)
})

# --- Prepare Data ---
# X: Independent Variables (Features)
X = df[['Advertising_Spend', 'Promotional_Days']]
# y: Dependent Variable (Target)
y = df['Sales']

# --- Split Data ---
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- Initialize and Train the Model ---
model = LinearRegression()
model.fit(X_train, y_train)

# --- Make Predictions ---
y_pred = model.predict(X_test)

# --- Evaluate the Model ---
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

# --- Output Results ---
print(f"Model Intercept (c): {model.intercept_:.2f}")
print(f"Coefficients (m1, m2): {model.coef_}")
print(f"Mean Squared Error (MSE): {mse:.2f}")
print(f"R-squared Score: {r2:.4f}")

# --- Example Prediction ---
new_data = pd.DataFrame({
    'Advertising_Spend': [250.0], 
    'Promotional_Days': [5]
})
predicted_sales = model.predict(new_data)
print(f"\nPredicted Sales for $250 Ad Spend and 5 Promo Days: ${predicted_sales[0]:.2f}")
