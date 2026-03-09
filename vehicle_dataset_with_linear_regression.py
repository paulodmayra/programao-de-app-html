# vehicle_dataset_with_linear_regression.py

"""
This script creates a synthetic vehicle dataset and applies a simple linear regression model
to predict vehicle fuel efficiency (mpg) based on features like engine size, weight, and horsepower.

It includes:
- Dataset generation (synthetic)
- Data exploration
- Linear regression model training and evaluation
- Visualization of results

Requirements:
- pandas
- numpy
- scikit-learn
- matplotlib
"""
! pip install pandas
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt

# 1. Generate synthetic vehicle dataset
np.random.seed(42)

num_samples = 300

# Features
engine_size = np.random.uniform(1.0, 5.0, num_samples)  # liters
weight = np.random.uniform(1500, 4000, num_samples)     # pounds
horsepower = np.random.uniform(70, 300, num_samples)    # hp
age = np.random.randint(0, 20, num_samples)             # years

# Target variable: mpg (miles per gallon)
# Assume mpg decreases with engine size, weight, horsepower, and age
mpg = (
    50
    - (engine_size * 5.5)
    - (weight / 500)
    - (horsepower * 0.05)
    - (age * 0.3)
    + np.random.normal(0, 2, num_samples)  # noise
)

# Create DataFrame
df = pd.DataFrame({
    'engine_size': engine_size,
    'weight': weight,
    'horsepower': horsepower,
    'age': age,
    'mpg': mpg
})

# 2. Data exploration (optional)
print("Dataset head:")
print(df.head())

print("\nDataset description:")
print(df.describe())

# 3. Prepare data for modeling
X = df[['engine_size', 'weight', 'horsepower', 'age']]
y = df['mpg']

# Split into train and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Train linear regression model
model = LinearRegression()
model.fit(X_train, y_train)

# 5. Predict and evaluate
y_pred = model.predict(X_test)

mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"\nLinear Regression Model Performance:")
print(f"Mean Squared Error (MSE): {mse:.2f}")
print(f"R-squared (R2): {r2:.3f}")

# 6. Show coefficients
coefficients = pd.DataFrame({
    'Feature': X.columns,
    'Coefficient': model.coef_
})
print("\nModel coefficients:")
print(coefficients)

# 7. Plot actual vs predicted mpg
plt.figure(figsize=(8,6))
plt.scatter(y_test, y_pred, alpha=0.7, color='teal')
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', lw=2)
plt.xlabel('Actual MPG')
plt.ylabel('Predicted MPG')
plt.title('Actual vs Predicted MPG - Linear Regression')
plt.grid(True)
plt.tight_layout()
plt.show()
