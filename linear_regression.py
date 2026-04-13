# 1. Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 2. Load dataset
# Replace with your actual file path
df = pd.read_csv("linear_regression.py")

# 3. Explore data
print(df.head())
print(df.info())
print(df.isnull().sum())

# 4. Data preprocessing
# Drop missing values (or you can fill them)
df = df.dropna()

# Example: assume 'price' is target
X = df.drop('price', axis=1)
y = df['price']

# Convert categorical columns (if any)
X = pd.get_dummies(X, drop_first=True)

# 5. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 6. Train model
model = LinearRegression()
model.fit(X_train, y_train)

# 7. Predictions
y_pred = model.predict(X_test)

# 8. Evaluation
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("MAE:", mae)
print("MSE:", mse)
print("R2 Score:", r2)

# 9. Coefficients
coeff_df = pd.DataFrame(model.coef_, X.columns, columns=['Coefficient'])
print(coeff_df)

# 10. Plot (for single feature only)
# Example if using one feature like 'area'
if X.shape[1] == 1:
    plt.scatter(X_test, y_test, color='blue')
    plt.plot(X_test, y_pred, color='red')
    plt.xlabel("Feature")
    plt.ylabel("Price")
    plt.title("Regression Line")
    plt.show()