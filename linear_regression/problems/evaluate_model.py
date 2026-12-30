import numpy as np

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

X = np.array([
    [100, 2, 1],
    [120, 3, 2],
    [150, 3, 2],
    [180, 4, 3],
    [200, 4, 3],
    [140, 3, 1],
    [170, 4, 2],
    [220, 5, 3]
], dtype=float)

y = np.array([150, 190, 220, 280, 300, 200, 260, 330], dtype=float)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Test predictions
predictions = model.predict(X_test)

print("Actual:", y_test)
print("Predicted:", predictions)

print("MSE:", mean_squared_error(y_test, predictions))
print("MAE:", mean_absolute_error(y_test, predictions))
print("R2:", r2_score(y_test, predictions))