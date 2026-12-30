import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_squared_error, r2_score

# 1. Dataset
X = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]).reshape(-1, 1)

y = np.array([20, 25, 40, 60, 85, 110, 145, 180, 220, 270])

# 2. Create polynomial regression model
model = make_pipeline(
    PolynomialFeatures(degree=2, include_bias=False),
    LinearRegression()
)

# 3. Train model
model.fit(X, y)

# 4. Predict
predictions = model.predict(X)

# 5. Evaluate
mse = mean_squared_error(y, predictions)
r2 = r2_score(y, predictions)

print("MSE:", mse)
print("R2 Score:", r2)

# 6. Predict a new value
new_hours = np.array([[11]])

new_prediction = model.predict(new_hours)

print("Predicted score:", new_prediction[0])

# 7. Visualize
plt.scatter(X, y, label="Actual data")

X_curve = np.linspace(1, 11, 100).reshape(-1, 1)
y_curve = model.predict(X_curve)

plt.plot(X_curve, y_curve, label="Polynomial regression")

plt.xlabel("Hours studied")
plt.ylabel("Exam score")
plt.title("Polynomial Regression")
plt.legend()
plt.grid(True)
plt.show()
git add linear_regression/
git commit -m "Add polynomial regression implementation"
git push origin Main