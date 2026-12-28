import numpy as np
from sklearn.linear_model import LinearRegression

# Training dataset
X = np.array([1, 2, 3, 4, 5]).reshape(-1, 1)
y = np.array([2, 4, 6, 8, 10])

# Create model
model = LinearRegression()

# Train model
model.fit(X, y)

# Display parameters
print("Weight:", model.coef_[0])
print("Bias:", model.intercept_)

# Make prediction
prediction = model.predict([[8]])

print("Predicted value:", prediction[0])