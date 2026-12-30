import numpy as np
from sklearn.preprocessing import StandardScaler

# Dataset
X = np.array([
    [100, 2, 1],
    [120, 3, 2],
    [150, 3, 2],
    [180, 4, 3],
    [200, 4, 3]
], dtype=float)

y = np.array([150, 190, 220, 280, 300], dtype=float)

# Scale input features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Initialize parameters
n_samples, n_features = X_scaled.shape
weights = np.zeros(n_features)
bias = 0.0

learning_rate = 0.01
epochs = 5000


def predict(X, weights, bias):
    return np.dot(X, weights) + bias


def calculate_mse(y, predictions):
    return np.mean((y - predictions) ** 2)


# Training
for epoch in range(epochs):

    predictions = predict(X_scaled, weights, bias)

    errors = predictions - y

    dw = (2 / n_samples) * np.dot(X_scaled.T, errors)
    db = (2 / n_samples) * np.sum(errors)

    weights -= learning_rate * dw
    bias -= learning_rate * db

    if epoch % 500 == 0:
        loss = calculate_mse(
            y, predict(X_scaled, weights, bias)
        )
        print(f"Epoch {epoch}: MSE = {loss:.4f}")


# Predict a new house
new_house = np.array([[160, 3, 2]], dtype=float)

new_house_scaled = scaler.transform(new_house)

prediction = predict(new_house_scaled, weights, bias)

print("\nTraining completed!")
print("Prediction:", prediction[0], "thousand")