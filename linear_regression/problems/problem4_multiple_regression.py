
import numpy as np

# 1. Dataset
# Features: size, bedrooms, bathrooms

X = np.array([
    [100, 2, 1],
    [120, 3, 2],
    [150, 3, 2],
    [180, 4, 3],
    [200, 4, 3]
], dtype=float)

y = np.array([150, 190, 220, 280, 300], dtype=float)


# 2. Initialize parameters
n_samples, n_features = X.shape

weights = np.zeros(n_features)
bias = 0.0

learning_rate = 0.00001
epochs = 10000


# 3. Prediction function
def predict(X, weights, bias):
    return np.dot(X, weights) + bias


# 4. Calculate MSE
def calculate_mse(y, predictions):
    return np.mean((y - predictions) ** 2)


# 5. Training function
def train(X, y, weights, bias, learning_rate, epochs):

    n = len(X)
    losses = []

    for epoch in range(epochs):

        # Forward propagation
        predictions = predict(X, weights, bias)

        # Calculate errors
        errors = predictions - y

        # Calculate gradients
        dw = (2 / n) * np.dot(X.T, errors)
        db = (2 / n) * np.sum(errors)

        # Update parameters
        weights = weights - learning_rate * dw
        bias = bias - learning_rate * db

        # Calculate loss
        loss = calculate_mse(
            y,
            predict(X, weights, bias)
        )

        losses.append(loss)

        if epoch % 1000 == 0:
            print(
                f"Epoch: {epoch}, "
                f"Loss: {loss:.4f}"
            )

    return weights, bias, losses


# 6. Train the model
weights, bias, losses = train(
    X,
    y,
    weights,
    bias,
    learning_rate,
    epochs
)


# 7. Display learned parameters
print("\nTraining completed!")

print("Weights:", weights)
print("Bias:", bias)


# 8. Predict a new house price
new_house = np.array([[160, 3, 2]])

predicted_price = predict(
    new_house,
    weights,
    bias
)

print(
    "Predicted house price:",
    predicted_price[0],
    "thousand"
)
