
import numpy as np


# 1. Training dataset
X = np.array([1, 2, 3, 4, 5], dtype=float)
y = np.array([2, 4, 6, 8, 10], dtype=float)


# 2. Initialize parameters
w = 0.0
b = 0.0

learning_rate = 0.01
epochs = 1000


# 3. Prediction function
def predict(X, w, b):
    return w * X + b


# 4. Calculate MSE
def calculate_mse(y, predictions):
    return np.mean((y - predictions) ** 2)


# 5. Gradient Descent
def train(X, y, learning_rate, epochs):

    n = len(X)

    w = 0.0
    b = 0.0

    for epoch in range(epochs):

        # Forward propagation
        predictions = predict(X, w, b)

        # Calculate gradients
        dw = (-2 / n) * np.sum(
            X * (y - predictions)
        )

        db = (-2 / n) * np.sum(
            y - predictions
        )

        # Update parameters
        w = w - learning_rate * dw
        b = b - learning_rate * db

        # Calculate loss
        loss = calculate_mse(
            y, predict(X, w, b)
        )

        if epoch % 100 == 0:
            print(
                f"Epoch: {epoch}, "
                f"Loss: {loss:.6f}, "
                f"Weight: {w:.4f}, "
                f"Bias: {b:.4f}"
            )

    return w, b


# 6. Train model
final_w, final_b = train(
    X, y, learning_rate, epochs
)


# 7. Display results
print("\nTraining completed!")

print("Final weight:", final_w)
print("Final bias:", final_b)


# 8. Predict new value
new_x = 6

prediction = predict(
    new_x, final_w, final_b
)

print("Prediction:", prediction)
