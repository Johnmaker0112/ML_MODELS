import numpy as np
import matplotlib.pyplot as plt

# 1. Create training dataset
X = np.array([1, 2, 3, 4, 5], dtype=float)
y = np.array([2, 4, 6, 8, 10], dtype=float)

# 2. Initialize model parameters
w = 0.0
b = 0.0

learning_rate = 0.01
epochs = 1000


# 3. Prediction function
def predict(X, w, b):
    return w * X + b


# 4. Calculate Mean Squared Error
def calculate_mse(y, predictions):
    return np.mean((y - predictions) ** 2)


# 5. Train the model using gradient descent
def train(X, y, w, b, learning_rate, epochs):

    n = len(X)
    losses = []

    for epoch in range(epochs):

        # Forward propagation
        predictions = predict(X, w, b)

        # Calculate gradients
        dw = (-2 / n) * np.sum(X * (y - predictions))
        db = (-2 / n) * np.sum(y - predictions)

        # Update parameters
        w = w - learning_rate * dw
        b = b - learning_rate * db

        # Calculate loss
        loss = calculate_mse(y, predict(X, w, b))
        losses.append(loss)

        if epoch % 100 == 0:
            print(
                f"Epoch: {epoch}, "
                f"Loss: {loss:.6f}, "
                f"Weight: {w:.4f}, "
                f"Bias: {b:.4f}"
            )

    return w, b, losses


# 6. Train the model
w, b, losses = train(
    X, y, w, b, learning_rate, epochs
)

# 7. Display final parameters
print("\nTraining completed!")
print("Final weight:", w)
print("Final bias:", b)

# 8. Predict a new value
new_house_size = 6
predicted_price = predict(new_house_size, w, b)

print("Predicted price:", predicted_price)


# 9. Visualize regression line
plt.scatter(X, y, label="Actual data")

predictions = predict(X, w, b)

plt.plot(X, predictions, label="Regression line")

plt.xlabel("House size")
plt.ylabel("House price")
plt.title("Linear Regression from Scratch")
plt.legend()
plt.grid(True)
plt.show()


# 10. Visualize training loss
plt.plot(losses)

plt.xlabel("Epoch")
plt.ylabel("Mean Squared Error")
plt.title("Gradient Descent Learning Curve")
plt.grid(True)
plt.show()