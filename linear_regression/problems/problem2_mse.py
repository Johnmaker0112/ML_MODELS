
def calculate_mse(actual, predicted):

    # Check that both lists have the same length
    if len(actual) != len(predicted):
        raise ValueError("Lists must have the same length")

    if len(actual) == 0:
        raise ValueError("Lists cannot be empty")

    total_error = 0

    # Calculate squared errors
    for i in range(len(actual)):
        error = actual[i] - predicted[i]
        squared_error = error ** 2

        total_error += squared_error

    # Calculate average squared error
    mse = total_error / len(actual)

    return mse


# Test
actual = [10, 20, 30, 40]
predicted = [12, 18, 33, 35]

result = calculate_mse(actual, predicted)

print("Mean Squared Error:", result)
