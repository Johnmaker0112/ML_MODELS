def predict(x, w, b):

    prediction= w * x + b
    return prediction

x=7
w=5
b=3

result = predict(x, w, b)
print("prediction:", result)

