import numpy as np

from sklearn.linear_model import Lasso
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

X = np.array([
    [100, 2, 1],
    [120, 3, 2],
    [150, 3, 2],
    [180, 4, 3],
    [200, 4, 3],
    [140, 3, 1],
    [170, 4, 2],
    [220, 5, 3],
    [160, 3, 2],
    [190, 4, 3]
], dtype=float)

y = np.array([
    150, 190, 220, 280, 300,
    200, 260, 330, 230, 290
], dtype=float)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = make_pipeline(
    StandardScaler(),
    Lasso(alpha=1.0, max_iter=10000)
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("Predictions:", predictions)
print("Actual:", y_test)

print("MSE:", mean_squared_error(y_test, predictions))
print("R2:", r2_score(y_test, predictions))

# Display learned coefficients
lasso = model.named_steps["lasso"]
print("Weights:", lasso.coef_)