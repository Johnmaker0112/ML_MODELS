
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split

# Project directory
BASE_DIR = Path(__file__).resolve().parents[1]

# Load dataset
df = pd.read_csv(BASE_DIR / "data" / "house_prices.csv")

X = df.drop("MedHouseVal", axis=1)
y = df["MedHouseVal"]

# Recreate the same test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Load trained polynomial model
model = joblib.load(
    BASE_DIR / "models" / "polynomial_regression.joblib"
)

# Generate predictions
predictions = model.predict(X_test)

# --------------------------------
# Graph 1: Actual vs predicted
# --------------------------------

plt.figure(figsize=(9, 6))

plt.scatter(
    y_test,
    predictions,
    alpha=0.4
)

plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    linestyle="--",
    label="Perfect prediction"
)

plt.xlabel("Actual House Value")
plt.ylabel("Predicted House Value")
plt.title("Actual vs Predicted House Values")
plt.legend()
plt.grid(True)

plt.savefig(BASE_DIR / "actual_vs_predicted.png")
plt.show()

# --------------------------------
# Graph 2: Residual plot
# --------------------------------

residuals = y_test - predictions

plt.figure(figsize=(9, 6))

plt.scatter(
    predictions,
    residuals,
    alpha=0.4
)

plt.axhline(y=0, linestyle="--")

plt.xlabel("Predicted House Value")
plt.ylabel("Residual Error")
plt.title("Residual Plot")
plt.grid(True)

plt.savefig(BASE_DIR / "residual_plot.png")
plt.show()

print("Visualization completed!")
