
import pandas as pd

from pathlib import Path

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

BASE_DIR = Path(__file__).resolve().parents[1]

# Load data
df = pd.read_csv(BASE_DIR / "data" / "house_prices.csv")

X = df.drop("MedHouseVal", axis=1)
y = df["MedHouseVal"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Build pipeline
pipeline = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler(),
    Ridge()
)

# Hyperparameter values
parameters = {
    "ridge__alpha": [0.001, 0.01, 0.1, 1, 10, 100, 1000]
}

# Search for the best alpha
search = GridSearchCV(
    pipeline,
    parameters,
    cv=5,
    scoring="neg_mean_squared_error",
    n_jobs=-1
)

search.fit(X_train, y_train)

# Best model
best_model = search.best_estimator_

print("Best alpha:", search.best_params_)
print("Best cross-validation MSE:", -search.best_score_)

# Final evaluation on unseen test data
predictions = best_model.predict(X_test)

print("\nFINAL TEST RESULTS")
print("MSE:", mean_squared_error(y_test, predictions))
print("MAE:", mean_absolute_error(y_test, predictions))
print("R2:", r2_score(y_test, predictions))
