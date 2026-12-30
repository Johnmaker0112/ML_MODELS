
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, PolynomialFeatures

from sklearn.linear_model import LinearRegression, Ridge, Lasso

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

# --------------------------------
# 1. Load dataset
# --------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = BASE_DIR / "data" / "house_prices.csv"

df = pd.read_csv(DATA_PATH)

X = df.drop("MedHouseVal", axis=1)
y = df["MedHouseVal"]

# --------------------------------
# 2. Split dataset
# --------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# --------------------------------
# 3. Define models
# --------------------------------

models = {

    "Linear Regression": make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LinearRegression()
    ),

    "Ridge Regression": make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        Ridge(alpha=1.0)
    ),

    "Lasso Regression": make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        Lasso(alpha=0.001, max_iter=10000)
    ),

    "Polynomial Regression": make_pipeline(
        SimpleImputer(strategy="median"),
        PolynomialFeatures(
            degree=2,
            include_bias=False
        ),
        StandardScaler(),
        LinearRegression()
    )
}

# --------------------------------
# 4. Train and evaluate
# --------------------------------

results = []

BASE_DIR.joinpath("models").mkdir(
    parents=True,
    exist_ok=True
)

for name, model in models.items():

    print(f"\nTraining {name}...")

    # Train model
    model.fit(X_train, y_train)

    # Predict on unseen test data
    predictions = model.predict(X_test)

    # Calculate metrics
    mse = mean_squared_error(y_test, predictions)
    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    results.append({
        "Model": name,
        "MSE": mse,
        "MAE": mae,
        "R2": r2
    })

    print("MSE:", round(mse, 4))
    print("MAE:", round(mae, 4))
    print("R2:", round(r2, 4))

    # Save trained model
    model_name = name.lower().replace(" ", "_")
    model_path = BASE_DIR / "models" / f"{model_name}.joblib"

    joblib.dump(model, model_path)

    print("Saved:", model_path)

# --------------------------------
# 5. Compare models
# --------------------------------

results_df = pd.DataFrame(results)

print("\n========== MODEL COMPARISON ==========")

print(
    results_df.sort_values(
        by="R2",
        ascending=False
    ).to_string(index=False)
)

# Save results
results_df.to_csv(
    BASE_DIR / "model_comparison.csv",
    index=False
)

print("\nTraining and evaluation completed!")
