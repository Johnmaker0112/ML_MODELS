
import pandas as pd
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

BASE_DIR = Path(__file__).resolve().parents[1]

# Load dataset
df = pd.read_csv(BASE_DIR / "data" / "house_prices.csv")

X = df.drop("MedHouseVal", axis=1)
y = df["MedHouseVal"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Create final model pipeline
final_model = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler(),
    Ridge(alpha=0.001)
)

# Train
final_model.fit(X_train, y_train)

# Evaluate
predictions = final_model.predict(X_test)

print("FINAL MODEL PERFORMANCE")
print("MSE:", mean_squared_error(y_test, predictions))
print("MAE:", mean_absolute_error(y_test, predictions))
print("R2:", r2_score(y_test, predictions))

# Save complete pipeline
model_dir = BASE_DIR / "models"
model_dir.mkdir(parents=True, exist_ok=True)

model_path = model_dir / "final_house_price_model.joblib"

joblib.dump(final_model, model_path)

print("\nFinal model saved successfully!")
print("Location:", model_path)
