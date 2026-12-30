
import joblib
import pandas as pd

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = BASE_DIR / "models" / "final_house_price_model.joblib"
DATA_PATH = BASE_DIR / "data" / "house_prices.csv"

# Load model and original dataset
model = joblib.load(MODEL_PATH)
df = pd.read_csv(DATA_PATH)

# Get training feature ranges
features = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude"
]

print("HOUSE PRICE PREDICTION APPLICATION")
print("----------------------------------")

user_data = {}

for feature in features:

    minimum = df[feature].min()
    maximum = df[feature].max()

    while True:
        try:
            value = float(input(f"Enter {feature}: "))

            if not minimum <= value <= maximum:
                print(
                    f"Invalid value! Enter a value between "
                    f"{minimum:.2f} and {maximum:.2f}."
                )
                continue

            user_data[feature] = value
            break

        except ValueError:
            print("Please enter a valid numerical value.")

# Create DataFrame
input_data = pd.DataFrame([user_data])

# Predict
prediction = model.predict(input_data)[0]

# Convert to dollars
predicted_dollars = prediction * 100000

print("\nPREDICTION RESULT")
print("-----------------")
print(f"Predicted value: {prediction:.3f}")
print(f"Approximate value: ${predicted_dollars:,.2f}")
