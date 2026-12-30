from sklearn.datasets import fetch_california_housing
import pandas as pd
from pathlib import Path

# Download dataset
housing = fetch_california_housing(as_frame=True)

# Convert to DataFrame
df = housing.frame

# Create data directory
data_dir = Path(__file__).resolve().parents[1] / "data"
data_dir.mkdir(parents=True, exist_ok=True)

# Save dataset
file_path = data_dir / "house_prices.csv"
df.to_csv(file_path, index=False)

print("Dataset downloaded successfully!")
print("Dataset shape:", df.shape)
print("Saved to:", file_path)
print("\nFirst five rows:")
print(df.head())