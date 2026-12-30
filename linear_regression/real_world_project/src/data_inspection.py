import pandas as pd
from pathlib import Path

# Load dataset
file_path = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "house_prices.csv"
)

df = pd.read_csv(file_path)

# Basic information
print("\nDATASET SHAPE")
print(df.shape)

print("\nFIRST FIVE ROWS")
print(df.head())

print("\nDATA TYPES")
print(df.dtypes)

print("\nSTATISTICAL SUMMARY")
print(df.describe())

print("\nMISSING VALUES")
print(df.isnull().sum())

print("\nDUPLICATE ROWS")
print(df.duplicated().sum())