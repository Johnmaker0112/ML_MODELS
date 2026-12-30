import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

# 1. Define dataset path
BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = BASE_DIR / "data" / "house_prices.csv"

# 2. Load dataset
df = pd.read_csv(DATA_PATH)

print("Original dataset shape:", df.shape)

# 3. Separate features and target
X = df.drop("MedHouseVal", axis=1)
y = df["MedHouseVal"]

# 4. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

# 5. Handle missing values
imputer = SimpleImputer(strategy="median")

X_train_imputed = imputer.fit_transform(X_train)
X_test_imputed = imputer.transform(X_test)

# 6. Feature scaling
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train_imputed)
X_test_scaled = scaler.transform(X_test_imputed)

# 7. Save prepared datasets
pd.DataFrame(
    X_train_scaled,
    columns=X.columns
).to_csv(BASE_DIR / "data" / "X_train.csv", index=False)

pd.DataFrame(
    X_test_scaled,
    columns=X.columns
).to_csv(BASE_DIR / "data" / "X_test.csv", index=False)

y_train.to_csv(BASE_DIR / "data" / "y_train.csv", index=False)
y_test.to_csv(BASE_DIR / "data" / "y_test.csv", index=False)

print("\nPreprocessing completed!")
print("Training data shape:", X_train_scaled.shape)
print("Testing data shape:", X_test_scaled.shape)