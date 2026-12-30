import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

file_path = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "house_prices.csv"
)

df = pd.read_csv(file_path)

# 1. Target distribution
plt.figure(figsize=(8, 5))
sns.histplot(df["MedHouseVal"], bins=40, kde=True)
plt.title("Distribution of House Values")
plt.xlabel("Median House Value ($100,000 units)")
plt.show()

# 2. Median income vs house value
plt.figure(figsize=(8, 5))
sns.scatterplot(
    data=df,
    x="MedInc",
    y="MedHouseVal",
    alpha=0.3
)
plt.title("Median Income vs House Value")
plt.show()

# 3. Correlation heatmap
plt.figure(figsize=(10, 7))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Feature Correlation")
plt.show()