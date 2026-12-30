
import pandas as pd

from pathlib import Path
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import Ridge

BASE_DIR = Path(__file__).resolve().parents[1]

df = pd.read_csv(BASE_DIR / "data" / "house_prices.csv")

X = df.drop("MedHouseVal", axis=1)
y = df["MedHouseVal"]

cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

for alpha in [0.1, 1, 10, 100, 1000]:

    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        PolynomialFeatures(
            degree=2,
            include_bias=False
        ),
        StandardScaler(),
        Ridge(alpha=alpha)
    )

    scores = cross_validate(
        model,
        X,
        y,
        cv=cv,
        scoring={
            "mse": "neg_mean_squared_error",
            "mae": "neg_mean_absolute_error",
            "r2": "r2"
        },
        n_jobs=-1
    )

    print(f"\nAlpha: {alpha}")
    print("Mean MSE:", -scores["test_mse"].mean())
    print("Mean MAE:", -scores["test_mae"].mean())
    print("Mean R2:", scores["test_r2"].mean())
