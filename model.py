"""Data loading, training and prediction for the used car price model."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict

DATA_FILE = Path(__file__).with_name("car_data.csv")
REFERENCE_YEAR = 2018  # the newest car in the data is from 2018
FEATURES = [
    "Present_Price",
    "Kms_Driven",
    "Age",
    "Owner",
    "Fuel_Type",
    "Seller_Type",
    "Transmission",
]


def load_data():
    df = pd.read_csv(DATA_FILE).drop_duplicates().reset_index(drop=True)
    df["Age"] = REFERENCE_YEAR - df["Year"]
    return df


def make_model():
    return GradientBoostingRegressor(
        n_estimators=300,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.8,
        random_state=42,
    )


def train():
    """Train on all rows and measure accuracy with 5-fold cross-validation."""
    df = load_data()
    X = pd.get_dummies(df[FEATURES])
    y = df["Selling_Price"]

    folds = KFold(n_splits=5, shuffle=True, random_state=42)
    out_of_fold = cross_val_predict(make_model(), X, y, cv=folds)
    rel_error = np.abs(y - out_of_fold) / np.maximum(y, 0.5)
    metrics = {
        "rows": len(df),
        "r2": float(r2_score(y, out_of_fold)),
        "mae": float(mean_absolute_error(y, out_of_fold)),
        "rel80": float(np.quantile(rel_error, 0.8)),
    }

    model = make_model().fit(X, y)
    return model, list(X.columns), metrics


def predict(model, columns, present_price, year, kms, owner, fuel, seller, transmission):
    row = pd.DataFrame(
        [
            {
                "Present_Price": present_price,
                "Kms_Driven": kms,
                "Age": REFERENCE_YEAR - year,
                "Owner": owner,
                "Fuel_Type": fuel,
                "Seller_Type": seller,
                "Transmission": transmission,
            }
        ]
    )
    X = pd.get_dummies(row).reindex(columns=columns, fill_value=0)
    return float(max(0.1, model.predict(X)[0]))
