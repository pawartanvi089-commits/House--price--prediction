from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

ROOT = Path(__file__).resolve().parent

MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)

REQUIRED = [
    "city",
    "location",
    "bhk",
    "area_sqft",
    "bathrooms",
    "property_age",
    "parking",
    "price_inr"
]

CATEGORICAL = ["city", "location"]

NUMERIC = [
    "bhk",
    "area_sqft",
    "bathrooms",
    "property_age",
    "parking"
]

FEATURES = CATEGORICAL + NUMERIC


def prepare_data(df):

    df = df.copy()

    df.columns = [
        str(col).strip().lower()
        for col in df.columns
    ]

    missing = [
        col for col in REQUIRED
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            "Missing columns: " + ", ".join(missing)
        )

    df = df[REQUIRED].copy()

    for col in CATEGORICAL:
        df[col] = (
            df[col]
            .astype("string")
            .str.strip()
        )

        df[col] = df[col].replace("", pd.NA)

    for col in NUMERIC + ["price_inr"]:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    df = df.dropna(
        subset=[
            "city",
            "location",
            "price_inr",
            "bhk",
            "area_sqft"
        ]
    )

    df = df[
        (df["price_inr"] > 0) &
        (df["area_sqft"] > 0) &
        (df["bhk"] > 0)
    ]

    df = df.drop_duplicates()

    if len(df) < 30:
        raise ValueError(
            "At least 30 valid records are required."
        )

    return df


def train_and_save(data, output_prefix="house_price"):

    if isinstance(data, pd.DataFrame):
        raw = data
    else:
        raw = pd.read_csv(data)

    df = prepare_data(raw)

    X = df[FEATURES]
    y = df["price_inr"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipe, NUMERIC),
        ("categorical", categorical_pipe, CATEGORICAL)
    ])

    algorithms = {
        "Linear Regression": LinearRegression(),

        "Decision Tree": DecisionTreeRegressor(
            max_depth=12,
            min_samples_leaf=3,
            random_state=42
        ),

        "Random Forest": RandomForestRegressor(
            n_estimators=250,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )
    }

    results = []

    best_model = None
    best_name = None
    best_mae = float("inf")

    for name, algorithm in algorithms.items():

        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("model", algorithm)
        ])

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)

        mae = mean_absolute_error(
            y_test,
            predictions
        )

        rmse = np.sqrt(
            mean_squared_error(
                y_test,
                predictions
            )
        )

        r2 = r2_score(
            y_test,
            predictions
        )

        results.append({
            "Model": name,
            "MAE": mae,
            "RMSE": rmse,
            "R2 Score": r2
        })

        if mae < best_mae:

            best_mae = mae
            best_model = pipeline
            best_name = name

    model_path = MODEL_DIR / f"{output_prefix}_model.joblib"

    metadata_path = MODEL_DIR / f"{output_prefix}_metadata.json"

    joblib.dump(best_model, model_path)

    metrics = pd.DataFrame(results)

    metadata = {
        "best_model": best_name,
        "rows_used": len(df),
        "cities": sorted(df["city"].unique().tolist()),
        "locations": sorted(df["location"].unique().tolist()),
        "metrics": metrics.to_dict(orient="records")
    }

    metadata_path.write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8"
    )

    print("\nBest model:", best_name)
    print(metrics.to_string(index=False))

    return best_name, metrics, model_path, metadata


if __name__ == "__main__":

    csv_path = ROOT / "dataset" / "demo_house_prices.csv"

    if not csv_path.exists():
        raise SystemExit(
            "Run generate_demo_data.py first."
        )

    train_and_save(csv_path)