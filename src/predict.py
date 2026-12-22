from pathlib import Path
from functools import lru_cache

import joblib
import pandas as pd
import numpy as np

from src.features import build_features

ROOT_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT_DIR / "models"
DATA_DIR = ROOT_DIR / "data" / "processed"

RISK_THRESHOLD = 0.2
MODEL_VERSION = "v2"


@lru_cache(maxsize=2)
def load_model(version=MODEL_VERSION):
    """Load a saved refund risk model."""

    if version not in ["v1", "v2"]:
        raise ValueError("Model version must be v1 or v2.")

    return joblib.load(MODEL_DIR / f"model_{version}.pkl")


@lru_cache(maxsize=1)
def load_segments():
    """Load the customer-to-segment mapping."""

    customers = pd.read_csv(
        DATA_DIR / "customer_segments.csv"
    )

    return customers.set_index("customer_id")["segment"]


def prepare_features(df, model):
    """Prepare orders using the training feature format."""

    df = df.copy()

    df["order_date"] = pd.to_datetime(df["order_date"])

    df = build_features(df)

    df["segment"] = df["customer_id"].map(load_segments())

    if df["segment"].isna().any():
        raise ValueError("Unknown customer ID.")

    df["segment"] = df["segment"].astype(int)

    X = df.drop(
        columns=[
            "order_id",
            "customer_id",
            "order_date",
            "city",
            "membership_level",
            "refund_requested",
        ],
        errors="ignore"
    )

    X = pd.get_dummies(
        X,
        columns=["distance_band", "segment"],
        dtype=int
    )

    X = X.reindex(
        columns=model.feature_names_in_,
        fill_value=0
    )

    return X.astype(float)


def predict_one(order_dict):
    """Return the refund risk probability for one order."""

    model = load_model()

    df = pd.DataFrame([order_dict])

    X = prepare_features(df, model)

    probability = model.predict_proba(X)[0, 1]

    return float(probability)


def predict_batch(input_csv, output_csv):
    """Predict refund risk for every order in a CSV."""

    model = load_model()

    df = pd.read_csv(input_csv)

    X = prepare_features(df, model)

    probabilities = model.predict_proba(X)[:, 1]

    result = pd.DataFrame({
        "order_id": df["order_id"],
        "risk_probability": probabilities,
        "risk_flag": probabilities >= RISK_THRESHOLD
    })

    result.to_csv(output_csv, index=False)

    return result


if __name__ == "__main__":

    orders = pd.read_csv(DATA_DIR / "orders_clean.csv")

    # Verify that both saved models can be loaded
    print("Model v1:", type(load_model("v1")).__name__)
    print("Model v2:", type(load_model("v2")).__name__)

    # Single-order prediction
    order = orders.iloc[0].drop("refund_requested").to_dict()

    probability = predict_one(order)

    print("\nSingle-order prediction:")
    print("Order ID:", order["order_id"])
    print("Risk probability:", probability)
    print("Risk threshold:", RISK_THRESHOLD)
    print("Risk flag:", probability >= RISK_THRESHOLD)

    # Batch prediction
    batch = predict_batch(
        DATA_DIR / "orders_clean.csv",
        DATA_DIR / "risk_predictions.csv"
    )

    print("\nBatch prediction:")
    print(batch.head().to_string(index=False))
    print("Total predictions:", len(batch))
    print("Risky orders:", batch["risk_flag"].sum())

    # Compare 20 single predictions with batch predictions
    sample = orders.sample(20, random_state=42)

    individual = [
        predict_one(row.to_dict())
        for _, row in sample.iterrows()
    ]

    batch_values = (
        batch.set_index("order_id")
        .loc[sample["order_id"], "risk_probability"]
        .to_numpy()
    )

    np.testing.assert_allclose(
        individual,
        batch_values,
        atol=1e-9,
        rtol=0
    )

    print("\nSingle and batch predictions match.")
    print("All prediction validation tests passed.")