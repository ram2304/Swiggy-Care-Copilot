from pathlib import Path
from functools import lru_cache
import re

import pandas as pd

from src.predict import predict_one, RISK_THRESHOLD
from src.rag import retrieve


ROOT = Path(__file__).resolve().parents[1]


@lru_cache(maxsize=1)
def load_orders():
    return pd.read_csv(ROOT / "data/processed/orders_clean.csv")


def find_order(order_id):
    if not re.fullmatch(r"ORD\d{6}", str(order_id)):
        return {"error": "Malformed order ID."}

    orders = load_orders()
    row = orders[orders["order_id"] == order_id]

    if row.empty:
        return {"error": f"Order {order_id} not found."}

    return row.iloc[0].to_dict()


def get_order_details(order_id):
    """Return order information and delivery delay."""

    order = find_order(order_id)

    if "error" in order:
        return order

    return {
        "order_id": order_id,
        "city": order["city"],
        "payment_mode": order["payment_mode"],
        "promised_eta_min": int(order["promised_eta_min"]),
        "actual_delivery_min": int(order["actual_delivery_min"]),
        "delay_min": int(
            order["actual_delivery_min"] - order["promised_eta_min"]
        ),
        "order_value_inr": float(order["order_value_inr"]),
        "membership_level": order["membership_level"]
    }


def check_delay_compensation(order_id):
    """Apply the P01 delay compensation policy."""

    details = get_order_details(order_id)

    if "error" in details:
        return details

    delay = details["delay_min"]

    if delay >= 60:
        amount = 100
    elif delay >= 30:
        amount = 50
    else:
        amount = 0

    return {
        "order_id": order_id,
        "delay_min": delay,
        "compensation_inr": amount,
        "policy_id": "P01"
    }


def predict_refund_risk(order_id):
    """Predict refund risk using the champion model."""

    order = find_order(order_id)

    if "error" in order:
        return order

    order.pop("refund_requested", None)

    probability = predict_one(order)

    return {
        "order_id": order_id,
        "risk_probability": probability,
        "risk_threshold": RISK_THRESHOLD,
        "risk_flag": probability >= RISK_THRESHOLD
    }


def search_policy(query):
    """Retrieve the three most relevant policy sections."""

    return {"results": retrieve(query, k=3)}