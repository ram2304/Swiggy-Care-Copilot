from pathlib import Path
from datetime import date
from typing import Literal
from time import perf_counter
import json

import pandas as pd
import numpy as np
import httpx

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, ConfigDict

from src.predict import (
    predict_one, predict_batch, RISK_THRESHOLD, MODEL_VERSION
)
from src.text import classify_ticket
from src.agent import run_agent
from src.memory import Memory


ROOT = Path(__file__).resolve().parent

app = FastAPI(title="Swiggy Care Copilot", version="1.0")

sessions = {}


# F1 - Pydantic input validation

class OrderInput(BaseModel):

    model_config = ConfigDict(extra="forbid")

    order_id: str = Field(pattern=r"^ORD\d{6}$")
    customer_id: str = Field(pattern=r"^C\d{4}$")
    order_date: date
    order_hour: int = Field(ge=0, le=23)

    city: Literal[
        "Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune",
        "Chennai", "Jaipur", "Lucknow", "Indore", "Coimbatore"
    ]

    city_tier: Literal["Metro", "Tier-2"]

    cuisine_category: Literal[
        "North Indian", "South Indian", "Biryani",
        "Fast Food", "Desserts", "Chinese"
    ]

    membership_level: Literal["Basic", "Silver", "Gold"]

    payment_mode: Literal[
        "UPI", "Card", "Cash on Delivery", "Wallet"
    ]

    weather: Literal["Clear", "Rain"]

    items_count: int = Field(gt=0)
    order_value_inr: float = Field(gt=0)
    delivery_distance_km: float = Field(gt=0)
    promised_eta_min: int = Field(gt=0)
    actual_delivery_min: int = Field(gt=0)
    restaurant_rating: float = Field(ge=0, le=5)
    customer_age: float = Field(gt=0)
    customer_tenure_days: int = Field(ge=0)
    orders_last_90d: int = Field(ge=0)
    avg_order_value_inr: float = Field(gt=0)
    is_high_value_order: bool


class TicketInput(BaseModel):
    text: str = Field(min_length=1)


class AskInput(BaseModel):
    message: str = Field(min_length=1)
    session_id: str = Field(min_length=1)


# API endpoints

@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_version": MODEL_VERSION
    }


@app.post("/predict-risk")
def predict_risk(order: OrderInput):

    try:
        probability = predict_one(order.model_dump(mode="json"))

    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error))

    return {
        "risk_probability": probability,
        "risk_threshold": RISK_THRESHOLD,
        "risk_flag": probability >= RISK_THRESHOLD
    }


@app.post("/triage")
def triage(ticket: TicketInput):

    if not ticket.text.strip():
        raise HTTPException(status_code=422, detail="Empty ticket.")

    category, confidence = classify_ticket(ticket.text)

    return {
        "category": category,
        "confidence": confidence
    }


@app.post("/ask")
def ask(request: AskInput):

    if not request.message.strip() or not request.session_id.strip():
        raise HTTPException(
            status_code=422,
            detail="Message and session ID cannot be empty."
        )

    if request.session_id not in sessions:
        sessions[request.session_id] = Memory()

    result = run_agent(
        request.message,
        sessions[request.session_id]
    )

    response = {
        "answer": result["answer"],
        "trace": result["trace"]
    }

    if result["answer"].startswith("Sorry, enter a valid order ID"):
        return JSONResponse(status_code=422, content=response)

    if result["trace"] and "error" in result["trace"][0]["observation"]:
        return JSONResponse(status_code=404, content=response)

    return response


# F2 - Actual HTTP request and response logging

def generate_api_log():

    orders = pd.read_csv(ROOT / "data/processed/orders_clean.csv")

    records = orders.drop(columns="refund_requested").to_dict("records")

    invalid_order = dict(records[0])
    invalid_order.pop("customer_id")

    requests = [
        ("/predict-risk", records[0], 200),
        ("/predict-risk", records[1], 200),
        ("/predict-risk", invalid_order, 422),

        ("/triage", {
            "text": "My order has not arrived and it is late"
        }, 200),

        ("/triage", {
            "text": "Payment failed but my money was deducted"
        }, 200),

        ("/triage", {"text": ""}, 422),

        ("/ask", {
            "message": "My order ORD000266 was very late.",
            "session_id": "demo-session"
        }, 200),

        ("/ask", {
            "message": "Will I get any compensation for it?",
            "session_id": "demo-session"
        }, 200),

        ("/ask", {
            "message": "",
            "session_id": "demo-session"
        }, 422)
    ]

    report = [
        "# Part F - API and Prediction Benchmark",
        "",
        "## F1 - Server startup",
        "",
        "```powershell",
        "conda run -n swiggy-care python -m uvicorn app:app "
        "--host 127.0.0.1 --port 8000",
        "```",
        "",
        "## F2 - Actual HTTP Request and Response Log"
    ]

    statuses = []

    with httpx.Client(
        base_url="http://127.0.0.1:8000",
        timeout=120
    ) as client:

        health_response = client.get("/health")

        print("Health:", health_response.json())

        report.extend([
            "",
            "### GET /health",
            "",
            "```json",
            json.dumps(health_response.json(), indent=2),
            "```"
        ])

        for endpoint, payload, expected_status in requests:

            start = perf_counter()

            response = client.post(endpoint, json=payload)

            elapsed = (perf_counter() - start) * 1000

            passed = response.status_code == expected_status
            statuses.append(passed)

            print(
                endpoint, response.status_code,
                f"{elapsed:.2f} ms",
                "PASS" if passed else "FAIL"
            )

            report.extend([
                "",
                f"### POST {endpoint}",
                "",
                f"- HTTP status: {response.status_code}",
                f"- Expected status: {expected_status}",
                f"- Response time: {elapsed:.3f} ms",
                f"- Result: {'PASS' if passed else 'FAIL'}",
                "",
                "Request:",
                "",
                "```json",
                json.dumps(payload, indent=2),
                "```",
                "",
                "Response:",
                "",
                "```json",
                json.dumps(response.json(), indent=2, ensure_ascii=False),
                "```"
            ])

    # F3 - Compare single and batch prediction speeds

    # Warm up model and customer segment loading
    predict_one(records[0])

    start = perf_counter()

    for order in records[:100]:
        predict_one(order)

    single_time = (perf_counter() - start) * 1000

    start = perf_counter()

    batch = predict_batch(
        ROOT / "data/processed/orders_clean.csv",
        ROOT / "data/processed/risk_predictions.csv"
    )

    batch_time = (perf_counter() - start) * 1000

    # Verify 20 random single predictions against batch predictions

    sample = orders.sample(20, random_state=42)

    single_probabilities = [
        predict_one(order)
        for order in sample.drop(
            columns="refund_requested"
        ).to_dict("records")
    ]

    batch_probabilities = (
        batch.set_index("order_id")
        .loc[sample["order_id"], "risk_probability"]
        .to_numpy()
    )

    np.testing.assert_allclose(
        single_probabilities,
        batch_probabilities,
        atol=1e-9,
        rtol=0
    )

    benchmark = pd.DataFrame([
        {
            "Mode": "Real-time",
            "Orders": 100,
            "Total time (ms)": single_time,
            "Per-order time (ms)": single_time / 100
        },
        {
            "Mode": "Batch",
            "Orders": len(batch),
            "Total time (ms)": batch_time,
            "Per-order time (ms)": batch_time / len(batch)
        }
    ])

    print("\nPrediction benchmark:")
    print(benchmark.round(4).to_string(index=False))

    print("\nSingle and batch consistency: PASS")

    report.extend([
        "",
        "## F3 - Real-time versus Batch Prediction",
        "",
        "- Model loading is warmed up before timing.",
        "- Real-time timing covers 100 individual predictions.",
        "- Batch timing covers all 4,000 orders, including CSV I/O.",
        "",
        benchmark.to_markdown(index=False, floatfmt=".4f"),
        "",
        "- Real-time prediction suits live customer care conversations.",
        "- It provides an immediate result for an individual order.",
        "- Batch prediction suits scheduled proactive risk screening.",
        "- Orders can be evaluated together and flagged for human review.",
        "",
        "- Single and batch predictions match for 20 sampled orders.",
        "- Absolute tolerance: 1e-9.",
        "",
        f"- API tests passed: {sum(statuses)}/{len(statuses)}"
    ])

    (ROOT / "docs/api_log.md").write_text(
        "\n".join(report),
        encoding="utf-8"
    )

    print(f"\nAPI tests passed: {sum(statuses)}/{len(statuses)}")

    print("API log and benchmark generated successfully.")

    assert all(statuses), "One or more API tests failed."


if __name__ == "__main__":
    generate_api_log()