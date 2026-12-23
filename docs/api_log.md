# Part F - API and Prediction Benchmark

## F1 - Server startup

```powershell
conda run -n swiggy-care python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

## F2 - Actual HTTP Request and Response Log

### GET /health

```json
{
  "status": "healthy",
  "model_version": "v2"
}
```

### POST /predict-risk

- HTTP status: 200
- Expected status: 200
- Response time: 58.114 ms
- Result: PASS

Request:

```json
{
  "order_id": "ORD001627",
  "customer_id": "C0878",
  "order_date": "2026-03-16",
  "order_hour": 22,
  "city": "Mumbai",
  "city_tier": "Metro",
  "cuisine_category": "Biryani",
  "membership_level": "Silver",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 4,
  "order_value_inr": 864,
  "delivery_distance_km": 3.0,
  "promised_eta_min": 33,
  "actual_delivery_min": 57,
  "restaurant_rating": 3.4,
  "customer_age": 29.0,
  "customer_tenure_days": 654,
  "orders_last_90d": 4,
  "avg_order_value_inr": 766,
  "is_high_value_order": true
}
```

Response:

```json
{
  "risk_probability": 0.23216105997562408,
  "risk_threshold": 0.2,
  "risk_flag": true
}
```

### POST /predict-risk

- HTTP status: 200
- Expected status: 200
- Response time: 36.359 ms
- Result: PASS

Request:

```json
{
  "order_id": "ORD001259",
  "customer_id": "C0788",
  "order_date": "2026-06-17",
  "order_hour": 14,
  "city": "Jaipur",
  "city_tier": "Tier-2",
  "cuisine_category": "North Indian",
  "membership_level": "Gold",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 4,
  "order_value_inr": 276,
  "delivery_distance_km": 6.5,
  "promised_eta_min": 44,
  "actual_delivery_min": 55,
  "restaurant_rating": 4.1,
  "customer_age": 21.0,
  "customer_tenure_days": 633,
  "orders_last_90d": 21,
  "avg_order_value_inr": 337,
  "is_high_value_order": false
}
```

Response:

```json
{
  "risk_probability": 0.04864753410220146,
  "risk_threshold": 0.2,
  "risk_flag": false
}
```

### POST /predict-risk

- HTTP status: 422
- Expected status: 422
- Response time: 10.727 ms
- Result: PASS

Request:

```json
{
  "order_id": "ORD001627",
  "order_date": "2026-03-16",
  "order_hour": 22,
  "city": "Mumbai",
  "city_tier": "Metro",
  "cuisine_category": "Biryani",
  "membership_level": "Silver",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 4,
  "order_value_inr": 864,
  "delivery_distance_km": 3.0,
  "promised_eta_min": 33,
  "actual_delivery_min": 57,
  "restaurant_rating": 3.4,
  "customer_age": 29.0,
  "customer_tenure_days": 654,
  "orders_last_90d": 4,
  "avg_order_value_inr": 766,
  "is_high_value_order": true
}
```

Response:

```json
{
  "detail": [
    {
      "type": "missing",
      "loc": [
        "body",
        "customer_id"
      ],
      "msg": "Field required",
      "input": {
        "order_id": "ORD001627",
        "order_date": "2026-03-16",
        "order_hour": 22,
        "city": "Mumbai",
        "city_tier": "Metro",
        "cuisine_category": "Biryani",
        "membership_level": "Silver",
        "payment_mode": "UPI",
        "weather": "Clear",
        "items_count": 4,
        "order_value_inr": 864,
        "delivery_distance_km": 3.0,
        "promised_eta_min": 33,
        "actual_delivery_min": 57,
        "restaurant_rating": 3.4,
        "customer_age": 29.0,
        "customer_tenure_days": 654,
        "orders_last_90d": 4,
        "avg_order_value_inr": 766,
        "is_high_value_order": true
      }
    }
  ]
}
```

### POST /triage

- HTTP status: 200
- Expected status: 200
- Response time: 2740.052 ms
- Result: PASS

Request:

```json
{
  "text": "My order has not arrived and it is late"
}
```

Response:

```json
{
  "category": "late_delivery",
  "confidence": 0.9998171925544739
}
```

### POST /triage

- HTTP status: 200
- Expected status: 200
- Response time: 55.303 ms
- Result: PASS

Request:

```json
{
  "text": "Payment failed but my money was deducted"
}
```

Response:

```json
{
  "category": "payment_failure",
  "confidence": 0.9990002512931824
}
```

### POST /triage

- HTTP status: 422
- Expected status: 422
- Response time: 5.283 ms
- Result: PASS

Request:

```json
{
  "text": ""
}
```

Response:

```json
{
  "detail": [
    {
      "type": "string_too_short",
      "loc": [
        "body",
        "text"
      ],
      "msg": "String should have at least 1 character",
      "input": "",
      "ctx": {
        "min_length": 1
      }
    }
  ]
}
```

### POST /ask

- HTTP status: 200
- Expected status: 200
- Response time: 100.789 ms
- Result: PASS

Request:

```json
{
  "message": "My order ORD000266 was very late.",
  "session_id": "demo-session"
}
```

Response:

```json
{
  "answer": "Order ORD000266 in Bengaluru had a promised delivery time of 30 minutes and an actual delivery time of 134 minutes. Delivery delay: 104 minutes. Compensation: INR 100 wallet credit. Payment: UPI. Order value: INR 406.0. Membership: Gold. [P01]",
  "trace": [
    {
      "thought": "Validate and retrieve order information.",
      "action": "get_order_details",
      "action_input": "ORD000266",
      "observation": {
        "order_id": "ORD000266",
        "city": "Bengaluru",
        "payment_mode": "UPI",
        "promised_eta_min": 30,
        "actual_delivery_min": 134,
        "delay_min": 104,
        "order_value_inr": 406.0,
        "membership_level": "Gold"
      }
    },
    {
      "thought": "Apply P01 to the recorded delivery delay.",
      "action": "check_delay_compensation",
      "action_input": "ORD000266",
      "observation": {
        "order_id": "ORD000266",
        "delay_min": 104,
        "compensation_inr": 100,
        "policy_id": "P01"
      }
    }
  ]
}
```

### POST /ask

- HTTP status: 200
- Expected status: 200
- Response time: 103.079 ms
- Result: PASS

Request:

```json
{
  "message": "Will I get any compensation for it?",
  "session_id": "demo-session"
}
```

Response:

```json
{
  "answer": "Order ORD000266 in Bengaluru had a promised delivery time of 30 minutes and an actual delivery time of 134 minutes. Delivery delay: 104 minutes. Compensation: INR 100 wallet credit. Payment: UPI. Order value: INR 406.0. Membership: Gold. [P01]",
  "trace": [
    {
      "thought": "Validate and retrieve order information.",
      "action": "get_order_details",
      "action_input": "ORD000266",
      "observation": {
        "order_id": "ORD000266",
        "city": "Bengaluru",
        "payment_mode": "UPI",
        "promised_eta_min": 30,
        "actual_delivery_min": 134,
        "delay_min": 104,
        "order_value_inr": 406.0,
        "membership_level": "Gold"
      }
    },
    {
      "thought": "Apply P01 to the recorded delivery delay.",
      "action": "check_delay_compensation",
      "action_input": "ORD000266",
      "observation": {
        "order_id": "ORD000266",
        "delay_min": 104,
        "compensation_inr": 100,
        "policy_id": "P01"
      }
    }
  ]
}
```

### POST /ask

- HTTP status: 422
- Expected status: 422
- Response time: 3.440 ms
- Result: PASS

Request:

```json
{
  "message": "",
  "session_id": "demo-session"
}
```

Response:

```json
{
  "detail": [
    {
      "type": "string_too_short",
      "loc": [
        "body",
        "message"
      ],
      "msg": "String should have at least 1 character",
      "input": "",
      "ctx": {
        "min_length": 1
      }
    }
  ]
}
```

## F3 - Real-time versus Batch Prediction

- Model loading is warmed up before timing.
- Real-time timing covers 100 individual predictions.
- Batch timing covers all 4,000 orders, including CSV I/O.

| Mode      |   Orders |   Total time (ms) |   Per-order time (ms) |
|:----------|---------:|------------------:|----------------------:|
| Real-time |      100 |         3059.2796 |               30.5928 |
| Batch     |     4000 |           93.2717 |                0.0233 |

- Real-time prediction suits live customer care conversations.
- It provides an immediate result for an individual order.
- Batch prediction suits scheduled proactive risk screening.
- Orders can be evaluated together and flagged for human review.

- Single and batch predictions match for 20 sampled orders.
- Absolute tolerance: 1e-9.

- API tests passed: 9/9