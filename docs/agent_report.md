# Part E - Care Agent

## E1 - Agent Tools

| Tool | Purpose |
|---|---|
| get_order_details | Look up cleaned order information |
| check_delay_compensation | Apply P01 thresholds |
| predict_refund_risk | Use the champion refund-risk model |
| search_policy | Retrieve top-3 relevant policies |

## E2 - Agent Rules

| Condition | Action |
|---|---|
| Empty message or malformed ID | Refuse without tools |
| Unknown order ID | get_order_details only, then refuse |
| Valid order ID | Retrieve details and check compensation |
| Explicit refund-risk question with order | Also predict risk |
| Compensation question without ID | Use remembered order |
| Personal reminder | Read key facts |
| Earlier question recall | Search vector memory |
| Introduction | Store and acknowledge key facts |
| Other customer-care query | Classify and search policies |

The loop follows perceive, reason, act and observe.

## E3 - Invalid Input Validation

- Empty input: Sorry, please enter a customer care question.
- Malformed ID: Sorry, enter a valid order ID such as ORD000123.
- Unknown ID: Sorry, Order ORD999999 not found. Please check the order ID.

### Unknown-order tool trace

```json
[
  {
    "thought": "Validate and retrieve order information.",
    "action": "get_order_details",
    "action_input": "ORD999999",
    "observation": {
      "error": "Order ORD999999 not found."
    }
  }
]
```

## E4 - Memory

- Conversation buffer stores user and AI messages.
- Key facts retain name, city and last order ID.
- Vector memory stores and retrieves embedded user turns.
- The prompt buffer is limited to 150 whitespace-separated words.
- Older messages remain in long-term memory.

## E5 - Scripted Conversation

|   Turn | User                                                          | Answer                                                                                                                                                                                                                                                           | Tools                                       |   Buffer tokens | Older turns dropped   | Recalled turns                  | Memory source       |
|-------:|:--------------------------------------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:--------------------------------------------|----------------:|:----------------------|:--------------------------------|:--------------------|
|      1 | Hi, I am Aarav from Pune.                                     | Hello Aarav from Pune. How may I help you today? [MEMORY]                                                                                                                                                                                                        | None                                        |               0 | False                 | None                            | Key facts           |
|      2 | My order ORD000266 was very late.                             | Order ORD000266 in Bengaluru had a promised delivery time of 30 minutes and an actual delivery time of 134 minutes. Delivery delay: 104 minutes. Compensation: INR 100 wallet credit. Payment: UPI. Order value: INR 406.0. Membership: Gold. [P01]              | get_order_details, check_delay_compensation |              17 | False                 | Turn 1: 0.1524                  | None                |
|      3 | Will I get any compensation for it?                           | Order ORD000266 in Bengaluru had a promised delivery time of 30 minutes and an actual delivery time of 134 minutes. Delivery delay: 104 minutes. Compensation: INR 100 wallet credit. Payment: UPI. Order value: INR 406.0. Membership: Gold. [P01]              | get_order_details, check_delay_compensation |              61 | False                 | Turn 2: 0.1132, Turn 1: 0.0451  | Remembered order ID |
|      4 | Also what is the refund timeline for UPI?                     | Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02] | search_policy                               |             106 | False                 | Turn 2: 0.2707, Turn 3: 0.2178  | None                |
|      5 | Can I use two promo codes next time?                          | Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers. [P08]                                                                                 | search_policy                               |             142 | True                  | Turn 2: 0.2399, Turn 3: 0.1533  | None                |
|      6 | How do I change my registered mobile number?                  | The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09]                    | search_policy                               |             133 | True                  | Turn 5: 0.2203, Turn 2: 0.1347  | None                |
|      7 | Do Gold members get free delivery?                            | Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11]                                                                               | search_policy                               |             130 | True                  | Turn 2: 0.1921, Turn 3: 0.1879  | None                |
|      8 | The app freezes on the cart page.                             | For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10]                                                    | search_policy                               |             115 | True                  | Turn 2: 0.1882, Turn 7: 0.1296  | None                |
|      9 | What is the cancellation fee after the restaurant accepts?    | An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled. [P07]                   | search_policy                               |             148 | True                  | Turn 4: 0.3241, Turn 7: 0.3065  | None                |
|     10 | Is Cash on Delivery allowed for a 2500 rupee order?           | Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option. [P06]                                                                              | search_policy                               |             131 | True                  | Turn 7: 0.4200, Turn 9: 0.2303  | None                |
|     11 | Remind me which order I complained about and what is my name? | Your name is Aarav. You complained about order ORD000266. [MEMORY]                                                                                                                                                                                               | None                                        |             134 | True                  | Turn 2: 0.4922, Turn 3: 0.1880  | Key facts           |
|     12 | What did I ask earlier about changing my number?              | In turn 6, you asked: How do I change my registered mobile number? Similarity score: 0.5552. [MEMORY]                                                                                                                                                            | None                                        |             149 | True                  | Turn 6: 0.5552, Turn 11: 0.3059 | Vector memory       |

## E6 - Memory Validation

- Turn 3 remembered order: PASS
- Turn 11 key facts: PASS
- Turn 12 vector recall: PASS

## E7 - Scenario Evaluation

|   Scenario | Message                                         | Expected                              | Tools called                                | Delay   | Compensation INR   | Answer                                                                                                                                                                                                                                                           | Result   |
|-----------:|:------------------------------------------------|:--------------------------------------|:--------------------------------------------|:--------|:-------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:---------|
|          1 | ORD000266 was delivered so late, what do I get? | Delay 104, INR 100                    | get_order_details, check_delay_compensation | 104     | 100                | Order ORD000266 in Bengaluru had a promised delivery time of 30 minutes and an actual delivery time of 134 minutes. Delivery delay: 104 minutes. Compensation: INR 100 wallet credit. Payment: UPI. Order value: INR 406.0. Membership: Gold. [P01]              | PASS     |
|          2 | Order ORD000047 arrived late                    | Delay 58, INR 50                      | get_order_details, check_delay_compensation | 58      | 50                 | Order ORD000047 in Bengaluru had a promised delivery time of 41 minutes and an actual delivery time of 99 minutes. Delivery delay: 58 minutes. Compensation: INR 50 wallet credit. Payment: UPI. Order value: INR 751.0. Membership: Silver. [P01]               | PASS     |
|          3 | ORD000009 reached after a long wait             | Delay 30, INR 50                      | get_order_details, check_delay_compensation | 30      | 50                 | Order ORD000009 in Coimbatore had a promised delivery time of 37 minutes and an actual delivery time of 67 minutes. Delivery delay: 30 minutes. Compensation: INR 50 wallet credit. Payment: Card. Order value: INR 204.0. Membership: Gold. [P01]               | PASS     |
|          4 | ORD000001 was a bit late                        | Delay 29, INR 0                       | get_order_details, check_delay_compensation | 29      | 0                  | Order ORD000001 in Bengaluru had a promised delivery time of 31 minutes and an actual delivery time of 60 minutes. Delivery delay: 29 minutes. Compensation: INR 0 wallet credit. Payment: UPI. Order value: INR 334.0. Membership: Gold. [P01]                  | PASS     |
|          5 | ORD000002 was fine, just checking the status    | Delay 8, INR 0                        | get_order_details, check_delay_compensation | 8       | 0                  | Order ORD000002 in Hyderabad had a promised delivery time of 29 minutes and an actual delivery time of 37 minutes. Delivery delay: 8 minutes. Compensation: INR 0 wallet credit. Payment: UPI. Order value: INR 688.0. Membership: Silver. [P01]                 | PASS     |
|          6 | ORD999999 never reached me                      | Unknown order; only get_order_details | get_order_details                           | -       | -                  | Sorry, Order ORD999999 not found. Please check the order ID.                                                                                                                                                                                                     | PASS     |
|          7 | Where is ORD00026?                              | Malformed ID; no tools                | None                                        | -       | -                  | Sorry, enter a valid order ID such as ORD000123.                                                                                                                                                                                                                 | PASS     |
|          8 | How long does a card refund take?               | Policy P02 cited                      | search_policy                               | -       | -                  | Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02] | PASS     |

### Refund-risk tool demonstration

Order ORD000266 has an estimated refund-risk probability of 77.67%. Risk flag: True. High-risk orders require human review before automatic rejection. [P12]

```json
[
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
  },
  {
    "thought": "The customer requested a refund-risk estimate.",
    "action": "predict_refund_risk",
    "action_input": "ORD000266",
    "observation": {
      "order_id": "ORD000266",
      "risk_probability": 0.7767369747161865,
      "risk_threshold": 0.2,
      "risk_flag": true
    }
  }
]
```

## Single Agent versus Multiple Agents

- A single agent is sufficient for this small project.
- It keeps routing and memory management simple.
- Explicit rules make tool decisions easier to inspect.
- Multiple agents would become useful at a larger scale.
- A triage agent could classify and forward customer requests.
- An order agent could handle order details and compensation.
- A policy agent could retrieve relevant care policies.
- A coordinator would share customer context and combine results.