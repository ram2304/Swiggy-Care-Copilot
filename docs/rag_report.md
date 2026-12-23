# Part D - Retrieval-Augmented Generation

## D1 - Chunking

- Section chunks: 12
- Fixed-size chunks (200 characters): 15

### Fixed-size boundary examples

- F02: ' more after the promised ETA, the credit is 100\nINR. Credits are added automatically within 24 hours and do not need a request.\n\n## P02 - Refund Timelines\nApproved refunds go back to the original paym'

- F03: 'ent method. Wallet refunds are instant, UPI\nrefunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines\nstart when the refund is approved, not when the order was pl'

- F04: 'aced.\n\n## P03 - Missing or Wrong Items\nA missing or incorrect item must be reported within 2 hours of delivery. Care will either refund\nthe value of the affected item or arrange a replacement delivery'

Fixed-size splitting can break words, sentences and policy conditions.
Section-based splitting preserves the complete meaning of each policy.

## D2 - Embeddings and Similarity

- Section embedding shape: (12, 384)
- Fixed embedding shape: (15, 384)
- Vector pairs checked: 66
- Largest absolute difference: 4.4408920985e-16

## D3 - Vector Store

- Saved to data/processed/policy_store.json.
- Each entry contains a policy ID, original text and vector.
- Retrieval sorts chunks by descending cosine similarity.

## D4 - Retrieval Evaluation

| Method           | Hit@1   |   Hit@1 (%) | Hit@3   |   Hit@3 (%) |
|:-----------------|:--------|------------:|:--------|------------:|
| Section semantic | 10/12   |       83.33 | 11/12   |       91.67 |
| Fixed semantic   | 10/12   |       83.33 | 11/12   |       91.67 |
| Keyword          | 5/12    |       41.67 | 8/12    |       66.67 |

| Question                                                              | Expected   | Section semantic   | Fixed semantic   | Keyword   |
|:----------------------------------------------------------------------|:-----------|:-------------------|:-----------------|:----------|
| My food reached after an hour, do I get anything for the wait?        | P01        | P04                | P03, P04         | P04       |
| How long until the money is back in my bank account after cancelling? | P02        | P02                | P02              | P05       |
| They forgot to include my raita                                       | P03        | P03                | P02, P03         | P01       |
| The biryani was stone cold and soggy when it arrived                  | P04        | P04                | P03, P04         | P04       |
| Amount debited from my UPI but the order did not go through           | P05        | P05                | P04, P05         | P02       |
| Can I pay by cash for a 3000 rupee order?                             | P06        | P06                | P06, P07         | P01       |
| I changed my mind right after placing the order, any charge?          | P07        | P07                | P07              | P07       |
| Can I use two coupons together?                                       | P08        | P08                | P07, P08         | P01       |
| I got a new SIM and need to update my registered number               | P09        | P09                | P08, P09         | P09       |
| The app freezes whenever I open the cart                              | P10        | P10                | P10, P11         | P10       |
| Do Gold members pay delivery fee on small orders?                     | P11        | P11                | P06, P07         | P11       |
| Nobody solved my issue for three days, who do I talk to?              | P12        | P03                | P12              | P02       |

### Retrieval error analysis

- Q1: Section retrieval miss; possible ambiguity around wait versus late delivery compensation.
- Q1: Fixed retrieval miss; splitting may have removed relevant policy context.
- Q2: Vocabulary gap: money back versus refund.
- Q3: Vocabulary gap: forgot raita versus missing item.
- Q5: Vocabulary gap: debited versus deducted.
- Q6: Vocabulary gap: cash payment versus Cash on Delivery.
- Q8: Vocabulary gap: coupons versus promo codes.
- Q11: Fixed retrieval miss; splitting may have removed relevant policy context.
- Q12: Section retrieval miss; possible ambiguity around nobody solved versus unresolved ticket escalation.

## D5 - Prompt and Mock LLM

The mock LLM uses only the first context chunk.
It returns a source citation and makes no network calls.

### Example generated prompt

```text
Goal:
You are Swiggy Care Copilot. Answer customer questions using the provided care policies and conversation facts.

Question: "My food reached after an hour, do I get anything for the wait?"
History: []

Context:
[P04] ## P04 - Food Quality Complaints
Complaints about cold, stale, spilled or unhygienic food must be raised within 1 hour of delivery.
Verified complaints receive a refund of up to 100 percent of the affected item value and the
restaurant is flagged for review.

[P01] ## P01 - Late Delivery Compensation
When an order arrives 30 minutes or more after the promised ETA, the customer receives a 50
INR wallet credit. When it arrives 60 minutes or more after the promised ETA, the credit is 100
INR. Credits are added automatically within 24 hours and do not need a request.

[P03] ## P03 - Missing or Wrong Items
A missing or incorrect item must be reported within 2 hours of delivery. Care will either refund
the value of the affected item or arrange a replacement delivery, whichever the customer
prefers.

Constraint:
Answer only from the provided context.
Cite the relevant policy ID or memory source.
If the context is insufficient, say:
No policy found for this question.
Keep the answer under 80 words.

Format:
Answer text followed by the source citation in square brackets.

Example:
Question: How long does a card refund take?
Context: [P02] Card refunds take 5 to 7 business days.
Answer: Card refunds take 5 to 7 business days. [P02]

Question: What is the capital of Australia?
Context: INSUFFICIENT
Answer: No policy found for this question.
```

## D6 - Hallucination Check

- Lowest in-scope top-1 score: 0.276282
- Highest out-of-scope top-1 score: 0.138074
- Selected MIN_SCORE: 0.20717818
- The threshold was chosen using the observed score ranges.
- When ranges overlap, refusal of the three unrelated questions is prioritized.
- Independent queries are needed to validate this threshold.

| Question                                                              | Expected     |   Top-1 score | Answer                                                                                                                                                                                                                                                           | Correct   |
|:----------------------------------------------------------------------|:-------------|--------------:|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:----------|
| My food reached after an hour, do I get anything for the wait?        | P01          |      0.445999 | Complaints about cold, stale, spilled or unhygienic food must be raised within 1 hour of delivery. Verified complaints receive a refund of up to 100 percent of the affected item value and the restaurant is flagged for review. [P04]                          | False     |
| How long until the money is back in my bank account after cancelling? | P02          |      0.533959 | Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02] | True      |
| They forgot to include my raita                                       | P03          |      0.307988 | A missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery, whichever the customer prefers. [P03]                                                         | True      |
| The biryani was stone cold and soggy when it arrived                  | P04          |      0.276282 | Complaints about cold, stale, spilled or unhygienic food must be raised within 1 hour of delivery. Verified complaints receive a refund of up to 100 percent of the affected item value and the restaurant is flagged for review. [P04]                          | True      |
| Amount debited from my UPI but the order did not go through           | P05          |      0.519016 | If money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. If the reversal has not appeared after 48 hours, the customer should contact care with the transaction reference. [P05]                               | True      |
| Can I pay by cash for a 3000 rupee order?                             | P06          |      0.550656 | Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option. [P06]                                                                              | True      |
| I changed my mind right after placing the order, any charge?          | P07          |      0.408789 | An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled. [P07]                   | True      |
| Can I use two coupons together?                                       | P08          |      0.424650 | Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers. [P08]                                                                                 | True      |
| I got a new SIM and need to update my registered number               | P09          |      0.490538 | The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09]                    | True      |
| The app freezes whenever I open the cart                              | P10          |      0.530621 | For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10]                                                    | True      |
| Do Gold members pay delivery fee on small orders?                     | P11          |      0.662287 | Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11]                                                                               | True      |
| Nobody solved my issue for three days, who do I talk to?              | P12          |      0.332236 | A missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery, whichever the customer prefers. [P03]                                                         | False     |
| What is the capital of Australia?                                     | Out of scope |      0.020693 | No policy found for this question.                                                                                                                                                                                                                               | True      |
| Recommend a good laptop under 60000 rupees                            | Out of scope |      0.138074 | No policy found for this question.                                                                                                                                                                                                                               | True      |
| How do I invest in mutual funds?                                      | Out of scope |      0.046191 | No policy found for this question.                                                                                                                                                                                                                               | True      |

- Correct policy answers: 10/12
- Incorrect in-scope refusals: 0/12
- Correct out-of-scope refusals: 3/3

## D7 - RAG versus Fine-Tuning

- Care policies may change frequently.
- RAG retrieves the current policy instead of relying on memorized facts.
- Compensation thresholds can change without retraining a model.
- Updated policy sections only need to be embedded again.
- Source citations make answers easier to verify.
- Fine-tuning would require additional training data and computation.
- RAG reduces unsupported answers by providing relevant context.
- Trained models are better for refund-risk prediction because they learn statistical patterns from historical orders.