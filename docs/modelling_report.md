# Modelling Report

## B1 - Customer Segmentation

### Methodology

- Created one row per customer using customer_id.
- Used ordering frequency, average order value and tenure.
- StandardScaler was used to ensure comparable feature scales.
- Evaluated K-Means for K = 2 to 6 with random_state=42.
- Refund labels were not used during clustering.

### K-Means evaluation

|        K |     Inertia |   Silhouette |
|---------:|------------:|-------------:|
| 2.000000 | 1761.794570 |     0.481485 |
| 3.000000 |  465.906147 |     0.700049 |
| 4.000000 |  362.447989 |     0.582470 |
| 5.000000 |  305.302190 |     0.576987 |
| 6.000000 |  283.043882 |     0.560690 |

### Optimal K selection

K = 3 was selected because it has the highest silhouette score and a clear elbow in inertia.

### Customer segment profiles

|   segment |   orders_last_90d |   avg_order_value_inr |   customer_tenure_days |   customer_count | segment_name         |   refund_rate_pct |
|----------:|------------------:|----------------------:|-----------------------:|-----------------:|:---------------------|------------------:|
|         0 |              2.22 |                325.95 |                  60.99 |              366 | New Customers        |             11.41 |
|         1 |             14.00 |                278.58 |                 704.57 |              412 | Frequent Customers   |              9.90 |
|         2 |              5.12 |                740.00 |                 510.99 |              270 | High-Value Customers |             12.78 |

### Business findings

- New Customers have low ordering frequency and short tenure.
- Frequent Customers order most often and have long tenure.
- High-Value Customers have the highest average order value.
- High-Value Customers have the highest observed refund rate.
- Frequent Customers have the lowest observed refund rate.

### Validation

- Unique customers: 1048
- Total orders: 4000
- Missing segments: 0

### Saved files

- data/processed/customer_segments.csv
- data/processed/orders_model.csv
- models/segmenter.pkl