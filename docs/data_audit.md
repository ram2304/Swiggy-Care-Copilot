# Data Audit

## Dataset overview

- Rows: 4080
- Columns: 21
- Exact duplicate rows: 80
- Unique orders: 4000
- Unique customers: 1048

## Column types and missing values

|                      | Data type   |   Missing values |
|:---------------------|:------------|-----------------:|
| order_id             | str         |                0 |
| customer_id          | str         |                0 |
| order_date           | str         |                0 |
| order_hour           | int64       |                0 |
| city                 | str         |                0 |
| city_tier            | str         |                0 |
| cuisine_category     | str         |                0 |
| membership_level     | str         |                0 |
| payment_mode         | str         |                0 |
| weather              | str         |                0 |
| items_count          | int64       |                0 |
| order_value_inr      | int64       |                0 |
| delivery_distance_km | float64     |                0 |
| promised_eta_min     | int64       |                0 |
| actual_delivery_min  | int64       |                0 |
| restaurant_rating    | float64     |              169 |
| customer_age         | float64     |              195 |
| customer_tenure_days | int64       |                0 |
| orders_last_90d      | int64       |                0 |
| avg_order_value_inr  | int64       |                0 |
| refund_requested     | int64       |                0 |

## Numeric descriptive statistics

|                      |     count |     mean |      std |      min |      25% |      50% |      75% |       max |
|:---------------------|----------:|---------:|---------:|---------:|---------:|---------:|---------:|----------:|
| order_hour           | 4080.0000 |  17.2833 |   3.7804 |  10.0000 |  14.0000 |  18.0000 |  20.0000 |   23.0000 |
| items_count          | 4080.0000 |   3.5892 |   1.5836 |   1.0000 |   2.0000 |   3.0000 |   5.0000 |    9.0000 |
| order_value_inr      | 4080.0000 | 397.3439 | 370.3997 |  95.0000 | 244.7500 | 312.0000 | 430.0000 | 8874.0000 |
| delivery_distance_km | 4080.0000 |   4.1320 |   2.3687 |   0.4000 |   2.4000 |   3.7000 |   5.4000 |   14.0000 |
| promised_eta_min     | 4080.0000 |  36.5123 |   9.9172 |  15.0000 |  29.0000 |  35.0000 |  42.0000 |   80.0000 |
| actual_delivery_min  | 4080.0000 |  50.9583 |  18.8397 |  13.0000 |  39.0000 |  49.0000 |  59.0000 |  290.0000 |
| restaurant_rating    | 3911.0000 |   4.0840 |   0.4919 |   2.5000 |   3.7000 |   4.1000 |   4.4000 |    5.0000 |
| customer_age         | 3885.0000 |  40.7977 |  13.8887 |  18.0000 |  28.0000 |  41.0000 |  53.0000 |   65.0000 |
| customer_tenure_days | 4080.0000 | 557.5735 | 293.4215 |   3.0000 | 417.7500 | 588.0000 | 755.0000 | 1309.0000 |
| orders_last_90d      | 4080.0000 |  10.9130 |   5.7751 |   1.0000 |   5.0000 |  13.0000 |  15.0000 |   22.0000 |
| avg_order_value_inr  | 4080.0000 | 370.7203 | 184.1743 | 156.0000 | 262.0000 | 298.5000 | 355.0000 |  963.0000 |
| refund_requested     | 4080.0000 |   0.1069 |   0.3090 |   0.0000 |   0.0000 |   0.0000 |   0.0000 |    1.0000 |

## Observations

- Duplicate rows are handled by the A5 cleaning function.
- Missing restaurant ratings and customer ages are handled using median imputation in A5.
- Raw data is preserved without modification.

## A5 - Data cleaning decisions

- Exact duplicate rows removed, keeping the first occurrence.
- Order dates converted using the explicit DD-MM-YYYY format.
- Missing restaurant ratings filled with the median rating.
- Missing customer ages filled with the median age.
- Median imputation reduces sensitivity to extreme values.
- High-value orders flagged using Q3 + 1.5 * IQR instead of deleting them.
- Raw dataset preserved without modification.

- Rows after cleaning: 4000
- Missing values remaining: 0
- Unique orders: 4000
- High-value orders flagged: 410


## A6 - Feature engineering decisions

- Extracted month, day of week and weekend indicators.
- Calculated delay_min as actual delivery minus promised ETA.
- Calculated delay_ratio as delay divided by promised ETA.
- Calculated value_per_item as order value divided by item count.
- Distance bands: Short (0-3 km), Medium (>3-6 km), Long (>6 km).
- Membership encoded as Basic=0, Silver=1 and Gold=2.
- Alphabetical encoding would place Gold before Silver, which does not reflect the actual membership hierarchy. Ordinal encoding preserves the meaningful ranking Basic < Silver < Gold.
- One-hot encoded city tier, cuisine, payment mode and weather.
- Fixed categories ensure consistent single-order predictions.
- Original identifiers and refund target are retained.
- Scaling is deferred until model training to avoid data leakage.
- Cleaning and customer segmentation use the full dataset as a project simplification. In production, learned preprocessing should be fitted on training data only.

- Feature dataset rows: 4000
- Feature dataset columns: 40
- Missing values: 0


## Additional cleaning justification

High-value orders are retained because expensive orders can represent
valid customer behaviour. Removing these rows would discard potentially
useful information for refund risk prediction.

## Reproducibility environment

- Python: 3.11.18
- NumPy: 2.4.6
- Pandas: 3.1.2

## Generated dataset counts

- Raw order rows: 4080
- Unique orders: 4000
- Duplicate rows: 80
- Unique customers: 1048
- Refund requests among unique orders: 427
- Refund rate: 10.675%
- Support tickets: 900
- Tickets per category: 150
- Policy sections: 12

The generated dataset counts match the reference counts provided in
the capstone document.