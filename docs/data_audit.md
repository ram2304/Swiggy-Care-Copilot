# Part A - Data Audit

## 1. Dataset overview

This dataset is synthetic and was generated using the original capstone generator with seed 2604.

| Metric | Value |
|---|---:|
| Raw rows | 4080 |
| Columns | 21 |
| Exact duplicate rows | 80 |
| Unique orders | 4000 |
| Distinct customers | 1048 |
| Refund requests | 427 |
| Refund rate | 10.675% |

## 2. Software versions

| Software | Version |
|---|---|
| Python | 3.11.18 |
| NumPy | 2.4.6 |
| Pandas | 3.1.2 |

## 3. Column data types and missing values

| Column               | Data type   |   Missing values |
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

## 4. Numeric descriptive statistics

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

## 5. Initial data quality observations

- The raw dataset contains 80 exact duplicate rows.
- Restaurant rating contains 169 missing values.
- Customer age contains 195 missing values.
- Order dates require explicit datetime conversion.
- Order values require outlier analysis.
- The raw dataset must remain unchanged.

## 6. Cleaning decisions

Pending Task A5 implementation and validation.

## 7. Feature engineering decisions

Pending Task A6 implementation and validation.
