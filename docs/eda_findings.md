# Exploratory Data Analysis

Analysis uses 4080 raw orders, including 80 duplicate rows.
Missing values are excluded from relevant calculations.

## A4(a) Five-number summary

|                      |     Min |       Q1 |   Median |       Q3 |       Max |   Skewness |
|:---------------------|--------:|---------:|---------:|---------:|----------:|-----------:|
| order_value_inr      | 95.0000 | 244.7500 | 312.0000 | 430.0000 | 8874.0000 |    12.3420 |
| delivery_distance_km |  0.4000 |   2.4000 |   3.7000 |   5.4000 |   14.0000 |     1.0593 |
| actual_delivery_min  | 13.0000 |  39.0000 |  49.0000 |  59.0000 |  290.0000 |     2.6294 |
| restaurant_rating    |  2.5000 |   3.7000 |   4.1000 |   4.4000 |    5.0000 |    -0.1385 |

**Most skewed feature:** order_value_inr, because its distribution has a pronounced right tail and the largest absolute skewness (12.3420).

## A4(b) IQR outlier counts

Outliers are values below Q1 - 1.5 × IQR or above Q3 + 1.5 × IQR.

| Feature              |      IQR |   Lower fence |   Upper fence |   Outlier count |
|:---------------------|---------:|--------------:|--------------:|----------------:|
| order_value_inr      | 185.2500 |      -33.1250 |      707.8750 |             421 |
| delivery_distance_km |   3.0000 |       -2.1000 |        9.9000 |             106 |
| actual_delivery_min  |  20.0000 |        9.0000 |       89.0000 |             108 |
| restaurant_rating    |   0.7000 |        2.6500 |        5.4500 |              13 |

## A4(c) Correlation with refund_requested

Pearson correlations sorted by absolute value. The target's self-correlation is included for completeness.

|                      |   Correlation |
|:---------------------|--------------:|
| refund_requested     |        1.0000 |
| actual_delivery_min  |        0.3343 |
| restaurant_rating    |       -0.1204 |
| order_hour           |        0.0769 |
| items_count          |        0.0512 |
| orders_last_90d      |       -0.0337 |
| avg_order_value_inr  |        0.0334 |
| delivery_distance_km |        0.0197 |
| promised_eta_min     |        0.0170 |
| customer_tenure_days |       -0.0154 |
| customer_age         |       -0.0062 |
| order_value_inr      |        0.0004 |

## A4(d) Grouped refund rates

### city_tier

| city_tier   |   Refund rate (%) |
|:------------|------------------:|
| Metro       |           10.0555 |
| Tier-2      |           13.1265 |

### payment_mode

| payment_mode     |   Refund rate (%) |
|:-----------------|------------------:|
| Card             |           10.9499 |
| Cash on Delivery |           12.0690 |
| UPI              |           10.0091 |
| Wallet           |           11.4833 |

### weather

| weather   |   Refund rate (%) |
|:----------|------------------:|
| Clear     |            9.7908 |
| Rain      |           14.4686 |
