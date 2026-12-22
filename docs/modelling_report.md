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

## B2 - Refund Risk Prediction

### Dataset preparation

- Total features: 39
- Training orders: 3200
- Testing orders: 800
- Training refunds: 342
- Training non-refunds: 2858
- Testing refunds: 85
- Testing non-refunds: 715
- Stratified 80/20 split with random_state=42.
- Segment and distance band one-hot encoded.
- StandardScaler fitted only on training data.

### Test-set performance

| Model               |   Accuracy |   Precision |   Recall |   F1-score |   ROC-AUC |
|:--------------------|-----------:|------------:|---------:|-----------:|----------:|
| Baseline            |     0.8938 |      0.0000 |   0.0000 |     0.0000 |    0.5000 |
| Logistic Regression |     0.9137 |      0.9000 |   0.2118 |     0.3429 |    0.7898 |
| Random Forest       |     0.9125 |      0.9412 |   0.1882 |     0.3137 |    0.7421 |
| XGBoost             |     0.9050 |      0.6452 |   0.2353 |     0.3448 |    0.7114 |

### Confusion matrices

| Model               |   TN |   FP |   FN |   TP |
|:--------------------|-----:|-----:|-----:|-----:|
| Baseline            |  715 |    0 |   85 |    0 |
| Logistic Regression |  713 |    2 |   67 |   18 |
| Random Forest       |  714 |    1 |   69 |   16 |
| XGBoost             |  704 |   11 |   65 |   20 |

## B4 - Ensembles and Cross-validation

- Random Forest OOB accuracy: 0.9028
- Random Forest and XGBoost use unscaled features.
- Five-fold stratified CV uses training data only.
- ROC-AUC evaluates ranking under class imbalance.
- Logistic Regression scaling is fitted within each fold.

### Cross-validation and overfitting analysis

| Model               |   Mean ROC-AUC |   Std ROC-AUC |   Train ROC-AUC |   Train-CV Gap |
|:--------------------|---------------:|--------------:|----------------:|---------------:|
| Logistic Regression |         0.7625 |        0.0238 |          0.7878 |         0.0253 |
| Random Forest       |         0.7356 |        0.0109 |          1.0000 |         0.2644 |
| XGBoost             |         0.7141 |        0.0245 |          1.0000 |         0.2859 |

### Findings

- Best untuned model by mean CV ROC-AUC: Logistic Regression.
- Logistic Regression has a small train-CV gap.
- Random Forest and XGBoost show substantial overfitting.
- All trained classifiers have relatively low refund recall.
- Hyperparameter tuning and threshold selection are pending.

### Limitations

- Cleaning and segmentation were performed before splitting.
- Delivery information must be available at prediction time.
