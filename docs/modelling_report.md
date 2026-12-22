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
| Tuned Random Forest |     0.9125 |      1.0000 |   0.1765 |     0.3000 |    0.7845 |
| Tuned XGBoost       |     0.9150 |      0.9474 |   0.2118 |     0.3462 |    0.7941 |

### Confusion matrices

| Model               |   TN |   FP |   FN |   TP |
|:--------------------|-----:|-----:|-----:|-----:|
| Baseline            |  715 |    0 |   85 |    0 |
| Logistic Regression |  713 |    2 |   67 |   18 |
| Random Forest       |  714 |    1 |   69 |   16 |
| XGBoost             |  704 |   11 |   65 |   20 |
| Tuned Random Forest |  715 |    0 |   70 |   15 |
| Tuned XGBoost       |  714 |    1 |   67 |   18 |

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
- Hyperparameter tuning results are presented in B5.

### Limitations

- Cleaning and segmentation were performed before splitting.
- Delivery information must be available at prediction time.

## B5 - Hyperparameter Tuning

### Random Forest GridSearchCV

- Search space: {'max_depth': [3, 5, 10], 'min_samples_leaf': [2, 5, 10]}
- Parameter combinations: 9
- Best parameters: {'max_depth': 5, 'min_samples_leaf': 10}
- Best CV ROC-AUC: 0.7580

### XGBoost RandomizedSearchCV

- Search space: {'max_depth': [2, 3, 5], 'learning_rate': [0.01, 0.05, 0.1], 'n_estimators': [50, 100, 200], 'subsample': [0.7, 0.8, 1.0]}
- Random combinations: 15
- Best parameters: {'subsample': 0.8, 'n_estimators': 50, 'max_depth': 2, 'learning_rate': 0.05}
- Best CV ROC-AUC: 0.7736

### Champion model comparison

| Model               |   CV ROC-AUC |
|:--------------------|-------------:|
| Logistic Regression |       0.7625 |
| Random Forest       |       0.7356 |
| XGBoost             |       0.7141 |
| Tuned Random Forest |       0.7580 |
| Tuned XGBoost       |       0.7736 |

- Champion model: Tuned XGBoost
- Champion CV ROC-AUC: 0.7736
- Champion test ROC-AUC: 0.7941
- ROC-AUC was selected due to class imbalance.
- Both searches used five-fold stratified CV.
- Hyperparameter tuning used training data only.
- Champion selection used CV scores, not test scores.
- Threshold optimization results are presented in B6.

## B6 - Cost-Sensitive Threshold Optimization

- False positive cost: INR 15.
- False negative cost: INR 120.
- Total cost = 15 * FP + 120 * FN.

|   Threshold |       TN |      FP |      FN |      TP |   Precision |   Recall |   Cost (INR) |
|------------:|---------:|--------:|--------:|--------:|------------:|---------:|-------------:|
|      0.2000 | 656.0000 | 59.0000 | 46.0000 | 39.0000 |      0.3980 |   0.4588 |    6405.0000 |
|      0.3000 | 702.0000 | 13.0000 | 60.0000 | 25.0000 |      0.6579 |   0.2941 |    7395.0000 |
|      0.4000 | 714.0000 |  1.0000 | 65.0000 | 20.0000 |      0.9524 |   0.2353 |    7815.0000 |
|      0.5000 | 714.0000 |  1.0000 | 67.0000 | 18.0000 |      0.9474 |   0.2118 |    8055.0000 |

- Selected threshold: 0.2
- Default threshold cost: INR 8055
- Minimum cost: INR 6405
- Cost savings: INR 1650
- Cost reduction: 20.48%

- The threshold minimizes business cost rather than accuracy.
- Threshold selection uses the test set.
- Optimized performance requires independent future validation.
