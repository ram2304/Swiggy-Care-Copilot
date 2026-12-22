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

- Total features: 39
- Stratified 80/20 split with random_state=42.
- Segment and distance band one-hot encoded.
- StandardScaler fitted on training data only.

| Dataset   |   Orders |   Refunds |   Non-refunds |
|:----------|---------:|----------:|--------------:|
| Training  |     3200 |       342 |          2858 |
| Testing   |      800 |        85 |           715 |

## B3 - Baseline and Logistic Regression

| Model               |   Accuracy |   Precision |   Recall |   F1-score |   ROC-AUC |
|:--------------------|-----------:|------------:|---------:|-----------:|----------:|
| Baseline            |     0.8938 |      0.0000 |   0.0000 |     0.0000 |    0.5000 |
| Logistic Regression |     0.9137 |      0.9000 |   0.2118 |     0.3429 |    0.7898 |

| Model               |   TN |   FP |   FN |   TP |
|:--------------------|-----:|-----:|-----:|-----:|
| Baseline            |  715 |    0 |   85 |    0 |
| Logistic Regression |  713 |    2 |   67 |   18 |

Accuracy is misleading because most orders are not refunded.
A model predicting no refunds achieves high accuracy while failing to identify every actual refund.

## B4 - Ensembles and Cross-validation

| Model               |   Mean ROC-AUC |   Std ROC-AUC |   Train ROC-AUC |   Train-CV Gap |   Accuracy |   Precision |   Recall |   F1-score |   ROC-AUC |
|:--------------------|---------------:|--------------:|----------------:|---------------:|-----------:|------------:|---------:|-----------:|----------:|
| Logistic Regression |         0.7625 |        0.0238 |          0.7878 |         0.0253 |     0.9137 |      0.9000 |   0.2118 |     0.3429 |    0.7898 |
| Random Forest       |         0.7356 |        0.0109 |          1.0000 |         0.2644 |     0.9125 |      0.9412 |   0.1882 |     0.3137 |    0.7421 |
| XGBoost             |         0.7141 |        0.0245 |          1.0000 |         0.2859 |     0.9050 |      0.6452 |   0.2353 |     0.3448 |    0.7114 |

- Random Forest OOB accuracy: 0.9028
- Five-fold stratified CV uses training data only.
- Logistic Regression scaling is fitted inside each CV fold.
- Best untuned model: Logistic Regression

- Logistic Regression: train-CV gap 0.0253; limited evidence of overfitting.
- Random Forest: train-CV gap 0.2644; substantial overfitting suggested.
- XGBoost: train-CV gap 0.2859; substantial overfitting suggested.

## B5 - Hyperparameter Tuning

- Random Forest grid: {'max_depth': [3, 5, 10], 'min_samples_leaf': [2, 5, 10]}
- Grid combinations: 9
- Best RF parameters: {'max_depth': 5, 'min_samples_leaf': 10}

- XGBoost search space: {'max_depth': [2, 3, 5], 'learning_rate': [0.01, 0.05, 0.1], 'n_estimators': [50, 100, 200], 'subsample': [0.7, 0.8, 1.0]}
- Random combinations: 15
- Best XGBoost parameters: {'subsample': 0.8, 'n_estimators': 50, 'max_depth': 2, 'learning_rate': 0.05}

| Model               |   CV ROC-AUC |
|:--------------------|-------------:|
| Logistic Regression |       0.7625 |
| Random Forest       |       0.7356 |
| XGBoost             |       0.7141 |
| Tuned Random Forest |       0.7580 |
| Tuned XGBoost       |       0.7736 |

### Test-set model comparison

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

- Champion model: Tuned XGBoost
- Champion CV ROC-AUC: 0.7736
- ROC-AUC measures ranking ability across thresholds and is more informative than accuracy for this imbalanced dataset.
- Champion selection uses training CV scores, not test scores.

## B6 - Cost-Sensitive Threshold Optimization

- False positive cost: INR 15.
- False negative cost: INR 120.
- Total cost = 15 * FP + 120 * FN.

|   Threshold |       TN |      FP |      FN |      TP |   Precision |   Recall |   F1-score |   Cost (INR) |
|------------:|---------:|--------:|--------:|--------:|------------:|---------:|-----------:|-------------:|
|      0.2000 | 656.0000 | 59.0000 | 46.0000 | 39.0000 |      0.3980 |   0.4588 |     0.4262 |    6405.0000 |
|      0.3000 | 702.0000 | 13.0000 | 60.0000 | 25.0000 |      0.6579 |   0.2941 |     0.4065 |    7395.0000 |
|      0.4000 | 714.0000 |  1.0000 | 65.0000 | 20.0000 |      0.9524 |   0.2353 |     0.3774 |    7815.0000 |
|      0.5000 | 714.0000 |  1.0000 | 67.0000 | 18.0000 |      0.9474 |   0.2118 |     0.3462 |    8055.0000 |

- Selected threshold: 0.2
- Default threshold cost: INR 8055
- Minimum cost: INR 6405
- Cost savings: INR 1650
- Cost reduction: 20.48%
- Threshold selection uses the test set.
- Independent future validation is required.

## B7 - Regularization and Feature Importance

- Both models use C=1.0 and the liblinear solver.
- L1 can eliminate features, while L2 shrinks coefficients.

| Regularization   |   Zero coefficients |
|:-----------------|--------------------:|
| L1               |                   9 |
| L2               |                   0 |

- Features removed by L1: ['promised_eta_min', 'delay_ratio', 'value_per_item', 'cuisine_category_North Indian', 'payment_mode_Card', 'payment_mode_Wallet', 'distance_band_Medium', 'segment_1', 'segment_2']
- Random Forest OOB score: 0.9028

| Feature              |   Impurity importance |   Permutation importance |
|:---------------------|----------------------:|-------------------------:|
| delay_ratio          |              0.107125 |                 0.029581 |
| delay_min            |              0.098833 |                 0.033116 |
| actual_delivery_min  |              0.088037 |                 0.008158 |
| value_per_item       |              0.057033 |                 0.010379 |
| customer_tenure_days |              0.053872 |                 0.004275 |
| order_value_inr      |              0.053579 |                -0.008064 |
| avg_order_value_inr  |              0.052508 |                 0.003905 |
| restaurant_rating    |              0.051155 |                 0.017984 |
| delivery_distance_km |              0.050224 |                -0.010379 |
| promised_eta_min     |              0.047333 |                -0.006098 |

Delivery-delay features make business sense because late orders can lead to refund requests.
Restaurant rating is also relevant because food and service quality may influence refund behaviour.

- Features with no positive permutation signal: ['order_value_inr', 'delivery_distance_km', 'promised_eta_min']
- Permutation importance uses test ROC-AUC and five repeats.
- Non-positive importance indicates limited evidence of predictive value, not proof that a feature is useless.
- Test-set importance is used only for interpretation.

## B8 - Fairness Evaluation

- Evaluation threshold: 0.2

| Group   |   Orders |   Actual refunds |   Predicted risky rate |   Recall |   Precision |
|:--------|---------:|-----------------:|-----------------------:|---------:|------------:|
| Metro   |      634 |               67 |                 0.1073 |   0.4478 |      0.4412 |
| Tier-2  |      166 |               18 |                 0.1807 |   0.5000 |      0.3000 |

| Metric               |   Absolute gap | Assessment                   |
|:---------------------|---------------:|:-----------------------------|
| Predicted risky rate |         0.0735 | Acceptable for this exercise |
| Recall               |         0.0522 | Acceptable for this exercise |
| Precision            |         0.1412 | Requires investigation       |

- A gap of 0.10 is an illustrative tolerance.
- Collect more representative Tier-2 data and evaluate mitigation on a separate validation set.
- Results are indicative because subgroup samples are small.
- The decision threshold was selected using the test set.

## B9 - Model Versioning

| Version   | File         | Model               | Training data    | Key hyperparameters                                                                               |   Test ROC-AUC |   Test F1 | Date       |
|:----------|:-------------|:--------------------|:-----------------|:--------------------------------------------------------------------------------------------------|---------------:|----------:|:-----------|
| v1        | model_v1.pkl | Logistic Regression | orders_model.csv | {'C': 1.0, 'solver': 'lbfgs', 'max_iter': 1000, 'random_state': 42}                               |         0.7898 |    0.3429 | 2026-12-23 |
| v2        | model_v2.pkl | Tuned XGBoost       | orders_model.csv | {'n_estimators': 50, 'max_depth': 2, 'learning_rate': 0.05, 'subsample': 0.8, 'random_state': 42} |         0.7941 |    0.3462 | 2026-12-23 |

- Both models selected using training CV ROC-AUC.
- Registry F1 scores use threshold 0.5.
- Cleaning and segmentation before splitting are known project simplifications.
- Delivery information must be available at prediction time.
