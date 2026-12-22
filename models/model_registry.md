# Model Registry

| Version   | File         | Model               | Training data    | Key hyperparameters                                                                               |   Test ROC-AUC |   Test F1 | Date       |
|:----------|:-------------|:--------------------|:-----------------|:--------------------------------------------------------------------------------------------------|---------------:|----------:|:-----------|
| v1        | model_v1.pkl | Logistic Regression | orders_model.csv | {'C': 1.0, 'solver': 'lbfgs', 'max_iter': 1000, 'random_state': 42}                               |         0.7898 |    0.3429 | 2026-12-23 |
| v2        | model_v2.pkl | Tuned XGBoost       | orders_model.csv | {'n_estimators': 50, 'max_depth': 2, 'learning_rate': 0.05, 'subsample': 0.8, 'random_state': 42} |         0.7941 |    0.3462 | 2026-12-23 |

Operational risk threshold: 0.2

Registry F1 uses the default threshold of 0.5.
