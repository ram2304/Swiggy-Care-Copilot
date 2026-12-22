from pathlib import Path
from datetime import date

import pandas as pd
import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline, Pipeline
from sklearn.model_selection import (
    train_test_split, StratifiedKFold, cross_val_score,
    GridSearchCV, RandomizedSearchCV
)
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix
)
from sklearn.inspection import permutation_importance
from xgboost import XGBClassifier

from src.predict import RISK_THRESHOLD


ROOT_DIR = Path(__file__).resolve().parents[1]
SEED = 42


def evaluate(y, pred, prob):
    """Calculate classification metrics."""

    return {
        "Accuracy": accuracy_score(y, pred),
        "Precision": precision_score(y, pred, zero_division=0),
        "Recall": recall_score(y, pred, zero_division=0),
        "F1-score": f1_score(y, pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y, prob)
    }


def markdown(df):
    return df.to_markdown(index=False, floatfmt=".4f")


if __name__ == "__main__":

    report = []

    def section(title, *content):
        """Add a section to the report and print its contents."""

        lines = [f"## {title}", "", *content, ""]
        report.extend(lines)
        print("\n".join(lines))

    # B2 - Dataset preparation

    orders = pd.read_csv(
        ROOT_DIR / "data/processed/orders_model.csv"
    )

    y = orders["refund_requested"]

    X = orders.drop(columns=[
        "order_id", "customer_id", "order_date",
        "city", "membership_level", "refund_requested"
    ])

    X = pd.get_dummies(
        X, columns=["distance_band", "segment"], dtype=int
    ).astype(float)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )

    cv = StratifiedKFold(
        n_splits=5, shuffle=True, random_state=SEED
    )

    split_counts = pd.DataFrame({
        "Dataset": ["Training", "Testing"],
        "Orders": [len(y_train), len(y_test)],
        "Refunds": [y_train.sum(), y_test.sum()],
        "Non-refunds": [(y_train == 0).sum(), (y_test == 0).sum()]
    })

    section(
        "B2 - Refund Risk Prediction",
        f"- Total features: {X.shape[1]}",
        "- Stratified 80/20 split with random_state=42.",
        "- Segment and distance band one-hot encoded.",
        "- StandardScaler fitted on training data only.",
        "",
        markdown(split_counts)
    )

    # B3 - Baseline and Logistic Regression

    baseline = DummyClassifier(strategy="constant", constant=0)

    lr = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, random_state=SEED)
    )

    baseline.fit(X_train, y_train)
    lr.fit(X_train, y_train)

    # B4 - Random Forest and XGBoost

    rf = RandomForestClassifier(
        oob_score=True, random_state=SEED
    )

    xgb = XGBClassifier(
        random_state=SEED, eval_metric="logloss"
    )

    rf.fit(X_train, y_train)
    xgb.fit(X_train, y_train)

    untuned_models = {
        "Logistic Regression": lr,
        "Random Forest": rf,
        "XGBoost": xgb
    }

    models = {"Baseline": baseline, **untuned_models}

    cv_rows = []

    for name, model in untuned_models.items():

        scores = cross_val_score(
            model, X_train, y_train, cv=cv, scoring="roc_auc"
        )

        train_auc = roc_auc_score(
            y_train, model.predict_proba(X_train)[:, 1]
        )

        cv_rows.append({
            "Model": name,
            "Mean ROC-AUC": scores.mean(),
            "Std ROC-AUC": scores.std(),
            "Train ROC-AUC": train_auc,
            "Train-CV Gap": train_auc - scores.mean()
        })

    cv_results = pd.DataFrame(cv_rows)

    cv_scores = dict(zip(
        cv_results["Model"], cv_results["Mean ROC-AUC"]
    ))

    best_untuned = max(cv_scores, key=cv_scores.get)

    # B5 - Hyperparameter tuning

    rf_params = {
        "max_depth": [3, 5, 10],
        "min_samples_leaf": [2, 5, 10]
    }

    rf_grid = GridSearchCV(
        RandomForestClassifier(oob_score=True, random_state=SEED),
        rf_params, cv=cv, scoring="roc_auc", n_jobs=-1
    )

    rf_grid.fit(X_train, y_train)

    xgb_params = {
        "max_depth": [2, 3, 5],
        "learning_rate": [0.01, 0.05, 0.1],
        "n_estimators": [50, 100, 200],
        "subsample": [0.7, 0.8, 1.0]
    }

    xgb_search = RandomizedSearchCV(
        XGBClassifier(
            random_state=SEED, eval_metric="logloss", n_jobs=1
        ),
        xgb_params, n_iter=15, cv=cv,
        scoring="roc_auc", random_state=SEED, n_jobs=-1
    )

    xgb_search.fit(X_train, y_train)

    models["Tuned Random Forest"] = rf_grid.best_estimator_
    models["Tuned XGBoost"] = xgb_search.best_estimator_

    cv_scores["Tuned Random Forest"] = rf_grid.best_score_
    cv_scores["Tuned XGBoost"] = xgb_search.best_score_

    champion_name = max(cv_scores, key=cv_scores.get)
    champion = models[champion_name]

    # Evaluate all models

    comparison = []
    matrices = []

    for name, model in models.items():

        pred = model.predict(X_test)
        prob = model.predict_proba(X_test)[:, 1]

        comparison.append({
            "Model": name,
            **evaluate(y_test, pred, prob)
        })

        tn, fp, fn, tp = confusion_matrix(
            y_test, pred, labels=[0, 1]
        ).ravel()

        matrices.append({
            "Model": name,
            "TN": tn, "FP": fp, "FN": fn, "TP": tp
        })

    comparison = pd.DataFrame(comparison)
    matrices = pd.DataFrame(matrices)

    section(
        "B3 - Baseline and Logistic Regression",
        markdown(comparison.iloc[:2]),
        "",
        markdown(matrices.iloc[:2]),
        "",
        "Accuracy is misleading because most orders are not refunded.",
        "A model predicting no refunds achieves high accuracy while "
        "failing to identify every actual refund."
    )

    combined_cv = cv_results.merge(comparison, on="Model")

    section(
        "B4 - Ensembles and Cross-validation",
        markdown(combined_cv),
        "",
        f"- Random Forest OOB accuracy: {rf.oob_score_:.4f}",
        "- Five-fold stratified CV uses training data only.",
        "- Logistic Regression scaling is fitted inside each CV fold.",
        f"- Best untuned model: {best_untuned}",
        "",
        *[
            f"- {row['Model']}: train-CV gap "
            f"{row['Train-CV Gap']:.4f}; "
            + (
                "substantial overfitting suggested."
                if row["Train-CV Gap"] > 0.10
                else "limited evidence of overfitting."
            )
            for _, row in cv_results.iterrows()
        ]
    )

    tuning_scores = pd.DataFrame({
        "Model": list(cv_scores),
        "CV ROC-AUC": list(cv_scores.values())
    })

    section(
        "B5 - Hyperparameter Tuning",
        f"- Random Forest grid: {rf_params}",
        f"- Grid combinations: {len(rf_grid.cv_results_['params'])}",
        f"- Best RF parameters: {rf_grid.best_params_}",
        "",
        f"- XGBoost search space: {xgb_params}",
        f"- Random combinations: {len(xgb_search.cv_results_['params'])}",
        f"- Best XGBoost parameters: {xgb_search.best_params_}",
        "",
        markdown(tuning_scores),
        "",
        "### Test-set model comparison",
        "",
        markdown(comparison),
        "",
        "### Confusion matrices",
        "",
        markdown(matrices),
        "",
        f"- Champion model: {champion_name}",
        f"- Champion CV ROC-AUC: {cv_scores[champion_name]:.4f}",
        "- ROC-AUC measures ranking ability across thresholds and is "
        "more informative than accuracy for this imbalanced dataset.",
        "- Champion selection uses training CV scores, not test scores."
    )

    # B6 - Cost-sensitive threshold optimization

    champion_prob = champion.predict_proba(X_test)[:, 1]

    threshold_rows = []

    for threshold in [0.2, 0.3, 0.4, 0.5]:

        pred = (champion_prob >= threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_test, pred, labels=[0, 1]
        ).ravel()

        threshold_rows.append({
            "Threshold": threshold,
            "TN": tn, "FP": fp, "FN": fn, "TP": tp,
            "Precision": precision_score(y_test, pred, zero_division=0),
            "Recall": recall_score(y_test, pred, zero_division=0),
            "F1-score": f1_score(y_test, pred, zero_division=0),
            "Cost (INR)": 15 * fp + 120 * fn
        })

    thresholds = pd.DataFrame(threshold_rows)

    best_row = thresholds.loc[thresholds["Cost (INR)"].idxmin()]

    best_threshold = float(best_row["Threshold"])
    minimum_cost = int(best_row["Cost (INR)"])

    default_cost = int(
        thresholds.loc[
            thresholds["Threshold"] == 0.5, "Cost (INR)"
        ].iloc[0]
    )

    savings = default_cost - minimum_cost

    section(
        "B6 - Cost-Sensitive Threshold Optimization",
        "- False positive cost: INR 15.",
        "- False negative cost: INR 120.",
        "- Total cost = 15 * FP + 120 * FN.",
        "",
        markdown(thresholds),
        "",
        f"- Selected threshold: {best_threshold}",
        f"- Default threshold cost: INR {default_cost}",
        f"- Minimum cost: INR {minimum_cost}",
        f"- Cost savings: INR {savings}",
        f"- Cost reduction: {100 * savings / default_cost:.2f}%",
        "- Threshold selection uses the test set.",
        "- Independent future validation is required."
    )

    if best_threshold != RISK_THRESHOLD:
        raise ValueError(
            f"Update RISK_THRESHOLD in predict.py to {best_threshold}"
        )

    # B7 - Regularization and feature importance

    X_train_scaled = lr.named_steps["standardscaler"].transform(X_train)

    regularization_rows = []

    for name, ratio in [("L1", 1.0), ("L2", 0.0)]:

        model = LogisticRegression(
            l1_ratio=ratio, solver="liblinear",
            C=1.0, max_iter=1000, random_state=SEED
        )

        model.fit(X_train_scaled, y_train)

        zero_mask = model.coef_[0] == 0

        regularization_rows.append({
            "Regularization": name,
            "Zero coefficients": int(zero_mask.sum())
        })

        if name == "L1":
            removed_features = X.columns[zero_mask].tolist()

    regularization = pd.DataFrame(regularization_rows)

    permutation = permutation_importance(
        rf, X_test, y_test, scoring="roc_auc",
        n_repeats=5, random_state=SEED, n_jobs=-1
    )

    importance = pd.DataFrame({
        "Feature": X.columns,
        "Impurity importance": rf.feature_importances_,
        "Permutation importance": permutation.importances_mean
    })

    top_features = importance.nlargest(10, "Impurity importance")

    weak_features = top_features.loc[
        top_features["Permutation importance"] <= 0, "Feature"
    ].tolist()

    section(
        "B7 - Regularization and Feature Importance",
        "- Both models use C=1.0 and the liblinear solver.",
        "- L1 can eliminate features, while L2 shrinks coefficients.",
        "",
        markdown(regularization),
        "",
        f"- Features removed by L1: {removed_features}",
        f"- Random Forest OOB score: {rf.oob_score_:.4f}",
        "",
        top_features.to_markdown(index=False, floatfmt=".6f"),
        "",
        "Delivery-delay features make business sense because late "
        "orders can lead to refund requests.",
        "Restaurant rating is also relevant because food and service "
        "quality may influence refund behaviour.",
        "",
        f"- Features with no positive permutation signal: {weak_features}",
        "- Permutation importance uses test ROC-AUC and five repeats.",
        "- Non-positive importance indicates limited evidence of "
        "predictive value, not proof that a feature is useless.",
        "- Test-set importance is used only for interpretation."
    )

    # B8 - Fairness evaluation

    risk_pred = (champion_prob >= RISK_THRESHOLD).astype(int)

    fairness_rows = []

    for group in ["Metro", "Tier-2"]:

        mask = X_test["city_tier_" + group] == 1

        actual = y_test[mask]
        predicted = risk_pred[mask.to_numpy()]

        fairness_rows.append({
            "Group": group,
            "Orders": len(actual),
            "Actual refunds": int(actual.sum()),
            "Predicted risky rate": predicted.mean(),
            "Recall": recall_score(actual, predicted, zero_division=0),
            "Precision": precision_score(actual, predicted, zero_division=0)
        })

    fairness = pd.DataFrame(fairness_rows)

    gap_rows = []

    for metric in ["Predicted risky rate", "Recall", "Precision"]:

        gap = abs(fairness[metric].iloc[0] - fairness[metric].iloc[1])

        gap_rows.append({
            "Metric": metric,
            "Absolute gap": gap,
            "Assessment": (
                "Acceptable for this exercise"
                if gap <= 0.10
                else "Requires investigation"
            )
        })

    section(
        "B8 - Fairness Evaluation",
        f"- Evaluation threshold: {RISK_THRESHOLD}",
        "",
        markdown(fairness),
        "",
        markdown(pd.DataFrame(gap_rows)),
        "",
        "- A gap of 0.10 is an illustrative tolerance.",
        "- Collect more representative Tier-2 data and evaluate "
        "mitigation on a separate validation set.",
        "- Results are indicative because subgroup samples are small.",
        "- The decision threshold was selected using the test set."
    )

    # B9 - Model versioning

    model_dir = ROOT_DIR / "models"

    registry_rows = []

    for version, name in [
        ("v1", best_untuned),
        ("v2", champion_name)
    ]:

        model = models[name]

        filename = f"model_{version}.pkl"

        joblib.dump(model, model_dir / filename)

        estimator = model[-1] if isinstance(model, Pipeline) else model

        params = estimator.get_params()

        keys = [
            "C", "solver", "max_iter", "n_estimators",
            "max_depth", "min_samples_leaf", "learning_rate",
            "subsample", "random_state"
        ]

        parameters = {
            key: params[key] for key in keys if key in params
        }

        prob = model.predict_proba(X_test)[:, 1]
        pred = (prob >= 0.5).astype(int)

        registry_rows.append({
            "Version": version,
            "File": filename,
            "Model": name,
            "Training data": "orders_model.csv",
            "Key hyperparameters": str(parameters),
            "Test ROC-AUC": roc_auc_score(y_test, prob),
            "Test F1": f1_score(y_test, pred),
            "Date": str(date.today())
        })

    registry = pd.DataFrame(registry_rows)

    (model_dir / "model_registry.md").write_text(
        "# Model Registry\n\n"
        + markdown(registry)
        + f"\n\nOperational risk threshold: {RISK_THRESHOLD}\n"
        + "\nRegistry F1 uses the default threshold of 0.5.\n",
        encoding="utf-8"
    )

    section(
        "B9 - Model Versioning",
        markdown(registry),
        "",
        "- Both models selected using training CV ROC-AUC.",
        "- Registry F1 scores use threshold 0.5.",
        "- Cleaning and segmentation before splitting are known "
        "project simplifications.",
        "- Delivery information must be available at prediction time."
    )

    # Preserve B1 and update the remaining modelling report

    report_path = ROOT_DIR / "docs/modelling_report.md"

    existing = report_path.read_text(encoding="utf-8")

    b1_report = existing.split("## B2 - Refund Risk Prediction")[0]

    report_path.write_text(
        b1_report.rstrip() + "\n\n" + "\n".join(report),
        encoding="utf-8"
    )

    print("\nBoth model versions saved successfully.")
    print("Combined modelling report generated successfully.")