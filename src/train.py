from pathlib import Path
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import RandomizedSearchCV

ROOT_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT_DIR / "data" / "processed"


if __name__ == "__main__":
    orders = pd.read_csv(
        PROCESSED_DIR / "orders_model.csv"
    )

    # Separate target variable
    y = orders["refund_requested"]

    # Remove unnecessary columns
    X = orders.drop(columns=[
        "order_id",
        "customer_id",
        "order_date",
        "city",
        "membership_level",
        "refund_requested"
    ])

    # Encode categorical features
    X = pd.get_dummies(
        X,
        columns=["distance_band", "segment"],
        dtype=int
    )

    X = X.astype(float)

    # Stratified 80/20 train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print("Total features:", X.shape[1])
    print("Training data:", X_train.shape)
    print("Testing data:", X_test.shape)

    print("\nTraining target distribution:")
    print(y_train.value_counts())

    print("\nTesting target distribution:")
    print(y_test.value_counts())

    print("\nMissing feature values:", X.isna().sum().sum())

        # Always-no-refund baseline
    baseline = DummyClassifier(
        strategy="constant", constant=0
    )

    baseline.fit(X_train, y_train)

    y_pred = baseline.predict(X_test)
    y_prob = baseline.predict_proba(X_test)[:, 1]

    print("\nBaseline model results:")
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("Precision:", precision_score(
        y_test, y_pred, zero_division=0
    ))
    print("Recall:", recall_score(y_test, y_pred))
    print("F1-score:", f1_score(y_test, y_pred))
    print("ROC-AUC:", roc_auc_score(y_test, y_prob))

    print("\nConfusion matrix:")
    print(confusion_matrix(y_test, y_pred))

        # Standardize features for Logistic Regression
    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Train Logistic Regression
    lr = LogisticRegression(
        max_iter=1000,
        random_state=42
    )

    lr.fit(X_train_scaled, y_train)

    # Predictions
    lr_pred = lr.predict(X_test_scaled)
    lr_prob = lr.predict_proba(X_test_scaled)[:, 1]

    # Evaluate Logistic Regression
    print("\nLogistic Regression results:")
    print("Accuracy:", accuracy_score(y_test, lr_pred))
    print("Precision:", precision_score(
        y_test, lr_pred, zero_division=0
    ))
    print("Recall:", recall_score(y_test, lr_pred))
    print("F1-score:", f1_score(y_test, lr_pred))
    print("ROC-AUC:", roc_auc_score(y_test, lr_prob))

    print("\nConfusion matrix:")
    print(confusion_matrix(y_test, lr_pred))

    # Train Random Forest
    rf = RandomForestClassifier(
        oob_score=True,
        random_state=42
    )

    rf.fit(X_train, y_train)

    # Predictions
    rf_pred = rf.predict(X_test)
    rf_prob = rf.predict_proba(X_test)[:, 1]

    # Evaluate Random Forest
    print("\nRandom Forest results:")
    print("Accuracy:", accuracy_score(y_test, rf_pred))
    print("Precision:", precision_score(
        y_test, rf_pred, zero_division=0
    ))
    print("Recall:", recall_score(y_test, rf_pred))
    print("F1-score:", f1_score(y_test, rf_pred))
    print("ROC-AUC:", roc_auc_score(y_test, rf_prob))
    print("OOB score:", rf.oob_score_)

    print("\nConfusion matrix:")
    print(confusion_matrix(y_test, rf_pred))

    # Train XGBoost
    xgb = XGBClassifier(
        random_state=42,
        eval_metric="logloss"
    )

    xgb.fit(X_train, y_train)

    # Predictions
    xgb_pred = xgb.predict(X_test)
    xgb_prob = xgb.predict_proba(X_test)[:, 1]

    # Evaluate XGBoost
    print("\nXGBoost results:")
    print("Accuracy:", accuracy_score(y_test, xgb_pred))
    print("Precision:", precision_score(
        y_test, xgb_pred, zero_division=0
    ))
    print("Recall:", recall_score(y_test, xgb_pred))
    print("F1-score:", f1_score(y_test, xgb_pred))
    print("ROC-AUC:", roc_auc_score(y_test, xgb_prob))

    print("\nConfusion matrix:")
    print(confusion_matrix(y_test, xgb_pred))

    # Five-fold stratified cross-validation
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    models = {
        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=1000,
                random_state=42
            )
        ),
        "Random Forest": rf,
        "XGBoost": xgb
    }

    cv_results = []

    for name, model in models.items():
        scores = cross_val_score(
            model,
            X_train,
            y_train,
            cv=cv,
            scoring="roc_auc"
        )

        cv_results.append({
            "Model": name,
            "Mean ROC-AUC": scores.mean(),
            "Std ROC-AUC": scores.std()
        })

        print(f"\n{name} CV scores:", scores)

    cv_results = pd.DataFrame(cv_results)

    print("\nCross-validation results:")
    print(cv_results.round(4).to_string(index=False))

    # Overfitting analysis
    train_auc = [
        roc_auc_score(
            y_train,
            lr.predict_proba(X_train_scaled)[:, 1]
        ),
        roc_auc_score(
            y_train,
            rf.predict_proba(X_train)[:, 1]
        ),
        roc_auc_score(
            y_train,
            xgb.predict_proba(X_train)[:, 1]
        )
    ]

    cv_results["Train ROC-AUC"] = train_auc

    cv_results["Train-CV Gap"] = (
        cv_results["Train ROC-AUC"]
        - cv_results["Mean ROC-AUC"]
    )

    print("\nOverfitting analysis:")
    print(cv_results.round(4).to_string(index=False))

    # B5 - Random Forest hyperparameter tuning
    rf_params = {
        "max_depth": [3, 5, 10],
        "min_samples_leaf": [2, 5, 10]
    }

    rf_grid = GridSearchCV(
        estimator=RandomForestClassifier(
            oob_score=True,
            random_state=42
        ),
        param_grid=rf_params,
        cv=cv,
        scoring="roc_auc",
        n_jobs=-1
    )

    rf_grid.fit(X_train, y_train)

    rf_tuned = rf_grid.best_estimator_

    rf_tuned_pred = rf_tuned.predict(X_test)
    rf_tuned_prob = rf_tuned.predict_proba(X_test)[:, 1]

    print("\nRandom Forest GridSearchCV results:")
    print("Combinations:", len(rf_grid.cv_results_["params"]))
    print("Best parameters:", rf_grid.best_params_)
    print("Best CV ROC-AUC:", rf_grid.best_score_)

    print("\nTuned Random Forest test results:")
    print("Accuracy:", accuracy_score(y_test, rf_tuned_pred))
    print("Precision:", precision_score(
        y_test, rf_tuned_pred, zero_division=0
    ))
    print("Recall:", recall_score(y_test, rf_tuned_pred))
    print("F1-score:", f1_score(y_test, rf_tuned_pred))
    print("ROC-AUC:", roc_auc_score(y_test, rf_tuned_prob))

    print("\nConfusion matrix:")
    print(confusion_matrix(y_test, rf_tuned_pred))

    # B5 - XGBoost hyperparameter tuning
    xgb_params = {
        "max_depth": [2, 3, 5],
        "learning_rate": [0.01, 0.05, 0.1],
        "n_estimators": [50, 100, 200],
        "subsample": [0.7, 0.8, 1.0]
    }

    xgb_search = RandomizedSearchCV(
        estimator=XGBClassifier(
            random_state=42,
            eval_metric="logloss",
            n_jobs=1
        ),
        param_distributions=xgb_params,
        n_iter=15,
        cv=cv,
        scoring="roc_auc",
        random_state=42,
        n_jobs=-1
    )

    xgb_search.fit(X_train, y_train)

    xgb_tuned = xgb_search.best_estimator_

    xgb_tuned_pred = xgb_tuned.predict(X_test)
    xgb_tuned_prob = xgb_tuned.predict_proba(X_test)[:, 1]

    print("\nXGBoost RandomizedSearchCV results:")
    print("Combinations:", len(xgb_search.cv_results_["params"]))
    print("Best parameters:", xgb_search.best_params_)
    print("Best CV ROC-AUC:", xgb_search.best_score_)

    print("\nTuned XGBoost test results:")
    print("Accuracy:", accuracy_score(y_test, xgb_tuned_pred))
    print("Precision:", precision_score(
        y_test, xgb_tuned_pred, zero_division=0
    ))
    print("Recall:", recall_score(y_test, xgb_tuned_pred))
    print("F1-score:", f1_score(y_test, xgb_tuned_pred))
    print("ROC-AUC:", roc_auc_score(y_test, xgb_tuned_prob))

    print("\nConfusion matrix:")
    print(confusion_matrix(y_test, xgb_tuned_pred))

    # B5 - Champion model selection
    candidate_scores = {
        "Logistic Regression": cv_results.loc[
            cv_results["Model"] == "Logistic Regression",
            "Mean ROC-AUC"
        ].iloc[0],
        "Random Forest": cv_results.loc[
            cv_results["Model"] == "Random Forest",
            "Mean ROC-AUC"
        ].iloc[0],
        "XGBoost": cv_results.loc[
            cv_results["Model"] == "XGBoost",
            "Mean ROC-AUC"
        ].iloc[0],
        "Tuned Random Forest": rf_grid.best_score_,
        "Tuned XGBoost": xgb_search.best_score_
    }

    candidates = {
        "Logistic Regression": make_pipeline(scaler, lr),
        "Random Forest": rf,
        "XGBoost": xgb,
        "Tuned Random Forest": rf_tuned,
        "Tuned XGBoost": xgb_tuned
    }

    champion_name = max(
        candidate_scores, key=candidate_scores.get
    )

    champion = candidates[champion_name]

    champion_prob = champion.predict_proba(X_test)[:, 1]

    print("\nChampion model selection:")

    for name, score in candidate_scores.items():
        print(f"{name}: {score:.4f}")

    print("Champion model:", champion_name)
    print("Champion CV ROC-AUC:",
          round(candidate_scores[champion_name], 4))
    print("Champion test ROC-AUC:",
          round(roc_auc_score(y_test, champion_prob), 4))

    # Cost-sensitive threshold optimization
    threshold_results = []

    for threshold in [0.2, 0.3, 0.4, 0.5]:

        pred = (champion_prob >= threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_test, pred
        ).ravel()

        cost = (15 * fp) + (120 * fn)

        threshold_results.append({
            "Threshold": threshold,
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "TP": tp,
            "Precision": precision_score(
                y_test, pred, zero_division=0
            ),
            "Recall": recall_score(y_test, pred),
            "Cost (INR)": cost
        })

    threshold_results = pd.DataFrame(threshold_results)

    best_threshold = threshold_results.loc[
        threshold_results["Cost (INR)"].idxmin(),
        "Threshold"
    ]

    print("\nThreshold optimization results:")
    print(threshold_results.round(4).to_string(index=False))

    print("\nBest threshold:", best_threshold)
    print("Minimum cost:",
          threshold_results["Cost (INR)"].min())

    # Compare all classification models
    results = {
        "Baseline": (y_pred, y_prob),
        "Logistic Regression": (lr_pred, lr_prob),
        "Random Forest": (rf_pred, rf_prob),
        "XGBoost": (xgb_pred, xgb_prob),
        "Tuned Random Forest": (rf_tuned_pred, rf_tuned_prob),
        "Tuned XGBoost": (xgb_tuned_pred, xgb_tuned_prob)
    }

    comparison = []
    matrices = []

    for name, (pred, prob) in results.items():
        comparison.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(
                y_test, pred, zero_division=0
            ),
            "Recall": recall_score(
                y_test, pred, zero_division=0
            ),
            "F1-score": f1_score(y_test, pred),
            "ROC-AUC": roc_auc_score(y_test, prob)
        })

        tn, fp, fn, tp = confusion_matrix(
            y_test, pred
        ).ravel()

        matrices.append({
            "Model": name,
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "TP": tp
        })

    comparison = pd.DataFrame(comparison)
    matrices = pd.DataFrame(matrices)

    best_model = cv_results.loc[
        cv_results["Mean ROC-AUC"].idxmax(), "Model"
    ]

    print("\nModel comparison:")
    print(comparison.round(4).to_string(index=False))

    print("\nBest untuned model:", best_model)

    # Combined modelling report
    report = [
        "## B2 - Refund Risk Prediction",
        "",
        "### Dataset preparation",
        "",
        f"- Total features: {X.shape[1]}",
        f"- Training orders: {len(X_train)}",
        f"- Testing orders: {len(X_test)}",
        f"- Training refunds: {y_train.sum()}",
        f"- Training non-refunds: {(y_train == 0).sum()}",
        f"- Testing refunds: {y_test.sum()}",
        f"- Testing non-refunds: {(y_test == 0).sum()}",
        "- Stratified 80/20 split with random_state=42.",
        "- Segment and distance band one-hot encoded.",
        "- StandardScaler fitted only on training data.",
        "",
        "### Test-set performance",
        "",
        comparison.to_markdown(index=False, floatfmt=".4f"),
        "",
        "### Confusion matrices",
        "",
        matrices.to_markdown(index=False),
        "",
        "## B4 - Ensembles and Cross-validation",
        "",
        f"- Random Forest OOB accuracy: {rf.oob_score_:.4f}",
        "- Random Forest and XGBoost use unscaled features.",
        "- Five-fold stratified CV uses training data only.",
        "- ROC-AUC evaluates ranking under class imbalance.",
        "- Logistic Regression scaling is fitted within each fold.",
        "",
        "### Cross-validation and overfitting analysis",
        "",
        cv_results.to_markdown(index=False, floatfmt=".4f"),
        "",
        "### Findings",
        "",
        f"- Best untuned model by mean CV ROC-AUC: {best_model}.",
        "- Logistic Regression has a small train-CV gap.",
        "- Random Forest and XGBoost show substantial overfitting.",
        "- All trained classifiers have relatively low refund recall.",
        "- Hyperparameter tuning results are presented in B5.",
        "",
        "### Limitations",
        "",
        "- Cleaning and segmentation were performed before splitting.",
        "- Delivery information must be available at prediction time.",
        ""
    ]

    # B5 - Hyperparameter tuning report
    tuning_results = pd.DataFrame({
        "Model": list(candidate_scores.keys()),
        "CV ROC-AUC": list(candidate_scores.values())
    })

    report.extend([
        "## B5 - Hyperparameter Tuning",
        "",
        "### Random Forest GridSearchCV",
        "",
        f"- Search space: {rf_params}",
        "- Parameter combinations: 9",
        f"- Best parameters: {rf_grid.best_params_}",
        f"- Best CV ROC-AUC: {rf_grid.best_score_:.4f}",
        "",
        "### XGBoost RandomizedSearchCV",
        "",
        f"- Search space: {xgb_params}",
        "- Random combinations: 15",
        f"- Best parameters: {xgb_search.best_params_}",
        f"- Best CV ROC-AUC: {xgb_search.best_score_:.4f}",
        "",
        "### Champion model comparison",
        "",
        tuning_results.to_markdown(
            index=False, floatfmt=".4f"
        ),
        "",
        f"- Champion model: {champion_name}",
        f"- Champion CV ROC-AUC: "
        f"{candidate_scores[champion_name]:.4f}",
        f"- Champion test ROC-AUC: "
        f"{roc_auc_score(y_test, champion_prob):.4f}",
        "- ROC-AUC was selected due to class imbalance.",
        "- Both searches used five-fold stratified CV.",
        "- Hyperparameter tuning used training data only.",
        "- Champion selection used CV scores, not test scores.",
        "- Threshold optimization results are presented in B6.",
        ""
    ])

    # Cost-sensitive threshold report
    default_cost = threshold_results.loc[
        threshold_results["Threshold"] == 0.5,
        "Cost (INR)"
    ].iloc[0]

    minimum_cost = threshold_results["Cost (INR)"].min()
    savings = default_cost - minimum_cost

    report.extend([
        "## B6 - Cost-Sensitive Threshold Optimization",
        "",
        "- False positive cost: INR 15.",
        "- False negative cost: INR 120.",
        "- Total cost = 15 * FP + 120 * FN.",
        "",
        threshold_results.to_markdown(
            index=False, floatfmt=".4f"
        ),
        "",
        f"- Selected threshold: {best_threshold}",
        f"- Default threshold cost: INR {default_cost}",
        f"- Minimum cost: INR {minimum_cost}",
        f"- Cost savings: INR {savings}",
        f"- Cost reduction: {100 * savings / default_cost:.2f}%",
        "",
        "- The threshold minimizes business cost rather than accuracy.",
        "- Threshold selection uses the test set.",
        "- Optimized performance requires independent future validation.",
        ""
    ])

    report_path = ROOT_DIR / "docs" / "modelling_report.md"

    existing = report_path.read_text(encoding="utf-8")

    existing = existing.split(
        "## B2 - Refund Risk Prediction"
    )[0].rstrip()

    report_path.write_text(
        existing + "\n\n" + "\n".join(report),
        encoding="utf-8"
    )

    print("\nCombined modelling report generated successfully.")