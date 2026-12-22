from pathlib import Path
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix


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

        # Compare baseline and Logistic Regression
    comparison = pd.DataFrame({
        "Model": ["Baseline", "Logistic Regression"],
        "Accuracy": [
            accuracy_score(y_test, y_pred),
            accuracy_score(y_test, lr_pred)
        ],
        "Precision": [
            precision_score(y_test, y_pred, zero_division=0),
            precision_score(y_test, lr_pred, zero_division=0)
        ],
        "Recall": [
            recall_score(y_test, y_pred),
            recall_score(y_test, lr_pred)
        ],
        "F1-score": [
            f1_score(y_test, y_pred),
            f1_score(y_test, lr_pred)
        ],
        "ROC-AUC": [
            roc_auc_score(y_test, y_prob),
            roc_auc_score(y_test, lr_prob)
        ]
    })

    print("\nModel comparison:")
    print(comparison.round(4).to_string(index=False))

    # B2 modelling report
    report = [
        "## B2 - Refund Risk Prediction",
        "",
        "### Dataset preparation",
        "",
        f"- Total features: {X.shape[1]}",
        f"- Training orders: {len(X_train)}",
        f"- Testing orders: {len(X_test)}",
        "- Stratified 80/20 split with random_state=42.",
        "- Segment and distance band were one-hot encoded.",
        "- StandardScaler fitted only on training data.",
        "",
        "### Model performance",
        "",
        comparison.to_markdown(index=False, floatfmt=".4f"),
        "",
        "### Confusion matrices",
        "",
        "Rows represent actual classes and columns predicted classes.",
        "",
        "**Baseline:**",
        "",
        "```text",
        str(confusion_matrix(y_test, y_pred)),
        "```",
        "",
        "**Logistic Regression:**",
        "",
        "```text",
        str(confusion_matrix(y_test, lr_pred)),
        "```",
        "",
        "### Findings",
        "",
        "- Logistic Regression outperforms the baseline.",
        "- Accuracy alone is misleading due to class imbalance.",
        "- High precision but low recall indicates missed refund cases.",
        "- Threshold selection will be performed in a later task.",
        "",
        "### Limitations",
        "",
        "- Cleaning and customer segmentation were performed before "
        "the supervised train-test split.",
        "- Delivery-related features assume delivery information "
        "is available at prediction time.",
        ""
    ]

    report_path = ROOT_DIR / "docs" / "modelling_report.md"

    existing = report_path.read_text(encoding="utf-8")

    existing = existing.split(
        "## B2 - Refund Risk Prediction"
    )[0].rstrip()

    report_path.write_text(
        existing + "\n\n" + "\n".join(report),
        encoding="utf-8"
    )

    print("\nB2 modelling report generated successfully.")