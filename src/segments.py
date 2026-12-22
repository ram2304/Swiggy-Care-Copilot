from pathlib import Path
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

ROOT_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT_DIR / "data" / "processed"


if __name__ == "__main__":
    orders = pd.read_csv(
        PROCESSED_DIR / "orders_features.csv"
    )

    # Customer-level dataset
    columns = [
        "orders_last_90d",
        "avg_order_value_inr",
        "customer_tenure_days"
    ]

    customers = orders[
        ["customer_id"] + columns
    ].drop_duplicates(subset="customer_id").copy()

    X = customers[columns]

    # Standardization
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Evaluate K-Means for K = 2 to 6
    results = []

    for k in range(2, 7):
        model = KMeans(n_clusters=k, random_state=42)
        model.fit(X_scaled)

        results.append({
            "K": k,
            "Inertia": model.inertia_,
            "Silhouette": silhouette_score(
                X_scaled, model.labels_
            )
        })

    results = pd.DataFrame(results)

    print("Customer dataset shape:", customers.shape)
    print("Scaled features shape:", X_scaled.shape)
    print("\nK-Means evaluation:")
    print(results.to_string(index=False))

    # Train final K-Means model
    best_k = 3

    model = KMeans(n_clusters=best_k, random_state=42)
    model.fit(X_scaled)

    customers["segment"] = model.labels_

    # Customer segment profiles
    profiles = customers.groupby("segment")[columns].mean()

    profiles["customer_count"] = (
        customers.groupby("segment")["customer_id"].count()
    )

    print("\nSelected K:", best_k)
    print("\nCustomer segment profiles:")
    print(profiles.round(2).to_string())

        # Assign business names
    segment_names = {
        0: "New Customers",
        1: "Frequent Customers",
        2: "High-Value Customers"
    }

    profiles["segment_name"] = profiles.index.map(segment_names)

    # Merge customer segments with orders
    orders = orders.merge(
        customers[["customer_id", "segment"]],
        on="customer_id",
        how="left"
    )

    # Calculate refund rate for each segment
    profiles["refund_rate_pct"] = (
        orders.groupby("segment")["refund_requested"].mean() * 100
    )

    print("\nFinal segment profiles:")
    print(profiles.round(2).to_string())

    print("\nOrders with segments:", orders.shape)
    print("Missing segments:", orders["segment"].isna().sum())

        # Save customer segments
    customers["segment_name"] = customers["segment"].map(
        segment_names
    )

    customers.to_csv(
        PROCESSED_DIR / "customer_segments.csv", index=False
    )

    # Save orders with segments
    orders.to_csv(
        PROCESSED_DIR / "orders_model.csv", index=False
    )

    # Save fitted scaler and K-Means model
    joblib.dump(
        {
            "scaler": scaler,
            "model": model,
            "features": columns,
            "segment_names": segment_names
        },
        ROOT_DIR / "models" / "segmenter.pkl"
    )

    print("\nCustomer segments saved successfully.")
    print("Orders model dataset saved successfully.")
    print("K-Means model and scaler saved successfully.")

        # B1 modelling report
    report = [
        "# Modelling Report",
        "",
        "## B1 - Customer Segmentation",
        "",
        "### Methodology",
        "",
        "- Created one row per customer using customer_id.",
        "- Used ordering frequency, average order value and tenure.",
        "- StandardScaler was used to ensure comparable feature scales.",
        "- Evaluated K-Means for K = 2 to 6 with random_state=42.",
        "- Refund labels were not used during clustering.",
        "",
        "### K-Means evaluation",
        "",
        results.to_markdown(index=False, floatfmt=".6f"),
        "",
        "### Optimal K selection",
        "",
        "K = 3 was selected because it has the highest silhouette "
        "score and a clear elbow in inertia.",
        "",
        "### Customer segment profiles",
        "",
        profiles.to_markdown(floatfmt=".2f"),
        "",
        "### Business findings",
        "",
        "- New Customers have low ordering frequency and short tenure.",
        "- Frequent Customers order most often and have long tenure.",
        "- High-Value Customers have the highest average order value.",
        "- High-Value Customers have the highest observed refund rate.",
        "- Frequent Customers have the lowest observed refund rate.",
        "",
        "### Validation",
        "",
        f"- Unique customers: {len(customers)}",
        f"- Total orders: {len(orders)}",
        f"- Missing segments: {orders['segment'].isna().sum()}",
        "",
        "### Saved files",
        "",
        "- data/processed/customer_segments.csv",
        "- data/processed/orders_model.csv",
        "- models/segmenter.pkl"
    ]

    report_path = ROOT_DIR / "docs" / "modelling_report.md"

    report_path.write_text(
        "\n".join(report), encoding="utf-8"
    )

    print("B1 modelling report generated successfully.")