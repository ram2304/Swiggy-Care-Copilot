from pathlib import Path
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT_DIR / "data" / "processed"


def build_features(df):
    df = df.copy()

    # Date-time features
    df["order_date"] = pd.to_datetime(df["order_date"])
    df["order_month"] = df["order_date"].dt.month
    df["order_dayofweek"] = df["order_date"].dt.day_of_week
    df["is_weekend"] = df["order_dayofweek"] >= 5

    # Derived features
    df["delay_min"] = (
        df["actual_delivery_min"] - df["promised_eta_min"]
    )

    df["delay_ratio"] = (
        df["delay_min"] / df["promised_eta_min"]
    )

    df["value_per_item"] = (
        df["order_value_inr"] / df["items_count"]
    )

    # Distance bands
    df["distance_band"] = pd.cut(
        df["delivery_distance_km"],
        bins=[0, 3, 6, float("inf")],
        labels=["Short", "Medium", "Long"],
        include_lowest=True
    )

    # Ordinal encoding
    df["membership_level_code"] = df["membership_level"].map({
        "Basic": 0,
        "Silver": 1,
        "Gold": 2
    })

    # Fixed categories for consistent one-hot encoding
    categories = {
        "city_tier": ["Metro", "Tier-2"],
        "cuisine_category": [
            "North Indian", "South Indian", "Biryani",
            "Fast Food", "Desserts", "Chinese"
        ],
        "payment_mode": [
            "UPI", "Card", "Cash on Delivery", "Wallet"
        ],
        "weather": ["Clear", "Rain"]
    }

    for column, values in categories.items():
        df[column] = pd.Categorical(
            df[column], categories=values
        )

    df = pd.get_dummies(
        df, columns=list(categories), dtype=int
    )

    return df


if __name__ == "__main__":
    orders = pd.read_csv(
        PROCESSED_DIR / "orders_clean.csv"
    )

    features = build_features(orders)

    features.to_csv(
        PROCESSED_DIR / "orders_features.csv",
        index=False
    )

    print("Cleaned dataset shape:", orders.shape)
    print("Feature dataset shape:", features.shape)
    print("Feature dataset saved successfully.")

    # A6 documentation
    audit_path = ROOT_DIR / "docs" / "data_audit.md"

    report = audit_path.read_text(encoding="utf-8")
    report = report.split(
        "\n\n## A6 - Feature engineering decisions"
    )[0]

    report += (
        "\n\n## A6 - Feature engineering decisions\n\n"
        "- Extracted month, day of week and weekend indicators.\n"
        "- Calculated delay_min as actual delivery minus promised ETA.\n"
        "- Calculated delay_ratio as delay divided by promised ETA.\n"
        "- Calculated value_per_item as order value divided by item count.\n"
        "- Distance bands: Short (0-3 km), Medium (>3-6 km), Long (>6 km).\n"
        "- Membership encoded as Basic=0, Silver=1 and Gold=2.\n"
        "- Alphabetical encoding would place Gold before Silver, "
        "which does not reflect the actual membership hierarchy. "
        "Ordinal encoding preserves the meaningful ranking "
        "Basic < Silver < Gold.\n"
        "- One-hot encoded city tier, cuisine, payment mode and weather.\n"
        "- Fixed categories ensure consistent single-order predictions.\n"
        "- Original identifiers and refund target are retained.\n"
        "- Scaling is deferred until model training to avoid data leakage.\n"
        "- Cleaning and customer segmentation use the full dataset "
        "as a project simplification. In production, learned preprocessing "
        "should be fitted on training data only.\n\n"
        f"- Feature dataset rows: {len(features)}\n"
        f"- Feature dataset columns: {features.shape[1]}\n"
        f"- Missing values: {features.isna().sum().sum()}\n"
    )

    audit_path.write_text(report, encoding="utf-8")

    print("Feature engineering documentation updated successfully.")