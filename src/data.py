
from pathlib import Path
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
DOCS_DIR = ROOT_DIR / "docs"


# Task A3 - Data readers and audit

def read_orders(path):
    return pd.read_csv(path)


def read_tickets(path):
    return pd.read_csv(path)


def audit_orders(df):
    return {
        "shape": df.shape,
        "dtypes": df.dtypes.astype(str),
        "missing_values": df.isna().sum(),
        "duplicate_rows": int(df.duplicated().sum()),
        "numeric_summary": df.describe()
    }


def write_data_audit(df, output_path):
    audit = audit_orders(df)

    column_summary = pd.DataFrame({
        "Data type": audit["dtypes"],
        "Missing values": audit["missing_values"]
    })

    report = [
        "# Data Audit",
        "",
        "## Dataset overview",
        "",
        f"- Rows: {audit['shape'][0]}",
        f"- Columns: {audit['shape'][1]}",
        f"- Exact duplicate rows: {audit['duplicate_rows']}",
        f"- Unique orders: {df['order_id'].nunique()}",
        f"- Unique customers: {df['customer_id'].nunique()}",
        "",
        "## Column types and missing values",
        "",
        column_summary.to_markdown(),
        "",
        "## Numeric descriptive statistics",
        "",
        audit["numeric_summary"].T.to_markdown(floatfmt=".4f"),
        "",
        "## Observations",
        "",
        "- Duplicate rows are handled by the A5 cleaning function.",
        "- Missing restaurant ratings and customer ages "
        "are handled using median imputation in A5.",
        "- Raw data is preserved without modification."
    ]

    Path(output_path).write_text(
        "\n".join(report), encoding="utf-8"
    )


# Task A4 - Exploratory data analysis

def explore_orders(df):
    columns = [
        "order_value_inr",
        "delivery_distance_km",
        "actual_delivery_min",
        "restaurant_rating"
    ]

    # A4(a): Five-number summary and skewness
    summary = df[columns].describe().T[
        ["min", "25%", "50%", "75%", "max"]
    ]

    summary.columns = ["Min", "Q1", "Median", "Q3", "Max"]
    summary["Skewness"] = df[columns].skew()

    most_skewed = summary["Skewness"].abs().idxmax()

    # A4(b): IQR outlier counts
    outliers = []

    for column in columns:
        q1 = df[column].quantile(0.25)
        q3 = df[column].quantile(0.75)
        iqr = q3 - q1

        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        count = ((df[column] < lower) |
                 (df[column] > upper)).sum()

        outliers.append([column, iqr, lower, upper, count])

    outliers = pd.DataFrame(outliers, columns=[
        "Feature", "IQR", "Lower fence",
        "Upper fence", "Outlier count"
    ])

    # A4(c): Correlation with refund requests
    correlations = df.select_dtypes(include="number").corr()[
        "refund_requested"
    ]

    correlations = correlations.reindex(
        correlations.abs().sort_values(ascending=False).index
    )

    # A4(d): Grouped refund rates
    refund_rates = {}

    for column in ["city_tier", "payment_mode", "weather"]:
        refund_rates[column] = (
            df.groupby(column)["refund_requested"].mean() * 100
        ).rename("Refund rate (%)")

    return summary, most_skewed, outliers, correlations, refund_rates


def write_eda_findings(df, output_path):
    summary, most_skewed, outliers, correlations, rates = (
        explore_orders(df)
    )

    skewness = summary.loc[most_skewed, "Skewness"]
    direction = "right" if skewness > 0 else "left"

    report = [
        "# Exploratory Data Analysis",
        "",
        f"Analysis uses {len(df)} raw orders, including "
        f"{df.duplicated().sum()} duplicate rows.",
        "Missing values are excluded from relevant calculations.",
        "",
        "## A4(a) Five-number summary",
        "",
        summary.to_markdown(floatfmt=".4f"),
        "",
        f"**Most skewed feature:** {most_skewed}, because "
        f"its distribution has a pronounced {direction} tail "
        f"and the largest absolute skewness ({abs(skewness):.4f}).",
        "",
        "## A4(b) IQR outlier counts",
        "",
        "Outliers are values below Q1 - 1.5 × IQR "
        "or above Q3 + 1.5 × IQR.",
        "",
        outliers.to_markdown(index=False, floatfmt=".4f"),
        "",
        "## A4(c) Correlation with refund_requested",
        "",
        "Pearson correlations sorted by absolute value. "
        "The target's self-correlation is included for completeness.",
        "",
        correlations.to_frame("Correlation").to_markdown(
            floatfmt=".4f"
        ),
        "",
        "## A4(d) Grouped refund rates",
        ""
    ]

    for column, table in rates.items():
        report.extend([
            f"### {column}",
            "",
            table.to_frame().to_markdown(floatfmt=".4f"),
            ""
        ])

    Path(output_path).write_text(
        "\n".join(report), encoding="utf-8"
    )

# Task A5 - Data cleaning

def clean_orders(df):
    df = df.drop_duplicates().copy()

    df["order_date"] = pd.to_datetime(
        df["order_date"], format="%d-%m-%Y"
    )

    for column in ["restaurant_rating", "customer_age"]:
        df[column] = df[column].fillna(df[column].median())

    q1 = df["order_value_inr"].quantile(0.25)
    q3 = df["order_value_inr"].quantile(0.75)
    iqr = q3 - q1

    upper = q3 + 1.5 * iqr

    df["is_high_value_order"] = df["order_value_inr"] > upper

    return df

# Execute Tasks A3, A4 and A5

if __name__ == "__main__":
    orders = read_orders(RAW_DIR / "orders.csv")
    tickets = read_tickets(RAW_DIR / "tickets.csv")

    audit = audit_orders(orders)

    print("Orders shape:", audit["shape"])
    print("Tickets shape:", tickets.shape)
    print("Duplicate rows:", audit["duplicate_rows"])

    write_data_audit(orders, DOCS_DIR / "data_audit.md")
    print("Data audit report generated successfully.")

    write_eda_findings(orders, DOCS_DIR / "eda_findings.md")
    print("EDA report generated successfully.")


    cleaned_orders = clean_orders(orders)

    cleaned_orders.to_csv(
        PROCESSED_DIR / "orders_clean.csv", index=False
    )

    print("Cleaned dataset saved successfully.")

    with open(DOCS_DIR / "data_audit.md", "a", encoding="utf-8") as f:
        f.write(
            "\n\n## A5 - Data cleaning decisions\n\n"
            "- Exact duplicate rows removed, keeping the first occurrence.\n"
            "- Order dates converted using the explicit DD-MM-YYYY format.\n"
            "- Missing restaurant ratings filled with the median rating.\n"
            "- Missing customer ages filled with the median age.\n"
            "- Median imputation reduces sensitivity to extreme values.\n"
            "- High-value orders flagged using Q3 + 1.5 * IQR instead of deleting them.\n"
            "- Raw dataset preserved without modification.\n\n"
            f"- Rows after cleaning: {len(cleaned_orders)}\n"
            f"- Missing values remaining: {cleaned_orders.isna().sum().sum()}\n"
            f"- Unique orders: {cleaned_orders['order_id'].nunique()}\n"
            f"- High-value orders flagged: {cleaned_orders['is_high_value_order'].sum()}\n"
        )

