
"""Data loading and auditing utilities for Swiggy Care Copilot."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]

RAW_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
DOCS_DIR = ROOT_DIR / "docs"


def read_orders(path):
    """Read an orders CSV file and return a DataFrame."""
    return pd.read_csv(path)


def read_tickets(path):
    """Read a tickets CSV file and return a DataFrame."""
    return pd.read_csv(path)


def audit_orders(df):
    """Return structural and statistical information about orders."""
    return {
        "shape": df.shape,
        "dtypes": df.dtypes.astype(str),
        "missing_values": df.isna().sum(),
        "duplicate_rows": int(df.duplicated().sum()),
        "numeric_summary": df.describe()
    }


def write_data_audit(df, output_path):
    """Generate a Markdown audit report from the raw orders."""

    audit = audit_orders(df)
    unique_orders = df.drop_duplicates()

    column_summary = pd.DataFrame({
        "Data type": audit["dtypes"],
        "Missing values": audit["missing_values"]
    })

    column_summary.index.name = "Column"

    report = [
        "# Part A - Data Audit",
        "",
        "## 1. Dataset overview",
        "",
        "This dataset is synthetic and was generated using "
        "the original capstone generator with seed 2604.",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Raw rows | {audit['shape'][0]} |",
        f"| Columns | {audit['shape'][1]} |",
        f"| Exact duplicate rows | {audit['duplicate_rows']} |",
        f"| Unique orders | {unique_orders.order_id.nunique()} |",
        f"| Distinct customers | {unique_orders.customer_id.nunique()} |",
        f"| Refund requests | {unique_orders.refund_requested.sum()} |",
        f"| Refund rate | {unique_orders.refund_requested.mean() * 100:.3f}% |",
        "",
        "## 2. Software versions",
        "",
        "| Software | Version |",
        "|---|---|",
        f"| Python | {sys.version.split()[0]} |",
        f"| NumPy | {np.__version__} |",
        f"| Pandas | {pd.__version__} |",
        "",
        "## 3. Column data types and missing values",
        "",
        column_summary.to_markdown(),
        "",
        "## 4. Numeric descriptive statistics",
        "",
        audit["numeric_summary"].T.to_markdown(
            floatfmt=".4f"
        ),
        "",
        "## 5. Initial data quality observations",
        "",
        f"- The raw dataset contains {audit['duplicate_rows']} "
        "exact duplicate rows.",
        f"- Restaurant rating contains "
        f"{audit['missing_values']['restaurant_rating']} "
        "missing values.",
        f"- Customer age contains "
        f"{audit['missing_values']['customer_age']} "
        "missing values.",
        "- Order dates require explicit datetime conversion.",
        "- Order values require outlier analysis.",
        "- The raw dataset must remain unchanged.",
        "",
        "## 6. Cleaning decisions",
        "",
        "Pending Task A5 implementation and validation.",
        "",
        "## 7. Feature engineering decisions",
        "",
        "Pending Task A6 implementation and validation.",
        ""
    ]

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    output_path.write_text(
        "\n".join(report),
        encoding="utf-8"
    )

    print(f"Audit report saved to: {output_path}")


if __name__ == "__main__":
    orders = read_orders(RAW_DIR / "orders.csv")
    tickets = read_tickets(RAW_DIR / "tickets.csv")

    audit = audit_orders(orders)

    print("Orders shape:", audit["shape"])
    print("Tickets shape:", tickets.shape)
    print("Duplicate rows:", audit["duplicate_rows"])

    print("\nColumn data types:")
    print(audit["dtypes"])

    print("\nMissing values:")
    print(audit["missing_values"])

    print("\nNumeric descriptive statistics:")
    print(audit["numeric_summary"].to_string())

    write_data_audit(
        orders,
        DOCS_DIR / "data_audit.md"
    )
