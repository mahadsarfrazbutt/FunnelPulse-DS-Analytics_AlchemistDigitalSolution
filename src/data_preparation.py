"""Phase 2: Data preparation and transaction foundation for UCI Online Retail II.

Reads the raw Excel workbook (without modifying it), checks schema compatibility,
combines worksheets, removes exact cross-sheet and within-sheet duplicates,
classifies every transaction record, and writes:
  - data/processed/online_retail_II_clean.csv
  - reports/data_preparation_report.csv
"""

from pathlib import Path
from typing import Dict, List

import openpyxl
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_EXCEL_PATH = PROJECT_ROOT / "online_retail_II.xlsx"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"
CLEAN_OUTPUT_PATH = PROCESSED_DIR / "online_retail_II_clean.csv"
REPORT_OUTPUT_PATH = REPORTS_DIR / "data_preparation_report.csv"


def load_workbook_sheets(excel_path: Path) -> Dict[str, pd.DataFrame]:
    """Load all worksheets from the Excel workbook into Pandas DataFrames.

    Uses openpyxl in read_only mode to keep memory usage low on 8GB RAM systems
    and to remain compatible with installed openpyxl 3.1.0 + pandas 3.0.3.
    """
    workbook = openpyxl.load_workbook(excel_path, read_only=True, data_only=True)
    sheet_dfs: Dict[str, pd.DataFrame] = {}
    try:
        for sheet_name in workbook.sheetnames:
            worksheet = workbook[sheet_name]
            rows = worksheet.iter_rows(values_only=True)
            header = [str(col).strip() for col in next(rows)]
            data = list(rows)
            df = pd.DataFrame(data, columns=header)
            df["source_sheet"] = sheet_name
            sheet_dfs[sheet_name] = df
    finally:
        workbook.close()
    return sheet_dfs


def validate_and_combine_schemas(sheet_dfs: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Ensure all worksheets share identical core columns before concatenation."""
    reference_cols: List[str] = []
    for name, df in sheet_dfs.items():
        core_cols = [c for c in df.columns if c != "source_sheet"]
        if not reference_cols:
            reference_cols = core_cols
        elif core_cols != reference_cols:
            raise ValueError(
                f"Schema mismatch in sheet '{name}': {core_cols} != {reference_cols}"
            )
    return pd.concat(sheet_dfs.values(), ignore_index=True)


def normalize_and_clean_types(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize column names and enforce consistent data types."""
    df = df.rename(
        columns={
            "Invoice": "invoice",
            "StockCode": "stock_code",
            "Description": "description",
            "Quantity": "quantity",
            "InvoiceDate": "invoice_date",
            "Price": "price",
            "Customer ID": "customer_id",
            "Country": "country",
        }
    )

    df["invoice"] = df["invoice"].astype(str).str.strip()
    df["stock_code"] = df["stock_code"].astype(str).str.strip()
    df["description"] = df["description"].where(df["description"].notna(), None)
    df.loc[df["description"].notna(), "description"] = (
        df.loc[df["description"].notna(), "description"].astype(str).str.strip()
    )
    df["country"] = df["country"].astype(str).str.strip()
    df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce")
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df["invoice_date"] = pd.to_datetime(df["invoice_date"], errors="coerce")
    # Preserve missing CustomerIDs as nullable Int64; never fabricate IDs.
    df["customer_id"] = pd.to_numeric(df["customer_id"], errors="coerce").astype("Int64")

    return df


def classify_transactions(df: pd.DataFrame) -> pd.DataFrame:
    """Classify each transaction row without dropping valid or audit records."""
    df["is_cancelled"] = df["invoice"].str.startswith("C", na=False)
    df["is_adjustment"] = df["invoice"].str.startswith("A", na=False)
    df["is_return"] = (~df["is_cancelled"]) & (df["quantity"] < 0)
    df["has_customer_id"] = df["customer_id"].notna()
    df["is_invalid_price_or_qty"] = (
        df["quantity"].isna()
        | df["price"].isna()
        | df["invoice_date"].isna()
        | (df["quantity"] == 0)
        | (df["price"] <= 0)
    )
    df["is_valid_purchase"] = (
        (~df["is_cancelled"])
        & (~df["is_adjustment"])
        & (~df["is_return"])
        & (df["quantity"] > 0)
        & (df["price"] > 0)
        & df["invoice_date"].notna()
    )

    df["transaction_status"] = "valid_purchase"
    df.loc[df["is_invalid_price_or_qty"], "transaction_status"] = "invalid_price_or_qty"
    df.loc[df["is_return"], "transaction_status"] = "return"
    df.loc[df["is_adjustment"], "transaction_status"] = "adjustment"
    df.loc[df["is_cancelled"], "transaction_status"] = "cancelled"

    df["line_total"] = (df["quantity"] * df["price"]).round(2)
    return df


def build_report(
    original_rows: int,
    duplicates_removed: int,
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Build a concise summary report of the data preparation pipeline."""
    valid_df = df[df["is_valid_purchase"]]
    valid_identified_df = valid_df[valid_df["has_customer_id"]]
    cancelled_df = df[df["is_cancelled"]]
    return_df = df[df["is_return"]]
    invalid_df = df[df["is_invalid_price_or_qty"] | df["is_adjustment"]]

    metrics = [
        ("original_record_count", original_rows),
        ("removed_duplicates", duplicates_removed),
        ("processed_record_count", len(df)),
        ("valid_purchase_rows_all", int(len(valid_df))),
        ("valid_purchase_rows_identified", int(len(valid_identified_df))),
        ("unique_customers_all_rows", int(df["customer_id"].nunique(dropna=True))),
        (
            "unique_customers_valid_purchases",
            int(valid_identified_df["customer_id"].nunique(dropna=True)),
        ),
        ("unique_valid_invoices_all", int(valid_df["invoice"].nunique())),
        (
            "unique_valid_invoices_identified",
            int(valid_identified_df["invoice"].nunique()),
        ),
        ("cancelled_rows", int(len(cancelled_df))),
        ("cancelled_invoices", int(cancelled_df["invoice"].nunique())),
        ("return_rows", int(len(return_df))),
        ("invalid_or_adjustment_rows", int(len(invalid_df))),
        ("missing_customer_id_rows", int((~df["has_customer_id"]).sum())),
        ("missing_description_rows", int(df["description"].isna().sum())),
        ("missing_invoice_date_rows", int(df["invoice_date"].isna().sum())),
        ("date_min", str(df["invoice_date"].min())),
        ("date_max", str(df["invoice_date"].max())),
    ]
    return pd.DataFrame(metrics, columns=["metric", "value"])


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading workbook: {RAW_EXCEL_PATH}")
    sheet_dfs = load_workbook_sheets(RAW_EXCEL_PATH)
    combined = validate_and_combine_schemas(sheet_dfs)
    original_rows = len(combined)
    print(f"Combined {len(sheet_dfs)} sheets: {original_rows:,} raw rows.")

    core_cols = [c for c in combined.columns if c != "source_sheet"]
    # Remove exact duplicates across the combined dataset (keeps first occurrence).
    deduped = combined.drop_duplicates(subset=core_cols, keep="first").copy()
    duplicates_removed = original_rows - len(deduped)
    print(f"Removed {duplicates_removed:,} exact duplicate rows.")

    cleaned = normalize_and_clean_types(deduped)
    cleaned = classify_transactions(cleaned)

    cleaned.to_csv(CLEAN_OUTPUT_PATH, index=False)
    print(f"Saved cleaned dataset to: {CLEAN_OUTPUT_PATH}")

    report_df = build_report(original_rows, duplicates_removed, cleaned)
    report_df.to_csv(REPORT_OUTPUT_PATH, index=False)
    print(f"Saved report to: {REPORT_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
