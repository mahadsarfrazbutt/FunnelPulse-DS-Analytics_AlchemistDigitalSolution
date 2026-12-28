"""Phase 8: Customer cohort retention analysis module.

Uses valid, identified historical UCI Online Retail II purchases from
data/synthetic/transaction_items.csv (cancellations, returns, and missing
CustomerIDs are already excluded).

Outputs inside outputs/cohorts/:
  - cohort_retention_matrix.csv
  - cohort_sizes.csv
  - cohort_summary.csv
  - repeat_purchase_metrics.csv
"""

import argparse
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TRANSACTION_ITEMS_PATH = PROJECT_ROOT / "data" / "synthetic" / "transaction_items.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "cohorts"


def load_unique_invoices(items_path: Path) -> pd.DataFrame:
    """Load valid identified purchases aggregated to 1 row per unique invoice."""
    df = pd.read_csv(
        items_path,
        usecols=["invoice", "customer_id", "invoice_date"],
        parse_dates=["invoice_date"],
        low_memory=False,
    )
    df = df.dropna(subset=["customer_id", "invoice_date"]).copy()
    df["customer_id"] = df["customer_id"].astype(str)
    df["invoice"] = df["invoice"].astype(str)
    # 1 row per unique invoice (multiple invoice lines = 1 purchase)
    invoices = (
        df.groupby(["invoice", "customer_id"], as_index=False)["invoice_date"]
        .min()
        .sort_values("invoice_date")
        .reset_index(drop=True)
    )
    return invoices


def compute_cohorts(
    invoices: pd.DataFrame, granularity: str = "monthly"
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute cohort retention matrix, sizes, summary, and repeat metrics."""
    df = invoices.copy()
    freq = "M" if granularity == "monthly" else "W"

    df["purchase_period"] = df["invoice_date"].dt.to_period(freq)
    first_purchase = (
        df.groupby("customer_id", as_index=False)["purchase_period"]
        .min()
        .rename(columns={"purchase_period": "cohort_period"})
    )
    df = df.merge(first_purchase, on="customer_id", how="left")

    if granularity == "monthly":
        df["cohort_index"] = (
            (df["purchase_period"].dt.year - df["cohort_period"].dt.year) * 12
            + (df["purchase_period"].dt.month - df["cohort_period"].dt.month)
        )
    else:
        df["cohort_index"] = (
            (df["purchase_period"].dt.start_time - df["cohort_period"].dt.start_time).dt.days
            // 7
        )

    max_period = df["purchase_period"].max()

    cohort_counts = (
        df.groupby(["cohort_period", "cohort_index"])["customer_id"]
        .nunique()
        .unstack(fill_value=0)
        .sort_index()
    )

    cohort_sizes_series = cohort_counts[0].astype(int)
    retention_matrix = cohort_counts.divide(cohort_sizes_series, axis=0) * 100.0

    # Mask unavailable future periods with NaN (distinct from genuine 0% retention)
    for cohort_p in retention_matrix.index:
        for idx in retention_matrix.columns:
            if cohort_p + int(idx) > max_period:
                retention_matrix.loc[cohort_p, idx] = np.nan

    retention_matrix = retention_matrix.round(2)
    retention_matrix.index = retention_matrix.index.astype(str)
    retention_matrix.index.name = "cohort"
    retention_matrix.columns = [f"period_{int(c)}" for c in retention_matrix.columns]

    sizes_df = pd.DataFrame(
        {
            "cohort": cohort_sizes_series.index.astype(str),
            "cohort_size": cohort_sizes_series.values,
        }
    )

    summary_rows = []
    for col in retention_matrix.columns:
        valid_vals = retention_matrix[col].dropna()
        summary_rows.append(
            {
                "period": col,
                "observed_cohorts": int(len(valid_vals)),
                "avg_retention_pct": round(float(valid_vals.mean()), 2) if len(valid_vals) > 0 else np.nan,
                "min_retention_pct": round(float(valid_vals.min()), 2) if len(valid_vals) > 0 else np.nan,
                "max_retention_pct": round(float(valid_vals.max()), 2) if len(valid_vals) > 0 else np.nan,
            }
        )
    summary_df = pd.DataFrame(summary_rows)

    invoices_per_customer = df.groupby("customer_id")["invoice"].nunique()
    total_customers = int(len(invoices_per_customer))
    repeat_customers = int((invoices_per_customer >= 2).sum())
    repeat_rate = round((repeat_customers / total_customers) * 100.0, 2) if total_customers > 0 else 0.0
    repeat_df = pd.DataFrame(
        [
            {
                "granularity": granularity,
                "total_identified_customers": total_customers,
                "repeat_customers": repeat_customers,
                "single_purchase_customers": total_customers - repeat_customers,
                "repeat_purchase_rate_pct": repeat_rate,
            }
        ]
    )

    return retention_matrix, sizes_df, summary_df, repeat_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Customer cohort retention analysis.")
    parser.add_argument(
        "--granularity",
        choices=["monthly", "weekly"],
        default="monthly",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    invoices = load_unique_invoices(TRANSACTION_ITEMS_PATH)
    retention_matrix, sizes_df, summary_df, repeat_df = compute_cohorts(
        invoices, granularity=args.granularity
    )

    retention_matrix.to_csv(OUTPUT_DIR / "cohort_retention_matrix.csv")
    sizes_df.to_csv(OUTPUT_DIR / "cohort_sizes.csv", index=False)
    summary_df.to_csv(OUTPUT_DIR / "cohort_summary.csv", index=False)
    repeat_df.to_csv(OUTPUT_DIR / "repeat_purchase_metrics.csv", index=False)

    print(f"Cohorts computed ({args.granularity}): {len(sizes_df)} cohorts")
    print("\nRepeat Purchase Metrics:")
    print(repeat_df.to_string(index=False))
    print("\nAverage Retention Summary (first 6 periods):")
    print(summary_df.head(6).to_string(index=False))


if __name__ == "__main__":
    main()
