"""Phase 5: Comprehensive data validation and quality assurance pipeline.

Validates all datasets from Phases 2, 3, and 4 using relative paths and writes:
  - reports/data_quality_report.csv
  - reports/data_quality_summary.txt

Exits with status code 1 if any critical validation check fails.
"""

from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_EXCEL_PATH = PROJECT_ROOT / "online_retail_II.xlsx"
CLEAN_CSV_PATH = PROJECT_ROOT / "data" / "processed" / "online_retail_II_clean.csv"
CUSTOMER_EVENTS_PATH = PROJECT_ROOT / "data" / "synthetic" / "customer_events.csv"
TRANSACTION_ITEMS_PATH = PROJECT_ROOT / "data" / "synthetic" / "transaction_items.csv"
EXP_ASSIGNMENTS_PATH = PROJECT_ROOT / "data" / "synthetic" / "experiment_assignments.csv"
EXP_EVENTS_PATH = PROJECT_ROOT / "data" / "synthetic" / "experiment_events.csv"
EXP_RESULTS_PATH = PROJECT_ROOT / "data" / "synthetic" / "experiment_results.csv"

REPORTS_DIR = PROJECT_ROOT / "reports"
QUALITY_REPORT_PATH = REPORTS_DIR / "data_quality_report.csv"
QUALITY_SUMMARY_PATH = REPORTS_DIR / "data_quality_summary.txt"

VALID_EVENT_TYPES = {"view_product", "add_to_cart", "begin_checkout", "purchase"}
VALID_DATA_SOURCES = {"synthetic_behavior", "uci_transaction", "synthetic_purchase"}


def require_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Required input file is missing: {path}")


def require_columns(df: pd.DataFrame, expected: List[str], name: str) -> None:
    missing = [c for c in expected if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset '{name}' is missing required columns: {missing}")


def check(
    checks: List[Tuple[str, bool, str]],
    name: str,
    passed: bool,
    detail: str,
) -> None:
    checks.append((name, bool(passed), detail))


def validate_all() -> Tuple[pd.DataFrame, str, int]:
    """Run all validation checks and return (report_df, summary_text, n_failed)."""
    for p in [
        RAW_EXCEL_PATH,
        CLEAN_CSV_PATH,
        CUSTOMER_EVENTS_PATH,
        TRANSACTION_ITEMS_PATH,
        EXP_ASSIGNMENTS_PATH,
        EXP_EVENTS_PATH,
        EXP_RESULTS_PATH,
    ]:
        require_file(p)

    checks: List[Tuple[str, bool, str]] = []

    # 1. Source & processed transaction validation
    clean_df = pd.read_csv(CLEAN_CSV_PATH, low_memory=False)
    require_columns(
        clean_df,
        [
            "invoice",
            "stock_code",
            "quantity",
            "invoice_date",
            "price",
            "customer_id",
            "is_cancelled",
            "is_return",
            "is_valid_purchase",
            "has_customer_id",
            "transaction_status",
        ],
        "online_retail_II_clean.csv",
    )
    valid_tx = clean_df[clean_df["is_valid_purchase"]]
    check(
        checks,
        "raw_workbook_exists",
        RAW_EXCEL_PATH.stat().st_size > 0,
        f"size_bytes={RAW_EXCEL_PATH.stat().st_size}",
    )
    check(
        checks,
        "valid_purchases_positive_qty_price",
        int(((valid_tx["quantity"] <= 0) | (valid_tx["price"] <= 0)).sum()) == 0,
        "0 valid rows with qty<=0 or price<=0",
    )
    check(
        checks,
        "cancellations_excluded_from_valid",
        int((valid_tx["is_cancelled"] | valid_tx["is_return"]).sum()) == 0,
        "0 cancelled/return rows marked valid",
    )

    # 2. Customer events validation
    events_df = pd.read_csv(
        CUSTOMER_EVENTS_PATH, parse_dates=["event_timestamp"], low_memory=False
    )
    require_columns(
        events_df,
        [
            "event_id",
            "user_id",
            "session_id",
            "event_type",
            "event_timestamp",
            "product_id",
            "price",
            "invoice_id",
            "data_source",
        ],
        "customer_events.csv",
    )
    dup_event_ids = int(events_df["event_id"].duplicated().sum())
    missing_ts = int(events_df["event_timestamp"].isna().sum())
    bad_event_types = int((~events_df["event_type"].isin(VALID_EVENT_TYPES)).sum())
    bad_sources = int((~events_df["data_source"].isin(VALID_DATA_SOURCES)).sum())
    ev_sorted = events_df.sort_values(["session_id", "event_timestamp"])
    neg_ev_gaps = int(
        (
            ev_sorted.groupby("session_id")["event_timestamp"]
            .diff()
            .dt.total_seconds()
            < 0
        ).sum()
    )
    non_purch_with_inv = int(
        ((events_df["event_type"] != "purchase") & events_df["invoice_id"].notna()).sum()
    )

    check(checks, "customer_events_unique_ids", dup_event_ids == 0, f"dups={dup_event_ids}")
    check(checks, "customer_events_no_missing_ts", missing_ts == 0, f"missing={missing_ts}")
    check(checks, "customer_events_valid_types", bad_event_types == 0, f"invalid={bad_event_types}")
    check(checks, "customer_events_valid_sources", bad_sources == 0, f"invalid={bad_sources}")
    check(checks, "customer_events_chronological", neg_ev_gaps == 0, f"neg_gaps={neg_ev_gaps}")
    check(
        checks,
        "customer_events_invoice_only_on_purchase",
        non_purch_with_inv == 0,
        f"violations={non_purch_with_inv}",
    )

    # 3. Cross-dataset validation: transaction_items & invoice references
    items_df = pd.read_csv(TRANSACTION_ITEMS_PATH, low_memory=False)
    require_columns(
        items_df,
        ["invoice", "customer_id", "stock_code", "quantity", "price", "invoice_date"],
        "transaction_items.csv",
    )
    uci_events = events_df[events_df["data_source"] == "uci_transaction"]
    valid_invoice_set = set(items_df["invoice"].astype(str).str.replace(r"\.0$", "", regex=True).unique())
    uci_inv_set = set(
        uci_events["invoice_id"].dropna().astype(str).str.replace(r"\.0$", "", regex=True).unique()
    )
    orphan_invoices = len(uci_inv_set - valid_invoice_set)
    check(
        checks,
        "uci_event_invoices_exist_in_items",
        orphan_invoices == 0,
        f"orphan_invoices={orphan_invoices}",
    )

    # 4. Experiment datasets validation
    exp_a = pd.read_csv(EXP_ASSIGNMENTS_PATH, parse_dates=["assignment_timestamp"])
    exp_e = pd.read_csv(EXP_EVENTS_PATH, parse_dates=["event_timestamp"])
    exp_r = pd.read_csv(EXP_RESULTS_PATH, parse_dates=["assigned_date", "conversion_timestamp"])

    require_columns(
        exp_a,
        ["user_id", "experiment_id", "experiment_group", "assignment_timestamp"],
        "experiment_assignments.csv",
    )
    require_columns(
        exp_e,
        [
            "event_id",
            "user_id",
            "session_id",
            "event_type",
            "event_timestamp",
            "experiment_id",
            "experiment_group",
            "data_source",
        ],
        "experiment_events.csv",
    )
    require_columns(
        exp_r,
        [
            "user_id",
            "experiment_id",
            "experiment_group",
            "assigned_date",
            "converted",
            "conversion_timestamp",
        ],
        "experiment_results.csv",
    )

    dup_exp_a = int(exp_a["user_id"].duplicated().sum())
    dup_exp_r = int(exp_r["user_id"].duplicated().sum())
    merged_grp = exp_e.merge(
        exp_a[["user_id", "experiment_group"]],
        on="user_id",
        suffixes=("_ev", "_as"),
    )
    grp_mismatch = int(
        (merged_grp["experiment_group_ev"] != merged_grp["experiment_group_as"]).sum()
    )
    exp_e_sorted = exp_e.sort_values(["session_id", "event_timestamp"])
    exp_neg_gaps = int(
        (
            exp_e_sorted.groupby("session_id")["event_timestamp"]
            .diff()
            .dt.total_seconds()
            < 0
        ).sum()
    )
    conv_match = int(exp_r["converted"].sum()) == int(
        (exp_e["event_type"] == "purchase").sum()
    )
    hist_user_set = set(items_df["customer_id"].astype(str).unique())
    exp_user_overlap = len(set(exp_a["user_id"].astype(str).unique()) & hist_user_set)

    check(checks, "exp_assignments_unique_users", dup_exp_a == 0, f"dups={dup_exp_a}")
    check(checks, "exp_results_unique_users", dup_exp_r == 0, f"dups={dup_exp_r}")
    check(checks, "exp_events_match_assignments", grp_mismatch == 0, f"mismatches={grp_mismatch}")
    check(checks, "exp_events_chronological", exp_neg_gaps == 0, f"neg_gaps={exp_neg_gaps}")
    check(checks, "exp_converted_matches_purchases", conv_match, f"converted={int(exp_r['converted'].sum())}")
    check(
        checks,
        "exp_no_historical_user_leakage",
        exp_user_overlap == 0,
        f"overlap={exp_user_overlap}",
    )

    # Metrics summary
    all_event_users = events_df["user_id"].astype(str).unique()
    n_syn_only_users = sum(1 for u in all_event_users if u.startswith("SYN_"))
    n_ident_users = int(clean_df["customer_id"].nunique(dropna=True))
    n_anon_rows = int((~clean_df["has_customer_id"]).sum())
    n_sessions = int(events_df["session_id"].nunique())
    purchased_sessions = set(
        events_df.loc[events_df["event_type"] == "purchase", "session_id"].unique()
    )
    n_abandoned_sessions = n_sessions - len(purchased_sessions)
    ev_counts = events_df["event_type"].value_counts().to_dict()
    src_counts = events_df["data_source"].value_counts().to_dict()
    grp_counts = exp_a["experiment_group"].value_counts().to_dict()
    n_failed = sum(1 for _, passed, _ in checks if not passed)

    metrics: List[Dict[str, object]] = [
        {"metric": "total_identified_users_clean", "value": n_ident_users},
        {"metric": "anonymous_transaction_rows_clean", "value": n_anon_rows},
        {"metric": "synthetic_only_users_events", "value": n_syn_only_users},
        {"metric": "total_event_users", "value": len(all_event_users)},
        {"metric": "total_sessions", "value": n_sessions},
        {"metric": "abandoned_sessions", "value": n_abandoned_sessions},
        {"metric": "total_customer_events", "value": len(events_df)},
        {"metric": "events_view_product", "value": ev_counts.get("view_product", 0)},
        {"metric": "events_add_to_cart", "value": ev_counts.get("add_to_cart", 0)},
        {"metric": "events_begin_checkout", "value": ev_counts.get("begin_checkout", 0)},
        {"metric": "events_purchase", "value": ev_counts.get("purchase", 0)},
        {"metric": "source_uci_transaction", "value": src_counts.get("uci_transaction", 0)},
        {"metric": "source_synthetic_behavior", "value": src_counts.get("synthetic_behavior", 0)},
        {"metric": "source_synthetic_purchase", "value": src_counts.get("synthetic_purchase", 0)},
        {"metric": "exp_control_participants", "value": grp_counts.get("control", 0)},
        {"metric": "exp_variant_participants", "value": grp_counts.get("variant", 0)},
        {"metric": "exp_total_events", "value": len(exp_e)},
        {"metric": "customer_events_missing_values", "value": int(events_df.isna().sum().sum())},
        {"metric": "customer_events_duplicates", "value": int(events_df.duplicated().sum())},
        {"metric": "invalid_or_adjustment_rows_clean", "value": int((clean_df["transaction_status"].isin(["invalid_price_or_qty", "adjustment"])).sum())},
        {"metric": "validation_checks_total", "value": len(checks)},
        {"metric": "validation_checks_failed", "value": n_failed},
    ]
    report_df = pd.DataFrame(metrics)

    lines = [
        "DATA QUALITY & VALIDATION SUMMARY",
        "=================================",
        f"Total validation checks: {len(checks)} | Failed: {n_failed}",
        "",
        "Historical vs. Synthetic Breakdown:",
        f"- Clean UCI transaction rows: {len(clean_df):,} (identified customers: {n_ident_users:,}, anonymous rows: {n_anon_rows:,})",
        f"- Customer events: {len(events_df):,} across {len(all_event_users):,} users ({n_syn_only_users:,} synthetic-only) and {n_sessions:,} sessions",
        f"  * uci_transaction (historical purchases): {src_counts.get('uci_transaction', 0):,}",
        f"  * synthetic_behavior (simulated browsing/cart/checkout): {src_counts.get('synthetic_behavior', 0):,}",
        f"  * synthetic_purchase (simulated synthetic-user purchases): {src_counts.get('synthetic_purchase', 0):,}",
        f"- Abandoned sessions (no purchase event): {n_abandoned_sessions:,}",
        f"- Synthetic A/B experiment (EXP_CHECKOUT_V1): control={grp_counts.get('control', 0):,}, variant={grp_counts.get('variant', 0):,}, events={len(exp_e):,}",
        "",
        "Validation Checks:",
    ]
    for name, passed, detail in checks:
        status = "PASS" if passed else "FAIL"
        lines.append(f"[{status}] {name}: {detail}")

    summary_text = "\n".join(lines) + "\n"
    return report_df, summary_text, n_failed


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_df, summary_text, n_failed = validate_all()
    report_df.to_csv(QUALITY_REPORT_PATH, index=False)
    QUALITY_SUMMARY_PATH.write_text(summary_text, encoding="utf-8")
    print(summary_text)
    if n_failed > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
