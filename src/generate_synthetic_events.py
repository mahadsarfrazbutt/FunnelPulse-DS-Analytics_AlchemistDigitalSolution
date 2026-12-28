"""Phase 3: Reproducible synthetic e-commerce customer event generation.

Reads the cleaned UCI Online Retail II transaction dataset from Phase 2
and generates:
  - data/synthetic/customer_events.csv
  - data/synthetic/transaction_items.csv

Historical purchases are never modified and are explicitly tagged with
data_source='uci_transaction'. Simulated browsing, cart, and checkout events
are tagged 'synthetic_behavior', and any synthetic-only purchases are tagged
'synthetic_purchase'.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CLEAN_INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "online_retail_II_clean.csv"
SYNTHETIC_DIR = PROJECT_ROOT / "data" / "synthetic"
EVENTS_OUTPUT_PATH = SYNTHETIC_DIR / "customer_events.csv"
ITEMS_OUTPUT_PATH = SYNTHETIC_DIR / "transaction_items.csv"


@dataclass
class SimulationConfig:
    """Configurable parameters for reproducible event generation."""

    target_users: int = 10_000
    random_seed: int = 42
    max_additional_anchored_invoices: int = 5_000
    hist_extra_session_prob: float = 0.65
    # Non-purchase journey outcome probabilities (must sum to 1.0)
    prob_browse_only: float = 0.45
    prob_cart_abandon: float = 0.30
    prob_checkout_abandon: float = 0.20
    prob_synthetic_purchase: float = 0.05
    # Realistic interaction gap bounds (seconds)
    gap_min_sec: int = 20
    gap_max_sec: int = 300


def load_valid_transactions(clean_path: Path) -> pd.DataFrame:
    """Load valid, identified purchase line items from the Phase 2 CSV."""
    usecols = [
        "invoice",
        "stock_code",
        "description",
        "quantity",
        "invoice_date",
        "price",
        "customer_id",
        "country",
        "source_sheet",
        "is_valid_purchase",
        "has_customer_id",
        "line_total",
    ]
    df = pd.read_csv(clean_path, usecols=usecols, low_memory=False)
    valid = df[df["is_valid_purchase"] & df["has_customer_id"]].copy()
    valid["customer_id"] = valid["customer_id"].astype("int64").astype(str)
    valid["invoice"] = valid["invoice"].astype(str)
    valid["stock_code"] = valid["stock_code"].astype(str)
    valid["invoice_date"] = pd.to_datetime(valid["invoice_date"])
    return valid


def save_transaction_items(valid_df: pd.DataFrame, output_path: Path) -> None:
    """Save invoice-item detail for downstream invoice-level aggregations."""
    cols = [
        "invoice",
        "customer_id",
        "stock_code",
        "description",
        "quantity",
        "price",
        "line_total",
        "invoice_date",
        "country",
        "source_sheet",
    ]
    valid_df[cols].to_csv(output_path, index=False)


def build_product_catalog(valid_df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """Build arrays of unique product IDs and their median historical unit prices."""
    catalog = (
        valid_df.groupby("stock_code", as_index=False)["price"]
        .median()
        .reset_index(drop=True)
    )
    return catalog["stock_code"].to_numpy(), catalog["price"].round(2).to_numpy()


def generate_events(
    valid_df: pd.DataFrame, config: SimulationConfig
) -> pd.DataFrame:
    """Generate anchored historical purchase journeys and synthetic journeys."""
    rng = np.random.default_rng(config.random_seed)

    # Aggregate to invoice level (1 row per valid invoice = 1 purchase conversion).
    invoice_summary = (
        valid_df.groupby(["invoice", "customer_id", "invoice_date"], as_index=False)
        .agg(
            order_total=("line_total", "sum"),
            rep_product_id=("stock_code", "first"),
            rep_price=("price", "first"),
        )
        .sort_values(["invoice_date", "invoice"])
        .reset_index(drop=True)
    )
    invoice_summary["order_total"] = invoice_summary["order_total"].round(2)

    # Ensure every identifiable historical customer gets at least 1 anchored invoice.
    first_per_customer = invoice_summary.drop_duplicates(
        subset=["customer_id"], keep="first"
    )
    remaining_invoices = invoice_summary.drop(index=first_per_customer.index)
    n_extra = min(config.max_additional_anchored_invoices, len(remaining_invoices))
    if n_extra > 0:
        extra_idx = rng.choice(
            remaining_invoices.index.to_numpy(), size=n_extra, replace=False
        )
        anchored_invoices = pd.concat(
            [first_per_customer, remaining_invoices.loc[extra_idx]], ignore_index=True
        )
    else:
        anchored_invoices = first_per_customer.reset_index(drop=True)

    # Identify historical customers and supplement with synthetic-only users.
    hist_customers = sorted(invoice_summary["customer_id"].unique().tolist())
    n_synthetic_users = max(0, config.target_users - len(hist_customers))
    synthetic_users = [f"SYN_{i:05d}" for i in range(1, n_synthetic_users + 1)]

    product_ids, product_prices = build_product_catalog(valid_df)
    n_products = len(product_ids)

    date_min = invoice_summary["invoice_date"].min()
    date_max = invoice_summary["invoice_date"].max()
    total_span_sec = int((date_max - date_min).total_seconds())

    events: List[Dict] = []
    event_counter = 1
    session_counter = 1

    def next_gap() -> pd.Timedelta:
        return pd.Timedelta(
            seconds=int(rng.integers(config.gap_min_sec, config.gap_max_sec + 1))
        )

    # 1. Anchored successful journeys for valid historical invoices.
    for row in anchored_invoices.itertuples(index=False):
        session_id = f"SYN_SES_{session_counter:06d}"
        session_counter += 1
        purchase_ts = row.invoice_date
        checkout_ts = purchase_ts - next_gap()
        cart_ts = checkout_ts - next_gap()
        view_ts = cart_ts - next_gap()

        steps = [
            ("view_product", view_ts, row.rep_product_id, row.rep_price, None, "synthetic_behavior"),
            ("add_to_cart", cart_ts, row.rep_product_id, row.rep_price, None, "synthetic_behavior"),
            ("begin_checkout", checkout_ts, row.rep_product_id, row.rep_price, None, "synthetic_behavior"),
            ("purchase", purchase_ts, row.rep_product_id, row.order_total, row.invoice, "uci_transaction"),
        ]
        for ev_type, ts, prod_id, price, inv_id, source in steps:
            events.append(
                {
                    "event_id": f"EVT_{event_counter:07d}",
                    "user_id": row.customer_id,
                    "session_id": session_id,
                    "event_type": ev_type,
                    "event_timestamp": ts,
                    "product_id": prod_id,
                    "price": round(float(price), 2),
                    "invoice_id": inv_id,
                    "data_source": source,
                }
            )
            event_counter += 1

    # 2. Additional browsing/abandonment journeys for a subset of historical customers.
    journey_choices = [
        "browse_only",
        "cart_abandon",
        "checkout_abandon",
        "synthetic_purchase",
    ]
    journey_probs_non_purchase = np.array(
        [
            config.prob_browse_only,
            config.prob_cart_abandon,
            config.prob_checkout_abandon,
            0.0,
        ]
    )
    journey_probs_non_purchase /= journey_probs_non_purchase.sum()

    journey_probs_synthetic = np.array(
        [
            config.prob_browse_only,
            config.prob_cart_abandon,
            config.prob_checkout_abandon,
            config.prob_synthetic_purchase,
        ]
    )
    journey_probs_synthetic /= journey_probs_synthetic.sum()

    def append_synthetic_journey(user_id: str, outcome: str) -> None:
        nonlocal event_counter, session_counter
        session_id = f"SYN_SES_{session_counter:06d}"
        session_counter += 1

        start_offset = int(rng.integers(0, max(1, total_span_sec - 3600)))
        ts = date_min + pd.Timedelta(seconds=start_offset)
        p_idx = int(rng.integers(0, n_products))
        prod_id = product_ids[p_idx]
        price = float(product_prices[p_idx])

        if outcome == "browse_only":
            seq = [("view_product", "synthetic_behavior")]
            if rng.random() < 0.7:
                seq.append(("view_product", "synthetic_behavior"))
        elif outcome == "cart_abandon":
            seq = [
                ("view_product", "synthetic_behavior"),
                ("add_to_cart", "synthetic_behavior"),
            ]
        elif outcome == "checkout_abandon":
            seq = [
                ("view_product", "synthetic_behavior"),
                ("add_to_cart", "synthetic_behavior"),
                ("begin_checkout", "synthetic_behavior"),
            ]
        else:  # synthetic_purchase
            seq = [
                ("view_product", "synthetic_behavior"),
                ("add_to_cart", "synthetic_behavior"),
                ("begin_checkout", "synthetic_behavior"),
                ("purchase", "synthetic_purchase"),
            ]

        for i, (ev_type, source) in enumerate(seq):
            if i > 0:
                ts = ts + next_gap()
            events.append(
                {
                    "event_id": f"EVT_{event_counter:07d}",
                    "user_id": user_id,
                    "session_id": session_id,
                    "event_type": ev_type,
                    "event_timestamp": ts,
                    "product_id": prod_id,
                    "price": round(price, 2),
                    "invoice_id": None,
                    "data_source": source,
                }
            )
            event_counter += 1

    for cid in hist_customers:
        if rng.random() < config.hist_extra_session_prob:
            outcome = rng.choice(journey_choices, p=journey_probs_non_purchase)
            append_synthetic_journey(cid, str(outcome))

    for syn_uid in synthetic_users:
        outcome = rng.choice(journey_choices, p=journey_probs_synthetic)
        append_synthetic_journey(syn_uid, str(outcome))

    events_df = pd.DataFrame(events)
    events_df = events_df.sort_values(
        ["event_timestamp", "session_id", "event_id"]
    ).reset_index(drop=True)
    return events_df


def main() -> None:
    SYNTHETIC_DIR.mkdir(parents=True, exist_ok=True)
    config = SimulationConfig()

    print(f"Loading cleaned transactions from: {CLEAN_INPUT_PATH}")
    valid_df = load_valid_transactions(CLEAN_INPUT_PATH)
    print(
        f"Loaded {len(valid_df):,} valid identified line items "
        f"({valid_df['customer_id'].nunique():,} customers, "
        f"{valid_df['invoice'].nunique():,} invoices)."
    )

    save_transaction_items(valid_df, ITEMS_OUTPUT_PATH)
    print(f"Saved transaction items to: {ITEMS_OUTPUT_PATH}")

    events_df = generate_events(valid_df, config)
    events_df.to_csv(EVENTS_OUTPUT_PATH, index=False)
    print(f"Saved {len(events_df):,} events to: {EVENTS_OUTPUT_PATH}")
    print(f"Unique users: {events_df['user_id'].nunique():,}")
    print(f"Unique sessions: {events_df['session_id'].nunique():,}")
    print("Event types:")
    print(events_df["event_type"].value_counts().to_string())
    print("Data sources:")
    print(events_df["data_source"].value_counts().to_string())


if __name__ == "__main__":
    main()
