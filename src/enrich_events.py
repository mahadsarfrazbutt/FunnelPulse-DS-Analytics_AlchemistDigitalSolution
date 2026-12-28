"""Phase 6: Event attribute enrichment and analytical preparation.

Enriches data/synthetic/customer_events.csv with:
  - product_category (deterministic keyword mapping from UCI product descriptions)
  - device_type (synthetic, consistent per session_id)
  - traffic_source (synthetic, consistent per session_id)
  - attributes_source (explicitly labelled 'synthetic_enrichment' for device/traffic)

Outputs:
  - data/analytics/customer_events_enriched.csv
  - reports/event_attribute_summary.csv
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CUSTOMER_EVENTS_PATH = PROJECT_ROOT / "data" / "synthetic" / "customer_events.csv"
TRANSACTION_ITEMS_PATH = PROJECT_ROOT / "data" / "synthetic" / "transaction_items.csv"
ANALYTICS_DIR = PROJECT_ROOT / "data" / "analytics"
REPORTS_DIR = PROJECT_ROOT / "reports"
ENRICHED_OUTPUT_PATH = ANALYTICS_DIR / "customer_events_enriched.csv"
SUMMARY_OUTPUT_PATH = REPORTS_DIR / "event_attribute_summary.csv"

CATEGORY_RULES: List[Tuple[str, Tuple[str, ...]]] = [
    ("Seasonal & Holiday", ("CHRISTMAS", "XMAS", "EASTER", "HALLOWEEN", "ADVENT", "TREE", "STAR", "SANTA", "WREATH")),
    ("Kitchen & Dining", ("MUG", "CUP", "PLATE", "BOWL", "TEAPOT", "JAR", "CAKE", "TRAY", "LUNCH", "CUTLERY", "BOTTLE", "TIN")),
    ("Home Decor", ("CANDLE", "LANTERN", "FRAME", "HOLDER", "HEART", "CLOCK", "MIRROR", "CUSHION", "SIGN", "VASE", "LIGHT", "LAMP", "ORNAMENT")),
    ("Bags & Accessories", ("BAG", "TOTE", "PURSE", "UMBRELLA", "SCARF", "KEYRING", "CHARM", "NECKLACE", "BRACELET", "MIRROR")),
    ("Stationery & Gifts", ("CARD", "WRAP", "RIBBON", "NOTEBOOK", "PEN", "PENCIL", "STICKER", "TAPE", "GIFT", "PAPER", "TAG", "BOX")),
    ("Toys & Games", ("TOY", "GAME", "DOLL", "TEDDY", "PUZZLE", "ROBOT", "PLAY", "KIDS", "CHILD", "BALLOON")),
    ("Garden & Outdoor", ("GARDEN", "FLOWER", "PLANT", "POT", "BIRD", "SEED", "WATERING", "OUTDOOR")),
]


@dataclass
class EnrichmentConfig:
    random_seed: int = 2026
    device_types: Tuple[str, ...] = ("Desktop", "Mobile", "Tablet")
    device_probs: Tuple[float, ...] = (0.48, 0.44, 0.08)
    traffic_sources: Tuple[str, ...] = (
        "Organic Search",
        "Paid Search",
        "Social Media",
        "Direct",
        "Referral",
        "Email",
    )
    traffic_probs: Tuple[float, ...] = (0.30, 0.20, 0.16, 0.16, 0.10, 0.08)


def classify_description(desc: object) -> str:
    """Map a UCI product description to a defensible category using keyword rules."""
    if not isinstance(desc, str) or not desc.strip():
        return "Other / Uncategorized"
    upper = desc.upper()
    for category, keywords in CATEGORY_RULES:
        if any(kw in upper for kw in keywords):
            return category
    return "Other / Uncategorized"


def build_product_category_map(items_path: Path) -> pd.DataFrame:
    """Build a 1-to-1 stock_code -> (product_description, product_category) mapping."""
    items = pd.read_csv(
        items_path, usecols=["stock_code", "description"], low_memory=False
    )
    items["stock_code"] = items["stock_code"].astype(str)
    # Use the most frequent non-null description per stock_code
    desc_map = (
        items.dropna(subset=["description"])
        .groupby("stock_code")["description"]
        .agg(lambda s: s.mode().iloc[0] if not s.mode().empty else s.iloc[0])
        .reset_index()
        .rename(columns={"stock_code": "product_id", "description": "product_description"})
    )
    desc_map["product_category"] = desc_map["product_description"].apply(classify_description)
    return desc_map


def enrich_events(config: EnrichmentConfig) -> pd.DataFrame:
    """Enrich customer_events.csv with product category, device_type, and traffic_source."""
    events_df = pd.read_csv(CUSTOMER_EVENTS_PATH, low_memory=False)
    events_df["product_id"] = events_df["product_id"].astype(str)
    events_df["event_timestamp"] = pd.to_datetime(events_df["event_timestamp"])

    # Merge deterministic product category mapping
    cat_map = build_product_category_map(TRANSACTION_ITEMS_PATH)
    enriched = events_df.merge(cat_map, on="product_id", how="left")
    enriched["product_category"] = enriched["product_category"].fillna("Other / Uncategorized")

    # Assign synthetic device_type and traffic_source consistently per session_id
    rng = np.random.default_rng(config.random_seed)
    unique_sessions = np.sort(enriched["session_id"].unique())
    session_attrs = pd.DataFrame(
        {
            "session_id": unique_sessions,
            "device_type": rng.choice(
                config.device_types, size=len(unique_sessions), p=config.device_probs
            ),
            "traffic_source": rng.choice(
                config.traffic_sources, size=len(unique_sessions), p=config.traffic_probs
            ),
            "attributes_source": "synthetic_enrichment",
        }
    )
    enriched = enriched.merge(session_attrs, on="session_id", how="left")
    return enriched


def build_attribute_summary(enriched: pd.DataFrame) -> pd.DataFrame:
    """Summarize distributions of enriched attributes at session and event levels."""
    rows: List[Dict[str, object]] = []
    for attr in ["device_type", "traffic_source", "product_category"]:
        vc = enriched[attr].value_counts(dropna=False)
        for val, cnt in vc.items():
            rows.append(
                {
                    "attribute": attr,
                    "value": str(val),
                    "event_count": int(cnt),
                    "event_pct": round(cnt / len(enriched) * 100, 2),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    ANALYTICS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    config = EnrichmentConfig()

    enriched = enrich_events(config)
    enriched.to_csv(ENRICHED_OUTPUT_PATH, index=False)
    print(f"Saved enriched events ({len(enriched):,} rows): {ENRICHED_OUTPUT_PATH}")

    summary = build_attribute_summary(enriched)
    summary.to_csv(SUMMARY_OUTPUT_PATH, index=False)
    print(f"Saved attribute summary ({len(summary)} rows): {SUMMARY_OUTPUT_PATH}")

    # Validate session-level consistency
    dev_nunique = enriched.groupby("session_id")["device_type"].nunique().max()
    trf_nunique = enriched.groupby("session_id")["traffic_source"].nunique().max()
    print(f"Max unique device_type per session: {dev_nunique}")
    print(f"Max unique traffic_source per session: {trf_nunique}")
    print("\nAttribute Summary:")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
