"""Phase 7: Conversion funnel analysis module.

Reads data/analytics/customer_events_enriched.csv and calculates a strict
chronological 4-stage conversion funnel:
  view_product -> add_to_cart -> begin_checkout -> purchase

Primary attribution:
  - User-level funnel counts each unique user once per stage, requiring each
    subsequent stage to occur at or after the previous stage timestamp.
  - Segmented funnels use first-touch attribution (the user's earliest
    view_product event) so no user is double-counted across segments.

Outputs inside outputs/funnel/:
  - overall_funnel_metrics.csv
  - funnel_stage_metrics.csv
  - device_funnel_metrics.csv
  - traffic_source_funnel_metrics.csv
  - product_category_funnel_metrics.csv
"""

from pathlib import Path
from typing import Dict, List

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENRICHED_EVENTS_PATH = PROJECT_ROOT / "data" / "analytics" / "customer_events_enriched.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "funnel"

FUNNEL_STAGES: List[str] = [
    "view_product",
    "add_to_cart",
    "begin_checkout",
    "purchase",
]

STAGE_LABELS: Dict[str, str] = {
    "view_product": "View Product",
    "add_to_cart": "Add to Cart",
    "begin_checkout": "Begin Checkout",
    "purchase": "Purchase",
}


def safe_pct(numerator: float, denominator: float) -> float:
    """Compute percentage safely, returning 0.0 when denominator is 0."""
    if denominator == 0:
        return 0.0
    return round((numerator / denominator) * 100.0, 2)


def compute_user_funnel_progression(df: pd.DataFrame, entity_col: str = "user_id") -> pd.DataFrame:
    """Determine strict chronological stage completion per entity (user or session).

    For each entity, stage k is reached only if there exists an event of stage k
    at or after the earliest qualifying timestamp of stage k-1.
    """
    ev = df[[entity_col, "event_type", "event_timestamp"]].copy()
    ev["event_timestamp"] = pd.to_datetime(ev["event_timestamp"])

    stage1 = (
        ev[ev["event_type"] == "view_product"]
        .groupby(entity_col, as_index=False)["event_timestamp"]
        .min()
        .rename(columns={"event_timestamp": "t_view_product"})
    )

    result = stage1
    prev_stage = "view_product"
    for stage in FUNNEL_STAGES[1:]:
        stage_ev = ev[ev["event_type"] == stage][[entity_col, "event_timestamp"]]
        merged = stage_ev.merge(
            result[[entity_col, f"t_{prev_stage}"]],
            on=entity_col,
            how="inner",
        )
        valid = merged[merged["event_timestamp"] >= merged[f"t_{prev_stage}"]]
        earliest = (
            valid.groupby(entity_col, as_index=False)["event_timestamp"]
            .min()
            .rename(columns={"event_timestamp": f"t_{stage}"})
        )
        result = result.merge(earliest, on=entity_col, how="left")
        prev_stage = stage

    return result


def summarize_stage_metrics(progression_df: pd.DataFrame) -> pd.DataFrame:
    """Calculate stage counts, step conversion, drop-off users, and drop-off %."""
    rows: List[Dict[str, object]] = []
    prev_count = 0
    for idx, stage in enumerate(FUNNEL_STAGES):
        col = f"t_{stage}"
        count = int(progression_df[col].notna().sum()) if col in progression_df else 0
        if idx == 0:
            step_conv = 100.0 if count > 0 else 0.0
            drop_users = 0
            drop_pct = 0.0
        else:
            step_conv = safe_pct(count, prev_count)
            drop_users = prev_count - count
            drop_pct = round(100.0 - step_conv, 2) if prev_count > 0 else 0.0

        rows.append(
            {
                "stage_order": idx + 1,
                "stage": stage,
                "stage_label": STAGE_LABELS[stage],
                "users": count,
                "users_lost_from_prev": drop_users,
                "step_conversion_pct": step_conv,
                "step_dropoff_pct": drop_pct,
            }
        )
        prev_count = count
    return pd.DataFrame(rows)


def summarize_overall_metrics(stage_df: pd.DataFrame, scope: str = "user_level") -> pd.DataFrame:
    """Compute overall conversion and abandonment summary."""
    viewers = int(stage_df.loc[stage_df["stage"] == "view_product", "users"].iloc[0])
    purchasers = int(stage_df.loc[stage_df["stage"] == "purchase", "users"].iloc[0])
    overall_conv = safe_pct(purchasers, viewers)
    overall_abandon = round(100.0 - overall_conv, 2) if viewers > 0 else 0.0
    return pd.DataFrame(
        [
            {
                "scope": scope,
                "view_product_users": viewers,
                "purchase_users": purchasers,
                "overall_conversion_pct": overall_conv,
                "overall_abandonment_pct": overall_abandon,
            }
        ]
    )


def compute_segmented_funnel(
    df: pd.DataFrame,
    progression_df: pd.DataFrame,
    segment_col: str,
) -> pd.DataFrame:
    """Compute funnel metrics by segment using first-touch view_product attribution."""
    views = (
        df[df["event_type"] == "view_product"]
        .sort_values(["user_id", "event_timestamp"])
        .drop_duplicates(subset=["user_id"], keep="first")[["user_id", segment_col]]
    )
    views[segment_col] = views[segment_col].fillna("Unknown").astype(str)
    merged = progression_df.merge(views, on="user_id", how="left")
    merged[segment_col] = merged[segment_col].fillna("Unknown")

    def row_for(label: str, sub: pd.DataFrame) -> Dict[str, object]:
        v = int(sub["t_view_product"].notna().sum())
        c = int(sub["t_add_to_cart"].notna().sum())
        ch = int(sub["t_begin_checkout"].notna().sum())
        p = int(sub["t_purchase"].notna().sum())
        return {
            segment_col: label,
            "view_product_users": v,
            "add_to_cart_users": c,
            "begin_checkout_users": ch,
            "purchase_users": p,
            "view_to_cart_pct": safe_pct(c, v),
            "cart_to_checkout_pct": safe_pct(ch, c),
            "checkout_to_purchase_pct": safe_pct(p, ch),
            "overall_conversion_pct": safe_pct(p, v),
            "overall_abandonment_pct": round(100.0 - safe_pct(p, v), 2) if v > 0 else 0.0,
        }

    rows = [row_for("All Users", merged)]
    for seg_val in sorted(merged[segment_col].unique()):
        rows.append(row_for(seg_val, merged[merged[segment_col] == seg_val]))
    return pd.DataFrame(rows)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(ENRICHED_EVENTS_PATH, parse_dates=["event_timestamp"], low_memory=False)

    progression = compute_user_funnel_progression(df, entity_col="user_id")
    stage_df = summarize_stage_metrics(progression)
    overall_df = summarize_overall_metrics(stage_df, scope="user_level")

    device_df = compute_segmented_funnel(df, progression, "device_type")
    traffic_df = compute_segmented_funnel(df, progression, "traffic_source")
    category_df = compute_segmented_funnel(df, progression, "product_category")

    overall_df.to_csv(OUTPUT_DIR / "overall_funnel_metrics.csv", index=False)
    stage_df.to_csv(OUTPUT_DIR / "funnel_stage_metrics.csv", index=False)
    device_df.to_csv(OUTPUT_DIR / "device_funnel_metrics.csv", index=False)
    traffic_df.to_csv(OUTPUT_DIR / "traffic_source_funnel_metrics.csv", index=False)
    category_df.to_csv(OUTPUT_DIR / "product_category_funnel_metrics.csv", index=False)

    print("Overall Funnel Metrics (User-Level):")
    print(overall_df.to_string(index=False))
    print("\nStage Metrics:")
    print(stage_df.to_string(index=False))
    print("\nDevice Funnel Metrics:")
    print(device_df.to_string(index=False))
    print("\nTraffic Source Funnel Metrics:")
    print(traffic_df.to_string(index=False))
    print("\nProduct Category Funnel Metrics:")
    print(category_df.to_string(index=False))


if __name__ == "__main__":
    main()
