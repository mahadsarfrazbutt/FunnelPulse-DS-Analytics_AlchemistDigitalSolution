"""Phase 9: Funnel bottleneck identification and revenue opportunity analysis.

Reads Phase 7 funnel metrics (outputs/funnel/*.csv) and valid historical UCI
transactions (data/synthetic/transaction_items.csv).

Outputs:
  - outputs/insights/bottleneck_summary.csv
  - outputs/insights/segment_bottleneck_analysis.csv
  - outputs/insights/revenue_opportunity_scenarios.csv
  - outputs/insights/business_insights.csv
  - reports/bottleneck_analysis_report.txt
"""

from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FUNNEL_DIR = PROJECT_ROOT / "outputs" / "funnel"
TRANSACTION_ITEMS_PATH = PROJECT_ROOT / "data" / "synthetic" / "transaction_items.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "insights"
REPORTS_DIR = PROJECT_ROOT / "reports"

MIN_RELIABLE_SEGMENT_USERS = 100
RECOVERY_SCENARIOS = (0.05, 0.10, 0.15)


def compute_historical_aov(items_path: Path) -> Tuple[float, float, int]:
    """Compute historical AOV from valid identified UCI invoices."""
    items = pd.read_csv(
        items_path, usecols=["invoice", "line_total"], low_memory=False
    )
    items["invoice"] = items["invoice"].astype(str)
    total_revenue = float(items["line_total"].sum())
    n_invoices = int(items["invoice"].nunique())
    aov = round(total_revenue / n_invoices, 2) if n_invoices > 0 else 0.0
    return aov, round(total_revenue, 2), n_invoices


def identify_bottlenecks(stage_df: pd.DataFrame) -> pd.DataFrame:
    """Compute transition-level absolute and relative drop-offs."""
    df = stage_df.sort_values("stage_order").reset_index(drop=True)
    rows: List[Dict[str, object]] = []
    for i in range(1, len(df)):
        prev_row = df.iloc[i - 1]
        curr_row = df.iloc[i]
        entering = int(prev_row["users"])
        progressing = int(curr_row["users"])
        abs_drop = max(0, entering - progressing)
        rel_drop = round((abs_drop / entering) * 100.0, 2) if entering > 0 else 0.0
        conv_rate = round((progressing / entering) * 100.0, 2) if entering > 0 else 0.0
        rows.append(
            {
                "transition": f"{prev_row['stage_label']} -> {curr_row['stage_label']}",
                "from_stage": str(prev_row["stage"]),
                "to_stage": str(curr_row["stage"]),
                "users_entering": entering,
                "users_progressing": progressing,
                "absolute_dropoff": abs_drop,
                "conversion_rate_pct": conv_rate,
                "relative_dropoff_pct": rel_drop,
            }
        )
    out = pd.DataFrame(rows)
    if not out.empty:
        max_abs_idx = out["absolute_dropoff"].idxmax()
        max_rel_idx = out["relative_dropoff_pct"].idxmax()
        out["is_largest_absolute_loss"] = out.index == max_abs_idx
        out["is_highest_relative_dropoff"] = out.index == max_rel_idx
    return out


def analyze_segment_bottlenecks(
    segment_files: Dict[str, Path],
    min_users: int = MIN_RELIABLE_SEGMENT_USERS,
) -> pd.DataFrame:
    """Find weakest/strongest segments while flagging small sample sizes."""
    rows: List[Dict[str, object]] = []
    for seg_col, path in segment_files.items():
        sdf = pd.read_csv(path)
        sdf = sdf[sdf[seg_col] != "All Users"].copy()
        for r in sdf.itertuples(index=False):
            n_users = int(getattr(r, "view_product_users"))
            rows.append(
                {
                    "dimension": seg_col,
                    "segment": str(getattr(r, seg_col)),
                    "view_product_users": n_users,
                    "purchase_users": int(getattr(r, "purchase_users")),
                    "overall_conversion_pct": float(getattr(r, "overall_conversion_pct")),
                    "overall_abandonment_pct": float(getattr(r, "overall_abandonment_pct")),
                    "sample_reliable": n_users >= min_users,
                }
            )
    return pd.DataFrame(rows)


def compute_revenue_scenarios(
    bottleneck_df: pd.DataFrame,
    stage_df: pd.DataFrame,
    aov: float,
    recovery_rates: Tuple[float, ...] = RECOVERY_SCENARIOS,
) -> pd.DataFrame:
    """Estimate hypothetical revenue opportunity for the primary bottleneck.

    Primary bottleneck rule: transition with the largest absolute customer loss.
    """
    primary = bottleneck_df[bottleneck_df["is_largest_absolute_loss"]].iloc[0]
    recoverable_users = int(primary["absolute_dropoff"])
    to_stage = str(primary["to_stage"])

    to_users = int(stage_df.loc[stage_df["stage"] == to_stage, "users"].iloc[0])
    purch_users = int(stage_df.loc[stage_df["stage"] == "purchase", "users"].iloc[0])
    downstream_conv = (purch_users / to_users) if to_users > 0 else 0.0

    rows: List[Dict[str, object]] = []
    for rate in recovery_rates:
        recovered_to_next = recoverable_users * rate
        additional_conversions = round(recovered_to_next * downstream_conv, 2)
        est_revenue = round(additional_conversions * aov, 2)
        rows.append(
            {
                "primary_bottleneck": str(primary["transition"]),
                "recoverable_users": recoverable_users,
                "assumed_dropoff_reduction_pct": round(rate * 100.0, 1),
                "downstream_conversion_rate_pct": round(downstream_conv * 100.0, 2),
                "estimated_additional_conversions": additional_conversions,
                "historical_aov_gbp": aov,
                "estimated_revenue_opportunity_gbp": est_revenue,
                "note": "Hypothetical scenario estimate, not a guaranteed outcome",
            }
        )
    return pd.DataFrame(rows)


def build_insights(
    bottleneck_df: pd.DataFrame,
    seg_df: pd.DataFrame,
    scenario_df: pd.DataFrame,
    aov: float,
) -> pd.DataFrame:
    """Derive concise insights dynamically from computed metrics."""
    primary = bottleneck_df[bottleneck_df["is_largest_absolute_loss"]].iloc[0]
    rel_top = bottleneck_df[bottleneck_df["is_highest_relative_dropoff"]].iloc[0]
    reliable = seg_df[seg_df["sample_reliable"]]

    weakest_dev = reliable[reliable["dimension"] == "device_type"].sort_values("overall_conversion_pct").iloc[0]
    worst_trf = reliable[reliable["dimension"] == "traffic_source"].sort_values("overall_abandonment_pct", ascending=False).iloc[0]
    best_cat = reliable[reliable["dimension"] == "product_category"].sort_values("overall_conversion_pct", ascending=False).iloc[0]
    mid_scen = scenario_df.iloc[len(scenario_df) // 2]

    insights = [
        (
            "largest_absolute_bottleneck",
            f"{primary['transition']} loses the most customers ({int(primary['absolute_dropoff']):,} users, {primary['relative_dropoff_pct']}% drop-off).",
        ),
        (
            "highest_relative_dropoff",
            f"{rel_top['transition']} has the highest relative abandonment rate ({rel_top['relative_dropoff_pct']}%).",
        ),
        (
            "weakest_device",
            f"{weakest_dev['segment']} has the lowest overall conversion ({weakest_dev['overall_conversion_pct']}%, n={int(weakest_dev['view_product_users']):,}).",
        ),
        (
            "highest_abandonment_traffic",
            f"{worst_trf['segment']} has the highest abandonment ({worst_trf['overall_abandonment_pct']}%, n={int(worst_trf['view_product_users']):,}).",
        ),
        (
            "best_product_category",
            f"{best_cat['segment']} has the highest overall conversion ({best_cat['overall_conversion_pct']}%, n={int(best_cat['view_product_users']):,}).",
        ),
        (
            "hypothetical_revenue_scenario",
            f"A {mid_scen['assumed_dropoff_reduction_pct']}% drop-off reduction at {mid_scen['primary_bottleneck']} implies ~{mid_scen['estimated_additional_conversions']} additional conversions (~GBP {mid_scen['estimated_revenue_opportunity_gbp']:,.2f} at historical AOV GBP {aov:,.2f}).",
        ),
    ]
    return pd.DataFrame(insights, columns=["insight_key", "finding"])


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    stage_df = pd.read_csv(FUNNEL_DIR / "funnel_stage_metrics.csv")
    aov, total_rev, n_invoices = compute_historical_aov(TRANSACTION_ITEMS_PATH)

    bottleneck_df = identify_bottlenecks(stage_df)
    seg_df = analyze_segment_bottlenecks(
        {
            "device_type": FUNNEL_DIR / "device_funnel_metrics.csv",
            "traffic_source": FUNNEL_DIR / "traffic_source_funnel_metrics.csv",
            "product_category": FUNNEL_DIR / "product_category_funnel_metrics.csv",
        }
    )
    scenario_df = compute_revenue_scenarios(bottleneck_df, stage_df, aov)
    insights_df = build_insights(bottleneck_df, seg_df, scenario_df, aov)

    bottleneck_df.to_csv(OUTPUT_DIR / "bottleneck_summary.csv", index=False)
    seg_df.to_csv(OUTPUT_DIR / "segment_bottleneck_analysis.csv", index=False)
    scenario_df.to_csv(OUTPUT_DIR / "revenue_opportunity_scenarios.csv", index=False)
    insights_df.to_csv(OUTPUT_DIR / "business_insights.csv", index=False)

    report_lines = [
        "BOTTLENECK & REVENUE OPPORTUNITY REPORT",
        "=======================================",
        f"Historical valid revenue: GBP {total_rev:,.2f} across {n_invoices:,} unique invoices",
        f"Historical AOV: GBP {aov:,.2f}",
        "",
        "Key Findings:",
    ]
    for r in insights_df.itertuples(index=False):
        report_lines.append(f"- [{r.insight_key}] {r.finding}")
    report_lines.append("")
    report_lines.append("Disclaimer: Revenue scenarios are hypothetical estimates based on synthetic funnel events and historical AOV.")
    report_text = "\n".join(report_lines) + "\n"
    (REPORTS_DIR / "bottleneck_analysis_report.txt").write_text(report_text, encoding="utf-8")
    print(report_text)


if __name__ == "__main__":
    main()
