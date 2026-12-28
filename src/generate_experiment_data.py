"""Phase 4: Reproducible synthetic A/B testing experiment data generator.

Generates three independent synthetic datasets without modifying historical UCI
data or Phase 3 outputs:
  - data/synthetic/experiment_assignments.csv
  - data/synthetic/experiment_events.csv
  - data/synthetic/experiment_results.csv

Supports configurable scenarios ('positive', 'neutral', 'negative') via
ExperimentConfig so outcomes are never forced to be statistically significant.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SYNTHETIC_DIR = PROJECT_ROOT / "data" / "synthetic"
ASSIGNMENTS_PATH = SYNTHETIC_DIR / "experiment_assignments.csv"
EVENTS_PATH = SYNTHETIC_DIR / "experiment_events.csv"
RESULTS_PATH = SYNTHETIC_DIR / "experiment_results.csv"

SCENARIO_RATES: Dict[str, Tuple[float, float]] = {
    "positive": (0.10, 0.12),
    "neutral": (0.10, 0.10),
    "negative": (0.10, 0.085),
}


@dataclass
class ExperimentConfig:
    """Configurable parameters for reproducible A/B experiment generation."""

    experiment_id: str = "EXP_CHECKOUT_V1"
    scenario: str = "positive"
    n_users: int = 10_000
    allocation_ratio: float = 0.50  # fraction assigned to variant
    baseline_conversion_prob: float = 0.10
    variant_conversion_prob: float = 0.12
    random_seed: int = 2026
    start_date: str = "2026-01-01"
    duration_days: int = 28
    # Conditional drop-off split for non-converting users (must sum to 1.0)
    non_conv_browse_only: float = 0.50
    non_conv_cart_abandon: float = 0.30
    non_conv_checkout_abandon: float = 0.20
    # Event time gap bounds (seconds)
    gap_min_sec: int = 15
    gap_max_sec: int = 240


def generate_experiment_data(
    config: ExperimentConfig,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Generate assignments, events, and participant-level results."""
    rng = np.random.default_rng(config.random_seed)

    user_ids = [f"EXP_USER_{i:05d}" for i in range(1, config.n_users + 1)]
    is_variant = rng.random(config.n_users) < config.allocation_ratio
    groups = np.where(is_variant, "variant", "control")

    start_ts = pd.Timestamp(config.start_date)
    total_sec = config.duration_days * 86_400
    assign_offsets = rng.integers(0, total_sec, size=config.n_users)
    assign_timestamps = [
        start_ts + pd.Timedelta(seconds=int(off)) for off in assign_offsets
    ]

    assignments_df = pd.DataFrame(
        {
            "user_id": user_ids,
            "experiment_id": config.experiment_id,
            "experiment_group": groups,
            "assignment_timestamp": assign_timestamps,
        }
    )

    conv_probs = np.where(
        is_variant,
        config.variant_conversion_prob,
        config.baseline_conversion_prob,
    )
    converted_flags = rng.random(config.n_users) < conv_probs

    non_conv_choices = np.array(
        ["browse_only", "cart_abandon", "checkout_abandon"]
    )
    non_conv_probs = np.array(
        [
            config.non_conv_browse_only,
            config.non_conv_cart_abandon,
            config.non_conv_checkout_abandon,
        ]
    )
    non_conv_probs /= non_conv_probs.sum()

    events: List[Dict] = []
    results: List[Dict] = []
    event_counter = 1

    for idx in range(config.n_users):
        uid = user_ids[idx]
        grp = str(groups[idx])
        assign_ts = assign_timestamps[idx]
        session_id = f"EXP_SES_{idx + 1:05d}"
        converted = bool(converted_flags[idx])

        # Session starts shortly after assignment (10–3600 seconds)
        ts = assign_ts + pd.Timedelta(seconds=int(rng.integers(10, 3601)))

        if converted:
            seq = ["view_product", "add_to_cart", "begin_checkout", "purchase"]
        else:
            outcome = str(rng.choice(non_conv_choices, p=non_conv_probs))
            if outcome == "browse_only":
                seq = ["view_product"]
            elif outcome == "cart_abandon":
                seq = ["view_product", "add_to_cart"]
            else:
                seq = ["view_product", "add_to_cart", "begin_checkout"]

        conversion_ts = pd.NaT
        for step_i, ev_type in enumerate(seq):
            if step_i > 0:
                gap = int(rng.integers(config.gap_min_sec, config.gap_max_sec + 1))
                ts = ts + pd.Timedelta(seconds=gap)
            events.append(
                {
                    "event_id": f"EXP_EVT_{event_counter:07d}",
                    "user_id": uid,
                    "session_id": session_id,
                    "event_type": ev_type,
                    "event_timestamp": ts,
                    "experiment_id": config.experiment_id,
                    "experiment_group": grp,
                    "data_source": "synthetic_experiment",
                }
            )
            event_counter += 1
            if ev_type == "purchase":
                conversion_ts = ts

        results.append(
            {
                "user_id": uid,
                "experiment_id": config.experiment_id,
                "experiment_group": grp,
                "assigned_date": assign_ts.normalize(),
                "converted": int(converted),
                "conversion_timestamp": conversion_ts,
            }
        )

    events_df = pd.DataFrame(events)
    results_df = pd.DataFrame(results)
    return assignments_df, events_df, results_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate reproducible synthetic A/B testing datasets."
    )
    parser.add_argument(
        "--scenario",
        choices=list(SCENARIO_RATES.keys()),
        default="positive",
        help="Experiment scenario: positive, neutral, or negative.",
    )
    parser.add_argument("--n-users", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base_rate, var_rate = SCENARIO_RATES[args.scenario]
    config = ExperimentConfig(
        scenario=args.scenario,
        n_users=args.n_users,
        baseline_conversion_prob=base_rate,
        variant_conversion_prob=var_rate,
        random_seed=args.seed,
    )

    SYNTHETIC_DIR.mkdir(parents=True, exist_ok=True)
    assignments_df, events_df, results_df = generate_experiment_data(config)

    assignments_df.to_csv(ASSIGNMENTS_PATH, index=False)
    events_df.to_csv(EVENTS_PATH, index=False)
    results_df.to_csv(RESULTS_PATH, index=False)

    print(f"Scenario: {config.scenario} (control={base_rate}, variant={var_rate})")
    print(f"Saved assignments ({len(assignments_df):,} rows): {ASSIGNMENTS_PATH}")
    print(f"Saved events ({len(events_df):,} rows): {EVENTS_PATH}")
    print(f"Saved results ({len(results_df):,} rows): {RESULTS_PATH}")
    print("\nGroup allocation:")
    print(assignments_df["experiment_group"].value_counts().to_string())
    print("\nObserved conversion rates (descriptive only):")
    print(
        results_df.groupby("experiment_group")["converted"]
        .agg(["count", "sum", "mean"])
        .to_string()
    )


if __name__ == "__main__":
    main()
