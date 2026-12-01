"""Tier 1 Thin Delivery Adapter (<30 lines): Allowlisted OpenNeuro ds000221 Cohort Fetcher."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from src.domains.gateways import LemonDatasetGateway


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch allowlisted MPI-Leipzig LEMON BIDS cohort.")
    parser.add_argument("--max-subjects", type=int, default=48)
    parser.add_argument("--seed-synthetic-cache", action="store_true")
    args = parser.parse_args()

    cache_dir = LemonDatasetGateway.run_cli_cohort_fetch(
        project_root=Path(__file__).resolve().parents[1],
        max_subjects=args.max_subjects,
        allow_synthetic_seed=args.seed_synthetic_cache,
    )
    print(f"[OK] LEMON BIDS cache ready at: {cache_dir} (cap={args.max_subjects})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
