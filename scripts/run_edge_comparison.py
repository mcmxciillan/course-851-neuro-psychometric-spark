"""Tier 1 Thin Delivery Adapter (<30 lines): PySpark Cluster vs. Rust Edge Benchmark."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from src.domains.reporting import BenchmarkReportStateModel


def main() -> int:
    parser = argparse.ArgumentParser(description="Run PySpark vs. Rust edge benchmark.")
    parser.add_argument("--n-windows", type=int, default=120)
    args = parser.parse_args()

    out_path = BenchmarkReportStateModel.run_edge_comparison_and_save(
        project_root=Path(__file__).resolve().parents[1],
        n_windows=args.n_windows,
    )
    print(f"[OK] Comparative PySpark vs. Rust telemetry saved to: {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
