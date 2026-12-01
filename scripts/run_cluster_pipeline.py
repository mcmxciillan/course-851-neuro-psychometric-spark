"""Tier 1 Thin Delivery Adapter (<30 lines): Executes Simulated Multi-Node Spark EEG Pipeline."""

from __future__ import annotations

from pathlib import Path
import sys

from src.domains.reporting import BenchmarkReportStateModel


def main() -> int:
    project_root = Path(__file__).resolve().parents[1]
    audit_path = BenchmarkReportStateModel.run_cluster_benchmark_and_save(
        project_root=project_root,
        n_subjects=36,
        duration_sec=32,
    )
    print(f"[OK] Spark Multi-Node Benchmark Audit Log saved to: {audit_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
