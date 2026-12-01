"""Tier 1 Thin Delivery Adapter (<30 lines): Compiles Figures, Tables & 5-Page IEEE Report."""

from __future__ import annotations

from pathlib import Path
import sys

from src.domains.reporting import IeeeReportCompiler


def main() -> int:
    project_root = Path(__file__).resolve().parents[1]
    outputs = IeeeReportCompiler.compile_all(project_root=project_root)
    for label, path in outputs.items():
        print(f"[OK] Generated {label}: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
