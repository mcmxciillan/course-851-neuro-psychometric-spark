"""Tier 1 Thin Delivery Adapter (<30 lines): Compiles Animated Final Slide Deck & HTML Script."""

from __future__ import annotations

from pathlib import Path
import sys

from src.domains.reporting import PresentationBuilder


def main() -> int:
    outputs = PresentationBuilder.compile_presentation_package(
        project_root=Path(__file__).resolve().parents[1]
    )
    for label, path in outputs.items():
        print(f"[OK] Generated {label}: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
