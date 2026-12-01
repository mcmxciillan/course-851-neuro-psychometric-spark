"""Pillar 8 Anchor Tests: Architectural Seam & Dependency Boundaries."""

from __future__ import annotations

import ast
from pathlib import Path
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
DOMAINS_DIR = PROJECT_ROOT / "src" / "domains"

FORBIDDEN_DELIVERY_IMPORTS = {
    "pyspark",
    "scipy",
    "pyarrow",
    "requests",
    "urllib",
    "subprocess",
    "matplotlib",
    "sklearn",
}


def test_delivery_scripts_exist_and_are_under_30_lines() -> None:
    """Tier 1 Thin Delivery Adapters must exist and remain strictly < 30 lines."""
    expected_scripts = [
        SCRIPTS_DIR / "fetch_lemon_cohort.py",
        SCRIPTS_DIR / "run_cluster_pipeline.py",
        SCRIPTS_DIR / "run_edge_comparison.py",
        SCRIPTS_DIR / "compile_ieee_report.py",
        SCRIPTS_DIR / "compile_presentation.py",
    ]
    for script_path in expected_scripts:
        assert script_path.exists(), f"Missing thin delivery script: {script_path}"
        lines = script_path.read_text(encoding="utf-8").splitlines()
        assert len(lines) < 30, (
            f"{script_path.name} has {len(lines)} lines; thin adapters must be < 30 lines."
        )


def test_delivery_scripts_import_only_domain_facades() -> None:
    """Tier 1 scripts must never import raw Spark, Scipy, Parquet, or plotting SDKs."""
    for script_path in sorted(SCRIPTS_DIR.glob("*.py")):
        tree = ast.parse(script_path.read_text(encoding="utf-8"), filename=str(script_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top_pkg = alias.name.split(".")[0]
                    assert top_pkg not in FORBIDDEN_DELIVERY_IMPORTS, (
                        f"Forbidden direct import '{alias.name}' in thin adapter {script_path.name}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                top_pkg = node.module.split(".")[0]
                assert top_pkg not in FORBIDDEN_DELIVERY_IMPORTS, (
                    f"Forbidden direct import from '{node.module}' in thin adapter {script_path.name}"
                )


def test_domain_subsystems_expose_public_barrels_and_have_zero_circular_imports() -> None:
    """Pillar 6 & 8: Every domain subsystem exposes __init__.py and forms a strict DAG."""
    expected_domains = {"guard", "gateways", "dsp", "riemannian", "mllib", "reporting"}
    for domain in expected_domains:
        barrel = DOMAINS_DIR / domain / "__init__.py"
        assert barrel.exists(), f"Missing domain barrel facade: {barrel}"

    # Build domain-to-domain dependency graph via AST inspection
    graph: dict[str, set[str]] = {d: set() for d in expected_domains}
    for domain in expected_domains:
        domain_dir = DOMAINS_DIR / domain
        for py_file in domain_dir.glob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module:
                    parts = node.module.split(".")
                    if len(parts) >= 3 and parts[0] == "src" and parts[1] == "domains":
                        target_domain = parts[2]
                        if target_domain in expected_domains and target_domain != domain:
                            graph[domain].add(target_domain)

    # Detect cycles using DFS coloring
    visiting: set[str] = set()
    visited: set[str] = set()

    def has_cycle(node: str) -> bool:
        visiting.add(node)
        for neighbor in graph.get(node, set()):
            if neighbor in visiting:
                return True
            if neighbor not in visited and has_cycle(neighbor):
                return True
        visiting.remove(node)
        visited.add(node)
        return False

    for domain in expected_domains:
        if domain not in visited:
            assert not has_cycle(domain), f"Circular dependency detected involving domain '{domain}': {graph}"
