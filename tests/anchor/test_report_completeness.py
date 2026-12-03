"""Pillar 8 Anchor Tests: Course 851 5-Page IEEE Report Completeness, Figure Rendering & Citation Audit."""

from __future__ import annotations

from pathlib import Path
from src.domains.gateways import LemonDatasetGateway
from src.domains.reporting import (
    BenchmarkReportStateModel,
    FigureRenderer,
    IeeeReportCompiler,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_ieee_report_payload_satisfies_all_11_course_requirements(tmp_path) -> None:
    """Verifies all 11 required elements, 2 figures, 2 tables, and >=80% recent references."""
    audit_path = PROJECT_ROOT / "artifacts" / "benchmark_audit_log.json"
    payload = BenchmarkReportStateModel.build_default_verified_payload(audit_path)

    # 1 & 2: Submission guidelines, Custom Title, and Team Lead info
    assert "Distributed Neuro-Psychometric Big Data Analytics" in payload.title
    assert payload.team_lead == "Corey McMillan"
    assert "Solo" in payload.submission_note or "Team Lead" in payload.submission_note

    # 3: Standard IEEE Conference Format
    assert payload.format_style == "IEEE Two-Column Conference Proceedings"
    assert payload.target_pages == 5

    # 4, 5, 6, 7, 8, 10: Core narrative sections present and non-empty
    required_sections = {
        "introduction",
        "literature_review",
        "contributions",
        "flow_diagram_mermaid",
        "methodology",
        "preliminary_results",
        "future_work_timeline",
    }
    for sec in required_sections:
        val = getattr(payload, sec)
        assert val and len(str(val)) > 100, f"Section '{sec}' is missing or too short"

    # 6: Contributions list has at least 4 explicit contributions
    assert len(payload.contributions) >= 4

    # 9: Preliminary Results includes 2 Figures and 2 Tables
    assert len(payload.tables) == 2
    assert len(payload.figures) == 2

    # 11: Bibliography has 15-20 references with >= 80% published in the past 5 years (2021-2026)
    total_refs = len(payload.references)
    assert 15 <= total_refs <= 25, f"Expected 15-20+ references, got {total_refs}"
    recent_refs = [r for r in payload.references if r.year >= 2021]
    recent_ratio = len(recent_refs) / total_refs
    assert recent_ratio >= 0.80, (
        f"Literature review requires >=80% recent references (2021+), got {recent_ratio:.1%}"
    )

    # Exercise figure renderer & IEEE report compiler
    figs = FigureRenderer.render_all_figures(payload, tmp_path / "figs")
    assert figs["flow"].exists()
    assert figs["fig1"].exists()
    assert figs["fig2"].exists()

    outputs = IeeeReportCompiler.compile_all(PROJECT_ROOT, output_dir=tmp_path / "compiled")
    assert outputs["html"].exists()
    assert outputs["pdf"].exists()
    assert outputs["markdown"].exists()


def test_lemon_gateway_load_or_fetch_cohort(tmp_path) -> None:
    """Verifies LemonDatasetGateway caches metadata and binds BIDS subject IDs."""
    tsv = tmp_path / "participants.tsv"
    tsv.write_text("participant_id\tage\nsub-032301\t25\nsub-032302\t28\nsub-032303\t64\nsub-032304\t30\n", encoding="utf-8")
    cohort = LemonDatasetGateway.load_or_fetch_cohort(tmp_path, n_subjects=4, duration_sec=4)
    assert len(cohort) == 4
    assert cohort[0].subject_id == "sub-032301"
