"""Pillar 8 Anchor Tests (Phase 5: US-15 & US-16): 5-Modality Ablations, Permutation Stats, Topomaps & Interactive Showcase."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pytest

from src.domains.dsp import DspModule, MicrostateAnalyzer
from src.domains.gateways import (
    FakeLemonDatasetGateway,
    FakeRustEdgeGateway,
    LemonDatasetGateway,
    LocalSparkGateway,
)
from src.domains.mllib import (
    AblationModalityResult,
    FeatureStoreRepository,
    MllibClassifierModule,
    PermutationStats,
)
from src.domains.reporting import (
    BenchmarkReportStateModel,
    FigureRenderer,
    IeeeReportCompiler,
    InteractiveShowcaseStateModel,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_us15_subject_permutation_significance_and_holm_bonferroni_null_control() -> None:
    """US-15 AC-2 & AC-3: 1,000x subject permutations reject noise and validate true signals."""
    rng = np.random.default_rng(2026)
    n_subjects = 24
    subject_ids = [f"sub-{32301 + i:06d}" for i in range(n_subjects)]
    labels = np.array([0] * (n_subjects // 2) + [1] * (n_subjects // 2), dtype=np.float64)

    # AC-3: Pure noise probabilities across 5 modalities -> null centers at 0.50 & Holm rejects 0 false discoveries
    noise_pvals: list[float] = []
    for m_idx in range(5):
        noise_probs = rng.uniform(0.0, 1.0, size=n_subjects)
        res = PermutationStats.evaluate_subject_permutations(
            subject_ids=subject_ids,
            subject_labels=labels,
            subject_probs=noise_probs,
            n_permutations=1000,
            seed=100 + m_idx,
        )
        assert abs(res.null_mean_auc - 0.50) < 0.03
        assert 0.25 <= res.observed_auc <= 0.75
        noise_pvals.append(res.empirical_p_value)

    adj_noise, sig_noise = PermutationStats.apply_holm_bonferroni(noise_pvals, alpha=0.05)
    assert all(p > 0.05 for p in adj_noise)
    assert not any(sig_noise)

    # True signal: well-separated out-of-subject predictions -> p <= 0.005, Cohen's d > 1.5, significant=True
    signal_probs = np.where(
        labels == 1,
        np.clip(rng.normal(0.79, 0.09, size=n_subjects), 0.01, 0.99),
        np.clip(rng.normal(0.24, 0.09, size=n_subjects), 0.01, 0.99),
    )
    sig_res = PermutationStats.evaluate_subject_permutations(
        subject_ids=subject_ids,
        subject_labels=labels,
        subject_probs=signal_probs,
        n_permutations=1000,
        seed=42,
    )
    assert sig_res.observed_auc > 0.90
    assert sig_res.empirical_p_value <= 0.005
    assert sig_res.cohens_d > 1.5

    adj_mixed, sig_mixed = PermutationStats.apply_holm_bonferroni(
        [sig_res.empirical_p_value, 0.42, 0.81], alpha=0.05
    )
    assert sig_mixed == [True, False, False]
    assert adj_mixed[0] < 0.05


def test_us15_five_modality_ablation_matrix_stratified_by_condition_and_age(tmp_path: Path) -> None:
    """US-15 AC-1: Runs all 5 feature modalities across eyes_closed/eyes_open with Holm-Bonferroni stats."""
    spark = LocalSparkGateway.get_or_create_session()
    synth_dir = tmp_path / "ablation_bids"
    FakeLemonDatasetGateway.write_synthetic_bids_cache(
        synth_dir, n_subjects=8, duration_sec=8, seed=73
    )
    descriptors = LemonDatasetGateway.discover_verified_descriptors(synth_dir, max_subjects=8)
    rdd = DspModule.distribute_descriptor_processing(
        spark.sparkContext, descriptors, num_partitions=2
    )
    df = FeatureStoreRepository.commit_condition_partitioned_manifold_parquet(
        spark, rdd, tmp_path / "ablation_store.parquet"
    )

    ablation_rows: list[AblationModalityResult] = MllibClassifierModule.run_ablation_matrix(
        spark=spark,
        df=df,
        conditions=("eyes_closed", "eyes_open"),
        n_folds=3,
        n_permutations=200,
    )

    modalities_seen = {r.modality for r in ablation_rows}
    expected_modalities = {
        "Total Band Power",
        "Periodic + 1/f Aperiodic PSD",
        "EEG Microstates (A-D)",
        "Frechet-Aligned SPD Tangent",
        "Full Multi-Modal Fusion",
    }
    assert modalities_seen == expected_modalities
    assert {r.condition for r in ablation_rows} == {"eyes_closed", "eyes_open"}
    assert len(ablation_rows) == 10  # 5 modalities x 2 conditions
    for row in ablation_rows:
        assert row.zero_leakage_verified is True
        assert 0.0 <= row.subject_roc_auc <= 1.0
        assert 0.0 <= row.holm_adjusted_p_value <= 1.0
        assert "young_20_35" in row.age_cohort_aucs or "older_59_77" in row.age_cohort_aucs


def test_us16_topomap_tradeoff_figures_and_interactive_filterable_showcase(tmp_path: Path) -> None:
    """US-16 AC-1 & AC-2: 300-DPI scalp topomaps, PySpark-vs-Rust chart, and client-side filterable showcase."""
    rng = np.random.default_rng(16)
    faa_map = rng.normal(0.0, 0.35, size=61)
    faa_map[4] = 0.95  # Strong right-frontal F4 contrast
    faa_map[3] = -0.85  # Strong left-frontal F3 contrast
    templates = MicrostateAnalyzer.default_canonical_templates(n_channels=61)

    topo_path = tmp_path / "fig3_scalp_topomaps.png"
    FigureRenderer.render_scalp_topomap_figure(faa_map, templates, topo_path)
    assert topo_path.exists() and topo_path.stat().st_size > 10_000

    edge_tel = BenchmarkReportStateModel.build_edge_comparison_telemetry(
        rust_metrics=FakeRustEdgeGateway.run_streaming_benchmark(n_windows=120),
        spark_1w_sec=5.04,
        spark_3w_sec=1.92,
        total_windows=1116,
        spark_rss_mb=912.0,
    )
    tradeoff_path = tmp_path / "fig4_pyspark_vs_rust_tradeoff.png"
    FigureRenderer.render_edge_tradeoff_figure(edge_tel, tradeoff_path)
    assert tradeoff_path.exists() and tradeoff_path.stat().st_size > 10_000

    # Headless InteractiveShowcaseStateModel produces schema-versioned filterable JSON bundle
    showcase_state = InteractiveShowcaseStateModel.build_showcase_payload(PROJECT_ROOT)
    assert showcase_state["schema_version"] == "2.0"
    assert showcase_state["references_recency_pct"] >= 80.0
    assert len(showcase_state["ablation_rows"]) >= 5
    json.dumps(showcase_state)  # Must be strictly JSON-serializable

    # End-to-end compile_all produces IEEE HTML, PDF, Markdown, AND interactive HTML showcase
    outputs = IeeeReportCompiler.compile_all(PROJECT_ROOT, output_dir=tmp_path / "report_out")
    assert "showcase" in outputs
    showcase_html_path = outputs["showcase"]
    assert showcase_html_path.exists()
    html_text = showcase_html_path.read_text(encoding="utf-8")
    assert "course-851-showcase-state" in html_text
    assert "<details" in html_text  # Native searchable disclosures (modern-web-guidance)
    assert 'id="filter-trait"' in html_text
    assert 'id="filter-condition"' in html_text
    assert 'id="filter-modality"' in html_text


def test_final_presentation_deck_animations_zero_code_and_html_script(tmp_path: Path) -> None:
    """Verifies 13-slide NCAT PPTX has click-by-click animations, zero source code, and HTML guide."""
    from pptx import Presentation
    from src.domains.reporting import PresentationBuilder

    outputs = PresentationBuilder.compile_presentation_package(
        PROJECT_ROOT, output_dir=tmp_path / "pres_out"
    )
    assert outputs["pptx"].exists()
    assert outputs["script_html"].exists()

    prs = Presentation(str(outputs["pptx"]))
    assert len(prs.slides) == 13
    animated_count = 0
    forbidden_code_tokens = ("def ", "import ", "class ", "fn main", "SELECT ", "for idx in")
    for slide in prs.slides:
        if "clickEffect" in slide._element.xml:
            animated_count += 1
        slide_text = "\n".join(
            sh.text for sh in slide.shapes if sh.has_text_frame
        )
        for token in forbidden_code_tokens:
            assert token not in slide_text, f"Forbidden code snippet '{token}' found on slide!"
        assert "—" not in slide_text, "Em-dash found on slide!"
    assert animated_count >= 12

    script_text = outputs["script_html"].read_text(encoding="utf-8")
    assert "Slide 13 of 13" in script_text
    assert "Focus Mode" in script_text
    assert "<details" in script_text
    assert "—" not in script_text and "&mdash;" not in script_text
    assert 'id="definitions-section"' in script_text
    assert "Non-Euclidean Geometry" in script_text
