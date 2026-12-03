"""Pillar 8 Anchor Tests (Phase 4: US-13 & US-14): Multi-Axis Nested MLlib CV & Rust-to-Python Numerical Parity."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from src.domains.gateways import (
    FakeLemonDatasetGateway,
    FakeRustEdgeGateway,
    LemonDatasetGateway,
    LocalSparkGateway,
    RustEdgeBenchmarkGateway,
)
from src.domains.dsp import DspModule
from src.domains.riemannian import RiemannianModule
from src.domains.mllib import (
    ContinuousTraitRegressionSummary,
    FeatureStoreRepository,
    MllibClassifierModule,
    NestedTraitEvaluationSummary,
    SubjectLeakageError,
)
from src.domains.reporting import BenchmarkReportStateModel

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_us13_nested_split_leakage_guard_and_multi_axis_jungian_decoding(tmp_path: Path) -> None:
    """US-13 AC-1, AC-2, AC-3: Nested 3-way split guard, E/I + T/F + N/S decoding + subject voting + BIS/BAS."""
    # AC-2: 3-way disjointness guard rejects any inner/outer overlap
    MllibClassifierModule.assert_nested_disjoint_subjects(
        inner_train={"sub-01", "sub-02"},
        inner_val={"sub-03"},
        outer_test={"sub-04"},
    )
    with pytest.raises(SubjectLeakageError, match="Nested split leakage"):
        MllibClassifierModule.assert_nested_disjoint_subjects(
            inner_train={"sub-01", "sub-02"},
            inner_val={"sub-02"},
            outer_test={"sub-04"},
        )
    with pytest.raises(SubjectLeakageError, match="Nested split leakage"):
        MllibClassifierModule.assert_nested_disjoint_subjects(
            inner_train={"sub-01", "sub-02"},
            inner_val={"sub-03"},
            outer_test={"sub-01"},
        )

    # Build 8-subject manifold Parquet dataset with all 3 Jungian axes + BIS/BAS
    spark = LocalSparkGateway.get_or_create_session()
    synth_dir = tmp_path / "nested_cohort"
    FakeLemonDatasetGateway.write_synthetic_bids_cache(
        synth_dir, n_subjects=8, duration_sec=8, seed=108
    )
    descriptors = LemonDatasetGateway.discover_verified_descriptors(synth_dir, max_subjects=8)
    rdd = DspModule.distribute_descriptor_processing(
        spark.sparkContext, descriptors, num_partitions=2
    )
    df = FeatureStoreRepository.commit_condition_partitioned_manifold_parquet(
        spark, rdd, tmp_path / "nested_manifold.parquet"
    )

    # AC-1: Multi-axis nested CV across E/I, T/F, and N/S with subject-level probability aggregation
    trait_summaries: list[NestedTraitEvaluationSummary] = (
        MllibClassifierModule.evaluate_multi_axis_nested_cv(
            spark,
            df,
            outer_folds=3,
            inner_folds=2,
            reg_grid=(0.05, 0.25),
        )
    )
    assert len(trait_summaries) == 3
    axes = {s.trait_axis for s in trait_summaries}
    assert axes == {"E/I (Extraversion)", "T/F (Thinking-Feeling)", "N/S (Intuition-Sensing)"}
    for summary in trait_summaries:
        assert summary.nested_leakage_verified is True
        assert 0.0 <= summary.window_roc_auc <= 1.0
        assert 0.0 <= summary.subject_roc_auc <= 1.0
        assert len(summary.selected_reg_params) == 3

    # AC-3: Continuous BIS and BAS nested linear regression
    reg_summaries: list[ContinuousTraitRegressionSummary] = (
        MllibClassifierModule.evaluate_bis_bas_nested_regression(
            spark, df, outer_folds=3, inner_folds=2
        )
    )
    assert {r.target_name for r in reg_summaries} == {"BIS", "BAS"}
    for reg in reg_summaries:
        assert reg.nested_leakage_verified is True
        assert reg.rmse >= 0.0
        assert -1.0 <= reg.pearson_r <= 1.0


def test_us14_rust_edge_node_numerical_parity_and_benchmark_gateway(tmp_path: Path) -> None:
    """US-14 AC-1, AC-2, AC-3: <=1e-5 relative L2 parity between Rust and Python + throughput/RSS telemetry."""
    rng = np.random.default_rng(2026)
    fs = 250.0
    n_channels = 61
    n_samples = 500  # 2.0s window @ 250 Hz
    t = np.arange(n_samples, dtype=np.float64) / fs

    # Construct rich multi-frequency 61-channel test epoch
    latent = np.vstack(
        [
            np.sin(2 * np.pi * 6.0 * t + 0.3),
            np.sin(2 * np.pi * 10.0 * t + 1.1),
            np.sin(2 * np.pi * 21.0 * t + 0.7),
            np.cos(2 * np.pi * 35.0 * t + 0.2),
        ]
    )
    mixing = rng.normal(0, 2.2, size=(n_channels, 4))
    epoch = mixing @ latent + rng.normal(0, 1.8, size=(n_channels, n_samples))
    epoch[3, :] += 5.0 * np.sin(2 * np.pi * 10.0 * t)
    epoch[4, :] += 11.0 * np.sin(2 * np.pi * 10.0 * t)

    # Python reference outputs (including CAR + 4th-order Butterworth + 50 Hz Notch SOS filter!)
    sos_bundle = DspModule.design_filter_sos_bundle(fs=fs)
    py_filtered = DspModule.apply_car_and_zero_phase_filter(epoch, sos_bundle)
    py_spec = DspModule.compute_window_spectral_features(epoch, fs=fs)
    py_riem = RiemannianModule.project_to_tangent_space(epoch)

    # Rust native binary outputs (compiled via cargo build --release in benchmarks/rust_edge_node)
    rust_crate_dir = PROJECT_ROOT / "benchmarks" / "rust_edge_node"
    rs_filtered = RustEdgeBenchmarkGateway.apply_car_and_sos_filter_rust(
        rust_crate_dir=rust_crate_dir,
        raw_eeg=epoch,
        sos_bundle=sos_bundle,
        work_dir=tmp_path,
    )
    filt_rel_l2 = float(np.linalg.norm(py_filtered - rs_filtered) / np.linalg.norm(py_filtered))
    assert filt_rel_l2 <= 1e-5, f"CAR + SOS filter L2 parity error {filt_rel_l2:.2e} > 1e-5"

    rs_out = RustEdgeBenchmarkGateway.compute_epoch_features_rust(
        rust_crate_dir=rust_crate_dir,
        epoch=epoch,
        fs=fs,
        work_dir=tmp_path,
    )

    # AC-2: Relative L2 error <= 1e-5 across FAA, TBR, 305 band powers, and 1,891 SPD tangent features!
    faa_rel_err = abs(py_spec.faa_index - rs_out.faa_index) / max(abs(py_spec.faa_index), 1e-9)
    tbr_rel_err = abs(py_spec.frontal_tbr - rs_out.frontal_tbr) / max(abs(py_spec.frontal_tbr), 1e-9)

    py_bands = np.asarray(py_spec.band_powers_310, dtype=np.float64)
    rs_bands = np.asarray(rs_out.band_powers, dtype=np.float64)
    bands_rel_l2 = float(np.linalg.norm(py_bands - rs_bands) / np.linalg.norm(py_bands))

    py_tan = py_riem.tangent_vector
    rs_tan = np.asarray(rs_out.tangent_vector, dtype=np.float64)
    tan_rel_l2 = float(np.linalg.norm(py_tan - rs_tan) / np.linalg.norm(py_tan))

    assert faa_rel_err <= 1e-5, f"FAA parity error {faa_rel_err:.2e} > 1e-5"
    assert tbr_rel_err <= 1e-5, f"TBR parity error {tbr_rel_err:.2e} > 1e-5"
    assert bands_rel_l2 <= 1e-5, f"Band power L2 error {bands_rel_l2:.2e} > 1e-5"
    assert tan_rel_l2 <= 1e-5, f"SPD tangent L2 error {tan_rel_l2:.2e} > 1e-5"

    # AC-1: Streaming latency & RSS benchmark on batch of epochs (full CAR+SOS+Welch+SPD)
    batch_epochs = [epoch + rng.normal(0, 0.2, size=epoch.shape) for _ in range(24)]
    bench_metrics = RustEdgeBenchmarkGateway.run_streaming_benchmark(
        rust_crate_dir=rust_crate_dir,
        epochs=batch_epochs,
        fs=fs,
        work_dir=tmp_path,
        sos_bundle=sos_bundle,
    )
    assert bench_metrics.windows_per_sec > 10.0
    assert bench_metrics.p99_latency_ms >= bench_metrics.p50_latency_ms > 0.0
    assert bench_metrics.peak_rss_mb > 0.1

    # AC-3: Deterministic FakeRustEdgeGateway offline summary (<0.1s, zero cargo invocation)
    fake_metrics = FakeRustEdgeGateway.run_streaming_benchmark(n_windows=100)
    comparison = BenchmarkReportStateModel.build_edge_comparison_telemetry(
        rust_metrics=fake_metrics,
        spark_1w_sec=25.62,
        spark_3w_sec=11.49,
        total_windows=1116,
        spark_rss_mb=912.0,
    )
    assert comparison.throughput_ratio_rust_vs_spark1w > 1.0
    assert comparison.memory_reduction_factor > 5.0

    saved_json = BenchmarkReportStateModel.run_edge_comparison_and_save(
        project_root=PROJECT_ROOT, n_windows=12, output_dir=tmp_path / "edge_out"
    )
    assert saved_json.exists()
