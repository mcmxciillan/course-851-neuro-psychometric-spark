"""Pillar 8 Anchor Tests: Domain Invariants, SPD Manifold Positivity, and Leakage-Free CV."""

from __future__ import annotations

import numpy as np
import pytest

from src.domains.guard import (
    ClusterExecutionConfig,
    ExperimentPolicyGuard,
    PolicyViolationError,
)
from src.domains.gateways import (
    FakeLemonDatasetGateway,
    LocalSparkGateway,
)
from src.domains.dsp import DspModule
from src.domains.riemannian import RiemannianModule
from src.domains.mllib import (
    FeatureStoreRepository,
    MllibClassifierModule,
    SubjectLeakageError,
)


def test_policy_guard_enforces_biometric_sovereignty_and_edge_limits() -> None:
    """Pillar 4: Guard must reject external cloud endpoints, PII IDs, and oversized memory."""
    valid_cfg = ClusterExecutionConfig(
        master_url="spark://spark-master:7077",
        worker_count=3,
        worker_cores=2,
        worker_memory_mb=2048,
        output_uri="file:///workspace/artifacts/parquet",
        subject_ids=("sub-032301", "sub-032302"),
    )
    verified = ExperimentPolicyGuard.validate_context(valid_cfg)
    assert verified.is_airgapped is True

    # 1. Reject external cloud egress
    cloud_cfg = ClusterExecutionConfig(
        master_url="spark://spark-master:7077",
        worker_count=2,
        worker_cores=2,
        worker_memory_mb=1024,
        output_uri="s3://public-cloud-bucket/eeg-raw",
        subject_ids=("sub-032301",),
    )
    with pytest.raises(PolicyViolationError, match="Biometric sovereignty violation"):
        ExperimentPolicyGuard.validate_context(cloud_cfg)

    # 2. Reject un-anonymized subject IDs
    pii_cfg = ClusterExecutionConfig(
        master_url="local[2]",
        worker_count=1,
        worker_cores=2,
        worker_memory_mb=1024,
        output_uri="/tmp/parquet",
        subject_ids=("John_Doe_SSN_123",),
    )
    with pytest.raises(PolicyViolationError, match="Pseudonymization violation"):
        ExperimentPolicyGuard.validate_context(pii_cfg)

    # 3. Reject simulated edge worker memory ceiling violation (> 2048 MB)
    mem_cfg = ClusterExecutionConfig(
        master_url="local[2]",
        worker_count=2,
        worker_cores=2,
        worker_memory_mb=8192,
        output_uri="/tmp/parquet",
        subject_ids=("sub-032301",),
    )
    with pytest.raises(PolicyViolationError, match="Edge resource ceiling violation"):
        ExperimentPolicyGuard.validate_context(mem_cfg)


def test_fake_lemon_gateway_median_split_and_biomarker_ground_truth() -> None:
    """Pillar 1 & 3: Median split produces balanced Introvert/Extravert classes."""
    cohort = FakeLemonDatasetGateway.generate_cohort(n_subjects=12, duration_sec=8, seed=42)
    assert len(cohort) == 12
    labels = [s.binary_label for s in cohort]
    assert labels.count(0) == 6
    assert labels.count(1) == 6
    for subj in cohort:
        assert subj.subject_id.startswith("sub-032")
        assert subj.eeg_matrix.shape == (62, 8 * 250)


def test_dsp_module_recovers_faa_and_rejects_artifact_spikes() -> None:
    """Pillar 2 & 3: DspModule accurately computes FAA = ln(P_a(F4)) - ln(P_a(F3)) and gates artifacts."""
    fs = 250.0
    t = np.arange(0, 2.0, 1.0 / fs)  # 500 samples
    epoch = np.random.default_rng(7).normal(0, 1.5, size=(62, t.size))

    # Channel indices: F3 = index 3, F4 = index 4
    # Inject strong 10 Hz alpha on F4 (amplitude 12 uV) vs weaker 10 Hz alpha on F3 (amplitude 4 uV)
    epoch[3, :] += 4.0 * np.sin(2 * np.pi * 10.0 * t)
    epoch[4, :] += 12.0 * np.sin(2 * np.pi * 10.0 * t)

    spectral = DspModule.compute_window_spectral_features(epoch, fs=fs)
    expected_faa = np.log(12.0**2) - np.log(4.0**2)  # ln(9) ~= 2.197
    assert spectral.faa_index > 1.5
    assert abs(spectral.faa_index - expected_faa) < 0.25
    assert len(spectral.band_powers_310) == 310
    assert spectral.is_artifact_free is True

    # Inject a 400 uV ocular blink artifact spike -> must be flagged
    corrupted = epoch.copy()
    corrupted[0, 100] = 420.0
    flagged = DspModule.compute_window_spectral_features(corrupted, fs=fs)
    assert flagged.is_artifact_free is False


def test_riemannian_spd_positivity_invariant_on_rank_deficient_windows() -> None:
    """Pillar 2 Invariant I-2: Ledoit-Wolf shrinkage guarantees strictly positive eigenvalues."""
    rng = np.random.default_rng(99)
    # Create a severely rank-deficient 62x500 window (rank = 3 instead of 62)
    latent = rng.normal(0, 5.0, size=(3, 500))
    mixing = rng.normal(0, 1.0, size=(62, 3))
    rank_deficient_epoch = mixing @ latent

    proj = RiemannianModule.project_to_tangent_space(rank_deficient_epoch)
    assert proj.min_eigenvalue >= 1e-6
    assert proj.shrinkage_lambda > 0.0
    assert proj.tangent_vector.shape == (1953,)
    assert np.all(np.isfinite(proj.tangent_vector))


def test_spark_end_to_end_parquet_and_leakage_free_subject_wise_cv(tmp_path) -> None:
    """Pillar 2 Invariant I-1 & Pillar 7: Distributed pipeline runs with zero subject overlap."""
    spark = LocalSparkGateway.get_or_create_session()
    cohort = FakeLemonDatasetGateway.generate_cohort(n_subjects=10, duration_sec=10, seed=101)

    records_rdd = DspModule.distribute_cohort_processing(
        spark.sparkContext, cohort, num_partitions=4
    )
    parquet_dir = tmp_path / "features.parquet"
    df = FeatureStoreRepository.commit_and_cache_parquet(spark, records_rdd, parquet_dir)

    assert df.count() > 0

    # Verify Subject-Wise CV enforces disjoint subject sets across all folds
    cv_results = MllibClassifierModule.evaluate_subject_wise_cv(
        spark, df, n_folds=5, pca_k=12
    )
    assert len(cv_results) >= 3
    for summary in cv_results:
        assert 0.50 <= summary.mean_roc_auc <= 1.0
        assert summary.zero_subject_leakage_verified is True

    # Verify explicit leakage detector catches overlapping subjects
    with pytest.raises(SubjectLeakageError):
        MllibClassifierModule.assert_disjoint_subjects(
            train_subjects={"sub-032301", "sub-032302"},
            val_subjects={"sub-032302", "sub-032303"},
        )
