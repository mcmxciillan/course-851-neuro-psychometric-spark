"""Pillar 8 Anchor Tests (Phase 3: US-10, US-11, US-12): Docker Spark Telemetry, Fold-Isolated Fréchet Mean & EEG Microstates."""

from __future__ import annotations

import json
from pathlib import Path
import urllib.request
import numpy as np
import pytest

from src.domains.guard import (
    ClusterExecutionConfig,
    ExperimentPolicyGuard,
    PolicyViolationError,
)
from src.domains.gateways import (
    ClusterStageTelemetry,
    FakeLemonDatasetGateway,
    LemonDatasetGateway,
    LocalSparkGateway,
    SparkClusterGateway,
)
from src.domains.dsp import (
    DspModule,
    MicrostateAnalyzer,
    MicrostateTransitionProfile,
)
from src.domains.riemannian import (
    FrechetMeanEstimator,
    FrechetTangentEstimator,
    RiemannianModule,
)
from src.domains.mllib import FeatureStoreRepository

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_us10_dockerfile_compose_rest_telemetry_and_auto_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """US-10 AC-1, AC-2, AC-3: Dockerfile.spark-edge, 2-core standalone guard, REST telemetry & local fallback."""
    dockerfile = PROJECT_ROOT / "Dockerfile.spark-edge"
    compose = PROJECT_ROOT / "docker-compose.yml"
    assert dockerfile.exists(), "Missing Dockerfile.spark-edge for multi-node Spark workers"
    df_text = dockerfile.read_text(encoding="utf-8")
    assert "apache/spark:3.5.3-python3" in df_text
    assert "scipy" in df_text and "pyarrow" in df_text
    assert "Dockerfile.spark-edge" in compose.read_text(encoding="utf-8")

    # AC-2: Standalone mode enforces <= 2 vCPUs and <= 2048 MB per simulated edge worker
    with pytest.raises(PolicyViolationError, match="Standalone edge worker ceiling"):
        ExperimentPolicyGuard.validate_standalone_worker_envelope(
            ClusterExecutionConfig(
                master_url="spark://spark-master:7077",
                worker_count=3,
                worker_cores=4,  # Exceeds 2-vCPU standalone container limit
                worker_memory_mb=2048,
                output_uri=str(tmp_path / "out"),
                subject_ids=("sub-032301",),
            )
        )

    # AC-1: Spark REST API /api/v1/applications/{appId}/stages telemetry aggregation
    mock_stages_payload = [
        {
            "stageId": 0,
            "status": "COMPLETE",
            "executorDeserializeTime": 42,
            "jvmGcTime": 18,
            "shuffleReadBytes": 0,
            "shuffleWriteBytes": 131072,
            "peakExecutionMemory": 16777216,
        },
        {
            "stageId": 1,
            "status": "COMPLETE",
            "executorDeserializeTime": 28,
            "jvmGcTime": 11,
            "shuffleReadBytes": 131072,
            "shuffleWriteBytes": 65536,
            "peakExecutionMemory": 33554432,
        },
    ]

    class _FakeHttpResponse:
        def __enter__(self) -> "_FakeHttpResponse":
            return self

        def __exit__(self, *args: object) -> None:
            pass

        def read(self) -> bytes:
            return json.dumps(mock_stages_payload).encode("utf-8")

    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **kw: _FakeHttpResponse())
    telemetry: ClusterStageTelemetry = SparkClusterGateway.collect_rest_stage_telemetry(
        rest_base_url="http://127.0.0.1:4040", app_id="app-20261117-0001"
    )
    assert telemetry.stages_completed == 2
    assert telemetry.executor_deserialize_ms == 70
    assert telemetry.jvm_gc_time_ms == 29
    assert telemetry.shuffle_read_bytes == 131072
    assert telemetry.shuffle_write_bytes == 196608
    assert telemetry.peak_executor_memory_bytes == 33554432

    # AC-3: Dual-mode auto fallback to LocalSparkGateway when spark-master:7077 is offline
    cfg_auto = ClusterExecutionConfig(
        master_url="spark://127.0.0.1:17077",  # Closed local port -> triggers clean fallback
        worker_count=2,
        worker_cores=2,
        worker_memory_mb=1024,
        output_uri=str(tmp_path / "spark_out"),
        subject_ids=("sub-032301",),
    )
    session, resolved_mode = SparkClusterGateway.connect(cfg_auto, mode="auto")
    assert resolved_mode == "local-fallback"
    assert session is not None


def test_us11_riemannian_congruence_invariance_and_pack_unpack_roundtrip() -> None:
    """US-11 AC-1 & AC-3: Congruence invariance d_R(A*S1*A^T, A*S2*A^T) == d_R(S1, S2) & upper-tri packing."""
    rng = np.random.default_rng(314)
    c = 12
    x1 = rng.normal(0, 2.0, size=(c, 200))
    x2 = rng.normal(0, 2.0, size=(c, 200))
    x2[:4, :] *= 2.5

    s1, _ = RiemannianModule.compute_ledoit_wolf_spd_covariance(x1)
    s2, _ = RiemannianModule.compute_ledoit_wolf_spd_covariance(x2)

    # Pack and unpack upper triangle losslessly
    packed = RiemannianModule.pack_spd_upper_triangle(s1)
    assert packed.shape == (c * (c + 1) // 2,)
    unpacked = RiemannianModule.unpack_spd_upper_triangle(packed, n_channels=c)
    assert np.allclose(s1, unpacked, atol=1e-12)

    # Random invertible congruence transform A
    a_mat = rng.normal(0, 1.0, size=(c, c)) + 2.5 * np.eye(c)
    s1_cong = a_mat @ s1 @ a_mat.T
    s2_cong = a_mat @ s2 @ a_mat.T

    d_orig = RiemannianModule.compute_affine_invariant_geodesic_distance(s1, s2)
    d_cong = RiemannianModule.compute_affine_invariant_geodesic_distance(s1_cong, s2_cong)
    assert d_orig > 0.1
    assert abs(d_orig - d_cong) < 1e-7, f"Congruence invariance violated: {d_orig} vs {d_cong}"


def test_us11_condition_partitioned_parquet_and_fold_isolated_frechet_mean(tmp_path: Path) -> None:
    """US-11 AC-1, AC-2, AC-3: Partitioned Parquet + treeAggregate Fréchet mean with 0.0 validation leakage."""
    spark = LocalSparkGateway.get_or_create_session()
    synth_dir = tmp_path / "bids_cohort"
    FakeLemonDatasetGateway.write_synthetic_bids_cache(
        synth_dir, n_subjects=6, duration_sec=8, seed=21
    )
    descriptors = LemonDatasetGateway.discover_verified_descriptors(synth_dir, max_subjects=6)

    # Fit templates on training subjects only (first 4 subjects)
    train_raw_epochs: list[np.ndarray] = []
    for d in descriptors[:4]:
        raw_eeg, _ = LemonDatasetGateway.stream_descriptor_waveforms(d)
        train_raw_epochs.append(raw_eeg[:61, :1000])
    ms_templates = MicrostateAnalyzer.fit_polarity_invariant_templates(train_raw_epochs, n_states=4)

    records_rdd = DspModule.distribute_descriptor_processing(
        spark.sparkContext, descriptors, num_partitions=3, microstate_templates=ms_templates
    )
    parquet_dir = tmp_path / "manifold_store.parquet"
    df_cached = FeatureStoreRepository.commit_condition_partitioned_manifold_parquet(
        spark, records_rdd, parquet_dir
    )
    assert df_cached.count() > 0
    assert (parquet_dir / "condition=eyes_closed").exists()
    assert (parquet_dir / "condition=eyes_open").exists()

    # Split strictly by subject_id: 4 train subjects vs 2 held-out validation subjects
    train_ids = [d.subject_id for d in descriptors[:4]]
    val_ids = [d.subject_id for d in descriptors[4:]]

    train_df_1 = df_cached.filter(df_cached.subject_id.isin(train_ids))
    val_df_1 = df_cached.filter(df_cached.subject_id.isin(val_ids))

    estimator = FrechetTangentEstimator(
        inputCol="spd_upper_vec", outputCol="frechet_tangent_vec", nChannels=61, maxIter=6
    )
    model_1 = estimator.fit(train_df_1)
    transformed_val = model_1.transform(val_df_1).collect()
    assert len(transformed_val) > 0
    assert len(transformed_val[0]["frechet_tangent_vec"]) == 1891

    # Adversarial check: corrupt held-out validation subjects' SPD matrices by 100x in a combined table,
    # re-filter train_ids, and verify Fréchet mean changes by exact 0.0!
    from pyspark.ml.linalg import Vectors
    from pyspark.sql import Row

    mutated_rows = []
    for row in df_cached.collect():
        r_dict = row.asDict()
        if r_dict["subject_id"] in val_ids:
            scaled = [float(v) * 100.0 for v in r_dict["spd_upper_vec"].toArray()]
            r_dict["spd_upper_vec"] = Vectors.dense(scaled)
        mutated_rows.append(Row(**r_dict))

    df_mutated_all = spark.createDataFrame(mutated_rows, schema=df_cached.schema)
    train_df_2 = df_mutated_all.filter(df_mutated_all.subject_id.isin(train_ids))
    model_2 = estimator.fit(train_df_2)

    max_diff = float(np.max(np.abs(model_1.frechet_mean_matrix - model_2.frechet_mean_matrix)))
    assert max_diff == 0.0, f"Validation fold leaked into Fréchet mean: max_diff={max_diff}"


def test_us12_microstate_polarity_invariance_and_markov_row_stochasticity() -> None:
    """US-12 AC-1, AC-2, AC-3: 4-state A-D GFP templates, polarity invariance, and row-stochastic transitions."""
    rng = np.random.default_rng(808)
    n_ch = 61
    n_samples = 1000  # 4 seconds @ 250 Hz

    # Construct 4 distinct ground-truth scalp topographies and switch among them every ~60 ms (15 samples)
    true_maps = rng.normal(0, 1.0, size=(4, n_ch))
    true_maps -= np.mean(true_maps, axis=1, keepdims=True)
    true_maps /= np.linalg.norm(true_maps, axis=1, keepdims=True)

    eeg = np.zeros((n_ch, n_samples), dtype=np.float64)
    t = np.arange(n_samples) / 250.0
    carrier = np.sin(2 * np.pi * 10.0 * t)  # Oscillates positive AND negative every 50 ms!
    for seg_idx, start in enumerate(range(0, n_samples, 15)):
        state = (seg_idx * 3 + 1) % 4
        end = min(start + 15, n_samples)
        eeg[:, start:end] = 15.0 * true_maps[state][:, None] * carrier[None, start:end]
    eeg += rng.normal(0, 1.2, size=eeg.shape)

    templates = MicrostateAnalyzer.fit_polarity_invariant_templates([eeg], n_states=4, seed=42)
    assert templates.shape == (4, n_ch)

    # AC-2: Sign-inverting the entire scalp voltage (-eeg) must yield the EXACT same microstate sequence
    seq_pos = MicrostateAnalyzer.assign_microstate_sequence(eeg, templates)
    seq_neg = MicrostateAnalyzer.assign_microstate_sequence(-eeg, templates)
    assert np.array_equal(seq_pos, seq_neg), "Polarity invariance violated on inverted scalp potential"

    # AC-1 & AC-3: 28-dim feature vector and row-stochastic non-self Markov transition rows
    profile: MicrostateTransitionProfile = MicrostateAnalyzer.extract_window_microstate_profile(
        eeg, templates, fs=250.0
    )
    assert len(profile.feature_vector_28) == 28
    assert 0.3 < profile.gev_total <= 1.0
    assert abs(sum(profile.coverages_4) - 1.0) < 1e-6

    # transitions_12 stores 4 states x 3 outgoing non-self probabilities -> each active row sums to 1.0
    trans_mat_4x3 = np.asarray(profile.transitions_12).reshape(4, 3)
    for s_idx in range(4):
        row_sum = float(np.sum(trans_mat_4x3[s_idx]))
        if row_sum > 0.0:
            assert abs(row_sum - 1.0) < 1e-6, f"Row {s_idx} outgoing transitions sum to {row_sum}"
