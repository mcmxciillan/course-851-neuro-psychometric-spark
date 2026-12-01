"""Pillar 8 Anchor Tests (Phase 2: US-08 & US-09): Dual Policy Guard, Real BIDS Streaming, VEOG/ASR & 1/f PSD."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import numpy as np
import pytest

from src.domains.guard import (
    ClusterExecutionConfig,
    ExperimentPolicyGuard,
    IngestRequestConfig,
    PolicyViolationError,
    require_airgapped_compute_context,
    require_ingest_allowlist_context,
)
from src.domains.gateways import (
    DatasetIngestionError,
    EegSessionDescriptor,
    LEMON_62_CHANNELS,
    LemonDatasetGateway,
    LocalSparkGateway,
)
from src.domains.dsp import (
    AperiodicSpectralBiomarker,
    ArtifactCleaner,
    DspModule,
)


def _write_brainvision_fixture(
    subj_dir: Path,
    subject_id: str,
    eeg_62ch_uv: np.ndarray,
    fs: float = 250.0,
    binary_format: str = "IEEE_FLOAT_32",
) -> Path:
    """Writes a compliant BrainVision (.vhdr, .vmrk, .eeg) 62-channel recording triplet."""
    subj_dir.mkdir(parents=True, exist_ok=True)
    eeg_file = f"{subject_id}.eeg"
    vmrk_file = f"{subject_id}.vmrk"
    vhdr_path = subj_dir / f"{subject_id}.vhdr"
    vmrk_path = subj_dir / vmrk_file
    eeg_path = subj_dir / eeg_file

    n_channels, n_samples = eeg_62ch_uv.shape
    assert n_channels == 62

    # Multiplexed samples: shape (n_samples, n_channels) in C order
    if binary_format == "INT_16":
        resolution_uv = 0.1
        interleaved = np.clip(np.round(eeg_62ch_uv.T / resolution_uv), -32767, 32767).astype("<i2")
    else:
        resolution_uv = 1.0
        interleaved = eeg_62ch_uv.T.astype("<f4")
    eeg_path.write_bytes(interleaved.tobytes())

    sampling_interval_us = int(round(1_000_000.0 / fs))
    ch_lines = [
        f"Ch{idx + 1}={ch_name},,{resolution_uv},µV"
        for idx, ch_name in enumerate(LEMON_62_CHANNELS)
    ]
    vhdr_text = "\n".join(
        [
            "Brain Vision Data Exchange Header File Version 1.0",
            "[Common Infos]",
            f"DataFile={eeg_file}",
            f"MarkerFile={vmrk_file}",
            "DataFormat=BINARY",
            "DataOrientation=MULTIPLEXED",
            f"NumberOfChannels={n_channels}",
            f"SamplingInterval={sampling_interval_us}",
            "[Binary Infos]",
            f"BinaryFormat={binary_format}",
            "[Channel Infos]",
            *ch_lines,
        ]
    )
    vhdr_path.write_text(vhdr_text, encoding="utf-8")

    half = n_samples // 2
    vmrk_text = "\n".join(
        [
            "Brain Vision Data Exchange Marker File, Version 1.0",
            "[Common Infos]",
            f"DataFile={eeg_file}",
            "[Marker Infos]",
            "Mk1=New Segment,,1,1,0",
            "Mk2=Stimulus,S210,1,1,0",
            f"Mk3=Stimulus,S200,{half + 1},1,0",
        ]
    )
    vmrk_path.write_text(vmrk_text, encoding="utf-8")
    return eeg_path


def test_dual_context_policy_guard_isolates_ingest_allowlist_from_airgapped_compute() -> None:
    """US-08 AC-2 & AC-3: Ingest allows read-only OpenNeuro/INDI/GWDG; Compute stays 100% air-gapped."""
    valid_ingest = IngestRequestConfig(
        source_urls=(
            "https://s3.amazonaws.com/openneuro.org/ds000221/participants.tsv",
            "https://fcp-indi.s3.amazonaws.com/data/Projects/INDI/MPI-LEMON/sub-032301.tar.gz",
            "ftp://ftp.gwdg.de/pub/misc/MPI-Leipzig_Mind-Brain-Body-LEMON/participants.tsv",
        ),
        http_method="GET",
        max_subjects=48,
        local_cache_dir="/tmp/lemon_cache",
    )
    ctx = ExperimentPolicyGuard.validate_ingest_request(valid_ingest)
    assert ctx.read_only_verified is True
    assert ctx.max_subjects == 48

    # Reject non-allowlisted domain
    with pytest.raises(PolicyViolationError, match="not in read-only OpenNeuro/INDI/GWDG allowlist"):
        ExperimentPolicyGuard.validate_ingest_request(
            IngestRequestConfig(
                source_urls=("https://attacker.example.org/ds000221.tar",),
                http_method="GET",
                max_subjects=10,
                local_cache_dir="/tmp/lemon_cache",
            )
        )

    # Reject write method (POST/PUT)
    with pytest.raises(PolicyViolationError, match="Read-only ingest violation"):
        ExperimentPolicyGuard.validate_ingest_request(
            IngestRequestConfig(
                source_urls=("https://s3.amazonaws.com/openneuro.org/ds000221/participants.tsv",),
                http_method="POST",
                max_subjects=10,
                local_cache_dir="/tmp/lemon_cache",
            )
        )

    # Test declarative decorators fail closed before executing wrapped body
    executed = {"ingest": False, "compute": False}

    @require_ingest_allowlist_context
    def _guarded_ingest(cfg: IngestRequestConfig) -> str:
        executed["ingest"] = True
        return "ok"

    @require_airgapped_compute_context
    def _guarded_compute(cfg: ClusterExecutionConfig) -> str:
        executed["compute"] = True
        return "ok"

    with pytest.raises(PolicyViolationError):
        _guarded_ingest(
            IngestRequestConfig(
                source_urls=("https://google.com/data",),
                http_method="GET",
                max_subjects=12,
                local_cache_dir="/tmp/cache",
            )
        )
    assert executed["ingest"] is False

    with pytest.raises(PolicyViolationError):
        _guarded_compute(
            ClusterExecutionConfig(
                master_url="local[2]",
                worker_count=1,
                worker_cores=2,
                worker_memory_mb=1024,
                output_uri="https://s3.amazonaws.com/openneuro.org/leak",
                subject_ids=("sub-032301",),
            )
        )
    assert executed["compute"] is False


def test_lemon_gateway_parses_brainvision_verifies_sha256_skips_incomplete_and_streams_lazily(
    tmp_path: Path,
) -> None:
    """US-08 AC-1 & AC-2: BrainVision binary parsing, SHA-256 check, audit manifest, zero silent fake fallback."""
    rng = np.random.default_rng(123)
    fs = 250.0
    n_samples = int(12 * fs)  # 12 seconds -> 6s S210 (EC) + 6s S200 (EO)

    raw_a = rng.normal(0, 8.0, size=(62, n_samples))
    raw_b = rng.normal(0, 8.0, size=(62, n_samples))

    eeg_a = _write_brainvision_fixture(tmp_path / "sub-032301", "sub-032301", raw_a, fs=fs, binary_format="IEEE_FLOAT_32")
    eeg_b = _write_brainvision_fixture(tmp_path / "sub-032302", "sub-032302", raw_b, fs=fs, binary_format="INT_16")
    # sub-032303 exists in participants.tsv with NEO-FFI, but is missing its EEG recording!
    (tmp_path / "sub-032303").mkdir(parents=True, exist_ok=True)

    # Write participants.tsv + psychometric tables (NEO_FFI.tsv & BISBAS.tsv)
    (tmp_path / "participants.tsv").write_text(
        "participant_id\tage\tgender\n"
        "sub-032301\t20-25\t1\n"
        "sub-032302\t60-65\t2\n"
        "sub-032303\t25-30\t1\n"
        "sub-032304\t65-70\t2\n",  # sub-032304 missing NEO-FFI score!
        encoding="utf-8",
    )
    (tmp_path / "NEO_FFI.tsv").write_text(
        "participant_id\tNEO_E\tNEO_A\tNEO_O\tNEO_C\tNEO_N\n"
        "sub-032301\t2.10\t2.30\t2.95\t2.60\t1.70\n"
        "sub-032302\t3.15\t3.10\t2.15\t2.80\t1.40\n"
        "sub-032303\t2.80\t2.70\t2.50\t2.70\t1.55\n",
        encoding="utf-8",
    )
    (tmp_path / "BISBAS.tsv").write_text(
        "participant_id\tBIS\tBAS_Total\n"
        "sub-032301\t21.0\t36.5\n"
        "sub-032302\t15.5\t43.0\n"
        "sub-032303\t18.0\t40.0\n",
        encoding="utf-8",
    )

    sha_a = hashlib.sha256(eeg_a.read_bytes()).hexdigest()
    sha_b = hashlib.sha256(eeg_b.read_bytes()).hexdigest()
    (tmp_path / "checksums.sha256").write_text(
        f"{sha_a}  sub-032301/sub-032301.eeg\n{sha_b}  sub-032302/sub-032302.eeg\n",
        encoding="utf-8",
    )

    descriptors = LemonDatasetGateway.discover_verified_descriptors(
        cache_dir=tmp_path,
        max_subjects=48,
        allow_synthetic_fallback=False,
    )
    assert len(descriptors) == 2
    assert [d.subject_id for d in descriptors] == ["sub-032301", "sub-032302"]
    assert descriptors[0].psychometrics.label_ei == 0
    assert descriptors[1].psychometrics.label_ei == 1
    assert descriptors[0].psychometrics.label_ns == 1  # Higher Openness (2.95 vs 2.15)
    assert descriptors[1].psychometrics.label_tf == 1  # Higher Agreeableness split

    # Verify lazy descriptor holds file paths, NOT a heavy numpy array on the driver
    assert isinstance(descriptors[0], EegSessionDescriptor)
    assert not hasattr(descriptors[0], "eeg_matrix")

    # Verify audit manifest recorded exact skip reasons for sub-032303 and sub-032304
    manifest_path = tmp_path / "ingestion_manifest.json"
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    by_id = {entry["subject_id"]: entry for entry in manifest["records"]}
    assert by_id["sub-032301"]["status"] == "verified"
    assert by_id["sub-032302"]["status"] == "verified"
    assert by_id["sub-032303"]["status"] == "skipped_incomplete"
    assert "eeg" in by_id["sub-032303"]["reason"].lower()
    assert by_id["sub-032304"]["status"] == "skipped_incomplete"
    assert "neo_ffi" in by_id["sub-032304"]["reason"].lower()

    # Stream waveform lazily on worker and verify microvolt accuracy & S210/S200 markers
    mat_a, markers_a = LemonDatasetGateway.stream_descriptor_waveforms(descriptors[0])
    assert mat_a.shape == (62, n_samples)
    assert np.allclose(mat_a, raw_a, atol=1e-4)
    conditions_found = {m.condition for m in markers_a}
    assert conditions_found == {"eyes_closed", "eyes_open"}

    mat_b, _ = LemonDatasetGateway.stream_descriptor_waveforms(descriptors[1])
    assert np.allclose(mat_b, raw_b, atol=0.15)  # INT_16 0.1 uV quantization resolution

    # Tamper with checksums.sha256 -> must fail closed with DatasetIngestionError
    (tmp_path / "checksums.sha256").write_text(
        f"{'0' * 64}  sub-032301/sub-032301.eeg\n", encoding="utf-8"
    )
    with pytest.raises(DatasetIngestionError, match="SHA-256 checksum mismatch"):
        LemonDatasetGateway.discover_verified_descriptors(
            cache_dir=tmp_path, max_subjects=48, allow_synthetic_fallback=False
        )

    # Empty directory with allow_synthetic_fallback=False -> must fail closed, never fake silently
    empty_dir = tmp_path / "empty_cache"
    empty_dir.mkdir()
    with pytest.raises(DatasetIngestionError, match="No verified LEMON subjects"):
        LemonDatasetGateway.discover_verified_descriptors(
            cache_dir=empty_dir, max_subjects=48, allow_synthetic_fallback=False
        )


def test_veog_ocular_regression_and_asr_burst_repair_attenuate_artifacts_and_preserve_windows() -> None:
    """US-09 AC-1 & AC-3: >20 dB blink attenuation on frontal channels and >85% window retention."""
    rng = np.random.default_rng(77)
    fs = 250.0
    duration_sec = 24
    n_samples = int(duration_sec * fs)
    t = np.arange(n_samples) / fs

    # Underlying clean 61-channel cortical signal (< 35 uV)
    cortical_61 = (
        6.0 * np.sin(2 * np.pi * 10.0 * t)[None, :]
        + rng.normal(0, 4.5, size=(61, n_samples))
    )

    # Periodic 380 uV eye-blink pulses on VEOG (channel index 61)
    veog = rng.normal(0, 2.0, size=n_samples)
    for blink_center in [2.5, 6.5, 10.5, 14.5, 18.5, 22.0]:
        veog += 380.0 * np.exp(-0.5 * ((t - blink_center) / 0.09) ** 2)

    raw_62 = np.vstack([cortical_61, veog[None, :]])
    # Project blinks strongly onto frontal poles Fp1 (0), Fp2 (1), Fz (2), F3 (3), F4 (4)
    blink_weights = np.zeros(61)
    blink_weights[[0, 1]] = 0.85
    blink_weights[[2, 3, 4]] = 0.45
    raw_62[:61, :] += blink_weights[:, None] * veog[None, :]

    # Also inject a localized 450 uV high-frequency muscle clench burst in 1.2s segment [8.0s..9.2s]
    burst_idx = slice(int(8.0 * fs), int(9.2 * fs))
    muscle_dir = rng.normal(0, 1.0, size=(61, 1))
    muscle_dir /= np.linalg.norm(muscle_dir)
    raw_62[:61, burst_idx] += muscle_dir @ (480.0 * np.sin(2 * np.pi * 36.0 * t[burst_idx])[None, :])

    # Measure pre-cleaning blink artifact error on Fp1 relative to ground-truth cortical_61[0]
    err_before = float(np.mean((raw_62[0, :] - cortical_61[0, :]) ** 2))

    cleaned_61 = ArtifactCleaner.clean_recording_veog_and_asr(raw_62, fs=fs)
    assert cleaned_61.shape == (61, n_samples)

    err_after_blink_regions = float(
        np.mean((cleaned_61[0, : int(7.5 * fs)] - cortical_61[0, : int(7.5 * fs)]) ** 2)
    )
    attenuation_db = 10.0 * np.log10(err_before / max(err_after_blink_regions, 1e-9))
    assert attenuation_db > 20.0, f"Expected >20 dB blink attenuation, got {attenuation_db:.2f} dB"

    # Verify >85% of 2.0s windows (50% overlap -> 23 windows) are retained after ASR + VEOG cleaning
    sos_bundle = DspModule.design_filter_sos_bundle(fs=fs)
    filtered = DspModule.apply_car_and_zero_phase_filter(cleaned_61, sos_bundle)
    win_samples = int(2.0 * fs)
    step = win_samples // 2
    flags = [
        DspModule.compute_window_spectral_features(filtered[:, s : s + win_samples], fs=fs).is_artifact_free
        for s in range(0, n_samples - win_samples + 1, step)
    ]
    retention_ratio = sum(flags) / len(flags)
    assert retention_ratio > 0.85, f"Expected >85% window retention, got {retention_ratio:.1%}"


def test_aperiodic_1_over_f_spectral_parameterization_recovers_exponent_and_periodic_faa() -> None:
    """US-09 AC-2 & AC-3: Fit L(f) = b - chi * log10(f) within +-0.05 and isolate periodic FAA."""
    rng = np.random.default_rng(2026)
    fs = 250.0
    n_samples = int(16.0 * fs)  # 16s stationary epoch for low-variance Welch estimate
    freqs_fft = np.fft.rfftfreq(n_samples, d=1.0 / fs)
    true_chi = 1.50

    # Synthesize 61 channels with exact power spectrum P(f) ~ 1 / f^1.50 (amplitude ~ 1 / f^(chi/2))
    amp_profile = np.zeros_like(freqs_fft)
    pos = freqs_fft > 0
    amp_profile[pos] = 25.0 / (freqs_fft[pos] ** (true_chi / 2.0))

    phases = rng.uniform(0, 2 * np.pi, size=(61, freqs_fft.size))
    spectrum = amp_profile[None, :] * np.exp(1j * phases)
    epoch_61 = np.fft.irfft(spectrum, n=n_samples, axis=1)

    # Inject periodic 10 Hz alpha peak: stronger on F4 (idx 4) than F3 (idx 3)
    t = np.arange(n_samples) / fs
    epoch_61[3, :] += 2.5 * np.sin(2 * np.pi * 10.0 * t)
    epoch_61[4, :] += 9.5 * np.sin(2 * np.pi * 10.0 * t)

    biomarker: AperiodicSpectralBiomarker = DspModule.parameterize_aperiodic_spectrum(
        epoch_61, fs=fs
    )
    assert abs(biomarker.aperiodic_exponent - true_chi) < 0.05, (
        f"Expected chi ~= {true_chi}, got {biomarker.aperiodic_exponent:.4f}"
    )
    assert biomarker.faa_periodic > 0.8
    assert len(biomarker.periodic_bands_305) == 305


def test_distributed_lazy_descriptor_spark_processing_end_to_end(tmp_path: Path) -> None:
    """US-08 + US-09 Integration: Spark workers lazily stream BrainVision descriptors with VEOG/ASR & 1/f PSD."""
    rng = np.random.default_rng(55)
    fs = 250.0
    n_samples = int(10 * fs)

    for idx, sid in enumerate(["sub-032310", "sub-032311"]):
        eeg = rng.normal(0, 9.0, size=(62, n_samples))
        _write_brainvision_fixture(tmp_path / sid, sid, eeg, fs=fs)

    (tmp_path / "participants.tsv").write_text(
        "participant_id\tage\n"
        "sub-032310\t20-25\n"
        "sub-032311\t60-65\n",
        encoding="utf-8",
    )
    (tmp_path / "NEO_FFI.tsv").write_text(
        "participant_id\tNEO_E\tNEO_A\tNEO_O\tNEO_C\tNEO_N\n"
        "sub-032310\t2.05\t2.40\t2.80\t2.50\t1.80\n"
        "sub-032311\t3.20\t2.90\t2.20\t2.90\t1.30\n",
        encoding="utf-8",
    )

    descriptors = LemonDatasetGateway.discover_verified_descriptors(
        cache_dir=tmp_path, max_subjects=10, allow_synthetic_fallback=False
    )
    # Direct driver-side generator check for deterministic coverage + distributed Spark check
    sos_bundle = DspModule.design_filter_sos_bundle(fs=fs)
    direct_rows = list(DspModule.extract_rows_for_descriptor(descriptors[0], sos_bundle, fs_ref=fs))
    assert len(direct_rows) > 0

    spark = LocalSparkGateway.get_or_create_session()
    rows = DspModule.distribute_descriptor_processing(
        spark.sparkContext, descriptors, num_partitions=2
    ).collect()

    assert len(rows) > 0
    conditions = {r.condition for r in rows}
    assert conditions == {"eyes_closed", "eyes_open"}
    for row in rows:
        # 61 scalp channels -> 61*62/2 = 1891 Riemannian SPD features
        assert len(row.riemannian_features) == 1891
        assert row.min_eigenvalue >= 1e-5


def test_eeglab_fdt_streaming_synthetic_fallback_and_network_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Covers explicit synthetic fallback flag, EEGLAB .set/.fdt binary reader, and network error handling."""
    import urllib.error
    import urllib.request
    from src.domains.gateways import FakeLemonDatasetGateway, SparkClusterGateway

    # 1. Explicit allow_synthetic_fallback=True materializes synthetic BIDS fixtures cleanly
    fallback_dir = tmp_path / "fallback_test"
    fallback_descs = LemonDatasetGateway.discover_verified_descriptors(
        cache_dir=fallback_dir, max_subjects=4, allow_synthetic_fallback=True
    )
    assert len(fallback_descs) == 4

    # 2. Backward-compatible load_or_fetch_cohort with existing participants.tsv
    synth_cache = fallback_dir / "_synthetic_fallback"
    compat_bundles = LemonDatasetGateway.load_or_fetch_cohort(
        cache_dir=synth_cache, n_subjects=4, duration_sec=6
    )
    assert len(compat_bundles) == 4
    sos = DspModule.design_filter_sos_bundle(fs=250.0)
    bundle_rows = list(DspModule.extract_rows_for_bundle(compat_bundles[0], sos))
    assert len(bundle_rows) > 0

    # 3. EEGLAB .set / .fdt binary float32 reader
    eeglab_dir = tmp_path / "eeglab_cache"
    subj_dir = eeglab_dir / "sub-032401"
    subj_dir.mkdir(parents=True)
    raw_fdt = np.random.default_rng(9).normal(0, 5.0, size=(62, 1000)).astype("<f4")
    (subj_dir / "sub-032401.set").write_text("EEGLAB header stub\n", encoding="utf-8")
    (subj_dir / "sub-032401.fdt").write_bytes(raw_fdt.tobytes())
    (eeglab_dir / "participants.tsv").write_text("participant_id\tage\nsub-032401\t25-30\n", encoding="utf-8")
    (eeglab_dir / "NEO_FFI.tsv").write_text("participant_id\tNEO_E\nsub-032401\t2.75\n", encoding="utf-8")

    eeglab_descs = LemonDatasetGateway.discover_verified_descriptors(eeglab_dir, max_subjects=4)
    assert len(eeglab_descs) == 1
    assert eeglab_descs[0].format_type == "eeglab"
    fdt_mat, fdt_markers = LemonDatasetGateway.stream_descriptor_waveforms(eeglab_descs[0])
    assert fdt_mat.shape == (62, 1000)
    assert len(fdt_markers) == 2

    # 4. Fail-closed network error envelope in fetch_remote_cohort_to_cache
    def _raise_url_error(*_args: object, **_kwargs: object) -> object:
        raise urllib.error.URLError("simulated connection timeout")

    monkeypatch.setattr(urllib.request, "urlopen", _raise_url_error)
    with pytest.raises(DatasetIngestionError, match="Fail-closed network error"):
        LemonDatasetGateway.fetch_remote_cohort_to_cache(
            IngestRequestConfig(
                source_urls=("https://s3.amazonaws.com/openneuro.org/ds000221/participants.tsv",),
                http_method="GET",
                max_subjects=4,
                local_cache_dir=str(tmp_path / "net_err"),
            )
        )

    # 5. Verified SparkClusterGateway session creation
    verified_spark = SparkClusterGateway.create_verified_session(
        ClusterExecutionConfig(
            master_url="local[2]",
            worker_count=1,
            worker_cores=2,
            worker_memory_mb=1024,
            output_uri=str(tmp_path / "out"),
            subject_ids=("sub-032401",),
        )
    )
    assert verified_spark is not None
