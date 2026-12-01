"""Tier 3 Deep Domain Module: Broadcast FIR Filtering, 1/f Aperiodic PSD & Distributed Extraction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Iterator
import numpy as np
from scipy import signal
from pyspark import SparkContext, RDD

from src.domains.dsp.artifact_cleaner import ArtifactCleaner
from src.domains.dsp.microstate_analyzer import MicrostateAnalyzer
from src.domains.gateways import (
    EegSessionDescriptor,
    LemonDatasetGateway,
    StimulusBlockMarker,
    SubjectRecordingBundle,
)
from src.domains.riemannian import RiemannianModule

ARTIFACT_AMPLITUDE_THRESHOLD_UV = 250.0
FREQUENCY_BANDS: tuple[tuple[str, float, float], ...] = (
    ("delta", 1.0, 4.0),
    ("theta", 4.0, 8.0),
    ("alpha", 8.0, 13.0),
    ("beta", 13.0, 30.0),
    ("gamma", 30.0, 45.0),
)


@dataclass(frozen=True)
class SpectralWindowBiomarkers:
    """Extracted total frequency-domain features for a single 2.0-second EEG epoch."""

    faa_index: float
    frontal_tbr: float
    band_powers_310: list[float]
    is_artifact_free: bool


@dataclass(frozen=True)
class AperiodicSpectralBiomarker:
    """
    Decomposes multichannel Welch PSD into broadband 1/f^chi background (offset b, exponent chi)
    and flattened periodic oscillatory band powers (Pacheco et al., 2024).
    """

    aperiodic_exponent: float
    aperiodic_offset: float
    faa_total: float
    faa_periodic: float
    frontal_tbr: float
    periodic_bands_305: list[float]  # n_scalp_channels (61) * 5 flattened periodic bands


@dataclass(frozen=True)
class DistributedWindowFeatureRow:
    """Complete feature row produced inside PySpark mapPartitions for Parquet persistence."""

    subject_id: str
    age_group: str
    window_idx: int
    condition: str
    neo_ffi_extraversion: float
    binary_label: int
    faa_index: float
    frontal_tbr: float
    shrinkage_lambda: float
    min_eigenvalue: float
    spectral_features: list[float]
    riemannian_features: list[float]
    fused_features: list[float]
    aperiodic_exponent: float = 0.0
    faa_periodic: float = 0.0
    spd_upper_features: list[float] = ()  # type: ignore[assignment]
    microstate_features: list[float] = ()  # type: ignore[assignment]
    label_tf: int = 0
    label_ns: int = 0
    bis_score: float = 0.0
    bas_score: float = 0.0


class DspModule:
    """
    Encapsulates broadcast digital filter design, Common Average Referencing (CAR),
    1/f aperiodic parameterization, Welch PSD integration, and PySpark mapPartitions execution.
    """

    @staticmethod
    def design_filter_sos_bundle(fs: float = 250.0) -> dict[str, np.ndarray]:
        """Designs 4th-order Butterworth bandpass (0.5-45 Hz) and 50 Hz IIR notch filters once."""
        nyq = 0.5 * fs
        bandpass_sos = signal.butter(4, [0.5 / nyq, 45.0 / nyq], btype="bandpass", output="sos")
        b_notch, a_notch = signal.iirnotch(50.0, Q=30.0, fs=fs)
        notch_sos = signal.tf2sos(b_notch, a_notch)
        return {"bandpass_sos": bandpass_sos, "notch_sos": notch_sos}

    @staticmethod
    def apply_car_and_zero_phase_filter(
        raw_eeg: np.ndarray, sos_bundle: dict[str, np.ndarray]
    ) -> np.ndarray:
        """Applies Common Average Reference (CAR), 50 Hz notch, and 0.5-45 Hz bandpass filter."""
        car_eeg = raw_eeg - np.mean(raw_eeg, axis=0, keepdims=True)
        notched = signal.sosfiltfilt(sos_bundle["notch_sos"], car_eeg, axis=1)
        filtered = signal.sosfiltfilt(sos_bundle["bandpass_sos"], notched, axis=1)
        return filtered

    @staticmethod
    def compute_window_spectral_features(
        epoch: np.ndarray, fs: float = 250.0
    ) -> SpectralWindowBiomarkers:
        """
        Computes Welch PSD across channels and 5 canonical bands,
        Frontal Alpha Asymmetry (FAA = ln P_alpha(F4) - ln P_alpha(F3)), and Frontal Theta/Beta Ratio.
        """
        max_abs = float(np.max(np.abs(epoch)))
        min_channel_std = float(np.min(np.std(epoch, axis=1)))
        is_clean = (max_abs <= ARTIFACT_AMPLITUDE_THRESHOLD_UV) and (min_channel_std > 1e-5)

        freqs, psd = signal.welch(epoch, fs=fs, nperseg=min(250, epoch.shape[1]), axis=1)
        df_freq = float(freqs[1] - freqs[0]) if len(freqs) > 1 else 1.0

        band_matrix = np.zeros((epoch.shape[0], len(FREQUENCY_BANDS)), dtype=np.float64)
        for b_idx, (_, f_low, f_high) in enumerate(FREQUENCY_BANDS):
            mask = (freqs >= f_low) & (freqs <= f_high)
            band_power = np.trapezoid(psd[:, mask], dx=df_freq, axis=1)
            band_matrix[:, b_idx] = np.maximum(band_power, 1e-12)

        p_alpha_f3 = float(band_matrix[3, 2])
        p_alpha_f4 = float(band_matrix[4, 2])
        faa_index = float(np.log(p_alpha_f4) - np.log(p_alpha_f3))

        frontal_theta = float(np.mean(band_matrix[2:5, 1]))
        frontal_beta = float(np.mean(band_matrix[2:5, 3]))
        frontal_tbr = float(frontal_theta / max(frontal_beta, 1e-12))

        band_powers = np.log10(band_matrix.ravel()).tolist()
        return SpectralWindowBiomarkers(
            faa_index=faa_index,
            frontal_tbr=frontal_tbr,
            band_powers_310=band_powers,
            is_artifact_free=is_clean,
        )

    @staticmethod
    def parameterize_aperiodic_spectrum(
        epoch: np.ndarray, fs: float = 250.0
    ) -> AperiodicSpectralBiomarker:
        """
        Fits channel-wise 1/f^chi background L_c(f) = b_c - chi_c * log10(f) over [2.0, 40.0] Hz
        (excluding the [7.5, 13.5] Hz alpha peak region to prevent narrowband bias) and extracts
        flattened periodic band powers plus aperiodic-adjusted Frontal Alpha Asymmetry.
        """
        nperseg = min(500, epoch.shape[1])
        freqs, psd = signal.welch(epoch, fs=fs, nperseg=nperseg, axis=1)
        df_freq = float(freqs[1] - freqs[0]) if len(freqs) > 1 else 1.0

        fit_mask = (freqs >= 2.0) & (freqs <= 40.0) & ~((freqs >= 7.5) & (freqs <= 13.5))
        log_f_fit = np.log10(freqs[fit_mask])
        log_p_fit = np.log10(np.maximum(psd[:, fit_mask], 1e-18))

        x_centered = log_f_fit - np.mean(log_f_fit)
        denom = float(np.sum(x_centered**2)) + 1e-12
        slopes = ((log_p_fit - np.mean(log_p_fit, axis=1, keepdims=True)) @ x_centered) / denom
        chi_per_ch = -slopes
        b_per_ch = np.mean(log_p_fit, axis=1) + chi_per_ch * float(np.mean(log_f_fit))

        safe_freqs = np.maximum(freqs, 0.5)
        aperiodic_log_psd = b_per_ch[:, None] - chi_per_ch[:, None] * np.log10(safe_freqs)[None, :]
        periodic_log_psd = np.log10(np.maximum(psd, 1e-18)) - aperiodic_log_psd
        periodic_ratio_linear = 10.0**periodic_log_psd

        n_ch = epoch.shape[0]
        periodic_bands = np.zeros((n_ch, len(FREQUENCY_BANDS)), dtype=np.float64)
        total_bands = np.zeros((n_ch, len(FREQUENCY_BANDS)), dtype=np.float64)

        for b_idx, (_, f_low, f_high) in enumerate(FREQUENCY_BANDS):
            mask = (freqs >= f_low) & (freqs <= f_high)
            total_bands[:, b_idx] = np.maximum(np.trapezoid(psd[:, mask], dx=df_freq, axis=1), 1e-12)
            periodic_bands[:, b_idx] = np.mean(periodic_log_psd[:, mask], axis=1)

        alpha_mask = (freqs >= 8.0) & (freqs <= 13.0)
        per_alpha_f3 = float(np.maximum(np.trapezoid(periodic_ratio_linear[3, alpha_mask], dx=df_freq), 1e-12))
        per_alpha_f4 = float(np.maximum(np.trapezoid(periodic_ratio_linear[4, alpha_mask], dx=df_freq), 1e-12))

        faa_total = float(np.log(total_bands[4, 2]) - np.log(total_bands[3, 2]))
        faa_periodic = float(np.log(per_alpha_f4) - np.log(per_alpha_f3))
        frontal_tbr = float(
            np.mean(total_bands[2:5, 1]) / max(float(np.mean(total_bands[2:5, 3])), 1e-12)
        )

        return AperiodicSpectralBiomarker(
            aperiodic_exponent=float(np.mean(chi_per_ch)),
            aperiodic_offset=float(np.mean(b_per_ch)),
            faa_total=faa_total,
            faa_periodic=faa_periodic,
            frontal_tbr=frontal_tbr,
            periodic_bands_305=periodic_bands[:61, :].ravel().tolist(),
        )

    @staticmethod
    def _resolve_epoch_condition(
        start_sample: int, end_sample: int, markers: list[StimulusBlockMarker]
    ) -> str:
        mid = (start_sample + end_sample) // 2
        for m in markers:
            if m.start_sample <= mid < m.end_sample:
                return m.condition
        return "eyes_closed"

    @classmethod
    def extract_rows_for_descriptor(
        cls,
        desc: EegSessionDescriptor,
        sos_bundle: dict[str, np.ndarray],
        fs_ref: float = 250.0,
        window_sec: float = 2.0,
        overlap_ratio: float = 0.5,
        microstate_templates: np.ndarray | None = None,
    ) -> Iterator[DistributedWindowFeatureRow]:
        """Pure worker-level generator extracting VEOG/ASR-cleaned 1/f + Microstate + SPD rows."""
        raw_eeg, markers = LemonDatasetGateway.stream_descriptor_waveforms(desc)
        s_fs = desc.sampling_rate_hz
        local_sos = (
            sos_bundle if abs(s_fs - fs_ref) < 1e-3 else cls.design_filter_sos_bundle(fs=s_fs)
        )

        cleaned_61 = ArtifactCleaner.clean_recording_veog_and_asr(raw_eeg, fs=s_fs)
        filtered = cls.apply_car_and_zero_phase_filter(cleaned_61, local_sos)

        win_samples = int(window_sec * s_fs)
        step_samples = max(int(win_samples * (1.0 - overlap_ratio)), 1)
        total_samples = filtered.shape[1]

        w_idx = 0
        for start in range(0, total_samples - win_samples + 1, step_samples):
            end = start + win_samples
            epoch = filtered[:, start:end]
            spec = cls.compute_window_spectral_features(epoch, fs=s_fs)
            if not spec.is_artifact_free:
                continue

            aper = cls.parameterize_aperiodic_spectrum(epoch, fs=s_fs)
            ms_prof = MicrostateAnalyzer.extract_window_microstate_profile(
                epoch, templates=microstate_templates, fs=s_fs
            )
            riem = RiemannianModule.project_to_tangent_space(epoch)
            cond = cls._resolve_epoch_condition(start, end, markers)

            spec_vec = [
                aper.faa_total,
                aper.faa_periodic,
                aper.aperiodic_exponent,
                aper.aperiodic_offset,
                aper.frontal_tbr,
                *aper.periodic_bands_305,
            ]
            riem_vec = riem.tangent_vector.tolist()
            spd_upper_vec = riem.spd_upper_vector.tolist()
            ms_vec = ms_prof.feature_vector_28

            yield DistributedWindowFeatureRow(
                subject_id=desc.subject_id,
                age_group=desc.age_group,
                window_idx=w_idx,
                condition=cond,
                neo_ffi_extraversion=desc.psychometrics.neo_ffi_extraversion,
                binary_label=desc.psychometrics.label_ei,
                faa_index=aper.faa_total,
                frontal_tbr=aper.frontal_tbr,
                shrinkage_lambda=riem.shrinkage_lambda,
                min_eigenvalue=riem.min_eigenvalue,
                spectral_features=spec_vec,
                riemannian_features=riem_vec,
                fused_features=spec_vec + ms_vec + riem_vec,
                aperiodic_exponent=aper.aperiodic_exponent,
                faa_periodic=aper.faa_periodic,
                spd_upper_features=spd_upper_vec,
                microstate_features=ms_vec,
                label_tf=desc.psychometrics.label_tf,
                label_ns=desc.psychometrics.label_ns,
                bis_score=desc.psychometrics.bis_score,
                bas_score=desc.psychometrics.bas_score,
            )
            w_idx += 1

    @classmethod
    def extract_rows_for_bundle(
        cls,
        bundle: SubjectRecordingBundle,
        sos_bundle: dict[str, np.ndarray],
        window_sec: float = 2.0,
        overlap_ratio: float = 0.5,
    ) -> Iterator[DistributedWindowFeatureRow]:
        """Pure worker-level generator for in-memory SubjectRecordingBundle cohorts."""
        s_fs = bundle.sampling_rate_hz
        filtered = cls.apply_car_and_zero_phase_filter(bundle.eeg_matrix, sos_bundle)
        win_samples = int(window_sec * s_fs)
        step_samples = max(int(win_samples * (1.0 - overlap_ratio)), 1)
        total_samples = filtered.shape[1]

        w_idx = 0
        for start in range(0, total_samples - win_samples + 1, step_samples):
            epoch = filtered[:, start : start + win_samples]
            spec = cls.compute_window_spectral_features(epoch, fs=s_fs)
            if not spec.is_artifact_free:
                continue

            riem = RiemannianModule.project_to_tangent_space(epoch)
            spec_vec = [spec.faa_index, spec.frontal_tbr, *spec.band_powers_310]
            riem_vec = riem.tangent_vector.tolist()
            cond = "eyes_closed" if (w_idx % 2 == 0) else "eyes_open"

            yield DistributedWindowFeatureRow(
                subject_id=bundle.subject_id,
                age_group=bundle.age_group,
                window_idx=w_idx,
                condition=cond,
                neo_ffi_extraversion=bundle.neo_ffi_extraversion,
                binary_label=bundle.binary_label,
                faa_index=spec.faa_index,
                frontal_tbr=spec.frontal_tbr,
                shrinkage_lambda=riem.shrinkage_lambda,
                min_eigenvalue=riem.min_eigenvalue,
                spectral_features=spec_vec,
                riemannian_features=riem_vec,
                fused_features=spec_vec + riem_vec,
            )
            w_idx += 1

    @classmethod
    def distribute_descriptor_processing(
        cls,
        sc: SparkContext,
        descriptors: list[EegSessionDescriptor],
        num_partitions: int = 6,
        window_sec: float = 2.0,
        overlap_ratio: float = 0.5,
        microstate_templates: np.ndarray | None = None,
    ) -> RDD[DistributedWindowFeatureRow]:
        """Distributes lazy EegSessionDescriptor streaming and DSP+Microstate+SPD extraction across Spark."""
        fs_ref = descriptors[0].sampling_rate_hz if descriptors else 250.0
        sos_bcast = sc.broadcast(cls.design_filter_sos_bundle(fs=fs_ref))
        ms_bcast = sc.broadcast(microstate_templates) if microstate_templates is not None else None

        def _partition_fn(
            partition_iter: Iterable[EegSessionDescriptor],
        ) -> Iterator[DistributedWindowFeatureRow]:
            sos = sos_bcast.value
            ms_tmpl = ms_bcast.value if ms_bcast is not None else None
            for desc in partition_iter:
                yield from cls.extract_rows_for_descriptor(
                    desc,
                    sos,
                    fs_ref=fs_ref,
                    window_sec=window_sec,
                    overlap_ratio=overlap_ratio,
                    microstate_templates=ms_tmpl,
                )

        return sc.parallelize(descriptors, numSlices=num_partitions).mapPartitions(_partition_fn)

    @classmethod
    def distribute_cohort_processing(
        cls,
        sc: SparkContext,
        cohort: list[SubjectRecordingBundle],
        num_partitions: int = 6,
        window_sec: float = 2.0,
        overlap_ratio: float = 0.5,
    ) -> RDD[DistributedWindowFeatureRow]:
        """Backward-compatible distributed extraction for in-memory SubjectRecordingBundle cohorts."""
        fs = cohort[0].sampling_rate_hz if cohort else 250.0
        sos_bcast = sc.broadcast(cls.design_filter_sos_bundle(fs=fs))

        def _partition_fn(
            partition_iter: Iterable[SubjectRecordingBundle],
        ) -> Iterator[DistributedWindowFeatureRow]:
            sos = sos_bcast.value
            for bundle in partition_iter:
                yield from cls.extract_rows_for_bundle(
                    bundle, sos, window_sec=window_sec, overlap_ratio=overlap_ratio
                )

        return sc.parallelize(cohort, numSlices=num_partitions).mapPartitions(_partition_fn)
