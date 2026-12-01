"""Tier 3 Deep Domain Submodule: Canonical 4-State EEG Microstate (A-D) & Markov Dynamics."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class MicrostateTransitionProfile:
    """28-dimensional temporal cortical network switching vector over microstates A, B, C, D."""

    gev_total: float
    coverages_4: list[float]
    durations_ms_4: list[float]
    occurrences_hz_4: list[float]
    gevs_4: list[float]
    transitions_12: list[float]  # 4 states x 3 non-self outgoing transition probabilities
    feature_vector_28: list[float]


class MicrostateAnalyzer:
    """
    Polarity-invariant Global Field Power (GFP) microstate clustering (K=4 canonical A-D maps)
    and non-self Markov transition extraction (Tomescu et al., 2024).
    """

    @staticmethod
    def default_canonical_templates(n_channels: int = 61) -> np.ndarray:
        """Deterministic 4-topography orthogonalized reference basis when uncalibrated."""
        idx = np.linspace(0.0, 2.0 * np.pi, n_channels, endpoint=False)
        raw = np.vstack(
            [
                np.cos(idx),
                np.sin(idx),
                np.cos(2.0 * idx),
                np.sin(2.0 * idx),
            ]
        )
        raw -= np.mean(raw, axis=1, keepdims=True)
        norms = np.maximum(np.linalg.norm(raw, axis=1, keepdims=True), 1e-12)
        return (raw / norms).astype(np.float64)

    @staticmethod
    def compute_gfp_and_peaks(eeg_scalp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Computes Global Field Power GFP(t) and local maxima sample indices."""
        v = eeg_scalp - np.mean(eeg_scalp, axis=0, keepdims=True)
        gfp = np.sqrt(np.mean(v**2, axis=0))
        if gfp.size < 3:
            return gfp, np.arange(gfp.size, dtype=np.int64)
        peaks = np.where((gfp[1:-1] > gfp[:-2]) & (gfp[1:-1] >= gfp[2:]))[0] + 1
        if peaks.size == 0:
            peaks = np.arange(gfp.size, dtype=np.int64)
        return gfp, peaks

    @classmethod
    def fit_polarity_invariant_templates(
        cls,
        training_epochs: list[np.ndarray],
        n_states: int = 4,
        max_iter: int = 30,
        seed: int = 42,
    ) -> np.ndarray:
        """
        Fits K polarity-invariant microstate topographies strictly on GFP local maxima
        of training-fold recordings via modified k-means eigenvector updates.
        """
        peak_maps: list[np.ndarray] = []
        for ep in training_epochs:
            v = ep - np.mean(ep, axis=0, keepdims=True)
            _, peaks = cls.compute_gfp_and_peaks(v)
            selected = v[:, peaks]
            norms = np.linalg.norm(selected, axis=0, keepdims=True)
            valid = norms[0] > 1e-9
            if np.any(valid):
                peak_maps.append(selected[:, valid] / norms[:, valid])

        if not peak_maps:
            n_ch = training_epochs[0].shape[0] if training_epochs else 61
            return cls.default_canonical_templates(n_channels=n_ch)[:n_states]

        x_peaks = np.hstack(peak_maps)  # Shape: (C, N_peaks)
        n_ch, n_pts = x_peaks.shape
        rng = np.random.default_rng(seed)

        # Polarity-invariant k-means++ seeding using distance d^2 = 1 - (t^T x)^2
        templates = np.zeros((n_states, n_ch), dtype=np.float64)
        first_idx = int(rng.integers(0, n_pts))
        templates[0] = x_peaks[:, first_idx]
        for k in range(1, n_states):
            sim_sq = (templates[:k] @ x_peaks) ** 2
            min_dist = np.maximum(1.0 - np.max(sim_sq, axis=0), 0.0)
            prob_sum = float(np.sum(min_dist))
            if prob_sum > 1e-12:
                probs = min_dist / prob_sum
                choice = int(rng.choice(n_pts, p=probs))
            else:
                choice = int(rng.integers(0, n_pts))
            templates[k] = x_peaks[:, choice]

        for _ in range(max_iter):
            sim_sq = (templates @ x_peaks) ** 2  # Shape: (K, N_peaks)
            labels = np.argmax(sim_sq, axis=0)
            new_templates = templates.copy()
            for k in range(n_states):
                members = x_peaks[:, labels == k]
                if members.shape[1] == 0:
                    continue
                scatter = members @ members.T
                _, eigvecs = np.linalg.eigh(0.5 * (scatter + scatter.T))
                top_vec = eigvecs[:, -1]
                top_vec -= np.mean(top_vec)
                norm = float(np.linalg.norm(top_vec))
                if norm > 1e-12:
                    top_vec /= norm
                # Canonical sign anchor so orientation is deterministic
                anchor_idx = int(np.argmax(np.abs(top_vec)))
                if top_vec[anchor_idx] < 0:
                    top_vec = -top_vec
                new_templates[k] = top_vec

            if np.allclose(np.abs( np.sum(new_templates * templates, axis=1) ), 1.0, atol=1e-5):
                templates = new_templates
                break
            templates = new_templates

        return templates

    @staticmethod
    def assign_microstate_sequence(eeg_scalp: np.ndarray, templates: np.ndarray) -> np.ndarray:
        """Assigns each time sample to argmax_k (t_k^T v(t))^2 (strictly polarity-invariant)."""
        v = eeg_scalp - np.mean(eeg_scalp, axis=0, keepdims=True)
        sim_sq = (templates @ v) ** 2
        return np.argmax(sim_sq, axis=0).astype(np.int64)

    @classmethod
    def extract_window_microstate_profile(
        cls,
        eeg_scalp: np.ndarray,
        templates: np.ndarray | None = None,
        fs: float = 250.0,
    ) -> MicrostateTransitionProfile:
        """
        Computes 28 temporal microstate biomarkers:
          - 4 fractional time coverages
          - 4 mean segment durations (ms)
          - 4 segment occurrence rates (Hz)
          - 4 state Global Explained Variances (GEV_k)
          - 12 off-diagonal non-self Markov transition probabilities P_{i -> j} (j != i)
        """
        n_ch, n_samples = eeg_scalp.shape
        active_templates = (
            templates if templates is not None else cls.default_canonical_templates(n_ch)
        )
        n_states = active_templates.shape[0]

        v = eeg_scalp - np.mean(eeg_scalp, axis=0, keepdims=True)
        gfp = np.sqrt(np.mean(v**2, axis=0))
        gfp_sq = gfp**2
        gfp_sq_sum = float(np.sum(gfp_sq)) + 1e-12

        v_norm_sq = np.sum(v**2, axis=0) + 1e-12
        proj_sq = (active_templates @ v) ** 2  # Shape: (K, T)
        seq = np.argmax(proj_sq, axis=0)
        best_corr_sq = proj_sq[seq, np.arange(n_samples)] / v_norm_sq

        gev_total = float(np.sum(gfp_sq * best_corr_sq) / gfp_sq_sum)
        gevs_4 = [
            float(np.sum(gfp_sq[seq == k] * best_corr_sq[seq == k]) / gfp_sq_sum)
            for k in range(n_states)
        ]
        coverages_4 = [float(np.mean(seq == k)) for k in range(n_states)]

        # Run-length encode contiguous state segments
        change_pts = np.where(np.diff(seq) != 0)[0] + 1
        starts = np.concatenate(([0], change_pts))
        ends = np.concatenate((change_pts, [n_samples]))
        run_states = seq[starts]
        run_lengths = ends - starts

        duration_sec = max(n_samples / fs, 1e-6)
        durations_ms_4: list[float] = []
        occurrences_hz_4: list[float] = []
        for k in range(n_states):
            k_runs = run_lengths[run_states == k]
            if k_runs.size > 0:
                durations_ms_4.append(float(np.mean(k_runs) * 1000.0 / fs))
                occurrences_hz_4.append(float(k_runs.size / duration_sec))
            else:
                durations_ms_4.append(0.0)
                occurrences_hz_4.append(0.0)

        # Non-self Markov transition matrix among consecutive distinct segments
        counts = np.zeros((n_states, n_states), dtype=np.float64)
        for src, dst in zip(run_states[:-1], run_states[1:]):
            if src != dst:
                counts[int(src), int(dst)] += 1.0

        transitions_12: list[float] = []
        for i in range(n_states):
            row_total = float(np.sum(counts[i]))
            for j in range(n_states):
                if i == j:
                    continue
                transitions_12.append(float(counts[i, j] / row_total) if row_total > 0.0 else 0.0)

        vec_28 = [
            *coverages_4,
            *durations_ms_4,
            *occurrences_hz_4,
            *gevs_4,
            *transitions_12,
        ]
        return MicrostateTransitionProfile(
            gev_total=gev_total,
            coverages_4=coverages_4,
            durations_ms_4=durations_ms_4,
            occurrences_hz_4=occurrences_hz_4,
            gevs_4=gevs_4,
            transitions_12=transitions_12,
            feature_vector_28=vec_28,
        )
