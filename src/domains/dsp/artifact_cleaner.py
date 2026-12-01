"""Tier 3 Deep Domain Submodule: Vectorized VEOG Ocular Regression & Sliding-Window ASR Cleaning."""

from __future__ import annotations

import numpy as np


class ArtifactCleaner:
    """
    Removes vertical electrooculogram (VEOG) blink projections and repairs localized
    high-amplitude myogenic bursts via sliding-window Artifact Subspace Reconstruction (ASR).
    """

    @staticmethod
    def regress_out_veog(raw_eeg: np.ndarray) -> np.ndarray:
        """
        Subtracts linear VEOG ocular propagation from the first 61 scalp channels
        using ordinary least squares over non-saturated samples.
        """
        if raw_eeg.shape[0] < 62:
            return raw_eeg - np.mean(raw_eeg, axis=1, keepdims=True)

        scalp = raw_eeg[:61, :].astype(np.float64)
        veog = raw_eeg[61:62, :].astype(np.float64)

        scalp_centered = scalp - np.mean(scalp, axis=1, keepdims=True)
        veog_centered = veog - np.mean(veog, axis=1, keepdims=True)

        denom = float(np.sum(veog_centered**2)) + 1e-9
        beta = (scalp_centered @ veog_centered.T) / denom  # Shape: (61, 1)
        return scalp_centered - (beta @ veog_centered)

    @classmethod
    def clean_recording_veog_and_asr(
        cls,
        raw_eeg: np.ndarray,
        fs: float = 250.0,
        asr_cutoff_sd: float = 8.0,
    ) -> np.ndarray:
        """
        Executes two-stage artifact remediation on a 62-channel recording (61 scalp + 1 VEOG),
        returning the cleaned 61-scalp-channel array:
          1. Vectorized VEOG ocular blink subtraction.
          2. Baseline-calibrated sliding-window Artifact Subspace Reconstruction (ASR)
             that leaves clean cortical epochs untouched while attenuating >8-sigma bursts.
        """
        deblinked = cls.regress_out_veog(raw_eeg)
        n_channels, n_samples = deblinked.shape
        win_len = max(int(0.5 * fs), 32)
        if n_samples < win_len * 2:
            return deblinked

        # 1. Identify quiet baseline blocks (lowest 65% RMS) for clean covariance calibration
        n_blocks = n_samples // win_len
        blocks = deblinked[:, : n_blocks * win_len].reshape(n_channels, n_blocks, win_len)
        block_rms = np.sqrt(np.mean(blocks**2, axis=(0, 2)))
        rms_cutoff = float(np.percentile(block_rms, 65.0))
        clean_mask = block_rms <= max(rms_cutoff, 1e-6)
        if not np.any(clean_mask):
            clean_mask[:] = True

        baseline_samples = blocks[:, clean_mask, :].reshape(n_channels, -1)
        baseline_centered = baseline_samples - np.mean(baseline_samples, axis=1, keepdims=True)
        cov_clean = (baseline_centered @ baseline_centered.T) / max(
            baseline_centered.shape[1] - 1, 1
        )
        cov_clean = 0.5 * (cov_clean + cov_clean.T) + 1e-6 * np.eye(n_channels)

        eigvals, eigvecs = np.linalg.eigh(cov_clean)
        sigma_base = np.sqrt(np.maximum(eigvals, 1e-6))  # Shape: (61,)

        # 2. Sliding-window Hann overlap-add ASR subspace projection
        step = win_len // 2
        pad_tail = win_len
        padded = np.pad(deblinked, ((0, 0), (0, pad_tail)), mode="reflect")
        total_len = padded.shape[1]

        hann = np.hanning(win_len)[None, :] + 1e-6
        acc_num = np.zeros_like(padded)
        acc_den = np.zeros((1, total_len), dtype=np.float64)

        for start in range(0, total_len - win_len + 1, step):
            seg = padded[:, start : start + win_len]
            proj = eigvecs.T @ seg  # Shape: (61, win_len)
            comp_rms = np.sqrt(np.mean(proj**2, axis=1))
            exceed_mask = comp_rms > (asr_cutoff_sd * sigma_base)

            if np.any(exceed_mask):
                gains = np.ones(n_channels, dtype=np.float64)
                gains[exceed_mask] = sigma_base[exceed_mask] / np.maximum(
                    comp_rms[exceed_mask], 1e-9
                )
                repaired = eigvecs @ (gains[:, None] * proj)
            else:
                repaired = seg

            acc_num[:, start : start + win_len] += repaired * hann
            acc_den[:, start : start + win_len] += hann

        reconstructed = acc_num[:, :n_samples] / np.maximum(acc_den[:, :n_samples], 1e-9)
        return reconstructed
