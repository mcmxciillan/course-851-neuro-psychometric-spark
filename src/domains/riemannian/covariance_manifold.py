"""Tier 3 Deep Domain Module: Regularized Riemannian SPD Covariance & Geodesic Manifold Operators."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy import linalg as sp_linalg

MIN_SPD_EIGENVALUE = 1e-5


@dataclass(frozen=True)
class TangentSpaceProjection:
    """Immutable result of projecting a C x C SPD covariance matrix onto tangent space."""

    tangent_vector: np.ndarray  # Shape: (C*(C+1)//2,)
    spd_upper_vector: np.ndarray  # Raw SPD upper triangle: Shape (C*(C+1)//2,)
    shrinkage_lambda: float
    min_eigenvalue: float
    trace_power: float


class RiemannianModule:
    """Encapsulates Ledoit-Wolf SPD shrinkage, geodesic distance, and Log-Euclidean projection."""

    @staticmethod
    def pack_spd_upper_triangle(cov: np.ndarray) -> np.ndarray:
        """Losslessly packs the upper triangle of a symmetric C x C matrix into C*(C+1)//2 floats."""
        iu = np.triu_indices(cov.shape[0])
        return cov[iu].astype(np.float64)

    @staticmethod
    def unpack_spd_upper_triangle(upper_vec: np.ndarray, n_channels: int) -> np.ndarray:
        """Reconstructs a symmetric C x C matrix from its packed upper-triangular vector."""
        mat = np.zeros((n_channels, n_channels), dtype=np.float64)
        iu = np.triu_indices(n_channels)
        mat[iu] = upper_vec
        mat = mat + mat.T - np.diag(np.diag(mat))
        return 0.5 * (mat + mat.T)

    @staticmethod
    def matrix_pow_sym(cov: np.ndarray, power: float) -> np.ndarray:
        eigvals, eigvecs = np.linalg.eigh(0.5 * (cov + cov.T))
        clamped = np.maximum(eigvals, MIN_SPD_EIGENVALUE)
        powered = (eigvecs * (clamped**power)) @ eigvecs.T
        return 0.5 * (powered + powered.T)

    @staticmethod
    def matrix_log_sym(cov: np.ndarray) -> np.ndarray:
        eigvals, eigvecs = np.linalg.eigh(0.5 * (cov + cov.T))
        clamped = np.maximum(eigvals, MIN_SPD_EIGENVALUE)
        logged = (eigvecs * np.log(clamped)) @ eigvecs.T
        return 0.5 * (logged + logged.T)

    @staticmethod
    def matrix_exp_sym(sym: np.ndarray) -> np.ndarray:
        eigvals, eigvecs = np.linalg.eigh(0.5 * (sym + sym.T))
        clamped = np.clip(eigvals, -30.0, 30.0)
        exped = (eigvecs * np.exp(clamped)) @ eigvecs.T
        return 0.5 * (exped + exped.T)

    @staticmethod
    def compute_affine_invariant_geodesic_distance(
        cov_a: np.ndarray, cov_b: np.ndarray
    ) -> float:
        """
        Computes exact affine-invariant Riemannian distance d_R(A, B) = ||log(A^-1/2 B A^-1/2)||_F
        via generalized symmetric eigenvalues for machine-precision congruence invariance.
        """
        sym_a = 0.5 * (cov_a + cov_a.T)
        sym_b = 0.5 * (cov_b + cov_b.T)
        gen_eigvals = sp_linalg.eigvalsh(sym_b, sym_a)
        safe_eigvals = np.maximum(gen_eigvals, 1e-15)
        return float(np.sqrt(np.sum(np.log(safe_eigvals) ** 2)))

    @classmethod
    def whiten_and_project_tangent(
        cls, cov: np.ndarray, ref_inv_sqrt: np.ndarray
    ) -> np.ndarray:
        """
        Whitens SPD covariance `cov` around reference `ref_inv_sqrt = P_bar^{-1/2}` and maps
        to isometric R^{C*(C+1)/2} tangent space with sqrt(2) off-diagonal weights.
        """
        whitened = ref_inv_sqrt @ cov @ ref_inv_sqrt.T
        log_cov = cls.matrix_log_sym(whitened)
        n_channels = cov.shape[0]
        iu = np.triu_indices(n_channels)
        weights = np.full(len(iu[0]), np.sqrt(2.0), dtype=np.float64)
        weights[iu[0] == iu[1]] = 1.0
        return (log_cov[iu] * weights).astype(np.float64)

    @staticmethod
    def compute_ledoit_wolf_spd_covariance(epoch: np.ndarray) -> tuple[np.ndarray, float]:
        """
        Computes a strictly Symmetric Positive-Definite (SPD) covariance matrix using
        analytical Ledoit-Wolf shrinkage toward a scaled identity target.
        """
        n_channels, n_samples = epoch.shape
        centered = epoch - np.mean(epoch, axis=1, keepdims=True)
        sample_cov = (centered @ centered.T) / max(n_samples - 1, 1)
        sample_cov = 0.5 * (sample_cov + sample_cov.T)

        trace_cov = float(np.trace(sample_cov))
        mu = trace_cov / n_channels if trace_cov > 1e-9 else 1.0

        off_diag_norm_sq = float(np.sum((sample_cov - np.diag(np.diag(sample_cov))) ** 2))
        total_norm_sq = float(np.sum((sample_cov - mu * np.eye(n_channels)) ** 2))
        if total_norm_sq <= 1e-12:
            shrinkage_lambda = 0.15
        else:
            raw_lambda = (off_diag_norm_sq / max(n_samples, 1)) / total_norm_sq
            shrinkage_lambda = float(np.clip(raw_lambda, 0.05, 0.95))

        shrunk_cov = (1.0 - shrinkage_lambda) * sample_cov + shrinkage_lambda * mu * np.eye(
            n_channels, dtype=np.float64
        )
        shrunk_cov = 0.5 * (shrunk_cov + shrunk_cov.T)
        return shrunk_cov, shrinkage_lambda

    @classmethod
    def project_to_tangent_space(cls, epoch: np.ndarray) -> TangentSpaceProjection:
        """
        Projects a C x W EEG window epoch onto the Log-Euclidean Riemannian tangent space
        at the identity reference, also returning packed raw SPD upper-triangle entries.
        """
        cov, shrinkage_lambda = cls.compute_ledoit_wolf_spd_covariance(epoch)
        n_channels = cov.shape[0]

        eigvals, eigvecs = np.linalg.eigh(cov)
        clamped_eigvals = np.maximum(eigvals, MIN_SPD_EIGENVALUE)
        min_eig = float(np.min(clamped_eigvals))
        spd_clean = 0.5 * (((eigvecs * clamped_eigvals) @ eigvecs.T) + ((eigvecs * clamped_eigvals) @ eigvecs.T).T)

        log_eigvals = np.log(clamped_eigvals)
        log_cov = (eigvecs * log_eigvals) @ eigvecs.T
        log_cov = 0.5 * (log_cov + log_cov.T)

        iu = np.triu_indices(n_channels)
        weights = np.full(len(iu[0]), np.sqrt(2.0), dtype=np.float64)
        weights[iu[0] == iu[1]] = 1.0

        tangent_vec = (log_cov[iu] * weights).astype(np.float64)
        spd_upper = cls.pack_spd_upper_triangle(spd_clean)
        return TangentSpaceProjection(
            tangent_vector=tangent_vec,
            spd_upper_vector=spd_upper,
            shrinkage_lambda=shrinkage_lambda,
            min_eigenvalue=min_eig,
            trace_power=float(np.trace(spd_clean)),
        )
