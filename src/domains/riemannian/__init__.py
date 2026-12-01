"""Public Barrel Facade for Tier 3 Riemannian Covariance Manifold & Fréchet Alignment Module."""

from src.domains.riemannian.covariance_manifold import (
    RiemannianModule,
    TangentSpaceProjection,
)
from src.domains.riemannian.frechet_transformer import (
    FrechetMeanEstimator,
    FrechetTangentEstimator,
    FrechetTangentModel,
)

__all__ = [
    "FrechetMeanEstimator",
    "FrechetTangentEstimator",
    "FrechetTangentModel",
    "RiemannianModule",
    "TangentSpaceProjection",
]
