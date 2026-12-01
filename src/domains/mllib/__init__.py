"""Public Barrel Facade for Tier 3 Apache Parquet Feature Store & Spark MLlib Classification."""

from src.domains.mllib.classifier_pipeline import (
    AblationModalityResult,
    ContinuousTraitRegressionSummary,
    FEATURE_STORE_SCHEMA,
    FeatureStoreRepository,
    MANIFOLD_FEATURE_STORE_SCHEMA,
    MllibClassifierModule,
    ModelEvaluationSummary,
    NestedTraitEvaluationSummary,
    SubjectLeakageError,
)
from src.domains.mllib.permutation_stats import (
    PermutationStats,
    PermutationTestResult,
)

__all__ = [
    "AblationModalityResult",
    "ContinuousTraitRegressionSummary",
    "FEATURE_STORE_SCHEMA",
    "FeatureStoreRepository",
    "MANIFOLD_FEATURE_STORE_SCHEMA",
    "MllibClassifierModule",
    "ModelEvaluationSummary",
    "NestedTraitEvaluationSummary",
    "PermutationStats",
    "PermutationTestResult",
    "SubjectLeakageError",
]
