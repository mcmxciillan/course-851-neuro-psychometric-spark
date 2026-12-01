"""Public Barrel Facade for Tier 4 Anti-Corruption Gateways."""

from src.domains.gateways.lemon_gateway import (
    DatasetIngestionError,
    EegSessionDescriptor,
    FakeLemonDatasetGateway,
    IngestionManifestRecord,
    LEMON_61_SCALP_CHANNELS,
    LEMON_62_CHANNELS,
    LemonDatasetGateway,
    PsychometricProfile,
    StimulusBlockMarker,
    SubjectRecordingBundle,
)
from src.domains.gateways.rust_benchmark_gateway import (
    FakeRustEdgeGateway,
    RustEdgeBenchmarkGateway,
    RustParityFeatureOutput,
    RustStreamingBenchmarkMetrics,
)
from src.domains.gateways.spark_cluster_gateway import (
    ClusterStageTelemetry,
    LocalSparkGateway,
    SparkClusterGateway,
)

__all__ = [
    "ClusterStageTelemetry",
    "DatasetIngestionError",
    "EegSessionDescriptor",
    "FakeLemonDatasetGateway",
    "FakeRustEdgeGateway",
    "IngestionManifestRecord",
    "LEMON_61_SCALP_CHANNELS",
    "LEMON_62_CHANNELS",
    "LemonDatasetGateway",
    "LocalSparkGateway",
    "PsychometricProfile",
    "RustEdgeBenchmarkGateway",
    "RustParityFeatureOutput",
    "RustStreamingBenchmarkMetrics",
    "SparkClusterGateway",
    "StimulusBlockMarker",
    "SubjectRecordingBundle",
]
