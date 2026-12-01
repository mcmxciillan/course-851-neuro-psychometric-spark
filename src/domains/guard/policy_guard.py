"""Tier 2 Declarative Policy Guard: Dual-Context Ingest Allowlist vs. Air-Gapped Biometric Compute."""

from __future__ import annotations

from dataclasses import dataclass
from functools import wraps
import re
from typing import Any, Callable, TypeVar

BIDS_SUBJECT_PATTERN = re.compile(r"^sub-[0-9A-Za-z]{4,12}$")
FORBIDDEN_CLOUD_SCHEMES = ("s3://", "gs://", "az://", "abfs://", "http://", "https://", "ftp://")
READ_ONLY_INGEST_ALLOWLIST = (
    "https://s3.amazonaws.com/openneuro.org/",
    "https://fcp-indi.s3.amazonaws.com/",
    "ftp://ftp.gwdg.de/",
    "https://ftp.gwdg.de/",
)
MAX_EDGE_WORKER_MEMORY_MB = 2048
MAX_EDGE_WORKER_CORES = 4
MAX_STANDALONE_CONTAINER_CORES = 2
MAX_LEMON_COHORT_SUBJECTS = 216

F = TypeVar("F", bound=Callable[..., Any])


class PolicyViolationError(ValueError):
    """Raised when an experiment or ingest request violates sovereignty, privacy, or resource rules."""


@dataclass(frozen=True)
class ClusterExecutionConfig:
    """Declarative execution configuration for air-gapped Spark edge compute jobs."""

    master_url: str
    worker_count: int
    worker_cores: int
    worker_memory_mb: int
    output_uri: str
    subject_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class VerifiedExperimentContext:
    """Immutable proof token confirming air-gapped compute compliance prior to domain execution."""

    config: ClusterExecutionConfig
    is_airgapped: bool
    total_executor_cores: int


@dataclass(frozen=True)
class IngestRequestConfig:
    """Declarative configuration for inbound public OpenNeuro ds000221 dataset downloads."""

    source_urls: tuple[str, ...]
    http_method: str = "GET"
    max_subjects: int = 48
    local_cache_dir: str = "data/raw/lemon"


@dataclass(frozen=True)
class VerifiedIngestContext:
    """Immutable proof token confirming inbound public dataset download compliance."""

    config: IngestRequestConfig
    read_only_verified: bool
    max_subjects: int


class ExperimentPolicyGuard:
    """Fail-closed declarative policy guard separating inbound public ingest from air-gapped compute."""

    @staticmethod
    def validate_context(cfg: ClusterExecutionConfig) -> VerifiedExperimentContext:
        lower_uri = cfg.output_uri.lower().strip()
        if any(lower_uri.startswith(scheme) for scheme in FORBIDDEN_CLOUD_SCHEMES):
            raise PolicyViolationError(
                f"Biometric sovereignty violation: remote output URI '{cfg.output_uri}' is prohibited. "
                "All EEG telemetry must remain on local/air-gapped storage."
            )

        valid_masters = (
            "local",
            "spark://spark-master:",
            "spark://127.0.0.1:",
            "spark://localhost:",
            "spark://192.168.",
        )
        if not any(cfg.master_url.startswith(prefix) for prefix in valid_masters):
            raise PolicyViolationError(
                f"Biometric sovereignty violation: non-local Spark master '{cfg.master_url}'."
            )

        for sid in cfg.subject_ids:
            if not BIDS_SUBJECT_PATTERN.match(sid):
                raise PolicyViolationError(
                    f"Pseudonymization violation: subject identifier '{sid}' does not match BIDS 'sub-XXXXXX' format."
                )

        if cfg.worker_memory_mb > MAX_EDGE_WORKER_MEMORY_MB or cfg.worker_cores > MAX_EDGE_WORKER_CORES:
            raise PolicyViolationError(
                f"Edge resource ceiling violation: requested {cfg.worker_cores} cores / {cfg.worker_memory_mb} MB "
                f"exceeds simulated edge node limits ({MAX_EDGE_WORKER_CORES} cores / {MAX_EDGE_WORKER_MEMORY_MB} MB)."
            )

        if cfg.worker_count < 1 or cfg.worker_count > 8:
            raise PolicyViolationError(f"Invalid simulated worker count: {cfg.worker_count}")

        return VerifiedExperimentContext(
            config=cfg,
            is_airgapped=True,
            total_executor_cores=cfg.worker_count * cfg.worker_cores,
        )

    @classmethod
    def validate_standalone_worker_envelope(
        cls, cfg: ClusterExecutionConfig
    ) -> VerifiedExperimentContext:
        """Enforces strict 2-vCPU / 2048-MB simulated edge container ceilings for Standalone mode."""
        verified = cls.validate_context(cfg)
        if (
            cfg.worker_cores > MAX_STANDALONE_CONTAINER_CORES
            or cfg.worker_memory_mb > MAX_EDGE_WORKER_MEMORY_MB
        ):
            raise PolicyViolationError(
                f"Standalone edge worker ceiling violation: {cfg.worker_cores} vCPUs / "
                f"{cfg.worker_memory_mb} MB exceeds container limit "
                f"({MAX_STANDALONE_CONTAINER_CORES} vCPUs / {MAX_EDGE_WORKER_MEMORY_MB} MB)."
            )
        return verified

    @staticmethod
    def validate_ingest_request(cfg: IngestRequestConfig) -> VerifiedIngestContext:
        method = cfg.http_method.upper().strip()
        if method not in {"GET", "HEAD"}:
            raise PolicyViolationError(
                f"Read-only ingest violation: HTTP method '{cfg.http_method}' is forbidden during dataset download."
            )

        if not cfg.source_urls:
            raise PolicyViolationError("Ingest configuration must specify at least one allowlisted URL.")

        for url in cfg.source_urls:
            clean_url = url.strip()
            if not any(clean_url.startswith(prefix) for prefix in READ_ONLY_INGEST_ALLOWLIST):
                raise PolicyViolationError(
                    f"Ingest allowlist violation: URL '{url}' is not in read-only OpenNeuro/INDI/GWDG allowlist."
                )

        lower_cache = cfg.local_cache_dir.lower().strip()
        if any(lower_cache.startswith(scheme) for scheme in FORBIDDEN_CLOUD_SCHEMES):
            raise PolicyViolationError(
                f"Local cache violation: cache directory '{cfg.local_cache_dir}' must reside on local disk."
            )

        if cfg.max_subjects < 1 or cfg.max_subjects > MAX_LEMON_COHORT_SUBJECTS:
            raise PolicyViolationError(
                f"Cohort cap violation: max_subjects={cfg.max_subjects} outside valid range [1, {MAX_LEMON_COHORT_SUBJECTS}]."
            )

        return VerifiedIngestContext(
            config=cfg,
            read_only_verified=True,
            max_subjects=cfg.max_subjects,
        )


def require_airgapped_compute_context(fn: F) -> F:
    """Higher-order guard enforcing 100% air-gapped compute invariants prior to execution."""

    @wraps(fn)
    def _wrapper(*args: Any, **kwargs: Any) -> Any:
        cfg = next((a for a in args if isinstance(a, ClusterExecutionConfig)), kwargs.get("cfg"))
        if not isinstance(cfg, ClusterExecutionConfig):
            raise PolicyViolationError("Missing ClusterExecutionConfig for air-gapped compute guard.")
        ExperimentPolicyGuard.validate_context(cfg)
        return fn(*args, **kwargs)

    return _wrapper  # type: ignore[return-value]


def require_ingest_allowlist_context(fn: F) -> F:
    """Higher-order guard enforcing read-only OpenNeuro/INDI/GWDG allowlist prior to download."""

    @wraps(fn)
    def _wrapper(*args: Any, **kwargs: Any) -> Any:
        cfg = next((a for a in args if isinstance(a, IngestRequestConfig)), kwargs.get("cfg"))
        if not isinstance(cfg, IngestRequestConfig):
            raise PolicyViolationError("Missing IngestRequestConfig for inbound ingest allowlist guard.")
        ExperimentPolicyGuard.validate_ingest_request(cfg)
        return fn(*args, **kwargs)

    return _wrapper  # type: ignore[return-value]
