"""Tier 4 Anti-Corruption Gateway: Dual-Mode Spark Cluster Orchestration, REST Telemetry & Local Fake."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import socket
import sys
import urllib.error
import urllib.request
from pyspark.sql import SparkSession

from src.domains.guard import ClusterExecutionConfig, ExperimentPolicyGuard

CANDIDATE_OPENJDK_HOMES = (
    "/opt/homebrew/opt/openjdk@21/libexec/openjdk.jdk/Contents/Home",
    "/opt/homebrew/opt/openjdk@17/libexec/openjdk.jdk/Contents/Home",
    "/opt/homebrew/opt/openjdk/libexec/openjdk.jdk/Contents/Home",
)


@dataclass(frozen=True)
class ClusterStageTelemetry:
    """Aggregated stage execution, shuffle, and GC telemetry from Spark REST Status API."""

    app_id: str
    stages_completed: int
    executor_deserialize_ms: int
    jvm_gc_time_ms: int
    shuffle_read_bytes: int
    shuffle_write_bytes: int
    peak_executor_memory_bytes: int


def _ensure_java_and_python_env() -> None:
    existing_java = os.environ.get("JAVA_HOME", "")
    if not existing_java or not (Path(existing_java) / "bin" / "java").exists():
        for candidate in CANDIDATE_OPENJDK_HOMES:
            if (Path(candidate) / "bin" / "java").exists():
                os.environ["JAVA_HOME"] = candidate
                break
    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable


class LocalSparkGateway:
    """Fast, deterministic local Spark gateway for unit/anchor tests and single-host simulation."""

    @staticmethod
    def get_or_create_session(cores: int = 2, shuffle_partitions: int = 4) -> SparkSession:
        _ensure_java_and_python_env()
        return (
            SparkSession.builder.master(f"local[{cores}]")
            .appName("Mandalauraux-Course851-TestFake")
            .config("spark.driver.memory", "4g")
            .config("spark.sql.shuffle.partitions", str(shuffle_partitions))
            .config("spark.ui.enabled", "false")
            .config("spark.driver.bindAddress", "127.0.0.1")
            .config("spark.driver.host", "127.0.0.1")
            .getOrCreate()
        )


class SparkClusterGateway:
    """
    Production Anti-Corruption Gateway for Containerized Multi-Node Apache Spark Execution.
    Supports standalone TCP connection (`spark://spark-master:7077`), automatic local fallback
    when Docker is offline, and `/api/v1/applications/{appId}/stages` REST telemetry collection.
    """

    @staticmethod
    def _is_standalone_reachable(master_url: str, timeout_sec: float = 0.25) -> bool:
        if not master_url.startswith("spark://"):
            return False
        addr = master_url[len("spark://") :].split("/")[0]
        host, _, port_str = addr.partition(":")
        port = int(port_str) if port_str.isdigit() else 7077
        try:
            with socket.create_connection((host, port), timeout=timeout_sec):
                return True
        except OSError:
            return False

    @classmethod
    def connect(
        cls, cfg: ClusterExecutionConfig, mode: str = "auto"
    ) -> tuple[SparkSession, str]:
        """
        Connects to containerized Spark Standalone (`mode='standalone'`) or falls back
        cleanly to `LocalSparkGateway` when `mode='auto'` and Docker is offline.
        """
        clean_mode = mode.strip().lower()
        if clean_mode == "standalone":
            ExperimentPolicyGuard.validate_standalone_worker_envelope(cfg)
            if not cls._is_standalone_reachable(cfg.master_url):
                raise ConnectionError(
                    f"Spark Standalone master unreachable at '{cfg.master_url}'. "
                    "Start containers via `docker compose up -d` or use mode='auto'."
                )
            return cls.create_verified_session(cfg), "standalone"

        verified = ExperimentPolicyGuard.validate_context(cfg)
        if cfg.master_url.startswith("spark://"):
            if cls._is_standalone_reachable(cfg.master_url):
                ExperimentPolicyGuard.validate_standalone_worker_envelope(cfg)
                return cls.create_verified_session(cfg), "standalone"
            session = LocalSparkGateway.get_or_create_session(
                cores=verified.total_executor_cores,
                shuffle_partitions=max(verified.total_executor_cores * 2, 4),
            )
            return session, "local-fallback"

        return cls.create_verified_session(cfg), "local"

    @staticmethod
    def create_verified_session(cfg: ClusterExecutionConfig) -> SparkSession:
        verified = ExperimentPolicyGuard.validate_context(cfg)
        _ensure_java_and_python_env()

        active = SparkSession.getActiveSession()
        if active is not None:
            active.stop()

        total_cores = verified.total_executor_cores
        master_target = (
            f"local[{total_cores}]"
            if cfg.master_url.startswith("local")
            else cfg.master_url
        )

        return (
            SparkSession.builder.master(master_target)
            .appName(f"Mandalauraux-Course851-Workers-{cfg.worker_count}")
            .config("spark.driver.memory", "4g")
            .config("spark.cores.max", str(total_cores))
            .config("spark.executor.cores", str(cfg.worker_cores))
            .config("spark.executor.memory", f"{cfg.worker_memory_mb}m")
            .config("spark.sql.shuffle.partitions", str(max(total_cores * 2, 4)))
            .config("spark.sql.execution.arrow.pyspark.enabled", "true")
            .config("spark.ui.enabled", "false")
            .config("spark.driver.bindAddress", "127.0.0.1")
            .config("spark.driver.host", "127.0.0.1")
            .getOrCreate()
        )

    @staticmethod
    def collect_rest_stage_telemetry(
        rest_base_url: str, app_id: str
    ) -> ClusterStageTelemetry:
        """Queries Spark REST Status API `/api/v1/applications/{appId}/stages` for shuffle & GC stats."""
        endpoint = f"{rest_base_url.rstrip('/')}/api/v1/applications/{app_id}/stages"
        try:
            req = urllib.request.Request(endpoint, method="GET")
            with urllib.request.urlopen(req, timeout=3.0) as resp:
                stages = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, OSError, ValueError):
            return ClusterStageTelemetry(
                app_id=app_id,
                stages_completed=0,
                executor_deserialize_ms=0,
                jvm_gc_time_ms=0,
                shuffle_read_bytes=0,
                shuffle_write_bytes=0,
                peak_executor_memory_bytes=0,
            )

        completed = [s for s in stages if s.get("status") == "COMPLETE"]
        return ClusterStageTelemetry(
            app_id=app_id,
            stages_completed=len(completed),
            executor_deserialize_ms=sum(int(s.get("executorDeserializeTime", 0)) for s in completed),
            jvm_gc_time_ms=sum(int(s.get("jvmGcTime", 0)) for s in completed),
            shuffle_read_bytes=sum(int(s.get("shuffleReadBytes", 0)) for s in completed),
            shuffle_write_bytes=sum(int(s.get("shuffleWriteBytes", 0)) for s in completed),
            peak_executor_memory_bytes=max(
                [int(s.get("peakExecutionMemory", 0)) for s in completed] or [0]
            ),
        )
