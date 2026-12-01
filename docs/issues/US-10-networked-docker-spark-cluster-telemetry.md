### US-10: Dual-Mode Containerized Spark Standalone Cluster & Stage Telemetry Collector
**As a** Distributed Systems Engineer | **I want to** execute PySpark jobs over TCP against our 1-Master + 3-Worker `Dockerfile.spark-edge` cluster (`spark://spark-master:7077`) with automatic Spark REST stage telemetry and clean local fallback | **So that** we capture true multi-container network shuffle, serialization, and JVM GC overhead under strict 2 vCPU / 2 GB RAM edge ceilings.

#### Acceptance Criteria:
- [ ] **AC-1**: Given `docker compose up -d` starts `Dockerfile.spark-edge` containers, When `SparkClusterGateway.connect(mode="standalone", workers=N)` runs for $N \in \{1, 2, 3\}$, Then worker Python/SciPy versions match the driver identically and stage shuffle read/write bytes, deserialize time, and GC latency are queried from `/api/v1/applications/{appId}/stages` into `artifacts/benchmark_audit_log.json`.
- [ ] **AC-2**: Given a worker configuration requesting $>2\text{ vCPUs}$ or $>2048\text{ MB}$ RAM, When `ExperimentPolicyGuard` validates the cluster envelope, Then it fails closed with `PolicyViolationError`.
- [ ] **AC-3**: Given Docker Desktop is offline during development or CI runs, When `--cluster-mode auto` or `LocalSparkGateway` is used, Then the pipeline executes deterministically on local multi-worker threads without failure.
