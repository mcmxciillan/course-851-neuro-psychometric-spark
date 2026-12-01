### US-01: Simulated Multi-Node Apache Spark Cluster Gateway & Policy Guard
**As a** Distributed Systems Researcher | **I want to** provision and connect to a containerized multi-node Apache Spark cluster through a guarded gateway | **So that** I can benchmark distributed EEG signal processing across 1, 2, and 3 simulated edge worker nodes without physical Raspberry Pi hardware or cloud egress.

#### Acceptance Criteria:
- [ ] **AC-1**: Given `docker-compose.yml` is launched, When `SparkClusterGateway.connect(worker_count=3)` is called, Then a PySpark 3.5+ session initializes against `spark://spark-master:7077` with up to 3 resource-constrained worker containers (`2 CPUs`, `2 GB RAM` each).
- [ ] **AC-2**: Given an unauthorized external cloud URL or excessive executor memory request, When `ExperimentPolicyGuard.validate_context()` intercepts the configuration, Then it fails closed with a typed `PolicyViolationError` before any Spark job starts.
- [ ] **AC-3**: Given the unit test suite runs offline, When `LocalSparkGateway` (test fake) is injected, Then all Spark RDD and DataFrame operations execute deterministically in `<3 seconds` without requiring Docker containers.
