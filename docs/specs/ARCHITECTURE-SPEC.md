# System Architecture Specification (v2.0): Distributed Neuro-Psychometric Big Data Analytics (Course 851)

**Project Title**: Distributed Neuro-Psychometric Big Data Analytics: Classifying Jungian Extraversion-Introversion Profiles from High-Density Scalp EEG Using Apache Spark in a Simulated Multi-Node Edge Environment  
**Team Lead & Sole Author**: Corey McMillan  
**Runtime Stack**: Python 3.12, Apache Spark 3.5+ / PySpark 4.x (RDD `mapPartitions`, `treeAggregate`, Spark SQL, Snappy Apache Parquet, Custom Spark ML `Estimator`/`Transformer` Pipelines), Docker Compose Multi-Node Edge Cluster (`Dockerfile.spark-edge`), Self-Contained Comparative Rust Engine (`benchmarks/rust_edge_node`)  
**Dataset**: MPI-Leipzig Mind-Brain-Body (LEMON) (`OpenNeuro ds000221`; Tiered default $N=48$ real subjects / $\sim 6\text{ GB}$, CLI configurable up to $N=216$ subjects / $\sim 35\text{ GB}$, 61 scalp + 1 `VEOG` channel @ 250 Hz, NEO-FFI & BIS/BAS Psychometric Ground Truth)

---

## 1. The 5-Tier Deep Seam Architecture

Every phase of the Course 851 codebase (`US-01`–`US-07` completed M1 baseline through `US-08`–`US-16` full-cohort production expansion) adheres strictly to the **5-Tier Deep Seam Model**:

```mermaid
flowchart TD
    T1["1. Thin Delivery Adapters (<30 lines)<br/>scripts/fetch_lemon_cohort.py | run_cluster_pipeline.py | run_edge_comparison.py | compile_ieee_report.py"]
    T2["2. Declarative Policy Guard (src/domains/guard/)<br/>@require_ingest_allowlist_context vs. @require_airgapped_compute_context"]
    T3["3. Deep Domain Modules & Repositories (src/domains/{dsp, riemannian, mllib}/)<br/>VEOG/ASR + 1/f PSD + Microstates | Fold-Isolated Fréchet SPD | Partitioned Parquet + Nested Subject-Wise CV"]
    T4["4. Anti-Corruption Gateways + Test Fakes (src/domains/gateways/)<br/>LemonDatasetGateway | SparkClusterGateway | RustEdgeBenchmarkGateway | ReportPublicationGateway"]
    T5["5. Headless State & Showcase Models (src/domains/reporting/)<br/>BenchmarkReportStateModel | InteractiveShowcaseStateModel (Pure Python -> IEEE PDF & Filterable HTML)"]

    T1 --> T2
    T2 --> T3
    T3 --> T4
    T3 --> T5
```

| Tier | Responsibility | Architectural Boundary Rule |
| :--- | :--- | :--- |
| **1. Thin Delivery Adapters** | CLI scripts (`fetch_lemon_cohort.py`, `run_cluster_pipeline.py`, `run_edge_comparison.py`, `compile_ieee_report.py`) that parse CLI flags and delegate immediately to guarded domain facades. | Strict **<30 lines** per file; **zero** direct `pyspark`, `scipy`, `urllib`, `subprocess`, or raw I/O imports. |
| **2. Declarative Policy Guard** | `ExperimentPolicyGuard` enforces two distinct security contexts: (a) **Inbound Ingest Context** permitting read-only HTTPS/FTP exclusively to OpenNeuro/INDI/GWDG hosts, and (b) **Air-Gapped Compute Context** blocking 100% of external network URIs during EEG processing, enforcing `^sub-[0-9]{6}$` pseudonymization, and capping edge workers at $\le 2\text{ vCPUs}$ and $\le 2048\text{ MB}$ RAM. | Fails closed with typed `PolicyViolationError` before any network request or Spark job starts. |
| **3. Deep Domain Modules** | Encapsulate `VEOG` regression, ASR burst repair, $1/f^\chi$ aperiodic/periodic PSD parameterization, 4-state (`A–D`) microstate Markov transitions, distributed `treeAggregate` Riemannian Fréchet mean whitening, partitioned Parquet caching, nested Subject-Wise CV, and permutation tests. | Expose minimal public barrel interfaces (`__init__.py`) hiding internal NumPy/SciPy/PySpark mechanics; zero circular dependencies. |
| **4. Anti-Corruption Gateways** | Isolate binary BrainVision/EEGLAB BIDS parsing (`LemonDatasetGateway`), dual-mode Docker Spark Standalone TCP/REST telemetry (`SparkClusterGateway`), comparative Rust subprocess benchmarking (`RustEdgeBenchmarkGateway`), and PDF/HTML rendering (`ReportPublicationGateway`). | Every gateway provides a deterministic in-memory **Test Fake** (`FakeLemonDatasetGateway`, `LocalSparkGateway`, `FakeRustEdgeGateway`). |
| **5. Headless State Models** | `BenchmarkReportStateModel` and `InteractiveShowcaseStateModel` compute speedup $S(N)$, Holm-Bonferroni corrected permutation $p$-values, IEEE tables, and client-side filterable JSON state slices. | Pure Python state machines with zero `matplotlib`, browser DOM, or filesystem side effects. |

---

## 2. Pillar 1: Domain Entities, Relationships & Cardinality

```mermaid
erDiagram
    INGESTION_MANIFEST ||--|{ SUBJECT_PROFILE : "audits (1:N)"
    SUBJECT_PROFILE ||--|| PSYCHOMETRIC_PROFILE : "has multi-axis ground truth (1:1)"
    SUBJECT_PROFILE ||--|{ EEG_SESSION_DESCRIPTOR : "lazy binary pointers (1:N)"
    EEG_SESSION_DESCRIPTOR ||--|{ EEG_WINDOW_EPOCH : "segmented into 2.0s epochs (1:959)"
    EEG_WINDOW_EPOCH ||--|| APERIODIC_SPECTRAL_BIOMARKER : "1/f + periodic PSD (1:1)"
    EEG_WINDOW_EPOCH ||--|| MICROSTATE_TRANSITION_PROFILE : "A-D Markov dynamics (1:1)"
    EEG_WINDOW_EPOCH ||--|| REGULARIZED_SPD_COVARIANCE : "61x61 upper triangle (1:1)"
    REGULARIZED_SPD_COVARIANCE }|--|| FRECHET_FOLD_REFERENCE : "whitened per CV train fold (N:1)"
    BENCHMARK_SUITE ||--|{ CLUSTER_STAGE_TELEMETRY : "Spark REST metrics (1:N)"
    BENCHMARK_SUITE ||--|| EDGE_COMPARISON_TELEMETRY : "PySpark vs Rust (1:1)"

    SUBJECT_PROFILE {
        string subject_id PK "sub-032301..sub-032528"
        string age_group "young_20_35 | older_59_77"
        string sha256_digest "Verified BIDS checksum"
    }
    PSYCHOMETRIC_PROFILE {
        string subject_id FK
        int label_ei "0 Introvert | 1 Extravert (NEO-FFI E)"
        int label_tf "0 Feeling | 1 Thinking (NEO-FFI A)"
        int label_ns "0 Sensing | 1 Intuition (NEO-FFI O)"
        float bis_score "Behavioral Inhibition"
        float bas_score "Behavioral Activation"
    }
    REGULARIZED_SPD_COVARIANCE {
        string epoch_id PK
        string condition "Partition key: eyes_closed | eyes_open"
        float shrinkage_lambda "Ledoit-Wolf [0.05, 0.95]"
        float min_eigenvalue "Strictly >= 1e-5"
        double_array spd_upper_1891 "61*(61+1)/2 upper triangle floats"
    }
    APERIODIC_SPECTRAL_BIOMARKER {
        string epoch_id FK
        float aperiodic_exponent "1/f slope chi"
        float aperiodic_offset "Broadband offset b"
        float faa_total "ln P_alpha(F4) - ln P_alpha(F3)"
        float faa_periodic "Aperiodic-adjusted FAA"
        float frontal_tbr "Theta/Beta Ratio"
        double_array periodic_bands_305 "61 scalp ch x 5 flattened bands"
    }
    MICROSTATE_TRANSITION_PROFILE {
        string epoch_id FK
        float gev_total "Global Explained Variance"
        double_array microstate_vec_28 "4 cov + 4 dur + 4 occ + 4 GEV + 12 P_ij"
    }
```

### Composite Read & Materialization Rollup (Pillar 1 & Pillar 7)
- **Driver-Flat Lazy Ingestion**: `LemonDatasetGateway.discover_verified_descriptors()` emits lightweight `EegSessionDescriptor` records ($\le 1\text{ KB}$ each) rather than loading raw 62-channel arrays on the driver, keeping driver RAM $< 2\text{ GB}$ even at $N=216$ subjects ($\sim 35\text{ GB}$ raw EEG).
- **Fold-Reusable SPD & Multi-Modal Parquet Store**: `FeatureStoreRepository` persists extracted `APERIODIC_SPECTRAL_BIOMARKER` (`310` floats), `MICROSTATE_TRANSITION_PROFILE` (`28` floats), and `REGULARIZED_SPD_COVARIANCE` (`1,891` upper-triangle floats of $\hat{\Sigma}_w \in \mathcal{P}_{61}$) into Snappy-compressed Apache Parquet **partitioned by `condition` (`eyes_closed`, `eyes_open`)**. During 10-fold Nested Subject-Wise CV, Spark reads this cached Parquet table once and fits the custom `FrechetTangentEstimator` *strictly on each training fold's cached $61 \times 61$ SPD matrices*—eliminating redundant raw-signal DSP recomputation while guaranteeing zero manifold leakage.

---

## 3. Pillar 2: Invariants, Compliance & Lifecycle Transitions

### End-to-End Lifecycle State Machine
```mermaid
stateDiagram-v2
    [*] --> ManifestAudited: fetch_lemon_cohort.py (Allowlisted HTTPS + SHA-256)
    ManifestAudited --> LazyDescriptorsReady: Skip incomplete subjects -> ingestion_manifest.json
    LazyDescriptorsReady --> CleanEpochsSegmented: Air-Gapped Spark RDD (VEOG Regress + ASR + FIR)
    CleanEpochsSegmented --> ManifoldParquetCached: Persist Periodic PSD + Microstates + 61x61 SPD
    ManifoldParquetCached --> FoldFrechetWhitened: Fit P_bar_train via treeAggregate per CV Fold
    FoldFrechetWhitened --> NestedCvAndPermuted: Multi-Trait MLlib + 1000x Subject Permutations
    NestedCvAndPermuted --> PublishedArtifacts: 5-Page IEEE PDF + Interactive HTML Showcase
    PublishedArtifacts --> [*]
```

### Non-Negotiable Domain Invariants
1. **Invariant I-1 (Nested Zero Subject-Level Data Leakage)**: Across outer ($K_{\text{outer}}=10$) and inner ($K_{\text{inner}}=3$) cross-validation splits, all epochs belonging to `subject_id` $s_i$ reside in at most one subset:
   $$\mathcal{S}_{\text{inner-train}}^{(k,j)} \cap \mathcal{S}_{\text{inner-val}}^{(k,j)} = \emptyset, \quad \left(\mathcal{S}_{\text{inner-train}}^{(k,j)} \cup \mathcal{S}_{\text{inner-val}}^{(k,j)}\right) \cap \mathcal{S}_{\text{outer-test}}^{(k)} = \emptyset$$
2. **Invariant I-2 (Zero Manifold / Microstate Template Leakage)**: Both the Riemannian Fréchet mean $\bar{\mathbf{P}}_{\text{train}}^{(k)}$ and data-driven microstate topographies (`A–D`) are estimated **exclusively** on $\mathcal{S}_{\text{train}}^{(k)}$ before transforming $\mathcal{S}_{\text{val}}^{(k)}$.
3. **Invariant I-3 (Strict SPD Positivity & Congruence Invariance)**: Every $61 \times 61$ scalp covariance matrix satisfies $\hat{\Sigma}_w = \hat{\Sigma}_w^\top$ and $\lambda_{\min}(\hat{\Sigma}_w) \ge 10^{-5} > 0$, and Riemannian geodesic distance satisfies $d_{\mathcal{R}}(\mathbf{A}\Sigma_1\mathbf{A}^\top, \mathbf{A}\Sigma_2\mathbf{A}^\top) = d_{\mathcal{R}}(\Sigma_1, \Sigma_2)$ for any invertible $\mathbf{A}$.
4. **Invariant I-4 (Fail-Closed Network & Incomplete-Subject Provenance)**: Network or checksum failures raise `DatasetIngestionError` immediately (fail-closed). Subjects in LEMON missing `NEO-FFI` scores or valid EEG blocks are deterministically skipped and logged in `data/raw/lemon/ingestion_manifest.json` (`status: "skipped_incomplete"`). Synthetic data from `FakeLemonDatasetGateway` is **never** mixed silently and requires explicit `--allow-synthetic-fallback`.
5. **Invariant I-5 (Cross-Language Numerical Parity)**: On identical 62-channel binary test epochs, the pure-Rust `benchmarks/rust_edge_node` pipeline and the Python/SciPy `DspModule` + `RiemannianModule` agree within $\le 10^{-5}$ relative $L_2$ tolerance.

---

## 4. Pillar 3 & Pillar 4: Anti-Corruption Gateways & Dual-Context Policy Guards

### Security & Resource Envelopes (`ExperimentPolicyGuard`)
- **`@require_ingest_allowlist_context`** (used *only* by `scripts/fetch_lemon_cohort.py`):
  - Permits read-only `GET`/`HEAD` requests solely to `s3.amazonaws.com/openneuro.org`, `fcp-indi.s3.amazonaws.com`, and `ftp.gwdg.de`. Rejects any other host or write method with `PolicyViolationError`.
- **`@require_airgapped_compute_context`** (used by `run_cluster_pipeline.py`, `run_edge_comparison.py`, `compile_ieee_report.py`):
  - Rejects any non-local storage URI (`s3://`, `gs://`, `http://`, `https://`), validates BIDS subject IDs against `^sub-[0-9]{6}$`, and enforces simulated edge hardware caps ($\le 2\text{ vCPUs}$, $\le 2048\text{ MB}$ RAM per worker node).

### External Gateways (`src/domains/gateways/`)
1. **`LemonDatasetGateway` / `FakeLemonDatasetGateway`**:
   - Tiered download cap defaulting to `--max-subjects 48` ($\sim 6\text{ GB}$), configurable up to `216` ($\sim 35\text{ GB}$).
   - Native binary parser for BrainVision (`.vhdr`, `.vmrk`, `.eeg` IEEE float32/int16) and EEGLAB (`.set`/`.fdt`), extracting `S200` (`eyes_open`) and `S210` (`eyes_closed`) segments.
2. **`SparkClusterGateway` / `LocalSparkGateway`**:
   - Dual-mode connector: connects to containerized `spark://spark-master:7077` (`Dockerfile.spark-edge` + `docker-compose.yml`) when `--cluster-mode standalone` is active (collecting `/api/v1/applications/{appId}/stages` shuffle, deserialize, and GC telemetry), or falls back cleanly to `LocalSparkGateway` (`local[2..6]`) when Docker is offline.
3. **`RustEdgeBenchmarkGateway` / `FakeRustEdgeGateway`**:
   - Executes `benchmarks/rust_edge_node` (`cargo run --release`) capped at 2 threads / 2 GB RAM and parses structured JSON throughput, $p_{50}/p_{99}$ latency, and RSS telemetry.
4. **`ReportPublicationGateway` / `FakeReportGateway`**:
   - Renders 300-DPI Matplotlib figures (including scalp topomaps), the 5-page IEEE PDF (`Course_851_IEEE_5Page_Report.pdf`), and the self-contained interactive HTML showcase (`course-851-interactive-showcase.html`).

---

## 5. Pillar 5: Headless State Models & Interactive Showcase

- **`BenchmarkReportStateModel`** (`src/domains/reporting/report_state_model.py`):
  - Computes horizontal speedup $S(N)$, parallel efficiency $E(N)$, subject-level vs. window-level ROC-AUC / Balanced Accuracy / F1, Cohen's $d$, and Holm-Bonferroni adjusted permutation $p$-values across all 5 feature modalities and 3 Jungian trait axes.
- **`InteractiveShowcaseStateModel`** (`src/domains/reporting/showcase_state_model.py`):
  - Exports a validated, schema-versioned JSON state bundle consumed by `course-851-interactive-showcase.html` so readers can interactively filter results by **Trait Axis** (`E/I`, `T/F`, `N/S`, `BIS/BAS`), **Condition** (`Eyes Closed`, `Eyes Open`, `Combined`), **Age Cohort**, and **Runtime Engine** (`PySpark 1–3 Nodes` vs. `Rust Edge Node`) with zero backend server required.

---

## 6. Pillar 6: Code Locality & Subsystem Barrels

```
project/
├── GLOSSARY.md                                   # Ubiquitous Domain & Seam Vocabulary
├── Dockerfile.spark-edge                         # Pinned Spark 3.5 + NumPy/SciPy/PyArrow Worker Image
├── docker-compose.yml                            # 1 Master + 3 Simulated Edge Workers (2 CPU, 2G RAM)
├── benchmarks/
│   └── rust_edge_node/                           # Self-Contained Comparative Rust Engine (US-14)
│       ├── Cargo.toml
│       └── src/lib.rs & main.rs                  # Butterworth SOS, Welch PSD, Ledoit-Wolf SPD Tangent
├── scripts/                                      # Tier 1: Thin Delivery Adapters (<30 lines each)
│   ├── fetch_lemon_cohort.py                     # Allowlisted OpenNeuro ds000221 downloader (48 default)
│   ├── run_cluster_pipeline.py                   # Air-gapped DSP -> SPD/Microstate Parquet -> Nested MLlib
│   ├── run_edge_comparison.py                    # PySpark vs. Rust latency/throughput/RSS benchmark
│   └── compile_ieee_report.py                    # Compiles 5-page IEEE PDF + Interactive HTML Showcase
├── src/
│   └── domains/
│       ├── guard/                                # Tier 2: Dual-Context Declarative Policy Guard
│       │   ├── __init__.py
│       │   └── policy_guard.py
│       ├── gateways/                             # Tier 4: Anti-Corruption Gateways + Deterministic Fakes
│       │   ├── __init__.py
│       │   ├── lemon_gateway.py                  # BrainVision/EEGLAB binary parser + Manifest audit
│       │   ├── spark_cluster_gateway.py          # Standalone TCP + REST stage telemetry + Local fake
│       │   ├── rust_benchmark_gateway.py         # Rust release runner + JSON parser + Fake
│       │   └── report_gateway.py                 # Headless Chrome PDF + Showcase HTML writer
│       ├── dsp/                                  # Tier 3: Signal Cleaning, 1/f PSD & Microstates
│       │   ├── __init__.py
│       │   ├── artifact_cleaner.py               # VEOG linear regression + sliding-window ASR repair
│       │   ├── spectral_processor.py             # Broadcast FIR + Welch PSD + 1/f aperiodic fit
│       │   └── microstate_analyzer.py            # GFP peaks + K=4 A-D templates + Markov transitions
│       ├── riemannian/                           # Tier 3: SPD Covariance & Distributed Fréchet Mean
│       │   ├── __init__.py
│       │   ├── covariance_manifold.py            # Analytical Ledoit-Wolf 61x61 SPD regularization
│       │   └── frechet_ transformer.py           # RDD.treeAggregate Karcher mean + Spark ML Estimator
│       ├── mllib/                                # Tier 3: Partitioned Parquet & Nested Subject-Wise CV
│       │   ├── __init__.py
│       │   ├── feature_store.py                  # Condition-partitioned Snappy Parquet repository
│       │   ├── classifier_pipeline.py            # Multi-trait Nested Subject-Wise CV + Subject voting
│       │   └── permutation_stats.py              # 1000x Subject-level permutation + Holm-Bonferroni
│       └── reporting/                            # Tier 5: Headless State Models & Visual Renderers
│           ├── __init__.py
│           ├── report_state_model.py
│           ├── showcase_state_model.py
│           ├── figure_renderer.py
│           └── ieee_pdf_renderer.py
└── tests/
    └── anchor/                                   # Pillar 8: Deterministic Anchor Truth Gates (>=90% Cov)
        ├── test_architectural_boundaries.py      # <30 line scripts, zero raw imports, acyclic AST graph
        ├── test_domain_invariants.py             # VEOG/ASR, 1/f slope, Microstates, Fréchet congruence
        ├── test_leakage_and_policy_guards.py     # Nested split disjointness, Ingest vs Air-Gap guard
        ├── test_rust_numerical_parity.py         # Python vs Rust L2 parity <= 1e-5
        └── test_report_completeness.py           # 11 IEEE rubric elements + Interactive Showcase JSON
```

---

## 7. Pillar 8: Deterministic Anchor Truths & Quality Gates (`>= 90%` Coverage Bar)

Every milestone commit must pass the deterministic offline Anchor Suite (`PYTHONPATH=. .venv/bin/pytest tests/anchor/ --cov=src/domains`) in `<30s` with **$\ge 90\%$ statement/branch coverage**:
1. **Zero-Vendor Delivery & Acyclic Graph (`test_architectural_boundaries.py`)**: Asserts every file in `scripts/` is `<30` lines, imports exclusively from `src.domains.*` barrels, and the `src/domains/*` import graph is a strict DAG (zero cycles).
2. **Signal & Manifold Mathematical Truths (`test_domain_invariants.py`)**: Verifies $>20\text{ dB}$ synthetic blink attenuation (`VEOG` regression), $<0.05$ error on $1/f^\chi$ exponent recovery, polarity invariance & row-stochasticity ($\sum_{j \neq i} P_{i \to j} = 1$) on Microstates `A–D`, and affine/congruence invariance on distributed Fréchet means.
3. **Zero Subject/Manifold Leakage & Dual-Guard Security (`test_leakage_and_policy_guards.py`)**: Proves outer/inner subject disjointness, proves perturbing held-out validation subjects has **exact $0.0$ effect** on $\bar{\mathbf{P}}_{\text{train}}^{(k)}$, and verifies fail-closed rejections on non-allowlisted URLs or $>2\text{ GB}$ worker configs.
4. **Rust-to-Python Numerical Parity (`test_rust_numerical_parity.py`)**: Asserts $\le 10^{-5}$ relative $L_2$ difference between `benchmarks/rust_edge_node` and Python `DspModule`/`RiemannianModule`.
5. **11-Point IEEE Rubric & Interactive Showcase Gate (`test_report_completeness.py`)**: Verifies all 11 Course 851 report sections, $\ge 80\%$ recent citations, exact 5-page PDF generation, and valid `InteractiveShowcaseStateModel` JSON serialization.
