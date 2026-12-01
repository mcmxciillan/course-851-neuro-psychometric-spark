# Ubiquitous Domain & Seam Glossary (`GLOSSARY.md`)

Authoritative vocabulary for the **Course 851 Distributed Neuro-Psychometric Big Data Analytics** system (`Apache Spark` + comparative `Rust` edge micro-benchmark). All modules under `src/domains/`, thin adapters in `scripts/`, and anchor gates in `tests/anchor/` adopt these exact domain names.

---

## 1. Core Neuro-Psychometric Domain Entities

| Term | Canonical Type / Location | Definition |
| :--- | :--- | :--- |
| **`SubjectProfile`** | `src/domains/gateways/lemon_gateway.py` | Pseudonymized MPI-Leipzig LEMON participant (`sub-032301`..`sub-032528`), age cohort (`young_20_35` or `older_59_77`), and validated psychometric ground truth. |
| **`PsychometricProfile`** | `src/domains/gateways/lemon_gateway.py` | Multi-axis Jungian & Big-Five trait ground truth derived from NEO-FFI (`Extraversion` $\to$ `E/I`, `Agreeableness` $\to$ `T/F`, `Openness` $\to$ `N/S`, `Conscientiousness`, `Neuroticism`) plus continuous `BIS` and `BAS` motivation scores. |
| **`IngestionManifestRecord`** | `src/domains/gateways/lemon_gateway.py` | Atomic provenance record persisted to `data/raw/lemon/ingestion_manifest.json` logging SHA-256 checksums, byte sizes, or explicit skip reasons (`missing_neo_ffi`, `corrupted_eeg_block`) for every inspected LEMON subject. |
| **`EegSessionDescriptor`** | `src/domains/gateways/lemon_gateway.py` | Lightweight file pointer and channel/marker metadata passed to Spark executors so workers lazily stream binary `.eeg`/`.fdt` files without loading 35 GB onto the Spark driver. |
| **`EegWindowEpoch`** | `src/domains/dsp/spectral_processor.py` | Clean $2.0\text{ s}$ ($500$-sample at $250\text{ Hz}$, $50\%$ overlap) 61-scalp-channel microvolt segment tagged with experimental block condition (`eyes_closed` or `eyes_open`) after `VEOG` ocular regression and ASR burst repair. |
| **`AperiodicSpectralBiomarker`** | `src/domains/dsp/spectral_processor.py` | Parameterized Welch power spectrum decomposing each channel into its $1/f^\chi$ **aperiodic background** (offset $b$, exponent $\chi$) and **flattened periodic oscillations** ($\delta, \theta, \alpha, \beta, \gamma$), plus total and periodic Frontal Alpha Asymmetry ($\text{FAA}$) and Theta/Beta Ratio ($\text{TBR}$). |
| **`MicrostateTransitionProfile`** | `src/domains/dsp/microstate_analyzer.py` | 28-dimensional temporal cortical dynamics vector over canonical EEG microstates `A, B, C, D` (coverage, mean duration, occurrence rate, GEV, and $12$ off-diagonal Markov transition probabilities $P_{i \to j}$). |
| **`RegularizedSpdCovariance`** | `src/domains/riemannian/covariance_manifold.py` | Strictly Symmetric Positive-Definite ($61 \times 61$) spatial covariance matrix $\hat{\Sigma}_w \in \mathcal{P}_{61}$ regularized via analytical Ledoit-Wolf shrinkage ($\lambda_{\min} \ge 10^{-5} > 0$), stored as `1,891` upper-triangular floats in Parquet. |
| **`FrechetAlignedTangentVector`** | `src/domains/riemannian/covariance_manifold.py` | Isometric $\mathbb{R}^{1891}$ Log-Euclidean tangent vector whitened around the training-fold Riemannian Fréchet geometric mean $\bar{\mathbf{P}}_{\text{train}}^{(k)}$: $\operatorname{upper}(\log(\bar{\mathbf{P}}_{\text{train}}^{-1/2} \hat{\Sigma}_w \bar{\mathbf{P}}_{\text{train}}^{-1/2}))$. |
| **`EdgeComparisonTelemetry`** | `src/domains/reporting/report_state_model.py` | Side-by-side throughput ($\text{windows/s}$), tail latency ($p_{50}, p_{99}$), and peak RSS memory ($\text{MB}$) comparing containerized PySpark (`1–3` workers) against the self-contained Rust `benchmarks/rust_edge_node` engine under identical `2 vCPU / 2 GB RAM` limits. |

---

## 2. 5-Tier Architectural Seams

| Tier | Canonical Seam Name | Responsibility |
| :--- | :--- | :--- |
| **Tier 1: Thin Delivery Adapters** | `scripts/fetch_lemon_cohort.py`<br/>`scripts/run_cluster_pipeline.py`<br/>`scripts/run_edge_comparison.py`<br/>`scripts/compile_ieee_report.py` | CLI entrypoints strictly `<30` lines each; zero raw vendor (`pyspark`, `scipy`, `urllib`) imports. |
| **Tier 2: Declarative Policy Guards** | `ExperimentPolicyGuard`<br/>(`@require_ingest_allowlist_context`, `@require_airgapped_compute_context`) | Separates inbound read-only OpenNeuro/INDI/GWDG downloads from 100% air-gapped EEG compute, enforces `^sub-[0-9]{6}$` pseudonymization, and caps simulated edge workers at $\le 2\text{ vCPUs}$ and $\le 2048\text{ MB}$ RAM. |
| **Tier 3: Deep Domain Modules** | `DspModule`, `MicrostateAnalyzer`, `RiemannianModule`, `FeatureStoreRepository`, `MllibClassifierModule` | Encapsulate signal cleaning, $1/f$ spectral parameterization, microstates, fold-isolated Fréchet tangent projection, Snappy Parquet caching, nested Subject-Wise CV, and permutation significance testing. |
| **Tier 4: Anti-Corruption Gateways** | `LemonDatasetGateway`, `SparkClusterGateway`, `RustEdgeBenchmarkGateway`, `ReportPublicationGateway` | Isolate external BIDS binary formats, Docker Spark Standalone TCP/REST APIs, Rust subprocess benchmarks, and PDF/HTML rendering, each paired with a deterministic in-memory Test Fake. |
| **Tier 5: Headless State Models** | `BenchmarkReportStateModel`, `InteractiveShowcaseStateModel` | Pure Python state machines computing speedup $S(N)$, Holm-Bonferroni corrected $p$-values, IEEE 5-page tables, and serializable JSON filter payloads for the interactive HTML showcase. |
