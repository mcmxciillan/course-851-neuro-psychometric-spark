# Development Roadmap: Distributed Neuro-Psychometric Big Data Analytics (Course 851)

> [!IMPORTANT]
> **Current Baseline (`Phase 1 / M1` — Completed)**: The 5-Tier Deep Seam Architecture ([ARCHITECTURE-SPEC.md](file:///Users/coreymcmillan/school/phd/big_data_analytics_851/project/docs/specs/ARCHITECTURE-SPEC.md)), calibrated 36-subject PySpark pipeline, 6-fold Subject-Wise MLlib cross-validator, 10/10 Anchor Truth Tests (`86%` coverage), and 5-page IEEE Preliminary Report ([851-report.pdf](file:///Users/coreymcmillan/school/phd/big_data_analytics_851/project/851-report.pdf)) are complete and verified. This roadmap charts **Phases 2–5 (`Milestones M2–M5`)** to take the system from preliminary prototype to full-cohort production execution and final submission.

---

## High-Level Execution Graph & Milestone Flow

```mermaid
flowchart LR
    subgraph M1["Phase 1: M1 Baseline (DONE)"]
      US01["US-01..US-07\nCore 5-Tier Spark Pipeline\n& 5-Page Preliminary Report"]
    end

    subgraph M2["Phase 2: M2 Real BIDS & Advanced DSP"]
      US08["US-08: Real OpenNeuro\nds000221 Streaming & Parser"]
      US09["US-09: EOG/ASR Cleaning &\n1/f Aperiodic PSD Split"]
    end

    subgraph M3["Phase 3: M3 Docker Cluster & Manifold Math"]
      US10["US-10: Networked Docker\nSpark Standalone Cluster"]
      US11["US-11: Distributed Fréchet\nMean SPD Alignment"]
      US12["US-12: 4-State EEG Microstate\n(A–D) Markov Transitions"]
    end

    subgraph M4["Phase 4: M4 Multi-Trait & Rust Benchmark"]
      US13["US-13: Multi-Axis Jungian\nDecoding & Nested CV"]
      US14["US-14: PySpark vs. Rust\n(mandalauraux-node) Benchmark"]
    end

    subgraph M5["Phase 5: M5 Final Paper & Release"]
      US15["US-15: Full-Cohort Ablations\n& Permutation Significance"]
      US16["US-16: Final Paper, Showcase\n& Reproducibility Bundle"]
    end

    US01 --> US08
    US01 --> US10
    US08 --> US09
    US09 --> US11
    US09 --> US12
    US10 --> US11
    US11 --> US13
    US12 --> US13
    US10 --> US14
    US13 --> US15
    US14 --> US15
    US15 --> US16
```

---

## Milestone Summary & Schedule Matrix

| Phase / Milestone | Target Window | Primary Engineering Focus | Key Deliverable & Exit Gate |
| :--- | :---: | :--- | :--- |
| **Phase 1 (`M1`)** | Weeks 1–4 *(Completed)* | 5-Tier Deep Seam Architecture, broadcast FIR/Welch DSP, Ledoit-Wolf SPD, Subject-Wise MLlib CV | `US-01`–`US-07` complete; `10/10` Anchor Tests green; 5-page IEEE report submitted |
| **Phase 2 (`M2`)** | Weeks 5–7 *(Completed)* | Real MPI-Leipzig LEMON (`ds000221`) BrainVision/EEGLAB ingestion, EC/EO segmentation, ASR/EOG cleaning, $1/f$ aperiodic split | `US-08` & `US-09` complete; `16/16` Anchor Tests green (`91%` coverage) |
| **Phase 3 (`M3`)** | Weeks 8–10 *(Completed)* | True networked Docker Spark cluster (`spark://spark-master:7077`), distributed Riemannian Fréchet mean, EEG Microstates (`A–D`) | `US-10`–`US-12` complete; `20/20` Anchor Tests green (`90%` coverage) |
| **Phase 4 (`M4`)** | Weeks 11–13 *(Completed)* | Multi-axis Jungian typology (`E/I`, `T/F`, `S/N` + BAS/BIS) & comparative Rust (`mandalauraux-bench`) edge benchmark | `US-13` & `US-14` complete; `22/22` Anchor Tests green (`91%` coverage) |
| **Phase 5 (`M5`)** | Weeks 14–15 *(Completed)* | Nested CV tuning, modality ablations, permutation tests, final paper, interactive showcase & Google Slides deck | `US-15` & `US-16` complete; `91.44%` coverage (`>=90%` gate passed); Google Slides & HTML script delivered |

---

## Phase 1 (`M1` — Completed Foundation): Core Architecture & Preliminary Report

<details>
<summary><strong>View Completed User Stories (US-01 through US-07)</strong></summary>

- [x] **US-01 — Biometric Sovereignty & Edge Policy Guard**: Implemented [`ExperimentPolicyGuard`](file:///Users/coreymcmillan/school/phd/big_data_analytics_851/project/src/domains/guard/policy_guard.py) enforcing air-gapped URIs, `^sub-[0-9]{6}$` pseudonymization, and $\le 2\text{ GB}$ RAM / $\le 4$ vCPU worker ceilings.
- [x] **US-02 — Calibrated LEMON BIDS Gateway & Test Fake**: Implemented [`LemonDatasetGateway`](file:///Users/coreymcmillan/school/phd/big_data_analytics_851/project/src/domains/gateways/lemon_gateway.py) and `FakeLemonDatasetGateway` with NEO-FFI median split.
- [x] **US-03 — Broadcast Zero-Phase DSP & Spectral Asymmetry**: Implemented [`DspModule`](file:///Users/coreymcmillan/school/phd/big_data_analytics_851/project/src/domains/dsp/spectral_processor.py) with `sc.broadcast` Butterworth/Notch SOS filters, CAR, $2.0\text{ s}$ windowing, and Welch PSD ($\text{FAA}$, $\text{TBR}$).
- [x] **US-04 — Regularized SPD Covariance & Log-Euclidean Tangent Mapping**: Implemented [`RiemannianModule`](file:///Users/coreymcmillan/school/phd/big_data_analytics_851/project/src/domains/riemannian/covariance_manifold.py) with analytical Ledoit-Wolf shrinkage ($\lambda_{\min} \ge 10^{-5}$).
- [x] **US-05 — Snappy Parquet Feature Store & Subject-Wise MLlib CV**: Implemented [`FeatureStoreRepository`](file:///Users/coreymcmillan/school/phd/big_data_analytics_851/project/src/domains/mllib/classifier_pipeline.py) and `MllibClassifierModule` enforcing $\mathcal{S}_{\text{train}}^{(k)} \cap \mathcal{S}_{\text{val}}^{(k)} = \emptyset$.
- [x] **US-06 — Multi-Worker Scaling Benchmark Harness**: Implemented [run_cluster_pipeline.py](file:///Users/coreymcmillan/school/phd/big_data_analytics_851/project/scripts/run_cluster_pipeline.py) measuring $S(2)=1.70\times$ and $S(3)=2.23\times$.
- [x] **US-07 — 5-Page IEEE Report & Anchor Gate Suite**: Implemented [compile_ieee_report.py](file:///Users/coreymcmillan/school/phd/big_data_analytics_851/project/scripts/compile_ieee_report.py) and [tests/anchor/](file:///Users/coreymcmillan/school/phd/big_data_analytics_851/project/tests/anchor/).

</details>

---

## Phase 2 (`M2`): Real Full-Cohort OpenNeuro BIDS Ingestion & Advanced DSP

### US-08: Real MPI-Leipzig LEMON (`ds000221`) BIDS Waveform & Psychometric Ingestion
* **User Story**: *As a Big Data researcher, I want `LemonDatasetGateway` to download, verify, and parse real 62-channel BrainVision/EEGLAB recordings and NEO-FFI / BIS-BAS psychometric tables from OpenNeuro `ds000221` (with configurable cohort sizes from 36 up to all 216 subjects), so that all downstream models decode empirical human cortical recordings.*
* **Target Subsystem**: [`src/domains/gateways/lemon_gateway.py`](file:///Users/coreymcmillan/school/phd/big_data_analytics_851/project/src/domains/gateways/lemon_gateway.py)
* **Tasks**:
  - [x] **T-08.1**: Implement resumable HTTP/S3 fetcher for `ds000221` BIDS `participants.tsv`, NEO-FFI (`NEO_FFI.tsv`), and `Hamilton_BISBAS` behavioral files with SHA-256 manifest verification under `data/raw/lemon/`.
  - [x] **T-08.2**: Build zero-MNE-bloat binary BrainVision (`.vhdr`, `.vmrk`, `.eeg` IEEE float32/int16) and EEGLAB (`.set`/`.fdt`) reader inside `LemonDatasetGateway` extracting the standardized 61 scalp + 1 `VEOG` channel montage at $f_s = 250\text{ Hz}$.
  - [x] **T-08.3**: Parse `.vmrk` stimulus annotations (`S200` Eyes-Open vs. `S210` Eyes-Closed blocks) so every `EEGWindowEpoch` carries true experimental condition labels (`eyes_closed` vs. `eyes_open`).
  - [x] **T-08.4**: Implement lazy partition-level file loading (`RDD` of subject file descriptors rather than collecting 35 GB of NumPy arrays on the Spark driver) to keep driver heap flat at `<2 GB` across $N=216$ subjects.
  - [x] **T-08.5 (Anchor Gate)**: Add unit & contract tests using synthetic `.vhdr/.vmrk/.eeg` binary fixtures verifying exact microvolt scaling, marker alignment, and driver memory invariance.

### US-09: Automated Ocular Regression, ASR Cleaning & $1/f$ Aperiodic Spectral Parameterization
* **User Story**: *As a neuro-signal engineer, I want distributed ocular (`VEOG`) artifact regression, Artifact Subspace Reconstruction (ASR) subspace cleaning, and periodic vs. $1/f$ aperiodic PSD separation inside `DspModule`, so ocular blinks and age-related $1/f$ spectral slopes do not confound Jungian trait decoding.*
* **Target Subsystem**: [`src/domains/dsp/spectral_processor.py`](file:///Users/coreymcmillan/school/phd/big_data_analytics_851/project/src/domains/dsp/spectral_processor.py)
* **Tasks**:
  - [x] **T-09.1**: Implement vectorized `VEOG` linear regression subtraction ($\mathbf{X}_{\text{clean}} = \mathbf{X}_{\text{EEG}} - \boldsymbol{\beta}\mathbf{x}_{\text{VEOG}}$) per recording prior to Common Average Referencing (CAR) on the 61 scalp channels.
  - [x] **T-09.2**: Implement lightweight sliding-window **Artifact Subspace Reconstruction (ASR)** calibration on low-variance baseline epochs to repair transient high-amplitude myogenic bursts ($>20\sigma$ PCA components) instead of dropping $>30\%$ of windows.
  - [x] **T-09.3**: Implement log-log robust linear fit of the **aperiodic $1/f^\chi$ background** ($L(f) = b - \chi \log_{10} f$) over $1\text{–}40\text{ Hz}$ (following Pacheco et al., 2024) to emit both **aperiodic exponent/offset** $(\chi, b)$ and **flattened periodic alpha/theta/beta peaks** per channel, plus $\text{FAA}_{\text{periodic}}$.
  - [x] **T-09.4 (Anchor Gate)**: Add synthetic $1/f^\chi$ + narrowband $10\text{ Hz}$ alpha ground-truth tests in `tests/anchor/test_domain_invariants.py` asserting exponent recovery error $< 0.05$ and blink attenuation $> 20\text{ dB}$.

---

## Phase 3 (`M3`): Networked Docker Spark Cluster, Fréchet Mean & EEG Microstates

### US-10: Containerized Multi-Node Spark Standalone Execution & Telemetry Collector
* **User Story**: *As a distributed systems engineer, I want `SparkClusterGateway` to submit jobs over TCP to the containerized 1-Master + 3-Worker Docker Spark Standalone cluster (`spark://spark-master:7077`), capturing per-stage network shuffle bytes, JVM GC time, and container CPU/RAM metrics.*
* **Target Subsystems**: [`docker-compose.yml`](file:///Users/coreymcmillan/school/phd/big_data_analytics_851/project/docker-compose.yml), [`src/domains/gateways/spark_cluster_gateway.py`](file:///Users/coreymcmillan/school/phd/big_data_analytics_851/project/src/domains/gateways/spark_cluster_gateway.py)
* **Tasks**:
  - [x] **T-10.1**: Add a reproducible `Dockerfile.spark-edge` extending `apache/spark:3.5.3-python3` with pinned `numpy`, `scipy`, `pyarrow`, and `pandas` so workers match the driver Python environment byte-for-byte.
  - [x] **T-10.2**: Enhance `SparkClusterGateway` to toggle seamlessly between `--cluster-mode standalone` (`spark://spark-master:7077`, dynamic worker count $N \in \{1, 2, 3\}$ via `spark.cores.max`) and `--cluster-mode local-sim` (`LocalSparkGateway`).
  - [x] **T-10.3**: Query the Spark REST Status API (`/api/v1/applications/{appId}/stages`) at the end of each run to record exact executor deserialize time, shuffle read/write bytes, and peak executor memory into `artifacts/benchmark_audit_log.json`.
  - [x] **T-10.4 (Anchor Gate)**: Add cluster smoke check script & policy guard test verifying `ExperimentPolicyGuard` rejects any worker container exceeding $2048\text{ MB}$ RAM or $2$ vCPUs.

### US-11: Fold-Isolated Distributed Riemannian Fréchet Mean Alignment
* **User Story**: *As a manifold learning researcher, I want `RiemannianModule` to compute the Riemannian Fréchet (geometric) mean $\bar{\mathbf{P}}_{\text{train}}^{(k)} \in \mathcal{P}_{61}$ across distributed Spark partitions using `RDD.treeAggregate` and whiten tangent vectors via $\bar{\mathbf{P}}_{\text{train}}^{-1/2} \hat{\Sigma}_w \bar{\mathbf{P}}_{\text{train}}^{-1/2}$, eliminating manifold drift without leaking validation covariance information.*
* **Target Subsystem**: [`src/domains/riemannian/covariance_manifold.py`](file:///Users/coreymcmillan/school/phd/big_data_analytics_851/project/src/domains/riemannian/covariance_manifold.py)
* **Tasks**:
  - [x] **T-11.1**: Implement distributed Log-Euclidean & Affine-Invariant iterative Fréchet mean (`compute_distributed_frechet_mean(cov_rdd, max_iter=8, tol=1e-4)`) using `RDD.treeAggregate` to minimize driver bottleneck.
  - [x] **T-11.2**: Implement whitening reference projection $\mathbf{S}_w = \operatorname{upper}\!\left(\log\!\left(\bar{\mathbf{P}}^{-1/2} \hat{\Sigma}_w \bar{\mathbf{P}}^{-1/2}\right)\right)$ inside a custom Spark ML `Transformer` (`RiemannianTangentTransformer` / `Estimator`) so $\bar{\mathbf{P}}_{\text{train}}^{(k)}$ is fit **strictly inside each CV training fold**.
  - [x] **T-11.3 (Anchor Gate)**: Add invariance test proving congruence invariance $d_{\mathcal{R}}(\mathbf{A}\Sigma_1\mathbf{A}^\top, \mathbf{A}\Sigma_2\mathbf{A}^\top) = d_{\mathcal{R}}(\Sigma_1, \Sigma_2)$ and verifying zero validation-fold influence on $\bar{\mathbf{P}}_{\text{train}}^{(k)}$.

### US-12: Distributed 4-State Canonical EEG Microstate (`A–D`) Dynamics
* **User Story**: *As a cognitive neuroscientist, I want to extract canonical resting-state EEG microstate (`A, B, C, D`) Global Field Power (GFP) peaks, coverage, mean duration, occurrence rate, and $4 \times 4$ Markov transition probabilities per subject/epoch in PySpark.*
* **Target Subsystem**: `src/domains/dsp/microstate_analyzer.py` (exported via [`src/domains/dsp/__init__.py`](file:///Users/coreymcmillan/school/phd/big_data_analytics_851/project/src/domains/dsp/__init__.py))
* **Tasks**:
  - [x] **T-12.1**: Implement Global Field Power $\operatorname{GFP}(t) = \sqrt{\frac{1}{C}\sum_{c=1}^{C} (v_c(t) - \bar{v}(t))^2}$ local-maxima extraction and polarity-invariant modified $k$-means ($K=4$) template fitting on training subjects.
  - [x] **T-12.2**: Broadcast canonical $K=4$ scalp topographies (`A`: auditory, `B`: visual, `C`: salience, `D`: attention) to Spark workers to compute 28 microstate features per window ($4$ coverages + $4$ durations + $4$ occurrences + $4$ GEVs + $12$ non-self Markov transitions $P_{i \to j}$).
  - [x] **T-12.3 (Anchor Gate)**: Verify polarity invariance ($\mathbf{u}$ and $-\mathbf{u}$ map to identical microstate class) and row-stochastic Markov transition invariants ($\sum_{j \neq i} P_{i \to j} = 1$).

---

## Phase 4 (`M4`): Multi-Axis Jungian Decoding & Comparative Rust Benchmark

### US-13: Multi-Axis Jungian Typology Decoding & Nested Subject-Wise Hyperparameter Tuning
* **User Story**: *As a computational psychologist, I want `MllibClassifierModule` to decode not only Extraversion–Introversion (`E/I`), but also Thinking–Feeling (`T/F` proxy via NEO-FFI Agreeableness), Intuition–Sensing (`N/S` proxy via NEO-FFI Openness), and continuous BAS/BIS scores using nested Subject-Wise Cross-Validation.*
* **Target Subsystem**: [`src/domains/mllib/classifier_pipeline.py`](file:///Users/coreymcmillan/school/phd/big_data_analytics_851/project/src/domains/mllib/classifier_pipeline.py)
* **Tasks**:
  - [x] **T-13.1**: Extend `FeatureStoreRepository` Parquet schema with multi-trait NEO-FFI (`E, O, A, C, N`) and `BIS/BAS` columns, partitioned on disk by `condition` (`eyes_closed` / `eyes_open`).
  - [x] **T-13.2**: Add inner 3-fold Subject-Wise hyperparameter search (`regParam`, `elasticNetParam` for Logistic Regression / Linear SVC; `maxDepth`, `numTrees` for Random Forest / GBT) inside the outer 10-fold Subject-Wise evaluation loop.
  - [x] **T-13.3**: Implement subject-level majority/probability-averaged aggregation (combining all windows $w \in \{1..W_i\}$ for held-out subject $s_i$ into a single subject-level trait prediction) alongside window-level metrics.
  - [x] **T-13.4 (Anchor Gate)**: Enforce nested split disjointness ($\mathcal{S}_{\text{inner-train}} \cap \mathcal{S}_{\text{inner-val}} \cap \mathcal{S}_{\text{outer-test}} = \emptyset$).

### US-14: Comparative Edge Benchmark — PySpark Cluster vs. Compiled Rust (`mandalauraux-bench`)
* **User Story**: *As the thesis architect, I want a standalone benchmark comparing our containerized PySpark batch pipeline against a pure Rust streaming DSP + Riemannian SPD micro-benchmark (`benchmarks/rust_edge_node/`) under identical 2 vCPU / 2 GB RAM Docker limits, quantifying JVM/Python serialization overhead vs. zero-GC native execution.*
* **Target Subsystems**: `benchmarks/rust_edge_node/`, `src/domains/reporting/report_state_model.py`, `scripts/run_edge_comparison.py` (<30 lines)
* **Tasks**:
  - [x] **T-14.1**: Scaffold a lean pure-Rust Cargo workspace (`benchmarks/rust_edge_node`) implementing identical 4th-order Butterworth SOS filtering, Welch PSD ($\text{FAA}$, $\text{TBR}$), and 61-channel Ledoit-Wolf SPD Log-Euclidean projection (`nalgebra` / `rustfft`).
  - [x] **T-14.2**: Run identical 62-channel BIDS binary streams through (a) 1-node & 3-node Docker PySpark and (b) single-node 2-vCPU Rust container, recording throughput ($\text{windows/sec}$), $p_{50}/p_{99}$ epoch latency, and peak RSS memory ($\text{MB}$).
  - [x] **T-14.3 (Anchor Gate)**: Numerical parity test asserting Rust vs. Python/SciPy $\text{FAA}$ and SPD tangent outputs match within $\le 10^{-5}$ relative $L_2$ error on identical input epochs.

---

## Phase 5 (`M5`): Statistical Rigor, Ablations & Final Showcase Release

### US-15: Modality Ablation Matrix & Non-Parametric Permutation Significance Testing
* **User Story**: *As a scientific author, I want automated modality ablations and 1,000-shuffle subject-label permutation tests with Holm-Bonferroni family-wise error correction so every reported ROC-AUC claim is backed by exact empirical $p$-values and effect sizes (Cohen's $d$).*
* **Target Subsystems**: [`src/domains/mllib/classifier_pipeline.py`](file:///Users/coreymcmillan/school/phd/big_data_analytics_851/project/src/domains/mllib/classifier_pipeline.py), [`src/domains/reporting/report_state_model.py`](file:///Users/coreymcmillan/school/phd/big_data_analytics_851/project/src/domains/reporting/report_state_model.py)
* **Tasks**:
  - [x] **T-15.1**: Execute full $5$-modality ablation matrix: (1) Total Band Power, (2) Periodic + $1/f$ Aperiodic PSD, (3) EEG Microstates `A–D`, (4) Fréchet-Aligned Riemannian SPD Tangent, and (5) Full Multi-Modal Fusion, stratified by `eyes_closed` vs. `eyes_open` and age cohort (`young_20_35` vs. `older_59_77`).
  - [x] **T-15.2**: Run fast linear-head permutation tests ($B=1,000$ label permutations at the `subject_id` level) to compute exact null distributions and Holm-Bonferroni corrected $p$-values.

### US-16: Final Course 851 Paper, Presentation Deck & Reproducibility Package
* **User Story**: *As the sole author submitting the final Course 851 project, I want one-command regeneration of all publication figures, the final IEEE manuscript, an executive-to-engineering HTML showcase, and a clean reproducibility bundle passing all Pillar 8 Anchor Gates.*
* **Target Subsystems**: [`src/domains/reporting/`](file:///Users/coreymcmillan/school/phd/big_data_analytics_851/project/src/domains/reporting/), [`scripts/compile_ieee_report.py`](file:///Users/coreymcmillan/school/phd/big_data_analytics_851/project/scripts/compile_ieee_report.py)
* **Tasks**:
  - [x] **T-16.1**: Extend `figure_renderer.py` to generate scalp topomaps (Frontal Alpha Asymmetry + Microstate `A–D` templates), full-cohort scaling curves ($N \in \{1, 2, 3\}$ Docker workers), and the PySpark-vs-Rust efficiency trade-off chart.
  - [x] **T-16.2**: Update `ieee_pdf_renderer.py` and sync final empirical tables/figures to the PDF, Google Doc, and an interactive final project showcase HTML page.
  - [x] **T-16.3 (Final Release Gate)**: Run full `pytest tests/anchor/` suite verifying `<30` line CLI scripts, zero circular imports, zero subject/manifold leakage, and $\ge 90\%$ domain test coverage.
