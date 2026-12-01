# Big Data Analytics (Course 851) - Project Topic Submission
**Project Name**: **Mandalauraux** *(portmanteau of **Mandala**, **Aura**, and **UX**)*  
**Overarching PhD Thesis Vision**: A real-time neuro-chromatic biofeedback system translating multi-channel EEG into a dynamic 2D living mandala of psychic state (shape, frequency, position, and color).  
**GitHub Project Board**: [Mandalauraux Project #10](https://github.com/users/mcmxciillan/projects/10) (Private)

## 1. Identify a big data problem pertaining to your area of research

* **Domain & Application**: Biometric Signal Analytics & Computational Psychology.
* **Core Problem Statement**: Classifying human psychological profiles—specifically Carl G. Jung's foundational typological dimensions (Introversion vs. Extraversion) and associated trait personality dimensions—from continuous, high-density scalp electroencephalography (EEG) time series.
* **Why this is a Big Data Problem**:
  * **Volume**: Raw continuous biometric recordings across hundreds of subjects and dozens of channels yield gigabytes of high-frequency temporal data ($>3.2 \times 10^9$ raw data points). Decomposing these time series into rolling sliding-window tensors expands features into high-dimensional matrix spaces ($O(C^2 \times N_{\text{windows}})$).
  * **Velocity**: High sampling rates (250 Hz to 2500 Hz across 62 continuous channels) produce high-throughput data streams that require windowed buffer management and high-throughput streaming computation.
  * **Variety**: Multi-modal fusion of continuous unstructured microvolt time series, symmetric positive-definite (SPD) Riemannian covariance matrices, dynamic functional connectivity graphs, and structured tabular psychometric survey ground truth.
  * **Veracity**: Non-stationary signal drift, ocular/myogenic artifacts, and low signal-to-noise ratio (SNR) necessitating distributed statistical artifact cleaning (Artifact Subspace Reconstruction - ASR) and blind source separation.
* **Course Project Scope**: A purely data-driven, offline distributed analytics pipeline. In alignment with the course textbook (*"Large-Scale Data Analytics with Python and Spark"*), the system deploys an **optimized 3-node Raspberry Pi 5 cluster (ARM64; 12 total Cortex-A76 cores @ 2.4 GHz)**. The cluster is configured with an asymmetric memory hierarchy: **1x Raspberry Pi 5 (4GB)** serving as the dedicated Master/Coordinator and **2x Raspberry Pi 5 (1GB)** serving as dedicated compute workers. It benchmarks **Apache Spark (PySpark 3.5+)** alongside our custom compiled **Rust streaming engine (`mandalauraux-node`)**. Each node provides quad Cortex-A76 cores, which directly models the compute capacity of modern smartphone SoCs while demonstrating cost-effective, high-throughput distributed edge analytics. No physical BCI hardware is required; pre-recorded clinical EEG datasets are ingested from NVMe storage and partitioned across the 3-node cluster.

---

## 2. Identify the big data source (public or private)

* **Primary Dataset (Public / Open-Source)**:
  * **Name**: **MPI-Leipzig Mind-Brain-Body LEMON Dataset** (*Leipzig Cohort for Mind-Body-Emotion Interactions*).
  * **Accession / Repository**: OpenNeuro Accession [`ds000221`](https://openneuro.org/datasets/ds000221) | Direct Archive: [GWDG FTP Archive](https://ftp.gwdg.de/pub/misc/MPI-Leipzig_Mind-Brain-Body-LEMON/).
  * **Primary Citation**: Babayan et al. (2019), *Scientific Data*, 6:180308. [DOI: 10.1038/sdata.2018.308](https://doi.org/10.1038/sdata.2018.308).
  * **Scale & Dimensions**:
    * **Sample Size**: $N = 228$ total participants (216 complete EEG sessions: 153 young adults, 75 older adults).
    * **Montage & Channels**: 62-channel ActiCAP active electrode system (standard 10-10 international placement).
    * **Recording**: Continuous 16-minute resting-state EEG (alternating eyes-open and eyes-closed blocks).
    * **Sampling Rate & Size**: 2500 Hz raw / 250 Hz BIDS downsampled (~35 GB raw EEG; $>3.2 \times 10^9$ discrete time points).
  * **Ground-Truth Psychological Phenotypes**:
    * **NEO-FFI**: Validated 60-item Five-Factor Inventory measuring Extraversion, Neuroticism, Openness to Experience, Agreeableness, and Conscientiousness.
    * **Binary Label Formulation**: A median-split on the NEO-FFI Extraversion scale partitions participants into **Binary Psychological Classes**:
      * $\text{Class } 0$: **Introvert** (below median).
      * $\text{Class } 1$: **Extravert** (at or above median).
* **Distributed Compute Infrastructure (3-Node Raspberry Pi 5 Cluster)**:
  * **Hardware Setup (12 Total ARM64 Cores @ 2.4 GHz)**:
    * **Node 1 (Dedicated Master / Coordinator)**: Raspberry Pi 5 (Quad-Core ARM Cortex-A76 @ 2.4 GHz, 4GB LPDDR4X RAM, 512GB NVMe M.2 SSD storage). Hosts raw BIDS dataset repository, Spark Master (`spark://192.168.42.10:7077`), PySpark Driver, and Rust coordinator service with web telemetry UI (`:8080`).
    * **Node 2 (Dedicated Compute Worker 1)**: Raspberry Pi 5 (Quad-Core ARM Cortex-A76 @ 2.4 GHz, 1GB LPDDR4X RAM, High-Speed MicroSD). Hosts PySpark Worker 1 and Rust worker daemon.
    * **Node 3 (Dedicated Compute Worker 2)**: Raspberry Pi 5 (Quad-Core ARM Cortex-A76 @ 2.4 GHz, 1GB LPDDR4X RAM, High-Speed MicroSD). Hosts PySpark Worker 2 and Rust worker daemon.
    * **Interconnect**: Dedicated 5-port Gigabit Ethernet switch connecting all 3 nodes on an isolated offline LAN (`192.168.42.0/24`), providing 1 Gbps full-duplex bandwidth for distributed partition shuffling and gRPC streaming.
  * **Software Architecture & Comparative Engines**:
    * **Curriculum Engine (Textbook Aligned)**: Apache Spark (PySpark 3.5+) Standalone Cluster on 64-bit Debian Bookworm / Java 17. PySpark RDD `mapPartitions` for distributed signal filtering and $62 \times 62$ covariance extraction with NumPy/SciPy, Spark DataFrames for structured Parquet feature tensors, and **Spark MLlib** for distributed machine learning classification pipelines.
    * **High-Performance Edge Engine (`mandalauraux-node`)**: Pure Rust (2021 Edition) streaming engine utilizing ARM NEON SIMD auto-vectorization, zero-GC RAII memory management, Tokio async concurrency, and gRPC streaming chunks (<15MB RSS, <2% CPU duty cycle), demonstrating mobile-friendly biofeedback architecture on 1GB edge nodes.

---

## 3. Identify the research question or hypothesis

### Psychological / Domain Hypothesis ($H_{\text{Psych}}$) - Binary Classification
* **Research Question**: Can trait-level Carl Jungian Extraversion vs. Introversion be accurately decoded as a binary classification problem from resting-state EEG biomarkers and Riemannian covariance features in a large-scale cohort?
* **Hypothesis ($H_1$)**:
  * Participants classified into the **Extravert** class (NEO-FFI Extraversion $\ge \text{median}$) will exhibit significantly elevated resting-state **Frontal Alpha Asymmetry** ($\text{FAA} = \ln(P_\alpha(\text{F4})) - \ln(P_\alpha(\text{F3})) > 0$), indexing left-prefrontal approach motivation.
  * Conversely, the **Introvert** class will be characterized by dominant **EEG Microstate C** temporal coverage (indexing anterior Default Mode Network inward self-referential mentation) and elevated frontal **Theta/Beta Ratios (TBR)**.
  * A Spark MLlib distributed classifier (Regularized Logistic Regression / Random Forest) trained on extracted spectral and Riemannian covariance features will achieve statistically significant binary classification performance ($p < 0.01$, ROC-AUC $\ge 0.75$, Balanced Accuracy $\ge 70\%$).

### Big Data & Distributed Systems Hypothesis ($H_{\text{BigData}}$) - 3-Node Speedup & Edge Efficiency
* **Research Question**: Does distributing high-density biometric signal processing across a 3-node Raspberry Pi 5 cluster (1 Master + 2 dedicated Workers) achieve near-linear parallel speedup, and how does the compiled Rust engine compare against Spark in memory and latency?
* **Hypothesis ($H_2$)**:
  * **Horizontal Speedup Across Dedicated Workers**: Distributing windowed filtering, power spectral density estimation, and $62 \times 62$ covariance matrix extraction across 2 dedicated Raspberry Pi 5 worker nodes (8 dedicated Cortex-A76 cores) decoupled from the master node will achieve near-linear parallel speedup:
    $$S(2) = \frac{T_1}{T_2} \ge 1.75\times \quad (\text{Parallel Efficiency } E \ge 87.5\%)$$
    compared to running on a single dedicated worker node ($T_1$), while maintaining memory stability strictly within the RAM boundaries and zero cloud egress.
  * **Engine Profile**: The pure Rust streaming engine will sustain $<15\text{ MB}$ RSS on the 1GB worker nodes and sub-$3\text{ ms}$ chunk latency via ARM NEON SIMD acceleration, proving commercial mobile feasibility on smartphone-tier ARM silicon.

---

*For full mathematical derivations, literature review, and pipeline architecture, refer to the detailed project document: [eeg_big_data_research_proposal.md](file:///Users/coreymcmillan/school/phd/big_data_analytics_851/project/eeg_big_data_research_proposal.md).*
