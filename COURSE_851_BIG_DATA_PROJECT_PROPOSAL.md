# Big Data Analytics (Course 851) - Project Proposal

**Project Title**: Distributed EEG Signal Analytics and Binary Psychological Profile Classification using Apache Spark on an Optimized 3-Node Raspberry Pi 5 Cluster  
**Author**: Corey McMillan  
**Course**: Big Data Analytics (Course 851) - Doctoral Program  
**Academic Term**: 2025–2026  
**Course Textbook**: *Large-Scale Data Analytics with Python and Spark* (Jeffrey Aven)  
**Overarching PhD Thesis**: Project *Mandalauraux* (Neuro-Chromatic Biofeedback System)  
**Project Repository & Board**: GitHub Project #10 (`https://github.com/users/mcmxciillan/projects/10`)

---

## Executive Summary

This doctoral project addresses an authentic big data analytics challenge in computational neuroscience and biometric psychology: **the distributed processing of high-density continuous electroencephalography (EEG) data to classify human psychological profiles as defined by Carl G. Jung**. Scalp EEG records continuous, multi-channel electrical oscillations across the cortex, generating billions of temporal data points characterized by low signal-to-noise ratios, non-stationary artifacts, and high spatial dimensionality ($O(C^2)$).

To analyze this biometric data at scale without relying on centralized cloud servers or proprietary BCI hardware, this project develops a purely data-driven, distributed big data analytics pipeline using **Python and Apache Spark (PySpark 3.5+)** deployed on an **optimized 3-node Raspberry Pi 5 cluster (ARM64; 12 total Cortex-A76 cores @ 2.4 GHz)**. The cluster is architected with a decoupled, asymmetric memory model: **1x Raspberry Pi 5 (4GB)** functions as the dedicated Master and Coordinator node with NVMe storage, while **2x Raspberry Pi 5 (1GB)** serve as dedicated compute workers, interconnected via an isolated Gigabit Ethernet network. The cluster ingests the open-source **MPI-Leipzig Mind-Brain-Body (LEMON)** dataset (216 complete 62-channel EEG sessions; ~35 GB raw data; >3.2 billion data points) and frames a binary classification task to decode Jungian **Extraversion versus Introversion** (operationalized via a median-split on validated NEO-FFI psychometric scales).

Furthermore, to support the broader PhD thesis on real-time neuro-chromatic biofeedback (*Mandalauraux*) and future smartphone-connected headband devices, the project benchmarks the enterprise PySpark pipeline against our custom compiled **Rust streaming engine (`mandalauraux-node`)**. Operating on the same Raspberry Pi 5 hardware (which architecturally mirrors modern smartphone ARM Cortex-A76 silicon), this comparative study evaluates distributed horizontal scaling efficiency ($S(2) \ge 1.75\times$), memory residency (<15 MB RSS), and deterministic real-time latency with ARM NEON SIMD acceleration.

---

## 1. Identification of the Big Data Problem

Classifying psychological traits from continuous neurophysiological time series exemplifies a classic Big Data problem across the canonical Four V's:

* **Volume**: High-density 62-channel EEG sampled at 250 Hz generates massive continuous multi-variate recordings. For 216 participants in the LEMON cohort, 16-minute sessions yield over **3.2 billion discrete data points (~35 GB raw EEG)**. When segmented into 2-second overlapping sliding windows (959 windows per subject; >207,000 total epochs across the cohort), dynamic spatial covariance matrices expand the dataset into hundreds of millions of matrix feature elements ($O(C^2 \times N_{\text{windows}})$).
* **Velocity**: Continuous biometric data streams require high-throughput window ingestion, digital filtering, and distributed chunking across compute partitions without buffer exhaustion or pipeline stall.
* **Variety**: The analytical architecture must ingest and fuse unstructured continuous floating-point microvolt time series ($\mu\text{V}$), high-dimensional symmetric positive-definite (SPD) Riemannian covariance tensors, dynamic functional connectivity graphs, and structured tabular psychometric inventories (NEO-FFI, Cloninger TCI, BIS/BAS).
* **Veracity**: Scalp recordings suffer from non-stationary signal drift, subject-to-subject baseline variance, and high contamination from ocular (EOG), myogenic (EMG), and 50/60 Hz powerline artifacts, necessitating distributed statistical artifact cleaning and baseline standardization.

**Course Project Scope**: This project is strictly data-driven and offline. No physical BCI hardware is required. Pre-recorded, standardized clinical EEG files are ingested from high-speed NVMe storage on the primary node and processed across distributed partitions.

---

## 2. Big Data Source & Phenotype Ground Truth

### 2.1 Primary Open-Source Dataset: MPI-Leipzig LEMON
The primary dataset selected for this study is the **Mind-Brain-Body Leipzig Cohort for Mind-Body-Emotion Interactions (LEMON)** dataset, published by the Max Planck Institute for Human Cognitive and Brain Sciences:

* **Accession Numbers**: OpenNeuro `ds000221` | Direct GWDG FTP Archive (`https://ftp.gwdg.de/pub/misc/MPI-Leipzig_Mind-Brain-Body-LEMON/`)
* **Primary Citation**: Babayan et al. (2019), *Scientific Data*, 6:180308. DOI: [10.1038/sdata.2018.308](https://doi.org/10.1038/sdata.2018.308)
* **Cohort Size**: $N = 228$ total enrolled (216 complete valid EEG sessions: 153 young adults ages 20–35, 75 older adults ages 59–77).
* **Electrode Montage**: 62-channel ActiCAP active electrode system placed in standard international 10-10 coordinates.
* **Protocol**: Continuous 16-minute resting-state recording (alternating 60-second eyes-open and eyes-closed blocks).
* **Sampling Rate & Volume**: 2500 Hz native acquisition / 250 Hz BIDS-downsampled release (~35 GB uncompressed raw EEG).

### 2.2 Validated Psychological Phenotypes & Binary Label Formulation
The LEMON archive includes comprehensive, validated psychological inventories collected from all participants. For this class project, psychological ground truth is derived from the **NEO-FFI (NEO Five-Factor Inventory)**, a 60-item psychometrically validated assessment of the Five-Factor Model of personality:

* **Extraversion Scale**: Evaluates outward social engagement, assertiveness, positive emotionality, and behavioral approach motivation (directly corresponding to Carl Jung's Extraversion attitude type).
* **Binary Classification Split**: To formulate a rigorous machine learning target, a **median-split** across the cohort's NEO-FFI Extraversion scores establishes two balanced classes:
  $$\text{Label}(s) = \begin{cases} 0 \quad (\text{Introvert}), & \text{NEO\_FFI\_E}(s) < \text{median}(\text{NEO\_FFI\_E}) \\ 1 \quad (\text{Extravert}), & \text{NEO\_FFI\_E}(s) \ge \text{median}(\text{NEO\_FFI\_E}) \end{cases}$$
* **Secondary Validating Scales**: Carver-White BIS/BAS (Behavioral Inhibition System / Behavioral Activation System) and Cloninger TCI (Temperament and Character Inventory) ground-truth tables provide secondary behavioral correlation checks.

---

## 3. Compute Infrastructure: Optimized 3-Node Raspberry Pi 5 Cluster

To demonstrate cost-effective, decentralized edge big data processing without cloud dependency, computation is distributed across an air-gapped, 3-node Raspberry Pi 5 cluster:

| Cluster Node | Hardware Specifications | Role & Allocated Resources |
| :--- | :--- | :--- |
| **Node 1 (Dedicated Master / Coordinator)** | Raspberry Pi 5 (Quad-Core ARM Cortex-A76 @ 2.4 GHz, 4GB LPDDR4X RAM, 512GB NVMe M.2 SSD storage) | Spark Master (`spark://192.168.42.10:7077`), PySpark Driver, Local BIDS Data Store, Rust Coordinator & Web UI (`:8080`) |
| **Node 2 (Dedicated Compute Worker 1)** | Raspberry Pi 5 (Quad-Core ARM Cortex-A76 @ 2.4 GHz, 1GB LPDDR4X RAM, High-Speed MicroSD) | Spark Worker 1 (4 executor cores, 700MB allocated RAM), Rust Worker Daemon |
| **Node 3 (Dedicated Compute Worker 2)** | Raspberry Pi 5 (Quad-Core ARM Cortex-A76 @ 2.4 GHz, 1GB LPDDR4X RAM, High-Speed MicroSD) | Spark Worker 2 (4 executor cores, 700MB allocated RAM), Rust Worker Daemon |
| **Interconnect & Network** | Dedicated 5-port unmanaged Gigabit Ethernet Switch | Isolated private subnet (`192.168.42.0/24`), zero WAN uplink, 1 Gbps line speed for partition shuffling |

**Decoupled Architecture & Cost Optimization**:
* **Role Separation**: Node 1 acts exclusively as the cluster coordinator and storage master, ensuring that disk I/O and web server loads never steal CPU cycles from the worker nodes.
* **Silicon Parity at 60% Lower Cost**: The 1GB Pi 5 nodes ($45 each) share the exact same 2.4 GHz Cortex-A76 processor as higher-RAM models. Because our custom Rust engine utilizes <15 MB RSS and zero GC overhead, the 1GB workers provide over 900 MB of free memory buffer headroom while saving over $300 in hardware acquisition costs.
* **Biometric Data Sovereignty**: Scalp EEG contains unique neural biometric signatures ("brainprints"). Operating on an air-gapped cluster guarantees that raw biometric data never leaves local hardware, complying with HIPAA, GDPR, and emerging neuro-rights legal protections.

---

## 4. Software Stack & Alignment with Course Textbook

The implementation directly leverages the distributed computing paradigms taught in *Large-Scale Data Analytics with Python and Spark*:

* **Engine**: Apache Spark 3.5+ running in Spark Standalone cluster mode on 64-bit Raspberry Pi OS (Debian Bookworm / Java 17).
* **Distributed Signal Preprocessing (Spark Core)**: PySpark RDD `mapPartitions()` is utilized to execute embarrassingly parallel scientific Python functions (`scipy.signal`, `numpy`) across worker nodes:
  1. Vectorized digital FIR bandpass filtering (0.5 Hz – 45.0 Hz) and 50/60 Hz notch filtering.
  2. Rolling sliding-window segmentation into 2-second windows with 50% overlap (959 windows per 16-minute recording).
  3. Computation of $62 \times 62$ channel sample covariance matrices and Welch Power Spectral Densities across standard clinical frequency bands (Delta, Theta, Alpha, Beta, Gamma).
* **Structured Feature Store (Spark SQL)**: Extracted window features are converted into a structured PySpark DataFrame containing:
  `[subject_id, window_idx, faa, tbr, band_powers, covariance_vector, label]`
  and persisted to distributed, columnar **Apache Parquet** stores.
* **Distributed Machine Learning (Spark MLlib)**: Spark MLlib pipelines are constructed using:
  * `VectorAssembler`: Concatenates spectral power densities, Frontal Alpha Asymmetry indices, and covariance features into a dense feature vector.
  * `StandardScaler`: Normalizes feature distributions across workers.
  * `LogisticRegression` & `RandomForestClassifier`: Distributed estimators trained using 10-fold Subject-Wise Cross-Validation to prevent temporal data leakage.
  * `BinaryClassificationEvaluator`: Measures area under the ROC curve (ROC-AUC) and Precision-Recall metrics.
* **Comparative Mobile Edge Engine (`mandalauraux-node`)**: Evaluated alongside PySpark, our pure Rust (2021 Edition) streaming engine utilizes hardware-accelerated ARM NEON SIMD auto-vectorization, zero-GC RAII memory management, Tokio async concurrency, and gRPC streaming chunks (<15MB RSS, <2% CPU duty cycle), demonstrating the ultra-low-power architecture required for mobile phone integration with wearable headbands.

---

## 5. Research Questions & Formal Hypotheses

### 5.1 Psychological / Domain Hypothesis ($H_{\text{Psych}}$) - Binary Classification
* **Research Question**: Can Carl Jung's foundational Extraversion vs. Introversion dimension be accurately decoded as a binary classification problem from resting-state EEG biomarkers and spatial covariance features?
* **Formal Hypothesis ($H_1$)**:
  * Participants belonging to the **Extravert** class (NEO-FFI Extraversion $\ge$ median) will exhibit significantly elevated resting-state **Frontal Alpha Asymmetry** ($\text{FAA} = \ln(P_\alpha(\text{F4})) - \ln(P_\alpha(\text{F3})) > 0$), reflecting left-prefrontal approach motivation.
  * Conversely, the **Introvert** class will be characterized by dominant **EEG Microstate C** temporal coverage (indexing anterior Default Mode Network inward focus) and elevated frontal **Theta/Beta Ratios (TBR)**.
  * A Spark MLlib distributed classifier trained on these features will achieve statistically significant binary separation ($p < 0.01$, $\text{ROC-AUC} \ge 0.75$, Balanced Accuracy $\ge 70\%$).

### 5.2 Big Data & Distributed Systems Hypothesis ($H_{\text{BigData}}$) - 3-Node Speedup & Architecture Benchmark
* **Research Question**: Does distributing high-density biometric signal processing and feature matrix construction across dedicated Raspberry Pi 5 worker nodes achieve scalable horizontal speedup over a single-node baseline?
* **Formal Hypothesis ($H_2$)**:
  * **Horizontal Speedup**: Distributing windowed filtering, power spectral density estimation, and $62 \times 62$ covariance matrix extraction across 2 dedicated Raspberry Pi 5 worker nodes (8 dedicated Cortex-A76 cores) using PySpark `mapPartitions` will achieve near-linear parallel speedup:
    $$S(2) = \frac{T_1}{T_2} \ge 1.75\times \quad (\text{Parallel Efficiency } E \ge 87.5\%)$$
    compared to executing on a single dedicated worker node ($T_1$), while maintaining memory stability strictly within RAM boundaries and generating reproducible Spark DAG execution timelines.
  * The pure Rust streaming engine will achieve sub-$3\text{ ms}$ processing latency and $<15\text{ MB}$ RSS on the 1GB worker nodes via ARM NEON SIMD, verifying its readiness for mobile phone and wearable headband deployment.

---

## 6. Implementation Roadmap & Project Milestones

| Phase | Milestone Name | Key Computational Activities & Deliverables |
|:---:|:---|:---|
| **Phase 1** | **Cluster Provisioning & Environment Setup** | Flash 64-bit OS to 1x 4GB and 2x 1GB Raspberry Pi 5s; configure static IPs over Gigabit switch; install Java 17, Python 3.11, and Apache Spark 3.5; verify Spark Standalone cluster connectivity (12 cores across 3 nodes); compile Rust engine binary. |
| **Phase 2** | **Data Ingestion & Ground Truth Parsing** | Download sample MPI LEMON cohort files and `participants.tsv` via OpenNeuro/GWDG; construct PySpark ingestion script; parse NEO-FFI scores and apply median split to create binary ground-truth labels. |
| **Phase 3** | **Distributed Preprocessing Pipeline** | Implement PySpark `mapPartitions` pipeline with FIR bandpass (0.5–45 Hz), sliding-window slicing, Frontal Alpha Asymmetry (FAA), Theta/Beta Ratios (TBR), and $62 \times 62$ covariance matrices; serialize output to Apache Parquet. |
| **Phase 4** | **MLlib Modeling & Scaling Benchmark** | Train Spark MLlib Logistic Regression and Random Forest models with 10-fold cross-validation; benchmark execution time across 1 worker (4 cores) vs. 2 dedicated workers (8 cores); calculate speedup $S(2)$; profile Rust engine memory and SIMD latency. |
| **Phase 5** | **Thesis Synthesis & Final Submission** | Author comprehensive experimental evaluation report connecting the Big Data analytics benchmarks to the overarching *Mandalauraux* thesis and mobile wearable product roadmap. |

---

## 7. References & Primary Literature Citations

1. Babayan, A., et al. (2019). *A mind-brain-body dataset of MRI, EEG, cognition, emotion, and peripheral physiology in young and old adults.* **Scientific Data**, 6, 180308. DOI: [10.1038/sdata.2018.308](https://doi.org/10.1038/sdata.2018.308).
2. Aven, J. *Large-Scale Data Analytics with Python and Spark.* Course Textbook.
3. Davidson, R. J. (2004). *What does the brain core of vitality tell us about emotion, motivation and personality?* **Psychophysiology**, 41(2), 171–184.
4. Costa, P. T., & McCrae, R. R. (1992). *Revised NEO Personality Inventory (NEO-PI-R) and NEO Five-Factor Inventory (NEO-FFI) professional manual.* Psychological Assessment Resources.
5. Jung, C. G. (1921). *Psychologische Typen.* Rascher & Cie, Zurich.
6. Barachant, A., et al. (2012). *Multiclass brain-computer interface classification by Riemannian geometry.* **IEEE Transactions on Biomedical Engineering**, 59(4), 920–928.
7. Zaharia, M., et al. (2016). *Apache Spark: A unified engine for big data processing.* **Communications of the ACM**, 59(11), 56–65.
