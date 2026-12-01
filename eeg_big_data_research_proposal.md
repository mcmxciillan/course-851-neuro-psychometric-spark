# PhD Big Data Analytics Research Proposal: Classifying Jungian and Trait Psychological Profiles via Large-Scale Electroencephalography (EEG) and Biometric Analytics

**Course**: Big Data Analytics (PhD Level - 851)  
**Author**: Corey McMillan  
**Date**: March 2025 / Academic Term 2025–2026  
**Project Workspace**: `/Users/coreymcmillan/school/phd/big_data_analytics_851/project`  
**Target Output Document**: `eeg_big_data_research_proposal.md`  

---

## 1. Executive Summary & Problem Formulation

### 1.1 The Scientific and Computational Challenge
In modern computational neuroscience and affective computing, mapping objective neurophysiological measurements to subjective human psychological phenotypes remains a fundamental challenge. Carl G. Jung’s foundational typological framework (*Psychological Types*, 1921)—formalized psychometrically via the Myers-Briggs Type Indicator (MBTI) and conceptually grounded in modern personality psychology via Costa & McCrae's Five-Factor Model (NEO-PI-R / Big Five) and Jeffrey Gray's Reinforcement Sensitivity Theory (RST)—posits stable, trait-level dispositions in how individuals direct psychic energy, process sensory information, formulate judgments, and regulate affective responses.

> [!NOTE]
> **Project Scope vs. Long-Term Thesis**:  
> While the overarching long-term research trajectory targets physical consumer Brain-Computer Interface (BCI) hardware deployment, this specific doctoral course project focuses **exclusively on open-source large-scale EEG data and offline cluster processing**. No live physical BCI hardware is required. The project ingests high-density open-access EEG datasets from local disk storage and benchmarks distributed analytics, artifact rejection, and classification across an air-gapped cluster of 2 to $N$ Raspberry Pi nodes.

Processing raw, high-density biometric time series at scale presents three major computational hurdles:
1. **Low Signal-to-Noise Ratio (SNR) and High Dimensionality**: Scalp EEG records microvolt-level mixtures of cortical dipole sources obscured by ocular (EOG), myogenic (EMG), cardiac (ECG), and environmental artifacts.
2. **Computational Bottlenecks in Spatial-Temporal Decomposition**: Calculating continuous dynamic functional connectivity (dFC), multi-taper spectral densities, microstate segmentations, and graph-theoretic topological metrics across dozens or hundreds of channels and long recording durations incurs massive memory and computational overhead ($O(N_{\text{channels}}^2 \times N_{\text{windows}} \times N_{\text{freq\_bins}})$).
3. **Decentralized Resource Constraints**: Scaling matrix decompositions and Riemannian covariance estimation across cost-effective, low-power ARM64 edge nodes (Raspberry Pis) requires careful memory management, zero-copy serialization, and load balancing.


### 1.2 Big Data Relevance
This project qualifies unequivocally as a PhD-level Big Data Analytics problem across the canonical dimensions:
*   **Volume**: Tens to hundreds of gigabytes (raw continuous microvolt time series across hundreds of subjects, yielding billions of high-frequency samples, expandable into multi-terabyte windowed tensor representations).
*   **Velocity**: Continuous multi-channel data streams (128 Hz to 2500 Hz sampling frequencies) requiring real-time windowing, streaming spectral filtering, and sliding-window feature pipelines suitable for streaming engines (Apache Spark Streaming, Apache Flink).
*   **Variety**: Multi-modal fusion of raw unstructured time series, symmetric positive-definite (SPD) covariance manifolds, dynamic topological adjacency matrices, and structured tabular psychometric inventories.
*   **Veracity**: Non-stationary signal drift, subject-to-subject variability, and high artifact rates requiring distributed, automated artifact subspace reconstruction (ASR) and independent component analysis (ICA).

---

## 2. Theoretical Grounding: Bridging Jungian Typology, Trait Psychometrics, and Neurobiology

To ensure scientific rigor at the PhD level, Jung's typological constructs must be operationalized through established cognitive neuroscience paradigms and validated psychometric instruments (NEO-FFI, BIS/BAS, TCI).

```
+---------------------------------------------------------------------------------------------------------+
|                                    THEORETICAL TRANSLATION LATTICE                                      |
+------------------------------------+------------------------------------+-------------------------------+
| Jungian Typology (1921)            | Psychometric / Biological Counterpart| Neurophysiological Biomarkers  |
+------------------------------------+------------------------------------+-------------------------------+
| Extraversion (E) vs.               | - Big Five: Extraversion (NEO-FFI) | - Frontal Alpha Asymmetry     |
| Introversion (I)                   | - Gray's RST: Behavioral           |   (FAA: ln(F4) - ln(F3))      |
| Direction of psychic energy toward |   Activation System (BAS) vs.      | - Cortical Arousal: Theta/    |
| outer objects vs. subjective inner |   Behavioral Inhibition (BIS)      |   Beta Ratio (TBR)            |
| experience                         | - Eysenck: Cortico-reticular loop  | - Microstate C vs. D ratios   |
+------------------------------------+------------------------------------+-------------------------------+
| Thinking (T) vs.                   | - Big Five: Agreeableness (low=T)  | - dlPFC Theta Coherence       |
| Feeling (F)                        | - Cognitive Appraisal vs. Empathy  | - Frontoparietal Phase-Locking|
| Rational judgment via logic and    | - Cloninger TCI: Reward Dependence |   Value (PLV) in Beta Band    |
| cause-effect vs. affective harmony |   and Cooperativeness              | - Default Mode vs. Executive  |
| and value-alignment                |                                    |   Network Coupling            |
+------------------------------------+------------------------------------+-------------------------------+
| Sensing (S) vs.                    | - Big Five: Openness to Experience | - Parieto-Occipital Alpha ERD |
| Intuition (N)                      | - Local Feature Gating vs.         |   (Sensory Gating)            |
| Perception via immediate sensory   |   Associative Divergent Synthesis  | - Graph Small-Worldness       |
| data vs. unconscious synthesis and | - Executive Gating of Primary      |   (Characteristic Path Length |
| holistic abstraction               |   Sensory Cortices                 |   L vs. Clustering Coeff C)   |
+------------------------------------+------------------------------------+-------------------------------+
```

### 2.1 Extraversion vs. Introversion (E / I)
*   **Biological Mechanism**: Hans Eysenck's biological theory of personality posits that introverts possess higher tonic basal activity in the ascending reticular activating system (ARAS), rendering them chronically more cortically aroused than extraverts. Jeffrey Gray's Reinforcement Sensitivity Theory refines this into the **Behavioral Activation System (BAS)** (dopaminergic reward-seeking, approach motivation) and the **Behavioral Inhibition System (BIS)** (serotonergic/noradrenergic threat-avoidance).
*   **Electrophysiological Biomarker**: 
    *   **Frontal Alpha Asymmetry (FAA)**: Alpha oscillations (8–12 Hz) are inversely correlated with cortical metabolic activity (cortical idling / active functional inhibition). Increased left frontal cortical activity relative to the right hemisphere corresponds to lower left alpha power, yielding a positive FAA index:
        $$\text{FAA} = \ln\left(P_{\alpha}(\text{F4})\right) - \ln\left(P_{\alpha}(\text{F3})\right)$$
        Higher FAA scores index appetitive approach motivation (BAS / Extraversion), whereas lower or negative FAA scores index avoidance, withdrawal, and heightened BIS sensitivity (Introversion).
    *   **Microstate Dynamics**: Microstates represent quasi-stable global scalp potential topographies lasting 60–120 ms. Microstate C reflects anterior default mode / salience network activity, while Microstate D reflects dorsal frontoparietal attention networks. Extraverts exhibit distinct transition dynamics and occupancy statistics compared to introverts.

### 2.2 Thinking vs. Feeling (T / F)
*   **Biological Mechanism**: Thinking types rely on top-down dorsolateral prefrontal cortex (dlPFC) executive control, rule-based algorithmic reasoning, and working memory gating. Feeling types demonstrate greater recruitment of ventromedial prefrontal cortex (vmPFC), anterior insula, and temporal-parietal junction (TPJ) networks associated with social cognition, emotional salience, and affective appraisal.
*   **Electrophysiological Biomarker**:
    *   **Frontal Midline Theta (Fm$\theta$, 4–8 Hz)**: Strongly linked to cognitive conflict monitoring and executive control originating in the anterior cingulate cortex (ACC).
    *   **Frontoparietal Beta/Gamma Phase Synchronization**: Thinking types exhibit higher phase-locking values (PLV) across frontoparietal electrode pairs during rest, indexing tonic executive preparedness, whereas Feeling types exhibit enhanced functional connectivity across centro-temporal affective integration hubs.

### 2.3 Sensing vs. Intuition (S / N)
*   **Biological Mechanism**: Sensing represents low-level perceptual parsing, visual/somatosensory acuity, and fidelity to raw environmental input. Intuition reflects associative divergent processing, semantic synthesis, and cross-modal network integration.
*   **Electrophysiological Biomarker**:
    *   **Posterior Alpha Desynchronization & Sensory Gating**: High Sensing types maintain active posterior thalamocortical filtering (elevated parietal/occipital alpha power suppression during stimulus reception).
    *   **Complex Network Graph Topology**: Functional connectivity networks constructed across channels display different topological properties: Intuitive types exhibit higher **global efficiency** and lower **characteristic path length** $L$ across broad frequency bands (facilitating long-range associative transfer across cortical regions), whereas Sensing types exhibit modular, locally clustered functional networks (higher **clustering coefficient** $C$).

---

## 3. Comprehensive Open-Source EEG Dataset Catalog

The following table summarizes open-access datasets providing research-grade or consumer BCI EEG recordings paired with verified psychological, personality, or affective ground-truth scales.

| Dataset Identifier | Primary Reference | Sample Size ($N$) | Channels & Montages | Sampling Rate | Data Format | Repository / Accession | Psychological Instruments |
|:---|:---|:---:|:---:|:---:|:---:|:---|:---|
| **MPI-Leipzig LEMON** | Babayan et al. (*Sci. Data*, 2019) | 228 (216 complete EEG) | 62 channels (BrainAmp MR plus, 10-10 system) | 2500 Hz (raw) / 250 Hz (preproc) | BIDS / BrainVision (`.vhdr`, `.vmrk`, `.eeg`) | GWDG FTP / OpenNeuro `ds000221` / INDI | **NEO-FFI (Big Five)**, Carver-White **BIS/BAS**, STAI, Cloninger **TCI**, UPPS-P |
| **Resting-State & Trait Anxiety** | Shalamberidze et al. (*Imaging Neurosci.*, 2025) | 51 healthy adults | 256 channels (EGI HydroCel Geodesic Net) | 500 Hz | BIDS / EEGLAB (`.set`, `.fdt`) | OpenNeuro `ds007609` | **TIPI (Big Five)**, STAI (State/Trait Anxiety), BIS/FFFS |
| **Child Mind Institute HBN** | Alexander et al. (*Sci. Data*, 2017) | 3,000+ (pediatric / adolescent) | 128 channels (EGI HydroCel 128) | 500 Hz | BIDS / Raw binary / CSV / S3 | AWS S3 (`s3://fcp-indi/data/Projects/HBN/EEG/`) | **BFI (Big Five)**, SDQ, BIS/BAS, WISC-V, extensive cognitive batteries |
| **AMIGOS Dataset** | Miranda-Correa et al. (*IEEE TAC*, 2021) | 40 (short videos) + 37 (long videos) | 14 channels (**Emotiv EPOC** consumer BCI) | 128 Hz | MATLAB `.mat` / CSV | Official Academic Portal (Queen Mary Univ London) | **Big Five Personality Marker Scale**, PANAS, SAM (Valence/Arousal) |
| **ASCERTAIN Dataset** | Subramanian et al. (*IEEE TAC*, 2018) | 58 adults | 14 channels (**Emotiv EPOC** BCI) + ECG/GSR | 128 Hz | MATLAB `.mat` / CSV | Official Academic Repository (IEEE Dataport) | **Big Five Inventory (BFI)**, Self-reported Emotion Trait Scales |
| **SRM Resting-State EEG** | Hatlestad-Hall et al. (*Data in Brief*, 2022) | 111 healthy adults | 64 channels (BioSemi ActiveTwo) | 512 Hz | BIDS / BioSemi (`.bdf`, `.set`) | OpenNeuro `ds003775` | Matrix Reasoning (Fluid/Intuitive), Similarities (Thinking), Digit Span |

---

## 4. Deep-Dive Dataset Profiles

### 4.1 Primary Dataset 1: MPI-Leipzig Mind-Brain-Body LEMON Dataset
*   **Accession**: OpenNeuro `ds000221` (Phenotype and derivatives) & GWDG Direct Archive: `https://ftp.gwdg.de/pub/misc/MPI-Leipzig_Mind-Brain-Body-LEMON/`
*   **Primary Citation**: Babayan, A., Erbey, M., Kumral, D., et al. (2019). *A mind-brain-body dataset of MRI, EEG, cognition, emotion, and peripheral physiology in young and old adults.* Scientific Data, 6, 180308. [DOI: 10.1038/sdata.2018.308](https://doi.org/10.1038/sdata.2018.308)
*   **Sample Characteristics**: $N = 228$ total enrolled (216 complete EEG sessions: 153 young adults ages 20–35, 75 older adults ages 59–77).
*   **EEG Protocol**:
    *   Hardware: 62-channel ActiCAP / BrainAmp MR plus (61 scalp channels + 1 vertical EOG below right eye).
    *   Electrode positions: Standard 10-10 international configuration; reference at FCz, ground at sternum.
    *   Sampling rate: Acquired at 2500 Hz with high bandpass filter (0.015–1000 Hz), downsampled to 250 Hz for public release.
    *   Recording structure: Continuous 16-minute resting state composed of alternating 60-second blocks (8 blocks Eyes-Closed [EC], 8 blocks Eyes-Open [EO]).
*   **Psychometric Ground Truth**:
    *   **NEO-FFI (Five-Factor Inventory)**: 60 items assessing Neuroticism, Extraversion, Openness to Experience, Agreeableness, Conscientiousness.
    *   **Carver & White BIS/BAS Scales**: Assesses Behavioral Inhibition System (BIS) and Behavioral Activation System (BAS Drive, Fun Seeking, Reward Responsiveness).
    *   **Cloninger's Temperament and Character Inventory (TCI)**: Assesses Novelty Seeking, Harm Avoidance, Reward Dependence, and Persistence.
    *   **STAI-G-X2**: Spielberger State-Trait Anxiety Inventory.
*   **Big Data Suitability**:
    *   Raw/preprocessed EEG data volume: $\approx 35\text{ GB}$.
    *   Time-series points: $216\text{ subjects} \times 960\text{ seconds} \times 62\text{ channels} \times 250\text{ Hz} \approx 3.21 \times 10^9$ data points.
    *   Enables distributed matrix decomposition, multi-channel Riemannian manifold projection, and dynamic graph spectral estimation.

### 4.2 Primary Dataset 2: OpenNeuro ds007609 (High-Density Resting-State EEG and Trait Anxiety)
*   **Accession**: OpenNeuro `ds007609` (Public BIDS release)
*   **Primary Citation**: Shalamberidze, T., Nash, K., & Caplan, J. B. (2025). *Resting-state EEG and trait anxiety.* Imaging Neuroscience, 3, 1–24. [DOI: 10.1162/IMAG.a.44](https://doi.org/10.1162/IMAG.a.44)
*   **Sample Characteristics**: $N = 51$ right-handed university students.
*   **EEG Protocol**:
    *   Hardware: 256-channel EGI HydroCel Geodesic Sensor Net (GSN).
    *   Sampling rate: 500 Hz.
    *   Protocol: Alternating Eyes-Open / Eyes-Closed resting-state protocol (EO-EC-EO-EC).
*   **Psychometric Ground Truth**:
    *   **TIPI (Ten-Item Personality Inventory)**: Validated brief measure of the Big Five personality dimensions (Extraversion, Agreeableness, Conscientiousness, Emotional Stability, Openness).
    *   **STAI (State-Trait Anxiety Inventory)**.
    *   **BIS/FFFS Scales** (Reinforcement Sensitivity Theory).
*   **Big Data Suitability**:
    *   Ultra-high spatial resolution (256 channels) creates extreme spatial covariance complexity ($256 \times 256 = 65,536$ channel pairs per frequency bin per time window).
    *   Ideal for evaluating distributed graph-theoretic algorithms, spatial regularized regression, and high-dimensional Riemannian geometry.

### 4.3 Primary Dataset 3: Child Mind Institute Healthy Brain Network (HBN)
*   **Accession**: AWS Public Datasets: `s3://fcp-indi/data/Projects/HBN/`
*   **Primary Citation**: Alexander, L. M., Escalera, J., Ai, L., et al. (2017). *An open access resource for analysis of brain development and disorders.* Scientific Data, 4, 170181. [DOI: 10.1038/sdata.2017.181](https://doi.org/10.1038/sdata.2017.181)
*   **Sample Characteristics**: Massive cohort ($N > 3,000$ to $5,000$ participants, ages 5–21).
*   **EEG Protocol**:
    *   Hardware: 128-channel EGI HydroCel Geodesic Sensor Net.
    *   Sampling rate: 500 Hz.
    *   Paradigm: Resting state (EO/EC) alongside auditory oddball, contrast sensitivity, and continuous video viewing paradigms.
*   **Psychometric Ground Truth**:
    *   Extensive psychological battery including Big Five Inventory (BFI), Strengths and Difficulties Questionnaire (SDQ), BIS/BAS, Child Behavior Checklist (CBCL), and Wechsler Intelligence Scale for Children (WISC-V).
*   **Big Data Suitability**:
    *   Total raw dataset exceeds several Terabytes ($\text{TB}$).
    *   Requires distributed compute clusters (Apache Spark on Amazon EMR, Databricks, or Slurm) for batch ingestion, parallel spatial filtering, and foundation model training (e.g., self-supervised masked autoencoders for EEG).

### 4.4 BCI Hardware Benchmark: AMIGOS & ASCERTAIN Datasets
*   **Relevance to BCI Hardware**: Both datasets record EEG directly using the **Emotiv EPOC 14-channel wireless neuroheadset** (128 Hz sampling rate, 14 scalp sites: AF3, F7, F3, FC5, T7, P7, O1, O2, P8, T8, FC6, F4, F8, AF4).
*   **AMIGOS Reference**: Miranda-Correa, J. A., et al. (2021). *AMIGOS: A Dataset for Affect, Personality and Mood Research on Individuals and Groups.* IEEE Transactions on Affective Computing, 12(2), 479–493. [DOI: 10.1109/TAFFC.2018.2884469](https://doi.org/10.1109/TAFFC.2018.2884469)
*   **ASCERTAIN Reference**: Subramanian, R., et al. (2018). *ASCERTAIN: Emotion and Personality Recognition Using Commercial Sensors.* IEEE Transactions on Affective Computing, 9(2), 147–160. [DOI: 10.1109/TAFFC.2016.2625250](https://doi.org/10.1109/TAFFC.2016.2625250)
*   **Application**: Serve as the empirical benchmark to evaluate transferability from laboratory 62-channel arrays (LEMON) to low-density consumer BCI devices.

---

## 5. Candidate Research Questions and Formal Hypotheses

### 5.1 Hypothesis 1 (H1): Frontal Alpha Asymmetry and Microstate Dynamics in Extraversion vs. Introversion
*   **Research Question**: Does resting-state Frontal Alpha Asymmetry (FAA) combined with EEG microstate temporal parameters provide a statistically significant, scalable biomarker for classifying Jungian Extraversion vs. Introversion (operationalized via NEO-FFI Extraversion and Carver-White BAS/BIS)?
*   **Formal Hypothesis ($H_{1a}$)**: Participants exhibiting high Extraversion (and elevated BAS scores) display significantly greater left-hemispheric frontal activation during resting-state Eyes-Closed conditions, indexed by a positive FAA score ($\ln(\text{F4}) - \ln(\text{F3}) > 0$), compared to Introverts ($p < 0.01$).
*   **Formal Hypothesis ($H_{1b}$)**: Introverted profiles demonstrate a significantly elevated mean duration and contribution ratio of **Microstate C** (associated with the anterior Default Mode Network) over **Microstate D** (dorsal frontoparietal attention), reflecting inward self-referential cognitive orientation.
*   **Analytical Implementation**:
    *   Windowed Fast Fourier Transform (FFT) and Welch's power spectral density across 2-second overlapping Hann windows.
    *   $k$-means spatial topographic clustering on Global Field Power (GFP) peaks to extract canonical microstates A, B, C, and D.
    *   Distributed classification via Regularized Logistic Regression and XGBoost on Spark MLlib.

### 5.2 Hypothesis 2 (H2): Frontoparietal Theta/Beta Phase-Locking and Cognitive Judgment (Thinking vs. Feeling)
*   **Research Question**: Can the Jungian rational judging dimension (Thinking vs. Feeling, operationalized via NEO-FFI Agreeableness and TCI Reward Dependence) be decoded from the phase synchronization of frontoparietal oscillatory networks during resting state?
*   **Formal Hypothesis ($H_{2}$)**: The Thinking psychological profile (characterized by analytical, impersonal, rule-governed judgment) correlates with significantly higher **Phase-Locking Values (PLV)** and **Phase Lag Index (PLI)** in the theta (4–8 Hz) and beta (13–30 Hz) bands across dorsolateral prefrontal (F3, F4, Fz) and parietal (P3, P4, Pz) channels:
    $$\text{PLV}_{j,k} = \frac{1}{N_{\text{samples}}} \left| \sum_{t=1}^{N_{\text{samples}}} \exp(i(\phi_j(t) - \phi_k(t))) \right|$$
    In contrast, the Feeling profile exhibits heightened functional connectivity across fronto-temporal and limbic-adjacent electrodes (F7, F8, T7, T8), reflecting affective integration networks.
*   **Analytical Implementation**:
    *   Hilbert transform analytic phase extraction.
    *   Computation of all-to-all cross-channel PLV matrices ($62 \times 62$).
    *   Riemannian manifold embedding of covariance and connectivity tensors.

### 5.3 Hypothesis 3 (H3): Functional Network Small-World Topology and Perceptual Processing (Sensing vs. Intuition)
*   **Research Question**: Do individuals characterized by Intuitive cognitive processing exhibit greater global graph integration and smaller characteristic path lengths across whole-brain resting-state functional connectomes than Sensing individuals?
*   **Formal Hypothesis ($H_{3}$)**: High Intuition (associated with high Openness to Experience and divergent abstract synthesis) is characterized by a significantly higher **Small-World Index** ($\sigma = \frac{C / C_{\text{rand}}}{L / L_{\text{rand}}}$) and lower **Characteristic Path Length** ($L$) in resting-state alpha-band networks, enabling rapid long-range communication between disparate cortical modules. Conversely, Sensing profiles display higher localized **Clustering Coefficients** ($C$) and modularity indices ($Q$), reflecting localized, modality-specific sensory processing.
*   **Analytical Implementation**:
    *   Weighted adjacency matrix generation via imaginary coherence and Phase Lag Index.
    *   Graph metric extraction using parallelized graph algorithms (GraphX / CuGraph): node centrality, clustering coefficient, global efficiency, and modularity.

---

## 6. Big Data Architecture and Computational Pipeline

```
+---------------------------------------------------------------------------------------------------------+
|                                    DISTRIBUTED PROCESSING PIPELINE                                      |
+---------------------------------------------------------------------------------------------------------+
|                                                                                                         |
|   [DATA SOURCES]               [DISTRIBUTED PREPROCESSING]             [SCALABLE FEATURE EXTRACTION]    |
|   +---------------------+      +------------------------------+        +------------------------------+ |
|   | MPI LEMON (62-ch)   | ---> | Apache Spark / Dask Worker   | -----> | Multi-Taper Spectral Powers  | |
|   | 216 Subj x 16 min   |      | - Bandpass Filter (0.5-45Hz) |        | - FAA: ln(F4) - ln(F3)       | |
|   +---------------------+      | - Artifact Subspace (ASR)    |        | - Theta/Beta Ratios (TBR)    | |
|   | OpenNeuro ds007609  | ---> | - Parallel Extended Infomax  |        +------------------------------+ |
|   | 256-ch High Density |      |   Independent Component      |        | Dynamic Functional Connect.  | |
|   +---------------------+      |   Analysis (ICA)             | -----> | - 62x62 & 256x256 PLV/PLI    | |
|   | AMIGOS / ASCERTAIN  | ---> | - Bad Channel Interpolation  |        | - Hilbert Analytic Phase     | |
|   | 14-ch BCI Benchmark |      +------------------------------+        +------------------------------+ |
|   +---------------------+                                                     |                         |
|                                                                               v                         |
|   [DEPLOYMENT / INFERENCE]     [DISTRIBUTED ML / DEEP LEARNING]       [GRAPH & MANIFOLD ENGINES]        |
|   +---------------------+      +------------------------------+        +------------------------------+ |
|   | Lightweight BCI     | <--- | PyTorch DDP / Horovod        | <----- | Riemannian Covariance        | |
|   | 4-14 Channel Model  |      | - Spatial-Temporal GCN       |        |   Manifold (SPD Matrices)    | |
|   | - Latency < 100ms   |      | - EEGNet / ShallowFBCSPNet   |        +------------------------------+ |
|   | - Edge ONNX Runtime |      | - Spark MLlib ElasticNet     |        | Graph Topology (GraphX)      | |
|   +---------------------+      | - 10-Fold Stratified CV      |        | - Clustering Coeff (C)       | |
|                                +------------------------------+        | - Path Length (L), Modularity| |
|                                                                        +------------------------------+ |
+---------------------------------------------------------------------------------------------------------+
```

### 6.1 Data Volume and Computational Sizing
*   **Sample Record Computation (LEMON)**:
    *   Channels ($C$): 62
    *   Sampling Rate ($f_s$): 250 Hz
    *   Duration ($T$): 960 seconds (16 minutes)
    *   Samples per subject: $62 \times (250 \times 960) = 14,880,000$ 32-bit floats ($\approx 59.5\text{ MB}$ uncompressed raw tensor per subject).
    *   For 216 subjects: $\approx 12.85\text{ GB}$ pure continuous tensor.
*   **Windowed Feature Expansion**:
    *   Using 2-second windows with 50% overlap ($1\text{ s}$ stride) yields 959 windows per subject.
    *   Dynamic functional connectivity matrix per window: $62 \times 62 = 3,844$ values.
    *   Total connectivity tensor per subject: $959 \times 3,844 \approx 3.69 \times 10^6$ features ($\approx 14.7\text{ MB}$).
    *   Across 216 subjects: $7.96 \times 10^8$ elements ($\approx 3.2\text{ GB}$ of dense connectivity graphs).
    *   For the 256-channel dataset (`ds007609`): Each connectivity matrix contains $256 \times 256 = 65,536$ elements per window. For 51 subjects $\times 240$ windows, this generates $8.02 \times 10^8$ elements ($\approx 3.2\text{ GB}$ for just 51 subjects).

### 6.2 Distributed Preprocessing and Artifact Rejection
1.  **Parallel Filtering**: Distributed FIR bandpass filtering (0.5–45 Hz) using `scipy.signal` orchestrated via Apache Spark `mapPartitions` or Dask bags.
2.  **Automated Artifact Rejection**:
    *   **Artifact Subspace Reconstruction (ASR)**: Statistical baseline calibration across rolling windows to eliminate transient high-amplitude bursts without manual visual inspection.
    *   **Distributed FastICA**: Parallelized Independent Component Analysis using `mne.preprocessing.ICA` to decompose 62/256 channels into independent components, followed by `mne-icalabel` to automatically flag and subtract ocular and cardiac ICs.

### 6.3 Feature Engineering and Dimensionality Reduction
1.  **Spectral Power Tensors**:
    *   Welch's Method and Morlet Wavelet transforms computed across standard EEG clinical frequency bands: Delta (1–4 Hz), Theta (4–8 Hz), Alpha (8–12 Hz), Low Beta (13–20 Hz), High Beta (20–30 Hz), and Gamma (30–45 Hz).
    *   Electrode asymmetry indices: Frontal ($\text{F4}-\text{F3}$, $\text{F8}-\text{F7}$), Parietal ($\text{P4}-\text{P3}$), and Temporal ($\text{T8}-\text{T7}$).
2.  **Riemannian Manifold Covariance Mapping**:
    *   EEG channel covariance matrices live on the manifold of Symmetric Positive-Definite (SPD) matrices $\mathcal{S}_n^{++}$.
    *   Instead of Euclidean vectorization, matrices are projected onto the tangent space of the Riemannian manifold centered at the geometric Fréchet mean covariance:
        $$S_{\text{tangent}} = \text{Logm}\left(C_{\text{ref}}^{-1/2} C_i C_{\text{ref}}^{-1/2}\right)$$
    *   This preserves the curved geometry of brain states, eliminating channel volume-conduction distortion and providing Euclidean feature vectors suitable for standard machine learning classifiers.
3.  **Graph Topological Features**:
    *   Parallelized computation of graph adjacency matrices via Apache Spark GraphX or GPU-accelerated CuGraph:
        *   Nodal Degree and Strength
        *   Local and Global Clustering Coefficients ($C$)
        *   Characteristic Path Length ($L$)
        *   Network Modularity ($Q$) using the Louvain community detection algorithm.

### 6.4 Model Architecture and Training Framework
1.  **Baseline Machine Learning**:
    *   Riemannian Minimum Distance to Mean (MDM) classifier.
    *   Regularized ElasticNet Logistic Regression and Support Vector Machines (SVM) with radial basis functions (RBF) trained on Spark MLlib.
    *   Extreme Gradient Boosting (XGBoost) with hyperparameter optimization via distributed random search (Optuna / Hyperopt).
2.  **Deep Spatial-Temporal Neural Networks**:
    *   **EEGNet Architecture**: Compact Convolutional Neural Network specialized for BCI featuring 2D temporal convolution, depthwise spatial convolution (learning channel spatial filters), and separable convolution.
    *   **Spatial-Temporal Graph Convolutional Networks (ST-GCN)**: Treating physical electrode montages as graph nodes connected by inverse anatomical distance edges, with graph convolution operations capturing inter-regional communication dynamics over time.
    *   Distributed data-parallel (DDP) multi-GPU training executed in PyTorch.
3.  **Validation and Cross-Subject Generalization**:
    *   Strict Subject-Wise $k$-Fold Cross-Validation (ensuring no time-windows from the same subject appear in both training and test splits, preventing data leakage).
    *   Metrics: Area Under the Receiver Operating Characteristic (ROC-AUC), Balanced Accuracy, Cohen's Kappa ($\kappa$), and Macro F1-Score.

---

## 8. Edge Big Data Architecture: Decentralized Offline Raspberry Pi Cluster (2-to-$N$ Nodes)

A significant frontier in contemporary Big Data analytics is **Edge and Fog Computing**—processing massive, velocity-intensive sensor streams on decentralized, resource-constrained hardware rather than offloading raw data to centralized cloud servers. In neurotechnological and BCI applications, this architecture is not merely an engineering alternative; it is a critical mandate driven by **neuro-privacy, data sovereignty, and biometric security**.

Scalp EEG contains unique biometric signatures (brainprints) that can identify individuals and reveal sensitive cognitive-emotional states. Streaming raw brainwaves to third-party cloud infrastructure exposes users to interception, re-identification, and compliance violations (GDPR, HIPAA, and emerging neuro-rights legislation). By deploying an **air-gapped, offline cluster of 2 to $N$ Raspberry Pis**, we demonstrate how high-throughput EEG analytics and psychological profile classification can be executed entirely at the private edge.

### 8.1 Physical and Network Topology

```
+---------------------------------------------------------------------------------------------------------+
|                               AIR-GAPPED EDGE BCI CLUSTER ARCHITECTURE                                  |
+---------------------------------------------------------------------------------------------------------+
                                                                                                           
  +-----------------------+                                                                                
  | BCI Data Source       |                                                                                
  | - Emotiv / OpenBCI    |                                                                                
  | - Streaming LEMON/HBN |                                                                                
  +-----------+-----------+                                                                                
              | (USB / BLE / Local UDP)                                                                    
              v                                                                                            
  +-----------------------------------------------------------------------------------------------------+  
  | Master Node (Raspberry Pi 5 - 8GB RAM)                                                              |  
  | - Stream Broker: ZeroMQ / Eclipse Zenoh / NanoMQ Broker (Zero Cloud Egress)                         |  
  | - Orchestrator: Ray Core Head / Dask Distributed Scheduler / k3s Control Plane                      |  
  | - Storage: High-Speed NVMe / USB3 SSD (Local BIDS Repository & Sharded Task Queue)                   |  
  +-----------------------------------------------------------------------------------------------------+  
              |                                                                                            
              | Local Isolated Gigabit Switch (Private 1 Gbps Ethernet LAN: 192.168.42.0/24)               
              +----------------------------+-----------------------------+                                 
              |                            |                             |                                 
              v                            v                             v                                 
  +------------------------+  +------------------------+   +---------------------------+                   
  | Worker Node 1 (Pi 4B/5)|  | Worker Node 2 (Pi 4B/5)|   | Worker Node N (Pi 4B/5)   |                   
  | - Dask/Ray Worker      |  | - Dask/Ray Worker      |   | - Dask/Ray Worker         |                   
  | - FIR Filtering Worker |  | - FIR Filtering Worker |   | - FIR Filtering Worker    |                   
  | - ASR Artifact Cleaner |  | - ASR Artifact Cleaner |   | - ASR Artifact Cleaner    |                   
  | - Riemannian Covariance|  | - Riemannian Covariance|   | - Riemannian Covariance   |                   
  | - Tangent Space Vector |  | - Tangent Space Vector |   | - Tangent Space Vector    |                   
  +-----------+------------+  +-----------+------------+   +-------------+-------------+                   
              |                            |                             |                                 
              +----------------------------+-----------------------------+                                 
                                           |                                                               
                                           v (Apache Arrow Flight / Shared Tangent Vectors)                
  +-----------------------------------------------------------------------------------------------------+  
  | Aggregator & Edge Inference Engine (Master Node / Edge GPU Coral TPU)                               |  
  | - Geometric Fréchet Mean Estimation & Riemannian Tangent Space Alignment                           |  
  | - Lightweight Edge ML Classifier (ONNX Runtime / Quantized EEGNet)                                  |  
  | - Real-Time Psychological Profile Prediction (Jungian E/I, T/F, S/N)                                |  
  +-----------------------------------------------------------------------------------------------------+  
```

1.  **Hardware Specifications**:
    *   **Master Node**: Raspberry Pi 5 (8GB LPDDR4X RAM, Quad-core ARM Cortex-A76 @ 2.4 GHz) equipped with a PCIe NVMe M.2 SSD HAT for high-throughput I/O.
    *   **Worker Nodes ($2 \dots N$)**: Raspberry Pi 4B (4GB/8GB RAM, Quad-core Cortex-A72 @ 1.8 GHz) or Pi 5 units powered via Power-over-Ethernet (PoE+ HATs) or a dedicated multi-port 5V/4A DC bus.
    *   **Interconnect**: Unmanaged 8-port Gigabit Ethernet switch forming an isolated local subnet (`192.168.42.0/24`) with strict air-gapping (no WAN uplink).
2.  **Distributed Edge Software Framework**:
    *   **Dask Distributed on ARM64** or **Ray Core**: Native Python distributed computing frameworks that execute directly on 64-bit ARM Linux (Raspberry Pi OS 64-bit / Debian Bookworm) without the high JVM memory footprint of Apache Spark.
    *   **Local High-Velocity Streaming Broker**: **ZeroMQ** or **Eclipse Zenoh** (zero-copy, microsecond-latency pub/sub broker optimized for embedded robotics and edge clusters), streaming windowed EEG packets from the ingestion node to worker nodes.
    *   **Zero-Copy Inter-Node Serialization**: **Apache Arrow Flight** to transfer preprocessed multi-channel covariance tensors between worker Pis and the master node with minimal serialization overhead.

### 8.2 Parallel Decomposition Paradigms

The edge cluster handles the computational bottlenecks of EEG processing via two complementary parallel paradigms:

#### A. Data-Parallel Subject and Window Sharding
*   Raw continuous EEG streams or archived batch files from the LEMON ($N=216$) or AMIGOS ($N=40$) datasets are divided across the $N$ Raspberry Pi nodes.
*   Each worker node executes localized, CPU-intensive signal processing independently:
    1.  **Bandpass Filtering**: Vectorized IIR/FIR Chebyshev filtering across channels.
    2.  **Artifact Subspace Reconstruction (ASR)**: Rolling PCA thresholding to eliminate transient motion artifacts.
    3.  **Covariance Tensor Extraction**: Computing empirical channel-by-channel covariance matrices ($C_i = \frac{1}{T-1} X X^T$) for every 2-second sliding window.
*   Because each time window or subject is mathematically independent during spatial filtering and covariance estimation, this phase achieves **embarrassingly parallel execution**.

#### B. Pipeline Parallelism for Streaming BCI
For continuous real-time classification from a live BCI stream (e.g., 14-channel Emotiv EPOC at 128 Hz):
*   **Stage 1 (Node 1)**: Ingestion, notch filtering (50/60 Hz line noise), and sliding-window buffering.
*   **Stage 2 (Node 2)**: Online ASR artifact rejection and bad channel interpolation.
*   **Stage 3 (Node 3)**: Spectral power band extraction (Theta, Alpha, Beta) and Phase-Locking Value (PLV) calculation.
*   **Stage 4 (Master Node)**: Riemannian Tangent Space projection and Quantized ONNX neural network inference, outputting real-time Jungian profile logits.

#### C. Federated Edge Learning (Neuro-Privacy Preservation)
*   Utilizing **Flower (`flwr.ai`)** on the Pi cluster:
    *   Each Raspberry Pi acts as an isolated edge client representing an individual subject or clinic cohort.
    *   Worker nodes train local classifiers (e.g., Ridge Regression on Riemannian tangent space vectors or local EEGNet weights) exclusively on their local data partition.
    *   Only model weight updates ($\Delta W$) or tangent projection gradients are transmitted to the master aggregator via Federated Averaging (`FedAvg`).
    *   Raw brain signals never leave the physical memory of the worker node, guaranteeing cryptographic-level privacy compliance.

### 8.3 Formal Edge Big Data Hypothesis & Scaling Model

*   **Hypothesis $H_{\text{Edge}}$**:  
    $$\text{A distributed edge pipeline deployed across an air-gapped } N\text{-node Raspberry Pi cluster achieves}$$  
    $$\text{near-linear speedup } S(N) \ge 0.85 N \text{ for high-density EEG artifact reconstruction and covariance mapping,}$$  
    $$\text{maintaining end-to-end processing latency } \tau_{\text{pipeline}} < 500\text{ ms per 2-second window for } N \ge 4\text{ nodes.}$$

*   **Amdahl’s Law and Weak Scaling Model**:
    *   Let $P$ be the parallelizable fraction of the EEG feature extraction pipeline (filtering, ASR, FFT, covariance estimation; estimated at $P \approx 0.92$), and $S = 1 - P \approx 0.08$ be the serial fraction (master aggregation, Fréchet mean estimation, cluster scheduling).
    *   Theoretical maximum speedup according to Amdahl's Law:
        $$S_{\text{max}}(N) = \frac{1}{(1 - P) + \frac{P}{N}} = \frac{1}{0.08 + \frac{0.92}{N}}$$
    *   For $N = 2$: $S(2) = 1.85\times$ (Parallel Efficiency $E = 92.5\%$).
    *   For $N = 4$: $S(4) = 3.23\times$ (Parallel Efficiency $E = 80.8\%$).
    *   For $N = 8$: $S(8) = 5.13\times$ (Parallel Efficiency $E = 64.1\%$).

### 8.4 Empirical Benchmarking Metrics for the Course Project

To satisfy the rigorous computational evaluation required in a doctoral Big Data Analytics course, the project will benchmark:
1.  **Horizontal Scale-Up & Speedup ($S(N)$)**: Execution wall-clock time for processing 100 subject sessions across $N \in \{1, 2, 4, \dots\}$ Pi worker nodes.
2.  **Streaming Pipeline Latency ($\tau$)**: Microsecond-accurate instrumentation measuring end-to-end latency from raw window arrival to psychological classification output.
3.  **Memory Footprint & Thermal Throttling**: Continuous telemetry monitoring CPU temperature, throttling events (`vcgencmd get_throttled`), and memory utilization to ensure the pipeline operates sustainably within the Pi's 4GB/8GB RAM boundary.
4.  **Communication Overhead**: Network I/O throughput across the Gigabit switch using `iperf3` and Apache Arrow serialization profiling to quantify inter-node communication bottlenecks.

---

## 9. Translational BCI Roadmap: From High-Density Lab Arrays to Consumer Headsets

A critical goal of the research is determining whether psychological profiles learned from 62–256 channel clinical systems can be classified using low-cost, portable BCI hardware.

```
+------------------------------------+------------------------------------+------------------------------------+
| 62-Channel Array (MPI LEMON)       | Spatial Subsampling / Selection    | 14-Channel Consumer BCI (AMIGOS)   |
| Channels: Fp1, Fp2, F3, F4, C3,    | - Lasso Feature Sparsification     | Channels: AF3, F7, F3, FC5, T7,    |
| C4, P3, P4, O1, O2, F7, F8, etc.   | - Genetic Channel Selection        | P7, O1, O2, P8, T8, FC6, F4, F8,   |
| High Spatial Resolution            | - Anatomical Electrode Mapping     | AF4 (Emotiv EPOC montage)          |
+------------------------------------+------------------------------------+------------------------------------+
                                                        |
                                                        v
                                     +------------------------------------+
                                     | Domain Adaptation & Alignment      |
                                     | - Riemannian Procrustes Alignment  |
                                     | - Correlation Alignment (CORAL)    |
                                     | - Noise Tolerance Regularization   |
                                     +------------------------------------+
```

1.  **Electrode Channel Selection**:
    *   Apply Sparse Group Lasso and recursive feature elimination (RFE) on the 62-channel LEMON dataset to identify the minimal subset of channels retaining $>90\%$ of classification performance.
    *   Map the optimal subset directly to standard 14-channel (Emotiv EPOC: AF3, F7, F3, FC5, T7, P7, O1, O2, P8, T8, FC6, F4, F8, AF4) or 4-channel (Muse: TP9, AF7, AF8, TP10) configurations.
2.  **Domain Adaptation and Transfer Learning**:
    *   Train foundation feature extractors on the large-scale LEMON / HBN datasets.
    *   Apply **Riemannian Procrustes Analysis** and Deep CORAL (Correlation Alignment) to align the covariance distributions between wet laboratory electrodes and dry/saline consumer BCI sensors.
    *   Validate transfer performance directly on the AMIGOS and ASCERTAIN datasets.

---

## 10. PhD Project Implementation Roadmap & Milestones

The following timeline details the proposed execution plan across a standard doctoral semester term:

| Phase | Milestone Name | Weeks | Key Deliverables & Computational Activities |
|:---:|:---|:---:|:---|
| **1** | **Data Acquisition & Infrastructure Setup** | Weeks 1–3 | - Download MPI-Leipzig LEMON (`ds000221`) EEG and phenotype archives via GWDG FTP / OpenNeuro.<br>- Assemble 2-to-$N$ Raspberry Pi cluster with Gigabit switch and flash 64-bit OS.<br>- Configure Dask Distributed / Ray Core environment across Pi nodes and verify interconnect bandwidth. |
| **2** | **Distributed Edge Preprocessing Pipeline** | Weeks 4–6 | - Implement distributed filtering, resampling, and windowing sharded across Pi workers.<br>- Benchmark parallel Artifact Subspace Reconstruction (ASR) on ARM64.<br>- Quantify speedup $S(N)$ and parallel efficiency $E(N)$ across node counts. |
| **3** | **Biomarker Extraction & Manifold Modeling** | Weeks 7–9 | - Compute Frontal Alpha Asymmetry (FAA), Theta/Beta Ratios (TBR), and canonical microstates A–D.<br>- Compute windowed covariance matrices and project onto Riemannian Tangent Space.<br>- Implement zero-copy tensor transfer via Apache Arrow Flight. |
| **4** | **Distributed Machine Learning & Deep Learning** | Weeks 10–12 | - Train baseline regularized classifiers (ElasticNet, SVM, XGBoost) on Big Five / Jungian dichotomies.<br>- Benchmark lightweight quantized EEGNet on Pi nodes using ONNX Runtime.<br>- Test federated model averaging (Flower `flwr.ai`) across isolated Pi workers. |
| **5** | **BCI Subsampling & Hardware Transfer Benchmark** | Weeks 13–14 | - Subsample 62-channel models to 14-channel (Emotiv) and 4-channel (Muse) montages.<br>- Benchmark cross-dataset generalization using AMIGOS and ASCERTAIN datasets.<br>- Measure real-time streaming pipeline latency $\tau$ under simulated live BCI feeds. |
| **6** | **Thesis Synthesis & Final Report** | Weeks 15–16 | - Compile horizontal scaling curves, thermal profiles, and classification accuracy matrices.<br>- Complete final PhD term project manuscript and open-source reproducibility repo. |

---

## 11. Primary Literature Citations & Repository Accession Records

1.  **MPI-Leipzig Mind-Brain-Body LEMON Dataset Descriptor**:  
    Babayan, A., Erbey, M., Kumral, D., Salchow, S. C., Ribeiro, A. G., Engelhardt, M., ... & Villringer, A. (2019). *A mind-brain-body dataset of MRI, EEG, cognition, emotion, and peripheral physiology in young and old adults.* **Scientific Data**, 6, 180308.  
    DOI: [10.1038/sdata.2018.308](https://doi.org/10.1038/sdata.2018.308) | OpenNeuro Accession: `ds000221` | FTP: `https://ftp.gwdg.de/pub/misc/MPI-Leipzig_Mind-Brain-Body-LEMON/`
2.  **Resting-State EEG and Trait Anxiety (256-Channel Dataset)**:  
    Shalamberidze, T., Nash, K., & Caplan, J. B. (2025). *Resting-state EEG and trait anxiety.* **Imaging Neuroscience**, 3, 1–24.  
    DOI: [10.1162/IMAG.a.44](https://doi.org/10.1162/IMAG.a.44) | OpenNeuro Accession: `ds007609`
3.  **Child Mind Institute Healthy Brain Network (HBN)**:  
    Alexander, L. M., Escalera, J., Ai, L., Andreotti, C., Febre, K., Bellefluer, B., ... & Milham, M. P. (2017). *An open access resource for analysis of brain development and disorders.* **Scientific Data**, 4(1), 170181.  
    DOI: [10.1038/sdata.2017.181](https://doi.org/10.1038/sdata.2017.181) | S3 URI: `s3://fcp-indi/data/Projects/HBN/EEG/`
4.  **AMIGOS Multimodal Dataset for Personality and Affect**:  
    Miranda-Correa, J. A., Abadi, M. K., Sebe, N., & Patras, I. (2021). *AMIGOS: A dataset for affect, personality and mood research on individuals and groups.* **IEEE Transactions on Affective Computing**, 12(2), 479–493.  
    DOI: [10.1109/TAFFC.2018.2884469](https://doi.org/10.1109/TAFFC.2018.2884469)
5.  **ASCERTAIN Multimodal Implicit Personality Database**:  
    Subramanian, R., Wache, J., Abadi, M. K., Vieriu, R. L., Winkler, S., & Sebe, N. (2018). *ASCERTAIN: Emotion and personality recognition using commercial sensors.* **IEEE Transactions on Affective Computing**, 9(2), 147–160.  
    DOI: [10.1109/TAFFC.2016.2625250](https://doi.org/10.1109/TAFFC.2016.2625250)
6.  **SRM Resting-State EEG Dataset**:  
    Hatlestad-Hall, C., Rygvold, T. W., & Andersson, S. (2022). *BIDS-structured resting-state electroencephalography (EEG) data extracted from an experimental paradigm.* **Data in Brief**, 45, 108647.  
    DOI: [10.1016/j.dib.2022.108647](https://doi.org/10.1016/j.dib.2022.108647) | OpenNeuro Accession: `ds003775`
7.  **Frontal Alpha Asymmetry and Approach/Withdrawal Motivation**:  
    Davidson, R. J. (2004). *What does the brain core of vitality tell us about emotion, motivation and personality?* **Psychophysiology**, 41(2), 171–184.  
    Harmon-Jones, E., Gable, P. A., & Peterson, C. K. (2010). *The role of asymmetric frontal cortical activity in emotion-related phenomena: A review and update.* **Biological Psychology**, 84(3), 451–462.
8.  **EEG Microstates in Cognitive and Affective Neuroscience**:  
    Michel, C. M., & Koenig, T. (2018). *EEG microstates as a tool for studying the temporal dynamics of whole-brain neuronal networks: A review.* **NeuroImage**, 180, 577–593.  
    Schiller, B., Gianotti, L. R., Baumgartner, T., & Knoch, D. (2020). *Clocking the mind: A systematic review of microstate analysis in personality and social neuroscience.* **Frontiers in Neuroscience**, 14, 614.
9.  **Riemannian Geometry and Covariance Classifiers for BCI**:  
    Barachant, A., Bonnet, S., Congedo, M., & Jutten, C. (2012). *Multiclass brain-computer interface classification by Riemannian geometry.* **IEEE Transactions on Biomedical Engineering**, 59(4), 920–928.  
    Congedo, M., Barachant, A., & Bhatia, R. (2017). *Riemannian geometry for EEG-based brain-computer interfaces; a primer and a review.* **Brain-Computer Interfaces**, 4(3), 155–174.
10. **Deep Learning for Scalable EEG Classification**:  
    Lawhern, V. J., Solon, A. J., Waytowich, N. R., Gordon, S. M., Hung, C. P., & Lance, B. J. (2018). *EEGNet: a compact convolutional neural network for EEG-based brain–computer interfaces.* **Journal of Neural Engineering**, 15(5), 056013.
11. **Edge Computing and Bramble Clusters for IoT / Biosignal Processing**:  
    Tso, F. P., White, D. R., Jouet, S., Singer, J., & Pezaros, D. P. (2013). *The Glasgow Raspberry Pi Cloud: A low cost infrastructure for cloud computing research and education.* In **2013 IEEE 33rd International Conference on Distributed Computing Systems Workshops** (pp. 390–395).  
    DOI: [10.1109/ICDCSW.2013.25](https://doi.org/10.1109/ICDCSW.2013.25)
12. **Federated Learning for Privacy-Preserving Biosignal Analytics**:  
    Beutel, D. J., Topal, T., Mathur, A., Qiu, X., Fernandez-Marques, J., Gao, Y., ... & Lane, N. D. (2020). *Flower: A friendly federated learning research framework.* **arXiv preprint arXiv:2007.14390**.

