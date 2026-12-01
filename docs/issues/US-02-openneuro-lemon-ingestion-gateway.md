### US-02: OpenNeuro MPI-Leipzig LEMON BIDS Ingestion & Median-Split Ground Truth Gateway
**As a** Computational Neuroscientist | **I want to** ingest 62-channel BIDS EEG recordings and NEO-FFI Extraversion scores from the MPI-Leipzig LEMON (`ds000221`) dataset via an anti-corruption gateway | **So that** subjects are deterministically labeled into balanced Introvert (`0`) and Extravert (`1`) classes with zero PII leakage.

#### Acceptance Criteria:
- [ ] **AC-1**: Given the LEMON `participants.tsv` and NEO-FFI behavioral tables, When `LemonDatasetGateway.load_cohort_metadata()` runs, Then it computes the exact cohort median on `NEO_FFI_Extraversion` and assigns binary labels $y_i \in \{0, 1\}$ with verified pseudonymized IDs (`sub-XXXXXX`).
- [ ] **AC-2**: Given a missing or corrupted BIDS recording file or network timeout on OpenNeuro/GWDG, When `LemonDatasetGateway.fetch_subject_recording()` executes, Then it retries with exponential backoff and raises a typed `DatasetIngestionError` on checksum mismatch.
- [ ] **AC-3**: Given `FakeLemonDatasetGateway` is used in anchor tests, When synthetic 62-channel 250 Hz cohorts are generated, Then Extravert recordings exhibit a ground-truth positive Frontal Alpha Asymmetry ($\text{FAA} > 0$) and Introvert recordings exhibit elevated Theta/Beta Ratio ($\text{TBR}$).
