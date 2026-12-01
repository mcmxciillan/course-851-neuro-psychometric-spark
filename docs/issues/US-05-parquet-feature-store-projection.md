### US-05: Columnar Apache Parquet Feature Store & Composite Projection Repository
**As a** Big Data Architect | **I want to** persist extracted spectral and Riemannian tangent features into Snappy-compressed, partitioned Apache Parquet tables | **So that** multi-fold Spark MLlib training reads a single cached projection without recomputing expensive $O(C^2)$ signal transformations.

#### Acceptance Criteria:
- [ ] **AC-1**: Given extracted window feature records across the cohort, When `FeatureStoreRepository.commit_parquet()` runs, Then it writes a schema-validated Spark DataFrame (`subject_id`, `window_idx`, `condition`, `faa`, `tbr`, `spectral_vec`, `riemannian_vec`, `label`) to Snappy-compressed Parquet.
- [ ] **AC-2**: Given a Parquet read request for MLlib training, When `FeatureStoreRepository.load_subject_grouped_dataset()` executes, Then it performs a single composite read and caches the DataFrame in Spark memory (`MEMORY_AND_DISK`), eliminating N+1 subject file queries.
- [ ] **AC-3**: Given storage telemetry collection is enabled, When Parquet persistence finishes, Then the repository records exact raw-to-Parquet compression ratios and write throughput for Report Table I.
