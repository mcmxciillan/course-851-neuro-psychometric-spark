### US-06: Leakage-Free Subject-Wise Spark MLlib Classification Pipeline
**As a** Principal Investigator | **I want to** train and evaluate Spark MLlib Logistic Regression, Random Forest, and Gradient-Boosted Tree classifiers using strict Subject-Wise Group Cross-Validation | **So that** binary Introvert vs. Extravert classification metrics reflect genuine cross-subject generalization with zero window-level temporal leakage.

#### Acceptance Criteria:
- [ ] **AC-1**: Given the cached Parquet feature DataFrame, When `MllibClassifierModule.run_subject_wise_cv(k_folds=5)` executes, Then it constructs a Spark MLlib `Pipeline` (`VectorAssembler` $\rightarrow$ `StandardScaler` $\rightarrow$ `PCA` $\rightarrow$ Estimator) and evaluates Spectral-Only, Riemannian-Only, and Fused feature sets.
- [ ] **AC-2**: Given any fold $k \in \{1,\dots,K\}$, When train and validation DataFrames are inspected by the anchor guard, Then the intersection of `subject_id` sets between train and validation is strictly empty ($\mathcal{S}_{\text{train}}^{(k)} \cap \mathcal{S}_{\text{val}}^{(k)} = \emptyset$).
- [ ] **AC-3**: Given completed fold evaluations, When `BinaryClassificationEvaluator` computes metrics, Then mean and standard deviation of `ROC-AUC`, `Balanced Accuracy`, `F1-Score`, and wall-clock training time are atomically saved for Report Table II and Figure 2.
