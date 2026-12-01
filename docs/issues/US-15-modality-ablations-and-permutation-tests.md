### US-15: Multi-Modal Ablation Matrix & 1,000-Shuffle Subject Permutation Significance
**As a** Scientific Author | **I want to** execute a systematic 5-modality ablation matrix stratified by `eyes_closed` vs. `eyes_open` and age cohort, backed by 1,000-shuffle subject-level permutation tests with Holm-Bonferroni correction | **So that** every classification and biomarker claim is statistically rigorous and protected against multiple-comparison false positives.

#### Acceptance Criteria:
- [ ] **AC-1**: Given cached multi-modal features, When `MllibClassifierModule.run_ablation_matrix()` executes, Then it evaluates (1) Total Band Power, (2) Periodic + $1/f$ Aperiodic PSD, (3) Microstates `A–D`, (4) Fréchet-Aligned SPD Tangent, and (5) Full Multi-Modal Fusion across `eyes_closed` and `eyes_open`.
- [ ] **AC-2**: Given out-of-fold subject predictions, When `PermutationStats.evaluate(n_permutations=1000)` shuffles labels strictly at the `subject_id` level (never shuffling individual windows independently), Then it computes exact empirical $p$-values, Cohen's $d$, and Holm-Bonferroni adjusted significance flags.
- [ ] **AC-3**: Given pure random noise inputs in `tests/anchor/test_domain_invariants.py`, When `PermutationStats` runs, Then empirical ROC-AUC centers at $0.50 \pm 0.08$ and Holm-Bonferroni correctly rejects false discoveries ($p_{\text{adj}} > 0.05$).
