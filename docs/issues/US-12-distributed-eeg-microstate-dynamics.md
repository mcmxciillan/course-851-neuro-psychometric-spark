### US-12: Distributed 4-State Canonical EEG Microstate (`A–D`) Markov Dynamics
**As a** Cognitive Neuroscientist | **I want to** extract canonical resting-state EEG microstate (`A, B, C, D`) Global Field Power (GFP) peaks, coverage, duration, occurrence rate, GEV, and $4 \times 4$ Markov transition probabilities in PySpark | **So that** fast millisecond-scale cortical network switching complements stationary spectral and covariance features.

#### Acceptance Criteria:
- [ ] **AC-1**: Given training-fold EEG recordings, When `MicrostateAnalyzer.fit_templates()` runs on GFP local maxima using polarity-invariant modified $k$-means ($K=4$), Then canonical templates `A, B, C, D` are broadcast via `sc.broadcast()` to extract a 28-dimensional microstate feature vector per epoch.
- [ ] **AC-2**: Given a sign-inverted scalp topography $-\mathbf{v}(t)$, When assigned to microstate templates `A–D`, Then polarity-invariant spatial correlation assigns the exact same microstate label as $+\mathbf{v}(t)$.
- [ ] **AC-3**: Given any valid multi-state epoch sequence, When non-self Markov transition probabilities $P_{i \to j}$ ($i \neq j$) are computed, Then every active state's outgoing row sums strictly to $1.0 \pm 10^{-6}$ in `tests/anchor/test_domain_invariants.py`.
