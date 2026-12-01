### US-04: Regularized Riemannian SPD Covariance & Tangent Space Projection Module
**As a** Machine Learning Researcher | **I want to** compute Ledoit-Wolf regularized $62 \times 62$ Symmetric Positive-Definite (SPD) covariance matrices and project them onto the Riemannian Log-Euclidean tangent space | **So that** spatial cortical connectivity can be classified by linear/tree Spark MLlib models without manifold distortion or singular matrix crashes.

#### Acceptance Criteria:
- [ ] **AC-1**: Given a $62 \times 500$ filtered EEG window $X_w$, When `RiemannianModule.compute_spd_tangent_vector(X_w)` executes, Then it applies Ledoit-Wolf shrinkage $\hat{\Sigma}_w = (1-\lambda)S_w + \lambda \frac{\text{Tr}(S_w)}{62}I_{62}$ and outputs a $1,953$-dimensional upper-triangular Log-Euclidean tangent vector.
- [ ] **AC-2**: Given a rank-deficient or collinear EEG window where sample covariance $S_w$ is singular, When shrinkage regularization is applied, Then the minimum eigenvalue satisfies $\lambda_{\min}(\hat{\Sigma}_w) \ge 10^{-6} > 0$ with zero `NaN` or `Inf` values.
- [ ] **AC-3**: Given an anchor property test across 100 random multi-channel windows, When tangent space projection and inverse exponential mapping are applied, Then matrix symmetry and positive-definiteness invariants hold 100% of the time.
