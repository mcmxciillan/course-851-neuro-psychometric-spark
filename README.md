# Distributed Neuro-Psychometric Big Data Analytics (COMP 851)

**Author & Team Lead**: Corey McMillan (Ph.D. Student, North Carolina A&T State University)  
**Stack**: Python 3.12, Apache Spark 3.5+ / PySpark (RDD `mapPartitions`, Associative Fixed-Point `treeAggregate`, Snappy Parquet, Spark MLlib), Docker Compose Multi-Node Edge Cluster (`1` Master + `3` Workers), Zero-Dependency Pure-Rust Edge Benchmark (`benchmarks/rust_edge_node`)  
**Dataset**: MPI-Leipzig Mind-Brain-Body (LEMON) — OpenNeuro `ds000221` (62-channel scalp EEG @ 250 Hz + NEO-FFI & BIS/BAS Psychometrics)

---

## Overview

This repository implements an end-to-end, privacy-preserving **5-Tier Deep Seam Big Data Analytics** platform that decodes Jungian personality profiles (`Extraversion/Introversion`, `Thinking/Feeling`, `Intuition/Sensing`, and continuous `BIS/BAS` motivation scores) from high-density resting-state scalp EEG using **Apache Spark**, benchmarked empirically against a self-contained **pure-Rust streaming edge engine**.

### Key Deliverables in This Repository
- **5-Page IEEE Conference Report**: [`Course_851_IEEE_5Page_Report.pdf`](Course_851_IEEE_5Page_Report.pdf) ([Markdown](Course_851_IEEE_5Page_Report.md))
- **Final Animated NCAT Slide Deck**: [`Course_851_Final_Presentation.pptx`](Course_851_Final_Presentation.pptx)
- **Spoken-Voice Presentation Teleprompter**: [`final-presentation-script.html`](final-presentation-script.html)
- **Interactive Client-Side Research Showcase**: [`course-851-interactive-showcase.html`](course-851-interactive-showcase.html)
- **Architecture Blueprint & Glossary**: [`docs/specs/ARCHITECTURE-SPEC.md`](docs/specs/ARCHITECTURE-SPEC.md), [`GLOSSARY.md`](GLOSSARY.md), and [`architecture-dashboard.html`](architecture-dashboard.html)

---

## Architecture Highlights (5-Tier Deep Seam Model)

| Tier | Location | Core Responsibility |
| :--- | :--- | :--- |
| **1. Thin CLI Adapters** | `scripts/` (`<30` lines each) | `fetch_lemon_cohort.py`, `run_cluster_pipeline.py`, `run_edge_comparison.py`, `compile_ieee_report.py`, `compile_presentation.py` |
| **2. Dual Policy Guard** | `src/domains/guard/` | Separates read-only OpenNeuro/INDI/GWDG ingest allowlist from 100% air-gapped biometric compute; enforces BIDS `sub-XXXXXX` pseudonymization & `2 vCPU / 2 GB RAM` edge caps |
| **3. Deep Domain Modules** | `src/domains/{dsp,riemannian,mllib}/` | `VEOG` blink regression (`>20 dB`), sliding-window ASR (`>85%` retention), $1/f^\chi$ aperiodic PSD split, 4-state EEG Microstates (`A–D`), Ledoit-Wolf SPD + associative `RDD.treeAggregate` fold-isolated Fréchet whitening (`0.0` validation leakage), Nested Subject-Wise MLlib CV, and 1,000x subject permutations with Holm-Bonferroni correction |
| **4. Anti-Corruption Gateways** | `src/domains/gateways/` | Zero-MNE binary BrainVision (`.vhdr/.vmrk/.eeg`) & EEGLAB (`.set/.fdt`) streaming, dual-mode Docker Spark Standalone + REST telemetry, and pure-Rust benchmark runner (`benchmarks/rust_edge_node`) |
| **5. Headless State & Renderers** | `src/domains/reporting/` | 300-DPI scalp topomaps & trade-off figures, 5-page IEEE PDF compiler, interactive HTML showcase, and animated `.pptx` presentation builder |

---

## Empirical Highlights

- **Multi-Node Spark Scaling**: `25.62s` (1 worker) $\to$ `15.07s` (2 workers, `1.70x` speedup, `85.0%` efficiency) $\to$ `11.49s` (3 workers, `2.23x` speedup, `74.3%` efficiency); Stage 2–3 `RDD.mapPartitions` DSP + SPD extraction accelerates `2.63x` (`5.04s` $\to$ `1.92s`).
- **PySpark Batch vs. Pure-Rust Edge**: Cross-language $L_2$ parity verified within $\le 10^{-5}$; 3-worker Spark reaches `581.25 windows/s` batch throughput while single-thread zero-GC Rust achieves **`5.19 ms` $p_{50}$ / `7.36 ms` $p_{99}$** streaming latency with **`15.55x` lower peak RSS memory** (`58.66 MB` vs. `912.0 MB`).
- **Automated Quality Gates**: **26/26 Pillar 8 Anchor Truth Tests passing at `91.44%` domain coverage** (`>= 90%` bar enforced).

---

## Reproducibility Quickstart

```bash
# 1. Create Python 3.12 environment
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python pyspark numpy scipy "pandas<3.0" pyarrow matplotlib scikit-learn python-pptx pytest pytest-cov

# 2. Run all 26 Pillar 8 Anchor Truth Tests (>=90% coverage gate)
PYTHONPATH=. .venv/bin/pytest tests/anchor/ --cov=src/domains --cov-fail-under=90

# 3. Fetch allowlisted OpenNeuro ds000221 metadata (48-subject default cap)
PYTHONPATH=. .venv/bin/python scripts/fetch_lemon_cohort.py --max-subjects 48

# 4. Run Spark cluster pipeline & pure-Rust comparative benchmark
PYTHONPATH=. .venv/bin/python scripts/run_cluster_pipeline.py
PYTHONPATH=. .venv/bin/python scripts/run_edge_comparison.py --n-windows 120

# 5. Recompile 5-Page IEEE PDF, Interactive Showcase, and Animated PPTX Presentation
PYTHONPATH=. .venv/bin/python scripts/compile_ieee_report.py
PYTHONPATH=. .venv/bin/python scripts/compile_presentation.py

# Optional: Launch containerized 1-Master + 3-Worker Spark Edge Cluster
docker compose up --build -d
```
