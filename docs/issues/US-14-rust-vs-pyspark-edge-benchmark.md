### US-14: Self-Contained Rust (`benchmarks/rust_edge_node`) vs. PySpark Edge Benchmark
**As a** Systems & Thesis Architect | **I want to** benchmark a self-contained pure-Rust DSP + Ledoit-Wolf SPD engine (`benchmarks/rust_edge_node`) against our containerized PySpark cluster under identical `2 vCPU / 2 GB RAM` limits via `scripts/run_edge_comparison.py` | **So that** we empirically quantify JVM/Python shuffle & serialization overhead versus zero-GC native streaming execution.

#### Acceptance Criteria:
- [ ] **AC-1**: Given `benchmarks/rust_edge_node` is compiled with `cargo build --release`, When `RustEdgeBenchmarkGateway.run_benchmark()` processes the exact same 62-channel binary epochs as PySpark (`1, 2, 3` workers), Then it records throughput ($\text{windows/sec}$), $p_{50}/p_{99}$ epoch latency ($\text{ms}$), and peak RSS memory ($\text{MB}$).
- [ ] **AC-2**: Given identical 62-channel test waveforms in `tests/anchor/test_rust_numerical_parity.py`, When processed by both Rust and Python (`DspModule` + `RiemannianModule`), Then extracted $\text{FAA}$, $\text{TBR}$, and SPD tangent vectors match within $\le 10^{-5}$ relative $L_2$ error.
- [ ] **AC-3**: Given unit tests run without invoking `cargo`, When `FakeRustEdgeGateway` is injected, Then `BenchmarkReportStateModel` computes comparative efficiency ratios deterministically in `<1 second`.
