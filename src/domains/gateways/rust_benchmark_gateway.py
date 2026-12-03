"""Tier 4 Anti-Corruption Gateway: Self-Contained Pure-Rust Edge Node Benchmark & Parity Runner."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil
import subprocess
import numpy as np


@dataclass(frozen=True)
class RustParityFeatureOutput:
    """Single-epoch spectral + Riemannian SPD tangent output produced by the Rust binary."""

    faa_index: float
    frontal_tbr: float
    shrinkage_lambda: float
    min_eigenvalue: float
    band_powers: list[float]
    tangent_vector: list[float]


@dataclass(frozen=True)
class RustStreamingBenchmarkMetrics:
    """Throughput, tail latency (p50/p99), and peak RSS memory telemetry from Rust streaming run."""

    n_windows: int
    total_wall_ms: float
    windows_per_sec: float
    p50_latency_ms: float
    p99_latency_ms: float
    peak_rss_mb: float


class FakeRustEdgeGateway:
    """Deterministic in-memory test fake for offline reporting unit tests (<1ms, zero cargo calls)."""

    @staticmethod
    def run_streaming_benchmark(n_windows: int = 100) -> RustStreamingBenchmarkMetrics:
        return RustStreamingBenchmarkMetrics(
            n_windows=n_windows,
            total_wall_ms=round(n_windows * 0.42, 4),
            windows_per_sec=2380.95,
            p50_latency_ms=0.41,
            p99_latency_ms=0.58,
            peak_rss_mb=6.4,
        )


class RustEdgeBenchmarkGateway:
    """
    Compiles and invokes the zero-dependency Rust engine (`benchmarks/rust_edge_node`)
    under air-gapped local execution to measure numerical parity and native streaming telemetry.
    """

    BINARY_NAME = "mandalauraux_rust_edge_bench"

    @classmethod
    def _resolve_cargo_bin(cls) -> str:
        found = shutil.which("cargo")
        if found:
            return found
        fallback = Path.home() / ".cargo" / "bin" / "cargo"
        if fallback.exists():
            return str(fallback)
        raise RuntimeError("Rust `cargo` toolchain not found on PATH or ~/.cargo/bin/cargo.")

    @classmethod
    def ensure_release_binary(cls, rust_crate_dir: Path) -> Path:
        bin_path = rust_crate_dir / "target" / "release" / cls.BINARY_NAME
        src_main = rust_crate_dir / "src" / "main.rs"
        if bin_path.exists() and bin_path.stat().st_mtime >= src_main.stat().st_mtime:
            return bin_path

        cargo = cls._resolve_cargo_bin()
        env = dict(os.environ)
        cargo_dir = str(Path(cargo).parent)
        env["PATH"] = f"{cargo_dir}:{env.get('PATH', '')}"
        subprocess.run(
            [cargo, "build", "--release", "--manifest-path", str(rust_crate_dir / "Cargo.toml")],
            check=True,
            env=env,
            capture_output=True,
            text=True,
        )
        return bin_path

    @classmethod
    def compute_epoch_features_rust(
        cls,
        rust_crate_dir: Path,
        epoch: np.ndarray,
        fs: float,
        work_dir: Path,
    ) -> RustParityFeatureOutput:
        """Executes single-epoch DSP + SPD tangent extraction in native Rust for parity checks."""
        bin_path = cls.ensure_release_binary(rust_crate_dir)
        work_dir.mkdir(parents=True, exist_ok=True)
        in_bin = work_dir / "rust_parity_in.bin"
        out_json = work_dir / "rust_parity_out.json"

        n_channels, n_samples = epoch.shape
        contiguous = np.ascontiguousarray(epoch, dtype="<f8")
        in_bin.write_bytes(contiguous.tobytes())

        subprocess.run(
            [
                str(bin_path),
                "parity",
                str(in_bin),
                str(n_channels),
                str(n_samples),
                str(float(fs)),
                str(out_json),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        payload = json.loads(out_json.read_text(encoding="utf-8"))
        return RustParityFeatureOutput(
            faa_index=float(payload["faa_index"]),
            frontal_tbr=float(payload["frontal_tbr"]),
            shrinkage_lambda=float(payload["shrinkage_lambda"]),
            min_eigenvalue=float(payload["min_eigenvalue"]),
            band_powers=[float(v) for v in payload["band_powers"]],
            tangent_vector=[float(v) for v in payload["tangent_vector"]],
        )

    @classmethod
    def apply_car_and_sos_filter_rust(
        cls,
        rust_crate_dir: Path,
        raw_eeg: np.ndarray,
        sos_bundle: dict[str, np.ndarray],
        work_dir: Path,
    ) -> np.ndarray:
        """Executes CAR + zero-phase Butterworth bandpass & 50 Hz notch SOS filtering in Rust."""
        bin_path = cls.ensure_release_binary(rust_crate_dir)
        work_dir.mkdir(parents=True, exist_ok=True)
        in_bin = work_dir / "rust_filt_in.bin"
        notch_bin = work_dir / "rust_notch_sos.bin"
        bp_bin = work_dir / "rust_bp_sos.bin"
        out_bin = work_dir / "rust_filt_out.bin"

        n_channels, n_samples = raw_eeg.shape
        in_bin.write_bytes(np.ascontiguousarray(raw_eeg, dtype="<f8").tobytes())
        notch_bin.write_bytes(np.ascontiguousarray(sos_bundle["notch_sos"], dtype="<f8").tobytes())
        bp_bin.write_bytes(np.ascontiguousarray(sos_bundle["bandpass_sos"], dtype="<f8").tobytes())

        subprocess.run(
            [
                str(bin_path),
                "filter_parity",
                str(in_bin),
                str(notch_bin),
                str(bp_bin),
                str(n_channels),
                str(n_samples),
                str(out_bin),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        return np.frombuffer(out_bin.read_bytes(), dtype="<f8").reshape((n_channels, n_samples)).copy()

    @classmethod
    def run_streaming_benchmark(
        cls,
        rust_crate_dir: Path,
        epochs: list[np.ndarray],
        fs: float,
        work_dir: Path,
        sos_bundle: dict[str, np.ndarray] | None = None,
    ) -> RustStreamingBenchmarkMetrics:
        """Benchmarks native Rust streaming throughput, p50/p99 latency, and peak RSS memory."""
        bin_path = cls.ensure_release_binary(rust_crate_dir)
        work_dir.mkdir(parents=True, exist_ok=True)
        in_bin = work_dir / "rust_bench_in.bin"
        out_json = work_dir / "rust_bench_out.json"

        stacked = np.ascontiguousarray(np.stack(epochs, axis=0), dtype="<f8")
        n_epochs, n_channels, n_samples = stacked.shape
        in_bin.write_bytes(stacked.tobytes())

        cmd = [
            str(bin_path),
            "bench",
            str(in_bin),
            str(n_epochs),
            str(n_channels),
            str(n_samples),
            str(float(fs)),
            str(out_json),
        ]
        if sos_bundle is not None:
            notch_bin = work_dir / "rust_bench_notch_sos.bin"
            bp_bin = work_dir / "rust_bench_bp_sos.bin"
            notch_bin.write_bytes(np.ascontiguousarray(sos_bundle["notch_sos"], dtype="<f8").tobytes())
            bp_bin.write_bytes(np.ascontiguousarray(sos_bundle["bandpass_sos"], dtype="<f8").tobytes())
            cmd.extend([str(notch_bin), str(bp_bin)])

        subprocess.run(cmd, check=True, capture_output=True, text=True)
        payload = json.loads(out_json.read_text(encoding="utf-8"))
        return RustStreamingBenchmarkMetrics(
            n_windows=int(payload["n_windows"]),
            total_wall_ms=float(payload["total_wall_ms"]),
            windows_per_sec=float(payload["windows_per_sec"]),
            p50_latency_ms=float(payload["p50_latency_ms"]),
            p99_latency_ms=float(payload["p99_latency_ms"]),
            peak_rss_mb=float(payload["peak_rss_mb"]),
        )
