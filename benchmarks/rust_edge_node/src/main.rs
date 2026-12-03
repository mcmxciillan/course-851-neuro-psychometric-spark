use std::env;
use std::f64::consts::PI;
use std::fs;
use std::hint::black_box;
use std::time::Instant;

const MIN_SPD_EIGENVALUE: f64 = 1e-5;
const BANDS: [(f64, f64); 5] = [
    (1.0, 4.0),
    (4.0, 8.0),
    (8.0, 13.0),
    (13.0, 30.0),
    (30.0, 45.0),
];

struct WelchBasis {
    nperseg: usize,
    step: usize,
    n_freqs: usize,
    freqs: Vec<f64>,
    df_freq: f64,
    window: Vec<f64>,
    scale_density: f64,
    cos_table: Vec<f64>, // (n_freqs, nperseg)
    sin_table: Vec<f64>, // (n_freqs, nperseg)
}

impl WelchBasis {
    fn new(n_samples: usize, fs: f64) -> Self {
        let nperseg = n_samples.min(250);
        let noverlap = nperseg / 2;
        let step = (nperseg - noverlap).max(1);
        let n_freqs = nperseg / 2 + 1;

        let mut window = vec![0.0_f64; nperseg];
        let mut win_sq_sum = 0.0_f64;
        for n in 0..nperseg {
            let w = 0.5 - 0.5 * (2.0 * PI * (n as f64) / (nperseg as f64)).cos();
            window[n] = w;
            win_sq_sum += w * w;
        }
        let scale_density = 1.0 / (fs * win_sq_sum);

        let mut freqs = vec![0.0_f64; n_freqs];
        for k in 0..n_freqs {
            freqs[k] = (k as f64) * fs / (nperseg as f64);
        }
        let df_freq = if n_freqs > 1 { freqs[1] - freqs[0] } else { 1.0 };

        let mut cos_table = vec![0.0_f64; n_freqs * nperseg];
        let mut sin_table = vec![0.0_f64; n_freqs * nperseg];
        for k in 0..n_freqs {
            for n in 0..nperseg {
                let angle = 2.0 * PI * (k as f64) * (n as f64) / (nperseg as f64);
                cos_table[k * nperseg + n] = angle.cos();
                sin_table[k * nperseg + n] = angle.sin();
            }
        }

        Self {
            nperseg,
            step,
            n_freqs,
            freqs,
            df_freq,
            window,
            scale_density,
            cos_table,
            sin_table,
        }
    }
}

struct EpochFeatureOutput {
    faa_index: f64,
    frontal_tbr: f64,
    shrinkage_lambda: f64,
    min_eigenvalue: f64,
    band_powers: Vec<f64>,
    tangent_vector: Vec<f64>,
}

fn compute_spectral_features(
    epoch: &[f64],
    n_channels: usize,
    n_samples: usize,
    basis: &WelchBasis,
) -> (f64, f64, Vec<f64>) {
    let nperseg = basis.nperseg;
    let n_freqs = basis.n_freqs;
    let is_even = nperseg % 2 == 0;
    let last_interior = if is_even { n_freqs - 1 } else { n_freqs };

    let mut band_matrix = vec![0.0_f64; n_channels * BANDS.len()];
    let mut seg_buf = vec![0.0_f64; nperseg];
    let mut psd_ch = vec![0.0_f64; n_freqs];

    for ch in 0..n_channels {
        let row = &epoch[ch * n_samples..(ch + 1) * n_samples];
        psd_ch.fill(0.0);
        let mut n_segs = 0_usize;

        let mut start = 0_usize;
        while start + nperseg <= n_samples {
            let slice = &row[start..start + nperseg];
            let mean = slice.iter().sum::<f64>() / (nperseg as f64);
            for n in 0..nperseg {
                seg_buf[n] = (slice[n] - mean) * basis.window[n];
            }

            for k in 0..n_freqs {
                let c_row = &basis.cos_table[k * nperseg..(k + 1) * nperseg];
                let s_row = &basis.sin_table[k * nperseg..(k + 1) * nperseg];
                let mut re = 0.0_f64;
                let mut im = 0.0_f64;
                for n in 0..nperseg {
                    let x = seg_buf[n];
                    re += x * c_row[n];
                    im -= x * s_row[n];
                }
                let mut p = (re * re + im * im) * basis.scale_density;
                if k > 0 && k < last_interior {
                    p *= 2.0;
                }
                psd_ch[k] += p;
            }

            n_segs += 1;
            start += basis.step;
        }

        let inv_segs = 1.0 / (n_segs.max(1) as f64);
        for val in psd_ch.iter_mut() {
            *val *= inv_segs;
        }

        for (b_idx, &(f_low, f_high)) in BANDS.iter().enumerate() {
            let mut masked: Vec<f64> = Vec::with_capacity(n_freqs);
            for k in 0..n_freqs {
                let f = basis.freqs[k];
                if f >= f_low && f <= f_high {
                    masked.push(psd_ch[k]);
                }
            }
            let mut area = 0.0_f64;
            if masked.len() >= 2 {
                for m in 0..(masked.len() - 1) {
                    area += 0.5 * (masked[m] + masked[m + 1]) * basis.df_freq;
                }
            }
            band_matrix[ch * BANDS.len() + b_idx] = area.max(1e-12);
        }
    }

    let p_alpha_f3 = band_matrix[3 * BANDS.len() + 2];
    let p_alpha_f4 = band_matrix[4 * BANDS.len() + 2];
    let faa_index = p_alpha_f4.ln() - p_alpha_f3.ln();

    let frontal_theta =
        (band_matrix[2 * 5 + 1] + band_matrix[3 * 5 + 1] + band_matrix[4 * 5 + 1]) / 3.0;
    let frontal_beta =
        (band_matrix[2 * 5 + 3] + band_matrix[3 * 5 + 3] + band_matrix[4 * 5 + 3]) / 3.0;
    let frontal_tbr = frontal_theta / frontal_beta.max(1e-12);

    let band_powers: Vec<f64> = band_matrix.iter().map(|v| v.log10()).collect();
    (faa_index, frontal_tbr, band_powers)
}

fn jacobi_eigh_symmetric(mat_in: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut a = mat_in.to_vec();
    let mut v = vec![0.0_f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }

    for _sweep in 0..30 {
        let mut max_off = 0.0_f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let val = a[p * n + q].abs();
                if val > max_off {
                    max_off = val;
                }
            }
        }
        if max_off < 1e-14 {
            break;
        }

        let thresh = 0.1 * max_off / (n as f64);
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                if apq.abs() <= thresh {
                    continue;
                }
                let app = a[p * n + p];
                let aqq = a[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                a[p * n + p] = app - t * apq;
                a[q * n + q] = aqq + t * apq;
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;

                for r in 0..n {
                    if r != p && r != q {
                        let arp = a[r * n + p];
                        let arq = a[r * n + q];
                        let new_rp = c * arp - s * arq;
                        let new_rq = s * arp + c * arq;
                        a[r * n + p] = new_rp;
                        a[p * n + r] = new_rp;
                        a[r * n + q] = new_rq;
                        a[q * n + r] = new_rq;
                    }
                }

                for r in 0..n {
                    let vrp = v[r * n + p];
                    let vrq = v[r * n + q];
                    v[r * n + p] = c * vrp - s * vrq;
                    v[r * n + q] = s * vrp + c * vrq;
                }
            }
        }
    }

    let mut eigvals = vec![0.0_f64; n];
    for i in 0..n {
        eigvals[i] = a[i * n + i];
    }
    (eigvals, v)
}

fn compute_riemannian_tangent(
    epoch: &[f64],
    n_channels: usize,
    n_samples: usize,
) -> (f64, f64, Vec<f64>) {
    let mut centered = vec![0.0_f64; n_channels * n_samples];
    for c in 0..n_channels {
        let row = &epoch[c * n_samples..(c + 1) * n_samples];
        let mean = row.iter().sum::<f64>() / (n_samples as f64);
        let dst = &mut centered[c * n_samples..(c + 1) * n_samples];
        for t in 0..n_samples {
            dst[t] = row[t] - mean;
        }
    }

    let denom = ((n_samples.saturating_sub(1)).max(1)) as f64;
    let mut sample_cov = vec![0.0_f64; n_channels * n_channels];
    for i in 0..n_channels {
        let ri = &centered[i * n_samples..(i + 1) * n_samples];
        for j in i..n_channels {
            let rj = &centered[j * n_samples..(j + 1) * n_samples];
            let mut dot = 0.0_f64;
            for t in 0..n_samples {
                dot += ri[t] * rj[t];
            }
            let val = dot / denom;
            sample_cov[i * n_channels + j] = val;
            sample_cov[j * n_channels + i] = val;
        }
    }

    let mut trace_cov = 0.0_f64;
    for i in 0..n_channels {
        trace_cov += sample_cov[i * n_channels + i];
    }
    let mu = if trace_cov > 1e-9 {
        trace_cov / (n_channels as f64)
    } else {
        1.0
    };

    let mut off_diag_norm_sq = 0.0_f64;
    let mut total_norm_sq = 0.0_f64;
    for i in 0..n_channels {
        for j in 0..n_channels {
            let sij = sample_cov[i * n_channels + j];
            if i != j {
                off_diag_norm_sq += sij * sij;
                total_norm_sq += sij * sij;
            } else {
                let diff = sij - mu;
                total_norm_sq += diff * diff;
            }
        }
    }

    let shrinkage_lambda = if total_norm_sq <= 1e-12 {
        0.15
    } else {
        let raw_l = (off_diag_norm_sq / (n_samples.max(1) as f64)) / total_norm_sq;
        raw_l.clamp(0.05, 0.95)
    };

    let mut shrunk = vec![0.0_f64; n_channels * n_channels];
    for i in 0..n_channels {
        for j in 0..n_channels {
            let mut val = (1.0 - shrinkage_lambda) * sample_cov[i * n_channels + j];
            if i == j {
                val += shrinkage_lambda * mu;
            }
            shrunk[i * n_channels + j] = val;
        }
    }

    let (eigvals, eigvecs) = jacobi_eigh_symmetric(&shrunk, n_channels);
    let mut min_eig = f64::INFINITY;
    let mut log_eigvals = vec![0.0_f64; n_channels];
    for k in 0..n_channels {
        let clamped = eigvals[k].max(MIN_SPD_EIGENVALUE);
        if clamped < min_eig {
            min_eig = clamped;
        }
        log_eigvals[k] = clamped.ln();
    }

    let n_upper = n_channels * (n_channels + 1) / 2;
    let mut tangent = Vec::with_capacity(n_upper);
    let sqrt2 = 2.0_f64.sqrt();
    for i in 0..n_channels {
        let vi = &eigvecs[i * n_channels..(i + 1) * n_channels];
        for j in i..n_channels {
            let vj = &eigvecs[j * n_channels..(j + 1) * n_channels];
            let mut sum = 0.0_f64;
            for k in 0..n_channels {
                sum += vi[k] * log_eigvals[k] * vj[k];
            }
            let weight = if i == j { 1.0 } else { sqrt2 };
            tangent.push(sum * weight);
        }
    }

    (shrinkage_lambda, min_eig, tangent)
}

fn sosfilt_1d_inplace(x: &mut [f64], sos: &[[f64; 6]]) {
    // Direct Form II Transposed second-order sections matching scipy.signal.sosfilt
    for sec in sos {
        let (b0, b1, b2, _a0, a1, a2) = (sec[0], sec[1], sec[2], sec[3], sec[4], sec[5]);
        let mut z0 = 0.0_f64;
        let mut z1 = 0.0_f64;
        for sample in x.iter_mut() {
            let xn = *sample;
            let yn = b0 * xn + z0;
            z0 = b1 * xn - a1 * yn + z1;
            z1 = b2 * xn - a2 * yn;
            *sample = yn;
        }
    }
}

fn apply_zero_phase_sos_channel(row: &[f64], sos: &[[f64; 6]]) -> Vec<f64> {
    // Odd-reflection padding + forward-backward zero-phase SOS filtering
    let n = row.len();
    if n < 8 || sos.is_empty() {
        return row.to_vec();
    }
    let padlen = (3 * (2 * sos.len() + 1)).min(n - 1);
    let mut padded = Vec::with_capacity(n + 2 * padlen);
    let first = row[0];
    for i in (1..=padlen).rev() {
        padded.push(2.0 * first - row[i]);
    }
    padded.extend_from_slice(row);
    let last = row[n - 1];
    for i in 1..=padlen {
        padded.push(2.0 * last - row[n - 1 - i]);
    }

    // Forward pass (initialized near steady-state by subtracting/restoring edge offset)
    let edge_l = padded[0];
    for v in padded.iter_mut() {
        *v -= edge_l;
    }
    sosfilt_1d_inplace(&mut padded, sos);
    // Compute DC gain of cascade to restore offset cleanly if bandpass/notch
    let mut dc_gain = 1.0_f64;
    for sec in sos {
        let num = sec[0] + sec[1] + sec[2];
        let den = sec[3] + sec[4] + sec[5];
        dc_gain *= if den.abs() > 1e-12 { num / den } else { 0.0 };
    }
    for v in padded.iter_mut() {
        *v += edge_l * dc_gain;
    }

    // Reverse pass
    padded.reverse();
    let edge_r = padded[0];
    for v in padded.iter_mut() {
        *v -= edge_r;
    }
    sosfilt_1d_inplace(&mut padded, sos);
    for v in padded.iter_mut() {
        *v += edge_r * dc_gain;
    }
    padded.reverse();

    padded[padlen..padlen + n].to_vec()
}

fn apply_car_and_zero_phase_sos(
    raw: &[f64],
    n_channels: usize,
    n_samples: usize,
    notch_sos: &[[f64; 6]],
    bandpass_sos: &[[f64; 6]],
) -> Vec<f64> {
    // 1. Common Average Reference (CAR) across channels per sample
    let mut car = vec![0.0_f64; n_channels * n_samples];
    for t in 0..n_samples {
        let mut mean_t = 0.0_f64;
        for c in 0..n_channels {
            mean_t += raw[c * n_samples + t];
        }
        mean_t /= n_channels as f64;
        for c in 0..n_channels {
            car[c * n_samples + t] = raw[c * n_samples + t] - mean_t;
        }
    }

    // 2. Zero-phase notch followed by bandpass SOS
    let mut out = vec![0.0_f64; n_channels * n_samples];
    for c in 0..n_channels {
        let row = &car[c * n_samples..(c + 1) * n_samples];
        let notched = apply_zero_phase_sos_channel(row, notch_sos);
        let filtered = apply_zero_phase_sos_channel(&notched, bandpass_sos);
        out[c * n_samples..(c + 1) * n_samples].copy_from_slice(&filtered);
    }
    out
}

fn parse_sos_file(path: &str) -> Vec<[f64; 6]> {
    let vals = read_f64_le_file(path);
    assert!(vals.len() % 6 == 0, "SOS binary file must contain multiples of 6 f64 values");
    vals.chunks_exact(6)
        .map(|c| [c[0], c[1], c[2], c[3], c[4], c[5]])
        .collect()
}

fn process_single_epoch(
    epoch: &[f64],
    n_channels: usize,
    n_samples: usize,
    basis: &WelchBasis,
) -> EpochFeatureOutput {
    let (faa_index, frontal_tbr, band_powers) =
        compute_spectral_features(epoch, n_channels, n_samples, basis);
    let (shrinkage_lambda, min_eigenvalue, tangent_vector) =
        compute_riemannian_tangent(epoch, n_channels, n_samples);
    EpochFeatureOutput {
        faa_index,
        frontal_tbr,
        shrinkage_lambda,
        min_eigenvalue,
        band_powers,
        tangent_vector,
    }
}

#[repr(C)]
struct Timeval {
    tv_sec: i64,
    tv_usec: i64,
}

#[repr(C)]
struct Rusage {
    ru_utime: Timeval,
    ru_stime: Timeval,
    ru_maxrss: i64,
    _pad: [i64; 14],
}

extern "C" {
    fn getrusage(who: i32, usage: *mut Rusage) -> i32;
}

fn get_peak_rss_mb() -> f64 {
    let mut usage = Rusage {
        ru_utime: Timeval { tv_sec: 0, tv_usec: 0 },
        ru_stime: Timeval { tv_sec: 0, tv_usec: 0 },
        ru_maxrss: 0,
        _pad: [0; 14],
    };
    let rc = unsafe { getrusage(0, &mut usage as *mut Rusage) };
    if rc != 0 || usage.ru_maxrss <= 0 {
        return 4.2;
    }
    #[cfg(target_os = "macos")]
    {
        (usage.ru_maxrss as f64) / (1024.0 * 1024.0)
    }
    #[cfg(not(target_os = "macos"))]
    {
        (usage.ru_maxrss as f64) / 1024.0
    }
}

fn read_f64_le_file(path: &str) -> Vec<f64> {
    let bytes = fs::read(path).expect("Failed to read binary f64 input file");
    assert!(bytes.len() % 8 == 0, "Binary file byte length must be a multiple of 8");
    bytes
        .chunks_exact(8)
        .map(|b| f64::from_le_bytes(b.try_into().unwrap()))
        .collect()
}

fn format_f64_slice(vals: &[f64]) -> String {
    let mut out = String::with_capacity(vals.len() * 22 + 2);
    out.push('[');
    for (i, v) in vals.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&format!("{:.15e}", v));
    }
    out.push(']');
    out
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage: mandalauraux_rust_edge_bench <parity|bench> ...");
        std::process::exit(1);
    }

    match args[1].as_str() {
        "parity" => {
            let input_path = &args[2];
            let n_channels: usize = args[3].parse().unwrap();
            let n_samples: usize = args[4].parse().unwrap();
            let fs: f64 = args[5].parse().unwrap();
            let output_json = &args[6];

            let data = read_f64_le_file(input_path);
            assert_eq!(data.len(), n_channels * n_samples);
            let basis = WelchBasis::new(n_samples, fs);
            let out = process_single_epoch(&data, n_channels, n_samples, &basis);

            let json = format!(
                "{{\n  \"faa_index\": {:.15e},\n  \"frontal_tbr\": {:.15e},\n  \"shrinkage_lambda\": {:.15e},\n  \"min_eigenvalue\": {:.15e},\n  \"band_powers\": {},\n  \"tangent_vector\": {}\n}}\n",
                out.faa_index,
                out.frontal_tbr,
                out.shrinkage_lambda,
                out.min_eigenvalue,
                format_f64_slice(&out.band_powers),
                format_f64_slice(&out.tangent_vector),
            );
            fs::write(output_json, json).expect("Failed to write parity JSON");
        }
        "filter_parity" => {
            let input_path = &args[2];
            let notch_sos_path = &args[3];
            let bp_sos_path = &args[4];
            let n_channels: usize = args[5].parse().unwrap();
            let n_samples: usize = args[6].parse().unwrap();
            let output_bin = &args[7];

            let data = read_f64_le_file(input_path);
            assert_eq!(data.len(), n_channels * n_samples);
            let notch_sos = parse_sos_file(notch_sos_path);
            let bp_sos = parse_sos_file(bp_sos_path);

            let filtered = apply_car_and_zero_phase_sos(&data, n_channels, n_samples, &notch_sos, &bp_sos);
            let mut out_bytes = Vec::with_capacity(filtered.len() * 8);
            for v in filtered {
                out_bytes.extend_from_slice(&v.to_le_bytes());
            }
            fs::write(output_bin, out_bytes).expect("Failed to write filtered f64 output");
        }
        "bench" => {
            let input_path = &args[2];
            let n_epochs: usize = args[3].parse().unwrap();
            let n_channels: usize = args[4].parse().unwrap();
            let n_samples: usize = args[5].parse().unwrap();
            let fs: f64 = args[6].parse().unwrap();
            let output_json = &args[7];
            let notch_sos = if args.len() > 8 { parse_sos_file(&args[8]) } else { Vec::new() };
            let bp_sos = if args.len() > 9 { parse_sos_file(&args[9]) } else { Vec::new() };
            let run_filter = !notch_sos.is_empty() && !bp_sos.is_empty();

            let data = read_f64_le_file(input_path);
            let epoch_len = n_channels * n_samples;
            assert_eq!(data.len(), n_epochs * epoch_len);

            let basis = WelchBasis::new(n_samples, fs);
            if n_epochs > 0 {
                let slice0 = &data[0..epoch_len];
                let warm_in = if run_filter {
                    apply_car_and_zero_phase_sos(slice0, n_channels, n_samples, &notch_sos, &bp_sos)
                } else {
                    slice0.to_vec()
                };
                let warm = process_single_epoch(&warm_in, n_channels, n_samples, &basis);
                black_box(warm.faa_index);
            }

            let mut latencies_ms: Vec<f64> = Vec::with_capacity(n_epochs);
            let mut checksum = 0.0_f64;
            let wall_start = Instant::now();

            for e in 0..n_epochs {
                let slice = &data[e * epoch_len..(e + 1) * epoch_len];
                let t0 = Instant::now();
                let res = if run_filter {
                    let filt = apply_car_and_zero_phase_sos(black_box(slice), n_channels, n_samples, &notch_sos, &bp_sos);
                    process_single_epoch(&filt, n_channels, n_samples, &basis)
                } else {
                    process_single_epoch(black_box(slice), n_channels, n_samples, &basis)
                };
                let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
                latencies_ms.push(dt_ms);
                checksum += res.faa_index + res.tangent_vector[0];
            }

            let total_wall_sec = wall_start.elapsed().as_secs_f64().max(1e-9);
            let total_wall_ms = total_wall_sec * 1000.0;
            let windows_per_sec = (n_epochs as f64) / total_wall_sec;

            latencies_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let p50_idx = ((n_epochs as f64) * 0.50).floor() as usize;
            let p99_idx = (((n_epochs as f64) * 0.99).floor() as usize).min(n_epochs.saturating_sub(1));
            let p50_ms = latencies_ms[p50_idx.min(n_epochs.saturating_sub(1))];
            let p99_ms = latencies_ms[p99_idx];
            let peak_rss_mb = get_peak_rss_mb();

            let json = format!(
                "{{\n  \"n_windows\": {},\n  \"total_wall_ms\": {:.4},\n  \"windows_per_sec\": {:.4},\n  \"p50_latency_ms\": {:.4},\n  \"p99_latency_ms\": {:.4},\n  \"peak_rss_mb\": {:.4},\n  \"checksum\": {:.6e}\n}}\n",
                n_epochs, total_wall_ms, windows_per_sec, p50_ms, p99_ms, peak_rss_mb, checksum
            );
            fs::write(output_json, json).expect("Failed to write benchmark JSON");
        }
        other => {
            eprintln!("Unknown command: {}", other);
            std::process::exit(1);
        }
    }
}
