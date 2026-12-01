### US-03: Distributed PySpark FIR Filtering, Sliding-Window Segmentation & Spectral Biomarker Module
**As a** Biometric Data Engineer | **I want to** execute zero-phase FIR bandpass filtering, 2-second sliding-window segmentation, and Welch PSD biomarker extraction inside PySpark `mapPartitions` | **So that** Frontal Alpha Asymmetry ($\text{FAA}$) and Theta/Beta Ratios ($\text{TBR}$) are computed in parallel across worker partitions with broadcast filter coefficients.

#### Acceptance Criteria:
- [ ] **AC-1**: Given an RDD of 62-channel 250 Hz EEG recordings, When `DspModule.filter_and_extract_spectral()` runs via `mapPartitions`, Then it broadcasts the $0.5\text{–}45\text{ Hz}$ bandpass and $50\text{ Hz}$ notch filter coefficients once and segments each recording into $2.0\text{ s}$ ($500$-sample) windows with $50\%$ overlap.
- [ ] **AC-2**: Given a window containing flatline channels or extreme ocular artifact spikes ($>250\ \mu\text{V}$), When artifact gating runs inside the partition worker, Then contaminated windows are flagged and excluded before spectral integration.
- [ ] **AC-3**: Given a known synthetic alpha-band test signal on channels `F3` and `F4`, When `DspModule.compute_faa_and_tbr()` executes, Then it recovers $\text{FAA} = \ln P_\alpha(\text{F4}) - \ln P_\alpha(\text{F3})$ within $\pm 10^{-4}$ tolerance.
