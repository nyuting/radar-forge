# Scenario 013 — Strong RF interference against a weak target: adaptive nulling (SLC, MVDR, LCMV, mainlobe suppression)

## Read this first

This scenario is about seeing a small aircraft while a nearby source, an unintended
**interferer** such as a communications link spilling into the radar's band, floods the receiver
with noise in every range cell and pulse: processing lifts the echo 37.09 dB, still 31.52 dB under
it. The two arrive from different angles, so the 16 receive channels are weighted and summed into a
beam with a **null** (near-zero response, −131 dB here) on the interferer and unit response in the
**look direction**, the aircraft's. MVDR (minimum variance distortionless response) weights minimise
output power at unit look response. SMI-MVDR (sample matrix inversion) takes them from
**snapshots**, 16-channel samples of 32 nearby cells. Each run pits **baselines**, textbook
shortcuts expected to fail by a stated amount, against the **current** method on one data set.
Success (§6's A criteria) is detection at Pfa (false-alarm probability) 1e-6 every scan, **SINR**
(signal over interference plus noise) near its **optimum** (true covariance), or the peak held.
- I1, a sidelobe interferer at +26°, 20 scans: the fixed beam (SINR −11.38 dB) detects in no scan;
  current SMI-MVDR (own cell out) in every scan (A24), mean 2.63 dB under the 24.13 dB optimum (A6).
- I1, the aircraft's cell in training: SMI-MVDR partly nulls it (−6.54 dB); current **INCM**
  (interference-plus-noise covariance matrix) rebuilt outside ±5° is within 0.5 dB (A14).
- I2 adds an interferer at +4.5°, inside the **mainlobe**, whose first nulls are at ±7.1808°.
  Baseline MVDR's peak moves 1.428°. Current **EMP-CMR** projects +4.5° out and rebuilds the
  covariance; a derivative constraint holds 0.000° (A17) for 2.16 dB of **white-noise gain**
  `|wᴴa₀|²/(wᴴw)`. No linear weight nulls within ±3.82° and keeps the look highest over ±90° (§4.5).
- Classical references: SLC (sidelobe canceller: the beam minus two weighted element taps) succeeds
  on I1 (A9), fails on I2 (A16); LCMV (linearly constrained minimum variance) meets its constraints,
  and GSC (generalised sidelobe canceller) equals it (A10, A11).
- One PR at build order 2 (architecture-002's Build order), after its refactor PRs 1, 2 and 4 and
  specs 007–009; §5 lists its nine steps.
- Edges: under 16 snapshots raise unless loaded (§4.2); training slides inward at range ends (§4.3).

## 1. Status & Purpose

**Status: specified, not implemented.** The first adaptive-array slice. It depends on scenario 006
(the array geometry, the steering-vector convention of scenario-006 D13, the multi-channel cube), on
`spec/architecture-002-packages.md`'s refactor (which moves them to `array/geometry.py` and
`array/beamforming.py`), on spec 008's `array/pattern.py` (beam metrics) and on spec 007's
`adaptive/covariance.py` (projector, dominant subspace), and specifies none of those again. It also
calls spec 009's `one_way_received_power_w` and `swerling.py`, which 009's PR creates.

**Words** used below in one sense each (SINR, per element and processed, is §3.5's):

- **SINR loss**: SINR over its optimum. **Sidelobes**: the lobes beyond the mainlobe's first nulls.
  **MVDR** (minimum variance distortionless response): weights minimising output power at unit look
  response; **SMI** (sample matrix inversion): MVDR on the snapshots' covariance.
- **SLC** (sidelobe canceller): the beam minus weighted **taps**, an element's samples read before
  the beamformer (channels 7 and 8, §4.4). **LCMV** (linearly constrained minimum variance): MVDR
  under further linear constraints; **GSC** (generalised sidelobe canceller): the same weight, the
  constraints built into a fixed part beside an unconstrained adaptive part.

Only the array's spatial degrees of freedom (DOF) separate the interferers from the aircraft;
scenario 006 estimates angles, this slice uses them to remove power. Each method first meets an
analytic answer (the closed-form optimum SINR, the Reed–Mallett–Brennan (RMB) loss law, the
clairvoyant null), and each current method is derived from the classical SLC and SMI-MVDR in a few
lines.

### 1.1 Upstream inspiration

| Upstream | What it is | What radar-forge takes | Licence | Baseline or current |
| :--- | :--- | :--- | :--- | :--- |
| Howells (1965) [1]; Applebaum (1976) [2] | Sidelobe canceller: auxiliaries weighted to cancel the main channel's interference; the analog loop settles to the Wiener solution | The steady-state Wiener SLC, as weights on the main beam and auxiliary taps | paper, written from equations | Classical reference on I1 (succeeds, A9); **baseline** on I2 (fails, A16) |
| Capon (1969) [13]; Reed, Mallett & Brennan (1974) [6] | MVDR (minimum variance distortionless response), and its sample-matrix-inversion (SMI) form with the Beta-distributed SINR loss | SMI-MVDR; the RMB loss as a test oracle | paper, written from equations | **Current** on I1 (cell under test excluded; unloaded at K = 2N, loaded when K < N, A8); **baseline** with the cell in training and on I2; oracle |
| Frost (1972) [3]; Griffiths & Jim (1982) [4]; Buckley & Griffiths (1986) [5] | Linearly constrained minimum variance (LCMV), its unconstrained realisation, the generalised sidelobe canceller (GSC), and derivative constraints | Closed-form LCMV, the GSC split into quiescent + blocking + adaptive parts, a derivative constraint for peak maintenance | paper, written from equations | Classical reference (LCMV/GSC: succeed on I1, §2.3); the derivative constraint is used inside the current I2 method |
| Carlson (1988) [7] | Diagonal loading of the sample covariance | `diagonal_loading_w` (the existing `mvdr_weights` keyword, absolute, W) available to every SMI-type method, used when K < N (A8); sample support ≈ 2× interference rank (*unverified*: not in [7]'s abstract, the only part opened) | paper, written from equations | **Current** practice for short training |
| Gu & Leshem (2012) [8] | Interference-plus-noise covariance reconstruction (INCM) from the Capon spectrum outside the signal sector | The reconstruction step; it removes self-nulling (the beam nulling the aircraft) when the aircraft is in the training data | paper, written from equations | **Current** |
| Yang, Zhang, Zeng, Long & Sarkar (2014) [9] | Eigen-projection preprocessing (EMP) with covariance matrix reconstruction (CMR) for mainlobe interference | A variant (§4.5): project out the mainlobe interferer's steering vector at a searched angle, where [9] projects out its eigenvector ([9]'s abstract); reconstruct the covariance, then adapt with a mainlobe-peak constraint | paper, written from equations | **Current** |
| Phased-Array-Antenna-Model (jman4162, v1.5.0) | NumPy array-pattern library: array factor, tapers, null steering, LCMV, SMI | Cross-check of quiescent patterns and deterministic null steering only | MIT | Cross-check |
| Friis (1946) [11]; MathWorks `fspl` page [14] | The one-way transmission formula; free-space path loss `20 log10(4πR/λ)` with a worked value | The one-way link, its inverse and the path loss of §3.5; the `fspl` worked value as a test (A26) | Friis: paper (record only); MathWorks: proprietary, names and published numbers only | Closed form (oracle) |

## 2. Overview & Geometry

The radar is scenario-001's S2 pulsed X-band radar at the Duke Receiver, its receive antenna
replaced by the shared 16-element uniform linear array (ULA, scenario-006 D13). Geometry is fixed
and synthetic so that every quantity has an analytic value. Angles are `azimuth_boresight_deg`
(data-001's column): from boresight, positive towards +x.

```
                                   boresight (0 deg)
                                         |
                                         |  small aircraft
                                         |  0 deg, 5516.18 m
                                        [*]  -30 dBsm, closing at 19.418 m/s
                                         |
                                         |       mainlobe-edge interferer (I2)
                                         |    .  +4.5 deg, 40 km
                                         |  .      (3 dB half-width 3.1743 deg,
                                         |.         first-null half angle 7.1808 deg)
                                         |                   sidelobe wideband
                                         |               .   interferer (I1, I2)
                                         |          .        +26 deg, 40 km
                                         |     .
                                         v  .
        ===o==o==o==o==o==o==o==o==o==o==o==o==o==o==o==o===   x ->
           0  1  2  3  4  5  6  7  8  9 10 11 12 13 14 15
             16-element ULA, d = lambda/2 = 15.2955 mm, aperture n_rx*d = 0.24473 m
                  [ Duke Receiver, 36.00250 N, 78.94100 W, 60 m AMSL ]
```

### 2.1 Why only space separates them

| Source | Range cells it occupies | Doppler cells it occupies | What separates it from the aircraft |
| :--- | :--- | :--- | :--- |
| Thermal noise | all | all | nothing; the floor |
| Wideband interferer (I1, I2) | **all**: broadband, continuous | **all**: white across pulses | angle only: it fills the cell under test (the aircraft's) and every training cell, the pure case |
| Small aircraft | range sample 92 | Doppler bin 13 | — |

### 2.2 The chain

```
  config/scenario_013_interference_*.toml
          |  [[target]] fixed geometry   [[noise_interferer]]   [adaptive]
          v
  propagation/free_space.py  line_of_sight_paths -> PropagationPaths (two-way, aircraft)
                             one_way_received_power_w (Friis, §3.5)      UNCHANGED (009)
  interference.py            noise_interferer_sources -> NoiseInterfererSources        NEW, D15
          |
          v
  pipeline.synthesise: pulsed_baseband(..., rx_response_linear) + thermal_noise
                       + interferer_noise                                      WIDENED
          |   cube (n_pulses, n_samples, n_rx) = (256, 100, 16)
          v
  migration.pulse_compress, per channel -> dsp.doppler_fft(axis=0)   WIDENED (§5 step 7)
          |   data_rv (n_doppler_bins, n_range_bins, n_rx)
          v
  array/beamforming.py  training_snapshots (guard cells excluded)               NEW, §4.3
          |   adaptive/covariance.py  sample_covariance, dominant_subspace,
          |                           orthogonal_projector                      (spec 007)
          |   -> AdaptiveWeights: slc | smi_mvdr | lcmv | gsc | incm | emp_peak  NEW, D16
          |      (weights + covariance + diagnostics; nothing applied)
          v
  array/beamforming.py  apply_weights  y = w^H x   (existing; the only place weights touch data)
          |   array/pattern.py  beam_pattern_db, beamwidth_rad, ...   (spec 008, consumed)
          v
  detection.py        cfar_detect_2d (Pfa = 1e-6)   <-- UNCHANGED
          |
          v
  verify/nulling.py      stage "nulling"  -> interference.csv, nulling.csv, nulling.png   NEW
```

### 2.3 Baseline and current, per variant

| Variant | Interference | Baseline (expected to fail) | Current method |
| :--- | :--- | :--- | :--- |
| **I1** `sidelobe` | wideband interferer at +26° | quiescent beam (the fixed, data-independent beam: uniform or Taylor −30 dB); SMI-MVDR with the cell under test in training (self-nulling). SLC, and LCMV and GSC with mainlobe constraints, are **classical references**, not baselines: they *succeed* at K = 2N snapshots (SLC: A9): a sidelobe interferer yields to two taps or to constraints, a mainlobe one does not, which is I2's point | SMI-MVDR, cell under test excluded (end to end), unloaded at K = 32 and loaded when K < N (A8); INCM when the aircraft is in the training set |
| **I2** `mainlobe-edge` | wideband interferers at +4.5° and +26° | SMI-MVDR (beam peak walks 1.4–1.5° off the aircraft); SLC (destroys the beam) | EMP-CMR + peak-maintenance constraint |

## 3. Parameter Matrix

### 3.1 Radar, array and channels

| Parameter | Value | Source |
| :--- | :--- | :--- |
| Site | Duke Receiver, 36.00250 °N, 78.94100 °W, 60 m | scenario-001 §3.1 |
| Waveform | scenario-001 **S2** unchanged: LFM (linear FM) pulse, `chirp_duration_s` = 10 µs, `bandwidth_hz` = 2.0 MHz, `prf_hz` = 25 kHz, `sample_rate_hz` = 2.5 MHz, `n_pulses` = 256, `carrier_frequency_hz` = 9.8 GHz | scenario-001 S2; its matched filter and Doppler FFT (fast Fourier transform) give the processing gains of §3.4 |
| `transmit_power_w`, `gain_tx_dbi` | 1 kW, 30.0 dBi (separate transmit aperture, on boresight) | scenario-001 S2 |
| `noise_figure_db` | 3.0 dB, every channel | scenario-001 |
| Receive array | 16-element ULA on x, `element_spacing_wavelengths` = 0.5 (λ/2 = **15.2955 mm**), aperture `n_rx·d` **0.24473 m**, phase center at the origin | shared ground array, scenario-006 D13 and §3.1 |
| Per-channel `gain_rx_dbi` | **20.0** dBi, flat over ±60° azimuth; beamformed **32.04 dBi** | scenario-006 §3.1 (a λ/2-wide column); the flat azimuth pattern is this slice's assumption |
| SLC auxiliaries | channels 7 and 8 (the two central ULA elements), tapped in parallel with the beamformer | §4.4 |
| `n_rx` | **16**. Adaptive weights act on all 16 channels | |
| Scan model | one scan a second (`[scans] scan_period_s` = 1.0), **fixed geometry**; each scan is an independent noise realisation | analytic truth; §6 averages over scans |

### 3.2 The aircraft

| Parameter | Value | Why |
| :--- | :--- | :--- |
| `rcs_dbsm` | −30.0 (0.001 m²), Swerling 0 | a small aircraft |
| `range_m` | **5516.18 m** = 92 × c/(2·f_s), range sample 92 exactly | inside R_ua = 5995.8 m and outside the 1499.0 m eclipse; an exact bin (`readability/test.md`, "What a test checks against"). The echo's last 6.8 µs overlap the next pulse; the simulated receiver listens throughout (`migration.pulse_compress`), so no eclipse loss is modelled here (eclipsing is spec 017's model) |
| Closing speed | **19.4182 m/s** (range rate −19.4182 m/s, positive receding) = 13 Doppler bins of 1.4937 m/s exactly | no straddle loss |
| `azimuth_boresight_deg`, `elevation_deg` | 0.0, 0.0 | on the steered look direction |

### 3.3 Interferers per variant

| | **I1** `sidelobe` | **I2** `mainlobe-edge` |
| :--- | :--- | :--- |
| Wideband interferer A | 100 W, 20 dBi (effective radiated power, ERP, 10 kW = 40.00 dBW), `bandwidth_hz` 20 MHz (in-band fraction 0.100), 40 km, **+26°** | as I1 |
| Wideband interferer B | — | identical to A, at **+4.5°** (past the 3 dB half-width 3.1743°, inside the first-null half angle 7.1808°) |
| Main beam | uniform (SLC, MVDR quiescent); Taylor −30 dB as the low-sidelobe quiescent baseline | uniform |

### 3.4 Derived budgets

All computed by script from `propagation/free_space.py`'s `received_power_w` and the one-way link of
§3.5; the beam rows by spec 008's `array/pattern.py` definitions (§3.5's Beam metrics); quoted
verbatim. "Per element, processed" means after the matched filter (gain BT = 20, 13.01 dB) and the
256-pulse Doppler FFT (24.08 dB), which raise a coherent signal by 37.09 dB and leave white noise
and the wideband interferer where they were. SNR, INR and I/S are the aircraft's power over the
noise's, the interferer's over the noise's and the interferer's over the aircraft's.

| Quantity | Value |
| :--- | ---: |
| λ | 30.5911 mm |
| Noise per element, kT₀FB | 1.5978e-14 W |
| Range sample / velocity bin (monostatic) | 59.958 m / 1.4937 m/s |
| Unambiguous range / velocity (monostatic) | 5995.8 m / ±191.194 m/s |
| **Uniform beam**: `beamwidth_3db_rad`, `beamwidth_first_null_rad`, `peak_sidelobe_level_db` | **6.3486°**, **14.3615°** (first-null half angle 7.1808°), **−13.15 dB** (at 10.313°; −1.11 dB relative to one element) |
| **Taylor −30 dB beam** (`dsp.window("taylor", 16, sidelobe_level_db=-30.0)`): the same three | 8.0550°, 21.6857° (half angle 10.8428°), −30.05 dB (−18.70 dB relative to one element); `dsp.processing_loss_db` 0.689 dB |
| Aircraft: received power per element | 5.0934e-17 W |
| Aircraft: SNR per element per pulse | −24.97 dB |
| Aircraft: SNR per element, processed | 12.13 dB |
| Aircraft: SNR after the array, no interference (N·SNR) | **24.17 dB** |
| Interferer A: received power per element | 3.7038e-10 W |
| Interferer A: **INR per element** | **43.65 dB** |
| I1: **I/S per element per pulse** | **68.62 dB** |
| I1: I/S per element, processed (signal gains 37.09 dB, interference does not) | 31.52 dB |
| I1: uniform pattern at +26° | −20.15 dB re peak (Taylor: −30.46 dB) |
| I1: **quiescent SINR**, uniform / Taylor | **−11.38 dB** / −1.08 dB |
| I1: **optimum SINR**, closed form | **24.13 dB**; **−0.0422 dB** against the no-interference 24.17 dB |
| I2: optimum SINR (interferers at +4.5° and +26°) | 23.02 dB; −1.15 dB against 24.17 dB |
| I2: \|ρ\|² between look and +4.5° | −6.59 dB |
| Pd (probability of detection) of the ideal fixed-threshold detector (§3.5's Detection row), Swerling 0 (a steady cross-section), Pfa = 1e-6, at quiescent I1 SINR, uniform / Taylor | 2.239e-06 / 6.552e-05 |
| Pd at the optimum I1 SINR / at the RMB 0.1 % quantile (18.70 dB) | 1.0000 / 1.0000 |
| Free-space path loss to the interferers, 40 km at 9.8 GHz | 144.3135 dB |
| Required SNR, non-fluctuating, Pd 0.9 at Pfa 1e-6, one sample | 13.183 dB (20.8137) |
| **Radar detection range** of the aircraft, no interference, after the array (24.17 dB at 5516.18 m, scaled as R⁻⁴) | **10 381.8 m** |
| A co-channel communications receiver: isotropic, noise figure 5 dB, 150 MHz; its noise power `k T₀ F B` | 1.8992e-12 W (−87.21 dBm) |
| **Coexistence distance**: where the S2 main beam (1 kW, 30 dBi) reaches that receiver at its own noise power (I/N = 0 dB, its noise floor raised 3.01 dB), free space | **1 766 438 m** |
| Coexistence distance over the radar's detection range | **170.148**: the emission disturbs a receiver 170 times farther away than the radar can see the aircraft |

**For the user guide.** The table teaches three things. Integration does not help against noise
filling every cell (the two I/S rows). A −30 dB Taylor beam, a very good deterministic sidelobe
level, lifts the quiescent SINR only from −11.38 to −1.08 dB: adaptation, not low sidelobes, detects
the aircraft. The last three rows are the same one-way link from outside: the emission travels as
1/R², the echo as 1/R⁴, so a receiver without the radar's 49 dB of processing and array gain hears
it far beyond the radar's detection range; hence radars and communications links are kept apart in
frequency or distance. Over the Earth the radio horizon ends the link long before 1 766 km; the
free-space number is the scale, not a prediction.

### 3.5 Mathematical contracts

Scenario 001's contracts hold (delay, phase, Doppler: `propagation/free_space.py`). Steering vectors,
array frame and weight application are scenario-006 D13: `a_n(θ) = exp(+j·2π·x_n·sin θ/λ)` at zero
elevation with `x_n = (n − 7.5)·d`, unnormalised, `y = wᴴx`. What this slice adds:

| Contract | Statement |
| :--- | :--- |
| One-way link | `P = P_t G_t G_r / L_fs(R)`, Friis [11]: `one_way_received_power_w(transmit_power_w, gain_tx_linear, gain_rx_linear, wavelength_m, range_m)` in `propagation/free_space.py`, beside the two-way `received_power_w`. An interferer enters with `P_t G_t` = ERP and its in-band fraction `min(1, B_rx/B_j)` applied by `interference.py`. Doubling the range costs 6.0206 dB, not 12.0412. Spec 009 adds the keyword `propagation_factor_linear=1.0` (power × F²) |
| Two-way as two one-way links | `received_power_w = [P_t G_t / L_fs(R_T)] · (4πσ/λ²) · [G_r / L_fs(R_R)]`: the radar equation is two Friis legs joined by the target's effective aperture (A27) |
| Free-space path loss | `L_fs = (4πR/λ)²`: `free_space_path_loss_linear(range_m, wavelength_m)`, and `free_space_path_loss_db` as its boundary wrapper. Below `R = λ/(4π)` the formula drops under 1; the function raises `ValueError` there rather than clamping to 0 dB as MathWorks `fspl` does [14] |
| One-way range | The inverse of the one-way link, the range at which it delivers a stated power `P`: `R = (λ/4π)·√(P_t G_t G_r / P)`; `one_way_range_m(transmit_power_w, gain_tx_linear, gain_rx_linear, wavelength_m, received_power_w)`. The coexistence distance is this range at `P = (I/N)·k T₀ F B`; the radar's detection range is `received_power_w`'s R⁻⁴ law solved for the required SNR; neither needs another function |
| Snapshot | For Doppler bin d, range bin r: `x[d, r] = data_rv[d, r, 0:16]`, shape `(n_rx_adaptive,)` = `(16,)`. A training set is `(n_snapshots, 16)`, snapshots first |
| Sample covariance | `R̂ = (1/K) Σ_k x_k x_kᴴ` = `Xᵀ X* / K` for X of shape `(K, 16)`: `sample_covariance` in `adaptive/covariance.py` (moved unchanged from `array.py`); loaded form `R̂ + δI`, `δ` = `diagonal_loading_w` [7] |
| SINR | `SINR(w) = σ_s² \|wᴴ a_s\|² / (wᴴ R_in w)`, with `R_in = σ²I + Σ_j σ_j² a_j a_jᴴ`; σ_s², σ² and σ_j² are the aircraft's, the noise's and interferer j's powers per element (in one channel, before the array sums them), processed (after the matched filter and the Doppler FFT, §3.4) |
| Optimum SINR | `σ_s² a_sᴴ R_in⁻¹ a_s`. One interferer: `N·SNR·[1 − N·INR·\|ρ\|²/(1 + N·INR)]`, `ρ = a_jᴴ a_s / N` [10] |
| SINR loss | `L(w) = SINR(w) / SINR_opt`, in `[0, 1]` |
| RMB | With K iid (independent, identically distributed) target-free snapshots, `L(w_SMI) ~ Beta(K − N + 2, N − 1)`, mean `(K − N + 2)/(K + 1)` [6]. N = 16, K = 32: mean **0.5455 (−2.632 dB)**, std 0.0854, 0.1 % quantile 0.2868 (−5.42 dB) |
| Clairvoyant null | Exact MVDR response at the interferer, relative to look: `\|ρ\|² / (1 + N·INR·(1 − \|ρ\|²))²`. I1: **−131.45 dB** re look (quiescent −20.15 dB) |
| SMI-MVDR | `w = R̂⁻¹ a₀ / (a₀ᴴ R̂⁻¹ a₀)` [13]: the existing `mvdr_weights(sample_covariance(X), a₀, diagonal_loading_w=δ)` in `array/beamforming.py` (D16) |
| SLC | `y = w_qᴴ x − w_auxᴴ x_aux`, `w_aux = R_aa⁻¹ r_am`, `r_am = E[x_aux y_main*]` [1], [2]. Reported as the full-length weight `w = w_q − E w_aux`, E selecting channels 7 and 8 |
| LCMV | `w = R⁻¹ C (Cᴴ R⁻¹ C)⁻¹ f` [3]. I1: `C = [a(0), a(−δ), a(+δ)]`, `f = [1, g, g]`, δ = 1.5872° (a quarter of the 3 dB width), g = 0.92146 (the uniform beam's own amplitude response at ±δ) |
| GSC | `w = w_q − B w_a`, `w_q = C(CᴴC)⁻¹f`, `BᴴC = 0`, `w_a = (BᴴRB)⁻¹ BᴴR w_q` [4]. Must equal LCMV |
| INCM | `R_in = Σ_{θ_i ∈ Θ̄} a(θ_i) a(θ_i)ᴴ / (a(θ_i)ᴴ R̂⁻¹ a(θ_i)) · Δθ`, Θ̄ = {\|θ\| > 5°}, Δθ = 0.1° in radians; `w ∝ R_in⁻¹ a₀` [8] |
| EMP-CMR | (1) eigen-decompose R̂; (2) dominant subspace U_s: the count of eigenvalues above 10× the median, then `dominant_subspace(R̂, n_components)` (`adaptive/covariance.py`, spec 007); (3) mainlobe interferer angle θ_m = argmax over \|θ\| ≤ 7.1808° (the first-null half angle) of `‖U_sᴴ a(θ)‖²/N`, accepted if > 0.9; the spec sets no rule yet for when no angle passes; (4) `B = I − a_m a_mᴴ` = `orthogonal_projector(a_m)` (spec 007), `a_m = a(θ_m)/√N`; (5) `R_rec = B R̂ B + σ̂² a_m a_mᴴ`, σ̂² the mean of the non-dominant eigenvalues; (6) adapt on `R_rec` and apply to `Bx` [9]. Steps (4)–(5) equal [9]'s replacement of the interferer's eigenvalue by the mean noise eigenvalue when `a_m` is an eigenvector of R̂; §4.5 says why B is built from `a(θ_m)` |
| Peak maintenance | LCMV on `R_rec` with `C = [B a₀, B ȧ₀]`, `f = [1, 0]`, `ȧ_n = j(2π x_n cos θ/λ) a_n` at θ = 0 [5], x_n measured from the array centre as above: [5]'s abstract, seen only in a search summary, says the quiescent beampattern depends on where the phase centre is. Effective weight `w_eff = B w`. The derivative constraint makes θ = 0 a stationary point of the pattern |
| Detection | Swerling 0: `Pd = Q₁(√(2·SNR), √(−2 ln Pfa))`, Marcum Q [12]: `swerling.probability_of_detection` and `required_snr_linear`, which 009's PR creates to spec 017's contract. This is the ideal detector: it knows the noise power. `cfar_detect_2d` estimates the noise from a ring of training cells instead, at a constant-false-alarm-rate (CFAR) loss. With 16 cell-averaged reference cells the threshold loss is 2.01 dB and Pd at the RMB 0.1 % quantile 0.99999; with 8, 4.28 dB and 0.978. So §3.4's and A24's conclusions, no detection before and detection after, hold for a ring of 16 cells or more |
| Beam metrics | `beam_pattern_db`, `beamwidth_rad(level_db=3.0)`, `beamwidth_first_null_rad`, `peak_sidelobe_level_db` from spec 008's `array/pattern.py`, and the taper's loss from the existing `dsp.processing_loss_db`: full widths, exactly −3.0 dB, null to null, sidelobes relative to the mainlobe peak outside the first nulls |
| Main-beam normalisation | Where a beam pattern is quoted relative to one element, the beam is scaled to unit noise gain, `wᴴw = 1` |

### 3.6 Output schema

The core stages write data-001's files unchanged. The `nulling` stage (`verify/nulling.py`)
adds three, which its PR adds to `spec/data-001-formats.md`'s run-directory listing and file
specifications (CSV and PNG only):

| File | Content |
| :--- | :--- |
| `interference.csv` | One row per interferer per scan: `scan`, `time_s`, `interferer_id`, `kind` (`noise`), `azimuth_boresight_deg`, `elevation_deg`, `range_m` (true, one-way), `erp_w`, `received_power_w` (per element), `inr_db` (per element, unprocessed) |
| `nulling.csv` | One row per method per scan: `scan`, `time_s`, `method` (`quiescent`, `quiescent_taylor`, `slc`, `smi_mvdr`, `lcmv`, `gsc`, `incm`, `emp_cmr`, `emp_peak`), `n_snapshots`, `diagonal_loading_w`, `sinr_loss_db`, `null_depth_db`, `peak_shift_deg`, `white_noise_gain_db`, `detected` (0/1), `range_index`, `rate_index` (of the detection nearest the aircraft; empty when none) |
| `nulling.png` | Scan 0: each method's `beam_pattern_db` over azimuth, the interferer directions marked, the quiescent beams for reference |

The beamformed maps are not written: the scenario file and seed regenerate them. `truth.csv` lists
the aircraft only; interferers, not targets, live in `interference.csv`. The tracker's `metrics.csv`
(data-001) is another file, not written here.

## 4. Core Decisions

### 4.1 D15 — interferers are one-way sources, in `PropagationPaths`-compatible form

**Choice.** An interferer emits; it does not scatter. Its power falls as 1/R² over one leg, and the
radar's transmit gain and the target's radar cross-section (RCS) play no part. `interference.py`
gives it a record of its own, in the names, units and angle convention the generators already use:

| Kind | Representation | Field readings |
| :--- | :--- | :--- |
| Wideband noise interferer | **`NoiseInterfererSources`**: `power_w` `(n_sources,)`, `aoa_rad` `(n_sources, 2)`, `range_m` `(n_sources,)` | the same names, units and angle convention as `PropagationPaths`; `power_w` is what `abs(amplitude_linear)**2` would be. No delay or Doppler: the source is stationary noise, so it has none |

`interferer_noise(sources, geometry, wavelength_m, shape, *, rng)` is the sibling of
`thermal_noise`: it returns `(n_pulses, n_samples, n_rx)` spatially coloured noise `Σ_j a(θ_j)
s_j[m, k]`, each `s_j` complex white Gaussian of variance `power_w[j]`, `a` from
`array/geometry.py`'s `steering_vectors`, so the cube covariance is exactly `σ²I + Σ_j σ_j² a_j
a_jᴴ`. The power comes from one function, §3.5's `one_way_received_power_w`.

**What it beat** (the reason inferred): a new kind of entry in `PropagationPaths`, whose paths carry
a delay, a Doppler and the radar's waveform; a noise source has none. So `PropagationPaths` does not
change: data-001's D1 (the generators' contract) and D6 (bistatic geometry unchanged) stand.

### 4.2 D16 — adaptive weights are returned, never applied silently

**Choice.** Every function this slice adds to `array/beamforming.py` that adapts returns an
`AdaptiveWeights` (defined there; 014's space-time adaptive processing and 016's robust beamformers
reuse it) and never touches the cube. The existing `mvdr_weights` keeps its signature and returns
plain weights; SMI-MVDR is that function on `sample_covariance`, and the stage builds its record
directly from the dataclass, with `method = "smi_mvdr"` (no `smi_*` wrapper is added):

| Field | Meaning |
| :--- | :--- |
| `weights` | `(n_rx_adaptive,)` complex128, to be used as `y = wᴴx` |
| `method` | `"slc"`, `"smi_mvdr"`, `"lcmv"`, `"gsc"`, `"incm"`, `"emp_cmr"`, `"emp_peak"` |
| `covariance` | the matrix actually inverted: after loading, reconstruction or projection |
| `n_snapshots`, `diagonal_loading_w` | the training support and the diagonal load, absolute, W |
| `constraint_matrix`, `constraint_values` | C and f, or `None` |
| `diagnostics` | method-specific intermediates: eigenvalues, the dominant rank, `mainlobe_angle_rad`, the blocking matrix, `w_q` and `w_a` for GSC, `w_aux` for SLC |

`apply_weights(weights, cube, *, axis=-1)`, which exists and moves unchanged into
`array/beamforming.py`, is the only place `y = wᴴx` happens. It beat a beamformer returning the
beamformed cube: the weights and their pattern can be printed before anything is beamformed, tests
assert on weights (constraints, nulls) without data, and the same weights apply to a second cube,
which is how the self-nulling demonstration is built.

**Too few snapshots.** An SMI with fewer snapshots than channels and no loading raises `ValueError`,
not a pseudo-inverse: a rank-deficient covariance is a configuration error, and loading the named
fix. So `mvdr_weights` gains that check (a rank test of the loaded covariance before the solve); its
signature and results are otherwise unchanged.

### 4.3 Training-set selection, and why the cell under test is excluded

`training_snapshots(data_rv, doppler_bin, range_bin, n_guard_cells, n_train_cells)` takes snapshots
from the **same Doppler bin**, `n_train_cells` = 16 each side in range (K = 32 = 2N), skipping
`n_guard_cells` = 2 each side of the cell under test and the cell itself. Near the edge of the 75
usable range cells (1.5–6.0 km) the window slides inward, K staying 32. It returns the `(K, 16)`
snapshots and the index mask, so the selection is visible. No source is cited for this selection
or for the self-nulling below; none was opened (*unverified*).

**For the user guide.** Including the cell under test is the classic error, and §6 demonstrates it:
the aircraft's own snapshot enters R̂, and MVDR, minimising output power under a unit look-direction
constraint, partly nulls it. At K = 32, the cell under test one of the 32, the aircraft alone (12.13
dB per element, processed) costs a mean **6.54 dB** of SINR with perfect pointing, **9.57 dB** with
a 1° pointing error, and 25.47 dB when 10 dB stronger with that error; INCM removes it (A14).

Matched filtering at f_s/B = 1.25 slightly correlates adjacent range snapshots, so the cube's are not
quite iid: RMB is asserted on iid draws from the exact covariance (A6), end to end only detection.

### 4.4 SLC auxiliaries

**SLC auxiliaries are element taps, not new antennas.** Channels 7 and 8 are read before the
beamformer: a two-DOF partially adaptive array on the same cube. Each auxiliary's gain is the
element's, above every sidelobe of the uniform beam (by 1.11 dB at the first). The center beat the
ends: central taps change the aircraft's response by +0.218 dB, end taps (0, 15) by −1.290 dB.

### 4.5 What mainlobe suppression can and cannot do

A null inside the mainlobe necessarily reshapes the mainlobe. Two regimes, on the exact covariance
and the exact θ_m (4.5°, 2.5°). Mainlobe peak: the local maximum nearest the look direction:

| Interferer at | Method | Mainlobe peak | Look gain re the highest lobe | White-noise gain at look (at most N, 12.04 dB: \|wᴴa₀\|² ≤ (wᴴw)(a₀ᴴa₀) = N·wᴴw by Cauchy–Schwarz) | SINR at 0° / −1° / +1° |
| :--- | :--- | ---: | ---: | ---: | :--- |
| +4.5° (past −3 dB) | MVDR | **−1.428°** | −0.72 dB | 10.89 dB | 23.02 / 23.67 / 21.56 dB |
| +4.5° | EMP-CMR [9] | −1.428° | −0.72 dB | 10.89 dB | 23.02 / 23.67 / 21.56 dB |
| +4.5° | **EMP-CMR + peak constraint** | **+0.000°** | −0.51 dB (lobe at +9.263°) | 8.73 dB | 20.85 / 20.34 / 20.33 dB |
| +2.5° (inside −3 dB) | MVDR | −2.828° | −3.61 dB | 7.32 dB | 19.45 / 21.68 / 15.37 dB |
| +2.5° | EMP-CMR + peak constraint | +0.000° (weak) | −12.04 dB (lobe at +8.425°) | −2.21 dB | 9.92 / 8.35 / 8.32 dB |

Sensitivity: θ_m 0.001° short (4.499°) moves EMP-CMR's peak to −1.449° and costs the constrained
beam 0.09 dB (20.76 / 20.24 / 20.23 dB; white-noise gain 8.72 dB).

**For the user guide.** Three lessons, each asserted in §6:

1. **At high INR, EMP-CMR alone is MVDR.** Projection is the infinite-INR limit of the MVDR
   null, so the projected beam inherits MVDR's peak shift. Its gain is a deeper, estimation-robust
   null on the mainlobe interferer (SMI median −72.5 dB against MVDR's −67.9 dB) and a clean
   covariance for the sidelobe interferers. That is why I2 follows EMP-CMR with a derivative
   constraint at the look direction [5]. The constraint alone on R̂ also holds the peak (the same
   beam on the exact covariance); EMP-CMR first is kept, by inference, for ≈ 4 dB more median null
   (200 SMI trials; a check, not a criterion).
2. **Peak maintenance costs gain, and buys a flat mainlobe.** Holding the peak at 0° costs 2.16 dB
   of white-noise gain against MVDR, and the response varies by 0.53 dB over ±1° instead of 2.11 dB;
   monopulse angle estimation and the tracker downstream need a peak where the steering says.
3. **Inside the 3 dB beamwidth nothing works.** With the interferer at +2.5° the constrained
   stationary point at 0° is only a weak local maximum (1.6 dB above ±1°): the lobes at −7.877° and
   +8.425°, beyond the quiescent first nulls, rise 9.77 and 12.04 dB above it. Over the visible
   region ±90° no linear weight both nulls 2.5° and keeps the look highest: with u = π sin θ, A(u) =
   wᴴa(θ) is a trigonometric polynomial of degree 7.5 and |A| has period 2π, so |A| ≤ |A(0)| gives
   |A(u)| ≥ |A(0)| cos(7.5u) (Bernstein–Szegő, *unverified*), no null within sin θ < 1/15, 3.82°. A
   convex search over all weights agrees: a null at 2.5° leaves a lobe ≥ 1.35 dB above the look.
   Constraints only cost white-noise gain. A negative result, recorded rather than tuned away.

EMP's angle search (§3.5 step 3) beat an earlier draft's rule, classifying eigenvectors by their own
beam peak: with two interferers of equal power the dominant eigenvectors are arbitrary mixtures of
both steering vectors, and both were classed as mainlobe. The search does not depend on how the
eigenvectors mix, nor does B, built from `a(θ_m)` rather than [9]'s eigenvector ([9]'s abstract).

### 4.6 Deliberately not built

| Not built | Why |
| :--- | :--- |
| Gu & Leshem's steering-vector estimation (a quadratically constrained quadratic programme, QCQP) | Needs a convex solver beyond `numpy`/`scipy`; the reconstruction half carries the teaching point. Belongs with the robust beamformers of scenario 016 |
| The Howells–Applebaum and Frost *iterative* loops | They converge to the closed forms built here; least-mean-squares (LMS) convergence is a separate lesson |
| Cross-polarised or terrain-scattered interference | No polarisation or multipath model exists yet; spec 009's propagation factor enters the one-way link as F², not as a multipath interferer |
| `eigen_projection` and `smi_mvdr` functions | Step (4) of EMP-CMR is `adaptive.covariance.orthogonal_projector`, and SMI is `mvdr_weights` on `sample_covariance` |

### 4.7 Workstream boundary

This scenario claims:

```
config/scenario_013_interference_{sidelobe,mainlobe_edge}.toml   (with [verify])
spec/scenario-013-interference.md (deleted by the implementing PR)
a row in the Scenarios table of docs/README.md
src/radar_forge/interference.py                (new)
src/radar_forge/array/beamforming.py           (widened: AdaptiveWeights, training_snapshots,
                                                SLC, LCMV, GSC, INCM, EMP-CMR, peak maintenance;
                                                mvdr_weights' rank check)
src/radar_forge/propagation/free_space.py      (free_space_path_loss_linear,
                                                free_space_path_loss_db, one_way_range_m)
src/radar_forge/settings/, scenario.py         ([[noise_interferer]], [adaptive]; [receive_array]
                                                with pulsed bursts)
src/radar_forge/pipeline.py, migration.py      (interferer_noise in synthesise; pulse_compress
                                                per channel: the pulsed channel axis 008 §4.8 awaits)
src/radar_forge/verify/nulling.py              (new: the "nulling" stage), verify/__init__.py
tests/test_beamforming.py, tests/test_interference.py, tests/test_free_space.py (one-way rows)
```

Consumed, never edited: `array/geometry.py` and the multi-channel generators (scenario 006);
`array/pattern.py` (spec 008); `adaptive/covariance.py` (spec 007: `sample_covariance`,
`dominant_subspace`, `orthogonal_projector`); `dsp.py` (windows included) and `detection.py`.
Spec 009 owns the `propagation_factor_*` keywords on `received_power_w` and
`one_way_received_power_w`; 009's PR creates the latter to §3.5's contract, with A27
(architecture-002's Build order). The robust beamformers (RCB, the robust Capon beamformer; worst
case; robust LCMV) join `array/beamforming.py` in scenario 016 and must reuse `AdaptiveWeights`.

## 5. Build Sequence

```
  1. propagation/free_space.py  + free_space_path_loss_linear/_db, one_way_range_m
             |                    (one_way_received_power_w is 009's)        (Friis; A26, A28, A29)
  2. interference.py            + NoiseInterfererSources, noise_interferer_sources,
             |                    interferer_noise                            (D15)
  3. array/beamforming.py       + AdaptiveWeights, training_snapshots; mvdr_weights' rank check
             |                                                                (D16; §4.3)
  4.                            + slc_weights, lcmv_weights, gsc_weights;
             |                    SMI = mvdr_weights on sample_covariance     (baselines first)
  5.                            + incm_covariance                             (Gu & Leshem)
  6.                            + emp_cmr_weights (orthogonal_projector, dominant_subspace),
             |                    peak_maintained_weights
  7. settings/, scenario.py,    [[noise_interferer]], [adaptive], fixed [[target]];
     pipeline.py, migration.py  pulsed bursts on a [receive_array], compressed per channel
  8. verify/nulling.py          the "nulling" stage; config/scenario_013_interference_*.toml
             |
  9. tests: unit tests per step, then the [verify] tables (tests/test_scenarios.py)
```

| Step | Module | Lines after | Notes |
| :--- | :--- | ---: | :--- |
| 1 | `propagation/free_space.py` *(edit)* | ≈ 550 | 454 today (`propagation.py`); 009's PR adds ≈ 35 with `one_way_received_power_w`, so ≈ 490 when this PR starts; this PR adds ≈ 60, ≈ 550 by architecture-002's size ledger. Additive: `received_power_w`, which covers monostatic and bistatic, untouched. R10 warns past 500; it is one concept (the free-space link) |
| 2 | `interference.py` *(new)* | ≈ 150 | Consumes `PropagationPaths`, `steering_vectors` and `thermal_noise`'s conventions; adds no field to any of them |
| 3–6 | `array/beamforming.py` *(widen)* | ≈ 470 | ≈ 110 after the refactor, plus ≈ 360: one function per step of §3.5, each returning its intermediate quantities. Baselines are built and tested before the current methods derived from them. Scenario 016 adds ≈ 160 more |
| 7 | `settings/`, `scenario.py`, `pipeline.py`, `migration.py` *(edit)* | + ≈ 30, + ≈ 30, ≈ 560, ≈ 652 est. | `settings/` is today's `settings.py` (427 lines) split by domain in architecture-002's PR 4, which lands within build order 1, before this PR at build order 2 (architecture-002's Build order); which of its modules takes the two new tables is the implementer's. `scenario.py`, `pipeline.py` and `migration.py` are 607, 532 and 642 lines today; `pipeline.py` has 009's ≈ 6 first and stays far under 800. TOML order: `[scenario] [[target]] [scans] [[noise_interferer]] [site.tx] [[burst]] [receive_array] [receiver] [adaptive] [verify]`: the truth, the sources, the transmit end, the receive end, then processing. `[receive_array]` is 006's table unchanged; a `[[target]]` with `position_enu_m` and `velocity_enu_mps` instead of `trajectory_path` is the fixed geometry, which the settings' `Target` (`settings.Target` on main) already reads. Today the pulsed chain has one channel: `scenario.py` refuses `[receive_array]` with a pulsed burst, because `migration.pulse_compress` compresses a whole-PRI (pulse repetition interval) cube as one stream with no channel axis (a row-by-row `matched_filter` would cut the echo at sample 92, whose 25 samples run past the row's 100). This step lifts that refusal and compresses each channel as one stream (≈ 10 lines, est.); it is the later slice spec 008 §4.8 waits for. `[migration]` stays single-channel: `pipeline.py` runs `compensate_migration` on the cube when it is set, and 013's configs set none |
| 8 | `verify/nulling.py` *(new)* | ≈ 400 | Registers `nulling` with its `[verify]` keys (§6); writes §3.6's files |
| 9 | tests | — | `dsp.py`, `detection.py` consumed unchanged; scenarios 001 and 006 pass their `[verify]` tables throughout |

## 6. Acceptance Criteria

Unit criteria live in `tests/test_beamforming.py`, `tests/test_interference.py` and
`tests/test_free_space.py` (A26, A28; A27 with 009's PR); A3 is spec 008's pattern table (its
`tests/test_pattern.py`). End to end: the configs' `[verify]` tables, checked by the `nulling`
stage, run by `tests/test_scenarios.py` (`slow`). Monte Carlo criteria use fixed seeds and a stated
confidence band, never a loosened tolerance (`readability/test.md`, "Writing a test"). Numbers are
stable, as other specs cite them; A2 and A20–A23 are unused.

| # | Criterion | Bound | Justification | Variant |
| :--- | :--- | :--- | :--- | :--- |
| A1 | One-way budget: INR per element, aircraft SNR, I/S | 43.65 dB, 24.17 dB, 68.62 dB; `rtol = 1e-12` on the linear values against the closed forms | a handful of float64 operations | I1 |
| A3 | Quiescent patterns (spec 008's `array/pattern.py`): uniform `beamwidth_3db_rad` 6.3486°, `beamwidth_first_null_rad` 14.3615°, `peak_sidelobe_level_db` −13.15 dB; Taylor −30 dB 8.0550°, 21.6857°, −30.05 dB | ±0.001°, ±0.01 dB on the values quoted here | spec 008 finds each width by root-finding (its D32); the 3 dB width at exactly −3.0 dB, full widths | all |
| A4 | Optimum SINR: matrix form equals the one-interferer closed form; −0.0422 dB against N·SNR | `rtol = 1e-10` | linear algebra | I1 |
| A5 | **Clairvoyant null**: MVDR response at +26° equals `\|ρ\|²/(1 + N·INR·(1 − \|ρ\|²))²` = −131.45 dB re look | `rtol = 1e-6` on the amplitude | a cancellation: relative error ≈ ε/amplitude ≈ 1e-9 | I1 |
| A6 | **RMB**: mean SMI loss over 500 iid trials at K = 2N = 32, unloaded | within ±0.0153 (4σ of the mean) of 0.5455 | Beta(18, 15) variance; seeded | I1 |
| A7 | **SMI null depth**: in every one of 500 trials at K = 32, unloaded, response at +26° ≤ −50 dB re look and residual interference at the output below thermal noise | worst observed −57.59 dB and −6.17 dB | the residual must sit below the floor or the aircraft is not detected | I1 |
| A8 | **Diagonal loading**: at K = 8 < N, unloaded SMI raises `ValueError`; loaded at 10 dB above noise, mean loss over 500 trials ≤ 1 dB | measured 0.526 dB | Carlson [7] for loading; support ≈ 2× interference rank (rank 1) *unverified*, not in [7]'s abstract; the 10 dB level uncited | I1 |
| A9 | **SLC**: exact-covariance SLC (taps 7, 8) within 1 dB of optimum and response at +26° ≤ −100 dB re look | 23.67 vs 24.13 dB; −107.7 dB | two DOF suffice for one interferer | I1 |
| A10 | **LCMV constraints** `‖Cᴴw − f‖∞` | ≤ 1e-12 (measured 1.27e-16) | machine precision on a 3×3 solve | I1 |
| A11 | **GSC equals LCMV** | `rtol = 1e-9` on the weights (measured 1.97e-11) | linear algebra | I1, I2 |
| A12 | **Self-nulling, the baseline failing**: SMI with the cell under test in training, mean SINR over 500 trials at K = 32, against the cell under test excluded | ≥ 3 dB worse (measured 6.54 dB at 0°, 9.57 dB at 1° mismatch) | the aircraft's own snapshot in R̂ | I1 |
| A13 | Self-nulling oracle: exact MPDR (minimum power distortionless response: MVDR with the aircraft in the covariance) with 1° mismatch | −12.43 dB vs MVDR 23.85 dB, `rtol = 1e-9` | closed-form evaluation, no sampling | I1 |
| A14 | **INCM fixes it**: with the cell under test in training, mean SINR within 0.5 dB of optimum at 0° and within 1 dB at 1° mismatch | measured 23.95 and 23.70 dB vs 24.13 dB | Gu & Leshem [8] | I1 |
| A15 | **I2 baseline failing**: MVDR peak shift, exact covariance; unloaded SMI median over 200 trials; every trial | 1.428° exact; median ≥ 1.0° (1.490°); every trial ≥ 0.1° (min 0.522°; 0.19 % of 20 000 trials fall under 0.4°, none under 0.1°) | peak walks off the aircraft | I2 |
| A16 | **I2 SLC failing**: exact-covariance SLC SINR at 0° | ≥ 10 dB below MVDR (7.44 vs 23.02 dB) | two central taps cannot null 4.5° without cancelling the beam | I2 |
| A17 | **I2 current method**: EMP angle estimate within 0.02° of 4.5° in every trial (std 0.001°); peak-maintained beam's mainlobe peak within 0.01° of 0° in every one of 200 trials; null at +4.5° ≤ −50 dB re look in every trial (worst −56.8 dB); constraint residual ≤ 1e-12 | as stated | derivative constraint [5] on the EMP-CMR covariance [9] | I2 |
| A18 | I2 cost of maintenance: exact white-noise gain at look 8.73 dB (MVDR 10.89 dB), at the exact θ_m; SINR over ±1° varies by ≤ 0.6 dB (measured 0.53 dB) vs MVDR's 2.11 dB | `rtol = 1e-9` on the exact values | the price is stated, not hidden | I2 |
| A19 | **I2 negative result**: interferer at +2.5°, peak-maintained beam's look gain re its highest lobe | ≤ −10 dB (measured −12.04 dB, the lobe at +8.425°) | §4.5 lesson 3 | I2 |
| A24 | **I1 end to end**: over 20 scans, the aircraft is **not** detected on the quiescent uniform or Taylor beam in any scan, and **is** detected after SMI-MVDR (K = 32, unloaded, cell under test excluded) in every scan, within one range and one Doppler bin | ideal-detector Pd (§3.5's Detection row) 2.239e-06 / 6.552e-05 before; ≥ 0.999999 after at the RMB 0.1 % quantile (CA-CFAR with 16 reference cells: 0.99999). `[verify]`: `quiescent_detection_fraction_max = 0.0`, `adapted_detection_fraction_min = 1.0`, with the core `truth_within_bins = 1.0` | detected after cancellation, not before | I1 |
| A25 | **Weights never applied silently**: no function this slice adds to `array/beamforming.py`, and neither `mvdr_weights` nor `conventional_weights`, returns an array with a range or Doppler axis, and none mutates its input; `apply_weights` is the only one that takes a cube | static and runtime check | D16 | all |
| A26 | **Free-space path loss**: `free_space_path_loss_db` at 10 GHz, 10 km is 132.4478 dB (MathWorks `fspl` worked value [14]); doubling the range adds 20 log₁₀ 2 = 6.0206 dB; `free_space_path_loss_linear` raises `ValueError` at and inside `λ/(4π)` (2.3857 mm at 10 GHz) | ±5e-5 dB on the worked value (its printed precision); `rtol = 1e-12` on the doubling | closed form; a published value | unit |
| A27 | **Two-way is two one-way links**: `received_power_w` equals `one_way_received_power_w(P_t, G_t, 1, λ, R_T) · 4πσ/λ² · one_way_received_power_w(1, 1, G_r, λ, R_R)` for a bistatic geometry (19 601 m, 5516.18 m) | `rtol = 1e-12` (measured 2.2e-16) | the radar equation factored, an independent re-derivation | unit |
| A28 | **The one-way range inverts the one-way link**: `one_way_received_power_w` at `one_way_range_m(..., received_power_w)` equals `received_power_w`; with `P_t G_t G_r` = 1 W and `received_power_w` = 10^(−13.24478) W at 10 GHz the range is 10 000 m (A26's worked value read backwards); halving `received_power_w` multiplies the range by √2 | `rtol = 1e-5` on 10 000 m (the worked value is printed to 4 decimals of a dB: 1e-5 relative in power); `rtol = 1e-12` on the others | Friis inverted; R ∝ P^(−1/2) | unit |
| A29 | **Coexistence distance, 013's scene**: the radar's detection range of the aircraft with no interference (13.183 dB required, 24.17 dB at 5516.18 m) is 10 381.8 m; `one_way_range_m` for the S2 main beam (1 kW, 30 dBi) at the noise power of §3.4's co-channel receiver (1.8992e-12 W) is 1 766 438 m; their ratio is 170.148 | `rtol = 1e-6` on each | closed forms | I1 |

A12, A15, A16 are the baselines failing, A19 the current beam's limit; A14, A17, A24 the current
methods succeeding; A26–A29 the one-way link's closed forms (A29: its reach against the two-way's).

## References

.. [1] P. W. Howells, "Intermediate frequency side-lobe canceller," U.S. Patent 3,202,990,
       Aug. 24, 1965.
.. [2] S. P. Applebaum, "Adaptive arrays," *IEEE Trans. Antennas Propag.*, vol. AP-24, no. 5,
       pp. 585-598, Sep. 1976.
.. [3] O. L. Frost, "An algorithm for linearly constrained adaptive array processing,"
       *Proc. IEEE*, vol. 60, no. 8, pp. 926-935, Aug. 1972.
.. [4] L. J. Griffiths and C. W. Jim, "An alternative approach to linearly constrained adaptive
       beamforming," *IEEE Trans. Antennas Propag.*, vol. AP-30, no. 1, pp. 27-34, Jan. 1982.
.. [5] K. Buckley and L. J. Griffiths, "An adaptive generalized sidelobe canceller with
       derivative constraints," *IEEE Trans. Antennas Propag.*, vol. 34, no. 3, pp. 311-319,
       Mar. 1986, doi:10.1109/TAP.1986.1143832 (Crossref record; paper level).
.. [6] I. S. Reed, J. D. Mallett and L. E. Brennan, "Rapid convergence rate in adaptive arrays,"
       *IEEE Trans. Aerosp. Electron. Syst.*, vol. AES-10, no. 6, pp. 853-863, Nov. 1974.
.. [7] B. D. Carlson, "Covariance matrix estimation errors and diagonal loading in adaptive
       arrays," *IEEE Trans. Aerosp. Electron. Syst.*, vol. 24, no. 4, pp. 397-401, Jul. 1988.
.. [8] Y. Gu and A. Leshem, "Robust adaptive beamforming based on interference covariance matrix
       reconstruction and steering vector estimation," *IEEE Trans. Signal Process.*, vol. 60,
       no. 7, pp. 3881-3885, Jul. 2012.
.. [9] X. Yang, Z. Zhang, T. Zeng, T. Long and T. K. Sarkar, "Mainlobe interference suppression
       based on eigen-projection processing and covariance matrix reconstruction," *IEEE Antennas
       Wireless Propag. Lett.*, vol. 13, pp. 1369-1372, 2014, doi:10.1109/LAWP.2014.2339224.
.. [10] H. L. Van Trees, *Optimum Array Processing* (Part IV of *Detection, Estimation, and
        Modulation Theory*), Wiley, 2002. Cited at book level: the chapter holding the optimum
        SINR was not opened.
.. [11] H. T. Friis, "A note on a simple transmission formula," *Proc. IRE*, vol. 34, no. 5,
        pp. 254-256, May 1946. Cited at paper level (bibliographic record).
.. [12] M. A. Richards, *Fundamentals of Radar Signal Processing*, 2nd ed., McGraw-Hill, 2014.
        Cited at book level (detection of a non-fluctuating target; the section was not opened).
.. [13] J. Capon, "High-resolution frequency-wavenumber spectrum analysis," *Proc. IEEE*,
        vol. 57, no. 8, pp. 1408-1418, Aug. 1969.
.. [14] The MathWorks, "fspl: Free space path loss," MATLAB documentation (R2026b),
        https://www.mathworks.com/help/phased/ref/fspl.html: `L = 20 log10(4πR/λ)`, clamped to
        0 dB for `R ≤ λ/(4π)`; worked value 132.4478 dB at 10 GHz and 10 km. Names and numbers
        only; proprietary.
