# Scenario 015 — Receiver chain: front end, digital down-conversion, channel impairments and pilot-tone calibration

## Read this first

This scenario models the receiver between each of 16 elements and the data cube. Today's cube is a
perfect receiver's, which hides how a receiver filters noise and nearby signals and how far the
channels disagree, the limit on every beam. Here each element's baseband echo gets its channel's
errors (§4.2), then `receive` moves it to a real **IF** (intermediate frequency, 5 MHz), adds noise
and an off-channel tone, samples it and **digitally down-converts** it (DDC: mix to 0 Hz, low-pass
filter, keep 1 sample in 8, crop the delay) into today's `(n_pulses, n_samples, n_rx)` cube at
2.5 MHz; with no `[front_end]` TOML table it is today's, bit for bit (A1). Each run compares a
**baseline**, a textbook shortcut expected to miss by a stated amount, with the **current** method,
the one this spec builds, on one data set, passing when §6's criteria (A labels) hold:

- **C1, front end:** with no filter, decimation folds an 8 MHz tone onto ±0.5 MHz, 3.01 dB above its
  input power (A6b); the 145-tap filter cuts it 84.88 dB, input to output (A6: ≥ 81.82 dB).
- **C2, channel mismatch,** on the digital IF (no image): over 400 draws of gain, phase and delay
  errors, median **PSL** (top sidelobe over its peak, lower is better) rises from an ideal −34.73 to
  −14.77 dB. At the band edge a one-tone **pilot** (a known signal on each channel) leaves a median
  −23.59 dB (A10b: ≥ ideal + 6 dB), 9 tones a 95th percentile −33.56 dB (A10c: ≤ ideal + 1.5 dB).
- **C3, IQ imbalance and phase noise,** on an analog **IQ** (in-phase and quadrature) mixer, with a
  mirror **image** 28.200 dB down (**IRR**, higher is better). After drift a stale pilot gives
  32.18 dB, **blind** correction (no pilot: `w` in `y = z + w·z*` zeroes `E[y²]`) 48.71 dB (A13b:
  stale < 40 dB, blind ≥ 40 dB). One transmit-receive **LO** (local oscillator) leaks 37.6 dB less
  phase noise 195 Hz off the carrier, for a 10 µs delay, than two independent ones (A15: ≥ 30 dB).

One PR builds §5's seven steps, after architecture-002's `array/` and `settings/`, 008's beam
metrics (`array/pattern.py`) and 013's pulsed burst with a receive array. Edges: an interferer off
0–10 MHz raises `ValueError`, a weak pilot is accepted (§3.5); rate clashes fail (§4.1).

## 1. Status & Purpose

**Status: specified, not implemented.** It depends on `spec/architecture-002-packages.md`'s package
refactor (the array modules under `array/`), on spec 008's `array/pattern.py` for the beam metrics
it quotes, and on spec 013, which lets a pulsed burst have a `[receive_array]` and compresses each
channel (`scenario.py` refuses the pair today). The front end is an optional stage, chosen by a
`[front_end]` table as `[site.rx]` chooses a bistatic geometry in scenario 002. Without it the
direct-baseband path, the right idealisation for teaching range and Doppler, is unchanged (A1).

**Words** used below in one sense each:

- **RF**: radio frequency. **ADC** (analog-to-digital converter): here ideal, real-valued, 20 MHz.
  **NCO** (numerically controlled oscillator): the digital mix by `e^{−j2π f_IF n/fs}`. **Decimate
  by D**: low-pass filter, then keep one sample in D. **SNR**, signal to noise; **INR**,
  interference to noise; **CW**, a continuous-wave tone.
- **FIR** (finite impulse response) filter: its **taps** are the coefficients `h[k]`. **Passband**
  ±1 MHz, kept, its edge the **band edge**; **stopband** beyond ±1.5 MHz, suppressed. **ENBW**
  (equivalent noise bandwidth): the brick-wall width with equal noise, `fs_adc·Σh²/(Σh)²`.
  **Polyphase decimator**: the filter split into D branches at the output rate, 1/D of the
  arithmetic (**MAC**s, multiply-accumulates) of **filter-then-discard**, the direct form it equals.
  **Channeliser**: the branches plus an inverse FFT (fast Fourier transform): every 2.5 MHz channel.
- **IQ**: in-phase and quadrature, the two parts of a complex sample. **IQ imbalance**: unequal
  gain, or a phase error, between the two analog mixers; it leaves an **image**, the signal's mirror
  at −f. **IRR** (image-rejection ratio): the signal's power over its image's.
- **LO** (local oscillator): the receiver's frequency reference. Its **phase noise** `L(f)` (dBc/Hz)
  leaks a target into neighbouring Doppler bins, the **Doppler skirt**. **Range correlation**:
  transmit and receive share one LO, so its noise cancels for a near target.
- **CRB** (Cramér–Rao bound): the least variance of an unbiased estimator. **PRF** (pulse repetition
  frequency) is 1/**PRI** (pulse repetition interval); a **CPI** (coherent processing interval) is
  one burst. **CPE** (common phase error) correction: each channel's phase per pulse, measured on
  the pilot in a gate at the end of each PRI, then removed.

### 1.1 Upstream inspiration

| Upstream | What it is | What radar-forge takes | Licence | Baseline or current |
| :--- | :--- | :--- | :--- | :--- |
| Crochiere & Rabiner, *Multirate Digital Signal Processing*, 1983 [1] | The multirate textbook: decimation, polyphase decomposition | The noble identity: filter-then-discard equals the polyphase form at 1/D the arithmetic | book, written from equations; not opened (*unverified*); SciPy's `upfirdn` [13] (opened) cites Vaidyanathan 1993, p. 129, for the same structure | Oracle: filter-then-discard (A3) |
| Harris, *Multirate Signal Processing for Communication Systems*, 2004 [2]; Harris, Dick & Rice, IEEE TMTT 2003 [3] | Polyphase channelisers for digital receivers | The M-path polyphase decimator and the FFT channeliser that down-converts every channel at once | book and paper, written from equations; not opened (*unverified*) | **Current** |
| GNU Radio `gr-filter` `pfb_channelizer_ccf` [14] | Production polyphase channeliser | Structure only, as a cross-check of the channeliser's indexing; its docs (opened) cite [2]'s Chapter 6 | GPL-3.0; never vendored | Reference |
| liquid-dsp `firpfbch` | Polyphase filter-bank channeliser in C | Structure only | MIT | Reference |
| arlpy `signal` (org-arl, v1.9.3) [12] | `bb2pb` and `pb2bb`: the mix by `√2·e^{±j2π f_c n/fs}`, then for `pb2bb` a 127-tap `firwin` low-pass run forwards and backwards (`filtfilt`) and `resample_poly`; `nco`, a phase-accumulator oscillator | A numeric cross-check of §3.5's up-conversion and DDC contracts: the same `√2` (a real tone of power 1 comes out with `|y|²` = 1) and the same carrier signs. Its filter is zero-phase and non-causal, so it is not the streaming decimator. It pins NumPy < 2 and SciPy < 1.14: run it in its own environment, never as a dependency | BSD-3-Clause; nothing copied | Cross-check |
| Parks & McClellan, IEEE TCT 1972 [4], via `scipy.signal.remez` | Equiripple FIR design | The decimation filter's design; the window method is the baseline it beats | paper, not opened (*unverified*); SciPy [13], BSD-3 (existing dependency), whose `remez` (opened) cites McClellan & Parks 1973 | Current (equiripple) / baseline (Kaiser window) |
| Tarighat, Bagheri & Sayed, IEEE TSP 2005 [5] | IQ-imbalance model and pilot-based compensation | The `K1·s + K2·s*` model; the pilot-tone estimator is derived here (§3.5) | paper, written from equations; not opened (*unverified*) | Baseline |
| Anttila, Valkama & Renfors, IEEE TVT 2008 [6] | Blind, circularity-based IQ-imbalance compensation | The criterion: drive `E[y²]` to zero on operating data; the one-tap block form is derived here (§3.5) | paper, written from equations; not opened (*unverified*) | **Current** |
| Raven, Proc. IEEE 1966 [7]; Budge & Burt, IEEE NRC 1993 [8] | Master-oscillator requirements; range correlation of LO phase noise | The `4·sin²(π f τ)` filter on a common LO's phase noise | paper, written from equations; not opened (*unverified*); arXiv:2405.09680 [16] §III-A Eq. (11) (opened) writes the same `φ(t − τ) − φ(t)` | Current (the closed form is still the truth) |
| IEEE Std 1139-2008 [9] | Definitions of phase-noise quantities | `L(f) = S_φ(f)/2`, one-sided | standard, written from definitions; not opened (*unverified*) | — |
| Mailloux, *Phased Array Antenna Handbook*, 2005 [10] | Random-error effects on array patterns | The mean sidelobe floor `σ²·Σw²/(Σw)²`, a small-error form (§3.5) | book, written from equations; not opened (*unverified*) | Oracle |

---

## 2. Overview & Geometry

The scene is scenario 001's: the Duke Receiver site and the lead aircraft's track from
`data/flight_coordinates.csv`. The receive side becomes the shared 16-element ULA (uniform linear
array) of scenario-006 D13. The slice adds what sits between each element and the cube:

```
     element n  (n = 0..15, half-wavelength ULA, scenario-006 D13)
         |
         v
  [ RF/IF analog ] -- group delay tau_n, complex gain g_n, per-pulse LO phase (array/impairments.py)
         |                                   ^ common LO phase noise phi(t)     (signal.py)
         |                                   | pilot injected here, one source split to all channels
         +------------------- digital_if ---------------------+------ analog_iq ------+
         v                                                    |                         v
  real IF at f_IF = 5 MHz                                     |       quadrature mixer at RF/IF
  + wideband thermal noise, N0 = k T0 F over 0..10 MHz        |       + noise, then IQ imbalance
  + off-channel CW interferer at f_IF + 3 MHz                 |         z = K1 s + K2 s*
         |                                                    |                         |
         v  ADC, real, 20 MHz                                 |                         |
  NCO: x * sqrt(2) exp(-j 2 pi f_IF n / fs)  complex, 20 MHz  |                         |
         |                                                    |                         |
         v                                                    |                         |
  lowpass + decimate by 8, polyphase  (front_end.py)          |                         |
         |   complex, 2.5 MHz                                 |                         |
         v                                                    |                         |
  drop the 9-sample group delay                               |                         |
         +----------------------------------------------------+-------------------------+
         v
  cube (n_pulses, n_samples, n_rx) = (256, 100, 16), complex, 2.5 MHz  -- the direct path's layout
         |
         v
  migration.pulse_compress -> dsp.doppler_fft (pipeline.range_doppler_product)   <-- UNCHANGED
  array/calibration.py  pilot -> ChannelCalibration       (parameters only, D21)
  array/beamforming.py  (scenario 006) consumes the calibration
  verify/front_end.py   stage "front_end" -> front_end.csv, calibration.csv, front_end.png
```

Sample rate at each stage, digital-IF path:

| Stage | Signal | Rate | Noise bandwidth |
| :--- | :--- | ---: | ---: |
| Synthesis | complex baseband, noiseless, `pulsed_baseband` at the ADC rate | 20 MHz complex | — |
| Up-conversion | real IF, signal at 4–6 MHz | 20 MHz real | — |
| ADC input | + thermal noise + interferer | 20 MHz real | **10 MHz** (first Nyquist zone) |
| NCO mix | complex, signal at 0 Hz, its negative-frequency copy at −10 MHz | 20 MHz complex | 20 MHz |
| Polyphase decimator | lowpass ±1.0 MHz, stop ≥1.5 MHz, keep 1 in 8 | **2.5 MHz complex** | ENBW **2.3057 MHz** |

The analog-IQ path skips the IF: it is today's direct-baseband synthesis followed by an explicit
IQ-imbalance model. Which path a variant uses is a TOML choice (§3.4).

---

## 3. Parameter Matrix

### 3.1 Array, site and waveform

| Parameter | Value | Source |
| :--- | :--- | :--- |
| Site, target track | Duke Receiver; `data/flight_coordinates.csv` | Scenario 001's configs, unchanged |
| Array | 16-element ULA, `n_rx = 16`, spacing λ/2 = **15.296 mm** | Shared ground array, scenario-006 D13 |
| Steering vector | `a_n = exp(+j·2π·(p_n·u)/λ)`, unnormalised, `y = wᴴx` | Scenario-006 D13 |
| Beam taper | Taylor [11], 35 dB, n̄ = 6 (`dsp.py` `window("taylor", 16, sidelobe_level_db=-35.0)`, which picks n̄ = 6) | Ideal PSL **−34.73 dB**, 3 dB beamwidth **8.4933°** (at −3.000 dB; 8.5073° at half power, −3.0103 dB), first-null beamwidth **23.9866°** (half angle 11.9933°), by spec 008's `array/pattern.py` (`peak_sidelobe_level_db`, `beamwidth_rad` at 3 dB, `beamwidth_first_null_rad`) |
| `carrier_frequency_hz` | 9.8 GHz, λ = **30.591 mm** | Scenario 001 |
| Waveform | Scenario-001 **S2**: linear-FM (LFM) pulse, `bandwidth_hz` 2.0 MHz, `chirp_duration_s` 10 µs, `prf_hz` 25 kHz | `config/scenario_001_pulsed_medium_prf.toml`. S2, not S1, because a front end must carry the signal's RF bandwidth: S1's FMCW (frequency-modulated continuous-wave) deramp collapses the 2 MHz sweep to a beat tone before sampling, so a real-IF chain in front of it would teach nothing about the 2 MHz channel; S2 samples the signal itself |
| Output `sample_rate_hz` | 2.5 MHz, 100 samples/PRI, `n_pulses` 256 | Scenario-001 S2 |
| `noise_figure_db` | 3.0 | Scenario 001 |

### 3.2 Front end (`[front_end]`, digital-IF path)

| Parameter | Value | Derived / why |
| :--- | :--- | :--- |
| `adc_sample_rate_hz` | 20.0 MHz, real | `decimation_factor · sample_rate_hz` |
| `if_frequency_hz` | 5.0 MHz | `fs/4`: the NCO is the sequence `1, −j, −1, +j` |
| `decimation_factor` | 8 | 20 MHz → 2.5 MHz |
| `passband_edge_hz`, `stopband_edge_hz` | 1.0 MHz, 1.5 MHz | Stop edge `fs_out − f_pass`: nothing that folds into ±1 MHz survives |
| `passband_ripple_db`, `stopband_attenuation_db` | 0.1 (peak to peak), 80 | Design targets |
| Filter design | `scipy.signal.remez`, stopband weight 100, **145 taps** (odd, 16k+1), normalised to unit gain at 0 Hz | Achieves **0.0960 dB** ripple, **84.83 dB** stopband. 145 is the shortest odd length 16k+1 that meets 0.1 dB / 80 dB: 129 (k = 8) gives 0.19 dB and 79.04 dB at weight 100 and fails at 57.6 too. Weight 100 is a choice, not a rule: the textbook δp/δs = 57.6 also meets both at 145 taps (0.0815 dB, 81.42 dB) |
| Filter group delay | 72 input samples = **9 output samples** = 3.6 µs | (145 − 1)/2 = 72 = 9 × 8. The crop is an index when `(N − 1)/2` is a multiple of D = 8, so `N − 1` is a multiple of 16: an odd length `16k+1` |
| Polyphase branches | D = 8 branches of 19 taps each (145 taps zero-padded to 152) | 145 MACs per output, against 1160 for filter-then-discard |
| Window-method baseline | Kaiser window (`scipy.signal.firwin`), its β and cutoff searched in 0.05 and 5 kHz steps: **179 taps** at β 7.95 and cutoff 1.215 MHz are the fewest odd length that meets 0.1 dB / 80 dB (0.094 dB, 80.07 dB). `kaiserord`'s estimate (SciPy [13], opened, cites Oppenheim & Schafer), 202 taps at β 7.857, reaches only 79.02 dB at the 1.25 MHz midpoint cutoff | Why equiripple is the design: for the same specification a window needs 34 more taps |
| ENBW | **2.3057 MHz** = 0.9223 · `fs_out` | `fs_adc · Σh²/(Σh)²` |
| Interferer | CW at `if_frequency_hz + 3.0 MHz` = 8 MHz, `interference_to_noise_db` = 50 dB | INR referred to the ADC's real noise power |
| Interferer, no filter | Folds to **±0.500 MHz**, inside the passband, at +3.01 dB total | +3 MHz → `3.0 − 2.5`; its +7 MHz line → `7.0 − 7.5`. The two lines have equal power, each the tone's input power (a real tone of power P is two lines of P/2; the `√2` mix doubles each to P), so the total is 2P: +3.01 dB (`s015_chain.py`) |
| Interferer, channeliser | Channel 3 (center 7.5 MHz), +0.5 MHz offset; the signal is channel 2 | `round(f / (fs_adc/D))` |
| ADC | Ideal, no quantisation | §4.6 |

**For the user guide.** Noise and SNR, with `N0 = k·T0·F` = **7.9888e-21 W/Hz**:

| Quantity | Value |
| :--- | ---: |
| Real noise at the ADC, `N0·fs_adc/2` | 7.9888e-14 W |
| Complex noise per output sample, `N0·fs_adc·Σh²` | **1.8420e-14 W** |
| Ideal receiver's assumed noise, `N0·fs_out` | 1.9972e-14 W (0.351 dB higher) |
| SNR gain, real ADC to output, `10·log10(fs_adc / (2·ENBW))` | **6.372 dB** |
| The same, decomposed | `10·log10 8` (9.031) − 3.010 (real ADC: noise occupies `fs/2`) + 0.351 (ENBW is 0.9223 `fs_out`) |
| Simulated (40 000 output samples) | 6.356 dB |
| Interferer suppression, predicted `−10·log10(|H(3 MHz)|² + |H(7 MHz)|²)` | **84.88 dB** (simulated 84.88 dB). The real CW tone has two spectral lines after the NCO, +3 MHz and −13 MHz (which folds to +7 MHz at the 20 MHz rate); both fall in the stopband, so the bound is `A_s − 10·log10 2` = **81.82 dB**, not `A_s` |

The output noise is 0.351 dB below the ideal `N0·fs_out` because the ideal receiver assumes a
brick-wall filter as wide as the 2.5 MHz band, and a real filter's ENBW is 0.9223 of it. Neither is
wrong; the front-end path reports its own `noise_power_w`, and the gap is a teaching quantity.

### 3.3 Impairments (`[impairments]`) and pilot (`[calibration]`)

| Parameter | C2 | C3 | Model |
| :--- | :--- | :--- | :--- |
| `gain_error_rms_db` | 1.0 | — | `|g_n|` log-normal |
| `phase_error_rms_deg` | 20.0 | — | `arg g_n` Gaussian |
| `group_delay_rms_s` | 20 ns | — | `H_n(f) = g_n·exp(−j2π f τ_n)` at baseband; carrier phase is in `g_n`. 20 ns is about 4 m of cable at 0.67 c, plausible before calibration; it shifts the echo 20 ns against the compressed pulse's 500 ns (1/B), so its only visible effect is the phase slope: **7.200°** rms at the band edge (±1 MHz), 4.157° rms averaged over the band |
| `iq_gain_imbalance_db`, `iq_phase_imbalance_deg` | — | 0.5, 3.0 (drifted to 0.8, 5.0 for A13) | `K1 = (1 + g·e^{−jφ})/2`, `K2 = (1 − g·e^{+jφ})/2` |
| Common LO phase noise `L(f)` | — | −60, −85, −105, −125, −145 dBc/Hz at 100 Hz, 1 k, 10 k, 100 k, 1 MHz; log-log interpolated, flat outside, band-limited to ±1.25 MHz | Total **1.049°** rms: `S_φ = L(|f|)` integrated over ±1.25 MHz, both sides |
| `channel_lo_phase_rms_deg` | — | 5.0 per channel per pulse | Independent synthesisers re-locking each pulse |
| Draws | seeded, `[scenario].seed` | | `readability/code.md`'s NumPy practice: randomness takes an `rng` or a `seed` from the caller |

| Pilot parameter | Value | Derived |
| :--- | :--- | :--- |
| Injection | One source, split to every channel's input (equivalently a boresight far-field source, `a(0) = 1`) | Single reference; channel 0 is the anchor |
| `pilot_n_samples` | 1000 at 2.5 MHz (0.4 ms) | — |
| `pilot_snr_db` | 20.0 per sample per channel, total over all tones | — |
| Baseline pilot | one tone at 0 Hz | Phase CRB **0.128°** per channel, **0.181°** relative to the reference |
| Current pilot | 9 tones, −0.8 … +0.8 MHz in 0.2 MHz steps, equal power, on FFT bins | Phase-at-center CRB 0.128°; delay CRB **0.689 ns**, **0.975 ns** relative to the reference |
| CPE pilot gate (C3) | last 20 samples of each PRI (8 µs), SNR 30 dB; echoes that reach it are blanked: start delays 22–40 µs with the 10 µs pulse, bistatic ranges 6.60–11.99 km | Per-pulse differential phase CRB **0.405°** |

### 3.4 The three variants

| | **C1** `front-end-ddc` | **C2** `channel-mismatch` | **C3** `iq-phase-noise` |
| :--- | :--- | :--- | :--- |
| Front-end path | digital IF | digital IF: no IQ image can arise, so the PSL rise is gain, phase and delay alone | **analog IQ**, where the image arises (and digital IF for the A12 contrast) |
| Interferer | CW, +3 MHz, 50 dB INR | none | none |
| Impairments | none | gain, phase, group delay | IQ imbalance, common LO phase noise, per-channel LO phase |
| Calibration | — | single-tone (baseline) vs 9-tone pilot (current) | pilot IQ (baseline) vs blind circularity (current); pilot-gate CPE |
| What it teaches | Where decimation's SNR gain comes from; how far the stopband pushes the interferer, and where it lands without it; polyphase = filter-then-discard | Sidelobe rise and recovery; why a tone cannot calibrate a delay | Digital DDC has no image; range correlation, its Doppler skirt against the closed form; what calibration cannot fix |

Sidelobe levels for C2, 400 seeded draws, Taylor 35 dB weights, pattern from the effective weights
`w_n·c_n(f)/ĉ_n(f)` against the true manifold, each PSL over its own pattern's peak:

| Case | PSL median | PSL 95th pct | Mean sidelobe power |
| :--- | ---: | ---: | ---: |
| Ideal | −34.73 dB | — | — |
| Uncalibrated (predicted floor `σ²·Σw²/(Σw)²` = **−19.81 dB**; the PSL, the highest of the sidelobes, sits above their mean: measured, not derived) | −14.77 dB | −11.46 dB | −19.50 dB |
| Single-tone pilot, at band center | −34.36 dB | −34.06 dB | −38.10 dB |
| Single-tone pilot, **at band edge** (+1 MHz) | **−23.59 dB** | −20.72 dB | −28.59 dB |
| 9-tone pilot, at band edge | −34.09 dB | **−33.56 dB** | −38.06 dB |

**For the user guide.** `Σw²/(Σw)²` = 0.07726 (−11.12 dB) for this taper. The single tone calibrates
the center frequency perfectly and leaves `2π f τ_n` untouched; at the band edge that is a 7.2° rms
phase error and an 11 dB sidelobe rise.

**For the user guide.** C3's phase-noise quantities. The two delays are chosen on the 0.4 µs sample
grid, and 160 µs puts `1/τ` = 6.25 kHz exactly on Doppler bin 64 of 256:

| `τ` (bistatic range) | `4 sin²(πfτ)` at 195.3 Hz | at 976.6 Hz | at 4980.5 Hz | at 6250 Hz | Residual rms |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 10 µs (2 997.92 m) | −38.22 dB | −24.24 dB | −10.13 dB | −8.17 dB | 0.0641° |
| 160 µs (47 966.79 m) | −14.15 dB | −0.51 dB | +1.52 dB | **null** (0 in closed form) | 0.2745° |

Doppler skirt per bin relative to the carrier, folded formula of §3.5, with a simulated check
(300 runs):

| Bin (offset) | τ = 10 µs formula / sim | τ = 160 µs formula / sim | Independent oscillators |
| :--- | ---: | ---: | ---: |
| 2 (195.3 Hz) | −81.95 / −81.98 dB | −61.52 / −61.99 dB | −44.36 dB |
| 10 (976.6 Hz) | −83.14 / −82.97 dB | −65.34 / −65.25 dB | −61.81 dB |
| 51 (4980.5 Hz) | −83.15 / −83.45 dB | −76.96 / −77.31 dB | −75.47 dB |
| 64 (6250 Hz) | −83.15 / −83.34 dB | first-order null / −92.02 dB | −77.11 dB |

IQ imbalance at (0.5 dB, 3°): IRR **28.200 dB** closed form and by a simulated tone (the
small-error form `4/(ε² + φ²)` gives 28.06 dB). After blind compensation over one CPI
(K = 25 600 samples per channel), median IRR 48.46 dB and mean residual image −47.25 dB, against
the sample-limited prediction `−10·log10(2K)` = **−47.09 dB**. Drift to (0.8 dB, 5°): raw IRR
23.95 dB. The pilot estimate taken before the drift then gives **32.18 dB**, and blind
re-estimation on the drifted data gives a median of 48.71 dB.

### 3.5 Mathematical contracts

Scenario 001's cube and range-Doppler map hold unchanged; the sign convention is data-001's
(Conventions every file shares: rate positive receding, Doppler = −rate/λ).

| Contract | Statement |
| :--- | :--- |
| Up-conversion | `x[n] = √2·Re{s[n]·e^{+j2π f_IF n/fs_adc}}`. The `√2` keeps real power equal to `|s|²`. `s` is `pulsed_baseband`'s pulse, already centered on 0 Hz (−B/2 to +B/2, `lfm_chirp`'s default), so no frequency shift is needed |
| Thermal noise at the ADC | Real Gaussian, variance `N0·fs_adc/2`, `N0 = k·T0·F` (W/Hz, one-sided), drawn from a **child** generator of the scenario seed, so the parent stream is not consumed |
| Interferer | `√(2·P_i)·cos(2π(f_IF + Δf)n/fs_adc + ψ)`, `P_i = INR·N0·fs_adc/2`; `0 < f_IF + Δf < fs_adc/2`, or `ValueError` (an analog anti-alias filter is assumed; the first Nyquist zone is all the model represents) |
| DDC | `z[n] = √2·x[n]·e^{−j2π f_IF n/fs_adc}`, then `y[m] = Σ_k h[k]·z[mD − k]`, `Σh = 1` |
| Polyphase identity | `y` from `scipy.signal.upfirdn(h, z, 1, D)` equals filter-then-discard to float round-off [1] |
| Channeliser | Branch `p` takes `√2·x[mD − p]`, the real ADC stream, with taps `h[p + kD]`; a D-point inverse FFT across branches, times D, gives channel `c` centered on `c·fs_adc/D`. With this indexing channel `c` equals the DDC at `f = c·fs_adc/D` to round-off, with no phase factor [2], [3] |
| Group-delay alignment | Output sample `m` is taken from index `m + (N_taps − 1)/(2D)` = `m + 9`; the generator synthesises `n_pulses + 1` PRIs and the stream is cropped, so the cube is `(n_pulses, n_samples, n_rx)` with no edge loss |
| Output noise | `N0·fs_adc·Σh²` W per complex sample; this is what `noise_power_w` reports in the front-end path |
| SNR gain | `10·log10(fs_adc/(2·ENBW))` for real IF sampling; `10·log10(fs_adc/ENBW)` for a complex input. Either equals `10·log10 D` (± the real-sampling 3.01 dB) only when ENBW = `fs_out` exactly |
| Channel response | `c_n(f) = g_n·exp(−j2π f τ_n)`, applied in the frequency domain along the zero-padded fast-time stream |
| IQ imbalance | `z = K1·s + K2·s*`, `K1 = (1 + g e^{−jφ})/2`, `K2 = (1 − g e^{+jφ})/2`, `g` the Q/I **gain ratio** (1 is ideal), `φ` the phase error, in the form of [6]; [5] writes the same widely-linear model in other symbols. Physically: `I = Re s`, `Q = g·(Im s·cos φ − Re s·sin φ)`, which equals the `K1, K2` form to round-off |
| IRR | `|K1|²/|K2|² = (1 + 2g cos φ + g²)/(1 − 2g cos φ + g²)`. Here `g` is the ratio, not the deviation; with `g = 1 + ε`, IRR ≈ `4/(ε² + φ²)` |
| Compensator | `y = z + w·z*`. Pilot (baseline): tone at `+f_p`, `w = −Y(−f_p)/conj(Y(+f_p))`, which equals `−K2/K1*` and cancels the image exactly (derived here). Blind (current): the circularity criterion `E[y²] = 0` [6], which MATLAB's `comm.IQImbalanceCompensator` [15] (opened; it cites Anttila et al.'s ICASSP 2007 paper, not [6]) runs adaptively, `w ← w − μ·y²`; this spec takes its one-tap first-order block solution over one CPI, `w = −E[z²]/(2·E[|z|²])` (derived here); infinite-sample bias leaves IRR at 84.60 dB here |
| Pilot estimate | `ĉ_n(f_m) = (1/K)·Σ_k y_n[k]·e^{−j2π f_m k/fs}·√M`, relative `ĉ_n/ĉ_0`. Fit `arg = ψ_n − 2π f τ_n` by least squares; amplitude is the geometric mean over tones. At low pilot SNR or with a tone missing the estimator is not refused: it reports its residual against the CRB, and A8 and A9 bound that residual (at §3.3's 20 dB) |
| Pilot CRB | Phase per tone `M/(2K·SNR)` rad², the single-tone bound, no source opened (*unverified*); delay `var(τ̂) = σ²_φ/(4π²·Σ(f_m − f̄)²)`, the least-squares slope's variance (derived here); ×2 for channel 0's own error |
| Phase-noise spectrum | `S_φ(f) = L(|f|)` two-sided (rad²/Hz), `L` per [9] |
| Phase-noise synthesis | Gaussian spectral synthesis ([16], opened, also synthesises phase noise in the frequency domain) on the fast-time grid (FFT of white Gaussian noise shaped by `√(L(f)·Δf)`), over the CPI plus a lead-in of the largest delay. Common to all channels. Bin 0 is set to zero, a choice: a constant phase cancels in `φ(t − τ) − φ(t)`, so it changes no output, and §3.3's 1.049° is the model's integral, not the synthesised record's rms |
| Applied phase | Received sample at `t`: `exp(j(φ(t − τ_p) − φ(t)))`, with `τ_p` rounded to the grid (≤ 0.2 µs error) |
| Range correlation | `S_Δφ(f) = 4·sin²(π f τ)·S_φ(f)` [7], [8] |
| Doppler skirt | Bin `k`, relative to the carrier: `(PRF/N)·Σ_l 4 sin²(π f_l τ)·L(|f_l|)`, `f_l = k·PRF/N − l·PRF`, `|f_l| ≤ 1.25 MHz` |
| Mean sidelobe floor | `E|ΔAF|²/|AF(0)|² = σ²·Σw²/(Σw)²` (AF the array factor), `σ² = σ²_amp + σ²_phase` (rad²) [10], the small-error form |

### 3.6 Output schema

The core stages write data-001's files unchanged for a 16-channel cube; the `front_end` stage
(`verify/front_end.py`) adds three to data-001's run directory and file specifications (CSV, PNG):

| File | Content |
| :--- | :--- |
| `front_end.csv` | One row per burst: the resolved `[front_end]` table (`adc_sample_rate_hz`, `if_frequency_hz`, `decimation_factor`, `passband_edge_hz`, `stopband_edge_hz`) and, as achieved, `n_taps`, `enbw_hz`, `passband_ripple_db`, `stopband_attenuation_db`, `group_delay_samples`, and `noise_power_w` (in the front-end path `N0·fs_adc·Σh²`, not the ideal `N0·fs_out`). Absent when the run has no `[front_end]` |
| `calibration.csv` | One row per channel per kind: `kind` (`truth`, or the estimator: `pilot_single_tone`, `pilot_multi_tone`, `iq_pilot`, `iq_circular`, `cpe_gate`), `rx_index`, `channel_gain_linear` (magnitude), `channel_phase_deg`, `channel_delay_s`, `iq_gain_ratio_linear`, `iq_phase_deg` (truth rows), `iq_compensation_abs_linear`, `iq_compensation_phase_deg` (estimate rows), `pilot_snr_db`; empty where a kind does not set a column. The `[impairments]` table and its seed are the scenario file's |
| `front_end.png` | Scan 0: the spectrum at the ADC, after the NCO and after decimation, the filter response over it; and the beam pattern ideal, uncalibrated and calibrated |

The complex values are written as magnitude and phase, linear and in degrees
(data-001's Principles and Conventions every file shares).

---

## 4. Core Decisions

### 4.1 D20 — front-end chain order and sample-rate plumbing live in `front_end.py`

**Choice:** `front_end.py` owns the chain, in the fixed order of §2's table: synthesise at the ADC
rate → D21's `apply_*` on that baseband cube (the analog-side errors) → `receive`: up-convert →
noise → interferers → ADC → NCO → polyphase lowpass-decimate → group-delay crop. A `FrontEnd` frozen
dataclass carries the rates and the filter specification; `design_decimation_filter` returns the
taps and their achieved ripple, attenuation and ENBW, so every number in §3.2 is an exposed
intermediate; `receive(cube_bb, front_end, *, rng)` returns the output cube and a `FrontEndReport`
(per-stage rates, noise bandwidths, the noise power per sample). **It beat** a second generator with
the front end inside, and a branch inside `pipeline.py`, **because** this way the ideal receiver
path is untouched:

1. With no `[front_end]` table, `pipeline.py` calls today's generators with today's
   arguments, so 001–003 are bit-identical by construction (A1).
2. The front end calls the **same** `pulsed_baseband`, on a copy of the radar whose receiver
   samples at `adc_sample_rate_hz` (`dataclasses.replace` on `radar.receiver`, then on `radar`),
   with `rng=None`. It adds its own noise from a child generator (`rng.spawn(1)`), so the parent
   stream is never consumed differently. No second generator is written.
3. The output has the cube's shape and rate: compression and the Doppler FFT take it unchanged.

Rates are derived, never repeated: `adc_sample_rate_hz` is computed from the burst's
`sample_rate_hz` and `decimation_factor`, and a TOML that states both and disagrees is rejected.

Digital IF is the default path, rather than analog IQ, because an NCO at `fs/4` multiplies by
`1, −j, −1, +j` exactly: the negative-frequency copy of a real IF signal is suppressed by the
stopband (≥ 84.8 dB), and there is no IQ image (A12). Analog quadrature demodulation balances two
mixers and two filters to perhaps 25–35 dB (*unverified*; C3's 0.5 dB and 3° give 28.2 dB). A radar
that samples at IF has moved the image problem into arithmetic. Two smaller choices: equiripple
design beat the Kaiser window (179 taps against 145 for the same 0.1 dB and 80 dB, §3.2); an odd
length 16k+1 makes the crop an index (§3.2).

### 4.2 D21 — impairments are explicit per-channel models; calibration returns parameters

**Choice:** `array/impairments.py` holds `ChannelResponse` (`gain_linear`, `delay_s`, both
`(n_rx,)`), `IqImbalance` (`gain_ratio_linear`, `phase_rad`, `(n_rx,)`) and `ChannelLoPhase` (one
phase per pulse and channel, `(n_pulses, n_rx)`). Each has a `draw_*(…, rng)` constructor from
§3.3's rms values and an `apply_*(data, model)` that broadcasts its per-channel parameters along the
last axis and returns the result. `ChannelResponse`, then `ChannelLoPhase`, act on the baseband cube
before `receive` or the analog-IQ mixer (§2's RF/IF stage); `IqImbalance` acts on the analog-IQ path
after its noise; the common LO phase noise is in the generator (§4.3). The cube a test sees is
`apply_iq_imbalance(apply_channel_response(clean, response), iq)`, and each step can be tested
alone. **It beat** impairments hidden in a generator, which no test could take apart.

`array/calibration.py` estimators return parameters:
`estimate_channel_response_from_pilot(pilot_data, tones_hz, …) -> ChannelCalibration`,
`estimate_iq_compensation_circular(data) -> NDArray` (one `w` per channel) and
`estimate_iq_compensation_pilot(…)`. Applying them is a separate, explicit call
(`correct_channel_response`, `correct_iq_imbalance`). A beamformer is handed the
`ChannelCalibration` and never calibrates silently. **It beat** an estimator that corrects the
data in place, **because** returning parameters is what lets A10 score a calibration by its
pattern without touching the data. This is the same separation as 016's D23.

Two method choices follow from §3.4's runs: 9 pilot tones beat one, which cannot see a delay (A10b);
blind circularity beat the pilot IQ estimate, which goes stale under drift (A13b). No calibration
removes the common LO's phase noise at the target's delay: §4.4's table says what each one removes.

### 4.3 Phase noise lives in `signal.py`, as an argument

**Choice:** `lo_phase_noise_rad(n_samples_total, sample_rate_hz, offset_hz, ssb_dbc_per_hz, *,
rng)` returns a sampled phase process. `pulsed_baseband` and `fmcw_deramp_baseband` gain an
optional keyword `lo_phase_rad: NDArray[np.float64] | None = None`. When it is `None`, nothing
changes. When given, the generator applies `exp(j(φ(t − τ_p) − φ(t)))` per sample. **It beat**
modelling range correlation separately, as the `4 sin²(πfτ)` filter applied afterwards,
**because** here range correlation emerges from indexing one process at two times, so a test
compares the emergent skirt with the closed form (A14), which the code never contains. The
generator is the place because it alone holds each path's delay `τ_p` (inferred).

### 4.4 What calibration can and cannot remove

| Error | Correctable? | By |
| :--- | :--- | :--- |
| Channel gain and phase at one frequency | Yes | Any pilot |
| Channel group delay | Yes, only with a pilot that spans the band | Multi-tone pilot (A10) |
| IQ imbalance, static | Yes | Pilot or blind |
| IQ imbalance, drifting | Only by re-estimating on current data | Blind circularity (A13) |
| Per-channel, per-pulse LO phase | Yes, the differential part | Pilot gate each PRI, relative to channel 0 (CPE, A17) |
| Common LO phase noise at the target's delay | **No** | It is a property of the oscillator and the range; specify a better oscillator |

### 4.5 Ownership of `array/calibration.py` and `array/impairments.py`

This slice creates both modules and assumes an ideal manifold apart from the per-channel receive
chain. It writes the per-channel half: gain, phase, group delay, IQ imbalance and LO phase in
`impairments.py`, and pilot and IQ estimators in `calibration.py`. Scenario 016 adds mutual
coupling, element-position error and channel drift (`ChannelDrift`, `perturb()`) to
`impairments.py`, the identifiability check to `calibration.py`, its self-calibration estimators,
which need no injected reference, in `array/self_calibration.py`, and its robust beamformers
(architecture-002's Target tree). Phase quantisation and element failure are in no spec now.

### 4.6 Out of scope

ADC quantisation and clipping, aperture jitter, analog anti-alias filter shape, frequency-selective
IQ imbalance (the multi-tap case of [6]), DC (0 Hz) offset, and amplitude noise. Each is a later
addition to the same two modules, and none is needed for the three teaching points.

### 4.7 Workstream boundary

This scenario claims, and another workstream should not plan:

```
config/scenario_015_{front_end_ddc,channel_mismatch,iq_phase_noise}.toml  (acceptance in [verify])
spec/scenario-015-receiver-chain.md (deleted by the implementing PR), a row in docs/README.md
src/radar_forge/front_end.py                             (new)
src/radar_forge/array/impairments.py                     (new; per-channel half)
src/radar_forge/array/calibration.py                     (new; pilot and IQ half)
src/radar_forge/signal.py             (lo_phase_noise_rad; optional lo_phase_rad keyword)
src/radar_forge/settings/, pipeline.py
                                      ([front_end], [impairments], [calibration] tables)
src/radar_forge/verify/front_end.py                      (new: the "front_end" stage)
tests/test_front_end.py, tests/test_impairments.py, tests/test_calibration.py
```

`dsp.py`, `migration.py`, `detection.py` and `radar.py` are consumed, never edited. The steering
vector (`array/geometry.py`), `array/beamforming.py` (scenario 006 and the refactor) and
`array/pattern.py` (spec 008) are consumed. Scenario 001's TOMLs and their `[verify]` tables are
read, never edited, and `tests/test_scenarios.py` staying green on them is a precondition for
every commit.

---

## 5. Build Sequence

| Step | Module | Lines after | Notes |
| :--- | :--- | ---: | :--- |
| 1 | `front_end.py` *(new)*: `design_decimation_filter` (taps, ripple, `A_s`, ENBW); `polyphase_decimate` (`upfirdn`); `channelise` (M-path + IFFT) | ≈ 250 | Pure functions on 1-D streams with a trailing channel axis. Test the polyphase identity and the filter numbers before anything else |
| 2 | `front_end.py`: `FrontEnd`, `receive()` (up-convert, noise, interferer, NCO, decimate, crop) | ≈ 450 | Takes `cube_bb`, the noiseless cube `pulsed_baseband` synthesises at the ADC rate (D20 item 2), and leaves `thermal_noise` (complex) unchanged: the real ADC noise is drawn directly, real Gaussian at variance `N0·fs_adc/2` (§3.5), not as the real part of a complex draw, which would draw twice the numbers and discard half (inferred reason) |
| 3 | `signal.py` *(widen)*: `lo_phase_noise_rad`; optional `lo_phase_rad` in both generators | ≈ 715 | Additive keyword, default `None`. No generator twin. `signal.py` is 644 lines today and ≈ 715 after (architecture-002's size ledger, under its Build order), ≈ 85 under R10's 800. Architecture-002's PR 6 moves the three waveform generators out (−70) before 017 widens it; the LO model is the next to move |
| 4 | `array/impairments.py` *(new)*: `ChannelResponse`, `IqImbalance`, `ChannelLoPhase`, each with `draw_*` and `apply_*` | ≈ 250 | Per-channel only, per §4.5; scenario 016 adds ≈ 200 |
| 5 | `array/calibration.py` *(new)*: pilot → `ChannelCalibration`; IQ pilot and blind; CPE gate | ≈ 250 | Returns parameters (D21); scenario 016's additions are in that ledger |
| 6 | `settings/`, `pipeline.py` *(edit)*: `[front_end]`, `[impairments]`, `[calibration]` wired in | + ≈ 51, + ≈ 35 | `settings/` is today's `settings.py` (427 lines) split by domain in architecture-002's PR 4, which lands within build order 1, before this PR at order 3, and moves each optional table's reader from `scenario.py` beside its settings. So the three tables' settings and readers, + ≈ 51, the ledger's '015: 51', all go to `settings/` (which module is the implementer's), and `scenario.py` is untouched. `pipeline.py`, 532 lines today, is ≈ 567 after, ≈ 595 with 009's and 013's (the ledger); the front-end branch (D21's `apply_*`, then `receive`) belongs in `front_end.py`, and `pipeline.py` only calls it. TOML order: `… [[burst]] [receive_array] [receiver] [front_end] [impairments] [calibration] [verify]`, signal-path order |
| 7 | `verify/front_end.py` *(new)*, `config/scenario_015_*.toml`; then tests, bypass identity (A1) first | ≈ 400 | The stage registers `front_end` with its `[verify]` keys and writes §3.6's files. A1 first: nothing else means anything until bypass is bit-identical |

Consumed unchanged, beyond §4.7's modules: `dsp.py`'s `matched_filter` (via `pulse_compress`),
`doppler_fft`, `range_doppler_map`, `range_bin_centres_m`, `doppler_bin_centres_mps` and `window`;
`migration.pulse_compress` (per channel after 013); `signal.py`'s `lfm_chirp`; `constants.py`.

---

## 6. Acceptance Criteria

Unit criteria in `tests/test_front_end.py`, `tests/test_impairments.py`, `tests/test_calibration.py`
and `tests/test_signal.py` (A1's generator half, A14). Pipeline criteria in the `[verify]` tables of
`config/scenario_015_*.toml`, checked by the `front_end` stage in the stepper's
`<quantity>_<bound>_<unit>` key style (A6: `interferer_suppression_min_db`; A10c:
`sidelobe_level_p95_max_db`) and run by `tests/test_scenarios.py` on a 2-scan window. A run passes
when each quantity in its CSVs is within bound.

| # | Criterion | Bound | Justification | Variant |
| :--- | :--- | :--- | :--- | :--- |
| A1 | **Bypass bit-identity.** No `[front_end]`/`[impairments]`: cube equals today's generator output for the same seed; and both generators with `lo_phase_rad=None` | `np.array_equal` | Same code path, same random stream | 001 S1–S3, 002 |
| A2 | Filter as designed | ripple ≤ 0.1 dB p-p (0.0960); stopband ≥ 80 dB over 1.5–10 MHz (84.83); group delay 9 output samples | Closed form from the taps | C1 |
| A3 | Polyphase = filter-then-discard; channeliser channel 2 = DDC at 5 MHz (§3.5: no phase factor) | `rtol = 1e-10` | Same sums, reordered (round-off 8e-15 observed) | C1 |
| A4 | SNR gain, noise only | `10·log10(fs_adc/(2·ENBW))` = 6.372 dB, ±0.1 dB | 40 000 output samples: 1σ of the power estimate is 0.02 dB | C1 |
| A5 | Output noise power per sample | `N0·fs_adc·Σh²` = 1.8420e-14 W, 99 % χ² interval | Monte Carlo statistic (`readability/test.md`'s Writing a test) | C1 |
| A6 | Interferer suppression | ≥ 81.82 dB (`A_s − 3.01`); predicted 84.88 dB, ±0.1 dB | Two stopband lines per real tone | C1 |
| A6b | **Baseline fails:** decimating without the filter | lines at ±0.500 MHz (one bin each), total power 3.01 dB *above* the input (±0.1 dB) | Both NCO lines alias into the passband, unattenuated | C1 |
| A7 | Front-end path vs ideal path, noiseless target | same range and Doppler bin; matched-filter peak within 0.5 dB (0.22 dB at an on-grid delay, `s015_chain.py`; −0.14 to +0.25 dB over sub-sample delays, `s015_a7_delay.py`) | Chirp spectral tails beyond ±1 MHz are filtered. A pulse 1 MHz off center (a 0…B sweep) loses 4.33 dB, and a missing crop moves the peak 9 samples: the bugs this catches | C1 |
| A8 | Relative phase residual, 9-tone pilot | rms within the 99 % χ² interval of 0.181° (15 channels × 400 draws; 0.185° observed) | CRB, `readability/test.md`'s Writing a test | C2 |
| A9 | Relative delay residual | rms within the 99 % χ² interval of 0.975 ns (1.017 ns observed) | CRB; 400 effective draws, because channel 0 is common within a draw | C2 |
| A10 | Mean sidelobe power, uncalibrated | −19.81 dB ± 1 dB (−19.50 observed) | Mailloux floor [10] | C2 |
| A10b | **Baseline fails:** single-tone pilot at the band edge | median PSL ≥ ideal + 6 dB (−23.59 vs −34.73) | `2π f τ_n` uncorrected. A median, because this bounds the baseline's typical failure; A10c a 95th percentile, because it bounds the current method's worst case (both reasons inferred) | C2 |
| A10c | **Current recovers:** 9-tone pilot at the band edge | 95th-percentile PSL ≤ ideal + 1.5 dB (−33.56) | CRB residual floor ≈ −53.5 dB adds ≈ 0.9 dB, in phase, to a −34.7 dB sidelobe (1.17 dB observed) | C2 |
| A11 | IRR of the injected imbalance, by test tone | 28.200 dB, `rtol = 1e-9` | Closed form (§3.5) | C3 |
| A12 | **Digital DDC has no image:** the same tone through C1's chain | image ≤ −84.8 dB | Stopband, not matching, sets it | C1/C3 |
| A13 | Blind compensation, one CPI per channel | mean residual image over 16 channels ≤ −10·log10(2K) + 3 dB = −44.09 dB | Gamma(16) tail at 2× the mean: p = 6.6e-4 | C3 |
| A13b | **Baseline fails under drift:** pilot `w` from (0.5 dB, 3°) applied to (0.8 dB, 5°) | IRR 32.18 dB < 40 dB; blind on the same data ≥ 40 dB median (48.71) | Pilot is stale; blind uses current data | C3 |
| A14 | Doppler skirt vs folded range-correlation formula, bins 2, 10, 51, τ = 10 and 160 µs. Unit test on the slow-time sequence `exp(j(φ(t_m + τ) − φ(t_m)))` from `lo_phase_noise_rad`, rectangular window, target on a bin | ±0.75 dB | 300 runs: 1σ per bin 0.25 dB, bound is 3σ | C3 |
| A14b | Range-correlation null at `1/τ` | τ = 160 µs: bin 64 ≥ 10 dB below bin 51 (14.7 dB observed; second-order floor) | `sin²(π·6250·160e-6) = 0` at every alias | C3 |
| A15 | Range correlation suppresses close-in noise | τ = 10 µs, bin 2: ≥ 30 dB below independent oscillators (37.6 dB) | `4 sin²(πfτ)` = −38.2 dB at 195 Hz | C3 |
| A16 | Common LO phase noise leaves the beam pattern unchanged | pattern equals ideal, `rtol = 1e-12` | Common factor across channels | C3 |
| A17 | Per-channel LO phase, CPE-corrected | residual rms within the 99 % χ² interval of 0.405°; floor −54.13 dB (from −32.30 dB) | Pilot-gate CRB. The floor uses the relative 0.405°, so it is conservative by 3 dB: channel 0's own error is common to every channel, and the per-channel 0.286° gives −57.14 dB | C3 |
| A18 | Not asserted: absolute SNR against scenario 001 in the front-end path | — | Noise bandwidths differ by design (0.351 dB, §3.2) | — |

---

## References

.. [1] R. E. Crochiere and L. R. Rabiner, *Multirate Digital Signal Processing*, Prentice-Hall,
       1983. Polyphase decimation structures; cited at book level (the chapter was not opened).
.. [2] F. J. Harris, *Multirate Signal Processing for Communication Systems*, Prentice Hall,
       2004, ISBN 0-13-146511-2. Polyphase channelisers; cited at book level (the chapter was not
       opened).
.. [3] F. J. Harris, C. Dick and M. Rice, "Digital receivers and transmitters using polyphase
       filter banks for wireless communications," *IEEE Trans. Microwave Theory Tech.*, vol. 51,
       no. 4, pp. 1395–1412, Apr. 2003, doi:10.1109/TMTT.2003.809176.
.. [4] T. W. Parks and J. H. McClellan, "Chebyshev approximation for nonrecursive digital filters
       with linear phase," *IEEE Trans. Circuit Theory*, vol. 19, no. 2, pp. 189–194, 1972,
       doi:10.1109/TCT.1972.1083419.
.. [5] A. Tarighat, R. Bagheri and A. H. Sayed, "Compensation schemes and performance analysis of
       IQ imbalances in OFDM receivers," *IEEE Trans. Signal Process.*, vol. 53, no. 8,
       pp. 3257–3268, Aug. 2005, doi:10.1109/TSP.2005.851156.
.. [6] L. Anttila, M. Valkama and M. Renfors, "Circularity-based I/Q imbalance compensation in
       wideband direct-conversion receivers," *IEEE Trans. Veh. Technol.*, vol. 57, no. 4,
       pp. 2099–2113, Jul. 2008, doi:10.1109/TVT.2007.909269.
.. [7] R. S. Raven, "Requirements on master oscillators for coherent radar," *Proc. IEEE*,
       vol. 54, no. 2, pp. 237–243, 1966, doi:10.1109/PROC.1966.4636. Correction: vol. 55, no. 8,
       p. 1425, Aug. 1967.
.. [8] M. C. Budge and M. P. Burt, "Range correlation effects in radars," in *Record of the 1993
       IEEE National Radar Conference*, pp. 212–216, 1993, doi:10.1109/NRC.1993.270463.
.. [9] *IEEE Standard Definitions of Physical Quantities for Fundamental Frequency and Time
       Metrology — Random Instabilities*, IEEE Std 1139-2008, doi:10.1109/IEEESTD.2008.4797525.
.. [10] R. J. Mailloux, *Phased Array Antenna Handbook*, 2nd ed., Artech House, 2005. Random
        amplitude and phase errors; cited at book level (the section was not opened).
.. [11] T. T. Taylor, "Design of line-source antennas for narrow beamwidth and low side lobes,"
        *Trans. IRE PGAP*, vol. 3, no. 1, pp. 16–28, 1955, doi:10.1109/TPGAP.1955.5720407.
.. [12] arlpy, `arlpy.signal`, v1.9.3, https://github.com/org-arl/arlpy (BSD-3-Clause):
        `bb2pb`, `pb2bb`, `nco`.
.. [13] SciPy `scipy.signal`, https://docs.scipy.org/doc/scipy/reference/signal.html (opened):
        `remez` cites McClellan & Parks, `kaiserord` Oppenheim & Schafer, `upfirdn` Vaidyanathan.
.. [14] GNU Radio, `gr-filter` `pfb_channelizer_ccf` (GPL-3.0; opened); it cites [2], Chapter 6,
        https://www.gnuradio.org/doc/doxygen/classgr_1_1filter_1_1pfb__channelizer__ccf.html.
.. [15] MATLAB `comm.IQImbalanceCompensator` (opened; cites Anttila et al., ICASSP 2007, not [6]),
        https://www.mathworks.com/help/comm/ref/comm.iqimbalancecompensator-system-object.html.
.. [16] J. Kou, M. Bauduin, A. Bourdoux and S. Pollin, "Distributed PMCW radar network in
        presence of phase noise," arXiv:2405.09680, 2024 (opened): §III-A Eq. (11).
