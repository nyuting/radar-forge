# Scenario 018 — Recorded IQ: read back, polarity, injection and the refractive index

## Read this first

Today the code cannot read a recording back, honour its polarity, inject a known target, or scale a
range by the air's refractive index n. A recording holds **recorded IQ**, the complex samples
(in-phase I, quadrature Q) a receiver wrote. A receiver that swaps I and Q, or mixes from the
carrier's other side, records the complex conjugate of what the chain (the repo's processing from IQ
to detections) expects, moving, smearing or erasing a target silently. And a recording has no truth
to score. The idea: one flag in its **metadata file**, `spectral_inversion`, applied once, at
read; a target **injected** through the kernels that simulate IQ, at a stated delay, Doppler and
angle, found where predicted; and n on the delay-to-range axes only. Each polarity run reads its own
recording back twice: the **baseline** ignores the flag and must miss as predicted; the **current**
method honours it and must detect it within one bin of the truth every scan.

- **P1**, 001's FMCW (frequency-modulated continuous-wave) radar S1: the baseline finds the target
  only at its mirror, 114 774.838 m, not at 35 121.391 m; the current one at the truth.
- **P2**, 001's pulsed S2: the baseline's peak falls 13.10 dB below the right-polarity peak on the
  noisy scan 0, spreads and is missed.
- **P3**, 005's noise radar: the baseline's canceller removes 0.001 dB of the leakage against the
  current method's 40.934 dB, and the baseline loses the target.
- **P4**, 006's 16-channel array, written the right way, has no polarity contrast; it tests a round
  trip and a target injected at 30 dB SNR (signal-to-noise ratio) per channel. Its estimated
  direction cosine falls within six CRB (Cramér–Rao bound) deviations of the truth, 0.0348995.
- **Build**: one pull request (PR) after 017, data-002, 009's amendment and §1's refactor PRs, in
  §5's order: polarity and n, injection, `recording.py`, settings, stages, configs, tests.
- **Edges**: `read_iq` refuses with `ValueError` an unknown major schema version, a missing required
  key, a sample rate unlike the burst's, a truncated or missing archive and a noise burst without
  its code. It keeps unknown keys and reads a missing flag as false, a missing n as 1.0 (§3.6).

## 1. Status & Purpose

**Status: specified, not implemented.** It is order 7 of `spec/architecture-002-packages.md` §4:
after spec 017 (itself rebased onto PRs 5–7: `signal.py`, `pipeline.py`) and data-002, whose tables
(data-001 as data-002 leaves it) this spec's files build on, so it comes after; before 019. It
relies on built scenarios 001, 005 and 006 (the FMCW, pulsed and noise chains, the 16-channel array,
the `doa` stage) and the built Phase 5 clarity pass (`scan`, `verify/`, `figures`,
`*_bin_centres_*`, `coordinates.py`); on the refactor PRs (PR 2's `propagation/free_space.py` and
`array/geometry.py`, PR 4's `settings/`, PR 5's `simulate/iq.py`, PR 6's `waveforms.py`); and on
009's amendment (the function `refractive_index_linear` and the `[propagation]` key). It creates
`stream_baseband(lead_in_samples=)` to spec 019's D60 for one edge rule (architecture-002 §4).

Words used in one sense below, the code's and the user guide's (`docs/user-guide/README.md`):

| Word | Meaning |
| :--- | :--- |
| recording, file format | One directory: an `iq_NNNNN.npz` archive per scan, complex128 in √W (\|a\|² is watts), and one metadata file (D102) |
| metadata file | `recording.json`, the recording's header (a run's `metadata.json` is data-002's): key names of SigMF (the Signal Metadata Format, a standard for describing recorded radio samples [1]) and the repo's `radar:` keys (§3.6) |
| schema version | `radar:schema`, the data-001 version the recording follows; semantic versioning (semver): a minor version adds keys, a major one breaks readers (data-001 §7) |
| calibration constant | `radar:power_scale_w`, the factor that turns \|a\|² into watts; 1.0 for the repo's own |
| spectral inversion | The recording holds conj(x) where the chain expects x (a wrong *polarity*); `spectral_inversion` is the one flag for it |
| replay | The `replay` stage: writes the run's own recording (or takes `recording_path`), reads it back and maps every scan with the flag ignored and honoured |
| FMCW, LFM, CPI, PRI, PRF, FFT, SNR, CFAR, DOA, CRB, ENU, PR | Frequency-modulated continuous wave, deramped; linear FM (a chirp); coherent processing interval, one burst; pulse repetition interval and frequency; fast Fourier transform; signal-to-noise ratio; constant false-alarm rate detection; direction of arrival; the Cramér–Rao bound, the least rms error of an unbiased estimator (σ_u on u); east-north-up at the receive site; a pull request |
| u, array frame | The direction cosine along the array's x axis, right of boresight; the array frame's azimuth from boresight is asin u (data-001 §6.4) |
| leakage, canceller, depth | The transmitter's own signal reaching the receiver; 005's canceller subtracts delayed copies of the code sent; its depth is the power before over after |
| scan | One revisit of the scene; for these staring radars, one transmission of every burst (data-001 §5) |
| stage | One named step of a run (`iq`, `rd`, `detect`, `doa`, `replay`, …), checked against its `[verify]` table |
| bin | One cell of a map axis: 149.896229 m of range or 0.119496 m/s of rate on S1 |

### 1.1 Upstream inspiration

| Upstream | What it is | What radar-forge takes | Licence | Baseline (a source compared against, not followed) or current (followed) |
| :--- | :--- | :--- | :--- | :--- |
| SigMF specification v1.2.6 [1] and its spatial extension v1.1.0 [7] | Metadata standard for recorded radio-frequency (RF) samples: `global`, `captures`, `annotations`; `core:` keys; the `spatial` extension | The key names `core:datatype`, `core:sample_rate`, `core:frequency`, `core:sample_start`, `core:num_channels`, `core:geolocation`, `core:hw`, `core:license`, `core:description`, `core:version`, `core:sample_count`, `core:label`, `core:extensions`, and the annotation field `spatial:signal_bearing` (a `bearing` object; its `azimuth` and `elevation`, not its `range`, which is the slant range to the source) for an injected path's direction, with the repo's own azimuth convention stated (the extension's is inconsistent, §3.6); "in-phase component first" | CC-BY-SA-4.0 (vocabulary only; the sigmf-python library is LGPL-3.0 and is not a dependency) | Current (vocabulary) |
| GNU Radio `blocks::swap_iq` [2] | "Transpose the I and Q channels (Swap IQ) to correct for spectrally inverted inputs" | The word and the operation, as j·conj | GPL-3.0-or-later: names only | Current (the word) |
| Linux DVB (Digital Video Broadcasting) `fe_spectral_inversion` [3] | Receiver flag `INVERSION_OFF`, `INVERSION_ON`, `INVERSION_AUTO` | The name "spectral inversion" for the flag; no AUTO (D101) | LGPL-2.1+ WITH Linux-syscall-note: names only | Current (the word) |
| passim (benedekt/passim) [4] | C simulator of bistatic radar on broadcast signals: reference → Doppler → delay → attenuation → steering per channel; it synthesises from scratch and never injects into a recording, so "inject" contradicts no source opened; pyAPRiL, a Python library for bistatic radar on broadcast signals, is said to do the same, *unverified* | The path-then-render structure (`solve_path`, `render_path`) | MIT; structure only, no code | **Baseline** (two traps, in its source: `src/path.c` rounds each delay to a whole sample, moving the echo by up to half a sample; it also forms a power ratio, `pow(10, sn/10)`, which `src/rf.c` multiplies into the samples as an amplitude, so the ratio is squared: the power's dB doubles) |
| ITU-R P.453-14 via the 009 amendment [5] | Radio refractivity N and n = 1 + N·10⁻⁶ | The value of n, never a literal | ITU, free to read; equations only | Current |

## 2. Overview

| Id | Slug, config | Recording of | Point it makes |
| :--- | :--- | :--- | :--- |
| P1 | `fmcw_polarity`, `config/scenario_018_fmcw_polarity.toml` | 001 S1 (`fmcw_low_prf`), written with `spectral_inversion = true` | Ignored, the deramped map mirrors: range R → R_span − R, rate → −rate. Honoured, the target is where 001 puts it |
| P2 | `pulsed_polarity`, `config/scenario_018_pulsed_polarity.toml` | 001 S2 (`pulsed_medium_prf`), the same | Ignored with the locally generated chirp, the recording holds each pulse's sweep-reversed twin, which `lfm_chirp` does not match: the compressed peak spreads over 2T, drops 13.10 dB below the right-polarity peak (13.62 dB noiseless) and CFAR loses it, so the target is lost, not mirrored. With the reference also inverted (a loopback recorded through the same receiver) filter and echo are both conjugated: the delay stays and only Doppler flips |
| P3 | `noise_polarity`, `config/scenario_018_noise_polarity.toml` | 005 P1 (`static_leakage`), the stream inverted, the code not (it is generated locally) | Ignored, the canceller removes nothing (0.001 dB against 40.934 dB) and the target is not mirrored but gone |
| P4 | `injection`, `config/scenario_018_injection.toml` | 006 F2 (`parallel_subrayleigh`), 16 channels, plus one `[[injection]]` | Written with the right polarity, so a round trip (A19) plus an injection test, not a polarity contrast: the injected target is detected in its predicted cell and the DOA stage reads its direction |

```
  config/scenario_018_<variant>.toml
      |  [scenario] [[target]] [scans] [site.tx] [[burst]] ([receive_array]) [receiver]
      |  [recording] spectral_inversion, recording_path   [[injection]] (P4)    [verify]
      v
  verify/stepper.scan_source(ctx)                       NEW: the cube source of iq, rd, doa
      |   (keystone calls scan_iq; leakage reuses rd's cancelled scans, else calls scan_iq)
      |   recording_path set: recording.read_iq -> dsp.apply_polarity (once, at read)
      v
  simulate.iq.scan_iq(scenario, *, n_scans, cubes=None) WIDENED: cubes = synthesis or a recording,
      |   then + [[injection]]:                                   then the injection
      |   propagation/free_space.point_paths            NEW (pure): delay, Doppler, ENU aoa -> PropagationPaths
      |   simulate.iq.inject_paths (IQ domain, same kernels) NEW (pure)
      v
  recording.write_iq   iq_NNNNN.npz + recording.json    NEW (I/O; R11's list widened)
  recording.read_iq    -> cubes, references, RecordingMetadata   NEW (I/O)
  dsp.apply_polarity(data, spectral_inversion=...)      NEW (pure)
      |
  pipeline.range_doppler_product, scan_plots            <-- UNCHANGED
  migration.pulse_compress(..., reference=None)         WIDENED: P2's both-inverted treatment
  pipeline.inject_into_product (map domain, closed form)   NEW (pure), unit-tested
  dsp.range_bin_centres_m / delay_bin_centres_m         WIDENED: refractive_index_linear=1.0
      |
  verify/recording.py  stages "replay" and "inject"     NEW; writes replay.csv, injections.csv
  verify/chain.py, verify/doa.py  iq, rd, doa           EDITED: scan_iq(...) -> stepper.scan_source(ctx)
```

## 3. Parameters

### 3.1 Radars and scenes

Every radar, target and detection table is the recorded scenario's (§2), unchanged; their configs
are the source, and 006 F2's radar is S1. This spec adds the first six keys and reads the last,
which 009's amendment adds:

| Key | Value | Meaning |
| :--- | :--- | :--- |
| `[recording] spectral_inversion` | `true` (P1-P3), `false` (P4) | What the simulated receiver did when it wrote the file, and what the metadata file records |
| `[recording] recording_path` | absent | An existing recording directory (beside `trajectory_path`, relative to the config) whose cubes `scan_source` reads instead of synthesising, for the `iq`, `rd` and `doa` stages only; absent, the `replay` stage writes the run's own and reads it back (round trip) |
| `[[injection]] bistatic_range_m` | 44 968.868700 (P4) | 300 S1 range bins of 149.896229 m; injected as delay 150.000000 µs (the stored quantity is the delay, `bistatic_range_m / c`) |
| `[[injection]] bistatic_range_rate_mps` | +4.779854 (P4) | 40 Doppler bins of 0.119496 m/s, receding; f_D = −156.250000 Hz |
| `[[injection]] azimuth_boresight_deg`, `elevation_deg` | +2.0, 0.0 (P4) | Array frame: from boresight, positive towards the array's +x (data-001 §6.4); u = 0.0348995; compass bearing 237.795° (006's boresight 235.795° plus 2°). Optional; given without a `[receive_array]` the loader raises, naming the key (an angle that cannot be honoured is a configuration error) |
| `[[injection]] power_w` | 3.120623e-17 (P4) | √W² per sample per channel, so the injected echo's integrated SNR per channel is 30.0 dB (the echo's energy over the CPI against the noise density) |
| `[propagation] refractive_index_linear` | 1.0 (all variants) | n on the delay-to-range axes: the key is named by this spec, added by 009's amendment and read here; default 1.0, or computed from 009's three air keys; A17 tests n − 1 = 3.844927e-4 |

### 3.2 Derived budgets

From the prototype, on scan 0 of each recorded scenario, quoted verbatim.

| Quantity | Value |
| :--- | ---: |
| S1 map, range span, range bin, rate bin | 256 × 1000, 149 896.229 m, 149.8962 m, 0.119496 m/s |
| S1 truth at scan 0 | 35 121.391 m (index 234.305), +56.1629 m/s (folded, index 170.003) |
| S1 mirror predicted for a conjugated recording | 114 774.838 m (index 765.695), Doppler index 85.997 (256 − 170.003) |
| S2 time-bandwidth product BT; 10 log₁₀(2BT) | 20.0; 16.02 dB |
| 006 boresight beam (the channel mean) at u = 0.0348995, \|mean a(u)\|² | −1.139 dB |
| One-snapshot CRB on u at 30 dB per channel, 16 elements at λ/2 | σ_u = 3.860e-4 (the expected rms error of an efficient estimator) |
| 005 P1 batch length L, pulses P, lags; 1/√(LP); √(ln n + γ), with ln n + γ the expected largest of n = 2 097 152 unit-mean cell powers (γ Euler's constant) | 400, 2048, 1024; 1.105e-3; 3.890 (product 0.0043) |
| Range walk of the injected path over the CPI (A15's limit) | 0.0082 bins |
| 1 − 1/n at n − 1 = 3.844927e-4 (009's amendment, P.453-14 eq. (2): 1010 hPa total pressure, 301 K, 80 % relative humidity) | 3.843449e-4: an echo 3.8434 m nearer at 10 km, 17.2836 m at 44 968.869 m (0.1153 S1 bins), than the vacuum axis says |

### 3.3 Mathematical contracts

| Contract | Statement |
| :--- | :--- |
| Spectral inversion | A recording with `spectral_inversion = true` holds `x̃ = conj(x)` where the chain expects x. `apply_polarity(data, *, spectral_inversion)` returns `conj(data)` if true, `data` unchanged (the same array, no copy) if false; applying it twice is the identity, bit for bit |
| I/Q swap | swap(I, Q) of x = Q + jI = `1j * conj(x)`: a spectral inversion times a constant phase j, which no magnitude, delay or Doppler sees (checked exactly). The library has no `swap_iq` flag; the docstring states the identity |
| Deramped FMCW, inverted | The down-sweep echo `exp(j(φ + 2π α τ t + 2π f_D m T))` becomes `exp(−j(...))`: the map's cell (d, k) moves to (−d, −k) on the unshifted FFT indices, exactly, by the DFT's conjugation property: `rd(conj x)[−d, −k] = conj(rd(x)[d, k])` (relative error 1.33e-16). Range R → R_span − R on the beat circle, rate → −rate on its fold |
| Code with a recorded reference, both inverted | `matched_filter(conj x, conj h) = conj(matched_filter(x, h))`, the correlation's conjugation property, the filter being Richards [6] §4.6's: delay unchanged, Doppler index d → N − d, \|A\| ratio 1.000000 (relative error 1.51e-16). The `replay` stage runs it through `migration.pulse_compress(cube, radar, *, gate=None, reference=None)`, widened by this spec: `reference` None is today's `lfm_chirp`, so every existing call is unchanged |
| Code with a local reference, recording inverted | An LFM pulse becomes its sweep-reversed twin, mismatched to `lfm_chirp`: the compressed response spreads over 2T and flattens to about 10 log₁₀(2BT) = 16.02 dB below the matched peak (stationary phase, BT = 20); its peak, the overshoot at the overlap's edges, sits 13.46 dB below in continuous time, 13.88 dB on the bare sampled chirp (25 samples), 13.62 dB on S2's noiseless map and 13.10 dB on the noisy scan 0. A circular complex code (the noise waveform) gives `E[conj(s(t − τ)) s*(t)] = 0`: no peak anywhere. On 005's noiseless target alone the largest cell is 0.0051 of the right peak in amplitude. Spread as noise, the target gives 1/√(LP) = 1.105e-3 per cell (L = 400, P = 2048). Over the map's 2 097 152 cells the root of the expected largest power, √(ln n + γ) = 3.890, times that is 0.0043 (§3.2). A real ±1 code is its own conjugate: Doppler flips, delay stays |
| Repo Doppler sign | `doppler_hz = −bistatic_range_rate_mps / wavelength_m` (`propagation.doppler_shift_hz`). An inverted recording negates every Doppler, so a closing target reads as receding: the trap in words |
| Point path | `point_paths(delay_s, doppler_hz, aoa_rad, *, power_w, phase_rad=0.0)` returns a `PropagationPaths` with `amplitude_linear = √power_w` (√W, never a power ratio as amplitude: passim's trap) and `scattering_phase_rad = phase_rad` (the generators read only `amplitude_linear`'s magnitude and add `scattering_phase_rad` to the propagation phase), `aoa_rad (n, 2)` the ENU (bearing, elevation) every path already carries, `n_bounces` 1, zero departure angles (`aod_rad`). The kernels take `delay_s` unrounded: a whole-sample delay, passim's other trap, would land the target up to half a sample off its predicted delay, and the found-where-predicted test would score the renderer, not the chain |
| Angle frame | `[[injection]]` and `injections.csv` give the direction in the array frame (`azimuth_boresight_deg`, `elevation_deg`); the loader converts it once to the ENU bearing by `array_frame_to_enu(geometry, directions)`, the transpose of `enu_to_array_frame`'s rotation, factored out of `offset_direction_cosine` (which does it inline today) into `array/geometry.py`. The metadata file holds the compass bearing, in its own stated convention (§3.6) |
| IQ-domain injection | `inject_paths(data, paths, radar, *, geometry=None, gate=None, reference=None)` returns `data + s`, where s is the noiseless synthesis of `paths` through the burst's own kernel: `fmcw_deramp_baseband`, `pulsed_baseband` through `gate`, or (noise) `stream_baseband` on `reference`, the code the burst sent (synthesised, or `reference{k}` of a recording); with `geometry`, each path on `steering_vectors` toward its `aoa_rad` (the kernels' `rx_response_linear`). Pure; never adds noise. `simulate.iq.scan_iq` calls it on every scan's cube after the source (D103) |
| Map-domain injection | `inject_into_product(product, paths, radar, *, geometry=None)` adds the separable stop-and-hop response `a · D_M(f_D T − ν_d) · r(τ, k)`: `D_M` the Dirichlet kernel of the shifted Doppler FFT, `r` the range response evaluated on the product's own range axis (FMCW: `D_N(α τ / f_s − k/N)`; pulsed: the compressed chirp at the fractional delay, on a gated map at the gate's delays, `delay_bin_centres_m(..., range_gate_start_m=)`). A product with `channels` gets the response times each path's steering element per channel, and `rd_map` gains their channel mean, as `range_doppler_product` forms the boresight beam. No migration and no residual-phase drift: against the IQ-domain injection it is exact for a path at zero Doppler (2.86e-10 relative) and within 4.088e-3 of the peak over the whole map at +4.78 m/s (peak cell +0.0003 dB). A noise burst raises: its range response is the recorded code's, not separable. Unit-tested only; no stage calls it |
| Edge rule for an aperiodic recording | A recorded noise stream is not periodic over a CPI. Injection into it delays the recorded reference **linearly**: pad D = `ceil(max delay · f_s) + 64` zeros in front of the N-sample reference (the 64 a margin chosen here: D60 needs only every delay ≤ D) and synthesise with `stream_baseband(..., lead_in_samples=D)`, which by 019's D60 takes the (D + N,) record and returns the last N samples of the stream and of the reference. So the injected stream has the reference's length (`batched_correlation` and `cancel` need the two of one length), the echo is zero before the record's start, nothing wraps from the tail to the head, and no path's delay exceeds D (D60 raises on one that does). `_delayed_code`'s circular phase ramp is never used on a recording. The repo's own synthesised code is periodic by construction, so `scan_iq` keeps the circular form for it |
| Delay to range in air | `range_bin_centres_m(..., refractive_index_linear=1.0)` and `delay_bin_centres_m(..., refractive_index_linear=1.0)` divide c by n; `map_axes` takes the same keyword and its callers pass the scenario's value; `beat_frequency_hz` and `bistatic_range_from_beat_frequency_m` take it too. The rate axis, `wavelength_m` and the steering vectors stay at vacuum λ (D105) |

### 3.4 What a wrong polarity does, per waveform kind: four outcomes (the acceptance truth table)

Measured on scan 0 by the prototype; "detected" is a CFAR detection within one bin of
the cell, as the core `rd` stage counts it.

| Waveform kind (variant) | Right polarity | Inverted, not corrected | Inverted, corrected (`apply_polarity`) |
| :--- | :--- | :--- | :--- |
| Deramped FMCW, down-sweep (P1) | peak (170, 234), 51.71 dB over the median; detected | peak (86, 766), 51.71 dB; detected at the mirror (114 774.838 m, −rate), **not** at the truth | identical to the right polarity, bit for bit |
| Pulsed LFM, local chirp (P2) | peak (109, 93), 42.88 dB over the median; detected | map peak 13.10 dB lower (13.62 dB noiseless), spread: 39 bins above −3 dB noiseless (30 on scan 0) across the 100-bin PRI (1 bin when right); 29.66 dB over the median but **0 detections** (the spread fills CFAR's training cells) | identical, bit for bit |
| Pulsed LFM, reference also inverted (P2, loopback) | as above | peak (147, 93) = (256 − 109, 93): delay stays, Doppler flips, \|A\| ratio 1.000000 (`pulse_compress(..., reference=conj(lfm_chirp(...)))`) | — |
| Noise code, local code (P3) | depth 40.934 dB; truth cell 28.10 dB over the median; detected | depth 0.001 dB; truth cell 4.23 dB; **0 detections**; no mirror | identical, bit for bit |

**For the user guide.** Conjugation negates every frequency. A deramped FMCW echo is a beat tone in
fast time and a Doppler tone in slow time, so both its map indices change sign: the target mirrors,
as strong as before. A pulsed echo's chirp sweeps the other way, so the local chirp no longer
matches it and its peak spreads and falls.

### 3.5 Output files

Additions to `spec/data-001-formats.md`, made by this PR (CSV, JSON, PNG; the next minor version):

| File | Content |
| :--- | :--- |
| `iq_NNNNN.npz` | data-001 §6.7, one archive per scan, `burst0`, `burst1`, …, complex128 in √W, plus `reference0` for a noise burst: the code it sent, the same shape, so a noise recording correlates and injects without the seed |
| `recording.json` | The metadata file, one per recording directory (§3.6) |
| `replay.csv` | One row per scan per polarity treatment: `scan`, `time_s`, `treatment` (`corrected`, `uncorrected`, `both_inverted`), `peak_doppler_index`, `peak_range_index`, `peak_over_median_db`, `n_detections`, `detected_at_truth` (0/1), `detected_at_mirror` (0/1; empty except FMCW), `cancellation_depth_db` (empty except noise). `both_inverted` rows for pulsed bursts only; with `spectral_inversion = false` (P4) only `corrected` rows are written, the treatments being identical |
| `injections.csv` | One row per injected path per scan: `scan`, `time_s`, `injection_id`, `<range>`, `<rate>`, `azimuth_boresight_deg`, `elevation_deg`, `azimuth_deg` (compass), `power_w`, `predicted_range_index`, `predicted_rate_index`, `detection_id` (empty if missed), `direction_cosine_x` (the DOA stage's estimate, empty without an array) |
| `replay.png` | Scan 0: the corrected and uncorrected maps side by side, truth and the predicted mirror marked. `verify/recording.py` draws it as two `figures.render_range_doppler` panels; that function draws a whole figure today, so this spec gives it `ax=None` (≈ +5 in `figures/`) to put both on one, the mirror passed as the uncorrected panel's second truth point |

### 3.6 The recording's metadata file

`recording.json` (D102): SigMF's three objects and key names, plus `radar:scans`.

| Object | Key | Value |
| :--- | :--- | :--- |
| `global` | `core:version`, `core:extensions` | `"1.2.6"`, the SigMF vocabulary version followed; the namespaces used, `spatial` (1.1.0) and `radar` |
| | `core:datatype` | `"cf64_le"` (complex128 in the npz); *required* |
| | `core:sample_rate` | Hz, the burst-0 ADC (analog-to-digital converter) rate; *required* |
| | `core:num_channels` | receive channels (`n_rx`, 1 without an array); *required* |
| | `core:geolocation` | GeoJSON point [longitude, latitude, altitude] of the receive site (allowed in `global`; SigMF prefers `captures`, but the site does not change between bursts) |
| | `core:hw`, `core:license`, `core:description` | strings, `core:license` a URL; the scenario's name in the description |
| | `radar:schema` | the data-001 schema version the recording follows; *required* |
| | `radar:spectral_inversion` | bool, default false; true means the `burst{k}` arrays in §3.5's `iq_NNNNN.npz` are the conjugate of what the chain expects (`reference{k}`, the code as sent, never is); a writer stores the samples as received and sets the flag (D101) |
| | `radar:power_scale_w` | multiply `\|a\|²` by it to get watts; 1.0 for the repo's own (√W); *required*, having no default |
| | `radar:refractive_index_linear` | n the recording's range axes assume; 1.0 default (D105) |
| | `radar:element_positions_m`, `radar:boresight_azimuth_deg`, `radar:boresight_elevation_deg` | the array, when there is one; the repo's own keys, not the spatial extension's `spatial:element_geometry` and `spatial:aperture_azimuth`, as its aperture frame puts boresight on +x and the repo's array frame on +y |
| `captures` | one per burst: `core:sample_start` (0), `core:frequency` (carrier, Hz) | |
| | `radar:burst_index`, `radar:waveform` (`fmcw`, `pulsed`, `noise`), `radar:prf_hz`, `radar:chirp_duration_s`, `radar:bandwidth_hz`, `radar:sweep_direction` (`down` for FMCW, `up` for pulses), `radar:n_pulses`, `radar:range_gate_start_m`, `radar:n_gate_samples` | the pulse structure SigMF cannot hold; `radar:burst_index` and `radar:waveform` *required* |
| `annotations` | one per injected path: `core:sample_start` (0), `core:sample_count`, `core:label` (`"injection"`), `spatial:signal_bearing`, a SigMF spatial `bearing` object {`azimuth`, `elevation`}; `radar:bistatic_range_m`, `radar:bistatic_range_rate_mps` | **The repo's convention, stated here because the spatial extension's own is inconsistent** (its field table says degrees east of true north, its examples measure from boresight): `azimuth` is the compass bearing in degrees, clockwise from true north, at the receive site; `elevation` degrees up from the local horizontal. The extension's `range` is the slant range to the source, so the bistatic range R_T + R_R, in m, not halved, and its time derivative in m/s, positive receding (data-001 §5), go in the two `radar:` keys |
| `radar:scans` (a fourth top-level object) | one per file: `radar:scan`, `radar:time_s`, `radar:file` | no absolute epoch (data-001 §5); no `core:datetime`; *required* |

At the edges, `read_iq`:

- refuses a `radar:schema` major it does not know (data-001 §7);
- keeps unknown keys (a later minor version still reads) and `core:version`, unchecked (it names
  the SigMF vocabulary, not this format);
- refuses with `ValueError` naming the key or file, never a warning or a skipped scan: a missing
  required key, a `core:sample_rate` or shape unlike the scenario's burst, a truncated or missing
  `iq_NNNNN.npz`, a noise burst without `reference{k}`, as `pulse_compress` and the scenario loader
  raise today: a mismatched cube would map on wrong axes, a skipped scan shorten the run unseen.

## 4. Decisions

### 4.1 D101 — Polarity is one boolean, applied once, at read

`spectral_inversion: bool` is the only polarity flag, in the metadata file (`radar:spectral_inversion`,
default false) and in `dsp.apply_polarity(data, *, spectral_inversion)`. A swapped-I/Q recording is
declared `spectral_inversion = true`, not by a second flag: the j it differs by is a constant phase.
There is no AUTO (Linux has one): detecting inversion means trusting a known target, a calibration,
not a reader's job. The flag is applied once, at read, by the two callers of `recording.read_iq`:
`verify/stepper.scan_source` (before a `recording_path`'s cubes reach `simulate.iq.scan_iq`) and the
`replay` stage (its corrected treatment); every stage downstream gets corrected cubes and no other
function takes a polarity argument, so a chain cannot correct twice. A writer stores the samples as
received, with the flag: the run's own recording holds conj(x) and true for P1–P3, x and false for
P4; in P3 only the stream is inverted, not `reference0`. The name "conjQ" appears in no source and
is not used.

### 4.2 D102 — The recording format: the repo's npz plus a metadata file in SigMF's vocabulary

The samples stay data-001 §6.7's `iq_NNNNN.npz`; a noise burst's archive also holds `reference{k}`,
the code it sent (`ScanIq.references`, never written today), because a noise recording cannot be
correlated, cancelled or injected without it. Beside them, the metadata file (§3.6) is **not** a SigMF
Recording: SigMF's dataset is one interleaved binary file per recording and cannot hold a pulse
structure (PRF, chirp, gate), so the repo borrows the key names (CC-BY-SA-4.0, vocabulary only) and
adds a `radar:` namespace for what SigMF lacks. Nor is it schema-valid SigMF: v1.2.6's schema allows
no top-level object beyond its three, and the metadata file adds `radar:scans`. `recording.py` needs only
`json` and NumPy and joins R11's list of modules allowed I/O (`readability/check_code.py`'s
`OFF_HOT_PATH` and docstring, CLAUDE.md's line).

### 4.3 D103 — Injection is a path set through the existing kernels, added inside `scan_iq`

An injected target is a `PropagationPaths` (data-001 D1, D6) made by `point_paths`; `inject_paths`
adds its noiseless synthesis through the burst's own kernel, not a renderer of its own as passim
has, so an injection is right whenever synthesis is, and stop-and-hop, the pulse overrun into the
next row and the receive response come for free.

Where it is added decides who sees it: inside `simulate.iq.scan_iq(scenario, *, n_scans=None,
cubes=None)`, the one cube source. `cubes`, per-scan tuples (with their references for a noise
burst), replaces synthesis when the stepper passes a recording; either way `scan_iq` adds the
`[[injection]]` paths to each cube before yielding it, and stays pure (it reads no file). The
stepper's `scan_source(ctx)` builds that call, reading and correcting a `recording_path` once; the
core stages that call the generator today (`verify/chain.py`'s `iq` and `rd`, `verify/doa.py`'s
`doa`) call it instead, one line each. So `rd`, `detect`, `doa`, `replay` and `inject` see one
injected cube: `doa` measures the direction (A14) on the cube `rd` detected (A13), and the recording
`replay` writes holds the injection, listed in its metadata file's `annotations`: an injection is part of
what a recording records, the honest ground truth. `keystone` stays on `scan_iq` (an injection, no
recording) until a spec wants one. `leakage` reuses `rd`'s cancelled scans when `rd` ran, a
recording's included, and calls `scan_iq` only when run alone (`verify/leakage._cancelled_scans`).

`inject_into_product` is the map-domain closed form, for a reader who holds only a product (a
recorded map, a large cube); its tests and its limit (no range walk) are §3.3's and A15's. It stays
in `pipeline.py`, but `inject_paths` goes to `simulate/iq.py` beside its caller `scan_iq`:
`pipeline` imports `simulate.iq` (`scan_products` takes a `ScanIq`), so a `pipeline.inject_paths`
would make the import circular.

### 4.4 D104 — An aperiodic recording is delayed linearly

`stream_baseband` treats a CPI as one period, exact for the repo's own periodic code; a recorded
reference is not periodic, and a circular delay would carry its last samples onto its first. So the
delay is linear, by §3.3's edge rule: D zeros before the recording's `reference{k}` (D102), via
019's `lead_in_samples`. FMCW and pulsed kernels take the delay analytically and need no rule.

### 4.5 D105 — The refractive index lives on the delay-to-range axes only

n enters where a delay becomes a range: `range_bin_centres_m`, `delay_bin_centres_m`, `map_axes`,
the beat-frequency pair, and `point_paths`' caller converting a range to a delay. Its value is
`[propagation] refractive_index_linear` (default 1.0) or the 009 amendment's
`refractive_index_linear(refractivity_n_units(...))`, never a literal (R4). The same factor belongs
on the rate axis (rate = −f_D λ₀ / n) and the steering phase. MATLAB's `range2time(r, c)` takes the
propagation speed as an argument, default c. This spec leaves it off both: `wavelength_m` is the
transmitter's vacuum wavelength, used in a dozen places, and the errors are small. On the rate it is
3.843449e-4 relative, 0.03075 m/s at 80 m/s against a 0.119496 m/s bin (0.26 of a bin); on the
steering phase the vacuum λ reads every direction cosine as n u, δu = 3.84e-4 u, 1.3e-5 at P4's u =
0.0349 against σ_u = 3.860e-4. The docstrings of `Radar.wavelength_m`, `doppler_bin_centres_mps` and
`steering_vectors` state both with these numbers.

### 4.6 D106 — Not built, and the workstream boundary

| Not built | Why |
| :--- | :--- |
| SigMF dataset files (`.sigmf-data`) and sigmf-python | The npz holds the pulse structure SigMF cannot; LGPL dependency for no gain |
| Other recorders' formats (other HDF5 recorders, blah2's JSON maps, KrakenSDR) | One reader per format is a separate spec; the metadata file is the contract a converter writes to |
| Automatic polarity detection (Linux's AUTO) | A calibration against a known target, not a reader's job (D101) |
| Injection of extended or fluctuating targets | A point path per call; a Swerling draw belongs to `swerling_rcs_m2` upstream of `power_w` |
| n on the rate axis and steering | 0.26 of a rate bin at 80 m/s and 1.3e-5 in u, against a vacuum λ used in a dozen places; noted in the docstrings (D105) |

This scenario claims:

```
config/scenario_018_{fmcw_polarity,pulsed_polarity,noise_polarity,injection}.toml (with [verify])
spec/scenario-018-recorded-iq.md (deleted by the implementing PR); a Scenarios row in docs/README.md
spec/data-001-formats.md (§3.5's files, §3.6's metadata file; the next minor version)
src/radar_forge/, every path below:
  recording.py               (new: read_iq, write_iq, RecordingMetadata)
  dsp.py                     (apply_polarity; refractive_index_linear on range_bin_centres_m,
                              delay_bin_centres_m; D105's note in doppler_bin_centres_mps)
  radar.py                   (D105's note in wavelength_m)
  propagation/free_space.py  (point_paths)
  array/geometry.py          (array_frame_to_enu; D105's note in steering_vectors)
  signal.py                  (the beat pair's refractive_index_linear; stream_baseband's lead-in)
  pipeline.py                (inject_into_product; map_axes' refractive_index_linear)
  simulate/iq.py             (inject_paths; scan_iq's cubes= and the injection)
  figures/                   (render_range_doppler(ax=None), for replay.png)
  migration.py               (pulse_compress(reference=None), ≈ +6)
  settings/, scenario.py     ([recording], [[injection]])
  verify/recording.py        (new: stages "replay", "inject")
  verify/stepper.py          (scan_source)
  verify/chain.py, doa.py    (iq, rd, doa: scan_iq(...) -> scan_source(ctx); iq writes
                              reference{k} with --save-iq)
readability/check_code.py (R11's list), CLAUDE.md (R11 line, two "Where things are" rows)
tests/test_{recording,dsp,free_space,pipeline,simulate_iq,geometry,scenarios}.py;
tests/test_migration.py (the reference keyword); tests/test_signal.py (019's A1-A3, the lead-in)
```

Consumed, never edited: `signal.py`'s kernels and the rest of `stream_baseband` (its lead-in is
§1's); `waveforms.lfm_chirp`; `detection.py`; the `doa` stage's estimators; 009's refraction
functions, `PropagationSettings` and its `refractive_index_linear` key (§3.1); data-002's tables.
Data-002 cites §3.5's files and `radar:schema`; 016, `array_frame_to_enu`; 019's PR, the lead-in.

## 5. Build sequence

| Step | Module | Lines after (architecture-002 §4's ledger, counted from `12c6fc8`, before `cc19d25`; on main, add main's growth since: today − the ledger's base) | Notes (today: `wc -l` at `cc19d25`) |
| :--- | :--- | ---: | :--- |
| 1 | `dsp.py` *(edit)* | ≈ 664 | `apply_polarity` (≈ 15); the keyword on two axis functions (≈ 8): + 23 on the ledger's 637 at `12c6fc8`, ≈ 641 after 008's first PR; 715 today (after #17), so ≈ 742 on main |
| 1a | `signal.py` *(edit)* | ≈ 740 (ledger); ≈ 860 (017 §5) | `stream_baseband(lead_in_samples=)` to 019's D60 (≈ 25, 019 §5) and the beat pair's `refractive_index_linear` (≈ 5): + ≈ 30 on the ledger's ≈ 710 after 017 (644 at `12c6fc8`; ≈ 715 with 015, −70 to `waveforms.py` by refactor PR 6, +65 by 017), or on 017 §5's ≈ 830 (764 today); the second is past R10's 800 unless the ledger's relief (015's LO phase noise to its own module) lands first |
| 2 | `propagation/free_space.py` *(edit)*, `array/geometry.py` *(edit)* | ≈ 580, ≈ 475 | `point_paths` (≈ 30, on ≈ 550 after 009 and 013); `array_frame_to_enu` (≈ 15, on ≈ 460 after 008's first PR) |
| 3 | `pipeline.py`, `simulate/iq.py`, `migration.py` *(edit)* | ≈ 535, + ≈ 50, ≈ 658 | `inject_into_product` (≈ 55) in `pipeline.py`: the ledger's 532 at `12c6fc8`, ≈ 595 before Phase 6 (015, 013, 009), ≈ 480 before this spec (PR 5 −160 est., 017 +20, data-002 +25 est.); 536 today, so ≈ 539 on main; unsplit it would reach ≈ 745. `inject_paths` (≈ 40) and `scan_iq`'s `cubes=` and injection (≈ 10) in `simulate/iq.py`, out of `pipeline.py` to avoid a circular import (D103): ≈ 300 after every spec. `pulse_compress(reference=)` ≈ +6 on 642 today plus 013's 10 |
| 4 | `recording.py` *(new)*, `readability/check_code.py` *(edit)* | ≈ 220, 788 | `RecordingMetadata` (a frozen dataclass of §3.6's four objects), `write_iq`, `read_iq`, JSON with sorted keys and `repr` floats (data-001 principle 4); `recording.py` on R11's list (+1 on 787; 009 adds nothing, 009 §4.10.5) |
| 5 | `settings/`, `scenario.py` *(edit)* | ≈ +45 | `[recording]` and `[[injection]]`; the loader converts the injection's array-frame angle (D103) |
| 6 | `verify/recording.py` *(new)*, `verify/stepper.py`, `verify/chain.py`, `verify/doa.py`, `figures/` *(edit)* | ≈ 320; ≈ +20, +3, +1, ≈ +5 | `replay`, `inject`, writing §3.5's files; `scan_source`; the call sites; `render_range_doppler(ax=None)` for `replay.png` |
| 7 | configs and tests | — | 001, 005, 006 pass their `[verify]` tables unchanged throughout |

## 6. Acceptance

Unit criteria live in the test files named; end-to-end ones in the `[verify]` tables, checked by
`verify/recording.py` (and `doa` for P4) and run by `tests/test_scenarios.py`, marked `slow`. The
fast suite runs three scans of P1 and P2 and one of P3 and P4 (`scripts/regen_golden.py`
`FAST_SCANS`: 005's cancellation costs about 4 s a scan in the prototype, and 006's 16-channel cube
is 65.5 MB a scan before P4 writes, reads and maps it). The baselines' "no detection at the truth"
bounds allow one scan in 120: at P1's and P2's false-alarm probability pfa = 1e-5 a false alarm
within one bin of a fixed cell (3 × 3 cells) has probability about 9 pfa = 9.0e-5 a scan, 0.0107
over 120 scans, so an exact zero would be tied to the seed.

| # | Criterion | Bound | Prototype | Why this tolerance | Where |
| :--- | :--- | :--- | :--- | :--- | :--- |
| A1 | swap(I, Q) equals `1j * conj(x)`; `apply_polarity` twice is the identity; false returns the input object | exact equality | True, True | identities | `tests/test_dsp.py` |
| A2 | Deramped FMCW mirror identity: noiseless `rd(conj x)[−d, −k] = conj(rd(x)[d, k])` on S1 | relative 1e-12 | 1.33e-16 | two FFTs of float64 | `tests/test_dsp.py` |
| A3 | **P1 baseline fails**: uncorrected, no detection within one bin of the truth (one scan in 120 allowed for a false alarm); one at the predicted mirror in every scan | `uncorrected_detection_fraction_max = 0.01`, `mirror_detection_fraction_min = 1.0` | scan 0: peak (86, 766) against mirror (85.997, 765.695); none at the truth | the mirror is exact (A2); 0.01 admits one false alarm in 120 scans (preamble) | `[verify]` P1 |
| A4 | **P1 current succeeds**: corrected, detected within one bin of the truth every scan, and the cube equals the synthesised one bit for bit | `replay_detection_fraction_min = 1.0`, `round_trip_tolerance = 0.0` | peak (170, 234), 51.71 dB | conj is exact; npz is lossless | `[verify]` P1 |
| A5 | **P2 baseline fails** (local chirp): uncorrected map-peak loss at least 10 dB and no detection within one bin of the truth | `uncorrected_peak_loss_min_db = 10.0`, `uncorrected_detection_fraction_max = 0.01` | 13.10 dB on the noisy scan 0 (13.62 dB noiseless); 0 detections | 3.1 dB under the noisy loss; the continuous-time peak loss is 13.46 dB, 10 log₁₀(2BT) = 16.02 dB the response's flat middle; 0.01 as A3 | `[verify]` P2 |
| A6 | P2 both inverted, through `pulse_compress(..., reference=conj(chirp))`: delay index unchanged, Doppler index N − d, \|A\| ratio 1, and the map equals `conj` of the right one at mirrored Doppler; `reference=None` reproduces today's output bit for bit | \|ratio − 1\| ≤ 1e-9; relative 1e-12; exact | 1.000000; 1.51e-16 | matched filtering is linear | `tests/test_migration.py`; the `replay` stage records it as `both_inverted` rows |
| A7 | P2 current: corrected, detected every scan | `replay_detection_fraction_min = 1.0` | 1 detection at (109, 93) | as A4 | `[verify]` P2 |
| A8 | **P3 baseline fails**: uncorrected, cancellation depth at most 1 dB and no detection near the truth | `uncorrected_cancellation_depth_max_db = 1.0`, `uncorrected_detection_fraction_max = 0.01` | 0.001 dB; 0 detections | a circular code is uncorrelated with its conjugate; 1 dB is far from 40.934 dB; 0.01 as A3 | `[verify]` P3 |
| A9 | P3, noiseless target alone: the uncorrected map's largest cell is below 0.05 of the right map's peak in amplitude | ≤ 0.05 | 0.0051 | the spread target is noise of 1/√(LP) = 1.105e-3 per cell (L = 400 the batch, P = 2048), over 2 097 152 cells the root of the expected largest power, √(ln n + γ) = 3.890, times that is 0.0043; the measured rms per cell is 1.3035e-3, not 1.105e-3 (the right peak sits 0.22 lag off its bin), and 3.890 × 1.3035e-3 = 0.00507 is the prototype's 0.0051; a tenfold margin | `tests/test_pipeline.py` |
| A10 | P3 current: corrected, depth within 005's tolerance of 40.946 dB and detected every scan | `cancellation_depth_db = 40.946`, `cancellation_tolerance_db = 0.05`, `replay_detection_fraction_min = 1.0` | 40.934 dB | 005's own [verify] numbers | `[verify]` P3 |
| A11 | `point_paths`: `abs(amplitude_linear)**2 == power_w`, delay and Doppler stored as given; `inject_paths` with `rng`-free synthesis equals `data + fmcw_deramp_baseband(paths, …, rng=None)` | exact; relative 1e-15 | — | one multiplication | `tests/test_free_space.py`, `tests/test_simulate_iq.py` |
| A12 | `array_frame_to_enu` inverts `enu_to_array_frame`; P4's direction gives bearing 237.795° | 1e-15 absolute; 1e-9° | 237.795000° | a rotation and its transpose | `tests/test_geometry.py` |
| A13 | **P4 injection found where predicted**: a detection's centroid within half a bin of the predicted cell (88, 300) every scan | `injection_offset_max_bins = 0.5` | 0.0000 bins | an exact bin by construction | `[verify]` P4 |
| A14 | **P4 direction**: the `doa` stage's Bartlett estimate at the injected cell within six CRB deviations of u = 0.0348995 | `injection_direction_cosine_tolerance = 0.00232` | scan 0 error +5.897e-4 (1.5 σ_u); expected rms σ_u = 3.860e-4; two 20-draw checks gave rms 2.867e-4 (max 4.392e-4) and 4.06e-4 (max 7.0e-4) | six σ_u, as 006 bounds ML; the scan reaches `doa` through `scan_iq` (D103) | `[verify]` P4 |
| A15 | `inject_into_product`: closed form against the FFT of the separable echo; against the IQ-domain injection at zero Doppler; at +4.78 m/s, whole map | relative 1e-12; 1e-9; 1e-2 of the peak | 2.37e-14; 2.86e-10; 4.088e-3 | Dirichlet sums; delay round-off; the range walk of 0.0082 bins | `tests/test_pipeline.py` |
| A16 | Linear delay of a recorded reference: an integer delay of d ≤ D samples equals the reference shifted by d, d zeros in front, and never wraps (the last d samples do not reach the first d) | 1e-12 of unit power (019 A2); exact for a static path | — | 019's D60 runs the phase ramp on the (D + N,) record, so the leading zeros are computed, to one FFT pair's round-off (019 A2's prototype 2.89e-13); only `_delayed_code`'s `np.roll` branch, a whole delay equal in every batch (zero Doppler), is exact (D104) | `tests/test_simulate_iq.py` |
| A17 | Refractive index: every axis with n equals the vacuum axis divided by n; at n − 1 = 3.844927e-4, 10 000 m reads 9 996.1566 m | relative 1e-15; ±1e-4 m | 9 996.1566 m | one division | `tests/test_dsp.py` |
| A18 | Metadata file round trip: `read_iq(write_iq(...))` returns the same arrays (bursts and `reference{k}`) bit for bit and a `RecordingMetadata` equal to the one written; an unknown `radar:` key is kept; an unknown major `radar:schema` raises; `core:version` (the SigMF vocabulary version) is kept and never checked; the annotations' `radar:bistatic_range_m` and `radar:bistatic_range_rate_mps` come back equal; a missing required key (`core:datatype`, `core:sample_rate`, `core:num_channels`, `radar:schema`, `radar:power_scale_w`, `radar:burst_index`, `radar:waveform`, `radar:scans`), a mismatched `core:sample_rate` or burst shape, a truncated or missing archive and a noise burst without `reference{k}` each raise `ValueError` naming it; a missing `radar:spectral_inversion` reads false and a missing `radar:refractive_index_linear` 1.0 | exact | — | data-001 principle 4 (`repr` floats); npz is lossless; §3.6's edges | `tests/test_recording.py` |
| A19 | One cube source: with `[[injection]]`, the cube `doa` maps equals the cube `rd` maps for the same scan, and with `recording_path` set to a run's own recording, `scan_source` yields the cubes `scan_iq` synthesised, bit for bit | exact | — | both stages draw from one generator (D103), and the round trip is lossless | `tests/test_scenarios.py` (P4) |

## References

.. [1] The SigMF Project, *Signal Metadata Format (SigMF) Specification*, v1.2.6, 2025,
       https://github.com/sigmf/SigMF (`sigmf-schema.json`; "SigMF Dataset Format": complex
       samples interleaved, in-phase first). CC-BY-SA-4.0; vocabulary only.
.. [2] GNU Radio, `gr::blocks::swap_iq`, header `gnuradio/blocks/correctiq_swapiq.h`, v3.10;
       doxygen text as quoted. GPL-3.0-or-later; names only.
.. [3] Linux kernel, `include/uapi/linux/dvb/frontend.h`, `enum fe_spectral_inversion`.
       LGPL-2.1+ WITH Linux-syscall-note; names only.
.. [4] benedekt (GitHub user; author name not seen), *passim*,
       https://github.com/benedekt/passim (`solve_path`, `render_path`). MIT; structure only.
.. [5] ITU-R, Recommendation P.453-14, *The radio refractive index: its formula and refractivity
       data*, 2019, eqs (1)-(2), as the 009 amendment cites them.
.. [6] M. A. Richards, *Fundamentals of Radar Signal Processing*, 2nd ed., McGraw-Hill, 2014,
       §4.6 (the matched filter), as `dsp.matched_filter` cites it.
.. [7] The SigMF Project, *Spatial extension* (`spatial.sigmf-ext.md`), v1.1.0: the `bearing`
       object and the annotation fields `spatial:signal_azimuth`, `spatial:signal_bearing`. Read
       through a fetch only. CC-BY-SA-4.0; vocabulary only.
