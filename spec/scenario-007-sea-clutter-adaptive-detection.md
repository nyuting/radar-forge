# Scenario 007 — A slow boat in spiky sea clutter: compound-Gaussian clutter and adaptive detection (AMF, Kelly, ANMF with Tyler's estimator)

## Read this first

A coastal radar seeks a small boat in sea clutter 30 dB above the noise. The clutter leaks into the
boat's Doppler bin, its cell of the FFT over the 8 pulses. Its texture, each range bin's clutter
power over the mean, is spiky: bins of many times the mean cross Gaussian thresholds.

The baselines are CA-CFAR on the Doppler map, alone or after a three-pulse canceller that assumes
the clutter at zero Doppler, and AMF, Kelly's test and the ANMF on the sample covariance (§1's
Words); their false-alarm rates move with the texture. That covariance, learned from 32 neighbours
(the training), whitens the clutter: it undoes its pulse-to-pulse correlation, removing the leak
wherever its Doppler sits. The current method is the ANMF, a cosine blind to the tested bin's power,
on Tyler's estimator, blind to each training bin's power. Its **false-alarm ratio**, false alarms
over tests × design Pfa (false-alarm probability), stays 1 for any texture law or spectrum when the
texture scales clutter and noise alike: decision D43. D labels are §4's decisions; A labels, §6's
criteria.

Four runs of 400 scans, measured in the prototype (§6):
- S1 (A28), Gaussian clutter, the control: ratios near 1; the Doppler map finds the boat in 1 % of
  scans.
- S2 (A29), spiky clutter, the texture scaling clutter and noise alike: Tyler's ANMF 0.97×, AMF 68×.
- S3 (A30), amplitude clutter, spiky sample by sample, outside D43: Doppler map, canceller, AMF and
  Kelly 11–25×; Tyler 0.2× to 2.2× across Doppler bins.
- S4 (A32), spikes over untextured receiver noise: none holds (Tyler 5.7×, Kelly 12.8×); the
  guarantee needs noise that is spiky too, or negligible (§4.7).

Which detector: at design thresholds, Kelly below about 20 dB CNR and Tyler's ANMF above it; with
a threshold calibrated on the clutter, Kelly at this scene's 30 dB CNR (§4.7).

- Build, in this order, after architecture-002's refactor PRs 1 (covariance functions into
  `adaptive/`, `clutter.py` freed) and 2 (the `propagation/` package): `clutter.py`,
  `adaptive/covariance.py` (shared with 008, 013, 014, 022), `adaptive/detectors.py`, the
  `adaptive_detection` stage (§5).
- Edges. Intended: at range ends CA-CFAR and the canceller keep `cfar_detect`'s clipped,
  calibrated windows; the training slides inward to keep 32 bins, as the false-alarm laws need a
  fixed `n_train`. Bins whose training holds the boat go uncounted (§3.4); a texture without
  `texture_scales` is refused (§3.3); an unconverged Tyler estimate raises (D44); a one-scan run
  judges only A27 (§6).

## 1. Status & Purpose

**Status: specified, not implemented.** It depends on today's `detection.py` and `dsp.py`, and on
refactor PRs 1 and 2 of `spec/architecture-002-packages.md`. PR 1 moves the covariance functions
into `adaptive/covariance.py` and frees the name `clutter.py`; PR 2 moves the radar equation into
`propagation/free_space.py`. It needs nothing from specs 008, 009 or 013–016; 014 adds Ward's
clutter patches to the flat `clutter.py` it creates.

**Words**, each used in this one sense below:

- **Disturbance**: everything in a range bin but the boat, sea clutter plus thermal noise.
- **Snapshot**: one range bin's 8 pulses after compression; the **primary** is the one under test,
  the **training** the 32 that estimate its covariance.
- **Compound-Gaussian**: a snapshot `sqrt(τ) · c`, a positive **texture** τ (the range bin's power
  over the mean, unit mean) times a Gaussian **speckle** vector `c`.
- **CNR**, **SCR**: clutter-to-noise and signal-to-clutter ratios, per range bin per pulse after
  compression. **SINR**: signal-to-interference-plus-noise ratio after the Doppler or whitening
  filter over the 8 pulses.
- **Pfa**: probability of false alarm. **CFAR**: constant false-alarm rate.
- **AMF**, **Kelly**, **ANMF**: the adaptive matched filter, Kelly's generalised likelihood ratio
  test (GLRT) and the adaptive normalised matched filter, each whitening the primary with a
  covariance estimated from the training (§1.1, §3.6.3).
- **SCM**, **NSCM**: the sample covariance matrix, and its normalised form that scales each
  snapshot to unit norm first (MATLAB's names); **SCM-ANMF** is the ANMF on the SCM.
- **H0**, **H1**: no boat in the primary, and a boat in it; **Pd**: probability of detection.

Why build it now:

1. **It separates two guarantees that are usually blurred.** A detector is CFAR *in the covariance*
   when its false-alarm rate does not depend on the clutter's spectrum, and *in the texture* when it
   does not depend on the clutter's power from range bin to range bin. CA-CFAR, AMF and Kelly have
   only the first; Tyler's ANMF has both when the texture scales the whole disturbance (§4.3),
   and neither exactly over untextured receiver noise (§4.7).
2. **Every baseline has a closed form**: Gaussian false-alarm rates are hypergeometric functions,
   Pd of Kelly, AMF and CA-CFAR finite sums over a Beta-distributed loss, texture moments gamma
   ratios. The tests check those; the Monte Carlo measures only what has no closed form.
3. **It gives the package its covariance module.** Sample, normalised and Tyler estimates,
   whitening, projection and dominant subspaces are specified once, here, with the shapes and
   errors that 013 (eigen-projection), 014 (principal components, Gaussian clutter draws), 008
   (smoothing, Toeplitz averaging) and 022 (Toeplitz averaging, whitening) consume.

### 1.1 Upstream inspiration

| Upstream | What it is | What radar-forge takes | Licence | Baseline or current |
| :--- | :--- | :--- | :--- | :--- |
| Finn & Johnson 1968; Richards 2014 §6.5 and §5.2.1, as cited by `detection.py` and `dsp.py` [1] | Cell-averaging CFAR on square-law cells; the pulse canceller `(1 − z⁻¹)^(n−1)` | today's `detection.cfar_detect` on the Doppler map, and `dsp.mti_filter(n_taps=3)` ahead of it, unchanged | paper and book, written from equations | **Baselines** (conventional processing) |
| Kelly 1986 [2] | The generalised likelihood ratio test (GLRT) for a known signal in Gaussian noise of unknown covariance, trained on secondary data; Pfa in closed form, Pd as a finite sum | `kelly_statistic`, `kelly_probability_of_false_alarm`, `kelly_threshold`; Pd as a test oracle | paper, written from equations (they are unnumbered: cited by section and page) | **Baseline** (Gaussian-optimal); the choice at low CNR over receiver noise (§4.7) |
| Robey, Fuhrmann, Kelly & Nitzberg 1992 [3] | The adaptive matched filter (AMF): Kelly's statistic without the primary in the normalisation; Pfa and Pd as integrals over the Reed–Mallett–Brennan (RMB) loss factor | `amf_statistic`, its Pfa; eqs. (35)–(38), (44) as the Pd oracle | paper, written from equations | **Baseline** |
| Kraut, Scharf & McWhorter 2001 [4]; Liu, Li & Himed 2015 [5]; Pascal & Ovarlez 2015 [6] | The adaptive normalised matched filter (ANMF), also the adaptive coherence estimator (ACE): a cosine, scale-invariant in the primary; its Pfa with the sample covariance in closed form | `anmf_statistic`, `anmf_probability_of_false_alarm`, `anmf_threshold` | papers, written from equations | **Baseline** with the sample covariance; **current** with Tyler's estimator |
| Pascal, Chitour, Ovarlez, Forster & Larzabal 2008 [7]; Tyler 1987 [8] | Tyler's fixed-point estimator of the covariance structure in compound-Gaussian noise: existence, uniqueness up to scale, convergence of the iteration | `tyler_covariance`; the NSCM as its first iterate | papers, written from equations (the 2008 paper from its HAL draft) | **Current** |
| Delmas 2025 [9] | Survey of elliptically symmetric distributions: the compound-Gaussian representation, K and Student-t texture laws | the clutter model `sqrt(texture) · speckle` and two of its texture laws | arXiv preprint (book chapter), written from equations | Scene model |
| Vicen-Bueno, Rosa-Zurera, Cuadra-Rodriguez & de la Mata-Moya 2006 [10] | Coherent correlated Weibull clutter: a correlated complex Gaussian sequence through a memoryless nonlinearity; the output's correlation as a hypergeometric function of the input's | `amplitude_clutter`'s method and `amplitude_correlation`'s Weibull form, re-derived (§3.6.1) | paper, written from equations | Scene model (amplitude clutter, D41) |
| RobustSP toolbox, `codes/03_Covariance/examples/radardetect.m` [11] | The nearest published experiment: p = 8, unit-mean gamma texture of shape 0.5, Tyler and Huber estimators against the known-covariance ANMF threshold | the experiment's dimensions (n_dim 8, shape 0.5); nothing copied | non-commercial licence: structure only | Benchmark |
| pyRiemann `covariance_mest(X, "tyl")` [12] | BSD-3 Python implementation of Tyler's estimator (`norm="trace"`, `assume_centered=False` by default) | the trace normalisation; a warning, written into `sample_covariance`'s docstring, that it and `np.cov` center the data and this module never does. Not a dependency | BSD-3 | Reference |
| MATLAB `phased.CovarianceEstimator` | `Method = "SCM" \| "NSCM"` | the two names only | proprietary: names only | Vocabulary |

No maintained Python package generates compound-Gaussian clutter or implements Kelly, AMF or ANMF
detectors; everything above is written from the equations, with SciPy's `hyp2f1`, `gamma` and
distributions as the only numerical dependencies.

---

## 2. Overview & Geometry

The radar stands on the coast at the ENU origin and looks north over the sea. The scene is
synthesised range bin by range bin after pulse compression (D45): 256 range bins of one burst (a
coherent processing interval, CPI) of 8 pulses per scan, each range bin one snapshot.

```
        N (boresight)
        ^
        |      range bins: 256 x 14.99 m slant = 3.84 km, bistatic 12.0 to 19.67 km
        |   ...............................................................
        |   :  sea clutter in every range bin, CNR 30 dB, texture per bin  :
        |   :                                                              :
        |   :            [>]  small boat, 1 m^2, 8.0 km, receding 3.82 m/s  :
        |   :                 range bins 133 to 139 (bistatic 16.0 km), -250 Hz
        |   :..............................................................:
        |
       (R)  coastal X-band radar, 34.7180 N 76.6720 W, 10 m; 9.8 GHz, 10 MHz LFM, PRF 1 kHz, 8 pulses
```

### 2.1 Why the sea is hard twice over

| Property | What it does | Classical fix | Its weakness here |
| :--- | :--- | :--- | :--- |
| Doppler colour: clutter spectrum centered at +32.69 Hz, 65.38 Hz wide (one standard deviation) | Leaks into the boat's Doppler bin through the 8-pulse filter's sidelobes: 20.9 dB of clutter in the boat's bin | A fixed canceller ahead of the FFT (`mti_filter`, three pulses); or whitening with the clutter covariance learned from neighbouring range bins (AMF, Kelly) | The canceller assumes the clutter sits at zero Doppler (§3.5's sweep); the adaptive thresholds assume Gaussian training data |
| Spikes: the clutter power of a range bin is the mean times a **texture** of unit mean, gamma-distributed with shape 0.5 | A spiky range bin under test crosses a threshold set for Gaussian clutter; a spiky training bin inflates the estimate | — | CA-CFAR, the canceller, AMF and Kelly lose their false-alarm rate |

### 2.2 The chain

```
  config/scenario_007_sea_clutter_{gaussian,spiky,weibull,spiky_noisy}.toml
          |  [[target]] fixed geometry   [sea_clutter]   [adaptive_detection]   [detection]
          v
  scenario.py / settings.py   SeaClutterSettings, AdaptiveDetectionSettings      WIDENED
          |
          v   per scan, in the stage verify/adaptive_detection.py               NEW (D45)
  propagation/free_space.py   received_power_w, doppler_shift_hz                 UNCHANGED
  clutter.py                  gaussian_spectrum_covariance -> C; M = CNR C + I   NEW
                              compound_gaussian_clutter | amplitude_clutter      NEW (D41, D58)
          |   snapshots (n_range_bins, n_pulses) = (256, 8): the disturbance (the texture on
          |   clutter and noise together, or on the clutter alone: `texture_scales`), plus the boat
          |
          +--> dsp.doppler_fft (rectangular) -> detection.cfar_detect along range  UNCHANGED
          +--> dsp.mti_filter (3 pulses) -> doppler_fft (8 bins) -> cfar_detect     UNCHANGED
          |                                     (CA, 16 + 16 bins, guard 2)        baselines
          |
          +--> training: the 32 nearest range bins outside a guard of 2
  adaptive/covariance.py      sample_covariance | tyler_covariance             WIDENED (D42, D44)
  adaptive/detectors.py       amf / kelly / anmf at 8 Doppler steering vectors  NEW
                              thresholds: closed forms; Tyler's by Pascal-Ovarlez eq. (20) (D43)
          v
  adaptive_detection.csv, sea_clutter.csv, adaptive_detection.png   (§3.7)
```

### 2.3 Baseline and current, per variant

Every variant runs every detector of §2.2's chain; only the disturbance changes.

| Variant | Disturbance | What it shows |
| :--- | :--- | :--- |
| **S1** `gaussian` | Gaussian clutter plus noise, coloured | every detector holds its false-alarm rate; the Doppler map misses the boat; the adaptive detectors beat the fixed canceller, which relies on the clutter sitting near zero Doppler (§3.5) |
| **S2** `spiky` | S1's disturbance (clutter plus noise) times a gamma texture of shape 0.5 per range bin: compound-Gaussian, K-distributed amplitude (`texture_scales = "disturbance"`, D45) | the baselines' false-alarm ratios reach 67× in iid trials (§3.5), 68× in the stage (A29); Tyler's ANMF holds its rate, because a range bin's power cancels from both its statistic and its estimate (D43) |
| **S3** `weibull` | S1's disturbance through the Weibull-amplitude nonlinearity of shape 1 (amplitude clutter, D41): the same intensity moment, 6, but not compound-Gaussian, and a wider spectrum | D43's proof does not apply: Tyler's false-alarm ratio moves with the Doppler bin (A30 checks that spread), and the widened spectrum costs optimum SINR (§3.5) |
| **S4** `spiky_noisy` | The physical case: the gamma texture on the clutter alone, over untextured receiver noise (`texture_scales = "clutter"`) | no detector holds its design rate; Tyler's ANMF has the smallest ratio at this CNR, and Kelly detects more once both are held to the same measured rate (§4.7) |

---

## 3. Parameter Matrix

### 3.1 Radar and site

| Parameter | TOML key | Value | Source |
| :--- | :--- | :--- | :--- |
| Site | `[site.tx]` | 34.7180 °N, 76.6720 °W (`longitude_deg = -76.6720`), 10 m above the ellipsoid; monostatic | synthetic coast; it sets the ENU origin and nothing else |
| Waveform | `[[burst]] waveform` | `"pulsed"`, LFM | |
| `carrier_frequency_hz` | `[[burst]]` | 9.8e9 (λ = 30.5911 mm) | the repository's X band |
| `bandwidth_hz`, `chirp_duration_s` | `[[burst]]` | 10.0e6, 10.0e-6: B T = 100 (20 dB of compression) | slant resolution c/(2B) = 14.9896 m |
| `sample_rate_hz` | `[[burst]]` | 10.0e6: one sample per resolution cell | range bins independent after compression (D45) |
| `prf_hz`, `n_pulses` | `[[burst]]` | 1.0e3, 8: CPI 8 ms, Doppler bin 125 Hz | n_dim = 8, RobustSP's dimension |
| `transmit_power_w`, `gain_tx_dbi` | `[[burst]]` | 100.0, 30.0 | a solid-state marine radar |
| `gain_rx_dbi`, `noise_figure_db` | `[receiver]` | 30.0, 3.0 | |
| Scans | `[scans]` | `scan_period_s` 0.05, `duration_s` 20.0: 400 scans of one burst each | each scan draws new clutter (D45) |

### 3.2 The boat

| Parameter | TOML key | Value | Why |
| :--- | :--- | :--- | :--- |
| `rcs_dbsm` | `[[target]]` | 0.0 (1 m²), Swerling 0 | a small boat |
| `position_enu_m` | `[[target]]` | [0.0, 8000.0, 0.0] | 8.0 km north, at the radar's height (no multipath model; specs 009 and 021 model propagation over the sea) |
| `velocity_enu_mps` | `[[target]]` | [0.0, 3.8238834, 0.0] | receding: bistatic range rate 7.6477668 m/s, Doppler −250.0000005 Hz, FFT bin 2 of 8 |

Over the window (scans at t = 0 … 19.95 s) the boat opens 76.29 m: its range bin moves from 133
(133.4256) to 139 (138.5149), and its SNR falls 0.1649 dB.

### 3.3 Sea clutter per variant (`[sea_clutter]`)

| Key | S1 `gaussian` | S2 `spiky` | S3 `weibull` | S4 `spiky_noisy` |
| :--- | :--- | :--- | :--- | :--- |
| `model` | `"compound_gaussian"` | `"compound_gaussian"` | `"amplitude"` | `"compound_gaussian"` |
| `texture`, `texture_shape` | absent (unit texture) | `"gamma"`, 0.5 | — | `"gamma"`, 0.5 |
| `law`, `law_shape` | — | — | `"weibull"`, 1.0 | — |
| `texture_scales` | absent (nothing to scale) | `"disturbance"` | `"disturbance"` (the nonlinearity's input) | `"clutter"` |
| `clutter_to_noise_db` | 30.0 | 30.0 | 30.0 | 30.0 |
| `bistatic_range_rate_mps` | −1.0 (radial −0.5 m/s, approaching: the wind-driven sea) | as S1 | as S1 | as S1 |
| `bistatic_range_rate_spread_mps` | 2.0 (radial 1.0 m/s, one standard deviation) | as S1 | as S1 | as S1 |
| `first_bistatic_range_m`, `n_range_bins` | 12 000.0, 256 | as S1 | as S1 | as S1 |

`texture_scales` says whether the texture scales clutter and noise or the clutter alone; D45 gives
both draws and why it has no default. A texture or law set without it is refused at load:
`SeaClutterSettings` raises `ValueError` naming the two values (our inference, as settings.py does
for paired keys).

The CNR is set, not derived, and each range bin and scan draws its own texture (§4.8 says why).

### 3.4 Processing (`[adaptive_detection]` and `[detection]`)

| Key | Value | Why |
| :--- | :--- | :--- |
| `[adaptive_detection] pfa` | 1e-3 | a radar-like rate that the window measures: 400 scans × 223 clean range bins × 8 Doppler bins = 713 600 tests, ≈ 714 expected false alarms. A clean range bin is neither the boat's nor one whose training holds it (33 of 256 are not clean): the boat in the training lowers its neighbours' statistics, by 10–14 % in the boat's Doppler bin in the prototype |
| `n_train`, `n_guard` | 32, 2 | n_train = 4 n_dim: training costs about 1 dB of SINR (§3.5) and Tyler's iteration stays short (D44) |
| `detectors` | `["amf", "kelly", "anmf_scm", "anmf_tyler"]` | the estimator after the underscore; CA-CFAR and the canceller always run. The NSCM is in the library and the unit tests (A22), not the stage: its ANMF's threshold depends on the covariance, so the stage has none to run it with |
| `tyler_tolerance`, `tyler_n_iterations` | 1e-6, 200 | §3.6.2; D44 |
| Thresholds | AMF, Kelly, SCM-ANMF: closed forms (§3.6.3); Tyler's ANMF: `anmf_threshold(pfa, ..., estimator="tyler")` | D43 |
| `[detection] pfa`, `n_train`, `n_guard`, `variant` | 1e-3; 16, 2, `"ca"` | both conventional chains: CA-CFAR with M = 32 reference bins, the adaptive detectors' support; range does not wrap (the opening's Edges line) |

Doppler hypotheses: the 8 shifted FFT bin centers, (k − 4) · 125 Hz for k = 0 … 7, as steering
vectors `p_m = exp(+j 2π f_d m T)`, m = 0 … 7, unnormalised (D42). The boat's is k = 2. The
canceller's output has 6 pulses, zero-padded to the same 8 bins (`doppler_fft(n_fft=8)`).

### 3.5 Derived budgets

Computed with `received_power_w`, `doppler_shift_hz`, `window`, `cfar_threshold_factor` and
`Radar`'s noise terms; quoted verbatim.

| Quantity | Value |
| :--- | ---: |
| λ; slant range bin c/(2 f_s); bistatic range bin | 30.5911 mm; 14.9896 m; 29.9792 m |
| Unambiguous bistatic range; bistatic rate span λ PRF; Doppler bin | 299 792.5 m; 30.591067 m/s; 125.0 Hz = 3.823883 m/s |
| Boat received power, 8 km | 1.151330e-14 W (−139.3880 dBW) |
| Noise k T₀ F B | 7.988795e-14 W |
| Boat SNR per pulse after compression, P_r B T / (k T₀ F B) | 14.411807 (**11.5872 dB**) |
| Over 8 pulses (the geometry stage's P_r T N / (k T₀ F)) | **20.6181 dB** |
| Clutter power per range bin (CNR 30 dB); SCR per pulse | 7.988795e-11 W; −18.4128 dB |
| Clutter mean Doppler; spread; boat's distance from it | +32.68928 Hz (0.2615 bins); 65.37856 Hz (0.5230 bins); 4.324 spreads |
| Speckle lag-1 coefficient; lag 7; eigenvalues of C | 0.899771 + 0.187450j (\|·\| 0.919089); \|·\| 0.016015; 4.777438 … 4.344839e-06 |
| Whitened gain `pᴴ M⁻¹ p` (noise only: 8); clutter costs | 1.694984; 6.7392 dB |
| **Optimum SINR**, Gaussian clutter, known covariance | **13.8788 dB** |
| Kelly / AMF Pd at Pfa 1e-3, Gaussian, n_train 32 (Robey eqs. (35)–(38), (44)) | 0.981462 / 0.982052 |
| Known-covariance matched filter Pd at the optimum SINR | 0.999624 |
| RMB mean SINR loss `(n_train + 2 − n_dim)/(n_train + 1)`, n_train 16 / 32 / 64 | 2.3045 / 1.0354 / 0.4949 dB |

The optimum SINR is the per-pulse SNR times the whitened gain.

Fixed processors steered at −250 Hz, CA-CFAR with M = 32 at Pfa 1e-3, Gaussian clutter (Pd by
Robey [3] eq. (36) with the factor over M and L = M = 32):

| Fixed processor | SINR | Below optimum | Pd |
| :--- | ---: | ---: | ---: |
| Rectangular Doppler bin (clutter-to-noise in the bin 20.9146 dB) | −0.3315 dB | 14.2104 dB | 0.013857 |
| Hann | −1.4767 dB | 15.3555 dB | 0.009460 |
| Chebyshev −45 dB (the repository's shallowest) | 3.4309 dB | 10.4480 dB | 0.061442 |
| Two-pulse canceller, then the FFT bin | 7.9552 dB | 5.9237 dB | 0.410299 |
| **Three-pulse canceller (`mti_filter(n_taps=3)`), then the FFT bin** | **11.0113 dB** | **2.8675 dB** | **0.876384** |

The canceller recovers most of the Doppler map's loss here because the clutter sits where it
expects, 0.26 bins from zero. The adaptive detector needs no prior on where the clutter sits: it
gains 2.87 dB over the canceller at the scene and 12.3 dB once the clutter moves to +125 Hz.
Nothing separates a boat that shares the clutter's Doppler (−125 Hz). Moving only the clutter's
mean Doppler (closed forms, Kelly and CA-CFAR Pd at Pfa 1e-3):

| Clutter mean | Optimum SINR (Kelly Pd) | Three-pulse canceller SINR (Pd) | Rectangular bin SINR (Pd) |
| :--- | :--- | :--- | :--- |
| 0 Hz | 10.561 dB (0.6378) | 7.432 dB (0.3380) | −1.581 dB (0.0092) |
| +32.689 Hz (the scene) | 13.879 dB (0.9815) | 11.011 dB (0.8764) | −0.332 dB (0.0139) |
| +62.5 Hz | 16.108 dB (0.9998) | 10.602 dB (0.8269) | 0.469 dB (0.0185) |
| +125 Hz | 18.734 dB (1.0000) | 6.387 dB (0.2221) | 1.610 dB (0.0287) |
| +187.5 Hz | 19.380 dB (1.0000) | 2.947 dB (0.0499) | 2.193 dB (0.0364) |
| −125 Hz (on the boat's side) | −7.427 dB (0.0020) | −9.534 dB (0.0018) | −10.855 dB (0.0016) |

The scene keeps the canceller's favourable case, so its comparison is the conservative one; the
sweep needs no Monte Carlo.

**S3's covariance.** The Weibull nonlinearity of shape 1 maps every correlation coefficient of
`M/(CNR + 1)` through `amplitude_correlation`: the lag-1 coefficient 0.918171 → 0.900442, the
smallest eigenvalue (noise units) 1.0043 → 2.0930, `pᴴ M⁻¹ p` 1.694984 → 0.317803, and the
optimum SINR 13.8788 → 6.6088 dB, 7.2701 dB lost. Kelly's Pd on a Gaussian disturbance of that
covariance is 0.1490, so S3's poor detections come mostly from this widened spectrum, not from
its threshold.

**False-alarm budgets.** Each entry below is measured on 80 000 independent training sets of 32
range bins with 8 primaries each (640 000 tests), steered at the boat's Doppler, with each detector
at its Gaussian-design threshold. Tyler's ANMF uses the exact white-Gaussian Monte Carlo threshold,
with eq. (20)'s result in brackets. Each cell is the false-alarm ratio ± the 95 % batch-means
half-width over 40 batches.

| Detector | S1 `gaussian`, 1e-2 / 1e-3 | S2 `spiky`, 1e-2 / 1e-3 | S3 `weibull`, 1e-2 / 1e-3 | S4 `spiky_noisy`, 1e-2 / 1e-3 |
| :--- | :--- | :--- | :--- | :--- |
| CA-CFAR, rectangular Doppler bin | 1.004 ± 0.022 / 0.942 ± 0.061 | **5.373** ± 0.068 / **27.355** ± 0.417 | **4.037** ± 0.039 / **16.870** ± 0.287 | **5.357** ± 0.059 / **27.177** ± 0.403 |
| AMF | 0.980 ± 0.024 / 0.991 ± 0.081 | **11.460** ± 0.077 / **67.181** ± 0.683 | **6.115** ± 0.064 / **26.805** ± 0.368 | **5.299** ± 0.039 / **23.481** ± 0.325 |
| Kelly | 0.977 ± 0.024 / 0.970 ± 0.075 | **7.144** ± 0.058 / **31.255** ± 0.430 | **3.795** ± 0.054 / **11.652** ± 0.244 | **2.872** ± 0.038 / **7.911** ± 0.226 |
| SCM-ANMF | 0.999 ± 0.028 / 1.042 ± 0.079 | **2.901** ± 0.044 / **4.558** ± 0.170 | 1.237 ± 0.030 / 0.906 ± 0.070 | **3.201** ± 0.047 / **6.756** ± 0.196 |
| NSCM-ANMF | 0.969 ± 0.030 / 0.988 ± 0.070 | 0.968 ± 0.027 / 0.953 ± 0.062 | 0.607 ± 0.019 / 0.214 ± 0.031 | 2.448 ± 0.044 / 6.916 ± 0.211 |
| **Tyler's ANMF** | 1.003 ± 0.029 / 1.038 ± 0.082 (0.967 / 0.972) | **1.002** ± 0.024 / **1.002** ± 0.077 (0.962 / 0.953) | 0.685 ± 0.022 / **0.294** ± 0.045 (0.652 / 0.278) | **1.786** ± 0.032 / **3.636** ± 0.181 (1.731 / 3.539) |

§2.3 reads each column. In S3, SCM-ANMF's 0.91× at 1e-3 is a coincidence of this law, shape and
bin (1.24× at 1e-2), and Tyler's 0.29× is one bin of a rate that moves with the bin (A30).

### 3.6 Mathematical contracts

Notation for every formula: `n_dim` is the vector length (here pulses), `n` the snapshots in a set,
`n_train` the training vectors, `L = n_train − n_dim + 1`. A snapshot set is `(..., n, n_dim)`,
snapshots first as today's `sample_covariance`; a covariance `(..., n_dim, n_dim)`. Each row says
whether leading axes broadcast; where it does not, the function takes one matrix. Every function
returns new arrays and mutates nothing. Errors are `ValueError` with the fix in the message, raised
as `msg = "…"` then `raise`.

#### 3.6.1 `clutter.py` (new, flat; ≈ 300 lines before spec 014's Ward model)

| Function | Contract |
| :--- | :--- |
| `texture_samples(shape, *, texture, texture_shape, rng) -> NDArray[float64]` | Unit-mean texture draws τ > 0. `texture` names the **texture** law, never the amplitude's: `"gamma"`: τ ~ Gamma(shape ν, scale 1/ν), ν > 0, the K distribution's texture (Delmas [9] eq. (81), there with half the scale); `"inverse_gamma"`: 1/τ ~ Gamma(shape λ, scale 1/(λ − 1)), λ > 1, complex Student-t with 2λ degrees of freedom ([9] eq. (77), there with another scale); `"lognormal"`: τ = exp(s Z − s²/2), s > 0; `"weibull"`: τ ~ Weibull(shape k, scale 1/Γ(1 + 1/k)), k > 0, a Weibull-distributed **texture**, whose amplitude is not Weibull. Out-of-range shape raises |
| `texture_moments(order, *, texture, texture_shape) -> NDArray[float64]` | E[τ^q] for real `order` q (any shape), closed form: gamma `Γ(ν + q)/(Γ(ν) ν^q)`; inverse gamma `(λ − 1)^q Γ(λ − q)/Γ(λ)` for q < λ, `inf` otherwise; log-normal `exp(q(q − 1)s²/2)`; Weibull `Γ(1 + q/k)/Γ(1 + 1/k)^q`. The amplitude moments follow, `E\|x\|^n = power_w^(n/2) Γ(1 + n/2) E[τ^(n/2)]`; the normalised intensity moment `E\|x\|⁴/(E\|x\|²)² = 2 E[τ²]` is the spikiness §6 checks (2 for Gaussian clutter) |
| `compound_gaussian_clutter(shape, *, power_w, texture=None, texture_shape=None, speckle_covariance=None, rng) -> NDArray[complex128]` | `x = sqrt(power_w · τ) · c`: the last axis of `shape` is the vector (n_dim); one τ per vector, drawn first, `shape[:-1]`; speckle `c ~ CN(0, C)`, drawn second as `A g` from `g` of i.i.d. CN(0, 1) (real then imaginary parts, as `thermal_noise`), `A Aᴴ = C`. Compound-Gaussian per Delmas [9] eq. (36). `texture=None` is the Gaussian case, τ = 1 and no texture draw (`texture_shape` must then be `None`). `power_w` is a scalar or an array broadcasting against `shape[:-1]` (014 passes one power per range bin). `speckle_covariance` `None` is white; otherwise Hermitian positive semidefinite, `(n_dim, n_dim)` or one per vector `(*shape[:-1], n_dim, n_dim)` (broadcast), with **mean diagonal 1** to 1e-9 relative, so `power_w` is the mean power per element; a covariance that is not raises, naming its mean diagonal. `A` is the eigenvector square root `U Λ^(1/2)` (negative eigenvalues above −1e-12 · max clipped to 0, below raise), so rank-deficient covariances (Ward's clutter, spec 014) are accepted. Cost: one `eigh` per matrix passed, with no search for repeats: a single matrix is factored once, a stack once per entry |
| `amplitude_clutter(shape, *, power_w, law, law_shape, correlation=None, rng) -> NDArray[complex128]` | Amplitude clutter (D41). Draws `g ~ CN(0, C_g)` along the last axis as above, `C_g = correlation`, one `(n_dim, n_dim)` matrix with **unit diagonal** (a correlation matrix: 1e-12 tolerance, else raise), and maps each sample through the phase-preserving memoryless nonlinearity `w = F⁻¹(1 − e^(−\|g\|²)) · g/\|g\|` [10]: the amplitude's probability-integral transform. `law="weibull"`: `\|w\| = b \|g\|^(2/k)`, `b = sqrt(power_w/Γ(1 + 2/k))`, so `\|w\|` ~ Weibull(k, b); `law="lognormal"`: `\|w\| = exp(μ − s Φ⁻¹(e^(−\|g\|²)))` (SciPy's `ndtri_exp`, exact for large `\|g\|²`), `μ = ln(power_w)/2 − s²`, so `ln\|w\|` ~ N(μ, s²). Phases stay uniform; `E\|w\|² = power_w` (scalar) |
| `amplitude_correlation(correlation, *, law, law_shape) -> NDArray[complex128]` | The output correlation coefficient `E[w₁ w₂*]/E\|w\|²` at input coefficient ρ (any shape, elementwise). For every phase-preserving map `w = h(\|g\|) g/\|g\|`: `ρ_out = ρ Σₙ βₙ \|ρ\|^(2n)`, `βₙ = aₙ²/((n + 1) E\|w\|²) ≥ 0`, `Σ βₙ = 1`, `aₙ = E[\|g\| h(\|g\|) Lₙ⁽¹⁾(\|g\|²)]` (generalised Laguerre polynomials; this spec's derivation, from the Hille–Hardy expansion of the bivariate Rayleigh density, checked by Monte Carlo in §6 A5). So **the phase of ρ is kept** (the clutter's mean Doppler survives), **\|ρ_out\| ≤ \|ρ\|**, strictly between 0 and 1 for every map but the identity (Weibull k = 2: then β₀ = 1), so the spectrum widens; and since every βₙ ≥ 0, `\|ρ_out\|` rises with `\|ρ\|`. Weibull, closed form: `ρ_out = ρ Γ(3/2 + 1/k)² ₂F₁(1/2 − 1/k, 1/2 − 1/k; 2; \|ρ\|²) / Γ(1 + 2/k)`, the shape of [10] eq. (12) (a Gauss hypergeometric in \|ρ\|², printed there before Euler's transformation; its constant is not legible in the paper's text layer, so this form is derived here). Log-normal: the series, `aₙ` by 200-node Gauss–Laguerre quadrature on the bounded functions `Lₙ⁽¹⁾(x) e^(−x/2)` (three-term recurrence), 150 terms |
| `gaussian_spectrum_covariance(n_pulses, *, doppler_hz, doppler_spread_hz, pulse_repetition_interval_s) -> NDArray[complex128]` | The speckle covariance of a Gaussian Doppler spectrum of mean `f_c` and standard deviation `σ_f`: `C[m, n] = exp(−2π² σ_f² ((m − n)T)²) · exp(+j 2π f_c (m − n) T)`, unit diagonal, Hermitian Toeplitz; the Fourier pair of the Gaussian spectrum, with the slow-time phase sign of `propagation_phase_rad` (a positive Doppler advances the phase) |

#### 3.6.2 `adaptive/covariance.py` (≈ 80 lines moved, ≈ 260 added: ≈ 340)

Symbols as in §3.6: `n_dim` the vector length, `n` the snapshots. Moved by refactor PR 1 and
**unchanged in behaviour**: `sample_covariance`, `spatial_smoothing`, `forward_backward_average`.
Spec 008 owns `exchange_permutation` and `toeplitz_average`'s scenario; the contracts are stated
here once, because the module is this spec's. Once 008's PR lands, the module imports nothing from
`array/`: `forward_backward_average` takes the exchange permutation, not the geometry, so `array/`
may import `adaptive/` and never the reverse (no package-level cycle).

| Function | Contract |
| :--- | :--- |
| `sample_covariance(snapshots)` | `R̂ = (1/n) Σ x xᴴ` over the snapshot axis, **no mean removal** (`np.cov` and pyRiemann center; this does not). Leading axes: `(..., n, n_dim) -> (..., n_dim, n_dim)` as `swapaxes(x, -1, -2) @ x.conj() / n`; for 2-D and 1-D input (one snapshot) the result is bit-identical to today's (§6 A7) |
| `normalised_sample_covariance(snapshots)` | `(n_dim/n) Σ x xᴴ/(xᴴx)`, the NSCM, leading axes; trace exactly `n_dim`; invariant to any positive scale of each snapshot; the first iterate of Tyler's map from the identity (Pascal et al. [7] draft eq. (7) with M = I). A zero snapshot raises |
| `tyler_covariance(snapshots, *, n_iterations=200, tolerance=1e-9)` | The fixed point of `M ← (n_dim/n) Σ x xᴴ/(xᴴ M⁻¹ x)` (Pascal et al. [7] draft eq. (7); Pascal & Ovarlez [6] eq. (15)), leading axes, renormalised to trace `n_dim` after every step, started from the NSCM. Batched: one loop, every batch member stepped together, stopping when every member's `‖M_{k+1} − M_k‖_F/‖M_k‖_F ≤ tolerance`. Raises when `n ≤ n_dim` ([7] Theorem III.1 assumes `n_dim < n`), on a zero snapshot, and when `n_iterations` pass with any member above `tolerance` (the message gives the worst change). The reachable tolerance grows with the conditioning (after 300 iterations the worst change is 5.0e-14 on the 30 dB scene, cond(M) 4.8e3, and 8.0e-12 at 60 dB, cond(M) 8.9e5), so 1e-12 raises at 60 dB. Quadratic forms through the inverse Cholesky factor, `‖L⁻¹x‖²`. Iterations to 1e-6 / 1e-9 / 1e-12 at n_dim 8, white Gaussian, worst of 2000 sets: 56 / 91 / 127 for n = 16, an outlier draw, 19 / 30 / 42 for n = 32, 13 / 20 / 27 for n = 64; the worst of 2000 varies with the draw (n = 16 at 1e-9: 70, 71, 72 and 91 over four seeds, typically 65–76), and the bound `n_iterations = 200` stays set by the outlier |
| `spatial_smoothing(covariance, n_subarray_elements)` | Unchanged, one matrix: `(1/K) Σ_k R[k:k+L, k:k+L]`, `K = n_rx − L + 1`; refuses L outside [1, n_rx] |
| `forward_backward_average(covariance, permutation)` | `½ (R + P R* Pᵀ)`, leading axes, `P` the exchange permutation as an index array (`a* = a[permutation]`), computed by the caller as spec 008's `exchange_permutation(geometry)`; entry `(i, j)` of the backward term is `R*[p[i], p[j]]`. For today's centered linear arrays the permutation is the reversal and the result is bit-identical to today's `½(R + J R* J)`. Raises if `permutation` is not a permutation of `range(n_dim)` that is its own inverse, or the shapes disagree. Refactor PR 1 moves today's `(covariance, geometry)` form, importing `is_centro_symmetric` inside the function (architecture-002's move table); the PR that adds `exchange_permutation` (spec 008's) changes the argument, and `array/doa.py` passes `exchange_permutation(geometry)` |
| `toeplitz_average(covariance)` | Each diagonal replaced by its mean, `T[i, j] = t_{i−j}`, `t_k = mean_i R[i+k, i]`, `t_{−k} = t_k*`, leading axes: Hermitian Toeplitz; a Toeplitz input is returned unchanged. **Not** positive semidefinite in general: the average of a positive definite matrix's diagonals can be indefinite (spec 008 finds it so on its coherent pair, and refuses it in `estimate_n_sources`). Meaningful for uniform linear sampling only (pulses, a ULA) |
| `whitening_matrix(covariance, *, method="cholesky", diagonal_loading_w=0.0)` | `W` with `W (R + δI) Wᴴ = I` and `Wᴴ W = (R + δI)⁻¹`, leading axes, `δ = diagonal_loading_w` (absolute, W). `"cholesky"`: `W = L⁻¹`, `R + δI = L Lᴴ`, lower triangular; `"eigen"`: `W = U Λ^(−1/2) Uᴴ`, Hermitian, the inverse square root of Robey [3] §III. Raises if `R + δI` is not positive definite (Cholesky failure, or an eigenvalue ≤ 0), with the advice to load it |
| `whiten(snapshots, covariance, *, method="cholesky", diagonal_loading_w=0.0)` | Each snapshot `x → W x`: `snapshots @ swapaxes(W, -1, -2)`, `(..., n, n_dim)`, leading axes. Whitened Gaussian snapshots have identity covariance |
| `orthogonal_projector(basis)` | One matrix: `P = I − Q Qᴴ`, `Q` an orthonormal basis of `basis`'s columns from a reduced QR, the projector onto their orthogonal complement. `basis` `(n_dim,)` is one column (013's `a_m`), `(n_dim, r)` r columns (014's `U_r`); `(n_dim, 0)` gives the identity. Hermitian, idempotent, `P basis = 0`, trace `n_dim − r`; equals `I − a aᴴ` for a unit vector. Raises if a column is (numerically) dependent on the others: `\|R_ii\| ≤ 1e-12 · max \|R_jj\|` |
| `dominant_subspace(covariance, n_components)` | One matrix: the eigenvectors of the `n_components` largest eigenvalues of a Hermitian covariance, `(n_dim, n_components)`, columns orthonormal and in descending eigenvalue order (`numpy.linalg.eigh`, reversed); `n_components = 0` returns `(n_dim, 0)`, which `orthogonal_projector` maps to the identity. The basis only: a caller that needs the eigenvalues (013's EMP rule, spec 008's MDL) takes `eigvalsh` itself. `orthogonal_projector(dominant_subspace(R, r))` is 014's eigencanceller. Raises if `n_components` is outside `[0, n_dim]` or the matrix is not Hermitian to 1e-10 relative |

#### 3.6.3 `adaptive/detectors.py` (new; ≈ 290 lines)

`primary` is `(..., n_dim)`; `covariance` a sample-normalised estimate `(..., n_dim, n_dim)`
broadcasting against `primary[..., :-1]` (D42); `steering` `(n_dim,)` or `(n_dim, n_steering)`,
the repository's column layout, which appends an `n_steering` axis to the result. Each statistic
whitens `primary` and `steering` by the Cholesky factor of `covariance` (a singular estimate
raises: train on more than `n_dim` vectors, or load it) and forms `q_sz = \|sᴴR̂⁻¹z\|²`,
`q_ss = sᴴR̂⁻¹s`, `q_zz = zᴴR̂⁻¹z`.

| Function | Contract |
| :--- | :--- |
| `amf_statistic(primary, covariance, steering)` | `q_sz / q_ss` (Robey [3] eq. (8)); dimensionless, ≥ 0; with the true covariance it is Exp(1) under H0 |
| `kelly_statistic(primary, covariance, steering, *, n_train)` | `q_sz / (q_ss (n_train + q_zz))`, in [0, 1): Kelly's GLRT [2] §III p. 117 in the parametrisation `η` of Robey [3] eq. (1), which with `M̂ = S/K` reads `\|sᴴM̂⁻¹z\|²/(sᴴM̂⁻¹s (1 + zᴴM̂⁻¹z/K)) > Kγ`; dividing by K gives this form with `η = γ`. `n_train` is required because the normalisation (D42) has divided it out of `R̂` |
| `anmf_statistic(primary, covariance, steering)` | `q_sz / (q_ss q_zz)`, in [0, 1], the squared cosine between whitened primary and steering: the ANMF, also called the adaptive coherence estimator (ACE) and the normalised AMF (Kraut et al. [4] eq. (43) and Table II for the subspace form; Liu et al. [5] eq. (6); Pascal & Ovarlez [6] eq. (22)). Invariant to any positive scale of `primary` and of `covariance` separately. A zero primary raises |
| `amf_probability_of_false_alarm(threshold, *, n_dim, n_train)` | With `λ = threshold/n_train` (D42's conversion): `(1 + λ)^(−L) ₂F₁(L, n_dim − 1; n_train + 1; λ/(1 + λ))`. This is Liu et al. [5] eq. (9), `₂F₁(L, L + 1; n_train + 1; −λ)`, after Pfaff's transformation, which keeps the argument in [0, 1) and the terms positive; both equal the integral of Robey [3] eq. (32) (§6 A15). `n_dim = 1` reduces to `(1 + λ)^(−L)` |
| `kelly_probability_of_false_alarm(threshold, *, n_dim, n_train)` | `(1 − threshold)^L`: Kelly [2] §V p. 123, `(1/ℓ₀)^L` with `ℓ₀ = 1/(1 − η)`; Robey [3] eq. (31) with `α = η/(1 − η)` |
| `anmf_probability_of_false_alarm(threshold, *, n_dim, n_train, estimator="sample")` | `(1 − t)^(n_dim − 1) ₂F₁(n_dim − 1, n_dim; n_train + 1; t)`: Liu et al. [5] eq. (14) and Pascal & Ovarlez [6] eq. (11), `(1 − t)^L ₂F₁(L, L + 1; n_train + 1; t)`, after Euler's transformation, which removes the cancellation between a vanishing power and a diverging series near t = 1. As `n_train → ∞` it becomes the known-covariance law `(1 − t)^(n_dim − 1)` ([6] eq. (5)): the second factor is the price of training. `estimator="tyler"` evaluates the same law at `n_train · n_dim/(n_dim + 1)`, Pascal & Ovarlez [6] eq. (20) (`a = N/σ₁ − m + 2`, `b = N/σ₁ + 2`, `σ₁ = (m + 1)/m` for Tyler's estimator, [6] §2.3), an asymptotic approximation (D43); the stable form holds for the non-integer count; it raises when `n_train ≤ n_dim`, where Tyler's estimate does not exist. The docstring states its measured accuracy (D43) |
| `amf_threshold`, `kelly_threshold` `(pfa, *, n_dim, n_train)`, `anmf_threshold(pfa, *, n_dim, n_train, estimator="sample") -> float` | The inverses, as `cfar_threshold_factor` is to `cfar_probability_of_false_alarm`: Kelly closed form `1 − pfa^(1/L)`; AMF and ANMF by `brentq` on `ln Pfa` (AMF in [1e-12, 1e6], ANMF in [1e-15, 1 − 1e-12]); round trip to 1e-14 relative. A `pfa` the bracket cannot reach raises, naming the Pfa at the bracket's ends |
| `monte_carlo_threshold(statistics, pfa, *, confidence=0.95) -> tuple[float, tuple[float, float]]` | From `N` statistics drawn under H0 (flattened), sorted `s₍₁₎ ≤ … ≤ s₍N₎`: the threshold `s₍N−m₎`, `m = ⌊pfa N⌋`, so `m` of the `N` exceed it; and the distribution-free interval `[s₍l₎, s₍u₎]` for the true (1 − pfa) quantile, `l` = `binom.ppf((1 − c)/2, N, 1 − pfa)`, `u` = `binom.ppf((1 + c)/2, N, 1 − pfa) + 1`, clipped to [1, N]: coverage at least `c`. Raises if `pfa N < 10`. The relative standard error of a measured Pfa is `sqrt((1 − Pfa)/(N Pfa))`, 3.16 % at N = 1e6, Pfa = 1e-3 |

Every domain error raises: a threshold outside [0, ∞) for AMF or [0, 1] for Kelly and ANMF,
`pfa` outside (0, 1), `n_dim < 1`, `n_train < n_dim`.

### 3.7 Output files (additions to `spec/data-001-formats.md`, the next minor schema version)

The core `geometry` stage writes `truth.csv` unchanged; `iq`, `rd`, `detect` and `track` are not
run (the snapshots are range-bin-level, D45). The `adaptive_detection` stage
(`verify/adaptive_detection.py`) adds three files to data-001's run-directory listing and its file
specifications (CSV and PNG only):

| File | Content |
| :--- | :--- |
| `adaptive_detection.csv` | Tidy, one row per detector per Doppler bin per scan: `scan`, `time_s`, `detector` (`cfar`, `mti`, `amf`, `kelly`, `anmf_scm`, `anmf_tyler`), `doppler_bin` (0–7, shifted, zero Doppler at 4), `<rate>` of the bin center (`dsp.doppler_bin_centres_mps`, halved monostatic as data-001's range-and-rate convention says), `threshold` (the statistic's, dimensionless; for `cfar` and `mti` the interior factor α of M = 32, the edge bins using `cfar_detect`'s own per-bin factors and counted like any other), `n_tests` (the clean range bins of §3.4), `n_false_alarms` (among them), `boat` (1 in the boat's Doppler bin), `detected` (0/1: the boat's range bin crosses in this Doppler bin), `statistic_boat` (the statistic at the boat's range bin; for `cfar` and `mti` the power over its cell average) |
| `sea_clutter.csv` | One row per scan: `scan`, `time_s`, `boat_range_bin`, `<range>` of the boat's range bin, `boat_snr_db` (per pulse, after compression), `disturbance_power_w` (mean over range bins and pulses), `intensity_moment` (`E\|d\|⁴/(E\|d\|²)²` over the scan), `power_max_over_mean` (the strongest range bin's power over the scan's mean: the spikes, in one number) |
| `adaptive_detection.png` | After the last scan: the window's false-alarm ratio by Doppler bin, one line per detector, log axis; beside it the disturbance amplitude histogram against its law's density (Rayleigh, K, Weibull; S4's has no closed form and is drawn alone) |

---

## 4. Core Decisions

### 4.1 D41 — Two kinds of non-Gaussian clutter, kept apart, each with what it guarantees

**Choice:** `compound_gaussian_clutter` for texture laws and `amplitude_clutter` for amplitude
laws, not one generator with a `law` keyword (our reading). **Why:** "Weibull clutter" names the
**amplitude** law in most radar writing but the **texture** law in the compound-Gaussian
literature, and the two give different amplitudes and guarantees; separate functions say which.

| | `compound_gaussian_clutter` (texture laws) | `amplitude_clutter` (amplitude laws) |
| :--- | :--- | :--- |
| Model | `sqrt(τ) · c`, one texture per vector, Gaussian speckle `c ~ CN(0, C)` (Delmas [9] eq. (36)) | memoryless nonlinearity on each sample of a correlated Gaussian vector [10] |
| Laws | texture `"gamma"` (K amplitude), `"inverse_gamma"` (complex Student-t), `"lognormal"`, `"weibull"` (texture), or `None` (Gaussian) | amplitude `"weibull"`, `"lognormal"` |
| Exact | the texture moments (`texture_moments`); `E[x xᴴ] = power_w · C`; every vector is compound-Gaussian for every law and shape; Tyler's ANMF has a texture-free false-alarm rate (D43) when nothing untextured is added | the marginal amplitude law; uniform phases; the output correlation, `amplitude_correlation` of the input's |
| Not | the amplitude is *not* Weibull or log-normal under those texture names | the vector is **not compound-Gaussian**: each sample carries its own "texture", so D43's proof does not apply and Tyler's ANMF has no false-alarm guarantee (S3 measures it); the covariance is not the input's (`\|ρ_out\| < \|ρ\|`), and the spectrum widens (S3's cost in §3.5) |

Is a single Weibull- or log-normal-amplitude sample compound-Gaussian? A complex compound-Gaussian
scalar's intensity `q = \|x\|²` has the density `∫ τ⁻¹ e^(−q/τ) dF(τ)` (Delmas [9] eq. (37) with
k = 1), a Laplace transform; by Bernstein's theorem a density is of that form exactly when it is
completely monotone in q (this step is the spec's derivation; no source for it was opened). The
Weibull intensity density `∝ q^(k/2 − 1) exp(−c q^(k/2))` is a product of completely monotone
factors for amplitude shape `k ≤ 2` and rises from zero for `k > 2`; the log-normal intensity
density tends to zero at q = 0, so it is never monotone. Hence a Weibull amplitude is a texture
mixture only for `k ≤ 2` and a log-normal amplitude never, and even where the scalar is, a vector
built sample by sample is not.

Amplitude clutter exists because practitioners fit those laws. It is the scene for "what a robust
detector does outside its model", not a second route to D43's guarantee.

### 4.2 D42 — Statistics take the sample covariance; the false-alarm functions convert

**Choice:** every estimator returns the sample-normalised scale, and every statistic takes it:

- `sample_covariance` divides by `n`; the scale-free NSCM and Tyler's estimate have trace `n_dim`;
- `amf_probability_of_false_alarm` divides the threshold by `n_train` inside;
- `kelly_statistic` takes `n_train`, because its normalisation `n_train + zᴴR̂⁻¹z` needs it;
- the ANMF is scale-free and converts nothing.

**What it beat:** the Wishart (Gram) form `S = Σ z zᴴ`, `n_train` times larger. Robey [3] defines
`M̂ = (1/K) Σ z zᴴ` (eq. (2)) but derives on `S` (eqs. (9)–(32)); Liu et al. [5] eq. (2) uses `S`.
**Why:** the sample form is what `sample_covariance` already returns, and one form everywhere
removes a trap: the Gram-form AMF threshold on the sample-form statistic, at a design Pfa of 1e-3
(n_dim 8, n_train 32), gives **Pfa 0.775471** (§6 A17). Steering vectors stay unnormalised (the
repository's convention); all three statistics are invariant to their scale.

### 4.3 D43 — Tyler's ANMF is exactly CFAR in texture and covariance; where its threshold comes from

**Choice:** the ANMF on Tyler's estimate, thresholded by Pascal & Ovarlez [6] eq. (20). **What it
beat:** the ANMF on the SCM (its rate moves with the texture) or the NSCM (with the covariance).
**Why:** its false-alarm rate is provably free of both, by a proof short enough to state in full.

Let every training vector and the primary be compound-Gaussian with the same speckle covariance
`M`, `x_i = sqrt(τ_i) A g_i`, `A Aᴴ = M`, `g_i` white Gaussian, under H0.

1. **Texture, training.** Tyler's map uses each `x_i` only through `x_i xᵢᴴ/(xᵢᴴ M⁻¹ xᵢ)`,
   unchanged when `x_i` is scaled (Pascal et al. [7] draft eq. (7): "f(M) does not depend on the
   texture"), and the trace normalisation fixes the overall scale. So `M̂(τ_i x_i) = M̂(x_i)`, for
   any textures at all, random or not (A9).
2. **Texture, primary.** The ANMF is homogeneous of degree 0 in the primary and in the estimate
   (Pascal & Ovarlez [6] eq. (22) and §3.2), so `τ₀` cancels.
3. **Covariance.** Tyler's estimate is affine-equivariant, `M̂(A g) = A M̂(g) Aᴴ` up to the trace
   scale (A9), and the ANMF with `(A z, A p, A M̂ Aᴴ)` equals the ANMF with
   `(z, p, M̂)`; with white `g` the law is unitarily invariant, so it does not depend on the
   steering vector either.
4. **Hence** the statistic's null distribution is that of white Gaussian data with the same
   `(n_dim, n_train)`, whatever the texture law, its shape, the speckle covariance or the steering
   vector. One Monte Carlo on white Gaussian data gives the exact threshold for every
   compound-Gaussian clutter, up to its own sampling interval.

What each detector keeps of the proof, and what its loss costs in S2 (§3.5):

- **AMF on the SCM**: step 3 only. The SCM keeps each training bin's power (no step 1) and AMF the
  primary's (no step 2): spiky bins under test cross, spiky training inflates the estimate, 67×.
- **Kelly on the SCM**: step 3, not 1, and 2 only where `q_zz` outweighs `n_train`: 31×.
- **SCM-ANMF**: steps 2 and 3, not 1: 4.6×.
- **NSCM-ANMF**: steps 1 and 2, not 3 (its ANMF changes by up to 0.146 under a fixed linear map,
  A19): texture-free, only approximately covariance-free (3.1× at the clutter's peak in S1, A22).
- **Tyler's ANMF**: all three, given one `A` for every vector, `x_i = sqrt(τ_i) A g_i`. Untextured
  receiver noise gives each range bin its own covariance shape and breaks step 3 (S4, §4.7);
  amplitude clutter is not of that form at all (S3, D41).

**The threshold.** No closed form for Tyler's ANMF is known. Three candidates, measured at
n_dim 8, n_train 32 on 1 280 000 white-Gaussian statistics:

| Threshold for Tyler's ANMF | Pfa 1e-2 | Pfa 1e-3 | False-alarm ratio, 1e-2, 1e-3 (S1; S2) |
| :--- | ---: | ---: | :--- |
| `monte_carlo_threshold` on white Gaussian data (exact by step 4) | 0.564378 [0.563106, 0.565556] | 0.703018 [0.700152, 0.705657] | 1.003, 1.038; 1.002, 1.002 |
| Pascal & Ovarlez [6] eq. (20): the sample-covariance law with `n_train → n_train · n_dim/(n_dim + 1)` | 0.567455 | 0.705355 | 0.967, 0.972; 0.962, 0.953 |
| The Gaussian finite-training closed form for the sample covariance ([6] eq. (11)) | 0.556195 | 0.695259 | 1.114, 1.225; 1.123, 1.178 |

The stage uses eq. (20), through `anmf_threshold(..., estimator="tyler")`: a closed form, and an
asymptotic result its authors give without proof ([6] §3.1). On white Gaussian data (A21) its Pfa
is 3–5 % below design at (n_dim, n_train) = (8, 32) and within about 5 % (0.948–1.003) wherever
`n_train = 4 n_dim` or more: (8, 32), (8, 64), (4, 16), (16, 64). Below that it is conservative:
0.812 / 0.780 of design at (8, 16), Pfa 1e-2 / 1e-3.

The Monte Carlo threshold is exact but needs a table per `(n_dim, n_train, pfa)` (our reading);
the tests hold it beside eq. (20). The unadjusted finite-training form runs Tyler's ANMF 11–23 %
above design at `n_train = 4 n_dim` and 33–52 % at `2 n_dim`; an independent run found the same
at `4 n_dim` (1.19, 1.33) and agreement at `8 n_dim`.

### 4.4 D44 — Batched estimators; one stopping rule; the moved functions keep their results

**Choice:** the estimators take leading batch axes (§3.6.2), as the stage forms 256 estimates a
scan; `sample_covariance` gains them with its 2-D and 1-D results bit-identical (A7).
`tyler_covariance` steps every member together and stops when the worst is within `tolerance`.
**What it beat:** per-member stopping (our reading). **Why:** one loop needs no per-member
bookkeeping, at the cost of a few extra iterations for the fast members.

The default `tolerance = 1e-9` is the tests'. The stage passes 1e-6, which flips no decision at
Pfa 1e-2 or 1e-3 in 204 800 tests over 100 S2 scans (§6 A9) and takes 19 iterations instead of 30
at n_train 32. Every iterate from the NSCM start is texture-free (step 1 of D43 holds at every
iteration), so the looser tolerance trades only covariance-equivariance, which converges with the
iteration. A member that has not converged raises rather than returning a half-iterated estimate,
saying that `n_train` close to `n_dim` is the usual cause (§3.6.2 gives the counts).

### 4.5 D45 — The scene is synthesised per range bin after compression; `texture_scales` says what the texture scales

1. **Range-bin level.** A compound-Gaussian texture describes a resolution cell. Synthesising raw
   samples and pulse-compressing them, the alternative, sums a hundred samples of different
   textures into each range bin and makes it Gaussian again. So the stage draws one complex sample
   per range bin per pulse, already compressed: the boat's power is `P_r · B T` (the radar
   equation times the compression gain), the disturbance's is set by `clutter_to_noise_db`
   against `k T₀ F B`, and range bins are independent (one sample per resolution cell, `f_s = B`).
   The boat lands whole in its nearest range bin, with the carrier phase `propagation_phase_rad`
   of its route, and no range straddle.
2. **What the texture scales.** The disturbance has covariance `M = CNR · C + I` in units of the
   noise power. With `texture_scales = "disturbance"` (S2, S3) the texture or the nonlinearity
   acts on that whole Gaussian vector:
   `compound_gaussian_clutter(..., power_w = (CNR + 1) k T₀ F B, speckle_covariance =
   M/(CNR + 1))`. This is the compound-Gaussian disturbance under which the detectors' theory is
   written and simulated (Pascal & Ovarlez [6] §5 draws K-distributed data with a Toeplitz `M`);
   it is a receiver's physics only when the clutter is far above the noise in every direction the
   steering vector sees. With `"clutter"` (S4) the texture scales the clutter alone (on `C`, power
   `CNR · k T₀ F B`) and untextured noise (`k T₀ F B`) is added: a receiver's physics, outside D43
   (§4.7). Required, not defaulted, because the two give different guarantees.

S1 is the physical Gaussian clutter-plus-noise exactly (a unit texture times `CN(0, M)` is `CN(0,
M)`); S1, S2 and S4 share one mean covariance and differ only in how the texture enters.

### 4.6 D58 — One generator of Gaussian and compound-Gaussian clutter for the package

**Choice:** `compound_gaussian_clutter` with `texture=None` is the package's Gaussian clutter
generator. **What it beat:** the `synthesise_clutter(covariance, n_range_bins, *, rng)` that spec
014 planned in `clutter.py`, drawing `CN(0, R)` per range bin from Ward's covariance. **Why:** the
one function already does that job: §3.6.1's contract takes one covariance per vector (014's
per-bin R3 covariances), rank-deficient ones (Ward's clutter alone), and the power in `power_w`
over a mean diagonal of 1, so 014 passes `R/mean(diag R)` and `mean(diag R)` per range bin. Spec
014 drops `synthesise_clutter` and calls this; the boundary (§4.9) gives 014 the Ward functions
only. One `eigh` per bin, `O(n_dim³)`, at 014's NM = 2048 is the caller's budget, not this one's.

### 4.7 Receiver noise without texture: what each detector does, and which to prefer

Over untextured receiver noise (S4) no detector holds its design rate: the noise breaks step 3 of
D43's proof, and lessons 2 and 3 below say which detector to prefer. Each range bin's covariance
shape, `τ CNR C + I`, changes with τ wherever an eigenvalue of `τ CNR C` is near the noise. The Gaussian Doppler spectrum of §3.3 has eigenvalues from 4.78 down
to 4.3e-6, so some always are, and the boat's Doppler, in the spectrum's skirt, is exactly where
they live.

False-alarm ratios at Pfa 1e-3 and the design thresholds (iid trials, gamma texture of shape 0.5
on the clutter only, the scene's spectrum, the boat's steering, 320 000 tests per CNR; eq. (20)
for Tyler's ANMF, its Monte Carlo threshold in the 60 dB row; S2's column of §3.5 is the theorem's
case beside them):

| CNR | CA-CFAR | AMF | Kelly | SCM-ANMF | Tyler's ANMF | Note |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| 0 dB | 1.328 | 1.678 | **1.084** | 1.909 | 1.494 | |
| 10 dB | 10.669 | 3.719 | **1.197** | 4.253 | 2.597 | |
| 20 dB | 24.166 | 10.741 | **2.947** | 6.325 | 3.459 | |
| 30 dB (S4) | 26.794 | 23.550 | 8.097 | 6.962 | **3.587** | |
| 40 dB | 26.794 | 34.628 | 12.887 | 8.588 | **2.759** | open: CA-CFAR repeats the 30 dB cell to the last digit; to be re-run |
| 50 dB | 27.297 | 46.394 | 18.666 | 8.303 | **2.559** | |
| 60 dB | — | 57.269 | — | 15.222 | **2.009** | |

Pd with every detector held to the **same measured** Pfa 1e-3, each threshold set from its own H0
statistics in that clutter (20 000 H1 trials, SNR per pulse 12 dB):

| CNR | CA-CFAR | AMF | Kelly | SCM-ANMF | Tyler's ANMF |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 10 dB | 0.9993 | 1.0000 | 1.0000 | 0.9730 | 0.9536 |
| 20 dB | 0.0301 | 0.9989 | 0.9980 | 0.8899 | 0.8266 |
| 30 dB (S4) | 0.0013 | 0.3846 | **0.9041** | 0.6585 | 0.5985 |
| 40 dB | 0.0013 | 0.0079 | 0.0847 | 0.3023 | **0.3338** |

What a reader applying these detectors to clutter over receiver noise takes away (each asserted
in §6: A23, A26 and A32):

1. **Tyler's guarantee is not reached at any CNR measured here.** Its ratio at the design
   threshold stays between 1.5× and 3.6× from 0 to 50 dB; at 60 dB, at its Monte Carlo threshold,
   it is 2.0×. More clutter only moves where the spectrum's tail meets the noise. The exact
   guarantee needs the noise to share the texture, or to be negligible in every direction the
   steering vector sees.
2. **At the design threshold (no calibration), prefer Kelly below about 20 dB CNR and Tyler's ANMF
   above it.** Kelly's ratio is within 1.2× up to 10 dB, and the two are close at 20 dB. From
   30 to 50 dB Tyler's is the smallest, 1.9 to 3.2 times below the next, SCM-ANMF. At 60 dB, with
   Tyler at its Monte Carlo threshold and SCM-ANMF at design, the gap is 7.6 times.
3. **With a threshold calibrated on the clutter itself**, from a clutter map or recorded clutter,
   AMF and Kelly detect most up to 20 dB: both 1.0000 at 10 dB, AMF 0.9989 against Kelly's 0.9980
   at 20 dB. Kelly detects most at 30 dB, and Tyler's ANMF from 40 dB. In S2, where Tyler's
   threshold needs no calibration, it still beats the calibrated others at low SNR: 0.68 against
   Kelly's 0.25 and AMF's 0.02 at 9 dB. Between 12 and 15 dB Kelly, at its raised threshold,
   catches up and passes it. In S4 Kelly detects more at every SNR (A26).
4. **A similar split runs across Doppler bins within one scene.** In S4's stage (A32, 400 scans)
   Kelly holds its rate in bins 0 and 1, at −500 and −375 Hz (1.05×, 1.08×). It runs 23–25× in
   the clutter's own bins 3 to 5. Tyler's ANMF runs 2.5–2.6× in bins 3 to 5 and 12× in bins 0 and 1.
   The split is not a simple function of the distance from the clutter (bin 6, +250 Hz: Tyler
   1.03×, Kelly 17×). At design thresholds, choose the detector per Doppler bin from measured
   rates, which the stage records.
5. **A milder texture helps, partly.** Shape 2 at 30 dB (640 000 tests), Pfa 1e-2 / 1e-3: Tyler
   1.140 / 1.373, AMF 2.162 / 5.058, CA-CFAR 2.969 / 9.395.

### 4.8 Deliberately not built

| Not built | Why |
| :--- | :--- |
| A texture correlated in range or time (a memoryless transform of a correlated gamma process) | Each range bin and scan draws its own texture; correlated texture changes no false-alarm result of D43, only the training's effective support. A later scenario on clutter maps can add it |
| Sea reflectivity σ⁰ against grazing angle and sea state (GIT, NRL models) | The CNR is set (§3.3). The scenario is about detection given the clutter, not about predicting its level |
| M-estimators other than Tyler (Huber, Student-t ML), shrinkage or regularised Tyler for `n_train < n_dim` | Tyler is the distribution-free one with the exact property of D43; the others need a tuning parameter, and RobustSP's code that implements them is non-commercial |
| A Tyler estimator that models the noise floor (clutter plus known noise) | §4.7's open problem; no source with a convergence result was opened |
| A clutter-map threshold calibration in the stage | §4.7 lesson 3 measures what it buys; building one is a tracker-side scenario |
| Pre-distorting `amplitude_clutter`'s input so the output has a requested correlation | Inverting `amplitude_correlation` lag by lag gives input coefficients whose matrix need not be positive semidefinite, and then no input exists; the function documents the forward map instead |
| Public detection-probability functions for the adaptive detectors (Robey's eqs. (35)–(38), (44); Kelly's Pd) | Test oracles only, written in `tests/test_detectors.py`. The Swerling and CA-CFAR curves are `swerling.py`'s, created by 009's PR to spec 017's contract |
| The optimum K-clutter detector with a known texture law (the GLRT-LQ family) | Needs the texture law at run time; the robust detectors are the point |

### 4.9 Workstream boundary

This scenario claims:

```
config/scenario_007_sea_clutter_{gaussian,spiky,weibull,spiky_noisy}.toml   (with [verify])
spec/scenario-007-sea-clutter-adaptive-detection.md (deleted by the implementing PR)
a row in the Scenarios table of docs/README.md
src/radar_forge/clutter.py                      (new: the six functions of §3.6.1)
src/radar_forge/adaptive/covariance.py          (widened: batch axes and §3.6.2's seven new functions)
src/radar_forge/adaptive/detectors.py           (new: §3.6.3)
src/radar_forge/settings.py, scenario.py        ([sea_clutter], [adaptive_detection])
src/radar_forge/verify/adaptive_detection.py    (new: the "adaptive_detection" stage), verify/__init__.py
src/radar_forge/figures.py                      (render_false_alarm_ratio: §3.7's figure)
scripts/regen_golden.py                         (FAST_SCANS = 1 for the four configs)
tests/data/golden/fingerprints.csv              (four rows, and a column for each new recorded value)
spec/data-001-formats.md                        (§3.7's additions, the next minor schema version)
tests/test_clutter.py, tests/test_covariance.py, tests/test_detectors.py
```

Consumed, never edited: `detection.py` (`cfar_detect`, `cfar_threshold_factor`), `dsp.py`
(`doppler_fft`, `mti_filter`, `doppler_bin_centres_mps`), `propagation/free_space.py`
(`received_power_w`, `doppler_shift_hz`, `propagation_phase_rad`), `radar.py`, and the core
`geometry` stage. Refactor PR 1's moves and the change of `forward_backward_average`'s argument
are architecture-002's (§2, §3). Spec 014 adds its Ward functions to `clutter.py` and Ward tests
to `tests/test_clutter.py`. If 008 lands first, it writes `toeplitz_average` to §3.6.2's contract.

`clutter.py` holds clutter *models*; `adaptive/covariance.py` every covariance *estimate* and its
algebra; `adaptive/detectors.py` is named not to collide with the top-level `detection.py`; the
stage file is named for its stage, as 013's `verify/nulling.py` and 014's `verify/stap.py` are.

### 4.10 Answers for the implementer

- **Draws.** Each scan takes `np.random.default_rng([seed, 14, scan])`: S1 and S2 make one
  `compound_gaussian_clutter` call (texture, then speckle); S3 one `amplitude_clutter` call with
  `correlation = M/(CNR + 1)` and `power_w = (CNR + 1) k T₀ F B`; S4 the textured clutter call on
  `C`, then a second call with `texture=None` for the noise; the boat adds no draw. The prototype
  drew all scans from one generator per variant, so the bounds of §6 are statistical, not tied
  to a stream.
- **A19's map.** `A` is the Cholesky factor of `1000 C + I` (the scene's S1 covariance), applied
  to 500 white training sets of 32 × 8 and their primaries, steered at −250 Hz; the bound depends
  only on `A` being far from a multiple of the identity (A19 gives the NSCM's fresh-seed values;
  Tyler's were 1.9e-13 and 1.5e-13).

---

## 5. Build Sequence

Each step's unit tests land with it; the slow Monte Carlo and the `[verify]` tables come last.

| Step | Module | Lines after | What it adds |
| :--- | :--- | ---: | :--- |
| 1 | `clutter.py` *(new)* | | `texture_samples`, `texture_moments`, `gaussian_spectrum_covariance`, then `compound_gaussian_clutter` (`texture=None` first: the Gaussian case) |
| 2 | `clutter.py` | ≈ 300 | `amplitude_clutter`, `amplitude_correlation` (D41). One function per row of §3.6.1, each exposing its intermediate (the texture draws are a public function; the correlation map is one). Spec 014 adds ≈ 190 (Ward) and drops its `synthesise_clutter` (D58): ≈ 490 |
| 3 | `adaptive/covariance.py` *(widen)* | ≈ 340 | Batch axes; `normalised_sample_covariance`, `tyler_covariance`, `whitening_matrix`, `whiten`, `orthogonal_projector`, `dominant_subspace`, `toeplitz_average` (D44) |
| 4 | `adaptive/detectors.py` *(new)* | ≈ 290 | The three statistics, their Pfa laws in their stable forms and their thresholds (closed forms first, `brentq` brackets fixed), `monte_carlo_threshold`, then `estimator="tyler"` (D42, D43) |
| 5 | `settings.py`, `scenario.py` *(widen)* | ≈ 490, ≈ 620 | `[sea_clutter]` (with `texture_scales`) and `[adaptive_detection]`: two frozen dataclasses (`SeaClutterSettings`, `AdaptiveDetectionSettings`, ≈ 65 lines with their checks, `texture_scales` required with a texture or law) and their two optional tables in the loader (≈ 15), on 427 and 607 lines today. Each spec counts these shared files alone; architecture-002's ledger sums them, and its PR 4 splits them before either passes 800 |
| 6 | `verify/adaptive_detection.py` *(new)*; `figures.py` *(widen)* | ≈ 400; ≈ 510 | The stage: synthesis per §4.5, the two conventional chains and the adaptive one, the checks of §6, the files of §3.7; the figure; the four TOMLs. `figures.py` is at 467; one figure function takes it past R10's 500-line warning, not its 800 limit |
| 7 | tests | — | `test_clutter.py` ≈ 250, `test_covariance.py` ≈ 300 (the moved tests plus these), `test_detectors.py` ≈ 380 |

Cost in CPU time: 0.07–0.10 s a scan (256 Tyler estimates dominate), about 1 min for a 400-scan
variant; the fast suite's one scan per config (`FAST_SCANS`) well under 1 s for the four; the
slow tier's A18–A26 about 15 min.

---

## 6. Acceptance Criteria

Unit criteria live in `tests/test_clutter.py` (A1–A6), `tests/test_covariance.py` (A7–A14) and
`tests/test_detectors.py` (A15–A26). End-to-end ones are the `[verify]` tables of
`config/scenario_007_sea_clutter_*.toml` (A27–A32), checked by the `adaptive_detection` stage and
run by `tests/test_scenarios.py`. The stage registers flat keys in the stepper's style, one per
detector and quantity, each `[low, high]` with `inf` allowed: `<detector>_false_alarm_ratio`,
`<detector>_false_alarm_ratio_spread` (largest Doppler bin's ratio over the smallest) and
`<detector>_boat_detection_fraction` for `cfar`, `mti`, `amf`, `kelly`, `anmf_scm`, `anmf_tyler`,
plus `intensity_moment_tolerance` and `disturbance_power_tolerance_db`.

**Every check of A28–A32 is judged only on runs of 100 scans or more**, as scenario 006's DOA
statistics are judged from 50; a one-scan fast run records them and judges A27 alone. One scan is
too few: over 2000 single scans each, one scan's disturbance power misses 0.1 dB in 56.9, 83.5,
80.2 and 83.3 % of S1–S4 scans, and its intensity moment misses 10 % in 0.6, 59.0, 53.7 and
60.1 %.

Monte Carlo criteria use fixed seeds, state their trials and interval, are marked `slow`, and assert
against a band several standard errors wide. `readability/test.md` asks both: "Give a Monte Carlo
statistic a confidence interval" and "Never loosen a tolerance or change a seed to pass". Every
number below is the prototype's, quoted verbatim; "se" is a standard error, "hw" a 95 % half-width.

| # | Criterion | Bound | Measured (prototype) | Why this tolerance | Where |
| :--- | :--- | :--- | :--- | :--- | :--- |
| A1 | `texture_moments(1)` is 1 for every law; E[τ²] closed forms: gamma ν = 0.5, 2 → 3, 1.5; inverse gamma λ = 5 → 4/3; log-normal s = 0.5 → 1.284025; Weibull k = 1.5 → 1.460998; inverse gamma at `order ≥ λ` is `inf`; shapes out of range raise | `rtol = 1e-10` against quadrature of the texture density (SciPy `gamma`, `invgamma`, `lognorm`, `weibull_min`), orders 0.5, 1, 2 | worst 8.9e-16; `inf` at order 5 for λ = 5 | closed forms, independent evaluation | `test_clutter.py` |
| A2 | `texture_samples`, 2 000 000 draws each law: E τ^0.5, E τ, E τ² | within 4 se of A1's values | worst 1.9 se (gamma ν = 2, E τ²: 1.496931 vs 1.5, se 1.6e-3) | 4 se: a 6e-5 two-sided chance per moment; seeded | `test_clutter.py`, slow |
| A3 | `compound_gaussian_clutter`, gamma ν = 0.5, §3.3's C, 200 000 vectors: mean power, intensity moment `2 E τ² = 6`, `max\|SCM/power − C\|`; `texture=None` equals `sqrt(power_w) · A g` drawn from the same generator; one covariance per vector (coloured, white, rank one) recovered; a per-vector `power_w`; mean diagonal 2 raises | 4 se; 0.03 on the covariance; `array_equal` | power 2.00115 (se 0.00951); moment 5.9870 (se 0.0519); 0.0062; True; 0.0058, 0.0064, 0.0060 | se from 50 batches of whole vectors (a vector shares its texture) | `test_clutter.py`, slow |
| A4 | `amplitude_clutter` marginal law, 200 000 amplitudes: Kolmogorov–Smirnov against Weibull (k = 0.8, 1.5) and log-normal (s = 0.6, 1.0); mean power | KS ≤ 0.00436 (the 0.1 % critical value 1.95/√N); power within 4 se | KS 0.00086, 0.00098, 0.00145, 0.00120 | the exact marginal is the method's one promise (D41) | `test_clutter.py`, slow |
| A5 | `amplitude_correlation`: Weibull closed form equals the Laguerre series at \|ρ\| ≤ 0.9; `Σ βₙ = 1`; k = 2 is the identity; the phase of ρ is kept; `\|ρ_out\| ≤ \|ρ\|` on a grid; against 1 000 000 Monte Carlo pairs at \|ρ\| = 0.9, arg ρ = 0.7 | 1e-6; 1e-6; exact; 1e-12; exact; within 4 se | 1.28e-8 (k 0.8), 2.81e-7 (k 1.5); 1 − 2.8e-10, 1 − 7.1e-8; 0.0; True; True. \|ρ_out\| at \|ρ\| = 0.3 / 0.6 / 0.9: k 0.8: 0.23943 / 0.514499 / 0.861662; k 1.5: 0.29554 / 0.593423 / 0.896731; s 0.6: 0.29131 / 0.587441 / 0.893876; s 1.0: 0.220616 / 0.486402 / 0.847937. MC: 0.10, 0.17, 0.33, 0.19 se (se 2.8e-3, 1.3e-3, 1.6e-3, 5.3e-3) | a derived closed form against an independent series and sampling | `test_clutter.py` (MC slow) |
| A6 | `gaussian_spectrum_covariance` at §3.3's parameters: lag-1 coefficient, lag-7 magnitude, Hermitian Toeplitz with unit diagonal; eigenvalues | `rtol = 1e-12` | 0.899771 + 0.187450j; 0.016015; eigenvalues 4.777438 … 4.344839e-06 | closed form | `test_clutter.py` |
| A7 | `sample_covariance`: a batch equals its matrices one by one; 2-D and 1-D input bit-identical to the function refactor PR 1 moved; a non-zero-mean input is not centered | `array_equal` | True, True | D44: the moved behaviour does not change | `test_covariance.py` |
| A8 | `normalised_sample_covariance`: trace `n_dim`; invariant to per-snapshot scaling; a zero snapshot raises | 1e-12 | 1.8e-15; 6.7e-16 | exact algebra | `test_covariance.py` |
| A9 | `tyler_covariance` on white data and the 30 dB scene: trace `n_dim`; texture invariance (gamma shape 0.1 textures); affine equivariance at tolerance 1e-13 (`A` the Cholesky factor of `1000 C + I`); iterations to 1e-9 for 2000 white Gaussian sets; raises for `n ≤ n_dim`, a zero snapshot and `n_iterations = 2`. **Slow part:** the stage's tolerance 1e-6 against 1e-12 on 100 S2 scans | 1e-12; 1e-12; 1e-10 relative; ≤ 40 (n 32), ≤ 120 (n 16); —; no decision flips at 1e-2 or 1e-3; statistic change ≤ 1e-4 | 3.6e-15; 6.7e-16; 9.2e-14; 30, 91 (the worst of 2000 varies by draw); 0 and 0 flips, 2.407e-6 | D43 steps 1 and 3 are identities; iteration counts bound the cost | `test_covariance.py` (100-scan part slow) |
| A10 | `whitening_matrix`: `W (R + δI) Wᴴ = I`, `Wᴴ W = (R + δI)⁻¹`, both methods; `"eigen"` Hermitian; a singular R raises | 1e-12 | Cholesky 3.3e-16, 4.5e-16; eigen 1.3e-15, 1.3e-15; True | linear algebra | `test_covariance.py` |
| A11 | `orthogonal_projector` of 3 random columns of length 8: `P B = 0`, idempotent, Hermitian, trace 5; a unit vector gives `I − a aᴴ` (013's use); an empty basis gives `I`; dependent columns raise | 1e-12 | 7.4e-16; 1.1e-16; 5.7e-17; 5.000000000000; 2.8e-17 | linear algebra | `test_covariance.py` |
| A12 | `dominant_subspace` of the scene's covariance at CNR 20 dB: orthonormal columns in descending order; `orthogonal_projector(dominant_subspace(R, r))` leaves exactly the `n_dim − r` smallest eigenvalues (014's eigencanceller); `r = 0` gives `(8, 0)` | 1e-10 relative | eigenvalues 478.7416, 233.1438, 73.4765, 16.1974, 3.2063, 1.2199, 1.0139, 1.0004; after projecting out r = 2 and 4: 6.4e-15, 7.8e-15; columns orthonormal to 6.7e-16 | linear algebra | `test_covariance.py` |
| A13 | `toeplitz_average`: Hermitian Toeplitz; a Toeplitz input unchanged | 1e-15 | 1.2e-16 | exact | `test_covariance.py` |
| A14 | `forward_backward_average` with the reversal permutation equals today's `½(R + J R* J)`; a non-involution permutation raises; `spatial_smoothing`'s tests move unchanged | `array_equal` | True | D44 | `test_covariance.py` |
| A15 | Pfa laws against quadrature (Robey [3] eq. (32), Liu et al. [5] eqs. (7)–(8)) at (n_dim, n_train) = (8, 32), (10, 20), (8, 16), (1, 8); the stable forms against the printed ones; AMF at t = 8.0 and ANMF at t = 0.5 for (8, 32) | `rtol = 1e-12` | worst 1.1e-15; worst 6.2e-15; 1.203161595772978e-02, 2.033888068098118e-02 | hypergeometric identities | `test_detectors.py` |
| A16 | Thresholds at (8, 32), Pfa 1e-2 / 1e-3 / 1e-4: AMF 8.372976305 / 13.301052778 / 18.795039864; Kelly 0.168236229 / 0.241422425 / 0.308169029; ANMF 0.556194883 / 0.695259181 / 0.788035701; Tyler eq. (20) 0.567455 / 0.705355 (1e-2 / 1e-3). Round trips. The published-curve dimensions of Kelly [2] Figs. 1–4 at Pfa 1e-6, (N, K) = (10, 20), (10, 50), (20, 40), (20, 100): Kelly 0.715196, 0.286065, 0.482053, 0.156809; AMF 109.602923, 25.057570, 79.597902, 23.275852; ANMF 0.898658, 0.822239, 0.707597, 0.574700 | 1e-9 absolute; round trip `rtol = 1e-14` | as stated; round trip worst 7.8e-15 | `brentq` to 1e-15 | `test_detectors.py` |
| A17 | **The normalisation trap** (D42): the Gram-form AMF threshold 13.301052778/32 on the sample-form statistic | Pfa = 0.775471 ± 1e-6 | 0.775471 | the factor `n_train` that D42 removes | `test_detectors.py` |
| A18 | **S1, everything holds**: iid trials of §3.5's table, 640 000 tests per entry, all six detectors | within [0.9, 1.1] at 1e-2 and [0.75, 1.25] at 1e-3 | §3.5, S1 column: 0.969–1.004 and 0.942–1.042 | about 4 hw at 1e-2 (hw ≤ 0.030) and 3 hw at 1e-3 (hw ≤ 0.091) | `test_detectors.py`, slow |
| A19 | **D43 as an identity**: Tyler's ANMF on `(c_i A x_i)` equals it on `(x_i)` for any positive `c_i` and §4.10's `A` (with the steering mapped by `A`); the NSCM's ANMF does not | ≤ 1e-10; NSCM ≥ 0.05 | 3.0e-13; NSCM 0.146 (one draw; 0.237 on a fresh seed, 0.162 with the Hermitian square root) | the proof's steps, deterministic | `test_detectors.py` |
| A20 | **S2, the baselines fail, Tyler holds**: §3.5's S2 column | CA-CFAR ≥ 3 / 10; AMF ≥ 5 / 20; Kelly ≥ 3 / 10; SCM-ANMF ≥ 2 / 3 (1e-2 / 1e-3); Tyler at the Monte Carlo threshold within [0.9, 1.1] / [0.75, 1.25]; at eq. (20) within [0.85, 1.05] / [0.7, 1.15] | 5.373 / 27.355; 11.460 / 67.181; 7.144 / 31.255; 2.901 / 4.558; 1.002 / 1.002; 0.962 / 0.953 | failures by more than 30 hw; holds within 4 hw | `test_detectors.py`, slow |
| A21 | Tyler's thresholds on white Gaussian data: eq. (20)'s threshold within 0.006 of the Monte Carlo one (1 280 000 statistics) and its Pfa there; the same at the other dimensions (640 000 each), as a stated limit at (8, 16); the unadjusted finite-training form's Pfa | eq. (20) − Monte Carlo in [0, 0.006]; eq. (20)'s Pfa within [0.9, 1.05] at 1e-2 and [0.8, 1.2] at 1e-3 at (8, 32), (8, 64), (4, 16), (16, 64); at (8, 16) ≤ 0.9 at 1e-2 (conservative); unadjusted ≥ 1.05 at (8, 32), 1e-2 | 0.003077, 0.002337 (Monte Carlo 0.564378 [0.563106, 0.565556], 0.703018 [0.700152, 0.705657]); 0.957, 0.948 at (8, 32); 0.975 / 0.977, 0.953 / 0.970, 0.986 / 1.003; 0.812 / 0.780; 1.114 (S1) | the threshold gap is deterministic up to the Monte Carlo interval; every Pfa sits at least 1.8 hw (3.6 sd) inside its band (hw 0.022–0.031 at 1e-2, 0.06–0.094 at 1e-3) | `test_detectors.py`, slow |
| A22 | **The NSCM is texture-free, not covariance-free**: NSCM-ANMF at its white-Gaussian threshold in S1, steered at 0 Hz (the clutter's peak) and at −250 Hz; Tyler beside it | NSCM at 0 Hz ≥ 1.5 (1e-2) and ≥ 2.0 (1e-3); NSCM at −250 Hz and Tyler at both within [0.85, 1.15] / [0.7, 1.3] | 320 000 tests each: NSCM 0 Hz 2.160 ± 0.058 / 3.091 ± 0.194; −250 Hz 0.971 ± 0.037 / 1.022 ± 0.103. Tyler 0 Hz 1.039 ± 0.035 / 0.972 ± 0.113; −250 Hz 1.003 ± 0.036 / 1.062 ± 0.118 | D43 step 3 | `test_detectors.py`, slow |
| A23 | **K over receiver noise** (§4.7): texture on the clutter only, 320 000 tests per CNR, design thresholds (eq. (20) for Tyler). At 30 dB: Tyler's ratio and the others'; the regime: Kelly's ratio at 0 and 10 dB, Tyler's at 40 and 50 dB | at 30 dB: Tyler ≥ 2.5 at 1e-3, AMF and CA-CFAR ≥ 3 × Tyler's; Kelly ≤ 1.6 at 0 and 10 dB (1e-3); Tyler ≤ Kelly / 3 at 40 and 50 dB | 30 dB: Tyler 1.758 ± 0.046 / 3.587 ± 0.238, AMF 5.261 / 23.550, CA-CFAR 5.304 / 26.794, Kelly 2.866 / 8.097; Kelly 1.084 ± 0.109, 1.197 ± 0.151; Tyler 2.759 / 2.559 against Kelly 12.887 / 18.666 | a stated limit and the regime boundary, each at least 2 hw (4 sd) from its bound | `test_detectors.py`, slow |
| A24 | **S3, no guarantee**: §3.5's S3 column | Tyler ≤ 0.8 at 1e-2 and ≤ 0.5 at 1e-3; CA-CFAR, AMF, Kelly ≥ 3 / 10 | Tyler 0.685 ± 0.022 / 0.294 ± 0.045; CA 4.037 / 16.870, AMF 6.115 / 26.805, Kelly 3.795 / 11.652 | D41: outside the model the rate moves either way | `test_detectors.py`, slow |
| A25 | `monte_carlo_threshold`: coverage of its 95 % interval for the Exp(1) quantile `−ln pfa`, 1000 repeats of 20 000 (Pfa 1e-2) and 200 000 (1e-3) statistics; refuses `pfa · N < 10` | coverage ≥ 0.929 (0.95 less 3 binomial sd) | 0.966, 0.960 | distribution-free interval; seeded | `test_detectors.py`, slow |
| A26 | **Detection at a fixed false-alarm rate** (20 000 H1 trials per SNR, the boat's steering, non-fluctuating, random phase). S1 at the design thresholds against Robey's closed forms at 9 dB per pulse (SINR_opt 11.292 dB). S2 and S4 with every detector at its own Monte Carlo threshold *in that clutter* (the same measured Pfa 1e-3) | S1 within 4 se (se ≤ 0.0035); S2 at 9 dB: Tyler − Kelly ≥ 0.3, Tyler − AMF ≥ 0.6; S4 at 12 dB: Kelly − Tyler ≥ 0.2 | S1: Kelly 0.7574 vs 0.7532; AMF 0.7411 vs 0.7406; CA-CFAR 0.0071 vs 0.0062; Tyler 0.4552 (no closed form). S2 at 9 / 12 / 15 dB: Tyler 0.6791 / 0.8186 / 0.9236; Kelly 0.2485 / 0.7092 / 0.9425; AMF 0.0173 / 0.1072 / 0.5260; SCM-ANMF 0.6123 / 0.7581 / 0.8789; CA-CFAR 0.0009 / 0.0014 / 0.0019. **S4** at 9 / 12 / 15 dB: Tyler 0.4102 / 0.5985 / 0.7664; Kelly 0.4986 / 0.9041 / 0.9883; AMF 0.0459 / 0.3846 / 0.9476; SCM-ANMF 0.4259 / 0.6585 / 0.8344; CA-CFAR 0.0009 / 0.0013 / 0.0021 | the comparison only means something at equal Pfa | `test_detectors.py`, slow |
| A27 | Geometry: the boat's predicted SNR at scan 0, `P_r T N/(k T₀ F)` | 20.6181 dB ± 0.01 dB | 20.6181 dB | the radar equation, unchanged; `[verify] expected_snr_db`, `snr_tolerance_db`; the one check of a fast run | all four TOMLs |
| A28 | **S1 end to end** (400 scans, the moving boat): false-alarm ratio over clean range bins and all 8 Doppler bins (713 600 tests); its spread over Doppler bins; the boat's detection fraction | every detector's ratio in [0.75, 1.33], spread ≤ 2.0; boat: CA-CFAR ≤ 0.04, canceller ≥ 0.80, AMF and Kelly ≥ 0.95, SCM-ANMF ≥ 0.74, Tyler ≥ 0.71 | ratios CA 0.981 ± 0.120, canceller 0.980 ± 0.079, AMF 1.132 ± 0.101, Kelly 1.075 ± 0.087, SCM-ANMF 0.960 ± 0.072, Tyler 0.922 ± 0.073 (hw over scans); spreads 1.26–1.42; boat CA 0.0100, canceller 0.8625, AMF 0.9900, Kelly 0.9850, SCM-ANMF 0.8475, Tyler 0.8150 | ratio bands ≈ 4 sd of the scan batch means; detection bounds 4 binomial sd from the true window Pd (60 000 trials: CA 0.0135, canceller 0.8668, AMF 0.9802, Kelly 0.9796, SCM-ANMF 0.8193, Tyler 0.7946) | `scenario_007_sea_clutter_gaussian.toml`, slow |
| A29 | **S2 end to end**: as A28 | CA-CFAR ≥ 10, canceller ≥ 10, AMF ≥ 20, Kelly ≥ 10, SCM-ANMF ≥ 2.5; Tyler in [0.75, 1.33], spread ≤ 2.0; boat: CA-CFAR ≤ 0.09, Tyler ≥ 0.71 | CA 27.319 ± 0.504, canceller 27.665 ± 0.426, AMF 67.822 ± 1.090, Kelly 31.421 ± 0.600, SCM-ANMF 4.643 ± 0.177, Tyler 0.970 ± 0.074, spread 1.42; boat CA 0.0375, Tyler 0.7775 (AMF 0.9800 and Kelly 0.9675, at 68× and 31× the false alarms: A26 is the fair comparison); true window Pd CA 0.0467, Tyler 0.7927 | the failures by more than 25 hw; Tyler as A28 | `scenario_007_sea_clutter_spiky.toml`, slow |
| A30 | **S3 end to end**: as A28 | CA-CFAR ≥ 5, canceller ≥ 5, AMF ≥ 10, Kelly ≥ 5; Tyler's spread over Doppler bins ≥ 4; boat: CA-CFAR ≤ 0.08 | CA 15.788, canceller 14.662, AMF 25.259, Kelly 11.029; Tyler 0.818 ± 0.064 over all bins, but roughly 0.2 to 2.2 bin by bin (spread 12.06; the low end varies by seed); boat CA 0.0400, Tyler 0.2725 | amplitude clutter is not compound-Gaussian (D41), so D43 gives Tyler no rate to hold; the check is the spread over Doppler bins, not the overall ratio | `scenario_007_sea_clutter_weibull.toml`, slow |
| A31 | **The clutter in the chain**: the window's intensity moment `E\|d\|⁴/(E\|d\|²)²` against its closed form (S1 2, S2 `2 E[τ²]` = 6, S3 `Γ(5)/Γ(3)²` = 6, S4 `2 (E[τ²] CNR² + 2 CNR + 1)/(CNR + 1)²` = 5.992012); the mean disturbance power against `(CNR + 1) k T₀ F B` | within 10 %; within 0.1 dB; judged from 100 scans | 2.0050, 6.0183, 6.0547, 5.9451; +0.0014, −0.0026, +0.0251, −0.0313 dB | the per-scan mean's 95 % hw is 0.0067, 0.1249, 0.1191 and 0.019, 0.051, 0.038 dB; the window value is the less biased ratio | all four TOMLs, slow |
| A32 | **S4 end to end, the physical case**: as A28 | CA-CFAR ≥ 10, canceller ≥ 10, AMF ≥ 10, Kelly ≥ 4, SCM-ANMF ≥ 4; Tyler in [5.3, 6.1], and Tyler's and Kelly's spreads over Doppler bins ≥ 4; boat: CA-CFAR ≤ 0.09, Tyler in [0.58, 0.78] | CA 27.293 ± 0.524, canceller 19.968 ± 0.356, AMF 27.499 ± 0.562, Kelly 12.829 ± 0.311 (spread 23.80: 1.05 in the two bins farthest from the clutter, 25.08 in its own), SCM-ANMF 12.019 ± 0.246, Tyler 5.674 ± 0.184 (spread 12.09: 1.03 to 12.47; 3.82 at the boat's bin, where the iid trials give 3.587); boat CA 0.0350, Tyler 0.6675 (true window Pd 0.6776, against S2's 0.7927; CA 0.0467) | the breakdown encoded as S3's is: Tyler's band is its measured ratio ± 4 sd, so a change in the scene's physics shows | `scenario_007_sea_clutter_spiky_noisy.toml`, slow |

The baselines fail in A17, A20, A24 and the baseline bounds of A29, A30 and A32; the current method
holds in A20, A26's S2 row, A28 and A29. A23, A26's S4 row, A30 and A32 are its stated limits, and
A26's S1 row the price of its scale invariance in detections.

The `[verify]` table of S4, in the stepper's style (S1–S3 differ in the bounds of A28–A30):

```toml
[verify]
stages = ["geometry", "adaptive_detection"]
expected_snr_db = 20.6181          # A27
snr_tolerance_db = 0.01
cfar_false_alarm_ratio = [10.0, inf]
mti_false_alarm_ratio = [10.0, inf]
amf_false_alarm_ratio = [10.0, inf]
kelly_false_alarm_ratio = [4.0, inf]
anmf_scm_false_alarm_ratio = [4.0, inf]
anmf_tyler_false_alarm_ratio = [5.3, 6.1]            # A32
kelly_false_alarm_ratio_spread = [4.0, inf]          # A32
anmf_tyler_false_alarm_ratio_spread = [4.0, inf]     # A32
cfar_boat_detection_fraction = [0.0, 0.09]
anmf_tyler_boat_detection_fraction = [0.58, 0.78]    # A32
intensity_moment_tolerance = 0.1                     # A31
disturbance_power_tolerance_db = 0.1
```

---

## References

.. [1] The references of today's `detection.py` and `dsp.py`, consumed unchanged: H. M. Finn and
       R. S. Johnson, *RCA Review*, vol. 29, pp. 414-464, 1968 (CA-CFAR); M. A. Richards,
       *Fundamentals of Radar Signal Processing*, 2nd ed., McGraw-Hill, 2014, §6.5 (CA-CFAR) and
       §5.2.1 (the pulse canceller), as cited there; not reopened for this spec.
.. [2] E. J. Kelly, "An adaptive detection algorithm," *IEEE Trans. Aerosp. Electron. Syst.*,
       vol. AES-22, no. 1, pp. 115-127, Mar. 1986. Its equations are unnumbered: cited by section
       and page (statistic §III, p. 117; false-alarm probability §V, p. 123), from the scanned
       text.
.. [3] F. C. Robey, D. R. Fuhrmann, E. J. Kelly and R. Nitzberg, "A CFAR adaptive matched filter
       detector," *IEEE Trans. Aerosp. Electron. Syst.*, vol. 28, no. 1, pp. 208-216, Jan. 1992.
       Eqs. (1), (2), (8), (9)–(11), (28)–(37) seen in page images; (38) and (44) in the scan's
       text layer only.
.. [4] S. Kraut, L. L. Scharf and L. T. McWhorter, "Adaptive subspace detectors," *IEEE Trans.
       Signal Process.*, vol. 49, no. 1, pp. 1-16, Jan. 2001 (eq. (43) and Table II, text layer).
.. [5] J. Liu, H. Li and B. Himed, "Threshold setting for adaptive matched filter and adaptive
       coherence estimator," *IEEE Signal Process. Lett.*, vol. 22, no. 1, pp. 11-15, Jan. 2015.
       Eqs. (2)–(18) seen in page images.
.. [6] F. Pascal and J.-P. Ovarlez, "Asymptotic detection performance of the robust ANMF,"
       *Proc. 23rd European Signal Processing Conf. (EUSIPCO)*, pp. 524-528, 2015.
.. [7] F. Pascal, Y. Chitour, J.-P. Ovarlez, P. Forster and P. Larzabal, "Covariance structure
       maximum-likelihood estimates in compound Gaussian noise: existence and algorithm
       analysis," *IEEE Trans. Signal Process.*, vol. 56, no. 1, pp. 34-48, Jan. 2008. Read as the
       HAL draft (hal-01816367, 2006): equation numbers are the draft's.
.. [8] D. E. Tyler, "A distribution-free M-estimator of multivariate scatter," *Ann. Statist.*,
       vol. 15, no. 1, pp. 234-251, 1987 (as cited by [6]; paper level).
.. [9] J.-P. Delmas, "Background on real and complex elliptically symmetric distributions,"
       arXiv:2511.17394v1, Nov. 2025 (book chapter with corrections).
.. [10] R. Vicen-Bueno, M. Rosa-Zurera, L. Cuadra-Rodriguez and D. de la Mata-Moya, "Models of
        radar clutter from the Weibull distribution," *Proc. 5th WSEAS Int. Conf. on Signal
        Processing, Robotics and Automation*, Madrid, pp. 376-380, Feb. 2006. Fig. 2 (the
        transformation) and eq. (12) (the correlation map; §3.6.1 says why it is re-derived).
.. [11] RobustSP toolbox, `codes/03_Covariance/examples/radardetect.m`,
        https://github.com/RobustSP/toolbox ("freely used for non-commercial use only": structure
        only, nothing copied).
.. [12] pyRiemann's `covariance_mest`, https://github.com/pyRiemann/pyRiemann, v0.12 (BSD-3);
        not run for this spec.
