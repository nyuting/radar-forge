# Scenario 008 — Sparse and planar arrays: beam patterns, counting sources, coherent pairs, co-arrays, 2-D DOA

## Read this first

This scenario is about receive arrays other than one straight line of elements half a wavelength
apart: six-sensor lines with gaps, a square, a ring, and a line fed a 20 % chirp. Scenario 006
located two sources on a 16-element line; the repo cannot yet say how wide a beam is, what a taper
costs, how many sources there are, where a source is in elevation, or how far a wide band blurs a
beam. Each run compares, on one synthetic data set with analytic truths, a **baseline**, a textbook
shortcut expected to fail by a stated amount, with the **current** method built here. All but W1 and
W2 are snapshots, one sample of every channel; D labels are §4's decisions, A labels §6's criteria.

- **Tapers** (P1): a uniform beam's peak sidelobe, −13.15 dB, fails a −25 dB requirement; Taylor and
  Chebyshev tapers at −30 dB meet it, at a cost in beamwidth and SNR (A4).
- **A source and its reflection** (C1, 200 scans): one waveform arriving twice makes one signal
  eigenvalue: MDL, which counts eigenvalues above the noise, counts 1. Forward-backward averaging
  and spatial smoothing (over shifted subarrays) sum copies with differing relative phases, and MDL
  counts 2. MUSIC (steering vectors orthogonal to the noise eigenvectors) resolves both on the
  smoothed covariances (FSS, FBSS), not on the raw one.
- **Seven sources, six sensors in a line** (S0, 200 scans): every method fails (A18).
- **The same six sensors re-placed** (S1–S3: nested, coprime, minimum-redundancy): their pairwise
  position differences, the difference co-array, fill a longer run of contiguous lags, in
  grid steps (coprime (2, 3): −7..7). Averaged over each lag, then smoothed as C1's is, the
  covariance gives co-array MUSIC a rank per uncorrelated source: all seven resolve in ≥ 0.95 of
  200 scans, RMSE ≤ 0.0125 in direction cosine (A19).
- **A square and a ring** (D1, D2, 200 scans): they see elevation; 2-D Bartlett merges D1's
  stacked pair and reads a ghost on the ring's −7.90 dB sidelobe ring; Capon and MUSIC resolve
  (A22, A23).
- **A 20 % chirp** (W1 at 30°, W2 at 60°, noiseless): weights set at the center frequency squint
  (point elsewhere at each frequency), losing 0.7563 dB (a finding) and 2.2480 dB of compressed
  echo; weights per frequency lose none.

**Built in two PRs.** The first, all but W1 and W2, is at order 1 of architecture-002's build order,
after its refactor PRs 1 and 2 (`adaptive/covariance.py`, `array/`); it needs 006's array frame and
`estimate_doa`, and 007's `toeplitz_average`. It adds the `array/doa.py` split, the Chebyshev floor,
geometries and co-array, pattern metrics, counting, co-array MUSIC, two stages and the configs. The
second, at order 9, the last, adds wideband steering, synthesis and a stage.

**Edges:** a method asked for too many sources is not called (§3.2). A wrong count scores
unresolved, and MDL refuses an indefinite covariance (D33). An unreached level gives a nan width
(§3.4). Forward-backward averaging needs a mirror image (D31); narrowband synthesis, an
array transit time times bandwidth ≤ 0.1 (§3.6).

## 1. Status, dependencies and sources

**Specified, not implemented**, in two PRs as scenario 011 was, at the orders Read this first gives;
an *order* is a row of the "Build order" table in `spec/architecture-002-packages.md`, specs that
may build in parallel. The first PR also takes 006 D13's steering-vector convention and
`estimate_doa`'s covariance kinds; if it builds before 007, it adds `toeplitz_average`, to 007
§3.6.2's contract. The second (W1, W2: D84–D87) runs on 006's FMCW (frequency-modulated
continuous-wave) chain and scenario 001's S1 chirp. It rebases on specs 017, 018 and 019, which
widen `signal.py` and `simulate/iq.py`, and so follows refactor PRs 5–7 (`simulate/iq.py`,
`waveforms.py`, `figures/`) and 013's and 016's widening of `array/beamforming.py`. It deletes this
spec and architecture-002. Both build on the names merged in Phase 5 (`scan`, `verify/`,
`coordinates.py`, `figures.py`).

**Words**, each used in this one sense below:

- **Source**: anything but the radar, fixed, heard one way (a radio link, a broadband noise
  source), as spec 013 models them. A snapshot is `x = A s + n` (steering matrix, waveforms, noise).
  A **coherent** pair carries one waveform.
- **ULA**, **URA**, **UCA**: uniform linear, rectangular (a square) and circular (a ring) arrays. A
  **sparse line** puts six sensors on the λ/2 grid with gaps: **nested** (a dense and a coarse
  uniform line [1]), **coprime** (two uniform lines of coprime spacings [2]), **MRA**
  (minimum-redundancy: the longest line whose spacings leave no gap [3]).
- **Difference co-array**: the pairwise spacings `p_i − p_j` in grid steps (**lags**), a virtual
  line, gap-free over lags `−(M_v−1)..(M_v−1)`. **Rayleigh width**: λ/(N d) in direction cosine,
  the spacing a uniform beam just separates.
- **AF**: the array factor `wᴴa(û)`. **PSL**: peak sidelobe level, relative to the main-lobe peak.
  A **taper** (Taylor, Chebyshev) lowers sidelobes at a cost in width and SNR (processing loss).
- **DOA**: direction of arrival. **Bartlett**, **Capon** (MVDR): the conventional and
  minimum-variance beams' power. **MUSIC**: multiple signal classification; **co-array MUSIC** runs
  it on the co-array (§3.4). **Deterministic ML**: maximum likelihood, waveforms unknown, searched
  by **alternating projection**, one source at a time [9].
- **AIC**, **MDL**: Akaike's information criterion and minimum description length, two rules that
  count sources [4], [5]. **FB**, **FSS**, **FBSS**, **Toeplitz**: the covariance kinds
  `"forward_backward"`, `"fss"`, `"fbss"`, `"toeplitz"` (forward-backward averaging, forward spatial
  smoothing, both, diagonal averaging; §3.4), beside `"raw"`.
- **Deramp**: 006's FMCW receiver mixes the echo with the transmitted chirp, so range becomes a
  beat frequency. **Phase-only** weights steer at the center frequency, **per-bin** weights at each
  sample's (D86). **RVP**: residual video phase, a deramp term the repo's kernel omits (§3.6).

### 1.1 Upstream inspiration

| Upstream | What it is | What radar-forge takes | Licence | Baseline or current |
| :--- | :--- | :--- | :--- | :--- |
| Pal & Vaidyanathan (2010) [1] | Two-level nested array; difference co-array and weight function; spatial smoothing on the co-array | `nested_array`, `difference_coarray`, `coarray_covariance` (eq. (12), Theorem 2) | paper, written from equations | **Current** |
| Wang & Nehorai (2016) [2] | Co-array signal model; direct augmentation and spatial smoothing related by eq. (7); coprime example of Fig. 1 | The lag average of eq. (24), smoothing of eq. (6b); the "central ULA part" of a coprime co-array | paper (arXiv), written from equations | **Current** |
| Moffet (1968) [3] | Minimum-redundancy linear arrays, restricted and general, Table I | `minimum_redundancy_array`, restricted only, n = 10 and 11 from Table I | paper | **Current** |
| Wax & Kailath (1985) [4]; Xu, Roy & Kailath (1994) [5] | AIC and MDL source counts from eigenvalues; their forward-backward penalties | `estimate_n_sources` | paper (record); formulas as MATLAB [13] and doatools [12] state them | Raw count: **baseline**; smoothed: **current** |
| Shan, Wax & Kailath (1985) [6]; Pillai & Kwon (1989) [7] | Forward spatial smoothing; forward-backward smoothing | covariance kind `"fss"`; `"fbss"` exists | paper | **Current** |
| Linebarger & Johnson (1990) [8] | Spatial (subaperture and redundancy) averaging under coherence | covariance kind `"toeplitz"`: it decorrelates a coherent pair but "bias may be introduced" (abstract), which C1 shows | paper (record and abstract) | Shown failing (D33) |
| Ziskind & Wax (1988) [9] | Alternating projection for maximum likelihood, coherent signals included | `alternating_projection`; `deterministic_ml` on several snapshots | paper (record and abstract) | **Current** |
| Van Trees (2002) [10] | Arrays, linear synthesis, planar arrays (chs. 2–4) | Background for patterns and planar arrays; no equation is taken from it | book (chapter titles seen) | — |
| doatools.py [12] | Python DOA library: ULA/URA/UCA, nested, coprime, MRA presets, co-array MUSIC, AIC/MDL | Names and two-step co-array shape cross-checked; its MRA presets are **not** taken (not optimal from 10 elements, §4.1) | MIT | Cross-check |
| MATLAB Phased Array System Toolbox [13] | `beamwidth(dBDown=)`, `sidelobelevel`, `aictest`, `mdltest`, `spsmooth`; `phased.ElementDelay`, `phased.TimeDelayBeamformer`, `phased.WidebandCollector` (subbands) | Vocabulary only: full width at a level, PSL relative to the peak; "element delay", subband steering. `ElementDelay` does not state its sign, so the repo states it (D84) | proprietary: names only | Cross-check |
| Phased-Array-Antenna-Model [14]; pyroomacoustics [15] | Array-factor and taper library; MUSIC on many layouts; [14]'s `compute_beam_squint` finds a phase-steered beam's position numerically, "positive below the center frequency" | Cross-check of patterns and 2-D spectra; the squint's sign, which D87's beam-position law `sin θ_peak = sin θ₀ f_c/f` and apparent-direction law agree with. Both laws are derived here, as [14] gives no closed form, and checked against a 600 001-point grid to 1e-4°; the stage's coarser search is §3.6's | MIT | Cross-check |
| Beshary & Niknejad (2023) [16] | Beam squint of a phase-steered array: the array factor at `(θ₀, f)`, the coherent bandwidth `BW_c ≈ 1.77/(N sin θ₀)`, "approximately 22 %" for 16 elements at 30° | The array-factor form as a test oracle (A30); the 22 % reproduced (0.2218) | arXiv preprint, written from equations | Oracle |
| arlpy `bf` (org-arl, v1.9.3) [17] | Plane-wave steering delays `steering_plane_wave(pos, c, theta)` returning `−dist/c`; `broadband` (a narrowband beamformer per short-time Fourier transform (STFT) bin); `delay_and_sum` rounding each delay to a whole sample | The sign of the arrival delay (−p·u/c, positions centered); the per-bin structure. Its whole-sample `delay_and_sum` is not built (D86, which names it as a later path's baseline) | BSD-3-Clause | Cross-check |
| pyroomacoustics (v0.10.1) [15], wideband | `far_field_weights`: `exp(2jπ f proj/c)` per frequency bin, after `proj -= proj.max()` (a causal shift: every delay made non-negative, a common phase ramp in f); `fractional_delay`: a Hann-windowed sinc, 81 taps | The per-bin weight form (without the shift: the repo's weights are referred to the phase center); the fractional-delay filter recorded for D86 | MIT | Cross-check |

---

## 2. Overview & Geometry

Every scene but W1 and W2 (§2.3) is built at **snapshot level**, as scenario 011 is at plot level:
scan i draws `n_snapshots` snapshots of the sources, so a scan is one Monte Carlo trial. The model
is scenario 006's, verified on its IQ chain (complex baseband samples; 006 A13, rtol 1e-9); A24
checks that the chain also synthesises it on a planar array. Directions are array-frame direction
cosines `(u_x, u_z)`, with `u_x = sin az cos el` right of boresight and `u_z = sin el` up.

```
   16-element line (P1, C1)        4 x 4 square (D1)          16-element ring (D2)
   x ->  o o o o o o o o o o o o o o o o        z  o o o o             o  o  o
         spacing lambda/2, 7.5 lambda             ^ o o o o          o         o
                                                  | o o o o         o    r =    o
   six sensors on the lambda/2 grid (S0-S3)       | o o o o         o  1.25 lam o
     ULA     o o o o o o                           --> x             o         o
     nested  . o o o o . . . o . . . o            spacing lambda/2     o  o  o
     coprime o . o o o . o . . o                                  chord 0.4877 lambda
     MRA     o o o . . . o . . . o . . o
```

### 2.1 The chain

```
  config/scenario_008_<variant>.toml
     [receive_array] geometry = ...   [[source]]   [snapshots]   [pattern]   [snapshot_doa]
          |
  array/geometry.py   uniform_rectangular_array, uniform_circular_array, nested_array,     NEW
          |           coprime_array, minimum_redundancy_array, difference_coarray,
          |           n_contiguous_lags, exchange_permutation (is_centro_symmetric on it)
          |           steering_vectors                                                 UNCHANGED
          v
  array_pattern array/pattern.py   array_factor, beam_pattern_db, beamwidth_rad,           NEW
  stage                            beamwidth_first_null_rad, peak_sidelobe_level_db
          |     dsp.window (Chebyshev floor -45 -> -30 dB), dsp.processing_loss_db         WIDENED
          |       -> pattern.csv, pattern.png
          v
  snapshot_doa  x = A s + n: steering_vectors, signal.thermal_noise                        UNCHANGED
  stage         adaptive/covariance.py  sample_covariance, spatial_smoothing,              UNCHANGED
          |                             toeplitz_average (007); forward_backward_average   WIDENED
          |     array/spectra.py   estimate_n_sources, direction_cosine_grid,              NEW
          |                        spectrum_peaks_2d; the moved spectra                    MOVED
          |     array/doa.py       estimate_doa: kinds "fss", "toeplitz"; "coarray_music";  WIDENED
          |                        trained "deterministic_ml"; is_resolved in 2-D
          |     array/coarray.py   coarray_covariance, coarray_music                       NEW
          |     array/likelihood.py  alternating_projection; deterministic_ml widened       NEW
          |       -> source_count.csv, snapshot_doa.csv, snapshot_doa.png
```

### 2.2 Variants, baseline and current

Each row gives its baseline and current method, on the same data, with their criteria (§6). C1's
arrivals add to one signal eigenvector. The conjugate-reversed array that forward-backward averaging
adds sees their relative phase negated; each subarray of spatial smoothing turns it by a step set by
their separation: the copies sum to rank two. How far smoothing decorrelates "depends on the
separation between the sources" ([8]'s abstract); at C1's one Rayleigh width FSS and FBSS
resolve it (A13).

| Id, slug | Array | Sources | Baseline (fails) | Current (succeeds) |
| :--- | :--- | :--- | :--- | :--- |
| **P1** `ula_patterns` | 16-element λ/2 line | none | uniform taper against a −25 dB sidelobe requirement (−13.15 dB; A4) | Taylor and Chebyshev −30 dB, at a stated cost in width and SNR (A4) |
| **C1** `coherent_pair` | 16-element λ/2 line | a source and its specular image, one Rayleigh width apart | MDL on the raw covariance counts 1; raw MUSIC (A12); Toeplitz averaging (refused by MDL, MUSIC biased: A11, A14; on independent waveforms, A15) | MDL on FB, FSS, FBSS counts 2; FSS-, FBSS-MUSIC and deterministic ML resolve (A13) |
| **S0** `sparse_ula` | 6-element λ/2 line | 7 uncorrelated sources | every method: MUSIC and co-array MUSIC refuse 7, Bartlett and Capon do not separate them (A18) | — |
| **S1–S3** `sparse_nested`, `sparse_coprime`, `sparse_mra` | the same six sensors, re-placed | the same 7 | none of their own (§3.3): S0 on the same sources; A20's Bartlett, the sources 0.15 apart, on the same sensors | co-array MUSIC resolves all seven (A19; A20 closer) |
| **D1** `planar_ura` | 4 × 4 λ/2 square | two sources at one azimuth, stacked in elevation (one direction to the 16-line: A21) | 2-D Bartlett: one blob (A22) | 2-D Capon and MUSIC (A22) |
| **D2** `planar_uca` | 16-element ring, r = 1.25 λ | a strong source and one 10 dB weaker | 2-D Bartlett: the weak source sits 2.1 dB below the ring's −7.90 dB first sidelobe ring, so Bartlett reports a ghost on that ring at −7.169 dB (A23) | 2-D Capon and MUSIC (A23) |
| **W1** `squint_30deg` (second PR) | 006's 16-element line on the FMCW chain, a 20 % chirp (B = 1.96 GHz) | a reflector at 30° | a finding, not a baseline, as the sweep averages the band edges' losses (§3.6): phase-only weights at f_c: band-edge samples, the mechanism, read the reflector at 33.3670° and 26.7501°; compressed peak −0.7563 dB (A34) | per-bin weights: every sample at 30.0000°, compressed peak 0.0000 dB (A35) |
| **W2** `squint_60deg` (second PR) | as W1 | as W1, at 60° | −2.2480 dB; range peak 1.0099 bins wide against 0.8843 (14 % wider); the band edges (±10 %) read at 72.29° and 51.21° (A36, the baseline that carries the lesson) | 0.0000 dB, 0.8843 bins, 60.0000° (A37) |

### 2.3 The wideband chain (second PR)

The squint lives in the deramped fast time, so W1 and W2 run 006's FMCW chain at the Duke
Receiver, 16 channels at 15.2955 mm, with a static reflector for a source. Angles in files are
`truth.csv`'s `azimuth_boresight_deg` (data-001), from boresight, positive towards the array's +x.

```
  W1, W2: the 20 % chirp
        reflector, 0 dBsm, 74.948 m slant
           at 30 deg (W1) or 60 deg (W2)
               \
                \  theta0
                 \  |
   x  o o o o o o o o o o o o o o o o
      16 elements, d = 15.2955 mm
      deramped: sample k sent at
      f_k = f_c + B/2 - alpha k / f_s
```

```
  config/scenario_008_squint_{30deg,60deg}.toml
     [receive_array] synthesis   [wideband]
          |
  array/geometry.py   element_delays_s, steering_vectors_wideband                       NEW
          v
  simulate/iq.synthesise  [receive_array] synthesis = "narrowband": rx_response_linear   UNCHANGED
          |                                        "wideband": rx_delay_s = element_delays_s.T  NEW
  signal.py            fmcw_deramp_baseband(..., rx_delay_s=) -> _synthesise(rx_delay_s=)   WIDENED
          |            deramp_sample_frequencies_hz(radar): f_k of each deramped sample       NEW
          |   cube (n_pulses, n_samples, n_rx)
          v
  wideband_array   array/beamforming.py  conventional_weights on steering_vectors (phase only)
  (W1, W2)                               or on steering_vectors_wideband at f_k (per bin)
          |                              apply_weights(w, cube, bin_axis=1)                WIDENED
          |        dsp.range_doppler_map on each beam                                      UNCHANGED
          |          -> wideband.csv, wideband.png
```

---

## 3. Parameter Matrix

### 3.1 Arrays

`[receive_array]` gains `geometry` (default `"ula"`, so scenario 006's files are unchanged) and the
keys each kind needs; a key another kind needs is refused. All positions are in the array face
(the x-z plane), phase center at the origin.

| `geometry` | Keys | Positions | Used by |
| :--- | :--- | :--- | :--- |
| `"ula"` | `n_rx`, `element_spacing_wavelengths` | existing `uniform_linear_array` | P1, C1 (16), S0 (6) |
| `"ura"` | `n_rx_x`, `n_rx_z`, `element_spacing_wavelengths` | row-major: element `i_z·n_rx_x + i_x` at `((i_x − (n_rx_x−1)/2) d, 0, (i_z − (n_rx_z−1)/2) d)`, x fastest, rows from −z up | D1 (4, 4, 0.5) |
| `"uca"` | `n_rx`, `radius_wavelengths` | `r (cos φ_n, 0, sin φ_n)`, `φ_n = 2πn/n_rx`: element 0 on +x, counter-clockwise towards +z | D2 (16, 1.25) |
| `"nested"` | `n_inner`, `n_outer`, `element_spacing_wavelengths` | marks `{1, …, N1} ∪ (N1+1)·{1, …, N2}` [1] Sec. III-B, times `d`, less their mean | S1 (3, 3): marks 1 2 3 4 8 12 |
| `"coprime"` | `coprime_pair = [M, N]`, `element_spacing_wavelengths` | `M < N`, coprime; marks `{0, M, …, (N−1)M} ∪ {N, 2N, …, (2M−1)N}`: `2M + N − 1` elements ([2] Fig. 1's array for (2, 3)) | S2 (2, 3): 0 2 3 4 6 9 |
| `"mra"` | `n_rx`, `element_spacing_wavelengths` | the restricted (hole-free) table of §4.1, n = 3..11 | S3 (6): 0 1 2 6 10 13 |

`boresight_azimuth_deg` and `boresight_elevation_deg` keep their meaning for every kind. The
wavelength comes from `[snapshots] carrier_frequency_hz` = 9.8 GHz (λ = 30.5911 mm), the other
scenarios' carrier.

### 3.2 Sources, snapshots and scans

| Parameter | Value | Why |
| :--- | :--- | :--- |
| `[snapshots] noise_power_w` | 1.0e-13 W per channel per snapshot | every result is scale-free; a receiver-like level |
| `[snapshots] n_snapshots` | C1, D1, D2: **100**; S0–S3: **200** | C1, D: well above `n_rx`; S: the co-array's lag averages need more |
| `[[source]] snr_db` | per element, over `noise_power_w` | the snapshot model's only scale |
| C1 | direct `u_x` = 0.100, 10 dB; image `u_x` = 0.225 (one Rayleigh width λ/(N d) = 0.125 away), 10 dB, `image_of = "direct"`, `relative_phase_rad` = 0.6 | a specular image off a vertical reflector, \|Γ\| = 1; 0.6 rad keeps clear of FB's blind phases 0 and π (006 tests) |
| S0–S3 | 7 sources at `u_x` = linspace(−0.8, 0.8, 7), spacing 0.2667, 0 dB each | one more source than sensors; within coprime (2, 3)'s limit of 7 |
| D1 | (0.2, −0.15) and (0.2, +0.15), 10 dB each | one azimuth; 0.3 apart in `u_z`, 0.6 of the 4-row Rayleigh width 0.5 |
| D2 | strong (0, 0) 20 dB; weak (0.25, 0.15) 10 dB | the weak one 0.2915 from the strong, inside its first null 0.3062, below its −7.90 dB sidelobe ring |
| `[scans]` | 200 scans (`duration_s` 200.0, `scan_period_s` 1.0); P1 one scan (`duration_s` 1.0) | 200 trials per Monte Carlo item |
| `[scenario] seed` | 20261113 | scan i's generator `np.random.default_rng([seed, 12, i])` |

Processing, per variant (`[pattern]` and `[snapshot_doa]`; the 1-D grid `n_grid` = 4096 as 006, the
2-D grid `n_grid_x` = `n_grid_z` = 200, a 0.01 step); the count columns are D33's:

| Variant | `[pattern] tapers` (`sidelobe_level_db` −30, `cut` `"azimuth"`) | `[snapshot_doa] methods` | Kinds counted (by MDL, every scan) | Count given to the methods (`count_kind`: the kind whose MDL count they receive) |
| :--- | :--- | :--- | :--- | :--- |
| P1 | uniform, taylor, chebyshev | — | — | — |
| C1 | — | `music`, `fss_music`, `fbss_music`, `toeplitz_music`, `deterministic_ml` (`n_subarray_elements` 12) | raw, forward_backward, fss, fbss, toeplitz | `count_kind = "fbss"` |
| S0–S3 | uniform | `bartlett`, `capon`, `music`, `coarray_music` | — | `n_sources = 7` |
| D1 | uniform, taylor, chebyshev (separable) | `bartlett`, `capon`, `music` (2-D) | raw | `count_kind = "raw"` |
| D2 | uniform | as D1 | raw | `count_kind = "raw"` |

A method asked for more sources than it can return is not called: the stage records it refused and
unresolved. The limits are `n_rx − 1` for MUSIC, root-MUSIC, ESPRIT and deterministic ML and
`M_v − 1` for co-array MUSIC, `M_v` being the virtual line's length (the co-array's contiguous lags
on one side, counting lag 0). Bartlett, Capon, IAA and SPICE pick any number of peaks, so
`estimate_doa`'s `n_sources < n_rx` guard moves from every method to those it bounds.

Snapshot synthesis, in this order (golden data depend on it): the independent sources' unit
waveforms `thermal_noise((n_snapshots, n_independent), 1.0, rng=rng)`, each scaled by `√p_k`; an
image's waveform is its parent's unit waveform times `√p_image · e^{jφ}`; then the channel noise
`thermal_noise((n_snapshots, n_rx), noise_power_w, rng=rng)`; `x = S Aᵀ + N`, `(n_snapshots, n_rx)`.

### 3.3 Derived numbers

Every number below is computed and quoted verbatim. Widths are full widths at exactly 3 dB;
first-null widths are null to null.

**Patterns.** Processing loss is `dsp.processing_loss_db` of the taper, flattened for the square.
Every array factor here except the three sparse lines' is real along both cuts (|Im AF| / max|AF|
≤ 6e-16), so their first nulls are sign changes; a sparse line's factor is complex and its "first
null" is a first minimum, with the level shown.

| Array, taper | `beamwidth_3db_rad` | `beamwidth_first_null_rad` (half angle) | `peak_sidelobe_level_db` | `processing_loss_db` |
| :--- | :--- | :--- | :--- | :--- |
| 16-line, uniform | 0.110804463 (6.348628°) | 0.250655662336 (14.361512°; 7.180756°) | −13.146831 at 10.312783° | 0 |
| 16-line, Taylor −30 | 0.140585723 (8.054969°) | 0.378486186310 (21.685661°; 10.842831°) | −30.054603 at 12.749552° | 0.688545 |
| 16-line, Chebyshev −30 | 0.139048310 (7.966881°) | 0.373861635039 (21.420694°; 10.710347°) | −30.000000 | 0.646812 |
| 4 × 4, uniform (both cuts) | 0.458687039 (26.280831°) | 1.047197551197 (60.000000°) | −11.303338 | 0 |
| 4 × 4, Taylor −30 | 0.571689727 (32.755409°) | 1.682780309430 (96.416210°) | −31.463238 | 1.354443 |
| 4 × 4, Chebyshev −30 | 0.567470294 (32.513653°) | 1.641798379244 (94.068118°) | −30.000000 | 1.286528 |
| 16-ring, r = 1.25 λ, uniform (both cuts) | 0.287367298 (16.464933°) | 0.622380425849 (35.659772°) | −7.899086 | 0 |
| 6-line, uniform | 0.299547741 (17.162821°) | 0.679673818908 (38.942441°) | −12.425537 | 0 |
| nested (3, 3), uniform | 0.135749001 (7.777845°) | first minimum, −8.5890 dB: 0.262355716 (15.031875°) | −5.598965 | 0 |
| coprime (2, 3), uniform | 0.179540236 (10.286898°) | first minimum, −13.1560 dB: 0.416760801 (23.878635°) | −5.915782 | 0 |
| MRA 6, uniform | 0.105563292 (6.048331°) | first minimum, −13.9891 dB: 0.217598908 (12.467499°) | −6.060562 | 0 |

Closed forms on the uniform 16-line: the exactly-3-dB root of the Dirichlet kernel
`|sin(πNdu)/(N sin(πdu))|`, d = 0.5 wavelengths, is u = 0.055373893913 (full 6.348628089°), its
first null u = λ/(N d) = 0.125 (14.361511563° null to null). At half power, 10 log₁₀ 2 dB, the width
is 6.358726°, the 6.359° that spec 013's main copy (`spec/scenario-007-interference.md`, its A3)
quotes (and 7.181°, a half angle); 013's revision (branch `docs/spec-017-024`) quotes 6.3486° and
14.3615° in its A3 (first-null half angle 7.1808°). 18 dB widths, the
other reported level: uniform 0.222097477 rad (12.725248°), `beamwidth_ratio_18db_3db` 2.004409;
Taylor 0.306439121 (17.557668°), 2.179731; Chebyshev 0.302897859 (17.354769°), 2.178364; the 6-line
0.602261839 rad (34.507062°). A sparse line's pattern does not reach −18 dB before its first minimum
(nested and coprime cross it only beyond, MRA 6 never), so its 18 dB width is nan. The closed forms
of the nulls: 2 asin(1/8) = 0.250655662336 and 2 asin(1/3) = 0.679673818908 for the lines, 2
asin(1/2) = π/3 for the square, 2 asin(2.404826/(2π·1.25)) = 0.622380425848 for the ring; the
sign-change roots equal them to 1e-12. At +26°, where spec 013 puts its sidelobe interference, the
uniform line reads −20.146116 dB and Taylor −30.458974 dB.

The ring's broadside pattern is `J₀(2πr sin θ/λ)` plus aliasing terms `J_{mN}` (derived and
checked against the sampled factor): first null
sin θ = 2.404826/(2π·1.25) = 0.306192 (17.829886°, the table's half angle), first sidelobe
−7.899086 dB at sin θ = 0.487868, the alias term `J₁₆(2π·1.25)` = 6.0e-05. The four-element Taylor
taper overshoots its design (−31.46 dB): `_taylor_nbar` gives n̄ = 4 for a four-element line.

| **Co-arrays** (integers, exact): six sensors | Marks | Aperture | Distinct lags | Contiguous virtual elements `2M_v − 1` | `M_v` | Resolvable `M_v − 1` | Holes |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| ULA | 0 1 2 3 4 5 | 5 d | 11 | 11 | 6 | 5 | none |
| nested (3, 3) | 1 2 3 4 8 12 | 11 d | 23 | 23 | 12 | 11 | none |
| coprime (2, 3) | 0 2 3 4 6 9 | 9 d | 17 | 15 | 8 | 7 | ±8 |
| MRA 6 | 0 1 2 6 10 13 | 13 d | 27 | 27 | 14 | 13 | none |

Closed forms reproduced: nested (N1, N2) has `2N2(N1+1) − 1` contiguous lags [1] eq. (7) — (2,2) 11,
(2,3) 17, (3,3) 23, (3,4) 31, (4,4) 39; coprime (M, N) is contiguous to ±(MN + M − 1) — (2,3) 15,
(3,4) 29, (3,5) 35, (4,5) 47 virtual elements, this spec's derivation, matching [2] Fig. 1's M_v =
8. The restricted minimum-redundancy table, every row hole-free (contiguous lags = 2·length + 1):

| n | Marks | Length | From | [3] Table I N_max |
| ---: | :--- | ---: | :--- | ---: |
| 3 | 0 1 3 | 3 | exhaustive search | — |
| 4 | 0 1 4 6 | 6 | exhaustive search | — |
| 5 | 0 1 2 6 9 | 9 | exhaustive search | 9 |
| 6 | 0 1 2 6 10 13 | 13 | exhaustive search | 13 |
| 7 | 0 1 2 3 8 13 17 | 17 | exhaustive search | 17 |
| 8 | 0 1 2 11 15 18 21 23 | 23 | exhaustive search | 23 |
| 9 | 0 1 2 14 18 21 24 27 29 | 29 | exhaustive search | 29 |
| 10 | 0 1 3 6 13 20 27 31 35 36 | 36 | exhaustive search (59 s); = [3] Table I (·1·2·3·7·7·7·4·4·1·) | 36 |
| 11 | 0 1 3 6 13 20 27 34 38 42 43 | 43 | [3] Table I (·1·2·3·7·7·7·7·4·4·1·) | 43 |

**Exact covariances** (eigenvalues over σ², descending).

| Case | Eigenvalues | Count (MDL, K = `n_snapshots` of §3.2) |
| :--- | :--- | :--- |
| C1 raw | 321, 1, 1 | 1 (MDL(2) − MDL(1) = 66.775) |
| C1 forward-backward | 293.053698, 28.946302, 1 | 2 (MDL(3) − MDL(2) = 32.236) |
| C1 FSS, 12-element subarrays | 279.132978, 13.864713, 1 | 2 (43.749) |
| C1 FBSS, 12 | 267.16533, 25.83236, 1 | 2 (23.026) |
| C1 Toeplitz-averaged | 245.217266, 95.18309, 4.857717, …, **−5.329718** | refused: indefinite |
| D1 on the 4 × 4 square | 244.795279, 77.204721, 1 | 2 |
| D1's sources on the 16-line | 321, 1, 1 (steering vectors identical, difference 0) | 1 |
| D2 on the ring | 1601.662305, 160.337695, 1 | 2 |

On C1's exact covariance, MUSIC(2) on FB, FSS and FBSS returns (0.100, 0.225) exactly; on the
Toeplitz average (0.121737, 0.203263), errors ±0.021737. Alternating projection on the raw
covariance, and deterministic ML's refinement of it to the truth, are A16's. Raw MUSIC(2) is not
quoted: its second eigenvector comes from a degenerate noise eigenspace and is not reproducible.

**Monte Carlo**, 200 scans, seed and scan generators as §3.2. A root-mean-square error (RMSE), in
direction cosine, is pooled over every scan and source unless "per source" is said, with the
estimates `estimate_doa` returns (§6); "resolved" is §3.4's.

| Variant | Measured |
| :--- | :--- |
| C1 counts (MDL) | raw = 1 in 200/200; FB, FSS, FBSS = 2 in 200/200; Toeplitz refused in 200/200 (smallest eigenvalue at most −3.7515 σ², median −5.2821 σ²) |
| C1 counts (AIC) | raw = 1 in 194/200, 2 in 6; FB = 2 in 181/200, 3 in 18, 4 in 1; FSS, FBSS = 2 in 200/200; Toeplitz refused in 200/200. AIC overcounts at K = 100, as it is known to; MDL is the stage's criterion |
| C1 locating, every method given the FBSS count | raw MUSIC resolved 0.000; FSS-MUSIC 1.000 (RMSE per source 0.001267, 0.001300; pooled 0.001283); FBSS-MUSIC 1.000 (0.000893, 0.000902; pooled 0.000898; bias 0.000104); Toeplitz-MUSIC 1.000 but bias 0.021792 (pooled RMSE 0.021745); deterministic ML 1.000 (0.000672, 0.000644; pooled 0.000658; bias 0.000094) |
| Toeplitz on C1's directions, independent waveforms | exact covariance unchanged (1.7e-14 σ²); covariance error ‖·‖²_F 1115.3388 → 586.5847 σ⁴ (ratio 0.5259, −2.791 dB); MUSIC(2) RMSE 0.000455, 0.000482 → 0.002123, 0.002123; Toeplitz average indefinite in 96/200 scans |
| S0 6-line | MUSIC and co-array MUSIC refuse 7 sources in 200/200; Bartlett 0.000, Capon 0.000 |
| S1 nested | co-array MUSIC 1.000 (RMSE 0.00682); Bartlett 1.000 (0.00799); Capon 1.000 (0.00556) |
| S2 coprime | co-array MUSIC 1.000 (0.00829); Bartlett 0.945 (0.04390); Capon 1.000 (0.01992) |
| S3 MRA | co-array MUSIC 1.000 (0.00585); Bartlett 1.000 (0.00935); Capon 1.000 (0.00724) |
| Nested, closer: 7 sources 0.15 apart, 10 dB, K = 1000 | co-array MUSIC 1.000 (0.00532); Bartlett 0.000; Capon 0.330. Coprime fails all three (M_v = 8 is too short); MRA passes all three |
| D1 | MDL = 2 in 200/200; Bartlett 0.000; Capon 1.000 (RMS distance 0.00669); MUSIC 1.000 (0.00411). Truths moved off the grid by (0.005, 0.005), 100 scans: 0.00698, 0.00417 |
| D2 | MDL = 2 in 200/200; Bartlett 0.000, its estimate nearest the weak source 0.1592 to 0.1725 (minimum, median) away against the 0.14577 a resolution needs; Capon 1.000 (0.00149); MUSIC 1.000 (0.00140). Off the grid, 100 scans: 0.00154, 0.00141 |

The 2-D peaks are refined on the continuous spectrum (§3.4): with the three-sample parabola alone,
truths on grid nodes flatter the accuracy, and moving them off the grid makes the difference.

**For the user guide.** On S1–S3 the sparse array's own Bartlett and Capon also separate seven
sources 0.267 apart: the re-placed sensors buy aperture for every method. The co-array adds a
subspace method that may be *asked* for seven (MUSIC stops at `n_rx − 1` = 5) and that keeps working
at 0.15 spacing, where nested Bartlett fails in every trial. The Toeplitz row on independent
waveforms is A15's (D33).

### 3.4 Mathematical contracts

Steering, frame and weights are 006 D13: `a_n(û) = exp(+j2π p_n·û/λ)`, `(n_rx, n_directions)`,
unnormalised, `y = wᴴx`; the sample covariance `R̂ = (1/K) Σ x xᴴ`, entry (i, j) the mean of
`x_i x_j*`. What this slice adds:

| Contract | Statement |
| :--- | :--- |
| Square | `a(u_x, u_z) = a_z(u_z) ⊗ a_x(u_x)`, the row-major order of §3.1 (verified to 1e-15); a separable taper is `np.outer(w_z, w_x).ravel()` |
| Ring | Broadside array factor `N·J₀(2πr sin θ/λ)` plus `J_{mN}` aliasing terms (§3.3; checked, not cited) |
| Difference co-array | Lags `l = (p_i − p_j)/d` over all pairs, integers; weight `ω(l)` = the number of pairs at lag l [1] Def. 1 eq. (4), Def. 2. `M_v`: the contiguous part is `−(M_v−1)..(M_v−1)` [2] Sec. II |
| Lag average | `z_l` = the mean of `R̂_ij` over the pairs with lag l, `l = −(M_v−1)..(M_v−1)` [2] eq. (24) and (5): Toeplitz averaging generalised to a sparse array |
| Co-array covariance | `R_ss = (1/M_v) Σ_{i=1}^{M_v} z_i z_iᴴ`, `z_i` the i-th run of `M_v` consecutive lags [1] eq. (12), [2] eq. (6b): positive semidefinite by construction. Equals `R_DA²/M_v`, `R_DA` the Hermitian Toeplitz matrix of `z` [1] Theorem 2, [2] eq. (7) |
| Co-array MUSIC | `music_spectrum(R_ss, A_v, n)`, `A_v` the steering of the centered `M_v`-element line at the grid spacing d; `n < M_v`, uncorrelated sources [1] Theorem 2 |
| Array factor, pattern | `AF(û) = wᴴ a(û)`, isotropic elements; `beam_pattern_db = 20 log₁₀(\|AF\| / Σ_n \|w_n\|)`: 0 dB at the look direction of a co-phased taper, and never above 0 |
| Beamwidth at a level | Along a principal cut through the main-lobe peak (`"azimuth"`: elevation 0; `"elevation"`: azimuth 0), the angle between the two crossings of `peak − level_db`, full width. `level_db` is taken exactly: 3.0 is not 10 log₁₀ 2 |
| First-null width | Along the cut, the angle between the first nulls either side of the peak. Where the factor along the cut is real (\|Im AF\| ≤ 1e-12 of max \|AF\| on the cut grid: real weights symmetric about a centered array, every non-sparse array here) a null is a sign change of Re AF, found by `brentq`; otherwise (the sparse lines) it is the first minimum of \|AF\|, found by bounded search, and the width is a first-minimum width |
| Width at a level, not reached | If the pattern does not fall `level_db` below the peak before the first null or minimum, the width is nan (an empty CSV cell): the sparse lines' 18 dB widths |
| Peak sidelobe level | The highest local maximum of the pattern over the visible region (`u_x² + u_z² ≤ 1`) other than the main lobe's, relative to the main-lobe peak; grating lobes included, and a maximum on the edge of the region counts (the 3-element Chebyshev line's only sidelobe is at u = ±1). On a line this is "outside the first nulls"; on a plane it is the maximum outside the main lobe's descent basin |
| AIC, MDL | λ₁ ≥ … ≥ λ_p the eigenvalues, `a(d)`, `g(d)` the arithmetic and geometric means of the `p − d` smallest, `Λ(d) = K(p − d) ln(a/g)`. `AIC(d) = 2Λ + 2d(2p − d)`, `MDL(d) = Λ + ½ d(2p − d) ln K`; with forward-backward `AIC = 2Λ + d(2p − d + 1)`, `MDL = Λ + ¼ d(2p − d + 1) ln K`; the count is the first argmin over d = 0..p−1 [4], [5]. The forms are as MATLAB's `aictest` and `mdltest` pages [13] state them (AIC there halved, the same argmin) and doatools [12] the ordinary ones; their MDL penalty `½(d(2p−d)+1) ln K` differs by a constant, the same argmin |
| Forward-backward | `R_fb = ½(R + P R* Pᵀ)`, P the exchange permutation, `a* = P a`; on a line and a row-major square it is the reversal J |
| FSS, FBSS | `spatial_smoothing(R, L)` [6]; FBSS its forward-backward average on the centered subarray [7] |
| Toeplitz average | Each diagonal replaced by its mean, Hermitian (spec 007's `toeplitz_average`) |
| Alternating projection | Maximise `tr(P_A R̂)` one source at a time: the first sweep adds sources in turn, each at the grid point that adds the most `bᴴR̂b/‖b‖²`, `b = P⊥_others a`; later sweeps re-place each with the others fixed, until a sweep moves none (cap 100) [9] |
| Deterministic ML | `argmax tr(P_A R̂)`: alternating projection to start, then Nelder–Mead jointly, as `deterministic_ml` refines today; one snapshot is `R̂ = x xᴴ` |
| 2-D grid and peaks | `u_x, u_z` each `arange(n)·2/n − 1`; inside the disc `u_x² + u_z² ≤ 1`, `u_y = √max(0, 1 − u_x² − u_z²)` (clipped: the rim goes negative by round-off), nan outside; peaks are 8-neighbour local maxima (strict on one half-plane, so a plateau gives one), the largest n. Given `evaluate` (the spectrum as a function of `(n, 3)` directions), each is refined by Nelder–Mead on it from its grid node to 1e-9 of a step, inside the disc and within two steps, as the 1-D `_peaks` refines on the continuous spectrum; without it, by a parabola through the logarithm of three samples per axis |
| Resolved, 2-D | Estimates matched one-to-one to the truths by least total distance (`scipy.optimize.linear_sum_assignment`); each within half the truths' smallest separation. On a line, `is_resolved` as today |

### 3.5 Output files (additions to `spec/data-001-formats.md`, the next minor schema version)

| File | Rows | Columns |
| :--- | :--- | :--- |
| `pattern.csv` (array_pattern stage) | one per taper | `taper`; `beamwidth_3db_azimuth_deg`, `beamwidth_3db_elevation_deg`; `beamwidth_18db_azimuth_deg`, `beamwidth_ratio_18db_3db` (azimuth cut); `beamwidth_first_null_azimuth_deg`, `beamwidth_first_null_elevation_deg`; `peak_sidelobe_level_db`; `processing_loss_db`. Elevation columns empty for a line (degrees in files, data-001 §5) |
| `source_count.csv` (snapshot_doa stage) | one per covariance kind per scan, and one with `scan` empty for the exact covariance | `scan`, `covariance_kind`, `criterion`, `n_sources` (empty when refused), `refused` (0/1), `smallest_eigenvalue_w` |
| `snapshot_doa.csv` (snapshot_doa stage) | `method = "truth"` rows once (`scan` empty), then one per method per source per scan | `scan`, `method` (a label), `source_index`, `direction_cosine_x`, `direction_cosine_z` (planar arrays only), `n_sources_given` |
| `pattern.png`, `snapshot_doa.png` | figures | the cuts per taper (a 2-D map for a plane); scan 0's spectra (2-D maps for a plane), truths marked |

### 3.6 W1 and W2: parameters, numbers, contracts and files (second PR)

| **Radar and array** | W1, W2 | From |
| :--- | :--- | :--- |
| `carrier_frequency_hz`, λ | 9.8 GHz, 30.5911 mm | scenario 001 |
| `bandwidth_hz` | **1.96e9** (B/f_c = 0.20) | scenario 001's S1, widened |
| `chirp_duration_s`, `prf_hz`, `sample_rate_hz` | 1.0e-3, 1.0e3, 1.0e6 | scenario 001's S1 |
| sweep rate α | 1.96e12 Hz/s | B/T |
| bistatic reach `c f_s/α` | **152.955 m** | stretch processing trades reach for bandwidth at a fixed intermediate-frequency (IF) sample rate |
| `n_pulses` | 16 | a static reflector, Doppler plays no part |
| `transmit_power_w`, `gain_tx_dbi` | 1.0e-3, 30.0 | a 0 dBm test-range transmitter |
| per-channel `gain_rx_dbi`, `noise_figure_db` | 20.0, 3.0 | scenario 006 |
| Array | 006's line, `n_rx` 16, `element_spacing_wavelengths` 0.5 | scenario 006 |
| `boresight_azimuth_deg`, `boresight_elevation_deg` | 0.0, 0.0; no roll (`boresight_roll_deg` is 016's R1, R2 key) | specified |
| `[receive_array] synthesis` | **`"wideband"`** | D85 |
| `[scans]` `duration_s`, `scan_period_s` | 20.0, 1.0: 20 scans | |
| `[scenario] seed` | 20261118 | |

| **Reflector and processing** | Value | Why |
| :--- | :--- | :--- |
| Reflector | `[[target]] position_enu_m` at 74.948 m slant (bistatic **149.896229 m** = c/(2 MHz)), azimuth 30° (W1) or 60° (W2), elevation 0, `rcs_dbsm` 0.0, at rest | an exact range bin at every bandwidth below (bin 980 of 1000 at 1.96 GHz); far field (2D²/λ = 3.92 m with D = N d = 0.24473 m, 006's aperture; 3.44 m with (N−1)d) |
| `[wideband] methods` | `["phase_only", "per_bin"]` | D86 |
| `[wideband] pointing_samples` | `[0, 500, 999]` (f_k = 10.78, 9.80, 8.82196 GHz) | the sweep's top, center and bottom |
| `[wideband] search_half_width_deg`, `coarse_step_deg`, `fine_step_deg` | 20.0, 0.01, 1.0e-4 | the pointing search: 4001 directions over θ₀ ± 20°, then 401 over ± 0.02° about the coarse peak; reproduces every read of the 600 001-point grid (§1.1) at a few thousand directions a sample |

**Derived numbers**, from the prototype, quoted verbatim, on the noiseless cube synthesised with
the per-element delay in `signal.py`'s own deramp kernel (no RVP term, below).

*Single-frequency squint* (fixed phase-only weights at f_c towards θ₀; scale-free in f/f_c):

| θ₀ | f/f_c − 1 | Beam pointing (closed form `asin(sin θ₀ f_c/f)`) | Gain at θ₀ | Apparent direction `asin(sin θ₀ f/f_c)` |
| :--- | ---: | ---: | ---: | ---: |
| 30° | +0.10 | 27.0357° (−2.9643°) | −2.4111 dB | 33.3670° (+3.3670°) |
| 30° | −0.10 | 33.7490° (+3.7490°) | −2.4111 dB | 26.7437° (−3.2563°) |
| 60° | +0.10 | 51.9335° (−8.0665°) | −8.4304 dB | 72.2937° (+12.2937°) |
| 60° | −0.10 | 74.2068° (+14.2068°) | −8.4304 dB | 51.2078° (−8.7922°) |

Gain is symmetric in ±f; pointing is not. Per-bin weights give 0.0000 dB and θ₀ at every f.
Coherent bandwidth: the phase-only gain at 30° falls to −3.0103 dB at f/f_c − 1 = ±0.11092375, a
total of **0.22184751**, against [16]'s "approximately 22 %" and its `1.77/(N sin θ₀)` = 0.22125;
nulls at ±2/(N sin θ₀) = ±0.25.

*The chain at B/f_c = 0.20* (compressed peak relative to a unit tone on an exact bin,
`n_pulses·n_samples`; range widths by the width contract below, which gives the unit tone 0.8843
bins against the exact Dirichlet crossing's 0.8845 (0.8859 at half power, −3.0103 dB; 0.8906
counting the points at or above −3.0 dB); angle widths of the compressed peak, steering sampled on
a 0.01° grid and the points at or above −3.0 dB counted, so ±0.01°, not acceptance items):

| Quantity | W1 (30°) phase only | W1 per bin | W2 (60°) phase only | W2 per bin |
| :--- | ---: | ---: | ---: | ---: |
| Compressed peak gain | **−0.7563 dB** (closed form, mean array factor over the sweep: −0.7563) | **+0.00e+00 dB** | **−2.2480 dB** (−2.2480) | **+0.00e+00 dB** |
| Range 3 dB width | 0.9197 bins | 0.8843 | 1.0099 | 0.8843 |
| Angle 3 dB width of the compressed peak | 7.6200° at 30.0000° | 7.3200° at 30.0000° | 14.8900° at 60.0100° | 12.9500° at 60.0000° |
| Sample 0 (f_k/f_c − 1 = +0.100000) | read at 33.3670° | 30.0000° | — | — |
| Sample 999 (−0.099800) | read at 26.7501° | 30.0000° | — | — |
| One channel alone (element 0, its beat off the bin) | −2.1113 dB | | −1.8320 dB | |

**For the user guide.** The compressed cell itself is narrowband at the sweep's mean frequency,
f_c + B/(2 n_samples) = 9.800980 GHz: a DOA on it reads 30.00331° (60.00993° at 60°). The squint
is in the beam's response per sample, not in the compressed snapshot's phases.

Phase-only compressed loss against bandwidth, 30° (60°): 2 MHz −0.0000 dB; 5 % −0.0474 dB;
10 % −0.1896 dB (−0.5678); 20 % −0.7563 dB (−2.2480).

*Narrowband synthesis limit.* The aperture transit time `(N−1)d/c` = 0.765306 ns. At end fire the
phase-only model is wrong at the end element by `π B·transit/2` at the band edge ("band mean" is the
dB of the mean array factor over the band, as the compressed loss). The contract below refuses a
narrowband synthesis past transit·B = 0.1; W1 and W2, at 1.5, use the wideband one:

| transit · B | B | Edge phase error | End-fire band-edge gain | Band mean |
| ---: | ---: | ---: | ---: | ---: |
| 0.001531 (006, on scenario 001's S1) | 2.00 MHz | 0.1378° | −0.0000 dB | −0.0000 dB |
| 0.1 | 130.67 MHz | 9.0000° | −0.0405 dB | −0.0135 dB |
| 0.5 | 653.33 MHz | 45.0000° | −1.0369 dB | −0.3368 dB |
| 1.5 (W1, W2: narrowband refused) | 1960 MHz | 135° | — | — |

*Element delays.* At 30°: τ₀ = +1.913265e-10 s, τ₁₅ = −1.913265e-10 s, span 382.6531 ps (the
element nearer the source, +x, hears it first). The wideband synthesis divided by today's
narrowband synthesis equals `exp(−j2π(f_k − f_c)τ_n)` to 1.61e-11.

*Residual video phase (RVP).* The repo's deramp kernel omits the RVP `−πατ²`. With it,
the element-dependent phase at sample k is `−2π(f_k + f_b)τ_n`: the per-sample frequency is the
**received** one, `f_k + f_b`, not the transmitted `f_k`, where f_b = 980 kHz at the reflector,
1.000e-4 of f_c (1.18e-3 rad at the aperture edge). Per-bin weights at `f_k` against data at
`f_k + f_b` read the reflector at `θ₀ + tan θ₀·f_b/f_c`, **0.00331°** at 30° and **0.00993°** at
60°, and lose AF(1 + f_b/f_c), **−2.277e-6 dB** and **−6.831e-6 dB**. A35 and A37 are stated on
the repo's kernel (no RVP term, so the per-bin weights are exact) with bounds that also hold if
the kernel gains the term: 0.02° and 1e-5 dB.

*Budget* (`received_power_w`, per channel, processed `P_r T N/(k T₀ F)`): the reflector
−118.2548 dBW, **64.7616 dB** over 16 chirps (006's 42.0115 dB at 17 560.7 m by the same formula).

**Contracts.** Steering, frame and weights are §3.4's (006 D13). What W1 and W2 add:

| Contract | Statement |
| :--- | :--- |
| Element delay | `element_delays_s(g, directions) = −p_n·u/c`, `(n_rx, n_directions)`, the **arrival** delay at element n relative to the phase center (an element nearer the source is early, negative); the compensating delay is `+p_n·u/c` |
| Wideband steering | `steering_vectors_wideband(g, directions, frequencies_hz)`, `(n_rx, n_directions, n_frequencies)`: `a_n(f) = exp(+j2π f p_n·u/c) = exp(−j2π f τ_n)`; at `f = c/λ` it is `steering_vectors(g, directions, λ)` |
| Wideband synthesis | `rx_delay_s` `(n_paths, n_rx)`: each path's kernel is evaluated per channel at bistatic range `R + c τ_n`, so delay, beat and residual phase all move; `rx_response_linear` then carries only non-geometric gain (ones by default). In the deramp, element n at sample k is `exp(−j2π f_k (τ + τ_n))` with `f_k` below |
| Deramped sample frequency | `deramp_sample_frequencies_hz(radar)` `= f_c + B/2 − α k/f_s`, one value per sample of the deramp kernel's fast-time axis, k = 0 … `n_samples_per_pri` − 1 (equal to `n_samples_per_chirp` in every FMCW config): the frequency **transmitted** at sample k by the down-sweep (the kernel's residual phase `−2π f_start τ` plus beat `2π α τ t` is `−2π f(t) τ`). The docstring says that the received frequency is `f_k + f_b`, the difference being the residual video phase the kernel omits (above) |
| Phase-only weights | `conventional_weights(steering_vectors(g, u₀, λ_c))`, `(n_rx, 1)`: one vector for every sample |
| Per-bin weights | `conventional_weights(steering_vectors_wideband(g, u₀, f_k)[:, 0, :])`, `(n_rx, n_samples)`: a vector per sample; `apply_weights(w, cube, axis=-1, bin_axis=1)` forms `y[m, k] = w_kᴴ x[m, k, :]`. With `bin_axis`, weights are `(n_rx, n_bins)` only (no beam axis: one look direction per call); the channel axis is removed and the bin axis keeps its place in the output. Without it, today's behaviour |
| Width at −3 dB | Range and angle widths are full widths at exactly −3.0 dB (D32). A range width is measured on a 64× zero-padded FFT of the beam's pulse-0 row, between the two crossings of −3.0 dB, each linearly interpolated in dB between the last point at or above it and the first below |
| Beam pointing, apparent direction | For a fixed phase-only beam at θ₀ on a line of spacing d = λ_c/2: the pattern at f peaks where `f sin θ = f_c sin θ₀`; a source at θ₀, swept by a phase-only steered beam at f, peaks at `asin(sin θ₀ f/f_c)`. Gain at θ₀: `|sin(Nψ/2)/(N sin(ψ/2))|`, `ψ = π sin θ₀ (f/f_c − 1)` [16] §II-A |
| Compressed loss | Through the phase-only beam the compressed peak is `20 log₁₀ |mean_k AF(f_k)|`, AF the real Dirichlet factor above (a centered line): the sweep is a window whose taper is the array factor |
| Narrowband limit | `synthesis = "narrowband"` is refused when `transit·B > 0.1` for any FMCW burst, transit = the largest pairwise element distance over c (`(N−1)d/c` for a line, the end-fire delay span; the diagonal for a square). The check lives in `scenario.py`'s array validation (`_check_array`), beside the FMCW-only rule, so a bad file fails at load |

**Output files** (additions to `spec/data-001-formats.md` through data-002's merged tables, the
next minor version):

| File | Rows | Columns |
| :--- | :--- | :--- |
| `wideband.csv` (wideband_array stage) | one per method per target per scan | `scan`, `target`, `method` (`phase_only`, `per_bin`), `peak_gain_db` (noiseless, re the ideal tone), `range_width_bins`, `angle_width_deg`, `apparent_first_deg`, `apparent_center_deg`, `apparent_last_deg` (azimuth from boresight at `pointing_samples`) |
| `wideband.png` | figure | per-sample read direction against f_k for both methods, and the compressed range profiles |

---

## 4. Core Decisions

### 4.1 D31 — geometries are constructors of `ArrayGeometry`, and a co-array has three numbers

**Choice.** Every new geometry is a function returning the existing `ArrayGeometry` (§3.1), which
`steering_vectors`, the synthesis and `estimate_doa` already take; a class per kind would have to be
taught to each (inferred). The functions take `uniform_linear_array`'s keywords, each signature in
D35's table. Nested, coprime and minimum-redundancy lines are integer marks on a grid of
`spacing_wavelengths`, centered on their mean so that their phase center is the origin, as the
line's is. Their order is the marks' order.

`difference_coarray` returns the distinct integer lags and their weights ω, refusing elements off
the x axis or off the grid (1e-6 of a step). `n_contiguous_lags` returns `2M_v − 1`. A co-array is
three numbers, not one, and the spec, the docstrings and the CSVs keep them apart: **distinct lags**
(Pal and Vaidyanathan's degrees of freedom), **contiguous virtual elements** (`2M_v − 1`) and
**resolvable sources** (`M_v − 1`), each in §3.3's co-array table; MUSIC uses only the third.

`minimum_redundancy_array(n_rx, …)` reads an in-repo table, n = 3..11, of restricted arrays:
n = 3..10 the lexicographically smallest optimum of an exhaustive hole-free search (the optima are
not unique: two for n = 5, three for 6, six for 7, two for 8, up to mirror; for n = 10 the search
finds no hole-free ruler of length 37 and its smallest of length 36 is [3] Table I's array),
n = 11 [3] Table I's array (optimal by Table I; lexicographic order not searched). The table beat
doatools' presets, which are not optimal: 35 and 41 long for n = 10 and 11 against Table I's 36
and 43. Moffet's printed redundancy R differs from its own definition `n(n−1)/2 / N_max` in three
rows (1.16, 1.30, 1.24 for 1.154, 1.279, 1.222); the table cites N_max, not R.

`exchange_permutation(geometry)` returns the permutation P with `p_{P(n)} = −p_n`, so that
`a* = P a`, or raises when an element has no mirror (an odd ring, every sparse line here). It beat
the reversal J, which is the mirror only on a line. `is_centro_symmetric` becomes "an exchange
permutation exists", and `forward_backward_average` uses P instead of the reversal: unchanged on a
line, so scenario 006 does not move, and now valid on a row-major square (P is the reversal) and
an even ring (P(n) = n + N/2 mod N).

### 4.2 D32 — pattern metrics: full widths at exactly the level, and one sidelobe definition

**Choice.** `array/pattern.py` evaluates the analytic array factor and finds each width by
root-finding at exactly the level asked, rather than reading a sampled plot, whose answer moves with
its grid. `level_db` is exact: a caller who wants half power passes `10*math.log10(2)` (§3.3 gives
both 16-line widths; A3 tests them). `beamwidth_rad` brackets the two crossings of `peak − level_db`
on a 20001-point cut and refines each by `scipy.optimize.brentq` to 1e-15 rad. Cuts are the array
frame's principal planes: every 008 beam is broadside, and a beam steered off both planes is out of
scope until a slice needs it.

**First nulls are sign changes** where the factor on the cut is real (§3.4). A bounded search for
the minimum of \|AF\| lost there: it stops 1e-9 to 2e-9 rad short, the minimum being V-shaped
(16-line uniform: 0.250655663217 against the closed form 0.250655662336).

**One sidelobe definition.** `peak_sidelobe_level_db` evaluates the pattern on the visible disc at
a 0.005 step (a line: its cut at 200001 points), takes the highest local maximum other than the
main lobe's through the same peak picker as the 2-D spectra, and refines it by Nelder–Mead to
1e-12. An elliptical exclusion zone lost: on a separable square the corners of the main lobe are
main lobe, which it counts as sidelobe (−24.5 dB for the 4 × 4 Taylor square, against −31.46 dB).

Tapers come from `dsp.window`; the square's is separable. A ring has no radial aperture to taper;
its established taper weights its phase modes, the beamspace of [11] (*unverified*), out of scope
with it (§4.10). A sparse line has no meaningful taper. Both are uniform only, and their sidelobes
(−7.90 dB, −5.6 to −6.1 dB) are taught as properties of the geometry.

**The Chebyshev floor moves from −45 to −30 dB.** `dsp.window("chebyshev")` refuses sidelobes above
−45 dB today (`_MIN_CHEBYSHEV_DEPTH_DB = 45.0`), which would refuse P1's taper. Its comment blames
end spikes; SciPy's `chebwin` warns (a `UserWarning`) that below 45 dB the equivalent noise
bandwidth stops growing with the attenuation, which matters to spectral analysis, not to a pattern.
The PSL is exact at every depth tried: to 9.2e-13 dB at −30 dB and 1.5e-12 dB at −10, −15, −20 and
−25 dB, n = 3..64. A floor still protects the taper's shape: at −30 dB no end weight exceeds the
center's for n ≤ 64 (at most 0.7815 of it), but it does by n = 96 (0.9529 at n = 80, 1.1249 at 96,
1.4697 at 128); at −25 dB it already does within n ≤ 64 (1.4769). Hence −30 dB, with that test.
`window` suppresses SciPy's warning for the `chebwin` call alone, inside `warnings.catch_warnings()`
with a comment saying why (`pyproject.toml` turns warnings into errors); its comment and docstring
(`(at most -45.0)`) are rewritten to −30 dB and this reason.

A taper's SNR cost is the existing `dsp.processing_loss_db`, already `−10 log₁₀((Σw)²/(N Σw²))`, the
taper efficiency in dB. A new `taper_efficiency_linear` lost, as it would write the relation twice;
spec 013's Taylor row quotes it (0.689 dB; main's copy, under 013's old number 007, as an "SNR
efficiency" of −0.689 dB; 0.688545 dB here).

### 4.3 D33 — count before you locate; five covariance kinds, one of them a negative result

**Choice.** A locating method is given a count from AIC or MDL on a stated covariance kind, not
the true count, which would hide that a coherent pair reads as one source (inferred).

`estimate_n_sources` (in `array/spectra.py`) implements §3.4's AIC and MDL, refuses a matrix whose
smallest eigenvalue is not positive (the logarithm is undefined) and a non-Hermitian one, and
returns the first argmin. `n_snapshots` is the true snapshot count, also after smoothing (the
smoothed subarrays are not independent); `forward_backward=True` takes Xu, Roy and Kailath's
penalties, and the stage sets it for `"forward_backward"` and `"fbss"`. [4] and [5] (*unverified*)
derive the penalties for raw and FB covariances only; no reference opened covers a smoothed one, which
is not a Wishart matrix, so counting on FSS and FBSS this way is this spec's choice, held by A10's
margins and A13's counts.

`CovarianceKind` becomes `"raw" | "forward_backward" | "fss" | "fbss" | "toeplitz"`; labels gain
the prefixes `fss_` and `toeplitz_`. `"fss"` smooths over subarrays of `n_subarray_elements` and
the method sees that subarray, as `"fbss"` does without the backward half. `"toeplitz"` replaces
each diagonal of the full array's covariance by its mean. What is refused, and why:

- `"fss"`, `"fbss"`, `"toeplitz"` off a uniform line, whose shift invariance they assume
  (`estimate_doa`'s `_spacing_wavelengths` test); `"forward_backward"` with no exchange permutation;
- `toeplitz_` with Capon, whose power on an indefinite average can be negative (Bartlett, MUSIC,
  root-MUSIC and ESPRIT take it); co-array MUSIC on any kind but raw (no `fss_coarray_music`).

**For the user guide.** **Toeplitz averaging is not a coherent-pair fix: it decorrelates C1's pair,
at a cost**, and the docstring, A11 and A14 say so. [8]'s abstract says redundancy averaging
decorrelates coherent signals but "bias may be introduced". On C1 it does both: Toeplitz MUSIC
resolves the pair in every scan, but on the exact covariance the average is indefinite (smallest
eigenvalue −5.33 σ²), has a spurious third eigenvalue 4.86 σ², and its MUSIC is biased by 0.0217 in
u, a sixth of a Rayleigh width, which no number of snapshots removes. On uncorrelated sources it
fails too (A15); spec 022 (§3.3, D98, its run T1) is the one place that explains why, with its
legitimate uses and the weighted fit that does better. It stays a kind, rather than being left out,
because the negative result is part of the lesson; nothing in the scenarios relies on it succeeding.

`[snapshot_doa]` gives either `n_sources` (an integer: S, D) or `count_kind` (§3.2; C1 uses
`"fbss"`). C1's baseline is the raw count, 1, checked as a count; raw MUSIC fails even when handed
the right count. A scan whose given count differs from the number of truths (0 included) scores
every method unresolved and is left out of the bias and RMSE; `snapshot_doa.csv`'s `n_sources_given`
records the count.

### 4.4 D34 — co-array MUSIC is spatial smoothing of the lag average, for uncorrelated sources only

**Choice.** Co-array MUSIC runs on the smoothed lag average `R_ss`, not on the direct augmentation
`R_DA` [2] eq. (6a), which is not positive semidefinite at finite snapshots (§4.10).

`coarray_covariance` forms the lag average and smooths it (§3.4) on the grid d of the smallest
distance between two elements, which it passes to `difference_coarray`; the virtual line is the
centered `M_v`-element line at spacing d (λ/2 in every 008 scene). Holes beyond the contiguous part
are dropped (coprime's ±8). `coarray_music` is `music_spectrum` on it with the virtual line's
steering, refusing `n_sources ≥ M_v`; `estimate_doa(method="coarray_music")` runs it on the raw
sample covariance and refuses every other kind. The smoothing here does not decorrelate: the
co-array's "signal" is the sources' powers, which act as one coherent vector, and smoothing builds
the rank back [1] Sec. IV-A. The sources must be uncorrelated: a correlated pair adds cross terms to
`R_ij` that depend on each element's position, not only on the lag, so the lag average stops being
the virtual line's covariance of uncorrelated sources (derived here, from no opened reference: on
nested (3, 3), two-source co-array MUSIC on the noiseless covariance of an equal-power coherent
pair at u = −0.2 and 0.3 misses by 0.026 in u (the larger of its two errors) at C1's relative
phase 0.6 rad, and by 0 to 0.25 as that phase varies, a peak lost near 5 rad; uncorrelated, by
0). A coherent pair on a sparse line is outside this slice.

### 4.5 D35 — snapshot-level scenes, the 2-D path, and where `array/doa.py` splits

**Scenes** are snapshots, not IQ (§2): a scan costs about a second (A25). A scenario with
`[snapshots]` and no `[[burst]]` is snapshot level, as one with `[sensor]` is plot level (scenario
011): it needs `[receive_array]` and `[[source]]`s, no site, receiver or `[[target]]`, and runs two
new stages, `array_pattern` and `snapshot_doa`, in `verify/array_pattern.py` and
`verify/snapshot_doa.py`. The IQ chain already accepts any geometry
(`fmcw_deramp_baseband(…, rx_response_linear=)` is built from `steering_vectors`), and
`Scenario.array` builds every kind; the `doa` stage keeps refusing arrays off the x axis.

**2-D** uses the 1-D spectra on a grid, not a new estimator: they take any steering matrix, so a
plane needs only its grid of directions. `direction_cosine_grid` returns unit vectors (nan outside
the visible disc) for `steering_vectors`; the existing `bartlett_spectrum`, `capon_spectrum` and
`music_spectrum` take the resulting steering matrix, and `spectrum_peaks_2d` picks `(u_x, u_z)`,
refined on the continuous spectrum when the stage passes `evaluate`. Root-MUSIC and ESPRIT stay
linear (they need a Vandermonde or shift structure the ring lacks). `estimate_doa` stays linear too;
the stage composes the 2-D path in about 40 lines. On a 1-D snapshot-level scene the stage passes
the batch's first snapshot as `snapshot`, the whole batch as `training`, and no noise power, so
`crb_std_direction_cosine` is nan and `amplitude` is `lstsq`'s minimum-norm fit (underdetermined for
seven sources on six sensors); `snapshot_doa.csv` holds neither (§3.5).

**The split** keeps every `array/` module under 500 lines (A26), where R10, the repo's module-length
rule, warns; it fails past 800. `array/doa.py` is 723 lines after refactor PR 2 (725 as `doa.py`
today) and this slice adds about 420. 008's PR first splits it, maths unchanged (its own commit;
architecture-002 moves `doa.py` whole), then adds:

| Module | Holds | Lines after 008 |
| :--- | :--- | ---: |
| `array/doa.py` | labels and kinds, `DoaEstimate`, `label_parts`, `steering_u`, `steering_derivative_u`, `estimate_doa` and its helpers, `is_resolved`, monopulse | ~480 |
| `array/spectra.py` | `bartlett_spectrum`, `capon_spectrum`, `music_spectrum`, `root_music`, `esprit`, `iaa_spectrum`, `spice_spectrum`; new `estimate_n_sources`, `direction_cosine_grid`, `spectrum_peaks_2d` | ~370 |
| `array/coarray.py` | new `coarray_covariance`, `coarray_music` | ~150 |
| `array/likelihood.py` | `deterministic_ml`, `crb_deterministic`, `resolution_snr_db`; new `alternating_projection` | ~240 |

`deterministic_ml` accepts one snapshot or a batch (shapes in the table below) and starts from
`alternating_projection`; it shares the sweep through a private helper that takes the snapshots, so
that for one snapshot every step is today's `|bᴴx|²/‖b‖²` arithmetic and scenario 006's golden
fingerprints do not move. The public `alternating_projection` forms `bᴴR b` directly from its
covariance and caps at 100 sweeps; `deterministic_ml` passes today's `_ML_SWEEPS` = 20 to the
helper. Both keep today's floor on `‖b‖²`, `1e-9 * snapshot.size` in today's code (`1e-9·n_rx`),
which is relative to `‖a‖² = n_rx` and independent of R. In `estimate_doa` deterministic ML runs on
`training` when given (C1), else on the snapshot (006).

**The public names this slice adds or widens**, each in one module:

| Module | Name and signature | New or widened |
| :--- | :--- | :--- |
| `array/geometry.py` | `uniform_rectangular_array(n_rx_x, n_rx_z, spacing_wavelengths, wavelength_m, *, boresight_azimuth_deg=0.0, boresight_elevation_deg=0.0)`; `uniform_circular_array(n_rx, radius_wavelengths, wavelength_m, *, …)`; `nested_array(n_inner, n_outer, spacing_wavelengths, wavelength_m, *, …)`; `coprime_array(coprime_pair, spacing_wavelengths, wavelength_m, *, …)`; `minimum_redundancy_array(n_rx, spacing_wavelengths, wavelength_m, *, …)` → `ArrayGeometry` | new |
| `array/geometry.py` | `difference_coarray(geometry, spacing_m) -> (lags, weights)`; `n_contiguous_lags(lags) -> int`; `exchange_permutation(geometry) -> NDArray[np.intp]`; `is_centro_symmetric(geometry)` on it | new; widened |
| `array/pattern.py` | `array_factor(geometry, weights, directions, wavelength_m) -> (n_directions,) complex`; `beam_pattern_db(geometry, weights, directions, wavelength_m)`; `beamwidth_rad(geometry, weights, wavelength_m, *, level_db=3.0, cut="azimuth")`; `beamwidth_first_null_rad(geometry, weights, wavelength_m, *, cut="azimuth")`; `peak_sidelobe_level_db(geometry, weights, wavelength_m)` | new |
| `array/spectra.py` | `estimate_n_sources(covariance, n_snapshots, *, criterion="mdl", forward_backward=False) -> int`; `direction_cosine_grid(n_grid_x, n_grid_z) -> (n_grid_z, n_grid_x, 3)`; `spectrum_peaks_2d(spectrum, directions, n_peaks, *, evaluate=None) -> (n_peaks, 2)` | new |
| `array/coarray.py` | `coarray_covariance(covariance, geometry) -> (M_v, M_v)`; `coarray_music(covariance, geometry, direction_cosine_x, n_sources, *, wavelength_m)` | new |
| `array/likelihood.py` | `alternating_projection(covariance, geometry, n_sources, *, wavelength_m, grid)`; `deterministic_ml(snapshots, geometry, n_sources, *, wavelength_m, grid)`, `snapshots` `(n_rx,)` or `(n_snapshots, n_rx)` | new; widened |
| `array/doa.py` | `CovarianceKind` + `"fss"`, `"toeplitz"`; `DoaMethod` + `"coarray_music"`; `estimate_doa`'s per-method count limits; `is_resolved` on `(n, 2)` | widened |
| `adaptive/covariance.py` | `forward_backward_average(covariance, permutation)`: it takes the exchange permutation, not the geometry (spec 007 §3.6.2), so `adaptive/` imports nothing from `array/`; `array/doa.py` passes `exchange_permutation(geometry)` | widened |
| `dsp.py` | `window("chebyshev", …)` floor −30 dB | widened |
| `verify/array_pattern.py`, `verify/snapshot_doa.py`; `figures.py` | stages `array_pattern`, `snapshot_doa`; `render_beam_patterns`, `render_direction_cosine_map` | new |

### 4.6 D84 — the steering vector is a delay, read at a frequency

Second PR, as are D85–D87. **Choice.** One wideband steering vector, a delay read at a frequency,
whose value at `f = c/λ` is `steering_vectors` (A28): the narrowband vector stays the one 006 and
the other specs use, and the wideband one is its parent, not a rival. `element_delays_s` is the
arrival delay, MATLAB's noun with arlpy's sign; both functions' contracts are §3.6's.

### 4.7 D85 — wideband truth is a per-element delay inside the kernel, opted into

**Choice.** A per-element delay inside the synthesis kernel, not today's per-channel phase: at a 20
% band the phase is a wrong truth, which would make the phase-only baseline pass, so a narrowband
synthesis is refused past transit·B = 0.1 (§3.6; 006 sits at 1.531e-3). `fmcw_deramp_baseband` and
`pulsed_baseband` pass `rx_delay_s=` through to `_synthesise` (§3.6's contract). The pipeline uses
it when `[receive_array] synthesis = "wideband"` (default `"narrowband"`, today's phase response, so
every existing config is unchanged). The cost is a kernel evaluation per path and channel instead
of one per path.

### 4.8 D86 — per-bin weights, and in a deramp the bins are the samples

**Choice.** Per-bin weights, not a separate true-time-delay beamformer. In the deramped chain
each fast-time sample was sent at one frequency `f_k`, so per-bin `conventional_weights` on
`steering_vectors_wideband` apply each element's true delay, exactly on the repo's kernel, which
omits RVP (§3.6). With short-time Fourier subbands, as arlpy's `broadband` and pyroomacoustics'
`far_field_weights` compute them, per-bin weights only approximate it. Here the bins are the samples
and the weights are applied before the range FFT, by `apply_weights(…, bin_axis=)`, the one widening
of `y = wᴴx`'s only home (013 D16). `deramp_sample_frequencies_hz` names the frequencies, as the
down-sweep's sign is a trap (CLAUDE.md: the generator relies on it).

The fractional-delay `delay_and_sum` is **not** built: W1 and W2 have no sampled-time wideband
path. The deramp makes the time domain a frequency domain, and the pulsed chain has no channel
axis (`scenario.py` refuses `[receive_array]` with a pulsed burst; 013 §5 step 7 adds it). A later
sampled-time path: baseline arlpy's whole-sample rounding, filter pyroomacoustics' 81-tap sinc.

### 4.9 D87 — two squints, and what each acceptance item means

**Choice.** Two names for the two quantities "squint" is said of, which differ in sign and in
size; one word for both would let an acceptance item check the wrong one (inferred).

| Name in this spec | Definition | Where measured |
| :--- | :--- | :--- |
| **beam pointing** | where a fixed phase-only beam steered to θ₀ peaks at frequency f: `asin(sin θ₀ f_c/f)` | the pattern of the weights, A29 (unit) |
| **apparent direction** | where a source at θ₀ is read by phase-only steering at f: `asin(sin θ₀ f/f_c)` | one deramped sample of the cube, A34 (scenario, the mechanism) |
| **compressed loss** | the coherent average of the gain over the sweep | the range-Doppler map of the beam, A34–A37 |

A beam that points low at the top of the band reads a source high there; both have the gain
`−2.4111 dB` at ±10 % and 30°. An item that says "squint" without one of these names is a defect.

### 4.10 Deliberately not built

| Not built | Why |
| :--- | :--- |
| Direct-augmentation MUSIC on `R_DA` [2] eq. (6a) | Not positive semidefinite for finite snapshots [1] Sec. I and Sec. IV-A remark 3; [2] Sec. III shows the same asymptotic error as smoothing, so one is enough |
| Counting sources on the co-array | S gives `n_sources`, so no count is needed. `R_ss`, like D33's smoothed covariances, is not a Wishart matrix and no criterion seen covers it; D33's choice is held by measured margins, and none were measured on `R_ss` |
| K-level and optimally nested arrays; general (holed) MRAs | Their co-arrays have holes; smoothing needs a filled line [1] Sec. IV-A |
| UCA beamspace (phase modes, UCA-ESPRIT, UCA-RB-MUSIC) [11]; 2-D root-MUSIC and ESPRIT | Element-space spectra on a grid carry the lesson; a beamspace slice can follow, and with it the ring's phase-mode tapers (D32) |
| A coherent pair on a sparse line | Co-array processing assumes uncorrelated sources (D34) |
| Element patterns, mutual coupling, a frequency-dependent element response | `array_factor` is isotropic, as 006; the perturbed manifold is spec 016's, its per-channel gain frequency-flat |
| IQ-level versions of the snapshot scenes; a planar `doa` stage | The snapshot model is 006's, verified there; A24 checks the chain on a plane |
| A true-time-delay beamformer | In the deramp, per-bin weights on the wideband vectors are one, exactly on the repo's kernel (D86) |
| `delay_and_sum` with a fractional-delay filter | No sampled-time path in W1, W2 (D86) |
| Wideband adaptive beamforming (space-time taps, frequency-domain MVDR) | A narrowband MVDR null fills across a wide band; it is an adaptive lesson for a later slice on 013's records |
| Co-array and multi-snapshot Cramér–Rao bounds | 006's deterministic bound stays; the sparse-array bound [2] Sec. IV is a later slice |
| SORTE (second-order statistic of the eigenvalues) and other counting rules | AIC and MDL are the baseline every benchmark carries |

### 4.11 Workstream boundary

The first PR claims:

```
config/scenario_008_{ula_patterns,coherent_pair,sparse_ula,sparse_nested,sparse_coprime,
                     sparse_mra,planar_ura,planar_uca}.toml                (with [verify])
a row in the Scenarios table of docs/README.md; CLAUDE.md "Where things are: maths" rows
spec/data-001-formats.md                  (§3.5's files and figures; next minor version)
src/radar_forge/array/geometry.py         (new constructors, co-array; is_centro_symmetric re-based)
src/radar_forge/array/pattern.py (new); array/doa.py, spectra.py, coarray.py, likelihood.py (split)
src/radar_forge/adaptive/covariance.py    (forward_backward_average takes the exchange permutation;
                                           toeplitz_average only if 007 has not landed)
src/radar_forge/dsp.py                    (the Chebyshev floor, its warning filter and docstring)
src/radar_forge/settings.py, scenario.py  (geometry kinds; snapshot-level scenes)
src/radar_forge/verify/array_pattern.py, snapshot_doa.py  (new); verify/__init__.py (imports)
src/radar_forge/figures.py                (render_beam_patterns, render_direction_cosine_map)
src/radar_forge/verify/stepper.py         (docstring: the new stages' [verify] keys)
scripts/regen_golden.py (FAST_SCANS), tests/data/golden/fingerprints.csv (new rows)
tests/test_{geometry,pattern,doa,spectra,coarray,likelihood}.py, test_covariance.py (FB),
tests/test_dsp.py (the floor)
```

The first PR consumes, never editing beyond imports: `array/beamforming.py`, `signal.py`,
`verify/doa.py` (006's `doa` stage: its imports follow the split), `adaptive/covariance.py`'s
`sample_covariance`, `spatial_smoothing` and `toeplitz_average` (007 owns the module). Spec 013
consumes `array/pattern.py` (architecture-002's build order); spec 015 quotes its beam metrics.

The second PR claims:

```
config/scenario_008_{squint_30deg,squint_60deg}.toml                   (with [verify])
spec/scenario-008-sparse-planar-arrays.md                                (deleted by this PR)
spec/architecture-002-packages.md and CLAUDE.md lines naming it       (deleted: its Status)
docs/README.md (this spec's row); CLAUDE.md "Where things are: maths" rows
spec/data-001-formats.md                  (§3.6's files, via data-002's merged tables)
src/radar_forge/array/geometry.py         (element_delays_s, steering_vectors_wideband)
src/radar_forge/array/beamforming.py      (apply_weights(bin_axis=) only)
src/radar_forge/signal.py (_synthesise(rx_delay_s=); generators' keyword; deramp_sample_frequencies_hz)
src/radar_forge/simulate/iq.py            (synthesise: synthesis = "wideband")
the settings and scenario readers         ([receive_array] synthesis and its refusal; [wideband])
src/radar_forge/verify/wideband_array.py  (new)
src/radar_forge/figures/                  (render_wideband, in the arrays family)
scripts/regen_golden.py, tests/data/golden/fingerprints.csv   (two rows)
tests/test_geometry.py, test_beamforming.py, test_signal.py, test_simulate_iq.py
```

It consumes, never editing: `dsp.py`, `detection.py`. It needs nothing from 016's second PR, which
widens the same files; the order is architecture-002's build order.

---

## 5. Build Sequence

Built in this order: steps 1–12 are the first PR, steps 13–18 the second (§1 says when each builds).

| Step | Module | What the step adds (acceptance) | Lines after (R10) | Notes |
| :--- | :--- | :--- | ---: | :--- |
| 1 | `array/doa.py` → `doa.py`, `spectra.py`, `likelihood.py` | the split, maths unchanged, its own commit; tests move | ~430, ~220, ~170 | Counts after the split alone (D35's table gives them after 008); names unchanged; 006's fingerprints unchanged |
| 2 | `dsp.py` | Chebyshev floor −45 → −30 dB (A7) | ~641 (637 on main) | SciPy's `chebwin` warning suppressed for that call alone; comment and docstring rewritten (D32) |
| 3 | `array/geometry.py` | URA, UCA, nested, coprime, MRA, `difference_coarray`, `n_contiguous_lags`, `exchange_permutation`; `is_centro_symmetric` on it | ~460 | From ~240 after refactor PR 2 |
| 4 | `adaptive/covariance.py` | `forward_backward_average(covariance, permutation)` | ≈ 345 with 007's (+5) | 007 owns the rest |
| 5 | `array/pattern.py` *(new)* | `array_factor` … `peak_sidelobe_level_db` | ~260 | |
| 6 | `array/spectra.py` | `estimate_n_sources`, `direction_cosine_grid`, `spectrum_peaks_2d` | ~370 | After steps 6–9 no module is past 500 |
| 7 | `array/doa.py` | kinds `"fss"`, `"toeplitz"`; `"coarray_music"`; trained ML; 2-D `is_resolved` | ~480 | |
| 8 | `array/likelihood.py` | `alternating_projection`; `deterministic_ml` on snapshots | ~240 | |
| 9 | `array/coarray.py` *(new)* | `coarray_covariance`, `coarray_music` | ~150 | |
| 10 | `settings.py`, `scenario.py` | `[receive_array]` kinds; `[[source]]`, `[snapshots]`, `[pattern]`, `[snapshot_doa]`; snapshot-level scenes | ~520, ~650 | Both already near or past 500; under 800 |
| 11 | `verify/array_pattern.py`, `verify/snapshot_doa.py` *(new)*, `figures.py` | the two stages, two renderers | ~430 together, ~550 | |
| 12 | `config/scenario_008_*.toml` | the eight configs with `[verify]`; golden rows; data-001; docs | — | `FAST_SCANS = 1` for the seven snapshot configs (P1 has one scan) |
| 13 | `array/geometry.py` *(widen)* | `element_delays_s`, `steering_vectors_wideband` (A27, A28) | ≈ 555 | ≈ 460 after step 3, + ≈ 15 (018), + ≈ 48 (016's second PR, before 008's at order 9), + ≈ 32 here (delays ≈ 12, wideband ≈ 20); ≈ 507 without 016's. Past 500 (R10 warns; A26's 500 is the first PR's), under 800; if the owner wants it under 500, the two wideband functions move to `array/wideband.py` with no other change |
| 14 | `array/beamforming.py` *(widen)* | `apply_weights(bin_axis=)` (A29–A31) | ≈ 640 | ≈ 630 after 013 and 016, + ≈ 10 |
| 15 | `signal.py` *(widen)* | `_synthesise(rx_delay_s=)`, the generators' keyword, `deramp_sample_frequencies_hz` (A32) | ≈ 780 | ≈ 740 after 017, 018, 019 and refactor PR 6 (architecture-002's ledger: 715 + 65 + 30 − 70), + ≈ 40 |
| 16 | `simulate/iq.py`, settings, `scenario.py` | the `synthesis` key and its refusal (A33); `[wideband]` | + ≈ 10; + ≈ 40, + ≈ 35 with 016's second PR | The ten synthesis lines land in `simulate/iq.py`, to which refactor PR 5 moves `synthesise`, `ScanIq` and `scan_iq` before 017 (architecture-002's "The refactor PRs" and "Build order"), so `pipeline.py` stays the pure chain under 800: with synthesis left in it, it would be ≈ 595 before Phase 6 and ≈ 855 after every spec (architecture-002's ledger). The settings and loader lines (`synthesis`, its refusal and `[wideband]` here; `boresight_roll_deg`, `[attitude]` and the source bearings in 016's) land on the `refactor(scenario)` split, as 019 and 017 assume: unsplit, settings and `scenario.py` are ≈ 900 and ≈ 915 in architecture-002's ledger |
| 17 | `verify/wideband_array.py` *(new)*, `figures/` *(widen)* | the `wideband_array` stage, W1 and W2 (A34–A37); `render_wideband` | ≈ 260, + ≈ 35 | Noiseless one-path cube per target; two beams; maps; the pointing search |
| 18 | `config/scenario_008_squint_*.toml` | the two configs with `[verify]`; golden rows; data-001; docs | — | The fast suite runs three scans each of W1 and W2: A39 |

---

## 6. Acceptance Criteria

Unit criteria live in the test files named; end-to-end ones in the `[verify]` tables of
`config/scenario_008_*.toml`, run by `tests/test_scenarios.py`. Monte Carlo items use §3.2's scan
generators, 200 scans; as in 006's `doa` stage, a fraction or RMSE is judged once 50 scans are
scored, and the full window is `slow` (A12–A14, A18, A19, A22, A23; A15 and A20 in their test
files). Their bounds sit outside the 99 % Clopper–Pearson interval of the measured fraction
(200/200: [0.9739, 1]; 0/200: [0, 0.0261]). The fast suite runs one scan of each snapshot config and
the pattern config: the `array_pattern` checks and the snapshot_doa stage's exact-covariance checks
(the `count_kinds`, `refused_kinds` and `resolved_methods` lists applied to the exact covariance)
run every time.

`[verify]` keys:

- **array_pattern**: `<taper>_` then `beamwidth_3db_rad`, `beamwidth_18db_rad`,
  `beamwidth_ratio_18db_3db`, `beamwidth_first_null_rad`, `peak_sidelobe_level_db` or
  `processing_loss_db` (each `[low, high]`, azimuth cut); `peak_sidelobe_level_max_db` with
  `compliant_tapers` and `baseline_tapers`. A nan width (a level not reached, §3.4) is checked by no
  S config.
- **snapshot_doa**: `count_kinds` with `count_correct_fraction_min`; `baseline_count_kinds` with
  `baseline_count_correct_fraction_max`; `refused_kinds` with `refused_fraction_min`;
  `resolved_methods` with `resolved_fraction_min` and `baseline_methods` with
  `baseline_resolved_fraction_max` (the `doa` stage's names and meaning); `<label>_bias_min`,
  `<label>_bias_max` (largest \|mean error\| over sources, direction cosine) and
  `<label>_rmse_max`, the RMSE pooled over every scored scan and source: sorted estimates against
  sorted truths on a line, §3.4's matched distance on a plane. The estimates are those
  `estimate_doa` returns, so a spectrum with fewer peaks than sources repeats its highest (an
  unresolved scan counts, with its large error); refused methods and scans given a wrong count are
  left out. This is what §3.3 quotes as "pooled".
- **wideband_array** (second PR): the keys A34–A37 name, `<quantity>_<bound>_<unit>`.

A27–A39 are the second PR's; A34–A37 are `config/scenario_008_squint_*.toml`'s `[verify]` keys,
the rest tests (the Where column). W1 and W2 are deterministic (noiseless cubes); for RVP see §3.6.

| # | Criterion | Bound (measured) | Why this tolerance | Where |
| :--- | :--- | :--- | :--- | :--- |
| A1 | Uniform 16-line: `beamwidth_3db_rad`, `beamwidth_first_null_rad`, `peak_sidelobe_level_db` against the Dirichlet closed forms; first nulls of the 6-line, the square and the ring against 2 asin(1/3), π/3 and the J₀ zero | rtol 1e-9 (0.110804463; 0.250655662336 against 2 asin(1/8) = 0.250655662336; −13.146831 dB; 0.679673818908, 1.047197551197, 0.622380425849 against 0.622380425848) | `brentq` to 1e-15 rad on a crossing or a sign change; a bounded search for the null's minimum would miss by 1e-9 rad (D32), so the null must be a sign change for this bound | `test_pattern.py`; P1 `uniform_*` ± 1e-6 rad, ± 1e-4 dB |
| A2 | Taylor and Chebyshev −30 dB 16-lines: the §3.3 rows, 18 dB widths and ratios | ± 1e-6 rad, ± 1e-4 dB (8.054969°, 21.685661°, −30.054603; 7.966881°, 21.420694°, −30.000000; ratios 2.179731, 2.178364) | refined optima; another optimiser lands within 1e-8 | `test_pattern.py`; P1 |
| A3 | `level_db` is exact: 3.0 gives 6.348628°, `10 log₁₀ 2` gives 6.358726° | rtol 1e-9 (difference 0.010098°) | the two conventions differ by ten times spec 013's old tolerance | `test_pattern.py` |
| A4 | **P1 baseline fails, current meets**: PSL ≤ −25 dB | uniform fails (−13.146831); Taylor (−30.054603), Chebyshev (−30.000000) meet | the requirement sits between them | P1 `peak_sidelobe_level_max_db`, `compliant_tapers`, `baseline_tapers` |
| A5 | Square and ring patterns: the §3.3 rows; the ring's first null and PSL against J₀ | ± 1e-6 rad, ± 1e-4 dB; ring against J₀ rtol 1e-4 (alias term 6.0e-05) | the ring is J₀ only up to its aliasing terms | `test_pattern.py`; D1, D2 `uniform_*` |
| A6 | PSL definition: on the 4 × 4 Taylor square the highest secondary local maximum, not the maximum outside an ellipse whose semi-axes are the principal cuts' first-null half-widths in direction cosine (0.745570 here) | −31.463238 dB (the ellipse reports a main-lobe corner, −24.5 dB) | D32; the ellipse figure is quoted to one decimal because it depends on the grid (−24.5187 and −24.5546 dB on two 801-point grids) | `test_pattern.py` |
| A7 | `dsp.window("chebyshev", n, sidelobe_level_db=-30.0)` accepted with no warning escaping (the suite turns warnings into errors); n = 3..64: \|PSL + 30\|, the edge maximum counted (n = 3), and end/center weight; −29.9 dB refused | ≤ 1e-9 dB (9.17e-13); ≤ 1.0 (0.7815) | what the floor protects (D32), tested where it holds | `test_dsp.py` |
| A8 | Co-array table of §3.3, the nested and coprime closed forms, the MRA table hole-free with lengths equal to [3] Table I | exact integers | counting | `test_geometry.py` |
| A9 | `exchange_permutation`: 4 × 4 square is the reversal; 16-ring is n + 8 mod 16; `\|a* − P a\|` at D1's two directions (0.2, ∓0.15); odd ring and the three sparse lines refused. FB restores a coherent pair at those directions, 10 dB each, the second turned by 0.6 rad, σ² = 1: square 459.3185, 1 → 446.0082, 14.3103; ring 327.7335, 1 → 300.4997, 28.2338 | ≤ 1e-12 (1.09e-15); eigenvalues rtol 1e-6 | a permutation is exact; the error is round-off in the exponent | `test_geometry.py`, `test_covariance.py` |
| A10 | `estimate_n_sources` on the §3.3 exact covariances, K = 100: C1 raw 1, FB 2, FSS 2, FBSS 2 by MDL **and** by AIC (`criterion="aic"`); D1 square 2; the 16-line on D1's sources 1; indefinite and non-Hermitian matrices refused | exact counts; MDL margins ≥ 20 (66.775, 32.236, 43.749, 23.026) | margins far above round-off; AIC is checked on exact covariances only, since at K = 100 it overcounts in 6 to 19 of 200 scans (§3.3) | `test_spectra.py` |
| A11 | **Toeplitz, exact (negative)**: C1's Toeplitz average has smallest eigenvalue −5.329718 σ² and third 4.857717 σ²; MUSIC(2) on it errs by ±0.021737 while FB, FSS and FBSS MUSIC err by ≤ 1e-7 | eigenvalues and the Toeplitz error rtol 1e-6; others ≤ 1e-7 (3.6e-10, 8.9e-10, 8.9e-10) | the refined peak of an exact MUSIC spectrum sits at the floating-point floor near 1e-9, so 1e-7 is two decades above it and five below the Toeplitz error | `test_doa.py` |
| A12 | **C1 baseline fails**: raw MDL count correct; raw MUSIC with the FBSS count | ≤ 0.05 (0.000); ≤ 0.05 (0.000) | 99 % interval of 0/200 | C1 `baseline_count_*`, `baseline_*` |
| A13 | **C1 current**: FB, FSS, FBSS counts correct; FSS-MUSIC, FBSS-MUSIC, deterministic ML resolved; deterministic ML RMSE | ≥ 0.95 (1.000 each); ≥ 0.95 (1.000 each); `deterministic_ml_rmse_max` 0.0015 (pooled 0.000658) | 99 % interval of 200/200; the RMSE bound is 2.3 × the measured value, which a 400-error estimate (relative standard error about 4 %) never reaches by chance and a broken estimator (raw MUSIC: 0.43) far exceeds | C1 `count_*`, `resolved_*` |
| A14 | **C1 Toeplitz (negative)**: refused by MDL; Toeplitz-MUSIC biased while FBSS-MUSIC is not | refused ≥ 0.95 (1.000); `toeplitz_music_bias_min` 0.015 (0.021792); `fbss_music_bias_max` 0.002 (0.000104) | the exact bias is 0.021737; FBSS's is finite-K only | C1 `refused_*`, `<label>_bias_*` |
| A15 | Toeplitz on two uncorrelated sources at C1's directions, 10 dB each, K = 100, the §3.2 scan generators, **at 200 trials**: covariance error reduced, MUSIC worse, indefinite often | Frobenius ratio ≤ 0.6 (0.5259); MUSIC RMSE ratio ≥ 2 (4.4–4.7); indefinite fraction ≥ 0.35 (0.48; 99 % interval [0.388, 0.573]) | D33's negative result on independent waveforms, measured (spec 022 §3.3 explains it); the ratio bound holds at 200 trials, not at fewer | `test_doa.py`, slow |
| A16 | `alternating_projection` on C1's exact raw covariance (grid 4096): (0.099121, 0.224121), reached in 8 re-placement sweeps after the initial one, the 8th moving none; `deterministic_ml` on the same reaches the truth; one snapshot unchanged | grid points exact; ≤ 1e-7 (9.5e-10, 4.0e-10, 1.6e-9 with `tr(P_A R)` by QR, pseudo-inverse and normal equations); 006's golden rows rtol 1e-9 | three equivalent evaluations of the cost land 1e-9 apart, the floating-point floor; 1e-7 sits above it as A17's bound does | `test_likelihood.py`; `test_scenarios.py` |
| A17 | Co-array, exact covariances (σ² = 1, unit-power uncorrelated sources): `R_ss = R_DA²/M_v` for S's seven sources; on each sparse line, seven sources and `M_v − 1` sources (11, 7, 13) at the **asymmetric** `linspace(−0.7, 0.8, n)` found, and `M_v` refused. The asymmetric sets catch a reversed lag sign, which the mirror-symmetric S scenes cannot see | ≤ 1e-13 (≤ 2.7e-15); errors ≤ 1e-7 (seven: 5.3e-9, 1.6e-9, 4.8e-9; `M_v − 1`: 6.8e-9, 1.6e-9, 5.8e-9); a reversed lag sign errs by 0.0998–0.1002 | [1] Theorem 2; the refined peak's floating-point floor near 1e-9 | `test_coarray.py` |
| A18 | **S0 baseline fails**: on the 6-line, MUSIC and co-array MUSIC refuse 7 sources, Bartlett and Capon do not resolve them | resolved ≤ 0.05 (0.000 for all four) | `n_rx − 1` = `M_v − 1` = 5 | S0 `baseline_*` |
| A19 | **S1–S3 current**: co-array MUSIC resolves all seven; its RMSE | ≥ 0.95 (1.000 each); `coarray_music_rmse_max` 0.0125 (0.00682, 0.00829, 0.00585) | 1.5 × the worst measured | S1–S3 `resolved_*` |
| A20 | Nested (3, 3), seven uncorrelated sources at `linspace(−0.45, 0.45, 7)` (0.15 apart), 10 dB each, K = 1000, 200 trials with the §3.2 scan generators: co-array MUSIC resolves, the array's own beams do not | ≥ 0.95 (1.000); Bartlett ≤ 0.05 (0.000); Capon ≤ 0.5 (0.330; interval [0.247, 0.422]) | the baseline failing on the same sensors | `test_coarray.py`, slow |
| A21 | Cone ambiguity: the 16-line's steering vectors at (0.2, ∓0.15) are identical; one signal eigenvalue; MDL 1 | 0 difference (0.0); exact | a line sees `u_x` only | `test_spectra.py` |
| A22 | **D1**: exact covariance — Bartlett one peak at (0.2, 0.0), Capon (0.2, ±0.1449) and MUSIC (0.2, ±0.15) resolve; Monte Carlo — MDL correct, Bartlett, Capon, MUSIC resolved, 2-D peaks refined on the continuous spectrum | MDL ≥ 0.95 (1.000); Bartlett ≤ 0.05 (0.000); Capon, MUSIC ≥ 0.95 (1.000, RMS 0.00669, 0.00411) | 99 % intervals; the RMS does not depend on where the truths sit on the grid (0.00698, 0.00417 off it) | `test_spectra.py`; D1 |
| A23 | **D2**: exact covariance — Bartlett's second peak (0.397, 0.2382) at −7.169 dB (refined, over the refined main peak), 0.17148 from the weak source (its grid node 0.4614 from the strong one, the J₀ ring at 0.4879): a ghost; Capon and MUSIC find (0.25, 0.15); Monte Carlo as A22 | Bartlett ≤ 0.05 (0.000; its nearest estimate misses by 0.1592 at least, 0.1725 at the median, against 0.14577); Capon, MUSIC ≥ 0.95 (1.000, RMS 0.00149, 0.00140) | the weak source is 2.1 dB below the ring; the miss is thin but stable in every scan | `test_spectra.py`; D2 |
| A24 | IQ chain on a plane: today's per-channel synthesis test (`test_array.py`, "each channel of a noiseless cube is the paths times their responses") parametrised over the 4 × 4 square's and the 16-ring's `steering_vectors` responses: the one-path cube equals the one-channel cube times the steering vector | relative ≤ 1e-12 (0.0) | the same arithmetic as today's test; the new part is only that a planar geometry composes, so it is a parametrisation, not a new test | `test_geometry.py` |
| A25 | Stage outputs and cost: §3.5's files with their columns; the eight configs' fingerprinted scans together | ≤ 10 s (prototype: C1 0.57, S 0.07–0.65, D1 1.0–1.9, D2 0.75–1.2 s a scan, the upper figures with continuous 2-D refinement on a loaded machine; a 2-D PSL 0.3–1.6 s) | the fast suite's budget | `test_scenarios.py` |
| A26 | R10 and the split: no `array/` module past 500 lines; every name of `doa.py`'s `__all__` importable from its new module; scenario 006's configs pass their `[verify]` tables and fingerprints | as stated | D35 | `test_conventions.py`, `test_scenarios.py` |
| A27 | `element_delays_s` at 30°: τ₀ = +1.913265e-10 s, τ₁₅ = −1.913265e-10 s; `exp(−j2π f τ)` equals the steering vector at f | rtol 1e-12; ≤ 1e-14 (3.64e-15) | closed form | `test_geometry.py` |
| A28 | `steering_vectors_wideband` at f = c/λ equals `steering_vectors`; shape `(n_rx, n_directions, n_frequencies)` | ≤ 1e-14 (3.62e-15) | phases up to 2π·8 at d = λ/2 | `test_geometry.py` |
| A29 | **Beam pointing** of fixed phase-only weights, 30°: 27.0357° at f/f_c = 1.1, 33.7490° at 0.9; gain at 30° −2.4111 dB at both; 60°: 51.9335°, 74.2068°, −8.4304 dB; per-bin weights 0.0000 dB | ±1e-4° (search grid); ±1e-4 dB; ≤ 1e-12 dB | closed forms of §3.6 | `test_beamforming.py` |
| A30 | Coherent bandwidth: phase-only gain at 30° is −3.0103 dB at f/f_c − 1 = ±0.11092375; total within 0.01 of [16]'s 0.22125 | 1e-6 on the root; 0.01 (0.22184751) | [16]'s rule is approximate (N ≥ 8) | `test_beamforming.py` |
| A31 | `apply_weights(w, cube, bin_axis=1)` equals the per-sample loop `w[:, k]ᴴ x[:, k, :]`; with all columns equal it equals today's `apply_weights(w[:, 0], cube)` | rtol 1e-12 | the same sums | `test_beamforming.py` |
| A32 | Wideband synthesis: per channel, wideband over narrowband equals `exp(−j2π(f_k − f_c)τ_n)`; `deramp_sample_frequencies_hz` gives 10.78, 9.80, 8.82196 GHz at samples 0, 500, 999 of the 20 % chirp | ≤ 1e-10 (1.61e-11); rtol 1e-12 | phases of order 2π f τ ≈ 60 rad | `test_signal.py` |
| A33 | Narrowband refusal at load: `synthesis = "narrowband"` with transit·B > 0.1 on any FMCW burst raises (W's 1.5); 006's 1.531e-3 loads | as stated | D85, §3.6 | `test_geometry.py`, beside the FMCW-only array rule's test (`test_the_loader_refuses_an_array_off_fmcw_and_aircraft_b_without_one`, in `test_array.py` until refactor PR 2 renames the file) |
| A34 | **W1 finding**: phase-only compressed peak; and, as the mechanism (one deramped sample, not a task that fails), the apparent direction at samples 0 and 999 | ≤ −0.70 dB (−0.7563, closed form −0.7563); ≥ 33.2° and ≤ 26.8° (33.3670°, 26.7501°) | deterministic; 0.05 dB and 0.05° under the closed forms | W1 `phase_only_loss_min_db = 0.70`, `apparent_direction_error_min_deg = 3.2` |
| A35 | **W1 current**: per-bin compressed peak; every pointing sample reads 30° | \|·\| ≤ 1e-5 dB (0.00e+00); ≤ 0.02° (0.0000°) | exact on the repo's kernel; with the RVP term the per-bin weights would be 2.277e-6 dB and 0.00331° off (§3.6) | W1 `per_bin_loss_max_db = 1e-5`, `per_bin_pointing_error_max_deg = 0.02` |
| A36 | **W2 baseline**: phase-only compressed peak; range width | ≤ −2.0 dB (−2.2480); ≥ 0.95 bins (1.0099 against 0.8843) | deterministic; the width bound leaves room for the interpolation rule | W2 `phase_only_loss_min_db = 2.0`, `phase_only_range_width_min_bins = 0.95` |
| A37 | **W2 current**: per-bin peak and range width (§3.6's rule: exactly −3.0 dB, crossings interpolated in dB, 64× padding); every pointing sample reads 60° | ≤ 1e-5 dB (0.00e+00); 0.8843 ± 0.001 bins (0.8843; exact Dirichlet crossing 0.8845); ≤ 0.02° (0.0000°) | the unit tone's width under one stated rule; RVP as A35 (6.831e-6 dB, 0.00993°) | W2 `per_bin_loss_max_db = 1e-5`, `per_bin_range_width_bins = [0.8833, 0.8853]`, `per_bin_pointing_error_max_deg = 0.02` |
| A38 | 006's configs pass their `[verify]` tables and golden fingerprints unchanged under the default `synthesis = "narrowband"` | as stated | D85 | `test_scenarios.py` |
| A39 | Cost: the fast suite's runs of W1 and W2, three scans each, together | ≤ 1.5 s (prototype: 0.07–0.13 s a scan, two runs on a loaded machine: about 0.8 s at worst before the stage's CSVs and figures) | a share of the fast suite's budget: 6 s with 016's R1 and R2 (≤ 4.5 s), split by the prototypes' worst cases, 0.8 s and 2.4 s (022 A19 takes 10 s for its own) | `test_scenarios.py` |

---

## References

.. [1] P. Pal and P. P. Vaidyanathan, "Nested arrays: A novel approach to array processing with
       enhanced degrees of freedom," *IEEE Trans. Signal Process.*, vol. 58, no. 8,
       pp. 4167-4181, Aug. 2010 (Sec. III-B, eq. (4), (7), (12), Theorem 2, Sec. IV-A).
.. [2] M. Wang and A. Nehorai, "Coarrays, MUSIC, and the Cramér-Rao bound," arXiv:1605.03620v2,
       Dec. 2016, doi:10.1109/TSP.2016.2626255 (Sec. II, eq. (5), (6a), (6b), (7), (24), Fig. 1).
.. [3] A. T. Moffet, "Minimum-redundancy linear arrays," *IEEE Trans. Antennas Propag.*,
       vol. AP-16, no. 2, pp. 172-175, Mar. 1968 (Sec. II, Table I).
.. [4] M. Wax and T. Kailath, "Detection of signals by information theoretic criteria," *IEEE
       Trans. Acoust., Speech, Signal Process.*, vol. 33, no. 2, pp. 387-392, Apr. 1985.
.. [5] G. Xu, R. H. Roy and T. Kailath, "Detection of number of sources via exploitation of
       centro-symmetry property," *IEEE Trans. Signal Process.*, vol. 42, no. 1, pp. 102-112, 1994.
.. [6] T.-J. Shan, M. Wax and T. Kailath, "On spatial smoothing for direction-of-arrival
       estimation of coherent signals," *IEEE Trans. Acoust., Speech, Signal Process.*, vol. 33,
       no. 4, pp. 806-811, 1985.
.. [7] S. U. Pillai and B. H. Kwon, "Forward/backward spatial smoothing techniques for coherent
       signal identification," *IEEE Trans. Acoust., Speech, Signal Process.*, vol. 37, no. 1,
       pp. 8-15, 1989.
.. [8] D. A. Linebarger and D. H. Johnson, "The effect of spatial averaging on spatial
       correlation matrices in the presence of coherent signals," *IEEE Trans. Acoust., Speech,
       Signal Process.*, vol. 38, no. 5, pp. 880-884, May 1990.
.. [9] I. Ziskind and M. Wax, "Maximum likelihood localization of multiple sources by
       alternating projection," *IEEE Trans. Acoust., Speech, Signal Process.*, vol. 36, no. 10,
       pp. 1553-1560, Oct. 1988.
.. [10] H. L. Van Trees, *Optimum Array Processing* (Part IV of *Detection, Estimation, and
        Modulation Theory*), Wiley, 2002, ch. 2 (arrays and spatial filters), ch. 3 (synthesis of
        linear arrays), ch. 4 (planar arrays and apertures).
.. [11] C. P. Mathews and M. D. Zoltowski, "Eigenstructure techniques for 2-D angle estimation
        with uniform circular arrays," *IEEE Trans. Signal Process.*, vol. 42, no. 9,
        pp. 2395-2407, 1994.
.. [12] M. Wang, doatools.py, https://github.com/morriswmz/doatools.py, v0.2.1 (MIT):
        `estimation/source_number.py` (`aic`, `mdl`), `model/arrays.py`, `estimation/coarray.py`.
.. [13] MathWorks, Phased Array System Toolbox documentation, R2026b: `beamwidth`,
        `sidelobelevel`, `aictest`, `mdltest`, `spsmooth`, `phased.ElementDelay`,
        `phased.TimeDelayBeamformer`, `phased.WidebandCollector` (names and conventions only;
        proprietary).
.. [14] J. Hodge, Phased-Array-Antenna-Model (package `phased-array-modeling`),
        https://github.com/jman4162/Phased-Array-Antenna-Model, v1.5.0 (MIT):
        `wideband.compute_beam_squint`.
.. [15] LCAV, pyroomacoustics, https://github.com/LCAV/pyroomacoustics, v0.10.1 (MIT):
        `Beamformer.far_field_weights` (which shifts `proj` by its maximum, a causal reference),
        `utilities.fractional_delay`.
.. [16] H. Beshary and A. Niknejad, "Spatial IDFT for squint-free massive arrays,"
        arXiv:2305.19559v2, 2023, §II-A "Coherent Bandwidth limitation" (equations unnumbered;
        cited by section).
.. [17] arlpy, `arlpy.bf`, v1.9.3, https://github.com/org-arl/arlpy (BSD-3-Clause):
        `steering_plane_wave`, `broadband`, `delay_and_sum`.
