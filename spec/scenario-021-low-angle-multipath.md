# Scenario 021 — Low-angle multipath: a helicopter over the sea, its image, and height from a reflection model

## Read this first

A radar 20 m above a calm sea must find a helicopter's height, 50 m, closing 12 to 8 km, from the
elevation its vertical **array** of 8 channels measures. The direct echo and the helicopter's
**image**, its mirror 50 m below the surface, are **coherent** (one waveform; amplitude ratio and
phase set by the geometry) and 0.53–0.80 of a **Rayleigh width** (the array's resolution) apart: a
search for one direction points between them, at the sea. The idea: the sea is a known mirror, its
**reflection coefficient** Γ ≈ −1 at grazing (P.527-6 sea water). With the geometry, Γ fixes the
image for a guessed height: two directions become one height, fitted by maximum likelihood (ML).

Each of 200 **scans** gives six estimators one **snapshot**, the 8 channels in the map cell where
the echo peaks; 196 are **scored**, the channels' sum detecting the target:
- **Baseline** `music`, MUSIC's textbook search for one direction: a median 49.9 m off, at the sea,
  noise or none (A11 in §6: more than 10 m off on at least 90 % of scored scans; 0.980).
- Baselines short of the bound (five-seed medians; A13 floors): `fb_music`, `fbss_music` (two-ray
  MUSIC after rank-restoring averaging) and `deterministic_ml` (ML of two free rays) 0.37–0.44 m
  (≥ 0.1 m); `multipath_ml_free_image` (image tied to the height, amplitude free) 0.18 m (≥ 0.05 m).
- **Current**, built here, `multipath_ml` with Γ modelled: median 0.0032 m. A12: within 1 m on at
  least 90 % of scored scans (0.944), larger errors **slips** of whole **lobe periods** (6–9 m of
  height; the likelihood nearly repeats). The **Cramér–Rao bound** (CRB, the least RMS error an
  unbiased estimator has; median 0.0049 m) bounds the RMS, not the median. A14: RMS(error/bound)
  off the slips in 0.8–1.25 (1.016); above, errors past the bound; below, a loose bound.
- **Build** (§5), one PR, after 008 (the array's likelihood module), 009 (the coast, pulsed radar
  and transmit propagation factor) and the refactor PRs that make its packages: the sea's reflection
  model, `multipath_ml` and its bound, `[surface]` (the sea) and the `height_finding` stage. A run
  writes `height.csv` and `height.png`; A8, A9 and A11–A14 judge it.
- **Edges:** unscored scans: empty estimates; §3.2 refuses a sea beside a bistatic receiver or 009's
  parabolic-equation `profile`, without a site height, off P.527's range, or on a curved earth.

## 1. Status & Purpose

**Status: specified, not implemented.** Order 5–8 of `spec/architecture-002-packages.md` §4: after
008, 009 and refactor PRs 2 (`propagation/`, `array/`), 4 (`settings/`), 5 (`simulate/iq.py`) and 7
(`figures/`), on the built Phase 5 clarity pass (`verify/`, scans). It depends on spec 009 (its P1
site and pulsed radar, the `propagation_factor_tx_linear` keyword on `line_of_sight_paths`, D36's
definition of F, and the flat-conductor numbers of its A16); on spec 008 (the split of
`array/doa.py`, which creates `array/likelihood.py`; the `"ura"` geometry kind, whose one-column
form is a vertical line; `exchange_permutation`; its coherent pair C1, one Rayleigh width apart,
which scenario 006 also resolves); and on scenario 006's `doa` stage for the chip and its peak-cell
snapshot, which `verify/doa.py` forms. It needs nothing from specs 007, 010, 012, 017–020 or 022;
the second PRs of 016 (array attitude) and 008 (wideband steering) are disjoint.

| Word | Meaning |
| :--- | :--- |
| scan, stage, bin, cell, chip, snapshot | A scan is one look at the scene; a stage is one step of a run (`[verify] stages`), which writes its own files. The range-Doppler map has range bins of 119.917 m bistatic and rate bins of 0.238993 m/s; a cell is one of each. A detection's chip is the map cropped around it; its peak cell is the strongest, and the snapshot is that cell's value on each channel, as `verify/doa.py` forms it |
| array frame, phase centre, steering vector, beam, Rayleigh width | The array frame has x along the face, y boresight, z up; element positions p_n are about the phase centre, the array's origin. A plane wave from a direction û reaches element n with phase e^{+jk p_n·û}, k = 2π/λ: its steering vector (`steering_vectors`). The beam here is the channels' sum. The Rayleigh width, λ/(N d) in sin ε for N elements d apart, is 0.015625 |
| coherent pair, MUSIC, FB, FBSS, deterministic ML | Two arrivals of one waveform: their covariance (the channels' second moments) has rank one. MUSIC finds directions orthogonal to the covariance's noise eigenvectors [4]; forward-backward (FB) averaging and forward-backward spatial smoothing (FBSS, over subarrays) restore the rank [10], [11]; deterministic maximum likelihood (ML) fits directions with free complex amplitudes [5] |
| image, image path, specular point, grazing angle ψ | Over a flat mirror the reflected ray seems to come from the target's image, as far below the surface as the target is above. It leaves the sea at the specular point, at the grazing angle ψ to the surface. The image path is that ray as one more row of `PropagationPaths`, the repo's record of echoes (D90) |
| permittivity ε_c, Fresnel coefficient Γ, roughness r, divergence D, reflection product ρ′ | Sea water's complex relative permittivity (P.527-6) sets the smooth flat sea's reflection coefficient Γ (Fresnel's formula, ≈ −1 at grazing). Ament's roughness factor r ≤ 1 and the Earth's divergence factor D ≤ 1 shrink it; ρ′ = rDΓ is what the image carries (§3.4) |
| F, F_T, two-ray factor, PE | F, the pattern-propagation factor, is the field over the same antenna's free-space field on its axis (009's D36): two rays, F ≤ 2. F_T is the transmit leg's. The two-ray factor computes it from the direct and reflected rays; spec 009's parabolic equation (PE) computes it by marching the field in range |
| composite steering vector a_c, height estimate, lobe period P, slip | a_c is the snapshot's shape for a target at height h: the direct steering vector plus ρ′ times the image's, delayed by the image leg's extra path (§3.4). A height estimate is ĥ = z_c + R_R sin ε̂ from a direction, or the h whose a_c best fits. P = λx/(2z_c), x the ground range and z_c the phase centre's height (20 m), is the change in h that turns the direct-to-image phase by 2π; the likelihood over h then nearly repeats, since that phase dominates and only the aperture's curvature tells the peaks apart (D93), so a slip, an error of a whole number of P, lands on another of them |
| SNR, CRB, RMS, straddle, Swerling 0, dBsm, CA-CFAR, Pfa, LFM, PRI, DFT, ppt, ENU, Wilson interval, v1 | Signal-to-noise ratio; the deterministic Cramér–Rao bound (Stoica and Nehorai [5] eq. (4.1)); root mean square; the loss when the echo falls between bins; a steady radar cross-section, in dB relative to 1 m²; cell-averaging constant-false-alarm-rate detection at a probability of false alarm; linear frequency modulation; pulse repetition interval; discrete Fourier transform; parts per thousand of salt; east-north-up coordinates at the site; a binomial confidence interval for a fraction; this spec's first version |

| Section | What it fixes |
| :--- | :--- |
| §1.1 Upstream inspiration | What each method is taken from, and which is baseline or current |
| §2 Overview & Geometry | The coast, the array, the target and its image, the chain |
| §3 Parameter Matrix | Every number, the budgets, the contracts, the public names, the output files |
| §4 Core Decisions | D89–D94: the convention, the image as a path, sea water, the two-ray factor, the likelihood, the scene |
| §5 Build Sequence | What is new, what is widened, line counts |
| §6 Acceptance Criteria | Closed forms, 009's PE, the baseline failing and the current method succeeding |

### 1.1 Upstream inspiration

| Upstream | What it is | What radar-forge takes | Licence | Baseline or current |
| :--- | :--- | :--- | :--- | :--- |
| Blake, NRL Report 7098 (1970) [1] | Machine plotting of radar vertical-plane coverage: the pattern-propagation factor over a smooth or rough, flat or curved sea | F, eqs. (3)–(9); the flat path difference, eq. (10); the reflection product ρ′ = rDρ₀, eq. (5); Ament's roughness factor, eq. (20); the Fresnel coefficients, eqs. (29)–(30), with ε_c = ε₁ − j60σλ, eq. (31) | U.S. Government report, "approved for public release and sale" | **Current** (the surface model) |
| ITU-R P.527-6 (09/2021) [2] | Electrical characteristics of the surface of the Earth | sea-water complex permittivity, Annex 1 §5.1.2, eqs. (14)–(27), with the pure-water terms (8)–(13); validity −4 to 40 °C and 0 to 40 ppt (§5.1) | ITU publication, all rights reserved: the model is implemented, no text is copied | **Current** |
| METU PhD thesis, "Low altitude radar wave propagation modelling" (2007) [3] | Two-ray and divergence modelling | Kerr's closed-form divergence factor, eq. (3.15); the Fresnel coefficients (A.18)–(A.20) as a cross-check of [1] | university thesis, read only | **Current** (D) and cross-check |
| Schmidt (1986) [4] | MUSIC | the existing `music_spectrum`, one source, on the snapshot's rank-one covariance | paper, in `doa.py` (`array/spectra.py` after 008) | **Baseline** (fails) |
| Shan, Wax & Kailath (1985) [10]; Pillai & Kwon (1989) [11] | Spatial smoothing and forward-backward averaging for coherent signals | the existing `forward_backward_average`, `spatial_smoothing`, then `music_spectrum` with two sources: 008's coherent-pair fix, nothing new | papers, in `array.py` (`adaptive/covariance.py` after refactor PR 1) | **Baseline** (succeeds coarsely) |
| Stoica & Nehorai (1989) [5]; Li & Stoica (1996) [6] | Deterministic ML and its bound; RELAX's cyclic search | the existing `deterministic_ml` (two free sources); the deterministic CRB, specialised to one height | papers, in `doa.py` (`array/likelihood.py` after 008) | **Baseline** (succeeds coarsely) and the bound |
| Lo & Litva (1991) [7]; Bossé, Turner & Riseborough (1995) [8]; Bar-Shalom, Kumar, Blair & Groves (1994) [9] | Low-angle tracking with a deterministic multipath model; "refined ML" and a "symmetric" image constraint | nothing: seen as bibliographic records only (D93) | papers, records only | Not cited for any equation |
| Spec 009's parabolic equation | The split-step PE over a flat conductor, equal to its paraxial image solution to 1e-14 within 5 km and 1e-7 at 100 km (009 A1) | the oracle the two-ray factor must meet (A6) | this repo | Oracle |

---

## 2. Overview & Geometry

Spec 009's coast: the radar stands 20 m above a flat sea and looks north. Its transmit antenna is
009's; its receive antenna is a vertical line of 8 elements, 8 λ apart, whose phase centre is the
receive site's `height_above_surface_m` = 20 m. A helicopter approaching a coastal helipad holds 50
m and closes from 12 000 m to 8 020 m ground range at 20 m/s, one scan a second.

```
   height
     |                                                     * helicopter, 50 m, 10 dBsm,
     |      8 elements, 8 lambda = 0.2447285 m apart    .'   closing 20 m/s, 12.00 -> 8.02 km
  20.857 m  o  -.                                   .'       direct ray +0.1432 deg (scan 0)
     |      o     '-.                           .'
     |      o        '-.   phase centre     .'
  20 m  ----o-----------'-.---------------.'---------------------------------------- sea
     |      o              '-.        .'     grazing 0.3342 deg, Gamma_h = -0.998635+0.000426j
     |      o                 '-.  .'
  19.143 m  o                specular point
     |                          '-.
     |                             '-.   the image ray arrives from -0.3342 deg
     |                                '-.
   -50 m  . . . . . . . . . . . . . . . . *  image of the helicopter, 50 m below the surface
```

**For the user guide.** Each element sees the direct ray and the image ray with its own path
difference. An element at absolute height z_n receives, in magnitude, \|e^{+jk z_n sin ε} + Γ e^{−jk
z_n sin ε}\|, with sin ε = h_t/x the target's elevation seen from the surface below the array (§3.4
gives the phase). That is why the array's absolute height matters (D90). The pattern repeats up the
mast every λx/(2h_t), 3.671 m at scan 0, and the 1.71 m aperture sees 0.467 of one period.

The array and its image form a 40 m (2z_c) interferometer: precise, ambiguous by whole lobe periods.

### 2.1 What each method sees

A target and its sea image are the coherent pair radars meet most. Medians are over the scored scans
of five seeds (980 scans, §3.3).

| Method (`[height] methods` label) | Unknowns | What it does with the pair (0.53–0.80 Rayleigh widths apart, coherent) |
| :--- | :--- | :--- |
| MUSIC, one source (`music`) | one direction | fits one plane wave to two; on a rank-one covariance it points between target and image, at the sea: a median 49.9 m off with no noise at all. It is run to show what a one-plane-wave model does with the pair. **The baseline that fails** |
| FB-MUSIC and FBSS-MUSIC, two sources (`fb_music`, `fbss_music`; 008's coherent-pair fix) | two directions | the averaging restores the covariance's rank, and MUSIC finds both rays: median error 0.414 m and 0.443 m, but with the occasional wild miss (0.050 and 0.024 of scans more than 10 m off) |
| Deterministic ML, two free sources (`deterministic_ml`) | two directions, two complex amplitudes | resolves the pair at this SNR, but spends its information on the image's free direction and amplitude: median error 0.369 m |
| `multipath_ml`, image amplitude free (`multipath_ml_free_image`) | one height, two complex amplitudes | the image's direction and delay tied to the height, its amplitude free: median error 0.180 m. It separates the price of not knowing Γ from that of not knowing the geometry |
| **`multipath_ml`, modelled Γ (`multipath_ml`; current)** | one height, one complex amplitude | direction, delay and reflection of the image all follow from the height: median error 0.0032 m, the bound's level |

### 2.2 The chain

```
  config/scenario_021_low_angle_sea.toml
          |  [[target]] fixed ENU start and velocity   [surface] (new)
          |  [site.tx] height_above_surface_m (new)    [receive_array] "ura", 1 x 8
          v
  scenario.py           truth_geometry (unchanged); SurfaceSettings                    D90, D94
          v
  propagation/free_space.py   line_of_sight_paths(..., propagation_factor_tx_linear=F_T)  (009)
  propagation/multipath.py    sea_water_permittivity_linear -> fresnel_reflection_coefficient
          |                   x ament_roughness_factor_linear x divergence_factor_linear     NEW
          |                   two_ray_propagation_factor_linear (F_T, the transmit leg,
          |                     through the transmit antenna's 3 deg elevation pattern)      NEW
          |                   surface_image_paths (the receive leg's image, one per path)    NEW
          v
  simulate.iq.synthesise  direct + image paths, each on its own steering vector     WIDENED
          |   cube (256, 160, 8) per scan, range-gated
          v
  pulse_compress -> doppler_fft -> uniform beam -> cfar_detect               (unchanged)
          |   chip around the detection, peak cell across channels (verify/doa.py)
          v
  verify/height_finding.py   stage "height_finding" (new): MUSIC; FB- and FBSS-MUSIC
          |          (two sources); deterministic_ml (two sources);
          |          array/likelihood.multipath_ml (free image, modelled Γ)             NEW
          v
  truth.csv, detections.csv (unchanged); height.csv, height.png (new)
```

---

## 3. Parameter Matrix

### 3.1 Radar, site and array (`[site.tx]`, `[[burst]]`, `[receive_array]`, `[receiver]`, `[detection]`)

| Parameter | Value | Source |
| :--- | :--- | :--- |
| Site | 34.7180 °N, −76.6720 °E, `altitude_m` 20.0 | spec 009 §3.1 (P1) |
| `height_above_surface_m` (the receive site: `[site.tx]` when monostatic, `[site.rx]` when bistatic) | **20.0** | the array's phase centre above the sea (D90); for a monostatic radar the transmit antenna's phase centre is taken at the same height, and F_T is evaluated there |
| `[scenario]`, `[scans]` | `seed` 20261118; `start_time_s` 0.0, `duration_s` 200.0, `scan_period_s` 1.0 (200 scans, 0–199) | 200 scans for the Monte Carlo items (§6); the fast suite runs three |
| Waveform | pulsed LFM, `carrier_frequency_hz` 9.8e9, `bandwidth_hz` 2.0e6, `chirp_duration_s` 10e-6, `prf_hz` 2000, `sample_rate_hz` 2.5e6, `n_pulses` 256 | spec 009 §3.1; λ = 0.0305911 m |
| `transmit_power_w`, `gain_tx_dbi` | 1000, 30.0 | 009's power scale; 38.6–45.6 dB per element before F_T (§3.3) |
| Range gate | `range_gate_start_m` 13 000 (opens on sample 108.408), `n_gate_samples` 160 | 009's gate rule: the echo sits on gate samples 91.731 (scan 0) to 25.352 (scan 199), inside 20 … 115 |
| `[receive_array]` | `geometry = "ura"`, `n_rx_x` 1, `n_rx_z` 8, `element_spacing_wavelengths` **8.0** (0.2447285 m), `boresight_azimuth_deg` 0.0, `boresight_elevation_deg` 0.0 | 008's URA (uniform rectangular array) with one column is a vertical line; local heights ±0.856 m about the phase centre, absolute 19.1435 … 20.8565 m |
| Unambiguous elevation sector | \|sin ε\| < λ/(2d) = 0.0625 (±3.5833°); grating lobes at sin ε = ±0.125 (±7.181°) | every elevation search of §3.4 stays inside it |
| Per-channel `gain_rx_dbi`, `noise_figure_db` | 20.0, 3.0 | scenario 006's channel, flat in elevation across the sector: the receive leg's two rays see the same channel gain, so the array, not a pattern, separates them |
| `[detection]` | 009's: `pfa` 1e-6, `n_train` 16, `n_guard` 4, `variant` `"ca"`, on the uniform beam (channels summed) | a scan is **scored** when the beam detects the target within one bin |

### 3.2 Target, sea and processing (`[[target]]`, `[surface]`, `[height]`)

| Parameter | Value | Why |
| :--- | :--- | :--- |
| `[[target]]` | `name` "helicopter", `rcs_dbsm` 10.0 (Swerling 0), `position_enu_m` [0.0, 12000.0, 30.0], `velocity_enu_mps` [0.0, −20.0, 0.0] | 50 m above the sea; ground range 12 000 → 8 020 m over 200 scans; bistatic range rate −39.9999 m/s (−167.37 rate bins of 0.238993 m/s) |
| `[surface] kind` | `"sea"` | the only kind in v1 |
| `[surface] earth` | `"flat"` | the image is the flat-surface mirror (D92); D = 1 |
| `[surface] temperature_k`, `salinity_ppt` | 288.15 (15 °C), 35.0 | P.527-6 [2] at 9.8 GHz: ε_c = 55.674 − 37.798j, σ = 4.2914 S/m (D91, A1; 009 §4.10.6 quotes the same) |
| `[surface] polarisation` | `"horizontal"` | as 009 |
| `[surface] rms_height_m` | 0.0 (smooth; Ament r = 1) | roughness is a unit-level item (A3); D94 |
| `[surface] elevation_beamwidth_deg`, `elevation_tilt_deg` | **3.0**, 0.0 | the transmit antenna's elevation pattern for F_T: 009's keys and values (009 §3.2), the Gaussian of 009 §3.5; `inf` would be isotropic, which D92 rejects (it moves F_T by up to 21.4 dB in the nulls) |
| `[height] methods` | `["music", "fb_music", "fbss_music", "deterministic_ml", "multipath_ml_free_image", "multipath_ml"]` | the ladder of §2.1 |
| `[height] n_subarray_elements` | 6 (3 subarrays of the 8) | FBSS, as 008's `n_subarray_elements` |
| `[height] height_grid_m` | `[1.0, 300.0, 0.02]` (start, stop exclusive, step, as `numpy.arange`: 14 950 heights) | 306.7 grid points per lobe period at its smallest (6.134 m), then a bounded refinement |
| `[height] n_elevation_grid` | 24 000 over the unambiguous sector, the upper end excluded | the MUSIC searches, each peak refined by a bounded scalar search between its grid neighbours, as `estimate_doa`'s peak refinement |
| Slant range given to the estimators | the truth's receive-leg range R_R | D93: the scene isolates the angle problem |

The loader refuses, with `ValueError`, each for its reason:

- `[surface]` beside a 009 `[propagation]` table with `profile`: one propagation model per scene in
  v1 (a table without `profile` holds only n, 009 §4.10.1, and is accepted);
- `[surface]` beside `[site.rx]`: the bistatic image is not built (D94);
- `[surface]` without the receive site's `height_above_surface_m`: the image needs it (D90);
- `temperature_k` outside P.527's 269.15–313.15 K or `salinity_ppt` outside 0–40: outside the
  model's validity (§1.1);
- any `earth` but `"flat"`: the curved-Earth specular point is not built (D92).

### 3.3 Derived budgets

From the prototype (radar-forge's `received_power_w`, `steering_vectors`, `music_spectrum`,
`forward_backward_average`, `spatial_smoothing`, `deterministic_ml` and `thermal_noise`), quoted
verbatim. SNR per element is the repo's integrated value, P_r/(kT₀F f_s) × 25 samples × 256
pulses, for the direct path alone on an exact bin; F_T² (3° beam) and the chain's straddle losses
go on top, so the prototype's snapshot has the peak cell's SNR.

| Quantity | Value |
| :--- | ---: |
| λ; noise per sample; processing gain | 0.0305911 m; 1.9972e-14 W; 38.062 dB |
| Element spacing; aperture; Rayleigh width in sin ε | 0.2447285 m (8 λ); 1.71310 m; 0.015625 |
| Scan 0 (12 000 m): direct elevation, image elevation, grazing angle | +0.1432°, −0.3342°, 0.3342° |
| Separation of target and image | 0.008333 in sin ε = **0.5333 Rayleigh widths** at 12 000 m; 0.7980 at 8 020 m |
| Γ_h at the grazing angle (P.527-6 sea, 15 °C, 35 ppt) | −0.998635 + 0.000426j (12 000 m); −0.997958 + 0.000636j (8 020 m) |
| SNR per element, direct path, before F_T | 38.626 dB (12 000 m), 41.793 dB (10 000 m), 45.626 dB (8 020 m) |
| Transmit leg F_T over the 200 scans, 3° Gaussian beam at 0° tilt | −33.16 to +5.92 dB (+5.811 dB at scan 0); isotropic it would be −53.57 to +6.01 dB (+5.899 dB) |
| The chain's straddle losses at the peak cell | −3.620 to −2.039 dB: Doppler, the 256-point DFT at −167.37 bins (fraction 0.37); range, the compressed LFM pulse at the fractional range sample, which cycles every three scans |
| SNR per element at the peak cell, with F_T and straddle | 3.61 to 47.99 dB; on scored scans 18.24 to 47.99 dB, median 41.15 dB |
| Scored scans (prototype proxy: uniform-beam SNR ≥ 13.183 dB, 009's `required_snr_db`; the stage scores on the CA-CFAR detection) | **196 of 200**; scans 54, 55, 56 and 133 sit in F_T's nulls |
| Lobe period in target height, λx/(2z_c) | 9.177 m (12 000 m) to 6.134 m (8 020 m) |
| The image leg's extra Doppler, −d(R_I − R_R)/dt / λ | −9.0801e-03 Hz (scan 0) to −2.0328e-02 Hz (scan 199): 1.16e-03 to 2.60e-03 of a rate bin |
| Plane waves about the phase centre against exact spherical distances, scan 0 | largest element difference 1.056e-02 with the image ray scaled by Γ_h (\|a_c,n\| ≤ 1.995); 3.12e-03 of ‖a_c‖ |
| **MUSIC, noiseless**: height error on scored scans | median \|e\| **49.893 m**, from −49.959 to +65.276 m; \|e\| > 10 m on 0.980 |
| CRB on height (deterministic, one snapshot, Γ known), scored scans | 0.0018 to 0.0404 m, median 0.0049 m |
| Cost of `multipath_ml` per scan, 14 950 heights plus the refinement | 55.3 ms median (prototype, five runs in parallel on one machine) |

Monte Carlo: one noise draw and one uniform target phase per scan, 200 scans a seed. The config's
seed 20261118 alone, then five seeds (20261118 to 20261122) pooled; scored scans only. The RMSE
column is dominated by a handful of whole-period slips and wild misses, so it moves with the seed;
no acceptance item reads it.

| Method | n | median \|e\| | RMSE | \|e\| ≤ 1 m | \|e\| ≤ 5 m | \|e\| > 10 m | max \|e\| |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| *seed 20261118* | | | | | | | |
| MUSIC (baseline) | 196 | 49.9271 m | 72.716 m | 0.000 | 0.005 | **0.980** | 167.445 m |
| FB-MUSIC, two sources | 196 | 0.4117 m | 28.335 m | 0.745 | 0.918 | 0.061 | 384.073 m |
| FBSS-MUSIC (6), two sources | 196 | 0.4640 m | 3.051 m | 0.740 | 0.954 | 0.031 | 19.604 m |
| deterministic ML, two free sources | 196 | 0.3841 m | 2.254 m | 0.776 | 0.959 | 0.020 | 13.711 m |
| `multipath_ml`, image amplitude free | 196 | 0.1942 m | 2.293 m | 0.857 | 0.959 | 0.020 | 15.939 m |
| **`multipath_ml`, modelled Γ (current)** | 196 | **0.0032 m** | 2.431 m | **0.944** | 0.944 | 0.015 | 16.686 m |
| *five seeds pooled* | | | | | | | |
| MUSIC (baseline) | 980 | 49.9229 m | 71.399 m | 0.000 | 0.004 | **0.985** | 168.427 m |
| FB-MUSIC, two sources | 980 | 0.4141 m | 30.909 m | 0.727 | 0.921 | 0.050 | 444.346 m |
| FBSS-MUSIC (6), two sources | 980 | 0.4428 m | 9.354 m | 0.737 | 0.954 | 0.024 | 275.928 m |
| deterministic ML, two free sources | 980 | 0.3687 m | 2.688 m | 0.774 | 0.959 | 0.018 | 42.037 m |
| `multipath_ml`, image amplitude free | 980 | 0.1797 m | 2.483 m | 0.854 | 0.960 | 0.017 | 36.385 m |
| **`multipath_ml`, modelled Γ (current)** | 980 | **0.0032 m** | 2.402 m | **0.947** | 0.947 | 0.009 | 31.262 m |

Per seed, every statistic an acceptance item reads is inside its bound (ranges in A11–A14). Every
`multipath_ml` error above 1 m is a whole number of lobe periods (A12: 11 slips on the config seed,
52 over five), on scans whose peak-cell SNR is 18.24 to 31.84 dB (slip fractions by SNR in D93). Off
the slips the errors are the bound's (A14), median \|e/σ_CRB\| 0.687 against a Gaussian's 0.674.

### 3.4 Mathematical contracts

Conventions are scenario 001 §3.5's and 009 §3.5's: time dependence e^{+jωt}, so a lossy medium has
ε_c = ε′ − jε″ with ε″ > 0 ([2] eq. (14), [1] eq. (31)), and no formula below is conjugated (D89).
A row that defines a function names it, from `propagation/multipath.py` but for `multipath_ml` and
`crb_multipath_height_m` (`array/likelihood.py`); §3.5's Public names table gives the signatures.

| Contract | Statement |
| :--- | :--- |
| Sea-water permittivity | ε_sw = ε′ − jε″ [2] eq. (14); ε′ = (ε_s,s − ε_1,s)/(1 + (f/f_1,s)²) + (ε_1,s − ε_∞,s)/(1 + (f/f_2,s)²) + ε_∞,s, eq. (15); ε″ = (f/f_1,s)(ε_s,s − ε_1,s)/(1 + (f/f_1,s)²) + (f/f_2,s)(ε_1,s − ε_∞,s)/(1 + (f/f_2,s)²) + 18σ_sw/f, eq. (16), f in GHz; the salinity corrections eqs. (17)–(21), T in °C, where eq. (17) is ε_s,s = ε_s exp(−3.33330e-3 S + 4.74868e-6 S²) with no T·S term (a form with +1.15574e-5 TS and −3.56417e-3 S, which a reader may recall from elsewhere, agrees only at 20 °C and gives 55.564 − 37.734j at 15 °C, failing A1); σ_sw = σ₃₅R₁₅R_T15, eqs. (22)–(27); the pure-water terms ε_s = 77.66 + 103.3θ, ε₁ = 0.0671ε_s, ε_∞ = 3.52 − 7.52θ, f₁ = 20.20 − 146.4θ + 316θ², f₂ = 39.8f₁, eqs. (8)–(10), (12), (13), with **θ = 300/(T + 273.15) − 1**, eq. (11). The 18 of eq. (16) is P.527's rounding of 1/(2πε₀) in GHz·m/S, 17.9751; the exact value would change ε″ by 0.0109 at 9.8 GHz, 15 °C, 35 ppt (37.7983 → 37.7874), outside A1's tolerance, so 18 is used as printed and the code says so in a comment for rule R4. `sea_water_permittivity_linear(frequency_hz, temperature_k, salinity_ppt)` takes SI and converts to GHz and °C at its boundary |
| Fresnel coefficient (`fresnel_reflection_coefficient`) | Γ_h = (sin ψ − √(ε_c − cos²ψ))/(sin ψ + √(ε_c − cos²ψ)); Γ_v = (ε_c sin ψ − √(ε_c − cos²ψ))/(ε_c sin ψ + √(ε_c − cos²ψ)); ψ the grazing angle, principal square root [1] eqs. (29), (30); [3] (A.18)–(A.19). Both tend to −1 as ψ → 0 |
| Roughness (`ament_roughness_factor_linear`) | r = exp[−2(2πσ_h sin ψ/λ)²], σ_h the standard deviation of a Gaussian surface height; for sinusoidal waves of crest-to-trough height H′, σ_h = H′/(2√2) [1] eq. (20) and the paragraph below it. For the sea, Miller, Brown and Vegh's 1984 factor is the established refinement (*unverified*: not opened, so not in the References); v1 keeps Ament, as its sea is smooth (`rms_height_m` 0.0, r = 1, §3.2) |
| Divergence (`divergence_factor_linear`) | D = [1 + 2d₁d₂/(a_e(d₁ + d₂) sin ψ)]^(−1/2), d₁, d₂ the ground ranges to the specular point, a_e the effective Earth radius: Kerr's approximation, valid at small grazing angles [3] eq. (3.15). [1] eqs. (12)–(19) give the exact construction; not built (D92) |
| Reflection product | ρ′ = r D Γ [1] eq. (5), composed once by the scene's loader from `[surface]` (§3.2) as a callable `(grazing_angle_rad: NDArray[np.float64]) -> NDArray[np.complex128]`; every function below takes it, or a complex scalar, as `reflection_coefficient` |
| Two-ray factor (`two_ray_propagation_factor_linear`) | F = \|f(θ_d) + ρ′ f(θ_r) e^{−jkδ}\| [1] eqs. (3), (6)–(9); δ = √(x² + (h + h_a)²) − √(x² + (h − h_a)²) the exact flat-surface path difference ([1] eq. (10), 2h_a h/x, is its first-order form); θ_d = atan2(h − h_a, x), θ_r = −atan2(h + h_a, x); f the antenna's elevation voltage pattern, 1 on its axis. 009's Gaussian beam is f(θ) = exp[−2 ln 2 ((θ − θ_t)/β)²] (the pattern of 009 §3.5's start field); `elevation_beamwidth_rad=math.inf` is isotropic. F is the field over the same antenna's free-space field on its axis at the same range: 009's D36. The scene's F_T uses the transmit antenna's pattern, `[surface] elevation_beamwidth_deg` 3.0 and `elevation_tilt_deg` 0.0, with h_a the receive site's `height_above_surface_m`; F_T ≥ 0 is a magnitude, and `propagation_factor_tx_linear` = F_T is real |
| Image path (`surface_image_paths`) | for a receive phase centre z_c above a flat surface and a target at ground range x and height h_t = z_c + R_R sin ε from it: image leg R_I = √(x² + (h_t + z_c)²), arrival elevation −atan2(h_t + z_c, x), grazing angle ψ = atan2(h_t + z_c, x), the direct path's azimuth; delay (R_T + R_I)/c; Doppler the direct path's (§3.3: the image leg's extra Doppler is at most 2.60e-03 of a rate bin); **`amplitude_linear` = the parent's × ρ′(ψ) (complex), `scattering_phase_rad` = the parent's + arg ρ′(ψ)** (D90); `n_bounces` = the parent's + 1 |
| Composite steering | with element heights p_n,z about the phase centre and absolute heights z_n = z_c + p_n,z (an untilted array; a tilted or rolled one uses the element's rotated height, 016 §4.10): a_c,n = e^{+jk p_n,z sin ε_d} + ρ′ e^{−jk(R_I − R_R)} e^{+jk p_n,z sin ε_I}, the two paths' steering vectors about the phase centre. To first order in 1/x, with sin ε = h_t/x, a_c,n ∝ e^{−jk z_c p_n,z/x}[e^{+jk z_n sin ε} + ρ′ e^{−jk z_n sin ε}]: each element its own image phase, and in magnitude the height-gain pattern at its absolute height (at scan 0 the form is 2.2e-03 from the exact field in norm after one complex scale; without the element-dependent factor, 0.17) |
| MUSIC baseline | `music_spectrum(sample_covariance(x[None]), A, 1)` with A from `steering_vectors` at `n_elevation_grid` elevations across the unambiguous sector, the peak refined by a bounded scalar search between its grid neighbours to 1e-10 in sin ε; ĥ = z_c + R_R sin ε̂. With one source on the rank-one xxᴴ the spectrum rises with \|aᴴx\|², so its peak is the conventional beam's (derived) |
| FB- and FBSS-MUSIC baselines | `music_spectrum(C, A, 2)` with C = `forward_backward_average(sample_covariance(x[None]), exchange_permutation(geometry))` (`fb_music`), or C = `forward_backward_average(spatial_smoothing(·, 6), exchange_permutation(subarray(geometry, 6)))` and A on that subarray (`fbss_music`): 008's signatures, [10], [11]; the two highest peaks in the sector, each refined as above; ĥ = z_c + R_R sin ε̂ from the higher direction (the larger sin ε̂) |
| Free two-source baseline | `deterministic_ml(x, line, 2, wavelength_m=λ, grid=sector)`, `line` the array laid along x at its local heights (a linear array sees only its own direction cosine, here sin ε), grid 4096 points across the sector; ĥ from the higher direction |
| Multipath ML (`multipath_ml`) | ĥ = argmax_h \|a_c(h)ᴴx\|²/‖a_c(h)‖² over `height_grid_m`, then a bounded scalar search between the best point's neighbours to 1e-7 m: the deterministic likelihood with the one complex amplitude concentrated out ([5] eq. (5.4), one source, one snapshot). The slant range is held fixed, so each candidate h has ground range x = √(R_R² − (h − z_c)²), and the image geometry of the "Image path" row is evaluated at (x, h). With `reflection_coefficient=None`, x's power in the span of [a(ε_d), e^{−jk(R_I − R_R)} a(ε_I)], two amplitudes free |
| CRB on height (`crb_multipath_height_m`) | σ_h² = σ²/(2\|g\|²(‖ȧ‖² − \|a_cᴴȧ\|²/‖a_c‖²)), ȧ = ∂a_c/∂h, Γ known: [5] eq. (4.1) for one parameter and one snapshot, which `crb_deterministic` (`array/likelihood.py` after 008 §5's split) evaluates with D = ȧ. The stage evaluates it at the true height as scenario 006's `doa` stage does: g fitted to the snapshot by least squares on a_c(h_true), so straddle losses are inside the bound, and σ² one channel's noise in one map cell: noise per sample × the compression reference's energy (25 samples of unit amplitude) × 256 pulses, §3.3's processing gain. 006's `_cell_noise_w` is not reused: it counts samples per PRI (1250 here), right for FMCW's range FFT and 50 × too large after `pulse_compress` |
| Lobe period | P = λx/(2z_c): the height change that turns the direct-to-image phase 2k z_c h/x by 2π (derived from [1] eq. (10)); the slip test uses P at the truth's ground range |

### 3.5 Public names

Arrays in as `ArrayLike`, out as `NDArray`; angles in radians; permittivities and coefficients
complex and linear.

| Module | Name and signature |
| :--- | :--- |
| `propagation/multipath.py` (new) | `sea_water_permittivity_linear(frequency_hz, temperature_k, salinity_ppt) -> NDArray[np.complex128]`: ε′ − jε″, P.527-6 §5.1.2; raises `ValueError` outside §5.1's validity |
| | `fresnel_reflection_coefficient(grazing_angle_rad, relative_permittivity_linear, *, polarisation: Literal["horizontal", "vertical"])` |
| | `ament_roughness_factor_linear(grazing_angle_rad, rms_height_m, wavelength_m)`; the docstring states σ_h = H′/(2√2) for a crest-to-trough height |
| | `divergence_factor_linear(grazing_angle_rad, *, ground_range_tx_m, ground_range_rx_m, effective_earth_radius_m=FOUR_THIRDS_EARTH_RADIUS_M)` |
| | `two_ray_propagation_factor_linear(ground_range_m, *, antenna_height_m, height_target_m, wavelength_m, reflection_coefficient, elevation_beamwidth_rad=math.inf, elevation_tilt_rad=0.0)` |
| | `surface_image_paths(paths, geometry, *, height_rx_m, reflection_coefficient) -> PropagationPaths`: one image path per row of `paths`, matched by index to `geometry`, the `TargetGeometry` they came from, so `paths` must be `line_of_sight_paths`' output for `geometry` (the pipeline calls it before any leakage or clutter paths are joined; a row-count mismatch raises `ValueError`) |
| `array/likelihood.py` (widened) | `multipath_ml(snapshot, geometry, *, wavelength_m, slant_range_m, height_rx_m, height_grid_m, reflection_coefficient) -> MultipathFit`; `reflection_coefficient` the callable of §3.4, a complex scalar, or `None` (the image amplitude free) |
| | `MultipathFit` (frozen): `height_m`, `elevation_rad`, `image_elevation_rad`, `amplitude_linear`, `image_amplitude_linear` (complex, √W in the snapshot's units), `grid_m`, `likelihood` (the grid's cost, for the figure) |
| | `crb_multipath_height_m(geometry, *, wavelength_m, slant_range_m, height_target_m, height_rx_m, reflection_coefficient, snr_linear) -> float`; `snr_linear` = \|g\|²/σ² as §3.4's "CRB on height" row forms it |
| `settings/` (beside 009's `PropagationSettings`), `scenario.py` | `SurfaceSettings` (the `[surface]` table, frozen); the receive site's `height_above_surface_m: float \| None` |
| `simulate/iq.py` | `synthesise(..., surface=None)`: with a surface, F_T on the direct path and the receive leg's image paths |
| `verify/height_finding.py`; `figures/` | the stage `height_finding`; `render_height_errors(...)` |

### 3.6 Output files (additions to `spec/data-001-formats.md`, the next minor version)

| File | Rows | Columns |
| :--- | :--- | :--- |
| `height.csv` (`height_finding` stage) | one per method per scan, every scan written: an unscored scan has `scored` 0 and empty estimate columns for all six methods | `scan`, `time_s`, `method` (a `[height] methods` label), `scored` (0/1), `ground_range_m`, `height_true_m`, `height_m` (the estimate), `height_error_m`, `slip_periods` (round(e/P), `multipath_ml` rows only), `crb_std_height_m`, `lobe_period_m`, `snr_linear` (per element with F_T on an exact bin, the model's: straddle not included), `cell_snr_linear` (\|g\|²/σ² as the bound uses it), `propagation_factor_tx_db`, `reflection_coefficient_real`, `reflection_coefficient_imag` |
| `height.png` (unless `--no-figures`) | one figure | height error against ground range per method, with the ±lobe-period lines and the CRB band; beside it scan 0's `multipath_ml` likelihood over height and MUSIC's spectrum over elevation, target and image marked |

---

## 4. Core Decisions

### 4.1 D89 — one time convention, and Γ ≈ −1 at grazing

The repo's route phase −2πR/λ is the e^{+jωt} convention; P.527-6 writes ε = ε′ − jε″ (eq. (14)) and
Blake ε_c = ε₁ − j60σλ (eq. (31)) in the same convention, as does 009's test permittivity 20 − 10j.
So Fresnel's coefficients go in unconjugated: at the P.527 sea Γ_h(0.1°) = −0.999591 + 0.000127j,
and 009's \|Γ_h\| = 0.999269 at 20 − 10j is reproduced (A2). What it beat: conjugating ε_c, which a
source written in e^{−jωt} (ε′ + jε″) would need; every source used here is already in e^{+jωt}.

**For the user guide.** At grazing incidence the reflected wave comes back inverted, whatever its
polarisation: at ψ = 0 Fresnel's formulas read −√(ε_c − 1)/√(ε_c − 1) = −1 for any ε_c ≠ 1 ([1] eqs.
(29), (30); at 1e-6 rad, −0.99999977 h and −0.99998 v). At the surface the direct and reflected
fields nearly cancel, and 009's flat conductor (Γ = −1) is the limit every test approaches. Vertical
polarisation leaves −1 fast (A2); the scene is horizontal, as 009's.

### 4.2 D90 — the image is a path, each element has its own image phase, and the height is the site's

`surface_image_paths` returns one more `PropagationPaths` row per direct path, so the generators,
the per-channel synthesis (`rx_response_linear` from each path's `aoa_rad`) and the stepper see the
image as any other echo. Each element's own image phase then comes for free: the image path's
steering vector about the phase centre, times its path difference e^{−jk(R_I − R_R)}, is §3.4's
composite steering vector a_c (A7); the image inside 009's map instead is in D94's table. Two
consequences fix the design.

1. **The height belongs to the receive site, not the array**. `ArrayGeometry` holds positions about
   the phase centre in the array frame; the image needs the phase centre's height above the
   reflecting surface, z_c, and each element's is z_c + p_n,z when untilted. The key is
   `height_above_surface_m` on the receive site: `[site.tx]` for a monostatic radar, whose receive
   site is its transmit site, `[site.rx]` when bistatic. It is not `altitude_m`, which is height
   above the geodetic datum; a surface is wherever the scene puts it. In 021 the two are equal.
2. **Γ's phase travels in `scattering_phase_rad`.** `PropagationPaths.amplitude_linear` is complex,
   but the generators use its magnitude and rebuild the phase from the delay (its class docstring).
   An image whose Γ ≈ −1 sat only in its amplitude would lose the sign and make the sea an in-phase
   mirror. So the image path carries ρ′ twice, consistently with `line_of_sight_paths`, which stores
   the propagation and scattering phases in its complex amplitude: `amplitude_linear` = the parent's
   × ρ′ (complex, so the field reads right to anyone who uses it), and `scattering_phase_rad` = the
   parent's + arg ρ′ (so the generator, which keeps only \|amplitude\|, sees the sign) (A8). No
   consumer may combine the complex `amplitude_linear` with `scattering_phase_rad`: each holds arg ρ′,
   and the two together count it twice.

The transmit leg's two rays are not paths: they reach the target as one complex factor, common to
every receive element, so they enter as 009's real `propagation_factor_tx_linear` = F_T = \|F\| from
`two_ray_propagation_factor_linear`, with the transmit antenna's 3° elevation pattern, on the direct
path before its image is formed. The snapshot's unknown amplitude absorbs that common phase, which
is why "g F_T a_c" (A8) holds with F_T real. `surface_image_paths` needs its `geometry` argument
because `PropagationPaths` holds only the bistatic delay, not the receive leg's range.

### 4.3 D91 — sea water from ITU-R P.527-6, read off the page

009's D38 found no source for sea-water permittivity at 9.8 GHz; P.527-6 Annex 1 §5.1.2 gives it
(§1.1). Its equations are set in Cambria Math and MS Mincho; the author's text extraction dropped
the Greek letters and the S and T symbols, recovered glyph by glyph from the fonts' outlines (pypdf
on the PDF ITU serves in 2026 keeps them, and agrees). So read, eq. (11) is θ = 300/(T + 273.15) − 1
and enters eqs. (8), (10) and (12) alike, and eq. (17), alone of the salinity corrections, has no T
term (§3.4). An earlier prototype dropped the −1 in eq. (10), ε_∞ = 3.52 − 7.52θ: ε_∞ = −4.3093 at
15 °C and ε_c = 55.660 − 38.119j, where the reading gives 3.2107 and **55.674 − 37.798j** (A1
catches the slip, 0.32 in ε″), σ = 4.2914 S/m either way. Eq. (16)'s 18 is kept as printed (§3.4).
The 009 amendment takes this function as its answer to D38.

### 4.4 D92 — the two-ray factor carries the antenna pattern; the earth is flat in v1

F is Blake's pattern-propagation factor [1] eqs. (3)–(9): the direct and reflected fields, each
through the antenna's elevation pattern at its own angle. Over a flat conductor with 009's 3°
Gaussian beam it gives 009's PE values to their printed precision (+6.0174 dB at 4h₁h₂/λ = 26 151.4
m and −52.5325 dB at 2h₁h₂/λ = 13 075.7 m, A6), and stays within 0.044 dB of the paraxial image
solution, 009's oracle (§1.1), at every metre from 2 to 40 km where F > −10 dB (A6). Without the
pattern ratio the isotropic two-ray is 0.539 dB off at 2 km, where the reflected ray leaves at 0.86°
and the 3° pattern matters most, and 0.0032 dB off at the first lobe (6.0206 against 6.0174 dB). The
scene's transmit factor F_T therefore carries the transmit antenna's pattern,
`[surface] elevation_beamwidth_deg` 3.0: an isotropic F_T would differ from it by up to 21.363 dB in
the nulls (scan 133) and would score a different set of scans.

On a curved Earth the specular point, the grazing angle and the effective heights all move ([1] eqs.
(12)–(19), solved iteratively by Blake's INVERT). At 021's 12 000 m the 4/3-Earth surface lies
8.476 m below the radar's tangent plane under the target (3.786 m at 8 020 m); splitting the path
at the flat specular point, the effective heights become 19.308 m and 45.676 m, a 4.324 m drop on
the target's side against a 9.177 m lobe period, and Kerr's D is 0.9540 (0.9786 at 8 020 m). A
flat image on that curved sea would move the likelihood's ridge by about half a lobe period. v1
therefore requires `earth = "flat"`, where D = 1 and the mirror is exact, and ships Kerr's
closed-form D [3] eq. (3.15) as a tested library function (A4) for the slice that builds the
curved-Earth specular solver. Flat-earth only: `surface_image_paths`' image geometry,
`two_ray_propagation_factor_linear`'s path difference, `multipath_ml`'s and
`crb_multipath_height_m`'s composite steering and ground range, and the lobe period; that slice
replaces their specular point, grazing angle and heights, and D < 1 enters ρ′. The Fresnel,
roughness and divergence functions take ψ as an argument and stand. A land `kind` would replace
`sea_water_permittivity_linear` and the `[surface]` keys `temperature_k` and `salinity_ppt` with its
own permittivity inputs (*inferred*).

### 4.5 D93 — one unknown height, and what the likelihood is called

`multipath_ml` maximises the deterministic likelihood of one snapshot over one parameter, the
target's height, with the image's direction, delay and reflection tied to it by §3.4's geometry.
It is `deterministic_ml`'s concentrated likelihood [5] eq. (5.4) with a structured steering
vector, not a new family, and it lives beside it in `array/likelihood.py`.
The docstring states four things.

- **The fringes.** With the surface 20 m below, the direct-to-image phase turns by 2π every
  λx/(2z_c) of target height (9.177 to 6.134 m), the lobe period of §2's interferometer. The
  likelihood therefore has a ridge of near-equal maxima a lobe period apart, and only the
  aperture's own curvature picks the right one. Above 33 dB per element at the peak cell it does
  on every scored scan of five seeds; below, it can slip by a whole number of periods, mostly one,
  up to five (A12): slip fractions 0.750 below 25 dB, 0.327 at 25–29 dB, 0.080 at 29–33 dB. The
  spacing is set by the same arithmetic. At scan 0 and 30 dB per element, 200 trials a spacing:

  | Spacing | 0.5 λ | 1 λ | 2 λ | 4 λ | **8 λ** | 16 λ |
  | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
  | Mast periods seen (aperture ÷ λx/(2h_t)) | 0.029 | 0.058 | 0.117 | 0.233 | 0.467 | 0.933 |
  | Median \|e\| | 44.273 m | 37.401 m | 9.328 m | 0.053 m | 0.019 m | 0.011 m |
  | \|e\| ≤ 1 m | 0.010 | 0.045 | 0.200 | 0.725 | 1.000 | 1.000 |
  | CRB | 0.3839 m | 0.1921 m | 0.0964 m | 0.0488 m | 0.0258 m | 0.0160 m |

  8 λ is the smallest spacing with no slip at 30 dB; a λ/2 line cannot pick the right maximum even
  at 40 dB (median error 37.5 m). 16 λ would do better still, but its grating lobes at sin ε = ±1/16
  (±3.5833°) would halve the unambiguous sector.
- **Mismatch.** The scene's model is exact by construction; a wrong model biases the fit. Computed
  on scan 100's noiseless snapshot (10 000 m): a model phase-centre height Δz_c above the scene's
  biases ĥ by about −(h_t/z_c)Δz_c, −0.247 m for 0.1 m, 70 × that scan's 0.0036 m bound at 44.2 dB
  per element at the peak cell; a model arg Γ 5° above the scene's biases it by +0.11 m.
- **The coherent-pair fixes are not the failure.** FB and FBSS restore the rank MUSIC needs:
  0.41–0.44 m (§2.1), the same rung as the free two-source fit. The one-plane-wave model fails; the reflection
  model adds the two orders of magnitude between those fits and the bound.
- **The words.** The low-angle literature names related methods: "refined maximum likelihood" and a
  "symmetric" image constraint ([7], [8]), the latter also as White's symmetric-multipath ML, and
  Zoltowski and Lee's beamspace ML (*unverified*: [7] and [8] were seen as records only, the others
  not at all). Whether `multipath_ml`, the repo's name, is the literature's refined ML is not
  settled here, so the code and docs use none of those phrases, cite [7] and [8] as records only,
  and describe the method by its likelihood.

The estimators are given the true slant range: a one-bin range error (119.917 m bistatic) would
shift MUSIC's height by about R_R error × sin ε and move `multipath_ml`'s fringes, a separate
lesson (§4.6).

### 4.6 D94 — the scene, the baselines, the verdict, and what is not built

**Scene.** One variant, `low_angle_sea`: §3's helicopter over a smooth flat sea, 200 scans. On every
scored scan the stage forms the chip's peak-cell snapshot as `verify/doa.py` does, and runs the six
methods of §2.1. Its simplifications, each decided where named: a flat earth (D92); a smooth sea,
one steady target (Swerling 0) and a monostatic radar (§3.2); a receive channel flat in elevation
(§3.1). The estimators get the true slant range (D93), and the transmit leg's two rays enter as one
real factor F_T (D90).

**Verdict.** The baseline fails by A11, the current method succeeds by A12, and the middle rung
shows the price of not modelling the sea by A13, each with its bound and measured values in §6.

**Deliberately not built.**

| Not built | Why |
| :--- | :--- |
| Curved-Earth specular geometry ([1] eqs. (12)–(19), Kerr's S and T) | D92; the divergence factor is built and tested, the iterative specular solver is the next slice |
| A rough-sea variant | Ament's factor is unit-tested (A3) and enters ρ′; a variant would teach the same ladder with a smaller \|ρ′\|. The diffuse scatter a rough sea adds is outside the specular model |
| Range error in the height estimate | the truth's slant range is given (D93) |
| Combining scans, or frequency agility, against the lobe-period ambiguity | a per-scan estimator is the lesson; a multi-scan likelihood over a common height is a tracker feature, agility needs bursts at several carriers |
| The image in 009's PE map | 009's map is one F per point; the array needs per-element phases, which only the path model gives |
| Bistatic image geometry | the image path takes R_T and R_I separately and is bistatic-ready; the loader refuses `[surface]` with `[site.rx]` in v1, as 009 does for a `[propagation]` table with `profile` |

**Workstream boundary.** This scenario claims:

```
config/scenario_021_low_angle_sea.toml     (with [verify])
spec/scenario-021-low-angle-multipath.md   (deleted by the implementing PR)
spec/data-001-formats.md                   (height.csv, height.png)
a row in the Scenarios table of docs/README.md; CLAUDE.md "Where things are: maths" rows
src/radar_forge/propagation/multipath.py   (new)
src/radar_forge/propagation/__init__.py    (its import)
src/radar_forge/array/likelihood.py        (multipath_ml, MultipathFit, crb_multipath_height_m)
src/radar_forge/settings/, scenario.py     (SurfaceSettings, [surface], height_above_surface_m)
src/radar_forge/simulate/iq.py             (synthesise(surface=))
src/radar_forge/verify/height_finding.py (new), verify/__init__.py (the "height_finding" stage)
src/radar_forge/figures/                   (render_height_errors)
tests/test_multipath.py (new), tests/test_likelihood.py (multipath rows)
```

Consumed, never edited: `propagation/free_space.py` (009 owns `propagation_factor_tx_linear`),
`array/geometry.py` (008's `"ura"`; the second PRs of 016 and 008 own attitude and wideband steering
there), `array/spectra.py` (`music_spectrum`), `adaptive/covariance.py`, `signal.py`, `dsp.py`,
`detection.py`, `datachip.py`, `constants.py`. Spec 022's `array/sparse.py` and spec 018's
`array_frame_to_enu` are untouched.

---

## 5. Build Sequence

```
  1. propagation/multipath.py   sea_water_permittivity_linear (P.527-6), fresnel_reflection_coefficient,
             |                  ament_roughness_factor_linear, divergence_factor_linear      (A1-A4)
  2.                            two_ray_propagation_factor_linear                           (A5, A6)
  3.                            surface_image_paths                                         (A7, A8)
  4. array/likelihood.py        multipath_ml, MultipathFit, crb_multipath_height_m          (A9, A10)
  5. settings/, scenario.py     [surface], height_above_surface_m
  6. simulate/iq.py              synthesise(surface=): F_T on the direct path, then its image (A8)
  7. verify/height_finding.py, figures/   the "height_finding" stage, height.csv, height.png  (A11-A15)
  8. config/scenario_021_low_angle_sea.toml; tests/test_scenarios.py picks it up
```

| Step | Module | Lines after | Notes |
| :--- | :--- | ---: | :--- |
| 1–3 | `propagation/multipath.py` *(new)* | ≈ 320 | six functions ≈ 170 (P.527 alone ≈ 60, its coefficients as named module constants carrying their equation numbers); docstrings, references, `__all__` ≈ 150 |
| 4 | `array/likelihood.py` *(widen)* | ≈ 370 | ≈ 240 after 008, + ≈ 130 (`multipath_ml` ≈ 70, `MultipathFit` ≈ 25, the bound ≈ 35) |
| 5 | `settings/`, `scenario.py` *(edit)* | + ≈ 45, + ≈ 35 | after refactor PR 4's settings split (architecture-002 §3) these land beside 009's `PropagationSettings` |
| 6 | `simulate/iq.py` *(edit)* | + ≈ 20 | the image paths join the direct ones before the steering vectors are formed. `synthesise` is in `simulate/iq.py` from architecture-002's refactor PR 5, which precedes every Phase 6 scenario PR (architecture-002 §3) |
| 7 | `verify/height_finding.py` *(new)*, `figures/` *(edit)* | ≈ 340, + ≈ 60 | the stage holds no maths but the lobe period P = λx/(2z_c): estimators and bound come from the library; FB- and FBSS-MUSIC are calls to existing functions |
| 8 | config, tests | — | every earlier scenario passes its `[verify]` table unchanged (`surface=None` changes nothing) |

---

## 6. Acceptance Criteria

Unit criteria live in `tests/test_multipath.py` (A1–A8) and `tests/test_likelihood.py` (A9, A10).
Scene criteria are `[verify]` keys of the `height_finding` stage in
`config/scenario_021_low_angle_sea.toml`, run by `tests/test_scenarios.py`: the 200-scan items
(A11–A14) are Monte Carlo over the config's one seed and marked slow, and their bounds are set
against five seeds (§3.3); the fast suite runs three scans and checks A8's and A9's noiseless
identities and the stage's columns. Numbers come from the prototype. Keys carry the
`[height] methods` label they judge, as the `doa` stage's `<label>_rmse_crb_max` do.

```toml
[verify]
stages = ["geometry", "iq", "rd", "detect", "height_finding"]
# A11: MUSIC with one source more than 10 m off on at least 90 % of scored scans
# (prototype 0.980 of 196; five seeds 0.980-0.990).
music_height_error_min_m = 10.0
music_failure_fraction_min = 0.90
# A12: multipath_ml within 1 m on at least 90 % (0.944; five seeds 0.934-0.969), median under
# 1 cm (0.0032 m); every larger error a whole number of lobe periods, round(e/P) != 0, to 0.1 of
# a period (worst 0.0093; five seeds 0.0150).
multipath_ml_height_error_max_m = 1.0
multipath_ml_within_fraction_min = 0.90
multipath_ml_height_error_median_max_m = 0.01
multipath_ml_slip_tolerance = 0.1
# A13: the coherent-pair fixes and the free fits pay for not modelling the sea
# (medians 0.4117, 0.4640, 0.3841, 0.1942 m).
fb_music_height_error_median_min_m = 0.1
fbss_music_height_error_median_min_m = 0.1
deterministic_ml_height_error_median_min_m = 0.1
multipath_ml_free_image_height_error_median_min_m = 0.05
# A14: off the slips, sqrt(mean((e / sigma_CRB)^2)) per scan (1.016; five seeds 0.947-1.070).
multipath_ml_rmse_crb_min = 0.8
multipath_ml_rmse_crb_max = 1.25
# A8, A9: the noiseless peak cell is g F_T a_c, and multipath_ml returns the truth from it.
snapshot_model_tolerance = 1e-9
noiseless_height_error_max_m = 1e-5
```

| # | Criterion | Bound (measured) | Why this tolerance | Where |
| :--- | :--- | :--- | :--- | :--- |
| A1 | **Sea water, P.527-6**: ε_c at 9.8 GHz, 35 ppt = 51.3165 − 40.100j (10 °C), **55.674 − 37.798j** (15 °C), 59.5655 − 34.550j (20 °C), 62.594 − 30.580j (25 °C); σ 3.8087, 4.2914, 4.7913, 5.3064 S/m; ε_∞ 3.2107 at 15 °C; at S = 0 the factors of eqs. (17)–(21) are 1 and σ_sw = 0 (eq. (24)), so ε_sw is §5.1.1's pure-water form, eqs. (5)–(7); refuses 268 K and 41 ppt; a second golden value, MATLAB's `earthSurfacePermittivity` documentation example (opened by this spec's method check; not a reference) at 9 GHz, 30 °C, 35 ppt: ε′ 64.9968 and ωε₀ε″ 13.183 S/m, which a form of eq. (17) with a T·S term (§3.4) fails (65.2599) | ±5e-4 on each printed component (the prototype's precision); the S = 0 identity `rtol = 1e-12` | golden values from this spec's reading of the PDF; the earlier prototype's slip in ε_∞ gives 55.660 − 38.119j and fails by 0.32 | unit |
| A2 | **Fresnel**: at 20 − 10j and 0.1°, \|Γ_h\| = 0.999269 (009 §4.3); at the P.527 sea, \|Γ_h\| 0.999591, 0.998775, 0.997958, 0.995921, 0.979797 and \|Γ_v\| 0.972800, 0.920572, 0.871069, 0.758047, 0.220330 at 0.1, 0.3, 0.5, 1 and 5°; pseudo-Brewster min \|Γ_v\| 0.14810 at 6.959°; \|Γ + 1\| at 1e-6 rad ≤ 1e-6 for h (2.453e-07) and ≤ 1e-4 for v (1.651e-05) | ±5e-6 on magnitudes, ±0.001° on the angle | closed forms; 009's number reproduced by an independent implementation | unit |
| A3 | **Ament**: r = 0.447945, 0.040262 and 2.628e-06 at 1°, 9.8 GHz for H′ = 0.5, 1 and 2 m crest-to-trough (σ_h = H′/(2√2)); r = 1 at σ_h = 0 and at ψ = 0 | `rtol = 1e-6`; the last absolute 1e-6 | closed form; reading H′ as σ_h changes r by orders of magnitude | unit |
| A4 | **Divergence** (Kerr, [3] eq. (3.15)): h₁ 20 m, h₂ 10 m, a_e = `FOUR_THIRDS_EARTH_RADIUS_M`, specular split d₁ = x h₁/(h₁ + h₂): D = 0.978887, 0.916665, 0.842194, 0.675318 at 5 000, 10 440, 15 330, 26 151.4 m; D → 1 as `effective_earth_radius_m` → ∞ | ±5e-6 | closed form | unit |
| A5 | **Two-ray over a flat conductor** (Γ = −1, isotropic), 009's 20 m antenna and 10 m target: F = 2.000000 at 4h₁h₂/λ = 26 151.425 m; ≤ 1e-5 at 2h₁h₂/λ = 13 075.713 m (9e-6); 0.891436 at 15 330 m; 1.425101 at 10 440 m | ±1e-6 | exact image geometry | unit |
| A6 | **Two-ray against 009's oracle**, with 009's 3° Gaussian beam at 0° tilt: +6.0174 dB at 26 151.4 m and −52.5325 dB at 13 075.7 m (009 A16's PE: +6.0174, −52.53); against the paraxial image solution (009 §3.5's start field propagated in closed form; a far-field form, pattern × Fresnel phase, gives 0.0490 and 0.1016 dB and fails), which 009's PE equals to 1e-14 within 5 km (009 A1), every metre from 2 to 40 km at 10 m: ≤ 0.05 dB where F > −10 dB (0.04424, at 2 160 m), ≤ 0.1 dB everywhere (0.092). **Baseline**: the isotropic two-ray against the same, 0.53895 dB off at 2 000 m and 0.0032 dB at the first lobe | ±5e-4 dB at the two points; the bands as stated | a consistency check of two approximations of the full-wave field: ray and paraxial phases differ at second order; the pattern ratio is the whole 0.54 dB near the radar. 0.05 and 0.1 dB are round margins above the measured 0.044 and 0.092 dB, not a derived bound on the second-order difference (inferred: the prototype records no other reason) | unit (paired with 009 A16) |
| A7 | **Image path = composite steering**: `surface_image_paths` plus per-path `steering_vectors` equals §3.4's a_c; against exact spherical per-element distances at scan 0, the largest element difference is 1.056e-02, with the image ray scaled by Γ_h | identity ≤ 1e-12; that difference ≤ 0.02 | the plane-wave model about the phase centre is the repo's; the gap is near-field curvature over 1.71 m at 12 km | unit |
| A8 | **Γ's sign survives synthesis**: the image path's `amplitude_linear` is its parent's × ρ′ and its `scattering_phase_rad` its parent's + arg ρ′; through `simulate.iq.synthesise` the noiseless peak cell equals g F_T a_c per channel, F_T = \|F\| real | `snapshot_model_tolerance` 1e-9, scenario 006's tolerance for the same generator | a product through the unchanged generator; Γ put in `amplitude_linear` instead makes the image in-phase and fails by order 1 | unit; `[verify]` |
| A9 | `multipath_ml` on the noiseless scan-0 snapshot returns 50 m, and so does `reflection_coefficient=None` | ≤ 1e-5 m (−3.15e-07, −2.77e-07 m) | the refinement's 1e-7 m tolerance, with room | unit; `[verify]` |
| A10 | The bound: `crb_multipath_height_m` equals `crb_deterministic` with D = ∂a_c/∂h by central difference; on the scored scans 0.0018 to 0.0404 m (median 0.0049 m) | `rtol = 1e-6` against the difference quotient | one-parameter form of [5] eq. (4.1) | unit |
| A11 | **Baseline fails**: MUSIC with one source more than 10 m off on at least 90 % of scored scans; with no noise its median error is still 49.893 m | `music_failure_fraction_min` 0.90 (0.980, 192 of 196; Wilson 95 % interval 0.949–0.992; five seeds 0.980–0.990, pooled 0.985 of 980); noiseless median ≥ 40 m (49.893) | a bias, not noise: the noiseless value is the proof. 0.90 is a round fraction below the five seeds' least (0.980) and the config seed's Wilson lower end (0.949) (inferred: no repo-wide pass fraction exists; 011's NEES fractions use 0.9 for another quantity) | `[verify]` (200 scans: slow); the noiseless median a slow unit test, the scored scans synthesised without noise |
| A12 | **Current succeeds**: `multipath_ml` within 1 m on at least 90 % of scored scans, median under 0.01 m, and every larger error a whole number of lobe periods: \|e/P − round(e/P)\| ≤ 0.1 with round(e/P) ≠ 0, P = λx/(2z_c) at the truth's ground range | 0.944, 185 of 196 (Wilson 95 % interval 0.902–0.968; five seeds 0.934–0.969, pooled 0.947 of 980); 0.0032 m (five seeds 0.0028–0.0036 m); slips of 1 and 2 periods, worst 0.0093 off a whole period (five seeds: 1, 2, 4 and 5 periods, worst 0.0150) | the lobe-period ambiguity is the method's known failure, and it lands on whole periods; the slip test catches any other error. 0.90 is a round fraction below the five seeds' least (0.934) and the config seed's Wilson lower end (0.902), A11's value kept for the pair (inferred) | `[verify]` (slow) |
| A13 | **The price of not modelling the sea**: median error ≥ 0.1 m for FB-MUSIC, FBSS-MUSIC and deterministic ML with two free sources, ≥ 0.05 m for `multipath_ml` with the image amplitude free | 0.4117, 0.4640, 0.3841 m; 0.1942 m (five seeds: 0.3766–0.4645, 0.3980–0.4815, 0.3513–0.3841, 0.1533–0.1942 m) | 60 to 145 × A12's median; at least 3× margin on every seed | `[verify]` (slow); those methods' rows of `height.csv` |
| A14 | **At the bound**: off the slips, √mean((e/σ_CRB)²) over scored scans, each error over its own scan's bound (§3.4) | 0.8 to 1.25 (1.016 over 185 scans; five seeds 0.947–1.070, pooled 1.021 over 928; mean e/σ_CRB −0.000) | an efficient, unbiased estimator gives 1 with a standard error of 1/√(2n), about 0.05 here: the band is 3.85 of them below 1 and 4.81 above, symmetric in the ratio's logarithm (0.8 = 1/1.25), and the five seeds (0.947–1.070) clear both ends by at least 2.8. Above it, the errors exceed the bound; well under 1, the bound was computed too loose (the wrong SNR or noise). The ratio of the RMSE to the bound's RMS is not used: dominated by a few low-SNR scans, it swings 0.849–1.202 over the five seeds, though each snapshot and its bound use the same SNR | `[verify]` (slow) |
| A15 | Cost: `multipath_ml` per scan on 14 950 heights | ≤ 0.5 s (55.3 ms median, five runs in parallel on one machine) | vectorised over the grid; 9× margin | `test_performance.py` (`benchmark`) |

---

## References

.. [1] L. V. Blake, "Machine plotting of radar vertical-plane coverage diagrams," NRL Report 7098,
       Naval Research Laboratory, 25 June 1970 (AD 709 897). Eqs. (3)–(10), (20), (29)–(31) read
       in its OCR text layer; eq. (20)'s exponent is garbled there and is read from its legible
       structure and the paragraph below it.
.. [2] ITU-R, "Electrical characteristics of the surface of the Earth," Recommendation ITU-R
       P.527-6, 09/2021, Annex 1 §5.1–5.1.2, eqs. (8)–(27): read from the PDF, the Greek letters
       and the S and T symbols recovered from the embedded fonts' glyph outlines.
.. [3] "Low altitude radar wave propagation modelling," PhD thesis, Middle East Technical
       University, May 2007: eq. (3.15), Kerr's approximation to the divergence factor, and
       (A.18)–(A.20); structure legible in the text layer.
.. [4] R. O. Schmidt, "Multiple emitter location and signal parameter estimation," *IEEE Trans.
       Antennas Propag.*, vol. 34, no. 3, pp. 276-280, 1986.
.. [5] P. Stoica and A. Nehorai, "MUSIC, maximum likelihood, and Cramer-Rao bound," *IEEE Trans.
       Acoust., Speech, Signal Process.*, vol. 37, no. 5, pp. 720-741, 1989.
.. [6] J. Li and P. Stoica, "Efficient mixed-spectrum estimation with applications to target
       feature extraction," *IEEE Trans. Signal Process.*, vol. 44, no. 2, pp. 281-295, 1996.
.. [7] T. Lo and J. Litva, "Use of a highly deterministic multipath signal model in low-angle
       tracking," *IEE Proc. F*, vol. 138, no. 2, pp. 163-171, 1991 (bibliographic record only).
.. [8] É. Bossé, R. M. Turner and E. S. Riseborough, *IEEE Trans. Aerosp. Electron. Syst.*, 1995
       (search record only: title, volume and pages not seen).
.. [9] Y. Bar-Shalom, A. Kumar, W. D. Blair and G. W. Groves, *IEEE Trans. Aerosp. Electron.
       Syst.*, vol. 30, no. 3, pp. 973-979, 1994 (bibliographic record only).
.. [10] T.-J. Shan, M. Wax and T. Kailath, "On spatial smoothing for direction-of-arrival
        estimation of coherent signals," *IEEE Trans. Acoust., Speech, Signal Process.*, vol. 33,
        no. 4, pp. 806-811, 1985 (as cited in the repo's array module).
.. [11] S. U. Pillai and B. H. Kwon, "Forward/backward spatial smoothing techniques for coherent
        signal identification," *IEEE Trans. Acoust., Speech, Signal Process.*, vol. 37, no. 1,
        pp. 8-15, 1989 (as cited in the repo's array module).
