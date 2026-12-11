# Scenario 009 — Over the sea and behind a ridge: the split-step parabolic equation, ducts, terrain and the propagation factor

## Read this first

This scenario is about where a radar near the ground can see. Free space, which every earlier
scenario assumes, fails there. The sea's reflection adds to the direct wave in lobes and cancels it
in nulls; a duct, an air layer that bends rays down, carries energy past the horizon; a ridge's
crest bends (diffracts) some into its shadow. One solver, the split-step parabolic equation (PE,
§1's Words), handles all three by marching the beam out in range over a grid of heights. Its
**propagation factor** F, the field over the free-space field, scales power by F² out and F² back: F⁴.

Each of the three variants below, P1 to P3, sets two predictions side by side against the simulated
radar's detections, scan by scan. The **baseline** is the textbook budget (free space within the
line of sight, else nothing); the **current** method is that budget times F⁴. Each predicts a
detection when the signal-to-noise ratio reaches 13.183 dB. The current must agree every scan and
the baseline never: acceptance criteria A19 and A20 (an A label is a criterion of §6).

- **P1, two small aircraft 10 m over the sea**: the one the budget calls 3.8 dB short sits in a lobe
  (F = +5.24 dB) and is detected. The one it calls 2.9 dB over sits in a null (F = −20.70 dB): never.
- **P2, a vessel 60 km out, past the horizon**: a 20 m evaporation duct, resting on the sea, holds F
  within 2.2 dB of free space (without it, F = −68.41 dB), so it is detected every scan.
- **P3, a helicopter behind a 70 m ridge**: diffraction leaves F = −15.10 dB, and the PE matches the
  exact integral over a knife edge, a ridge of no thickness, within 0.02 dB (A21). Detected every scan.
- **Build**, in this order, in one PR at architecture-002's build order 1, after its refactor PR 2
  creates `propagation/` (§5): F in `free_space.py`; `swerling.py`; the PE solver; `refraction.py`;
  the `[propagation]` loader; F through the simulated radar; the `propagation` stage; configs.
- **Edges**: the loader refuses the configs §3.2 lists, each with its reason; an
  impedance ground whose field would grow with height raises (§3.5); without `[propagation]`, F = 1.

## 1. Status & Purpose

**Status: specified, not implemented.** It depends on refactor PR 2 of
`spec/architecture-002-packages.md`, which moves `propagation.py` to `propagation/free_space.py`,
and on today's pulsed generator, receive chain and detector. It needs nothing from specs 007, 008 or
010–016, but builds first, so its PR creates 013's `one_way_received_power_w` and 017's exact
`swerling.py` functions to their contracts (§4.6).

**Amendment** (§4.10): refraction from ITU-R P.453-14 (ITU-R, below) in `propagation/refraction.py`
(refractivity, water-vapour pressure, the refractive index, the effective Earth radius, the radar
horizon), a terrain file `[propagation] terrain_path`, and D38's open question answered by ITU-R
P.527-6 through spec 021. Its acceptance items are A23–A28.

**Words**, each used in this one sense below:

- **PE**: the wave equation kept to its forward-going, near-horizontal part and marched out in
  range; **split-step** alternates diffraction (in the height transform) and refraction [1].
- **F**: the field at a point over the same antenna's free-space field (D36), quoted as 20 log₁₀ F.
- **Variant**: one of the configs P1–P3; its **scene** is its atmosphere, ground and terrain. The
  **PE map** is F over ground range and height from one solve; its **prediction** for a target is
  detected or not by its SNR with F against §4.5's line.
- **SNR**: signal-to-noise ratio, the repo's integrated figure on the range–Doppler map (25 samples
  × 256 pulses, on an exact bin); **SNR with F** includes F⁴, **free-space SNR** does not.
- **IQ chain**: the simulated radar, from in-phase and quadrature (IQ) samples through pulse
  compression and the Doppler FFT (fast Fourier transform) to CFAR (constant false-alarm rate)
  detection; **CA-CFAR** sets a cell's threshold from the mean of its reference cells. **Pd**,
  **Pfa**: the probabilities of detection and of false alarm. **Swerling 0**: a steady cross-section.
- **N**: refractivity (n − 1)·10⁶ in N-units, n the refractive index; **M**, modified
  refractivity, adds the Earth's curvature (M-units, §3.5). A **duct** is a layer where M falls
  with height and traps rays: an **evaporation duct** rests on the sea; **surface** and **elevated**
  ducts are §3.5's trilinear profiles. **4/3 Earth**: the standard atmosphere's bending as straight
  rays over an Earth of 4/3 its radius; the **line of sight** is a straight ray over that Earth, and
  its **radar horizon** is where that Earth hides a target.
- **ν**: a knife edge's height above the line of sight in Fresnel-zone units (§3.5); F(ν) is the
  single-edge diffraction factor. **ITU-R**: the International Telecommunication Union's radio
  sector, whose Recommendations P.453 and P.527 give the refractive index and sea permittivity.

### 1.1 Upstream inspiration

Roles: **Current** is built here; **Baseline** is the textbook figure; an oracle is a closed form.

| Upstream | What it is | What radar-forge takes | Licence | Role |
| :--- | :--- | :--- | :--- | :--- |
| Grábner & Kvičera 2003 [1] | The narrow-angle PE and its Fourier split step, derived from the wave equation over a spherical Earth; conductor boundary conditions by odd and even extension; the height step from the largest propagation angle; the start field from the antenna pattern | eqs. (6), (7), (10), (16) with j → −j (§3.5); the height-step rule eq. (18); §3.3's boundary conditions | open-access journal, written from equations | **Current** (the solver) |
| Prohira et al. 2021 [2] | A wide-angle split-step PE (in ice); the Feit–Fleck operator and the split-step update | the Feit–Fleck propagator, App. A eq. (A12), with the update of (A14)–(A17) | arXiv preprint, written from equations | **Current** (option) |
| Iqbal & Jeoti 2014 [3] | A split-step wavelet PE; symmetric splitting, a Hanning absorber, and the discrete mixed Fourier transform (DMFT) for an impedance ground, step by step | eq. (12) and p. 990 (symmetric splitting, second order; taken with its operators in the other order, §3.5), eq. (3) (absorber), §4.1–4.2, eqs. (16)–(25) (DMFT) with eq. (23) corrected (D38) | open-access journal, written from equations | **Current** |
| Zhao & Huang 2010 [4] | PE over a rough sea in an evaporation duct | eq. (2) (modified refractivity), eqs. (3)–(7) (impedance condition from the Fresnel coefficient), eq. (11) (log-linear evaporation duct) | open-access journal, written from equations | **Current** |
| Zhao, Huang & Wang 2012 [5] | Tracking duct structure from sea clutter | eq. (1), the trilinear surface-based and elevated duct | CC BY 3.0, written from equations | **Current** |
| Sit & Earls 2019 [6] | Evaporation-duct inversion with a PETOOL-based PE | the same log-linear profile, eq. (1), with c = 0.13 M-units/m; F as the field magnitude scaled by its free-space value (their §2.2, paraphrased) | arXiv preprint | Cross-check |
| Dockery 1998 [7] | A review of operational PE models and their methods | the **knife-edge terrain method**, p. 286: "a perfectly conducting knife-edge at each range with height equal to the terrain height" (p. 285: PE developers have "gravitated toward" terrain-flattening transforms such as the shift map, §4.7); the Leontovich impedance boundary and the mixed Fourier transform, pp. 285–286 | journal, open access | **Current** (terrain) |
| Rappaport et al. 2017 [8]; ITU-R P.526-16 [16] | Knife-edge diffraction for 5G (fifth-generation mobile) links; the ITU-R standard for diffraction | F(ν) and ν, [8] eqs. (1)–(3); the same ν and \|F\| in [16] §4.1, eqs. (26), (30) | arXiv preprint, written from equations; ITU publication | **Baseline** oracle |
| Kuttler & Dockery 1991 [9]; Dockery & Kuttler 1996 [10]; Beilis & Tappert 1979 [11]; Donohue & Kuttler 2000 [12] | The Fourier split-step theory; the mixed-transform impedance algorithm; terrain-flattening coordinates; the shift map | nothing directly: seen only as cited by [3], [4] and [7] | papers, records only | Not built (§4.7) |
| PETOOL (Ozgun et al. 2011, as cited by [6]); paraPropPython | MATLAB and Python split-step PE codes | names only; no file opened | GPLv3: structure only | Cross-check by name |
| `propagation/free_space.py` `received_power_w`; `constants.FOUR_THIRDS_EARTH_RADIUS_M` | The radar equation (Willis eq. (4.1)) and the 4/3-Earth radius (Skolnik §8.4, as `constants.py` cites it) | free space within the 4/3-Earth line of sight: the textbook budget every variant tests against | this repo | **Baseline** |
| ITU-R P.453-14 (08/2019) [13] (amendment) | The radio refractive index: n from N, N from dry pressure, temperature and vapour pressure, vapour pressure from relative humidity | eqs. (1), (2), (5), (8), (9) with EF_water (the enhancement factor); eq. (7) as a test oracle only; the reference profile's N₀, h₀ (§2.1, eqs. (11)–(12)) as a gradient contrast; §5, Fig. 12 for the surface and elevated duct types (§3.5) | ITU publication, all rights reserved: the model is implemented, no text copied | **Current** (refraction) |
| Doerry 2013 [14] (amendment) | Earth curvature and refraction for radar, Sandia report | the radar horizon as the path range to zero grazing and its √(2kR_e h) approximation, eq. (15), one-sided (the two-height sum is derived); k from the index gradient, eq. (31) (structure; symbols partly lost in the text layer); "k = 4/3 is merely a convenient approximation" (§2.2) | US government report, unlimited release | **Current** (horizon) |
| ITU-R P.527-6 [15], through spec 021 (amendment) | Sea-water complex permittivity | answers D38: 021's `sea_water_permittivity_linear` (021 D91) | ITU publication | Answers D38 |
| MATLAB `refractiveidx`, `effearthradius` (names only) | The same quantities in a toolbox | nothing; MATLAB's default gradient is quoted as one of several k values (§4.10.2) | proprietary | Cross-check by name |

## 2. Overview & Geometry

The radar stands on the coast of spec 007's site, its antenna 20 m above the sea, looking north;
positions are in the site's east-north-up (ENU) frame, one TOML config file per variant. Its X-band
(9.8 GHz) pulsed waveform, a linear frequency-modulated (LFM) chirp at a pulse repetition frequency
(PRF) of 2 kHz, its antenna and its receiver are shared by the three variants; only the transmit
power differs (§3.1). The PE marches the radar's elevation beam out along the ground range x, over
heights z above the surface, through the variant's atmosphere and over its ground.

```
  P1 standard atmosphere, sea      P2 evaporation duct, sea          P3 flat earth, a ridge
  (R) 20 m                         (R) 20 m                          (R) 20 m        . (H) 100 m
   \ \  lobes and nulls            ~~~~~~~~~~ duct, 20 m ~~~~~(C)       \      |\ .     20.0 km
    \  (N) 10 m, 10.44 km:            trapped: F -0.04 dB at          \.....| \  helicopter
     \     F -20.70 dB                60 km, 10 m, 1.91 horizons       ridge | 70 m at 10 km,
      \ (L) 10 m, 15.35 km:        standard atmosphere there:          effective edge 70.05 m,
         F +5.24 dB                   F -68.41 dB                      10.1 m above the line of
                                                                       sight, nu 1.15
  ______ horizon 31.47 km ____     ________________________________  _____|________________

  (R) radar: 34.7180 N, 76.6720 W, 20 m; 9.8 GHz, 10 us LFM, 2 MHz, PRF 2 kHz, 256 pulses
```

### 2.1 Why the budget is wrong three ways

Cross-sections are in dBsm, decibels over 1 m².

| Variant | Target | Free space within the line of sight says | What the PE says |
| :--- | :--- | :--- | :--- |
| **For the user guide.** **P1** `standard_atmosphere` | two small aircraft hovering at 10 m over the sea, −15 dBsm | the small aircraft in the lobe at 15.35 km is 3.8 dB short of detection (free-space SNR 9.350 dB against 13.183 dB); the one in the null at 10.44 km is 2.9 dB over it (16.045 dB) | the sea's reflection adds 10.47 dB two-way to the first and takes 41.40 dB from the second: the opposite predictions |
| **P2** `evaporation_duct` | a vessel whose superstructure stands 10 m above the sea, 60 km out, closing at 11.9496 m/s (23.2 knots, exactly 100 rate bins), 8 dBsm | beyond the horizon in 10 of 10 scans: nothing; the standard-atmosphere PE agrees (F = −68.41 dB, −136.8 dB two-way; SNR −110.5 to −108.2 dB) | on this track a 20 m evaporation duct holds F within 2.2 dB of free space: detected at 24.5–28.6 dB. The duct's field is modal: 4 m lower, or a duct 2 m shallower, and the vessel is lost (§3.3's last P2 row) |
| **P3** `ridge` | an air-ambulance helicopter hovering at 100 m over a landing site, 20 km out, behind a 70 m ridge whose effective edge (§3.5) stands 10.1 m above the line of sight, 15 dBsm | the ridge blocks the line of sight: nothing (free space would give 54.73 dB) | diffraction over the crest: F = −15.10 dB one way, 30.2 dB lost two-way, detected at 24.53 dB |

### 2.2 The chain

```
  config/scenario_009_{standard_atmosphere,evaporation_duct,ridge}.toml
          |  [[target]] fixed ENU geometry   [propagation] (new)
          v
  scenario.py           truth_geometry (unchanged); propagation_factors (new)       D40
          |               enu_to_ground_range_height_m -> (x, z) per target per scan
          v               split_step + propagation_factor_linear, solved once a run
  propagation/parabolic_equation.py   (new)                                         D36-D39
          |   standard_atmosphere | evaporation_duct | surface_duct | elevated_duct
          |   gaussian_beam_start_field, absorbing_layer, split_step, propagation_factor_linear
          v
  propagation/free_space.py   line_of_sight_paths(..., propagation_factor_tx_linear,
          |                     propagation_factor_rx_linear)  (widened: power x F_T^2 F_R^2)
          v
  pipeline.synthesise -> signal.pulsed_baseband        (generator unchanged)
          |   cube (256 pulses, 256 or 128 gate samples) per scan
          v
  pulse_compress -> doppler_fft -> cfar_detect -> plots (unchanged)
          |
          v
  verify/propagation.py          "propagation" stage (new): the map's prediction and each
          |                       baseline's against the IQ chain's detections   D40
          v
  truth.csv, detections.csv, rd_*.png (unchanged); propagation.csv, coverage.png (new)
```

## 3. Parameter Matrix

### 3.1 Radar and site (`[site.tx]`, `[[burst]]`, `[receiver]`)

| Parameter | Value | Source |
| :--- | :--- | :--- |
| Site | 34.7180 °N, −76.6720 °E, `altitude_m` 20.0: the antenna height above the surface | spec 007's synthetic coast, with the antenna at 20 m where 007's is at 10 m; the PE's surface is a sphere of radius `EARTH_RADIUS_M` tangent at the site, not the ellipsoid (60 km north the ellipsoid lies 0.653 m below that sphere) |
| `[scenario]`, `[scans]` | `seed` 20261113; `start_time_s` 0.0, `duration_s` 10.0, `scan_period_s` 1.0: ten scans, t = 0 … 9 s (A17's P2 band is for these ten) | as scenarios 004–006 |
| Waveform | pulsed LFM, `carrier_frequency_hz` 9.8e9, `bandwidth_hz` 2.0e6, `chirp_duration_s` 10e-6, `prf_hz` 2000, `sample_rate_hz` 2.5e6, `n_pulses` 256 | repo X-band; the PRF leaves 149.896 km of bistatic range unambiguous |
| `transmit_power_w` | **100** (P1), **10 000** (P2, P3) | set so each baseline lands on the wrong side of the threshold (§3.3) |
| `gain_tx_dbi`, `gain_rx_dbi`, `noise_figure_db` | 30.0, 30.0, 3.0 | as scenarios 001–003 and 005 |
| Range gate (bistatic) | `range_gate_start_m` **16 000** / 114 000 / 34 000, `n_gate_samples` **256** / 128 / 128 (P1 / P2 / P3); the gates open on samples 133, 951 and 284 | the **gate rule**, which the loader enforces with a `profile` (§3.2): every target's delay d, in samples from the gate's first, satisfies `n_train + n_guard` ≤ d and d + `n_samples_per_chirp` + `n_train + n_guard` ≤ `n_gate_samples` (20 ≤ d ≤ 211 for P1, ≤ 83 for P2 and P3). So the whole echo (25 samples) is recorded, and CFAR's 20 cells either side of it neither wrap around the gate's ends nor reach its last pulse length, where compression is partial. Here d = 123.000 (lobe) and 41.121 (null); 49.691 to 47.897 (P2, scans 0–9); 50.000 (P3) |
| `[detection]` | `pfa` 1e-6, `n_train` 16, `n_guard` 4, `variant` `"ca"`, `merge_range_bins` 1.0, `max_bistatic_range_rate_mps` 30.0 (under the 30.59 m/s half span; the settings default of 400 m/s is not) | as scenario 004 |

### 3.2 Targets and environments per variant (`[[target]]`, `[propagation]`)

Targets are fixed ENU geometry (`position_enu_m`, `velocity_enu_mps`), built from a ground range
and a height by the inverse of `enu_to_ground_range_height_m` (§3.5) and rounded to 1 mm.

| | **P1** `standard_atmosphere` | **P2** `evaporation_duct` | **P3** `ridge` |
| :--- | :--- | :--- | :--- |
| Targets (TOML order) | `small-aircraft-lobe` [0.0, 15349.347, −28.49], −15 dBsm; `small-aircraft-null` [0.0, 10440.012, −18.554], −15 dBsm; both still | `vessel` [0.0, 59999.207, −292.528], velocity [0.0, −11.949636, 0.0] (100 rate bins closing), 8 dBsm | `helicopter` [0.0, 20025.976, 80.0], still, 15 dBsm |
| Ground range, height (scan 0) | 15 349.338 m, 10.0002 m (slant 256.000 samples); 10 440.000 m, 9.9999 m | 60 000.000 m, 10.0002 m (scan 9: 59 892.458 m, 8.9883 m; it loses 0.1124 m of height a scan on its straight ENU track) | 20 025.976 m, 100.000 m (slant 334.000 samples) |
| `profile` | `"standard_atmosphere"` | `"evaporation_duct"`, `duct_height_m` 20.0 | `"homogeneous"` |
| `earth` | `"spherical"` | `"spherical"` | `"flat"` (D40) |
| `terrain` | none | none | `[[0.0, 0.0], [9900.0, 0.0], [10000.0, 70.0], [10100.0, 0.0]]`: one knife edge at 10 km, zeroing samples 0 … 700 (z ≤ 70 m); effective edge 70.05 m (§3.5) |
| `ground`, `polarisation` | `"conductor"`, `"horizontal"` (all three; D38) | | |
| `propagator` | `"narrow"` (all three; D37) | | |
| `elevation_beamwidth_deg`, `elevation_tilt_deg` | 3.0, 0.0 (all three) | | |
| `height_step_m`, `max_height_m`, `range_step_m`, `absorber_fraction` | 0.1, 400, 100, 0.25 | 0.1, 400, 100, 0.25 | 0.1, 600, 100, 0.25 |
| `baselines` | `["line_of_sight"]` | `["line_of_sight", "standard_atmosphere"]` | `["line_of_sight"]` |

`[propagation]` keys and defaults: `profile` (`"standard_atmosphere"`, `"evaporation_duct"`,
`"surface_duct"`, `"elevated_duct"`, `"homogeneous"`); `surface_m_units` 330.0; `duct_height_m`
(evaporation); `base_height_m`, `thickness_m`, `m_deficit_m_units`, `lower_slope_m_units_per_m`
(surface and elevated); `earth` (`"spherical"`, or `"flat"` with `"homogeneous"` only); `ground`,
`polarisation`, `propagator`; `relative_permittivity_linear = [real, imaginary]` (impedance only,
ε_r − j60σλ, the imaginary part negative); `elevation_beamwidth_deg`, `elevation_tilt_deg`;
`height_step_m`, `max_height_m`, `range_step_m`, `absorber_fraction`; `terrain` (pairs
`[ground_range_m, height_m]`, linear between them, zero outside, sampled on the march grid);
`baselines`. `terrain` is meant for ridges and obstacles, the shapes the knife-edge method suits
(D39, inferred); the loader accepts any profile. The amendment (§4.10) adds:

- `terrain_path`: a CSV (comma-separated values) file of the same pairs, for the same shapes,
  refused beside `terrain`; both spellings pass one check in `PropagationSettings` (§4.10.4).
- `refractive_index_linear` (added here, read by spec 018; default 1.0) or, instead of it, all three of
  `air_total_pressure_hpa`, `air_temperature_k` and `relative_humidity_percent`, from which the
  loader computes n (§4.10.1).
- `profile` with no default, as the PE's switch. A table with neither `profile` nor PE keys is
  accepted and gives F = 1: it solves nothing, holds only n, and may sit beside `[site.rx]` (the
  bistatic scenes of 002 and 019 need n there). With `profile`, every key and refusal here applies.

The loader refuses, each for its reason:

- a grid that breaks D37's height-step rule: it under-samples the beam's steepest angle (§4.2);
- a terrain point above half the absorber's foot: D37 keeps the crest, as the targets, clear of
  the absorbing layer;
- a table with `profile` beside a `[site.rx]`: the map is monostatic (D36);
- with `profile`, a target that breaks §3.1's gate rule in any scan: its echo would be cut, or CFAR's
  reference cells would reach the gate's partly compressed end;
- one or two air keys (n needs all three), or the air keys beside `refractive_index_linear` (two
  sources for one n);
- any PE key (`earth`, `ground`, `terrain`, `terrain_path`, the grid keys, `baselines`, ...) in a
  table without `profile`: a forgotten `profile` fails at load instead of giving F = 1.

### 3.3 Derived budgets

Computed with radar-forge's `received_power_w`, its pulsed chain and CA-CFAR (F from the
prototype solver), quoted verbatim. SNR is §1's, P_r F⁴/(kT₀F_n f_s) × 25 × 256 (F_n the noise
figure); straddle loss, the SNR lost when a target falls between range samples, is quoted beside it.

| Quantity | Value |
| :--- | ---: |
| λ; k₀ | 0.0305911 m; 205.3928 rad/m |
| Noise per sample; processing gain | 1.9972e-14 W; 25 × 256 = 38.062 dB |
| Range sample (bistatic); rate bin (bistatic) | 119.917 m; 0.23899 m/s (span 61.1821 m/s) |
| **Required SNR**: Pd 0.9 at Pfa 1e-6, Swerling 0, one cell, ideal detector | **13.183 dB** (Pd at 20 dB 1.000000000; at 10 dB 0.2480; at 0 dB 1.221e-04) |
| The chain's own detector: CA-CFAR over 32 reference cells at Pfa 1e-6, α = 17.2776 (12.375 dB), Swerling 0 | Pd 0.726384 at 13.183 dB; 0.997212 at 16 dB; 0.999999 at 18 dB; miss 7.327e-13 at 19.824 dB, 1.547e-55 at 24.530 dB |
| 4/3-Earth horizon, 20 m antenna to a 10 m target | 31 467.6 m (`radar_horizon_m`, §4.10.3) |
| P1 `small-aircraft-lobe`: F; SNR with F; free-space SNR | **+5.237 dB**; **19.824 dB**; **9.350 dB** (line of sight clear) |
| P1 `small-aircraft-null`: F; SNR with F; free-space SNR | **−20.700 dB**; **−25.356 dB** (Pd 1.0406e-06); **16.045 dB** |
| P2 `vessel`: F over 10 scans; SNR with F | −0.044 to −2.110 dB; **28.580 dB** at scan 0, 24.478 dB at scan 9 |
| P2: range straddle (rate on an exact bin), scans 0–9; SNR less it | −0.967, −2.379, −1.023, −0.409, −0.130, −0.946, −2.410, −1.040, −0.414, −0.122 dB; worst 23.629 dB (scan 6), CA-CFAR miss 1.052e-42 |
| P2: free-space SNR; line of sight; standard-atmosphere F and SNR | 28.667–28.698 dB; blocked by the Earth in 10 of 10 scans; **−68.411 dB**, −110.481 to −108.155 dB |
| **For the user guide.** P2 at 60 km: F against target height in the 20 m duct; against duct height at 10 m | 6, 8, 10, 12, 14 m: −18.74, −5.48, −0.04, +2.24, +3.21 dB; ducts of 16, 18, 19, 20, 21, 22, 24 m: −7.94, −9.73, −2.98, −0.04, +2.30, +4.36, +4.55 dB. Replacing scan 0's F (−0.044 dB) in its 28.580 dB with the new F (the SNR moves by twice F's change in dB), the vessel is lost 4 m lower (6 m: −8.81 dB; 8 m still gives 17.70 dB) or in a duct 2 m shallower (18 m: 9.22 dB), both under 13.183 dB |
| P3 `helicopter`: the effective edge's height above the line of sight at the ridge; ν | 10.1019 m; 1.1544 |
| P3: single-edge 20 log₁₀\|F(ν)\| [8]; exact aperture integral at the effective edge (§3.5); PE | −14.837 dB; −15.107 dB; **−15.0995 dB** |
| P3: one terrain sample more or fewer zeroed (effective edge 70.15 m / 69.95 m) | PE −15.1617 / −15.1706 dB, each within 0.0077 dB of the exact integral at its own edge |
| P3: SNR with F; free-space SNR; line of sight | **24.530 dB**; 54.729 dB; blocked by the ridge |
| Noiseless range–Doppler peak over the ideal coherent peak | P1 lobe −0.000 dB (the first draft's 18 km, 128-sample gate recorded 22 of the echo's 25 samples, 20 log₁₀(22/25) = −1.110 dB), null −0.478 dB; P2 as above; P3 −0.000 dB. The cube's peak equals `received_power_w` × F⁴ (A18) |
| The repo's chain (load_scenario, synthesise, scan_products, scan_plots), F applied per scan | detected within one bin: the map's prediction every time, the line-of-sight baseline's never (counts in A19) |
| False alarms on noise-only maps (400 maps each) | P1 0.390 per map against a design 0.0655, and 0.0800 inside the gate rule's 192 cells a Doppler row (d = 20 … 211) against 0.0492; P2 and P3 0.335 against 0.0328, and 0.0175 inside the 64 (d = 20 … 83) against 0.0164. Both inside rates were counted over 191 and 63 cells, without d = 211 and 83; the implementing PR recounts them over 192 and 64. The excess sits in the first 17 and last 31 range cells, whose wrapped reference cells reach the gate's partly compressed last pulse length (its noise up to 13.99 dB low); no `[verify]` key reads this rate |

### 3.4 Grid and cost per variant

| | P1 | P2 | P3 |
| :--- | ---: | ---: | ---: |
| Heights on the grid (`max_height_m / height_step_m + 1`) | 4001 | 4001 | 6001 |
| Range steps to the farthest target (scan 0) | 153 and a partial 49.338 m | 600 | 200 and a partial 25.976 m |
| Prototype solve for the targets' 10 scans | 0.47 s (lobe), 0.30 s (null) | 1.30 s | 0.69 s |
| F change at the final target positions (scan 0) with `range_step_m` halved / `height_step_m` halved / domain doubled | lobe −0.0000 / +0.0000 / −0.0000 dB; null −0.0008 / −0.0000 / −0.0001 dB | +0.0298 / −0.0001 / +0.0001 dB | +0.0001 / −0.0103 (effective edge 70.025 m) or −0.0091 (70.075 m): a 0.05 m grid cannot hold the edge at 70.05 m / +0.0003 dB |

One step (a discrete sine transform and three vector products) costs about 2 ms at 4001 heights,
3.3 ms at 6001, the mixed transform about the same; a solve is O(n_steps · n_heights log n_heights).

### 3.5 Mathematical contracts

Free-space conventions are scenario 001 §3.5's; the PE's sign is the repo's, a route's phase
−2πR/λ, so every published formula below written with exp(+jkx) or i is used conjugated.

| Contract | Statement |
| :--- | :--- |
| Reduced field | E(x, z) = u(x, z) e^{−jk₀x}/√x, x the ground range, z the height above the surface [1] eq. (7) with j → −j |
| Modified refractivity | M = (n − 1 + z/a)·10⁶, a = `EARTH_RADIUS_M` [4] eq. (2); m − 1 = 10⁻⁶ M in the PE. A flat ground with M(z) is the spherical Earth with n(z) [1] eq. (6) |
| Narrow-angle PE | ∂u/∂x = −(j/2k₀) ∂²u/∂z² − j(k₀/2)(m² − 1) u [1] eq. (10) with j → −j |
| Split step | u(x + Δx) = R·T⁻¹[D(p)·T[R·u(x)]], R the refraction factor over Δx/2, then the absorber (below): symmetric splitting, second order in Δx (local error O(Δx³) against O(Δx²) for the asymmetric form, [3] p. 990; [1] eq. (16) is asymmetric). [3] eq. (12) is the same splitting with the operators in the other order, equally accurate (derived). Narrow: D = e^{+jΔx p²/(2k₀)}, R = e^{−jk₀(Δx/2)(m² − 1)/2}. Wide (Feit–Fleck [2] eq. (A12)): D = e^{+jΔx(k₀ − √(k₀² − p²))}, the branch that decays for p > k₀; R = e^{−jk₀(Δx/2)(m − 1)} |
| Transforms | z_m = mΔz, m = 0 … N, p_q = qπ/(NΔz); every variant has Δz = 0.1 m and Δx = 100 m (§3.2). Conductor, horizontal: DST-I (the type-I discrete sine transform) on m = 1 … N−1, u₀ = u_N = 0 (odd extension); conductor, vertical: DCT-I (cosine) on m = 0 … N (even extension) [1] §3.3 |
| Impedance ground | ∂u/∂z + αu = 0 at z = 0 [4] eq. (3). α = −jk₀ sin ψ (1 − Γ)/(1 + Γ) [4] eq. (4) conjugated, Γ the Fresnel coefficient [4] eqs. (5), (6), n_s = √(ε_r − j60σλ) [4] eq. (7) conjugated (the imaginary part of `relative_permittivity_linear` is entered negative, and the loader refuses a positive one). Its grazing limit (Leontovich, [7] p. 285), used here: **α_h = −jk₀√(n_s² − 1)**, **α_v = −jk₀√(n_s² − 1)/n_s²**, principal square roots (`surface_impedance_per_m`). The plane-wave reflection it imposes on u = e^{−jp(z−h)} + R e^{+jp(z+h)} is R(p) = (jp − α)/(jp + α), which equals Γ(ψ) for the downgoing incident wave, **p = −k₀ sin ψ** |
| DMFT | r = 1/(1 + αΔz); `split_step` raises `ValueError` when \|r\| ≥ 1 (the discrete surface mode would grow with height). w_m = u_m − r u_{m−1}, m = 1 … N−1, w₀ = w_N = 0 [3] eq. (18); W = DST-I(w); C = Σ′ r^m u_m over m = 0 … N, the ends halved [3] eq. (24). Propagate W with D(p_q) and C with D(p_r), p_r = j ln(r)/Δz, principal logarithm; the wide D at this complex p takes the square root with Im ≤ 0, as for real p > k₀ ([3] step (6) prints the unreduced wide form; the narrow form e^{−jΔx(ln r/Δz)²/(2k₀)} is this spec's reduction of it). Inverse: w = DST-I⁻¹(W), w₀ = w_N = 0; u_p,0 = 0 and u_p,m = w_m + r u_p,m−1 for m = 1 … N (so u_p,N = r u_p,N−1) [3] eq. (22); **A = G(C − Σ′ r^m u_p,m)**, G = 2(1 − r²)/((1 + r²)(1 − r^{2N})) [3] eq. (25); u = u_p + A r^m [3] eq. (21). The pair is exact for fields with u_N = r u_{N−1}, which the absorber guarantees by holding u_{N−1} = u_N = 0 |
| Start field | u₀(z) = g(z − h) ∓ g(z + h) over a conductor (minus horizontal, plus vertical), g(z − h) alone over an impedance ground; g(s) = e^{−(s/w)²} e^{−jk₀ sin(θ_t) s}, the image's tilt reversed. Its pattern is the Fourier pair of the aperture ([1] p. 52; [7] p. 285): power e^{−4 ln 2 (θ/β)²} for **w = 2√(2 ln 2)/(k₀β)**, β the full 3 dB beamwidth (derived) |
| Absorber | after every step, full or partial, u ← u·w_h over the top n_a = round(`absorber_fraction`·N) samples, m = N − n_a … N, w_h(t) = (1 + cos πt)/2 with t = (m − N + n_a)/n_a from 0 at the layer's foot to 1 at the top [3] eq. (3) |
| Terrain | **knife-edge method** [7] p. 286: after each full step to x_i = iΔx, u(x_i, z_m) = 0 for m = 0 … m_t, **m_t = floor(t(x_i)/Δz + 10⁻⁹)** (so a height on a grid sample zeroes that sample); the edge the field sees sits half a sample higher, at the **effective edge (m_t + ½)Δz**, and ν, F(ν) and the exact aperture integral are evaluated there. P3: t = 70 m, m_t = 700, effective edge 70.05 m. `terrain_height_m[i]` is t(x_i), i = 0 … n_steps, n_steps = floor(max(`output_range_m`)/Δx) |
| Output ranges | a range off the march grid takes one partial step from the last march range (with refraction and the absorber, without terrain), not carried on |
| **Propagation factor** | **F(x, z) = \|u(x, z)\| / (1 + ξ²)^{−1/4}, ξ = 2x/(k₀w²)**: the field over the free-space beam's on-axis field at the same range, unit start amplitude (D36). \|u\| at a height between grid points is a cubic spline of Re u and Im u |
| Radar equation | P_r = `received_power_w`(…)·F_T² F_R², monostatic F⁴; one way, P·F² (spec 013 §3.5) |
| Ground range and height | x = a·atan2(√(e² + n²), a + h_a + u), z = √(e² + n² + (a + h_a + u)²) − a for ENU (e, n, u) from an antenna h_a above a sphere of radius a; flat (a → ∞): x = √(e² + n²), z = h_a + u (derived). The slant range in the radar equation stays `TargetGeometry`'s |
| `standard_atmosphere` | M = M₀ + 10⁶ z/(k a), k a = `FOUR_THIRDS_EARTH_RADIUS_M`: slope **0.117721 M/m**, so with [4] eq. (2) dN/dz = −39.240 N-units/km. M₀ = 330, "usually taken as 330 M-units" [5] p. 2860 |
| `evaporation_duct` | M = M₀ + c z − c d ln((z + z₀)/z₀), c = 0.125 M-units/m, z₀ = 1.5e-4 m [4] eq. (11) ([6] eq. (1) has c = 0.13); minimum at z = d − z₀ (derived) |
| `surface_duct`, `elevated_duct` | the trilinear profile [5] eq. (1): M₀ + c z below the base z_b; falling by the deficit M_d across the thickness z_t; then rising at the upper slope, here the standard atmosphere's 0.117721 M/m where [5] prints 0.118 (so the two profiles join). `surface_duct` requires M(z_b + z_t) ≤ M₀, `elevated_duct` M(z_b + z_t) > M₀: a duct whose trapping layer's top M is at or below the surface value reaches the ground: the elevated-surface duct, which ITU-R P.453-14 §5, Fig. 12 [13] defines and, in its statistics, groups with surface ducts |
| Knife edge (oracle) | F(ν) = (1 + j)/2 ∫_ν^∞ e^{−j(π/2)t²} dt, ν = h√(2(d₁ + d₂)/(λd₁d₂)) [8] eqs. (1), (2), the same ν and \|F\| as ITU-R P.526-16 [16] §4.1, eqs. (26), (30). The exact paraxial reference for the PE: u(x, z) = ∫_{edge}^∞ u_inc(z′)[K(z − z′) − K(z + z′)] dz′, K(s) = √(k₀/(2πd₂)) e^{jπ/4} e^{−jk₀s²/(2d₂)}, the paraxial kernel of the narrow-angle D (derived) |
| 4/3-Earth line of sight | to a target at (x_t, h_t): clear when z_ray(s) = h_a + (h_t − h_a)s/x_t − s(x_t − s)/(2ka) exceeds the terrain for 0 < s < x_t; flat: ka → ∞ (derived: the flattened 4/3-Earth ray). Evaluated exactly, never sampled (amendment, A27): on each linear piece of the terrain (zero outside the pairs) the clearance z_ray − t is a convex parabola in s, so its minimum is the vertex when it falls inside the piece and the piece's ends otherwise. Sampled on the 100 m march grid, the test calls a 10 m target 1 mm beyond §4.10.3's horizon clear (+6.443e-05 m against the true −8.988368e-07 m) |

### 3.6 Public names

Arrays in as `ArrayLike`, out as `NDArray`; every profile returns `modified_refractivity_m_units`
on its height grid, `(n_heights,)`.

| Module | Name and signature |
| :--- | :--- |
| `propagation/parabolic_equation.py` | `standard_atmosphere(height_m, *, surface_m_units=330.0, effective_earth_radius_m=FOUR_THIRDS_EARTH_RADIUS_M)` |
| | `evaporation_duct(height_m, duct_height_m, *, surface_m_units=330.0, slope_m_units_per_m=0.125, roughness_length_m=1.5e-4)` |
| | `surface_duct(height_m, *, base_height_m, thickness_m, m_deficit_m_units, lower_slope_m_units_per_m, surface_m_units=330.0, upper_slope_m_units_per_m=1e6 / FOUR_THIRDS_EARTH_RADIUS_M)`; `elevated_duct(...)`, the same keywords; each raises `ValueError` on the other's parameters |
| | `gaussian_beam_start_field(height_m, antenna_height_m, *, beamwidth_rad, wavelength_m, tilt_rad=0.0, ground="conductor", polarisation="horizontal") -> (n_heights,)` complex; raises on a grid coarser than D37's rule |
| | `absorbing_layer(n_heights, absorber_fraction) -> (n_heights,)`, the Hanning window |
| | `split_step(start_field, *, height_step_m, wavelength_m, range_step_m, output_range_m, modified_refractivity_m_units=None, propagator="narrow", ground="conductor", polarisation="horizontal", relative_permittivity_linear=None, absorber_fraction=0.25, terrain_height_m=None) -> (n_range, n_heights)` complex. `None` refractivity is homogeneous (m = 1); `terrain_height_m` is sampled on the march grid, `(n_steps + 1,)`; terrain needs a horizontally polarised conductor and the impedance ground a permittivity and an absorber |
| | `propagation_factor_linear(field, *, height_step_m, output_range_m, height_m, wavelength_m, beamwidth_rad) -> (n_range, n_height)`; its docstring states D36 |
| | `enu_to_ground_range_height_m(position_enu_m, antenna_height_m, *, earth_radius_m=EARTH_RADIUS_M) -> (ground_range_m, height_m)`; `math.inf` is the flat earth |
| | `line_of_sight_clear(ground_range_m, height_m, antenna_height_m, *, effective_earth_radius_m=FOUR_THIRDS_EARTH_RADIUS_M, terrain_range_m=None, terrain_height_m=None) -> bool array`: §3.5's 4/3-Earth ray test, `math.inf` for flat; the stage calls it and holds no maths of its own |
| | `surface_impedance_per_m(relative_permittivity_linear, wavelength_m, polarisation) -> complex`: §3.5's grazing-limit α, the coefficient A9 tests |
| `propagation/free_space.py` | `one_way_received_power_w(transmit_power_w, gain_tx_linear, gain_rx_linear, wavelength_m, range_m, *, propagation_factor_linear=1.0)` (013 §3.5's contract plus the keyword) |
| | `received_power_w(*, ..., loss_linear=1.0, propagation_factor_tx_linear=1.0, propagation_factor_rx_linear=1.0)`; `line_of_sight_paths(radar, geometry, rcs_m2, *, ..., propagation_factor_tx_linear=1.0, propagation_factor_rx_linear=1.0)` (widened) |
| `propagation/refraction.py` (amendment, §4.10) | `refractivity_n_units(*, total_pressure_hpa, temperature_k, water_vapour_pressure_hpa)`: §4.10.1 |
| | `water_vapour_pressure_hpa(temperature_k, relative_humidity_percent, *, total_pressure_hpa)`: §4.10.1 |
| | `refractive_index_linear(refractivity_n_units)`: §4.10.1 |
| | `effective_earth_radius_m(refractivity_gradient_n_units_per_m)`: §4.10.2 |
| | `radar_horizon_m(antenna_height_m, target_height_m, *, effective_earth_radius_m=FOUR_THIRDS_EARTH_RADIUS_M)`: §4.10.3 |
| `settings.py`, `scenario.py` | `PropagationSettings` (the `[propagation]` table, frozen); `propagation_factors(scenario) -> (n_scans, n_targets)`; amendment: `terrain_path`, the three air keys and the n computed from them, the terrain CSV reader (`scenario.py`, R11) |
| `pipeline.py`, `verify/stepper.py` | `synthesise(..., propagation_factor_tx_linear=1.0, propagation_factor_rx_linear=1.0)`; `target_power_w(radar, truth, rcs_m2, *, propagation_factor_tx_linear=1.0, propagation_factor_rx_linear=1.0)`, power × F_T² F_R² as `received_power_w` (widened) |
| `figures.py`; `verify/propagation.py` | `render_coverage(...)`; the stage `propagation` |

### 3.7 Output files (additions to `spec/data-001-formats.md`, a minor version)

| File | Rows | Columns |
| :--- | :--- | :--- |
| `propagation.csv` (propagation stage) | one per target per scan | `scan`, `time_s`, `target`, `ground_range_m`, `height_m`, `propagation_factor_linear` (F, a field ratio), `propagation_factor_db` (20 log₁₀ F), `snr_db` (SNR with F), `predicted_detected` (0/1: the map's prediction), `detected` (0/1: a detection within `truth_within_bins` of the truth, as the rd stage judges), `line_of_sight_clear` (0/1), `line_of_sight_snr_db` (`-inf` when blocked), `line_of_sight_detected` (0/1); with the standard-atmosphere baseline also `standard_atmosphere_propagation_factor_db`, `standard_atmosphere_snr_db`, `standard_atmosphere_detected` |
| `coverage.png` (propagation stage, unless `--no-figures`) | one figure | 20 log₁₀ F over ground range (every 500 m to 1.2 × the farthest target) and height (every 0.5 m to the absorber's foot), −60 to +10 dB, targets marked, the 4/3-Earth line-of-sight boundary drawn; beside it F against range at the first target's height for the scene and each baseline |

## 4. Core Decisions

### 4.1 D36 — F is the field over the free-space beam's peak at the same range, and only power sees it

**The choice.** F is the classical pattern-propagation factor: the field at (x, z) over the
free-space field of the same antenna at the same ground range on its beam axis. F **excludes the
antenna's peak gain** (it is in the radar equation already) and **follows the elevation beam shape
of the start field**, so F = 1 only on the axis in free space and the reflected ray carries the
pattern at its own angle. A caller that passes F must therefore not also pass an
elevation-dependent gain (to `received_power_w` or `line_of_sight_paths`): the pattern would count
twice.

**What it beat.** A second, free-space PE solve to normalise by: with the Gaussian start field the
free-space on-axis amplitude has a closed form, (1 + ξ²)^{−1/4}, exact for the narrow propagator
and close to the wide one (A6), so none is needed. A reference at slant range: the PE marches in
ground range, and at 3° elevation the two differ by 0.0119 dB. And F with the pattern divided out:
the start field is the aperture, so every ray's field already carries the pattern at its own angle
(this reason is inferred; no source seen states it).

F enters power once: `received_power_w(..., propagation_factor_tx_linear=1.0,
propagation_factor_rx_linear=1.0)` multiplies by F_T² F_R², and `one_way_received_power_w(...,
propagation_factor_linear=1.0)` by F²; the two-way P_r = P_t G_t G_r λ² σ F_T² F_R²/((4π)³ R_T²
R_R²) is two one-way legs joined by the target's 4πσ/λ² (013 A27). `line_of_sight_paths` takes the
same two keywords and passes them through, so a path's voltage carries F_T F_R and the generators
are untouched: the IQ chain sees the PE exactly where the radar equation does (A18). Defaults of 1
leave every existing `[verify]` number unchanged bit for bit. The map is monostatic, F_T = F_R = F
from one solve at the radar (§3.2's refusals); a bistatic F needs a second solve from the receive
site (§4.7).

Two coordinates meet here. The PE's x is ground range and z height above the surface; the radar
equation keeps the ENU slant range of `TargetGeometry`. `enu_to_ground_range_height_m` (§3.5)
converts each target on the sphere the PE flattens (radius `EARTH_RADIUS_M`, tangent at the site,
not the World Geodetic System's WGS-84 ellipsoid); the 4/3 factor lives in the profile, not in the geometry.

### 4.2 D37 — one marching solver, its sign, and its grid rules

`split_step` marches one field and returns it at the requested ranges, `(n_range, n_heights)`
complex; `propagation_factor_linear` turns that into F at the requested heights. Nothing in the
solver knows about targets, scans or the radar. Narrow-angle is the default; `"wide"` is
Feit–Fleck. The splitting is symmetric. A Python loop over range steps is the method itself, each
step needing the last, and says so in a comment.

What it beat: the wide propagator as the default, because the narrow one is exact against D36's
closed form (A6) and its phase error stays far below 1 rad on every scored path (the last row
below); and [1]'s asymmetric split (eq. (16)), because the symmetric split costs no extra transform
and is second order in the range step (local error O(Δx³), [3] p. 990; §3.5).

| Rule | Value here | Source |
| :--- | :--- | :--- |
| Height step | Δz ≤ λ/(2 sin ξ_max), ξ_max = \|θ_t\| + 2.5β, where the Gaussian pattern is 75.26 dB down; `gaussian_beam_start_field` refuses a coarser grid. 3° beam at 9.8 GHz: Δz ≤ 0.1172 m; 0.1 m represents 8.798° | [1] eq. (18); the 2.5β margin is this spec's |
| Range step | 100 m (3269 λ). Terrain points sit on the march grid | [1] §3.2 ("Δx can be of several hundred wavelengths"); the convergence is measured (§3.4) |
| Absorber and top | top quarter, Hanning; the targets and the crest below half the absorber's foot (the loader refuses terrain above it, `propagation_factors` a scored target above it). Doubling the domain: §3.4 | [3] eq. (3) and §2.1 ("the ratio of absorbing layer height and range increment need to be maximized"); A5 |
| Narrow or wide | narrow when the accrued phase error k₀xθ⁴/8 ≪ 1 rad for the steepest path θ that reaches what is scored: P1 1.828e-05 rad (the reflected ray to the small aircraft in the null, θ = 30/10 440 = 2.874e-3 rad); P2 4.492e-03 rad (the duct's trapping angle, 7.349e-3 rad, over 60 km); P3 2.130e-02 rad (the ground-reflected ray from the crest to the helicopter, 170.05/10 026 = 1.696e-2 rad). This spec sets no numeric cut-off: the scored paths' largest error is P3's 2.130e-02 rad, and a 2° path over 60 km would accrue 2.29 rad, too much: use `"wide"` there | the narrow propagator's phase per metre exceeds the exact k₀ cos θ by k₀(1 − sin²θ/2 − cos θ) ≈ k₀θ⁴/8 (derived): 3.811e-05 rad/m at 2°, 7.516e-03 at 7.5°, 0.3735 at 20° at 9.8 GHz (1.86e-05 %, 3.69e-03 %, 0.194 % of k₀ cos θ); A4 shows the geometric consequence |

### 4.3 D38 — two ground conditions, and one misprint

`ground="conductor"`, every scene's, is the odd (horizontal) or even (vertical) extension of the
field below the surface, so the image source is in the start field and the transform does the
rest. `ground="impedance"` is the discrete mixed Fourier transform (DMFT) of [3] §4.1–4.2 with the
Leontovich α of §3.5, the grazing-angle limit of a finitely conducting surface. It beat [3]'s
formulas as printed, by two corrections, both checked:

1. **[3] eq. (23) reads A = C − G Σ′ r^m u_p.** Inverting eqs. (18) and (21) gives u − u_p = u₀ r^m
   and so A = G(C − Σ′ r^m u_p). The printed form fails the round trip on a random field;
   the derived one returns it (A8).
2. **[3] eq. (2)'s finite-conductivity coefficients carry an undefined η**; this spec takes α from
   [4] eqs. (3)–(7) instead and checks its reflection against the Fresnel coefficient (A9).

The impedance ground is a library feature with unit tests, not a variant, for two reasons. No
source seen when this spec was written gave sea-water permittivity at 9.8 GHz (answered since by
ITU-R P.527-6 through spec 021: §4.10.6). And the scenes use horizontal polarisation, where the sea
is close to a conductor at their grazing angles: at the test permittivity n² = 20 − 10j, |Γ_h| =
0.999269 at 0.1°. In A10's geometry (heights 20–200 m every 0.5 m at 5, 10, 20 and 40 km), F differs
from the conductor's by at most 0.0930, 0.0725, 0.0430 and 0.0223 dB where the conductor's F
exceeds −10 dB. In the nulls it differs by up to 2.73 dB.
Terrain is refused with an impedance ground or vertical polarisation (D39).

### 4.4 D39 — terrain by the knife-edge method

The terrain method is the one Dockery describes [7] p. 286: at each range step the field
at and below the terrain height is set to zero, a perfectly conducting knife edge as tall as the
terrain there. PE developers have "gravitated toward" terrain-flattening transforms ([7] p. 285),
such as the linear shift map (§4.7), seen only as cited by [7]. The knife edge beat it for v1
because it is exact for a thin ridge and has an exact oracle, the aperture integral below. [7] finds
the two "give similar results in shadowed regions where diffraction dominates but have different
surface reflection characteristics" (p. 286). So the shift map waits for terrain whose reflection
matters, as a long slope's (inferred: [7] does not say on which terrain that matters). The method suits ridges
and obstacles (inferred), and v1 keeps it to a horizontally polarised conductor, where the zeroed field is the
boundary condition itself. It gives a slope the shape of a staircase; the sources opened call it the
knife-edge method, and so do the code and docs.

The **effective edge** is where the field's edge sits after the zeroing: half a sample above the
last zeroed sample, (m_t + ½)Δz (§3.5), 70.05 m for P3's 70 m crest. Every oracle is evaluated
there, and A17's P3 band spans one zeroed sample either side, as F ripples with crest height
(below). Over a flat conductor in a homogeneous atmosphere, the PE with one edge is §3.5's paraxial
aperture integral to 0.041 dB at Δz = 0.1 m and 0.0074 dB at 0.05 m (A11). That is exact in the
sense that matters for a test.

**For the user guide.** The single-edge F(ν) of [8] and [16] is the textbook number, not the truth
with a ground: reflections before and behind the ridge move the exact integral by 0.27 dB in P3's
geometry, and by up to 7.1 dB across crests of 60 to 85 m, every metre (84 m; 7.15 dB at 0.1 m
steps). A11 checks the method against the exact integral, and its direct-edge term against F(ν).

Those reflections make F at a fixed target swing non-monotonically with crest height: at the
helicopter, crests of 60 to 85 m give F from −7.69 dB (60 m) to −28.91 dB (84 m), with −15.10 dB at
70 m between −17.64 (69 m) and −13.68 (71 m). The finest ripple comes from the edge–ground–target
path, whose phase moves 4.0972 rad per metre of crest, a period of 1.5335 m; at P3's grid one
sample of edge (0.1 m) is worth up to 0.071 dB. P3 sits on a local maximum against the zeroed
sample count (m_t = 699, 700, 701: §3.3); A21 pins the convention itself against the exact integral.

### 4.5 D40 — the scene: geometry, profiles, baselines and the prediction rule

**Geometry.** P1 and P2 are spherical: `standard_atmosphere` and `evaporation_duct` carry the
Earth's curvature in M, and targets are converted on the true sphere. P3 is flat with a
homogeneous atmosphere (`profile = "homogeneous"`, m = 1), so that its scene has the exact
aperture integral as its oracle. That beat a curved P3: over 20 km the 4/3-Earth bulge at mid-path
is 5.886 m, and the variant omits it deliberately rather than validating against a formula that
ignores it.

**Baselines.** `"line_of_sight"` is the textbook budget: free space when the 4/3-Earth ray
clears the Earth and terrain, nothing otherwise. `"standard_atmosphere"` re-solves the same scene
with the duct removed. Each baseline makes a prediction per target per scan, as the map does.

**The prediction rule.** A prediction is *detected* when its SNR is at least `required_snr_db`,
13.183 dB, the Swerling-0 SNR for Pd 0.9 at Pfa 1e-6 in one cell for an ideal detector. This line
beat the chain's own figure, its CA-CFAR's (32 reference cells), which detects a 13.183 dB target
only 0.726 of the time. The choice moves no outcome: every SNR with F sits far from either line once
the chain's losses are counted (§3.3), so the IQ outcome is deterministic in practice. Each detected
target is missed less than 1e-12 of the time: the small aircraft in the lobe and the helicopter
sit on exact range and rate bins (straddle 0.000 dB), the vessel on an exact rate bin after at
most 2.410 dB of range straddle (§3.3). The small aircraft in the null is detected about 1e-6 a
scan. The stage counts, over every target and scan, how often the IQ chain's detection equals
the map's prediction and how often it equals each baseline's. The current
method succeeds when the first fraction is 1, exactly, because at the closest SNR the CA-CFAR misses
7.3e-13 of the time, so one miss in 10 scans is a bug, not chance; the baseline fails when the
second is 0.

**`scenario.propagation_factors(scenario)`** returns F, `(n_scans, n_targets)`, from one solve of
the scene at every target's ground range, memoised (§4.9); without a `[propagation]` table it
returns ones. `pipeline.scan_iq` and the core stages read it, so a run solves the scene once; the
propagation stage adds one solve per PE baseline and, when rendering, one for the coverage map.

### 4.6 Spec 013's one-way link and spec 017's detection probability

009's PR creates 013's `one_way_received_power_w(transmit_power_w, gain_tx_linear, gain_rx_linear,
wavelength_m, range_m)` (013 §3.5) with the keyword `propagation_factor_linear=1.0`, and takes 013's
A27 (the radar equation as two one-way legs) as its test. It also creates 017's exact `swerling.py`
functions (017 §3.5, D78), `marcum_q`, `probability_of_detection` and `required_snr_linear`, which
§3.3's required SNR and CA-CFAR rows need, with 017's A1–A3 as their tests; it deletes CLAUDE.md's
"No function yet: Pd" line and adds its maths row. The rest of both modules is 013's and 017's
(architecture-002's "Build order", its shared functions that cross the order).

### 4.7 Deliberately not built

| Not built | Why |
| :--- | :--- |
| The linear shift map (Beilis–Tappert coordinates; Donohue & Kuttler) | one of the terrain-flattening transforms PE developers have "gravitated toward" ([7] p. 285); it and the knife edge "have different surface reflection characteristics" ([7] p. 286), so it waits for terrain whose reflection matters (inferred, D39); seen only as cited by [7]. A ridge needs only the knife-edge method, exact there with an exact oracle (D39) |
| Terrain over an impedance ground or with vertical polarisation | the knife-edge method zeroes the field, which is the boundary condition only for a horizontally polarised conductor (D39) |
| Range-dependent refractivity, `(n_range, n_heights)` profiles | one profile per scene teaches ducting; the march can switch profiles per step later without a new contract |
| Sea roughness (the Miller–Brown–Vegh coefficient, [4] eqs. (8)–(10)); a sea-water permittivity model | not needed for the lesson. The permittivity model is spec 021's `sea_water_permittivity_linear` (ITU-R P.527-6), and its value can be entered as `relative_permittivity_linear` (§4.10.6) |
| A two-way (backscattering) PE, as in PETOOL | the targets need forward propagation only |
| Fock's residue series beyond the horizon | no source seen; the horizon is checked geometrically and the shadow by convergence (A16) |
| Bistatic F maps | a second solve from the receive site; the keywords already take F_T and F_R apart |
| Antenna patterns other than the Gaussian | the radar has no elevation pattern today; the Gaussian has the closed-form normalisation D36 needs |

### 4.8 Workstream boundary

This scenario claims:

```
config/scenario_009_{standard_atmosphere,evaporation_duct,ridge}.toml   (with [verify])
spec/scenario-009-ducting-terrain.md            (deleted by the implementing PR)
spec/data-001-formats.md     (§4, §6, §7: propagation.csv, coverage.png; "Terrain input" beside §6.3)
a row in the Scenarios table of docs/README.md; CLAUDE.md's maths rows (§4.6)
src/radar_forge/propagation/parabolic_equation.py (new), refraction.py (new: §4.10), __init__.py
src/radar_forge/propagation/free_space.py   (§3.6)
src/radar_forge/settings.py                     (PropagationSettings; terrain_path, the air keys)
src/radar_forge/scenario.py      ([propagation]; propagation_factors; the terrain CSV reader; n)
src/radar_forge/pipeline.py                     (synthesise and scan_iq pass F)
src/radar_forge/verify/stepper.py, chain.py  (target_power_w's keyword, the stage list; F through
                                             geometry and iq)
src/radar_forge/verify/propagation.py           (new: the "propagation" stage), verify/__init__.py
src/radar_forge/figures.py                      (render_coverage)
src/radar_forge/swerling.py    (new, §4.6)
tests/test_parabolic_equation.py (new), tests/test_free_space.py (F rows; 013's A27)
tests/test_swerling.py (new: 017's A1–A3), tests/test_refraction.py (new: amendment)
```

`readability/check_code.py` is not edited (§4.10.5): a unit suffix such as `_m_units`,
`_n_units` or `_hpa` changes nothing there, because R5 reads only parameters whose first word is
in `BARE_UNIT_NAMES` (`pressure`, `refractivity` and `modified` are not).

Consumed, never edited: `coordinates.py` (geodesy), `radar.py` (`TargetGeometry`), `signal.py`,
`dsp.py`, `migration.py`, `detection.py`, `constants.py`. Spec 013 later adds path loss and the
one-way range to `free_space.py` (§4.6).

### 4.9 Implementer notes

- `scenario.py` samples the `terrain` pairs onto the march grid (§3.5's n_steps + 1) with `np.interp`.
- The memo of `propagation_factors` is a module-level `functools.cache` in `scenario.py`, not on
  `Scenario`, which holds arrays. Its hashable key: the frozen `PropagationSettings` less
  `terrain_path`, n and the air keys (§4.10.1), with `terrain` and `baselines` as tuples; the site
  height; the wavelength; and the targets' scan-by-scan (ground range, height) as a tuple.
- `coverage.png` draws the line-of-sight baseline as the lowest height visible from the antenna at
  each range along 4/3-Earth rays over the terrain (`line_of_sight_clear`'s boundary).
- Tests may call the mixed-transform pair as private helpers (`_mixed_transform`,
  `_inverse_mixed_transform` in `parabolic_equation.py`); A8 does.

### 4.10 Amendment: refraction, the horizon, a terrain file, D38

The PE carries refraction as a profile M(z), but neither says what n is at the radar on a given
day (018 needs it on its delay-to-range axes, 018 D105) nor gives the horizon as a function. The
amendment adds both in `propagation/refraction.py` (`parabolic_equation.py` is already ≈ 510
lines, §5), a terrain file beside the inline pairs, and the answer to D38.

**4.10.1 Refractivity, vapour pressure, refractive index** [13] Annex 1 §1.

| Contract | Statement |
| :--- | :--- |
| n | `refractive_index_linear(refractivity_n_units)` = 1 + N·10⁻⁶, eq. (1) |
| N | `refractivity_n_units(*, total_pressure_hpa, temperature_k, water_vapour_pressure_hpa)` = 77.6 P_d/T + 72 e/T + 3.75·10⁵ e/T², eq. (2), with **P_d = P − e the dry pressure**, eq. (5). The function takes the total pressure P ([13]'s "P: total atmospheric pressure"), named so, and subtracts e itself: the trap below (total P in the dry term) cannot happen through this signature; the slip left, dry pressure passed as the total, subtracts e twice and gives N 7.765165 low (376.727487). Keyword-only, because two pressures in hPa sit side by side. Refuses e ≥ P (a Pa-for-hPa slip) and T ≤ 0 |
| e | `water_vapour_pressure_hpa(temperature_k, relative_humidity_percent, *, total_pressure_hpa)` = H e_s/100, eq. (8); e_s = EF·a·exp((b − t/d) t/(t + c)), eq. (9), water: a = 6.1121, b = 18.678, c = 257.14, d = 234.5, EF_water = 1 + 10⁻⁴(7.2 + P(0.0320 + 5.9·10⁻⁶ t²)), P the total pressure in hPa, t = T − 273.15 in °C, H in percent ("H: relative humidity (%)"). Refuses t outside the water coefficients' −40 to +50 °C and H outside 0–100. The unit is in the name because a fraction passes that check: 0.8 for 80 % gives N = 261.626455 |
| Arrays | every function takes `ArrayLike` and broadcasts; a refusal fires when any element breaks it (`np.any`), naming the first offending value |
| Coefficients | P.453's printed numbers are a recommendation's fitted coefficients, not physical constants: named module constants in `refraction.py` carrying their equation numbers, as 021 does for P.527, not entries of `constants.py` |

| P, T, H | e_s; e (hPa) | N, eq. (2) | n | Total P in the dry term (the trap) | Eq. (7) |
| :--- | :--- | ---: | ---: | ---: | :--- |
| 1010 hPa, 301 K, 80 % | 37.650044; 30.120035 | **384.492652** | 1.0003844927 | 392.257817 | 384.473237 (−0.0050 %) |
| 1013 hPa, 300 K, 80 % | 35.507725; 28.406180 | 379.858169 | 1.0003798582 | 387.205901 | 379.837970 (−0.0053 %) |
| 1013.25 hPa, 288.15 K, 0 % | 17.121588; 0 | 272.872462 | 1.0002728725 | the same | the same |

The trap costs 2 % (7.77 N-units); eq. (7) stays inside its stated 0.02 %. EF from the dry
pressure instead of the total moves e by 0.0033 hPa and N by 0.0136 N-units, which [13] calls an
"insignificant loss of prediction accuracy". n = 1.00040 (N = 400) at 1010 hPa and 301 K needs
H = 89.9961 %, not 80 %. Where n acts, and what it moves (3.8434 m at 10 km), is spec 018's (D105,
its §3.2).

The loader turns §3.2's three air keys into n once, with
`refractive_index_linear(refractivity_n_units(total_pressure_hpa=P, temperature_k=T,
water_vapour_pressure_hpa=water_vapour_pressure_hpa(T, H, total_pressure_hpa=P)))`.
`PropagationSettings` stores both: the air keys as given (for the run record) and
`refractive_index_linear`, which 018's axes read. The memo key of `propagation_factors` (§4.9)
leaves out `terrain_path`, n and the air keys: the PE does not read them, so weather alone never
forces a new solve. Spec 021 refuses its `[surface]` table only beside a `[propagation]` table
with `profile` (021 §3.2), so a sea scene can still set n.

The PE's M₀ (330 in every variant) and the weather's N (384.49 in the example) sit in one table
without being tied: M₀ is a profile parameter, and moves F only through the narrow propagator's
factor m (A3), while n acts only on 018's delay-to-range axes. A user who wants the profile's surface
value from the weather sets `surface_m_units` to that N (at z = 0, M = N, [4] eq. (2)).

**4.10.2 Effective Earth radius.** `effective_earth_radius_m(refractivity_gradient_n_units_per_m)` =
a/(1 + a·10⁻⁶·dN/dz), a = `EARTH_RADIUS_M`, dN/dz in N-units per metre (the name says so because
MATLAB's −39e-9 /m is a gradient of n: passed here it gives k = 1.000000248 without complaint).
Refuses a gradient that makes 1 + a·10⁻⁶·dN/dz ≤ 0 (a trapping gradient, no effective Earth).
Derived from §3.5's M = (n − 1 + z/a)·10⁶ [4] eq. (2): a linear N(z) gives dM/dz = dN/dz + 10⁶/a,
the slope of a homogeneous atmosphere over an Earth of radius ka when 10⁶/(ka) = dM/dz; [14] eq.
(31) has this structure. At dN/dz = −10⁶/(4a) (the table's first row) it returns
`FOUR_THIRDS_EARTH_RADIUS_M` (relative difference 0), the 0.117721 M/m of `standard_atmosphere`. k =
4/3 is one choice among several ("merely a convenient approximation" [14] §2.2):

| dN/dz (N-units/m) | Where it comes from | k | `radar_horizon_m(20, 10)` |
| ---: | :--- | ---: | ---: |
| −0.039240254 | 4/3 by construction; this spec's `standard_atmosphere` | 4/3 | 31 467.638545 m |
| −0.039 | MATLAB `effearthradius`'s default, −39e-9 /m in n (name only) | 1.330618 | 31 435.577 m |
| −0.0392 | [14] §3, "a constant gradient of about 39.2 × 10⁻⁹ m⁻¹" | 1.332878 | 31 462.260 m |
| −0.042857 | the surface slope −N₀/h₀ of [13]'s reference profile, N₀ = 315, h₀ = 7.35 km (§2.1, eqs. (11)–(12); the slope is derived from eq. (11)) | 1.375598 | 31 962.482 m |
| 0 | no refraction | 1 | 27 251.774 m |

**4.10.3 The radar horizon.** `radar_horizon_m(antenna_height_m, target_height_m, *,
effective_earth_radius_m=FOUR_THIRDS_EARTH_RADIUS_M)` = √(2r h_a) + √(2r h_t), r the effective
radius ka (the keyword `line_of_sight_clear` and `standard_atmosphere` take; k = 1 is
`EARTH_RADIUS_M`, any other k comes from `effective_earth_radius_m(gradient)`). Negative heights
are refused. The two-height sum is [14] eq. (15), which is one-sided (a radar over a target
surface, √(2kR_e h)), applied per height. It beat the exact tangent length √(h(2r + h)) because it
is exact for this spec's geometry: on the flattened Earth of §3.5 (the PE's z/a term and
`line_of_sight_clear`'s ray, both parabolic in ground range) the ray from a 20 m antenna to a 10 m
target grazes the surface exactly at the sum. The ray test's minimum clearance is +8.988208e-04 m
one metre short of it, +1.776357e-15 m at it and −8.988528e-04 m one metre past, its vertex at
s* = √(2r h_a). The value is therefore a **ground range**, the x that
`line_of_sight_clear` takes, and the docstring says so; Doerry's horizon is a path range. At
k = 4/3: **31 467.638545 m** (18 433.315884 m + 13 034.322661 m), §3.3's and A16's 31 467.6 m; the
exact tangent lengths on a sphere of radius ka sum to 31 467.653231 m (+0.014686 m) and their arcs
to 0.024477 m less than the sum; at k = 1, 27 251.774377 m.

**4.10.4 The terrain file.** `[propagation] terrain_path` is a CSV, its path relative to the
config's directory as `trajectory_path`'s is, read by `scenario.py` (file I/O stays in the loader,
R11). Format, added to data-001 as "Terrain input" beside §6.3 by this PR (data-002 does not
change): UTF-8, comma-separated, a header row naming `ground_range_m` (metres from the radar along
the march, the PE's x) and `height_m` (metres above the surface), other columns ignored as §6.3
ignores them; one row per point. The rows are the inline `terrain` pairs, read into the same
`PropagationSettings.terrain` tuple, which `PropagationSettings` checks once for both spellings: at
least two points, every value finite, ground ranges strictly increasing from 0 or more, heights 0 or
more. The check matters for the inline form too: `np.interp` silently mis-samples x that does not
increase (P3's pairs reordered as 0, 10 000, 9 900, 10 100 m make steps 1 to 99 non-zero instead of
step 100 alone). Sampling and memo key are the inline ones. P3's four pairs as a CSV
(`ground_range_m,height_m`, then `0.0,0.0`, `9900.0,0.0`, `10000.0,70.0`, `10100.0,0.0`) give a
`terrain_height_m` equal element for element to the inline pairs' (70.0 at 10 000 m, m_t = 700,
only step 100 non-zero). P3's config keeps its inline pairs; A28 loads it both ways.

**4.10.5 n is never a literal.** In `src/` a refractive index is computed,
`refractive_index_linear(refractivity_n_units(...))`, or read from `[propagation]
refractive_index_linear`; it is never written as a number. This is a review rule, not a
mechanical check: R4 (`CONSTANT_LITERALS` in `readability/check_code.py`) matches only the exact
floats it lists, and n has no one value to list (an entry 1.000384 would let 1.000385 pass). Tests
and configs may hold numbers.

**4.10.6 D38 answered.** ITU-R P.527-6 Annex 1 §5.1.2 gives sea-water permittivity [15]. Spec 021
builds it as `sea_water_permittivity_linear` in `propagation/multipath.py` (021 D91): at 9.8 GHz, 15
°C, 35 ppt (parts per thousand of salt), ε_c = **55.674 − 37.798j**, σ = 4.2914 S/m, with θ = 300/(T
+ 273.15) − 1 from eq. (11); 55.660 − 38.119j drops that −1 in eq. (10) and is wrong (021 A1).
Running 021's implementation reproduces both. With σ unrounded (4.291353 S/m), its conductivity term
18σ/f = 7.8821 is §3.5's 60σλ = 7.8766 to 0.07 % (7.8822 and 7.8767 with the printed 4.2914). Both
factors are roundings of 1/(2πε₀), 17.9751 in P.527's GHz units and 59.9585 in §3.5's σλ form, whose
exact term is 7.8712. So the value enters `relative_permittivity_linear` as `[55.674, -37.798]` in
§3.5's convention. The scenes stay on the conductor and no number of §3–§6 moves: at 0.1° grazing
this sea has \|Γ_h\| = 0.999591 (021 A2), closer to −1 than the test permittivity's 0.999269.

**4.10.7 Not built here (follow-on work).**

| Not built | Why, and where it would go |
| :--- | :--- |
| Curved-Earth specular reflection: the iterative specular point, grazing angle and effective heights (Blake 1970, Report 7098, eqs. (12)–(19), Kerr's S and T) | deferred by 021 D92; it belongs in `propagation/multipath.py` beside 021's divergence factor and takes `effective_earth_radius_m` from here |
| Readers for the DTED and SRTM HGT terrain-height formats (Digital Terrain Elevation Data; the Shuttle Radar Topography Mission's tiles); geodetic terrain projected onto the march | DTED's signed-magnitude 16-bit samples are known only from search results; one reader per format is a separate spec, writing the CSV of §4.10.4 |
| The vapour-density route ([13] eq. (10)) and the ice coefficients of eq. (9) | relative humidity is what a weather report gives; below −40 °C the scenes have no use for it |
| n(z) from measured weather profiles feeding the PE's M | one profile per scene teaches ducting (§4.7) |
| n on the rate axis and the steering phase | 018 D105 |

## 5. Build Sequence

```
  1. propagation/free_space.py   + one_way_received_power_w (013 §3.5); F keywords   (A13)
     swerling.py                 marcum_q, probability_of_detection,
             |                   required_snr_linear (017 §3.5)                       (017 A1-A3)
  2. propagation/parabolic_equation.py
             |   profiles; gaussian_beam_start_field; absorbing_layer               (A12, A15)
             |   split_step: conductor (DST, DCT), narrow and wide                    (A1-A7)
             |   the mixed transform                                                  (A8-A10)
             |   terrain, knife-edge method; propagation_factor_linear;
             |   enu_to_ground_range_height_m                                         (A11, A14)
  2a. propagation/refraction.py  (amendment) N, e, n, effective radius, horizon      (A23-A27)
  3. settings.py, scenario.py    PropagationSettings, [propagation], propagation_factors;
             |                   (amendment) terrain_path, the air keys             (A28)
  4. pipeline.py, verify/stepper.py, verify/chain.py   F through synthesise and target_power_w (A18)
  5. figures.py, verify/propagation.py          the propagation stage                (A17, A19, A20)
  6. config/scenario_009_*.toml (three, with [verify]); tests/test_scenarios.py picks them up
```

| Step | Module | Lines after | Notes |
| :--- | :--- | ---: | :--- |
| 1 | `propagation/free_space.py` *(edit)* | ≈ 490 | today's `propagation.py`, 454, moved whole by refactor PR 2, + ≈ 35 (the one-way link and the F keywords). 013 adds its other ≈ 60 (its ≈ 85 counts the one-way link): ≈ 550 in architecture-002's ledger |
| 1 | `swerling.py` *(new)* | ≈ 190 | 017's three exact functions with the CA-CFAR branch; 017 adds the two approximations (≈ 70) |
| 2 | `propagation/parabolic_equation.py` *(new)* | ≈ 510 | four profiles ≈ 80; start field and absorber ≈ 50; `split_step` with three transforms and the mixed-transform pair ≈ 170; F, ground range, line of sight and the impedance coefficient ≈ 120; docstring, references, `__all__` ≈ 90. R10 warns past 500; it is one concept, the solver and its geometry |
| 2a | `propagation/refraction.py` *(new, amendment)* | ≈ 150 | five functions ≈ 60, P.453's coefficients as named constants ≈ 15, docstring, references, `__all__` ≈ 75 |
| 3 | `settings.py`, `scenario.py` *(edit)* | ≈ 500, ≈ 697 | 427 + ≈ 65 (one frozen dataclass and its checks); 607 + ≈ 60 (loader and the memoised solve); with the amendment's ≈ 10 and ≈ 30 (the CSV reader, the n route). Where architecture-002's refactor PR 4, `refactor(scenario): settings and loaders by domain` ("The refactor PRs"), has landed, the lines go to its `settings/` modules and `scenario.py` |
| 4 | `pipeline.py`, `verify/stepper.py`, `verify/chain.py` *(edit)* | ≈ 538, ≈ 275, ≈ 513 | 532, 266 and 507 today, + ≈ 6, ≈ 9 and ≈ 6. `verify/chain.py` is past R10's 500-line warning already, far from its 800-line failure |
| 5 | `figures.py` *(edit)*, `verify/propagation.py` *(new)* | ≈ 520, ≈ 260 | `figures.py` 467 + ≈ 55: R10 warns. The stage registers `propagation` with its `[verify]` keys and writes §3.7's files |
| 6 | configs, tests | — | scenarios 001–006 and 011 pass their `[verify]` tables unchanged throughout (F defaults to 1) |

## 6. Acceptance Criteria

Unit criteria live in `tests/test_parabolic_equation.py` and `tests/test_free_space.py`; end-to-end
ones in `config/scenario_009_*.toml`'s `[verify]` tables, run by `tests/test_scenarios.py`, which
are deterministic per scan (§4.5): 10 scans a config in the slow tier, three in the fast. Unit tests
at 3 GHz use dz 0.1 m, dx 250 m, a 4° beam from 10 m and 15 001 heights unless stated (`slow` past 25 km).

`[verify]` keys of the **propagation** stage: `required_snr_db`; `propagation_factor_db`, one
`[low, high]` per target in TOML order, every scored scan inside; `map_agreement_fraction_min`;
`baseline_agreement_fraction_max`, applied to every baseline listed; it reads `truth_within_bins` as
rd does and needs rd's plots. The core stages' keys are used as written: `expected_snr_db` with
`snr_tolerance_db` now include F⁴, and `peak_tolerance_db` compares the noiseless cube with
`received_power_w` × F⁴. P1's tables, for shape (P2 and P3
differ as §3.2 and the rows below say):

```toml
[propagation]
profile = "standard_atmosphere"
earth = "spherical"
ground = "conductor"
polarisation = "horizontal"
propagator = "narrow"
elevation_beamwidth_deg = 3.0
elevation_tilt_deg = 0.0
height_step_m = 0.1
max_height_m = 400.0
range_step_m = 100.0
absorber_fraction = 0.25
baselines = ["line_of_sight"]

[verify]
stages = ["geometry", "iq", "rd", "detect", "propagation"]
# small-aircraft-lobe at scan 0: free space 9.350 dB; the sea's lobe adds 40 log10 F = 10.474 dB.
expected_snr_db = 19.824
snr_tolerance_db = 0.01
noise_tolerance_db = 0.085
peak_tolerance_db = 0.01
truth_within_bins = 1.0
required_snr_db = 13.183
propagation_factor_db = [[5.187, 5.287], [-20.75, -20.65]]
map_agreement_fraction_min = 1.0
baseline_agreement_fraction_max = 0.0
```

| # | Criterion | Bound (measured) | Why this tolerance | Where |
| :--- | :--- | :--- | :--- | :--- |
| A1 | **Conductor = image solution**: flat, homogeneous, narrow; max \|u_PE − u_image\| over z ≤ 1100 m, unit start amplitude | ≤ 1e-14 to 5 km (7.739e-15 H, 7.864e-15 V); ≤ 1e-7 at 100 km (7.980e-08 H, 5.896e-08 V) | the narrow step is exact in a homogeneous medium; what remains at 100 km is the absorber trimming the beam's upper tail (round-off level on a 15 km domain), not round-off | unit (100 km: slow) |
| A2 | Energy conserved without an absorber: Σ\|u\|² at 100 km over launched, 5° beam at 1000 m | \|ratio − 1\| ≤ 1e-11 (1.000000000000) | a unitary step | unit (slow) |
| A3 | **Refraction**: 3 GHz, a 0.5° beam launched level at h = 1500 m, M = 330 + 0.117721 z, domain 6000 m (dz 0.25 m, dx 250 m, 25 % absorber, centroid over z below its foot at 4500 m), at 25 and 50 km. Narrow: the centroid obeys z″ = ∂/∂z (m² − 1)/2 = a + bz exactly (Ehrenfest: the force is linear in z), so it lies on z = −a/b + (h + a/b) cosh(√b x), a = 10⁻⁶g(1 + 10⁻⁶M₀), b = 10⁻¹²g² (derived). Wide: on the 4/3-Earth parabola z = h + 10⁻⁶g x²/2 | narrow within 0.001 m of its curve (\|diff\| < 5e-5 m at both ranges); wide within 0.01 m of the parabola (+0.0008, +0.0043 m). The narrow centroid sits +0.0187 and +0.0750 m above the parabola: the factor m in m dm/dz, which depends on M₀ (+0.0065, +0.0264 m with M₀ = 0) | the narrow curve is exact; the wide residual is its propagator's departure from the paraxial ray, growing with range | unit (slow) |
| A4 | **Propagators**: a 2° beam tilted 20° from 1000 m, centroid at 2 km | wide within 0.5 m of 1000 + 2000 tan 20° = 1727.94 m (1728.25); narrow within 0.01 m of 1000 + 2000 sin 20° = 1684.04 m (1684.04) | the narrow group direction is p/k₀ = sin θ exactly; the wide residual is the beam's width | unit |
| A5 | **Absorber**: a 2° beam tilted 4° from 50 m, energy below 750 m at 100 km over launched | ≤ −45 dB with a 10 % or 25 % layer (−49.42, −49.42); ≥ −4 dB with none (−3.04) | without a layer the top reflects the whole beam back down | unit (slow) |
| A6 | **Normalisation**: F on the axis of a beam far above the ground (1500 m of 3000 m, 20 % absorber, dx 100 m), at 1, 5, 10 km | \|F − 1\| ≤ 1e-10 for narrow at 3 GHz 4° dz 0.1 m (≤ 7.0e-12) and 9.8 GHz 3° dz 0.05 m (≤ 5.84e-14); ≤ 5e-7 at 9.8 GHz dz 0.1 m (+1.677e-07, −7.568e-08, −1.041e-07); wide ≤ 2e-7 (−1.079e-07 at 3 GHz 1 km, the largest) | the closed form is exact for narrow; at 9.8 GHz on the 0.1 m grid the residual is the Gaussian's tail beyond the grid's 8.80° Nyquist angle (ξ_max 7.5°), gone at 0.05 m; the wide beam departs from the closed form near the source | unit |
| A7 | Height interpolation: cubic spline of the complex field against the image solution at 40 km, 2991 heights from 1.0371 to 300.0371 m every 0.1 m | ≤ 2e-6 of the axis amplitude at dz = 0.25 m (9.948e-07; 9.91e-07 at random heights); ≤ 2e-7 at 0.1 m (7.815e-08; 8.13e-08) | a band-limited field sampled at or above Nyquist; 2× for other test heights | unit |
| A8 | **Mixed transform round trip** of a random field with its top 20 samples zero (so u_{N−1} = u_N = 0), α = 2 − 5j m⁻¹, dz 0.1 m, N = 512 | ≤ 1e-14 (1.110e-15); [3] eq. (23) as printed fails (1.164) | an exact transform pair, D38 | unit |
| A9 | Leontovich condition against Fresnel [4] eqs. (5), (6), n² = 20 − 10j, 0.01°–5° | \|R − Γ\| ≤ 1e-4 (6.42e-06 H, 7.45e-05 V) | Leontovich sets cos²ψ = 1 under the root: O(sin²ψ/\|n²\|) | unit |
| A10 | **Impedance ground**: DMFT against the exact paraxial reference (direct plus R(p)-weighted image by FFT, no DMFT), 5–40 km, 30–150 m, n² = 20 − 10j | ≤ 0.01 dB H (0.0088), ≤ 0.1 dB V (0.0701); against the paraxial two-ray 0.0090 and 0.0718 dB; wide propagator at 40 km ≤ 0.001 dB (0.0001) | the backward-difference boundary operator is first order in αΔz, and \|αΔz\| = 1.30 for V | unit |
| A11 | **Knife edge**: one edge at 10 km, receiver at 20 km on the axis of a 4° beam at 1500 m, ν from −1 to 2.4 at the effective edge; the terrain height t is the grid sample just below the wanted edge, m_t = floor(t/Δz + 10⁻⁹) zeroed, effective edge (m_t + ½)Δz (§3.5); PE against the exact aperture integral there; its direct-edge term against F(ν) [8] | ≤ 0.06 dB at dz 0.1 m (0.0413; 0.0372 in an independent check), ≤ 0.02 dB at 0.05 m (0.0074 at ν = 2.4; 0.0093); direct term ≤ 0.04 dB (0.0358) | at ν = 2.4 the error falls about as dz² (0.0408, 0.0074, 0.0018 at 0.1, 0.05, 0.025 m); the integral evaluated at t instead of the effective edge would be off by 0.086 dB, which this bound catches | unit (slow) |
| A12 | Profiles: slope 0.117721 M/m; evaporation minimum at 19.99985 m, M = 302.9985 (d = 20), M(100 m) = 308.9749; trilinear (50, 30, 20, 0.118): M(0, 50, 80, 200) = 330, 335.9, 315.9, 330.0265, surface-based; (300, 50, 20, 0.118): 330, 365.4, 345.4, 363.0581, elevated; each refuses the other's parameters | `rtol = 1e-12` | closed forms | unit |
| A13 | **Power takes F**: `received_power_w` × F_T² F_R² and `one_way_received_power_w` × F²; F = 1 bit for bit; 013's A27 | `rtol = 1e-12` | a product | `test_free_space.py` |
| A14 | Ground range and height: §3.2's ENU positions return 15 349.338 m and 10.0002 m (P1 lobe), 60 000.000 m and 10.0002 m (P2); the spherical construction and its inverse round-trip at four points to 100 km; a flat round trip is exact | 1e-6 m (1.455e-11 m) | double-precision trigonometry at 6.4e6 m loses about 1e-9 m; the bound leaves room for another formulation | unit |
| A15 | Grid rule: 9.8 GHz, 3° beam: Δz = 0.11 m accepted, 0.12 m refused (limit 0.1172 m) | `ValueError` | D37 | unit |
| A16 | **P1 lobes and horizon**: F at 10 m, standard atmosphere, every 10 m: last maximum 15 330 m, +5.237 dB; last null 10 440 m, −20.700 dB; at the 4/3-Earth horizon (31 467.6 m) −15.02 dB, 1.25 horizons −29.26 dB, 1.5 horizons −44.03 dB; monotone fall beyond the last maximum (−1.811 dB/km from 1 to 1.25 horizons). Flat and homogeneous: first maximum 4h₁h₂/λ = 26 151.4 m, +6.0174 dB (two-ray 6.0206 less the pattern ratio); first null 2h₁h₂/λ = 13 075.7 m, −52.53 dB | ±0.05 dB; extrema ±20 m; null ≤ −40 dB on the flat earth | converged to 0.001 dB (§3.4); two search steps | unit (slow) |
| A17 | `propagation_factor_db`, every scan of the ten: P1 `[[5.187, 5.287], [−20.75, −20.65]]`; P2 `[[−2.160, 0.006]]`; P3 `[[−15.221, −15.049]]` | (5.237, −20.700; −0.044 to −2.110; −15.0995) | ±0.05 dB around the measured range covers grid choice, which moved F by at most 0.0298 dB at the final positions (§3.4); P3's band also spans one terrain sample either side (−15.1706, −15.1617 dB), because F has a 1.5335 m ripple in crest height (D39); A21 pins the edge convention itself | `[verify]` |
| A18 | **The IQ chain carries F**: `peak_tolerance_db` 0.01; `expected_snr_db` 19.824 (P1), 28.580 (P2), 24.530 (P3), `snr_tolerance_db` 0.01; `noise_tolerance_db` 0.085 for P1 (five standard errors of a mean over 256 × 256 samples: 0.08482 dB) and 0.12 for P2 and P3 (256 × 128: 0.11996 dB) | (3.86e-15 dB; the expected values exactly) | a product, as scenario 004's | `[verify]` |
| A19 | **Current succeeds**: `map_agreement_fraction_min` 1.0, `required_snr_db` 13.183 | (the repo's chain, seed 20261113: 10 of 10 scans for every target, lobe 19.824 dB detected and null −25.356 dB not, P2 24.478–28.580 dB detected, P3 24.530 dB detected; 300 of 300 scans, or 30 seeds × 10, for each detected target and 0 of 300 for the null) | the chain's CA-CFAR misses at the closest SNR, the lobe's 19.824 dB on exact bins, with probability 7.327e-13, and at P2's worst, 23.629 dB after 2.410 dB of straddle, with 1.052e-42 (D40) | `[verify]` (10 scans: slow) |
| A20 | **Baseline fails**: `baseline_agreement_fraction_max` 0.0, line of sight in all three, standard atmosphere in P2 | (0 of 10 in every case: lobe 9.350 dB says no, null 16.045 dB says yes; P2 beyond the horizon, and −110.481 to −108.155 dB; P3 blocked) | the IQ outcome is A19's; the baselines' predictions are closed forms, 2.862 dB (the small aircraft in the null) to 3.833 dB (in the lobe) from the line, or no signal at all | `[verify]` |
| A21 | **P3 against knife-edge diffraction**, at the effective edge 70.05 m (m_t = 700): the PE's F at the helicopter against the exact aperture integral there, and against single-edge F(ν); with m_t = 699 and 701, each against the integral at its own edge | within 0.02 dB of −15.1070 dB (−15.0995, 0.0074); 0.262 dB below F(ν) = −14.837 dB at ν = 1.1544; m_t 699 and 701 within 0.02 dB (0.0077, 0.0064). The integral at 70.00 m instead would be −15.126 dB, 0.026 dB off: the bound catches a misplaced edge | A11's tolerance at this geometry; the gap to F(ν) is the ground (D39) | unit |
| A22 | Cost: each variant's scene solve for its targets | ≤ 4 s (0.47, 1.30, 0.69 s here; 1.73 s for P2 on a second, loaded machine) | about 2 ms a step at 4001 heights (§3.4); 3× for a slower or loaded machine | `test_performance.py` (`benchmark`) |
| A23 | **Refractivity** (amendment): `refractivity_n_units` at §4.10.1's three rows, e from `water_vapour_pressure_hpa`; the trap (total P in the dry term) differs; eq. (7) agrees within [13]'s 0.02 % | ±1e-6 N-units (384.492652, 379.858169, 272.872462); trap ≥ 7 N-units away (7.765165, 7.347732); \|eq. (7) − eq. (2)\| ≤ 2e-4 relative (5.0e-5, 5.3e-5) | the quoted precision of a closed form; the trap bound is the error it would make | `test_refraction.py` |
| A24 | **Vapour pressure**: e_s and e at 301 K and 300 K, 80 %, 1010 and 1013 hPa; H = 89.9961 % gives N = 400 at 1010 hPa, 301 K; refuses 233.14 K, 323.16 K, H = −1 and 101, element-wise in an array; `refractivity_n_units` refuses e ≥ P | ±1e-6 hPa (37.650044, 30.120035; 35.507725, 28.406180); N ±1e-3 (400.000); raises | closed form; the root's printed precision | `test_refraction.py` |
| A25 | **Refractive index**: `refractive_index_linear` of A23's first N | ±1e-10 (1.0003844927) | 1 + N·10⁻⁶ | `test_refraction.py` |
| A26 | **Effective radius**: `effective_earth_radius_m` at dN/dz = −10⁶/(4 `EARTH_RADIUS_M`) equals `FOUR_THIRDS_EARTH_RADIUS_M`; at −0.039 N-units/m, k = 1.330618; at 0, `EARTH_RADIUS_M`; a trapping gradient (1 + a·10⁻⁶·dN/dz ≤ 0) raises | `rtol = 1e-15` (0.0); ±5e-7 on k; exact | §4.10.2's identity | `test_refraction.py` |
| A27 | **Horizon**: `radar_horizon_m(20, 10)` and `(20, 10, effective_earth_radius_m=EARTH_RADIUS_M)`; a negative height raises; `line_of_sight_clear` (analytic minimum, §3.5) over a flat sea is true for a 10 m target 1 mm inside it and false 1 mm beyond | ±1e-6 m (31 467.638545, 27 251.774377); the flip (clearance ±8.988368e-07 m; a 100 m sampled test would say clear at +1 mm, +6.443e-05 m) | the parabolic Earth's exact horizon, §4.10.3; ties A16's 31 467.6 m to the function | `test_refraction.py` |
| A28 | **Terrain file and the n keys**: P3 loaded with a CSV of its four pairs, written to `tmp_path`, has the inline config's `PropagationSettings.terrain` and `terrain_height_m`, equal element for element (no PE solve: F is a function of those and the memo key). Refused, in either spelling: `terrain` beside `terrain_path`; a missing column; one point; a non-increasing ground range (the inline pairs reordered 0, 10 000, 9 900, 10 100 m among them); a negative height; a non-finite value. A `[propagation]` table with only the three air keys (1010 hPa, 301 K, 80 %) loads n = 1.0003844927 equal to the function chain, solves no PE and is accepted beside `[site.rx]`. Refused: one or two air keys; the air keys beside `refractive_index_linear`; any PE key (`terrain`, `earth`, the grid keys, ...) in a table without `profile`; P1 with `n_gate_samples` 128 (the lobe's d = 123 > 83, §3.1's gate rule) | exact; raises | one check for two spellings of the same pairs; a forgotten `profile` must fail, not give F = 1 | loader tests (`tests/test_scenarios.py`) |

A16 and A21 tie the map to the two closed forms, the two-ray lobes and the knife edge, and A1–A11
to the solver's own.

## References

.. [1] M. Grábner and V. Kvičera, "Clear-air propagation modeling using parabolic equation method,"
       *Radioengineering*, vol. 12, no. 4, pp. 50-54, Dec. 2003.
.. [2] S. Prohira et al., "Modeling in-ice radio propagation with parabolic equation methods,"
       arXiv:2011.05997v2, 2021 (App. A).
.. [3] A. Iqbal and V. Jeoti, "An improved split-step wavelet transform method for anomalous radio wave
       propagation modeling," *Radioengineering*, vol. 23, no. 4, pp. 987-996, Dec. 2014.
.. [4] X. Zhao and S. Huang, "Influence of sea surface roughness on the electromagnetic wave propagation
       in the duct environment," *Radioengineering*, vol. 19, no. 4, pp. 601-605, Dec. 2010.
.. [5] X. F. Zhao, S. X. Huang and D. X. Wang, "Using particle filter to track horizontal variations of
       atmospheric duct structure from radar sea clutter," *Atmos. Meas. Tech.*, vol. 5, pp. 2859-2866,
       2012, doi:10.5194/amt-5-2859-2012.
.. [6] H. Sit and C. J. Earls, "Characterizing evaporation ducts within the marine atmospheric boundary
       layer using artificial neural networks," arXiv:1903.03010v2, 2019.
.. [7] G. D. Dockery, *Johns Hopkins APL Tech. Dig.*, vol. 19, no. 3, pp. 283-292, 1998.
.. [8] T. S. Rappaport, G. R. MacCartney, S. Sun, H. Yan and S. Deng, "Small-scale, local area, and
       transitional millimeter wave propagation for 5G communications," *IEEE Trans. Antennas Propag.*,
       Nov. 2017; arXiv:1707.07816v2.
.. [9] J. R. Kuttler and G. D. Dockery, "Theoretical description of the parabolic approximation/Fourier
       split-step method of representing electromagnetic propagation in the troposphere," *Radio Sci.*,
       vol. 26, no. 2, pp. 381-393, 1991 (as cited by [4]).
.. [10] G. D. Dockery and J. R. Kuttler, "An improved impedance-boundary algorithm for Fourier
        split-step solutions of the parabolic wave equation," *IEEE Trans. Antennas Propag.*, vol. 44,
        no. 12, pp. 1592-1599, 1996 (as cited by [3], [4]).
.. [11] A. Beilis and F. D. Tappert, "Coupled mode analysis of multiple rough surface scattering," *J.
        Acoust. Soc. Am.*, vol. 66, no. 3, pp. 811-826, 1979 (as cited by [7], ref. 23).
.. [12] D. J. Donohue and J. R. Kuttler, "Propagation modeling over terrain using the parabolic wave
        equation," *IEEE Trans. Antennas Propag.*, vol. 48, no. 2, pp. 260-277, 2000 (Crossref record
        only); [7] cites the authors' "Modeling radar propagation over terrain," *Johns Hopkins APL
        Tech. Dig.*, vol. 18, no. 2, pp. 279-287, 1997.
.. [13] ITU-R, Recommendation P.453-14, *The radio refractive index: its formula and refractivity data*,
        08/2019, Annex 1 §1, eqs. (1), (2), (5), (7)–(10), §2.1, eqs. (11)–(12) (amendment), and
        §5, Fig. 12 (duct types).
.. [14] A. W. Doerry, *Earth Curvature and Atmospheric Refraction Effects on Radar Signal Propagation*,
        Sandia report SAND2012-10690, Jan. 2013, §2.2, §2.4 eq. (15) (one-sided; the two-height sum is
        derived), §3, eq. (31) (its symbols partly lost in the text layer) (amendment).
.. [15] ITU-R, "Electrical characteristics of the surface of the Earth," Recommendation ITU-R P.527-6,
        09/2021, Annex 1 §5.1.2, eqs. (8)–(27), as spec 021 reads them [its 2] (amendment).
.. [16] ITU-R, "Propagation by diffraction," Recommendation ITU-R P.526-16, 11/2025, §4.1 (single
        knife-edge obstacle), eqs. (26), (30).
