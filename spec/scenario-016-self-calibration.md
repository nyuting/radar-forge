# Scenario 016 — Array self-calibration: the perturbed manifold, calibration sources and robust beamforming

## Read this first

This scenario calibrates a receive array, scenario 006's 16-element line at the Duke Receiver, from
signals at known or solvable directions. Beamformers take each element's phase (the **steering
vector**) from the drawing, but real elements sit a millimetre off, couple to their neighbours and
drift in gain and phase: a beam trained with the target in partly cancels it, and direction
estimates are biased. The idea: measure the errors from **calibration sources**, refuse
(`NonIdentifiableError`, §4.3) what the data cannot determine, and steer **robust beamformers** with
corrected vectors. Each run's **baseline** (the drawing, a frozen calibration, the believed
attitude) fails where its **current** method succeeds (A labels: §6):

- **M1, positions from known directions**, needs calibration and robustness. Mean SINR (signal to
  interference plus noise) lost by MPDR (such a beam, least output power) and robust Capon (RCB) is
  29.97 and 19.76 dB uncalibrated, 2.51 and 0.69 dB calibrated (A14: RCB ≤ 1.0; 0 is best).
- **M2, coupling, gains and phases from three unsurveyed beacons**: uncalibrated MUSIC (a subspace
  direction finder) is biased on the two beacons 6° apart by 21–28 times the Cramér–Rao bound's
  (CRB's) standard deviation, yet by under a tenth of a beamwidth (A18: ≥ 20×); calibrated, its RMSE
  is 1.00–1.11 times it (A19: ≤ 1.25; 1 is efficient).
- **M3, drift over a 10 K warm-up**: MPDR on scan 0's calibration (a scan: 1 s, 256 snapshots) loses
  27.80 dB by scan 119; tracked every scan, 0.42 dB or less from scan 10 (A24: ≤ 0.5 dB).
- **R1, R2, a rolled line and a rolled 4 × 4 face**: a line cannot see a rotation about its own
  axis, so the estimator of its **attitude** (orientation) refuses (A31) and the mount's reported
  roll is current; on the face, a target read through the believed attitude is 11.8° off, and
  through one estimated from three surveyed beacons 0.043° on average (A36: mean ≤ 0.08°).
- **Build**, two pull requests in turn (§5): after 006, 013, 015 and the refactor moving `array.py`
  into `array/` (architecture-002), the manifold, M1–M3, attitude estimator, beamformers and stage;
  then, after 008 (planar arrays) and 018 (`array_frame_to_enu`), the roll and attitude stage.

## 1. Status & Purpose

**Status: specified, not implemented; two PRs, as scenario 011 was.** The last of the array
slices. The first PR is everything except the rolled array (R1, R2, D83), at architecture-002's
order 4 (its Build order). It depends on scenario 006 (the array frame, 006 D13's steering vector in
`array/geometry.py`, `array/doa.py`), scenario 013 (`array/beamforming.py`'s `AdaptiveWeights`
record, D16), scenario 015 (per-channel impairments and pilot-tone calibration, D21) and the
package refactor of `spec/architecture-002-packages.md`. The second PR adds the roll and R1, R2
after spec 008 (the planar constructors, the 2-D spectra and `spectrum_peaks_2d`, snapshot-level
scenes, D35) and spec 018 (`array_frame_to_enu`), and deletes this spec. Both PRs assume all of
these exist and build on the merged names (`scan`, `verify/`, `coordinates.py`, and
`figures.py`, which architecture-002's PR 7 makes a `figures/` package before the second PR).

**Words**, each used in this one sense below:

- **ULA**: uniform linear array, here 16 elements on x at λ/2. **Direction cosine** `u`: a
  direction's unit vector in the array frame (x right looking out, y the boresight, z up); a line
  measures only `u_x`. **DOA**: direction of arrival. **ENU**: east, north, up.
- **Steering vector** `a(u)`: `a_n = exp(+j2π p_n·u/λ)` for element positions `p_n` (006 D13).
  **Manifold**: the steering vectors over all directions, with whatever the hardware adds:
  **nominal** (the drawing's), **truth** (the simulated hardware's), **refined** (a calibration's).
- **Perturbation**: truth less nominal, in three layers (§2.1): **position error** `δ`; **mutual
  coupling** `C`, each element re-radiating part of what it receives into its neighbours; and the
  per-channel response `g`, the **gain and phase errors** between an element and the point where
  015's pilot tone is injected, which the pilot cannot see. M1 calibrates `δ` from known directions,
  M2 `C` and `g` from unsurveyed beacons, M3 `g`'s drift from the transmitter (§1.2).
- **Calibration source**: a signal at a known or estimable direction: the scenario-002
  transmitter (surveyed), the aircraft (reported positions; one instant of its track is an
  **epoch**), or **beacons** (sources placed only for calibration: unsurveyed in M2, surveyed in
  R2). **Arrival phase**: a source's phase at each channel relative to channel 0,
  `2π(p_n − p_0)·u/λ` plus what the perturbation adds; with `u` known, the rest is the
  calibration (§3.5).
- **FIM**: the Fisher information matrix, how strongly the data fix each parameter; its inverse is
  the **CRB** (Cramér–Rao bound), the least variance an unbiased estimator can reach. A parameter
  combination the data cannot see is a **null** direction of the FIM: the problem is **not
  identifiable** (§4.3). A **gauge** fixes a null by convention (element 0 the reference); an
  **anchor** fixes it with a source at a known direction.
- **SINR loss**: the optimum SINR (the best weights for the true steering vector and the true
  interference-plus-noise covariance, in closed form) over the achieved SINR, in dB, 0 at best. 013
  takes the same reference with the reciprocal sign (≤ 0 dB); 014 takes the noise-only matched
  filter. **INR**: interference-to-noise ratio per channel. **WNG** (white-noise gain)
  `|wᴴa|²/‖w‖²`: a beam's gain against uncorrelated noise, at most N (12.04 dB here).
- **MVDR** (minimum variance distortionless response, Capon's beam): least output power with unit
  gain towards the steering vector, from a covariance of interference and noise only; **MPDR**
  (minimum power distortionless response) is the same from a covariance that also holds the
  target, which then cancels part of the target if the steering vector is wrong (**self-nulling**,
  §4.6).
- **Robust beamformers** keep the target when its steering vector is known only to within a
  stated error: **RCB**, the robust Capon beamformer [11], and the **worst-case** beamformer [12]
  for a steering error of squared norm at most `ε` (the **uncertainty set**), and **robust LCMV**
  (linearly constrained minimum variance [13], WNG floor [14]).
- **MUSIC** (multiple signal classification): scenario 006's subspace direction finder. **PAST**
  [8]: a recursive update of the dominant eigenvector, forgetting factor β, a memory of 1/(1 − β)
  snapshots. **D14 cell, DataChip**: range-Doppler cells around a detection (006 D14); a
  covariance over them holds the target.
- **Attitude**: the array's orientation in ENU: boresight bearing, elevation tilt, and **roll**
  about the boresight. A **rolled array** has a roll its drawing omits (R1, R2). The **believed**
  attitude is the drawing's, the **reported** one the mount's; the **estimated** one solves
  **Wahba's problem** (the rotation best mapping measured directions onto surveyed ones).

### 1.1 Upstream inspiration

| Upstream | What it is | What radar-forge takes | Licence | Baseline or current |
| :--- | :--- | :--- | :--- | :--- |
| Friedlander & Weiss (1991) [1] | DOA with unknown mutual coupling and gain/phase: model `x = G·C·A(θ)s + n`, banded symmetric Toeplitz `C` for a ULA, alternating minimisation of a noise-subspace cost | The perturbation model, the alternating DOA / coupling / gain steps, each step a closed-form constrained quadratic | paper, written from equations | **Current** for coupling (M2) |
| Weiss & Friedlander (1990) [2] | Eigenstructure DOA with unknown sensor gain and phase | The gain/phase step inside [1]'s alternation | paper, written from equations | Current (the gain/phase half of M2) |
| Rockah & Schultheiss (1987) [3]; Weiss & Friedlander (1989) [4] | Array-shape calibration from sources at unknown locations: identifiability (one sensor position plus one direction fixed, three sources) and the maximum-likelihood (ML) estimator | The identifiability statement and its one exception, a nominally linear array, which small errors leave uncalibratable (§2.2's dilation); the reference-element and reference-direction gauge. From [3]'s abstract, opened in review (2026-12-10); neither paper's body was opened | paper, written from equations | Oracle for identifiability; the shape ML is not built (§4.7) |
| Wan, Tang, Zhu & Zhang (2014) [5] | Hybrid-CRB identifiability of array-shape self-calibration | The converse for large errors: if its accurate hybrid CRB is tight, a perturbed nominally linear array can be self-calibrated, and two non-collinear sources suffice for any nominal shape; §2.2's last paragraph. From [5]'s abstract, opened in review (2026-12-10); the paper's body was not | paper, written from equations | Oracle |
| Ng & See (1996) [6] | ML calibration of gain, phase, coupling and positions from sources in **known** directions, with CRBs | Known-direction position calibration (M1) and its CRB. M1's weighted least squares on each element's arrival phases simplifies [6]'s joint ML to first order in `δ` (*inferred*: only [6]'s abstract was opened), and meets the CRB here (A10: 0.99) | paper, written from equations | **Current** for known sources (M1) |
| Ye, Dai, Xu & Wu (2009) [7] | ULA coupling: the middle subarray sees coupling as a direction-dependent scalar | The banded-Toeplitz model's consequence used as a check (A5) | paper, written from equations | Reference |
| Yang (1995) [8] | Projection-approximation subspace tracking (PAST), O(N·r) per snapshot | Rank-one PAST on the scenario-002 transmitter's line-of-sight signal, for online drift (M3) | paper, written from equations | **Current** for drift (M3) |
| Viberg & Ottersten (1991) [9] | Subspace fitting; weighted subspace fitting (WSF) | The framing: M2's cost is a noise-subspace fit; WSF weighting is the recorded upgrade path (§4.7) | paper, written from equations | Reference |
| Dai, Hu, Xu & Chang (2015) [10] | Sparse Bayesian learning with mutual coupling | Listed as the sparse alternative; not built (§4.7) | paper, written from equations | Reference |
| Li, Stoica & Wang (2003) [11] | Robust Capon beamforming: spherical steering uncertainty, exact diagonal loading from `ε` | `robust_capon_weights` | paper, written from equations | **Current** |
| Vorobyov, Gershman & Luo (2003) [12] | Worst-case performance optimisation, an SOCP (second-order cone programme) | `worst_case_weights`, whose loading is RCB's root (§3.5) | paper, written from equations | **Current** |
| Frost (1972) [13]; Cox, Zeskind & Owen (1987) [14] | LCMV; white-noise-gain constraint as robustness | `robust_lcmv_weights` ("robust Frost"): refined-manifold constraints plus a WNG floor | paper, written from equations | Current (Frost alone is the baseline) |
| Van Trees (2002) [15] | MPDR versus MVDR, mismatch, CRB | The MPDR/MVDR distinction (§4.6) and the SINR-loss definitions | book, written from equations | Oracle |
| doatools.py (M. Wang) | Python DOA toolbox: array designs carry perturbation objects (location, gain, phase, mutual coupling), CRBs | The pattern: perturbations attached to the array object, not the estimator. Last commit 2018 | MIT | Pattern only |
| MATLAB `pilotcalib` (Phased Array System Toolbox) [18] | Element positions from three or more pilot sources at known directions; the first element the reference, nominal positions within λ/2 (its documentation page, opened in review, 2026-12-10) | M1's library counterpart; not called | commercial | Reference |
| SciPy `Rotation` [16] | `from_euler(seq, angles)` (upper case intrinsic), `as_euler`, `align_vectors(a, b, weights)` ("best estimate of the rotation that transforms b to a" from weighted vector pairs; Wahba's problem, Kabsch) | `from_euler('ZXY', [−bearing, elevation, roll])` as the oracle of `attitude_matrix` (A28); `align_vectors` as the oracle of `estimate_attitude` (§4.9, A25), not called by it | BSD-3-Clause | Oracle |

### 1.2 Calibration methods, classified

| Method | Layer (§2.1) | Sources | Estimates | Fixes ambiguity by | Role here |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Pilot tone (015) | none: it ends where `g` begins | injected reference | channel gain, phase, delay up to the injection point | channel 0 | Upstream of this slice; sees nothing beyond the injection point |
| Known-direction least squares (LS) / maximum likelihood (ML) [6] | `δ` | ≥ 3 known, linearly independent directions | element positions (3-D) | reference element only | **M1, current** |
| Gain/phase eigenstructure [2] | `g` | unknown directions | gain, phase, DOAs | channel 0 **and** a phase-slope gauge or one known direction | M2, inside [1] |
| Coupling + gain/phase, alternating [1] | `C`, `g` | ≥ 2 unknown (§2.2), + 1 known for absolute DOAs | `c_1…c_P`, gain, phase, DOAs | channel 0, `c_0 = 1`, the scenario-002 transmitter | **M2, current** |
| Shape self-calibration [3], [4] | `δ` | ≥ 3 unknown, small errors [3]; 2 non-collinear, large errors [5] | positions, DOAs | reference element + reference direction; **not enough for a ULA** (dilation) | Identifiability oracle only |
| Subspace tracking [8] | `g`'s drift | one known, continuously present | channel response vs time | channel 0 | **M3, current** |
| Attitude from surveyed directions (Wahba) | the attitude (§2.3) | ≥ 2 known, non-collinear (a face) | the array's three attitude angles | nothing on a face; a line refuses (rotation about its own axis) | **R2, current** (§4.9); R1's current is the mount's reported roll, because the data cannot give a line's rotation about itself |
| Nominal manifold, no calibration | none | — | nothing | — | **Baseline** throughout |

---

## 2. Overview & Geometry

The site is scenario 001's Duke Receiver, with the shared 16-element ULA of scenario 006. Two
calibration sources are already in the repository: the scenario-002 transmitter at Raleigh-Durham,
whose line-of-sight signal comes from a surveyed position, and the aircraft of
`data/flight_coordinates.csv`, whose reported positions (as ADS-B, the position report an
aircraft broadcasts, gives them) make its echo a source of known, but less well known, direction.
M2's beacons are new (§3.3).

```
                                 N (0 deg)
                                 |
      W ---------------- [ Duke Receiver ] ---------------- E
                    16-element ULA, d = lambda/2 = 15.2955 mm
                    array +x (right, looking out) points to 275 deg
                        /        |         \
                       /         |          \
                      /          |           \
     aircraft track              boresight    Raleigh-Durham transmitter
     166.4-238.6 deg true        185.0 deg    134.99 deg true, el -0.19 deg
     array az -18.6 .. +53.6     (§4.4)       array az -50.01 deg, 19.601 km
     el 3.7-15.7 deg                          surveyed: 1 m -> 51 urad
```

What the slice builds, end to end:

```
  ArrayManifold (TRUTH)                     config/scenario_016_*.toml
  geometry + delta, C, g(t)    <---------   [impairments] [[calibration_source]]
        |  rx_response_linear(u)  (fmcw_deramp_baseband's, (n_paths, n_rx))
        v
  signal.py  -> cube (n_pulses, n_samples, n_rx)  -> calibration snapshots
        |                                         (transmitter; D14 cells; beacons)
        v
  array/calibration.py       identifiability (FIM)  ->  NonIdentifiableError, or
  array/self_calibration.py  known_direction_positions (M1)
        |                    coupling_gain_alternating (M2)
        |                    track_channel_response    (M3, PAST)
        v
  ManifoldEstimate  .manifold : ArrayManifold (ESTIMATE)  + CRB, gauge, diagnostics
        |                                                     (D23: no data touched)
        v  steering_vectors(u_target)
  array/beamforming.py  robust_capon_weights | worst_case_weights | robust_lcmv_weights
        |               -> AdaptiveWeights (scenario-013 D16)
        v
  apply_weights  ->  SINR loss vs the closed-form optimum, per scan
        v
  verify/self_calibration.py  stage "self_calibration" -> self_calibration.csv, manifold.csv,
                              beamformer.csv, self_calibration.png
```

Truth and estimate are the **same type**: a test compares them field by field, and synthesis uses
exactly the object an estimator would produce, so no second code path can drift.

### 2.1 The perturbation model, in layers

```
  a_true(u) = diag(g) · C · a(u ; p + delta)

  a(u ; p)   geometric steering vector, scenario-006 D13:  a_n = exp(+j 2 pi p_n.u / lambda)
  delta      element position error, (n_rx, 3) m: in-plane (x, y) and out-of-plane (z)
  C          mutual coupling, (n_rx, n_rx): banded symmetric Toeplitz for a ULA,
             C[m, n] = c_|m-n| for |m-n| <= P, else 0;  c_0 = 1
  g          per-channel complex response, (n_rx,): what 015's pilot cannot see, plus drift
```

The order is physical: the wave meets the elements where they really are (`δ`), the elements
exchange energy (`C`), and then each channel scales what it receives (`g`). `C` is symmetric and
not Hermitian, because coupling between reciprocal elements is reciprocal. An early prototype
built `C` with `scipy.linalg.toeplitz(c)`, which returns a *Hermitian* matrix when given one
argument, and the alternating estimator converged to the wrong answer with a non-zero cost. The
contract (§3.5) calls `toeplitz(col, col)`, and A3 checks `C == Cᵀ`.

### 2.2 Identifiability, stated once

Each row is a null direction of the FIM, counted on `F̃` (§3.5: unit diagonal, largest singular
value about 2.5 here): singular values below 1e-10 of the largest are null; the smallest non-null
one is at least 2.3e-5 in every case. The ULA; sources at array azimuths −30°, 20°, 26° (M2) or M1's:

| Ambiguity | Why | Null dimensions | Fixed by |
| :--- | :--- | ---: | :--- |
| Translation | A common shift of every element adds `k·u·t` to each source's phase, which the unknown source phase absorbs | 3 (2 in plane) | Reference element: `δ_0 = 0` |
| Rotation (unknown directions) | Rotating the array and every source together changes nothing | 1 in plane | A reference direction (element 0 → 1) **or** a known source |
| **For the user guide.** **Dilation (linear arrays only)** | A ULA measures only `x_n·sin θ`, so `x_n → (1+a)·x_n` with `sin θ_k → sin θ_k/(1+a)` is exact. The null vector computed has `δx_n ∝ x_n` | 1 | A second known direction, or one known direction plus the reference direction. One known source alone leaves the rotation–dilation combination that keeps its direction fixed (1 null) |
| Common complex gain | `g → α·g` is absorbed into the source amplitudes | 1 (complex) | Channel 0: `g_0 = 1`; and `c_0 = 1` |
| **Phase ramp (ULA)** | `g_n → g_n·e^{jnβ}` is exactly a shift of every source by `β/π` in `u`. With symmetric coupling the ramp is only weakly observable: smallest singular value of `F̃` 3.2e-5, condition number 7.5e4 (`σ_min/σ_max` 1.3e-5) | 1 exact (gain/phase only); weak (with `C`) | One known direction (the transmitter), or a declared gauge: zero mean phase slope, DOAs then reported relative |
| Too few sources | One unknown source cannot separate `g`, `C` and its own direction | 4 (M2, K = 1) | K ≥ 2 unknown sources |
| Out-of-plane `δz` with sources near el = 0 | `δz` enters only as `δz·sin el` | weak | Elevated sources (the aircraft at 10.8° and 15.7°) |
| **Attitude about a line's own axis** (§4.9) | A line measures only `u·x̂`; a rotation of the array about `x̂` leaves every `u·x̂` unchanged. The attitude FIM of §4.9 has the null vector (1, 0, 0) in the array frame, for any sources | 1 of 3 | A planar array (rank 3 with two or more non-collinear known directions); one direction alone leaves the rotation about itself (1 null) |

With every M1 direction known and the reference element fixed, the 3-D FIM has no null; its
condition number is 7.2e3, set by `δz` (smallest singular value of `F̃` 3.5e-4, `σ_min/σ_max`
1.4e-4). M2 with the transmitter as anchor has condition number 93.7. Wan et al. [5] show that
large position errors make a perturbed linear array self-calibratable in principle. The FIM here
is evaluated at the current estimate, so that case is detected as ill-conditioned rather than
assumed away.

### 2.3 The rolled array: R1 and R2 (second PR)

Two scenes at the Duke Receiver, each with a mounting roll the drawing omits: R1 on 006's
16-channel FMCW (frequency-modulated continuous wave) chain, R2 on 008's 4 × 4 square at the same
spacing at snapshot level (snapshots drawn directly, with no IQ, in-phase and quadrature, sample
chain: 008 D35). File angles are data-001's cone angle `azimuth_boresight_deg`, asin(u) from the
boresight towards +x (not the known-elevation azimuth, §3.7), unless named as a compass bearing.

```
  R1: the rolled line                        R2: the rolled square
      (boresight bearing 235.795)                (true 187 / 1 / 30 deg, believed 185 / 0 / 0)
      target: boresight bearing, el 20, 5 km     3 beacons, surveyed; target 185 deg, el 20
             *                                   z  o o o o
             |                                   ^  o o o o
      right end down 30 deg                      |  o o o o
   o o o o                                       |  o o o o
           o o o o                               +-----> x
                   o o o o
                           o o o o
```

```
  config/scenario_016_rolled_{line,planar}.toml
     [receive_array] boresight_roll_deg   [attitude]   [[source]] bearing_deg, elevation_deg
          |
  array/geometry.py   ArrayGeometry(boresight_roll_deg), attitude_matrix,            WIDENED, NEW
          |           rotate_elements; _array_axes = attitude_matrix.T (bit-identical at
          |           roll 0); enu_to_array_frame, array_frame_to_enu (018) pick the roll up
          v
  synthesis on the truth geometry: R1 006's FMCW chain, narrowband               UNCHANGED
          |   R2 verify/snapshot_doa.py, one batch per source, bearings converted WIDENED
          v
  attitude stage   R1: 006's chip peak cell -> array/likelihood.deterministic_ml (one source)
  (R1, R2)         R2: 008's snapshot batches, one per source -> 2-D Bartlett,
          |            spectrum_peaks_2d(evaluate=) -> (u_x, u_z)
          |        array/self_calibration.estimate_attitude (§4.9)   -> AttitudeEstimate
          |          (raises NonIdentifiableError for the line, naming its axis)
          |          -> attitude.csv, attitude.png
```

| Id, slug | Scene | Baseline (fails) | Current (succeeds) |
| :--- | :--- | :--- | :--- |
| **R1** `rolled_line` | scenario 001's S1 chirp (2 MHz), 006's line rolled 30°, target at the boresight bearing and 20° elevation, 5 km | the nominal attitude (roll 0): u = −0.171010 against 0 expected, azimuth −10.4854°; `estimate_attitude` refuses the line | the reported attitude (roll 30°, the mount's): azimuth error ≤ 0.01° |
| **R2** `rolled_planar` | snapshot level, 4 × 4 square, true attitude (187°, 1°, 30°), believed (185°, 0°, 0°), three surveyed beacons and a target | the believed attitude: the target 11.8227° off (read at bearing 173.5618°, elevation 15.4003°) | `estimate_attitude` from the beacons: efficient to within sampling error; the target, measured with its own noise, read to 0.04278° on average, 0.12491° at worst over 200 scans |

---

## 3. Parameter Matrix

### 3.1 Site, array and sources

| Parameter | Value | Source |
| :--- | :--- | :--- |
| Site | Duke Receiver, 36.00250 °N, 78.94100 °W, 60 m | Scenario-001 §3.1 |
| Array | ULA, `n_rx` = 16, `element_spacing_wavelengths` 0.5, phase centre at the origin | Scenario-006 D13 |
| `carrier_frequency_hz`, λ, d | 9.8 GHz, **30.5911 mm**, **15.2955 mm** | Scenario-001 |
| Aperture `n_rx·d` | 0.24473 m; Fraunhofer distance `2D²/λ` **3.92 m** | Every source is far field |
| `beamwidth_3db_rad` at broadside (untapered; spec 008's `array/pattern.py`, exactly −3.0 dB, full width) | **6.3486°**, 0.11075 in `u`; a tenth of it **0.63486°** | Adaptive beamformers run untapered; 015's 8.4933° is the Taylor −35 dB beam |
| Per-channel `gain_rx_dbi` | 20.0 | Scenario 006's configs (`[receiver]`) |
| `boresight_azimuth_deg` | **185.0** (not 006's 235.795; §4.4) | Specified |
| Scenario-002 transmitter | 35.87750 °N, 78.78750 °W, 25 m; **19.601 km**, bearing **134.99°**, el **−0.19°**; array az **−50.01°** | Computed with the geodesy in `coordinates.py` |
| Transmitter in band at 9.8 GHz | Scenario 002's B1 puts the Raleigh-Durham ATC transmitter at 9.8 GHz, a fiction; its B2, at 2.8 GHz, is "the realistic S-band ATC transmitter". Kept so the array is one hardware item across 006 and 013–016 | `config/scenario_002_bistatic_{xband,sband}.toml`: B2's `description`; B1's transmitter from the X-band file's header comment |
| Transmitter line-of-sight SNR (signal-to-noise ratio) | 30 dB per channel per sample, `n_snapshots` 256 per scan | Specified: its antenna pattern towards Duke is unknown |
| Line of sight | 4/3-Earth radio horizons sum to 52.5 km, against 19.6 km | Computed; terrain ignored |
| Aircraft | `data/flight_coordinates.csv`, 1500 m above mean sea level, 10 dBsm, Swerling 0 (constant radar cross-section, RCS) | Scenario-001 |
| Aircraft calibration snapshot | One D14 peak cell per epoch; per-channel SNR `35.08 + 40·log₁₀(22.010 km/R)` dB | Scaled as R⁻⁴ (two-way) from 35.08 dB at 22.010 km, which 006's spec (now deleted) gave; element-pattern roll-off not modelled. 006's configs `parallel_resolved` and `parallel_subrayleigh` carry `expected_snr_db` 42.01 at 17 560.7 m, 38.09 dB here scaled alike, and §3.7's budget reproduces their 42.0115 dB: the evidence favours 38.09. The 3.01 dB is open for the owner; every number here is built on 35.08 |
| Reported-position error | 0 (default) or 30 m per axis, 1σ | Specified, for §4.5 |

An array azimuth is a bearing less the boresight's 185°. Over the full track the aircraft spans
array azimuth −18.63° to +53.57° and elevation 3.65° to 15.66°; over the default window
(`start_time_s = 0`, 120 scans at t = 0–119 s), +47.34° to +53.57° at 16.64–18.36 km.

### 3.2 Perturbations

| Parameter | M1 | M2 | M3 | Model |
| :--- | :--- | :--- | :--- | :--- |
| `position_error_rms_m` (x, y, z, each) | 1.5296e-3 (0.05 λ) | 0 | 0 | Gaussian, seeded; relative to element 0: each element's draw less element 0's, so `δ_0 = 0` and elements 1–15 carry √2 × 0.05 λ rms (the `ε` of §3.4 needs this; with element 0 simply zeroed it is 2.36) |
| `coupling_coefficients_linear` `[c_0, c_1, c_2]` | `[1, 0, 0]` | `[1, 0.2·e^{jπ/3}, 0.06·e^{−jπ/4}]` (−13.98 dB, −24.44 dB) | as M2, known | Banded symmetric Toeplitz, P = 2 |
| `aperture_gain_error_rms_db`, `aperture_phase_error_rms_deg` | 0, 0 | 0.5, 5.0 | 0, 0 at t = 0 | Beyond 015's injection point; channel 0 the reference. 016's own keys: 015's `gain_error_rms_db` and `phase_error_rms_deg` hold the errors its pilot sees, so one key would name two places |
| `phase_drift_rms_deg_per_k`, `gain_drift_rms_db_per_k` | — | — | 2.0, 0.05 | Per channel, `φ_n(t) = κ_n·ΔT(t)` |
| `temperature_offset_k` | — | — | 0 → 10 linearly over the 120 scans | Compressed: a diurnal swing in two minutes, so the test is short |

Over M3 the drawn drift reaches **14.35°** rms phase and **0.466 dB** rms gain at the last scan.
Thermal expansion over the same 10 K, at aluminium's ≈23 × 10⁻⁶ K⁻¹, moves the far end element
52.8 µm from element 0, **0.0017 λ**. That is why M3's drift is channel-only, and why one known
direction is enough to track it.

### 3.3 The three variants

| | **M1** `position_known_source` | **M2** `coupling_blind` | **M3** `online_drift` |
| :--- | :--- | :--- | :--- |
| Perturbation | Positions only | Coupling + gain/phase | Channel drift; coupling known |
| Calibration sources | Transmitter + aircraft at 3 epochs, all known | 3 calibration beacons at unsurveyed positions, array az −30°, 20°, 26° **unknown** to the estimator (SNR 20 dB, 200 snapshots, uncorrelated); transmitter as optional anchor | Transmitter, every scan |
| Estimator | `known_direction_positions` (weighted LS on arrival phases) | `coupling_gain_alternating` [1] | `track_channel_response` (PAST, β = 0.99) |
| Then | MPDR, RCB, worst case, robust LCMV toward the aircraft at t = 94 s | MUSIC on the refined manifold (`array/spectra.py`'s `music_spectrum`) | MPDR and RCB, every scan |
| Teaching contrast | Nominal MPDR self-nulls; calibration alone is not enough | Nominal MUSIC bias is 21–28 times the CRB's standard deviation but under a tenth of the 3 dB width | A stale calibration decays into self-nulling |
| Cost (§3.5; not timed) | One weighted LS in three unknowns per element | ≤ 200 alternations, each MUSIC's peaks, a 3 × 3 and a 16 × 16 solve | Rank-one PAST, O(N) per snapshot [8] |

M1's aircraft epochs are chosen for direction diversity: t = 13349 s (7.659 km, az −18.63°, el
10.80°, 53.42 dB), t = 13074 s (5.326 km, −9.34°, 15.66°, 59.73 dB) and t = 94 s (17.267 km,
+53.57°, 4.71°, 39.30 dB). The third is also M1's beamforming target.

**Interference for the SINR tests (M1, M3).** The transmitter's line-of-sight signal at INR 30 dB
per channel, and a second strong source of interference, at INR 20 dB, half the 3 dB width (0.0554
in `u_x`) nearer boresight than the target. The target is in the training covariance at 10 dB per
channel, which is what forming the covariance over a DataChip's cells does (`verify/doa.py`
trains on a chip's cells). SINR is evaluated in closed form on the model covariance.
Sample-support effects belong to 013.

### 3.4 Derived quantities

All computed by the scenario's prototype scripts, 300 Monte-Carlo draws of the perturbation where
a distribution is quoted.

| Quantity | Value |
| :--- | ---: |
| M1 position CRB, rms per axis (x, y, z) | **0.0410, 0.0472, 0.1477 mm** (0.00134, 0.00154, 0.00483 λ) |
| M1 LS estimator RMSE (root-mean-square error) ÷ CRB, per axis | 0.986, 0.992, 0.991 |
| M1 with 30 m reported-position error: RMSE ÷ CRB | 26.7, 32.2, 47.1 |
| 30 m as an angle at 5.326 / 7.659 / 17.267 km | 0.323°, 0.224°, 0.100° |
| M1 uncertainty radius `ε` (95th percentile of ‖a_true − ā‖²), nominal / refined | 7.565 / 0.00206 (‖a‖² = 16) |
| M2 joint CRB on DOA (−30°, 20°, 26°), anchored | 0.00908°, 0.01137°, 0.01149° |
| M2 CRB with the manifold known | 0.00684°, 0.00862°, 0.00973° |
| M2 CRB on `c_1`, `c_2` (complex magnitude) | 0.00304, 0.00308 |
| M2 nominal MUSIC bias (asymptotic and 100-trial mean) | 0.059°, −0.320°, −0.244° = 6.5, 28.1, 21.2 × CRB; 0.050 of the 3 dB width at most |
| M2 pair separation | 6.0°, 0.096 in `u`, 0.87 of the 3 dB width in `u` |
| M3 PAST memory `1/(1 − β)` | 100 snapshots; drift per scan 0.121° rms |

SINR loss against the optimum, M1 (σ = 0.05 λ, interferer at half the 3 dB width). A **refined**
row's positions are the truth plus a Gaussian error per element and axis at its CRB standard
deviation, correlations ignored; with the CRB's full covariance the refined MPDR mean is 1.80 dB,
RCB's 0.32 dB and `ε` 0.0036 (re-derived; the stage's M1 estimate has those correlations).

| Beamformer | Manifold | Mean | 5 % | 95 % | Max |
| :--- | :--- | ---: | ---: | ---: | ---: |
| MPDR (target in training) | nominal | **29.97 dB** | 27.08 | 33.00 | 34.55 |
| RCB, `ε` = 7.565 | nominal | **19.76 dB** | 14.70 | 23.84 | 25.34 |
| Robust LCMV, WNG ≥ 6.02 dB | nominal | 8.63 dB | 6.28 | 11.59 | 12.90 |
| MPDR | refined (CRB residual) | **2.51 dB** | 1.41 | 3.81 | 5.10 |
| Robust LCMV, WNG ≥ 6.02 dB, null on transmitter | refined | 2.45 dB | 1.50 | 3.16 | 3.34 |
| **RCB**, `ε` = 0.00206 | refined | **0.69 dB** | 0.33 | 1.18 | 1.90 |
| MVDR (target-free training) | nominal | 0.70 dB | 0.34 | 1.17 | 1.69 |
| MVDR (target-free training) | refined | 0.00 dB | 0.00 | 0.00 | 0.00 |

**For the user guide.** The last two rows explain the slice. Without the target in the training
data, a nominal manifold costs under 2 dB. The damage is done by mismatch **and** a target in the
covariance together. RCB on the nominal manifold still loses 19.76 dB because its uncertainty set
(`ε` = 7.565 against ‖a‖² = 16) nearly takes in the strong interferer half a beamwidth away (its
nearest scaled steering vector lies at 7.98), so RCB loads so heavily that it barely nulls the
interferer (*inferred*). `ε` is that large because element 0's own draw adds one phase to elements
1–15 alike (`δ_0 = 0`, §3.2), nearly a common phase, which changes no beam. Modulo a common phase
`ε` is 2.38 (re-derived, 20 000 draws); there nominal RCB loses ≈ 6.6 dB (300 draws), and A12's "≥
15 dB" would fail. `ε` is the owner's choice; A12 keeps 7.565 (a 300-draw percentile; 6.94 over 20
000 draws). The worst-case beamformer with `‖Δa‖ ≤ √ε` gives weights collinear with RCB's (|cos| =
1.000000; loading 51.99 against RCB's 51.87 in the grid prototype).

M2 alternating estimator, anchored, 100 trials of 200 snapshots: DOA mean bias −0.0047°,
−0.0043°, −0.0013°; RMSE ÷ joint CRB 1.11, 1.08, 1.00. Coupling RMSE ÷ CRB 1.11 (`c_1`), 1.28
(`c_2`), largest error in any trial 0.0102. Phase RMSE 0.270°, 1.18 × CRB. Blind (gauge: zero
phase slope), asymptotic: every DOA shifted by a common −0.00069 to −0.00079 in `u`, against the
true phase slope's −0.00081; pair separation 5.992° against 6.000°.

M3, per scan (scans 10–119 for the maxima):

| | t = 0 | t = 30 | t = 60 | t = 119 | max |
| :--- | ---: | ---: | ---: | ---: | ---: |
| MPDR, calibration frozen at t = 0 | 0.00 | 15.55 | 21.69 | **27.80 dB** | 27.80 |
| RCB, frozen, `ε` = actual drift × 1.1 (oracle) | 0.00 | 3.76 | 5.12 | 6.37 | 6.37 |
| MPDR, PAST-tracked | 0.20 | 0.21 | 0.19 | 0.18 | **0.42 dB** |
| RCB, PAST-tracked | 0.13 | 0.13 | 0.13 | 0.13 | **0.24 dB** |
| PAST channel-phase error, rms | 0.112° | 0.130° | 0.094° | 0.078° | 0.226° |

### 3.5 Mathematical contracts

Scenario 006's array frame, steering vector and `y = wᴴx` (`array/geometry.py`'s docstring; today
`array.py`'s) and scenario-013 §3.5 hold unchanged.

| Contract | Statement |
| :--- | :--- |
| Manifold | `a_true(u) = diag(g)·C·a(u; p + δ)`, shape `(n_rx, n_directions)`; `u` is the D13 unit vector, `(n_directions, 3)`. The geometric factor is 006's `steering_vectors`, so the D13 sign lives in one place |
| Synthesis | `rx_response_linear = steering_vectors(u_paths).T`, shape `(n_paths, n_rx)`, as `fmcw_deramp_baseband(rx_response_linear=)` takes it |
| Coupling | `C = scipy.linalg.toeplitz(col, col)`, `col = [c_0, …, c_P, 0, …]`, `c_0 = 1`. Symmetric, not Hermitian |
| Narrowband | As `fmcw_deramp_baseband`'s docstring states: aperture transit time ÷ `1/B` = 1.53e-3. 015's group delay enters `g` as its band-centre phase |
| Arrival phase | For a known-direction source `k`, `ψ_{k,n} = arg(v_n·v_0*) − arg(a_n(u_k; p)·a_0(u_k; p)*)`, `v` the principal eigenvector of the source's sample covariance (or the single D14 snapshot). Then `ψ_{k,n}/k₀ = u_k·(δ_n − δ_0)` to first order, `k₀ = 2π/λ`, with no wrap while `|u_k·(δ_n − δ_0)| < λ/2` (7.1 σ of §3.2's relative draw) |
| Known-direction LS [6] | [6]'s joint ML to first order in `δ` (*inferred*, §1.1). Per element: minimise `Σ_k w_k (u_k·δ_n − ψ_{k,n}/k₀)²`, `w_k = L_k·SNR_k`. Three unknowns per element; needs ≥ 3 linearly independent `u_k` |
| M1 CRB | `F = 2·Σ_k L_k·SNR_k·Re(D_kᴴ P⊥_{a_k} D_k)`, `D_k = ∂a(u_k)/∂δ`, `P⊥_a = I − aaᴴ/N`: deterministic model, complex amplitude per snapshot a nuisance |
| M2 cost [1] | `J(g, c, θ) = Σ_k ‖Ê_nᴴ·diag(g)·C(c)·a(θ_k)‖²`, `Ê_n` the sample noise subspace, `N − K_total` columns |
| M2 steps | (i) DOA: MUSIC peaks with the current `diag(g)·C`. (ii) `c`: `C(c)a = Q(a)c`, `Q[m, p] = Σ_{|m−n| = p} a_n`, so `J = cᴴMc`; minimise with `c_0 = 1`: `c = M⁻¹e_0/(e_0ᵀM⁻¹e_0)`. (iii) `g`: `diag(g)Ca = diag(Ca)g`, the same form with `g_0 = 1` [2]. `M` is singular on noise-free data; solve with a relative load of 1e-9·tr(M)/n. Stop when `ΔJ/J < 1e-12` or at 200 iterations |
| Gauge (blind) | After each `g` step, remove the least-squares phase slope of `unwrap(arg g)`. Results are then **relative**: DOAs carry one unknown common `u` shift, and the result says so |
| Anchor | A known-direction source enters steps (ii)–(iii) with its `a` fixed and is excluded from step (i) |
| Stochastic FIM | `F_ij = L·Re tr(R⁻¹ ∂_iR R⁻¹ ∂_jR)`, central differences, source powers and noise known (an optimistic bound, stated in the result) |
| Identifiability | `F̃ = D^{-1/2}FD^{-1/2}`, `D = diag F`. Null dimension = #{σ_i/σ_max < 1e-10}: raise. `σ_min/σ_max < 1e-4` (one over the condition number): weakly identifiable, a declared gauge or anchor required. M1 (1.4e-4) passes; blind M2 (1.3e-5) does not |
| PAST [8] | Rank one: `y = wᴴx`, `h = P·y`, `γ = h/(β + y*h)`, `P = (P − γh*)/β`, then `P ← (P + P*)/2`, `w ← w + (x − w·y)·γ*`. The Hermitian step is Yang's `Tri{·}`; the prototype without it diverged at scan 13. Channel response: `ĝ = w ⊘ (C·a(u_tx))`, `ĝ ← ĝ/ĝ_0` |
| SINR | `SINR(w) = σ_s²|wᴴa_s|²/(wᴴR_in w)`, `SINR_opt = σ_s²·a_sᴴR_in⁻¹a_s`, loss = `SINR_opt/SINR(w)`, with `a_s` the **true** steering vector |
| MPDR / MVDR | `w ∝ R⁻¹ā`, `R = R_in + σ_s²a_sa_sᴴ` (MPDR) or `R_in` (MVDR) [15]: the existing `mvdr_weights(R, ā)` on either covariance |
| RCB [11] | `â = ā − (I + λR)⁻¹ā` with `‖(I + λR)⁻¹ā‖² = ε`, solved on `R = VΓVᴴ` as a monotone scalar root in λ; `â ← √N·â/‖â‖`; `w = R⁻¹â/(âᴴR⁻¹â)`. Equivalent loading `1/λ`. Requires `ε < ‖ā‖²` |
| Worst case [12] | `min wᴴRw` s.t. `Re(wᴴā) − √ε‖w‖ ≥ 1`. The KKT (Karush–Kuhn–Tucker) condition is `(R + γI)w = μā`, `γ = μ√ε/‖w‖ ≥ 0`, so `w ∝ (R + γI)⁻¹ā`. With the constraint active, eliminating μ gives `‖γ(R + γI)⁻¹ā‖² = ε`: RCB's equation with γ = 1/λ. So γ is RCB's monotone root, solved the same way with no SOCP solver, and the weights are collinear with RCB's by construction (A16 checks them against an independent solve) |
| Robust LCMV [13], [14] | `w = (R + γI)⁻¹C_c(C_cᴴ(R + γI)⁻¹C_c)⁻¹f`, `C_c = [â_s, â_tx]`, `f = [1, 0]`; γ the smallest load with `WNG = |wᴴâ_s|²/‖w‖² ≥ 10^(min_white_noise_gain_db/10)` (monotone in γ) |
| Units | `u` dimensionless inside `array/`; angles in radians in code, `_deg` at file boundaries (data-001's Conventions every file shares) |

### 3.6 Output schema

The core stages write data-001's files unchanged, for a 16-channel array. The `self_calibration`
stage (`verify/self_calibration.py`) adds four, as additions to data-001's run directory and file
specifications (CSV and PNG only):

| File | Content |
| :--- | :--- |
| `manifold.csv` | One row per element per manifold per scan: `scan`, `manifold` (`truth`, `estimate`), `rx_index`, `position_x_m`, `position_y_m`, `position_z_m`, `channel_gain_linear` (magnitude), `channel_phase_deg`. M1 and M2 write scan 0 only; M3 every scan |
| `self_calibration.csv` | One row per estimated parameter per scan: `scan`, `method`, `gauge`, `parameter` (the FIM's parameter name: `delta_x_3`, `c_1_real`, `doa_0`, ...), `truth`, `estimate`, `crb_std`. The identifiability report (`null_space_dim`, `condition_number`) and the cost history are printed and recorded by the stage, not written |
| `beamformer.csv` | `scan`, `time_s`, `method` (`mpdr`, `mvdr`, `rcb`, `worst_case`, `robust_lcmv`), `manifold` (`nominal`, `refined`; for M3 `tracked`, PAST's estimate at that scan, and `frozen`, the calibration of scan 0 kept), `sinr_loss_db`, `white_noise_gain_db`, `diagonal_loading_w` |
| `self_calibration.png` | The true and estimated element errors; the coupling coefficients; for M3, channel phase against scan, tracked and frozen |

Complex values are written as magnitude and phase (data-001's Principles and Conventions every file
shares). Only the scenario file's `[receive_array] boresight_azimuth_deg = 185.0` records the
re-pointed boresight (§4.4).

### 3.7 R1 and R2: parameters, numbers, contracts and files (second PR)

**Radar and arrays.**

| Parameter | R1 | R2 | Source |
| :--- | :--- | :--- | :--- |
| `carrier_frequency_hz`, λ | 9.8 GHz, 30.5911 mm | as R1 (`[snapshots]`) | scenario 001 |
| `bandwidth_hz`; `chirp_duration_s`, `prf_hz`, `sample_rate_hz` | 2.0e6; 1.0e-3, 1.0e3, 1.0e6 | — | scenario 001 S1 |
| sweep rate α; bistatic reach `c f_s/α` | 2.0e9 Hz/s; 149 896.229 m | — | B/T |
| `n_pulses`; `transmit_power_w`, `gain_tx_dbi` | 256; 100.0, 30.0 | — | specified |
| per-channel `gain_rx_dbi`, `noise_figure_db` | 20.0, 3.0 | — | scenario 006 |
| Array | 006's line, `n_rx` 16, `element_spacing_wavelengths` 0.5 | 008's `"ura"`, `n_rx_x` = `n_rx_z` = 4, 0.5 | 006, 008 §3.1 |
| `boresight_azimuth_deg`, `_elevation_deg`, `boresight_roll_deg` (truth) | 235.795, 0.0, **30.0** | **187.0, 1.0, 30.0** | specified |
| `[receive_array] synthesis` | `"narrowband"`, the default: the file does not set the key, which is 008's (008 D85) | — | 008's W1, W2 |
| `[attitude] nominal_attitude_deg` | [235.795, 0.0, 0.0] | [185.0, 0.0, 0.0] | the drawing; roll unmodelled |
| `[attitude] reported_attitude_deg` | [235.795, 0.0, 30.0] | — (absent: no `reported` rows in `attitude.csv`) | R1: the mount survey or an IMU (inertial measurement unit) |
| `[attitude] n_grid`, `half_width_bins` | 4096, 2 (006's `[doa]` values; R1 has no `[doa]` table, which needs two sources) | — | R1's one-source ML grid and its chip |
| `[scans]` `duration_s`, `scan_period_s` | 20.0, 1.0: 20 scans | 200.0, 1.0: 200 scans | 200 trials for R2's Monte Carlo |
| `[scenario] seed` | 20261118 | 20261118 | scan s of R2 draws from `default_rng([seed, 21, s])` |

R2 builds two geometries: the truth from `[receive_array]` (its `boresight_*` angles convert each
`[[source]]`'s bearing and elevation into the true array frame for synthesis), and the believed
one from `[attitude] nominal_attitude_deg` (the read-outs). R1 likewise synthesises on the truth
and reads through `nominal` and `reported`.

**Target, beacons and processing.**

| Parameter | Value | Why |
| :--- | :--- | :--- |
| R1 target | `position_enu_m` = 5000 m × (sin β cos ε, cos β cos ε, sin ε), β = 235.795°, ε = 20°; `rcs_dbsm` 10.0; at rest | on the nominal boresight plane, 20° up |
| R2 beacons | `[[source]]` by compass bearing and elevation: (155°, 2°), (210°, 5°), (190°, 25°); `snr_db` 20.0 per element; `n_snapshots` 100 | surveyed directions, spread in both angles so the attitude FIM has full rank (A27) |
| R2 target | `[[source]] name = "target"`, (185°, 20°), 20 dB, 100 snapshots: **measured** by the same 2-D search as the beacons, with its own noise (per-axis CRB 5.0329e-4 in u, 0.0288°), then read through each attitude | the same direction relative to the nominal boresight as R1's; A36 scores this measured read. The noiseless read (the true array-frame direction through the estimate) isolates the attitude's share and is reported beside it, not scored |
| R2 draws | one batch per source, in `[[source]]` order, each 008 §3.2's generator with that source alone | the beacons are a calibration sequence, one at a time |
| `[attitude] beacons`, `target` | `["beacon-1", "beacon-2", "beacon-3"]`, `"target"` | R2's roles |
| R2 2-D search | 008's `direction_cosine_grid(200, 200)`, Bartlett, `spectrum_peaks_2d(…, 1, evaluate=)`, refined by 008's Nelder–Mead to 1e-9 of a grid step (1e-11 in u) | one source per batch: Bartlett's peak is the ML estimate. The refinement must reach the CRB: the prototype used `xatol` 1e-10 and 1e-8; both meet it |
| `estimate_attitude` weights | none (equal) | every beacon has the same SNR and snapshot count, so `1/σ²` weights are equal and immaterial; a scene with unequal beacons passes `1/σ²` from the planar single-source bound `1/(2 K SNR k² Σ x_n²)` per axis, computed in the stage (one line, no new helper; 006's `crb_deterministic` is one-dimensional in u) |

**Derived numbers**, from the prototype, quoted verbatim. Budget (`received_power_w`, per channel,
processed `P_r T N/(k T₀ F)`): R1's target −131.2232 dBW, **63.8344 dB** over 256 chirps (the
same formula gives 006's 42.0115 dB at 17 560.7 m). The attitude FIM's eigenvalues are in §4.9.

| Quantity | Value |
| :--- | ---: |
| `attitude_matrix` against `from_euler('ZXY', [−bearing, elevation, roll])`, 8 attitudes | 2.22e-16 |
| At roll 0, `attitude_matrix(g).T` against today's `_array_axes` (4 attitudes) | bit for bit |
| x axis after +30° roll at bearing 0 (ENU) | (0.866025, 0, −0.5): right end down |
| `rotate_elements(g, R_y(30°))` unrolled against fixed elements rolled 30°, `p·u` | 1.39e-17 m |
| R1: u_x of the target in the rolled frame | **−0.171010** (= −sin 20° sin 30°) |
| R1: cone angle asin(u); azimuth at the known 20° elevation, nominal attitude | −9.8465°; **−10.4854°** (closed form `−asin(sin ε sin φ/cos ε)`) |
| R1: azimuth with the reported roll | +0.000005° (the scan's grid) |
| R1: error in u, in Rayleigh widths (0.125) and 3 dB widths (0.11075) | 1.3681; 1.5441 |
| R1: boresight beam's gain on the rolled target | −13.3288 dB (0 dB unrolled) |
| R2 noiseless: estimate against truth; against SciPy `align_vectors` (noiseless; 200 weighted noisy draws) | 1.67e-16; 3.33e-16; 9.99e-16; (187, 1, 30) to 1e-12° after `bearing = (−yaw) mod 360` |
| R2 per-beacon CRB std on u_x, u_z (K = 100, 20 dB) | 5.0329e-04 (0.0288°) |
| R2 attitude CRB std, body rotation about x, y, z | 0.01916781°, 0.0400542°, 0.01962689° |
| R2 200 scans: body-rotation RMSE (ratio to CRB) | 0.0193° (1.007), 0.03981° (0.994), 0.02159° (1.10) |
| The same at 20 000 Gaussian draws at the CRB; range over 100 blocks of 200 | 0.9973, 1.0033, 1.0082; 0.870–1.117, 0.868–1.130, 0.877–1.147: the unweighted Wahba solve is efficient to within sampling error, and 1.10 at 200 scans is a seed fluctuation |
| R2 200 scans: bearing, elevation, roll RMSE; max error | 0.02171°, 0.01916°, 0.03967°; 0.06571°, 0.06416°, 0.10149° |
| R2 target, believed attitude | **11.8227°** off: bearing 173.5618°, elevation 15.4003° |
| R2 target, measured, estimated attitude (A36), 200 scans | mean **0.04278°**, max **0.12491°** |
| The same at 20 000 Gaussian draws: mean; block-of-200 maxima, mean and worst of 100; P(> 0.15°), P(> 0.25°) per scan | 0.0440°; 0.1209°, 0.1695°; 1.00e-04, none in 20 000 (a Rayleigh law through the mean gives 1.09e-04 and 9.74e-12; P(any of 200 scans > 0.25°) 1.95e-09) |
| R2 target, noiseless (the true array-frame direction through the estimate; reported, not scored) | mean 0.02464°, max 0.06928° (200 scans) |

**Contracts.** 006's steering vector, `y = wᴴx` and the array frame hold. What R1 and R2 add:

| Contract | Statement |
| :--- | :--- |
| Attitude | `A = attitude_matrix(geometry)`, 3 × 3, maps array-frame vectors to ENU; its columns are the array's x (right), y (boresight), z (up when level) in ENU. `A = R_z(−β) R_x(ε) R_y(φ)`, intrinsic ZXY, β the boresight bearing (clockwise, so its right-hand angle is −β), ε the elevation tilt, φ = `boresight_roll_deg` about the boresight, right-hand: positive roll puts the right end down. Built as today's axes then the roll, `x = cos φ x₀ − sin φ z₀`, `z = sin φ x₀ + cos φ z₀`; equal to SciPy `from_euler('ZXY', [−β, ε, φ])` [16]. Not aerospace Z-Y-X, whose x is forward |
| Frames | `enu_to_array_frame(g, v) = v A` (rows), 018's `array_frame_to_enu(g, v) = v Aᵀ`; `_array_axes(g) = Aᵀ` |
| Elements against frame | `rotate_elements(g, R)` returns positions `R p_n` with the attitude unchanged. `p·(Aᵀu)` with positions rotated by R in an unrolled frame equals `p₀·((A R)ᵀ u)`: rotating the elements by the roll is the same as rolling the frame (A29) |
| Attitude read-out | R1: a direction cosine u measured on the line, read at the target's true ENU elevation ε through a believed attitude: the bearing on the cone `x̂·v = u` at elevation ε in front of the array (`v·ŷ > 0`), `x̂, ŷ` the believed axes; reported from the believed boresight. R2: `v = A_believed b`, `b = (u_x, √(1 − u_x² − u_z²), u_z)`; error = the great-circle angle to the truth |
| Attitude estimate | §4.9's `estimate_attitude(geometry, directions_enu, direction_cosines, *, weights=None)`: weighted Wahba solve by SVD (singular value decomposition); refuses an attitude the array cannot observe (structurally for a line, from the measured vectors for a face). The CRB above is its FIM with the per-beacon deterministic bound `1/(2 K SNR k² Σ x_n²)` (Σ z_n² for u_z; equal on the square) |

**Output files** (additions to `spec/data-001-formats.md` through data-002's merged tables, the
next minor version):

| File | Rows | Columns |
| :--- | :--- | :--- |
| `attitude.csv` (attitude stage) | one per attitude per scan; no `reported` row when `[attitude] reported_attitude_deg` is absent (R2); on R1 the `estimated` row has `refused = 1`, `null_axis = x` and its angles empty | `scan`, `attitude` (`truth`, `nominal`, `reported`, `estimated`), `bearing_deg`, `elevation_deg`, `roll_deg` (empty when refused), `refused` (0/1), `null_axis` (empty, or `x`), `direction_cosine_x`, `direction_cosine_z` (the target's measured cosines; `z` empty on a line), `target_bearing_deg`, `target_elevation_deg`, `target_error_deg` (the **measured** target read through this attitude: A30, A32, A34, A36), `target_error_noiseless_deg` (the true array-frame direction through this attitude: the attitude's share alone) |
| `attitude.png` | figure | the believed, reported or estimated and true array axes, and the target read through each |

---

## 4. Core Decisions

### 4.1 D22 — the perturbed manifold is one `ArrayManifold`

**Choice.** One frozen dataclass in `array/manifold.py` holds every perturbation layer:

| Field | Shape | Meaning |
| :--- | :--- | :--- |
| `geometry` | 006's `ArrayGeometry` | `element_positions_m` `(n_rx, 3)`: the true positions `p + δ` in a truth manifold, the believed `p + δ̂` in an estimate |
| `wavelength_m` | float | |
| `coupling_matrix_linear` | `(n_rx, n_rx)` complex128 | Identity when ideal |
| `channel_gain_linear` | `(n_rx,)` complex128 | Ones when ideal; 015's estimated gain drops in unchanged |

Methods: `steering_vectors(u)` → `(n_rx, n_directions)`, `rx_response_linear(u)` →
`(n_paths, n_rx)`, and `ideal(geometry, wavelength_m)`. A refined manifold is
`dataclasses.replace(nominal, …)`: there is no setter and no in-place correction.

It beat applying each layer where it is used. Position error, coupling and channel response all
act on the steering vector, and every consumer (synthesis, MUSIC, the beamformers, the CRB) needs
the same composition in the same order; spread over three call sites, a coupling matrix ends up
applied twice, or not at all, in one consumer. It beat widening `geometry.py`: `ArrayGeometry`
stays 006's pure geometry, and `manifold.py` composes it with the electrical terms.
`impairments.py` (truth side) and `self_calibration.py` (estimate side) both depend on
`manifold.py`, and neither on the other. Attaching the perturbations to the array object, not
the estimator, is doatools' pattern (§1.1).

`array/impairments.py` gains `MutualCoupling` (`coefficients_linear` `(P+1,)`, `matrix(n_rx)`),
`PositionError` (`offset_m` `(n_rx, 3)`, `draw_position_error(n_rx, rms_m, rng)`), `ChannelDrift`
(`phase_rad_per_k`, `gain_db_per_k`, `channel_gain_at(temperature_offset_k)`) and
`perturb(manifold, *, position_error, coupling, channel)` → `ArrayManifold`. These are 015 D21's
explicit per-channel models, extended to the aperture.

### 4.2 D23 — calibration estimators are separate from the beamformers that use them

**Choice.** The estimators in `array/self_calibration.py` take snapshots and a prior
`ArrayManifold` and return a `ManifoldEstimate`, never weights or corrected data:

| Field | Meaning |
| :--- | :--- |
| `manifold` | The refined `ArrayManifold` |
| `parameter_names`, `fisher_information`, `crb_std` | The FIM at the estimate, and the bound it implies |
| `null_space_dim`, `condition_number`, `weakly_identifiable` | §3.5's identifiability report |
| `gauge` | What was fixed: `"reference_element"`, `"reference_channel"`, `"zero_phase_slope"`, `"anchor:<source>"` |
| `source_u` | Estimated directions of unknown sources, `(n_sources, 3)`, or `None` |
| `cost_history`, `n_iterations` | M2's convergence; one entry per scan for M3 |

Estimators: `known_direction_positions(snapshots_per_source, source_u, prior, *, snr_linear)`,
`coupling_gain_alternating(snapshots, prior, *, n_sources, n_coupling, anchors=(), gauge=…)`,
`track_channel_response(snapshot_stream, prior, transmitter_u, *, forgetting_factor)` (a
generator, one `ManifoldEstimate` per scan), and `fisher_information_*` for each model.

The beamformers in `array/beamforming.py` take a covariance and a **steering vector**, and import
none of `array/calibration.py`, `array/self_calibration.py` or `array/manifold.py`. The
`self_calibration` stage (`verify/self_calibration.py`) is the only place the two meet:
`estimate.manifold.steering_vectors(u_target)` is handed to `robust_capon_weights`. It beat an
estimator that corrects the data or returns weights itself: separated, one estimate is scored
against several beamformers, one beamformer against several estimates, and each is tested
alone. This is the same separation as 015 D21 and 013 D16. The orchestration is that stage, not a
top-level `radar_forge/calibration.py`, because only `scenario`, `pipeline`, `figures` and
`verify/` may print or write (rule R11).

The robust beamformers follow 013 D16 and return `AdaptiveWeights`, with new `method` values
`"rcb"`, `"worst_case"` and `"robust_lcmv"`:

- `robust_capon_weights(covariance, steering_vector, uncertainty_norm_sq_linear)`; diagnostics:
  λ, `â`, the equivalent loading in `diagonal_loading_w`.
- `worst_case_weights(covariance, steering_vector, uncertainty_norm_linear)`; diagnostics: γ, the
  constraint margin.
- `robust_lcmv_weights(covariance, constraint_matrix, constraint_values,
  min_white_noise_gain_db)`; diagnostics: γ, the achieved WNG.

013's INCM (interference-plus-noise covariance matrix) reconstruction is **not** duplicated; a
pipeline can hand an INCM covariance to any of the three.

### 4.3 Identifiability is checked before solving

**Choice.** Every estimator computes its FIM at the initial point, and again at the solution. A
null dimension above zero after the declared gauge raises `NonIdentifiableError(ValueError)`,
carrying the null dimension and the null vectors in parameter names (A5–A9). A weakly
identifiable problem without a declared gauge or anchor raises the same error. It beat returning
a least-norm or regularised answer, which is how a self-calibration "converges" to a dilated
array: the error is the honest output.

### 4.4 Why this slice re-points the boresight to 185°

**Choice.** 185.0°, not 006's 235.795° (the lead aircraft), from which the scenario-002
transmitter is at −100.8°, behind the array face. At 185.0° the transmitter is at −50.01° and the
default-window aircraft at +47.34° to +53.57°, both in front, and the 104° spread between them is
what M1 needs for direction diversity. The hardware and D13 are unchanged; only
`boresight_azimuth_deg` in this slice's TOMLs differs.

### 4.5 What a known direction buys, and what a reported position costs

**For the user guide.** The transmitter is surveyed to about a metre at 19.6 km, 51 µrad; an
aircraft's reported position is good to tens of metres at 5–17 km. With exact directions the LS
estimator meets the CRB (ratio 0.99); with 30 m reported-position error per axis its error is 27–47
times the CRB, and the refined steering vector's phase error at the target is 6.07° rms, worse than
not calibrating some elements at all. So the source's direction is part of the error budget, and the
high-SNR, close-range epochs, which carry the most information, are where a metre of position is the
biggest angle. Averaging many epochs lowers the ratio (2.2× at 30 epochs, in the prototype) but does
not remove it; the principled fix, a prior on the reported positions, is deferred (§4.7).

### 4.6 MPDR, not MVDR, is what self-nulls

**Choice.** Run the target-in-training case (MPDR) and report MVDR beside it, rather than MVDR
alone, which this slice's request named ("Capon (MVDR)"). Van Trees [15] separates MVDR from
MPDR (§1's Words). Mismatch costs MVDR 0.70 dB here and MPDR 29.97 dB, and a covariance over a
DataChip's cells holds the target (`verify/doa.py` trains on them). 013 A12–A13 show self-nulling
from a *pointing* error; this slice shows it from a *manifold* error with perfect pointing.

### 4.7 Deliberately not built

| Not built | Why |
| :--- | :--- |
| Shape ML from unknown sources [3], [4] | For this ULA it is not identifiable (§2.2, dilation); it is an identifiability oracle only |
| WSF weighting of M2's cost [9] | Friedlander–Weiss [1] is already within 1.00–1.28× the joint CRB in RMSE, so at most 2.1 dB in variance is left to gain. WSF is the recorded next step |
| SBL (sparse Bayesian learning) with coupling [10] | Needs no more sources but adds a hyperparameter loop; the FIM-checked alternating method meets the bound here |
| Gu & Leshem's steering-vector QCQP (quadratically constrained quadratic programme) [17] | 013 §4.6 deferred it here: it needs a convex solver beyond NumPy and SciPy, which RCB does not. Its constraint keeps the corrected steering vector away from the interferers' (*unverified*: a search listing). RCB covers the calibrated case, `ε` = 0.00206 (A14) |
| Reported-position uncertainty as a prior | §4.5. A hybrid-CRB estimator [5] is the extension |
| Direction-dependent element patterns | Every element is assumed identical; a common pattern does not affect calibration |
| A line-array attitude gauge (`fixed_axis=`) | The line refuses (D88); the null axis it reports is what a gauge would fix |
| Attitude that varies within a scan (platform motion) | The attitude is constant per scan; a moving platform is a trajectory problem |
| Planar arrays in the IQ chain | 008 D35: the planar scenes are snapshot level; R2 follows it |

### 4.8 Workstream boundary

The first PR claims, and another workstream should not plan:

```
config/scenario_016_{position_known_source,coupling_blind,online_drift}.toml
a row in docs/README.md
src/radar_forge/array/manifold.py                 (new)
src/radar_forge/array/impairments.py              (widened: coupling, position error, drift)
src/radar_forge/array/calibration.py              (widened: FIM functions, NonIdentifiableError)
src/radar_forge/array/self_calibration.py         (new, §4.9: M1-M3, estimate_attitude)
src/radar_forge/array/beamforming.py              (widened: RCB, worst case, robust LCMV)
src/radar_forge/settings/, scenario.py            ([[calibration_source]]; [impairments] aperture_gain_error_rms_db, aperture_phase_error_rms_deg)
src/radar_forge/verify/self_calibration.py        (new: the "self_calibration" stage)
tests/test_manifold.py, tests/test_impairments.py, tests/test_calibration.py,
tests/test_beamforming.py (the robust solvers); scenario criteria in the TOMLs' [verify] tables
```

`array/{geometry,doa}.py` (006), `array/beamforming.py`'s existing functions, the D16 record and
`apply_weights` (the refactor and 013), `array/pattern.py` (spec 008) and 015's pilot and IQ
estimators are consumed, never edited. `signal.py`, `dsp.py`, `coordinates.py` (geodesy),
`scenario.py` (trajectories) and the scenario-002 sites (`config/scenario_002_*.toml`) are
consumed. 001–015's tests staying green is a precondition for every commit.

The second PR claims:

```
config/scenario_016_{rolled_line,rolled_planar}.toml  (with [verify])
spec/scenario-016-self-calibration.md (deleted by this PR)
docs/README.md (this spec's row); CLAUDE.md "Where things are: maths" rows
spec/data-001-formats.md                    (§3.7's files, via data-002's merged tables)
src/radar_forge/array/geometry.py     (boresight_roll_deg, attitude_matrix, rotate_elements, roll)
the settings and scenario readers     ([receive_array] boresight_roll_deg; [attitude]; [[source]]
                                       bearing_deg, elevation_deg, converted through the truth geometry)
src/radar_forge/verify/attitude.py    (new); verify/snapshot_doa.py ([[source]] bearing keys)
src/radar_forge/figures/                    (render_attitude, in its arrays module)
scripts/regen_golden.py, tests/data/golden/fingerprints.csv   (two rows)
tests/test_geometry.py
```

Consumed, never edited: `array/self_calibration.py`'s `estimate_attitude` and `AttitudeEstimate`,
and `array/calibration.py`'s `NonIdentifiableError` (the first PR's, §4.9); `array/likelihood.py`,
`array/spectra.py` (`direction_cosine_grid`, `spectrum_peaks_2d`) and 008's planar constructors
beyond their roll (D83); 018's `array_frame_to_enu`, which inherits the roll (§4.10); `dsp.py`,
`detection.py`. 008's second PR (W1, W2) also widens `array/geometry.py`, the settings and
`figures/` (order 9 of architecture-002's Build order).

### 4.9 D88 — attitude calibration is an estimator here; a line refuses; R1 and R2 show both

**Choice.** A rolled array (D83) gets its attitude from surveyed sources through a calibration
estimator here, under D23: the first PR builds it, the second PR's attitude stage consumes it.
It is M1's orientation counterpart: M1 fits element positions to known directions, this fits one
rotation of the whole array. A line refuses (below) rather than report a partial attitude; that
beat a gauge fixing the line's unobservable angle from the mount (`fixed_axis=`, §4.7), which
would report an angle the data did not measure (inferred reason).

`estimate_attitude(geometry, directions_enu, direction_cosines, *, weights=None) ->
AttitudeEstimate`, in `array/self_calibration.py`, takes the measured direction cosines along the
axes the array spans (one for a line, two for a face), not measured vectors, because a line
measures one cosine per source and cannot form a vector.

| Argument or field | Meaning |
| :--- | :--- |
| `geometry` | the array; only its element positions are read, to find the axes it spans (centred positions, SVD, singular values above 1e-9 of the largest) |
| `directions_enu` | `(n_sources, 3)` unit vectors to the surveyed sources, ENU |
| `direction_cosines` | `(n_sources, n_axes)` measured: `u_x` for a line along x; `(u_x, u_z)` for a face in the x-z plane. A face's full vector is `(u_x, √(1 − u_x² − u_z²), u_z)`, in front of the array (the backplane resolves the mirror image) |
| `weights` | `(n_sources,)`, default ones; `w_k = 1/σ_k²` makes the solve the weighted least squares of the FIM below. The caller computes σ_k (for a face, the planar single-source bound `1/(2 K SNR k² Σ x_n²)` per axis); with equal SNR and snapshot counts the weights are equal and immaterial, which is R2's case |
| `AttitudeEstimate.attitude_matrix` | `A`, array frame to ENU, columns the array's axes in ENU: the convention of D83, so the second PR's `attitude_matrix` of the returned angles reproduces it (A26) |
| `.bearing_deg`, `.elevation_deg`, `.roll_deg` | `A` read as intrinsic ZXY by `Rotation.from_matrix(A).as_euler("ZXY")`, which returns (yaw, elevation, roll) with yaw = −bearing in (−180°, 180°]: `bearing_deg = (−yaw) mod 360` (for bearing 187° SciPy returns yaw +173°, so −yaw is −173° until wrapped). Near elevation ±90° the bearing and roll are not separable and SciPy warns; the matrix stays exact |
| `.fisher_information`, `.null_space_dim`, `.condition_number`, `.crb_std_rad` | the 3 × 3 FIM of a small body rotation δ, and what follows from it (below) |
| `.residual_rad` | the weighted rms angle between `A b_k` and the surveyed `r_k` |

**Identifiability first (§4.3's rule).** With `b_k` the source's direction in the array frame and
a small rotation δ in that frame, `b → b + b × δ`, so the measured components move by
`J_k = −O [b_k]×`, `O` the spanned axes as rows, and `F = Σ_k w_k J_kᵀJ_k`. Before any solve:

- **A line** (`O = x̂ᵀ`): the x column of every `J_k` is zero whatever `b_k` is, so `F` has the
  null vector (1, 0, 0), the rotation about the line's own axis (body x), for any sources and
  any attitude; in the ZXY sequence that is the elevation axis, not the roll. The decision needs
  no `b_k`: one spanned axis means one null rotation, and the function raises
  `NonIdentifiableError` with `null_space_dim = 1` and the null vector named `rotation_x` ("about
  the array's x axis, the line itself"), in the array frame; its ENU direction needs an attitude
  the function is not given, so it is not reported. The other two angles (the line's axis in
  ENU, which R1's 30° roll tilts) are observable.
- **A face** (`O` = x and z): `b_k` is the measured vector itself, so `F` is evaluated on the
  data, with no attitude. It is rank 3 with two non-collinear directions; with one, the null
  vector is that direction (rotation about the line of sight), and the function raises.

Eigenvalues of `F`, unit weight, R2's beacons (§3.7), noiseless, at R2's true attitude: the
face's are A27's. For illustration only (the function never forms them), the line's at
`b_k = Aᵀr_k` are [0, 0.206161, 2.456904] there, [0, 0.206214, 1.259184] at R1's (235.795°, 0°,
30°), [0, 0.082683, 2.484132] at (185°, 0°, 0°): the null stays (1, 0, 0) at every attitude
(exactly 0 over 1000 random `b` sets), and the observable pair changes.

**Solve.** Wahba's problem by SVD: `B = Σ_k w_k r_k b_kᵀ = U S Vᵀ`, `A = U diag(1, 1, det U det V)
Vᵀ`, the proper rotation maximising `Σ w_k r_k·(A b_k)`. Written out in NumPy, which beat calling
SciPy's `align_vectors(directions_enu, b, weights)`, so that `B` and its singular values are
inspectable; `align_vectors` is the test oracle.

**Size.** `estimate_attitude` and `AttitudeEstimate` are ≈ 90 lines with their docstrings; why
they make the first PR split `array/calibration.py` is §5's step 6a. `estimate_attitude` reads no
attitude field of `ArrayGeometry`, so it does not wait for the second PR's `boresight_roll_deg`.

### 4.10 D83 — attitude is one matrix, with roll, and today's frame is its roll-0 case

**Choice** (second PR). `ArrayGeometry` gains `boresight_roll_deg: float = 0.0` beside the
bearing and elevation, and every constructor (`uniform_linear_array`, `subarray`, 008's five)
passes it through. `attitude_matrix(geometry)` is the one place the three angles become a
rotation; `_array_axes` returns its transpose, so `enu_to_array_frame`, `direction_cosine`,
`offset_direction_cosine` and 018's `array_frame_to_enu` take the roll with no change of their
own. The matrix is built from today's axes and then rolled, so at roll 0 it is today's rows bit
for bit (A28) and 006's golden fingerprints do not move (A37). The sequence is intrinsic ZXY in
the repo's letters (x right, y boresight): yaw about up, then elevation about the new right axis,
then roll about the new boresight. It beat the aerospace "intrinsic Z-Y-X", whose x is forward:
in these letters it would roll about the wrong axis.

`rotate_elements(geometry, rotation)` is the other half of the same identity: it moves the element
positions inside the array frame and leaves the attitude alone, so positions model the build (a
tilted panel, a conformal face) and attitude models the mount (A29). On a rolled or tilted array,
`array_frame_to_enu(geometry, geometry.element_positions_m)` gives each element's ENU offset from
the phase centre, rows `A p_n`, `A` the attitude matrix (§3.7's Frames). Spec 021 keeps the array's
height `h` above the surface on its receive-site settings, not on `ArrayGeometry`: an element's
absolute height is `h + (A p_n)_z`, and its image phase is right with no edit to 016 or 021.

---

## 5. Build Sequence

Two PRs (§1): steps 1–9 are the first, at order 4 of architecture-002's Build order; steps 10–13
are the second, after 008 and 018. Each step's tests land with it, before the next step starts.
"Lines after" is the module's size once the step lands.

| Step | Module | What, and the tests that land with it | Lines after | Notes |
| :--- | :--- | :--- | ---: | :--- |
| 1 | `array/manifold.py` *(new)* | `ArrayManifold`, `ideal()`, `steering_vectors` via `array/geometry.py` (A1) | ≈ 150 | An ideal manifold's `steering_vectors` must equal `array/geometry.py`'s bit for bit |
| 2 | `array/impairments.py` *(widen)* | `MutualCoupling`, `PositionError`, `ChannelDrift`, `perturb()`; 015's `ChannelResponse` equivalence test (A2) first, then A3, A4 | ≈ 450 | 015's per-channel half (≈ 250) is untouched |
| 3 | `array/calibration.py` *(widen)* | `fisher_information_*`, the identifiability check, `NonIdentifiableError`; the identifiability tests (A5–A9) before any estimator | ≈ 450 | The FIM functions come first: every estimator calls them |
| 4–6 | `array/self_calibration.py` *(new)* | `known_direction_positions` (M1); `coupling_gain_alternating` (M2), gauge and anchor; `track_channel_response`, PAST (M3) | ≈ 260 | Each estimator is a page of NumPy; the M2 steps are three closed forms. In `array/calibration.py` they would take it to ≈ 710 (architecture-002's ledger), so they start in their own module |
| 6a | `array/self_calibration.py` | `estimate_attitude`, `AttitudeEstimate` (A25–A27, in `tests/test_calibration.py`, which covers both modules) | ≈ 350; `calibration.py` ≈ 450 | With M1–M3 and the attitude (≈ 90), `array/calibration.py` would reach ≈ 800, so the first PR splits it, and its claim (§4.8) holds the new module: `array/calibration.py` keeps 015's pilot estimators (≈ 250), the FIM functions (≈ 200) and `NonIdentifiableError`; `array/self_calibration.py` holds M1–M3 (≈ 260) and the attitude (≈ 90). Both stay under 500 |
| 7 | `array/beamforming.py` *(widen)* | `robust_capon_weights`, `worst_case_weights`, `robust_lcmv_weights` (A16) | ≈ 630 | ≈ 470 after 013, plus ≈ 160. `AdaptiveWeights` and `apply_weights` unchanged. R10 warns past 500 |
| 8 | `verify/self_calibration.py` *(new)* | the stage: snapshots → estimate → steering vector → weights → SINR | ≈ 450 | Registers `self_calibration` with its `[verify]` keys; synthesis uses `ArrayManifold.rx_response_linear`; `signal.py` is not edited beyond 006's widening |
| 9 | `config/scenario_016_*.toml` | the three configs with `[verify]` tables, run by `tests/test_scenarios.py` | — | `dsp.py` is called with `fast_time_axis=1`, as `pipeline.py` calls it for 006. The `[verify]` keys follow the stepper's `<quantity>_<bound>_<unit>` style (A12: `nominal_mpdr_sinr_loss_min_db`; A14: `refined_rcb_sinr_loss_mean_max_db`) |
| 10 | `array/geometry.py` *(widen)* | `boresight_roll_deg`, `attitude_matrix`, `_array_axes` on it (A28), `rotate_elements` (A29) | ≈ 523 | ≈ 460 after 008, + ≈ 15 (018), + ≈ 48 here (attitude ≈ 30, rotate ≈ 12, constructors ≈ 6); ≈ 555 once 008's second PR adds its ≈ 32. Past 500 (R10 warns), under 800 |
| 11 | `settings/`, `scenario.py` | `[receive_array] boresight_roll_deg`; `[attitude]`; the `[[source]]` bearings | + ≈ 40, + ≈ 35, together with 008's second PR | `boresight_roll_deg`, `[attitude]` and the source bearings here; `synthesis`, its refusal and `[wideband]` there (75 lines for both in architecture-002's size-ledger row for `settings/` and `scenario.py`). The lines land on architecture-002's `refactor(scenario)` split: `settings/` and `scenario.py` are ≈ 900 and ≈ 915 in that row without it |
| 12 | `verify/attitude.py` *(new)* | R1, R2 (A30–A36) | ≈ 320 | R1 on 006's chip peak cell; R2 on 008's batches; `estimate_attitude`; the read-outs of §3.7 |
| 12b | `verify/snapshot_doa.py`, `figures/` *(widen)* | the `[[source]]` bearing keys; `render_attitude` | + ≈ 15 est., + ≈ 35 | |
| 13 | `config/scenario_016_rolled_*.toml` | the two configs with `[verify]`; golden rows; data-001; docs | — | The fast suite runs **one** scan of R1 (a 256 × 1000 × 16 cube, as `regen_golden.FAST_SCANS` runs one scan of each 006 config) and **one** of R2 (four batches, a 2-D search and a Nelder–Mead each), as 022 does: A38 |

---

## 6. Acceptance Criteria

A1–A27 are encoded in `tests/test_manifold.py`, `tests/test_calibration.py` (self-calibration),
`tests/test_beamforming.py` (robust solvers) and the `[verify]` tables of
`config/scenario_016_*.toml`, checked by the `self_calibration` stage and run by
`tests/test_scenarios.py`. Seeds are fixed. SINR bounds are on the closed-form model covariance.
Monte-Carlo tolerances are set from the prototype's measured values, with the margin stated. M1
writes scan 0 only, so its 300 perturbation draws (A10–A17) are a seeded loop in the stage
(`[verify] n_perturbation_draws = 300`); A13 bounds their mean (standard error ≈ 0.04 dB), not one
draw (5th percentile 1.41 dB).
A28–A38 are the second PR's, their end-to-end items in the `[verify]` tables of
`config/scenario_016_rolled_*.toml`, checked by the `attitude` stage. R2's Monte Carlo items run 200
scans in the slow suite (`slow`); the prototype drew its noise in its own order, so the stage
reproduces the statistics, not the bits, and each bound sits outside the measured value's 99 %
interval (an RMSE over 200 scans has a relative standard error of about 5 %) and is checked against
20 000 Gaussian draws at the CRB.

| # | Criterion | Bound | Why this tolerance | Applies to |
| :--- | :--- | :--- | :--- | :--- |
| A1 | Ideal `ArrayManifold.steering_vectors` equals 006's `steering_vectors` | bit-identical | The same function, composed with identities | unit |
| A2 | `channel_gain_linear = g` in the manifold equals 015's `apply_channel_response` with zero delay | `rtol = 1e-12` | Narrowband gain commutes with synthesis | unit |
| A3 | Coupling matrix is symmetric and banded | `C == Cᵀ` exactly; zero beyond `P` | Reciprocity (§2.1) | unit |
| A4 | Middle subarray (rows `P … N−1−P`) of `C·a(u)` equals `β(u)·a(u)` with `β = c_0 + 2Σ c_p cos(pπu_x)` | `rtol = 1e-12` | Exact for a banded symmetric Toeplitz ULA [7] | unit |
| A5 | **Identifiability, dilation.** Self-localisation, 3 unknown directions, reference element + reference direction | raises; `null_space_dim == 1`; null vector `δx ∝ x_n` to 1e-6 | §2.2; nulls ≤ 1e-14 against a smallest true value of 2.9e-4 | unit |
| A6 | One known direction only, in-plane positions | raises; `null_space_dim == 15` | §2.2 | unit |
| A7 | M2 with one unknown source | raises; `null_space_dim == 4` | §2.2 | unit |
| A8 | Gain/phase only, 3 unknown sources, no gauge | raises (`null_space_dim == 1`); with `gauge = "zero_phase_slope"` succeeds and reports it | §2.2 | unit |
| A9 | M2 blind with coupling and no gauge | raises as weakly identifiable (`σ_min/σ_max` = 1.3e-5 < 1e-4); M1's 1.4e-4 does not raise | §3.5 rule | unit |
| A10 | **M1 at the CRB.** LS position RMSE per axis, 300 trials, exact directions | ≤ 1.25 × √CRB (measured 0.99) | ML is efficient at this SNR; 300 × 15 elements gives under 3 % sampling error | M1 |
| A11 | M1 with 30 m reported-position error | RMSE ≥ 10 × √CRB (measured 27–47) | Documents §4.5: the source, not the SNR, limits it | M1 |
| A12 | **Baseline failing.** Nominal MPDR mean loss; nominal RCB (`ε` = 7.565) mean loss | ≥ 25 dB (29.97); ≥ 15 dB (19.76) | 5th percentiles 27.08 and 14.70 dB. The RCB half holds for `ε` = 7.565, the owner's choice (§3.4) | M1 |
| A13 | Refined MPDR mean loss | ≥ 1.5 dB (2.51) | Calibration alone is not enough | M1 |
| A14 | **Current.** RCB on the refined manifold | mean ≤ 1.0 dB (0.69); max ≤ 2.5 dB (1.90) | 300 draws | M1 |
| A15 | MVDR, target-free, refined | mean ≤ 0.01 dB (0.00) | CRB-level residual | M1 |
| A16 | `worst_case_weights` against an independent solve of [12]'s problem for the same `ε` (SciPy `minimize`, SLSQP, in the test) | `|cos| ≥ 1 − 1e-6` | `worst_case_weights` reuses RCB's root (§3.5), so the oracle must not: A16 checks the KKT reduction. A review's SLSQP solve (2026-12-10) gave \|cos\| = 1.00000000, loading 48.0595 against RCB's 48.0594 | unit |
| A17 | Robust LCMV (WNG ≥ 6.02 dB) refined; nominal | max ≤ 4.0 dB (3.34; 3.35–3.68 over 20 blocks of 300); mean ≥ 6 dB (8.63) | 300 draws | M1 |
| A18 | **Baseline bias.** Nominal MUSIC on the pair, mean over 100 trials | ≥ 20 × √CRB on the 20°/26° pair (28.1, 21.2), although < a tenth of the 3 dB width | The beamwidth criterion is too weak to see the bias; the CRB is not. The bias is this seed's gain and phase draw's (coupling alone gives 16.3 and 22.9 × √CRB), so the stage reproduces the prototype's draw bit for bit | M2 |
| A19 | **Current.** Anchored alternating estimator, 100 trials | mean bias < a tenth of the 3 dB width (0.63486°; measured ≤ 0.0047°); RMSE ≤ 1.25 × √CRB (1.00–1.11) | Not ML, so efficiency is measured, not assumed | M2, `slow` |
| A20 | Coupling recovered | RMSE ≤ 1.5 × √CRB (1.11, 1.28); every trial `|ĉ_p − c_p|` ≤ 0.02 (max 0.0102) | ≈2× the largest observed error | M2, `slow` |
| A21 | Blind M2, asymptotic covariance | common `u` shift within 2e-4 of the true phase slope ÷ π (−0.00081); pair separation within 0.02° of 6° (0.008°) | The gauge moves every source together and nothing else | M2 |
| A22 | PAST channel-phase error, scans 10–119 | ≤ 0.4° rms (max 0.226°; 0.23–0.34° over 24 seeds) | 100-snapshot memory against 0.121° drift per scan | M3 |
| A23 | **Baseline failing.** Frozen-calibration MPDR at the last scan | ≥ 20 dB (27.80) | The drift is deterministic per seed | M3 |
| A24 | **Current.** Tracked MPDR and tracked RCB, every scan 10–119 | ≤ 0.5 dB (0.42); ≤ 0.3 dB (0.24) | Margins about 20 % | M3 |
| A25 | `estimate_attitude` equals SciPy `align_vectors(directions_enu, b, weights)` on noisy face measurements (§4.9) | ≤ 1e-12 on the matrix (9.99e-16 over 200 weighted noisy draws; 3.33e-16 noiseless) | the same proper-rotation optimum | unit |
| A26 | Noiseless face, R2's beacons and true attitude (187°, 1°, 30°): recovered, the bearing compared after `(−yaw) mod 360` | ≤ 1e-12° on each angle; ≤ 1e-15 on the matrix (1.67e-16; (187, 1, 30) to 1e-12°) | Wahba is exact on exact vectors | unit |
| A27 | **Identifiability.** The 16-element line raises `NonIdentifiableError`, `null_space_dim == 1`, null vector (1, 0, 0), for any directions and cosines given (it is structural: no `b_k` is formed); the face with `beacon-1` alone (its noiseless measured cosines at R2's true attitude) raises with the null vector equal to that beacon's array-frame direction and FIM eigenvalues [0, 0.719123, 1]; the face with all three does not raise, eigenvalues [0.495646, 2.39485, 2.504354] | null exact; eigenvalues rtol 1e-6 | §2.2's attitude row | unit |
| A28 | `attitude_matrix` equals SciPy `from_euler('ZXY', [−β, ε, φ])`; at roll 0 its transpose equals today's `_array_axes` bit for bit; +30° roll at bearing 0 puts x at (0.866025, 0, −0.5) | ≤ 1e-15 (2.22e-16); exact; 1e-12 | three products of rotations | `test_geometry.py` |
| A29 | `rotate_elements(g, R_y(φ))` in the unrolled frame gives the phases of `g` rolled by φ | ≤ 1e-15 m on `p·u` (1.39e-17 m) | one rotation and its transpose | `test_geometry.py` |
| A30 | **R1 baseline**: the line's u against the nominal prediction; azimuth at the known elevation | \|u − 0\| ≥ 0.15 (0.171010); \|az\| ≥ 10° (10.4854°) | 63.83 dB: the CRB on u is below 1e-4 | R1 `nominal_direction_cosine_error_min = 0.15`, `nominal_azimuth_error_min_deg = 10.0` |
| A31 | **R1 refusal**: `estimate_attitude` on the line (the stage passes the target's surveyed direction and its measured u) raises `NonIdentifiableError`, `null_space_dim` 1, null rotation (1, 0, 0) in the array frame | exact (the null is structural) | §4.9; the unit half is A27 | R1 `line_attitude_refused = true` |
| A32 | **R1 current**: with the reported roll the target's azimuth error | ≤ 0.01° (5e-6°, grid) | the u CRB at 63.83 dB is far below | R1 `reported_azimuth_error_max_deg = 0.01` |
| A33 | R1: boresight beam's gain on the rolled target | −13.3288 ± 0.001 dB (−13.3288) | the Dirichlet factor at u = −0.171010 | R1 `boresight_gain_db = [-13.3298, -13.3278]` |
| A34 | **R2 baseline**: target through the believed attitude | ≥ 10° (11.8227°) | deterministic | R2 `nominal_target_error_min_deg = 10.0` |
| A35 | **R2 current**: `estimate_attitude` from three beacons, 200 scans: body-rotation RMSE per axis over the CRB | ≤ 1.5 (1.007, 0.994, 1.10) | efficient to within sampling error: 0.9973, 1.0033, 1.0082 at 20 000 draws, 0.868–1.147 over 100 blocks of 200 | R2 `attitude_rmse_crb_max = 1.5`, `slow` |
| A36 | **R2 current**: the **measured** target (its own 100 snapshots at 20 dB, the same 2-D search) read through the estimated attitude: mean over 200 scans; every scan | mean ≤ 0.08°; max ≤ 0.25° (mean 0.04278°, max 0.12491°; 20 000 draws: mean 0.0440°, worst block-of-200 maximum 0.1695°, none above 0.25°) | the target's own noise alone (0.0288° per axis, a Rayleigh mean of 0.0361°) is most of the error; a Rayleigh law through the mean puts P(any of 200 > 0.25°) at 1.95e-09, while 0.15° would fail about 2 % of seeds | R2 `estimated_target_error_mean_max_deg = 0.08`, `estimated_target_error_max_deg = 0.25`, `slow` |
| A37 | 006's configs pass their `[verify]` tables and golden fingerprints unchanged at roll 0 | as stated | D83 | `test_scenarios.py` |
| A38 | Cost: the fast suite's runs of R1 and R2, one scan each, together | ≤ 4.5 s (prototype, one scan: R1 1.00–1.94 s, R2 0.20–0.47 s, two runs on a loaded machine: about 2.4 s at worst before the stage's CFAR (constant false-alarm rate detection), chip, CSVs and figures) | a share of the fast suite's budget: 6 s with 008's W1 and W2 (≤ 1.5 s), split by the prototypes' worst cases, 2.4 s and 0.8 s (022 A19 takes 10 s for its own) | `test_scenarios.py` |

Asserted to fail: the baselines A12, A17 (nominal), A18, A23, A30, A34; the limits A11 and A13; the
refusals A5–A9, A27, A31, the honest output (§4.3). Asserted to succeed: A10, A14–A16, A17
(refined), A19–A22, A24, A32, A35, A36, and the other halves of A8, A9 and A27.

---

## References

.. [1] B. Friedlander and A. J. Weiss, "Direction finding in the presence of mutual coupling,"
       *IEEE Trans. Antennas Propag.*, 39(3), pp. 273–284, 1991. doi:10.1109/8.76322.
       Cited at paper level: the paper was not opened.
.. [2] A. J. Weiss and B. Friedlander, "Eigenstructure methods for direction finding with sensor
       gain and phase uncertainties," *Circuits, Systems, and Signal Processing*, 9,
       pp. 271–300, 1990. doi:10.1007/BF01201215.
.. [3] Y. Rockah and P. M. Schultheiss, "Array shape calibration using sources in unknown
       locations — Part I: Far-field sources," *IEEE Trans. Acoust., Speech, Signal Process.*,
       35, pp. 286–299, 1987.
.. [4] A. J. Weiss and B. Friedlander, "Array shape calibration using sources in unknown
       locations — a maximum likelihood approach," *IEEE Trans. Acoust., Speech, Signal
       Process.*, 37(12), pp. 1958–1966, 1989.
.. [5] S. Wan, J. Tang, W. Zhu and N. Zhang, "Identifiability analysis for array shape
       self-calibration based on hybrid Cramér–Rao bound," *IEEE Signal Process. Lett.*, 21(4),
       pp. 473–477, 2014. doi:10.1109/LSP.2014.2306326.
.. [6] B. C. Ng and C. M. S. See, "Sensor-array calibration using a maximum-likelihood approach,"
       *IEEE Trans. Antennas Propag.*, 44(6), pp. 827–835, 1996.
.. [7] Z. Ye, J. Dai, X. Xu and X. Wu, "DOA estimation for uniform linear array with mutual
       coupling," *IEEE Trans. Aerosp. Electron. Syst.*, 45(1), pp. 280–288, 2009.
.. [8] B. Yang, "Projection approximation subspace tracking," *IEEE Trans. Signal Process.*,
       43(1), pp. 95–107, 1995.
.. [9] M. Viberg and B. Ottersten, "Sensor array processing based on subspace fitting,"
        *IEEE Trans. Signal Process.*, 39(5), pp. 1110–1121, 1991.
.. [10] J. Dai, N. Hu, W. Xu and C. Chang, "Sparse Bayesian learning for DOA estimation with
        mutual coupling," *Sensors*, 15(10), pp. 26267–26280, 2015. doi:10.3390/s151026267.
.. [11] J. Li, P. Stoica and Z. Wang, "On robust Capon beamforming and diagonal loading,"
        *IEEE Trans. Signal Process.*, 51(7), pp. 1702–1715, 2003.
.. [12] S. A. Vorobyov, A. B. Gershman and Z.-Q. Luo, "Robust adaptive beamforming using
        worst-case performance optimization: a solution to the signal mismatch problem,"
        *IEEE Trans. Signal Process.*, 51(2), pp. 313–324, 2003.
.. [13] O. L. Frost III, "An algorithm for linearly constrained adaptive array processing,"
        *Proc. IEEE*, 60(8), pp. 926–935, 1972.
.. [14] H. Cox, R. M. Zeskind and M. M. Owen, "Robust adaptive beamforming," *IEEE Trans.
        Acoust., Speech, Signal Process.*, 35(10), pp. 1365–1376, 1987.
        doi:10.1109/TASSP.1987.1165054.
.. [15] H. L. Van Trees, *Optimum Array Processing* (Detection, Estimation, and Modulation
        Theory, Part IV), Wiley, 2002.
.. [16] SciPy, `scipy.spatial.transform.Rotation`: `from_euler`, `as_euler`, `align_vectors`
        (Wahba's problem, Kabsch), documentation v1.18.0 and v1.18.1 (BSD-3-Clause); the
        prototypes ran on SciPy 1.17.1. `align_vectors` cites Markley (1993) for the solution;
        that paper was not opened.
.. [17] Y. Gu and A. Leshem, "Robust adaptive beamforming based on interference covariance
        matrix reconstruction and steering vector estimation," *IEEE Trans. Signal Process.*,
        60(7), pp. 3881–3885, 2012. From a search listing; the paper was not opened.
.. [18] MathWorks, Phased Array System Toolbox, `pilotcalib` documentation page, opened.
