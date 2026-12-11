# Scenario 014 — Airborne ground-clutter ridge: space-time adaptive processing

## Read this first

A radar on a moving **platform** (an aircraft or aerostat) must find a slow car among ground echoes
(**clutter**). The platform's motion gives the ground in each direction its own Doppler shift, and a
slow car's shift falls among those of the ground in its beam. The **baseline** forms one beam, then
filters Doppler: the filter that removes that ground removes the car. In angle against Doppler,
clutter is one line, the **clutter ridge** (slope β: the platform's travel per pulse in half element
spacings), and the car sits just off it. Space-time adaptive processing (**STAP**), the **current**
method, weights channels and pulses to null the ridge and spare the car. A cube of M pulses × range
bins × N channels holds noise, a car and clutter (Ward's standard model, or files); a range bin's NM
samples are its **snapshot**. The **optimum**, an oracle, weights it by R⁻¹v, v a unit car's
snapshot (**steering vector**) and R the clutter-plus-noise **covariance**. SMI (sample matrix
inversion) and the other methods estimate R from K nearby **training bins**. **SINR loss** (signal
to interference plus noise) is output SINR over the noise-only matched filter's; 0 dB is best.
- **R1**, the control: the public dataset RASPNet's static radar, no ridge; baseline fine at 1 m/s.
- **R2**, Ward's ridge, a car closing at 0.41 m/s: output SINR 17.67 dB optimum, −37.82 dB baseline;
  detection probability 0.9 at false-alarm probability 10⁻⁶ needs 13.183 dB, noise known (A12).
- **R3**, a range-dependent ridge (beam 60° off the flight path): training on neighbouring ranges
  loses 9.43 dB (linear mean) against the cell's optimum, angle–Doppler compensation 1.97 dB (A15).
- **R4**: RASPNet's clutter files through the same chain, skipped without them; no SINR bound (A18).
- **R5**, the parameters of MCARM, a published airborne radar, on 16 channels: optimum 16.78 dB,
  baseline −41.40 dB at 4.0 m/s (A21); SMI wants K = 2NM = 4096 training bins; a burst has 630.
- **Build**, one pull request on architecture-002's packages, 007's covariance functions and
  `clutter.py`, 008's `array/spectra.py`, 013's weights and training set, in order: Ward's clutter;
  snapshot; SINR loss, optimum; SMI; reduced, prior-based, sparse; compensations; stage; loader.
- **Edges:** no `[platform]` table keeps today's behaviour (§5); without RASPNet's files R4's test
  skips (D19); unloaded SMI with K < NM is refused (A22).

## 1. Status & Purpose

**Status: specified, not implemented; one pull request (PR), in architecture-002's build order 3.**
The first scenario that adapts in space *and* time. It depends on architecture-002's package
refactor (`array/`, `adaptive/`, `settings/`); on scenario 013's D16 weight record
`AdaptiveWeights` and its `training_snapshots`, in `array/beamforming.py`; on spec 007's
`adaptive/covariance.py` (sample covariance, dominant subspace, projector) and the new flat
`clutter.py` it creates, to which this scenario adds Ward's clutter patches; and on spec 008's
split of `doa.py`, which puts `iaa_spectrum` in `array/spectra.py`.

**Words**, each used in this one sense below:

- **Platform**: the aircraft or aerostat carrying the radar; its speed `v_p` along the array axis
  makes the ridge. RASPNet's is static (R1, R4); R2, R3 add motion (§3.2); MCARM's flies at 100 m/s.
- **Channels** N (`n_rx`) and **pulses** M (`n_pulses`), Ward's letters [2] (the user guide's N
  counts pulses). A **burst**: one coherent processing interval (CPI) of M pulses.
- **Space-time snapshot** x: one range bin's M × N samples flattened to a vector of length NM
  (D17). **DOF** (degrees of freedom): the length of the vector a filter adapts; full DOF is NM.
  **CUT**: the cell (range bin) under test; its K **training** bins (neighbours less **guard**
  cells) estimate the covariance.
- θ_s: normalised spatial frequency `(d/λ)·cos el·sin az`; ω: normalised Doppler `f_d·T_r`, cycles
  per pulse, T_r the pulse repetition interval (PRI), 1/PRF (pulse repetition frequency). **β** =
  `2 v_p T_r / d`, the ridge's slope (not the guide's bistatic angle: this scenario is monostatic).
- **Clutter ridge**: the line ω = β θ_s of a side-looking array's clutter; for β > 1 it wraps
  (aliases) in Doppler. **CNR**: clutter-to-noise ratio per element per pulse. **ICM**: intrinsic
  clutter motion (wind in vegetation), which widens the ridge.
- **SMI** (sample matrix inversion): the optimum's `w = R⁻¹v` with R estimated from K training
  snapshots; **RMB** (Reed–Mallett–Brennan): its mean loss, −3 dB at K ≈ 2NM. **Diagonal loading**
  δ (`diagonal_loading_w`): power added to the sample covariance's diagonal before inversion, so too
  few snapshots still invert ("10 dB-loaded": δ = 10σ², inferred from use); unloaded SMI with
  K < NM is refused. **Brennan's rule**: the clutter's rank is about N + β(M−1).
- Reduced-dimension STAP adapts in a space fixed before the data: **JDL** (joint-domain localised,
  3 × 3 angle–Doppler beams), **EFA** (extended factored, a few Doppler bins); reduced-rank, in
  one found from the data: **PC** (principal components, the eigencanceler), **MWF** (multistage
  Wiener filter). **KA** (knowledge-aided): a prior covariance from the platform's speed and
  geometry, blended in. **SR** (sparse recovery): the covariance rebuilt from an **IAA**
  (iterative adaptive approach) angle–Doppler spectrum of a few snapshots. **DW** (Doppler
  warping), **ADC** (angle–Doppler compensation): shift each training bin's clutter onto the CUT's.
- **MDV** (minimum detectable velocity): the slowest radial speed with optimum SINR loss above
  −5 dB; **UDSF** (usable Doppler-space fraction): the share of the Doppler axis above it.
- **Pd**, **Pfa**: probabilities of detection and false alarm; **CFAR**: the constant-false-alarm-
  rate threshold detection uses. **Baseline**: a textbook shortcut, expected to miss by a stated
  amount: Doppler-only processing in A12, A13 and A21; SMI, the classical STAP the reduced forms
  must beat, in A8, A9.
- **RASPNet** [1]: a public dataset of airborne clutter simulated by RFView (a site-specific radar
  simulator) for one static X-band radar. **MCARM** [24, 25], Multichannel Airborne Radar
  Measurements: an L-band moving radar programme whose published parameters (not data) R5 uses.

Why this slice: only space separates target from clutter (§6's numbers). It ties a public
benchmark to analytic truth: RASPNet's radar as tabulated, Ward's model [2] on it, RASPNet's files
through the same chain, and the MCARM radar RASPNet's authors validate RFView against [1, §2.4,
App. B], a ridge from a published radar, not from motion this spec adds. Brennan's rule [2, 15],
the RMB loss [4] and the optimum SINR loss are exact, so tests check against theory.

### 1.1 Upstream inspiration

In the last column, *oracle* marks the exact answer methods are measured against.

| Upstream | What it is | What radar-forge takes | Licence | Baseline or current |
| :--- | :--- | :--- | :--- | :--- |
| Ward 1994, TR-1015 [2] | The standard STAP tutorial report: clutter-patch model, ridge, β, Brennan's rule, SINR loss, the reduced-dimension taxonomy | The clutter-patch model, the notation, the stacking order (D17) and the optimum/SINR-loss definitions | report, written from equations | oracle |
| Brennan & Reed 1973 [3] | Theory of the adaptive radar: the optimum space-time filter `w ∝ R⁻¹v` | the existing `mvdr_weights` on the clairvoyant (true) covariance (any scale gives the same SINR) | paper, written from equations | oracle |
| Reed, Mallett & Brennan 1974 [4] | Sample-matrix-inversion convergence: the loss is Beta-distributed, mean `(K+2−NM)/(K+1)` | SMI as `mvdr_weights` on `sample_covariance` (no `smi_*` wrapper); `rmb_expected_loss_linear`; the RMB test | paper, written from equations | baseline (A8, A9) |
| Brennan & Staudaher 1992 [15]; Goodman & Stiles 2007 [16] | Brennan's rule for the clutter rank; its generalisation to arbitrary arrays as an aperture-bandwidth product | `brennan_rank`; the rank test, and the non-integer β caveat | paper, written from equations | oracle (rank) |
| Klemm [5]; Guerci [6]; Melvin [7] | The textbooks and the tutorial review of STAP | derivation notes, the taxonomy in §4.4; Ward and Melvin suffice, Klemm and Guerci are further reading | books, written from equations | reference |
| Wang & Cai 1994, JDL [8] | Joint-domain localised processing: adapt over a few angle × Doppler beams around the look cell | `jdl_weights` | paper, written from equations | current (reduced-dimension) |
| DiPietro 1992 [9] | Factored and extended-factored post-Doppler STAP | `extended_factored_weights` (EFA) | paper, written from equations | current (reduced-dimension) |
| Haimovich 1996 [10] | The eigencanceler: project out the dominant clutter eigenvectors | `principal_components_weights`, built on `adaptive/covariance.py`'s `dominant_subspace` and `orthogonal_projector` (spec 007) | paper, written from equations | current (reduced-rank) |
| Goldstein, Reed & Scharf 1998 [11]; Honig & Xiao 2001 [12] | The multistage Wiener filter, and its Krylov-subspace form | `multistage_wiener_weights` | paper, written from equations | current (reduced-rank) |
| Guerci & Baranoski 2006 [13]; Stoica, Li, Zhu & Guerci 2008 [14] | Knowledge-aided STAP: a prior covariance from terrain and platform data, blended with the sample covariance | `knowledge_aided_covariance`, with the blend α set by the caller, not chosen from the data as in [14] (§3.5) | paper, written from equations | current |
| Sun, Zhang, Li, Meng & Wang 2010 [26]; Sun, Meng, Wang & Wang 2011 [17]; Yardibi et al. 2010 (IAA) [18]; Li, Zhu, Stoica & Rangaswamy 2010 [27] | Sparse-recovery STAP: estimate the angle–Doppler clutter spectrum, then rebuild the covariance; [26] does it by joint sparse recovery over several training snapshots, [17] from the test cell alone; [27] images angle–Doppler with IAA (*unverified*: title and a search snippet only) | `sparse_recovery_covariance`, with IAA's multi-snapshot form [18] as the spectrum estimator, using `array/spectra.py`'s `iaa_spectrum` (scenario 006; spec 008 splits `doa.py`) | paper, written from equations | current |
| Borsari 1998 [19]; Himed, Zhang & Hajjari 2002 [20] | Doppler warping and angle–Doppler compensation for range-dependent clutter | `doppler_warp`, `angle_doppler_compensation` (R3) | paper, written from equations | current (compensation) |
| Billingsley 2002 [21] | Land-clutter measurements; the exponential intrinsic-clutter-motion spectrum | the optional ICM taper in the flat `clutter.py` | book, written from equations | current (clutter realism) |
| Babu, Torres & Melvin 1996 [24]; Himed 1999 [25] | MCARM: an L-band multichannel airborne measurement programme, and the report that analyses STAP on its data | R5's radar parameters, as tabulated in RASPNet App. B Table 2 [1], which cites both | papers/report, written from the published parameters; no MCARM data used | reference radar (parameters only) |
| **RASPNet** [1] (data on SDMS, the Sensor Data Management System named in [1]) | A benchmark **dataset**: 100 CONUS (contiguous US) scenarios × 10 000 RFView clutter realisations, over 16 TB, CC BY 4.0 | The radar parameters (§3.1); the optional loader (D19); R4 | dataset CC BY 4.0; example code (`shyamven/RASPNet`) has no LICENSE file, so it is never vendored | benchmark data |
| Venkatasubramanian et al. 2022, 2024 [22, 23] | The RASPNet authors' data-driven localisation after adaptive detection (a regression CNN, convolutional neural network, on NAMF heatmaps: the normalised adaptive matched filter's output) | A learned comparison, behind the `ml` extra only | paper, written from equations | current (learned), optional |

---

## 2. Overview & Geometry

RASPNet's radar (§3.1), from the side:

```
                          v_p  -->   (platform velocity; R1: zero)
                 [ 48 x 5 element array, 16 subarray channels ]
                  \            h = 1000 m
                   \ depression 2.862 deg at 20 km ground range
                                         \_____________ clutter ring at the cell under test ________
        ground  ......:::::::::::[ mainlobe footprint ]:::::::::::......
                                    ^ slow car, inside the mainlobe clutter Doppler
```

**The ridge.** For a side-looking array (velocity along the array axis), a ground patch at
azimuth `az` and elevation `el` has normalised spatial frequency `θ_s = (d/λ)·cos el·sin az` and
normalised Doppler `ω = f_d·T_r = β·θ_s`. Its Doppler is `f_d = 2·v_p·cos(cone)/λ`, cone the angle
from the velocity to the patch, `cos(cone) = cos el·sin az`, and `β = 2 v_p T_r / d` (Ward [2]).
So the clutter lies on a line of slope β through the origin of the (θ_s, ω) plane.

```
      omega (normalised Doppler)                  omega
       +0.5 |            /                        +0.5 |       /      /
            |          /                               |     /      /
            |        /      beta = 1                   |   /      /      beta = 1.3: the line
          0 |------x-------  ridge from corner         0 |-x-----/----   leaves the square at
            |    /           to corner: fills          | /     /        |theta| = 0.3846 and
            |  /             Doppler exactly once      |/    /          re-enters from the other
       -0.5 |/____________ theta_s                -0.5 |___/________     side: ALIASED clutter
          -0.5          +0.5                          -0.5         +0.5
```

**β > 1 aliases the ridge in Doppler**, and that is the teaching point of R2's second case: some
Doppler bins then hold clutter from two directions at once, and the integer-β sharp eigenvalue
cutoff of Brennan's rule becomes a gradual roll-off (§6 A3).

**A non-side-looking array bends the ridge into a curve whose position depends on elevation, and
so on range** (R3): neighbouring range bins then have a different covariance from the CUT.

The chain, end to end:

```
  config/scenario_014_stap_*.toml                 (R4: $RASPNET_DIR/CLUTTER/num{i}_.../real{j}.mat)
              |                                                     |
              v                                                     v
  clutter.py        ward_clutter_patches -> ward_clutter_covariance   raspnet.py        NEW
   (flat; 007)       (exposes per-patch theta_s, omega, CNR)          load_raspnet_clutter
              v                                                     |
  clutter.py        compound_gaussian_clutter(texture=None), 007,     |  (L, Lambda, G) -> cube
              |     of R's clutter part, per range bin                |
              |  + thermal_noise + injected targets                   |
              |    (array/geometry.py steering_vectors)               |
              v                                                     v
        data_rfst  (n_pulses, n_range_bins, n_rx)  complex128   <-- the SAME array either way
              v
  array/stap.py   space_time_snapshot (D17)  ->  training_snapshots (013, array/beamforming.py)
              |   adaptive/covariance.py sample_covariance (007) / knowledge_aided / sparse_recovery
              v
     weights: optimum | smi (mvdr_weights) | jdl | efa | pc | mwf   (D16: returned, applied explicitly)
              v
  array/beamforming.py apply_weights per Doppler bin -> data_stap_rv (n_doppler_bins, n_range_bins)
              v
  detection.py       cfar_detect_2d   (UNCHANGED)
              v
  verify/stap.py     stage "stap"  ->  stap.csv, stap_eigenvalues.csv, stap.png      NEW
```

---

## 3. Parameter Matrix

### 3.1 The radar — RASPNet Table 4, as published

RASPNet's radar stands still, as R1 and R4 keep it; R2 and R3 fly it at §3.2's speeds. Every row
is from its "Complete list of radar platform parameters" [1, App. G.1, Table 4], checked identical
in arXiv v1 (as Table 5), v2 and v3; CNR from its signal model [1, App. C.2].

| Parameter | Value | Name in the TOML |
| :--- | :--- | :--- |
| Carrier | 10 GHz → λ = **0.029979 m** | `carrier_frequency_hz` |
| Bandwidth | 5 MHz → c/2B = **29.9792 m** (the paper rounds to 30 m) | `bandwidth_hz` |
| PRF | 1100 Hz → burst **58.182 ms** at 64 pulses | `prf_hz` |
| Platform altitude | 1000 m | `platform_altitude_m` |
| Platform speed | **R2: 8.25 or 10.725 m/s; R3: 8.25 m/s (§3.2). R1, R4: 0**, as Table 4 gives none: "the radar was assumed as static" [1, §2.1] | `platform_speed_mps` |
| Antenna | 48 × 5 elements, spacing 0.015 m = **0.50035 λ** | `n_elements_horizontal`, `element_spacing_wavelengths = 0.500346` (0.015 m to 1 part in 10⁶) |
| Receive channels L | 16 × 1: subarrays of **3 × 5** elements; phase-center spacing 0.045 m = **1.5010 λ** | `n_rx`, `subarray_width_elements` |
| Pulses Λ | 64 | `n_pulses` |
| Range bins G | 1134 over a 20 372 m swath (17.9647 m per bin) | `n_range_bins` |
| Pointing | spotlight, aimed 20 km SW (depression 2.862° at 20 km) | `boresight_azimuth_deg = 225` |
| CNR | 20 dB, fixed | `cnr_db` |
| Unambiguous range c/2PRF | 136.269 km — no range ambiguity in R1–R4 (R5's aim point is second-time-around, §3.4.1) | |
| Unambiguous velocity ±λ·PRF/4 | ±8.2443 m/s | |
| Doppler resolution PRF/Λ | 17.1875 Hz = 0.2576 m/s | |

Today's keys: `carrier_frequency_hz`, `bandwidth_hz`, `prf_hz`, `n_pulses` (`[[burst]]`); `n_rx`,
`element_spacing_wavelengths`, `boresight_azimuth_deg` (`[receive_array]`). The rest are new.

Two consequences shape the variants:

- **The subarray channels are spaced 1.5 λ.** Their spatial frequency spans ±1.5010 cycles per
  channel, so channel steering vectors have grating lobes, damped only by the 3-element subarray
  pattern: spatial aliasing, the twin of β > 1 in Doppler. Brennan's rule assumes λ/2 spacing, so
  the rank test runs on element-level channels (R2), not on RASPNet's subarrays.
- **NM = 16 × 64 = 1024 adaptive DOF, so RMB wants K = 2NM = 2048 training snapshots, but the
  swath has G = 1134 range bins** (2NM/G = 1.806): full-DOF SMI cannot be trained from one burst.
  The paper trains instead on i.i.d. (independent, identically distributed) *realisations* of the
  same bin [1, App. C.2], possible only in simulation; hence reduced-dimension STAP is the
  operational default here.

### 3.2 The platform's speed in R2 and R3, set from β

R2 and R3 set the speed from β, `v_p = β·d·PRF/2` (d = 0.015 m), at RASPNet's PRF of 1100 Hz:

| β | `platform_speed_mps` | Ridge | Brennan `N + β(M−1)`, N = M = 16 |
| :--- | ---: | :--- | ---: |
| 0 | 0 | R1: all clutter at zero Doppler | N = 16 (as rank of the spatial covariance) |
| 1 | **8.2500** | corner to corner, fills Doppler once | **31.00** → 31 |
| 1.3 | **10.7250** | aliased beyond \|θ_s\| = 0.3846 | 35.50 → ⌈35.50⌉ = **36** |

These are slow platforms (an aerostat, or a rotorcraft in light drift): the price of keeping
RASPNet's carrier and PRF unchanged and R1–R3 range-unambiguous. Every result is a function of β and
normalised frequencies only. One unit of ω is `λ·PRF/2` = **16.4886 m/s** of radial velocity, so the
m/s figures below scale with it, and a faster platform with a proportionally higher PRF reproduces
every table, range ambiguity aside.

### 3.3 The five variants

| | **R1** `raspnet-static` | **R2** `sidelooking-ridge` | **R3** `forward-looking` | **R4** `raspnet-data` | **R5** `mcarm-sidelooking` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Purpose | RASPNet exactly: the synthetic twin of R4 | Ward's textbook ridge; rank, notch, RMB, the slow target | Range-dependent ridge; non-stationary training | The same chain on a downloaded RASPNet scenario | MCARM's published parameters on a 16-channel layout (§3.4.1): ridge, MDV and training support at 16 columns × 128 pulses |
| Channels × pulses | 16 subarrays × 64 | 16 elements (λ/2) × 16 | 16 × 16 | 16 × 64, from the file | 16 columns (0.1092 m) × 128; see §3.4.1 |
| Array orientation | side-looking (RASPNet does not state it; the static platform makes it irrelevant) | side-looking, look broadside | velocity along boresight, beam steered 60° off it (the prototype's angle; no reason recorded) | as recorded | side-looking, look broadside (assumed; §3.4.1) |
| β | 0 | 1 and 1.3 | 1 | 0 (static, per [1]) | **0.92314**, from MCARM's own speed and PRF |
| CNR per element per pulse | 20 dB | 40 dB | 40 dB | as recorded | 40 dB (Table 2 gives none; R2's value, so the two moving radars compare: inferred) |
| Cell under test | 20 km | 10 km slant (el −5.7392°) | 10 km | user's choice | the Table 2 aim point: 105.886 km slant, depression 1.663° |
| Clutter source | `clutter.py`'s Ward model | Ward model | Ward model, per range ring | RFView, via `raspnet.py` | Ward model |
| Tests | fast | fast; RMB/reduced-rank Monte Carlo `slow` | `slow` | **skipped unless `RASPNET_DIR` is set** | `slow` (NM = 2048) |

**Why N = M = 16 for R2.** It matches RASPNet's channel count and the shared 16-element ground
array of 006/013/015/016; with λ/2 elements (RASPNet's 15 mm, 0.50035 λ) it satisfies Brennan's
assumptions; and NM = 256 makes K = 2NM = 512 training bins fit inside RASPNet's 1134. Ward's own
worked example uses different numbers, which this spec does not reproduce.

### 3.4 Derived quantities (R2, β = 1, look broadside, ω on a 4001-point grid)

From a prototype derivation, quoted verbatim but for the notch's ω, given here to the grid's step:

| Quantity | Value |
| :--- | ---: |
| Clutter eigenvalues > σ²·{1.01, 2, 10, 100} | 31, 31, 31, 31 — a sharp cutoff at Brennan's 31 |
| Same, β = 1.3 | 40, 38, 36, 35 — gradual; Brennan's ⌈35.5⌉ = 36 at the 10σ² threshold |
| Same, R1 (β = 0, 16 × 64) | 16; the 16th eigenvalue 19.00 dB, the 17th 0.00 dB |
| Optimum SINR-loss minimum | −59.59 dB at ω = 0 |
| Notch half-width at −3 / −5 / −10 dB | ω = 0.0415 / 0.03025 / 0.01575 → 0.6843 / **0.4988** / 0.2597 m/s |
| Mainlobe clutter Doppler half-extent (center to first null) β/N | ω = 0.0625 → 1.0305 m/s |
| Usable Doppler-space fraction (UDSF) at −5 dB | optimum 0.9393; Doppler-only 0.0000 |
| Doppler-only loss (50 dB Chebyshev space × 60 dB Chebyshev time) | −5.25 dB at ω = 0.25, −5.00 dB at ω = 0.5; −62.62 dB at worst |
| **Minimum detectable velocity** (−5 dB SINR-loss threshold) | **0.4988 m/s** |
| RMB K = 2NM = 512: SMI loss ρ ~ Beta(258, 255) | mean 0.50292 = **−2.9850 dB**, sd 0.02205 |
| RMB K = 288 (1.125 NM) | mean 0.11765 = −9.2942 dB |
| Required coherent output SNR (signal-to-noise ratio), Pd 0.9 at Pfa 10⁻⁶, non-fluctuating, noise power known | 13.183 dB |

**For the user guide.** For R3 (forward-looking, β = 1, beam 60° off the velocity, CUT 10 km):
training over 2NM = 512 rings, c/2B = 29.9792 m apart, minus 4 guard cells spans **2.3403–17.6597
km**, elevation −25.296° to −3.246° (−5.739° at the CUT). The CUT's mainlobe clutter sits at (θ_s,
ω) = (0.4311, 0.2489); across the span it moves over θ_s 0.3918–0.4326 and ω 0.2262–0.2498. Both
move, so Doppler warping alone (a shift in ω) is not enough and ADC (a shift in both) is.

The MDV's and UDSF's −5 dB threshold is this spec's choice (no alternative or reason recorded);
Ward [2] defines the UDSF against a stated threshold, so the threshold travels with the number.

**What 64 pulses (R1) and 16 pulses (R2) buy.** Temporal DOF set the Doppler resolution and so
the notch width (≈ 1/M in ω): R1's 64 pulses resolve 0.2576 m/s; R2's 16 resolve 1.0305 m/s, and
the optimum −5 dB notch half-width, 0.4988 m/s, is less than half a Doppler bin because the
adaptive null sits *on* the ridge rather than across a whole bin.

#### 3.4.1 R5 — the MCARM radar

Parameters come from RASPNet's "MCARM Dataset Radar Platform Parameters" [1, App. B, Table 2],
which cites Babu et al. [24] and Himed [25]: 1.25 GHz, 1.25 MHz, PRF 1984 Hz, altitude 3072 m,
speed 100 m/s, range resolution 120 m, 16 × 8 elements (horizontal × vertical) at
0.1092 m × 0.1407 m, 24 × 1 receive channels, 128 pulses, a 63-sample transmitted waveform, 630
range bins over a 75 500 m swath, platform at (39.3805°, −75.9746°) aimed at
(39.3630°, −74.7435°).

**The channel mapping, and the simplification taken.** Table 2's 24 channels do not equal the 16
columns. What was verified: the MCARM array has 16 columns, each of two four-element
subarrays, each with its own output or combined into one output per column, up to 24 outputs for
the array [24, abstract]. Which 24 an acquisition records, and where their phase centers sit, is
in Himed's report [25], which was not retrievable, so this spec does **not** model the 24
channels. R5 uses **one channel per column: a 16-channel horizontal ULA (uniform linear array) at
d = 0.1092 m**, the column-combined mode [24] describes. It keeps the full horizontal aperture,
the only dimension the side-looking ridge depends on, and invents no layout. The vertical spacing
(0.1407 m = 0.58666 λ) only shapes the elevation beam, which at 1.663° depression this model
folds into the patch gain. The side-looking orientation is also assumed: Table 2 omits it.

**Which d goes into β:** the horizontal spacing, 0.1092 m, as β counts the platform's motion in
half-spacings *along the array axis*, so the column pitch is what the ridge sees.

| Quantity (R5; 720 patches a ring or more) | Value |
| :--- | ---: |
| λ | **0.239834 m**; d/λ = 0.45531, below λ/2, so spatial frequency occupies only ±0.45531 |
| β = 2·v·T_r/d | **0.92314**: the ridge reaches ω = ±0.42032 and does **not** alias |
| Range resolution c/2B; swath/G | 119.9170 m; 119.8413 m per bin |
| Unambiguous range c/2PRF | 75.5525 km |
| Aim point (Table 2 positions) | great-circle ground range 105.841 km, bearing 90.66°; slant 105.886 km and depression 1.663° over a flat Earth (a spherical Earth gives 105.910 km and 2.138°) |
| Unambiguous velocity ±λ·PRF/4 | ±118.9576 m/s; one unit of ω = 237.9153 m/s |
| Burst length; Doppler resolution | 64.516 ms; 15.5000 Hz = 1.8587 m/s |
| Brennan N + β(M−1) | 133.238 → 134 |
| Eigenvalues > σ²·{1.01, 2, 10, 100} | **127, 125, 124, 120** |
| Brennan scaled by the occupied spatial band 2d/λ = 0.91063 | 121.33 (a heuristic in the spirit of the aperture–bandwidth product of [16], not its formula) |
| NM; RMB 2NM; range bins G | 2048; **4096**; **630** (2NM/G = 6.502): full-DOF SMI is impossible from one burst; unloaded it is refused, while 10 dB-loaded SMI runs (−0.99 dB, recorded, A22) |
| JDL 3 × 3: DOF, RMB 2·DOF | 9, 18; expected RMB loss at K = 18 / 30 / 600: −2.3736 / −1.2963 / −0.0582 dB |
| Optimum notch half-width at −3 / −5 / −10 dB | 6.3642 / **4.7583** / 2.4981 m/s; UDSF (−5 dB) 0.9598 |
| **MDV** (−5 dB threshold, as in §3.4) | **4.7583 m/s** |
| Mainlobe clutter Doppler half-extent β/N | ω = 0.05770 → 13.7268 m/s |
| Doppler-only loss (the tapers of R2) | −10.14 dB at best; UDSF 0.0000 |

The aim is beyond the unambiguous range (105.886 km against 75.5525 km), so its clutter is
second-time-around. The single-ring model beat modelling range ambiguity because, for a
side-looking array, ambiguous rings sit on the same ridge: A14 shows a range-averaged side-looking
covariance loses 0.00 dB.

R5 does not make R2 redundant: R2 has integer β (the sharp Brennan cutoff), λ/2 spacing, the
aliasing case β = 1.3, and NM = 256, small enough for the RMB Monte Carlo; R5 has non-integer β,
spacing under λ/2 and NM = 2048, the size that sharpens its training-support lesson. The MCARM
*measured* data are not used, and this spec names no source, as no public download was verified.

### 3.5 Mathematical contracts

| Contract | Statement |
| :--- | :--- |
| Cube | `data_rfst`, shape `(n_pulses, n_range_bins, n_rx)`, complex128 (`readability/code.md`, "Data layout and array names") |
| Spatial steering | scenario-006 D13 (now `array/geometry.py`'s `steering_vectors` docstring): `a_n = exp(+j2π p_n·u/λ)`; for 006's centered ULA `a_n = exp(+j2π θ_s (n − (n_rx−1)/2))`, `θ_s = (d/λ)·cos el·sin az`; unnormalised. The centering is a common phase and changes no SINR |
| Temporal steering | `b_m = exp(+j2π ω m)`, `ω = f_d·T_r`, `f_d = −Ṙ_b/λ` positive for a closing target (`propagation/free_space.py`'s `doppler_shift_hz`) — the same sign as `signal.py`, where a closing target's carrier phase advances pulse to pulse |
| Space-time snapshot (D17) | `x = data_rfst[:, g, :].reshape(-1)`, C order, index `m·n_rx + n`; steering `v = b(ω) ⊗ a(θ_s)`, length `n_rx·n_pulses` |
| Clutter covariance | `R = σ²( Σ_k ξ_k v_k v_kᴴ + I )`, patches k on the iso-range ring; `ξ_k` the patch CNR from transmit gain, element pattern and constant-γ reflectivity [2]. The draw takes its clutter part `R_c = R − σ²I` (spec 007's "Ward's clutter alone"); `thermal_noise` adds the σ²I |
| Ridge slope | `β = 2 v_p T_r / d`; side-looking `ω_k = β θ_s,k` |
| Brennan's rule | `rank(R_c) ≈ N + β(M−1)`, exact for integer β with λ/2 spacing [2, 15]; for non-integer β, `⌈N + β(M−1)⌉` is an approximation and the eigenspectrum rolls off [16] |
| Optimum weight | `w_opt = R⁻¹v` (any scale); `SINR_opt = σ_s²·vᴴR⁻¹v` [3]. Computed as the existing `mvdr_weights(R, v)` (`array/beamforming.py`), whose scale `1/(vᴴR⁻¹v)` changes no SINR |
| SINR loss | `L(w) = SINR(w) / (NM·σ_s²/σ²)`, σ_s² the car's power per channel per pulse, linear in `(0, 1]`, 1 (0 dB) at best; reported as `sinr_loss_db`. This is Ward's loss [2] (*unverified*: [2] not opened) relative to the interference-free matched filter; scenario 013's `sinr_loss_db` is relative to the optimum, and "loss vs optimum" below means `L(w)/L(w_opt)` |
| SMI | `R̂ = (1/K) Σ x_k x_kᴴ` over training bins, `sample_covariance` (`adaptive/covariance.py`, moved from `array.py`); `w = mvdr_weights(R̂, v, diagonal_loading_w=δ)`, no wrapper; `ρ = SINR_SMI/SINR_opt ~ Beta(K+2−NM, NM−1)`, `E[ρ] = (K+2−NM)/(K+1)` [4] |
| JDL | transform to the 3 × 3 angle–Doppler beams around the look cell, `T` of orthonormal `v(θ_i, ω_j)/√NM`, spacings 1/N and 1/M; `w = T(TᴴR̂T)⁻¹Tᴴv` [8] |
| PC (eigencanceler) | `w = (I − U_r U_rᴴ) v` = `orthogonal_projector(U_r) @ v`, `U_r = dominant_subspace(R̂, r)` (both `adaptive/covariance.py`, spec 007), r from Brennan [10]. `principal_components_weights` computes this filter, Haimovich's eigencanceler; MVDR on the rank-r model `U_r Λ_r U_rᴴ + σ²(I − U_r U_rᴴ)` tends to it as CNR → ∞ (derived; [10] not opened) |
| MWF | D stages; implemented as MVDR (minimum variance distortionless response, `mvdr_weights`' criterion) restricted to the Krylov subspace `span{v, R̂v, …, R̂^{D−1}v}` [11, 12] |
| KA | `R̂_KA = α R_0 + (1−α) R̂`, `R_0` from `ward_clutter_covariance` with the platform's reported velocity. α is the caller's (A9 uses 0.5), this spec's simplification: Stoica et al. [14] choose the blend from the data |
| Doppler warping / ADC | per training ring k, `R_k ← D_k R_k D_kᴴ`, `D_k = diag(b(ω_c − ω_k) ⊗ 1)` (DW [19]) or `diag(b(ω_c − ω_k) ⊗ a(θ_c − θ_k))` (ADC [20]), (ω_k, θ_k) the ring's mainlobe clutter point |
| RASPNet file | `real{j}.mat` holds `X_clut`, complex, `(L, Λ, G)` [1, App. E.1]; the loader returns `X_clut.transpose(1, 2, 0)` = `(n_pulses, n_range_bins, n_rx)` |

### 3.6 Output schema

The core stages write data-001's files unchanged. The `stap` stage (`verify/stap.py`) adds three,
as additions to `spec/data-001-formats.md` (CSV and PNG only):

| File | Content |
| :--- | :--- |
| `stap.csv` | The SINR-loss curve at the look angle, one row per method per Doppler bin per scan: `scan`, `time_s`, `method` (`optimum`, `smi`, `jdl`, `efa`, `pc`, `mwf`, `ka`, `sr`, `doppler_only`), `covariance` (`clairvoyant` or `estimated`), `n_training`, `n_guard`, `doppler_normalised` (ω), `sinr_loss_db` |
| `stap_eigenvalues.csv` | One row per eigenvalue per scan: `scan`, `eigenvalue_index` (descending), `eigenvalue_linear` (normalised by σ²) |
| `stap.png` | Scan 0: the ridge (patch θ_s against ω), the SINR-loss curves, and the eigenspectrum against Brennan's rank |

The STAP maps and weights are not written: they are regenerable from the scenario and its seed.
With a `[platform]` table, `truth.csv` gains `doppler_normalised` (ω, dimensionless) and
`spatial_frequency_normalised` (θ_s) per target (a data-001 addition), so every test reads the
target's place on the ridge without re-deriving it.

---

## 4. Core Decisions

### 4.1 D17 — the space-time snapshot is the C-order flatten of `(n_pulses, n_rx)`

For range bin g, the snapshot is `x = data_rfst[:, g, :].reshape(-1)`. Its index is
`pulse_index * n_rx + rx_index`: **temporal outer, spatial inner**. The matching steering vector
is `v = np.kron(b, a)`, b temporal (length `n_pulses`) and a spatial (length `n_rx`). It beat
spatial outer (`kron(a, b)`, index `rx_index * n_pulses + pulse_index`) because it is RASPNet's
ordering, whose effective space-time steering vector is `d(v) ⊗ a(θ, φ)` [1, App. C.2, eq. (6)],
and Ward's [2], *unverified*; and because the cube's own C-order slab gives it with no transpose.

**For the user guide.** Every STAP bug starts here: a snapshot flattened in the other order still
has the right length and an invertible covariance, and the filter quietly nulls the wrong ridge. So:

- `array/stap.py` has exactly **one** function that flattens (`space_time_snapshot`) and **one**
  that builds `v` (`space_time_steering_vector`). Nothing else calls `reshape` on a slab.
- §6 A1 asserts `space_time_snapshot` = amp·kron(b, a) on a single-target cube, to `rtol = 1e-12`.
- RASPNet's temporal vector is written with `e^{−i2π f_d/f_PR}` [1, App. C.2]. radar-forge's is
  `e^{+j2π f_d T_r}` (§3.5). RASPNet's clutter is static, so the sign cannot show in R4's
  clutter; it shows on injected targets, which use radar-forge's convention throughout.

### 4.2 D18 — STAP lives in `array/stap.py`; the Ward clutter model in the flat `clutter.py`

`array/stap.py` holds the steering and snapshot helpers, the reduced-dimension and reduced-rank
weight solvers (JDL, EFA, PC, MWF), the covariance estimators beyond the sample one (KA,
sparse-recovery), the compensations (Doppler warping, ADC), and the diagnostics
(`sinr_loss_linear`, `rmb_expected_loss_linear`, `rmb_required_snapshots`, `brennan_rank`). It
beat a STAP module in `adaptive/`, beside the covariance estimates (an inferred alternative; none
is recorded), because STAP is array processing on `array/geometry.py`'s steering vectors (006),
and `array/` may import `adaptive/`, never the reverse (spec 007 §3.6.2).

The optimum and SMI weights are the existing `mvdr_weights` on the clairvoyant and the sample
covariance; no `optimum_weights` or `smi_weights` is added, as 013 adds no `smi_*` wrapper: one
function already computes them. Every other solver follows 013's D16 exactly: **each returns
`AdaptiveWeights`**, with `weights` of length `n_rx·n_pulses` stacked per D17, `method` one of
`"jdl"`, `"efa"`, `"pc"`, `"mwf"`, `"ka"`, `"sr"` (the stage records the two `mvdr_weights`
results as `"stap_optimum"` and `"stap_smi"`), `covariance` the matrix actually inverted,
`n_snapshots`, `diagonal_loading_w`, and `diagnostics` holding the STAP intermediates
(eigenvalues, Brennan rank, JDL transform `T`, MWF basis, KA prior and α). The covariance
functions (spec 007) and `training_snapshots` and `apply_weights` (013 and the refactor) are
reused, never duplicated; STAP adds only `space_time_snapshot` in front of them. No solver
applies its weights, so a reader can inspect them first (013 D16's reason).

The Ward discrete-patch model goes in the flat `clutter.py` (created by spec 007 for its
compound-Gaussian generators), not in `array/stap.py`, because it is the scene's physics, not a
processing step. The refactor moves 005's least-squares leakage cancellers out of today's
`clutter.py` into `adaptive/cancellation.py`, so the flat `clutter.py` holds clutter *models*
only: spec 007's texture and amplitude laws, and these patches. Cancelling a known waveform is
processing; modelling an unknown ridge is the scene.

- `ward_clutter_patches(...)` → per-patch `azimuth_rad`, `spatial_frequency`, `doppler_normalised`,
  `cnr_linear`. The ridge is two of these columns drawn against each other; nothing is hidden.
- `ward_clutter_covariance(patches, n_rx, n_pulses)` → `R/σ²`, with an optional
  `icm_taper` from Billingsley's exponential spectrum [21] (off by default; R1–R3 assert with
  it off, so the rank tests stay exact).
- The draw itself is spec 007's `compound_gaussian_clutter(shape, power_w=mean(diag R_c),
  speckle_covariance=R_c / mean(diag R_c), texture=None, rng=rng)`, `R_c` the clutter part of R
  (§3.5): CN(0, R_c) per range bin, shaped into the cube, with one covariance per bin for R3. This
  spec adds no generator of its own (spec 007's D58: one clutter generator for the package).

### 4.3 D19 — RASPNet is optional; its data is never committed; its test skips without it

This beat committing a sample of the data, or requiring the download for `make check`: the data
is over 16 TB, full scenarios ship only on request, and `make check` must pass offline. Only A18
needs the files, and without them it is skipped, not passed; A17's numbers are closed forms.

- `raspnet.py` exposes `load_raspnet_clutter(path, *, realisation_index=None)` →
  `data_rfst (n_pulses, n_range_bins, n_rx)` plus a `RaspnetScenario` record (index, latitude and
  longitude parsed from the `num{i}_lat{..}_lon{..}` folder name [1, App. E.1]).
- **File format.** `real{j}.mat` holds `X_clut` of size `L × Λ × G` [1, App. E.1]. The authors'
  example code reads the processed files with `scipy.io.loadmat` [`shyamven/RASPNet`,
  `Localization_Examples/RASPNet_CVNN.ipynb`], so those are MAT v5/v7; whether the CLUTTER files
  are v7.3 is not stated, so the loader handles both. It tries `scipy.io.loadmat` (core) first
  and, on `NotImplementedError` (v7.3 is HDF5), falls back to `h5py`, imported inside the loader
  from a new optional **`raspnet` extra** (`h5py` only), justified in the PR as CLAUDE.md asks:
  SciPy cannot read v7.3. An h5py read of a MATLAB array comes back with its axes reversed,
  `(G, Λ, L)`; the loader normalises both paths to `(Λ, G, L)` and tests that it did. It reads
  the user's files and writes nothing, so the run directory never holds HDF5.
- **Access.** The SDMS collection page offers 50 sample realisations per scenario for direct
  download; full 10 000-realisation scenarios are by e-mail request, shipped on user storage to
  US addresses only. The scenario documents both and assumes neither.
- **Never committed.** `RASPNET_DIR` points at the user's copy; `.gitignore` is unchanged because
  nothing is ever written inside the repo.
- **Skipped when absent.** `tests/test_raspnet.py` begins with `pytest.skip` unless `RASPNET_DIR`
  is set and contains `CLUTTER/`, and carries a new `dataset` marker registered in `pyproject.toml`.
- **Two training modes, labelled.** `training="range"` (operational: neighbouring bins of one
  realisation) and `training="realisations"` (the paper's: the same bin across i.i.d.
  realisations [1, App. C.2]). The second is an idealisation available only in simulation, and
  the API says so in its name and docstring.

### 4.4 The method, derived from the classical one

One idea per function (§1's words define each), in the order a reader meets them; every step
exposes its intermediates (the eigenspectrum, the training set used, the condition number, the
SINR-loss curve, and for KA the prior and α):

1. **Optimum**, the oracle: it needs the true R and cannot be built in practice.
2. **SMI** needs K ≈ 2NM [4]; with NM = 1024 and 1134 bins (R1, R4), that is not available.
3. **Reduced dimension** (JDL, EFA): DOF fall to 9 (JDL 3 × 3), so K ≈ 18. Loses a little against
   the optimum; never fails for lack of data (JDL: A8, A9, A22; EFA has no criterion of its own).
4. **Reduced rank** (PC, MWF): the clutter occupies about `N + β(M−1)` dimensions, so a rank-31
   eigencanceler or a 16-stage MWF nearly reaches the optimum (A8, A10).
5. **Knowledge-aided** (velocity, geometry, terrain in the prior): excellent when the prior is
   right; harmful when it is not (§6 A9 shows both).
6. **Sparse recovery**: the ridge is a thin set in the angle–Doppler plane, so very few snapshots
   rebuild R, provided the dictionary contains it (A11, §6.1).
7. **Learned** (optional, `ml` extra): the RASPNet authors' regression CNN localises a target
   from NAMF heatmaps after adaptive detection [22, 23]; a comparison on R4 data, never a
   dependency of the chain, never asserted in `make check`.

### 4.5 Workstream boundary

This scenario claims:

```
config/scenario_014_stap_{raspnet_static,sidelooking_ridge,forward_looking,raspnet_data,
                          mcarm_sidelooking}.toml   (acceptance in their [verify] tables)
spec/scenario-014-stap.md (deleted by the implementing PR), a row in docs/README.md's Scenarios
src/radar_forge/array/stap.py                      (new)
src/radar_forge/clutter.py                         (Ward functions only; spec 007 owns the module
                                                    and its compound-Gaussian generators)
src/radar_forge/raspnet.py                         (new; reads files: joins R11's `OFF_HOT_PATH`)
src/radar_forge/settings/                          ([platform] table and its reader)
src/radar_forge/verify/stap.py                     (new: the "stap" stage), verify/__init__.py
src/radar_forge/verify/chain.py                    (`truth.csv`'s two `[platform]` columns, §3.6)
pyproject.toml                                     (the `dataset` marker, the `raspnet` extra)
readability/check_code.py, CLAUDE.md               (raspnet in R11's `OFF_HOT_PATH`; architecture-002's "Shared files")
tests/test_stap.py, tests/test_clutter.py (the Ward tests), tests/test_raspnet.py
```

Consumed, never edited: `dsp.py` (`doppler_fft`, `doppler_bin_centres_mps`, `range_fft`,
`window`, `coherent_gain_linear`), `detection.py` (`cfar_detect_2d`, `cluster_detections`),
`signal.py` (`thermal_noise`), `constants.py`; `array/geometry.py`'s `steering_vectors` (006);
`array/beamforming.py`'s `mvdr_weights` (its `diagonal_loading_w` is the loading, not
reimplemented), `apply_weights`, `training_snapshots`, `AdaptiveWeights` (the refactor, 013);
`adaptive/covariance.py`'s `sample_covariance`, `dominant_subspace`, `orthogonal_projector` (007);
`array/spectra.py`'s `iaa_spectrum` (006, moved by 008's split of `doa.py`). `settings/` (split
from `settings.py` by architecture-002's PR 4, before this spec) is widened, the `[platform]`
reader beside its settings as PR 4 places optional tables (`platform_speed_mps`,
`platform_altitude_m`, `array_orientation`); existing variants must not shift.

---

## 5. Build Sequence

Each step builds on the one before; "lines after" is the module's size once the step is done.

| Step | Module | Adds | Lines after | Notes |
| :--- | :--- | :--- | ---: | :--- |
| 1 | `clutter.py` *(widen)* | `ward_clutter_patches` → `ward_clutter_covariance` → 007's `compound_gaussian_clutter` | ≈ 490 (spec 007's ≈ 300 + ≈ 190) | Test the rank against Brennan first: nothing else is meaningful before it. Ward model; constant-γ reflectivity; element power pattern `cos²` in front for both ways together (`cos` each way), this spec's assumption: it reproduces A12's −37.82 dB, A21's −41.40 dB and A2's 31 at 100σ² (inferred from that match; `cos²` each way gives −37.87 dB, −41.45 dB and 29); −30 dB backlobe (from [2], *unverified*); transmit array factor of the full aperture. Per-patch intermediates exposed. If the sum passes R10's 500, the Ward half is a candidate for its own module |
| 2 | `array/stap.py` *(new)* | `space_time_steering_vector`, `space_time_snapshot` | ≈ 120 | D17 and its identity test. Spatial steering delegated to `array/geometry.py`'s `steering_vectors` (006 D13) |
| 3 | `array/stap.py` | `sinr_loss_linear`; the optimum as `mvdr_weights(R, v)` | ≈ 170 | Notch, MDV, UDSF. `sinr_loss_linear` takes weights, steering, covariance; returns linear |
| 4 | `array/stap.py` | SMI as `mvdr_weights(sample_covariance(...))`; `rmb_expected_loss_linear`, `rmb_required_snapshots` | ≈ 220 | Training via 013's `training_snapshots` (guard cells excluded), fed the D17 snapshots as one `(1, n_range_bins, NM)` bin (013 §4.3: `training_snapshots(data_rv, doppler_bin, range_bin, n_guard_cells, n_train_cells)` returns `(K, n)` and the mask) |
| 5 | `array/stap.py` | `jdl_weights`, `extended_factored_weights`, `principal_components_weights`, `multistage_wiener_weights` | ≈ 420 | JDL uses `dsp.py`'s Doppler conventions for its beam centers; PC through `dominant_subspace` and `orthogonal_projector` |
| 6 | `array/stap.py` | `knowledge_aided_covariance`, `sparse_recovery_covariance` | ≈ 520 | SR reuses `iaa_spectrum(snapshot, steering, *, n_iterations=15)`, which takes one snapshot; this spec adds its multi-snapshot form [18] for A11's K = 4. KA takes the prior as an argument, never builds it silently |
| 7 | `array/stap.py` | `doppler_warp`, `angle_doppler_compensation` (R3) | ≈ 600 | The compensations return the transform `D_k`, so it can be inspected and inverted. R10 warns past 500; the module is one concept, and the compensations are the split line if it nears 800 |
| 8 | `settings/` *(widen)*; `verify/stap.py` *(new)* | `[platform]` table and its reader; R1–R3 and R5 TOMLs; `apply_weights` → CFAR; `verify/chain.py`'s two `truth.csv` columns | + ≈ 40; ≈ 380 | `settings/` is today's `settings.py` (427 lines at `1a90002`) split by architecture-002's PR 4 within build order 1, which puts an optional table's reader beside its settings; architecture-002's size ledger counts these 40 (014: 40). `verify/stap.py` at its per-stage ≈ 260–380. `[platform]` absent → today's behaviour. The stage registers `stap` with its `[verify]` keys and writes §3.6's files |
| 9 | `raspnet.py` *(new)* | the loader, both MAT paths; R4 TOML; skip-if-absent test | ≈ 150 | No write path |

---

## 6. Acceptance Criteria

The R1–R3 and R5 TOMLs' `[verify]` tables, checked by the `stap` stage and run by
`tests/test_scenarios.py`, and `tests/test_raspnet.py` (R4); unit tests in `tests/test_stap.py`
and, for the Ward model, `tests/test_clutter.py`. `[verify]` keys follow the stepper's
`<quantity>_<bound>_<unit>` style (A2: `clutter_rank_min`/`_max`; A12:
`stap_detection_fraction_min`, `doppler_only_detection_fraction_max`; the PR names the rest
alike). Clairvoyant bounds are tight (deterministic linear algebra); Monte Carlo bounds come from
the exact sampling distribution, never loosened.

| # | Criterion | Bound | Applies to |
| :--- | :--- | :--- | :--- |
| A1 | **D17 identity.** The snapshot of a noise-free single-target cube equals `amp·kron(b(ω), a(θ_s))` | `rtol = 1e-12` | all |
| A2 | **Brennan, integer β.** Eigenvalues of `R/σ²` above 1.01, 2, 10 and 100 | exactly **31** at every threshold (sharp cutoff) | R2 β = 1 |
| A3 | **Brennan, non-integer β.** Count above 10σ² equals ⌈N + β(M−1)⌉; the count rises as the threshold falls | **36** at 10σ²; 40 / 38 / 36 / 35 at 1.01 / 2 / 10 / 100 | R2 β = 1.3 |
| A4 | **β = 0.** Rank equals the spatial rank | **16**; 17th eigenvalue within `1e-9` of σ² | R1 |
| A5 | **Optimum notch at the mainlobe clutter Doppler.** Minimum of the optimum SINR-loss curve, and its −3/−5/−10 dB half-widths | minimum at ω = 0 (grid step 2.5e-4); half-widths 0.0415 / 0.03025 / 0.01575, ± one grid step | R2 β = 1 |
| A6 | **Aliasing.** Look at θ_s = 0.4 (az 53.463°): the notch sits at the wrapped mainlobe Doppler | β = 1: ω = 0.4000; β = 1.3: ω = **−0.4800** (not +0.52), ± one grid step | R2 |
| A7 | **RMB.** Mean SMI loss relative to optimum over 200 trials at K = 2NM = 512 | in **[−3.039, −2.931] dB** (4σ of Beta(258, 255)); the prototype's own 200-trial run gave −2.9925 dB | R2, `slow` |
| A8 | **Reduced dimension/rank beat SMI at K just above NM.** K = 288, slow target, 100 trials, mean loss vs optimum | SMI −9.17 dB; JDL −2.26, PC (r = 31) −0.50, MWF (D = 16) −0.49. Assert each of JDL, PC, MWF beats SMI by **≥ 6 dB** | R2, `slow` |
| A9 | **Few samples.** K = 32 (NM/8) | JDL −3.28 dB beats 10 dB-loaded SMI (−7.76 dB) by **≥ 3 dB**; KA with exact prior, α = 0.5: **≥ −1 dB** (got −0.43); KA with a 1 % platform-speed error in the prior: worse than JDL (got −11.81) — the prior-sensitivity lesson, asserted | R2, `slow` |
| A10 | **MWF stages.** Clairvoyant loss vs optimum | D = 16: within **0.2 dB** at ω = 0.25 (got −0.11) and at the slow target (got −0.00); D = 4: worse than −15 dB at both (got −19.52, −31.41) | R2 |
| A11 | **SR-STAP, and its failure mode.** IAA spectrum on a 2N × 2M angle–Doppler grid, K = 4 snapshots, 20 trials, slow target | β = 1 (ridge on the grid): mean −0.31 dB, 10th pct −0.49; assert **≥ −1 dB**. β = 1.3 (ridge off the grid), same grid: mean −40.19 dB; assert **≤ −30 dB** | R2, `slow` |
| A12 | **The slow target — the criterion the scenario exists for: the baseline fails where the current method succeeds.** v_r = 0.4122 m/s (ω = 0.025, inside the mainlobe clutter Doppler ±1.0305 m/s), SNR 0 dB per element per pulse (24.08 dB integrated). Optimum STAP output SINR 17.67 dB > 13.183 dB required with the noise known (Pd 0.9 at Pfa 10⁻⁶, the detection point 013 also uses; one false alarm per million cells): **detected** (Pd 1.000000 at Pfa 10⁻⁶). Doppler-only (beam then tapered Doppler filter): −37.82 dB, Pd 1.002e-06 = Pfa: **not detected** | margins 4.487 dB and 51.003 dB; asserted from the clairvoyant SINR, then a 200-burst `cfar_detect_2d` check: STAP Pd ≥ 0.9, Doppler-only Pd ≤ 0.01 | R2 |
| A13 | **Control: the baseline is not always wrong.** With the static RASPNet platform, Doppler-only loss at 1.0 m/s | −3.60 dB (passes); at 0.3 m/s −41.20 dB while optimum is −0.08 dB | R1 |
| A14 | **Stationarity, side-looking.** Range-averaged covariance over 2NM rings c/2B apart (2.3403–17.6597 km) vs the CUT's own | loss **0.00 dB** across the whole Doppler axis | R2 geometry |
| A15 | **Non-stationary ridge (R3).** Same training span; beam 60° off the velocity; band 0.04 < \|ω − ω_c\| < 0.15 | means of the linear loss, in dB: uncompensated mean −9.43 dB, worst −30.01 dB; Doppler warping mean −8.54 dB (insufficient off-boresight); **ADC mean −1.97 dB, worst −3.30 dB**. Assert ADC ≥ uncompensated + 6 dB in band mean, and ADC worst ≥ −4 dB | R3, `slow` |
| A16 | **R3 slow target** at ω_c − 0.08 = 0.1689: optimum loss −2.85 dB; relative to it, uncompensated −28.55, DW −21.14, **ADC −3.17** | ADC ≥ −4 dB; DW ≤ −20 dB; uncompensated ≤ −25 dB (relative to the CUT optimum) | R3, `slow` |
| A17 | **RASPNet sample support.** With R1/R4 dimensions; closed forms, checked without data | `rmb_required_snapshots(1024) = 2048 > 1134`; JDL with 50 realisations has expected RMB loss −0.741 dB. With data, a full-DOF SMI under `training="range"` warns | R1, R4 |
| A18 | **R4 skipped without data**; with data: shape `(64, 1134, 16)` complex; an injected target at a chosen (θ_s, ω, bin) is the JDL output's peak bin; the eigenspectrum is written, **not asserted** (RFView's clutter is not this spec's model) | skip reason names `RASPNET_DIR` | R4, `dataset` |
| A19 | **R5 rank.** Eigenvalues of `R/σ²` above 10σ² | **124**, deterministic (720 patches a ring or more; 360 give 123). It lies between the band-scaled 121.33 and Brennan's 134, because with d < λ/2 part of the spatial-frequency axis is empty | R5, `slow` |
| A20 | **R5 notch and MDV.** Optimum −5 dB notch half-width | ω = 0.0200 → **4.7583 m/s**, ± one grid step (2.5e-4 in ω = 0.0595 m/s) | R5, `slow` |
| A21 | **R5 slow target.** v_r = 4.0 m/s, below the MDV and inside the ±13.7268 m/s mainlobe clutter Doppler; SNR −10 dB per element per pulse (23.11 dB integrated). Optimum STAP 16.78 dB: **detected** (Pd 1.0000). Doppler-only −41.40 dB (Pd 1.001e-06): **not detected** | asserted from the clairvoyant SINR, then 200 bursts through `cfar_detect_2d`: STAP Pd ≥ 0.9, Doppler-only Pd ≤ 0.01 | R5, `slow` |
| A22 | **R5 training support.** `rmb_required_snapshots(2048) = 4096 > 630`: unloaded full-DOF SMI from range bins is refused with a clear error (013 D16's rank check in `mvdr_weights`). JDL 3 × 3 trained on K = 600 bins, 10 trials: mean −3.18 dB against the optimum, within **0.2 dB** of its own clairvoyant −3.123 dB (RMB predicts −0.0582 dB for 9 DOF at K = 600). 10 dB-loaded SMI at the same K gives −0.99 dB; it is recorded, not asserted | R5, `slow` |

Notes on the bounds:

- **A5, A6, A10, A14–A16** are clairvoyant: deterministic functions of the model. The ± one grid
  step on A5/A6 is the resolution of the ω grid, not a tolerance on the physics.
- **A7** uses the exact RMB distribution: ρ ~ Beta(K+2−NM, NM−1) [4], sd 0.02205 per trial, so
  the 200-trial mean has sd 0.00156 and the 4σ band is the stated interval.
- **A8, A9** margins are differences of means far larger than the trial-to-trial spread (the
  10th percentiles were SMI −10.09, JDL −2.33, PC −0.60, MWF −0.60 at K = 288).
- **A12, A21** compare with 13.183 dB, the threshold with the noise power known. `cfar_detect_2d`
  estimates that power from reference cells at a CFAR loss: 2.05 dB with 16 cells, 0.98 with 32,
  0.48 with 64 (cell averaging, steady target, Pd 0.9, Pfa 10⁻⁶). The PR picks the count (`n_train`
  has no default); A12's margin, 4.487 dB, and A21's, 16.78 − 13.183 = 3.60 dB, hold for 16 cells or
  more. Their 200-burst checks name no weights. No criterion asserts Pd with an estimated R; A7–A9,
  A11 and A22 give estimated-R losses against the optimum, and A18 a JDL peak bin on RASPNet data.

### 6.1 Why A11 asserts a failure

**For the user guide.** Sparse recovery rebuilds R from a dictionary of angle–Doppler atoms. When
the ridge passes through the atoms (β = 1 on a 2N × 2M grid, where the ridge θ_s = ω meets the grid
diagonal), four snapshots suffice, where SMI is not even defined below K = NM = 256; when it falls
between atoms (β = 1.3), the rebuilt covariance misses the clutter (A11's numbers). Both are
asserted, because grid mismatch is the method's documented weakness and a learner should see it fail
before trusting it. The remedy, a dictionary laid along the ridge predicted from the platform's own
velocity (knowledge-aided), is an extension neither specified nor asserted here.

Bounds A15 and A16 come from the derivation's discretisation: 360 patches per ring (R5's rows need
720), every eighth training ring of the 508. An implementation on a finer discretisation must
reproduce them within the stated margins; if it does not, the margin is investigated, not widened.

---

## References

.. [1] S. Venkatasubramanian, B. Kang, A. Pezeshki, M. Rangaswamy, V. Tarokh, "RASPNet: A
       Benchmark Dataset for Radar Adaptive Signal Processing Applications," arXiv:2406.09638,
       v3, 4 Nov. 2025. §2.1 (platform, static radar, 48/L × 5 subarrays), App. C.2 (signal
       model, CNR 20 dB, eq. (6) `d(v) ⊗ a(θ, φ)`), App. E.1 (folder layout, `X_clut`
       `L × Λ × G`), App. G.1 Table 4 (radar parameters). Data: SDMS,
       https://www.sdms.afrl.af.mil/index.php?collection=raspnet. Code:
       https://github.com/shyamven/RASPNet.
.. [2] J. Ward, *Space-Time Adaptive Processing for Airborne Radar*, Technical Report TR-1015,
       Dec. 1994. Cited at report level: no equation number was seen; not opened, so *unverified*.
.. [3] L. E. Brennan, L. S. Reed, "Theory of adaptive radar," *IEEE Trans. Aerosp. Electron.
       Syst.*, AES-9(2), pp. 237-252, Mar. 1973.
.. [4] I. S. Reed, J. D. Mallett, L. E. Brennan, "Rapid convergence rate in adaptive arrays,"
       *IEEE Trans. Aerosp. Electron. Syst.*, AES-10(6), pp. 853-863, 1974.
.. [5] R. Klemm, *Principles of Space-Time Adaptive Processing*, 3rd ed., IET, 2006.
.. [6] J. R. Guerci, *Space-Time Adaptive Processing for Radar*, Artech House, 2003.
.. [7] W. L. Melvin, "A STAP overview," *IEEE Aerosp. Electron. Syst. Mag.*, 19(1), pp. 19-35,
       Jan. 2004.
.. [8] H. Wang, L. Cai, "On adaptive spatial-temporal processing for airborne surveillance radar
       systems," *IEEE Trans. Aerosp. Electron. Syst.*, 30(3), pp. 660-669, Jul. 1994.
.. [9] R. C. DiPietro, "Extended factored space-time processing for airborne radar systems,"
       *Proc. 26th Asilomar Conf. Signals, Systems and Computers*, vol. 1, pp. 425-430, 1992.
.. [10] A. M. Haimovich, "The eigencanceler: adaptive radar by eigenanalysis methods," *IEEE
        Trans. Aerosp. Electron. Syst.*, 32(2), pp. 532-542, Apr. 1996.
.. [11] J. S. Goldstein, I. S. Reed, L. L. Scharf, "A multistage representation of the Wiener
        filter based on orthogonal projections," *IEEE Trans. Inf. Theory*, 44(7), Nov. 1998,
        p. 2943 ff.
.. [12] M. L. Honig, W. Xiao, "Performance of reduced-rank linear interference suppression,"
        *IEEE Trans. Inf. Theory*, 47(5), pp. 1928-1946, Jul. 2001.
.. [13] J. R. Guerci, E. J. Baranoski, "Knowledge-aided adaptive radar at DARPA: an overview,"
        *IEEE Signal Process. Mag.*, 23(1), pp. 41-50, Jan. 2006, doi:10.1109/MSP.2006.1593336.
.. [14] P. Stoica, J. Li, X. Zhu, J. R. Guerci, "On using a priori knowledge in space-time
        adaptive processing," *IEEE Trans. Signal Process.*, 56(6), pp. 2598-2602, Jun. 2008.
.. [15] L. E. Brennan, F. M. Staudaher, *Subclutter Visibility Demonstration*, Adaptive Sensors
        Inc., Technical Report RL-TR-92-21, Mar. 1992.
.. [16] N. A. Goodman, J. M. Stiles, "On clutter rank observed by arbitrary arrays," *IEEE Trans.
        Signal Process.*, 55(1), pp. 178-186, Jan. 2007. §III-A (Brennan's rule, eq. (20)).
.. [17] K. Sun, H. Meng, Y. Wang, X. Wang, "Direct data domain STAP using sparse representation
        of clutter spectrum," *Signal Processing*, 91, pp. 2222-2236, 2011.
.. [18] T. Yardibi, J. Li, P. Stoica, M. Xue, A. B. Baggeroer, "Source localization and sensing:
        a nonparametric iterative adaptive approach based on weighted least squares," *IEEE
        Trans. Aerosp. Electron. Syst.*, 46(1), pp. 425-443, 2010.
.. [19] G. K. Borsari, "Mitigating effects on STAP processing caused by an inclined array,"
        *Proc. IEEE National Radar Conf.*, Dallas, TX, pp. 135-140, 1998.
.. [20] B. Himed, Y. Zhang, A. Hajjari, "STAP with angle-Doppler compensation for bistatic
        airborne radars," *Proc. IEEE Radar Conf.*, Long Beach, CA, 2002.
.. [21] J. B. Billingsley, *Low-Angle Radar Land Clutter: Measurements and Empirical Models*,
        William Andrew / SciTech, 2002.
.. [22] S. Venkatasubramanian, C. Wongkamthong, M. Soltani, B. Kang, S. Gogineni, A. Pezeshki,
        M. Rangaswamy, V. Tarokh, "Toward data-driven STAP radar," *Proc. IEEE Radar Conf.*,
        2022. arXiv:2201.10712.
.. [23] S. Venkatasubramanian, S. Gogineni, B. Kang, A. Pezeshki, M. Rangaswamy, V. Tarokh,
        "Data-driven target localization using adaptive radar processing and convolutional
        neural networks," *IET Radar, Sonar & Navigation*, 18(10), pp. 1638-1651, 2024.
.. [24] B. N. S. Babu, J. A. Torres, W. L. Melvin, "Processing and evaluation of multichannel
        airborne radar measurements (MCARM) measured data," *Proc. IEEE Int. Symp. Phased Array
        Systems and Technology*, pp. 395-399, 1996. doi:10.1109/PAST.1996.566123.
.. [25] B. Himed, *MCARM/STAP Data Analysis, Volume II*, Final Technical Report
        AFRL-SN-RS-TR-1999-48, May 1999 (accession ADA364942).
.. [26] K. Sun, H. Zhang, G. Li, H. Meng, X. Wang, "Airborne radar STAP using sparse recovery of
        clutter spectrum," arXiv:1008.4185, Aug. 2010. Abstract read.
.. [27] J. Li, X. Zhu, P. Stoica, M. Rangaswamy, "High resolution angle-Doppler imaging for MTI
        radar," *IEEE Trans. Aerosp. Electron. Syst.*, 46(3), pp. 1544-1556, 2010. Not opened.
