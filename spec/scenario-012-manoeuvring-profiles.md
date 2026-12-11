# Scenario 012 — Manoeuvring profiles: 3-D truth, its observations, and the Singer model

## Read this first

This scenario asks whether a tracking filter's motion model fits an aircraft that turns, climbs and
manoeuvres at random. **The problem:** a model expecting gentler motion makes the filter
**overconfident**, its covariance below its error. Its 99 % **gate**, sized by that covariance, then
rejects the aircraft's own measurement; raising one model's noise costs accuracy in **cruise**, legs
holding ground speed and heading. **The idea:** fly a 3-D profile of seven **legs** with exact
truth, one a draw of **Singer's model**, a random acceleration correlated over a time τ. Judge each
filter per leg by its **NEES** per degree of freedom (error over own covariance): 1 if consistent.

Two 200-trial runs compare **baselines**, textbook shortcuts expected to miss by a stated amount,
with the **current** method built here, on one data set. The baselines are two constant-velocity
(CV) filters, quiet and noisier "agile", and a Singer filter; the current method is an interacting
multiple model (IMM) of quiet CV and Singer. For seed 20261113 (§2.3: ranges over 10 seeds):
- V1, every scan detected: quiet CV overconfident, 12.8 to 38.8 per degree of freedom on manoeuvre
  legs 1, 3, 5 (≥ 5, A13); the IMM at most 1.14 on every leg (≤ 1.5, A15); agile CV and Singer
  paying in cruise, 1.45× and 1.36× the IMM's first-cruise position error (≥ 1.2, A17).
- V2, 10 % of scans missed among 5 false alarms a scan: the same verdicts through the misses (the
  IMM at most 1.21), and the detection and false-alarm counts inside their 99.9 % intervals (A18).

012 builds after architecture-002's refactor PRs 1, 2 and 4, which move the plot simulator to
`simulate/plot.py` and split the settings into `settings/`, and after tracker-001's one-tracker PR,
which builds one `Tracker` from the scenario's `[tracking]` table. Its own PR builds, in order:
`Singer`; `Arc` widened into the 3-D `Trajectory`; `observe`; the settings that read the new TOML
tables; the `track_consistency` stage; its figure, `consistency.png`; configs. Edges: a scan before
the start (D55), a Singer leg without `rng` (D53), a short run (§6).

## 1. Status & Purpose

**Status: specified, not implemented.** It builds on scenario 011 and the tracker as built (the IMM
of `spec/tracker-001.md` D27); §2.2 places each module it uses, and §4.9 lists what it edits.

All four filters share one EKF; the **quiet CV** is tuned for cruise, the **agile CV** noisier to
cover the manoeuvres; §3.3 gives each one's σ, τ and q. Consistency belongs to the model, not the
filter: one EKF is consistent where its model covers the truth, overconfident where it does not.

**Words**, each used in this one sense below:

- **Profile**: the flight, seven **legs**, each a stretch under one setting (§2.1). **Scan**: one
  revisit, every 1 s, counted from 0 (scan k at t = k s). **Trial**: one Monte Carlo repeat of the
  flight with its own random leg, noise and **cue** (a filter's starting estimate).
  **Variant**: one config, V1 or V2. **Pd**: the probability a scan detects the aircraft.
- **EKF**: extended Kalman filter, linearised about its estimate. **CV**: constant velocity driven
  by continuous white-noise acceleration (**CWNA**) of intensity q = 2σ²τ m²/s³. **Singer's model**:
  acceleration a first-order Gauss–Markov process, standard deviation σ (m/s²), correlation time τ
  (s), α = 1/τ. **IMM**: one filter per **mode** (CV, Singer), mixed by mode probabilities that
  switch as a Markov chain; a mode's **sojourn time** is its mean stay; `absent_sigma` is the
  standard deviation given to a component a mode lacks.
- **NEES** (normalised estimation error squared): eᵀP⁻¹e for error e and covariance P, with 6
  degrees of freedom (**dof**), the position and velocity coordinates. A consistent filter's mean
  over 200 trials lies, with probability 0.99, in the **consistency interval** [5.3878, 6.6497]. A
  scan's mean inside it is consistent, above it **overconfident**, below it **conservative**. **NEES
  per degree of freedom** and the **peak ratio** are §3.5's; **RMSE** is root-mean-square error.
- **Gate**: the 99 % χ²(4) test of a measurement's NIS (normalised innovation squared) against a
  track's prediction; a consistent filter rejects its own target's measurement 1 % of the time.

| Section | What it fixes |
| :--- | :--- |
| §1.1 Upstream inspiration | What each piece is taken from, and which is baseline or current |
| §2 Overview & Geometry | The flight, the sensor, the chain from TOML to files |
| §3 Parameter Matrix | Every number, the budgets, the mathematical contracts, the output files |
| §4 Core Decisions | D51 to D57, what is not built, the workstream boundary |
| §5 Build Sequence | Each module touched, with its size after the change, and the random streams |
| §6 Acceptance Criteria | Analytic checks, the baseline failing, the current method succeeding |

### 1.1 Upstream inspiration

| Upstream | What it is | What radar-forge takes | Licence | Baseline or current |
| :--- | :--- | :--- | :--- | :--- |
| Singer (1970) [1]; Pulford (2015) [2] §2.1, eqs. (5) to (9) | Acceleration as a first-order Gauss–Markov process with variance σ² and correlation time τ; its exact discretisation | `Singer`: F of (7), Q of (8) with q₃₃ corrected (§3.5), series below αT = 0.5 | paper, written from equations | **Current**, as an IMM mode; alone, a baseline |
| Blom and Bar-Shalom (1988) [3] | The IMM | Built (`tracking/imm.py`, tracker-001 D27); this slice adds a Singer mode | paper, built | **Current** |
| Bar-Shalom, Li and Kirubarajan (2001) [4] | CV with CWNA; the NEES test | Built: `ConstantVelocity`, `nees`, `consistency_interval` | book, built | **Baseline** (CV); oracle (NEES) |
| Stone Soup v1.9.1 [5] | `Singer(noise_diff_coeff, damping_coeff)`, `MultiTransitionMovable`, `SimpleDetectionSimulator(detection_probability, clutter_rate)`, `CartesianToElevationBearingRangeRate` | Structure and vocabulary cross-check only: it takes q = 2ασ² and α where this slice takes σ and τ, and its bearing is atan2(y, x) where radar-forge's azimuth is atan2(east, north) | MIT; nothing copied | Cross-check |
| MATLAB `singer`, `singerProcessNoise`, `waypointTrajectory`, `fusionRadarSensor` [6] | Singer matrices with examples printed to 4 dp; a trajectory set by waypoints and times of arrival, with optional per-waypoint `Course`, `GroundSpeed`, `ClimbRate` | The printed F and Q as test oracles (A1); the heading, ground-speed and climb-rate parameterisation (D52) | proprietary; names and printed numbers only | Oracle |

## 2. Overview & Geometry

The sensor at the ENU (east, north, up) origin measures range, azimuth, elevation and range rate
each second. All trials fly the same seven legs but leg 5, a fresh Singer draw; legs 5, 6 differ.

```
 north (km)
   61 |                         * end (9.0, 60.9) km, 9.51 km up, 277 m/s (trial 0), after leg 6 cruise, 30 s
   53 |                         o  leg 5 random manoeuvre: Singer sigma 3 m/s^2, tau 5 s, 30 s (own draw per trial)
   45 |                         o  leg 4 level off over 40 s, north at 260 m/s
   35 |                       .-o  (11.9, 34.9) km, 8225 m, heading 000
      |                     .'     leg 3 left turn 1 deg/s for 90 s, R = 14.90 km,
      |                   .'       climbing to 5 m/s; centripetal 4.538 m/s^2
   20 | o-------o----o---o   leg 0 cruise, leg 1 +3 m/s^2, leg 2 cruise to (-3.0, 20) km
      | (-30, 20) km, 8000 m, 200 m/s east
    0 +----------------[R] radar at the origin ---- east (km)
```

### 2.1 The flight

Trial 0's flight (stream `default_rng([seed, 0, 0])`, §5), legs numbered from 0; the drawing above.

| Leg | Kind | Time (s) | Leg settings | Start → end | Range (km) | Elevation (°) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 0 | cruise | 0–60 | straight | (−30.000, 20.000) km, 8000 m, 200 m/s east | 36.932 → 28.071 | 12.51 → 16.56 |
| 1 | accelerate | 60–80 | `acceleration_mps2 = 3` | to (−13.400, 20.000) km, 260 m/s | 28.071 → 25.368 | 16.56 → 18.38 |
| 2 | cruise | 80–120 | straight | to (−3.000, 20.000) km | 25.368 → 21.749 | 18.38 → 21.58 |
| 3 | climbing turn | 120–210 | `turn_rate_degps = -1`, `climb_rate_mps = 5` | to (11.897, 34.897) km, 8225 m, heading 000 | 21.749 → 37.775 | 21.58 → 12.58 |
| 4 | level off | 210–250 | `climb_rate_mps = 0` | to (11.897, 45.297) km, 8325 m | 37.775 → 47.567 | 12.58 → 10.08 |
| 5 | random manoeuvre | 250–280 | `sigma_acceleration_mps2 = 3`, `acceleration_correlation_time_s = 5` | trial 0: (10.977, 52.804) km, 8516 m, ground speed 277.04 m/s, heading 346.3°, climb 33.2 m/s | 47.567 → 54.601 | 10.08 → 8.97 |
| 6 | cruise | 280–310 | straight | trial 0: (9.009, 60.879) km, 9512 m | 54.601 → 62.272 | 8.97 → 8.79 |

Over all 200 trials of seed 20261113 (scan times only) the range spans 21.66 to 68.87 km, the
height 3097 to 12 728 m and the elevation up to 21.7°; on the random manoeuvre's scans (t = 250 to
279 s) the 3-D speed spans 170.9 to 412.7 m/s and the acceleration magnitude averages 4.40 m/s²
(99th percentile 9.42 m/s²). Trial 0's range rate, positive receding, is −162.5 m/s at the start
and +258.7 m/s at the end.

### 2.2 The chain

```
  config/scenario_012_{consistency,missed_detections}.toml
          |  [scenario] [scans] [observation] [[target]] kind = "profile" [consistency]
          v
  scenario.py, settings/       _observation_level; ObservationSettings,            WIDENED
          |                    ProfileTarget, ConsistencySettings
          v
  trajectory.py                Leg's new fields; Arc widened into 3-D Trajectory   WIDENED
          |                    (climb rate, Singer legs; one per trial, own rng)
  simulate/plot.py             observe -> Observation, false_alarm_density; it     WIDENED
          |                    calls detect and predicted_measurement (measurement.py)
          |  truth (n_trials, n_scans, 3) x 3; z (range, azimuth, elevation, range rate)
          v
  tracking/motion.py           Singer                                              WIDENED
  tracking/filters.py, imm.py, predict, innovate, update; imm_predict, imm_innovate,
    metrics.py, association.py imm_update over a bank whose rows are trials; nees,
    measurement.py             consistency_interval; chi_square_gate_threshold;
          |                    RangeAzimuthElevationRangeRate                      UNCHANGED
          v
  verify/track_consistency.py  the stage: four filters, NEES per scan,             NEW
          |                    per leg and over the flight, RMSE, gate misses, counts
          v
  consistency.csv, flight.csv, consistency.png
```

### 2.3 Baseline and current, per variant

| Variant | Observation | Baseline (expected to fail) | Current method |
| :--- | :--- | :--- | :--- |
| **V1** `consistency` | Pd = 1, no false alarms | quiet CV: overconfident on every manoeuvre leg; agile CV and Singer: consistent, but 1.34× to 1.47× the IMM's position error and 2.05× to 2.62× its velocity error in the first cruise, over both variants' 20 runs | IMM (quiet CV, Singer), over V1's 10 runs: NEES per degree of freedom ≤ 1.21 on every leg, 2.9 % to 5.2 % of scans overconfident, peak ≤ 1.86× the bound; first-cruise error within 0.3 % of the quiet CV's (A17: 1.0012–1.0029) |
| **V2** `missed_detections` | Pd = 0.9, 5 false alarms a scan | as V1, through missed scans | as V1, over V2's 10 runs (≤ 1.25; 3.2 % to 6.5 %; ≤ 2.00×); the counts of detections and false alarms inside their binomial and Poisson intervals |

## 3. Parameter Matrix

### 3.1 Run, sensor and observation: `[scenario]`, `[scans]`, `[observation]`

| Parameter | V1 | V2 | Source |
| :--- | :--- | :--- | :--- |
| `[scenario] name`, `seed` | `"scenario-012-consistency"`, 20261113 | `"scenario-012-missed-detections"`, 20261113 | the seed every quoted run uses |
| `[scans] start_time_s`, `duration_s` | 0.0, 311.0 | 0.0, 311.0 | 311 scans at t = 0, 1, …, 310 s (`n_scans = round(duration_s / scan_period_s)`); the scan at t = 310 s, after the last leg's end, counts in leg 6 |
| `[scans] scan_period_s` | 1.0 | 1.0 | a multifunction radar's track revisit; αT = 0.2 for the Singer leg |
| `sensor_enu_m` | [0, 0, 0] | [0, 0, 0] | the ENU origin |
| `sigma_range_m` | 10.0 | 10.0 | |
| `sigma_azimuth_deg`, `sigma_elevation_deg` | 0.05729578 | 0.05729578 | 1.0000 mrad (0.05729578° is 1.0000000085 mrad; the prototype used 1 mrad exactly) |
| `sigma_range_rate_mps` | 0.5 | 0.5 | |
| `detection_probability` | 1.0 | 0.9 | constant: no Pd curve exists yet (CLAUDE.md) |
| `n_false_alarms_per_scan` | 0.0 | 5.0 | Poisson mean per scan over the bounds below |
| `range_limits_m` | [10000, 80000] | same | the false alarms' bounds, and nothing else |
| `azimuth_limits_deg` | [0, 360] | same | |
| `elevation_limits_deg` | [0, 30] | same | |
| `range_rate_limits_mps` | [−400, 400] | same | |

### 3.2 The flight, `[[target]] kind = "profile"`

012 draws a new `Trajectory` per trial from its own rng; 011's `kind = "arc"` builds one path into
an `ArcTarget`, with a `class`. The settings classes cannot merge, the TOML keys can, and no reader
dispatches on `kind` (`_arc_target` only checks it): open for the owner, as is one key,
`ground_speed_mps`, for both kinds (011's `speed_mps` is already horizontal; recommended, though it
edits 011's configs and keys, which D54 and §4.9 keep). The output file is `flight.csv`, clear of
the word "trajectory": in data-001 a trajectory file is a recorded path (`Target.trajectory_path`).

| Key | Value | Meaning |
| :--- | :--- | :--- |
| `name` | `"F1"` | |
| `start_time_s` | 0.0 | NaN before it |
| `position_enu_m` | [−30000, 20000, 8000] | east, north, up |
| `heading_deg`, `ground_speed_mps`, `climb_rate_mps` | 90.0, 200.0, 0.0 | course clockwise from north, horizontal speed, vertical rate |
| `singer_step_s` | 0.1 | the Singer leg's grid (D53) |
| `legs` | seven tables, §2.1 | keys `duration_s`, `turn_rate_degps`, `acceleration_mps2`, `climb_rate_mps`, `sigma_acceleration_mps2`, `acceleration_correlation_time_s` |

### 3.3 Filters, `[consistency]`

| Key | Value | Why |
| :--- | :--- | :--- |
| `n_trials` | 200 | 006's trial count; it sets the consistency interval (§3.4) |
| `filters` | `["cv", "cv_agile", "singer", "imm"]` | |
| `linearisation` | `"taylor"` | the EKF; range rate is nonlinear in the state |
| `sigma_acceleration_mps2`, `acceleration_correlation_time_s`; `agile_sigma_acceleration_mps2`; `singer_sigma_acceleration_mps2`, `singer_acceleration_correlation_time_s` | 0.5, 1.0; 6.708204 (τ 1.0); 3.0, 5.0 | σ (m/s²), τ (s) and q = 2σ²τ (m²/s³) of the quiet CV: 0.5, 1, 0.5 (011's quiet mode); the agile CV: 6.708204, 1, 90, the Singer leg's 2 · 3² · 5; the Singer filter and the IMM's Singer mode: 3, 5, matched to leg 5 (CWNA-equivalent q 90 for long steps) |
| `sojourn_time_s` | [30.0, 120.0] | IMM: mean stay in the CV and Singer modes. Against [60, 120] over the same 20 runs it lowers the random manoeuvre's NEES per degree of freedom from 1.10–1.36 to 1.04–1.25, its peak from 1.45–2.43× to 1.26–2.00×, and the overconfident scans over the flight from 11–21 to 9–20, for a first-cruise error 0.1 % higher (D56) |
| `initial_position_sigma_m`, `initial_velocity_sigma_mps` | 100.0, 10.0 | the cue's spread; acceleration's is the Singer σ |
| `consistency_probability`, `gate_probability` | 0.99, 0.99 | the NEES interval; the χ²(4) gate |
| `cruise_legs`, `manoeuvre_legs` | [0, 2, 4, 6], [1, 3, 5] | the legs the paired checks read; the first cruise leg is the only one before any manoeuvre |

The IMM's CV mode carries the three accelerations it lacks at zero mean and the Singer σ
(`absent_sigma`, tracker-001 D27; [7] eq. (10)). Its new tracks start at `imm.initial_probability`,
the chain's stationary probabilities (each sojourn time over their sum), 0.2 and 0.8 here. Every cue
at t = 0 is the truth plus σ₀ times one standard-normal draw per trial (§5), in Singer-layout order
`[x, ẋ, ẍ, y, …]`, each filter taking its columns by name: all start from one draw, consistent.

### 3.4 Derived budgets

Computed in the prototype, quoted verbatim.

| Quantity | Value |
| :--- | ---: |
| Turn radius at 260 m/s and 1°/s; centripetal acceleration | 14 896.90 m; 4.537856 m/s² |
| Climb ramp in the turn; height gained | 0.055556 m/s²; 225.0 m |
| Level-off ramp; height gained | −0.125 m/s²; 100.0 m |
| CWNA (q = 2σ²τ) against Singer: position variance, \|Q₁₁ − Q₁₁ᶜ\| / Q₁₁ᶜ (ᶜ CWNA's), at T/τ = 0.1, 1, 10, 100 | 0.9986, 0.9103, 0.2685, 0.0297 |
| NEES interval, 99 % two-sided: 6 dof N = 200; 9 dof N = 200 | [5.3878, 6.6497]; [8.2460, 9.7915] |
| χ²(4) 99 % gate | 13.2767 |
| False-alarm bounds' volume; `false_alarm_density(5.0, bounds)` | 1.842326e+08 m rad² m/s; 2.713960e−08 per (m rad² m/s) per scan |
| V2 over 200 × 311 = 62 200 target-scans: detections, 99 % and 99.9 % intervals | mean 55 980, sd 74.820; [55 787, 56 172]; [55 733, 56 225] |
| V2 false alarms, 99 % and 99.9 % intervals | mean 311 000, sd 557.674; [309 564, 312 437]; [309 167, 312 837] |
| V2 over three scans (600 target-scans), 99.9 %: detections; false alarms | [515, 563]; [2821, 3182] |

### 3.5 Mathematical contracts

State per axis `[p, v, a]`, axes interleaved, named as `ConstantAcceleration` names them:
`[x_m, xdot_mps, xddot_mps2, y_m, ...]`. α = 1/τ, x = αT.

| Contract | Statement |
| :--- | :--- |
| Singer dynamics | ȧ = −α a + w, w white with intensity 2ασ², so a is stationary with variance σ² and autocorrelation σ² e^{−α\|t\|} [2] §2.1, the text before eq. (5), and eq. (5) |
| F | `[[1, T, (x − 1 + e^{−x})/α²], [0, 1, (1 − e^{−x})/α], [0, 0, e^{−x}]]` [2] eq. (7) |
| Q | σ² times `g11/α⁴, g12/α³, g13/α², g22/α², g23/α, g33` with g11 = 1 − e^{−2x} + 2x + (2/3)x³ − 2x² − 4x e^{−x}; g12 = e^{−2x} + 1 − 2e^{−x} + 2x e^{−x} − 2x + x²; g13 = 1 − e^{−2x} − 2x e^{−x}; g22 = 4e^{−x} − 3 − e^{−2x} + 2x; g23 = (1 − e^{−x})²; **g33 = 1 − e^{−2x}** [2] eq. (8). The paper prints q₃₃ = σ²(1 − e^{−2αT})/α, whose units are wrong; the stationary variance requires q₃₃/(1 − e^{−2αT}) = σ² |
| Series below x = 0.5 | g11, g12, g13, g22 and F₁₃'s x − 1 + e^{−x} cancel as x → 0: g11's closed form is off by 1.1e+14, relative, at x = 10⁻⁶ and by 7.9e−10 at x = 0.05. Below x = 0.5 each is its power series, 16 terms from its leading power: g11 = Σ_{n≥5} (−1)^{n+1}(2ⁿ − 4n)xⁿ/n!; g12 = Σ_{n≥4} (−1)ⁿ(2ⁿ − 2n − 2)xⁿ/n!; g13 = Σ_{n≥3} (−1)^{n+1}(2ⁿ − 2n)xⁿ/n!; g22 = Σ_{n≥3} (−1)^{n+1}(2ⁿ − 4)xⁿ/n!; x − 1 + e^{−x} = Σ_{n≥2} (−x)ⁿ/n!. g23 and g33 use `expm1`. The leading terms are [2] eq. (9). Worst relative error over x in [10⁻⁸, 50] against 60-digit arithmetic: 1.1e−13 |
| Leg kinematics, horizontal | Heading ψ clockwise from north, h(ψ) = (sin ψ, cos ψ). Straight: p = p₀ + (v₀τ + bτ²/2) h(ψ₀), velocity (v₀ + bτ) h(ψ₀), acceleration b h(ψ₀), b = `acceleration_mps2`. Turn: ψ = ψ₀ + ωτ, p = p₀ + (v/ω)(cos ψ₀ − cos ψ, sin ψ − sin ψ₀), velocity v h(ψ), acceleration vω(cos ψ, −sin ψ). The arithmetic is today's `Arc._move`'s and `state`'s, kept operation for operation (D54) |
| Leg kinematics, vertical | The climb rate goes from c₀ to the leg's `climb_rate_mps` c₁ at constant vertical acceleration (c₁ − c₀)/D over the leg's duration D; `None` holds c₀. z = z₀ + c₀τ + (c₁ − c₀)τ²/(2D) |
| Singer leg | On each ENU axis, x_{k+1} = F(h) x_k + L w_k, L the lower Cholesky factor of Q(h) (L Lᵀ = Q(h)), w_k ~ N(0, I₃), on a grid h = D / ⌈D / `singer_step_s`⌉, from the state the leg starts in (acceleration included). Draw order: one `(n_steps, 3, 3)` standard-normal block (step, axis, component). Computed as a_{k+1} = e^{−αh}a_k + u₃, v_{k+1} = v_k + F₂₃a_k + u₂, p_{k+1} = p_k + h v_k + F₁₃a_k + u₁, u = L w (D53) |
| Between grid points | The conditional mean given both neighbours, m(s) = F(s)x_k + Q(s)F(h − s)ᵀQ(h)⁻¹(x_{k+1} − F(h)x_k), from the joint Gaussian of x(s) and x(h) given x_k. It equals x_k at s = 0 and x_{k+1} at s = h, and it is kinematically consistent (its velocity is its position's derivative), since conditional expectation commutes with the integrals that link p, v and a |
| After a leg | A Singer leg hands on heading atan2(v_e, v_n), ground speed hypot(v_e, v_n) and climb rate v_u. After the last leg the aircraft flies straight on at its last velocity and zero acceleration. Before `start_time_s` every value is NaN |
| Observation | z = h(x) + n, h = `RangeAzimuthElevationRangeRate.predicted_measurement` (`SphericalMeasurement` in tracker-001; range, azimuth clockwise from north in [0, 2π), elevation, range rate positive receding), n ~ N(0, diag(σ_r², σ_az², σ_el², σ_ṙ²)); azimuth wrapped after the noise, elevation not clipped. Detection by `detect` (`simulate/plot.py`) with one group per scan |
| False alarms | Count ~ Poisson(`n_false_alarms_per_scan`) per scan, each uniform over the box of `false_alarm_bounds`. `false_alarm_density` = count mean / Π(high − low), per unit of the components' product (m rad² m/s here) per scan: the λ that `Tracker(clutter_density=...)` and `Scan.clutter_density` take. On a (range, azimuth) annulus it is `ClutterComponent.density_per_m_rad` |
| Scans and legs | Scan k is at t = k s. Its leg is the one whose interval [start, end) holds t, and the last leg for t at or after the last leg's end (t = 310 s here). Scan 0 updates the cue and is not scored; every statistic below runs over scans 1 to 310 |
| NEES and overconfidence | ε_i,k = e_i,kᵀ P_i,k⁻¹ e_i,k on (x, ẋ, y, ẏ, z, ż), after the update at scan k (after the prediction alone at a missed scan); ε̄_k its mean over all N trials; [r₁, r₂] = `consistency_interval(6, N, 0.99)` (χ²(6N)/N quantiles). Scan k is **overconfident** when ε̄_k > r₂. A leg's **peak ratio** is max ε̄_k / r₂ over its scans, and its **NEES per degree of freedom** is the mean of ε̄_k over its scans divided by 6: 1 is consistent, below 1 conservative, above 1 overconfident |
| Gate miss | The aircraft's own measurement fails the gate when its NIS against the filter's (for the IMM, the mixture's) predicted measurement exceeds `chi_square_gate_threshold(0.99, 4)` = 13.2767; counted over the trials detected at each scan |
| RMSE | Position and velocity root-mean-square error of a leg: the root of the mean of \|e_p\|² and \|e_v\|² over all trials and the leg's scans, missed scans included |

### 3.6 Output schema

A 012 run writes these three (`--no-figures` drops the PNG), no `truth.csv` (the geometry of IQ,
in-phase and quadrature sample, runs).

| File | Content |
| :--- | :--- |
| `consistency.csv` | One row per filter per scan: `filter` (`cv`, `cv_agile`, `singer`, `imm`), `scan`, `time_s`, `leg` (zero-based), `nees_mean` (ε̄_k), `nees_low`, `nees_high` (r₁, r₂), `overconfident` (0/1; empty at scan 0), `position_rmse_m`, `velocity_rmse_mps` (over the trials at that scan), `n_detected`, `gate_miss_fraction` (over the trials detected at that scan), `singer_mode_probability` (the IMM's mean over trials; empty for the others) |
| `flight.csv` | Trial 0's truth, one row per scan: `scan`, `time_s`, `leg`, `x_m`, `y_m`, `z_m`, `xdot_mps`, `ydot_mps`, `zdot_mps`, `xddot_mps2`, `yddot_mps2`, `zddot_mps2` (ENU, the state's names), and the noiseless `range_m`, `azimuth_deg`, `elevation_deg`, `range_rate_mps` (slant, positive receding, not halved: no bistatic route). Not the "Trajectory input" format, which is a recorded path |
| `consistency.png` | Top: ε̄_k of each filter against time, log scale, the band [r₁, r₂] shaded and the leg boundaries marked. Middle: the IMM's mean Singer-mode probability. Bottom: trial 0's height and speed |

## 4. Core Decisions

### 4.1 D51 — `Singer` is a new motion model in `tracking/motion.py`

Singer's acceleration, per axis, is a first-order Gauss–Markov process, exponentially correlated
over τ. `Singer(axes="xyz", sigma_acceleration_mps2=1.0, acceleration_correlation_time_s=20.0)`, the
defaults MATLAB's, is a `MotionModel`: `transition` is F x, `jacobian` F and `process_noise` Q,
batched over states and steps like `ConstantAcceleration`'s, whose layout names it shares, so a CV
mode's layout lies inside it and the two make an IMM with `absent_sigma` for the three
accelerations. It beat a `_PolynomialMotion`, as `ConstantVelocity` and `ConstantAcceleration` are,
whose tables hold coefficients times powers of T and cannot hold e^{−αT}. Q is §3.5's closed form
with its series, exact to 1.1e−13 at every step; it beat quadrature (Stone Soup integrates
numerically) and a matrix exponential at run time, which add a tolerance or a cost for no accuracy
(inferred; the test uses the exponential as an independent route, A1). σ and τ are the parameters,
as in Pulford and MATLAB and as in the CV models' q = 2σ²τ, not Stone Soup's q = 2ασ² and α.

### 4.2 D52 — A `Trajectory` is set by heading, ground speed and climb rate

The widened `Trajectory(start_time_s, position_enu_m, heading_rad, ground_speed_mps, legs=(), *,
climb_rate_mps=0.0, rng=None, singer_step_s=0.1)`; `state(time_s)` returns position, velocity and
acceleration, each `(..., 3)`. `Leg(duration_s, turn_rate_radps=0.0, acceleration_mps2=0.0,
climb_rate_mps=None, sigma_acceleration_mps2=0.0, acceleration_correlation_time_s=20.0)`, beside it
in `trajectory.py`, gains the last three fields. Against today's `Arc`:

- **Stays:** `start_time_s`, `heading_rad`, `legs`; `Leg`'s three fields; the refusals of
  a duration not finite and > 0, a leg that turns and accelerates, a start not finite, a speed below
  0 and a leg that decelerates past a stop (`ValueError` naming the leg); the chain of leg starts;
  the horizontal arithmetic (D54); NaN before the start; straight on after the last leg.
- **Changes:** `__all__` names `Trajectory`; `position_m` becomes `position_enu_m` (east, north,
  up), its "2-D position" check three components; `speed_mps` becomes `ground_speed_mps`; `state`
  returns acceleration too, three components. Both renames are open for the owner: with a climb
  rate, "speed" and a 2-D position no longer say what they hold; no code reads them by name.
- **Added:** keyword-only `climb_rate_mps`, `rng`, `singer_step_s`; `Leg.kind`, `"straight"`,
  `"turn"` or `"singer"` (σ > 0); `_move`'s vertical part beside the horizontal; Singer legs (D53),
  which refuse any deterministic setting.

The start is a heading, not a velocity vector, which cannot hold a heading at zero speed: scenario
011's helicopter `HE` hovers for 90 s, then accelerates along 120°. The heading form borrows MATLAB
`waypointTrajectory`'s vocabulary (`Course`, `GroundSpeed`, `ClimbRate`), not its waypoint form, and
matches how the legs are written (a turn rate is the heading's, an acceleration is along it).

The climb rate changes over a leg at constant vertical acceleration; it beat a step, an infinite
acceleration that `state` cannot report and no motion model's Q holds (a short leg gives a near-step
when one is wanted). The choice is for a finite, reported acceleration, not to protect the filters:
with 0.1 s legs in place of the two ramps (5 m/s steps, 100 trials) the Singer filter stayed below
its bound on every leg and the IMM's peaks matched the ramped flight's (2.00× against 2.01× on the
random manoeuvre, 1.09× in the turn both).

### 4.3 D53 — A Singer leg is drawn once, on a grid, and continues the state

`Trajectory` raises without an `rng` when a leg is Singer, and draws the whole leg at construction.
It beat a draw per `state` call: drawn once, `state` is a pure function of time and two calls agree.
The leg starts from the state the previous leg ended in, acceleration included, because an
aircraft's acceleration does not jump. It beat a stationary draw of the first acceleration, measured
on 100 trials: the Singer filter was unaffected (peak 0.93× against 0.96× the bound on the random
manoeuvre), and the IMM's onset excursion grew from 8 to 11 scans and its peak from 2.01× to 2.28×.
Continuity holds only at a Singer leg's start: at its end the next leg's acceleration takes over at
once (zero here, at t = 280 s), as at the end of any deterministic manoeuvre, and the IMM and the
Singer filter were overconfident at that scan in 3 and 1 of 20 runs. The grid draw is exact in
distribution at grid times (A7); between them the bridge mean of §3.5 is continuous and
kinematically consistent (A8). No Python loop: F is upper triangular, so the acceleration is a
first-order recursion of its noise (`scipy.signal.lfilter`, coefficient e^{−αh}) and velocity and
position are running sums (`np.cumsum`); this equals the step-by-step recursion to 1.3e−14.

### 4.4 D54 — `Arc` widens into the 3-D `Trajectory`; 011's level trajectories reproduce bit for bit

One class holds every closed-form path: 012 widens `Arc` into the 3-D `Trajectory` (tracker-001 §2),
and 011's trajectories are its level case (height 0, climb rate 0, no Singer leg). Their east and
north position and velocity stay the same floats, because `_move`'s and `state`'s horizontal
arithmetic (the velocity from speed and heading, τ from the leg's start, the `searchsorted` leg
lookup) is kept operation for operation and the vertical part added; a generator written afresh from
§3.5's formulas is not (one differed by up to 2.9e−11). It beat a new 3-D class with `Arc` as its
ground-plane view: two names for one path. 011's code changes its call shape, not a number:

- `_arc_target` builds `Trajectory(start, (east, north, 0.0), heading, speed, legs)`; 011's TOML
  keys stay (`name`, `kind = "arc"`, `class`, `start_time_s`, a two-component `position_enu_m`,
  `heading_deg`, `speed_mps`, `repeat`, and `legs` of `duration_s`, `turn_rate_degps`,
  `acceleration_mps2`); `ArcTarget` keeps its fields, its `arc` now a `Trajectory`;
- `simulate.plot._beam_crossing`, `verify/multitarget.py` (positions, `.legs`, `.start_time_s`),
  `tests/test_simulate_plot.py`, `tests/tracking/test_imm.py` (it unpacks two values),
  `tests/tracking/test_hypotheses.py` and the truth at a scan (the one-tracker PR's builder, today's
  `scan_tracker.py`) take the first two components of `state`'s position and velocity;
- `tests/test_trajectory.py`'s five tests, `trajectory.py`'s own doctest, `test_hypotheses.py` and
  `tests/tracking/test_separation_sweep.py` (each builds a two-component position) take the new
  signature, their expected values unchanged.

Measured, not argued (A5): the prototype's 3-D class gave today's values bit for bit at 26 400 times
from −20 s to 1300 s on all 45 trajectories (`crossing` 12, `cst_sweep` 2, `manoeuvre` 5,
`terminal_dense` 26). The PR reruns that once against the old class before replacing it, and every
011 row of `fingerprints.csv` (six) keeps its existing values.

### 4.5 D55 — `observe` draws a sensor's scans of one trajectory

`observe(trajectory, time_s, *, sensor_enu_m, sigma_range_m, sigma_azimuth_rad, sigma_elevation_rad,
sigma_range_rate_mps, detection_probability, n_false_alarms_per_scan=0.0, false_alarm_bounds=None,
rng) -> tuple[Observation, ...]`, in `simulate/plot.py` beside the `detect` it calls, takes the scan
times `(n_scans,)` and returns one `Observation(time_s, measurements (n_meas, 4), from_target
(n_meas,))` per scan, the aircraft's row first when detected. Batched over scans, in this draw
order: `detect`'s n_scans uniforms (one group per scan), the detected scans' noise
`(n_detected, 4)`, the Poisson counts `(n_scans,)`, then all false alarms' uniforms `(total, 4)`.
The Poisson block is drawn whatever the mean (all zeros at a zero mean), and the uniform block is
then empty. `false_alarm_bounds` maps each of the four component names to `(low, high)`, required
when the mean is positive; `false_alarm_density(n_false_alarms_per_scan, bounds)`, beside it,
derives the density: false alarms are a count per scan over stated bounds, not a rate. `observe`
uses `detect` and beat `measure`, which places an unresolved group's centroid in range and azimuth
only, while one trajectory has no group; widening `measure` to four components would change 011's
draws. A scan before the start returns an `Observation` with no aircraft row, only its false alarms
(none in V1); no scan of either run is before the start, at t = 0 (A10 tests it).

### 4.6 D56 — Consistency is judged one-sided: leg means, peaks and the flight

**For the user guide.** The standard two-sided test (§3.5, `consistency_interval`) fails on the low
side whenever the truth has less process noise than the model, as on every deterministic leg: the
quiet CV's trial-mean NEES in the first cruise has median 3.89 (seed 20261113, V1) against an
interval [5.39, 6.65]. That is conservatism, not a fault. The fault that loses a target is the high
side, so the paired checks are one-sided; the two-sided test is kept where the truth follows the
model exactly (A9).

Each leg is judged by its NEES per degree of freedom (§3.5), which averages over the leg's scans and
so moves by a few per cent between seeds; it beat a count of overconfident scans, which moves by half
(the random manoeuvre's ran from 9 to 14 of 30 over 20 runs). The peak ratio, the flight's
overconfident fraction and the gate misses are kept beside it. The IMM's excursions are explained,
not tuned away; over the 20 runs its overconfident scans fall:

- at the random manoeuvre's onset, t = 252 to 264 s, 8 to 13 scans: the acceleration grows from
  near zero over a few τ, and in every run the mean Singer-mode probability passes 0.5 four scans
  after the onset;
- **For the user guide.** Late in the turn, t = 189 to 196 s, 0 to 6 scans: the centripetal
  acceleration lies 84° to 90° from the line of sight, where only the 1 mrad angles see it (22° at
  the turn's start, where the range rate does);
- later in the random manoeuvre (t = 265 to 279 s, 0 to 3 scans), and at its end (D53);
- with sojourn times [60, 120], also at the acceleration leg's onset (t = 61 to 62 s) in 10 of 20
  runs; [30, 120], which switches to the Singer mode sooner, never did (§3.3).

The filters take the aircraft's own measurement (`from_target`) and none when missed: association by
truth label, so NEES measures the motion model alone, not association errors (§4.8); false alarms
are drawn and counted, never associated. The trials are rows of one `TrackBank` per filter, in
chunks (the prototype used 25), so `innovate`'s all-pairs scoring stays at chunk² pairs a scan.

### 4.7 D57 — The motion and measurement split is done; the docstring gains its numbers

The split D57 asked for is in place: `tracking/motion.py` holds `Coordinate`, `CoordinateLayout`,
`check_covariances`, `MotionModel`, `ConstantVelocity`, `ConstantAcceleration` and `ConstantTurn`,
and `tracking/measurement.py` the measurement models. It beat one module, which would pass R10's 800
lines (inferred, as tracker-001 D57 says). `Singer` (~120 lines) takes `motion.py` from 476 lines
past R10's 500-line warning, under 800. Its docstring already says `white_noise = "continuous"`'s Q
is exact for any step and q = 2σ²τ matches Singer's only for steps long against τ; 012 adds §3.4's
CWNA row, the position entry, the largest: 27 % of CWNA's at T = 10τ and 3 % at 100τ (cross and
velocity 0.1900 and 0.1500 at 10τ).

### 4.8 Deliberately not built

| Not built | Why |
| :--- | :--- |
| Several trajectories in one `observe`, with merging | Resolution of nearby echoes is `simulate.plot.resolve`'s, at plot level (011); one target needs none |
| A Pd that depends on SNR or range | No Swerling Pd function exists yet (CLAUDE.md); MATLAB's reference-range Pd waits for it |
| False alarms non-uniform in the measurement box | A clutter map with structure is `ClutterComponent`'s, in (range, azimuth) |
| A Singer leg with its own σ per axis, or horizontal only | Singer's model is one σ and τ per axis, the same on every axis; the filter's mode is too |
| `SingerApproximate` (Stone Soup) or the small-T form as a model | The series of §3.5 gives the exact Q to 1.1e−13 at every step; an approximation would be a second implementation |
| A coordinated-turn mode beside the Singer mode | The IMM needs one mode's layout to hold every other's; `ConstantTurn` has no z or acceleration, `Singer` no turn rate |
| An end-to-end tracker in clutter (global nearest neighbour, GNN, or joint probabilistic data association, JPDA) on this flight | Association in clutter is scenario 011's subject; here it would mix association errors into the NEES |

### 4.9 Workstream boundary

This scenario claims each module of §5's seven steps with its tests (`tracking/test_motion.py`,
`test_trajectory.py`, `test_simulate_plot.py`); D54's 011 callers and tests; and the files below. It
reads and never edits `tracking/{filters,imm,metrics,association,measurement}.py`,
`simulate/plot.py`'s other existing functions, and scenario 011's configs.

```
spec/scenario-012-manoeuvring-profiles.md   (deleted by the implementing PR)
docs/README.md (a Scenarios row); CLAUDE.md "Where things are" (Singer, Trajectory, observe,
  false_alarm_density); docs/user-guide/06-tracking.md, README.md (Arc -> Trajectory)
src/radar_forge/verify/stepper.py           (docstring: the stage's keys)
spec/data-001-formats.md (run-directory listing, figures list, consistency.csv, flight.csv);
  spec/tracker-001.md (already amended; the implementing PR points its references to this spec's
  D numbers at the code, since this spec is deleted)
```

## 5. Build Sequence

| Step | Module | Lines after | Notes |
| :--- | :--- | ---: | :--- |
| 1 | `tracking/motion.py` + `Singer` | ~600 | F, Q, series; the docstring numbers of D57; A1 to A4 first, against `decimal` and `scipy.linalg.expm` |
| 2 | `trajectory.py` | ~290 | `Leg`'s new fields; `Arc` widened into the 3-D `Trajectory`, 011's callers taking two components (D54); A5, A6 before the Singer leg; then A7, A8, and A9 on `filters`' own functions |
| 3 | `simulate/plot.py` + `Observation`, `observe`, `false_alarm_density` | ~560 | A10 to A12. Past R10's 500-line warning, under its 800, as `motion.py` is; architecture-002 keeps them here. If the owner wants it under the warning, they go to a module of their own (open) |
| 4 | `settings/`, `scenario.py` | +~100; ~660 before PR 4 | `ObservationSettings`, `ProfileTarget`, `ConsistencySettings`; `_observation_level` dispatched on `[observation]`, as `[sensor]` dispatches today; `Scenario` gains `observation`, `profiles`, `consistency` |
| 5 | `verify/track_consistency.py` (new), `verify/__init__.py` | ~350, +2 | the `track_consistency` stage after `doa` in run order; A13 to A18 |
| 6 | `figures.py` | ~520 | `render_consistency` |
| 7 | configs, `regen_golden.py`, `fingerprints.csv` | — | A19: `FINGERPRINT` gains `cv_nees_mean` and `imm_nees_mean`, each filter's ε̄_k averaged over the scored scans run (scans 1 and 2 of the three-scan run). The PR rebases on whichever sibling scenario PR changed `FINGERPRINT` first and regenerates `fingerprints.csv` once on top; every 011 row's existing values stay unchanged and its two new cells are `nan`, which `regen_golden.py` writes and `_golden()` reads. `FAST_SCANS` lists both 012 configs at 0, so their three scans and fingerprint run in the slow tier only (why: Cost, below) |

Step 1 is today's 476 lines plus ~120; steps 2 and 3 split, by inference, the prototype's ~420
for both (one module, with the dropped `Arc` view) over today's 123 and 461; the rest predate the
clarity pass. Specs 008 and 007 also widen `scenario.py`; architecture-002's ledger keeps the total.

**Random streams.** Trial i's truth draws from `default_rng([seed, 0, i])` (its Singer leg's one
block, §3.5), its observations from `default_rng([seed, 1, i])` (one batched `observe` over the 311
scan times, D55's order), and the cues (each filter's starting estimate) from
`default_rng([seed, 2]).standard_normal((n_trials, 9))`, Singer-layout order (§3.3). Every Monte
Carlo value of §2.1 and A13 to A18 was drawn from exactly these streams, so an implementation that
follows them reproduces the seed-20261113 values to roundoff.

**Cost** in the prototype, on a shared machine, per run of 200 trials over 311 scans: truth 2.1 to
4.5 s, the batched `observe` 3.5 to 8.5 s, the filters 7 to 21 s (quiet CV), 7 to 22 s (agile CV),
18 to 46 s (Singer) and 40 to 126 s (IMM). Three scans at 200 trials cost 5.15 s (2.36 s building
the trajectories, which the small NumPy calls of seven legs dominate, and 2.50 s for the filters),
too much for the fast suite's 10 s over every config; hence `FAST_SCANS = 0`, and the fast suite
keeps the unit tests not marked `slow`.

## 6. Acceptance Criteria

The Where column names each test; `[verify]` tables run in `tests/test_scenarios.py`. Monte Carlo
items state trials and interval, use fixed seeds and are `slow`. "Measured" quotes seed 20261113
and, in brackets, the range over seeds 20261113, 20261114 and 1 to 8 (10 runs a variant, 20 in all).
A1's and A3's residuals are machine-precision values that vary with the platform.

Both configs' `[verify]` hold `stages = ["track_consistency"]` and the thirteen keys of A13 to A18's
Bound column, each read per leg or over the flight as its criterion says. A leg key is judged when
the run holds every scan of each leg it reads, a flight key when it holds the whole flight, and the
count key always, its interval computed for the scans run. So the three-scan run (scans 0 to 2,
inside leg 0) judges only `count_interval_probability`, in both variants (in V1, every target-scan
against [600, 600] and no false alarm against [0, 0]); every other key is printed unchecked, as
`multitarget` does, and the run still records a check, as
`test_three_scans_pass_every_check_they_reach` requires.

| # | Criterion | Bound | Measured | Why that bound | Where |
| :--- | :--- | :--- | :--- | :--- | :--- |
| A1 | Singer Q at MATLAB's `singerProcessNoise` examples (printed to 4 dp; the 10-digit values are the closed form's, which round to them): τ 20 s, T 1 s, σ 1 → 0.004863557, 0.0120918768, 0.0158558056, 0.0321119868, 0.0475713807, 0.095162582; τ 10 s, T 2 s → 0.2868483531, 0.3508411109, 0.2187652733, 0.4602966276, 0.3285853988, 0.329679954. F at MATLAB's printed `singer` example, τ 20 s, T 1 s, [2, 5, −2] → [6.0165, 3.0492, −1.9025]. A computed pin, not printed: τ 20 s, T 5 s, F₁₃ 11.5203132286, F₂₃ 4.4239843386, F₃₃ 0.7788007831 | printed 4 dp to ±5e−5; the pin `rtol=1e-12`; Q `rtol=1e-12` elementwise against Q = M₂₂ᵀM₁₂, M = `expm`(T [[−A, 2ασ² b bᵀ], [0, Aᵀ]]) (Van Loan's block exponential [8]), A = [[0, 1, 0], [0, 0, 1], [0, 0, −α]], b = (0, 0, 1)ᵀ, at (τ, T) = (20, 1), (5, 1), (5, 0.3) | F [6.0164604, 3.04917698, −1.90245885]; expm 1.0e−15, 4.5e−16, 2.6e−16 | the closed form and the block exponential are independent routes to one Q | `test_motion.py` |
| A2 | Series switch: every g and F₁₃ against 60-digit `decimal` arithmetic over x in [10⁻⁸, 50], 4000 log-spaced points and both sides of x = 0.5 | relative ≤ 1e−12 | 1.09e−13 (g11), others ≤ 1.2e−14 | the closed form alone is off by 1.1e+14 at x = 10⁻⁶ | `test_motion.py` |
| A3 | Semigroup and limits: F(2T) = F(T)²; Q(2T) = F(T)Q(T)F(T)ᵀ + Q(T); Q(0) = 0; Q₃₃/(1 − e^{−2αT}) = σ²; CWNA's position-variance gap at T/τ = 10 and 100 | `rtol=1e-12` (the first, second and fourth); exact (Q(0)); 0.2685 and 0.0297 to 4 dp | 2.2e−16; 4.9e−16; 0; ≤ 2.2e−16 at five settings | the identities that define a discretisation; the gap is D57's docstring number | `test_motion.py` |
| A4 | `InteractingMultipleModel((ConstantVelocity("xyz"), Singer("xyz", 3, 5)), (30, 120), absent_sigma)` builds with the Singer layout as union and `initial_probability` (0.2, 0.8) | constructs; union names equal `Singer`'s | — | D51 | `test_motion.py` |
| A5 | The widened `Trajectory`'s east and north position and velocity equal today's `Arc`'s on the 45 trajectories of 011's four configs that have them, at 26 400 times; 011's fingerprints unchanged | bit for bit, once in the PR; the existing values of `fingerprints.csv`'s 011 rows unchanged, `rtol=1e-9` | max difference 0.0 over 4 752 000 values | D54: the goldens are the guarantee | PR check; `test_scenarios.py` |
| A6 | Closed-form legs: turn 72 m/s, 3°/s, 30 s from (0, 0) heading north → (1375.098708, 1375.098708) m, (72, 0) m/s, R 1375.0987083; east 100 m/s, +3 m/s², 20 s → 2600 m, 160 m/s; from (0, 0, 1000) m heading north at 72 m/s, a 3°/s turn climbing to 5 m/s over 30 s then 10 s straight → z 1075 m, 1125 m; `HE` at 120 s → (2379.422863, 350.0) m, (51.961524, −30.0) m/s; NaN before the start | `rtol=1e-12` (`atol=1e-9` m on zeros) | as stated | closed forms | `test_trajectory.py` |
| A7 | Singer leg law: 20 000 draws, draw i from `default_rng([20261113, i])`, of a 40 s leg (σ 3, τ 5) from (0, 0, 5000) m heading north at 200 m/s, unaccelerated; per axis, end mean F(D)x₀ and covariance Q(D). z of a mean: (x̄ − m)/√(Q_ii/n); of a covariance entry: (S_ij − Q_ij)/√((Q_ii Q_jj + Q_ij²)/(n − 1)), S the sample covariance (ddof 1) | every z-score ≤ 4 | max \|z\| 2.05 (means), 2.90 (covariances); end sd 1138.23 m, 54.09 m/s, 3.0 m/s² | 27 z-scores; 4σ leaves room without hiding a wrong Q. `slow` | `test_trajectory.py` |
| A8 | Grid and bridge, the same leg after a 10 s cruise: state at grid times equals the draw; position and velocity continuous; dp/dt − v by central differences on a 1 ms grid (`np.gradient`) inside the leg; acceleration continuous into the leg | 1e−9 m; steps ≤ v·1 ms + 1e−6; ≤ 1e−4 m/s | 9.1e−13 m; 0.2000 m at 200 m/s; 1.1e−5 m/s (a forward difference gives 3.4e−3 and fails) | D53 | `test_trajectory.py` |
| A9 | Matched model: a Singer Kalman filter (KF) on a Singer-only trajectory (one 200 s leg from (−20, 30, 8) km heading east at 200 m/s, unaccelerated), scans every 1 s, scan 0 updating the cue and scans 1 to 200 scored, 9-dof NEES over 200 trials. Truth trial i from `default_rng([seed, 7, i])`, measurement noise from `default_rng([seed, 8])`, cue truth + σ₀ w with σ₀ = (100 m, 10 m/s, 1e−3 m/s²) per axis and w from `default_rng([seed, 9])`. Linear x, y, z at 20 m (KF); the spherical V1 measurement (EKF) | ≥ 0.95 of 200 scans inside [8.2460, 9.7915] | 0.980 linear, 0.980 spherical [0.970–0.990, 0.975–0.990 over 5 seeds]; mean of ε̄_k 9.11, 9.19 [8.95–9.11, 9.01–9.19] | the analytic consistency check of A1 and A7 together: generator, model and filter test one another; ≥ 0.95 against an expected 0.99 for scans correlated in time. `slow` | `test_trajectory.py` |
| A10 | Noiseless `observe` of the point (3000, 4000, 12 000) m moving (30, −40, 60) m/s; Pd 0 gives no row; a scan before the start gives none | equals `predicted_measurement`: [13 000, 0.643501, 1.176005, 50.0] (azimuth 36.869898°, elevation 67.380135°) | exact; 0 rows; 0 then 1 row | one h(x) for generator and filter | `test_simulate_plot.py` |
| A11 | `observe` statistics: one batched call over 20 000 scans at t = 0, `default_rng(20261113)`, Pd 0.9, 5 false alarms per scan in V2's bounds | detections in the 99 % binomial interval [17 890, 18 109]; false alarms in the Poisson [99 186, 100 815]; whitened noise variances within 4 × 0.0105 of 1; false alarms' scaled means within 4 × 0.0009 of 0.5 | 18 019; 100 419; 1.0032, 1.0046, 1.0029, 0.9829; 0.4990 to 0.5008 | binomial and Poisson ground truth. `slow` | `test_simulate_plot.py` |
| A12 | `false_alarm_density`: V2's bounds and 5 a scan; the annulus 10–50 km, all azimuths, with the count 2π · 40 000 m · 1e−5 per (m rad) | 2.713960e−08; 1e−5 per (m rad), `rtol=1e-12` | 2.713960276134048e−08; 1e−05 | the annulus is 011's `ClutterComponent` density, the existing vocabulary | `test_simulate_plot.py` |
| A13 | **Baseline fails**: quiet CV on each manoeuvre leg (1, 3, 5): NEES per degree of freedom; peak ratio | `cv_leg_nees_per_dof_min = 5`; `cv_peak_nees_ratio_min = 10` | V1 12.81, 38.81, 23.97; 19.00, 58.73, 33.71 [12.66–12.81, 38.73–38.83, 23.97–26.22; 18.64–19.00, 58.36–58.94, 31.40–39.03]. V2 13.06, 40.18, 24.42; 19.37, 60.51, 34.35 [12.84–13.06, 40.14–40.22, 24.39–26.52; 19.21–19.50, 60.15–61.15, 31.79–40.36] | 2.5× below the lowest leg mean and 1.9× below the lowest peak of 20 runs. `slow` | `[verify]` V1, V2 |
| A14 | The baseline is sound in the first cruise: quiet CV's overconfident fraction on leg 0 | `cv_cruise_overconfident_fraction_max = 0.05` | 0 of 59 in all 20 runs (peak 0.90 [0.83–0.97]). Reported only: after a manoeuvre it stays overconfident for much of each cruise while its estimate recovers, 16 of 40, 29 of 40 and 30 of 31 scans of legs 2, 4 and 6 (V1) | the CV model is the truth there; 0.05 is the fraction the IMM's cruise is held to (A15) | `[verify]` V1, V2 |
| A15 | **Current succeeds**: IMM's NEES per degree of freedom on every leg; its overconfident fraction over the four cruise legs pooled (170 scans) and over the flight; its peak ratio | `imm_leg_nees_per_dof_max = 1.5`; `imm_cruise_overconfident_fraction_max = 0.05`; `imm_flight_overconfident_fraction_max = 0.1`; `imm_peak_nees_ratio_max = 3` | V1 0.67, 0.79, 0.65, 0.88, 0.68, 1.14, 0.76 [random manoeuvre 1.04–1.21, every other leg ≤ 0.88]; V2 0.65, 0.79, 0.64, 0.86, 0.64, 1.21, 0.71 [random manoeuvre 1.05–1.25, others ≤ 0.88]. Cruise 0 of 170 [≤ 1 of 170, at t = 280 s]. Flight 12 and 18 of 310 [9–16 V1, 10–20 V2]. Peak 1.58, 1.77 [1.26–1.86 V1, 1.30–2.00 V2] | leg mean: 0.25 (20 %) above the worst of 20 runs, while the quiet CV's lowest manoeuvre leg is 12.7; cruise: as the quiet CV's leg 0, pooled because the one excursion, at t = 280 s, belongs to leg 6; flight: 11 scans above the worst run's 20; peak: 1.5× the worst run's. `slow` | `[verify]` V1, V2 |
| A16 | Gate: the quiet CV's own-measurement gate misses on each manoeuvre leg; the IMM's over the flight | `cv_gate_miss_fraction_min = 0.3`; `imm_gate_miss_fraction_max = 0.02` | legs 1, 3, 5: V1 0.4213, 0.9869, 0.5128; V2 0.4557, 0.9876, 0.5232 [0.4195–0.9876; the turn 0.986–0.988]. IMM 0.0081, 0.0079 [0.0077–0.0089]: the quiet CV loses the aircraft in the turn, the IMM does not | a consistent filter misses 0.01 by design; 0.3 is 0.12 below the lowest leg. `slow` | `[verify]` V1, V2 |
| A17 | One inflated model, consistent everywhere but paying in cruise: agile CV and Singer overconfident over the flight; their leg-0 position RMSE (59 scored scans, all trials) over the IMM's; the IMM's over the quiet CV's | `single_model_overconfident_fraction_max = 0.02`; `cruise_rmse_ratio_min = 1.2`; `imm_cruise_rmse_ratio_max = 1.05` | 0 of 310 each [agile 0, Singer ≤ 2]; V1 1.446, 1.358 [1.413–1.452, 1.340–1.367], V2 1.454, 1.364 [1.421–1.466, 1.345–1.379]; 1.0014, 1.0021 [1.0012–1.0029]. Velocity, reported only: 2.496, 2.070 (V1) [2.41–2.62, 2.05–2.17 over both] | the price of covering manoeuvres with one model; the Singer filter's peak reaches 1.03× the bound, so 0.02 (6 scans) rather than 0. `slow` | `[verify]` V1, V2 |
| A18 | Counts: detections against the binomial and false alarms against the Poisson interval for the scans run; a real test only in V2, since V1 detects every scan and draws no false alarm (its intervals [n, n] and [0, 0] over any n target-scans) | inside, at `count_interval_probability = 0.999` | V2 55 967 of 62 200 (Pd 0.89979; 99.9 % [55 733, 56 225]) [55 893–56 077]; 311 766 (ratio 1.00246; 99.9 % [309 167, 312 837]) [310 183–311 766]. V1 62 200 of 62 200 and 0 | the generator's analytic law; in V1 the degenerate case that gives the three-scan run its check | `[verify]` V1, V2 |
| A19 | Fingerprints: both 012 configs' three scans recorded (slow tier, `FAST_SCANS = 0`); `FINGERPRINT` gains two columns; every 011 row's existing values unchanged, its new cells `nan` | `test_three_scans_match_the_golden_fingerprint`; `test_three_scans_pass_every_check_they_reach` | `cv_nees_mean` 5.9263 and 5.8391, `imm_nees_mean` 5.8191 and 5.7346 (V1, V2); three scans cost 5.15 s at 200 trials | the regression net D54 relies on | `test_scenarios.py` |

## References

.. [1] R. A. Singer, "Estimating optimal tracking filter performance for manned maneuvering
       targets," *IEEE Trans. Aerosp. Electron. Syst.*, vol. AES-6, no. 4, pp. 473-483, Jul.
       1970, doi:10.1109/TAES.1970.310128 (bibliographic data only).
.. [2] G. W. Pulford, "A survey of manoeuvring target tracking methods," arXiv:1503.07828, 2015,
       §2.1, eqs. (5)-(9); eq. (8) misprints q₃₃ with a factor 1/α.
.. [3] H. A. P. Blom and Y. Bar-Shalom, "The interacting multiple model algorithm for systems with
       Markovian switching coefficients," *IEEE Trans. Autom. Control*, vol. 33, no. 8, pp.
       780-783, 1988 (bibliographic; the IMM as built, tracker-001 D27).
.. [4] Y. Bar-Shalom, X. R. Li and T. Kirubarajan, *Estimation with Applications to Tracking and
       Navigation*, Wiley, 2001 (CWNA and the NEES test as `tracking/motion.py` and
       `tracking/metrics.py` cite them; not opened for this spec).
.. [5] Stone Soup, v1.9.1, https://github.com/dstl/Stone-Soup, MIT licence:
       `stonesoup/models/transition/linear.py` (`Singer`), `MultiTransitionMovable`,
       `SimpleDetectionSimulator`, `CartesianToElevationBearingRangeRate`.
.. [6] MathWorks documentation: `singer`, `singerProcessNoise`, `waypointTrajectory`,
       `fusionRadarSensor` (formerly `radarDataGenerator`, *inferred*: its page 404 on 2026-12-10).
.. [7] K. Granström, P. Willett and Y. Bar-Shalom, "Systematic approach to IMM mixing for
       unequal dimension states," *IEEE Trans. Aerosp. Electron. Syst.*, vol. 51, no. 4,
       pp. 2975-2986, 2015 (eq. (10) opened by the method check).
.. [8] C. F. Van Loan, "Computing integrals involving the matrix exponential," *IEEE Trans.
       Autom. Control*, vol. 23, no. 3, 1978 (not opened for this spec).
