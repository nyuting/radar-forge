# Tracker 001 — Tracking architecture

## Read this first

- **Problem.** Tracking needs many methods (KF, EKF, UKF; GNN, JPDA, MHT; an IMM) on several
  sensors; written one per method, each copies the Kalman equations, and the copies drift apart. A
  reader cannot find the one textbook equation, nor add a method without editing the loop.
- **Idea.** One scan loop runs over a batched bank of tracks, with one Gaussian filter whose KF, EKF
  and UKF differ only in a transform. Models, transforms, associators and initiators sit behind
  small protocols, so swapping one is one constructor argument (interchangeability): nothing branches
  on a transform's type, and a new transform is a new `Linearisation` (§3), not a new filter.
- **Parts.** A `Scan` is what one sensor measured at one time. A `TrackBank` holds every track
  as one row of its arrays; there is no `Track` class. `Tracker` owns the bank: `process(scan)`
  predicts, gates, assigns, updates and starts tracks, and returns the new bank (§2's diagram).
  Page 6's [What's in the package](../docs/user-guide/06-tracking.md#whats-in-the-package) lists
  the modules.
- **One tracker.** `Tracker` is the one scan loop; `PmbmTracker` stays beside it until decision D30
  is settled. `tracking/` imports nothing else of the package, so a function beside the tracking
  settings builds `Tracker` from `[tracking]` (§8). The refactor `refactor(tracking): one tracker`
  (planned in architecture-002, the spec of the package layout and build order) replaces the
  wrapper `scenario_tracker.py`, after that spec's PR 4 and before spec 012 (D30 and the
  one-tracker decision in §8).
- **Checks** (§7). Taylor and unscented trackers agree on a linear scene (`rtol=1e-9`, 8 scans): the
  loop cannot tell which filter it runs. MHT cut to one hypothesis and one scan back, with GNN's
  non-assignment cost, makes GNN's assignments exactly and its means to `rtol=1e-10`: an associator
  changes only the association. A one-mode IMM equals its bare filter (`rtol=1e-10`, 50 scans).
- **Next:** the one-tracker PR; spec 012 (`Singer`, 3-D truth and observations, judging by
  overconfidence); spec 020 (particle filters beside the loop), marked (012) and (020) below.
- **Built:** every name in §2 not marked (012) or (020), plus `tracking/metrics.py` and
  `clutter_map.py` (the code's names stand where they differ). No test yet for the two contracts
  above: the next tracker PR adds `test_tracking_imports_nothing_else` (§2's Dependencies) and
  `test_nothing_branches_on_a_transform_type` (§1 principle 1, §3).

## 1. Scope and principles

In scope: the loop in `tracking/` (one Gaussian filter, motion and measurement models, gating,
assignment, M-of-N confirmation, covariance-based deletion, the pipeline's interface); outside it,
the truth that tests and the stepper track and its observations; beside it, as PMBM is, particle
filters (020). Out of scope:

- random-finite-set trackers and particle filters inside the loop: the loop holds neither a Poisson
  intensity of unseen targets nor a density that is not one Gaussian (D30, D65 to D70);
- track-to-track fusion: each sensor is a model ID in one `Tracker`, so a target has one track;
- real-time operation: not yet needed, as scans are simulated or recorded; §7 budgets throughput.

1. **Interchangeability.** Any model, transform, associator or initiator can be swapped for another
   of its kind by one constructor argument; a new sensor or target needs a new model, not a filter.
   A branch on a transform's, filter's or tracker's type in the filter, tracker or `pipeline.py`
   breaks it.
2. **One implementation of each equation, and one flow**: a fix to one copy never reaches another.
3. **Names, not positions.** Code reaches a state component through `CoordinateLayout` by name
   (`"x_m"`, `"xdot_mps"`), so reordering a layout breaks nothing.
4. **Range rate is the time derivative of range, positive receding** (`spec/data-001-formats.md`
   §5); Doppler is `-rate/wavelength`. A sign slip passes every one-sign test, so tests use both.
5. **Covariances stay symmetric and positive definite**; every update symmetrises.
6. **Consistency is tested statistically**: NEES and NIS (normalised estimation error and
   innovation squared) against chi-square bounds, fixed seeds; ground truth is analytic.
7. **Readable and fast, neither traded**: the hot path is batched NumPy that still reads as the
   textbook equation, with shapes written out.

## 2. Architecture

```mermaid
flowchart LR
    P["Plots (an IQ scenario)<br/>PlotScan (a plot-level one)"] -->|make| S["Scan<br/>z, R, time, model ID"]
    S --> T["Tracker.process(scan)<br/>predict, gate, assign,<br/>update, count, start"]
    T -->|returns| B["TrackBank<br/>one row a track"]
    B -.->|its survivors: the next scan's prior| T
    subgraph swap ["Swapped by one constructor argument"]
        M["MotionModel"]
        H["MeasurementModel"]
        L["Linearisation"]
        A["Associator"]
        I["Initiator"]
        Y["LifecyclePolicy"]
    end
    swap -.-> T
```

Every arrow but *make* is built: today the wrapper `scenario_tracker.py` turns `Plots` and
`PlotScan` into `Scan`s, and after the one-tracker PR they make them. `Plots` holds one staring
scan's plots; a `PlotScan` is every plot of one rotation, with the truth behind them.

Pieces behind small protocols, close to [Stone Soup](https://stonesoup.readthedocs.io)'s cut. The
filter is functions over a bank of tracks; Stone Soup's hypothesiser is our gate.

| Piece | Types and functions | Contract |
| :--- | :--- | :--- |
| State layout | `CoordinateLayout`, `Coordinate` (`motion.py`) | names, units, periods |
| Motion model | `MotionModel`: `ConstantVelocity` (and `ConstantVelocity.bistatic_range`), `ConstantAcceleration`, `ConstantTurn`, `Singer` (012) | a layout, `transition(x, dt)`, `jacobian(x, dt)`, `process_noise(x, dt)` |
| Scan | `Scan` (`tracker.py`) | z `(n_meas, m)`, R per measurement, time, model ID, clutter density per measurement; one revisit at one time |
| Measurement model | `MeasurementModel`: `DirectStateMeasurement`, `SphericalMeasurement`, `BistaticMeasurement`; `marginal` (`measurement.py`) | layouts, `predicted_measurement(x)` = h(x), `jacobian(x)` = H |
| Truth and observations (012) | `Leg`, `Trajectory`, today's `Arc` widened to 3-D, no 2-D class (`trajectory.py`); `observe` → `Observation`, `false_alarm_density` (`plot_simulator.py`) | legs in closed form or Singer draws (an `rng`); a sensor pose, noise, Pd and false alarms over stated bounds. Never read by the tracker |
| Filter, transform | `predict`, `innovate`, `update`, `update_weighted` over a `TrackBank`; protocol `Linearisation`: `TaylorLinearisation`, `UnscentedTransform` (`filters.py`) | a motion model; a function, a mean, a covariance |
| Filter steps | `FilterSteps` (`filter_steps.py`), giving `GatedPairs` (each pair's gate and cost) and `ModelInnovations` (each offered model's innovations) | one scan's predict, gate and cost, and update, over a bank's rows: tracks, or MHT's leaves |
| IMM | `InteractingMultipleModel`; `imm_mix`, `imm_predict`, `imm_innovate`, `imm_update` (`imm.py`) | modes, their union layout, `expm(Λ T)` |
| Particle banks (020), beside the loop | `ParticleBank`, `RaoBlackwellisedBank`; `predict`, `innovate`, `update`, `effective_sample_size`, `resample`, `regularise`, `particle_moments`, `particle_mode` (`particle.py`) | a motion model's `transition` and `process_noise`; a measurement model's `predicted_measurement` and its layout's `residual`; log weights; the RB bank's per-particle Kalman step is §3's correction core on a `TrackBank` whose rows are particles |
| Gate, associator | `gate`, `chi_square_gate_threshold`; protocol `Associator`: `GreedyNearestNeighbour`, `GlobalNearestNeighbour`, `JointProbabilisticDataAssociation` (`association.py`) | NIS; a cost matrix, or log-likelihoods and clutter density for weights |
| MHT, PMBM | `TrackOrientedMHT`, `TrackTrees` (`hypotheses.py`); `GlobalHypotheses` (`global_hypotheses.py`); `ScanTerms`, `Ranking` (`extension.py`); `PmbmTracker` (`pmbm.py`) | leaves as bank rows; hypotheses per cluster, ranked by Murty's method |
| Initiator, lifecycle | protocol `Initiator`: `DirectStateInitiator`, `SphericalInitiator` (`initiation.py`); `LifecyclePolicy`, `ExistencePolicy` (`lifecycle.py`) | a prior; hits, misses, times, covariance, existence |
| Track bank | `TrackBank`, `TrackStatus`, `is_confirmed`, `TrackSnapshot` (`bank.py`) | batched means and covariances, status, counts, existence, IMM modes |
| Tracker | `Tracker`; protocols `ModelSelector`, `DetectableTracks` (`tracker.py`) | all of the above, through their protocols |

**Dependencies.** `tracking/` imports NumPy, SciPy and the private `_periodic.fold` (the guarded
half-open fold `CoordinateLayout` shares with `dsp.fold_into_period`; `SphericalMeasurement` and
`ClutterMap` still wrap inline with `np.mod`), and nothing else of the package: never `settings`,
`scenario`, `trajectory`, `plot_simulator`, `scenario_tracker`, `pipeline`, `verify`, `dsp` or
`figures`. Today `settings.py` imports from it only `hypotheses`' `CONFIRM_SCORE` and `DELETE_DROP`
(defaults of `[tracking] confirm_score`, `delete_drop`) and `scenario.py` nothing.

## 3. The filter

The KF, EKF and UKF are one algorithm, the general Gaussian filter (Särkkä 2013, ch. 6): match the
mean and covariance of the density, then apply the same Kalman correction. They differ only in how
a mean and covariance are carried through a function. The equations, with scenario 003's numbers,
are page 6's [Quantities and equations](../docs/user-guide/06-tracking.md#quantities-and-equations).

| Transform | Gives | Moments of g(x), x with mean x̂ and covariance P | Supplies H |
| :--- | :--- | :--- | :--- |
| `TaylorLinearisation` | the KF on a linear model, the EKF otherwise | mean g(x̂), covariance J P Jᵀ, J = ∂g/∂x at x̂ | yes |
| `UnscentedTransform(alpha, beta, kappa)` | the UKF | weighted sums over 2n + 1 sigma points | no |

**A new transform** (cubature, Gauss-Hermite) is a new `Linearisation`, never a new filter. It
writes two methods: `predict(motion, bank, dt_s)`, means `(n_tracks, n_state)` and covariances with
Q added, and `measure(model, bank)`, ẑ, P_xz, S without R, and H or `None`, per row. Over a
`TrackBank`, `predict` calls the linearisation's; `innovate` calls `measure`, adds R and returns ν,
S, NIS and the log-likelihood of every (track, measurement) pair (Cholesky-whitened); `update` and
`update_weighted` hand them to the correction core.

**The correction core** is one private function shared by every filter:

1. gain K = P_xz S⁻¹ by solving S Kᵀ = P_xzᵀ, never inverting S;
2. mean x̂ = x̂⁻ + K ν, wrapping only the state layout's periodic components;
3. covariance by the Joseph form (I − KH) P⁻ (I − KH)ᵀ + K R Kᵀ when H is supplied, else the short
   form P⁻ − K S Kᵀ;
4. the symmetric part of P, returned as a new `TrackBank`.

The core's only branch is whether H is `None`. The Joseph form is positive semidefinite for any K;
the short form (UKF), the Schur complement of S in a positive semidefinite joint covariance, is too,
up to roundoff, if every sigma-point covariance weight is non-negative. They agree at optimal gain.

**Two layouts, two wraps.** ν = z − ẑ goes through the measurement layout's `residual`, so a
periodic measurement (an azimuth, a range folded at the map's span) takes the short way round; the
mean update wraps only the state layout's periodic components, so a folded range stays continuous.

**Taylor.** Moves the mean through the motion model's `transition` and the covariance through its
`jacobian` and `process_noise`, and needs the measurement model's `jacobian`. There is no
finite-difference fallback, because a numeric Jacobian hides a wrong analytic one. On a linear
model it is the textbook KF line for line, `transition(x)` being `F x` to the bit.

**Unscented** (Wan and van der Merwe 2000). With c = α²(n + κ) the weights are w₀ᵐ = 1 − n/c,
w₀ᶜ = w₀ᵐ + 1 − α² + β and wᵢ = 1/(2c) for the other 2n points; the defaults α = 1, β = 2, κ = 0
give w₀ᵐ = 0 and w₀ᶜ = 2. Settings with w₀ᶜ < 0 are refused, because the short form needs
non-negative covariance weights; so a small α such as 10⁻³ is refused on purpose (at n = 4, κ = 0
it gives w₀ᶜ ≈ −10⁶). Across a wrap, `UnscentedTransform._moments` takes the mean as the center
point plus the weighted sum of residuals about it, wrapped, and deviations through `residual`.

**The weighted mean (020)** moves into `CoordinateLayout.weighted_mean_about(values, weights,
reference)`, weights allowed negative (the UKF's w₀ᵐ). Weights `(k,)` keep today's operations and
order, so the UKF's numbers keep every bit; a bank's `(n_tracks, k)` take an einsum, tested against
a per-track 1-D loop (020 A8); `particle_moments` refers to the max-weight particle (020 D69).

**Beside the Gaussian filter: particles (020).** One mean and covariance cannot carry a density
that is not one Gaussian, so a particle filter is no `Linearisation`; it lives in
`tracking/particle.py` beside the loop, as PMBM does, sharing models, log-likelihoods and layouts.
`ParticleBank` holds states `(n_tracks, n_particles, n_state)` and natural-log weights
`(n_tracks, n_particles)`, normalised by log-sum-exp, with `TrackBank`'s per-track columns and a
moment-matched `mean` and `covariance` that gating and the lifecycle read.
`RaoBlackwellisedBank` is the conditionally linear-Gaussian case (Särkkä 2013, Algorithm 7.6): a
particle carries the fold index of each periodic measurement coordinate, drawn from its optimal
discrete proposal (Särkkä eq. (7.48)), and a Kalman mean and covariance, which the correction core
updates with the fold's unfolded measurement. `resample` returns ancestor indices per track (Douc,
Cappé and Moulines 2005, §2), never sorted, which `resampled(ancestors)` applies.

**On a linear model the UKF is the KF.** The ± sigma pairs cancel through a linear map, so the mean
is F x̂; the center point's deviation is zero, removing β and α from the covariance, and the other
2n points give Σᵢ F Lᵢ Lᵢᵀ Fᵀ = F P Fᵀ (Lᵢ the Cholesky columns). Weights matter only once g bends.

**Drift guards.** One fixture (`LINEARISATIONS`, `tests/tracking/conftest.py`) holds every
transform, so a new one joins every guard once. UKF and KF moments agree on linear models for
several accepted (α, β, κ), per step and over 200 steps, to 1e-10 × (each entry's prior scale +
its expected value); EKF and UKF on the spherical model differ at second order in the prior scale
s (fitted slope of log gap on log s ≥ 1.8); NEES and NIS pass a chi-square interval at 99.9 %;
covariances stay symmetric to `rtol=1e-12` over 200 updates, smallest eigenvalue above zero.

## 4. State and measurement models

- **Cartesian state**: per-axis interleaved `[x_m, xdot_mps, y_m, ydot_mps, z_m, zdot_mps]` in
  local ENU (x east, y north, z up); constant acceleration is `ConstantAcceleration`.
- **Singer** (012, D51): `Singer(axes, sigma_acceleration_mps2, acceleration_correlation_time_s)`,
  state `[x_m, xdot_mps, xddot_mps2, ...]` per axis, the acceleration a first-order Gauss–Markov
  process of variance σ² and correlation time τ. `ConstantAcceleration` holds its acceleration
  until white jerk moves it, so a target that stops turning keeps its last acceleration in the
  prediction. Singer's acceleration decays to zero over τ: a long τ tends to
  `ConstantAcceleration`, a short one to `ConstantVelocity`; why it is its own class: D51. Its F
  and Q are closed forms (Pulford 2015 eqs. (7) and (8), q₃₃ corrected), each
  cancelling entry a power series below αT = 0.5, α = 1/τ. Its layout holds `ConstantVelocity`'s,
  so the two form an IMM; a constant-turn mode cannot join them (§9).
- **Radial state**: `ConstantVelocity.bistatic_range`, `[bistatic_range_m,
  bistatic_range_rate_mps]`: the route length R_T + R_R and its time derivative, positive receding,
  with transition `[[1, T], [0, 1]]`. Monostatic, both are twice the slant values; nothing in the
  pipeline halves the state, only a display does (`figures.display_axes`). The tracker's builder
  (§8) picks it for an IQ scenario such as 003. For a plot-level scenario it picks an ENU state,
  `ConstantVelocity` (or an IMM) with a spherical model, the two sharing one state layout.
- **Constant turn** (the coordinated turn, D26): `ConstantTurn`,
  `[x_m, xdot_mps, y_m, ydot_mps, turn_rate_radps]`, the rate the heading's, positive to the right.
- **Process noise**: `white_noise = "continuous"`, continuous white-noise acceleration (CWNA; q in
  m²/s³; Bar-Shalom, Li and Kirubarajan 2001, §6.2.2), is the default: its Q is exact for any step
  under that model. Its q = 2σ²τ is Singer's, which approximates a correlated acceleration only for
  steps long against τ: CWNA's position variance differs from Singer's by 27 % of CWNA's at
  T = 10τ and 3 % at T = 100τ (spec 012 §3.4); where that correlation matters, the model is
  `Singer`. `"discrete"` (σₐ² in m²/s⁴, §6.3.2) holds one acceleration through each step, kept for
  `scenario_003_tracking*.toml`; it adds CWNA's velocity variance per step only at τ = T/2. What σ
  and τ mean: [page 6](../docs/user-guide/06-tracking.md#choosing-the-process-noise).
- **Spherical measurements stay spherical.** `SphericalMeasurement` maps an ENU state to
  `(range_m, azimuth_rad, elevation_rad, range_rate_mps)` about a sensor pose: r = |p − pₛ|,
  azimuth atan2(Δe, Δn) clockwise from north (periodic), elevation atan2(Δu, g) with g the ground
  range √(Δe² + Δn²), range rate +(p − pₛ)·v/r. It is written inline, not taken from `coordinates`,
  whose elevation is asin(Δu/r): about half of all directions differ, by up to a few hundred ulp
  (1e-13 rad), and near the zenith asin(Δu/r) is off by up to 2e-8 rad where atan2 is not. The site,
  and the zenith when an angle is reported, are singular and not guarded. Converting to Cartesian
  only seeds a track: `SphericalInitiator` takes the mean and covariance of the position given
  the plot (Jiao, Pan, Liang and Yang 2012), consistent, but not unbiased for a fixed target.
- **Range rate is measured, not stated.** It is a row of z and h(x), so it enters S and the gate: a
  false alarm matching in position but not Doppler fails. A Cartesian state carries no range-rate
  component: it is redundant with velocity and makes the covariance singular. The pipeline unfolds
  a folded Doppler first; a track that cannot yet trust its unfolding uses range alone (§5.4).
- **Bistatic**: `BistaticMeasurement` maps an ENU state to `(bistatic_range_m,
  bistatic_range_rate_mps)` about two sites, the monostatic (2r, 2ṙ) when they coincide. One such
  measurement cannot fix a position, so its tracks are seeded with `Tracker.seed`.
- **Truth and observations** (012, D52 to D55): a `Trajectory` starts from a position, heading,
  ground speed and climb rate and flies `Leg`s, straight (constant or along-track acceleration),
  turning, or Singer. A leg's climb rate is reached at constant vertical acceleration; a Singer leg
  is drawn once from an `rng` on a grid and bridged between grid points. Scenario 011's level paths
  are its zero-climb case, bit for bit the arcs of before. `observe` draws scans of one trajectory
  through `SphericalMeasurement.predicted_measurement`, so generator and filter share h(x); false
  alarms are a Poisson count per scan, uniform over stated bounds, and `false_alarm_density` is the
  λ `Tracker(clutter_density=...)` takes.

## 5. The scan loop

`Tracker.process(scan)` takes one `Scan` and works on the whole bank at once. It predicts every
track to the scan's time, gates every (track, measurement) pair, assigns, updates each assigned
track, counts each track's hit or miss for its lifecycle, starts tracks from the measurements no
track took, and returns the bank. Page 6's
[How it works](../docs/user-guide/06-tracking.md#how-it-works-step-by-step) walks it.

### 5.1 Gate and assign

`gate(nis, chi_square_gate_threshold(probability, m))` accepts a pair whose NIS is at most the
chi-square quantile for the measurement dimension m. `GlobalNearestNeighbour` solves the gated cost
matrix with `scipy.optimize.linear_sum_assignment` (Crouse 2016), maximising the number of matches
before minimising cost; `GreedyNearestNeighbour` is the greedy version, for teaching.

**Costs across dimensions.** With the range-only retry of §5.4 one matrix can mix pairs scored in
different dimensions, and neither NIS nor the negative log-likelihood compares across them (a
density's value depends on the units of what it measures). The cost is then
`cost="negative_log_likelihood_ratio"`: −ln(g/λ), with g = 𝒩(ν; 0, S) and λ the clutter density
over the same components, Blackman's (2004) hit increment ln(P_D g/λ) negated, without P_D. The
caller gives λ per model ID in `Tracker(clutter_density=...)`: required for every model under this
cost, refused under any other, positive and finite. `cost="nis"` raises on mixed dimensions.

**Assignment order** is `assignment: Literal["confirmed_first", "joint"]`. `"confirmed_first"`
(the default) lets confirmed tracks pick first and starts no track inside a confirmed gate;
`"joint"` solves once. On scenario 003 confirmed-first was worse on every count (range RMSE 25.3 m
against 17.5 m), because a confirmed track's gate, widened for re-acquisition (the extra misses of
§5.4), outbids tentative tracks for false alarms, so both `scenario_003_tracking*.toml` set
`"joint"`. Changing a default needs a measurement.

### 5.2 Update and initiate

Each assigned pair updates through the correction core. Under an associator that weights (JPDA,
JIPDA) every row updates through `update_weighted`: confirmed rows jointly and, under
`"confirmed_first"`, tentative rows each alone (PDA) over the measurements outside every confirmed
gate. An unassigned measurement may seed a track through an `Initiator`.

### 5.3 The track bank

`TrackBank` holds the live tracks of one layout as arrays: means `(n_tracks, n_state)`, covariances
`(n_tracks, n_state, n_state)`, per-track `TrackStatus`, hit and miss counts and times. Tracks of
different layouts live in separate banks. `is_confirmed` is true for `CONFIRMED` and `COASTING`.
A row has no type of its own: track i is index i across the bank's arrays (`bank.mean[i]`,
`bank.track_id[i]`), so each step is one array operation over all tracks. `TrackSnapshot` is one
row copied out and frozen, the only per-track object, for a reader who wants one track: `mean`,
`covariance`, status, counts, `measurement_index` and its NIS. The filter takes banks, never
snapshots. Tracks enter the bank only as births or through `Tracker.seed`.

### 5.4 Lifecycle

`tentative → confirmed ⇄ coasting → deleted`. One `LifecyclePolicy` holds every setting; configs
hold one and never copy its fields. A *hit* is a scan that assigns the track a measurement (under
association weights, its measurements' weights summing past one half); a *miss*, one that does not.

| Rule | Setting |
| :--- | :--- |
| M-of-N confirmation, counted from birth | `n_confirm_hits`, `n_confirm_scans` |
| Tentative deletion once M is unreachable | (derived) |
| Deletion after misses in a row | `n_delete_misses` |
| Deletion after a coast time | `max_coast_time_s` |
| Re-acquisition window for confirmed tracks: extra misses in a row | `n_reacquire_misses` |
| Covariance-based deletion | `max_position_sigma_m` |
| Existence-based confirm and delete (JIPDA) | `ExistencePolicy(survival_probability, confirm, delete, initial)` |

**Covariance-based deletion.** A confirmed track is deleted once the square root of the largest
eigenvalue of its position covariance exceeds `max_position_sigma_m` after its update, whatever the
miss count (scenario 011: 300 m; `None` never); a tentative track, wide until it has a velocity, is
spared. Miss counts stand in for "we no longer know where it is"; the covariance measures it.
Stone Soup's `CovarianceBasedDeleter` thresholds the trace instead, which mixes units.

**Range-only bootstrap, retry and reset.** `marginal(model, names)` is a model's marginal over named
components. `model_selector=`, a `ModelSelector`, maps the bank and the scan's model ID to the
ordered `(model_id, allowed rows)` pairs to try; each (track, measurement) pair keeps the first
model it passes, and `None` offers the scan's own model. Scenario 003's selector, built from
`range_only_retry` and `rate_unfolding`, offers range and rate to each track that may unfold its
rate, then range alone to all; without track-aided unfolding every track may. That is the bootstrap,
for a track that may not yet unfold, and the retry, for a pair that fails the rate gate. A track may
unfold once it holds [page 6](../docs/user-guide/06-tracking.md#the-scenarios-tracker)'s unfold
count of ranges. Today the wrapper counts them in its range history; after the one-tracker PR the
bank's hit count (1 at birth, one more per hit) gives the same number, so the selector reads the
bank alone. A seeded track would break this; scenario 003 seeds none. On the miss that starts
re-acquisition, the coordinates in `LifecyclePolicy.reacquire_reset` (scenario 003:
`("bistatic_range_rate_mps",)`) return to the prior variance, their cross-covariances zeroed.

## 6. Multi-target extensions

Built with scenario 011 (`config/scenario_011_*.toml`); none changes the loop. `[tracking]` chooses
each (page 6); page 7, *Many targets: multiple hypothesis tracking* (not yet on main), walks
through MHT and PMBM.

- **IMM** (Blom and Bar-Shalom 1988; D27): an IMM bank carries each mode's estimate and
  probability as columns; a coordinate a mode lacks is carried at zero mean and `absent_sigma`.
  `Tracker(motion=InteractingMultipleModel(...))` runs it.
- **JPDA** (Fortmann, Bar-Shalom and Scheffe 1983; JPDA\*, Set-JPDA, JIPDA; D28):
  `Associator.weights` returns weights `(n_tracks, n_measurements + 1)` and posterior existence. A
  cluster (tracks linked by gated measurements) past `max_events_per_cluster` (100 000) feasible
  events (joint assignments of its measurements to its tracks or to clutter) raises.
- **Detectable tracks**: a `DetectableTracks` predicate tells `Tracker` which tracks a scan can
  see, so a rotating radar's sector batches predict, gate and count each track once a scan.
- **Track-oriented MHT**, `tracking/hypotheses.py`: `TrackOrientedMHT` is an associator with a
  `hypothesise` method. `Tracker` then keeps `TrackTrees`, leaves that are rows of a bank, scored by
  Blackman's track score, ranked by Murty's method per group of clusters that share a measurement
  (`tracking/extension.py`) and N-scan pruned, and reports each cluster's best hypothesis, causally.
  **PMBM** (D30) is a second tracker: `PmbmTracker` reports each track's marginal Bernoulli.

## 7. Integration, performance and validation

**Data flow.** One scan reaches the files in four steps:

1. `pipeline.scan_plots` turns each `detection.Detection` (cell indices, W) into a plot (bistatic m
   and m/s, positive receding), in the scan's `pipeline.Plots`; a plot-level scenario draws a
   `plot_simulator.PlotScan` instead.
2. A staring scan's `Plots` become one `Scan`, at the scan's time; a rotating scan's `PlotScan`
   becomes sector batches, each a `Scan` at its sector's centre time (who makes them: §2, §8).
   Scans arrive in order.
3. `Tracker.process(scan)` returns the bank, each row with its NIS and the measurement it took.
4. The stepper's track stage writes the files: `verify/chain.py`, for an IQ scenario, keeps each
   scan's banks and writes `tracks.csv` (`spec/data-001-formats.md` §6.6) and `metrics.csv`
   (§6.9); `verify/multitarget.py`, for a plot-level one, `plots.csv`, `tracks.csv` and `gospa.csv`.

**Performance.** The cost of a scan is the gate. Its (n_tracks, n_measurements) gate and cost
matrices come from one batched computation: Taylor Jacobians as `(n_tracks, n_meas, n_state)`,
sigma points as `(n_tracks, 2 n_state + 1, n_state)`; `np.linalg.cholesky` and `solve` take stacks
over leading axes, so batched functions keep the textbook names. Gating is
O(n_tracks · n_measurements · m³), m the measurement dimension; assignment is O(n³), n the larger
of the two counts. A loop off the hot path says why in a comment. No compiled dependency; a
backend comes, as an extra, once a benchmark shows NumPy limits.

**Validation.** Never loosen a tolerance to pass.
- Analytic: dead reckoning, Q against the published matrices, a known GNN optimum, M-of-N by hand,
  Jacobians against central differences (`rtol=1e-6`, the best a central difference reaches).
- Consistency: NEES and NIS over 200 runs × 30 steps, every transform (Bar-Shalom, Li and
  Kirubarajan 2001 §5.4.2); the drift guards of §3; hand-countable lifecycles; the batched gate
  against a per-pair loop (`rtol=1e-12`) and the textbook formulas (`rtol=1e-10`).
- Interchangeability (Read this first), in `tests/tracking/`:
  `test_unscented_and_taylor_trackers_agree_on_a_linear_scene`;
  `test_k_best_one_n_scan_depth_one_is_gnn_with_the_finite_non_assignment_cost`, where
  `TrackOrientedMHT` with `k_best = 1`, `n_scan_depth = 1`, `delete_drop = inf`, the
  non-assignment cost ln(P_D/(1 − P_D P_G)) and births off makes GNN's assignments and means;
  `test_a_one_mode_imm_is_its_filter_over_fifty_scans`.
- `benchmark` budgets: three scans of scenario 003 through every stage; 20 tracks gating 4000
  measurements (80 000 pairs) in under 1 s. Scenario 003 end to end, and the metrics of
  `spec/data-001-formats.md` §6.9; for many targets GOSPA (generalised optimal sub-pattern
  assignment) and trajectory GOSPA.
- (012) `Singer` against MATLAB's printed Q and a block matrix exponential; a Singer filter on
  Singer truth through the two-sided NEES test (012 A1, A9); elsewhere one-sided (D56): how far the
  trial-mean NEES rises above the interval, per degree of freedom over each leg, at its peak, and
  in how many overconfident scans.

## 8. Decisions

A D-number labels a decision for other specs to cite.

- **One tracker, one Gaussian filter, one correction core.** Rejected: two filter classes sharing a
  core (two flows, where they drift); a filter-type switch (it breaks interchangeability); a KF
  built as a UKF (it hides the KF a student looks for); the Joseph form everywhere (no H in a UKF).
- **Spherical measurements stay spherical.** Rejected: Cartesian conversion then a linear KF (a
  state-dependent covariance, and a bias growing with range × angle error).
- **One tracker, configured by the scenario** through constructor arguments, so one loop serves
  every scenario. The one-tracker PR builds it, after architecture-002's PR 4 (the split of
  `settings.py` into `settings/`) and before spec 012, the first spec to edit the wrapper.
  Rejected: a wrapper class that reads the settings, builds the batches and holds scenario policy
  beside the loop (today's `scenario_tracker.py`), so two objects own one scan; reading the
  settings inside `tracking/`, which breaks §2's dependency rule. The wrapper's jobs go as below;
  the open ones are for the one-tracker PR's own plan.

  | Job in `scenario_tracker.py` today | Goes to | Status |
  | :--- | :--- | :--- |
  | Read `[tracking]`; pick GNN, the JPDA family or MHT, the models and the initiator; build a named variant (`VARIANTS`), which `verify/` scores beside the configured one | A builder beside the tracking settings, run once before the first scan, returning the `Tracker` (or, while D30 stands, a `PmbmTracker`). In `settings/tracking.py`, `pipeline.map_axes` closes the cycle `settings` → `pipeline` → `settings`, unless the builder takes only numbers | Home open |
  | A staring scan's `Plots` as one `Scan`; a rotating scan's `PlotScan` as sector `Scan`s | `pipeline.Plots`; `plot_simulator.PlotScan`. Each is given the scan's time and the noise, model ID and clutter density the builder holds, so `pipeline.py` and `plot_simulator.py` import `tracking.Scan`, which neither does today | Settled |
  | Scenario 003's range-only model choice (§5.4) | A `ModelSelector`, which `Tracker` already takes, passed in by the builder | Settled |
  | A rotating radar's sector test | `Tracker`'s `DetectableTracks`, passed in by the builder | Settled |
  | Track-aided unfolding (`unfold`) | `dsp.py`, beside the dual-PRF unfold, taking rates as arrays, not a `TrackBank`, so `dsp.py` imports nothing of `tracking/` | Settled |
  | Under `seed_truth`, a confirmed track on each aircraft's truth at the start | `Tracker.seed`, called by the builder | Settled |
  | Each track's range history (`history`, written by `_record`), whose length `unfoldable` checks | The bank's hit count, read by the `ModelSelector` (§5.4) and by `unfold`'s choice of reference track | Settled |
  | The fold monitor's slope, which reads past ranges and times no `TrackBank` column holds | | Open |
  | A rotating scan's `ClutterMap`, fed every plot no confirmed track took, and the cost's λ, reset each scan to the clutter regions' mean | | Open |
  | The batch's sector, which the sector test needs and a `Scan` does not carry | | Open |

- **D26: `ConstantTurn`, with the turn rate in the state**, so one mode estimates any turn rate.
  Rejected: a known turn rate, which needs a mode per rate. The discretisation is exact; where the
  closed form's division by ω loses precision its coefficients are series, below |ωT| = 10⁻⁶, and
  the Jacobian's along-track rate derivative below 10⁻².
- **D27: the IMM is functions over a bank with per-mode columns**, mixing by name in the union
  layout. Rejected: a filter object per mode, a second flow. Switching is `expm(Λ T)` for the
  actual interval, not a matrix fixed per scan, because sector batches come at their own times.
- **D28: JPDA, JPDA\*, Set-JPDA and JIPDA return weights from `Associator.weights`** into the one
  loop. Rejected: a JPDA tracker, a second loop. Events are exact, a bound raising, as truncation
  would change weights silently. Clutter density per measurement comes from an oracle or a clutter
  map; JIPDA's existence drives an `ExistencePolicy`.
- **D29: track-oriented MHT inside the one loop**, its leaves rows of one bank, so it runs under any
  motion model or IMM with no filter of its own. Rejected: a tree of node objects each with a
  filter (a loop over leaves, a second filter). Global hypotheses are (leaf, hypothesis) pairs per
  cluster, growing with the leaves, not a hypothesis-by-tree table growing with their product.
  Confirmation and deletion are by score, on its path only.
- **D30: PMBM a second tracker**, sharing the models, `innovate`, Murty ranking
  (`tracking/extension.py`) and `tracking/global_hypotheses.py`'s global hypotheses. Rejected: PMBM
  as an associator in `Tracker`, which holds neither its Poisson intensity of unseen targets nor its
  report, a hypothesis-weighted average. For the owner to decide: whether PMBM becomes a
  configuration of `Tracker` or stays `PmbmTracker`.
- **D51: `Singer`, a closed-form motion model** parameterised by σ and τ (spec 012). Rejected: a
  flag on `ConstantAcceleration`, whose polynomial tables cannot hold e^{−αT}.
- **D52 to D55: truth and observations as §4 gives them** (spec 012): a heading, not a velocity,
  which holds none at zero speed; climb rates ramped, since a step is an infinite acceleration;
  Singer legs drawn once, not per call, so `state` is a function of time, from the state before,
  since acceleration does not jump; `observe` on `detect` and
  h(x), not on `measure`, which places a range-azimuth centroid and, widened, moves 011's draws.
- **D56: overconfidence, not the two-sided interval, judges a model that is not the truth**,
  because a model with more process noise than the truth is conservative by design; the two-sided
  test is kept where the model is exact (spec 012).
- **D57: layouts and motion in `motion.py`, measurement models in `measurement.py`**, maths
  unchanged (built). Rejected (our inference): one module, which at 476 + 364 = 840 lines would
  pass R10's 800. Spec 012 §4.7 adds §4's 27 % and 3 % to `motion.py`'s white-noise docstring.
- **D65 to D70: particle filters beside the loop, in `tracking/particle.py`** (spec 020), banks as
  §3 describes; resampling on an ESS ratio (0.5) by ancestor indices, four schemes as Douc, Cappé
  and Moulines define them, never sorted; the bootstrap proposal only, with Musso's Gaussian-kernel
  regularisation as an option; point estimates about the max-weight particle; judged by
  credible-set coverage, because NEES cannot see a comb. Rejected: a particle filter as a
  `Linearisation` (no Gaussian to hand the core); FilterPy's residual resampler and Stone Soup's
  sorted resamplers as oracles (biased; order-changed).

## 9. Limitations

- Out-of-sequence measurements are rejected, not buffered. There is no bistatic initiator.
- GNN gives a track at most one measurement a scan, so a target with several measurements starts
  several tracks. A target crossing the line of sight is lost in the Doppler blind zone.
- `Singer` has one σ and τ for every axis. No IMM holds a constant-turn mode beside a Singer mode:
  one mode's layout must hold every other's, and neither holds the other's.
- `observe` draws one trajectory at a constant Pd, false alarms uniform over a box; merging nearby
  echoes is the plot simulator's, and an SNR-dependent Pd waits for a Swerling Pd function.
- No filter in the loop holds a multimodal density: a fold-ambiguous track is carried beside it by
  the particle banks (020), associated by truth label, and nothing hands its Gaussian to `Tracker`
  once its comb collapses. The particle banks carry no IMM modes and no hypothesis tree.

## References

- Y. Bar-Shalom, X. R. Li and T. Kirubarajan, *Estimation with Applications to Tracking and
  Navigation*, Wiley, 2001: §5.4.2 (consistency), §6.2.2, §6.3.2 (white-noise acceleration),
  §10.3 (EKF), ch. 11 (IMM).
- S. Särkkä, *Bayesian Filtering and Smoothing*, Cambridge University Press, 2013, ch. 5-6;
  ch. 7, Algorithms 7.5 (bootstrap) and 7.6 (Rao-Blackwellised), eqs. (7.27), (7.48) (020).
- R. Douc, O. Cappé and E. Moulines, "Comparison of resampling schemes for particle filtering,"
  arXiv:cs/0507025, 2005, §2, §3.4, eqs. (3)-(5) (020).
- G. W. Pulford, "A survey of manoeuvring target tracking methods," arXiv:1503.07828, 2015, §2.1,
  eqs. (5)-(9) (Singer's model; eq. (8) misprints q₃₃ with a factor 1/α); R. A. Singer, *IEEE
  Trans. Aerosp. Electron. Syst.*, AES-6(4), 1970, pp. 473-483.
- E. A. Wan and R. van der Merwe, "The unscented Kalman filter for nonlinear estimation," *Proc.
  IEEE AS-SPCC*, 2000, pp. 153-158.
- S. S. Blackman, "Multiple hypothesis tracking for multiple target tracking," *IEEE Aerosp.
  Electron. Syst. Mag.*, 19(1), 2004, pp. 5-18.
- D. F. Crouse, "On implementing 2D rectangular assignment algorithms," *IEEE Trans. Aerosp.
  Electron. Syst.*, 52(4), 2016, pp. 1679-1696.
- L. Jiao, Q. Pan, Y. Liang and F. Yang, *Proc. 15th Int. Conf. Inf. Fusion (FUSION)*, 2012;
  arXiv:1412.5524 (the spherical seed, eqs. 8-14).
- H. A. P. Blom and Y. Bar-Shalom, *IEEE Trans. Autom. Control*, 33(8), 1988, pp. 780-783 (IMM);
  T. E. Fortmann, Y. Bar-Shalom and M. Scheffe, *IEEE J. Oceanic Eng.*, 8(3), 1983, pp. 173-184
  (JPDA); D. B. Reid, *IEEE Trans. Autom. Control*, 24(6), 1979, pp. 843-854 (MHT).
- Á. F. García-Fernández, J. L. Williams, K. Granström and L. Svensson, *IEEE Trans. Aerosp.
  Electron. Syst.*, 54(4), 2018, pp. 1883-1901 (PMBM).
- A. S. Rahmathullah, Á. F. García-Fernández and L. Svensson, *Proc. 20th Int. Conf. Information
  Fusion*, 2017 (GOSPA); Á. F. García-Fernández, A. S. Rahmathullah and L. Svensson, *IEEE Trans.
  Signal Process.*, 68, 2020, pp. 3917-3928 (trajectory GOSPA).
