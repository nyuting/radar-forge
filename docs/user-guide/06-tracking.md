# 6. Tracking

`radar_forge.tracking` turns plots, scan after scan, into tracks. A **track** is the tracker's
running estimate of one target: its state (for example its range and range rate), how
uncertain that estimate is, and whether the tracker trusts it yet. Every track is one row of a
`TrackBank`, and each step of the filter runs over every row at once. It is the last stage of
[the chain](README.md#the-chain): it takes the plots from [page 5](05-detection.md).

Two names split the work. `Tracker` is the method: it takes `Scan`s and knows nothing of
scenarios. A `Scan` is the measurements (its plots' coordinates) one sensor made at one time,
each with its R. `ScenarioTracker` builds a `Tracker` from a scenario's `[tracking]` table,
turns each radar scan into `Scan`s and chooses each track's measurement models.

Scenarios come in two kinds. An **IQ scenario** (003) simulates a *staring* radar, which sees
the whole scene at once, and detects its plots as pages 1–5 do: one radar scan, one `Scan`. A
**plot-level scenario** (four of 011's six variants, those with a `[sensor]`) has a *rotating*
radar, whose scan reaches the tracker one sector at a time, each sector handled as a staring
`Scan`. A real rotating radar's plots also come from IQ; scenario 011 draws them straight from
the truth (`simulate_scans`) only to spare the IQ chain's cost over many targets and scans.

## What this stage does

One plot says where a target was at one moment, with some error. A track combines many: it
predicts where the target should be next, compares that with what the radar reports, and
corrects itself. Every scan it answers three questions: which plot belongs to which track, how
far a new plot should move the estimate, and when a track is real enough to report or gone.

The scenarios' state is the map's own: bistatic range $R_b = R_T + R_R$ and its rate
$\dot R_b$, the time derivative, **positive receding**. For a monostatic radar $R_b$ is twice
the slant range. Nothing in the tracker halves it; only a figure or a CSV does
(`figures.display_axes`). So every rate and acceleration in `[tracking]` is of bistatic range,
twice the radial value when monostatic.

### What's in the package

One line per module. **Tracker** code estimates; **scoring** compares tracks with the truth;
**simulation** makes the truth and the plots of a plot-level scenario.

| Module | Kind | What it is for |
| :-- | :-- | :-- |
| `tracking/motion.py` | tracker | Coordinate layouts and motion models: what each slot of a state holds, and how the state moves. A layout says which slot of a vector holds which named coordinate, with its unit and its period (a NumPy structured dtype names its fields too, but has no unit or period): `CoordinateLayout`, not `StateSpace` (it also lays out measurements), `Coordinates` (it clashes with its `coordinates` field) or `CoordinateSystem` and `Frame` (they suggest ENU or spherical). The motion models give F and Q: `ConstantVelocity` (on ENU axes, or on `[bistatic_range_m, bistatic_range_rate_mps]` built by `ConstantVelocity.bistatic_range`), `ConstantAcceleration`, `ConstantTurn` (the coordinated turn); `check_covariances`, the one boundary check. |
| `tracking/measurement.py` | tracker | Measurement models: what a sensor reports of a state, h(x) and its Jacobian H. `DirectStateMeasurement` (state coordinates reported as they are, optionally folded at a period: "direct" marks the one model that needs no conversion), `SphericalMeasurement` (a monostatic radar's spherical measurement of an ENU state), `BistaticMeasurement` ($R_T + R_R$ and its rate) and `marginal`, which returns a `MarginalMeasurement` (some of a model's components, such as range alone). |
| `tracking/bank.py` | tracker | The track bank: every track a row of one immutable struct of arrays. `TrackBank`, with `TrackStatus`, `is_confirmed` and the read-only `TrackSnapshot`. |
| `tracking/filters.py` | tracker | The Gaussian filter over a bank of tracks: the KF, EKF and UKF written once. `predict`, `innovate`, `update` and `update_weighted`, through `TaylorLinearisation` (the KF on a linear model, the EKF otherwise) or `UnscentedTransform` (the UKF). |
| `tracking/initiation.py` | tracker | Track initiators: a new track's mean and covariance from one measurement. `DirectStateInitiator`, `SphericalInitiator` ([step 6](#how-it-works-step-by-step)). |
| `tracking/association.py` | tracker | Gating and assignment: which measurement belongs to which track, for a whole scan at once. The gate and the cost (`chi_square_gate_threshold`, `gate`, `association_cost`); GNN and greedy assignment; PDA, JPDA and its coalescence fixes; Murty's k best. |
| `tracking/lifecycle.py` | tracker | When a track is confirmed or deleted: M-of-N with miss counts, or by existence (JIPDA). `LifecyclePolicy`, the M-of-N rule this page uses, with re-acquisition; `ExistencePolicy`. |
| `tracking/imm.py` | tracker | The interacting multiple model (IMM): a track's estimate under several motion models at once. Each mode's estimate is mixed, predicted and corrected. |
| `tracking/hypotheses.py` | tracker | Track-oriented MHT: defer data association over trees of candidate measurement histories. One tree per target, each history scored, the best ranked by Murty's method, and the trees pruned N scans back ([page 7](07-many-targets.md)). |
| `tracking/extension.py` | tracker | One scan's extension of the global hypotheses, for MHT and PMBM: cluster, rank and branch. `extend`, with `ScanTerms`, one scan's gates and log-weight terms, and `Ranking`. |
| `tracking/global_hypotheses.py` | tracker | Global hypotheses held as pairs over the leaves, and the two functions MHT and PMBM prune with. `GlobalHypotheses`, `collapse` and `split_clusters`. |
| `tracking/pmbm.py` | tracker | PMBM: undetected targets as a Poisson density, the detected as weighted sets of possible tracks. `PmbmTracker`, the Poisson multi-Bernoulli mixture tracker. |
| `tracking/clutter_map.py` | tracker | The clutter map: the clutter density per (m rad) per scan, learnt from the plots. `ClutterMap` learns it from the plots no confirmed track took. |
| `tracking/filter_steps.py` | tracker | The filter's steps over a bank of rows: predict, gate and cost, and update. `FilterSteps`, which the tracker builds from its settings each scan and runs over its tracks, or over MHT's leaves; `GatedPairs`, every (row, measurement) pair's gate and cost; `ModelInnovations`, the pairs' innovations through one model. |
| `tracking/tracker.py` | tracker | The tracker's scan loop: predict, gate and cost, assign, update, confirm or delete, and start. `Scan`, the measurements one sensor made at one time with their R; `Tracker`, which runs the loop one `Scan` at a time; `DetectableTracks`, which picks the tracks a scan can see. |
| `tracking/metrics.py` | scoring | Scores of a tracker against the truth: filter consistency and accuracy. `nees`, `consistency_interval` and `rmse` for one target; `gospa` and `trajectory_gospa` for a many-target scene. |
| `scenario_tracker.py` | tracker | A scenario's tracker: the [tracking] table built into one tracker, fed one scan at a time. `ScenarioTracker` ([below](#the-scenarios-tracker)). |
| `trajectory.py` | simulation | Closed-form trajectories: the true path of a target, evaluated exactly at any time. A `Trajectory` is a target's whole path: a start, then a chain of `Leg`s, each straight (accelerating or not) or a turn at a constant rate. |
| `plot_simulator.py` | simulation | A plot-level simulator: the plots a rotating surveillance radar makes of a scene, scan by scan. `simulate_scans` makes merged echoes, missed detections and false plots, each plot carrying the clutter density at it. |
| `verify/chain.py` | scoring | The chain's five stages: geometry, iq, rd, detect and track. Its `track` stage (one target, from IQ) scores the tracks against the truth and checks the scores against `[verify]`. |
| `verify/multitarget.py` | scoring | The multitarget stage: many targets through the plot model and a configured tracker. The same scoring and check (011's IQ check: detection statistics only). |

`radar_forge.tracking` exports `Scan` and `Tracker`; everything else is imported from its
module. The package imports nothing else from `radar_forge` but the shared fold
(`_periodic`): the last five rows, which know about scenarios, TOML and the truth, live
outside it.

## Quantities and equations

The worked values are for scenario 003's UKF on the S1 waveform
([`config/scenario_003_ukf_fmcw_low_prf.toml`](../../config/scenario_003_ukf_fmcw_low_prf.toml)),
whose scans come once a second. S1 folds the rate at ±15.30 m/s, so this tracker measures range
alone and infers the rate.

| Quantity | Symbol | Equation | In the code | Scenario 003, UKF on S1 |
| :-- | :-- | :-- | :-- | --: |
| State and its covariance | $\mathbf{x}$, $P$ | mean and covariance of the estimate | a row of `TrackBank.mean`, `.covariance` | $[R_b, \dot R_b]$ |
| Transition over a step $T$ | $F$ | $R_b \to R_b + T\dot R_b$, $\dot R_b \to \dot R_b$ | `ConstantVelocity.bistatic_range(...).jacobian` | $T$ = 1 s |
| Process-noise intensity | $q$ | $q = 2\sigma_a^2\tau$ (`white_noise = "continuous"`) | `ConstantVelocity.bistatic_range(sigma_acceleration_mps2, ...)` | 128 m²/s³ |
| Process noise over a step | $Q(T)$ | $q$ times the matrix below | `.process_noise` | [[42.667, 64], [64, 128]] m², m²/s, m²/s² |
| Predict | $\mathbf{x}^-$, $P^-$ | $\mathbf{x}^- = F\mathbf{x}$, $P^- = FPF^\mathsf{T} + Q$ | `predict` | — |
| Measurement noise | $R_z$ | one bin over $\sqrt{12}$, on the diagonal | `ScenarioTracker.noise_covariance` | 43.27 m (0.0345 m/s when the rate is measured) |
| Innovation | $\boldsymbol{\nu}$ | $\boldsymbol{\nu} = \mathbf{z} - h(\mathbf{x}^-)$ | `innovate`, `Innovation.innovation` | — |
| Innovation covariance | $S$ | $S = HP^-H^\mathsf{T} + R_z$ | `Innovation.innovation_covariance` | — |
| Normalised innovation squared (NIS) | $d^2$ | $d^2 = \boldsymbol{\nu}^\mathsf{T} S^{-1} \boldsymbol{\nu}$ | `Innovation.nis` | — |
| Gate | $\gamma$ | accept when $d^2 \le \gamma = \chi^2_m(P_G)$ | `chi_square_gate_threshold`, `gate` | 8.81 (range), 11.62 (range and rate), $P_G$ = 0.997 |
| Kalman gain | $K$ | $K = P_{xz}S^{-1}$, with $P_{xz} = P^-H^\mathsf{T}$ | `update` | — |
| Update | $\mathbf{x}^+$, $P^+$ | $\mathbf{x}^+ = \mathbf{x}^- + K\boldsymbol{\nu}$; $P^+$ below | `update` | — |
| Normalised estimation error squared (NEES) | $\epsilon$ | $\epsilon = \mathbf{e}^\mathsf{T} P^{-1} \mathbf{e}$, $\mathbf{e} = \mathbf{x}_{\mathrm{true}} - \hat{\mathbf{x}}$ | `metrics.nees` | inside $\chi^2_2$'s 95 % interval in 0.89 of the confirmed scans |
| Confirmation | M of N | M hits in a track's first N scans | `LifecyclePolicy` | 3 of 5 |

Symbols used only on this page: $R_b$ and $\dot R_b$, bistatic range and its rate;
$\sigma_a$, the standard deviation of the acceleration of $R_b$; $\tau$, how long one
acceleration lasts; $\mathbf{z}$, a measurement; $h$, the measurement model, with $H$ its
Jacobian; $P_{xz}$, the cross-covariance of state and measurement; $m$, the measurement's
dimension; $P_G$, the gate probability.

The motion model gives $F$ and $Q$:

$$F = \begin{bmatrix} 1 & T \\ 0 & 1 \end{bmatrix}, \qquad
Q(T) = q\begin{bmatrix} T^3/3 & T^2/2 \\ T^2/2 & T \end{bmatrix}$$

This is continuous white-noise acceleration (`"continuous"`). The off-diagonal terms are positive
because the rate is the range's derivative: a receding target's range grows. Discrete
white-noise acceleration (`"discrete"`), which scenario 003's Kalman path uses, holds one
acceleration of standard deviation $\sigma_a$ through each step instead:
$Q(T) = \sigma_a^2 \begin{bmatrix} T^4/4 & T^3/2 \\ T^3/2 & T^2 \end{bmatrix}$
([what that changes](#choosing-the-process-noise)).

- **Predict** moves the estimate forward and grows $P$ by what the target can do meanwhile.
- **Gate** passes a measurement no more surprising than a true one is, $P_G$ of the time.
- **Update** moves the estimate towards z: further when $P^-$ is large, less when $R_z$ is.

A consistent filter's NEES is $\chi^2$ with as many degrees of freedom as the state has, and
its NIS with as many as the measurement has. The average of $N$ such draws is $\chi^2_{nN}/N$,
whose interval `consistency_interval(n, N)` gives. A filter whose NEES sits below its interval
is *underconfident (pessimistic)*: its $P$ is too large, so its gate is wide and lets in false
plots. Above, it is *overconfident (optimistic)*: its $P$ is too small, so true plots fall
outside its gate and the track breaks, as in [the knob below](#try-it-in-a-scenario), where
`nees_fraction`, the share of a track's confirmed scans whose NEES lies inside $\chi^2_2$'s
two-sided 95 % interval (0.051 to 7.38), falls to 0.16.

## How it works, step by step

`Tracker.process(scan)` takes one `Scan`, its measurements of shape `(n_meas, m)`. It runs
these steps over every track and measurement at once:

1. **Predict** (`tracker.py`: `Tracker._predict`). Move every row the scan covers to the scan
   time (`predict`): every row, unless a `DetectableTracks` picks some
   ([below](#how-a-scan-reaches-the-tracker)). A row that has gone longer than
   `max_coast_time_s` without a hit is no longer *live*: it gates nothing, and step 5 deletes
   it.
2. **Gate and cost** (`filter_steps.py`: `FilterSteps.gate_and_cost`). `innovate` forms every
   row's innovation against every measurement, `(n_tracks, n_meas)` pairs from one batched
   Cholesky factorisation of S. `gate` keeps a pair whose NIS is at most $\chi^2_m(P_G)$. A
   `model_selector` may offer a row several models, best first (range and rate, then range
   alone, a `marginal`); a pair keeps the first it passes. A marginal sees the scan through its
   own components, those columns of z and that block of R
   (`FilterSteps.measurements_through`), and the selector may offer nothing but the scan's own
   model and its marginals. Each kept pair is costed by its NIS, or by the negative
   log-likelihood ratio $-\ln g + \ln \lambda$ ($g$ the pair's Gaussian likelihood, $\lambda$ a
   clutter density per model). NIS grows with the dimension, so a scan that mixes dimensions
   under `cost="nis"` raises.
3. **Assign** (`tracker.py`: `Tracker._assign`, `Tracker._weigh`). `GlobalNearestNeighbour`
   solves the scan's assignment with `scipy.optimize.linear_sum_assignment`, making as many
   pairs as the gate allows before minimising cost. By default (`assignment="confirmed_first"`)
   confirmed tracks pick first, from all the measurements, and tentative tracks pick from what
   is left; `"joint"` assigns every track in one solve.
   - An associator that weighs, `JointProbabilisticDataAssociation`, assigns nothing: it gives
     each row a weight on each measurement in its gate and one on none (`Tracker._weigh`).
     Confirmed tracks are weighed together, since they compete for the plots they share: joint
     probabilistic data association (JPDA), or JIPDA when an `ExistencePolicy` also weighs
     whether each target exists. Under `"confirmed_first"` each tentative track is weighed
     alone over the measurements outside every confirmed gate (PDA, or IPDA under an existence
     policy), so a new track's wide gate never joins a confirmed track's cluster; `"joint"`
     weighs every track together.
4. **Update** (`filter_steps.py`: `FilterSteps.update`, `FilterSteps.update_by_weights`).
   Correct each assigned row (`update`), once per model offered, reusing the innovation from
   step 2. A row that takes a measurement this scan has a *hit*, which step 5 counts: under an
   assignment, an assigned row.
   - A weighed row is corrected by all the measurements in its gate at once, each by its weight
     (`update_weighted`). It has a hit when they outweigh none, their weights summing over one
     half, and records the likeliest as the measurement it took. Under an existence policy its
     existence becomes the association's.
5. **Confirm or delete** (`tracker.py`: `Tracker._confirm_or_delete`). Count a hit or a miss
   for every live row, as integer arithmetic on the bank's count columns, and apply
   `LifecyclePolicy`:
   - A tentative track is confirmed on its M-th hit within its first N scans, and deleted as
     soon as M can no longer be reached.
   - A confirmed track that misses *coasts*: it is predicted forward with nothing to update it,
     status `COASTING` until its next hit. A track is deleted after `n_delete_misses` misses in
     a row; a confirmed one after `n_reacquire_misses` more.
   - On the miss that opens those extra misses, the coordinates named in `reacquire_reset`
     return to the initiator's prior variance, so the gate widens and the track can find its
     target again under the same ID.
   - Under an `ExistencePolicy` (JIPDA), the probability that the target exists confirms and
     deletes in place of M-of-N and `n_delete_misses`: a tentative track is confirmed once it
     reaches `confirm`, and any track is deleted once it falls below `delete`. A confirmed
     track still coasts on a miss, and the coordinates named in `reacquire_reset` are still
     reset on its `n_delete_misses`-th miss in a row.
   - A row no longer live is deleted, and so, with `max_position_sigma_m` set, is a confirmed
     track whose position is too uncertain: the square root of the largest eigenvalue of its
     position covariance above that limit. Both hold under either policy.

   The rows the scan did not cover then rejoin the bank as they were, with no measurement
   this scan (`Tracker._rejoin_uncovered`), and wait for the scan that covers them.
6. **Start** (`tracker.py`: `Tracker._start`). The tracker's one initiator starts a row from
   each unassigned measurement, unless it returns None for a model it cannot seed. The row is
   tentative, unless its rule confirms it at once: M-of-N with M = 1, or an existence policy
   whose `initial` reaches `confirm`. A measurement starts none where the clutter is denser than
   the *birth limit*, `max_birth_clutter_density`, which a `Scan` without `clutter_density`
   does not apply. Under `"confirmed_first"`, a measurement inside a confirmed track's gate
   starts none; under an associator that weighs, neither does one inside any track's gate.
   - `DirectStateInitiator` copies the measured coordinates and their R into a prior. With
     `seed_names` it copies only those, such as range while a folded rate is untrusted.
   - `SphericalInitiator` (scenario 011) seeds from a plot's range and azimuth. The measured
     point falls short as a seed: an angle error swings it along an arc about the radar, so it
     is not the mean of where the target can be, which lies a little inside the arc. The seed
     is that mean given the plot, with its covariance (`spherical_to_enu_moments`, after Jiao
     et al.). Given the plot its error is zero-mean and its covariance fits: over 20,000 plots
     of one target its mean NEES lies inside its 99.9 % interval. For a fixed target it has a
     smaller mean squared error than the unbiased conversion, though it is not itself unbiased
     (both tests are in [`test_tracker.py`](../../tests/tracking/test_tracker.py)).

How far the seed moves from the measured point decides whether this matters:

```python
import numpy as np

from radar_forge.tracking.initiation import spherical_to_enu_moments

# One plot 20 km due north, so the measured point is (0, 20 km).
for case, sigma_range_m, sigma_azimuth_rad in (
    ("scenario 011", 33.4, np.radians(0.15)),
    ("0.1 rad", 10.0, 0.1),
):
    seed_m, _ = spherical_to_enu_moments(20_000.0, 0.0, 0.0, sigma_range_m, sigma_azimuth_rad)
    print(f"{case}: the seed lies {20_000.0 - seed_m[1]:.2f} m inside the measured point")
```

```text
scenario 011: the seed lies 0.07 m inside the measured point
0.1 rad: the seed lies 99.75 m inside the measured point
```

At scenario 011's errors the seed moves 7 cm, against a 33.4 m range error, so any conversion
would do; at 0.1 rad it moves 100 m, ten times a 10 m range error.

`process` returns the bank with this scan's deleted rows in it, once; `tracker.bank` keeps the
living. The tracker is changed only when a scan completes, so a scan that raises leaves the
tracker as it was; so does a refused `Tracker.seed`, which uses up no track ID.

### The scenario's tracker

`ScenarioTracker(scenario)` builds a `Tracker` from `[tracking]` (`linearisation`,
`white_noise`, `initiator`, `cost`, `assignment`, `association`, the lifecycle counts). For an
IQ scenario the motion model is `ConstantVelocity.bistatic_range`, and range is measured modulo
the map's period, 149,896 m for S1, while the state stays continuous. The rate is measured only
where it cannot fold: after dual-PRF pairing, from one burst whose rate interval covers
`max_bistatic_range_rate_mps`, or once a track holds enough ranges for their least-squares
slope to fix the fold (`rate_unfolding = "track_aided"`; N = 10 on S1); otherwise range alone.

### How a scan reaches the tracker

`ScenarioTracker.process` takes one radar scan and returns one `(bank, association)` pair for
each `Scan` it ran, in order; `association` holds a weighting associator's clusters, and is
None for GNN, MHT and PMBM.

- **Staring** (an IQ scenario): `process(plots, time_s)` makes the scan's accepted `Plots`
  (page 5's plots of one scan) one `Scan` at the scan's time. The state is bistatic range and
  its rate, and every plot carries the map's uniform clutter density: one false plot a scan
  over the range period and the rate span a plot can take.
- **Rotating** (a plot-level scenario): `process(plot_scan)` takes a `PlotScan`, one
  rotation's plots, each with its own time, since the beam crosses each azimuth at its own
  time.
  - It cuts them by azimuth into `n_sectors` `Scan`s, each at its sector's centre time, each
    sector's tracks the next one's prior. `n_sectors = 1` makes a rotation one `Scan`, as
    `scenario_011_cst_sweep.toml` does.
  - The `Tracker`'s `detectable_tracks` (a `DetectableTracks`, here `ScenarioTracker`'s sector
    test) picks the tracks, not the plots, that a `Scan` can see: those whose azimuth,
    extrapolated to its time, lies in its sector. A track outside is neither predicted, gated
    nor charged a miss, and waits at its own time for the sector that sees it.
  - The state is ENU position and velocity on the ground plane, z is (horizontal range,
    azimuth), and each plot carries the clutter density at it: the scene's
    (`clutter_density_source = "oracle"`) or a `ClutterMap`'s (`"map"`).

### Choosing the associator and the motion model

The table says which `[tracking]` keys choose each associator and motion model, and where each
runs. `ScenarioTracker` refuses, when it is built and not on the first scan, what it cannot run:

- JPDA or MHT beside a range-only fallback: they weigh or branch on one measurement model a
  scan, and a fallback (`range_only_retry = true` or `rate_unfolding = "track_aided"`, as in
  both `scenario_003_tracking*.toml` files) offers two. The three `scenario_003_ukf_*` files
  offer one, and take them.
- PMBM on an IQ scenario: it runs on ENU position and velocity, seeded from a `[sensor]`'s
  spherical plots.
- `seed_truth` on an IQ scenario: it starts each track at a trajectory's truth, which only a
  plot-level scenario has.
- `existence = true` beside `association = "gnn"`: GNN assigns, and weighs no probability that
  a target exists (`Tracker` refuses the pair).

An IQ scenario's `track` stage does not read `motion` (its state is range and rate) or
`trackers` (only the `multitarget` stage runs extra trackers).

| Choice | `[tracking]` keys | IQ scenario (staring; 003) | Plot-level scenario (rotating; 011's four `[sensor]` variants) |
| :-- | :-- | :-- | :-- |
| GNN | `association = "gnn"`, the default; with `detection_probability`, a pair costlier than ln(P_D / (1 − P_D P_G)) is left unassigned | yes | yes |
| JPDA, JPDA*, set JPDA | `association = "jpda"`, `coalescence = "none"`, `"jpda_star"` or `"set"`, and `detection_probability` | with one measurement model a scan | yes |
| JIPDA | as JPDA, with `existence = true` and `survival_probability` | as JPDA | yes |
| MHT | `association = "mht"`, `detection_probability`, `k_best`, `n_scan_depth`, `confirm_score`, `delete_drop` | as JPDA | yes |
| PMBM | `trackers = [..., "pmbm"]` beside the configured tracker, or `ScenarioTracker(scenario, "pmbm")`; `detection_probability`, `birth_intensity_per_scan`, `survival_probability`, `prune_existence`, `prune_weight` | `ScenarioTracker(scenario, "pmbm")` refused; `trackers` not read | yes, on one CV model |
| IMM | `motion = "imm"`: modes CV quiet, constant turn and CV agile, `mode_sigma_acceleration_mps2`, `sojourn_time_s`, `turn_rate_noise_density_rad2ps3`, `turn_rate_sigma_degps` | not read: the state is range and rate | yes, under GNN, JPDA or MHT; PMBM takes the agile mode alone |

For example, a copy of `config/scenario_003_ukf_fmcw_dual_prf.toml` with
`association = "jpda"` and `detection_probability = 0.9` added to `[tracking]` passes all 11
of its checks over the 120-scan window, as GNN does: a range RMSE of 5.05 m under both, and a
`nees_fraction` of 0.856 against 0.864 (`tests/test_scenario_tracker.py`).

A plot-level scenario sets the same keys beside its motion model:
[`scenario_011_terminal_dense.toml`](../../config/scenario_011_terminal_dense.toml) runs an IMM
under JIPDA with a clutter map, and GNN, MHT and PMBM beside it on the same plots.
`uv run python scripts/run_scenario.py config/scenario_011_terminal_dense.toml --scans 10`
runs all four in about 40 s and passes the checks a ten-scan run can make.

### Choosing the process noise

Real targets don't move at exactly constant velocity. The **process noise** says how far they
may stray from it, given as two physical numbers:

- `sigma_acceleration_mps2`, $\sigma_a$: the standard deviation of the acceleration of
  bistatic range, twice the radial one when monostatic. A largest acceleration `a_max` read as
  a 3σ bound gives $\sigma_a$ = `a_max` / 3.
- `acceleration_correlation_time_s`, $\tau$: roughly how long one acceleration lasts.

`"continuous"` turns them into Singer's intensity $q = 2\sigma_a^2\tau$ (for steps long against
$\tau$); `"discrete"` reads $\sigma_a$ alone. Cutting one step in two shows how they differ:

```python
import numpy as np

from radar_forge.tracking.motion import ConstantVelocity

# sigma_a = 10 m/s^2, and tau = 1 s for "continuous". Two 0.5 s predictions from P = 0
# add F Q F^T + Q.
for white_noise in ("continuous", "discrete"):
    motion = ConstantVelocity.bistatic_range(10.0, white_noise=white_noise)
    one_step = motion.process_noise(np.zeros(2), 1.0)
    half_f = motion.jacobian(np.zeros(2), 0.5)
    half_q = motion.process_noise(np.zeros(2), 0.5)
    two_steps = half_f @ half_q @ half_f.T + half_q
    print(f"{white_noise}, one 1 s step:    {one_step.round(3).tolist()}")
    print(f"{white_noise}, two 0.5 s steps: {two_steps.round(3).tolist()}")
```

```text
continuous, one 1 s step:    [[66.667, 100.0], [100.0, 200.0]]
continuous, two 0.5 s steps: [[66.667, 100.0], [100.0, 200.0]]
discrete, one 1 s step:    [[25.0, 50.0], [50.0, 100.0]]
discrete, two 0.5 s steps: [[15.625, 25.0], [25.0, 50.0]]
```

The continuous model's acceleration changes at every instant, so $Q$ depends only on the time
elapsed, in one step or two. The discrete model holds one acceleration through each step, so two
half steps draw two independent accelerations and give half the velocity variance, 50 m²/s²
against 100. Under it, what the filter believes depends on how often it predicts. With a fixed
scan period either works once $\sigma_a$ is tuned to it; where the step varies, as between a
rotating radar's sectors or for a track that waits for its sector, choose `"continuous"`.

## Try it

This tracks one target receding at 60 m/s of bistatic range, from range-and-rate measurements
with scenario 003's noise:

```python
import numpy as np

from radar_forge.tracking import Scan, Tracker
from radar_forge.tracking.association import GlobalNearestNeighbour
from radar_forge.tracking.filters import UnscentedTransform
from radar_forge.tracking.initiation import DirectStateInitiator
from radar_forge.tracking.lifecycle import LifecyclePolicy
from radar_forge.tracking.measurement import DirectStateMeasurement
from radar_forge.tracking.motion import ConstantVelocity

# State and measurement: bistatic range and its rate, positive receding.
motion = ConstantVelocity.bistatic_range(8.0)  # sigma_a of bistatic range, m/s^2
names = ("bistatic_range_m", "bistatic_range_rate_mps")
models = {"range_rate": DirectStateMeasurement(motion.state_layout, names)}
sigma = np.array([43.27, 0.0345])  # one bin over sqrt(12): m, m/s
tracker = Tracker(
    models,
    motion,
    UnscentedTransform(),
    0.997,
    GlobalNearestNeighbour(),
    DirectStateInitiator(np.zeros(2), np.eye(2)),  # a prior that both measured coordinates replace
    LifecyclePolicy(n_confirm_hits=3, n_confirm_scans=5),
)

# A target receding at 60 m/s of bistatic range, one scan a second.
rng = np.random.default_rng(20260911)
for time_s in range(5):
    measured = [36_000.0 + 60.0 * time_s, 60.0] + sigma * rng.standard_normal(2)
    bank = tracker.process(Scan(time_s, [measured], np.diag(sigma**2), "range_rate"))
    (track,) = bank.snapshots()  # one row: the bank holds one track
    range_m, rate_mps = track.mean
    print(
        f"{time_s} s: track {track.track_id}, {track.status.name.lower()}, {range_m:.1f} m,"
        f" {rate_mps:.3f} m/s, sigma {np.sqrt(track.covariance[0, 0]):.1f} m"
    )
```

Both coordinates are measured, so a track starts at z with R and the initiator's prior is never
used. The rule is 3-of-5, so the track is confirmed on its third hit. Its range grows while its
rate is positive, and its range uncertainty falls below one measurement's 43.27 m:

```text
0 s: track 1, tentative, 35972.9 m, 60.028 m/s, sigma 43.3 m
1 s: track 1, tentative, 36023.1 m, 59.976 m/s, sigma 30.6 m
2 s: track 1, confirmed, 36085.7 m, 60.013 m/s, sigma 25.1 m
3 s: track 1, confirmed, 36153.3 m, 59.969 m/s, sigma 21.8 m
4 s: track 1, confirmed, 36224.6 m, 59.970 m/s, sigma 19.7 m
```

The table's worked values come from the scenario file and the map's axes:

```python
import numpy as np

from radar_forge.pipeline import map_axes
from radar_forge.scenario import load_scenario
from radar_forge.tracking.association import chi_square_gate_threshold
from radar_forge.tracking.motion import ConstantVelocity

# The UKF on S1: sigma_a = 8 m/s^2 of bistatic range, tau = 1 s, continuous white noise.
scenario = load_scenario("config/scenario_003_ukf_fmcw_low_prf.toml")
settings = scenario.tracking
motion = ConstantVelocity.bistatic_range(
    settings.sigma_acceleration_mps2,
    acceleration_correlation_time_s=settings.acceleration_correlation_time_s,
    white_noise=settings.white_noise,
)
step_s = scenario.scan_period_s
print("F(1 s) =", motion.jacobian(np.zeros(2), step_s).tolist())
print("Q(1 s) =", motion.process_noise(np.zeros(2), step_s).round(3).tolist())

# Measurement noise: one bin of the map's own axes over sqrt(12).
range_axis_m, rate_axis_mps = map_axes(scenario.radar, scenario.n_pulses_per_burst[0])
range_bin_m = range_axis_m[1] - range_axis_m[0]
rate_bin_mps = rate_axis_mps[0] - rate_axis_mps[1]  # the rate axis falls with index
print(f"sigma_range = {range_bin_m:.3f} / sqrt(12) = {range_bin_m / np.sqrt(12):.2f} m")
print(f"sigma_rate = {rate_bin_mps:.6f} / sqrt(12) = {rate_bin_mps / np.sqrt(12):.4f} m/s")
print(f"rate folds at +-{rate_axis_mps.size * rate_bin_mps / 2:.2f} m/s")

for probability in (0.997, 0.99):
    gates = [chi_square_gate_threshold(probability, m) for m in (1, 2)]
    print(f"gate at P_G = {probability}: {gates[0]:.2f} (range), {gates[1]:.2f} (range and rate)")
```

```text
F(1 s) = [[1.0, 1.0], [0.0, 1.0]]
Q(1 s) = [[42.667, 64.0], [64.0, 128.0]]
sigma_range = 149.896 / sqrt(12) = 43.27 m
sigma_rate = 0.119496 / sqrt(12) = 0.0345 m/s
rate folds at +-15.30 m/s
gate at P_G = 0.997: 8.81 (range), 11.62 (range and rate)
gate at P_G = 0.99: 6.63 (range), 9.21 (range and rate)
```

What a gate's value means is under [the gate is a number](#things-that-look-like-bugs-and-arent).
$P_G$ = 0.99 is scenario 003's Kalman path. Last, the bank at work: 200 Monte Carlo runs of
one UKF are the 200 rows of one bank, so one `predict`, `innovate` and `update` step them all,
and NEES and NIS check that the filter knows its own uncertainty:

```python
import numpy as np

from radar_forge.tracking.bank import TrackBank
from radar_forge.tracking.filters import UnscentedTransform, innovate, predict, update
from radar_forge.tracking.measurement import DirectStateMeasurement
from radar_forge.tracking.metrics import consistency_interval, nees
from radar_forge.tracking.motion import ConstantVelocity

# 200 runs of one UKF as the 200 rows of one bank, measuring range alone.
motion = ConstantVelocity.bistatic_range(8.0)
model = DirectStateMeasurement(motion.state_layout, ["bistatic_range_m"])
ukf, noise_m2 = UnscentedTransform(), np.array([[43.27**2]])
n_runs, prior = 200, np.diag([43.27, 20.0]) ** 2
rng = np.random.default_rng(20260911)
start = np.array([36_000.0, 60.0])
truth = start + rng.multivariate_normal(np.zeros(2), prior, n_runs)
bank = TrackBank.empty(motion.state_layout).append(
    np.zeros((n_runs, 2)) + start,
    np.zeros((n_runs, 2, 2)) + prior,
    0.0,
    track_id=np.arange(1, n_runs + 1),
    status=np.zeros(n_runs),
)
own = np.arange(n_runs)  # row i takes measurement i
step_noise = motion.process_noise(np.zeros(2), 1.0)
for time_s in np.arange(1.0, 21.0):
    kick = rng.multivariate_normal(np.zeros(2), step_noise, n_runs)
    truth = motion.transition(truth, 1.0) + kick
    measured = truth[:, :1] + 43.27 * rng.standard_normal((n_runs, 1))
    bank = predict(bank, motion, ukf, time_s)
    innovation = innovate(bank, model, ukf, measured, noise_m2)  # every row, every measurement
    bank = update(bank, innovation, own)

print("NIS of every pair in one scan:", innovation.nis.shape)
low, high = consistency_interval(2, n_runs)
mean_nees = nees(bank.mean, bank.covariance, truth).mean()
print(f"mean NEES {mean_nees:.3f}, 99.9 % interval ({low:.3f}, {high:.3f})")
low, high = consistency_interval(1, n_runs)
print(f"mean NIS {innovation.nis[own, own].mean():.3f}, 99.9 % interval ({low:.3f}, {high:.3f})")
```

```text
NIS of every pair in one scan: (200, 200)
mean NEES 1.979, 99.9 % interval (1.567, 2.498)
mean NIS 1.079, 99.9 % interval (0.703, 1.362)
```

The truth here was drawn from the very motion model the filter assumes, so a correct filter's
mean NEES must lie in its interval, and after 20 scans both averages do. White-noise
acceleration never holds a turn, as scenario 003's aircraft does; the stepper's
`nees_fraction` checks the filter against that aircraft.

## Try it in a scenario

Run the UKF on S1 through the stepper, over its whole 120-scan window:

```bash
uv run python scripts/run_scenario.py config/scenario_003_ukf_fmcw_low_prf.toml
```

`[track]` prints its scores of the target's primary track: `range_rmse_m = 15.1152`,
`range_rate_rmse_mps = 12.0151`, `nees_fraction = 0.889831`, `confirmation_latency_scans = 2`
and `n_confirmed_tracks = 1`, and all 11 checks pass: the one track is confirmed in 118 of the
120 scans. `runs/scenario_003_ukf_fmcw_low_prf/` holds `tracks.csv` (one row per track per
scan, its `range_m` halved for display), `metrics.csv` and `track.png`.

**Knob:** in a copy of the TOML in `config/`, set `sigma_acceleration_mps2 = 0.6` in
`[tracking]` (0.3 m/s² radial: the filter now believes the aircraft barely accelerates), and run
it again. The filter trusts its prediction too much, so whenever the aircraft's rate changes the
track falls behind until its plots land outside the gate. `[track]` now counts **three**
confirmed tracks where there was one: the target's track broke and restarted. The primary track
is confirmed in only 63 scans, its range RMSE grows to 77.2 m and its rate RMSE to 16.6 m/s,
and the copy ends `2 check(s) failed`, on `range_rate_rmse_mps` and on `nees_fraction` (0.16).

For the hard case, run [scenario 003](../../config/scenario_003_tracking.toml) itself. Open
problems: [where does the tracker break?](../interns/tracker-breakpoint.md) and
[does it know its own uncertainty?](../interns/conformal-tracking.md)

## Things that look like bugs and aren't

- **A receding target has a positive rate but a negative Doppler.** The rate is the range's
  time derivative, so $F$ has $+T$, and $f_d = -\dot R_b / \lambda$.
- **The gate is a number, not a distance in metres.** It bounds $d^2$, which has no unit, and
  its value depends on the measurement's dimension. At the same $P_G$, 8.81 = 2.97² is a
  ±2.97σ window on range alone, and 11.62 bounds an ellipse on range and rate. A track that
  starts range-only and later uses the rate changes dimension mid-run, so the gate is never
  hard-coded.
- **A new scenario-003 track has a rate of zero.** With `initiator = "range_only"` a track is
  born from range alone: its rate is the prior's 0 m/s, with a standard deviation of
  `max_bistatic_range_rate_mps`, 400 m/s, because the plot's rate is folded and would start the
  track confidently wrong. It measures range alone until it holds ten ranges
  ([the scenario's tracker](#the-scenarios-tracker)).

## Limits

**Built, but not walked through:** scenario 011's IMM, JPDA family, PMBM (beyond
[page 7](07-many-targets.md)), existence and GOSPA; their docstrings and `spec/tracker-001.md`
describe them.

**Not yet supported:**

- an initiator for `BistaticMeasurement`: one bistatic measurement cannot fix a position, so
  `DirectStateInitiator` returns None for it. Add its tracks with `Tracker.seed`.

**Built-in assumptions.**

- Every measurement in a scan carries the scan's time, and scans arrive in time order; an
  out-of-sequence scan is rejected, not buffered.
- Covariances are positive definite, not just semidefinite: a zero variance in a prior, a seed
  or a scan's R is refused at the boundary (`check_covariances`).
- Track-aided unfolding takes one reference track per scan: a single-target policy.
- One target that gives several plots in one scan can start several tracks; only
  `"confirmed_first"` holds back a plot inside a confirmed track's gate. The fix belongs in
  detection, which keeps one plot per range cell (`merge_range_bins`).

## References

- Y. Bar-Shalom, X. R. Li and T. Kirubarajan, *Estimation with Applications to Tracking and
  Navigation*, Wiley, 2001: §5.2.4 (the Kalman filter, its innovation and covariance), §5.4.2
  (the NEES and NIS consistency tests), §5.5 (initialisation), §6.2 and §6.3.2 (continuous and
  discrete white-noise acceleration), §10.3 (the EKF).
- Y. Bar-Shalom and X. R. Li, *Multitarget-Multisensor Tracking: Principles and Techniques*,
  YBS Publishing, 1995: §2.3.2 (the validation gate), §2.6.1 (M-of-N track formation), §7.1.1
  (association as an assignment problem).
- S. S. Blackman, "Multiple hypothesis tracking for multiple target tracking," *IEEE Aerosp.
  Electron. Syst. Mag.*, vol. 19, no. 1, pp. 5–18, 2004 (the log-likelihood-ratio score).
- D. F. Crouse, "On implementing 2D rectangular assignment algorithms," *IEEE Trans. Aerosp.
  Electron. Syst.*, vol. 52, no. 4, pp. 1679–1696, 2016.
- L. Jiao, Q. Pan, Y. Liang and F. Yang, "A nonlinear tracking algorithm with range-rate
  measurements based on unbiased measurement conversion," *Proc. 15th Int. Conf. Inf. Fusion
  (FUSION)*, 2012 (the spherical seed).
- S. Särkkä, *Bayesian Filtering and Smoothing*, Cambridge University Press, 2013: ch. 5 (the
  EKF and UKF) and ch. 6 (one Gaussian filter, with the Taylor and unscented approximations).
- E. A. Wan and R. van der Merwe, "The unscented Kalman filter for nonlinear estimation,"
  *Proc. IEEE AS-SPCC*, 2000, pp. 153–158.
- R. A. Singer, "Estimating optimal tracking filter performance for manned maneuvering
  targets," *IEEE Trans. Aerospace and Electronic Systems*, vol. AES-6, no. 4, pp. 473–483,
  1970.
- N. J. Willis, *Bistatic Radar*, 2nd ed., SciTech Publishing, 2005, ch. 3 (bistatic range and
  its rate).
