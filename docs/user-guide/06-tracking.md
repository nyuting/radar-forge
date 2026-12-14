# 6. Tracking

This stage turns plots, scan after scan, into tracks. A **plot** is what
[detection](05-detection.md) reports of one echo on one scan: a bistatic range (the length of
the route from transmitter to target to receiver) and, on some radars, its rate or an azimuth.
A **track** is the tracker's running estimate of one target: where it is, how fast it moves,
how uncertain both are, and whether the tracker trusts it yet. From a staring radar's map its
state is the map's own: bistatic range and its rate, positive receding, so twice the slant range
and twice the radial velocity when monostatic (a rotating radar's tracks hold ENU position and
velocity). Tracking is the last stage of [the chain](README.md#the-chain).

## What this stage does

**The problem.** A plot says where a target was at one moment, with an error, and a scan also
brings false plots and misses some targets. Plots read one scan at a time give no velocity, do
not say which plot is which aircraft, and do not tell an aircraft from a false alarm.

**The idea.** Keep one track per target and predict where each should be on the next scan. Give
each track at most one plot from a window around its prediction, sized by how uncertain the
prediction is. Each plot taken, a *hit*, corrects its track; a track is *confirmed* (reported)
after a few hits and *deleted* after a few misses.

### One scan, worked

Two aircraft close on each other at 50 m/s each, and the radar measures bistatic range to 20 m
(one standard deviation) once a second. Scans 0 to 2 started two tracks from their plots and
confirmed them. Scan 3 brings three plots, a, b and c:

```
bistatic range, m     36,000    36,100    36,200    36,300    36,400    36,500
                      |         |         |         |         |         |
track 1 and its gate     [-----------1----------]
track 2 and its gate                [----------2-----------]
scan 3's plots                  a       b                               c
```

1. **Predict.** Each track moves its estimate on by 1 s, to 36,148 m and 36,252 m, each
   uncertain by 32.7 m. Where its plot should land is uncertain by that and the plot's own 20 m
   together: $\sqrt{32.7^2 + 20^2}$ = 38.4 m.
2. **Gate and cost.** A track considers only the plots within ±2.97 of those 38.4 m, ±114 m: its
   **gate**, the brackets above. b falls in both gates, a in track 1's alone, c in none. Each
   plot in a gate is costed by how surprising it is: its distance from the prediction in units
   of 38.4 m, squared, the *normalised innovation squared* (NIS). Track 1 costs a at 1.59 and b
   at 0.68; track 2 costs b at 3.49.
3. **Assign.** A plot goes to at most one track. b is nearer track 1, but if track 1 took it,
   track 2 would take nothing. The default rule, *global nearest neighbour* (GNN), makes as many
   pairs as the gates allow and then picks the cheapest such set: track 1 takes a and track 2
   takes b, 5.08 in all.
4. **Update.** Each track moves towards its plot by its own uncertainty's share of the total:
   track 1 from 36,148 m to 36,113 m, three quarters of the way to a, since its 32.7 m is larger
   than the plot's 20 m. Its uncertainty falls to 17.1 m, below both.
5. **Confirm or delete.** Both tracks count a fourth hit and stay confirmed.
6. **Start.** c is in no gate, so it starts track 3, *tentative*. Its starting plot is its first
   hit; two more within its first five scans confirm it (the rule is *3 of 5*), and it is
   deleted as soon as that can no longer happen.

Every scan runs these six steps. The tracks are the rows of one table, the *bank*, so each step
runs over all of them and all the scan's plots at once:

```mermaid
flowchart LR
    scan(["plots"]) --> p["1 Predict"] --> g["2 Gate and cost"] --> a["3 Assign"]
    a --> u["4 Update"] --> c["5 Confirm or delete"] --> s["6 Start"] --> out(["tracks"])
    out -. next scan .-> p
```

GNN is one rule for step 3: joint probabilistic data association (JPDA) shares a plot among the
tracks that could have made it, by probability, and multiple hypothesis tracking (MHT) keeps
several answers open for a few scans ([page 13](13-many-targets.md)). **Where to go next:**
[equations](#quantities-and-equations), [the code](#how-it-works-step-by-step), [run it](#try-it).

## Quantities and equations

The state is $[R_b, \dot R_b]$, $R_b = R_T + R_R$; every rate and acceleration in `[tracking]`
is of $R_b$, and only a figure or a CSV halves it (`figures.display_axes`). The worked values
are for [scenario 003's UKF on S1](../../config/scenario_003_ukf_fmcw_low_prf.toml), whose scans
come once a second and which measures range alone: S1's rate folds at ±15.30 m/s, against
targets of up to 200 m/s, so the filter infers the rate from the ranges.

| Quantity | Symbol | Equation | In the code | Scenario 003, UKF on S1 |
| :-- | :-- | :-- | :-- | --: |
| State and its covariance | $\mathbf{x}$, $P$ | mean and covariance of the estimate | a row of `TrackBank.mean`, `.covariance` | $[R_b, \dot R_b]$ |
| Transition over a step $T$ | $F$ | $R_b \to R_b + T\dot R_b$, $\dot R_b \to \dot R_b$ | `ConstantVelocity.bistatic_range(...).jacobian` | $T$ = 1 s |
| Process-noise intensity | $q$ | $q = 2\sigma_a^2\tau$ (`white_noise = "continuous"`) | `ConstantVelocity.bistatic_range(sigma_acceleration_mps2, ...)` | 2 × 8² × 1 = 128 m²/s³ |
| Process noise over a step | $Q(T)$ | $q$ times the matrix below | `.process_noise` | [[42.667, 64], [64, 128]] m², m²/s, m²/s² |
| Predict | $\mathbf{x}^-$, $P^-$ | $\mathbf{x}^- = F\mathbf{x}$, $P^- = FPF^\mathsf{T} + Q$ | `predict` | — |
| Measurement noise | $R_z$ | one bin over $\sqrt{12}$ (a uniform error across the bin), on the diagonal | `ScenarioTracker.noise_covariance` | 149.896 m / $\sqrt{12}$ = 43.27 m |
| Innovation | $\boldsymbol{\nu}$ | $\boldsymbol{\nu} = \mathbf{z} - h(\mathbf{x}^-)$ | `innovate`, `Innovation.innovation` | — |
| Innovation covariance | $S$ | $S = HP^-H^\mathsf{T} + R_z$ | `Innovation.innovation_covariance` | — |
| Normalised innovation squared (NIS) | $d^2$ | $d^2 = \boldsymbol{\nu}^\mathsf{T} S^{-1} \boldsymbol{\nu}$ | `Innovation.nis` | — |
| Gate | $\gamma$ | accept when $d^2 \le \gamma = \chi^2_m(P_G)$ | `chi_square_gate_threshold`, `gate` | $P_G$ = 0.997 (below) |
| Kalman gain | $K$ | $K = P_{xz}S^{-1}$, with $P_{xz} = P^-H^\mathsf{T}$ | `update` | — |
| Update | $\mathbf{x}^+$, $P^+$ | $\mathbf{x}^+ = \mathbf{x}^- + K\boldsymbol{\nu}$; $P^+$ below | `update` | — |
| Normalised estimation error squared (NEES) | $\epsilon$ | $\epsilon = \mathbf{e}^\mathsf{T} P^{-1} \mathbf{e}$, $\mathbf{e} = \mathbf{x}_{\mathrm{true}} - \hat{\mathbf{x}}$ | `metrics.nees` | inside its interval in 0.89 of the confirmed scans |
| Confirmation | M of N | M hits in a track's first N scans | `LifecyclePolicy` | 3 of 5 |

Symbols used only on this page: $\sigma_a$, the standard deviation of the acceleration of $R_b$;
$\tau$, how long one acceleration lasts; $\mathbf{z}$, a measurement; $h$, the measurement model,
$H$ its Jacobian; $P_{xz}$, the state-measurement cross-covariance; $m$, the measurement's
dimension; $P_G$, the gate probability.

The motion model gives $F$ and, for continuous white-noise acceleration, $Q$:

$$F = \begin{bmatrix} 1 & T \\ 0 & 1 \end{bmatrix}, \qquad
Q(T) = q\begin{bmatrix} T^3/3 & T^2/2 \\ T^2/2 & T \end{bmatrix}$$

$qT$ is the rate variance a random acceleration adds over a step, and $qT^3/3$ the range variance
that rate error builds meanwhile ([the discrete form](#choosing-the-process-noise)).

`update` forms $P^+$ in the Joseph form, positive semidefinite for any gain, when the
linearisation hands it $H$ (`TaylorLinearisation`: KF, EKF), and in the short form when it hands
none (`UnscentedTransform`: UKF); at the optimal $K$ they are equal (Bar-Shalom §5.2.4):

$$P^+ = (I - KH)\,P^-(I - KH)^\mathsf{T} + K R_z K^\mathsf{T}
\quad \text{(KF, EKF)}, \qquad P^+ = P^- - K S K^\mathsf{T} \quad \text{(UKF)}$$

On range alone the gain on range is $P^-_{RR}/(P^-_{RR} + \sigma_R^2)$, the prediction's share
of the total variance, and $P^+_{RR} = P^-_{RR}\sigma_R^2/(P^-_{RR} + \sigma_R^2)$: the two
variances combine like resistors in parallel, below both (32.7 m and 20 m give 17.1 m).

The gate bounds $d^2$, which has no unit; a true plot passes it a fraction $P_G$ of the time.
At $P_G$ = 0.997, 8.81 = 2.97² on range alone is a window of ±2.97 $\sqrt{S}$ about the
prediction, and 11.62 on range and rate an ellipse (at 0.99: 6.63 and 9.21 on scenario 003's
Kalman path, 9.21 on scenario 011's range and azimuth). So the gate is never hard-coded: a track
that starts on range alone and later measures the rate changes $m$ mid-run.

A consistent filter, one whose $P$ matches its real errors, has a NEES that is $\chi^2$ with as
many degrees of freedom as the state has (and a NIS with $m$; `tests/tracking/test_filters.py`
checks both over independent runs). Below its interval it is *underconfident*:
$P$ too large, a wide gate that lets in false plots. Above, *overconfident*: true plots fall
outside its gate and the track breaks ([the knob](#try-it-in-a-scenario)). `nees_fraction` is
the share of confirmed scans whose NEES lies in $\chi^2_2$'s two-sided 95 % interval, 0.051 to 7.38.

## How it works, step by step

A row of the `TrackBank` is one track: its ID, mean and covariance, the time they are for, its
status (`TENTATIVE`, `CONFIRMED`, `COASTING` or `DELETED`), its counts of hits, misses in a row and
scans, the time of its last hit, for this scan the measurement it took and that pair's NIS, and,
under an `ExistencePolicy` or an IMM, its existence and its modes. A *miss* is a scan that covers a
live track and gives it no hit; a confirmed track that misses *coasts* on its prediction until its
next hit; a track is *live*, and gates, while its last hit is at most `max_coast_time_s` old.

`Tracker.process(scan)` takes one `Scan`, one sensor's measurements `(n_meas, m)` at one time
with their R (and the clutter density at each, where a rule needs it), runs these steps on every
row and measurement at once, and returns the bank with this scan's deleted rows in it once;
`tracker.bank` keeps the living. A scan that raises, or a refused `Tracker.seed`, changes nothing.

1. **Predict** (`tracker.py`: `Tracker._predict`). `predict` moves the rows the scan covers (all,
   unless a [`DetectableTracks`](#how-a-scan-reaches-the-tracker) picks some) to its time.
2. **Gate and cost** (`filter_steps.py`: `FilterSteps.gate_and_cost`). `innovate` forms every
   row's innovation against every measurement from one batched Cholesky factorisation of S; `gate`
   keeps a pair whose NIS is at most the gate. A `model_selector` may offer a row several models,
   best first (range and rate, then range alone, a `marginal`); a pair keeps the first it passes,
   and costs its NIS or its negative log-likelihood ratio $-\ln g + \ln \lambda$ ($g$ its
   likelihood, $\lambda$ a clutter density per model). Only the ratio compares dimensions; under
   `cost="nis"` a scan that mixes them raises.
3. **Assign** (`tracker.py`: `Tracker._weigh`, then `Tracker._assign`). The tracker asks its
   associator (the `Associator` protocol in `association.py`) two questions, in order; MHT, an
   associator with a `hypothesise` method, never gets here ([page 13b](13b-mht-in-the-code.md)).
   - `weights(log_likelihood, in_gate, ...)`: a rule that weighs,
     `JointProbabilisticDataAssociation`, answers with `AssociationWeights`, each row's weight on
     each measurement and on none; a rule that only assigns answers None.
   - `assign(cost, in_gate)`, asked only of a rule that answered None, such as
     `GlobalNearestNeighbour` (`scipy.optimize.linear_sum_assignment`, as in the worked scan):
     each row's measurement (-1 for none), and the measurements left over. By default
     (`assignment="confirmed_first"`) confirmed tracks pick first and tentative tracks from what
     is left; `"joint"` assigns all at once.

   A JPDA weight is the probability, given the scan's plots and that the target exists, that a plot
   is that target's; the last column is the probability that none is. JPDA lists every *joint event*
   of a cluster of tracks sharing plots (each track takes at most one plot of its gate, each plot at
   most one track), scores it the product of $P_D g / \lambda$ for each track that took a plot and
   $1 - P_D P_G$ for each that took none, normalises, and sums the events that give a track a plot.
   In the worked scan, at $P_D$ = 0.9 and one false plot per km a scan, track 1 weighs a 0.895, b
   0.083 and none 0.022: every event in which it takes b leaves track 2 a miss. Confirmed tracks are
   weighed together (JIPDA under an `ExistencePolicy`), and under `"joint"` so are all; under
   `"confirmed_first"` a tentative one is weighed alone (PDA, IPDA) outside confirmed gates.
4. **Update** (`filter_steps.py`: `FilterSteps.update`, `FilterSteps.update_by_weights`).
   Correct each assigned row (`update`) through the model its pair passed, reusing step 2's
   innovation; the row has a hit. A weighed row is corrected by every measurement in its gate at
   once, each in proportion to its weight (`update_weighted`). It has a hit when its plots are
   together likelier than none, their weights summing to over one half, and the likeliest is
   recorded as the one it took. Under an `ExistencePolicy` it takes the association's existence.
5. **Confirm or delete** (`tracker.py`: `Tracker._confirm_or_delete`). Count a hit or a miss for
   every live row, then apply `LifecyclePolicy`:
   - A tentative track is confirmed on its M-th hit within its first N scans, and deleted once
     M is out of reach.
   - Any track is deleted after `n_delete_misses` misses in a row; a confirmed one only after
     `n_reacquire_misses` more. When that allows more, on a confirmed track's
     `n_delete_misses`-th miss in a row the coordinates in `reacquire_reset` go back to the
     initiator's prior variance: its gate widens, and it can find its target again under the
     same ID.
   - An `ExistencePolicy` (JIPDA) replaces M-of-N and `n_delete_misses`: a track is confirmed
     when its target's probability of existing reaches `confirm`, and deleted below `delete`;
     coasting and `reacquire_reset` are unchanged.
   - Under either, a row no longer live is deleted, and so, with `max_position_sigma_m` set, is a
     confirmed track whose position standard deviation along its worst direction exceeds it.
     The rows the scan did not cover then rejoin the bank as they were
     (`Tracker._rejoin_uncovered`).
6. **Start** (`tracker.py`: `Tracker._start`). The tracker's one initiator starts a row from each
   measurement no row took. Its starting plot is its first hit, so it is tentative unless that
   confirms it: M-of-N with M = 1, or an existence policy whose `initial` reaches `confirm`. A
   measurement starts no row when:
   - under `"confirmed_first"`, it lies inside a confirmed track's gate: it is likelier a second
     plot of that target than a new one;
   - under an associator that weighs, it lies inside the gate of any track that was weighed: it
     has already moved that track;
   - the clutter density at it exceeds `max_birth_clutter_density`: there a false plot is
     likelier than a new target (a `Scan` without `clutter_density` sets no such limit);
   - the initiator returns None for a model it cannot seed a state from ([limits](#limits)).

   `DirectStateInitiator` copies the measured coordinates and their R into a prior (with
   `seed_names`, only those named). `SphericalInitiator` (scenario 011) seeds from a plot's range
   and azimuth: an angle error swings the measured point along an arc about the radar, so the seed
   is the mean of where the target can be given the plot, a little inside the arc, with its
   covariance (`spherical_to_enu_moments`, after Jiao et al.). For a plot 20 km out it moves 0.07 m
   at scenario 011's errors (33.4 m, 0.15°), and 99.75 m at 10 m and 0.1 rad. At both, its mean NEES
   over 20,000 plots lies inside the 99.9 % interval of a mean of 20,000 χ² draws
   (`consistency_interval`); at 0.1 rad its NEES spreads more, and the test widens the interval to
   match. For a fixed target it is not unbiased, but beats the unbiased conversion's mean squared
   error ([`test_tracker.py`](../../tests/tracking/test_tracker.py)).

### How a scan reaches the tracker

`ScenarioTracker(scenario)` builds a `Tracker` from `[tracking]`: `linearisation` (`"taylor"`, the
KF or EKF; `"unscented"`, the UKF), `white_noise`, `initiator`, `cost`, `assignment`, `association`,
the lifecycle counts. Its `process` takes one radar scan and returns a `(bank, association)` pair
per `Scan` it ran; `association` holds a weighting associator's clusters, None for GNN, MHT, PMBM.

- **Staring**, an *IQ scenario* (003): the radar sees the whole scene at once and detects its plots
  as pages 1–5 do. `process(scan_plots, time_s)` makes the accepted `Plots` one `Scan`, each plot
  carrying the map's uniform clutter density (one false plot a scan over the range period and the
  rate span a plot can take). Range is measured modulo the map's period, 149,896 m for S1, while the
  state stays continuous. The rate is measured only where it cannot fold: after dual-PRF pairing,
  from one burst whose rate interval covers `max_bistatic_range_rate_mps`, or, with
  `rate_unfolding = "track_aided"`, once a track holds enough ranges for their least-squares
  slope to fix the fold (ten on S1; the rule is in `ScenarioTracker`'s docstring); otherwise range alone.
- **Rotating**, a *plot-level scenario* (the four 011 variants with a `[sensor]`):
  `process(scan_plots)` takes a `PlotScan`, one rotation's plots, each at the time the beam
  crossed its azimuth, drawn from the truth by `simulate_scans` to spare the IQ chain's cost.
  It cuts them by azimuth into `n_sectors` `Scan`s at their sectors' centre times (one with
  `n_sectors = 1`). The `Tracker`'s `detectable_tracks` picks the tracks whose azimuth,
  extrapolated to a sector's time, lies in it; a track outside is neither predicted, gated nor
  charged a miss: its row keeps its own time until a sector covers it. The state is ENU position
  and velocity on the ground plane, z is (horizontal range, azimuth), and each plot carries the
  clutter density at it, by `clutter_density_source`: the scene's (`"oracle"`) or a `ClutterMap`'s
  (`"map"`).

### Choosing the associator and the motion model

| Choice | `[tracking]` keys | IQ scenario | Plot-level scenario |
| :-- | :-- | :-- | :-- |
| GNN | `association = "gnn"`, the default; with `detection_probability`, a pair costlier than ln(P_D / (1 − P_D P_G)) is left unassigned | yes | yes |
| JPDA; JPDA* and set JPDA, which stop nearby tracks merging | `association = "jpda"`, `coalescence = "none"`, `"jpda_star"` or `"set"`, and `detection_probability` | with one measurement model a scan | yes |
| JIPDA: JPDA that also weighs whether each target exists | as JPDA, with `existence = true` and `survival_probability` | as JPDA | yes |
| MHT ([page 13](13-many-targets.md)) | `association = "mht"`, `detection_probability`, `k_best`, `n_scan_depth`, `confirm_score`, `delete_drop` | as JPDA | yes |
| PMBM: MHT's sets of possible tracks, plus a density of targets not yet seen | `trackers = [..., "pmbm"]` beside the configured tracker, or `ScenarioTracker(scenario, "pmbm")`; `detection_probability`, `birth_intensity_per_scan`, `survival_probability`, `prune_existence`, `prune_weight` | refused; `trackers` not read | yes, on one CV model |
| IMM: several motion models per track, mixed by their probabilities | `motion = "imm"`: modes CV quiet, constant turn and CV agile, `mode_sigma_acceleration_mps2`, `sojourn_time_s`, `turn_rate_noise_density_rad2ps3`, `turn_rate_sigma_degps` | not read: the state is range and rate | yes, under GNN, JPDA or MHT; PMBM takes the agile mode alone |

`ScenarioTracker` refuses, when it is built and not on the first scan, what it cannot run:

- JPDA or MHT beside a range-only fallback: they weigh or branch on one measurement model a
  scan, and a fallback (`range_only_retry = true` or `rate_unfolding = "track_aided"`, as in
  both `scenario_003_tracking*.toml` files) offers two. The three `scenario_003_ukf_*` files
  offer one: with `association = "jpda"` and `detection_probability = 0.9` the dual-PRF one
  passes all 11 checks, a range RMSE of 5.05 m as under GNN.
- PMBM or `seed_truth` on an IQ scenario: PMBM needs a plot-level scenario's `[sensor]` and ENU
  state, and `seed_truth` its trajectories.
- `existence = true` beside `association = "gnn"`: GNN weighs no probability that a target
  exists (`Tracker` refuses the pair too).

`uv run python scripts/run_scenario.py config/scenario_011_terminal_dense.toml --scans 10` runs
an IMM under JIPDA with a clutter map, and GNN, MHT and PMBM beside it on the same plots, in
a minute or two, and passes the checks a ten-scan run can make; one, `measured_pd`, needs more
scans.

### Choosing the process noise

The process noise says how far a target may stray from constant velocity:
`sigma_acceleration_mps2`, $\sigma_a$ (a largest acceleration read as a 3σ bound, over 3), and
`acceleration_correlation_time_s`, $\tau$, roughly how long one acceleration lasts.
`"continuous"` makes them the intensity $q$ above, Singer's (for steps long against $\tau$), so
$Q$ depends only on the time elapsed. `"discrete"` holds one acceleration through each step,
$Q(T) = \sigma_a^2 \begin{bmatrix} T^4/4 & T^3/2 \\ T^3/2 & T^2 \end{bmatrix}$, so at
$\sigma_a$ = 10 m/s² two 0.5 s predictions add a rate variance of 50 m²/s² where one 1 s
prediction adds 100 (`"continuous"` adds 200 both ways): what the filter believes depends on how
often it predicts. With a fixed scan period either works once $\sigma_a$ is tuned to it (scenario
003's Kalman path uses `"discrete"`); where a track's step varies, as when it waits for its
sector, choose `"continuous"`.

### What's in the package

**Tracker** code estimates, **scoring** compares with the truth, **simulation** makes a plot-level
scenario's truth and plots; the last five live outside `radar_forge.tracking`, which exports
`Scan` and `Tracker`.

| Module | Kind | What it is for |
| :-- | :-- | :-- |
| `tracking/motion.py` | tracker | Coordinate layouts and motion models: what each slot of a state holds, and how the state moves. `CoordinateLayout` (each slot's name, unit and period), `ConstantVelocity`, `ConstantAcceleration`, `ConstantTurn`; `check_covariances`, the one boundary check. |
| `tracking/measurement.py` | tracker | Measurement models: what a sensor reports of a state, h(x) and its Jacobian H. `DirectStateMeasurement`, `SphericalMeasurement`, `BistaticMeasurement`, `marginal`. |
| `tracking/bank.py` | tracker | The track bank: every track a row of one immutable struct of arrays. `TrackBank`, `TrackStatus`, `is_confirmed`, `TrackSnapshot`. |
| `tracking/filters.py` | tracker | The Gaussian filter over a bank of tracks: the KF, EKF and UKF written once. `predict`, `innovate`, `update`, `update_weighted`, through `TaylorLinearisation` or `UnscentedTransform`. |
| `tracking/initiation.py` | tracker | Track initiators: a new track's mean and covariance from one measurement. `DirectStateInitiator`, `SphericalInitiator`. |
| `tracking/association.py` | tracker | Gating and assignment: which measurement belongs to which track, for a whole scan at once. `Associator`, `GlobalNearestNeighbour`, `JointProbabilisticDataAssociation`, `murty_k_best`. |
| `tracking/lifecycle.py` | tracker | When a track is confirmed or deleted: M-of-N with miss counts, or by existence (JIPDA). `LifecyclePolicy`, `ExistencePolicy`. |
| `tracking/imm.py` | tracker | The interacting multiple model (IMM): a track's estimate under several motion models at once. |
| `tracking/hypotheses.py` | tracker | Track-oriented MHT: defer data association over trees of candidate measurement histories. [Page 13](13-many-targets.md). |
| `tracking/extension.py` | tracker | One scan's extension of the global hypotheses, for MHT and PMBM: cluster, rank and branch. |
| `tracking/global_hypotheses.py` | tracker | Global hypotheses held as pairs over the leaves, and the two functions MHT and PMBM prune with. |
| `tracking/pmbm.py` | tracker | PMBM: undetected targets as a Poisson density, the detected as weighted sets of possible tracks. `PmbmTracker`. |
| `tracking/clutter_map.py` | tracker | The clutter map: the clutter density per (m rad) per scan, learnt from the plots. `ClutterMap`. |
| `tracking/filter_steps.py` | tracker | The filter's steps over a bank of rows: predict, gate and cost, and update. `FilterSteps`, `GatedPairs`. |
| `tracking/tracker.py` | tracker | The tracker's scan loop: predict, gate and cost, assign, update, confirm or delete, and start. `Scan`, `Tracker`, `DetectableTracks`. |
| `tracking/metrics.py` | scoring | Scores of a tracker against the truth: filter consistency and accuracy. `nees`, `consistency_interval`, `rmse`, `gospa`, `trajectory_gospa`. |
| `scenario_tracker.py` | tracker | A scenario's tracker: the [tracking] table built into one tracker, fed one scan at a time. `ScenarioTracker`. |
| `trajectory.py` | simulation | Closed-form trajectories: the true path of a target, evaluated exactly at any time. `Trajectory`, a chain of `Leg`s. |
| `plot_simulator.py` | simulation | A plot-level simulator: the plots a rotating surveillance radar makes of a scene, scan by scan. `simulate_scans`. |
| `verify/chain.py` | scoring | The chain's five stages: geometry, iq, rd, detect and track. Its `track` stage scores one target's tracks against `[verify]`. |
| `verify/multitarget.py` | scoring | The multitarget stage: many targets through the plot model and a configured tracker. |

## Try it

```python
import numpy as np

from radar_forge.tracking import Scan, Tracker
from radar_forge.tracking.association import GlobalNearestNeighbour, chi_square_gate_threshold
from radar_forge.tracking.association import joint_probabilistic_data_association as jpda
from radar_forge.tracking.filters import TaylorLinearisation, innovate, predict
from radar_forge.tracking.initiation import DirectStateInitiator
from radar_forge.tracking.lifecycle import LifecyclePolicy
from radar_forge.tracking.measurement import DirectStateMeasurement
from radar_forge.tracking.motion import ConstantVelocity

# State: bistatic range and its rate. A plot is a bistatic range alone, sigma 20 m.
motion = ConstantVelocity.bistatic_range(8.0)  # sigma_a of bistatic range, m/s^2
model = DirectStateMeasurement(motion.state_layout, ["bistatic_range_m"])
noise_m2 = np.array([[20.0**2]])
kalman = TaylorLinearisation()  # on a linear model, the Kalman filter
# The range is taken from the plot; only the rate prior, 0 +- 100 m/s, is used.
initiator = DirectStateInitiator([0.0, 0.0], np.diag([1.0, 100.0**2]))
policy = LifecyclePolicy(n_confirm_hits=3, n_confirm_scans=5)
gnn = GlobalNearestNeighbour()
tracker = Tracker({"range": model}, motion, kalman, 0.997, gnn, initiator, policy)  # 0.997: P_G

# Scans 0 to 2, 1 s apart: two aircraft closing at 50 m/s each, one plot each a scan.
for time_s, plots_m in enumerate([[36_000, 36_400], [36_050, 36_350], [36_100, 36_300]]):
    bank = tracker.process(Scan(time_s, np.c_[plots_m], noise_m2, "range"))
    print(f"scan {time_s}:", ", ".join(s.status.name.lower() for s in bank.snapshots()))

# Scan 3: plots a, b and c. Predict, gate and cost by hand, as process does inside.
plots_m = np.c_[[36_100.0, 36_180.0, 36_500.0]]
predicted = predict(tracker.bank, motion, kalman, 3.0)
innovation = innovate(predicted, model, kalman, plots_m, noise_m2)  # all pairs: nis is (2, 3)
gate = chi_square_gate_threshold(0.997, 1)
print(f"gate: NIS at most {gate:.2f} (range), {chi_square_gate_threshold(0.997, 2):.2f} (and rate)")
for row, track_id in enumerate(predicted.track_id):
    range_m, sigma_m = predicted.mean[row, 0], np.sqrt(predicted.covariance[row, 0, 0])
    half_m = np.sqrt(gate * innovation.innovation_covariance[row, 0, 0, 0])
    nis = "  ".join(f"{d2:5.2f}" if d2 <= gate else "  out" for d2 in innovation.nis[row])
    print(
        f"track {track_id}: {range_m:.0f} +- {sigma_m:.1f} m, gate +-{half_m:.0f} m;"
        f" NIS of a, b, c: {nis}"
    )

bank = tracker.process(Scan(3.0, plots_m, noise_m2, "range"))
for track in bank.snapshots():
    plot = "abc"[track.measurement_index]
    print(
        f"track {track.track_id}: plot {plot}, {track.status.name.lower()}, {track.mean[0]:.0f}"
        f" +- {np.sqrt(track.covariance[0, 0]):.1f} m, hits {track.n_hits}"
    )

# The same scan under JPDA, one false plot per km a scan: each row's weight on a, b, c, none.
in_gate, clutter = innovation.nis <= gate, np.full(3, 1e-3)
weights = jpda(
    innovation.log_likelihood,
    in_gate,
    clutter_density=clutter,
    detection_probability=0.9,
    gate_probability=0.997,
).weights
print("JPDA weights:", weights.round(3).tolist())
```

```text
scan 0: tentative, tentative
scan 1: tentative, tentative
scan 2: confirmed, confirmed
gate: NIS at most 8.81 (range), 11.62 (and rate)
track 1: 36148 +- 32.7 m, gate +-114 m; NIS of a, b, c:  1.59   0.68    out
track 2: 36252 +- 32.7 m, gate +-114 m; NIS of a, b, c:   out   3.49    out
track 1: plot a, confirmed, 36113 +- 17.1 m, hits 4
track 2: plot b, confirmed, 36199 +- 17.1 m, hits 4
track 3: plot c, tentative, 36500 +- 20.0 m, hits 1
JPDA weights: [[0.895, 0.083, 0.0, 0.022], [0.0, 0.862, 0.0, 0.138]]
```

## Try it in a scenario

```bash
uv run python scripts/run_scenario.py config/scenario_003_ukf_fmcw_low_prf.toml
```

Over 120 scans `[track]` scores the target's primary track: `range_rmse_m = 15.1152`,
`range_rate_rmse_mps = 12.0151`, `nees_fraction = 0.889831`, `confirmation_latency_scans = 2`,
`n_confirmed_tracks = 1`; all 11 checks pass, and the track is confirmed in 118 of the 120 scans.
`runs/scenario_003_ukf_fmcw_low_prf/` holds `tracks.csv`, `metrics.csv` and `track.png`. A run
shorter than twice `n_confirm_scans` skips the `[track]` checks (`verify/chain.py`).

**Knob:** in a copy of the TOML in `config/`, set `sigma_acceleration_mps2 = 0.6` in
`[tracking]` (0.3 m/s² radial: the filter now believes the aircraft barely accelerates). The
filter trusts its prediction too much, so whenever the aircraft's rate changes the track falls
behind until its plots land outside the gate: `[track]` counts **three** confirmed tracks, the
target's track broken and restarted. The primary track is confirmed in only 63 scans, its range
RMSE grows to 77.2 m and its rate RMSE to 16.6 m/s, and the copy ends `2 check(s) failed`, on
`range_rate_rmse_mps` and on `nees_fraction` (0.16).

For the hard case, run [scenario 003](../../config/scenario_003_tracking.toml) itself. Open
problems: [where does the tracker break?](../interns/tracker-breakpoint.md) and
[does it know its own uncertainty?](../interns/conformal-tracking.md)

## Things that look like bugs and aren't

- **A receding target has a positive rate but a negative Doppler.** The rate is the range's time
  derivative, so $F$ has $+T$ and $Q$'s off-diagonal is positive, and $f_d = -\dot R_b / \lambda$.
- **A new scenario-003 track has a rate of zero.** With `initiator = "range_only"` its rate is
  the prior's 0 ± 400 m/s (`max_bistatic_range_rate_mps`): the plot's rate is folded, and would
  start it confidently wrong ([until it unfolds](#how-a-scan-reaches-the-tracker)).

## Limits

**Built, not walked through:** scenario 011's IMM, PMBM
(beyond [page 13b](13b-mht-in-the-code.md#what-pmbm-shares-and-where-it-differs)),
existence and GOSPA, which their docstrings and `spec/tracker-001.md` describe. **Not yet
supported:** an initiator for `BistaticMeasurement`: one bistatic measurement cannot fix a position,
so `DirectStateInitiator` returns None for it. Add its tracks with `Tracker.seed`.

**Built-in assumptions:**
- Every measurement in a scan carries the scan's time, and scans arrive in time order; an
  out-of-sequence scan is rejected, not buffered.
- Covariances are positive definite, not just semidefinite: a zero variance in a prior, a seed
  or a scan's R is refused at the boundary (`check_covariances`).
- Track-aided unfolding takes one reference track per scan: a single-target policy.
- One target that gives several plots in one scan can start several tracks, except as
  [Start](#how-it-works-step-by-step) holds them back. The fix belongs in detection, which
  keeps one plot per range cell (`merge_range_bins`).

## References

- Y. Bar-Shalom, X. R. Li and T. Kirubarajan, *Estimation with Applications to Tracking and
  Navigation*, Wiley, 2001: §5.2.4 (the Kalman filter, its innovation and covariance), §5.4.2 (the
  NEES and NIS consistency tests), §5.5 (initialisation), §6.2 and §6.3.2 (continuous and discrete
  white-noise acceleration), §10.3 (the EKF).
- Y. Bar-Shalom and X. R. Li, *Multitarget-Multisensor Tracking: Principles and Techniques*, YBS
  Publishing, 1995: §2.3.2 (the validation gate), §2.6.1 (M-of-N track initiation), §7.1.1
  (association as an assignment problem).
- Y. Bar-Shalom, F. Daum and J. Huang, "The probabilistic data association filter," *IEEE Control
  Syst. Mag.*, vol. 29, no. 6, pp. 82–100, 2009 (PDA and JPDA weights).
- S. S. Blackman, "Multiple hypothesis tracking for multiple target tracking," *IEEE Aerosp.
  Electron. Syst. Mag.*, vol. 19, no. 1, pp. 5–18, 2004 (the log-likelihood-ratio score).
- D. F. Crouse, "On implementing 2D rectangular assignment algorithms," *IEEE Trans. Aerosp.
  Electron. Syst.*, vol. 52, no. 4, pp. 1679–1696, 2016.
- L. Jiao, Q. Pan, Y. Liang and F. Yang, "A nonlinear tracking algorithm with range-rate
  measurements based on unbiased measurement conversion," *Proc. 15th Int. Conf. Inf. Fusion
  (FUSION)*, 2012 (the spherical seed).
- S. Särkkä, *Bayesian Filtering and Smoothing*, Cambridge University Press, 2013: ch. 5 (the EKF
  and UKF) and ch. 6 (one Gaussian filter, with the Taylor and unscented approximations).
- E. A. Wan and R. van der Merwe, "The unscented Kalman filter for nonlinear estimation," *Proc.
  IEEE AS-SPCC*, 2000, pp. 153–158.
- R. A. Singer, "Estimating optimal tracking filter performance for manned maneuvering targets,"
  *IEEE Trans. Aerospace and Electronic Systems*, vol. AES-6, no. 4, pp. 473–483, 1970.
- N. J. Willis, *Bistatic Radar*, 2nd ed., SciTech Publishing, 2005, ch. 3 (bistatic range and its
  rate).
