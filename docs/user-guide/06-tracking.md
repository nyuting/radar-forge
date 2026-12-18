# 6. Tracking

This stage, the last of [the chain](README.md#the-chain), turns plots, scan after scan, into
tracks. A **plot** is what [detection](05-detection.md) reports of one echo on one scan: a
bistatic range (the length of the route from transmitter to target to receiver) and, on some
radars, its rate or an azimuth. A **track** is the tracker's running estimate of one target:
where it is, how fast it moves, how uncertain both are, and whether the tracker trusts it yet.

## What this stage does

**The problem.** A plot says where a target was at one moment, with an error; a scan also brings
false plots and misses some targets. One scan's plots give no velocity, do not say which plot is
which aircraft, and do not tell an aircraft from a false plot.

**The idea.** Keep one track per target and predict it to each next scan, where it takes at most one
plot from a window sized by its uncertainty. Each plot it takes is a *hit* and corrects it; a few
hits *confirm* the track (it is reported from then on), and a few misses delete it.

### One scan, worked

Two aircraft close on each other at 50 m/s each, and the radar measures bistatic range to 20 m
(one standard deviation) once a second. Scans 0 to 2 started two tracks from their plots and
confirmed them. Scan 3 brings three plots: a at 36,100 m, b at 36,180 m and c at 36,500 m.

```
bistatic range, m     36,000    36,100    36,200    36,300    36,400    36,500
track 1 and its gate     [-----------1----------]
track 2 and its gate                [----------2-----------]
scan 3's plots                  a       b                               c
```

1. **Predict.** Each track moves on 1 s, to 36,148 m and 36,252 m. Its range is now uncertain by
   32.7 m, up from 18.2 m after scan 2, widened by its uncertain rate over 1 s
   ([the sum](#quantities-and-equations)). With the plot's 20 m, where its plot lands is
   uncertain by $\sqrt{32.7^2 + 20^2}$ = 38.4 m.
2. **Gate and cost.** A track considers only the plots within ±2.97 of those 38.4 m, ±114 m: its
   **gate**, the brackets above. It holds a true plot 99.7 % of the time, the gate probability
   $P_G$. b falls in both gates, a in track 1's alone, c in none. Each plot in a gate costs how
   surprising it is: its distance from the prediction in units of 38.4 m, squared, the
   *normalised innovation squared* (NIS). Track 1 costs a at 1.59 and b at 0.68, track 2 b at 3.49.
3. **Assign.** A plot goes to at most one track. The default rule, *global nearest neighbour* (GNN),
   makes as many pairs as the gates allow, then picks the set whose costs sum least. Track 1 is
   nearer b but takes a, as track 2 has no other plot: 1.59 + 3.49 = 5.08. Other rules [share a plot
   by probability or keep several answers open](#choosing-the-associator-and-the-motion-model).
4. **Update.** Each track moves towards its plot, and the less certain its prediction, the further
   it moves. Track 1's 32.7 m is larger than the plot's 20 m, so it moves 0.73 of the way to a, to
   36,113 m ([the gain](#quantities-and-equations)). Its uncertainty falls to 17.1 m.
5. **Confirm or delete.** Both stay confirmed. By default, 5 misses in a row delete a confirmed
   track.
6. **Start.** c is in no gate, so it starts track 3, *tentative*: not yet confirmed. Two more hits
   in its first five scans confirm it (*3 of 5*); it is deleted once 3 of 5 is out of reach.

Each step runs on all the tracks at once, as the rows of one table, the *bank*. **Next:**
[equations](#quantities-and-equations), [code](#how-it-works-step-by-step), [run it](#try-it).

## Quantities and equations

On a staring radar's map (an IQ scenario) a track's state is the map's own, $[R_b, \dot R_b]$
([conventions](README.md#conventions-used-on-every-page)); every rate and acceleration in
`[tracking]` is of $R_b$, and only a figure or a CSV halves it (`figures.display_axes`). A
rotating radar's tracks hold [ENU position and velocity](#how-a-scan-reaches-the-tracker). The
worked values are for scenario 003's unscented Kalman filter (UKF) on S1, which measures range
alone once a second. Its rate [folds](README.md#conventions-used-on-every-page) at ±15.30 m/s,
against targets of up to 200 m/s, so the filter infers the rate from the ranges
([the TOML](../../config/scenario_003_ukf_fmcw_low_prf.toml)).

Symbols used only on this page: $\sigma_a$, the standard deviation of the acceleration of $R_b$;
$\tau$, how long one acceleration lasts; $\mathbf{z}$, a measurement, of dimension $m$; $h$, the
measurement model, and $H$ its Jacobian. $P_{xz}$ is the state-measurement cross-covariance, $P_G$
the gate probability, and $P_D$ the probability that a target gives a plot on a scan
(`detection_probability`).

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

The motion model gives $F$ and, for continuous white-noise acceleration, $Q$:

$$F = \begin{bmatrix} 1 & T \\ 0 & 1 \end{bmatrix}, \qquad
Q(T) = q\begin{bmatrix} T^3/3 & T^2/2 \\ T^2/2 & T \end{bmatrix}$$

$qT$ is the rate variance a random acceleration adds over a step, and $qT^3/3$ the range variance
that rate error builds meanwhile ([the discrete form](#choosing-the-process-noise)).

In the worked scan, track 1's $P$ after scan 2, which Try it prints, is
[[332.1, 207.4], [207.4, 281.2]], a range uncertainty of 18.2 m. Over 1 s, $FPF^\mathsf{T}$ makes
its range variance 332.1 + 2 × 207.4 + 281.2 = 1028.1 m², and $Q$ adds 42.7: 1070.8 m², or 32.7 m.

`update` forms $P^+$ in the Joseph form, positive semidefinite for any gain, when the
linearisation hands it $H$: `TaylorLinearisation`, the Kalman filter (KF) on a linear model and
the extended KF (EKF) on a nonlinear one. When it hands none (`UnscentedTransform`, the UKF),
`update` takes the short form. At the optimal $K$ the two are equal (Bar-Shalom §5.2.4):

$$P^+ = (I - KH)\,P^-(I - KH)^\mathsf{T} + K R_z K^\mathsf{T}
\quad \text{(KF, EKF)}, \qquad P^+ = P^- - K S K^\mathsf{T} \quad \text{(UKF)}$$

On range alone, with $\sigma_R^2$ the plot's range variance (the scalar $R_z$), the gain on
range is $P^-_{RR}/(P^-_{RR} + \sigma_R^2)$, the prediction's share of the total variance. The
updated variance is $P^+_{RR} = P^-_{RR}\sigma_R^2/(P^-_{RR} + \sigma_R^2)$: the two variances
combine like resistors in parallel, below both. In the worked scan the gain is
32.7²/38.4² = 0.73, and track 1 goes 0.73 of the 48 m from 36,148 m to a, to 36,113 m.

The gate bounds $d^2$, which has no unit; a true plot passes it a fraction $P_G$ of the time. At
$P_G$ = 0.997 the bound is 8.81 on range alone, a window of $\pm\sqrt{8.81}\sqrt{S}$ =
±2.97 $\sqrt{S}$ about the prediction. On range and rate it is 11.62, an ellipse (at the 0.99 of
scenario 003's Kalman path and scenario 011, 6.63 on one coordinate and 9.21 on two, pinned by
`test_association.py`). So the gate is never hard-coded: $m$ changes when a track on range alone
starts to measure the rate.

A consistent filter, one whose $P$ matches its real errors, has a NEES that is $\chi^2$ with as
many degrees of freedom as the state has, and a NIS with $m$ (`tests/tracking/test_filters.py`).
Below its interval it is *underconfident*: $P$ too large, a wide gate that lets in false plots.
Above, *overconfident*: true plots fall outside its gate and the track breaks
([the knob](#try-it-in-a-scenario)). `nees_fraction` is the share of confirmed scans whose NEES
lies in $\chi^2_2$'s two-sided 95 % interval, 0.051 to 7.38.

## How it works, step by step

A row of the `TrackBank` is one track. It holds the track's ID, mean and covariance, the time they
are for, and its status (`TENTATIVE`, `CONFIRMED`, `COASTING` or `DELETED`). It counts hits, misses
in a row and scans, and keeps the time of its last hit and, for this scan, the measurement it took
and that pair's NIS. It also holds the probability that its target exists, and each motion mode's
estimate, for the [associators](#choosing-the-associator-and-the-motion-model) (step 3's rules) and
motion models that use them. A *miss* is a scan that covers a live track and gives it no hit. A
confirmed track that misses *coasts* on its prediction until its next hit. A track is *live*, and
gates, while its last hit is at most `max_coast_time_s` old.

`Tracker.process(scan)` takes one `Scan`: one sensor's measurements `(n_meas, m)` at one time,
with their R and, where a rule needs it, the clutter density at each. It runs these steps on
every row and measurement at once and returns the bank, this scan's deleted rows in it once;
`tracker.bank` keeps the living. A scan that raises, or a refused `Tracker.seed`, changes nothing.

1. **Predict** (`tracker.py`: `Tracker._predict`). `predict` moves the rows the scan covers (all,
   unless a [`DetectableTracks`](#how-a-scan-reaches-the-tracker) picks some) to its time.
2. **Gate and cost** (`filter_steps.py`: `FilterSteps.gate_and_cost`). `innovate` forms every
   row's innovation against every measurement from one batched Cholesky factorisation of S; `gate`
   keeps a pair whose NIS is at most the gate. A `model_selector` may offer a row several models,
   best first: range and rate, then range alone (a `marginal`). A pair keeps the first model it
   passes. Its cost is its NIS or its negative log-likelihood ratio $-\ln g + \ln \lambda$, where
   $g$ is its likelihood and $\lambda$ a clutter density per model. Only the ratio compares a
   range-alone pair with a range-and-rate one; under `cost="nis"` a scan that mixes them raises.
3. **Assign** (`tracker.py`: `Tracker._assign`). The tracker asks its associator, an
   `Associator` (`association.py`), two questions in order. Multiple hypothesis tracking (MHT),
   which keeps several answers open for a few scans, never gets here: its associator has a
   `hypothesise` method ([page 13b](13b-mht-in-the-code.md)).
   - `weights(log_likelihood, in_gate, ...)`: a rule that weighs,
     `JointProbabilisticDataAssociation`, answers with `AssociationWeights`, each row's weight on
     each measurement and on none; a rule that only assigns answers None.
   - `assign(cost, in_gate)`, asked only of a rule that answered None, such as
     `GlobalNearestNeighbour`: each row's measurement, -1 for none, and the measurements left
     over. GNN solves it with `scipy.optimize.linear_sum_assignment` (Crouse's algorithm), as in
     the worked scan. By default (`assignment="confirmed_first"`) confirmed tracks pick first and
     tentative tracks from what is left; `"joint"` assigns all at once.

   *Joint probabilistic data association* (JPDA) shares a plot among the tracks that could have made
   it. Its weight is the probability that a plot is the track's target, given the scan's plots and
   that the target exists; the last column is the probability that none is. JPDA splits the tracks
   into *clusters*, groups whose gates share plots, directly or through another track. It lists each
   cluster's *joint events*, in which each track takes at most one plot of its gate and each plot
   goes to at most one track. It scores each the product of $P_D g / \lambda$ over the tracks that
   take a plot and $1 - P_D P_G$ over those that take none, normalises the scores, and sums the
   events that give a track a plot. In the worked scan, at $P_D$ = 0.9 and one false plot per km a
   scan, track 1 weighs a 0.895, b 0.083 and none 0.022: every event in which it takes b leaves
   track 2 a miss.

   Confirmed tracks are weighed together, and under `"joint"` so are all. Under
   `"confirmed_first"` each tentative track is then weighed alone, on the plots outside every
   confirmed gate: JPDA of one track, *probabilistic data association* (PDA). An `ExistencePolicy`
   also folds whether each target exists into the weights. That makes them *integrated*: PDA
   becomes integrated PDA, IPDA, and JPDA becomes joint integrated PDA, JIPDA.
4. **Update** (`tracker.py`: `Tracker._update`; `filter_steps.py`: `FilterSteps.update`,
   `FilterSteps.update_by_weights`). Correct each assigned row (`update`) through the model its
   pair passed, reusing step 2's innovation; the row has a hit. A weighed row is corrected by
   every measurement in its gate at once, each in proportion to its weight (`update_weighted`).
   It has a hit when its weights on plots sum to over one half, and the likeliest plot is
   recorded as the one it took. Under an `ExistencePolicy` it takes the association's existence.
5. **Confirm or delete** (`tracker.py`: `Tracker._confirm_or_delete`). Count a hit or a miss for
   every live row, then apply `LifecyclePolicy`:
   - A tentative track is confirmed on its M-th hit within its first N scans, and deleted once
     M is out of reach. At 3 of 5, hit, miss, miss, miss deletes it on its fourth scan
     (`_confirm_or_delete`'s docstring also works a confirmation).
   - Any track is deleted after `n_delete_misses` misses in a row; a confirmed one only after
     `n_reacquire_misses` more (5 and 0 by default; 3 and 5 on scenario 003's Kalman path). When
     a confirmed track survives its `n_delete_misses`-th miss in a row (`n_reacquire_misses`
     allows more, or an existence policy keeps it), the coordinates in `reacquire_reset` go back
     to the initiator's prior variance: its gate widens, and it can find its target again under
     the same ID.
   - An `ExistencePolicy` (JIPDA) replaces M-of-N and `n_delete_misses`: a track is confirmed
     when its target's probability of existing reaches `confirm`, and deleted below `delete`;
     coasting and `reacquire_reset` are unchanged.
   - Under either, a row no longer live is deleted. With `max_position_sigma_m` set, so is a
     confirmed track whose position standard deviation, along its worst direction, exceeds it.
   - Last, the rows the scan did not cover rejoin the bank as they were, with no measurement
     this scan (`Tracker._rejoin_uncovered`).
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
   and azimuth. An angle error swings the measured point along an arc about the radar. So the seed
   is the mean of where the target can be given the plot, a little inside the arc, with its
   covariance (`spherical_to_enu_moments`, after Jiao et al.). For a plot 20 km out it moves 0.07 m
   at scenario 011's errors (33.4 m, 0.15°), and 99.75 m at 10 m and 0.1 rad. At both, the mean of
   its NEES over 20,000 plots lies inside the 99.9 % interval of a mean of 20,000 χ² draws
   (`consistency_interval`). At 0.1 rad the NEES spreads more, so the test widens the interval. For
   a fixed target it is not unbiased, but beats the mean squared error of Mo et al.'s unbiased
   conversion, which divides by the angle error's mean cosine
   ([`test_tracker.py`](../../tests/tracking/test_tracker.py)).

### How a scan reaches the tracker

`ScenarioTracker(scenario)` builds a `Tracker` from `[tracking]`, its `linearisation` `"taylor"`
(the KF or EKF) or `"unscented"` (the UKF). Its `process` takes one radar scan and returns a
`(bank, association)` pair per `Scan` it ran; `association` holds a weighting associator's
clusters, else None.

- **Staring**, an *IQ scenario* (003): the radar sees the whole scene at once and detects its plots
  as pages 1–5 do. `process(scan_plots, time_s)` makes the accepted `Plots` one `Scan`, each plot
  carrying the map's uniform clutter density (one false plot a scan over the range period and the
  rate span a plot can take). Range is measured modulo the map's period, 149,896 m for S1, while the
  state stays continuous. The rate is measured only where it cannot fold: after dual-PRF pairing, or
  from one burst whose rate period exceeds twice `max_bistatic_range_rate_mps`. With
  `rate_unfolding = "track_aided"` it is also measured once a track holds enough ranges for their
  least-squares slope to fix the fold, ten on S1 (`ScenarioTracker`'s docstring has the rule);
  otherwise, range alone.
- **Rotating**, a *plot-level scenario* (the four 011 variants with a `[sensor]`):
  `process(scan_plots)` takes a `PlotScan`, one rotation's plots, each at the time the beam crossed
  its azimuth, drawn from the truth by `simulate_scans` to spare the IQ chain's cost. It cuts them
  by azimuth into `n_sectors` `Scan`s at their sectors' centre times (one with `n_sectors = 1`). The
  `Tracker`'s `detectable_tracks` picks the tracks whose azimuth, extrapolated to a sector's time,
  lies in it; a track outside is neither predicted, gated nor charged a miss: its row keeps its own
  time until a sector covers it. The state is ENU position and velocity on the ground plane, and z
  is horizontal range and azimuth. Each plot carries the clutter density at it: the scene's under
  `clutter_density_source = "oracle"`, a `ClutterMap`'s under `"map"`.

### Choosing the associator and the motion model

| Choice | `[tracking]` keys | IQ scenario | Plot-level scenario |
| :-- | :-- | :-- | :-- |
| GNN, as in the worked scan: the default, for targets whose gates rarely share plots | `association = "gnn"`, the default; with `detection_probability` and `cost = "negative_log_likelihood_ratio"`, a pair costlier than ln(P_D / (1 − P_D P_G)) is left unassigned (under `"nis"`, see [Limits](#limits)) | yes | yes |
| JPDA, which shares a plot by probability, for targets whose gates overlap; JPDA* and a set variant ([Limits](#limits)), which stop nearby tracks merging | `association = "jpda"`, `coalescence = "none"`, `"jpda_star"` or `"set"`, and `detection_probability` | with one measurement model a scan | yes |
| JIPDA: JPDA that also weighs whether each target exists, to confirm and delete by existence in place of M of N ([step 5](#how-it-works-step-by-step)) | as JPDA, with `existence = true` and `survival_probability` | as JPDA | yes |
| MHT, which keeps several answers open, for when a wrong early assignment is costly, as when targets cross ([page 13](13-many-targets.md)) | `association = "mht"`, `detection_probability`, `k_best`, `n_scan_depth`, `confirm_score`, `delete_drop` | as JPDA | yes |
| Poisson multi-Bernoulli mixture (PMBM): MHT's sets of possible tracks, plus a density of targets not yet seen ([page 13b](13b-mht-in-the-code.md#what-pmbm-shares-and-where-it-differs)) | `trackers = [..., "pmbm"]` beside the configured tracker, or `ScenarioTracker(scenario, "pmbm")`; `detection_probability`, `birth_intensity_per_scan`, `survival_probability`, `prune_existence`, `prune_weight` | refused; `trackers` not read | yes, on one constant-velocity (CV) model |
| Interacting multiple model (IMM): several motion models per track, mixed by their probabilities, for manoeuvring targets | `motion = "imm"` (the default, `"cv"`, is one CV model): modes CV quiet, constant turn and CV agile, `mode_sigma_acceleration_mps2`, `sojourn_time_s`, `turn_rate_noise_density_rad2ps3`, `turn_rate_sigma_degps` | not read: the state is range and rate | yes, under GNN, JPDA or MHT; PMBM takes the agile mode alone |

`ScenarioTracker` refuses, when it is built and not on the first scan, what it cannot run:

- JPDA or MHT beside a range-only fallback, a second model that offers a track range alone
  (`range_only_retry = true` or `rate_unfolding = "track_aided"`, as in both
  `scenario_003_tracking*.toml` files): they weigh or branch on one model a scan. The three
  `scenario_003_ukf_*` files offer one; with `association = "jpda"` and
  `detection_probability = 0.9` the dual-PRF one passes all 11 checks, range root-mean-square error
  (RMSE) 5.05 m as under GNN.
- PMBM or `seed_truth` on an IQ scenario: PMBM needs a plot-level scenario's `[sensor]` and ENU
  state, and `seed_truth` its trajectories.
- `existence = true` beside `association = "gnn"`: GNN weighs no probability that a target
  exists (`Tracker` refuses the pair too).

`uv run python scripts/run_scenario.py config/scenario_011_terminal_dense.toml --scans 10` runs an
IMM under JIPDA with a clutter map, with GNN, MHT and PMBM beside it on the same plots, in a minute
or two. It passes every check ten scans allow (`measured_pd` needs more).

### Choosing the process noise

The process noise says how far a target may stray from constant velocity. `sigma_acceleration_mps2`,
$\sigma_a$, is the acceleration's standard deviation, such as a largest acceleration read as a 3σ
bound, over 3. Scenario 003's UKF TOMLs take it from scenario 001's truth, 4.0 m/s² radial, so
8 m/s² of $R_b$ ($R_b$'s acceleration is twice the radial one, monostatic); its Kalman TOMLs set 10,
twice the 5.0 radial its target needs. `acceleration_correlation_time_s`, $\tau$, is roughly how
long one acceleration lasts; the UKF TOMLs read 1 s off the truth's correlation ([Limits](#limits)).

`"continuous"` makes them the intensity $q$ above, Singer's model for steps much longer than $\tau$,
so $Q$ depends only on the time elapsed. `"discrete"` holds one acceleration through each step,
$Q(T) = \sigma_a^2 \begin{bmatrix} T^4/4 & T^3/2 \\ T^3/2 & T^2 \end{bmatrix}$. At
$\sigma_a$ = 10 m/s², two 0.5 s predictions together add a rate variance of 50 m²/s², where one
1 s prediction adds 100; `"continuous"` adds 200 both ways. So under `"discrete"` what the filter
believes depends on how often it predicts. With a fixed scan period either works once $\sigma_a$ is
tuned to it (scenario 003's Kalman path uses `"discrete"`); where a track's step varies, as when it
waits for its sector, choose `"continuous"`.

### What's in the package

Kinds: **tracker** code estimates, **scoring** compares with the truth, **simulation** makes a
plot-level scenario's truth and plots; the last five live outside `radar_forge.tracking`, which
exports `Scan` and `Tracker`.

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
from radar_forge.tracking.association import JointProbabilisticDataAssociation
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
print("track 1's P after scan 2:", tracker.bank.covariance[0].round(1).tolist())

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
jpda = JointProbabilisticDataAssociation(0.9, 0.997)  # P_D, P_G
weights = jpda.weights(innovation.log_likelihood, in_gate, clutter_density=clutter).weights
print("JPDA weights:", weights.round(3).tolist())
```

```text
scan 0: tentative, tentative
scan 1: tentative, tentative
scan 2: confirmed, confirmed
track 1's P after scan 2: [[332.1, 207.4], [207.4, 281.2]]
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

**Knob:** in a copy of the TOML in `config/`, set `sigma_acceleration_mps2 = 0.6` in `[tracking]`,
0.3 m/s² radial against the 4.0 m/s² measured. The filter now believes the aircraft barely
accelerates and trusts its prediction too much: whenever the rate changes, the track falls behind
until its plots land outside the gate. `[track]` counts **three** confirmed tracks, the target's
track broken and restarted. The primary track is confirmed in only 63 scans, its range RMSE grows to
77.2 m and its rate RMSE to 16.6 m/s, and the copy ends `2 check(s) failed`, on
`range_rate_rmse_mps` and on `nees_fraction` (0.16).

The quantities table's scenario 003 values, from the TOML through `ScenarioTracker`:

```python
import numpy as np

from radar_forge.scenario import load_scenario
from radar_forge.scenario_tracker import ScenarioTracker

scenario = load_scenario("config/scenario_003_ukf_fmcw_low_prf.toml")
settings, tracker = scenario.tracking, ScenarioTracker(scenario)
sigma_a_mps2, tau_s = settings.sigma_acceleration_mps2, settings.acceleration_correlation_time_s
process_noise = tracker.tracker.motion.process_noise(np.zeros(2), scenario.scan_period_s)
print(f"sigma_a {sigma_a_mps2} m/s^2, tau {tau_s} s; Q(1 s) =", process_noise.round(3).tolist())
sigma_m, fold_mps = np.sqrt(tracker.noise_covariance[0, 0]), tracker.rate_period_mps / 2
print(f"R_z: {sigma_m * np.sqrt(12):.3f} m / sqrt(12) = {sigma_m:.2f} m")
print(f"range period {tracker.range_period_m:,.0f} m; rate folds at +-{fold_mps:.2f} m/s")
```

```text
sigma_a 8.0 m/s^2, tau 1.0 s; Q(1 s) = [[42.667, 64.0], [64.0, 128.0]]
R_z: 149.896 m / sqrt(12) = 43.27 m
range period 149,896 m; rate folds at +-15.30 m/s
```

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

**Built, not walked through:** scenario 011's IMM, PMBM (beyond
[page 13b](13b-mht-in-the-code.md#what-pmbm-shares-and-where-it-differs)), existence and the
generalised optimal sub-pattern assignment (GOSPA) metric, which their docstrings and
`spec/tracker-001.md` describe. **Not yet supported:** an initiator for `BistaticMeasurement`: one
bistatic measurement cannot fix a position, so `DirectStateInitiator` returns None for it. Add its
tracks with `Tracker.seed`.

**Built-in assumptions:**
- Every measurement in a scan carries the scan's time, and scans arrive in time order; an
  out-of-sequence scan is rejected, not buffered.
- Covariances are positive definite, not just semidefinite: a zero variance in a prior, a seed
  or a scan's R is refused at the boundary (`check_covariances`).
- Track-aided unfolding takes one reference track per scan: a single-target policy.
- One target that gives several plots in one scan can start several tracks, except where
  [Start](#how-it-works-step-by-step) holds them back: under `"confirmed_first"`, a plot inside a
  confirmed track's gate starts none. The fix belongs in detection, which keeps one plot per range
  cell (`merge_range_bins`).

**Where the code departs from the established method:**
- **Process noise.** $q = 2\sigma_a^2\tau$ is Singer's model only for steps much longer than $\tau$.
  At $T = \tau$, where scenario 003's UKF runs, Singer's model adds less rate variance than this
  $q$: it makes the acceleration a state. So its $q$ is tuned, not Singer's full $Q$ (Singer 1970).
- **Measurement noise.** One bin over $\sqrt{12}$ is the error of a strong plot reported at its
  bin centre; the established accuracy shrinks as $1/\sqrt{\mathrm{SNR}}$. The range bound
  `datachip.cramer_rao_bounds` gives is below it at any detectable SNR, so this $R_z$ is too large
  for a plot refined within its bin, as by a power-weighted centroid.
- **`coalescence = "set"`** gives each group's whole probability to its likeliest event; a *group*
  is every event that detects the same tracks with the same measurements. Svensson et al.'s set JPDA
  instead picks the relabelling of the tracks that minimises the set's mean squared error.
- **No source:** the hit of a weighed track at weights over one half, and `"confirmed_first"`.

**An open bug:** under `cost = "nis"`, `ScenarioTracker` still gives GNN the choice table's
non-assignment cut, in likelihood-ratio units. At P_D = 0.9 and P_G = 0.997 a pair with NIS over
2.17 goes unassigned: about 14 % of true plots on range alone, 34 % on range and rate. Nothing
refuses it, and no shipped TOML sets both. Until it is fixed, set
`cost = "negative_log_likelihood_ratio"` with `detection_probability`, or leave
`detection_probability` unset under `"nis"`.

## References

No source below was opened, so the section numbers are *unverified*.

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
- L. Mo, X. Song, Y. Zhou, Z. K. Sun and Y. Bar-Shalom, "Unbiased converted measurements for
  tracking," *IEEE Trans. Aerosp. Electron. Syst.*, vol. 34, no. 3, pp. 1023–1027, 1998 (the
  unbiased conversion the spherical seed beats).
- L. Jiao, Q. Pan, Y. Liang and F. Yang, "A nonlinear tracking algorithm with range-rate
  measurements based on unbiased measurement conversion," *Proc. 15th Int. Conf. Inf. Fusion
  (FUSION)*, 2012 (the spherical seed's covariance, *unverified*).
- L. Svensson, D. Svensson, M. Guerriero and P. Willett, "Set JPDA filter for multitarget tracking,"
  *IEEE Trans. Signal Process.*, vol. 59, no. 10, pp. 4677–4691, 2011 (*unverified*).
- S. Särkkä, *Bayesian Filtering and Smoothing*, Cambridge University Press, 2013: ch. 5 (the EKF
  and UKF) and ch. 6 (one Gaussian filter, with the Taylor and unscented approximations).
- E. A. Wan and R. van der Merwe, "The unscented Kalman filter for nonlinear estimation," *Proc.
  IEEE AS-SPCC*, 2000, pp. 153–158.
- R. A. Singer, "Estimating optimal tracking filter performance for manned maneuvering targets,"
  *IEEE Trans. Aerosp. Electron. Syst.*, vol. AES-6, no. 4, pp. 473–483, 1970 (*unverified*).
- N. J. Willis, *Bistatic Radar*, 2nd ed., SciTech Publishing, 2005, ch. 3 (bistatic range and its
  rate).
