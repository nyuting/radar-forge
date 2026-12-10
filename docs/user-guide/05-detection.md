# 5. Detection

To hand a tracker one report per aircraft, you decide which cells of a range-Doppler map hold a
target. `radar_forge.detection` sets a threshold for every cell of the map that
[range-Doppler processing](04-range-doppler-processing.md) made and groups the cells above it;
`pipeline.scan_plots` turns each group into a **plot**, what [tracking](06-tracking.md) takes in.

## What this stage does

**The problem.** Noise alone crosses any threshold now and then, a **false alarm**, with a
probability $P_{fa}$ you design to. The noise floor moves with range, the antenna pattern and the
weather, so a fixed level giving one false alarm an hour in one place gives thousands in another.

**The idea.** Constant-false-alarm-rate (CFAR) detection estimates the floor around each **cell
under test** from its neighbours along range, the **training cells**, and multiplies the estimate
by a factor $\alpha_{\mathrm{cfar}}$ set from $P_{fa}$. Double the noise and the threshold doubles,
so $P_{fa}$ holds. **Guard cells** skip the target's own spread: without them the target's own
cells would enter the estimate, raise its threshold and could hide it.

```text
[ N_train training ][ N_guard guard ][ cell under test ][ N_guard guard ][ N_train training ]
```

**An example by hand**: scenario 003's map at scan 0, the first, from scenario 001's S1 radar
([page 4](04-range-doppler-processing.md)): 256 Doppler rows by 1000 range columns, from 0.

- *The factor.* $P_{fa} = 10^{-5}$, 16 training and 4 guard cells a side: $M = 32$ **reference
  cells**. A noise cell exceeds $\alpha_{\mathrm{cfar}}$ times their mean with probability
  $(1 + \alpha_{\mathrm{cfar}}/M)^{-M}$; set that to $10^{-5}$ and
  $\alpha_{\mathrm{cfar}} = 32\,(10^{5/32} - 1) = 32\,(e^{0.35978} - 1) = 13.856$, 11.42 dB.
  More training cells steady the estimate, so $\alpha_{\mathrm{cfar}}$ falls towards
  $-\ln P_{fa}$, at the price of a wider window (step 3). Each of the 256 000 cells crosses in
  noise with $P_{fa}$: 2.56 false alarms a map on average.
- *Grouping.* 59 cells cross, a **crossing** each, in five groups of touching cells, a
  **detection** each. The target's 53 cells are one and two are false alarms; two, its
  **sidelobes** (the untapered map's slowly falling spill down its column), are dropped: a
  stronger detection shares their column.
- *Plots.* Each kept detection's power-weighted centre gives a **plot**: the target's reads
  36 302.9 m of bistatic range, 13.5 m short of the truth, and −1.668 m/s of folded range rate,
  where the truth's +59.532 m/s folds to −1.650 m/s.

**The whole method**, one burst's map to its plots, each [step below](#how-it-works-step-by-step):

1. square each cell for its power, and set $\alpha_{\mathrm{cfar}}$ from $P_{fa}$ and $M$;
2. threshold each cell at $\alpha_{\mathrm{cfar}}$ times its training cells' mean, the window
   wrapping round the range axis; at the end of an axis that does not wrap, a cell keeps fewer
   training cells and a larger $\alpha_{\mathrm{cfar}}$;
3. group touching crossings into detections, two touching targets as one; drop one within a
   range cell of a stronger one;
4. read each kept detection's range, folded rate and their errors off the map's axes: a plot;
5. with two bursts at different PRFs, pair their plots by range and unfold the rate. Next,
   [tracking](06-tracking.md) links the plots into tracks.

## Quantities and equations

Scenario 003's `[detection]` table, read into a `settings.DetectionSettings`, sets `pfa = 1e-5`,
`n_train = 16`, `n_guard = 4`, `variant = "ca"`, `merge_range_bins = 1.0` and
`max_bistatic_range_rate_mps = 400.0`, and leaves `mean_shift_bandwidth_bins` at its default, 0:
connected cells.

| Quantity | Symbol | Equation | In the code | Scenario 003 |
| :-- | :-- | :-- | :-- | :-- |
| Detected (square-law) power of a cell | $P$ | $P = \lvert x \rvert^2$ | `np.abs(rd_map) ** 2` | — |
| Training and guard cells per side | $N_{\mathrm{train}}$, $N_{\mathrm{guard}}$ | — | `n_train`, `n_guard` | 16, 4 |
| Reference cells | $M$ | $M = 2 N_{\mathrm{train}}$ | `cfar_reference_cell_count` | 32 |
| CA noise estimate | $\hat{P}_n$ | $\hat{P}_n = \frac{1}{M} \sum_{i=1}^{M} P_i$ | inside `cfar_detect` | — |
| Threshold | $T$ | $T = \alpha_{\mathrm{cfar}} \hat{P}_n$ | `cfar_detect` returns `(detected, threshold_w)` | — |
| CA false-alarm probability | $P_{fa}$ | $P_{fa} = \left( 1 + \alpha_{\mathrm{cfar}} / M \right)^{-M}$ | `cfar_probability_of_false_alarm` | 1e-5 |
| CA threshold factor | $\alpha_{\mathrm{cfar}}$ | $\alpha_{\mathrm{cfar}} = M \left( P_{fa}^{-1/M} - 1 \right)$ | `cfar_threshold_factor` | 13.856 (11.417 dB) |
| Reference cells a clipped cell keeps, $i$ cells from an end | $M_c$ | $N_{\mathrm{train}} + \min(N_{\mathrm{train}}, \max(0, i - N_{\mathrm{guard}}))$ | inside `cfar_detect` | 16 for $i \le 4$, 22 at $i = 10$ |
| CA factor at a clipped cell | $\alpha_{\mathrm{cfar}}$ | $M_c \left( P_{fa}^{-1/M_c} - 1 \right)$ | inside `cfar_detect` | $22\,(10^{5/22} - 1)$ = 15.127 (11.798 dB) at $M_c$ = 22; 16.856 (12.268 dB) at 16 |
| Factor if the noise power were known | — | $-\ln P_{fa}$ | — | 11.513 (10.612 dB) |
| GO and SO factors, on a half-window mean | $\alpha_{\mathrm{cfar}}$ | Gandhi and Kassam's closed forms | `cfar_threshold_factor(variant=)` | 12.561 (10.990 dB), 18.274 (12.618 dB) |
| OS-CFAR default rank | $k$ | $k = \mathrm{round}(3M/4)$ | `default_os_rank` | 24, with $\alpha_{\mathrm{cfar}}$ = 11.342 (10.547 dB) |
| Reference cells of a 2-D ring | $M$ | $(2g_0 + 2t_0 + 1)(2g_1 + 2t_1 + 1) - (2g_0 + 1)(2g_1 + 1)$ | `cfar_reference_cell_count((t0, t1), (g0, g1))` | — (1-D only) |
| Expected false alarms per map | — | $N_{\mathrm{cells}} P_{fa}$ | — | 2.56, of 256 000 cells |
| A plot's error | $\sigma_R$, $\sigma_{\dot R}$ | one bin over $\sqrt{12}$ | `Plots.sigma_range_m`, `.sigma_rate_mps` | 149.896 / √12 = 43.27 m, 0.119496 / √12 = 0.0345 m/s |

Symbols used only on this page, beside [the notation](README.md#notation): $P_i$, reference cell
$i$'s power; $i$, also a cell's index from the nearer end of an axis that does not wrap, from 0;
$k$, the OS rank from the smallest; $t_i$, $g_i$, a ring's training and guard cells a side on
axis $i$; $N_{\mathrm{cells}}$, the cells tested. The docstrings' $N$ is $N_{\mathrm{train}}$.

In complex Gaussian noise each cell's power is exponential, so the mean of $M$ of them scales
with the noise, and $P_{fa}$ comes out independent of the noise level: that is what "constant
false-alarm rate" means. The gap to $-\ln P_{fa}$, 11.417 against 10.612 dB here, is the price of
estimating the noise; more training cells close it (step 3). (The **CFAR loss** proper is the
extra SNR a target then needs to be detected as often; it grows with this gap, but differs.)

## How it works, step by step

Each step names its function, in `detection` unless it says otherwise. Scenario 003's values
are its `[detection]` table, above [the quantities table](#quantities-and-equations); `n_train`
and `n_guard` count one side.
`pipeline.scan_plots(products, settings)` runs steps 1, 3, 4 and 6 to 8 on each burst's map (step
2 inside `cfar_detect`; step 5 not at all), then step 9; `settings` is the `[detection]` table.

1. **Square-law detect.** $P = \lvert x \rvert^2$ of the complex map, shape `(n_doppler, n_range)`,
   which `scan_plots` takes before it calls `cfar_detect`.
   Every function that takes `power_w` refuses a negative or non-finite value, which usually
   means an amplitude or a dB value was passed by mistake.
2. **Choose the factor.** `cfar_threshold_factor(pfa=, n_train=, variant="ca", rank=None)` inverts
   `cfar_probability_of_false_alarm(alpha_linear, n_train=, variant=, rank=)`: CA in closed form,
   GO, SO and OS by `scipy.optimize.brentq` on $\ln \alpha_{\mathrm{cfar}}$. `cfar_detect` calls it
   itself; call it to see the number. A `pfa` outside (0, 1) raises `ValueError`, as does a GO, SO
   or OS window too small to reach `pfa` below $\alpha_{\mathrm{cfar}} = 10^{12}$. The closed forms
   are Richards §6.5's (*unverified*, section number too). MATLAB's `phased.CFARDetector` sets its
   `'Auto'` factor from $P_{fa}$: "The calculation also assumes the noise is white Gaussian."
3. **Threshold every cell.** `cfar_detect(power_w, pfa, n_train=, n_guard=1, variant="ca",
   rank=None, axis=-1, wrap=False)` slides the window along one axis, for every line of the others,
   and returns `(detected, threshold_w)`, each the map's shape. The pipeline passes the table's
   `pfa`, `n_train`, `n_guard` and `variant`, along range (`axis=-1`) with `wrap=True`. More
   training cells steady the estimate, so the factor falls towards $-\ln P_{fa}$ (32 a side:
   12.613, 11.008 dB) and weaker targets cross. The cost: a window of 73 cells, not 41, more often
   takes in a second target or a clutter edge, which raises the estimate and hides the target.
   The four variants are `phased.CFARDetector`'s four (`'CA'`, `'GOCA'`, `'SOCA'`, `'OS'`):
   - `"ca"`: the mean of all $M$. Best in uniform noise.
   - `"go"`: the greater of the two half-window means. Fewer false alarms at a clutter edge.
   - `"so"`: the smaller of the two. Keeps detecting when a second target sits in one half.
   - `"os"`: the $k$-th smallest cell (ordered statistic). Robust to several interfering targets.
     `default_os_rank` gives Rohling's $k = \mathrm{round}(3M/4)$, where MATLAB's `Rank` defaults
     to 1, the smallest cell. The pipeline passes no `rank`, so OS takes this default.
4. **The ends of an axis: wrap, or clip and recalibrate.** With `wrap=True` the window runs off one
   end and on at the other, and every cell keeps all $M$; an axis shorter than the window raises
   `ValueError`. An FMCW or pulsed map's range axis is a circle at its range period, but a
   range-gated map is a window on it, as a noise map's window of lags is; Doppler always is a
   circle ([page 4](04-range-doppler-processing.md#limits)). With `wrap=False` the cells a
   window loses are left out, and the cell is calibrated for the $M_c$ it keeps, so it is tested
   at the design $P_{fa}$ with a higher threshold. CA uses the factor for $M_c$. GO and SO need two
   equal halves, so they fall back to CA over the cells left. OS reads rank $k - (M - M_c)$ of the
   cells left; where that falls below 1 the cell is untested, its threshold `nan`, which only a
   very low rank reaches. The libraries differ here: MATLAB's `phased.CFARDetector2D` asks that
   tested cells' "training regions lie completely within the input images", leaving a border
   untested, and RadarSimPy's CA reads zeros past the edge without recalibrating, so its edge cells
   cross more often. Neither window wraps, yet the pipeline wraps both ([Limits](#limits)).
5. **Or a 2-D ring.** `cfar_detect_2d(power_w, pfa, n_train=(t0, t1), n_guard=(g0, g1), variant=,
   wrap_axes=(-2,))` takes its reference cells from a rectangular ring over the last two axes, as
   `phased.CFARDetector2D` does, for all four variants. Its GO and SO halves are the cells beyond
   the cell under test in range plus half of its own range column, and the mirror image. That is
   MATLAB's split, which "Splits the 2-D training window surrounding the CUT cell into left and
   right halves". Edges are clipped as in 1-D; a zero pair on one axis leaves the 1-D window on
   the other.
6. **Group the crossings.** `cluster_detections(mask, power_w, threshold_w=None, connectivity=1,
   wrap_axes=(), bandwidth_bins=None)` turns each group into one `Detection`, strongest first. It
   holds the peak cell (a tie goes to the first in C order), the power-weighted centroid in
   fractional cell indices, total power, `n_cells`, and `cfar_threshold_w`, the threshold at the
   peak. A group is a set of connected cells, face neighbours by default, which the pipeline
   keeps, as `label_connected_cells(mask, wrap_axes=)` labels them: the same groups as
   Rosenfeld and Pfaltz's labelling (*unverified*) and `scipy.ndimage.label` with its default
   structure. The library labels them itself because `ndimage.label` cannot join the two ends of a
   circular axis, and the library's labeller visits only the crossings. The pipeline passes
   `wrap_axes=(0, 1)`: without Doppler, a target on the rate wrap is two detections.

   With `bandwidth_bins=` (the table's `mean_shift_bandwidth_bins` above 0), each crossing instead
   joins the mode of the power it climbs to, under `clustering.mean_shift`'s flat window of that
   radius. Peaks closer than a bandwidth are one detection; farther apart they are usually two, and
   a saddle cell balanced between two equal peaks is one of its own. On
   `scenario_011_iq_check_mean_shift.toml`, at one bin, a pair 1.5 range bins apart is one detection
   in 28 scans of 120, against 61 with connected cells. `clustering.cluster_points(points, epsilon,
   min_samples=, period=)` groups points off the grid instead: DBSCAN, one radius a column, a period
   on each circular one, `-1` for noise. The pipeline does not call it.
7. **Drop the sidelobes.** `pipeline._merge_sidelobes` keeps a detection only if no stronger one
   lies within `merge_range_bins` range cells, measured round the range circle (0 keeps all).
   Scenario 001's map has no Doppler taper, so a target 49 dB above the noise spreads sidelobes
   down its range column, and they cross: at scan 1 eight groups share the column. One point
   target cannot give two returns at one range, so the library keeps one plot per range cell,
   its own simplification ([Limits](#limits)). The established cures keep sidelobes under the
   threshold instead: a slow-time taper ([page 4](04-range-doppler-processing.md)), CFAR along
   Doppler or in 2-D, or keeping only local maxima. No text on them was opened: *unverified*.
8. **Make plots.** `RangeDopplerProduct.range_at_index_m` and `.rate_at_index_mps` turn each kept
   centroid into a bistatic range and a folded rate, through the map's own axes. Each error is
   one bin over $\sqrt{12}$, the spread of an error uniform over a bin (Richards §7.1,
   *unverified*, section number too). MATLAB's `phased.RangeEstimator` instead fits a quadratic
   through the peak cell and its neighbours and takes its variance from the SNR (the Ziv-Zakai
   bound). `Plots` holds one column a field and one entry a plot: `bistatic_range_m`,
   `folded_rate_mps`, `sigma_range_m`, `sigma_rate_mps`, `burst_index`, `status` (`"accepted"`
   for every plot of one burst), and `bistatic_range_rate_mps`, the unfolded rate. That is the
   folded rate when the burst's rate period covers ±`max_bistatic_range_rate_mps`, else `nan`
   until step 9. Scenario 003's one burst folds at ±15.30 m/s against 400 m/s, so its rates stay
   `nan` and the tracker unfolds them ([page 6](06-tracking.md)). A map with no crossings gives
   empty columns.
9. **Pair two bursts.** With two bursts, `scan_plots` pairs the first's plots with the second's
   by range, each unfolded over both bursts' range periods (`dsp.unfold_range_dual_prf`). A pair
   must be each other's strictly nearest and agree within two range bins of the coarser map; its
   rate is then unfolded by `dsp.unfold_doppler_dual_prf`
   ([page 4](04-range-doppler-processing.md#how-it-works-step-by-step)), to two rate bins of the
   coarser map. Each plot gets a `status`:
   - `accepted`: paired, and one rate fits both; both members carry it, the unfolded range and a
     `pair_id`;
   - `unresolved_rate`: paired, but no rate fits;
   - `ambiguous_pair`: a plot within two bins, but no partner that is its strictly nearest and
     it theirs;
   - `missing_pair`: no plot within two bins on the other burst.

   `Plots.accepted` lists the plots that reach the tracker: the first burst's accepted plots. A
   pair is one target, so its first member speaks for both; the second would hand the tracker
   each target twice. The other plots stay in `Plots` and `detections.csv` with their status. The
   two-bin tolerance is Richards §5.5.4's as the code cites it (*unverified*); the mutual-nearest
   pairing is the library's own. The NRL Tracker Component Library instead clusters every
   reading's unfolded values across all its PRFs and keeps the values enough of them agree on,
   recommending more intervals; it cites Trunk and Brockett (*unverified*). Some pairs of bursts
   stop here with `ValueError` ([Limits](#limits)).

## Try it

This builds scenario 003's factor, shows how the end of an axis that does not wrap is
calibrated, and checks the false-alarm rate on ten maps of noise alone:

```python
import numpy as np

from radar_forge import detection
from radar_forge.units import power_to_db

# Scenario 003's [detection] table: CA-CFAR along range, 16 training and 4 guard cells a side.
pfa, window = 1e-5, {"n_train": 16, "n_guard": 4}
alpha = detection.cfar_threshold_factor(pfa=pfa, n_train=16)
n_reference = detection.cfar_reference_cell_count(16, 4)
pfa_back = detection.cfar_probability_of_false_alarm(alpha, n_train=16)
print(f"M = {n_reference}, alpha_cfar = {alpha:.3f} ({power_to_db(alpha):.3f} dB)")
print(f"P_fa from alpha_cfar: {pfa_back:.3e}")

# On a flat 1 W profile each cell's threshold is its own factor.
for wrap in (False, True):
    _, threshold_w = detection.cfar_detect(np.ones(1000), pfa, wrap=wrap, **window)
    cells_db = power_to_db(threshold_w[[0, 4, 5, 10, 20, 500]])
    print(f"wrap={wrap}: cells 0, 4, 5, 10, 20, 500 at {cells_db.round(3).tolist()} dB")

power_w = np.random.default_rng(20260911).exponential(1.0, size=(10, 256, 1000))  # noise, 1 W
detected, _ = detection.cfar_detect(power_w, pfa, wrap=True, **window)
expected = detected.size * pfa
print(f"measured P_fa: {detected.mean():.2e}, {detected.sum()} alarms, {expected:.1f} expected")
```

```text
M = 32, alpha_cfar = 13.856 (11.417 dB)
P_fa from alpha_cfar: 1.000e-05
wrap=False: cells 0, 4, 5, 10, 20, 500 at [12.268, 12.268, 12.165, 11.798, 11.417, 11.417] dB
wrap=True: cells 0, 4, 5, 10, 20, 500 at [11.417, 11.417, 11.417, 11.417, 11.417, 11.417] dB
measured P_fa: 1.09e-05, 28 alarms, 25.6 expected
```

Without wrapping, cells 0 to 4 keep only the 16 cells of their far band; from cell 5 the near
band comes back one cell at a time, and from cell 20 the window is whole. The 28 alarms where
25.6 were expected lie within one standard deviation (about 5) of a Poisson count.

This runs the example by hand, steps 1, 3 and 6 on scan 0 of scenario 003, then the pipeline:

```python
import numpy as np

from radar_forge import detection
from radar_forge.pipeline import range_doppler_product, scan_iq, scan_plots
from radar_forge.scenario import load_scenario
from radar_forge.units import power_to_db

scenario = load_scenario("config/scenario_003_tracking.toml")
settings = scenario.detection
scan = next(scan_iq(scenario, n_scans=1))  # scan 0
product = range_doppler_product(scan.cubes[0], scenario.radar)
power_w = np.abs(product.rd_map) ** 2
detected, threshold_w = detection.cfar_detect(
    power_w, settings.pfa, n_train=settings.n_train, n_guard=settings.n_guard, wrap=True
)
groups = detection.cluster_detections(detected, power_w, threshold_w=threshold_w, wrap_axes=(0, 1))
print(f"map {power_w.shape}: {detected.sum()} crossings in {len(groups)} detections")
for group in groups:
    over_db = power_to_db(group.peak_power_w / group.cfar_threshold_w)
    print(f"  peak {group.peak_index}: {group.n_cells} cells, {over_db:.2f} dB over its threshold")
plots = scan_plots([product], settings)
print(f"truth {scan.truth.bistatic_range_m[0]:.1f} m; plots:")
for k, status in enumerate(plots.status):
    print(f"  {plots.bistatic_range_m[k]:.1f} m, {plots.folded_rate_mps[k]:.3f} m/s, {status}")
print(f"errors {plots.sigma_range_m[0]:.2f} m, {plots.sigma_rate_mps[0]:.4f} m/s")
print(f"unfolded rates: {plots.bistatic_range_rate_mps}")
```

```text
map (256, 1000): 59 crossings in 5 detections
  peak (142, 242): 53 cells, 18.03 dB over its threshold
  peak (160, 242): 3 cells, 2.50 dB over its threshold
  peak (120, 242): 1 cells, 2.17 dB over its threshold
  peak (135, 762): 1 cells, 0.03 dB over its threshold
  peak (137, 653): 1 cells, 0.65 dB over its threshold
truth 36316.4 m; plots:
  36302.9 m, -1.668 m/s, accepted
  114220.9 m, -0.836 m/s, accepted
  97882.2 m, -1.075 m/s, accepted
errors 43.27 m, 0.0345 m/s
unfolded rates: [nan nan nan]
```

The target's own range sidelobes pass the guard cells and lift its training cells 19.85 dB above
the mean noise cell, so it clears its threshold by 18.03 dB. Both false alarms barely clear theirs.

## Try it in a scenario

[Scenario 003](../../config/scenario_003_tracking.toml) runs this on every scan and tracks what
it finds. Run ten scans through the stepper:

```bash
uv run python scripts/run_scenario.py config/scenario_003_tracking.toml --scans 10
```

`[rd]` prints `n_detections`, the plots over all scans, and `false_alarm_ratio`: the measured
over the design $P_{fa}$ on noise-only maps, which `[verify]` holds within a factor of two.
`[detect]` checks the rate of the plot nearest each target against the truth, folded as the
map folds it. It writes `runs/scenario_003_tracking/detections.csv`, one row per plot, with
range, rate and their sigmas halved for a monostatic radar (`figures.display_axes`): the range
sigma reads 21.64 m.

**Knob:** in a copy of the TOML in `config/`, change `pfa = 1e-5` to `pfa = 1e-4` in
`[detection]`, and run it the same way with `--out runs/t1_pfa4`. Then compare what `[rd]` and
`[track]` print, `tracks.csv`, and `track.png`, range against time with every accepted plot
drawn.

| | `pfa = 1e-5` | `pfa = 1e-4` |
| :-- | --: | --: |
| Expected false alarms per scan, $N_{\mathrm{cells}} P_{fa}$ | 2.56 | 25.6 |
| `n_detections`, 10 scans | 40 | 235 |
| Track IDs started (largest `track_id` in `tracks.csv`), 10 scans | 29 | 154 |
| `n_confirmed_tracks`, whole 120-scan window (drop `--scans`) | 1 | 10 |

Ten times the $P_{fa}$ gives about six times the detections and five times the tentative tracks
in ten scans: every plot no track takes starts one. Both ten-scan runs pass every check, and
neither confirms a false track. The threshold drops only 1.13 dB (11.417 to 10.283 dB), yet
over the full window nine false tracks are confirmed where there were none. The target's own
track gets worse too: its range RMSE rises from 23.8 to 25.6 m, and its `nees_fraction` falls
from 0.37 to 0.29, so that check fails. That is why scenario 003 treats `pfa` as its main
difficulty knob. The target itself is detected in every scan either way: it sits far above
both thresholds.

Count the false alarms yourself, plots more than two range bins from the truth, and over the
full window they come out under $N_{\mathrm{cells}} P_{fa}$: 2.1 a scan at 1e-5, 23.0 at 1e-4.
At 1e-5 most of the gap, 0.36 of 0.44 a scan, is this seed's noise, which crosses 15 % below the
design rate away from the target (seeds 1 to 3: within 3.5 %). At 1e-4 the seed draws 5 % low,
1.3 a scan; `merge_range_bins` drops 0.9; and the target's raised thresholds hide 0.4 within 25
columns of it. Touching noise crossings grouped as one cost 0.02 a scan: nothing.

Intern tasks that build on this page: [Thresholds from the tail](../interns/evt-thresholds.md)
and [Where does the tracker break?](../interns/tracker-breakpoint.md).

## Things that look like bugs and aren't

**OS-CFAR's factor is smaller than CA's, yet OS is said to cost more.** The factors multiply
different estimates: rank 24 of 32 sits above the mean, so it needs a smaller multiplier. Never
reuse one variant's factor with another; OS at CA's factor gives $P_{fa}$ = 1.5e-6, not 1e-5.
Compare variants by the SNR a target needs, not by $\alpha_{\mathrm{cfar}}$.

**A measured false-alarm rate comes out above `pfa` on a real map.** The closed forms assume
independent reference cells. A taper, zero-padding or oversampling correlates neighbouring
cells, and the measured rate rises (the `detection` module docstring). Clutter heavier-tailed
than Gaussian noise does the same. Measure on independent, Gaussian cells first.

## Limits

- The calibration assumes exponential (Gaussian-noise) cells. Weibull or K-distributed clutter
  needs a distribution-matched CFAR (log-t, Weibull), which is not implemented.
- No variability-index CFAR, which picks between CA, GO and SO from the data.
- With connected cells, two targets whose crossings touch are one detection: there is no
  non-maximum suppression. And
  `merge_range_bins` keeps one plot per range cell, so two targets at one range are one plot: a
  single-target simplification for an untapered map.
- The centroid is power-weighted over every crossing cell, sidelobes included, with no peak
  interpolation, and a plot's error is a bin over $\sqrt{12}$ whatever its SNR (step 8).
- `scan_plots` wraps every map's range axis, a range-gated or noise burst's too, whose window
  does not wrap. The window, the grouping and the sidelobe merge all join its first and last
  cells. A cell within 20 cells of either end borrows training cells from the other end, at the
  factor for all 32 where clipping would raise it up to 1.04 dB (scenario 005's $P_{fa}$, 1e-6).
  It takes in whatever the far end holds: on a noise map of 400 lags, a residual 30 dB up in the
  first four raises the threshold 10 lags from the far end by about 20 dB. Crossings at the two
  ends become one plot, placed past the window's end. In scenario 005 this changes a false alarm
  or two at the ends in 11 to 14 scans of each TOML's 120, and no target's plot.
- Two bursts stop at step 9 with `ValueError` when their rate periods $\lambda\,\mathrm{PRF}$ are
  equal, as with one PRF at one carrier, or when half the smaller is at least
  `max_bistatic_range_rate_mps`, where nothing folds. Both load without complaint. A scenario
  holds at most two bursts.

## References

- H. M. Finn and R. S. Johnson, "Adaptive detection mode with threshold control as a function of
  spatially sampled clutter-level estimates," *RCA Review*, vol. 29, pp. 414–464, 1968 (CA-CFAR)
- V. G. Hansen and J. H. Sawyers, "Detectability loss due to 'greatest of' selection in a
  cell-averaging CFAR," *IEEE Trans. Aerosp. Electron. Syst.*, vol. AES-16, no. 1, pp. 115–118,
  1980 (GO-CFAR)
- M. Weiss, "Analysis of some modified cell-averaging CFAR processors in multiple-target
  situations," *IEEE Trans. Aerosp. Electron. Syst.*, vol. AES-18, no. 1, pp. 102–114, 1982
  (SO-CFAR)
- H. Rohling, "Radar CFAR thresholding in clutter and multiple target situations," *IEEE Trans.
  Aerosp. Electron. Syst.*, vol. AES-19, no. 4, pp. 608–621, 1983, eq. 14 (OS-CFAR)
- P. P. Gandhi and S. A. Kassam, "Analysis of CFAR processors in nonhomogeneous background,"
  *IEEE Trans. Aerosp. Electron. Syst.*, vol. 24, no. 4, pp. 427–445, 1988 (GO and SO closed
  forms)
- M. A. Richards, *Fundamentals of Radar Signal Processing*, 2nd ed., McGraw-Hill, 2014, §6.5
  (CFAR), §7.1 (quantisation error)
- M. E. Smith and P. K. Varshney, "Intelligent CFAR processor based in data variability," *IEEE
  Trans. Aerosp. Electron. Syst.*, vol. 36, no. 3, pp. 837–847, 2000 (VI-CFAR; not implemented)
- A. Rosenfeld and J. L. Pfaltz, "Sequential operations in digital picture processing," *J. ACM*,
  vol. 13, no. 4, pp. 471–494, 1966 (connected-component labelling)
- MathWorks, `phased.CFARDetector`, `phased.CFARDetector2D` and `phased.RangeEstimator`, Phased
  Array System Toolbox
- RadarSimPy, `radarsimpy.processing` (`cfar_ca_1d`, `cfar_ca_2d`)
- G. Trunk and S. Brockett, "Range and velocity ambiguity resolution," *The Record of the 1993
  IEEE National Radar Conference*, pp. 146–149, 1993
- Naval Research Laboratory, Tracker Component Library, `disambiguateClust1D.m`
