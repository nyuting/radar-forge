# 5. Detection

To hand a tracker one report per aircraft, you decide which cells of a range-Doppler map hold a
target. `radar_forge.detection` sets a threshold for every cell of the map that
[range-Doppler processing](04-range-doppler-processing.md) made and groups the cells above it;
`pipeline.scan_plots` turns each group it keeps into a **plot**, the input of
[tracking](06-tracking.md), the next stage of [the chain](README.md#the-chain).

## What this stage does

**The problem.** Noise alone crosses any threshold now and then, a **false alarm**, with a
probability $P_{fa}$ you design to. The noise floor moves with range, the antenna pattern and the
weather, so a fixed level giving one false alarm an hour in one place gives thousands in another.

**The idea.** Constant-false-alarm-rate (CFAR) detection estimates the floor around each **cell
under test** from its neighbours along range, the **training cells**, and multiplies the estimate
by a factor $\alpha_{\mathrm{cfar}}$ set from $P_{fa}$. Double the noise and the threshold doubles,
so $P_{fa}$ holds. **Guard cells** keep the cells beside the cell under test, where a target is
strongest, out of the estimate: without them its own cells can raise its threshold and hide it.

```text
[ N_train training ][ N_guard guard ][ cell under test ][ N_guard guard ][ N_train training ]
```

**One map, worked through**: scan 0, the first, of scenario 003, from scenario 001's S1 radar
([page 4](04-range-doppler-processing.md)): 256 Doppler rows by 1000 range columns.

- *The factor.* Cell-averaging (CA) CFAR takes the mean of $M = 32$ **reference cells**, 16 training
  cells per side beyond 4 guard cells. A noise cell exceeds $\alpha_{\mathrm{cfar}}$ times their
  mean with probability $(1 + \alpha_{\mathrm{cfar}}/M)^{-M}$; set that to $10^{-5}$ and
  $\alpha_{\mathrm{cfar}} = 32\,(10^{5/32} - 1) = 13.856$, 11.42 dB. More training cells lower it
  towards $-\ln P_{fa}$, the factor for a noise power known exactly, at a cost that
  [Threshold every cell](#how-it-works-step-by-step) weighs. Each of the 256 000 cells crosses in
  noise with $P_{fa}$: 2.56 false alarms per map on average.
- *Grouping.* 59 cells cross, each a **crossing**; touching crossings form a **detection**, five
  here. One is the target's 53 cells and two are false alarms. The other two are the target's
  **sidelobes**, the untapered map's slowly falling spill down its range column, dropped because
  a stronger detection lies within a range cell.
- *Plots.* Each kept detection's power-weighted centre gives a **plot**. The target's reads
  36 302.9 m of bistatic range, 13.5 m short of the truth, and −1.668 m/s of folded range rate,
  where the truth's +59.532 m/s folds to −1.650 m/s. Range is twice the slant range here and the
  rate folds, both by [the guide's conventions](README.md#conventions-used-on-every-page).

**The whole method** turns a burst's map into plots ([the steps](#how-it-works-step-by-step)).
Square each cell for its power. Threshold it at $\alpha_{\mathrm{cfar}}$ times its training cells'
mean, the window wrapping round range where the map holds the whole range circle. Group touching
crossings into detections; drop the sidelobes. Read each kept detection's range and folded rate,
each with a standard deviation (sigma), off the map's axes: a plot. With two bursts at different
PRFs, pair their plots by range and unfold the rate.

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
| Reference cells a clipped cell keeps, $i$ cells from an end | $M_c$ | $N_{\mathrm{train}} + \min(N_{\mathrm{train}}, \max(0, i - N_{\mathrm{guard}}))$ | inside `cfar_detect` | 16 for $i \le 4$, 22 at $i = 10$; scenario 003's map wraps, so never clips |
| CA factor at a clipped cell | $\alpha_{\mathrm{cfar}}$ | $M_c \left( P_{fa}^{-1/M_c} - 1 \right)$ | inside `cfar_detect` | $22\,(10^{5/22} - 1)$ = 15.127 (11.798 dB) at $M_c$ = 22; 16.856 (12.268 dB) at 16 |
| Factor if the noise power were known | — | $-\ln P_{fa}$ | — | 11.513 (10.612 dB) |
| GO and SO factors, on a half-window mean | $\alpha_{\mathrm{cfar}}$ | Gandhi and Kassam's closed forms | `cfar_threshold_factor(variant=)` | 12.561 (10.990 dB), 18.274 (12.618 dB) |
| OS-CFAR default rank | $k$ | $k = \mathrm{round}(3M/4)$ | `default_os_rank` | 24, with $\alpha_{\mathrm{cfar}}$ = 11.342 (10.547 dB) |
| Reference cells of a 2-D ring | $M$ | $(2g_0 + 2t_0 + 1)(2g_1 + 2t_1 + 1) - (2g_0 + 1)(2g_1 + 1)$ | `cfar_reference_cell_count((t0, t1), (g0, g1))` | — (1-D only) |
| Expected false alarms per map | — | $N_{\mathrm{cells}} P_{fa}$ | — | 2.56, of 256 000 cells |
| A plot's sigma | $\sigma_R$, $\sigma_{\dot R}$ | one bin over $\sqrt{12}$ | `Plots.sigma_range_m`, `.sigma_rate_mps` | 149.896 / √12 = 43.27 m, 0.119496 / √12 = 0.0345 m/s |

Symbols used only on this page, beside [the notation](README.md#notation): $P_i$, reference cell
$i$'s power; $i$, also a cell's index from the nearer end of an axis that does not wrap, from 0;
$k$, the OS rank from the smallest; $t_i$, $g_i$, a ring's training and guard cells per side on
axis $i$; $N_{\mathrm{cells}}$, the cells tested. Powers and thresholds are in W. The docstrings'
$N$ is $N_{\mathrm{train}}$, not the notation's chirps per burst.

In complex Gaussian noise each cell's power is exponential, so the mean of $M$ of them scales
with the noise, and $P_{fa}$ comes out independent of the noise level: that is what "constant
false-alarm rate" means. The gap to $-\ln P_{fa}$, 11.417 against 10.612 dB here, is the price of
estimating the noise. The **CFAR loss** proper, the extra SNR a target then needs to be detected
as often, grows with this gap but differs from it.

## How it works, step by step

Each step names its function, in `detection` unless it says otherwise. Scenario 003's values are its
`[detection]` table, given above [the quantities table](#quantities-and-equations); `n_train` and
`n_guard` count one side. `pipeline.scan_plots(products, settings)` runs steps 1, 3, 4 and 6 to 8 on
each burst's map, in `pipeline._burst_plots`, step 2 inside `cfar_detect`, and step 9 on two bursts.

1. **Square-law detect.** `scan_plots` takes $P = \lvert x \rvert^2$ of the complex map, shape
   `(n_doppler, n_range)`, before it calls `cfar_detect`. Every function that takes `power_w`
   refuses a negative or non-finite value, usually an amplitude or a dB value passed by mistake.
2. **Choose the factor.** `cfar_threshold_factor(pfa=, n_train=, variant="ca", rank=None)` inverts
   `cfar_probability_of_false_alarm(alpha_linear, n_train=, variant=, rank=)`: CA in closed form,
   GO, SO and OS by `scipy.optimize.brentq` on $\ln \alpha_{\mathrm{cfar}}$. `cfar_detect` works out
   each cell's factor itself; call `cfar_threshold_factor` to see the number. A `pfa` outside (0, 1)
   raises `ValueError`, as does a GO, SO or OS window too small to reach `pfa` below
   $\alpha_{\mathrm{cfar}} = 10^{12}$. The closed forms are Richards §6.5's (*unverified*, section
   number too). MATLAB's `phased.CFARDetector` sets its `'Auto'` factor from $P_{fa}$: "The
   calculation also assumes the noise is white Gaussian."
3. **Threshold every cell.** `cfar_detect(power_w, pfa, n_train=, n_guard=1, variant="ca",
   rank=None, axis=-1, wrap=False)` slides the window along one axis, for every line of the others,
   and returns `(detected, threshold_w)`, each the map's shape. Raise `n_train` and the estimate
   steadies, so the factor falls (32 per side: 12.613, 11.008 dB) and weaker targets cross. The
   cost: a window of 73 cells, not 41, more often takes in a second target or a clutter edge, which
   raises the estimate and hides the target. The pipeline passes the table's `pfa`, `n_train`,
   `n_guard` and `variant`, along range (`axis=-1`), wrapping as step 4 says. The four variants are
   `phased.CFARDetector`'s four (`'CA'`, `'GOCA'`, `'SOCA'`, `'OS'`):
   - `"ca"`: the mean of all $M$. Best in uniform noise.
   - `"go"`: the greater of the two half-window means. Fewer false alarms at a clutter edge.
   - `"so"`: the smaller of the two. Keeps detecting when a second target sits in one half.
   - `"os"`: the $k$-th smallest cell (ordered statistic). Robust to several interfering targets.
     The pipeline passes no `rank`, so $k$ is `default_os_rank`'s, Rohling's
     $k = \mathrm{round}(3M/4)$; MATLAB's `Rank` defaults to 1, the smallest cell.
4. **The ends of an axis: wrap, or clip and recalibrate.** With `wrap=True` the window runs off one
   end and on at the other, and every cell keeps all $M$; an axis shorter than the window raises
   `ValueError`. Doppler is a circle, and so is an FMCW or pulsed map's range, at its range period;
   a range-gated map's range is a window on that circle, and a noise map's a window of lags
   (`RangeDopplerProduct`'s docstring). Neither window wraps: the cells past its ends were never
   recorded. So the pipeline passes `wrap=True` only when the range axis spans its range period,
   and clips a window. With `wrap=False` the cells a window loses are left out, and the cell is
   calibrated for the $M_c$ it keeps: tested at the design $P_{fa}$, with a higher threshold. CA
   uses the factor for $M_c$. GO and SO need two equal halves, so they fall back to CA over the
   cells left. OS reads rank $k - (M - M_c)$ of the cells left, and below rank 1 leaves the cell
   untested ([Limits](#limits)). The libraries differ: MATLAB's `phased.CFARDetector2D` asks that
   tested cells' "training regions lie completely within the input images", leaving a border
   untested, and RadarSimPy's CA reads zeros past the edge without recalibrating, so its edge cells
   cross more often.
5. **Or a 2-D ring.** `cfar_detect_2d(power_w, pfa, n_train=(t0, t1), n_guard=(g0, g1), variant=,
   wrap_axes=())` takes its reference cells from a rectangular ring over the last two axes, as
   `phased.CFARDetector2D` does, for all four variants. Its GO and SO halves are the cells beyond
   the cell under test in range plus half of its own range column, and the mirror image: MATLAB's
   split of the training window into left and right halves. Edges are clipped as in 1-D; a zero pair
   on one axis leaves the 1-D window on the other.
6. **Group the crossings.** `cluster_detections(mask, power_w, threshold_w=None, connectivity=1,
   wrap_axes=(), bandwidth_bins=None)` turns each group into one `Detection`, strongest first. It
   holds the peak cell (a tie goes to the first in C order), the power-weighted centroid in
   fractional cell indices, total power, `n_cells`, and `cfar_threshold_w`, the threshold at the
   peak. A group is a set of connected cells, face neighbours by default, and the pipeline keeps
   that default. `label_connected_cells(mask, wrap_axes=)` labels them: the same groups as Rosenfeld
   and Pfaltz's labelling (*unverified*) and `scipy.ndimage.label` with its default structure. The
   library labels them itself because `ndimage.label` cannot join the two ends of a circular axis,
   and the library's labeller visits only the crossings. The pipeline passes `wrap_axes=(0, 1)`, or
   `(0,)` on a window: without Doppler, a target on the rate wrap is two detections.

   With `bandwidth_bins=` (the table's `mean_shift_bandwidth_bins` above 0), each crossing instead
   joins the mode of the power it climbs to, under `clustering.mean_shift`'s flat window of that
   radius. Peaks closer than a bandwidth are one detection; farther apart they are usually two, and
   a saddle cell balanced between two equal peaks is one of its own. On
   `scenario_011_iq_check_mean_shift.toml`, at one bin, a pair 1.5 range bins apart is one detection
   in 28 scans of 120, against 61 with connected cells. `clustering.cluster_points(points, epsilon,
   min_samples=, period=)` groups points off the grid instead, such as plots refined off it or
   gathered over several bursts: DBSCAN, one radius per column, a period on each circular one,
   `-1` for noise. The pipeline does not call it.
7. **Drop the sidelobes.** `pipeline._drop_sidelobes` takes the detections strongest first and drops
   one when a detection it has already kept lies within `merge_range_bins` range cells, measured
   round the range circle, or straight across a window (0 keeps all). A dropped detection blocks
   nothing: of three at range cells 10.0, 10.8 and 11.7, in falling strength, it keeps 10.0 and
   11.7, though 11.7 lies 0.9 cells from the stronger 10.8. Scenario 001's map has no Doppler taper,
   so a strong target spreads sidelobes down its range column, and they cross: at scan 1 eight
   groups share the column. One point target cannot give two returns at one range, so the library
   keeps one plot per range cell, its own simplification ([Limits](#limits)). The established cures,
   *unverified*, keep sidelobes under the threshold instead: a slow-time taper ([page
   4](04-range-doppler-processing.md)), CFAR along Doppler or in 2-D, or a local-maximum test.
8. **Make plots.** `RangeDopplerProduct.range_at_index_m` and `.rate_at_index_mps` turn each kept
   centroid into a bistatic range and a folded rate, through the map's own axes, whose rate falls
   with bin index (`RangeDopplerProduct`'s docstring). Each sigma is one bin over $\sqrt{12}$, the
   standard deviation of an error spread evenly over a bin (Richards §7.1, *unverified*, section
   number too). MATLAB's `phased.RangeEstimator` instead fits a quadratic through the peak cell and
   its neighbours and takes its variance from the SNR (the Ziv-Zakai bound). `Plots` holds one
   column per field, one entry per plot: `bistatic_range_m`, `folded_rate_mps`, `sigma_range_m`,
   `sigma_rate_mps`, `burst_index`, `status` (`"accepted"` for every plot of one burst), and
   `bistatic_range_rate_mps`, the unfolded rate. That is the folded rate when the burst's rate
   period covers ±`max_bistatic_range_rate_mps`, else `nan` until step 9. Scenario 003's one burst
   folds at ±15.30 m/s against 400 m/s, so its rates stay `nan` and the tracker unfolds them
   ([page 6](06-tracking.md)). A map with no crossings gives empty columns.
9. **Pair two bursts.** With two bursts, `scan_plots` pairs the first's plots with the second's
   by range, each unfolded over both bursts' range periods (`dsp.unfold_range_dual_prf`). A pair
   must be each other's strictly nearest and agree within two range bins of the coarser map; its
   rate is then unfolded by `dsp.unfold_doppler_dual_prf`
   ([page 4](04-range-doppler-processing.md#how-it-works-step-by-step)), to two rate bins of the
   coarser map. Each plot gets a `status`:
   - `accepted`: paired, and one rate fits both; both carry it, the unfolded range and a `pair_id`;
   - `unresolved_rate`: paired, but no rate fits;
   - `ambiguous_pair`: plots within two bins on the other burst, none mutually strictly nearest;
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

# Scenario 003's [detection] table: CA-CFAR along range, 16 training and 4 guard cells per side.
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

This works the opening's example, steps 1, 3 and 6 on scan 0 of scenario 003, then the pipeline:

```python
import numpy as np

from radar_forge import detection
from radar_forge.dsp import fold_range_rate_mps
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
rate_mps = scan.truth.bistatic_range_rate_mps[0]
folded_mps = fold_range_rate_mps(rate_mps, product.rate_period_mps)
print(f"bins {product.range_bin_m:.3f} m, {product.rate_bin_mps:.6f} m/s")
print(f"truth {scan.truth.bistatic_range_m[0]:.1f} m, {rate_mps:.3f} m/s, folded {folded_mps:.3f}")
for k, status in enumerate(plots.status):
    print(f"  plot {plots.bistatic_range_m[k]:.1f} m, {plots.folded_rate_mps[k]:.3f} m/s, {status}")
print(f"sigmas {plots.sigma_range_m[0]:.2f} m, {plots.sigma_rate_mps[0]:.4f} m/s")
print(f"unfolded rates: {plots.bistatic_range_rate_mps}")
```

```text
map (256, 1000): 59 crossings in 5 detections
  peak (142, 242): 53 cells, 18.03 dB over its threshold
  peak (160, 242): 3 cells, 2.50 dB over its threshold
  peak (120, 242): 1 cells, 2.17 dB over its threshold
  peak (135, 762): 1 cells, 0.03 dB over its threshold
  peak (137, 653): 1 cells, 0.65 dB over its threshold
bins 149.896 m, -0.119496 m/s
truth 36316.4 m, 59.532 m/s, folded -1.650
  plot 36302.9 m, -1.668 m/s, accepted
  plot 114220.9 m, -0.836 m/s, accepted
  plot 97882.2 m, -1.075 m/s, accepted
sigmas 43.27 m, 0.0345 m/s
unfolded rates: [nan nan nan]
```

The truth's bistatic range, 36 316.4 m, is twice the aircraft's 18 158 m slant range. The target's
peak sits 49 dB above the mean noise cell, but its range sidelobes pass the guard cells and lift its
training cells about 20 dB, so it clears its threshold by only 18.03 dB. Both false alarms barely
do.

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

**Knob:** in a copy of the TOML in `config/`, change `[detection]`'s `pfa = 1e-5` to `1e-4` and
run it the same way with `--out runs/t1_pfa4`. Compare what `[rd]` and `[track]` print,
`tracks.csv`, and `track.png`, range against time with every accepted plot drawn.

| | `pfa = 1e-5` | `pfa = 1e-4` |
| :-- | --: | --: |
| Expected false alarms per scan, $N_{\mathrm{cells}} P_{fa}$ | 2.56 | 25.6 |
| `n_detections`, 10 scans | 40 | 235 |
| Track IDs started (largest `track_id` in `tracks.csv`), 10 scans | 29 | 154 |
| `n_confirmed_tracks`, whole 120-scan window (drop `--scans`) | 1 | 10 |

Ten times the $P_{fa}$ gives about six times the detections and five times the tentative tracks
in ten scans: every plot no track takes starts one. Both ten-scan runs pass every check and
confirm no false track. The threshold drops only 1.13 dB (11.417 to 10.283 dB), yet over the
full window nine false tracks are confirmed. The target's own track gets worse too: its range
RMSE rises from 23.8 to 25.6 m and its `nees_fraction` falls from 0.37 to 0.29, failing that
check, though the target is detected in every scan either way. So scenario 003 treats `pfa` as
its main difficulty knob.

Count the false alarms yourself, plots more than two range bins from the truth, and over the
full window they come out under $N_{\mathrm{cells}} P_{fa}$: 2.1 per scan at 1e-5, 23.0 at 1e-4.
The largest cause is this seed's noise: run the same noise with the target's RCS set to nothing,
and the map crosses 12.8 % below design at 1e-5 and 4.8 % below at 1e-4, about half the
shortfall there. At 1e-4 `merge_range_bins` also drops about one plot per scan (0.93).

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
  non-maximum suppression. And `merge_range_bins` keeps one plot per range cell, so two targets
  at one range are one plot: a single-target simplification for an untapered map.
- The centroid is power-weighted over every crossing cell, sidelobes included, with no peak
  interpolation, and a plot's sigma is a bin over $\sqrt{12}$ whatever its SNR (step 8).
- With `wrap=False`, OS leaves a cell untested (threshold `nan`) where its rank $k - (M - M_c)$
  falls below 1. With 16 training and 4 guard cells per side, $k = 16$ leaves five cells at each
  end untested and each lower rank one more; from 17 up, the default 24 included, all are tested.
- `scan_plots` clips the CFAR window at the ends of a range-gated or noise map's range axis
  (step 4). A cell within $N_{\mathrm{guard}} + N_{\mathrm{train}}$ cells of an end keeps fewer
  reference cells, so a target there needs more SNR: up to 1.04 dB at scenario 005's $P_{fa}$,
  1e-6.
- Two bursts cannot unfold a rate when their rate periods $\lambda\,\mathrm{PRF}$ are equal, as
  with one PRF at one carrier, or when half the smaller is at least
  `max_bistatic_range_rate_mps`, where nothing folds. `load_scenario` refuses such a pair with
  `ValueError`. A scenario holds at most two bursts.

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
