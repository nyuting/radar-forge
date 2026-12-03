# 4. Range-Doppler processing

To find an aircraft in a receiver's samples you need its echo's energy in one place, tagged with
how far away the aircraft is and how fast that distance changes. This stage gathers each echo,
spread thin over a burst's thousands of samples, into one bright cell of a **range-Doppler map**:
echo strength against range and range rate. `radar_forge.dsp` holds the steps, and
`pipeline.range_doppler_product` runs them on one burst's cube from
[page 3](03-waveforms-and-signals.md); [page 5](05-detection.md) finds the bright cells.

## What this stage does

**The problem.** In the cube, `(n_pulses, n_samples)`, every sample holds a little of every echo.
In S1, scenario 001's FMCW variant at 1 kHz PRF, the aircraft's echo is 2.07 dB below the noise
in each sample, so no sample on its own says where the aircraft is or how fast it moves.

**The idea.** Along a row (fast time, the samples within one chirp) an FMCW target is a steady
tone whose frequency grows with its range. Down a column (slow time, one sample per chirp) the
same target's phase turns by the same step from chirp to chirp, a step its range rate sets. An
FFT along each axis turns both into frequencies, so one target becomes one bright cell: its
samples add in amplitude, while the noise adds only in power.

**An example by hand**, S1 at scan 0, the first: the aircraft's route is 35 121.4 m long and
grows at +56.16 m/s.

- *Range.* The route makes a 234.3 kHz beat tone ([page 3](03-waveforms-and-signals.md)). The
  range FFT's bins are $f_s / N_s$ = 1 kHz apart, so the tone lands 234.3 bins in: column 234,
  counting from 0. Each column is $c/B$ = 149.9 m of route.
- *Rate.* The Doppler shift is $-\dot R_b/\lambda$ = −56.16 / 0.03059 = −1835.9 Hz, negative
  because the route grows. One sample a chirp cannot tell a phase step from the same step plus
  a whole turn, so 1000 chirps a second tell apart only ±500 Hz: the FFT sees the shift two
  PRFs higher, at +164.1 Hz, which reads as −5.02 m/s. The rate has **folded** by two **rate
  periods** of $\lambda\,\mathrm{PRF}$ = 30.59 m/s. The 256 Doppler bins are 3.906 Hz apart
  with zero in row 128, so the aircraft lands in row 128 + 164.1/3.906 = 170.0.
- *Strength.* Summing 256 chirps of 1000 samples is a gain of 10 log10(256 000) = 54.08 dB:
  52.01 dB above the noise on a bin centre; this cell sits 0.3 of a column off, 1.9 dB less.

```text
               column 0         column 234                    column 999
               0 m of route     35 075.7 m                    149 746.3 m
row 0    +15.30 m/s +--------------------------------------------------+
                    |  receding side: rate > 0, Doppler < 0            |
row 128    0 m/s    |- - - - - - - - - - - - - - - - - - - - - - - - - |
row 170   -5.02 m/s |               * the aircraft                     |
                    |  closing side: rate < 0, Doppler > 0             |
row 255  -15.18 m/s +--------------------------------------------------+
```

The aircraft recedes, yet it sits on the closing side: folding moved it two rate periods down.
The higher the row index, the lower the rate, because the FFT's index rises with Doppler and
Doppler is minus the rate over $\lambda$: an unfolded receding target sits at a row index below 128.
The figures are drawn this way up. The range FFT is left as NumPy returns it, because a delay
is never negative: the beats run from 0 up to $f_s$, and column 0 is zero range. A Doppler
shift has a sign, so the Doppler FFT is shifted to put zero rate in the middle row.

Both axes are **bistatic**: range is the route's length $R_b = R_T + R_R$, twice the slant range
for a monostatic radar, and rate is its time derivative, positive receding. A figure or CSV of
a monostatic radar halves both, to slant range and (on a figure) radial velocity: the
aircraft's cell reads 17.54 km and −2.51 m/s on S1's figure. Nothing before the display
halves them.

**The whole method**, one burst at a time:

```text
cube (n_pulses, n_samples): a row per chirp, a column per sample
  |  FMCW:   window each row (optional), FFT each row
  |  pulsed: correlate each row with the chirp sent (the matched filter); no FFT
  |  noise:  correlate the stream with the code sent, batch by batch
  v
range profiles (n_pulses, n_range_bins), column 0 at zero delay
  |  MTI (optional): subtract each chirp from the next
  |  window each column (optional), FFT each column, zero rate moved to the middle
  v
map (n_doppler_bins, n_range_bins), each axis labelled in metres and m/s of route
  |  after detection: unfold two bursts' readings into one rate
```

What each optional step buys, and what it costs (the pipeline runs no window and no MTI):

- **The matched filter (pulsed).** A pulsed receiver records the chirp itself, $T_c$ long, so
  each echo smears over $c T_c$ of route at its per-sample SNR: the 10 µs pulse of S2, scenario
  001's pulsed variant, covers 25 samples, 3.0 km of route. Correlating with the chirp sent
  lines its frequencies up at one lag: the echo collapses to about $c/B$, 150 m, and its 25
  samples add in amplitude, lifting the SNR by 13.98 dB. Each sample is then one range bin, so
  a pulsed burst takes no range FFT.
- **A window.** Unless a target sits on a bin centre, each FFT leaks it into its neighbours in
  sinc-shaped sidelobes, 13.3, 17.8 and 20.8 dB down at 1.5, 2.5 and 3.5 bins, where a
  weaker target can hide. A window tapers the burst's ends: Hann pushes the sidelobes down to
  −31.5 dB, a 60 dB Taylor window to −60 dB. It costs SNR, 1.78 dB for Hann over 256 chirps,
  and widens the peak's 3 dB width from 0.89 to 1.45 bins.
- **Folding, and two PRFs.** The rate axis spans one rate period (S1: ±15.30 m/s). A faster
  target lands a whole number of periods away and looks like any other target at the wrong
  rate; when its true rate crosses a fold, its cell jumps to the map's other edge. A pulsed
  radar's range folds the same way, every $c/\mathrm{PRF}$ of route (S2: 11.99 km). Two bursts
  at different PRFs fold at different periods, so the true value is the one, within bounds you
  set, that fits both readings. S3, the variant with two FMCW bursts at 5 and 6 kHz, folds
  every 152.96 and 183.55 m/s; the two folds repeat together only every 917.73 m/s, so the pair
  reaches ±458.87 m/s.
- **MTI** (moving-target indicator). Echoes from buildings and ground sit at zero rate. The
  two-pulse MTI subtracts each chirp from the next, which cancels every echo whose phase does
  not turn between chirps. It cancels as well a target at a **blind rate**, any multiple of
  $\lambda\,\mathrm{PRF}$, which folds to zero, and weakens one near it: over S1's 256 chirps, a
  target one bin (0.12 m/s) from a blind rate loses 11.5 dB of SNR, four bins out 2.6 dB. The
  burst also loses a chirp, two for the three-pulse MTI.

**Edges**, and what the code does at each:

- A rate exactly on the axis's edge, half a rate period up or down, reads as half a period up:
  the axis is closed at the top, and for an even number of chirps that is row 0.
- An odd number of chirps keeps zero rate in row `n // 2` and the period $\lambda\,\mathrm{PRF}$;
  the rows run $\pm (N-1)/2$ steps, with no row on the edge.
- Two readings that no value within the bounds fits, to the tolerance you pass, unfold to
  `nan`, with the smallest miss; the pipeline marks the pair `unresolved_rate`.
- A true rate beyond the bounds you pass comes back wrong and sure of itself: on S3 with
  ±400 m/s, +600 m/s unfolds to −317.73 m/s, 917.73 m/s lower, where both folds repeat.
- Bounds wider than the reach (S3: ±458.87 m/s), which the code does not refuse, let two
  candidates fit, and the wrong one can win: with ±700 m/s, +300 m/s unfolds to −617.73 m/s.
- A burst with fewer chirps than the MTI's taps raises `ValueError`.

Next: [the quantities](#quantities-and-equations), [each step](#how-it-works-step-by-step), code.

## Quantities and equations

| Quantity | Symbol | Equation | In the code | Scenario 001 |
| :-- | :-- | :-- | :-- | :-- |
| Range bin spacing, FMCW | $\Delta R_b$ | $\frac{c f_s T_c}{B N_s}$; $c/B$ when $f_s T_c = N_s$ | `dsp.range_bin_centres_m`, `RangeDopplerProduct.range_bin_m` | S1: 149.8962 m |
| Range period, FMCW | $R_{\mathrm{period}}$ | $N_s \Delta R_b = c f_s / \alpha$ | `RangeDopplerProduct.range_period_m`, `Radar.range_period_m` | S1: 149 896.2 m |
| Range bin spacing and period, pulsed | — | $c / f_s$; $c / \mathrm{PRF}$ | `dsp.delay_bin_centres_m`; `RangeDopplerProduct.range_period_m` | S2: 119.917 m; 11 991.7 m |
| Rate bin spacing | $\Delta v$ | $\frac{\lambda}{N T_{\mathrm{PRI}}}$ | `dsp.doppler_bin_centres_mps`, `RangeDopplerProduct.rate_bin_mps` (negative) | S1: 0.119496 m/s |
| Rate period | $v_{\mathrm{period}}$ | $\lambda\,\mathrm{PRF}$; the map holds $(-v_{\mathrm{period}}/2, +v_{\mathrm{period}}/2]$ | `RangeDopplerProduct.rate_period_mps`, `Radar.rate_period_mps` | S1: 30.5911 m/s |
| Gain of the two FFTs | — | $N_s N$ | `dsp.range_doppler_map` | S1: 256 000, 54.08 dB |
| Compression ratio; SNR gain of the matched filter | — | $B T_c$; $T_c f_s$ | `dsp.matched_filter` | S2: 20; 25, 13.98 dB |
| Coherent gain of a window | $G_c$ | $\frac{1}{N}\sum_n w[n]$ | `dsp.coherent_gain_linear` | 1.000 rectangular; 0.498 Hann, 0.470 60 dB Taylor |
| Processing loss of a window | $L$ | $-10\log_{10}\frac{(\sum_n w[n])^2}{N\sum_n w[n]^2}$ | `dsp.processing_loss_db` | 0; 1.78 dB Hann, 1.89 dB Taylor, over 256 chirps |
| MTI power response | — | $\left(2\sin\frac{\pi \dot R_b}{v_{\mathrm{period}}}\right)^{2(n-1)}$, $n$ taps | `dsp.mti_filter` | S1: zero every 30.5911 m/s, +6.02 dB midway (2 taps) |
| Dual-PRF rate reach | — | $\pm q\, v_{\mathrm{period},a}/2$, PRFs in ratio $p:q$ | `dsp.unfold_doppler_dual_prf` | S3: ±458.866 m/s |
| Dual-PRF range repeat | — | $p R_{\mathrm{period},a} = q R_{\mathrm{period},b}$ | `dsp.unfold_range_dual_prf` | S3: 599.6 km |

S1 is `config/scenario_001_fmcw_low_prf.toml`, S2 `scenario_001_pulsed_medium_prf.toml` and S3
`scenario_001_fmcw_dual_prf.toml`, whose range periods are 119 917.0 and 99 930.8 m. Symbols
used only on this page, beside [the notation](README.md#notation): $w[n]$ window weights; $N_s$
fast-time samples, and so range bins, per chirp; $T_{\mathrm{PRI}} = 1/\mathrm{PRF}$; $\Delta R_b$
and $\Delta v$, the bin spacings; $G_c$ (linear) and $L$ (dB).

Where the spacings come from: column $k$ holds the beat $k f_s / N_s$ and $R_b = c f_b / \alpha$,
which gives $\Delta R_b$: $c/B$ in S1 ($f_s T_c = N_s$), the range resolution $c/2B$ (74.9481 m)
on a monostatic figure. Chirps $T_{\mathrm{PRI}}$ apart make Doppler bins $1/(N T_{\mathrm{PRI}})$
apart, and $\dot R_b = -\lambda f_d$ makes that $\Delta v$: more chirps shrink it, padding does not.

## How it works, step by step

1. **Choose a window (optional).** `dsp.window(name, n_samples, normalise=False,
   sidelobe_level_db=None)` returns `(n_samples,)` symmetric weights from SciPy, at most 1;
   `normalise=True` divides them by their mean, so a windowed peak keeps its height.
   `dsp.WINDOW_NAMES` lists the seven shapes, in order of falling sidelobes. `"taylor"` and
   `"chebyshev"` need a negative `sidelobe_level_db` such as `-60.0` (Chebyshev at most `-45.0`,
   where shallower designs grow end spikes); the fixed shapes refuse one. `dsp.apply_window(cube,
   name, axis=...)` multiplies along one axis, or pass the weights as `weights=` to either FFT,
   which refuses a wrong length. `coherent_gain_linear` and `processing_loss_db` price a window.
2. **FMCW: the range FFT.** `dsp.range_fft(cube, weights=None, n_fft=None, axis=-1)` turns
   fast time into range: `(n_pulses, n_samples)` in, `(n_pulses, n_range_bins)` out, not
   shifted, so column 0 is zero delay. Neither FFT normalises: a unit tone peaks at its sample
   count. A larger `n_fft` pads, interpolating with no new resolution; a smaller one raises.
3. **Pulsed or noise: correlate instead.** `migration.pulse_compress(cube, radar, gate=None)`
   correlates each row with `lfm_chirp(B, T_c, f_s)` by `dsp.matched_filter`, a full linear
   correlation by `scipy.signal.fftconvolve`: its output is `n_reference - 1` samples longer,
   with zero lag at index `n_reference - 1`. A bare product of FFTs would be circular and wrap
   the far end of a row onto zero delay. With the whole PRI recorded, the rows are one stream,
   because an echo that runs off the end of a row carries on in the next: they are compressed
   as one and cut back into rows. A range-gated cube's rows are compressed one by one. Either
   way the first `n_reference - 1` samples are dropped, so column 0 is the gate's first sample,
   zero delay without a gate. A TOML's `[migration]` table then corrects range migration
   (`migration.py`). A noise radar's stream is instead correlated with its code by
   `dsp.batched_correlation(surveillance, reference, n_range_lags, n_samples_per_batch)`,
   `(n_batches, n_range_lags)`.
4. **MTI (optional).** `dsp.mti_filter(samples, n_taps=2, axis=...)` differences neighbouring
   chirps along `axis`, which has no default: $x[m+1] - x[m]$, or $x[m+2] - 2x[m+1] + x[m]$ for
   three taps, with the same blind rates (the opening's) in a wider notch. Call it before the
   Doppler FFT, on the cube or the range profiles. The axis gets `n_taps - 1` shorter, so label
   the rows for the chirps left. Other `n_taps`, or more taps than chirps, raise `ValueError`.
5. **The Doppler FFT.** `dsp.doppler_fft(profiles, weights=None, n_fft=None, axis=0)` turns
   slow time into Doppler: `(n_doppler_bins, n_range_bins)`, shifted, zero Doppler in row
   `n_fft // 2`. `dsp.range_doppler_map(cube, fast_time_weights=..., slow_time_weights=...)`
   runs steps 2 and 5 in one call, and refuses the same axis twice.
6. **Label the axes.** `dsp.range_bin_centres_m(n_bins, bandwidth_hz, chirp_duration_s,
   sample_rate_hz)` gives the FMCW columns' bistatic ranges, `(n_range_bins,)`;
   `dsp.delay_bin_centres_m(n_bins, sample_rate_hz, range_gate_start_m=0.0)` gives a pulsed or
   noise map's, $c/f_s$ apart from the gate's first sample.
   `dsp.doppler_bin_centres_mps(n_bins, pulse_repetition_interval_s, wavelength_m)` gives the
   rows' rates, `(n_doppler_bins,)`: row 0 is $+v_{\mathrm{period}}/2$ and each row is
   $\Delta v$ lower. `pipeline.map_axes(radar, n_pulses)` picks the right ones for a burst.
   None halves. `pipeline.range_doppler_product(cube, radar)` runs steps 2, 3, 5 and 6 on one
   burst, as its waveform asks, with no window and no MTI. Called directly, it needs what
   `pipeline.scan_products` passes: for a gated pulsed burst `gate=` (else `ValueError`) and
   `migration=scenario.migration` (else no correction: scenario 004's peak 16.20 dB lower); for
   a noise burst `reference=` and `n_range_lags=`, which `map_axes` needs too, as it needs
   `gate=`. It returns a `RangeDopplerProduct`: `rd_map`, `range_axis_m`, `rate_axis_mps`, the
   spacings `range_bin_m` and `rate_bin_mps`, the periods `range_period_m` and
   `rate_period_mps`, and `index_of(range_m, rate_mps)`, the fractional cell where an unfolded
   truth appears. An FMCW cube with a receive channel axis gets one map per channel in
   `channels`, and `rd_map` is their mean, the beam at boresight.
7. **Fold and unfold.** `dsp.fold_range_rate_mps(range_rate_mps, period_mps)` says where a
   true rate appears on the map. Range folds with `dsp.fold_into_period(range_m, period_m,
   lower=...)`, given `lower=0.0`, into $[0, R_{\mathrm{period}})$. To unfold,
   `dsp.unfold_doppler_dual_prf(a, b, period_a, period_b, max_range_rate_mps=...,
   tolerance_mps=...)` takes reading $a$, folded at period $P_a$, and reading $b$, folded at
   $P_b$, and:
   1. lists every candidate $a + k P_a$, $k$ a whole number, within ±`max_range_rate_mps`;
   2. folds each at $P_b$ and measures its miss from $b$ round the circle;
   3. keeps the nearest, and returns the pair `(rate, miss)`, the rate `nan` when the miss
      passes `tolerance_mps`.

   Set the bound to the fastest rate the scene can hold, inside the reach, and the tolerance to
   a couple of bins: `pipeline.scan_plots` uses `[detection] max_bistatic_range_rate_mps` and
   two of the coarser map's rate bins. The function refuses equal periods, and a bound no
   larger than half the smaller period, where nothing folds. `unfold_range_dual_prf` follows
   the same three steps for range, from 0 to `max_range_m`, without the small-bound refusal;
   both call `unfold_dual_period`. The readings broadcast: a column of one burst's readings
   against a row of the other's tries every pair, as `scan_plots` does
   ([page 5](05-detection.md)).

## Try it

This forms S1's first map and finds the aircraft where the example put it, prices three windows
over 256 chirps, and unfolds S3's fastest closing rate, at scan 93, from its two bursts:

```python
import numpy as np

from radar_forge import dsp, figures
from radar_forge.pipeline import range_doppler_product, scan_iq
from radar_forge.scenario import load_scenario, truth_geometry
from radar_forge.units import power_to_db

s1 = load_scenario("config/scenario_001_fmcw_low_prf.toml")
scan = next(scan_iq(s1, n_scans=1))  # scan 0
product = range_doppler_product(scan.cubes[0], s1.radar)  # FMCW: range FFT, then Doppler FFT
rd_map, range_m, rate_mps = product.rd_map, product.range_axis_m, product.rate_axis_mps
print(f"map {rd_map.shape}, gain of the two FFTs {power_to_db(rd_map.size):.2f} dB")
print(f"range bins {product.range_bin_m:.4f} m apart, {range_m[0]:.1f} to {range_m[-1]:.1f} m")
print(f"rate bins {product.rate_bin_mps:+.6f} m/s apart, {rate_mps[0]:+.4f} to {rate_mps[-1]:+.4f}")

truth_m, truth_mps = scan.truth.bistatic_range_m[0], scan.truth.bistatic_range_rate_mps[0]
folded_mps = dsp.fold_range_rate_mps(truth_mps, product.rate_period_mps)
column, row = product.index_of(truth_m, truth_mps)
peak_row, peak_column = np.unravel_index(np.abs(rd_map).argmax(), rd_map.shape)
print(f"truth {truth_m:.1f} m, {truth_mps:+.4f} m/s, folded {folded_mps:+.4f} m/s")
print(f"expected at row {row:.2f}, column {column:.2f}; brightest cell ({peak_row}, {peak_column})")
show = figures.display_axes(s1.radar)
print(f"a figure shows {show.range_name} and {show.rate_name}, times {show.scale}")

for name, level in (("rectangular", None), ("hann", None), ("taylor", -60.0)):
    w = dsp.window(name, s1.n_pulses_per_burst[0], sidelobe_level_db=level)
    gain, loss = dsp.coherent_gain_linear(w), dsp.processing_loss_db(w)
    print(f"{name:<11} gain {gain:.3f}  loss {loss:.2f} dB")

s3 = load_scenario("config/scenario_001_fmcw_dual_prf.toml")
period_a, period_b = (radar.rate_period_mps for radar in s3.radars)
true_mps = truth_geometry(s3)[93].bistatic_range_rate_mps[0]
read_a = dsp.fold_range_rate_mps(true_mps, period_a)
read_b = dsp.fold_range_rate_mps(true_mps, period_b)
candidates = read_a + np.arange(-2, 3) * period_a  # the five within +-400 m/s
misses = np.abs(dsp.fold_range_rate_mps(candidates - read_b, period_b))
unfolded, miss = dsp.unfold_doppler_dual_prf(
    read_a, read_b, period_a, period_b, max_range_rate_mps=400.0, tolerance_mps=2 * period_b / 128
)
print(f"S3 periods {period_a:.2f} / {period_b:.2f}")
print(f"{true_mps:+.2f} m/s reads {read_a:+.2f} / {read_b:+.2f}")
print("candidates", ", ".join(f"{c:+.2f}" for c in candidates))
print("miss on B ", ", ".join(f"{m:.2f}" for m in misses))
print(f"unfolds to {unfolded:+.2f} m/s, miss {miss:.2f} m/s")
```

It prints:

```text
map (256, 1000), gain of the two FFTs 54.08 dB
range bins 149.8962 m apart, 0.0 to 149746.3 m
rate bins -0.119496 m/s apart, +15.2955 to -15.1760
truth 35121.4 m, +56.1629 m/s, folded -5.0192 m/s
expected at row 170.00, column 234.30; brightest cell (170, 234)
a figure shows range_m and range_rate_mps, times 0.5
rectangular gain 1.000  loss -0.00 dB
hann        gain 0.498  loss 1.78 dB
taylor      gain 0.470  loss 1.89 dB
S3 periods 152.96 / 183.55
-110.61 m/s reads +42.35 / +72.94
candidates -263.56, -110.61, +42.35, +195.30, +348.26
miss on B  30.59, 0.00, 30.59, 61.18, 91.77
unfolds to -110.61 m/s, miss 0.00 m/s
```

The brightest cell is where the fold put it, within half a bin on each axis. On S3 the right
candidate misses by nothing and the others by whole multiples of 30.59 m/s, $\lambda$ times
1 kHz, the two PRFs' greatest common divisor. So the two readings' errors together can reach
half that, 15.30 m/s, before a wrong candidate wins; the 2.87 m/s tolerance returns `nan` long
before.

## Try it in a scenario

Use [scenario 001](../../config/scenario_001_fmcw_low_prf.toml), S1:

```bash
uv run python scripts/run_scenario.py config/scenario_001_fmcw_low_prf.toml --scans 10
```

**Knob:** in a copy of the TOML in `config/`, set `n_pulses = 64` (was 256) in `[[burst]]`, and
run it with `--out runs/s1_64`. Then compare `rd_00009.png` in the two run folders, and what
`[rd]` prints.

- The rate bins get four times wider, 0.1195 → 0.4780 m/s, which the figures show halved,
  0.0597 → 0.2390 m/s. The map's rows look coarser, and `sigma_rate_mps` in `detections.csv`, a
  displayed bin over √12, grows from 0.0172 to 0.0690 m/s.
- $v_{\mathrm{period}}$ does not change: the PRF sets it, not the burst's length. Both figures
  still run ±7.65 m/s, and the peak still sits on the dashed crosshair of the folded truth (at
  scan 9, 39.32 m/s of radial velocity on the figure folds to −6.57 m/s: 78.63 and −13.14 m/s
  of route rate).
- `[rd]` prints scan 0's peak 15.55 dB lower, −36.75 → −52.31 dBW. A quarter of the chirps
  adds a quarter of the amplitude, 12.04 dB, and the folded rate, −5.019 m/s, now lies 10.50
  of the wider bins from zero, halfway between two, which costs 3.91 dB. Those add to 15.95 dB;
  the drop is 0.4 dB less, because over 256 chirps the route walks 0.1 of a range bin, which
  had already cost the longer burst's peak 0.5 dB. The median cell, `rd_noise_floor_dbw`, falls
  5.93 dB (−88.47 → −94.40 dBW), a quarter of the noise.
- The copy ends `1 check(s) failed`: `[geometry]` predicts 45.99 dB of SNR, and `[verify]`
  holds 52.01 dB, for 256 chirps. Right to fail: a TOML's numbers belong to its own settings.

Run `config/scenario_001_fmcw_dual_prf.toml` for two maps, `rd_burst0_*.png` and `rd_burst1_*.png`,
each folded at its own period; `detections.csv` gives each pair a `pair_id` and its unfolded rate.

Intern task: [Can an unrolled solver beat a taper?](../interns/unrolled-sparse-rd.md)

## Things that look like bugs and aren't

**The rectangular window costs "−0.00 dB", and raw windows have a coherent gain below 1.** The
first is negative zero, $-10\log_{10} 1$. The second is SciPy's scaling: its shapes are scaled
to peak at 1, so their mean is less. `normalise=True` brings the gain to 1.000 and leaves the
loss where it was, so read the loss, not the gain, for what a window costs.

**S3's burst B has range bins 149.8213 m apart, not 149.8962 m.** Its repetition interval is
666.67 samples, rounded to 667, and the FFT bins are $f_s/667$ apart. The labels are right for the
FFT that was taken.

## Limits

- The reference chirp's transform is recomputed on every `matched_filter` call; nothing caches it.
- MTI has only the two- and three-pulse cancellers. No staggered PRI, so blind rates stay, and no
  Doppler filter bank.
- Range-walk correction runs only on a pulsed burst whose TOML asks for it. An FMCW map gets
  none: in S1's 120 scans the route changes at most 28.3 m, 0.19 of a bin, in a 256 ms burst.
- Dual-PRF unfolding takes one reading from each burst, so the pipeline pairs plots first, by
  mutual nearest range: a plot whose partner is nearer another plot is left `ambiguous_pair`.
  Two targets can still pair across into a ghost: on S3, one at −110.61 m/s on burst A and
  another at −80.02 m/s on burst B (true rates) unfold to −263.56 m/s, miss 0.00.
- FMCW range unfolding reaches past $c T_c$ of route, where a real FMCW echo would arrive after
  its chirp ended; the simulator does not model that limit
  ([page 3](03-waveforms-and-signals.md#limits)).
- Both axes are circles. `RangeDopplerProduct.rate_at_index_mps` and `index_of` read a fractional
  index across the wrap; `np.interp` would not.

## References

- F. J. Harris, "On the use of windows for harmonic analysis with the discrete Fourier
  transform," *Proc. IEEE*, vol. 66, no. 1, pp. 51–83, Jan. 1978.
- T. T. Taylor, "Design of line-source antennas for narrow beamwidth and low side lobes," *IRE
  Trans. Antennas Propag.*, vol. AP-3, no. 1, pp. 16–28, Jan. 1955.
- M. A. Richards, *Fundamentals of Radar Signal Processing*, 2nd ed., McGraw-Hill, 2014, §3.1.3
  (Doppler and range ambiguities), §4.6 (FM pulse compression), §5.2.1 (pulse cancellers), §5.3
  (pulse Doppler processing), §5.5.4 (ambiguity resolution).
- A. Harrison, *Introduction to Radar Using Python and MATLAB*, Artech House, 2020, ch. 8 (pulse
  compression).
- G. L. Charvat, *Small and Short-Range Radar Systems*, CRC Press, 2014, ch. 3, "Mathematics of
  FMCW Radar".
- N. J. Willis, *Bistatic Radar*, 2nd ed., SciTech, 2005, ch. 3 (the range-sum ellipse), §6.1
  (target Doppler).
- G. W. Stimson, *Introduction to Airborne Radar*, 2nd ed., SciTech, 1998, ch. 12, 21, 25 and 27
  (resolving range and Doppler ambiguities, the choice of PRF, blind zones).
