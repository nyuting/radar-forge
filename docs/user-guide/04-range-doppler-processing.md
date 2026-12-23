# 4. Range-Doppler processing

To find an aircraft you need its echo gathered into one bright cell of a **range-Doppler map**,
echo strength against range and range rate. `radar_forge.dsp` makes the map from a burst's cube
([page 3](03-waveforms-and-signals.md)); detection ([page 5](05-detection.md)) finds the cell.

## What this stage does

**The problem.** The cube has a row a chirp and a column a sample, `(n_pulses, n_samples)`, and
every sample holds a little of every echo. In S1, scenario 001's FMCW variant, the aircraft's
echo is 2.07 dB below each sample's noise.

**The idea.** Along a row, an FMCW target is a steady tone whose frequency grows with its range;
down a column, its phase turns by a step per chirp that its range rate sets. An FFT along each axis
adds the target's samples in amplitude into one bright cell; the noise adds only in power.

**An example by hand**, S1 at scan 0: the **bistatic** route, transmitter to aircraft to receiver,
is $R_b = R_T + R_R$ = 35 121.4 m long, and its range rate $\dot R_b$ is +56.16 m/s, receding.

- *Range.* Its 234.3 kHz beat tone ([page 3](03-waveforms-and-signals.md)) lands in column 234,
  counting from 0: 1000 samples a chirp at 1 MHz make range bins 1 kHz apart, wrapping at 1 MHz.
- *Rate.* Its Doppler shift, $-\dot R_b/\lambda$ with $\lambda$ the 3.06 cm wavelength, is
  −1835.9 Hz. One sample a chirp cannot tell a phase step from one a whole turn larger, so a PRF of
  1000 chirps a second sees only ±500 Hz: the FFT reads the shift two PRFs up, +164.1 Hz. The rate
  has **folded** by two **rate periods** of $\lambda\,\mathrm{PRF}$ = 30.59 m/s, to −5.02 m/s, as
  if closing. Row 0 holds the fastest receding rate. The 256 chirps make rows 3.906 Hz apart, zero
  in row 128, so the aircraft lands 42 rows on, in row 170.
- *Strength.* Summing 256 × 1000 samples gains 54.08 dB: 52.01 dB above the noise for a tone on
  a bin centre. This one, 0.30 to 0.40 of a range bin off as the route grows, loses 1.9 dB.

```text
                    column 0: 0 m      column 234: 35 075.7 m      column 999: 149 746.3 m
row 0    +15.30 m/s +--------------------------------------------------------+ receding, Doppler < 0
row 128    0 m/s    |- - - - - - - - - - - - - - - - - - - - - - - - - - - - |
row 170   -5.02 m/s |                    * the aircraft                      |
row 255  -15.18 m/s +--------------------------------------------------------+ closing, Doppler > 0
```

**The whole method** is those two FFTs, the Doppler one shifted since a rate has a sign. A pulsed
or noise echo lasts as long as what was sent, smeared over that much range, so those radars
correlate with it instead of the range FFT: the matched filter. Detections at two PRFs undo a fold.
Next, detection ([page 5](05-detection.md)) reads the map and its two axes, both bistatic.

## Quantities and equations

S1 is `config/scenario_001_fmcw_low_prf.toml`, S2 `scenario_001_pulsed_medium_prf.toml` and S3
`scenario_001_fmcw_dual_prf.toml`, FMCW bursts at 5 and 6 kHz ($p:q$ = 5:6), whose range periods
are 119 917.0 and 99 930.8 m.

| Quantity | Symbol | Equation | In the code | Scenario 001 |
| :-- | :-- | :-- | :-- | :-- |
| Range bin spacing, FMCW | $\Delta R_b$ | $\frac{c f_s T_c}{B N_s}$; $c/B$ when $f_s T_c = N_s$ | `dsp.range_bin_centres_m`, `RangeDopplerProduct.range_bin_m` | S1: 149.8962 m |
| Range period, FMCW | $R_{\mathrm{period}}$ | $N_s \Delta R_b = c f_s / \alpha$ | `RangeDopplerProduct.range_period_m`, `Radar.range_period_m` | S1: 149 896.2 m |
| Range bin spacing and period, pulsed | — | $c / f_s$; $c / \mathrm{PRF}$ | `dsp.delay_bin_centres_m`; `RangeDopplerProduct.range_period_m` | S2: 119.917 m; 11 991.7 m |
| Rate bin spacing | $\Delta v$ | $\frac{\lambda}{N T_{\mathrm{PRI}}}$ | `dsp.doppler_bin_centres_mps`, `RangeDopplerProduct.rate_bin_mps` (negative) | S1: 0.119496 m/s |
| Rate period | $v_{\mathrm{period}}$ | $\lambda\,\mathrm{PRF}$; the map holds $(-v_{\mathrm{period}}/2, +v_{\mathrm{period}}/2]$ | `RangeDopplerProduct.rate_period_mps`, `Radar.rate_period_mps` | S1: 30.5911 m/s; S3: 152.955, 183.546 m/s |
| Gain of the two FFTs | — | $N_s N$ | `dsp.range_doppler_map` | S1: 256 000 |
| Compression ratio; SNR gain of the matched filter | — | $B T_c$; $T_c f_s$ | `dsp.matched_filter` | S2: 20; 25, 13.98 dB |
| Coherent gain of a window | $G_c$ | $\frac{1}{N}\sum_n w[n]$ | `dsp.coherent_gain_linear` | 1.000 rectangular; 0.498 Hann, 0.470 60 dB Taylor |
| Processing loss of a window | — | $-10\log_{10}\frac{(\sum_n w[n])^2}{N\sum_n w[n]^2}$ | `dsp.processing_loss_db` | 0; 1.78 dB Hann, 1.89 dB Taylor, over 256 chirps |
| Straddle loss, $\delta$ bins off a bin centre | — | $-20\log_{10}\frac{\lvert\sum_n w[n]\,e^{-j2\pi\delta n/N}\rvert}{\sum_n w[n]}$, $\lvert\delta\rvert \le \frac12$ | `dsp.straddle_loss_db` | half a bin: 3.92 dB rectangular; 1.41 dB Hann, 1.37 dB Taylor, over 256 chirps |
| MTI power response | — | $\left(2\sin\frac{\pi \dot R_b}{v_{\mathrm{period}}}\right)^{2(n-1)}$, $n$ taps | `dsp.mti_filter` | S1: +6.02 dB at $\pm v_{\mathrm{period}}/2$ (2 taps) |
| Dual-PRF rate reach | — | $\pm q\, v_{\mathrm{period},a}/2$, PRFs in ratio $p:q$ | `dsp.unfold_doppler_dual_prf` | S3: ±458.866 m/s |
| Dual-PRF range repeat | — | $p R_{\mathrm{period},a} = q R_{\mathrm{period},b}$ | `dsp.unfold_range_dual_prf` | S3: 599.6 km |

Symbols used only on this page, beside [the notation](README.md#notation): $w[n]$ window weights.

## How it works, step by step

Each step names its function, in `dsp` unless it says otherwise; [Try it](#try-it) runs them.

1. **Choose a window (optional).** A window weights the samples to taper a row's or a column's
   ends. `dsp.window(name, n_samples, normalise=False, sidelobe_level_db=None)` returns weights
   $w[n]$, `(n_samples,)`, at most 1, from SciPy's `get_window`: the shapes Harris catalogues, and
   Taylor's, in their [symmetric form](#limits). A target off a bin centre leaks into sinc
   **sidelobes** beside its peak, the first 13.3 dB down, where a weaker target can hide. Hann
   pushes them to −31.5 dB and a 60 dB Taylor window to −60 dB, at the price of the processing loss
   and a wider peak: 1.45 bins at 3 dB with Hann, not 0.89.

   `normalise=True` divides by the mean, so a windowed peak keeps its height. `dsp.WINDOW_NAMES`
   lists five fixed shapes, then `"taylor"` and `"chebyshev"`, which need a negative
   `sidelobe_level_db` such as `-60.0`, Chebyshev at most `-45.0`. `dsp.apply_window(cube, name,
   axis=...)` multiplies along one axis, or pass the weights as `weights=` to either FFT.
2. **FMCW: the range FFT.** `dsp.range_fft(cube, weights=None, n_fft=None, axis=-1)` turns fast
   time into range bins $\Delta R_b$ apart, the FFT MATLAB's `phased.RangeDopplerResponse` takes
   for FMCW: `(n_pulses, n_samples)` in, `(n_pulses, n_range_bins)` out, the range profiles. The
   output is not shifted: column 0 is zero delay. Neither FFT normalises: a unit tone peaks at its
   sample count. A larger `n_fft` pads, interpolating with no new resolution; a smaller one raises.
3. **Pulsed or noise: correlate instead.** `migration.pulse_compress(cube, radar, gate=None)`
   correlates each row with `lfm_chirp(B, T_c, f_s)` by `dsp.matched_filter`. A pulsed receiver
   records the chirp itself, $T_c$ long, so an echo smears over $c T_c$ of route, 3.0 km for S2's
   10 µs pulse; correlation squeezes it to about $c/B$ and adds its samples in amplitude, the
   table's matched-filter gain. With the whole PRI recorded the rows are one stream, as an echo
   that runs off a row carries on in the next: they are compressed as one and cut back into rows.
   A range-gated cube's rows are compressed one by one. Either way the first `n_reference - 1`
   samples, negative lags, are dropped, so column 0 is the gate's first sample, zero delay without
   a gate. A TOML's `[migration]` table then corrects **range migration**, the target's range
   crossing bins during a burst; its straight-line part is **range walk** (`migration.py`,
   [page 7](07-range-migration.md)).

   `matched_filter` correlates linearly with the conjugate, time-reversed chirp,
   [unweighted](#limits), as MATLAB's `phased.MatchedFilter` does. It uses
   `scipy.signal.fftconvolve`: a bare product of FFTs would wrap a row's far end onto zero delay.

   A noise radar's stream is correlated with its code by `dsp.batched_correlation(surveillance,
   reference, n_range_lags, n_samples_per_batch)`, `(n_batches, n_range_lags)`. This batches
   algorithm (Kulpa, ch. 3; Moscardini et al.), which pyAPRiL's `cc_detector_ons` also uses, is the
   established fast stand-in for the **two-dimensional matched filter**, one correlation per
   Doppler. It correlates each batch once and leaves Doppler to one FFT across batches, at
   [a loss](#limits).
4. **MTI (optional).** A moving-target indicator, `dsp.mti_filter(samples, n_taps=2, axis=...)`,
   differences neighbouring chirps $x[m]$ along `axis`, which has no default: $x[m+1] - x[m]$, or
   $x[m+2] - 2x[m+1] + x[m]$ for three taps: the two- and three-pulse cancellers. MATLAB's "Ground
   Clutter Mitigation with Moving Target Indication (MTI) Radar" uses the second. Echoes from
   buildings and ground sit at zero rate, their phase unchanged from chirp to chirp, so they
   cancel. So does a target at a **blind rate**, any multiple of $v_{\mathrm{period}}$, which folds
   to zero. Three taps widen the notch: they square the two-tap power response, which is below 1
   within $v_{\mathrm{period}}/6$ of a blind rate. Over S1's 256 chirps, two taps cost a target one
   bin from a blind rate 11.5 dB of SNR, and a target four bins out 2.6 dB. Call it before the
   Doppler FFT, on the cube or the range profiles; the axis gets `n_taps - 1` shorter, and the rate
   axis with it. Other `n_taps`, or more taps than chirps, raise `ValueError`.
5. **The Doppler FFT.** `dsp.doppler_fft(profiles, weights=None, n_fft=None, axis=0)` turns slow
   time into Doppler $f_d$, as `phased.RangeDopplerResponse` transforms its pulses:
   `(n_doppler_bins, n_range_bins)`, shifted to put zero Doppler in row `n_fft // 2`.
   `dsp.range_doppler_map(cube, fast_time_weights=None, slow_time_weights=None)` runs steps 2 and 5
   in one call, returns the same shape, and refuses the same axis twice.
6. **Label the axes.** `dsp.range_bin_centres_m(n_bins, bandwidth_hz, chirp_duration_s,
   sample_rate_hz)` gives the FMCW columns' bistatic ranges, `(n_range_bins,)`;
   `dsp.delay_bin_centres_m(n_bins, sample_rate_hz, range_gate_start_m=0.0)` gives a pulsed or
   noise map's, $c/f_s$ apart from the gate's first sample. `dsp.doppler_bin_centres_mps(n_bins,
   pulse_repetition_interval_s, wavelength_m)` gives the rows' rates, `(n_doppler_bins,)`. Doppler
   rises row by row and the rate is $-\lambda f_d$, so each rate is $\Delta v$ lower than the last,
   and a closing target's is negative, as in `phased.RangeDopplerResponse`'s "Range rate" output.
   The figures draw row 0 at the top
   ([why no row holds $-v_{\mathrm{period}}/2$](#things-that-look-like-bugs-and-arent)).

   `pipeline.map_axes(radar, n_pulses)` picks the axes for a burst; it takes the map's `gate=` and
   `n_range_lags=`, and a gated burst without `gate=` gets the whole PRI's axis, with no error.
   All stay bistatic ([the conventions](README.md#conventions-used-on-every-page)); S1's figure
   halves them, putting the example's cell at 17.54 km, −2.51 m/s.

   `pipeline.range_doppler_product(cube, radar)` runs steps 2, 3, 5 and 6 on one burst, as its
   waveform asks, and returns a `RangeDopplerProduct`: `rd_map`, its axes, their spacings and
   periods, and `index_of(range_m, rate_mps)`, the fractional cell where an unfolded truth appears.
   Called directly, it needs what `pipeline.scan_products` passes:
   - `gate=` for a gated pulsed burst, else `ValueError`;
   - `reference=` and `n_range_lags=` for a noise burst, else `ValueError`;
   - `migration=` for a TOML with a `[migration]` table, else no correction:
     `scenario_004_keystone_k1.toml`'s peak falls 16.20 dB.

   An FMCW cube with a receive channel axis gives one map per channel in `channels`; `rd_map` is
   their mean.
7. **Fold and unfold.** `dsp.fold_range_rate_mps(range_rate_mps, rate_period_mps)` says where a true
   rate appears on the map, folded by whole $v_{\mathrm{period}} = \lambda\,\mathrm{PRF}$. There it
   looks like any other target, and as the true rate crosses a fold its cell jumps to the map's
   other edge. `dsp.fold_into_period(value, period, lower=...)` folds any value, a range say, into
   `[lower, lower + period)`; a map's range takes `lower=0.0`. `dsp.unfold_doppler_dual_prf(a, b,
   rate_period_a_mps, rate_period_b_mps, max_range_rate_mps=..., tolerance_mps=...)` finds the one rate, within a
   bound you set, that fits readings at [two PRFs](#limits). It takes reading $a$, folded at
   $v_{\mathrm{period},a} = \lambda\,\mathrm{PRF}_a$ (S3's 5 kHz burst in [Try it](#try-it)), and
   reading $b$, at $v_{\mathrm{period},b} = \lambda\,\mathrm{PRF}_b$, and:
   1. lists every candidate $a + k\,v_{\mathrm{period},a}$, whole $k$, within ±`max_range_rate_mps`;
   2. folds each at $v_{\mathrm{period},b}$ and measures its mismatch from $b$ round the circle;
   3. keeps the nearest, and returns the pair `(rate, mismatch)`, the rate `nan` when the mismatch
      passes `tolerance_mps`; `pipeline.scan_plots` then marks the pair `unresolved_rate`.

   Set the bound to the fastest rate the scene can hold, inside the pair's reach, and the
   tolerance to a couple of bins, as `scan_plots` does: `[detection] max_bistatic_range_rate_mps`
   and two of the coarser map's rate bins. S3 passes 400 m/s, inside the table's reach; pass the
   same when you unfold by hand. Outside these the answer can be wrong ([Limits](#limits)).
   `unfold_range_dual_prf` runs the same steps for range over `[0, max_range_m]`; both call
   `dsp.unfold_dual_period`.

## Try it

This forms S1's map at scan 0 and finds its brightest cell where the example's fold put it,
within half a bin on each axis:

```python
import numpy as np

from radar_forge import dsp, figures
from radar_forge.pipeline import range_doppler_product, scan_iq
from radar_forge.scenario import load_scenario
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
```

```text
map (256, 1000), gain of the two FFTs 54.08 dB
range bins 149.8962 m apart, 0.0 to 149746.3 m
rate bins -0.119496 m/s apart, +15.2955 to -15.1760
truth 35121.4 m, +56.1629 m/s, folded -5.0192 m/s
expected at row 170.00, column 234.30; brightest cell (170, 234)
a figure shows range_m and range_rate_mps, times 0.5
```

For a peak's SNR, divide its power by a cell's mean noise, `noise_power_per_sample_w * rd_map.size`
(the FFTs do not normalise); the median cell, `rd_noise_floor_dbw`, is ln 2 of it, 1.59 dB lower.

This prices three windows over S1's 256 chirps, and what each loses for a target half a bin
off:

```python
from radar_forge import dsp

for name, level in (("rectangular", None), ("hann", None), ("taylor", -60.0)):
    w = dsp.window(name, 256, sidelobe_level_db=level)
    gain, loss = dsp.coherent_gain_linear(w), dsp.processing_loss_db(w)
    off = dsp.straddle_loss_db(0.5, name, 256, sidelobe_level_db=level)
    print(f"{name:<11} gain {gain:.3f}  loss {loss:.2f} dB  half a bin off {off:.2f} dB")
```

```text
rectangular gain 1.000  loss -0.00 dB  half a bin off 3.92 dB
hann        gain 0.498  loss 1.78 dB  half a bin off 1.41 dB
taylor      gain 0.470  loss 1.89 dB  half a bin off 1.37 dB
```

A window costs its processing loss everywhere and saves straddle loss between bins: Hann gives
up 1.78 dB on a bin centre to lose 2.51 dB less half a bin off.

This unfolds S3's fastest closing rate, at scan 93, from its two bursts, one step of
[step 7](#how-it-works-step-by-step) at a time:

```python
import numpy as np

from radar_forge import dsp
from radar_forge.scenario import load_scenario, truth_geometry

s3 = load_scenario("config/scenario_001_fmcw_dual_prf.toml")
rate_period_a_mps, rate_period_b_mps = (radar.rate_period_mps for radar in s3.radars)
true_mps = truth_geometry(s3)[93].bistatic_range_rate_mps[0]
read_a = dsp.fold_range_rate_mps(true_mps, rate_period_a_mps)
read_b = dsp.fold_range_rate_mps(true_mps, rate_period_b_mps)
candidates = read_a + np.arange(-2, 3) * rate_period_a_mps  # the five within +-400 m/s
mismatches = np.abs(dsp.fold_range_rate_mps(candidates - read_b, rate_period_b_mps))
unfolded, mismatch = dsp.unfold_doppler_dual_prf(
    read_a,
    read_b,
    rate_period_a_mps,
    rate_period_b_mps,
    max_range_rate_mps=400.0,
    tolerance_mps=2 * rate_period_b_mps / 128,
)
print(f"{true_mps:+.2f} m/s reads {read_a:+.2f} / {read_b:+.2f}")
print("candidates", ", ".join(f"{c:+.2f}" for c in candidates))
print("mismatch on B", ", ".join(f"{m:.2f}" for m in mismatches))
print(f"unfolds to {unfolded:+.2f} m/s, mismatch {mismatch:.2f} m/s")
```

```text
-110.61 m/s reads +42.35 / +72.94
candidates -263.56, -110.61, +42.35, +195.30, +348.26
mismatch on B 30.59, 0.00, 30.59, 61.18, 91.77
unfolds to -110.61 m/s, mismatch 0.00 m/s
```

The right candidate has no mismatch, the others whole multiples of 30.59 m/s, $\lambda$
times 1 kHz, the PRFs' greatest common divisor. So the two readings' errors together can reach
half that, 15.30 m/s, before a wrong candidate wins; the 2.87 m/s tolerance returns `nan` first.

## Try it in a scenario

Use [scenario 001](../../config/scenario_001_fmcw_low_prf.toml), S1:

```bash
uv run python scripts/run_scenario.py config/scenario_001_fmcw_low_prf.toml --scans 10
```

**Knob:** in a copy of the TOML in `config/`, set `n_pulses = 64` (was 256) in `[[burst]]`, and
run it with `--out runs/s1_64`. Then compare `rd_00009.png` in the two run folders, and what
`[rd]` prints.

- The rate bins get four times wider, 0.4780 m/s. The map's rows look coarser, and
  `sigma_rate_mps` in `detections.csv` grows from 0.0172 to 0.0690 m/s: it is a displayed bin,
  half the map's, over √12.
- $v_{\mathrm{period}}$ stays: the PRF sets it, not the burst's length. Both figures still run
  ±7.65 m/s, and the peak still sits on the dashed crosshair of the folded truth. At scan 9 the
  figure's 39.32 m/s of radial velocity folds to −6.57 m/s; on the route, twice that, 78.63 m/s
  folds to −13.14 m/s.
- `[rd]` prints scan 0's peak 15.55 dB lower, −36.75 → −52.31 dBW. A quarter of the chirps
  adds a quarter of the amplitude, 12.04 dB, and the folded rate now lies 10.50 of the wider
  bins from zero, halfway between two, which costs 3.91 dB. Those add to 15.95 dB; the drop is
  0.4 dB less, because range walk over 256 chirps had already cost the longer burst's peak
  0.5 dB. The median cell, `rd_noise_floor_dbw`, falls 5.93 dB, −88.47 → −94.40 dBW: a quarter
  of the noise.
- The copy ends `1 check(s) failed`: `[geometry]` predicts 45.99 dB of SNR, and `[verify]`
  holds the SNR for 256 chirps. Right to fail: a TOML's numbers belong to its own settings.

Run `config/scenario_001_fmcw_dual_prf.toml` for two maps, `rd_burst0_*.png` and `rd_burst1_*.png`,
each folded at its own period; `detections.csv` gives each pair a `pair_id` and its unfolded rate.

Intern task: [Can an unrolled solver beat a taper?](../interns/unrolled-sparse-rd.md)

## Things that look like bugs and aren't

**The rectangular window costs "−0.00 dB", and raw windows have a coherent gain below 1.** The
first is negative zero, $-10\log_{10} 1$. The second is SciPy's scaling: its shapes are scaled
to peak at 1, so their mean is less. `normalise=True` brings the gain to 1 and leaves the loss
where it was, so read the loss, not the gain, for what a window costs.

**Row 0 is $+v_{\mathrm{period}}/2$, but no row is $-v_{\mathrm{period}}/2$.** With an even
number of chirps the shifted FFT holds −PRF/2 but not +PRF/2, and the rate is $-\lambda f_d$. So
a rate half a period up or down reads as half a period up, and `fold_range_rate_mps` folds into
the same interval. An odd number keeps zero rate in row `n // 2`, its rows $\pm (N-1)/2$ steps
out, none on the edge.

**S3's burst B has range bins 149.8213 m apart, not burst A's $c/B$.** Its repetition interval
is 666.67 samples, rounded to 667, and the FFT bins are $f_s/667$ apart. The labels are right
for the FFT that was taken.

## Limits

- The pipeline runs no window and no MTI: `range_doppler_product` leaves both for you to call.
- A peak read off the map is low by the straddle loss of its offset on each FFT axis (an FMCW
  map's range, any map's rate), summed in dB: S1's aircraft, 0.30 to 0.40 of a range bin off,
  loses 1.33 to 2.42 dB (`dsp.straddle_loss_db`). The map does not interpolate it back.
- `window` returns symmetric weights (`fftbins=False`), SciPy's form for filter design; SciPy and
  Harris give the periodic "DFT-even" form, last point dropped, for spectral analysis. Over 256
  chirps a periodic Hann gains 0.500 and loses 0.017 dB less. The code keeps the form of
  `numpy.hanning` and `scipy.signal.windows`' default; every window number here uses it.
- `matched_filter` recomputes the reference chirp's transform on every call; nothing caches it.
- `matched_filter` does not weight the reference, so a chirp's range sidelobes stay about 13.3 dB
  down. A window on the reference lowers them at its processing loss: a 35 dB Taylor puts them
  about 34 dB down on a chirp of compression ratio 200, for 0.92 dB of SNR.
- The batches algorithm takes the Doppler phase as fixed across a batch, so a noise map's target
  at Doppler $f_d$ loses $\mathrm{sinc}^2(f_d T_B)$, $T_B$ one batch: 0.91 dB halfway to the
  map's Doppler edge, 3.92 dB at it. The two-dimensional matched filter has no such loss.
- MTI has only the two- and three-pulse cancellers. No staggered PRI, so blind rates stay, and no
  Doppler filter bank.
- Range-migration correction runs only on a pulsed burst whose TOML asks for it. An FMCW map gets
  none: in S1's 120 scans the route changes at most 28.3 m, 0.19 of a bin, in a 256 ms burst.
- Dual-PRF unfolding trusts its bound. On S3 with ±400 m/s, +600 m/s comes back sure of itself
  at −317.73 m/s, twice the reach lower, where both folds repeat. A bound past the reach is
  accepted, and two candidates then fit: with ±700 m/s, +300 m/s unfolds to −617.73 m/s. It
  refuses equal periods, and a bound no larger than half the smaller period, where nothing folds;
  the range unfold refuses equal periods only for a bound past one period.
- Dual-PRF unfolding takes one reading from each burst, so the pipeline pairs plots first, by
  mutual nearest range: a plot whose partner is nearer another plot is left `ambiguous_pair`.
  Two targets can still pair across into a ghost: on S3, a target truly at −110.61 m/s on
  burst A and another truly at −80.02 m/s on burst B unfold to −263.56 m/s, mismatch 0.00.
- Two PRFs are the fewest that unfold, and S3 transmits two. With a third, a ghost must fit three
  readings. Trunk and Brockett resolve range ambiguities by clustering; step 7 is a search over
  two readings. MATLAB's "Dynamic Selection of Optimal High PRF Sets for Airborne Radar" adds a
  third PRF because it "extends the range without any blind zones to over 18 km". A **blind
  zone** is a range [eclipsed](03-waveforms-and-signals.md#limits): its echo returns while the
  radar transmits.
- FMCW range unfolding reaches past the [chirp cap](03-waveforms-and-signals.md#limits), $c T_c$
  of route, where a real echo arrives after its chirp ends; the simulator does not model it.
- Both axes are circles, except a noise map's range axis: a window of lags, which does not wrap.
  `index_of` and `RangeDopplerProduct.rate_at_index_mps` read a fractional index across the wrap;
  `np.interp` would not.

## References

- F. J. Harris, "On the use of windows for harmonic analysis with the discrete Fourier
  transform," *Proc. IEEE*, vol. 66, no. 1, pp. 51–83, Jan. 1978.
- T. T. Taylor, "Design of line-source antennas for narrow beamwidth and low side lobes," *IRE
  Trans. Antennas Propag.*, vol. AP-3, no. 1, pp. 16–28, Jan. 1955.
- M. A. Richards, *Fundamentals of Radar Signal Processing*, 2nd ed., McGraw-Hill, 2014, §4.6 (FM
  pulse compression), §5.2.1 (pulse cancellers), §5.3 (pulse Doppler processing).
- K. Kulpa, *Signal Processing in Noise Waveform Radar*, Artech House, 2013, ch. 3 (the batches
  algorithm).
- C. Moscardini, D. Petri, A. Capria, M. Conti, M. Martorella and F. Berizzi, "Batches algorithm
  for passive radar: a theoretical analysis," *IEEE Trans. Aerosp. Electron. Syst.*, vol. 51,
  no. 2, pp. 1475–1487, 2015.
- G. Trunk and S. Brockett, "Range and velocity ambiguity resolution," *The Record of the 1993
  IEEE National Radar Conference*, pp. 146–149, 1993.
- MathWorks, "Ground Clutter Mitigation with Moving Target Indication (MTI) Radar," Radar Toolbox.
- MathWorks, "Dynamic Selection of Optimal High PRF Sets for Airborne Radar," Radar Toolbox.
- A. Harrison, *Introduction to Radar Using Python and MATLAB*, Artech House, 2020, ch. 8 (pulse
  compression).
- G. L. Charvat, *Small and Short-Range Radar Systems*, CRC Press, 2014, ch. 3.
- N. J. Willis, *Bistatic Radar*, 2nd ed., SciTech, 2005, ch. 3 (the range-sum ellipse), §6.1
  (target Doppler).
- G. W. Stimson, *Introduction to Airborne Radar*, 2nd ed., SciTech, 1998, ch. 12, 21, 25 and 27
  (resolving range and Doppler ambiguities, the choice of PRF, blind zones).
