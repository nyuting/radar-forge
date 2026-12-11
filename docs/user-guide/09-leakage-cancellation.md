# 9. Leakage cancellation: a radar that hears itself

A noise radar sends and listens at once, so its own transmitter and nearby buildings drown the
aircraft it looks for. `radar_forge.clutter` subtracts them from the stream between
[page 3](03-waveforms-and-signals.md#how-it-works-step-by-step)'s step 7 and
[page 4](04-range-doppler-processing.md)'s correlation.

## What this stage does

**The problem.** In scenario 005, **leakage** is the transmitter coupling straight into the
receiver, and **near clutter** the echo of buildings and terrain 300 m to 3 km away. Each is the
radar's **code**, the noise it sent and kept, scaled and delayed by 0 to 160 samples, or
**lags**; a lag is $c/f_s$ = 37.474 m of route at 005's 8 MHz. Together they are the
**disturbance**, 72 dB over the aircraft. Correlation gathers an echo into a peak at its delay and
leaves a flat floor in every cell (page 3, step 7). Blanking the leakage's own cells leaves that
floor in every other cell, the aircraft's too, so the disturbance must leave the stream before
correlation.

**The idea.** The radar knows its code. Before correlation, fit $K$ delayed copies of it, the
**taps**, to the stream by least squares and subtract the fit. The leakage and near clutter go;
the noise and the aircraft stay, because the aircraft's delay lies far past the last tap.

**An example.** Scenario 005 runs three variants: P1, static clutter; P2, a swaying mast added; P3,
a distorting amplifier added. Take P1 at scan 0, on two scales. In the stream, a path's **INR**
(interference-to-noise ratio; CNR for clutter) is its power over the noise in one sample. On the
map, correlation over 819 200 samples lifts its peak by 59.13 dB and leaves its floor at its INR:

```text
 in the stream, dB over the noise a sample   on the map, dB over a cell's noise
 +40, +30, +20  leakage, lags 0, 1, 2         +99.1  the leakage's peak: lag 0, zero Doppler
 +30, +24, +18, +12  clutter, lags 16-160     +40.9  the disturbance's floor, in every cell
 +40.9          the disturbance, all seven    +26.8  the aircraft at lag 937, 14.2 dB under it
   0            noise                           0    noise
 -31.1          the aircraft
```

The fit uses $K$ = 192 taps, past the farthest clutter at lag 160 with a margin ([Limits](#limits)),
over the whole CPI. The stream's power falls by its **cancellation depth** (CA), 40.934 dB, to the
noise. The aircraft then stands 26.76 dB over the floor, as on a **clean** map, made without the
disturbance (26.75 dB), and detection finds it. Both sit 1.3 dB under −31.1 + 59.13 = 28.0 dB, a
straddle loss ([page 4's Limits](04-range-doppler-processing.md#limits)): over the CPI the
aircraft's delay walks from 0.22 to 0.37 of a lag off its cell's centre.

**The whole method**, for each burst's stream $s$ and code $x$:

1. Build the basis $X$: $K$ delayed copies of the code, and of $|x|^2 x$ for a distorting amplifier.
2. Fit their weights $w$ by least squares, over the whole CPI or one block of it at a time.
3. Subtract the fit, $y = s - Xw$. What sits at a lag below $K$ and holds still goes. The map's
   cells at those lags empty near zero Doppler: a **notch** one Doppler bin wide when the fit spans
   the CPI, and wider when it fits each block.
4. Correlate $y$ with the code, as page 4 does.
5. Set the notch's cells, emptied to round-off, to the noise level, so detection
   ([page 5](05-detection.md)) does not weigh round-off against round-off.

On average the fit takes, with the disturbance, $K/N_c$ of the noise ($N_c$ the samples it fits
over) and nothing outside its taps. So CA's **ceiling** is its expected value,
$(1 + \mathrm{INR})/(1 - K/N_c)$ = 40.946 dB here, the depth that leaves only the noise the
fit did not take; a scan's CA scatters about it. Next: each step's function, then the `leakage`
stage that measures CA ([Try it in a scenario](#try-it-in-a-scenario)).

## Quantities and equations

| Quantity | Symbol | Equation | In the code | Scenario 005 P1 |
| :-- | :-- | :-- | :-- | :-- |
| Samples in the stream | — | $N N_s$, batches times samples a batch | `n_pulses * n_samples_per_chirp` | 2048 × 400 = 819 200 |
| Taps; their reach | $K$ | lags $0 \dots K-1$, tap $k$ delayed $k$ samples | `[cancellation] n_taps` | 192; 7195.0 m of route |
| Basis columns | $P$ | $K$ times the number of odd orders | `n_taps * len(odd_orders)` | 192 (P3: 384) |
| Samples a fit sees | $N_c$ | the CPI, or a block widened by the extension each side | `n_samples_per_batch` (the block's length), `n_samples_extension` | 819 200 (P2: 51 200) |
| Delay basis | $X$ | $X[n, qK + k] = \lvert x_{n-k} \rvert^{o_q - 1} x_{n-k}$, $x_{n-k} = x[(n-k) \bmod N N_s]$ | `parallel_hammerstein_basis` | $(819\,200, 192)$, never formed |
| Weights | $w$ | $(X^H X + \delta \bar g I)\,w = X^H s$ | `ls_weights`, `CancellationResult.weights` | `(1, 192)` |
| Residual | $y$ | $y = s - Xw$; with $\delta = 0$, $(I - X(X^HX)^{-1}X^H)s$ | `CancellationResult.residual` | `(819200,)` |
| Disturbance over noise | INR | $\sum_i P_i / \sigma^2$, per sample | `[leakage] inr_db`, `[[clutter]] relative_power_db` | 12 430.1 (40.945 dB) |
| Cancellation depth | CA | $\sum \lvert s \rvert^2 / \sum \lvert y \rvert^2$ | `cancellation_depth_db` | 40.9338 dB at scan 0 |
| Its ceiling, the expected CA | — | $\frac{1 + \mathrm{INR}}{(1 - P/N_c)(1 + \mathrm{INR_{unc}})}$ | `expected_cancellation_depth_db` | 40.9461 dB |
| Peak power a lag-0 echo at Doppler $f$ keeps | $\rho(f)$ | $(1 - \lvert D(f) \rvert^2)^2$, $D(f) = \frac{\sin(\pi f N_c / f_s)}{N_c \sin(\pi f / f_s)}$ | `doppler_notch_response_linear` | nulls of $D$ 9.766 Hz apart (P2: 156.25 Hz) |
| Distortion no linear basis reaches | — | $\frac{2 a_3^2}{1 + 4 a_3 + 6 a_3^2}$ of each path | `distortion_fraction_linear` | P3, $a_3 = -0.07$: −18.835 dB |

Symbols beside [the notation](README.md#notation): $x$ the code (unit power), $o_q$ the basis's
$q$-th odd order. $\sigma^2$ is the noise power in a sample, $P_i$ path $i$'s. $\delta$ is the
diagonal loading, a fraction of the mean diagonal $\bar g$ of the **Gram** matrix $X^H X$.
$\mathrm{INR_{unc}}$ is the disturbance outside the basis's span, over the noise: 0 in P1.

## How it works, step by step

Each step names its function, in `clutter` unless it says otherwise.

**What it removes.** `propagation.disturbance_paths(radar, scenario.leakage, scenario.clutter)`
builds the disturbance for `pipeline.scan_iq`: `[leakage]` `lags_samples`, each with an `inr_db`,
at zero Doppler (`leakage_paths`); each `[[clutter]]` a bistatic `range_m`, a `relative_power_db`
(its CNR) and a `doppler_hz`, 0 unless it sways (`static_clutter_paths`). Their levels are set over
the noise, not from the radar equation. `[transmitter_distortion] a3` distorts the code on every
path (`signal.cubic_amplifier`). The canceller knows only the code.

1. **Build the basis.** `parallel_hammerstein_basis(reference, n_taps, odd_orders=(1,), start=0,
   stop=None)` returns rows `start` to `stop` of $X$, `(stop - start, P)`, order by order. $P$ is
   the basis's column count, $K$ times the number of odd orders (192 for P1, 384 for P3). A tap
   delays the code circularly: the stream is one period of the code (page 3), so at the stream's
   start a tap reads the code's end, as the echo did. `odd_orders=(1,)` is the linear canceller:
   Widrow's two-input canceller (§III, *unverified*), with the code as its reference input. The
   code holds no receiver noise, so the fit can cancel down to the noise. `(1, 3)` adds $|x|^2 x$
   at every tap: Anttila et al.'s parallel-Hammerstein basis (eq. (1); fitted by least squares in
   §III-B, as here).
2. **Form the normal equations without $X$.** This buys speed and memory: $X$ would fill 2.5 GB
   for P1. A reader after the method can skip to step 3.
   `delay_basis_gram(reference, surveillance, n_taps, *, start, stop, odd_orders=(1,))` returns
   the Gram matrix $X^H X$, `(P, P)`, and $X^H s$, `(P,)`, for rows `[start, stop)` (Haykin §9.5).
   Each column of $X$ is the one before it a sample later. So entry $(i, j)$ of $X^H X$ is entry
   $(i-1, j-1)$, plus one product at the window's start, less one at its end, and the first
   column, the code's correlation with itself at lags 0 to $K-1$, fixes the rest. In
   `least_squares_cancel`, `_lag_sums` correlates the code with itself and with the stream by FFT,
   a segment (at most $16K$ samples) at a time. Running sums over segments give any window's sums
   as one difference, and `_assemble` and `_edge_sums` build each window's matrix from its first
   column.
   That costs $O(N_c \log N_c + P^2)$ a window, against $O(N_c P^2)$ for $X^H X$ formed from $X$,
   and gives the same matrix to round-off (`tests/test_clutter.py`). pyAPRiL's `ECAS` forms $X$.
3. **Solve for the weights.** `ls_weights(gram, cross, *, diagonal_loading=0.0)` solves
   $(X^HX + \delta \bar g I)w = X^Hs$ by Cholesky and returns `(w, condition number)`, LAPACK's
   1-norm estimate (Higham, ch. 15, *unverified*). Scaled by the mean diagonal, $\delta$ does not
   depend on the record's length or power. Raise it and an ill-conditioned fit steadies, at a
   bias: at $10^{-3}$, P1's CA falls 0.054 dB, to 40.880 dB. pyAPRiL loads nothing.
4. **Fit and subtract, block by block.** `least_squares_cancel(reference, surveillance, n_taps, *,
   n_samples_per_batch=0, n_samples_extension=0, odd_orders=(1,), diagonal_loading=0.0)` returns a
   `CancellationResult`: `residual` $s - Xw$, `(N N_s,)`; `weights`, `(n_blocks, P)`, returned,
   never applied silently; `gram_condition_number`, `(n_blocks,)`. The fit is one of three, its
   notch following $\rho(f)$:
   - **whole CPI** (`n_samples_per_batch = 0`, `ls_cancel`): one block, one $w$, a projection, the
     extensive cancellation algorithm (ECA) of Colone et al. 2009, and pyAPRiL's `ECAS` with one
     block.
   - **batched** (`n_samples_per_batch` dividing the CPI, `ls_cancel_batched`): one $w$ a block of
     $T_B$, fitted on it, so it follows a disturbance that changes within the CPI. Its notch
     widens to $\pm 1/T_B$, at the price of lines at multiples of $1/T_B$.
   - **sliding** (`n_samples_extension`, whole blocks a side, `ls_cancel_sliding`): each block
     filtered with $w$ fitted on it widened each side, clipped at the CPI's ends (pyAPRiL's `ECAS`
     pads zeros). It keeps the wide notch and moves the lines to the block's rate: P2's run is in
     [Try it in a scenario](#try-it-in-a-scenario).

   Batched and sliding are Colone et al. 2016's ECA-B and ECA-S; neither Colone paper was opened
   (*unverified*).
5. **Or Wiener-SMI**, which 005 does not run. `wiener_smi(reference, surveillance, n_taps)`
   solves the Wiener-Hopf equations (Haykin §2.4) on the biased sample correlations of the code and
   the stream, zero outside the CPI: Haykin's autocorrelation method (§9.2), a Toeplitz matrix by
   FFT, as pyAPRiL's `Wiener_SMI_MRE`. It differs from the whole-CPI fit by edge terms of order
   $K/N_c$: on P1 its CA agrees to 0.0001 dB.
6. **Run it from a table.** `cancel(reference, surveillance, settings)` runs a `[cancellation]`
   table (`settings.CancellationSettings`, its keys the arguments above) and returns a
   `CancellationResult`. `pipeline.scan_products(scenario, scan)` calls it on a noise scan, then
   makes the map (page 4). Scenario 005's table:

   ```toml
   [cancellation]
   method = "least_squares"  # the default; or "wiener"; "none", like no table, passes the stream
   n_taps = 192
   # P2 adds n_samples_per_batch = 51200; P3 adds odd_orders = [1, 3]
   ```
7. **Fill the notch.** `fill_notch(rd_map, n_taps)` returns a copy of the map with the notch
   raised to the noise. Each cell of the zero-Doppler row at lags 0 to $K-1$ under the map's
   median power over ln 2, a noise cell's mean, is set to it; a cell over it keeps its value. An
   unloaded whole-CPI or batched fit leaves those cells at round-off, and detection on round-off
   changes with the platform. `scan_products` fills after every canceller ([Limits](#limits)).
8. **Measure it.** `cancellation_depth_db(surveillance, residual)` is CA.
   `expected_cancellation_depth_db(inr_linear, n_basis, n_samples, inr_uncancelled_linear=0.0)` is
   its ceiling. $\mathrm{INR_{unc}}$ counts an echo past the last tap, whole; a Doppler-$f$ echo,
   $1 - |D(f)|^2$ of it; an amplifier's distortion under a linear basis,
   `distortion_fraction_linear(a3)` of each path. Bussgang (§III, for real signals) splits the
   distorted code into a scaled copy of the code and a part uncorrelated with every delay of it,
   which no delay reaches. A target's floor rises by $(1 - P/N_c)(1 + \mathrm{INR_{unc}})$, and its
   **SINR** (signal-to-interference-plus-noise ratio) falls by as much.

## Try it

This cancels P1's scan 0 and reads, from the weights, each disturbance path at its lag and level:

```python
import numpy as np

from radar_forge import clutter
from radar_forge.constants import SPEED_OF_LIGHT_MPS
from radar_forge.pipeline import scan_iq
from radar_forge.scenario import load_scenario
from radar_forge.units import db_to_power, power_to_db

p1 = load_scenario("config/scenario_005_static_leakage.toml")
noise_w = p1.radar.receiver.noise_power_per_sample_w
lag_m = SPEED_OF_LIGHT_MPS / p1.radar.receiver.sample_rate_hz
scan = next(scan_iq(p1, n_scans=1))  # scan 0
stream, code = scan.cubes[0].reshape(-1), scan.references[0].reshape(-1)  # (819200,) each
result = clutter.cancel(code, stream, p1.cancellation)  # least squares, K = 192, whole CPI
lags = [*p1.leakage.lags_samples, *(round(c.range_m / lag_m) for c in p1.clutter)]
inr = float(np.sum(db_to_power([*p1.leakage.inr_db, *(c.relative_power_db for c in p1.clutter)])))
print("lags", lags, "weights", result.weights.shape)
levels_db = power_to_db(abs(result.weights[0, lags]) ** 2 / noise_w)  # unit-power code: |w|^2 = P_i
print("|w|^2 over the noise, dB", np.round(levels_db, 2))
ca = clutter.cancellation_depth_db(stream, result.residual)
ceiling = clutter.expected_cancellation_depth_db(inr, p1.cancellation.n_taps, stream.size)
print(f"INR {power_to_db(inr):.3f} dB; CA {ca:.3f} dB, ceiling {ceiling:.3f} dB")
```

```text
lags [0, 1, 2, 16, 40, 80, 160] weights (1, 192)
|w|^2 over the noise, dB [40. 30. 20. 30. 24. 18. 12.]
INR 40.945 dB; CA 40.934 dB, ceiling 40.946 dB
```

$|w|^2$ over the noise is each path's INR; the other 185 taps hold noise, at most −51.3 dB. CA
misses its ceiling by 0.012 dB, a finite code's scatter.

This prices the notch for a lag-0 echo, over the CPI and over P2's 51 200-sample block:

```python
from radar_forge import clutter
from radar_forge.units import power_to_db

fs, fits = 8e6, (819_200, 51_200)  # scenario 005's sample rate; its CPI and P2's block
for doppler_hz in (2.0, 9.765625, 78.125, 156.25):
    whole, batched = (clutter.doppler_notch_response_linear(doppler_hz, n, fs) for n in fits)
    whole_db, batched_db = power_to_db(whole), power_to_db(batched)
    print(f"{doppler_hz:7.3f} Hz: whole CPI keeps {whole_db:6.2f} dB, batched {batched_db:6.2f} dB")
```

```text
  2.000 Hz: whole CPI keeps -17.68 dB, batched -65.37 dB
  9.766 Hz: whole CPI keeps   0.00 dB, batched -37.87 dB
 78.125 Hz: whole CPI keeps   0.00 dB, batched  -4.51 dB
156.250 Hz: whole CPI keeps   0.00 dB, batched   0.00 dB
```

A swaying echo at 2 Hz is 0.205 of a Doppler bin from zero: the whole-CPI fit leaves 13.1 % of its
power, $1 - |D|^2$, and the batched fit 0.054 %. The batched fit keeps −4.51 dB at 78.125 Hz,
halfway to its notch's edge at $1/T_B$ = 156.25 Hz, and everything at the edge. One Doppler bin
off, 9.766 Hz, the whole-CPI fit removes nothing, and a block still removes most.

## Try it in a scenario

Read [scenario 005, P1](../../config/scenario_005_static_leakage.toml) first, then run it:

```bash
uv run python scripts/run_scenario.py config/scenario_005_static_leakage.toml --scans 5
```

After `rd` and `detect`, the `leakage` stage, `radar_forge.verify.leakage`, sets two maps beside
`rd`'s cancelled one. **Uncancelled** is made from the stream as heard. **Clean** is made from the
stream less the disturbance's own **echo** (`signal.stream_baseband` on `disturbance_paths`, the
same code, no noise): what a perfect canceller would leave. On the first `acceptance_scans` scans
(5: 0 to 4, the aircraft on a Doppler bin) it checks against `[verify]`:

- `cancellation_depth_db`, CA, printed beside `cancellation_depth_bound_db`, the scan's ceiling;
- `floor_rise_db`: the mean power of 216 cells 2 to 4 Doppler bins and 3 to 20 lags from the
  aircraft's cell, over the clean map's; off its row and column, which its own sidelobes bias;
- `sinr_loss_db`: the aircraft cell's power over that floor, clean less cancelled;
- `target_detections`, with and without cancellation: detections within a bin of the aircraft.

It writes `leakage.csv` and `cancellation.png` (scan 0, before and after). At scan 0 the floor rise
and SINR loss are −0.010 dB, and there is one detection with cancellation, none without.

**The knob: `n_taps` in `[cancellation]`.** Copy the TOML into `config/` (its `trajectory_path` is
relative to the file), set `n_taps = 96`, and run the copy with `--scans 2 --out runs/p1_k96`.

- The taps end at lag 95, 3.6 km of route, short of the 12 dB clutter at lag 160. CA falls to
  28.677 dB, the ceiling with that echo left over: 40.946 − 10 log10(1 + 15.85) = 28.680 dB. The
  printed bound does not move; it assumes every path in the span.
- The floor rises 12.07 dB (12.17 at scan 1, 12.27 predicted), and the aircraft's SINR falls 12.57
  dB, to 14.18 dB. That is still over the CA-CFAR's 12.37 dB threshold factor, so it is found.
- The lag-160 clutter becomes the map's brightest cell: `[rd]` prints `rd_peak_range_index = 160`
  and `rd_peak_rate_index = 1024`, zero Doppler, and `detections.csv` gains a row at 2997.92 m (it
  halves the route) and 0 m/s. The fill does not hide it: it covers lags below $K$ only.
- The copy reports `6 check(s) failed`, three a scan. Right to fail: `[verify]` holds P1's numbers.

The variants turn the two other knobs. Each, run as above, finds the aircraft at scan 0, and each
with the line named deleted loses it:

- [P2](../../config/scenario_005_varying_clutter.toml) adds a 2 Hz copy of the lag-16 clutter, a
  mast in wind, and fits per 6.4 ms block (`n_samples_per_batch = 51200`): CA 39.88 dB, the floor
  1.96 dB up. Delete that line: the whole-CPI fit reaches 20.54 dB, the floor 21.39 dB up. A
  sliding fit does better: 50 µs blocks in 6.45 ms windows (`n_samples_per_batch = 400`,
  `n_samples_extension = 25600`) take CA to 41.70 dB, 41.72 expected, and the floor to the clean
  one. It drops the batched fit's lines at ±156.25 Hz by 20 dB or more (two slow tests in
  `tests/test_clutter.py`).
- [P3](../../config/scenario_005_distorted_transmitter.toml) sends the code through
  `cubic_amplifier` ($a_3 = -0.07$) and fits `odd_orders = [1, 3]`: CA 40.936 dB.
  Delete that line: the distortion a linear basis cannot reach caps CA at 18.79 dB, the floor
  22.48 dB up (18.81 and 22.14 predicted).

## Things that look like bugs and aren't

**`uncancelled_sinr_db` reads −5.10 to +7.97 dB over scans 0 to 4, not −14.2 dB.** It is the
aircraft's cell over the floor. Under the floor that cell holds a floor sample, whose power
scatters as a noise cell's does; the aircraft adds 4 % to its mean.

## Limits

- **Circular delays** (step 1) suit the simulator's stream. A recorded stream is not circular: its
  first $K-1$ samples would need the code sent before the CPI. pyAPRiL delays linearly, zeros
  before the record, and so, *unverified*, do Colone et al.
- **Zero-Doppler copies only.** An echo that moves escapes a whole-CPI notch ([Try it](#try-it)).
  pyAPRiL's ECA also spans Doppler-shifted copies; here a batched fit widens the notch instead.
- **A slow target inside the taps is cancelled.** One at a lag below $K$ and within the notch goes
  with the clutter. The notch is one bin, 0.299 m/s of range rate, for a whole-CPI fit, and
  ±4.78 m/s for a 6.4 ms block; `fill_notch` sets a zero-Doppler one's emptied cell to the noise.
- **Whole-sample lags.** Every 005 route is a whole number of lags. Off one, an echo spreads into
  its neighbours: moved to lag 160.5, the far clutter leaves CA at 31.43 dB with 161 taps and
  40.68 dB with 192, which is why $K$ keeps a margin.
- **`fill_notch` is a heuristic of this library.** It raises the notch to the noise and never
  lowers a cell, so a notch of noise-like cells averages up to $1 + 1/e$ of the noise power
  (1.4 dB). On P1's scan 0 an unloaded whole-CPI or batched fit empties the notch, to
  $4 \times 10^{-11}$ of the fill's amplitude. Loading at $10^{-3}$ leaves each of the seven paths
  in its cell, up to 89.8 times the fill's amplitude (39.06 dB over it): the fill keeps them, and
  detection finds three clusters there. A sliding fit (3.2 ms blocks, one a side) leaves up to
  0.16 of the fill's amplitude and Wiener-SMI 0.83, which the fill raises. The usual practice
  keeps the notch out of detection's test and training cells (*unverified*).
- **A target off the map's 1024 lags**, or within half a lag of its end, has no cell in the
  `leakage` stage: its floor and SINR are `nan`, and their checks fail. The stage reads the first
  target only.
- **$\rho(f)$ is exact for one tap and a constant-modulus code**; for a Gaussian code it is the
  mean, and more taps lower it by about $2K/N_c$ of itself: 0.002 dB on P1.
- **The ceiling treats $\mathrm{INR_{unc}}$ as white**, the library's own model; its noise term is
  the textbook least-squares residual.
- **Not modelled:**
  - transmitter phase noise: no basis built on the code reaches it;
  - IQ imbalance: it adds a term in the code's conjugate, which only a widely linear basis, one
    with delayed conjugates, reaches (Korpi et al., *unverified*);
  - recursive cancellers, LMS and RLS, which adapt sample by sample: the library fits blocks.
- **What the code refuses**, each with a `ValueError`:
  - a `[leakage]`, `[[clutter]]`, `[transmitter_distortion]` or `[cancellation]` table without a
    noise burst, at load; the `leakage` stage on an FMCW or pulsed burst: they describe a stream;
  - `n_samples_per_batch` that does not divide the CPI, an extension not whole blocks, or one
    without a block length: the running sums work in whole blocks;
  - a fitting window with fewer samples than $P$, at load and in `least_squares_cancel`: its
    normal equations would be singular;
  - `method = "wiener"` with blocks, odd orders past 1 or loading: it fits the CPI, linearly;
  - `cancellation_depth_db` on a stream of zero power; a residual of zero power gives `inf`.

## References

- B. Widrow, J. R. Glover, J. M. McCool et al., "Adaptive noise cancelling: principles and
  applications," *Proc. IEEE*, vol. 63, no. 12, pp. 1692–1716, 1975, §III (*unverified*).
- S. Haykin, *Adaptive Filter Theory*, 5th ed., Pearson, 2014, §2.4, §9.2, §9.5, §9.7
  (Wiener-Hopf, data windowing, the normal equations, the projection; section headings checked,
  text *unverified*).
- F. Colone, D. W. O'Hagan, P. Lombardo and C. J. Baker, "A multistage processing algorithm for
  disturbance removal and target detection in passive bistatic radar," *IEEE Trans. Aerosp.
  Electron. Syst.*, vol. 45, no. 2, pp. 698–722, 2009 (ECA; *unverified*).
- F. Colone, C. Palmarini, T. Martelli and E. Tilli, "Sliding extensive cancellation algorithm for
  disturbance removal in passive radar," *IEEE Trans. Aerosp. Electron. Syst.*, vol. 52, no. 3,
  pp. 1309–1326, 2016 (ECA-B, ECA-S, the notch; *unverified*).
- L. Anttila, D. Korpi, V. Syrjälä and M. Valkama, "Cancellation of power amplifier induced
  nonlinear self-interference in full-duplex transceivers," *Proc. Asilomar Conf. Signals, Systems
  and Computers*, 2013 (arXiv:1401.3129), eq. (1), §III-B.
- D. Korpi, L. Anttila, V. Syrjälä and M. Valkama, "Widely-linear digital self-interference
  cancellation in direct-conversion full-duplex transceiver," *IEEE J. Sel. Areas Commun.*,
  special issue on full duplex, 2014 (arXiv:1402.6083; listing seen, text *unverified*).
- J. J. Bussgang, "Crosscorrelation functions of amplitude-distorted Gaussian signals," MIT
  Research Laboratory of Electronics, Tech. Rep. 216, 1952, §III.
- N. J. Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed., SIAM, 2002, ch. 15
  (*unverified*).
- pyAPRiL, `pyapril.clutterCancellation` (`ECAS`, `Wiener_SMI_MRE`), the root README's related work.
