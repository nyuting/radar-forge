# 7. Range migration: a target that leaves its bin

To add up a fast target's pulses, you need its echo in one range bin for the whole burst.
`radar_forge.migration` holds it there for a pulsed burst whose TOML has `[migration]`, between
pulse compression and the Doppler FFT ([page 4](04-range-doppler-processing.md), steps 3 and 5).

## What this stage does

**The problem.** A fast target crosses many range bins in a burst: **range migration**, at a steady
rate the **range walk**. Summed, its pulses smear the peak, like a car in a long exposure.

**The idea.** An FFT along range splits the echo into **range frequencies** $f$. A delay turns each
one's phase in proportion to its radio frequency $f_c + f$. So range is a phase slope across $f$.
As the target moves, each phase turns at a rate of its own, and the slope walks. The **keystone**
reads each range frequency's pulses at $f_c/(f_c + f)$ of their times, so each turns as the carrier
does and the slope holds: the echo keeps its pulse-0 bin. A panning camera keeps one car sharp; the
keystone holds every target at once.

**An example**, scenario 004's K1: a rocket 2500 m from a 9.8 GHz radar sending 500 MHz pulses,
closing at 340 m/s. Its route, 5000 m there and back, shrinks 13.93 m in a 20.48 ms burst of 1024
pulses: the echo walks 27.87 range bins of 0.49965 m, or 23.2 resolution cells of 0.6 m. Added in
phase, the pulses would lift its SNR from −1.22 dB a compressed pulse to 28.89 dB; uncorrected it
keeps 3.10 dB, and CFAR misses it.

```text
 range bin    372      386      400
 pulse 0       .        .        *    uncorrected: about 37 pulses a bin; the peak, in bin 386,
 pulse 512     .        *        .    falls 25.79 dB below the pulses added in phase
 pulse 1023    *        .        .    keystoned: every pulse in bin 399.94, 0.08 dB short
```

Walk needs many pulses and a band that is a fair fraction of the carrier. With its Doppler within
±PRF/2, an echo walks at most 26.1 resolution cells a burst in scenario 004, 0.026 in 001.

**The whole method**, on `data_rfst`, page 4's compressed pulses as range by slow time: an FFT
along range, then the keystone. A Doppler folded past ±PRF/2 needs its **fold factor**, the whole
PRFs it lost, put back (K3). The keystone leaves an accelerating target's Doppler changing, which a
**Doppler-rate filter** takes out (K2). The fold factor and the filter's acceleration are found by
trying values and keeping the brightest map peak. Then back to range for the Doppler FFT.
[Page 8](08-the-data-chip.md) estimates range, rate and acceleration from the result.

## Quantities and equations

K1, K2 and K3 are scenario 004's three variants, `config/scenario_004_keystone_k1.toml`, `_k2`
and `_k3`. One radar watches a rocket: in K1 coasting, −680 m/s of range rate; in K2 starting as K1
and accelerating at 15 g radial, −294.20 m/s² of route length. In K3 it closes at 1100 m/s,
−2200 m/s of range rate, Doppler folded.

Symbols used only on this page, beside [the notation](README.md#notation): $\ddot R_b$ the
route's acceleration and $a$ a trial value of it; $m$ the pulse, from 0; slow time
$t = m\,T_{\mathrm{PRI}}$, zero at pulse 0, and $t'$ the keystoned slow time. $M$ is the range
FFT's length, $P(f)$ the pulse's spectrum, $P_{\mathrm{peak}}$ a map's peak power read off the
bin grid and $P_0$ pulse 0's compressed peak. The code's docstrings and figure labels write $f_0$
for $f_c$, $\tau$ for $t'$ and $F$ for $\kappa$; here $\tau$ is the delay and $F$ the noise figure.

| Quantity | Symbol | Equation | In the code | Scenario 004 |
| :-- | :-- | :-- | :-- | :-- |
| Range bin spacing; resolution | — | $c/f_s$; $c/B$ | `dsp.delay_bin_centres_m` | 0.49965 m; 0.59958 m |
| Walk over a burst, in bins | — | $\lvert\dot R_b\rvert N T_{\mathrm{PRI}} f_s/c$ | the `keystone` stage's `walk_bins` | K1: 27.872; K3: 90.174 |
| Largest walk with Doppler unfolded, in cells $c/B$ | — | $N B/(2 f_c)$, at $\lvert\dot R_b\rvert = \lambda\,\mathrm{PRF}/2$ | — | 26.12 (31.35 bins), at 764.78 m/s |
| Range frequency of bin $i$ of the range FFT | $f$ | $i f_s/M$ below $M/2$, $(i - M) f_s/M$ at or above | `RangeSpectrum.range_frequency_hz` | $M$ = 2048; the echo fills ±250 MHz |
| Keystone scale | $s(f)$ | $f_c/(f_c + f)$ | `KeystoneResult.slow_time_scale` | 1.0262 at $-B/2$, 0.9751 at $+B/2$ |
| Doppler in PRFs | $\nu$ | $f_d/\mathrm{PRF} = -\dot R_b/(\lambda\,\mathrm{PRF})$ | `FoldFactorSearch.doppler_cycles_per_pulse` | K1: 0.4446; K3: 1.4383 |
| Fold factor | $\kappa$ | $\nu$ to the nearest whole number | `fold_factor` | K3: 1; reads −670.45 m/s |
| Walk a fold factor $\Delta\kappa$ wrong leaves | — | $\lvert\Delta\kappa\rvert\,\lambda\,\mathrm{PRF}\,N T_{\mathrm{PRI}} f_s/c$ bins | — | 62.69 bins per unit |
| One fold factor across the band | — | $\nu(1 \pm B/2f_c)$ within $\kappa \pm \tfrac12$ | refused past it by `fold_factor_search` | K3: 1.4016 to 1.4750; edge −2237.26 m/s |
| Doppler spread from the Doppler rate | — | $\lvert\ddot R_b\rvert N T_{\mathrm{PRI}}/\lambda$, over bins $\mathrm{PRF}/N$ | — | K2: 196.96 Hz, 4.034 bins |
| Range curvature: about the chord; from pulse 0's range, at the last pulse | — | $\lvert\ddot R_b\rvert (N T_{\mathrm{PRI}})^2/8$; $\lvert\ddot R_b\rvert (N T_{\mathrm{PRI}})^2/2$ | — | K2: 15.42 mm, 0.031 bins; 61.70 mm, 0.123 bins |
| Loss | — | $10\log_{10}\bigl(P_{\mathrm{peak}}/(N^2 P_0)\bigr)$ | `integrated_peak`; the stage's `*_loss_db` | K2: −25.61 uncorrected; K3: −34.72 uncorrected, −31.16 at $\kappa$ = 0, −0.08 at 1 |

A point echo in the range spectrum, after compression, is

$$ S(f, t) = \lvert P(f)\rvert^2 \exp\left(-j 2\pi (f_c + f) R_b(t)/c\right) $$

Its $f_c R_b(t)$ term turns the phase pulse by pulse, the Doppler; its $f R_b$ term, a slope
across $f$, is the range, and while $R_b$ changes, the walk. The keystone sets $t = s(f)\,t'$,
which leaves $f_c \dot R_b t'$, the same at every $f$; $s(f)$ holds no rate, so one rescaling
serves every target. The Doppler-rate filter, for trial $a$, cancels what an acceleration leaves
after it:

$$ H(f, t') = \exp\left(+j\frac{2\pi}{c}\,\frac{f_c^2}{f_c + f}\,\frac{a\,t'^2}{2}\right) $$

## How it works, step by step

Each step names its function, in `migration` unless it says otherwise. The input, `data_rfst`,
`(n_pulses, n_range[, n_rx])`, is what `migration.pulse_compress(cube, radar, gate=)` returns
(page 4, step 3), pulses first though its name puts range first. Receive channels ride along. The
correcting functions (steps 2 and 4 to 6, and `compensate_migration`) each return a frozen
result, a new `data_rfst` of the same shape beside its intermediates. The range spectrum stays
inside them, so a corrected `data_rfst` goes into `dsp.doppler_fft` as an uncorrected one does,
and step 1 sets its signed frequencies and padding for all of them.

1. **Into the range spectrum.** `range_spectrum(data_rfst, sample_rate_hz=, n_range_fft=None)`
   returns a `RangeSpectrum`: `spectrum`, `(n_pulses, M[, n_rx])`, unshifted, and its signed
   `range_frequency_hz`. $M$ defaults to the next power of two at least twice the range bins,
   2048 for K1's 1024, so a walk of up to `n_range` bins cannot wrap. An $M$ below `n_range`, or
   $f_s \le 0$, raises `ValueError`.
2. **Keystone.** `keystone(data_rfst, carrier_frequency_hz=, sample_rate_hz=, fold_factor=0,
   method="czt")` returns a `KeystoneResult`: `data_rfst`, `range_frequency_hz`,
   `slow_time_scale` $s(f)$, `fold_factor` and `method`. Each range frequency's pulses are read
   at $s(f)\,t$: below the carrier $s > 1$ reads past the last pulse, above it $s < 1$ stops
   short, so the grid of samples, frequency against time, is a keystone. This is Richards'
   keystone memo, eqs. 8 to 11, after Perry, DiPietro and Fante; no library in the README's
   related-work table has one, nor MATLAB's Radar Toolbox (*unverified*, both). The memo centres
   the burst, splitting the reading past its ends between them. Here slow time starts at pulse
   0, the scan's truth time, so the echo keeps pulse 0's range and all of that reading falls on
   the closing pulses ([they ring](#things-that-look-like-bugs-and-arent)). A carrier at or
   below $f_s/2$ raises `ValueError`, since $f_c + f$ must stay positive, and so does a
   `fold_factor` that is not an integer.
3. **Interpolate slow time.** `keystone(method=)` calls `_interpolate_slow_time`. `method="czt"`,
   the default, is DFT interpolation, the band-limited interpolant the memo's windowed sinc
   approximates. It evaluates the $N$ pulses' DFT at the rescaled times, a **chirp-z transform**
   along each range frequency, by Bluestein's FFT convolution in one call (Bluestein,
   *unverified*). At K1's size `scipy.signal.czt` gives the same rows, to 6×10⁻¹¹ of a row's peak,
   one call a range frequency, since it takes one spacing `w` a call. Zhu, Li and Zhu keystone by
   such a scaled transform, with no interpolation kernel (*unverified*).
   `method="sinc"` is the baseline, a Hann-tapered sinc eight pulses each side, zero past the
   burst; the memo's is Hamming-tapered and longer. It loses more ([Try it](#try-it)). Every
   keystone comes here, so any other `method` raises `ValueError`, in each function that takes
   one.
4. **Fold factor (Doppler folded, K3).** Slow time sampled at the PRF sees only $\nu$'s alias, and
   the keystone rescales the alias, so it straightens the wrong walk: K3 keystoned at $\kappa$ = 0
   keeps 62.7 of its 90.2 bins. The fold factor $\kappa$ is put back after the rescaling by
   $e^{+j 2\pi \kappa m s(f)}$, the memo's eq. 16: `keystone(..., fold_factor=)` when you know it.
   Otherwise `fold_factor_search(data_rfst, carrier_frequency_hz=, sample_rate_hz=, bandwidth_hz=,
   fold_factor_max=)` returns a `FoldFactorSearch`: the `fold_factors` from −`fold_factor_max` to
   +`fold_factor_max` and each one's `integrated_peak_linear`, the brightest `fold_factor`, applied
   in `data_rfst`, and `doppler_cycles_per_pulse`, the unfolded $\nu$. It rescales once and
   multiplies by each $\kappa$'s phase in turn; only the true one leaves no walk, so it gives the
   brightest map, the memo's test (its §6). Each is scored on every
   $\lfloor M/n_{\mathrm{range}}\rfloor$-th range frequency, which undoes the padding, so the map
   still spans the whole gate. A negative `fold_factor_max`, or a target whose band spans
   [two fold factors](#limits), raises `ValueError`: in a scenario run the first stops the load,
   the second the `rd` stage.
5. **Doppler-rate filter (accelerating, K2).** An acceleration changes the Doppler through the
   burst, its **Doppler rate**: a chirp in slow time that spreads K2's peak over 4.03 Doppler bins,
   while its range bends 0.12 of a bin by the last pulse. So after the keystone the filter takes
   that phase out: `doppler_rate_compensation(data_rfst, carrier_frequency_hz=, sample_rate_hz=,
   prf_hz=, accelerations_mps2=, jerks_mps3=None)` multiplies by $H$ for each trial $a$, a bistatic
   acceleration in m/s², positive receding, and keeps the brightest. It returns a
   `DopplerRateCompensation`: the curve `integrated_peak_linear`, `(n_accelerations, n_jerks)`,
   and the best `acceleration_mps2`, applied in `data_rfst`. An empty `accelerations_mps2` or
   `jerks_mps3` raises `ValueError`. Huang et al. derive $H$ by substituting the keystone into the
   echo (*unverified*). Each trial is scored on up to five range bins about the input's brightest
   cell (fewer at the gate's edge), with $H$ at $f = 0$: the rest of $H$ only straightens that
   range curvature. The stage calls this filter the **dechirp**: it removes a chirp in slow time,
   not [page 3](03-waveforms-and-signals.md)'s FMCW deramp. On a cube not keystoned it only
   dechirps, and the walk stays.
6. **Second-order keystone (curvature).** `second_order_keystone(data_rfst,
   carrier_frequency_hz=, sample_rate_hz=, method="czt")` reads slow time at $\sqrt{s(f)}$,
   which removes the range curvature of a target accelerating from rest at pulse 0: Kirkland,
   *unverified*. It rescales a linear walk too, to about half: K1 keeps 13.9 of its 27.9 bins,
   13.6 if keystoned first. So it suits a target whose walk is negligible, and `[migration]`
   does not run it.
7. **Measure the peak off the bin grid.** `integrated_peak(data_rfst, refine_range=True,
   oversample=16)` returns an `IntegratedPeak`: `power_linear`, and the fractional
   `doppler_bin` (unshifted) and `range_bin`. It takes the Doppler FFT's brightest cell, refines
   its Doppler by three Aboutanios-Mulgrew iterations (`_fourier.aboutanios_mulgrew`, within
   10⁻¹² of a bin on a noiseless 1024-pulse tone; Aboutanios and Mulgrew, *unverified*), then its
   range on a 1/16-bin grid by band-limited interpolation. K1's keystoned peak, 0.245 of a
   Doppler bin off a centre, reads −1.00 dB on the bin grid against −0.08 dB off it: page 4's
   [straddle loss](04-range-doppler-processing.md#quantities-and-equations), the loss of a peak
   between bin centres, would pass for migration loss. Channels add in power. Both searches
   refine the peak's Doppler the same way, but read its range on the bin grid.
8. **All at once.** `compensate_migration(data_rfst, radar, method="none", keystone="czt",
   fold_factor_max=0, accelerations_mps2=())` returns `CompensatedPulses`: `data_rfst` and the
   `keystone`, `fold` and `rate` results. Each is `None` if it did not run, `keystone` too when
   the search ran in its place; `fold_factor` and `acceleration_mps2` read 0 if not searched.
   `method` decides what runs:
   - `"none"`: `data_rfst` comes back unchanged;
   - `"keystone"`: step 2 at $\kappa$ = 0, or step 4 over ±`fold_factor_max` when it is positive;
   - `"keystone_doppler_rate"`: that, then step 5 over `accelerations_mps2`.

   `pipeline.range_doppler_product(..., migration=)` calls it with the TOML's `[migration]`,
   `settings.MigrationSettings`: `method`, `keystone` (`"czt"` or `"sinc"`), `fold_factor_max`,
   and `acceleration_search_mps2 = [low, high, step]`, bistatic and inclusive, which becomes
   `accelerations_mps2`. `MigrationSettings` refuses a search its method does not run, and so
   does `compensate_migration`, with an unknown `method` or `keystone` too.

## Try it

This compresses K1's scan 0 with no noise, keystones it and forms each map, the calls a burst
runs from `data_rfst` to the Doppler FFT:

```python
import numpy as np

from radar_forge import dsp, migration
from radar_forge.pipeline import synthesise
from radar_forge.scenario import load_scenario, truth_geometry
from radar_forge.units import power_to_db

k1 = load_scenario("config/scenario_004_keystone_k1.toml")
radar, n_pulses, gate = k1.radar, k1.n_pulses_per_burst[0], k1.gates[0]
cube = synthesise(radar, truth_geometry(k1)[0], k1.rcs_m2, n_pulses, rng=None, gate=gate)
data_rfst = migration.pulse_compress(cube, radar, gate=gate)  # (n_pulses, n_range), no noise
pulse_w = migration.integrated_peak(data_rfst[:1]).power_linear  # pulse 0's peak, off the grid
carrier_hz = radar.transmitter.carrier_frequency_hz
hz = {"carrier_frequency_hz": carrier_hz, "sample_rate_hz": radar.receiver.sample_rate_hz}
keystoned = migration.keystone(data_rfst, **hz)
for label, data in (("compressed", data_rfst), ("keystoned", keystoned.data_rfst)):
    track = np.abs(data).argmax(axis=1)  # each pulse's brightest range bin
    rd_map = dsp.doppler_fft(data, axis=0)  # page 4's step 5, unchanged
    peak_db = power_to_db(np.abs(rd_map).max() ** 2 / pulse_w)
    print(f"{label:<10} bins {track[0]} to {track[-1]}; map peak {peak_db:.2f} dB over one pulse's")
```

```text
compressed bins 400 to 372; map peak 34.42 dB over one pulse's
keystoned  bins 400 to 400; map peak 59.21 dB over one pulse's
```

1024 pulses in phase would give 60.21 dB; the keystoned map falls short mostly by straddle loss,
its peak lying between bin centres ([step 7](#how-it-works-step-by-step)). This prices each
interpolation against them, off the bin grid:

```python
from radar_forge import migration
from radar_forge.pipeline import synthesise
from radar_forge.scenario import load_scenario, truth_geometry
from radar_forge.units import power_to_db

k1 = load_scenario("config/scenario_004_keystone_k1.toml")
radar, n_pulses, gate = k1.radar, k1.n_pulses_per_burst[0], k1.gates[0]
cube = synthesise(radar, truth_geometry(k1)[0], k1.rcs_m2, n_pulses, rng=None, gate=gate)
data_rfst = migration.pulse_compress(cube, radar, gate=gate)
ideal_w = migration.integrated_peak(data_rfst[:1]).power_linear * n_pulses**2
carrier_hz = radar.transmitter.carrier_frequency_hz
hz = {"carrier_frequency_hz": carrier_hz, "sample_rate_hz": radar.receiver.sample_rate_hz}
for label, data in (
    ("uncorrected", data_rfst),
    ("keystone, czt", migration.keystone(data_rfst, **hz).data_rfst),
    ("keystone, sinc", migration.keystone(data_rfst, **hz, method="sinc").data_rfst),
):
    peak = migration.integrated_peak(data)
    loss_db = power_to_db(peak.power_linear / ideal_w)
    print(f"{label:<14} loss {loss_db:6.2f} dB, peak at range bin {peak.range_bin:.2f}")
```

```text
uncorrected    loss -25.79 dB, peak at range bin 386.00
keystone, czt  loss  -0.08 dB, peak at range bin 399.94
keystone, sinc loss  -1.23 dB, peak at range bin 399.94
```

This searches K3's fold factor over −3 to 3, each peak against the brightest:

```python
from radar_forge import migration
from radar_forge.pipeline import synthesise
from radar_forge.scenario import load_scenario, truth_geometry
from radar_forge.units import power_to_db

k3 = load_scenario("config/scenario_004_keystone_k3.toml")
radar, n_pulses, gate = k3.radar, k3.n_pulses_per_burst[0], k3.gates[0]
cube = synthesise(radar, truth_geometry(k3)[0], k3.rcs_m2, n_pulses, rng=None, gate=gate)
data_rfst = migration.pulse_compress(cube, radar, gate=gate)
tx = radar.transmitter
search = migration.fold_factor_search(
    data_rfst,
    carrier_frequency_hz=tx.carrier_frequency_hz,
    sample_rate_hz=radar.receiver.sample_rate_hz,
    bandwidth_hz=tx.bandwidth_hz,
    fold_factor_max=3,
)
curve_db = power_to_db(search.integrated_peak_linear / search.integrated_peak_linear.max())
print("kappa  ", "  ".join(f"{f:+6d}" for f in search.fold_factors))
print("peak dB", "  ".join(f"{p:6.1f}" for p in curve_db))
print(f"kappa = {search.fold_factor}, Doppler {search.doppler_cycles_per_pulse:.4f} PRFs")
```

```text
kappa       -3      -2      -1      +0      +1      +2      +3
peak dB  -39.6   -38.0   -35.1   -31.0     0.0   -30.9   -37.0
kappa = 1, Doppler 1.4383 PRFs
```

## Try it in a scenario

Use [scenario 004 K1](../../config/scenario_004_keystone_k1.toml), three scans of 25 ms:

```bash
uv run python scripts/run_scenario.py config/scenario_004_keystone_k1.toml
```

On scan 0 with no noise, the `keystone` stage prints `walk_bins = 27.8777` (a line fitted through
each pulse's peak), `uncompensated_loss_db = -25.791`, `compensated_loss_db = -0.0791613` and
`residual_walk_bins = 0.053341`. Its `fine_*` and `*_crb` lines are
[page 8](08-the-data-chip.md)'s. All 11 checks pass. It writes `migration.csv` and `keystone.png`,
range against pulse, compressed and keystoned.

**Knob:** in a copy of the TOML, set `method = "none"` in `[migration]`, and run it with
`--out runs/k1_none`.

- `[rd]` prints the map's peak 16.20 dB lower, −30.489 → −46.693 dBW, and `detection_fraction`
  falls from 1 to 0: no detection within a bin of the truth on any scan. Why not 25.79 dB? The
  smeared echo is only about 2 dB above the noise in each of its few hundred cells, so the
  brightest cell is one lifted by a noise peak, 11.6 dB above the noise there.
- `[keystone]` prints `residual_walk_bins = 27.8625` and `compensated_loss_db = -25.791`.
- Five of the 11 checks fail: `detection_fraction`, `rate_error_max_mps` (no detection to
  score), `residual_walk_bins`, `compensated_loss_db` and `rate_error_crb`. Right to fail: the
  `[verify]` table expects the correction.

Run `_k2` to see each step fix one thing. With the keystone alone the Doppler spread stays,
`keystone_only_loss_db = -4.17878`; with the filter alone the walk stays,
`dechirp_only_loss_db = -25.9147`; with both, `compensated_loss_db = -0.0798454`. It prints
the acceleration search too; `_k3` prints the fold-factor search and `fold_factor = 1`.

## Things that look like bugs and aren't

**The residual walk reads 0.053 bins, not 0.** DFT interpolation treats the burst as one period
of a repeating signal. Below the carrier, $s > 1$ reads up to about 27 pulses past the last, and
there the interpolant wraps round to the first pulses. Both ends ring, from the jump where the
burst wraps round: the closing pulses, read past the burst, to 0.037 of a bin at pulse 1022, and
pulses 1 to 49 to 0.017; pulses 100 to 899 span 0.003. The stage leaves out one pulse at each end,
which does not remove it; the check allows 0.5. Reading past the burst costs about 0.054 dB of
K1's 0.08: without its closing 26 pulses the keystoned burst loses 0.025 dB.

**The fold-factor search prints −29.57 dB at $\kappa$ = 1, not a loss near 0.** It prints a
power in dBW, not a loss; only the differences between fold factors matter.

**K2's search picks −290 m/s², not the true −294.20.** The grid steps 10 m/s², and the stage
checks the choice within one step (`acceleration_tolerance_mps2`). The curve changes 0.5 dB over
the whole −400 to −200 grid, and −290 costs under 0.001 dB against the true value.

## Limits

- **One fold factor across the band.** `fold_factor_search` refuses a target whose band edges round
  to different $\kappa$ ([the table](#quantities-and-equations) gives K3's). On noise alone it also
  refuses at random, since it reads the brightest cell's Doppler: 25 of 200 noise-only K3 bursts,
  each refusal stopping the `rd` stage. `keystone`, and `[migration]` without a fold-factor search
  (`fold_factor_max = 0`, as in K1 and K2), make no such check and lose in silence. On K1's radar
  the edge is 745.75 m/s of range rate, closing or receding. Closing, the loss grows towards it,
  from 0.08 dB at K1's −680 m/s to 0.16 dB at −745 m/s and 0.23 dB at the edge, then climbs
  steeply past it: 1.3 dB at −750 m/s, 4.4 dB at −760 m/s. Richards' memo sets the case aside, in
  its footnote 7. The treatment in the literature, a half-PRF shift before the keystone (Lei et
  al., *unverified*), is not built.
- **One $\kappa$ and one acceleration for the whole map.** The keystone holds every target at
  once, but both searches keep the brightest peak, so a second target at another fold or
  acceleration is corrected with the first's.
- **Acceleration only.** `[migration]` searches no jerk; `doppler_rate_compensation` takes a
  `jerks_mps3` grid when you call it.
- **Pulsed bursts only.** A scenario with `[migration]` on an FMCW or noise burst raises
  `ValueError` when it loads; `range_doppler_product(..., migration=)` called directly on one
  ignores it. Page 4's [Limits](04-range-doppler-processing.md#limits) give an FMCW burst's walk.
- **Memory.** The chirp-z plan is cached, one at a time: 16 bytes × $M$ × ($2N + L$), $L$ the
  convolution's FFT length, 128 MiB for 1024 pulses and 2048 range frequencies. A second grid,
  another scenario or the second-order keystone, replaces it.
- **No Radon-Fourier transform over the map.** The other established route sums the cells along
  each trial walk, a search over velocity in place of the rescaling (Xu et al., *unverified*).
  `datachip`'s `"grft"` searches the phase alone, on a chip ([page 8](08-the-data-chip.md#limits)).

## References

*Unverified* marks a source not opened for this page; its clause rests on the module's docstring.

- M. A. Richards, "The keystone transformation for correcting range migration in range-Doppler
  processing," technical memo, Georgia Institute of Technology, March 2014: §4 eqs. 8 to 11 (the
  keystone), §6 eq. 16 and footnote 7 (the fold factor and its search).
- R. P. Perry, R. C. DiPietro and R. L. Fante, "SAR imaging of moving targets," *IEEE Trans.
  Aerosp. Electron. Syst.*, vol. 35, no. 1, pp. 188–200, 1999 (the keystone's origin).
- D. Zhu, Y. Li and Z. Zhu, "A keystone transform without interpolation for SAR ground
  moving-target imaging," *IEEE Geosci. Remote Sens. Lett.*, vol. 4, no. 1, pp. 18–22, 2007.
- P. Huang, G. Liao, Z. Yang, X.-G. Xia, J.-T. Ma and J. Ma, "Long-time coherent integration for
  weak maneuvering target detection and high-order motion parameter estimation based on keystone
  transform," *IEEE Trans. Signal Process.*, vol. 64, no. 15, pp. 4013–4026, 2016.
- D. Kirkland, "Imaging moving targets using the second-order keystone transform," *IET Radar,
  Sonar & Navigation*, vol. 5, no. 8, pp. 902–910, 2011.
- Z. Lei, X. Rao, P. Jin, H. Yi and J. Hu, "Two-dimensional frequency domain second-order
  keystone transform for weak target integration detection based on bistatic radar
  configuration," *Radioengineering*, vol. 32, no. 1, pp. 160–167, 2023.
- L. I. Bluestein, "A linear filtering approach to the computation of discrete Fourier
  transform," *IEEE Trans. Audio Electroacoust.*, vol. 18, no. 4, pp. 451–455, 1970.
- E. Aboutanios and B. Mulgrew, "Iterative frequency estimation by interpolation on Fourier
  coefficients," *IEEE Trans. Signal Process.*, vol. 53, no. 4, pp. 1237–1242, 2005.
- J. Xu, J. Yu, Y.-N. Peng and X.-G. Xia, "Radon-Fourier transform for radar target detection,
  I: generalized Doppler filter bank," *IEEE Trans. Aerosp. Electron. Syst.*, vol. 47, no. 2,
  pp. 1186–1202, 2011.
