# 3. Waveforms and signals

To test a range FFT, a detector or a tracker on targets whose truth you know, you need the samples a
receiver records from them. `radar_forge.signal` makes them, a row per chirp, from each echo's route
([page 2](02-geometry-and-propagation.md)) for [page 4](04-range-doppler-processing.md)'s map.

## What this stage does

A plain pulse cannot both carry energy and tell targets apart: echoes merge when their routes differ
by less than $c$, the speed of light (299 792 458 m/s, `constants.SPEED_OF_LIGHT_MPS`), times the
pulse's duration.
A 1 ms pulse blurs echoes 300 km of route apart; a 0.5 µs pulse separates 150 m and, at the same
peak power, carries 2000 times less energy.

So the radars here send a **linear-FM chirp**, except a **noise radar**, which sends random noise.
A chirp's frequency sweeps in a straight line across a bandwidth $B$ in a duration $T_c$, at the
**sweep rate** $\alpha = B / T_c$. The bandwidth alone sets the resolution, not the duration, which
sets the energy.
Echoes merge within $c/B$ of route, the **bistatic range** $R_b = R_T + R_R$. A monostatic route
is twice the slant range $R$, so that is $c/2B$ of slant range.

A **pulsed** radar sends short chirps with gaps and records each echo for page 4's matched filter.
An **FMCW** (frequency-modulated continuous-wave) radar sends chirp after chirp and **deramps** each
echo: it mixes the echo with the chirp being sent. The echo is the sent chirp delayed by its travel
time $\tau$, so the two differ by a constant frequency, $\alpha\tau$, and a steady tone is left.

```
 f_c + B/2 |\   .    frequency against time: the sent chirp (solid) falls at alpha = B / T_c
           | \<->.   echo (dots): the same line, a delay tau = R_b / c later
           |  \   .  at any instant the echo sits alpha * tau above the sent chirp,
 f_c - B/2 |   \   . so the mixer leaves one tone, the beat frequency f_b = alpha * tau
           +----+----> time; the chirp ends at T_c
```

Example, scenario 001's S1: $B$ = 2 MHz in $T_c$ = 1 ms, so $\alpha$ = 2×10⁹ Hz/s. A target
17.56 km away has a route of 35.12 km, a delay of 117.15 µs and a beat of 234.3 kHz; targets
merge within 149.9 m of route. Double $T_c$: the beat halves to 117.2 kHz; the resolution stays.
The sweep runs down: only a down sweep puts the beat at $+\alpha\tau$ and gives a closing target a
positive Doppler, where an up sweep gets one sign wrong
([things that look like bugs](#things-that-look-like-bugs-and-arent)).

A generator (`pipeline.synthesise` picks it) fills a cube `(n_pulses, n_samples)`, a row per chirp
(slow time) and a column per sample (fast time), from page 2's `PropagationPaths`. For each path it:

1. reads the bistatic range at each chirp's start and holds it through the chirp (stop-and-hop);
2. turns it into a delay, $\tau = R_b / c$;
3. writes the echo. FMCW: a tone at $\alpha\tau$, whose phase turns from chirp to chirp as $\tau$
   changes (the Doppler shift). Pulsed: the chirp itself, placed in its row at $\tau$ modulo the
   pulse repetition interval (PRI), so an echo later than one PRI **folds** to a shorter range,
   short by whole PRIs: scenario 001's S2 shows its target's 35.12 km of route at 11.14 km;
4. scales it by the path's amplitude and adds it in. Thermal noise comes last, if you pass `rng`.

A pulsed receiver can keep a **range gate**, a window of each row, and a noise radar returns a
stream: both are in [how it works](#how-it-works-step-by-step).

## Quantities and equations

| Quantity | Symbol | Equation | In the code | Scenario 001 S1 |
| :-- | :-- | :-- | :-- | :-- |
| Band swept | — | $f_c \pm B/2$ | `Transmitter.carrier_frequency_hz`, `bandwidth_hz` | 9.799 to 9.801 GHz |
| Sweep rate | $\alpha$ | $\alpha = B / T_c$ | `radar.sweep_rate_hzps`, `Transmitter.sweep_rate_hzps` | 2.0000e9 Hz/s |
| Range resolution | $\Delta R$ | $\Delta R = c / 2B$ | `radar.range_resolution_m`, `Radar.range_resolution_m` | 74.9481 m |
| The same, in bistatic range | $\Delta R_b$ | $\Delta R_b = c / B$ | the bin spacing of `dsp.range_bin_centres_m` | 149.8962 m |
| Time-bandwidth product | — | $B T_c$ | `signal.lfm_chirp` | 2000 |
| Bistatic range | $R_b$ | $R_b = R_T + R_R$, $2R$ monostatic | `TargetGeometry.bistatic_range_m` | 35121.4 m at $R$ = 17560.7 m |
| Delay | $\tau$ | $\tau = R_b / c$ | `propagation.propagation_delay_s` | 117.15 µs |
| Beat frequency | $f_b$ | $f_b = \alpha \tau = \alpha R_b / c$ | `signal.beat_frequency_hz` | 234304.7 Hz |
| Bistatic range from beat | $R_b$ | $R_b = c f_b / \alpha$ | `signal.bistatic_range_from_beat_frequency_m` | 35121.4 m |
| Samples per chirp | $N_s$ | $N_s = T_c f_s$ | `Radar.n_samples_per_chirp`, `Radar.n_samples_per_pri` | 1000 |
| Period of the FMCW range axis | $R_{\mathrm{period}}$ | $R_{\mathrm{period}} = c f_s / \alpha$ | `pipeline.map_axes`, `RangeDopplerProduct.range_period_m`, `Radar.range_period_m` | 149896.2 m (74948.1 m slant) |
| Motion during one chirp | $\delta R_b$ | $\delta R_b = \lvert \dot R_b \rvert T_c$ | checked in every generator | 0.0562 m (warns above $\Delta R_b/4$ = 37.4741 m) |
| Noise density | $N_0$ | $N_0 = k T_0 F$ | `Receiver.noise_density_w_per_hz` | 7.9888e-21 W/Hz |
| Noise power per sample | $P_n$ | $P_n = N_0 f_s$ | `Receiver.noise_power_per_sample_w` | 7.9888e-15 W |

The S1 values are for scan 0, where the target is at 17560.7 m and opening at 28.08 m/s: a
bistatic range of 35121.4 m and a rate of +56.16 m/s.

Symbols used only on this page, beside [the notation](README.md#notation): $\Delta R$, range
resolution (m), and $\Delta R_b$ the same in bistatic range (m); $N_s$, fast-time samples per
chirp; $\delta R_b$, route change during one chirp (m); $N_0$, noise power spectral density
(W/Hz); $P_n$, noise power in one complex sample (W); $R_g$, where a range gate opens, in
bistatic range (m).

The four equations that matter most:

$$ \Delta R = \frac{c}{2B} $$

Two targets closer than this in slant range fall in one range bin, $c/B$ wide on the map's
bistatic axis. Only the bandwidth sets it.

$$ f_b = \alpha \tau = \frac{\alpha R_b}{c} $$

Deramping turns route length into a frequency. The range FFT on page 4 measures $f_b$, and
`bistatic_range_from_beat_frequency_m` turns it back into metres of route.

$$ s[m, n] = \sum_p A_p \exp\left(-j 2\pi \left(f_c + \tfrac{B}{2}\right) \tau_p[m]\right) \exp\left(j 2\pi \alpha \tau_p[m] t_n\right) $$

The deramped FMCW model. For chirp $m$ and sample $n$ at $t_n = n / f_s$, each path $p$ gives a
tone at its beat frequency (second factor) with a phase that changes from chirp to chirp as the
delay $\tau_p[m] = R_{b,p}[m] / c$ changes (first factor). Across chirps, that phase change is the
Doppler shift, $f_d = -\dot R_b / \lambda$: positive for a closing target.

$$ P_n = N_0 f_s = k T_0 F f_s $$

The noise in one sample fills the band the sampler sees, $f_s$ wide, not the swept band $B$.

## How it works, step by step

`propagation.line_of_sight_paths(radar, geometry, rcs_m2)` builds the generators' `paths` from a
`TargetGeometry` (page 2); `scenario.load_scenario(path).radar`, or a `radar.Radar` of your own
([page 1](01-radar-and-link-budget.md)), is their `radar`. `pipeline.synthesise(radar, geometry,
rcs_m2, n_pulses, rng=...)` builds the paths and picks the generator; `pipeline.scan_iq(scenario)`
does that for every scan of a scenario.

1. **Pick the waveform.** `radar.sweep_rate_hzps(bandwidth_hz, chirp_duration_s)` and
   `radar.range_resolution_m(bandwidth_hz)` give $\alpha$ and $\Delta R$. `Transmitter` and
   `Radar` expose both as properties.
2. **Map bistatic range to beat frequency, and back.** `signal.beat_frequency_hz(bistatic_range_m,
   bandwidth_hz, chirp_duration_s)` gives $f_b$ for a stationary target.
   `bistatic_range_from_beat_frequency_m` is its inverse; it is how an FFT bin becomes a range.
3. **Build a chirp, when you need one.** `signal.lfm_chirp(bandwidth_hz, chirp_duration_s,
   sample_rate_hz, start_frequency_hz=..., sweep_direction="up")` returns one chirp of shape
   `(n_samples,)`, with $n_\mathrm{samples} = \mathrm{round}(T_c f_s)$, sampled on $[0, T_c)$. By
   default it is centred on zero, starting at $-B/2$ (or $+B/2$ with `sweep_direction="down"`),
   like the echo; that default is the pulsed receiver's matched-filter reference.
   `signal.ambiguity_function(waveform, sample_rate_hz)` returns $\lvert\chi(\tau, f_d)\rvert$
   and its two axes: what the chirp can resolve in delay and Doppler.
4. **Synthesise the FMCW cube.** `signal.fmcw_deramp_baseband(paths, radar, n_pulses, rng=...)`
   holds each path's bistatic range fixed during a chirp and moves it by
   $\dot R_b\, T_{\mathrm{PRI}}$ between chirps (`PropagationPaths.bistatic_range_at_m`). It
   computes the delay, `(n_pulses, n_paths)`, broadcasts it against fast time `(n_samples,)` for
   the residual and beat phases, and sums the paths a chunk at a time (`max_bytes`), so memory
   does not grow with the path count. The result is `(n_pulses, n_samples)`, `n_samples =
   radar.n_samples_per_pri`. First it warns if a path breaks the stop-and-hop bound
   ([limits](#limits)). Pass `rx_response_linear`, each path's complex response at each receive
   channel, `(n_paths, n_rx)`, and the cube gains a channel axis, `(n_pulses, n_samples, n_rx)`,
   with independent noise in each channel; `pulsed_baseband` takes it too.
5. **Or synthesise the pulsed cube.** `signal.pulsed_baseband(paths, radar, n_pulses, rng=...)`
   places a delayed copy of `lfm_chirp(B, T_c, f_s)` in each row of length `n_samples_per_pri`,
   at the delay **modulo the PRI**, which folds distant targets, with the carrier phase of the
   **true** delay: folding changes when the receiver listens, not the phase the target imposed.
   An echo that runs past the end of its row goes on at the start of the next, because
   the receiver keeps listening; the last row's overrun is lost. The output is not compressed yet.
   S2's target, 117.15 µs away, lands 37.15 µs into a 40 µs row, at 11.14 km of route instead of
   35.12 km, and its 10 µs pulse runs 7.15 µs into the next row.
6. **Record only a range gate (pulsed).** Without a gate a pulsed receiver records the whole PRI,
   and at a high sample rate most of each row holds only noise.
   - **The cost.** Scenario 004 samples at 600 MHz: its 20 µs PRI is 12 000 samples, so one
     1024-pulse burst is 196.6 MB at 16 bytes a complex sample, and every step after it runs over
     12 000 range cells to find one target at 5 km of route. Its gate keeps 1024 samples, 511.6 m
     of route and 16.8 MB.
   - **Where it opens.** `pulsed_baseband(..., range_gate_start_m=, n_gate_samples=)` opens the
     gate on the sample nearest the delay of $R_g$, $\mathrm{round}(R_g f_s/c)$
     (`signal.range_gate_first_sample`): for 004's 4800 m, sample 9607 counting from 0, 4800.18 m.
   - **What it keeps.** Those columns of the whole cube; an echo outside them is not recorded.
   - **Who reads it.** `signal.RangeGate` carries a burst's `[[burst]] range_gate_start_m` and
     `n_gate_samples` to everything that reads the cube: compression (`migration.pulse_compress`)
     and the range axis (`dsp.delay_bin_centres_m`) need the same gate.
7. **Or synthesise a noise radar's stream.** A noise radar (scenario 005) sends white Gaussian
   noise without a break and listens while it sends, so an echo runs on across any row.
   - **Its words.** The **code** is the noise the radar draws to send, which it keeps. The receiver
     correlates what it hears with the code one **correlation batch** at a time:
     `chirp_duration_s` of stream, `n_samples_per_chirp` samples, which plays a pulse's part
     (`n_pulses` counts them).
   - **The call.** `signal.stream_baseband(paths, radar, n_pulses, rng=...)` needs a `radar` whose
     `Transmitter.waveform` is `"noise"` (`waveform = "noise"` in a `[[burst]]` table; any other
     raises a `ValueError`) and `rng`, here as everywhere, a `numpy.random.Generator`, such as
     `np.random.default_rng(seed)`. It returns `(surveillance, reference)`, each
     `(n_pulses * n_samples_per_chirp,)`: the stream heard, with noise from `rng`, and the code,
     drawn by `signal.noise_waveform` unless you pass `reference`.
     `pipeline.synthesise` cuts the stream into rows, a correlation batch each.
   - **Why noise.** Away from its peak the code's correlation is a flat floor, as many decibels
     under the peak as 10 log10 of the stream's samples, at every delay and Doppler: 59.13 dB for
     005's 819 200 samples.
   - **The amplifier.** `amplifier`, a function, distorts the code before it is sent, so every echo
     carries the distorted code while the receiver holds the clean one. 005's distorted-transmitter
     variant passes `cubic_amplifier` with `a3=-0.07`, which compresses the code's peaks.
   - **Delays.** The stream is one period of the code, so a delay wraps round it, but only past
     $c$ times the stream's duration: 30 700 km of route for 005. A path's delay is held over each
     correlation batch (stop-and-hop) and applied as a phase ramp on the sent code's spectrum
     ([limits](#limits) for a fast path). Its carrier phase follows the route at every sample.
   - **What reads it.** Correlation is `dsp.batched_correlation`; the leakage canceller, which
     subtracts the radar's own leaked code before correlation, is in `clutter.py`'s docstring.
8. **Add noise.** Every generator calls `signal.thermal_noise(shape, noise_power_w, rng=rng)` with
   `radar.receiver.noise_power_per_sample_w`. It draws complex Gaussian noise with variance
   $P_n/2$ in each of the real and imaginary parts. `rng` has no default: pass `rng=None` for a
   noiseless cube, which helps when you are chasing a geometry bug; the noise stream then needs its
   code as `reference`, or it raises a `ValueError`.

## Try it

This loads scenario 001 S1, builds scan 0's cube from its truth, and checks the beat frequency
against the cube itself:

```python
import numpy as np

from radar_forge import signal
from radar_forge.pipeline import map_axes
from radar_forge.propagation import line_of_sight_paths, propagation_delay_s
from radar_forge.scenario import load_scenario, truth_geometry

scenario = load_scenario("config/scenario_001_fmcw_low_prf.toml")
radar, n_pulses = scenario.radar, scenario.n_pulses_per_burst[0]
tx, rx = radar.transmitter, radar.receiver
bandwidth_hz, chirp_duration_s = tx.bandwidth_hz, tx.chirp_duration_s
truth = truth_geometry(scenario)[0]  # scan 0
paths = line_of_sight_paths(radar, truth, [target.rcs_m2 for target in scenario.targets])
rng = np.random.default_rng(scenario.seed)
cube = signal.fmcw_deramp_baseband(paths, radar, n_pulses, rng=rng)  # (n_pulses, n_samples)

bistatic_range_m = float(truth.bistatic_range_m[0])  # R_T + R_R: twice the slant range
rate_mps = float(truth.bistatic_range_rate_mps[0])  # its time derivative, positive receding
delay_s = float(propagation_delay_s(bistatic_range_m))
beat_hz = float(signal.beat_frequency_hz(bistatic_range_m, bandwidth_hz, chirp_duration_s))
back_m = float(signal.bistatic_range_from_beat_frequency_m(beat_hz, bandwidth_hz, chirp_duration_s))
spectrum = np.abs(np.fft.fft(cube, axis=1)).sum(axis=0)  # range FFT, summed over chirps
peak_hz = spectrum.argmax() * rx.sample_rate_hz / cube.shape[1]
range_axis_m, _ = map_axes(radar, n_pulses)
motion_m = abs(rate_mps) * chirp_duration_s
bin_m = range_axis_m[1]

print(f"cube {cube.shape}, sweep rate {tx.sweep_rate_hzps:.4e} Hz/s")
print(f"range resolution {radar.range_resolution_m:.4f} m, bistatic range bin {bin_m:.4f} m")
print(f"bistatic range {bistatic_range_m:.1f} m (slant {truth.range_tx_m[0]:.1f} m)")
print(f"rate {rate_mps:+.2f} m/s, Doppler {paths.doppler_hz[0]:+.1f} Hz")
print(f"delay {delay_s * 1e6:.2f} us, beat {beat_hz:.1f} Hz, back to {back_m:.1f} m")
print(f"FFT peak of the cube {peak_hz:.1f} Hz")
print(f"map span {range_axis_m.size * bin_m:.1f} m")
print(f"range_period_m {radar.range_period_m:.1f} m")
print(f"motion in one chirp {motion_m:.4f} m, warning above {bin_m / 4:.4f} m")
print(f"noise per sample {rx.noise_power_per_sample_w:.4e} W")
```

The FFT bins are $f_s / N_s$ = 1 kHz apart, so the peak lands on the bin nearest 234.3 kHz. The
target recedes, so its rate is positive and its Doppler negative:

```text
cube (256, 1000), sweep rate 2.0000e+09 Hz/s
range resolution 74.9481 m, bistatic range bin 149.8962 m
bistatic range 35121.4 m (slant 17560.7 m)
rate +56.16 m/s, Doppler -1835.9 Hz
delay 117.15 us, beat 234304.7 Hz, back to 35121.4 m
FFT peak of the cube 234000.0 Hz
map span 149896.2 m
range_period_m 149896.2 m
motion in one chirp 0.0562 m, warning above 37.4741 m
noise per sample 7.9888e-15 W
```

## Try it in a scenario

Read the scenario file first: [scenario 001, X-band](../../config/scenario_001_fmcw_low_prf.toml).
Run S1 through the stepper:

```bash
uv run python scripts/run_scenario.py config/scenario_001_fmcw_low_prf.toml --scans 3
```

It prints each stage's quantities and wall time, checks them against the TOML's `[verify]`
table, and writes `runs/scenario_001_fmcw_low_prf/`: `truth.csv`, `rd_00000.png` to
`rd_00002.png` and `detections.csv`. The figures and CSVs show slant range and radial velocity,
half the bistatic values; everything printed is bistatic.

**The knob: `sample_rate_hz` in the `[[burst]]` table.** In an FMCW radar the sample rate, not the
PRF, sets how far the map reaches, because the highest beat frequency the receiver can tell apart
is set by $f_s$. Copy the TOML into `config/` (its `trajectory_path` is relative to the file),
change `sample_rate_hz = 1.0e6` to `2.0e5`, and run the copy with `--out runs/s1_slow`.

What changes:

- The range axis of `rd_00000.png` shrinks from 0–75 km to 0–15 km: $R_{\mathrm{period}}$ goes from
  149896.2 m to 29979.2 m of bistatic range. `[geometry]` prints
  `range_period_m = 29979.2`, the span.
- The target's beat, 234.3 kHz, is now above $f_s$ = 200 kHz, so it wraps. `[rd]` prints
  `rd_peak_range_index = 34` instead of 234, and in `rd_00000.png` and `detections.csv` the
  target sits near 2.57 km instead of 17.56 km: 35121.4 − 29979.2 = 5142.2 m of route, 2571.1 m
  of slant range. `truth.csv` is unchanged.
- `noise_power_per_sample_dbw` falls by 6.99 dB, from −140.975 to −147.965 dBW (7.9888e-15 W to
  1.5978e-15 W), yet `predicted_snr_db` stays 52.0115 and every check passes: each chirp holds a
  fifth of the samples, each with a fifth of the noise. The range resolution stays 74.9481 m: it
  depends on $B$ only.

Want to go further? The "differentiable simulation" direction in
[AI for radar](../interns/ai-for-radar.md#directions) builds a PyTorch copy of this FMCW IQ
model, checked against `fmcw_deramp_baseband`.

## Things that look like bugs and aren't

**The FMCW sweep runs downwards.** The beat and the carrier phase both come from $\tau$, so their
signs are locked. With an up sweep, the mix that puts the beat positive makes the phase grow with
$\tau$, and a closing target shows a receding one's Doppler. It is why `lfm_chirp` takes
`sweep_direction`.

**`beat_frequency_hz` has no factor of 2.** Textbooks write $f_b = 2\alpha R / c$ for a slant
range $R$. The library passes the route length $R_b$, which is $2R$ for a monostatic radar, so the
2 is already inside it.

**The residual phase uses $f_c + B/2$, yet Doppler converts with $\lambda = c/f_c$.**
The residual phase is the echo's phase at the chirp's first sample, where the down sweep sends
$f_c + B/2$. A range bin's phase follows the beat tone half a chirp in, by when the beat has added
$2\pi\alpha\tau\,T_c/2 = \pi B\tau$; so the phase from chirp to chirp advances at
$f_c + B/2 - B/2 = f_c$, the mid-sweep frequency.

**S1 samples at 1 MHz, half its 2 MHz bandwidth, and nothing aliases.** After the deramp, the
receiver samples the beat tone, not the chirp. The beat is at most a few hundred kilohertz for
S1's ranges. A pulsed receiver records the chirp itself, so `Radar` rejects a pulsed radar with
$f_s < B$.

## Limits

- **Stop-and-hop.** Range is held constant during each chirp and moves only between chirps. The
  peak stays unsmeared while a target moves much less than a range bin per chirp; every generator
  warns when a path's rate at the burst's start would move its route more than a quarter of a
  bin in one chirp, $\Delta R_b / 4$; a route that speeds up later in the burst is not checked.
- **No range-Doppler coupling.** A real FMCW route keeps moving through the chirp, which shifts the
  beat by the Doppler: by as many range bins as the route moves wavelengths per chirp. S1's route
  moves 0.0562 m, 1.84 wavelengths, so its beat would sit 1836 Hz lower: 1.84 bins, 275 m of
  route.
- **Constant velocity over a burst**, unless a path carries a `doppler_rate_hzps`: a line-of-sight
  path does only for a target given `acceleration_enu_mps2` (scenario 004's K2).
- **One deramp phase term left out.** Mixing leaves three phase terms, $-2\pi(f_c + B/2)\tau$,
  $2\pi\alpha\tau t$ and $-\pi\alpha\tau^2$. The model keeps the first two, step 4's residual and
  beat phases, and drops the third (the field's residual video phase). A real deramp's Doppler is
  then $f_b/f_c$ larger in size: 0.0439 Hz, 1.12 % of a 3.906 Hz bin, for S1.
- **A fast noise-radar path.** A path's change of delay through a burst is a Taylor series in the
  sent code's derivatives, accurate to 1e-10 of the path's amplitude until the delay walks about
  9.5 samples: an error of 1.5e-6 at 16 samples, and an `OverflowError` from 27.5. No shipped
  scenario comes near; the largest walk is 0.3 sample.
- **No eclipsing.** A pulsed echo that arrives while the transmitter is on is received anyway.
  At S2's 25 % duty cycle that is a quarter of all ranges.
- **No sawtooth delay limit.** A real FMCW echo must arrive within the chirp, $\tau < T_c$; the
  simulator does not model this.
- **Magnitude only.** The generators use $\lvert A_p \rvert$ and rebuild the phase from the delay;
  a backend adds a phase of its own only through `PropagationPaths.scattering_phase_rad`.
- **Three waveforms only**: linear-FM FMCW, linear-FM pulses and a continuous noise code. No
  phase codes, no non-linear FM, no stepped frequency.

## References

- M. A. Richards, *Fundamentals of Radar Signal Processing*, 2nd ed., McGraw-Hill, 2014, §2.6.2
  (the stop-and-hop approximation), §4.6.1 (linear frequency modulation), §4.6.5 (stretch
  processing: the FMCW deramp).
- A. Harrison, *Introduction to Radar Using Python and MATLAB*, Artech House, 2020, ch. 8 (pulse
  compression and linear FM).
- G. L. Charvat, *Small and Short-Range Radar Systems*, CRC Press, 2014, ch. 3, "Mathematics of
  FMCW Radar" (FMCW deramp and the beat-frequency relation).
- K. Kulpa, *Signal Processing in Noise Waveform Radar*, Artech House, 2013, ch. 3 (the noise code
  and its correlation).
- N. J. Willis, *Bistatic Radar*, 2nd ed., SciTech, 2005, ch. 3 (the range-sum ellipse), §6.1
  (target Doppler).
