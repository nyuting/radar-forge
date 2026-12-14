# 3. Waveforms and signals

To test a range FFT, a detector or a tracker against known truth, you need the samples a receiver
records: complex, in-phase and quadrature (IQ). `radar_forge.signal` makes them from
[page 2](02-geometry-and-propagation.md)'s paths.

## What this stage does

**The problem.** A plain pulse of fixed peak power cannot both carry energy and resolve targets:
echoes merge when routes differ by under [light's speed](README.md#notation) $c$ times its duration.
A 1 ms pulse blurs echoes 300 km of route apart; a 0.5 µs one separates 150 m with 1/2000 the energy.

**The idea.** Send a **linear-FM chirp**: its frequency sweeps a bandwidth $B$ in a duration $T_c$,
at the **sweep rate** $\alpha = B / T_c$. The bandwidth alone sets the resolution, the duration the
energy. Echoes merge within $c/B$ of route, the **bistatic range** $R_b = R_T + R_R$ ($2R$
monostatic, so $c/2B$ of slant range $R$). A **pulsed** radar records each short chirp's echo for
a matched filter. An **FMCW** (frequency-modulated continuous-wave) radar sends chirp after chirp
and **deramps** each echo, mixing it with the sent chirp. A **noise radar** sends unbroken noise.

```text
 f_c + B/2 |\   .    frequency against time: the sent chirp (solid) falls at alpha = B / T_c;
           | \<->.   the echo (dots), a delay tau = R_b / c later, sits alpha * tau above it,
 f_c - B/2 |  \   .  so the mixer leaves one steady tone, the beat frequency f_b = alpha * tau
           +---+-----> time; the chirp ends at T_c
```

**An example**, scenario 001's S1: $B$ = 2 MHz in $T_c$ = 1 ms, so $\alpha$ = 2×10⁹ Hz/s. A target
17.56 km away has a route of 35.12 km, a delay of 117.15 µs and a beat of 234.3 kHz; targets
merge within 149.9 m of route. Double $T_c$: the beat halves to 117.2 kHz; the resolution stays.

**The whole method.** An FMCW or pulsed generator fills a cube `(n_pulses, n_samples)`, slow time
down its rows and fast time along them; a noise radar's fills a stream (step 7). Each, per path:

1. holds the bistatic range still through each chirp (stop-and-hop), warning if that smears a peak;
2. writes the echo of its delay, $\tau = R_b / c$. FMCW: a tone at $\alpha\tau$, whose phase turns
   from chirp to chirp as $\tau$ changes. That turn is the Doppler shift, positive closing because
   the sweep runs [down](#things-that-look-like-bugs-and-arent). Pulsed: the chirp, at $\tau$
   modulo the pulse repetition interval (PRI), so an echo past one PRI **folds** to a shorter range;
3. scales it by the path's amplitude and adds it in. Thermal noise comes last, if you pass `rng`.

Next: step 6's range gate, step 7's noise stream, then [page 4](04-range-doppler-processing.md),
which reads the cube and makes the range-Doppler map.

## Quantities and equations

| Quantity | Symbol | Equation | In the code | Scenario 001 S1 |
| :-- | :-- | :-- | :-- | :-- |
| Band swept | — | $f_c \pm B/2$ | `Transmitter.carrier_frequency_hz`, `bandwidth_hz` | 9.799 to 9.801 GHz |
| Sweep rate | $\alpha$ | $\alpha = B / T_c$ | `radar.sweep_rate_hzps`, `Transmitter.sweep_rate_hzps` | 2.0000e9 Hz/s |
| Range resolution | $\Delta R$ | $\Delta R = c / 2B$ | `radar.range_resolution_m`, `Radar.range_resolution_m` | 74.9481 m |
| Range bin spacing, in bistatic range | $\Delta R_b$ | $\Delta R_b = c f_s T_c / (B N_s)$; $c / B$ when $N_s = f_s T_c$ | `dsp.range_bin_centres_m` | 149.8962 m |
| Time-bandwidth product | — | $B T_c$ | `signal.lfm_chirp` | 2000 |
| Bistatic range | $R_b$ | $R_b = R_T + R_R$, $2R$ monostatic | `TargetGeometry.bistatic_range_m` | 35121.4 m at $R$ = 17560.7 m |
| Delay | $\tau$ | $\tau = R_b / c$ | `propagation.propagation_delay_s` | 117.15 µs |
| Beat frequency | $f_b$ | $f_b = \alpha \tau = \alpha R_b / c$ | `signal.beat_frequency_hz` | 234304.7 Hz |
| Bistatic range from beat | $R_b$ | $R_b = c f_b / \alpha$ | `signal.bistatic_range_from_beat_frequency_m` | 35121.4 m |
| Samples per row | $N_s$ | $N_s = f_s / \mathrm{PRF}$, rounded; $T_c f_s$ when chirps fill the PRI | `Radar.n_samples_per_pri`; one chirp's, `n_samples_per_chirp` | 1000 |
| Period of the FMCW range axis | $R_{\mathrm{period}}$ | $R_{\mathrm{period}} = c f_s / \alpha$ | `pipeline.map_axes`, `RangeDopplerProduct.range_period_m`, `Radar.range_period_m` | 149896.2 m (74948.1 m slant) |
| Motion during one chirp | $\delta R_b$ | $\delta R_b = \lvert \dot R_b \rvert T_c$ | checked in every generator | 0.0562 m (warns above $c/4B$ = 37.4741 m) |
| Noise power per sample | $P_n$ | $P_n = N_0 f_s$ | `Receiver.noise_power_per_sample_w` | 7.9888e-15 W |

The S1 values are for scan 0, where the target recedes at 28.08 m/s: a bistatic range rate of
+56.16 m/s.

Beside the table and [the notation](README.md#notation), one symbol: $R_g$, the bistatic range
(m) where step 6's range gate, a window of each row, opens.

The deramped FMCW model, the one equation the table cannot hold:

$$ s[m, n] = \sum_p A_p \exp\left(-j 2\pi \left(f_c + \tfrac{B}{2}\right) \tau_p[m]\right) \exp\left(j 2\pi \alpha \tau_p[m] t_n\right) $$

For chirp $m$ and sample $n$ at $t_n = n / f_s$, path $p$'s **beat phase**, the second factor, makes
a tone at its beat frequency. Its **residual phase**, the first factor, changes from chirp to
chirp as the delay $\tau_p[m] = R_{b,p}[m]/c$ changes: the Doppler shift, $f_d = -\dot R_b/\lambda$.

## How it works, step by step

`propagation.line_of_sight_paths(radar, geometry, rcs_m2)` builds the generators' `paths` from a
`TargetGeometry` (page 2); `scenario.load_scenario(path).radar`, or a `radar.Radar` of your own
([page 1](01-radar-and-link-budget.md)), is their `radar`. `pipeline.synthesise(radar, geometry,
rcs_m2, n_pulses, rng=...)` builds the paths and picks the generator; `pipeline.scan_iq(scenario)`
does that for every scan of a scenario.

1. **Pick the waveform.** `radar.sweep_rate_hzps(bandwidth_hz, chirp_duration_s)` and
   `radar.range_resolution_m(bandwidth_hz)` give $\alpha$ and $\Delta R$.
2. **Map bistatic range to beat frequency, and back.** `signal.beat_frequency_hz(bistatic_range_m,
   bandwidth_hz, chirp_duration_s)` gives $f_b$ for a stationary target (Charvat, ch. 3), the
   relation MATLAB's `range2beat` computes as `2*r*slope/c` on a slant range $r = R_b/2$; its
   `slope` is $\alpha$. `bistatic_range_from_beat_frequency_m` is its inverse. Page 4's range FFT
   measures $f_b$, and this relation labels its bins with ranges: `dsp.range_bin_centres_m`.
3. **Build a chirp, when you need one.** `signal.lfm_chirp(bandwidth_hz, chirp_duration_s,
   sample_rate_hz, start_frequency_hz=..., sweep_direction="up")` returns one linear-FM chirp
   (Richards, ch. 4) of shape `(n_samples,)`, with $n_\mathrm{samples} = \mathrm{round}(T_c f_s)$,
   sampled on $[0, T_c)$, with the quadratic phase `scipy.signal.chirp` computes. By default it is
   centred on zero, starting at $-B/2$ (or $+B/2$ with `sweep_direction="down"`), like the echo;
   that default is the pulsed receiver's matched-filter reference.
   `signal.ambiguity_function(waveform, sample_rate_hz)` returns $\lvert\chi(\tau, f_d)\rvert$ and
   its two axes, with MATLAB `ambgfun`'s definition, sign and normalisation: what the chirp can
   resolve in delay and Doppler.
4. **Synthesise the FMCW cube.** `signal.fmcw_deramp_baseband(paths, radar, n_pulses, rng=...)`
   reads each route at each chirp's start (`PropagationPaths.bistatic_range_at_m`), first warning
   if that [smears a peak](#limits). Each echo is the model above: the deramp, Richards's stretch
   processing (ch. 4; Charvat, ch. 3), in closed form. MATLAB's `dechirp` instead mixes sampled
   chirps, which keeps a third phase term this form [drops](#limits). It sums the paths a chunk at
   a time, about `max_bytes` (default 256 MiB) of echoes each, at least one path. A smaller
   `max_bytes` uses less memory; the cube stays the same, bit for bit. The result is
   `(n_pulses, n_samples)`, `n_samples = radar.n_samples_per_pri`. Pass `rx_response_linear`,
   each path's complex response at each receive channel, `(n_paths, n_rx)`, and the cube gains a
   channel axis, `(n_pulses, n_samples, n_rx)`, with independent noise in each channel;
   `pulsed_baseband` takes it too.
5. **Or synthesise the pulsed cube.** `signal.pulsed_baseband(paths, radar, n_pulses, rng=...)`
   places a delayed copy of `lfm_chirp(B, T_c, f_s)` in each row of length `n_samples_per_pri`,
   at the delay **modulo the PRI**. Its carrier phase is the **true** delay's: folding changes when
   the receiver listens, not the phase the target imposed. The chirp is written in closed form at
   any delay, where MATLAB's `delayseq` interpolates between samples. An echo that runs past the
   end of its row goes on at the start of the next, because the receiver keeps listening; the last
   row's overrun is lost. The output is not compressed yet. S2's target lands 37.15 µs into a
   40 µs row, at 11.14 km of route, two PRIs short; its 10 µs pulse runs 7.15 µs into the next row.
6. **Record only a range gate (pulsed).** A range gate is a window of each row. Without one a pulsed
   receiver records the whole PRI, and at a high sample rate most of each row holds only noise.
   - **The cost.** Scenario 004 samples at 600 MHz: its 20 µs PRI is 12 000 samples, so one
     1024-pulse burst is 196.6 MB at 16 bytes a complex sample, and every step after it runs over
     12 000 range cells to find one target at 5 km of route. Its gate keeps 1024 samples, 511.6 m
     of route and 16.8 MB.
   - **Where it opens.** `pulsed_baseband(..., range_gate_start_m=, n_gate_samples=)` opens the
     gate on the sample nearest the delay of $R_g$, $\mathrm{round}(R_g f_s/c)$
     (`signal.range_gate_first_sample`): for 004's 4800 m, sample 9607 counting from 0, 4800.18 m.
   - **What it keeps.** Those columns of the whole cube, `(n_pulses, n_gate_samples)`; an echo
     outside them is not recorded.
   - **Who reads it.** `signal.RangeGate` carries a burst's `[[burst]] range_gate_start_m` and
     `n_gate_samples` to everything that reads the cube: compression (`migration.pulse_compress`)
     and the range axis (`dsp.delay_bin_centres_m`) need the same gate.
7. **Or synthesise a noise radar's stream.** Scenario 005's noise radar sends white Gaussian
   noise and listens while it sends, so an echo runs on across any row.
   - **Its words.** The **code** is the noise the radar draws to send, which it keeps. The receiver
     correlates what it hears with the code, as noise radars do (Kulpa, ch. 3), one **correlation
     batch** at a time: `chirp_duration_s` of stream, `n_samples_per_chirp` samples. A batch plays
     a pulse's part, and `n_pulses` counts them.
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
     carries the distorted code while the receiver holds the clean one. Scenario 005's
     distorted-transmitter variant passes `cubic_amplifier` with `a3=-0.07`. Its AM/AM form, output
     amplitude against input, is MATLAB `comm.MemorylessNonlinearity`'s "Cubic polynomial": the
     first and third powers of Anttila et al.'s amplifier model, with no memory of past samples. It
     compresses the code's larger samples and turns down the largest ([Limits](#limits)).
     `rapp_amplifier(samples, saturation_amplitude=, smoothness=)` is Rapp's solid-state
     amplifier, MATLAB's "Modified Rapp model" with no phase term: its output rises with the
     input towards `saturation_amplitude` and never passes it; a larger `smoothness` makes the
     knee sharper. Pass it with `functools.partial`, as `cubic_amplifier`.
   - **Delays.** The stream is one period of the code, so a delay wraps round it, but only past
     $c$ times the stream's duration: 30 700 km of route for 005. A path's delay is held over each
     correlation batch (stop-and-hop) and applied as a phase ramp on the sent code's spectrum, as
     `scipy.ndimage.fourier_shift` shifts an array: exact to −175 dB of the path for a periodic
     band-limited code. Its carrier phase follows the route at every sample.
   - **What reads it.** Correlation is `dsp.batched_correlation`; the leakage canceller, which
     subtracts the radar's own leaked code and near clutter before correlation, is
     [page 9](09-leakage-cancellation.md).
8. **Add noise.** Every generator calls `signal.thermal_noise(shape, noise_power_w, rng=rng)` with
   `radar.receiver.noise_power_per_sample_w`, $P_n = N_0 f_s$: the noise fills the band the
   sampler sees, $f_s$ wide, not the swept band $B$. It draws circular complex Gaussian noise with
   variance $P_n/2$ in each of the real and imaginary parts. `rng` has no default: pass `rng=None`
   for a noiseless cube, which helps when you are chasing a geometry bug; the noise stream then
   needs its code as `reference`, or it raises a `ValueError`.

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

The FFT bins are $f_s / N_s$ = 1 kHz apart, so the peak lands on the bin nearest the beat. The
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

- **Stop-and-hop.** Range is held constant during each chirp and moves only between chirps, the
  standard approximation (Richards, ch. 2). The peak stays unsmeared while a target moves much
  less than a range bin per chirp: 005's fastest path, 110.6 m/s, moves 1.5×10⁻⁴ of a bin in a
  correlation batch. Every generator warns when a path's fastest rate in the burst would move its
  route more than a quarter of a bin in one chirp, $c/4B$: this library's threshold, not
  a published one. The rate is read at both ends of the burst and where the path's Doppler turns,
  so a route that speeds up from rest is checked too.
- **No range-Doppler coupling.** A real FMCW route keeps moving through the chirp, which shifts the
  beat by the Doppler: by as many range bins as the route moves wavelengths per chirp. S1's route
  moves 0.0562 m, 1.84 wavelengths, so its beat would sit 1836 Hz lower: 1.84 bins, 275 m of
  route.
- **Constant velocity over a burst**, unless a path carries a `doppler_rate_hzps`: a line-of-sight
  path does only for a target given `acceleration_enu_mps2` (scenario 004's K2).
- **One deramp phase term left out.** Mixing leaves three phase terms, $-2\pi(f_c + B/2)\tau$,
  $2\pi\alpha\tau t$ and $-\pi\alpha\tau^2$. The model keeps the first two, its residual and beat
  phases, and drops the third (the field's residual video phase), −86.2 rad for S1. A real
  deramp's Doppler is then $f_b/f_c$ larger in size: 0.0439 Hz for S1, 1.12 % of a 3.906 Hz bin,
  so leaving the term out moves S1's peak by about a hundredth of a Doppler bin.
- **No eclipsing.** A pulsed echo that arrives while the transmitter is on is received anyway.
  At S2's 25 % duty cycle that is a quarter of all ranges.
- **No [chirp cap](01-radar-and-link-budget.md#quantities-and-equations).** A real FMCW echo must
  arrive within the chirp, $\tau < T_c$; the simulator does not model this.
- **A chirp shorter than its PRI.** With $T_c\,\mathrm{PRF} < 1$, `fmcw_deramp_baseband` writes
  only noise past `n_samples_per_chirp`, after the chirp ends, and page 4's map leaves those
  samples out, as a receiver that samples only during the sweep would.
- **Magnitude only.** The generators use $\lvert A_p \rvert$ and rebuild the phase from the delay;
  a backend adds a phase of its own only through `PropagationPaths.scattering_phase_rad`.
- **Narrowband receive channels.** `rx_response_linear` is one complex number per path and channel,
  the same across the band. That holds while a wave crosses the array in a time small against
  $1/B$: 0.765 ns against 500 ns for scenario 006's 16 elements at half a wavelength.
- **A memoryless cubic amplifier.** `cubic_amplifier` has no memory, and it does not saturate.
  With 005's $a_3$ its output peaks at $\lvert x\rvert$ = 2.18 and falls beyond, to zero at 3.78:
  the largest 0.86 % of a unit-power code's samples are sent weaker the larger they are. Use
  `rapp_amplifier` for a saturating power amplifier.
- **Three waveforms only**: linear-FM FMCW, linear-FM pulses and a continuous noise code. No
  phase codes, no non-linear FM, no stepped frequency.

## References

- M. A. Richards, *Fundamentals of Radar Signal Processing*, 2nd ed., McGraw-Hill, 2014, ch. 2
  (the stop-and-hop approximation), ch. 4 (linear frequency modulation; stretch processing, the
  FMCW deramp).
- G. L. Charvat, *Small and Short-Range Radar Systems*, CRC Press, 2014, ch. 3 (FMCW deramp and
  the beat-frequency relation).
- K. Kulpa, *Signal Processing in Noise Waveform Radar*, Artech House, 2013, ch. 3 (the noise code
  and its correlation).
- L. Anttila, D. Korpi, V. Syrjälä and M. Valkama, "Cancellation of power amplifier induced
  nonlinear self-interference in full-duplex transceivers," *Proc. Asilomar Conf. Signals, Systems
  and Computers*, pp. 1193–1198, 2013 (arXiv:1401.3129), eq. (1) (the parallel-Hammerstein
  amplifier model).
- C. Rapp, "Effects of HPA-nonlinearity on a 4-DPSK/OFDM-signal for a digital sound broadcasting
  system," *Proc. 2nd European Conf. on Satellite Communications* (ESA SP-332), pp. 179–184,
  1991 (the saturating solid-state amplifier model).
