# 10. The receive array: one echo, sixteen phases

Two aircraft on parallel approaches, side by side, share a range-Doppler cell. One channel
measures delay and Doppler, not direction, so it gives one detection and no way to say where
either is; a line of channels tells them apart. In [the chain](README.md#the-chain)'s step 3,
`radar_forge.array` steers each echo onto the channels.

## What this stage does

**The idea.** A far echo reaches the line's element nearest the source first, and a shorter path
is a larger carrier phase ([page 2](02-geometry-and-propagation.md)), so that element leads. The
phase steps evenly along the line, set by the **direction cosine** $u = \cos\mathrm{el}\,\sin\phi$:
el the elevation, $\phi$ the azimuth from **boresight**, where the array faces, positive to its
right. Weights that undo the steps add the channels in phase: a **beam**.

**An example**, scenario 006's F2 at scan 0: 16 channels half a wavelength apart, facing azimuth
235.795°. Aircraft A is at azimuth 232.357° and elevation 4.625°; aircraft B, at A's range and
rate by construction, sits 0.0625 to its right in $u$: −0.0598 + 0.0625 = +0.0027.

```text
    A, u = -0.0598           B, u = +0.0027        y: boresight, azimuth 235.795
          \                       |                ^
 element   0       1       2   ...  15             +--> x: right, looking out
           o-------o-------o-- ... --o             d = 15.30 mm
 A's phase +80.70  +69.94  +59.18    -80.70 deg    10.76 deg less each element
```

A beam pointed at A passes B at −3.91 dB: half a **Rayleigh width**, the distance in $u$ from a
beam's peak to its first null (0.125 here), is too close to split. The detector's beam averages
the 16 channels: an echo on boresight keeps its amplitude while the noise power falls 16 times
(12.04 dB); A, 3.4° off, comes through 3.54 dB down.

**The whole method.** Rotate each echo's direction into the **array frame**; its **steering
vector**, a phase per element, larger nearer the source, carries it into each channel. The channels'
mean, the boresight beam, goes to detection ([page 5](05-detection.md)). Sharing one range-Doppler
response, the echoes are **coherent**: the **covariance** of the **snapshots**, each 16 channel
values from one cell, has rank one. **Spatial smoothing** over shifted subarrays restores rank two;
**forward-backward averaging**, the array read backwards, does too unless the echoes' relative phase
is 0° or 180°. **Conventional** or **MVDR** (minimum-variance distortionless response) weights form
a beam from the channels or the covariance. Page 11 (to come) estimates directions.

## Quantities and equations

Symbols used only on this page, beside [the notation](README.md#notation). Vectors and matrices
are bold; $^H$ is the conjugate transpose and $^*$ the conjugate.

- $n_{rx}$ receive channels, one per element, $n$ an element from 0; $d$ their spacing.
- $p_n$ element $n$'s position in the array frame and $x_n$ its x coordinate.
- $\hat u$ the unit vector towards the source in the array frame, its components in x, y, z order,
  and $u$ its x component.
- $\phi$ the azimuth from boresight: in the array frame, from y towards x; with the boresight
  level, the [glossary](README.md#notation)'s azimuth less the boresight's. $\mathrm{el}$ the
  elevation in the array frame, the site's when the boresight is level.
- $\mathbf a$ a steering vector, $\mathbf w$ weights; $\mathbf x_m$ a **snapshot**: the
  $n_{rx}$ channels' values in one map cell, $M$ of them.
- $\mathbf R$ a covariance; a plain $R$ stays the notation's slant range.
- $L$ elements a subarray and $K$ subarrays.
- $J$ the exchange matrix, ones on the anti-diagonal; $P_n$ the noise per sample, per channel
  ([page 3](03-waveforms-and-signals.md)).

| Quantity | Symbol | Equation | In the code | Scenario 006, F2, scan 0 |
| :-- | :-- | :-- | :-- | :-- |
| Element position along x | $x_n$ | $(n - (n_{rx}-1)/2)\,d$ | `ArrayGeometry.element_positions_m[:, 0]` | $d$ = 15.2955 mm; ±114.72 mm at the ends |
| Direction, array frame | $\hat u$ | $[\sin\phi\cos\mathrm{el},\ \cos\phi\cos\mathrm{el},\ \sin\mathrm{el}]$ | `coordinates.directions_unit`, `enu_to_array_frame` | A: [$u$, 0.9949, 0.0806] |
| Direction cosine | $u$ | $\hat u_x = \sin\phi\cos\mathrm{el}$ | `direction_cosine` | A −0.05978, B +0.00272 |
| Steering vector | $\mathbf a$ | $a_n = e^{+j2\pi p_n\cdot\hat u/\lambda}$, on a line $e^{+j2\pi x_n u/\lambda}$; $\lVert\mathbf a\rVert^2 = n_{rx}$ | `steering_vectors` | A: +80.70° at element 0, −10.76° a step |
| Rayleigh width, in $u$ (no unit) | — | $\lambda/(n_{rx} d)$ | `rayleigh_width` | 0.125; a 12-element subarray's 0.1667 |
| Conventional weights | $\mathbf w$ | $\mathbf a/(\mathbf a^H\mathbf a)$ | `conventional_weights` | $\mathbf a/16$ |
| A beam's power from $\Delta u$ off its look | — | $\left(\dfrac{\sin(n_{rx}\pi d\,\Delta u/\lambda)}{n_{rx}\sin(\pi d\,\Delta u/\lambda)}\right)^2$ | `apply_weights` of the beam on $\mathbf a$ | −3.91 dB at half a Rayleigh width; 0 at each whole one |
| Noise through a conventional beam | — | $P_n/n_{rx}$, a gain of $n_{rx}$ | `beam_power` | SNR 42.01 dB a channel, 54.05 dB in a beam on its look |
| MVDR weights | $\mathbf w$ | $\mathbf R^{-1}\mathbf a/(\mathbf a^H\mathbf R^{-1}\mathbf a)$ | `mvdr_weights` | — |
| Beam output; its power | $y$ | $\mathbf w^H\mathbf x$; $\mathbf w^H\mathbf R\mathbf w$ | `apply_weights`; `beam_power` | — |
| Sample covariance | $\hat{\mathbf R}$ | $\frac1M\sum_m \mathbf x_m\mathbf x_m^H$ | `sample_covariance` | the `doa` stage's 5 × 5 cells: $M$ = 25 |
| Spatial smoothing | — | $\frac1K\sum_{k=0}^{K-1}\mathbf R[k{:}k{+}L,\ k{:}k{+}L]$, $K = n_{rx}-L+1$ | `spatial_smoothing` | $L$ = 12, $K$ = 5 |
| Forward-backward average | — | $\tfrac12(\mathbf R + J\mathbf R^*J)$ | `forward_backward_average` | — |

An element at $p_n$ is nearer a far source by $p_n\cdot\hat u$, so its route is that much shorter,
and with [page 2](02-geometry-and-propagation.md)'s carrier phase $-2\pi R_b/\lambda$ its echo
leads by $2\pi p_n\cdot\hat u/\lambda$, the steering vector's phase.

In one cell both echoes ride the same range and Doppler response $g_m$, so a noiseless snapshot is
one vector scaled, and the covariance has rank one however many cells it averages ($s_A$, $s_B$
each echo's complex amplitude):

$$ \mathbf x_m = g_m\,(s_A\mathbf a_A + s_B\mathbf a_B), \qquad \hat{\mathbf R} = \overline{\lvert g\rvert^2}\,\mathbf v\mathbf v^H,\quad \mathbf v = s_A\mathbf a_A + s_B\mathbf a_B $$

## How it works, step by step

Each step names its function, in `array` unless it says otherwise.

1. **The array.** `uniform_linear_array(n_rx, spacing_wavelengths, wavelength_m, *,
   boresight_azimuth_deg=0, boresight_elevation_deg=0)` returns an `ArrayGeometry`:
   `element_positions_m`, `(n_rx, 3)` in the array frame, and the boresight's azimuth and
   elevation, in degrees. The elements lie along x, centred on the origin, the **phase centre**,
   so the steering vector is conjugate centro-symmetric, $J\mathbf a^* = \mathbf a$, which step 9
   needs. Steering takes any positions; `rayleigh_width`, from the mean spacing along x, and
   `doa`'s estimators read only x. `uniform_linear_array` refuses $n_{rx} < 1$ or a spacing or
   wavelength not finite and above 0; `rayleigh_width` and `[receive_array]` (`Scenario.array`'s
   source) refuse a single element, and `rayleigh_width` elements all at one x; `ArrayGeometry`
   refuses positions not finite and `(n_rx, 3)`, or a boresight angle not finite.
2. **Into the array frame.** `enu_to_array_frame(geometry, directions_enu)` rotates vectors
   `(n, 3)` from the receive site's ENU frame. Its axes, right-handed: x horizontal and to the
   right looking out, y the boresight, z = x × y, up when the boresight is level.
   `coordinates.directions_unit(azimuth_rad, elevation_rad)` makes the unit vectors, `(..., 3)`,
   from angles in radians: a compass azimuth gives one in ENU, $\phi$ one in the array frame.
3. **Direction cosine.** `direction_cosine(geometry, aoa_rad)` takes `(n, 2)` azimuth and elevation,
   rad, as `TargetGeometry.aoa_rad` holds them, and returns $u = \cos\mathrm{el}\,\sin\phi$, `(n,)`.
   A line along x sees only $u$: every direction on a cone about the x axis gives the same phases.
   The cone's angle, $\arcsin u$, equals $\phi$ only when the echo arrives level
   ([they differ](#things-that-look-like-bugs-and-arent)). `offset_direction_cosine(geometry,
   aoa_rad, offset)` moves $u$ by `offset`, a direction cosine, and keeps the array-frame
   elevation. It returns `(n, 2)` azimuth and elevation, rad, as `coordinates` takes them: the
   azimuth folded into $[0, 2\pi)$, the elevation by $\mathrm{atan2}$. Scenario 006 builds
   aircraft B with it, `separation_rayleigh` Rayleigh widths to A's right. A non-finite angle or
   offset, a direction behind the face (array-frame y < 0) or a move out of the visible region,
   $u^2 + \hat u_z^2 > 1$, raises `ValueError`; both tests allow $10^{-12}$ of round-off, so a
   direction in the face is taken.
4. **Steering vectors.** `steering_vectors(geometry, directions, wavelength_m)` returns
   $\mathbf a$, `(n_rx, n_directions)`, for unit vectors `(n_directions, 3)` in the array frame.
   It is unnormalised, and broadside every element in the face (y = 0) is 1. This is Van Trees' array manifold
   vector, *unverified*. `test_array.py` checks it against each element's own path to a far
   target.
5. **Into the channels.** `pipeline.synthesise(..., array=)` turns each path's `aoa_rad` into a
   steering vector, `(n_paths, n_rx)`, and hands it to `signal.fmcw_deramp_baseband` as
   `rx_response_linear`. Each channel's echo is the path's times its steering vector's entry,
   and each channel gets its own noise, $P_n$ a sample. The cube becomes `(n_pulses, n_samples,
   n_rx)`, channels last. One number for the whole band is the narrowband model
   ([Limits](#limits)).
6. **The beam the detector sees.** `pipeline.range_doppler_product` forms each channel's map,
   `channels`, `(n_doppler_bins, n_range_bins, n_rx)`, and its `rd_map` is the boresight beam:
   `apply_weights(conventional_weights(ones), channels)`. CFAR runs on it alone
   ([Limits](#limits)).
7. **Weights.** The two weight functions take steering vectors column by column and return
   weights; only `apply_weights` applies them, so one set serves a cube and a covariance.
   - `conventional_weights(steering)` is distortionless, $\mathbf w^H\mathbf a = 1$: Van Trees'
     conventional (Bartlett) beamformer, *unverified*.
   - `mvdr_weights(covariance, steering, *, diagonal_loading_w=0.0)`: the least output power
     $\mathbf w^H\mathbf R\mathbf w$ of the loaded $\mathbf R$ with $\mathbf w^H\mathbf a = 1$
     (Capon, eqs. 18 to 20, *unverified*). It nulls a strong interferer ([Try it](#try-it)). `diagonal_loading_w` adds
     that power, W, to $\mathbf R$'s diagonal before solving: Carlson's loading, *unverified* and
     not cited by the module. Load it when you train on fewer cells than channels
     ([Limits](#limits)).
   - `apply_weights(weights, cube, *, axis=-1)` forms $y = \mathbf w^H\mathbf x$ along the channel
     axis: weights `(n_rx,)` remove it, `(n_rx, n_beams)` put a beam axis last.
     `beam_power(weights, covariance)` is $\mathbf w^H\mathbf R\mathbf w$, W.
8. **Covariance.** `sample_covariance(snapshots)` takes `(M, n_rx)` and returns $\hat{\mathbf R}$,
   no mean removed: entry $(i, j)$ is the mean of channel $i$ times channel $j$ conjugated. Fewer
   snapshots than channels leave it singular.
9. **Smoothing a coherent pair.** A coherent pair's covariance has rank one, and every estimator
   that splits a covariance into a signal part and a noise part needs rank $D$ for $D$ echoes.
   - `spatial_smoothing(covariance, n_subarray_elements)` averages the $K$ blocks of $L$
     neighbouring elements, assumed equally spaced and not checked. Each subarray sees the pair at
     its own relative phase, so $K$ of them restore up to rank $K$. The result belongs to
     `subarray(geometry, L)`, the first $L$ elements moved onto their own phase centre, with a
     wider Rayleigh width. Shan, Wax and Kailath (*unverified*). Both raise `ValueError` for $L$
     outside $[1, n_{rx}]$.
   - `forward_backward_average(covariance, geometry)` averages $\mathbf R$ with the backward
     array's, which sees each echo conjugated. It decorrelates the pair unless their relative
     phase at the phase centre is 0 or 180°. It needs an array symmetric about the origin and
     raises `ValueError` on another, [even a shifted line](#things-that-look-like-bugs-and-arent).
     After smoothing, pass the `subarray`. Pillai and Kwon (*unverified*) apply both in turn:
     `doa`'s `"fbss"` covariance.

## Try it

This builds F2's array and steers it at scan 0's aircraft:

```python
import numpy as np

from radar_forge import array
from radar_forge.coordinates import directions_unit
from radar_forge.scenario import load_scenario, truth_geometry
from radar_forge.units import power_to_db

f2 = load_scenario("config/scenario_006_parallel_subrayleigh.toml")
ula, wavelength_m = f2.array, f2.radar.wavelength_m
truth = truth_geometry(f2)[0]  # scan 0: aircraft A, then B
u = array.direction_cosine(ula, truth.aoa_rad)
print(f"Rayleigh width {array.rayleigh_width(ula, wavelength_m)}; u: A {u[0]:+.5f}, B {u[1]:+.5f}")
in_array = array.enu_to_array_frame(ula, directions_unit(*truth.aoa_rad.T))
a = array.steering_vectors(ula, in_array, wavelength_m)  # (n_rx, 2): A, B
phase_deg = np.degrees(np.angle(a[:, 0]))
print(f"A's phase: element 0 {phase_deg[0]:+.2f} deg, then {phase_deg[1] - phase_deg[0]:+.2f} each")
for label, look in (("boresight", np.ones(ula.n_rx)), ("A's", a[:, 0])):
    beam = array.conventional_weights(look)
    gain_db = power_to_db(np.abs(array.apply_weights(beam, a, axis=0)) ** 2)
    print(f"{label:<9} beam passes A at {gain_db[0]:.2f} dB, B at {gain_db[1]:.2f} dB")
```

```text
Rayleigh width 0.125; u: A -0.05978, B +0.00272
A's phase: element 0 +80.70 deg, then -10.76 each
boresight beam passes A at -3.54 dB, B at -0.01 dB
A's       beam passes A at 0.00 dB, B at -3.91 dB
```

This points both beams at boresight, with noise of 1 W a channel and an interferer 30 dB above
it at $u$ = 0.3:

```python
import numpy as np

from radar_forge import array
from radar_forge.units import power_to_db

wavelength_m = 0.030591  # scenario 006's 9.8 GHz
ula = array.uniform_linear_array(16, 0.5, wavelength_m)
u = np.array([0.0, 0.3])  # the look, then the interferer
a = array.steering_vectors(ula, np.stack([u, np.sqrt(1 - u**2), 0 * u], -1), wavelength_m)
covariance = 1e3 * np.outer(a[:, 1], a[:, 1].conj()) + np.eye(16)  # noise: 1 W a channel
conventional = array.conventional_weights(a[:, 0])
noise_db = power_to_db(array.beam_power(conventional, np.eye(16)))
print(f"noise alone through the conventional beam {noise_db:.2f} dB")
mvdr = array.mvdr_weights(covariance, a[:, 0])
for label, w in (("conventional", conventional), ("MVDR", mvdr)):
    look, leak = array.apply_weights(w, a, axis=0)  # w^H a towards the look and the interferer
    leak_db, out_db = power_to_db(abs(leak) ** 2), power_to_db(array.beam_power(w, covariance))
    print(f"{label:<12} look {abs(look):.3f}, interferer {leak_db:6.1f} dB, out {out_db:5.1f} dB")
```

```text
noise alone through the conventional beam -12.04 dB
conventional look 1.000, interferer  -17.7 dB, out  12.4 dB
MVDR         look 1.000, interferer -101.6 dB, out -12.0 dB
```

MVDR keeps its look whole and drives the interferer 101.6 dB down, so only the noise comes out;
the conventional beam lets it through a sidelobe at −17.7 dB, and 30 dB of interference becomes
12.4 dB of output.

This takes F2's pair at three relative phases of B, over 25 cells with their own range and Doppler
response, and prints each covariance's second eigenvalue over its first:

```python
import numpy as np

from radar_forge import array
from radar_forge.units import power_to_db

wavelength_m = 0.030591
ula = array.uniform_linear_array(16, 0.5, wavelength_m)
u = np.array([-0.05978, 0.00272])  # F2's aircraft A and B at scan 0
a = array.steering_vectors(ula, np.stack([u, np.sqrt(1 - u**2), 0 * u], -1), wavelength_m)
gains = np.random.default_rng(1).normal(size=(25, 2)) @ [1, 1j]  # g_m, one a cell
print("B's phase      raw       FB  smoothed     FBSS")
for phase_deg in (0, 90, 180):
    pair = a[:, 0] + np.exp(1j * np.radians(phase_deg)) * a[:, 1]
    raw = array.sample_covariance(gains[:, None] * pair)  # 25 snapshots
    smoothed = array.spatial_smoothing(raw, 12)
    fb = array.forward_backward_average(raw, ula)
    fbss = array.forward_backward_average(smoothed, array.subarray(ula, 12))  # L = 12, K = 5
    pairs = [np.linalg.eigvalsh(r)[-2:] for r in (raw, fb, smoothed, fbss)]  # the two largest
    cells = ["rank 1" if lo < 1e-12 * hi else f"{power_to_db(lo / hi):.1f} dB" for lo, hi in pairs]
    print(f"{phase_deg:>5} deg " + "".join(f"{cell:>9}" for cell in cells))
```

```text
B's phase      raw       FB  smoothed     FBSS
    0 deg    rank 1   rank 1 -26.3 dB -26.3 dB
   90 deg    rank 1  -6.6 dB -21.4 dB  -9.2 dB
  180 deg    rank 1   rank 1  -7.9 dB  -7.9 dB
```

Raw, the pair has rank one at every phase. Forward-backward averaging alone finds the second only
away from 0° and 180°. Smoothing finds it at every phase, weakly at 0°: B's phase against A's turns
$2\pi d\,\Delta u/\lambda$ = 11.25° from one subarray to the next, so five subarrays span 45°.
Both together keep a second eigenvalue at every phase; how far above the noise it must stand
depends on the estimator in `doa`.

## Try it in a scenario

Use [scenario 006 F3](../../config/scenario_006_parallel_sweep.toml), F2's pair at 20 dB a
channel, for three scans up to detection, before its `doa` stage:

```bash
uv run python scripts/run_scenario.py config/scenario_006_parallel_sweep.toml \
    --scans 3 --stop-after detect
```

`[geometry]` prints `predicted_snr_db = 20.0115`, one channel's SNR on a centred cell, and writes
`truth.csv`, a row per aircraft per scan with its `direction_cosine_x` and `azimuth_boresight_deg`.
`[rd]` finds the pair in range bin 234 of the boresight beam's map, `rd_peak_power_dbw = -64.3079`.
Its `rd_noise_floor_dbw = -100.502` is the map's median cell, and noise power's median is ln 2 of
its mean, 1.59 dB under it. The predicted mean noise is −98.93 dBW: $P_n$ times 1000 samples
times 256 chirps, over 16 channels. Against it the peak stands 34.6 dB up, 2.6 dB above one
channel's SNR plus the array gain (32.05 dB), as the two echoes add in amplitude. All 5 checks
pass.

**Knob:** in a copy of the TOML in `config/`, turn the array 30° with
`boresight_azimuth_deg = 265.795`, and run it with `--out runs/f3_turned`.

- Each channel's peak is as before, `iq_peak_power_dbw = -169.025`, but the beam turns, and B,
  rebuilt from the turned array at A's $u$ plus the same offset, moves with it. A now sits at
  $u$ = −0.549 and B at −0.487, where the boresight beam passes them at −22.2 and −30.6 dB.
- `[rd]` peaks on noise, at −88.4072 dBW in range bin 95, and `detection_fraction` falls from 1
  to 0. Two of the 5 checks fail, `detection_fraction` and `rate_error_max_mps` (no detection to
  score): right to fail, as the `[verify]` table expects the beam on the pair.

## Things that look like bugs and aren't

**`truth.csv` gives A's `azimuth_boresight_deg` at scan 0 as −3.427, not its $\phi$, −3.438.** The
column is the cone angle $\arcsin u$, all a line of elements measures. It equals $\phi$ only for a
level echo, and A arrives from above the horizon.

**For $u > 0$ the element at larger x has the larger phase, though its path is shorter.** The
carrier phase is $-2\pi R_b/\lambda$, so a shorter route is a larger phase: that element hears the
echo first, and leads.

**The aperture is $n_{rx} d$ = 0.2447 m, though the end elements are $(n_{rx} - 1)d$ = 0.2294 m
apart.** Each element counts for one spacing, one more than the span. `rayleigh_width` divides by
$n_{rx} d$ because the conventional beam's first null sits at exactly $\lambda/(n_{rx} d)$ in $u$
([the table](#quantities-and-equations)).

**`is_centro_symmetric` returns `False` for a uniform line shifted 1 cm, and
`forward_backward_average` raises `ValueError`.** It asks for symmetry about the origin, stricter
than forward-backward averaging needs; `uniform_linear_array` and `subarray` centre theirs. Each
element plus its mirror must sum to within $10^{-9}$ of the larger of the farthest coordinate and
1 m: 1 nm at 006's size.

## Limits

- **The detector sees one beam, at boresight.** No beam is steered elsewhere, so an echo far off
  boresight is lost ([the knob](#try-it-in-a-scenario)), and one a whole number of Rayleigh widths
  off it lies in a null of the beam.
- **A line along x.** `steering_vectors` and `enu_to_array_frame` take any positions;
  `direction_cosine` gives only $u$. A line cannot tell directions on one cone about its axis
  apart, in front or behind, above or below; `offset_direction_cosine` keeps its direction in
  front.
- **Narrowband.** One complex number a path serves the whole band: 0.77 ns end to end across
  006's array, against $1/B$ = 500 ns. A wider band or a longer array needs a delay per element,
  not built.
- **Ideal elements.** Every channel has `[receiver]`'s gain and noise figure in every direction,
  with no element pattern, coupling, or gain and phase errors. Scenario 010, specified and not
  built, adds the errors.
- **FMCW bursts in a scenario.** A TOML with `[receive_array]` and a pulsed or noise burst raises
  `ValueError` when it loads, and `synthesise` refuses an array on a noise burst. Called
  directly, the pulsed chain keeps the channels: `signal.pulsed_baseband` takes
  `rx_response_linear`, and `range_doppler_product` returns `channels` for a pulsed cube.
- **MVDR on a singular covariance.** Trained on fewer snapshots than channels with no loading,
  `mvdr_weights` raises `LinAlgError` only on a covariance singular to the last bit, such as one
  echo on boresight; otherwise it returns weights. If the snapshots hold noise, or a second echo
  coherent with the look's (one cell's pair), the weights cancel the look's echo too, to
  round-off, for any number of snapshots below $n_{rx}$; the look's echo alone passes whole.
  Load the diagonal, or train on more cells than channels, as scenario 006's loader requires.
- **What smoothing costs.** $D$ coherent echoes need $K \ge D$ subarrays, and an estimator that
  splits signal from noise needs $L > D$ elements, so $n_{rx} \ge 2D$; forward-backward averaging
  lowers that (Pillai and Kwon, *unverified*). The subarray resolves at $\lambda/(L d)$, wider
  than the whole array by $n_{rx}/L$, 4/3 for 006.

## References

*Unverified* marks a source not opened for this page; its clause rests on the module's docstring.

- H. L. Van Trees, *Optimum Array Processing*, Wiley, 2002: ch. 2 for arrays, the array manifold
  vector and the conventional beamformer; ch. 6 for MVDR, which the module does not cite.
- J. Capon, "High-resolution frequency-wavenumber spectrum analysis," *Proc. IEEE*, vol. 57,
  no. 8, pp. 1408–1418, 1969: eqs. 18 to 20.
- B. D. Carlson, "Covariance matrix estimation errors and diagonal loading in adaptive arrays,"
  *IEEE Trans. Aerosp. Electron. Syst.*, vol. 24, no. 4, pp. 397–401, 1988 (loading; not cited
  by the module).
- T.-J. Shan, M. Wax and T. Kailath, "On spatial smoothing for direction-of-arrival estimation of
  coherent signals," *IEEE Trans. Acoust., Speech, Signal Process.*, vol. 33, no. 4, pp. 806–811,
  1985.
- S. U. Pillai and B. H. Kwon, "Forward/backward spatial smoothing techniques for coherent signal
  identification," *IEEE Trans. Acoust., Speech, Signal Process.*, vol. 37, no. 1, pp. 8–15, 1989.
