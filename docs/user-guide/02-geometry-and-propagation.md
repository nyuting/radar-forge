# 2. Geometry and propagation

To simulate an echo you need to work out three numbers from the scenario: when it arrives,
how far its frequency has shifted, and how strong it is, from where the sites and the target
stand on the Earth and how the target moves. This stage is the *Where things are* and *How
energy travels* boxes of [the chain](README.md#the-chain): the geodesy in
`radar_forge.coordinates`, `Radar.geometry` and `TargetGeometry` in `radar_forge.radar`, and
`radar_forge.propagation`.

## What this stage does

A scenario gives each position in **geodetic** coordinates: latitude, longitude and height above
the WGS-84 ellipsoid, angles over a curved Earth rather than metres. Read as a flat map they go
wrong with distance: scenario 001's target, 17.6 km away, comes out 24 m too high (4.7° of
elevation, not 4.625°), and 100 km out the ground lies about 785 m below the flat map.

So the stage first puts every position in metres in one frame fixed to the Earth's centre
(**ECEF**, Earth-centred, Earth-fixed), where a straight line is a straight line, then turns it
into the receiver's own **east, north and up (ENU)**. ECEF's axes point at the North Pole and the
equator, not along the ground at the site; ENU's do, so there azimuth is a compass bearing (0° at
north, 90° due east, 180° due south) and elevation is up from the horizon. There it measures each
target's **route**, transmitter to target to receiver. The route's length, the **bistatic range**
$R_b = R_T + R_R$, sets the echo's delay, $\tau = R_b / c$; how fast that length grows, the
**range rate** $\dot R_b$, positive receding, sets its Doppler shift.

A receding target lengthens its route, so each echo comes back a little later than the last and
its frequency shifts down. A positive rate therefore gives a negative Doppler shift, written in
`propagation.doppler_shift_hz` and its inverse, `bistatic_range_rate_from_doppler_mps`:

$$f_d = -\frac{\dot R_b}{\lambda}$$

**One site.** Scenario 001's S1 radar is monostatic: one site is both ends of the route, so
$R_T = R_R = R$ and the bistatic angle is 0. At its first scan (one revisit of the scene, once a
second for S1) the target is at slant range $R$ = 17560.7 m, azimuth 232.36° (south-west),
receding at 28.0815 m/s. Then:

- $R_b = 2R$ = 35121.4 m, and the echo arrives after 117.15 µs;
- the route grows twice as fast as the range, $\dot R_b$ = +56.163 m/s, so at a wavelength of
  30.591 mm, $f_d$ = −56.163 / 0.030591 = −1835.9 Hz: negative, because the target recedes.

**Two sites.** Scenario 002's B1 keeps the receiver at Duke and moves the transmitter to
Raleigh-Durham Airport (RDU), 19601.4 m south-east. The two legs now differ; the angle between
them at the target is the **bistatic angle** $\beta$. B1's first scan, from above, near to scale:

```text
  north
    ^   rx: receiver (Duke) o
    |                       | \
    |       R_R = 7523.6 m  |   \   baseline L_b = 19601.4 m
    |                       |     \
    |                target *  beta \
    |                          ' .    \
    |                               ' . \
    |                    R_T = 14800.6 m  o tx: transmitter (RDU)
    +--------------------------------------------> east
```

The target is 7.4 km almost due south of the receiver and 1.4 km up; in three dimensions $\beta$
is 119.17°. The library only reports $\beta$ so far: a scenario run prints its smallest and
largest value and writes it to `truth.csv`, but nothing computes with it, as the RCS is one
number at every $\beta$ ([Limits](#limits)). The route is 22324.1 m long, and the echo arrives
after 74.4653 µs. The target heads 102° (east, a little south) at 28.3 m/s: it closes on the
transmitter at 27.2 m/s and recedes from the receiver at 8.0 m/s, so the rate is −19.228 m/s and
$f_d$ = +628.6 Hz. A monostatic radar is the case $L_b = 0$, so both radars run through the same
functions.

Every scan, the stage runs in this order:

1. Put each site, and each target's position at the scan time, in ECEF metres, then in the
   receiver's ENU frame.
2. Give each target a velocity: the change in its ENU position from scan to scan.
3. Measure each route: $R_T$, $R_R$, $\beta$, each site's azimuth and elevation of the target,
   and the rate. A target exactly on a site has no direction from it: that raises `ValueError`.
4. Turn each route into a **path**, one way energy gets from the transmitter to the receiver: a
   delay, a Doppler shift, a complex amplitude whose power is the radar equation's
   ([page 1](01-radar-and-link-budget.md)), and the two sites' angles. Today a target has one
   path, the direct line of sight, whether one site or two.
5. Hand the paths to `signal` ([page 3](03-waveforms-and-signals.md)), to become samples.

Paths and samples are split on purpose
([data-001's decisions](../../spec/data-001-formats.md#8-decisions)): a propagation model, free
space now and a ray tracer later, computes paths, and only `signal` computes samples, so a new
model needs no new signal code. Next: each quantity with its function, then each step; then
[page 3](03-waveforms-and-signals.md) reads the path set, a `PropagationPaths`, and makes samples.

## Quantities and equations

The monostatic rows are for scenario 001 S1 at scan 0 (t = 0 s, the target's first fix). The
bistatic rows, marked B1, are for scenario 002 B1 at its scan 0 (t = 13329 s). Every value but
the Doppler rate comes from the two examples under [Try it](#try-it).

| Quantity | Symbol | Equation | In the code | Scenario 001 S1, scan 0 |
| :-- | :-- | :-- | :-- | :-- |
| Target's geodetic position | $\varphi, \ell, h$ | from the trajectory CSV; $h$ is the target's fixed altitude | `Target.trajectory_path`, `Target.altitude_m` | 35.90608°, −79.0945°, 1500 m |
| Prime-vertical radius | $N$ | $N = a / \sqrt{1 - e^2 \sin^2\varphi}$ | inside `geodetic_to_ecef_m` | — |
| ECEF position | $(x, y, z)$ | $x = (N + h)\cos\varphi\cos\ell$, $y = (N + h)\cos\varphi\sin\ell$, $z = (N(1 - e^2) + h)\sin\varphi$ | `geodetic_to_ecef_m` | (978741.2, −5079904.8, 3720635.4) m |
| ENU position | $(e, n, u)$ | translate to the site, then rotate by the site's $\varphi_0, \ell_0$ | `ecef_to_enu_m`, `geodetic_to_enu_m` | (−13859.8, −10690.2, 1416.0) m |
| Slant range | $R$ | $R = \sqrt{e^2 + n^2 + u^2}$ | `enu_to_range_azimuth_elevation_rad` | 17560.7 m |
| Azimuth | $\mathrm{az}$ | $\mathrm{az} = \mathrm{atan2}(e, n)$, wrapped to $[0, 2\pi)$ | `enu_to_range_azimuth_elevation_rad` | 232.36° |
| Elevation | $\mathrm{el}$ | $\mathrm{el} = \mathrm{atan2}(u, \sqrt{e^2 + n^2})$ | `enu_to_range_azimuth_elevation_rad` | 4.625° |
| Bistatic range | $R_b$ | $R_b = R_T + R_R$; one site, $2R$ | `TargetGeometry.bistatic_range_m` | 35121.4 m |
| Bistatic range rate | $\dot R_b$ | $\dot R_b = \vec v \cdot \hat u_T + \vec v \cdot \hat u_R$, positive receding | `TargetGeometry.bistatic_range_rate_mps` | +56.163 m/s (receding at 28.081 m/s) |
| Wavelength | $\lambda$ | $\lambda = c / f_c$ | `Radar.wavelength_m` | 30.591 mm |
| Delay | $\tau$ | $\tau = R_b / c$ | `propagation_delay_s` | 117.1523 µs |
| Doppler shift | $f_d$ | $f_d = -\dot R_b / \lambda$ | `doppler_shift_hz` | −1835.9 Hz |
| Route acceleration, Doppler rate | $\ddot R_b$, $\dot f_d$ | $\dot f_d = -\ddot R_b / \lambda$; $\ddot R_b$ sums $\hat u \cdot \vec a + (\lvert\vec v\rvert^2 - \dot R^2)/R$ over both legs, each with its own $\hat u$, $R$, $\dot R$ | `doppler_rate_hzps`, `TargetGeometry.bistatic_range_acceleration_mps2` | 0, by choice ([the route](#how-it-works-step-by-step)) |
| Received power | $P_r$ | $P_r = \lvert A \rvert^2 = P_t G_t G_r \lambda^2 \sigma / ((4\pi)^3 R_T^2 R_R^2)$ | `abs(PropagationPaths.amplitude_linear) ** 2` | 4.959 × 10⁻¹⁵ W |
| Carrier phase | $\arg A$ | $-2\pi R_b / \lambda$ | `propagation_phase_rad` | — |
| Transmit and receive range (B1) | $R_T$, $R_R$ | ENU distance from each site | `TargetGeometry.range_tx_m`, `.range_rx_m` | 14800.6 m, 7523.6 m |
| Baseline (B1) | $L_b$ | distance between the two sites | `Radar.baseline_m` | 19601.4 m |
| Bistatic angle (B1) | $\beta$ | $\beta = \mathrm{atan2}(\lvert\hat u_T \times \hat u_R\rvert, \hat u_T \cdot \hat u_R)$ | `TargetGeometry.bistatic_angle_rad` | 119.17° |
| Bistatic range and delay (B1) | $R_b$, $\tau$ | $R_b = R_T + R_R = c\tau$ | `PropagationPaths.bistatic_range_m`, `propagation_delay_s` | 22324.1 m, 74.4653 µs |
| Bistatic range rate (B1) | $\dot R_b$ | as above | `TargetGeometry.bistatic_range_rate_mps` | −19.228 m/s (closing) |
| Doppler shift (B1) | $f_d$ | as above | `doppler_shift_hz` | +628.6 Hz |

The guide's [notation](README.md#notation) defines $R_T$, $R_R$, $R_b$, $\dot R_b$, $\beta$,
$\lambda$, $\tau$ and $f_d$. Symbols used only on this page:

- $\varphi$, $\ell$, $h$: geodetic latitude, longitude and height above the WGS-84 ellipsoid
  ($\ell$, because $\lambda$ is the wavelength). $\varphi_0$, $\ell_0$ are the site's own.
- $a$, $e^2$: the ellipsoid's semi-major axis (6378137 m) and first eccentricity squared,
  $e^2 = f(2 - f)$ from the flattening $f$ (`WGS84_SEMI_MAJOR_AXIS_M`, `WGS84_FLATTENING`).
- $N$: radius of curvature in the prime vertical, m. $(x, y, z)$: ECEF coordinates, m.
  $(e, n, u)$: east, north, up, m.
- $\mathrm{az}$, $\mathrm{el}$: azimuth and elevation, rad (pairs in `aoa_rad`, `aod_rad`).
- $A$: a path's complex amplitude, √W (`amplitude_linear`), as on page 3.
- $\vec{v}$, $\vec a$: target velocity and acceleration in ENU; $\hat{u}_T$, $\hat{u}_R$: unit
  vectors from the transmitter and from the receiver towards the target.

Each leg of the route grows at the target's velocity along it, and the rate row sums the two
legs. With one site, $\hat u_T = \hat u_R$ and $R_b = 2R$, so the delay and Doppler rows become
the textbook $\tau = 2R/c$ and $f_d = -2\dot R/\lambda$. The **range-Doppler map**, the picture of
echo strength against $R_b$ and $\dot R_b$ that [page 4](04-range-doppler-processing.md) builds,
keeps both unhalved ([the conventions](README.md#conventions-used-on-every-page)).

## How it works, step by step

1. **Geodetic to ECEF.** `geodetic_to_ecef_m(latitude_deg, longitude_deg, altitude_m)` returns
   shape `(..., 3)`: one `(x, y, z)` per input, in a closed form with no iteration, the one
   pymap3d's `geodetic2ecef` computes. `coordinates` is the only module that knows the Earth is
   round.
2. **ECEF to ENU.** `ecef_to_enu_m(ecef_m, reference_latitude_deg, reference_longitude_deg,
   reference_altitude_m)` subtracts the site's ECEF position and rotates the offset into the
   site's east, north and up, as pymap3d's `ecef2enu` does. It is a pure rotation, so the length
   of the ENU vector is the straight-line distance. `geodetic_to_enu_m` does steps 1 and 2 in one
   call, the point's three geodetic values then the site's; `Site.enu_m(origin)` places one site
   in another's frame.
3. **Motion.** The geodesy functions have no notion of time. `truth_geometry(scenario)`
   interpolates each target's trajectory linearly in latitude and longitude onto the scan times,
   converts it to ENU about the receiving site (steps 1 and 2), and takes its velocity with
   `numpy.gradient`: an expedient, from no text ([Limits](#limits)). A `[[target]]`
   given `position_enu_m` and `velocity_enu_mps` instead moves at constant velocity, or at
   constant acceleration with `acceleration_enu_mps2`.
4. **The route.** `Radar.geometry(position_enu_m, velocity_enu_mps)` takes `(n_targets, 3)`
   positions and velocities in the receiver's ENU frame and returns a `TargetGeometry` of
   `(n_targets,)` arrays: `range_tx_m`, `range_rx_m`, `bistatic_range_m`,
   `bistatic_range_rate_mps` (each leg's unit vector dotted with the velocity, summed) and
   `bistatic_angle_rad`, the angle between the two legs' unit vectors, from the atan2 of their
   cross and dot products, as in [the quantities table](#quantities-and-equations)'s
   bistatic-angle row. The law of cosines on $R_T$, $R_R$ and $L_b$ gives the same angle but
   loses half its digits near 0 and $\pi$, where its arc cosine is flat. `aod_rad` and
   `aoa_rad`, shape `(n_targets, 2)`, each in its own site's frame, come from
   `enu_to_range_azimuth_elevation_rad` (range first, then azimuth and elevation, rad;
   `range_azimuth_elevation_to_enu_m` goes back). A route is what MATLAB's
   `bistaticFreeSpacePath` returns too, a length and each site's angles; the azimuth is pymap3d's
   `enu2aer` compass form, $\mathrm{atan2}(e, n)$.
   Given `acceleration_enu_mps2`, as in scenario 004's K2, it fills $\ddot R_b$ with both terms of
   the table's row, the rate's time derivative leg by leg (derived here; no text cited). Without
   it, $\ddot R_b$ is zero, with the turning term $(\lvert\vec v\rvert^2 - \dot R^2)/R$ dropped
   too: for B1 at scan 0 that is −3.3 Hz/s of Doppler rate, 0.85 Hz over its 0.256 s burst, a
   fifth of a Doppler bin. Its edges:
   - a target exactly on either site raises `ValueError`: a direction needs a range above zero;
   - a position, velocity or acceleration that is NaN or infinite raises `ValueError` naming it,
     and so does a velocity or acceleration whose shape is not `(n_targets, 3)`, or `(3,)` or
     `(1, 3)` for one shared by every target;
   - on the baseline between the sites, $\beta$ is $\pi$, within 1e-14 rad of the exact angle at
     the target's floating-point position, and $R_b = L_b$; monostatic, $\beta$ is exactly 0;
   - `TargetGeometry.monostatic(range_m, radial_velocity_mps)` doubles a slant range and its
     one-way rate into one site's route; like `Radar.geometry` it refuses a target on the site: a
     range that is zero, negative, NaN or infinite raises `ValueError`.
5. **Paths.** `line_of_sight_paths(radar, geometry, rcs_m2)` returns a `PropagationPaths`, one
   path per target: `delay_s` from `propagation_delay_s(bistatic_range_m)` and `doppler_hz` from
   `doppler_shift_hz(bistatic_range_rate_mps, wavelength_m)`, all targets in one call;
   `amplitude_linear`, its magnitude from `received_power_w` (page 1) and its phase from
   `propagation_phase_rad` plus any `scattering_phase_rad`; `aoa_rad` and `aod_rad` of shape
   `(n_paths, 2)`; `doppler_rate_hzps`, $\ddot R_b$ through the same minus sign; `n_bounces`,
   1 for a direct return (0 for leakage, which reflects off nothing); and `doppler_jerk_hzps2`, zero. `bistatic_range_m` is `delay_s` times
   $c$. `rcs_m2` is one for all targets, as [Try it](#try-it) passes it, or one per target,
   `(n_targets,)`. A negative, NaN or infinite one raises `ValueError`; zero gives a path with
   no power. A target on a site raises `ValueError` here too, for a hand-built `TargetGeometry`
   whose range is zero: `received_power_w` alone would return `inf`. The Doppler is positive
   closing, as RadarSimPy's physical $f_D$; the power is MATLAB's `radareqpow`.
6. **Hand-off.** `signal`'s generators ([page 3](03-waveforms-and-signals.md)) use only
   `abs(amplitude_linear)`. They rebuild the phase from `bistatic_range_at_m`, the route's Taylor
   series, so that it moves with the delay (chirp by chirp in `fmcw_deramp_baseband`
   and `pulsed_baseband`, sample by sample in the noise code's `stream_baseband`), and add
   `scattering_phase_rad`. That field, not the amplitude's phase, is how a backend gives an echo a
   phase of its own.

## Try it

This takes the S1 target's first fix through every step, then builds its route and its path:

```python
import csv

import numpy as np

from radar_forge.coordinates import (
    enu_to_range_azimuth_elevation_rad,
    geodetic_to_ecef_m,
    geodetic_to_enu_m,
)
from radar_forge.figures import display_axes
from radar_forge.propagation import line_of_sight_paths
from radar_forge.scenario import load_scenario, truth_geometry

scenario = load_scenario("config/scenario_001_fmcw_low_prf.toml")
radar, target = scenario.radar, scenario.targets[0]
site = (radar.tx_site.latitude_deg, radar.tx_site.longitude_deg, radar.tx_site.altitude_m)
with target.trajectory_path.open(newline="", encoding="utf-8") as handle:
    fix = next(csv.DictReader(handle))  # t = 0 s
point = (float(fix["latitude_deg"]), float(fix["longitude_deg"]), target.altitude_m)

x_m, y_m, z_m = geodetic_to_ecef_m(*point)
print(f"ECEF: x = {x_m:.1f} m, y = {y_m:.1f} m, z = {z_m:.1f} m")
east_m, north_m, up_m = enu_m = geodetic_to_enu_m(*point, *site)
print(f"ENU:  e = {east_m:.1f} m, n = {north_m:.1f} m, u = {up_m:.1f} m")
range_m, azimuth_rad, elevation_rad = enu_to_range_azimuth_elevation_rad(enu_m)
azimuth_deg, elevation_deg = np.degrees(azimuth_rad), np.degrees(elevation_rad)
print(f"R = {range_m:.1f} m, az = {azimuth_deg:.2f} deg, el = {elevation_deg:.3f} deg")

truth = truth_geometry(scenario)[0]  # scan 0: the same geometry, plus the rate
rate_mps = truth.bistatic_range_rate_mps[0]
print(f"R_T = R_R = {truth.range_tx_m[0]:.1f} m, R_b = {truth.bistatic_range_m[0]:.1f} m")
print(f"rate = {rate_mps:+.3f} m/s, lambda = {radar.wavelength_m * 1e3:.3f} mm")
paths = line_of_sight_paths(radar, truth, target.rcs_m2)
print(f"tau = {paths.delay_s[0] * 1e6:.4f} us, f_d = {paths.doppler_hz[0]:.1f} Hz")
print(f"P_r = {abs(paths.amplitude_linear[0]) ** 2:.3e} W")
show = display_axes(radar)  # one site: halve, into the CSVs' range_m and range_rate_mps
shown_m, shown_mps = truth.bistatic_range_m[0] * show.scale, rate_mps * show.scale
print(f"{show.range_name} = {shown_m:.1f}, {show.rate_name} = {shown_mps:+.3f}")
```

```text
ECEF: x = 978741.2 m, y = -5079904.8 m, z = 3720635.4 m
ENU:  e = -13859.8 m, n = -10690.2 m, u = 1416.0 m
R = 17560.7 m, az = 232.36 deg, el = 4.625 deg
R_T = R_R = 17560.7 m, R_b = 35121.4 m
rate = +56.163 m/s, lambda = 30.591 mm
tau = 117.1523 us, f_d = -1835.9 Hz
P_r = 4.959e-15 W
range_m = 17560.7, range_rate_mps = +28.081
```

The target is 13.9 km west and 10.7 km south of the radar, so it lies south-west, at 232°. The
last line is what the stepper, the scenario runner of the next section, writes to `truth.csv`.

Scenario 002 B1 has the same waveform and runs the same code; its TOML moves `[site.tx]` to
RDU, adds a `[site.rx]` at Duke and starts the scans at 13329 s:

```python
import numpy as np

from radar_forge.constants import SPEED_OF_LIGHT_MPS
from radar_forge.propagation import line_of_sight_paths
from radar_forge.scenario import load_scenario, truth_geometry

scenario = load_scenario("config/scenario_002_bistatic_xband.toml")
radar = scenario.radar
truth = truth_geometry(scenario)[0]  # scan 0, t = 13329 s
paths = line_of_sight_paths(radar, truth, scenario.targets[0].rcs_m2)
r_t, r_r = truth.range_tx_m[0], truth.range_rx_m[0]

print(f"monostatic: {radar.is_monostatic}")
print(f"R_T = {r_t:.1f} m, R_R = {r_r:.1f} m, L_b = {radar.baseline_m:.1f} m")
print(f"beta = {np.degrees(truth.bistatic_angle_rad[0]):.2f} deg")
sum_delay_us = (r_t + r_r) / SPEED_OF_LIGHT_MPS * 1e6
print(f"tau = {paths.delay_s[0] * 1e6:.4f} us, (R_T + R_R)/c = {sum_delay_us:.4f} us")
print(f"R_b = {paths.bistatic_range_m[0]:.1f} m")
print(f"rate = {truth.bistatic_range_rate_mps[0]:+.3f} m/s, f_d = {paths.doppler_hz[0]:+.1f} Hz")
```

```text
monostatic: False
R_T = 14800.6 m, R_R = 7523.6 m, L_b = 19601.4 m
beta = 119.17 deg
tau = 74.4653 us, (R_T + R_R)/c = 74.4653 us
R_b = 22324.1 m
rate = -19.228 m/s, f_d = +628.6 Hz
```

Here the route is shortening, so the rate is negative and the Doppler shift positive.

## Try it in a scenario

Read the scenario file [scenario 002, bistatic](../../config/scenario_002_bistatic_xband.toml),
then run ten scans of B1 into `runs/scenario_002_bistatic_xband/`:

```bash
uv run python scripts/run_scenario.py config/scenario_002_bistatic_xband.toml --scans 10
```

**The knob:** in a copy of the TOML, change `carrier_frequency_hz = 9.8e9` to `2.8e9`. That is
exactly what `scenario_002_bistatic_sband.toml` (B2) does, so run that file the same way.

**What to look at.** The `geometry` stage prints `rate_period_mps` =
30.5911 at X-band and 107.069 at S-band: the map holds rates within ±15.30 m/s, or ±53.53 m/s.
Then open `truth.csv` in both folders. `bistatic_range_m`, `range_tx_m`, `range_rx_m`,
`bistatic_angle_deg` and `bistatic_range_rate_mps` are identical, row for row: geometry does
not depend on the carrier, and nor does the delay (74.4653 µs at scan 0). What changes is
$\lambda$, from 30.591 mm to 107.069 mm, and with it the Doppler shift. At scan 9
(t = 13338 s) the rate of −40.649 m/s gives $f_d$ = +1328.8 Hz at X-band, but +379.7 Hz at
S-band. The PRF is 1 kHz, so only shifts within ±500 Hz are seen as they are. Now open
`rd_00009.png` in each folder; a bistatic map is labelled in $R_T + R_R$ and its rate, not
halved. At X-band the dashed crosshair, where the folded truth must appear, sits at
−10.06 m/s, and the red truth cross at −40.65 m/s is off the bottom of the map. At S-band
nothing folds, and the truth cross sits on the detection at −40.65 m/s.

No [intern task](../interns/README.md) builds on this stage yet; a bug report on it is welcome.

## Things that look like bugs and aren't

**The azimuth is 232.36°, but `np.degrees(np.arctan2(north, east))` gives 217.64°.** That is the
maths angle, counter-clockwise from east. The library uses the compass angle, clockwise from
north, which is `atan2(east, north)`.

**S1's scan 0 has a Doppler shift of −1835.9 Hz, far outside the ±500 Hz the radar can see.**
Paths carry the true, unfolded shift. Folding happens later, when the slow-time FFT samples it
once per chirp: −1835.9 Hz folds to +164.1 Hz, a bistatic rate of −5.02 m/s, so the map's
figure shows −2.51 m/s of radial velocity for a target receding at 28.081 m/s. Page 4 covers this.

**The map's arrays put the S1 target at 35121.4 m, twice its range.** The range-Doppler map,
`TargetGeometry` and `PropagationPaths` all carry $R_b$, $2R$ for one site; the figures and CSVs
halve it, so they read 17.56 km. A bistatic map is not halved: surfaces of constant $R_b$ are
ellipsoids with the two sites at the foci, and half of $R_b$ is not a distance from either site.

**The bistatic delay (74.4653 µs) is longer than a real bistatic receiver would measure.** A real
receiver times echoes from the direct pulse it hears from the transmitter, so it would measure
$(R_T + R_R - L_b)/c$, here 9.0821 µs. The library keeps the absolute delay on purpose, because it
carries the right carrier phase, and it models no direct signal ([Limits](#limits)).

## Limits

- **Free space only** (`propagation`'s module docstring): no absorption, rain, multipath,
  obstruction or clutter drawn from the scene; one direct path per target. Scenario 005's
  leakage (the transmitter leaking straight into its own receiver) and near clutter are paths
  whose power is set over the noise in one sample (`disturbance_paths`), on
  [page 9](09-leakage-cancellation.md).
- **No refraction** (Skolnik, ch. 8). Elevations are geometric, a little below what a real radar
  sees at low elevation and long range; nothing applies `constants.FOUR_THIRDS_EARTH_RADIUS_M`,
  the fix, yet.
- **$u$ is not altitude.** ENU's east-north plane touches the Earth only at the site, and the
  ground falls away below it (24 m at S1's target, [above](#what-this-stage-does)), so a height
  comes from the geodetic altitude, not from $u$.
- **Ellipsoidal heights only.** There is no geoid model, so a height above sea level must be
  converted before it goes in: near these sites mean sea level lies about 32 m below the
  ellipsoid (EGM2008), so a height above sea level goes in about 32 m smaller.
- **Angles reach only a receive array.** `aoa_rad` steers each path onto scenario 006's
  receive array (`pipeline.synthesise` with an `array`, [page 10](10-the-receive-array.md));
  `aod_rad` is carried and unused, and without an array the generators assume one isotropic
  channel.
- **Bistatic:** the sites are perfectly synchronised in time and phase, the direct signal from
  transmitter to receiver is not modelled, and the bistatic RCS is one fixed number at every
  $\beta$ (scenario 002).
- **The velocity is a smoothed difference.** `truth_geometry` differences a track interpolated
  between fixes, 2 s to 17 s apart in S1's window (8 s at scan 0), so the rate is the mean over
  those seconds, not the instantaneous one.

## References

- National Imagery and Mapping Agency, *Department of Defense World Geodetic System 1984*, NIMA
  TR8350.2, 3rd ed., Amendment 1, 2000, ch. 3 (defining parameters) and ch. 4 (geodetic to
  ECEF).
- P. Misra and P. Enge, *Global Positioning System: Signals, Measurements, and Performance*, 2nd
  ed., Ganga-Jamuna Press, 2006, ch. 4 (coordinate conversion; azimuth and elevation from ENU).
- M. A. Richards, *Fundamentals of Radar Signal Processing*, 2nd ed., McGraw-Hill, 2014, ch. 2
  (the radar range equation, the two-way propagation phase and Doppler shift).
- M. I. Skolnik, *Introduction to Radar Systems*, 3rd ed., McGraw-Hill, 2001, ch. 8 (atmospheric
  refraction).
- N. J. Willis, *Bistatic Radar*, 2nd ed., SciTech Publishing, 2005, ch. 3 (the bistatic range
  ellipse), ch. 4 (the bistatic range equation) and ch. 6 (target Doppler).
- [`spec/data-001-formats.md` §8](../../spec/data-001-formats.md#8-decisions): a propagation
  model computes paths, not samples, and `PropagationPaths` covers bistatic geometry unchanged.
