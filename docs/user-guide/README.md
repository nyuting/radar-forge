# radar-forge user guide

This guide follows an aircraft from the sky to a track on a screen: what each module of
`radar_forge` does, the equations behind it, and code you can run. It is for practitioners and
newcomers who know Python, NumPy and some signals. Page 1 describes the radar, and pages 2 to 6
follow the chain below; read them in order the first time, as each uses what the one before made.

## The chain

```mermaid
flowchart LR
    A["Where things are<br/>module: coordinates, radar"] --> B["How energy travels<br/>module: propagation"]
    B --> C["What the receiver samples<br/>module: signal"]
    C --> D["Range-Doppler map<br/>module: dsp"]
    D --> E["Detections<br/>module: detection"]
    E --> F["Tracks<br/>package: tracking"]
    R["What the radar is<br/>module: radar"] -.-> B
    R -.-> C
```

0. **What the radar is** ([page 1](01-radar-and-link-budget.md)), the dashed box. `radar`
   describes the transmitter and receiver the later steps read, and page 1 how much power comes back.
1. **Where things are** ([page 2](02-geometry-and-propagation.md)). `coordinates` and
   `Radar.geometry` turn a target's position and velocity into the length of its route
   (transmitter to target to receiver) and that length's rate of change.
2. **How energy travels** ([page 2](02-geometry-and-propagation.md)). `propagation` gives the
   echo's delay, Doppler shift and power (the radar equation, from page 1).
3. **What the receiver samples** ([page 3](03-waveforms-and-signals.md)). `signal` builds the
   complex samples a receiver records, noise included.
4. **Range-Doppler map** ([page 4](04-range-doppler-processing.md)). Two FFTs in `dsp` turn
   the samples into a map of range against range rate.
5. **Detections** ([page 5](05-detection.md)). A constant-false-alarm-rate (CFAR) test in
   `detection` keeps the cells that stand out from their noise; `pipeline.scan_plots` makes plots.
6. **Tracks** ([page 6](06-tracking.md)). `tracking` links plots, scan after scan, into tracks.
   Where targets crowd, multiple hypothesis tracking keeps several answers open for a few
   scans ([page 13](13-many-targets.md); [page 13b](13b-mht-in-the-code.md) walks its code).

Three more pages cover stages only some radars need, each inside the chain:

- **Range migration** ([page 7](07-range-migration.md)) sits inside step 4, for a pulsed burst
  whose target crosses range bins: `migration` holds the echo in one bin, between pulse
  compression and the Doppler FFT.
- **The data chip** ([page 8](08-the-data-chip.md)) sits after step 4, on a target's peak (in
  scenario 004, the map's brightest cell): `datachip` crops every pulse of a few range bins about
  it and estimates its range, rate and acceleration between the map's bins.
- **Leakage cancellation** ([page 9](09-leakage-cancellation.md)) sits between steps 3 and 4, on
  a noise radar's stream: `clutter` subtracts the radar's own leaked code and near clutter before
  correlation.
- **The receive array** ([page 10](10-the-receive-array.md)) widens step 3, for an FMCW burst
  with `[receive_array]`: `array` steers each echo onto a line of channels, and the cube gains a
  channel axis.
  Step 4 makes a map a channel, and their mean, the boresight beam, feeds step 5; page 11 (to
  come) estimates directions from the channels.

Every page has the same sections, in order: what its step does, quantities and equations, how
it works step by step, an example, a scenario, things that look like bugs, limits, references.

## One target through the chain

Scenario 001's S1 is a 9.8 GHz FMCW (frequency-modulated continuous-wave) radar on a Durham
rooftop. Each 1 s scan it sends one burst of 256 chirps, 1000 a second: a pulse repetition
frequency (PRF) of 1 kHz. Here is its light aircraft at scan 0, the first, in
[a run of S1](#which-scenario-to-try-each-page-in):

1. **Where.** It is 17,560.7 m away, receding at 28.08 m/s. One site sends and receives (the
   radar is *monostatic*), so the route is there and back: 35,121.4 m long, growing at
   +56.16 m/s.
2. **Energy.** The echo is -143.05 dBW in each sample against -140.98 dBW of noise, an SNR
   (signal-to-noise ratio) of -2.07 dB ([page 1](01-radar-and-link-budget.md) works out both).
3. **Samples.** The route's length becomes a 234.3 kHz beat tone in each chirp, and its rate a
   Doppler shift of -1836 Hz.
4. **Map.** The aircraft lands in range bin 234 of 1000, each 149.9 m of route length. Summing
   256 chirps of 1000 samples adds the echo in amplitude and the noise only in power, a gain of
   10 log10(256,000) = 54.08 dB: a target centred on a bin stands -2.07 + 54.08 = 52.01 dB above
   the noise, and this one, on average 0.35 of a bin off centre during the burst, about 1.9 dB
   less. Its rate folds: 1000 chirps a second tell apart only ±500 Hz, ±15.30 m/s of range rate,
   one rate period (30.59 m/s), so +56.16 m/s lands two periods lower, at -5.02 m/s.
5. **Detection.** CFAR finds one detection on that cell and three false alarms elsewhere. The
   run's `detections.csv` halves a monostatic radar's values, as figures do: its row reads
   17,555.0 m and -2.51 m/s. That range is read off the cells the detection covers: 5.7 m from the
   true 17,560.7 m, which is 11.5 m of route length, 0.08 of a bin.
6. **Tracks.** Scenario 001 stops at detection; scenario 003 tracks the same aircraft.

This prints steps 4 and 5's numbers for scan 0:

```python
import numpy as np

from radar_forge.pipeline import (
    range_doppler_product,
    scan_iq,
    scan_plots,
    scan_products,
    synthesise,
)
from radar_forge.scenario import load_scenario

s1 = load_scenario("config/scenario_001_fmcw_low_prf.toml")
radar, n_pulses = s1.radar, s1.n_pulses_per_burst[0]
scan = next(scan_iq(s1, n_scans=1))  # scan 0
route_m, bin_m = scan.truth.bistatic_range_m[0], radar.range_period_m / radar.n_samples_per_pri
walk_m = scan.truth.bistatic_range_rate_mps[0] * n_pulses / radar.transmitter.prf_hz  # in the burst
first, last = route_m / bin_m, (route_m + walk_m) / bin_m
print(f"range bin {first:.2f} to {last:.2f}, {(first + last) / 2 % 1:.2f} of a bin off centre")
quiet = synthesise(radar, scan.truth, s1.rcs_m2, n_pulses, rng=None)  # no noise
centred_w = abs(quiet[0, 0]) ** 2 * quiet.size**2  # each sample holds P_r; a tone on a bin centre
peak_w = np.abs(range_doppler_product(quiet, radar).rd_map).max() ** 2
print(f"peak {10 * np.log10(centred_w / peak_w):.1f} dB under a centred tone's")
plots = scan_plots(scan_products(s1, scan), s1.detection)
on = np.argmin(np.abs(plots.bistatic_range_m - route_m))  # the aircraft's detection
row_m = plots.bistatic_range_m[on] / 2  # detections.csv halves one site's range
print(f"{len(plots.status)} detections; the aircraft's row reads {row_m:.1f} m")
gap_m = route_m - 2 * row_m
print(f"{gap_m:.1f} m of route off the truth, {gap_m / bin_m:.2f} of a bin")
```

```text
range bin 234.30 to 234.40, 0.35 of a bin off centre
peak 1.9 dB under a centred tone's
4 detections; the aircraft's row reads 17555.0 m
11.5 m of route off the truth, 0.08 of a bin
```

## Conventions used on every page

- **SI units and linear values, with the unit in the name** (`range_m`). Decibels appear only
  where a number enters or leaves the library, and the name says so (`gain_tx_dbi`, `rcs_dbsm`).
- **East-north-up (ENU) coordinates**, x east, y north, z up, centred on the receiver site.
- **Range is the route's length; rate is positive receding.** On a map, in its plots and in their
  tracks, range is $R_b = R_T + R_R$, twice the slant range monostatic; scenario 011's simulated
  plots and tracks are on the ground plane instead. A receding target has a positive rate
  $\dot R_b$ and a negative Doppler shift, $f_d = -\dot R_b/\lambda$ (`propagation.doppler_shift_hz`).
  Only figures and the stepper's CSVs halve a monostatic radar's values (`figures.display_axes`).
- **The fold rule.** A map's range axis wraps after one range period $R_{\mathrm{period}}$; its
  rate axis holds one rate period, $v_{\mathrm{period}} = \lambda\,\mathrm{PRF}$, as
  $(-v_{\mathrm{period}}/2,\,+v_{\mathrm{period}}/2]$, top edge included. A value beyond lands a
  whole number of periods away (`dsp.fold_range_rate_mps`; S1's case is
  [step 4](#one-target-through-the-chain)). A textbook's monostatic $v_{ua} = \lambda\,\mathrm{PRF}/4$
  halves the period twice: a ± limit is half the axis, and radial velocity is half the range rate
  (one site: the route is twice the slant range). Its $R_{ua} = c/(2\,\mathrm{PRF})$ halves a
  pulsed radar's $R_{\mathrm{period}}$ once, to slant range.
- **Physical constants come from `radar_forge.constants`** (c is `SPEED_OF_LIGHT_MPS`). Never type
  3e8: it is 0.07 % high, so a range worked out from a delay is 0.07 % long, 69 cm at 1 km of slant
  range: over four times the 15 cm range resolution (c/2B) of a 1 GHz chirp.
- **Data cubes are `(n_pulses, n_samples)`**: slow time, one row per chirp, then fast time, the
  samples within a chirp.

## Notation

Each symbol means the same thing on every page; a page defines any of its own in its own table.

| Symbol | Meaning | Unit | In the code |
| :-- | :-- | :-- | :-- |
| $c$ | speed of light | m/s | `SPEED_OF_LIGHT_MPS` |
| $k$ | Boltzmann's constant | J/K | `BOLTZMANN_JPK` |
| $T_0$ | standard noise temperature, 290 K | K | `STANDARD_NOISE_TEMPERATURE_K` |
| $f_c$ | carrier frequency, the centre of the band | Hz | `carrier_frequency_hz` |
| $\lambda$ | wavelength, $c / f_c$ | m | `wavelength_m` |
| $B$ | swept bandwidth | Hz | `bandwidth_hz` |
| $T_c$ | chirp (or pulse) duration | s | `chirp_duration_s` |
| $\alpha$ | sweep rate, $B / T_c$ | Hz/s | `sweep_rate_hzps` |
| $\mathrm{PRF}$ | pulse repetition frequency: chirps, pulses or noise batches a second | Hz | `prf_hz` |
| $T_{\mathrm{PRI}}$ | pulse repetition interval, $1/\mathrm{PRF}$ | s | `pulse_repetition_interval_s` |
| $f_s$ | receiver sample rate | Hz | `sample_rate_hz` |
| $N_s$ | fast-time samples in a row of the array at hand: $f_s/\mathrm{PRF}$, rounded, in a cube; the chirp's $T_c f_s$ in an FMCW map, which drops the samples past the sweep | — | `n_samples_per_pri`, `n_samples_per_chirp` |
| $P_t$ | transmitted power | W | `transmit_power_w` |
| $G_t$, $G_r$ | transmit and receive antenna gain | linear | `gain_tx_linear`, `gain_rx_linear` |
| $\sigma$ | radar cross-section (RCS) | m² | `rcs_m2` |
| $F$ | receiver noise figure | linear | `noise_figure_linear` |
| $N_0$ | noise density, $k T_0 F$ | W/Hz | `noise_density_w_per_hz` |
| $R$ | slant range, radar to target | m | `range_m` |
| $R_T$, $R_R$ | transmitter-to-target and target-to-receiver range | m | `range_tx_m`, `range_rx_m` |
| $L_b$ | baseline, the distance between the two sites | m | `baseline_m` |
| $R_b$ | bistatic range, the route's length $R_T + R_R$ | m | `bistatic_range_m` |
| $\dot R_b$ | bistatic range rate, positive receding | m/s | `bistatic_range_rate_mps` |
| $\beta$ | bistatic angle, at the target between the two sites | rad | `bistatic_angle_rad` |
| $\tau$ | delay along the route, $R_b / c$ | s | `delay_s` |
| $R_{\mathrm{period}}$ | range period, $c/\mathrm{PRF}$ pulsed, $c f_s/\alpha$ FMCW | m | `range_period_m` |
| $v_{\mathrm{period}}$ | rate period, $\lambda\,\mathrm{PRF}$ | m/s | `rate_period_mps` |
| $f_d$ | Doppler shift | Hz | `doppler_hz` |
| $f_b$ | beat frequency after the FMCW deramp | Hz | `beat_frequency_hz` |
| $N$ | chirps in one burst, a coherent processing interval (CPI) | — | `n_pulses` |
| $P_{fa}$ | probability of false alarm | — | `pfa` |
| $\alpha_{\mathrm{cfar}}$ | CFAR threshold factor. The code's docstrings write it $\alpha$; the subscript keeps it apart from the sweep rate | — | `cfar_threshold_factor` |

Each word below means one thing on every page and in the code's public names.
"Elsewhere" is what MATLAB, Stone Soup, TI or radarsimpy call it, and where they differ.

| Word | Meaning | Elsewhere |
| :-- | :-- | :-- |
| scan | One revisit of the scene: a full rotation, a full electronic scan pattern or, for a staring radar, one transmission of all its bursts. `[scans] scan_period_s` sets how often. A rotating radar's scan reaches the tracker in sectors ([page 6](06-tracking.md#how-a-scan-reaches-the-tracker)). "Frame" means only a coordinate frame | TI, radarsimpy: frame; MATLAB: update |
| burst | One CPI at one PRF: a `[[burst]]` table, `n_pulses` long. A scan holds one burst, or two at different PRFs, paired to undo the fold ([page 4](04-range-doppler-processing.md)). "Dwell" is not used | MATLAB: CPI (its dwell is several CPIs at one beam position); TI: burst of chirps |
| pulse, chirp | The repeated waveform unit, counted by `n_pulses`; a chirp is an LFM sweep, `chirp_duration_s` long | MATLAB `NumPulses`, `PulseWidth`, `SweepTime`; TI: chirp; radarsimpy `pulses` |
| detection | A CFAR cluster, in map cells (`detection.Detection`) | Not MATLAB's or Stone Soup's detection, which is our plot |
| plot | What reaches the tracker, in physical units, after dual-PRF pairing and unfolding (`pipeline.Plots`, `plot_simulator.PlotScan`) | MATLAB `objectDetection`, Stone Soup `Detection`; surveillance radars and ASTERIX: plot |
| measurement | A plot's vector and covariance inside the filter (`tracking.Scan`) | MATLAB `Measurement`, `MeasurementNoise`; our spherical model puts range first, Stone Soup's `CartesianToElevationBearingRange` last |
| figure | A picture, such as the PNGs a run draws (`figures.py`, `--no-figures`); "plot" is kept for the tracker's input | |
| route | The path from transmitter to target to receiver. Its length is the bistatic range $R_b$, twice the slant range monostatic; "route" alone never means the length | Most sources: bistatic range, for the length |
| range rate | The time derivative of the route's length, positive receding (`bistatic_range_rate_mps`) | MATLAB: same sign, but its "speed" is positive approaching; TI, radarsimpy: radial velocity, here only on a monostatic figure, whose CSVs name it `range_rate_mps` (`figures.display_axes`), and in `TargetGeometry.monostatic`'s inputs; Stone Soup `CartesianToBearingRangeRate` |
| period (span in prose) | The whole width of a map's axis before a value folds, in route length or its rate ([the fold rule](#conventions-used-on-every-page)). The code names it `*_period_*` | Most sources: the monostatic limits c / 2 PRF and ±λ PRF / 4 |
| trajectory, track | The true path of a target (`trajectory.Trajectory`, or a CSV of fixes); a track is the tracker's estimate of it | MATLAB `waypointTrajectory`; Stone Soup: ground truth path |
| clutter density | False plots per unit of measurement space (`clutter_density`), never "clutter intensity". "Intensity" names only PMBM's Poisson birth and undetected intensities (`birth_intensity_per_scan`, `undetected_intensity`) and, on page 6, the process-noise intensity $q$ | MATLAB `ClutterDensity`; Stone Soup `clutter_spatial_density` |
| monostatic or bistatic | One site transmits and receives, or two sites. Spelled out; "geometry" where a noun is needed | MATLAB: `Mode` |
| geodetic | Latitude, longitude and height above the WGS-84 ellipsoid (`coordinates.geodetic_to_enu_m`) | pymap3d, MATLAB; NavPy and Stone Soup: lla |
| range, azimuth, elevation | Azimuth clockwise from north, elevation up from the horizon; `enu_to_range_azimuth_elevation_rad` returns range first | pymap3d `enu2aer`: same azimuth, returns (azimuth, elevation, range); Stone Soup's bearing is `atan2(y, x)`, counter-clockwise from east |
| stage, the stepper | A named stretch of the chain that a scenario run executes and checks against its TOML's `[verify]` table; the stepper, `radar_forge.verify`, runs them in order. `geometry` covers pages 1 and 2 (the link budget and the periods), `iq` page 3, `rd` page 4 and page 5's CFAR, clustering and pairing, `detect` scores those plots and writes `detections.csv`, `track` page 6; some scenarios add their own, such as `keystone` | No library has one |
| batch | A block of samples processed as one: a noise burst's correlation batch (`dsp.batched_correlation`; 50 µs in scenario 005) or the canceller's (`[cancellation] n_samples_per_batch`; 6.4 ms). Not what a scan or sector hands the tracker (a sector's plots, a `tracking.Scan`), nor code that works over leading axes (vectorised) | Kulpa: the batches algorithm |

## Which scenario to try each page in

Each scenario in `config/` is a runnable TOML file you can read and edit; its `[verify]` table
says what a run must show. Each page ends by sending you to one, with one setting to change.
Set up once with `uv sync --extra dev --extra visualisation`. A run writes `runs/<name>/`; drop
`--scans` for the whole window, and add `--stop-after rd` to stop after a stage.

| Scenario | Pages it exercises | Run it with |
| :-- | :-- | :-- |
| [001, X-band](../../config/scenario_001_fmcw_low_prf.toml): one site; this file is S1, one of three waveforms | 1, 2, 3, 4 | `uv run python scripts/run_scenario.py config/scenario_001_fmcw_low_prf.toml --scans 3` |
| [002, bistatic](../../config/scenario_002_bistatic_xband.toml): two sites | 1, 2, 3 | `uv run python scripts/run_scenario.py config/scenario_002_bistatic_xband.toml --scans 3` |
| [003, tracking](../../config/scenario_003_tracking.toml): detection and tracking | 5, 6 | `uv run python scripts/run_scenario.py config/scenario_003_tracking.toml --scans 3` |
| [004, keystone](../../config/scenario_004_keystone_k1.toml): a rocket that walks across range bins; this file is K1, one of three variants | 7, 8 | `uv run python scripts/run_scenario.py config/scenario_004_keystone_k1.toml --scans 3` |
| [005, leakage](../../config/scenario_005_static_leakage.toml): a noise radar that hears its own transmitter; this file is P1, one of three variants | 3, 4, 9 | `uv run python scripts/run_scenario.py config/scenario_005_static_leakage.toml --scans 3` |
| [006, parallel approaches](../../config/scenario_006_parallel_sweep.toml): two aircraft in one cell, received on a 16-channel array; this file is F3, one of three variants | 10 | `uv run python scripts/run_scenario.py config/scenario_006_parallel_sweep.toml --scans 3 --stop-after detect` |
| [011, terminal area](../../config/scenario_011_manoeuvre.toml): five manoeuvring aircraft, as a rotating radar's plots, tracked by an IMM | 6 | `uv run python scripts/run_scenario.py config/scenario_011_manoeuvre.toml --scans 3` |

## Where to go next

- Each function's docstring says what it takes and returns: `help(radar_forge.dsp)`.
- [`spec/`](../../spec/) holds the file formats (data-001), the tracking architecture
  (tracker-001) and the scenarios not yet built; where a page and a spec disagree, the spec wins.
- [`readability/own-rules.md`](../../readability/own-rules.md) explains the naming rules used above.
- Want an open problem? The [intern research tasks](../interns/README.md) build on these pages.
