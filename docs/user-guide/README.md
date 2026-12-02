# radar-forge user guide

This guide explains what each module of `radar_forge` does, the equations behind it, and
how to try it out. It is for anyone new to the library: new staff, interns and students who
know Python and NumPy and some signals. You don't need to have built a radar before.

Each page covers one stage of the chain below. Read them in order the first time, because each
stage uses what the one before it produced.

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

The top line of each box is the question that stage answers; the bottom line is the module that
answers it. `radar` appears in two boxes because it holds both the radar's description (the
box with dashed arrows, which the later stages read) and `Radar.geometry`, which measures each
target's route; `coordinates` turns latitude and longitude into the local frame it works in.

| Page | Modules | Read it to learn |
| :-- | :-- | :-- |
| [1. The radar and its link budget](01-radar-and-link-budget.md) | `constants`, `radar`, `propagation` (the radar equation, targets) | How much power comes back, how much noise it competes with, and the two limits (range and velocity) that decide what a radar can see |
| [2. Geometry and propagation](02-geometry-and-propagation.md) | `coordinates` (geodesy), `radar` (`Radar.geometry`), `propagation` | How a latitude and longitude become a range and an angle, and how a target's position and motion become a delay and a Doppler shift |
| [3. Waveforms and signals](03-waveforms-and-signals.md) | `signal` | The chirp, how range turns into a beat frequency, and how the library builds the complex samples a receiver records |
| [4. Range-Doppler processing](04-range-doppler-processing.md) | `dsp`, and `pipeline.range_doppler_product` | How two FFTs turn those samples into a map of range against velocity, what a taper costs, and how two PRFs undo folding |
| [5. Detection](05-detection.md) | `detection`, and `pipeline.scan_plots` | How CFAR decides which cells of the map hold a target, at a false-alarm rate you choose |
| [6. Tracking](06-tracking.md) | `tracking/`, and `scan_tracker.ScanTracker` | How plots, scan after scan, become tracks, and how to choose GNN, JPDA, MHT, PMBM or an IMM |

Every page has the same sections in the same order: what the stage does, a table of quantities
and equations with a worked value, how it works step by step, a short example to run, a
scenario to try it in, things that look like bugs but aren't, limits, and references.

## Conventions used on every page

- **SI units, with the unit in the name.** `range_m`, `carrier_frequency_hz`, `rcs_dbsm`. When a
  page says "range" it means metres.
- **Linear inside, decibels at the edge.** Every calculation is linear. Decibels appear only
  where a number enters or leaves the library, and the name says so (`gain_tx_dbi`,
  `noise_figure_db`).
- **East-north-up (ENU) coordinates**, centred on the receiver site (the radar's, monostatic): x is east, y is north, z is up.
  Azimuth is measured clockwise from north, and elevation up from the horizon.
- **Bistatic range, positive receding.** Range on a map or in a track is the route length
  $R_b = R_T + R_R$, twice the slant range for a monostatic radar, and its rate is its time
  derivative: a target moving away has a positive rate and a negative Doppler shift,
  $f_d = -\dot R_b / \lambda$ (`propagation.doppler_shift_hz`). Only a display halves a
  monostatic radar's values (`figures.display_axes`), and so do the stepper's CSVs.
- **Physical constants come from `radar_forge.constants`**: c is `SPEED_OF_LIGHT_MPS`,
  k is `BOLTZMANN_JPK`. Never type 3e8. It is 0.07 % high, which puts a target 70 cm out at
  1 km.
- **Data cubes are `(n_pulses, n_samples)`**: slow time (one row per chirp) on axis 0, fast time
  (samples within a chirp) on axis 1.

## Notation

Each symbol means the same thing on every page.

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
| $\mathrm{PRF}$ | chirp repetition frequency | Hz | `prf_hz` |
| $f_s$ | receiver sample rate | Hz | `sample_rate_hz` |
| $P_t$ | transmitted power | W | `transmit_power_w` |
| $G_t$, $G_r$ | transmit and receive antenna gain | linear | `gain_tx_linear`, `gain_rx_linear` |
| $\sigma$ | radar cross-section (RCS) | m² | `rcs_m2` |
| $F$ | receiver noise figure | linear | `noise_figure_linear` |
| $R$ | slant range, radar to target | m | `range_m` |
| $R_T$, $R_R$ | transmitter-to-target and target-to-receiver range | m | `range_tx_m`, `range_rx_m` |
| $R_b$ | bistatic range $R_T + R_R$, $2R$ monostatic | m | `bistatic_range_m` |
| $\dot R_b$ | bistatic range rate, positive receding | m/s | `bistatic_range_rate_mps` |
| $\beta$ | bistatic angle, at the target between the two sites | rad | `bistatic_angle_rad` |
| $\tau$ | route delay, $R_b / c$ | s | `delay_s` |
| $R_{\mathrm{period}}$ | range period: the bistatic range a map's range axis covers before it wraps, $c/\mathrm{PRF}$ pulsed, $c f_s/\alpha$ FMCW | m | `unambiguous_bistatic_range_m`, `range_period_m` |
| $v_{\mathrm{period}}$ | rate period, $\lambda\,\mathrm{PRF}$: the map's rate axis holds $(-v_{\mathrm{period}}/2, +v_{\mathrm{period}}/2]$ | m/s | `unambiguous_bistatic_range_rate_mps`, `rate_period_mps` |
| $f_d$ | Doppler shift | Hz | `doppler_hz` |
| $f_b$ | beat frequency after the FMCW deramp | Hz | `beat_frequency_hz` |
| $N$ | chirps in one burst, a coherent processing interval (CPI) | — | `n_pulses` |
| $P_{fa}$ | probability of false alarm | — | `pfa` |
| $\alpha_{\mathrm{cfar}}$ | CFAR threshold factor. The code's docstrings write it $\alpha$; the subscript keeps it apart from the sweep rate | — | `cfar_threshold_factor` |

A page may add a symbol of its own. When it does, it defines it in its own table.

Both periods are in route units, the whole width of the axis. Textbooks give the one-sided
monostatic limits instead, $R_{ua} = c/(2\,\mathrm{PRF})$ and $v_{ua} = \lambda\,\mathrm{PRF}/4$
of radial velocity: half of $R_{\mathrm{period}}$ for a pulsed radar, and a quarter of
$v_{\mathrm{period}}$. For scenario 001's S1, $v_{\mathrm{period}}$ is 30.5911 m/s, the map
holds ±15.2955 m/s, and a monostatic figure shows ±7.6478 m/s, which is the textbook's
$v_{ua}$. [Page 1](01-radar-and-link-budget.md) uses $R_{ua}$ and $v_{ua}$ once, to compare.

Each word below means one thing on every page and in the code's public names (a few private
and test names, and `report_probability`, wait for a later rename PR). The last column is the word a
MATLAB, Stone Soup, TI or radarsimpy reader would search for, and the traps where theirs
differs.

| Word | Meaning | Elsewhere |
| :-- | :-- | :-- |
| scan | One revisit of the scene: a full rotation, a full electronic scan pattern or, for a staring radar, one transmission of all its bursts. `[scans] scan_period_s` sets how often. A rotating radar's scan reaches the tracker in sectors ([page 6](06-tracking.md#how-a-scan-reaches-the-tracker)). "Frame" means only a coordinate frame | TI and radarsimpy: frame; MATLAB: update, and `IsScanDone` at the end of a rotation |
| burst | One coherent processing interval (CPI) at one PRF: a `[[burst]]` table, `n_pulses` long. "Dwell" is not used | MATLAB: CPI, and its dwell is the set of CPIs at one beam position, several to a scan; TI: burst of chirps |
| pulse, chirp | The repeated waveform unit, counted by `n_pulses`; a chirp is an LFM sweep, `chirp_duration_s` long | MATLAB `NumPulses`, `PulseWidth`, `SweepTime`; TI: chirp; radarsimpy `pulses` |
| detection | A CFAR cluster, in map cells (`detection.Detection`) | Not MATLAB's or Stone Soup's detection, which is our plot |
| plot | What reaches the tracker, in physical units, after dual-PRF pairing and unfolding (`pipeline.Plots`, `plot_simulator.PlotScan`) | MATLAB `objectDetection` and Stone Soup `Detection`; ASTERIX and surveillance radars: plot |
| measurement | A plot's vector and covariance inside the filter (`tracking.Scan`) | MATLAB's `Measurement` and `MeasurementNoise`; order differs: our spherical model reports range first, Stone Soup's `CartesianToElevationBearingRange` elevation, bearing, then range |
| figure | A picture (`figures.py`, `--no-figures`); "plot" is kept for the tracker's input | |
| range rate | The time derivative of a route's length, positive receding (`bistatic_range_rate_mps`) | MATLAB's range rate has our sign, but its "speed" is positive approaching; TI and radarsimpy: radial velocity, used here only for the halved monostatic display and `TargetGeometry.monostatic`'s one-way inputs; Stone Soup `CartesianToBearingRangeRate` |
| period (span in prose) | The whole width of a circular axis before a value folds: a map's unambiguous range or range rate, in route units, $R_{\mathrm{period}}$ and $v_{\mathrm{period}}$. The code names it `*_period_*`; the pages also say span | Most sources give the one-sided monostatic limits, c / 2 PRF and ±λ PRF / 4: see above |
| trajectory, track | The true path of a target (`trajectory.Arc`, or a CSV of fixes); a track is the tracker's estimate of it | MATLAB `waypointTrajectory`; Stone Soup: ground truth path |
| clutter density | False plots per unit of measurement space (`clutter_density`), never "clutter intensity". "Intensity" names only PMBM's Poisson birth and undetected intensities (`birth_intensity_per_scan`, `undetected_intensity`) and, on page 6, the process-noise intensity $q$ | MATLAB `ClutterDensity`; Stone Soup `clutter_spatial_density` |
| monostatic or bistatic | Spelled out; "geometry" where a noun is needed | MATLAB: `Mode` |
| geodetic | Latitude, longitude and height above the WGS-84 ellipsoid (`coordinates.geodetic_to_enu_m`) | pymap3d, MATLAB; NavPy and Stone Soup: lla |
| range, azimuth, elevation | Azimuth clockwise from north, elevation up from the horizon; `enu_to_range_azimuth_elevation_rad` returns range first | pymap3d `enu2aer` has the same azimuth but returns (azimuth, elevation, range); Stone Soup's bearing is `atan2(y, x)`, counter-clockwise from east |
| stage, the stepper | One named step of a scenario run, checked against its `[verify]` table; `radar_forge.verify` runs them | No library has one |

## Which scenario to try each page in

The scenarios in `config/` are complete, runnable set-ups built from these modules. Each is
a TOML file you can read and edit; its `[verify]` table says what a run must show. Each page of this
guide ends by sending you to one of them, with one setting to change and what to look for.

| Scenario | Pages it exercises | Run it with |
| :-- | :-- | :-- |
| [001, X-band](../../config/scenario_001_fmcw_low_prf.toml): one site, three waveforms | 1, 2, 3, 4 | `uv run python scripts/run_scenario.py config/scenario_001_fmcw_low_prf.toml --scans 3` |
| [002, bistatic](../../config/scenario_002_bistatic_xband.toml): two sites | 1, 2, 3 | `uv run python scripts/run_scenario.py config/scenario_002_bistatic_xband.toml --scans 3` |
| [003, tracking](../../config/scenario_003_tracking.toml): detection and tracking | 5, 6 | `uv run python scripts/run_scenario.py config/scenario_003_tracking.toml --scans 3` |
| [011, terminal area](../../config/scenario_011_manoeuvre.toml): five manoeuvring aircraft, as a rotating radar's plots, tracked by an IMM | 6 | `uv run python scripts/run_scenario.py config/scenario_011_manoeuvre.toml --scans 3` |

Set up once with `uv sync --extra dev --extra visualisation`. A run writes `runs/<name>/`; drop
`--scans` for the whole window, and add `--stop-after rd` to stop after a stage.

Want an open problem to work on? See the [intern research tasks](../interns/README.md). Each
page links to the tasks that build on it.

## Where to go next

- The module docstrings hold the full derivations, and every page links to them. In Python,
  `help(radar_forge.dsp)` shows one.
- [`spec/`](../../spec/) holds the file formats (data-001), the tracking architecture
  (tracker-001) and the scenarios not yet built; where a page and a spec disagree, the spec
  wins. A built scenario's numbers live in its TOML's `[verify]` table.
- [`readability/code.md`](../../readability/code.md) explains the naming rules used above.
