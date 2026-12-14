# Data 001 — Files a run writes

## Read this first

This spec says what each file a scenario run writes holds, column by column, so you can read a
run's results in any tool without the code. Without it, a reader of `detections.csv` opens the
code to learn whether `range_m` is slant or bistatic range, which way a rate's sign runs, and what
an empty cell means. The idea: one format per data shape and the unit in every column name (§2).

> Status: schema version **2.0.0**, implemented. This is the contract for what the stepper
> (`radar_forge.verify`, run by `scripts/run_scenario.py`) writes into a run directory. Each
> stage writes its own files; each file's columns are the fields of the rows its stage builds.

`uv run python scripts/run_scenario.py config/<name>.toml` runs a scenario's named **stages**, each
a checked step, and writes their files into the **run directory** `runs/<name>/` (§4). The **schema
version** is semver (§7), in no file today; no test checks every column against §6.

**Edges:** every config on main lists its stages: with none, every stage runs, and `track`,
`leakage` and `doa` raise without their set-up; an unlisted stage writes nothing. A CSV with no rows
holds the header `scan` alone (§6). NaN and not applicable are both an empty cell (§5). A reader
ignores an unknown column and, once files carry the version, refuses an unknown major (§7).

Sections: §1 scope, §2 principles, §3 formats, §4 the run directory, §5 the conventions, §6 each
file's columns (§6.1-§6.9), §7 versioning, §8 decisions.

## 1. Scope

In scope: the files a scenario run writes, from truth to tracks and metrics, with their columns,
dtypes and units. Out of scope: the physics that produces the numbers (the scenario specs and the
code), real-time streaming, and the ASTERIX binary encoding (§6 borrows its vocabulary, not its
bytes).

## 2. Principles

1. **One format per data shape.** Nobody should have to ask which format a file is in.
2. **Units in every name.** `readability/code.md` §2 applies to column names as it does to
   parameters: `range_m`, `peak_power_w`, `azimuth_deg`.
3. **Linear on disk.** Stored quantities are linear SI. A `_db` column may sit beside its linear
   source but never replaces it. The `keystone`, `leakage` and `doa` stages' files break it: their
   `_db` columns have no linear source (data-002 §3.4 lists them).
4. **Floats round-trip.** Every float is written in its shortest exact representation (Python's
   `repr`), never a fixed `%.3f`, so a file read back equals what was written and two runs can be
   compared by hash. NaN is the exception: it is written as an empty cell (§5).

## 3. Which format for which data

| Data | Format | Why |
| :--- | :--- | :--- |
| Scenario, radar and waveform inputs | TOML | The project's configuration format, read with stdlib `tomllib` by `radar_forge/scenario.py` |
| Tables: trajectory, truth, detections, tracks, metrics | CSV (RFC 4180, UTF-8), one row per entity per scan | Opens in every tool including a spreadsheet; no dependency |
| Arrays: raw IQ | NumPy `.npz`, one file per scan | The core stack reads and writes it; no dependency |
| Run metadata and provenance | JSON | Machine output, not configuration; none written since 2.0.0 (§6.1) |
| Figures | PNG | For people, never parsed back; 2.0.0 dropped the MP4 movies (§7) |

## 4. The run directory

```text
runs/<name>/               # --out overrides it
├── truth.csv              # §6.4, geometry stage
├── iq_00000.npz …         # §6.7, iq stage, only with --save-iq
├── rd{suffix}_00000.png … # §6.8, rd stage, unless --no-figures
├── detections.csv         # §6.5, detect stage
├── tracks.csv             # §6.6, track stage
├── metrics.csv            # §6.9, track stage
├── track.png              # §6.8, track stage, unless --no-figures
├── migration.csv, keystone.png                 # keystone stage (scenario 004)
├── leakage.csv, cancellation.png               # leakage stage (005)
├── plots.csv, tracks.csv, gospa.csv, scene.png # multitarget stage (011), [sensor] runs only
└── doa.csv, doa.png                            # doa stage (006)
```

The `keystone`, `leakage`, `multitarget` and `doa` stages write their files, PNGs unless
`--no-figures`: `cancellation.png` and `doa.png` show scan 0, `cancellation.png` only for a target
on the lag window. §6 does not list their columns (data-002 §3.4 does, for 3.0.0). The run's checks
and measured values are printed, and returned by `verify.run` as a `Report`; they are not written.

To add a stage, write `verify/<stage>.py` with `verify/stepper.py`'s `stage` and `write_csv`, and
give it one import line and one `__all__` entry in `verify/__init__.py`, whose import order is the
run order. Its PR adds its files to §4 and §6 and raises the minor version (§7; architecture-002 §4).

## 5. Conventions every file shares

| Topic | Convention |
| :--- | :--- |
| **Time** | `time_s` is seconds on the trajectory files' own time base, float64, monotonic within a file but for `multitarget`'s `gospa.csv` and `tracks.csv`, which repeat the scans tracker by tracker: every target's file and the scan times share it, and a file is never rebased to its first fix. There is no absolute epoch and no `time_utc` |
| **Scan** | `scan` is a zero-based integer counting revisits of the scene: a full rotation, a full electronic scan pattern or, for a staring radar, one transmission of all its bursts (TI and radarsimpy say *frame*). With `time_s` it is the join key across files, but for `multitarget`'s `tracks.csv` and `plots.csv`, whose `time_s` is each track's or plot's own, and `migration.csv`, which has no `time_s` (§4). A *burst* is one coherent processing interval inside a scan |
| **Frames of reference** | Geodetic WGS-84 → ECEF → local ENU tangent plane, per `radar_forge/coordinates.py`. The ENU origin is the receiver site, which is the radar's when monostatic |
| **Angles** | `azimuth_deg` is a compass bearing from true north, increasing clockwise; `elevation_deg` is up from the local horizontal. Radians inside the library, degrees in files, but for `multitarget`'s `turn_rate_radps` (§6.6) |
| **Range and range rate** | **Range rate is the time derivative of range, positive receding; Doppler = -rate/wavelength.** `range_m` is the slant range for a monostatic radar and the bistatic range `R_T + R_R` (`bistatic_range_m`) for a bistatic one, and its rate is `bistatic_range_rate_mps = d(bistatic_range_m)/dt`, so `doppler_hz = -bistatic_range_rate_mps / wavelength_m`. The range-Doppler axes and the tracker's state carry bistatic range and rate; the files of a monostatic run halve both and name them `range_m` and `range_rate_mps` (`figures.display_axes`), and a bistatic run writes `bistatic_range_m` and `bistatic_range_rate_mps`. Every rate column follows it |
| **Units** | The `code.md` §2 suffix table. Compound units: `_m2`, `_m2ps2`, `_mps2` |
| **Identifiers** | `track_id` is an integer, never reused. `detection_id` is an integer unique within a scan, so `(scan, detection_id)` is the detection key |
| **Vocabulary** | A *detection* is a CFAR cluster of cells in one burst's range-Doppler map (`radar_forge.detection.Detection`); `detections.csv` holds each in physical units beside its map indices. A *plot* is what reaches the tracker, after dual-PRF pairing and unfolding (`pipeline.Plots.accepted`; `multitarget`'s `plots.csv`). A *track* is a filtered state built from plots over scans |
| **Missing values** | An empty cell means not applicable, not yet known (an unfolded rate before a fold is selected) or computed and invalid (a leakage floor for a target off the lag window): `stepper.write_csv` writes every float `NaN` as an empty cell, so a file cannot tell them apart. The owner decides whether files keep this or `write_csv` writes `NaN` apart; data-002's edges paragraph assumes `NaN` is distinct, so the answer settles both |
| **Booleans** | `0` / `1` |
| **Enumerations** | Lowercase ASCII: `tentative`, `confirmed`, `coasting`, `deleted`; `accepted`, `missing_pair`, `ambiguous_pair`, `unresolved_rate` |
| **Array axis order** | The library's in-memory order from `code.md` §3.1: slow time before fast time, receive channels last |

## 6. File specifications

Columns are written in the order listed; readers select them by name. The "Req." column says when
a column is present: **R** always, **B** bistatic runs only, **A** with a `[receive_array]`. `<range>` and `<rate>` stand for
`range_m` and `range_rate_mps` in a monostatic run (halved) and `bistatic_range_m` and
`bistatic_range_rate_mps` in a bistatic one (§5). `stepper.write_csv` takes the header from the
first row's keys, in the stage's order, or `scan` alone for no rows, whatever the file (so a
`metrics.csv` with no rows has a column it never has otherwise); it writes no dtypes.

### 6.1 Run metadata

Not written since 2.0.0. The scenario file and the stepper's printed report say what was run; a
`metadata.json` manifest returns when a consumer needs one.

### 6.2 Scenario input

The scenario that was run is `config/<name>.toml`. Its schema is whatever `radar_forge/scenario.py`
parses; this document does not restate it, because that loader is the single definition of what a
scenario file may contain.

### 6.3 Trajectory input

A CSV, one row per fix, read by `radar_forge/scenario.py`: `time_s` (s), `latitude_deg` and
`longitude_deg` (WGS-84), and optionally `altitude_m` (above the ellipsoid; otherwise the
`[[target]]`'s `altitude_m` holds for every fix). Times must increase strictly, and are read
as written: two targets' files on one clock play in step, and `[scans].start_time_s` is on it too.

### 6.4 `truth.csv`

One row per target per scan, a constructed `[second_aircraft]` included: the true, unfolded
geometry.

| Column | dtype | Unit | Req. | Meaning |
| :--- | :--- | :--- | :--- | :--- |
| `scan`, `time_s` | int, float64 | —, s | R | |
| `target` | string | — | R | The `[[target]]` name |
| `<range>` | float64 | m | R | Route length R_T + R_R, halved monostatic |
| `<rate>` | float64 | m/s | R | Its time derivative, positive receding, halved monostatic |
| `azimuth_deg`, `elevation_deg` | float64 | deg | R | True-north clockwise, from the receiver |
| `range_tx_m`, `range_rx_m` | float64 | m | B | Transmitter to target, target to receiver |
| `bistatic_angle_deg` | float64 | deg | B | Angle at the target between transmitter and receiver |
| `direction_cosine_x` | float64 | — | A | Direction cosine along the array's x axis (right of boresight) |
| `azimuth_boresight_deg` | float64 | deg | A | Cone angle from boresight towards +x, asin(u): what a linear array measures |

### 6.5 `detections.csv`

One row per detection per scan, every burst's. The vocabulary follows the ASTERIX CAT048 target
report; the units are SI.

| Column | dtype | Unit | Req. | Meaning |
| :--- | :--- | :--- | :--- | :--- |
| `scan`, `time_s` | int, float64 | —, s | R | |
| `detection_id` | int | — | R | Unique within the scan; `pipeline.Plots` row order |
| `burst_index` | int | — | R | The burst whose map the detection came from |
| `status` | enum | — | R | `accepted` (reaches the tracker from burst 0) or, for a dual-PRF pair, `missing_pair`, `ambiguous_pair`, `unresolved_rate` |
| `<range>` | float64 | m | R | Power-weighted centroid range, folded if the map folds |
| `<rate>_folded` | float64 | m/s | R | Rate as read off the map, folded into its rate period (λ PRF, the rate axis's whole width, bistatic; halved in a monostatic file); never empty |
| `<rate>` | float64 | m/s | R | Unfolded rate: an accepted pair's, or the map's reading where half its rate period exceeds `[detection] max_bistatic_range_rate_mps`, both bistatic, so a monostatic file's halved rates do not enter the test; empty otherwise, so on every `unresolved_rate` row |
| `rate_index`, `range_index` | float64 | bins | R | Fractional centroid indices into the burst's map |
| `sigma_range_m`, `sigma_rate_mps` | float64 | m, m/s | R | A bin over √12, halved monostatic; these names in a bistatic run too |
| `peak_power_w` | float64 | W | R | Peak cell of the cluster |
| `n_cells` | int | — | R | Cells in the cluster |
| `pair_id` | int | — | R | The same integer, unique within the scan, on both detections of a dual-PRF pair; empty otherwise |
| `unfolded_<range>` | float64 | m | R | The range a dual-PRF pair agrees on (`dsp.unfold_range_dual_prf`), on both its rows, `unresolved_rate` ones too; empty unpaired |

### 6.6 `tracks.csv`

One row per track per scan, tentative and coasting tracks included, and a deleted track once. The
vocabulary follows the ASTERIX CAT062 system track. The state is range and rate. This is the
`track` stage's file; `multitarget`'s `tracks.csv` has its own columns, among them `tracker` and
the state by layout name, and no covariance (data-002 §3.2 merges the two).

| Column | dtype | Unit | Req. | Meaning |
| :--- | :--- | :--- | :--- | :--- |
| `scan`, `time_s` | int, float64 | —, s | R | |
| `track_id` | int | — | R | |
| `status` | enum | — | R | `tentative`, `confirmed`, `coasting` or `deleted` |
| `<range>`, `<rate>` | float64 | m, m/s | R | The state; range wrapped into the map's span |
| `var_range_m2`, `var_rate_m2ps2` | float64 | m², m²/s² | R | Covariance diagonal in the file's units, quartered monostatic; these names in a bistatic run too |
| `cov_0_1` | float64 | m²/s | R | Covariance off-diagonal, quartered monostatic |
| `nis` | float64 | — | R | Normalised innovation squared of this scan's update; empty otherwise |
| `n_hits`, `n_misses_in_a_row` | int | — | R | |
| `detection_id` | int | — | R | The detection the track took or was born from this scan; empty on a miss |

### 6.7 `iq_NNNNN.npz`

One compressed NumPy archive per scan (`np.savez_compressed`), with one array per burst named
`burst0`, `burst1`, … Each array is `(n_pulses, n_samples)` complex128 in `sqrt(W)`, so `|a|²` is
watts, with a trailing channel axis under a `[receive_array]`. The bursts of a dual-PRF run
differ in shape, and a noise burst's sent code is not saved. The archive carries no axes or units:
the scenario file defines them. Raw IQ is by far the largest output and is regenerable from the
scenario file and seed. Nothing in the library reads it back.

### 6.8 Figures

`rd{suffix}_NNNNN.png`, one per scan and burst, where `suffix` is empty for a single burst and
`_burst{i}` for each burst of a multi-burst run, and one `track.png`. They are decibel renderings
for people, and nothing reads them back.

### 6.9 `metrics.csv`

Tidy and long, one row per metric per target's primary track: the track that has the target as its
nearest, in range the short way round the map's range period, in the most confirmed or coasting
scans. A tie goes to the track whose first such scan came first. The unit is in each metric's name.

| Column | dtype | Req. | Meaning |
| :--- | :--- | :--- | :--- |
| `metric` | string | R | `<range>`'s `_rmse_m` (`range_rmse_m` monostatic, halved), `<rate>`'s `_rmse_mps`, `nees_fraction` (scans inside χ²₂'s 95 % interval), `confirmation_latency_scans` |
| `target`, `track_id` | string, int | R | |
| `scan_start`, `scan_end` | int | R | The inclusive scan window the metric covers |
| `value` | float64 | R | |

## 7. Versioning

- The schema version is semver, stated at the top of this document.
- **Minor**: add a column or key. **Major**: rename, remove, re-type, re-unit or re-sign anything.
- Readers select columns by name, ignore unknown ones, read any minor or patch of a major they
  know, and refuse an unknown major once files carry the version (data-002 brings it back).

| Version | Change |
| :--- | :--- |
| 1.0.0 | First proposal |
| 1.1.0 | `detections.csv` adds `burst_index`, `status`, `pair_id`; `metadata.json` `tracking` adds `range_period_m`, `unused` |
| 1.2.0 | `detections.csv` adds `range_unfolded_m` |
| 2.0.0 | Range and rate are bistatic, positive receding, halved and renamed in monostatic files (§5); new `truth.csv`, `detections.csv`, `tracks.csv` and `metrics.csv` columns; `range_unfolded_m` → `unfolded_<range>`; `metadata.json` and movies dropped; runs under `runs/` |

## 8. Decisions

Decisions the code follows, moved here from the retired structure spec.

### D1 — The path set is the backend contract

A propagation backend returns `PropagationPaths` (delay, Doppler, complex amplitude, angles of
arrival and departure, bounce count), never baseband. `radar_forge/signal.py` turns any path set into
samples, so waveform changes live in one place and backends compare on identical geometry.

### D5 — Velocity sign

Range rate is the time derivative of range, positive receding, in the code and in every file
(§5). Doppler is `-rate/wavelength`, written once in `propagation.doppler_shift_hz`.

### D6 — The path set covers bistatic geometry unchanged

`delay_s·c` is `bistatic_range_m` (`2R` monostatic), and Doppler is `-bistatic_range_rate_mps/λ`.
Each relation is written once for monostatic and bistatic alike; the two legs are geometry and
belong to the radar, not the path set.

### D7 — One pipeline for either geometry

One `Radar(transmitter, receiver, tx_site, rx_site=None)`, where `rx_site` of `None` means
monostatic: zero baseline, nothing raises. Consumers take one type with no `bistatic_*` twins, and
a scenario file selects the geometry by the presence of a receiver site table.

## References

- EUROCONTROL, *ASTERIX Category 048: Monoradar Target Reports*, and *Category 062: SDPS Track
  Messages*. https://www.eurocontrol.int/asterix
- Y. Shafranovich, *Common Format and MIME Type for CSV Files*, RFC 4180, 2005.
- ISO 8601-1:2019, *Date and time: representations for information interchange*.
- M. A. Richards, *Fundamentals of Radar Signal Processing*, 2nd ed., McGraw-Hill, 2014 (the radar
  data cube and its slow-time and fast-time axes).
- Y. Bar-Shalom, X. R. Li and T. Kirubarajan, *Estimation with Applications to Tracking and
  Navigation*, Wiley, 2001, §5.4 (NIS and NEES).
- `readability/code.md` §2, §3.1; `readability/test.md`.
