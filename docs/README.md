# radar-forge documentation

## User guide

New to the library? Start with the [**user guide**](user-guide/README.md). It explains each stage
of the radar chain, from geometry to tracks: what it does, a table of its quantities and
equations with worked values, an example to run, and a scenario to try it in.

1. [The radar and its link budget](user-guide/01-radar-and-link-budget.md)
2. [Geometry and propagation](user-guide/02-geometry-and-propagation.md)
3. [Waveforms and signals](user-guide/03-waveforms-and-signals.md)
4. [Range-Doppler processing](user-guide/04-range-doppler-processing.md)
5. [Detection](user-guide/05-detection.md)
6. [Tracking](user-guide/06-tracking.md)

Five more pages cover what only some radars need, and crowded scenes:
[7. Range migration](user-guide/07-range-migration.md),
[8. The data chip](user-guide/08-the-data-chip.md),
[9. Leakage cancellation](user-guide/09-leakage-cancellation.md),
[10. The receive array](user-guide/10-the-receive-array.md) and
[13. Many targets: multiple hypothesis tracking](user-guide/13-many-targets.md), with
[13b, its code](user-guide/13b-mht-in-the-code.md).

The guide's README holds the [notation and the glossary](user-guide/README.md#notation): one
symbol and one word per concept, the standard term where one exists. The [scenarios](#scenarios)
below are where you try each page out; the [intern research tasks](interns/README.md) are open
problems that build on these pages.

## Conventions

The rules for writing, code, tests, review and commits, and the checks that enforce them,
are the [readability plugin](https://github.com/nyuting/readability)'s, with this repo's [project file](../readability/project.md); [CLAUDE.md](../CLAUDE.md) summarises them.

## Getting started

- [CONTRIBUTING.md](../CONTRIBUTING.md) — setup, the development loop, what each hook does.
- [`src/radar_forge/dsp.py`](../src/radar_forge/dsp.py) — the style exemplar: related
  functions grouped, the page's path once, each relation and guard written once.
- [`src/radar_forge/constants.py`](../src/radar_forge/constants.py) — every physical
  constant, defined once. Import from here; never redefine, never hardcode.

## Design

- [`spec/data-001-formats.md`](../spec/data-001-formats.md) — the files a run writes.
- [`spec/tracker-001.md`](../spec/tracker-001.md) — the tracking architecture.

## Scenarios

A scenario is specified in `spec/` until it is built; then its TOML in `config/` carries its
acceptance numbers in a `[verify]` table and its spec is deleted. Run one with
`uv run python scripts/run_scenario.py config/<file>.toml --scans 3`, which writes
`runs/<file>/` and exits 1 if a check fails. The Labels column gives the variant names that
comments, tests and each TOML's `description` use (S1-S3 for 001, B1-B2 for 002, and so on).

| Scenario | TOML | Labels | Status |
| :--- | :--- | :--- | :--- |
| 001, X-band: trajectory to IQ to range-Doppler map, three ambiguity variants | `scenario_001_fmcw_low_prf.toml`, `scenario_001_fmcw_dual_prf.toml`, `scenario_001_pulsed_medium_prf.toml` | S1 `fmcw_low_prf`, S2 `pulsed_medium_prf`, S3 `fmcw_dual_prf` | Runs; checked by `[verify]` |
| 002, bistatic: the Raleigh-Durham transmitter received at the Duke receiver | `scenario_002_bistatic_xband.toml`, `scenario_002_bistatic_sband.toml` | B1 `xband`, B2 `sband` | Runs; checked by `[verify]` |
| 003, tracking: CFAR, association and tracking on 001 | `scenario_003_tracking.toml`, `scenario_003_tracking_dual_prf.toml`, `scenario_003_ukf_*.toml` | S1 and S3 of 001 (`ukf_*` also S2): the label of the waveform tracked | Runs; checked by `[verify]` |
| 004, keystone: a fast sounding rocket; range walk, Doppler spread and fold, corrected and estimated on a data chip | `scenario_004_keystone_k1.toml`, `scenario_004_keystone_k2.toml`, `scenario_004_keystone_k3.toml` | K1 `keystone_k1`, K2 `keystone_k2`, K3 `keystone_k3` | Runs; checked by `[verify]` |
| 005, leakage cancellation: a noise radar cancels its own leakage and near clutter | `scenario_005_static_leakage.toml`, `scenario_005_varying_clutter.toml`, `scenario_005_distorted_transmitter.toml` | P1 `static_leakage`, P2 `varying_clutter`, P3 `distorted_transmitter` | Runs; checked by `[verify]` |
| 006, parallel-approach DoA: two aircraft in one range-Doppler cell, a 16-channel receive array, coherent-pair DOA | `scenario_006_parallel_resolved.toml`, `scenario_006_parallel_subrayleigh.toml`, `scenario_006_parallel_sweep.toml` | F1 `parallel_resolved`, F2 `parallel_subrayleigh`, F3 `parallel_sweep` | Runs; checked by `[verify]` |
| [007, interference](../spec/scenario-007-interference.md): strong interferers against a weak target | none | none | Specified, not built |
| [008, STAP](../spec/scenario-008-stap.md): airborne clutter ridge | none | none | Specified, not built |
| [009, receiver chain](../spec/scenario-009-receiver-chain.md): front end, DDC, impairments | none | none | Specified, not built |
| [010, self-calibration](../spec/scenario-010-self-calibration.md): array perturbations | none | none | Specified, not built |
| 011a, terminal-area tracking: turns, crossings, clutter; IMM, JPDA, JIPDA, the plot simulator | `scenario_011_manoeuvre.toml`, `scenario_011_crossing.toml`, `scenario_011_terminal_dense.toml`, `scenario_011_iq_check.toml`, `scenario_011_iq_check_mean_shift.toml` (the same chain clustered by mean-shift mode) | V1 `manoeuvre`, V2 `crossing`, V4 `terminal_dense`, V5 `iq_check` and `iq_check_mean_shift` | Runs; checked by `[verify]` |
| 011b, track-oriented MHT and PMBM: the separation sweep | `scenario_011_cst_sweep.toml`; MHT and PMBM also score `scenario_011_crossing.toml` and `scenario_011_terminal_dense.toml` | V3 `cst_sweep` | Runs; checked by `[verify]` |
