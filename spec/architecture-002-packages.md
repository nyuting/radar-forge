# Architecture 002 — The package layout for specs 007–022

## Read this first

This spec says where every name goes and in what order the specs build. Specs 007–022 and data-002
add about 45 modules to a flat package and widen files past rule R10's limit (warn past 500 lines,
fail past 800). So six refactor PRs, maths unchanged, land before the specs that need them: PRs 1
and 2 move names into packages by domain; PRs 4–7 split five of the widened files, `settings.py`,
`scenario.py`, `pipeline.py`, `signal.py`, `figures.py`. PR 3 split `tracking/models.py` into
`motion.py` and `measurement.py` and landed with the Phase 5 clarity pass (`12c6fc8`). The size
ledger in §4 keeps every module under 800 and gives the closest, `signal.py` ≈ 780 and
`tracking/tracker.py` ≈ 760, its *relief*: the further split that keeps it under. A refactor PR's
reviewer checks:

- **Same numbers**: `make check` passes before and after with the same test count; no `[verify]`
  value or golden file (`tests/data/golden/`) changes.
- **Same names**: spelling and signature unchanged, but for PR 1's one renamed keyword (the only
  test edit besides imports); no alias stays at an old path, so a stale import fails at once.

The build order, where an *order* is a row of §4's table, specs that may build in parallel:
1. refactor PRs 1 and 2, then orders 1–4 (specs 007–016), with PR 4 inside order 1;
2. PRs 5–7, then orders 5–8: 017, data-002, 018, 019 in turn, and 010b, 020, 021, 022 at any point;
3. order 9, last: the second PRs of 016 and 008.

**Status:** not yet built; specs 007–022 and data-002 cite it; 008's second PR removes this spec and
any CLAUDE.md line naming it.

**Edges:** a spec needing a function a later spec specifies creates it in its own PR, to that spec's
contract and tests (§4). A PR adding a `FINGERPRINT` column (a summary value in
`tests/data/golden/fingerprints.csv`) rebases on the last that did and regenerates once, never in a
refactor PR. A file an R10 re-count (§4) finds past 800 takes its ledger row's relief; where the row
names none, the owner rules.

## 1. Target tree

Modules new, moved or widened after the clarity pass; brackets name the specs that create or widen
each, ≈ N its final count where §4's ledger gives none. The rest keeps its place: `constants`,
`coordinates`, `radar`, `signal`, `dsp`, `detection`, `datachip`, `migration`, `scenario`,
`pipeline`, `scenario_tracker`, `clustering`, `verify/stepper.py` and the rest of `tracking/`.

```text
radar_forge/
  array/
    geometry.py        from array.py: geometry, directions, steering vectors (+ 008, 018, 016)
    pattern.py         new: array factor, beam pattern, beamwidths, sidelobes      (008)
    beamforming.py     from array.py: conventional, MVDR, apply, beam power (+ 013, 016, 008)
    doa.py             from doa.py, names unchanged                         (+ 008, 022)
    spectra.py, coarray.py, likelihood.py   008 splits doa.py into it and these (008; + 021)
    sparse.py          new: l1, OMP, SBL, atomic norm                       (022) ≈ 430
    stap.py            new (014)
    impairments.py     new (015, + 016)
    calibration.py     new (015, + 016): pilot estimators, FIM, NonIdentifiableError
    self_calibration.py  new: M1–M3 and estimate_attitude (016)
    manifold.py        new (016)
  adaptive/
    covariance.py      from array.py: sample covariance, smoothing, FB    (+ 007, 022)
    cancellation.py    today's clutter.py, maths unchanged                (+ 010a, 010b)
    carrier.py         new: ofdm_carrier_cancel                            (019) ≈ 110
    recursive.py       new: rls_cancel, lattice_cancel                     (010b) ≈ 250
    detectors.py       new: AMF, Kelly, ANMF and their false-alarm functions        (007)
    lms.py             new: fast block LMS                                         (010a)
  propagation/
    free_space.py      today's propagation.py                         (+ 013, 009, 018)
    parabolic_equation.py  new: split-step PE, refractivity, ground, terrain      (009)
    refraction.py      new: P.453-14 N and n, effective radius, horizon (009's amendment) ≈ 150
    multipath.py       new: sea water, Fresnel, roughness, divergence, image (021) ≈ 320
  clutter.py           new, flat: compound-Gaussian and amplitude laws (007); Ward (014)
  interference.py      new: one-way noise interferers                             (013)
  front_end.py         new: real-IF front end, DDC, polyphase decimation          (015)
  raspnet.py           new: optional RASPNet loader, reads only                     (014)
  waveforms.py         from signal.py (PR 6), + OFDM, FM, DSSS, reconstruction (019) ≈ 410
  standard_waveforms.py  new: StandardWaveform, STANDARD_WAVEFORMS (019) ≈ 330
  rcs.py, swerling.py  new: canonical RCS (017); Marcum Q, Pd, required SNR (009; + 017) ≈ 170, ≈ 260
  recording.py         new: read_iq, write_iq, RecordingMetadata; does I/O  (018) ≈ 220
  simulate/
    iq.py              from pipeline.py (PR 5): a scan's IQ samples (+ 008, 010b, 019, 021, 018)
    plot.py            plot_simulator.py (PR 2), + observe, Observation, false_alarm_density (012)
  settings/            from settings.py (PR 4): core, array, tracking, environment
  figures/             from figures.py (PR 7): one module per figure family
  trajectory.py        Trajectory widened to 3-D (climb rate, Singer legs), Leg's new fields  (012)
  tracking/
    motion.py          + Singer (012), + 020
    particle.py        new: particle banks, resampling, Rao-Blackwellised (020)
    record.py          new: AssociationRecord, the per-batch association record (data-002)
  verify/              one file per stage, named for the stage it registers:
    nulling.py (013), stap.py (014), front_end.py (015), self_calibration.py (016), array_pattern.py
    and snapshot_doa.py (008), propagation.py (009), adaptive_detection.py (007),
    track_consistency.py (012); standard_waveforms.py (019), particle_filter.py (020),
    pulsed_detection.py (017), wideband_array.py (008) and attitude.py (016), height_finding.py
    (021), sparse_doa.py (022), recording.py (018), each ≈ 260–380 (self_calibration.py ≈ 450: three
    variants, three CSVs and a figure); leakage.py widened (010a, 010b); record_rows.py, the shared
    record and covariance-column builders (data-002)
```

Packages by domain beat a flat directory: a reader finds a function by what it computes.
`clutter.py` stays outside `adaptive/` because it models the scene, not the processing; each stage
gets its own `verify/` file, not a shared one, so a scenario PR edits no sibling's. A package's
`__init__.py` re-exports nothing, as in `tracking/`, so each name has one path
(`radar_forge.array.beamforming.mvdr_weights`); `radar_forge/__init__.py` keeps its 38 names. Tests
stay flat (`tests/test_<module>.py`, `tests/tracking/`), not mirroring packages: a moved test is
renamed.

## 2. Move table

Built from `__all__` at `12c6fc8`. Every name of `array.py`, `clutter.py`, `doa.py`,
`propagation.py` and `plot_simulator.py` moves; in PRs 1 and 2 no other `__all__` changes.

| Old module | Names | New module | Renamed in the refactor | Changed later by 008's PR |
| :--- | :--- | :--- | :--- | :--- |
| `array.py` | `ArrayGeometry`, `uniform_linear_array`, `subarray`, `is_centro_symmetric`, `enu_to_array_frame`, `steering_vectors`, `rayleigh_width`, `direction_cosine`, `offset_direction_cosine` | `array/geometry.py` | none | `is_centro_symmetric` built on 008's new `exchange_permutation` |
| `array.py` | `conventional_weights`, `mvdr_weights`, `apply_weights`, `beam_power` | `array/beamforming.py` | none | none |
| `array.py` | `sample_covariance`, `spatial_smoothing`, `forward_backward_average` | `adaptive/covariance.py` | none | becomes `forward_backward_average(covariance, permutation)`; until then the refactor keeps `geometry` and imports `is_centro_symmetric` inside the function (007 §3.6.2) |
| `doa.py` | `COVARIANCE_KINDS`, `DOA_LABELS`, `DOA_METHODS`, `CovarianceKind`, `DoaEstimate`, `DoaMethod`, `bartlett_spectrum`, `capon_spectrum`, `crb_deterministic`, `deterministic_ml`, `esprit`, `estimate_doa`, `iaa_spectrum`, `is_resolved`, `label_parts`, `monopulse_direction_cosine`, `monopulse_ratio`, `music_spectrum`, `resolution_snr_db`, `root_music`, `spice_spectrum`, `steering_derivative_u`, `steering_u` | `array/doa.py` | none | split: spectra and `estimate_n_sources` to `array/spectra.py`, co-array functions to `array/coarray.py`, `deterministic_ml`, `crb_deterministic`, `resolution_snr_db` and `alternating_projection` to `array/likelihood.py` (008 §5); the rest stays |
| `clutter.py` | `CancellationResult`, `cancel`, `cancellation_depth_db`, `delay_basis_gram`, `distortion_fraction_linear`, `doppler_notch_response_linear`, `expected_cancellation_depth_db`, `fill_notch`, `least_squares_cancel`, `ls_cancel`, `ls_cancel_batched`, `ls_cancel_sliding`, `ls_weights`, `parallel_hammerstein_basis`, `wiener_smi` | `adaptive/cancellation.py` | keyword `diagonal_loading` → `diagonal_loading_fraction` on `ls_weights`, `least_squares_cancel`, `ls_cancel`, `ls_cancel_batched`, `ls_cancel_sliding`; `settings.CancellationSettings.diagonal_loading` and the TOML key `[cancellation] diagonal_loading` the same (no shipped TOML sets it) | none |
| `propagation.py` | `PointTarget`, `PropagationPaths`, `bistatic_range_from_delay_m`, `bistatic_range_rate_from_doppler_mps`, `dbsm_to_m2`, `disturbance_paths`, `doppler_rate_hzps`, `doppler_shift_hz`, `leakage_paths`, `line_of_sight_paths`, `m2_to_dbsm`, `path_amplitude_linear`, `propagation_delay_s`, `propagation_phase_rad`, `received_power_w`, `static_clutter_paths`, `swerling_rcs_m2`, `wavenumber_radpm` | `propagation/free_space.py` | none | none |
| `plot_simulator.py` (PR 2) | every name, the whole module | `simulate/plot.py` | none | none |
| `pipeline.py` (PR 5) | `synthesise`, the scan IQ record and the scan generator (`ScanIq`, `scan_iq`) | `simulate/iq.py` | none | none |
| `signal.py` (PR 6) | `lfm_chirp`, `noise_waveform`, `cubic_amplifier` | `waveforms.py` | none | none |

PRs 1 and 2 change the imports, not the names, of `__init__.py`, `datachip.py`, `dsp.py`,
`migration.py`, `pipeline.py`, `scenario.py`, `settings.py`, `signal.py` and
`verify/{chain,doa,leakage,stepper}.py`. PR 4 adds `scenario_tracker.py`, `verify/keystone.py`
(which PR 5 edits again) and the `TYPE_CHECKING` settings imports of `adaptive/cancellation.py` and
`propagation/free_space.py`.

## 3. The refactor PRs

Each PR is a `refactor(...)` with the maths unchanged, reviewed against the checks in
[Read this first](#read-this-first). R11: only its listed modules do I/O, log or time.

| PR | Lands before | Moves | Tests renamed | Also updates |
| :--- | :--- | :--- | :--- | :--- |
| 1. `refactor(adaptive): covariance and cancellation` | PR 2, which then moves what is left of `array.py` | `array.py`'s three covariance functions to `adaptive/covariance.py`; `clutter.py` to `adaptive/cancellation.py`; the loading keyword rename | `test_clutter.py` → `test_cancellation.py`; the covariance tests of `test_array.py` → `test_covariance.py` | the imports of `pipeline.py` and `verify/{leakage,chain,stepper}.py` (cancellation) and of `doa.py` and `verify/doa.py` (covariance); `settings.py`; the `clutter` line of the `radar_forge` docstring. Frees the name `clutter.py` for spec 007's new module of clutter laws (§1) |
| 2. `refactor: array, propagation and simulate packages` | every scenario PR | the rest of `array.py` to `array/geometry.py` and `array/beamforming.py`; `doa.py` to `array/doa.py`; `propagation.py` to `propagation/free_space.py`; `plot_simulator.py` to `simulate/plot.py` | `test_array.py` → `test_geometry.py`, `test_beamforming.py`; `test_propagation.py` → `test_free_space.py`; `test_plot_simulator.py` → `test_simulate_plot.py`; `test_doa.py` keeps its name | the imports of `plot_simulator.py`'s users (`scan_tracker.py`, `scenario.py`, `settings.py`, `trajectory.py`, `verify/multitarget.py`, `_periodic.py` and `tracking/__init__.py` docstrings); CLAUDE.md's two "Where things are" tables (the style exemplar becomes `propagation/free_space.py`) and its `propagation.doppler_shift_hz` line; the module paths named in `README.md`, `docs/README.md`, `readability/{code,review,test}.md`, `docs/interns/` and `docs/user-guide/{README,01-*,02-*,03-*,04-*,06-*}.md` (PR 1 updates its own) |
| 4. `refactor(scenario): settings and loaders by domain` | the first scenario PR that would take `settings.py` or `scenario.py` past 800: about the fifth of order 1 (the five take `scenario.py` to ≈ 830) | `settings.py` to `settings/{core,array,tracking,environment}.py`, by domain rather than one module per spec, so a table's settings sit beside its neighbours' and each module stays under 500; each optional table's reader from `scenario.py` beside its settings | `test_settings.py` rows by domain, if any | `scenario.py` keeps the required tables, the dispatch and every file read (trajectory and terrain CSVs: R11) |
| 5. `refactor(pipeline): IQ simulation out` | 017, the first of order 5, which every later spec widening `pipeline.py` follows; §4's ledger gives its unsplit counts | §2's row: IQ simulation to `simulate/iq.py` | its rows of `test_pipeline.py` → `test_simulate_iq.py` | `pipeline.py` keeps map axes, products, detection and pairing; the tracking driver is already in `scenario_tracker.py` |
| 6. `refactor(signal): waveforms` | 017 | §2's row: the three generators to `waveforms.py` | their rows of `test_signal.py` → `test_waveforms.py` | 019 and 018 build on it |
| 7. `refactor(figures): by family` | 017 | `figures.py` to a `figures/` package: chain maps, arrays, tracking, propagation and cancellation | none | R11's list names the package |

## 4. Build order

Specs are numbered in dependency order; specs on one line may build in parallel. In 007, 008, 010,
016 and 022 a seed's second element is the spec's former number (`default_rng([seed, 14, scan])` in
007), so renumbering moved no draw; 012, 017 and 020 number their streams.

| Order | Specs | Needs |
| :--- | :--- | :--- |
| 1 | 007 clutter and detection; 008 arrays (first PR); 009 propagation; 010a FBLMS; 012 trajectories | the refactor PRs only. 010a needs PR 1's `adaptive/cancellation.py`; 008 uses 007's `toeplitz_average` and creates it to 007 §3.6.2's contract if it builds first |
| 2 | 013 interference | 008's `array/pattern.py`; 007's `orthogonal_projector`, `dominant_subspace`; 009's `swerling.py` and `one_way_received_power_w` |
| 3 | 014 STAP; 015 receiver chain | 014: 013's `AdaptiveWeights` and `training_snapshots`, 007's `clutter.py`. 015: 008 for the beam metrics it quotes |
| 4 | 016 self-calibration (first PR, with `estimate_attitude`) | 013 (D16, `array/beamforming.py`) and 015 (`array/impairments.py`, `array/calibration.py`) |
| 5 | 017 pulsed detection | PRs 5–7; 009's `swerling.py` |
| 6 | data-002 records | 017 (`_threshold_every_cell`'s per-cell noise and `_threshold_factor_per_cell`, which 017 rewrites) |
| 7 | 018 recorded IQ | 017 (rebased: `signal.py`, `pipeline.py`); data-002; 009's amendment (`refractive_index_linear`) |
| 8 | 019 standard waveforms | 018; PR 6 |
| 5–8 | 010b after 010a; 020 after 012; 021 after 008 and 009; 022 after 007 and 008 | as named; 020 also after data-002 when it can (`hit_bits`) |
| 9 | 016's second PR (016's attitude scenes R1 and R2); 008's second PR (008's wideband scenes W1 and W2), last | 016: 008's first PR and 018 (`array_frame_to_enu`). 008: 017, 018 and 019 (`signal.py`, `simulate/iq.py`) |

**References to built scenarios**, whose specs now live in the code. "Scenario-006 D13" (the array
frame, steering vector `exp(+j 2 pi p.u / lambda)`, weights applied as `w^H x`) is the docstring of
`steering_vectors`, of `apply_weights` and of `array.py`, which PR 2 splits into `array/geometry.py`
and `array/beamforming.py`. "D14", the snapshot from a data chip's peak cell, is `verify/doa.py`.
"Scenario-006 §3.1", the 20 dBi channel, and "scenario-001 §3.1, §2.1", the sites and the S1–S3
radars, are their configs. "§3.5", delay, phase and Doppler, is `propagation/free_space.py` and
CLAUDE.md's "Facts no check catches".

**Shared files.** A PR that adds an output file edits `spec/data-001-formats.md` and raises its
schema by one minor version at merge; specs name files, not data-001's sections. A `FINGERPRINT`
column follows the opening's Edges line. Each PR re-counts against R10, after merging main, the
files several specs widen: `settings/`, `scenario.py`, `figures/`, `pipeline.py`, `simulate/iq.py`,
`signal.py`. R11's I/O list becomes `scenario`, `pipeline`, `figures/`, `verify/`, 014's `raspnet`
(MAT, HDF5) and, from 018, `recording`; 014 and 018 each edit `readability/check_code.py` and
CLAUDE.md's R11 line. Every other new module, `simulate/iq.py` included, does no I/O.

**Shared functions that cross the order**, and the PR that creates each:
- `swerling.py` (017 §3.5, D78), needed by 009 and 013: 009's PR creates `marcum_q`,
  `probability_of_detection` and `required_snr_linear` with 017's A1–A3 and closes CLAUDE.md's
  "No function yet: Pd"; 017's PR adds `albersheim_snr_db` and `shnidman_snr_db`.
- `one_way_received_power_w`, specified in 013 §3.5 and widened by 009 with
  `propagation_factor_linear`: 009's PR creates it with 013's A27; 013's PR adds the path loss,
  `free_space_path_loss_linear` and its `_db` twin, and `one_way_range_m`, with A26, A28 and A29.
- `stream_baseband(lead_in_samples=)` (019 D60), needed by 018's injection edge rule: 018's PR
  creates it with 019's A1–A3; 019's PR consumes it.
- `ofdm_carrier_cancel` goes to `adaptive/carrier.py` from 019's PR, whichever of 019 and 010b
  lands first, as it would take `adaptive/cancellation.py` past 800; the next addition there after
  010b moves `training_weights` and `apply_cancellation` (≈ 90 lines) to `adaptive/training.py`.
- `TrackBank.hit_bits` and `.deletion_cause` come with data-002; whichever of data-002 and 020
  merges second adds both to `ParticleBank`.

**Size ledger.** "Before" is `wc -l` at `12c6fc8` plus what orders 1–4 add (the specs in
brackets); "Phase 6" is everything after order 4; "est." marks a count no spec gives. In brackets
008 and 016 mean their first PRs, among the adds their second. Unlisted, under 650 after every
spec: `verify/stepper.py`, `verify/doa.py`, `tracking/{filters,lifecycle}.py`, `simulate/plot.py`
at ≈ 560 after 012, and two no spec edits: `datachip.py` 592, `tracking/association.py` 631.

| Module | Before | Phase 6 adds (spec: lines) | After | Note |
| :--- | ---: | :--- | ---: | :--- |
| `settings/` and `scenario.py` | ≈ 900 and ≈ 915 unsplit | 019: 85, 020: 60, 010b: 42, 017: 55, 015: 51, 014: 40, 016's and 008's second PRs: 75, 021: 80, 022: 65, 018: 45, 009's amendment: 40, data-002: 10 est. | ≈ 1 840 and ≈ 625 est. | **PR 4**; the ≈ 2 465 together split as `scenario.py` (today's 607, less its optional readers, plus the CSV readers) and four `settings/` modules of ≈ 460 |
| `pipeline.py` | ≈ 595 (015, 013, 009) | PR 5: −160 est.; 017: 20, data-002: 25 est., 018: 55 (`inject_into_product`), 019: 20 | ≈ 555 | **PR 5**; unsplit ≈ 745 after 018, ≈ 790 after 019, ≈ 855 after all |
| `simulate/iq.py` (new, PR 5) | ≈ 160 est. | 018: 50 (`scan_iq`'s recorded source, `inject_paths`, which `pipeline.py` imports), 019: 25, 010b: 35, 008: 10, 021: 20 | ≈ 300 | 019's 45 split as scans and products |
| `signal.py` | ≈ 715 (015) | 017: 65, 018: 30 (with 019's lead-in), PR 6: −70, 019: 0, 008: 40 | ≈ 780 | **PR 6**; unsplit ≈ 810 after 018, ≈ 850 after all. Relief: 015's LO phase noise to its own module |
| `figures/` (`figures.py`) | ≈ 700 (007, 008, 009, 012) | 017: 45, 018: 5 (`ax=` on `render_range_doppler`), 019: 40, 010b: 40, 020: 60, 022: 50, 021: 60, 016: 35, 008: 35 | ≈ 1 070 | **PR 7**; unsplit past 800 at the fourth (010b, ≈ 830) |
| `adaptive/cancellation.py` | ≈ 595 (010a) | 010b: 150 | ≈ 745 | 55 spare; then `adaptive/training.py` |
| `array/calibration.py` | ≈ 710 (016) | 016's first PR: 90 → split | ≈ 450 | ≈ 800 with `estimate_attitude`, so 016's first PR adds `array/self_calibration.py` ≈ 350; the FIM stays here |
| `array/geometry.py` | ≈ 460 (008) | 018: 15, 016: 48, 008: 32 | ≈ 555 | `array/wideband.py` if wanted under 500 |
| `array/beamforming.py` | ≈ 630 (013, 016) | 008: 10 | ≈ 640 | |
| `array/likelihood.py`, `array/doa.py` | ≈ 240, ≈ 480 (008) | 021: 130; 022: 10 | ≈ 370, ≈ 490 | |
| `adaptive/covariance.py` | ≈ 345 (007, 008) | 022: 60 | ≈ 405 | |
| `propagation/free_space.py` | ≈ 550 (009, 013) | 018: 30 | ≈ 580 | 454 + 009's 35 (with `one_way_received_power_w`) + 013's other 60 |
| `detection.py` | 635 | 017: 25, data-002: 10 est. | ≈ 670 | |
| `dsp.py`, `migration.py` | ≈ 641 (008), 642 | 018: 23; 013: 10, 018: 6 | ≈ 664, ≈ 658 | |
| `radar.py` | 466 | 019: 5 | ≈ 470 | |
| `tracking/motion.py`, `tracking/particle.py` | ≈ 595 (012); new | 020: 15; 020: 600 | ≈ 610, ≈ 600 | `tracking/rao_blackwellised.py` (≈ 200) if past 800 |
| `tracking/tracker.py` | 706 | data-002: 55 est. (`AssociationRecord` in the new `tracking/record.py`, ≈ 80; the record's fill, the causes, `_grow_trees`'s ended trees) | ≈ 760 | re-count in data-002's PR; relief past 780: the record's assembly from `_score`'s and `_weigh`'s arrays moves into `tracking/record.py` |
| `tracking/hypotheses.py` | 674 | data-002: 20 est. (MHT's deletion causes, `Branching.ended`) | ≈ 695 | the page-7b split already moved the rest to `global_hypotheses.py` and `extension.py` |
| `tracking/pmbm.py` | 320 | data-002: 25 est. (its association record) | ≈ 345 | |
| `scenario_tracker.py` | 547 | data-002: 30 est. (each batch's record; last-offered `nis` and `detection_id`) | ≈ 575 | re-count in data-002's PR |
| `verify/multitarget.py` | 702 | data-002: 50 est. (row builders in the new `verify/record_rows.py`, ≈ 120) | ≈ 750 | relief: `play()` and its scoring out |
| `verify/chain.py` | 507 today, ≈ 513 (009) | 017: 15, 018: 3, data-002: 50 est. | ≈ 580 | |
| `verify/leakage.py`, `verify/{pattern,snapshot_doa}.py` | ≈ 305 (010a), ≈ 430 together (008) | 010b: 90; 022: 40, 016: 15 est. | ≈ 395, ≈ 485 | |
| `readability/check_code.py` (R10 covers `readability/`) | 650 at `1a90002` | 014: 1, 018: 1 (R11's list); 009 adds nothing (009 §4.10.5) | ≈ 650 | past R10's 500 warning; relief: `CONSTANT_LITERALS` and `BARE_UNIT_NAMES` in a sibling data module |
