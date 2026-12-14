# Data 002 — Records from detection to track (schema 3.0.0, a delta to data-001)

## Read this first

This spec is about what a run's files let you check: which detection a track took, what else it
might have taken, and why it was deleted, which today's files (schema 2.0.0) do not say. The idea:
every tracker keeps an **association record** of each batch (one call to the tracker: a scan, or a
rotating radar's sector), written as `associations.csv`. It holds each (track, plot) pair inside the
gate, `assigned` if taken (a weighting tracker's: a hit track's likeliest), else `gated`, with its
measurement, innovation (measurement less prediction) and covariance, NIS (normalised innovation
squared, which the gate bounds), likelihoods and cost. Other rows mark an offered track that took
nothing (`miss`), a track the batch does not cover (`unseen`) and a new track (`birth`).

A run writes, by stage, `truth.csv` (`geometry`) and `detections.csv` (`detect`, `doa`), now with
two SNRs (signal-to-noise ratios). `track` or `multitarget` writes `tracks.csv`, now with hit
history, every tracker's covariance and a `deletion_cause`, which with the `miss` rows says why a
track went; `associations.csv`; and, under an IMM (interacting multiple model), `modes.csv`, each
mode's probability and state. `multitarget` adds `plots.csv`. §1 defines other words. Three checks:

- **A3**: the `assigned`, `miss`, `unseen` and `birth` rows replay each batch's update exactly.
- **A9**: each pair's NIS, and a single-model tracker's log-likelihood, rebuild from its written
  innovation and covariance to rounding (1e-9 relative), so they are the values scored.
- **A1**: every shipped `[verify]` table passes unchanged: recording changes no decision.

**Status: specified, not implemented.** The PR (pull request) that builds it comes after spec 017
and the refactor PRs that add `settings/`. It folds every table below into data-001, raises it to
3.0.0 and deletes this page, building in §6's order; until then data-001 is what the code writes.

## 1. Why a major version

Other tools answer "which detection did this track take, and why" in memory: a hit history per track
(MATLAB `trackHistoryLogic.History`, newest first), a per-scan association record (MATLAB's
`analysisInformation`, *unverified*: cost matrix, assignments, unassigned tracks and detections;
Stone Soup's `hypothesis` on every `Update`), and ages (ASTERIX, the air-traffic surveillance
format, CAT062 I062/290). None writes it as a table (Stone Soup's writers *unverified*); this schema
does. Its renames (§2) make the version major.

At the edges, a reader selects columns by name and ignores one it does not know (data-001 §7); a
column that does not apply is empty, one computed and undefined NaN (data-001 §5); a file is absent
when its stage is not in `[verify]` (data-001 §4), as is `modes.csv` from a single-model tracker.
Readers refuse an unknown major version (data-001 §7), so `metadata.json` (gone since 2.0.0) returns
holding `radar:schema` (§3.4; also 018's `recording.json` key): unstamped, an old reader fails only on a lost name.

Words used in one sense below, the code's and the user guide's (`docs/user-guide/README.md`):

| Word | Meaning |
| :--- | :--- |
| run directory, stage | `runs/<name>/`, where a run's stages write their files (data-001 §4); a stage is one named step of the run (`geometry`, `detect`, `track`, …), checked against its `[verify]` table |
| schema version | The semver at the top of data-001 (data-001 §7): adding a column is minor; renaming, removing, re-typing or changing the unit of one is major |
| record | A row of a file. The **association record** is one batch's table of pairs in memory (`AssociationRecord`, D108), which `associations.csv` writes |
| scan | One revisit of the scene; with `time_s` the join key across files |
| IQ scenario, plot-level scenario | A staring radar whose detections come from simulated IQ (in-phase and quadrature) samples (003), tracked in bistatic range and rate by the `track` stage (`verify/chain.py`): "the range-rate tracker"; a rotating radar whose plots are drawn from the truth (011), tracked in ENU (east, north, up) by `multitarget` (`verify/multitarget.py`): "the plot-level trackers" |
| batch | One `Scan` handed to `Tracker.process`: a whole scan when staring; one azimuth sector of a rotating scan (`[sensor] n_sectors` a scan, each at its sector's centre time) |
| detection, plot | A detection is a CFAR (constant false-alarm rate detector) cluster of map cells, a `detections.csv` row keyed `detection_id`; a plot is what reaches the tracker, keyed `plot_id` in every tracker file (`tracks.csv`, `associations.csv`, `plots.csv`): a `plots.csv` row in a plot-level run, an accepted detection in an IQ run, whose `plot_id` is its `detection_id`. Two names, the guide's split: it beat `detection_id` everywhere, which renamed `plots.csv`'s column and called a drawn plot a detection |
| track | The tracker's estimate of one target: one row of its bank (`TrackBank`), born from a detection or plot |
| offered, hit, miss | A batch offers a track it covers (`DetectableTracks`) that is still live (hit within `max_coast_time_s`); an offered track that takes a detection is hit, otherwise missed. A track not offered is neither |
| gated, NIS | A pair passes the gate when its NIS, normalised innovation squared νᵀS⁻¹ν, is under the χ² threshold; ν = z − ẑ is the innovation and S its covariance |
| assigning, weighting tracker | An assigning tracker takes at most one detection per track: GNN (global nearest neighbour), MHT (multiple hypothesis tracking), PMBM (Poisson multi-Bernoulli mixture). A weighting one updates on every gated detection, weighted: PDA, JPDA, JIPDA (probabilistic, joint, joint integrated probabilistic data association) |
| IMM mode | One motion model in an IMM's bank (011's `quiet`, `turn`, `agile`), with its own mean, covariance and probability; `modes.csv` holds these, not a tracker's modes of operation |

## 2. Every change

| File | Change | Columns | Kind |
| :--- | :--- | :--- | :--- |
| `detections.csv` | detection to track | `association`, `track_id` | add |
| `detections.csv` | the unwritten `Detection` fields, and the CFAR window's estimate (a new `Detection.cfar_noise_w`) | `total_power_w`, `cfar_threshold_w`, `cfar_noise_w` | add |
| `detections.csv` | two SNRs (both, so they can be compared), each also in dB | `snr_linear`, `snr_db`, `snr_cfar_linear`, `snr_cfar_db` | add |
| `detections.csv` | angle, beam, cluster, and extents on the map | `azimuth_deg`, `elevation_deg`, `azimuth_boresight_deg`, `beam_index`, `cluster_id`; `<range>` and `<rate>` minima and maxima (§3.1) | add |
| `detections.csv` | after fine estimation: range, rate, acceleration, jerk, SNR and angle, and the bound on each | `fine_<range>`, `fine_<rate>`, `fine_<range-stem>_acceleration_mps2`, `fine_<range-stem>_jerk_mps3`, `fine_snr_linear`, `fine_snr_db`, `fine_azimuth_boresight_deg`, `fine_elevation_deg`, `crb_std_*` | add |
| `truth.csv` | the route's acceleration, where the scenario models it | `<range-stem>_acceleration_mps2` (§3.6) | add |
| `tracks.csv` | one schema for the `track` stage (`verify/chain.py`) and `multitarget` (`verify/multitarget.py`) | `tracker`, state by layout name | merge (major) |
| `tracks.csv` | the covariance for every tracker, by one rule (§4.6) | `var_<stem>_<unit²>`, `cov_<i>_<j>`; monostatic `var_rate_m2ps2` → `var_range_rate_m2ps2`; bistatic `var_range_m2`, `var_rate_m2ps2` → `var_bistatic_range_m2`, `var_bistatic_range_rate_m2ps2` | rename (major), add |
| `tracks.csv`, `modes.csv` | an angular rate in degrees, as every angle in a file | `turn_rate_radps` → `turn_rate_degps` | rename (major) |
| `tracks.csv` | the hit history, and why a track was deleted | `hit_history`, `n_lives`, `last_hit_time_s`, `age_scans`, `deletion_cause` | add |
| `tracks.csv` | what a track took is a plot, as in every tracker file | `detection_id` → `plot_id` | rename (major) |
| `metadata.json` | returns, with the schema stamp a reader checks first (data-001 §7) | `radar:schema` (§3.4) | new file |
| `plots.csv` | the measurement noise the plot-level tracker used | `sigma_range_m`, `sigma_azimuth_deg` | add |
| `associations.csv` | new: every pair per batch, with its measurement, innovation, covariance and likelihoods | §3.3 | new file |
| `modes.csv` | new: each IMM mode's probability and state | §3.5 | new file |
| `plots.csv`, `gospa.csv`, `doa.csv`, `leakage.csv`, `migration.csv` | written today, never specified | §3.4 | specified as written |

## 3. Merged tables for data-001 §6

Conventions are data-001 §5's: `<range>` and `<rate>` are `range_m` and `range_rate_mps`
(monostatic, halved) or `bistatic_range_m` and `bistatic_range_rate_mps`, and `<range-stem>` and
`<rate-stem>` are `range` and `range_rate`, or `bistatic_range` and `bistatic_range_rate` (so
`range_acceleration_mps2` monostatic, halved); Req. **R** always, **B** bistatic, **A** with a
`[receive_array]`, **F** when fine estimation runs, **T** when the `track` stage runs. A `_db`
column is 10 log₁₀ of the linear column beside it (data-001 principle 3, "Linear on disk").

A rotating radar's track (scenario 011) may be offered in any number of a scan's batches, which
`batch` numbers from 0 (0 where a scan is one batch). Measurement indices are local to a batch;
files map them to the scan's `plot_id` (`mine[measurement_index]` in `ScenarioTracker._rotate`).

### 3.1 `detections.csv`

One row per detection per scan, every burst's. `detect` builds the rows and `doa` fills the F and A
columns of those it estimates, joined on `(scan, detection_id)`; the last to run writes the file.

| Column | dtype | Unit | Req. | Meaning |
| :--- | :--- | :--- | :--- | :--- |
| `scan`, `time_s` | int, float64 | —, s | R | |
| `detection_id` | int | — | R | Unique within the scan; `pipeline.Plots` row order. `(scan, detection_id)` is the key |
| `burst_index` | int | — | R | |
| `status` | enum | — | R | data-001's values, unchanged: `accepted`, `missing_pair`, `ambiguous_pair`, `unresolved_rate` |
| `association` | enum | — | T | `assigned` (a track took it), `initiated` (it started a track), `unassigned` (neither); empty for a row that is not `accepted` |
| `track_id` | int | — | T | The track that took or started it: the lossy one-to-one view of `associations.csv` (D108). Assigning trackers: the assigned track. Weighting trackers: this schema's own per-detection rule, the track whose pair weight on this detection is largest, if that weight exceeds 0.5, else empty. It is not the tracker's hit rule, which is per track (`weights[:, :-1].sum(axis=1) > 0.5`): a JPDA track can be hit with every pair weight under 0.5 and then owns no `track_id` on any detection. Never reused (ASTERIX I048/161 numbers are 12-bit and reused; these are not) |
| `<range>`, `<rate>_folded`, `<rate>` | float64 | m, m/s | R | data-001, unchanged |
| `rate_index`, `range_index` | float64 | bins | R | data-001, unchanged |
| `<range-stem>_min_m`, `<range-stem>_max_m` | float64 | m | R | Smallest and largest range of the cluster's cells on the map (folded if the map folds): `range_min_m` monostatic, `bistatic_range_min_m` bistatic |
| `<rate-stem>_min_mps`, `<rate-stem>_max_mps` | float64 | m/s | R | The same along rate, as the map shows it (folded): `range_rate_min_mps` monostatic |
| `sigma_range_m`, `sigma_rate_mps` | float64 | m, m/s | R | data-001, unchanged |
| `peak_power_w` | float64 | W | R | Peak cell |
| `total_power_w` | float64 | W | R | Sum over the cluster's cells (`Detection.total_power_w`) |
| `cfar_threshold_w` | float64 | W | R | CFAR threshold at the peak cell (`Detection.cfar_threshold_w`) |
| `cfar_noise_w` | float64 | W | R | The CFAR window's noise estimate at the peak cell: `_threshold_every_cell`'s second return, kept as the new `Detection.cfar_noise_w`; `cfar_threshold_w` over the cell's own threshold factor α (`cfar_threshold_factor`), which varies near a non-wrapping edge (`_threshold_factor_per_cell`) |
| `snr_linear`, `snr_db` | float64 | — , dB | R | Peak cell over the **model** noise per cell, `pipeline.noise_power_per_cell_w`, §4.4 |
| `snr_cfar_linear`, `snr_cfar_db` | float64 | —, dB | R | Peak cell over `cfar_noise_w`, §4.4; the dB columns let the two SNRs compare in one unit |
| `n_cells` | int | — | R | |
| `cluster_id` | int | — | R | The cluster the cell group belongs to when `[detection] mean_shift_bandwidth_bins` merges groups (several detections, one cluster); otherwise equals `detection_id`. Repo-original: ASTERIX has none |
| `beam_index` | int | — | A | The receive beam whose map the detection came from; 0 for the boresight beam, today's only one. Repo-original |
| `azimuth_deg`, `elevation_deg` | float64 | deg | A | Compass bearing and elevation of the detection's direction, as `truth.csv`, so rows join; empty without an array |
| `azimuth_boresight_deg` | float64 | deg | A | From boresight, positive towards +x: what the array measures |
| `pair_id`, `unfolded_<range>` | | | R | data-001, unchanged |
| `fine_<range>`, `fine_<rate>` | float64 | m, m/s | F | `datachip.estimate_fine`'s `bistatic_range_m`, `bistatic_range_rate_mps` (unfolded by the chip's fold factor), halved monostatic |
| `fine_<range-stem>_acceleration_mps2`, `fine_<range-stem>_jerk_mps3` | float64 | m/s², m/s³ | F | `FineEstimate.bistatic_range_acceleration_mps2`, `bistatic_range_jerk_mps3`, halved monostatic; empty for a term not fitted: both under a tone method, which fits a constant rate, and the jerk below polynomial order 3 |
| `fine_snr_linear`, `fine_snr_db` | float64 | —, dB | F | `FineEstimate.snr_linear`: the focused peak over `ChipProcessing.noise_power_w`, less one |
| `fine_azimuth_boresight_deg`, `fine_elevation_deg` | float64 | deg | F, A | The `doa` (direction of arrival) stage's estimate at the detection's chip (`estimate_doa`), from boresight: the first method in `[doa] methods`, its source of largest \|amplitude\|, as `doa.csv` converts u (the direction cosine). `fine_elevation_deg` is empty while `estimate_doa` returns u alone |
| `crb_std_<range>`, `crb_std_<rate>`, `crb_std_<range-stem>_acceleration_mps2`, `crb_std_<range-stem>_jerk_mps3` | float64 | m, m/s, m/s², m/s³ | F | `FineEstimate.crb`: the Cramér-Rao bound's (CRB's) standard deviation, the least an unbiased estimate can have, for the fine column of the same name, at the SNR the bound records (`CramerRaoBounds.snr_linear`), halved monostatic as its estimate is; empty for a term not fitted. The prefix is `doa.csv`'s `crb_std_direction_cosine` (D111: qualifiers are prefixes) |
| `crb_std_azimuth_boresight_deg` | float64 | deg | F, A | That source's `crb_std_direction_cosine` σ_u, carried to the cone angle θ = asin u as `degrees(σ_u / sqrt(1 − u²))`, u clipped to [−1, 1] as `doa.csv` clips it. Exact for a bound, not a linearisation: the Fisher information transforms by (du/dθ)² = cos² θ. NaN where `estimate_doa` leaves σ_u NaN (a singular Fisher matrix); `inf` at \|u\| = 1, where dθ/du = 1/sqrt(1 − u²) is unbounded. No elevation bound: `doa.crb_deterministic` is in u alone (D113) |

### 3.2 `tracks.csv`

One row per track per scan, deleted tracks once, for both writers. Every row fills its file's
columns, its state ones by its tracker's layout; a cell is empty only where its row, §4.1 or §4.6
says. For a new tracker family (spec 020's particle filter, say):
- **Bank**: new `hit_bits` and `deletion_cause`, beside the existing `n_scans` (→ `age_scans`),
  `n_misses`, `last_hit_time_s`, `existence`; 020's `ParticleBank` has the existing ones (020 D65).
- **Empty cells**: `hit_history` and `n_lives` only if it cannot carry `hit_bits` through its
  hypotheses (§4.1); `n_lives` under an existence policy; `score` but for MHT.
- **If it merged first**, this PR renames its `detection_id` to `plot_id`, adds this table's columns
  and puts `hit_bits` and `deletion_cause` on its bank; otherwise its PR adds them.

| Column | dtype | Unit | Req. | Meaning |
| :--- | :--- | :--- | :--- | :--- |
| `scan`, `time_s` | int, float64 | —, s | R | `time_s` is the track's own time (a rotating radar's tracks differ within a scan). Under sector batches the row is the bank at the end of the scan |
| `tracker` | string | — | R | The `[tracking]` tracker's name; `"default"` for the single-tracker IQ chain |
| `track_id`, `status` | int, enum | — | R | data-001, unchanged |
| state columns | float64 | by name | R | One per `CoordinateLayout` name, in layout order: `<range>`, `<rate>` for the range-rate tracker (halved monostatic, range wrapped into the map's span), `x_m`, `xdot_mps`, `y_m`, `ydot_mps`, `turn_rate_degps` (the layout's `turn_rate_radps`, in degrees as every angle in a file) for the plot-level trackers. An acceleration is a state column when the motion model holds one (`ConstantAcceleration`'s `xddot_mps2`), and no tracker writes one otherwise. Trackers of different layouts in one file write the union of their coordinates (§4.6), a coordinate a tracker lacks left empty |
| `var_<stem>_<unit²>`, `cov_<i>_<j>` | float64 | by name | R | The state covariance for every tracker, §4.6. Monostatic, data-001's `var_range_m2` and `cov_0_1` keep their names and `var_rate_m2ps2` becomes `var_range_rate_m2ps2`; bistatic, the two variances become `var_bistatic_range_m2` and `var_bistatic_range_rate_m2ps2` (data-001's writer named them `var_range_m2`, `var_rate_m2ps2` whatever the siting). The plot-level trackers, which wrote none, write `var_x_m2`, `var_xdot_m2ps2`, …, `cov_0_1`, … |
| `nis` | float64 | — | R | This scan's update's NIS; empty otherwise. Under sector batches, the last batch's that offered the track, empty if none did |
| `n_hits`, `n_misses_in_a_row` | int | — | R | |
| `plot_id` | int | — | R | The plot taken or born from this scan (in an IQ run, its `detection_id`); empty on a miss. Under sector batches, that of the last batch that offered the track, empty if none did (§3's preamble) |
| `hit_history` | string | — | R | §4.1; quoted in the CSV (comma-separated values) file so a spreadsheet keeps leading zeros |
| `n_lives` | int | — | R | §4.2; empty under an existence policy |
| `last_hit_time_s` | float64 | s | R | `TrackBank.last_hit_time_s` |
| `age_scans` | int | — | R | §4.3: it counts offers, not radar scans; under sector batches one scan can hold several |
| `existence_probability` | float64 | — | R | `TrackBank.existence`: 1 unless an existence policy runs |
| `score` | float64 | — | R | MHT's track score; empty otherwise |
| `mode_probability_<mode>` | float64 | — | IMM | One column per IMM mode name; the mode's own state is in `modes.csv` (§3.5) |
| `deletion_cause` | enum | — | R | On a `deleted` row, the rule that deleted the track (§4.5): `coast_time`, `unconfirmed`, `misses`, `existence`, `position_sigma`, `score_drop` or `pruned`; empty on every other row. The time of deletion is the row's `time_s`; the last hit's, `last_hit_time_s` |

### 3.3 `associations.csv` (new)

One row per gated (track, plot) pair, one per missed track, one per birth and one per track the
batch does not cover, per batch per scan per tracker, so a reader can replay why a track took what.
An example, values invented (011's GNN, `cost = "nis"`, `assignment = "confirmed_first"`, first ten
columns): plot 5, in confirmed track 7's gate, starts no track (under `"joint"` it would):
```text
scan,batch,time_s,tracker,track_id,plot_id,kind,nis,weight,cost
4,3,20.25,gnn,7,2,assigned,1.21,1,1.21
4,3,20.25,gnn,7,5,gated,6.8,0,6.8
4,3,20.25,gnn,9,,miss,,1,
4,3,20.25,gnn,11,,unseen,,,
4,3,20.25,gnn,12,6,birth,,,
```

Unless another batch of scan 4 offers them, the scan-4 `tracks.csv` rows hold: track 7's, `plot_id`
2, `nis` 1.21, a `hit_history` starting `1`; track 9's, no `plot_id`, history starting `0`; track
11's, no `nis` or `plot_id`, counts as its last offered batch left them; track 12's, `plot_id` 6,
`hit_history` `1`, `age_scans` 1. Had a `confirmed_first` IQ run (batch 0, `"default"`) taken them,
`detections.csv` would mark detection 2 `assigned` to track 7, 5 `unassigned`, 6 `initiated`.

| Column | dtype | Unit | Meaning |
| :--- | :--- | :--- | :--- |
| `scan`, `batch`, `time_s`, `tracker` | int, int, float64, string | —, —, s, — | `time_s` is the batch's |
| `track_id` | int | — | The track; for `birth`, the track the plot started |
| `plot_id` | int | — | The plot, the scan's (§3's preamble; in an IQ run, its `detection_id`); empty for `miss` and `unseen` |
| `kind` | enum | — | `assigned` (the pair the tracker took: an assigning tracker's assignment; a weighting tracker's hit track and its likeliest plot, the `measurement_index` it records), `gated` (inside the gate, not taken), `birth` (the plot started this track), `miss` (the track was offered this batch and took nothing; Stone Soup's `MissedDetection`, MATLAB's "unassigned track"), `unseen` (not covered by this batch, as on scenario 011's sectors: `Tracker.process` leaves the row out of association and merges it back untouched, so it is neither hit nor missed, and this batch leaves its `tracks.csv` row unchanged). A track past `max_coast_time_s` is not offered and has no row; its `tracks.csv` row is `deleted` (`coast_time`) |
| `nis` | float64 | — | The pair's NIS; empty for `miss`, `birth` and `unseen`. Under an IMM, ν, S and `nis` are the combined estimate's, as `imm_innovate`'s first result gates |
| `weight` | float64 | — | The association probability (JPDA, PDA; Stone Soup's `probability`); 1 or 0 for an assigning tracker; for `miss`, the weight on no plot; empty for `birth` and `unseen` |
| `cost` | float64 | — | The pair's entry in the cost matrix the associator ranked (MATLAB `CostMatrix`). λ is the clutter density, false detections per unit of measurement space. Assigning trackers: `association_cost`, NIS (without the ln\|S\| that MATLAB `trackerGNN`'s cost adds, *unverified*) or −`log_likelihood` + ln λ̄ by `[tracking] cost`, where λ̄ is the range-rate tracker's density for the pair's model, or for the plot-level GNN the rotation's mean density (`ScenarioTracker.mean_density`), so there `cost + log_likelihood_ratio = ln(λ̄ / λ)`. MHT: −`log_likelihood_ratio` (`extend`'s matrix; the hit adds ln P_D, P_D the detection probability). PMBM: its own matrix, −ln(r P_D) − `log_likelihood` + ln(λ + D_u P_D) + ln(1 − r P_D P_G), with r the predicted existence, P_G the gate probability and D_u the undetected-target intensity, zero above the birth limit (`tracking/pmbm.py`, after García-Fernández, Williams, Granström and Svensson 2018, §V-C3; the paper *unverified*). Empty for weighting trackers, which rank none, and for `miss`, `birth` and `unseen` |
| `log_likelihood` | float64 | — | ln 𝒩(ν; 0, S) = −½(m ln 2π + ln\|S\| + NIS), m the measurement's dimension, `Innovation.log_likelihood`, in the tracker's own units (bistatic, radians); under an IMM the mode-mixed ln Σ_j c̄_j 𝒩_j that every IMM associator scores (`imm_innovate`), which ν and S do not rebuild. Empty for `miss`, `birth` and `unseen` |
| `log_likelihood_ratio` | float64 | — | `log_likelihood` − ln λ. For the range-rate tracker λ is `Tracker.clutter_density` for the pair's measurement model (one false detection per scan over the range span times the rate span, or over the range span alone for a range-only pair), held only under `cost = "negative_log_likelihood_ratio"`; for every plot-level tracker λ is the scan's clutter density at the plot (`Scan.clutter_density`, oracle or map, per m·rad), which differs from plot to plot. Empty where no λ is held, and for `miss`, `birth` and `unseen`. Unit-free, so it compares across files |
| `measurement_<name>` | float64 | by name | z, the measurement the tracker scored, one column per measurement-layout coordinate, in the file's units. It is not always a file's detection: track-aided unfolding (scenario 003) scores a rate the tracker unfolds itself, while `detections.csv`'s `<rate>` stays empty. Empty for `miss` and `unseen` |
| `innovation_<name>` | float64 | by name | ν, wrapped the short way round, one column per measurement-layout coordinate, in the file's units: `innovation_<range>`, `innovation_<rate>` for the range-rate tracker (halved monostatic), `innovation_range_m`, `innovation_azimuth_deg` for the plot-level trackers. Empty for `miss`, `birth` and `unseen`, and the rate's for a pair offered range alone (`range_only_retry`). The predicted measurement ẑ is not written: it is `measurement_<name>` less `innovation_<name>` |
| `innovation_var_<stem>_<unit²>`, `innovation_cov_<i>_<j>` | float64 | by name | S = H P Hᵀ + R (P the predicted state covariance, H the measurement Jacobian, R the measurement noise; the sigma-point moments plus R under the unscented transform), §4.6, in the file's units; the same rows empty. With ν it rebuilds `nis`, and, for a single-model tracker, `log_likelihood` once S is back in the tracker's units |

### 3.4 Stage files written today and now specified

Columns as the stage writes them, with only the renames of §2; `metadata.json` returns (§1).

| File | Stage (`verify/…`) | One row per | Columns |
| :--- | :--- | :--- | :--- |
| `plots.csv` | `multitarget` | plot per scan | `scan`, `time_s`, `plot_id`, `range_m`, `azimuth_deg`, `sigma_range_m`, `sigma_azimuth_deg` (new: the R the plot-level tracker used, `[sensor]`'s today, per plot so an SNR-dependent σ needs no new column), `source` (`target`, `merged`, `clutter`, `discrete`), `source_ids` (the targets behind a plot, `;`-joined) |
| `gospa.csv` | `multitarget` | tracker per scan | GOSPA (generalised optimal sub-pattern assignment, the multi-target error): `scan`, `time_s`, `gospa_m`, `localisation_m`, `missed_m`, `false_m`, `n_truths`, `n_tracks`, `tracker` |
| `doa.csv` | `doa` | method per source per scan, and one `truth` row per source | `scan`, `time_s`, `detection_id`, `method`, `source_index`, `direction_cosine_x`, `azimuth_boresight_deg`, `azimuth_deg`, `<range>`, `<rate>_folded`, `range_bin`, `doppler_bin`, `snr_db`, `crb_std_direction_cosine`. `snr_db` stays dB-only for 3.0.0 (it predates principle 3's pairing); a later minor version adds its linear source |
| `leakage.csv` | `leakage` | scan (spec 010 §3.8 adds the key `target_id`; one target in 005 and in 010's F1–F3) | `scan`, `time_s`, `disturbance_inr_db`, `cancellation_depth_db`, `cancellation_depth_bound_db`, `floor_rise_db`, `uncancelled_floor_rise_db`, `sinr_db`, `clean_sinr_db`, `sinr_loss_db`, `uncancelled_sinr_db`, `target_detections`, `uncancelled_target_detections`, `gram_condition_number_max` |
| `migration.csv` | `keystone` | run (scan 0) | `scan`, the loss and walk columns (`walk_bins`, `uncompensated_loss_db`, `keystone_only_loss_db`, `dechirp_only_loss_db`, `residual_walk_bins`, `compensated_loss_db`), the search columns, `estimator`, `fine_fold_factor`, `fine_snr_db`, `fine_bistatic_range_m`, `fine_bistatic_range_rate_mps`, `fine_acceleration_mps2`, `<quantity>_crb`, `<quantity>_error_crb`. These predate principle 3 and D113, and stay as written: `fine_snr_db` dB-only for 3.0.0 (a later minor version adds its linear source), the `_crb` suffix, and `fine_acceleration_mps2` for what `detections.csv` names `fine_bistatic_range_acceleration_mps2` |
| `replay.csv`, `injections.csv` | `replay`, `inject` | spec 018 §3.5 | spec 018 §3.5 |
| `metadata.json` | every run, before any stage (`verify/stepper.py`) | run: one JSON object | `radar:schema`, the data-001 version the files follow (`"3.0.0"`), the key of spec 018's `recording.json` with its meaning. A reader refuses a major it does not know (data-001 §7); a later key is minor |

### 3.5 `modes.csv` (new)

One row per mode per track a batch offered or started and did not delete, per batch per scan, from
an IMM (`[tracking] motion = "imm"`). Bar-Shalom, Li and Kirubarajan §11.6.6's quantities.

| Column | dtype | Unit | Meaning |
| :--- | :--- | :--- | :--- |
| `scan`, `batch`, `time_s`, `tracker`, `track_id` | int, int, float64, string, int | —, —, s, —, — | As `associations.csv` |
| `mode` | string | — | The mode's name, as in `mode_probability_<mode>`: `quiet`, `turn`, `agile` |
| `predicted_probability` | float64 | — | c̄_j = Σ_i Π_ij μ_i, after the Markov step and before the update (`imm_mix`); empty for a birth, which is not predicted. The transition matrix Π = expm(Λ Δt) of a continuous-time Markov chain (`InteractingMultipleModel`'s docstring; no textbook opened, *unverified*) and the mixing probabilities μ_{i\|j} = Π_ij μ_i / c̄_j are not written: Λ is `generator_per_s` (tracker-001's Λ), built from `[tracking] sojourn_time_s` with −1/τ_j on the diagonal and the rate of leaving mode j split equally among the others, and Δt is the track's own step, from its previous row's `time_s` to this one's; with the previous row's `probability` and this row's `predicted_probability` they give the mixing. A static multiple-model filter, if one is added, writes the same file (Π = I) |
| `probability` | float64 | — | μ_j after the update; a birth's is the IMM's initial one, by sojourn time. The last batch's that offered the track is the scan's `tracks.csv` `mode_probability_<mode>`. `probability / predicted_probability` is the batch's evidence for the mode: 𝓛_j / Σ_k c̄_k 𝓛_k on an assigning tracker's hit, with 𝓛_j mode j's likelihood of the measurement; 1 on a miss, whose likelihood (1 − P_D P_G) is the same in every mode; the association-weighted mixture under JPDA (`imm_update`) |
| state columns | float64 | by name | The mode-conditioned mean, `TrackBank.mode_mean`, by layout name as in `tracks.csv`. A coordinate the mode does not model (the turn rate in a constant-velocity mode) holds what `imm_predict` pins it to, unless `reacquire_reset` names it. The state, `var_` and `cov_` names are `tracks.csv`'s on purpose, so a mode's row and its track's line up column by column; a join renames one side |
| `var_<stem>_<unit²>`, `cov_<i>_<j>` | float64 | by name | `TrackBank.mode_covariance`, §4.6 |

### 3.6 `truth.csv`

| Column | dtype | Unit | Req. | Meaning |
| :--- | :--- | :--- | :--- | :--- |
| `<range-stem>_acceleration_mps2` | float64 | m/s² | R | Added after data-001 §6.4's columns, the only new one. R̈_b = Σ over both legs of û·a + (\|v\|² − Ṙ²)/R (`Radar.geometry`), halved monostatic, for a `[[target]]` with `acceleration_enu_mps2`. **Empty** for every other target, a constructed `[second_aircraft]` included: `truth_geometry` stores 0 there, the constant rate the synthesis then keeps, not the route's own second derivative, which is not 0 |

## 4. Definitions

### 4.1 `hit_history`

A string of `0` (miss) and `1` (hit), **newest first** as MATLAB's, one character per batch that
offered the track, from its birth (a `1`) to this scan, truncated to the last `n_history_scans` (a
`[tracking]` setting, ≤ 64; default 16, a choice, reason inferred: three five-scan confirmation
windows, twice the longest shipped miss rule (3 + 5) bar the cue's 40; 64 shows mostly old offers).
MATLAB's `trackHistoryLogic` holds max(N, Nd) updates, N and Nd its confirmation and deletion
windows (§5); one `n_history_scans` serves every tracker in a run. Not padded before birth, where
MATLAB pads with zeros: a padded zero would read as a miss, and `age_scans` gives the length. It is
`TrackBank.hit_bits`, a new uint64 column (D109) with bit 0 the latest, shifted on every offered
batch and rendered by the writer. MHT's reported bank carries each best leaf's own bits (a branch
copies its parent's row), PMBM's Bernoullis theirs from birth; a family that cannot carry them
leaves `hit_history` and `n_lives` empty (§3.2), and §7 A2 covers the M-of-N trackers only.

### 4.2 `n_lives`

Repo-original: MATLAB's `trackHistoryLogic` and CAT062 have no such field (Stone Soup's deleters
*unverified*). How many more misses in a row delete the track under the rule in force:
`n_delete_misses + extra − n_misses_in_a_row` under today's rule, with `extra = n_reacquire_misses`
on a confirmed or coasting row, else 0; under §5's windowed rule, the least k for which k more
misses put `n_delete_misses + extra` misses in the last `n_delete_scans`. 0 on a deleted row. It
counts the miss rule only, not §4.5's others that can delete first; MHT and PMBM prune by hypothesis
weight. `lifecycle.lives_remaining(bank, policy)` computes it; `ScenarioTracker.__init__`'s `lives`
(`n_delete_misses + n_reacquire_misses`, which sets `max_coast_time_s`) is its confirmed-row
maximum.

### 4.3 Ages

`age_scans` is `TrackBank.n_scans`: batches that offered the track since birth, birth counted, so a
new track is 1. MATLAB's `objectTrack.Age`, "the number of times the track was updated", grows by 1
on "any subsequent update with a hit or miss" (its doc page): the same rule if a track MATLAB does
not update keeps its age (*unverified*). CAT062 I062/290's ages are 8-bit in ¼ s, so they saturate
at 63.75 s (ADS-C's is 16-bit). `time_s − last_hit_time_s` is ASTERIX's age of the last update.

### 4.4 The two SNR columns, and why they differ

Both share the numerator, the peak cell's power `peak_power_w`; they differ in the noise.

- `snr_linear = peak_power_w / N_cell`, with `N_cell` the mean power a noise-only cell has through
  the burst's own chain, `pipeline.noise_power_per_cell_w(radar, n_pulses)` (new; σ² =
  `Receiver.noise_power_per_sample_w`):

  | Burst | Chain | `N_cell` | Measured mean of a noise-only map against it |
  | :--- | :--- | :--- | :--- |
  | FMCW (frequency-modulated continuous wave) | unnormalised range FFT (fast Fourier transform) over `n_samples_per_pri`, Doppler FFT | σ² · `n_samples_per_pri` · `n_pulses` | −0.0172 dB (001 S1, 256 000 cells) |
  | pulsed | `pulse_compress` with the unit-amplitude chirp (Σ\|h\|² = `n_samples_per_chirp`), Doppler FFT | σ² · `n_samples_per_chirp` · `n_pulses` | −0.0117 dB (001 S2, 25 600 cells) |
  | noise | `batched_correlation`, scaled by 1/L (L = `n_samples_per_chirp`, the samples correlated at a time), Doppler FFT | σ² · `n_pulses` / L | −0.0080 dB (005 P1, 2 097 152 cells); σ² L `n_pulses` would be 52.04 dB high (L = 400) |

  A noise-only cell over `N_cell` has mean 1: `snr_linear`, like `snr_cfar_linear`, is signal plus
  noise over noise, where `fine_snr_linear` (§3.1) subtracts the one. The geometry stage's predicted
  SNR, `P_r · n_samples_per_chirp · n_pulses / σ²` (P_r the received power), is the same for all
  three (the scalings cancel between signal and noise), so it needs no helper; the `detect` stage's
  writer uses `noise_power_per_cell_w`, the one place the per-kind scaling is written.
- `snr_cfar_linear = peak_power_w / cfar_noise_w`: the cell over the noise the CFAR window estimated
  (for cell-averaging CFAR, the mean σ̂² of its K = 2 `n_train` training cells), taken from
  `_threshold_every_cell`'s per-cell estimate, as §3.1's `cfar_noise_w` row says.

The ratio is the CFAR estimate against the model: `snr_cfar_linear / snr_linear = N_cell / σ̂²`. On
noise E[1/σ̂²] = (K/(K − 1))/N_cell: +0.138 dB at K = 32. Three things move it, largest first:

1. **The target's own sidelobes in the window** (clutter in the window is the same effect). The maps
   are unwindowed; a tone 0.3 bins off a bin of a 1000-point range FFT puts, into the 32 training
   cells at offsets 5-20, a mean of −30.10 dB of the peak cell's power (dB of the mean over the
   cells; −31.71 dB as the mean of their dB), which at 50 dB is about 20 dB above noise. `snr_cfar ≈
   (1 + η·snr)/(1 + s̄·snr)`, η the straddle loss and s̄ the training cells' mean sidelobe power
   over the unstraddled peak, both linear (s̄ = −31.43 dB here), and snr the predicted SNR. The
   pulsed map's window holds the compressed chirp's ±25-sample range response (S2's).
2. **Straddle** (a target between bins) costs both numerators 0.912 dB at a quarter bin, 3.922 dB at
   half a bin: it separates `snr_linear` from the predicted SNR, not the two columns.
3. **Taper loss**: none today; a Hann taper (`dsp.window("hann", N)`) would cost both numerators
   1.778 dB at N = 256 (Doppler) and 1.765 dB at N = 1000 (S1's range), and cut item 1's sidelobes.

| Map (measured on scenario 001, 20 scans, and 005, 5 scans: the detection nearest the truth) | `snr_linear` against the predicted SNR: dB of mean (10 log₁₀ of the mean linear ratio, which a few on-bin scans dominate when the spread is wide, so three averages are given), mean of dB, per-scan range | `snr_cfar_linear` against `snr_linear`: dB of mean, mean of dB, median, per-scan range |
| :--- | :--- | :--- |
| 001 S1 FMCW (scan 0: predicted 52.012, `snr_linear` 50.138, `snr_cfar_linear` 28.666 dB) | −1.788, −1.988; −4.385 to −0.045 dB | −10.320, −16.567, −18.956; −22.376 to −0.668 dB |
| 001 S2 pulsed (scan 0: 42.012, 41.303, 28.869 dB) | −1.863, −1.991; −4.261 to −0.159 dB | −11.657, −11.750, −11.756; −13.032 to −9.643 dB |
| 005 P1 noise (scan 0: 28.032, 26.503, 24.020 dB) | −1.529, −1.046, −1.343, −0.748, −1.449 dB per scan | −2.483, −1.756, −1.497, −0.404, −1.440 dB per scan |

**For the user guide.** On a strong target in an unwindowed FMCW or pulsed map the CFAR's SNR is
12-17 dB below the model's (mean of dB): the target masks itself, not noise, as the column pair
shows. S1's spread is wide as its straddle changes every scan (on a bin the sidelobes vanish, −0.668
dB). A noise code's map has no such sidelobes: there the columns agree within 2.5 dB. The +0.138 dB
on noise holds over every noise-only cell (A5), not over a file's rows. A row has crossed α σ̂²,
which favours a low σ̂², so over false alarms the ratio's mean is K/(K − 1) · (1 + α/K) and every
row's `snr_cfar_linear` is at least α. At K = 32 that mean, in dB of the mean, is +1.08, +1.39,
+1.70 and +2.01 dB for false-alarm probabilities 10⁻³, 10⁻⁴, 10⁻⁵ (scenario 001's) and 10⁻⁶.

### 4.5 `deletion_cause`

The rule that deleted a track, written on its `deleted` row. When several fire in one scan, the
first in this table names the cause, in the order the code applies them (`live` in
`Tracker.process`, then `_confirm_or_delete`'s `m_of_n`, misses or existence, position σ; MHT's
after): `coast_time` and `unconfirmed` win over `misses`, and `misses` over `position_sigma`.

| Value | Rule | Where it fires |
| :--- | :--- | :--- |
| `coast_time` | No hit for more than `max_coast_time_s`; such a row is not offered to association. `TrackBank.deletion_cause` codes the rules 1 to 7 in this order, 0 for a row not deleted. The order is a choice, the code's, so the cause is the rule that fired first; it beat writing every rule that fired, which one enum column cannot hold. PMBM writes no `deleted` row: a Bernoulli whose existence falls to 0.5 or below leaves the report and may return, so none of its rows carries a cause. A track alive when the run ends has none either | `Tracker.process` (`live`) |
| `unconfirmed` | A tentative row whose M hits are out of reach within its first N scans | `lifecycle.m_of_n` |
| `misses` | `n_delete_misses` misses (plus `n_reacquire_misses` for a confirmed or coasting row), in a row or, under §5's option, within the last `n_delete_scans` | `Tracker._confirm_or_delete` |
| `existence` | Existence below `ExistencePolicy.delete` (JIPDA) | `lifecycle.by_existence` |
| `position_sigma` | A confirmed or coasting row's largest position standard deviation over `max_position_sigma_m` | `Tracker._confirm_or_delete` |
| `score_drop` | MHT: every branch of the track fell `delete_drop` below its peak score. MHT's tracks never meet the five rules above: `Tracker._grow_trees` does not call `_confirm_or_delete` | `TrackOrientedMHT` |
| `pruned` | MHT: the track's last branches left by k-best or N-scan pruning, at least one not by `score_drop`. Today `_grow_trees` reports `deleted` only for a tree in the previous scan's report, so a tree that leaves the best hypothesis first and is pruned later never gets the row; this schema makes `_grow_trees` report `deleted`, with its cause, for every tree that leaves the tree set, reported last scan or not | `TrackOrientedMHT` (`extend`'s k best children per parent, `collapse`, `_n_scan`) |

### 4.6 Covariance columns

Every covariance a file writes, a track's state (§3.2), a pair's innovation (§3.3) or a mode's state
(§3.5), is named by one rule: `var_<stem>_<unit²>` for each coordinate in layout order (§3.2's state
columns, axes interleaved), then `cov_<i>_<j>` for each i < j, indexing that layout as data-001's
`cov_0_1` does; the innovation's add the `innovation_` prefix. The stem is the coordinate's file
name less its unit, and the unit is squared: `m` → `m2`, `mps` → `m2ps2`, `mps2` → `m2ps4`, `deg` →
`deg2`, `degps` → `deg2ps2`. So `range_rate_mps` gives `var_range_rate_m2ps2`, `xdot_mps`
`var_xdot_m2ps2`, `turn_rate_degps` `var_turn_rate_deg2ps2`, `azimuth_deg`
`innovation_var_azimuth_deg2`; a `cov_` column's unit is the product of its coordinates' units. Each
is in the file's units: a monostatic file's halved range and rate quarter their variances and
covariance, and angles and their rates are in degrees. Variances, not σ and ρ (correlation):
data-001's columns already are, and `sigma_` names a measurement's standard deviation, so a join
keeps the two apart. A file whose trackers have different layouts (scenario 011's terminal-dense run
mixes the IMM's five coordinates with PMBM's four) writes the union of their coordinates, in the
first tracker's layout order with others' appended, and `cov_<i>_<j>` indexes that union; a tracker
lacking a coordinate leaves its columns empty. Folding into data-001 adds the suffixes `_m2ps4`,
`_mps3`, `_deg2`, `_degps`, `_deg2ps2` to its §5 Units row.

### 4.7 What stays in memory

The cross-covariance P_xz (`Innovation.moments.cross_covariance`, `(n_tracks, n_state, m)`) and the
Kalman gain P_xz S⁻¹ matter only inside the update, which does not keep the gain, so no file writes
them; a notebook forms the gain from `Innovation`.

## 5. The windowed deletion option

`LifecyclePolicy` gains `n_delete_scans: int | None = None` (`[tracking] n_delete_scans`). `None`
keeps today's consecutive rule (§4.2) and every `[verify]` number. An integer Nd ≥
`n_delete_misses + n_reacquire_misses` deletes once Md = `n_delete_misses` (+ extra, §4.2) of the
track's last Nd offered batches are misses: MATLAB `trackHistoryLogic`'s deletion threshold [Md
Nd], a confirmed row's extra misses are this repo's. The window reads `TrackBank.hit_bits` (§4.1),
so Nd ≤ 64. Confirmation is unchanged (M = `n_confirm_hits` in the first N = `n_confirm_scans`): a
tentative track is decided by its N-th scan, so a sliding window would equal it.

Oracles, from birth at scan 1 (status, `n_lives`, `hit_history` per scan; `deletion_cause`, §4.5):

| Policy | Hits from birth | Result | Cause |
| :--- | :--- | :--- | :--- |
| M 3 of N 5, Md 5 | 1,1,0,1,1, then misses | confirmed at scan 4 (`1011`, lives 5); coasting from scan 6; deleted at scan 10 (`0000011011`, lives 0) | `misses` |
| as above, `n_reacquire_misses` 2 | the same, two more misses | confirmed lives 7; deleted at scan 12 | `misses` |
| M 3 of N 5 | 1,0,0,1,0 | deleted at scan 5, M out of reach (`01001`), lives 0 | `unconfirmed` |
| M 2 of N 3 | 1,0,1 | confirmed at scan 3 (`101`): MATLAB's default [2 3] confirms the same history | — |
| Md 3 consecutive | 1,1,1,0,1,0,1,0,1,0 | never deleted: lives alternate 3, 2 | — |
| Md 3 of Nd 5 | 1,1,1,0,1,0,1,0 | deleted at scan 8 (`01010111`): lives 3, 3, 3, 2, 2, 1, 1, 0 | `misses` |
| Md 5 of Nd 5 | 1,1,1, then misses | deleted at scan 8, the same scan as the consecutive rule | `misses` |

## 6. Decisions

### D107 — The detection side keeps `status` and gains `association`

A new column, not new `status` values such as `assigned` (the alternative, inferred): `status`
(data-001 §6.5) says whether a detection reaches the tracker, and whether a track took it is a
separate question, so neither column's values change meaning and a filter on `status` still works.

### D108 — `track_id` on a detection is a view; `associations.csv` is the record

The full table of pairs goes in its own file; a detection's one-to-one `track_id` is a convenience.
A `track_id` cannot hold a detection that several tracks gate and JPDA weighs, and a table kept only
in memory, as other tools do (§1), leaves nothing to replay. The table is `Tracker.last_record`, an
`AssociationRecord` (new, in `tracking/record.py`, so `tracking/tracker.py`, 706 lines today, only
fills it), filled from what `FilterSteps.gate_and_cost`, `_assign` and `_weigh` already compute,
plus an `unseen` row per track the batch does not cover. Its pair columns are `track_id`,
`detection_index`, `kind`, `nis`, `weight`, `cost`, `log_likelihood`, `log_likelihood_ratio`,
`measurement` and `innovation` `(n_pairs, m)` and `innovation_covariance` `(n_pairs, m, m)`, with m
the batch's widest measurement and a narrower (range-only) pair NaN-padded, which the writer leaves
empty; beside them, per track, `predicted_mode_probability` `(n_tracks, n_modes)` (D115). PMBM
(`tracking/pmbm.py`), not a `Tracker`, exposes the same record, and `ScenarioTracker` returns each
batch's record with its bank. MHT and PMBM write their best-hypothesis view. `last_record` replaces
`Tracker.last_association` (`AssociationWeights`, which `ScenarioTracker._batch` returns today): its
`weight` column holds the weights, and keeping both told a batch twice.

### D109 — Lives, history and ages come from the bank

One new `TrackBank` column, `hit_bits` (D116 adds `deletion_cause`); `n_lives`, `hit_history` and
`age_scans` are derived from it and the existing `n_misses`, `n_scans` and `status` (§4), by
`tracking/lifecycle.py`'s `lives_remaining` and the writer. It beat a bank column per file column
(inferred alternative): a derived value cannot disagree with the counts the lifecycle rules read,
and every bank (MHT's leaves, PMBM's Bernoullis, 020's particle bank) carries one column alike.

### D110 — Two SNR columns, one numerator

Both, not one: their ratio shows how far the CFAR's estimate is from the model (§4.4), which neither
shows alone. Both are over the peak cell: `total_power_w / cfar_threshold_w × α` would divide a
cluster's sum by one cell's threshold, so `total_power_w` is written beside them.

### D111 — Qualifiers are prefixes; extents follow the range and rate stems

`fine_<range>`, as `migration.csv` already writes (`fine_bistatic_range_m`) and as
`unfolded_<range>` does; extents insert `_min`, `_max` before the unit (`range_min_m`,
`range_rate_min_mps`). A suffix after the unit (`range_m_fine`) breaks the unit-suffix rule of `readability/code.md`'s Units.

### D112 — One `tracks.csv` schema; the windowed deletion option is off by default

Both writers emit §3.2, where today each writes its own (`verify/chain.py` data-001's;
`verify/multitarget.py` no covariance, with `turn_rate_radps`), so one reader serves both kinds of
run, and 020's. §5's option is off by default, so every `[verify]` number stands (A1).

### D113 — A spread is written where its measurement is

`plots.csv` carries the σ the plot-level tracker's R was built from, so files rebuild its NIS; a
fine estimate carries its CRB standard deviation, to set each estimate's error against its bound. No
angle σ on `tracks.csv`: no tracker's state holds an angle, and a track's spread is its covariance
(§4.6). An elevation bound, a minor addition, waits for a two-dimensional `crb_deterministic`.

### D114 — The record holds the innovation and both likelihoods; the gain stays in memory

ν and S rebuild `nis` (§3.3) and show per component which coordinate drives a large NIS, which NIS
alone cannot. `log_likelihood` needs no clutter model, so every pair has it; `log_likelihood_ratio`
is what MHT sums and JPDA weighs by, where λ exists. Neither is repeated on `tracks.csv`: the
`assigned` row joins to it. P_xz and the gain stay in memory (§4.7).

### D115 — IMM internals are a long file of probabilities and mode states

One row per mode keeps `tracks.csv` one row per track however many modes. The file writes c̄_j and
μ_j, not a mode likelihood: under JPDA no single mode likelihood exists (`imm_update` mixes over the
weights), while μ_j / c̄_j is defined for every associator. c̄_j is the bank's `mode_probability`
between `imm_predict` and `imm_update`, kept as `AssociationRecord.predicted_mode_probability`.

### D116 — A deleted row says why

The times are in §3.2; only the rule that fired knows the cause, which the counts cannot give back
(two rules can fire in one scan, and `position_sigma` leaves no count). `TrackBank.deletion_cause`
(new, int8, §4.5's codes) is set where the status is: `lifecycle.deletion_causes` takes the masks
`Tracker._confirm_or_delete` already forms and returns, per row, the code of the first true one in
§4.5's order, else 0; and `TrackOrientedMHT.hypothesise` returns each ended tree's track id and
cause in a new `Branching.ended`, which `Tracker._grow_trees` writes.

### What the building PR owns, in build order

It is order 6 of `spec/architecture-002-packages.md` §4: after spec 017 (pulsed detection: D81 adds
a validity mask to `_threshold_every_cell`, the source of `cfar_noise_w` and of
`_threshold_factor_per_cell`'s cell count) and the refactor PRs, before spec 018 (recorded IQ),
whose files build on these tables. Spec 020 (a particle filter) relies on it for the columns a
particle bank fills (`hit_history`, `n_lives`, `last_hit_time_s`, `age_scans`), which 020's A13
checks; if 020 merges first, this PR retrofits it (§3.2's list). 020's one track is never deleted.

1. **Bank and lifecycle**: `tracking/bank.py` (`hit_bits`, `deletion_cause`),
   `tracking/lifecycle.py` (`n_delete_scans`, `lives_remaining`, `deletion_causes`), `settings/`
   (`n_history_scans`, `n_delete_scans`); A2, A11 (lifecycle).
2. **Association record**: `tracking/record.py`, `tracking/tracker.py` (`last_record`, causes),
   `tracking/hypotheses.py` (MHT's causes, `Branching.ended`), `tracking/pmbm.py` (its record),
   `scenario_tracker.py` (each batch's record, last-offered `nis` and `plot_id`); A11 (MHT).
3. **Detection side**: `detection.py` (`Detection.cfar_noise_w`, filled by `cluster_detections`),
   `pipeline.py` (`Plots` carries extents and the cluster id; `noise_power_per_cell_w`); A5, A6.
4. **Writers**: `verify/stepper.py` (`metadata.json`), `verify/record_rows.py` (new: §4.6's columns,
   the `associations.csv` and `modes.csv` rows, for both writers), `verify/chain.py` (`geometry`,
   `detect`, `track`), `verify/doa.py` (fills the F and A columns before the file is written, §3.1),
   `verify/multitarget.py` (`plots.csv`, `tracks.csv`, `associations.csv`, `modes.csv`),
   `tests/test_scenarios.py`'s CSV checks; A1, A3, A4, A7–A10, A12, A13.
5. **The schema**: `spec/data-001-formats.md`. `datachip.py` and `tracking/imm.py` stay unchanged;
   spec 018 owns `recording.py` and the `iq` stage's `reference{k}` write.

## 7. Acceptance

| # | Criterion | Bound | Where |
| :--- | :--- | :--- | :--- |
| A1 | The no-change check: every shipped config's `[verify]` table passes unchanged with `n_delete_scans` absent | all checks | `tests/test_scenarios.py` |
| A2 | §5's seven oracle rows reproduced by the tracker's lifecycle on scripted hits | exact status, `n_lives`, `hit_history` per scan | `tests/tracking/test_lifecycle.py` (new) |
| A3 | A replay check: `associations.csv` replays the tracker per batch: every `assigned` row's (track, plot) is the pair that batch's update took; every track the batch offered that took nothing has one `miss` row; every track the batch does not cover has one `unseen` row and no other; `birth` rows equal the batch's new `track_id`s. Per scan, a track's `tracks.csv` `plot_id` is the `assigned` plot of the last batch that offered it, empty if that batch has its `miss` row | exact | `tests/test_scenarios.py`, the harness's three-scan fast run of `scenario_003_tracking` and `scenario_011_crossing` (16 batches a scan) |
| A4 | A replay check of `detections.csv` `track_id`: for an assigning tracker, the `assigned` or `birth` row's track; for a weighting tracker, the track of the largest-weight row for that detection when its weight exceeds 0.5 (recomputed from `associations.csv`); empty otherwise | exact | the same |
| A5 | Noise-only cells, K = 32: mean `snr_linear` 1 and mean `snr_cfar_linear` K/(K − 1) = +0.1379 dB, over 10⁵ cells | ±0.06 dB, four standard errors: `snr_linear`'s 0.0137 dB; `snr_cfar_linear`'s 0.0142 dB for independent cells is an upper bound, as shared training windows cut it to ≈ 0.003 dB (a 300-trial Monte Carlo gave 0.0130 and 0.0025 dB, its window unrecorded; 001's window, 16 training and 4 guard cells a side on one circular axis, gives 0.014 and 0.003 dB); seeded draw gave −0.0044 dB and +0.1308 dB | `tests/test_detection.py` |
| A6 | `noise_power_per_cell_w` against the mean of a noise-only map, per burst kind (§4.4's table) | ±0.15 dB, five independent-cell standard errors at the smallest map, as 001 S2's `noise_tolerance_db` (measured −0.0172, −0.0117, −0.0080 dB on 256 000, 25 600 and 2 097 152 cells; one standard error is 4.343/√cells dB: 0.009, 0.027, 0.003, for independent cells; pulse compression in S2 and the noise code's correlation in P1 correlate neighbouring range cells, so there it is a lower bound) | `tests/test_pipeline.py` |
| A7 | Scenario 001 S2, 20 scans: every scan's `snr_cfar_linear / snr_linear` lies in [−14.5, −8.0] dB, and the mean of dB within ±1 dB of −11.750 dB. S1 is recorded, not bounded: its per-scan ratio follows the straddle (−22.376 to −0.668 dB), so any bound on it is tied to the seed | as stated | `tests/test_scenarios.py`, slow |
| A8 | Round trip: every file read back with `csv` equals what was written, `repr` floats, `hit_history` keeping leading zeros; every run's `metadata.json` holds `radar:schema` `"3.0.0"` | exact | `tests/scripts/test_run_scenario.py` |
| A9 | A replay check: every gated pair's `nis` rebuilt from the file's `innovation_*` and S columns; for a single-model tracker, `log_likelihood` rebuilt once S is back in the tracker's units (each halved coordinate doubled, degrees to radians); `log_likelihood` − `log_likelihood_ratio` equals ln λ of the λ the tracker held for that pair (§3.3), recomputed from the configuration or the scan's clutter density; `measurement_*` − `innovation_*` is the same for every pair of one track in one batch (its ẑ) | 1e-9 relative (rounding only, inferred: the same arithmetic on floats that round-trip exactly, after the unit conversions; a NIS near 0 would need an absolute floor) | `tests/test_scenarios.py`, fast: `scenario_003_tracking`, `scenario_003_tracking_dual_prf` (the two 003 configs with a λ) and `scenario_011_crossing` |
| A10 | A replay check of `modes.csv`, per track, batch and scan: `probability` sums to 1, the last offering batch's equals `tracks.csv`'s `mode_probability_<mode>`, and it equals `predicted_probability` on a miss; the probability-weighted mode states equal the track's state (the §11.6.6 combination, through the layout's wrap) | probabilities 1e-12 absolute; states \|Σ_j μ_j x_j − x\| ≤ 1e-9 \|x\| + 1e-12 max_j \|x_j\| per coordinate: the code combines about the predicted mean, so a combined turn rate near 0 carries round-off of the modes' size (2.8e-17 rad/s seen over 2000 batches), which a relative bound alone fails | the same, fast: `scenario_011_manoeuvre` |
| A11 | `deletion_cause`: §5's cause column on scripted hits, and one scripted track per other §4.5 rule (`coast_time`, `existence`, `position_sigma`, MHT's `score_drop` and `pruned`), and an MHT tree that leaves the report before it is pruned still gets its `deleted` row | exact | `tests/tracking/test_lifecycle.py` (new), `tests/tracking/test_hypotheses.py`, fast |
| A12 | `truth.csv` acceleration: on `scenario_004_keystone_k2`, `Radar.geometry`'s R̈_b recomputed from the target's ENU motion (radial and monostatic, so the turning term is 0 there); a crossing target's turning term (\|v\|² − Ṙ²)/R against a central difference of the range; empty for a trajectory-file target | 1e-9 relative; 1e-6 relative; exact | `tests/test_scenarios.py`, fast; `tests/test_radar.py` |
| A13 | `crb_std_*` equals `FineEstimate.crb`, halved monostatic; `crb_std_azimuth_boresight_deg` equals `degrees(σ_u / sqrt(1 − u²))` from the same `DoaEstimate` source (§3.1) | exact | `tests/test_scenarios.py`, fast |
