# Readability pass, pages 05 to 13: running notes

The hand-over for this run, kept in the repo so the owner can follow it from any computer. The
cycle is the readability plugin's `check.md`; the to-do list is
`[tool.readability.code.page-named.planned]` in `pyproject.toml` (the `page-named` check), done
when only its `none` row is left. The briefs,
scripts and every report live on the owner's Mac in
`/Users/yuting/repos/radar-forge-readability-scratch` (`work/page-NN/`, each unit's
`lead-handback.md`); these notes say what they found. The notes of pages 1 to 4 are
`CLAUDE-readability.md` at local branch `archive/readability-pass-presquash` (`00772ab`).

## Where things stand

Wave 1 (pages 05, 07 and 09) is done: each unit's page, code round, judges and bug fixes are
merged into the pass branch, in units 09, 07 and 05 order. Waves 2 to 4 wait. The run that
finished it, from the second 5-hour stop on 2026-12-11, had an Opus 5.5 pass lead (high effort)
that also led unit 05, with a Fable session checking it (`pass-lead-wave1-finish.md` in the
scratch folder).

- **The pass branch** restarted at `main` (`cc19d25`, pull request 17, which holds everything
  the branch had) plus the vivid-voice clauses of `readability/write.md`. It was pushed with
  `--force-with-lease=refactor/readability-pass:4ddc6d9`. The old tip `4ddc6d9` differs from
  main only in one hunk of `signal.lfm_chirp`, where main's is newer.
- **Unit branches** `docs/readability-page-05`, `-07` and `-09` were deleted on 2026-12-14,
  each an ancestor of the pass branch. A unit reaches the pass branch only once its page, code
  and bug fixes are finished, by fast-forward after the pass lead rebases it.
- **Carried in on 2026-12-14** (radar-forge-d7, from local branches of the Windows laptop, now
  deleted; `pilot/readability` is kept whole as `pilot-readability.bundle` in that laptop's
  scratch folder):
  - the pages 1-4 follow-ups fix `d4cc1c3`, which pull request 17 missed;
  - three fixes from `pilot/readability`, each with a test seen failing first: 1-D OS-CFAR
    ranked its guard cells; `thermal_noise(-0.0)` raised; `matched_filter` lost the shape of a
    cube with no rows. The rest of pilot's signal and dsp fixes were here already;
  - **pilot's tracking rewrite**, eleven commits: the renames (`ScenarioTracker`,
    `Trajectory`, `DirectStateMeasurement`, `SphericalMeasurement`, `BistaticMeasurement`,
    `SphericalInitiator`, `DetectableTracks`, `TrackTrees`, `simulate_scans`), MHT split into
    `extension.py` and `global_hypotheses.py`, `bank.py`, `filter_steps.py`, a fix that leaves
    the tracker as it was when a scan or cue raises, page 6 rewritten, and the MHT pages as
    page 13 and its code walk 13b. Outputs byte-identical: all 34 CSVs of scenario 003's five
    variants (30 scans) and 011's six, before and after. One Fable judge read pages 6, 13 and
    13b; its FALSE and LINK findings and the pointer-sized LOST ones are mended and confirmed.
  Pilot's pages 1, 2 and 5, `docs/conventions/` and its dsp, detection and signal rewrites
  stay out: the pass superseded them.
- **Commits stay apart** (page, refactor, each fix) until the pull request, which squashes.

| Unit | Modules | Page | Left to do |
| :-- | :-- | :-- | :-- |
| 05 detection | `detection`, `pipeline` | done and merged | nothing |
| 07 range migration | `migration`, `verify/keystone`, `_fourier` | done and merged | nothing |
| 09 leakage cancellation | `clutter`, `verify/leakage` | done and merged | nothing |
| 06 tracking | `scenario_tracker`, eleven `tracking/` modules (with `bank`, `filter_steps`) | pilot's, judged once | wave 2: the full cycle; the judge's open items below |
| 08 the data chip | `datachip` | done on `docs/readability-page-08`, unpushed | the owner's choice on bug 39; rebase onto the pass branch |
| 06 tracking | `scenario_tracker`, eleven `tracking/` modules (with `bank`, `filter_steps`) | revised on `docs/readability-page-06`, unpushed | the code round (its list under Wave 2 by unit); bug 41 |
| 08 the data chip | `datachip` | new | wave 2 |
| 10 the receive array | `array` | new | wave 2; the `_SYMMETRY_TOLERANCE` comment; elevation by atan2, as `coordinates.py` (owner's pages 1-3 ruling, 2026-12-09: `array.py` still uses `arcsin`) |
| 08 the data chip | `datachip` | new | wave 2 |
| 10 the receive array | `array` | page, code round and fixes on `docs/readability-page-10`, unpushed | bug 40 and the names below, for unit 11 |
| 11 direction of arrival | `doa`, `verify/doa` | new | wave 3 |
| 12 the plot-level scene | `plot_simulator`, `trajectory` | new | wave 3; bugs 7 (its `trajectory` half) and 15 |
| 13 many targets | `verify/multitarget`, `tracking/` imm, hypotheses, extension, global_hypotheses, pmbm | pilot's 13 and 13b, judged once | wave 4, after 06 and 12: the full cycle |

## Who does what

- Pass lead: plans, briefs, rules, rebases, merges and pushes; writes no page and no code.
- Unit leads, writers, trims and checkers: Opus 5.5 at high effort. Cold readers: Sonnet 5.5.
- **The judge** (check.md: once, after the stop rule holds) is a fresh Fable agent, once for the
  page and once for the code. The owner, 2026-12-10: "feel free to ask for a fable check of the
  work thus far whenever needed!" The run ends with one Fable check across all new pages.

## Wave 1 by unit

**05 detection.** Rounds, reads as stated/pieced/elsewhere/missing, checker as
false/lost/rule/taste:
- round 1: opening 6/3/0/0, whole 4/7/0/0, segment 1/4/0/0; checker 7/2/7/4;
- round 2: opening 5/4/0/1, whole 5/6/0/0, segment 2/3/0/0; checker 2/0/4/5; trim 416 to 398;
- round 3: clause-sized, no checker; the page is 405 lines.

The Fable judge (`work/page-05/judge-page.md`) finds the page better for a practitioner and
mixed for a newcomer. Its six FALSE: the opening says an axis end keeps fewer training cells
(the pipeline wraps every map); "`cfar_detect` calls it itself" (it calls `_cfar`); the
`wrap_axes` default shown as `(-2,)` (it is `()`); the sidelobe merge "keeps a detection only if
no stronger one lies within" (it compares only with those already kept, and so does the
docstring at `pipeline.py:423`); the 15 % noise shortfall booked to the seed (12.8 % at 1e-5,
the rest hidden by the target's raised thresholds); "then step 9" unconditionally (pairing
needs two bursts). Ten LOST, among them the bistatic range, the fold's arithmetic, what
$-\ln P_{fa}$ is, and "CA" never expanded. Its eight proposed rule edits are in the merged
list below.

The second lead (2026-12-11) had a fresh Opus writer fix every FALSE and LOST but one (the
synthetic target; a second Fable judge ruled no reader needs it); that judge found 3 FALSE and
1 LOST from the fixes, mended and confirmed. Page 405 lines, opening 40. Code round: nothing a
caller sees moved (2201 seeded cases and 5 stepper runs, rerun by the lead); checker 2/0/6/8;
trim −23 docstring lines; code reads `detection` 0/8/0/0 before, 0/6/1/0 after, `pipeline`
1/6/1/0 both. Then the rename (`range_period_m`, its own `refactor(pipeline)!` commit) and bugs
5, 23 and 32. The Fable code judge (`work/page-05/judge-code.md`) finds both modules better for
both readers, with `detection` byte-identical over 20 820 seeded cases; its 2 FALSE and the
LOST pointer from `docs/interns/evt-thresholds.md` are mended and confirmed. Its FALSE on bug
23's message (more moved than false alarms: centroids in their last bit, since a clipped axis
averages absolute indices) is corrected in the next commit's body. Left open: `detection.py`
646 lines and `pipeline.py` 560 (R10 warns past 500); `_cfar` keeps 8 required parameters.
Merged at `e2d1d58`, rebased on `ba1a6e0` with no conflict: `check_text.py`, `check_code.py`,
`make lint type`, `make test-fast` (1960 passed, 1 skipped), slow `test_pipeline.py`,
`test_clutter.py`, `test_scenarios.py` and `test_migration.py` (47 passed, in 15 minutes at load
about 2), and the clustering timing test alone (2 passed).

**07 range migration.** A new page, 323 lines at round 1, 378 at the merge.
- round 1: whole 4/9/0/1, opening 3/5/0/1, segment 0/3/2/0; checker 8/1/10/10; trim -10;
- round 2: whole 7/6/0/0, opening 3/6/0/0, segment 2/2/1/0; checker 2/2/4/7; trim -3.

The method check: every step is the established one; Richards' 2014 keystone memo was opened;
no library has a keystone.

The second lead (2026-12-11) finished round 3 and read its diff: block A prints 34.42 and
59.21 dB, and 59.21 − 60.21 = −1.00 dB, as step 7 says. The Fable page judge found 3 FALSE and
4 LOST, all fixed and confirmed. Code round: nothing a caller sees moved (scenario 004's three
variants, 25 output files, and a 60-call fingerprint byte-identical, rerun by writer, checker
and lead); code cold reads `migration` 0/6/0/0 before, 1/5/0/0 after, `verify/keystone`
1/5/0/0 both; checker 2/0/6/4, every FALSE and RULE taken; trim −26 lines; the Fable code judge
found 4 FALSE and 7 LOST, five LOST fixed and two reached by pointers. Left open: the page is
378 lines against 323 at round 1; `migration.py` is 714 lines (R10 warns past 500); the page's
steps are not numbered in the order the chain runs. Merged at `b44fcf2`, rebased on `1feca1e`
with no code change: `make lint type`, `make test-fast` (1949 passed, 1 skipped), slow
`test_migration.py` and `test_datachip.py` (12 passed, in 2 minutes on a quiet machine), the
keystone working-set benchmark (4 passed).

**09 leakage cancellation.** A new page, 330 lines at round 1, 355 at the merge.
- round 1: whole 8/5/0/0, opening 5/3/1/0, segment 3/2/0/0; checker 5/1/5/7; trim -4;
- round 2: whole 7/5/0/0, opening 5/3/1/0, segment 3/2/0/0; checker 2/0/3/4; trim -4.

The method check agrees on every step; Colone 2009 and 2016 could not be opened (403), so the
page marks them *unverified*.

The second lead (2026-12-11) read round 3's diff and redid its numbers. The Fable page judge
found 1 FALSE and 4 LOST, all fixed; resumed, it found 1 more FALSE and an ambiguous sentence,
fixed in its words. Code round: nothing a caller sees moved (70 seeded arrays, 18 error texts
and scenario 005's three variants byte-identical, rerun by checker and judge); checker 3/0/9/7;
code cold reads `clutter` 2/4/0/0 before, 1/5/0/0 after, with misleading names down from 21 to
12, and `verify/leakage` 0/6/0/0 before, 1/5/0/0 after. The Fable code judge found the module
text true; its fixes are the last commit. Merged at `768ef90`: `make lint type`, `make
test-fast` (1934 passed, 1 skipped), slow `test_clutter.py` and `test_pipeline.py` (8 passed, in
89 minutes at load 150). The opening is 57 lines against write.md's 40.

## Wave 2 by unit

**08 the data chip** (2026-12-16, the Windows laptop, session "Datachip readability page 8": the
first unit under the readability plugin 0.1.0, one Opus 5.5 lead, no pass lead). Branch
`docs/readability-page-08` from `e10234a`: the page, a rule fix, the refactor, then 16 test,
fix and docs commits. The
scratch folder is that laptop's session scratchpad, `page-08/`.
- The method check (Opus, fresh) agrees on the crops, the five tone interpolators, HAF and the
  bound; CPF partly (O'Shea's slices, and |Ω| ≤ 4π/N is the module's prior); alternation partly
  (two fixed passes); `"grft"` is phase-only maximum likelihood, Xu et al.'s GFT, not their
  generalised Radon-Fourier transform. The page says so in its Limits.
- Page rounds, reads as stated/pieced/elsewhere/missing, checker as false/lost: round 1, whole
  6/6/0/0, opening 5/4/1/0, segment 3/4/1/6, checker 8/5; round 2, whole 8/4/0/0, opening
  6/3/0/0, segment 3/4/1/2, checker 3/2; round 3 clause-sized, the lead read its diff. The
  Fable page judge: better for both readers, 3 FALSE and 2 LOST, fixed; its confirm found 2 new
  harms (a cut qualifier, a range claim), mended by the lead.
- Code round: the Opus xhigh writer split `estimate_fine` into the page's steps (`_into_band`,
  `_focus_range`, `_estimate_delay`, `_fit_polynomial_phase`), 41 statements to 25. Its
  Horner-form unification of the slow-time phase moved `haf`, `cpf` and `grft` rates by up to
  2e-5 of a bound on chips with tens of radians of phase; the fingerprint and its 540 cases
  missed it, the Fable checker found it, the lead reverted it. Code cold reads 1/4/0/2 before,
  3/3/0/2 after, misleading names 20 to 8. The Fable code judge: better for both, nothing
  moved; a false name (`dechirped`), three lost reasons and a stale summary, fixed by hand.
  Proof: the fingerprint of every public call and all 12 files of scenarios 004 K1-K3 and 006
  resolved byte-identical, on the refactor and again after every fix.
- Fixes (Opus high), then a Fable fix check that found a 7-pulse guard refusing working phase
  chips, two self-contradicting order messages and two tests that passed on the old code; all
  fixed in follow-up commits. `datachip.py` is 755 lines (the check fails at 800).
**10 the receive array** (2026-12-16, the Windows laptop, session "Datachip readability page 8",
after unit 08; branch `docs/readability-page-10` from `a8f1e5a`, apart from unit 08's branch:
both edit the guide's index lines, so the second to merge resolves them). The page only: Fable's
weekly allowance stopped the unit before its code round.
- The method check (Opus, fresh) finds all eight steps the established method, with no bug;
  diagonal loading is uncited (Carlson 1988 is the usual source), and no reference's full text
  could be opened, so the page marks their claims *unverified*.
- Rounds, reads as stated/pieced/elsewhere/missing, checker as false/lost/rule/taste: round 1,
  whole 8/3/0/0, opening 1/4/1/1, segment 0/5/0/0, checker 2/4/2/5, trim 356 to 354; round 2,
  whole 6/4/0/1, opening 2/3/1/0, segment 2/3/0/1, checker 2/1/4/4, trim 359 to 355; round 3
  clause-sized, the lead read its diff. The Fable judge: better for both readers; 3 FALSE (MVDR
  cancelling "a second echo", true only of a coherent one; 0.82 ns for 0.77; page 11 described
  as written), 4 LOST from the docstrings, order, link and voice items; all fixed, its confirm
  clean. The page is 363 lines, its opening 40.
- **The code round** (2026-12-18, same session): the cold read before, 6/6/0/1 (diagonal
  loading's unit MISSING); an Opus xhigh writer, two rounds, closed the owed list (compass azimuth
  or azimuth from boresight for "bearing"; the tolerance's max(|coordinate|, 1 m) scale; n_rx d the
  aperture, each element counting for one spacing; M snapshots, K subarrays; each input's frame
  said once) and put the functions in the page's step order. The cold read after, 11/4/0/0. The
  Fable checker: nothing moved (all 85 fingerprint calls hash the same at full precision), four
  false docstrings, one lost reason, and `scenario.py`'s message changed: its own `fix(scenario)`
  commit. The Fable code judge: better for both readers; two false clauses (MVDR's least power is
  of the loaded R; the outermost elements' span), mended by the lead. Scenario 006, resolved and
  sub-Rayleigh, hashes the same. `refactor(array)` `fca04dd`, `fix(scenario)` `d502941`.
- **Fixes** (nine `fix(array)` commits, each test seen failing first, after a Fable fix check
  found five guards still open): `offset_direction_cosine` takes elevation by atan2 and folds
  azimuth half-open (the owner's 2026-12-09 ruling; elevations move by at most 2.5e-14 rad, and
  006's `truth.csv` by 8.9e-16 deg); refuses a direction behind the array (it came back mirrored in
  front) and no longer refuses in-face directions of a tilted array; non-finite or misshapen
  angles, directions, geometry, wavelengths, loading, counts and covariances are refused by name.
  `_validation.reals` still passes bool arrays, complex numbers and ragged lists: for the owner.
- **Rule edits the code judge proposed** (plugin, holds anywhere): a sentence cut from a module
  docstring moves to a function only if it says what that function takes, returns or assumes; an
  edge case gets one short line, the why is the page's; after a rename, read each sentence that
  held the old word and keep the new word's qualifier where it has two senses; a docstring writes
  the glossary's plain letter (no `\mathbf` in source); a claim about a function with an option is
  probed with the option set.
- **For unit 11**: the `azimuth_boresight_deg` column holds the cone angle arcsin u (a name
  needing judgement, listed); `doa.steering_u` and `doa.capon_spectrum` repeat `steering_vectors`
  and `mvdr_weights`. Proposed renames: `offset_direction_cosine` (it returns angles);
  `subarray(n_elements)` against `spatial_smoothing(n_subarray_elements)`; `spacing_wavelengths`
  against the TOML's `element_spacing_wavelengths`.

**06 tracking** (2026-12-18, the Windows laptop, session "Datachip readability page 8"; branch
`docs/readability-page-06` from `a8f1e5a`). The page only, revised; the code round waits.
- The method check (Opus, fresh) finds seven of nine steps the established method and every
  worked number reproduced. Partly: $q = 2\sigma_a^2\tau$ is Singer's long-step limit, and
  scenario 003 steps at $T = \tau$; `coalescence = "set"` is not Svensson et al.'s set JPDA (it
  hands each group's probability to its likeliest event); the JPDA hit rule (weights over one
  half) and `"confirmed_first"` have no source; $R_z$ = one bin over $\sqrt{12}$ is the error of
  a strong plot at its bin centre; the spherical seed is the measurement-conditioned mean, not
  Jiao et al.'s unbiased conversion. No book or paper could be opened.
- Rounds, reads as stated/pieced/elsewhere/missing, checker as false/lost/rule/taste: before,
  whole 9/1/0/2, opening 8/1/1/0; round 1 (38 edits), whole 11/1/0/0, opening 8/1/0/0, segment
  3/2/0/0, checker 3/3/4/2, trim 537 to 530; round 2, whole 9/2/0/0, opening 5/3/1/0, segment
  3/2/1/3, checker 2/2/2/3; round 3 clause-sized, the lead read its diff. The Fable judge: newcomer
  mixed, practitioner better; 2 FALSE (the set variant's "cluster" for "group"; Singer's 0.17,
  a three-state figure), the idea's mechanism and "confirmed" lost; all fixed, its confirm better
  for both. The page is 536 lines (474 before), its opening 53 (70); the growth is the Limits
  section's departures and bug 41, the scenario block and the covariance sum behind 32.7 m.
- **The code round owes**: `Coordinate.period`'s "unambiguous range" (the range period); the
  three `scenario_003_ukf_*.toml` comments, "correlation halves after 1 s, so tau = 1 s" (halving
  at 1 s is tau = 1/ln 2 = 1.44 s); `initiation.py`'s Jiao citation for the mean (Mo et al. 1998,
  or Duan, Han and Li 2004, for the unbiased conversion it beats; Jiao lacks pp. 1400-1405);
  `ConstantTurn`'s §6.2.2 (the CWNA blocks; the turn is probably §11.7, unverified); the scaled
  unscented transform (Julier 2002) cited nowhere; the name `"set"`, for the owner. The Try-it
  block stays 60 lines: `test_conventions` runs each block alone, so a split repeats its set-up.
- **Rule edits the page judge proposed** (write.md, holds anywhere): the idea names the
  mechanism, never only a count of steps; a term defined only by its opposite is undefined; a
  pointer replaces a number or a derivation, never the clause that says why; a number in Limits
  has a tested block; restating a docstring keeps its nouns; *unverified* once, at the reference
  entry; `--repeats` lists prose lines over 100 characters, and a touched paragraph is rewrapped.

## Bugs

Carried in, numbered as in the pages 1 to 4 notes: 5 `pipeline._pair` (unit 05); 7
`trajectory._starts`' shape (unit 12; its `figures` half is out of scope); 11
`migration.pulse_compress` with a channel axis (unit 07); 15
`plot_simulator.poisson_clutter_plots` at the radar (unit 12). New:

- **5, fixed** (`scenario`). Two bursts at one PRF loaded, then the range-Doppler stage stopped
  with `ValueError: the two rate periods must be different.` `load_scenario` now refuses a pair
  whose rate periods are equal, or whose smaller half-period is at or above
  `max_bistatic_range_rate_mps`.
- **23, fixed** (unit 05). `pipeline._detect` wraps a map's range axis (`wrap=True`, `wrap_axes=(0,
  1)`, a circular `_merge_sidelobes`) when `range_wraps` is false, on noise maps and range-gated
  maps alike. Scenario 005: a false alarm or two at the window's ends in 11 to 14 scans of 120. At
  1e-6 it moves the CFAR shortfall from 0.85 dB to 1.04 dB. The fix wraps range only when the axis
  spans its range period; every `[verify]` check of 004 and 005 reads the same, and the golden
  fingerprints of K1 and K2 drop from 7 to 6 detections in scan 0 (the owner, 2026-12-11: in the fix
  commit).
- **11, fixed** on unit 07's branch: `pulse_compress` compresses each channel of a whole-PRI
  cube as its own stream.
- **24, left as a documented limit** (unit 07 numbered it 23). The keystone at fold factor 0
  loses the target in silence past 745.75 m/s of range rate: 0.16 dB at −745 m/s, 1.3 dB at
  −750, 4.4 dB at −760. A load-time check on `max_bistatic_range_rate_mps` would guard the
  detector's prior, not the target; a check on the map's peak would inherit bug 31.
- **25, fixed** on unit 07's branch: `compensate_migration`, `fold_factor_search` and
  `second_order_keystone` refuse what `MigrationSettings` refuses (a negative
  `fold_factor_max`, a misspelt method, a non-integer fold factor, `method="none"` with a
  search, `jerks_mps3=[]`).
- **26, fixed** (`clutter`): `fill_notch` lowered cells, hiding a loaded fit's 39 dB leakage
  residual; the fill now only raises a cell to the noise. A notch of noise-like cells now
  averages 1 + 1/e of the noise power, 1.4 dB; the page says so.
- **27 to 30, fixed** (`clutter`, two also `settings`): a NaN or infinite diagonal loading; a
  NaN or infinite interference ratio in the expected depth; an order that is not an odd whole
  number; `fill_notch` with no taps. Side effect: a hand-made Wiener `odd_orders=[1]` now loads.
- **31, left for the owner** (unit 07 numbered it 27). `fold_factor_search` refuses at random
  on noise-only bursts, 25 of 200 scenario-004 fold-factor seeds, which stops the
  range-Doppler stage. A fix changes what a refusal does (a flag, not an error); page 7's
  Limits say so.
- **32, fixed** (`settings`; its lead numbered it 27): a NaN, infinite or negative
  `merge_range_bins` or `mean_shift_bandwidth_bins` loaded in silence (a NaN merge kept one
  detection a burst); `DetectionSettings` now refuses each. `cluster_detections` already
  refuses a bad bandwidth for direct callers.

- **33 to 38, fixed** (unit 08, `datachip`): `estimate_tone` returned N for a tone just
  below bin 0 and took 2-D, empty or `n_iterations < 1` input; `cramer_rao_bounds` returned
  nan or -0.0 for an infinite SNR, a zero PRF, a bandwidth not positive or a fractional pulse
  count, one message for three faults; the crops raised numpy's errors on a float centre or an
  empty axis and named `centre_bin`; `ChipProcessing` checked no field; a tone method took any
  `polynomial_order`; a one-bin chip or a band with no FFT bins failed inside numpy. Each now
  refuses by the caller's name, and each phase method has its own pulse floor (CPF and GRFT 3
  and 5 at orders 2 and 3, HAF 5 and 7).
- **39, left for the owner** (unit 08). The measured SNR divides the in-band signal by the
  full-band noise: 0.058 dB low on scenario 004, each bound about 0.7 % loose. The exact noise
  depends on its spectrum across range, which `ChipProcessing` does not carry. Either a field
  for it, filled by `verify/keystone` and `verify/doa`, or a flat-band limit on page 8; the
  lead recommends the limit.
- **40, open** (unit 10's writer; for unit 11): `verify/doa.py`'s `_estimate_rows` writes an
  estimate's `azimuth_deg` as the boresight plus arcsin u, which is not a compass azimuth off a
  level echo: a perfect estimate of scenario 006 F2's aircraft A at scan 0 gives 232.368°
  against the truth's 232.357°.
- **41, open** (unit 06's method check): `ScenarioTracker._associator` hands GNN
  `non_assignment_cost(P_D, P_G)`, a log-likelihood-ratio cut, whatever `cost` is;
  `cost = "nis"` with `detection_probability` loads, and an in-gate pair with NIS over 2.17 is
  left unassigned (at P_D 0.9, P_G 0.997: 14 % of true plots on range alone, 34 % on range and
  rate). No shipped TOML sets both. Fix: refuse the pair in `TrackingSettings`, or require the
  ratio cost. Page 6's Limits gives the workaround.

Each fix has a test seen failing first (`work/page-NN/bugs/`). No scenario 005 `[verify]`
outcome moved.

## Rulings

- Unit 09: the opening stays at about 55 lines against write.md's 40, since every paragraph
  feeds a reader's answer; for the owner to judge.
- Unit 07: the chirp-z is DFT interpolation, the band-limited interpolant the memo's windowed
  sinc approximates, not "as the memo asks".
- **The rename goes ahead** (the pass lead, 2026-12-11, agreeing with a second fresh agent's
  view in `work/page-05/rename-view.md`). `RangeDopplerProduct.unambiguous_range_m` holds the
  bistatic range period c/PRF, twice the textbooks' monostatic "unambiguous range" c/2PRF,
  and the product already names the same value `range_period_m`. So `range_period_m` becomes a
  required field holding the period of every map, and the field `unambiguous_range_m` and the
  property go. It is its own `refactor(pipeline)!:` commit in unit 05's code round.
- From units 07 and 09, for every unit: a page claim the code round finds false is fixed in
  the refactor commit; an error text a docstring contradicts waits for the fix commit; a
  judge's fix line is checked like any other; the last clause-sized fixes of a code round go to
  a fresh fixer, not the large writer; a local keeps an argument's name only while it holds the
  same value; "straddle loss" (page 4), never "scalloping".
- The vivid-voice commit went in on 2026-12-11. Main already held most of it; three clauses
  were added. The wave-1 pages were written before it, so their judges judge against it.

## Proposals

- **Page 6's open items from the carry's Fable judge** (2026-12-14): closed by unit 06's
  revision (2026-12-18), except the Try-it block's length; its rule edits stand.
- **`spec/tracker-001.md` here still has main's old names** (`ScanTracker`, `Coverage`, ...);
  the spec pass's branch renames them and merges separately, so it is left as main has it.

- **Richards' section numbers** (CFAR, the √12 floor, the dual-PRF tolerance): only the 1st
  edition's contents could be opened; the 2nd edition's numbers need a reader with the book.
- **Public renames** proposed by unit 07: `compensate_migration(keystone=)` to
  `interpolation=`; `CompensatedPulses.fold` and `.rate`;
  `FoldFactorSearch.doppler_cycles_per_pulse`; `RangeSpectrum.data_rfst()`; the stage
  `verify/keystone` to `verify/migration`. By unit 09: `ls_cancel_sliding(n_samples_per_block=)`,
  `doppler_notch_response_linear(n_samples_cancellation=)`, `Context.cancelled`. Each needs a
  second agent's view (`work/page-NN/writer-code.md`).
- **Wording** (unit 09): the glossary's batch row, `settings.py`'s "batch" messages, "full-CPI"
  in two scenario 005 TOMLs.
- **One test for "the range axis spans its circle"** (page 5's code judge):
  `round(range_period_m / range_bin_m) == n_range_bins` is written in `pipeline._burst_plots`
  and `verify/chain.py`'s `_hits`; a property on `RangeDopplerProduct` would hold it once.
- **`verify/chain.py`'s Pfa measurement** still runs `cfar_detect(wrap=True)` on gated and noise
  maps, which the pipeline now clips. Both aim at the same Pfa; mirroring the pipeline would move
  K1 to K3's measured numbers. Left as is (the owner, 2026-12-11).
- **Two symbols with two meanings** (the whole-set check): $P$ is a cell's power on page 5 and
  the count of basis columns on page 9; $k$ is Boltzmann's constant in the notation table and
  the OS-CFAR rank on page 5.
- **`tracking/motion.py`'s `Coordinate.period` docstring** says "unambiguous range" for the range
  period (unit 05's lead; unit 06's file, wave 2). `CLAUDE.md`'s CFAR row has no page pointer,
  where the migration and clutter rows have theirs.
- **Guards written twice**, in `clutter` and `settings` (unit 09).
- **Citations the code round dropped or coarsened** (unit 09): Colone's equation numbers,
  Haykin §9.8, Widrow §III, Kulpa, Bussgang eq. (20); for the owner, who has the texts.
- **Rule edits** from wave 1's judges: 59 proposals merged into 32, under "Rule edits
  proposed by wave 1" below. None is applied. Page 7's code judge left open which order wins
  when the page's order splits a group of related functions; the list says the page's.
  Since 2026-12-16 the rules are the readability plugin's (`nyuting/readability`): an edit
  that holds anywhere is a proposal to the plugin, one that holds only here goes to
  `readability/project.md` or `own-rules.md`.
- **For the plugin, from the swap** (2026-12-16), none filed:
  - **The GitHub maths rule** (`\mathrm{atan2}`, not `\operatorname{atan2}`) holds in any repo
    and belongs in `write.md`; it then leaves `own-rules.md`.
  - **The unit-suffix check's built-in tables are radar-forge's** (`rcs`, `prf`, `doppler`):
    move them to configuration, and this repo carries them in `pyproject.toml`.
  - **A tag per release, and no force push after one**: `plugin.json` stays at 0.1.0, so an
    installed copy may not update, and `uv.lock` pins a commit a force push orphans.
  - **`python.md` on `rng`**: say a project may define `rng=None`, so `own-rules.md`'s
    "no noise" reads as allowed, not as a conflict.

- **Unit 08's proposals**: `ChipProcessing.keystone_applied` is never read; HAF aliases in
  silence past one PRF of sweep; rename `"grft"` (to `"phase_ml"` or `"gft"`) and
  `noise_power_w` (to `noise_power_per_cell_w`).
- **Unit 08's plugin issues** (writer, checker, judges, code and fix rounds, each marked
  "holds anywhere" or "only here") are under
  [Plugin issues from unit 08](#plugin-issues-from-unit-08).

## Rule edits proposed by wave 1

Approve or reject each. "Pages 5, 7" means those pages' page judges, "code 9" page 9's code
judge; page 5's second page judge proposed none. Each group runs most-proposed first.

### write.md (17)
- **A cut and the trim keep each reason a claim rests on, and a pointer where a list moves** (pages
  7, 9; code 7). Example: page 7 cut why the keystone takes every target at once.
- **A cut or an insert keeps each sentence's parse: its "that is", one new term, one noun per "it"**
  (pages 5, 7). Example: page 7's "a band a fair fraction of the carrier". Check: `check_text.py`.
- **The opening leaves an edge or a trade-off to its step, with a pointer clause** (pages 5, 9).
  Example: a caveat in page 9's opening. Check: `check_text.py` prints the opening's line count.
- ***unverified* is marked once, in References; a claim "Limits" needs stays, marked** (pages 5, 9).
  Example: page 5's six marks inside steps; page 9 cut an unsourced claim "Limits" needed.
- **Numbered steps take an unnumbered method, named by step** (page 5). Example: page 5 had both.
- **A fact a tested block still prints stays** (page 5). Example: page 5 cut such bug entries.
- **Rule 1: a standard deviation is a sigma, an error one draw** (page 5). Example: page 5's.
- **A signature shows every default as the code has it, or none; "calls" only of a real call**
  (page 5). Example: `wrap_axes=(-2,)`, whose default is `()`.
- **A gap's account names its largest cause and its test** (page 5). Example: page 5's budget.
- **State the everyday picture before the sentence where it breaks** (page 7). Example: "A panning
  camera keeps one car sharp; the keystone holds every target", not "as no panning camera can".
- **Search earlier pages and `src/` before you bold a term** (page 7). Example: "scalloping".
- **"Page N" names a page that exists or says "(to come)"; each page has its index row** (page 7).
  Example: page 7 pointed at page 8. Checks: `check_text.py`; `tests/test_conventions.py`.
- **A long block is split unless its halves share more set-up than the split saves** (page 7).
  Example: page 7's split blocks each repeated their set-up.
- **A verb is true of each thing it takes, and a change keeps its "by"** (page 9). Example: "lifts
  its peak by 59.13 dB", not "lifts its peak 59.13 dB over the noise".
- **A variant's result lives in "Try it in a scenario"** (page 9). Example: page 9 put one earlier.
- **A sentence for a printed line comes before the takeaway** (page 9). Example: page 9's followed.
- **After a number moves, reread its unit; "at most", "ceiling", "bound" say their kind** (page 9).
  Example: page 9 said "at most" of a ceiling that is an average.

### code.md (11)
- **A rename, a wrap change or a cut module docstring ends with a `git grep` of the whole repo**
  (code 5, 9; page 9). Example: the rename missed `config/`, the wrap fix `chain.py`.
- **A function's own docstring gives its Returns and array shapes, not a caller or a `:func:`**
  (code 5, 7, 9). Example: `cfar_detect_2d`'s return became a pointer.
- **A module docstring's shared lines hold its shared conventions and coined words** (code 7, 9).
  Example: page 9's "segment" and "chunk" had no home but a body comment.
- **Across groups the page's order wins; shared guards form one group, first or last** (code 5, 7).
  Example: `second_order_keystone` sits 370 lines below `keystone`.
- **A page sentence translating code symbols is a rename owed** (code 7). Example: $f_0$ for $f_c$.
- **A moved constant keeps its comment; no shape comment gives its value** (code 7).
  Example: page 7's constants moved above their user without their comments.
- **`check_code.py` fails `i_*` and `*_idx` names** (code 7). Example: page 7's code kept an `i_`.
- **A citation coarsens to the work alone before it goes; a defining function keeps a source**
  (code 9). Example: two of page 9's relations lost theirs, where `Colone [4]_` would do.
- **A parameter is never rebound to its resolved value** (code 9). Example: `n_samples_per_batch`.
- **A function fits in about 60 formatted lines too** (code 9). Example: page 9's spelt-out names
  wrapped. Check: `check_code.py --measure` prints each function's lines and statements.
- **A guard uses `radar_forge._validation` where one fits; a fix greps sibling arguments** (code 9).
  Example: page 9's hand-written guards left siblings with the same hole.

### check.md (3)
- **The checker greps `src/` for each "no X", and checks a shared type against all its builders**
  (page 7; code 7). Example: one module checked for "no X"; `KeystoneResult` from one keystone.
- **A text the rewrite contradicts goes on a list: docstrings to the code round, frozen errors to
  the owner** (page 7; code 7). Example: page 7's four docstring lines.
- **Each section the code cites is in the page's References** (code 9). Example: page 9's differed.

### commit.md (1)
- **A commit says what moved from outputs compared before and after, and only numbers a script
  printed** (code 5, 9). Example: page 5's fix message reasoned from the cause.

### Already covered (7)
- write.md: rule 3's "each with its reason" (page 7; only "where raised" is new); rule 2's
  "symbols … count. After a cut, search again" (page 5); rule 11's "each option a decision beat".
- code.md: "one symbol per quantity" (code 7); "no … list of callers" (code 5); "One word per
  concept" (code 9); "a private signature is not a contract" (code 5, `_cfar` by position).

## Plugin issues from unit 08

The page 8 trial's list (session "Datachip readability page 8", 2026-12-16), kept here
because its scratchpad copy does not last. **anywhere** is a gap in the plugin, a proposal to
`nyuting/readability`, none filed; **only here** is this repo's project file, own rules or
machine.

### Harness and set-up
- **anywhere** A Fable subagent's Write of its report file is refused ("subagents return
  findings as text"), so check.md's "write the report to <out>" fails; the lead saves it.
  Opus agents could write files.
- **anywhere** project.md links the rules on GitHub main; the cache is 0.1.0; nothing pins a
  version, so a brief can cite rules that differ from those loaded.
- **only here** own-rules.md said parabolic bias is "a fifth of a bin"; it is 0.234 (fixed in
  b4ff1f3).

### Writer (write.md)
- **anywhere** The opening's "list the method in order" clashes with write.md letting the
  opening drop the summary.
- **anywhere** A new page has no "before" and no length table: the judge and the trim lack a
  baseline. Suggest: for a new page, "before" is the module's docstrings.
- **anywhere** "One home a fact" clashes with "a table gives full precision, an example
  rounds": which is the home?
- **anywhere** Is a source another agent opened (the method check) "opened" for the writer?
- **anywhere** The README says "a test compares each output"; write.md says "a run".
- **anywhere** A "partly" verdict of the method check has no home on the page (Limits? a
  note?).
- **anywhere** Do imports count in a code block's 20 lines?
- **only here** "Headings tell the story" clashes with project.md's fixed section names.
- **anywhere** A field symbol that clashes with the glossary (f_0 for f_c) has no rule.
- **anywhere** Writer step 4 should include docstrings that contradict the page.

### Checker (check.md)
- **anywhere** May the checker cite the method check as opened?
- **anywhere** No tag for a missing edge (an input the page never mentions).
- **anywhere** "A step's first line names its function" fails when steps are lines of one
  function, or one step spans two functions.
- **anywhere** Run lines quoted on a page drift untested.
- **only here** own-rules Units 1's scope.
- **anywhere** The checker has no tag list of its own.
- **anywhere** Who may make a cut the trim refused?
- **anywhere** A rounded setting (28.89 dB) beside results computed at 28.886.
- **anywhere** The checker should check chain placement and "returns" claims, and flag
  undefined acronyms.

### Judge (from the page judge and the code judge)
- **anywhere** Edges past two move to Limits; a proposal goes in the hand-back, not the page.
- **only here** project.md: a new page's index list (which README rows to add).
- **anywhere** A second form that differs only in rounding: code.md asks for a comment, and
  the judge found three such comments describe the rewrite, not the method. Suggest: keep it
  and say so once, at the function that owns the formula; unify in its own commit.
- **anywhere** "Spell names out" never checks that the new name is true: `dechirped` for a
  removed cubic collided with page 7's dechirp. Suggest: search the glossary and pages first.
- **anywhere** Cutting a docstring to the page dropped reasons (why the CPF search is
  limited, why an FMCW band is one-sided, the unit of c_p). Suggest: a reason counts as a
  statement when the checker finds where each removed statement lives.
- **anywhere** A measured threshold in a docstring ("under about a bin") names its test or
  goes to the page's Limits.
- **anywhere** When a helper moves into a shared module, re-read that module's summary line.

### Code round
- **anywhere** "Top-down" clashes with "defined before use" for public helpers called by
  private ones.
- **anywhere** No ruling on unifying two formulas identical on saved cases but not provably:
  here the unification moved public output by up to 2e-5 of a bound, unseen by the fingerprint
  and 540 writer cases, found by the checker on large-phase chips. Suggest: the fingerprint
  must include rounding-stress inputs (large phase, large N).
- **anywhere** "Reach every branch" doesn't ask for rounding-stress inputs.
- **anywhere** "Each revision shorter" clashes with one function a step (592 -> 633 lines).
- **anywhere** How to cite an implementation that lives in a private shared module.

### Fix round
- **anywhere** No rule says whether a bin index is a count (TypeError for a float) or a value
  (ValueError).
- **only here** `_validation` has no "any integer" guard (a fold factor, a wrapping bin), so
  the fix writer wrote `datachip._integer`, which at first disagreed with `count` on 0-d arrays.
- **anywhere** "Guards first" does not cover a guard that needs a computed quantity (the band's
  FFT bins, known only inside the band step).
- **anywhere** "Infinite refused, NaN missing" is ambiguous for complex values (1j*inf is
  nan+infj).
- **anywhere** A minimum-size guard was set where the output was finite, not where it was
  right, and stated on the page as the method's need: a 7-pulse floor refused chips CPF fits
  exactly. Suggest: a floor is set where the estimate matches the truth, per method and order.
- **anywhere** A test whose regex matched the old message passed on the old code: test.md's
  "seen failing first" should say the match must be the new message's own words.
- **only here** `make lint` runs `ruff format --check .`, which formats Markdown code blocks;
  the commit hook formats only `.py`, so a page's unformatted block passes the hook and fails
  the gate.
- **only here** (Windows) Python's `write_text` writes CRLF; `.gitattributes` normalises the
  blob, but the working copy diffs. Use `write_bytes` or `newline=""`.

### From unit 10
- **anywhere** Running `readability-text --repeats` from an agent outside the repo built a
  `.venv` inside the plugin's cache folder.
- **anywhere** A claim over a class of inputs ("a second echo", "both") was run on one member
  only. Proposed for check.md's checker step 3: "A claim that names a class of inputs (any,
  every, a second ...) is run on one member the writer did not use; if it fails there, the claim
  names the case that was run."
- **anywhere** A new page has no removed passage for the checker to walk, so four docstring
  facts were lost. Proposed for check.md: "For a new guide page, the module's docstrings are the
  removed passage: each of their statements, raises and second names is on the page or still in
  a docstring the page's step names."
- **anywhere** Pointers described a page not yet written in the present tense. Proposed for
  write.md: "A page not yet written is cited once, as '(to come)'; what it will hold is stated of
  the module that exists, in the present tense."
- **anywhere** Proposed for write.md, worked-value columns: "A worked-value cell holds the
  number, never 'the example's'." The repeats check then flags the number against the opening;
  the judge ruled both copies right.

## Checks owed

Opus checks the earlier ruling would have Fable re-check: every checker of rounds 1 and 2 of
units 05, 07 and 09.

**The whole-set check of wave 1** (Fable, 2026-12-11, at `776639f`) read these notes against git
and the three pages together. Every link between pages resolves; no `unambiguous_range_m`, old
function name or banned word (frame, dwell, scalloping) is left in the pages or `src/`; every
`CLAUDE.md` maths-table name for the seven modules exists. One seam was tested: page 9's "12.37
dB threshold factor" survives bug 23's clipping, since its aircraft sits 87 cells from the
window's end. It found nothing false. Of its three findings, two are under Proposals; the
third is mended (the owner, 2026-12-11): the guide README's chain list numbered range migration
step 7, after tracks, and now gives it leakage cancellation's form, a stage inside the chain, so
"pages 2 to 6 follow the chain" holds. It did not
re-judge each page or module, which the six unit judges did, nor rerun a gate.

## Usage

The owner's reading on 2026-12-11, at the 5-hour reset: 5-hour 0 %, weekly 78 %, Fable 61 %.
Wave 1's page rounds used one whole 5-hour window, and its code rounds most of a second. At
11:50 the same day every limit had reset (0, 0, 0). The ledger is `~/.claude/usage.md` on the
owner's Mac.

## Resume prompt

Start the pass lead from the pass worktree with the sibling folders added:
`cd /Users/yuting/repos/radar-forge-readability-pass && claude --add-dir /Users/yuting/repos`.
On another computer, clone the repo and fetch the three unit branches; the scratch folder is
not there, so work from these notes.

```text
You lead the readability pass over radar-forge, wave 2: pages 06 (tracking), 08 (the data
chip) and 10 (the receive array). Read CLAUDE.md, then CLAUDE-readability.md (all of it),
then the readability plugin's rules/README.md, check.md, write.md and code.md "Reading the
code", and readability/project.md with own-rules.md. You plan,
brief, rule, rebase, merge and push; you write no page and no code. Fetch first. Start one
worktree and branch per unit (docs/readability-page-NN) from refactor/readability-pass, and
one unit lead each, as wave 1 did; the briefs it used are in the scratch folder on the
owner's Mac (unit-lead.md, unit-lead-0513.md), or rebuild them from these notes. Take each
unit to a finished pair: page, Fable judge, code round, Fable code judge, bug fixes each
with a test seen failing first. Merge each into refactor/readability-pass, run the gates
(readability-text, readability-code, make lint type, make test-fast, the slow tests its checker
names, with two numpy threads a process; never make test, make check, a bare uv run pytest
or a CI dispatch), update these notes in a docs(readability) commit, push, and read the
push's own output. Ask the owner first about the open proposals above that touch wave 2
(unit 05's lead flagged tracking/motion.py's Coordinate.period docstring, which says
"unambiguous range" for the range period).
```
