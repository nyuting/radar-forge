# Judge's report: five proposed renames (A to E)

Judged read-only in `/Users/yuting/repos/radar-forge-readability-pass` at `0128f9c`
(`refactor/readability-pass`). No test was run and nothing was edited. Line counts are
whole-word `grep -rnw` over `src tests config scripts docs spec readability CLAUDE.md README.md`
(compiled `.pyc` files excluded).

## Verdicts

| | Proposal | Verdict | Reason in one sentence |
| :-- | :-- | :-- | :-- |
| A | `Radar.unambiguous_*` to `*_period_*` | **GO** | The same quantity already has the name `range_period_m` / `rate_period_mps` on the map, and the old name claims a textbook quantity it is not: two pages carry a "looks like a bug" entry to explain it. |
| B | `report_probability` to `detection_probability` | **GO** | It is a detection probability, every other one in the library is spelt that way, and the cost is 10 lines. |
| C | "batch" three ways | **GO** for senses 2 and 3, no public rename | The tracker hand-over already has public names (`n_sectors`, `sector_index`, `tracking.Scan`); `Batch` is an unexported alias that names the result, not the batch. |
| D | "stage" two ways | **NO** rename, either side | The reader's trouble is the two cuts (`rd` runs CFAR), which no word change fixes; the stepper's "stage" is on 226 lines in 73 files and "step" is already the page's numbered step. |
| E | `_check_dwell` to `_check_burst` | **GO** | Private, 4 lines, one file; no public name holds "dwell". |

## What the rules say about a rename and a break

- `readability/check.md`, "Renames": "Start from a table: old name, new name, the field's name
  with its source, where it applies, and what to leave alone" and "End by searching the code,
  the pages and the specs for each old name."
- `readability/check.md`: "May a writer rename a public name? No: it lists proposals and the
  owner decides". The pass notes (`CLAUDE-readability.md`, "Decisions taken") record the owner's
  delegation: "a public rename ... go ahead once a second agent and the lead both judge it
  sound, and are logged here." So each GO below still needs the lead's agreement and a line in
  that table.
- `readability/review.md`: "**Break deliberately**: no compatibility shims; `!` and a
  `BREAKING CHANGE:` footer." `readability/commit.md`: "A breaking change takes `!` after the
  type or scope and a `BREAKING CHANGE:` paragraph saying what callers must do."
- `readability/code.md` §3: "A coined or older name loses, unless renaming it would break a
  released API". Nothing is released: `pyproject.toml` says `version = "0.0.0"` and the only
  tag is `archive/pre-rewrite`.

**Deprecation alias: none, for any of A to E.** The rule forbids a shim, there is no release,
and the precedent is commit `12c6fc8` (#11), which renamed some forty names with one
`BREAKING CHANGE:` line each and no alias, among them `fold_span_mps -> rate_period_mps`,
`stepper.spans -> periods` and `pd_aircraft -> detection_probability_aircraft`. A and B are
that pass's leftovers. An alias would also keep the second word alive, which is the fault being
fixed.

---

## A. `Radar.unambiguous_*` -> `*_period_*`: GO

**Why.** Three independent grounds, all from the code and pages:

1. One quantity, two names. `tests/test_pipeline.py:568` asserts
   `product.range_period_m == radar.unambiguous_bistatic_range_m`, and the Notation table has
   to list both names in one cell (`docs/user-guide/README.md:87-88`). code.md §3: "Names that
   go together match across modules".
2. The old name is less accurate than the new one. "Unambiguous range" is the textbook's
   one-sided monostatic `c / 2 PRF`; this property is the whole route-length width, twice that
   (four times, for rate). Pages 1 and 4 each need an entry under "things that look like bugs"
   for it (`01-radar-and-link-budget.md:336`, `04-range-doppler-processing.md:260`: "is
   30.59 m/s, twice the edge of the axis"). For FMCW it is not even the physical reach:
   `01-radar-and-link-budget.md:280` says S3's bursts "reach cλ and no more, although
   `unambiguous_bistatic_range_m` reports 119.917 km ... that property is where the map's range
   axis wraps". "Period" says exactly what is computed.
3. The rule already exists: CLAUDE.md "period (span in prose; `*_period_*` in names)", code.md
   §3.3 "its *period*, `*_period_*` in a name", and `dsp.fold_range_rate_mps(range_rate_mps,
   period_mps)` takes it.

**`unambiguous_delay_s` goes with them, to `delay_period_s`.** Its own docstring opens "Delay
period the map wraps at", and `range_period_m = c * delay_period_s` should read as one family.
For a noise code it stays `inf`: an infinite period folds nothing, which reads correctly.

**One name the proposal missed.** `RangeDopplerProduct.unambiguous_range_m`
(`pipeline.py:241,249,266,267`; `tests/test_pipeline.py:630`) is a public dataclass field and
would be the last `unambiguous_*` name. It is the range period given explicitly when the map is
a gated window. It cannot take `range_period_m` (the property). I suggest
`gated_range_period_m`; the lead or writer may prefer another, but it should not be left.

**Rename table**

| Old | New | Lines | Files |
| :-- | :-- | --: | :-- |
| `Radar.unambiguous_bistatic_range_m` | `Radar.range_period_m` | 25 | `CLAUDE.md` 1; `docs/user-guide/01-…` 6, `03-…` 4, `04-…` 1, `README.md` 1; `src/radar_forge/radar.py` 2, `pipeline.py` 1, `verify/chain.py` 2; `tests/test_radar.py` 5, `test_pipeline.py` 2 |
| `Radar.unambiguous_bistatic_range_rate_mps` | `Radar.rate_period_mps` | 24 | `CLAUDE.md` 1; `01-…` 7, `02-…` 1, `04-…` 5, `README.md` 1; `radar.py` 1, `verify/chain.py` 1, `verify/doa.py` 2; `test_radar.py` 3, `test_pipeline.py` 1, `test_signal.py` 1 |
| `Radar.unambiguous_delay_s` | `Radar.delay_period_s` | 9 | `CLAUDE.md` 1; `01-…` 3; `radar.py` 2, `pipeline.py` 1; `test_radar.py` 2 |
| `RangeDopplerProduct.unambiguous_range_m` (field; judge's addition) | `gated_range_period_m` | 5 | `pipeline.py` 4; `test_pipeline.py` 1 |
| printed keys `unambiguous_bistatic_range_m`, `unambiguous_bistatic_range_rate_mps` of the `geometry` stage | `range_period_m`, `rate_period_mps` | (in the rows above) | `verify/chain.py:80-81` |

Union: **60 distinct lines in 13 files** (src 16 in 4, tests 15 in 3, guide 28 in 5,
`CLAUDE.md` 1). Follow-ons in the same commit, not counted: four test function names
(`tests/test_radar.py:133,145,152`, `tests/test_pipeline.py:202`), the `geometry` docstring
"unambiguous limits" (`verify/chain.py:60`), page 1's table labels and its symbol `τ_ua`.

**Leave alone.** "Unambiguous" as a prose adjective (config descriptions,
`tracking/motion.py:109`, the intern tasks, spec 008): it is the field's word and the glossary's
"Elsewhere" column maps it. `scan_period_s`. The textbook symbols `R_ua`, `v_ua` on page 1,
which are there to compare.

**Three accuracy duties that come with the names**

- `Radar.range_resolution_m` is monostatic (`c/2B`) and will sit beside a route-length
  `Radar.range_period_m`, with "bistatic" gone from the name. The docstring must keep saying it
  ("half of it monostatic") and add that it is twice the textbook's `R_ua` pulsed. I weighed
  `bistatic_range_period_m` and rejected it: it would not match the map's names, and the
  glossary defines a period as route length.
- For a noise radar the two same-named attributes disagree: `Radar.range_period_m` is `inf`,
  `RangeDopplerProduct.range_period_m` is the lag window's width with `range_wraps = False`
  (`pipeline.py:331`; the test at `tests/test_pipeline.py:211` skips noise for this reason).
  Today different names hide it. One sentence in the property's docstring, not a behaviour
  change.
- The two "looks like a bug" entries shrink or go; the Notation table's last column drops to
  one name a row.

**What breaks for a user.** Three `Radar` attributes and one `RangeDopplerProduct` field or
keyword. Two lines the `geometry` stage prints, and the same two keys in `Report.values`. No
TOML key (`[verify]` holds neither name; I searched `config/`), no CSV header (the values are
"printed ... not written", `spec/data-001-formats.md:60`), no golden data
(`scripts/regen_golden.py`'s `FINGERPRINT` does not list them), no notebook (there is none).
The guide's printed blocks change: `01-…:306-307`, and the tested example on `03-…:178,194`,
whose printed label is the old name.

**When.** The guide's examples run under `tests/test_conventions.py`, so code, tests and pages
1 to 4 must change in one commit. Four unit worktrees hold uncommitted edits to those pages
(`radar-forge-page-01` 14 lines with an old name, `-page-02` 1, `-page-03` 4, `-glossary` the
two Notation rows). Land A on the pass branch as one mechanical commit, then each unit rebases
and keeps its own text with the new names. Sequencing is the lead's; it is not a reason to wait.

**Tests after.** `tests/test_radar.py`, `tests/test_pipeline.py`, `tests/test_signal.py`,
`tests/test_conventions.py` (the doctest at `radar.py:274`, the guide examples, the
public-name checks), `tests/test_scenarios.py` fast tier (it runs `geometry` for every config
and `verify/doa.py` for 006). Then `make test-fast` as the gate, and `make type`.

**Draft footer.** `BREAKING CHANGE: Radar.unambiguous_bistatic_range_m -> range_period_m;
Radar.unambiguous_bistatic_range_rate_mps -> rate_period_mps; Radar.unambiguous_delay_s ->
delay_period_s; RangeDopplerProduct.unambiguous_range_m -> gated_range_period_m; the geometry
stage prints range_period_m and rate_period_mps.`

---

## B. `FixedDiscretes.report_probability` -> `detection_probability`: GO

**Why.** A fixed discrete is a real scatterer the radar detects on some scans: the quantity is
a detection probability, and the library spells every other one that way
(`[sensor] detection_probability_aircraft`, `_bird`, `_notch`; `[tracking]
detection_probability`; the function `plot_simulator.detection_probability`). "Report" is also
a second word for "plot" in that class's docstrings, and `Report` is the stepper's class.

The checker's count holds: 8 lines in `src/`, 1 TOML key.

| Old | New | Lines | Files |
| :-- | :-- | --: | :-- |
| `FixedDiscretes.report_probability`, `FixedDiscretes.uniform(report_probability=)`, TOML `[clutter_plots.discretes] report_probability` | `detection_probability` | 10 | `src/radar_forge/plot_simulator.py` 6, `scenario.py` 1, `verify/multitarget.py` 1; `config/scenario_011_terminal_dense.toml` 1; `docs/user-guide/README.md` 1 (the "excepted" clause, deleted) |

Same commit, wording only: the two docstrings ("each reported with", "Return this scan's
reports") become "detected" and "plots"; the TOML comment "each reported half the scans"; the
test name `tests/test_plot_simulator.py:159` (`..._and_report_half_the_time`).

**Two notes.** (1) The glossary has no "detection probability" row; the reason given said it
has. Either add a short row or only drop the exception clause; the names carry it already.
(2) In `plot_simulator.py` the parameter of `FixedDiscretes.uniform` will have the name of the
module's function `detection_probability`. code.md §3 forbids shadowing "with a local or loop
variable"; a parameter is not named there and no enabled ruff rule fires, and the three-line
method does not call the function. Acceptable; say so in review.

**What breaks.** One TOML key in one shipped scenario; an old TOML fails loudly by name
(`scenario._keys` refuses unknown keys). The dataclass field and the `uniform` keyword. No CSV
header, no `[verify]` key, no golden number (a rename moves no value), no notebook.

**Tests after.** `tests/test_plot_simulator.py` (fast, and its slow test at line 255, which
loads the dense scenario), `tests/test_scan_tracker.py`, `tests/tracking/test_hypotheses.py`,
`tests/test_scenarios.py -k terminal_dense`, `tests/test_conventions.py`.

**Draft footer.** `BREAKING CHANGE: FixedDiscretes.report_probability -> detection_probability
(field, FixedDiscretes.uniform keyword and the [clutter_plots.discretes] key).`

---

## C. "batch" three ways: GO for senses 2 and 3; no public rename

**Sense 1 keeps the word.** It is the field's: the batches algorithm (`dsp.py:286`, Kulpa) and
Colone's batched cancellation. Public names: `dsp.batched_correlation`,
`n_samples_per_batch`, `clutter.ls_cancel_batched`.

**Sense 2 (what a scan or sector hands the tracker): fix it; the public names already exist.**
- The collision is real, not theoretical: `settings.py` uses sense 1 at lines 260-300
  (`[cancellation] n_samples_per_batch`) and sense 2 at line 180 (`[sensor]`, "`n_sectors`
  batches"), and CLAUDE.md's maths table has "batched correlation" and "one batch staring, a
  batch a sector rotating" sixteen rows apart.
- No public rename is needed. The slice is a **sector** (`n_sectors`, `sector_index`,
  `PlotScan.sector`), and what the tracker takes at once is a `tracking.Scan` ("Everything one
  sensor measured at one time"). Prose: "a sector's plots", "one `Scan` a sector", "a staring
  radar's scan is one sector". I agree with the proposed wording.
- `Batch` is not public in practice: it is not in `scan_tracker.__all__`
  (`["VARIANTS", "ScanTracker", "tracker_name"]`), nothing imports it, and it is misnamed
  anyway: `tuple[TrackBank, AssociationWeights | None]` is the *result* of one tracker call,
  which page 6 calls "one `(bank, association)` pair".

| Old | New (suggested) | Lines | File |
| :-- | :-- | --: | :-- |
| `Batch` (unexported alias) | `BankAndAssociation` | 5 | `src/radar_forge/scan_tracker.py:90,344,485,523,536` |
| `ScanTracker._batch` (private) | `_track` | 3 | `src/radar_forge/scan_tracker.py:353,511,523` |
| the word "batch", sense 2, prose | "sector", "a sector's plots", "one `Scan`" | 39 in all, the 7 name lines included | `scan_tracker.py` 23; `settings.py` 1 (line 180); `plot_simulator.py` 2 (329, 352: "batched in"); `CLAUDE.md` 1 (line 112); `docs/user-guide/06-tracking.md` 5; `spec/tracker-001.md` 1 (line 247); `config/scenario_011_cst_sweep.toml` 2, `scenario_011_manoeuvre.toml` 1 (comments); `tests/test_scan_tracker.py` 2, `tests/test_plot_simulator.py` 1 |

Worth its size: yes. 39 lines in 10 files, no behaviour, nothing a user imports. Page 6's five
lines are due a rewrite in the page 6 and page 13 units; decide the words now (glossary row,
CLAUDE.md line 112, a ruling in the notes), change the code lines now or with that unit as the
lead prefers. `refactor(tracking):` with no `!`.

**Sense 3 (NumPy-style): "vectorised", in docstrings and comments, with each module's unit.**
"Vectorised" is already code.md's word ("Vectorise the maths, loop the bookkeeping"). 12 lines
in `src/` (`tracking/__init__.py:1`, `filters.py:5`, `motion.py:1`, `measurement.py:1`,
`tracker.py:422,477`, `imm.py:223,307`, `migration.py:555`, `verify/multitarget.py:165`,
`__init__.py:17`, `plot_simulator.py:245`) and 8 in documents (`06-tracking.md:133`,
`spec/tracker-001.md:8,29,47,267,269,277`, `README.md:37`). "One batched Cholesky
factorisation" reads best as "one stacked" (NumPy's and tracker-001's word). Test names in
`tests/tracking/` that say "batched" follow when their unit is done. Not a sweep of its own.

**The glossary row for the sense kept** should cover both sizes of it, since scenario 005's
TOML holds both: the correlation batch (50 µs, one slow-time sample,
`dsp.batched_correlation(n_samples_per_batch=)`) and the cancellation batch (6.4 ms,
`[cancellation] n_samples_per_batch`). **Later, for the `clutter.py` unit:** the cancellation
batch is also called a "block" (`clutter.ls_cancel_sliding(n_samples_per_block=)`, public, and
"block by block" in docstrings). Not judged here.

**Also for the glossary, no rename:** a rotating radar's scan reaches the tracker as
`n_sectors` objects of class `tracking.Scan`, so the class holds a sector's measurements. The
"scan" row should say so in a clause. Renaming `tracking.Scan` is not proposed.

**What breaks.** Nothing.

**Tests after.** `tests/test_scan_tracker.py`, `tests/test_plot_simulator.py`,
`tests/test_conventions.py`, `make type` (the alias).

---

## D. "stage" two ways: NO rename; one definition with the mapping

**Why not rename the stepper's "stage".** It is public everywhere: the `stepper.stage`
decorator, `STAGES`, `Check.stage`, `Context.stages`, `run(stages=)`, the `[verify] stages` key
in all 25 scenario TOMLs, `--stop-after`, `spec/data-001-formats.md` (9 lines). "Stage" as a
whole word is on 226 lines in 73 files, about 16 of them the guide's sense. And "step" is
taken: a page's numbered steps, which code.md 11.1 binds to code ("One function per step, in
the page's order, named with the step's title"). The rename would move the double meaning, at
the price of every scenario file.

**Why not rename the guide's "stage".** It is prose only, but the heading "What this stage
does" is fixed across six pages by `readability/write.md:62`, three unit worktrees are
rewriting those pages now, and no candidate word is free.

**The real fault is the cut, and a word cannot fix it.** Confirmed in `verify/chain.py`:
`geometry` records the link budget and the periods (pages 1 and 2); `rd` runs
`scan_plots` (line 210), which is CFAR, clustering and dual-PRF pairing, all of page 5;
`detect` only scores those plots and writes `detections.csv`. A reader who stops after `rd`
has detections whatever the two things are called.

**Do instead (glossary unit, prose only).** Give the row one meaning and state the two cuts as
facts. Round 2's row says "a solid box of the diagram, or, in a scenario run, a named step that
groups them its own way": that is two meanings joined by "or", under a lead-in that says "Each
word below means one thing". Suggested: "stage: a named stretch of the chain. The guide cuts
the chain into six, one a page. The stepper (`radar_forge.verify`) cuts a scenario run its own
way and checks each stage against `[verify]`: `geometry` (pages 1 and 2), `iq` (3), `rd` (4,
and 5's CFAR, clustering and pairing), `detect` (scores and writes 5's plots), `track` (6),
and extras such as `keystone`." Put the same mapping where `--stop-after rd` is introduced
(`docs/user-guide/README.md:141`).

**Later, a structure question for the `verify/chain` unit, not a rename:** moving detection
from `rd` into `detect` would make the cuts agree. It changes what `--stop-after rd` prints and
which stage the `detection_fraction` and `pfa_tolerance_factor` checks report under; the
`[verify]` keys are flat and would not move. It needs its own judgement.

**What breaks, tests.** Nothing; none.

---

## E. `_check_dwell` -> `_check_burst`: GO

`src/radar_forge/signal.py:178,214,480,558`: 4 lines, one file, private; its docstring already
says "Reject an empty burst".

**Does any other "dwell" survive in a name?** No public or private library name. Four test
function names do:

| Old | New | File |
| :-- | :-- | :-- |
| `test_rejects_an_unsupported_order_or_too_short_a_dwell` | `..._too_short_a_burst` | `tests/test_dsp.py:454` |
| `test_rejects_a_pulsed_radar_and_an_empty_dwell` | `..._an_empty_burst` | `tests/test_signal.py:391` |
| `test_rejects_an_fmcw_radar_and_an_empty_dwell` | `..._an_empty_burst` | `tests/test_signal.py:441` |
| `test_jerk_is_consistent_with_zero_where_the_dwell_cannot_see_it` | `..._where_the_burst_cannot_see_it` | `tests/test_datachip.py:456` (slow) |

No document, Makefile or CI file names these tests. The only other "dwell" in the tree is the
glossary's and CLAUDE.md's "not dwell", which stay. `refactor(signal):`, no `!`.

**Tests after.** `tests/test_signal.py`; if the test names change, `tests/test_dsp.py` and
`pytest --collect-only tests/test_datachip.py` (the renamed test is slow and its body does not
change).

---

## Combined rename table, the GO items

| | Names | Files | Lines |
| :-- | --: | --: | --: |
| A | 4 public (3 `Radar` properties, 1 `RangeDopplerProduct` field), plus 2 printed keys | 13 | 60 |
| B | 1 public (field, keyword and TOML key) | 5 (4 new) | 10 |
| C, sense 2 | 2 private (`Batch`, `_batch`) and the word in prose | 10 (8 new) | 39 |
| E | 1 private | 1 (new) | 4 |
| **Total** | **8 names: 5 public, 3 private** | **26** | **113** |

Counting names alone, without C's prose: 8 names, 19 files, 81 lines. Not in the totals: C's
sense 3 (20 docstring and comment lines in 13 files, with the units) and nine test function
names (A 4, B 1, E 4; two more files).

Golden data: untouched by all five. TOML keys: one (B). CSV headers: none. Printed keys: two
(A). Notebooks: none exist.

## What I did not do

Ran no test, `mypy` or `ruff`. Did not read the unit worktrees' drafts beyond counting the
names in them. Did not check the field's sources for "batches algorithm" beyond the citations
already in `dsp.py` and `clutter.py`.
