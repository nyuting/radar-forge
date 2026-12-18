# Readability pass, pages 05 to 13: what is open

The hand-over for the pass, kept in the repo so the owner can follow it from any computer. It
holds only what is open; each unit's rounds, numbers and fixed bugs are in this file's earlier
versions (`git log -p -- CLAUDE-readability.md`) and in the commits that did the work. The
cycle is the readability plugin's `check.md`; the to-do list is
`[tool.readability.code.page-named.planned]` in `pyproject.toml` (the `page-named` check), done
when only its `none` row is left.

## Where things stand

Waves 1 and 2 are done: pages 05, 07 and 09 merged to `main` in pull request 18; pages 06, 08
and 10, each with its code round and bug fixes, are on `refactor/readability-pass`, gathered and
pushed on 2026-12-18 (session "CLAUDE-readability plugin branch cleanup"). Waves 3 and 4 wait.

| Unit | Modules | State | Left to do |
| :-- | :-- | :-- | :-- |
| 05 detection, 07 range migration, 09 leakage cancellation | | merged (pull request 18) | nothing |
| 06 tracking | `scenario_tracker`, `tracking/` but page 13's modules | done; bug 41 and three bugs its checkers found fixed | its questions under "For the owner"; `tracker.py` is at the 800-line limit |
| 08 the data chip | `datachip` | done; bug 39 fixed both ways (a noise-correlation field, a flat-band limit) | nothing |
| 10 the receive array | `array` | done | bug 40 and the names below, for unit 11 |
| 11 direction of arrival | `doa`, `verify/doa` | new | wave 3; bug 40 |
| 12 the plot-level scene | `plot_simulator`, `trajectory` | new | wave 3; bugs 7 (its `trajectory` half) and 15 |
| 13 many targets | `verify/multitarget`, `tracking/` imm, hypotheses, extension, global_hypotheses, pmbm | pilot's 13 and 13b, judged once | wave 4: the full cycle |

`refactor/readability-pass` is based on `69e1d43`; `main` has since taken pull request 19 (a
`uv.lock` bump), so the pull request rebases or merges `main` and keeps main's lock.

## Who does what

- Pass lead: plans, briefs, rules, rebases, merges and pushes; writes no page and no code.
- Unit leads, writers, trims and checkers: Opus 5.5 at high effort, code writers at xhigh. Cold
  readers: Sonnet 5.5 at low. Judges and checkers of code: a fresh Fable agent, which returns
  its report as text for the lead to save. The owner, 2026-12-10: "feel free to ask for a fable
  check of the work thus far whenever needed!" The run ends with one Fable check across all
  new pages.

## Open bugs

Numbered as in the earlier notes; fixed bugs are in their commits.

- **7** (unit 12): `trajectory._starts`' shape; its `figures` half is out of scope.
- **15** (unit 12): `plot_simulator.poisson_clutter_plots` at the radar.
- **24, a documented limit** (page 7): the keystone at fold factor 0 loses the target in silence
  past 745.75 m/s of range rate: 0.16 dB at −745 m/s, 1.3 dB at −750, 4.4 dB at −760.
- **31, for the owner**: `fold_factor_search` refuses at random on noise-only bursts, 25 of 200
  scenario-004 fold-factor seeds, which stops the range-Doppler stage. A fix changes what a
  refusal does (a flag, not an error); page 7's Limits say so.
- **40** (unit 11): `verify/doa.py`'s `_estimate_rows` writes an estimate's `azimuth_deg` as the
  boresight plus arcsin u, not a compass azimuth off a level echo: a perfect estimate of scenario
  006 F2's aircraft A at scan 0 gives 232.368° against the truth's 232.357°.

## For the owner

- **The plugin's 0.2.0** (`nyuting/readability`, local branch `fix/filed-issues`, unpushed): it
  fixes or rules on every filed "anywhere" issue below, and moves the unit-suffix tables to
  configuration (this repo carries them in `pyproject.toml` since 2026-12-18). Read its rule
  diff and the rulings in `docs(rules)`'s commit body; then tag `v0.2.0`, push, and move this
  repo's `uv.lock` to it. Its rule edits have not been through `/readability:check`.
- **Names**: `"set"` coalescence (not Svensson et al.'s set JPDA); `"grft"` (to `"phase_ml"` or
  `"gft"`); `ChipProcessing.noise_power_w` (to `noise_power_per_cell_w`); unit 07's
  `compensate_migration(keystone=)` to `interpolation=`, `CompensatedPulses.fold` and `.rate`,
  `FoldFactorSearch.doppler_cycles_per_pulse`, `RangeSpectrum.data_rfst()`, the stage
  `verify/keystone` to `verify/migration`; unit 09's `ls_cancel_sliding(n_samples_per_block=)`,
  `doppler_notch_response_linear(n_samples_cancellation=)`, `Context.cancelled`; unit 10's
  `offset_direction_cosine` (it returns angles), `subarray(n_elements)` against
  `spatial_smoothing(n_subarray_elements)`, `spacing_wavelengths` against the TOML's
  `element_spacing_wavelengths`, and the `azimuth_boresight_deg` column (a cone angle).
  Unit 06's `DetectableTracks` to `CoveredTracks` (a scan covers a track); `cost_kind` stays,
  since `cost` collides with the cost matrix; the cold readers flagged `_ratios`, `Rows`,
  `MeasurementMoments`, `along` and `across`, and `_select` (it ignores `model_id`).
- **Unit 06's questions**: is `inf` a valid birth limit, meaning none? It is accepted.
  `trackers = ["gnn"]` with `"nis"` and a detection probability is refused even on an IQ
  scenario, which never reads `trackers`. Should `_weigh_alone` raise when a custom associator
  returns no `alone`? Today it leaves tentative rows unweighed in silence. `tracker.py` is at
  800 lines and `Tracker.__init__` has 50 statements: a guards helper or a split comes before it
  can grow. `Tracker`'s References cite §2.6.1, which only `LifecyclePolicy` implements.
- **Openings over write.md's 40 lines**: page 6's 53, page 9's about 55; each lead judged that
  every paragraph feeds a reader's answer.
- **`test_conventions` runs each page block alone**, so a split block repeats its set-up: page
  6's Try-it block stays 60 lines.
- **`_validation.reals` passes bool arrays, complex numbers and ragged lists.**
- **Unit 08's leftovers**: `ChipProcessing.keystone_applied` is never read; HAF aliases in
  silence past one PRF of sweep.
- **Richards' section numbers** (CFAR, the √12 floor, the dual-PRF tolerance) and the
  citations unit 09's code round coarsened (Colone's equation numbers, Haykin §9.8, Widrow §III,
  Kulpa, Bussgang eq. (20)), and unit 06's *unverified* marks (Bar-Shalom §11.7 at
  `ConstantTurn`, Duan, Han and Li 2004): for a reader with the texts.

## Proposals

- **Wording** (unit 09): the glossary's batch row, `settings.py`'s "batch" messages, "full-CPI"
  in two scenario 005 TOMLs.
- **One test for "the range axis spans its circle"** (page 5's code judge):
  `round(range_period_m / range_bin_m) == n_range_bins` is written in `pipeline._burst_plots`
  and `verify/chain.py`'s `_hits`; a property on `RangeDopplerProduct` would hold it once.
- **Two symbols with two meanings**: $P$ is a cell's power on page 5 and the count of basis
  columns on page 9; $k$ is Boltzmann's constant in the notation table and the OS-CFAR rank on
  page 5.
- **`CLAUDE.md`'s CFAR row has no page pointer**, where the migration and clutter rows have
  theirs. **Guards written twice**, in `clutter` and `settings` (unit 09).
- **`doa.steering_u` and `doa.capon_spectrum`** repeat `array.steering_vectors` and
  `mvdr_weights` (unit 11).
- **`spec/tracker-001.md` still has main's old names**; the spec pass's branch
  (`docs/spec-readable`) renames them and merges separately.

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

## Rule edits proposed by wave 2

Approve or reject each; none is applied. Each holds anywhere, so an approved one is a proposal
to the plugin.

- **Page 6's carry judge** (2026-12-14): a fact cut to a docstring, test or TOML comment leaves a
  clause naming that place; a cut block's table cells are cut or printed by a block that stays;
  "after a cut" becomes "after a cut or a reorder"; a merge never makes a sentence over 40 words;
  after a renumber or split, each pointer's target says what the pointer promises.
- **Page 6's page judge** (write.md): the idea names the mechanism, never only a count of steps;
  a term defined only by its opposite is undefined; a pointer replaces a number or a derivation,
  never the clause that says why; a number in Limits has a tested block; restating a docstring
  keeps its nouns; `--repeats` lists prose lines over 100 characters, and a touched paragraph is
  rewrapped.
- **Page 10's code judge**: a sentence cut from a module docstring moves to a function only if
  it says what that function takes, returns or assumes; an edge case gets one short line, the
  why is the page's; after a rename, read each sentence that held the old word and keep the new
  word's qualifier where it has two senses; a docstring writes the glossary's plain letter (no
  `\mathbf` in source); a claim about a function with an option is probed with the option set.
- **Unit 06's code judge**: the module pointer says where to start reading; check each
  module-docstring line against every function it speaks for; when you cut a caller, keep what
  it showed; an acronym links to its citation; fix an ELSEWHERE with a `:func:` pointer, never a
  copy; shorten a name only if it stays unique and of its kind.

## Plugin issues

Every issue filed from units 08 and 10 and from the plugin swap is fixed or ruled on in the
plugin's 0.2.0 (see "For the owner"); the list is in this file's earlier versions. Not yet
filed:

- **check.md's cold read** (anywhere): a reader given line ranges may skip them, once in three
  in unit 06; the prompt should say "make every read listed".
- **check.md's code round** (anywhere): when the cold read is clear, it has no step for owed
  citations; unit 06's lead did them, with a fix checker.
- **code.md's module limit** (only here): near 800 lines a fix trades docstring lines for
  guards; `tracker.py` is at the wall.

## Resume prompt

Start the pass lead from the pass worktree with the sibling folders added, for example
`cd D:/repos/radar-forge/.claude/worktrees/readability-plugin && claude --add-dir D:/repos`
(the worktree keeps its old name; its branch is `refactor/readability-pass`).

```text
You lead the readability pass over radar-forge, wave 3: pages 11 (direction of arrival) and 12
(the plot-level scene). Read CLAUDE.md, then CLAUDE-readability.md (all of it), then the
readability plugin's rules/README.md, check.md, write.md and code.md "Reading the code", and
readability/project.md with own-rules.md. You plan, brief, rule, rebase, merge and push; you
write no page and no code. Fetch first. Start one worktree and branch per unit
(docs/readability-page-NN) from refactor/readability-pass, and one unit lead each. Take each
unit to a finished pair: page, Fable judge, code round, Fable code judge, bug fixes each with a
test seen failing first (unit 11 owns bug 40, unit 12 bugs 7 and 15). Merge each into
refactor/readability-pass, run the gates (readability-text, readability-code, make lint type,
make test-fast, the slow tests its checker names, with two numpy threads a process; never make
test, make check, a bare uv run pytest or a CI dispatch), update these notes in a
docs(readability) commit, push, and read the push's own output. Ask the owner first about the
items under "For the owner" that touch wave 3.
```
