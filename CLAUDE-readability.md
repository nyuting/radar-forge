# The readability pass: running notes

Every guide page, module and open spec is being brought to the aims in
[`readability/README.md`](readability/README.md), checked as
[`readability/check.md`](readability/check.md) says. This file is the hand-over: a new session,
or the owner on another machine, picks up from here. It is deleted before the pass merges into
`main`; what it records moves to the pull request.

**Who does what.** A lead plans, writes briefs and questions, and decides when a unit is done.
Until 03:00 on 2026-12-04 the lead, the unit leads, checkers and judges were Claude Fable. The
owner's present account has no Fable, so from then on every role but the cold reader is Claude
Opus 5.5, and cold readers stay Claude Sonnet 5.5, each a fresh subagent. A checker is never
the writer's agent and is never told the writer's reasoning.

## Where things stand

Updated 2026-12-04, 03:20. The run goes on until 11:00 on 2026-12-04, when the owner reviews.

| # | Unit | State | Branch |
| :-- | :-- | :-- | :-- |
| 0 | Triage | done: 13 texts and 17 modules read, old files surveyed | `refactor/readability-pass` |
| 1 | Glossary (`docs/user-guide/README.md`) | **done** in three rounds, `c445c3e` | `docs/readability-glossary` |
| 2 | Page 1, then `radar.py`, `constants.py`, `units.py` | page **merged**, `16051ec` (384 lines); code round **stopped** mid-way (below) | `docs/readability-page-01` |
| 3 | Page 2, then `coordinates.py`, `propagation.py`, `_periodic.py` | page **merged**, `0449c1b` (366 lines); code round **stopped** mid-way (below) | `docs/readability-page-02` |
| 4 | Page 3, then `signal.py` | page **merged**, `fe8a3ac` (350 lines); code round **stopped** mid-way (below) | `docs/readability-page-03` |
| 5 | Page 4, then `dsp.py` | page **merged**, `f84abe3` (375 lines); opening trimmed to 84 lines in `895fac4` (on the unit branch, not merged); code round **stopped** mid-way (below) | `docs/readability-page-04` |
| - | The renames | **merged**, `6444e2a`, one `refactor!` commit, 18 files | `refactor/readability-renames` |
| 6-7 | Pages 5 and 6, each with its modules | waiting | |
| 8 | Modules with no page | waiting; seven new pages ruled, 07 to 13 | |
| 9 | Specs 007-010, data-001, tracker-001 | waiting | |
| 10 | Intern tasks and `docs/README.md` | last | |

**The four code rounds stopped at the 5-hour limit, at about 02:30.** All four unit leads (the
code rounds of pages 1 to 4) and the agents they had started were cut off together. Their work
is uncommitted in each worktree and their reports are in each unit's scratch folder. Those
agents belonged to the old session and cannot be messaged; a fresh unit lead for each takes
over from `git diff` and the newest reports. Found at 03:10:

| Unit | Uncommitted in its worktree | Last reports in `work/<unit>/` | Next step |
| :-- | :-- | :-- | :-- |
| Page 1 | `radar.py`, `constants.py`, `units.py` | `writer-code1.md`, `trim-code1.md`, `checker-code1.md`, `code-read/`, `nothing-moved/` | rule on the checker's findings; cold read of both versions; the `refactor(radar)` commit; then bugs 1 and 2, each a `fix(radar)` commit |
| Page 2 | `coordinates.py`, `propagation.py`, `_periodic.py` | `writer-code1.md`, `trim-code1.md`, `checker-code1.md` (complete; it rules on a latitude fix), `code-read/` | rule; cold read; the refactor commit; any fix the checker ruled |
| Page 3 | `signal.py`, the page, `tests/test_signal.py`, `tests/test_conventions.py` | `writer-code-round1.md`, `trim-report.md`, `fixes/` (the three bug fixes under way), `code-read/`; no code checker report yet | the checker's code pass; the refactor commit; bugs 3, 4 and 9, each a `fix(signal)` commit |
| Page 4 | `dsp.py`, the page | `writer-code.md`, `trim-code.md`, `checker-code.md`, `checker-code-pagediffs.md`, `code-read/` | rule; the refactor commit; bug 12 if worth it; the scenario 001 description as `docs(config)` |

A unit's work sits uncommitted in its worktree (`../radar-forge-<unit>`) until it meets the stop
rule; then its lead commits it, and the pass lead rebases, merges and pushes.

**The scratch folder is `/Users/yuting/repos/radar-forge-readability-scratch`**, beside the
worktrees. It was copied there at 03:15 from the old session's temporary folder, which a reboot
would clear; page 3's 137 MB of timing runs were left behind. `work/<unit>/` holds each unit's
briefs, scripts, reports, readers' answers and the saved outputs that prove nothing moved. The
prompts every unit shares are in `CLAUDE-readability-prompts/` and in the scratch folder's top
level: `unit-lead.md` (how a unit lead runs one unit), `writer-common.md`,
`checker-common.md`, `reader-instructions.md`, `build_copies.sh`, `renames.sed`, the
readers' questions, and the two judges' reports. Their paths name the scratch folder above. A
new session reaches the worktrees and the scratch folder when started with
`--add-dir /Users/yuting/repos`.

| Unit, round 1 | Whole read | Opening read | Segment read | Checker: false, lost, rule, taste |
| :-- | :-- | :-- | :-- | :-- |
| Glossary | 6 / 4 / 0 / 0 | 4 / 3 / 3 / 0 | 4 / 1 / 0 / 0 | 3, 2, 7, 6 |
| Page 1 | 8 / 5 / 0 / 0 | 7 / 2 / 0 / 0 | 1 / 3 / 0 / 1 | 3, 7, 6, 5 |
| Page 2 | 9 / 2 / 0 / 0 | 4 / 3 / 0 / 0 | 3 / 2 / 0 / 0 | 4, 3, 6, 6 |
| Page 3 | 10 / 2 / 0 / 0 | 6 / 2 / 1 / 0 | 3 / 2 / 0 / 0 | 4, 1, 10, 7 |
| Glossary, round 2 | 8 / 2 / 0 / 0 | 5 / 5 / 0 / 0 | 4 / 1 / 0 / 0 | 0, 1, 3, 9 |
| Glossary, round 3 | not read again | | | the lead read the diff against the checker's four fixes |
| Page 1, round 2 | 6 / 7 / 0 / 0 | 6 / 3 / 0 / 0 | 1 / 4 / 0 / 0 | 4, 1, 9, 6 |
| Page 1, round 3 | not read again | | | its lead read the diff and redid the numbers; found five more, all mended |
| Page 2, round 2 | 9 / 3 / 0 / 0 | 5 / 4 / 0 / 0 | 3 / 2 / 0 / 0 | 1, 0, 2, 6 |
| Page 3, round 2 | 7 / 5 / 0 / 0 | 5 / 2 / 1 / 0 | 3 / 2 / 0 / 0 | 1, 0, 3, 9 |
| Pages 2 and 3, round 3 | not read again | | | the lead read each diff against the checker's exact clauses |
| Page 4, round 1 | 9 / 3 / 0 / 0 | 7 / 3 / 0 / 0 | 2 / 3 / 0 / 0 | 4, 3, 7, 6 |
| Page 4, round 2 | not read again | 8 / 2 / 0 / 0 after the commit | | its lead read the diff; three more clauses mended |

A last round with no checker is checked again in the unit's code round: its checker is given
that round's diff.

Reads are counted stated / pieced / elsewhere / missing.

Branches: the pass collects on `refactor/readability-pass`, cut from `origin/main` plus the
root-MUSIC fix (`210cbf8`) and the vivid-voice rules (`e1d8164`). Each unit works on
`docs/readability-<unit>` in its own worktree and is fast-forwarded in when finished, so the
page commit, the code commit and each `fix(...)` commit stay apart.

## Triage: the opening cold reads

One fresh reader per text, given only the opening (a page up to "Quantities and equations", a
spec up to its "Upstream inspiration") and about eleven questions. check.md calls a text clear
when "nothing is MISSING, at most two answers are PIECED". None is clear.

| Text | Stated | Pieced | Elsewhere | Missing | What the reader most wanted |
| :-- | --: | --: | --: | --: | :-- |
| Guide README (whole) | 4 | 6 | 0 | 0 | The fold rule: where a rate beyond the axis lands |
| Page 1, link budget | 1 | 4 | 0 | 4 | The relations, and which setting trades range against rate |
| Page 2, geometry | 3 | 5 | 0 | 1 | The sign of Doppler for a receding target; zero range |
| Page 3, waveforms | 2 | 3 | 0 | 5 | What the sweep rate is; whether c/2B is slant or bistatic; why a down sweep |
| Page 4, range-Doppler | 2 | 3 | 0 | 5 | Why only the Doppler axis is centred; what a window and MTI cost |
| Page 5, detection | 2 | 5 | 0 | 3 | How the threshold factor comes from P_fa; the map's edge |
| Page 6, tracking | 3 | 2 | 0 | 4 | The steps of one scan, in order; which module answers which question |
| Spec 007, interference | 1 | 4 | 2 | 2 | Plain definitions of SINR, SLC, MVDR; the runs; the headline numbers |
| Spec 008, STAP | 2 | 2 | 1 | 5 | What beta and sample support are; the five variants |
| Spec 009, receiver chain | 2 | 3 | 1 | 3 | The variants' names and the number each is checked against |
| Spec 010, self-calibration | 4 | 5 | 0 | 4 | The runs M1-M3; what the code does when the problem is not identifiable |
| Spec data-001, formats | 1 | 3 | 0 | 5 | The list of files in a run directory, with formats |
| Spec tracker-001 | 2 | 4 | 0 | 3 | The per-scan sequence; an empty scan |

What the pages share: no opening shows the method in order, none works one small example with
real numbers, and none decides its edge case. Those are items 4 and 5 of write.md's "first
read". What the specs share: none has the "Read this first" opening write.md asks for, so runs,
headline numbers, build order and edges all sit in later sections.

**Page 3 is not the finished example.** check.md says page 3 and `signal.py` "went through the
whole cycle". On `origin/main`, `signal.py` is 644 lines (check.md says it grew to 799), page 3
never mentions a range gate, and its opening leaves five answers missing. Owner's ruling:
triage decides. It decided: page 3 is rewritten with the others.

Sizes, in agents per unit (S about 3, M about 7, L about 14):

| Unit | Size | Why |
| :-- | :-- | :-- |
| Glossary | S-M | No answer missing; six pieced. One writer round. |
| Pages 1 to 5, each with its module | L | Opening rewritten, then the module made to follow the page |
| Page 6 and `tracking/` | 2 L or more | 545 lines, 13 modules; the code goes in four sub-units |
| Each spec | M | A new opening moved up from the sections below; one or two rounds |
| Modules with no page | 4 L and 5 S | Four new pages with their modules; the rest a trim and a code read |

## Triage: the modules with no page

One fresh reader per module, given the file alone. Nothing a module does is missing from its
code, with one exception (`verify/leakage.py`), so the counts that rank them are the two
closing lists: places read more than twice, and names that misled.

| Module | Lines | Read twice | Names that misled | What the reader most wanted |
| :-- | --: | --: | --: | :-- |
| `clutter.py` | 584 | 7 | 12 | What leakage and near clutter are; how three private helpers replace the delay matrix |
| `migration.py` | 642 | 8 | 8 | One sentence on what the keystone does; what `rfst` in `data_rfst` stands for |
| `datachip.py` | 592 | 7 | 8 | Why a Cramér-Rao bound rides with each estimate, and how to read it |
| `array.py` | 310 | 6 | 8 | What a beam, a snapshot and MVDR are for; which frame each "direction" is in |
| `doa.py` | 747 | 6 | 11 | What a snapshot and a direction cosine are; why a phase ramp encodes direction |
| `plot_simulator.py` | 461 | 7 | 7 | One scan worked through, from beam sweep to plot list |
| `clustering.py` | 232 | 7 | 13 | What a "mode" is; lines 7 and 118 disagree on whether touching peaks separate |
| `trajectory.py` | 123 | 5 | 8 | The layout of the `_starts` table; its docstring says 4 columns, the rows hold 5 |
| `scenario.py` | 607 | 5 | 6 | The shape of a loaded `Scenario` in one line |
| `settings.py` | 427 | 6 | 7 | Where `check_fits` is called; units of `a3`, `n_slope_scans`, `coalescence` |
| `figures.py` | 467 | 6 | 8 | Why the opening names three figures when there are six |
| `verify/stepper.py` | 266 | 5 | 6 | Which modules hold the stages and how they get imported |
| `verify/chain.py` | 507 | 7 | 6 | What `Context`, `Plots` and `stepper.periods` hold |
| `verify/keystone.py` | 284 | 8 | 9 | What range migration and the keystone are |
| `verify/leakage.py` | 266 | 6 | 8 | What cancellation is here; 2 answers missing |
| `verify/doa.py` | 587 | 11 | 6 | The DOA problem in a paragraph at the top |
| `verify/multitarget.py` | 702 | 8 | 12 | What `ctx.record` and `ctx.check` do; the index spaces in `_score_scan` |

**Can a newcomer follow each from its name?** Where the reader asked for the concept, not for
a name, the module needs a page. Four pages are proposed (item 4 under Proposals). The rest
(`clustering`, `trajectory`, `scenario`, `settings`, `figures`, `verify/stepper`,
`verify/chain`, `verify/multitarget`) get the trim and the code cold read.

Statements the readers flagged as false, after the judge checked each against the code:

- Real: `trajectory.py`'s `_starts` docstring gives shape `(n_legs + 1, 4)`; each row holds 5
  values.
- Real: `figures.py`'s opening says magnitudes are relative to the peak; `render_cancellation`
  uses power over a noise floor.
- Open: `array.py`'s comment on `_SYMMETRY_TOLERANCE` says "fraction of the aperture"; the code
  scales by the largest position or 1 m. Not yet checked.
- The reader was wrong: `render_doa_spectra`'s docstring is right (four Rayleigh widths of
  0.125 is the code's ±0.25), and `clustering.py`'s lines 7 and 118 do not contradict.

Each real one is fixed in its module's unit, as a docstring correction in the code commit.

## Decisions taken

| When | Decision | Judged by |
| :-- | :-- | :-- |
| 12-03 | Pass branch named `refactor/readability-pass`: commit.md's "Integration branches" says "goes through an integration branch: `refactor/<name>`, cut from `main`". | lead; owner asked |
| 12-03 | Unit branches fast-forward into the pass branch with no squash, so check.md's separate commits survive. This departs from commit.md's "Each step is a PR into it". | lead |
| 12-03 | The vivid-voice rules (`5903b86` on `docs/vivid-voice`, changing `readability/write.md` and `check.md`) cherry-picked as `e1d8164`. Another session wrote them; the owner confirmed in this session. | owner |
| 12-03 | Seven new pages, 07 to 13 (proposal 4). | lead and a Fable judge, agreeing |
| 12-03 | No full test suite, locally or by CI dispatch: `make test-fast` plus the slow tests of the modules touched, named by the checker. | owner |
| 12-03 | Renames (table below): three `Radar` properties and `report_probability` go ahead; "stage" is not renamed; "batch" keeps one meaning. | lead and a Fable judge, agreeing |
| 12-03 | A Fable unit lead runs each unit from a standing prompt and hands back one page, so the pass lead's context lasts the night. | owner's suggestion |
| 12-03 | Nothing waits for the owner: a new page, a public rename, a deletion, a rule edit and the PR go ahead once a second agent and the lead both judge it sound, and are logged here. | owner |

## Proposals

Rule text is quoted word for word. None is applied yet.

1. **check.md's finished pair.** It reads, with "Page 3" a link to the page: "Page 3 and
   `signal.py` went through the whole cycle: read them as a finished pair." Not true of
   `origin/main` today. Proposal: when this pass finishes page 3 and `signal.py`, the sentence
   becomes true and stays; the examples that cite work not on `main` (the MHT page cut "from
   649 lines to 246", `gate_and_score`, "`signal.py` grew from 644 to 799 lines") are checked
   against what the pass produces and corrected.
2. **A module's docstring names its page.** write.md's "where each explanation lives" says: "A
   module's docstring holds its summary line, the path of its page and its references." No
   module does (0 of 45). Proposal: each code commit adds the path, and a check in
   `readability/check_code.py` fails a module on a guide page's "Modules" list whose docstring
   lacks it, since the owner prefers a rule a machine enforces.
3. **commit.md, integration branches.** It reads: "Each step is a PR into it, and the branch
   reaches `main` in one final PR." Proposal: add that a pass whose steps must keep separate
   commits (page, code, fix) fast-forwards its steps instead.
4. **Seven new guide pages, 07 to 13.** The lead proposed four; an independent judge (Fable)
   read the modules and the readers' answers and ruled seven, because pages 3 to 5 run at half
   a page line per module line, so a page for `migration.py` and `datachip.py` together would
   pass 600 lines, and check.md says "A reader stops reading one file at about 400 lines". The
   lead agrees. Both agree on which modules need a page, so the pages go ahead, in this order,
   as the budget allows. Pages 01 to 06 keep their numbers.

   | Page | Working title | Modules | Scenario it sends the reader to |
   | :-- | :-- | :-- | :-- |
   | 07 | Range migration: a target that leaves its bin | `migration`, `verify/keystone` | 004, K1 |
   | 08 | Finer than a bin: the data chip | `datachip` | 004, K2 |
   | 09 | Leakage cancellation: a radar that hears itself | `clutter`, `verify/leakage` | 005, static leakage |
   | 10 | The receive array and its beam | `array` | 006, resolved |
   | 11 | Direction of arrival: two aircraft in one cell | `doa`, `verify/doa` | 006, sub-Rayleigh |
   | 12 | Plots without IQ: the plot-level scene | `plot_simulator`, `trajectory` | 011, crossing |
   | 13 | Tracking many targets | `verify/multitarget`, and IMM, MHT, PMBM, JPDA and GOSPA from page 6 | 011, manoeuvre |

   Page 6 hands page 13 its "Choosing the associator and the motion model" section, the rotating
   half of "How a scan reaches the tracker", and seven rows of its module table. The modules
   that follow from their names (`clustering`, `trajectory`, `scenario`, `settings`, `figures`,
   `verify/stepper`, `verify/chain`) get the trim and a code cold read; the judge would not
   write a "running a scenario" page, since reference belongs in docstrings.
5. **Rename `clutter.py` to `cancellation.py`** (the judge's proposal; the lead disagrees, so it
   waits for the owner). For: the file cancels leakage and holds no clutter model; a reader
   expected one. Against: spec 008 plans "the optional ICM taper in `clutter.py`", so the
   module is due to gain the clutter model its name promises, and the rename breaks a public
   module path.
7. **From the unit leads, not yet judged.** Move `migration.pulse_compress` to `dsp` (page 4
   teaches it as its pulsed step; a public move). Glossary rows asked for: "blind rate" (page
   4); link budget, fold, reach, slant range, range-Doppler map, matched receiver, duty cycle,
   baseline (page 1; several are defined on their page and may need no row). `_fourier.py`
   is imported only by `migration.py` and `datachip.py`, so it joins pages 07 and 08, not
   page 4 (the lead agrees).
8. **The commit email, for the owner.** Every commit of the pass is authored as the address in
   `~/.gitconfig`, the same one `main`'s own commits carry. The owner's memory index says to
   keep a different one. The lead changed no configuration; if the other address is wanted,
   the branch can be re-authored before the pull request.
6. **Every module on a page or on a named exception list.** The judge would extend proposal 2's
   check that far, so a new module cannot arrive with no page and no decision.

## Old files with no home

One reader skimmed every file under the tag `archive/pre-rewrite` and searched the current
tree for each one's content. Read an old file with `git show archive/pre-rewrite:<path>`.
Proposals only.

| Old file | What it held | May deserve a home because |
| :-- | :-- | :-- |
| `docs/scenarios/scenario-004-keystone.md` | Why scenario 001 cannot show a fast target; the data chip; estimates finer than a bin; the jerk limit | No page covers `migration.py` or `datachip.py` |
| `docs/scenarios/scenario-005-leakage-cancellation.md` | Why the aircraft is invisible without cancellation; LS against Wiener; numbers worth remembering | No page covers `clutter.py` |
| `docs/scenarios/scenario-006-parallel-approach-doa.md` | Two aircraft in one cell; why the textbook method fails; the array conventions | No page covers `array.py` or `doa.py` |
| `docs/scenarios/scenario-011-terminal-area-tracking.md` | Coalescence in a picture; why one motion model is not enough; how the run is scored | IMM, MHT, PMBM and GOSPA have only page 6's short sections |
| `docs/scenarios/scenario-001-xband.md`, "What the input data cannot tell you" | No altitude (held at 1500 m), fixes 2 to 8 s apart, start and end 416 m apart | Anyone reading a scenario's results needs these limits; they are nowhere now |
| `scripts/translate_flight_coordinates.py` | Moves a real ADS-B track onto RDU and Duke by one constant offset | One paragraph on where the data comes from; no current text says it is a real track |
| `spec/structure.md`, its fifteen later numbered decisions | Why the data chip, cancellation, the steering convention and the adaptive-array interfaces are shaped as they are | The reasons live nowhere now; the new pages and specs 007 to 010 can carry them |
| `docs/conventions/audit.md` | How to audit a test suite: classify each test redundant, weak or wrong; count before and after | `readability/test.md` has no such method; useful before the next audit |
| `docs/reviews/pr1-review.md` | A full review written for a newcomer's PR | One worked example of the layout `readability/review.md` asks for; low priority |
| `tools/generate_reading_view.py` | A view of each module with docstrings, types and guards stripped, for tracing the maths | The survey's reader would leave it out: the pass makes the real code read well instead |

Rightly gone: the specs of built scenarios (every `config/*.toml` has a `[verify]` table; not
checked row by row against the old acceptance matrices), `spec/starter.md`, the audit reports,
the walkthroughs of unbuilt scenarios 007 to 010, and the old convention files, which became
`readability/`.

Also found: the repo's top `README.md` still describes the old layout (a `raytracing` module,
a pipelines package). It joins the last unit.

## Bugs found

Found by writers while re-deriving a page's numbers; none is fixed yet. Each confirmed one gets
its own `fix(...)` commit with a test that fails first, in its unit's code round.

| # | Where | What happens | State |
| :-- | :-- | :-- | :-- |
| 1 | `radar.py`: `Transmitter`, `Receiver`, `Site`, `PointTarget` | NaN passes every input check, because `nan <= 0.0` is false; infinity passes six fields | checker confirmed; fix is `not value > 0.0`, test adds `float("nan")` to `test_rejects_non_positive_quantities` |
| 2 | `TargetGeometry.monostatic(0.0, 0.0)` | returns infinite power with warnings; a negative range passes silently | checker confirmed; raise `ValueError` for a range at or below zero |
| 3 | `signal._delayed`, the delay series | `OverflowError` once a path moves about 27.5 samples in a burst, and accurate only up to about 9.5 (the largest in any shipped scenario is 0.3) | checker confirmed, with a fix prototyped: shift whole samples circularly, run the series on the fraction. This is the overflow check.md describes as already fixed |
| 4 | `fmcw_deramp_baseband` docstring | a literal tab where the maths meant a multiplication sign | checker confirmed; page 3's code round |
| 9 | `stream_baseband` | a path with only a Doppler jerk gets no carrier phase: the jerk is left out of the `moving` mask | found by page 3's checker; no library code builds such a path |
| 5 | `pipeline._pair` | two bursts at one PRF load, then die with a `ValueError` at detection | unconfirmed; page 5's unit |
| 6 | `enu_to_range_azimuth_elevation_rad` | NaN elevation at the origin, unsaid in the docstring | page 2's code round |
| 7 | `trajectory.py` `_starts`; `figures.py` opening | docstring shape `(n_legs + 1, 4)` against 5 values; "relative to the peak" against `render_cancellation` | confirmed at triage; unit 8 |
| 8 | `config/scenario_001_fmcw_low_prf.toml` | its description's "80 m/s aircraft" is the old spec's design speed; the aircraft runs -110.6 to +78.6 m/s of bistatic rate | new wording drafted and checked; page 4's code round, its own commit |
| 10 | `figures.render_range_doppler` | a gated map's dashed range line is folded by the gate's span from zero: on scenario 004 it lands at 395.2 m against a truth of 5000 m, off the figure | page 4's checker confirmed through the renderer; unit 8 (`figures.py`) |
| 11 | `migration.pulse_compress` | flattens a whole-PRI pulsed cube with a channel axis into one stream (peak 9.25 dB low, at the wrong column) | found by page 4's checker; latent, since `scenario.py` refuses a receive array off FMCW; the migration page's unit |
| 12 | `dsp.fold_range_rate_mps` | returns -0.0 for zero | cosmetic; page 4's code round if its checker thinks it worth a commit |

## Renames and words: the judge's verdicts

A Fable judge read the code for each proposal without the lead's view
(`CLAUDE-readability-prompts/judge-renames.md` holds the rename table and the drafted commit
footers). The lead agrees on all five. No compatibility alias: review.md says "no
compatibility shims; `!` and a `BREAKING CHANGE:` footer".

| Proposal | Verdict | What happens, and when |
| :-- | :-- | :-- |
| `Radar.unambiguous_bistatic_range_m`, `unambiguous_bistatic_range_rate_mps`, `unambiguous_delay_s` | go | become `range_period_m`, `rate_period_mps`, `delay_period_s`: 60 lines in 13 files, and the two keys the `geometry` stage prints. **Done**, `6444e2a` |
| `FixedDiscretes.report_probability` and its TOML key | go | become `detection_probability`: 10 lines in 5 files. **Done**, same commit; it also drops the glossary's "`report_probability` excepted" |
| "batch" | go, prose only | one meaning, a block of samples processed as one (glossary row added). The tracker's hand-over is "a sector's plots" or a `Scan`; vectorised code is "vectorised". Each module's unit changes its own docstrings; the private alias `Batch` in `scan_tracker.py` is renamed in page 6's unit |
| "stage" | no rename | public on 226 lines in 73 files. The glossary row now has one meaning and says which pages each stage covers. That `rd` already runs CFAR is a structure question for the `verify/chain` unit |
| private `_check_dwell` | go | `_check_burst`, in page 3's code round |
| `RangeDopplerProduct.unambiguous_range_m` (the judge's addition) | later | proposal for page 5's unit, which owns `pipeline.py`; the judge suggests `gated_range_period_m` |
| every page's heading "What this stage does" | open, for the owner | write.md fixes the heading; page 1 is not a stage, and the headings are anchors |

A unit branch cut before the rename commit meets a conflict on its page when it is rebased:
keep the unit's text and run `sed -E -f renames.sed` on it (the script is in
`CLAUDE-readability-prompts/`). Pages 2 to 4 went in that way.

## Rulings

None yet. A ruling that outlives the pass moves to check.md's "Rulings from code rewrites".

## Learnings

- **An opening read costs about 40 thousand tokens and 20 seconds on Sonnet.** Thirteen ran at
  once without trouble, so readers are never the bottleneck; writers and checkers are.
- **The same three gaps recur on every page** (the method in order, a worked example, the edge
  case), so each page brief names them up front, and the reader's questions for round two are
  the triage questions again, as check.md asks.
- **A conventions test bans the old specs' decision tags outside `spec/`**, in any tracked
  file, these notes included. The first push failed on one; briefs now say to name a decision
  in words.
- **A cold reader's claim that a docstring is false was right two times in four.** A checker
  confirms each against the code before anything changes.
- **A checker finds three or four false statements a page even when readers find nothing
  missing.** Page 2's whole read came back clear while its checker found four. Readers test
  whether the page can be followed, the checker whether it is true; neither replaces the other.
- **Round two goes to the same writer, resumed, not a new one.** It keeps the scripts and the
  reasons for round one's choices, and costs a fraction of a fresh start. Checkers and readers
  stay fresh every round.
- **The opening copy of the front page ends before its conventions**, so its reader always
  pieces the folding rule together. A pieced answer there is the cut, not a gap.
- **Writers find real bugs while re-deriving numbers** (eight so far). The brief says report,
  never fix, so the page round stays a page round.
- **Fable ran at eight points an hour, not four**, once four checkers and a judge were out.
  Changes: nothing new starts in a 5-hour window that is three-quarters used; a last round of
  clause-sized fixes gets no fresh checker (the lead reads the diff against the checker's fix
  lines); finished pairs come before reaching more pages.
- **Waking a large idle agent re-caches all it holds** (the owner's warning). A writer carries
  about 270 thousand tokens after two rounds, so a small job long after it stopped goes to a
  fresh agent with a short brief. The pass lead batches its own work into few turns.
- **Unit leads work.** Two ran a page from a standing prompt to its commit and handed back
  thirty lines each; the pass lead's part shrank to merging and ruling. What they taught the
  prompt: wait in the foreground on the report file (a lead's turn that ends is asked for its
  hand-back at once); give the opening its own line budget (one grew to 120 lines); a line
  cap in a clause-sized round makes a writer cut what is not on the list; a cut-off checker
  is resumed, not replaced, and writes its report file early.
- **Round 2's checker gives exact clauses**, so round 3 is a fresh writer with a ten-line
  list and the lead's diff-read: about 95 thousand Opus tokens against 290 thousand to wake
  the first writer.
- **Waking a long session costs its whole context, every time.** A resume or a scheduled
  wake-up re-reads everything the session holds, and a change of account starts its cache
  cold. So when a limit stops a long run, the owner starts a new lead from these notes and a
  short prompt, and fresh unit leads take over from the worktree diffs and the reports on disk.
  The 06:54 wake-up of the old session was cancelled for this reason.
- **A limit that stops every agent at once leaves no one to hand back.** The four code-round
  leads were cut off mid-step together. Everything survived because each step's report was a
  file; a lead's own rulings and plans, held only in its context, were lost.
- **The limit that stopped two unit leads lost nothing.** Reports were on disk; a message
  after the reset set each going from where it stopped.
- **A unit lead cannot reach a writer the pass lead started**, so a unit handed over mid-way
  starts its own writer from the earlier hand-backs.
- **A background push reported through a pipe hid its failure.** Read the push's own output.
- **Asking readers for a short hand-back and a full answers file** keeps the lead's reading
  small. The answers files sit outside the repo; the counts are in the table above.

## Usage

The owner's figures, percent used, always in the order 5-hour window, weekly, Fable: 6, 43, 43
at the start; 33, 47, 49 after triage and round 1's launch; 75, 54, 61, then 87, 56, 62 late on
12-03; the 5-hour window ran out before its 01:50 reset and the work restarted at 01:54. It ran out
again at about 02:30, with four Fable unit leads and their agents at work. At 03:00 the owner
moved to another account: Opus 5.5 at extra-high effort, no Fable, figures 0 and 0 (5-hour
window, weekly). From there the figures are posted in that order, with no Fable column.

| Step | Sonnet | Opus | Fable |
| :-- | --: | --: | --: |
| Triage | 31 | 0 | 0 |
| Judge on new pages | 0 | 0 | 1 |
| Round 1: glossary, pages 1 to 3 | 12 | 4 | 4 |
| Rounds 2 and 3 so far, and the judge on renames | 3 | 4 resumed | 2 |
| Unit leads for the pages of 1 and 4, with their own agents | 6 | 2, resumed | 2 leads, 2 checkers |
| Round-2 checks and round 3 of pages 2 and 3; page 4's last opening read | 7 | 2 | 2 |
| The rename commit | | 1 | |
| Code rounds started (pages 1 to 4), stopped at the limit | about 8 | about 8 | 4 leads, 2 checkers |

## Next

The owner starts a new lead (Opus 5.5) with a prompt of their own; these notes are its state.

1. A fresh unit lead for each stopped code round (pages 1 to 4), carrying on from the table in
   "Where things stand". As each hands back its commits: rebase on the pass branch, fast-forward,
   run the gates, push. Page 4's opening trim (`895fac4`) rides in with its unit.
2. When page 3's pair is in, proposal 1 (check.md's sentences about that pair) is settled from
   the lead's list of what is now true.
3. A draft pull request into `main` once the first code round is merged.
4. Then, as usage allows: page 5 with `detection.py` and `pipeline.py`; page 6 with
   `tracking/` and `scan_tracker.py`; the new pages 07 to 13; the modules that follow from
   their names; the six specs; the intern tasks, `docs/README.md` and the top `README.md` last.
5. At 11:00, the closing report: 40 lines at most, in the order of CLAUDE.md's "Presenting your
   plan", written into these notes and pushed.
