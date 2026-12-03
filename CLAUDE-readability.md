# The readability pass: running notes

Every guide page, module and open spec is being brought to the aims in
[`readability/README.md`](readability/README.md), checked as
[`readability/check.md`](readability/check.md) says. This file is the hand-over: a new session,
or the owner on another machine, picks up from here. It is deleted before the pass merges into
`main`; what it records moves to the pull request.

**Who does what.** A lead (Claude Fable) plans, writes briefs and questions, and decides when a
unit is done. Writers and trims are Claude Opus 5.5, checkers and judges Claude Fable, cold
readers Claude Sonnet 5.5, each a fresh subagent.

## Where things stand

Updated 2026-12-03, 22:30. The run goes on until the usage reset at 11:00 on 2026-12-04.

| # | Unit | State | Branch |
| :-- | :-- | :-- | :-- |
| 0 | Triage | done: 13 texts and 17 modules read, old files surveyed | `refactor/readability-pass` |
| 1 | Glossary (`docs/user-guide/README.md`) | next | `docs/readability-glossary` |
| 2-7 | Pages 1 to 6, each with its modules | waiting, in chain order | |
| 8 | Modules with no page | waiting; four new pages proposed below | |
| 9 | Specs 007-010, data-001, tracker-001 | waiting | |
| 10 | Intern tasks and `docs/README.md` | last | |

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

Statements the readers caught that look false, to be confirmed by a checker before any fix:

- `trajectory.py`: the `_starts` docstring gives shape `(n_legs + 1, 4)`; each row holds 5 values.
- `array.py`: the comment on `_SYMMETRY_TOLERANCE` says "fraction of the aperture"; the code
  scales by the largest position or 1 m.
- `figures.py`: `render_doa_spectra`'s docstring says the view spans the truths plus four
  Rayleigh widths; the code uses a fixed ±0.25. The opening says magnitudes are relative to
  the peak; `render_cancellation` uses power over a noise floor.
- `clustering.py`: line 7 says mean shift separates two peaks that touch; line 118 says peaks
  closer than a bandwidth are not separated.

## Decisions taken

| When | Decision | Judged by |
| :-- | :-- | :-- |
| 12-03 | Pass branch named `refactor/readability-pass`: commit.md's "Integration branches" says "goes through an integration branch: `refactor/<name>`, cut from `main`". | lead; owner asked |
| 12-03 | Unit branches fast-forward into the pass branch with no squash, so check.md's separate commits survive. This departs from commit.md's "Each step is a PR into it". | lead |
| 12-03 | The vivid-voice rules (`5903b86` on `docs/vivid-voice`, changing `readability/write.md` and `check.md`) cherry-picked as `e1d8164`. Another session wrote them; the owner confirmed in this session. | owner |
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
4. **Four new guide pages**, for modules whose readers asked for the concept. Each goes ahead
   once a second agent agrees, as the owner ruled. The old scenario walkthroughs are the
   plain-language source for each.
   - *Leakage and clutter cancellation*: `clutter.py`, `verify/leakage.py`. Source:
     `docs/scenarios/scenario-005-leakage-cancellation.md` under the tag.
   - *Range migration and fine estimates*: `migration.py`, `datachip.py`, `verify/keystone.py`.
     Source: `docs/scenarios/scenario-004-keystone.md`.
   - *Arrays and direction of arrival*: `array.py`, `doa.py`, `verify/doa.py`. Source:
     `docs/scenarios/scenario-006-parallel-approach-doa.md`.
   - *Many targets*: `plot_simulator.py`, `trajectory.py`, and the IMM, MHT, PMBM and GOSPA
     parts of page 6, which is 545 lines. Source:
     `docs/scenarios/scenario-011-terminal-area-tracking.md`. Decided with page 6.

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

None yet.

## Rulings

None yet. A ruling that outlives the pass moves to check.md's "Rulings from code rewrites".

## Learnings

- **An opening read costs about 40 thousand tokens and 20 seconds on Sonnet.** Thirteen ran at
  once without trouble, so readers are never the bottleneck; writers and checkers are.
- **The same three gaps recur on every page** (the method in order, a worked example, the edge
  case), so each page brief names them up front, and the reader's questions for round two are
  the triage questions again, as check.md asks.
- **Asking readers for a short hand-back and a full answers file** keeps the lead's reading
  small. The answers files sit outside the repo; the counts are in the table above.

## Usage

The owner's figures at the start, read as percent used: session 6, weekly 43, Fable 43.

| Step | Sonnet | Opus | Fable |
| :-- | --: | --: | --: |
| Triage | 31 | 0 | 0 |

## Next

1. Glossary unit and page 1 start together: the glossary's reader found no answer missing, so
   page writers can rely on it while it is sharpened.
2. Pages 2 to 6 follow in chain order as units finish, up to three in flight.
3. A judge rules on the four new pages before unit 8 starts.
