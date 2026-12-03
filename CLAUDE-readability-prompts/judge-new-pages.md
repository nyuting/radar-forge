# Ruling: which of the seventeen modules need a guide page

Judge's ruling for the readability pass, worktree `/Users/yuting/repos/radar-forge-readability-pass`
(branch `refactor/readability-pass`). Read-only: nothing edited, committed or run.

## The ruling in short

Ten of the seventeen modules cannot be followed from their names, and seven can. The ten need
**seven new pages, 07 to 13**, not the four the pass's running notes (`CLAUDE-readability.md`,
"Four new guide pages") propose. The content is the same; the difference is where the files
break. Three of the four proposed pages would each hold two first reads and run past the length
a reader finishes:

- Pages 3, 4 and 5 run at about half a page line per module line (`signal.py` 644 lines, page 3
  286; `dsp.py` 637, page 4 309; `detection.py` 635, page 5 374).
- At that rate "range migration and fine estimates" (`migration.py` 642 + `datachip.py` 592) is
  about 600 lines, "arrays and direction of arrival" (310 + 734) about 500, and "many targets"
  more than either.
- `readability/check.md` says "A reader stops reading one file at about 400 lines", and page 6,
  at 545, is already the page the notes call too long.
- `readability/write.md` section 3 gives a page one problem and one idea. A fast target leaving
  its bin and an estimate finer than a bin are two problems; so are "what an array measures"
  and "two aircraft in one cell".

The guide's own pattern is one page a science module ("It covers one module", page 3). The
ruling follows it.

**Where I differ from the notes, module by module:** `verify/multitarget.py` does not follow
from its name (the notes give it only the trim); `trajectory.py` does (the notes list it both
ways, under the trim and on the "Many targets" page; it keeps a row in a page's module table
and nothing more).

## The table

"Reader" is the cold reader of `results/mod-<name>.md`. Every quoted reader claim below was
checked against the file.

| Module | Follows from its name | Evidence | What it gets |
| :-- | :-- | :-- | :-- |
| `clutter.py` | no | The name promises a clutter model and the file is a canceller; the reader pieced all three summaries and most wanted "what leakage and near clutter are as signals" | Page 09, leakage cancellation |
| `migration.py` | no | Reader most wanted "what a keystone transform is in one plain sentence"; page 4's Limits still says "No range migration correction" | Page 07, range migration |
| `datachip.py` | no | Reader took "chip" for hardware, and "did not expect the estimation half to be most of the module" | Page 08, the data chip |
| `array.py` | no | Reader followed what each function does but asked what a beam, a snapshot and MVDR are for; pages 1 to 6 have one isotropic channel (page 2, Limits) | Page 10, the receive array |
| `doa.py` | no | Reader most wanted "what a snapshot, an array along x and a direction cosine are", and why a phase ramp encodes direction | Page 11, direction of arrival |
| `clustering.py` | yes | Expectation stated and met; page 5's step 7 already teaches `mean_shift` and `cluster_points` by name | Its place exists: page 5, step 7. Add `clustering` to page 5's Modules cell in the guide README. Trim and code cold read |
| `trajectory.py` | yes | "The two do not differ"; "trajectory" is a glossary word; 123 lines | Trim and code cold read. Its module-table row moves from page 6 to page 12 |
| `plot_simulator.py` | no | The name says what comes out, not the model: reader most wanted "one scan from beam sweep to plot list" and what the oracle is for; merging, the notch's Pd and clutter per m rad are taught nowhere | Page 12, the plot-level scene |
| `scenario.py` | yes | Expectation stated and met; every page already calls `load_scenario` | Trim and code cold read. Home: the guide README's "Which scenario to try each page in" |
| `settings.py` | yes | Expectation met; the gaps are single keys (`a3`, `coalescence`, `n_slope_scans`) | Trim and code cold read. Each key is explained on its table's page (09, 13, 6) |
| `figures.py` | yes | "Figure" is a glossary word and the summary was right; the opening names three figures of six | Trim and code cold read. Each `render_*` is shown in its page's scenario section |
| `verify/stepper.py` | yes | The glossary defines the stepper and every page runs it; 20 lines of its docstring list four other modules' keys | Trim (cut those lists) and code cold read. A stage table in the guide README |
| `verify/chain.py` | yes | Its five stages are the chain of pages 1 to 6; the reader's gaps were `Context`'s fields | Trim and code cold read. The same stage table |
| `verify/keystone.py` | no | "The keystone and dechirp are never defined in the text" | "Try it in a scenario" of page 07; its chip estimates (range, rate and acceleration against their bounds) on page 08 |
| `verify/leakage.py` | no | The only module with answers MISSING: what the canceller does, what CA and its ceiling are | "Try it in a scenario" of page 09 |
| `verify/doa.py` | no | Reader wanted "the DOA problem in a paragraph at the top"; 11 places read more than twice | "Try it in a scenario" of page 11 |
| `verify/multitarget.py` | no | It scores GOSPA, swaps, mode latency, MHT leaves and coalescence; page 6 files all of them under "Built, but not walked through on this page" | The scoring and scenario sections of page 13 |

A verify stage gets no page of its own: write.md section 2 puts "How do I do this in a
scenario?" in a page's "Try it in a scenario", and that is what a stage is.

## The new pages

Size guesses use the half-line rate above. Knobs are suggestions; I ran no scenario, so each
outcome is unverified until the page's writer runs it.

| Page | Working title | Modules | Where it joins the chain | Scenario | Lines |
| :-- | :-- | :-- | :-- | :-- | --: |
| 07 | Range migration: a target that leaves its bin | `migration.py`, `verify/keystone.py` | Between pulse compression and the Doppler FFT (pages 3 and 4), pulsed wideband only | `scenario_004_keystone_k1.toml`; knob `[migration] method = "none"` | 320 |
| 08 | Finer than a bin: the data chip | `datachip.py` | After detection (page 5); reads what page 07's correction applied; hands a crop to pages 11 and 6 | `scenario_004_keystone_k2.toml` | 290 |
| 09 | Leakage cancellation: a radar that hears itself | `clutter.py`, `verify/leakage.py` | On the stream, before correlation (pages 3 and 4), noise radar only | `scenario_005_static_leakage.toml`; knob `[cancellation] n_taps` 192 to 96 | 300 |
| 10 | The receive array and its beam | `array.py` | Beside page 2 (a direction becomes a phase ramp) and after page 4 (one map a channel, one beam) | `scenario_006_parallel_resolved.toml` | 220 |
| 11 | Direction of arrival: two aircraft in one cell | `doa.py`, `verify/doa.py` | After detection, on a chip (pages 5, 8, 10) | `scenario_006_parallel_subrayleigh.toml`, where raw MUSIC fails and smoothing resolves | 360 |
| 12 | Plots without IQ: the plot-level scene | `plot_simulator.py`, `trajectory.py` | Stands in for pages 1 to 5 and feeds the tracker of pages 6 and 13 | `scenario_011_crossing.toml` | 260 |
| 13 | Tracking many targets | `verify/multitarget.py`, with `tracking/imm.py`, `hypotheses.py`, `pmbm.py`, `clutter_map.py`, the JPDA half of `association.py`, `ExistencePolicy`, `gospa` | After page 6, on page 12's plots | `scenario_011_manoeuvre.toml`; knob `motion = "cv"` | 400 |

**Numbering.** Pages 01 to 06 keep their numbers: CLAUDE.md, write.md, check.md, the glossary
and the intern tasks link to them. Pages 07 to 13 are a reading order after the six, grouped
by scenario (004, 004, 005, 006, 006, 011, 011) with dependencies in order: 08 after 07, 11
after 08 and 10, 13 after 12 and 6. The guide README's opening changes to say so: pages 1 to 6
are the chain every scenario runs; each later page adds one stage a harder scene needs and
opens by saying where it joins. Its chain diagram gains the seven boxes as branches, and its
scenario table gains rows for 004, 005 and 006.

**Sources.** The four archived walkthroughs give the plain language, not the numbers:
`scenario-004-keystone.md` says the peak "drops by 26.5 dB" and K1's TOML now says 25.8 dB.
Every number is re-derived from the scenario's `[verify]` table or a run (write.md rule 4).

**Build order.** 07, 09, 10 and 12 depend on nothing new and can start together, one worktree
each. 08 follows 07, 11 follows 08 and 10, and 13 is written with page 6's unit.

## Page 06 hands four things to page 13

Page 6 becomes the tracker for one target from IQ (scenario 003), about 470 lines from 545.

1. **"Choosing the associator and the motion model"** (lines 213-263), whole. Page 6 keeps one
   sentence: scenario 003 runs GNN, and the other associators and the IMM are page 13.
2. **The rotating half of "How a scan reaches the tracker"** (lines 199-211: the "Rotating"
   bullet and the MATLAB sentence). The heading and the "Staring" bullet stay, so the
   glossary's link to `06-tracking.md#how-a-scan-reaches-the-tracker` holds; the glossary's
   "scan" entry gains a link to page 13.
3. **Seven rows of "What's in the package"**: `tracking/imm.py`, `hypotheses.py`, `pmbm.py`,
   `clutter_map.py` and `verify/multitarget.py` to page 13; `trajectory.py` and
   `plot_simulator.py` to page 12; with them the sentence "Four of scenario 011's six variants
   track the plot simulator's plots in place of IQ". Page 6's cold reader stopped at that
   table.
4. **The Limits paragraph "Built, but not walked through on this page"** (lines 500-506),
   replaced by one link.

Not handed over: "The scenario's tracker", "Choosing the process noise", the equations and
everything about scenario 003. In the guide README, "and how to choose GNN, JPDA, MHT, PMBM or
an IMM" moves from page 6's row to page 13's, and the 011 scenario row points at pages 12 and
13.

## Two places on existing pages

- **A stage table in the guide README**, under "Which scenario to try each page in": nine rows
  of stage, module and page (`geometry` to `track` in `verify/chain.py`, pages 1 to 6;
  `keystone`, `leakage`, `doa`, `multitarget`, pages 07, 09, 11, 13). It answers what the
  stepper's reader most wanted ("which stage modules the stages live in") and lets
  `verify/stepper.py`'s docstring drop the four paragraphs that repeat other modules'
  `[verify]` keys (write.md rule 11).
- **Pages 3 and 4, in their own units.** Two things the new pages stand on sit in modules that
  have a page but are taught on none: the range gate (`pulsed_baseband(range_gate_start_m=)`,
  `dsp.delay_bin_centres_m`; "gate" appears nowhere on pages 1 to 5) and the noise radar's
  stream and batched correlation (`signal.stream_baseband`, `dsp.batched_correlation`; one
  line in page 3's Limits). Each gets a step on page 3 or 4, and pages 07 and 09 link to it.
  Page 4's limit "No range migration correction" becomes a pointer to page 07:
  `pipeline.range_doppler_product` calls `compensate_migration`.

## What I would not do

- **No page for `scenario`, `settings`, `figures`, `verify/stepper` or `verify/chain`.** They
  are reference, which write.md section 2 puts in docstrings, and the guide README already
  says how to run a scenario. A "running a scenario" page would be a second home for it.
- **No page for `clustering` or `trajectory`.** Page 5 already teaches the first; the second is
  123 lines under a glossary word.
- **No return of `docs/scenarios/`.** A walkthrough per scenario beside a page per stage gives
  each explanation two homes. The walkthroughs are mined into the pages' first reads and
  scenario sections.
- **No page per scenario.** Scenarios 004, 006 and 011 each span two stages of the chain; the
  guide is by stage, and each page still sends the reader to one scenario.
- **No renumbering of pages 01 to 06** to put the new pages at their place in the chain.
- **No fix from a reader's word alone.** Of the four statements the notes list as "look
  false", I checked each:
  - `trajectory.py`: true. `__post_init__`'s docstring says `(n_legs + 1, 4)` and each row
    holds 5 values (line 72).
  - `figures.py`, the opening: true. It says magnitudes are "relative to the scan's own peak";
    `render_cancellation` draws power over `floor_w`.
  - `figures.py`, `render_doa_spectra`: the reader was wrong. Four Rayleigh widths of a
    16-element half-wavelength array are 4 x 0.125 = 0.5 in u, the code's ±0.25. The docstring
    is right but hard-codes the 16; it should say so.
  - `clustering.py`: not a contradiction. "Two peaks that touch" (line 7) are farther apart
    than a bandwidth; line 118 is about peaks closer than one. Line 7 needs that clause.
  - `array.py`: the comment is loose, not false: the scale is the largest position, floored at
    1 m, which is half the aperture of a centred array.
- **No module split or stage rename in this pass**: `datachip.py` holds a container and the
  estimators, and the `keystone` stage measures the whole migration chain. The pages explain
  both; a split or a rename of a stage named in three TOMLs is its own decision.

## One rename I would make

`clutter.py` to `cancellation.py`, in page 09's unit. A page explains a module; it does not
make a wrong name right. The file models no clutter (the paths are
`propagation.static_clutter_paths`, and "clutter density" in the glossary means false plots),
and everything around it already says cancellation: `[cancellation]`, `CancellationSettings`,
`CancellationResult`, `figures.render_cancellation`. It is a public rename, so it waits for
the lead's agreement.

## One check to add

The notes propose a check that a module on a page's Modules list names that page in its
docstring (0 of 45 do today; I found only `radar.py` citing the guide at all). Extend it one
step: every module under `src/radar_forge/` is either in a page's Modules cell of the guide
README or on a short list in the check, with its reason. "Seventeen modules have no page"
then fails a gate instead of waiting for a survey. The seven "yes" modules name their home in
the docstring all the same: page 5 for `clustering`, page 12 for `trajectory`, the guide
README's scenario section for the other five.

## Where I am unsure

1. **Page 13's size.** 400 lines is a hope. check.md records an MHT page cut "from 649 lines to
   246" on its own, so IMM, JPDA, MHT, PMBM and GOSPA may not fit one page. Page 6's unit
   decides; the split line, if needed, is MHT and PMBM to a page 14.
2. **Pages 10 and 11 as two.** If the owner wants fewer pages, merge these first: one scenario,
   one stage, about 450 lines. I keep them apart because the unbuilt specs 007, 008 and 009
   build on `array.py` (`array/adaptive.py`, `array/stap.py`, `array/impairments.py`) and
   never mention `doa.py` (010 uses both), so the array page will be read without the DOA
   page.
3. **Pages 07 and 08 as two.** Surer: `verify/doa.py` crops chips and calls `estimate_fine`, so
   the chip is not scenario 004's alone.
4. **The order of 09 against 07 and 08.** Scenario order is a choice of taste; chain order
   (cancellation first, since it acts on the stream) is as good.
5. **The knobs.** None was run.

## What I read and what I did not run

Read: write.md sections 1 to 4; the guide README; page 6 whole and the relevant parts of
pages 3, 4 and 5; all seventeen readers' answers and the old-files survey; every module's
docstring and the code behind each claim quoted above; the four archived walkthroughs'
headings and the openings of 004, 005 and 011; the 004, 005, 006 and 011 TOMLs' tables;
`CLAUDE-readability.md`, after forming the table. Not run: `check_text.py`, `check_code.py`,
`make test-fast`, any scenario.
