# Readability pass, pages 05 to 13: running notes

The hand-over for this run, kept in the repo so the owner can follow it from any computer. The
cycle is `readability/check.md`'s; the to-do list is `NO_PAGE_BY_PAGE` in
`readability/check_code.py` (rule R13), done when only its `none` row is left. The briefs,
scripts and every report live on the owner's Mac in
`/Users/yuting/repos/radar-forge-readability-scratch` (`work/page-NN/`, each unit's
`lead-handback.md`); these notes say what they found. The notes of pages 1 to 4 are
`CLAUDE-readability.md` at local branch `archive/readability-pass-presquash` (`00772ab`).

## Where things stand

Wave 1 (pages 05, 07 and 09) runs: three unit leads restarted on 2026-12-11 from
`unit-lead-wave1-resume.md` in the scratch folder. Units 09 and 07 are merged; unit 05 has bug
23 written and checked, and bug 32 and its code judge left. Since the second 5-hour stop, the
pass lead is Opus 5.5 at high effort, which also leads unit 05, and a Fable session checks it
(`pass-lead-wave1-finish.md` in the scratch folder). Waves 2 to 4 wait. The owner chose, on 2026-12-11, to finish
wave 1 as page-and-code pairs and stop there for this week's usage.

- **The pass branch** restarted at `main` (`cc19d25`, pull request 17, which holds everything
  the branch had) plus the vivid-voice clauses of `readability/write.md`. It was pushed with
  `--force-with-lease=refactor/readability-pass:4ddc6d9`. The old tip `4ddc6d9` differs from
  main only in one hunk of `signal.lfm_chirp`, where main's is newer.
- **Unit branches** `docs/readability-page-05`, `-07` and `-09` hold each page as it stood when
  the 5-hour limit stopped the run, rebased on the pass branch. A unit reaches the pass branch
  only once its page, code and bug fixes are finished, by fast-forward after the pass lead
  rebases it. Unit 07's branch sits on unit 09's.
- **Commits stay apart** (page, refactor, each fix) until the pull request, which squashes.

| Unit | Modules | Page | Left to do |
| :-- | :-- | :-- | :-- |
| 05 detection | `detection`, `pipeline` | page, code round, rename and bug 5 committed | commit bug 23; fix bug 32; the Fable code judge; merge |
| 07 range migration | `migration`, `verify/keystone`, `_fourier` | done and merged | nothing |
| 09 leakage cancellation | `clutter`, `verify/leakage` | done and merged | nothing |
| 06 tracking | `scan_tracker`, nine `tracking/` modules | as on `main` | wave 2 |
| 08 the data chip | `datachip` | new | wave 2 |
| 10 the receive array | `array` | new | wave 2; the `_SYMMETRY_TOLERANCE` comment |
| 11 direction of arrival | `doa`, `verify/doa` | new | wave 3 |
| 12 the plot-level scene | `plot_simulator`, `trajectory` | new | wave 3; bugs 7 (its `trajectory` half) and 15 |
| 13 many targets | `verify/multitarget`, `tracking/` imm, hypotheses, pmbm | new | wave 4, after 06 and 12 |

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
$-\ln P_{fa}$ is, and "CA" never expanded. Its eight proposed rule edits are under Proposals.

**07 range migration.** A new page, 323 lines at round 1, 364 now.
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
375 lines against 323 at round 1; `migration.py` is 714 lines (R10 warns past 500); the page's
steps are not numbered in the order the chain runs. Merged at `b44fcf2`, rebased on `1feca1e`
with no code change: `make lint type`, `make test-fast` (1949 passed, 1 skipped), slow
`test_migration.py` and `test_datachip.py` (12 passed, in 2 minutes on a quiet machine), the
keystone working-set benchmark (4 passed).

**09 leakage cancellation.** A new page, 330 lines at round 1, 344 now; opening 56 lines.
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

## Bugs

Carried in, numbered as in the pages 1 to 4 notes: 5 `pipeline._pair` (unit 05); 7
`trajectory._starts`' shape (unit 12; its `figures` half is out of scope); 11
`migration.pulse_compress` with a channel axis (unit 07); 15
`plot_simulator.poisson_clutter_plots` at the radar (unit 12). New:

- **5, confirmed.** Two bursts at one PRF load, then the range-Doppler stage stops with
  `ValueError: the two rate periods must be different.`
- **23, fix written and checked by Fable** (unit 05). `pipeline._detect` wraps a map's range axis (`wrap=True`, `wrap_axes=(0, 1)`, a
  circular `_merge_sidelobes`) when `range_wraps` is false, on noise maps and range-gated maps
  alike. Scenario 005: a false alarm or two at the window's ends in 11 to 14 scans of 120. At
  1e-6 it moves the CFAR shortfall from 0.85 dB to 1.04 dB. The fix wraps range only when the
  axis spans its range period; every `[verify]` check of 004 and 005 reads the same, and the
  golden fingerprints of K1 and K2 drop from 7 to 6 detections in scan 0 (the owner,
  2026-12-11: in the fix commit).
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

- **32, to fix in unit 05** (its lead numbered it 27): a NaN `merge_range_bins` or
  `mean_shift_bandwidth_bins` passes the settings checks.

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

- **Richards' section numbers** (CFAR, the √12 floor, the dual-PRF tolerance): only the 1st
  edition's contents could be opened; the 2nd edition's numbers need a reader with the book.
- **Eight edits to `write.md`** from page 05's judge, not applied:
  - a source is the step's last sentence, and *unverified* is marked once, in References;
  - `check_text.py --repeats` prints the opening's line count, and the opening leaves an edge
    or a knob's trade-off to its step;
  - a page with numbered steps gives the method unnumbered and points at a step by name;
  - after a cut, search again for each acronym and symbol the cut text defined;
  - a "looks like a bug" entry stays while a block still prints the odd output;
  - a printed number is cut only when another tested block still prints it;
  - a standard deviation is a sigma, the code's `sigma_*`; an error is one draw;
  - a signature shows every default as the code has it, or none; "calls" only of a real call.
- **Public renames** proposed by unit 07: `compensate_migration(keystone=)` to
  `interpolation=`; `CompensatedPulses.fold` and `.rate`;
  `FoldFactorSearch.doppler_cycles_per_pulse`; `RangeSpectrum.data_rfst()`; the stage
  `verify/keystone` to `verify/migration`. By unit 09: `ls_cancel_sliding(n_samples_per_block=)`,
  `doppler_notch_response_linear(n_samples_cancellation=)`, `Context.cancelled`. Each needs a
  second agent's view (`work/page-NN/writer-code.md`).
- **Wording** (unit 09): the glossary's batch row, `settings.py`'s "batch" messages, "full-CPI"
  in two scenario 005 TOMLs; the guide README's intro still says "pages 2 to 6" (unit 07).
- **`verify/chain.py`'s Pfa measurement** still runs `cfar_detect(wrap=True)` on gated and noise
  maps, which the pipeline now clips. Both aim at the same Pfa; mirroring the pipeline would move
  K1 to K3's measured numbers. Left as is (the owner, 2026-12-11).
- **Guards written twice**, in `clutter` and `settings` (unit 09).
- **Citations the code round dropped or coarsened** (unit 09): Colone's equation numbers,
  Haykin §9.8, Widrow §III, Kulpa, Bussgang eq. (20); for the owner, who has the texts.
- **More rule edits:** page 7's judges propose ten (page) and eight (code), page 9's nine and
  eight, each in `work/page-NN/judge-page.md` and `judge-code.md`, section 5. To be merged with
  page 5's eight into one proposal at the end of wave 1.

## Checks owed

Opus checks the earlier ruling would have Fable re-check: every checker of rounds 1 and 2 of
units 05, 07 and 09.

## Usage

The owner's reading on 2026-12-11, at the 5-hour reset: 5-hour 0 %, weekly 78 %, Fable 61 %.
Wave 1's page rounds used one whole 5-hour window.

## Resume prompt

Start the pass lead from the pass worktree with the sibling folders added:
`cd /Users/yuting/repos/radar-forge-readability-pass && claude --add-dir /Users/yuting/repos`.
On another computer, clone the repo and fetch the three unit branches; the scratch folder is
not there, so work from these notes.

```text
You lead the readability pass over radar-forge, pages 05 to 13, taking over from a lead
whose session stopped. Read CLAUDE.md, then CLAUDE-readability.md (all of it), then
readability/README.md, check.md, write.md and code.md "Reading the code". You plan, brief,
rule, rebase, merge and push; you write no page and no code. Fetch first: the pass branch
and the unit branches docs/readability-page-05, -07 and -09 are on the remote. Take each
wave-1 unit from where "Where things stand" leaves it to a finished pair: page, judge,
code round, bug fixes each with a test seen failing first. Merge each into
refactor/readability-pass, run the gates (check_text.py, check_code.py, make lint type,
make test-fast, the slow tests its checker names; never make test, make check, a bare
uv run pytest or a CI dispatch), update these notes in a docs(readability) commit, push,
and read the push's own output. Then stop with a resume prompt for wave 2 (06, 08, 10).
```
