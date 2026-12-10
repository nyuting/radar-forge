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
`unit-lead-wave1-resume.md` in the scratch folder. Waves 2 to 4 wait. The owner chose, on 2026-12-11, to
finish wave 1 as page-and-code pairs and stop there for this week's usage.

- **The pass branch** restarted at `main` (`cc19d25`, pull request 17, which holds everything
  the branch had) plus the vivid-voice clauses of `readability/write.md`. It was pushed with
  `--force-with-lease=refactor/readability-pass:4ddc6d9`. The old tip `4ddc6d9` differs from
  main only in one hunk of `signal.lfm_chirp`, where main's is newer.
- **Unit branches** `docs/readability-page-05`, `-07` and `-09` hold each page as it stood when
  the 5-hour limit stopped the run, rebased on the pass branch. A unit reaches the pass branch
  only once its page, code and bug fixes are finished. Tips on 2026-12-11: 05 `7bca6b8`, 07
  `bf18d46`, 09 `861b9be`. Page 07's commit is its round-2 text: its round 3 was half-applied
  (block A normalised, its printed peak still the old 34.48 dB against 34.42), so it stays in
  the unit's worktree and in `work/page-07/lead/page-round3-partial.md` for the unit lead.
- **Commits stay apart** (page, refactor, each fix) until the pull request, which squashes.

| Unit | Modules | Page | Left to do |
| :-- | :-- | :-- | :-- |
| 05 detection | `detection`, `pipeline` | round 3 written; judge ran | the judge's fixes, confirmed by a fresh Fable judge; code round; bugs 5 and 23; the rename below |
| 07 range migration | `migration`, `verify/keystone`, `_fourier` | round 2 checked; round 3 (clause-sized) sent | lead reads the diff against its rulings; judge; code round; bugs 11, 24, 25 |
| 09 leakage cancellation | `clutter`, `verify/leakage` | round 3 (clause-sized) written | lead reads the diff; judge; code round; bug 26 to confirm |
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
no library has a keystone. The round-3 list is `work/page-07/lead/rulings-round2.md`.

**09 leakage cancellation.** A new page, 330 lines at round 1, 344 now; opening 56 lines.
- round 1: whole 8/5/0/0, opening 5/3/1/0, segment 3/2/0/0; checker 5/1/5/7; trim -4;
- round 2: whole 7/5/0/0, opening 5/3/1/0, segment 3/2/0/0; checker 2/0/3/4; trim -4.

The method check agrees on every step; Colone 2009 and 2016 could not be opened (403), so the
page marks them *unverified*.

## Bugs

Carried in, numbered as in the pages 1 to 4 notes: 5 `pipeline._pair` (unit 05); 7
`trajectory._starts`' shape (unit 12; its `figures` half is out of scope); 11
`migration.pulse_compress` with a channel axis (unit 07); 15
`plot_simulator.poisson_clutter_plots` at the radar (unit 12). New:

- **5, confirmed.** Two bursts at one PRF load, then the range-Doppler stage stops with
  `ValueError: the two rate periods must be different.`
- **23.** `pipeline._detect` wraps a map's range axis (`wrap=True`, `wrap_axes=(0, 1)`, a
  circular `_merge_sidelobes`) when `range_wraps` is false, on noise maps and range-gated maps
  alike. Scenario 005: a false alarm or two at the window's ends in 11 to 14 scans of 120. At
  1e-6 it moves the CFAR shortfall from 0.85 dB to 1.04 dB.
- **24** (unit 07 numbered it 23). The keystone at fold factor 0 loses the target in silence
  when the band straddles two fold factors.
- **25.** `compensate_migration` accepts a negative `fold_factor_max`, a misspelt method and
  `jerks_mps3=[]`.
- **26, to confirm.** `clutter`'s `fill_notch` after loading (unit 09's writer, round 3).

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
