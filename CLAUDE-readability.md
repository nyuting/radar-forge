# The readability pass: running notes

Every guide page, module and open spec is being brought to the aims in
[`readability/README.md`](readability/README.md), checked as
[`readability/check.md`](readability/check.md) says. This file is the hand-over: a new session,
or the owner on another machine, picks up from here. It is deleted before the pass merges into
`main`; what it records moves to the pull request.

**Note from radar-forge-54, the Windows computer, 2026-12-04 11:40: hold new agents until 12:10.**
The owner's `/usage` at 11:38 read 5-hour 90, weekly 10, Fable 17; the 5-hour window resets at
12:10. The Windows computer's logs hold about $26 of that window and $11 of the week, so most of
the use is elsewhere: this pass's Fable re-checks and the 11:47 fix round. At the usual rates ($2-3 a 5-hour
percent) the window ends in a few dollars. The owner asks: start no new agent before 12:10, and let
running ones write their reports to disk, as the learnings say.

Also, on the Windows computer the local branch `docs/readability-module` (not pushed; for the
owner's review) revises `readability/README.md`, `write.md`, `check.md`, `code.md`,
`check_text.py` (`--repeats`), and the prompts `unit-lead.md`, `writer-common.md` and
`reader-instructions.md`: one home a fact, a 40-line opening, only MISSING a gap, a trim on every
text. Until the owner rules, keep to the current files; if you edit any of these, say so here.
`0574bb4` (write.md's page 4 example) is seen; that branch will take it when it rebases.

**Who does what.** A lead plans, writes briefs and questions, and decides when a unit is done.
Until 03:00 on 2026-12-04 the pass ran on the owner's team-premium account, where the lead, the
unit leads, checkers and judges were Claude Fable. From 03:00 it ran on a personal-pro account
with no Fable, where every role but the cold reader is Claude Opus 5.5; cold readers stay Claude
Sonnet 5.5, each a fresh subagent. A checker is never the writer's agent and is never told the
writer's reasoning.

**A check made by an Opus checker is checked again by Fable.** The owner's ruling: when Fable is
available, a fresh Fable checker goes through each such check once more, against the code. Opus
checks so far: one. Page 2's code round was finished on 2026-12-04 by Opus 5.5 at extra-high
effort (lead and writer), with no new checker: the Opus lead read its last round
(`work/page-02/last-round-code.diff`, the writer's `writer-code2.md`) against the earlier
checker's fix lines (`checker-code1.md`). Its commits: `50e9ee2` refactor(propagation): make page
2's three modules follow its steps; `b208a6d` fix(coordinates): give the origin an elevation of 0,
not NaN; `a1dca25` fix(coordinates): name reference_latitude_deg when it is out of range. A fresh
Fable checker goes through them again, against the code, when Fable is available; the resume
prompt's first step covers it. A lead that runs an Opus checker, or reads a last round in its
place, adds its unit and report file to this paragraph. Two: page 1's code round, finished at
07:50 the same way by an Opus 5.5 unit lead and one Opus writer (extra-high): the lead read the
writer's fixes (`work/page-01/last-round-code.diff`, `writer-code2.md`) and both bug fixes
(`writer-code2-bug1.md`, `writer-code2-bug2.md`) against the earlier checker's fix lines
(`work/page-01/checker-code1.md`), with no new checker. Its commits are in the list below.
Three: page 4's code round, merged at 08:40 by an Opus 5.5 unit lead. A fresh Opus checker
(`work/page-04/checker-code1.md`) checked the code and both page diffs; one Opus writer made its
fix lines and the two bug commits, and the lead read that last round
(`work/page-04/last-round-code.diff`, `writer-code2.md`, `writer-code2b.md`,
`writer-code2-bugs.md`) against them, with no new checker. Its commits are in the list below.
Four: page 3's code round, merged at 09:26 by an Opus 5.5 unit lead. A fresh Opus checker
(`work/page-03/checker-code1.md`) checked the refactor and the three fixes, each saved apart
before any commit, and the page's round 3; one Opus writer made its fix lines, each in its own
step, and the lead read that last round (`work/page-03/last-round-code.diff`,
`writer-code-round2.md`) against them, with no new checker. Its commits are in the list below.
**Fable re-checked one to four from 11:00 to 11:31**; each report is
`work/page-0N/checker-code2-fable.md`, and the results open the list below. Five: Fable's fix
lines, at 11:47, by the Opus 5.5 pass lead and one Opus writer (extra-high): the lead read the
round (`work/fable-fixes/last-round-code.diff`, `writer-step1.md` to `writer-step3.md`) against
the four reports' fix lines, with no new checker. It is the list's last entry, and owed a
Fable re-check.

**From 06:50 on 2026-12-04 the work is split across two computers.** From 07:10 the code rounds
of pages 1, 4 and 3 ran on the owner's computer, where the worktrees and the scratch folder are,
on the team-premium account: an Opus 5.5 pass lead (extra-high) started one Opus unit lead a
unit, in that order, from the [restart prompt](#restart-prompt-for-the-code-rounds). All three
are merged (07:50, 08:40, 09:26). Fable had 9 of its window left until 11:00, so it checked
last: from 11:00 to 11:31 four fresh Fable checkers went through pages 1 to 4 on the same
computer, and their fix lines went in as `a630457` to `f2d7e0c`, pushed. Another computer may
also use the account and push. Fable sees only the pushed branch, so each entry below carries all that it
needs. A finding goes into the notes and, where it needs one, a fix commit on
`refactor/readability-pass`. Every session fetches before it pushes.

Opus checks owed a Fable re-check. Pages 1 to 4 were re-checked from 11:00 to 11:31 (results
first); the fix round after them, the last entry, is still owed one.

**Fable's results, 11:31** (fresh Fable checkers, one a page, each briefed from its entry below).
Every commit stands: nothing the code rounds wrote is false or lost, but for page 4's F1, a
summary the refactor rewrote. Counts are FALSE, LOST, RULE, TASTE; the pass lead's ruling follows
each finding.
- **Page 1: 2, 0, 6, 7.**
  - FALSE 1: page 2 pointed twice at a sentence of `radar`'s module docstring that `2b19ace` cut.
    Accepted, `2308760`: Limits and scenario 002.
  - FALSE 2: `Radar.__post_init__`'s "batch not its PRI" is false at an edge, since the two are
    compared in whole samples (a 1 ms batch at 999.9999 Hz and 8 MHz passes). Accepted, `a630457`.
  - RULE 1 to 4: no checker could see the section numbers of Skolnik (§2.3, §8.4), Richards 2nd
    ed. (§3.1.3, §4.6.1), Willis (§1.2) or Oppenheim (§8.5). Accepted, `a630457`: each cites the
    chapter seen. A person with the books may restore a section.
  - RULE 5: NaN undefined at its first use on page 1. Accepted, `2308760`.
  - RULE 6: `_check_finite` let `math.isfinite`'s own `TypeError` through, naming no field.
    Accepted, `93d9af7` fix(radar), seen failing first.
  - Four lines of these notes were inexact; mended here:
    - `2b19ace` also adds a local, `bandwidth_arr`, with the same operations;
    - of the 20 changed lines of `errors.txt`, 17 are newly refused inputs and 3 were refused
      before, with another text;
    - before `112e004`, infinity passed nine fields, not six;
    - `112e004` also moved `10**400`, now an `OverflowError`, and a one-element negative array,
      which lost its named `ValueError`.
  - Bugs 16 to 19 are all confirmed (their rows).
- **Page 2: 1, 0, 0, 3.**
  - FALSE: `doppler_shift_hz` called itself "the one place the sign convention lives". The text
    is older than the round. Accepted, `d043800`.
  - `b208a6d`: over about 4 million points no bit moves but the elevation at a zero range. "As
    pymap3d's is" is true: the checker read the source archive of release 3.2.0 and did not
    install it.
  - `a1dca25`: every edge behaves as intended. Nothing moved, byte for byte
    `compare-fixes.out`.
  - One clause of `b208a6d`'s message overstates: the plot simulator's callers do not all stop
    warning (bug 15).
- **Page 3: 2, 0, 1, 6.**
  - FALSE 1: the `_WHOLE_SAMPLE` comment's "below float64's resolution". The text is older
    than the round. Accepted, `45d0c13`.
  - FALSE 2: `a5f6b27`'s message. The commit stays; recorded in bug 4's row.
  - RULE: the stop-and-hop warning named `signal.py`'s own line for two of the three generators
    (code.md §8). Accepted, `f2d7e0c` fix(signal), seen failing first.
  - Bug 22 is confirmed (its row).
- **Page 4: 2, 0, 1, 7.**
  - F1: `window`'s "at most 1" is false with `normalise` (Hann over 256 samples peaks at 2.008).
    Accepted, `718d522`.
  - F2: write.md rule 12's example quoted page 4 in words the page no longer holds. Accepted,
    `0574bb4`: the example only, the rule's own text unchanged.
  - R1: T_B undefined in `batched_correlation`. Accepted, `718d522`.
  - 24 758 old-against-new calls: none moved, but warnings on inputs both versions refuse.
  - Bugs 20 and 21 are confirmed (their rows).
- **TASTE lines** of all four were left, and so were the proposals (Proposals, item 10).

- **Page 2's code round** (`coordinates.py`, `propagation.py`, `_periodic.py`). An earlier
  checker checked the writer's and the trim's work. The Opus lead then read the last round
  against that checker's fix lines, with no new checker. Check from git:
  - `50e9ee2` (parent `76b2edb`). With docstrings stripped, each module's code must equal the
    parent's; the one exception is that `enu_axes_in_ecef` moves to just after `ecef_to_enu_m`.
    Every changed docstring sentence must be true against the code. The last round's sentences
    first:
    - the coordinates module's "The last three serve other stages …";
    - the azimuth "folded into [0, 2 pi)";
    - `PropagationPaths`' "the generators read only its magnitude";
    - the propagation module's three paragraphs;
    - `_periodic`'s "some carry a comment starting "Unguarded"";
    - "``signal``'s generators";
    - `_specified_paths`' zero angles.
  - `b208a6d`: elevation masked `where=range_m != 0.0`. No bit may move except at a zero range.
    Test random points, points from 1e-162 m to 1e150 m, NaN rows, an empty input and one point,
    with its return types. Is "as pymap3d's is" true? Read pymap3d's `enu2aer` source; do not
    install it.
  - `a1dca25`: the `reference_latitude_deg` guard. Test ±90 exactly, a NaN or an array reference
    latitude, and which error comes first in `geodetic_to_enu_m`.
  - Scenarios: `scripts/run_scenario.py` at `76b2edb` and at `a1dca25` must give the same
    outputs, since no scenario reaches the origin or a bad latitude. The slow tests the earlier
    checker named passed at `a1dca25` (`tests/test_plot_simulator.py`, `test_scan_tracker.py`,
    `tracking/test_hypotheses.py`, `tracking/test_imm.py`: 5 passed).
  - Settle as proposals:
    - `doppler_shift_hz` says it is "the one place the sign convention lives", yet
      `bistatic_range_rate_from_doppler_mps` writes its own minus sign; CLAUDE.md says the
      same.
    - `n_bounces` is 1 for leakage.
    - Bug 14 was left to the owner.
- **Page 1's code round** (`radar.py`, `constants.py`, `units.py`; page 1, and one sentence of
  page 2). An earlier checker, run before 03:00, checked the writer's restructure and the trim,
  ran bugs 1 and 2 on a scratch copy and gave fix lines. The Opus unit lead ruled (Rulings,
  below); one Opus writer made the fixes and the two bugs; the lead read each diff against the
  fix lines, reran the snapshot and the failing tests, with no new checker. Check from git:
  - `2b19ace` refactor(radar): make page 1's three modules follow its steps (parent `c3ccb72`).
    - With docstrings and comments stripped, each module must equal the parent's except:
      `radar.py`'s order (the page's steps 1, 2, 3, 5, then the noise, then the helpers);
      `_look` renamed `_direction`; `_check_positive` new, called in the old field order with
      the old text; the locals `site` to `geodetic`, `cosine` to `cos_beta`, `accel_mps2` to
      `target_acceleration_mps2`, `acceleration_mps2` to `route_acceleration_mps2`,
      `site_axes_m` to `offset_site_m`; and R̈_b's four terms named and added in the old order.
    - Every changed docstring sentence must be true. The fix lines first:
      - `range_period_m`: "where the map's range axis wraps", "its whole span unless the map is
        range-gated";
      - `rate_period_mps`: "twice the radial-velocity span for one site";
      - `TargetGeometry`: "Rates are positive receding", azimuth "clockwise from north";
      - the noise comment, "the noise a caller divides `propagation.received_power_w` by";
      - `geometry`'s baseline comment, "differs in the last bits".
    - Citations (code.md §4.1): CODATA 2018 for `c` and `k`, and NIMA TR8350.2 Table 3.3 for
      R_1 = 6371008.7714 m, which the writer saw; Skolnik 3rd ed. §2.3 for T_0, which it did
      not (`radar.py` cites the same section for N_0). `radar.py`'s other citations were never
      checked against their sources.
    - Page 1: "bistatic with one elsewhere".
  - `112e004` fix(radar): refuse a setting that is NaN or infinite.
    - `_check_finite` runs first in each `__post_init__` over every numeric field. Every text
      for a finite value must be unchanged.
    - Test NaN and ±inf in each field, which field is named when two are bad, and an int, a
      numpy scalar, a one-element array and a str. The writer found the last two now raise
      `math.isfinite`'s `TypeError`, which names no field; the one-element array was accepted
      before in 11 fields.
    - Page 1: the refusal list's first bullet, and the `Site` bullet's new clause.
  - `24e8551` fix(radar): refuse a monostatic target on the site.
    - Test zero, -5, NaN, inf, `[1e4, 0]`, an empty array, and a broadcast range.
    - Page 2 l.170-172 and `monostatic`'s one docstring line.
  - Scenarios: `scripts/run_scenario.py <toml> --scans 3 --out <dir>` at `c3ccb72` and at
    `24e8551`, for the three `scenario_001_*` configs and `scenario_002_bistatic_xband`: the
    outputs must agree but for the wall-time lines and the run path, since no scenario builds
    a NaN setting or a monostatic geometry at range zero. The scratch snapshot found only
    `errors.txt` changed, 20 lines, each a newly refused input.
  - The slow tests that passed at the unit's head: `tests/test_conventions.py` (4 passed) and
    `tests/test_scenarios.py -k three_scans` (9 passed).
  - Settle as proposals: the `TypeError` above; `PointTarget` (bug 1's row); bugs 16 to 19;
    the checker's eight taste lines, left by the owner's steps; and the two code reads after the
    refactor (Where things stand).
- **Page 4's code round** (`dsp.py`; page 4's opening trim and five clauses of the page;
  scenario 001 S1's description). A fresh Opus checker (`work/page-04/checker-code1.md`) checked
  the earlier writer's restructure and trim of `dsp.py`, the page's round 2 (never checked before)
  and its opening trim. Counts, false, lost, rule, taste: code 2, 0, 5, 10; round 2 0, 0, 1, 3;
  the opening trim 0, 0, 0, 1. Rulings: all FALSE and RULE lines taken, three in the lead's
  words, and five TASTE lines ([Rulings](#rulings)). One Opus writer made them; the lead read the
  diff against each, with no new checker. Check from git (parent of the first: `9c05c24`):
  - `d7668b8` docs(guide): trim page 4's opening to 84 lines (120 before). Every number in the
    opening re-derives (column 234 at 35 075.7 m, column 999 at 149 746.3 m, rows +15.30, -5.02,
    -15.18 m/s, S2's 25 samples and +13.98 dB, S3's ±458.87 m/s) and every cut fact has a home
    on the page. The page's round 2 is inside `f84abe3` (its diff is not in git): read the page
    at `987f7ea` as a whole for what is true.
  - `ca78d24` refactor(dsp): make page 4's module follow its steps.
    - With docstrings and comments stripped, `dsp.py` must equal `d7668b8`'s except:
      - the order: the page's seven steps, `_taylor_nbar` after `window`, the shared helpers
        last;
      - `_prepare_transform` renamed `_weighted_for_fft`, body unchanged;
      - `unfold_dual_period`'s body split into `_candidates`, `_miss_round_circle`,
        `_keep_nearest` and a named `miss_in_bounds`, its private `fold` calls now
        `fold_into_period`, `residual` now `miss`;
      - in `batched_correlation`, the locals `n_samples`, `n_window` and `windows` renamed
        `n_stream_samples`, `n_slice_samples` and `stream_slices`; the bare 4 named
        `_FFT_BUFFERS`; the chunk size and the convolution each split into two named lines;
      - in `fold_range_rate_mps`, `flipped` renamed `doppler_mps` and the fold named
        `folded_doppler_mps`.
    - Every changed docstring and comment must be true; the last round's lines first:
      - `_taylor_nbar`: max(2, ⌈2A² + ½⌉), "Enough, not the smallest" (at 60 dB 13, where 10
        reaches -60.05 dB at 64 samples);
      - the Chebyshev comment, 625 and 4145 samples, and the page's clause on SciPy's warning;
      - `fold_into_period`'s comment on `_periodic.fold`;
      - `_candidates`' premise;
      - `range_bin_centres_m`'s T_c and `n_bins`;
      - `delay_bin_centres_m`'s gated pulsed map;
      - the page's "0.4 by the burst's end" (1.33 dB at 0.3 of a column, 1.84 at the drift),
        "near 1.5, 2.5 and 3.5 bins", "a row's or a column's ends", and the range unfold's
        equal periods.
      Then the module docstring's step list and page path, and the first writer's `window` "at
      most 1" and `WINDOW_NAMES` "five fixed shapes, in order of falling sidelobes".
  - `ac64460` docs(config): S1's description. Re-derive from the TOML over its 120 scans: range
    period 149 896.2 m; rate period 30.5911 m/s; -110.61 m/s (scan 93) to +78.63 (scan 9); at most
    four periods; 20 scans unfolded. Does anything read `Scenario.description`?
  - `987f7ea` fix(dsp): fold a zero range rate to +0.0. Test 0.0, -0.0, a whole period, a scalar,
    a 0-d array, float32 and a list: only an exact zero may move, from -0.0 to +0.0, and the return
    types stay.
  - Scenarios: `scripts/run_scenario.py <toml> --scans 3 --no-figures --out <dir>` at `d7668b8`
    and at `987f7ea`, for `scenario_001_fmcw_low_prf`, `scenario_001_pulsed_medium_prf`,
    `scenario_001_fmcw_dual_prf`, `scenario_004_keystone_k1`, and with `--scans 2`
    `scenario_005_static_leakage` and `scenario_006_parallel_resolved`. The outputs must agree but
    for the wall-time lines and the run path. The scratch snapshot found them equal; of its 264
    probes only bug 12's two moved, and `api.txt` only the two summary lines the writer mended.
  - The slow tests that passed at the unit's head, before the rebase: `-m slow tests/test_dsp.py
    tests/test_migration.py tests/test_datachip.py tests/test_pipeline.py tests/test_scenarios.py
    -k "not test_the_whole_window"`, 22 passed in 4 min 13 s. Not run: the scenarios' whole
    windows.
  - Settle as proposals: bugs 20 and 21; the checker's TASTE lines left (`doppler_mps`, f_D in
    `batched_correlation`, the map's axis check, the module docstring's pipeline line, step 7's
    order); `unfold_dual_period` public or private (its writer leans to public, as the page names
    it); `pipeline._pair` calls the miss `distance_m` (page 5's unit).
- **Page 3's code round** (`signal.py`; page 3's step 7 order and two Limits entries;
  `tests/test_signal.py`, `tests/test_conventions.py`). A fresh Opus checker
  (`work/page-03/checker-code1.md`) checked the refactor and the three fixes, each saved apart
  before any commit, and the page's round 3 (`last-round.diff`, inside `fe8a3ac`, never checked
  before). Counts, false, lost, rule, taste: refactor 0, 0, 1, 3; round 3 0, 0, 0, 1; bug 3's fix
  2, 0, 0, 2; bug 4's 2, 0, 0, 0; bug 9's 0, 0, 1, 0. Rulings: every FALSE and RULE line, three
  TASTE lines and one page clause of the lead's ([Rulings](#rulings)). One Opus writer made them,
  each in its own step; the lead read the diff against each, with no new checker. Check from git
  (parent of the first: `c540688`, whose `signal.py` is `f84abe3`'s):
  - `554cc4b` refactor(signal): make page 3's module follow its steps.
    - Nothing a caller sees may move, not a bit. With docstrings and comments stripped,
      `signal.py` must compute what the parent's does, with:
      - the order of the page's eight steps (the module docstring lists each with its
        function), the shared argument checks last;
      - new private helpers `_stop_and_hop_bistatic_range_m` (absorbing `_slow_time_s`),
        `_gated_fast_time_s` (the gate's check and slice, once inline in `pulsed_baseband`),
        `_code_drawn_or_given`, `_carrier_phase_change`, `_checked_rx_response`;
      - private renames: `_check_dwell` to `_check_burst`, `_delayed` to `_delayed_code`,
        `_deramp_kernel` to `_deramped_echo`, `_pulse_kernel` to `_pulsed_echo`, `_pulse_echo`
        to `_chirp_echo`; and locals for one meaning each (`n_samples` kept only for a pulse's
        fast-time samples; `span_hz` to `doppler_period_hz`; `radiated` to `sent_code`; the
        nested `chunk_signal` to `scaled_echo`; `moving` to `carrier_moves`);
      - `stream_baseband`'s noise through `_add_noise` (`stream + noise` for `stream += noise`,
        the same draws).
    - Every changed docstring and comment must be true; the last round's lines first: the
      stop-and-hop warning's summary and page Limits ("a path's rate at the burst's start";
      bug 22 is why), `fmcw_deramp_baseband`'s "complex response", `_sum_over_paths`' "adds a
      channel axis", `_carrier_phase_change`'s phasor. Then each fact the trim cut has a home
      (the checker's §1 lists them; `ambiguity_function`'s sentence on χ came back), and the
      page's step 7 bullets (the amplifier now before the delays, moved whole).
  - `84e4eef` fix(signal): bug 3. Derive the method (a batch's whole samples of offset a
    circular shift, the Taylor series on the fraction, at most half a sample) and test
    `_delayed_code` against an exact per-batch delay, rows of ifft(S e^{-j2πk d_b}), at walks
    from 0.005 to 20 000 samples, a walk that turns back, a negative delay and one batch: the
    checker found at most 5.9e-12, and bit for bit the parent's below a walk of one sample. The
    comments: 17 terms at reach π/2 for the 1e-10 tolerance, so the loop runs at most 16 times;
    2048 batches for 005; the test's "1.5e-6 at 16". Page: the Limits entry "A fast noise-radar
    path" and step 7's pointer to it are gone.
  - `a5f6b27` fix(signal): bug 4. The new test fails at the parent naming only
    `radar_forge.signal.fmcw_deramp_baseband`; it reads `radar_forge/__init__.py` as well as
    `MODULE_NAMES`; `tests/test_conventions.py`'s own docstring is raw.
  - `ce3d104` fix(signal): bug 9. The jerk test: 4.4 turns of carrier over 64 µs at 1e14 Hz/s²,
    the delay walking under 4e-3 of a sample; it fails at the parent (largest error 4.46).
  - Scenarios: `scripts/run_scenario.py <toml> --scans 3 --save-iq --no-figures --out <dir>`
    at `c540688` and at `ce3d104`, for `scenario_001_fmcw_low_prf`, `_fmcw_dual_prf`,
    `_pulsed_medium_prf`, `scenario_002_bistatic_xband`, `scenario_004_keystone_k1`, `_k2`,
    `scenario_005_static_leakage`, `_varying_clutter`, `_distorted_transmitter` and
    `scenario_006_parallel_resolved`: the IQ bit for bit, the other outputs equal but for the
    wall-time lines and the run path. The scratch comparison found them so; of its 34 message
    triggers only one moved (a walk of 28 samples no longer raises `OverflowError`), and of its
    46 old-against-new cases seven, each explained (bug 3's walk of 12 samples; five holding a
    path with only a jerk, bug 9; one batch of that path, by 1e-15).
  - The slow tests that passed at `ce3d104`: `-m slow` on `tests/test_conventions.py` (4 passed, 3 s), `tests/test_clutter.py` (6 passed, 2 min 43 s), `tests/test_pipeline.py -k leakage` (1 passed) and `tests/test_scenarios.py -k scenario_005` (6 passed, 4 min 8 s), after the rebase. Not run: the other scenarios' whole windows, which the comparison covers for three scans bit for bit.
  - Settle as proposals: bug 22; the stop-and-hop warning's `stacklevel` (it names
    `signal.py`'s line for the two cubes, the caller's for the stream); the `_WHOLE_SAMPLE`
    comment's "below float64's resolution of a 40 dB leakage path's phase", which the checker
    could not re-derive; the TASTE lines left; check.md's sentences about this pair (proposal 1).
- **Fable's fix lines** (`a630457` to `f2d7e0c`, eight commits, parent `a59f8be`). One Opus
  writer made the FALSE and RULE fix lines in Fable's results above. The pass lead read the diff
  against each line, redid the numbers and saw both fixes fail first; there was no new checker.
  Check from git:
  - The six docs commits (`a630457`, `2308760`, `d043800`, `45d0c13`, `718d522`, `0574bb4`):
    check each changed sentence against the code and against its fix line. First:
    - `45d0c13`'s numbers: a remainder r under 1e-9 sample turns the band edge π r; its rms
      error is 2π r/√12 = 1.81e-9, which is -174.8 dB, 134.8 dB under a 40 dB path;
    - `0574bb4`'s quotation, against page 4's lines 15 to 18;
    - `d043800` keeps "(Willis [2] §6.1)" as its fix line wrote it, though no checker has seen
      that section.
  - `93d9af7` fix(radar) (parent `0574bb4`): `_check_finite` catches `math.isfinite`'s
    `TypeError` and raises `{name} must be a real number; got {value!r}.` from it.
    - `test_a_setting_of_the_wrong_type_is_named` gives 9 failed with `radar.py` at its parent
      and 9 passed at the commit.
    - Still unnamed: `10**400` (an `OverflowError`) and `Decimal("sNaN")`.
    - Page 1's l.151 says each constructor raises a `ValueError` naming the setting; it does not
      mention this `TypeError`.
  - `f2d7e0c` fix(signal) (parent `93d9af7`): each generator calls
    `_warn_if_stop_and_hop_is_strained` straight after `_check_burst`, and `_synthesise` no
    longer calls it.
    - The stream's call moved up two lines, since the fix line says "each generator".
    - With `signal.py` at its parent, the FMCW and pulsed tests fail: 2 failed, 1 passed. At the
      commit, 3 passed.
    - A strained path now warns before a later input check raises.
    - No sample moves: `scripts/run_scenario.py` must give the same outputs at `a59f8be` and at
      `f2d7e0c`.
  - Slow tests that passed: `tests/test_scenarios.py -k three_scans` (9 passed) after
    `93d9af7`, and `-k scenario_005` (6 passed, 4 min 4 s) after `f2d7e0c`. The nothing-moved
    scripts were not rerun.

## Where things stand

Updated 2026-12-04, 09:30. The night's run ended at 06:00, when the owner reviews. On the
personal-pro account the first run went no further than these notes (decisions, 12-04); a second
run finished page 2's code round. A Fable lead takes over from the
[resume prompt](#resume-prompt). From 07:10 an Opus pass lead on the owner's computer runs the
code rounds of pages 1, 4 and 3, one unit lead at a time, from the
[restart prompt](#restart-prompt-for-the-code-rounds); each unit's row below changes when it
merges. Page 1's merged at 07:50 (`2b19ace`, `112e004`, `24e8551`), page 4's at 08:40
(`d7668b8`, `ca78d24`, `ac64460`, `987f7ea`), page 3's at 09:26 (`554cc4b`, `84e4eef`,
`a5f6b27`, `ce3d104`): the code rounds of pages 1 to 4 are all merged. **11:50:** Fable
re-checked all four from 11:00 to 11:31 and every commit stands. Its FALSE and RULE fix lines
are `a630457` to `f2d7e0c`, pushed; that round is owed a Fable re-check (top of these notes).
Next: pages 5 and 6, from the [resume prompt](#resume-prompt).

| # | Unit | State | Branch |
| :-- | :-- | :-- | :-- |
| 0 | Triage | done: 13 texts and 17 modules read, old files surveyed | `refactor/readability-pass` |
| 1 | Glossary (`docs/user-guide/README.md`) | **done** in three rounds, `c445c3e` | `docs/readability-glossary` |
| 2 | Page 1, then `radar.py`, `constants.py`, `units.py` | page **merged**, `16051ec` (384 lines); code round **merged** at 07:50: `2b19ace` refactor, `112e004` and `24e8551` fixes; **Fable re-checked** at 11:31, the commits stand; its fix lines are `a630457` to `f2d7e0c` | `docs/readability-page-01` |
| 3 | Page 2, then `coordinates.py`, `propagation.py`, `_periodic.py` | page **merged**, `0449c1b` (366 lines); code round **merged**: `50e9ee2` refactor, `b208a6d` and `a1dca25` fixes; **Fable re-checked** at 11:31, the commits stand; its fix lines are `a630457` to `f2d7e0c` | `docs/readability-page-02` |
| 4 | Page 3, then `signal.py` | page **merged**, `fe8a3ac` (350 lines); code round **merged** at 09:26: `554cc4b` refactor, `84e4eef` bug 3, `a5f6b27` bug 4, `ce3d104` bug 9; **Fable re-checked** at 11:31, the commits stand; its fix lines are `a630457` to `f2d7e0c` | `docs/readability-page-03` |
| 5 | Page 4, then `dsp.py` | page **merged**, `f84abe3` (375 lines); opening trimmed to 84 lines, `d7668b8`; code round **merged** at 08:40: `ca78d24` refactor, `ac64460` bug 8, `987f7ea` bug 12; **Fable re-checked** at 11:31, the commits stand; its fix lines are `a630457` to `f2d7e0c` | `docs/readability-page-04` |
| - | The renames | **merged**, `6444e2a`, one `refactor!` commit, 18 files | `refactor/readability-renames` |
| 6-7 | Pages 5 and 6, each with its modules | waiting | |
| 8 | Modules with no page | waiting; seven new pages ruled, 07 to 13 | |
| 9 | Specs 007-010, data-001, tracker-001 | waiting | |
| 10 | Intern tasks and `docs/README.md` | last | |

**The four code rounds stopped at the 5-hour limit, at about 02:30; page 2's was finished at
04:15, page 1's at 07:50, page 4's at 08:40 and page 3's at 09:26.** All four unit leads (the
code rounds of pages 1 to 4) and the agents they had started were cut off together. Their work
is uncommitted in each worktree and their reports are in each unit's scratch folder. Those
agents belonged to the old session and cannot be messaged; a fresh unit lead for each takes
over from `git diff` and the newest reports. Checked on disk at 03:25. The hand-over summary
said page 4's checker had finished; its two report files are stubs that check nothing, so
page 4, like page 3, still needs its checker.

| Unit | Uncommitted in its worktree | Done, reports in `work/<unit>/` | Next step |
| :-- | :-- | :-- | :-- |
| Page 1 | nothing: **done**, merged and pushed (`c3ccb72..24e8551`) | writer (`writer-code1.md`), trim (`trim-code1.md`), checker (`checker-code1.md`), the lead's rulings and hand-back (`lead-handback-code.md`), the last round (`writer-code2.md`, `last-round-code.diff`, `writer-code2-bug1.md`, `writer-code2-bug2.md`, `fixes/` with each failing run), `nothing-moved/lead-final.diff`, `gates/`; code reads of all three modules before and after (`code-read/`) | none: Fable re-checked it at 11:31 (`checker-code2-fable.md`) |
| Page 2 | nothing: **done**, merged and pushed | writer (`writer-code1.md`), trim (`trim-code1.md`), checker (`checker-code1.md`: FALSE 1, LOST 2, RULE 3, TASTE 6; its §6 to §8 hold proposals for other units and six on the exemplar), `code-read/`, `nothing-moved/`; the last round (`writer-code2.md`, `last-round-code.diff`, `fixes/` with each failing run, `nothing-moved/compare-fixes.out`), `lead-handback-code.md` | none: Fable re-checked it at 11:31 (`checker-code2-fable.md`) |
| Page 3 | nothing: **done**, merged and pushed (`c540688..ce3d104`) | writer (`writer-code-round1.md`), trim (`trim-report.md`), code reads of the original, refactored and trimmed module, `nothing-moved/`; each step saved apart in `fixes/0-refactor`, `1-delay`, `2-tab`, `3-jerk`; checker (`checker-code1.md`, scripts in `checker/code1/`), the lead's briefs, rulings and hand-back (`lead/`, `lead-handback-code.md`), the last round (`writer-code-round2.md`, `last-round-code.diff`, each step rebuilt in `fixes2/` with its failing run; the lead's own in `lead/failing/`), `lead/gates/` | none: Fable re-checked it at 11:31 (`checker-code2-fable.md`) |
| Page 4 | nothing: **done**, merged and pushed (`9c05c24..987f7ea`) | writer (`writer-code.md`), trim (`trim-code.md`), code reads before and after, checker (`checker-code1.md`, scripts in `checker/code1/`; `checker-code.md` and `checker-code-pagediffs.md` stay stubs), the lead's rulings and hand-back (`lead-handback-code.md`), the last round (`writer-code2.md`, `writer-code2b.md`, `writer-code2-bugs.md`, `last-round-code.diff`, `fixes/` with each failing run), `nothing-moved/{before,lead-final,lead-rebased}`, `gates/` | none: Fable re-checked it at 11:31 (`checker-code2-fable.md`) |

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
| 12-04 | On the personal-pro account (no Fable; reading in a new lead used 15 of its 5-hour window) the night stopped at these notes: no agent, no code round, no PR. The four code rounds wait, uncommitted, for a Fable lead on the team-premium account. | owner |
| 12-04 | A check made by an Opus checker is checked again by a fresh Fable checker when Fable is available ("Who does what"). | owner |
| 12-04 | Proposal 8 settled. The owner: "preferred commit email is yuting@dxecleaner.org". It is the address in `~/.gitconfig` and on every commit of the pass, so nothing is re-authored and git config stays as it is. | owner |

## Proposals

Rule text is quoted word for word. None is applied yet.

1. **check.md's finished pair.** It reads, with "Page 3" a link to the page: "Page 3 and
   `signal.py` went through the whole cycle: read them as a finished pair." Not true of
   `origin/main` today. Proposal: when this pass finishes page 3 and `signal.py`, the sentence
   becomes true and stays; the examples that cite work not on `main` (the MHT page cut "from
   649 lines to 246", `gate_and_score`, "`signal.py` grew from 644 to 799 lines") are checked
   against what the pass produces and corrected.

   What is true of page 3 and `signal.py` now that page 3's code round is merged (its checker's
   §7, `work/page-03/checker-code1.md`; the lead's counts by `work/page-03/scripts/module_counts.py`),
   sentence by sentence, line numbers of `readability/check.md`:
   - l.59-60, "(`signal.py`'s delay series overflowed at a walk of 28 samples)": true, in the past
     tense: it overflowed from 27.53 samples until `84e4eef`, and errs at most 5.9e-12 since.
   - l.82-83, "merging two `signal.py` helpers was undone, because each sits with its own step":
     false; no merge was made and undone. The trim left `_fast_time_s` and `_gated_fast_time_s`
     apart, because each sits with its own step. The checker's two wordings: "Example: the trim
     left `signal.py`'s `_fast_time_s` and `_gated_fast_time_s` apart, because each sits with
     its own step." or the cut that was undone, `ambiguity_function`'s sentence on χ, which came
     back because the page did not say it.
   - l.89-90, "Page 3 and `signal.py` went through the whole cycle: read them as a finished
     pair.": true now, with two caveats: the last round was read by the lead with no new checker
     (a Fable re-check is owed), and no cold read was made of the module as merged (the trimmed
     version's two reads had no answer missing).
   - l.111, "(page 3: why anyone opens a range gate)": true as a past gap; the page now answers it
     in step 6.
   - l.210-211, "`signal.py` grew from 644 to 799 lines from 16 new functions; its docstrings did
     not grow": false. The writer's refactor took it from 644 lines, 26 functions and 131
     docstring lines to 702, 30 and 131; the trim and the checker's lines left the refactor
     commit (`554cc4b`) at 685, 30 and 115; the three fixes end at 707, 31 and 116 (`ce3d104`).
     A true sentence: "Example: restructured to follow its page, `signal.py` grew from 644 to 702
     lines from five one-step helpers and the step dividers; its docstrings did not grow."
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
8. **The commit email: settled** by the owner on 2026-12-04 (decisions, 12-04):
   yuting@dxecleaner.org, the address every commit of the pass already carries.
6. **Every module on a page or on a named exception list.** The judge would extend proposal 2's
   check that far, so a new module cannot arrive with no page and no decision.
9. **From page 1's code round, not yet judged.**
   - `radar._check_finite` lets `math.isfinite`'s `TypeError` through for a str, None or a
     one-element array, naming no field (code.md §8). It could catch it and raise
     `TypeError(f"{name} must be a real number; got {value!r}.")`.
   - The code reads after the refactor (Sonnet, one intern reader a module), counted as above,
     before then after: `constants.py` 3/0/0/0, then 0/2/0/1, where the missing answer is "the
     longest function", which a module of constants lacks. The reader wanted to know who uses the
     four Earth constants, since the new page line names only c, k and T_0; the checker's taste
     line 8 says the WGS-84 pair is page 2's. Proposal: that line names page 2 too. `units.py`
     2/1/0/0, then 1/2/0/0. That reader wanted to know what `db_to_power` does with -inf, NaN and
     a scalar, and what the `errstate-exempt` tag means. No line was read more than twice in
     either module.
   - The checker's eight taste lines were left, by the owner's steps:
     - `sites_enu_m`: "(default: the receiver's)";
     - `delay_period_s`: "when PRI f_s is a whole number";
     - `Radar.__post_init__`'s docstring, reworded so it reads in one pass;
     - Willis's citation on `geometry`'s summary line;
     - `[7]_` and `[6]_` beside `[1]` in one file;
     - `duty_cycle_linear` "(0, 1]";
     - page 1's refusal bullets in the code's order;
     - `constants.py`'s page.
   - The page's two taste lines were also left: l.6-8's "from the settings" leaves out the
     target's cross-section and range, and l.43's 56.16 m/s is the route's rate where l.334 gives
     28.08 m/s.
10. **From Fable's re-checks (11:31), not yet judged by the owner.** The pass lead's view
    follows each proposal.
    - **CLAUDE.md, for the owner.** It reads: "Doppler = -rate/wavelength, written once in
      `propagation.doppler_shift_hz`". `spec/data-001-formats.md:206` says the same. Proposed:
      "written once each way, in `propagation.doppler_shift_hz` and its inverse
      `bistatic_range_rate_from_doppler_mps`". The lead agrees; the docstring already says so
      (`d043800`).
    - **`n_bounces` is 1 for leakage**, which reflects off nothing. Nothing reads it, and
      `tests/test_propagation.py:488` pins it. Fable recommends 0, in its own fix commit. The
      lead agrees.
    - **`constants.py`'s page line should name page 2 too**, since only `coordinates.py` reads
      the WGS-84 pair. Wording in `work/page-01/checker-code2-fable.md` §5. The lead agrees;
      this is the code read's proposal 9 again.
    - **`PointTarget` accepts NaN and +inf.** Fix it as `112e004` reads, in a
      `fix(propagation)`. `line_of_sight_paths` accepts an infinite cross-section too.
    - **`scenario.py:324-326` hands `Site` and `Receiver` the TOML's values unconverted.** Since
      `93d9af7` a quoted number is at least named.
    - **Four citations, and Willis §6.1**, cite a chapter until a person reads the books.
    - **Page 1's l.151** names only the `ValueError`, not the new `TypeError`.
    - **Bugs 16, 18, 20, 21 and 22: Fable would fix them now**, each in its own commit (their
      rows). The lead's view: they go with the next pass over their modules. A fresh writer,
      seeing each test fail first, can do them in one sitting.
    - **`unfold_dual_period` stays public.** The page-4 checker settled it.
    - **The TASTE lines** of the four reports were left.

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

Found by writers and checkers while re-deriving a page's numbers; bugs 6 and 13 are fixed (page
2's code round), bugs 1 and 2 (page 1's), bugs 8 and 12 (page 4's), bugs 3, 4 and 9 (page 3's), the rest not yet. Each
confirmed one gets
its own `fix(...)` commit with a test that fails first, in its unit's code round.

| # | Where | What happens | State |
| :-- | :-- | :-- | :-- |
| 1 | `radar.py`: `Transmitter`, `Receiver`, `Site`, `PointTarget` | NaN passes every input check, because `nan <= 0.0` is false; infinity passes six fields, and the gains, longitude and altitude have no check at all | **fixed** for the three `radar.py` classes, `112e004`: `_check_finite(settings, *names)`, first in each `__post_init__` over every numeric field, text `{name} must be finite; got {value!r}.`; 36 test cases seen failing first. This replaced the earlier plan (`not value > 0.0`). A one-element array or a str now gets `math.isfinite`'s `TypeError`, naming no field: **fixed**, `93d9af7`, which names the field (Fable's RULE). `PointTarget` (`propagation.py`) is a proposal: `if not self.rcs_m2 >= 0.0:` with today's text, then `if np.isinf(self.rcs_m2):` with `rcs_m2 must be finite; got inf.`; test `PointTarget(rcs_m2=nan)` and `(rcs_m2=inf)` |
| 2 | `TargetGeometry.monostatic(0.0, 0.0)` | returns infinite power with warnings; a negative range passes silently | **fixed**, `24e8551`: after `np.broadcast_arrays`, `if not np.all((range_arr > 0.0) & np.isfinite(range_arr)):` raises `every target must be off the site: range_m must be finite and > 0.`; an empty array passes; five test cases seen failing first; page 2 now says the range is refused. A hand-built `TargetGeometry` with a zero range still builds |
| 3 | `signal._delayed`, the delay series | `OverflowError` once a path moves about 27.5 samples in a burst, and accurate only up to about 9.5 (the largest in any shipped scenario is 0.3) | **fixed**, `84e4eef`: in `_delayed_code` (was `_delayed`) a batch's whole samples of offset are a circular shift and the series runs on the fraction, at most half a sample: at most 5.9e-12 of the path from a walk of 0.005 to 20 000 samples, bit for bit as before below one sample, so no scenario moves; test seen failing first (a walk of 16 erred 1.2e-6, one of 40 raised); the page's Limits entry went. check.md's sentence on it is now true, in the past tense |
| 4 | `fmcw_deramp_baseband` docstring | a literal tab where the maths meant a multiplication sign | **fixed**, `a5f6b27`: a raw docstring and `\times`; a conventions test fails a control character but a newline in any docstring of the package, its `__init__` included; seen failing first, naming only this docstring. Fable: the source held a typed tab byte since `02319ed`, so `a5f6b27`'s message ("not raw, so the \t of \times became a tab") is wrong; the fix is right |
| 9 | `stream_baseband` | a path with only a Doppler jerk gets no carrier phase: the jerk is left out of the `moving` mask | **fixed**, `ce3d104`: the jerk joins the test (`carrier_moves`); test seen failing first; no library code builds such a path, and no scenario output moves |
| 5 | `pipeline._pair` | two bursts at one PRF load, then die with a `ValueError` at detection | unconfirmed; page 5's unit |
| 6 | `enu_to_range_azimuth_elevation_rad` | NaN elevation at the origin, unsaid in the docstring | **fixed**, `b208a6d`: the division is masked `where=range_m != 0.0`, so a zero range gets elevation 0 (pymap3d's answer) and a NaN position stays NaN; test seen failing first |
| 7 | `trajectory.py` `_starts`; `figures.py` opening | docstring shape `(n_legs + 1, 4)` against 5 values; "relative to the peak" against `render_cancellation` | confirmed at triage; unit 8 |
| 8 | `config/scenario_001_fmcw_low_prf.toml` | its description's "80 m/s aircraft" is the old spec's design speed; the aircraft runs -110.6 to +78.6 m/s of bistatic rate | **fixed**, `ac64460` docs(config): the description now gives the aircraft's -110.6 to +78.6 m/s, up to four rate periods, 20 scans unfolded; page 4's code checker re-derived every number again and found nothing that reads the description |
| 10 | `figures.render_range_doppler` | a gated map's dashed range line is folded by the gate's span from zero: on scenario 004 it lands at 395.2 m against a truth of 5000 m, off the figure | page 4's checker confirmed through the renderer; unit 8 (`figures.py`) |
| 11 | `migration.pulse_compress` | flattens a whole-PRI pulsed cube with a channel axis into one stream (peak 9.25 dB low, at the wrong column) | found by page 4's checker; latent, since `scenario.py` refuses a receive array off FMCW; the migration page's unit |
| 12 | `dsp.fold_range_rate_mps` | returns -0.0 for zero | **fixed**, `987f7ea`: `return -folded_doppler_mps + 0.0`, as `doppler_bin_centres_mps` does; the checker judged it worth a commit; test seen failing first; it moves only the two probes that feed exact zeros, no scenario |
| 13 | `ecef_to_enu_m` | a bad reference latitude raised an error naming `latitude_deg`, which in `geodetic_to_enu_m` is the point's own argument | **fixed**, `a1dca25`: `ecef_to_enu_m` checks and names `reference_latitude_deg`; test seen failing first |
| 14 | `received_power_w` | at zero range returns `inf` (documented) with an unscoped `RuntimeWarning: divide by zero`; NaN when the cross-section is zero too. Since `24e8551` `TargetGeometry.monostatic` refuses a zero range, so only a direct call or a hand-built `TargetGeometry` reaches it | page 2's checker, open for the owner: scope the division with `np.errstate` as `units.py:52` does (its recommendation, since the page documents `inf`), or raise; its own `fix(propagation)` commit. Fable (11:31): the lead was right to leave it; `errstate` still gives NaN when the cross-section is zero too, so it recommends raising in `line_of_sight_paths` |
| 15 | `plot_simulator.poisson_clutter_plots` | a clutter region centred on the radar raises `ZeroDivisionError` at `radius_m / centre_range_m` (l.254); l.404 divides by `ranges` and warns for a target on the radar | page 2's checker reproduced it; the plot simulator's unit |
| 16 | `Radar.geometry` | a NaN position is refused with the "off both sites" text; an infinite one is accepted, with three "invalid value" warnings and NaN directions | page 1's code checker confirmed; fix: before the ranges, `if not np.all(np.isfinite(position_m)):` raising `position_enu_m must be finite; got NaN or infinity.`; page 2 l.166 gains "a position that is NaN or infinite raises too". A NaN velocity still gives a NaN rate. Left: the owner's steps for page 1 name bugs 1 and 2. Fable: confirmed, and a TOML reaches it (`settings.Target` does not check the position); fix now, refusing a velocity and an acceleration that are not finite, by name, too |
| 17 | `TargetGeometry.__post_init__` | a scalar `range_tx_m` gets "must have shape (1,), as range_tx_m; got ()" (text only; the refusal is right) | page 1's code checker confirmed; optional fix: first, `if np.ndim(self.range_tx_m) != 1:` raising `range_tx_m must have shape (n_targets,); got ()`. Left, as 16 |
| 18 | `radar.range_resolution_m`, `radar.sweep_rate_hzps` | a zero bandwidth or chirp gives inf with a divide warning; a negative bandwidth a negative resolution, silently (code.md §7) | page 1's code checker confirmed; fix: `if not np.all(bandwidth_arr > 0.0):` (both arguments for the sweep rate) raising `... must be strictly positive.`, as `dsp.py:360` does. `db_to_power(1e5)`'s overflow warning is right, not a bug. Left, as 16. Fable: confirmed; fix now |
| 19 | `Radar.geometry` | a velocity of the wrong shape raises numpy's broadcast error, naming no argument; a scalar velocity is taken as (v, v, v) | page 1's code checker: minor; a guard accepting `(3,)`, `(1, 3)`, `(n_targets, 3)` would refuse the scalar accepted today, so **the owner decides** |
| 20 | `dsp.window` | `window("chebyshev", n, sidelobe_level_db=nan)` returns n NaN weights with a divide warning; `"taylor"` raises a bare `ValueError: cannot convert float NaN to integer` from `_taylor_nbar`, because the check `depth_db <= 0.0` lets NaN through | page 4's code checker confirmed; fix: `if sidelobe_level_db is not None and not depth_db > 0.0:`, so both raise today's "must be negative" text; test: both names with `float("nan")`, `pytest.raises(ValueError, match="must be negative")`. Left: the owner's steps for page 4 name bugs 8 and 12. Fable: confirmed; the guard must refuse -inf too, `not 0.0 < depth_db < np.inf`; worth its commit now |
| 21 | `dsp.unfold_dual_period` | an infinite bound (`max_range_m=np.inf`, `max_range_rate_mps=np.inf`) raises `OverflowError` from `int(np.ceil(...))` in `_candidates`, naming no argument (code.md §8) | page 4's code checker: minor; fix: the first guard adds `or not np.isfinite(upper_bound - lower_bound)` and its text says "finite". Left, as 20. Fable: confirmed, and a TOML reaches it (`max_bistatic_range_rate_mps = inf`); guard each wrapper on its own argument, which its callers pass |
| 22 | `signal._warn_if_stop_and_hop_is_strained` | reads only `paths.doppler_hz`, the rate at the burst's start, so a route that speeds up from rest (a Doppler rate or jerk) is never warned of: an FMCW path from rest reaching 2 range bins a chirp by the burst's end raised no warning (`work/page-03/checker/code1/warn_rate.py`) | page 3's code checker found it; page 3's Limits and the helper's summary now say the warning reads the starting rate. Fix, its own `fix(signal)`: take the largest rate over the burst (`bistatic_range_at_m`'s derivative at its ends and turning point). Left, as 20: the owner's steps for page 3 name bugs 3, 4 and 9. Fable: confirmed, worth its commit now; a draft whose test fails 6 of 6 at `ce3d104` is in `work/page-03/checker-fable/bug22/`, with no checker yet |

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

A ruling that outlives the pass moves to check.md's "Rulings from code rewrites".

**Page 1's code round** (the unit lead, on `checker-code1.md`, 2026-12-04). Every FALSE, LOST and
RULE finding is accepted with the checker's fix line: the noise comment names a caller, not
`propagation.py`; `range_period_m` is where the axis wraps, its span unless range-gated; rates
positive receding, the azimuth convention and whose rate the rate period is, restored to
`TargetGeometry` and `rate_period_mps`; `Site.enu_m`'s tuple named `geodetic`; a comment on
`geometry`'s own baseline (merging it with `baseline_m` would move β in the last bits); R̈_b's
four terms named and added in today's order; CODATA cited by `c` and `k`; `EARTH_RADIUS_M` cited to
NIMA Table 3.3 if the table is seen, else as (2a + b)/3; T_0 cited to Skolnik §2.3; page 1's
"bistatic with one" becomes "bistatic with one elsewhere". The eight taste lines are left, as
the owner's steps ask for FALSE, LOST and RULE only. Bugs 1 and 2 are fixed as the checker ruled
(Bugs found); the writer's four more are bugs 16 to 19, left. The checker's prepared docstrings
for bug 1 were not taken, since its `Transmitter` line made the gain a setting that must be
positive; and a fix line too long for one summary line became a summary plus one sentence.

**Page 4's code round** (the unit lead, on `work/page-04/checker-code1.md`, a fresh Opus checker,
2026-12-04 08:15). The checker counted, false, lost, rule, taste: the code 2, 0, 5, 10; the
page's round 2 (`last-round.diff`) 0, 0, 1, 3; the opening's trim (`895fac4`) 0, 0, 0, 1. It
reran nothing-moved and 8545 old-against-new cases of its own: nothing moved. Every FALSE and
RULE line is accepted:
- `_taylor_nbar` returns max(2, ⌈2A² + ½⌉), enough and not the smallest n̄ (at 60 dB 13, where
  10 already reaches -60 dB);
- the -45 dB Chebyshev limit is where SciPy warns, and does not stop the end spikes (at -45 dB
  they pass the centre from 625 samples); the page's clause says SciPy's reason;
- `_periodic.fold`'s top edge comes back as a comment in `fold_into_period`, and `_candidates`'
  premise (the first candidate lies in one period from the lower bound) in its docstring, with
  `lowest` renamed `first`: the trim had cut both, and both code reads wanted them most;
- `range_bin_centres_m` writes T_c and `n_bins`, not T and N (the lead's wording: N_s would be
  false when the FFT pads);
- `batched_correlation`'s stream length is `n_stream_samples`, and its bare 4 is `_FFT_BUFFERS`;
- page l.31: the cell sits 0.3 of a column off, 0.4 by the burst's end, so 1.9 dB less.

Five taste lines were taken, each a clause a reader could take as false: `delay_bin_centres_m`'s
n_0 is a gated pulsed map's; the shared section names the weighting; the sidelobes sit near 1.5,
2.5 and 3.5 bins; a window tapers a row's or a column's ends; the range unfold refuses equal
periods only past one period. The rest are left. Bug 12 gets its own `fix(dsp)` commit, bug 8 a
`docs(config)` commit with the drafted text unchanged. The checker's two new bugs are 20 and 21,
left, as page 1 left 16 to 19: the owner's steps for page 4 name bugs 8 and 12.

**Page 3's code round** (the unit lead, on `work/page-03/checker-code1.md`, a fresh Opus checker,
2026-12-04 09:05). The checker read the four steps saved apart (`fixes/0-refactor`, `1-delay`,
`2-tab`, `3-jerk`) and the page's round 3 (`last-round.diff`). Counts, false, lost, rule, taste:
the refactor 0, 0, 1, 3; round 3 0, 0, 0, 1; the delay fix 2, 0, 0, 2; the tab fix 2, 0, 0, 0;
the jerk fix 0, 0, 1, 0. Nothing moved at the refactor (its own copy of the comparison, and 19
old-against-new inputs of its own); each fix's test fails on the step before; golden data
untouched. Every FALSE and RULE line is accepted with its words:
- `fmcw_deramp_baseband`'s docstring said "complex channel_response": the rename of a local
  leaked into a public docstring; it says "complex response" again;
- the delay test's comment gave 1.7e-6 for the old series at a walk of 16 samples; it is 1.5e-6
  (1.47e-6 on the test's own set-up);
- the loop comment's "at most 17" counted the first term, made before the loop: at most 16;
- `tests/test_conventions.py`'s own docstring held the two tabs its new test hunts, so it is
  raw; the test also reads `radar_forge/__init__.py`, which `MODULE_NAMES` leaves out;
- the jerk test's tolerance gets its reason (test.md §3).

Three taste lines were taken, each a clause a reader could take as false or one the earlier lead
asked for: `_sum_over_paths` adds a channel axis; `_carrier_phase_change` returns the phasor of
the phase; `_delayed_code`'s comment says why a series (one inverse FFT a batch, 2048 for 005,
against one a term, at most 17). The lead added one clause from the checker's pre-existing find:
the stop-and-hop warning reads only the rate at the burst's start, so page 3's Limits and the
helper's summary now say so, and the code fix is bug 22, left (the owner's steps name bugs 3, 4
and 9). Left: three taste lines (`ambiguity_function`'s reflow, `_batch_rows_shifted`
returning a function, the page's "needs `rng`") and the `_WHOLE_SAMPLE` comment's "below
float64's resolution of a 40 dB leakage path's phase", which the checker could not re-derive.

**Fable's re-checks** (the pass lead, on `work/page-0N/checker-code2-fable.md`, 2026-12-04
11:35). Fable's FALSE and RULE fix lines are all accepted, word for word. The results that open
these notes give each ruling. Two that need a reason:
- the four citations now give the chapter seen, not the section, as code.md §4.1 asks ("If the
  number cannot be seen, cite the level you can see");
- the stream's warning call moved too, since the fix line says "each generator".

Not fix commits: a commit message that overstates (page 2's and page 3's checkers), recorded in
the notes; and the inexact lines of these notes, mended. Bugs 16 to 22 stay open, though Fable
would fix 16, 18, 20, 21 and 22 now. The owner's steps named only bugs 1, 2, 3, 4, 8, 9 and 12.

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
- **A Pro account carries the notes, not a unit.** Reading in a new lead (CLAUDE.md, these notes,
  the rule files, the prompts and the four units' reports) used 15 of a personal-pro 5-hour
  window. Four Opus unit leads with their own agents would have spent the rest before the
  owner's review, and a second cut-off in the middle of commits costs more than waiting.
- **A checker's prepared fix and tests make each bug a short step.** Page 1's writer took about
  five minutes a bug from the checker's diff and test file, and the lead's failing run took one
  `git stash`. The prepared docstrings still need reading: one made a gain a setting that must
  be positive. The same writer also ran old against new on odd inputs and found what the
  checker had not: a one-element array, accepted before, now refused with an unnamed
  `TypeError`.
- **A trim can cut what a cold read wanted most.** Page 4's code trim cut the edge of
  `_periodic.fold` and why `_candidates` takes one step more than the span; the code reads before
  and after both named them first, and the checker put both back. A trim's brief could list the
  cold read's wants as kept.
- **A checker that ends "a clause each" makes a short last round.** Page 4's fresh checker took
  20 minutes; its fix lines went to one writer in three short steps (fixes, two clauses the lead
  added from the writer's doubts, the two bugs), about 15 minutes in all, and the lead's diff-read
  found nothing to send back.
- **Steps saved whole before any commit make a clean last round.** Page 3's refactor and three
  fixes sat as four cumulative snapshots; the checker read each as a commit would be, the writer
  rebuilt each with its own fix lines as new snapshots, and the lead made one commit from each,
  with no history to rewrite. Two traps: `git apply --recount` refuses a `diff -u` hunk that
  plain `git apply` takes, and a comparison script that hard-codes the scratch path saw every
  saved log differ once the scratch folder moved (strip the run path by pattern).
- **A test over `MODULE_NAMES` misses the package's own `__init__.py`.** Page 3's checker planted
  the bug in one module of each kind and found the gap; a mutation of that kind is the cheap
  check of a new conventions test.

## Usage

The owner's figures, percent used, always in the order 5-hour window, weekly, Fable: 6, 43, 43
at the start; 33, 47, 49 after triage and round 1's launch; 75, 54, 61, then 87, 56, 62 late on
12-03; the 5-hour window ran out before its 01:50 reset and the work restarted at 01:54. It ran out
again at about 02:30, with four Fable unit leads and their agents at work. At 03:00 the owner
moved to another account: Opus 5.5 at extra-high effort, no Fable, figures 0 and 0 (5-hour
window, weekly). From there the figures are posted in that order, with no Fable column. On that account,
personal-pro, the new lead's read-in used 15 and 2 by 03:32; it started no agent.

At 07:10 the work moved back to team-premium, with Opus 5.5 at extra-high effort for every role
but the cold reader: figures 0, 75, 91 (5-hour window, weekly, Fable). Fable's window resets at
11:00. Another computer may draw on the same account, so a figure here may include its use.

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
| Page 1's code round, 07:10 to 07:55 | 2 readers | a unit lead and 1 writer (about 280 thousand tokens) | 0 |
| Page 4's code round, 07:54 to 08:45 | 0 | a unit lead, 1 checker (about 330 thousand tokens) and 1 writer (about 190 thousand) | 0 |
| Page 3's code round, 08:50 to 09:26 | 0 | a unit lead, 1 checker (about 300 thousand tokens, 18 min) and 1 writer (about 170 thousand, 10 min) | 0 |
| Fable's re-checks, 11:00 to 11:31 | 0 | 0 | 4 checkers (about 260, 290, 330 and 320 thousand tokens) |
| Fable's fix lines, 11:32 to 11:50 | 0 | 1 writer, resumed twice (about 180 thousand tokens) | 0 |

## Restart prompt for the code rounds

For the owner's computer, if the 07:10 run stops on a connection error or a limit. Start the
pass lead with `cd /Users/yuting/repos/radar-forge-readability-pass && claude --model opus
--add-dir /Users/yuting/repos`, at extra-high effort, and paste the block below. The three code
rounds it ran (pages 1, 4 and 3, from
[`CLAUDE-readability-prompts/unit-lead-code-round.md`](CLAUDE-readability-prompts/unit-lead-code-round.md))
are merged, so only the Fable re-checks are left.

```text
You are the pass lead for the Fable re-checks of the code rounds of pages 1 to 4 of the
readability pass over radar-forge, on this computer (the code rounds of pages 1, 4 and 3
are merged). Read CLAUDE-readability.md's top paragraphs, "Where things stand" and this
section. You plan, brief, rule and commit; you write no code yourself. Not before 11:00 on
2026-12-04: fresh Fable checkers (model: fable), one a page for pages 1 to 4, each given
the block in /Users/yuting/repos/radar-forge-readability-scratch/prompt-page-0N-fable-recheck.md.
Each FALSE, LOST and RULE fix line they give goes to one fresh Opus writer as new commits
on the pass branch (a fix(...) with its test seen failing first). Then close the notes:
each entry gains Fable's result, and one line under the closing report says what the
run added, its gates, and what it did not run. Push, and read the push's own output.
Your hand-back, 25 lines at most: the commits, each gate with its result, what was not
run, what is left, the entries added for Fable.
```

No unit's steps are left: page 3's, the last, merged at 09:26. The Fable re-checks ran from
11:00 to 11:31, and their fix lines are `a630457` to `f2d7e0c`, so this prompt is spent; the
[resume prompt](#resume-prompt) carries on. That round's own re-check is the last entry of the
list at the top.

## Resume prompt

For the owner's team-premium account, where Fable is available. Start the lead from the pass
worktree with the sibling folders added, so it reaches the unit worktrees and the scratch
folder: `cd /Users/yuting/repos/radar-forge-readability-pass && claude --model fable --add-dir
/Users/yuting/repos`. Then paste the block below, with the review time filled in.

```text
You lead the rest of a readability pass over radar-forge, taking over from a lead whose
session stopped. Work from /Users/yuting/repos/radar-forge-readability-pass, branch
refactor/readability-pass. Run until <time> on <date>, when the owner reviews, then give
the closing report. Pace yourself to end by then: start no job you cannot finish.

Read first, in order: CLAUDE.md; CLAUDE-readability.md, all of it (state, decisions,
proposals, bugs, renames, learnings); readability/README.md, check.md, write.md, code.md
"Reading the code", review.md; then CLAUDE-readability-prompts/unit-lead.md,
writer-common.md, checker-common.md, reader-instructions.md. The scratch folder is
/Users/yuting/repos/radar-forge-readability-scratch (work/<unit>/ holds each unit's
briefs, scripts and reports); keep using it.

Standing rulings from the owner:
- You plan, brief, rule between writer and checker, decide when a unit is done, and
  rebase, merge and push. You write no page and no code yourself.
- Models: you, unit leads, writers, trims and checkers are Fable (model: fable).
  unit-lead.md says opus, from the night Fable was out: tell each unit lead to use fable.
  Cold readers are Sonnet (model: sonnet). A checker is always a fresh agent that has not
  seen the writer's reasoning, and checks against the code.
- Nothing waits for the owner: a new page, a public rename, a deletion, a rule edit, a
  push and the pull request go ahead once a second agent and you both judge it sound.
  Log each in the notes, quoting any rule text word for word. If you disagree, it stays
  a proposal.
- Never run the whole test suite (make test, make check, a bare uv run pytest, a CI
  dispatch). Run make test-fast plus uv run pytest -m slow <file> for the files the
  checker names.
- Commits: Conventional Commits. The page first, then the code (refactor), then each bug
  in its own fix(...) commit with a test that fails first. End each with
  Co-Authored-By: <the model that writes it> <noreply@anthropic.com>. Push the pass
  branch after every pair, and read the push's own output. Leave git config alone: the
  commit email, yuting@dxecleaner.org, is settled and already set.
- Usage: the owner posts figures as "5hr, weekly". Never resume a large idle agent for a
  small job; start a fresh one with a short brief. Batch your own work into few turns.
  Write the notes before a limit can stop you.

First: a fresh Fable checker goes over each entry in the notes' list "Opus checks owed a
Fable re-check", against the code from git: a commit's parent is its "before". If you run
on another computer, the scratch folder and the unit worktrees are not there; the entries
carry what the checker needs. A finding goes into the notes and, where it needs one, a
fix commit on the pass branch. Fetch before each push: an Opus lead may be pushing too.

The code rounds of pages 1 to 4 are all merged (page 3's, the last, at 09:26). Open
one draft pull request from refactor/readability-pass into main; its description comes from
the notes and ends with the attribution line. CI runs its whole suite on the pull request by
itself; dispatch nothing. Then settle proposal 1 from page 3's list (in Proposals).

Then, in order, as usage allows:
1. page 5 (05-detection.md, then detection.py and pipeline.py); bug 5 and the
   gated_range_period_m rename proposal are its;
2. page 6 (06-tracking.md, then tracking/ and scan_tracker.py as four code sub-units,
   with the private alias Batch; it hands its many-target sections to new page 13);
3. the new pages 07 to 13 (proposal 4's table);
4. the modules that follow from their names (trim and code cold read only);
5. the six specs in spec/ (each gets a "Read this first" opening, a rewrite, then a
   cycle);
6. the intern tasks, docs/README.md and the top README.md, last.
Bugs 7, 10 and 11 and the open _SYMMETRY_TOLERANCE comment go with the unit that owns
their module ("Bugs found" and the triage of the modules with no page).

At the review time, or if done earlier: the closing report, 40 lines at most, in the
order of CLAUDE.md's "Presenting your plan": what is finished, what is in flight, the
decisions taken, the open proposals, each gate run with its result, and what was not run.
Write it into the notes and push.
```

## Closing report, 2026-12-04

Written at 03:55 by the personal-pro lead (Claude Opus 5.5), for the owner's 06:00 review.

**What changed, and why.** Only these notes. At 03:00 the pass moved to a personal-pro account
with no Fable, and reading in used 15 of its 5-hour window, so the owner ruled notes only. The
notes now hold the stopped code rounds as the disk shows them, the rule that Fable re-checks any
Opus check, and a resume prompt for a Fable lead. Review [`CLAUDE-readability.md`](CLAUDE-readability.md):
"Where things stand" and the [resume prompt](#resume-prompt).

**For the owner.** Start the resume prompt on the team-premium account. I recommend its first
window runs only the four code rounds, since they are closest to done.

**Finished** on `refactor/readability-pass`: the glossary (`c445c3e`); pages 1 to 4, each with a
new opening (`16051ec`, `0449c1b`, `fe8a3ac`, `f84abe3`); the renames (`6444e2a`); the branch's
base, the vivid-voice rules (`e1d8164`) and the root-MUSIC fix (`210cbf8`).

**In flight**, uncommitted in each unit's worktree:

- Page 1: checker done; the rulings, the refactor commit, bugs 1 and 2.
- Page 2: checker done; the rulings, the refactor commit, bug 6.
- Page 3: no code checker yet; then the refactor commit, bugs 3, 4 and 9.
- Page 4: no checker yet, though the hand-over said done (its two reports are stubs); then the
  refactor commit, bug 8, perhaps bug 12. Its opening trim `895fac4` is on its branch only.
- Not started: pages 5 and 6, new pages 07 to 13, the modules with no page, the six specs, the
  intern tasks and the READMEs. No draft pull request: it waits for the code round.

**Decisions taken** tonight, all the owner's: notes only on personal-pro; a check made by Opus
is checked again by Fable; proposal 8 settled, the commit email stays yuting@dxecleaner.org.

**Open proposals**: 1, check.md's "finished pair" sentence about page 3; 2, each module's
docstring names its page, with a check in `check_code.py`; 3, commit.md's integration branches
fast-forward steps that must keep separate commits; 5, rename `clutter.py` to `cancellation.py`
(the lead disagrees; it waits for the owner); 6, every module on a page or an exception list;
7, move `pulse_compress` to `dsp`, and glossary rows asked for by pages 1 and 4. The heading
"What this stage does" is open for the owner.

**Gates** on this commit, in the pass worktree: `check_text.py` passed; `check_code.py`
passed; `make test-fast` passed (1420 passed, 1 skipped, 104 deselected in 30.86s); the pre-push hook on the push.

**Not run**: any agent, unit step, cold read or checker; the slow tests; the whole suite; CI
(nothing dispatched, no pull request); any Fable re-check (none is owed yet).

**Added at 04:20 by a second personal-pro run** (Opus 5.5 lead and one Opus writer, extra-high
effort; usage 23, 3 at the start). It finished page 2's code round: `50e9ee2`, `b208a6d` and
`a1dca25`, merged and pushed. Gates: on the unit branch, `check_text.py`, `check_code.py` and
`make lint type` passed; `make test-fast` gave 1423 passed and 1 skipped; nothing-moved differed
only where the checker predicted (2 of 42 files, 4 of 129 cases); `pytest -m slow` on the four
files the checker named gave 5 passed in 5 min 21 s. On the pass branch, `check_text.py`,
`check_code.py`, `make test-fast` and the pre-push hook passed. Not run: a checker or cold read
of the last round (a Fable re-check is owed), other slow tests, the whole suite, CI.

**Added at 11:50 by the team-premium run from 07:10** (an Opus 5.5 pass lead, three Opus unit
leads with their checkers and writers, four Fable checkers; usage 0, 75, 91 at the start).
- **Added:** the code rounds of pages 1, 4 and 3, merged (`2b19ace` to `a59f8be`); Fable's
  re-check of pages 1 to 4, where every commit stands; the re-checks' FALSE and RULE fix lines,
  `a630457` to `f2d7e0c`.
- **Gates** on `f2d7e0c`: `check_text.py` and `check_code.py` pass, at every commit's hook;
  `make lint type` passes; `make test-fast` gives 1480 passed and 1 skipped; `pytest -m slow`
  gives `test_scenarios.py -k three_scans` 9 passed and `-k scenario_005` 6 passed. Each unit's
  gates are in its entry.
- **Not run:** a checker of the fix round (owed to Fable), the nothing-moved scripts after it,
  the other slow tests, the whole suite, CI.
