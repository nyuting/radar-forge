# Reviewing a pull request

How to review a PR here and write it up, for people and AI agents alike. The `/readability-review`
skill points here. The same lists serve an
[audit of existing code](#5-auditing-existing-code) and a [refactor](#6-refactors).

Readers are interns and students, so a review teaches as well as gates. It holds a PR to both
halves of the bar in [`CLAUDE.md`](../CLAUDE.md) (its opening paragraph): a current method with
correct, cited maths, in code a newcomer can follow. **Every claim is run, not argued**: a root
cause, a bug, a passing test, a number. Anything unrun goes under "discuss", marked unverified.

## 1. Procedure

1. **Fix the base.** `git fetch origin main pull/N/head:pr-N`, then diff against the merge base:
   `git diff --stat origin/main...pr-N` (three dots). Write down both commits. Read every
   modified file, `__init__.py` exports included. Check that CI ran; if it did not, say so in
   the verdict and rely on step 2.
2. **Run the gates** in a worktree of the PR: `make lint type conventions test-fast`, plus
   `uv run pytest -m slow` on the tests the PR touches; CI runs the full `make check` (step 1).
   Record ruff, mypy, conventions and the test count. A green lint is the start, not the review.
3. **List the PR's own claims** (description, docstrings, commit bodies). Each is a check.
4. **Read the spec it touches before the code**: `spec/data-001-formats.md`,
   `spec/tracker-001.md`, the scenario's spec or its TOML `[verify]` table.
5. **Domain pass**: is the maths right and the method current? Check each equation against its
   cited source; name any specific gap from current practice. Rerun any results the PR states.
6. **Engineering pass**, reported apart: can a student follow it? Count files per call,
   protocol hops, registries; grep for duplication against `main`.
7. **Tests**: a test for each behaviour the domain pass cares about; flag tests that cannot fail
   or that lock in what the review asks to change.
8. **Measure what you will assert.** Reproduce before calling anything a bug, and time anything
   before calling it slow. Count with `git grep`, quoting the regex.
9. **Write it up** ([layout](#3-layout), [findings and voice](#4-findings-checks-and-voice)), then
   re-check every number, line number and quoted name at the pinned head.
10. **Hand it to the maintainer.** An agent drafts. Nothing reaches GitHub until the maintainer
    has read it; the maintainer posts it.

## 2. What to check

Blocking first:

- **Licence and provenance.** The repo is MIT; unlicensed or copyleft code is read for
  structure and never copied in.
- **Extend, don't fork.** A second pipeline, tracker or CFAR beside `main`'s is the costliest
  pattern; tracking lives in `src/radar_forge/tracking/`.
- **No new lint exemptions.** `per-file-ignores`, `force-exclude` or a `# noqa` in `src/`
  is a departure; the per-line escapes are `# broadcast-exempt:` and `# errstate-exempt:`.

Then:

- **Numerics**: dB/linear and `10·log10` vs `20·log10`; FFT bin centres, `fftshift`, the sign of
  the Doppler axis; angle wrapping; covariance symmetric and positive-definite (Joseph form,
  `solve` not `inv`); float `==`; empty, length-1 and NaN inputs; off-by-one indexing.
- **Lifecycle**: can a tentative track that can no longer reach M-of-N live forever?
- **Reproducibility**: randomness from a caller's `Generator`; same seed, same output.
- **Error paths**: bad shapes and units raise and name the argument; no silent `except`.
- **Unsafe loading**: no `pickle`, `eval` or `allow_pickle=True` on user files.
- **Scale**: think at a scenario's real size; O(n²) loops, copies in loops, `inv` per scan.
- **Design and API**: units in names, no swappable adjacent arguments of one type and unit,
  keyword-only after the leading arrays, a return contract that holds for every input, reuse of
  the library's modules, one reader and one writer per file format (data-001), writers that only
  write.
- **Docs**: a docstring that says something the code does not do costs students the most; read
  ten lines either side before calling it wrong. Every unavoidable loop has a "why" comment.
- **The guide page** ([write.md](write.md)): a module a newcomer cannot follow from its name
  has one, and its docstring is as write.md's
  [where each explanation lives](write.md#2-where-each-explanation-lives) says. The module has
  one function per page step, in the page's order (code.md's
  [code follows the page](code.md#111-the-code-follows-the-page)). Page and docstrings pass
  write.md's [fourteen rules](write.md#4-what-a-reader-stumbles-on), and the page's
  [cold read](check.md#1-the-order-of-work-and-the-checks) found it clear.
- **Tests**: analytic ground truth, NEES/NIS for a filter, clutter and missed detections for a
  tracker, and none of the ways a test passes for the wrong reason (test.md's
  [judging a test](test.md#5-judging-a-test)).

## 3. Layout

A first review: a greeting and a bold **Verdict** line; a summary table with one linked row per
section (R7 checks anchors only in tracked files, so check a draft's by hand), labelled
**blocking** (the merge waits for it), **should-fix** (fix it in this PR; the maintainer may let
it follow), **discuss** (a question, or a claim not yet run) or **nit** (taste); `## N. Title`
sections in the order the author will work; a *habit → what it costs later* table; what is good,
specifically; a re-review checklist; then private notes below a bare `---` line, which is never
posted (`sed '/^---$/q' review.md | sed '$d'` is the posted part). A re-review opens with the
verdict on the checklist and uses `### Topic (#N)` headings that point back.

## 4. Findings, checks and voice

A finding answers, in order: **what is wrong** (what the code *does*, bold, with `path:line`),
**how you know** (the quoted line, the count, the run), **why it matters** (something someone
will see), and **what to do** (a pasteable suggestion). It must make sense with the fix hidden
and read alone. State the conclusion before the trace.

Every checklist ask has a *Do* and a *Check*, ideally a command with today's count, tested both
ways: `git grep -c '<regex>'` finds the problem on `pr-N` and nothing on `origin/main`.

Write for an intern who has not seen the PR, by write.md's
[fourteen rules](write.md#4-what-a-reader-stumbles-on): one point per sentence, a multi-part
point as bullets with bold lead-ins, every term defined where first used. Add the review's own:
the code's own names, British spelling, polite and asking ("Suggest: …"), hedged once and only
when unsure. Pin the commit, and say what was not checked. Name the drafter when an agent did
the work, and never push to the contributor's branch.

## 5. Auditing existing code

An audit checks code against the specified behaviour first (the equation, the bounds, the
documented contract). It then compares the code with the reference implementations named in a
spec or in `README.md`'s related-work table, and last with house style. A reference
implementation is evidence, not the standard: where one disagrees with the code, find out which
is right before changing anything. Each public name gets a conformance verdict and a quality
verdict on ten dimensions, in the audit's order: what it computes, what a caller sees, what a
reader sees, then speed and house style.

- **Q1** Accuracy and radar-physics fidelity: the right thing, to the claimed accuracy.
- **Q2** Agreement with the field: a numeric cross-check against an independent implementation
  where a permissively licensed one exists. Record each one's licence
  ([what to check](#2-what-to-check)).
- **Q3** Naming: what it does, with its unit, in the field's word from
  [the glossary](../docs/user-guide/README.md#notation) (code.md's [naming](code.md#3-naming)):
  the name and signature a practitioner would search for. Where the field's signature breaks a house
  rule (a unit suffix, keyword-only), the house wins and the docstring gives the field's name.
- **Q4** Inputs: order, keyword-only where a swap is silent, sensible defaults, `ArrayLike`.
- **Q5** Outputs: type, shape, units and a contract a caller can rely on.
- **Q6** Clarity: a cold code read finds it clear
  (code.md's [reading line by line](code.md#112-reading-line-by-line)).
- **Q7** Documentation: docstring, shapes, units, references
  (code.md's [docstrings](code.md#4-docstrings)).
- **Q8** Conciseness: nothing that earns nothing.
- **Q9** Speed and vectorisation, measured before claimed
  (code.md's [NumPy practice](code.md#7-numpy-practice)).
- **Q10** House style: the rest of [code.md](code.md), in the shape of `propagation.py`.

A behaviour change comes with a test that fails on the old code; no tolerance is weakened; where
the spec is wrong, the spec is fixed in a `docs(spec)` commit.

## 6. Refactors

A refactor changes how code is put together, not what it computes. In the order of the work:

- **Prove nothing moved**: a pinning test, a count, unchanged scenario outputs; or say what moved.
  Rule 4 of code.md's [code follows the page](code.md#111-the-code-follows-the-page) says how.
- **Delete** code a library or local helper already does, and code nothing calls.
- **Define once** each relation, file format and lookup table; every other form calls it.
- **One function per step** that matters: named, public, testable; split deciding from acting.
- **Arguments that always travel together** become one frozen dataclass.
- **Split modules** along the spec's decisions, not only because a file grew.
- **Rename** until the name says what the thing does, and nothing else: the field's word, from
  [the glossary](../docs/user-guide/README.md#notation).
- **Comments** describe the code as it is now, not the commit that changed it.
- **Break deliberately**: no compatibility shims; `!` and a `BREAKING CHANGE:` footer.
