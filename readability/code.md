# Coding style

The tools enforce most of the rules, and `make fmt` fixes much of what they catch. This page
says where the enforced rules are listed, then gives the judgement calls a tool cannot make,
which [review](review.md) checks.

## What the tools enforce

`make check` runs ruff (the `select` list in `pyproject.toml` names each rule family),
`mypy --strict`, [`check_text.py`](check_text.py), [`check_code.py`](check_code.py) and
pytest. Each checker's module docstring is the one list of its R-rules, and each failure prints
the rule, the fix and that docstring. `tests/test_conventions.py` checks `__all__`, `ArrayLike`
in and `NDArray` out, and that every doctest runs. When a judgement call below turns out to be
checkable, add it there or to a test rather than writing more prose.

## 0. The audience rule

The library is read by interns and students learning radar. When clarity and cleverness
conflict, clarity wins. Name the intermediate quantities of a derivation after the symbols in
the cited reference, so a reader holding the textbook can follow along.

## 1. Language and configuration

Python ≥ 3.11, all configuration in `pyproject.toml` (R1). ruff's `UP` rules enforce `X | None`
and builtin generics; start each module with `from __future__ import annotations`.

## 2. Units

R5 checks parameter names. The rest is judgement:

1. **Linear internally, decibels only at the API boundary**, and the converted name says `_db*`.
   Convert with `radar_forge.units`: `power_to_db` and `db_to_power` for a power,
   `amplitude_to_db` and `db_to_amplitude` for an amplitude; never an inline `10 ** (x / 10)`.
2. **Radians internally.** A constructor may take `_deg` for convenience and converts on its
   first line.
3. **Locals follow the same rule.** R5 checks only parameters; review checks the rest.
4. **The docstring states the unit**, including linear or dB, as `received_power_w` does.

Suffixes: `_m _m2 _s _hz _rad _deg _w _dbm _dbw _db _dbi _dbsm _mps _k _linear _norm _bins
_samples`, the rates `_mps2 _hzps _radps`, and the scaled forms in `UNIT_SUFFIXES`. Counts are `n_`-prefixed. To add a constant, give it
`Final`, a docstring with its source, an `__all__` entry, and add its near-miss approximations
to `CONSTANT_LITERALS`.

## 3. Naming

- Counts are `n_pulses`, `n_samples`, `n_targets`, and shape annotations use the same names.
- `_index` is a position in an ordered sequence; `_id` is a key that survives reordering.
  Never index an array with an id. Never write `_idx`.
- Single letters only where they are the cited reference's symbol, inside a function whose
  docstring maps them, never as a public parameter. Where a quantity has a word and a symbol,
  the name is the word (`threshold_factor`, not `alpha`) and the docstring gives the symbol once.
- Verb-first names for actions (`estimate_`, `export_`), noun names for returned quantities
  (`received_power_w`). A verb keeps one meaning across the package.
- Name a thing for what it does or holds, not who it is for (`visualisation`, not `teaching`).
- Names that go together match across modules (`propagation.bistatic_range_from_delay_m`,
  `signal.bistatic_range_from_beat_frequency_m`).
- Where two names look alike, say how they differ before using either. Example: `Tracker` is
  the tracking algorithm; `ScanTracker` is not a second tracker, but builds a `Tracker` or
  `PmbmTracker` from a scenario's `[tracking]` table and passes it each scan.
- Prefer the field's current name: the one recent papers and the leading libraries (Stone
  Soup, SciPy, NumPy) use. The glossary records it with its source. A coined or older name
  loses, unless renaming it would break a released API ([spelling](#32-spelling)).
- Never reuse a term the field or the repo already owns: `noise_power_w` is thermal noise, so
  CFAR's estimate is a noise *estimate* (`noise_estimate_w`).
- Never shadow a parameter, builtin or module with a local or loop variable.

### 3.1 Data layout and array names

The cube is `(n_pulses, n_samples)`: slow time on axis 0 (becomes Doppler), fast time on axis 1
(becomes range); extra channels go last. A *pulse* is one slow-time sample on both paths, one
chirp of an FMCW burst included. An array that crosses a function boundary is named for its
domains, fast axis first: `data_ftst` (raw baseband), `data_rfst` (after range compression),
`data_rv` (the range-Doppler map). `img` and `img_db` are for display only; never feed one back
into a detector. Files on disk use the layout in [data-001](../spec/data-001-formats.md).

### 3.2 Spelling

British spelling (`normalise`, `behaviour`, `visualisation`, `licence` as a noun) in names,
docs, comments and commits, except a name that mirrors an outside API (matplotlib's `color=`),
a quotation, or a released name that renaming would break. Say why in a comment if not obvious.

### 3.3 Circular axes

Doppler is always a circle; range is one when returns come from beyond one repetition interval;
so is azimuth. The whole width before a value folds is its *period*, `*_period_*` in a name
(prose may say span). Declare it once where the axis is made (`Coordinate.period`,
`RangeDopplerProduct.range_period_m`) and apply it where values are consumed (`wrap`,
`CoordinateLayout.residual`). Never pad, roll or `np.interp` across the edge. Convert an index to a
value with the axis's own formula, so a fractional index wraps. Keep a fold half-open (`x % p` can
round to `p`). Average angles about a nearby reference, not as unit vectors. Unwrap a history
before fitting a slope to it.

### 3.4 Words

One word per concept, in names, docstrings, comments and pages. The glossary under Notation in
[the user guide's README](../docs/user-guide/README.md#notation) defines each and gives the word
other libraries use; a name follows it. Example: a scan is `n_scans` and `scan_period_s`; a burst is
`n_pulses_per_burst`.

## 4. Docstrings

Lean NumPy style: one summary line; a citation with equation number; Parameters and Returns only
where a unit, shape or convention is not already in the name; no Raises or Examples unless the
example is the test. Doctests that are present run (`tests/test_conventions.py`).

- **Cite the source.** Physics or DSP carries a `References` entry naming the section or
  equation, e.g. Richards, *Fundamentals of Radar Signal Processing*, 2nd ed., §2.2.1.
- **Write out array shapes** with the `n_` names, where a shape is documented.
- **LaTeX goes in a raw string**, `r"""…"""`. Never write source through a string that reads
  escapes (Python in a shell heredoc): `\alpha` lands as BEL (R9 catches it).
- **Markdown maths is read on GitHub**, which refuses some macros and shows an error in place of
  the equation. Write `\mathrm{atan2}`, not `\operatorname{atan2}`
  (`tests/test_conventions.py` checks every tracked page).

### 4.1 Checking a citation

A citation passes only if the record matches the publisher's (authors, title, venue, pages,
year), the cited section or equation number can be seen in the source or its table of contents,
and that section's subject supports the sentence. Evidence is the source, its scanned contents,
or the publisher or Crossref record; memory and search summaries are not. If the number cannot
be seen, cite the level you can see or remove the citation. Every `References` entry is cited
in the text. The commit message records each correction with its evidence.

## 5. Typing

Accept `ArrayLike`, return `NDArray[np.float64]` (or `complex128`), never `NDArray[Any]`. A
`# type: ignore` names its error code and says why. Optional heavy backends are imported under
`TYPE_CHECKING` or inside the function that needs them.

## 6. Public API

The public API is what a package's `__init__.py` re-exports in `__all__`; every module also
defines `__all__` (`tests/test_conventions.py`). Private helpers and wholly internal modules get a
leading `_`. Keep `__init__.py` import-light: an optional backend is imported inside the function
and raises `ImportError` naming the extra to install.

## 7. NumPy practice

- **Vectorise the maths, loop the bookkeeping.** Arrays of samples, cells, channels and
  particles stay vectorised. Bookkeeping over a few objects (hypothesis trees, clusters,
  records) is a plain `for` loop over named objects, if it runs no more than 10 % slower: not a
  grouping written as index arithmetic (`np.unique(..., return_inverse=True)` into
  `searchsorted` into `connected_components`) that a dict of lists says plainly. Any other loop
  that must stay (a sequential filter) carries a comment saying why.
- **Broadcast** so scalar arguments also accept arrays with no extra code (R6 for `np.tile` and
  `np.repeat`).
- Pass `dtype=np.float64`/`np.complex128` explicitly at construction; use `np.asarray` on input.
- Randomness takes an `rng: np.random.Generator` or a `seed` from the caller.
- **A floating-point warning is a finding.** If the NaN or inf is the documented answer, mask it
  explicitly or scope the narrowest `np.errstate` category to one expression with
  `# errstate-exempt: <reason>` (R12), and test that it appears. If rearranging the maths avoids
  it, do that. If it means bad input, raise `ValueError` at the boundary. Never `np.seterr` or a
  `warnings` filter in `src/`.

## 8. Errors

- **Guards first.** Validation is one block of `if …: msg = "…"; raise ValueError(msg)` at the
  top; the maths follows uninterrupted, so code that mixes the two is harder to read.
- The message says what is wrong and what is expected.
- `ValueError` for bad values, `TypeError` for bad types, `ImportError` for a missing extra.
  Never a bare `Exception`, never a silent clamp.
- **Never drop data silently.** Dispatch on a kind through a dict; an unknown key raises.
- **Raise your own error at a module boundary**, chained with `from`.
- **An error leaves the state as it was**: a method that changes several objects finishes or
  restores them all before re-raising (`Tracker.process` does).
- `warnings.warn(…, stacklevel=2)` for a recoverable condition the user should know about.

## 9. Imports and modules

Absolute imports only. One coherent concept per module; R10 warns at 500 lines and fails at 800.
Several modules split out of one may become a subpackage named for the stage, as `tracking/`
is. Another module never imports a private name: if two modules need it, it loses its
underscore or moves to where both read it as a public name of the subpackage.

The module docstring (ruff D100) says what the module models and cites its reference.

## 10. Comments

Comment the **why**, never the what. Mark a deliberate deviation from the reference, or an
approximation, so the next reader can tell it from a bug. A `# noqa` is a last resort and names
its rule and reason on the same line; review treats a new one in `src/` as a departure
(review.md's [what to check](review.md#2-what-to-check)).

## 11. Reading the code

The maths is hard enough; the code around it should not add to it. A module follows its guide
page step by step (11.1), and each line reads on its own (11.2).

### 11.1 The code follows the page

A reader with the page open finds each step in the module without searching. Four rules:

1. **One function per step, in the page's order, named with the step's title.** Example: a step
   titled "Gate and score" gets `gate_and_score`, not `_score`. Where the page's word and the
   code's differ, rename whichever is worse until they match. The field's word wins
   (write.md's [rule 1](write.md#4-what-a-reader-stumbles-on)). A public name is not renamed:
   list it as a proposal for the owner ([rulings](#113-rulings-from-code-rewrites)).
2. **A step's function shows the page's sub-steps.** If the page says pruning makes five cuts,
   the prune function reads as five named lines or helper calls, in that order.
3. **A name means one thing within a module.** Example: before one rewrite, `held` was a mask in
   one function, a key in the next and a list in a third; a reader took them for one thing.
4. **A rewrite proves that nothing moved** (review.md's [refactors](review.md#6-refactors)).
   Before the first edit, save the scenarios' outputs and the public names and signatures. After
   the last, compare them byte for byte, with the random state and every warning and error text,
   and report the differences: zero, or each one explained. Scenarios reach one configuration of
   each stage, so the writer also runs old against new on inputs they do not.

Passing the limits of [reading line by line](#112-reading-line-by-line) is not enough: a module
can pass them and still be out of step order. The [rulings](#113-rulings-from-code-rewrites)
settle cases these four rules do not.

### 11.2 Reading line by line

What each part is for goes on the module's guide page ([write.md](write.md)); these rules
make each line read.

- **One quantity per line, named for what it is.** A line that needs a comment to say what it
  computes needs a name instead. Fancy indexing goes one level deep:
  `leaf_old[covered[gated_rows]]` becomes `gated_leaves = covered[gated_rows]`, then
  `gated_clusters = leaf_old[gated_leaves]`.
- **A comment does not rescue an index trick** (a `lexsort` with a `cumsum`, a split that relies
  on memory order): name the intermediate, or put the trick in a helper whose name says the
  result. The helper's body may still take two reads, the price of broadcasting
  ([NumPy practice](#7-numpy-practice)); its caller takes one. A vectorised line that a cold reader
  explains wrongly ("what does this line compute, and what shape?") gets a worked example of three
  to five elements, run as a doctest or a page block; an easy one gets none.
- **Spell names out.** `old`, `mine`, `holds` and `o` say nothing; a single letter is a cited
  symbol ([naming](#3-naming)).
- **A function fits on a screen**: about 40 statements and 6 parameters. Count every statement in
  the body, nested ones too, and not lines, so a long constructor call counts once; a signature that
  a protocol fixes does not count against the limit. Parameters that travel together become one
  frozen dataclass (review.md's [refactors](review.md#6-refactors)), which may cache a derived
  array with `functools.cached_property`.
- **Split deciding from acting, and read top-down**: the public function, then its helpers in
  the order it calls them. A data class comes before the first function whose signature names
  it, so a reader meets the type before its use. When a function must shrink, split it where
  deciding ends and acting begins.
- **A docstring is a summary line and a citation** ([docstrings](#4-docstrings)). An edge case gets
  one short line; the concept goes on the page. arlpy's `bf.steering_plane_wave` shows the shape:
  one operation, each argument's physical meaning, nothing else.
- **Don't pack values into keys or orders.** Two indices packed into one integer
  (`leaf * span + code`) hide both; use a tuple or a small dataclass. A later step that needs an
  order sorts by a named key; it never relies on the size of a label or the order of a dict.

### 11.3 Rulings from code rewrites

Questions that agents asked while rewriting a module, with the rulings. New rulings go here.

- **A helper called by step 2 that belongs to step 3** sits with step 3, so each step's code
  sits together. Example: step 2's engine calls the CFAR threshold factor, which sits beside
  the threshold step.
- **Argument checks shared by several steps** go in one block at the end of the file, so the
  steps read in the page's order.
- **A page's steps spread over three modules**: each module's docstring lists its steps, one
  line each with the function, and the page names the module beside each step.
- **Two functions that want the page's word**: the one that does the page's step keeps it; the
  other is named for what it does ([rule 3](#111-the-code-follows-the-page)).
- **Split by job, not by a line cap.** One job per function, up to the 800 lines where
  `check_code.py` fails a module (R10). A cap of 700 in one brief stopped a function with six
  jobs from being split.
- **A sub-step is a helper** when it is more than about three lines. A branch of one expression
  (cell-averaging against ordered-statistic CFAR) counts as named when a comment names and
  cites it.
- **A module that grew**: count where the lines went (functions, comments, docstrings, blank
  lines). New coverage and one function per step stay; repeats go. Example: `signal.py` grew
  from 644 to 799 lines from 16 new functions; its docstrings did not grow.
- **A comment quotes a step's title** ("Gate and score"), never its number, which renumbering
  breaks.
- **A test that calls a private function by position** follows the code: a private signature
  is not a contract. A return value only tests read stays, and its docstring says so.
- **A rename** starts from a table: old name, new name, the field's name with its source, where
  it applies, and what to leave alone. The field's current word wins ([naming](#3-naming)). It
  ends with a search of the code, the pages and the specs for each old name, and for a changed
  rule's old wording. A writer proposes a public rename and the owner decides; a submodule is
  public when code outside the package or a spec names it.
- **A rewrite that finds the page wrong** fixes the page in the same change.
