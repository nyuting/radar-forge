# Coding style

The tools enforce most of the rules, and `make fmt` fixes much of what they catch; this page
gives the judgement calls a tool cannot make, which [review](review.md) checks.

`make check` runs ruff (the `select` list in `pyproject.toml` names each rule family),
`mypy --strict`, [`check_text.py`](check_text.py), [`check_code.py`](check_code.py) and
pytest. Each checker's module docstring is the one list of its R-rules, and each failure prints
the rule, the fix and that docstring. `tests/test_conventions.py` checks that every module
defines `__all__`, `ArrayLike` in and `NDArray` out, and that every doctest runs. When a
judgement call below turns out to be checkable, add it there or to a test rather than writing
more prose.

## 0. The audience rule

The library is read by interns and students learning radar. When clarity and cleverness
conflict, clarity wins. Name the intermediate quantities of a derivation after the symbols in
the cited reference, so a reader holding the textbook can follow along.

## 1. Language and configuration

Python ≥ 3.11 and all configuration in `pyproject.toml` (R1); start each module with
`from __future__ import annotations`.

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
_samples`, the rates `_mps2 _hzps _radps`, and the scaled forms in `UNIT_SUFFIXES`. Counts are
`n_`-prefixed. To add a constant, give it `Final`, a docstring with its source, an `__all__` entry,
and add its near-miss approximations to `CONSTANT_LITERALS`.

## 3. Naming

- Counts are `n_pulses`, `n_samples`, `n_targets`, and shape annotations use the same names.
- `_index` is a position in an ordered sequence (`range_index`; several are `_indices`);
  `_id` is a key that survives reordering. Never index an array with an id. Never write
  `_idx` or `i_`: a name is spelt out, and one spelling can be searched.
- Single letters only where they are the cited reference's symbol, inside a function whose
  docstring maps them, never as a public parameter. Where a quantity has a word and a symbol,
  the name is the word (`threshold_factor`, not `alpha`) and the docstring gives the symbol once.
- Verb-first names for actions (`estimate_`, `export_`), noun names for returned quantities
  (`received_power_w`). A verb keeps one meaning across the package.
- Name a thing for what it does or holds, not who it is for (`visualisation`, not `teaching`).
- Names that go together match across modules (`propagation.bistatic_range_from_delay_m`,
  `signal.bistatic_range_from_beat_frequency_m`).
- Where two names look alike, say how they differ before using either. Example: `Tracker` is
  the tracking algorithm; `ScenarioTracker` is not a second tracker, but builds a `Tracker` or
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

One word per concept, in names, docstrings, comments and pages. The glossary under [Notation in
the user guide's README](../docs/user-guide/README.md#notation) defines each and gives the word
other libraries use; a name follows it. Example: a scan is `n_scans` and `scan_period_s`; a burst is
`n_pulses_per_burst`.

## 4. Docstrings

Lean NumPy style: one summary line; a citation with equation number; Parameters and Returns only
where a unit, shape or convention is not already in the name; no Raises or Examples unless the
example is the test. Doctests that are present run (`tests/test_conventions.py`).

- **Cite the source, once.** The module's `References` lists each work once, without sections,
  e.g. Richards, *Fundamentals of Radar Signal Processing*, 2nd ed. The function that defines a
  relation cites its section or equation, and the section's subject where the sentence does not
  give it (Richards [1]_, §2.2.1, the range equation); a function that only calls another cites
  nothing. One tag style, `[1]_`, and one symbol per quantity: the notation
  table's.
- **A docstring says only what stays true until its code changes**: no scenario's number,
  list of callers or state of the docs ("on no page yet"). A tolerance is named by its
  constant.
- **An edge case gets one short line**; the concept goes on the page. A consequence another
  function owns is a `:func:` reference to it, not a cut.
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
be seen, cite the level you can see or remove the citation, and list each coarsened or removed
citation for the owner, who may hold the source. Every `References` entry is cited
in the text. The commit message records each correction with its evidence.

## 5. Typing

Accept `ArrayLike`, return `NDArray[np.float64]` (or `complex128`), never `NDArray[Any]`. A
`# type: ignore` names its error code and says why. Optional heavy backends are imported under
`TYPE_CHECKING` or inside the function that needs them.

## 6. Public API

The public API is what a package's `__init__.py` re-exports in `__all__`. Private helpers and wholly
internal modules get a leading `_`. Keep `__init__.py` import-light: an optional backend is imported
inside the function and raises `ImportError` naming the extra to install.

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
- **Which layer guards.** A function that takes a setting (a bandwidth, a period, a count)
  refuses a bad one by the caller's argument name; shared checks are in
  `radar_forge._validation`. The one exception is `propagation`'s relations
  (`received_power_w`, `doppler_shift_hz`): they check nothing, as its module docstring says,
  and their callers guard.
- **A reading may be absent.** A measured value (a beat, a folded range, a detection's rate)
  may be NaN, which means absent and stays NaN; an infinite reading is refused. A setting is
  never NaN.
- **A count is an integer** (`2.5`, NaN or a bool is a `TypeError`), and **an `rng` is a
  `numpy.random.Generator`** (a seed is a `TypeError`). A generator may take `rng=None` for
  no noise, and says so.
- The message says what is wrong and what is expected.
- **A guard states the accepted range**, `if not (abs(x) <= 90.0)`, so NaN fails it
  (`abs(nan) > 90` is false). Guards run before any warning.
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

## 10. Comments

Comment the **why**, never the what. Mark a deliberate deviation from the reference, or an
approximation, so the next reader can tell it from a bug. A `# noqa` is a last resort and names
its rule and reason on the same line.

## 11. Reading the code

The maths is hard enough; the code around it should not add to it. A reader with the page
open finds each step's function by name (11.1), and each line reads on its own (11.2).

### 11.1 The page finds the code

The page names each function; the code never names the page's parts. A page can then be
reordered or retitled and no docstring goes stale.

1. **One function per step, named in the page's words**; its body shows the page's sub-steps
   as named lines, in the page's order. Example: a step titled "Gate and score" gets
   `gate_and_score`, not `_score`. Where the page's word and the code's differ, rename
   whichever is worse until they match. The field's word wins (write.md's
   [rule 1](write.md#4-what-a-reader-stumbles-on)). A public name is not renamed: list it as a
   proposal for the owner ([rulings](#113-rulings-from-code-rewrites)).
2. **Related functions sit together**: a relation beside its inverse, the two FFTs, a
   class's quantities. Within a group, the page's order, unless the code reads better in
   another (`fold_into_period` before `fold_range_rate_mps`, which is defined against it). The
   writer [confirms that order with a fresh agent](check.md#1-the-order-of-work-and-the-checks).
   A reader finds a step by its function's name, not by its place in the file.
3. **A module points at its page once**: its docstring holds a summary line, the page's path
   and the references, and at most three lines on what its functions share that no one
   docstring can hold. No other mention of the page (a step title, a section name, a page
   number) in a docstring or comment, and no section comments: the names group the code. A
   module with no page says what it models in place of the path, and waits on `check_code.py`'s
   `NO_PAGE` table (R13) with the page planned for it.
4. **A name means one thing within a module.** Example: before one rewrite, `held` was a mask in
   one function, a key in the next and a list in a third; a reader took them for one thing.
5. **A rewrite proves that nothing moved** (review.md's [refactors](review.md#6-refactors)).
   Before the first edit, save the public names and signatures, each stage's products for one
   scenario per waveform the module serves, and old against new on seeded inputs that reach
   every branch. After the last, compare them byte for byte, with the random state and every
   warning and error text; prove a removed private through its caller. Report zero
   differences, or each one explained.

### 11.2 Reading line by line

- **Name what the reference names.** A line that needs a comment to say what it computes
  needs a name instead. An intermediate the reference names gets that name
  ([the audience rule](#0-the-audience-rule)); a formula it writes on one line stays one
  expression: a name for each term adds lines, not meaning. Fancy indexing goes one level deep:
  `leaf_old[covered[gated_rows]]` becomes `gated_leaves = covered[gated_rows]`, then
  `gated_clusters = leaf_old[gated_leaves]`.
- **A private helper earns its place** (a step's function is not a helper): two call sites, or
  a body its caller cannot hold on a screen (an index trick whose name says the result counts);
  a few lines called once go back inline, but a block of guards called once stays a helper
  when its caller already holds two other jobs. Its body may take two reads, the price of
  broadcasting; its caller takes one. It never writes again a relation a public function
  holds: call the function (a call with another argument is a call, not a rewrite).
- **One relation, one guard, one list, written once**, in the public function that owns it;
  the others call it; a second form kept so that nothing moves says so in a comment. Example:
  the baseline as `np.linalg.norm` in one method and `sqrt(sum)` in another differs in the last
  bits. A list kept by hand that must follow a dataclass's fields is derived from them or
  pinned by a test: one such list left out the jerk, so a path with only a jerk got no carrier
  motion.
- **A comment does not rescue an index trick** (a `lexsort` with a `cumsum`, a split that relies
  on memory order): name the intermediate, or call a helper whose name says the result. A
  vectorised line that a cold reader explains wrongly ("what does this line compute, and what
  shape?") gets a worked example of three to five elements, run as a doctest or a page block.
- **Spell names out.** `old`, `mine`, `holds` and `o` say nothing; a single letter is a cited
  symbol ([naming](#3-naming)).
- **A function fits on a screen**: about 40 statements, counted nested and not by lines, and 6
  required parameters (options with defaults and a protocol's signature do not count).
  Parameters that travel together become one frozen dataclass, which may cache a derived
  array with `functools.cached_property`.
- **Split deciding from acting, and read top-down**: the public function, then its helpers in
  the order it calls them. A data class comes before the first function whose signature names
  it, so a reader meets the type before its use; a private constant with one user sits above
  that user. Split by job, not by a line cap: a cap in one brief left a function with six jobs.
- **Don't pack values into keys or orders.** Two indices packed into one integer
  (`leaf * span + code`) hide both; use a tuple or a small dataclass. A later step that needs an
  order sorts by a named key; it never relies on the size of a label or the order of a dict.

### 11.3 Rulings from code rewrites

- **A page's steps spread over several modules**: the page names the module beside each step.
- **Two functions that want the page's word**: the one that does the page's step keeps it; the
  other is named for what it does ([rule 4](#111-the-page-finds-the-code)).
- **A branch of one expression** (cell-averaging against ordered-statistic CFAR) counts as
  named when a comment names and cites it.
- **A module that grew**: `check_code.py --measure` counts where the lines went (code,
  docstrings, comments, blank lines, helpers called once). New coverage and names spelt out
  stay; repeats, banners and helpers of a few lines called once go. Example: `dsp.py` grew
  from 637 to 702 lines with banners and three new such helpers, then fell below 637.
- **A test that calls a private function by position** follows the code: a private signature
  is not a contract. A return value only tests read stays, and its docstring says so.
- **A rename** starts from a table: old name, new name, the field's name with its source, where
  it applies, and what to leave alone. It ends with a search of the code, the pages and the
  specs for each old name, and for a changed rule's old wording. A submodule is public, so
  [not renamed by a writer](#111-the-page-finds-the-code), when code outside the package or a
  spec names it.
- **A rewrite that finds the page wrong** fixes the page in the same change.
