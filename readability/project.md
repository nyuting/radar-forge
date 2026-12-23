# Readability: this repo's part

The [readability plugin](https://github.com/nyuting/readability)'s rules hold in any repo; this
file says what they leave to radar-forge, and wins where the two differ. Its own rules are long,
so they sit beside it, in [own-rules.md](own-rules.md).

## The plugin's rules

The one place this repo links to the plugin's rule files; every other file links here, so a
moved rule breaks one line that the text checker's relative links lead to.

- [README.md](https://github.com/nyuting/readability/blob/main/rules/README.md): the aims and
  which rule file holds what.
- [write.md](https://github.com/nyuting/readability/blob/main/rules/write.md) and
  [check.md](https://github.com/nyuting/readability/blob/main/rules/check.md): writing a page,
  spec or plan, and the write-check cycle.
- [code.md](https://github.com/nyuting/readability/blob/main/rules/code.md) and
  [python.md](https://github.com/nyuting/readability/blob/main/rules/python.md): code in any
  language, then Python's docstrings, annotations, `__all__` and errors.
- [test.md](https://github.com/nyuting/readability/blob/main/rules/test.md): tests.
- [review.md](https://github.com/nyuting/readability/blob/main/rules/review.md): reviewing a
  pull request.
- [commit.md](https://github.com/nyuting/readability/blob/main/rules/commit.md): commit
  messages.

## The project

radar-forge, a radar workbench for research and education: the field's established best
methods with correct, cited maths, in plain code that shows its intermediate quantities.

## The reader

Practitioners, interns and students. They know Python, NumPy, the glossary and what the earlier
guide pages teach; they have not met the guide page's subfield.

## The owner

The maintainer, who reads a new module's guide page before its code is written, and every text
after the judge.

## Where each explanation lives

| Kind | Here |
| :-- | :-- |
| Concept and tutorial | `docs/user-guide/NN-topic.md`, with the sections "What this stage does", "Quantities and equations", "How it works, step by step", "Try it", "Try it in a scenario", "Things that look like bugs and aren't", "Limits" and "References": fixed names, so the plugin's "headings tell the story" applies to the headings inside them. A new page adds its row to `docs/user-guide/README.md`'s page list and chain list, its link to `docs/README.md`, and its module's pointer in `CLAUDE.md`'s maths table. [Page 6](../docs/user-guide/06-tracking.md) shows the voice |
| Guide page examples | `tests/test_conventions.py` runs each page's examples and compares their output |
| Reference | Docstrings, lean NumPy style |
| Spec | `spec/`, until the pull request that builds it deletes it |

## The glossary

The [Notation section](../docs/user-guide/README.md#notation) of the user guide's README.

## Related work

Each guide page's "References", and the "Related work & references" section of the
[README](../README.md) (Stone Soup and FilterPy for tracking).

## The gates

| Gate | Command |
| :-- | :-- |
| Fast | The pre-push hook: `make lint type conventions test-fast`, then `uv run pytest -m slow` on the tests a change touches |
| Full | `make check`, which CI runs |

## Its own rules

[own-rules.md](own-rules.md): units, data layout, spelling, circular axes, errors, docstrings,
where tests live, and what each radar stage's tests check. `src/radar_forge/dsp.py` is the
exemplar module: copy its shape.

## Commit scopes

The package's modules (`dsp`, `tracking`, `pipeline`, `figures`), and `deps`, `hooks`,
`readability`.

## Lessons

None yet.
