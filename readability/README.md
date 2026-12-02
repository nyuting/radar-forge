# readability

Everything that keeps this repo readable for people: the aims, the rules for text and code,
the checks, and the skills that point here. The work runs in order: the page or spec first; a
checker and a cold reader test it until only taste is left; the code follows the page and is
tested the same way; the owner, who maintains the repo, reads (a new page before its code is
written); then review.
[Checking.md's order of work](check.md#1-the-order-of-work-and-the-checks) gives each step
and who does it. Read this page, then the one file below for the job in front of you.

## The aims

Reading is effortless and pleasant, it leaves a clear mental model, and every statement is true.
There is no more to read than the reader needs, so more time goes to learning, research
and review.

For text:

- **Short**: accurate, simple and concise.
- **One word per concept** ([rule 1](write.md#4-what-a-reader-stumbles-on)), in
  **a direct voice** ([rule 12](write.md#4-what-a-reader-stumbles-on)).
- **Each kind of explanation in one place**: concept, tutorial and how-to in a page's own
  sections, reference in docstrings, what will be built in a spec (write.md's
  [where each explanation lives](write.md#2-where-each-explanation-lives)).
- **The takeaway first**, the detail after; the headings alone tell the story (write.md's
  [first read](write.md#3-the-first-read), [rule 13](write.md#4-what-a-reader-stumbles-on)).
- **Each step follows from the last**, with why beside how (write.md's
  [first read](write.md#3-the-first-read),
  [rules 5 and 8](write.md#4-what-a-reader-stumbles-on)).
- **An example shows its output** ([rule 14](write.md#4-what-a-reader-stumbles-on)).

For code:

- **Short and simple**: no line that no core idea needs, a function on one screen (code.md's
  [reading line by line](code.md#112-reading-line-by-line), check.md's
  [trim](check.md#1-the-order-of-work-and-the-checks)).
- **The maths reads off the code**: one function per page step, in the page's words
  (code.md's [reading the code](code.md#11-reading-the-code)).
- **Names say the domain and the unit** (code.md's [units](code.md#2-units) and
  [naming](code.md#3-naming)).
- **Tests check against a known or analytic answer** (test.md's
  [what a test checks against](test.md#2-what-a-test-checks-against)).

A spec is text, and the text aims hold for it.

## Which file does what

| File | Read it when you are |
| :-- | :-- |
| `README.md` | new here |
| [`write.md`](write.md) | writing or revising a guide page or a spec (`/readability-write`) |
| [`code.md`](code.md) | writing code; [§11.1](code.md#111-the-code-follows-the-page) makes a module follow its page |
| [`check.md`](check.md) | checking a text or code, or running a cold read (`/readability-check`) |
| [`test.md`](test.md) | writing tests |
| [`review.md`](review.md) | reviewing a PR, auditing or refactoring code (`/readability-review`) |
| [`commit.md`](commit.md) | committing or opening a PR |
| [`check_text.py`](check_text.py) | fixing an R7 or R9 failure; its docstring lists those rules |
| [`check_code.py`](check_code.py) | fixing an R1, R2, R4-R6, R8 or R10-R12 failure; its docstring lists those rules |

## What belongs to radar-forge

Some of radar-forge's own rules, not part of the general method:

- **In [`check_code.py`](check_code.py):** R4 (physical constants live in `constants.py`), R5 (unit
  suffixes), R11 (the hot path) and R12 (`np.errstate`).
- **In `code.md`:** [units](code.md#2-units).
- **In `test.md`:** [radar-domain checks](test.md#6-radar-domain-checks).
