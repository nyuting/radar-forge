# Writing: guides and specs

When a guide page, its spec and its code each explain a method in their own way, a newcomer
guesses and a reviewer digs for context. A rewrite then breaks an assumption nobody wrote down.

The fix: write each explanation once, for one reader, in one place, and make the code follow
it. You write first; a checker and a cold reader test what you wrote, and you fix what they find
until only taste is left; the owner, who maintains the repo, reads last. A bug you find on the
way is reported and fixed.
[Checking.md's order of work](check.md#1-the-order-of-work-and-the-checks) gives each step.

This page holds the writing, [code.md](code.md) the code, and [check.md](check.md) the
checks and the reference. Read this opening and [the reader](#1-the-reader), then the part for
your job:

1. **Writing.** [The reader](#1-the-reader),
   [one place per explanation](#2-where-each-explanation-lives),
   [a first read before the symbols](#3-the-first-read),
   [fourteen rules for every paragraph](#4-what-a-reader-stumbles-on). *A page uses all four; a
   spec, the last two.*
2. **Code.** One function per step, named with the page's words, and lines that read on their
   own (code.md's [reading the code](code.md#11-reading-the-code)).
3. **Checks.** *Checking work: [the fourteen rules](#4-what-a-reader-stumbles-on), then
   check.md's [order of work](check.md#1-the-order-of-work-and-the-checks). A cold read:
   [the reader](#1-the-reader), then [check.md](check.md) up to its rulings.*
4. **Reference.** [Example questions](check.md#2-example-questions),
   [the cold-read prompt](check.md#3-the-cold-read-prompt),
   [rulings on past cases](check.md#4-rulings-from-code-rewrites), in check.md.

A brief for this work says "follow `readability/write.md` and `check.md`" and adds the
task's own facts.

## 1. The reader

Writers, checkers and cold readers all work for the same reader:

- They know Python, NumPy and what the earlier pages of the guide teach (for a tracking page,
  the Kalman filter of [page 6](../docs/user-guide/06-tracking.md)). They have not met this
  subfield.
- They have the text and nothing else: not the code, another page, or the talk that produced it.
- They read the first screen, then decide whether to go on.

A spec has a second reader: whoever builds it later. They need every number, contract, decision
and acceptance criterion. Making a spec readable changes how these are told and drops none.

A [cold reader](check.md#1-the-order-of-work-and-the-checks) tests a text on this reader and
tags each answer by how far it had to go for it. The last column is for a cold read of code:

| Tag | The answer was | For code |
| :-- | :-- | :-- |
| STATED | said at one place | said by a name or a docstring at the place the question points to |
| PIECED | combined from lines far apart, or inferred | followed across lines or functions |
| ELSEWHERE | not in this text, but the text says where | only on the page, not in the code |
| MISSING | not in what the reader was given | not in the page or the code |

A PIECED, ELSEWHERE or MISSING answer is a *gap*.

## 2. Where each explanation lives

| Kind | It answers | Where it lives |
| :-- | :-- | :-- |
| Concept | What is it, and why is each step needed? | A page's "What this stage does" and "How it works, step by step" |
| Tutorial | Show me, with numbers I can rerun | A page's "Try it" blocks, run by `tests/test_conventions.py` |
| How-to | How do I do this in a scenario? | A page's "Try it in a scenario" and "Choosing …" sections |
| Reference | What does this function take and return? | [Docstrings](code.md#4-docstrings) |
| Spec | What will be built, in what order, and how will we know it works? | `spec/`, until the PR that builds it deletes it |

A docstring does not teach the concept, and a page does not list every parameter. A module's
docstring holds its summary line, the path of its page and its references.

Each rule has one home: write.md and check.md (explaining), code.md (names, lines),
review.md (review). CLAUDE.md and the skills only point. What happened (counts, "so far")
goes in the PR; a past case stays only as a rule's example.

## 3. The first read

A page and a spec open the same way:

1. **What it is about**, in one sentence, in the reader's terms: what they want, or what goes
   wrong. The module path comes after. Example: page 6 opens "`radar_forge.tracking` turns
   plots, scan after scan, into tracks", naming the code before the reader knows what a track
   is for.
2. **The problem**, in two sentences: what goes wrong without the method.
3. **The idea**, in two sentences.
4. **One small example with real numbers.** Where terms depend on each other, draw it and name
   the parts on the drawing. Example: tree, branch, leaf and node, each defined in a line, still
   lost the reader; one drawn tree with its parts named did not.
5. **The whole method in a few plain lines**, as a block diagram where parts hand work to each
   other.
6. **Where to go next.**

Symbols, tables of quantities and code names come after it. One relation, said in words first,
may close the method's lines; a second waits. A reader who stops after any section has a whole
picture at that depth. The headings alone tell the story, in the order of the work or the method.

**A page** then has its reference layer, for a reader with the code open:

- the quantities and equations;
- each step, with the function that does it;
- why each data structure has its shape: in a clause, the simpler choice it was picked over;
- the knobs: "raise it and …; lower it and …".

Each fact appears at most once in each layer ([rule 11](#4-what-a-reader-stumbles-on)). A long
reference layer may be a page of its own, read with the module open.
[The guide's README](../docs/user-guide/README.md) lists the sections and their order;
[page 6](../docs/user-guide/06-tracking.md) shows the voice.

**A spec** opens with "Read this first", above status and dependencies: about 18 lines (25 for
a spec built in two PRs or with five runs), moved up from the sections below, not written
twice. The drawing and the block diagram stay in their sections, and the spec's table of
sections serves as "where next". After items 1 to 3, the opening states, not points to:

- the runs, each introduced by what it shows, then its label and number;
- *baseline* and *current* in plain words: each run compares, on one data set, a textbook
  shortcut expected to miss by an amount the spec gives with the method this spec builds;
- two or three headline acceptance numbers, each with what it means and what it is measured
  against;
- what gets built, in build order;
- its edges (an empty scan, a broken file) in one line headed "Edges:", each with the section
  that decides it, or marked open for the owner. Readers tag an edge the opening omits MISSING.

The opening's reader has not read the spec's §1, so each core term gets its line here
([rule 2](#4-what-a-reader-stumbles-on)): what "leakage" is, what a "tap" is. A spec built in two
PRs says so before naming them, and a criterion's label comes with what it bounds.

Below the opening:

- **Decisions.** A decision states the choice, what it beat and why. Its number is a label,
  never the reason. A bound is a decision: readers tagged a bound without its reason MISSING.
  A reason the writer has not checked (worked out, or handed over and not run) is marked
  *unverified*.
- **Labels.** Section numbers and decision and criterion labels stay as they are, because other
  specs point at them.

## 4. What a reader stumbles on

Check every page, spec and docstring against these rules before a checker sees it. Each rule
comes from a place where a reader stopped.

**Words**

1. **One word per concept: the code's word and the field's, never a coined one.** Example: an
   association *cost* is lower when better and MHT's track *score* is higher when better, so a
   pair is never "scored by its NIS". A column label or a configuration key also names one
   thing, across specs too. The words are in [the glossary](../docs/user-guide/README.md#notation).
2. **Define a term where it is first used**, in a line that uses only words already defined.
   This includes acronyms (CFAR, CPI, SINR) and, in a spec, the repo's words (scan, stage, bin).
   A link adds to the line; it does not replace it. After a cut, search again for each term's
   first use and for renamed words left in headings or labels.
3. **One idea per paragraph, one point per sentence.** A list of exceptions or refusals is a
   bulleted list, each with its reason. A rule with several parts is bullets with bold lead-ins;
   its example follows it, in its own sentence starting "Example:".

**Numbers**

4. **Every number has a source and a meaning.**
   - *Source:* a tested block, a scenario's run or a script, in the setting quoted: a count
     from today's code, a planned name from its spec as it reads now.
   - *Meaning:* a sentence says what it means. Example: a gate of 8.81 is a ±2.97σ window on
     one coordinate.
   - *Counting:* a count says once whether it starts at 0. Example: a reader took a 0-indexed
     "scan 9" for the ninth of ten scans; it was the tenth.
5. **Before an equation, say in words which way the quantity moves, and why**, so the reader
   knows what the symbols are about to say. Example: "A plot close to where the leaf predicted
   adds a lot to its score, a far one adds little, and a miss subtracts." Give a general form's
   plain case once, with its condition in words (ΔR_b = c f_s T_c / (B N_s) is c / B when the
   whole chirp is sampled, N_s = f_s T_c).
6. **Say when a step matters, with this scenario's numbers.** Example: the spherical seed's
   conversion moves it 7 cm from the naive point in scenario 011, and 100 m at σ_az = 0.1 rad;
   say both.
7. **No dead values in an example.** Remove a value the code overwrites or never reads, or say
   so.

**Claims**

8. **Say what a choice does to the result**, not only what it is. Example: discrete white-noise
   acceleration makes Q depend on the step, so the filter's belief depends on how often it
   predicts.
9. **A conclusion states its set-up.** Not "the truth moves as the motion model says", but "the
   truth was drawn from the motion model the filter assumes, so …".
10. **A claim in words says which kind, and has a test.** "Unbiased", "exact", "consistent":
    for a fixed target, or given the measurement? Example: the spherical seed is the best guess
    given the plot (consistent, with a NEES test); it is not unbiased for a fixed target.

**Length**

11. **Say a thing once, where the reader needs it; at other places a pointer or nothing.**
    Example: one page said "no factor of 2 in the beat frequency" in three places and explained the
    monostatic 2R in five.
    - A revision that adds something also cuts something, and a rewritten spec ends no longer
      than it began. Each repeat a cold read returns is cut (check.md's
      [example questions](check.md#2-example-questions) ask for them).
    - **To shorten a text, list its core ideas first**, in order, each true of the code, and cut
      each line none of them needs. Two cheap cold readers, one per version, list the ideas back:
      an idea only the original's reader found brings back its lines; one both missed is a gap
      to fill. A brief names these cuts with its line target: a bare 400-line target got 451.

**Voice and layout**

12. **Write in a direct, vivid voice**: active voice, "you" for the reader, the present tense; "can"
    for what is possible, "could" only for what might have happened and did not. Example: "the gate
    keeps 99 % of true plots", not "99 % of true plots would be kept by the gate".
    - **Verbs that move, nouns that stay.** Choose the verb that shows what happens; the noun is
      the glossary's word (rule 1). Example: "the same target's phase turns a little more from
      chirp to chirp … one target becomes one bright cell" (page 4).
    - **One everyday picture, and where it breaks.** A hard idea may get one analogy, followed by
      the sentence that says where it stops being true, so the picture never teaches something
      false.
    - **No hedges or filler** ("basically", "quite", "it should be noted that", "in order to"). A
      hedge stays once, where the writer is unsure. "That" defines and takes no comma; ", which"
      adds. "Compared with" weighs like against like.
13. **Make the text scannable.** A section's first sentence is its point; its last says what it
    bought the reader, or asks the question the next section answers. That question is the
    transition, with no bridge sentence besides it. Example: page 6's first paragraph on what
    tracking does ends on the three questions a tracker answers every scan. Steps in order are a
    numbered list; a table holds only rows that compare the same columns. A pointer to another
    section is a link named for it. Example: "[the first read](#3-the-first-read)", not "§3";
    a range or a table cell keeps its numbers (§2-§4).
14. **A code block shows what it prints.** On a page, a `python` block that prints is followed by
    a `text` block holding its output; `tests/test_conventions.py` runs the block and compares
    (a last line `...` checks only the lines above it). A block with no `text` block is run but
    its output is not checked. Example: a block printing a gate threshold is followed by `8.81`,
    so a change to the gate fails the test instead of leaving the page wrong.

Names have their own rules, in code.md's [naming](code.md#3-naming).
