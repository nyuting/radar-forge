# Writing: guides and specs

When a guide page, its spec and its code each explain a method in their own way, a newcomer
guesses, a reviewer digs for context, and a rewrite breaks an assumption nobody wrote down. The
fix: write each fact once, for one reader, in the fewest lines that carry it, and make the code
follow it. [Check.md](check.md#1-the-order-of-work-and-the-checks) tests what you write; the
owner, who maintains the repo, reads last.

Read [the reader](#1-the-reader) first. A page follows every section below; a spec,
[the first read](#3-the-first-read) and [the rules](#4-what-a-reader-stumbles-on); code follows
code.md's [reading the code](code.md#11-reading-the-code). A brief says "follow
`readability/write.md` and `check.md`" and adds only the task's facts.

## 1. The reader

Writers, checkers and cold readers all work for the same reader:

- They know Python, NumPy, the glossary and what the earlier pages of the guide teach (for a
  tracking page, the Kalman filter of [page 6](../docs/user-guide/06-tracking.md)). They have
  not met this subfield.
- They have the text and nothing else: not the code, a later page, or the talk that produced it.
- They read the first screen, then decide whether to go on. Every line costs them time.

A spec has a second reader: whoever builds it later. They need every number, contract, decision
and acceptance criterion. Making a spec readable changes how these are told and drops none.

A cold reader tests a text on this reader and tags each answer (check.md's
[tags](check.md#3-the-cold-read-prompt)).

## 2. Where each explanation lives

| Kind | It answers | Where it lives |
| :-- | :-- | :-- |
| Concept | What is it, and why is each step needed? | A page's "What this stage does" and "How it works, step by step" |
| Tutorial | Show me, with numbers I can rerun | A page's "Try it" blocks, run by `tests/test_conventions.py` |
| How-to | How do I do this in a scenario? | A page's "Try it in a scenario" and "Choosing …" sections |
| Reference | What does this function take and return? | [Docstrings](code.md#4-docstrings) |
| Spec | What will be built, in what order, and how will we know it works? | `spec/`, until the PR that builds it deletes it |

A docstring does not teach the concept, and a page does not list every parameter. A module's
docstring is as code.md's [the page finds the code](code.md#111-the-page-finds-the-code) says.
What happened (counts, "so far") goes in the PR; a past case stays only as a
rule's example.

## 3. The first read

**Start from the core ideas.** Before you write, list the text's core ideas in order, in at
most 12 lines, each true of the code: what a reader of any section needs, the first always
what the text is about (item 1 below); the trim never cuts it, nor item 6. The opening
carries these ideas and no others, and the list is what the checker, the readers and the trim
share
([check.md's order of work](check.md#1-the-order-of-work-and-the-checks)).

A page and a spec open the same way, a page's opening in at most 40 lines:

1. **What it is about**, in one sentence, in the reader's terms: what they want, or what goes
   wrong. The module path comes after. Example: "`radar_forge.tracking` turns plots, scan after
   scan, into tracks" names the code before the reader knows what a track is for.
2. **The problem**, in two sentences: what goes wrong without the method.
3. **The idea**, in two sentences.
4. **One small example with real numbers.** Where terms depend on each other, draw it and name
   the parts on the drawing. Example: tree, branch, leaf and node, each defined in a line, still
   lost the reader; one drawn tree with its parts named did not.
5. **The whole method in a few plain lines**, a block diagram where parts hand work on,
   unless the step headings below give the chain.
6. **Where to go next.**

Symbols, tables of quantities and code names come after it. One relation, said in words first,
may close the method's lines; a second waits. A reader who stops after any section has a whole
picture at that depth. The headings alone tell the story, in the order of the work or the method.

**A page** then has its reference layer, for a reader with the code open, in the sections
[the guide's README](../docs/user-guide/README.md) lists; each fact has one home on the page
([rule 11](#4-what-a-reader-stumbles-on)), and [page 6](../docs/user-guide/06-tracking.md)
shows the voice:

- the quantities and equations, each symbol defined or linked to the notation table;
- each step, its first line naming the function, field and symbol that do it;
- why this method: in a clause, the standard text or library that establishes it, one source a
  step; a library is named where the code differs from it, with what differs; a claim about a
  library not opened is marked *unverified*; "exact" names the constant that bounds it (rule 10);
- why each data structure has its shape: in a clause, the simpler choice it was picked over;
- the knobs: "raise it and …; lower it and …";
- approximations, edges and caveats in "Limits" or "Things that look like bugs"; a step points
  there in a clause.

**A spec** opens with "Read this first", above status and dependencies: about 18 lines (25 for
a spec built in two PRs or with five runs), moved up from the sections below, not written
twice. The drawing and the block diagram stay in their sections, and the spec's table of
sections serves as "where next". After items 1 to 3, the opening states, not points to:

- the runs, each introduced by what it shows, then its label and number;
- *baseline* and *current* in plain words: each run compares, on one data set, a textbook
  shortcut expected to miss by an amount the spec gives with the method this spec builds;
- two or three headline acceptance numbers, each with its meaning and what it is measured against;
- what gets built, in build order;
- its edges (an empty scan, a broken file) in one line headed "Edges:", each with the section
  that decides it, or marked open for the owner. Readers tag an edge the opening omits MISSING.

The opening's reader has not read the spec's §1, so each core term gets its line here
([rule 2](#4-what-a-reader-stumbles-on)): what "leakage" is, what a "tap" is. A spec built in two
PRs says so before naming them, and a criterion's label comes with what it bounds.

Below the opening:

- **Decisions.** A decision states the choice, what it beat and why. Its number is a label,
  never the reason. A bound is a decision: readers tagged a bound without its reason MISSING.
  A reason the writer has not worked out or run is marked *unverified*.
- **Labels.** Section numbers and decision and criterion labels stay, as other specs point at them.

## 4. What a reader stumbles on

Check every page, spec and docstring against these rules before a checker sees it. Each rule
comes from a place where a reader stopped.

**Words**

1. **One word per concept: the code's word and the field's, never a coined one.** Example: an
   association *cost* is lower when better and MHT's track *score* is higher when better, so a
   pair is never "scored by its NIS". A column label or a configuration key also names one
   thing, across specs too. A glossary word is not lent to another thing: an amplifier that
   "folds back" sits badly beside a range that folds. The words are in
   [the glossary](../docs/user-guide/README.md#notation).
2. **Define a term where it is first used**, in a line that uses only words already defined, or
   link its row in the glossary or the notation table. Acronyms, symbols, an array's axes and, in
   a spec, the repo's words (scan, bin) count. After a cut, search again for each term's first
   use and for renamed words left in headings or labels.
3. **One idea per paragraph, one point per sentence.** A sentence holds at most one aside in
   parentheses; one over 40 words is split. A cut leaves each sentence its verb and each "it" one
   noun to mean. Example: page 4's "page 5 finds it" left the map, the cell and the aircraft. A
   list of exceptions or refusals is bullets, each with its reason; a rule with several parts,
   bullets with bold lead-ins and then a sentence starting "Example:".

**Numbers**

4. **Every number has a source and a meaning.**
   - *Source:* a tested block, a scenario's run or a script, in the setting quoted: a count
     from today's code, a planned name from its spec as it reads now.
   - *Meaning:* a sentence says what it means; after the number changes, reread each word
     that interprets it (near, past, closest). Example: a gate of 8.81 is a ±2.97σ window on
     one coordinate.
   - *Counting:* a count says once whether it starts at 0. Example: a reader took a 0-indexed
     "scan 9" for the ninth of ten scans; it was the tenth.
5. **Before an equation, say in words which way the quantity moves, and why**, so the reader
   knows what the symbols are about to say. Example: "A plot close to where the leaf predicted
   adds a lot to its score, a far one adds little, and a miss subtracts." Give a general form's
   plain case once, with its condition in words (ΔR_b = c f_s T_c / (B N_s) is c / B when the
   whole chirp is sampled, N_s = f_s T_c).
6. **Say when a step matters, with this scenario's numbers.** Example: the spherical seed's
   conversion moves it 7 cm in scenario 011, and 100 m at σ_az = 0.1 rad; say both.
7. **No dead values in an example.** Remove a value the code overwrites or never reads, or say so.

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

11. **Say a thing once, where the reader needs it; elsewhere a pointer or nothing.** Example:
    one page gave 35.12 km on eight lines; another explained the monostatic 2R in five.
    - **Shorter, not longer.** A revision ends shorter than it began, but for new coverage and facts
      a cut lost, both counted apart; the owner decides whether new coverage stays. A gap is closed
      with the fewest words that close it: a pointer first, then a clause, then a sentence. A cut
      keeps each qualifier that makes a claim true, and each option a decision beat: cutting "An
      FMCW cube with" from "a receive channel axis gives one map per channel" made page 4 say it of
      every waveform.
    - **One home a fact**: a worked number in the opening's example if the opening uses it,
      else in the quantities table; an equation in the quantities table; an edge in "Limits"
      (a spec's in its "Edges:" line). A tested block's output is its source, not a repeat.
      The quantities table gives each value at full precision; the example may round it.
    - **Cut the opening against the core ideas**: each line none of them needs goes; two cheap
      cold readers, one per version, list the ideas back, and an idea only the original's reader
      found brings back its lines. Example: page 3's opening cut "a noise radar returns a
      stream" and then said every generator fills a cube. The reference layer loses only what
      it says twice: a fact the reader with the code open needs stays, such as an argument a
      call fails, or goes wrong in silence, without, or a behaviour that looks like a bug.
    - **Measure it**: `check_text.py --repeats <file>` lists each worked number said twice, each
      sentence over 40 words and each with two asides; run it before and after. It lists, it
      does not score: a number twice in one sum, or two quantities with one value, is no repeat.

**Voice and layout**

12. **Write in a direct, vivid voice**: active voice, "you" for the reader, the present tense; "can"
    for what is possible, "could" only for what might have happened and did not. Example: "the gate
    keeps 99 % of true plots", not "99 % of true plots would be kept by the gate".
    - **Say what is, not what is not.** Example: page 2 opens "To simulate an echo you need to
      work out three numbers from the scenario", not "three numbers no scenario gives you".
    - **Verbs that move, nouns that stay.** Choose the verb that shows what happens; the noun is
      the glossary's word (rule 1). Example: "its phase turns by a step per chirp" (page 4).
    - **One everyday picture for a hard idea, and the sentence where it breaks**, so the
      picture never teaches something false.
    - **No hedges or filler** ("basically", "quite", "it should be noted that", "in order to"). A
      hedge stays once, where the writer is unsure. "That" defines and takes no comma; ", which"
      adds. "Compared with" weighs like against like.
13. **Make the text scannable.** A section's first sentence is its point; its last says what it
    bought the reader, or asks the question the next section answers, with no bridge sentence
    besides. Steps in order are a numbered list. An index (page, module, scenario, output) is a
    table; any other table holds only rows that compare the same columns. A pointer names what
    it points at. Example: "detection (page 5) finds the cell", not "page 5 finds the cell";
    "[the first read](#3-the-first-read)", not "§3". A range or a table cell keeps its numbers.
14. **A code block shows what it prints, and prints only what the text uses.** On a page, a
    `python` block that prints is followed by a `text` block with its output, which
    `tests/test_conventions.py` compares (a last line `...` checks only the lines above it); a
    block with no `text` block is only run. A block over about 20 lines is split by idea. A
    printed line and the sentence that gives its meaning are cut together, and only when the
    text says the fact elsewhere.
    Example: a block printing a gate threshold is followed by `8.81`, so a change to the gate
    fails the test instead of leaving the page wrong.

Names have their own rules, in code.md's [naming](code.md#3-naming).
