# Checking: the checker and the cold read

A checker finds what is false; a cold reader, with the text and nothing else, finds the gaps.
Both work for [the reader write.md describes](write.md#1-the-reader), before the owner, who
maintains the repo, reads.

## 1. The order of work, and the checks

Prose is cheaper to change than code, so every check runs before the owner reads. The rounds
stop when only taste, what no rule decides, is left. One cycle:

```text
cold read as it is ──clear──▶ leave it
       │ gaps
       ▼
    writer ──▶ checker + cold reader ──false, lost or MISSING──▶ writer again
                        │ only taste left
                        ▼
                   owner reads
```

The first cold read applies to an existing page, module, or spec with a first read; new text
starts at the writer. Its result is *clear*, and the text is left alone, when nothing is
MISSING, at most two answers are PIECED, and no line of code is explained wrongly. Where the
page and the code fall:

| Work | Order | The owner reads |
| :-- | :-- | :-- |
| New code | page from the spec, cycle → code, cycle → review | the page, before the code is written |
| Existing code | page from the code, cycle, commit → code, cycle → review | the page and code together, at the end |
| Spec | rewrite, cycle | the spec |

Review follows review.md's [what to check](review.md#2-what-to-check). An example that
cannot run yet is a `text` block that starts `Planned:` and carries the spec's numbers. When the
code later moves, the page is edited in the same commit.

**The writer**, in order:

1. saves a copy of each file and what rule 4 of code.md's
   [code follows the page](code.md#111-the-code-follows-the-page) lists;
2. goes through the text section by section with the
   [questions for the writer's own pass](#2-example-questions), and re-derives every number it
   touches, with scripts kept outside the repo;
3. reports a bug or a wrong equation with a minimal reproduction, and does not fix it in the
   rewrite. A bug the checker confirms is fixed afterwards in its own `fix(...)` commit, with a
   test that fails before it; the checker reads that commit too;
4. hands back what changed, each number fixed (old, new, how checked), what it could not
   re-derive, and its open questions.

**The checker** is someone other than the writer, with the code open. It finds what is false,
in order:

1. reads the word diff, with the old version and the writer's scripts beside it;
2. finds where each statement of every removed passage now lives;
3. checks each name the text says exists against the code;
4. verifies each fix the writer reports, and re-derives what the scripts do not cover;
5. on code: repeats [rule 4](code.md#111-the-code-follows-the-page)'s comparison itself, checks
   each new comment, docstring and page sentence against the code, and looks for real bugs
   against the maths: old against new cannot see a bug both share (`signal.py`'s delay series
   overflowed at a walk of 28 samples); then runs the trim below;
6. settles the writer's open questions from the code where it can;
7. reports "location: problem -> fix (how checked)", and what it did not check.

**The cold reader** is [write.md's reader](write.md#1-the-reader): a fresh reader given
one copy of the text in an empty folder and questions whose answers the person running the
check already knows. It tags each answer with those tags, and so finds the gaps. It cannot tell a
true sentence from a false one, so it does not replace the checker. Run it on three copies:

- **whole:** the whole text;
- **opening:** a copy cut where its first read ends (a spec's "Read this first"; a page, before
  its first table of quantities). This copy finds most gaps: a text can answer every question
  somewhere and still lose its reader on the first screen;
- **segment:** the opening plus one section a reader jumps to: the section a revision changed,
  or one the opening sends a job to. It checks that the section stands alone.

STATED is the aim; there is no pass mark. Fix each gap where the reader needed the answer, then
ask the same questions again. The tags are the reader's own, so one tag moving means little.

**The trim** cuts code that no core idea needs: one idea per page step, plus the reason for each
hard piece. A fresh agent gets [the trim prompt](#3-the-cold-read-prompt); a cut stays when
nothing moved and the cold reader, asked the "For code" questions on both versions, tags no
answer worse than before. Example: merging two `signal.py` helpers was undone, because each
sits with its own step.

The checker's findings, the trim's cuts and the cold-read gaps go back to the writer together.
Another round follows while either still finds a false statement, a lost fact (a removed
statement with no new home) or a MISSING answer.

[Page 3](../docs/user-guide/03-waveforms-and-signals.md) and `signal.py` went through the whole
cycle: read them as a finished pair.

## 2. Example questions

Write about a dozen for a whole text, ten for an opening and five for a segment, each with the
answer you expect and its source (tested output, the code, the acceptance numbers). Mix three
kinds:

- **recall**: the text says it; can the reader find it?
- **reasoning**: the text gives a rule; can the reader apply it to a case?
- **intuition**: can the reader say it in their own words, or predict what a change does?

Each question below has caught a real gap. Ask the ones marked *Always*; choose the rest by
the text, filling in the `<placeholders>`.

**For a page or a spec**

| Question | Kind | What it catches |
| :-- | :-- | :-- |
| Always, opening only: "List, in order, what the method does." | reasoning | An opening that never shows the method in order (the MHT page, before its drawn tree). |
| Opening only (a spec): "List, in order, what gets built." | recall | A pointer to a later section in place of the answer. |
| "Why is `<step>` needed: what goes wrong without it?" | reasoning | A step with no reason given (page 3: why anyone opens a range gate). |
| "What does `<number>` mean, and what is it measured against?" | recall | A label standing in for the meaning; "lower" than nothing named; unlike compared with unlike. |
| Always: "`<edge>` happens (an empty scan, a truncated file): what does the code do?" | reasoning | An edge described and never decided: the most common MISSING, and every MISSING on ten whole specs. |
| "Work `<rule>` by hand on `<case>`." | reasoning | A rule that cannot be worked by hand (the MHT page: score 60.0, peak 66.0). |
| "Raise `<knob>`: what changes, and why?" | intuition | A knob with a default and no effect. |
| Always: "Explain the method to a colleague in five sentences." | intuition | An opening that leaves no whole picture. |
| Always: "What does the text say twice?" | recall | Repeats; cutting them took the MHT page from 649 lines to 246. |
| "At which sentence would you have stopped reading, and why?" | intuition | An opening or a section that gives no reason to read on ([rules 12 and 13](write.md#4-what-a-reader-stumbles-on)). |
| Segment only: "Using this section alone, do `<the job it serves>`. What did you need that it did not give?" | reasoning | A section that leans on another without saying so. |

**For code** (the reader gets the page's steps, the module, and any helper module the steps
cross into)

| Question | Kind | What it catches |
| :-- | :-- | :-- |
| Always first: "For each step of the page, which function does it, and is the file in step order?" | recall | Steps with no function of their own, and a file out of order: the rewrite's target list. |
| "In `<step>`'s function: its sub-steps in order, with the line that does each." | recall | More moves in the code than sub-steps on the page (prune: seven for five cuts). |
| "`<function>` raises part-way: what state is left changed?" | reasoning | State changed before a step that can raise (it was a real leak). |
| "`<edge>` (a tie, an empty input): what happens, and where is that decided?" | reasoning | A rule in neither the docstring nor the page (two cells tied for the peak). |
| Always last: "List the lines you read more than twice, and what made each hard." | intuition | Index tricks a comment did not rescue. |
| Always last: "List each name that did not say what the thing is, with what you first took it to mean." | intuition | Names read as something else: `decided` as booleans, `linking` as a mode. |

Ask questions. A reader asked only "where did you stumble?" returned a hundred places, few of
them the owner's. A reader's overall score out of five does not move between rewrites; compare
the MISSING answers and the two closing lists.

**For the writer's own pass**, section by section, in order, before the checker sees the text:

| Question | Rule |
| :-- | :-- |
| "Which lines does no core idea need? What does it say twice?" | [write.md §4 rule 11](write.md#4-what-a-reader-stumbles-on) |
| "Is each term defined before its first use, and used in one sense?" | [write.md §4 rules 1, 2](write.md#4-what-a-reader-stumbles-on) |
| "Is the order the reader's: the order of the work, or of the method? Do the headings alone tell it?" | [write.md §3](write.md#3-the-first-read) |
| "Which sentence did I read twice? Say it plainly." | [write.md §4 rule 3](write.md#4-what-a-reader-stumbles-on) |
| "Compared with the saved copy, what got clearer, and what was lost?" | [§1](#1-the-order-of-work-and-the-checks), checker step 2 |

## 3. The cold-read prompt

Copy the text into an empty folder three times: whole, cut after its first read, and the
opening plus one section. Give each copy to a fresh reader with this prompt and your questions.

```text
You are a first-time reader of one <guide page | spec> of a radar library. You know
<write.md §1's reader>. You have never seen the library's code. Read exactly one file,
once, all of it: <path><, in reads of 300 lines: 1-300, then 301-600>. <Opening only |
Opening and §N only: the rest is withheld on purpose.> Open nothing else. Answer each
question from the text alone, in one to three sentences, and cite the lines you used. Where
the text does not let you answer, write "the text does not say" and name what is missing; do
not fill a gap from what you know. Tag each answer STATED (said at one place), PIECED
(combined from lines far apart, or inferred), ELSEWHERE (the text points to another document
for it) or MISSING. End with the counts, and the one thing you most wanted to be told and
were not.
```

- **Long files.** A reader stops reading one file at about 400 lines. It never sees the rest and
  tags those answers MISSING. For a longer file, give the line ranges in the prompt ("in reads
  of 300 lines: 1-300, then 301-600").
- **Code.** The tags take their "For code" meanings ([write.md's tags](write.md#1-the-reader)).
- **Wrong answers.** Check each one against the text before changing anything: the reader may
  be wrong.

The trim prompt, for code:

```text
Trim one module of a radar library, <path>, which follows <page>. Its core ideas: <ideas>.
Ask of each function, longest first: what does it say twice? Which lines does no idea need?
Cut those. Keep one function per page step, the public names and the behaviour. Write the copy
to <out>, run <tests>, and list each cut with the idea you checked it against.
```

## 4. Rulings from code rewrites

Questions that agents asked while rewriting a module, with the rulings. New rulings go here.

**Where things go**

- **Q: A helper is called by step 2 but belongs to step 3. Where does it go?** With step 3, so
  each step's code sits together. Example: step 2's engine calls the CFAR threshold factor, and
  the factor sits beside step 3, the threshold step.
- **Q: Several steps share their argument checks. Where do those go?** In one block at the end
  of the file, so the steps read in the page's order.
- **Q: The page's steps are spread over three modules. How does a reader find them?** Each
  module's docstring lists its steps, one line each with the function, and the page names the
  module beside each step.
- **Q: Two functions both want the page's word (a `_branch` that does the page's "Branch" step,
  and another elsewhere). Which keeps it?** The one that does the page's step. The other is
  named for what it does, so the word means one thing (code.md's
  [code follows the page](code.md#111-the-code-follows-the-page), rule 3).

**How much to split**

- **Q: A module line cap in the brief, or one job per function?** One job per function, up to
  800 lines, where `readability/check_code.py` fails a module (its rule R10). A cap of 700
  in one brief stopped a function with six jobs from being split.
- **Q: When is a sub-step a helper, and when a line?** A helper when it is more than about three
  lines. A branch of one expression (cell-averaging against ordered-statistic CFAR) counts as
  named when a comment names it and cites it.
- **Q: The rewrite made the text longer. Is that a fault?** Find where the lines went first: by
  section on a page; by functions, comments, docstrings and blank lines in a module. New
  coverage and one function per step stay; repeats go. Example: `signal.py` grew from 644 to
  799 lines from 16 new functions; its docstrings did not grow.

**Comments and tests**

- **Q: May a comment cite the page's step number?** No: it quotes the step's title ("Gate and
  score"), because renumbering the page would break a number.
- **Q: A test calls a private function by position. Is its signature fixed?** No. The test
  follows the code, because a private signature is not a contract.
- **Q: A return value only tests read. Does it stay?** Yes, and the docstring says tests read
  it, so nobody removes it as unused.

**Renames**

- **Q: How is a rename done?** Start from a table: old name, new name, the field's name with
  its source, where it applies, and what to leave alone (a word that means something else in
  another module). The new name follows code.md's [naming](code.md#3-naming): the field's
  current word wins. End by searching the code, the pages and the specs for each old name. After
  a rule changes, search for its old wording too.
- **Q: May a writer rename a public name?** No: it lists proposals and the owner decides,
  because code and specs outside depend on it. A submodule's name is public when code outside
  the package or a spec names it.

**Proving nothing moved**

- **Q: The rewrite finds the page is wrong. What then?** Fix the page in the same change.
