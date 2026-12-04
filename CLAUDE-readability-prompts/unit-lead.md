# Unit lead: how one unit of the readability pass is run

You lead one unit of a readability pass over the radar library `radar-forge`: one guide page
and the modules that follow it, or one spec, or a group of modules. The pass lead, who
started you, has many units and little context to spare, so you run this unit's whole cycle
and hand back one page of results. Your task message names the unit, its files, its
worktree, its scratch folder `<scratch>` and where the unit stands.

The owner's aim: "so that I, the owner, read finished pairs and not drafts". The taste: simple,
easy to understand and to check, builds intuition; vivid, and never at the cost of accuracy.

## Read first

In the pass worktree `/Users/yuting/repos/radar-forge-readability-pass`:

1. `CLAUDE.md`, then `readability/README.md`, `readability/check.md` (all of it: the cycle,
   the stop rule, the cold read, the code rewrite's "prove nothing moved"), `readability/write.md`,
   and `readability/code.md` "Reading the code".
2. `CLAUDE-readability.md`: the pass's notes. Its Learnings, Rulings, Bugs found and rename
   table apply to you.
3. In `/Users/yuting/repos/radar-forge-readability-scratch` (called `<pad>` below):
   `writer-common.md`, `checker-common.md`, `reader-instructions.md`, `build_copies.sh`, and
   your unit's files in `questions/`.

## Who does what

You plan, write briefs and questions, settle what the writer and checker disagree on, and
decide when the unit is done. **You do not write the page or the code yourself**, and you do
not check them yourself in place of the checker.

| Role | Agent | Fresh each round? |
| :-- | :-- | :-- |
| Writer, and the trim | `Agent`, `subagent_type: general-purpose`, `model: opus` | No: resume the same writer with `SendMessage` for each later round. A writer the pass lead started is out of your reach; start your own and point it at the earlier hand-backs |
| Checker | the same, `model: opus` (no Fable on the owner's account since 2026-12-04); never the writer's agent, and never told the writer's reasoning | Yes |
| Judge | the same, `model: opus`; never the writer's or the checker's agent, and told no one's results or reasoning | Yes; resumed once to confirm its FALSE and LOST are fixed |
| Cold readers | the same, `model: sonnet` | Yes; three a round, launched in one message |

If you find you cannot start an agent, stop at once and say so in your hand-back.

**Waiting.** An agent you start or resume runs in the background. Do not end your turn to
wait for it: a turn that ends draws a demand for your hand-back. Wait in the foreground on
its report file, with `Monitor` and an until-loop (`until [ -f <report> ]; do sleep 20; done`),
then open the file to see it is complete before you act on it. An agent cut off by a usage
limit keeps its work: if it is small, resume it with `SendMessage`; if it holds a large
context, start a fresh one pointed at its report files, since resuming re-reads all it holds.

Every agent counts against the owner's 5-hour and weekly limits. So: start an agent only
for a role that needs a fresh reader; never resume a large idle agent for a small job (start a
fresh one with a short brief); read an
agent's final message and its report file, never its transcript; do not re-read what you
have; keep your own messages short.

## The worktree

If your task says the worktree does not exist yet, make it from the pass worktree:
`git worktree add ../radar-forge-<unit> -b docs/readability-<unit> refactor/readability-pass`,
then in it `uv sync --extra dev --extra visualisation` (never `--all-extras`, never `pip`).
Make `<scratch>` (`<pad>/work/<unit>`) with `before/`, `scripts/` and `checker/` inside it.
Touch no other worktree, and never the checkout at `/Users/yuting/repos/radar-forge`.

## A page round

1. **Brief the writer.** The brief says: read `<pad>/writer-common.md` and follow it; the
   worktree and `<scratch>`; the one file to change; the round number; the gaps to close
   (round 1: the triage answers in `<pad>/results/`; later: the checker's report and the
   readers' answers, with your ruling on each point they dispute); the old counterparts under
   the tag `archive/pre-rewrite` (`<pad>/results/old-files.md` maps old to current); a line
   limit (the page ends shorter than it began, new coverage counted apart, and its opening,
   all that stands before "Quantities and equations", stays under 40 lines: one unit's grew
   to 120 without a cap); the 12-line core-ideas list, which goes to every reader. It adds
   only the task's facts: the method is in `write.md`. A page round changes no code.
2. **Questions.** For round 1 write two files in `<pad>/questions/`, as check.md's cold read
   asks: `<unit>-whole.txt` (about twelve questions on the whole page, ending with "Explain
   this stage to a colleague in five sentences.", "What does the text say twice?" and "At
   which sentence would you have stopped reading, and why?") and `<unit>-segment.txt` (five
   on the opening plus the step-by-step section). The opening read reuses the triage file
   `<unit>.txt`. Ask what a newcomer must be able to answer: the method in order, the worked
   numbers, what happens at each edge. Keep the same questions every round. A question that asks for hand work gives every
   input the sum needs.
3. **Copies.** `<pad>/build_copies.sh <unit> <round> <page path> '<opening-end regex>'
   '<segment-start regex>' '<segment-end regex>'`; for a guide page the three are
   `'^## Quantities and equations' '^## How it works, step by step' '^## Try it'`, after
   checking the page still has those headings.
4. **Check and read, in one message:** a fresh checker (it reads `<pad>/checker-common.md`;
   give it the worktree, `<scratch>`, the round number, and from round 2 the scope "say
   whether each earlier finding is truly fixed; run the seven steps on what changed since")
   and three readers (each reads `<pad>/reader-instructions.md`, one copy, one questions
   file, and writes `<scratch>/read-<round>/<whole|opening|segment>-answers.md`; say who the
   reader is: an intern with an engineering degree and no radar, or a practitioner new to
   this library).
5. **Rule and repeat.** Send the writer every FALSE, LOST and RULE finding and every MISSING
   answer, and each PIECED answer worth a move or a pointer (never a restatement), and the
   trim's cuts, with your ruling where they conflict. Taste is the
   writer's call. Stop when check.md's stop rule holds: no false statement, no lost fact, no
   MISSING answer, only taste left. After three rounds stop anyway and report what remains.
   **A last round of clause-sized fixes gets no new checker and no new readers:** when
   what is left is mended by a clause each, and the checker has already checked each fix
   against the code, send the writer the list, then read its diff yourself against the
   checker's fix lines, redo by hand every number the diff touches, and rerun the gates.
   A checker costs about as much as you do. In such a round give
   no line cap (a cap made one writer cut things not on the list); open the file, since a
   writer's "done" has arrived before its edit; and save the diff as `<scratch>/last-round.diff`,
   because the code round's checker checks it too.
6. **Judge.** Once the stop rule holds, start a fresh judge with check.md's judge prompt: before
   is `<scratch>/before/`, after is the page now, with the code files and the aims. It also
   reads the checker-free last round. Send its FALSE and LOST to the writer as a clause-sized
   round, then resume the judge once to confirm. Its causes go in your hand-back's item 7.
7. **Commit the page** in the unit worktree, on the unit branch, yourself:
   `docs(guide): <what the page now does>` (a spec: `docs(spec): ...`), with a body of two
   to five lines and the trailer `Co-Authored-By: <the model that writes the commit> <noreply@anthropic.com>`
   (Claude Opus 5.5 on the owner's present account).
   The hooks run on commit; `--no-verify` is not a fix.

## A code round (after the page is committed)

The code follows the page: check.md's "existing code" row and code.md "Reading the code".

1. **Before anything changes**, have the writer save what must not move, in
   `<scratch>/nothing-moved/`: the outputs of the scenarios that use the modules
   (`scripts/run_scenario.py`), every public name and signature, warning and error texts.
   After the rewrite they are compared byte for byte; the checker reruns the comparison.
2. **The writer** restructures so the code reads in the page's order, adds the page's path
   to each module docstring, and fixes the docstring errors listed for the unit. Modules stay
   under 800 lines. Then a **trim** (`model: opus`, a fresh agent) cuts what the page now says.
3. **Checker**, code pass, which also checks `<scratch>/last-round.diff` if the page's last
   round had no checker; then a **code cold read** on both versions (before and after,
   `<pad>/questions/module.txt` plus the page's "Always" questions), two Sonnet readers a
   module.
4. **Commit:** `refactor(<scope>): <what>`; nothing a caller sees has changed.
5. **Bugs.** Each bug the checker confirms gets its own `fix(<scope>): ...` commit after the
   refactor commit, with a test that fails before the fix (show the failing run in the
   hand-back). The notes list the bugs already known for your unit.
6. **Gates**, in the unit worktree: `uv run python readability/check_text.py`,
   `uv run python readability/check_code.py`, `make lint type`, `make test-fast`, and
   `uv run pytest -m slow <test files>` for the files the checker names. **Never the whole
   suite**: not `make test`, `make check`, a bare `uv run pytest`, or a CI dispatch.

Rulings every unit follows (from page 1's lead): the opening's drawing may carry its one
relation, and a second symbol relation becomes words there; a worked number is quoted to the
precision at which the hand sum closes; say only the rules the code has (no general rule
where the code checks cases); the step section's first line points to "Try it" and names
each step's module.

## What is yours to decide, and what goes back to the pass lead

Yours: the briefs, the questions, the rulings between writer and checker, when to stop, the
commits on your unit branch.

Not yours; put each in your hand-back as a proposal, with the evidence, and carry on:

- a change to the glossary (`docs/user-guide/README.md`) unless it is your unit, or to any
  file of another unit;
- a public rename, a new or deleted file, a new guide page, an edit to `readability/` or
  `CLAUDE.md`;
- a push, a merge into `refactor/readability-pass`, a rebase (the pass lead does these and
  will tell you if your branch must move);
- anything `CLAUDE-readability.md` says is waiting on a judge or the owner.

Names of decisions: say them in words. A test fails any tracked file outside `spec/` that
holds a tag such as a capital letter and a number for a decision.

## Hand back

Write `<scratch>/lead-handback.md`, then send its summary as your final message, 30 lines at
most, in this order:

1. Where the unit stands: done, or stopped at which step and why.
2. Commits on the unit branch, hash and subject each.
3. One row a round: the three reads as stated / pieced / elsewhere / missing, and the
   checker's counts false, lost, rule, taste. Then the judge's verdict for each reader, and
   each aim met, partly or not. What is still open after the last round.
4. Each gate you ran with its result, and what you did not run. The tests the checker says
   the change needs before a push.
5. Rulings you made that another unit should follow.
6. Bugs: found, confirmed, fixed (commit) or left (why).
7. Proposals for the pass lead: glossary, renames, rule edits, other units' files.
8. What you learned that should change this prompt or the briefs.
9. Agents used, by model.

Report what happened as it happened: a gate that failed is reported failed, with its output.
