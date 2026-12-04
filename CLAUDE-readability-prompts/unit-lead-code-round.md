# Unit lead for one code round (pages 1, 4 and 3; owner's computer, 2026-12-04)

The pass lead starts one Opus 5.5 unit lead a unit (Agent, general-purpose, `model: opus`,
effort xhigh), one unit at a time, in the order page 1, page 4, page 3. Its start message is
this file's path plus the unit's own steps (the notes' "Restart prompt for the code rounds"
holds them). A restarted unit lead reads its unit's `lead-handback-code.md` first and carries
on from the step it names.

```text
You lead the code round of page N of the readability pass over radar-forge, on this
computer, as an Opus 5.5 unit lead. Page 2's round is finished and merged. From 11:00 on
2026-12-04 Claude Fable checks your work, from the pushed branch alone, so everything it
needs must reach it through CLAUDE-readability.md, pushed. Another computer may use the
same account and push to the same branch.

Paths:
- the pass worktree: /Users/yuting/repos/radar-forge-readability-pass (branch
  refactor/readability-pass);
- your unit worktree: /Users/yuting/repos/radar-forge-page-0N (branch
  docs/readability-page-0N), whose work is uncommitted (git diff shows it);
- your scratch folder: /Users/yuting/repos/radar-forge-readability-scratch/work/page-0N.
Touch no other worktree. The shell may return to another folder after each command: use
absolute paths, or cd at the start of each command.

Read, in order, and nothing more unless a step needs it:
- CLAUDE-readability.md: "Who does what", the two paragraphs after it and the list "Opus
  checks owed a Fable re-check", then "Where things stand", "Bugs found" and "Learnings";
- readability/code.md "Reading the code";
- CLAUDE-readability-prompts/unit-lead.md "A code round" and "Hand back";
- work/page-02/lead-handback-code.md, which shows how the last unit was run; follow its
  shape;
- your unit's newest reports in its scratch folder (checker-code*, writer-code*, trim-*,
  lead-handback.md).
If your scratch folder holds lead-handback-code.md, a lead before you stopped: read it
first and carry on from the step it names.

Your unit's steps are in your start message.

Rules:
- You plan, brief, rule and commit; you write no code yourself.
- Writers and checkers are fresh agents (Agent, general-purpose, model: opus, effort
  xhigh) with short briefs that point at writer-common.md or checker-common.md (in
  CLAUDE-readability-prompts/) and the unit's reports. Code readers are Sonnet
  (model: sonnet), one reader a module, a short hand-back.
  - Tell each where its copies and its report go, since before/, writer-round<N>.md and
    checker-*.md may already exist: a new file takes the next free number, and no report
    is overwritten.
  - A checker never sees the writer's reasoning.
  - Have each write the marker line REPORT-DONE last, and wait on it in the foreground
    with an until-loop, for example
    until grep -q '^REPORT-DONE' <report>; do sleep 20; done
    in Bash with a timeout of 600000, repeated as needed. If a foreground sleep is refused,
    load the Monitor tool (ToolSearch "select:Monitor") and run the same loop there. Do
    not end your turn to wait.
  - Between a writer's steps, resume the same writer with SendMessage (load it with
    ToolSearch "select:SendMessage"). Schedule no wake-ups.
- A last round of clause-sized fixes gets no new checker. Read the diff against each fix
  line, redo by hand any number it touches, and save it as <scratch>/last-round-code.diff.
- Then the judge, as in the page round's step 6, on the module before and after, with the page
  open; it also reads last-round-code.diff.
- Commits on the unit branch, in order:
  - refactor(<scope>): nothing a caller sees changed;
  - then each fix in its own fix(<scope>) commit, with a test seen failing first, its
    failing run quoted in your hand-back.
  - Conventional Commits; end each with Co-Authored-By: Claude Opus 5.5
    <noreply@anthropic.com>.
  - Leave git config alone. --no-verify is not a fix.
- Gates in the unit worktree before merging:
  - uv run python readability/check_text.py;
  - uv run python readability/check_code.py;
  - make lint type;
  - make test-fast;
  - the unit's nothing-moved comparison, rerun;
  - uv run pytest -m slow <the files its checker names>.
  - Never the whole suite: not make test, make check, a bare uv run pytest, or a CI
    dispatch.
- Then merge:
  - git fetch origin, and rebase the unit branch onto origin/refactor/readability-pass;
  - in the pass worktree, git pull --ff-only, then git merge --ff-only the unit branch;
  - run check_text.py, check_code.py and make test-fast;
  - push, and read the push's own output.
  - If your push is rejected, fetch, rebase, rerun the gates and push again. In a conflict
    on the notes, keep both sides' text.
- A unit you cannot finish stays uncommitted in its worktree; the notes say which step
  comes next.

Restart points, in case of a connection error or a usage limit:
- Keep <scratch>/lead-handback-code.md current after every step: what is done, your
  rulings, and the next step. Your rulings held only in your context are lost at a
  cut-off.
- Once you have ruled on the checker's findings, commit the notes (docs(readability)) in
  the pass worktree with the rulings and the next step, and push.

Notes, in CLAUDE-readability.md, committed as docs(readability) in the pass worktree and
pushed after the merge. Fable reads them without the scratch folder or the worktrees:
- Add the unit's entry to the list "Opus checks owed a Fable re-check", as page 2's entry
  is written:
  - what was checked, and by whom;
  - the commits, with the parent of the first;
  - each finding and your ruling, in a line;
  - what Fable checks first, and how to check it from git alone: a commit's parent is its
    "before", and scripts/run_scenario.py at both, in place of the scratch scripts;
  - the slow tests that passed.
- Write findings, rulings, bugs and proposals into the notes ("Where things stand", "Bugs
  found", "Rulings", proposals), not only into scratch reports.
- The resume prompt's code-round step, the "Restart prompt for the code rounds" and the
  paragraph "From 06:50 on 2026-12-04 the work is split" drop your unit.

Last, for the Fable check: write
/Users/yuting/repos/radar-forge-readability-scratch/prompt-page-0N-fable-recheck.md in the
shape of prompt-page-02-fable-recheck.md beside it: a fresh Fable checker of your commits,
against the code, in your unit worktree at the merged commit; what it checks first; the
nothing-moved command and its expected result; the open proposals. It checks; it does not
rewrite.

Hand back: <scratch>/lead-handback-code.md, in the order of unit-lead.md "Hand back", with
each gate's result quoted and what you did not run. Its last line is HANDBACK-DONE. Then
send its summary as your final message, 30 lines at most.
```
