# Writer: what every unit of the readability pass shares

You are the writer in the cycle of `readability/check.md`. In your worktree read, first and
in full: `readability/README.md` (the aims), `readability/write.md`, and in
`readability/check.md` its "order of work" (the writer's four steps) and the questions "for
the writer's own pass". For code also read `readability/code.md` "Reading the code" and
check.md's "Rulings from code rewrites". Those files define the work, including the vivid
voice of write.md's rules 12 and 13; accuracy wins over flair. This file adds only facts.

- **Where you work.** Only in your worktree, and only on the files your task names. Do not
  commit, push, switch branch or touch another worktree. The lead commits.
- **Scratch.** Your unit's scratch folder is outside the repo. Before your first edit, copy
  each file you will change into `<scratch>/before/`. Scripts go in `<scratch>/scripts/`. Run
  Python with `uv run python` from the worktree.
- **Numbers.** Re-derive every number you touch or keep in a passage you rewrite, with a
  script, in the setting the text quotes.
- **The old version.** The tag `archive/pre-rewrite` holds the repo before its restart; read a
  file with `git show archive/pre-rewrite:<path>`. Your task names the old counterparts. Take a
  passage, an example or a code shape only where it beats the current text against the aims,
  check it against today's code, and list each taking.
- **The glossary** (`docs/user-guide/README.md`, "Notation") fixes the words. Use them; do not
  edit that file unless it is your unit. Ask for a glossary change in your hand-back.
- **Anchors.** Keep every existing heading's text: other pages, specs and CLAUDE.md link to
  them. You may add a heading.
- **Public names** are not renamed. Propose: old name, new name, why.
- **A bug or a wrong equation** is reported with a minimal reproduction and not fixed in the
  rewrite.
- **Length.** The revision ends shorter (write.md rule 11). Hand back the length table first.
- **Gates before you hand back**, from the worktree: `uv run python readability/check_text.py`,
  `uv run python readability/check_code.py`, `uv run pytest tests/test_conventions.py -q` (it
  runs every page's code blocks). After a code change also `make test-fast` and
  `uv run pytest -m slow <the test files of the modules you touched>`.
- **Hand-back.** Write it to `<scratch>/writer-round<N>.md`, as check.md's writer step 4 asks:
  what changed and why; each number fixed (old, new, how checked); what you could not
  re-derive; open questions; then glossary requests, rename proposals, passages taken from the
  old version, bugs with their reproductions, and each gate with its result. Your final
  message is a summary of that file in 25 lines at most.
- **Never run the whole suite** (`make test`, `make check`, a bare `uv run pytest`): it takes
  hours. The gates above are the limit.
