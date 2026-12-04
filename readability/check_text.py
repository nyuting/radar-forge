#!/usr/bin/env python3
"""Check the Markdown and text conventions that no linter covers.

Rules (R-numbers are shared with check_code.py and never reused):

- R7: relative Markdown links resolve, to a file and to a heading in it.
- R9: Python and Markdown files hold no control character but tab, LF and CR.

``--repeats`` is a report, never a failure: it lists what write.md's rules 3 and 11 ask a
writer to cut (a worked number on two or more lines, a sentence over 40 words, a sentence with
two asides in parentheses). Run it on the saved copy and on the revision for the length table.

Standard library only, so it runs under any Python with no environment.

Usage
-----
    uv run python readability/check_text.py                     # every tracked file
    uv run python readability/check_text.py --repeats <file>... # what to cut, per file
"""

from __future__ import annotations

import argparse
import functools
import re
import subprocess
from collections.abc import Iterator
from pathlib import Path
from typing import NamedTuple

REPO = Path(__file__).resolve().parent.parent
RULES_DOC = "the module docstring of readability/check_text.py"


class Problem(NamedTuple):
    """One convention violation, with the rule that caught it and the fix."""

    path: Path
    line: int
    rule: str
    message: str
    fix: str

    def render(self) -> str:
        return (
            f"  • {self.path}:{self.line}\n"
            f"      [{self.rule}] {self.message}\n"
            f"      fix: {self.fix}\n"
            f"      see: {RULES_DOC}"
        )


# --- R7 — relative Markdown links resolve ---

LINK_RE = re.compile(r"\]\(([^)\s]+)\)")
EXTERNAL_RE = re.compile(r"^[a-z][a-z0-9+.-]*:", re.IGNORECASE)
FENCE_RE = re.compile(r"^\s*(```|~~~)")
INLINE_CODE_RE = re.compile(r"`[^`]*`")


def prose_lines(text: str) -> Iterator[tuple[int, str]]:
    """Each line of Markdown outside a code fence, numbered from 1."""
    in_fence = False
    for number, line in enumerate(text.splitlines(), start=1):
        if FENCE_RE.match(line):
            in_fence = not in_fence
        elif not in_fence:
            yield number, line


def heading_slug(heading: str) -> str:
    """Slugify a Markdown heading the way GitHub does.

    Lowercase, backticks and punctuation dropped, then **each** space becomes a
    hyphen. Runs are not collapsed: GitHub turns ``F1 — Title`` into
    ``f1--title``, because the dash goes and both spaces around it stay. This is
    what a reader's browser resolves, so it is what the rule has to model.
    """
    text = heading.strip().lower().replace("`", "")
    text = re.sub(r"[^\w\s-]", "", text)
    return text.replace(" ", "-")


def heading_slugs(headings: list[str]) -> set[str]:
    """Every anchor GitHub gives a file's headings, in document order.

    A repeated heading gets ``-1``, ``-2`` and so on, so the second ``Notes``
    in a file is reached as ``#notes-1``.
    """
    seen: dict[str, int] = {}
    slugs: set[str] = set()
    for heading in headings:
        slug = heading_slug(heading)
        count = seen.get(slug, 0)
        seen[slug] = count + 1
        slugs.add(slug if count == 0 else f"{slug}-{count}")
    return slugs


@functools.cache
def markdown_slugs(path: Path) -> frozenset[str]:
    """Every anchor of a Markdown file's headings, parsed once per run."""
    text = path.read_text(encoding="utf-8")
    headings = [
        re.sub(r"^#+\s*", "", line) for _, line in prose_lines(text) if line.startswith("#")
    ]
    return frozenset(heading_slugs(headings))


def check_link(rel: Path, number: int, target: str) -> Problem | None:
    """R7 for one link target: a relative path exists, and its anchor is a heading there."""
    if EXTERNAL_RE.match(target):
        return None
    path_part, _, anchor = target.partition("#")
    linked = (REPO / rel).parent / path_part if path_part else REPO / rel
    if not linked.exists():
        return Problem(
            rel,
            number,
            "R7 link",
            f"link to {path_part}, which does not exist.",
            "point it at the file's current path, relative to this file.",
        )
    if anchor and linked.suffix == ".md" and anchor not in markdown_slugs(linked):
        return Problem(
            rel,
            number,
            "R7 anchor",
            f"link to #{anchor}, which is not a heading in {path_part or 'this file'}.",
            "point it at a real heading, or fix the heading it lost.",
        )
    return None


def check_markdown_anchors(rel: Path, text: str) -> list[Problem]:
    """R7: every relative link names a file that exists and, with an anchor, a heading in it.

    Links inside fenced code blocks and inline code spans are skipped: a document
    that *documents* the convention quotes an example anchor, and an example is
    not a live link.
    """
    problems: list[Problem] = []
    for number, line in prose_lines(text):
        for match in LINK_RE.finditer(INLINE_CODE_RE.sub("", line)):
            problem = check_link(rel, number, match.group(1))
            if problem is not None:
                problems.append(problem)
    return problems


# --- R9 — no control characters ---

# C0 controls and DEL, except tab, line feed and carriage return: a CRLF working
# copy is the editor's business, and git normalises it on commit.
CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def check_control_characters(rel: Path, text: str) -> list[Problem]:
    """R9: no control characters in a Python or Markdown file.

    They are invisible in an editor and in a diff, and no linter reports them. The
    usual source is a script that writes LaTeX through a string that reads escapes,
    such as Python in a shell heredoc, so ``\\alpha``, ``\\beta`` and ``\\frac``
    land in the file as BEL, BS and FF.
    """
    problems: list[Problem] = []
    for number, line in enumerate(text.split("\n"), start=1):
        match = CONTROL_RE.search(line)
        if match:
            problems.append(
                Problem(
                    rel,
                    number,
                    "R9 control",
                    f"control character U+{ord(match.group()):04X} at column {match.start() + 1}.",
                    "type the backslash the character replaced (\\a for BEL, \\b for BS, "
                    "\\f for FF), or delete it.",
                )
            )
    return problems


# --- The repeats report: what to cut, never a failure ---

# A worked number (one with a decimal point; a setting such as 256 chirps may recur) has one
# home in the prose. The `text` block under its example is fenced and not counted, so a second
# prose line is a repeat (write.md rule 11).
REPEATED_ON_LINES = 2
LONG_SENTENCE_WORDS = 40  # write.md rule 3
NUMBER_RE = re.compile(r"(?<![\w.])\d+\.\d+(?![\w.])")
LINK_TARGET_RE = re.compile(r"\]\([^)]*\)")
MATH_RE = re.compile(r"\$[^$]+\$")
LIST_ITEM_RE = re.compile(r"^\s*(?:[-*+]|\d+\.)\s+")
SENTENCE_END_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"“(*`$\[])")


def counted_lines(text: str) -> Iterator[tuple[int, str]]:
    """Prose lines outside code fences and display maths, with link targets dropped."""
    in_maths = False
    for number, line in prose_lines(text):
        stripped = line.strip()
        if stripped.startswith("$$"):
            # A one-line display ($$ … $$) opens and closes on the same line.
            if not (len(stripped) > 2 and stripped.endswith("$$")):
                in_maths = not in_maths
            continue
        if not in_maths:
            yield number, LINK_TARGET_RE.sub("]", line)


def repeated_numbers(text: str) -> dict[str, list[int]]:
    """Each worked number that sits on more than one prose or table line."""
    lines_of: dict[str, list[int]] = {}
    for number, line in counted_lines(text):
        for value in dict.fromkeys(NUMBER_RE.findall(line)):
            lines_of.setdefault(value, []).append(number)
    return {value: lines for value, lines in lines_of.items() if len(lines) >= REPEATED_ON_LINES}


def sentences(text: str) -> Iterator[tuple[int, str]]:
    """Each prose sentence with the line it starts on; headings and tables hold none.

    A paragraph ends at a blank line, a heading, a table row or a new list item.
    """
    paragraph: list[tuple[int, str]] = []
    for number, line in counted_lines(text):
        stripped = line.strip()
        is_prose = bool(stripped) and not stripped.startswith(("#", "|"))
        if paragraph and (not is_prose or LIST_ITEM_RE.match(line)):
            yield from split_sentences(paragraph)
            paragraph = []
        if is_prose:
            paragraph.append((number, LIST_ITEM_RE.sub("", stripped)))
    if paragraph:
        yield from split_sentences(paragraph)


def split_sentences(paragraph: list[tuple[int, str]]) -> Iterator[tuple[int, str]]:
    """One paragraph's sentences, each with the line it starts on."""
    joined = ""
    starts: list[tuple[int, int]] = []  # (offset in joined, line number)
    for number, line in paragraph:
        starts.append((len(joined), number))
        joined += line + " "
    offset = 0
    for sentence in SENTENCE_END_RE.split(joined.strip()):
        start = joined.find(sentence, offset)
        offset = start + len(sentence)
        yield max(number for at, number in starts if at <= start), sentence


def word_count(sentence: str) -> int:
    """Words in a sentence, an inline formula counting as one."""
    return len(MATH_RE.sub("x", sentence).split())


def aside_count(sentence: str) -> int:
    """Asides in parentheses, outside code and formulas."""
    return MATH_RE.sub("", INLINE_CODE_RE.sub("", sentence)).count("(")


def render_repeats(path: Path, text: str) -> str:
    """The report for one file: its length, then each list with the lines to look at."""
    numbers = repeated_numbers(text)
    found = list(sentences(text))
    long = [(n, s) for n, s in found if word_count(s) > LONG_SENTENCE_WORDS]
    asides = [(n, s) for n, s in found if aside_count(s) >= 2]
    out = [f"{path}: {len(text.splitlines())} lines"]
    out.append(f"  numbers on {REPEATED_ON_LINES} or more lines: {len(numbers)}")
    out += [f"    {value}: lines {', '.join(map(str, lines))}" for value, lines in numbers.items()]
    out.append(f"  sentences over {LONG_SENTENCE_WORDS} words: {len(long)}")
    out += [f"    l.{n} ({word_count(s)} words): {s[:70]}…" for n, s in long]
    out.append(f"  sentences with two or more asides: {len(asides)}")
    out += [f"    l.{n}: {s[:70]}…" for n, s in asides]
    return "\n".join(out)


def check_file(rel: Path) -> list[Problem]:
    """Run every rule against one repository-relative path."""
    path = REPO / rel
    if rel.suffix not in {".md", ".py"} or not path.is_file():
        return []
    text = path.read_text(encoding="utf-8")
    problems = check_control_characters(rel, text)
    if rel.suffix == ".md":
        problems += check_markdown_anchors(rel, text)
    return problems


def git_paths() -> list[Path]:
    """Return every tracked repository-relative path, unquoted."""
    out = subprocess.run(
        ["git", "ls-files", "-z"], capture_output=True, encoding="utf-8", check=True, cwd=REPO
    ).stdout
    return [Path(name) for name in out.split("\0") if name]


def main(argv: list[str] | None = None) -> int:
    """Check every tracked file and report violations, or report what to cut."""
    parser = argparse.ArgumentParser(description="Check the text conventions R7 and R9.")
    parser.add_argument(
        "--repeats", nargs="+", type=Path, metavar="FILE", help="report what to cut; never fails"
    )
    args = parser.parse_args(argv)
    if args.repeats:
        for path in args.repeats:
            print(render_repeats(path, path.read_text(encoding="utf-8")))
        return 0
    problems = [problem for rel in git_paths() for problem in check_file(rel)]
    if problems:
        print("\n\033[0;31m\033[1m✗ blocked:\033[0m text convention violations\n")
        for problem in problems:
            print(problem.render())
            print()
        return 1
    print("✓ text conventions")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
