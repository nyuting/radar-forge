"""Tests for readability/check_text.py: at least one per live rule, R7 and R9, and the report."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "readability" / "check_text.py"


def _load_script() -> ModuleType:
    # readability/ is developer tooling, not an installed package, so it is loaded by
    # path rather than imported.
    spec = importlib.util.spec_from_file_location("check_text", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


checker = _load_script()

LIBRARY_FILE = Path("src/radar_forge/x.py")


def test_a_dead_in_file_anchor_is_flagged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Catches R7 passing a jump link whose heading was renamed, or checking a quoted example."""
    text = "# Title\n\nSee [ok](#title) and [gone](#old-heading).\n\n```\n[x](#quoted)\n```\n"
    (tmp_path / "doc.md").write_text(text, encoding="utf-8")
    monkeypatch.setattr(checker, "REPO", tmp_path)
    problems = checker.check_markdown_anchors(Path("doc.md"), text)
    assert [(problem.rule, problem.line) for problem in problems] == [("R7 anchor", 3)]


def test_a_link_into_another_file_is_checked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Catches R7 passing a pointer whose file was moved or whose heading was renamed."""
    (tmp_path / "other.md").write_text("# Other\n\n## 3. Naming\n", encoding="utf-8")
    text = (
        "# Title\n\n"
        "See [naming](other.md#3-naming) and [the site](https://example.org/x.md#y).\n"
        "See [gone](moved.md#3-naming).\n"
        "See [renamed](other.md#3-names).\n"
    )
    (tmp_path / "doc.md").write_text(text, encoding="utf-8")
    monkeypatch.setattr(checker, "REPO", tmp_path)
    problems = checker.check_markdown_anchors(Path("doc.md"), text)
    assert [(problem.rule, problem.line) for problem in problems] == [
        ("R7 link", 4),
        ("R7 anchor", 5),
    ]


def _r9_lines(text: str) -> list[int]:
    problems = checker.check_control_characters(LIBRARY_FILE, text)
    assert all(problem.rule == "R9 control" for problem in problems)
    return [problem.line for problem in problems]


def test_a_bel_written_in_place_of_backslash_alpha_is_flagged() -> None:
    """Catches the BEL that lands in a file when a tool writes ``\\alpha`` through an escape."""
    # The source as cd568eb found it: "\a" here is the BEL byte itself.
    source = 'def f() -> None:\n    r"""Weight W0 = \alpha^2."""\n'
    assert _r9_lines(source) == [2]


@pytest.mark.parametrize("character", ["\b", "\f", "\x00", "\x1b", "\x7f"])
def test_other_control_characters_are_flagged(character: str) -> None:
    """Catches a pattern that stops at BEL and lets backspace, form feed or ESC through."""
    assert _r9_lines(f"x = 1\ny = '{character}'\n") == [2]


def test_tab_and_crlf_are_not_flagged() -> None:
    """Catches R9 rejecting a CRLF working copy, or a tab in a Markdown code block."""
    assert _r9_lines("x = 1\r\n\ty = 2\r\n") == []


@pytest.mark.parametrize(
    ("heading", "slug"),
    [
        # Each space becomes a hyphen, so the two around a dropped dash give two hyphens.
        ("F1 — `FrameResult` was returned", "f1--frameresult-was-returned"),
        ("13. Migration from today's code", "13-migration-from-todays-code"),
    ],
)
def test_a_heading_slugs_the_way_github_does(heading: str, slug: str) -> None:
    """Catches a slug that collapses space runs, so R7 passes links GitHub cannot follow."""
    assert checker.heading_slug(heading) == slug


def test_a_repeated_heading_is_reached_with_a_numbered_suffix() -> None:
    """Catches R7 rejecting ``#notes-1``, GitHub's anchor for a file's second ``Notes``."""
    assert checker.heading_slugs(["Notes", "Notes", "Notes"]) == {"notes", "notes-1", "notes-2"}


# --- The repeats report ---


def test_a_worked_number_said_twice_is_listed_and_its_output_block_is_not() -> None:
    """Catches the report counting a tested output as a repeat, or missing a restated result."""
    text = (
        "The gate is 8.81 wide.\n\n| Gate | 8.81 |\n\n"
        "```text\n8.81\n```\n\n"
        "A setting of 256 chirps recurs: 256 chirps. Once only: 3.5 dB.\n"
    )
    assert checker.repeated_numbers(text) == {"8.81": [1, 3]}


def test_a_sentence_over_forty_words_is_listed_with_its_first_line() -> None:
    """Catches a long sentence that wraps over lines being missed, or reported at its last line."""
    first_half = " ".join(["Word"] + ["word"] * 19)
    second_half = " ".join(["word"] * 21) + "."
    text = f"# Title\n\nShort one. {first_half}\n{second_half}\n\n- A list item.\n"
    found = [
        (line, checker.word_count(sentence))
        for line, sentence in checker.sentences(text)
        if checker.word_count(sentence) > checker.LONG_SENTENCE_WORDS
    ]
    assert found == [(3, 41)]


def test_two_asides_are_counted_but_a_link_code_or_formula_is_not() -> None:
    """Catches the report taking a link target, a call in code or a formula for an aside."""
    text = "One (a) and two (b). See [it](x.md#y), `f(x)` and $g(t)$ (once).\n"
    counts = [checker.aside_count(sentence) for _, sentence in checker.sentences(text)]
    assert counts == [2, 1]


def test_the_report_never_fails(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Catches the report blocking a commit: it lists what to cut and always exits 0."""
    page = tmp_path / "page.md"
    page.write_text("It is 1.5 m. Again 1.5 m.\n\nAnd 1.5 m.\n", encoding="utf-8")
    assert checker.main(["--repeats", str(page)]) == 0
    assert "1.5: lines 1, 3" in capsys.readouterr().out
