"""Tests for readability/check_code.py: one or more per live rule, R1, R2, R4-R6, R8, R10-R13."""

from __future__ import annotations

import ast
import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "readability" / "check_code.py"


def _load_script() -> ModuleType:
    # readability/ is developer tooling, not an installed package, so it is loaded by
    # path rather than imported.
    spec = importlib.util.spec_from_file_location("check_code", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


checker = _load_script()
LIBRARY_FILE = Path("src/radar_forge/x.py")


def _rules(problems: list) -> list[str]:
    return [problem.rule for problem in problems]


def _nodes(source: str) -> list[ast.AST]:
    return list(ast.walk(ast.parse(source)))


@pytest.mark.parametrize(
    "name", ["setup.py", "tox.ini", "requirements.txt", "requirements-test.txt"]
)
def test_a_root_config_file_outside_pyproject_is_flagged(name: str) -> None:
    """Catches R1 letting a tool's own config file split the configuration."""
    assert _rules(checker.check_path_rules(Path(name))) == ["R1 toml"]


def test_a_nested_file_with_a_config_name_is_not_flagged() -> None:
    """Catches R1 rejecting a fixture that only shares a name with a config file."""
    assert checker.check_path_rules(Path("tests/data/setup.py")) == []


@pytest.mark.parametrize("name", ["plot.png", "model.pkl", "demo.ipynb"])
def test_a_non_python_file_in_the_package_is_flagged(name: str) -> None:
    """Catches R2 letting an image, pickle or notebook into the import package."""
    assert _rules(checker.check_path_rules(Path("src/radar_forge") / name)) == ["R2 layout"]


def test_package_data_is_not_flagged() -> None:
    """Catches R2 rejecting ``py.typed``, which marks the package as typed."""
    assert checker.check_path_rules(Path("src/radar_forge/py.typed")) == []


CANONICAL_CONSTANTS = {"SPEED_OF_LIGHT_MPS", "BOLTZMANN_JPK"}


@pytest.mark.parametrize(
    ("line", "n_findings"),
    [
        ("delay_s = 2 * range_m / 3e8", 1),
        # A rebinding to the exact value is two findings: the name and the literal.
        ("SPEED_OF_LIGHT_MPS = 299_792_458.0", 2),
        ("k = 1.38e-23", 1),
    ],
)
def test_a_constant_literal_or_rebinding_is_flagged(line: str, n_findings: int) -> None:
    """Catches R4 missing an approximate c, a second definition, or a rounded Boltzmann."""
    problems = checker.check_constants(_nodes(line), LIBRARY_FILE, CANONICAL_CONSTANTS)
    assert _rules(problems) == ["R4 constants"] * n_findings


def test_the_constants_module_may_define_constants() -> None:
    """Catches R4 rejecting the one module the constants belong in."""
    nodes = _nodes("SPEED_OF_LIGHT_MPS = 299_792_458.0")
    assert checker.check_constants(nodes, checker.CONSTANTS_MODULE, CANONICAL_CONSTANTS) == []


def _r5_rules(parameter: str) -> list[str]:
    nodes = _nodes(f"def f({parameter}: float) -> float:\n    return {parameter}\n")
    return _rules(checker.check_units(nodes, LIBRARY_FILE))


@pytest.mark.parametrize("parameter", ["range", "gain_tx", "snr"])
def test_a_parameter_with_no_unit_is_flagged(parameter: str) -> None:
    """Catches R5 passing a qualified bare name such as ``gain_tx`` (linear or dB?)."""
    assert _r5_rules(parameter) == ["R5 units"]


@pytest.mark.parametrize(
    "parameter",
    [
        "range_m",
        "gain_tx_dbi",
        "snr_linear",
        "n_pulses",
        "doppler_rate_hzps",
        "range_acceleration_mps2",
    ],
)
def test_a_parameter_with_a_unit_or_a_count_is_not_flagged(parameter: str) -> None:
    """Catches R5 rejecting a suffixed quantity or an ``n_`` count."""
    assert _r5_rules(parameter) == []


def _r6_rules(source: str) -> list[str]:
    return _rules(checker.check_broadcast(_nodes(source), LIBRARY_FILE, source.splitlines()))


@pytest.mark.parametrize("call", ["np.tile(a, 3)", "np.repeat(a, 3, axis=0)"])
def test_tile_and_repeat_are_flagged(call: str) -> None:
    """Catches R6 letting a materialised copy stand in for broadcasting."""
    assert _r6_rules(f"b = {call}\n") == ["R6 broadcast"]


def test_broadcast_to_is_not_flagged() -> None:
    """Catches R6 flagging ``np.broadcast_to``, which returns a view: the fix, not the fault."""
    assert _r6_rules("b = np.broadcast_to(a, (4, 3))\n") == []


@pytest.mark.parametrize("on_line_above", [True, False])
def test_a_broadcast_exempt_comment_satisfies_r6(on_line_above: bool) -> None:
    """Catches R6 ignoring a justification, whether above the call or on its line."""
    reason = "# broadcast-exempt: a scatter needs one marker per point"
    call = "b = np.repeat(a, 3)"
    source = f"{reason}\n{call}\n" if on_line_above else f"{call}  {reason}\n"
    assert _r6_rules(source) == []


def _r8_lines(source: str) -> list[int]:
    problems = checker.check_comment_style(LIBRARY_FILE, source.splitlines())
    assert all(problem.rule == "R8 comments" for problem in problems)
    return [problem.line for problem in problems]


def test_hash_banner_comment_is_flagged() -> None:
    source = "x = 1\n##########################\ny = 2\n"
    assert _r8_lines(source) == [2]


def test_indented_hash_banner_comment_is_flagged() -> None:
    source = "def f() -> None:\n    ############\n    pass\n"
    assert _r8_lines(source) == [2]


def test_inputs_comment_is_flagged() -> None:
    source = "def f(range_m: float) -> float:\n    # Inputs: range_m\n    return range_m\n"
    assert _r8_lines(source) == [2]


def test_outputs_comment_is_flagged() -> None:
    source = "def f(range_m: float) -> float:\n    #Outputs: the range\n    return range_m\n"
    assert _r8_lines(source) == [2]


def test_dashed_section_header_is_not_flagged() -> None:
    header = "# " + "-" * 75 + " #"
    source = f"{header}\n# R1 — configuration lives in TOML\n{header}\nx = 1\n"
    assert _r8_lines(source) == []


def test_ordinary_comment_is_not_flagged() -> None:
    source = "# asarray rather than array: callers pass an ndarray in a hot loop.\nx = 1\n"
    assert _r8_lines(source) == []


def test_hashes_inside_a_string_are_not_flagged() -> None:
    source = 'LINE = "##########"\nDOC = """\n# Inputs: not a comment\n"""\n'
    assert _r8_lines(source) == []


@pytest.mark.slow  # over a second: parses every tracked file
def test_every_tracked_python_file_passes_r8() -> None:
    problems = [
        problem
        for rel in checker.git_paths(staged=False)
        if rel.suffix == ".py" and (REPO_ROOT / rel).is_file()
        for problem in checker.check_comment_style(
            rel, (REPO_ROOT / rel).read_text(encoding="utf-8").splitlines()
        )
    ]
    assert problems == []


LIBRARY_MODULE = Path("src/radar_forge/pipeline.py")
HOT_PATH_MODULE = Path("src/radar_forge/x.py")


def _blocking(problems: list) -> list[bool]:
    return [problem.blocking for problem in problems]


@pytest.mark.parametrize(
    ("n_lines", "expected"),
    [(500, []), (501, [False]), (800, [False]), (801, [True])],
)
def test_module_length_warns_past_500_and_fails_past_800(n_lines: int, expected: list) -> None:
    """Catches an off-by-one at either limit, or a warning that blocks the commit."""
    assert _blocking(checker.check_module_length(LIBRARY_MODULE, n_lines)) == expected


def test_tests_and_markdown_have_no_length_limit() -> None:
    assert checker.check_module_length(Path("tests/tracking/test_x.py"), 5_000) == []
    assert checker.check_module_length(Path("src/radar_forge/x.md"), 5_000) == []


def _r11_lines(source: str, rel: Path = HOT_PATH_MODULE) -> list[int]:
    problems = checker.check_hot_path(_nodes(source), rel)
    assert all(problem.rule == "R11 hot path" for problem in problems)
    return [problem.line for problem in problems]


@pytest.mark.parametrize(
    "line",
    [
        "print(x)",
        "import logging",
        "import logging.handlers",
        "from logging import getLogger",
        "t = time.perf_counter()",
        "t = time.time()",
        "from time import perf_counter",
        "f = open(path)",
        "path.write_text(x)",
        "Path(p).write_bytes(x)",
    ],
)
def test_the_hot_path_rejects_io_logging_and_timing(line: str) -> None:
    assert _r11_lines(f"x = 1\n{line}\n") == [2]


def test_the_hot_path_allows_warnings_and_non_clock_time_names() -> None:
    """Catches R11 rejecting warnings.warn, which code.md asks for, or any `.time` attribute."""
    source = "import warnings\nwarnings.warn(msg, stacklevel=2)\nt = state.time_s\nimport time\n"
    assert _r11_lines(source) == []


@pytest.mark.parametrize(
    "name",
    [
        "scenario.py",
        "pipeline.py",
        "verify/stepper.py",
        "figures.py",
        "verify/__init__.py",
        "verify/chain.py",
        "verify/scenario_007/doa.py",
    ],
)
def test_r11_spares_the_modules_that_run_a_scenario(name: str) -> None:
    assert _r11_lines("print(x)\n", Path("src/radar_forge") / name) == []


def test_r11_covers_the_tracking_package_and_spares_scripts() -> None:
    assert _r11_lines("print(x)\n", Path("src/radar_forge/tracking/x.py")) == [1]
    assert _r11_lines("print(x)\n", Path("scripts/x.py")) == []


def _r12_lines(source: str, rel: Path = LIBRARY_MODULE) -> list[int]:
    problems = checker.check_errstate(_nodes(source), rel, source.splitlines())
    assert all(problem.rule == "R12 errstate" for problem in problems)
    return [problem.line for problem in problems]


@pytest.mark.parametrize(
    "line",
    ['with np.errstate(divide="ignore"):\n    y = 1 / x', 'np.seterr(all="ignore")'],
)
def test_silencing_floating_point_warnings_is_flagged(line: str) -> None:
    assert _r12_lines(f"x = 1\n{line}\n") == [2]


@pytest.mark.parametrize("on_line_above", [True, False])
def test_an_errstate_exempt_comment_satisfies_r12(on_line_above: bool) -> None:
    reason = "# errstate-exempt: forward scatter gives an infinite resolution"
    call = 'with np.errstate(divide="ignore"):'
    source = f"{reason}\n{call}\n" if on_line_above else f"{call}  {reason}\n"
    assert _r12_lines(source + "    y = 1 / x\n") == []


def test_an_empty_exempt_comment_does_not_satisfy_r12() -> None:
    assert _r12_lines('with np.errstate(all="ignore"):  # errstate-exempt:\n    y = 1\n') == [1]


def test_measure_counts_each_line_once_by_kind_and_finds_helpers_called_once() -> None:
    source = (
        '"""Module."""\n'
        "\n"
        "# why\n"
        "def f(x):\n"
        '    """Twice\n'
        '    lines."""\n'
        "    return _once(x) + _twice(x) + _twice(x)\n"
        "def _once(x):\n"
        "    return x\n"
        "def _twice(x):\n"
        "    return x\n"
    )
    counts = checker.measure(source)
    assert counts == {
        "lines": 11,
        "docstring": 3,
        "comment": 1,
        "blank": 1,
        "code": 6,
        "helpers": 2,
        "helpers_called_once": 1,
    }


PAGE_DOCSTRING = (
    '"""Module.\n\nThe guide page is ``docs/user-guide/04-range-doppler-processing.md``.\n"""\n'
)


def _r13(source: str, rel: Path = LIBRARY_FILE) -> list[str]:
    return _rules(checker.check_page_named(ast.parse(source), rel))


def test_a_public_module_naming_its_page_passes_r13() -> None:
    assert _r13(PAGE_DOCSTRING) == []


@pytest.mark.parametrize(
    "docstring",
    [
        '"""Module, no page."""\n',
        '"""Module.\n\nThe page is ``docs/user-guide/99-nothing.md``.\n"""\n',
    ],
    ids=["no page", "a page that does not exist"],
)
def test_a_public_module_without_a_real_page_is_flagged_by_r13(docstring: str) -> None:
    assert _r13(docstring) == ["R13 page"]


def test_r13_spares_a_private_module() -> None:
    assert _r13('"""Private."""\n', Path("src/radar_forge/_x.py")) == []


def test_a_listed_module_waits_without_a_page_and_is_flagged_once_it_names_one() -> None:
    listed = next(iter(checker.NO_PAGE))
    assert _r13('"""Module, no page yet."""\n', listed) == []
    assert _r13(PAGE_DOCSTRING, listed) == ["R13 page"]


def test_r13_flags_a_listed_module_that_is_not_tracked() -> None:
    assert checker.check_no_page_listed(list(checker.NO_PAGE)) == []
    assert len(checker.check_no_page_listed([])) == len(checker.NO_PAGE)
