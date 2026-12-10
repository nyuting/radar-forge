#!/usr/bin/env python3
"""Enforce the conventions of Python code that ruff and mypy cannot express.

This docstring is the canonical list of its rules; ``check_text.py`` beside it
holds R7 and R9, the rules for Markdown and text. ``readability/code.md`` and
``CLAUDE.md`` point here rather than restating them.

Pure standard library on purpose: the hooks and CI call it through ``uv run``,
but it must also run under any Python with no environment at all.

Rules
-----
R1  Configuration lives in TOML (``pyproject.toml`` only).
R2  The import package is Python under ``src/radar_forge/``.
R3  Retired: ruff D100 checks module docstrings. D100 skips private modules
    (``_validation.py``) on purpose: their underscore says nothing in them is
    public. Numbers are never reused.
R4  Physical constants are defined once, in ``constants.py``. No other file
    may bind those names, and their literal values may not appear elsewhere.
R5  A parameter whose first word is a physical quantity ends in a unit:
    ``range`` and ``gain_tx`` are rejected, ``range_m`` and ``gain_tx_dbi`` pass.
R6  ``np.tile``/``np.repeat`` used to fake broadcasting must carry a one-line
    justification. ``np.broadcast_to`` returns a view, so it is not flagged.
R8  Python comments carry no hash banners and no ``Inputs:``/``Outputs:``
    blocks; parameters and returns belong in the NumPy docstring.
R10 A Python module under ``src/``, ``scripts/`` or ``readability/`` warns past
    500 lines and fails past 800.
R11 Library modules do no I/O, logging or timing: no ``print``, ``open``,
    ``Path.write_*``, ``logging`` or ``time`` clocks. ``scenario``, ``pipeline``,
    ``figures`` and the ``verify`` package run a scenario or draw it, and may.
R12 ``np.errstate``/``np.seterr`` in ``src/`` carry ``# errstate-exempt: <reason>``.
R13 A public module under ``src/radar_forge/`` names its guide page
    (``docs/user-guide/NN-….md``) in its docstring, or is listed in ``NO_PAGE``
    with the page planned for it. A listed module that names its page, or no longer
    exists, fails too, so the table only shrinks (``readability/code.md``, "The page
    finds the code", rule 3).

Each failure prints the rule, the fix, and this docstring as where the rule is
documented; ``readability/code.md`` holds the judgement calls around them. A
warning (R10 between the two limits) is printed and does not block.

Usage
-----
    uv run python readability/check_code.py            # every tracked file
    uv run python readability/check_code.py --staged   # staged files only (hook)
    uv run python readability/check_code.py --measure FILE ...  # where the lines go
"""

from __future__ import annotations

import ast
import io
import re
import subprocess
import sys
import tokenize
from pathlib import Path
from typing import NamedTuple

REPO = Path(__file__).resolve().parent.parent
PKG = Path("src") / "radar_forge"
CONSTANTS_MODULE = PKG / "constants.py"
RULES_DOC = "the module docstring of readability/check_code.py"


class Problem(NamedTuple):
    """One convention violation, with the rule that caught it and the fix."""

    path: Path
    line: int
    rule: str
    message: str
    fix: str
    doc: str = RULES_DOC
    blocking: bool = True

    def render(self) -> str:
        loc = f"{self.path}:{self.line}" if self.line else str(self.path)
        return (
            f"  • {loc}\n"
            f"      [{self.rule}] {self.message}\n"
            f"      fix: {self.fix}\n"
            f"      see: {self.doc}"
        )


def is_justified(lineno: int, lines: list[str], pattern: re.Pattern[str]) -> bool:
    """Return True if line *lineno* (1-based) or the line above matches *pattern*."""
    window = lines[max(0, lineno - 2) : lineno]
    return any(pattern.search(line) for line in window)


def module_aliases(nodes: list[ast.AST], module: str) -> set[str]:
    """Return every local name bound to *module* by ``import module [as name]``."""
    return {
        alias.asname or alias.name
        for node in nodes
        if isinstance(node, ast.Import)
        for alias in node.names
        if alias.name == module
    }


# --- R1 and R2 — configuration lives in TOML; the import package is Python ---

BANNED_CONFIG = {
    "setup.py": "declare the build in pyproject.toml [build-system] / [project]",
    "setup.cfg": "move the settings into pyproject.toml",
    ".flake8": "linting is ruff, configured in [tool.ruff]",
    "tox.ini": "use the Makefile targets and the CI matrix",
    ".ruff.toml": "ruff config belongs in pyproject.toml [tool.ruff]",
    "ruff.toml": "ruff config belongs in pyproject.toml [tool.ruff]",
    "mypy.ini": "mypy config belongs in pyproject.toml [tool.mypy]",
    ".mypy.ini": "mypy config belongs in pyproject.toml [tool.mypy]",
    "pytest.ini": "pytest config belongs in pyproject.toml [tool.pytest.ini_options]",
}
# requirements.txt, requirements-dev.txt, requirements-test.txt and the like.
REQUIREMENTS_RE = re.compile(r"^requirements.*\.txt$")
REQUIREMENTS_FIX = (
    "dependencies go in pyproject.toml [project] or an [project.optional-dependencies] extra"
)
ALLOWED_PACKAGE_SUFFIXES = {".py", ".pyi", ".typed", ".json", ".toml", ".csv"}


def banned_config_fix(name: str) -> str | None:
    """Return the fix for a root config file outside pyproject.toml, or None if allowed."""
    if REQUIREMENTS_RE.match(name):
        return REQUIREMENTS_FIX
    return BANNED_CONFIG.get(name)


def check_path_rules(rel: Path) -> list[Problem]:
    """R1 and R2: file placement and configuration format."""
    problems: list[Problem] = []
    config_fix = banned_config_fix(rel.name) if len(rel.parts) == 1 else None
    if config_fix is not None:
        problems.append(
            Problem(rel, 0, "R1 toml", "configuration must live in pyproject.toml.", config_fix)
        )
    if rel.parts[:2] == PKG.parts and rel.suffix not in ALLOWED_PACKAGE_SUFFIXES:
        problems.append(
            Problem(
                rel,
                0,
                "R2 layout",
                f"'{rel.suffix}' files do not belong in the import package.",
                "notebooks go in docs/, data in tests/data/golden/, scripts in scripts/.",
            )
        )
    return problems


# --- R4 — constants are defined once ---

# Literal values that must only ever appear in constants.py, paired with
# the canonical name to import instead. Written as pairs rather than a dict
# because several spellings collapse to the same float (6_371_000.0 is 6.371e6),
# and the near-miss approximations are the ones worth catching.
CONSTANT_LITERALS: tuple[tuple[float, str], ...] = (
    (299_792_458.0, "SPEED_OF_LIGHT_MPS"),
    (3e8, "SPEED_OF_LIGHT_MPS"),
    (2.998e8, "SPEED_OF_LIGHT_MPS"),
    (2.997e8, "SPEED_OF_LIGHT_MPS"),
    (1.380_649e-23, "BOLTZMANN_JPK"),
    (1.38e-23, "BOLTZMANN_JPK"),
    (1.381e-23, "BOLTZMANN_JPK"),
    (6_371_000.0, "EARTH_RADIUS_M"),
    (6_378_137.0, "WGS84_SEMI_MAJOR_AXIS_M"),
    (298.257_223_563, "WGS84_FLATTENING"),
)


def canonical_constant_names() -> set[str]:
    """Return the names exported by constants.py, read from its ``__all__``."""
    source = REPO / CONSTANTS_MODULE
    if not source.is_file():
        return set()
    tree = ast.parse(source.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets
        ):
            return {
                elt.value
                for elt in getattr(node.value, "elts", [])
                if isinstance(elt, ast.Constant) and isinstance(elt.value, str)
            }
    return set()


def check_constants(nodes: list[ast.AST], rel: Path, canonical: set[str]) -> list[Problem]:
    """R4: constants are bound and valued only in constants.py."""
    if rel == CONSTANTS_MODULE:
        return []
    problems: list[Problem] = []

    for node in nodes:
        # Rebinding a canonical constant name anywhere else.
        targets: list[ast.expr] = []
        if isinstance(node, ast.Assign):
            targets = list(node.targets)
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
            targets = [node.target]
        for target in targets:
            name = None
            if isinstance(target, ast.Name):
                name = target.id
            elif isinstance(target, ast.Attribute):
                name = target.attr
            if name and name in canonical:
                problems.append(
                    Problem(
                        rel,
                        target.lineno,
                        "R4 constants",
                        f"'{name}' is defined in {CONSTANTS_MODULE.as_posix()}; "
                        f"assigning it here creates a second, divergent definition.",
                        f"import it instead: from radar_forge.constants import {name}",
                    )
                )

        # Hardcoding a constant's literal value.
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            value = float(node.value)
            for literal, canonical_name in CONSTANT_LITERALS:
                if value != literal:
                    continue
                fix = f"import it: from radar_forge.constants import {canonical_name}"
                if canonical_name == "SPEED_OF_LIGHT_MPS" and value != 299_792_458.0:
                    fix += (
                        " — and note this approximation is 0.07% high, 70 cm of range error at 1 km"
                    )
                problems.append(
                    Problem(
                        rel,
                        node.lineno,
                        "R4 constants",
                        f"the literal {node.value!r} is a physical constant.",
                        fix,
                    )
                )
                break
    return problems


# --- R5 — unit suffixes ---

# Bare physical-quantity names, mapped to the suffixes that would make them
# unambiguous. The point is that `gain` does not say linear-or-dB and `range`
# does not say metres-or-bins; both mistakes are silent.
BARE_UNIT_NAMES: dict[str, str] = {
    "range": "range_m (or range_bins)",
    "ranges": "ranges_m",
    "distance": "distance_m",
    "altitude": "altitude_m",
    "height": "height_m",
    "spacing": "spacing_m (or spacing_wavelengths)",
    "wavelength": "wavelength_m",
    "power": "power_w (or power_dbm)",
    # Dimensionless ratios are the worst offenders: nothing in the value says
    # whether 30 means 30x or 30 dB, so the suffix must say it.
    "gain": "gain_linear (or gain_dbi)",
    "loss": "loss_linear (or loss_db)",
    "snr": "snr_linear (or snr_db)",
    "efficiency": "efficiency_linear",
    "ratio": "ratio_linear (or ratio_db)",
    "rcs": "rcs_m2 (or rcs_dbsm)",
    "freq": "frequency_hz",
    "frequency": "frequency_hz",
    "bandwidth": "bandwidth_hz",
    "doppler": "doppler_hz (in m/s it is a range rate: range_rate_mps)",
    "time": "time_s",
    "duration": "duration_s",
    "delay": "delay_s",
    "pri": "pulse_repetition_interval_s",
    "prf": "prf_hz",
    "angle": "angle_rad (or angle_deg)",
    "azimuth": "azimuth_rad",
    "elevation": "elevation_rad",
    "theta": "theta_rad",
    "phi": "phi_rad",
    "beamwidth": "beamwidth_rad",
    "velocity": "velocity_mps",
    "speed": "speed_mps",
    "temperature": "temperature_k",
    "temp": "temperature_k",
    "phase": "phase_rad",
    "amplitude": "amplitude_v (or amplitude_norm)",
}

# A name is considered unit-bearing if it ends in one of these.
# fmt: off
UNIT_SUFFIXES = (
    "_m", "_m2", "_km", "_cm", "_mm", "_s", "_us", "_ns", "_ms", "_hz", "_khz", "_mhz", "_ghz",
    "_rad", "_deg", "_w", "_kw", "_mw", "_dbm", "_dbw", "_db", "_dbi", "_dbsm", "_mps", "_kmh",
    "_k", "_j", "_v", "_bins", "_samples", "_wavelengths", "_linear", "_norm",
    # Rates and their derivatives, as the code writes them.
    "_mps2", "_mps3", "_hzps", "_hzps2", "_radps", "_degps", "_radpm", "_rad2ps3", "_jpk",
)
# fmt: on


def has_unit_suffix(name: str) -> bool:
    """Return True if *name* ends in a recognised unit suffix."""
    lowered = name.lower().rstrip("_")
    return any(lowered.endswith(suffix) for suffix in UNIT_SUFFIXES)


def bare_stem(name: str) -> str | None:
    """Return the physical-quantity stem of *name* if it lacks a unit suffix.

    Matches the leading token so that qualifiers do not launder a bare name:
    ``gain_tx`` is as ambiguous as ``gain`` (30 or 30 dB?), while ``gain_tx_dbi``
    and ``range_m`` are both fine.
    """
    lowered = name.lower().strip("_")
    if has_unit_suffix(lowered):
        return None
    stem = lowered.split("_", 1)[0]
    return stem if stem in BARE_UNIT_NAMES else None


def check_units(nodes: list[ast.AST], rel: Path) -> list[Problem]:
    """R5: reject bare physical-quantity names in function signatures."""
    problems: list[Problem] = []
    for node in nodes:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        args = node.args
        every = [*args.posonlyargs, *args.args, *args.kwonlyargs]
        if args.vararg:
            every.append(args.vararg)
        if args.kwarg:
            every.append(args.kwarg)
        for arg in every:
            stem = bare_stem(arg.arg)
            if stem is None:
                continue
            problems.append(
                Problem(
                    rel,
                    arg.lineno,
                    "R5 units",
                    f"parameter '{arg.arg}' of {node.name}() is a physical quantity "
                    f"with no unit in its name.",
                    f"add the unit — for '{stem}' that is {BARE_UNIT_NAMES[stem]}. "
                    f"A bare name hides a dB/linear or metres/bins mix-up, and that "
                    f"fails silently: the array still has the right shape.",
                )
            )
    return problems


# --- R6 — broadcasting ---

BROADCAST_EXEMPT = re.compile(r"#\s*broadcast-exempt:\s*\S")
TILE_FUNCS = {"tile", "repeat"}


def check_broadcast(nodes: list[ast.AST], rel: Path, lines: list[str]) -> list[Problem]:
    """R6: np.tile/np.repeat needs a justification, since broadcasting is free."""
    problems: list[Problem] = []
    for node in nodes:
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if not (isinstance(func, ast.Attribute) and func.attr in TILE_FUNCS):
            continue
        if not (isinstance(func.value, ast.Name) and func.value.id in {"np", "numpy"}):
            continue
        if is_justified(node.lineno, lines, BROADCAST_EXEMPT):
            continue
        problems.append(
            Problem(
                rel,
                node.lineno,
                "R6 broadcast",
                f"np.{func.attr}() materialises a copy that broadcasting usually "
                f"makes unnecessary.",
                "rewrite using broadcasting (e.g. arr[:, None] * other), or keep it "
                "and justify with a comment:  # broadcast-exempt: <reason>",
            )
        )
    return problems


# --- R8 — comment style ---

# Ten or more leading hashes: a decorative banner. The section headers in this
# file ("# --- R8 — comment style ---") start "# " and so never match.
BANNER_RE = re.compile(r"^\s*#{10,}")
# An "Inputs:" / "Outputs:" comment block restates what the docstring's
# Parameters and Returns sections already say, and drifts from them.
IO_BLOCK_RE = re.compile(r"^\s*#\s*(Inputs|Outputs):")


def check_comment_style(rel: Path, lines: list[str]) -> list[Problem]:
    """R8: no hash banners and no Inputs/Outputs comment blocks.

    Uses ``tokenize`` so only real comments are inspected: a string or docstring
    that happens to contain ``##########`` is data, not a comment.
    """
    source = "\n".join(lines) + "\n"
    # Tokenizing is most of this checker's run time: skip a file with nothing to find.
    if not re.search(r"#{10,}|#\s*(Inputs|Outputs):", source):
        return []
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(source).readline))
    except (tokenize.TokenError, SyntaxError):  # ruff reports broken source
        return []

    problems: list[Problem] = []
    for token in tokens:
        if token.type != tokenize.COMMENT:
            continue
        line = token.start[0]
        if BANNER_RE.match(token.string):
            problems.append(
                Problem(
                    rel,
                    line,
                    "R8 comments",
                    "hash banner comment.",
                    "delete it; if the module needs sections, use a single "
                    "'# --- Section ---' line, as this checker's own source does.",
                )
            )
        elif IO_BLOCK_RE.match(token.string):
            problems.append(
                Problem(
                    rel,
                    line,
                    "R8 comments",
                    f"'{token.string.strip()}' comment documents parameters or returns.",
                    "move it into the NumPy docstring's Parameters/Returns sections "
                    "(code.md's Docstrings section); comments say why, not what "
                    "(code.md's Comments section).",
                )
            )
    return problems


# --- R10 — module length ---

MODULE_WARN_LINES = 500
MODULE_MAX_LINES = 800
LENGTH_SCOPE = {"src", "scripts", "readability"}


def check_module_length(rel: Path, n_lines: int) -> list[Problem]:
    """R10: a long module is a prompt to split it; a very long one must be split."""
    if rel.suffix != ".py" or rel.parts[0] not in LENGTH_SCOPE or n_lines <= MODULE_WARN_LINES:
        return []
    over_max = n_lines > MODULE_MAX_LINES
    limit = MODULE_MAX_LINES if over_max else MODULE_WARN_LINES
    return [
        Problem(
            rel,
            0,
            "R10 length",
            f"{n_lines} lines, over the {limit}-line limit.",
            "split it along the concepts it holds: one coherent concept per module.",
            blocking=over_max,
        )
    ]


# --- R11 — the hot path does no I/O, logging or timing ---

# The library modules that read a scenario, write a run or draw: they may do I/O.
OFF_HOT_PATH = frozenset(PKG / name for name in ("scenario.py", "pipeline.py", "figures.py"))
# The stepper and its stages print, check and write.
OFF_HOT_PATH_PACKAGES = frozenset({PKG / "verify"})
HOT_PATH_BUILTINS = {"print", "open"}
HOT_PATH_CLOCKS = {"time", "time_ns", "perf_counter", "perf_counter_ns", "monotonic"}
HOT_PATH_WRITES = {
    "write_text",
    "write_bytes",
    "write",
    "open",
    "save",
    "savetxt",
    "savez",
    "savez_compressed",
    "tofile",
}


def hot_path_offence(node: ast.AST, time_names: set[str]) -> str | None:
    """Name what *node* does that the hot path may not, or return None."""
    if isinstance(node, ast.Import):
        if any(alias.name.split(".")[0] == "logging" for alias in node.names):
            return "imports logging"
        return None
    if isinstance(node, ast.ImportFrom):
        root = (node.module or "").split(".")[0]
        if root == "logging":
            return "imports logging"
        if root == "time" and any(alias.name in HOT_PATH_CLOCKS for alias in node.names):
            return "imports a clock from time"
        return None
    if not isinstance(node, ast.Call):
        return None
    func = node.func
    if isinstance(func, ast.Name) and func.id in HOT_PATH_BUILTINS:
        return f"calls {func.id}()"
    if isinstance(func, ast.Attribute) and func.attr in HOT_PATH_WRITES:
        return f"calls .{func.attr}()"
    if (
        isinstance(func, ast.Attribute)
        and func.attr in HOT_PATH_CLOCKS
        and isinstance(func.value, ast.Name)
        and func.value.id in time_names
    ):
        return f"calls time.{func.attr}()"
    return None


def check_hot_path(nodes: list[ast.AST], rel: Path) -> list[Problem]:
    """R11: the library computes; the modules that run a scenario log, time and write."""
    if (
        rel.parts[: len(PKG.parts)] != PKG.parts
        or rel in OFF_HOT_PATH
        or any(package in rel.parents for package in OFF_HOT_PATH_PACKAGES)
    ):
        return []
    problems: list[Problem] = []
    time_names = module_aliases(nodes, "time") | {"time"}
    for node in nodes:
        offence = hot_path_offence(node, time_names)
        if offence is None:
            continue
        problems.append(
            Problem(
                rel,
                getattr(node, "lineno", 0),
                "R11 hot path",
                f"a hot-path module {offence}; it does no I/O, logging or timing.",
                "return the value and let a verify module or scripts/ print, log, "
                "time or write it. Tell the user about a recoverable problem with warnings.warn.",
            )
        )
    return problems


# --- R12 — floating-point warnings are not silenced without a reason ---

ERRSTATE_EXEMPT = re.compile(r"#\s*errstate-exempt:\s*\S")
ERRSTATE_FUNCS = {"errstate", "seterr"}


def check_errstate(nodes: list[ast.AST], rel: Path, lines: list[str]) -> list[Problem]:
    """R12: silencing a floating-point warning hides the next bug along with it."""
    numpy_names = module_aliases(nodes, "numpy") | {"np", "numpy"}
    bare_names = {
        alias.asname or alias.name
        for node in nodes
        if isinstance(node, ast.ImportFrom) and node.module == "numpy"
        for alias in node.names
        if alias.name in ERRSTATE_FUNCS
    }
    problems: list[Problem] = []
    for node in nodes:
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Attribute) and func.attr in ERRSTATE_FUNCS:
            if not (isinstance(func.value, ast.Name) and func.value.id in numpy_names):
                continue
            called = func.attr
        elif isinstance(func, ast.Name) and func.id in bare_names:
            called = func.id
        else:
            continue
        if is_justified(node.lineno, lines, ERRSTATE_EXEMPT):
            continue
        problems.append(
            Problem(
                rel,
                node.lineno,
                "R12 errstate",
                f"np.{called}() silences a floating-point warning with no stated reason.",
                "rearrange the maths, mask the case, or raise ValueError. If the NaN or inf "
                "is the documented answer, scope the narrowest category to one expression "
                "and add  # errstate-exempt: <reason>",
            )
        )
    return problems


# --- Measuring a module (lists, never fails) ---


def measure(source: str) -> dict[str, int]:
    """Count a module's lines by kind, and its private helpers called once.

    A line is docstring, comment (a comment alone on it), blank or code. A private
    helper is a ``def _name`` that is not a dunder; it is called once when its name
    is referenced once anywhere in the module.
    """
    tree = ast.parse(source)
    lines = source.splitlines()
    docstring_lines: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            first = node.body[0] if node.body else None
            if (
                isinstance(first, ast.Expr)
                and isinstance(first.value, ast.Constant)
                and isinstance(first.value.value, str)
            ):
                docstring_lines.update(range(first.lineno, (first.end_lineno or 0) + 1))
    counts = {"lines": len(lines), "docstring": 0, "comment": 0, "blank": 0, "code": 0}
    for number, line in enumerate(lines, start=1):
        kind = (
            "docstring"
            if number in docstring_lines
            else "blank"
            if not line.strip()
            else "comment"
            if line.lstrip().startswith("#")
            else "code"
        )
        counts[kind] += 1
    helpers = {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name.startswith("_")
        and not node.name.endswith("__")
    }
    references = [
        node.id if isinstance(node, ast.Name) else node.attr
        for node in ast.walk(tree)
        if isinstance(node, (ast.Name, ast.Attribute))
    ]
    counts["helpers"] = len(helpers)
    counts["helpers_called_once"] = sum(references.count(name) == 1 for name in helpers)
    return counts


def render_measure(path: Path, source: str) -> str:
    """Format ``measure`` for one file on one line."""
    counts = measure(source)
    return f"{path}: " + ", ".join(f"{key.replace('_', ' ')} {n}" for key, n in counts.items())


# --- R13 — a public module names its guide page ---

PAGE_PATH = re.compile(r"docs/user-guide/\d\d-[\w-]+\.md")
# The modules whose page is still to write or to point at, by the page planned for each
# ("none": the module follows from its name and says what it models instead).
_TRACKING_PAGE_06 = (
    "association clutter_map filters initiation lifecycle measurement metrics motion tracker"
)
NO_PAGE_BY_PAGE = {
    "05-detection": ("detection", "pipeline"),
    "06-tracking": ("scan_tracker", *(f"tracking/{m}" for m in _TRACKING_PAGE_06.split())),
    "07 range migration": ("migration", "verify/keystone"),
    "08 the data chip": ("datachip",),
    "09 leakage cancellation": ("clutter", "verify/leakage"),
    "10 the receive array": ("array",),
    "11 direction of arrival": ("doa", "verify/doa"),
    "12 the plot-level scene": ("plot_simulator", "trajectory"),
    "13 many targets": (
        "verify/multitarget",
        *(f"tracking/{m}" for m in ("imm", "hypotheses", "pmbm")),
    ),
    "none": ("clustering", "figures", "scenario", "settings", "verify/chain", "verify/stepper"),
}
NO_PAGE = {
    PKG / f"{module}.py": page for page, modules in NO_PAGE_BY_PAGE.items() for module in modules
}


def check_page_named(tree: ast.Module, rel: Path) -> list[Problem]:
    """R13: a public library module points at its guide page, or waits on the table."""
    if rel.name.startswith("_"):
        return []
    names_page = bool(PAGE_PATH.search(ast.get_docstring(tree) or ""))
    if rel in NO_PAGE and names_page:
        return [
            Problem(
                rel,
                1,
                "R13 page",
                f"names its guide page, yet NO_PAGE still lists it (planned: {NO_PAGE[rel]}).",
                "remove it from NO_PAGE_BY_PAGE in readability/check_code.py.",
            )
        ]
    if rel not in NO_PAGE and not names_page:
        return [
            Problem(
                rel,
                1,
                "R13 page",
                "its docstring names no guide page (docs/user-guide/NN-….md).",
                "add the page's path after the summary line (code.md, 'The page finds the "
                "code'), or list the module in NO_PAGE_BY_PAGE with the page planned for it.",
            )
        ]
    return []


def check_no_page_listed(paths: list[Path]) -> list[Problem]:
    """R13: every module on the table still exists, so a deletion shrinks the table."""
    tracked = set(paths)
    return [
        Problem(rel, 0, "R13 page", "is listed in NO_PAGE but is not tracked.", "remove it.")
        for rel in sorted(NO_PAGE)
        if rel not in tracked
    ]


# --- Running the rules ---


def check_file(rel: Path, canonical: set[str]) -> list[Problem]:
    """Run every rule against one repository-relative path."""
    problems = check_path_rules(rel)
    path = REPO / rel
    if rel.suffix != ".py" or not path.is_file():
        return problems

    # R8 and R10 apply to every tracked Python file; the other rules to the library only.
    source = path.read_text(encoding="utf-8")
    lines = source.splitlines()
    problems += check_comment_style(rel, lines)
    problems += check_module_length(rel, len(lines))
    if rel.parts[:2] != PKG.parts:
        return problems

    try:
        tree = ast.parse(source, filename=str(rel))
    except SyntaxError as exc:  # ruff reports these far better than we can
        return [*problems, Problem(rel, exc.lineno or 0, "syntax", str(exc.msg), "fix the syntax")]

    nodes = list(ast.walk(tree))
    problems += check_units(nodes, rel)
    problems += check_constants(nodes, rel, canonical)
    problems += check_broadcast(nodes, rel, lines)
    problems += check_hot_path(nodes, rel)
    problems += check_errstate(nodes, rel, lines)
    problems += check_page_named(tree, rel)
    return problems


def git_paths(staged: bool) -> list[Path]:
    """Return staged or tracked repository-relative paths."""
    cmd = (
        ["git", "diff", "--cached", "--name-only", "--diff-filter=ACM"]
        if staged
        else ["git", "ls-files"]
    )
    out = subprocess.run(cmd, capture_output=True, text=True, check=True, cwd=REPO).stdout
    return [Path(line) for line in out.splitlines() if line.strip()]


def main() -> int:
    """Check every relevant file and report violations."""
    if "--measure" in sys.argv[1:]:
        for name in sys.argv[sys.argv.index("--measure") + 1 :]:
            print(render_measure(Path(name), Path(name).read_text(encoding="utf-8")))
        return 0
    canonical = canonical_constant_names()
    staged = "--staged" in sys.argv[1:]
    paths = git_paths(staged=staged)
    problems: list[Problem] = [] if staged else check_no_page_listed(paths)
    for rel in paths:
        problems += check_file(rel, canonical)

    for problem in problems:
        if not problem.blocking:
            print(f"  warning [{problem.rule}] {problem.path}: {problem.message}")
    blocking = [problem for problem in problems if problem.blocking]
    if blocking:
        print("\n\033[0;31m\033[1m✗ blocked:\033[0m code convention violations\n")
        for problem in blocking:
            print(problem.render())
            print()
        return 1
    print("✓ code conventions")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
