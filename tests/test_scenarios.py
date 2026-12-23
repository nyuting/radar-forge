"""Every shipped scenario passes its own ``[verify]`` table and reproduces its fingerprint.

Three scans of each ``config/*.toml`` run through every stage it names, unmarked; the whole
window is ``slow``. A config in ``scripts/regen_golden.py``'s ``FAST_SCANS`` runs that many
scans unmarked instead, and its three are ``slow`` (0: it runs only ``slow``). The checks are
the scenario's acceptance criteria, re-derived for bistatic range and rate in each file's
comments. The fingerprint is golden data (the readability plugin's ``test.md``, "What a test
checks against"): it proves the short run's numbers did not move, not that they are right.
"""

from __future__ import annotations

import csv
import dataclasses
import importlib.util
import math
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from radar_forge import verify
from radar_forge.dsp import fold_range_rate_mps
from radar_forge.scenario import Scenario, load_scenario, truth_geometry

REPO = Path(__file__).resolve().parents[1]
CONFIGS = sorted((REPO / "config").glob("*.toml"))
GOLDEN = REPO / "tests" / "data" / "golden" / "fingerprints.csv"
GUIDE = REPO / "docs" / "user-guide"
S1 = REPO / "config" / "scenario_001_fmcw_low_prf.toml"


def _load_golden_script() -> ModuleType:
    # scripts/ is developer tooling, not an installed package, so it is loaded by path.
    spec = importlib.util.spec_from_file_location(
        "regen_golden", REPO / "scripts" / "regen_golden.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


regen_golden = _load_golden_script()
FAST_SCANS: dict[str, int] = regen_golden.FAST_SCANS
# Each config's first run: unmarked unless its fast scans are 0.
SHORT_RUNS = [
    pytest.param(
        path, id=path.stem, marks=[pytest.mark.slow] if FAST_SCANS.get(path.stem) == 0 else []
    )
    for path in CONFIGS
]


# rtol 1e-9 holds a value computed the same way; an error is a difference of nearly equal
# numbers (a measured rate less the truth's), so the platform's FFT round-off, 1e-15 of each,
# can be 1e-8 of the difference. Each unit also gets an absolute tolerance far below anything
# physical: a micrometre a second against the 0.12 m/s rate bin of S1 (scenario_001_fmcw_low_prf), a
# millimetre against its 150 m range bin, a micro-decibel. Counts, indices and fractions stay exact.
ABSOLUTE_TOLERANCE = {"_mps": 1e-6, "_m": 1e-3, "_db": 1e-6, "_dbw": 1e-6}


def _atol(key: str) -> float:
    return next((atol for unit, atol in ABSOLUTE_TOLERANCE.items() if key.endswith(unit)), 0.0)


def _golden() -> dict[str, dict[str, float]]:
    with GOLDEN.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return {row.pop("scenario"): {k: float(v) for k, v in row.items()} for row in rows}


@pytest.fixture(scope="module", params=SHORT_RUNS)
def short_run(request, tmp_path_factory):
    """A config's fingerprinted scans (three, or its fast scans) through its stages."""
    path = request.param
    out_dir = tmp_path_factory.mktemp(path.stem)
    n_scans = regen_golden.fingerprint_scans(path.stem)
    return path.stem, verify.run(
        load_scenario(path), n_scans=n_scans, out_dir=out_dir, render=False
    )


def test_three_scans_pass_every_check_they_reach(short_run):
    """The stages run, and the checks a three-scan run can judge all pass."""
    _, report = short_run
    assert report.checks, "the scenario's [verify] table checks nothing"
    assert not report.failures


def test_three_scans_match_the_golden_fingerprint(short_run):
    """Regression: the three-scan numbers equal those of scripts/regen_golden.py."""
    name, report = short_run
    golden = _golden()
    assert name in golden, f"no fingerprint for {name}: run scripts/regen_golden.py"
    expected = golden[name]
    measured = {key: report.values.get(key, math.nan) for key in expected}
    mismatched = {
        key: (measured[key], value)
        for key, value in expected.items()
        if not np.isclose(measured[key], value, rtol=1e-9, atol=_atol(key), equal_nan=True)
    }
    assert not mismatched, (
        f"{name} moved (measured, golden): {mismatched}. If the change is intended, run "
        "`uv run python scripts/regen_golden.py`, review the diff and commit it on its own."
    )


def test_every_scenario_has_a_fingerprint():
    """A new config file gets a golden row, and a deleted one loses it."""
    assert set(_golden()) == {path.stem for path in CONFIGS}


# Slow: a config whose fast run is shorter runs its three scans here, 5 to 10 s each.
@pytest.mark.slow
@pytest.mark.parametrize(
    "path",
    [path for path in CONFIGS if FAST_SCANS.get(path.stem)],
    ids=[path.stem for path in CONFIGS if FAST_SCANS.get(path.stem)],
)
def test_three_scans_of_a_shortened_config_pass_every_check(path, tmp_path):
    """The three scans the fast suite skips for a config listed in FAST_SCANS."""
    report = verify.run(load_scenario(path), n_scans=3, out_dir=tmp_path, render=False)
    assert report.checks
    assert not report.failures


# Slow: each window is 120 scans of synthesis, two FFTs and CFAR, 5 to 50 s a scenario.
@pytest.mark.slow
@pytest.mark.parametrize("path", CONFIGS, ids=[path.stem for path in CONFIGS])
def test_the_whole_window_passes_every_check(path, tmp_path):
    """The full window meets every criterion its [verify] table encodes."""
    report = verify.run(load_scenario(path), out_dir=tmp_path, render=False)
    assert report.checks
    assert not report.failures


# The guide's knobs: each page's "Try it in a scenario" changes one setting of S1 in a copy of
# its TOML and quotes what the run prints. Each test builds that radar in memory, runs scan 0,
# and checks the page still quotes the run's numbers, so a change that moves one fails here.


def _scan_0(scenario: Scenario, out_dir: Path) -> verify.Report:
    """Run scan 0 through the scenario's stages; a failed check returns the report."""
    try:
        return verify.run(scenario, n_scans=1, out_dir=out_dir, render=False)
    except verify.VerificationError as error:
        return error.report


def _assert_page_quotes(page: str, numbers: list[str]) -> None:
    """Assert a guide page quotes each number, its minus sign the page's U+2212."""
    text = (GUIDE / page).read_text(encoding="utf-8")
    missing = [n for n in numbers if n.replace("-", "\N{MINUS SIGN}") not in text]
    assert not missing, f"{page} no longer quotes {missing}: rerun its knob and update the page"


def test_page_1_lower_prf_shrinks_the_rate_period_and_keeps_the_range_period(tmp_path):
    """Page 1's knob, prf_hz = 800: the rate period and the folded rate move; the range stays."""
    s1 = load_scenario(S1)
    tx = s1.radar.transmitter
    slow = dataclasses.replace(s1.radar, transmitter=dataclasses.replace(tx, prf_hz=800.0))
    report = _scan_0(dataclasses.replace(s1, radars=(slow,)), tmp_path)
    assert not report.failures
    rate_mps = truth_geometry(s1)[0].bistatic_range_rate_mps[0]
    # The figure halves one site's rate: its crosshair, and the axis's half-width.
    shown_mps = [0.5 * fold_range_rate_mps(rate_mps, r.rate_period_mps) for r in (s1.radar, slow)]
    _assert_page_quotes(
        "01-radar-and-link-budget.md",
        [
            f"{report.values['rate_period_mps']:.4f}",
            f"{report.values['range_period_m']:.0f}",
            f"from {shown_mps[0]:.2f} to {shown_mps[1]:+.2f} m/s",
            f"from ±{s1.radar.rate_period_mps / 4:.2f} to ±{slow.rate_period_mps / 4:.2f} m/s",
        ],
    )


def test_page_3_lower_sample_rate_shrinks_the_range_period_and_wraps_the_beat(tmp_path):
    """Page 3's knob, sample_rate_hz = 2e5: the range period shrinks and the target wraps."""
    s1 = load_scenario(S1)
    rx = dataclasses.replace(s1.radar.receiver, sample_rate_hz=2.0e5)
    report = _scan_0(
        dataclasses.replace(s1, radars=(dataclasses.replace(s1.radar, receiver=rx),)), tmp_path
    )
    assert not report.failures
    values = report.values
    _assert_page_quotes(
        "03-waveforms-and-signals.md",
        [
            f"range_period_m = {values['range_period_m']:.1f}",
            f"rd_peak_range_index = {values['rd_peak_range_index']:.0f}",
            f"to {values['noise_power_per_sample_dbw']:.3f} dBW",
            f"stays {values['predicted_snr_db']:.4f}",
        ],
    )


def test_page_4_fewer_chirps_lower_the_peak_and_fail_the_snr_check(tmp_path):
    """Page 4's knob, n_pulses = 64: the peak, the noise floor and the predicted SNR fall."""
    s1 = load_scenario(S1)
    before = _scan_0(s1, tmp_path / "s1").values
    report = _scan_0(dataclasses.replace(s1, n_pulses_per_burst=(64,)), tmp_path / "s1_64")
    after = report.values
    assert [check.name for check in report.failures] == ["predicted_snr_db"]
    peak_drop_db = before["rd_peak_power_dbw"] - after["rd_peak_power_dbw"]
    floor_drop_db = before["rd_noise_floor_dbw"] - after["rd_noise_floor_dbw"]
    # The drop's parts: a quarter of the chirps, and the folded rate's offset from a 64-chirp bin.
    bin_mps = s1.radar.rate_period_mps / 64
    rate_mps = truth_geometry(s1)[0].bistatic_range_rate_mps[0]
    offset_bins = abs(fold_range_rate_mps(rate_mps, s1.radar.rate_period_mps)) / bin_mps
    fraction = offset_bins - np.round(offset_bins)
    straddle = np.abs(np.exp(2j * np.pi * fraction * np.arange(64) / 64).sum()) / 64
    straddle_loss_db = -20.0 * np.log10(straddle)
    parts_db = 20.0 * np.log10(4.0) + straddle_loss_db
    _assert_page_quotes(
        "04-range-doppler-processing.md",
        [
            f"{s1.radar.rate_period_mps / 64:.4f} m/s",
            f"peak {peak_drop_db:.2f} dB lower",
            f"{before['rd_peak_power_dbw']:.2f} → {after['rd_peak_power_dbw']:.2f} dBW",
            f"falls {floor_drop_db:.2f} dB",
            f"{before['rd_noise_floor_dbw']:.2f} → {after['rd_noise_floor_dbw']:.2f} dBW",
            f"predicts {after['predicted_snr_db']:.2f} dB",
            f"{bin_mps / 2.0 / np.sqrt(12.0):.4f} m/s",
            f"lies {offset_bins:.2f} of the wider",
            f"costs {straddle_loss_db:.2f} dB",
            f"add to {parts_db:.2f} dB",
            f"{parts_db - peak_drop_db:.1f} dB less",
        ],
    )
