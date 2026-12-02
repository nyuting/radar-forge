# Testing and numerics

Numerical code does not crash when it is wrong; it returns a plausible number. pytest runs with
`--strict-markers` and `--import-mode=importlib`, and every warning but a `DeprecationWarning`
is an error (`pyproject.toml`, `[tool.pytest.ini_options]`).

## 1. Where tests live

`tests/` mirrors `src/radar_forge/`: one test module per library module at the top level
(`test_radar.py`, `test_propagation.py`, `test_signal.py`, `test_dsp.py`, `test_detection.py`,
`test_clustering.py`, `test_constants.py`), `tests/tracking/` for the tracking package, and
`tests/scripts/` for `scripts/` and the checkers in `readability/`. The modules that run a
scenario (`scenario`, `pipeline`, `verify`, `figures`) are tested end to end by
`test_pipeline.py`, `test_scenarios.py` (each shipped scenario against its `[verify]` table) and
`tests/scripts/test_run_scenario.py`. Package-wide checks are in `test_conventions.py`, budgets
in `test_performance.py`. A test name states the property: `test_inverse_fourth_power_scaling`,
not `test_received_power_2`. Fixtures live in the `conftest.py` of the directory that uses them.

## 2. What a test checks against

Best first:

1. **Closed form**: a target on an exact bin, a null at a computable angle, 12 dB per 4× range.
2. **Independent re-derivation** of the textbook expression in the test, citing it. Two of our
   own implementations that share a core are not independent: keep one test against an
   independent reference. Code implementing a cited reference reproduces one of its worked
   examples.
3. **Invariants**: Parseval, linearity, symmetry, monotonicity (good with `hypothesis`).
4. **Golden data**, last: it proves behaviour did not change, never that it is right.
   - **Only where no analytic truth exists**, and only in `tests/data/golden/`; the pre-commit
     hook blocks binary arrays elsewhere.
   - **Small**: kilobytes, not megabytes; a derived statistic (peak position, detection count)
     over a raw array.
   - **Recreated from a seed** by `uv run python scripts/regen_golden.py`, which writes
     `fingerprints.csv`. Regenerating it is a behaviour change with its own commit.
   - **Slow configs**: a config too costly for three scans in the fast suite is listed in that
     script's `FAST_SCANS`, which sets the scans it runs unmarked and is fingerprinted over (0:
     slow tier only); its three scans then run under `slow`.

## 3. Writing a test

- **Compare floats with a tolerance you can justify.** Never `==`: use
  `np.testing.assert_allclose` with `rtol` (and `atol` near zero) and a comment saying why:
  about `1e-12` for a few float64 operations, `1e-10`…`1e-8` for an FFT round trip or linear
  algebra, `1e-6` for an iterative estimator. Near a null `rtol` means nothing: assert the null
  is far below the peak.
- **Give a Monte Carlo statistic a confidence interval**, not a tolerance, and size the run from
  the error it must detect (about 100 expected events). Example: the design Pfa lies inside the
  Clopper–Pearson interval of the measured rate.
- **Never loosen a tolerance or change a seed to pass.** With a fixed seed a test always passes
  or always fails, so a new failure means the code changed: find out why. A tolerance change is
  justified in the commit body.
- **Seed once, in a fixture.** Every draw comes from one `np.random.default_rng(20260911)` made
  in a fixture. Fixtures build and do not assert, and are named for the scenario ("nominal
  77 GHz front end", not `params1`). Tests write only under `tmp_path`.
- **Use `hypothesis` when a property holds over a domain**, bounded to physically sensible
  values.
- **A regression test goes in first** and fails for the right reason before the fix.

## 4. Running the suite

| Marker | Meaning |
| :--- | :--- |
| `slow` | Over about a second. Excluded by `make test-fast` and the pre-push hook; CI runs it |
| `gpu` | Needs a CUDA/Metal device |
| `raytracing` | Needs an optional backend; use `pytest.importorskip` |
| `benchmark` | Performance regression, not correctness |

A slow test says why in its docstring or a comment above the marker. If tests share an expensive
module-scoped fixture, mark them all, or the fixture still runs in the fast suite. Find
candidates with `uv run pytest -m "not slow" --durations=20`.

`make cov` reports coverage; there is no threshold. Use it to find questions. What must hold:
every public function has a test against known-correct values, every error a function raises is
triggered, and every edge case in `Notes` is tested.

## 5. Judging a test

A reviewer asks these of each test, and a writer asks them first.

### 5.1 What earns a place

1. **It names the bug it catches**, in one docstring sentence.
2. **It is the cheapest test that catches it**: deterministic before Monte Carlo, unit before
   pipeline.
3. **It tests our code**, not NumPy's FFT or SciPy's `chi2.ppf`.
4. **It fits the budget**: unmarked tests run in well under a second.
5. **Its setup makes physical sense**: plausible targets and radar parameters that could coexist,
   a window suited to what is measured, an unfolding test whose target actually folds.

Not tests: whole-curve reproductions (notebooks), two-target resolution demos, features that do
not exist yet.

### 5.2 Ways a test passes for the wrong reason

- Symmetric inputs hide an asymmetric bug: make the gains, coordinates or delays unequal.
- The assertion runs over an empty set (`np.all([])` is `True`): assert it is non-empty.
- The bound is looser than the bug: assert the exact bin, the closed-form value.
- The identity holds by construction: compare with something that shares no code.
- Two quantities coincide in the fixture (`time_s = arange(n)` is the scan index).
- The geometry makes the effect vanish: choose one where it is large.
- Only "something happened" is asserted: assert the data, with non-default arguments.

Break the behaviour on purpose and check that the test goes red.

### 5.3 Pruning a suite

Each test is **sound** (keep), **redundant** (a kept test catches its bug, or it tests NumPy:
delete), **weak** (unconvincing setup or assertion: rewrite) or **wrong** (asserts something
untrue: fix, and say what it hid). Every deletion names its survivor; coverage of `src/` does not
drop; a sample of deletions is checked by breaking what they guarded.

## 6. Radar-domain checks

What each stage's tests check, in the order of the chain, with the modules that hold them. A
check marked *No test yet* is wanted, not made.

### 6.1 Front end and IQ synthesis (`test_signal.py`, `test_propagation.py`)

LFM slope K = B/T_p (catches a missing ½ in the phase). Thermal noise variance k_B·T·F·B, half
per I and Q, in a χ² interval. Swerling cases by KS test against the right χ² degrees of
freedom. The amplifier's distortion is what its Bussgang gain leaves (`test_clutter.py`).
*No test yet:* the normalised ambiguity function peaks at 1 at the origin and has unit volume
∫∫|χ|² dτ df for any waveform (Moyal); a Doppler shift f_d moves an LFM's compressed peak by
f_d·T_p/B in delay, its sign set by the sweep direction.

### 6.2 Range-Doppler map (`test_dsp.py`, `test_pipeline.py`)

A target on an exact bin lands in that range and Doppler bin, with f_d = −Ṙ_b/λ (Ṙ_b positive
receding, 2ṙ monostatic) and its sign. Window sidelobes and processing loss per Harris (1978).
An LFM compresses with a −13.3 dB first sidelobe; the −3 dB width of an unweighted response is
about 0.886/B in delay, 0.886·c/(2B) in slant range; c/(2B) is the peak-to-first-null spacing
(both double on the map's bistatic range axis). MTI nulls zero Doppler and the blind speeds at
k·PRF. A folded target lands where `fold_range_rate_mps` says, and a dual-PRF pair unfolds a
rate neither burst resolves. Code on a circular axis is tested a fraction of a bin inside the
edge and across it, not only on a bin centre. *No test yet:* compression gain B·T_p minus the
window's loss.

### 6.3 Clutter cancellation (`test_clutter.py`)

The batched least-squares fit equals least squares on the explicit delay basis, and its residual
is orthogonal to every basis column; Wiener–SMI matches it up to edge terms. The Doppler notch
follows the Dirichlet kernel, and the cancellation bound holds when the taps stop short of the
far clutter.

### 6.4 Range migration (`test_migration.py`)

The keystoned peak matches the Radon–Fourier oracle; the second-order keystone straightens a
quadratic range history; the fold-factor search finds the fold of an ambiguous target.

### 6.5 Sub-bin estimates and direction of arrival (`test_datachip.py`, `test_doa.py`)

Parabolic interpolation is biased by up to a fifth of a bin, while Aboutanios–Mulgrew reaches
the Cramér–Rao bound (CRB). The one-source CRB is its closed form, and subspace estimates are
unbiased and near it. Root-MUSIC and ESPRIT find one noiseless source exactly; Smith's
resolution limit holds at four separations and phases. *No test yet:* a conventional beam gains
N in white noise; the minimum-variance distortionless (MVDR) beam's output
signal-to-interference-plus-noise ratio (SINR) against one interferer matches its closed form.

### 6.6 Detection (`test_detection.py`)

The design Pfa lies inside the Clopper–Pearson interval of the measured rate
(`assert_rate_consistent_with_design`), also at the map's clipped edge. Greatest-of suppresses
false alarms at a clutter edge; the order-statistic factor satisfies Rohling's product form;
clusters form across a wrapped axis. *No test yet:*

- **CFAR loss**: cell-averaging Pd for Swerling 1 against Pd = (1 + α/(N(1+SNR)))^(−N).
- **Pd against SNR, Swerling 0–4**: Monte Carlo inside the exact curve (needs a Pd function).
- **A learned detector**, once one exists: it holds its Pfa on noise only and stays finite
  across −20 to +40 dB SNR; "Pd no worse than classical" is a `benchmark`.

### 6.7 Coordinates and measurements (`test_coordinates.py`, `tracking/test_measurement.py`)

ENU is a rigid motion of ECEF, so distances are kept; the range-azimuth conversion round trips.
Analytic Jacobians match a central difference. The debiased spherical seed has the moments of the
true position given the measurement (`tracking/test_tracker.py`).

### 6.8 Tracking (`tests/tracking/`)

NEES and NIS summed over N runs lie inside the 99.9 % χ² interval, for every estimator, and the
covariance stays symmetric positive definite. A gate accepts the fraction it claims;
confirmation comes on exactly the M-th hit and deletion on the last miss. JPDA with certain
detection and disjoint gates is the Kalman filter; Murty ranks assignments as enumeration does.
GOSPA meets its closed forms (a missed truth costs c/√2), and trajectory GOSPA charges one switch
per change of partner. The IMM is consistent and switches to its turn mode.
`spec/tracker-001.md` is the authority. *No test yet:* the M-of-N confirmation probability is
the binomial sum over Pd, and the false-track rate the same over Pfa; a constant-velocity filter
settles to the α–β gains of its tracking index (Kalata 1984).

### 6.9 End to end (`test_scenarios.py`, `test_pipeline.py`)

Each shipped scenario passes its `[verify]` table over its whole window, including the geometry
stage's predicted SNR, and three scans match the golden fingerprint. *No test yet:* a point
target's measured SNR on the map is the radar equation times B·T·N minus the window's loss, over
a noise level of the per-sample noise times the window's noise gain; Pd at one SNR point against
an exact form (Swerling 1, one pulse: Pd = Pfa^(1/(1+SNR))).
