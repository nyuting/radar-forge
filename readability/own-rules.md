# radar-forge's own rules

What holds in radar-forge and nowhere else, read with [the project file](project.md). Each
section adds to the readability plugin's rule of the same name, or replaces it where it says so.

## Units

The `unit-suffix` check reads parameter names. The rest is judgement:

1. **Linear internally, decibels only at the API boundary**, and the converted name says `_db*`.
   Convert with `radar_forge.units`: `power_to_db` and `db_to_power` for a power,
   `amplitude_to_db` and `db_to_amplitude` for an amplitude; never an inline `10 ** (x / 10)`.
   This holds in `src/` and on the guide pages; a test may write the conversion inline, as an
   independent check of `radar_forge.units`.
2. **Radians internally.** A constructor may take `_deg` for convenience and converts on its
   first line.
3. **Locals follow the same rule.** The check reads only parameters; review checks the rest.
4. **The docstring states the unit**, including linear or dB, as `received_power_w` does.

Suffixes: `_m _m2 _s _hz _rad _deg _w _dbm _dbw _db _dbi _dbsm _mps _k _linear _norm _bins
_samples`, the rates `_mps2 _hzps _radps`, and the scaled forms the check knows
(`readability-code --help`). Counts are `n_`-prefixed. To add a constant, give it `Final`, a
docstring with its source and an `__all__` entry, and add its near-miss approximations to
`literals` in `pyproject.toml`'s `[tool.readability.code.constants]`.

## Data layout and array names

The cube is `(n_pulses, n_samples)`: slow time on axis 0 (becomes Doppler), fast time on axis 1
(becomes range); extra channels go last. A *pulse* is one slow-time sample on both paths, one
chirp of an FMCW burst included. An array that crosses a function boundary is named for its
domains, fast axis first: `data_ftst` (raw baseband), `data_rfst` (after range compression),
`data_rv` (the range-Doppler map). `img` and `img_db` are for display only; never feed one back
into a detector. Files on disk use the layout in [data-001](../spec/data-001-formats.md).

## Spelling

British spelling (`normalise`, `behaviour`, `visualisation`, `licence` as a noun) in names,
docs, comments and commits, except a name that mirrors an outside API (matplotlib's `color=`),
a quotation, or a released name that renaming would break. Say why in a comment if not obvious.

## Circular axes

Doppler is always a circle; range is one when returns come from beyond one repetition interval;
so is azimuth. The whole width before a value folds is its *period*, `*_period_*` in a name
(prose may say span). Declare it once where the axis is made (`Coordinate.period`,
`RangeDopplerProduct.range_period_m`) and apply it where values are consumed (`wrap`,
`CoordinateLayout.residual`). Never pad, roll or `np.interp` across the edge. Convert an index to a
value with the axis's own formula, so a fractional index wraps. Keep a fold half-open (`x % p` can
round to `p`). Average angles about a nearby reference, not as unit vectors. Unwrap a history
before fitting a slope to it.

## Errors

- **Shared guards** are in `radar_forge._validation`. The one module of bare formulas is
  `propagation` (`received_power_w`, `doppler_shift_hz`): they check nothing, as its module
  docstring says, and their callers guard.
- **A reading may be absent**: a beat, a folded range, a detection's rate may be NaN.
- **Replaces python.md's rule on `rng`:** an `rng` is a `numpy.random.Generator`, and a seed is
  a `TypeError`; a signal generator may take `rng=None` for no noise, and says so.
- **An error leaves the state as it was**: `Tracker.process` is the example.

## Docstrings

- **References** are cited as Richards, *Fundamentals of Radar Signal Processing*, 2nd ed.;
  the function cites the section and its subject (Richards [1]_, §2.2.1, the range equation).
  One symbol per quantity: the notation table's.
- **Markdown maths is read on GitHub**, which refuses some macros and shows an error in place of
  the equation. Write `\mathrm{atan2}`, not `\operatorname{atan2}`
  (`tests/test_conventions.py` checks every tracked page).
- `tests/test_conventions.py` also checks that every module defines `__all__`, takes `ArrayLike`
  and returns `NDArray`, and that every doctest runs.

## Tests

- **Layout.** `tests/` mirrors `src/radar_forge/`: `tests/tracking/` for the tracking package,
  `tests/scripts/` for `scripts/`. The modules that run a scenario (`scenario`, `pipeline`,
  `verify`, `figures`) are tested end to end by `test_pipeline.py`, `test_scenarios.py` (each
  shipped scenario against its `[verify]` table) and `tests/scripts/test_run_scenario.py`.
  Package-wide checks are in `test_conventions.py`, budgets in `test_performance.py`.
- **Golden data** lives only in `tests/data/golden/`; the pre-commit hook blocks binary arrays
  elsewhere. `uv run python scripts/regen_golden.py` recreates it from a seed and writes
  `fingerprints.csv`; regenerating it is a behaviour change with its own commit. A config too
  costly for three scans in the fast suite is listed in that script's `FAST_SCANS`, which sets
  the scans it runs unmarked and is fingerprinted over (0: slow tier only); its three scans
  then run under `slow`.
- **The seed** is `np.random.default_rng(20260911)`, made in a fixture.
- **Markers:**

  | Marker | Meaning |
  | :--- | :--- |
  | `slow` | Over about a second. Excluded by `make test-fast` and the pre-push hook; CI runs it |
  | `gpu` | Needs a CUDA/Metal device |
  | `raytracing` | Needs an optional backend; use `pytest.importorskip` |
  | `benchmark` | Performance regression, not correctness |

  A slow test says why in its docstring or a comment above the marker. If tests share an
  expensive module-scoped fixture, mark them all, or the fixture still runs in the fast suite.
- **Coverage**: `make cov` reports it; there is no threshold.

## What each stage's tests check

The properties a new test in each stage keeps, in the order of the chain. The test names say
what exists; the last list says what is wanted.

### Front end and IQ synthesis (`test_signal.py`, `test_propagation.py`)

- **Chirp:** LFM slope K = B/T_p (catches a missing ½ in the phase).
- **Thermal noise:** variance k_B·T·F·B, half per I and Q, inside a χ² interval.
- **Swerling cases:** a KS test against the right χ² degrees of freedom.
- **Amplifier:** its distortion is what its Bussgang gain leaves (`test_clutter.py`).
- **Ambiguity function:** 1 at the origin and nowhere larger; an LFM's ridge has slope B/T.

### Range-Doppler map (`test_dsp.py`, `test_pipeline.py`)

- **Bin and sign:** a target on an exact bin lands there, with f_d = −Ṙ_b/λ (Ṙ_b positive
  receding, 2ṙ monostatic).
- **Windows:** sidelobes and processing loss per Harris (1978).
- **Compression:** −13.3 dB first sidelobe; −3 dB width 0.886/B in delay; first null at
  c/(2B) in slant range (both double on the bistatic range axis).
- **MTI:** nulls at zero Doppler and at the blind speeds k·PRF.
- **Folding:** a folded target lands where `fold_range_rate_mps` says; a dual-PRF pair unfolds
  a rate neither burst resolves.
- **Circular axes:** tested a fraction of a bin inside the edge and across it, not only on a
  bin centre.

### Clutter cancellation (`test_clutter.py`)

- **Least squares:** the batched fit equals the fit on the explicit delay basis, and its
  residual is orthogonal to every column; Wiener-SMI matches it up to edge terms.
- **Notch and bound:** the Doppler notch follows the Dirichlet kernel; the cancellation bound
  holds when the taps stop short of the far clutter.

### Range migration (`test_migration.py`)

- **Oracles:** the keystoned peak matches the Radon-Fourier oracle; the second-order keystone
  straightens a quadratic range history; the fold-factor search finds an ambiguous target's fold.

### Sub-bin estimates and direction of arrival (`test_datachip.py`, `test_doa.py`)

- **Sub-bin:** parabolic interpolation is biased by up to 0.23 of a bin; Aboutanios-Mulgrew
  reaches the Cramér-Rao bound (CRB).
- **DOA:** the one-source CRB is its closed form; subspace estimates are unbiased and near it;
  root-MUSIC and ESPRIT find one noiseless source exactly; Smith's resolution limit holds at
  four separations and phases.

### Detection (`test_detection.py`)

- **False alarms:** the design Pfa lies inside the Clopper-Pearson interval of the measured
  rate (`assert_rate_consistent_with_design`), also at the map's clipped edge.
- **CFAR variants:** greatest-of suppresses false alarms at a clutter edge; the
  order-statistic factor satisfies Rohling's product form.
- **Clusters** form across a wrapped axis.

### Coordinates and measurements (`test_coordinates.py`, `tracking/test_measurement.py`)

- **Frames:** ENU is a rigid motion of ECEF, so distances are kept; range-azimuth round trips.
- **Jacobians:** analytic ones match a central difference.
- **Seeds:** the debiased spherical seed has the moments of the true position given the
  measurement (`tracking/test_tracker.py`).

### Tracking (`tests/tracking/`)

`spec/tracker-001.md` is the authority.

- **Consistency:** NEES and NIS summed over N runs lie inside the 99.9 % χ² interval, for every
  estimator; the covariance stays symmetric positive definite.
- **Gates and lifecycle:** a gate accepts the fraction it claims; confirmation comes on exactly
  the M-th hit, deletion on the last miss.
- **Association:** JPDA with certain detection and disjoint gates is the Kalman filter; Murty
  ranks assignments as enumeration does.
- **Metrics:** GOSPA meets its closed forms (a missed truth costs c/√2); trajectory GOSPA
  charges one switch per change of partner.
- **IMM:** consistent, and switches to its turn mode.

### End to end (`test_scenarios.py`, `test_pipeline.py`)

- **Scenarios:** each shipped scenario passes its `[verify]` table over its whole window,
  including the geometry stage's predicted SNR.
- **Golden:** three scans match the golden fingerprint.

### Wanted, not yet written

- **Ambiguity function:** unit volume ∫∫|χ|² dτ df for any waveform (Moyal).
- **Compression gain:** B·T_p less the window's loss.
- **Beams:** a conventional beam gains N in white noise; the minimum-variance distortionless
  (MVDR) beam's signal-to-interference-plus-noise ratio against one interferer matches its
  closed form.
- **CFAR loss:** cell-averaging Pd for Swerling 1 against Pd = (1 + α/(N(1+SNR)))^(−N).
- **Pd against SNR, Swerling 0-4:** Monte Carlo inside the exact curve (needs a Pd function).
- **A learned detector**, once one exists: it holds its Pfa on noise only and stays finite
  from −20 to +40 dB SNR; "Pd no worse than classical" is a `benchmark`.
- **Tracking:** the M-of-N confirmation probability is the binomial sum over Pd, and the
  false-track rate the same over Pfa; a constant-velocity filter settles to the α-β gains of
  its tracking index (Kalata 1984).
- **End to end:** a point target's SNR on the map is the radar equation times B·T·N less the
  window's loss, over the per-sample noise times the window's noise gain; Pd at one SNR point
  against an exact form (Swerling 1, one pulse: Pd = Pfa^(1/(1+SNR))).

## Branches

One per worktree: `git worktree add ../radar-forge-<name> <branch>`, then `uv sync` the extras
there. The pre-push hook blocks a direct push to `main`.
