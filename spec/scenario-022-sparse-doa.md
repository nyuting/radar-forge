# Scenario 022 — Sparse direction finding: one snapshot, off-grid sources, a sparse subset, the atomic norm and a weighted Toeplitz fit

## Read this first

This scenario finds two sources' directions, as **direction cosines** u (the cosine of the angle
from the array's axis), from one **snapshot** (one complex sample per channel) of scenario 006's
16-element line. **The problem:** on-grid methods read a spectrum at the points of a **grid** of
directions, so their error is at least the truth's distance to the grid, however strong the source.
**The idea:** penalise total amplitude, as a sparse grid fit does, but let each component take any
direction. The **atomic norm**, the least total amplitude of continuous-direction components that
build the snapshot, does this; it needs no grid and fills in missing elements.

Four runs of 200 **scans** (Monte Carlo trials) compare, on one data set, a **baseline**, a textbook
shortcut expected to miss by a stated amount, with the **current** method this spec builds. A
Cramér–Rao deviation is the least standard deviation an unbiased estimator can have; an efficient
estimator's root-mean-square error (RMSE) is 1 deviation.
- Sources between grid points (G1): the baseline, a sparse fit on a 64-point grid (the LASSO), is
  0.0125 and 0.0109 off in direction cosine, 10.1 and 7.07 deviations (0.0125/0.00123716; A9). The
  atomic norm is at the bound: its RMSE is 0.97 and 1.07 deviations; A10 accepts up to 1.5.
- A pair closer than the recovery theorems' proven separation (G2): the LASSO's RMSE is still 9.21
  and 7.8 deviations; the atomic norm resolves both at 1.19 deviations (A15).
- Half the elements missing (S1): noiseless, the atomic norm fills in the 8 missing samples to a
  relative error of 4.07e-13, a sparse fit on the grid (basis pursuit) to 0.0414 (A12–A14).
- A 256-snapshot covariance (T1): MUSIC (a subspace method) on the **sample covariance** (the
  snapshots' mean outer product) is the reference. On its **Toeplitz** (constant-diagonal) average,
  the baseline, MUSIC's RMSE is 4.22 times as large; on the current weighted fit, AML (asymptotic
  maximum likelihood), about 1.07–1.12 times (D98, A16).
- One pull request (PR) builds the grid methods, the atomic norm, AML, a constant waveform, the
  scoring stage and four configs, on 007's covariance helpers and 008's `[[source]]` scenes.

## 1. Status & Purpose

**Status: specified, not implemented.** Order 5–8 of `spec/architecture-002-packages.md` §4: after
specs 007 and 008, on the built Phase 5 clarity pass (`verify/`, `figures.py`, scans) and
architecture-002's `array/` and `adaptive/` packages. It uses scenario 006 (built: the array;
`estimate_doa` with IAA and SPICE, the iterative adaptive approach and sparse iterative
covariance-based estimation, and with deterministic maximum likelihood, ML; `crb_deterministic`);
008's snapshot-level scenes, which every scene here is (D35: `[snapshots]`, `[[source]]`), its
covariance kind `"toeplitz"` and its split of `array/doa.py` into `doa.py`, `spectra.py`,
`coarray.py` and `likelihood.py`; and 007's `adaptive/covariance.py`. §4.8 names each function
consumed. A stage is one step of a run (`[verify] stages`) that writes its own files. **Edges**
(§3.4): an unconverged atomic-norm solve raises; SBL (sparse Bayesian learning) records reaching its
500-iteration cap; the LASSO's behaviour at its cap is unspecified. AML without diagonal loading
raises below n snapshots, and the `"ast"` rule for the penalty weight τ above one snapshot.

**Words.** The LASSO (least absolute shrinkage and selection operator) is the ℓ1-penalised
least-squares fit on a grid; OMP, orthogonal matching pursuit. The atomic norm is a semidefinite
programme (SDP) over a Toeplitz matrix, solved by ADMM (alternating direction method of
multipliers). A pair is resolved when each sorted estimate lies within half the separation of its
sorted truth. A result is **numerical** where no cited theorem covers the case (G2: below the proven
separation; A1, A2: n = 16): it rests on simulation, and for A1 on the duality certificate. A
covariance kind, a label's prefix (`toeplitz_weighted_music`), names the covariance's preparation.

| Section | Where to go next |
| :--- | :--- |
| §1.1, §2 | Upstream sources, baseline or current; the array, the chain from TOML to files, the variants |
| §3 | Parameters, derived numbers, contracts, public names, output files |
| §4 | Decisions D95–D100, what is not built, the workstream boundary |
| §5, §6 | Build sequence with line counts; acceptance A1–A20 |

### 1.1 Upstream inspiration

| Upstream | What it is | What radar-forge takes | Licence | Baseline or current |
| :--- | :--- | :--- | :--- | :--- |
| Tang, Bhaskar, Shah & Recht [1] | Compressed sensing off the grid: the atomic norm as an SDP (Prop. 2.1, eq. (2.2)), the Vandermonde decomposition (Lemma 2.2), recovery from a random subset at separation 1/⌊(n−1)/4⌋ (Theorem 1.1), "numerical simulations ... suggest that the critical separation is actually 1/n" (Remark 1.2), completion (2.5)–(2.6), on-grid basis pursuit (5.1: least ℓ1 norm on a grid, the observed samples an exact constraint) | `atomic_norm_denoise` (exact completion at zero regularisation), `vandermonde_frequencies`; the separation labels of G1 and G2; basis pursuit as S1's baseline | paper (arXiv v3, opened) | **Current** |
| Bhaskar, Tang & Recht [2] | Atomic norm soft thresholding (AST): eq. (3.4); the regulariser (3.5); ADMM (Appendix E); the LASSO on an N-point grid (3.6)–(3.7) and its equivalence (3.8) | The ADMM of `atomic_norm_denoise`; `regularisation_parameter(method="ast")`; the grid LASSO with the same τ as G1's baseline | paper (arXiv v2, opened) | **Current**; its grid LASSO the **baseline** |
| Yang & Xie [3] | Multiple-snapshot atomic norm: (12), its SDP (14)–(15), separation and N ≥ 257 (Theorem 4) | The multiple-measurement-vector (MMV: several snapshots) lift, rescaled to [1]'s (§3.4); the statement that a 16-element MMV case is outside the proven regime | paper (arXiv v2, opened) | **Current** (MMV, numerical) |
| Li & Chi [16] | Multiple-snapshot AST off the grid: masked MMV AST (11); the ADMM of its full-observation case (22), Appendix E; the MMV τ (Theorem 3) | The precedent for the MMV ADMM (§3.4); its τ, the established alternative to the union bound | paper (arXiv, opened by this spec's method check) | **Current** (precedent) |
| Malioutov, Çetin & Willsky [4] | ℓ1-SVD: the ℓ2,1 problem (each grid point's ℓ2 norm across snapshots, summed) on the snapshots' signal subspace, from their singular value decomposition (SVD) | `l1_svd_spectrum` | paper, record only (not opened) | Baseline (on grid) |
| Gerstoft, Mecklenbräuker & Xenaki [5]; Wipf & Rao [6] through [5] | Sparse Bayesian learning: Table I, the model (12), the posterior mean (10), the fixed-point updates SBL, SBL1 and M-SBL (multiple-snapshot SBL), the noise estimate (26), the stop (28) | `sbl_spectrum(update=)` | [5] arXiv, opened; [6] not opened (its eq. (18) as [5] quotes it) | Baseline (on grid) |
| Li, Stoica & Li [7] | AML: asymptotic ML of a Hermitian Toeplitz covariance by the extended invariance principle; least squares weighted by the Fisher information matrix (FIM) (Theorem 1, eqs. (14)–(15)), closed form eq. (34), "not guaranteed to be positive semidefinite" (Remark 2); numerical study at M = 5, N = 256 (§V) | `adaptive/covariance.toeplitz_weighted_fit` | paper (opened; its equation bodies are images in the text layer, §3.4 says what was re-derived) | **Current** (in its regime) |
| Ottersten, Stoica & Roy [11] | COMET (covariance matching estimation technique) | Nothing: the fit built here is AML, and "COMET" does not occur in [7] | paper, record only | — |
| Yardibi et al. [8]; Stoica, Babu & Li [9] | IAA and SPICE, on one snapshot | The existing `iaa_spectrum`, `spice_spectrum` (006), refined as 006 refines them | papers (006) | Existing comparison |
| scikit-learn 1.9.1 [12] | `Lasso` (`(1/(2 n_samples))‖y − Xw‖² + α‖w‖₁`), `MultiTaskLasso` (ℓ2,1), `OrthogonalMatchingPursuit` (`tol` a squared residual norm), `ARDRegression` | The mapping λ = `n_samples`·α in a docstring; nothing imported (real-valued only; no page claims complex data) | BSD-3-Clause | Cross-check of vocabulary |
| doatools.py [13] | `GroupSparseEstimator` (ℓ2,1, after [4]), `SparseCovarianceMatching`; solved with cvxpy | Vocabulary; its "larger values ... more sparse, at the cost of increased biases" | MIT | Cross-check |
| YALL1 user's guide [14] | The L1/L2 model `‖x‖₁ + (1/2ρ)‖Ax − b‖²` | The mapping λ = ρ in a docstring | licence not seen: structure only | — |
| FastAST [15] (MATLAB); astlinespec | An ADMM solver for AST | Nothing beyond the idea that ADMM is the practical solver | FastAST MIT; astlinespec licence not seen: structure only | — |

---

## 2. Overview & Geometry

The array is scenario 006's: 16 elements on x, `element_spacing_wavelengths` 0.5, phase centre at
the origin. Directions are array-frame direction cosines `u = sin az cos el`, as in 006 and 008.
Every source is fixed; every scan draws new noise (G, S) or snapshots (T).

```
   G1, G2: all 16 elements, ONE snapshot (T1: 256)        S1: 8 of the 16, ONE snapshot
   o o o o o o o o o o o o o o o o                      o . . . o o o . o o . . o . . o
   0                             15                     0       4 5 6   8 9     12    15
   d = lambda/2 = 15.2955 mm; 0 to 15: 15 d = 0.22943 m  ends kept, six drawn (§3.1)
```

### 2.1 The chain

```
  config/scenario_022_<variant>.toml
     [receive_array] (006's line)  [[source]] u_x, snr_db, waveform, phase_rad
     [snapshots]  [scans]  [sparse_doa] | [snapshot_doa]
          |
  verify/snapshot_doa.py  x = A s + n (008 D35; + source waveform "constant")         WIDENED
          |
  sparse_doa stage (G1, G2, S1)                       snapshot_doa stage (T1, 008's)
          |                                                     |
  array/sparse.py   regularisation_parameter        NEW   adaptive/covariance.py
          |         lasso_spectrum, l1_svd_spectrum,        toeplitz_average (007)  UNCHANGED
          |         omp_spectrum, sbl_spectrum (grid)       toeplitz_weighted_fit   NEW
          |         atomic_norm_denoise ->                        |
          |         vandermonde_frequencies (gridless)    array/doa.py  kind
          |                                                 "toeplitz_weighted"    WIDENED
  array/doa.py      estimate_doa: iaa, spice, deterministic_ml (4096 grid)        UNCHANGED
  array/likelihood.py  crb_deterministic                                          UNCHANGED
          |                                                     |
  verify/sparse_doa.py  -> sparse_doa.csv, sparse_doa.png   NEW   snapshot_doa.csv, source_count.csv
  figures.py (figures/ after PR 7)  render_sparse_spectra      WIDENED
```

### 2.2 Variants, baseline and current

| Id, slug | Array, snapshots | Sources | Baseline (fails) | Current (succeeds) |
| :--- | :--- | :--- | :--- | :--- |
| **G1** `grid_mismatch` | 16-line, 1 | two constant sources, 0.685938 apart (above the proven bound) | `lasso_32`, `lasso_64`, `omp_64`, `sbl_64`: biased by the grid offset in every scan | `atomic_norm` at the bound; `iaa`, `spice`, `deterministic_ml` (existing) beside it |
| **G2** `close_pair` | 16-line, 1 | 0.1875 apart, **below** the proven bound: numerical regime | `lasso_64` biased | `atomic_norm` resolves (numerical) |
| **S1** `sparse_subset` | 8 of 16, 1 | G1's sources | basis pursuit / `lasso_64` on the subset: grid bias; the subset's own beam, sidelobes −6.92 dB | `atomic_norm` with the 8 missing samples left free: exact completion noiseless, resolved at 20 dB |
| **T1** `toeplitz_fit` | 16-line, K = 256: AML's regime, K ≫ n ([7] §V uses N = 256) | 008 C1's directions, uncorrelated, 10 dB each | `toeplitz_music` (007's average): 4.2 × the RMSE of MUSIC on the sample covariance | `toeplitz_weighted_music` (AML): about 1.07–1.12 × it (D98), never indefinite; plain `music` on the sample covariance is the reference both are measured against, in neither group |

---

## 3. Parameter Matrix

### 3.1 Array, sources, scans

| Parameter | Value | Source, why |
| :--- | :--- | :--- |
| `[receive_array]` | `geometry = "ula"`, `n_rx` 16, `element_spacing_wavelengths` 0.5 | 006's array (008 §3.1 keys) |
| `[snapshots] carrier_frequency_hz` | 9.8e9 (λ = 30.5911 mm) | 006 |
| `[snapshots] noise_power_w` | 1.0e-13 W per channel per snapshot | 008 §3.2: every result is scale-free |
| `[snapshots] n_snapshots` | G1, G2, S1: **1**; T1: **256** | one snapshot is the sparse case; T1 is AML's regime (§4.4) |
| `[[source]] waveform` | G1, G2, S1: `"constant"` (new): amplitude `√(snr·noise_power_w)·e^{j phase_rad}` in every snapshot; T1: `"gaussian"` (008's model, the default) | constant amplitudes make the deterministic CRB at the truth the reference |
| G1 | `u_x` −0.33125, `snr_db` 20.0, `phase_rad` 0; `u_x` +0.3546875, `snr_db` 18.061800 (amplitude 0.8), `phase_rad` 0.7 | 0.4 and 0.35 of a 64-grid step past grid points −11/32 and +11/32 (§3.3) |
| G2 | `u_x` 0.04375 and 0.23125, the same `snr_db` and phases | 1.4 and 7.4 64-grid steps: off every grid; 0.1875 apart (1.5/n in f; §3.3 says why not 1/n) |
| S1 | G1's sources; `[sparse_doa] observed_elements` = [0, 4, 5, 6, 8, 9, 12, 15] | ends kept, six of elements 1–14 drawn once by `default_rng([20261118, 23]).choice(np.arange(1, 15), 6, replace=False)`, sorted, and written into the TOML |
| T1 | `u_x` 0.100 and 0.225, `snr_db` 10.0 each, `waveform = "gaussian"` (independent) | 008 C1's directions, one Rayleigh width (the array's resolution, λ/(N d) = 0.125 in u) apart |
| `[scans]` | 200 scans (`duration_s` 200.0, `scan_period_s` 1.0) | 200 trials per Monte Carlo item, as 008 |
| `[scenario] seed` | 20261118 | scan s's generator `np.random.default_rng([seed, 23, s])` |

### 3.2 Processing (`[sparse_doa]`, and `[snapshot_doa]` for T1)

| Key | Value | Why |
| :--- | :--- | :--- |
| `grid_methods` | `["lasso", "omp", "sbl"]` | the on-grid family; each runs on every grid of `n_grids` and is labelled `<method>_<n_grid>`; G1's `omp_32` and `sbl_32` are written to `sparse_doa.csv` and not keyed (no prototype values) |
| `n_grids` | G1: [32, 64]; G2, S1: [64] | two grids; u in [−1, 1), `arange(n)·2/n − 1`, steps 0.0625 and 0.03125 |
| `gridless_methods` | `["atomic_norm"]` | |
| `reference_methods` | `["iaa", "spice", "deterministic_ml"]` | `estimate_doa` on `n_grid` 4096, refined (006, unchanged) |
| `n_sources` | 2 | given; counting is 008's |
| `regularisation` | `"ast"`: τ = `regularisation_parameter(n_observed, noise_power_w)` for AST and the LASSO alike | Bhaskar (3.5); [2] §3.4 uses the same τ on the grid; `noise_power_w` is the scene's (known noise) |
| `sbl_update` | `"m_sbl"` | the EM (expectation–maximisation) update, whose convergence [5] cites as proven |
| `admm_tolerance`, `n_admm_iterations`, `admm_rho` | 1e-6, 20 000, 1.0 | §4.1's cost line; non-convergence raises |
| T1 `[snapshot_doa] methods` | `["music", "toeplitz_music", "toeplitz_weighted_music"]`, `n_sources` 2 | 008's stage, the new kind |

### 3.3 Derived numbers

Every number is from the prototype, quoted verbatim, except τ's ratio to the mean dual norm at
n = 32 (1.6, re-measured as 1.593 over 40 000 draws) and T1's independent draw. Monte Carlo seeds
in the prototypes are `default_rng([20261118, 23, trial])` and, per case, offset trial streams.

**Grids and offsets**. G1's truths and the nearest grid point; noiseless, the LASSO's two peaks are
exactly those nearest points on all three grids:

| Grid | Step in u | Nearest points | Offsets |
| ---: | ---: | :--- | :--- |
| 32 | 0.0625 | −0.3125, 0.375 | 0.01875, 0.0203125 |
| 64 | 0.03125 | −0.34375, 0.34375 | 0.0125, 0.0109375 |
| 256 | 0.0078125 | −0.328125, 0.3515625 | 0.003125, 0.003125 |

CRB at the truth (`crb_deterministic`, one snapshot, `noise_power_w` 0.01 against unit amplitude):
standard deviations **0.00123716, 0.00154645**, so the 64-grid offsets are 10.1 and 7.07 of them.

**G1, 200 trials** (20 dB, τ = 1.368640; all resolved both in 200/200, 99 % [0.9739, 1]):

| Method | Bias | RMSE | RMSE / CRB | Largest error | Prototype cost a scan |
| :--- | :--- | :--- | :--- | ---: | ---: |
| `lasso_32` | **0.01875, 0.020313** | 0.01875, 0.020312 | 15.16, 13.13 | 0.020313 | 8.8 ms (44 it, 50 max) |
| `lasso_64` | **−0.0125, −0.010938** | 0.0125, 0.010937 | 10.1, 7.07 | 0.012500 | 23.6 ms (113, 143) |
| `lasso_256` | 0.000977, −0.000195 | 0.003623, 0.003787 | 2.93, 2.45 | 0.004688 | 1677.7 ms (1898, 5247) |
| `omp_64` | −0.012031, −0.010938 | 0.012617, 0.010937 | 10.2, 7.07 | 0.018750 | 0.9 ms |
| `sbl_64` (M-SBL) | −0.011875, −0.010781 | 0.012655, 0.011004 | 10.23, 7.12 | 0.020313 | 37.7 ms |
| `atomic_norm` | −0.000082, 0.000212 | 0.001204, 0.001653 | **0.97, 1.07** | 0.004153 | 1519.5 ms (1930, 2011) |
| `iaa` (4096) | −0.000038, 0.000317 | 0.001615, 0.002080 | 1.31, 1.35 | 0.008445 | 283.5 ms |
| `spice` (4096) | −0.000097, 0.000255 | 0.001652, 0.002235 | 1.33, 1.45 | 0.006572 | 377.7 ms |
| `deterministic_ml` | −0.000081, 0.000212 | 0.001191, 0.001629 | 0.96, 1.05 | 0.004090 | 152.8 ms |

The on-grid methods agree with one another and with the grid: on 64 points the LASSO, OMP and SBL
all sit on the nearest grid point (OMP and SBL now and then on the other neighbour). On 256 points
the step is a quarter of the 64-grid's and the offsets 0.003125, yet the RMSE is still 2.5–2.9
deviations, at a cost above the atomic norm's: a finer grid shrinks the bias and multiplies the
cost. The atomic norm, IAA, SPICE and ML resolve at the bound; the atomic norm and ML reach it.

**G2, 100 trials per separation** (truths 0.04375 and 0.04375 + separation; "resolved" in 100/100
has the 99 % interval [0.9484, 1]; RMSE on resolved trials, over the CRB):

| Method | 0.1875 (1.5/n in f): CRB 0.001374, 0.001718 | 0.125 (1/n): CRB 0.001981, 0.002477 |
| :--- | :--- | :--- |
| `atomic_norm` | 100/100; × 1.19, 1.19; bias −0.000452, 0.000414 | 100/100; × 1.5, 1.67; bias **0.002233, −0.003062** (pulled together) |
| `lasso_64` | 100/100; × 9.21, 7.8; bias **−0.011875, −0.00875** | 100/100; × 7.86, 5.08; bias 0.00125, −0.012187 |
| `iaa` | 100/100; × 1.41, 1.36 | 100/100; × 1.96, 2.02 |
| `spice` | 100/100; × 1.47, 1.48 | 100/100; × 1.61, 1.59 |
| `deterministic_ml` | 100/100; × 1.13, 1.13 | 100/100; × 0.98, 1.11 |

AST took 1990 iterations at the median (2109 at most) at 1.5/n and 1997 (2296) at 1/n. G2 runs at
1.5/n, not 1/n: at 1/n the atomic norm still resolves at 20 dB, but pulls its two estimates together
by 0.002–0.003, more than a CRB deviation; at 1.5/n, a third of one. 1/n is only recorded.

**S1**. Marks 0 4 5 6 8 9 12 15: aperture 15 d, as the full line's; the subset's differences cover
lags 0–12 and 15. Noiseless, `atomic_norm_denoise` with zero regularisation (Tang (2.5)): relative
error on all 16 samples **4.07e-13**, directions −0.33125 and 0.3546875 (errors 2.3e-15, 1.4e-14),
atomic norm 1.80000000 = Σ|c_k|, 5443 iterations to 1e-10 (4257 to 1e-8, 7.9 s on a loaded machine,
error 4.13e-11: too few saved to move the check into the fast suite, so A12 is slow). Basis pursuit
on the 64 grid (Tang (5.1), solved exactly by complex ADMM to 1e-12): 11 non-zero atoms, peaks
−0.34375 and 0.34375 (errors 0.0125, 0.0109375), completion error **0.0414**. The completion error
is `‖x̂ − x‖₂/‖x‖₂` over all 16 samples, observed and missing alike. The subset's uniform beam:
peak sidelobe **−6.92 dB** (the full line's −13.15 dB). At 20 dB, 50 trials, τ(n = 8) = 0.9682:

| Method | Resolved | Bias | RMSE | Largest error |
| :--- | ---: | :--- | :--- | ---: |
| `atomic_norm` (masked) | 1.000 | −0.003519, 0.004827 | 0.004261, 0.005712 | 0.01178 |
| `lasso_64` (observed rows) | 1.000 | −0.0125, 0.009063 | 0.0125, 0.017525 | 0.02031 |
| `iaa` on the subarray | 1.000 | −0.001134, 0.001946 | 0.003667, 0.004626 | 0.01474 |
| `spice` on the subarray | 1.000 | −0.003916, 0.004314 | 0.005004, 0.006454 | 0.01563 |
| Bartlett (the conventional beam's power) on the subarray | 1.000 | −0.021992, 0.025601 | 0.022146, 0.055029 | 0.16960 |

Masked AST took 3423 iterations at the median (5001 at most) to 1e-6. `lasso_64`'s second source
lands on either neighbour (−0.0109375 or +0.0203125), so A13 keys on the RMSE. At 20 dB on eight
elements IAA is as good as the masked atomic norm; the atomic norm's distinct gift is the noiseless
completion and the absence of a grid, and S1's acceptance asks only that of it (A13–A14).

**T1: the Toeplitz fits** (MUSIC(2) refined on the 4096 grid; 500 trials; RMSE pooled over both
sources and over **all** trials. Every row resolves both sources in 500/500 trials, so all-trials
and resolved-only RMSE coincide, except AML at K = 20 (resolved 0.922), where both are given.
"S-CRB" is the stochastic bound from the Gaussian (Slepian–Bangs) FIM `K Re tr(R⁻¹R_i R⁻¹R_j)` over
(u₁, u₂, p₁, p₂, σ²). It takes the sources as known uncorrelated (Van Trees, *Optimum Array
Processing* §8.4, *unverified*) and was computed in the prototype, not by a library function):

| n, K, directions, signal-to-noise ratio (SNR) per element | Sample covariance | `toeplitz_average` | `toeplitz_weighted_fit` (AML) |
| :--- | :--- | :--- | :--- |
| 16, **256**, 0.100/0.225, 10 dB (**T1**) | 0.000290 (0.965, 1.031 × S-CRB) | 0.001226, **× 4.220**; indefinite 114/500 | 0.000310, **× 1.066**; indefinite 0/500 |
| 16, 1024, same | 0.000150 | 0.000614, × 4.099; 27/500 | 0.000153, × 1.023; 0/500 |
| 16, 256, 0.100/0.1625, 0 dB | 0.002447 (1.42 × S-CRB) | 0.001854, × 0.758 | 0.001921, **× 0.785**, a 21 % gain (1.108, 1.123 × S-CRB) |
| 5, 256, 0.10/0.30, 0 dB (the paper's M, N) | 0.014515 (1.29, 1.28 × S-CRB) | 0.011912, × 0.821 | 0.011608, **× 0.800** (1.044, 1.01 × S-CRB) |
| 5, 256, 0.10/0.30, 10 dB | 0.003887 | 0.004328, × 1.113 | 0.003658, **× 0.941** (1.077, 1.027 × S-CRB) |
| 16, **20**, 0.100/0.225, 10 dB | 0.001088 | 0.004820, × 4.429; 486/500 | all trials 0.106523, **× 97.9**; resolved-only 0.007875, **× 7.24**; resolved 0.922; **460/500** |
| 16, 32, same | 0.000802 | 0.003654, × 4.558; 432/500 | 0.002112, × 2.634; 21/500 |
| 16, 64, same | 0.000592 | 0.002482, × 4.193; 309/500 | 0.000851, × 1.438; 0/500 |

The diagonal average is inconsistent in SNR (× 4.1–4.6 at 10 dB at every K), yet helps at 0 dB,
where [7] §V reports the same of one method it compares. At K = 100 (008 A15, 200 trials) it reduces
the covariance's squared Frobenius error by 2.79 dB (ratio 0.5259) while making MUSIC 4.4 to 4.7
times worse: a variance reduction of the matrix is not one of the directions. AML breaks down when K
is near n (D98 says why), yet the weighted error on the true metric, `tr((R⁻¹(M − R))²)`, still
favours it at K = 20 (11.90 against 12.72 raw and 35.44 averaged): the fit is good in its own metric
and bad for a subspace method. An independent draw (other seeds, the same model) gives × 4.41 and ×
1.117 on T1's row, about 2σ from these. Loaded and oracle weights, on the same draws (pooled RMSE
over all trials, × the sample covariance's, and indefinite fits of 500):

| K | AML, δ = 0 ([7]) | δ = σ² (1 W) | δ = 10σ² | weight R⁻¹ (oracle) |
| ---: | :--- | :--- | :--- | :--- |
| 20 | × 97.89 (resolved-only × 7.24); 460 | × 1.31; 3 (99 % [0.0007, 0.0218]) | × 1.16; 2 | × 0.96; 0 |
| 32 | × 2.63; 21 | × 1.20; 0 | × 1.18; 0 | × 0.98; 0 |
| 64 | × 1.44; 0 | × 1.09; 0 | × 1.14; 0 | × 1.00; 0 |

**Regularisation**. τ of (3.5), σ = 1: n = 8: 9.6816; n = 16: **13.6864**; n = 32: 19.6125. The dual
norm of unit white noise at n = 16, its largest correlation with an atom `max_f |Σ w_l e^{−j2πlf}|`
on an 8n grid, 4000 draws: mean **7.9392 ± 0.0222**, 95th percentile 10.4469, above τ in 0.10 % of
draws: τ is 1.72 times the mean, a conservative bound (1.6 times at n = 32). The grid union bound
(§3.4), probability 0.05, σ = 1, n = 16: L = 1, 64 points **10.6992** (exceeded in 0.0290 of 4000
draws), 256 points 11.6899 (0.0092); L = 4, 64 points 14.6283 (0.0357), 256 points 15.5420 (0.0118).

**Oracles**. §6 A1–A7 give each oracle's set-up, measured values and bounds; every draw there is a
complex Gaussian block `√(p/2)(N + jN)`, the real block drawn first, from the generator named. What
§6 does not hold: in A1, T(u)'s eigenvalues are 16.017787, 12.782213 and 0, and the converged
multiplier Λ has largest eigenvalue −6.2e-15 (Λ ⪯ 0) and Λ[n, n] = −0.5. It is [1]'s dual SDP
variable ((2.13)–(2.15), `[[H, −q], [−qᴴ, 1]] ⪰ 0`) up to scale. By weak duality ([1] (2.7)–(2.8))
`‖x‖_A ≥ Re⟨q, x⟩/max|Q|` = 1.8 − 1e-9, and the feasible point of [1] (2.3) gives `‖x‖_A ≤ Σ|c_k|` =
1.8: the value is certified at n = 16 without a recovery theorem. For τ > 0, on G1 scan 0 at 1e-10,
`max_f |Q|` = 1.00000000, attained (1.0, 1.0) at both estimated frequencies.

### 3.4 Mathematical contracts

Steering, frame and weights are 006 D13 and 008 §3.4: `a_n(u) = exp(+j2π x_n u/λ)`,
`x_n = (n − (N−1)/2) d`, unnormalised, `(n_rx, n_directions)`. Snapshots are `(n_snapshots, n_rx)`
or one `(n_rx,)`, as `sample_covariance` takes them; inside the solvers `Y = snapshotsᵀ`, `(n, L)`.

| Contract | Statement |
| :--- | :--- |
| u ↔ f | Tang's atom (one unit-amplitude component) `a(f)_j = e^{+j2πfj}`, `j = 0..n−1` [1] §1. The repo's snapshot is `Σ c_k a(f_k)` with **`f = (d/λ) u`** and `c_k` times `e^{−jπ(n−1)f_k}` (the centred phase reference): no conjugation (A3, 8.0e-15; the conjugated map errs by 2.0). `vandermonde_frequencies` reports f in **[−1/2, 1/2)** (`mod(f + ½, 1) − ½`), the wrap of [1]'s [0, 1] circle, so `u = f·λ/d` lies in [−1, 1) at d = λ/2, the range of 006's grid methods (`_peaks` folds to it). `root_music` and `esprit` use `np.angle` and return (−1, 1]; the two differ only at u = ±1 exactly |
| Toeplitz convention | `T(u)` has **first column** u, `T[i, j] = u_{i−j}` for i ≥ j, conjugate above ([1] §2, after (2.2)); then `T = Σ p_k a(f_k) a(f_k)ᴴ` has `u_i = Σ p_k e^{+j2πf_k i}`, the first column of 007's `toeplitz_average`. [3]'s `T(u)` has first **row** u: its u is the conjugate of this one |
| Atomic norm | `‖X‖_A = min { (1/(2n)) tr T(u) + ½ tr W : [[T(u), X], [Xᴴ, W]] ⪰ 0 }`, X `(n, L)`, W `(L, L)` Hermitian. L = 1 is [1] eq. (2.2) (`W = t`) and [2]'s `½(t + u₁)` (since `tr T(u) = n u₁`). [3] eq. (14) writes `(1/(2√n))[tr W + tr T(u)]`: the same norm at `(T/√n, W√n)`, a congruence that keeps the constraint (this spec's derivation; A2 checks it at 4.23707992). At n = 16 no cited theorem covers full data ([1] Theorem 1.1 is a random-subset result with an unstated constant; [3] Theorem 4 needs N ≥ 257): that the norm of A1's and A2's signals is `Σ_k ‖c_k‖₂` is a **numerical** fact, certified for A1 by the dual read from the ADMM multiplier (weak duality, [1] (2.7)–(2.8); §3.3) |
| AST | `min_X ½‖P_Ω(X − Y)‖²_F + τ‖X‖_A`: [2] eq. (3.4) for Ω = all and L = 1. `samples` is `(n,)` or `(n_snapshots, n)`, the repo's snapshot order, transposed inside to `(n, L)`; the n samples are the elements of the full uniform line. `observed` is a boolean mask of length n over those samples (the same for every snapshot); the stage builds it from `[sparse_doa] observed_elements`, a list of element indices, and passes unobserved samples as anything (they are ignored). **τ = 0** means the constrained problem `min ‖X‖_A s.t. X_Ω = Y_Ω`, [1] eq. (2.5)–(2.6) (completion) |
| ADMM | [2] Appendix E in scaled form, generalised to L columns, as Li & Chi [16] Appendix E does for their (22), and to a mask (their (11)); the masked X-step is this spec's. With `B = Z − Λ`: `u` = the first column of B's upper-left block's Toeplitz projection (diagonal means, [2] App. E's weights `W₁₁ = 1/n`, `W_ii = 1/(2(n−i+1))`), then `u₁ −= κ/(2ρn)`; `W = B_WW − (κ/2ρ) I`; `X = (Y + 2ρC)/(1 + 2ρ)` on Ω and `X = C` off it, `C` the mean of B's upper-right block and the conjugate transpose of its lower-left. The penalty weight is **κ = τ for τ > 0, and κ = 1 at τ = 0**, where the objective is `‖X‖_A` itself and `X_Ω = Y_Ω` replaces the proximal step on Ω (substituting τ = 0 literally leaves a feasibility problem, whose answer is any positive semidefinite (PSD) completion). `Z` = the projection of `M + Λ` onto the PSD cone (eigenvalues clipped at 0, [2] (E.1)); `Λ += M − Z`. Stop when `‖M − Z‖_F ≤ tol·‖M‖_F` and `ρ‖Z − Z_prev‖_F ≤ tol·ρ‖Λ‖_F`; raise after `n_iterations`. This is the relative form (ε_abs = 0) of Boyd et al.'s residual stop ([17] §3.3.1, *unverified*). Defaults: ρ = 1.0, `tolerance` 1e-6, `n_iterations` 20 000 (§3.2, §3.5); Z and Λ start at zero (reproduces the quoted counts; this spec's last check). Samples and τ are divided by s, the rms of the observed samples, first; X, u, W and the norm scale linearly in s and are multiplied back; the dual is scale-free and is not. The τ = 0 iteration counts and errors quoted (A1, A2, S1) were measured without this scaling; every bound holds either way. **Dual** (`AtomicNormSolution.dual`, shaped as `samples`): at τ > 0, `(Y − X̂)/τ` on Ω and 0 off it ([2] Lemma 2); at τ = 0 and L = 1, `q = −Λ[:n, n]/Λ[n, n]` from the converged scaled multiplier (Λ ⪯ 0 at the fixed point, `Λ[n, n] = −κ/(2ρ)`). This read-out is derived here; the established route solves [1]'s dual SDP (2.13)–(2.15) directly. Either way the check is `max_f ‖a(f)ᴴ q‖₂ ≤ 1 + 1e-8`, the maximum taken over 800 000 points of f as in A1, with equality at the recovered frequencies (§3.3). The τ = 0 read-out for L > 1 is not exercised by any acceptance item; what it returns is open for the owner |
| Frequencies | `vandermonde_frequencies(u, n_sources)`: the Vandermonde decomposition (Carathéodory) `T = V D Vᴴ` ([1] Lemma 2.2), computed by ESPRIT (estimation of signal parameters via rotational invariance) on T(u)'s `n_sources` dominant eigenvectors (`E₂ = E₁Ψ`, f = arg eig(Ψ)/2π), the "generalized eigenvalue problem" route [1] names; exact when T's rank is the number of sources (A1). The powers are `D = lstsq(V, u)` (1.0, 0.8 in A1); returned frequencies sorted in [−1/2, 1/2) |
| τ (3.5) | `τ = σ (1 + 1/ln n) √(n ln n + n ln(4π ln n))`, as printed in [2] (3.5) (the PDF's text layer, read for this spec's method check, prints the 4π), σ² = `noise_power_w` per complex sample, n the observed count. It bounds `E‖w‖*_A` ([2] §3.2, Appendix D): 1.72 times the mean at n = 16 (§3.3) |
| Grid union bound | `regularisation_parameter(method="union_bound")`: λ with `n_grid · P(‖a_gᴴ W‖²₂ > λ²) = p`, `‖a_gᴴW‖²/(nσ²) ~ Gamma(L, 1)` for white W: `λ = √(n σ² · gamma.isf(p/n_grid, L))`, p = 0.05 by default. This spec's derivation, after the union-bound argument of [2] Appendix D (whose Lemma 5 bounds an expectation; this is a tail bound at p); checked by Monte Carlo (§3.3: exceedances 0.0290 and 0.0357 ≤ 0.05). For the **gridless** case with L > 1 (the atomic norm on several snapshots, which (3.5) does not cover) the stage takes `n_grid = 64 n` and divides by `1 − 2πn/n_grid`, the dual-norm equivalence of [2] (3.8): 13.9750 at L = 1 (against (3.5)'s 13.6864) and 18.1688 at L = 4, σ = 1, n = 16, never exceeded in 2000 draws. Li & Chi's [16] Theorem 3 is the established alternative: 17.4682 at L = 1 and 22.9098 at L = 4 (same n and σ, this spec's atom scaling); the union bound is tighter and checked by Monte Carlo. No variant runs the atomic norm with L > 1 |
| LASSO, ℓ2,1 | `lasso_spectrum`: `min_X ½‖Y − AX‖²_F + λ Σ_g ‖X_{g,:}‖₂`, X `(n_grid, L)` complex; L = 1 is the LASSO. ADMM: `X = (AᴴA + ρI)⁻¹(AᴴY + ρ(Z − U))` through `(ρI + AAᴴ)⁻¹` (n × n), `Z` the row-wise soft threshold at λ/ρ, `U += X − Z`, ρ = n by default (‖a‖² = n). Stop when Boyd's primal residual is below tol·max(‖X‖, ‖Z‖) and the dual below tol·ρ‖U‖ ([17] §3.3.1; reproduces the quoted counts, this spec's last check). A5 and A8 converge well inside the cap of 10 000 (174, 50 and 112 iterations, §3.5's default); what happens at `n_iterations` is not yet specified. Returns the row powers `‖X_g‖²/L`, W. Mappings, in the docstring: scikit-learn's `Lasso` is `λ = n_samples·α` on real data, its `MultiTaskLasso` the ℓ2,1 and its `Lasso` on 2-D y the ℓ1,1 [12]; YALL1's L1/L2 is `λ = ρ` [14] |
| ℓ1-SVD | `l1_svd_spectrum`: `Y_SV = Y V_s`, V_s the dominant right singular vectors, one per source (`n_sources`); `lasso_spectrum(Y_SV)` with that many columns [4]. Its λ is not stated, and no variant or acceptance item runs it |
| OMP | `omp_spectrum`: `n_sources` greedy picks of `argmax ‖a_gᴴ R‖₂/‖a_g‖`, each followed by a least-squares refit on the picked atoms; returns row powers with one non-zero per source. No residual tolerance (scikit-learn's `tol` is a squared residual norm [12]) |
| SBL | `sbl_spectrum`, [5] Table I (equation numbers of the arXiv v1 PDF; its HTML rendering numbers each one higher, §References): `Σ_y = σ²I + AΓAᴴ` (12), `μ_m = γ_m a_mᴴ Σ_y⁻¹ Y` (10). `"m_sbl"`: `γ_m = (1/L)‖μ_m‖² + (Σ_x)_mm`, `(Σ_x)_mm = γ_m − γ_m² a_mᴴΣ_y⁻¹a_m` (Wipf–Rao eq. (18) as [5] gives it); `"sbl1"`: [5]'s (SBL1), `γ_m = (1/√L)‖μ_m‖₂/√(a_mᴴΣ_y⁻¹a_m)`, the square root as [5]'s PDF text prints it (read for this spec's method check); `"sbl"`: the same with the sample covariance `S_y` for Σ_y in the denominator (S_y positive definite, L ≥ n; [5] allows it "usually when L ≥ 2N", N its element count; L < n is open for the owner). Noise: `noise_power_w` if given, else (26) on the `n_sources` largest powers. Start σ₀² = 0.1·tr(S_y)/n, [5] Table I's 0.1 scaled by the data's power so the noise start is scale-free, and γ₀ = 1 as there; stop when (28) `‖γ − γ_old‖₁/‖γ_old‖₁ < 1e-3` or after 500 iterations (Table I's `j_max`): reaching the cap is recorded (`n_iterations` = 500), not raised, as Table I does. At a fixed point `(1/L)‖Yᴴ Σ_y⁻¹ a_m‖² = a_mᴴ Σ_y⁻¹ a_m` wherever γ_m > 0 (A6) |
| Reading a grid | The `n_sources` largest local maxima on the circular grid, **at the grid points**: a sparse spectrum's neighbours are zero, so neither 006's parabola through logarithms nor a continuous refinement is defined for it. The error of an on-grid method is then at least the truth's distance to the grid |
| AML | `toeplitz_weighted_fit(covariance, *, diagonal_loading_w=0.0)`: `T̂ = argmin_T tr[(P(R̂ − T))²]`, `P = (R̂ + δI)⁻¹`, δ = `diagonal_loading_w` (absolute, W, as 007's `whitening_matrix`); δ = 0, the default, is [7]'s AML, `tr[(R̂⁻¹(R̂ − T))²]`, over Hermitian Toeplitz T, the FIM-weighted least squares of [7] Theorem 1 and eq. (15) with `Ĉ⁻¹ ∝ R̂⁻ᵀ ⊗ R̂⁻¹` (its eqs. (19)–(21)), whose minimiser [7] gives in closed form as eq. (34). Written with `T = Σ_a θ_a E_a` over the 2n − 1 real Hermitian-Toeplitz basis matrices: `G θ = h`, `G_ab = Re tr(P E_a P E_b)`, `h_a = Re tr(P E_a P R̂)` (`= Re tr(R̂⁻¹E_a)` at δ = 0). Equivalently the Frobenius projection after whitening, `‖W(R̂ − T)Wᴴ‖²_F` with 007's `whitening_matrix(R̂, diagonal_loading_w=δ)`: `toeplitz_average` is the same fit with W = I. The target is always R̂; loading changes only the metric. Leading batch axes. Raises if `R̂ + δI` is not positive definite (K < n with δ = 0, R̂ then singular), with the advice to load it. Not positive semidefinite in general ([7] Remark 2; §3.3 counts it). The body of eq. (34) is an image in the text layer read: the form here is re-derived from (15) and checked against a numerical minimisation (A7) |
| Resolution, error | `is_resolved` (006), as §1 defines resolving. Errors and bias in direction cosine, per source, over the scored scans. `<label>_rmse_min` and `<label>_rmse_max` use the RMSE pooled over both sources and every scored scan, 008's definition (T1's `music_rmse_max` included); `<label>_rmse_crb_max` is per source, the larger of the two ratios, unlike 006's pooled key of the same name. RMSE over the CRB's standard deviation at the truth (`crb_deterministic` with the constant amplitudes and `noise_power_w`) is `<label>_rmse_crb`, as 006 |

### 3.5 Public names

| Module | Name and signature | New or widened |
| :--- | :--- | :--- |
| `array/sparse.py` | `lasso_spectrum(snapshots, steering, *, regularisation, rho=None, n_iterations=10_000, tolerance=1e-6) -> (n_grid,)` | new |
| `array/sparse.py` | `l1_svd_spectrum(snapshots, steering, n_sources, *, regularisation, rho=None, n_iterations=10_000, tolerance=1e-6) -> (n_grid,)` | new |
| `array/sparse.py` | `omp_spectrum(snapshots, steering, n_sources) -> (n_grid,)` | new |
| `array/sparse.py` | `sbl_spectrum(snapshots, steering, n_sources, *, update="m_sbl", noise_power_w=None, n_iterations=500, tolerance=1e-3) -> (n_grid,)`, `update` in `"sbl" \| "sbl1" \| "m_sbl"` | new |
| `array/sparse.py` | `AtomicNormSolution` (frozen dataclass: `samples` `(n,)` or `(n_snapshots, n)`, `toeplitz_first_column` `(n,)`, `atomic_norm`, `dual` (shaped as `samples`, §3.4), `n_iterations`); `atomic_norm_denoise(samples, *, regularisation, observed=None, rho=1.0, n_iterations=20_000, tolerance=1e-6) -> AtomicNormSolution`; `samples` `(n,)` or `(n_snapshots, n)`, `observed` a boolean mask `(n,)` | new |
| `array/sparse.py` | `vandermonde_frequencies(toeplitz_first_column, n_sources) -> (n_sources,)`, in [−1/2, 1/2), sorted | new |
| `array/sparse.py` | `regularisation_parameter(n_samples, noise_power_w, *, method="ast", n_snapshots=1, n_grid=None, exceedance_probability=0.05) -> float`, `method` in `"ast" \| "union_bound"` | new |
| `adaptive/covariance.py` | `toeplitz_weighted_fit(covariance, *, diagonal_loading_w=0.0) -> NDArray[complex128]`, leading axes | new |
| `array/doa.py` | `CovarianceKind` + `"toeplitz_weighted"` (labels `toeplitz_weighted_<method>` for Bartlett, MUSIC, root-MUSIC and ESPRIT, exactly where 008 offers `toeplitz_`, not Capon); `label_parts` matches the longest prefix first, since `toeplitz_` is a prefix of `toeplitz_weighted_` | widened |
| `verify/snapshot_doa.py` | `[[source]] waveform = "gaussian" \| "constant"`, `phase_rad`; `[verify]` keys `<label>_rmse_min`, `<kind>_indefinite_fraction_min`, `<kind>_indefinite_fraction_max` | widened |
| `verify/sparse_doa.py` | stage `sparse_doa` | new |
| `figures.py` (`figures/` after PR 7) | `render_sparse_spectra(...)` | new |

### 3.6 Output files (additions to `spec/data-001-formats.md` through data-002's merged tables, the next minor version)

| File | Rows | Columns |
| :--- | :--- | :--- |
| `sparse_doa.csv` (sparse_doa stage) | `method = "truth"` rows once (`scan` empty), then one per method per source per scan | `scan`, `method` (a label: `lasso_64`, `omp_64`, `sbl_64`, `atomic_norm`, `iaa`, ...), `source_index`, `direction_cosine_x`, `error_direction_cosine`, `crb_std_direction_cosine` (truth rows), `regularisation` (the one τ of the scan on `atomic_norm` and every `lasso_*` row; empty on `omp_*`, `sbl_*` and the reference methods), `n_iterations` (`atomic_norm` and `lasso_*`, ADMM; `sbl_*`, which may read 500, its cap, recorded and not raised; empty otherwise) |
| `sparse_doa.png` | figure | scan 0: the on-grid spectra (stems on their grids), IAA and SPICE on the dense grid, the atomic norm's Vandermonde powers at its frequencies, truths and grid points marked |
| `snapshot_doa.csv`, `source_count.csv` (T1, 008's stage) | as 008 | unchanged; `covariance_kind` gains `toeplitz_weighted` |

---

## 4. Core Decisions

### 4.1 D95 — `array/sparse.py`: one objective per method, one λ scale, solvers written here

Every on-grid method minimises over a steering matrix the caller passes, `(n_rx, n_grid)`, as 006's
spectra do, and returns a spectrum in W on that grid; the atomic norm takes samples and returns a
solution record. The regularisation λ multiplies the penalty in `½‖Y − AX‖²_F + λ·penalty`; the two
other conventions (scikit-learn's α, YALL1's ρ) are mapped in the docstring, not offered as
arguments, so one number means one thing across the methods (inferred). `regularisation_parameter`
has two rules: `"ast"`, Bhaskar's (3.5) for one snapshot, which sets τ for AST and, as in [2] §3.4,
for the LASSO on a grid; and `"union_bound"`, derived here for any L on a stated grid.

The solvers are hand-written in NumPy: complex ADMM for the ℓ2,1 problem and for the SDP. This beat
adding cvxpy (Apache-2.0), though it takes complex variables and would cross-check both. Run with
Clarabel for this spec's method check, it gave A1 1.8000002, A2 4.2370801, A5's inactive maximum
0.930778, A8's offsets, and S1's basis pursuit (11 atoms, 0.041388). No dependency is added, as
conditions judge a solution without a second solver. They are the atomic norm of a separated signal
against its decomposition `Σ‖c_k‖` (A1, A2), certified for A1 by the dual read from the ADMM
multiplier (none for A2: its τ = 0 read-out is open, §3.4; both numerical at n = 16); the LASSO's
Karush–Kuhn–Tucker (KKT) optimality conditions (A5); SBL's stationarity (A6).

**Cost line.** Each ADMM iteration is one Hermitian eigendecomposition of `(n + L) × (n + L)` and a
diagonal average. At n = 32, 7e3–1.5e4 iterations to 1e-10. The unoptimised prototype took 1.52 s a
G1 scan for AST (776 µs an iteration); a leaner loop with precomputed lag indices, 556 µs (on a
loaded machine), the same answer to 1.7e-14. On 256 points, where neighbouring atoms are nearly
parallel, the LASSO costs more than the atomic norm it imitates (§3.3). An implementation may adapt
ρ (residual balancing, [17] §3.4.1, *unverified*) to cut the iterations, provided A1–A3 still hold.

### 4.2 D96 — the atomic norm's conventions, settled once

Four things differ between the three papers and are fixed here (§3.4 states them as contracts):

1. **The lift.** `(1/(2n)) tr T(u) + ½ tr W`: [1]'s for one snapshot, t replaced by tr W for L
   columns. [3]'s `(1/(2√n))[tr W + tr T]` is the same norm on rescaled (T, W); the docstring says
   so, or a reader comparing τ with [3]'s numbers would be off by √n.
2. **The Toeplitz parameter.** First column, [1]'s and 007's `toeplitz_average`'s (§3.4).
3. **f and u.** `f = (d/λ)u`, wrapped to [−1/2, 1/2): no conjugation, because Tang's atom and the
   repo's steering vector both carry `+j`. The centred array only rotates each amplitude.
4. **τ.** Bhaskar's (3.5) as printed, n the observed sample count; S1 uses n = 8. [1]–[3] give no
   MMV τ (Li & Chi [16] do). `"union_bound"` covers it on a 64n-point grid, divided by `1 − 2π/64`
   ([2] (3.8); §3.4's `1 − 2πn/n_grid` at n_grid = 64n): 18.1688 at n = 16, L = 4.

Separation labels follow [1] and [3]: proven at `1/⌊(n−1)/4⌋` in f (1/3, so 2/3 in u, at n = 16);
[1] Remark 1.2 and Fig. 6 suggest 1/n numerically. G1 (0.6859 in u) is proven; G2 (0.1875) is
"numerical" in every place it is quoted.

### 4.3 D97 — on-grid estimates are read on the grid; the existing methods are the comparison

**For the user guide.** An on-grid spectrum is read at its grid points, not refined between them as
in 006 (§3.4), so its error is at least the truth's distance to the grid at any SNR. The on-grid
methods agree in G1 (§3.3), so the lesson is the grid, not the penalty. IAA and SPICE stay on 006's
4096-point grid with 006's refinement, and deterministic ML refines continuously: they are "the
existing comparison" and are not changed. What this spec adds to them is the ruler (the CRB at the
truth, `<label>_rmse_crb`) and the gridless method that reaches it without a dense grid.

### 4.4 D98 — `toeplitz_weighted_fit` is AML, and its regime is stated

A Toeplitz fit is a choice of metric. The fit built is Li, Stoica and Li's AML [7]: the sample
covariance refined onto the Hermitian Toeplitz matrices by FIM-weighted least squares. It beat two
alternatives. COMET (Ottersten, Stoica and Roy [11]) is not built: T1 needs one weighted fit, and
[7]'s has the closed form the tests check (inferred). The diagonal average, 007's
`toeplitz_average`, is the same projection in the identity metric instead of `R̂⁻¹`, and fails T1
(§3.3). The docstring says how the two differ. The average's legitimate uses are covariance
estimation for a Toeplitz model and, on a sparse line, the lag average that builds the co-array (the
element-position differences, 008 D34); on a coherent pair it is no fix (008 D33).
`diagonal_loading_w` (default 0) loads the metric, `(R̂ + δI)⁻¹`, exactly as 007's
`whitening_matrix` loads its whitening. The function takes no `n_train` argument: the minimiser does
not depend on the number of snapshots (it scales the weight).

**For the user guide.** The average weighs every entry's error alike: the matrix's error shrinks,
but at T1's 10 dB the directions worsen (at 0 dB they improve; §3.3). AML weighs them through
`R̂⁻¹`, as [7]'s Fisher information prescribes, and spares MUSIC (§3.3); why is *inferred*.

AML is asymptotic: [7]'s examples use M = 5 elements and N = 256 snapshots, where the prototype
reproduces its claim (A18). It breaks down when K is near n. At K = 20 on 16 elements the fit is
indefinite in 460 of 500 trials, and MUSIC on it is tens of times worse: × 97.9 over §3.3's 500
trials, × 56 over the method check's 150 (other seeds, same model). The cause: the weight `R̂⁻¹`
trusts the smallest sample eigenvalues most, and they are the worst estimated; with the true `R⁻¹`
as weight, or one loaded by σ², the breakdown goes (§3.3). T1 therefore runs at K = 256, where the
average still fails (× 4.22) and AML does not: about × 1.07–1.12 (1.066; 1.117 on another draw).

So the function offers the load, and A17 records both rows: δ = 0 as the method's limit, δ = σ² as
the fix. The default stays 0, so that T1's comparison is the AML [7] defines; a loaded fit is no
longer [7]'s estimator, and the docstring says so.

### 4.5 D99 — SBL names its update; OMP names its stop

`sbl_spectrum(update=)` is one of [5]'s three, M-SBL by default over SBL and SBL1, because it is the
EM update, whose convergence to a local optimum [5] cites as proven. The SBL and SBL1 updates are
written as [5] prints them (§3.4); the test is the stationarity condition, [5]'s (22) = 0, which
does not depend on how the update is written (A6). OMP stops at `n_sources` atoms and takes no
tolerance: the count is given (§3.2), and a tolerance would bring scikit-learn's squared-residual
convention [12] with it (inferred).

### 4.6 D100 — scenes, draws, the stage and the Monte Carlo policy

**Scenes.** Snapshot level, 008 D35, with one widening, §3.1's `[[source]] waveform = "constant"`.
Synthesis order is 008 §3.2's, the constant waveforms taking no draws: then the channel noise.

**The stage.** `sparse_doa` (`verify/sparse_doa.py`) runs §2.1's chain per scan:
`regularisation_parameter`; each grid method on each grid (`lasso_64`, ...); `atomic_norm_denoise`
then `vandermonde_frequencies` mapped to u; `estimate_doa` for each reference method (on the
observed subarray when `observed_elements` is set); `crb_deterministic` at the truth once. Once per
run it also runs A8's noiseless check (fast) and, in the full window only, A12's completion (slow).

**Draws.** Scan s takes `np.random.default_rng([seed, 23, s])`. G1's prototype noise is in
`thermal_noise`'s order (real block first), so the stage draws G1's bits exactly; for G2, S1
and T1's offset streams (§3.3), the statistics, not the bits, and §6's bounds carry a margin.

**Monte Carlo policy.** 200 scans (T1: 200 scans of 256 snapshots), judged on all; bounds on
fractions outside the 99 % Clopper–Pearson (exact binomial) interval of the measured value (200/200:
[0.9739, 1]; 0/200: [0, 0.0261]); RMSE bounds at 1.3 to 2 times the measured value, bias bounds at
about 0.8 of a deterministic offset, or a floor the grid makes deterministic (A13, A15). The full
window is `slow`; the fast suite runs **one** scan of G1, G2 and S1 and three of T1, and A8's
run-once check (§6 A19). Its budget is 10 s. From the measured costs (§3.3, §4.1), at 556–776 µs an
ADMM iteration: G1 2.0–2.4 s (AST 1930 iterations, IAA, SPICE and ML 0.82 s, the grid methods
0.07 s), G2 about the same (1990 iterations), S1's AST alone 1.9–2.7 s (3423), T1 0.29 s for
three scans: 6.2–7.8 s before S1's subarray references and the figures, which were not timed. Three
scans of every config would cost about 20 s; one exercises every code path.

### 4.7 Deliberately not built

| Not built | Why |
| :--- | :--- |
| cvxpy or any SDP solver dependency | ADMM in NumPy suffices at n ≤ 64 and is judged by a dual certificate, KKT and stationarity conditions (D95) |
| A Toeplitz-Gram canceller | Spec 010's documented limit (D75); the covariance fit is here, the canceller is not |
| COMET | Not the method of [7]; AML is built (D98) |
| Noise estimation for τ | [2] §5 estimates σ² from the smallest eigenvalues of a correlation matrix of order n/3; the stage uses the scene's known noise, and `sbl_spectrum`'s (26) is the only estimator built |
| Fast AST (Hansen–Jensen, FastAST) and the dual-polynomial support read-out | ESPRIT on T(u) gives the frequencies (Lemma 2.2); a faster solver is an optimisation, not a lesson |
| Off-grid refinements of the LASSO or OMP (grid refinement loops, Newton steps) | The grid's bias is the lesson; the atomic norm is the gridless answer |
| 2-D (planar) atomic norm, sparse covariance matching (doatools) | SPICE is the repo's covariance-matching method; a 2-D SDP is a later spec |
| Iterated AML (re-weighting with the fit) | Not in [7]; the loaded metric (D98) is the one fix offered, and the unloaded breakdown is recorded |

### 4.8 Workstream boundary

This scenario claims:

```
config/scenario_022_{grid_mismatch,close_pair,sparse_subset,toeplitz_fit}.toml   (with [verify])
spec/scenario-022-sparse-doa.md                     (deleted by the implementing PR)
a row in the Scenarios table of docs/README.md; CLAUDE.md "Where things are: maths" rows
spec/data-001-formats.md                            (§3.6's files, via data-002's merged tables)
src/radar_forge/array/sparse.py                     (new)
src/radar_forge/adaptive/covariance.py              (toeplitz_weighted_fit only)
src/radar_forge/array/doa.py                        (kind "toeplitz_weighted"; label_parts order)
src/radar_forge/verify/sparse_doa.py                (new stage); verify/snapshot_doa.py (waveform,
                                                     phase_rad, the three key forms)
the settings and scenario readers for [sparse_doa] and [[source]] waveform
src/radar_forge/figures.py (figures/ after PR 7)    (render_sparse_spectra)
scripts/regen_golden.py, tests/data/golden/fingerprints.csv   (four rows)
tests/test_sparse.py (new), tests/test_covariance.py (AML), tests/test_doa.py (kind)
```

Consumed, never edited: `array/spectra.py` (`iaa_spectrum`, `spice_spectrum`), `array/likelihood.py`
(`crb_deterministic`, `deterministic_ml`), `array/geometry.py`, `adaptive/covariance.py`'s
`sample_covariance`, `toeplitz_average`, `whitening_matrix` (007 owns the module),
`signal.thermal_noise`. 008 owns the `snapshot_doa` stage and the snapshot synthesis; this spec adds
only the widenings listed.

---

## 5. Build Sequence

```
  1. array/sparse.py        regularisation_parameter (A4); lasso_spectrum (A5), l1_svd_spectrum
  2.                        omp_spectrum, sbl_spectrum (A6)
  3.                        atomic_norm_denoise, AtomicNormSolution, vandermonde_frequencies (A1-A3)
  4. adaptive/covariance.py toeplitz_weighted_fit (A7)
  5. array/doa.py           kind "toeplitz_weighted"; label_parts longest prefix first
  6. verify/snapshot_doa.py [[source]] waveform, phase_rad; three key forms (T1)
  7. verify/sparse_doa.py   the sparse_doa stage; figures.render_sparse_spectra
  8. config/scenario_022_*.toml with [verify]; golden rows; data-001; docs
```

| Step | Module | Lines after (R10) | Notes |
| :--- | :--- | ---: | :--- |
| 1–3 | `array/sparse.py` *(new)* | ~430 | seven functions and one record; each solver ~60 lines with its docstring |
| 4 | `adaptive/covariance.py` | ~400 | 007's ~340 plus ~60 |
| 5 | `array/doa.py` | ~490 | 008's ~480 plus ~10 |
| 6 | `verify/snapshot_doa.py` | ~470 with `verify/pattern.py` | 008's ~430 for the two, plus ~40 |
| 7 | `verify/sparse_doa.py` *(new)*; `figures.py` (`figures/` after PR 7) | ~320; +50 | `render_sparse_spectra` in `figures/`'s arrays module (architecture-002 §3, PR 7; inferred) |
| 8 | settings and scenario readers | +35, +30 | in the modules the `refactor(scenario)` PR gives the snapshot tables |

---

## 6. Acceptance Criteria

Unit criteria live in `tests/test_sparse.py`, `tests/test_covariance.py` and `tests/test_doa.py`;
end-to-end ones in the `[verify]` tables of `config/scenario_022_*.toml`, run by
`tests/test_scenarios.py`; a run passes when every bound holds over its scored scans. `[verify]`
keys of `sparse_doa`: `resolved_methods` with `resolved_fraction_min`, `baseline_methods` with
`baseline_resolved_fraction_max` (006's meaning); `<label>_bias_min`, `<label>_bias_max` (smallest
and largest |mean error| over the sources), `<label>_rmse_min`, `<label>_rmse_max`,
`<label>_rmse_crb_max` (§3.4); `completion_error_max` (slow), `grid_offset_tolerance`,
`admm_iterations_max`. T1 uses 008's keys plus `<label>_rmse_min` and
`<kind>_indefinite_fraction_{min,max}`. §3.6 lists the files a run writes; A8, A9, A13, A17's δ = 0
row and the baseline halves of A12, A15 and A16 assert a failure.

| # | Criterion | Bound (measured) | Why this tolerance | Where |
| :--- | :--- | :--- | :--- | :--- |
| A1 | Atomic norm, noiseless, n = 16, f = (−0.18, 0.20), c = (1, 0.8e^{0.7j}), separation 0.38 ≥ 1/3, τ = 0: norm; T(u)'s third eigenvalue; `vandermonde_frequencies`; powers; **the dual read from the multiplier** (`AtomicNormSolution.dual`) | norm rtol 1e-8 (1.8000000000); third eigenvalue ≤ 1e-6 of the first (0); frequencies ≤ 1e-8; powers rtol 1e-6 (1.0, 0.8); `max_f \|Q\|` ≤ 1 + 1e-8 on 800 000 points (1 + 9.3e-10), `\|Q(f_k) − sign(c_k)\|` ≤ 1e-8 (9.3e-10), `Re xᴴq` = 1.8 to 1e-8 (1.8000000009) | a **numerical** oracle at n = 16 (no theorem covers it, §3.4), certified by weak duality ([1] (2.7)–(2.8), (2.16)–(2.17)): the dual's value meets the feasible point's Σ\|c_k\|; tolerance 1e-10 on the ADMM | `test_sparse.py` (slow: 5030 iterations) |
| A2 | MMV, L = 3, c `(2, 3)` unit-power from `default_rng([20261118, 23, 9002])`, A1's f, τ = 0: norm = Σ‖c_k‖₂; the Yang–Xie objective at (T/√n, W√n) equals it | rtol 1e-8 (4.23707992 all three; 11 534 iterations) | the lift's normalisation, settled (D96); numerical at n = 16 as A1 | `test_sparse.py`, slow |
| A3 | u ↔ f: `steering_u(u) = e^{−jπ(n−1)f} a(f)` at f = u/2 for u in {−0.97, −0.3625, 0, 0.5, 0.999}; `vandermonde_frequencies` returns [−1/2, 1/2); the conjugated map fails | ≤ 1e-13 (8.0e-15); the conjugated map's largest error over the set ≥ 1 (2.000) | a sign flip must fail loudly | `test_sparse.py` |
| A4 | `regularisation_parameter`: `"ast"` at n = 8, 16, 32 (σ = 1); the dual norm of 4000 noise draws at n = 16 exceeds it in ≤ 1 %; `"union_bound"` n = 16, p = 0.05: L = 1, 64 points; L = 4, 64 points, each exceeded in ≤ 0.05 of 4000 draws; `"ast"` raises for L > 1 | 9.6816, 13.6864, 19.6125 rtol 1e-9; 0.10 %; 10.6992 (0.0290), 14.6283 (0.0357) | closed forms; the Monte Carlo checks what each bound promises | `test_sparse.py` (draws slow) |
| A5 | `lasso_spectrum` KKT on G1 scan 0 (`default_rng([20261118, 23, 0])`, noise power 0.01), 64 grid, λ = τ = 1.368640, tolerance 1e-10: active atoms `\|a_gᴴr\|/λ`, inactive maximum, phase alignment | 1 ± 1e-6 (1.00000000 on four atoms: −0.34375, −0.3125, 0.34375, 0.375; 174 iterations); < 1 (0.930778); ≤ 1e-6 rad (6.5e-11) | optimality of the ℓ2,1 problem, independent of the solver | `test_sparse.py` |
| A6 | `sbl_spectrum` `"m_sbl"`, `"sbl1"` on `default_rng([20261118, 23, 9006])` (u −0.3 and 0.2, 10 dB each, L = 8, unit noise, signals `(2, 8)` then noise `(16, 8)`, 64 grid, known noise, tolerance 1e-10): stationarity at the two largest powers | 1 ± 1e-4 (M-SBL, at `n_iterations` = 5000, a cap it reaches: 0.9999999, 1.0000000, at most 1.000049 elsewhere; at the default 500, 0.9999896, 0.9999969 and 1.00696 elsewhere; with the draws in `(n_snapshots, n_rx)` order, 1.000347 elsewhere; SBL1, 3416: 1.0000000, 1.0000000, at most 1.000000 elsewhere) | [5] (22) = 0 (arXiv v1 PDF numbering), whatever form the update takes (D99) | `test_sparse.py` |
| A7 | `toeplitz_weighted_fit` on `default_rng([20261118, 23, 9007])`'s K = 24 unit white snapshots `(24, 16)`: Toeplitz input (first column 3, 0.5 + 0.2j, 0.1j, 0, …) unchanged; equals a BFGS (quasi-Newton) minimisation of its criterion, unloaded and at δ = 1 W; whitened Frobenius form (`whitening_matrix(R̂, diagonal_loading_w=δ)`) equals the criterion at both; criterion below `toeplitz_average`'s; Hermitian Toeplitz output; `R̂ + δI` not positive definite raises | ≤ 1e-12 (1.2e-16); ≤ 1e-6 (4.49e-8; 1.46e-8); rtol 1e-10 (8.1688905490; 1.8403163455); 8.16889055 < 200.865549; smallest eigenvalue −0.0041 unloaded (indefinite; the sample covariance's 0.0797), 0.2812 loaded | the closed form is the minimiser; BFGS converges to ~1e-8 | `test_covariance.py` |
| A8 | **G1 baseline fails (exact)**: G1's noiseless snapshot, λ = τ, tolerance 1e-6: the LASSO's peaks are the nearest grid points on 32 and 64 points | offsets exactly (0.01875, 0.0203125; 0.0125, 0.0109375) at `grid_offset_tolerance` 1e-12 (50 and 112 iterations) | a grid cannot do better at any SNR; the 256-point row of §3.3 (λ = 1e-3 τ, 2e5 iterations) is not a fast test | G1 (run once); `test_sparse.py` |
| A9 | **G1 baseline fails (Monte Carlo)**: `lasso_32`, `lasso_64`, `omp_64`, `sbl_64` bias | `lasso_32_bias_min` 0.015 (0.01875, 0.020313); `lasso_64_bias_min`, `omp_64_bias_min`, `sbl_64_bias_min` 0.009 (0.010938, 0.010938, 0.010781 the smaller of each pair) | the bias is the grid offset, 7–15 CRB deviations | G1 `<label>_bias_min` |
| A10 | **G1 current**: `atomic_norm` resolved; its RMSE over the CRB; bias | resolved ≥ 0.95 (1.000); `atomic_norm_rmse_crb_max` 1.5 (0.97, 1.07); `atomic_norm_bias_max` 0.0008 (0.000212; standard error 1.2e-4 at 200 scans) | [2]: AST near the bound at 20 dB | G1 `resolved_*`, `atomic_norm_rmse_crb_max`, `atomic_norm_bias_max` |
| A11 | **G1 existing comparison**: `iaa`, `spice`, `deterministic_ml` resolved and their RMSE over the CRB | resolved ≥ 0.95 (1.000 each); `iaa_rmse_crb_max`, `spice_rmse_crb_max` 2.0 (1.31–1.35, 1.33–1.45); `deterministic_ml_rmse_crb_max` 1.5 (0.96, 1.05) | 006's methods on a dense grid are not grid-biased; recorded beside the atomic norm | G1 `<label>_rmse_crb_max` |
| A12 | **S1 current, completion (exact)**: τ = 0 on the 8 observed samples recovers all 16 and both directions; basis pursuit on 64 points does not. Completion error = `‖x̂ − x‖₂/‖x‖₂` over all 16 samples | at tolerance 1e-10: error ≤ 1e-9 (4.07e-13), directions ≤ 1e-9 (1.4e-14); basis pursuit (exact constraint, 1e-12) offsets (0.0125, 0.0109375) and error ≥ 0.01 (0.0414) | [1] (2.5) against (5.1) | S1 `completion_error_max` (full window); `test_sparse.py`, slow (5443 iterations; 4257 even at 1e-8) |
| A13 | **S1 baseline fails**: `lasso_64` on the observed rows, pooled RMSE | `lasso_64_rmse_min` 0.010 (0.015221; floor 0.011745) | every on-grid estimate is a grid point, so each error is at least its truth's nearer offset (0.0125, 0.0109375): the floor is deterministic. The first source's bias is −0.0125 in every scan; the second's mean mixes −0.0109 and +0.0203 and is not keyed | S1 `lasso_64_rmse_min` |
| A14 | **S1 current**: masked `atomic_norm` resolved, RMSE | ≥ 0.89 (1.000 in 50, 99 % [0.8995, 1]); ≤ 0.010 (0.004261, 0.005712) | resolved at 20 dB on 8 elements, below the grid's bias; IAA is as good here (§3.3) and recorded | S1 `resolved_*`, `atomic_norm_rmse_max` |
| A15 | **G2 current, numerical regime**: `atomic_norm` resolves at 0.1875 (1.5/n), labelled numerical | resolved ≥ 0.94 (100/100, 99 % [0.9484, 1]); `atomic_norm_rmse_crb_max` 1.6 (1.19, 1.19); `lasso_64_rmse_min` 0.010 (0.013035; floor 0.0125, both truths 0.4 of a step from their nearer grid point) | below the proven bound; [1] Remark 1.2; the baseline keyed on its deterministic floor, as A13 | G2 `resolved_*`, `atomic_norm_rmse_crb_max`, `lasso_64_rmse_min` |
| A16 | **T1 baseline fails, current holds**: `toeplitz_music` RMSE at least 3 × MUSIC's measured 0.000290; `toeplitz_weighted_music` at most 1.41 × it; indefinite fractions | `toeplitz_music_rmse_min` 0.0009 (0.001226); `toeplitz_weighted_music_rmse_max` 0.00041 (0.000310), `music_rmse_max` 0.00038 (0.000290), each 1.3 × the measured value rounded up; `toeplitz_indefinite_fraction_min` 0.15 (0.228, 99 % [0.182, 0.280]); `toeplitz_weighted_indefinite_fraction_max` 0.03 (0/500) | the average fails at 10 dB at every K; AML holds the bound once K ≫ n (D98); RMSE standard errors 7e-6 at 500 trials | T1 |
| A17 | **AML's limit and its fix (slow)**: K = 20, 16 elements, T1's sources, 500 trials, RMSE pooled and over all trials: δ = 0, MUSIC on AML worse than on the sample covariance and indefinite often; δ = σ² (1 W), neither | δ = 0: RMSE ratio ≥ 10 (97.89; over the 92.2 % resolved, 7.24); indefinite fraction ≥ 0.85 (0.920, 99 % [0.884, 0.948]); at K = 64 ratio ≤ 2 (1.44). δ = σ²: ratio ≤ 1.8 (1.31); indefinite fraction ≤ 0.03 (3/500, 99 % [0.0007, 0.0218]) | [7] Remark 2 quantified; the unloaded row is the method's recorded limit, the loaded row the fix (D98) | `test_covariance.py`, slow |
| A18 | **AML in the paper's regime (slow)**: 5 elements, K = 256, 0 and 10 dB, 500 trials: AML-MUSIC not worse than MUSIC on the sample covariance, better at 0 dB | ratios to raw ≤ 0.9 at 0 dB (0.800), ≤ 1.05 at 10 dB (0.941) | reproduces [7] §V's claim at its M and N; no ordering against the average is keyed (at 0 dB the two are within 3 %) | `test_covariance.py`, slow |
| A19 | Cost: the fast suite's scans of the four configs (one of G1, G2, S1; three of T1) and A8's run-once check together; ADMM iterations per scan | ≤ 10 s (estimate 6.2–7.8 s before S1's references and the figures, D100); `admm_iterations_max` 5000 for G1 and G2 (2011 in 200 G1 scans, 2296 in 100 G2 trials) and 10 000 for S1 (5001, the maximum of 50 trials) | the fast suite's budget, with A1, A2 and A12 slow; non-convergence raises | `test_scenarios.py`; G1, G2, S1 |
| A20 | R10 and placement: every module of §5 under 800 (none past 500 but `figures.py` before PR 7); each §3.5 name in one module; `adaptive/` imports nothing from `array/` | as stated | 007 §3.6.2's rule | `test_conventions.py` |

---

## References

.. [1] G. Tang, B. N. Bhaskar, P. Shah and B. Recht, "Compressed sensing off the grid,"
       arXiv:1207.6053v3 (Prop. 2.1 eq. (2.2), (2.3), Lemma 2.2, Theorem 1.1, Remark 1.2, eqs.
       (2.5)–(2.8), (2.13)–(2.17), (5.1), Fig. 6). The journal version was not opened.
.. [2] B. N. Bhaskar, G. Tang and B. Recht, "Atomic norm denoising with applications to line
       spectral estimation," arXiv:1204.0562v2 (eqs. (3.4), (3.5), §3.2, §3.4 eqs. (3.6)–(3.8),
       Lemma 2, §5 (the noise estimate), Appendix D Lemma 5, Appendix E eq. (E.1)).
.. [3] Z. Yang and L. Xie, "Exact joint sparse frequency recovery via optimization methods,"
       arXiv:1405.6585v2 (eqs. (3), (12)–(15), Theorems 3–5).
.. [4] D. Malioutov, M. Çetin and A. S. Willsky, "A sparse signal reconstruction perspective for
       source localization with sensor arrays," *IEEE Trans. Signal Process.*, vol. 53, no. 8,
       pp. 3010-3022, 2005. Record only (not opened).
.. [5] P. Gerstoft, C. F. Mecklenbräuker and A. Xenaki, "Multi snapshot sparse Bayesian learning
       for DOA estimation," arXiv:1602.09120v1, 29 Feb 2016, the PDF (Table I, eqs. (10), (12),
       (17), (22), (26), (28) and the updates (SBL), (SBL1), (M-SBL), as numbered in that PDF; the
       arXiv HTML rendering of v1 numbers μ, Σ_y, the derivative, the noise estimate and the stop
       (11), (13), (23), (27), (29)); *IEEE Signal Process. Lett.*, vol. 23, no. 10,
       pp. 1469-1473, 2016 (record; its numbering not seen).
.. [6] D. P. Wipf and B. D. Rao, eq. (18), the M-SBL update, cited as [5]'s reference [8]. Not
       opened.
.. [7] H. Li, P. Stoica and J. Li, "Computationally efficient maximum likelihood estimation of
       structured covariance matrices," *IEEE Trans. Signal Process.*, vol. 47, no. 5,
       pp. 1314-1323, May 1999 (Theorem 1 eq. (14), eqs. (15), (19)–(21), (34), Remark 2, §V).
.. [8] T. Yardibi, J. Li, P. Stoica, M. Xue and A. B. Baggeroer, "Source localization and sensing:
       a nonparametric iterative adaptive approach based on weighted least squares," *IEEE Trans.
       Aerosp. Electron. Syst.*, vol. 46, no. 1, pp. 425-443, 2010.
.. [9] P. Stoica, P. Babu and J. Li, "SPICE: a sparse covariance-based estimation method for array
       processing," *IEEE Trans. Signal Process.*, vol. 59, no. 2, pp. 629-638, 2011.
.. [10] P. Stoica and A. Nehorai, "MUSIC, maximum likelihood, and Cramer-Rao bound," *IEEE Trans.
        Acoust., Speech, Signal Process.*, vol. 37, no. 5, pp. 720-741, 1989.
.. [11] B. Ottersten, P. Stoica and R. Roy, "Covariance matching estimation techniques for array
        signal processing applications," *Digital Signal Process.*, vol. 8, no. 3, pp. 185-210,
        1998. Record only; not built.
.. [12] scikit-learn 1.9.1, `Lasso`, `MultiTaskLasso`, `OrthogonalMatchingPursuit`,
        `ARDRegression` documentation (BSD-3-Clause): objectives and argument meanings only.
.. [13] M. Wang, doatools.py, https://github.com/morriswmz/doatools.py (MIT):
        `GroupSparseEstimator`, `SparseCovarianceMatching`; names only.
.. [14] YALL1 user's guide, versions beta3-beta5 (2009): the L1/L2 model. Licence not seen:
        structure only.
.. [15] FastAST, https://github.com/yrluo/fast-ast (MIT), after Hansen and Jensen,
        arXiv:1803.00862; it redistributes astlinespec's ADMM solver, whose licence was not seen.
        Structure only.
.. [16] Y. Li and Y. Chi, "Off-the-grid line spectrum denoising and estimation with multiple
        measurement vectors," *IEEE Trans. Signal Process.*, vol. 64, no. 5, 2016, arXiv:1408.2242
        (Theorem 3, eqs. (11), (22), Appendix E). Opened by this spec's method check.
.. [17] S. Boyd, N. Parikh, E. Chu, B. Peleato and J. Eckstein, "Distributed optimization and
        statistical learning via the alternating direction method of multipliers," *Found. Trends
        Mach. Learn.*, vol. 3, no. 1, 2011 (§3.3.1, §3.4.1). Not opened.
