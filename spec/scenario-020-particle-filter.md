# Scenario 020 — Fold-ambiguous initiation: particle filters and the Rao-Blackwellised comb

## Read this first

This scenario is about starting a track when the radar reads range rate only up to a fold. Each **scan**
(a look a second, from 0), S1, scenario 001's radar, gives a **plot**: a bistatic range, and a rate only
modulo the **rate period** L, wavelength times pulse repetition frequency (λ·PRF), 30.591 m/s. The true
rate is the plot's plus nL for an unknown **fold** n. **The problem:** at a track's **birth**, its first
plot, the rate prior N(0, (400 m/s)²) makes the belief a **comb**: one narrow Gaussian **tooth** per
fold, its **mass** the chance it is right, 68 above 10⁻³ (trial 0). A Kalman filter keeps one tooth, so
scenario 003 seeds range alone until a range-slope rule picks the fold at scan 9. **The idea:** a
**particle filter** carries the density as N weighted samples (**particles**; a **bank** holds all
tracks'), reweighted by the plot's likelihood and resampled when their effective sample size (ESS) falls
below N/2. Given the fold, range and rate are linear-Gaussian, so **Rao-Blackwellisation** (RB) samples
only the fold, each particle an exact Kalman filter on its tooth: N particles cover teeth, not a plane.

Every run is one filter on 500 trials of 20 scans (50 for the bootstrap at N = 10⁵), drawn from the
filters' model. **Coverage**: the share of trial-scans whose **credible set** (the fewest teeth with
99 % of the mass) holds the true fold, at least 0.99 if calibrated.
- Baselines: the extended and unscented Kalman filters (**EKF**, **UKF**), fed the folded rate, keep one
  tooth: right in 0.024 and 0.020 of trials (coverage ≤ 0.1, §6's A14, A15).
- Baseline: the **bootstrap** filter, particles from the prior: ESS/N 0.0040 at birth (≤ 0.01, A17);
  coverage 0.11 at N = 1000 (0.09 to 0.13 over draws; ≤ 0.5).
- Current: the **RB bank**, N = 1024: coverage 0.9935; worst scan 0.982 at birth, 0.990 to 0.996 after
  (≥ 0.97, A18); P(true fold) within 0.0063 (≤ 0.02) of the **exact comb**'s (the exact posterior, §2.1).

One PR, after scenario 012 and before or after data-002 (which adds `hit_bits` and `deletion_cause`,
§4.1): `tracking/particle.py`, the `particle_filter` stage. Edges: one distinct particle (§3.3), a truth
past ± 66 birth folds (§4.3), no periodic coordinate (§2.2), `[particle]` with no `[[target]]` (§5).

## 1. Status & Purpose

**Status: specified, not implemented.** It builds on scenarios 001 (S1: FMCW, 1 kHz PRF, map axes)
and 003 (the range-only seed, `initiator = "range_only"`, with a rate prior of
`max_bistatic_range_rate_mps`, the track-aided slope rule). It uses the tracker as built
(`tracking/motion.py`, `measurement.py`, `filters.py` with `TrackBank`: `ConstantVelocity.bistatic_range`,
`DirectStateMeasurement`), after scenario 012, whose `Singer` widens `motion.py` first (§5). Its
particle bank shares `TrackBank.hit_bits` and `deletion_cause`, which `spec/data-002-records.md`
adds; D65 says which `tracks.csv` columns a run fills and what merge order decides.
`spec/tracker-001.md` §1, §2, §3, §8 and §9 already carry D65 to D70.

| Section | What it fixes |
| :--- | :--- |
| §1.1 Upstream inspiration | What each piece is taken from, and which is baseline or current |
| §2 Overview | The scene, the chain from TOML to files, the one variant |
| §3 Parameters | Every number, the budgets, the mathematical contracts, the output files |
| §4 Decisions | D65 to D70, what is not built, the workstream boundary |
| §5 Build sequence | Each module touched, with its size after the change, and the random streams |
| §6 Acceptance | Analytic checks, the baselines failing, the current method succeeding |

### 1.1 Upstream inspiration

| Upstream | What it is | What radar-forge takes | Licence | Baseline or current |
| :--- | :--- | :--- | :--- | :--- |
| Särkkä (2013) [1] §7.3-§7.5 | SIR, sequential importance resampling (Alg. 7.4), the bootstrap filter (Alg. 7.5), the Rao-Blackwellised filter (Alg. 7.6, eqs. (7.36)-(7.47)), its optimal importance distribution for a discrete latent (7.48), ESS (7.27) | The bootstrap and RB algorithms as written, the discrete optimal proposal for the fold index | book (the author's PDF, personal use); written from equations | Bootstrap **baseline**; RB **current** |
| Arulampalam, Maskell, Gordon and Clapp (2002) [2] | SIR (Alg. 4), resampling (Alg. 2), ESS (50)-(51), the regularised particle filter (PF; §V-B.3, (73)-(78), Alg. 6) | The regularised PF's place (after resampling, covariance taken before); its Epanechnikov kernel is not taken (D68) | paper; written from equations | Baseline (SIR) |
| Douc, Cappé and Moulines (2005) [3] | Multinomial, residual (eqs. (4)-(5)), stratified and systematic resampling; the unbiasedness condition (3); order sensitivity of the last two (§2, closing remark; §3.4) | The four schemes and their definitions; E[Nᵢ] = N wᵢ as the oracle | arXiv preprint; written from equations | Oracle |
| Doucet and Johansen (2008, v1.1) [4] §3.4-§3.5 | Resampling, ESS = (Σ W²)⁻¹, resampling when ESS falls below a threshold, "typically N/2" | The ESS trigger and its default ratio 0.5 | tutorial; written from text | Current practice |
| Carmier, Kyrgyzov and Cournède (2017) [5] eqs. (13)-(15) | The regularised PF with a Gaussian kernel whose covariance is h² = α_h Σ, α_h = (4/(N(d+2)))^{2/(d+4)} (14), Σ the weighted covariance with the N/(N−1) factor (15) | `regularise`'s kernel, bandwidth and covariance | arXiv preprint; written from equations | Option |
| Stone Soup v1.9.1 [6] | `ParticlePredictor(proposal=None)`, `ParticleUpdater`, `ESSResampler`, `SystematicResampler`, `RaoBlackwellisedParticleUpdater`, `MCMCRegulariser`, `ParticleState.log_weight` | Vocabulary (log weights, the N/2 trigger, "Rao-Blackwellised"); **not an oracle**: its resamplers sort the particles by weight first, so the same offset gives another index set (A3), and its regulariser is a Markov chain Monte Carlo (MCMC) move, not Musso's kernel [11] | MIT; nothing copied | Cross-check of names |
| FilterPy 2.0.0 [7] | `multinomial_resample`, `stratified_resample`, `systematic_resample`, `residual_resample` | The four names. **Not an oracle**: its residual remainder is `weights − num_copies`, which gives E[Nᵢ] = (1.6, 1.4, 0) where N wᵢ = (1.2, 1.05, 0.75) (A4); fixed on FilterPy's master since | MIT; nothing copied | — |
| particles 0.4 [8]; pfilter 0.2.5 [9] | `SMC(..., ESSrmin=0.5)`, `essl`, `resampling(scheme, W)`; pfilter's linear weights and its copy of FilterPy's residual | The ESS ratio's default; pfilter is the underflow counter-example (A1) | MIT; nothing copied | — |
| MATLAB `trackingPF`, `resamplingPolicyPF` [10] | `ResamplingMethod` (`'multinomial'`, the default, `'systematic'`, `'stratified'`, `'residual'`), `MinEffectiveParticleRatio` 0.5, `StateEstimationMethod` (`'mean'`, `'maxweight'`) | The scheme strings, the ratio, the two point estimates | proprietary; names only | — |

"Marginalised particle filter" (Schön, Gustafsson and Nordlund 2005, not opened) and "mixture
Kalman filter" (Särkkä's name for it, after Chen and Liu) are the same filter.

---

## 2. Overview

S1 at the Duke Receiver, monostatic, as `config/scenario_001_fmcw_low_prf.toml`. The scene is at
plot level: the truth is a bistatic range and rate drawn from the filters' own prior and motion
model. Each scan's plot is that truth plus Gaussian noise of the map's quantisation variance (a
bin²/12), the rate folded into the rate period. Nothing is synthesised as IQ (receiver samples);
the map axes come from `pipeline.map_axes`, as `ScanTracker` takes them. Each filter is scored
per scan by coverage, P(true fold), ESS and NEES (normalised estimation error squared: the error
squared over the filter's own covariance, χ²(2) when the filter is consistent).

```
 bistatic rate (m/s)                     the prior, N(0, 400^2)
        ^             .  .  .  :  :  |  |  |  :  :  .  .  .
        |   teeth every 30.591 m/s, each 0.0345 m/s wide, weighted by the prior at the tooth
        |
  scan 0: ~68 teeth above 1e-3      scan 3: a few teeth      scan ~7: one tooth (P > 0.99)
        |   (the range slope separates adjacent teeth by 30.591 m more each second)
        +-----------------------------------------------------------------> scan
```

### 2.1 The chain

```
  config/scenario_020_fold_initiation.toml
          |  [scenario] [scans] [site.tx] [[burst]] (S1 verbatim) [receiver] [detection]
          |  [particle] [verify]
          v
  scenario.py, settings       ParticleSettings ([particle])                        WIDENED
  pipeline.map_axes           S1's range and rate bins, the rate period            UNCHANGED
          v
  verify/particle_filter.py   truth (n_trials, n_scans, 2) and plots, folded       NEW
          |
          +--> tracking/filters.py, measurement.py  EKF, UKF with the folded residual  UNCHANGED
          +--> tracking/particle.py  ParticleBank: bootstrap, N = 1000, 10^4, 10^5      NEW
          |                          RaoBlackwellisedBank: N = 256, 1024; and the
          |                          exact reference (below)
          |    tracking/motion.py   CoordinateLayout.weighted_mean_about               WIDENED
          v
  verify/particle_filter.py   coverage, P(true fold), ESS, NEES per filter per scan
          v
  particle.csv, fold_comb.csv, tracks.csv (trial 0, RB), particle.png (figures)
```

The **exact reference** is the RB bank with one particle per birth tooth (the window of §3.3,
133 teeth), its weights the closed-form comb, its folds drawn each scan from (7.48) on stream
`[seed, 2]`, and never resampled. The draw is degenerate here (the neighbouring folds lie 21.6
predicted sds away, 30.591 against 1.4146 m/s), so this bank is the exact posterior to the
batch oracle's 10⁻¹² (A11); it is the stage's reference, and a method too (D67).

### 2.2 Baseline and current

Read this first names them and §6 bounds them (baselines A14, A15, A17; NEES, blind to the comb,
A16; current A18, A19). One variant, **P1** `fold_initiation`: the subject is the density, and S1
is the repo's one waveform whose rate folds inside the prior. The no-fold case (a rate period
wider than the prior, as after dual-PRF pairing: no periodic measurement coordinate) is a unit
test: there the RB bank has one fold, every weight equal, and is the Kalman filter (A12). RB at
N = 256 shows what too few particles lose (A20); the EKF and UKF show what 003's range-only seed
and slope rule protect against.

---

## 3. Parameters

### 3.1 Radar, run and filters

| Parameter (TOML key) | Value | Source |
| :--- | :--- | :--- |
| `[scenario] name`, `seed` | `"scenario-020-fold-initiation"`, 20261118 | the seed every quoted run uses |
| `[scans] start_time_s`, `scan_period_s`, `duration_s` | 0.0, 1.0, 20.0 (20 scans) | S1's 1 s revisit |
| `[site.tx]`, `[[burst]]`, `[receiver]` | S1 verbatim: 9.8 GHz, 2 MHz, 1 ms chirp, 1 kHz PRF, 1 MHz sampling, 256 pulses | `config/scenario_001_fmcw_low_prf.toml` |
| `[detection] max_bistatic_range_rate_mps` | 400.0 | the rate prior's standard deviation, as 003's seed takes it (`scan_tracker.ScanTracker`); main's `settings.py` calls it "the fastest a target may open or close", yet as one sd D70 draws rates beyond it in 32 % of trials in expectation (34 % of the 500 drawn) |
| `[particle] n_trials` | 500 | rows of every bank; the 99 % coverage's binomial sd over 500 trials is 0.00445 |
| `initial_bistatic_range_m` | 18 158.2 | 003's scan-0 range; the filters never read it (the range seed is the first plot's) |
| `sigma_acceleration_mps2`, `acceleration_correlation_time_s`, `white_noise` | 1.0, 1.0, `"continuous"` | truth and every filter alike: continuous white-noise acceleration (CWNA), q = 2σ²τ = 2 m²/s³ on the bistatic range: the rate moves 1.4142 m/s (sd) a scan against L |
| `n_particles_rao_blackwellised` | [256, 1024] | §3.2: the comb's mass in teeth lighter than 1/N; 1024 is the current method, 256 shows the rule (A20) |
| `n_particles_bootstrap` | [1000, 10000, 100000] | 1000 is the RB bank's budget; each decade after shows the slow convergence, to 0.9 coverage at 10⁵ (reason inferred); the 100 000 run takes `n_trials_large` trials |
| `n_trials_large` | 50 | cost (§5) |
| `n_fold_sigma` | 5.0 | the fold-index window: ± 5 predicted standard deviations of each periodic component |
| `min_ess_ratio`, `resampling` | 0.5, `"systematic"` | D66 |
| `credible_levels` | [0.95, 0.99] | D69 |

### 3.2 Derived budgets

Re-derived in closed form, or from the streams of §5 for trial 0's row.

| Quantity | Value |
| :--- | ---: |
| λ; rate period L = λ·PRF (`Radar.rate_period_mps`, the glossary's v_period) | 0.0305911 m; 30.591067 m/s |
| Map bins: bistatic range, rate | 149.8962 m; 0.119496 m/s |
| Plot noise, a bin over √12: σ_R, σ_Ṙ | 43.2713 m; 0.034496 m/s |
| F, Q at T = 1 s (CWNA, q = 2) | [[1, 1], [0, 1]]; [[0.666667, 1], [1, 2]] |
| Birth window, n̂ ± ⌈k √(s² + σ_Ṙ²)/L + 1/2⌉ with s = 400 m/s, k = 5 (§3.3's one rule): fold indices; prior mass outside it, the continuous tail beyond its edges, at the worst plot offset (a plot at the edge of its fold; 3.661e−07 at its centre) | −66 … 66 (133 teeth); 3.733e−07 |
| Birth comb, trial 0: largest weight; teeth above 10⁻³; ESS of the enumerated comb | 0.030501; 68; 46.35 |
| A Gaussian comb's ESS/N for a flat prior over teeth: 2√π σ_Ṙ / L | 0.003997 (bootstrap median at birth: 0.00401) |
| Bootstrap ESS/N per later scan, σ√(σ² + 2τ²)/(σ² + τ²): the particle spread alone (τ = 1.4146 m/s); with the truth's own step added (τ = 2.0003 m/s) | 0.03447; 0.02438 (run median 0.0184 at N = 1000) |
| Mass a systematic draw of N particles from the birth comb leaves out, E Σ w (1 − N w)₊ over the folded rate: N = 256, 1024, 4096 | 0.0197, 0.0041, 0.0009 |
| Fold proposal window ± 5 sd: mass outside | 5.733e−07 |
| EKF birth posterior rate sd; NEES of a one-fold error, (L/sd)² | 0.03450 m/s; 7.864 × 10⁵ |
| 003's slope rule: least N with (σ_R/T)√(12/(N³ − N)) < L/6; its slope sd there | 10 scans; 4.7640 m/s (L/6 = 5.0985) |
| Trials whose true fold is 0 at birth (where the EKF is right) | 0.024 (12 of 500; 0.0305 expected) |

**For the user guide.** The ESS rows are why the bootstrap fails at birth whatever its N: 0.4 % of
its particles land within a tooth's width, and each later update keeps about 2 % of N. The RB bank
never samples the rate, only the fold, and can lose only the teeth lighter than 1/N at birth (the
mass-left-out row), which sets N = 1024.

### 3.3 Mathematical contracts

State `[bistatic_range_m, bistatic_range_rate_mps]` of `ConstantVelocity.bistatic_range(...)`,
positive receding. Measurement `(bistatic_range_m, bistatic_range_rate_mps)` from
`DirectStateMeasurement(state_layout, names, periods={"bistatic_range_rate_mps": L})`, the rate's
period L. This model is the stage's own: `ScanTracker` gives its period to range
(149 896 m) and unfolds the rate itself (`ScanTracker.unfold`), and stays as it is.

| Contract | Statement |
| :--- | :--- |
| Folded plot | z = (R + v_R, wrap(Ṙ + v_Ṙ)), v ~ N(0, diag(σ_R², σ_Ṙ²)), wrap into [−L/2, L/2) (`CoordinateLayout.wrap`, `interval="centred"`). Its rate density on [−L/2, L/2) is the wrapped normal Σₙ N(z_Ṙ + nL; Ṙ, σ_Ṙ²) |
| Fold index | The integer n with z_Ṙ + nL = Ṙ + v_Ṙ. Given n the measurement is linear-Gaussian: y = z + n L e_Ṙ = H x + v. The latent of the RB bank is n per periodic measurement coordinate |
| Birth | The first plot seeds range (σ_R) and the rate prior N(0, s²), s = `max_bistatic_range_rate_mps`, as 003's range-only `DirectStateInitiator`; the birth update then applies the plot's rate through `marginal(model, [rate])` |
| Exact birth posterior (the comb) | Σₙ wₙ N(x; mₙ, P), wₙ ∝ N(z_Ṙ + nL; 0, s² + σ_Ṙ²), mₙ and P the Kalman update on y = z_Ṙ + nL; P is the same for every tooth [1] eq. (7.47) with u = n |
| RB recursion | Per particle i: Kalman predict (7.41); fold drawn from the optimal discrete proposal (7.48), q(n) ∝ N(z + nL e_Ṙ; H m⁻ᵢ, Sᵢ) over the window \|n − n̂ᵢ\| ≤ ⌈k √S_ṘṘ / L + 1/2⌉, n̂ᵢ the fold nearest the prediction, k = `n_fold_sigma` (the one window rule, birth and scan: it covers ± k √S_ṘṘ about the prediction wherever the prediction sits in its fold; n̂ ± 1 per scan here); log weight += log Σₙ N(z + nL e_Ṙ; H m⁻ᵢ, Sᵢ), the proposal's normaliser ((7.43) with (7.48): the drawn fold's likelihood over its proposal probability); Kalman update (7.45) on the drawn fold's y, through the correction core (tracker-001 §3) with the measurement layout's periods removed, so the residual is not folded again. Mechanics: per track, the track's particles become the rows of one `TrackBank`; `filters.innovate(rows, _unfolded(model), TaylorLinearisation(), candidates, R)` scores them against that track's candidate unfolded plots (the union of the particles' windows, a handful of values), which gives every particle's candidate log-likelihoods for (7.48), each particle's own window masking the rest; `filters.update(rows, innovation, drawn_column)` is the Kalman update. A Python loop over tracks, commented: each track holds its own plot, and the scenario's 500 trial rows make 500 small calls a scan |
| RB birth | u₀ drawn from (7.48) at birth, which is the comb: one systematic draw of N indices over the window's closed-form weights (the window n̂ ± ⌈k √(s² + σ_Ṙ²)/L + 1/2⌉), weights then uniform (D67) |
| Bootstrap | Särkkä Alg. 7.5: propagate each particle through `transition` plus a draw of Q; log weight = log N(residual(z, h(x)); 0, R), the residual through the measurement layout (so folded); birth particles from the seed N([z_R, 0], diag(σ_R², s²)), weighted by the plot's rate alone, as the birth update |
| Log weights | Natural log, normalised by log-sum-exp: ℓᵢ ← ℓᵢ − log Σⱼ exp ℓⱼ (`scipy.special.logsumexp`). Linear weights underflow: (−1000, −1001, −1002) gives NaN, the stable answer (0.665241, 0.244728, 0.090031) |
| ESS | `effective_sample_size` = 1 / Σ wᵢ², how many equal particles the weights are worth, a count in [1, N] [1] eq. (7.27), [4] §3.5; resample when ESS < `min_ess_ratio` · N |
| Resampling | `resample(log_weights, *, scheme, rng)` returns ancestor indices `(n_tracks, n_particles)`. Positions, i = 0 … N − 1: multinomial, N uniforms on [0, 1); stratified, i/N + Uᵢ/N, Uᵢ ~ U[0, 1); systematic, i/N + U, U ~ U[0, 1/N), one U per track. Particle j owns [c_{j−1}, c_j) of the cumulative weights, so an index is the count of cumulative weights ≤ the position (`np.searchsorted(c, u, side="right")`), c's last entry set to 1. Residual: ⌊N wᵢ⌋ copies, then N − R multinomial draws with weights (N wᵢ − ⌊N wᵢ⌋)/(N − R), R = Σ⌊N wᵢ⌋ [3] eqs. (4)-(5). No sorting: stratified and systematic depend on particle order [3] §2 (closing remark) and §3.4 |
| Regularise | After resampling, xᵢ ← xᵢ + εᵢ, εᵢ ~ N(0, α_h Σ), Musso's Gaussian kernel [11]: the kernel's covariance h² = α_h Σ with α_h = (4/(N(d + 2)))^{2/(d+4)} [5] eq. (14) and Σ = N/(N − 1) Σᵢ wᵢ (xᵢ − μ)(xᵢ − μ)ᵀ [5] eq. (15), the unbiased factor at equal weights (with unequal weights it is 1/(1 − Σwᵢ²)). Σ is taken before resampling and the jitter applied after it, the placement of [2] §V-B.3 and Algorithm 6 (Carmier does not state it). Not Stone Soup's `MCMCRegulariser`, which moves particles by Metropolis-Hastings |
| Periodic mean | `CoordinateLayout.weighted_mean_about(values, weights, reference)` = wrap(reference + Σₖ wₖ residual(valuesₖ, reference)), wrapped into [−p/2, p/2) (the layout's default `interval="centred"`, as `_moments` wraps). `values` is `(..., k, n)` and `reference` `(..., n)`; `weights` is `(k,)` (the UKF's, possibly negative) or `(..., k)` (a bank's, one row per track). One-dimensional weights go through today's expression, `weights @ residual(values, reference[..., None, :])`, so `UnscentedTransform._moments` is unchanged to the bit; batched weights go through `np.einsum("...k,...kn->...n", weights, residual)`. The two agreed to the bit on the prototype's 5 × 7 case, which is not guaranteed in general, so A8 holds the UKF path to the bit and the batched path to a per-track loop of the 1-D form at `rtol=1e-14` |
| Point estimates | `particle_moments(bank)`: mean = `weighted_mean_about` with the max-weight particle as reference (a reference in the bulk, so a periodic coordinate averages the short way round, D69); covariance Σ wᵢ (rᵢ rᵢᵀ + Pᵢ), rᵢ = residual(xᵢ, mean), Pᵢ the particle's Kalman covariance (zero for a bootstrap particle), taken before resampling. `particle_mode(bank)`: the max-weight particle's state (its Kalman mean for the RB bank). MATLAB's `'mean'` and `'maxweight'` |
| Tooth | A particle's tooth is its fold index against this scan's plot, round((m_Ṙ − z_Ṙ)/L); the true tooth is round((Ṙ − z_Ṙ)/L) |
| Credible set and coverage | Per trial and scan, the teeth sorted by mass, the fewest whose mass reaches the level; the trial-scan is covered if the true tooth is among them. P(true fold) is the true tooth's mass; the MAP (maximum a posteriori) tooth is the heaviest, P(MAP) its mass. A calibrated filter covers, in expectation, the mean mass of its sets, at least the level, because the truth is drawn from its prior and model (the exact comb's 99 % sets cover 0.9986, A19) |
| NEES | 2-dof, against the moment-matched mean and covariance; for the EKF and UKF their own. Edge: a bootstrap bank whose weight sits on one distinct particle has a singular moment covariance, on which `metrics.nees` (a solve) raises; the stage sets those trial-scans to NaN before calling it, takes `nees_median` over the rest and writes their share as `nees_nan_fraction` (A17) |

### 3.4 Output files

Additions to `spec/data-001-formats.md` (with data-002's `scan` key): the run directory of an 020
run holds the three CSV (comma-separated values) files and the figure (`--no-figures` drops it);
no `truth.csv` (no IQ geometry).

| File | Content |
| :--- | :--- |
| `particle.csv` | One row per filter per scan: `filter` (`exact`, `rao_blackwellised_256`, `rao_blackwellised_1024`, `ekf`, `ukf`, `bootstrap_1000`, `bootstrap_10000`, `bootstrap_100000`), `scan`, `time_s`, `n_trials`, `n_particles` (empty for the Kalman filters), `coverage_95`, `coverage_99`, `true_fold_probability_mean`, `map_right_fraction`, `map_probability_mean`, `ess_ratio_mean`, `nees_median`, `nees_nan_fraction`, `moment_mass_near_mean` (posterior mass within 3 σ_Ṙ of the moment mean, mean over trials). After the comb collapses an RB bank keeps its dead-tooth particles until the next resampling, and none comes while ESS stays above the trigger, so `ess_ratio_mean` settles near 0.78 for N = 1024 (A18's run): this is weight on one tooth spread over duplicates and dead teeth, not a defect |
| `fold_comb.csv` | Trial 0: one row per filter (`exact`, `rao_blackwellised_1024`, `bootstrap_10000`) per scan per tooth holding mass above 10⁻⁶: `filter`, `scan`, `time_s`, `fold_index`, `bistatic_range_rate_mps` (the tooth's mass-weighted mean rate, not halved), `weight` |
| `tracks.csv` | Trial 0's RB track, data-002 §3.2's schema: `tracker` = `"rao_blackwellised"`, the moment-matched state and its covariance by data-002 §4.6's rule, `hit_history`, `n_lives`, `last_hit_time_s`, `age_scans`, and `deletion_cause` empty (Pd, the probability of detection, = 1, so every scan is a hit and the track is never deleted), and `score` empty (MHT's alone, data-002 §3.2). Before data-002 merges, data-001's columns (D65) |
| `particle.png` | Top: trial 0's comb (weight against rate) at scans 0, 1, 3, 6 and 9, exact and RB. Middle: `coverage_99` per scan per filter, the 99.9 % binomial band about 0.99 shaded. Bottom: `ess_ratio_mean` per scan, log scale |

---

## 4. Decisions

### 4.1 D65 — Particle filters live in `tracking/particle.py`, beside the loop

`ParticleBank(state_layout, states (n_tracks, n_particles, n_state), log_weights (n_tracks,
n_particles), **per-track columns)`: the per-track columns are `TrackBank`'s (`time_s`,
`track_id`, `status`, `n_hits`, `n_misses`, `n_scans`, `last_hit_time_s`, `nis`,
`measurement_index`, `existence`, data-002's `hit_bits`; no IMM mode columns), so data-002's
`lifecycle.lives_remaining` and writer read a particle bank as they read a `TrackBank`, and
`hit_history`, `n_lives`, `last_hit_time_s` and `age_scans` are filled the same way (A13). Its
`mean` and `covariance` properties are `particle_moments`, computed once per bank
(`functools.cached_property`; the bank is frozen, so the value cannot go stale), so gating can
read it. `RaoBlackwellisedBank` adds `covariances (n_tracks, n_particles, n_state, n_state)` and
`fold_index (n_tracks, n_particles, n_periodic)` (int64). Both are frozen; every function returns
a new bank; `take(rows)` keeps tracks, `resampled(ancestors)` replaces each track's particles by
its ancestors' with uniform weights. A run's `tracks.csv` fills the four columns A13 checks and
leaves data-002 §3.2's `deletion_cause` (never deleted, §3.4) and `score` (MHT's alone) empty. Whichever
of data-002 and this spec merges second puts `hit_bits` and `deletion_cause` on `ParticleBank`
(architecture-002 §4). If data-002 is in, this PR does, and A13 runs here; if not, this PR's
`tracks.csv` row has data-001's columns, and data-002's PR adds the rest and A13.

The functions are verbs over a bank, as `filters.py`'s are: `predict(bank, motion, time_s, *,
rng)`, `innovate(bank, model, measurements, noise_covariance)` (per track and measurement, the
log-likelihood of every particle and the track's predictive log-likelihood, log-sum-exp over
particles), `update(bank, innovation, assigned, *, rng)`, `effective_sample_size(log_weights)`,
`resample(log_weights, *, scheme="systematic", rng)`, `regularise(bank, covariance, *, rng)`,
`particle_moments(bank)`, `particle_mode(bank)`. `predict`, `innovate` and `update` dispatch on
the bank's type within `particle.py` only; `filters.py` and `Tracker` never see a particle bank.
`rng` is keyword-only and `None` by default, and a call that draws raises without one: the
bootstrap's `predict` (process noise) and the RB bank's `update` (folds). `update` adds the log
likelihoods (RB: draws each particle's fold first) and normalises; it never resamples. The caller
reads `particle_moments` and `effective_sample_size`, then calls `resample` when ESS falls below
`min_ess_ratio · N`, applies `resampled(ancestors)`, and then `regularise` if it is on: the
moments of §3.3 are taken before resampling.

Not a `Linearisation`: a linearisation hands the correction core a Gaussian, and the point of a
particle bank is a density that is not one. Not inside `Tracker`: the loop's gate, assignment
and lifecycle assume one Gaussian per row, and a hand-over from a collapsed comb to the loop is
a later spec's (§4.7). The scenario associates by truth label (as 012 D56), so the subject is
the density, not association.

### 4.2 D66 — Log weights, ESS, and four resampling schemes as Douc defines them

Weights are natural logs (§3.3), and `log_weights` has no unit suffix (each is a log of a
probability). ESS is compared with `min_ess_ratio · N`, 0.5 as Doucet-Johansen's "typically N/2",
particles' `ESSrmin`, MATLAB's `MinEffectiveParticleRatio` and Stone Soup's default threshold.

`resample` returns ancestor indices, takes `scheme` ∈ {`"multinomial"`, `"stratified"`,
`"systematic"`, `"residual"`} (the names FilterPy, particles, Stone Soup and MATLAB share),
default systematic, and `rng` keyword-only. The offset is half-open, [0, 1/N), and paired with
`side="right"`, so particle j owns [c_{j−1}, c_j): equal weights at U = 0 give the identity
[0, 1, 2, 3], and a zero-weight particle is never drawn; the other pairing (`side="left"`, which
belongs with Douc's (0, 1/n]) draws particle 0 at U = 0 when its weight is zero (A3). The two
pairings differ only on ties, which have probability zero for a random offset; the tests hit them
on purpose.

Two benchmarks are rejected as oracles. FilterPy 2.0.0's residual resampler (and pfilter's copy)
forms the remainder as `weights − num_copies`, mixing counts and weights; its offspring counts
are biased (A4). Stone Soup sorts particles by weight before building the CDF, so for the same
offset it returns another, equally valid, index set; Douc §2 (closing remark) and §3.4 say
systematic and stratified depend on order, so the repo never sorts and its test vectors are the unsorted ones (A3).

### 4.3 D67 — The Rao-Blackwellised bank: the fold index is the latent

The model is conditionally linear-Gaussian given the fold index (Särkkä (7.36) with u = n and
A, Q, H, R independent of u), so the bank carries per particle only n and a Kalman mean and
covariance. Three choices:

1. **The fold is drawn from its optimal proposal** (7.48), which Särkkä notes can be normalised
   when the latent is discrete; the window n̂ ± ⌈k √S_ṘṘ / L + 1/2⌉ covers ± `n_fold_sigma`
   predicted sds about the prediction, so the proposal's truncated mass is below 10⁻⁶ (at 5 sd,
   5.7e−7 two-sided). With the scenario's process noise the window is n̂ ± 1, three candidates of
   which one or two carry mass; the incremental weight is the normaliser, the predictive
   likelihood of the folded plot. The same rule gives the birth window, n̂ ± 66 here; a truth
   outside it (prior mass 3.7e−7) has no particle on its tooth, a miss the bank never recovers.
2. **Birth draws the comb.** u₀ is drawn from (7.48) by one systematic draw of N indices over
   the closed-form comb, so the bank starts with equal weights and teeth in proportion to their
   mass; a tooth of mass at least 1/N is always present. Enumerating the window instead (one
   particle per tooth, 133 here) is exact but leaves ESS/N at 0.349 (mean over trials), which the ESS
   trigger then resamples, dropping the light teeth that hold the truth in a few per cent of
   trials (D70). The enumerated comb, never resampled, is kept as the stage's exact reference
   (§2.1). Here it is exact, as the folds never branch (neighbours 21.6 predicted sds apart,
   §2.1), and, batched, faster than the RB bank (5.8 s against 34 s and 43.7 s at N = 1024, §5).
   It is the Gaussian-sum, multiple-hypothesis initiation (texts *unverified*). This scene does
   not exercise what the RB bank buys over it, which needs fold hypotheses that branch under a
   motion or clutter model this scene lacks (*inferred*).
3. **The Kalman step is the correction core**: each track's particles are the rows of a `TrackBank`
   handed to `filters.update` with the unfolded measurement, the measurement layout's periods
   removed (a private `_unfolded(model)` in `particle.py`), so the Joseph form, symmetrisation and
   the state wrap are the loop's. A second Kalman update in `particle.py` would be a second copy
   of the equation (tracker-001 principle 2).

### 4.4 D68 — The bootstrap proposal only; regularisation is Musso's Gaussian kernel

`ParticleBank` proposes from the transition (`proposal="bootstrap"`, Särkkä Alg. 7.5; Stone
Soup's `proposal=None`); bootstrap is the special case of SIR whose proposal is the transition
[1] p. 126, so no other string is accepted until a proposal is built. `regularise` (§3.3's Regularise row)
is the regularised PF of [2] with Musso's Gaussian kernel [11] in place of the Epanechnikov (76),
because the Gaussian's constant is closed form for any d and matches Stone Soup's `hopt` to six
digits (A7). It is off in the scenario: the bootstrap baseline is shown as published. The
docstring says it is not Stone Soup's `MCMCRegulariser`.

### 4.5 D69 — Point estimates about the max-weight particle; acceptance by coverage

`particle_moments` takes the mean about the max-weight particle through
`CoordinateLayout.weighted_mean_about` (factored out of `UnscentedTransform._moments`, bit for
bit; tracker-001 §3), so a periodic coordinate averages the short way round a reference that
lies in the bulk; for an antipodal pair no mean is right, and the function returns the one
about its reference, wrapped centred (−0.25 about 0.0, 0.25 about 0.5; A8). Stone Soup's `Angle` types
average circularly instead; pfilter ignores periodicity. `particle_mode` is the max-weight particle.

**For the user guide.** A bank is judged by the coverage of its fold credible sets and by its
P(true fold), never by NEES alone: on the comb the moment-matched NEES looks consistent while its
mean holds no mass (A16). NEES stays the test for the Kalman filters, where it shows them failing.

### 4.6 D70 — Truth from the prior; every filter on the same plots

Each trial's initial rate is drawn from the filters' prior N(0, (400 m/s)²), its motion from their
CWNA model, its plots from their noise model. So a shortfall in coverage (§3.3) is the filter's, not
the scene's. Every filter on the 500 trials sees the same plots, so a gap between them is the
filters', not the draw's. The bootstrap at N = 10⁵ runs its own 50 trials: they share the first 50's
initial rates and plot noise, so their scan-0 plots; their process noise differs, so later truths
and plots differ (up to 212 m in range). The finding that set the RB birth rule (D67): enumerating
the birth window (then ± 67, 135 teeth) and resampling at ESS < N/2 dropped the true tooth in 2 of
20 trials by scan 1 (trials 0 and 9, born at −1030.0 and −855.2 m/s on §5's streams, 2.6 and 2.1
prior sds out, teeth of mass below 1/135). An independent 500-trial run of that variant lost it in
4.0 % of trials by scan 1, its 99 % coverage pooling at 0.956, under `exact_coverage_99_min`; a
third rerun gave 4.4 % and 0.954, and 6.0 % and 0.937 with today's 133 teeth.

### 4.7 Deliberately not built

| Not built | Why |
| :--- | :--- |
| Handing a collapsed comb to `Tracker` (`Tracker.seed` with the winning tooth) | It needs a rule for when (P(MAP) > 0.99 is reached by scan 7 in half the trials, §6 A19) and changes 003's numbers; a later spec, measured against 003's slope rule |
| A particle bank inside `Tracker` (gating, global nearest neighbour, lifecycle on particles) | tracker-001 §1: the loop's filter is Gaussian; the Poisson multi-Bernoulli mixture (PMBM) filter is the precedent for a second filter beside it |
| Proposals other than the bootstrap (auxiliary, unscented, optimal for the state) | Särkkä Alg. 7.4 allows any; the scenario's point is made by Rao-Blackwellising, not by a better proposal for the rate |
| The Epanechnikov kernel (Arulampalam (76)) | Its normalising constant depends on the unit-ball volume of each d; the Gaussian's α_h is closed form (D68) |
| A range fold in the RB bank on S1 | S1's range period is 149.9 km against a 43 m seed; the bank handles every periodic measurement coordinate, and the test of A9 folds a range |
| Particle smoothing (Särkkä ch. 11) | Filtering only, as the loop |
| Merging duplicate RB particles after resampling | Duplicates carry identical Gaussians and cost only memory; merged, the bank becomes a Gaussian-sum filter, which the exact comb already is here (D67) |

### 4.8 Workstream boundary

This scenario claims:

```
config/scenario_020_fold_initiation.toml                   (with [verify])
spec/scenario-020-particle-filter.md                       (deleted by the implementing PR)
a row in the Scenarios table of docs/README.md; CLAUDE.md "Where things are" rows (particle
  filters: ParticleBank, RaoBlackwellisedBank, resample, effective_sample_size, regularise)
src/radar_forge/tracking/particle.py                       (new)
src/radar_forge/tracking/motion.py                         (CoordinateLayout.weighted_mean_about)
src/radar_forge/tracking/filters.py                        (UnscentedTransform._moments calls it;
                                                            no other change)
src/radar_forge/tracking/__init__.py                       (the particle module listed)
src/radar_forge/verify/particle_filter.py, verify/__init__.py (the "particle_filter" stage)
src/radar_forge/settings (settings/ after PR 4), scenario.py  ([particle]: ParticleSettings)
src/radar_forge/figures.py (figures/ after PR 7)           (render_particle)
scripts/regen_golden.py, tests/data/golden/fingerprints.csv  (two FINGERPRINT columns, one row)
tests/tracking/test_particle.py (new); tests/tracking/test_filters.py (the UKF bit-identity)
spec/data-001-formats.md (particle.csv, fold_comb.csv and the run-directory listing);
spec/tracker-001.md (already amended; the implementing PR re-points its 020 references at the code)
```

It edits `tracking/filters.py` only for the one line that calls `weighted_mean_about` (§5 step 1). It
consumes and never edits `TrackBank`, `tracking/{measurement,lifecycle,tracker,imm,pmbm}.py`,
`pipeline.py` (`map_axes`), `scan_tracker.py` (`ScanTracker`) and scenario 001's and 003's
configs. data-002's PR owns `lifecycle.lives_remaining`; `hit_bits` and `deletion_cause`, on
`TrackBank` and on the particle bank, follow architecture-002 §4. D65 lists the particle bank's
per-track columns, the `tracks.csv` columns a run fills and leaves, and the merge rule. PR 4 and PR 7
are architecture-002's splits of `settings.py` and `figures.py`; this PR edits whichever form is in.

---

## 5. Build Sequence

The build starts on main's tracker split: `motion.py`, `measurement.py` and `filters.py`, which holds
`TrackBank`. Sizes after are architecture-002's ledger, from `wc -l` today.

| Step | Module | Lines after | Notes |
| :--- | :--- | ---: | :--- |
| 1 | `tracking/motion.py` + `weighted_mean_about` | ≈ 610 (476 today, 012's `Singer` ≈ 120, this spec's 15) | A8; `filters.py` (600) calls it, one line, and `test_filters.py`'s UKF fixtures stay bit-identical |
| 2 | `tracking/particle.py` (new): log weights, ESS, `resample`, `regularise`, `particle_moments`, `particle_mode` | ~250 | A1 to A8 first, against the closed forms |
| 3 | `tracking/particle.py` + `ParticleBank`, `predict`, `innovate`, `update` (bootstrap) | ~420 | A6 (the Kalman degeneracy); A13 once `hit_bits` is in (D65) |
| 4 | `tracking/particle.py` + `RaoBlackwellisedBank`, `_unfolded`, the fold proposal | ~600 | A9 to A12. Past R10's 500-line warning, under 800; if it would pass 800, `tracking/rao_blackwellised.py` takes the RB bank (~200) |
| 5 | `settings.py` (427 today) or `settings/`, `scenario.py` (607) | +35, +25 | `ParticleSettings`; `[particle]` joins `scenario._OPTIONAL_TABLES`, and `Scenario.__post_init__`'s "need a [[target]]" check admits a scenario with `[particle]` and no `[[target]]` (D70 draws the truth); the radar tables are read as an IQ scenario's |
| 6 | `verify/particle_filter.py` (new), `verify/__init__.py` | ~380, +2 | the `particle_filter` stage, named for architecture-002's file; `[particle]`, `particle.csv`, `particle.png` and `render_particle` keep the short name (listed for the owner); A14 to A20 |
| 7 | `figures.py` (467 today) or `figures/` | +60 | `render_particle` |
| 8 | config, `regen_golden.py`, `fingerprints.csv` | — | `FINGERPRINT` gains `rb_true_fold_probability_mean` and `ekf_right_fold_fraction` over the run's scans; other rows' new cells `nan`; `FAST_SCANS` lists the config at 0 (cost, below) |

**Random streams** (the prototype draws exactly these): truth from `default_rng([seed, 0])`
(initial rates, `(n_trials,)` standard normals times s, then process noise `(n_trials, n_scans −
1, 2)` standard normals times the Cholesky factor of Q); plot noise from `default_rng([seed, 1])`
`(n_trials, n_scans, 2)`; the exact reference from `default_rng([seed, 2])`; bootstrap N from
`default_rng([seed, 3, N])`; RB N from `default_rng([seed, 4, N])`. Trials run in order, each
consuming its filter's stream in scan order.

**Cost**, 500 trials by 20 scans, looping over trials: exact 62.6 s, RB 256 72.6 s, RB 1024
285.8 s, EKF and UKF 14.4 s, bootstrap 1000 55.6 s, 10 000 635.5 s, 100 000 (50 trials) 152.1 s.
Trials batched as rows of one bank (D65's layout), two runs: exact with EKF and UKF 20 s, exact
alone 5.8 s; RB 1024 34 s and 43.7 s; bootstrap 10 000 143.5 s and 100 000 142.5 s (second run).
Three scans of the eight filters exceed the fast suite's 10 s over every config, so `FAST_SCANS`
lists the config at 0, as 012 does (today's mechanism: `test_scenarios.py` marks a 0 entry
`slow`, `regen_golden.fingerprint_scans` returns 3 for it); the fast tier keeps the unit tests
not marked `slow`, A10's 500 combs among them.

---

## 6. Acceptance Criteria

Unit criteria in `tests/tracking/test_particle.py` (and A8's bit-identity in
`tests/tracking/test_filters.py`); scenario criteria in the `[verify]` table of
`config/scenario_020_fold_initiation.toml`, run by `tests/test_scenarios.py`. Monte Carlo
items state trials and interval and use the streams of §5; the `[verify]` items run in the slow
tier (`FAST_SCANS = 0`, §5), and a unit item marked `slow` says so. A "rerun" is a batched run of
the same streams: Kalman filters and exact comb equal to the digit, particle banks in distribution.

`[verify]` holds `stages = ["particle_filter"]` and: `ekf_coverage_99_max = 0.1`,
`ekf_wrong_fold_nees_min = 1.0e5`, `ukf_coverage_99_max = 0.1`,
`exact_birth_moment_mass_near_mean_max = 0.05`, `bootstrap_1000_coverage_99_max = 0.5`,
`bootstrap_birth_ess_ratio_max = 0.01`, `rb_coverage_99_min = 0.97`, `rb_coverage_95_min = 0.92`,
`rb_true_fold_probability_error_max = 0.02`, `exact_coverage_99_min = 0.97`. The two birth keys
read scan 0; every other key reads every scan the run holds (coverage per scan, the error as a
mean over trial-scans), so the three-scan run judges all of them on scans 0 to 2. A run passes when every key holds its bound.

| # | Criterion | Bound | Measured | Why that bound | Where |
| :--- | :--- | :--- | :--- | :--- | :--- |
| A1 | Log-sum-exp: log weights (−1000, −1001, −1002) normalise to softmax(0, −1, −2); linear weights give NaN | (0.665241, 0.244728, 0.090031) `rtol=1e-12` | as stated; naive [nan, nan, nan] | closed form; pfilter's linear weights are the counter-example | `test_particle.py` |
| A2 | ESS: uniform N = 4; (0.5, 0.25, 0.125, 0.125); one-hot | 4, 2.909091, 1, `rtol=1e-12` | 4.000000, 2.909091, 1.000000 | closed forms (7.27) | `test_particle.py` |
| A3 | Systematic indices, N = 4, U = 0.125: w = (0.1, 0.2, 0.3, 0.4) → [1, 2, 3, 3]; (0.4, 0.3, 0.2, 0.1) → [0, 0, 1, 2]; equal weights, U = 0 → [0, 1, 2, 3]; w = (0, 0.5, 0.5, 0), U = 0 → [1, 1, 2, 2] | exact | as stated; Stone Soup's sorted order gives [2, 1, 0, 0] on the second, and `side="left"` gives [0, 0, 1, 2] and [0, 1, 1, 2] on the last two | the formula is the oracle; no published index vector exists | `test_particle.py` |
| A4 | Unbiasedness E[Nᵢ] = N wᵢ, w = (0.4, 0.35, 0.25), N = 3, 40 000 draws per scheme, `default_rng([20261118, 9])` | every \|z\| ≤ 4 | max \|z\| 0.88, 0.76, 0.93, 0.95 (multinomial, stratified, systematic, residual); the `w − copies` remainder gives (1.596, 1.404, 0.0), \|z\| 161.4 | Douc (3); 4 sd over 12 z-scores. `slow` | `test_particle.py` |
| A5 | Residual remainder weights for N w = (1.2, 1.05, 0.75) | (0.2, 0.05, 0.75) `rtol=1e-12` | (0.2, 0.05, 0.75) | Douc (5) | `test_particle.py` |
| A6 | Kalman degeneracy: bootstrap PF on x_k = 0.9 x + v (q = 1), y = x + w (r = 1), x₀ ~ N(0, 1), T = 50, 40 runs at each N ∈ {100, 400, 1600, 6400}, runs `default_rng([20261118, 4, s])`: RMS(PF mean − Kalman filter (KF) mean) · √N | < 2.0 at every N; the slope of log gap on log N reported, not bounded | 1.198, 1.162, 1.116, 1.355 (slope −0.476); a second implementation 1.10, 1.05, 1.12, 1.07, 1.08 (to N = 25 600, slope −0.502); an independent textbook bootstrap 1.220, 1.185, 1.473, 1.246 | the Monte Carlo rate N^{−1/2} with its constant, which moves with the draw order and with when the mean is read (before or after resampling): 2.0 is 1.36× the largest of 13 measurements over three implementations. `slow` | `test_particle.py` |
| A7 | `regularise`: √α_h at (d, N) = (1, 1000), (2, 1000), (4, 1000), (2, 100); covariance after jitter, N = 1000, d = 2, 200 draws: mean trace ratio to the pre-jitter weighted covariance | 0.266065, 0.316228, 0.400856, 0.464159 `rtol=1e-6`; within 4 × 0.0197/√200 = 0.0056 of 1 + α_h = 1.1 | as stated (Stone Soup `hopt` equal to 6 digits); 1.10091; a rerun on another cloud 1.0982 (sd 0.0185) | Carmier (14); the jitter adds α_h Σ. `slow` | `test_particle.py` |
| A8 | `weighted_mean_about`: period 1, equal weights at (0.0, 0.5) about 0.0 and 0.5; (0.9, 0.1) about 0.9; `particle_moments` with weights (0.2, 0.5, 0.3) at (0.95, 0.05, 0.15); every UKF fixture of `test_filters.py` before and after the refactor | −0.250, 0.250, 0.000 (`interval="centred"`, the layout's default; 0.750 for the first only under `interval="nonnegative"`, which the function does not use); mean 0.060000, variance 0.004900 (the naive mean 0.26); UKF bit for bit; batched `(n_tracks, k)` weights against a per-track loop of the 1-D form, `rtol=1e-14` | as stated, through the repo's `CoordinateLayout.wrap` and `residual`; the batched form equal to the bit on a 5 × 7 case | the reference decides an antipodal mean; D69 | `test_particle.py`, `test_filters.py` |
| A9 | RB on a folded range: prior N(650, 300²) m, L = 1000 m, z = 150 m, σ = 5 m | comb weights 0.499993 at m = 0, 1 and 7.5e−6 at m = −1, 2, `atol=1e-6`; \|w_RB − w_closed\| ≤ 1e−12; modes 150.139 and 1149.861 m, sd 4.999 m; EKF NEES 0.0 (truth 150 m) and 40 000.0 (truth 1150 m); moment-matched NEES 1.000 at both; mass within 50 m of the moment mean 0 | 1.67e−16; as stated | closed form | `test_particle.py` |
| A10 | RB birth on S1 equals the closed-form comb N(z + nL; 0, s² + σ_Ṙ²), every trial | max \|Δw\| ≤ 1e−12 | 3.1e−17 over 500 trials | the enumerated comb is (7.47) at birth | `test_particle.py` |
| A11 | RB weights over scans 0 to 4 of S1 trial 0 equal a batch oracle: each fold sequence's joint Gaussian likelihood of all unfolded plots, N(Y; A m₀, A P₀ Aᵀ + C (I ⊗ Q) Cᵀ + R̄), whitened by one Cholesky factor | `rtol=1e-9` on weights above 1e−6 | max relative 1.714e−12 (the exact reference on trial 0, scans 0 to 4: 5 weights above 1e−6, largest 0.857786) | recursive against batch: two routes to one posterior | `test_particle.py` |
| A12 | No fold: with the rate's period removed, the RB bank is the Kalman filter: one fold, equal weights, means and covariances equal `TaylorLinearisation`'s over 20 scans | `rtol=1e-12` | identity (one correction core, D67) | the degenerate case the method must reduce to | `test_particle.py` |
| A13 | A particle bank's per-track columns: scripted hits and misses on a 3-track bank give `hit_history`, `n_lives`, `age_scans`, `last_hit_time_s` (data-002 §4.1-§4.3) per scan | exact | identity (the columns are `TrackBank`'s, D65) | data-002 A2's oracle rows (its §5), on a particle bank; runs from whichever PR merges second (D65) | `test_particle.py` |
| A14 | **Baseline fails, EKF**: fraction of trial-scans whose true fold the EKF holds (its 99 % interval is one tooth); NEES of the trials on a wrong fold | `ekf_coverage_99_max = 0.1`; `ekf_wrong_fold_nees_min = 1.0e5` | 0.024 at scans 0, 1, 9 and 19 (the trials whose true fold is 0: 0.024 (12 of 500)); wrong-fold NEES at least 7.81 × 10⁵, median 6.37 × 10⁷ over all trials at birth | one tooth of ~68; a wrong fold's NEES is about (L/sd)² = 7.86 × 10⁵, and (L − 3σ_Ṙ)²/sd² = 7.81 × 10⁵ with the plot 3σ_Ṙ toward the wrong fold (the measured smallest) | `[verify]` |
| A15 | **Baseline fails, UKF**: as A14 | `ukf_coverage_99_max = 0.1` | right fold 0.020 (10 of 500) at scans 0, 1, 9 and 19; at birth NEES median 6.91 × 10⁴, and 78.3 on its own right-fold trials: its sigma points span ±566 m/s, many folds, and the measurement layout wraps them; from scan 1 its sigma points lie inside one fold and it is the EKF (one tooth, wrong-fold NEES at least 7.81 × 10⁵) | the unscented transform carries one Gaussian too | `[verify]` |
| A16 | **NEES cannot see the comb**: the exact posterior's moment-matched NEES at birth, and its mass within 3 σ_Ṙ of the moment mean | `exact_birth_moment_mass_near_mean_max = 0.05` (the largest over trials, scan 0) | NEES median 1.425 at birth, inside χ²(2)'s 99 % interval [0.0100, 10.5966]; over all scans 0.9826 of trial-scans inside; mass at birth: largest 0.030, median 0 | D69; 0.05 is 1.7× the largest of 500 trials | `[verify]` |
| A17 | **Baseline fails slowly, bootstrap**: ESS/N at birth; 99 % coverage at N = 1000, 10 000, 100 000 | `bootstrap_birth_ess_ratio_max = 0.01`; `bootstrap_1000_coverage_99_max = 0.5` | ESS/N median 0.00401 (N = 1000), 0.00398 (10 000); coverage pooled over scans 0.108 (stream `[seed, 3, 1000]`; 0.088 to 0.125 over 13 other draws), 0.534, 0.901 (50 trials); \|P_boot − P_exact\| of the true fold 0.73, 0.418, 0.112 (mean over trial-scans); MAP right at scan 19 in 0.11, 0.526, 0.900 of trials (5 of 50 end on a wrong fold at 100 000), the exact comb's in 1.000. Rerun: ESS/N 0.00407, 0.00401; coverage 0.111, 0.535, 0.901; error 0.733, 0.417, 0.104; MAP right 0.110, 0.526, 0.900; NEES NaN (one distinct particle) in 0.0033 of trial-scans at N = 1000 (33 of 10 000) | the 2√π σ_Ṙ/L = 0.0040 law; 0.5 is far above N = 1000's and below the level. `slow` | `[verify]` |
| A18 | **Current succeeds, RB N = 1024**: coverage of the 99 % and 95 % sets on every scan; mean \|P_RB(true fold) − P_exact(true fold)\| | `rb_coverage_99_min = 0.97`; `rb_coverage_95_min = 0.92`; `rb_true_fold_probability_error_max = 0.02` | 99 %: worst scan 0.982 (scan 0, stream `[seed, 4, 1024]` batched; 0.978 to 0.988 over other birth draws), 0.990 to 0.996 after scan 0, pooled 0.9935; 95 %: worst 0.948 (scan 0, where the exact comb also has 0.948), pooled 0.9857; error 0.0063. Rerun: 0.982, 0.9946; 0.952, 0.9873; 0.0052 | 500 trials: 0.99 − 4.5 sd = 0.9700 (sd 0.00445), whose exact binomial tail P(coverage ≤ 0.970 \| 0.99) is 2.1 × 10⁻⁴ a scan, not the normal 3.4 × 10⁻⁶; at scan 0 a drawn bank expects about 0.983, not 0.99, so 0.97 sits about 5.6 sds of the draw below it (sd 0.0023 over 300 birth draws); and 0.95 − 4.5 sd = 0.9061 (sd 0.00975), raised to 0.92 since the measured worst is 0.948; 0.02 lies between N = 1024's error and N = 256's 0.031 (A20), the scale of the birth mass left out, 0.0041 and 0.0197 (§3.2), so it fails a bank short of the 1/N rule (inferred); `slow` | `[verify]` |
| A19 | The exact comb: coverage on every scan; the first scan with P(MAP) > 0.99; MAP right at that scan; against 003's slope rule at scan 9 | `exact_coverage_99_min = 0.97` | worst scan 0.992, pooled 0.9986; median 7, 90th percentile 8 (latest 10; 47 % of trials by scan 6); MAP right 1.000 (500 of 500); slope rule right 1.000 against the exact MAP's 1.000 at scan 9 | the reference the RB is measured against; calibrated by D70 | `[verify]` |
| A20 | RB at N = 256: coverage | reported, not bounded | worst scan 0.966, pooled 0.9682 (mean error in P(true fold) 0.031); rerun 0.970, 0.9744 (0.027) | shows the 1/N mass rule of D67 | `particle.csv` |

---

## References

.. [1] S. Särkkä, *Bayesian Filtering and Smoothing*, Cambridge University Press, 2013 (the
       author's PDF): §7.3, Algorithm 7.4, eqs. (7.27)-(7.30); §7.4, Algorithm 7.5,
       eqs. (7.34)-(7.35); §7.5, Algorithm 7.6, eqs. (7.36)-(7.48).
.. [2] M. S. Arulampalam, S. Maskell, N. Gordon and T. Clapp, "A tutorial on particle filters
       for online nonlinear/non-Gaussian Bayesian tracking," *IEEE Trans. Signal Process.*,
       vol. 50, no. 2, pp. 174-188, Feb. 2002: eqs. (50)-(51), Algorithms 2, 4 and 6, §V-B.3,
       eqs. (73)-(78) (equation numbers seen; their contents are images in the copy read).
.. [3] R. Douc, O. Cappé and E. Moulines, "Comparison of resampling schemes for particle
       filtering," arXiv:cs/0507025, 2005: §2.1-§2.4 and the closing remark of §2, §3.4, eqs. (3)-(5).
.. [4] A. Doucet and A. M. Johansen, "A tutorial on particle filtering and smoothing: fifteen
       years later," version 1.1, Dec. 2008: §3.4-§3.5 (section level; the ESS is unnumbered).
.. [5] P. Carmier, O. Kyrgyzov and P.-H. Cournède, "A critical analysis of resampling
       strategies for the regularized particle filter," arXiv:1705.04219, 2017: eqs. (13)-(15).
.. [6] Stone Soup, v1.9.1, https://github.com/dstl/Stone-Soup, MIT licence:
       `stonesoup/predictor/particle.py`, `updater/particle.py`, `resampler/particle.py`,
       `regulariser/particle.py`.
.. [7] FilterPy, v2.0.0, https://github.com/rlabbe/filterpy, MIT licence:
       `filterpy/monte_carlo/resampling.py`.
.. [8] particles, v0.4, https://github.com/nchopin/particles, MIT licence: `core.SMC`,
       `resampling`.
.. [9] pfilter, v0.2.5, https://github.com/johnhw/pfilter, MIT licence.
.. [10] MathWorks documentation: `trackingPF`, `resamplingPolicyPF` (property names, read through
        a summariser; not letter-verified).
.. [11] C. Musso, N. Oudjane and F. Le Gland, "Improving regularised particle filters," in
        *Sequential Monte Carlo Methods in Practice*, Springer, 2001 (not opened: *unverified*).
