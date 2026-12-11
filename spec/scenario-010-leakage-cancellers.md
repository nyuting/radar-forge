# Scenario 010 — Adaptive cancellers on 005's leakage scene: FBLMS, training weights, RLS and the lattice, the Doppler-extended basis

## Read this first

This scenario cancels a continuous noise radar's leakage and near clutter (005's scene) with filters
that learn the echoes as samples arrive. There the code's leakage and four static echoes within 192
samples of delay sit 41 dB over the noise. 005 refits least squares on the record it filters: once a
scan, it leaves a swaying echo in; every few milliseconds, its weight jumps leave false Doppler
lines; either way it cancels a slow target at the echoes' delays. Here weights come from samples
already seen: FBLMS (fast block least mean squares) nudges them every 192 samples; RLS (recursive
least squares) re-solves each sample; training weights are solved once on target-free scans and
held. Runs read **baseline** → **current**: a textbook shortcut expected to miss by a stated amount
→ this spec's method; a bare dB is the residual over the receiver noise (0 is noise alone):

- F1, static echoes: FBLMS restarted from zero each scan, 15 dB → warmed up (D48), 0.11 dB.
- F2, an echo swaying at 2 Hz: 005's one fit a scan, 21.18 dB → FBLMS, 0.28 dB.
- F3, the echo at 50 Hz: FBLMS at its default step 0.1, 14 dB → step 0.8, 2.5 dB (the derived best
  step, 0.846, rounded down to one A5 checks).
- W1, a small aircraft among the echoes: 005's refits cancel it, SINR (signal to interference and
  noise) ≤ −245 dB → training weights, within 0.06 dB of the echo-free map's.
- W2, one echo drifting 0.108° a second: held weights cancel 19 dB less after 150 s and lose the
  small aircraft; no per-scan canceller both keeps it and follows the drift (decision D76).
- R1, RLS on F2's samples (a slow test): 0.2176 dB; misadjustment plus lag predict 0.2292 dB.
- Build, in architecture-002's build order (§1, §5): 010a (order 1), FBLMS and F1–F3; 010b (orders
  5–8, after refactor PRs 4, 5, 7), training weights, RLS and its lattice, W1, W2, R1.
- Edges: the settings refuse the key values §3.2 lists, and the functions the inputs D46, D72 and
  D74 list; a target in a training scan is cancelled like clutter (D71).

## 1. Status & Purpose

**Status: specified, not implemented; built in two pull requests (PRs), 010a and 010b, as 011 was.**
Both depend on scenario 005 (built: the continuous noise radar, its leakage and near-clutter scene,
the circular stream, the `leakage` stage and `CancellationResult`) and on architecture-002's
maths-unchanged refactor PRs 1 and 2: PR 1, `refactor(adaptive): covariance and cancellation`, moves
`clutter.py` to `adaptive/cancellation.py` with the keyword `diagonal_loading_fraction`; PR 2 moves
`propagation.py` to `propagation/free_space.py`. None is specified again.

- **010a, FBLMS** (F1–F3, D46–D50, A1–A23) adds `adaptive/lms.py`. It builds first, at order 1 of
  architecture-002's "Build order", on the merged names: `settings.py` (or `settings/` if refactor
  PR 4 lands first), `pipeline.scan_iq` and `pipeline.scan_products`, the `leakage` stage in
  `verify/leakage.py`, `verify/stepper.py`, `[scans]` and `FAST_SCANS`.
- **010b, training weights, RLS and the least-squares lattice, the Doppler-extended basis** (W1, W2,
  R1, D71–D76, A24–A46) adds `adaptive/recursive.py`. It lands after 010a, at orders 5–8 of
  architecture-002's "Build order" (its size ledger's "Phase 6"), on 010a's `adaptive/lms.py`,
  `cancel`'s `"fblms"` branch, `fill_notch` after least squares only (D50) and
  `expected_cancellation_depth_db` at `n_basis = 0` (D49), and after refactor PRs 4
  (`refactor(scenario): settings and loaders by domain`), 5
  (`refactor(pipeline): IQ simulation out`) and 7 (`refactor(figures): by family`), which make
  `settings.py`, the scan generator `scan_iq` and `figures.py` into `settings/`, `simulate/iq.py`
  and `figures/`. Otherwise it builds on 010a's names, `units.power_to_db` and the canceller family
  taking the reference first.

**Words**, each used in this one sense below:

- **Leakage**: the transmitter's code reaching the receiver directly, before any echo;
  **near clutter**: echoes within the taps, four static; F2, F3 and W2 add a moving copy of one. A
  **canceller** estimates the echoes from the reference and subtracts them. **Reference** x: the
  transmitted noise code, known. **Surveillance** s: the received stream (echoes, target, noise).
  **Residual** e: s less the canceller's echo estimate; **residual over the noise**, its power per
  sample over the receiver noise, dB. **Disturbance**: leakage and clutter.
- **CPI** (coherent processing interval): here a **scan**'s one burst, 819 200 samples (102.4 ms),
  one range–Doppler map; a scan comes every 1 s (every 30 s in W2). **Lag**: one sample of delay,
  37.474 m of bistatic route; the **taps** (K, or N in FBLMS's formulas), the 192 lags a canceller
  models. **005 P1, P2, P3**: 005's static-leakage, 2 Hz-echo and distorted-transmitter variants.
- **INR**, **CNR**: interference- and clutter-to-noise ratio per sample. **SNR**, **SINR**: signal
  to noise, and to interference plus noise, at the target's cell of the map.
- **Depth** (CA, clutter attenuation): surveillance power over residual power, dB; its **ceiling**
  `10 log10(1 + INR)` leaves only the noise. **Floor rise**: the 216 cells about the target over the
  **clean** map's, the same scan synthesised with no disturbance. A **detection** is a CFAR
  (constant false-alarm rate) cluster; CA-CFAR averages neighbour cells.
- **LS** (least squares) **fits**, on the delay basis X (rows `[x[n], …, x[n−K+1]]`): **full-CPI**,
  one fit; **batched**, each batch of B samples on itself (T_B = B/f_s); **sliding**, each hop of H
  samples with weights fitted on H + 2E samples about it (T_hop = H/f_s). The full-CPI and batched
  fits are ECA (extensive cancellation algorithm) and ECA-B at Doppler depth P = 0; [3] (eqs. (8),
  (11)) and [7] (eq. (30)) fit them on the Doppler-extended basis below. A **solve** is one Cholesky
  solve of a fit's **Gram** XᴴX; a **parasitic line**, the false Doppler line a fit's weight jumps
  leave at multiples of 1/T_hop from the echo. **Wiener weights**: the best fixed weights;
  `wiener_smi` estimates them on the CPI by sample matrix inversion (SMI).
- **LMS** (least mean squares) steps the weights against the error's gradient, **block LMS** once a
  block of L samples; **FBLMS** is block LMS by FFTs (fast Fourier transforms), Shynk's overlap-save
  FDAF (frequency-domain adaptive filter) [1]. **Step** μ: an update's size. **Misadjustment** M:
  the residual the weights' scatter adds, over the noise. **Lag error**: what a moving echo leaves
  as the weights trail it; the **lag model**, its closed form (§3.5; §3.7 for RLS).
  **Warm-up and rewind** (D48): adapt over the CPI's first W samples, discard that output, and
  filter from sample 0 with the weights reached.
- **RLS** updates the LS solution each sample, its memory fading by the **forgetting factor** λ
  (about 1/(1 − λ) samples); its **a priori** residual uses the weights from before the sample.
  The **lattice** (least-squares lattice) computes the same filter stage by stage.
- **Training weights**: one LS solve over target-free scans before scan 0, held for every scan.
  The **Doppler-extended basis** adds copies of X shifted ±1 … ±P Doppler bins.

**What is emulated and what is configured.** A streaming receiver runs the filter without a break:
its weights are converged when a CPI begins, a sample's output waits only for the end of its block
(L = 192 samples, 24 µs), and no later surveillance sample changes it. 005 synthesises no such
stream (each scan is a separate 102.4 ms CPI with a new code; the 0.9 s between CPIs does not exist;
§4.12), and the warm-up and rewind (D48) stand in for it: the first W samples of each CPI are
filtered with weights learned up to W samples ahead, with the latency and causality §2.2 gives.
005's full-CPI fit sees all 102.4 ms, its sliding fit 3.25 ms past each block.

Ten things this spec teaches, each asserted in §6; 1 to 5 are 010a's, 6 to 10 010b's:

1. **The same Wiener solution, reached by recursion.** On F1 the weights scatter about
   `wiener_smi`'s with a misadjustment of 0.02651 (0.02632 derived, §3.5), and the depth is the
   ceiling less 10 log10(1 + M).
2. **It converges once, so its stand-in for a converged stream matters.** Started cold in each CPI,
   it lets through disturbance worth 30.7 CPIs of noise (2.91 in the first block): the floor rises
   15 dB, the aircraft lost every scan. A causal lead-in on the CPI's own tail equals the rewind on
   static clutter but costs 6.3 to 6.4 dB on 005's 2 Hz echo, not periodic over the CPI (D48).
3. **The step trades misadjustment against tracking lag, both derived.** At the default step 0.1
   the 2 Hz echo leaves 0.28 dB over the noise and a 50 Hz echo 14 dB; 0.8, the model's 0.846
   rounded down to a step A5 checks, leaves 2.5 dB.
4. **For the user guide.** **Least squares is deeper; FBLMS is cheaper; the comparison is about
   lines.** At every rate measured, 2 to 100 Hz, a sliding fit whose window suits the rate is deeper
   than FBLMS at its best step (§2.4). The cheapest LS fits of equal or greater depth (64 solves a
   CPI at 2 Hz, 512 at 50 Hz) cost 1.2 to 1.5 and 5.3 to 6.3 times FBLMS's CPU (processor) time and
   leave parasitic lines 38.6 to 49.5 dB over the floor, each a detection at a false Doppler; 005's
   400-sample hop has none, at 2 048 solves, 24 to 35 times (§2.2). In complex multiplies a sample:
   48.9 for all of FBLMS, against 184, 1 474 and 5 898 for those three fits' solves alone.
5. **FBLMS's own price is a coherent residue.** Its lag error leaves the moving echo's own cell
   44 dB (2 Hz) and 54.6 dB (50 Hz) over the floor, one detection at the clutter's true range and
   Doppler; at 50 Hz, more than the equal-depth LS fits leave there (17.87 dB batched, 512 solves;
   26.69 dB sliding, 2 048 solves).
6. **A refit cancels a slow target inside its span.** W1's small aircraft sits at lag 100, 0.05 of
   a Doppler bin from zero, in the row the full-CPI fit empties; training weights keep it (W1).
7. **Training weights drift.** A 30 dB echo creeping 0.108° a second costs them 19 dB of depth in
   150 s, as the closed-form drift model says (W2); no canceller that sees one CPI at a time both
   keeps the small aircraft and follows the drift, and one run across scans is not built (D76).
8. **RLS is exponentially weighted least squares, made recursive.** Its weights equal the weighted
   solve to 1e-15 (A24), its a priori residual follows a derived misadjustment (A26) and lag model
   (A27; on R1, A42), and it borrows FBLMS's warm-up and rewind (D72); at about 3K² multiplies a
   sample R1 is a slow unit test. The lattice is the same filter at O(K) a sample, tested equal to
   RLS (A25, D73).
9. **For the user guide.** **The Doppler-extended basis is 2P+1 bin-centered nulls, not a tracker.**
   It removes an echo on a bin center exactly and leaves the Fourier tail of one between bins; on
   005 P2 a batch half as long does better (0.52 dB against P = 1's 0.78, the same line level) at a
   thirteenth of the solve cost (D74).
10. **The Toeplitz Gram is the autocorrelation method.** Its edge terms leave an excess of order
    (K/N)² times the summed echo-to-noise ratio; no weighted-LS function is built on it (D75).

### 1.1 Upstream inspiration

| Upstream | What it is | What radar-forge takes | Licence | Baseline or current |
| :--- | :--- | :--- | :--- | :--- |
| Scenario 005, `adaptive/cancellation.py`; 010a for 010b | Full-CPI, batched and sliding least squares; `wiener_smi`; FBLMS | The scene, the depth and floor measures, the baselines (for 010b, the per-CPI refits), the Wiener weights the filter is held to | in repo | **Baseline** |
| Shynk (1992) [1] | Frequency-domain adaptive filtering tutorial: block LMS (9), the general FDAF (14) with per-bin power (15), overlap-save (16)-(24) and Table I, unconstrained (30), overlap-add Table II | The overlap-save FDAF with its gradient constraint and per-bin step; block LMS as the degeneracy; the order step-then-constrain | paper, written from equations | **Current** |
| Farhang-Boroujeny (2013) [2] | Textbook: ch. 8 "Block Implementation of Adaptive Filters" (§8.3 The FBLMS Algorithm, §8.3.3 Step-Normalization, §8.3.5 FBLMS Misadjustment Equations, App. 8B); ch. 14 "Tracking" (§14.4 Optimum Step-Size Parameters) | The name FBLMS. Its misadjustment and tracking results were seen only as titles; §3.5 derives its own (its misadjustment and tracking-lag rows) and does not compare them | book | Reference |
| adafilt `FastBlockLMSFilter` (0.1.0) | Real-valued overlap-save FBLMS: `length`, `blocklength`, `stepsize`, `leakage`, `power_averaging`, `epsilon_power`, `constrained`, `normalized` | Vocabulary; normalises before it constrains, as Table I | MIT | Cross-check of structure only |
| MATLAB `dsp.FrequencyDomainAdaptiveFilter` | `Method` constrained or unconstrained, `StepSize`, `AveragingFactor`, `Offset`, `InitialPower` | Names only | proprietary | Not used |
| pyroomacoustics `BlockLMS` (0.10.1) | A time-domain block LMS despite the name | The trap: block LMS is not FBLMS | MIT | Not used |
| Peto and Seller 2017 [3] | Time-domain filter comparison: eq. (7) delay basis `X = [x, Dx, …, D^{K−1}x]`; eq. (8) `X′ = [Λ^{−P}X, …, X, …, Λ^{P}X]`, Λ^i a shift of "i Doppler bin" (this spec's `X̃`, its columns `Φ_p X`, §3.7), "time domain depth K and Doppler domain depth P"; eq. (17) the error with the previous weights, `α(n) = xs(n) − W^H(n − 1) xr(n)` (§3.7) | The Doppler-extended basis, its column order and its name for P | paper (preprint of BME, the Budapest University of Technology and Economics), equations seen | **Current** (D74) |
| Colone and Lombardo 2006 [4] | First description of the Doppler-shifted replicas, as credited by [3] §3.2 | Attribution only | paper, record only (secondary) | — |
| Colone, O'Hagan, Lombardo, Baker 2009 [5] | ECA and its batched form ECA-B | Attribution of ECA and ECA-B (the repo's batched fit) | paper, record only (via Viberg et al. §III) | Baseline |
| Colone, Palmarini, Martelli, Tilli 2016 [6] | Sliding ECA, eqs. (3)-(4) batched, (18)-(19) sliding | Already the repo's `clutter.py` reference [5]; cited here as the 2016 sliding paper, which it is | paper | Baseline |
| Peto and Seller 2018 [7] | Book chapter: §5.2 ECA, eq. (30) `X_ECA = [Λ^{−P}X_SMI, …, X_SMI, …, Λ^{P}X_SMI]`, eq. (31) `Λ = diag(1, e^{j2πf_D/f_s}, …, e^{j2πf_D(N−1)/f_s})`, and the warning that "the overextended filter notch may prevent the detection of low Doppler frequency targets"; §5.5 the "supplemented autocorrelation" (Toeplitz) Gram; §5.8 RLS eqs. (43)-(45) (cost; the error with the previous weights, `x_s(n) − wᴴ(n−1)x_r(n)`, eq. (44), which this spec calls a priori, a word the chapter does not use; P(0) from a sample sum); §5.9 weight inheritance eq. (46) `w⁽⁰⁾(p) = w⁽ᴺ⁻¹⁾(p−1)` | The Doppler-extended basis's shift matrix and its warning; the a priori residual; the Toeplitz Gram's short-batch loss; weight inheritance as the nearest literature term for training weights. The shift `f_D` of eq. (31) is free; making it the fitted block's bin is this spec's choice (D74) | open-access chapter, equations seen | **Current** (D74), Reference |
| Haykin, 5th ed. [8] | Ch. 9 Method of Least Squares, ch. 10 RLS, ch. 16 Order-Recursive Adaptive Filters | Chapter titles only (seen on the publisher's page); no section or equation number is cited, and the lattice recursions and the lag model are derived and checked here (§3.7) | book | Reference |
| MATLAB `dsp.RLSFilter`, `dsp.AdaptiveLatticeFilter` | `ForgettingFactor` (≤ 1), `InitialInverseCovariance`; `[y, e] = f(x, d)` with the a priori error; lattice `Method` "Least-squares Lattice", "Gradient Adaptive Lattice" | Names and conventions only | proprietary | Not used |
| padasip `FilterRLS` (1.2.2); adafilt `RLSFilter` (0.1.0) | Python RLS: padasip real-valued, its forgetting factor called `mu`; adafilt's `alpha ≥ 1` with λ = 1/α² (`RLSFilter.adapt` scales P by `alpha**2`) and real weights | The traps: neither is a complex cross-check | MIT, MIT | Not used |

---

## 2. Overview & Geometry

The scene is scenario 005's, unchanged: a continuous noise radar on the Duke Receiver's roof
(36.00250 °N, 78.94100 °W, 60 m), 9.8 GHz, a white Gaussian code over 8 MHz, one CPI of
819 200 samples (2048 batches of 400, 102.4 ms) per 1 s scan, a fresh code each scan. Its
transmitter leaks at lags 0 to 2 (INR 40, 30, 20 dB per sample) and four static echoes sit at
lags 16, 40, 80 and 160 (30, 24, 18, 12 dB): 40.945 dB of disturbance in all. The aircraft is
005's, 10 m² at 17 560.7 m at scan 0, far past the last tap (lag 937.2), 26.6 to 27.5 dB clean
SINR on the acceptance scans 0 to 4. Variant F2 adds 005 P2's moving copy of the lag-16 echo
(30 dB, 2 Hz: a tree or a mast in wind, 0.0306 m/s radial); F3 moves it to 50 Hz (0.7648 m/s,
a gusting branch or a fan).

```
  reference x[n] (the code, known) ──┬─────────────────────────────────────────────────┐
                                     │   delay line, N = 192 taps, read circularly     │
                                     v                                                  │
  surveillance s[n] = Σ h_k x[n-k] + aircraft + noise ──(−)──> e[n] ──> map, CFAR      │
                                                 ^                │                     │
                                                 └── w_bᵀ x ──────┘ updated once per    │
                                                     block of L = 192 from X*E / P <────┘
```

010b keeps the radar and the disturbance and changes the target. Lag `c/f_s` = 37.474057 m of
bistatic route; one Doppler bin `f_s/N` = 9.765625 Hz. W1 and W2 put a hovering small aircraft
inside the taps as the only target; R1 runs RLS on 005 P2's scan 0:

```
   lag  0  1  2     16           40          80            100                 160      191
       [leakage]    [clutter 1]  [clutter 2] [clutter 3]   [small aircraft]    [clutter 4]  | K = 192
                    30 dB        24 dB       18 dB         0.001 m2            12 dB
                                                           0.5 Hz (0.0512 bin)
                    + W2: a copy of clutter 1 whose phase creeps 0.108 deg a second
                    + R1: 005 P2's copy of clutter 1 turning at 2 Hz inside the CPI
```

### 2.1 The chain

One run, per scan: synthesise code, disturbance, aircraft and noise; cancel; map; detect; the
`leakage` stage scores it against the clean and uncancelled maps. Each PR has its own chain (§1):

```
  010a:
  config/scenario_010_<variant>.toml        [cancellation] method = "fblms"
          |
  pipeline.scan_iq                          <-- UNCHANGED (005's code, stream, disturbance)
          |  stream s, code x, (819 200,) each
  adaptive/cancellation.py  cancel          <-- WIDENED: dispatches "fblms"           §3.2
          |
  adaptive/lms.py  fast_block_lms           <-- NEW                                   D46-D48
          |  CancellationResult(residual, weights per block, NaN condition)
  pipeline.scan_products                    <-- WIDENED: notch filled after least squares only  D50
          |  range_doppler_product          <-- UNCHANGED
  detection.py  cfar_detect                 <-- UNCHANGED
          |
  verify/leakage.py  leakage                <-- WIDENED: FBLMS bound, misadjustment     D49, D50
          |
  leakage.csv, cancellation.png

  010b:
  config/scenario_010_<variant>.toml        [cancellation] method = "training"
          |
  simulate/iq.py  scan_iq                   <-- WIDENED: training scans before scan 0;  D71, D76
          |                                     [[clutter]] continuous_phase
          |  stream s, code x, (819 200,) each; training scans, target-free
  adaptive/cancellation.py                  <-- WIDENED
          |  training_weights (summed Grams, one solve), apply_cancellation(weights=)   D71
          |  delay_doppler_basis; n_doppler_shifts on the least-squares fits           D74
  adaptive/recursive.py                     <-- NEW: rls_cancel, lattice_cancel         D72, D73
          |  CancellationResult(residual, weights, NaN condition)
  pipeline.scan_products                    <-- UNCHANGED from 010a: notch filled after least squares only
          |  range_doppler_product          <-- UNCHANGED
  detection.py  cfar_detect                 <-- UNCHANGED
          |
  verify/leakage.py  leakage                <-- WIDENED: every target, training age, drift model  D76
          |
  leakage.csv, cancellation.png, cancellation_drift.png
```

### 2.2 What each canceller sees and costs

Two readings of FBLMS: **streaming**, the receiver the filter is built for, running without a
break; and **as configured**, 005's separate CPIs with the warm-up and rewind of D48.

| Canceller | Weights for block b come from | Latency, sample in to residual out | Causal in the surveillance | Dominant complex multiplies per sample |
| :--- | :--- | :--- | :--- | ---: |
| **FBLMS, streaming** | the blocks before b | one block, L = 192 samples, 0.024 ms ([1] Fig. 5) | yes (A21 at W = 0) | **48.9**: 5 FFTs of 384 per 192 samples [1] p. 20, 3 products per bin |
| **FBLMS, as configured** | inside the first W samples, a warm-up that read up to W ahead; after them, the blocks before b | the first output waits ⌈W/L⌉ L samples: 25 728 (3.216 ms) in F1 and F2, 3 648 (0.456 ms) in F3 | from sample W on | 48.9, and the warm-up adds W/N_cpi of a pass (3.1 % in F1 and F2) |
| FBLMS, unconstrained | as above | as above | as above | 31.8: 3 FFTs [1] p. 23 |
| LS full CPI (`ls_cancel`) | the whole CPI | 819 200 samples, 102.4 ms | no | 2.88 for the solve, plus the FFT correlations |
| LS batched, batch B | its own batch | B | no | K³/(3B) for the solves: 46.08 at 51 200, 184.32 at 12 800, 1 474.56 at 1 600 |
| LS sliding, hop H, extension E | H + 2E samples centered on the hop | H + E | no | K³/(3H): 184.32 at H = 12 800, 1 474.56 at 1 600, 5 898.24 at 400 |
| Time-domain LMS (not built) | the samples before n | one sample | yes | 2K = 384 |

Measured on scan 0 in one session. CPU time, all threads of the process, is quoted beside wall time
because the machine was shared and loaded: wall time ran to twice the CPU time, FBLMS's wall time
was 3.27 times longer in an earlier session (4.503 s), and repeated CPU times agree within 28 %.
Residual over the noise per sample; the strongest cell of lag 16 more than 3 Doppler bins from the
echo, over the clean floor; CFAR detections below lag K.

| f_D | Canceller | Solves a CPI | Residual, dB | Strongest off-echo cell at lag 16 | Detections below lag K (Doppler bins, lag) | CPU, wall (s) | CPU over FBLMS's |
| ---: | :--- | ---: | ---: | :--- | :--- | :--- | :--- |
| 2 Hz | **FBLMS 0.1, W = 25 600** | 0 | 0.279 | 22.66 dB at +4 bins: the skirt of its residue | (+0.8, 16.0): the echo's own cell | 1.266 to 1.625; 1.376 to 1.994 | 1 |
| 2 Hz | LS batched 12 800 | 64 | 0.079 | **38.81 dB at +64 bins** (±1/T_B: 38.60, 38.81) | (+64.0, 16.0): the line | 1.938; 4.141 | 1.2 to 1.5 |
| 2 Hz | LS sliding 12 800 / 25 600 | 64 | 0.206 | **38.91 dB at +64 bins** | (+64.0, 16.0): the line | 1.922; 3.491 | 1.2 to 1.5 |
| 2 Hz | LS sliding 400 / 25 600 (005's hop) | 2 048 | 0.030 | 24.56 dB at +11 bins | (+12.1, 16.0); (−6.0, 71.0) | 38.953; 80.915 | 24 to 31 |
| 50 Hz | **FBLMS 0.8, W = 3 600** | 0 | 2.482 | 25.58 dB at +9 bins: the skirt of its residue | (+5.1, 16.0): the echo's own cell; (+452.0, 86.0); (−601.0, 67.0) | 1.047 to 1.219; 1.222 to 1.365 | 1 |
| 50 Hz | LS batched 1 600 | 512 | 0.695 | **48.81 dB at −507 bins** (±1/T_B: 48.81, 48.66) | (−507.0, 16.0): the line | 6.516; 7.022 | 5.3 to 6.2 |
| 50 Hz | LS sliding 1 600 / 1 600 | 512 | 1.386 | **49.46 dB at −507 bins** | (−507.0, 16.0); (+546.0, 66.0) | 6.594; 7.021 | 5.4 to 6.3 |
| 50 Hz | LS sliding 400 / 1 600 (005's hop) | 2 048 | 0.187 | 11.20 dB at −406 bins | (+5.1, 16.0): the echo's own cell; (+758.0, 10.0) | 36.797; 72.566 | 30 to 35 |

A fit holds its weights for a hop and jumps at the next, so a turning echo leaves a staircase whose
lines sit at multiples of 1/T_hop from the echo (005's A12): at 2 Hz a false target 64 bins (625 Hz,
9.56 m/s) away, at 50 Hz 512 bins (5 kHz, 76.48 m/s) away. FBLMS moves its weights every 192 samples
by small steps, and leaves no line above its residue's own skirt. Its two other F3 detections are
single cells at lags 86 and 67, inside the 192 lags every canceller's residual occupies (a third of
the noise power there at μ = 0.8); the least-squares fits' extra detections at lags 66, 71 and 10
sit there too. 005's 400-sample hop puts its lines a whole Doppler span (20 kHz) away, back on the
echo's own cell, and is the deepest, at 24 to 35 times FBLMS's CPU time; its strongest off-echo cell
at 2 Hz, 24.56 dB at +11 bins, still makes a detection.

### 2.3 Baseline and current, per variant

| Variant | Disturbance | Baseline (expected to fail) | Current method |
| :--- | :--- | :--- | :--- |
| **F1** `static_leakage` | 005 P1: leakage and four static echoes | FBLMS started cold in each CPI | FBLMS, step 0.1, after a 25 600-sample warm-up: the Wiener weights to within the misadjustment |
| **F2** `varying_clutter` | 005 P2: plus the lag-16 echo's 2 Hz copy | the full-CPI fit (005's A11); the batched fit leaves 1.85 dB | FBLMS, step 0.1: 0.28 dB over the noise. The 64-solve least-squares fits are deeper (0.079, 0.206 dB) at 1.2 to 1.5 times the CPU time, with a line 38.8 dB up; the line-free 400-hop fit is deeper (0.03 dB) at 24 to 31 times |
| **F3** `fast_clutter` | as F2, the copy at 50 Hz | FBLMS at the default step 0.1 (14 dB); the batched fit and 005's sliding window (25 and 15 dB) | FBLMS at step 0.8: 2.5 dB. A sliding fit with a 0.45 ms window is deeper still (0.19 dB), at 30 to 35 times the CPU time |
| **W1** `slow_target` | 005 P1, the small aircraft the only target | full-CPI refit (`least_squares`) and 005 P2's batched refit: the small aircraft's cell at round-off | training weights from four target-free scans: small-aircraft SINR within 0.06 dB of clean |
| **W2** `drifting_clutter` | W1 plus a copy of clutter 1 whose phase continues across scans at 0.0003 Hz | the same training weights, as the scans move away from the training: depth 41.78 → 22.67 dB, the small aircraft lost | (the variant shows a limit of the per-CPI chain, not a fix: within one CPI's memory nothing both keeps the small aircraft and follows the drift; a memory across scans could, on a stream this slice does not build; §4.11) |
| **R1** (slow unit test, no config) | 005 P2's scan-0 stream, samples 0-59 999 | the one-block (full-CPI) fit: 25.14 dB over the noise on these samples (21.18 dB over the whole CPI), the aircraft missed (005 A11, A14); RLS started cold or from CPI-averaged training weights: 25.74 and 20.91 dB over the first 4 096 samples | RLS, λ = 0.999626 from the lag model, warmed up over 15 000 samples and rewound: 0.2176 dB over samples 15 000-59 999 (0.2292 predicted), 0.54 dB over the first 4 096 |

### 2.4 How fast the echo may turn

Scan 0 of the 005 P2 scene with the moving copy at f_D; residual power over the noise per
sample, dB; ✗ where CFAR misses the aircraft. FBLMS warms up by the rule of §3.5 (the warm-up W,
in samples, beside each FBLMS value); "model step" minimises `M(μ) + CNR ρ` (§3.5) over
μ ∈ (0.001, 1.2], rounded to two places, so it may pass 1, where A5 stops checking. Tuned sliding
fits: 400-sample hops, the extension a side in brackets.

| f_D | θ, rad per block | FBLMS μ = 0.1 (W) | FBLMS, model step (W) | Batched 51 200 | Sliding 400 / 25 600 (6.45 ms) | Sliding, tuned window |
| ---: | ---: | :--- | :--- | ---: | ---: | :--- |
| 2 Hz | 3.0159e-04 | 0.279 (25 536) | 0.14: 0.246 (17 856) | 1.851 | 0.030 | 005's window suffices |
| 5 Hz | 7.5398e-04 | 1.048 (25 344) | 0.24: 0.455 (9 984) | 6.375 | 0.272 | 005's window suffices |
| 10 Hz | 1.5080e-03 | 3.034 (25 344) | 0.36: 0.739 (6 528) | 11.563 | 1.151 | (6 400): 0.012 |
| 20 Hz | 3.0159e-03 | 6.947 (25 344) | 0.54: 1.219 (4 416) | 17.281 ✗ | 4.372 | (1 600): −0.167 |
| 50 Hz | 7.5398e-03 | 13.993 (25 344) | 0.85: 2.458 (3 072) | 24.684 ✗ | 15.075 ✗ | (1 600): 0.187 |
| 100 Hz | 1.5080e-02 | 19.591 ✗ (25 344) | 1.12, past A5's range: 4.309 (2 880) | 28.999 ✗ | 24.987 ✗ | (400): −0.055 |

A residual below the noise is the projection taking K/W of it, and a short window takes K/W of
the aircraft's power too: the tuned fits' SINR loss is 0.11 dB at 10 Hz (W = 13 200) and 1.48 dB
at 100 Hz (W = 1 200), still under FBLMS's 0.66 and 4.01 dB at its model step.

---

## 3. Parameter Matrix

### 3.1 The scene

In F1 to F3 every block of `config/scenario_005_static_leakage.toml` (F1) or
`config/scenario_005_varying_clutter.toml` (F2, F3) is copied unchanged except `[scenario]`,
`[cancellation]`, `[verify]`'s leakage keys (a config's acceptance numbers) and, in F3, the moving
`[[clutter]]`'s `doppler_hz`. The inherited `[verify]` keys of the `geometry`, `iq`, `rd` and
`detect` stages keep 005's values (`expected_snr_db = 28.03`, `truth_within_bins = 1.0`,
`detection_fraction = 1.0`, `rate_tolerance_mps = 0.298741`, ...). W1 and W2 copy every block of
`config/scenario_005_static_leakage.toml` except `[scenario]`, `[[target]]`, `[scans]`,
`[cancellation]` and `[verify]`, and W2 adds one `[[clutter]]`. R1 reads
`config/scenario_005_varying_clutter.toml` itself, in `tests/test_recursive.py`: at 1.6 to 2.1 ms of
CPU a sample (K = 192) a whole CPI would take 22 to 29 minutes, too long for the slow tier, so no
config runs RLS.

| Parameter | Value | Source |
| :--- | :--- | :--- |
| Sample rate, CPI | 8 MHz; 819 200 samples = 2048 batches of 400 | 005 `[[burst]]` |
| Lag | c/f_s = 37.474 m bistatic | 005 |
| Noise per sample | k T₀ F f_s = −131.944 dBW | 005 `[leakage]` comment |
| Disturbance INR, nominal | P1 12 430.13 (40.9448 dB; ceiling `10 log10(1 + INR)` 40.9451 dB); P2 14 922.1 (41.738 dB); F3 13 472.7 (41.2945 dB) | 005 A6; the prototype's prediction |
| Moving copy (F2, F3, R1) | lag 16, CNR 1 000 (30 dB), 2 Hz (F2) or 50 Hz (F3); its pair with the static echo averages 2 + 2 sin x / x times 30 dB, x = 2π f_D T_cpi | 005 P2 |
| Taps: N in FBLMS's formulas (§3.5), K elsewhere | 192 (past lag 160 with margin), as 005 | 005 `[cancellation]` |
| Block L (F1–F3) | 192 = N, Shynk's "most efficient value for the FFT algorithms" [1] p. 17: a shorter block spends more FFT work a sample, a longer one adds latency and updates less often (inferred) | §4.2 |
| FFT size M (F1–F3) | N + L = 384 ([1] p. 19 has L = N, M = 2N; N + L is this spec's generalisation, §3.5) | D46 |
| Blocks per CPI (F1–F3) | 819 200 = 4 266 × 192 + 128: 4 267 blocks, the last of 128 samples | D46 |
| Small aircraft (W1, W2) | `[[target]]` `name = "hovering-small-aircraft"`, `rcs_dbsm = -30.0` (0.001 m², Swerling 0), `position_enu_m = [0.0, 1873.703, 0.0]` (slant 1873.703 m, bistatic 3747.406 m = lag 100 exactly), `velocity_enu_mps = [0.0, -0.00764776, 0.0]` (bistatic rate −15.2955 mm/s, Doppler +0.5 Hz = 0.0512 bins) | a small aircraft holding station in light wind |
| W2's drifting copy | `[[clutter]] range_m = 599.584916`, `relative_power_db = 30.0`, `doppler_hz = 0.0003`, `continuous_phase = true`: 0.108° a second (3.24° a 30 s scan), 0.0111° inside a CPI, a route creeping 9.177 µm/s | D76 |
| Training scans | `n_training_scans = 4`, at `t = −4, −3, −2, −1` s, target-free, codes and noise from `default_rng([seed, 19])`; one burst each, so each is one CPI of 819 200 samples | D71 |
| R1 forgetting factor | `forgetting_factor_linear = 0.999626` (memory 2 674 samples, 0.334 ms), the lag model's optimum | §3.7 |
| R1 start | `n_warmup_samples = 15 000` (5.6 memories), then rewind to sample 0 with the weights and P reached (D48), δ = 0.01; the cold run is steady from about sample 15 000 | D72 |
| R1 history | `history="circular"`: the delay line at sample 0 holds scan 0's last 191 code samples, as every canceller on 005's stream reads it | D72 |

### 3.2 The canceller's TOML keys

`[cancellation] method`, in a config's TOML (its file format), picks the canceller;
`CancellationSettings` (its module: §1) reads the keys below and passes each method's to its
function by the same names. `"fblms"` reads the six from `step_size` to `forgetting_factor` beside
`n_taps` (`n_samples_per_block = 0` means `n_taps`); `power_floor_w` and `power_initial_w` keep
their defaults in every config and are not TOML keys. A dash is a key the config does not set.

| Key | F1 | F2 | F3 | W1 | W2 | Default | Meaning |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `method` | `"fblms"` | `"fblms"` | `"fblms"` | `"training"` | `"training"` | `"least_squares"` | 005's methods, 010a's `"fblms"`, 010b's `"training"`, `"rls"`, `"lattice"` |
| `n_taps` | 192 | 192 | 192 | 192 | 192 | 1 | N (FBLMS, §3.5), K |
| `step_size` | 0.1 | 0.1 | 0.8 | — | — | 0.1 | μ of §3.5; normalised, refused outside (0, 2) |
| `n_samples_per_block` | 0 | 0 | 0 | — | — | 0 | L; 0 is N |
| `n_warmup_samples` | 25 600 | 25 600 | 3 600 | — | — | 0 | warm-up and rewind (D48), read by `"fblms"` and `"rls"`. F1–F3, §4.3: the rule of §3.5 (25 152 and 25 536 for F1 and F2, 3 264 for F3) rounded up to whole 400-sample batches; one value for F1 and F2 |
| `constrained` | true | true | true | — | — | true | gradient constraint [1] (22)-(24) |
| `normalise` | true | true | true | — | — | true | per-bin step [1] (14)-(15) |
| `forgetting_factor` | 0.9 | 0.9 | 0.9 | — | — | 0.9 | λ, the weight on the old power estimate [1] (15) |
| `n_training_scans` | — | — | — | 4 | 4 | 0 | target-free scans synthesised before scan 0; `"training"` needs ≥ 1 |
| `training_period_s` | — | — | — | 1.0 | 1.0 | `scan_period_s` | spacing of the training scans (§3.6) |
| `n_doppler_shifts` | — | — | — | 0 | 0 | 0 | P per side, on the least-squares fits and on `"training"` (D74); no variant sets it: the basis is shown on 005 P2 scan 0 only (A41, A43, A44) |
| `forgetting_factor_linear` | — | — | — | — | — | 1.0 | λ ∈ (0, 1], `"rls"` and `"lattice"` only |
| `initial_power_fraction` | — | — | — | — | — | 0.01 | δ: `P(−1) = δ⁻¹ diag(1, λ, …, λ^{K−1}) / P̄_x` (D73) |

Refusals, each raised when `CancellationSettings` is built, before any stream exists, so the
functions never see a key they do not take:
- `"fblms"`, `"training"`, `"rls"` and `"lattice"` refuse `n_samples_per_batch`,
  `n_samples_extension` and `odd_orders` other than `[1]`: their functions take no batch,
  extension or odd order (§4.1, §4.6–§4.8). `"fblms"`'s message for `n_samples_per_batch` says
  that FBLMS's block is `n_samples_per_block`.
- `"fblms"` refuses a non-zero `diagonal_loading_fraction`: it forms no Gram to load.
- `"least_squares"` and `"wiener"` refuse the six FBLMS keys at other than their defaults, and the
  least-squares methods λ and δ (`forgetting_factor_linear`, `initial_power_fraction`) at other
  than theirs: nothing would read them.
- `"lattice"` refuses `n_warmup_samples > 0`: its order-recursive state cannot be rewound (D73).
- `check_fits` refuses `n_warmup_samples` or `n_taps` past the CPI.

`history` is not a TOML key: the pipeline always reads 005's stream circularly, and `"zero"` is for
A25 and for recorded streams called from code (019 D60, 018). The `[[clutter]]` key
`continuous_phase` (default `false`) is opt-in so that 005's configs replay bit for bit (D76).

### 3.3 Variants

| Id | Slug | Config | `[verify]` leakage keys (per acceptance scan) | What it shows |
| :--- | :--- | :--- | :--- | :--- |
| F1 | `static_leakage` | `config/scenario_010_static_leakage.toml` | `cancellation_depth_db = 40.832` ± 0.05; `misadjustment_linear = 0.0263` ± 0.0013; `floor_rise_db = 0.11` ± 1.0; `sinr_loss_db = 0.11` ± 1.0; `detections_per_scan = 1`; `uncancelled_detections_per_scan = 0`; `acceptance_scans = 5` | Converges to the Wiener solution; depth is the ceiling less the misadjustment |
| F2 | `varying_clutter` | `config/scenario_010_varying_clutter.toml` | `cancellation_depth_db = 41.474` ± 0.05; `floor_rise_db = 0.26` ± 1.0; `sinr_loss_db = 0.26` ± 1.0; detections 1 and 0; 5 scans | Tracks 005's 2 Hz echo with the same filter as F1 |
| F3 | `fast_clutter` | `config/scenario_010_fast_clutter.toml` | `cancellation_depth_db = 39.020` ± 0.4; `floor_rise_db = 2.28` ± 1.5; `sinr_loss_db = 2.28` ± 1.5; detections 1 and 0; 5 scans | Tracks a 50 Hz echo at 0.8, the lag model's 0.846 rounded down. The largest steps checked: misadjustment at 0.8 and stability at 1.9 and 2.1 (A5); the lag model at 0.85 (A16) |
| W1 | `slow_target` | `config/scenario_010_slow_target.toml`, `[scans]` 3 scans, 1 s apart | `cancellation_depth_db = 40.94` ± 0.05; `sinr_loss_db = 0.0` ± 0.3; `detections_per_scan = 1`; `uncancelled_detections_per_scan = 0`; `acceptance_scans = 3` | the small aircraft kept by weights that never saw it |
| W2 | `drifting_clutter` | `config/scenario_010_drifting_clutter.toml`, `[scans]` `scan_period_s = 30.0`, `duration_s = 180.0` (scans at 0, 30, …, 150 s) | `cancellation_depth_model_tolerance_db = 0.05`; `detected_through_scan = 1` (0 and 30 s); `missed_from_scan = 5` (150 s); `acceptance_scans = 6` | depth against time, the drift model, the small aircraft lost |
| R1 | — | none: `tests/test_recursive.py` on 005 P2's scan-0 stream, samples 0-59 999 (A39, A40, A42, A46) | — | RLS follows the 2 Hz echo the one-block fit cannot |

Tolerances. F1 and F2: the depth's scatter over five scans is 0.016 dB in each; the center is the
model's prediction, and F2's measured depths sit 0.013 to 0.029 dB below it (the model reads
0.015 dB high at 2 Hz, A16); 0.05 dB is 005's own. Misadjustment: 5 % of the derived value,
covering the 0.85 to 1.2 % its Monte Carlo moves with an estimated power (A5) and the Wiener
estimate's own error, K/N_cpi = 2.3e-4 noise powers (0.9 %). Floor and SINR loss: 005's 1.0 dB.
F3: the model reads 0.194 dB high at 50 Hz and μ = 0.85 (A16), and F3's depths sit 0.205 to
0.218 dB below its prediction, so ± 0.4 dB on the depth; its floor and
loss carry the 2.28 dB excess against 216 floor cells and the target's own scatter, measured at
2.172 to 3.204 and 1.743 to 3.049 dB on F3's five scans, so ± 1.5 dB.

010b's three new `[verify]` keys, as the stage reads them:

- `cancellation_depth_model_tolerance_db`: on every acceptance scan, `cancellation_depth_db` must
  lie within this of the same row's `cancellation_depth_model_db` (§3.8). The value it is checked
  against is the per-scan model column, not a key, because it changes from scan to scan.
- `detected_through_scan = i`: every target's `target_detections` is 1 on every acceptance scan
  with index ≤ i.
- `missed_from_scan = i`: every target's `target_detections` is 0 on every acceptance scan with
  index ≥ i.

Scans between the two are recorded and not checked. With `target_id` (§3.8), the existing
`detections_per_scan` and `uncancelled_detections_per_scan` apply to every target's row. W1 and
W2 have one target, the small aircraft (`target_id = 0`).

Tolerances. W1: the depth's measured spread over three scans is 0.013 dB about 40.94 (40.9321 to
40.9452), so 005's 0.05 dB; the SINR loss measured −0.046 to −0.055 dB, with a floor of 216 cells
whose own scatter is about 0.3 dB (005). W2: the model is closed-form and the measured depths sit
−0.012 to +0.003 dB from it, so 0.05 dB covers the code's scatter four times.

### 3.4 Derived budgets

010a's, from the formulas and a prototype of the filter, quoted verbatim:

| Quantity | Value |
| :--- | :--- |
| Contractions per block at N = L, a = μ/2 | mean 1 − a: 0.95 (μ 0.1), 0.6 (0.8); mean square r = 1 − μ + μ²/2: 0.905, 0.52 |
| Misadjustment M = μN/((N + L)(2 − μ)) | 0.026316 (0.1128 dB) at 0.1; 0.333333 (1.2494 dB) at 0.8; at N = 192, μ = 0.1: 0.035088 with L = 96, 0.017544 with L = 384 |
| Normalised stability | r < 1 ⟺ μ < 2, for every N and L; unnormalised, μ < 2/(M σ_x²) = 0.005208 for 005's unit-power code at N = L = 192 |
| **F1** depth, predicted | 10 log10(1 + INR) = 40.9451 dB, less 0.1128: **40.8323 dB** |
| F2 lag: θ, ρ(θ, μ/2), CNR ρ | 3.015929e-04 rad per block; 3.638205e-05; 0.03638 |
| **F2** excess M + CNR ρ, depth | 0.06270 → 0.2641 dB; **41.4745 dB** |
| F3 lag at 50 Hz: θ | 7.539822e-03 rad per block |
| F3 at μ 0.1: ρ, excess, depth | 2.225862e-02; 22.28494 → 13.6708 dB; 27.6241 dB |
| **F3** at μ 0.8: ρ, excess, depth | 3.552283e-04; 0.68856 → **2.2752 dB**; **39.0197 dB** |
| Best step, numerically on (0, 1]; small-step form (32 CNR θ²)^(1/3) | 2 Hz: 0.1362, 0.1428; 50 Hz: 0.8460, 1.2207 (outside the form's range) |
| Cold start, P1, μ 0.1: first block alone, INR L/N_cpi | 2.9133 (5.93 dB) |
| Cold start: whole transient INR L / (N_cpi (1 − r)) | 30.666 noise CPIs → residual, with the misadjustment, **15.010 dB** over the noise |
| Warm-up rule ⌈ln(INR/M) / −ln r⌉ blocks | 131 blocks = 25 152 samples (P1, 0.1); 133 = 25 536 (P2, 0.1); 17 = 3 264 (F3, 0.8) |
| Warm-up drift of the moving echo, and its restart transient | 2 Hz, W = 25 600: 0.0402 rad, 0.0173 dB; 50 Hz, W = 3 600: 0.1414 rad, 0.0421 dB |
| Coherent residue at the echo's own cell (its nearest Doppler row), N_cpi CNR ρ sinc²(offset) | 2 Hz, μ 0.1 (row 0, offset 0.2048): 44.14 dB; 50 Hz (row +5, offset 0.12): 72.40 dB at μ 0.1, 54.43 dB at μ 0.8 |

010b's, from a prototype of each method, quoted verbatim; the rewound RLS pass and the P checks
are from an independent rerun (005 P2 scan 0, K = 192), whose cold-start numbers reproduce this
spec's to four decimals:

| Quantity | Value |
| :--- | :--- |
| Small aircraft: received power, SNR a sample, integrated over N | −164.172 dBW; −32.228 dB; 26.906 dB |
| Small aircraft: clean SINR at its cell over the 216-cell floor, scans 0–2 | 25.771, 26.697, 27.211 dB |
| W1 full-CPI refit: small-aircraft SINR, depth | −246.8 to −254.1 dB (round-off); 40.9361 to 40.9490 dB |
| W1 batched refit (51 200): small-aircraft SINR | −245.2 to −252.5 dB |
| W1 training weights: Gram condition (four scans, one solve); depth; small-aircraft SINR | 1.2188; 40.9321 to 40.9452 dB; 25.822, 26.752, 27.257 dB |
| W2 drift phase from the training mean at 0, 30, 60, 90, 120, 150 s | 0.270°, 3.510°, 6.750°, 9.990°, 13.230°, 16.470° |
| W2 predicted residual over the noise | 0.0956, 6.7686, 11.7211, 14.9588, 17.3305, 19.1941 dB |
| W2 predicted depth | 41.7883, 35.1145, 30.1593, 26.9171, 24.5391, 22.6675 dB |
| W2 measured depth (training weights) | 41.7766, 35.1116, 30.1553, 26.9157, 24.5416, 22.6666 dB |
| W2 measured small-aircraft SINR | 25.762, 19.260, 13.700, 12.085, 12.655, 2.733 dB (at 119 s, one scan earlier: 9.095 dB) |
| W2 per-CPI refit at 0, 30, 60 s: depth; small-aircraft SINR | 41.8758, 41.8780, 41.8782 dB; −252.6, −260.2, −244.4 dB |
| W2 floor rise first above 10, 12, 14 dB (1 s scans) | scans 48, 63, 80 |
| A memory across scans, against W2's drift (2.3562e-10 rad a sample) and the small aircraft (3.9270e-7): the drift's lag excess; the fraction of the small aircraft's power kept | 0.1024 s: 0.0000 (0.0002 dB), 0.0938 (−10.28 dB); 0.3 s: 0.0003, 0.4704 (−3.28 dB); 1 s: 0.0036 (0.0154 dB), 0.9080 (−0.42 dB); 3 s: 0.0320 (0.1367 dB), 0.9889 (−0.05 dB); 10 s: 0.3552 (1.3200 dB), 0.9990 |
| R1 rotation of the 2 Hz echo, θ | 1.570796e-06 rad a sample |
| R1 lag model at λ = 0.999626: misadjustment, lag, excess, residual | 0.03591, 0.01764, 0.05418; 0.2292 dB over the noise |
| R1 at λ = 0.9999 and 0.999 | 0.9990 dB (lag-bound); 0.4090 dB (misadjustment-bound) |
| R1 one-block fit on 005 P2 scan 0, residual over the noise | whole CPI 21.1829 dB; samples 0-59 999 25.1442 dB (rerun): the 2 Hz copy's phase error is largest at the CPI's ends |
| R1 measured, λ = 0.999626, samples 0-59 999: cold (δ = 0.01) | first 4 096: 25.7446 dB; first 15 000: 20.1398 dB; samples 15 000-59 999: 0.2140 dB (rerun 0.2176 dB) |
| R1 measured, started from four P2 training scans' weights, P(−1) = (1 − λ) diag(1, λ, …, λ^{K−1}) / P̄_x (δ = 1/(1 − λ)) | first 4 096: 20.9120 dB; first 15 000: 15.5666 dB (rerun 20.9020, 15.5554); samples 15 000-59 999: 0.2102 dB |
| R1 rewound (W = 15 000, δ = 0.01), rerun | first 4 096: 0.5436 dB; first 15 000: 0.3092 dB; samples 15 000-59 999: 0.2176 dB; samples 0-59 999: 0.2407 dB |
| R1 P at the end of the cold run (rerun) | Hermitian error before symmetrisation 6.626e-11 relative; eigenvalues 2.286e-4 to 6.112e-4 |
| Cost, complex multiplies a sample | RLS about 3K² = 110 592; FBLMS 48.9 (§2.2); the full-CPI solve 2.88 (§2.2). RLS CPU 1.6 to 2.09 ms a sample on two loaded machines |
| Doppler-extended, 005 P2 scan 0, full CPI, P = 0, 1, 2: residual over noise (model, §3.7) | 21.1829 (21.1913), 16.8752 (16.8814), 14.7590 (14.7641) dB |
| Same, batched 51 200 | 1.8490 (1.8558), 0.7818 (0.7831), 0.4424 (0.4461) dB; solve multiplies a sample 46.08, 1 244.16, 5 760.00 |
| Batched 25 600 and 12 800, P = 0 | 0.5153 (0.5163) dB, 0.0756 (0.0783) dB |
| Strongest lag-16 cell more than 3 bins from the echo, over a noise cell | 51 200 P = 0: 50.69 dB at +16 bins; P = 1: 44.64 at +32 (±16 bins: −236.7, −239.5 dB); P = 2: 41.00 at +48; 25 600: 44.68 at +32; 12 800: 38.55 at +64 |
| Toeplitz (`wiener_smi`) against covariance (`ls_cancel`) Gram, A45's echoes: K = 16; a unit-power complex Gaussian code; noise 1e-4; eight circular echoes at lags 0-7 with amplitudes `h = (a + jb)/√2`, a the first 8 and b the next 8 standard normals of `default_rng(20261118)`, drawn once before the trials (|h_k|² = 3.7406, 2.4114, 0.1112, 0.4166, 0.0139, 0.6150, 0.5144, 0.6321; Σ 8.4553, ΣCNR 84 553); 200 trials: excess over the noise | N = 64: 671.83 ± 56.81 against −0.2572; 128: 178.07 ± 19.84; 256: 45.86 ± 4.75; 1 024: 2.8226 ± 0.3385 against −0.0146; 4 096: 0.1666 ± 0.0186; 16 384: 0.0118 ± 0.0017 against 0.0001 |
| The same as `c = excess / ((K/N)² ΣCNR)` | A45's echoes: 0.127, 0.135, 0.139, 0.137, 0.129, 0.146 for N = 64 … 16 384. Unit echoes at lags 0-7: 0.231 to 0.255; at lags 0, 2, …, 14: 0.609 to 0.733; amplitudes 10^(−k/8) at lags 0-7: 0.062 to 0.105 (that set's excess at N = 1 024 is 0.58, under 1) |
| What c means for 005 (K = 192, N = 819 200, ΣINR 12 430.13) | excess 4.1e-5 to 5.0e-4 for c = 0.06 to 0.73: harmless. For an excess of 0.01 at K = 16 and ΣCNR 8e4, N must pass 11 085 to 38 666 |

### 3.5 Mathematical contracts: FBLMS

The filter's output is `y[n] = Σ_k w_k x[n − k]` (`wᵀx`, as `adaptive/cancellation.py`'s fits),
the residual `e = s − y`. The reference is read circularly, as every canceller in the module
reads 005's stream: `x[n]` for `n < 0` is `x[n + N_cpi]` (D48).

| Contract | Statement |
| :--- | :--- |
| Block b | Samples `bL … bL + L − 1`; the buffer `x_b = [x[bL − N], …, x[bL + L − 1]]`, M = N + L samples. Shynk's overlap-save has L = N, M = 2N [1] (17); M = N + L is the same sectioning for any L, checked against block LMS at L = 5, 8 and 13 (A1) |
| Output | `X_b = F x_b` (unnormalised M-point discrete Fourier transform, DFT, `numpy.fft.fft`); `y_b` = the last L samples of `F⁻¹(X_b ∘ W_b)`; `e_b = s_b − y_b` [1] (18) |
| Error transform | `E_b = F [0_N; e_b]` [1] (19) |
| Power per bin | `P_b = λ P_{b−1} + (1 − λ) \|X_b\|² / M`: Shynk's (15) divided by M, so a white reference of power σ² has `E[P] = σ²`, in the reference's own power units (005's code is unit power, so P is about 1). `P_{−1}` is `power_initial_w`, or the mean power of the first buffer's M samples; block 0 is normalised by the updated `P_0`, as every block (Table I updates P before the step) |
| Gradient, normalised | `g_b = F⁻¹( μ X_b* ∘ E_b / (M (P_b + p_floor)) )`: the step matrix acts first ([1] Table I, `W(k+1) = W(k) + 2 F g F⁻¹ μ(k) Xᴴ(k) E(k)`); Shynk's `2 μ_m` is `μ / (M P_m)` here |
| Gradient, unnormalised | `g_b = F⁻¹(μ X_b* ∘ E_b)`, [1] (24) with `2μ_Shynk = μ`: in time, `μ Σ_m x_m* e_m`, the block LMS (9)-(10) |
| Constraint | `g_b[N:] = 0` when constrained ([1] (22)-(23)); skipped when not ([1] (30)) |
| Update | `W_{b+1} = W_b + F g_b`; the weights that filtered block b are `w_b` = the first N of `F⁻¹ W_b` |
| Partial last block | At the stream's end, samples past it are zero in the reference and the surveillance, and their errors are set to zero before `E_b`, so no fictitious sample updates the weights |
| Degeneracies | Constrained and unnormalised: block LMS with step μ, for any L. Normalised with λ = 1 and `P_{−1} = P`: block LMS with step `μ / (M P)` (A1) |
| Mean and mean square (derived here) | Independence assumption (the weight error `ε_b = w_b − w_o` independent of block b's data), a white circular Gaussian reference of power σ², `P = σ²`, constrained. With `β = μ/(Mσ²)`, `R_b = Σ_m x_m* x_mᵀ` over the block's L regressors and v the noise of power σ_v²: `ε_{b+1} = (I − βR_b) ε_b + β Σ_m x_m* v_m`. `E[R_b] = Lσ² I`; by the Gaussian moment theorem a regressor with itself gives `E[x* xᵀ x* xᵀ] = (N + 1)σ⁴ I` and two different ones `σ⁴ I`, so `E[R_b²] = L(N + L)σ⁴ I`. With a = μL/M: **mean** `E[ε_{b+1}] = (1 − a) E[ε_b]`; **mean square** `E‖ε_{b+1}‖² = r E‖ε_b‖² + μ² L N σ_v² / (M² σ²)`, `r = 1 − 2a + a²(1 + N/L) = 1 − μL(2 − μ)/M`. Shynk p. 21: the overlap-save FDAF has block LMS's convergence, misadjustment and stable range |
| Stability (derived) | `r < 1` ⟺ `0 < μ < 2`, whatever N and L. Normalised steps outside (0, 2) are refused. Measured with the power known (A5): bounded at μ = 1.9, drifting up at 1.95, erratic at 2.05, diverging at 2.1 and 2.3; with the power estimated the edge moves out a little |
| Misadjustment (derived) | In the steady state `E‖ε‖² = μ N σ_v² / (M σ² (2 − μ))`, so `M = σ² E‖ε‖² / σ_v² = μN / ((N + L)(2 − μ))`, which is `μ/(2(2 − μ))` at L = N: the expression the earlier evidence had fitted. Monte Carlo (A5): within 0.8 % with the power known at L = 8, 16 and 32 for μ = 0.1 and 0.5; with the power estimated (λ = 0.9), from −1.6 % to +2.9 %, and −3.05 % at L = N, μ = 0.8. Near the edge the independence assumption fails (μ = 1.9: measured 0.39 against 0.095 for `E‖ε‖²`). Farhang-Boroujeny's equations [2] §8.3.5 were not seen and are not compared |
| Tracking lag (derived here) | A tap turning at Doppler f_D, `w_o,b = g e^{jθb}`, θ = 2π f_D L / f_s. The mean recursion `E[w_{b+1}] = E[w_b] + a(w_o,b − E[w_b])` has the steady state `E[w_b] = g a e^{jθb} / (e^{jθ} − 1 + a)`, an error of power `\|g\|² ρ`, `ρ(θ, a) = 4 sin²(θ/2) / (1 − 2(1 − a) cos θ + (1 − a)²)` ≈ θ²/a² for θ ≪ a. Referring the tap to the block's center changes only its phase; the phase turn inside a block adds θ²/12 of the echo's power, 4.7e-3 noise powers at 50 Hz. Measured residuals exceed the model by +0.009 to +0.322 dB for μ ≤ 0.85 from 2 to 50 Hz (A16) |
| Residual and depth | `E\|e\|² = σ_v² (1 + M(μ) + Σ_m CNR_m ρ_m)` over the moving echoes m; `CA = 10 log10((1 + INR) / (1 + M + Σ CNR_m ρ_m))` = `expected_cancellation_depth_db(INR, 0, N_cpi, M + Σ CNR_m ρ_m)`: a filter whose weights come from earlier blocks removes none of the present block's noise, so the projection's `1 − P/N` is 1 (D49) |
| Step for a stated rate | Minimise `M(μ) + CNR ρ(θ, μL/M)` over μ ∈ (0, 1]; for small steps `μ* ≈ (32 CNR θ²)^{1/3}`. The steps checked: §3.3, F3 |
| Cold start | The disturbance passes until the weights converge: the first block alone carries `INR L` noise samples' energy, the transient, its mean square shrinking by r a block, `INR L / (1 − r)` |
| Warm-up and rewind | With `n_warmup_samples = W > 0` the filter runs ⌈W/L⌉ whole blocks of the stream from sample 0 (W rounded up to blocks; nothing is zeroed, the partial-block rule applying only at the stream's end), discards their output, and restarts at sample 0, history circular again, with the weights and per-bin power it reached. Rule: `⌈ln(INR/M) / −ln r⌉` blocks, for the mean-square error to fall from the disturbance to the misadjustment. A moving echo turns `2π f_D W / f_s` during it, which the output pass must re-acquire |
| Coherent residue | The lag error is a deterministic phasor: correlation integrates it over the CPI, so the moving echo's own cell, its nearest Doppler row, keeps `N_cpi CNR ρ sinc²(offset)` noise powers over a noise cell, offset the echo's distance from that row in bins |

### 3.6 Training scans, drift and the scan clock

Training scans are synthesised by `simulate.iq.scan_iq` before scan 0, at `t_j = start_time_s −
(n_training_scans − j) · training_period_s`, j = 0 … J − 1, with the scenario's disturbance only (no
`[[target]]`), their codes and noise drawn from `default_rng([seed, 19])` so the scans' own
generator is untouched and 005's replay stays bit for bit. In W2 the training scans are 1 s apart
(−4 … −1 s) although its scans are 30 s apart: `training_period_s` (default `scan_period_s`) is a
`[cancellation]` key. `training_age_s` (§3.8) is the scan's time less the training scans' mean time,
positive: +2.5 s at W2's scan 0. A `[[clutter]]` with `continuous_phase = true` enters scan i with
the phase `2π f_D t_i` it reached at the scan's start time, then turns at `f_D` inside the CPI as
today; `false` restarts every scan at its route phase, 005's model.

### 3.7 Mathematical contracts: training weights, RLS, the lattice, the Doppler basis

The residual is `e = s − X w`, `X`'s rows `x_nᵀ = [x[n], x[n−1], …, x[n−K+1]]` read circularly
unless stated (no conjugate on `w`, as every canceller in `adaptive/`).

| Contract | Statement |
| :--- | :--- |
| Training weights | `w = (Σ_j X_jᴴX_j)⁻¹ Σ_j X_jᴴs_j` over the training scans j, one CPI each: one Gram per CPI from `delay_basis_gram`, summed, one Cholesky solve (`ls_weights`), with optional `diagonal_loading_fraction`. Equal to the least-squares solution on the stacked rows (3.2e-15) and, for one CPI, to `ls_cancel`'s weights (3.5e-16). Peto and Seller's weight inheritance [7] eq. (46) is a warm start from the previous CPI; nothing in the sources opened names weights fitted once on target-free data and held, so the repo's name stands |
| Apply | `apply_cancellation(reference, surveillance, *, weights)` = `s − X w` with the circular history; equal to `s − parallel_hammerstein_basis(x, K) @ w` (5.1e-16) |
| Drift model | A path of CNR `c` whose phase is `2π f_D t`, the training scans at `t_j`: residual over the noise `1 + K/(J N) + c \|e^{j2πf_D t} − (1/J)Σ_j e^{j2πf_D t_j}\|²`, J scans of N samples, depth `10 log10((1 + INR(t)) / residual)`; INR(t) counts the drifting copy's pair with its static twin. Within a CPI the copy turns `2π f_D T_cpi` (0.0111°), which the model neglects |
| RLS | Exponentially weighted LS. After n samples (i = 0 … n − 1) the weights minimise `Σ_{i<n} λ^{n−1−i} \|s_i − x_iᵀw\|² + δ P̄_x wᴴ diag(λ^{n−k}) w`, k = 0 … K − 1 the tap. Recursion, with `u = x̄_n`: `k = P u / (λ + uᴴPu)`; a priori `ε_n = s_n − x_nᵀ w_{n−1}`; `w_n = w_{n−1} + k ε_n`; `P ← (P − k uᴴP)/λ`, made Hermitian every 4 096 samples. Start: `P(−1) = δ⁻¹ diag(1, λ, …, λ^{K−1}) / P̄_x`, `P̄_x` the reference's mean power, the weights zero. This start is the spec's, chosen so that the lattice equals RLS exactly (A25, D73); the libraries start from `δ⁻¹I` (MATLAB `dsp.RLSFilter`'s `InitialInverseCovariance`, padasip's `I/eps`) and [7] eq. (45) from the inverse of a sample sum. At K = 192 and λ = 0.999626 the diagonal runs from 1 to 0.931, so on R1 the two starts differ little (inferred). After n samples the weights equal the solve with `Φ_n + δ diag(λ^{n−k})`, `Φ_n = Σ_{i<n} λ^{n−1−i} x̄_i x_iᵀ`, to 1.1e-15 (n = 200; a rerun: 1.6e-15, and `λ^{n−1−k}` is 2.8e-5 off); from `P(−1) = I/δ` they equal `Φ_n + δλ^n I` to 9.2e-16. The regulariser decays as λⁿ: it is a start, not diagonal loading |
| A priori, not a posteriori | The residual returned is `ε_n`, the error with the previous weights (MATLAB `dsp.RLSFilter`, padasip, adafilt; [7] eq. (44) and [3] eq. (17) use the same error without naming it). The a posteriori `e_n = γ_n ε_n`, `γ_n = λ/(λ + uᴴP u)`, sits below the noise and would flatter the depth (−0.114 of the floor at K = 8, λ = 0.99); it stays inside the lattice |
| Misadjustment | Stationary, white reference: a priori excess `K(1 − λ)/(1 + λ)` of the noise. Monte Carlo (K = 8, λ = 0.99, 200 trials): 0.03728 ± 0.00320 against 0.04020; a second run 0.04026 ± 0.00313. Not seen printed in a source opened: the Monte Carlo is the citation |
| Lag (derived here) | A tap turning `θ` a sample, power `c` of the noise. With a white reference the weighted solve is the exponentially weighted mean of the turning tap; the a priori estimate lags it by one sample, so its error is `c ρ`, `ρ(θ, λ) = 4 sin²(θ/2) / (1 − 2λ cos θ + λ²)` ≈ θ²/(1 − λ)² for θ ≪ 1 − λ: §3.5's FBLMS form with `1 − a` → λ. The lag error is noise to the other taps, so the excess is `K(1 − λ)/(1 + λ) · (1 + cρ) + cρ`. Monte Carlo: measured over model 1.0166, 1.0084, 1.0421 at (λ, θ) = (0.99, 0.003), (0.995, 0.003), (0.98, 0.01), c = 10 |
| Forgetting factor for a stated rate | Minimise the excess over λ: 0.999626 for 005 P2's 2 Hz echo at K = 192 |
| LS lattice | The prewindowed (the reference zero before sample 0) a posteriori least-squares lattice (joint-process estimator): stage m holds the forward and backward prediction errors `f_m, b_m`, their weighted energies `F_m, B_m`, the cross-correlation `Δ_m`, the conversion factor `γ_m` and the regression coefficient `ρ_m`, updated in order m = 1 … K (written from the standard recursions and checked against RLS, not cited to an equation). Start `F_m(−1) = B_m(−1) = δ P̄_x`. Its a priori residual is `e_K / γ_K` |
| Lattice equals RLS | Prewindowed both, the lattice from `F = B = δ` equals RLS from `P(−1) = δ⁻¹ diag(1, λ, …, λ^{K−1})` to 1.47e-14 (a priori) and 4.3e-15 (a posteriori), rms residual 1.5e-2; from `P(−1) = I/δ` they differ by 9.6e-3 (K = 4, λ = 0.98, δ = 0.01). That start is why RLS uses the diagonal form (D73) |
| Doppler-extended basis | Columns `Φ_p X`, `(Φ_p)_{nn} = e^{j2π p f_b n / f_s}`, p = −P … P, shift-major ([3] eq. (8); [7] eqs. (30)-(31)); (2P + 1)K columns. n is the stream's sample index, counted from the stream's sample 0; [7] eq. (31) counts from the processed block's first sample, which is the same phase for every block that starts on a multiple of `n_block` (all the fits' blocks do). `f_b` is the fitted block's own bin, `f_s / n_block`: 9.765625 Hz for the full CPI, 156.25 Hz for 005 P2's 51 200-sample batch; [7] leaves `f_D` free, and tying it to the block is this spec's choice. The span equals that of the delayed shifted sequences `z_p[n − k]`, `z_p = x e^{j2π p n/n_block}`, whose weights carry the column phase `e^{−j2π p k / n_block}` (residuals 1.97e-14 apart, weights 1.9e-15; `e^{+j…}` would be 2.3e-3 off). Circular reads are exact because `n_block` divides the CPI |
| Notch of the extended basis | An echo at `x` bins of the block keeps `L_P(x) = 1 − Σ_{\|p\|≤P} D²(x − p)` of its power, D the block's Dirichlet kernel: exactly zero on a bin center within ±P. Between them, for small x, `L_P ≈ 2x² sinc²(x) / (P + ½)`. At x = 0.2048: exact 0.1306, 0.0478, 0.0290, 0.0162 for P = 0, 1, 2, 4 (measured 0.1263, 0.0467, 0.0287, 0.0165); the approximation gives 0.0486, 0.0292, 0.0162 for P = 1, 2, 4 |
| Residual of an extended fit | Residual over the noise `(1 − (2P + 1)K / N_B)(1 + c L_P(x))` for an echo of CNR c at x bins of a block of N_B samples, the rest of the disturbance in the span: `expected_cancellation_depth_db`'s own product form, with `n_basis = (2P + 1)K` and `inr_uncancelled_linear = c L_P(x)`. It is within 0.007 dB of every batched measurement in §3.4 (the additive form `1 − (2P+1)K/N_B + c L_P` reads 0.005 to 0.013 dB high). The stage's `cancellation_depth_bound_db` for `n_doppler_shifts > 0` is that function with `n_basis = (2P + 1)K` and no uncancelled term, the ceiling of the fit as for P = 0 |
| Toeplitz Gram | `wiener_smi`'s Gram is the autocorrelation method, the record taken as zero outside the CPI (its docstring). [7] §5.5 builds the same Toeplitz form from J estimated lags (its "supplemented autocorrelation matrix") and puts its short-batch loss down to the estimates' "large variance"; the edge-term mechanism and its scaling below are this spec's own, measured (A45). Against the covariance Gram of `ls_cancel` its edge terms leave an excess `c (K/N)² ΣCNR` of the noise, c flat in N within the Monte Carlo scatter for each echo set measured (A45's 0.127 to 0.146), and from 0.06 to 0.73 depending on where the echoes sit (§3.4) |

### 3.8 Output schema

**010a.** As scenario 005, the `leakage` stage writes `leakage.csv` and `cancellation.png`.
Neither is in `spec/data-001-formats.md` yet; this slice adds both, at the next minor schema
version, and one column: the run-directory tree gains both (the figure unless `--no-figures`);
the figures entry gains `cancellation.png`, scan 0 about the target before and after
cancellation; a new `leakage.csv` entry, one row per acceptance scan:

| Column | dtype | Unit | Req. | Meaning |
| :--- | :--- | :--- | :--- | :--- |
| `scan`, `time_s` | int, float64 | —, s | R | |
| `disturbance_inr_db` | float64 | dB | R | The scan's leakage and clutter power over the noise per sample |
| `cancellation_depth_db`, `cancellation_depth_bound_db` | float64 | dB | R | CA, and its prediction with no echo outside the span: `10 log10((1 + INR)/(1 − P/N))` for least squares, `10 log10(1 + INR)` for FBLMS |
| `floor_rise_db`, `uncancelled_floor_rise_db` | float64 | dB | R | The 216-cell floor about the target over the clean map's |
| `sinr_db`, `clean_sinr_db`, `sinr_loss_db`, `uncancelled_sinr_db` | float64 | dB | R | At the target's cell |
| `target_detections`, `uncancelled_target_detections` | int | — | R | CFAR clusters within one bin of the target |
| `gram_condition_number_max` | float64 | — | R | Largest 1-norm condition of a block's Gram; empty for FBLMS, which has none |
| `misadjustment_linear` | float64 | — | R | **New.** `σ̂_x² mean_b ‖w_b − w_W‖² / σ_v²`, `w_W` the scan's `wiener_smi` weights, `σ̂_x²` the code's mean power. Empty unless `method = "fblms"` and every `[[clutter]]` is static: with a moving echo the CPI's Wiener weights are its mean, and the column would measure the moving tap's swing (130.28 on F2's scan 0), not a misadjustment |

`leakage.csv` predates data-001's linear-on-disk principle and stays in dB; its new column is
linear.

**010b.** As 005 and 010a: `leakage.csv` and `cancellation.png` from the `leakage` stage, specified
by `spec/data-002-records.md` §3.4 (key `scan`). 010b adds, at data-002's next minor version:

| Column or file | dtype | Unit | Meaning |
| :--- | :--- | :--- | :--- |
| `target_id` | int | — | **New key column.** One row per target per acceptance scan, with every column of 010a's table above (005's and `misadjustment_linear`); 005's configs and F1–F3 have one target, so their rows gain `target_id = 0` and nothing else |
| `training_age_s` | float64 | s | Scan time less the training scans' mean time, positive after training (+2.5 s at W2's scan 0); empty unless `method = "training"` |
| `cancellation_depth_model_db` | float64 | dB | §3.7's drift model for `"training"`; empty otherwise |
| `cancellation_drift.png` | PNG | — | **New figure.** `cancellation_depth_db` and the model against `training_age_s`, the small aircraft's SINR on a second axis, the CFAR threshold factor marked; written for `"training"` with more than one scan |

Existing columns for the new methods: for `"training"`, `cancellation_depth_bound_db` is
`expected_cancellation_depth_db(INR, 0, N, K/(J N))` = `(1 + INR)/(1 + K/(J N))` (D49 widened
`n_basis` to 0): fixed weights remove none of the scan's noise and add their estimation error, J the
training scans; `gram_condition_number_max` is the summed Gram's condition (1.2188 in W1). For
`n_doppler_shifts > 0` the bound is §3.7's. The map: `pipeline.scan_products` fills the notch only
after `"least_squares"` and `"wiener"` (D50), so the training residual's zero-Doppler row below lag
K, where the small aircraft sits, reaches CFAR as it is; `fill_notch` would overwrite the small
aircraft's cell. The same holds for `"rls"` and `"lattice"`.

---

## 4. Core Decisions

### 4.1 D46 — `fast_block_lms` returns 005's `CancellationResult`

```
fast_block_lms(reference, surveillance, n_taps, *, step_size=0.1, n_samples_per_block=None,
               n_warmup_samples=0, constrained=True, normalise=True, forgetting_factor=0.9,
               power_floor_w=0.0, power_initial_w=None) -> CancellationResult
block_lms(reference, surveillance, n_taps, *, step_size, n_samples_per_block=None) -> CancellationResult
```

FBLMS returns 005's result type, not one of its own, so `cancel`, `scan_products` and the
`leakage` stage take it as they take the fits (inferred). The module docstring names the filter
"FBLMS (fast block LMS), Shynk's overlap-save FDAF" and carries the formulas of §3.5.

`residual` is `(n_samples,)`; `weights` `(n_blocks, n_taps)`, row b the weights that filtered block
b, so with the constraint every block's residual is `s_b − X_b w_b` exactly, `X_b` the rows of
`parallel_hammerstein_basis(reference, n_taps, (1,), bL, bL + L)` (A2); `gram_condition_number` is
`(n_blocks,)` of NaN, there being no Gram. `n_blocks = ⌈n_samples / L⌉`: unlike
`least_squares_cancel`, the block need not divide the stream, because an adaptive filter's block is
a step of a recursion, not an independent fit. Unconstrained, `F⁻¹ W_b` has M non-zero taps and its
output is a circular convolution; `weights` keeps the first N, and the residual is not `s − Xw`.
Nothing is applied silently: 005's rule. `block_lms` is the time-domain block LMS of [1] (9),
generalised to any block length, with the circular history and the same result type: the test oracle
of A1, at L = N and L ≠ N, and the clearest statement of what FBLMS computes.

Refusals (`ValueError`), each with its reason:
- streams not one vector each or of different lengths, `n_taps` outside `[1, n_samples]`,
  `n_samples_per_block < 1`, `n_warmup_samples` outside `[0, n_samples]`: no filter to run;
- `step_size <= 0`, and with `normalise=True` `step_size >= 2`: the filter diverges (§3.5,
  Stability; unnormalised, the bound `2/(M σ_x²)` depends on the data and is documented, not
  refused);
- `forgetting_factor` outside `[0, 1]`, `power_floor_w < 0`, `power_initial_w <= 0`, or a block
  whose `P_b + p_floor` is zero in some bin (a silent reference with no floor): the per-bin step
  needs a positive power to divide by.

### 4.2 D47 — the step convention is the formula of §3.5, normalised before it is constrained

Shynk writes `2μ` and an unnormalised power; the benchmarks put the 2 and the DFT's scale in
different places. The spec fixes one: `μ / (M P_b)` per bin, `P_b` a power per sample in the
reference's own units, so the mean error contracts by `1 − μL/M` on white input whatever the
reference's scale, and the stability bound is μ < 2 for every N and L. The step matrix acts on
`X* ∘ E` before the constraint, as [1] Table I; the other order (constrain the raw gradient,
then scale it per bin) is not the algorithm: on A1's stream (§6), N = L = 8, μ = 0.1, the 2-norm
of the final weights' distance from that stream's `wiener_smi` weights is 1.739 for the other
order and 0.1797 for Table I's; adafilt scales by `1/(P + ε)` and then
constrains, as Table I. Defaults: μ = 0.1, misadjustment 2.6 % (0.11 dB); λ = 0.9, a power
memory of `1/(1 − λ)` = 10 blocks ([1] p. 18, footnote 6); L = N [1] p. 17; no floor; the first
buffer's power as `P_{−1}`, which a white reference meets at once. The name `forgetting_factor` is
Shynk's word for λ; a name led by `power_` would need a unit suffix under rule R5, and λ has none.

`constrained=False` is kept, as [1] (30). On 005 it converges, every echo lying within N taps ([1]
p. 23), but leaves 0.223 to 0.233 dB over the noise on F1's five scans where the constrained filter
leaves 0.112 to 0.120, as [1] p. 23 warns; its two saved FFTs of five bought 14 % of wall time in
one session (3.033 against 3.540 s, one pass). No config uses it.

### 4.3 D48 — the stream is circular, and the filter rewinds after a warm-up

**History.** The delay line before sample 0 holds the reference's last N samples: 005's stream
is one period of a periodic code, so the code sent before the CPI is the CPI's own tail, and
every canceller in the module reads it so. The filter is therefore causal in the surveillance
only; a change to the reference's last sample moves the first block's output. A zero history
leaves the wrap-around of every echo unmodelled in the first block: on F1's five scans it costs
0.137 to 0.232 dB of depth.

**Warm-up.** A cold filter fails (§3.4: 15.010 dB predicted, 15.02 to 15.29 dB measured). A
streaming receiver pays that once, at power-on; 005's scans are separate CPIs, every path restarting
at its start phase. Carrying the weights into the next scan, [7] §5.9 eq. (46)'s weight inheritance,
would serve static clutter (inferred: W1's training weights, from other scans' codes, cancel scan 0,
A35), not P2's moving copy, which restarts 0.205 of a cycle away from where the last scan left it.
Two stand-ins were measured on all three variants, scans 0 to 4, at W = 25 536 (F1, F2) and 3 264
(F3), whole blocks:

| Device | F1 residual, dB | F2 residual, dB | F3 residual, dB |
| :--- | :--- | :--- | :--- |
| Rewind: adapt over the CPI's first W samples, restart at sample 0 | 0.1117 to 0.1196 | 0.2762 to 0.2845 | 2.4763 to 2.4838 |
| Causal lead-in: start cold W samples before sample 0, on the CPI's own tail, and run straight in | 0.1117 to 0.1197 | **6.6020 to 6.6650** | **3.0070 to 3.0510** |

The lead-in is the causal device on a periodic stream, and on static clutter it equals the
rewind. It fails on moving clutter because 005 synthesises a moving echo with a phase ramp over
the CPI that is not periodic: the tail precedes sample 0 with the echo 2π f_D T_cpi out of phase
(1.287 rad at 2 Hz), and the filter must re-acquire that jump. The rewind is chosen: the filter
converges on the scan's own opening `n_warmup_samples` and rewinds to sample 0 (§3.5). It looks
W samples ahead once per CPI, where the sliding fit looks 25 600 ahead at every hop; the price is
stated in §1 and §2.2, and A21 tests both sides.

### 4.4 D49 — what is derived, and how the depth is predicted

Derived here, from [1] (9)-(10), (15) and (24) and the independence assumption: the degeneracies,
the mean and mean-square contractions, the stability bound, the misadjustment, the tracking lag, the
cold-start energy and the warm-up rule (§3.5). The misadjustment is no longer a fitted expression:
the evidence's fit `μ/(2(2 − μ))` is the derived form at L = N, and the derivation supplies the
factor `2N/(N + L)` the fit could not see. Its Monte Carlo deviations (A5) are the estimated
power's, and the independence assumption's near μ = 2. No library function holds these formulas:
they live in this spec, in `tests/test_lms.py` and in the TOML comments that derive each `[verify]`
value, for nothing in the chain calls them at run time (inferred). `expected_cancellation_depth_db`
is widened to accept `n_basis = 0` (`0 <= n_basis < n_samples`), its docstring saying why (§3.5,
"Residual and depth"); for FBLMS the stage's bound column is `1 + INR`, the ceiling with no
misadjustment.

### 4.5 D50 — the map keeps FBLMS's residue; the stage measures the misadjustment

`fill_notch` sets the zero-Doppler cells below lag K to the noise because a projection empties them
exactly. FBLMS's residual is not a projection: those cells hold its misadjustment and, for a moving
echo, its coherent lag residue (§3.5). `pipeline.scan_products` fills the notch after
`"least_squares"` and `"wiener"` only, so CFAR sees that residue. On F2 it is 43.96 to 44.30 dB over
the clean floor at the echo's cell (zero-Doppler row, lag 16) against 44.14 predicted, one detection
per scan, on scan 0 at lag 16.00 and +0.80 Doppler bins, 42 cells (599.58 m of bistatic route,
299.79 m slant). On F3 the echo's cell is the +5 row, which no notch fill would reach: 54.28 to
54.64 dB at μ = 0.8 against 54.43 predicted (72.20 to 72.55 at μ = 0.1, against 72.40), one
detection per scan, on scan 0 at lag 16.00 and +5.11 Doppler bins, 60 cells. F1 has none at lag 16.
These detections are clutter that was not cancelled, at its true range and Doppler; the spec shows
them rather than hiding them, and the stage's target checks are unaffected. The least-squares fits'
counterpart is the parasitic line of §2.2, a detection at a false Doppler. The `leakage` stage, for
`method = "fblms"` with every `[[clutter]]` static, computes the scan's `wiener_smi` weights and
records `misadjustment_linear` (§3.8), checked against `[verify] misadjustment_linear` with
`misadjustment_tolerance_linear`.

### 4.6 D71 — training weights: summed Grams, one solve, applied as given

```
training_weights(reference_cpis, surveillance_cpis, n_taps, *, n_doppler_shifts=0,
                 diagonal_loading_fraction=0.0) -> tuple[NDArray[np.complex128], float]
apply_cancellation(reference, surveillance, *, weights, n_doppler_shifts=0) -> CancellationResult
```

One solve of the summed Grams is least squares on every training row at once (A31), where averaging
each CPI's solved weights would not be (inferred). `reference_cpis` and `surveillance_cpis` are
sequences of equal-length streams, reference first; the return is the weights and the 1-norm
condition of the summed, loaded Gram. `apply_cancellation` returns `CancellationResult(residual,
weights[None, :], [condition])` with the condition `NaN` when weights arrive without one. Nothing is
applied silently: the weights are a value the stage records, draws and checks. A target in a
training CPI is cancelled like clutter; the pipeline's training scans are target-free by
construction (§3.6), and a recorded stream's training CPIs are the user's responsibility, which the
docstring says. The function's arguments end in `_cpis` (they are coherent streams of any origin);
the scenario's TOML key counts scans (`n_training_scans`), because there they are whole scans on the
scan clock.

### 4.7 D72 — `rls_cancel` in `adaptive/recursive.py`, the a priori residual, warm-up and rewind

```
rls_cancel(reference, surveillance, *, n_taps, forgetting_factor_linear, initial_power_fraction=0.01,
           n_warmup_samples=0, history="circular") -> CancellationResult
```

`residual` is the a priori `ε`, the error before the sample updates the weights, not the a
posteriori error after it, which would flatter the depth (§3.7). `weights` is `(1, n_taps)`, the
final weights: a row per sample would be 2.5 GB on 005's CPI, and nothing in 010b needs snapshots;
`gram_condition_number` is `[NaN]`, there being no Gram. `history="circular"` reads the reference's
tail before sample 0, as every canceller in the module; `"zero"` is prewindowed, the linear
(zero-history) canceller 019 D60 leaves to this slice for a recorded stream, and the form A25
compares with the lattice. `history` is a function argument only, never a TOML value (§3.2).

**Start.** A cold start on 005 P2 passes the disturbance while the weights form: 25.74 dB over the
noise in the first 4 096 samples, 20.14 dB over the first 15 000, steady (0.214 dB; a rerun 0.2176)
after. Starting from the training weights of four P2 scans, with
`P(−1) = (1 − λ) diag(1, λ, …, λ^{K−1}) / P̄_x` (δ = 1/(1 − λ), a prior worth one memory of
samples), does not cure it (20.91 and 15.57 dB): those weights hold the 2 Hz copy's CPI average, not
its phase at sample 0, and λ = 0.999626 takes thousands of samples to forget the difference. So
`rls_cancel` takes FBLMS's warm-up and rewind (D48): it adapts over the stream's first
`n_warmup_samples`, discards that output and restarts at sample 0 with the weights and P reached. On
P2 the copy turns 2π · 2 Hz · W / f_s = 0.0236 rad during W = 15 000, which the output pass
re-acquires: the rewound run leaves 0.54 dB over the first 4 096 samples and 0.31 dB over the first
15 000, and the same 0.2176 dB after. An `initial_weights` warm start is not built: on this scene it
measured worse than the rewind. Refusals (`ValueError`), each a value the recursion has no meaning
for: λ outside (0, 1]; δ ≤ 0; `n_warmup_samples` outside `[0, n_samples]`; `history` not one of the
two; the stream checks of `adaptive/cancellation.py`. The sample loop is a Python loop that says why
(the recursion is the algorithm); it measured 1.6 to 2.1 ms of CPU a sample at K = 192 on two loaded
machines, so no config runs it (R1 is a slow test).

### 4.8 D73 — `lattice_cancel` equals RLS; the gradient lattice is not built

```
lattice_cancel(reference, surveillance, *, n_taps, forgetting_factor_linear,
               initial_power_fraction=0.01) -> CancellationResult
```

The least-squares lattice, prewindowed, returning the a priori residual `e_K/γ_K`; `weights` is `(0,
n_taps)` (a lattice holds reflection and regression coefficients, not transversal weights, which its
docstring says) and the condition empty. It is tested equal to `rls_cancel(..., history="zero")`
with `numpy.testing.assert_allclose` and no tolerance argument (A25): that works only because
`rls_cancel` starts from `P(−1) = δ⁻¹ diag(1, λ, …, λ^{K−1}) / P̄_x`, the start the lattice's `F = B
= δ P̄_x` corresponds to (§3.7). The lattice buys O(K) operations a sample and per-stage residuals;
it does not buy a different answer, and in pure Python its stage loop makes it slower than RLS at K
= 192, so no config runs it. It has no warm-up: a lattice's state is order-recursive and a rewind
would have to rebuild its backward errors from the history, so `"lattice"` refuses `n_warmup_samples
> 0` when `CancellationSettings` is built. The gradient adaptive lattice is not built (§4.12), so
`lattice_cancel` takes no `method` argument.

### 4.9 D74 — the Doppler-extended basis: sequences in, Peto and Seller's columns out

```
delay_doppler_basis(reference, *, n_taps, n_doppler_shifts, doppler_bin_hz, sample_rate_hz,
                    start=0, stop=None) -> NDArray[np.complex128]
```

The explicit rows `(stop − start, (2P + 1) n_taps)` of [3] eq. (8) and [7] eq. (30), shift-major:
the oracle and the short-window form, as `parallel_hammerstein_basis` is for the odd orders. Rows
`start … stop − 1` are those rows of the whole stream's basis: the column phase
`e^{j2π p f_b n/f_s}` counts n from the stream's sample 0, not from `start`, as
`parallel_hammerstein_basis(start=, stop=)` indexes its rows; for a window starting on a multiple of
`f_s/f_b` the two counts agree, and A28 uses such a window. The bin in hertz needs `sample_rate_hz`
to become cycles a sample, so the signature takes it, and it refuses a bin whose period
`sample_rate_hz / doppler_bin_hz` is not a whole number of samples dividing the stream (the circular
reads would no longer be exact). A test of a fit calls it with
`doppler_bin_hz = sample_rate_hz / n_block`, the fit's own bin; the docstring says so. The fits
never build it: `least_squares_cancel`, `ls_cancel`, `ls_cancel_batched`, `ls_cancel_sliding`,
`delay_basis_gram`, `training_weights` and `apply_cancellation` take `n_doppler_shifts=0`, and the
module's private `_odd_order_bases` becomes `_basis_sequences`, returning the 2P + 1 sequences `z_p`
so that the existing FFT Gram assembly, windows and `_fitted` run unchanged on them (a prototype ran
that path on the repo's own private functions). The shift unit is the block's bin, `f_s / n_block`
(the CPI's for a full fit, the batch's for a batched or sliding one), so no bin parameter reaches
the fits; the returned weights are converted to the column form (phase `e^{−j2π p k/n_block}`), so
`s − X̃ w` holds with `delay_doppler_basis`'s rows (A28). `n_doppler_shifts > 0` refuses
`odd_orders` other than `(1,)`: nothing in 010b needs both. Its name: "Doppler-extended basis"; its
full-CPI and batched fits are the sources' ECA and ECA-B (§1). It is not ECA-C, 019's per-carrier
canceller for OFDM (orthogonal frequency-division multiplexing) broadcasts (019 D63), nor ECA-CD,
which adds Doppler-shifted copies per carrier and is not built (019 §4.7). The docstring states what
§3.4 shows: on a tone between bins the extension gains less than a shorter batch at the same line
level, at many times the solve cost; it earns its columns on clutter at bin centers.
[7] §5.2 gives the same two warnings: the cost grows with J(2P + 1), and "the overextended filter
notch may prevent the detection of low Doppler frequency targets", W1's small aircraft among them.
No variant sets `n_doppler_shifts`; A41, A43 and A44 show the basis on 005 P2 scan 0.

### 4.10 D75 — no Toeplitz-Gram weighted LS; `wiener_smi` keeps its docstring and gains the limit

No function fits a canceller on the Toeplitz (autocorrelation) Gram: `ls_cancel`'s covariance Gram
leaves no such excess (A45), so a Toeplitz fit would add one (inferred: the spec measures the
excess, not a use for the fit). `wiener_smi` already is that Gram on the zero-padded record; its
docstring gains the scaling, not a fixed block length: the edge terms leave an excess of about
`c (K/N)² ΣCNR` of the noise, c from 0.06 to 0.73 in the four echo sets measured (§3.4; A45's random
set, 0.127 to 0.146), so a stated excess ε needs `N ≳ K √(c ΣCNR / ε)`: 11 085 to 38 666 samples for
ε = 0.01 at K = 16, ΣCNR = 8e4. On 005's scene it is harmless; at A45's N = 64 it is 672 times the
floor (§3.4). The covariance fit for array covariances is spec 022's `toeplitz_weighted_fit` (AML,
asymptotic maximum likelihood), not a canceller.

### 4.11 D76 — the drift is shown, not fixed; continuous phase is opt-in

**For the user guide.** W2 shows that a background learned before the target arrives goes stale: at
0.108° a second on one 30 dB echo the depth falls 19 dB in 150 s. A per-CPI refit holds the depth
(41.88 dB) and loses the small aircraft. That is a limit of 005's chain, where each canceller sees
one CPI: any memory that fits inside a CPI also takes the small aircraft (an RLS memory of one CPI,
0.1024 s, leaves it 0.0938 of its power, −10.28 dB), and retraining needs target-free scans, which a
radar with the target present does not have. It is not a limit of adaptation as such. The drift
turns 2.36e-10 rad a sample and the small aircraft 3.93e-7, a factor of 1 667, so a canceller run
across scans with a memory of 1 to 3 s would follow the drift (lag 0.0154 to 0.1367 dB over the
noise) and keep the small aircraft (−0.42 to −0.05 dB). That needs a stream that runs across CPIs,
which neither 010a nor 010b builds (§4.12); W2's 30 s gaps between scans would also have to be
filled. The `[[clutter]] continuous_phase` key is opt-in so that 005's configs and F1–F3 replay bit
for bit (`exp(j 2π · 2 Hz · t)` at whole seconds is 1 only to the last bit).

### 4.12 Deliberately not built

| Not built | Why |
| :--- | :--- |
| A stream synthesised across CPIs, and a canceller run along it | The setting FBLMS is built for, where its latency and causality would be measured rather than emulated and no warm-up is needed; also what a cross-scan memory between W2's drift and the small aircraft (D76) would need. It needs `scan_iq` (in `simulate/iq.py` after refactor PR 5) and `signal.stream_baseband` to carry phase and code across scans, outside this scenario; W2's continuous phase is the part 010b needs. A follow-on spec, the cross-CPI canceller |
| Overlap-add sectioning | [1] p. 24: the same complexity and "virtually identical" convergence, with a transformed previous block and the J matrix to keep |
| Partitioned FBLMS | [2] §8.4; it shortens the latency of a long filter, and 192 taps at 24 µs need no shortening |
| A parallel-Hammerstein FBLMS (005 P3) | A multichannel filter on `\|x\|²x`; 005 P3's linear basis stops at the Bussgang floor (the distortion uncorrelated with the code) whichever solver fits it |
| Time-domain NLMS (normalised LMS) | A time-domain LMS costs 2K = 384 multiplies a sample against FBLMS's 48.9 |
| Variable step (VSLMS, variable-step-size LMS, [2] §14.7), leakage factor | The fixed step with the lag model already makes the trade-off visible; adafilt's `leakage` (default 1, none) is the only one in the sources seen, not built |
| FBLMS weights carried from scan to scan | 005's scans restart every path's phase (§4.3): inherited weights ([7] §5.9) would serve static clutter, but P2's moving copy restarts 0.205 of a cycle away, so FBLMS's weights and per-bin power are not carried to the next scan. Weights carried across CPIs are 010b's training-weights option (`training_weights`, `apply_cancellation(weights=)`, D71): one least-squares solve over the summed Grams of target-free CPIs, held. Held weights keep a slow target inside the taps that a per-CPI refit cancels, and drift when the clutter changes (W1, W2) |
| A step-design or misadjustment function | Nothing in the chain calls the formulas at run time (inferred), so they stay in the spec and the tests (D49) |
| A Toeplitz-Gram weighted-LS canceller | Its edge terms add an excess the covariance Gram of `ls_cancel` does not (D75) |
| The gradient adaptive lattice (`method="gradient"`) | No source for its recursions was opened at equation level (Griffiths 1977 is named by MathWorks only); gradient adaptation is FBLMS's lesson (010a); the LS lattice carries the order-recursive one |
| QR-RLS (RLS by QR decomposition), sliding-window RLS, fast transversal filters | Numerically different routes to the same weighted solve; the conventional form with periodic symmetrisation ran 60 000 samples at K = 192 without trouble (A42, A46) |
| Retraining while a target is present, or masking it out of the training | Needs a detector in the loop and a decision about what is target; outside a canceller |
| Doppler extension with odd orders | Nothing in 010b needs both (D74) |

### 4.13 Workstream boundary

`adaptive/recursive.py` imports `CancellationResult` and the stream checks from
`adaptive/cancellation.py`; `cancel`'s `"rls"` and `"lattice"` branches import `recursive` inside
the branch, as its `"fblms"` branch must import `lms` (010a), because both modules import
`CancellationResult` from it. `training_weights`, `apply_cancellation` and `delay_doppler_basis`
stay in `adaptive/cancellation.py`, because the Doppler keyword runs through the fits' private
Gram code and a second module would have to import it.

010a claims:

```
config/scenario_010_{static_leakage,varying_clutter,fast_clutter}.toml   (with [verify])
spec/scenario-010-leakage-cancellers.md           (010a's items marked built; deleted by 010b)
a row in the Scenarios table of docs/README.md; a row in CLAUDE.md's maths table
spec/data-001-formats.md                          (run-directory tree, figures, a leakage.csv entry; minor version)
src/radar_forge/adaptive/lms.py                   (new: fast_block_lms, block_lms)
src/radar_forge/adaptive/__init__.py              (its module list)
src/radar_forge/adaptive/cancellation.py          (cancel's "fblms" branch; expected_cancellation_depth_db at n_basis = 0)
src/radar_forge/settings.py                       (CancellationSettings: "fblms" and its six keys)
src/radar_forge/pipeline.py                       (fill_notch after least squares only)
src/radar_forge/verify/leakage.py                 (FBLMS bound, misadjustment_linear)
src/radar_forge/verify/stepper.py                 (docstring: the two new [verify] keys)
scripts/regen_golden.py, tests/data/golden/fingerprints.csv   (three FAST_SCANS rows at 0)
tests/test_lms.py (new), tests/test_performance.py (one benchmark)
```

Consumed unchanged: `pipeline.scan_iq`, `signal.stream_baseband`, `propagation/free_space.py`
(`disturbance_paths`), `range_doppler_product`, `detection.py`, and in `adaptive/cancellation.py`
`CancellationResult`, `ls_cancel`, `ls_cancel_batched`, `ls_cancel_sliding`, `wiener_smi`,
`cancellation_depth_db`, `parallel_hammerstein_basis` (A2's oracle). `adaptive/covariance.py` and
`adaptive/detectors.py` belong to scenario 007; nothing here touches them.

010b claims:

```
config/scenario_010_{slow_target,drifting_clutter}.toml   (with [verify])
spec/scenario-010-leakage-cancellers.md        (deleted by 010b)
a row in the Scenarios table of docs/README.md; rows in CLAUDE.md's maths table
spec/data-002-records.md                        (leakage.csv: one row per scan and target; target_id, training_age_s,
                                                 cancellation_depth_model_db; cancellation_drift.png)
src/radar_forge/adaptive/recursive.py           (new: rls_cancel, lattice_cancel)
src/radar_forge/adaptive/__init__.py            (its module list)
src/radar_forge/adaptive/cancellation.py        (delay_doppler_basis, training_weights,
                                                 apply_cancellation, n_doppler_shifts, cancel's
                                                 branches, wiener_smi's docstring, its references, §4.14)
src/radar_forge/settings/, scenario.py          ([cancellation] keys of §3.2,
                                                 [[clutter]] continuous_phase)
src/radar_forge/simulate/iq.py                  (training scans; continuous phase)
src/radar_forge/verify/leakage.py               (every target, training age, drift model, keys)
src/radar_forge/figures/                        (render_cancellation_drift, in the cancellation family)
tests/test_recursive.py (new), tests/test_cancellation.py (training, Doppler rows)
```

Consumed unchanged: `signal.stream_baseband`, `propagation/free_space.py` (`disturbance_paths`,
`static_clutter_paths`), `range_doppler_product`, `detection.py`, `adaptive/lms.py`, and in
`adaptive/cancellation.py` `CancellationResult`, `ls_weights`, `parallel_hammerstein_basis` (A32's
oracle) and `wiener_smi`'s maths. Architecture-002's "Build order" places the rest:
"`ofdm_carrier_cancel` goes to `adaptive/carrier.py` from 019's PR, whichever of 019 and 010b lands
first, as it would take `adaptive/cancellation.py` past 800; the next addition there after 010b
moves `training_weights` and `apply_cancellation` (≈ 90 lines) to `adaptive/training.py`."

### 4.14 A citation the code must correct

`clutter.py` (to be `adaptive/cancellation.py`) cites its reference [5], Colone, Palmarini, Martelli
and Tilli 2016, for "batched" and "sliding" fits; that is right, and stays [6] here. ECA and the
batched ECA-B are Colone, O'Hagan, Lombardo and Baker 2009 [5]; the Doppler-shifted replicas of the
Doppler-extended basis are credited by [3] to Colone and Lombardo 2006 [4], not to "Colone 2009".
The module docstring adds Colone, O'Hagan, Lombardo and Baker 2009 for ECA-B beside its own [5]'s
eqs. (3)-(4), in a `docs(spec)` commit before 010b, as CLAUDE.md asks.

### 4.15 Questions an implementer asked

1. A4's mean error is the 2-norm of the run-averaged weight-error vector, with the power known
   (`forgetting_factor = 1`, `power_initial_w = 1`), as the derivation assumes.
2. A5's `M̂` comes from the weights: `σ_x²` times the mean over the last third of the blocks of
   `‖w_b − h‖²`, over `σ_v²`, averaged over runs.
3. D47 and A1 use A1's stream as §6 defines it, not `tests/test_cancellation.py`'s fixture, which
   passes the code through an amplifier and turns its lag-4 echo.

---

## 5. Build Sequence

**010a** is steps 1–6, **010b** 7–13 (§1); counts: architecture-002's ledger, `wc -l` at `1a90002`.

```
  010a:
  1. adaptive/lms.py           + block_lms                     (the oracle first, any block length)
                               + fast_block_lms                (D46-D48)
  2. adaptive/cancellation.py  cancel -> "fblms"; expected_cancellation_depth_db(n_basis = 0)
  3. settings.py               CancellationSettings: method "fblms", six keys, refusals
  4. pipeline.py, verify/leakage.py, verify/stepper.py   notch, bound, misadjustment_linear  (D49, D50)
  5. config/scenario_010_*.toml (three, with [verify]); FAST_SCANS and fingerprints
  6. tests: tests/test_lms.py per step, then the [verify] tables; the benchmark

  010b:
  7. adaptive/cancellation.py  + training_weights, apply_cancellation               (D71; A31-A33)
  8.                           + _basis_sequences, n_doppler_shifts, delay_doppler_basis (D74; A28-A30)
  9. adaptive/recursive.py     + rls_cancel                                           (D72; A24, A26, A27)
                               + lattice_cancel                                       (D73; A25)
 10. adaptive/cancellation.py  cancel -> "training", "rls", "lattice"; wiener_smi docstring (D75)
 11. settings/, scenario.py, simulate/iq.py  §3.2 keys, training scans, continuous_phase   (D76)
 12. verify/leakage.py, figures/              target_id, training age, models, figure
 13. config/scenario_010_{slow_target,drifting_clutter}.toml (with [verify]); FAST_SCANS and fingerprints
```

| Step | Module | Lines after | Notes |
| :--- | :--- | ---: | :--- |
| 1 | `adaptive/lms.py` *(new)* | about 250 | Module docstring with the §3.5 formulas, the derivation's result and references, `__all__`, two functions and their checks. The block recursion is a Python loop that says why |
| 2 | `adaptive/cancellation.py` *(edit)* | about 595 | 584 today (`clutter.py`), plus about 11: a dispatch branch and a widened precondition |
| 3 | `settings.py` *(edit)* | about 461 | 427 today, plus about 34: six fields and their refusals. The count holds if 010a lands before refactor PR 4, which architecture-002 places "about the fifth of order 1" |
| 4 | `pipeline.py`, `verify/leakage.py`, `verify/stepper.py` *(edit)* | about 535, 305, 275 | 532, 266 and 266 today, before 009, 013 and 015 widen `pipeline.py`. `pipeline.py` is past R10's 500-line warning already; this adds one condition |
| 5 | three configs | — | 005's blocks copied (§3.1); every `[verify]` value derived in a comment, as 005's are |
| 6 | `tests/test_lms.py` *(new)*, `tests/test_performance.py` *(edit)* | about 300, 165 | `test_performance.py` 145 today, plus one benchmark (about 20, est.). Scenarios 005 and 006 keep passing their `[verify]` tables throughout |
| 7, 8, 10 | `adaptive/cancellation.py` *(edit)* | about 745 | 595 after 010a; §4.13. R10 warns past 500; one concept (least squares on delay bases) |
| 9 | `adaptive/recursive.py` *(new)* | about 250 | Two functions and their checks; the sample loops are Python loops that say why |
| 11 | `settings/`, `scenario.py`, `simulate/iq.py` *(edit)* | +30, +12, +35 | `simulate/iq.py` about 160 (est.) before Phase 6 and about 300 after every Phase 6 spec; settings and `scenario.py` +42 together (architecture-002's ledger: 010b 35 and 42) |
| 12 | `verify/leakage.py`, `figures/` *(edit)* | about 395; +40 | 010a leaves `verify/leakage.py` at about 305; the figure joins the `figures/` package's cancellation family (the ledger's 010b: 40) |
| 13 | two configs | — | 005's blocks copied (§3.1); each `[verify]` value derived in a TOML comment |
| — | `tests/test_recursive.py` *(new)*, `tests/test_cancellation.py` *(edit)* | about 260; +160 | Scenario 005 and F1–F3 keep passing their `[verify]` tables bit for bit throughout |

---

## 6. Acceptance Criteria

Unit criteria live in `tests/test_lms.py` (010a), `tests/test_recursive.py` and
`tests/test_cancellation.py` (010b); the `[verify]` criteria run in `tests/test_scenarios.py`
over the acceptance scans, marked `slow`; 010a adds one benchmark to
`tests/test_performance.py`. Monte Carlo criteria state their runs and interval and use fixed
seeds. One scan of 005's scene costs about 7 s through `rd` (832 s for 120 scans on the loaded
prototype machine), so every config here enters the fast table of `scripts/regen_golden.py` at
0, slow tier only: 010a's three as `FAST_SCANS` rows, fingerprinted over three scans; 010b's
two as `FAST_SCANS` rows too, fingerprinted over their acceptance scans.

### 6.1 010a: FBLMS

**A1's stream**, used by A1, A2, A3, A21 and D47: `x = noise_waveform(4000,
rng=np.random.default_rng(20261105))`, then unit-power complex noise `v` from the same generator,
`(standard_normal(4000) + 1j standard_normal(4000)) / √2`, and `s = 100 x + 30 x[n − 2] +
10 x[n − 4] + v`, the delays circular; N = 8. The fast suite's share of 010a is A1 to A4, A6, A7
and A21, on short streams; A5 is slow. A11, A14, A17 and A21's least-squares half are the
baselines failing; A8 to A10, A12, A13, A19 and A21's streaming half the filter succeeding on the
same data. A14's last clause and A18 are the comparisons FBLMS loses on depth, kept in the suite;
A20 and A23 are where it wins, on cost and on lines.

| # | Criterion | Bound | Measured (prototype) | Why that tolerance | Where |
| :--- | :--- | :--- | :--- | :--- | :--- |
| A1 | **Block LMS degeneracy**: constrained, unnormalised `fast_block_lms` equals `block_lms` (μ = 1e-3) at L = 5, 8 and 13, weights and residual; normalised with λ = 1 and `power_initial_w = 1` equals `block_lms` at μ/((N + L) P) | `max\|Δw\| ≤ 1e-12 max\|w\|` (`max\|w\|` 98.3) | unnormalised 7.142e-14, 7.110e-14, 7.110e-14; normalised 4.281e-14, 5.689e-14, 5.687e-14 | round-off of hundreds of recursions of FFTs | `test_lms.py` |
| A2 | **Residual identity**: each block's residual is `s_b − X_b w_b` with `parallel_hammerstein_basis`, circular; with L = 13, 308 blocks, the last of 9 samples; `gram_condition_number` all NaN | `≤ 1e-12 max\|s\|` | 5.598e-16; 2.735e-16 | one FFT product against one matrix product | `test_lms.py` |
| A3 | **Warm-up identity**: `n_warmup_samples = n_samples` starts the output pass at a cold pass's final weights | exact | 0.000e+00 | the same arithmetic | `test_lms.py` |
| A4 | **Contractions**: white input, N = 16, 200 runs × 40 blocks, σ_v² = 1e-8, the power known (`forgetting_factor = 1`, `power_initial_w = 1`) as the derivation assumes; slopes of the log of the run-averaged error's norm (mean) and of the mean squared error (mean square) | mean within 0.01 of 1 − a at μ 0.1, 0.03 at μ 0.5 (L = 8, 16, 32); mean square within 0.01 of r at μ 0.1, 0.04 at μ 0.5, 0.05 at μ 0.8 | over 10 seeds, mean 0.9500, 0.7507, 0.8324, 0.6669 (1 − a 0.95, 0.75, 0.8333, 0.6667); mean square 0.9050, 0.6190, 0.7374, 0.4972 and 0.5028 at μ 0.8 (r 0.905, 0.625, 0.75, 0.5, 0.52; the squared mean (1 − a)² would be 0.9025, 0.5625, 0.6944, 0.4444, 0.36) | the estimates' bias plus four of their seed-to-seed standard deviations | `test_lms.py` |
| A5 | **Misadjustment and stability** (Monte Carlo, slow): N = 16, h_k ∝ 0.9^k e^{jπk/5}, σ_v² = 0.01, 200 runs, M over the last third of 3 000 blocks (1 500 at L = 32); then N = L = 16, power known, 200 runs × 1 500 blocks at μ = 1.9 and 2.1 | `\|M̂/M − 1\|` ≤ 0.02 with the power known at (L, μ) ∈ {8, 16, 32} × {0.1, 0.5}; ≤ 0.05 with it estimated there and at L = 16, μ = 0.8; `E‖ε‖²` at block 1 500 below 10 at μ = 1.9 and above 1e3 at 2.1 | known +0.0042, −0.0078, +0.0004, −0.0022, +0.0048, −0.0001; estimated +0.0285, −0.0003, +0.0085, −0.0142, +0.0070, −0.0157, and −0.0305 at μ 0.8; 0.3909 and 2.365e+05 | the largest deviation plus four standard errors, rounded up; near the edge, a decade either side of what 1.95 reached (2.421) | `test_lms.py` |
| A6 | **Refusals** of §4.1, each with its message, `step_size = 2` among them | raises | — | — | `test_lms.py` |
| A7 | **Dispatch**: `cancel` with `method = "fblms"` equals the direct call bit for bit; the settings refusals of §3.2 | exact; raises | — | one code path | `test_lms.py` |
| A8 | **F1 Wiener weights**: `misadjustment_linear` per scan | 0.0263 ± 0.0013 | 0.02637 to 0.02659 (mean 0.02651) | §3.3 | F1 `[verify]` |
| A9 | **F1 depth**: `cancellation_depth_db` per scan; against each scan's own INR the prediction is within −0.0069 to +0.0012 dB | 40.832 ± 0.05 | 40.8161 to 40.8323 | §3.3 | F1 `[verify]` |
| A10 | **F1 map**: floor rise and SINR loss; the target once per scan, never uncancelled | 0.11 ± 1.0 dB each; 1 and 0 | floor 0.032 to 0.210 dB, loss −0.040 to 0.162 dB; 1 and 0 every scan | 005's | F1 `[verify]` |
| A11 | **Cold start fails** (slow): F1 with `n_warmup_samples = 0` | residual ≥ 10 dB over the noise every scan; the target in no scan | 15.02 to 15.29 dB (15.010 predicted); 0 of 5 | the transient, §3.4 | `test_lms.py` |
| A12 | **F2 tracks 2 Hz**: `cancellation_depth_db` per scan | 41.474 ± 0.05 | 41.4457 to 41.4618 | §3.3; the center is the model's, not fitted | F2 `[verify]` |
| A13 | **F2 map**: floor rise and SINR loss; the target once per scan, never uncancelled | 0.26 ± 1.0 dB each; 1 and 0 | floor 0.132 to 0.344 dB, loss 0.078 to 0.312 dB; 1 and 0 every scan | 005's | F2 `[verify]` |
| A14 | **F2 against 005's fits** (slow, same scans): the full-CPI fit misses the target every scan and the batched fit (51 200) leaves ≥ 1.5 dB, where FBLMS leaves ≤ 0.35 dB; on scan 0 the sliding fit (400 / 25 600) leaves less than FBLMS | as stated | full CPI 21.183 to 21.205 dB, 0 of 5; batched 1.851 to 1.861 dB; FBLMS 0.2763 to 0.2847 dB; sliding 0.030 dB against 0.279 dB | the pair 005 A11 began; the sliding fit's depth stated, not hidden | `test_lms.py` |
| A15 | **Coherent residue** at the moving echo's own cell (its nearest Doppler row, lag 16) over the clean floor: F2 at μ 0.1, F3 at μ 0.8 | 44.14 ± 1.5 dB; 54.43 ± 1.5 dB | 43.96 to 44.30 dB; 54.28 to 54.64 dB | the model's bias at each rate (A16) and the floor's 0.3 dB scatter | `test_lms.py` |
| A16 | **Lag model** (slow, scan 0 of the P2 scene per rate, the moving copy at 2, 5, 10, 20, 50 Hz, μ = 0.1 and the model's step ≤ 0.85, each warmed up by the rule): measured residual over the noise minus the model's | in [−0.05, 0.35] dB | +0.009 to +0.322 dB | below, the residual's scan-to-scan scatter (0.0084 dB over F2's five scans); above, an observed bound, not a derived one: what the mean-lag model leaves out grows with the lag; at μ = 1.12 the gap is +0.578 dB | `test_lms.py` |
| A17 | **F3 baselines fail** (slow): FBLMS at μ = 0.1 and the batched fit over the five scans; 005's sliding window (400 / 25 600) on scan 0 | floor rise ≥ 10 dB for all three; the batched fit finds the target in no scan | FBLMS at 0.1: 13.04 to 14.20 dB (the target still found, 11.78 to 14.83 dB of SINR lost); batched: 24.36 to 24.84 dB, 0 of 5; sliding: 15.36 dB on scan 0, missed (14.71 to 15.36 dB over five, found in 3) | the target's 14.20 dB of CFAR margin (26.57 over CA-CFAR's 12.375 dB factor) gone | `test_lms.py` |
| A18 | **F3 the tuned sliding fit is deeper** (slow): 400 / 1 600 (0.45 ms window) against FBLMS at μ = 0.8, scan 0 | the sliding residual ≥ 1 dB below FBLMS's | 0.187 against 2.482 dB, 2.295 dB below | the comparison FBLMS loses, kept in the suite | `test_lms.py` |
| A19 | **F3 tracks 50 Hz**: `cancellation_depth_db`; floor rise and SINR loss; the target every scan, never uncancelled | 39.020 ± 0.4 dB; 2.28 ± 1.5 dB each; 1 and 0 | 38.8013 to 38.8144 dB, the model 0.205 to 0.218 dB high; floor 2.172 to 3.204 dB, loss 1.743 to 3.049 dB; 1 and 0 every scan | §3.3 | F3 `[verify]` |
| A20 | **Cost** (benchmark): one 005 P2 scan through FBLMS with its warm-up against the line-free least-squares fit of equal depth, `ls_cancel_sliding(400, 25 600)`, CPU time (`time.process_time`) in one process | FBLMS ≤ 1/5 of the sliding fit's | 1.266 to 1.625 s against 38.953 s (1/24 to 1/31) | CPU time, steadier than wall time on a shared machine; a factor of five of margin | `test_performance.py` |
| A21 | **Causality, both sides**: on A1's stream, N = L = 8, μ = 0.5, a change of 1 at `s[2003]` (block 250) leaves FBLMS's residual before sample 2000 unchanged bit for bit at `n_warmup_samples` = 0 and 2 000, and moves sample 0 at 2 400, a warm-up that reaches it; the full-CPI and sliding (500 / 500) fits change the residual before 2000 | exact; > 0; > 0 | 0.000e+00 and 0.000e+00; 1.553e-07; 1.589e-03 and 3.435e-03 | the latency of §2.2, streaming and as configured | `test_lms.py` |
| A22 | **Whole window**: every config's inherited `rd` and `detect` checks over 120 scans, the existing `test_the_whole_window_passes_every_check` | 005's values | every check passes in all three: `detection_fraction` 1.0; `rate_error_max_mps` 0.0789 (F1), 0.0834 (F2), 0.0964 (F3, warm-up 3 600) against 0.298741; plots (recorded as `n_detections`) 399, 499 and 697 in 120 scans; `rd` took 624 to 1 165 s a window on the loaded machine | 005's | `[verify]`, slow tier |
| A23 | **Parasitic lines** (slow, scan 0): at lag 16, the least-squares fits of equal depth with 64 solves (2 Hz) and 512 (50 Hz) leave a line at ±1/T_hop from the echo; FBLMS's strongest cell more than 3 bins from its echo is its residue's skirt | lines ≥ 30 dB over the clean floor; FBLMS's off-echo cell ≥ 15 dB below its echo cell | 38.60 to 38.91 dB (2 Hz), 48.66 to 49.46 dB (50 Hz); FBLMS 22.66 under 44.25 dB and 25.58 under 54.56 dB | 005's A12 measured the same lines at its own hop | `test_lms.py` |

### 6.2 010b: training weights, RLS and the lattice, the Doppler basis

The fast suite's share of 010b is A24, A25 and A28 to A33, on streams of at most 8 192 samples.
R1 (A39, A40, A42, A46) runs RLS at K = 192 on 005 P2's scan 0: two 15 000-sample starts for A40
and a 15 000-sample warm-up with a 60 000-sample output pass for A42, about 105 000 RLS samples
at 1.6 to 2.1 ms a sample, about 3 to 4 minutes of CPU, slow tier. A34, A39, A40 and A43 are the
baselines failing; A35, A37 and A42 the current methods succeeding on the same data; A36, A38,
A41, A44 and A45 are limits stated, not hidden.

| # | Criterion | Bound | Measured (prototype) | Why that tolerance | Where |
| :--- | :--- | :--- | :--- | :--- | :--- |
| A24 | **RLS is weighted LS**: K = 8, λ = 0.99, δ = 0.5, 200 samples, prewindowed; weights after n = 200 samples against the solve with `Φ_n + δ diag(λ^{n−k})` (§3.7's indexing) | `max\|Δw\| ≤ 1e-12` | 1.132e-15; from `I/δ` against `Φ_n + δλⁿI`: 9.155e-16 | round-off of 200 rank-one updates | `test_recursive.py` |
| A25 | **Lattice equals RLS**: K = 4, λ = 0.98, δ = 0.01, 400 samples, prewindowed, seed 1; a priori residuals | `assert_allclose`, no tolerance argument (rtol 1e-7) | max 1.468e-14 on an rms of 1.514e-2; from `P(−1) = I/δ` 9.649e-3 apart, which the test must not use | the two are one algorithm (D73) | `test_recursive.py` |
| A26 | **A priori misadjustment** (Monte Carlo, slow): K = 8, λ = 0.99, σ_v² = 0.01, white input, 200 trials, last 2 000 of 4 000 samples; and the a posteriori residual below the floor | mean within 0.008 of K(1 − λ)/(1 + λ) = 0.04020; a posteriori excess < 0 | 0.03728 ± 0.00320; a second run 0.04026 ± 0.00313 and −0.11383 ± 0.00268 | the model plus 2.5 of the run's half-widths | `test_recursive.py` |
| A27 | **Lag model** (Monte Carlo, slow): a tap of CNR 10 turning θ a sample, (λ, θ) = (0.99, 0.003), (0.995, 0.003), (0.98, 0.01), 200 trials | measured over model in [0.98, 1.06] | 1.0166, 1.0084, 1.0421 (half-widths 0.0045 to 0.0100); a rerun 1.0156, 1.0117, 1.0418 | an observed bound, as A16: the mean-lag model leaves out the weights' scatter about the lag | `test_recursive.py` |
| A28 | **Doppler basis, two forms**: N = 4 096, K = 8, P = 2, a tone at 0.3 bins on lag 2, one full-stream block; the canceller's residual against the projection on `delay_doppler_basis(start=0, stop=N, doppler_bin_hz=f_s/N)`'s rows; weights against the column form, converted by `e^{−j2π p k/n_block}` | `≤ 1e-12 max\|s\|`; weights `≤ 1e-12` | 1.965e-14; 1.926e-15 | one projection, two bases | `test_cancellation.py` |
| A29 | **On a bin center**: a noiseless unit echo at exactly 1 bin, full fit | delay-only keeps ≥ 0.9; P = 1 leaves ≤ 1e-20 | 0.98385; 2.5249e-32 | the Dirichlet null the delay basis cannot fill | `test_cancellation.py` |
| A30 | **Between bins**: the same at 0.2048 bins, P = 0, 1, 2, 4, against `1 − Σ D²(x − p)` | within 5 % | 0.12634, 0.046714, 0.028718, 0.016497 against 0.13059, 0.047803, 0.028986, 0.016174 | one 4 096-sample code's cross terms, about 1/√N | `test_cancellation.py` |
| A31 | **Training identity**: one CPI equals `ls_cancel`'s weights; three CPIs equal least squares on the stacked rows (N = 8 192, K = 16) | `≤ 1e-12` relative | 3.522e-16; 3.152e-15 | the same normal equations | `test_cancellation.py` |
| A32 | **Apply identity**: `apply_cancellation` against `s − parallel_hammerstein_basis(x, K) @ w` | `≤ 1e-12 max\|s\|` | 5.073e-16 | one product, two forms | `test_cancellation.py` |
| A33 | **Refusals and dispatch**: §3.2's refusals, each with its message; `cancel` with `"training"`, `"rls"`, `"lattice"` equals the direct call bit for bit; `continuous_phase = false` leaves 005 P1, P2, P3 and F1–F3's streams bit for bit | raises; exact | — | one code path | `test_cancellation.py`, `test_recursive.py` |
| A34 | **W1 baseline fails**: the full-CPI and the batched (51 200) refits leave the small aircraft's cell at round-off on scans 0–2 | small-aircraft SINR ≤ −100 dB, before `fill_notch` | −246.8 to −254.1 dB; −245.2 to −252.5 dB | a projection empties its own zero-Doppler row below lag K | `test_cancellation.py` (slow) |
| A35 | **W1 training weights keep it**: depth and SINR loss per scan; the small aircraft detected every scan, never on the uncancelled map | 40.94 ± 0.05 dB; 0.0 ± 0.3 dB; 1 and 0 | 40.9321 to 40.9452 dB; −0.046 to −0.055 dB; SINR 25.822 to 27.257 dB, 13.4 dB over CA-CFAR's 12.375 dB factor (CFAR itself not prototyped) | §3.3 | W1 `[verify]` |
| A36 | **W2 drift model**: measured depth against §3.7's model at every scan | ± 0.05 dB | −0.0117, −0.0029, −0.0040, −0.0014, +0.0025, −0.0009 dB at 0, 30, 60, 90, 120, 150 s; a full-size rerun −0.0117 to +0.0051 dB | §3.3 | W2 `[verify]` `cancellation_depth_model_tolerance_db` |
| A37 | **W2 the small aircraft kept, then lost**: detected at 0 and 30 s, not at 150 s | as stated | SINR 25.762, 19.260 dB; 2.733 dB; between, 13.700, 12.085 and 12.655 dB at 60, 90 and 120 s (9.095 dB at 119 s): within ±3.3 dB of the factor, not checked | CA-CFAR's 12.375 dB factor with at least 6.9 dB above and 9.6 dB below; CFAR itself not prototyped | W2 `[verify]` |
| A38 | **W2 the refit holds depth and loses the small aircraft** (slow): full-CPI refit at 0, 30, 60 s | depth within 0.05 dB of 41.88; small aircraft ≤ −100 dB | 41.8758, 41.8780, 41.8782 dB; −252.6, −260.2, −244.4 dB | the trade the variant exists to show | `test_cancellation.py` |
| A39 | **R1 baseline fails** (slow): the one-block (full-CPI) fit on 005 P2 scan 0, its residual over samples 0-59 999, the segment A42 measures | ≥ 15 dB over the noise; over the whole CPI the aircraft is missed (A14) | 25.1442 dB on samples 0-59 999 (rerun); 21.1829 dB over the whole CPI (A14: 21.183 to 21.205, 0 of 5) | 005 A11 | `test_recursive.py` |
| A40 | **R1 the transient fails** (slow): λ = 0.999626, no warm-up; cold (δ = 0.01) and started from four P2 training scans' weights with `P(−1) = (1 − λ) diag(1, λ, …, λ^{K−1}) / P̄_x` (δ = 1/(1 − λ)) | residual over the first 15 000 samples ≥ 10 dB over the noise, both | 20.1398 and 15.5666 dB (first 4 096: 25.7446, 20.9120 dB); a rerun 20.1397, 15.5554 | D72: why the rewind, and why not a warm start | `test_recursive.py` |
| A41 | **Doppler extension, 005 P2** (slow, scan 0): full-CPI fits at P = 0, 1, 2 all ≥ 10 dB over the noise; batched (51 200) at P = 1 within 0.1 dB of §3.7's product-form model and below P = 0 by ≥ 0.8 dB | as stated | 21.18, 16.88, 14.76 dB; 0.7818 against 0.7831 dB, 1.07 dB below 1.849 | the tail of §3.7, measured | `test_cancellation.py` |
| A42 | **R1 RLS tracks** (slow): λ = 0.999626, δ = 0.01, `n_warmup_samples = 15 000`, rewound; residual over the noise of the output pass on samples 15 000-59 999 against the lag model's 0.2292 dB; and the transient the rewind leaves | within [−0.05, +0.1] dB of the model; ≥ 20 dB below A39 on samples 0-59 999; first 4 096 samples ≤ 2 dB | the rewound rerun: 0.2176 dB (−0.0116 from the model); 0.2407 dB on 0-59 999, 24.90 dB below A39's 25.1442; first 4 096 0.5436 dB, first 15 000 0.3092 dB. This spec's cold run on 15 000-59 999: 0.2140 dB | the model's own gap (A27, +0.8 to +4.2 % of the excess, here under 0.01 dB) and 45 000 samples' scatter; the transient bound sits well above 0.54 dB and far below the cold start's 25.74 | `test_recursive.py` |
| A43 | **The first line pair** (slow, scan 0, lag 16): batched 51 200 at P = 0 leaves the ±1/T_B line ≥ 30 dB over a noise cell; at P = 1 that cell is at round-off | as stated | 50.69 and 50.52 dB; −236.7 and −239.5 dB | A23's line measure | `test_cancellation.py` |
| A44 | **The comparison the extension loses** (slow): batched 25 600 at P = 0 leaves less residual than 51 200 at P = 1, with its strongest off-echo line within 1 dB | as stated | 0.5153 against 0.7818 dB; 44.68 against 44.64 dB; solve cost 92.16 against 1 244.16 multiplies a sample | D74's docstring sentence, kept in the suite | `test_cancellation.py` |
| A45 | **Toeplitz limit** (Monte Carlo): §3.4's echoes, stated there in full (K = 16; unit-power complex Gaussian code; noise 1e-4; lags 0-7, `h = (a + jb)/√2`, a the first 8 and b the next 8 normals of `default_rng(20261118)`, ΣCNR 84 553); 200 trials from the same generator | `c = excess / ((K/N)² ΣCNR)` for `wiener_smi` in [0.10, 0.18] at N = 64 and 1 024 (excess about 530 to 950 and 2.1 to 3.7); `ls_cancel`'s excess ≤ 0 at both | c = 0.127 and 0.137 (excess 671.83 ± 56.81 and 2.8226 ± 0.3385); `ls_cancel` −0.2572, −0.0146 (a second, independent run reproduces them to the digit) | about three of c's half-widths (0.011, 0.016) either side; the bound is on c because the excess itself depends on where the echoes sit (§3.4: c from 0.06 to 0.73 over four sets) | `test_cancellation.py` |
| A46 | **P stays a covariance** (slow): over A42's 60 000-sample output pass (started cold, δ = 0.01), the largest Hermitian error of P relative to its norm just before each symmetrisation, and its smallest eigenvalue at the end | Hermitian error ≤ 1e-8; smallest eigenvalue > 0 | 6.626e-11; 2.286e-4 (largest 6.112e-4) (rerun) | symmetrisation every 4 096 samples (§3.7) keeps the round-off drift three decades under the bound | `test_recursive.py` |

---

## References

.. [1] J. J. Shynk, "Frequency-domain and multirate adaptive filtering," *IEEE Signal Process.
       Mag.*, vol. 9, no. 1, pp. 14-37, Jan. 1992, doi:10.1109/79.109205. Seen: pp. 17-24,
       eqs. (6)-(35), Fig. 5, Tables I and II.
.. [2] B. Farhang-Boroujeny, *Adaptive Filters: Theory and Applications*, 2nd ed., Wiley, 2013,
       ch. 8 (§8.3 The FBLMS Algorithm, §8.3.3 Step-Normalization, §8.3.5 FBLMS Misadjustment
       Equations, §8.4 The Partitioned FBLMS Algorithm, App. 8B) and ch. 14 (§14.3, §14.4,
       §14.7). Seen in the publisher's table of contents only.
.. [3] T. Pető and R. Seller, Budapest University of Technology and Economics, 2017,
       https://radarlab.hvt.bme.hu/publ/peto/2017/TDFiltPassRad_Peto_Seller_V1.pdf. Seen in
       extracted text: eqs. (7), (8), (11), (17), §3.2 (the shift is "i Doppler bin", and the
       basic form "uses the whole CPI"; "unreasonably high" Doppler depths cancel the target).
.. [4] F. Colone and P. Lombardo, *Proc. IEEE Radar Conf.*, Verona, 2006, pp. 393-399. Record
       only, through [3] §3.2.
.. [5] F. Colone, D. W. O'Hagan, P. Lombardo and C. J. Baker, *IEEE Trans. Aerosp. Electron.
       Syst.*, vol. 45, no. 2, pp. 698-722, 2009. Record only, through Viberg et al.,
       arXiv:2601.20817, §III.
.. [6] F. Colone, C. Palmarini, T. Martelli and E. Tilli, *IEEE Trans. Aerosp. Electron.
       Syst.*, vol. 52, no. 3, pp. 1309-1326, 2016. The repo's `clutter.py` reference [5].
.. [7] T. Pető and R. Seller, ch. 6 in *Topics in Radar Signal Processing*, IntechOpen, 2018
       (book; the chapter's page is dated 20 December 2017), doi:10.5772/intechopen.71289. Seen:
       §5.2 eqs. (30)-(31), §5.5, §5.8 eqs. (43)-(45), §5.9 eq. (46).
.. [8] S. Haykin, *Adaptive Filter Theory*, 5th ed., Pearson, 2014. Chapter titles seen on the
       publisher's page (ch. 9, 10, 16); no section or equation is cited.
