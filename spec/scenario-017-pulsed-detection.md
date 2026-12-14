# Scenario 017 — Pulsed detection: calibration targets, Swerling Pd, eclipsing, a range gate past the PRI, N-D CFAR

## Read this first

Scenario 001's pulsed radar, S2, meets only steady targets of stated cross-section, and its receiver
hears echoes even while it transmits. This scenario puts a metal sphere and a corner reflector,
whose cross-section, fluctuation and timing have closed forms, on S2. They test a cross-section
formula, a fluctuating target's detection probability (Pd), and **eclipsing**: an echo cut short
because it returns while the radar transmits. On one data set, each run compares a **baseline**, a
textbook shortcut expected to miss by a stated amount, with the **current** method built here
(A labels are §6's acceptance criteria, D labels §4's decisions):
- **P1, a sphere of radius 8.5 mm**, near the first dip of its exact (Mie) series: the measured
  signal-to-noise ratio (SNR) is 0.0076 dB below the Mie prediction (A7: within 0.15 dB), which the
  large-sphere πa² and small-sphere (Rayleigh) laws exceed by 5.45 and 24.67 dB (A6: ≥ 3 dB).
- **P2, a corner reflector** whose cross-section is drawn afresh each scan (Swerling case 1), at
  19.23 dB mean SNR, is detected in 855 of 1000 scans. Its predicted Pd, 0.8495, lies inside the
  measured 99.9 % interval and a steady target's, 1.000, outside it (A8).
- **P3, the same reflector, 80 % eclipsed**: with the receiver **blanked** (zeroed) as it transmits,
  a cell-averaging CFAR, its threshold set from neighbouring cells for a design false-alarm rate,
  runs at 5.547 × that rate (A12: ≥ 3 ×). Masking cells over half eclipsed and **equalising** the
  rest (scaled to unit-mean noise) gives 1.476 × (A13: within 2 ×; unblanked, 1.380 ×).
- **Build order** (§5), one PR, after 009's, which creates `marcum_q`, `probability_of_detection`
  and `required_snr_linear` in `swerling.py`: Pd approximations; `rcs.py`; `cfar_detect_nd` (pooling
  a cube's neighbouring beams lifts Pd at 12 dB from 0.488 to 0.754, A16); `signal.py`'s blanking,
  eclipsing and range gate past the pulse repetition interval (PRI); the `pulsed_detection` stage.
- **Edges:** §4.2 lists this spec's refusals; masked cells are never tested, nor a Pd claimed (D79).

## 1. Status, dependencies and sources

**Specified, not implemented.** It depends on scenario 001 (S2, its chain and its CA-CFAR) and the
Phase 5 clarity pass, both built; on `propagation/free_space.py` from the package moves of
`spec/architecture-002-packages.md`; and on spec 009's `swerling.py` (D78). It is order 5 in
architecture-002 §4, after refactor PRs 5–7 and 009: Phase 6's first scenario PR. Data-002 and 018,
which also edit `detection.py`, `signal.py` and `pipeline.py`, follow it (§4.7).

### 1.1 Upstream inspiration

Pd and Pfa are the probabilities of detection and of false alarm. A CA-CFAR (cell-averaging constant
false-alarm rate, [guide page 5](../docs/user-guide/05-detection.md)) sets each cell's threshold at
α times the mean of its M reference cells. A Swerling case says how a cross-section fluctuates: 0
steady; 1 and 3 drawn afresh each scan (exponential and χ²₄/4 power); 2 and 4 the same per pulse. ka
is a sphere's circumference over the wavelength; the Mie series sums its exact scattering. A
trihedral is a corner reflector of three perpendicular faces; its boresight, the symmetry axis, is
where its return peaks. Straddle loss is the SNR lost when a target falls between range samples.

| Upstream | What it is | What radar-forge takes | Licence | Role |
| :--- | :--- | :--- | :--- | :--- |
| Balanis (1989) [1], through COMSOL's PEC-sphere model page [2] | The exact monostatic RCS of a perfectly conducting sphere (Balanis eq. 11-247, as COMSOL cites it); COMSOL's first resonance σ/(πa²) = 3.6549540474068576 at a/λ = 9/55 = 0.16363636363636364 (displayed as 0.16364) | `rcs.sphere_rcs_m2` as the Mie series; COMSOL's number as a test oracle | Balanis: book, record only (not opened); COMSOL: proprietary, published numbers only | **Current** |
| Rayleigh limit 9πa²(ka)⁴; optical limit πa² | The sphere's small- and large-sphere asymptotes | Test oracles at ka = 0.1 and 100, and P1's baselines | closed forms | **Baseline** |
| Knott, Shaeffer and Tuley [3] (via Wikipedia "Radar cross-section", p. 231 as attributed there) | Flat plate σ = 4πA²/λ² at normal incidence | `rcs.flat_plate_rcs_m2`; corner reflectors as 4πA_eff²/λ², the textbook maxima, which a ray trace of A_eff reproduces (§3.5) | book not opened; the plate formula seen in the article, the corner forms in search snippets only | **Current** (maxima only) |
| Swerling (1960) [4]; Marcum (1960) [5] | Fluctuating-target detection; the Marcum Q function | `swerling.py`, cases 0-4 as `swerling_rcs_m2` numbers them; `marcum_q` on SciPy's `ncx2.sf` | papers, record only (not opened) | **Current** |
| `sdr` 0.0.30 (mhostetter/sdr) [6] | `p_d`, `min_snr`, `albersheim`, `shnidman`, with published examples: Pd 0.541 at 3 dB, Pfa 0.1; 13.18 dB and 5.27 dB for Pd 0.9, Pfa 1e-6, N = 1 and 10 | The examples as test oracles; the Shnidman coefficients from its source, `_approximation.py` (opened in the method check; not printed on its page) | MIT; names and numbers only, no code copied | Cross-check |
| Albersheim (1981) [7]; Shnidman (2002) [8] | Closed-form approximations of the required SNR | `albersheim_snr_db` (formula as printed on the sdr page), restricted to 0.3 ≤ Pd ≤ 0.9; `shnidman_snr_db` | papers not opened; Shnidman's abstract only | **Baseline** against the exact root |
| MATLAB Phased Array and Radar Toolboxes [9] | `albersheim(Pd,Pfa,N)`, `shnidman(Pd,Pfa,N,Sw)` ("0, alternatively 5"), `rocsnr`, `eclipsingfactor`, `radarTransceiver` `RangeLimits`, `phased.CFARDetector2D` (pages treated independently, no wrap) | Vocabulary and argument-order traps; page-wise 3-D CFAR as §4.5's baseline | proprietary; names only | Baseline (CFAR) |
| Finn and Johnson (1968) [10]; Richards (2014) [11] §6.5 | CA-CFAR and its threshold factor α = M(Pfa^(−1/M) − 1) | The existing `detection.py` engine, made public in N dimensions | papers and book cited by the repo | **Current** (existing) |
| radarsimpy `cfar_ca_2d`, `cfar_os_2d` [12] | 2-D CFAR with per-axis guard and training cells; OS wraps | Structure only: per-axis counts | GPL-3.0, as the root README's related-work table lists it (radarsimx/radarsimpy): never copied | Cross-check of vocabulary |

## 2. Overview & Geometry

The radar is scenario 001's S2, unchanged except where a variant says so: monostatic at the Duke
Receiver (36.00250 °N, 78.94100 °W, 60 m), an LFM pulse of `chirp_duration_s` 10 µs and
`bandwidth_hz` 2 MHz, `prf_hz` 25 kHz, `sample_rate_hz` 2.5 MHz, 256 pulses, 1 kW, 30 dBi
transmit and receive, 3 dB noise figure, and `[detection]` CA-CFAR along range with `pfa` 1e-5,
`n_train` 16 and `n_guard` 4 cells a side. The pulse repetition interval (PRI, 40 µs) is 100
samples and the pulse 25 of them: a duty cycle of 0.25, so 48 of the 100 cells are partly eclipsed
and one wholly, which is why the scenario uses S2.

Every target is fixed (`position_enu_m`, zero velocity, so Doppler bin 128, the map's zero) and
due north at the antenna's height, on an exact range sample so no straddle loss enters a budget;
D80's grid rule makes an exact-sample echo fill exactly its 25 samples, starting on its own
sample. Ranges are bistatic unless called slant. The map's **range period**, the bistatic range
its axis covers before it wraps, is c·PRI = 11 991.698 m. A target's **fold** is the number of
whole range periods before it, and its **folded sample** s is its range sample mod 100, where it
lands on a one-PRI map. P2, at sample 750, has fold 7 and folded sample 50.

A monostatic radar cannot receive while it transmits. An echo that arrives during a transmission is
**eclipsed**, and its **eclipsed fraction** f is the share of its 25 samples that do; with
**blanking** on, those receive samples are zeroed. A **cell** of the compressed map is named by the
s its echo starts on. That echo, samples s to s + 24, has f = (25 − s)/25 at s = 0-24 (cell 0
eclipsed whole), f = 0 in the **clear** cells 25-75, and f = (s − 75)/25 at 76-99, where its tail
meets the next pulse (P3: s = 5, f = 0.8). The clear cells' mean noise power is the **clear floor**.

```
   Duke Receiver (S2, monostatic)                                      north ->
   [TX/RX]--------+---------------------------------------------------------------------+
                  | P1 sphere a = 8.5 mm        slant  2 997.925 m  (sample  50, fold 0)
                  | P3 trihedral, eclipsed      slant 42 270.737 m  (sample 705, fold 7, f = 0.8)
                  | P2 trihedral a = 0.15 m     slant 44 968.869 m  (sample 750, fold 7)
   one PRI, 100 samples: |<- 25 blanked (pulse out) ->|<------------- 75 received ------------->|
   cells:  0 eclipsed whole | 1-24 partly eclipsed | 25-75 clear (f = 0) | 76-99 partly eclipsed
```

### 2.1 Variants

| Id | Slug | Target | Range gate | Baseline (expected to fail) | Current method |
| :--- | :--- | :--- | :--- | :--- | :--- |
| P1 | `sphere` | PEC sphere, a = 8.5 mm (ka 1.7458; why, under the table), Swerling 0 | whole PRI, blanked | πa² (+5.45 dB) and 9πa²(ka)⁴ (+24.67 dB) as the cross-section | `sphere_rcs_m2` (Mie): measured SNR within 0.15 dB (A7) |
| P2 | `trihedral` | triangular trihedral, edge 0.15 m, Swerling 1 with its boresight maximum as the mean | past the PRI, the **extended gate**: samples 725-799 (86 939.813 m on) | Swerling 0 Pd (1.000); the one-PRI gate's range, 7 range periods short | Swerling 1 Pd 0.8495 inside the measured interval; true range on the map |
| P3 | `blind-zone` | the same trihedral, Swerling 0, at sample 705 (f = 0.8) | whole PRI, blanked | unblanked synthesis, detecting it in 400 of 400 scans at 20.30 dB though the blanked cell holds 13.31 dB; plain CA on the blanked map (5.547 × design Pfa) | blanking, `eclipse_mask` at 3.0103 dB, equalised CA (1.476 × design, beside the unblanked chain's 1.380 ×) |

**Why 8.5 mm; how SNR is measured.** ka = 1.7458 is near the first Mie minimum (1.74327), where both
limits overestimate σ. SNR is linear signal power over noise: the mean peak over the clear floor,
less the 1 the noise adds; not over the whole map's floor, which blanking lowers (§3.3).

### 2.2 The chain

```
  config/scenario_017_pulsed_{sphere,trihedral,blind_zone}.toml
          |  [[target]] position_enu_m, [target.rcs] kind, swerling_case
          |  [[burst]] range_gate_start_m, n_gate_samples (past the PRI allowed), blanking
          v
  rcs.py                    sphere_rcs_m2 | trihedral_rcs_m2 | ...             NEW (D77)
  propagation/free_space.py swerling_rcs_m2 per scan, received_power_w          UNCHANGED
          v
  signal.py  pulsed_baseband(range_gate_start_m=, n_gate_samples=, blanking=)  WIDENED (D79, D80)
             eclipsing_loss_linear, eclipse_mask                               NEW (D79)
          |   cube (256, n_gate_samples)
          v
  migration.pulse_compress -> dsp.doppler_fft                                 UNCHANGED
          v
  pipeline._detect: power x eclipsing_loss_linear on kept cells,
                    cfar_detect_nd(valid=~eclipse_mask)                        WIDENED (D79, D81)
  detection.py      cfar_detect_nd; cfar_detect, cfar_detect_2d thin calls     WIDENED (D81)
          v
  swerling.py  probability_of_detection(..., cfar_n_train=)            009's PR (D78)
          v
  verify/pulsed_detection.py  stage "pulsed_detection" -> pulsed.csv, eclipsing.png  NEW (D82)
```

## 3. Parameter Matrix

### 3.1 Radar (`[site.tx]`, `[[burst]]`, `[receiver]`, `[detection]`)

| Parameter | TOML key | Value | Source |
| :--- | :--- | :--- | :--- |
| Site, waveform, power, gains, noise figure | as scenario 001 S2 | §2 | `config/scenario_001_pulsed_medium_prf.toml` |
| Blanking of transmit samples | `[[burst]] blanking` | `true` in every 017 config; default `false` | D79: built configs unchanged |
| Range gate | `[[burst]] range_gate_start_m`, `n_gate_samples` | P2: 86 939.813 m (sample 725), 75 samples; P1, P3: absent (whole PRI) | D80 |
| Eclipse threshold | `[detection] eclipse_threshold_db` | 3.0103 (10 log₁₀ 2: half the pulse eclipsed) | D79 |
| Scans | `[scans] start_time_s`, `duration_s`, `scan_period_s` | 0, 1.0 s a scan; P1 200 s, P2 1000 s, P3 400 s | §6 trial counts |
| Seed | `[scenario] seed` | 20261118; RCS draws and noise streams as D82 lists | D82 |

### 3.2 Targets (`[[target]]`)

| Variant | `position_enu_m` | Cross-section | `swerling_case` |
| :--- | :--- | :--- | :--- |
| P1 | (0, 2997.92458, 0) | `[target.rcs] kind = "sphere"`, `radius_m = 0.0085` | 0 |
| P2 | (0, 44968.8687, 0) | `kind = "trihedral"`, `edge_m = 0.15`, `face = "triangular"` | 1 |
| P3 | (0, 42270.736578, 0) | as P2 | 0 |

`[target.rcs]` replaces `rcs_dbsm` for a calibration target, never both; `swerling_case` also
applies to a plain `rcs_dbsm` target, whose m² is then the mean. Refusals: the list in §4.2.

### 3.3 Derived budgets

All from a prototype of the chain, quoted verbatim. **SNR** is the repo's integrated figure,
P_r/(kT₀F f_s) × 25 samples × 256 pulses, on an exact sample; the clear floor is §2's. A
**false-alarm ratio** is the false alarms counted over those the design Pfa predicts. Brackets are
99.9 % Wilson score intervals (the binomial confidence interval); seeds are in D82.

| Quantity | Value | What it means |
| :--- | ---: | :--- |
| Wavelength λ | 0.0305911 m | c / 9.8 GHz |
| Range sample, bistatic, c/f_s | 119.9170 m | one map cell |
| Range period c·PRI | 11 991.698 m | slant R_ua = 5995.849 m, the textbook's one-sided limit |
| Shortest clear range c·T_p | 2997.925 m (slant 1498.962 m) | a nearer echo overlaps its own pulse |
| Noise per sample kT₀F f_s | 1.9972e-14 W | |
| Processing gain 25 × 256 | 38.062 dB | pulse compression times coherent Doppler integration |
| CA-CFAR threshold factor α, M = 32 reference cells, Pfa 1e-5 | 13.8564 (11.417 dB) | the threshold is α times the reference cells' mean |
| CFAR loss at Pd 0.9 | 0.8132 (case 0), 0.8042 (1), 0.8061 dB (3) | the extra SNR the CA-CFAR needs over a detector that knows the noise |
| **P1** ka | 1.7458 | the first Mie minimum is at ka 1.74327 |
| P1 σ: Mie; optical πa²; Rayleigh 9πa²(ka)⁴ | **6.471923e-05 m² (−41.890 dBsm)**; −36.440; −17.218 dBsm | the baselines are 5.450 and 24.672 dB high: both overestimate |
| P1 predicted SNR: Mie; optical; Rayleigh | **20.8307 dB**; 26.2802 dB; 45.5028 dB | |
| P1 measured SNR, 200 scans | **20.8231 dB**; detected 200 of 200 | mean peak over the clear floor, less 1: −0.0076 dB from Mie, three standard errors being 0.1209 dB |
| P1 measured SNR over the whole map's mean floor | 22.08 dB | 1.26 dB high: blanking leaves the mean floor at 0.7502 of the clear floor (−1.248 dB; 1 − duty = 0.75), so A7 uses the clear floor |
| **P2** σ_max = 4π(a²/√3)²/λ² | **2.266023 m² (3.553 dBsm)** | the boresight maximum; the edge is 4.9 λ |
| P2 mean SNR | **19.229 dB** | |
| P2 predicted Pd, CA, M = 32, Pfa 1e-5 | **0.849507** (case 1), 1.000000 (0), 0.951566 (3) | at one mean SNR, the case moves Pd by 0.15 |
| P2 detections in 1000 scans: Swerling 1 drawn; Swerling 0 drawn | 855 (0.8550, [0.8146, 0.8878]); 1000 ([0.9893, 1.0000]) | case 1's prediction lies inside the Swerling 1 interval, case 0's outside it (A8) |
| P2 extended gate's map against the one-PRI gate's (samples 25-99) | max \|difference\| 0.0 | identical: the extension relabels range |
| P2 range read: extended gate; one-PRI gate | 89 937.737 m; 5995.849 m | the true range; 7 range periods (83 941.888 m) short |
| P2 noiseless peak over the ideal P_r(25·256)², extended gate | 0.9999999999999997, at gate index 25 | the whole pulse, nothing lost |
| **P3** eclipsed fraction f at sample 705 | 0.80 | 20 of the echo's 25 samples arrive while a pulse is sent |
| P3 loss: peak power (1 − f)²; SNR (1 − f) | −13.979 dB; **−6.990 dB** | the SNR loses less because the noise falls too |
| P3 SNR, unblanked; in the eclipsed cell | 20.304 dB; 13.315 dB | |
| P3 blanked peak over the ideal, against (1 − f)², every folded sample 0-99 of folds 0, 1, 7, 13 | max \|error\| 6.7e-16 | through `pulsed_baseband` with the grid rule |
| The same without the grid rule, on main's kernel, R_b = s·(c/f_s) | 34, 27, 28 and 28 folded samples start one sample late at folds 0, 1, 7 and 13; at folds 1 and 7 folded sample 0 loses its row-0 echo | sample 705 among them; how the range rounds decides which (D80) |
| P3 peak over the ideal, with the rule: cell 5 unblanked; cell 5 blanked; cell 6 blanked | 1.000000; **0.040000** = (1 − 0.8)²; 0.036867 | the blanked peak stays in cell 5 |
| P3 blanked noise per cell over (1 − f)·kT₀F f_s·25·256, 200 maps | max \|ratio − 1\| 0.0116 over the 99 cells with f < 1; map mean 0.7496 | blanking takes (1 − f) of the noise |
| P3 cells masked at 3.0103 dB (f > ½) | 25 of 100: cells 0-12 and 88-99 | equal to the duty cycle |
| P3 detections in 400 scans: unblanked, plain CA; blanked, plain CA | 400 ([0.9736, 1.0000]); 31 (0.0775, [0.0438, 0.1334]) | the unblanked model detects a cell that holds 6.99 dB more than the blanked one |
| P3 detections in masked cells, masked and equalised | 0 | |
| P3 false-alarm ratio, 300 noise maps: unblanked; blanked, plain CA; masked and equalised | 1.380 (106); **5.547** (426); **1.476** (85 over the 75 kept cells) | 76.8 expected (57.6 over the kept cells) |
| **Cube** (§4.5), 2-D page-wise; 3-D: reference cells M; α | 16, 16.8564 (12.268 dB); 66, 12.5781 (10.996 dB) | more reference cells, a lower threshold |
| Cube Pd at 12 dB, closed form, 2-D; 3-D | **0.488051; 0.753787** | |
| Cube Pd at 12 dB, 20 000 cubes, 2-D; 3-D | 0.4921 [0.4805, 0.5037]; 0.7560 [0.7459, 0.7659]; difference 0.2639 | 1.15 and 0.73 standard errors above the closed forms |
| Cube SNR for Pd 0.9, 2-D; 3-D | 14.2224 dB; 12.9193 dB | the 3-D footprint (its reference cells, §3.5) saves 1.303 dB |
| Cube false-alarm ratio, 400 noise cubes, 2-D; 3-D | 1.053 (69); 0.916 (60) | 65.5 expected |
| False-alarm ratio of a 2× oversampled fan (32 beams from 16 elements), 3-D, beam guard 0, 200 cubes of 32 × 32 × 32 | 0.244 (16 in 6 553 600 cells) | adjacent beams correlate, \|ρ\|² 0.4066 |

### 3.4 Unit-test oracles (from the prototype)

| Function | Inputs | Value |
| :--- | :--- | :--- |
| `marcum_q` | (2, 3); (3, 2); (0, 3); order 2 at (2, 3) | 0.214362088163; 0.886720754402; exp(−4.5) = 0.011108996538; 0.352697896050 |
| `probability_of_detection` | 3 dB, Pfa 0.1, N = 1, case 0 | 0.541421484556 (sdr page: 0.541) |
| same | 13 dB, Pfa 1e-6, N = 1, cases 0-4 | 0.874440728, 0.517177561, 0.517177561, 0.608964584, 0.608964584; case 1 equals Pfa^(1/(1+SNR)) = 0.517177561113 |
| `required_snr_linear` (dB shown) | Pd 0.9, Pfa 1e-6, N = 1, cases 0-4 | 13.1835, 21.1436, 21.1436, 17.2960, 17.2960 (sdr page: 13.18) |
| same | N = 10, cases 0-4 | 5.2675, 13.4996, 6.2918, 9.6013, 5.8062 (sdr page: 5.27) |
| `albersheim_snr_db` | Pd 0.9, Pfa 1e-6, N = 1 and 10 | 13.1145 and 4.9904 (exact 13.1835, 5.2675) |
| same, error against the exact square-law root (so including the linear-against-square-law difference) | grid Pd {0.3, 0.5, 0.7, 0.9}, Pfa {1e-7, 1e-6, 1e-5, 1e-4, 1e-3}, N {1, 2, 8, 32, 100, 1000, 8096} | ≤ 0.3305 dB; outside the box, at Pd 0.1, Pfa 1e-3, N = 1: −4.0806 dB |
| `shnidman_snr_db` | Pd 0.9, Pfa 1e-6, N = 1, cases 0-4 | 13.1217, 21.3461, 21.3461, 17.2339, 17.2339 |
| same, worst error on the grid Pd {0.1, 0.5, 0.9, 0.99}, Pfa {1e-9, 1e-6, 1e-3}, N {1, 3, 10, 30} | cases 0-4 | +0.2998 (Pd 0.1, Pfa 1e-3, N 3), −1.0448 and −1.0448 (Pd 0.1, Pfa 1e-3, N 1), +0.6019 (Pd 0.1, Pfa 1e-9, N 30), +0.4009 dB (Pd 0.1, Pfa 1e-9, N 3). At the case 3 and 4 points the exact root's Pd, averaged over 10⁶ RCS draws, is 0.10008 ± 0.00067 and 0.10017 ± 0.00047: the root is right, the approximation off |
| `probability_of_detection(..., cfar_n_train=16)`, Pfa 1e-6, case 0 | 13.183, 16, 18 dB | 0.726384, 0.997212, 0.999999 (spec 009 §3.3, the same three) |
| `sphere_rcs_m2` / πa² | a/λ = 9/55 (COMSOL's parameter expression; its page displays 0.16364) | 3.6549540474069 (COMSOL 3.6549540474068576; 4.4e-16 relative). At the displayed 0.16364 the series gives 3.6549539577: a trap |
| same | ka = 0.1; ka = 100 | −0.185 % from 9(ka)⁴; −0.097 % from 1 |
| same | its first minimum | at ka 1.74327, where σ/(πa²) = 0.285039 |
| term count x + 4.05x^(1/3) + 2, + 10 | ka = 1, 10, 100 | agrees with 40 extra terms within 1e-14 (rounding); without the 10-term margin, 4.3e-9 at ka = 100 |
| `flat_plate_rcs_m2` | 1 m² at 1 GHz | 139.8197 m² (the article's 139.62 uses c = 3e8: a 0.14 % trap) |
| `trihedral_rcs_m2` | edge 0.3 m, λ 0.03 m, triangular; square | 37.699 m²; 339.292 m² |
| `trihedral_rcs_m2`, `dihedral_rcs_m2` | 0.15 m at 9.8 GHz: triangular, square; 0.15 × 0.15 m | 2.266023, 20.394211; 13.596140 m² |

### 3.5 Mathematical contracts

Scenario 001's conventions hold (bistatic range, Doppler −Ṙ/λ, `received_power_w`); this adds:

| Contract | Statement |
| :--- | :--- |
| PEC sphere | σ/(πa²) = x⁻² \|Σₙ (−1)ⁿ (2n+1)(ψₙ′(x)/ξₙ′(x) − ψₙ(x)/ξₙ(x))\|², ψₙ = x jₙ(x), ξₙ = x hₙ⁽¹⁾(x), x = ka, summed to n = ⌈x + 4.05x^(1/3) + 2⌉ + 10. The coefficients are left unnamed: sources differ on which is aₙ, and the order inside the modulus does not change σ. The m → ∞ limit of the Mie coefficients, reproducing COMSOL's value of Balanis eq. 11-247 [1], [2]. The time convention flips only the sign of the sum's imaginary part; σ is the same |
| Plate | σ = 4πA²/λ², normal incidence [3] |
| Corner reflectors | Boresight maximum σ = 4πA_eff²/λ², A_eff the three-bounce (two for the dihedral) aperture: triangular trihedral a²/√3, square trihedral √3 a², dihedral √2 ab. That is σ = 4πa⁴/(3λ²), 12πa⁴/λ² and 8πa²b²/λ², the textbook forms (Knott [3]; Doerry [13]; *unverified*, seen in search snippets only), which a geometric-optics ray trace reproduces (A_eff 0.57663a², 1.73046a², 1.41500ab at 1500² rays: within 0.13 %, so σ ∝ A_eff² within 0.25 %, at −0.25 %, −0.18 % and +0.11 %). Valid for edges of several wavelengths; a maximum, never a pattern |
| Marcum Q | Q_m(a, b) = P(χ'²(2m, a²) > b²) = `scipy.stats.ncx2.sf(b**2, 2*m, a**2)`; **a is the signal side** [5]. Q₁(2, 3) = 0.2144 but Q₁(3, 2) = 0.8867 |
| Square-law Pd | Threshold V_t = `gammainccinv(N, Pfa)` on the sum of N unit-mean noise powers. Case 0: `ncx2.sf(2V_t, 2N, 2N·SNR)`; 2: `gammaincc(N, V_t/(1+SNR))`; 1 and 3: case 0 averaged over one χ²₂/2 or χ²₄/4 draw held over the N pulses; 4: over a Gamma(2N, ½) sum [4]. SNR per pulse, linear |
| CA-CFAR Pd | One cell, M = 2·`cfar_n_train` exponential reference cells, α = M(Pfa^(−1/M) − 1) [11] §6.5: case 1 `(1 + α/(M(1+SNR)))^(−M)`; cases 0 and 3 averaged over the Gamma(M, 1/M) noise estimate |
| Required SNR | The root of Pd(SNR) = pd by Brent on SNR in dB over [−45, 70] dB |
| Albersheim | SNR_dB = −5 log₁₀N + (6.2 + 4.54/√(N+0.44)) log₁₀(A + 0.12AB + 1.7B), A = ln(0.62/Pfa), B = ln(Pd/(1−Pd)) [7] as printed by sdr [6], for a linear detector per sdr; raises outside 0.3 ≤ Pd ≤ 0.9, 1e-7 ≤ Pfa ≤ 1e-3, 1 ≤ N ≤ 8096 |
| Shnidman | η = √(−0.8 ln(4Pfa(1−Pfa))) + sign(Pd−½)√(−0.8 ln(4Pd(1−Pd))); SNR₀ = η(η + 2√(N/2 + α − ¼))/N; α = 0 for N ≤ 40, else ¼; K = ∞, 1, N, 2, 2N for cases 0-4; C₁ = (((17.7006Pd − 18.4496)Pd + 14.5339)Pd − 3.525)/K, C₂ = (exp(27.31Pd − 25.14) + (Pd − 0.8)(0.7 ln(1e-5/Pfa) + (2N − 20)/80))/K, C = C₁ for Pd ≤ 0.872 else C₁ + C₂; SNR_dB = 10 log₁₀ SNR₀ + C. This is Shnidman's equation [8] as sdr's `_approximation.py` [6] implements it (opened in the method check: the coefficients are identical); [8] was not opened, MATLAB's `shnidman` page [9] cites Richards' *Fundamentals* (its 2005 first edition) for it, and neither sdr's documentation page nor MATLAB's prints the coefficients or α. The N ≤ 40 boundary (α = 0 at N = 40) is sdr's and, its source notes, MATLAB's, so sdr's published values reproduce; the same note puts N = 40 on the α = ¼ side in the original paper. At N = 40, Pd 0.9, Pfa 1e-6, case 0 this gives 1.1831 dB per pulse, 0.012 dB under the exact root's 1.1954 dB, where the paper's side gives 1.2018 dB, 0.006 dB over. A4's measured bounds are the contract |
| Coherent map | A pulsed map integrates the burst coherently, so its Pd is the N = 1 law at the integrated SNR P_r/(kT₀F f_s)·n_chirp·n_pulses, for cases 0, 1 and 3 drawn once per scan (`swerling_rcs_m2(mean, case, (n_scans,))`) |
| Eclipsed fraction | f(R_b) = \|[τ, τ+T_p) ∩ ⋃ₖ [kT, kT+T_p)\| / T_p, τ = R_b/c: the share of the echo that arrives while a pulse is being sent. With blanking, the compressed cell keeps (1 − f) of the pulse: peak amplitude × (1 − f), noise power × (1 − f) |
| Grid rule | With tol = 10⁻⁹ of a sample (`signal._WHOLE_SAMPLE`, signal.py's tolerance for "within this of a whole sample") over f_s, `signal._pulse_echoes` folds the delay as `mod(delay + tol, PRI) − tol` and `_pulse_at` keeps `−tol ≤ elapsed < T_p − tol`. An exact-sample delay then fills exactly `n_samples_per_chirp` samples from its own sample. D80 gives the failure it fixes and why it moves no built number (A18) |
| Eclipsing loss | `eclipsing_loss_linear` = 1/(1 − f) ≥ 1 (∞ at f = 1; 5, or 6.99 dB, at P3's f = 0.8), the SNR loss of the matched cell: it divides the SNR, and its square divides the peak power. It is never passed as `received_power_w(loss_linear=)`, which would predict a received power P_r(1 − f) that no cell shows |
| Eclipse mask | `eclipse_mask` is true where 10 log₁₀ L > `threshold_db`; the default 10 log₁₀ 2 = 3.0103 dB is f > ½, half the pulse eclipsed (the definition MATLAB's high-PRF example matches, to about 100 m) |
| Equalisation | Background normalisation by the known noise profile, which restores the homogeneous noise a CA-CFAR assumes ([10], [11]; *unverified*, neither opened for this): before the CFAR, each kept cell's power is multiplied by its `eclipsing_loss_linear`, so its noise is exponential with unit mean again; masked cells are set to zero and are neither tested nor reference (`valid`). Its use for blanking is this repo's own; it supports no Pd claim inside the blind zone (D79) |
| Range gate past the PRI | Row m records samples [mT + t₀, mT + t₀ + n/f_s) of the receiver's stream; t₀ + n/f_s may exceed T. In steady state the samples after T are the next row's, so the map equals the one-PRI gate's at t₀ mod T; only the range axis, `delay_bin_centres_m(n, f_s, *, range_gate_start_m)`, differs. `range_period_m` stays c·T |
| N-D CFAR footprint | The reference cells around the cell under test (the ring `detection._reference_masks` builds): the training box ∏(2(gᵢ+tᵢ)+1) less the guard box ∏(2gᵢ+1) over the axes `axes` names, with per-axis wrap, clipped and recalibrated at edges (`_threshold_factor_per_cell`); M = `cfar_reference_cell_count`: 41 − 9 = 32 for 001's range footprint; for §4.5's cube 5 × 5 − 3 × 3 = 25 − 9 = 16 (2-D) and 3 × 5 × 5 − 1 × 3 × 3 = 75 − 9 = 66 (3-D) |

### 3.6 Public names

| Module | Names |
| :--- | :--- |
| `rcs.py` (new) | `sphere_rcs_m2(radius_m, wavelength_m)`, `flat_plate_rcs_m2(area_m2, wavelength_m)`, `dihedral_rcs_m2(a_m, b_m, wavelength_m)`, `trihedral_rcs_m2(edge_m, wavelength_m, *, face="triangular")` |
| `swerling.py` (009's PR creates the first three; this PR adds the approximations) | `marcum_q(a, b, *, order=1)`, `probability_of_detection(snr_linear, *, pfa, n_pulses=1, swerling=0, cfar_n_train=None)`, `required_snr_linear(*, pd, pfa, n_pulses=1, swerling=0, cfar_n_train=None)`, `albersheim_snr_db(*, pd, pfa, n_pulses=1)`, `shnidman_snr_db(*, pd, pfa, n_pulses=1, swerling=0)` |
| `detection.py` (widened) | `cfar_detect_nd(power_w, pfa, *, n_train, n_guard, axes, wrap_axes=(), variant="ca", rank=None, valid=None)` |
| `signal.py` (widened) | `pulsed_baseband(..., blanking=False)` with the gate past the PRI; `eclipsing_loss_linear(bistatic_range_m, pulse_duration_s, pri_s)`, `eclipse_mask(bistatic_range_m, pulse_duration_s, pri_s, *, threshold_db=10 log₁₀ 2)` (3.0103 dB, computed, not a literal); `RangeGate.n_samples(radar)` unchanged |

### 3.7 Output files (additions to `spec/data-001-formats.md`, a minor version)

| File | Content |
| :--- | :--- |
| `pulsed.csv` | One row per target per scan: `scan`, `time_s`, `target`, `swerling_case`, `rcs_m2` (this scan's draw), `rcs_model` (`sphere`, `trihedral`, ...), `predicted_snr_db`, `predicted_pd`, `eclipsed_fraction`, `eclipsing_loss_db`, `masked` (0/1), `peak_power_w`, `clear_floor_w`, `detected` (0/1), `range_index`, `bistatic_range_m` (as read on this map's axis; halved and renamed by `figures.display_axes` as in every CSV) |
| `eclipsing.png` | Scan 0: eclipsing loss in dB over one range period, the threshold line, masked cells shaded, the targets marked; for P2 the gate's extent on a second axis in true range |

The core stages write data-001's files unchanged; `truth.csv` lists the calibration targets.

## 4. Core Decisions

### 4.1 D77 — `rcs.py`: one Mie series for the sphere, boresight maxima, no cylinder

**One function for every sphere size.** `sphere_rcs_m2` sums the Mie series at any ka, in place
of separate Rayleigh, resonance and optical formulas. The limits are 5.45 and 24.67 dB wrong at
P1's ka, and the series reproduces both where they hold (0.185 % from Rayleigh at ka = 0.1,
0.097 % from optical at ka = 100), so the limits become test oracles, not functions.

**The term count's margin is what the test pins.** The series stops at ⌈x + 4.05x^(1/3) + 2⌉ + 10
terms; without the +10 it is 4.3e-9 short at ka = 100. That count is the branch of Wiscombe's
piecewise rule [14] for 8 < x < 4200, applied at every x as Bohren and Huffman's BHMIE [15] does
(*unverified*: neither opened). The docstring cites both, and the convergence test for the +10.

**Corner reflectors and the plate return boresight maxima, not patterns**, since no pattern
equation was seen. The docstrings say "maximum", cite §3.5's closed forms with the ray trace as
their check, and limit them to edges of several wavelengths, the geometric-optics regime (P2's: 4.9 λ).

**No cylinder.** Knott ch. 6 was not opened, and the formulas of MATLAB's `rcscylinder` models
(Crispin-Maffett, Knott) were not seen: a cylinder written from memory is a number nobody can check.

### 4.2 D78 — `swerling.py`: conventions the argument list carries

Each item is a convention a caller can get wrong:

- `marcum_q(a, b, *, order=1)`: **a is the signal side.** Swapping the two gives a plausible,
  wrong Pd (Q₁(2, 3) = 0.2144 against Q₁(3, 2) = 0.8867).
- Cases 0-4 exactly as `swerling_rcs_m2` numbers them. `swerling=5` raises with a message naming
  0 ("Swerling 5 is case 0 here"), where MATLAB says "0 (alternatively 5)" and sdr accepts 5.
- `pfa`, `n_pulses` and `swerling` are keyword-only, because MATLAB and sdr take Pd before Pfa
  positionally and a copied call would swap them silently.
- **What the `pulsed_detection` stage passes for its own detector.** `n_pulses = 1` with the integrated SNR,
  since `n_pulses` is square-law non-coherent integration at a per-pulse SNR and the coherent map
  is the N = 1 law (§3.5). `swerling` is the target's `swerling_case`, 0, 1 or 3 (2 and 4 are
  refused, below). `cfar_n_train` = `[detection] n_train` gives the CA-CFAR Pd of one cell over
  M = 2 × `n_train` = 32 reference cells, as `cfar_probability_of_false_alarm` counts them, in 009's
  `probability_of_detection(snr_linear, *, pfa, n_pulses=1, swerling=0, cfar_n_train=None)` (§3.6).
  Its default `None`, the ideal detector, is 0.81 dB optimistic at Pd 0.9 (§3.3).
- `required_snr_linear` is the exact root. `albersheim_snr_db` raises outside the box A4 measures
  (§3.5), in place of the published box from Pd 0.1: at Pd 0.1, Pfa 1e-3, N = 1 it is 4.08 dB off
  the exact square-law root. That is its own error: at N = 1 linear and square-law detection coincide.
  sdr's < 0.2 dB is for a linear detector; A4's 0.3305 dB is against the square-law root, so it
  includes the difference between the two detectors, and the docstring says so.
- `shnidman_snr_db` is Shnidman's equation with sdr's and MATLAB's N ≤ 40 (the paper's < 40, §3.5).

Every refusal in this spec, with its reason:
- `[target.rcs]` with `rcs_dbsm` on one target, at load: one replaces the other (§3.2).
- `swerling_case` 2 or 4, at load: every chain in the repo integrates a burst coherently (§4.6).
- `swerling=5`, naming case 0: one numbering, `swerling_rcs_m2`'s (above).
- `cfar_n_train` with `n_pulses > 1`: §3.5's CA-CFAR Pd is a one-pulse law.
- `albersheim_snr_db` outside §3.5's box, which A4 measures: the published box reaches 4.08 dB (above).
- A `[detection] variant` other than `"ca"` with a Pd key set, at load by the `pulsed_detection`
  stage, since `cfar_n_train` covers CA-CFAR only and would predict a CA Pd for an OS or GO CFAR.

009's PR builds §3.6's exact three to this contract, with A1–A3, closing CLAUDE.md's "No function
yet: Pd"; 013 calls them for its Swerling-0 rows (007's Kelly and AMF Pd stay test oracles).

### 4.3 D79 — blanking, eclipsing loss and the mask

**Blanking is opt-in.** `[[burst]] blanking = true` zeroes each transmit window's samples after
noise is added, in `pulsed_baseband` and the `rd` stage's noise-only maps alike. The default
`false` keeps every built config's `[verify]` numbers, which blanking moves (S2's floor by −1.248 dB).

**For the user guide.** **The loss is the SNR's, not the received power's** (§3.5), because
blanking removes noise along with signal: the peak power falls by (1 − f)² (P3's cell 5 holds
0.040000) and the noise by (1 − f) (A11). The stage quotes both; the CSV carries the SNR loss.

**Eclipsed cells are masked, kept cells equalised** (§3.5's Equalisation; `valid`, D81).
`eclipse_mask` marks cells with f > ½ (`[detection] eclipse_threshold_db` = 3.0103); a kept cell
has f ≤ ½, so its loss is ≤ 2. No infinity reaches `detection._checked_power_w`, which refuses it,
or `ndimage.correlate`, which would spread it to every neighbour. The plain CA this replaces
compares cells that no longer share a noise level, and runs at 5.547 × design (§3.3).

**For the user guide.** **The threshold is a reporting convention, not physics.** In an experiment
that masked only the f = 1 cell, an equalised cell at f = 0.8 still held 13.3 dB and was detected in
81.5 % of 400 scans ([0.7431, 0.8703]), below the 0.8928 the closed form gives for the 31 reference
cells it keeps (under the 3.0103 dB mask it keeps 16). The near-zone cells share samples, so their
noise is correlated. Hence the mask, and no Pd claim inside the blind zone.

### 4.4 D80 — the range gate may run past the PRI; `range_period_m` stays c·PRI

**First, the grid rule** (§3.5). Today `signal._pulse_echoes` folds with `np.mod(delay, PRI)` and
`_pulse_at` keeps `0 ≤ elapsed < T_p`. An exact-sample delay lands an ulp either side, and how the
range rounds decides which echoes start a sample late: with R_b formed as s·(c/f_s), 34, 27, 28 and
28 of the 100 folded samples at folds 0, 1, 7 and 13 (as (s·c)/f_s, multiplying first, 21, 12, 14 and 16). Sample 705
formed so is one: its echo fills samples 6-30, its unblanked cell 5 holds (24/25)² = 0.9216 of the
ideal, and its blanked map peaks in cell 6 at 0.0511 against cell 5's 0.0400. P3's config position
rounds the other way on main (samples 5-29): an ulp decides. Also, a delay an ulp below a PRI
multiple folds to PRI, so row 0 loses its echo (folded sample 0 at folds 1 and 7). One tolerance,
§3.5's tol, fixes both. No sample value changes, only membership within 10⁻⁹ of a sample, and every
built pulsed config's delays lie ≥ 1.9e-5 samples from the grid (A18), so no built number moves.

The tolerance beats the two narrower fixes. Snapping the start alone leaves the far edge at
T_p ± an ulp (the unpatched sweep keeps 24 to 26 samples); the elapsed-time tolerance alone leaves
the PRI wrap (folded sample 0 still missing from row 0 at folds 1 and 7).

**The gate may run past the PRI.** `pulsed_baseband` drops its "within one PRI" check: the gate's
first sample, `first`, and `first + n_samples` may each exceed `n_samples_per_pri` (a gate at the
target's true range). The samples past T are the receiver's next-row samples, so an extended gate is
cut from a whole-PRI synthesis of `n_pulses + K` rows, K = ⌈(first + n_samples)/n_samples_per_pri⌉
(P2: ⌈(725 + 75)/100⌉ = 8, so 256 + 8 = 264 rows): row m of the gate is samples `[m·N + first, m·N +
first + n)` of that stream, N samples a PRI, with blanking applied to the stream. The last row holds
no gate sample (`n_pulses + K − 1` suffice) but stays: `thermal_noise` draws every real part before
every imaginary part, so the row count sets every row's noise, and P2's 855 of 1000 belongs to the
264-row stream. Each sample keeps the slow-time phase of the row it falls in (stop-and-hop at that
pulse); every 017 target is stationary, so no number here exercises that rule.

**For the user guide.** **What the extended gate does not do.** In steady state its map equals the
one-PRI map at t₀ mod T (max |difference| 0.0, noiseless): it relabels range for a known fold and
sees nothing a one-PRI gate misses, since nothing in a steady pulse train reaches past the PRI that
the next row does not already hold. P2's target beyond R_ua reads at its true range (89 937.737 m)
on the extended gate and 7 range periods short on the one-PRI gate. It earns more only with
pulse-to-pulse diversity or a burst's first rows (not steady state); neither is built (§4.6).

**The range period and the wrap stay as they are.** `range_period_m` and the `rd` stage's period
stay c·PRI, and `pipeline._detect` keeps wrapping range on every map, as scenario 004's gated
configs rely on. P2's target sits at gate index 25, so its CFAR footprint (±20 cells) spans indices
5-45 of 0-74 and never wraps. Elsewhere the wrap joins gate index 74 (folded 99) to index 0 (folded
25): folded 88-99 are masked and zeroed and folded 76-87 equalised to unit-mean noise, so a wrapped
footprint meets only valid unit-mean cells. Making `wrap = gate.is_whole_pri(radar)` would change
scenario 004's maps and belongs to its own PR.

An extended gate is compressed row by row, as is any gate short of the whole PRI (`pulse_compress`'s
gated path). The geometry stage's `truth_in_map_fraction` reads the gate's extent
`[start, start + n·bin)` in place of `[0, period)`. A gate whose end is not the next pulse's start
also truncates the echoes of its last pulse length (spec 009's "partly compressed last pulse
length"), which equalisation does not cover; P2's gate ends at the next pulse's start, sample 800.

### 4.5 D81 — `cfar_detect_nd`: the private engine made public, with a validity mask

**The choice.** `cfar_detect_nd` (§3.6) exposes `_threshold_every_cell`, widened by `valid` and
otherwise unchanged, with §3.5's N-D footprint. `cfar_detect` and `cfar_detect_2d` become one-line
calls, bit-identical to today's (A14). `valid` (bool, broadcast against `power_w`) marks the cells
that are tested and used as reference; the engine's in-map count becomes the count of valid cells in
the footprint, which reduces to today's when `valid` is `None`.

**What it beat.** MATLAB's page-wise 3-D CFAR treats each beam as a separate 2-D problem with no
wrap. The comparison is a cube (16, 32, 32) of unit-power complex white noise, one value per
(beam, Doppler, range) cell, which is what 16 orthogonal DFT beams of white element noise give. The
target is √SNR·e^{jφ}, φ uniform, added to cell (8, 16, 16) at 12 dB. Page-wise 2-D, `n_train (1,
1)` and `n_guard (1, 1)`, has M = 16; adding the neighbouring beams, `n_train (1, 1, 1)` and
`n_guard (0, 1, 1)`, gives M = 66 with the same ±2-cell reach in range and Doppler. Doppler wraps;
beams and range clip. Pd rises from 0.488 to 0.754 (closed form; 0.4921 and 0.7560 over 20 000
cubes, 1.15 and 0.73 standard errors above; 2000 cubes from another seed drew 3.1 and 1.7 low).

**Why at unit level, not as a chain variant.** The chain's compressed range cells are correlated
(f_s/B = 1.25 samples a resolution cell): the unblanked map already runs 1.38 × its design rate with
001's footprint (`n_train` 16, `n_guard` 4), and a ±1-cell footprint would feel it far more. That
calibration belongs to whoever builds a beam cube on the chain (006 and 013 have the array).

The docstring states two traps. Beams must be orthogonal for the footprint's α to hold: a 2×
oversampled fan correlates adjacent beams (|ρ|² = 0.4066), the 3-D Pfa falls to 0.244 × design
with beam guard 0 (A17), and the target leaks into its neighbours' reference cells. And "M
reference cells" in a source is `cfar_reference_cell_count`, which for one axis is 2·`n_train`.

### 4.6 D82 — scene, draws and Monte Carlo policy

**Fixed targets on exact samples** at the zero-Doppler bin, in place of moving ones, whose straddle
loss would turn every budget into an average over cell positions. P2 is a Swerling 1 trihedral whose
mean is its boresight maximum: a teaching device for the case, not a measured statistic. Case 1, one
exponential draw a scan at a fixed mean, is at Pd ≈ 0.85 the chain's case furthest from steady
(§3.3: 0.8495, case 0's 1.000, case 3's 0.9516). A real corner is steady (case 0), or near case 3
when its alignment jitters (*unverified*), and a jittered reflector's mean lies below its maximum.

**Draws.** Swerling draws come from `swerling_rcs_m2(mean, case, (n_scans,), rng=...)`, once per
scan, before synthesis, from their own generator rather than the noise stream, so adding a
fluctuating target moves no other draw. Every seed is a `numpy.random.default_rng` of a list,
`seed` = 20261118: the stage draws RCS from `[seed, 20, target]`, P3's paired synthesis from
`[seed, 21, scan]` and other noise from today's streams; P3's 300 noise maps use `[seed, 9]` and
`[seed, 10]` (which maps each feeds is assigned in the implementing PR), and the unit tests A11,
A15, A16 and A17 use `[seed, 11]`, `[seed, 15]`, `[seed, 16]` and `[seed, 17]`.

**Monte Carlo.** Every Monte Carlo criterion states its trials and a 99.9 % Wilson interval, is
judged on the whole run and is marked slow. An interval, not a fixed tolerance on the rate, because
it follows the trial count; 99.9 %, not 95 %, so a correct method fails one seed in 1000, not one
in 20. The fast suite runs three scans of each config, not the minutes-long full runs: cubes of
256 × 100 samples (P2's extended gate: 264 rows, D80), the `rd` stage's noise-only maps the larger
cost, as in scenario 001. It records and prints but checks only the deterministic keys (A6, A9, A10).

Deliberately not built:

| Not built | Why |
| :--- | :--- |
| Cylinder RCS | D77: Knott ch. 6 not opened |
| Swerling 2 and 4 on the pulsed chain | Pulse-to-pulse fluctuation decorrelates a coherent burst; the map is not the detector `probability_of_detection(n_pulses=N, swerling=2)` describes, and synthesis would need per-pulse amplitudes. The functions cover cases 2 and 4 at unit level |
| A Pd claim inside the blind zone | D79: the equalised near-zone CFAR runs below its closed form |
| Pulse-to-pulse diversity, fill pulses, bursts not in steady state | D80: what would let a gate past the PRI see more; a later spec |
| MATLAB `eclipsingfactor` parity | Its formula is not on its page; this scenario states its own |
| A beam-cube chain variant | D81 |

### 4.7 Workstream boundary

This scenario claims:

```
config/scenario_017_pulsed_{sphere,trihedral,blind_zone}.toml   (with [verify])
spec/scenario-017-pulsed-detection.md (deleted by the implementing PR)
src/radar_forge/rcs.py                               (new)
src/radar_forge/swerling.py                          (albersheim_snr_db, shnidman_snr_db; 009 creates it)
src/radar_forge/detection.py                         (cfar_detect_nd, valid; thin 1-D and 2-D)
src/radar_forge/signal.py                            (gate past the PRI, blanking, eclipsing)
src/radar_forge/pipeline.py                          (_detect: mask and equalisation when blanking)
src/radar_forge/settings/, scenario.py               ([target.rcs], swerling_case, blanking,
                                                      eclipse_threshold_db)
src/radar_forge/verify/pulsed_detection.py           (new stage), verify/chain.py (geometry
                                                      gate extent, rd noise maps blanked)
src/radar_forge/figures/                             (eclipsing figure)
CLAUDE.md                                            (maths rows)
tests/test_rcs.py (new), tests/test_swerling.py (A4), tests/test_detection.py, tests/test_signal.py
```

018 consumes `signal.py`'s kernels without editing the kernels, so 017's grid rule lands before it.

Consumed, never edited: `propagation/free_space.py` (`received_power_w`, `swerling_rcs_m2`),
`dsp.py`, `migration.pulse_compress`, `units.py`. Spec 018 owns `simulate.iq.inject_paths` and
`pipeline.inject_into_product`, and data-002 the `snr_cfar_linear` column, which may call
`probability_of_detection` (not specified here).

### 4.8 Implementer notes

1. **P3's pipelines per scan.** One synthesis from `[seed, 21, scan]` with `blanking = false`, and
   its blanked copy (the transmit samples zeroed; blanking follows the noise, so the copy equals a
   blanked synthesis from the same generator state). Two compressions and three CFAR passes:
   plain CA on the unblanked map (A12's baseline), plain CA on the blanked map, and the masked,
   equalised CA (A13). At 256 × 100 samples this is a few milliseconds a scan.
2. **A9 inside the stage.** The stage synthesises scan 0 once more with `rng=None` through the
   extended and the one-PRI gate and checks `gate_map_difference_max` on those noiseless maps; the
   noisy maps are never compared. `test_signal.py` checks the same identity.

## 5. Build Sequence

```
  1. swerling.py   albersheim_snr_db, shnidman_snr_db  (A4; the exact three and A1-A3 are 009's PR's)
  2. rcs.py        sphere_rcs_m2, flat_plate_rcs_m2, dihedral_rcs_m2, trihedral_rcs_m2   (A5)
  3. detection.py  cfar_detect_nd(valid=); 1-D and 2-D as thin calls                 (A14-A17)
  4. signal.py     eclipsing_loss_linear, eclipse_mask; pulsed_baseband(blanking=),
          |        gate past the PRI, the grid rule                             (A9-A11, A18)
  5. settings/, scenario.py, pipeline._detect, verify/chain.py
  6. verify/pulsed_detection.py, figures/; config/scenario_017_*.toml
  7. tests, then the [verify] tables (tests/test_scenarios.py)
```

| Step | Module | Lines after | Notes |
| :--- | :--- | ---: | :--- |
| 1 | `swerling.py` *(widen)* | ≈ 260 | ≈ 190 from 009's PR (three functions, the CA-CFAR branch; imports `detection.cfar_threshold_factor`), + ≈ 70 for the two approximations |
| 2 | `rcs.py` *(new)* | ≈ 170 | Four functions and the Mie helper |
| 3 | `detection.py` *(widen)* | ≈ 660 | 635 today (`wc -l` at `12c6fc8`, as architecture-002's size ledger); +40 for `cfar_detect_nd` and `valid` in `_threshold_every_cell`, −15 from the thin 2-D |
| 4 | `signal.py` *(widen)* | ≈ 830 | ≈ 835 before Phase 6 (764 today at `cc19d25`, plus spec 015's ≈ 71), less 70 that refactor PR 6 moves to `waveforms.py` before 017, plus 65 here (the grid rule is two lines): ≈ 830, past 800, where R10 fails, unless the relief architecture-002's size ledger names (015's LO phase noise to its own module) lands first; that ledger starts from 644 and gives ≈ 710 after 017, ≈ 780 after every later spec. Unsplit, ≈ 900 after 017. After 017, 018 adds 30 (019's lead-in), 008's second PR adds 40 |
| 5 | `settings/`, `scenario.py`, `pipeline.py`, `verify/chain.py` *(edit)* | +25, +30, +20, +15 | `settings/` is architecture-002's refactor PR 4, which lands within build order 1, before 017. `pipeline.py` is ≈ 599 before Phase 6 (536 today at `cc19d25`, plus specs 015, 013 and 009) and ≈ 459 after 017, since architecture-002's refactor PR 5 moves synthesis (≈ −160) to `simulate/iq.py` before it (its §3, §4 and size ledger); unsplit it would be ≈ 619 after 017 and ≈ 749 after 018 |
| 6 | `verify/pulsed_detection.py` *(new)*, `figures/` *(edit)* | ≈ 320, +45 | Registers `pulsed_detection` with §6's keys |
| 7 | tests | — | scenario 001 and 004 pass their `[verify]` tables unchanged throughout |

## 6. Acceptance Criteria

Monte Carlo items follow D82's policy; none loosens a tolerance to pass (`readability/test.md`,
"Writing a test"). A6, A8 (case 0), A12 and A16 (2-D) are baselines failing, A17 a trap failing
(D81); A7, A8 (case 1), A9, A13 and A16 (3-D) are current methods succeeding on the same data.

| # | Criterion | Bound | Measured | Why that tolerance | Where |
| :--- | :--- | :--- | :--- | :--- | :--- |
| A1 | Marcum Q order and values (§3.4); A1–A3 land with 009's PR | `rtol = 1e-10` | as §3.4 | SciPy's `ncx2.sf` | `test_swerling.py` |
| A2 | Pd and required SNR: §3.4 rows; case 1 against Pfa^(1/(1+SNR)); case 2 against `gammaincc`; sdr's 0.541, 13.18, 5.27 | `rtol = 1e-9` on closed forms; ±0.005 on sdr's printed digits | 0.517177561113 equal; 0.541421, 13.1835, 5.2675 | quadrature to 1e-12; sdr prints 3-4 digits | `test_swerling.py` |
| A3 | CA-CFAR Pd agrees with spec 009 §3.3 | `rtol = 1e-6` | 0.726384, 0.997212, 0.999999 | the same quantity in two specs | `test_swerling.py` |
| A4 | Approximations against the exact root, on §3.4's grids: Albersheim ≤ 0.34 dB in its box and raises outside it; Shnidman ≤ 1.05 dB (cases 1, 2), 0.61 (3), 0.41 (4), 0.31 (0) | as stated | 0.3305; 1.0448, 0.6019, 0.4009, 0.2998 | the measured worst plus 0.01 dB on the stated grid (another grid finds other maxima); Albersheim's includes the linear-against-square-law difference, since sdr's < 0.2 dB is for a linear detector; the Pd box is D78's | `test_swerling.py` |
| A5 | RCS oracles: COMSOL resonance at a/λ = 9/55; the two limits; term-count convergence; plate, trihedral, dihedral (§3.4) | `rtol = 1e-12` on COMSOL; ±0.2 % and ±0.1 % on the limits; 1e-12 between +10 and +40 terms; `rtol = 1e-12` on the closed forms | 4.4e-16 on COMSOL; the rest as §3.4 | the series reproduces COMSOL's analytic value to double precision at its exact parameter | `test_rcs.py` |
| A6 | **P1 baseline fails**: the optical and Rayleigh formulas predict the sphere's SNR ≥ 3 dB from Mie | `limit_snr_error_min_db = 3.0` | +5.4495 dB (optical), +24.672 dB (Rayleigh) | larger than CFAR loss and fade margin together | P1 `[verify]` |
| A7 | **P1 current succeeds**: measured SNR (mean peak over the clear floor, less 1, 200 scans) within 0.15 dB of the Mie prediction; detected every scan | `snr_error_max_db = 0.15`; `detection_fraction = 1.0` | −0.0076 dB; 200 of 200 | three standard errors of the mean, 0.1209 dB, rounded up | P1 `[verify]`, slow |
| A8 | **P2 baseline fails / current succeeds**: Swerling 1 drawn (why case 1: D82), 1000 scans; the case-1 CA-CFAR Pd (0.8495) lies inside the measured 99.9 % Wilson interval, and the case-0 Pd (1.0000) does not | `pd_confidence = 0.999`; `baseline_swerling = 0` | 0.8550, [0.8146, 0.8878] | binomial; 99.9 % keeps the seeded run stable | P2 `[verify]`, slow |
| A9 | **P2 gate past the PRI**: noiseless, the extended gate's map equals the one-PRI gate's at t₀ mod T; the target reads within one sample of its true range; truth is in the map | `gate_map_difference_max = 0.0` (noiseless, §4.8); `unfolded_range_error_max_m = 119.917`; `truth_in_map_fraction = [1.0, 1.0]` | 0.0; 0.0 m; 1.0. The one-PRI gate reads 83 941.888 m short (recorded, not checked) | an identity of the steady state; one sample | P2 `[verify]` and `test_signal.py` |
| A10 | **Eclipsing exact**: with the grid rule (A18), the noiseless blanked peak through `pulsed_baseband`, `pulse_compress` and `doppler_fft`, over P_r(25·256)², equals (1 − f)² at every folded sample 0-99 of folds 0, 1, 7 and 13; P3's cell 5 holds 0.040000; `eclipsing_loss_linear` = 1/(1 − f); `eclipse_mask` at 3.0103 dB marks cells 0-12 and 88-99 | `atol = 1e-12`; 25 of 100 exactly | 6.7e-16; 25 | float64 sums of 6400 unit terms | `test_signal.py`; P3 `eclipse_peak_error_max = 1e-12`, `blind_cell_fraction = [0.25, 0.25]` |
| A11 | Blanked noise per compressed cell is (1 − f) of the nominal kT₀F f_s·25·256 | within 3 % at every cell with f < 1, 200 maps | 1.16 % | 51 200 exponential cells per range cell: 0.44 % standard error, so 3 % is about 7 of them | `test_signal.py`, slow |
| A12 | **P3 baseline fails**: the unblanked synthesis detects the target at f = 0.8 in every one of 400 scans, at 20.30 dB, 6.99 dB above what the eclipsed cell holds; plain CA on the blanked map runs at ≥ 3 × design Pfa | `unblanked_detection_fraction_min = 0.99`; `raw_false_alarm_ratio_min = 3.0` | 400 of 400 (blanked plain CA: 31 of 400); 5.547 | the model is wrong by the loss; 3 is 1.5 times 001's `pfa_tolerance_factor` of 2.0 | P3 `[verify]`, slow |
| A13 | **P3 current succeeds**: the target's cell is masked and no detection falls in masked cells; masked and equalised CA keeps the chain's false-alarm rule | `blind_detection_fraction_max = 0.0`; `pfa_tolerance_factor = 2.0` | 0 detections; 1.476 (unblanked 1.380) | 001's existing rule | P3 `[verify]` (`rd` stage, widened to blank and mask its noise maps) |
| A14 | `cfar_detect_nd` with one or two axes is bit-identical to `cfar_detect`, `cfar_detect_2d` on random maps, every variant and wrap; `valid=None` equals all-true | exact equality | — | the 1-D and 2-D functions become calls of it | `test_detection.py` |
| A15 | **3-D footprint calibrated**: false-alarm counts on 400 noise cubes (16, 32, 32), Pfa 1e-5, 2-D and 3-D footprints of §4.5 | within the Poisson 99.9 % interval of 65.5 (41 to 94 counts) | 69 and 60 | Poisson | `test_detection.py`, slow |
| A16 | **Cube baseline fails / current succeeds**: at 12 dB, 20 000 cubes in batches of 250: 2-D page-wise and 3-D detection rates each contain their closed form (0.4881, 0.7538) in the 99.9 % Wilson interval, and the 3-D rate exceeds the 2-D by ≥ 0.2 | as stated | 0.4921 [0.4805, 0.5037]; 0.7560 [0.7459, 0.7659]; difference 0.2639 | binomial; the closed forms sit 1.15 and 0.73 standard errors below the measured rates. About 4 minutes in the prototype | `test_detection.py`, slow |
| A17 | **Oversampled fan trap**: a 2× oversampled 32-beam fan with beam guard 0 runs the 3-D footprint at ≤ 0.5 × design Pfa, 200 cubes of 32 × 32 × 32 | ≤ 0.5 | 0.244 (16 of 6 553 600) | correlated references; a docstring claim tested once | `test_detection.py`, slow |
| A18 | **Grid rule**: an exact-sample delay fills exactly `n_samples_per_chirp` samples, starting at its own sample, at every folded sample 0-99 of folds 0, 1, 7 and 13 (row 0 included); every built pulsed config's delays lie at least 1.9e-5 samples from the grid, so the rule moves no built `[verify]` number | exact counts; ≥ 10⁻⁶ samples | 0 late, 25 kept at each; 5.5e-3 (001 S2; 003's UKF pulsed variant, S2's radar and target), 7.1e-5, 9.8e-5, 1.9e-5 (004 k1-k3). Without the rule, R_b = s·(c/f_s): 34, 27, 28, 28 late; folded sample 0's row-0 echo lost at folds 1 and 7 | the budgets of P1-P3 rest on it | `test_signal.py` |

## References

Bibliographic detail is given only as far as it was seen during this task or in the repo; where
a source was not opened, the entry says so, and a construction or test of this spec stands for it.

.. [1] C. A. Balanis, *Advanced Engineering Electromagnetics*, Wiley, 1989, eq. 11-247, as cited by
       [2]; the book was not opened.
.. [2] COMSOL, RF Module model documentation `rcs_sphere` (version 5.6),
       https://doc.comsol.com/5.6/doc/com.comsol.help.models.rf.rcs_sphere/rcs_sphere.html: first
       resonance at a/λ given by the expression 0.16363636363636364 (9/55; displayed 0.16364),
       σ/(πa²) = 3.6549540474068576. Numbers only; proprietary.
.. [3] E. F. Knott, J. F. Shaeffer and M. T. Tuley, *Radar Cross Section*, 2nd ed., p. 231, as
       attributed by Wikipedia, "Radar cross-section"; the book was not opened.
.. [4] P. Swerling, "Probability of detection for fluctuating targets," *IRE Trans. Inf.
       Theory*, vol. IT-6, no. 2, pp. 269-308, 1960 (as cited in `propagation.py`; not opened).
.. [5] J. I. Marcum, 1960, the Q function's origin as named by MATLAB; not opened.
.. [6] mhostetter/sdr 0.0.30, https://github.com/mhostetter/sdr (MIT): documentation pages of
       `p_d`, `min_snr`, `albersheim`, `shnidman`. Names, the Albersheim formula and box as printed,
       example values; the Shnidman coefficients from its source's `_approximation.py` (opened).
.. [7] W. J. Albersheim, 1981, as named by [6] and [9]; not opened.
.. [8] D. A. Shnidman, "Determination of required SNR values," *IEEE Trans. Aerosp. Electron.
       Syst.* 38(3), 1059-1064, 2002, doi:10.1109/TAES.2002.1039422 (abstract only).
.. [9] The MathWorks, MATLAB documentation pages `albersheim`, `shnidman`, `rocsnr`,
       `eclipsingfactor`, `radarTransceiver`, `phased.CFARDetector2D`. Names only; proprietary.
.. [10] H. M. Finn and R. S. Johnson, "Adaptive detection mode with threshold control as a function
        of spatially sampled clutter-level estimates," *RCA Review*, vol. 29, pp. 414-464, 1968
        (as cited in `detection.py`; not opened).
.. [11] M. A. Richards, *Fundamentals of Radar Signal Processing*, 2nd ed., McGraw-Hill, 2014, §6.5
        (as cited in `detection.py`; not opened for this spec).
.. [12] RadarSimPy, https://github.com/radarsimx/radarsimpy (GPL-3.0, as the root README lists it),
        CFAR functions `cfar_ca_2d`, `cfar_os_2d`: structure and vocabulary only; never copied.
.. [13] A. W. Doerry, Sandia report SAND2008-0396, 2008: the corner-reflector maxima; not opened.
.. [14] W. J. Wiscombe, "Improved Mie scattering algorithms," *Appl. Opt.* 19, 1505, 1980; not opened.
.. [15] C. F. Bohren and D. R. Huffman, *Absorption and Scattering of Light by Small Particles*,
        Wiley, 1983, appendix A (BHMIE); not opened.
