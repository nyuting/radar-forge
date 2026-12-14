# 13. Many targets: multiple hypothesis tracking

## What this stage does

**The problem.** The GNN tracker of [page 6](06-tracking.md) gives each track one plot on every
scan and never looks back. When two aircraft cross, either plot fits either track, the choice
is nearly a coin toss, and a wrong choice stays in both tracks for good.

**The idea.** Do not choose yet. Keep each plausible choice as its own copy of the track, carry
every copy forward, and let the next scans show which copy the plots fit. That is multiple
hypothesis tracking (MHT), in `tracking/hypotheses.py`.

### One track is a tree

Track 1 starts on a plot at −60 m. On scan 2 two plots fall in its gate, at −13 m and +14 m.
MHT keeps three copies of the track: it took −13, it took +14, or it took neither (a miss).
On scan 3 each copy that is still kept is continued the same way.

```mermaid
flowchart LR
    a0["scan 1<br/>starts at -60"]
    a0 --> a1["scan 2<br/>took -13"]
    a0 --> a2["scan 2<br/>took +14"]
    a0 -.-> a3["scan 2<br/>miss (dropped<br/>on scan 3)"]
    a1 --> a4["scan 3<br/>took +81<br/>score 5.23"]
    a2 --> a5["scan 3<br/>took +81<br/>score 6.96"]
    a2 --> a6["scan 3<br/>miss<br/>score 0.46"]
    style a3 stroke-dasharray: 5 5
```

Four words name the parts of this picture:

- A **node** is one box: what the track took on one scan.
- A **branch** is one path from the first box to a last box: one possible history of the track.
  The picture has four, among them "−60, then +14, then +81" and "−60, then a miss"; each ends
  in a leaf or, dashed, in a box dropped because no copy kept on scan 3 continues it.
- A **leaf** is the last box of a kept branch: here the three scan-3 boxes. It holds what its
  history leads to: a Kalman state (where the track is now, if this history is the true one)
  and a **track score** (how much better one aircraft explains the history's plots than false
  plots do).
- A **tree** is the whole picture: one track, with every history that is still open.

Each scan adds one term to the score. A plot close to where the history predicted adds a
lot, a far one adds little, and a miss subtracts. −60, +14, +81 is nearly a straight line, so
+81 lands near where that history pointed, and it scores 6.96; after −60, −13 it lands far off,
and the bent history scores 5.23.

Only the leaves are stored. A leaf is one row of a `TrackBank`, as a track is on page 6.

### Two tracks must agree: a global hypothesis

Track 2 starts at +60 m and has a tree of its own, with the same two plots in its gate. Its
leaf "took +14" and track 1's leaf "took +14" cannot both be true: one plot comes from one
aircraft. So the trees cannot be read one at a time.

A **global hypothesis** picks at most one leaf from each tree of its cluster (below), so that
no plot is used twice; a tree may have none, as track 3 (started on scan 2 from a plot track 1
left) has none in the two below. Its score is the sum of its leaves' scores. On scan 2:

| Global hypothesis | Track 1's leaf | Track 2's leaf | Score |
| :-- | :-- | :-- | --: |
| not crossed yet | took −13 (2.93) | took +14 (2.93) | 5.86 |
| crossed | took +14 (2.68) | took −13 (2.69) | 5.37 |

"Took −13" scores 2.93 for track 1 and 2.69 for track 2 because each track predicts from its
own start, so the same plot lies at a different distance from each prediction.

MHT keeps the best few (`k_best`), reports the leaves of the best one, the *leader*, and keeps
the others in case the next scan favours them. Here it does: on scan 3 "crossed" leads 13.93
to 9.87, and the report moves to its leaves.

Trees that share no plot do not constrain each other. MHT decides them apart, in separate
**clusters**, so that six pairs of aircraft are six small problems and not one large one.

### One scan, in outline

```mermaid
flowchart TD
    scan(["a scan's plots"]) --> s1
    subgraph tracker1["Tracker, with page 6's filter"]
        s1["1 Predict and gate<br/>which plots could each leaf take?"]
    end
    subgraph mht["TrackOrientedMHT.hypothesise: no Kalman state is touched"]
        s2["2 Score the choices<br/>what would each hit, and each miss, add to a leaf's score?"]
        s3["3 Cluster<br/>which trees share a plot, and must be decided together?"]
        s4["4 Rank<br/>the k_best ways to give a cluster's plots to its leaves"]
        s5["5 Branch<br/>one new leaf for every choice a kept way uses"]
        s6["6 Add up the scores<br/>new leaf = old leaf's score + its hit or miss"]
        s7["7 Prune<br/>drop what has fallen behind"]
        s2 --> s3 --> s4 --> s5 --> s6 --> s7
    end
    subgraph tracker2["Tracker, with page 6's filter"]
        s8["8 Update and report<br/>Kalman-update the survivors;<br/>report the best hypothesis"]
    end
    s1 --> s2
    s7 --> s8
    s8 --> out(["tracks.csv, and the leaves the next scan starts from"])
```

Steps 4 and 7 are what make MHT affordable. Step 4 never lists every way to share out the
plots; Murty's method returns the best few in order. Step 7 deletes a leaf whose score has
fallen too far, cuts each cluster back to `k_best` hypotheses, and fixes any choice
`n_scan_depth` scans old to what the leader says it was (N-scan pruning).

A scan runs these steps on the trees it *covers*: those whose track the radar can see on it (a
staring radar covers every tree). Other trees wait unchanged. A scan with no plots still runs
them: each leaf of a covered tree has only one choice, a miss, so every score drops.

**Where to go from here.** [Try it](#try-it) runs this example for four scans, and
[the track score](#the-track-score-quantities-and-equations) gives the one equation it rests on.

## Try it

Two aircraft at different heights cross. A flies north at 18 m/s from 60 m south of the
crossing line, B south from 60 m north, and a radar reports each one's north position every
4 s, to 10 m, so the example tracks north alone. The truth is −60, +12, +84 and +156 m for A and
the mirror image for B: they cross just before scan 2. The plots are written by hand, each
within 3 m of the truth; the clutter density is one false plot per 5 km of the axis a scan.

`k_best = 3` and `n_scan_depth = 2` keep the output short (the defaults are 10 and 3). A track is
*tentative* until its score reaches `confirm_score`
([below](#the-track-score-quantities-and-equations)), then *confirmed*. `assignment="joint"`
lets every track's gate join clusters; the default, `"confirmed_first"`, lets only confirmed
tracks' gates join ([page 13b](13b-mht-in-the-code.md#things-that-look-like-bugs-and-arent)).

```python
import numpy as np

from radar_forge.tracking import Scan, Tracker
from radar_forge.tracking.filters import TaylorLinearisation
from radar_forge.tracking.hypotheses import TrackOrientedMHT
from radar_forge.tracking.initiation import DirectStateInitiator
from radar_forge.tracking.measurement import DirectStateMeasurement
from radar_forge.tracking.motion import ConstantVelocity

# The state is north position and its rate; a plot is a north position, sigma 10 m.
motion = ConstantVelocity("y", sigma_acceleration_mps2=0.5)
tracker = Tracker(
    {"north": DirectStateMeasurement(motion.state_layout, ("y_m",))},
    motion,
    TaylorLinearisation(),
    0.99,  # P_G
    TrackOrientedMHT(0.9, 0.99, k_best=3, n_scan_depth=2),  # P_D, P_G
    # The plot and its R replace the prior's position; a new rate is 0 +- 20 m/s.
    DirectStateInitiator(np.zeros(2), np.diag([1.0, 20.0**2])),
    assignment="joint",
)
# One scan every 4 s, its plots listed south to north.
scans_m = [[-60.0, 60.0], [-13.0, 14.0], [-86.0, 81.0], [-153.0, 158.0]]
taken = {-1: ""}  # node number -> what its branch took, scan by scan; -1 is "no parent"
for k, plots_m in enumerate(scans_m, start=1):
    z = np.reshape(plots_m, (-1, 1))
    clutter_density = np.full(len(z), 2e-4)  # false plots per metre a scan
    tracker.process(Scan(4.0 * k, z, [[10.0**2]], "north", clutter_density))
    trees = tracker.trees
    for leaf, plot in enumerate(trees.bank.measurement_index):
        took = f"{plots_m[plot]:+.0f}" if plot >= 0 else "miss"
        taken[trees.node[leaf]] = f"{taken[trees.ancestry[leaf, -1]]} {took}"
    hypotheses = trees.hypotheses
    held = hypotheses.leaves_by_hypothesis()
    for h in np.lexsort((-hypotheses.log_weight, hypotheses.cluster)):
        leaves = [
            f"track {trees.bank.track_id[leaf]}:{taken[trees.node[leaf]]} ({trees.score[leaf]:.2f})"
            for leaf in held[h]
        ]
        score, cluster = hypotheses.log_weight[h], hypotheses.cluster[h]
        print(f"scan {k}, cluster {cluster}: {score:5.2f} = " + " + ".join(leaves))
    tracks = tracker.bank.snapshots()
    reports = [f"track {t.track_id} {t.status.name.lower()} at {t.mean[0]:+.0f} m" for t in tracks]
    print(f"scan {k} reports: " + ", ".join(reports))
```

Each line is one kept hypothesis: its score, then each leaf it holds, written as its branch
(the plots its track took, in metres, or `miss`) with the leaf's track score in brackets. Scores
are printed to two places, so the printed leaf scores can sum to 0.01 off the hypothesis's.

```text
scan 1, cluster 0:  0.00 = track 1: -60 (0.00)
scan 1, cluster 1:  0.00 = track 2: +60 (0.00)
scan 1 reports: track 1 tentative at -60 m, track 2 tentative at +60 m
scan 2, cluster 0:  5.86 = track 1: -60 -13 (2.93) + track 2: +60 +14 (2.93)
scan 2, cluster 0:  5.37 = track 1: -60 +14 (2.68) + track 2: +60 -13 (2.69)
scan 2, cluster 0:  0.72 = track 1: -60 miss (-2.22) + track 2: +60 +14 (2.93) + track 3: -13 (0.00)
scan 2 reports: track 1 tentative at -14 m, track 2 tentative at +15 m
scan 3, cluster 0: 13.93 = track 1: -60 +14 +81 (6.96) + track 2: +60 -13 -86 (6.97)
scan 3, cluster 0:  9.87 = track 1: -60 -13 +81 (5.23) + track 2: +60 +14 -86 (4.64)
scan 3, cluster 0:  7.43 = track 1: -60 +14 miss (0.46) + track 2: +60 -13 -86 (6.97) + track 4: +81 (0.00)
scan 3 reports: track 1 tentative at +82 m, track 2 tentative at -85 m
scan 4, cluster 0: 11.44 = track 1: -60 +14 +81 +158 (11.44)
scan 4, cluster 0:  4.74 = track 1: -60 +14 +81 miss (4.74) + track 5: +158 (0.00)
scan 4, cluster 1: 11.47 = track 2: +60 -13 -86 -153 (11.47)
scan 4 reports: track 1 confirmed at +156 m, track 2 confirmed at -154 m
```

- **Scan 1.** Each plot starts a tree, in a cluster of its own, at 0: no evidence yet.
- **Scan 2.** A new track's rate is unknown, so each gate is wide and holds both plots, and the
  two trees join one cluster. New beside the opening's table: a third line, in which track 1
  missed and the plot it left starts track 3. The leader is the wrong one, and its leaves are
  reported: track 1 at −14 m, when aircraft A is at +12 m.
- **Scan 3.** The crossed hypothesis leads and the report moves to its leaves; the row reported
  on scan 2 is not rewritten. Track 3 has gone: none of the three best ways to continue scan 2
  starts from the third line, the only one that held it, so no hypothesis holds its leaf, or
  track 1's scan-2 miss, and both are dropped. Track 4 is the plot the new third line leaves
  over. Track 2's leaf +60, −13, −86 (6.97) sits in two lines, 13.93 and 7.43: hypotheses
  share leaves; they do not copy them.
- **Scan 4.** N-scan pruning, at depth 2, fixes both tracks' scan-2 choices to the leader's.
  It cuts the continuation of scan 3's 9.87 line, track 1: −60, −13, +81, +158 with track 2:
  +60, +14, −86, −153, whatever its score. Track 2 is left with one leaf, held by every
  hypothesis of its cluster: it is *settled*, with nothing left to decide, and moves to a
  cluster of its own. Track 1's cluster still holds a hit, or a miss with a new track 5. Both
  tracks pass `confirm_score` and are reported confirmed.

With `k_best = 1` and `n_scan_depth = 1` only each scan's leader survives: GNN, which would have
kept scan 2's wrong pairing (`tests/tracking/test_hypotheses.py` checks the two agree).

Scan 2's scores by hand, with page 6's Gaussian density $g$ and the hit and miss terms of
[the track score](#the-track-score-quantities-and-equations):

```python
import math

from radar_forge.tracking.association import chi_square_gate_threshold

p_d, p_g, clutter_density = 0.9, 0.99, 2e-4
# Track 1 was born at -60 m, sigma 10 m, with its rate 0 +- 20 m/s. Four seconds on, the
# variance of a plot about its prediction is S: position, rate, process noise, the plot's own.
intensity = 2 * 0.5**2 * 1.0  # q = 2 sigma_a^2 tau, page 6
variance_m2 = 10.0**2 + 4.0**2 * 20.0**2 + intensity * 4.0**3 / 3 + 10.0**2
gate_m = math.sqrt(chi_square_gate_threshold(p_g, 1) * variance_m2)
print(f"S = {variance_m2:.1f} m^2, sigma {math.sqrt(variance_m2):.1f} m, gate +-{gate_m:.0f} m")
for plot_m in (-13.0, 14.0):
    innovation_m = plot_m - -60.0
    log_g = -0.5 * (math.log(2 * math.pi * variance_m2) + innovation_m**2 / variance_m2)
    hit = math.log(p_d / clutter_density) + log_g
    print(f"track 1 takes {plot_m:+.0f}: g = {math.exp(log_g):.5f} per m, hit = {hit:.2f}")
print(f"track 1 misses: {math.log(1 - p_d * p_g):.2f}")
for scan, lead in ((2, 5.86 - 5.37), (3, 13.93 - 9.87)):
    print(f"scan {scan}: a lead of {lead:.2f} is {math.exp(lead):.2g} to 1")
```

```text
S = 6610.7 m^2, sigma 81.3 m, gate +-209 m
track 1 takes -13: g = 0.00415 per m, hit = 2.93
track 1 takes +14: g = 0.00324 per m, hit = 2.68
track 1 misses: -2.22
scan 2: a lead of 0.49 is 1.6 to 1
scan 3: a lead of 4.06 is 58 to 1
```

S is 6610.7 m², almost all of it the unknown rate carried over 4 s (4² × 20² = 6400 m²): a
plot spreads 81.3 m about the prediction. −13 lies 47 m from it and +14 lies 74 m, so −13 has
the larger g and hit; the ±209 m gate about −60 m holds both, so one cluster. A score
difference is a log of odds: the wrong pairing leads 1.6 to 1 on scan 2, the right 58 to 1 on 3.

## The track score: quantities and equations

Every decision MHT makes reads one number per leaf, its track score, which gains one term a
scan: confirming, deleting and choosing the leader all compare these sums.

The worked values are scenario 011's crossing variant
([`config/scenario_011_crossing.toml`](../../config/scenario_011_crossing.toml)), whose plots are
(range, azimuth), so its densities are per m rad. Its `[tracking]` table sets $P_D$ and $P_G$;
the last four rows are defaults. The block below the table prints the last column: 0.21683 is
the density the scenario gives its clutter discs, and 1.819 the largest likelihood its sensor
allows (a plot exactly where predicted, by a leaf with no uncertainty). $S$, $d^2$ and $m$ are
page 6's innovation covariance, NIS and measurement dimension. $\alpha_W$ is the chance of
confirming a track made of false plots and $\beta_W$ the chance of deleting a real target's
track (Wald's α and β, subscripted, like $\lambda_c$, to keep them apart from the notation).

| Quantity | Symbol | Equation | In the code | Scenario 011, crossing |
| :-- | :-- | :-- | :-- | --: |
| Detection probability | $P_D$ | the chance a target gives a plot on a scan | `detection_probability` | 0.9 |
| Gate probability | $P_G$ | the chance a real target's plot falls in its gate, $P_G = \Pr(d^2 \le \gamma)$, with $\gamma$ the chi-square threshold for dimension $m$; more on [page 6](06-tracking.md#quantities-and-equations) | `gate_probability` | 0.99 |
| Clutter density | $\lambda_c$ | false plots a scan per unit of measurement space, where the plot lies | `Scan.clutter_density` | 0.21683 per m rad in a clutter disc, $10^{-9}$ outside |
| Likelihood of a plot under a leaf | $g$ | the Gaussian density of the innovation, below | `Innovation.log_likelihood` | at most 1.819 per m rad |
| Hit term | — | $\ln(P_D\,g/\lambda_c)$ | `ScanTerms.hit` | at most 2.02 in a disc |
| Miss term | — | $\ln(1 - P_D P_G)$ | `ScanTerms.miss` | −2.216 |
| Track score | $L$ | 0 for a new tree, plus one term a scan | `TrackTrees.score`; its highest so far, `TrackTrees.peak` | — |
| Hypothesis score | $J$ | the sum of $L$ over the leaves it holds | `GlobalHypotheses.log_weight` | — |
| Break-even cost | — | $\ln\big(P_D/(1 - P_D P_G)\big)$ | `non_assignment_cost` | 2.111 |
| Confirm | — | $L \ge \ln\big((1-\beta_W)/\alpha_W\big)$ | `CONFIRM_SCORE`, `confirm_score` | 9.105 |
| Delete | — | $L < L_{\mathrm{peak}} + \ln\big(\beta_W/(1-\alpha_W)\big)$ | `DELETE_DROP`, `delete_drop` | 2.3025 below the peak |
| Hypotheses kept per cluster | — | — | `k_best` | 10 |
| N-scan depth | — | — | `n_scan_depth` | 3 |

$$g = \frac{\exp(-d^2/2)}{\sqrt{(2\pi)^m \det S}}, \qquad
L \leftarrow L + \ln\frac{P_D\, g}{\lambda_c} \quad \text{(hit)}, \qquad
L \leftarrow L + \ln(1 - P_D P_G) \quad \text{(miss)}$$

$g$ is how dense a real target's plots would be at this plot, if the leaf's prediction is
right. The track score is a log-likelihood ratio: the log of how much likelier the branch's
plots are if one target made them than if every one is a false plot. On a hit, $P_D\,g$ is the
density of a detected target's plot here and $\lambda_c$ that of a false plot here, so a close
plot in thin clutter adds a lot and a far plot in dense clutter can subtract. On a miss,
$1 - P_D P_G$ is the chance that a real target gives no plot in its gate: below one, so a miss
always subtracts. The terms are logs, so a branch's score is a sum, and so is a hypothesis's.
A plot no track takes adds nothing; it is either a false plot or a new tree, which starts at 0.

The clutter density is taken where each plot lies because it differs from place to place (the
table's last column, inside and outside a disc), so each plot carries its own in
`Scan.clutter_density`.

A hit beats a miss only when it adds more, that is when the pair's cost $-\ln(g/\lambda_c)$ is
under the break-even cost $\ln\big(P_D/(1 - P_D P_G)\big)$. A cost and a score differ:

| | Association cost | Track score |
| :-- | :-- | :-- |
| Measures | one (leaf, plot) pair on one scan | one branch, summed over its scans |
| Better when | lower | higher |
| Read by | the ranking (step 4), which minimises an assignment's total cost | confirming, deleting and choosing the leader |

```python
import math

from radar_forge.plot_simulator import LEAST_DENSITY_PER_M_RAD
from radar_forge.scenario import load_scenario
from radar_forge.tracking.association import non_assignment_cost

scenario = load_scenario("config/scenario_011_crossing.toml")
settings, sensor = scenario.tracking, scenario.sensor
p_d, p_g = settings.detection_probability, settings.gate_probability
in_disc = scenario.clutter_plots.components[0].density_per_m_rad
print(f"P_D = {p_d}, P_G = {p_g}")
print(f"clutter density: {in_disc} per m rad in a disc, {LEAST_DENSITY_PER_M_RAD:g} outside")
# g is largest for a plot exactly where predicted, by a leaf with no uncertainty: S = R.
sigma_m_rad = sensor.sigma_range_m * math.radians(sensor.sigma_azimuth_deg)
g_max = 1 / (2 * math.pi * sigma_m_rad)
print(f"g <= {g_max:.3f} per m rad, so a hit in a disc <= {math.log(p_d * g_max / in_disc):.2f}")
print(f"the same hit outside a disc scores {math.log(in_disc / LEAST_DENSITY_PER_M_RAD):.2f} more")
miss, break_even = math.log(1 - p_d * p_g), non_assignment_cost(p_d, p_g)
print(f"a miss = {miss:.3f}; break-even cost = {break_even:.3f}")
alpha, beta = 1e-4, 0.1  # Wald's two error probabilities, as hypotheses.py sets them
confirm, drop = math.log((1 - beta) / alpha), -math.log(beta / (1 - alpha))
print(f"confirm at {confirm:.3f} ([tracking] has {settings.confirm_score:.3f})")
print(f"delete {drop:.4f} below the peak ([tracking] has {settings.delete_drop:.4f})")
print(f"k_best = {settings.k_best}, n_scan_depth = {settings.n_scan_depth}")
```

```text
P_D = 0.9, P_G = 0.99
clutter density: 0.21683 per m rad in a disc, 1e-09 outside
g <= 1.819 per m rad, so a hit in a disc <= 2.02
the same hit outside a disc scores 19.19 more
a miss = -2.216; break-even cost = 2.111
confirm at 9.105 ([tracking] has 9.105)
delete 2.3025 below the peak ([tracking] has 2.3025)
k_best = 10, n_scan_depth = 3
```

Read the numbers together. Inside a clutter disc the best possible hit adds 2.02 and a miss
takes 2.216 away, so a track there needs at least five hits to climb from 0 to 9.105, and one
miss undoes a hit. In clear air the same hit is worth 19.19 more, and one can be enough. The
two thresholds are Wald's sequential test, which takes evidence until the ratio is high enough
to accept or low enough to reject. The lower one applies to the fall from the branch's peak,
not to the score itself, so an old track with a large score is deleted as promptly as a young
one. At 2.3025, just more than one miss, a branch survives one miss but not two in a row.

## Where next

[13b. MHT in the code](13b-mht-in-the-code.md) walks each step through `tracking/hypotheses.py`,
`tracking/extension.py` and `tracking/global_hypotheses.py`, runs MHT in scenario 011, and lists
its knobs, its surprises and its limits.

## References

- D. B. Reid, "An algorithm for tracking multiple targets," *IEEE Trans. Autom. Control*,
  vol. 24, no. 6, pp. 843–854, 1979 (MHT).
- S. S. Blackman, "Multiple hypothesis tracking for multiple target tracking," *IEEE Aerosp.
  Electron. Syst. Mag.*, vol. 19, no. 1, pp. 5–18, 2004 (the track score and its thresholds).
- A. Wald, "Sequential tests of statistical hypotheses," *Ann. Math. Statist.*, vol. 16, no. 2,
  pp. 117–186, 1945 (the two thresholds).
- K. G. Murty, "An algorithm for ranking all the assignments in order of increasing cost,"
  *Operations Research*, vol. 16, no. 3, pp. 682–687, 1968.
- I. J. Cox and M. L. Miller, "On finding ranked assignments with application to multitarget
  tracking and motion correspondence," *IEEE Trans. Aerosp. Electron. Syst.*, vol. 31, no. 1,
  pp. 486–489, 1995 (Murty's method for the k best hypotheses).
- T. Kurien, "Issues in the design of practical multitarget tracking algorithms," in
  Y. Bar-Shalom (ed.), *Multitarget-Multisensor Tracking: Advanced Applications*, Artech House,
  1990, pp. 43–83 (track-oriented MHT and N-scan pruning).

PMBM's references are on [page 13b](13b-mht-in-the-code.md#references).
