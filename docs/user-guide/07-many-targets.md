# 7. Many targets: multiple hypothesis tracking

`tracking/hypotheses.py` is track-oriented multiple hypothesis tracking (MHT): it defers data
association over trees of candidate measurement histories. It is an associator, like the GNN
of [page 6](06-tracking.md): it decides which plot belongs to which track. Where GNN decides on
every scan and never looks back, MHT keeps a few answers open and lets the next scans choose
between them. JPDA, the IMM and GOSPA are not walked through here;
[page 6](06-tracking.md#choosing-the-associator-and-the-motion-model) lists them.

## What this stage does

**The problem.** GNN gives each track one plot a scan and commits to it. When two aircraft pass
so close that either plot fits either track, the best pairing on that scan is nearly a coin
toss, and a wrong pairing stays in both tracks' states for good.

**The idea.** Keep the few likeliest pairings, each with its own copy of the tracks' states, and
score each by how well the following scans fit it. Report the leader on every scan, and drop
the others once they have fallen behind.

Seven words carry the method. Each means one thing on this page and in the code.

| Word | Meaning | In the code |
| :-- | :-- | :-- |
| tree | One track, with every way still open of explaining its plots. It starts on one plot | the rows of `TrackTrees.bank` that share a `track_id`; `TrackTrees` holds every tree |
| branch | One path through a tree: scan by scan, the plot the track took, or a miss | a leaf's history; only its last few nodes are stored |
| leaf | The end of a branch: one Kalman state and one score. A scan *covers* a leaf whose track it can see (page 6's `DetectableTracks`; a staring scan covers all). A covering scan replaces the leaf by one new leaf for every choice a kept hypothesis uses; any other scan carries it unchanged | a row of `TrackTrees.bank` |
| node | One step of a branch: what it took on one scan. Every new leaf gets a new node number; a carried leaf keeps its own | `TrackTrees.node`, `TrackTrees.ancestry` |
| track score | The log of how much likelier a branch's plots are from one target than all false | `TrackTrees.score` |
| global hypothesis | At most one leaf from each tree of its cluster (none where the branch it held was deleted), with no plot used twice: one account of who took what. "Hypothesis" below means this | `GlobalHypotheses` |
| cluster | The trees that have competed for a plot, which must be decided together | `GlobalHypotheses.cluster` |

"Track-oriented" says what is stored and scored: the track's branch. A global hypothesis is
only a list of which leaves go together.

MHT is not a second tracker. `Tracker` asks its associator for one of three things: an
assignment (GNN), weights (JPDA), or, when the associator has a `hypothesise` method, a
branching. `Tracker.process` then runs `Tracker._branch`: page 6's prediction, gate and Kalman
update, the same functions, run over leaves instead of tracks, while MHT's rules do the
assigning, confirming, deleting and starting. Swapping GNN for `TrackOrientedMHT` changes one
constructor argument ([tracker-001 §2 and §6](../../spec/tracker-001.md)).

## Quantities and equations

The worked values are for scenario 011's crossing variant
([`config/scenario_011_crossing.toml`](../../config/scenario_011_crossing.toml)), whose plots are
(range, azimuth), so its densities are per m rad. Its `[tracking]` table sets $P_D$ and $P_G$;
the last four rows are the defaults, which it leaves alone.

| Quantity | Symbol | Equation | In the code | Scenario 011, crossing |
| :-- | :-- | :-- | :-- | --: |
| Detection probability | $P_D$ | the chance a target gives a plot on a scan | `detection_probability` | 0.9 |
| Gate probability | $P_G$ | [page 6](06-tracking.md#quantities-and-equations) | `gate_probability` | 0.99 |
| Clutter density | $\lambda_c$ | false plots a scan per unit of measurement space, at the plot | `Scan.clutter_density` | 0.21683 per m rad in a clutter disc, $10^{-9}$ outside |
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

Symbols used only on this page: $\lambda_c$, the clutter density (the code's docstrings write it
$\lambda$; the subscript keeps it apart from the wavelength); $g$, a plot's likelihood under a
leaf; $L$ and $J$, the two scores; $\alpha_W$, the chance of confirming a track made of false
plots, and $\beta_W$, the chance of deleting a real target's track (Wald's α and β; the
subscript keeps them apart from the sweep rate and the bistatic angle). $\boldsymbol{\nu}$, $S$,
$d^2$ and $m$ are page 6's innovation, its covariance, the NIS and the measurement's dimension.

$$g = \frac{\exp(-d^2/2)}{\sqrt{(2\pi)^m \det S}}$$

The likelihood: how dense a real target's plots would be at this plot, if the leaf's prediction
is right. It is `innovate`'s, computed once for every leaf and every plot.

$$L \leftarrow L + \ln\frac{P_D\, g}{\lambda_c} \quad \text{(hit)}, \qquad
L \leftarrow L + \ln(1 - P_D P_G) \quad \text{(miss)}$$

The track score is a log-likelihood ratio: the log of how much likelier the branch's plots are
if one target made them than if every one is a false plot. On a hit, $P_D\,g$ is the density of
a detected target's plot here and $\lambda_c$ that of a false plot here, so a close plot in
thin clutter adds a lot and a far plot in dense clutter can subtract. On a miss, $1 - P_D P_G$
is the chance that a real target gives no plot in its gate: always below one, so a miss always
subtracts. Because the terms are logs, a branch's score is a sum, and so is a hypothesis's:
$J$ is the sum of $L$ over its leaves. A plot no track takes adds nothing; it is either a false
plot or a new tree, which starts at $L = 0$: no evidence yet either way.

A hit beats a miss only when it adds more, that is when the pair's cost $-\ln(g/\lambda_c)$ is
under the break-even cost $\ln\big(P_D/(1 - P_D P_G)\big)$. A gated pair that costs more is
better left as a miss.

The two thresholds are Wald's sequential test, which keeps taking evidence until the ratio is
high enough to accept or low enough to reject. A branch is confirmed when its score reaches
$\ln\big((1-\beta_W)/\alpha_W\big)$. The code applies the lower threshold,
$\ln\big(\beta_W/(1-\alpha_W)\big)$, to the fall from the branch's highest score, not to the
score itself, so an old track with a large score is deleted as promptly as a young one.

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
drop that deletes, 2.3025, is just more than one miss: a branch survives one miss, not two in
a row.

## How it works, step by step

One scan is eight steps. Steps 1 and 8 are `Tracker._branch`'s and use page 6's filter. Steps
2 to 7 are `TrackOrientedMHT.hypothesise`, which never touches a Kalman state: it takes
likelihoods and returns a `Branching`, the list of surviving leaves, each with the old leaf it
continues and what it took. [Try it](#try-it) runs all eight on four scans; the scan numbers
below are its.

1. **Predict and gate.** `Tracker._branch` predicts every leaf of every tree the scan covers,
   and `Tracker._score` gates each against every plot: one `predict`, one `innovate` and one
   `gate` over all the leaves at once, as page 6 does for tracks. Each (leaf, plot) pair comes
   out in the gate or not, with its $\ln g$.
   *Why:* without the gate every leaf would branch on every plot of the scan.
2. **Score the choices.** `TrackOrientedMHT.hypothesise` turns each gated pair's $\ln g$ into a
   hit term and gives every leaf its miss term. It packs them into a `ScanTerms`, with which
   plots may start a tree (`may_start`: where the clutter is no denser than the tracker's birth
   limit, if the initiator can start a track from this scan's measurement model).
   *Why:* the NIS can say which plot is nearest. It cannot weigh a hit against a miss or
   against a new track, and it cannot be added up over scans. A log-likelihood ratio can.
3. **Cluster.** `extend` lists each cluster's hypotheses (`_clusters`) and sets aside the
   clusters none of whose leaves the scan covers. `_cluster_groups` joins the others where
   their gates hold a common plot on this scan: a group is ranked together and is one cluster
   from then on (scan 2: each new track's gate holds both plots).
   *Why:* aircraft that share no plot do not affect each other. Without clusters their
   hypotheses multiply: six separate pairs at ten hypotheses each would be a million joint
   hypotheses in place of sixty.
4. **Rank.** A *prior* is a hypothesis kept from the last scan or, where clusters have joined,
   one from each of them taken together; `_joint_priors` keeps the `k_best` best. For each,
   `_assignments` asks `murty_k_best` for its `k_best` best assignments: every covered leaf
   takes one gated plot or a miss, at the break-even cost, and no plot is taken twice. Each
   is a *child*. `_ranked_children` pools the children of every prior, and `extend` keeps the
   group's `k_best` best. A covered cluster with no gated plot is ranked too: every leaf misses.
   *Why:* the assignments grow factorially with the tracks and plots in a cluster, and almost
   all are hopeless. Murty's method returns the best few in order without listing the rest.
   Without it the choice is to list them all, or to keep one, which is GNN.
5. **Branch.** The result is an `Extension`, built in this order:
   - `_branch_child` makes each kept child a new hypothesis, and each of its choices a new
     leaf: (old leaf, plot) or (old leaf, miss). A leaf the scan does not cover is carried into
     it unchanged, and a leaf that several hypotheses use is made once (`_extension`).
   - With `assignment = "joint"`, a plot that a child leaves over starts a new tree in that
     hypothesis (scan 2: track 3).
   - After every group, the clusters set aside in step 3 are carried (`_carry_prior`).
   - Last, each lone plot starts a tree in a cluster of its own (scan 1): one that may start a
     track, lies in no joining gate (any gate under `"joint"`, a confirmed leaf's otherwise)
     and is taken by no group's best child.
   - Clusters are numbered in that order, extended, carried, lone; the next scan works through
     them by number.

   *Why:* this is where the alternatives are kept. A leaf is not overwritten with one plot; it
   is continued in every way a kept hypothesis asks for.
6. **Add up the scores.** `TrackOrientedMHT._score_leaves` gives each new leaf its parent's
   score plus its hit or miss term, and a new tree 0. It keeps the highest score along the
   branch (`peak`), marks the branch confirmed once its score reaches `confirm_score` (it
   stays confirmed), and gives the leaf its `node` number and the last `n_scan_depth` nodes of
   its branch (`ancestry`).
   *Why:* confirming and deleting judge a whole branch, not one scan, and step 7 must know
   where each leaf came from.
7. **Prune.** Every leaf branches on every scan, so the leaves would grow exponentially.
   `TrackOrientedMHT._prune` makes five cuts, in this order.
   - *Delete.* A leaf whose score has fallen more than `delete_drop` below its branch's peak
     leaves every hypothesis that held it. Without it, the tree of an aircraft that has left
     would coast for ever.
   - *Keep the best.* A hypothesis's score is the sum of its leaves' scores. `collapse` merges
     hypotheses that now hold the same leaves and keeps each cluster's `k_best` best.
   - *N-scan.* `_n_scan` keeps a hypothesis only if it agrees with its cluster's best on every
     tree at least `n_scan_depth` scans old: it holds the same such trees, each on a branch
     through the same node `n_scan_depth` scans back. What each track took that long ago is
     now fixed (scan 4 fixes scan 2). Without it a tree keeps branches that differ only in an
     old choice, which no new plot can settle.
   - *Split.* Leaves that no hypothesis holds are dropped. A tree left with one leaf, held by
     every hypothesis of its cluster, is settled: `split_clusters` moves it into a cluster of
     its own (scan 4: track 2). Without it clusters only grow, and two aircraft that crossed
     once would share one list of `k_best` hypotheses for good.
   - *Keep the best again.* `collapse` runs once more: it drops a cluster that `split_clusters`
     left with no leaf, and cuts each cluster back to `k_best`.
8. **Update and report.** Back in `Tracker._branch`, only now does each surviving leaf that
   took a plot get its Kalman `update`, and each new tree its first state from the initiator.
   `Branching.grow` makes them the next `TrackTrees`. The report, `tracker.bank`, is the leaves
   of each cluster's best hypothesis (`TrackTrees.best_leaves`): tentative until the branch is
   confirmed, then confirmed on a hit and coasting on a miss. A tree with no leaf left is
   reported once, deleted.
   *Why update last:* scoring needed only the innovations of step 1, so a leaf pruned in step 7
   never costs an update. *Why report the leader:* a user needs an answer on every scan.

### Why the data has its shape

- **The leaves are rows of one `TrackBank`** (`TrackTrees.bank`), with `score`, `peak`, `node`
  and `ancestry` as columns beside it. So steps 1 and 8 are page 6's `predict`, `innovate` and
  `update`, run once over every leaf of every tree, and MHT runs under any motion model or an
  IMM with no filter code of its own. The alternative, a tree of node objects each with its
  own filter, would be a loop over leaves and a second copy of the filter to keep in step.
  [Tracker-001 §8](../../spec/tracker-001.md#8-decisions) records the choice as D29.
- **A tree is not stored, only its leaves.** `bank.track_id` says which tree a leaf is in, and
  `ancestry`, `(n_leaves, n_scan_depth)`, lists the nodes its branch passed through on the last
  `n_scan_depth` scans. That is all N-scan pruning reads. Older history survives only in the
  leaf's state and score, so memory does not grow with a track's age.
- **Global hypotheses are pairs** (`GlobalHypotheses.leaf`, `.hypothesis`): pair *i* says that
  hypothesis `hypothesis[i]` holds leaf `leaf[i]`, and each hypothesis has one score and one
  cluster label. A leaf in two hypotheses is two pairs. Kept per cluster, the pairs grow with
  the leaves; one table of every hypothesis against every tree would grow with their product
  (D29 again).
- **A `Branching` holds indices, not states**: for each surviving leaf its `parent` (the old
  leaf, −1 for a new tree) and its `measurement` (a plot, −1 for a miss, −2 for a leaf the
  scan did not cover). The `Tracker` does the updating, which makes MHT an associator.
- **`GlobalHypotheses`, `extend`, `collapse` and `split_clusters` know nothing of track
  scores.** They take terms and weights. That is what lets PMBM use them (tracker-001 §8, D30).

### What PMBM shares, and where it differs

`tracking/pmbm.py`'s `PmbmTracker` is the Poisson multi-Bernoulli mixture filter. It keeps the
same two things, leaves as rows of a `TrackBank` and a `GlobalHypotheses` over them, and it
calls the same `extend` (steps 3 to 5, with `ScanTerms`, `Ranking` and `murty_k_best`),
`collapse` and `split_clusters`. It differs in what a leaf carries and in how it reports:

| | MHT | PMBM |
| :-- | :-- | :-- |
| A leaf carries | a track score $L$ | an existence probability $r$ (`bank.existence`) |
| Hit, miss | $\ln(P_D\,g/\lambda_c)$, $\ln(1 - P_D P_G)$ | $\ln(r P_D\,g)$, $\ln(1 - r P_D P_G)$ |
| A plot no leaf takes | adds 0 | adds $\ln(\lambda_c + e)$, with $e$ the density of first detections of targets not yet seen: clutter, or a new target |
| A hypothesis's `log_weight` | a score: the sum of its leaves' $L$; duplicates keep the best (`"max"`) | a log probability, summing to one over a cluster; duplicates add (`"sum"`) |
| Children per prior | `k_best` each | a share of its own `k_best` (100 by default: `ScenarioTracker` does not pass the scenario's) in proportion to the prior's weight (`per_prior="weighted"`); Murty stops early at a child lighter than `prune_weight` of the prior's best (`min_share`) |
| Pruning | `delete_drop`, `k_best`, N-scan | by weight and by existence (`prune_weight`, `prune_existence`), `k_best`; no N-scan |
| Report | the leaves of each cluster's best hypothesis | each track's average over all its leaves, weighted by their hypotheses, where its existence passes 0.5 |
| Where it lives | an associator inside `Tracker` | a second tracker class beside it |

## Try it

Two aircraft fly east side by side at different heights, and their routes cross. A flies north
at 18 m/s from 60 m south of the crossing line; B flies south at 18 m/s from 60 m north of it.
A radar reports each one's north position every 4 s, to 10 m. Only the north coordinate
matters, so the example tracks that alone. The true positions are −60, +12, +84 and
+156 m for A, and the mirror image for B: they cross just before scan 2. The plots are written
by hand, each within 3 m of the truth.

`k_best = 3` and `n_scan_depth = 2` keep the output short; the defaults are 10 and 3.
`assignment="joint"` puts tentative tracks in clusters too
([below](#things-that-look-like-bugs-and-arent)). The clutter density is one false plot per
5 km of the axis a scan.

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
(the plots its track took, in metres, or `miss`) with the leaf's track score in brackets.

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

- **Scan 1.** Two plots and no tracks: each plot starts a tree, in a cluster of its own, at 0.
- **Scan 2, the crossing.** A new track's rate is unknown, so each gate is wide and holds both
  plots: one cluster. Three hypotheses are kept. In the first the aircraft have not crossed yet:
  track 1 took the southern plot. In the second they have. In the third track 1 missed, and
  the plot it left starts track 3. The first leads the second by 0.49, and it is the wrong one.
  The tracker reports it all the same: track 1 at −14 m, when aircraft A is at +12 m.
- **Scan 3.** Every leaf is continued. The branch −60, +14, +81 moves 74 m and then 67 m, a
  straight line; the branch −60, −13, +81 moves 47 m and then 94 m. The crossed hypothesis now
  leads by 4.06, and the report moves to its leaves: track 1 at +82 m. The row reported on
  scan 2 is not rewritten.
- **Scan 4.** N-scan pruning, at depth 2, fixes what each track took on scan 2: the hypothesis
  built on the other scan-2 nodes is dropped, whatever its score. Track 2 is left with one
  leaf, held by every hypothesis, so it is settled and moves to its own cluster. Track 1's
  cluster still holds two: a hit, or a miss with a new track 5. Both tracks pass 9.105 and are
  confirmed.

With `k_best = 1` and `n_scan_depth = 1` only the leader of each scan outlives it, which is GNN
(`tests/tracking/test_hypotheses.py` checks that the two agree). On scan 2 it would have fixed
the pairing that scan 3 shows to be the less likely.

The same hypotheses as trees. A box is a node, labelled with the scores of the hypotheses of
its scan that hold it; heavy boxes are the branches the scan-4 report stands on, and dashed
ones were cut by N-scan pruning.

```mermaid
flowchart LR
    subgraph one["Track 1's tree"]
        a0["scan 1: new at -60"]
        a0 --> a1["scan 2: took -13<br/>in 5.86"]
        a0 --> a2["scan 2: took +14<br/>in 5.37"]
        a0 --> a3["scan 2: miss<br/>in 0.72"]
        a2 --> a4["scan 3: took +81<br/>in 13.93"]
        a2 --> a5["scan 3: miss<br/>in 7.43"]
        a1 --> a6["scan 3: took +81<br/>in 9.87"]
        a4 --> a7["scan 4: took +158<br/>in 11.44"]
        a4 --> a8["scan 4: miss<br/>in 4.74"]
        a6 -.-> a9["scan 4: took +158<br/>cut by N-scan"]
    end
    subgraph two["Track 2's tree"]
        b0["scan 1: new at +60"]
        b0 --> b1["scan 2: took +14<br/>in 5.86 and 0.72"]
        b0 --> b2["scan 2: took -13<br/>in 5.37"]
        b2 --> b3["scan 3: took -86<br/>in 13.93 and 7.43"]
        b1 --> b4["scan 3: took -86<br/>in 9.87"]
        b3 --> b5["scan 4: took -153<br/>in 11.47"]
        b4 -.-> b6["scan 4: took -153<br/>cut by N-scan"]
    end
    subgraph young["Trees one scan old"]
        c3["track 3, scan 2: new at -13<br/>in 0.72"]
        c4["track 4, scan 3: new at +81<br/>in 7.43"]
        c5["track 5, scan 4: new at +158<br/>in 4.74"]
    end
    classDef kept stroke-width:3px;
    classDef cut stroke-dasharray: 5 5;
    class a0,a2,a4,a7,b0,b2,b3,b5 kept;
    class a9,b6 cut;
```

Track 2's scan-3 leaf "took −86" under "took −13" sits in two hypotheses, 13.93 and 7.43: that
is why hypotheses are pairs and not copies of leaves. Track 1's misses on scans 2 and 3, and
tracks 3 and 4, have no children: no hypothesis among the next scan's three best used them.

Scan 2's scores can be redone by hand, with page 6's equations:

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

S is 6610.7 m², almost all of it the unknown rate carried over 4 s (4² × 20² = 6400 m²), so a
plot spreads 81.3 m about the prediction. g is that Gaussian's density at each plot: −13 lies
47 m from the prediction and +14 lies 74 m, so −13 has the larger g and the larger hit. The
gate, ±209 m about −60 m, holds both plots, which is why scan 2 has one cluster. A difference
of scores is a log of odds. On scan 2 the tracker would have bet on the wrong pairing at 1.6
to 1; one scan later the right one leads at 58 to 1.

## Try it in a scenario

[Scenario 011's crossing variant](../../config/scenario_011_crossing.toml) flies twelve aircraft
as six pairs, each pair crossing on scan 41 inside a disc of clutter. Its `[tracking]` table
configures JPDA, whose scores print with no prefix, and `trackers` runs six more on the same
plots, MHT among them, each score prefixed by its tracker's name. MHT runs with the defaults
of the table above. The numbers below are from the first 30 scans, about 40 s:

```bash
uv run python scripts/run_scenario.py config/scenario_011_crossing.toml --scans 30
```

Thirty scans end before the six planned crossings. But X1a and X2a, of different pairs, also
cross, in clear air: `runs/scenario_011_crossing/plots.csv` shows them as one `merged` plot on
scans 11 and 12. What to look at:

- **The size of the trees.** `[multitarget]` prints `mht_leaf_count_max = 5` and
  `mht_hypothesis_count_max = 6`: the most leaves any tree held, and the most hypotheses any
  cluster held. `check mht_leaf_count_max = 5 in [0.0, 10]: pass` holds a tree to `k_best`
  leaves.
- **The score, scan by scan.** `tracks.csv` has a row per reported track per scan, and MHT's
  rows (`tracker` = `mht`) carry `score`. Track 16, on X1a, is confirmed at 68.38 on scan 10,
  coasting at 66.17 on scan 11 and at 61.28 on scan 12, and absent from scan 13, where track 19
  starts on X1a at 0; it is confirmed on scan 14 at 15.06.
- **Why track 16 is lost.** A hypothesis uses no plot twice, so while two aircraft give one
  merged plot, one of their tracks must miss. Each branch of track 16's tree misses on two
  scans running, falls 4.43 below its peak, and is deleted at `delete_drop` = 2.3025.
- **The swap score.** `mht_swap_fraction = 1`: the stage finds one crossing, and a track
  changes there. It counts a track lost and restarted, as here, the same as two tracks
  exchanged.

The run ends `1 check(s) failed`: `swap_fraction = 1, not in [0.0, 0.6]`. That line has no
prefix, so it is JPDA's, the configured tracker's. With one crossing the fraction can only be
0 or 1; the bound of 0.6 is set for the whole window's seven crossings. Drop `--scans` to run
all 62 scans and see the six in clutter.

**Knob:** in a copy of the TOML in `config/`, add `n_scan_depth = 1` to `[tracking]` and run it
again with `--scans 30`. Now a scan fixes what each track took on the scan before.
`mht_leaf_count_max` falls from 5 to 2 and `mht_hypothesis_count_max` from 6 to 2: a tree
keeps only this scan's hit and miss. `mht_gospa_mean_m` rises from 250.247 to 256.892, and
`mht_swap_fraction` stays 1: track 16 is lost one scan sooner, on scan 12. Every other
tracker's lines are unchanged. Three scans of deferral buy a little accuracy here, and cannot
save track 16: `delete_drop` decides that.

### The four knobs

- **`k_best`** (10): the hypotheses a cluster keeps, and the assignments ranked from each
  prior. Raise it and fewer good alternatives are cut before the next scan can vouch for them,
  at the cost of up to `k_best` assignments ranked from each of `k_best` priors, per cluster,
  per scan. Lower it and MHT commits sooner; at 1, with `n_scan_depth = 1`, it is GNN.
- **`n_scan_depth`** (3): how many scans an association stays open. Raise it and later plots
  get more say in an old pairing, with more leaves in every tree to predict and gate. Lower it
  and each pairing is fixed on less evidence, in smaller trees.
- **`confirm_score`** (9.105): raise it and a track needs more hits before it is reported as
  confirmed, so fewer tracks made of false plots are; lower it and tracks are confirmed sooner,
  false ones too.
- **`delete_drop`** (2.3025): raise it and a track outlives more misses in a row, and a false
  track lingers longer: a miss costs 2.216, so 4.5 allows two. Lower it under 2.216 and
  one miss deletes. `inf` never deletes, as `config/scenario_011_cst_sweep.toml` sets.

## Things that look like bugs and aren't

- **A score is not a probability.** It is a sum of log-likelihood ratios with no upper limit:
  track 16 above reached 68. Only the difference between two hypotheses of one cluster says
  which is likelier.
- **A reported track jumps, or its score falls by more than a miss costs.** The report is the
  leaves of the best hypothesis of that scan. When another hypothesis takes the lead, the
  report moves to another branch of the same tree, as on scan 3 of the example. Track 16's fall
  from 66.17 to 61.28 is such a move, not a miss of 4.89.
- **`tracker.bank` has fewer rows than `tracker.trees.bank`.** The first is the report; the
  second is every leaf of every tree. `TrackTrees` holds every tree.
- **Two hypotheses list the same plots for the same tracks.** On scan 3 of the example both
  leaders say that track 1 took +81. Their leaves differ in history, and so in state and
  score. `collapse` merges only hypotheses that hold the very same leaves.
- **A new track and a false plot both score 0.** MHT keeps no "false plot" branch. A plot that
  no leaf takes costs nothing and may start a tree at 0; its next hits and misses say which it
  was.
- **Two tentative tracks take the same plot.** Under `assignment = "confirmed_first"`, the
  default and scenario 011's, only confirmed leaves' gates join clusters. Each tentative tree
  is ranked alone, so two may take one plot, and a plot starts a tree only outside every
  confirmed gate, if no group's best child took it. `"joint"` clusters every tree.
- **A confirmed track's score is under 9.105.** Once a branch reaches `confirm_score` it stays
  confirmed; only `delete_drop` ends it. A cue from `Tracker.seed` starts at `confirm_score`.
- **Cluster numbers change from scan to scan.** Clusters are renumbered every scan. A track's
  `track_id`, its tree, is what persists.

## Limits

**Not yet supported:**

- A hypothesis in which two tracks share one merged plot. When a pair falls inside one
  resolution cell, one of its tracks must miss on every scan.
- Deferral long enough for a slow crossing. `tests/tracking/test_hypotheses.py` records 200
  trials of scenario 011's 10° crossing, which spends about sixteen scans in one cell: a track
  changes after 0.780 of the crossings under GNN, 0.845 under MHT and 0.850 under JPDA, and
  most of those are tracks lost, not exchanged. Three scans of deferral cannot bridge sixteen.
- Revising a report. `tracks.csv` holds each scan as MHT saw it then; no smoothed history is
  written once a pairing is fixed.

**Built-in assumptions.**

- One measurement model a scan, and a `Scan.clutter_density` for every plot; `Tracker._branch`
  raises without them. An IQ scenario therefore takes MHT only where it offers one model
  ([page 6](06-tracking.md#choosing-the-associator-and-the-motion-model)).
- One $P_D$ for every track on every scan. Scenario 011's sensor detects at 0.30 in its MTI
  notch, but a miss there costs what a miss at 0.9 costs.
- The clutter density is given, by the scene or by a `ClutterMap`. The hit term divides by it,
  so a density ten times too low adds 2.3 to every hit.
- The bookkeeping of steps 3 to 5 and 7 runs in Python loops over hypotheses; the filter and
  the scores are batched.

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
- Á. F. García-Fernández, J. L. Williams, K. Granström and L. Svensson, "Poisson
  multi-Bernoulli mixture filter: direct derivation and implementation," *IEEE Trans. Aerosp.
  Electron. Syst.*, vol. 54, no. 4, pp. 1883–1901, 2018 (PMBM).
- J. L. Williams, "Marginal multi-Bernoulli filters: RFS derivation of MHT, JIPDA, and
  association-based MeMBer," *IEEE Trans. Aerosp. Electron. Syst.*, vol. 51, no. 3,
  pp. 1664–1687, 2015 (what MHT and PMBM share).
