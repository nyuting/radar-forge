# 13b. MHT in the code

Read this page with `tracking/hypotheses.py` open, beside `tracking/extension.py` for Cluster,
Rank and Branch, and `tracking/global_hypotheses.py` for the global hypotheses. It assumes
[page 13](13-many-targets.md): the tree, branch, leaf and global hypothesis of its opening, its
track score, and its four-scan example, whose scan numbers the steps below quote.

## Each step in detail

MHT is not a second tracker. `Tracker` asks its associator for an assignment (GNN), weights
(JPDA) or, when the associator has a `hypothesise` method, a branching, which
`Tracker._grow_trees` carries out with page 6's predict, gate and update run over leaves instead
of tracks; swapping GNN for `TrackOrientedMHT` changes one constructor argument
([tracker-001 §2 and §6](../../spec/tracker-001.md)). Steps 1 and 8 are the tracker's,
`Tracker._predict_and_gate` and `Tracker._update_and_report`; steps 2 to 7 are
`TrackOrientedMHT.hypothesise`, which takes likelihoods and returns a `Branching`. The
tracker's `LifecyclePolicy` is not used: neither M-of-N (`n_confirm_hits`, `n_delete_misses`)
nor `max_coast_time_s`, `max_position_sigma_m`, `n_reacquire_misses` or `reacquire_reset`. MHT's
track score does the confirming and deleting.

1. **Predict and gate** (`tracker.py`: `Tracker._predict_and_gate`; `filter_steps.py`:
   `FilterSteps.predict_rows`, `FilterSteps.gate_and_cost`). `Tracker._predict_and_gate`
   predicts every leaf of every covered tree; a tree is covered whole when any leaf is (page
   6's `DetectableTracks` says which). `FilterSteps.gate_and_cost` then, for every (leaf, plot)
   pair, forms the innovation, applies the gate, and returns the pair's association cost and
   its $\ln g$; MHT reads only the gate and $\ln g$.
   *Why:* without the gate every leaf would branch on every plot of the scan.
2. **Score the choices** (`hypotheses.py`: `_score_choices`; `extension.py`: `ScanTerms`). Each
   gated pair gets its hit term and each leaf its miss term. `may_start`, which
   `Tracker._grow_trees` passes in, marks the plots that may start a tree: where the clutter is
   no denser than the tracker's *birth limit*, `max_birth_clutter_density`
   (`Tracker._under_birth_limit`), if the initiator can start a track from this scan's
   measurement model (`Tracker._initiator_starts`).
   *Why:* the NIS says which plot is nearest. It cannot weigh a hit against a miss or a new
   track, nor be added up over scans; a log-likelihood ratio can.
3. **Cluster** (`extension.py`: `extend`, `_cluster`). Clusters with no covered leaf are set
   aside; the others join where their *joining gates* hold a common plot: every leaf's gate
   under `"joint"`, only confirmed leaves' under `"confirmed_first"`. A group is ranked together
   and is one cluster from then on (scan 2).
   *Why:* without clusters, six separate pairs at ten hypotheses each would be a million joint
   hypotheses in place of sixty.
4. **Rank** (`extension.py`: `_rank`, `_joint_priors`, `_ranked_children`; `association.py`:
   `murty_k_best`). A *prior* is a hypothesis kept from the last scan (not a Bayesian prior), or
   one from each joined cluster taken together; the `k_best` best are kept. Murty gives each its
   `k_best` best assignments, the *children*: every covered leaf takes one gated plot or a miss,
   at the break-even cost, and no plot twice. Under `"confirmed_first"` a tentative leaf may take
   a plot inside a confirmed gate only when that confirmed leaf is in its own group; otherwise
   only plots outside every confirmed gate. Up to `k_best` priors with `k_best` children each
   makes up to `k_best`² children, pooled and cut to the group's `k_best` best. A cluster with no
   gated plot, as on a scan with no plots, is ranked too: one child per prior, every leaf
   missing.
   *Why:* the assignments grow factorially and almost all are hopeless; Murty's method returns
   the best few in order. Without it the choice is to list them all, or to keep one.
5. **Branch** (`extension.py`: `_branch`, `_branch_child`, `_carry_prior`, `_extension`). Each
   kept child becomes a new hypothesis, and each of its choices a new leaf, (old leaf, plot) or
   (old leaf, miss), made once however many hypotheses use it. A leaf the scan does not cover is
   carried with its score and node number unchanged. Under `"joint"` a `may_start` plot a child
   leaves over starts a tree in it (scan 2: track 3). The set-aside clusters are carried; last,
   each lone plot starts a tree in a cluster of its own (scan 1): one that may start a track,
   lies in no joining gate and is taken by no group's best child. Clusters are numbered in that
   order.
   *Why:* a leaf is not overwritten with one plot; it is continued in every way a kept
   hypothesis asks for.
6. **Add up the scores** (`hypotheses.py`: `_add_up_scores`). Each new leaf gets its parent's
   score plus its hit or miss (a new tree 0), the branch's highest score `peak`, whether the
   branch is confirmed, a new `node` number and its `ancestry`.
   *Why:* confirming and deleting judge a whole branch, and step 7 must know where each leaf
   came from.
7. **Prune** (`hypotheses.py`: `_prune`). Every leaf branches on every scan, so the leaves would
   grow exponentially. Five cuts, in this order:
   - *Delete* (`_delete`) each leaf past `delete_drop`
     ([page 13](13-many-targets.md#the-track-score-quantities-and-equations)); a hypothesis that
     held it then holds no leaf of that tree. Each hypothesis is then re-scored as the sum of
     the scores of the leaves it still holds, so one that lost a leaf gives up that leaf's
     score, and rises if that score was negative. Without it, the tree of an aircraft that has
     left would coast for ever.
   - *Keep the best:* `collapse` (`global_hypotheses.py`) merges hypotheses that hold the same
     leaves and keeps each cluster's `k_best` best.
   - *N-scan:* `_n_scan` keeps a hypothesis only if it agrees with its cluster's best on every
     tree at least `n_scan_depth` scans old: the same such trees, each on a branch through the
     same node `n_scan_depth` scans back (scan 4 fixes scan 2). Without it a tree keeps
     branches that differ only in an old choice, which no new plot can settle.
   - *Split* (`_split`): leaves no hypothesis holds are dropped, and `split_clusters`
     (`global_hypotheses.py`) moves each settled tree to a cluster of its own (scan 4: track 2).
     Without it two aircraft that crossed once would share one list of `k_best` hypotheses for
     good.
   - *Keep the best again:* `collapse` drops a cluster left with no leaf and cuts each cluster
     back to `k_best`.
8. **Update and report** (`tracker.py`: `Tracker._update_and_report`, `_update_branched`,
   `_start_trees`; `filter_steps.py`: `FilterSteps.update`; `hypotheses.py`: `Branching.grow`,
   `TrackTrees.best_leaves`). Each surviving leaf that took a plot gets its Kalman `update`,
   each new tree its first state from the initiator. The report is the leaves of each
   cluster's best hypothesis: tentative until the branch is confirmed, then confirmed on a hit
   and coasting on a miss. A tree with no leaf left is reported once, deleted.
   *Why update last:* a leaf pruned in step 7 never costs an update. *Why report the leader:*
   a user needs an answer on every scan.

### Why the data has its shape

- **The leaves are rows of one `TrackBank`**, `TrackTrees.bank`, with `score`, `peak`, `node`
  and `ancestry` as columns beside it; a tree is the rows that share a `track_id`. So steps 1
  and 8 are page 6's `predict`, `innovate` and `update`, run once over every leaf, under any
  motion model or an IMM. A tree of node objects each with its own filter would be a loop over
  leaves and a second copy of the filter to keep in step.
  [Tracker-001 §8](../../spec/tracker-001.md#8-decisions) records the choice as D29.
- **A tree is not stored, only its leaves.** `ancestry`, `(n_leaves, n_scan_depth)`, lists the
  nodes a branch passed through on the last `n_scan_depth` scans: all that N-scan pruning
  reads. Older history lives only in the leaf's state and score, so memory does not grow with
  a track's age.
- **Global hypotheses are pairs** (`GlobalHypotheses.leaf`, `.hypothesis`), each hypothesis
  with one `log_weight` and one `cluster`. A leaf in two hypotheses is two pairs, not two
  copies. The pairs grow with the leaves; one table of every hypothesis against every tree
  would grow with their product (D29 again). "Track-oriented" names this: branches are stored
  and scored, and a global hypothesis only lists which go together.
- **A `Branching` holds indices, not states**: for each surviving leaf its `parent` (an old
  leaf's index, or `PARENT_IF_NEW_TREE`, −1, for a new tree) and its `measurement` (a plot's
  index, `MEASUREMENT_IF_MISS`, −1, for a miss, or `MEASUREMENT_IF_CARRIED`, −2, for a leaf the
  scan did not cover). The `Tracker` does the updating, which makes MHT an associator.
- **`GlobalHypotheses`, `extend`, `collapse` and `split_clusters` know nothing of track
  scores.** They take terms and weights, which lets PMBM use them (tracker-001 §8, D30).

### What PMBM shares, and where it differs

`tracking/pmbm.py`'s `PmbmTracker` is the Poisson multi-Bernoulli mixture filter. It keeps the
same two things, leaves as rows of a `TrackBank` and a `GlobalHypotheses` over them, and calls
the same `extend` (steps 3 to 5, with `ScanTerms`, `Ranking` and `murty_k_best`), `collapse`
and `split_clusters`. It differs in what a leaf carries and in how it reports:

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

## Try it in a scenario

[Scenario 011's crossing variant](../../config/scenario_011_crossing.toml) flies twelve aircraft
as six pairs, each pair crossing on scan 41 inside a disc of clutter. Its `[tracking]` table
configures JPDA, whose scores print with no prefix; `trackers` runs six more on the same plots,
MHT among them with the defaults, each score prefixed by its tracker's name. The numbers below
are from the first 30 scans (144 s of flight, at 4.8 s a scan):

```bash
uv run python scripts/run_scenario.py config/scenario_011_crossing.toml --scans 30
```

Thirty scans end before the six planned crossings, but X1a and X2a, of different pairs, also
cross, in clear air: `runs/scenario_011_crossing/plots.csv` shows them as one `merged` plot on
scans 11 and 12. What to look at:

- **The size of the trees.** `[multitarget]` prints `mht_leaf_count_max = 5`, the most leaves
  any tree held, and `mht_hypothesis_count_max = 6`, the most hypotheses any cluster held. A
  tree has at most one leaf in each hypothesis of its cluster, so it cannot outgrow them. Both
  stay under `k_best = 10` because a cluster has only as many hypotheses as there are ways to
  give out the plots in its gates, less those pruned. The `[verify]` bound of 10 on
  `mht_leaf_count_max` is `k_best`.
- **The score, scan by scan.** `tracks.csv` has a row per reported track per scan, and MHT's
  rows (`tracker` = `mht`) carry `score`. Track 16, on X1a, is reported confirmed on scan 10
  with a score of 68.38, coasting at 66.17 on scan 11 and at 61.28 on scan 12, and absent from
  scan 13, where track 19 starts on X1a at 0; it is confirmed on scan 14 at 15.06.
- **Why track 16 is lost.** A hypothesis uses no plot twice, so while two aircraft give one
  merged plot, one of their tracks must miss. Each branch of track 16's tree misses on two
  scans running, falls 2 × 2.216 = 4.43 below its peak, and is deleted at `delete_drop` =
  2.3025.
- **The swap score.** The *swap fraction* is the share of crossings after which either
  aircraft is matched to a different track than before. `mht_swap_fraction = 1`: one crossing,
  and a track changes there. A track lost and restarted counts the same as two exchanged.

The run ends `1 check(s) failed`: `swap_fraction = 1, not in [0.0, 0.6]`, with no prefix, so
JPDA's. With one crossing the fraction can only be 0 or 1; the bound of 0.6 is set for the whole
window's seven crossings. Drop `--scans` to run all 62 scans and see the six in clutter.

**Knob:** in a copy of the TOML, add `n_scan_depth = 1` to `[tracking]` and run it again with
`--scans 30`: each scan fixes what each track took on the scan before. `mht_leaf_count_max`
falls from 5 to 2 and `mht_hypothesis_count_max` from 6 to 2: a tree keeps only this scan's hit
and miss. `mht_gospa_mean_m` rises from 250.247 to 256.892, and `mht_swap_fraction` stays 1:
track 16 is lost one scan sooner, on scan 12. The other trackers' lines are unchanged. Three
scans of deferral buy a little accuracy here and cannot save track 16; `delete_drop` decides.

### The four knobs

- **`k_best`** (10): the hypotheses a cluster keeps, and the children ranked from each prior.
  Raise it and fewer good alternatives are cut before the next scan can vouch for them, at the
  cost of up to `k_best`² children per cluster per scan (step 4). Lower it and MHT commits
  sooner; at 1, with `n_scan_depth = 1`, it is GNN ([page 13](13-many-targets.md#try-it)).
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
- **A reported track jumps, or its score falls by more than a miss costs.** When another
  hypothesis takes the lead, the report moves to another branch of the same tree, as on scan 3
  of page 13's example. Track 16's fall from 66.17 to 61.28 is such a move, not a miss of 4.89.
- **`tracker.bank` has fewer rows than `tracker.trees.bank`.** The first is the report; the
  second is every leaf of every tree.
- **Two hypotheses list the same plots for the same tracks.** On scan 3 of page 13's example
  both leaders say that track 1 took +81. Their leaves differ in history, and so in state and
  score; `collapse` merges only hypotheses that hold the very same leaves.
- **A new track and a false plot both score 0.** MHT keeps no "false plot" branch. A plot no
  leaf takes costs nothing and may start a tree at 0; its next hits and misses say which it was.
- **Two tentative tracks take the same plot.** Under `"confirmed_first"`, the default and
  that of every scenario 011 variant but the sweep, only confirmed leaves' gates join clusters.
  A cluster with no confirmed leaf is ranked alone, so two tentative tracks in different
  clusters may take one plot, and a plot starts a tree only outside every confirmed gate, if no
  group's best child took it. `"joint"` clusters every tree.
- **A confirmed track's score is under `confirm_score`.** Once a branch reaches it, it stays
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

- One measurement model a scan, and a `Scan.clutter_density` for every plot;
  `Tracker._predict_and_gate` raises without them. An IQ scenario therefore takes MHT only
  where it offers one model ([page 6](06-tracking.md#choosing-the-associator-and-the-motion-model)).
- One $P_D$ for every track on every scan. Scenario 011's sensor detects at 0.30 in its MTI
  notch, but a miss there costs what a miss at 0.9 costs.
- The clutter density is given, by the scene or by a `ClutterMap`. The hit term divides by it,
  so a density ten times too low adds 2.3 to every hit.
- The bookkeeping of steps 3 to 5 and 7 runs in Python loops over hypotheses; the filter and
  the scores are batched.

## References

MHT's references are on [page 13](13-many-targets.md#references); PMBM's are these.

- Á. F. García-Fernández, J. L. Williams, K. Granström and L. Svensson, "Poisson
  multi-Bernoulli mixture filter: direct derivation and implementation," *IEEE Trans. Aerosp.
  Electron. Syst.*, vol. 54, no. 4, pp. 1883–1901, 2018 (PMBM).
- J. L. Williams, "Marginal multi-Bernoulli filters: RFS derivation of MHT, JIPDA, and
  association-based MeMBer," *IEEE Trans. Aerosp. Electron. Syst.*, vol. 51, no. 3,
  pp. 1664–1687, 2015 (what MHT and PMBM share).
