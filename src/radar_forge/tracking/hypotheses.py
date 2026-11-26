r"""Track-oriented MHT: defer data association over trees of candidate measurement histories.

Each target is a tree whose leaves are its surviving association histories, rows of one
:class:`~radar_forge.tracking.bank.TrackBank`, each scored by the log-likelihood ratio of
target against false alarm [1]: :math:`\ln(P_D g / \lambda)` added on a hit,
:math:`\ln(1 - P_D P_G)` on a miss. A global hypothesis holds at most one leaf per tree and
uses no measurement twice; trees sharing a gated measurement or a hypothesis form a cluster,
whose ``k_best`` hypotheses each scan extends by Murty's ranked assignments [2] [3] and
N-scan pruning trims [4]. :class:`GlobalHypotheses`, :func:`extend`, :func:`collapse` and
:func:`split_clusters` are what MHT and PMBM (:mod:`~radar_forge.tracking.pmbm`) share.
:class:`TrackOrientedMHT` is the associator a :class:`~radar_forge.tracking.tracker.Tracker`
asks for its :meth:`~TrackOrientedMHT.hypothesise`; the tracker updates the leaves and reports,
at each scan, the leaves of each cluster's best hypothesis, never rewritten later.

References
----------
.. [1] S. S. Blackman, "Multiple hypothesis tracking for multiple target tracking," *IEEE
       Aerosp. Electron. Syst. Mag.*, vol. 19, no. 1, pp. 5-18, 2004.
.. [2] K. G. Murty, "An algorithm for ranking all the assignments in order of increasing
       cost," *Operations Research*, vol. 16, no. 3, pp. 682-687, 1968.
.. [3] I. J. Cox and M. L. Miller, "On finding ranked assignments with application to
       multitarget tracking and motion correspondence," *IEEE Trans. Aerosp. Electron.
       Syst.*, vol. 31, no. 1, pp. 486-489, 1995.
.. [4] T. Kurien, "Issues in the design of practical multitarget tracking algorithms," in
       Y. Bar-Shalom (ed.), *Multitarget-Multisensor Tracking: Advanced Applications*, Artech
       House, 1990, pp. 43-83.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, replace
from typing import Literal, NamedTuple, Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray

from radar_forge.tracking.association import (
    Assignment,
    global_nearest_neighbour,
    non_assignment_cost,
)
from radar_forge.tracking.bank import TrackBank, is_confirmed
from radar_forge.tracking.motion import CoordinateLayout
from radar_forge.tracking.ranking import (
    _CARRIED,
    _NEW_TREE,
    Ranking,
    ScanTerms,
    _Child,
    _Cluster,
    _cluster_groups,
    _group_measurements,
    _joint_priors,
    _Prior,
    _ranked_children,
)

__all__ = [
    "CONFIRM_SCORE",
    "DELETE_DROP",
    "Branching",
    "Extension",
    "GlobalHypotheses",
    "Hypothesiser",
    "TrackOrientedMHT",
    "TrackTrees",
    "collapse",
    "extend",
    "split_clusters",
]

# Wald's sequential test at alpha = 1e-4 (false track) and beta = 0.1 (lost target): confirm at
# ln((1 - beta)/alpha) = 9.1050, and delete a branch fallen -ln(beta/(1 - alpha)) = 2.3025.
CONFIRM_SCORE = math.log((1 - 0.1) / 1e-4)
DELETE_DROP = -math.log(0.1 / (1 - 1e-4))


@dataclass(frozen=True, eq=False)
class GlobalHypotheses:
    """Global hypotheses over leaves, held as pairs: hypothesis ``hypothesis[i]`` holds ``leaf[i]``.

    ``log_weight`` is each hypothesis's summed score (MHT) or log weight (PMBM), ``cluster``
    its cluster's label; every leaf lies in the hypotheses of one cluster. Clusters are
    independent, so the pairs grow with the leaves, not with leaves times hypotheses.
    """

    leaf: NDArray[np.intp]
    hypothesis: NDArray[np.intp]
    log_weight: NDArray[np.float64]
    cluster: NDArray[np.int64]

    @classmethod
    def empty(cls) -> GlobalHypotheses:
        """Return no hypotheses over no leaves."""
        nothing = np.zeros(0, dtype=np.intp)
        return cls(nothing, nothing, np.zeros(0), np.zeros(0, dtype=np.int64))

    def best(self) -> NDArray[np.intp]:
        """Return each cluster's likeliest hypothesis, the first on a tie, in cluster order."""
        log_weight = self.log_weight.tolist()
        indices_of = _indices_by_label(self.cluster)
        best = []
        for label in sorted(indices_of):
            # max returns the first of equal weights.
            best.append(max(indices_of[label], key=lambda index: log_weight[index]))
        return np.array(best, dtype=np.intp)

    def held(self, n_leaves: int, hypotheses: ArrayLike | None = None) -> NDArray[np.bool_]:
        """Return which leaves some hypothesis holds, of all or of ``hypotheses`` only."""
        pairs = self.leaf if hypotheses is None else self.leaf[np.isin(self.hypothesis, hypotheses)]
        result = np.zeros(n_leaves, dtype=bool)
        result[pairs] = True
        return result

    def leaves_by_hypothesis(self) -> list[NDArray[np.intp]]:
        """Return the leaves each hypothesis holds, in the order the pairs list them."""
        leaves: list[list[int]] = [[] for _ in range(self.cluster.size)]
        # The bookkeeping runs on Python ints from .tolist(): lists and dicts take them fastest.
        for leaf, hypothesis in zip(self.leaf.tolist(), self.hypothesis.tolist(), strict=True):
            leaves[hypothesis].append(leaf)
        return [np.array(held, dtype=np.intp) for held in leaves]

    def leaf_cluster(self, n_leaves: int) -> NDArray[np.int64]:
        """Return each leaf's cluster label, -1 for a leaf no hypothesis holds."""
        result = np.full(n_leaves, -1, dtype=np.int64)
        result[self.leaf] = self.cluster[self.hypothesis]
        return result

    def sums(self, leaf_weight: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return each hypothesis's sum of ``leaf_weight`` over the leaves it holds."""
        total = np.bincount(
            self.hypothesis, weights=leaf_weight[self.leaf], minlength=self.cluster.size
        )
        return np.asarray(total, dtype=np.float64)

    def keep(self, hypotheses: NDArray[np.bool_]) -> GlobalHypotheses:
        """Return only the hypotheses marked, renumbered in order."""
        renumbered = np.cumsum(hypotheses) - 1
        kept_pairs = hypotheses[self.hypothesis]
        return GlobalHypotheses(
            self.leaf[kept_pairs],
            renumbered[self.hypothesis[kept_pairs]],
            self.log_weight[hypotheses],
            self.cluster[hypotheses],
        )

    def drop(self, leaves: NDArray[np.bool_]) -> GlobalHypotheses:
        """Return the hypotheses without the leaves marked, and the rest renumbered in order."""
        renumbered = np.cumsum(~leaves) - 1
        kept_pairs = ~leaves[self.leaf]
        leaf = renumbered[self.leaf[kept_pairs]].astype(np.intp)
        return GlobalHypotheses(leaf, self.hypothesis[kept_pairs], self.log_weight, self.cluster)

    def plant(self, n_leaves: int, n_new: int, log_weight: float) -> GlobalHypotheses:
        """Return these hypotheses with ``n_new`` leaves appended, each a cluster of its own."""
        new_leaves = n_leaves + np.arange(n_new, dtype=np.intp)
        return self.with_own_clusters(new_leaves, np.full(n_new, log_weight))

    def with_own_clusters(
        self, leaves: NDArray[np.intp], log_weight: NDArray[np.float64]
    ) -> GlobalHypotheses:
        """Return these hypotheses plus one holding each of ``leaves``, in a cluster of its own."""
        new = np.arange(leaves.size, dtype=np.intp)
        first_label = int(self.cluster.max(initial=-1)) + 1
        return GlobalHypotheses(
            np.concatenate([self.leaf, leaves]),
            np.concatenate([self.hypothesis, self.cluster.size + new]),
            np.concatenate([self.log_weight, log_weight]),
            np.concatenate([self.cluster, first_label + new.astype(np.int64)]),
        )


@dataclass(frozen=True, eq=False)
class Extension:
    """One scan's new leaves and global hypotheses, before pruning.

    New leaf i is one of three, by the codes in :mod:`~radar_forge.tracking.ranking`:
    old leaf ``parent[i]`` carried unchanged, ``measurement[i]`` ``_CARRIED`` (-2);
    that leaf continued by ``measurement[i]``, or ``_MISS`` (-1) for a miss;
    or a new tree on ``measurement[i]``, ``parent[i]`` ``_NEW_TREE`` (-1).
    Per extended cluster, ``n_priors`` counts its priors and ``n_children`` the assignments
    Murty ranked from them.
    """

    parent: NDArray[np.intp]
    measurement: NDArray[np.intp]
    hypotheses: GlobalHypotheses
    n_priors: NDArray[np.int64]
    n_children: NDArray[np.int64]


def extend(hypotheses: GlobalHypotheses, terms: ScanTerms, ranking: Ranking) -> Extension:
    """Extend every cluster the scan touches by its k best assignments; carry the rest.

    A child's log weight is its prior's, plus each covered leaf's ``hit`` or ``miss``, plus
    ``unassigned`` for each measurement no leaf took [1].
    A joining gate is a ``linking`` leaf's gate, or any gate when ``linking`` is None.
    Clusters whose joining gates hold a common measurement are ranked as one group.
    With ``linking`` None, a ``may_start`` measurement a child leaves starts a tree in that child.
    With ``linking`` set, no child starts a tree, and a group's other leaves may also take the
    measurements in no joining gate; two groups may each rank the same such measurement.
    A ``may_start`` measurement in no joining gate, taken by no group's best child, starts a tree
    alone.
    """
    unheld = terms.covered & ~hypotheses.held(terms.covered.size)
    if unheld.any():
        msg = f"need every covered leaf in a global hypothesis; leaves {np.flatnonzero(unheld)}."
        raise ValueError(msg)
    clusters = _clusters(hypotheses, terms)
    touched = [cluster for cluster in clusters if cluster.rows.size]
    untouched = [cluster for cluster in clusters if not cluster.rows.size]
    new_clusters: list[list[_NewHypothesis]] = []
    n_priors: list[int] = []
    n_children: list[int] = []
    taken_by_a_best = np.zeros(terms.may_start.size, dtype=bool)
    # One group at a time: each is ranked alone, and gating keeps the groups few and small.
    for group in _cluster_groups(touched, terms):
        measurements = _group_measurements(group, terms)
        priors = _joint_priors(group, ranking.k_best)
        children = _ranked_children(priors, measurements, terms, ranking)
        n_priors.append(len(priors))
        n_children.append(len(children))
        best_taken = children[0].taken
        best_measurements = best_taken[best_taken >= 0]
        taken_by_a_best[best_measurements] = True
        # With linking set, a joining gate blocks a birth; an unlinked one starts alone, below.
        starting: list[int] = []
        if terms.linking is None:
            group_may_start = terms.may_start[measurements]
            starting = measurements[group_may_start].tolist()
        kept = children[: ranking.k_best]
        new_clusters.append([_branch_child(child, starting, terms) for child in kept])
    for cluster in untouched:
        new_clusters.append([_carry_prior(prior) for prior in cluster.priors])
    lone = np.flatnonzero(~terms.in_joining_gate & terms.may_start & ~taken_by_a_best)
    for measurement, log_weight in zip(lone.tolist(), terms.unassigned[lone].tolist(), strict=True):
        lone_tree = _NewLeaf(_NEW_TREE, measurement)
        new_clusters.append([_NewHypothesis([lone_tree], log_weight)])
    return _extension(new_clusters, n_priors, n_children)


class _NewLeaf(NamedTuple):
    """A leaf of the new scan: old leaf ``parent`` and what it took, or a new tree (_NEW_TREE)."""

    parent: int
    measurement: int


@dataclass(frozen=True, eq=False)
class _NewHypothesis:
    """A global hypothesis of the new scan: the new leaves it holds, and its log weight."""

    leaves: list[_NewLeaf]
    log_weight: float


def _clusters(hypotheses: GlobalHypotheses, terms: ScanTerms) -> list[_Cluster]:
    """Return each cluster's priors and covered rows, in label order."""
    leaves_of = hypotheses.leaves_by_hypothesis()
    log_weight = hypotheses.log_weight.tolist()
    indices_of = _indices_by_label(hypotheses.cluster)
    clusters = []
    for label in sorted(indices_of):
        priors = [_Prior(leaves_of[index], log_weight[index]) for index in indices_of[label]]
        leaves = np.unique(np.concatenate([prior.leaves for prior in priors]))
        clusters.append(_Cluster(priors, terms.rows(leaves)))
    return clusters


def _indices_by_label(labels: NDArray[np.int64]) -> dict[int, list[int]]:
    """Return the indices holding each label, in order."""
    indices: dict[int, list[int]] = {}
    for index, label in enumerate(labels.tolist()):
        indices.setdefault(label, []).append(index)
    return indices


def _branch_child(child: _Child, starting: list[int], terms: ScanTerms) -> _NewHypothesis:
    """Return a child as a new hypothesis: each covered leaf continued, each other one carried.

    Each ``starting`` measurement the child leaves starts a new tree in it.
    """
    leaves = child.prior.leaves
    is_covered = terms.covered[leaves]
    covered = leaves[is_covered].tolist()
    uncovered = leaves[~is_covered].tolist()
    taken = child.taken.tolist()
    started = [measurement for measurement in starting if measurement not in taken]
    new_leaves = [
        _NewLeaf(leaf, measurement) for leaf, measurement in zip(covered, taken, strict=True)
    ]
    new_leaves += [_NewLeaf(leaf, _CARRIED) for leaf in uncovered]
    new_leaves += [_NewLeaf(_NEW_TREE, measurement) for measurement in started]
    return _NewHypothesis(new_leaves, child.log_weight)


def _carry_prior(prior: _Prior) -> _NewHypothesis:
    """Return a prior the scan did not touch as a new hypothesis, its leaves carried."""
    leaves = [_NewLeaf(leaf, _CARRIED) for leaf in prior.leaves.tolist()]
    return _NewHypothesis(leaves, prior.log_weight)


def _extension(
    new_clusters: list[list[_NewHypothesis]], n_priors: list[int], n_children: list[int]
) -> Extension:
    """Return the new hypotheses as pairs over numbered new leaves, each cluster labelled in turn.

    New leaves are numbered by old leaf, then measurement code; new trees follow by measurement.
    """
    distinct = {
        new_leaf
        for cluster_hypotheses in new_clusters
        for hypothesis in cluster_hypotheses
        for new_leaf in hypothesis.leaves
    }
    order = sorted(distinct, key=lambda new_leaf: (new_leaf.parent == _NEW_TREE, new_leaf))
    number = {new_leaf: index for index, new_leaf in enumerate(order)}
    pair_leaf: list[int] = []
    pair_hypothesis: list[int] = []
    log_weight: list[float] = []
    cluster: list[int] = []
    for label, cluster_hypotheses in enumerate(new_clusters):
        for hypothesis in cluster_hypotheses:
            hypothesis_index = len(log_weight)
            pair_leaf += [number[new_leaf] for new_leaf in hypothesis.leaves]
            pair_hypothesis += [hypothesis_index] * len(hypothesis.leaves)
            log_weight.append(hypothesis.log_weight)
            cluster.append(label)
    pairs = GlobalHypotheses(
        np.array(pair_leaf, dtype=np.intp),
        np.array(pair_hypothesis, dtype=np.intp),
        np.array(log_weight, dtype=np.float64),
        np.array(cluster, dtype=np.int64),
    )
    return Extension(
        np.array([new_leaf.parent for new_leaf in order], dtype=np.intp),
        np.array([new_leaf.measurement for new_leaf in order], dtype=np.intp),
        pairs,
        np.array(n_priors, dtype=np.int64),
        np.array(n_children, dtype=np.int64),
    )


def collapse(
    hypotheses: GlobalHypotheses, k_best: int, merge: Literal["max", "sum"]
) -> GlobalHypotheses:
    """Merge hypotheses holding the same leaves, keep each cluster's k best, drop empty clusters.

    Duplicates keep their best weight (``"max"``, a score) or add (``"sum"``, a probability).
    """
    if not hypotheses.cluster.size:
        return hypotheses
    # Number each distinct (cluster, leaves) in the order it first appears.
    labels = hypotheses.cluster.tolist()
    number: dict[tuple[int, tuple[int, ...]], int] = {}
    distinct = np.zeros(len(labels), dtype=np.intp)
    for index, leaves in enumerate(hypotheses.leaves_by_hypothesis()):
        held = (labels[index], tuple(sorted(leaves.tolist())))
        distinct[index] = number.setdefault(held, len(number))
    weight = np.full(len(number), -np.inf)
    if merge == "max":
        np.maximum.at(weight, distinct, hypotheses.log_weight)
    else:
        np.logaddexp.at(weight, distinct, hypotheses.log_weight)
    _, first_copy = np.unique(distinct, return_index=True)
    cluster = hypotheses.cluster[first_copy]
    # A cluster whose hypotheses hold no leaf at all has nothing left to say.
    pair_cluster = hypotheses.cluster[hypotheses.hypothesis]
    holding = np.isin(cluster, pair_cluster)
    heaviest = _k_heaviest(weight, cluster, k_best) & holding
    kept_copies = first_copy[heaviest]
    is_kept = np.zeros(distinct.size, dtype=bool)
    is_kept[kept_copies] = True
    merged = replace(hypotheses, log_weight=weight[distinct])
    return merged.keep(is_kept)


def _k_heaviest(
    weight: NDArray[np.float64], cluster: NDArray[np.int64], k: int
) -> NDArray[np.bool_]:
    """Return which entries are among the k heaviest of their cluster, earlier first on a tie."""
    weights = weight.tolist()
    heaviest = np.zeros(weight.size, dtype=bool)
    for indices in _indices_by_label(cluster).values():
        indices.sort(key=lambda index: -weights[index])
        heaviest[indices[:k]] = True
    return heaviest


def split_clusters(
    hypotheses: GlobalHypotheses, tree: NDArray[np.int64], leaf_weight: NDArray[np.float64]
) -> GlobalHypotheses:
    """Move each tree whose one leaf is in every hypothesis of its cluster into its own cluster.

    ``leaf_weight`` is what each such leaf adds to every hypothesis holding it: its share
    moves with it.
    """
    leaf_cluster = hypotheses.leaf_cluster(len(tree)).tolist()
    n_holders = np.bincount(hypotheses.leaf, minlength=len(tree)).tolist()
    leaves_in_tree = Counter(tree.tolist())
    leaves_in_cluster = Counter(leaf_cluster)
    hypotheses_in_cluster = Counter(hypotheses.cluster.tolist())
    settled = np.zeros(len(tree), dtype=bool)
    for leaf, (tree_id, label) in enumerate(zip(tree.tolist(), leaf_cluster, strict=True)):
        sole_leaf = leaves_in_tree[tree_id] == 1
        held = n_holders[leaf] > 0
        in_every_hypothesis = held and n_holders[leaf] == hypotheses_in_cluster[label]
        has_company = leaves_in_cluster[label] > 1
        settled[leaf] = sole_leaf and in_every_hypothesis and has_company
    if not settled.any():
        return hypotheses
    stays = ~settled[hypotheses.leaf]
    moving_weight = np.where(settled, leaf_weight, 0.0)
    log_weight = hypotheses.log_weight - hypotheses.sums(moving_weight)
    rest = GlobalHypotheses(
        hypotheses.leaf[stays], hypotheses.hypothesis[stays], log_weight, hypotheses.cluster
    )
    moved = np.flatnonzero(settled)
    return rest.with_own_clusters(moved, leaf_weight[moved])


@dataclass(frozen=True, eq=False)
class TrackTrees:
    """Every tree's leaves between scans: rows of one bank, one per surviving history.

    ``bank.track_id`` is a leaf's tree. ``score`` is its track score and ``peak`` the
    highest along its branch; ``node`` its own node's ID and ``ancestry`` ``(n_leaves,
    n_scan_depth)`` its branch's nodes over the last ``n_scan_depth`` scans, oldest first (-1
    before the tree began); ``hypotheses`` the global hypotheses holding it.
    """

    bank: TrackBank
    score: NDArray[np.float64]
    peak: NDArray[np.float64]
    node: NDArray[np.int64]
    ancestry: NDArray[np.int64]
    hypotheses: GlobalHypotheses
    next_node: int = 0

    @classmethod
    def empty(cls, layout: CoordinateLayout, n_modes: int = 0) -> TrackTrees:
        """Return no trees."""
        nothing = np.zeros(0)
        return cls(
            TrackBank.empty(layout, n_modes),
            nothing,
            nothing,
            np.zeros(0, dtype=np.int64),
            np.zeros((0, 0), dtype=np.int64),
            GlobalHypotheses.empty(),
        )

    def best_leaves(self) -> NDArray[np.intp]:
        """Return the rows of the leaves in each cluster's best hypothesis: the reported ones."""
        best = self.hypotheses.best()
        return np.flatnonzero(self.hypotheses.held(self.bank.n_tracks, best))

    def leaf_count(self) -> NDArray[np.int64]:
        """Return how many leaves each tree holds, in tree-ID order."""
        return np.unique(self.bank.track_id, return_counts=True)[1].astype(np.int64)

    def hypothesis_count(self) -> NDArray[np.int64]:
        """Return how many global hypotheses each cluster holds, in cluster-label order."""
        return np.unique(self.hypotheses.cluster, return_counts=True)[1].astype(np.int64)

    def plant(self, roots: TrackBank, score: float) -> TrackTrees:
        """Return the trees with ``roots`` added, each a tree of its own scored ``score``."""
        n_new, width = roots.n_tracks, self.ancestry.shape[1]
        return TrackTrees(
            self.bank.join(roots),
            np.concatenate([self.score, np.full(n_new, score)]),
            np.concatenate([self.peak, np.full(n_new, score)]),
            np.concatenate([self.node, self.next_node + np.arange(n_new, dtype=np.int64)]),
            np.concatenate([self.ancestry, np.full((n_new, width), -1, dtype=np.int64)]),
            self.hypotheses.plant(self.bank.n_tracks, n_new, score),
            self.next_node + n_new,
        )


@dataclass(frozen=True, eq=False)
class Branching:
    """One scan of MHT: the surviving leaves, where each came from, and the new tree's columns.

    ``parent`` and ``measurement`` read as in :class:`Extension`; ``confirmed`` is whether a
    leaf's branch has reached the confirmation score; ``n_priors`` and ``n_children`` per
    extended cluster are what Murty ranked. :meth:`grow` takes the updated leaves.
    """

    parent: NDArray[np.intp]
    measurement: NDArray[np.intp]
    score: NDArray[np.float64]
    peak: NDArray[np.float64]
    node: NDArray[np.int64]
    ancestry: NDArray[np.int64]
    confirmed: NDArray[np.bool_]
    hypotheses: GlobalHypotheses
    next_node: int
    n_priors: NDArray[np.int64]
    n_children: NDArray[np.int64]

    def grow(self, bank: TrackBank) -> TrackTrees:
        """Return the trees whose leaves are ``bank``'s rows, in this branching's order."""
        return TrackTrees(
            bank, self.score, self.peak, self.node, self.ancestry, self.hypotheses, self.next_node
        )


class Hypothesiser(Protocol):
    """What a :class:`~radar_forge.tracking.tracker.Tracker` asks of an associator that branches."""

    @property
    def confirm_score(self) -> float:
        """The score at which a branch is confirmed, and a cue starts."""
        ...

    def hypothesise(
        self,
        trees: TrackTrees,
        covered: NDArray[np.bool_],
        log_likelihood: NDArray[np.float64],
        in_gate: NDArray[np.bool_],
        *,
        clutter_density: NDArray[np.float64],
        may_start: NDArray[np.bool_],
        linking: NDArray[np.bool_] | None = None,
    ) -> Branching:
        """Return one scan's branching of the covered leaves."""
        ...


@dataclass(frozen=True)
class TrackOrientedMHT:
    r"""Track-oriented MHT as an associator: each scan's k-best hypotheses per cluster.

    A hit adds :math:`\ln(P_D g / \lambda)`, a miss :math:`\ln(1 - P_D P_G)`, to a leaf's
    score [1]; the cost matrix is GNN's with the finite non-assignment cost
    :math:`\ln(P_D / (1 - P_D P_G))`, the score's break-even, so ``k_best = 1`` is GNN. A
    branch is confirmed at ``confirm_score`` and deleted when its score falls ``delete_drop``
    below the highest along it; after each scan every hypothesis that disagrees with its
    cluster's best on a branch ``n_scan_depth`` scans back is dropped [4].

    References
    ----------
    Blackman [1] (the track score and its sequential thresholds); Murty [2]; Cox and
    Miller [3]; Kurien [4] (N-scan pruning).
    """

    detection_probability: float
    gate_probability: float
    k_best: int = 10
    n_scan_depth: int = 3
    confirm_score: float = CONFIRM_SCORE
    delete_drop: float = DELETE_DROP

    def __post_init__(self) -> None:
        """Refuse settings that cannot work."""
        p_d, p_g = self.detection_probability, self.gate_probability
        counts = (self.k_best, self.n_scan_depth)
        if any(type(n) is not int or n < 1 for n in counts) or not (0 < p_d < 1 and 0 < p_g < 1):
            msg = (
                f"need int k_best, n_scan_depth >= 1 and 0 < P_D, P_G < 1; got {counts}, {p_d}, "
                f"{p_g}."
            )
            raise ValueError(msg)
        if not (math.isfinite(self.confirm_score) and self.delete_drop > 0):
            msg = f"need a finite confirm_score and delete_drop > 0; got {self}."
            raise ValueError(msg)

    @property
    def non_assignment_cost(self) -> float:
        r"""Return :math:`\ln(P_D / (1 - P_D P_G))`, where a hit and a miss score alike."""
        return non_assignment_cost(self.detection_probability, self.gate_probability)

    def assign(self, cost: ArrayLike, in_gate: ArrayLike) -> Assignment:
        """Return the one best assignment, GNN's, for a caller that needs one."""
        return global_nearest_neighbour(cost, in_gate, non_assignment_cost=self.non_assignment_cost)

    def weights(self, *args: object, **kwargs: object) -> None:
        """Return None: MHT branches rather than weights."""
        return None

    def hypothesise(
        self,
        trees: TrackTrees,
        covered: NDArray[np.bool_],
        log_likelihood: NDArray[np.float64],
        in_gate: NDArray[np.bool_],
        *,
        clutter_density: NDArray[np.float64],
        may_start: NDArray[np.bool_],
        linking: NDArray[np.bool_] | None = None,
    ) -> Branching:
        """Branch every covered leaf, rank each cluster's hypotheses, and prune; never prints.

        ``log_likelihood`` and ``in_gate`` are ``(n_covered, n_meas)`` over the covered leaves,
        ``clutter_density`` λ per measurement, ``may_start`` where a new tree may start,
        ``linking`` the leaves whose gates join clusters (:func:`extend`; None: all).
        """
        p_d, p_g = self.detection_probability, self.gate_probability
        log_ratio = np.where(in_gate, log_likelihood - np.log(clutter_density)[None, :], -np.inf)
        terms = ScanTerms(
            covered,
            cost=np.where(in_gate, -log_ratio, np.inf),
            in_gate=in_gate,
            hit=math.log(p_d) + log_ratio,
            miss=np.full(len(log_ratio), math.log(1 - p_d * p_g)),
            unassigned=np.zeros(len(may_start)),
            may_start=may_start,
            linking=linking,
        )
        ranking = Ranking(self.k_best, self.non_assignment_cost)
        step = extend(trees.hypotheses, terms, ranking)
        grown, tree_id = self._score_leaves(trees, step, terms)
        used, pruned = self._prune(grown, tree_id)
        return replace(
            grown,
            parent=grown.parent[used],
            measurement=grown.measurement[used],
            score=grown.score[used],
            peak=grown.peak[used],
            node=grown.node[used],
            ancestry=grown.ancestry[used],
            confirmed=grown.confirmed[used],
            hypotheses=pruned,
        )

    def _score_leaves(
        self, trees: TrackTrees, step: Extension, terms: ScanTerms
    ) -> tuple[Branching, NDArray[np.int64]]:
        """Return the branching of every new leaf, before pruning, and each new leaf's tree."""
        parent, measurement = step.parent, step.measurement
        is_new_tree = parent == _NEW_TREE
        is_carried = measurement == _CARRIED
        is_branched = ~is_new_tree & ~is_carried
        # A branched leaf adds its hit or miss to its parent's score [1]; a carried one adds none.
        branched_rows = terms.rows(parent[is_branched])
        branched_measurement = measurement[is_branched]
        increment = np.zeros(parent.size)
        increment[is_branched] = terms.hit_or_miss[branched_rows, branched_measurement]
        # Index -1, a new tree's parent, reads an appended last entry.
        parent_score = np.append(trees.score, 0.0)[parent]
        parent_peak = np.append(trees.peak, 0.0)[parent]
        parent_node = np.append(trees.node, -1)[parent]
        parent_confirmed = np.append(is_confirmed(trees.bank.status), False)[parent]
        parent_tree_id = np.append(trees.bank.track_id, 0)[parent]
        parent_ancestry = _last_ancestors(trees.ancestry, self.n_scan_depth)[parent]
        score = np.where(is_new_tree, 0.0, parent_score + increment)
        peak = np.where(is_new_tree, 0.0, np.maximum(parent_peak, score))
        node = np.where(is_carried, parent_node, trees.next_node + np.arange(parent.size))
        stepped = np.column_stack([parent_ancestry[:, 1:], parent_node])
        ancestry = np.where(is_carried[:, None], parent_ancestry, stepped)
        ancestry[is_new_tree] = -1
        confirmed = parent_confirmed | (score >= self.confirm_score)
        # A new tree's placeholder ID, -1 - its measurement, is unique among the trees.
        tree_id = np.where(is_new_tree, -1 - np.maximum(measurement, 0), parent_tree_id)
        grown = Branching(
            parent,
            measurement,
            score,
            peak,
            node,
            ancestry,
            confirmed,
            step.hypotheses,
            trees.next_node + parent.size,
            step.n_priors,
            step.n_children,
        )
        return grown, tree_id

    def _prune(
        self, grown: Branching, tree_id: NDArray[np.int64]
    ) -> tuple[NDArray[np.bool_], GlobalHypotheses]:
        """Return which new leaves survive pruning, and the hypotheses over them [1] [4]."""
        pairs = grown.hypotheses
        # A branch fallen delete_drop below its peak leaves every hypothesis that held it.
        alive = grown.score[pairs.leaf] >= grown.peak[pairs.leaf] - self.delete_drop
        living = GlobalHypotheses(
            pairs.leaf[alive], pairs.hypothesis[alive], pairs.log_weight, pairs.cluster
        )
        # A hypothesis scores the sum of its leaves' track scores.
        living = replace(living, log_weight=living.sums(grown.score))
        ranked = collapse(living, self.k_best, "max")
        agrees = _n_scan(ranked, tree_id, grown.ancestry[:, 0])
        ranked = ranked.keep(agrees)
        used = ranked.held(grown.parent.size)
        pruned = split_clusters(ranked.drop(~used), tree_id[used], grown.score[used])
        return used, collapse(pruned, self.k_best, "max")


def _last_ancestors(ancestry: NDArray[np.int64], depth: int) -> NDArray[np.int64]:
    """Return each leaf's last ``depth`` ancestors, oldest first, and a last row of -1.

    Columns before a tree began read -1; the last row is read by a new tree's parent, -1.
    """
    n_leaves, width = ancestry.shape
    n_kept = min(width, depth)
    result = np.full((n_leaves + 1, depth), -1, dtype=np.int64)
    result[:n_leaves, depth - n_kept :] = ancestry[:, width - n_kept :]
    return result


def _n_scan(
    hypotheses: GlobalHypotheses, tree: NDArray[np.int64], decided: NDArray[np.int64]
) -> NDArray[np.bool_]:
    """Return the hypotheses that agree with their cluster's best on every decided branch.

    ``decided`` is each leaf's ancestor ``n_scan_depth`` scans back, -1 for a tree younger than
    that. A tree the best hypothesis lacks may appear elsewhere only while undecided.
    """
    in_best = hypotheses.held(len(tree), hypotheses.best())
    best_trees = tree[in_best].tolist()
    best_ancestors = decided[in_best].tolist()
    # Each tree's decided ancestor in the best; a tree the best lacks reads as undecided, -1.
    best_decision = dict(zip(best_trees, best_ancestors, strict=True))
    leaf_cluster = hypotheses.leaf_cluster(len(tree))
    decided_in_best = in_best & (decided >= 0)
    n_decided = Counter(leaf_cluster[decided_in_best].tolist())
    trees = tree.tolist()
    decisions = decided.tolist()
    labels = hypotheses.cluster.tolist()
    agrees = np.zeros(len(labels), dtype=bool)
    for index, leaves in enumerate(hypotheses.leaves_by_hypothesis()):
        held = leaves.tolist()
        wanted = [best_decision.get(trees[leaf], -1) for leaf in held]
        same_on_each = all(decisions[leaf] == want for leaf, want in zip(held, wanted, strict=True))
        n_shared = sum(want >= 0 for want in wanted)
        agrees[index] = same_on_each and n_shared == n_decided[labels[index]]
    return agrees
