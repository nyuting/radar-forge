r"""Track-oriented MHT: defer data association over trees of candidate measurement histories.

Read it beside docs/user-guide/07b-mht-in-the-code.md. :class:`TrackOrientedMHT` is the
associator a :class:`~radar_forge.tracking.tracker.Tracker` asks for a :class:`Branching`; its
:meth:`~TrackOrientedMHT.hypothesise` runs the page's steps from Score the choices to Prune,
and the functions after it follow them in order: ``_score_choices`` (Score the choices, by
Blackman's track score [1]); Cluster, Rank (Murty's ranked assignments [2] [3]) and Branch
are :func:`~radar_forge.tracking.extension.extend`, shared with PMBM; ``_add_up_scores`` (Add up
the scores); ``_prune`` (Prune, with Kurien's N-scan [4]), whose two functions
:func:`~radar_forge.tracking.global_hypotheses.collapse` and
:func:`~radar_forge.tracking.global_hypotheses.split_clusters` PMBM calls too.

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
from typing import Final, Protocol, TypeVar

import numpy as np
from numpy.typing import ArrayLike, NDArray

from radar_forge.tracking.association import (
    Assignment,
    global_nearest_neighbour,
    non_assignment_cost,
)
from radar_forge.tracking.bank import TrackBank, is_confirmed
from radar_forge.tracking.extension import (
    MEASUREMENT_IF_CARRIED,
    PARENT_IF_NEW_TREE,
    Extension,
    Ranking,
    ScanTerms,
    extend,
)
from radar_forge.tracking.global_hypotheses import GlobalHypotheses, collapse, split_clusters
from radar_forge.tracking.motion import CoordinateLayout

__all__ = [
    "CONFIRM_SCORE",
    "DELETE_DROP",
    "Branching",
    "Hypothesiser",
    "TrackOrientedMHT",
    "TrackTrees",
]

# Wald's sequential test at alpha = 1e-4 (false track) and beta = 0.1 (lost target): confirm at
# ln((1 - beta)/alpha) = 9.1050, and delete a branch fallen -ln(beta/(1 - alpha)) = 2.3025.
CONFIRM_SCORE = math.log((1 - 0.1) / 1e-4)
DELETE_DROP = -math.log(0.1 / (1 - 1e-4))

# An ancestry entry before a tree began, and a new tree's parent's node: there is none. Node
# numbers count up from 0, so no node has it.
_NO_NODE: Final = -1

_Entry = TypeVar("_Entry", bound=np.generic)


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
        """Return these trees plus a new tree for each row of ``roots``, scored ``score``.

        Each new tree is one leaf in a cluster of its own: a cue's, from ``Tracker.seed``.
        """
        n_new, width = roots.n_tracks, self.ancestry.shape[1]
        return TrackTrees(
            self.bank.join(roots),
            np.concatenate([self.score, np.full(n_new, score)]),
            np.concatenate([self.peak, np.full(n_new, score)]),
            np.concatenate([self.node, self.next_node + np.arange(n_new, dtype=np.int64)]),
            np.concatenate([self.ancestry, np.full((n_new, width), _NO_NODE, dtype=np.int64)]),
            self.hypotheses.plant(self.bank.n_tracks, n_new, score),
            self.next_node + n_new,
        )


@dataclass(frozen=True, eq=False)
class Branching:
    """One scan of MHT: the new leaves, where each came from, and their new columns.

    ``parent`` is each new leaf's parent leaf, an old leaf's index (not a node), and
    ``measurement`` what it took, a measurement's index or a code, as in
    :class:`~radar_forge.tracking.extension.Extension`; ``confirmed`` is whether a leaf's branch
    has reached the confirmation score; ``n_priors`` and ``n_children`` per group of clusters
    are what Murty ranked.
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
        """Return the trees whose leaves are ``bank``'s rows, in this branching's order.

        Update and report: ``bank`` is the surviving leaves, which the Tracker has updated.
        """
        return TrackTrees(
            bank, self.score, self.peak, self.node, self.ancestry, self.hypotheses, self.next_node
        )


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

    def hypothesise(
        self,
        trees: TrackTrees,
        covered: NDArray[np.bool_],
        log_likelihood: NDArray[np.float64],
        in_gate: NDArray[np.bool_],
        *,
        clutter_density: NDArray[np.float64],
        may_start: NDArray[np.bool_],
        joining_leaves: NDArray[np.bool_] | None = None,
    ) -> Branching:
        """Branch every covered leaf, rank each cluster's hypotheses, and prune; never prints.

        ``log_likelihood`` (ln g) and ``in_gate`` are ``(n_covered, n_meas)`` over the covered
        leaves, ``clutter_density`` λ per measurement, ``may_start`` where a new tree may start,
        ``joining_leaves`` the covered leaves whose gates join clusters (None: all).
        """
        terms = self._score_choices(
            covered, log_likelihood, in_gate, clutter_density, may_start, joining_leaves
        )
        ranking = Ranking(self.k_best, self.non_assignment_cost)
        extension = extend(trees.hypotheses, terms, ranking)
        unpruned = _add_up_scores(trees, extension, terms, self.n_scan_depth, self.confirm_score)
        return _prune(trees, unpruned, self.delete_drop, self.k_best)

    def _score_choices(
        self,
        covered: NDArray[np.bool_],
        log_likelihood: NDArray[np.float64],
        in_gate: NDArray[np.bool_],
        clutter_density: NDArray[np.float64],
        may_start: NDArray[np.bool_],
        joining_leaves: NDArray[np.bool_] | None,
    ) -> ScanTerms:
        r"""Return each gated pair's hit :math:`\ln(P_D g / \lambda)` and each miss term [1]."""
        p_d, p_g = self.detection_probability, self.gate_probability
        log_lambda = np.log(clutter_density)[None, :]
        log_g_over_lambda = np.where(in_gate, log_likelihood - log_lambda, -np.inf)
        return ScanTerms(
            covered,
            cost=np.where(in_gate, -log_g_over_lambda, np.inf),
            in_gate=in_gate,
            hit=math.log(p_d) + log_g_over_lambda,
            miss=np.full(len(log_g_over_lambda), math.log(1 - p_d * p_g)),
            unassigned=np.zeros(len(may_start)),
            may_start=may_start,
            joining_leaves=joining_leaves,
        )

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


def _add_up_scores(
    trees: TrackTrees,
    extension: Extension,
    terms: ScanTerms,
    n_scan_depth: int,
    confirm_score: float,
) -> Branching:
    """Return every new leaf's score, peak, confirmation, node and ancestry, before pruning [1]."""
    parent_leaf, taken = extension.parent, extension.measurement
    is_new_tree = parent_leaf == PARENT_IF_NEW_TREE
    is_carried = taken == MEASUREMENT_IF_CARRIED
    is_branched = ~is_new_tree & ~is_carried
    hit_or_miss_term = _hit_or_miss_term(terms, parent_leaf, taken, is_branched)
    parent_score = _from_parent(trees.score, parent_leaf, new_tree=0.0)
    parent_peak = _from_parent(trees.peak, parent_leaf, new_tree=0.0)
    parent_confirmed = _from_parent(is_confirmed(trees.bank.status), parent_leaf, new_tree=False)
    parent_node = _from_parent(trees.node, parent_leaf, new_tree=_NO_NODE)
    parent_ancestry = _parent_ancestry(trees.ancestry, parent_leaf, n_scan_depth)
    # The track score gains its hit or its miss here [1]; a new tree starts at 0.
    score = np.where(is_new_tree, 0.0, parent_score + hit_or_miss_term)
    peak = np.where(is_new_tree, 0.0, np.maximum(parent_peak, score))
    confirmed = parent_confirmed | (score >= confirm_score)
    # A carried leaf keeps its parent's node and ancestry; every other leaf is a new node.
    node = np.where(is_carried, parent_node, trees.next_node + np.arange(parent_leaf.size))
    # A branched leaf's ancestry drops its parent's oldest node and appends its parent's node.
    shifted = np.column_stack([parent_ancestry[:, 1:], parent_node])
    ancestry = np.where(is_carried[:, None], parent_ancestry, shifted)
    ancestry[is_new_tree] = _NO_NODE
    return Branching(
        parent_leaf,
        taken,
        score,
        peak,
        node,
        ancestry,
        confirmed,
        extension.hypotheses,
        trees.next_node + parent_leaf.size,
        extension.n_priors,
        extension.n_children,
    )


def _hit_or_miss_term(
    terms: ScanTerms,
    parent_leaf: NDArray[np.intp],
    taken: NDArray[np.intp],
    is_branched: NDArray[np.bool_],
) -> NDArray[np.float64]:
    """Return what each new leaf adds to its parent's score: its hit or its miss, else 0."""
    branched_rows = terms.rows(parent_leaf[is_branched])
    branched_taken = taken[is_branched]
    term = np.zeros(parent_leaf.size)
    # A miss, MEASUREMENT_IF_MISS (-1), reads hit_or_miss's last column: the miss term.
    term[is_branched] = terms.hit_or_miss[branched_rows, branched_taken]
    return term


def _from_parent(
    column: NDArray[_Entry], parent_leaf: NDArray[np.intp], new_tree: float
) -> NDArray[_Entry]:
    """Return each new leaf's parent's entry of ``column``, or ``new_tree`` for a new tree."""
    # A new tree's parent, -1, reads the entry appended last.
    return np.append(column, new_tree)[parent_leaf]


def _parent_ancestry(
    ancestry: NDArray[np.int64], parent_leaf: NDArray[np.intp], depth: int
) -> NDArray[np.int64]:
    """Return each new leaf's parent's last ``depth`` nodes, oldest first; a new tree's none.

    An ancestry narrower than ``depth`` (none on the first scan) reads _NO_NODE in its place.
    """
    n_leaves, width = ancestry.shape
    n_kept = min(width, depth)
    padded = np.full((n_leaves + 1, depth), _NO_NODE, dtype=np.int64)
    padded[:n_leaves, depth - n_kept :] = ancestry[:, width - n_kept :]
    # A new tree's parent, -1, reads the last row, all _NO_NODE.
    return padded[parent_leaf]


def _prune(trees: TrackTrees, unpruned: Branching, delete_drop: float, k_best: int) -> Branching:
    """Return the branching after the five cuts of the page's step Prune, in order [1] [4].

    Delete, keep the best (``collapse``), N-scan, split, keep the best again (``collapse``).
    """
    leaf_tree_id = _tree_ids(trees, unpruned)
    node_n_scans_back = unpruned.ancestry[:, 0]
    hypotheses = _delete(unpruned, delete_drop)
    hypotheses = collapse(hypotheses, k_best, merge="max")
    hypotheses = _n_scan(hypotheses, leaf_tree_id, node_n_scans_back)
    survives, hypotheses = _split(hypotheses, leaf_tree_id, unpruned.score)
    hypotheses = collapse(hypotheses, k_best, merge="max")
    return replace(
        unpruned,
        parent=unpruned.parent[survives],
        measurement=unpruned.measurement[survives],
        score=unpruned.score[survives],
        peak=unpruned.peak[survives],
        node=unpruned.node[survives],
        ancestry=unpruned.ancestry[survives],
        confirmed=unpruned.confirmed[survives],
        hypotheses=hypotheses,
    )


def _tree_ids(trees: TrackTrees, unpruned: Branching) -> NDArray[np.int64]:
    """Return each new leaf's tree ID; a new tree's is a placeholder, -1 minus its measurement."""
    is_new_tree = unpruned.parent == PARENT_IF_NEW_TREE
    parent_tree_id = _from_parent(trees.bank.track_id, unpruned.parent, new_tree=0)
    # Unique among new trees, and no real tree's: the Tracker numbers trees from 1
    # (Tracker._next_track_id), and gives a new tree its ID only after pruning.
    placeholder_id = -1 - unpruned.measurement
    return np.where(is_new_tree, placeholder_id, parent_tree_id)


def _delete(unpruned: Branching, delete_drop: float) -> GlobalHypotheses:
    """Return the hypotheses without each leaf fallen ``delete_drop`` below its branch's peak.

    Each hypothesis is then re-scored: the sum of the scores of the leaves it still holds [1].
    """
    hypotheses = unpruned.hypotheses
    pair_score = unpruned.score[hypotheses.leaf]
    pair_peak = unpruned.peak[hypotheses.leaf]
    alive = pair_score >= pair_peak - delete_drop
    living = GlobalHypotheses(
        hypotheses.leaf[alive],
        hypotheses.hypothesis[alive],
        hypotheses.log_weight,
        hypotheses.cluster,
    )
    return replace(living, log_weight=living.sums(unpruned.score))


def _n_scan(
    hypotheses: GlobalHypotheses,
    leaf_tree_id: NDArray[np.int64],
    node_n_scans_back: NDArray[np.int64],
) -> GlobalHypotheses:
    """Return the hypotheses that agree with their cluster's best on every decided tree [4].

    A tree is decided once ``n_scan_depth`` scans old; ``node_n_scans_back``, each leaf's node
    then, is _NO_NODE for a younger tree. A tree the best lacks may appear elsewhere only
    while undecided.
    """
    n_leaves = len(leaf_tree_id)
    in_best = hypotheses.held(n_leaves, hypotheses.best())
    best_trees = leaf_tree_id[in_best].tolist()
    best_nodes = node_n_scans_back[in_best].tolist()
    best_node_of_tree = dict(zip(best_trees, best_nodes, strict=True))
    leaf_cluster = hypotheses.leaf_cluster(n_leaves)
    decided_in_best = in_best & (node_n_scans_back != _NO_NODE)
    n_decided_in_best = Counter(leaf_cluster[decided_in_best].tolist())
    tree_of_leaf = leaf_tree_id.tolist()
    node_of_leaf = node_n_scans_back.tolist()
    labels = hypotheses.cluster.tolist()
    leaves_of = [leaves.tolist() for leaves in hypotheses.leaves_by_hypothesis()]
    agrees = np.zeros(len(labels), dtype=bool)
    for hypothesis, leaves in enumerate(leaves_of):
        # The best's node on each leaf's tree; a tree the best lacks reads as undecided.
        wanted = [best_node_of_tree.get(tree_of_leaf[leaf], _NO_NODE) for leaf in leaves]
        same_nodes = all(
            node_of_leaf[leaf] == node for leaf, node in zip(leaves, wanted, strict=True)
        )
        # same_nodes checks only the trees it holds; equal counts mean it also lacks none of
        # the decided trees the best holds.
        n_decided = sum(node != _NO_NODE for node in wanted)
        agrees[hypothesis] = same_nodes and n_decided == n_decided_in_best[labels[hypothesis]]
    return hypotheses.keep(agrees)


def _split(
    hypotheses: GlobalHypotheses, leaf_tree_id: NDArray[np.int64], score: NDArray[np.float64]
) -> tuple[NDArray[np.bool_], GlobalHypotheses]:
    """Return which new leaves some hypothesis holds, and the hypotheses over them alone.

    Each settled tree's leaf moves to a cluster of its own, its score with it.
    """
    survives = hypotheses.held(leaf_tree_id.size)
    over_survivors = hypotheses.drop(~survives)
    return survives, split_clusters(over_survivors, leaf_tree_id[survives], score[survives])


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
        joining_leaves: NDArray[np.bool_] | None = None,
    ) -> Branching:
        """Return one scan's branching of the covered leaves."""
        ...
