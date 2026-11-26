r"""One scan's extension of the global hypotheses, for MHT and PMBM: cluster, rank and branch.

Read it beside docs/user-guide/07b-mht-in-the-code.md. :func:`extend` does the page's steps
Cluster, Rank and Branch, and the functions after it follow them in order, each with its
helpers: ``_cluster`` (Cluster), ``_rank`` (Rank, by Murty's method [1] [2]) and ``_branch``
(Branch). It takes :class:`ScanTerms`, the terms of Score the choices, and a :class:`Ranking`,
and returns an :class:`Extension`. Nothing here knows a track score, so PMBM
(:mod:`~radar_forge.tracking.pmbm`) extends its hypotheses here too.

References
----------
.. [1] K. G. Murty, "An algorithm for ranking all the assignments in order of increasing
       cost," *Operations Research*, vol. 16, no. 3, pp. 682-687, 1968.
.. [2] I. J. Cox and M. L. Miller, "On finding ranked assignments with application to
       multitarget tracking and motion correspondence," *IEEE Trans. Aerosp. Electron.
       Syst.*, vol. 31, no. 1, pp. 486-489, 1995.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cached_property
from typing import Final, Literal, NamedTuple

import numpy as np
from numpy.typing import NDArray

from radar_forge.tracking.association import murty_k_best
from radar_forge.tracking.global_hypotheses import GlobalHypotheses

__all__ = [
    "MEASUREMENT_IF_CARRIED",
    "MEASUREMENT_IF_MISS",
    "PARENT_IF_NEW_TREE",
    "Extension",
    "Ranking",
    "ScanTerms",
    "extend",
]

# The codes in an Extension's two index fields. A new leaf's measurement is a measurement's
# index, or a code: it missed, or the scan did not cover it. Its parent is an old leaf's index,
# or a code: it starts a tree. Both -1s read the entry appended last to a padded array: a miss
# reads ScanTerms.hit_or_miss's last column, the miss term; a new tree's parent the new tree's.
MEASUREMENT_IF_MISS: Final = -1
MEASUREMENT_IF_CARRIED: Final = -2
PARENT_IF_NEW_TREE: Final = -1


@dataclass(frozen=True, eq=False)
class ScanTerms:
    """One scan's gates and log-weight terms, over the covered leaves and the measurements.

    ``covered`` ``(n_leaves,)`` marks the covered leaves, which are the rows of the other arrays.
    ``cost``, ``in_gate`` and ``hit`` are ``(n_covered, n_meas)``; ``cost`` must rank
    assignments as their log weight does.
    ``miss`` ``(n_covered,)`` is a covered leaf's term when it takes no measurement.
    ``unassigned`` ``(n_meas,)`` is a measurement's term when no leaf takes it.
    ``may_start`` ``(n_meas,)`` marks the measurements that may start a tree.
    ``joining_leaves`` ``(n_covered,)`` marks the leaves whose gates join clusters; None, all.
    """

    covered: NDArray[np.bool_]
    cost: NDArray[np.float64]
    in_gate: NDArray[np.bool_]
    hit: NDArray[np.float64]
    miss: NDArray[np.float64]
    unassigned: NDArray[np.float64]
    may_start: NDArray[np.bool_]
    joining_leaves: NDArray[np.bool_] | None = None

    def rows(self, leaves: NDArray[np.intp]) -> NDArray[np.intp]:
        """Return the rows of the covered leaves among ``leaves``, in their order.

        A covered leaf's terms are on its row: its place among the covered leaves.
        """
        covered_leaves = leaves[self.covered[leaves]]
        return self._row_of_leaf[covered_leaves]

    @cached_property
    def _row_of_leaf(self) -> NDArray[np.intp]:
        """Return each leaf's row, meaningful for a covered leaf only."""
        return np.asarray(np.cumsum(self.covered) - 1, dtype=np.intp)

    @cached_property
    def joining_gate(self) -> NDArray[np.bool_]:
        """Return the gates that join clusters: the joining leaves', or every one."""
        if self.joining_leaves is None:
            return self.in_gate
        return self.in_gate & self.joining_leaves[:, None]

    @cached_property
    def in_joining_gate(self) -> NDArray[np.bool_]:
        """Return which measurements some joining gate holds."""
        return np.asarray(self.joining_gate.any(axis=0), dtype=bool)

    @cached_property
    def hit_or_miss(self) -> NDArray[np.float64]:
        """Return the log-weight terms ``(n_covered, n_meas + 1)``: each hit, then the miss.

        A miss's -1 reads the last column, the miss term.
        """
        return np.column_stack([self.hit, self.miss])


@dataclass(frozen=True)
class Ranking:
    r"""How each group's children are ranked by Murty's method [1] [2].

    A prior gives ``k_best`` children, or :math:`\lceil k w_j \rceil` under ``"weighted"``
    (PMBM), :math:`w_j` its share of the prior weight.
    A group, one cluster from then on, keeps its ``k_best`` heaviest children.
    A child lighter than ``min_share`` of its prior's heaviest is not ranked: weight pruning
    would drop it later anyway.
    """

    k_best: int
    non_assignment_cost: float
    per_prior: Literal["k_best", "weighted"] = "k_best"
    min_share: float = 0.0


@dataclass(frozen=True, eq=False)
class Extension:
    """One scan's new leaves and global hypotheses, before pruning.

    ``parent[i]`` is new leaf i's parent: an old leaf's index (not a node), or
    ``PARENT_IF_NEW_TREE``. ``measurement[i]`` is what it took: a measurement's index, or a code.
    So new leaf i is one of three: old leaf ``parent[i]`` carried unchanged, ``measurement[i]``
    ``MEASUREMENT_IF_CARRIED`` (-2); that leaf continued by ``measurement[i]``, or
    ``MEASUREMENT_IF_MISS`` (-1) for a miss; or a new tree on ``measurement[i]``, ``parent[i]``
    ``PARENT_IF_NEW_TREE`` (-1). Per group of clusters ranked, ``n_priors`` counts its priors
    and ``n_children`` the assignments Murty ranked from them.
    """

    parent: NDArray[np.intp]
    measurement: NDArray[np.intp]
    hypotheses: GlobalHypotheses
    n_priors: NDArray[np.int64]
    n_children: NDArray[np.int64]


def extend(hypotheses: GlobalHypotheses, terms: ScanTerms, ranking: Ranking) -> Extension:
    """Extend every cluster the scan covers by its k best children; carry the rest.

    Every covered leaf must be in a global hypothesis, or its gate would join no cluster.
    """
    covered_in_no_hypothesis = terms.covered & ~hypotheses.held(terms.covered.size)
    if covered_in_no_hypothesis.any():
        leaves = np.flatnonzero(covered_in_no_hypothesis)
        msg = f"need every covered leaf in a global hypothesis; leaves {leaves}."
        raise ValueError(msg)
    # Cluster and Rank decide, Branch acts. Each group is ranked alone; gating keeps them small.
    groups, set_aside = _cluster(hypotheses, terms)
    ranked_groups = [_rank(group, terms, ranking) for group in groups]
    return _branch(ranked_groups, set_aside, terms)


@dataclass(frozen=True, eq=False)
class _Prior:
    """A prior global hypothesis over some clusters: the leaves it holds, and its log weight."""

    leaves: NDArray[np.intp]
    log_weight: float


@dataclass(frozen=True, eq=False)
class _Cluster:
    """One cluster's priors, and the rows of its leaves the scan covers."""

    priors: list[_Prior]
    rows: NDArray[np.intp]


def _cluster(
    hypotheses: GlobalHypotheses, terms: ScanTerms
) -> tuple[list[list[_Cluster]], list[_Cluster]]:
    """Return the covered clusters in groups to rank together, and the clusters set aside."""
    clusters = _priors_by_cluster(hypotheses, terms)
    covered_clusters = [cluster for cluster in clusters if cluster.rows.size]
    set_aside = [cluster for cluster in clusters if not cluster.rows.size]
    return _cluster_groups(covered_clusters, terms), set_aside


def _priors_by_cluster(hypotheses: GlobalHypotheses, terms: ScanTerms) -> list[_Cluster]:
    """Return each cluster's priors and covered rows, in label order."""
    leaves_of = hypotheses.leaves_by_hypothesis()
    log_weight = hypotheses.log_weight.tolist()
    hypotheses_of = hypotheses.hypotheses_by_cluster()
    clusters = []
    for label in sorted(hypotheses_of):
        priors = [_Prior(leaves_of[index], log_weight[index]) for index in hypotheses_of[label]]
        leaves = np.unique(np.concatenate([prior.leaves for prior in priors]))
        clusters.append(_Cluster(priors, terms.rows(leaves)))
    return clusters


def _cluster_groups(clusters: list[_Cluster], terms: ScanTerms) -> list[list[_Cluster]]:
    """Return the clusters in groups: two clusters whose joining gates share a measurement.

    Sharing passes on, so a cluster that shares with any member joins the group.
    The groups come in the order of their first cluster, each listing its clusters in order.
    """
    measurements_of: list[list[int]] = []
    clusters_of: dict[int, list[int]] = {}
    for index, cluster in enumerate(clusters):
        cluster_gates = terms.joining_gate[cluster.rows]
        gated = np.flatnonzero(cluster_gates.any(axis=0)).tolist()
        measurements_of.append(gated)
        for measurement in gated:
            clusters_of.setdefault(measurement, []).append(index)
    groups: list[list[_Cluster]] = []
    placed: set[int] = set()
    for first in range(len(clusters)):
        if first in placed:
            continue
        # Grow the group by every cluster that shares a measurement with one already in it.
        member_indices, frontier = {first}, [first]
        while frontier:
            for measurement in measurements_of[frontier.pop()]:
                neighbours = set(clusters_of[measurement]) - member_indices
                member_indices |= neighbours
                frontier += neighbours
        placed |= member_indices
        groups.append([clusters[index] for index in sorted(member_indices)])
    return groups


@dataclass(frozen=True, eq=False)
class _Child:
    """One ranked assignment: its prior, each covered leaf's measurement or miss, its weight."""

    prior: _Prior
    taken: NDArray[np.intp]
    log_weight: float


@dataclass(frozen=True, eq=False)
class _RankedGroup:
    """One group's ranking: the measurements ranked, the priors and children counted, the kept."""

    measurements: NDArray[np.intp]
    n_priors: int
    n_children: int
    kept: list[_Child]


def _rank(group: list[_Cluster], terms: ScanTerms, ranking: Ranking) -> _RankedGroup:
    """Return a group's k best children: each joint prior's best, pooled and cut [1] [2]."""
    measurements = _group_measurements(group, terms)
    priors = _joint_priors(group, ranking.k_best)
    children = _ranked_children(priors, measurements, terms, ranking)
    kept = children[: ranking.k_best]
    return _RankedGroup(measurements, len(priors), len(children), kept)


def _group_measurements(group: list[_Cluster], terms: ScanTerms) -> NDArray[np.intp]:
    """Return the measurements a group ranks: those its leaves' joining gates hold.

    With ``joining_leaves`` set, also those its other leaves' gates hold and no joining gate
    does: two groups may each rank the same such measurement.
    """
    rows = np.concatenate([cluster.rows for cluster in group])
    ranked = terms.joining_gate[rows].any(axis=0)
    if terms.joining_leaves is not None:
        unlinked = terms.in_gate[rows].any(axis=0) & ~terms.in_joining_gate
        ranked |= unlinked
    return np.flatnonzero(ranked)


def _joint_priors(group: list[_Cluster], k_best: int) -> list[_Prior]:
    """Return the k heaviest joint priors, each taking one prior from every cluster of a group.

    Keeping the k heaviest after each cluster is exact: a joint prior outside the k heaviest
    over the first clusters stays outside them over all.
    """
    joint_priors = [_Prior(np.zeros(0, dtype=np.intp), 0.0)]
    for cluster in group:
        joint_priors = [
            _Prior(
                np.concatenate([joint_prior.leaves, prior.leaves]),
                joint_prior.log_weight + prior.log_weight,
            )
            for joint_prior in joint_priors
            for prior in cluster.priors
        ]
        joint_priors.sort(key=lambda joint_prior: -joint_prior.log_weight)
        joint_priors = joint_priors[:k_best]
    return joint_priors


def _ranked_children(
    priors: list[_Prior], measurements: NDArray[np.intp], terms: ScanTerms, ranking: Ranking
) -> list[_Child]:
    """Return the children Murty ranks from every prior, heaviest first [1] [2]."""
    prior_log_weight = np.array([prior.log_weight for prior in priors])
    share = np.exp(prior_log_weight - prior_log_weight.max())
    share /= share.sum()
    children: list[_Child] = []
    for prior, prior_share in zip(priors, share, strict=True):
        if ranking.per_prior == "k_best":
            n_wanted = ranking.k_best
        else:
            n_wanted = max(1, math.ceil(ranking.k_best * prior_share))
        children += _assignments(prior, measurements, terms, ranking, n_wanted)
    children.sort(key=lambda child: -child.log_weight)
    return children


def _assignments(
    prior: _Prior,
    measurements: NDArray[np.intp],
    terms: ScanTerms,
    ranking: Ranking,
    n_wanted: int,
) -> list[_Child]:
    """Return a prior's ``n_wanted`` best assignments of its covered leaves to ``measurements``."""
    rows = terms.rows(prior.leaves)
    max_gap = -math.log(ranking.min_share) if ranking.min_share > 0 else np.inf
    chosen_column, _ = murty_k_best(
        terms.cost[np.ix_(rows, measurements)],
        n_wanted,
        in_gate=terms.in_gate[np.ix_(rows, measurements)],
        non_assignment_cost=ranking.non_assignment_cost,
        max_gap=max_gap,
    )
    # Murty's -1, no column, reads the code appended last: a miss.
    measurement_of_column = np.append(measurements, MEASUREMENT_IF_MISS)
    taken = measurement_of_column[chosen_column]
    # A miss, -1, reads each padded array's last entry: the leaf's miss term, and no
    # measurement's unassigned term.
    leaf_terms = terms.hit_or_miss[rows[None, :], taken]
    unassigned_or_zero = np.append(terms.unassigned, 0.0)
    taken_unassigned = unassigned_or_zero[taken]
    # A child's weight is its prior's, its leaves' hits and misses, and the unassigned term of
    # each of the group's measurements no leaf took: the sum over all, less those taken.
    every_unassigned = terms.unassigned[measurements].sum()
    log_weight = (
        prior.log_weight + leaf_terms.sum(axis=1) + every_unassigned - taken_unassigned.sum(axis=1)
    )
    return [
        _Child(prior, child_taken, weight)
        for child_taken, weight in zip(taken, log_weight.tolist(), strict=True)
    ]


class _NewLeaf(NamedTuple):
    """A leaf of the new scan: its parent leaf's index and what it took, a measurement or a code."""

    parent_leaf: int
    taken: int


@dataclass(frozen=True, eq=False)
class _NewHypothesis:
    """A global hypothesis of the new scan: the new leaves it holds, and its log weight."""

    leaves: list[_NewLeaf]
    log_weight: float


def _branch(
    ranked_groups: list[_RankedGroup], set_aside: list[_Cluster], terms: ScanTerms
) -> Extension:
    """Return the new hypotheses, cluster by cluster, over new leaves each made once.

    The clusters come in order: each group's kept children, the set-aside clusters carried,
    then each lone measurement's new tree.
    """
    new_clusters: list[list[_NewHypothesis]] = []
    for ranked_group in ranked_groups:
        # With joining_leaves None, a child starts a tree on each may_start measurement it leaves;
        # with it set, none does, and a measurement in no joining gate starts alone, below.
        may_start_in_child: list[int] = []
        if terms.joining_leaves is None:
            measurements = ranked_group.measurements
            group_may_start = terms.may_start[measurements]
            may_start_in_child = measurements[group_may_start].tolist()
        children = ranked_group.kept
        new_hypotheses = [_branch_child(child, may_start_in_child, terms) for child in children]
        new_clusters.append(new_hypotheses)
    for cluster in set_aside:
        new_clusters.append([_carry_prior(prior) for prior in cluster.priors])
    lone = _lone_measurements(ranked_groups, terms)
    for measurement, log_weight in zip(lone.tolist(), terms.unassigned[lone].tolist(), strict=True):
        lone_tree = _NewLeaf(PARENT_IF_NEW_TREE, measurement)
        new_clusters.append([_NewHypothesis([lone_tree], log_weight)])
    n_priors = [ranked_group.n_priors for ranked_group in ranked_groups]
    n_children = [ranked_group.n_children for ranked_group in ranked_groups]
    return _extension(new_clusters, n_priors, n_children)


def _branch_child(child: _Child, may_start_in_child: list[int], terms: ScanTerms) -> _NewHypothesis:
    """Return a child as a new hypothesis: each covered leaf continued, each other one carried.

    Each ``may_start_in_child`` measurement the child leaves starts a new tree in it.
    """
    leaves = child.prior.leaves
    is_covered = terms.covered[leaves]
    covered_leaves = leaves[is_covered].tolist()
    uncovered_leaves = leaves[~is_covered].tolist()
    taken = child.taken.tolist()
    started = [measurement for measurement in may_start_in_child if measurement not in taken]
    new_leaves = [_NewLeaf(leaf, code) for leaf, code in zip(covered_leaves, taken, strict=True)]
    new_leaves += [_NewLeaf(leaf, MEASUREMENT_IF_CARRIED) for leaf in uncovered_leaves]
    new_leaves += [_NewLeaf(PARENT_IF_NEW_TREE, measurement) for measurement in started]
    return _NewHypothesis(new_leaves, child.log_weight)


def _carry_prior(prior: _Prior) -> _NewHypothesis:
    """Return a prior the scan did not touch as a new hypothesis, its leaves carried."""
    new_leaves = [_NewLeaf(leaf, MEASUREMENT_IF_CARRIED) for leaf in prior.leaves.tolist()]
    return _NewHypothesis(new_leaves, prior.log_weight)


def _lone_measurements(ranked_groups: list[_RankedGroup], terms: ScanTerms) -> NDArray[np.intp]:
    """Return the measurements that start a tree alone, in a cluster of their own.

    Each may start a tree, lies in no joining gate and is taken by no group's best child.
    """
    # A measurement a group's best child took is that child's: it does not also start a tree.
    taken_by_a_best = np.zeros(terms.may_start.size, dtype=bool)
    for ranked_group in ranked_groups:
        best_taken = ranked_group.kept[0].taken
        best_measurements = best_taken[best_taken != MEASUREMENT_IF_MISS]
        taken_by_a_best[best_measurements] = True
    return np.flatnonzero(~terms.in_joining_gate & terms.may_start & ~taken_by_a_best)


def _extension(
    new_clusters: list[list[_NewHypothesis]], n_priors: list[int], n_children: list[int]
) -> Extension:
    """Return the new hypotheses as pairs over numbered new leaves, each cluster labelled in turn.

    A new leaf that several hypotheses hold is numbered once.
    """
    every_new_leaf = {
        new_leaf
        for cluster_hypotheses in new_clusters
        for hypothesis in cluster_hypotheses
        for new_leaf in hypothesis.leaves
    }
    numbered = sorted(every_new_leaf, key=_numbering_order)
    index_of_leaf = {new_leaf: index for index, new_leaf in enumerate(numbered)}
    pair_leaf: list[int] = []
    pair_hypothesis: list[int] = []
    log_weight: list[float] = []
    cluster: list[int] = []
    for label, cluster_hypotheses in enumerate(new_clusters):
        for hypothesis in cluster_hypotheses:
            hypothesis_index = len(log_weight)
            pair_leaf += [index_of_leaf[new_leaf] for new_leaf in hypothesis.leaves]
            pair_hypothesis += [hypothesis_index] * len(hypothesis.leaves)
            log_weight.append(hypothesis.log_weight)
            cluster.append(label)
    hypotheses = GlobalHypotheses(
        np.array(pair_leaf, dtype=np.intp),
        np.array(pair_hypothesis, dtype=np.intp),
        np.array(log_weight, dtype=np.float64),
        np.array(cluster, dtype=np.int64),
    )
    return Extension(
        np.array([new_leaf.parent_leaf for new_leaf in numbered], dtype=np.intp),
        np.array([new_leaf.taken for new_leaf in numbered], dtype=np.intp),
        hypotheses,
        np.array(n_priors, dtype=np.int64),
        np.array(n_children, dtype=np.int64),
    )


def _numbering_order(new_leaf: _NewLeaf) -> tuple[bool, int, int]:
    """Return a new leaf's place: by old leaf, then what it took; new trees last, by measurement."""
    starts_a_tree = new_leaf.parent_leaf == PARENT_IF_NEW_TREE
    return (starts_a_tree, new_leaf.parent_leaf, new_leaf.taken)
