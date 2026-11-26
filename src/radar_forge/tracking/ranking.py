r"""Ranking one scan's assignments, group by group of clusters, for MHT and PMBM.

:class:`ScanTerms` and :class:`Ranking` are what :func:`~radar_forge.tracking.hypotheses.extend`
takes. It groups the clusters whose joining gates hold a common measurement, takes each group's
``k_best`` heaviest joint priors, and ranks each prior's children by Murty's method [1] [2].
The helpers it calls are private, by their leading underscore.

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
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from radar_forge.tracking.association import murty_k_best

__all__ = ["Ranking", "ScanTerms"]

# A new leaf's codes in hypotheses.Extension: its measurement is _MISS when it took none and
# _CARRIED when the scan did not cover it; its parent is _NEW_TREE when it starts a tree. They
# live here, not beside Extension, because hypotheses imports this module.
_MISS, _CARRIED, _NEW_TREE = -1, -2, -1


@dataclass(frozen=True, eq=False)
class ScanTerms:
    """One scan's gates and log-weight terms, over the covered leaves and the measurements.

    ``covered`` ``(n_leaves,)`` marks the covered leaves, which are the rows of the other arrays.
    ``cost``, ``in_gate`` and ``hit`` are ``(n_covered, n_meas)``; ``cost`` must rank
    assignments as their log weight does.
    ``miss`` ``(n_covered,)`` is a covered leaf's term when it takes no measurement.
    ``unassigned`` ``(n_meas,)`` is a measurement's term when no leaf takes it.
    ``may_start`` ``(n_meas,)`` marks the measurements that may start a tree.
    ``linking`` ``(n_covered,)`` marks the leaves whose gates join clusters; None, every leaf.
    """

    covered: NDArray[np.bool_]
    cost: NDArray[np.float64]
    in_gate: NDArray[np.bool_]
    hit: NDArray[np.float64]
    miss: NDArray[np.float64]
    unassigned: NDArray[np.float64]
    may_start: NDArray[np.bool_]
    linking: NDArray[np.bool_] | None = None

    def rows(self, leaves: NDArray[np.intp]) -> NDArray[np.intp]:
        """Return the rows of the covered leaves among ``leaves``, in their order."""
        covered_leaves = leaves[self.covered[leaves]]
        return self._row_of_leaf[covered_leaves]

    @cached_property
    def _row_of_leaf(self) -> NDArray[np.intp]:
        """Return each leaf's row, meaningful for a covered leaf only."""
        return np.asarray(np.cumsum(self.covered) - 1, dtype=np.intp)

    @cached_property
    def joining_gate(self) -> NDArray[np.bool_]:
        """Return the gates that join clusters: the linking leaves', or every one."""
        if self.linking is None:
            return self.in_gate
        return self.in_gate & self.linking[:, None]

    @cached_property
    def in_joining_gate(self) -> NDArray[np.bool_]:
        """Return which measurements some joining gate holds."""
        return np.asarray(self.joining_gate.any(axis=0), dtype=bool)

    @cached_property
    def hit_or_miss(self) -> NDArray[np.float64]:
        """Return ``hit`` with ``miss`` as a last column, which a miss's index -1 reads."""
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
class _Prior:
    """A prior global hypothesis over some clusters: the leaves it holds, and its log weight."""

    leaves: NDArray[np.intp]
    log_weight: float


@dataclass(frozen=True, eq=False)
class _Cluster:
    """One cluster's priors, and the rows of its leaves the scan covers."""

    priors: list[_Prior]
    rows: NDArray[np.intp]


@dataclass(frozen=True, eq=False)
class _Child:
    """One ranked assignment: its prior, each covered leaf's measurement or _MISS, its weight."""

    prior: _Prior
    taken: NDArray[np.intp]
    log_weight: float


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
        group, frontier = {first}, [first]
        while frontier:
            for measurement in measurements_of[frontier.pop()]:
                neighbours = set(clusters_of[measurement]) - group
                group |= neighbours
                frontier += neighbours
        placed |= group
        groups.append([clusters[index] for index in sorted(group)])
    return groups


def _group_measurements(group: list[_Cluster], terms: ScanTerms) -> NDArray[np.intp]:
    """Return the measurements a group ranks: those its leaves' joining gates hold.

    With ``linking`` set, also those its other leaves' gates hold and no joining gate does.
    """
    rows = np.concatenate([cluster.rows for cluster in group])
    ranked = terms.joining_gate[rows].any(axis=0)
    if terms.linking is not None:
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
            k = ranking.k_best
        else:
            k = max(1, math.ceil(ranking.k_best * prior_share))
        children += _assignments(prior, measurements, terms, ranking, k)
    children.sort(key=lambda child: -child.log_weight)
    return children


def _assignments(
    prior: _Prior, measurements: NDArray[np.intp], terms: ScanTerms, ranking: Ranking, k: int
) -> list[_Child]:
    """Return a prior's k best assignments of its covered leaves to ``measurements``."""
    rows = terms.rows(prior.leaves)
    max_gap = -math.log(ranking.min_share) if ranking.min_share > 0 else np.inf
    chosen, _ = murty_k_best(
        terms.cost[np.ix_(rows, measurements)],
        k,
        in_gate=terms.in_gate[np.ix_(rows, measurements)],
        non_assignment_cost=ranking.non_assignment_cost,
        max_gap=max_gap,
    )
    # Murty's -1, no measurement, reads the last entry of each padded array: a miss, none used.
    measurement_or_miss = np.append(measurements, _MISS)
    unassigned_or_zero = np.append(terms.unassigned, 0.0)
    taken = measurement_or_miss[chosen]
    leaf_terms = terms.hit_or_miss[rows[None, :], taken]
    taken_unassigned = unassigned_or_zero[taken]
    every_unassigned = terms.unassigned[measurements].sum()
    log_weight = (
        prior.log_weight + leaf_terms.sum(axis=1) + every_unassigned - taken_unassigned.sum(axis=1)
    )
    return [
        _Child(prior, row_taken, weight)
        for row_taken, weight in zip(taken, log_weight.tolist(), strict=True)
    ]
