"""Global hypotheses held as pairs over the leaves, and the two functions MHT and PMBM prune with.

Read it beside docs/user-guide/13b-mht-in-the-code.md ("Why the data has its shape"). A pair is
one hypothesis holding one leaf. A leaf lies only in its own cluster's hypotheses, at most
``k_best``, so the pairs grow with the leaves, not with leaves times hypotheses (tracker-001's
D29). In the page's step Prune, :func:`collapse` makes the cuts "keep the best" and
:func:`split_clusters` the cut "split"; PMBM (:mod:`~radar_forge.tracking.pmbm`) calls both too
(D30). Nothing here knows a track score: a hypothesis's ``log_weight`` is MHT's score or PMBM's
log weight.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = ["GlobalHypotheses", "collapse", "split_clusters"]


@dataclass(frozen=True, eq=False)
class GlobalHypotheses:
    """Global hypotheses over leaves, held as pairs: hypothesis ``hypothesis[i]`` holds ``leaf[i]``.

    A leaf two hypotheses hold is two pairs. ``log_weight`` is each hypothesis's summed score
    (MHT) or log weight (PMBM), ``cluster`` its cluster's label; every leaf lies in the
    hypotheses of one cluster.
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
        hypotheses_of = self.hypotheses_by_cluster()
        best = []
        for label in sorted(hypotheses_of):
            # max returns the first of equal weights.
            best.append(max(hypotheses_of[label], key=lambda index: log_weight[index]))
        return np.array(best, dtype=np.intp)

    def hypotheses_by_cluster(self) -> dict[int, list[int]]:
        """Return each cluster label's hypotheses, as indices in order."""
        return _indices_by_label(self.cluster)

    def held(self, n_leaves: int, hypothesis_indices: ArrayLike | None = None) -> NDArray[np.bool_]:
        """Return a mask of the leaves some hypothesis holds, of all or of those indices only."""
        if hypothesis_indices is None:
            held_leaves = self.leaf
        else:
            held_leaves = self.leaf[np.isin(self.hypothesis, hypothesis_indices)]
        result = np.zeros(n_leaves, dtype=bool)
        result[held_leaves] = True
        return result

    def leaves_by_hypothesis(self) -> list[NDArray[np.intp]]:
        """Return the leaves each hypothesis holds, in the order the pairs list them."""
        leaves_of: list[list[int]] = [[] for _ in range(self.cluster.size)]
        # The bookkeeping runs on Python ints from .tolist(): lists and dicts take them fastest.
        for leaf, hypothesis in zip(self.leaf.tolist(), self.hypothesis.tolist(), strict=True):
            leaves_of[hypothesis].append(leaf)
        return [np.array(leaves, dtype=np.intp) for leaves in leaves_of]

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

    def keep(self, is_kept: NDArray[np.bool_]) -> GlobalHypotheses:
        """Return the hypotheses ``is_kept`` marks, a mask over hypotheses, renumbered in order."""
        renumbered = np.cumsum(is_kept) - 1
        kept_pairs = is_kept[self.hypothesis]
        return GlobalHypotheses(
            self.leaf[kept_pairs],
            renumbered[self.hypothesis[kept_pairs]],
            self.log_weight[is_kept],
            self.cluster[is_kept],
        )

    def drop(self, is_dropped: NDArray[np.bool_]) -> GlobalHypotheses:
        """Return the hypotheses without the leaves ``is_dropped`` marks, a mask over leaves.

        The leaves left are renumbered in order; every hypothesis stays.
        """
        renumbered = np.cumsum(~is_dropped) - 1
        kept_pairs = ~is_dropped[self.leaf]
        leaf = renumbered[self.leaf[kept_pairs]].astype(np.intp)
        return GlobalHypotheses(leaf, self.hypothesis[kept_pairs], self.log_weight, self.cluster)

    def plant(self, n_leaves: int, n_new: int, log_weight: float) -> GlobalHypotheses:
        """Return these hypotheses plus ``n_new`` new leaves, each a cluster of its own.

        The new leaves are numbered from ``n_leaves``; each is a tree's first leaf, as a cue's.
        """
        new_leaves = n_leaves + np.arange(n_new, dtype=np.intp)
        return self.with_own_clusters(new_leaves, np.full(n_new, log_weight))

    def with_own_clusters(
        self, leaves: NDArray[np.intp], log_weight: NDArray[np.float64]
    ) -> GlobalHypotheses:
        """Return these hypotheses plus one holding each of ``leaves``, in a cluster of its own."""
        new_index = np.arange(leaves.size, dtype=np.intp)
        first_label = int(self.cluster.max(initial=-1)) + 1
        return GlobalHypotheses(
            np.concatenate([self.leaf, leaves]),
            np.concatenate([self.hypothesis, self.cluster.size + new_index]),
            np.concatenate([self.log_weight, log_weight]),
            np.concatenate([self.cluster, first_label + new_index.astype(np.int64)]),
        )


def _indices_by_label(labels: NDArray[np.int64]) -> dict[int, list[int]]:
    """Return the indices holding each label, in order."""
    indices_of_label: dict[int, list[int]] = {}
    for index, label in enumerate(labels.tolist()):
        indices_of_label.setdefault(label, []).append(index)
    return indices_of_label


def collapse(
    hypotheses: GlobalHypotheses, k_best: int, merge: Literal["max", "sum"]
) -> GlobalHypotheses:
    """Merge hypotheses holding the same leaves, keep each cluster's k best, drop empty clusters.

    Duplicates keep their best weight (``"max"``, a score: MHT) or add (``"sum"``, a
    probability: PMBM). Each distinct hypothesis is kept as its first copy.
    """
    if not hypotheses.cluster.size:
        return hypotheses
    # Number each distinct (cluster, leaves) in the order it first appears.
    labels = hypotheses.cluster.tolist()
    index_of_distinct: dict[tuple[int, tuple[int, ...]], int] = {}
    distinct_index = np.zeros(len(labels), dtype=np.intp)
    for hypothesis, leaves in enumerate(hypotheses.leaves_by_hypothesis()):
        cluster_and_leaves = (labels[hypothesis], tuple(sorted(leaves.tolist())))
        distinct_index[hypothesis] = index_of_distinct.setdefault(
            cluster_and_leaves, len(index_of_distinct)
        )
    distinct_weight = np.full(len(index_of_distinct), -np.inf)
    if merge == "max":
        np.maximum.at(distinct_weight, distinct_index, hypotheses.log_weight)
    else:
        np.logaddexp.at(distinct_weight, distinct_index, hypotheses.log_weight)
    _, first_copy = np.unique(distinct_index, return_index=True)
    distinct_cluster = hypotheses.cluster[first_copy]
    # A cluster whose hypotheses hold no leaf at all has nothing left to say.
    pair_cluster = hypotheses.cluster[hypotheses.hypothesis]
    in_a_cluster_with_leaves = np.isin(distinct_cluster, pair_cluster)
    heaviest = _k_heaviest(distinct_weight, distinct_cluster, k_best)
    kept_distinct = heaviest & in_a_cluster_with_leaves
    kept_copies = first_copy[kept_distinct]
    is_kept = np.zeros(distinct_index.size, dtype=bool)
    is_kept[kept_copies] = True
    merged = replace(hypotheses, log_weight=distinct_weight[distinct_index])
    return merged.keep(is_kept)


def _k_heaviest(
    weight: NDArray[np.float64], cluster: NDArray[np.int64], k_best: int
) -> NDArray[np.bool_]:
    """Return which hypotheses are among the k heaviest of their cluster, earlier on a tie."""
    weights = weight.tolist()
    heaviest = np.zeros(weight.size, dtype=bool)
    for hypothesis_indices in _indices_by_label(cluster).values():
        hypothesis_indices.sort(key=lambda index: -weights[index])
        heaviest[hypothesis_indices[:k_best]] = True
    return heaviest


def split_clusters(
    hypotheses: GlobalHypotheses,
    leaf_tree_id: NDArray[np.int64],
    leaf_weight: NDArray[np.float64],
) -> GlobalHypotheses:
    """Move each settled tree's one leaf out of its cluster into a cluster of its own.

    A tree is settled when it has one leaf and every hypothesis of its cluster holds it.
    ``leaf_weight`` is what each leaf adds to every hypothesis holding it: a moved leaf's share
    moves with it.
    """
    moving = _leaves_to_move(hypotheses, leaf_tree_id)
    if not moving.any():
        return hypotheses
    stays = ~moving[hypotheses.leaf]
    moving_weight = np.where(moving, leaf_weight, 0.0)
    log_weight = hypotheses.log_weight - hypotheses.sums(moving_weight)
    rest = GlobalHypotheses(
        hypotheses.leaf[stays], hypotheses.hypothesis[stays], log_weight, hypotheses.cluster
    )
    moved = np.flatnonzero(moving)
    return rest.with_own_clusters(moved, leaf_weight[moved])


def _leaves_to_move(
    hypotheses: GlobalHypotheses, leaf_tree_id: NDArray[np.int64]
) -> NDArray[np.bool_]:
    """Return which leaves to move: each settled tree's leaf, if its cluster holds other leaves."""
    n_leaves = len(leaf_tree_id)
    leaf_cluster = hypotheses.leaf_cluster(n_leaves).tolist()
    n_hypotheses_holding = np.bincount(hypotheses.leaf, minlength=n_leaves).tolist()
    n_leaves_of_tree = Counter(leaf_tree_id.tolist())
    n_leaves_of_cluster = Counter(leaf_cluster)
    n_hypotheses_of_cluster = Counter(hypotheses.cluster.tolist())
    to_move = np.zeros(n_leaves, dtype=bool)
    for leaf, (tree_id, label) in enumerate(zip(leaf_tree_id.tolist(), leaf_cluster, strict=True)):
        only_leaf_of_its_tree = n_leaves_of_tree[tree_id] == 1
        n_holding = n_hypotheses_holding[leaf]
        # A leaf no hypothesis holds has label -1, a cluster with no hypotheses: 0 == 0.
        in_some_hypothesis = n_holding > 0
        in_every_hypothesis = in_some_hypothesis and n_holding == n_hypotheses_of_cluster[label]
        settled = only_leaf_of_its_tree and in_every_hypothesis
        # A leaf alone in its cluster has a cluster of its own already: moving it would only
        # renumber the cluster.
        has_company = n_leaves_of_cluster[label] > 1
        to_move[leaf] = settled and has_company
    return to_move
