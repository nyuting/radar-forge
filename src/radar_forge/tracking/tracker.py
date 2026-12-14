r"""The tracker's scan loop: predict, gate and cost, assign, update, confirm or delete, and start.

Read it beside docs/user-guide/06-tracking.md. :meth:`Tracker.process` runs the page's steps
over one :class:`Scan`, and the methods after it follow them in order: ``_predict`` (Predict);
Gate and cost, :class:`~radar_forge.tracking.filter_steps.FilterSteps`'s ``gate_and_cost``;
``_assign`` or, for an associator that weighs, ``_weigh`` (Assign); Update, ``FilterSteps``'s
``update`` or ``update_by_weights``; ``_confirm_or_delete`` (Confirm or delete, by M-of-N [1]
or by existence, JIPDA [4]) and ``_start`` (Start). An associator that branches (MHT) takes
``_grow_trees`` instead, which does docs/user-guide/13b-mht-in-the-code.md's Predict and gate
(``_predict_and_gate``) and Update and report (``_update_and_report``) around the associator's
own steps.

References
----------
.. [1] Y. Bar-Shalom and X. R. Li, *Multitarget-Multisensor Tracking: Principles and
       Techniques*, YBS Publishing, 1995.
.. [2] Y. Bar-Shalom, X. R. Li and T. Kirubarajan, *Estimation with Applications to Tracking
       and Navigation*, Wiley, 2001.
.. [3] S. S. Blackman and R. Popoli, *Design and Analysis of Modern Tracking Systems*,
       Artech House, 1999.
.. [4] D. Mušicki and R. Evans, "Joint integrated probabilistic data association: JIPDA,"
       *IEEE Trans. Aerosp. Electron. Syst.*, vol. 40, no. 3, pp. 1093-1099, 2004.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, replace
from types import MappingProxyType
from typing import Any, Literal, Protocol, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

from radar_forge.tracking.association import (
    AssociationWeights,
    Associator,
    Cost,
    chi_square_gate_threshold,
)
from radar_forge.tracking.bank import TrackBank, TrackStatus, is_confirmed
from radar_forge.tracking.extension import MEASUREMENT_IF_CARRIED, PARENT_IF_NEW_TREE
from radar_forge.tracking.filter_steps import FilterSteps, GatedPairs
from radar_forge.tracking.filters import Linearisation
from radar_forge.tracking.hypotheses import Branching, Hypothesiser, TrackTrees
from radar_forge.tracking.imm import InteractingMultipleModel
from radar_forge.tracking.initiation import Initiator
from radar_forge.tracking.lifecycle import ExistencePolicy, LifecyclePolicy, by_existence, m_of_n
from radar_forge.tracking.measurement import MeasurementModel
from radar_forge.tracking.motion import MotionModel, check_covariances

__all__ = ["DetectableTracks", "ModelSelector", "Scan", "Tracker"]

# Two times this close are one time: one scan time computed two ways differs by roundoff far
# under a microsecond, while a target at 300 m/s moves 0.3 mm in one.
_TIME_TOLERANCE_S = 1e-6


@dataclass(frozen=True, eq=False)
class Scan:
    """Everything one sensor measured at one time: z ``(n_meas, m)`` and R, checked and frozen.

    ``noise_covariance`` may be one ``(m, m)`` for every measurement; it is stored as the
    ``(n_meas, m, m)`` stack, each positive definite. ``(0, m)`` measurements is a scan that
    saw nothing. ``clutter_density`` ``(n_meas,)`` is the false-measurement density at each
    measurement, per scan per unit of z: an associator that weighs needs it.

    References
    ----------
    Bar-Shalom [2], §4.3.1 (z = h(x) + w, w zero-mean with covariance R).
    """

    time_s: float
    measurements: NDArray[np.float64]
    noise_covariance: NDArray[np.float64]
    model_id: str
    clutter_density: NDArray[np.float64] | None = None

    def __post_init__(self) -> None:
        """Check, copy and freeze the measurements and their covariances."""
        measurements = np.array(self.measurements, dtype=np.float64)
        if not (math.isfinite(self.time_s) and self.model_id) or measurements.ndim != 2:
            msg = f"need a finite time, a model ID and z of shape (n_meas, m); got {self.time_s}."
            raise ValueError(msg)
        n_meas, dimension = measurements.shape
        if dimension < 1 or not np.all(np.isfinite(measurements)):
            msg = f"measurements must be finite with m >= 1; got shape {measurements.shape}."
            raise ValueError(msg)
        noise = np.asarray(self.noise_covariance, dtype=np.float64)
        if noise.shape == (dimension, dimension):
            shared = check_covariances(noise, (dimension, dimension), "noise_covariance")
            noise = np.zeros((n_meas, dimension, dimension)) + shared
        noise = check_covariances(noise, (n_meas, dimension, dimension), "noise_covariance")
        if self.clutter_density is not None:
            clutter = np.array(self.clutter_density, dtype=np.float64)
            if clutter.shape != (n_meas,) or not np.all(np.isfinite(clutter) & (clutter > 0)):
                msg = f"clutter_density must be ({n_meas},), positive and finite."
                raise ValueError(msg)
            clutter.setflags(write=False)
            object.__setattr__(self, "clutter_density", clutter)
        measurements.setflags(write=False)
        noise.setflags(write=False)
        object.__setattr__(self, "time_s", float(self.time_s))
        object.__setattr__(self, "measurements", measurements)
        object.__setattr__(self, "noise_covariance", noise)


class ModelSelector(Protocol):
    """The models each track may use a scan through, best first (tracker-001 §5.4).

    Called once per scan; each model offered is the scan's own or a registered marginal of it.
    Scenario 003's offers range and rate to tracks that can unfold, then range alone to all.
    """

    def __call__(self, bank: TrackBank, model_id: str) -> Sequence[tuple[str, NDArray[np.bool_]]]:
        """Return ``(model_id, allowed)`` pairs, ``allowed`` of shape ``(n_tracks,)``."""
        ...


class DetectableTracks(Protocol):
    """Which tracks a scan can see, such as those in a rotating radar's sector.

    A track the scan cannot see is neither predicted, gated nor counted: its row waits,
    at its own time, for the scan that covers it.
    """

    def __call__(self, bank: TrackBank, scan: Scan) -> NDArray[np.bool_]:
        """Return ``(n_tracks,)`` True where the scan covers the track."""
        ...


@dataclass(frozen=True, eq=False)
class _Weighing:
    """Every row's association weights ``(n_tracks, n_meas + 1)``, the last on no measurement.

    ``existence`` is each row's posterior existence and ``in_gate`` the gates weighed; a row
    not ``weighed_jointly`` keeps only the measurements ``outside_joint_gates``.
    ``joint_association`` is the joint solve, which ``Tracker.last_association`` reports.
    """

    weights: NDArray[np.float64]
    existence: NDArray[np.float64]
    in_gate: NDArray[np.bool_]
    weighed_jointly: NDArray[np.bool_]
    outside_joint_gates: NDArray[np.bool_]
    joint_association: AssociationWeights


@dataclass(frozen=True, eq=False)
class _GatedLeaves:
    """MHT's Predict and gate: which leaves the scan covers, those leaves predicted, their pairs."""

    time_s: float
    covered: NDArray[np.bool_]
    predicted: TrackBank
    pairs: GatedPairs
    clutter_density: NDArray[np.float64]


class Tracker:
    """Track many targets from scans, every track a row of one bank.

    Parameters
    ----------
    models : mapping of str to MeasurementModel
        Every model by ID, marginals included, all in the motion model's layout.
    motion : MotionModel or InteractingMultipleModel
        One motion model, or an IMM's modes, whose union layout the models share.
    linearisation : Linearisation
        ``TaylorLinearisation()`` (KF, EKF) or ``UnscentedTransform()`` (UKF).
    cost : {"nis", "negative_log_likelihood_ratio"}, default "nis"
        NIS cannot compare pairs of different dimensions, so a scan that mixes them raises.
    clutter_density : mapping of str to float or None, optional
        λ per model ID: required for every model by the likelihood ratio, refused otherwise.
    model_selector : ModelSelector or None, optional
        None offers the scan's own model to every track.
    existence : ExistencePolicy or None, optional
        Confirm and delete by existence instead of M-of-N; needs an associator that weighs.
    max_birth_clutter_density : float or None, optional
        No track starts from a measurement whose ``Scan.clutter_density`` exceeds this.

    References
    ----------
    Bar-Shalom and Li [1], §2.6.1, and Blackman and Popoli [3] (M-of-N and assignment).
    """

    def __init__(
        self,
        models: Mapping[str, MeasurementModel],
        motion: MotionModel | InteractingMultipleModel,
        linearisation: Linearisation,
        gate_probability: float,
        associator: Associator,
        initiator: Initiator,
        policy: LifecyclePolicy | None = None,
        cost: Cost = "nis",
        clutter_density: Mapping[str, float] | None = None,
        *,
        assignment: Literal["confirmed_first", "joint"] = "confirmed_first",
        model_selector: ModelSelector | None = None,
        detectable_tracks: DetectableTracks | None = None,
        existence: ExistencePolicy | None = None,
        max_birth_clutter_density: float | None = None,
    ) -> None:
        layout = motion.state_layout
        densities = dict(clutter_density or {})
        needed = set(models) if cost == "negative_log_likelihood_ratio" else set()
        if not models or any(m.state_layout != layout for m in models.values()):
            msg = "every measurement model must share the motion model's state layout."
            raise ValueError(msg)
        if cost not in ("nis", "negative_log_likelihood_ratio") or assignment not in (
            "confirmed_first",
            "joint",
        ):
            msg = f"unknown cost {cost!r} or assignment {assignment!r}."
            raise ValueError(msg)
        wrong_keys = set(densities) != needed
        if wrong_keys or not all(np.isfinite(d) and d > 0 for d in densities.values()):
            msg = f"clutter_density needs one positive value for each of {sorted(needed)}."
            raise ValueError(msg)
        if initiator.prior_mean.shape != (layout.dimension,):
            msg = f"the initiator's prior must have {layout.dimension} coordinates."
            raise ValueError(msg)
        chi_square_gate_threshold(gate_probability, 1)  # raises unless 0 < P_G < 1
        self.policy = policy or LifecyclePolicy()
        reset = layout.indices(self.policy.reacquire_reset)
        self._reset_coordinates = np.asarray(reset, dtype=np.intp)
        position = [f"{axis}_m" for axis in "xyz" if f"{axis}_m" in layout.names]
        self._position_coordinates = np.asarray(layout.indices(position), dtype=np.intp)
        self.models = MappingProxyType(dict(models))
        self.clutter_density = MappingProxyType(densities)
        self.motion = motion
        self.linearisation = linearisation
        self.gate_probability = gate_probability
        self.associator = associator
        self.initiator = initiator
        self.cost = cost
        self.assignment = assignment
        self.model_selector = model_selector
        self.detectable_tracks = detectable_tracks
        self.existence = existence
        self.max_birth_clutter_density = max_birth_clutter_density
        self.imm = motion if isinstance(motion, InteractingMultipleModel) else None
        n_modes = 0 if self.imm is None else len(self.imm.motions)
        self.bank = TrackBank.empty(layout, n_modes)
        self.time_s: float | None = None
        self.last_association: AssociationWeights | None = None
        self._next_track_id = 1
        # Whether the associator weighs (JPDA): asked once, of an empty scan.
        empty = np.zeros((0, 0))
        weights = associator.weights(empty, empty.astype(bool), clutter_density=np.zeros(0))
        self._weighs = weights is not None
        # An associator that branches (MHT) keeps its leaves in trees; the bank then reports.
        branches = callable(getattr(associator, "hypothesise", None))
        if existence is not None and not (self._weighs or branches):
            msg = "an existence policy needs an associator that returns weights."
            raise ValueError(msg)
        self._hypothesiser = cast("Hypothesiser", associator) if branches else None
        self.trees = TrackTrees.empty(layout, n_modes) if branches else None

    def process(self, scan: Scan) -> TrackBank:
        """Run one scan; return the bank with this scan's deleted rows in it, once."""
        model = self._checked_scan(scan)
        if self._hypothesiser is not None and self.trees is not None:
            return self._grow_trees(scan, model, self._hypothesiser, self.trees)
        steps = self._filter_steps()
        time_s = self._scan_time(scan, self.bank)
        covered = self._covered(self.bank, scan)
        bank, live = self._predict(steps, self.bank, covered, time_s)
        pairs = steps.gate_and_cost(bank, scan, live)
        # Assign, then Update. The associator is asked for weights first: one that has none
        # (GNN) assigns instead. A row's hit is that it took a measurement this scan: the one
        # assigned it, or under weights one likelier than none (weights over one half).
        weighed_scan = self._weigh(bank, scan, pairs)
        if weighed_scan is None:
            assigned, in_confirmed_gate = self._assign(pairs, bank.status)
            bank = steps.update(bank, pairs, assigned)
            hit = assigned >= 0
            # Free to start a track: assigned to no row and, under "confirmed_first", inside no
            # confirmed gate.
            free_to_start = ~in_confirmed_gate
            free_to_start[assigned[hit]] = False
        else:
            existence = None if self.existence is None else weighed_scan.existence
            bank, hit = steps.update_by_weights(bank, pairs, weighed_scan.weights, existence)
            # Free to start a track: inside no gate weighed.
            free_to_start = np.asarray(~weighed_scan.in_gate.any(axis=0), dtype=bool)
        bank = self._confirm_or_delete(bank, hit, live, time_s)
        bank = self._rejoin_uncovered(self.bank, covered, bank)
        bank, next_track_id = self._start(bank, scan, model, free_to_start, time_s)
        surviving = bank.compact(bank.status != TrackStatus.DELETED)
        # The tracker is changed only when a scan completes, so a scan that raises leaves it as
        # it was.
        if weighed_scan is not None:
            self.last_association = weighed_scan.joint_association
        self.bank, self.time_s, self._next_track_id = surviving, time_s, next_track_id
        return bank

    def _checked_scan(self, scan: Scan) -> MeasurementModel:
        """Return the scan's model, or raise before anything changes."""
        model = self.models.get(scan.model_id)
        if model is None or scan.measurements.shape[1] != model.measurement_layout.dimension:
            msg = f"scan model {scan.model_id!r} is unknown, or its dimension does not match."
            raise ValueError(msg)
        if self._weighs and scan.clutter_density is None:
            msg = (
                "the associator weights by clutter density, so the Scan needs "
                f"clutter_density, one per measurement: shape ({len(scan.measurements)},)."
            )
            raise ValueError(msg)
        last_scan_s = -math.inf if self.time_s is None else self.time_s
        latest_s = max(last_scan_s, float(self.bank.time_s.max(initial=-math.inf)))
        if scan.time_s < latest_s - _TIME_TOLERANCE_S:
            msg = f"out-of-sequence scan at {scan.time_s} s, after {latest_s} s."
            raise ValueError(msg)
        return model

    def _filter_steps(self) -> FilterSteps:
        """Return the filter's steps with this tracker's settings as they are now.

        Built each scan, never once: a caller may change a setting between scans, as
        ``ScenarioTracker`` does ``clutter_density`` every rotation.
        """
        survival = None if self.existence is None else self.existence.survival_probability
        return FilterSteps(
            self.models,
            self.motion,
            self.linearisation,
            self.gate_probability,
            self.cost,
            self.clutter_density,
            self.model_selector,
            survival,
        )

    # Predict.
    def _predict(
        self, steps: FilterSteps, bank: TrackBank, covered: NDArray[np.bool_], time_s: float
    ) -> tuple[TrackBank, NDArray[np.bool_]]:
        """Return the covered rows predicted to ``time_s``, and which of them are live.

        A row is live until it goes longer than ``max_coast_time_s`` without a hit; one that is
        not gates nothing, and Confirm or delete deletes it.
        """
        covered_rows = bank if covered.all() else bank.compact(covered)
        predicted = steps.predict_rows(covered_rows, time_s)
        live = time_s - predicted.last_hit_time_s <= self.policy.max_coast_time_s
        return predicted, live

    @staticmethod
    def _scan_time(scan: Scan, bank: TrackBank) -> float:
        """Return the time to predict to: the scan's, or a row's up to the tolerance after it."""
        return max(scan.time_s, float(bank.time_s.max(initial=scan.time_s)))

    def _covered(self, bank: TrackBank, scan: Scan) -> NDArray[np.bool_]:
        """Return which rows the scan covers: those ``detectable_tracks`` picks, or all."""
        if self.detectable_tracks is None:
            return np.ones(bank.n_tracks, dtype=bool)
        return np.asarray(self.detectable_tracks(bank, scan), dtype=bool)

    # Assign.
    def _assign(
        self, pairs: GatedPairs, status: NDArray[np.int8]
    ) -> tuple[NDArray[np.intp], NDArray[np.bool_]]:
        """Return each row's measurement (-1 none), and the measurements in a confirmed gate.

        The assignment order is tracker-001 §5.1's: ``"joint"`` assigns every row in one solve,
        and marks no measurement; ``"confirmed_first"`` lets confirmed rows pick first.
        """
        if self.assignment == "joint":
            assigned = self.associator.assign(pairs.cost, pairs.in_gate)[0]
            return assigned, np.zeros(pairs.cost.shape[1], dtype=bool)
        return self._assign_confirmed_first(pairs.cost, pairs.in_gate, is_confirmed(status))

    def _assign_confirmed_first(
        self, cost: NDArray[np.float64], in_gate: NDArray[np.bool_], confirmed: NDArray[np.bool_]
    ) -> tuple[NDArray[np.intp], NDArray[np.bool_]]:
        """Let confirmed rows pick from every measurement, then tentative rows from the rest."""
        assigned = np.full(len(cost), -1, dtype=np.intp)
        assigned[confirmed] = self.associator.assign(cost[confirmed], in_gate[confirmed])[0]
        unassigned = np.ones(cost.shape[1], dtype=bool)
        unassigned[assigned[assigned >= 0]] = False
        tentative_rows, unassigned_columns = np.flatnonzero(~confirmed), np.flatnonzero(unassigned)
        tentative_cost = cost[~confirmed][:, unassigned]
        tentative_in_gate = in_gate[~confirmed][:, unassigned]
        # The tentative assignment's columns are the unassigned measurements, in order.
        column = self.associator.assign(tentative_cost, tentative_in_gate)[0]
        is_assigned = column >= 0
        assigned[tentative_rows[is_assigned]] = unassigned_columns[column[is_assigned]]
        return assigned, np.asarray(in_gate[confirmed].any(axis=0), dtype=bool)

    def _weigh(self, bank: TrackBank, scan: Scan, pairs: GatedPairs) -> _Weighing | None:
        """Return every row's association weights; None for an associator that only assigns.

        Confirmed rows are weighed jointly (JPDA; JIPDA [4] under an existence policy), every
        row under ``"joint"``. Under ``"confirmed_first"`` each tentative row is then weighed
        alone (PDA, IPDA), so a new track's wide gate never joins a cluster.
        """
        weighed_jointly = np.ones(bank.n_tracks, dtype=bool)
        if self.assignment == "confirmed_first":
            weighed_jointly = is_confirmed(bank.status)
        prior_existence = bank.existence if self.existence is not None else None
        joint_association = self.associator.weights(
            pairs.innovations[0].innovation.log_likelihood[weighed_jointly],
            pairs.in_gate[weighed_jointly],
            clutter_density=scan.clutter_density,
            existence=None if prior_existence is None else prior_existence[weighed_jointly],
        )
        if joint_association is None:
            # The constructor refuses this pairing; a policy or associator set after it is not.
            if self.existence is not None:
                msg = "an existence policy needs an associator that returns weights."
                raise ValueError(msg)
            return None
        if len(pairs.innovations) != 1:
            msg = "probabilistic association needs one measurement model a scan."
            raise ValueError(msg)
        weights = np.zeros((bank.n_tracks, pairs.cost.shape[1] + 1))
        weights[:, -1] = 1.0  # all on no measurement, until weighed
        weights[weighed_jointly] = joint_association.weights
        existence = bank.existence.copy()
        existence[weighed_jointly] = joint_association.existence
        outside_joint_gates = np.asarray(~pairs.in_gate[weighed_jointly].any(axis=0), dtype=bool)
        in_gate = pairs.in_gate & (weighed_jointly[:, None] | outside_joint_gates[None, :])
        weighed_scan = _Weighing(
            weights, existence, in_gate, weighed_jointly, outside_joint_gates, joint_association
        )
        if (~weighed_jointly).any():
            weighed_scan = self._weigh_alone(bank, scan, pairs, weighed_scan)
        return weighed_scan

    def _weigh_alone(
        self, bank: TrackBank, scan: Scan, pairs: GatedPairs, weighed_scan: _Weighing
    ) -> _Weighing:
        """Return the weights with each row not weighed jointly weighed by itself (PDA)."""
        alone = ~weighed_scan.weighed_jointly
        outside_joint_gates = weighed_scan.outside_joint_gates
        clutter = scan.clutter_density
        alone_association = self.associator.weights(
            pairs.innovations[0].innovation.log_likelihood[alone][:, outside_joint_gates],
            weighed_scan.in_gate[alone][:, outside_joint_gates],
            clutter_density=None if clutter is None else clutter[outside_joint_gates],
            existence=None if self.existence is None else bank.existence[alone],
            joint=False,
        )
        if alone_association is None:
            return weighed_scan
        alone_rows, outside_columns = np.flatnonzero(alone), np.flatnonzero(outside_joint_gates)
        weights, existence = weighed_scan.weights.copy(), weighed_scan.existence.copy()
        # Its weights on the measurements outside the joint gates, then on none, the last column.
        weights[alone_rows] = 0.0
        weights[np.ix_(alone_rows, outside_columns)] = alone_association.weights[:, :-1]
        weights[alone_rows, -1] = alone_association.weights[:, -1]
        existence[alone_rows] = alone_association.existence
        return replace(weighed_scan, weights=weights, existence=existence)

    # Confirm or delete.
    def _confirm_or_delete(
        self, bank: TrackBank, hit: NDArray[np.bool_], live: NDArray[np.bool_], time_s: float
    ) -> TrackBank:
        """Count each live row's hit or miss, move its status, and reset re-acquiring rows.

        At M = 3, N = 5: hit, miss, hit, miss, hit confirms on scan 5; hit, miss, miss, miss
        deletes on scan 4.
        """
        policy = self.policy
        n_scans = (bank.n_scans + live).astype(np.int32)
        n_hits = (bank.n_hits + hit).astype(np.int32)
        n_misses = np.where(hit, 0, bank.n_misses + live).astype(np.int32)
        status = self._coast_on_miss(bank.status, hit, live)
        if self.existence is not None:
            status = by_existence(status, bank.existence, self.existence)
            status[~live] = TrackStatus.DELETED
        else:
            status = m_of_n(status, n_hits, n_scans, policy)
            # A confirmed track may miss n_reacquire_misses more in a row, to re-acquire.
            reacquire = np.where(is_confirmed(status), policy.n_reacquire_misses, 0)
            status[~live | (n_misses >= policy.n_delete_misses + reacquire)] = TrackStatus.DELETED
        status[self._too_uncertain(bank.covariance, status)] = TrackStatus.DELETED
        # The miss that opens re-acquisition, and only it: a later reset would undo what the
        # coast has learnt.
        opens_reacquisition = (status == TrackStatus.COASTING) & (
            n_misses == policy.n_delete_misses
        )
        covariance, mode_covariance = bank.covariance.copy(), bank.mode_covariance.copy()
        # An IMM predicts from its modes, so each mode is reset with the mixture.
        covariance[opens_reacquisition] = self._reset_to_prior(covariance[opens_reacquisition])
        mode_covariance[opens_reacquisition] = self._reset_to_prior(
            mode_covariance[opens_reacquisition]
        )
        return replace(
            bank,
            covariance=covariance,
            mode_covariance=mode_covariance,
            status=status,
            n_hits=n_hits,
            n_misses=n_misses,
            n_scans=n_scans,
            last_hit_time_s=np.where(hit, time_s, bank.last_hit_time_s),
        )

    @staticmethod
    def _coast_on_miss(
        status: NDArray[np.int8], hit: NDArray[np.bool_], live: NDArray[np.bool_]
    ) -> NDArray[np.int8]:
        """Return the statuses with a confirmed row that missed coasting, and back on a hit."""
        moved = status.copy()
        moved[hit & (moved == TrackStatus.COASTING)] = TrackStatus.CONFIRMED
        moved[live & ~hit & (moved == TrackStatus.CONFIRMED)] = TrackStatus.COASTING
        return moved

    def _too_uncertain(
        self, covariance: NDArray[np.float64], status: NDArray[np.int8]
    ) -> NDArray[np.bool_]:
        """Return the confirmed rows whose largest position sigma exceeds the policy's limit."""
        limit_m, position = self.policy.max_position_sigma_m, self._position_coordinates
        if limit_m is None or not position.size:
            return np.zeros(len(status), dtype=bool)
        block = covariance[:, position[:, None], position[None, :]]
        largest_m2 = np.linalg.eigvalsh(block)[:, -1] if len(block) else np.zeros(0)
        return np.asarray((largest_m2 > limit_m**2) & is_confirmed(status), dtype=bool)

    def _reset_to_prior(self, covariance: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return covariances ``(..., n, n)`` with the reset coordinates back at the prior."""
        reset, reset_covariance = self._reset_coordinates, covariance.copy()
        reset_covariance[..., reset, :] = 0.0
        reset_covariance[..., :, reset] = 0.0
        prior_block = self.initiator.prior_covariance[np.ix_(reset, reset)]
        reset_covariance[..., reset[:, None], reset[None, :]] = prior_block
        return reset_covariance

    @staticmethod
    def _rejoin_uncovered(
        before: TrackBank, covered: NDArray[np.bool_], covered_rows: TrackBank
    ) -> TrackBank:
        """Return the bank ``before`` the scan with its covered rows replaced; the rest wait."""
        if covered.all():
            return covered_rows
        columns: dict[str, Any] = {}
        for column in fields(TrackBank)[1:]:
            values = getattr(before, column.name).copy()
            # A row the scan did not cover took no measurement in it.
            if column.name == "nis":
                values[:] = np.nan
            elif column.name == "measurement_index":
                values[:] = -1
            values[covered] = getattr(covered_rows, column.name)
            columns[column.name] = values
        return TrackBank(before.state_layout, **columns)

    # Start.
    def _start(
        self,
        bank: TrackBank,
        scan: Scan,
        model: MeasurementModel,
        free_to_start: NDArray[np.bool_],
        time_s: float,
    ) -> tuple[TrackBank, int]:
        """Append a row per measurement free to start one under the birth limit; return next ID."""
        start_measurement_index = np.flatnonzero(free_to_start & self._under_birth_limit(scan))
        measurements = scan.measurements[start_measurement_index]
        noise = scan.noise_covariance[start_measurement_index]
        new_rows = self.initiator.initiate(measurements, noise, model)
        if new_rows is None or not start_measurement_index.size:
            return bank, self._next_track_id
        first_id = self._next_track_id
        ids = np.arange(first_id, first_id + start_measurement_index.size, dtype=np.int64)
        bank = self._append_new_tracks(bank, new_rows, time_s, ids, start_measurement_index)
        return bank, int(ids[-1]) + 1

    def _under_birth_limit(self, scan: Scan) -> NDArray[np.bool_]:
        """Return where the clutter is no denser than ``max_birth_clutter_density``.

        A scan without ``clutter_density`` has no limit.
        """
        under_limit = np.ones(len(scan.measurements), dtype=bool)
        limit = self.max_birth_clutter_density
        if limit is not None and scan.clutter_density is not None:
            under_limit &= scan.clutter_density <= limit
        return under_limit

    def _append_new_tracks(
        self,
        bank: TrackBank,
        new_rows: tuple[ArrayLike, ArrayLike],
        time_s: float,
        ids: NDArray[np.int64],
        start_measurement_index: ArrayLike | None,
        initial_existence: float | None = None,
    ) -> TrackBank:
        """Append new rows, one hit in one scan: tentative unless that confirms, as 1-of-N does.

        Under an existence policy a row's initial existence decides, ``initial`` unless given.
        """
        n_new = len(ids)
        ones = np.ones(n_new, dtype=np.int32)
        status = m_of_n(np.zeros(n_new, dtype=np.int8), ones, ones, self.policy)
        existence = None
        if self.existence is not None:
            existence = np.full(n_new, initial_existence or self.existence.initial)
            status = by_existence(np.zeros(n_new, dtype=np.int8), existence, self.existence)
        mode_probability = None if self.imm is None else self.imm.initial_probability
        return bank.append(
            *new_rows,
            time_s,
            ids,
            status,
            start_measurement_index,
            existence=existence,
            mode_probability=mode_probability,
        )

    # MHT: docs/user-guide/13b-mht-in-the-code.md, around TrackOrientedMHT.hypothesise.
    def _grow_trees(
        self, scan: Scan, model: MeasurementModel, hypothesiser: Hypothesiser, trees: TrackTrees
    ) -> TrackBank:
        """Grow every tree the scan covers by one scan of MHT; report each best hypothesis."""
        steps = self._filter_steps()
        gated = self._predict_and_gate(steps, scan, trees)
        # Score the choices needs where a tree may start: under the birth limit, if the
        # initiator can start one from this model.
        may_start = self._under_birth_limit(scan) & self._initiator_starts(scan, model)
        joining_leaves = (
            None if self.assignment == "joint" else is_confirmed(gated.predicted.status)
        )
        branching = hypothesiser.hypothesise(
            trees,
            gated.covered,
            gated.pairs.innovations[0].innovation.log_likelihood,
            gated.pairs.in_gate,
            clutter_density=gated.clutter_density,
            may_start=may_start,
            joining_leaves=joining_leaves,
        )
        return self._update_and_report(steps, scan, model, trees, gated, branching)

    def _predict_and_gate(self, steps: FilterSteps, scan: Scan, trees: TrackTrees) -> _GatedLeaves:
        """Predict every leaf of every covered tree; gate and cost each (leaf, plot) pair."""
        every_leaf = trees.bank
        time_s = self._scan_time(scan, every_leaf)
        # A tree is covered whole when detectable_tracks picks any of its leaves.
        picked = self._covered(every_leaf, scan)
        covered = np.isin(every_leaf.track_id, every_leaf.track_id[picked])
        predicted = steps.predict_rows(every_leaf.compact(covered), time_s)
        # No leaf coasts out: a branch's score deletes it.
        every_leaf_live = np.ones(predicted.n_tracks, dtype=bool)
        pairs = steps.gate_and_cost(predicted, scan, every_leaf_live)
        if len(pairs.innovations) != 1 or scan.clutter_density is None:
            msg = "MHT needs one measurement model a scan and the Scan's clutter_density."
            raise ValueError(msg)
        return _GatedLeaves(time_s, covered, predicted, pairs, scan.clutter_density)

    def _initiator_starts(self, scan: Scan, model: MeasurementModel) -> bool:
        """Return whether the initiator starts tracks from ``model``: asked of no measurements."""
        dimension = scan.measurements.shape[1]
        no_measurements = np.zeros((0, dimension)), np.zeros((0, dimension, dimension))
        return self.initiator.initiate(*no_measurements, model) is not None

    def _update_and_report(
        self,
        steps: FilterSteps,
        scan: Scan,
        model: MeasurementModel,
        trees: TrackTrees,
        gated: _GatedLeaves,
        branching: Branching,
    ) -> TrackBank:
        """Update the surviving leaves, start the new trees, and report each cluster's best."""
        is_carried = branching.measurement == MEASUREMENT_IF_CARRIED
        is_new_tree = branching.parent == PARENT_IF_NEW_TREE
        is_branched = ~is_carried & ~is_new_tree
        branched = self._update_branched(steps, gated, branching, is_branched)
        new_trees = self._start_trees(scan, model, gated, branching, is_new_tree)
        carried = steps.without_measurement(trees.bank.take(branching.parent[is_carried]))
        # The three kinds of new leaf were made apart: their positions in the branching, kind
        # by kind, put them back in its order.
        positions = np.concatenate(
            [np.flatnonzero(is_carried), np.flatnonzero(is_branched), np.flatnonzero(is_new_tree)]
        )
        in_branching_order = np.argsort(positions)
        grown = branching.grow(carried.join(branched, new_trees).take(in_branching_order))
        report = grown.bank.take(grown.best_leaves())
        gone = self._deleted_trees(self.bank, grown)
        next_track_id = self._next_track_id + int(np.count_nonzero(is_new_tree))
        # The tracker is changed only when a scan completes, so a scan that raises leaves it as
        # it was.
        self.trees, self.bank, self.time_s = grown, report, gated.time_s
        self._next_track_id = next_track_id
        return report.join(gone)

    def _update_branched(
        self,
        steps: FilterSteps,
        gated: _GatedLeaves,
        branching: Branching,
        is_branched: NDArray[np.bool_],
    ) -> TrackBank:
        """Return each branched leaf: its parent updated by what it was assigned, its hit or miss.

        A leaf's hit is that its branch took a plot, which Murty assigned it.
        """
        # A covered leaf's row in the predicted bank is its place among the covered leaves.
        row_of_leaf = np.cumsum(gated.covered) - 1
        parent_rows = row_of_leaf[branching.parent[is_branched]]
        assigned = branching.measurement[is_branched]
        parents = gated.predicted.take(parent_rows)
        branched = steps.update(parents, gated.pairs.take(parent_rows), assigned)
        hit = assigned >= 0
        # A leaf is tentative until its branch is confirmed, then confirmed on a hit, coasting on
        # a miss.
        on_confirmed_branch = np.where(hit, TrackStatus.CONFIRMED, TrackStatus.COASTING)
        confirmed = branching.confirmed[is_branched]
        status = np.where(confirmed, on_confirmed_branch, TrackStatus.TENTATIVE).astype(np.int8)
        return replace(
            branched,
            status=status,
            n_hits=(branched.n_hits + hit).astype(np.int32),
            n_misses=np.where(hit, 0, branched.n_misses + 1).astype(np.int32),
            n_scans=(branched.n_scans + 1).astype(np.int32),
            last_hit_time_s=np.where(hit, gated.time_s, branched.last_hit_time_s),
        )

    def _start_trees(
        self,
        scan: Scan,
        model: MeasurementModel,
        gated: _GatedLeaves,
        branching: Branching,
        is_new_tree: NDArray[np.bool_],
    ) -> TrackBank:
        """Return each new tree's leaf, its first state from the initiator."""
        start_measurement_index = branching.measurement[is_new_tree]
        first_id = self._next_track_id
        ids = np.arange(first_id, first_id + start_measurement_index.size, dtype=np.int64)
        measurements = scan.measurements[start_measurement_index]
        noise = scan.noise_covariance[start_measurement_index]
        new_rows = self.initiator.initiate(measurements, noise, model)
        if new_rows is None:
            return gated.predicted.take(np.zeros(0, dtype=np.intp))
        confirmed = branching.confirmed[is_new_tree]
        status = np.where(confirmed, TrackStatus.CONFIRMED, TrackStatus.TENTATIVE)
        return self._new_tree_leaves(new_rows, gated.time_s, ids, status, start_measurement_index)

    def _new_tree_leaves(
        self,
        new_rows: tuple[ArrayLike, ArrayLike],
        time_s: float,
        ids: NDArray[np.int64],
        status: ArrayLike,
        start_measurement_index: ArrayLike | None,
    ) -> TrackBank:
        """Return new trees' leaves in a bank of their own, IMM modes at the initial probability."""
        empty = TrackBank.empty(self.bank.state_layout, self.bank.n_modes)
        mode_probability = None if self.imm is None else self.imm.initial_probability
        return empty.append(
            *new_rows,
            time_s,
            ids,
            status,
            start_measurement_index,
            mode_probability=mode_probability,
        )

    @staticmethod
    def _deleted_trees(reported: TrackBank, trees: TrackTrees) -> TrackBank:
        """Return the reported tracks whose tree has no leaf left, once, deleted."""
        gone = reported.compact(~np.isin(reported.track_id, trees.bank.track_id))
        return replace(gone, status=np.full(gone.n_tracks, TrackStatus.DELETED, dtype=np.int8))

    # Cues.
    def seed(self, mean: ArrayLike, covariance: ArrayLike, time_s: float) -> NDArray[np.int64]:
        """Add tracks ``(n_new, n_state)`` from a cue, surely there, and return their IDs."""
        if self.time_s is not None and time_s < self.time_s - _TIME_TOLERANCE_S:
            msg = f"cannot seed at {time_s} s, before the last scan at {self.time_s} s."
            raise ValueError(msg)
        n_new = len(np.asarray(mean))
        ids = np.arange(self._next_track_id, self._next_track_id + n_new, dtype=np.int64)
        if self._hypothesiser is None or self.trees is None:
            # A cue starts as a new track does, at existence 1 under an existence policy.
            cue = (mean, covariance)
            bank = self._append_new_tracks(self.bank, cue, time_s, ids, None, 1.0)
            # The cue's IDs are used up only once its tracks are in: a refused cue uses none.
            self.bank, self._next_track_id = bank, self._next_track_id + n_new
            return ids
        # A cue is a confirmed track: its tree starts at the confirmation score.
        status = np.full(n_new, TrackStatus.CONFIRMED)
        cue_leaves = self._new_tree_leaves((mean, covariance), time_s, ids, status, None)
        trees = self.trees.plant(cue_leaves, self._hypothesiser.confirm_score)
        self.trees, self.bank = trees, trees.bank.take(trees.best_leaves())
        self._next_track_id += n_new
        return ids
