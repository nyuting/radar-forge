r"""The tracker's scan loop: predict, gate and cost, assign, update, confirm or delete, and start.

The guide pages are ``docs/user-guide/06-tracking.md`` and, for an associator that branches
(MHT), ``docs/user-guide/13b-mht-in-the-code.md``. Start at :meth:`Tracker.process`: it runs
the page's steps, and the methods after it follow them in order. No step changes the bank it
is given; the tracker itself changes only when a scan completes.

References
----------
.. [1] Y. Bar-Shalom and X. R. Li, *Multitarget-Multisensor Tracking: Principles and
       Techniques*, YBS Publishing, 1995.
.. [2] Y. Bar-Shalom, X. R. Li and T. Kirubarajan, *Estimation with Applications to Tracking
       and Navigation*, Wiley, 2001.
.. [3] S. S. Blackman and R. Popoli, *Design and Analysis of Modern Tracking Systems*,
       Artech House, 1999.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, replace
from types import MappingProxyType
from typing import Any, Literal, Protocol, cast, get_args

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
from radar_forge.tracking.initiation import Initiator, Rows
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

    Called once per scan; each model offered is the scan's own or a registered marginal of it,
    such as range and rate, then range alone. ``allowed`` is per track, so a track whose rate
    cannot yet be trusted is offered range alone.
    """

    def __call__(self, bank: TrackBank, model_id: str) -> Sequence[tuple[str, NDArray[np.bool_]]]:
        """Return ``(model_id, allowed)`` pairs, ``allowed`` of shape ``(n_tracks,)``."""
        ...


class DetectableTracks(Protocol):
    """Which tracks a scan covers, such as those in a rotating radar's sector.

    A track the scan does not cover is neither predicted, gated nor charged a miss: its row
    keeps its own time until a scan covers it.
    """

    def __call__(self, bank: TrackBank, scan: Scan) -> NDArray[np.bool_]:
        """Return ``(n_tracks,)`` True where the scan covers the track."""
        ...


@dataclass(frozen=True, eq=False)
class _Assigned:
    """Each row's measurement ``(n_tracks,)``, -1 none; measurements free to start ``(n_meas,)``."""

    assigned: NDArray[np.intp]
    free_to_start: NDArray[np.bool_]


@dataclass(frozen=True, eq=False)
class _Weighed:
    """Each row's weights ``(n_tracks, n_meas + 1)``, the last on no measurement, and existence.

    ``joint_association`` is the joint solve, for :attr:`Tracker.last_association`;
    ``free_to_start`` ``(n_meas,)`` marks the measurements that may start a track.
    """

    weights: NDArray[np.float64]
    existence: NDArray[np.float64]
    joint_association: AssociationWeights
    free_to_start: NDArray[np.bool_]


@dataclass(frozen=True, eq=False)
class _GatedLeaves:
    """Which leaves of MHT's trees the scan covers, those leaves predicted, and their pairs."""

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
        A NIS is a χ² value whose mean is its dimension, so NIS cannot compare pairs
        of different dimensions: a scan that mixes them raises.
    clutter_density : mapping of str to float or None, optional
        λ per model ID: required for every model by the likelihood ratio, refused otherwise.
    assignment : {"confirmed_first", "joint"}, default "confirmed_first"
        Confirmed tracks are assigned or weighed first and tentative tracks after them (a rule
        of this package's), or every track at once.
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
        if cost not in get_args(Cost) or assignment not in ("confirmed_first", "joint"):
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
        if max_birth_clutter_density is not None and not max_birth_clutter_density > 0:
            msg = f"max_birth_clutter_density must be positive; got {max_birth_clutter_density}."
            raise ValueError(msg)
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
        """Run one scan; return the bank with this scan's deleted rows in it, once.

        The steps are the guide page's: predict, gate and cost, assign, update, confirm or delete
        (then the uncovered rows rejoin), and start. :attr:`bank` keeps the living. A scan that
        raises leaves the tracker as it was.
        """
        model = self._checked_scan(scan)
        if self._hypothesiser is not None and self.trees is not None:
            return self._grow_trees(scan, model, self._hypothesiser, self.trees)
        steps = self._filter_steps()
        time_s = self._scan_time(scan, self.bank)
        covered = self._covered(self.bank, scan)
        predicted, live = self._predict(steps, self.bank, covered, time_s)
        pairs = steps.gate_and_cost(predicted, scan, live)
        association = self._assign(predicted, scan, pairs)
        updated, hit = self._update(steps, predicted, pairs, association)
        bank = self._confirm_or_delete(updated, hit, live, time_s)
        bank = self._rejoin_uncovered(self.bank, covered, bank)
        bank, next_track_id = self._start(bank, scan, model, association.free_to_start, time_s)
        surviving = bank.compact(bank.status != TrackStatus.DELETED)
        if isinstance(association, _Weighed):
            self.last_association = association.joint_association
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

    @staticmethod
    def _scan_time(scan: Scan, bank: TrackBank) -> float:
        """Return the time to predict to: the scan's, or a row's up to the tolerance after it."""
        return max(scan.time_s, float(bank.time_s.max(initial=scan.time_s)))

    def _covered(self, bank: TrackBank, scan: Scan) -> NDArray[np.bool_]:
        """Return which rows the scan covers: those ``detectable_tracks`` flags, or all."""
        if self.detectable_tracks is None:
            return np.ones(bank.n_tracks, dtype=bool)
        covered = np.asarray(self.detectable_tracks(bank, scan))
        if covered.dtype != np.bool_ or covered.shape != (bank.n_tracks,):
            msg = f"detectable_tracks must return one flag a track, {bank.n_tracks} booleans."
            raise ValueError(msg)
        return covered

    def _predict(
        self, steps: FilterSteps, bank: TrackBank, covered: NDArray[np.bool_], time_s: float
    ) -> tuple[TrackBank, NDArray[np.bool_]]:
        """Return the covered rows predicted to ``time_s``, and which of them are live.

        Covered and live are two tests: the scan covers a row it can see, and a row is live
        while its last hit is at most ``max_coast_time_s`` old. A covered row that is not live
        gates nothing, and :meth:`_confirm_or_delete` deletes it on this scan.
        """
        covered_rows = bank if covered.all() else bank.compact(covered)
        predicted = steps.predict_rows(covered_rows, time_s)
        live = time_s - predicted.last_hit_time_s <= self.policy.max_coast_time_s
        return predicted, live

    def _assign(self, bank: TrackBank, scan: Scan, pairs: GatedPairs) -> _Assigned | _Weighed:
        """Ask the associator for every row's weights, then, if it has none, for an assignment.

        Under ``"confirmed_first"`` confirmed rows go first and tentative rows after them
        (tracker-001 §5.1); ``"joint"`` takes every row at once.
        """
        weighed = self._weigh(bank, scan, pairs)
        if weighed is not None:
            return weighed
        if self.assignment == "joint":
            assigned = self.associator.assign(pairs.cost, pairs.in_gate)[0]
            in_confirmed_gate = np.zeros(pairs.cost.shape[1], dtype=bool)
        else:
            confirmed = is_confirmed(bank.status)
            assigned, in_confirmed_gate = self._assign_confirmed_first(pairs, confirmed)
        free_to_start = ~in_confirmed_gate
        free_to_start[assigned[assigned >= 0]] = False
        return _Assigned(assigned, free_to_start)

    def _weigh(self, bank: TrackBank, scan: Scan, pairs: GatedPairs) -> _Weighed | None:
        """Return every row's association weights; None from an associator that only assigns.

        Confirmed rows, or every row under ``"joint"``, are weighed jointly: JPDA, or JIPDA under
        an existence policy (cited at :class:`ExistencePolicy`). Under ``"confirmed_first"`` each
        tentative row is then weighed alone (PDA, IPDA), so its wide gate never joins a cluster.
        """
        weighed_jointly = np.ones(bank.n_tracks, dtype=bool)
        if self.assignment == "confirmed_first":
            weighed_jointly = is_confirmed(bank.status)
        joint_association = self.associator.weights(
            pairs.innovations[0].innovation.log_likelihood[weighed_jointly],
            pairs.in_gate[weighed_jointly],
            clutter_density=scan.clutter_density,
            existence=None if self.existence is None else bank.existence[weighed_jointly],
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
        # Some row weighs each gated measurement (a tentative row only those outside the
        # confirmed gates), so a measurement in any gate has moved a track and starts none.
        free_to_start = np.asarray(~pairs.in_gate.any(axis=0), dtype=bool)
        weighed = _Weighed(weights, existence, joint_association, free_to_start)
        if (~weighed_jointly).any():
            weighed = self._weigh_alone(bank, scan, pairs, weighed)
        return weighed

    def _weigh_alone(
        self, bank: TrackBank, scan: Scan, pairs: GatedPairs, weighed: _Weighed
    ) -> _Weighed:
        """Return the weights with each tentative row weighed alone, outside the confirmed gates."""
        confirmed = is_confirmed(bank.status)
        outside_confirmed_gates = np.asarray(~pairs.in_gate[confirmed].any(axis=0), dtype=bool)
        tentative, clutter = ~confirmed, scan.clutter_density
        alone = self.associator.weights(
            pairs.innovations[0].innovation.log_likelihood[tentative][:, outside_confirmed_gates],
            pairs.in_gate[tentative][:, outside_confirmed_gates],
            clutter_density=None if clutter is None else clutter[outside_confirmed_gates],
            existence=None if self.existence is None else bank.existence[tentative],
            joint=False,
        )
        if alone is None:
            return weighed
        alone_rows, outside_columns = (
            np.flatnonzero(tentative),
            np.flatnonzero(outside_confirmed_gates),
        )
        weights, existence = weighed.weights.copy(), weighed.existence.copy()
        # Its weights on the measurements outside the confirmed gates, then on none, the last.
        weights[alone_rows] = 0.0
        weights[np.ix_(alone_rows, outside_columns)] = alone.weights[:, :-1]
        weights[alone_rows, -1] = alone.weights[:, -1]
        existence[alone_rows] = alone.existence
        return replace(weighed, weights=weights, existence=existence)

    def _assign_confirmed_first(
        self, pairs: GatedPairs, confirmed: NDArray[np.bool_]
    ) -> tuple[NDArray[np.intp], NDArray[np.bool_]]:
        """Let confirmed rows pick from every measurement, then tentative rows from the rest."""
        cost, in_gate = pairs.cost, pairs.in_gate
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

    def _update(
        self,
        steps: FilterSteps,
        bank: TrackBank,
        pairs: GatedPairs,
        association: _Assigned | _Weighed,
    ) -> tuple[TrackBank, NDArray[np.bool_]]:
        """Correct each row by its association; return the bank and each row's hit.

        An assigned row is corrected by its measurement, its hit. A weighed row is corrected by
        every measurement in its gate, by weight (:meth:`FilterSteps.update_by_weights` says
        when that is a hit), and takes the association's existence under an existence policy.
        """
        if isinstance(association, _Assigned):
            assigned = association.assigned
            return steps.update(bank, pairs, assigned), assigned >= 0
        existence = None if self.existence is None else association.existence
        return steps.update_by_weights(bank, pairs, association.weights, existence)

    def _confirm_or_delete(
        self, bank: TrackBank, hit: NDArray[np.bool_], live: NDArray[np.bool_], time_s: float
    ) -> TrackBank:
        """Count each live row's hit or miss, move its status, and reset re-acquiring rows.

        A miss is a scan that covers a live row and gives it no hit; ``n_misses`` counts them in
        a row. At M = 3, N = 5 and the default misses: hit, miss, hit, miss, hit confirms on scan
        5; hit, miss, miss, miss deletes on scan 4.
        """
        policy = self.policy
        n_scans = (bank.n_scans + live).astype(np.int32)
        n_hits = (bank.n_hits + hit).astype(np.int32)
        n_misses = np.where(hit, 0, bank.n_misses + live).astype(np.int32)
        status = bank.status.copy()
        status[hit & (status == TrackStatus.COASTING)] = TrackStatus.CONFIRMED
        status[live & ~hit & (status == TrackStatus.CONFIRMED)] = TrackStatus.COASTING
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
        reset_rows = (status == TrackStatus.COASTING) & (n_misses == policy.n_delete_misses)
        covariance, mode_covariance = bank.covariance.copy(), bank.mode_covariance.copy()
        # An IMM predicts from its modes, so each mode is reset with the mixture.
        covariance[reset_rows] = self._reset_to_prior(covariance[reset_rows])
        mode_covariance[reset_rows] = self._reset_to_prior(mode_covariance[reset_rows])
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
        """Return covariances ``(..., n, n)`` with the reset coordinates back at the prior's."""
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
        waiting = FilterSteps.without_measurement(before)
        columns: dict[str, Any] = {}
        for column in fields(TrackBank)[1:]:
            values = getattr(waiting, column.name).copy()
            values[covered] = getattr(covered_rows, column.name)
            columns[column.name] = values
        return TrackBank(before.state_layout, **columns)

    def _start(
        self,
        bank: TrackBank,
        scan: Scan,
        model: MeasurementModel,
        free_to_start: NDArray[np.bool_],
        time_s: float,
    ) -> tuple[TrackBank, int]:
        """Append a row for each measurement that may start one; return the next track ID.

        A measurement starts no row when a row took it; when it lies inside a confirmed gate
        under ``"confirmed_first"``, or inside any gate under an associator that weighs (all three
        in ``free_to_start``); when the clutter at it is denser than
        ``max_birth_clutter_density``; or when the initiator returns None for ``model``.
        """
        start_measurement_index = np.flatnonzero(free_to_start & self._under_birth_limit(scan))
        new_rows = self._initiate(scan, model, start_measurement_index)
        if new_rows is None or not start_measurement_index.size:
            return bank, self._next_track_id
        ids = self._new_ids(start_measurement_index.size)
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

    def _initiate(
        self, scan: Scan, model: MeasurementModel, measurement_indices: NDArray[np.intp]
    ) -> Rows | None:
        """Return new rows from the scan's measurements at the indices; None if ``model`` cannot."""
        z, noise = (
            scan.measurements[measurement_indices],
            scan.noise_covariance[measurement_indices],
        )
        return self.initiator.initiate(z, noise, model)

    def _new_ids(self, n_new: int) -> NDArray[np.int64]:
        """Return the next ``n_new`` track IDs, used up only once the tracker changes."""
        return np.arange(self._next_track_id, self._next_track_id + n_new, dtype=np.int64)

    def _append_new_tracks(
        self,
        bank: TrackBank,
        new_rows: tuple[ArrayLike, ArrayLike],
        time_s: float,
        ids: NDArray[np.int64],
        start_measurement_index: ArrayLike | None,
        initial_existence: float | None = None,
    ) -> TrackBank:
        """Append new rows, each one hit in one scan: tentative unless that confirms it.

        It does at M = 1 or, under an existence policy, at an initial existence of ``confirm``
        or more; the initial existence is the policy's ``initial`` unless given.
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

    def _grow_trees(
        self, scan: Scan, model: MeasurementModel, hypothesiser: Hypothesiser, trees: TrackTrees
    ) -> TrackBank:
        """Grow every tree the scan covers by one scan of MHT; report each best hypothesis."""
        steps = self._filter_steps()
        gated = self._predict_and_gate(steps, scan, trees)
        # A tree may start under the birth limit, if the initiator starts one from this model.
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
        return self._initiate(scan, model, np.zeros(0, dtype=np.intp)) is not None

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
        # The reported tracks whose tree has no leaf left are reported once more, deleted.
        treeless = self.bank.compact(~np.isin(self.bank.track_id, grown.bank.track_id))
        gone = replace(treeless, status=np.full(treeless.n_tracks, TrackStatus.DELETED, np.int8))
        next_track_id = self._next_track_id + int(np.count_nonzero(is_new_tree))
        # Only now, with nothing left to raise, does the tracker change.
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
        ids = self._new_ids(start_measurement_index.size)
        new_rows = self._initiate(scan, model, start_measurement_index)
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

    def seed(self, mean: ArrayLike, covariance: ArrayLike, time_s: float) -> NDArray[np.int64]:
        """Add tracks ``(n_new, n_state)`` from a cue, surely there, and return their IDs."""
        if self.time_s is not None and time_s < self.time_s - _TIME_TOLERANCE_S:
            msg = f"cannot seed at {time_s} s, before the last scan at {self.time_s} s."
            raise ValueError(msg)
        n_new = len(np.asarray(mean))
        ids = self._new_ids(n_new)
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
