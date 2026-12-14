r"""The filter's steps over a bank of rows: predict, gate and cost, and update.

Read it beside docs/user-guide/06-tracking.md. :class:`FilterSteps` does the filter's part of
the page's steps for :class:`~radar_forge.tracking.tracker.Tracker`, in order:
``predict_rows`` (Predict), ``gate_and_cost`` (Gate and cost) with its helpers
``measurements_through`` and ``innovations_through``, and ``update`` or ``update_by_weights``
(Update) with ``update_through``. docs/user-guide/13b-mht-in-the-code.md's Predict and gate
and Update and report run the same methods over MHT's leaves instead of tracks. The tracker
builds one each scan from its own settings, which a caller may change between scans.

References
----------
.. [1] Y. Bar-Shalom and X. R. Li, *Multitarget-Multisensor Tracking: Principles and
       Techniques*, YBS Publishing, 1995.
.. [2] Y. Bar-Shalom, X. R. Li and T. Kirubarajan, *Estimation with Applications to Tracking
       and Navigation*, Wiley, 2001.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike, NDArray

from radar_forge.tracking.association import (
    Cost,
    association_cost,
    chi_square_gate_threshold,
    gate,
)
from radar_forge.tracking.bank import TrackBank
from radar_forge.tracking.filters import (
    Innovation,
    Linearisation,
    innovate,
    predict,
    update,
    update_weighted,
)
from radar_forge.tracking.imm import InteractingMultipleModel, imm_innovate, imm_predict, imm_update
from radar_forge.tracking.measurement import MarginalMeasurement, MeasurementModel
from radar_forge.tracking.motion import MotionModel

if TYPE_CHECKING:
    from radar_forge.tracking.tracker import ModelSelector, Scan

__all__ = ["FilterSteps", "GatedPairs", "ModelInnovations"]


@dataclass(frozen=True, eq=False)
class ModelInnovations:
    """Every pair's innovation through one offered model, and each IMM mode's (none without)."""

    innovation: Innovation
    modes: tuple[Innovation, ...]

    def take(self, rows: ArrayLike) -> ModelInnovations:
        """Return the innovations of the bank rows at the indices ``rows``, in that order."""
        modes = tuple(mode.take(rows) for mode in self.modes)
        return ModelInnovations(self.innovation.take(rows), modes)


@dataclass(frozen=True, eq=False)
class GatedPairs:
    """Every (row, measurement) pair's gate and cost, ``(n_tracks, n_meas)``.

    ``offered_index`` is the index, in the list of models offered, of the model each pair
    passed the gate through, -1 for none, and ``cost`` the pair's cost, inf for none;
    ``innovations`` holds each offered model's, in the order offered.
    """

    cost: NDArray[np.float64]
    offered_index: NDArray[np.intp]
    innovations: list[ModelInnovations]

    @property
    def in_gate(self) -> NDArray[np.bool_]:
        """Return which pairs passed a gate."""
        return self.offered_index >= 0

    def take(self, rows: ArrayLike) -> GatedPairs:
        """Return the pairs of the bank rows at the indices ``rows``, in that order."""
        index = np.asarray(rows, dtype=np.intp)
        innovations = [model_innovations.take(index) for model_innovations in self.innovations]
        return GatedPairs(self.cost[index], self.offered_index[index], innovations)


@dataclass(frozen=True, eq=False)
class FilterSteps:
    """The filter's part of one scan's steps, with the tracker's settings it reads.

    ``cost_kind`` is how a gated pair is costed, by its NIS or its negative log-likelihood
    ratio; ``clutter_density`` the ratio's λ per model ID; ``model_selector`` offers each row
    its models, None the scan's own; ``survival_probability`` multiplies each predicted row's
    existence, None without an existence policy.

    References
    ----------
    Bar-Shalom and Li [1], §2.3.2 (the gate); Bar-Shalom [2], §5.2.4 (predict and update).
    """

    models: Mapping[str, MeasurementModel]
    motion: MotionModel | InteractingMultipleModel
    linearisation: Linearisation
    gate_probability: float
    cost_kind: Cost
    clutter_density: Mapping[str, float]
    model_selector: ModelSelector | None = None
    survival_probability: float | None = None

    # Predict.
    def predict_rows(self, bank: TrackBank, time_s: float) -> TrackBank:
        """Return every row predicted to ``time_s``, by its one model or its IMM, existence too.

        A predicted row has taken no measurement yet: its NIS is NaN, its measurement index -1.
        """
        if isinstance(self.motion, InteractingMultipleModel):
            bank = imm_predict(bank, self.motion, self.linearisation, time_s)
        else:
            bank = predict(bank, self.motion, self.linearisation, time_s)
        if self.survival_probability is not None:
            bank = replace(bank, existence=bank.existence * self.survival_probability)
        return self.without_measurement(bank)

    @staticmethod
    def without_measurement(bank: TrackBank) -> TrackBank:
        """Return the rows as having taken no measurement this scan: NIS NaN, index -1."""
        no_measurement = np.full(bank.n_tracks, -1, dtype=np.int64)
        return replace(bank, nis=np.full(bank.n_tracks, np.nan), measurement_index=no_measurement)

    # Gate and cost.
    def gate_and_cost(self, bank: TrackBank, scan: Scan, live: ArrayLike) -> GatedPairs:
        """Gate every pair through each model offered, in turn; cost each pair that passes.

        Only a ``live`` ``(n_tracks,)`` row gates; the others take no measurement.
        """
        live_rows = np.asarray(live, dtype=bool)
        scan_model_offer = [(scan.model_id, np.ones(bank.n_tracks, dtype=bool))]
        selector = self.model_selector
        offered = scan_model_offer if selector is None else selector(bank, scan.model_id)
        cost = np.full((bank.n_tracks, len(scan.measurements)), np.inf)
        offered_index = np.full(cost.shape, -1, dtype=np.intp)
        innovations: list[ModelInnovations] = []
        # A loop over the few models offered; each is batched over every pair.
        for index, (model_id, allowed) in enumerate(offered):
            measurements, noise = self.measurements_through(scan, model_id)
            model = self.models[model_id]
            model_innovations = self.innovations_through(bank, model, measurements, noise)
            threshold = chi_square_gate_threshold(self.gate_probability, measurements.shape[1])
            in_this_gate = gate(model_innovations.innovation.nis, threshold)
            # A pair keeps the first model it passes; only a live row the selector allows the
            # model can pass.
            not_yet_passed = offered_index < 0
            row_may_pass = live_rows & allowed
            passed = in_this_gate & not_yet_passed & row_may_pass[:, None]
            density = self.clutter_density.get(model_id)
            pair_cost = association_cost(model_innovations.innovation, self.cost_kind, density)
            cost = np.where(passed, pair_cost, cost)
            offered_index[passed] = index
            innovations.append(model_innovations)
        passed_models = np.unique(offered_index[offered_index >= 0])
        dimensions = {innovations[k].innovation.innovation.shape[-1] for k in passed_models}
        if self.cost_kind == "nis" and len(dimensions) > 1:
            msg = f"NIS cannot compare dimensions {sorted(dimensions)}; use the likelihood ratio."
            raise ValueError(msg)
        return GatedPairs(cost, offered_index, innovations)

    def measurements_through(
        self, scan: Scan, model_id: str
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return the scan's z and R as ``model_id`` sees them: its own, or a marginal's."""
        if model_id == scan.model_id:
            return scan.measurements, scan.noise_covariance
        model = self.models.get(model_id)
        own_model = self.models[scan.model_id]
        if not (isinstance(model, MarginalMeasurement) and model.base is own_model):
            msg = f"the selector offered {model_id!r}: not {scan.model_id!r} or a marginal of it."
            raise ValueError(msg)
        components = np.asarray(model.indices)
        noise = scan.noise_covariance[:, components[:, None], components[None, :]]
        return scan.measurements[:, components], noise

    def innovations_through(
        self,
        bank: TrackBank,
        model: MeasurementModel,
        measurements: NDArray[np.float64],
        noise: NDArray[np.float64],
    ) -> ModelInnovations:
        """Return every pair's innovation through ``model``, by the one filter or the IMM."""
        if not isinstance(self.motion, InteractingMultipleModel):
            innovation = innovate(bank, model, self.linearisation, measurements, noise)
            return ModelInnovations(innovation, ())
        combined, modes = imm_innovate(bank, model, self.linearisation, measurements, noise)
        return ModelInnovations(combined, modes)

    # Update.
    def update(self, bank: TrackBank, pairs: GatedPairs, assigned: ArrayLike) -> TrackBank:
        """Correct each row with its ``assigned`` measurement (-1 none), and record its NIS.

        A row is corrected through the model its pair passed the gate through.
        """
        measurement = np.asarray(assigned, dtype=np.intp)
        assigned_rows = np.flatnonzero(measurement >= 0)
        offered_index_of_row = np.full(bank.n_tracks, -1, dtype=np.intp)
        offered_index_of_row[assigned_rows] = pairs.offered_index[
            assigned_rows, measurement[assigned_rows]
        ]
        nis, measurement_index = bank.nis.copy(), bank.measurement_index.copy()
        # One batched correction per model offered: a few, each over its own rows.
        for index, model_innovations in enumerate(pairs.innovations):
            rows_through = np.flatnonzero(offered_index_of_row == index)
            assigned_through = np.full(bank.n_tracks, -1, dtype=np.intp)
            assigned_through[rows_through] = measurement[rows_through]
            bank = self.update_through(bank, model_innovations, assigned_through)
            through_nis = model_innovations.innovation.nis
            nis[rows_through] = through_nis[rows_through, measurement[rows_through]]
        measurement_index[assigned_rows] = measurement[assigned_rows]
        return replace(bank, nis=nis, measurement_index=measurement_index)

    def update_through(
        self, bank: TrackBank, model_innovations: ModelInnovations, assigned: ArrayLike
    ) -> TrackBank:
        """Correct each row with its ``assigned`` measurement (-1 none), by filter or IMM."""
        measurement = np.asarray(assigned, dtype=np.intp)
        if not isinstance(self.motion, InteractingMultipleModel):
            return update(bank, model_innovations.innovation, measurement)
        # The IMM corrects every row by one-hot weights; -1, no measurement, is the last column.
        innovation = model_innovations.innovation
        one_hot = np.zeros((bank.n_tracks, innovation.nis.shape[1] + 1))
        one_hot[np.arange(bank.n_tracks), measurement] = 1.0
        return imm_update(bank, innovation, model_innovations.modes, one_hot)

    def update_by_weights(
        self, bank: TrackBank, pairs: GatedPairs, weights: ArrayLike, existence: ArrayLike | None
    ) -> tuple[TrackBank, NDArray[np.bool_]]:
        """Correct every row by its association weights; return the bank and each row's hit.

        ``weights`` is ``(n_tracks, n_meas + 1)``, the last column on no measurement. A row's
        hit is a measurement likelier than none, its measurements' weights summing over one
        half; it records the likeliest as the measurement it took, with that pair's NIS.
        ``existence``, the association's posterior, replaces each row's; None leaves it.
        """
        row_weights = np.asarray(weights, dtype=np.float64)
        innovation, modes = pairs.innovations[0].innovation, pairs.innovations[0].modes
        if not isinstance(self.motion, InteractingMultipleModel):
            bank = update_weighted(bank, innovation, row_weights)
        else:
            bank = imm_update(bank, innovation, modes, row_weights)
        on_measurements = row_weights[:, :-1]
        hit = np.asarray(on_measurements.sum(axis=1) > 0.5, dtype=bool)
        measurement_index = np.full(bank.n_tracks, -1, dtype=np.int64)
        nis = np.full(bank.n_tracks, np.nan)
        if on_measurements.shape[1]:
            likeliest = on_measurements.argmax(axis=1)
            measurement_index[hit] = likeliest[hit]
            nis[hit] = innovation.nis[np.flatnonzero(hit), likeliest[hit]]
        if existence is not None:
            # Round-off can leave a sure target at 1 + eps, which the next scan would refuse.
            posterior = np.clip(existence, np.finfo(float).tiny, 1.0)
            bank = replace(bank, existence=posterior)
        return replace(bank, nis=nis, measurement_index=measurement_index), hit
