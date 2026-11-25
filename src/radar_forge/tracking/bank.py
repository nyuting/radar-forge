r"""The track bank: every track a row of one immutable struct of arrays.

:class:`TrackBank` holds the state, covariance, time, status, counts and existence of every
track, and an IMM bank's modes, each column with the track as its first axis; its methods
append, take, join and compact rows, and validate once, in :meth:`TrackBank.append`.
:class:`TrackStatus` is a track's place in its life, :func:`is_confirmed` says which statuses
are a confirmed track's, and :class:`TrackSnapshot` is a frozen copy of one row.

References
----------
.. [1] Y. Bar-Shalom, X. R. Li and T. Kirubarajan, *Estimation with Applications to Tracking
       and Navigation*, Wiley, 2001.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from enum import IntEnum
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from radar_forge.tracking.motion import CoordinateLayout, check_covariances

__all__ = ["TrackBank", "TrackSnapshot", "TrackStatus", "is_confirmed"]


class TrackStatus(IntEnum):
    """A track's place in its life, stored as int8; ``DELETED`` is reported once, then dropped."""

    TENTATIVE = 0
    CONFIRMED = 1
    COASTING = 2
    DELETED = 3


def is_confirmed(status: ArrayLike) -> NDArray[np.bool_]:
    """Return which statuses are a confirmed track's: with a hit this scan, or coasting."""
    return np.isin(status, (TrackStatus.CONFIRMED, TrackStatus.COASTING))


@dataclass(frozen=True, eq=False)
class TrackSnapshot:
    """A frozen copy of one bank row; ``nis`` and ``measurement_index`` are None without one."""

    track_id: int
    status: TrackStatus
    mean: NDArray[np.float64]
    covariance: NDArray[np.float64]
    time_s: float
    nis: float | None
    measurement_index: int | None
    n_hits: int
    n_misses: int


def _column(value: ArrayLike, n_rows: int, dtype: type[np.generic], name: str) -> NDArray[Any]:
    """Return one column of new rows, checked to have one entry per row."""
    column = np.array(value, dtype=dtype)
    if column.shape != (n_rows,):
        msg = f"{name} must have shape ({n_rows},); got {column.shape}."
        raise ValueError(msg)
    return column


@dataclass(frozen=True, eq=False)
class TrackBank:
    """Every track as one row: ``mean`` ``(n_tracks, n_state)``, ``covariance`` stacked.

    Treat it as immutable; every function returns a new bank. :meth:`empty` and
    :meth:`append` validate, the constructor trusts. The counts are int32 (a birth is one scan
    and one hit), ``status`` int8 :class:`TrackStatus`, ``nis`` NaN and ``measurement_index``
    -1 for a row with no measurement this scan. ``existence`` is the probability the target is
    real (1 unless an existence policy runs). An IMM bank's ``mean`` and ``covariance`` are the
    mixture's, with each mode's in ``mode_mean`` ``(n_tracks, n_modes, n_state)``,
    ``mode_covariance`` and ``mode_probability`` ``(n_tracks, n_modes)``; ``n_modes`` is 0
    otherwise. Every column has the track as its first axis, so a row is always one track.

    References
    ----------
    Bar-Shalom [1], §5.2.1 (the state estimate and its covariance).
    """

    state_layout: CoordinateLayout
    mean: NDArray[np.float64]
    covariance: NDArray[np.float64]
    time_s: NDArray[np.float64]
    track_id: NDArray[np.int64]
    status: NDArray[np.int8]
    n_hits: NDArray[np.int32]
    n_misses: NDArray[np.int32]
    n_scans: NDArray[np.int32]
    last_hit_time_s: NDArray[np.float64]
    nis: NDArray[np.float64]
    measurement_index: NDArray[np.int64]
    existence: NDArray[np.float64]
    mode_probability: NDArray[np.float64]
    mode_mean: NDArray[np.float64]
    mode_covariance: NDArray[np.float64]

    @classmethod
    def empty(cls, state_layout: CoordinateLayout, n_modes: int = 0) -> TrackBank:
        """Return a bank with no rows, holding ``n_modes`` IMM modes (0: one model)."""
        n = state_layout.dimension
        columns = {name: np.zeros(0, dtype=dtype) for name, dtype in _DTYPES.items()}
        return cls(
            state_layout,
            np.zeros((0, n)),
            np.zeros((0, n, n)),
            **columns,
            mode_probability=np.zeros((0, n_modes)),
            mode_mean=np.zeros((0, n_modes, n)),
            mode_covariance=np.zeros((0, n_modes, n, n)),
        )

    @property
    def n_tracks(self) -> int:
        """Number of rows."""
        return len(self.track_id)

    @property
    def n_modes(self) -> int:
        """Number of IMM modes; 0 for a one-model bank."""
        return int(self.mode_probability.shape[1])

    def append(
        self,
        mean: ArrayLike,
        covariance: ArrayLike,
        time_s: float,
        track_id: ArrayLike,
        status: ArrayLike,
        measurement_index: ArrayLike | None = None,
        *,
        existence: ArrayLike | None = None,
        mode_probability: ArrayLike | None = None,
    ) -> TrackBank:
        """Return the bank with new rows ``(n_new, n_state)``, validated: the API boundary.

        Every IMM mode starts at the row's mean and covariance, weighted by
        ``mode_probability`` ``(n_modes,)`` or ``(n_new, n_modes)``; ``existence`` defaults
        to 1.
        """
        n_state = self.state_layout.dimension
        new_mean = np.array(mean, dtype=np.float64)
        if new_mean.ndim != 2 or new_mean.shape[1] != n_state or not np.all(np.isfinite(new_mean)):
            msg = f"mean must be finite with shape (n_new, {n_state}); got {new_mean.shape}."
            raise ValueError(msg)
        if not np.isfinite(time_s):
            msg = f"time_s must be finite; got {time_s}."
            raise ValueError(msg)
        n_new = len(new_mean)
        index = np.full(n_new, -1) if measurement_index is None else measurement_index
        new = {
            "mean": new_mean,
            "covariance": check_covariances(covariance, (n_new, n_state, n_state), "covariance"),
            "time_s": np.full(n_new, time_s, dtype=np.float64),
            "track_id": _column(track_id, n_new, np.int64, "track_id"),
            "status": _column(status, n_new, np.int8, "status"),
            "n_hits": np.ones(n_new, dtype=np.int32),
            "n_misses": np.zeros(n_new, dtype=np.int32),
            "n_scans": np.ones(n_new, dtype=np.int32),
            "last_hit_time_s": np.full(n_new, time_s, dtype=np.float64),
            "nis": np.full(n_new, np.nan),
            "measurement_index": _column(index, n_new, np.int64, "measurement_index"),
            "existence": _column(
                np.ones(n_new) if existence is None else existence, n_new, np.float64, "existence"
            ),
        }
        if not np.all(np.isin(new["status"], list(TrackStatus))):
            msg = f"status must hold TrackStatus values; got {new['status'].tolist()}."
            raise ValueError(msg)
        if not np.all((new["existence"] > 0) & (new["existence"] <= 1)):
            msg = f"existence must lie in (0, 1]; got {new['existence'].tolist()}."
            raise ValueError(msg)
        n_modes = self.n_modes
        weights = np.zeros((n_new, n_modes))
        if n_modes:
            weights = weights + np.asarray(mode_probability, dtype=np.float64)
            if not (np.all(weights >= 0) and np.allclose(weights.sum(axis=1), 1.0)):
                msg = f"mode_probability must be ({n_modes},) weights summing to 1."
                raise ValueError(msg)
        new["mode_probability"] = weights
        new["mode_mean"] = np.zeros((n_new, n_modes, n_state)) + new_mean[:, None]
        new["mode_covariance"] = (
            np.zeros((n_new, n_modes, n_state, n_state)) + new["covariance"][:, None]
        )
        columns = {name: np.concatenate([getattr(self, name), new[name]]) for name in new}
        return TrackBank(self.state_layout, **columns)

    def compact(self, keep: ArrayLike) -> TrackBank:
        """Return the rows where ``keep``, ``(n_tracks,)`` bool, is True, in order."""
        return self.take(np.flatnonzero(np.asarray(keep, dtype=bool)))

    def take(self, rows: ArrayLike) -> TrackBank:
        """Return the rows at the indices ``rows``, in that order; a row may repeat."""
        index = np.asarray(rows, dtype=np.intp)
        columns: dict[str, NDArray[Any]] = {
            f.name: getattr(self, f.name)[index] for f in fields(self)[1:]
        }
        return TrackBank(self.state_layout, **columns)

    def join(self, *others: TrackBank) -> TrackBank:
        """Return this bank's rows followed by each other bank's, all of one layout."""
        columns: dict[str, NDArray[Any]] = {
            f.name: np.concatenate([getattr(b, f.name) for b in (self, *others)])
            for f in fields(self)[1:]
        }
        return TrackBank(self.state_layout, **columns)

    def snapshots(self) -> tuple[TrackSnapshot, ...]:
        """Return a frozen, read-only :class:`TrackSnapshot` of each row, in row order."""
        mean, covariance = self.mean.copy(), self.covariance.copy()
        mean.setflags(write=False)
        covariance.setflags(write=False)
        # One Python object per track, for callers such as the pipelines that want objects.
        return tuple(
            TrackSnapshot(
                int(self.track_id[i]),
                TrackStatus(int(self.status[i])),
                mean[i],
                covariance[i],
                float(self.time_s[i]),
                None if np.isnan(self.nis[i]) else float(self.nis[i]),
                None if self.measurement_index[i] < 0 else int(self.measurement_index[i]),
                int(self.n_hits[i]),
                int(self.n_misses[i]),
            )
            for i in range(self.n_tracks)
        )


_DTYPES = {
    "time_s": np.float64,
    "track_id": np.int64,
    "status": np.int8,
    "n_hits": np.int32,
    "n_misses": np.int32,
    "n_scans": np.int32,
    "last_hit_time_s": np.float64,
    "nis": np.float64,
    "measurement_index": np.int64,
    "existence": np.float64,
}
