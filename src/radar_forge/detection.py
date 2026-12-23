r"""Constant-false-alarm-rate (CFAR) detection: a threshold for every cell, its crossings grouped.

The guide page is ``docs/user-guide/05-detection.md``. :func:`cfar_detect` and
:func:`cfar_detect_2d` share one :mod:`scipy.ndimage` engine, which clips the window at an end
that does not wrap and calibrates each cell for the reference cells it keeps. The calibration
assumes independent exponential cells: a tapered, zero-padded or oversampled map crosses more
often than ``pfa``.

References
----------
.. [1] H. M. Finn and R. S. Johnson, "Adaptive detection mode with threshold control as a
       function of spatially sampled clutter-level estimates," *RCA Review*, vol. 29,
       pp. 414-464, 1968. (CA-CFAR.)
.. [2] V. G. Hansen and J. H. Sawyers, "Detectability loss due to 'greatest of' selection
       in a cell-averaging CFAR," *IEEE Trans. AES*, vol. AES-16, no. 1, pp. 115-118, 1980.
.. [3] M. Weiss, "Analysis of some modified cell-averaging CFAR processors in
       multiple-target situations," *IEEE Trans. AES*, vol. AES-18, no. 1, pp. 102-114, 1982.
.. [4] H. Rohling, "Radar CFAR thresholding in clutter and multiple target situations,"
       *IEEE Trans. AES*, vol. AES-19, no. 4, pp. 608-621, 1983. (OS-CFAR, eq. 14.)
.. [5] P. P. Gandhi and S. A. Kassam, "Analysis of CFAR processors in nonhomogeneous
       background," *IEEE Trans. AES*, vol. 24, no. 4, pp. 427-445, 1988. (GO/SO.)
.. [6] M. A. Richards, *Fundamentals of Radar Signal Processing*, 2nd ed., McGraw-Hill,
       2014, §6.5.
.. [7] A. Rosenfeld and J. L. Pfaltz, "Sequential operations in digital picture
       processing," *J. ACM*, vol. 13, no. 4, pp. 471-494, 1966. (Component labelling.)
"""

from __future__ import annotations

import math
import operator
from dataclasses import dataclass
from typing import Literal, get_args

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import ndimage, optimize, sparse, special
from scipy.sparse import csgraph

from radar_forge._periodic import fold
from radar_forge.clustering import mean_shift

__all__ = [
    "CFAR_VARIANTS",
    "CfarVariant",
    "Detection",
    "cfar_detect",
    "cfar_detect_2d",
    "cfar_probability_of_false_alarm",
    "cfar_reference_cell_count",
    "cfar_threshold_factor",
    "cluster_detections",
    "default_os_rank",
    "label_connected_cells",
]

CfarVariant = Literal["ca", "go", "so", "os"]
CFAR_VARIANTS: tuple[CfarVariant, ...] = get_args(CfarVariant)


def cfar_reference_cell_count(
    n_train: int | tuple[int, ...], n_guard: int | tuple[int, ...]
) -> int:
    r"""Return :math:`M = \prod_i (2g_i + 2t_i + 1) - \prod_i (2g_i + 1)`, the reference cells.

    Parameters
    ----------
    n_train, n_guard : int or tuple of int
        Cells per side, one count per window axis; a bare int is one axis.

    References
    ----------
    Richards [6]_, §6.5.
    """
    train, guard = _window(n_train, n_guard)
    outer = math.prod(2 * (g + t) + 1 for t, g in zip(train, guard, strict=True))
    return outer - math.prod(2 * g + 1 for g in guard)


def default_os_rank(n_train: int) -> int:
    r"""Return Rohling's OS-CFAR rank :math:`k = \mathrm{round}(3M/4)`, ``M = 2 * n_train``.

    References
    ----------
    Rohling [4]_, the recommended :math:`k \approx 3M/4`.
    """
    return max(1, round(1.5 * n_train))


def cfar_probability_of_false_alarm(
    alpha_linear: ArrayLike, *, n_train: int, variant: CfarVariant = "ca", rank: int | None = None
) -> NDArray[np.float64]:
    r"""Return the closed-form :math:`P_{fa}` of a CFAR detector for :math:`M = 2N` cells.

    With :math:`\beta = \alpha / N`, CA is :math:`(1 + \alpha/M)^{-M}`, OS is
    :math:`\prod_{i=0}^{k-1} (M-i)/(M-i+\alpha)` (Rohling's gamma ratio), and SO and GO are
    :math:`2(1+\beta)^{-N} I_x(N, N)` with :math:`x = (1+\beta)/(2+\beta)` and
    :math:`1/(2+\beta)`: the negative-binomial series of [5]_ summed as a regularised
    incomplete beta function, so GO is not a difference of near-equal terms.

    Parameters
    ----------
    n_train : int
        :math:`N`; for an N-D footprint pass ``cfar_reference_cell_count(...) // 2``.
    rank : int, optional
        OS rank :math:`k` in ``1 .. 2N``, default :func:`default_os_rank`; ignored otherwise.

    References
    ----------
    Richards [6]_, §6.5 (CA); Rohling [4]_, eq. 14 (OS); Gandhi and Kassam [5]_ (GO, SO).
    """
    alpha = np.asarray(alpha_linear, dtype=np.float64)
    if not np.all(np.isfinite(alpha) & (alpha > 0.0)):
        msg = f"alpha_linear must be a finite positive threshold factor, got {alpha_linear!r}."
        raise ValueError(msg)
    n_reference = cfar_reference_cell_count(n_train, 0)
    k = _rank(rank, n_reference) if variant == "os" else 0
    return _probability_of_false_alarm(alpha, n_reference, _variant(variant), k)


def _probability_of_false_alarm(
    alpha: NDArray[np.float64], n_reference: int, variant: str, rank: int
) -> NDArray[np.float64]:
    """Closed-form Pfa for ``n_reference`` cells (``rank`` for OS only).

    CA and OS take any count; GO and SO take an even one, two halves of ``n_reference // 2``.
    """
    if variant == "ca":
        return np.asarray((1.0 + alpha / n_reference) ** -n_reference, dtype=np.float64)
    if variant == "os":
        # The product form of Rohling's gamma ratio: summing k short logs keeps the digits
        # that differencing four large gammaln values loses when alpha is large.
        n_left = np.arange(n_reference, n_reference - rank, -1, dtype=np.float64)
        log_pfa = -np.log1p(np.asarray(alpha, dtype=np.float64)[..., None] / n_left).sum(axis=-1)
        return np.asarray(np.exp(log_pfa), dtype=np.float64)
    n_half = n_reference // 2
    beta = alpha / n_half
    x = (1.0 + beta) / (2.0 + beta) if variant == "so" else 1.0 / (2.0 + beta)
    return np.asarray(2.0 * (1.0 + beta) ** -n_half * special.betainc(n_half, n_half, x))


def cfar_threshold_factor(
    *, pfa: float, n_train: int, variant: CfarVariant = "ca", rank: int | None = None
) -> float:
    r"""Return the factor :math:`\alpha` that inverts :func:`cfar_probability_of_false_alarm`.

    CA is closed form, :math:`\alpha = M (P_{fa}^{-1/M} - 1)`; GO, SO and OS are found by
    :func:`scipy.optimize.brentq` on :math:`\ln \alpha`.

    References
    ----------
    Richards [6]_, §6.5.

    Examples
    --------
    >>> from radar_forge.units import power_to_db
    >>> round(float(power_to_db(cfar_threshold_factor(pfa=1e-5, n_train=16))), 3)
    11.417
    """
    n_reference = cfar_reference_cell_count(n_train, 0)
    k = _rank(rank, n_reference) if variant == "os" else 0
    return _threshold_factor(_pfa_checked(pfa), n_reference, _variant(variant), k)


# A pfa that needs a factor above this means the window is too small, not the bracket.
_MAX_THRESHOLD_FACTOR = 1.0e12


def _threshold_factor(pfa: float, n_reference: int, variant: str, rank: int) -> float:
    """Invert :func:`_probability_of_false_alarm` at ``pfa``."""
    if variant == "ca":
        # expm1 keeps the digits that P^(-1/M) - 1 loses when M is large.
        return float(n_reference * math.expm1(-math.log(pfa) / n_reference))

    def excess(log_alpha: float) -> float:
        alpha = np.asarray(math.exp(log_alpha))
        pfa_of_alpha = float(_probability_of_false_alarm(alpha, n_reference, variant, rank))
        return math.log(max(pfa_of_alpha, np.finfo(float).tiny)) - math.log(pfa)

    upper = math.log(_MAX_THRESHOLD_FACTOR)
    if excess(upper) > 0.0:
        msg = (
            f"no threshold factor below {_MAX_THRESHOLD_FACTOR:g} reaches pfa={pfa!r} with "
            f"{n_reference} reference cells; widen the window."
        )
        raise ValueError(msg)
    return math.exp(optimize.brentq(excess, -upper, upper, xtol=1e-14))


def cfar_detect(
    power_w: ArrayLike,
    pfa: float,
    *,
    n_train: int,
    n_guard: int = 1,
    variant: CfarVariant = "ca",
    rank: int | None = None,
    axis: int = -1,
    wrap: bool = False,
) -> tuple[NDArray[np.bool_], NDArray[np.float64]]:
    """Detect the cells above a CFAR threshold from a window of training cells along one axis.

    Parameters
    ----------
    power_w : array_like
        Square-law power, non-negative, e.g. ``np.abs(rd_map) ** 2``.
    n_train, n_guard : int
        Cells per side; set ``n_guard`` to cover a target's spread.
    variant : {"ca", "go", "so", "os"}
        The noise estimate: the mean of the reference cells [1]_, the greater or smaller of
        the two half-window means [2]_ [3]_, or the ``rank``-th smallest cell [4]_.

    Returns
    -------
    tuple of numpy.ndarray
        ``(detected, threshold_w)``, each the shape of ``power_w``; ``nan`` where untested.

    References
    ----------
    Richards [6]_, §6.5.
    """
    values_w = _power(power_w, min_ndim=1)
    axes = (_axis(axis, values_w.ndim),)
    threshold_w, _, _ = _cfar(values_w, pfa, (n_train,), (n_guard,), variant, rank, axes, (wrap,))
    return values_w > threshold_w, threshold_w


def cfar_detect_2d(
    power_w: ArrayLike,
    pfa: float,
    *,
    n_train: tuple[int, int],
    n_guard: tuple[int, int],
    variant: CfarVariant = "ca",
    rank: int | None = None,
    wrap_axes: tuple[int, ...] = (),
) -> tuple[NDArray[np.bool_], NDArray[np.float64]]:
    """Detect the cells above a CFAR threshold from a ring over the last two axes.

    ``variant`` and ``rank`` are as in :func:`cfar_detect`. GO and SO split the ring
    into the cells beyond the cell under test along the last axis, plus those beyond it along
    the first in its own column, and the mirror image of that.

    Parameters
    ----------
    power_w : array_like
        Square-law power, at least 2-D, e.g. ``(n_doppler, n_range)``.
    n_train, n_guard : tuple of int
        Cells per side for the last two axes. Both zero on one axis gives :func:`cfar_detect`
        along the other; ``n_train`` zero with ``n_guard`` non-zero is refused.
    wrap_axes : tuple of int, optional
        Circular axes among the last two, counted from the end: ``(-2,)`` for Doppler.

    Returns
    -------
    tuple of numpy.ndarray
        ``(detected, threshold_w)``, each the shape of ``power_w``; ``nan`` where untested.
    """
    values_w = _power(power_w, min_ndim=2)
    circular_axes = {_axis(axis, values_w.ndim) for axis in wrap_axes}
    axes = (values_w.ndim - 2, values_w.ndim - 1)
    if not circular_axes <= set(axes):
        msg = f"wrap_axes {wrap_axes!r} must be among the last two axes."
        raise ValueError(msg)
    circular = tuple(axis in circular_axes for axis in axes)
    threshold_w, _, _ = _cfar(values_w, pfa, n_train, n_guard, variant, rank, axes, circular)
    return values_w > threshold_w, threshold_w


def _cfar(
    power_w: NDArray[np.float64],
    pfa: float,
    n_train: tuple[int, ...],
    n_guard: tuple[int, ...],
    variant: str,
    rank: int | None,
    axes: tuple[int, ...],
    circular: tuple[bool, ...],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Return ``(threshold_w, noise_estimate_w, alpha_linear)``; ``alpha_linear`` broadcasts.

    The footprint spans ``axes``, with one ``n_train``, ``n_guard`` and ``circular`` entry each.
    In order: check the window; pad each circular axis with a margin of wrapped cells; estimate
    each cell's noise, the footprint clipped at the ends of the other axes
    (:func:`_noise_estimate_w`); give each cell the factor for the reference cells it keeps
    (:func:`_recalibrated_factor`); multiply. Callers compare the power with the threshold;
    only the tests read the estimate and the factor.
    """
    train, guard = _window(n_train, n_guard)
    if len(train) != len(axes):
        msg = f"n_train and n_guard need one count per window axis ({len(axes)}), got {n_train!r}."
        raise ValueError(msg)
    pfa, variant = _pfa_checked(pfa), _variant(variant)
    margins = [g + t for t, g in zip(train, guard, strict=True)]
    for axis, margin, is_circular in zip(axes, margins, circular, strict=True):
        if is_circular and power_w.shape[axis] < 2 * margin + 1:
            msg = f"circular axis {axis} is shorter than its {2 * margin + 1}-cell window."
            raise ValueError(msg)
    leading, lagging = _footprint(train, guard)
    n_reference = cfar_reference_cell_count(train, guard)
    rank = _rank(rank, n_reference) if variant == "os" else 0

    # Window axes go last, so a footprint of shape (1, ..., 1, *window) filters every line and
    # the per-cell calibration, which depends only on position along them, broadcasts.
    n_window = len(axes)
    values_w = np.moveaxis(power_w, axes, range(-n_window, 0))
    # A circular axis gains one margin of wrapped cells at each end, cropped afterwards.
    pad = [(0, 0)] * (values_w.ndim - n_window)
    pad += [(m, m) if c else (0, 0) for m, c in zip(margins, circular, strict=True)]
    padded_w = np.pad(values_w, pad, mode="wrap") if any(circular) else values_w
    crop = tuple(slice(low, low + n) for (low, _), n in zip(pad, values_w.shape, strict=True))
    halves = (leading, lagging)
    estimate_w, n_kept = _noise_estimate_w(padded_w, crop, halves, n_reference, variant, rank)

    # A loop over the few distinct kept counts, so that each is calibrated once, not per cell.
    counts, inverse = np.unique(n_kept, return_inverse=True)
    alphas = [_recalibrated_factor(pfa, int(m), n_reference, variant, rank) for m in counts]
    alpha_linear = np.array(alphas)[inverse].reshape(n_kept.shape)
    back = (range(-n_window, 0), axes)
    threshold_w = np.moveaxis(alpha_linear * estimate_w, *back)
    return threshold_w, np.moveaxis(estimate_w, *back), np.moveaxis(alpha_linear, *back)


def _footprint(
    train: tuple[int, ...], guard: tuple[int, ...]
) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """Return the leading and lagging halves of the footprint (training box less guard box).

    The leading half is the cells after the cell under test in Fortran order, where the last
    axis is slowest; the lagging half is its mirror image. Each holds M/2 cells.
    """
    box = np.ones([2 * (g + t) + 1 for t, g in zip(train, guard, strict=True)], dtype=bool)
    box[tuple(slice(t, t + 2 * g + 1) for t, g in zip(train, guard, strict=True))] = False
    order = np.arange(box.size).reshape(box.shape, order="F")
    return box & (order > box.size // 2), box & (order < box.size // 2)


def _noise_estimate_w(
    padded_w: NDArray[np.float64],
    crop: tuple[slice, ...],
    halves: tuple[NDArray[np.bool_], NDArray[np.bool_]],
    n_reference: int,
    variant: str,
    rank: int,
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Return each cell's noise estimate, and how many of its reference cells lie in the map.

    The footprint, the two ``halves`` together, spans the last axes of ``padded_w``. Beyond the
    padded map every filter reads zeros (``mode="constant"``), which is what clips the footprint.
    The count has one entry per position along the footprint's axes, the others of length one.
    """
    leading, lagging = halves
    footprint = leading | lagging
    n_window = footprint.ndim
    line_axes = (np.newaxis,) * (padded_w.ndim - n_window)
    ones = np.ones(padded_w.shape[-n_window:])

    def in_map_sum_w(part: NDArray[np.bool_]) -> NDArray[np.float64]:
        sum_w: NDArray[np.float64] = ndimage.correlate(
            padded_w, part[line_axes].astype(float), mode="constant"
        )
        return sum_w[crop]

    def in_map_count(part: NDArray[np.bool_]) -> NDArray[np.int64]:
        """How many of the ``part``'s cells lie in the map, per position along the window axes."""
        count = ndimage.correlate(ones, part.astype(float), mode="constant")[crop[-n_window:]]
        return np.asarray(np.rint(count), dtype=np.int64)[line_axes]

    n_kept = in_map_count(footprint)
    if variant == "os":
        # OS: the rank-th smallest reference cell (Rohling [4]). A leading length-1 axis: on a
        # 1-D array SciPy's rank filter takes a fast path that ranks the whole window, guard
        # cells and the cell under test included.
        rank_w = ndimage.rank_filter(
            padded_w[np.newaxis],
            rank - 1,
            footprint=footprint[line_axes][np.newaxis],
            mode="constant",
        )[0]
        return rank_w[crop], n_kept
    if variant == "ca":
        # CA: the mean of the reference cells kept (Finn and Johnson [1]).
        return in_map_sum_w(footprint) / np.maximum(n_kept, 1), n_kept
    # GO and SO: the greater or smaller half-window mean (Hansen and Sawyers [2], Weiss [3]).
    lead_w, lag_w = in_map_sum_w(leading), in_map_sum_w(lagging)
    n_lead, n_lag = in_map_count(leading), in_map_count(lagging)
    pick = np.maximum if variant == "go" else np.minimum
    halves_w = pick(lead_w / np.maximum(n_lead, 1), lag_w / np.maximum(n_lag, 1))
    mean_w = (lead_w + lag_w) / np.maximum(n_kept, 1)
    return np.where(n_kept == n_reference, halves_w, mean_w), n_kept


def _recalibrated_factor(
    pfa: float, n_kept: int, n_reference: int, variant: str, rank: int
) -> float:
    """Return the factor of a cell that keeps ``n_kept`` of its ``n_reference`` reference cells.

    CA uses its ``n_kept``. GO and SO need two equal halves, so where clipped they fall back
    to CA. OS reads the missing cells as zero, which sorts first, so rank k becomes
    k - missing; below 1 the cell is not tested (``nan``).
    """
    if variant == "os":
        rank_in_map = rank - (n_reference - n_kept)
        return _threshold_factor(pfa, n_kept, "os", rank_in_map) if rank_in_map >= 1 else math.nan
    if n_kept == 0:
        return math.nan
    return _threshold_factor(pfa, n_kept, "ca" if n_kept < n_reference else variant, 0)


@dataclass(frozen=True)
class Detection:
    """One detection: a group of threshold crossings, reduced to its peak and centroid.

    Attributes
    ----------
    peak_index : tuple of int
        The group's strongest cell; a tie goes to the first in C order.
    centroid_index : tuple of float
        Power-weighted centroid in fractional cell indices; in ``[0, n)`` on a circular axis.
    cfar_threshold_w : float
        Threshold at the peak cell, or ``nan`` if :func:`cluster_detections` was given none.
    """

    peak_index: tuple[int, ...]
    centroid_index: tuple[float, ...]
    peak_power_w: float
    total_power_w: float
    n_cells: int
    cfar_threshold_w: float = math.nan


def cluster_detections(
    mask: ArrayLike,
    power_w: ArrayLike,
    *,
    threshold_w: ArrayLike | None = None,
    connectivity: int = 1,
    wrap_axes: tuple[int, ...] = (),
    bandwidth_bins: ArrayLike | None = None,
) -> list[Detection]:
    """Return one :class:`Detection` per group of crossings, strongest peak first.

    A group is a connected set of crossings (:func:`label_connected_cells`) or, with
    ``bandwidth_bins``, the crossings that climb to one mode of the power under
    :func:`radar_forge.clustering.mean_shift`. Each index follows the axes of ``mask``: on a
    range-Doppler map, ``(doppler, range)``.

    Parameters
    ----------
    wrap_axes : tuple of int, optional
        Circular axes, counted from the end: ``(-2,)`` for Doppler.
    bandwidth_bins : array_like, optional
        Mean-shift window radius in bins, one per axis or a scalar; ``connectivity`` is
        then unused.

    Examples
    --------
    >>> power_w = np.zeros(16)
    >>> power_w[[15, 0]] = 4.0
    >>> [d.centroid_index for d in cluster_detections(power_w > 0, power_w, wrap_axes=(-1,))]
    [(15.5,)]
    """
    flags = np.asarray(mask, dtype=bool)
    values_w = _power(power_w, min_ndim=1)
    at_peak_w = None if threshold_w is None else np.asarray(threshold_w, dtype=np.float64)
    shapes = {flags.shape, values_w.shape} | ({at_peak_w.shape} if at_peak_w is not None else set())
    if len(shapes) > 1:
        msg = f"mask {flags.shape}, power_w {values_w.shape} and threshold_w do not match."
        raise ValueError(msg)
    cells, label_of, n_groups = _label_cells(flags, connectivity, wrap_axes)
    if n_groups == 0:
        return []
    value_w = values_w.ravel()[cells]
    coords = np.unravel_index(cells, flags.shape)
    cell_indices = np.stack(coords, axis=1)
    circular_axes = {_axis(axis, flags.ndim) for axis in wrap_axes}
    if bandwidth_bins is not None:
        period = [n if axis in circular_axes else math.nan for axis, n in enumerate(flags.shape)]
        label_of, modes = mean_shift(cell_indices, bandwidth_bins, weights=value_w, period=period)
        n_groups = len(modes)
    n_cells = np.bincount(label_of, minlength=n_groups)
    total_w = np.bincount(label_of, weights=value_w, minlength=n_groups)
    # Sorted by group, then by falling power, then in C order, each group's cells are
    # contiguous and its first is its peak.
    by_group_then_power = np.lexsort((cells, -value_w, label_of))
    first_of_group = np.cumsum(n_cells) - n_cells
    peaks = cell_indices[by_group_then_power[first_of_group]]
    centroids = np.empty((n_groups, flags.ndim))
    # One pass per axis, of which there are one or two.
    for axis, coord in enumerate(coords):
        n, is_circular = flags.shape[axis], axis in circular_axes
        # A circular axis measures from the peak the short way round; a group spans under half.
        offset = fold(coord - peaks[label_of, axis], n, lower=-(n // 2)) if is_circular else coord
        moment_w = np.bincount(label_of, weights=value_w * offset, minlength=n_groups)
        # A group with no power has no weighted centroid: nan.
        mean = np.divide(moment_w, total_w, out=np.full(n_groups, np.nan), where=total_w > 0.0)
        centroids[:, axis] = fold(peaks[:, axis] + mean, n, lower=0.0) if is_circular else mean
    found = [
        Detection(
            peak_index=tuple(int(i) for i in peak),
            centroid_index=tuple(float(c) for c in centroid),
            peak_power_w=float(values_w[tuple(peak)]),
            total_power_w=float(total),
            n_cells=int(count),
            cfar_threshold_w=math.nan if at_peak_w is None else float(at_peak_w[tuple(peak)]),
        )
        for peak, centroid, total, count in zip(peaks, centroids, total_w, n_cells, strict=True)
    ]
    return sorted(found, key=lambda detection: detection.peak_power_w, reverse=True)


def label_connected_cells(
    mask: ArrayLike, *, connectivity: int = 1, wrap_axes: tuple[int, ...] = ()
) -> tuple[NDArray[np.int_], int]:
    """Return ``(labels, n_groups)``: each connected group of True cells labelled 1, 2, ...

    Groups are numbered in C order of their first cell; an axis in ``wrap_axes`` joins its two
    ends. Only the True cells are visited, so the cost grows with the crossings, not the map.

    Parameters
    ----------
    connectivity : int, optional
        ``1`` (default) joins face neighbours only; ``mask.ndim`` joins corners too.

    References
    ----------
    Rosenfeld and Pfaltz [7]_.
    """
    flags = np.asarray(mask, dtype=bool)
    cells, label_of, n_groups = _label_cells(flags, connectivity, wrap_axes)
    labels = np.zeros(flags.shape, dtype=np.int_)
    labels.reshape(-1)[cells] = label_of + 1
    return labels, n_groups


def _label_cells(
    flags: NDArray[np.bool_], connectivity: int, wrap_axes: tuple[int, ...]
) -> tuple[NDArray[np.intp], NDArray[np.intp], int]:
    """Return ``(cells, label_of, n_groups)`` for the True cells of ``flags``.

    ``cells`` holds their flat C-order indices and ``label_of`` each one's group, 0, 1, ... in
    order of first cell.
    """
    if not 1 <= connectivity <= max(1, flags.ndim):
        msg = f"connectivity must be between 1 and mask.ndim ({flags.ndim}), got {connectivity!r}."
        raise ValueError(msg)
    circular_axes = {_axis(axis, flags.ndim) for axis in wrap_axes}
    cells = np.flatnonzero(flags)
    if cells.size == 0:
        return cells, cells, 0
    coords = np.unravel_index(cells, flags.shape)
    # Only the entries at flagged cells are ever read.
    row_in_cells = np.empty(flags.size, dtype=np.intp)
    row_in_cells[cells] = np.arange(cells.size)
    # The offsets after the centre in C order, so that each pair of neighbours is met once.
    offsets = np.argwhere(ndimage.generate_binary_structure(flags.ndim, connectivity)) - 1
    first, second = [], []
    # A loop over the neighbour offsets, two or four on a map, not over the cells.
    for offset in offsets[len(offsets) // 2 + 1 :]:
        inside = np.ones(cells.size, dtype=bool)
        stepped = []
        for axis, (coord, step) in enumerate(zip(coords, offset, strict=True)):
            moved = coord + step
            if axis in circular_axes:
                moved %= flags.shape[axis]
            else:
                inside &= (moved >= 0) & (moved < flags.shape[axis])
            stepped.append(moved)
        neighbour = np.ravel_multi_index(stepped, flags.shape, mode="clip")
        joined = inside & flags.reshape(-1)[neighbour]
        first.append(np.flatnonzero(joined))
        second.append(row_in_cells[neighbour[joined]])
    rows, columns = np.concatenate(first), np.concatenate(second)
    graph = sparse.coo_array(
        (np.ones(rows.size, dtype=bool), (rows, columns)), shape=(cells.size, cells.size)
    )
    n_groups, label_of = csgraph.connected_components(graph, directed=False)
    return cells, np.asarray(label_of, dtype=np.intp), int(n_groups)


def _power(power_w: ArrayLike, *, min_ndim: int) -> NDArray[np.float64]:
    """Return ``power_w`` as float64: the one data scan, at the public boundary.

    A nan or inf would spread into every window that holds it.
    """
    values_w = np.asarray(power_w, dtype=np.float64)
    if values_w.ndim < min_ndim:
        msg = f"power_w must have at least {min_ndim} dimension(s), got {values_w.ndim}."
        raise ValueError(msg)
    if not np.all(np.isfinite(values_w) & (values_w >= 0.0)):
        msg = "power_w must be finite and non-negative: pass |x| ** 2, not an amplitude or dB."
        raise ValueError(msg)
    return values_w


def _axis(axis: int, ndim: int) -> int:
    if not -ndim <= axis < ndim:
        msg = f"axis {axis} is out of bounds for an array of dimension {ndim}."
        raise ValueError(msg)
    return axis % ndim


def _window(
    n_train: int | tuple[int, ...], n_guard: int | tuple[int, ...]
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Check per-axis window counts and return them as tuples of Python ints."""
    try:
        train = tuple(operator.index(t) for t in np.atleast_1d(n_train).tolist())
        guard = tuple(operator.index(g) for g in np.atleast_1d(n_guard).tolist())
    except TypeError:
        train = guard = ()
    if not train or len(train) != len(guard):
        msg = f"n_train {n_train!r} and n_guard {n_guard!r} must be integers, one per axis."
        raise ValueError(msg)
    if min(guard) < 0:
        msg = f"n_guard must be non-negative, got {n_guard!r}."
        raise ValueError(msg)
    if min(train) < 0 or max(train) < 1:
        msg = f"n_train must be at least 1 (zero on all but one axis), got {n_train!r}."
        raise ValueError(msg)
    if any(t == 0 and g > 0 for t, g in zip(train, guard, strict=True)):
        # A guard with no training beside it would widen the ring, not remove the axis.
        msg = f"n_guard must be zero on an axis where n_train is, got {n_train!r}, {n_guard!r}."
        raise ValueError(msg)
    return train, guard


def _pfa_checked(pfa: float) -> float:
    if not 0.0 < pfa < 1.0:
        msg = f"pfa must be a probability in the open interval (0, 1), got {pfa!r}."
        raise ValueError(msg)
    return float(pfa)


def _variant(variant: str) -> str:
    if variant not in CFAR_VARIANTS:
        msg = f"variant must be one of {CFAR_VARIANTS!r}, got {variant!r}."
        raise ValueError(msg)
    return variant


def _rank(rank: int | None, n_reference: int) -> int:
    """Return the OS rank, defaulting to round(3M/4), checked against ``1 .. M``."""
    k = default_os_rank(n_reference // 2) if rank is None else rank
    if isinstance(k, bool) or not isinstance(k, int | np.integer):
        msg = f"rank must be an integer, got {k!r}."
        raise ValueError(msg)
    if not 1 <= k <= n_reference:
        msg = f"rank must be a one-based index into the {n_reference} reference cells, got {k!r}."
        raise ValueError(msg)
    return k
