r"""Leakage and near-clutter cancellation: least squares on delayed copies of the radar's code.

The guide page is ``docs/user-guide/09-leakage-cancellation.md``. Every canceller takes
``reference``, the code :math:`x`, before ``surveillance``, the stream :math:`s`, each one CPI of
:math:`N N_s` samples of a circular stream: tap :math:`k` reads :math:`x[(n - k) \bmod N N_s]`.
The path is :func:`least_squares_cancel`, then :func:`ls_weights` per window; ``_lag_sums``,
``_assemble``, ``_edge_sums`` and ``_shear`` build each window's Gram without forming :math:`X`.

References
----------
.. [1] B. Widrow, J. R. Glover, J. M. McCool, J. Kaunitz, C. S. Williams, R. H. Hearn et al.,
       "Adaptive noise cancelling: principles and applications," *Proc. IEEE*, vol. 63, no. 12,
       pp. 1692-1716, 1975.
.. [2] S. Haykin, *Adaptive Filter Theory*, 5th ed., Pearson, 2014.
.. [3] L. Anttila, D. Korpi, V. Syrjälä and M. Valkama, "Cancellation of power amplifier
       induced nonlinear self-interference in full-duplex transceivers," *Proc. Asilomar Conf.
       Signals, Systems and Computers*, pp. 1193-1198, 2013 (arXiv:1401.3129).
.. [4] F. Colone, C. Palmarini, T. Martelli and E. Tilli, "Sliding extensive cancellation
       algorithm for disturbance removal in passive radar," *IEEE Trans. Aerosp. Electron.
       Syst.*, vol. 52, no. 3, pp. 1309-1326, 2016.
.. [5] J. J. Bussgang, "Crosscorrelation functions of amplitude-distorted Gaussian signals,"
       MIT Research Laboratory of Electronics, Tech. Rep. 216, 1952.
.. [6] N. J. Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed., SIAM, 2002.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import cho_factor, cho_solve, lapack
from scipy.signal import fftconvolve

from radar_forge import _validation
from radar_forge.units import power_to_db

if TYPE_CHECKING:
    from radar_forge.settings import CancellationSettings

# A chunked loop keeps at most about this many bytes of temporaries, so a CPI of 10^6 samples
# with hundreds of basis columns fits in memory. The chunk count depends only on the shapes, and
# each chunk's sums are independent, so chunking never changes a result.
_CHUNK_BYTES = 16 * 2**20

__all__ = [
    "CancellationResult",
    "cancel",
    "cancellation_depth_db",
    "delay_basis_gram",
    "distortion_fraction_linear",
    "doppler_notch_response_linear",
    "expected_cancellation_depth_db",
    "fill_notch",
    "least_squares_cancel",
    "ls_cancel",
    "ls_cancel_batched",
    "ls_cancel_sliding",
    "ls_weights",
    "parallel_hammerstein_basis",
    "wiener_smi",
]


@dataclass(frozen=True)
class CancellationResult:
    """A canceller's output: the residual stream, and each block's weights and Gram condition.

    ``weights`` is ``(n_blocks, n_basis)``, order-major as the basis; ``gram_condition_number``
    ``(n_blocks,)`` is the 1-norm condition of each block's (loaded) Gram matrix.
    """

    residual: NDArray[np.complex128]
    weights: NDArray[np.complex128]
    gram_condition_number: NDArray[np.float64]


def parallel_hammerstein_basis(
    reference: ArrayLike,
    n_taps: int,
    odd_orders: Sequence[int] = (1,),
    start: int = 0,
    stop: int | None = None,
) -> NDArray[np.complex128]:
    r"""Return the basis rows ``start`` to ``stop``, ``(stop - start, n_taps * len(odd_orders))``.

    Column :math:`qK + k` is :math:`|x[n-k]|^{o_q-1} x[n-k]`, delayed circularly (Anttila [3]_
    eq. (1)). Explicit, so for a short window: the cancellers never build it.
    """
    order_sequences = _odd_order_sequences(_as_stream(reference), odd_orders)
    n_samples = order_sequences.shape[1]
    stop = n_samples if stop is None else stop
    _check_taps(n_taps, n_samples)
    rows = (start + np.arange(stop - start)[:, None] - np.arange(n_taps)[None, :]) % n_samples
    return np.concatenate([sequence[rows] for sequence in order_sequences], axis=1)


def delay_basis_gram(
    reference: ArrayLike,
    surveillance: ArrayLike,
    n_taps: int,
    *,
    start: int,
    stop: int,
    odd_orders: Sequence[int] = (1,),
) -> tuple[NDArray[np.complex128], NDArray[np.complex128]]:
    r"""Return the normal equations of rows ``[start, stop)``: ``(gram (P, P), cross (P,))``.

    ``gram`` is :math:`X^H X` and ``cross`` :math:`X^H s` (Haykin [2]_ §9.5), without forming
    :math:`X`: each order pair's first column by FFT, the rest by recursion, since each column of
    :math:`X` is the one before it a sample later.
    """
    order_sequences = _odd_order_sequences(_as_stream(reference), odd_orders)
    stream = _as_stream(surveillance)
    n_samples = order_sequences.shape[1]
    _check_taps(n_taps, n_samples)
    if not 0 <= start < stop <= n_samples:
        msg = f"need 0 <= start < stop <= {n_samples}; got start={start}, stop={stop}."
        raise ValueError(msg)
    window = order_sequences[:, start:stop]
    # Every tap's reach in the window: its K - 1 samples before, circularly.
    delayed = order_sequences[:, np.arange(start - n_taps + 1, stop) % n_samples]
    first_columns = _correlate(delayed[:, None], window[None, :])
    cross = _correlate(delayed, np.broadcast_to(stream[start:stop], window.shape))
    gram = _assemble(first_columns[None], order_sequences, np.array([start]), np.array([stop]))
    return gram[0], cross.reshape(-1)


def ls_weights(
    gram: ArrayLike, cross: ArrayLike, *, diagonal_loading: float = 0.0
) -> tuple[NDArray[np.complex128], float]:
    r"""Solve :math:`(G + \delta \bar g I) w = c` by Cholesky; return ``(w, condition number)``.

    ``diagonal_loading`` :math:`\delta` is a fraction of the mean diagonal :math:`\bar g`; 0 solves
    the normal equations as they are (Haykin [2]_ §9.5). The condition number, LAPACK's 1-norm
    estimate ``1 / ?pocon`` from the Cholesky factor (Higham [6]_ ch. 15), costs O(P^2), an exact
    one O(P^3).
    """
    matrix = np.array(gram, dtype=np.complex128)
    rhs = np.asarray(cross, dtype=np.complex128)
    size = matrix.shape[0]
    if matrix.shape != (size, size) or rhs.shape != (size,):
        msg = f"need a square gram and a cross of its size; got {matrix.shape} and {rhs.shape}."
        raise ValueError(msg)
    if not 0.0 <= diagonal_loading < math.inf:
        msg = f"diagonal_loading must be a finite fraction >= 0; got {diagonal_loading}."
        raise ValueError(msg)
    matrix[np.diag_indices(size)] += diagonal_loading * np.mean(np.diag(matrix).real)
    factor = cho_factor(matrix, lower=False, check_finite=False)
    reciprocal, _ = lapack.zpocon(factor[0], np.max(np.sum(np.abs(matrix), axis=0)))
    weights: NDArray[np.complex128] = cho_solve(factor, rhs, check_finite=False)
    return weights, float(1.0 / reciprocal)


def least_squares_cancel(
    reference: ArrayLike,
    surveillance: ArrayLike,
    n_taps: int,
    *,
    n_samples_per_batch: int = 0,
    n_samples_extension: int = 0,
    odd_orders: Sequence[int] = (1,),
    diagonal_loading: float = 0.0,
) -> CancellationResult:
    r"""Project the stream off the delay basis, block by block: whole CPI, batched or sliding.

    Each block is filtered with the weights fitted on its window, the block widened by
    ``n_samples_extension`` (whole blocks) each side and clipped to the CPI, Colone's sliding ECA
    [4]_; ``n_samples_per_batch`` 0 is one block, the CPI. When the window is the block and
    ``diagonal_loading`` is 0, :math:`X^H y = 0` on it exactly, the projection of Haykin [2]_
    §9.7. ``odd_orders=(1,)`` is Widrow's two-input canceller [1]_, the code its reference input;
    ``(1, 3)`` the parallel-Hammerstein canceller of Anttila [3]_ §III-B. The notch this cuts is
    :func:`doppler_notch_response_linear`.
    """
    order_sequences = _odd_order_sequences(_as_stream(reference), odd_orders)
    stream = _as_stream(surveillance)
    n_orders, n_samples = order_sequences.shape
    _check_taps(n_taps, n_samples)
    n_samples_per_block = n_samples_per_batch or n_samples
    if (
        n_samples % n_samples_per_block
        or n_samples_extension % n_samples_per_block
        or n_samples_extension < 0
    ):
        msg = "n_samples_per_batch must divide the stream, and n_samples_extension be whole blocks."
        raise ValueError(msg)
    n_blocks = n_samples // n_samples_per_block
    n_extension_blocks = n_samples_extension // n_samples_per_block
    # Words: a block is n_samples_per_block samples that share one w, n_samples_per_batch or the
    # CPI for 0 (the [cancellation] key says batch); its window is the samples that fit w; a
    # segment is one FFT's stretch, dividing a block; a chunk is the windows or segments one pass
    # of a loop holds in memory.
    # order_sequences is (n_orders, N N_s), and P = n_orders K. Per segment, basis_lag_sums
    # (n_orders, n_orders, n_segments, K) is each order pair's first Gram column, and
    # stream_lag_sums (n_orders, n_segments, K) is X^H s.
    # Each block's window, counted in blocks: [first_block, end_block).
    first_block = np.maximum(np.arange(n_blocks) - n_extension_blocks, 0)
    end_block = np.minimum(np.arange(n_blocks) + 1 + n_extension_blocks, n_blocks)
    if np.min(end_block - first_block) * n_samples_per_block < n_taps * n_orders:
        msg = "every fitting window needs at least as many samples as basis columns."
        raise ValueError(msg)
    n_samples_per_segment = _segment_length(n_samples_per_block, n_taps)
    n_segments_per_block = n_samples_per_block // n_samples_per_segment
    basis_lag_sums, stream_lag_sums = _lag_sums(
        order_sequences, stream, n_taps, n_samples_per_segment
    )
    first_segment = first_block * n_segments_per_block
    end_segment = end_block * n_segments_per_block
    window_start, window_stop = (
        first_segment * n_samples_per_segment,
        end_segment * n_samples_per_segment,
    )
    # A window's sums are a difference of running sums over segments: one cumsum serves them all.
    running_basis = np.cumsum(
        np.concatenate([0.0 * basis_lag_sums[:, :, :1], basis_lag_sums], axis=2), axis=2
    )
    running_stream = np.cumsum(
        np.concatenate([0.0 * stream_lag_sums[:, :1], stream_lag_sums], axis=1), axis=1
    )
    window_first_columns = np.moveaxis(
        running_basis[:, :, end_segment] - running_basis[:, :, first_segment], 2, 0
    )
    window_cross = np.moveaxis(
        running_stream[:, end_segment] - running_stream[:, first_segment], 1, 0
    )
    weights = np.empty((n_blocks, n_orders * n_taps), dtype=np.complex128)
    condition = np.empty(n_blocks)
    # Each window: 16 bytes a complex entry, budgeted at two P x P arrays.
    n_windows_per_chunk = _per_chunk(2 * n_taps**2 * n_orders**2 * 16)
    # Chunks of windows bound the Gram stack; within one, each block's fit is an independent
    # solve on its own window: that loop is the algorithm.
    for first in range(0, n_blocks, n_windows_per_chunk):
        chunk = slice(first, first + n_windows_per_chunk)
        grams = _assemble(
            window_first_columns[chunk], order_sequences, window_start[chunk], window_stop[chunk]
        )
        for block, gram in enumerate(grams, start=first):
            weights[block], condition[block] = ls_weights(
                gram, window_cross[block].reshape(-1), diagonal_loading=diagonal_loading
            )
    residual = stream - _weighted_basis(
        order_sequences, weights, n_samples_per_block, n_samples_per_segment
    )
    return CancellationResult(residual, weights, condition)


def ls_cancel(
    reference: ArrayLike,
    surveillance: ArrayLike,
    n_taps: int,
    *,
    odd_orders: Sequence[int] = (1,),
    diagonal_loading: float = 0.0,
) -> CancellationResult:
    """Fit the whole CPI at once: :func:`least_squares_cancel` with one block."""
    return least_squares_cancel(
        reference, surveillance, n_taps, odd_orders=odd_orders, diagonal_loading=diagonal_loading
    )


def ls_cancel_batched(
    reference: ArrayLike,
    surveillance: ArrayLike,
    n_taps: int,
    n_samples_per_batch: int,
    *,
    odd_orders: Sequence[int] = (1,),
    diagonal_loading: float = 0.0,
) -> CancellationResult:
    """Fit each block on itself: :func:`least_squares_cancel` with blocks."""
    return least_squares_cancel(
        reference,
        surveillance,
        n_taps,
        n_samples_per_batch=n_samples_per_batch,
        odd_orders=odd_orders,
        diagonal_loading=diagonal_loading,
    )


def ls_cancel_sliding(
    reference: ArrayLike,
    surveillance: ArrayLike,
    n_taps: int,
    n_samples_per_block: int,
    n_samples_extension: int,
    *,
    odd_orders: Sequence[int] = (1,),
    diagonal_loading: float = 0.0,
) -> CancellationResult:
    """Filter each block with weights from its widened window: :func:`least_squares_cancel`."""
    return least_squares_cancel(
        reference,
        surveillance,
        n_taps,
        n_samples_per_batch=n_samples_per_block,
        n_samples_extension=n_samples_extension,
        odd_orders=odd_orders,
        diagonal_loading=diagonal_loading,
    )


def wiener_smi(reference: ArrayLike, surveillance: ArrayLike, n_taps: int) -> CancellationResult:
    r"""Solve Wiener-Hopf on the biased sample statistics of the CPI, by FFT (Haykin [2]_ §2.4).

    With :math:`N_c = N N_s`, :math:`\hat R[k] = \frac{1}{N_c}\sum_n x[n]\bar x[n-k]` and
    :math:`\hat r[k] = \frac{1}{N_c}\sum_n s[n]\bar x[n-k]`, the record taken as zero outside the
    CPI (the autocorrelation method of Haykin [2]_ §9.2, a Toeplitz :math:`\hat R`), where the
    whole-CPI fit wraps. The weights filter the stream as :func:`ls_cancel`'s do.
    """
    code, stream = _as_stream(reference), _as_stream(surveillance)
    n_samples = code.size
    _check_taps(n_taps, n_samples)
    # Correlating with the code is convolving with it reversed and conjugated.
    code_reversed = np.conjugate(code[::-1])
    lags = slice(n_samples - 1, n_samples - 1 + n_taps)
    autocorrelation = fftconvolve(code, code_reversed)[lags] / n_samples
    cross = fftconvolve(stream, code_reversed)[lags] / n_samples
    lag_difference = np.arange(n_taps)[:, None] - np.arange(n_taps)[None, :]
    gram = np.where(
        lag_difference >= 0,
        autocorrelation[np.abs(lag_difference)],
        np.conj(autocorrelation[np.abs(lag_difference)]),
    )
    weights, condition = ls_weights(gram, cross)
    fit = _weighted_basis(
        code[None, :], weights[None, :], n_samples, _segment_length(n_samples, n_taps)
    )
    return CancellationResult(stream - fit, weights[None, :], np.array([condition]))


def cancel(
    reference: ArrayLike, surveillance: ArrayLike, settings: CancellationSettings | None
) -> CancellationResult:
    """Run a ``[cancellation]`` table's canceller on one stream; none (or no table) passes it.

    ``least_squares`` is :func:`least_squares_cancel`, ``wiener`` is :func:`wiener_smi`.
    """
    stream = np.asarray(surveillance, dtype=np.complex128).reshape(-1)
    if settings is None or settings.method == "none":
        return CancellationResult(stream, np.zeros((0, 0), dtype=np.complex128), np.zeros(0))
    code = np.asarray(reference, dtype=np.complex128).reshape(-1)
    if settings.method == "wiener":
        return wiener_smi(code, stream, settings.n_taps)
    return least_squares_cancel(
        code,
        stream,
        settings.n_taps,
        n_samples_per_batch=settings.n_samples_per_batch,
        n_samples_extension=settings.n_samples_extension,
        odd_orders=settings.odd_orders,
        diagonal_loading=settings.diagonal_loading,
    )


def fill_notch(rd_map: ArrayLike, n_taps: int) -> NDArray[np.complex128]:
    r"""Return a cancelled map with its notch, zero Doppler below lag K, raised to the noise level.

    An unloaded whole-CPI or batched fit empties those cells to round-off (:math:`X^H y = 0`
    summed over the block), where CFAR would weigh round-off against round-off and its crossings
    would depend on the platform. Each cell under the map's median power over ln 2, an
    exponential cell's mean, is raised to it, so it neither crosses a threshold nor pulls down a
    neighbour's; a cell over it, such as a loaded fit's leftover, is kept. Rows are Doppler,
    shifted; ``n_taps`` past the map's lags fills the whole zero-Doppler row.
    """
    n_taps = _validation.count("n_taps", n_taps)
    filled = np.array(rd_map, dtype=np.complex128)
    noise_amplitude = math.sqrt(float(np.median(np.abs(filled) ** 2)) / math.log(2.0))
    notch = filled[filled.shape[0] // 2, :n_taps]
    filled[filled.shape[0] // 2, :n_taps] = np.where(
        np.abs(notch) < noise_amplitude, noise_amplitude, notch
    )
    return filled


def cancellation_depth_db(surveillance: ArrayLike, residual: ArrayLike) -> float:
    r"""Return the cancellation :math:`\mathrm{CA} = \sum|s|^2 / \sum|y|^2` in dB.

    A residual of zero power is cancelled completely: ``inf``. A stream of zero power has nothing
    to cancel, and is refused.
    """
    power_in = float(np.sum(np.abs(np.asarray(surveillance)) ** 2))
    power_out = float(np.sum(np.abs(np.asarray(residual)) ** 2))
    if power_in == 0.0:
        msg = "the surveillance stream has zero power: there is no cancellation to measure."
        raise ValueError(msg)
    if power_out == 0.0:
        return math.inf
    return float(power_to_db(power_in / power_out))


def expected_cancellation_depth_db(
    inr_linear: float, n_basis: int, n_samples: int, inr_uncancelled_linear: float = 0.0
) -> float:
    r"""Return :math:`E[\mathrm{CA}] = (1+\mathrm{INR})/[(1 - P/N_c)(1+\mathrm{INR_{unc}})]`, dB.

    ``inr_linear`` is the disturbance over noise per sample; ``n_samples`` the fit's length
    :math:`N_c`. The projection takes :math:`P/N_c` of the white noise with the disturbance it
    spans (Haykin [2]_, the least-squares residual), and leaves ``inr_uncancelled_linear``, the
    part outside the span.

    Examples
    --------
    >>> round(expected_cancellation_depth_db(12430.13, 192, 819200), 3)  # scenario 005, P1
    40.946
    """
    if not 0 < n_basis < n_samples:
        msg = f"need 0 < n_basis < n_samples; got {n_basis} and {n_samples}."
        raise ValueError(msg)
    for name, ratio in (
        ("inr_linear", inr_linear),
        ("inr_uncancelled_linear", inr_uncancelled_linear),
    ):
        if not 0.0 <= ratio < math.inf:
            msg = f"{name} must be finite and >= 0; got {ratio}."
            raise ValueError(msg)
    residual_over_noise = (1.0 - n_basis / n_samples) * (1.0 + inr_uncancelled_linear)
    return float(power_to_db((1.0 + inr_linear) / residual_over_noise))


def doppler_notch_response_linear(
    doppler_hz: ArrayLike, n_samples_cancellation: int, sample_rate_hz: float
) -> NDArray[np.float64]:
    r"""Return the map-peak power :math:`\rho(f) = (1 - |D(f)|^2)^2` a lag-0 echo keeps.

    :math:`D(f) = \sin(\pi f N_c/f_s) / (N_c \sin(\pi f/f_s))`, the Dirichlet kernel of the fit
    length :math:`N_c`: the fit removes :math:`D` of a Doppler-:math:`f` echo's amplitude, and
    correlation projects the rest onto the echo again; the residual power is :math:`1 - |D|^2`,
    :math:`\sqrt\rho` (Colone [4]_, unverified). Exact for one tap and a constant-modulus code;
    for a Gaussian code it is the mean, and :math:`K` taps lower it by about :math:`2K/N_c` of
    itself.

    Examples
    --------
    >>> round(float(power_to_db(doppler_notch_response_linear(78.125, 51200, 8e6))), 2)
    -4.51
    """
    ratio = np.asarray(doppler_hz, dtype=np.float64) / sample_rate_hz
    dirichlet = np.sinc(ratio * n_samples_cancellation) / np.sinc(ratio)
    result: NDArray[np.float64] = (1.0 - dirichlet**2) ** 2
    return result


def distortion_fraction_linear(a3: float) -> float:
    r"""Return the part of :func:`~radar_forge.signal.cubic_amplifier` no linear basis reaches.

    By Bussgang [5]_ §III, stated for real signals, a memoryless distortion of a
    Gaussian :math:`x` is :math:`\beta x` plus a part uncorrelated with :math:`x`;
    :math:`\beta = E[f(x)\bar x] = (1 + 2a_3)/\sqrt{1 + 4a_3 + 6a_3^2}`, so the rest is
    :math:`1 - \beta^2 = 2a_3^2/(1 + 4a_3 + 6a_3^2)` of the power.

    Examples
    --------
    >>> round(float(power_to_db(distortion_fraction_linear(-0.07))), 3)
    -18.835
    """
    return 2.0 * a3**2 / (1.0 + 4.0 * a3 + 6.0 * a3**2)


def _as_stream(samples: ArrayLike) -> NDArray[np.complex128]:
    """Return one stream as a complex vector, or raise."""
    stream = np.asarray(samples, dtype=np.complex128)
    if stream.ndim != 1 or stream.size == 0:
        msg = f"a stream is one non-empty vector, (n_samples,); got shape {stream.shape}."
        raise ValueError(msg)
    return stream


def _check_taps(n_taps: int, n_samples: int) -> None:
    """Reject a tap count the stream cannot hold."""
    if not 1 <= n_taps <= n_samples:
        msg = f"n_taps must lie in [1, {n_samples}]; got {n_taps}."
        raise ValueError(msg)


def _odd_order_sequences(
    code: NDArray[np.complex128], odd_orders: Sequence[int]
) -> NDArray[np.complex128]:
    """Return each odd order's sequence :math:`|x|^{o_q-1}x`, ``(len(odd_orders), n_samples)``."""
    orders = tuple(_validation.count(f"odd_orders[{i}]", o) for i, o in enumerate(odd_orders))
    if not orders or len(set(orders)) != len(orders) or any(o % 2 == 0 for o in orders):
        msg = f"odd_orders must be distinct odd positive orders, such as (1, 3); got {orders}."
        raise ValueError(msg)
    magnitude = np.abs(code)
    return np.stack([magnitude ** (order - 1) * code for order in orders])


def _per_chunk(bytes_each: int) -> int:
    """Return how many items of ``bytes_each`` bytes one chunk holds: at least one."""
    return max(1, _CHUNK_BYTES // bytes_each)


def _lagged_segments(
    sequence: NDArray[np.complex128], n_taps: int, n_samples_per_segment: int
) -> NDArray[np.complex128]:
    """Return each segment and the ``K - 1`` samples before it, ``(n_segments, n_with_lags)``."""
    extended = np.concatenate([sequence[sequence.size - n_taps + 1 :], sequence])
    n_with_lags = n_samples_per_segment + n_taps - 1
    return np.lib.stride_tricks.sliding_window_view(extended, n_with_lags)[::n_samples_per_segment]


def _correlate(
    delayed: NDArray[np.complex128], undelayed: NDArray[np.complex128]
) -> NDArray[np.complex128]:
    r"""Return :math:`\sum_n \bar d[n - k]\, u[n]`, :math:`k = 0 \dots K-1`, on the last axis.

    ``delayed`` :math:`d` holds the ``K - 1`` samples before ``undelayed`` :math:`u` as well.
    """
    n_taps = delayed.shape[-1] - undelayed.shape[-1] + 1
    forward = fftconvolve(delayed, np.conjugate(undelayed[..., ::-1]), mode="valid", axes=-1)
    result: NDArray[np.complex128] = np.conjugate(forward[..., ::-1])
    return result[..., :n_taps]


# A segment is at most this many taps long: one FFT a few K long, not the whole CPI.
_SEGMENT_TAPS = 16


def _segment_length(n_samples_per_batch: int, n_taps: int) -> int:
    """Return the longest divisor of the block up to ``_SEGMENT_TAPS`` taps: the FFT's stretch."""
    return next(
        d
        for d in range(min(n_samples_per_batch, _SEGMENT_TAPS * n_taps), 0, -1)
        if n_samples_per_batch % d == 0
    )


def _lag_sums(
    order_sequences: NDArray[np.complex128],
    stream: NDArray[np.complex128],
    n_taps: int,
    n_samples_per_segment: int,
) -> tuple[NDArray[np.complex128], NDArray[np.complex128]]:
    """Return each segment's ``basis_lag_sums`` and ``stream_lag_sums``, by FFT.

    Their shapes are in the note on words and shapes in :func:`least_squares_cancel`.
    """
    n_orders, n_samples = order_sequences.shape
    n_segments = n_samples // n_samples_per_segment
    delayed = [
        _lagged_segments(sequence, n_taps, n_samples_per_segment) for sequence in order_sequences
    ]
    undelayed = order_sequences.reshape(n_orders, n_segments, n_samples_per_segment)
    stream_segments = stream.reshape(n_segments, n_samples_per_segment)
    basis_lag_sums = np.empty((n_orders, n_orders, n_segments, n_taps), dtype=np.complex128)
    stream_lag_sums = np.empty((n_orders, n_segments, n_taps), dtype=np.complex128)
    # Each segment: n_orders (n_orders + 1) correlations, budgeted at 64 bytes a sample.
    n_segments_per_chunk = _per_chunk(
        64 * n_orders * (n_orders + 1) * (2 * n_samples_per_segment + n_taps)
    )
    for first in range(0, n_segments, n_segments_per_chunk):
        chunk = slice(first, first + n_segments_per_chunk)
        delayed_chunk = np.stack([view[chunk] for view in delayed])
        basis_lag_sums[:, :, chunk] = _correlate(delayed_chunk[:, None], undelayed[None, :, chunk])
        stream_lag_sums[:, chunk] = _correlate(
            delayed_chunk, np.broadcast_to(stream_segments[chunk], undelayed[:, chunk].shape)
        )
    return basis_lag_sums, stream_lag_sums


def _assemble(
    first_columns: NDArray[np.complex128],
    order_sequences: NDArray[np.complex128],
    window_start: NDArray[np.int_],
    window_stop: NDArray[np.int_],
) -> NDArray[np.complex128]:
    r"""Return each window's Gram ``(n_windows, P, P)`` from its first columns.

    ``first_columns`` is ``(n_windows, n_orders, n_orders, K)``; each window's rows run from
    ``window_start`` :math:`a` to ``window_stop`` :math:`b`. Each column of :math:`X` is the one
    before it a sample later, so
    :math:`G[i, j] = G[i-1, j-1] + \bar z_p[a-i] z_q[a-j] - \bar z_p[b-i] z_q[b-j]`,
    :math:`z_p` order :math:`p`'s sequence.
    Unrolled, entry :math:`(d + j, j)` is the first-column entry :math:`A[d]` plus the running
    sum over :math:`r \le j` of :math:`\bar h_p[d + r] h_q[r] - \bar t_p[d + r] t_q[r]`,
    :math:`h` = ``before_start`` and :math:`t` = ``before_stop``. Laid out by ``(d, j)``, that is
    a running sum and one shear per order pair; the upper triangle is the Hermitian image of the
    swapped pair.
    """
    n_orders, n_taps = order_sequences.shape[0], first_columns.shape[-1]
    n_samples = order_sequences.shape[1]
    lags = np.arange(n_taps)
    # Samples r before each window's start and stop; r = 0 is zero, since the recursion starts
    # from the first column.
    before_start = np.where(
        lags > 0, order_sequences[:, (window_start[:, None] - lags) % n_samples], 0.0
    )
    before_stop = np.where(
        lags > 0, order_sequences[:, (window_stop[:, None] - lags) % n_samples], 0.0
    )
    # Order pairs: one for the linear basis, four for orders 1 and 3.
    lower_triangles = [
        [
            _shear(first_columns[:, p, q, :, None] + _edge_sums(before_start, before_stop, p, q))
            for q in range(n_orders)
        ]
        for p in range(n_orders)
    ]
    on_or_below_diagonal = np.tri(n_taps, dtype=bool)
    order_pair_grams = [
        [
            np.where(
                on_or_below_diagonal,
                lower_triangles[p][q],
                np.conj(np.swapaxes(lower_triangles[q][p], 1, 2)),
            )
            for q in range(n_orders)
        ]
        for p in range(n_orders)
    ]
    return np.block(order_pair_grams)


def _edge_sums(
    before_start: NDArray[np.complex128], before_stop: NDArray[np.complex128], p: int, q: int
) -> NDArray[np.complex128]:
    r"""Return :math:`\sum_{r \le j} \bar h_p[d+r] h_q[r] - \bar t_p[d+r] t_q[r]`, ``[w, d, j]``."""
    n_taps = before_start.shape[-1]

    def hankel(rows: NDArray[np.complex128]) -> NDArray[np.complex128]:
        padded = np.concatenate([rows, np.zeros_like(rows)], axis=-1)
        view = np.lib.stride_tricks.sliding_window_view(padded, n_taps, axis=-1)
        result: NDArray[np.complex128] = view[:, :n_taps]
        return result

    terms = np.conj(hankel(before_start[p])) * before_start[q][:, None, :]
    terms -= np.conj(hankel(before_stop[p])) * before_stop[q][:, None, :]
    result: NDArray[np.complex128] = np.cumsum(terms, axis=-1)
    return result


def _shear(matrix: NDArray[np.complex128]) -> NDArray[np.complex128]:
    """Return ``out[w, i, j] = matrix[w, i - j, j]`` on and below the diagonal (junk above)."""
    n_windows, n_taps = matrix.shape[0], matrix.shape[1]
    # Column j of the input, padded by one, starts j(K + 1) along the buffer: read in rows of K,
    # entry (j, i) of the buffer is column j's entry i - j.
    padded_columns = np.concatenate(
        [np.swapaxes(matrix, 1, 2), np.zeros((n_windows, n_taps, 1), dtype=matrix.dtype)],
        axis=2,
    )
    flat = padded_columns.reshape(n_windows, -1)[:, : n_taps * n_taps]
    return np.swapaxes(flat.reshape(n_windows, n_taps, n_taps), 1, 2)


def _weighted_basis(
    order_sequences: NDArray[np.complex128],
    weights: NDArray[np.complex128],
    n_samples_per_batch: int,
    n_samples_per_segment: int,
) -> NDArray[np.complex128]:
    """Return the fit :math:`Xw`, ``(n_samples,)``, each segment on its block's weights."""
    n_orders, n_samples = order_sequences.shape
    tap_weights = weights.reshape(weights.shape[0], n_orders, -1)
    n_taps, n_segments = tap_weights.shape[-1], n_samples // n_samples_per_segment
    delayed = [
        _lagged_segments(sequence, n_taps, n_samples_per_segment) for sequence in order_sequences
    ]
    block_of_segment = np.arange(n_segments) // (n_samples_per_batch // n_samples_per_segment)
    fit = np.empty((n_segments, n_samples_per_segment), dtype=np.complex128)
    # Each segment: n_orders convolutions, budgeted at 64 bytes a sample.
    n_segments_per_chunk = _per_chunk(64 * n_orders * (n_samples_per_segment + 2 * n_taps))
    for first in range(0, n_segments, n_segments_per_chunk):
        chunk = slice(first, first + n_segments_per_chunk)
        delayed_chunk = np.stack([view[chunk] for view in delayed], axis=1)
        convolved = fftconvolve(
            delayed_chunk, tap_weights[block_of_segment[chunk]], mode="valid", axes=-1
        )
        fit[chunk] = np.sum(convolved, axis=1)
    return fit.reshape(-1)
