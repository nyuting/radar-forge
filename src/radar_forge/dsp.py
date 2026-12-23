r"""Range-Doppler processing: one burst's cube made into a map, and its folds undone.

Windows, their gain and loss, the FFTs, correlation, MTI, the axes, folding and the dual-period
unfold. The guide page is ``docs/user-guide/04-range-doppler-processing.md``.

References
----------
.. [1] M. A. Richards, *Fundamentals of Radar Signal Processing*, 2nd ed., McGraw-Hill, 2014.
.. [2] F. J. Harris, "On the use of windows for harmonic analysis with the
       discrete Fourier transform," *Proc. IEEE*, vol. 66, no. 1, pp. 51-83, 1978.
.. [3] T. T. Taylor, "Design of line-source antennas for narrow beamwidth and
       low side lobes," *IRE Trans. Antennas Propag.*, vol. AP-3, no. 1, pp. 16-28, 1955.
.. [4] G. L. Charvat, *Small and Short-Range Radar Systems*, CRC Press, 2014.
.. [5] N. J. Willis, *Bistatic Radar*, 2nd ed., SciTech, 2005.
.. [6] A. V. Oppenheim and R. W. Schafer, *Discrete-Time Signal Processing*, 3rd ed.,
       Pearson, 2010.
.. [7] K. Kulpa, *Signal Processing in Noise Waveform Radar*, Artech House, 2013.
.. [8] G. Trunk and S. Brockett, "Range and velocity ambiguity resolution," *The Record of
       the 1993 IEEE National Radar Conference*, pp. 146-149, 1993.
.. [9] C. Moscardini, D. Petri, A. Capria, M. Conti, M. Martorella and F. Berizzi, "Batches
       algorithm for passive radar: a theoretical analysis," *IEEE Trans. Aerosp. Electron.
       Syst.*, vol. 51, no. 2, pp. 1475-1487, 2015.
"""

from __future__ import annotations

from typing import Literal, get_args

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import ArrayLike, NDArray
from scipy.signal import fftconvolve, get_window

from radar_forge._periodic import fold
from radar_forge._validation import count, real, reals
from radar_forge.constants import SPEED_OF_LIGHT_MPS
from radar_forge.propagation import (
    bistatic_range_from_delay_m,
    bistatic_range_rate_from_doppler_mps,
)
from radar_forge.signal import range_gate_first_sample
from radar_forge.units import amplitude_to_db, db_to_amplitude, power_to_db

__all__ = [
    "WINDOW_NAMES",
    "WindowName",
    "apply_window",
    "batched_correlation",
    "coherent_gain_linear",
    "delay_bin_centres_m",
    "doppler_bin_centres_mps",
    "doppler_fft",
    "fold_into_period",
    "fold_range_rate_mps",
    "matched_filter",
    "mti_filter",
    "processing_loss_db",
    "range_bin_centres_m",
    "range_doppler_map",
    "range_fft",
    "straddle_loss_db",
    "unfold_doppler_dual_prf",
    "unfold_dual_period",
    "unfold_range_dual_prf",
    "window",
]

WindowName = Literal[
    "rectangular", "hann", "hamming", "blackman", "blackmanharris", "taylor", "chebyshev"
]
"""Window shapes :func:`window` accepts; the five fixed ones first, by falling sidelobes."""

WINDOW_NAMES: tuple[WindowName, ...] = get_args(WindowName)
"""The window names as a tuple."""

_SCIPY_NAME = {"rectangular": "boxcar"}
_PARAMETRIC = ("taylor", "chebyshev")
# SciPy warns below 45 dB that the noise bandwidth stops growing with depth. The ends
# still spike: at -45 dB they pass the centre from 625 samples (at -60 dB, from 4145).
_MIN_CHEBYSHEV_DEPTH_DB = 45.0


def window(
    name: WindowName,
    n_samples: int,
    *,
    normalise: bool = False,
    sidelobe_level_db: float | None = None,
) -> NDArray[np.float64]:
    r"""Return symmetric window weights, shape ``(n_samples,)``, at most 1 before ``normalise``.

    Thin over :func:`scipy.signal.get_window` with ``fftbins=False``. A window whose weights sum
    to zero (``"hann"`` of two samples) is refused: it has no gain to normalise by.

    Parameters
    ----------
    normalise : bool, optional
        Divide by the mean, so :func:`coherent_gain_linear` is 1.
    sidelobe_level_db : float, optional
        Peak sidelobe, negative (-60.0); required by ``"taylor"`` and ``"chebyshev"``
        (at most -45.0), refused by the fixed shapes.

    References
    ----------
    Harris [2]_, Table I; Taylor [3]_.
    """
    if name not in WINDOW_NAMES:
        msg = f"name must be one of {WINDOW_NAMES}; got {name!r}."
        raise ValueError(msg)
    n_samples = count("n_samples", n_samples)
    if (name in _PARAMETRIC) != (sidelobe_level_db is not None):
        msg = f"sidelobe_level_db is required for {_PARAMETRIC} and refused for {name!r}."
        raise ValueError(msg)
    depth_db = 0.0 if sidelobe_level_db is None else -sidelobe_level_db
    if sidelobe_level_db is not None and not 0.0 < depth_db < np.inf:
        msg = f"sidelobe_level_db ({sidelobe_level_db:g}) must be negative and finite, e.g. -60.0."
        raise ValueError(msg)
    if name == "chebyshev" and depth_db < _MIN_CHEBYSHEV_DEPTH_DB:
        msg = f"chebyshev needs sidelobe_level_db <= -{_MIN_CHEBYSHEV_DEPTH_DB:g}."
        raise ValueError(msg)

    spec: str | tuple[str, float] | tuple[str, int, float] = _SCIPY_NAME.get(name, name)
    if name == "taylor":
        # Taylor's A, and n-bar from 2A^2 + 1/2, where Taylor's dilation factor peaks; no source
        # seen gives this rule. It is enough, not the smallest: at 60 dB it gives 13, where 10
        # already reaches -60 dB (64 to 1000 samples).
        a_parameter = np.arccosh(db_to_amplitude(depth_db)) / np.pi
        n_bar = max(2, int(np.ceil(2.0 * a_parameter**2 + 0.5)))
        spec = ("taylor", n_bar, depth_db)
    elif name == "chebyshev":
        spec = ("chebwin", depth_db)
    weights = np.asarray(get_window(spec, n_samples, fftbins=False), dtype=np.float64)
    # Not > 0.0: a two-sample Blackman sums to -3e-17, zero but for rounding.
    if not np.sum(weights) > 0.0:
        msg = f"{name} weights of n_samples={n_samples} sum to zero; take more samples."
        raise ValueError(msg)
    result: NDArray[np.float64] = weights / weights.mean() if normalise else weights
    return result


def apply_window(
    samples: ArrayLike,
    name: WindowName,
    *,
    axis: int,
    normalise: bool = False,
    sidelobe_level_db: float | None = None,
) -> NDArray[np.complex128]:
    """Multiply ``samples`` along ``axis`` by :func:`window` of that axis's length."""
    moved = np.moveaxis(np.asarray(samples, dtype=np.complex128), axis, -1)
    weights = window(
        name, moved.shape[-1], normalise=normalise, sidelobe_level_db=sidelobe_level_db
    )
    result: NDArray[np.complex128] = np.moveaxis(moved * weights, -1, axis)
    return result


def coherent_gain_linear(weights: ArrayLike) -> float:
    r"""Return :math:`G_c = \frac{1}{N}\sum_n w[n]`, the factor a window scales a peak by.

    References
    ----------
    Harris [2]_, Table I.
    """
    return float(np.mean(_validated_window(weights)))


def processing_loss_db(weights: ArrayLike) -> float:
    r"""Return the SNR a window costs, :math:`-10\log_{10}\frac{(\sum w)^2}{N\sum w^2}` dB.

    References
    ----------
    Harris [2]_, Table I (equivalent noise bandwidth).
    """
    weights_arr = _validated_window(weights)
    coherent_sum = float(np.sum(weights_arr))
    if coherent_sum == 0.0:
        msg = "window weights sum to zero; processing loss is undefined."
        raise ValueError(msg)
    efficiency_linear = coherent_sum**2 / (weights_arr.size * float(np.sum(weights_arr**2)))
    return -float(power_to_db(efficiency_linear))


def straddle_loss_db(
    offset_bins: ArrayLike,
    name: WindowName,
    n_samples: int,
    *,
    sidelobe_level_db: float | None = None,
) -> NDArray[np.float64]:
    r"""Return the peak a target loses off its bin centre, :math:`-20\log_{10}|W(\delta)|/W(0)` dB.

    :math:`W` is the spectrum of :func:`window`'s weights and :math:`\delta` the target's offset
    from the nearest bin centre, in bins of an ``n_samples``-point transform, so
    :math:`|\delta| \le \tfrac12`; offsets broadcast. Half a bin is the worst case, Harris's
    scalloping loss: 3.92 dB rectangular, 1.42 dB Hann. The loss is the same on either FFT axis
    (an FMCW map's range, any map's rate), and a cell off on both loses the sum.

    References
    ----------
    Harris [2]_, Table I (scalloping loss); Richards [1]_ calls it straddle loss.
    """
    # NaN passes reals here so that it fails the range below and is named with it.
    offset_arr = reals("offset_bins", offset_bins, nan_allowed=True)
    if not np.all(np.abs(offset_arr) <= 0.5):
        msg = f"every entry of offset_bins must be in [-0.5, 0.5]; got {offset_bins!r}."
        raise ValueError(msg)
    weights = window(name, n_samples, sidelobe_level_db=sidelobe_level_db)
    phase_rad = -2.0 * np.pi * np.multiply.outer(offset_arr, np.arange(weights.size)) / weights.size
    response = np.abs(np.exp(1j * phase_rad) @ weights) / np.sum(weights)
    return -amplitude_to_db(response)


def _validated_window(weights: ArrayLike) -> NDArray[np.float64]:
    """Return ``weights`` as a non-empty, finite 1-D float array, or raise naming them."""
    weights_arr = reals("weights", weights)
    if weights_arr.ndim != 1 or weights_arr.size == 0:
        msg = f"weights must be one-dimensional and non-empty, got shape {weights_arr.shape}."
        raise ValueError(msg)
    return weights_arr


def range_fft(
    samples: ArrayLike,
    *,
    n_fft: int | None = None,
    weights: ArrayLike | None = None,
    axis: int = -1,
) -> NDArray[np.complex128]:
    r"""Transform FMCW fast time into range bins; label them with :func:`range_bin_centres_m`.

    Unshifted (bin 0 is zero delay) and unnormalised, so
    :math:`\sum_k |X_k|^2 = N_{\mathrm{fft}} \sum_n |w_n x_n|^2`.

    Parameters
    ----------
    samples : array_like
        Complex baseband, e.g. ``(n_pulses, n_samples)``.
    weights : array_like, optional
        Window along ``axis``, e.g. from :func:`window`.

    References
    ----------
    Charvat [4]_, ch. 3; Oppenheim and Schafer [6]_, ch. 8.
    """
    samples_arr, n_fft = _weighted_for_fft(samples, n_fft, weights, axis, "samples")
    result: NDArray[np.complex128] = np.fft.fft(samples_arr, n=n_fft, axis=axis)
    return result


def doppler_fft(
    profiles: ArrayLike,
    *,
    n_fft: int | None = None,
    weights: ArrayLike | None = None,
    axis: int = 0,
) -> NDArray[np.complex128]:
    """Transform slow time into Doppler bins; label them with :func:`doppler_bin_centres_mps`.

    Shifted, zero Doppler at index ``n_fft // 2``; unnormalised, Parseval as :func:`range_fft`.

    Parameters
    ----------
    profiles : array_like
        Complex range profiles, e.g. ``(n_pulses, n_range_bins)``.

    References
    ----------
    Richards [1]_, §5.3; Oppenheim and Schafer [6]_, ch. 8.
    """
    profiles_arr, n_fft = _weighted_for_fft(profiles, n_fft, weights, axis, "profiles")
    spectrum = np.fft.fft(profiles_arr, n=n_fft, axis=axis)
    result: NDArray[np.complex128] = np.fft.fftshift(spectrum, axes=axis)
    return result


def range_doppler_map(
    samples: ArrayLike,
    *,
    fast_time_weights: ArrayLike | None = None,
    slow_time_weights: ArrayLike | None = None,
    n_range_fft: int | None = None,
    n_doppler_fft: int | None = None,
    fast_time_axis: int = -1,
    slow_time_axis: int = 0,
) -> NDArray[np.complex128]:
    """Return :func:`doppler_fft` of :func:`range_fft`, each along its own axis.

    A complex map, e.g. ``(n_doppler_bins, n_range_bins)``.
    """
    samples_arr = np.asarray(samples, dtype=np.complex128)
    n_dims, axes = samples_arr.ndim, (fast_time_axis, slow_time_axis)
    if any(not -n_dims <= axis < n_dims for axis in axes) or len({a % n_dims for a in axes}) < 2:
        msg = f"fast_time_axis and slow_time_axis must be two different valid axes; got {axes}."
        raise ValueError(msg)

    profiles = range_fft(samples_arr, n_fft=n_range_fft, weights=fast_time_weights, axis=axes[0])
    return doppler_fft(profiles, n_fft=n_doppler_fft, weights=slow_time_weights, axis=axes[1])


def _weighted_for_fft(
    samples: ArrayLike, n_fft: int | None, weights: ArrayLike | None, axis: int, name: str
) -> tuple[NDArray[np.complex128], int]:
    """Check ``n_fft`` and ``weights`` against ``axis``, apply the weights, resolve ``n_fft``.

    ``name`` is the caller's name for ``samples``.
    """
    moved = np.moveaxis(_with_axis(name, samples, axis), axis, -1)
    n_samples = moved.shape[-1]
    n_fft = n_samples if n_fft is None else count("n_fft", n_fft)
    if n_fft < max(n_samples, 1):
        msg = f"n_fft ({n_fft}) must be at least one and not shorter than the {n_samples} samples."
        raise ValueError(msg)
    if weights is not None:
        weights_arr = _validated_window(weights)
        if weights_arr.size != n_samples:
            msg = f"weights length ({weights_arr.size}) must match the {n_samples} samples."
            raise ValueError(msg)
        moved = moved * weights_arr
    return np.moveaxis(moved, -1, axis), n_fft


def _with_axis(name: str, samples: ArrayLike, axis: int) -> NDArray[np.complex128]:
    """Return ``samples`` as a complex array, or raise naming it when it has no ``axis``."""
    samples_arr = np.asarray(samples, dtype=np.complex128)
    if not -samples_arr.ndim <= axis < samples_arr.ndim:
        msg = f"{name} must have an axis {axis}; got shape {samples_arr.shape}."
        raise ValueError(msg)
    return samples_arr


def matched_filter(
    samples: ArrayLike, reference: ArrayLike, *, axis: int = -1
) -> NDArray[np.complex128]:
    r"""Correlate ``samples`` with ``reference``: :math:`y[n] = \sum_k x[k]\,h^*[k-n]`.

    Full linear correlation by :func:`scipy.signal.fftconvolve`, so zero lag is index
    ``n_reference - 1``, not 0. A bare ``ifft(fft(x) * conj(fft(h)))`` is circular and
    wraps the far end of the record onto zero delay.

    Parameters
    ----------
    reference : array_like
        Transmitted waveform, ``(n_reference,)``, not pre-conjugated.

    Returns
    -------
    numpy.ndarray
        ``axis`` of length ``n_samples + n_reference - 1``.

    References
    ----------
    Richards [1]_, §4.6.
    """
    reference_arr = np.asarray(reference, dtype=np.complex128)
    if reference_arr.ndim != 1 or reference_arr.size == 0:
        msg = f"reference must be one-dimensional and non-empty, got shape {reference_arr.shape}."
        raise ValueError(msg)
    if not np.all(np.isfinite(reference_arr)):
        msg = "every entry of reference must be finite."
        raise ValueError(msg)
    moved = np.moveaxis(_with_axis("samples", samples, axis), axis, -1)
    if moved.shape[-1] == 0:
        msg = f"samples must hold at least one sample along axis {axis}; got shape {moved.shape}."
        raise ValueError(msg)

    if moved.size == 0:  # no rows: fftconvolve would return a bare (0,)
        n_lags = moved.shape[-1] + reference_arr.size - 1
        return np.moveaxis(np.zeros((*moved.shape[:-1], n_lags), dtype=np.complex128), -1, axis)

    # Correlation is convolution with the conjugate time-reverse of the reference.
    template = np.conjugate(reference_arr[::-1]).reshape((1,) * (moved.ndim - 1) + (-1,))
    compressed = np.asarray(fftconvolve(moved, template, axes=-1), dtype=np.complex128)
    result: NDArray[np.complex128] = np.moveaxis(compressed, -1, axis)
    return result


_BYTES_PER_COMPLEX = 16
# fftconvolve holds both transforms, their product and its inverse at once.
_FFT_BUFFERS = 4


def batched_correlation(
    surveillance: ArrayLike,
    reference: ArrayLike,
    n_range_lags: int,
    n_samples_per_batch: int,
    *,
    max_bytes: int = 16 * 2**20,
) -> NDArray[np.complex128]:
    r"""Correlate a stream with the code it carries, batch by batch: ``(n_batches, n_range_lags)``.

    :math:`y_b[m] = \frac{1}{L}\sum_{n=0}^{L-1} s[bL + n + m]\,x^*[bL + n]`, the batches
    algorithm (Kulpa [7]_, ch. 3; Moscardini et al. [9]_). The stream is circular, one code
    period, so the last batches read on from its start. Scaled by :math:`1/L`: a unit-power
    code under a path :math:`a\,x[n - m]` gives :math:`a` at lag :math:`m`, and noise of
    :math:`\sigma^2` per sample :math:`\sigma^2/L` per cell. :func:`doppler_fft` across
    batches makes the map, valid while :math:`|f_d| T_B < 1/2`, at a batch loss
    :math:`\mathrm{sinc}^2(f_d T_B)`. :math:`T_B` is one batch's duration, :math:`L` samples.
    One :func:`scipy.signal.fftconvolve` call takes as many batches as about ``max_bytes`` of
    FFT buffers hold; the result is the same.
    """
    stream = np.asarray(surveillance, dtype=np.complex128)
    code = np.asarray(reference, dtype=np.complex128)
    n_stream_samples = stream.size
    if stream.ndim != 1 or code.shape != stream.shape:
        msg = (
            "surveillance and reference must be one stream each, (n,); "
            f"got surveillance {stream.shape}, reference {code.shape}."
        )
        raise ValueError(msg)
    n_range_lags = count("n_range_lags", n_range_lags)
    n_samples_per_batch = count("n_samples_per_batch", n_samples_per_batch)
    max_bytes = count("max_bytes", max_bytes)
    if n_stream_samples % n_samples_per_batch:
        msg = f"n_samples_per_batch ({n_samples_per_batch}) must divide the {n_stream_samples}."
        raise ValueError(msg)
    if n_range_lags > n_stream_samples:
        msg = f"n_range_lags ({n_range_lags}) must not pass the stream's {n_stream_samples}."
        raise ValueError(msg)

    # Batch b reads the stream from b L for L + n_range_lags - 1 samples.
    n_slice_samples = n_samples_per_batch + n_range_lags - 1
    wrapped = np.concatenate([stream, stream[: n_range_lags - 1]])
    stream_slices = sliding_window_view(wrapped, n_slice_samples)[::n_samples_per_batch]
    template = np.conjugate(code.reshape(-1, n_samples_per_batch)[:, ::-1])
    fft_bytes_per_batch = (
        _BYTES_PER_COMPLEX * _FFT_BUFFERS * (n_slice_samples + n_samples_per_batch)
    )
    n_batches_per_chunk = max(1, max_bytes // fft_bytes_per_batch)
    result = np.empty((stream_slices.shape[0], n_range_lags), dtype=np.complex128)
    # A loop over chunks of batches bounds the FFT buffers; the count depends on shapes.
    for first_batch in range(0, stream_slices.shape[0], n_batches_per_chunk):
        chunk = slice(first_batch, first_batch + n_batches_per_chunk)
        correlated = fftconvolve(stream_slices[chunk], template[chunk], "valid", axes=-1)
        result[chunk] = correlated / n_samples_per_batch
    return result


def mti_filter(samples: ArrayLike, *, n_taps: int = 2, axis: int) -> NDArray[np.complex128]:
    r"""Cancel stationary returns with :math:`H(z) = (1 - z^{-1})^{n-1}`, ``n = n_taps``.

    ``np.diff`` is this causal canceller with its transient dropped, so ``axis`` shortens
    by ``n_taps - 1`` and the two-pulse output is :math:`x[m+1] - x[m]`.

    Parameters
    ----------
    samples : array_like
        Complex baseband, e.g. ``(n_pulses, n_samples)``.

    References
    ----------
    Richards [1]_, §5.2.1.
    """
    samples_arr = _with_axis("samples", samples, axis)
    n_taps = count("n_taps", n_taps)
    if n_taps not in (2, 3) or np.moveaxis(samples_arr, axis, 0).shape[0] < n_taps:
        msg = f"n_taps ({n_taps}) must be 2 or 3, and no more than the pulses along axis."
        raise ValueError(msg)
    result: NDArray[np.complex128] = np.diff(samples_arr, n=n_taps - 1, axis=axis)
    return result


def range_bin_centres_m(
    n_bins: int, bandwidth_hz: float, chirp_duration_s: float, sample_rate_hz: float
) -> NDArray[np.float64]:
    r"""Return the **bistatic range** :math:`c\tau = R_T + R_R` of each range bin, in metres.

    **Not halved**. Bin :math:`k` of ``n_bins`` holds
    :math:`R_k = c k f_s T_c / (B n_\mathrm{bins})`; ``sample_rate_hz`` is the receiver's sampler
    rate after the deramp.

    References
    ----------
    Charvat [4]_, ch. 3; Willis [5]_, ch. 3.
    """
    n_bins = count("n_bins", n_bins)
    bandwidth_hz = real("bandwidth_hz", bandwidth_hz, lower=0.0)
    chirp_duration_s = real("chirp_duration_s", chirp_duration_s, lower=0.0)
    sample_rate_hz = real("sample_rate_hz", sample_rate_hz, lower=0.0)

    beat_hz = np.arange(n_bins, dtype=np.float64) * sample_rate_hz / n_bins
    # bistatic_range_from_beat_frequency_m's relation, c f_b / alpha, in another order: calling
    # it moves the axis's last bits.
    delay_s = beat_hz * chirp_duration_s / bandwidth_hz
    return bistatic_range_from_delay_m(delay_s)


def delay_bin_centres_m(
    n_bins: int, sample_rate_hz: float, *, range_gate_start_m: float = 0.0
) -> NDArray[np.float64]:
    r"""Return the **bistatic range** :math:`c (n_0 + n)/f_s` of a pulsed or noise map's bins, m.

    One bin is one sample of delay. For a gated pulsed map, :math:`n_0`, the sample the gate
    opens on, is :func:`~radar_forge.signal.range_gate_first_sample` of ``range_gate_start_m``,
    so the axis lands on the samples :func:`~radar_forge.signal.pulsed_baseband` recorded
    (Richards [1]_, §4.6). range_gate_first_sample checks the start and the sample rate.
    """
    n_bins = count("n_bins", n_bins)
    first_sample = range_gate_first_sample(range_gate_start_m, sample_rate_hz)
    sample_index = np.arange(n_bins, dtype=np.float64) + first_sample
    # (c n)/f_s, not bistatic_range_from_delay_m(n / f_s): the orders differ in the last bit.
    result: NDArray[np.float64] = SPEED_OF_LIGHT_MPS * sample_index / sample_rate_hz
    return result


def doppler_bin_centres_mps(
    n_bins: int, pulse_repetition_interval_s: float, wavelength_m: float
) -> NDArray[np.float64]:
    r"""Return the **bistatic range rate, positive receding**, of each shifted Doppler bin.

    :math:`\dot{R} = -\lambda f_d` (**not halved**): Doppler rises with index, so the rate
    **falls**; zero at ``n_bins // 2``. For even ``n_bins``, bin 0 sits on the closed top edge,
    :math:`+\lambda / (2 T_{\mathrm{PRI}})`.

    References
    ----------
    Richards [1]_, §5.3; Willis [5]_, §6.1.

    Examples
    --------
    >>> [float(r) for r in doppler_bin_centres_mps(4, 1e-3, 0.03)]
    [15.0, 7.5, 0.0, -7.5]
    """
    n_bins = count("n_bins", n_bins)
    pulse_repetition_interval_s = real(
        "pulse_repetition_interval_s", pulse_repetition_interval_s, lower=0.0
    )
    wavelength_m = real("wavelength_m", wavelength_m, lower=0.0)

    doppler_hz = np.fft.fftshift(np.fft.fftfreq(n_bins, d=pulse_repetition_interval_s))
    # Adding +0.0 turns the stationary bin's -0.0 (from negating 0 Hz) into +0.0.
    result: NDArray[np.float64] = (
        bistatic_range_rate_from_doppler_mps(doppler_hz, wavelength_m) + 0.0
    )
    return result


def fold_into_period(
    value: ArrayLike, period: ArrayLike, *, lower: ArrayLike
) -> NDArray[np.float64]:
    """Wrap ``value`` into the half-open ``[lower, lower + period)``, in any shared unit.

    Each must be finite, and each period above zero; a NaN value, an absent reading, stays NaN.
    """
    value_arr = reals("value", value, nan_allowed=True)
    period_arr = reals("period", period, lower=0.0)
    lower_arr = reals("lower", lower)
    # _periodic.fold is this fold without the checks; a value on the top edge, or one that
    # np.mod rounds onto it, lands on `lower`.
    return fold(value_arr, period_arr, lower=lower_arr)


def fold_range_rate_mps(
    range_rate_mps: ArrayLike, rate_period_mps: ArrayLike
) -> NDArray[np.float64]:
    r"""Wrap a range rate, positive receding, into ``(-period/2, +period/2]``, as a map shows it.

    ``rate_period_mps`` is the map's rate period :math:`\lambda\,\mathrm{PRF}`, a speed. Closed at
    the top, unlike :func:`fold_into_period`: rate is :math:`-\lambda f_d` and the shifted
    Doppler axis is :math:`[-\mathrm{PRF}/2, +\mathrm{PRF}/2)`.
    """
    period = reals("rate_period_mps", rate_period_mps, lower=0.0)
    doppler_mps = -reals("range_rate_mps", range_rate_mps, nan_allowed=True)
    folded_doppler_mps = fold(doppler_mps, period, lower=-period / 2.0)
    # Adding +0.0 turns the -0.0 of negating a zero fold into +0.0, as the rate axis does.
    return -folded_doppler_mps + 0.0


def unfold_doppler_dual_prf(
    folded_range_rate_a_mps: ArrayLike,
    folded_range_rate_b_mps: ArrayLike,
    rate_period_a_mps: float,
    rate_period_b_mps: float,
    *,
    max_range_rate_mps: float,
    tolerance_mps: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    r"""Recover a range rate from two bursts by :func:`unfold_dual_period`.

    The periods are the two maps' rate periods, the bounds :math:`\pm`
    ``max_range_rate_mps``; returns ``(range_rate_mps, mismatch_mps)``.
    """
    # unfold_dual_period checks them again; here first, named as the caller passed them.
    _check_readings(
        ("folded_range_rate_a_mps", folded_range_rate_a_mps),
        ("folded_range_rate_b_mps", folded_range_rate_b_mps),
    )
    rate_period_a_mps = real("rate_period_a_mps", rate_period_a_mps, lower=0.0)
    rate_period_b_mps = real("rate_period_b_mps", rate_period_b_mps, lower=0.0)
    real("tolerance_mps", tolerance_mps, lower=0.0)
    if rate_period_a_mps == rate_period_b_mps:
        msg = "the two rate periods must be different."
        raise ValueError(msg)
    half_smaller_period_mps = min(rate_period_a_mps, rate_period_b_mps) / 2.0
    if not half_smaller_period_mps < max_range_rate_mps < np.inf:
        msg = (
            "max_range_rate_mps must be finite and must exceed half the smaller period, "
            "or nothing is folded."
        )
        raise ValueError(msg)
    return unfold_dual_period(
        folded_range_rate_a_mps,
        folded_range_rate_b_mps,
        rate_period_a_mps,
        rate_period_b_mps,
        lower_bound=-max_range_rate_mps,
        upper_bound=max_range_rate_mps,
        tolerance=tolerance_mps,
    )


def unfold_range_dual_prf(
    folded_range_a_m: ArrayLike,
    folded_range_b_m: ArrayLike,
    range_period_a_m: float,
    range_period_b_m: float,
    *,
    max_range_m: float,
    tolerance_m: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Recover a range from two maps by :func:`unfold_dual_period` over ``[0, max_range_m]``.

    ``range_period_a_m`` and ``range_period_b_m`` are each map's range period; returns
    ``(range_m, mismatch_m)``.
    """
    # unfold_dual_period checks them again; here first, named as the caller passed them.
    _check_readings(("folded_range_a_m", folded_range_a_m), ("folded_range_b_m", folded_range_b_m))
    real("range_period_a_m", range_period_a_m, lower=0.0)
    real("range_period_b_m", range_period_b_m, lower=0.0)
    real("tolerance_m", tolerance_m, lower=0.0)
    real("max_range_m", max_range_m, lower=0.0, lower_closed=True)
    return unfold_dual_period(
        folded_range_a_m,
        folded_range_b_m,
        range_period_a_m,
        range_period_b_m,
        lower_bound=0.0,
        upper_bound=max_range_m,
        tolerance=tolerance_m,
    )


def unfold_dual_period(
    folded_a: ArrayLike,
    folded_b: ArrayLike,
    period_a: float,
    period_b: float,
    *,
    lower_bound: float,
    upper_bound: float,
    tolerance: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Recover a value from two readings folded at different periods.

    The bounds are inclusive. The readings broadcast, so a column against a row pairs every
    one. A true value outside the bounds, or bounds wider than the two periods' reach, can
    come back wrong and confident. Of two candidates with the same mismatch, the lower
    wins: ``np.argmin`` takes the first.

    Returns
    -------
    value, mismatch : numpy.ndarray
        Recovered value (``nan`` where the mismatch passes ``tolerance``) and its mismatch, its
        distance from ``folded_b`` round that reading's circle.

    References
    ----------
    Trunk and Brockett [8]_ resolve range ambiguities by clustering; this is a search over two
    readings.

    Examples
    --------
    >>> bounds = {"lower_bound": 0.0, "upper_bound": 29.0}
    >>> float(unfold_dual_period(4.0, 2.0, 6.0, 5.0, **bounds, tolerance=0.1)[0])
    22.0
    """
    _check_readings(("folded_a", folded_a), ("folded_b", folded_b))
    period_a = real("period_a", period_a, lower=0.0)
    period_b = real("period_b", period_b, lower=0.0)
    tolerance = real("tolerance", tolerance, lower=0.0)
    if not upper_bound >= lower_bound:
        msg = f"upper_bound ({upper_bound!r}) must be >= lower_bound ({lower_bound!r})."
        raise ValueError(msg)
    if not np.isfinite(upper_bound - lower_bound):
        msg = "the bounds must be finite: an infinite span has no last candidate."
        raise ValueError(msg)
    if period_a == period_b and upper_bound - lower_bound > period_a:
        msg = "equal periods cannot tell apart values more than one period apart."
        raise ValueError(msg)

    reading_a, reading_b = np.broadcast_arrays(
        np.asarray(folded_a, dtype=np.float64), np.asarray(folded_b, dtype=np.float64)
    )
    # The lowest candidate a + k P_a is less than one P_a above lower_bound, so ceil(span / P_a)
    # more steps always reach upper_bound; those past it are masked below.
    lowest_candidate = fold_into_period(reading_a, period_a, lower=lower_bound)
    n_candidates = int(np.ceil((upper_bound - lower_bound) / period_a)) + 1
    steps = np.arange(n_candidates, dtype=np.float64)
    candidates = lowest_candidate[..., None] + steps * period_a
    # Each mismatch goes the short way round period_b: either side of a fold edge are neighbours.
    offsets = candidates - reading_b[..., None]
    mismatches = np.abs(fold_into_period(offsets, period_b, lower=-period_b / 2.0))
    mismatches = np.where(candidates <= upper_bound, mismatches, np.inf)
    nearest = np.argmin(mismatches, axis=-1)[..., None]
    mismatch = np.take_along_axis(mismatches, nearest, axis=-1)[..., 0]
    # An absent reading, either one, has no mismatch: NaN, not the mask's inf.
    mismatch = np.where(np.isnan(reading_a) | np.isnan(reading_b), np.nan, mismatch)
    value = np.take_along_axis(candidates, nearest, axis=-1)[..., 0]
    return np.where(mismatch <= tolerance, value, np.nan), mismatch


def _check_readings(*readings: tuple[str, ArrayLike]) -> None:
    """Raise naming the readings unless each is finite or NaN (absent) and the two broadcast."""
    shapes = [reals(name, value, nan_allowed=True).shape for name, value in readings]
    try:
        np.broadcast_shapes(*shapes)
    except ValueError as error:
        names = " and ".join(name for name, _ in readings)
        msg = f"{names} must broadcast to one shape; got {shapes}."
        raise ValueError(msg) from error
