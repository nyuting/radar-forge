r"""Range-Doppler processing: one burst's cube made into a map, and its folds undone.

The guide page is ``docs/user-guide/04-range-doppler-processing.md``; this file follows its
steps in order. A cube ``(n_pulses, n_samples)``, slow time on axis 0 and fast time on axis 1,
becomes a range-Doppler map:

- Choose a window (optional): :func:`window`, :func:`apply_window`; priced by
  :func:`coherent_gain_linear` and :func:`processing_loss_db`.
- FMCW, the range FFT: :func:`range_fft`.
- Pulsed or noise, correlate instead: :func:`matched_filter`, which
  :func:`radar_forge.migration.pulse_compress` calls on a pulsed burst (the pulsed step lives
  there); :func:`batched_correlation` for a noise radar's stream.
- MTI (optional): :func:`mti_filter`.
- The Doppler FFT: :func:`doppler_fft`; both FFTs in one call, :func:`range_doppler_map`.
- Label the axes: :func:`range_bin_centres_m`, :func:`delay_bin_centres_m`,
  :func:`doppler_bin_centres_mps`.
- Fold and unfold: :func:`fold_into_period`, :func:`fold_range_rate_mps`;
  :func:`unfold_doppler_dual_prf` and :func:`unfold_range_dual_prf`, both by
  :func:`unfold_dual_period`.

References
----------
.. [1] M. A. Richards, *Fundamentals of Radar Signal Processing*, 2nd ed.,
       McGraw-Hill, 2014, §4.6 (FM pulse compression), §5.2.1 (pulse
       cancellers), §5.3 (pulse Doppler), §5.5.4 (ambiguity resolution).
.. [2] F. J. Harris, "On the use of windows for harmonic analysis with the
       discrete Fourier transform," *Proc. IEEE*, vol. 66, no. 1, pp. 51-83, 1978.
.. [3] T. T. Taylor, "Design of line-source antennas for narrow beamwidth and
       low side lobes," *IRE Trans. Antennas Propag.*, vol. AP-3, no. 1, pp. 16-28, 1955.
.. [4] G. L. Charvat, *Small and Short-Range Radar Systems*, CRC Press, 2014,
       ch. 3 (the FMCW beat-frequency relation).
.. [5] N. J. Willis, *Bistatic Radar*, 2nd ed., SciTech, 2005, ch. 3 (the
       range-sum ellipse), §6.1 (target Doppler).
.. [6] A. V. Oppenheim and R. W. Schafer, *Discrete-Time Signal Processing*,
       3rd ed., Pearson, 2010, ch. 8 (the DFT and Parseval's relation).
.. [7] K. Kulpa, *Signal Processing in Noise Waveform Radar*, Artech House, 2013,
       ch. 3 (the noise radar correlation receiver, batch by batch).
"""

from __future__ import annotations

from typing import Literal, get_args

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.signal import fftconvolve, get_window

from radar_forge._periodic import fold
from radar_forge.constants import SPEED_OF_LIGHT_MPS
from radar_forge.propagation import (
    bistatic_range_from_delay_m,
    bistatic_range_rate_from_doppler_mps,
)
from radar_forge.signal import range_gate_first_sample
from radar_forge.units import db_to_amplitude, power_to_db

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
    "unfold_doppler_dual_prf",
    "unfold_dual_period",
    "unfold_range_dual_prf",
    "window",
]

# Choose a window (optional)

WindowName = Literal[
    "rectangular", "hann", "hamming", "blackman", "blackmanharris", "taylor", "chebyshev"
]
"""Window shapes :func:`window` accepts; the five fixed ones first, by falling sidelobes."""

WINDOW_NAMES: tuple[WindowName, ...] = get_args(WindowName)
"""The window names as a tuple; ``taylor`` and ``chebyshev`` take ``sidelobe_level_db``."""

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

    Thin over :func:`scipy.signal.get_window` with ``fftbins=False``.

    Parameters
    ----------
    normalise : bool, optional
        Divide by the mean, so :func:`coherent_gain_linear` is 1.
    sidelobe_level_db : float, optional
        Peak sidelobe, negative (-60.0); required by ``"taylor"`` and ``"chebyshev"``
        (at most -45.0), refused by the fixed shapes.

    References
    ----------
    Harris [2]_, Table 1; Taylor [3]_.
    """
    if name not in WINDOW_NAMES or n_samples < 1:
        msg = f"need a name in {WINDOW_NAMES} and n_samples >= 1; got {name!r}, {n_samples}."
        raise ValueError(msg)
    if (name in _PARAMETRIC) != (sidelobe_level_db is not None):
        msg = f"sidelobe_level_db is required for {_PARAMETRIC} and refused for {name!r}."
        raise ValueError(msg)
    depth_db = 0.0 if sidelobe_level_db is None else -sidelobe_level_db
    if sidelobe_level_db is not None and depth_db <= 0.0:
        msg = f"sidelobe_level_db ({sidelobe_level_db:g}) must be negative, e.g. -60.0."
        raise ValueError(msg)
    if name == "chebyshev" and depth_db < _MIN_CHEBYSHEV_DEPTH_DB:
        msg = f"chebyshev needs sidelobe_level_db <= -{_MIN_CHEBYSHEV_DEPTH_DB:g}."
        raise ValueError(msg)

    spec: str | tuple[str, float] | tuple[str, int, float] = _SCIPY_NAME.get(name, name)
    if name == "taylor":
        spec = ("taylor", _taylor_nbar(depth_db), depth_db)
    elif name == "chebyshev":
        spec = ("chebwin", depth_db)
    weights = np.asarray(get_window(spec, n_samples, fftbins=False), dtype=np.float64)
    result: NDArray[np.float64] = weights / weights.mean() if normalise else weights
    return result


def _taylor_nbar(depth_db: float) -> int:
    r"""Return :math:`\bar{n} = \max(2, \lceil 2A^2 + 1/2 \rceil)` for sidelobes ``depth_db`` down.

    :math:`A` is ``a_parameter``. Enough, not the smallest: at 60 dB it gives 13, where 10
    already reaches -60 dB (64 to 1000 samples).
    """
    a_parameter = np.arccosh(db_to_amplitude(depth_db)) / np.pi
    return max(2, int(np.ceil(2.0 * a_parameter**2 + 0.5)))


def apply_window(
    samples: ArrayLike,
    name: WindowName,
    *,
    axis: int,
    normalise: bool = False,
    sidelobe_level_db: float | None = None,
) -> NDArray[np.complex128]:
    """Multiply ``samples`` along ``axis`` by :func:`window` of that axis's length.

    References
    ----------
    Harris [2]_, Table 1.
    """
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
    Harris [2]_, Table 1.
    """
    return float(np.mean(_validated_window(weights)))


def processing_loss_db(weights: ArrayLike) -> float:
    r"""Return the SNR a window costs, :math:`-10\log_{10}\frac{(\sum w)^2}{N\sum w^2}` dB.

    References
    ----------
    Harris [2]_, Table 1 (equivalent noise bandwidth).
    """
    weights_arr = _validated_window(weights)
    coherent_sum = float(np.sum(weights_arr))
    if coherent_sum == 0.0:
        msg = "window weights sum to zero; processing loss is undefined."
        raise ValueError(msg)
    efficiency_linear = coherent_sum**2 / (weights_arr.size * float(np.sum(weights_arr**2)))
    return -float(power_to_db(efficiency_linear))


# FMCW: the range FFT


def range_fft(
    samples: ArrayLike,
    *,
    n_fft: int | None = None,
    weights: ArrayLike | None = None,
    axis: int = -1,
) -> NDArray[np.complex128]:
    r"""Transform fast time into range bins; label them with :func:`range_bin_centres_m`.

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
    samples_arr, n_fft = _weighted_for_fft(samples, n_fft, weights, axis)
    result: NDArray[np.complex128] = np.fft.fft(samples_arr, n=n_fft, axis=axis)
    return result


# Pulsed or noise: correlate instead

_BYTES_PER_COMPLEX = 16
# fftconvolve holds both transforms, their product and its inverse at once.
_FFT_BUFFERS = 4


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

    moved = np.moveaxis(np.asarray(samples, dtype=np.complex128), axis, -1)
    # Correlation is convolution with the conjugate time-reverse of the template.
    template = np.conjugate(reference_arr[::-1]).reshape((1,) * (moved.ndim - 1) + (-1,))
    compressed = np.asarray(fftconvolve(moved, template, axes=-1), dtype=np.complex128)
    result: NDArray[np.complex128] = np.moveaxis(compressed, -1, axis)
    return result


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
    algorithm (Kulpa [7]_, ch. 3). The stream is circular, one code period, so the last
    batches read on from its start. Scaled by :math:`1/L`: a unit-power code under a path
    :math:`a\,x[n - m]` gives :math:`a` at lag :math:`m`, and noise of :math:`\sigma^2` per
    sample :math:`\sigma^2/L` per cell. :func:`doppler_fft` across batches makes the map,
    valid while :math:`|f_D| T_B < 1/2`, at a batch loss :math:`\mathrm{sinc}^2(f_D T_B)`.
    :math:`T_B` is one batch's duration, :math:`L` samples.
    One :func:`scipy.signal.fftconvolve` per chunk of batches, about ``max_bytes`` of FFT.
    """
    stream = np.asarray(surveillance, dtype=np.complex128)
    code = np.asarray(reference, dtype=np.complex128)
    n_stream_samples, n_batch = stream.size, n_samples_per_batch
    if stream.ndim != 1 or code.shape != stream.shape:
        msg = f"surveillance and reference must be one stream each, (n,); got {stream.shape}."
        raise ValueError(msg)
    if n_batch < 1 or n_stream_samples % n_batch or not 1 <= n_range_lags <= n_stream_samples:
        msg = "n_samples_per_batch must divide the stream, and 1 <= n_range_lags <= its length."
        raise ValueError(msg)

    # Batch b reads the stream from b L for L + n_range_lags - 1 samples, wrapping at its end.
    n_slice_samples = n_batch + n_range_lags - 1
    wrapped = np.concatenate([stream, stream[: n_range_lags - 1]])
    stream_slices = np.lib.stride_tricks.sliding_window_view(wrapped, n_slice_samples)[::n_batch]
    template = np.conjugate(code.reshape(-1, n_batch)[:, ::-1])
    fft_bytes_per_batch = _BYTES_PER_COMPLEX * _FFT_BUFFERS * (n_slice_samples + n_batch)
    per_chunk = max(1, max_bytes // fft_bytes_per_batch)
    result = np.empty((stream_slices.shape[0], n_range_lags), dtype=np.complex128)
    # A loop over chunks of batches bounds the FFT buffers; the count depends on shapes.
    for k in range(0, stream_slices.shape[0], per_chunk):
        chunk = slice(k, k + per_chunk)
        correlated = fftconvolve(stream_slices[chunk], template[chunk], "valid", axes=-1)
        result[chunk] = correlated / n_batch
    return result


# MTI (optional)


def mti_filter(samples: ArrayLike, *, n_taps: int = 2, axis: int) -> NDArray[np.complex128]:
    """Cancel stationary returns with :math:`H(z) = (1 - z^{-1})^{n-1}`, ``n = n_taps``.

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
    samples_arr = np.asarray(samples, dtype=np.complex128)
    if n_taps not in (2, 3) or np.moveaxis(samples_arr, axis, 0).shape[0] < n_taps:
        msg = f"n_taps ({n_taps}) must be 2 or 3, and no more than the pulses along axis."
        raise ValueError(msg)
    result: NDArray[np.complex128] = np.diff(samples_arr, n=n_taps - 1, axis=axis)
    return result


# The Doppler FFT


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
    profiles_arr, n_fft = _weighted_for_fft(profiles, n_fft, weights, axis)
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

    Returns
    -------
    numpy.ndarray
        Complex map, e.g. ``(n_doppler_bins, n_range_bins)``.

    References
    ----------
    Richards [1]_, §5.3.
    """
    samples_arr = np.asarray(samples, dtype=np.complex128)
    n_dims, axes = samples_arr.ndim, (fast_time_axis, slow_time_axis)
    if any(not -n_dims <= axis < n_dims for axis in axes) or len({a % n_dims for a in axes}) < 2:
        msg = f"fast_time_axis and slow_time_axis must be two different valid axes; got {axes}."
        raise ValueError(msg)

    profiles = range_fft(samples_arr, n_fft=n_range_fft, weights=fast_time_weights, axis=axes[0])
    return doppler_fft(profiles, n_fft=n_doppler_fft, weights=slow_time_weights, axis=axes[1])


# Label the axes


def range_bin_centres_m(
    n_bins: int, bandwidth_hz: float, chirp_duration_s: float, sample_rate_hz: float
) -> NDArray[np.float64]:
    r"""Return the **bistatic range** :math:`c\tau = R_T + R_R` of each range bin, in metres.

    **Not halved**. Bin :math:`k` of ``n_bins`` holds
    :math:`R_k = c k f_s T_c / (B n_\mathrm{bins})`; ``sample_rate_hz`` is the ADC rate after
    deramp.

    References
    ----------
    Charvat [4]_, ch. 3; Willis [5]_, ch. 3.
    """
    # `not x > 0` rather than `x <= 0`, so NaN is rejected too.
    if n_bins < 1 or not all(x > 0.0 for x in (bandwidth_hz, chirp_duration_s, sample_rate_hz)):
        msg = "n_bins must be >= 1, and bandwidth, sweep time and sample rate positive."
        raise ValueError(msg)

    beat_hz = np.arange(n_bins, dtype=np.float64) * sample_rate_hz / n_bins
    delay_s = beat_hz * chirp_duration_s / bandwidth_hz
    return bistatic_range_from_delay_m(delay_s)


def delay_bin_centres_m(
    n_bins: int, sample_rate_hz: float, *, range_gate_start_m: float = 0.0
) -> NDArray[np.float64]:
    r"""Return the **bistatic range** :math:`c (n_0 + n)/f_s` of each correlated bin, m.

    For a pulsed or a noise map, one bin is one sample of delay. For a gated pulsed map,
    :math:`n_0`, the sample the gate opens on, is
    :func:`~radar_forge.signal.range_gate_first_sample` of ``range_gate_start_m``, so the axis
    lands on the samples :func:`~radar_forge.signal.pulsed_baseband` recorded (Richards [1]_,
    §4.6).
    """
    if n_bins < 1 or not sample_rate_hz > 0.0:
        msg = f"n_bins must be >= 1 and sample_rate_hz positive; got {n_bins}, {sample_rate_hz}."
        raise ValueError(msg)
    first = range_gate_first_sample(range_gate_start_m, sample_rate_hz)
    sample_index = np.arange(n_bins, dtype=np.float64) + first
    # (c n)/f_s, not bistatic_range_from_delay_m(n / f_s): the orders differ in the last bit.
    result: NDArray[np.float64] = SPEED_OF_LIGHT_MPS * sample_index / sample_rate_hz
    return result


def doppler_bin_centres_mps(
    n_bins: int, pulse_repetition_interval_s: float, wavelength_m: float
) -> NDArray[np.float64]:
    r"""Return the **bistatic range rate, positive receding**, of each shifted Doppler bin.

    :math:`\dot{R} = -\lambda f_d`, **not halved**, so it **falls** with index; zero at
    ``n_bins // 2``. For even ``n_bins``, bin 0 sits on the closed top edge,
    :math:`+\lambda / (2 T_{\mathrm{PRI}})`.

    References
    ----------
    Richards [1]_, §5.3; Willis [5]_, §6.1.

    Examples
    --------
    >>> [float(r) for r in doppler_bin_centres_mps(4, 1e-3, 0.03)]
    [15.0, 7.5, 0.0, -7.5]
    """
    if n_bins < 1 or not all(x > 0.0 for x in (pulse_repetition_interval_s, wavelength_m)):
        msg = "n_bins must be >= 1, and pulse_repetition_interval_s, wavelength_m positive."
        raise ValueError(msg)

    doppler_hz = np.fft.fftshift(np.fft.fftfreq(n_bins, d=pulse_repetition_interval_s))
    # Adding +0.0 turns the stationary bin's -0.0 (from negating 0 Hz) into +0.0.
    result: NDArray[np.float64] = (
        bistatic_range_rate_from_doppler_mps(doppler_hz, wavelength_m) + 0.0
    )
    return result


# Fold and unfold


def fold_into_period(
    value: ArrayLike, period: ArrayLike, *, lower: ArrayLike
) -> NDArray[np.float64]:
    """Wrap ``value`` into the half-open ``[lower, lower + period)``, in any shared unit.

    References
    ----------
    Richards [1]_, §5.5.4.
    """
    period_arr = np.asarray(period, dtype=np.float64)
    if np.any(period_arr <= 0.0):
        msg = "period must be strictly positive."
        raise ValueError(msg)
    # _periodic.fold is this fold without the period check; a value on the top edge, or one
    # that np.mod rounds onto it, lands on `lower`.
    return fold(value, period_arr, lower=lower)


def fold_range_rate_mps(range_rate_mps: ArrayLike, period_mps: ArrayLike) -> NDArray[np.float64]:
    r"""Wrap a range rate, positive receding, into ``(-period/2, +period/2]``, as a map shows it.

    Closed at the top, unlike :func:`fold_into_period`: rate is :math:`-\lambda f_d` and the
    shifted Doppler axis is :math:`[-\mathrm{PRF}/2, +\mathrm{PRF}/2)`.

    References
    ----------
    Richards [1]_, §5.5.4.
    """
    period = np.asarray(period_mps, dtype=np.float64)
    doppler_mps = -np.asarray(range_rate_mps, dtype=np.float64)
    folded_doppler_mps = fold_into_period(doppler_mps, period, lower=-period / 2.0)
    # Adding +0.0 turns the -0.0 of negating a zero fold into +0.0, as the rate axis does.
    return -folded_doppler_mps + 0.0


def unfold_doppler_dual_prf(
    folded_range_rate_a_mps: ArrayLike,
    folded_range_rate_b_mps: ArrayLike,
    period_a_mps: float,
    period_b_mps: float,
    *,
    max_range_rate_mps: float,
    tolerance_mps: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    r"""Recover a range rate from two bursts by :func:`unfold_dual_period`.

    The periods are the two maps' rate periods, the bounds :math:`\pm`
    ``max_range_rate_mps``; returns ``(range_rate_mps, miss_mps)``.

    References
    ----------
    Richards [1]_, §5.5.4.
    """
    if not (period_a_mps > 0.0 and period_b_mps > 0.0) or period_a_mps == period_b_mps:
        msg = "the two rate periods must be positive and different."
        raise ValueError(msg)
    # `not >` so a NaN bound is rejected here rather than inside np.arange.
    if not max_range_rate_mps > min(period_a_mps, period_b_mps) / 2.0:
        msg = "max_range_rate_mps must exceed half the smaller period, or nothing is folded."
        raise ValueError(msg)
    return unfold_dual_period(
        folded_range_rate_a_mps,
        folded_range_rate_b_mps,
        period_a_mps,
        period_b_mps,
        lower_bound=-max_range_rate_mps,
        upper_bound=max_range_rate_mps,
        tolerance=tolerance_mps,
    )


def unfold_range_dual_prf(
    folded_range_a_m: ArrayLike,
    folded_range_b_m: ArrayLike,
    period_a_m: float,
    period_b_m: float,
    *,
    max_range_m: float,
    tolerance_m: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Recover a range from two maps by :func:`unfold_dual_period` over ``[0, max_range_m]``.

    ``period_a_m`` and ``period_b_m`` are each map's range period; returns
    ``(range_m, miss_m)``.

    References
    ----------
    Richards [1]_, §5.5.4.
    """
    if max_range_m < 0.0:
        msg = f"max_range_m must be non-negative; got {max_range_m!r}."
        raise ValueError(msg)
    return unfold_dual_period(
        folded_range_a_m,
        folded_range_b_m,
        period_a_m,
        period_b_m,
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
    come back wrong and confident.

    Returns
    -------
    value, miss : numpy.ndarray
        Recovered value (``nan`` where the miss passes ``tolerance``) and its miss from
        ``folded_b``.

    References
    ----------
    Richards [1]_, §5.5.4.

    Examples
    --------
    >>> bounds = {"lower_bound": 0.0, "upper_bound": 29.0}
    >>> float(unfold_dual_period(4.0, 2.0, 6.0, 5.0, **bounds, tolerance=0.1)[0])
    22.0
    """
    positive = all(x > 0.0 for x in (period_a, period_b, tolerance))
    if not positive or not upper_bound >= lower_bound:
        msg = "periods and tolerance must be positive, and upper_bound >= lower_bound."
        raise ValueError(msg)
    if period_a == period_b and upper_bound - lower_bound > period_a:
        msg = "equal periods cannot tell apart values more than one period apart."
        raise ValueError(msg)

    reading_a, reading_b = np.broadcast_arrays(
        np.asarray(folded_a, dtype=np.float64), np.asarray(folded_b, dtype=np.float64)
    )
    candidates = _candidates(reading_a, period_a, lower_bound, upper_bound)
    miss = _miss_round_circle(candidates, reading_b, period_b)
    miss_in_bounds = np.where(candidates <= upper_bound, miss, np.inf)
    return _keep_nearest(candidates, miss_in_bounds, tolerance)


def _candidates(
    reading_a: NDArray[np.float64], period_a: float, lower_bound: float, upper_bound: float
) -> NDArray[np.float64]:
    """Return every :math:`a + k P_a` from ``lower_bound`` up, ``(..., n_candidates)``.

    The first lies in ``[lower_bound, lower_bound + P_a)``, so
    ``ceil((upper_bound - lower_bound) / P_a)`` steps more reach ``upper_bound`` from any start,
    and the last may lie above it.
    """
    first = fold_into_period(reading_a, period_a, lower=lower_bound)
    n_candidates = int(np.ceil((upper_bound - lower_bound) / period_a)) + 1
    steps = np.arange(n_candidates)
    result: NDArray[np.float64] = first[..., None] + steps * period_a
    return result


def _miss_round_circle(
    candidates: NDArray[np.float64], reading_b: NDArray[np.float64], period_b: float
) -> NDArray[np.float64]:
    """Return each candidate's distance from ``reading_b`` the short way round ``period_b``."""
    offset = candidates - reading_b[..., None]
    result: NDArray[np.float64] = np.abs(fold_into_period(offset, period_b, lower=-period_b / 2.0))
    return result


def _keep_nearest(
    candidates: NDArray[np.float64], miss: NDArray[np.float64], tolerance: float
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return the candidate with the smallest miss, ``nan`` past ``tolerance``, and that miss."""
    nearest = np.argmin(miss, axis=-1)[..., None]
    nearest_miss = np.take_along_axis(miss, nearest, axis=-1)[..., 0]
    nearest_value = np.take_along_axis(candidates, nearest, axis=-1)[..., 0]
    return np.where(nearest_miss <= tolerance, nearest_value, np.nan), nearest_miss


# Shared helpers: argument checks and the weighting, for the window's price and both FFTs


def _validated_window(weights: ArrayLike) -> NDArray[np.float64]:
    """Return ``weights`` as a non-empty 1-D float array, or raise."""
    weights_arr = np.asarray(weights, dtype=np.float64)
    if weights_arr.ndim != 1 or weights_arr.size == 0:
        msg = f"window must be one-dimensional and non-empty, got shape {weights_arr.shape}."
        raise ValueError(msg)
    return weights_arr


def _weighted_for_fft(
    samples: ArrayLike, n_fft: int | None, weights: ArrayLike | None, axis: int
) -> tuple[NDArray[np.complex128], int]:
    """Check ``n_fft`` and ``weights`` against ``axis``, apply the weights, resolve ``n_fft``."""
    moved = np.moveaxis(np.asarray(samples, dtype=np.complex128), axis, -1)
    n_samples = moved.shape[-1]
    n_fft = n_samples if n_fft is None else n_fft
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
