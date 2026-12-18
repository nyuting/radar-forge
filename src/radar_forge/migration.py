r"""Range migration: the keystone transform, Doppler-rate compensation and their searches.

``data_rfst`` is compressed pulses, range (the fast axis) by slow time, stored
``(n_pulses, n_range[, n_rx])``; each correction works in the range spectrum, at range frequency
:math:`f` of radio frequency :math:`f_0 + f`, and returns a frozen result with a new ``data_rfst``.
:func:`pulse_compress` makes ``data_rfst``. :func:`integrated_peak` reads a map's peak off the bin
grid, the measure of a correction's loss; the searches keep range on the grid. The guide page is
``docs/user-guide/07-range-migration.md``.

References
----------
.. [1] R. P. Perry, R. C. DiPietro and R. L. Fante, "SAR imaging of moving targets," *IEEE
       Trans. Aerospace and Electronic Systems*, vol. 35, no. 1, pp. 188-200, 1999.
.. [2] D. Zhu, Y. Li and Z. Zhu, "A keystone transform without interpolation for SAR ground
       moving-target imaging," *IEEE Geosci. Remote Sens. Lett.*, vol. 4, no. 1, pp. 18-22, 2007.
.. [3] P. Huang, G. Liao, Z. Yang, X.-G. Xia, J.-T. Ma and J. Ma, "Long-time coherent
       integration for weak maneuvering target detection and high-order motion parameter
       estimation based on keystone transform," *IEEE Trans. Signal Processing*, vol. 64,
       no. 15, pp. 4013-4026, 2016.
.. [4] D. Kirkland, "Imaging moving targets using the second-order keystone transform," *IET
       Radar, Sonar & Navigation*, vol. 5, no. 8, pp. 902-910, 2011.
.. [5] L. I. Bluestein, "A linear filtering approach to the computation of discrete Fourier
       transform," *IEEE Trans. Audio and Electroacoustics*, vol. 18, no. 4, pp. 451-455, 1970.
.. [6] A. V. Oppenheim and R. W. Schafer, *Discrete-Time Signal Processing*, 3rd ed.,
       Pearson, 2010.
.. [7] M. A. Richards, *Fundamentals of Radar Signal Processing*, 2nd ed., McGraw-Hill, 2014.
.. [8] M. A. Richards, "The keystone transformation for correcting range migration in
       range-Doppler processing," technical memo, Georgia Institute of Technology, March 2014.
"""

from __future__ import annotations

import operator
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Literal, get_args

import numpy as np
from numpy.typing import ArrayLike, NDArray

from radar_forge._fourier import aboutanios_mulgrew, next_power_of_two, signed_cycles
from radar_forge.dsp import matched_filter
from radar_forge.propagation import wavenumber_radpm
from radar_forge.radar import Radar
from radar_forge.signal import RangeGate, lfm_chirp

__all__ = [
    "KEYSTONE_METHODS",
    "CompensatedPulses",
    "DopplerRateCompensation",
    "FoldFactorSearch",
    "IntegratedPeak",
    "KeystoneMethod",
    "KeystoneResult",
    "RangeSpectrum",
    "compensate_migration",
    "doppler_rate_compensation",
    "fold_factor_search",
    "integrated_peak",
    "keystone",
    "pulse_compress",
    "range_spectrum",
    "second_order_keystone",
]

KeystoneMethod = Literal["czt", "sinc"]
"""How slow time is rescaled: band-limited (DFT) interpolation by chirp-z, or truncated sinc."""

KEYSTONE_METHODS: tuple[KeystoneMethod, ...] = get_args(KeystoneMethod)
"""The keystone methods as a tuple."""


def pulse_compress(
    cube: ArrayLike, radar: Radar, *, gate: RangeGate | None = None
) -> NDArray[np.complex128]:
    """Matched-filter a pulsed cube along fast time: ``data_rfst``, the same shape.

    Without a gate, or with one recording the whole PRI, the rows are one stream, since the
    receiver keeps listening: compressed as one and cut back into rows, an echo that runs into
    the next row compresses whole and every cell holds the same noise. Each trailing channel is
    its own stream. A gated cube's rows are not contiguous, so each is compressed alone. Either
    way the reference's group delay, ``n_reference - 1``, is cut, so the gate's first sample
    lands at bin 0 (Richards [7]_ §4.6).
    """
    samples = np.asarray(cube, dtype=np.complex128)
    gate = RangeGate() if gate is None else gate
    if samples.shape[1] != gate.n_samples(radar):
        msg = (
            f"the cube's {samples.shape[1]} samples a row are not the {gate.n_samples(radar)} "
            "its range gate records; pass the gate it was synthesised through."
        )
        raise ValueError(msg)
    transmitter, sample_rate_hz = radar.transmitter, radar.receiver.sample_rate_hz
    reference = lfm_chirp(transmitter.bandwidth_hz, transmitter.chirp_duration_s, sample_rate_hz)
    start = reference.size - 1
    if gate.is_whole_pri(radar):
        n_stream = samples.shape[0] * samples.shape[1]
        stream = matched_filter(samples.reshape(n_stream, -1), reference, axis=0)
        return stream[start : start + n_stream].reshape(samples.shape)
    return matched_filter(samples, reference, axis=1)[:, start : start + samples.shape[1]]


@dataclass(frozen=True)
class RangeSpectrum:
    """The range spectrum ``(n_pulses, n_range_fft[, n_rx])`` and its signed frequency axis."""

    spectrum: NDArray[np.complex128]
    range_frequency_hz: NDArray[np.float64]
    n_range: int

    def data_rfst(self, spectrum: ArrayLike | None = None) -> NDArray[np.complex128]:
        """Return ``spectrum`` (default: this one) back in range, cut to ``n_range`` bins."""
        values = self.spectrum if spectrum is None else np.asarray(spectrum)
        result: NDArray[np.complex128] = np.fft.ifft(values, axis=1)[:, : self.n_range]
        return result


def range_spectrum(
    data_rfst: ArrayLike, *, sample_rate_hz: float, n_range_fft: int | None = None
) -> RangeSpectrum:
    r"""Return the FFT of ``data_rfst`` along range, unshifted, with its signed frequencies.

    ``n_range_fft``, :math:`M`, defaults to the next power of two at least twice the range bins,
    so a walk of up to ``n_range`` bins cannot wrap. Bin :math:`i` is :math:`f = i f_s/M` below
    :math:`M/2` and :math:`(i - M) f_s/M` at or above it, as ``fftfreq`` (Oppenheim [6]_ §8.5).
    """
    data = _as_data_rfst(data_rfst)
    n_range = data.shape[1]
    n_fft = _default_n_range_fft(n_range) if n_range_fft is None else n_range_fft
    if n_fft < n_range or not sample_rate_hz > 0.0:
        msg = f"n_range_fft ({n_fft}) must cover the {n_range} range bins; f_s must be positive."
        raise ValueError(msg)
    spectrum = np.fft.fft(data, n=n_fft, axis=1)
    frequency_hz = np.asarray(np.fft.fftfreq(n_fft, 1.0 / sample_rate_hz), dtype=np.float64)
    return RangeSpectrum(spectrum, frequency_hz, n_range)


def _as_data_rfst(data_rfst: ArrayLike) -> NDArray[np.complex128]:
    """Return ``data_rfst`` as complex, refusing fewer than two axes or an empty one."""
    data = np.asarray(data_rfst, dtype=np.complex128)
    if data.ndim < 2 or min(data.shape[:2]) < 1:
        msg = f"data_rfst must be (n_pulses, n_range[, n_rx]); got shape {data.shape}."
        raise ValueError(msg)
    return data


def _default_n_range_fft(n_range: int) -> int:
    """Return the next power of two at least ``2 n_range``."""
    return next_power_of_two(2 * n_range)


@dataclass(frozen=True)
class KeystoneResult:
    r"""A rescaled ``data_rfst``, and the scale that rescaled it.

    ``slow_time_scale`` is :math:`t/\tau` per frequency: :math:`s(f)` from :func:`keystone`,
    :math:`\sqrt{s(f)}` from :func:`second_order_keystone`. :math:`t` is slow time, zero at pulse
    0, and :math:`\tau` the keystoned slow time.
    """

    data_rfst: NDArray[np.complex128]
    range_frequency_hz: NDArray[np.float64]
    slow_time_scale: NDArray[np.float64]
    fold_factor: int
    method: KeystoneMethod


def keystone(
    data_rfst: ArrayLike,
    *,
    carrier_frequency_hz: float,
    sample_rate_hz: float,
    fold_factor: int = 0,
    method: KeystoneMethod = "czt",
    n_range_fft: int | None = None,
) -> KeystoneResult:
    r"""Remove linear range walk for every velocity at once: :math:`t = \tau f_0/(f_0 + f)`.

    Substituting into :math:`(f_0 + f)\dot R_b t` leaves :math:`f_0 \dot R_b \tau`, the same at
    every range frequency, so each echo stays in its pulse-0 range bin (Richards [8]_, eqs. 8 to
    11, after Perry [1]_). ``method`` interpolates each frequency's pulses: band-limited by a
    chirp-z transform, or the baseline, a Hann-tapered sinc of eight pulses each side. DFT
    interpolation treats the burst as periodic, so both ends ring, the closing pulses most. Slow
    time sees only the alias of a Doppler beyond :math:`\pm\mathrm{PRF}/2`; the fold factor
    :math:`F`, the whole PRFs folded away, is put back by :math:`e^{+j 2\pi F m f_0/(f_0 + f)}`
    (Richards [8]_, eq. 16).
    """
    try:
        operator.index(fold_factor)
    except TypeError:
        msg = f"fold_factor must be an integer; got {fold_factor!r}."
        raise ValueError(msg) from None
    spectrum = range_spectrum(data_rfst, sample_rate_hz=sample_rate_hz, n_range_fft=n_range_fft)
    slow_time_scale = _keystone_scale(spectrum.range_frequency_hz, carrier_frequency_hz)
    rescaled = _interpolate_slow_time(spectrum.spectrum, slow_time_scale, method)
    if fold_factor:
        fold_phase = _fold_phase(slow_time_scale, rescaled.shape[-1]) ** fold_factor
        rescaled *= _insert_channel_axes(fold_phase, rescaled.ndim)
    return KeystoneResult(
        _to_rfst(rescaled, spectrum.n_range),
        spectrum.range_frequency_hz,
        slow_time_scale,
        int(fold_factor),
        method,
    )


def _keystone_scale(
    range_frequency_hz: NDArray[np.float64], carrier_frequency_hz: float
) -> NDArray[np.float64]:
    r"""Return :math:`s(f) = f_0/(f_0 + f)`, refusing a radio frequency at or below zero."""
    radio_hz = carrier_frequency_hz + range_frequency_hz
    if not np.all(radio_hz > 0.0):
        msg = "carrier_frequency_hz must exceed half the sample rate: f0 + f must stay positive."
        raise ValueError(msg)
    result: NDArray[np.float64] = carrier_frequency_hz / radio_hz
    return result


def _fold_phase(slow_time_scale: NDArray[np.float64], n_pulses: int) -> NDArray[np.complex128]:
    r"""Return one fold factor's phase :math:`e^{+j 2\pi m s(f)}`, ``(n_range_fft, n_pulses)``."""
    pulse = np.arange(n_pulses, dtype=np.float64)
    result: NDArray[np.complex128] = np.exp(2j * np.pi * slow_time_scale[:, None] * pulse)
    return result


def _insert_channel_axes(values: NDArray[np.complex128], ndim: int) -> NDArray[np.complex128]:
    """Reshape a ``(n_range_fft, n)`` factor to meet ``(n_range_fft, [n_rx,] n)`` work arrays."""
    return values.reshape(values.shape[:1] + (1,) * (ndim - 2) + values.shape[1:])


def _to_rfst(by_frequency: NDArray[np.complex128], n_range: int) -> NDArray[np.complex128]:
    """Return a ``(n_range_fft, [n_rx,] n_pulses)`` spectrum as ``data_rfst``, cut to range."""
    profiles = np.fft.ifft(by_frequency, axis=0)[:n_range]
    return np.moveaxis(profiles, (0, -1), (1, 0))


# Range frequencies a chirp-z block holds: 256 x L complex is 8 MiB at L = 2048, times n_rx in
# the interpolation's work arrays.
_PLAN_BLOCK_ROWS = 256


def _interpolate_slow_time(
    spectrum: NDArray[np.complex128], slow_time_scale: NDArray[np.float64], method: KeystoneMethod
) -> NDArray[np.complex128]:
    r"""Return each range frequency's slow time read at :math:`s\,m`, ``(M, [n_rx,] N)``.

    ``spectrum`` is ``(n_pulses, M[, n_rx])``; ``slow_time_scale``, :math:`s`, is :math:`t/\tau`,
    one per range frequency (:math:`s(f)` or its square root, as :class:`KeystoneResult` says).
    ``"czt"`` is the band-limited interpolant of the :math:`N` pulses,
    :math:`\frac1N\sum_{k=-h}^{N-1-h} S[k] e^{j 2\pi k s m/N}`, :math:`h = \lfloor N/2\rfloor`:
    with :math:`k' = k + h` a chirp-z transform along :math:`W = e^{j 2\pi s/N}` of the slow-time
    DFT shifted by :math:`h`, times :math:`e^{-j 2\pi s h m/N}`; a keystone by such a scaled
    transform needs no interpolation kernel (Zhu [2]_). Bluestein's convolution [5]_ does every
    frequency in one batch. Every keystone comes here, so this refuses an unknown ``method``.
    """
    if method not in KEYSTONE_METHODS:
        msg = f"method must be one of {list(KEYSTONE_METHODS)}; got {method!r}."
        raise ValueError(msg)
    if method == "sinc":
        by_frequency = np.moveaxis(spectrum, 1, 0)  # (M, n_pulses[, n_rx])
        return np.moveaxis(_sinc_rescale(by_frequency, slow_time_scale), 1, -1)
    n_pulses = spectrum.shape[0]
    pre_chirp, kernel_fft, post_chirp = _chirp_z_plan(n_pulses, slow_time_scale.tobytes())
    # (n_pulses, M[, n_rx]) -> (M[, n_rx], n_pulses): slow time last, where its FFTs are contiguous.
    work = np.ascontiguousarray(np.moveaxis(spectrum, (1, 0), (0, -1)))
    half = n_pulses // 2
    # Multiplying by e^{j 2 pi h n / N} before the DFT shifts its output by h bins; the plan's
    # post_chirp undoes it.
    work *= np.exp(2j * np.pi * half * np.arange(n_pulses) / n_pulses)
    n_convolution_fft = kernel_fft.shape[1]
    # A block of range frequencies at a time bounds the length-L work arrays; it is in place.
    for start in range(0, work.shape[0], _PLAN_BLOCK_ROWS):
        rows = slice(start, start + _PLAN_BLOCK_ROWS)
        shifted = np.fft.fft(work[rows], axis=-1)
        shifted *= _insert_channel_axes(pre_chirp[rows], work.ndim)
        convolved = np.fft.fft(shifted, n=n_convolution_fft, axis=-1)
        convolved *= _insert_channel_axes(kernel_fft[rows], work.ndim)
        work[rows] = np.fft.ifft(convolved, axis=-1)[..., :n_pulses]
        work[rows] *= _insert_channel_axes(post_chirp[rows], work.ndim)
    return work


# One plan is kept, 16 M (2N + L) bytes: every scan of a scenario keystones on one grid, and
# building the plan is most of the cost.
@lru_cache(maxsize=1)
def _chirp_z_plan(
    n_pulses: int, slow_time_scale_bytes: bytes
) -> tuple[NDArray[np.complex128], NDArray[np.complex128], NDArray[np.complex128]]:
    r"""Return Bluestein's chirps for :math:`X[m] = \sum_n x[n] W^{nm}`, one row per frequency.

    With :math:`nm = (n^2 + m^2 - (m - n)^2)/2`, :math:`X[m] = W^{m^2/2}\sum_n x[n] W^{n^2/2}
    W^{-(m-n)^2/2}`, a linear convolution done by FFTs of length :math:`L \ge 2N - 1` (Bluestein
    [5]_). The last chirp also carries the shift's :math:`e^{-j 2\pi s h m/N}` and the
    :math:`1/N`.
    """
    slow_time_scale = np.frombuffer(slow_time_scale_bytes, dtype=np.float64)[:, None]
    index = np.arange(n_pulses, dtype=np.float64)
    # The chirps are complex by construction; asarray states it where the stubs cannot.
    pre_chirp = np.asarray(
        np.exp(1j * np.pi * slow_time_scale * index**2 / n_pulses), dtype=np.complex128
    )
    n_convolution_fft = next_power_of_two(2 * n_pulses - 1)
    lag = np.arange(n_convolution_fft, dtype=np.float64)
    # Lags L - N + 1 to L - 1 are the negative lags -(N - 1) to -1 of the circular convolution.
    lag_squared = np.where(lag < n_pulses, lag, lag - n_convolution_fft) ** 2
    kernel_fft: NDArray[np.complex128] = np.empty(
        (slow_time_scale.size, n_convolution_fft), dtype=np.complex128
    )
    for start in range(0, slow_time_scale.size, _PLAN_BLOCK_ROWS):
        # A block of rows at a time bounds the kernel's temporaries.
        rows = slice(start, start + _PLAN_BLOCK_ROWS)
        kernel = np.exp(-1j * np.pi * slow_time_scale[rows] * lag_squared / n_pulses)
        # Lags no pair of samples reaches stay zero, so the circular convolution is linear.
        kernel[:, n_pulses : n_convolution_fft - n_pulses + 1] = 0.0
        kernel_fft[rows] = np.fft.fft(kernel, axis=1)
    half = n_pulses // 2
    shift = np.exp(-2j * np.pi * slow_time_scale * half * index / n_pulses)
    post_chirp = np.asarray(pre_chirp * shift / n_pulses, dtype=np.complex128)
    return pre_chirp, kernel_fft, post_chirp


# Half-length, in pulses, of the truncated-sinc baseline's Hann-tapered kernel.
_SINC_HALF_TAPS = 8


def _sinc_rescale(
    by_frequency: NDArray[np.complex128], slow_time_scale: NDArray[np.float64]
) -> NDArray[np.complex128]:
    """Return a Hann-tapered sinc interpolation at ``slow_time_scale * m``, zero past the burst.

    ``by_frequency`` is ``(n_range_fft, n_pulses[, n_rx])``, and so is the result.
    """
    n_pulses = by_frequency.shape[1]
    position = slow_time_scale[:, None] * np.arange(n_pulses, dtype=np.float64)
    base = np.floor(position).astype(np.int64)
    result = np.zeros_like(by_frequency)
    # One pass per kernel tap, a fixed sixteen; each pass is vectorised over the cube.
    for tap in range(1 - _SINC_HALF_TAPS, _SINC_HALF_TAPS + 1):
        index = base + tap
        offset = position - index
        weight = np.sinc(offset) * 0.5 * (1.0 + np.cos(np.pi * offset / _SINC_HALF_TAPS))
        weight = np.where((index >= 0) & (index < n_pulses), weight, 0.0)
        clipped = _append_channel_axes(np.clip(index, 0, n_pulses - 1), by_frequency.ndim)
        taken = np.take_along_axis(by_frequency, clipped, axis=1)
        result += _append_channel_axes(weight, by_frequency.ndim) * taken
    return result


def _append_channel_axes(values: NDArray[Any], ndim: int) -> NDArray[Any]:
    """Append unit axes so a ``(n_pulses, n_range_fft)`` factor meets trailing channels."""
    return values.reshape(values.shape + (1,) * (ndim - values.ndim))


@dataclass(frozen=True)
class FoldFactorSearch:
    """The keystone's integrated peak at each fold factor, and the best one applied.

    ``doppler_cycles_per_pulse`` is the peak's unfolded Doppler at the carrier in cycles per
    pulse, that is in PRFs, positive closing (``propagation.doppler_shift_hz``).
    ``integrated_peak_linear`` is a linear power with range on the bin grid, as
    ``integrated_peak(refine_range=False)`` reads it; not a loss.
    """

    data_rfst: NDArray[np.complex128]
    fold_factors: NDArray[np.int64]
    integrated_peak_linear: NDArray[np.float64]
    fold_factor: int
    doppler_cycles_per_pulse: float


def fold_factor_search(
    data_rfst: ArrayLike,
    *,
    carrier_frequency_hz: float,
    sample_rate_hz: float,
    bandwidth_hz: float,
    fold_factor_max: int,
    method: KeystoneMethod = "czt",
    n_range_fft: int | None = None,
) -> FoldFactorSearch:
    r"""Keystone at every fold factor in :math:`[-F_{max}, F_{max}]`; keep the brightest peak.

    A wrong :math:`F` leaves a walk of :math:`\Delta F\,\lambda\,\mathrm{PRF}` metres a second, so
    the integrated peak of the whole map is largest at the true one (Richards [8]_, §6). The
    Doppler at :math:`f_0 + f` is :math:`\nu (f_0 + f)/f_0` PRFs; when the band edges
    :math:`f = \pm B/2` (``bandwidth_hz``) put the peak's :math:`\nu` in two fold intervals, one
    :math:`F` cannot keystone it and the target is refused, a case Richards [8]_ sets aside (its
    footnote 7).
    """
    if fold_factor_max < 0:
        msg = f"fold_factor_max must be non-negative; got {fold_factor_max}."
        raise ValueError(msg)
    spectrum = range_spectrum(data_rfst, sample_rate_hz=sample_rate_hz, n_range_fft=n_range_fft)
    slow_time_scale = _keystone_scale(spectrum.range_frequency_hz, carrier_frequency_hz)
    rescaled = _interpolate_slow_time(spectrum.spectrum, slow_time_scale, method)
    n_pulses, ndim = rescaled.shape[-1], rescaled.ndim
    # Every (M // n_range)-th frequency undoes the zero padding: the map still spans the gate.
    padding_stride = max(1, slow_time_scale.size // spectrum.n_range)
    thinned = slice(None, None, padding_stride)
    # From F = -F_max up, each hypothesis's phase is the last one's times one fold factor's.
    one_fold = _insert_channel_axes(_fold_phase(slow_time_scale[thinned], n_pulses), ndim)
    hypothesis_phase = np.conj(one_fold) ** fold_factor_max
    fold_factors = np.arange(-fold_factor_max, fold_factor_max + 1)
    peaks, cycles = np.zeros(fold_factors.size), np.zeros(fold_factors.size)
    # One hypothesis at a time: a whole map each.
    for index in range(fold_factors.size):
        peaks[index], cycles[index] = _search_map_peak(rescaled[thinned] * hypothesis_phase)
        hypothesis_phase = hypothesis_phase * one_fold
    best = int(np.argmax(peaks))
    fold_factor = int(fold_factors[best])
    doppler_cycles = signed_cycles(cycles[best]) + fold_factor
    # nu at the band edges, f_0 +- B/2; each must round to the chosen F.
    edges = doppler_cycles * (1.0 + np.array([-0.5, 0.5]) * bandwidth_hz / carrier_frequency_hz)
    if np.any(np.floor(edges + 0.5) != fold_factor):
        msg = (
            f"the target at {doppler_cycles:.4f} PRFs of Doppler spans fold factors "
            f"{np.floor(edges + 0.5).astype(int).tolist()} across the band: one fold factor "
            "cannot keystone it, a case Richards' memo sets aside (its footnote 7)."
        )
        raise ValueError(msg)
    if fold_factor:
        rescaled *= _insert_channel_axes(
            _fold_phase(slow_time_scale, n_pulses) ** fold_factor, ndim
        )
    chosen = _to_rfst(rescaled, spectrum.n_range)
    return FoldFactorSearch(chosen, fold_factors, peaks, fold_factor, float(doppler_cycles))


# Aboutanios-Mulgrew iterations that refine a peak's Doppler, here and in integrated_peak.
_PEAK_ITERATIONS = 3


def _search_map_peak(by_frequency: NDArray[np.complex128]) -> tuple[float, float]:
    """Return a map's peak power and Doppler, cycles per pulse, read as :func:`integrated_peak`.

    ``by_frequency`` is ``(n_range_fft, [n_rx,] n_pulses)``, as the search holds it: the map is
    its FFT over pulses and inverse FFT over range frequency. Range stays on the bin grid.
    """
    n_rows, n_pulses = by_frequency.shape[0], by_frequency.shape[-1]
    image = np.abs(np.fft.ifft(np.fft.fft(by_frequency, axis=-1), axis=0))  # (range, [rx,] Doppler)
    power = image if image.ndim == 2 else np.sum(image**2, axis=tuple(range(1, image.ndim - 1)))
    range_bin, doppler_bin = np.unravel_index(int(np.argmax(power)), power.shape)
    peak_range_idft = np.exp(2j * np.pi * np.arange(n_rows) * range_bin / n_rows) / n_rows
    pulses = np.tensordot(peak_range_idft, by_frequency, axes=(0, 0)).reshape(-1, n_pulses)
    strongest = int(np.argmax(np.sum(np.abs(pulses) ** 2, axis=1)))
    cycles = aboutanios_mulgrew(pulses[strongest], float(doppler_bin), _PEAK_ITERATIONS) / n_pulses
    focused = pulses @ np.exp(-2j * np.pi * cycles * np.arange(n_pulses))
    return float(np.sum(np.abs(focused) ** 2)), float(cycles)


@dataclass(frozen=True)
class DopplerRateCompensation:
    """The filter's search curve ``(n_accelerations, n_jerks)``, and the best one applied."""

    data_rfst: NDArray[np.complex128]
    accelerations_mps2: NDArray[np.float64]
    jerks_mps3: NDArray[np.float64]
    integrated_peak_linear: NDArray[np.float64]
    acceleration_mps2: float
    jerk_mps3: float


# Range bins either side of the brightest cell that score an acceleration hypothesis.
_STRIP_HALF_WIDTH = 2


def doppler_rate_compensation(
    data_rfst: ArrayLike,
    *,
    carrier_frequency_hz: float,
    sample_rate_hz: float,
    prf_hz: float,
    accelerations_mps2: ArrayLike,
    jerks_mps3: ArrayLike | None = None,
    n_range_fft: int | None = None,
) -> DopplerRateCompensation:
    r"""Undo acceleration and jerk on a keystoned cube; search them, keep the brightest peak.

    After the keystone :math:`(f_0 + f) R_b(t)` holds :math:`\ddot R_b \tau^2 f_0^2/(2(f_0 + f))`
    and :math:`\dddot R_b \tau^3 f_0^3/(6(f_0 + f)^2)`, so for a bistatic acceleration
    :math:`a` and jerk :math:`j`, positive receding, the filter (Huang [3]_)

    .. math::

        H(f, \tau) = \exp\left(+j\frac{2\pi}{c}\left[\frac{f_0^2}{f_0 + f}\frac{a\tau^2}{2}
                     + \frac{f_0^3}{(f_0 + f)^2}\frac{j\tau^3}{6}\right]\right)

    cancels both. Every grid pair is scored by :func:`integrated_peak` on up to five range bins
    about the input's brightest cell, which the keystone holds still, with :math:`H` at
    :math:`f = 0`. The rest of :math:`H`, to first order a phase linear in :math:`f`, moves the
    range by :math:`a\tau^2/2`, the range curvature, and no Doppler. The best pair's whole
    :math:`H` is then applied. Jerk defaults to zero. On an unkeystoned cube the filter only
    dechirps; the walk stays.
    """
    data = _as_data_rfst(data_rfst)
    spectrum = range_spectrum(data, sample_rate_hz=sample_rate_hz, n_range_fft=n_range_fft)
    accelerations = np.atleast_1d(np.asarray(accelerations_mps2, dtype=np.float64))
    jerks = np.atleast_1d(np.asarray(0.0 if jerks_mps3 is None else jerks_mps3, np.float64))
    if accelerations.ndim != 1 or jerks.ndim != 1 or not accelerations.size or not jerks.size:
        msg = "accelerations_mps2 and jerks_mps3 must be non-empty vectors."
        raise ValueError(msg)
    n_pulses, ndim = data.shape[0], data.ndim
    centre_bin = int(integrated_peak(data, refine_range=False).range_bin)
    # (n_pulses, up to 2 * _STRIP_HALF_WIDTH + 1[, n_rx]): fewer at the gate's edge.
    strip = data[:, max(0, centre_bin - _STRIP_HALF_WIDTH) : centre_bin + _STRIP_HALF_WIDTH + 1]
    carrier = np.array([0.0])
    quadratic, cubic = _rate_phase_rad(carrier, carrier_frequency_hz, prf_hz, n_pulses)
    peaks = np.zeros((accelerations.size, jerks.size))
    # One hypothesis at a time over the strip: a few thousand samples each.
    for (acceleration_index, jerk_index), _ in np.ndenumerate(peaks):
        phase = np.exp(
            1j * (accelerations[acceleration_index] * quadratic + jerks[jerk_index] * cubic)
        )
        peak = integrated_peak(strip * _append_channel_axes(phase, ndim), refine_range=False)
        peaks[acceleration_index, jerk_index] = peak.power_linear
    best_acceleration_index, best_jerk_index = np.unravel_index(int(np.argmax(peaks)), peaks.shape)
    quadratic, cubic = _rate_phase_rad(
        spectrum.range_frequency_hz, carrier_frequency_hz, prf_hz, n_pulses
    )
    best_phase = np.exp(
        1j * (accelerations[best_acceleration_index] * quadratic + jerks[best_jerk_index] * cubic)
    )
    return DopplerRateCompensation(
        spectrum.data_rfst(spectrum.spectrum * _append_channel_axes(best_phase, ndim)),
        accelerations,
        jerks,
        peaks,
        float(accelerations[best_acceleration_index]),
        float(jerks[best_jerk_index]),
    )


def _rate_phase_rad(
    range_frequency_hz: NDArray[np.float64],
    carrier_frequency_hz: float,
    prf_hz: float,
    n_pulses: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    r"""Return :math:`H`'s phase per unit acceleration and per unit jerk, ``(n_pulses, n_f)``."""
    tau_s = (np.arange(n_pulses, dtype=np.float64) / prf_hz)[:, None]
    slow_time_scale = _keystone_scale(range_frequency_hz, carrier_frequency_hz)
    carrier_wavenumber_radpm = float(wavenumber_radpm(carrier_frequency_hz))
    quadratic = carrier_wavenumber_radpm * slow_time_scale * tau_s**2 / 2.0
    cubic = carrier_wavenumber_radpm * slow_time_scale**2 * tau_s**3 / 6.0
    return quadratic, cubic


def second_order_keystone(
    data_rfst: ArrayLike,
    *,
    carrier_frequency_hz: float,
    sample_rate_hz: float,
    method: KeystoneMethod = "czt",
    n_range_fft: int | None = None,
) -> KeystoneResult:
    r"""Remove range curvature: :math:`t = \tau\sqrt{f_0/(f_0 + f)}`.

    Substituting into :math:`(f_0 + f)\ddot R_b t^2/2` leaves :math:`f_0 \ddot R_b \tau^2/2`,
    the same at every range frequency, so a target accelerating from rest at pulse 0 stays in
    one range bin (Kirkland [4]_). It rescales any linear walk too, so it suits a target
    whose walk is removed or negligible; the quadratic phase is left for
    :func:`doppler_rate_compensation`. Interpolation as :func:`keystone`.
    """
    spectrum = range_spectrum(data_rfst, sample_rate_hz=sample_rate_hz, n_range_fft=n_range_fft)
    slow_time_scale = np.sqrt(_keystone_scale(spectrum.range_frequency_hz, carrier_frequency_hz))
    rescaled = _interpolate_slow_time(spectrum.spectrum, slow_time_scale, method)
    return KeystoneResult(
        _to_rfst(rescaled, spectrum.n_range),
        spectrum.range_frequency_hz,
        slow_time_scale,
        0,
        method,
    )


@dataclass(frozen=True)
class IntegratedPeak:
    """A map's peak power off the bin grid, at a fractional unshifted Doppler bin and range bin."""

    power_linear: float
    doppler_bin: float
    range_bin: float


def integrated_peak(
    data_rfst: ArrayLike, *, refine_range: bool = True, oversample: int = 16
) -> IntegratedPeak:
    r"""Return the peak of :math:`|\mathrm{FFT}_m(\mathrm{data})|^2`, the map, off the bin grid.

    The strongest cell of the unshifted Doppler FFT, its Doppler refined on that range bin by
    three Aboutanios-Mulgrew iterations (:func:`~radar_forge._fourier.aboutanios_mulgrew`); with
    ``refine_range``, its range by band-limited interpolation of the Doppler-focused profile on
    a ``1/oversample``-bin grid. Off the grid, straddle loss
    (:func:`~radar_forge.dsp.straddle_loss_db`) cannot pass for migration loss. Channels add in
    power.
    """
    data = _as_data_rfst(data_rfst)
    n_pulses, n_range = data.shape[:2]
    # The Doppler FFT, unshifted, taken where slow time is contiguous.
    pulses_last = np.ascontiguousarray(np.moveaxis(data, 0, -1))
    magnitude = np.moveaxis(
        np.abs(np.fft.fft(pulses_last, axis=-1)), -1, 0
    )  # (n_pulses, n_range[, n_rx])
    power = magnitude if data.ndim == 2 else np.sum(magnitude**2, axis=tuple(range(2, data.ndim)))
    doppler_bin, range_bin = np.unravel_index(int(np.argmax(power)), power.shape)
    pulses = data[:, range_bin].reshape(n_pulses, -1)  # (n_pulses, n_rx or 1)
    strongest = int(np.argmax(np.sum(np.abs(pulses) ** 2, axis=0)))
    cycles = aboutanios_mulgrew(pulses[:, strongest], float(doppler_bin), _PEAK_ITERATIONS)
    cycles /= n_pulses
    focus_doppler = np.exp(-2j * np.pi * cycles * np.arange(n_pulses))
    refined_doppler_bin = float(cycles * n_pulses % n_pulses)
    if not refine_range:
        power_linear = float(np.sum(np.abs(focus_doppler @ pulses) ** 2))
        return IntegratedPeak(power_linear, refined_doppler_bin, float(range_bin))
    # (n_range, n_rx or 1): the Doppler-focused range profile.
    profile = np.tensordot(focus_doppler, data, axes=(0, 0)).reshape(n_range, -1)
    n_fft = _default_n_range_fft(n_range)
    offsets = range_bin + np.arange(-oversample, oversample + 1) / oversample
    between_bins_idft = np.exp(2j * np.pi * np.outer(offsets, np.fft.fftfreq(n_fft)))
    interpolated = between_bins_idft @ np.fft.fft(profile, n=n_fft, axis=0) / n_fft
    power_fine = np.sum(np.abs(interpolated) ** 2, axis=1)
    best = int(np.argmax(power_fine))
    return IntegratedPeak(float(power_fine[best]), refined_doppler_bin, float(offsets[best]))


@dataclass(frozen=True)
class CompensatedPulses:
    """``[migration]`` applied to ``data_rfst``: the result, and each step that ran or ``None``."""

    data_rfst: NDArray[np.complex128]
    keystone: KeystoneResult | None
    fold: FoldFactorSearch | None
    rate: DopplerRateCompensation | None

    @property
    def fold_factor(self) -> int:
        """The fold factor the keystone used: searched, or 0."""
        return 0 if self.fold is None else self.fold.fold_factor

    @property
    def acceleration_mps2(self) -> float:
        """The bistatic acceleration the Doppler-rate filter removed, m/s²: searched, or 0."""
        return 0.0 if self.rate is None else self.rate.acceleration_mps2


# compensate_migration's ``keystone`` argument names the interpolation and hides the function.
_keystone = keystone
# The methods ``MigrationSettings.method`` allows.
_MIGRATION_METHODS = ("none", "keystone", "keystone_doppler_rate")


def compensate_migration(
    data_rfst: ArrayLike,
    radar: Radar,
    *,
    method: Literal["none", "keystone", "keystone_doppler_rate"] = "none",
    keystone: KeystoneMethod = "czt",
    fold_factor_max: int = 0,
    accelerations_mps2: ArrayLike = (),
) -> CompensatedPulses:
    """Apply a ``[migration]`` table's fields: keystone, its fold-factor search, Doppler rate.

    ``method`` ``"keystone"`` keystones, searching the fold factor when ``fold_factor_max`` is
    positive; ``"keystone_doppler_rate"`` then searches ``accelerations_mps2`` with the
    Doppler-rate filter. ``keystone`` names the interpolation, ``"czt"`` or ``"sinc"``. It refuses
    what ``MigrationSettings`` refuses: an unknown ``method`` or ``keystone``, and a search its
    ``method`` does not run.
    """
    if method not in _MIGRATION_METHODS:
        msg = f"method must be one of {list(_MIGRATION_METHODS)}; got {method!r}."
        raise ValueError(msg)
    if keystone not in KEYSTONE_METHODS:
        msg = f"keystone must be one of {list(KEYSTONE_METHODS)}; got {keystone!r}."
        raise ValueError(msg)
    if fold_factor_max < 0 or (method == "none" and fold_factor_max):
        msg = f"fold_factor_max must be >= 0, and needs a keystone method; got {fold_factor_max}."
        raise ValueError(msg)
    searches = method == "keystone_doppler_rate"
    if searches != bool(np.asarray(accelerations_mps2).size):
        msg = 'accelerations_mps2 goes with method = "keystone_doppler_rate" and only with it.'
        raise ValueError(msg)
    data = np.asarray(data_rfst, dtype=np.complex128)
    if method == "none":
        return CompensatedPulses(data, None, None, None)
    transmitter, sample_rate_hz = radar.transmitter, radar.receiver.sample_rate_hz
    carrier_hz = transmitter.carrier_frequency_hz
    keystoned, fold = None, None
    if fold_factor_max > 0:
        fold = fold_factor_search(
            data,
            carrier_frequency_hz=carrier_hz,
            sample_rate_hz=sample_rate_hz,
            bandwidth_hz=transmitter.bandwidth_hz,
            fold_factor_max=fold_factor_max,
            method=keystone,
        )
        data = fold.data_rfst
    else:
        keystoned = _keystone(
            data, carrier_frequency_hz=carrier_hz, sample_rate_hz=sample_rate_hz, method=keystone
        )
        data = keystoned.data_rfst
    rate = None
    if searches:
        rate = doppler_rate_compensation(
            data,
            carrier_frequency_hz=carrier_hz,
            sample_rate_hz=sample_rate_hz,
            prf_hz=transmitter.prf_hz,
            accelerations_mps2=accelerations_mps2,
        )
        data = rate.data_rfst
    return CompensatedPulses(data, keystoned, fold, rate)
