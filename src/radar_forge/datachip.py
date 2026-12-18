r"""The data chip: a crop of a cube around one target, and the fine estimates made on it.

The guide page is ``docs/user-guide/08-the-data-chip.md``. Slow time's phase at pulse :math:`m`,
from 0, is :math:`-2\pi R_b(t)/\lambda = \phi_0 + c_1 m + c_2 m^2 + c_3 m^3`.

References
----------
.. [1] D. C. Rife and R. R. Boorstyn, "Single-tone parameter estimation from discrete-time
       observations," *IEEE Trans. Information Theory*, vol. 20, no. 5, pp. 591-598, 1974.
.. [2] B. G. Quinn, "Estimating frequency by interpolation using Fourier coefficients," *IEEE
       Trans. Signal Processing*, vol. 42, no. 5, pp. 1264-1268, 1994.
.. [3] E. Jacobsen and P. Kootsookos, "Fast, accurate frequency estimators," *IEEE Signal
       Processing Magazine*, vol. 24, no. 3, pp. 123-125, 2007.
.. [4] Ç. Candan, "A method for fine resolution frequency estimation from three DFT samples,"
       *IEEE Signal Processing Letters*, vol. 18, no. 6, pp. 351-354, 2011.
.. [5] E. Aboutanios and B. Mulgrew, "Iterative frequency estimation by interpolation on
       Fourier coefficients," *IEEE Trans. Signal Processing*, vol. 53, no. 4, pp. 1237-1242,
       2005.
.. [6] S. Peleg and B. Porat, "Estimation and classification of polynomial-phase signals,"
       *IEEE Trans. Information Theory*, vol. 37, no. 2, pp. 422-430, 1991.
.. [7] S. Peleg and B. Porat, "The Cramer-Rao lower bound for signals with constant
       amplitude and polynomial phase," *IEEE Trans. Signal Processing*, vol. 39, no. 3,
       pp. 749-752, 1991.
.. [8] P. O'Shea, "A fast algorithm for estimating the parameters of a quadratic FM signal,"
       *IEEE Trans. Signal Processing*, vol. 52, no. 2, pp. 385-393, 2004.
.. [9] J. Xu, X.-G. Xia, S.-B. Peng, J. Yu, Y.-N. Peng and L.-C. Qian, "Radar maneuvering
       target motion estimation based on generalized Radon-Fourier transform," *IEEE Trans.
       Signal Processing*, vol. 60, no. 12, pp. 6190-6201, 2012.
.. [10] S. M. Kay, *Fundamentals of Statistical Signal Processing: Estimation Theory*,
        Prentice Hall, 1993.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, get_args

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import minimize, minimize_scalar

from radar_forge._fourier import aboutanios_mulgrew, next_power_of_two, signed_cycles
from radar_forge._periodic import fold
from radar_forge._validation import count, instance, integer, real
from radar_forge.constants import SPEED_OF_LIGHT_MPS
from radar_forge.propagation import bistatic_range_rate_from_doppler_mps, wavenumber_radpm

__all__ = [
    "FINE_METHODS",
    "ChipProcessing",
    "CramerRaoBounds",
    "DataChip",
    "FineEstimate",
    "FineMethod",
    "cramer_rao_bounds",
    "crop_range_doppler",
    "crop_slow_time",
    "estimate_fine",
    "estimate_tone",
]

FineMethod = Literal[
    "aboutanios_mulgrew", "parabolic", "quinn", "jacobsen", "candan", "haf", "cpf", "grft"
]
"""The fine estimators: five tone interpolators, then three polynomial-phase methods."""

FINE_METHODS: tuple[FineMethod, ...] = get_args(FineMethod)
"""The fine estimators as a tuple."""

_TONE_METHODS = FINE_METHODS[:5]

# The fewest pulses a phase method fits from, at order 2 and 3: below them HAF's lag products
# hold under 3 samples and CPF's order-3 side slices hold no lag (GRFT starts from CPF). HAF at
# order 3 fits 5 pulses but not 6, so its floor is 7.
_FEWEST_PULSES = {"haf": (5, 7), "cpf": (3, 5), "grft": (3, 5)}


@dataclass(frozen=True)
class ChipProcessing:
    """What the parent's processing did, as a chip needs it to refine an estimate.

    ``noise_power_w`` is the noise in one cell of the parent's ``data_rfst``; the fold factor,
    acceleration and jerk are what the migration correction applied (bistatic).
    ``band_centre_hz`` and ``band_extent_hz`` place the echo's band in the chip's range spectrum.
    A compressed pulse's band is ``bandwidth_hz`` wide about zero, the default. A deramped FMCW
    profile's is one-sided: from 0 Hz, the sweep's start, to a whole sample rate below it, so
    ``band_centre_hz = -f_s/2`` and ``band_extent_hz = f_s``. Every frequency, rate and power is
    positive and finite, the band's centre and the compensated terms finite.
    ``noise_range_correlation`` is the noise's correlation between range cells l apart,
    :math:`E[x_{n+l} x_n^*]/P_n` for l = 0, 1, ...: 1 first, none larger in size, zero past its
    end. A matched filter's is the reference's autocorrelation, an unwindowed range FFT's
    ``(1.0,)``. Without it the band is taken as flat, holding all of a cell's noise.
    """

    carrier_frequency_hz: float
    bandwidth_hz: float
    sample_rate_hz: float
    prf_hz: float
    noise_power_w: float
    keystone_applied: bool = False
    fold_factor: int = 0
    compensated_acceleration_mps2: float = 0.0
    compensated_jerk_mps3: float = 0.0
    band_centre_hz: float = 0.0
    band_extent_hz: float | None = None
    noise_range_correlation: tuple[complex, ...] | None = None

    def __post_init__(self) -> None:
        """Refuse a field out of its range, each by name."""
        for name in ("carrier_frequency_hz", "bandwidth_hz", "sample_rate_hz", "prf_hz"):
            real(name, getattr(self, name), lower=0.0)
        real("noise_power_w", self.noise_power_w, lower=0.0)
        if self.band_extent_hz is not None:
            real("band_extent_hz", self.band_extent_hz, lower=0.0)
        for name in ("compensated_acceleration_mps2", "compensated_jerk_mps3", "band_centre_hz"):
            real(name, getattr(self, name))
        instance("keystone_applied", self.keystone_applied, bool | np.bool_, "True or False")
        integer("fold_factor", self.fold_factor, "any, in PRFs")
        correlation = self.noise_range_correlation
        if correlation is not None:
            instance("noise_range_correlation", correlation, tuple, "a tuple, or None")
            values = np.asarray(correlation, dtype=np.complex128)
            if not (values.size and values[0] == 1.0 and np.all(np.abs(values) <= 1.0)):
                msg = (
                    "noise_range_correlation must be finite, start at 1 and be no larger in size; "
                    f"got {correlation[:3]!r}."
                )
                raise ValueError(msg)


@dataclass(frozen=True)
class DataChip:
    """A crop ``(n_axis0, n_range[, n_rx])`` of a parent ``(n_axis0_parent, n_range_parent, ...)``.

    Axis 0 is slow time (``domain = "slow_time"``, every pulse) or shifted Doppler bins. Chip
    cell ``(i, j)`` is parent cell ``((i + axis0_offset) % parent_shape[0], j + range_offset)``,
    and its range and rate are the parent's bin values; on a slow-time chip
    ``rate_bin_centres_mps`` is the parent's whole Doppler axis.
    """

    data: NDArray[np.complex128]
    domain: Literal["slow_time", "doppler"]
    axis0_offset: int
    range_offset: int
    parent_shape: tuple[int, int]
    range_bin_centres_m: NDArray[np.float64]
    rate_bin_centres_mps: NDArray[np.float64]
    processing: ChipProcessing

    def parent_index(
        self, axis0_index: ArrayLike, column_index: ArrayLike
    ) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
        """Return the parent cells of chip cells: integers, exactly."""
        axis0 = (np.asarray(axis0_index, dtype=np.int64) + self.axis0_offset) % self.parent_shape[0]
        return axis0, np.asarray(column_index, dtype=np.int64) + self.range_offset

    def range_at_m(self, fractional_bin: ArrayLike) -> NDArray[np.float64]:
        """Return the bistatic range at fractional chip range indices, by the uniform spacing."""
        if not self.range_bin_centres_m.size >= 2:
            msg = f"chip must have 2 range bins or more, for the spacing; got {self.data.shape}."
            raise ValueError(msg)
        spacing_m = self.range_bin_centres_m[1] - self.range_bin_centres_m[0]
        result: NDArray[np.float64] = (
            self.range_bin_centres_m[0] + np.asarray(fractional_bin, dtype=np.float64) * spacing_m
        )
        return result


@dataclass(frozen=True)
class CramerRaoBounds:
    """Standard deviations the Cramér-Rao bound allows, bistatic; nan for a term not fitted."""

    snr_linear: float
    sigma_bistatic_range_m: float
    sigma_bistatic_range_rate_mps: float
    sigma_bistatic_range_acceleration_mps2: float
    sigma_bistatic_range_jerk_mps3: float


@dataclass(frozen=True)
class FineEstimate:
    """A chip's estimates in parent coordinates, the SNR measured on it, and the bound there.

    ``range_index`` is fractional on the chip; ``doppler_index`` fractional on the parent's
    shifted Doppler axis, folded, while the rate is unfolded by the fold factor. A phase
    method's rate and ``doppler_index`` are pulse 0's. A tone method fits constant rate, so its
    acceleration and jerk are nan.
    """

    method: FineMethod
    range_index: float
    doppler_index: float
    bistatic_range_m: float
    bistatic_range_rate_mps: float
    bistatic_range_acceleration_mps2: float
    bistatic_range_jerk_mps3: float
    snr_linear: float
    crb: CramerRaoBounds


def crop_slow_time(
    data_rfst: ArrayLike,
    centre_range_bin: int,
    *,
    range_bin_centres_m: ArrayLike,
    rate_bin_centres_mps: ArrayLike,
    processing: ChipProcessing,
    half_width_bins: int = 16,
) -> DataChip:
    """Crop every pulse of the range bins within ``half_width_bins`` of ``centre_range_bin``.

    A crop past either end of the range axis is clipped there; the chip is then shorter.
    """
    data, range_axis_m, rate_axis_mps = _parent(
        "data_rfst", data_rfst, range_bin_centres_m, rate_bin_centres_mps
    )
    first, stop = _clipped_range_bins(centre_range_bin, half_width_bins, data.shape[1])
    return DataChip(
        data[:, first:stop].copy(),
        "slow_time",
        0,
        first,
        (data.shape[0], data.shape[1]),
        range_axis_m[first:stop].copy(),
        rate_axis_mps.copy(),
        processing,
    )


def crop_range_doppler(
    data_rv: ArrayLike,
    centre_doppler_bin: int,
    centre_range_bin: int,
    *,
    range_bin_centres_m: ArrayLike,
    rate_bin_centres_mps: ArrayLike,
    processing: ChipProcessing,
    half_width_bins: int = 16,
) -> DataChip:
    """Crop a shifted range-Doppler map about a cell: range clipped, Doppler taken round the circle.

    A chip across the fold carries the parent's rates as they are, jump included.
    """
    data, range_axis_m, rate_axis_mps = _parent(
        "data_rv", data_rv, range_bin_centres_m, rate_bin_centres_mps
    )
    first, stop = _clipped_range_bins(centre_range_bin, half_width_bins, data.shape[1])
    centre_doppler = integer("centre_doppler_bin", centre_doppler_bin, "any, as Doppler wraps")
    n_doppler = data.shape[0]
    n_rows = min(2 * half_width_bins + 1, n_doppler)
    rows = (centre_doppler - half_width_bins + np.arange(n_rows)) % n_doppler
    return DataChip(
        data[rows, first:stop],
        "doppler",
        int(rows[0]),
        first,
        (n_doppler, data.shape[1]),
        range_axis_m[first:stop].copy(),
        rate_axis_mps[rows],
        processing,
    )


def _parent(
    name: str, data: ArrayLike, range_bin_centres_m: ArrayLike, rate_bin_centres_mps: ArrayLike
) -> tuple[NDArray[np.complex128], NDArray[np.float64], NDArray[np.float64]]:
    """Return a parent and its axes as arrays, each axis as long as the parent's."""
    data_arr = np.asarray(data, dtype=np.complex128)
    if not (data_arr.ndim in (2, 3) and data_arr.size >= 1):
        msg = f"{name} must be (n_axis0, n_range[, n_rx]), none 0; got shape {data_arr.shape}."
        raise ValueError(msg)
    range_axis_m = np.asarray(range_bin_centres_m, dtype=np.float64)
    rate_axis_mps = np.asarray(rate_bin_centres_mps, dtype=np.float64)
    for axis_name, axis, length in (
        ("range_bin_centres_m", range_axis_m, data_arr.shape[1]),
        ("rate_bin_centres_mps", rate_axis_mps, data_arr.shape[0]),
    ):
        if axis.shape != (length,):
            msg = (
                f"{axis_name} must be 1-D, a value a bin of {name}, ({length},); got {axis.shape}."
            )
            raise ValueError(msg)
    return data_arr, range_axis_m, rate_axis_mps


def _clipped_range_bins(
    centre_range_bin: object, half_width_bins: object, n_range: int
) -> tuple[int, int]:
    """Return a crop's ``[first, stop)`` range bins, clipped to ``[0, n_range)``."""
    half = count("half_width_bins", half_width_bins)
    accepted = f"in [0, {n_range})"
    centre = integer("centre_range_bin", centre_range_bin, accepted)
    if not 0 <= centre < n_range:
        msg = f"centre_range_bin must be an integer, {accepted}; got {centre_range_bin!r}."
        raise ValueError(msg)
    return max(0, centre - half), min(n_range, centre + half + 1)


# Two passes: the second reads slow time at the estimated delay, not the start column; a third
# moved neither error in noisy trials.
_N_ALTERNATIONS = 2


def estimate_fine(
    chip: DataChip,
    *,
    method: FineMethod = "aboutanios_mulgrew",
    polynomial_order: int = 2,
) -> FineEstimate:
    r"""Estimate a slow-time chip's range, rate and, by a phase method, acceleration and jerk.

    Range and slow time are each read by :func:`estimate_tone` where the other is undone, twice
    in turn; ``"haf"``, ``"cpf"`` and ``"grft"`` then fit ``polynomial_order`` 2 (acceleration)
    or 3 (jerk) to slow time. The model needs the walk taken out: with it left in, the range
    reads near the burst's mean only while the walk stays under about a bin; past that, range and
    rate land many bounds out.
    """
    if method not in FINE_METHODS:
        msg = f"method must be one of FINE_METHODS, {FINE_METHODS}; got {method!r}."
        raise ValueError(msg)
    # Checked for a tone method too, which fits constant rate whatever the order.
    if integer("polynomial_order", polynomial_order, "2 or 3") not in (2, 3):
        msg = f"polynomial_order must be an integer, 2 or 3; got {polynomial_order!r}."
        raise ValueError(msg)
    if not (chip.domain == "slow_time" and chip.data.ndim == 2):
        msg = f"chip must be a one-channel slow-time chip; got {chip.domain}, {chip.data.shape}."
        raise ValueError(msg)
    finite = np.isfinite(chip.data)
    if not np.all(finite | np.isnan(chip.data)):
        bad = chip.data[~(finite | np.isnan(chip.data))][0].item()
        msg = f"chip must hold finite samples, or NaN where missing; got {bad!r}."
        raise ValueError(msg)
    n_pulses, n_range = chip.data.shape
    if not n_range >= 2:
        msg = f"chip must have 2 range bins or more, for the spacing; got {chip.data.shape}."
        raise ValueError(msg)
    # A tone needs 3 samples.
    min_pulses = 3 if method in _TONE_METHODS else _FEWEST_PULSES[method][polynomial_order - 2]
    if not n_pulses >= min_pulses:
        msg = f"chip must have {min_pulses} pulses or more for {method!r}; got {chip.data.shape}."
        raise ValueError(msg)
    band = _into_band(chip)
    if not np.all(finite):
        # A missing sample leaves every estimate missing: nothing fills it in.
        nan = float("nan")
        missing = CramerRaoBounds(nan, nan, nan, nan, nan)
        return FineEstimate(method, nan, nan, nan, nan, nan, nan, nan, missing)
    # A phase method reads its tones by Aboutanios-Mulgrew, the interpolator that reaches the
    # bound, and fits its polynomial once, after the loop.
    tone_method: FineMethod = method if method in _TONE_METHODS else "aboutanios_mulgrew"
    # Start at the column of the brightest cell of the chip's own map, where every pulse adds in
    # phase, so noise rarely moves it.
    chip_map = np.fft.fft(chip.data, axis=0)
    _, start_column = np.unravel_index(int(np.argmax(np.abs(chip_map))), chip_map.shape)
    delay_bins = float(start_column)
    for _ in range(_N_ALTERNATIONS):
        slow_time = _focus_range(band, delay_bins)
        # A tone is constant rate: c_1 alone.
        coefficients_rad = np.array([_tone_rad(slow_time, tone_method), 0.0, 0.0])
        delay_bins = _estimate_delay(band, coefficients_rad, tone_method, delay_bins)
    slow_time = _focus_range(band, delay_bins)
    if method not in _TONE_METHODS:
        coefficients_rad = _fit_polynomial_phase(slow_time, method, polynomial_order)
        delay_bins = _estimate_delay(band, coefficients_rad, tone_method, delay_bins)
        slow_time = _focus_range(band, delay_bins)
    focused_sum = np.exp(-1j * _phase_rad(coefficients_rad, n_pulses)) @ slow_time
    # Less the noise's own 1; floored, as cramer_rao_bounds refuses an SNR that is not positive.
    correlation = chip.processing.noise_range_correlation
    gain = _noise_gain(band, delay_bins, n_range, correlation)
    focused_noise_w = n_pulses * chip.processing.noise_power_w * gain
    snr_linear = max(float(np.abs(focused_sum) ** 2 / focused_noise_w) - 1.0, 1e-12)
    return _in_parent_coordinates(
        chip, method, delay_bins, coefficients_rad, snr_linear, polynomial_order
    )


@dataclass(frozen=True)
class _BandSpectrum:
    """A chip's range spectrum in the echo's band, ``(n_pulses, n_band_bins)``, by frequency."""

    spectrum: NDArray[np.complex128]
    frequency_hz: NDArray[np.float64]
    n_range_fft: int
    sample_rate_hz: float


def _into_band(chip: DataChip) -> _BandSpectrum:
    """Return the chip's range spectrum, padded to at least four times its bins, in band."""
    processing = chip.processing
    n_range_fft = next_power_of_two(4 * chip.data.shape[1])
    frequency_hz = np.fft.fftfreq(n_range_fft, 1.0 / processing.sample_rate_hz)
    centre_hz = processing.band_centre_hz
    if centre_hz != 0.0:
        # Each bin at its alias in (centre - f_s/2, centre + f_s/2], so that a band off zero is
        # unbroken: read as centred, an FMCW profile's delay ramp would wrap inside it.
        top_hz = centre_hz + processing.sample_rate_hz / 2.0
        frequency_hz = top_hz - np.mod(top_hz - frequency_hz, processing.sample_rate_hz)
    extent_hz = processing.band_extent_hz
    width_hz = processing.bandwidth_hz if extent_hz is None else extent_hz
    # In frequency order, so that the delay's phase ramp is one tone across the band.
    by_frequency = np.argsort(frequency_hz)
    in_band = np.abs(frequency_hz[by_frequency] - centre_hz) <= width_hz / 2.0
    band_bins = by_frequency[in_band]
    if not band_bins.size >= 3:
        name = "bandwidth_hz" if extent_hz is None else "band_extent_hz"
        if centre_hz != 0.0:
            # A centre off zero moves the band against the bins: it shares the fault.
            name += " and band_centre_hz"
        spacing_hz = processing.sample_rate_hz / n_range_fft
        msg = (
            f"{name} must hold 3 or more of the chip's range-FFT bins, {spacing_hz:g} Hz apart; "
            f"got {width_hz:g} Hz about {centre_hz:g} Hz, holding {band_bins.size}."
        )
        raise ValueError(msg)
    spectrum = np.fft.fft(chip.data, n=n_range_fft, axis=1)
    return _BandSpectrum(
        spectrum[:, band_bins], frequency_hz[band_bins], n_range_fft, processing.sample_rate_hz
    )


def _focus_range(band: _BandSpectrum, delay_bins: float) -> NDArray[np.complex128]:
    r"""Return slow time at the delay, :math:`z_m = \frac1M\sum_f S(f, m)\,e^{+j2\pi f d/f_s}`."""
    ramp = np.exp(2j * np.pi * band.frequency_hz * delay_bins / band.sample_rate_hz)
    slow_time: NDArray[np.complex128] = band.spectrum @ ramp / band.n_range_fft
    return slow_time


def _noise_gain(
    band: _BandSpectrum,
    delay_bins: float,
    n_range: int,
    correlation: tuple[complex, ...] | None,
) -> float:
    r"""Return the noise in focused slow time over :math:`P_n`, :math:`w^T C\,w^*`.

    :func:`_focus_range` weighs cell n by :math:`w_n = \frac1M\sum_f e^{+j2\pi f(d - n)/f_s}`;
    :math:`C_{nk}` is ``correlation`` at lag n - k, conjugated for a negative lag. With no
    correlation the band is flat and holds all the noise: 1.
    """
    if correlation is None:
        return 1.0
    cells = np.arange(n_range)
    turns = np.outer(delay_bins - cells, band.frequency_hz) / band.sample_rate_hz
    weights = np.exp(2j * np.pi * turns).sum(axis=1) / band.n_range_fft
    lags = np.zeros(n_range, dtype=np.complex128)
    lags[: min(len(correlation), n_range)] = correlation[:n_range]
    lag = cells[:, None] - cells[None, :]
    covariance = np.where(lag >= 0, lags[np.abs(lag)], np.conj(lags[np.abs(lag)]))
    return float(np.real(weights @ covariance @ np.conj(weights)))


def estimate_tone(
    samples: ArrayLike,
    *,
    method: FineMethod = "aboutanios_mulgrew",
    n_iterations: int = 2,
) -> float:
    r"""Return a complex tone's frequency in bins of its :math:`N`-point DFT, in ``[0, N)``.

    A coarse peak bin :math:`k`, the first of equal maxima, then a fine offset :math:`\delta`
    from it (Rife and Boorstyn [1]_): ``"aboutanios_mulgrew"``, ``n_iterations`` of its update
    from the DTFT half a bin either side [5]_; ``"parabolic"``, the vertex through :math:`|X|`;
    ``"quinn"``, Quinn's first estimator from :math:`\mathrm{Re}(X_{k\pm1}/X_k)` [2]_;
    ``"jacobsen"``, :math:`\mathrm{Re}[(X_{k-1} - X_{k+1})/(2X_k - X_{k-1} - X_{k+1})]` [3]_; or
    ``"candan"``, that times :math:`\tan(\pi/N)/(\pi/N)` [4]_. All assume a rectangular window.
    On a noiseless tone none is exact: Aboutanios-Mulgrew's bias is the least and falls fastest
    with :math:`N`; the parabola's reaches 0.23 of a bin. ``samples`` is one tone of at least
    three samples, a peak and two neighbours; a NaN sample, a missing one, returns NaN.

    Examples
    --------
    >>> tone = np.exp(2j * np.pi * 10.3 * np.arange(64) / 64)
    >>> round(estimate_tone(tone), 6)
    10.3
    """
    if method not in _TONE_METHODS:
        msg = f"method must be one of {_TONE_METHODS}; got {method!r}."
        raise ValueError(msg)
    count("n_iterations", n_iterations)
    samples_arr = np.asarray(samples, dtype=np.complex128)
    if not (samples_arr.ndim == 1 and samples_arr.size >= 3):
        msg = f"samples must be one tone, 1-D, of 3 samples or more; got shape {samples_arr.shape}."
        raise ValueError(msg)
    finite_or_missing = np.isfinite(samples_arr) | np.isnan(samples_arr)
    if not np.all(finite_or_missing):
        bad = samples_arr[~finite_or_missing][0].item()
        msg = f"every entry of samples must be finite, or NaN where missing; got {bad!r}."
        raise ValueError(msg)
    n_samples = samples_arr.size
    spectrum = np.fft.fft(samples_arr)
    k = int(np.argmax(np.abs(spectrum)))
    before, peak, after = spectrum[(k - 1) % n_samples], spectrum[k], spectrum[(k + 1) % n_samples]
    if method == "aboutanios_mulgrew":
        estimate_bins = aboutanios_mulgrew(samples_arr, float(k), n_iterations)
    elif method == "parabolic":
        low, middle, high = np.abs(before), np.abs(peak), np.abs(after)
        estimate_bins = k + 0.5 * (low - high) / (low - 2.0 * middle + high)
    elif method == "quinn":
        ratio_before, ratio_after = np.real(before / peak), np.real(after / peak)
        offset_before = ratio_before / (1.0 - ratio_before)
        offset_after = -ratio_after / (1.0 - ratio_after)
        both_positive = offset_before > 0.0 and offset_after > 0.0
        estimate_bins = k + (offset_after if both_positive else offset_before)
    else:
        offset = np.real((before - after) / (2.0 * peak - before - after))
        if method == "candan":
            offset *= np.tan(np.pi / n_samples) / (np.pi / n_samples)
        estimate_bins = k + offset
    # Half-open: % N would round a tone just below bin 0 up to N itself.
    return float(fold(estimate_bins, n_samples, lower=0))


def _tone_rad(samples: NDArray[np.complex128], method: FineMethod = "aboutanios_mulgrew") -> float:
    """Return a tone's frequency in rad per sample, in ``[-pi, pi)``, by :func:`estimate_tone`."""
    return 2.0 * np.pi * signed_cycles(estimate_tone(samples, method=method) / samples.size)


def _estimate_delay(
    band: _BandSpectrum,
    coefficients_rad: NDArray[np.float64],
    tone_method: FineMethod,
    last_delay_bins: float,
) -> float:
    """Return the delay, chip bins, of the range tone: the pulses summed with the phase undone."""
    phase_rad = _phase_rad(coefficients_rad, band.spectrum.shape[0])
    range_tone = np.exp(-1j * phase_rad) @ band.spectrum
    # Its phase turns -d/M cycles a bin, so d = -kM/K; k is known modulo K, so d modulo M: take
    # the one nearest the last estimate.
    n_range_fft = band.n_range_fft
    delay_bins = -estimate_tone(range_tone, method=tone_method) * n_range_fft / range_tone.size
    return float(delay_bins + n_range_fft * np.round((last_delay_bins - delay_bins) / n_range_fft))


def _phase_rad(coefficients_rad: NDArray[np.float64], n_pulses: int) -> NDArray[np.float64]:
    r"""Return slow time's phase less :math:`\phi_0`, :math:`c_1 m + c_2 m^2 + c_3 m^3`, rad.

    :math:`c_p` is in rad per pulse to the power :math:`p`. The phase methods write this sum term
    by term instead: Horner's form here differs in the last bits, and would move their output.
    """
    pulse_indices = np.arange(n_pulses, dtype=np.float64)
    phase_rad: NDArray[np.float64] = np.polyval([*coefficients_rad[::-1], 0.0], pulse_indices)
    return phase_rad


def _fit_polynomial_phase(
    slow_time: NDArray[np.complex128], method: FineMethod, polynomial_order: int
) -> NDArray[np.float64]:
    r"""Return :math:`(c_1, c_2, c_3)` by a phase method; ``"grft"`` starts from the CPF's fit."""
    if method == "haf":
        quadratic, cubic = _haf(slow_time, polynomial_order)
    else:
        quadratic, cubic = _cpf(slow_time, polynomial_order)
    coefficients_rad = np.array([0.0, quadratic, cubic])
    pulse_indices = np.arange(slow_time.size, dtype=np.float64)
    residual = slow_time * np.exp(-1j * (quadratic * pulse_indices**2 + cubic * pulse_indices**3))
    coefficients_rad[0] = _tone_rad(residual)
    if method == "grft":
        coefficients_rad = _maximum_likelihood(slow_time, coefficients_rad, polynomial_order)
    return coefficients_rad


def _haf(slow_time: NDArray[np.complex128], polynomial_order: int) -> tuple[float, float]:
    r"""Return :math:`(c_2, c_3)` by the high-order ambiguity function, top order first.

    The order-3 product :math:`z_{m+2\ell} z^*_{m+\ell}{}^2 z_m` is a tone at
    :math:`6 c_3 \ell^2`; once :math:`c_3 m^3` is taken out, :math:`z_{m+\ell} z^*_m` is one at
    :math:`2 c_2 \ell`, with lags :math:`\ell = N/3` and :math:`N/2` (Peleg and Porat [6]_).
    """
    n_pulses = slow_time.size
    pulse_indices = np.arange(n_pulses, dtype=np.float64)
    cubic = 0.0
    if polynomial_order == 3:
        lag = n_pulses // 3
        product = (
            slow_time[2 * lag :]
            * np.conj(slow_time[lag : n_pulses - lag]) ** 2
            * slow_time[: n_pulses - 2 * lag]
        )
        cubic = _tone_rad(product) / (6.0 * lag**2)
    without_cubic = slow_time * np.exp(-1j * cubic * pulse_indices**3)
    lag = n_pulses // 2
    quadratic = _tone_rad(without_cubic[lag:] * np.conj(without_cubic[: n_pulses - lag])) / (
        2.0 * lag
    )
    return quadratic, cubic


def _cpf(slow_time: NDArray[np.complex128], polynomial_order: int) -> tuple[float, float]:
    r"""Return :math:`(c_2, c_3)` from the cubic phase function's peaks.

    :math:`\mathrm{CP}(n, \Omega)` peaks at the phase's second derivative,
    :math:`\Omega = 2c_2 + 6c_3 n` (O'Shea [8]_): read at the centre, and for the cubic also a
    quarter of the burst either side.
    """
    n_pulses = slow_time.size
    centre = n_pulses // 2
    if polynomial_order == 2:
        return _cpf_peak(slow_time, centre) / 2.0, 0.0
    slice_offset = n_pulses // 4
    early = _cpf_peak(slow_time, centre - slice_offset)
    late = _cpf_peak(slow_time, centre + slice_offset)
    cubic = (late - early) / (6.0 * 2 * slice_offset)
    return (_cpf_peak(slow_time, centre) - 6.0 * cubic * centre) / 2.0, cubic


def _cpf_peak(slow_time: NDArray[np.complex128], centre: int) -> float:
    r"""Return :math:`\arg\max_\Omega |\mathrm{CP}(n, \Omega)|`: an FFT, then a line search.

    :math:`\mathrm{CP}(n, \Omega) = \sum_m z_{n+m} z_{n-m} e^{-j\Omega m^2}`, :math:`n` the
    centre. As :math:`m^2` is an integer, on the grid :math:`\Omega = 2\pi q/L` the CPF is the
    :math:`L`-point DFT of the products placed at :math:`m^2`. Only :math:`|\Omega| \le 4\pi/N`,
    a Doppler sweeping at most two PRFs over the burst, is searched, so that a noise peak beyond
    it cannot win. It is a prior, not an aliasing limit: :math:`\Omega` is identifiable modulo
    :math:`2\pi`.
    """
    n_pulses = slow_time.size
    max_lag = min(centre, n_pulses - 1 - centre)
    lags = np.arange(max_lag + 1)
    products = slow_time[centre + lags] * slow_time[centre - lags]
    # At least twice the largest m^2: a grid step is then under a third of the peak's main lobe,
    # so the true peak lies within a step of the grid's.
    n_grid = next_power_of_two(2 * max_lag**2 + 1)
    products_at_lag_squared = np.zeros(n_grid, dtype=np.complex128)
    products_at_lag_squared[lags**2] = products
    cpf_magnitude = np.abs(np.fft.fft(products_at_lag_squared))
    within_prior = np.abs(np.fft.fftfreq(n_grid)) <= 2.0 / n_pulses
    peak_bin = int(np.argmax(np.where(within_prior, cpf_magnitude, -1.0)))
    grid_step = 2.0 * np.pi / n_grid
    start = 2.0 * np.pi * signed_cycles(peak_bin / n_grid)

    def negative_magnitude(omega: float) -> float:
        return -float(np.abs(products @ np.exp(-1j * omega * lags**2)))

    search = minimize_scalar(
        negative_magnitude,
        bounds=(start - grid_step, start + grid_step),
        method="bounded",
        options={"xatol": grid_step * 1e-9},
    )
    return float(search.x)


def _maximum_likelihood(
    slow_time: NDArray[np.complex128], start: NDArray[np.float64], polynomial_order: int
) -> NDArray[np.float64]:
    r"""Return the :math:`(c_1, c_2, c_3)` of greatest likelihood, by Nelder-Mead from ``start``.

    The likelihood over the phase, range held at the focused delay, is
    :math:`|\sum_m z_m e^{-j(c_1 m + c_2 m^2 + c_3 m^3)}|`: phase-only maximum likelihood (Peleg
    and Porat [6]_), Xu et al.'s generalised Fourier transform [9]_, not their generalised
    Radon-Fourier transform, which searches range too. The search runs in :math:`c_p N^p`, the
    phase each term adds over the burst.
    """
    n_pulses = slow_time.size
    pulse_indices = np.arange(n_pulses, dtype=np.float64)
    phase_scale = float(n_pulses) ** np.arange(1, polynomial_order + 1)

    def negative_power(burst_phase_rad: NDArray[np.float64]) -> float:
        candidate_rad = burst_phase_rad / phase_scale
        phase_rad = sum(
            candidate_rad[p] * pulse_indices ** (p + 1) for p in range(polynomial_order)
        )
        return -float(np.abs(slow_time @ np.exp(-1j * phase_rad)) ** 2) / n_pulses**2

    initial = start[:polynomial_order] * phase_scale
    simplex = initial + np.vstack([np.zeros(polynomial_order), 0.05 * np.eye(polynomial_order)])
    search = minimize(
        negative_power,
        initial,
        method="Nelder-Mead",
        options={"initial_simplex": simplex, "xatol": 1e-9, "fatol": 1e-15, "maxiter": 4000},
    )
    coefficients_rad = np.zeros(3)
    coefficients_rad[:polynomial_order] = search.x / phase_scale
    return coefficients_rad


def _in_parent_coordinates(
    chip: DataChip,
    method: FineMethod,
    delay_bins: float,
    coefficients_rad: NDArray[np.float64],
    snr_linear: float,
    polynomial_order: int,
) -> FineEstimate:
    r"""Return the chip's delay and phase coefficients as the parent's estimates, with the bound.

    Matched term by term to :math:`c_1 m + c_2 m^2 + c_3 m^3`, the phase
    :math:`2\pi(f_d t + \dot f_d t^2/2 + \ddot f_d t^3/6)`, :math:`t = m T_{\mathrm{PRI}}`, gives
    the Doppler, folded, so the fold factor's :math:`\kappa` PRFs are added, and its two
    derivatives; each becomes a rate, acceleration or jerk by the Doppler's inverse, which holds
    the sign, plus what the migration correction removed.
    """
    processing = chip.processing
    wavelength_m = SPEED_OF_LIGHT_MPS / processing.carrier_frequency_hz
    pri_s = 1.0 / processing.prf_hz
    n_pulses = chip.data.shape[0]
    linear, quadratic, cubic = coefficients_rad
    doppler_cycles = linear / (2.0 * np.pi)
    doppler_hz = (doppler_cycles + processing.fold_factor) * processing.prf_hz
    doppler_rate_hzps = quadratic / (np.pi * pri_s**2)
    doppler_jerk_hzps2 = 3.0 * cubic / (np.pi * pri_s**3)
    acceleration_mps2 = processing.compensated_acceleration_mps2 + (
        bistatic_range_rate_from_doppler_mps(doppler_rate_hzps, wavelength_m)
    )
    jerk_mps3 = processing.compensated_jerk_mps3 + (
        bistatic_range_rate_from_doppler_mps(doppler_jerk_hzps2, wavelength_m)
    )
    fitted_order = 1 if method in _TONE_METHODS else polynomial_order
    crb = cramer_rao_bounds(
        snr_linear,
        n_pulses=n_pulses,
        carrier_frequency_hz=processing.carrier_frequency_hz,
        bandwidth_hz=processing.bandwidth_hz,
        prf_hz=processing.prf_hz,
        polynomial_order=fitted_order,
    )
    # On the shifted axis zero Doppler is bin N // 2.
    doppler_index = (doppler_cycles * n_pulses + n_pulses // 2) % n_pulses
    return FineEstimate(
        method,
        delay_bins,
        float(doppler_index),
        float(chip.range_at_m(delay_bins)),
        float(bistatic_range_rate_from_doppler_mps(doppler_hz, wavelength_m)),
        float(acceleration_mps2) if fitted_order >= 2 else float("nan"),
        float(jerk_mps3) if fitted_order == 3 else float("nan"),
        snr_linear,
        crb,
    )


def cramer_rao_bounds(
    snr_linear: float,
    *,
    n_pulses: int,
    carrier_frequency_hz: float,
    bandwidth_hz: float,
    prf_hz: float,
    polynomial_order: int = 1,
) -> CramerRaoBounds:
    r"""Return the bound on bistatic range, rate, and to ``polynomial_order`` 2 or 3 more.

    The echo in the range spectrum is :math:`A e^{-j 2\pi (f_c + f) R_b(t)/c}`, flat over the
    band, :math:`R_b(t) = R_0 + \dot R_b t + \ddot R_b t^2/2 + \dddot R_b t^3/6` from pulse 0,
    in complex white noise; amplitude and phase are unknown. With :math:`\partial\mu/\partial
    \theta_i = j h_i \mu` the Fisher information is :math:`2\rho\,\overline{h_i h_j}`, the bar a
    mean over pulses and the band (Kay [10]_ ch. 15; Peleg and Porat [7]_), :math:`\rho` the
    integrated SNR. Without acceleration the rate's bound is near the tone's,
    :math:`\mathrm{var}(\hat\omega) \ge 6/(\rho (N^2 - 1))` (Rife and Boorstyn [1]_), and the
    range's near the delay bound: the band's spread couples range to the motion terms.
    """
    if integer("polynomial_order", polynomial_order, "1, 2 or 3") not in (1, 2, 3):
        msg = f"polynomial_order must be an integer, 1, 2 or 3; got {polynomial_order!r}."
        raise ValueError(msg)
    # A polynomial of that order in time needs a pulse more than the order.
    count("n_pulses", n_pulses, minimum=polynomial_order + 1)
    for name, value in (
        ("snr_linear", snr_linear),
        ("carrier_frequency_hz", carrier_frequency_hz),
        ("bandwidth_hz", bandwidth_hz),
        ("prf_hz", prf_hz),
    ):
        real(name, value, lower=0.0)
    time_s = np.arange(n_pulses, dtype=np.float64) / prf_hz
    # Each motion term's time factor t^p / p!: R_0's, then the rate's, acceleration's and jerk's.
    factors = np.stack([time_s**p / math.factorial(p) for p in range(polynomial_order + 1)])
    carrier_wavenumber_radpm = float(wavenumber_radpm(carrier_frequency_hz))
    # The wavenumber's variance over a flat band: (2 pi / c)^2 B^2 / 12.
    band_spread = (2.0 * np.pi / SPEED_OF_LIGHT_MPS) ** 2 * bandwidth_hz**2 / 12.0
    # The phase, R_0 and the motion terms; the amplitude decouples.
    n_parameters = polynomial_order + 2
    fisher = np.empty((n_parameters, n_parameters))
    fisher[0, 0] = 1.0
    fisher[0, 1:] = fisher[1:, 0] = -carrier_wavenumber_radpm * factors.mean(axis=1)
    fisher[1:, 1:] = (carrier_wavenumber_radpm**2 + band_spread) * (factors @ factors.T) / n_pulses
    fisher *= 2.0 * snr_linear
    # Inverted with a unit diagonal: its terms span many orders of magnitude.
    scale = 1.0 / np.sqrt(np.diag(fisher))
    covariance = scale[:, None] * np.linalg.inv(scale[:, None] * fisher * scale) * scale
    standard_deviations = np.full(4, np.nan)
    standard_deviations[: polynomial_order + 1] = np.sqrt(np.diag(covariance)[1:])
    return CramerRaoBounds(float(snr_linear), *(float(s) for s in standard_deviations))
