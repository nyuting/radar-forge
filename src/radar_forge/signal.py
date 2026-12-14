r"""Baseband signals: the transmitted waveform, and propagation paths to complex IQ.

The beat relation, the chirp and its ambiguity, three generators (a deramped FMCW cube, a pulsed
cube and its range gate, a noise radar's stream with its code and amplifier) and receiver noise.
Each generator holds every route's delay through a pulse, warning when that smears a peak
(stop-and-hop), sums the paths, and adds noise last. The two cubes share ``_chirp_cube``, which
sums a chunk of paths at a time and takes receive channels; a pulsed echo that runs past its row
ends in the next. The stream sums one path at a time, on one channel. The guide page is
``docs/user-guide/03-waveforms-and-signals.md``.

References
----------
.. [1] M. A. Richards, *Fundamentals of Radar Signal Processing*, 2nd ed., McGraw-Hill, 2014.
.. [2] G. L. Charvat, *Small and Short-Range Radar Systems*, CRC Press, 2014.
.. [3] K. Kulpa, *Signal Processing in Noise Waveform Radar*, Artech House, 2013.
.. [4] L. Anttila, D. Korpi, V. Syrjälä and M. Valkama, "Cancellation of power amplifier
       induced nonlinear self-interference in full-duplex transceivers," *Proc. Asilomar
       Conf. Signals, Systems and Computers*, pp. 1193-1198, 2013 (arXiv:1401.3129).
.. [5] C. Rapp, "Effects of HPA-nonlinearity on a 4-DPSK/OFDM-signal for a digital sound
       broadcasting system," *Proc. 2nd European Conf. on Satellite Communications*
       (ESA SP-332), pp. 179-184, 1991.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable
from dataclasses import dataclass, fields
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.signal import fftconvolve

from radar_forge._validation import count, generator, instance, real, reals
from radar_forge.constants import SPEED_OF_LIGHT_MPS
from radar_forge.propagation import (
    PropagationPaths,
    bistatic_range_rate_from_doppler_mps,
    propagation_delay_s,
    propagation_phase_rad,
)
from radar_forge.radar import Radar, Transmitter, sweep_rate_hzps

__all__ = [
    "RangeGate",
    "ambiguity_function",
    "beat_frequency_hz",
    "bistatic_range_from_beat_frequency_m",
    "cubic_amplifier",
    "fmcw_deramp_baseband",
    "lfm_chirp",
    "noise_waveform",
    "pulsed_baseband",
    "range_gate_first_sample",
    "rapp_amplifier",
    "stream_baseband",
    "thermal_noise",
]


def beat_frequency_hz(
    bistatic_range_m: ArrayLike, bandwidth_hz: ArrayLike, chirp_duration_s: ArrayLike
) -> NDArray[np.float64]:
    r"""Return the deramped beat :math:`\alpha R_b / c`, Hz: no factor of 2 (Charvat [2] ch. 3)."""
    result: NDArray[np.float64] = (
        sweep_rate_hzps(bandwidth_hz, chirp_duration_s)
        * reals("bistatic_range_m", bistatic_range_m)
        / SPEED_OF_LIGHT_MPS
    )
    return result


def bistatic_range_from_beat_frequency_m(
    beat_hz: ArrayLike, bandwidth_hz: ArrayLike, chirp_duration_s: ArrayLike
) -> NDArray[np.float64]:
    r"""Return the bistatic range :math:`c f_b/\alpha` behind a beat, m; halve for monostatic.

    A beat is a reading: NaN, an absent one, gives NaN.
    """
    result: NDArray[np.float64] = (
        SPEED_OF_LIGHT_MPS
        * reals("beat_hz", beat_hz, nan_allowed=True)
        / sweep_rate_hzps(bandwidth_hz, chirp_duration_s)
    )
    return result


def lfm_chirp(
    bandwidth_hz: float,
    chirp_duration_s: float,
    sample_rate_hz: float,
    *,
    start_frequency_hz: float | None = None,
    amplitude_linear: float = 1.0,
    sweep_direction: Literal["up", "down"] = "up",
) -> NDArray[np.complex128]:
    r"""Return one linear-FM chirp on the half-open :math:`[0, T)` (Richards [1] ch. 4).

    By default it is centred on zero, starting at :math:`-B/2` up or :math:`+B/2` down.
    """
    bandwidth_hz = real("bandwidth_hz", bandwidth_hz, lower=0.0)
    chirp_duration_s = real("chirp_duration_s", chirp_duration_s, lower=0.0)
    sample_rate_hz = real("sample_rate_hz", sample_rate_hz, lower=0.0)
    if sample_rate_hz < bandwidth_hz:
        msg = f"sample_rate_hz {sample_rate_hz:g} < bandwidth_hz {bandwidth_hz:g}: would alias."
        raise ValueError(msg)
    if start_frequency_hz is not None:
        start_frequency_hz = real("start_frequency_hz", start_frequency_hz)
    amplitude_linear = real("amplitude_linear", amplitude_linear)
    if sweep_direction not in ("up", "down"):
        msg = f"sweep_direction must be 'up' or 'down'; got {sweep_direction!r}."
        raise ValueError(msg)
    n_chirp_samples = round(chirp_duration_s * sample_rate_hz)
    if n_chirp_samples < 1:
        msg = f"chirp_duration_s {chirp_duration_s:g} is too short for one sample."
        raise ValueError(msg)

    sweep_rate = float(sweep_rate_hzps(bandwidth_hz, chirp_duration_s))
    if sweep_direction == "down":
        sweep_rate = -sweep_rate
    if start_frequency_hz is None:
        start_frequency_hz = -sweep_rate * chirp_duration_s / 2.0
    time_s = np.arange(n_chirp_samples, dtype=np.float64) / sample_rate_hz
    phase_rad = 2.0 * np.pi * (start_frequency_hz * time_s + 0.5 * sweep_rate * time_s**2)
    carrier: NDArray[np.complex128] = np.exp(1j * phase_rad)
    result: NDArray[np.complex128] = amplitude_linear * carrier
    return result


def ambiguity_function(
    waveform: ArrayLike,
    sample_rate_hz: float,
    *,
    prf_hz: float | None = None,
    delays_s: ArrayLike | None = None,
    dopplers_hz: ArrayLike | None = None,
    reference: ArrayLike | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    r"""Return :math:`|\chi(\tau, f_D)|`, normalised by :math:`\sqrt{E_s E_r}`, with its axes.

    The matched filter's response at delay :math:`\tau` to an echo shifted by :math:`f_D`: 1 at
    the origin of an auto-ambiguity and nowhere larger.
    The ``(n_dopplers, n_delays)`` magnitude, as MATLAB's ``ambgfun`` (Richards [1] ch. 4). A
    later echo has positive delay, so an up-chirp's ridge runs along :math:`f_D = -\alpha\tau`.
    Delays are rounded to whole samples (default: every overlap); Doppler defaults to
    :math:`[-f_s/2, f_s/2)`, or one ``prf_hz``, every half inverse duration. A ``reference``
    gives a cross-ambiguity.

    Examples
    --------
    >>> magnitude, delays_s, dopplers_hz = ambiguity_function(np.ones(8), 1.0, dopplers_hz=[0.0])
    >>> magnitude.shape, float(magnitude[0, delays_s == 0.0][0])
    ((1, 15), 1.0)
    """
    samples = np.asarray(waveform, dtype=np.complex128)
    matched = samples if reference is None else np.asarray(reference, dtype=np.complex128)
    if samples.ndim != 1 or matched.ndim != 1 or samples.size == 0 or matched.size == 0:
        msg = "waveform and reference must be non-empty vectors, shape (n_samples,)."
        raise ValueError(msg)
    if not (np.isfinite(sample_rate_hz) and sample_rate_hz > 0.0):
        msg = f"sample_rate_hz must be finite and strictly positive; got {sample_rate_hz!r}."
        raise ValueError(msg)
    if prf_hz is not None and dopplers_hz is not None:
        msg = "give prf_hz or dopplers_hz, not both: prf_hz only sets the default Doppler grid."
        raise ValueError(msg)
    if prf_hz is not None and not (np.isfinite(prf_hz) and prf_hz > 0.0):
        msg = f"prf_hz must be strictly positive and finite; got {prf_hz!r}."
        raise ValueError(msg)
    energy = np.sqrt(np.sum(np.abs(samples) ** 2) * np.sum(np.abs(matched) ** 2))
    if not (np.isfinite(energy) and energy > 0.0):
        msg = (
            "waveform and reference must be finite and carry energy: the response is "
            "normalised by it."
        )
        raise ValueError(msg)

    if dopplers_hz is None:
        doppler_period_hz = sample_rate_hz if prf_hz is None else prf_hz
        n_dopplers = max(1, int(np.ceil(2.0 * doppler_period_hz * samples.size / sample_rate_hz)))
        dopplers_hz = (np.arange(n_dopplers) - n_dopplers // 2) * (doppler_period_hz / n_dopplers)
    doppler_axis_hz = np.atleast_1d(np.asarray(dopplers_hz, dtype=np.float64))
    if not np.all(np.isfinite(doppler_axis_hz)):
        msg = "dopplers_hz must be finite."
        raise ValueError(msg)
    # Column k of the full correlation is the lag k - (n_reference - 1).
    first_lag = 1 - matched.size
    if delays_s is None:
        delay_samples = np.arange(first_lag, samples.size, dtype=np.float64)
    else:
        delay_axis_s = np.atleast_1d(np.asarray(delays_s, dtype=np.float64))
        if not np.all(np.isfinite(delay_axis_s)):
            msg = "delays_s must be finite."
            raise ValueError(msg)
        delay_samples = np.rint(delay_axis_s * sample_rate_hz)
    # Every lag past the overlap is zero, so clipping to one past each end loses nothing and
    # keeps a delay of 1e30 s from wrapping round the integer cast.
    lags = np.clip(delay_samples, first_lag - 1, samples.size).astype(np.int64)

    sample_index = np.arange(samples.size)
    shifted = samples * np.exp(
        2j * np.pi * doppler_axis_hz[:, None] * sample_index / sample_rate_hz
    )
    correlation = fftconvolve(shifted, np.conj(matched[::-1])[None, :], mode="full", axes=-1)
    column = lags - first_lag
    inside = (column >= 0) & (column < correlation.shape[-1])
    magnitude = np.where(
        inside, np.abs(correlation[:, np.clip(column, 0, correlation.shape[-1] - 1)]) / energy, 0.0
    )
    return magnitude, delay_samples / sample_rate_hz, doppler_axis_hz


def fmcw_deramp_baseband(
    paths: PropagationPaths,
    radar: Radar,
    n_pulses: int,
    *,
    rng: np.random.Generator | None,
    max_bytes: int = 256 * 2**20,
    rx_response_linear: ArrayLike | None = None,
) -> NDArray[np.complex128]:
    r"""Synthesise a deramped FMCW cube, ``(n_pulses, n_samples_per_pri)``; noiseless if rng=None.

    The sweep runs **down**, from f_c + B/2. Paths are summed a chunk at a time, about
    ``max_bytes`` of echoes a chunk, one path at least: it bounds memory, and the cube is the
    same bit for bit however it is chunked.
    ``rx_response_linear``, ``(n_paths, n_rx)``, is each path's complex response at each
    receive channel, a steering vector per path: the cube is then ``(n_pulses, n_samples,
    n_rx)``, each channel's echo the path's times its response, with independent noise of
    ``noise_power_per_sample_w`` per channel. One number for the whole band is narrowband,
    valid while the time a wave takes to cross the array is small against :math:`1/B`.
    Past ``n_samples_per_chirp`` a row holds noise alone: the beat lasts while the chirp sweeps.
    """
    n_pulses = _check_burst(paths, radar, n_pulses, rng, "fmcw")
    max_bytes = count("max_bytes", max_bytes)
    channel_response = _checked_channel_response(rx_response_linear, paths.n_paths)
    _warn_if_stop_and_hop_is_strained(paths, radar, n_pulses)
    return _chirp_cube(paths, radar, n_pulses, _deramped_echo, rng, max_bytes, channel_response)


def _check_burst(
    paths: PropagationPaths,
    radar: Radar,
    n_pulses: int,
    rng: np.random.Generator | None,
    waveform: str,
) -> int:
    """Return ``n_pulses`` as an int, or reject the arguments: every generator's first guard.

    It refuses arguments of the wrong type, an empty burst, or a radar of another waveform.
    """
    instance("paths", paths, PropagationPaths, "a PropagationPaths")
    instance("radar", radar, Radar, "a Radar")
    n_pulses = count("n_pulses", n_pulses)
    if rng is not None:
        generator("rng", rng)
    if radar.transmitter.waveform != waveform:
        msg = f"this generator needs a {waveform} transmitter; got {radar.transmitter.waveform!r}."
        raise ValueError(msg)
    return n_pulses


def _checked_channel_response(
    rx_response_linear: ArrayLike | None, n_paths: int
) -> NDArray[np.complex128] | None:
    """Return ``rx_response_linear`` as a complex ``(n_paths, n_rx)`` array, or reject it."""
    if rx_response_linear is None:
        return None
    channel_response = np.asarray(rx_response_linear, dtype=np.complex128)
    if (
        channel_response.ndim != 2
        or channel_response.shape[0] != n_paths
        or channel_response.shape[1] < 1
    ):
        msg = f"rx_response_linear must be ({n_paths}, n_rx); got {channel_response.shape}."
        raise ValueError(msg)
    if not np.all(np.isfinite(channel_response)):
        msg = "every entry of rx_response_linear must be finite."
        raise ValueError(msg)
    return channel_response


# A quarter of a bin is this library's threshold, not a published bound.
_STOP_AND_HOP_BIN_FRACTION = 0.25


def _warn_if_stop_and_hop_is_strained(paths: PropagationPaths, radar: Radar, n_pulses: int) -> None:
    r"""Warn when a path's fastest rate in the burst moves it a quarter of a range bin in a chirp.

    The rate, the derivative of :meth:`~PropagationPaths.bistatic_range_at_m`'s cubic, is
    :math:`-\lambda f_d(t)` with :math:`f_d(t) = f_d + \dot f_d t + \ddot f_d t^2/2`: largest in
    size at an end of the burst or where :math:`f_d(t)` turns, :math:`t = -\dot f_d/\ddot f_d`.
    """
    burst_s = n_pulses * radar.transmitter.pulse_repetition_interval_s
    jerk_hzps2 = paths.doppler_jerk_hzps2
    turning_s = np.divide(
        -paths.doppler_rate_hzps, jerk_hzps2, out=np.zeros_like(jerk_hzps2), where=jerk_hzps2 != 0.0
    )
    # Each path at the burst's start, its end, and its turning point if inside: (3, n_paths).
    time_s = np.clip(
        np.stack([np.zeros_like(turning_s), np.full_like(turning_s, burst_s), turning_s]),
        0.0,
        burst_s,
    )
    doppler_hz = paths.doppler_hz + paths.doppler_rate_hzps * time_s + 0.5 * jerk_hzps2 * time_s**2
    rate_mps = bistatic_range_rate_from_doppler_mps(doppler_hz, radar.wavelength_m)
    fastest_rate_mps = float(np.max(np.abs(rate_mps), initial=0.0))
    bistatic_range_bin_m = 2.0 * radar.range_resolution_m  # c / B of route
    bin_fraction = fastest_rate_mps * radar.transmitter.chirp_duration_s / bistatic_range_bin_m
    if bin_fraction > _STOP_AND_HOP_BIN_FRACTION:
        msg = (
            f"a target moves {bin_fraction:.2f} of a range bin during one chirp, above the "
            f"{_STOP_AND_HOP_BIN_FRACTION} threshold: stop-and-hop will smear its range peak. "
            "Shorten chirp_duration_s or accept the smearing."
        )
        warnings.warn(msg, UserWarning, stacklevel=3)  # the generator's caller


_BYTES_PER_COMPLEX = 16
_EchoModel = Callable[
    [NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], Radar], NDArray[np.complex128]
]


def _chirp_cube(
    paths: PropagationPaths,
    radar: Radar,
    n_pulses: int,
    echo_model: _EchoModel,
    rng: np.random.Generator | None,
    max_bytes: int,
    channel_response: NDArray[np.complex128] | None,
    gate_samples: slice = slice(None),
) -> NDArray[np.complex128]:
    """Fill either cube: each route's echo times ``|a_p|``, summed; noise last.

    ``echo_model``, :func:`_deramped_echo` or :func:`_pulsed_echo`, turns a chunk of routes'
    lengths at each pulse into their echoes, ``(n_pulses, n_paths_in_chunk, n_samples)``, at the
    sample instants ``gate_samples`` keeps of each row: a pulsed range gate's, or all.
    ``channel_response`` is the checked ``rx_response_linear``, or ``None`` for one channel.
    """
    fast_time_s = (
        np.arange(radar.n_samples_per_pri, dtype=np.float64) / radar.receiver.sample_rate_hz
    )[gate_samples]
    bistatic_range_m = _stop_and_hop_bistatic_range_m(paths, radar, n_pulses)
    path_magnitude = np.abs(paths.amplitude_linear)
    shape = (n_pulses, fast_time_s.size)
    paths_per_chunk = max(1, max_bytes // (_BYTES_PER_COMPLEX * n_pulses * fast_time_s.size))
    cube = np.zeros(
        shape if channel_response is None else (*shape, channel_response.shape[1]), np.complex128
    )
    # A loop over chunks bounds memory; the chunk count depends only on the shapes.
    for start in range(0, paths.n_paths, paths_per_chunk):
        chunk = slice(start, start + paths_per_chunk)
        echo = echo_model(
            bistatic_range_m[:, chunk], paths.scattering_phase_rad[chunk], fast_time_s, radar
        )
        echo *= path_magnitude[None, chunk, None]
        # Floating-point addition is not associative: one path at a time, in index order, in
        # place, is an unchunked sum's order, so the cube is bit-identical however it is
        # chunked, and nothing is allocated beyond the chunk.
        for path_in_chunk in range(echo.shape[1]):
            if channel_response is None:
                cube += echo[:, path_in_chunk]
                continue
            # One channel at a time: the temporary is a channel's plane, never a second cube.
            for channel in range(channel_response.shape[1]):
                cube[..., channel] += (
                    echo[:, path_in_chunk] * channel_response[start + path_in_chunk, channel]
                )
    return _add_noise(cube, radar, rng)


def _stop_and_hop_bistatic_range_m(
    paths: PropagationPaths, radar: Radar, n_pulses: int
) -> NDArray[np.float64]:
    """Return each route's length at each pulse start, ``(n_pulses, n_paths)``, held through it."""
    slow_time_s = (
        np.arange(n_pulses, dtype=np.float64) * radar.transmitter.pulse_repetition_interval_s
    )
    return paths.bistatic_range_at_m(slow_time_s, radar.wavelength_m)


def _deramped_echo(
    bistatic_range_m: NDArray[np.float64],
    scattering_phase_rad: NDArray[np.float64],
    fast_time_s: NDArray[np.float64],
    radar: Radar,
) -> NDArray[np.complex128]:
    r"""Return each route's deramped echo, ``(n_pulses, n_paths, n_samples)``, for the FMCW cube.

    The deramp (Richards's stretch processing, [1] ch. 4; Charvat [2] ch. 3) in closed form, on a
    down sweep: a tone at the beat :math:`\alpha\tau` whose residual phase,
    :math:`-2\pi(f_c + B/2)\tau`, is the sweep start's. The third term, the residual video phase
    :math:`-\pi\alpha\tau^2`, is left out.
    """
    transmitter = radar.transmitter
    delay_s = propagation_delay_s(bistatic_range_m)
    # c / f inline: the wavenumber_radpm form moves the cube's last bits.
    sweep_start_wavelength_m = SPEED_OF_LIGHT_MPS / (
        transmitter.carrier_frequency_hz + transmitter.bandwidth_hz / 2.0
    )
    # The scattering phase is added second, so zero leaves the residual bit for bit.
    residual_phase_rad = (
        propagation_phase_rad(bistatic_range_m, sweep_start_wavelength_m) + scattering_phase_rad
    )
    # alpha tau, not beat_frequency_hz's alpha R_b / c: that order moves the cube's last bits.
    beat_phase_rad = 2.0 * np.pi * transmitter.sweep_rate_hzps * delay_s[..., None] * fast_time_s
    echo: NDArray[np.complex128] = np.exp(1j * (residual_phase_rad[..., None] + beat_phase_rad))
    # The transmitter and the deramp's reference are off from the chirp's end to the next PRI.
    echo[..., radar.n_samples_per_chirp :] = 0.0
    return echo


def pulsed_baseband(
    paths: PropagationPaths,
    radar: Radar,
    n_pulses: int,
    *,
    rng: np.random.Generator | None,
    max_bytes: int = 256 * 2**20,
    range_gate_start_m: float = 0.0,
    n_gate_samples: int | None = None,
    rx_response_linear: ArrayLike | None = None,
) -> NDArray[np.complex128]:
    """Synthesise a pulsed cube before compression, ``(n_pulses, n_gate_samples)``.

    No eclipsing. ``range_gate_start_m`` (bistatic) and ``n_gate_samples`` make a
    :class:`RangeGate`, which must lie within one PRI; the other arguments as
    :func:`fmcw_deramp_baseband`.
    """
    n_pulses = _check_burst(paths, radar, n_pulses, rng, "pulsed")
    max_bytes = count("max_bytes", max_bytes)
    gate = RangeGate(range_gate_start_m, n_gate_samples)
    first, n_samples = gate.first_sample(radar), gate.n_samples(radar)
    if first < 0 or n_samples < 1 or first + n_samples > radar.n_samples_per_pri:
        msg = (
            f"the range gate, samples {first} to {first + n_samples - 1}, must lie within "
            f"the {radar.n_samples_per_pri} samples of one PRI."
        )
        raise ValueError(msg)
    channel_response = _checked_channel_response(rx_response_linear, paths.n_paths)
    _warn_if_stop_and_hop_is_strained(paths, radar, n_pulses)
    gate_samples = slice(first, first + n_samples)
    return _chirp_cube(
        paths, radar, n_pulses, _pulsed_echo, rng, max_bytes, channel_response, gate_samples
    )


def _pulsed_echo(
    bistatic_range_m: NDArray[np.float64],
    scattering_phase_rad: NDArray[np.float64],
    fast_time_s: NDArray[np.float64],
    radar: Radar,
) -> NDArray[np.complex128]:
    """Return each route's pulse echo, and the row before's overrun, for the pulsed cube.

    The chirp sits at the delay folded into one PRI, with the carrier phase of the true delay;
    the shape is ``(n_pulses, n_paths, n_samples)``.
    """
    transmitter = radar.transmitter
    pri_s = transmitter.pulse_repetition_interval_s
    folded_delay_s = np.mod(propagation_delay_s(bistatic_range_m), pri_s)
    residual_phase_rad = (
        propagation_phase_rad(bistatic_range_m, radar.wavelength_m) + scattering_phase_rad
    )
    since_echo_s = fast_time_s - folded_delay_s[..., None]
    echo = _chirp_echo(since_echo_s, residual_phase_rad, transmitter)
    # A folded echo starts in its own row and lasts at most a PRI, so only row m - 1's can reach
    # row m. That row started one PRI earlier: at fast time t its echo is t + pri_s - its delay
    # in. Row 0 gets a stand-in at zero delay, a whole PRI back and past its end: it adds zeros.
    # The last row's overrun, dropped by [:-1], has no row to land in: it is lost.
    previous_delay_s = np.concatenate([np.zeros_like(folded_delay_s[:1]), folded_delay_s[:-1]])
    previous_phase_rad = np.concatenate([residual_phase_rad[:1], residual_phase_rad[:-1]])
    since_previous_echo_s = fast_time_s + pri_s - previous_delay_s[..., None]
    echo += _chirp_echo(since_previous_echo_s, previous_phase_rad, transmitter)
    return echo


def _chirp_echo(
    elapsed_s: NDArray[np.float64],
    residual_phase_rad: NDArray[np.float64],
    transmitter: Transmitter,
) -> NDArray[np.complex128]:
    """Return a pulse echo ``elapsed_s`` into its chirp, zero outside, with each carrier phase."""
    within_pulse = (elapsed_s >= 0.0) & (elapsed_s < transmitter.chirp_duration_s)
    # lfm_chirp(B, T, f_s)'s phase, the centred up sweep, written again: it samples only its
    # own grid, and an echo needs it at any elapsed time.
    envelope_phase_rad = (
        np.pi * elapsed_s * (transmitter.sweep_rate_hzps * elapsed_s - transmitter.bandwidth_hz)
    )
    carrier = np.exp(1j * (envelope_phase_rad + residual_phase_rad[..., None]))
    echo: NDArray[np.complex128] = np.where(within_pulse, carrier, 0j)
    return echo


def range_gate_first_sample(range_gate_start_m: float, sample_rate_hz: float) -> int:
    r"""Return the fast-time sample a range gate opens on, :math:`\mathrm{round}(R_g f_s / c)`.

    ``range_gate_start_m`` is bistatic, :math:`c\tau`, and not negative.
    """
    range_gate_start_m = real(
        "range_gate_start_m", range_gate_start_m, lower=0.0, lower_closed=True
    )
    sample_rate_hz = real("sample_rate_hz", sample_rate_hz, lower=0.0)
    # (R f_s)/c, as stream_baseband's delays: propagation_delay_s(R) * f_s rounds some half
    # samples the other way.
    return round(range_gate_start_m * sample_rate_hz / SPEED_OF_LIGHT_MPS)


@dataclass(frozen=True)
class RangeGate:
    """A burst's receive window: ``[[burst]] range_gate_start_m`` (bistatic) and ``n_gate_samples``.

    Pulsed only. ``None`` samples run to the end of the PRI, so the default records it whole.
    """

    range_gate_start_m: float = 0.0
    n_gate_samples: int | None = None

    def __post_init__(self) -> None:
        """Reject a sample count that is not a positive integer; the start is checked on use."""
        if self.n_gate_samples is not None:
            object.__setattr__(self, "n_gate_samples", count("n_gate_samples", self.n_gate_samples))

    def first_sample(self, radar: Radar) -> int:
        """Return the fast-time sample the gate opens on."""
        return range_gate_first_sample(self.range_gate_start_m, radar.receiver.sample_rate_hz)

    def n_samples(self, radar: Radar) -> int:
        """Return the fast-time samples the gate records in each pulse."""
        if self.n_gate_samples is not None:
            return self.n_gate_samples
        return radar.n_samples_per_pri - self.first_sample(radar)

    def is_whole_pri(self, radar: Radar) -> bool:
        """Return whether the gate records every sample of the PRI, from zero delay."""
        return self.first_sample(radar) == 0 and self.n_samples(radar) == radar.n_samples_per_pri


def stream_baseband(
    paths: PropagationPaths,
    radar: Radar,
    n_pulses: int,
    *,
    rng: np.random.Generator | None,
    reference: ArrayLike | None = None,
    amplifier: Callable[[NDArray[np.complex128]], NDArray[np.complex128]] | None = None,
) -> tuple[NDArray[np.complex128], NDArray[np.complex128]]:
    r"""Synthesise one burst of a continuous noise radar: ``(surveillance, reference)`` streams.

    The radar sends a random noise code, keeps it, and correlates the echo with it a correlation
    batch at a time (Kulpa [3] ch. 3), at the loss :func:`~radar_forge.dsp.batched_correlation`
    states: a batch, ``n_samples_per_chirp`` samples, plays a pulse's part, and ``n_pulses`` counts
    them. Both streams are ``(n_pulses * n_samples_per_chirp,)``. The code is ``reference``, or
    drawn from ``rng``; ``rng=None`` is noiseless and needs ``reference``. ``amplifier`` distorts
    the code sent, not the one returned. A path's delay is held over each batch; its carrier phase
    moves at every sample.
    """
    n_pulses = _check_burst(paths, radar, n_pulses, rng, "noise")
    n_stream_samples = n_pulses * radar.n_samples_per_chirp
    if reference is None:
        if rng is None:
            msg = "a noise stream needs rng to draw its code, or the code as reference."
            raise ValueError(msg)
        reference = noise_waveform(n_stream_samples, rng=rng)
    code = np.asarray(reference, dtype=np.complex128)
    if code.shape != (n_stream_samples,):
        msg = (
            f"reference must have shape ({n_stream_samples},), n_pulses batches; got {code.shape}."
        )
        raise ValueError(msg)
    if not np.all(np.isfinite(code)):
        msg = "every entry of reference must be finite."
        raise ValueError(msg)
    sent_code = code if amplifier is None else np.asarray(amplifier(code), dtype=np.complex128)
    if sent_code.shape != code.shape:
        msg = f"amplifier must keep the code's shape, {code.shape}; got {sent_code.shape}."
        raise ValueError(msg)
    _warn_if_stop_and_hop_is_strained(paths, radar, n_pulses)

    sent_spectrum = np.fft.fft(sent_code)
    normalised_frequency = np.fft.fftfreq(n_stream_samples).astype(np.float64)
    sample_rate_hz, wavelength_m = radar.receiver.sample_rate_hz, radar.wavelength_m
    # (R f_s)/c, not propagation_delay_s(R) * f_s: the two orders differ in the last bit, and
    # scenario 005's golden values were made with this one.
    batch_delay_samples = (
        _stop_and_hop_bistatic_range_m(paths, radar, n_pulses) * sample_rate_hz / SPEED_OF_LIGHT_MPS
    )
    path_magnitude = np.abs(paths.amplitude_linear)
    start_phase_rad = (
        propagation_phase_rad(paths.bistatic_range_m, wavelength_m) + paths.scattering_phase_rad
    )
    is_moving = (
        (paths.doppler_hz != 0.0)
        | (paths.doppler_rate_hzps != 0.0)
        | (paths.doppler_jerk_hzps2 != 0.0)
    )
    time_s = np.arange(n_stream_samples, dtype=np.float64) / sample_rate_hz
    stream = np.zeros(n_stream_samples, dtype=np.complex128)
    # One path at a time: each is a few full-length FFTs, and memory stays at a few streams.
    for path in range(paths.n_paths):
        echo = _delayed_code(
            sent_spectrum, normalised_frequency, sent_code, batch_delay_samples[:, path]
        )
        echo *= path_magnitude[path] * np.exp(1j * start_phase_rad[path])
        if is_moving[path]:
            # The carrier phase the route gains since the burst's start. bistatic_range_at_m
            # takes a path set: this path's alone keeps it to one stream of ranges.
            one_path = PropagationPaths(
                **{
                    column.name: getattr(paths, column.name)[path : path + 1]
                    for column in fields(paths)
                }
            )
            range_change_m = (
                one_path.bistatic_range_at_m(time_s, wavelength_m)[:, 0] - one_path.bistatic_range_m
            )
            echo *= np.exp(1j * propagation_phase_rad(range_change_m, wavelength_m))
        stream += echo
    return _add_noise(stream, radar, rng), code


def noise_waveform(n_samples: int, *, rng: np.random.Generator) -> NDArray[np.complex128]:
    """Draw a noise code: circular complex white Gaussian of unit power."""
    return thermal_noise((count("n_samples", n_samples),), 1.0, rng=rng)


def cubic_amplifier(samples: ArrayLike, a3: float) -> NDArray[np.complex128]:
    r"""Return :math:`f(x) = (x + a_3|x|^2 x)/\sqrt{1 + 4a_3 + 6a_3^2}`, an odd-order amplifier.

    The first two terms of the parallel-Hammerstein model (Anttila [4] eq. (1)), memoryless.
    For a unit-power complex Gaussian :math:`x`, :math:`E|x|^4 = 2` and :math:`E|x|^6 = 6`, so
    :math:`E|x + a_3|x|^2x|^2 = 1 + 4a_3 + 6a_3^2`, which is positive for every real
    :math:`a_3`: the output keeps unit power. :math:`a_3 < 0` compresses :math:`|x|` up to
    :math:`1/\sqrt{3|a_3|}`; past it the output falls, to zero at :math:`1/\sqrt{|a_3|}`.
    """
    a3 = real("a3", a3)
    x = np.asarray(samples, dtype=np.complex128)
    scale = math.sqrt(1.0 + 4.0 * a3 + 6.0 * a3**2)
    result: NDArray[np.complex128] = (x + a3 * np.abs(x) ** 2 * x) / scale
    return result


def rapp_amplifier(
    samples: ArrayLike, *, saturation_amplitude: float, smoothness: float
) -> NDArray[np.complex128]:
    r"""Return Rapp's solid-state amplifier: :math:`g(|x|) = |x|/(1 + (|x|/A)^{2p})^{1/(2p)}`.

    The AM/AM curve of Rapp [5], with :math:`A` the ``saturation_amplitude`` and :math:`p` the
    ``smoothness``; the phase passes unchanged, and there is no memory. It is MATLAB
    ``comm.MemorylessNonlinearity``'s "Modified Rapp model" with 0 dB linear gain and no
    phase gain. Small samples pass unchanged, the output rises with :math:`|x|` and never
    exceeds :math:`A`, and a large :math:`p` tends to a hard limiter at :math:`A`. Unlike
    :func:`cubic_amplifier` it is not scaled to unit output power.
    """
    saturation_amplitude = real("saturation_amplitude", saturation_amplitude, lower=0.0)
    smoothness = real("smoothness", smoothness, lower=0.0)
    x = np.asarray(samples, dtype=np.complex128)
    magnitude = np.abs(x)
    # g(|x|) / |x|, written with the smaller of |x| and A over the larger, at most 1, so the
    # power cannot overflow at a large p: above A, g = A / (1 + (A/|x|)^{2p})^{1/(2p)}.
    larger = np.maximum(magnitude, saturation_amplitude)
    smaller_over_larger = np.minimum(magnitude, saturation_amplitude) / larger
    two_p = 2.0 * smoothness
    gain = (saturation_amplitude / larger) / (1.0 + smaller_over_larger**two_p) ** (1.0 / two_p)
    result: NDArray[np.complex128] = x * gain
    return result


# A delay within this of a whole sample is applied as a shift: the remainder dropped turns the
# band edge by under pi 1e-9 rad, an error of 2e-9 of the path in rms (-175 dB), 135 dB under
# the noise for a 40 dB leakage path.
_WHOLE_SAMPLE = 1e-9
# Relative amplitude at which a moving path's delay series stops: -200 dB of the path.
_DELAY_TOLERANCE = 1e-10


def _delayed_code(
    sent_spectrum: NDArray[np.complex128],
    normalised_frequency: NDArray[np.float64],
    sent_code: NDArray[np.complex128],
    delay_samples: NDArray[np.float64],
) -> NDArray[np.complex128]:
    r"""Return one path's echo in the stream: the code delayed by ``delay_samples``, one a batch.

    A delay :math:`d` is the phase ramp :math:`e^{-j2\pi k d}` on the code's spectrum, at
    ``normalised_frequency`` :math:`k` (cycles per sample): exact for a periodic band-limited code.
    The result is ``(N,)``.
    """
    centre_delay = (float(delay_samples.max()) + float(delay_samples.min())) / 2.0
    offset = delay_samples - centre_delay
    whole_centre = round(centre_delay)
    if not offset.any() and abs(centre_delay - whole_centre) < _WHOLE_SAMPLE:
        return np.roll(sent_code, whole_centre)
    # Each batch's own ramp would cost an inverse FFT a batch (2048 for 005). Instead, a batch's
    # whole samples of offset are a circular shift, exact, and its fraction, at most half a
    # sample, goes in the ramp's Taylor series about the centre delay, one inverse FFT a term:
    # e^{-j2 pi k (centre + fraction)} = e^{-j2 pi k centre} sum_n (-j2 pi k fraction)^n / n!.
    shift_samples = np.rint(offset)
    fraction = offset - shift_samples
    # The series' largest argument, |2 pi k fraction| at the band edge, |k| = 1/2.
    max_phase_rad = math.pi * float(np.max(np.abs(fraction)))
    # The remainder past order n_terms - 1 is at most x^n_terms / n_terms! e^x, x = max_phase_rad.
    n_terms = 1
    while (
        max_phase_rad**n_terms / math.factorial(n_terms) * math.exp(max_phase_rad)
        > _DELAY_TOLERANCE
    ):
        n_terms += 1
    shift_rows = _batch_rows_shifted(shift_samples, sent_spectrum.size)
    derivative = -2j * np.pi * normalised_frequency
    term_spectrum = sent_spectrum * np.exp(derivative * centre_delay)
    result = shift_rows(np.fft.ifft(term_spectrum))
    # A loop over the terms after the first: at most 16 (17 terms when max_phase_rad is pi/2).
    for order in range(1, n_terms):
        term_spectrum *= derivative
        weight = fraction[:, None] ** order / math.factorial(order)
        result += weight * shift_rows(np.fft.ifft(term_spectrum))
    return result.reshape(-1)


def _batch_rows_shifted(
    shift_samples: NDArray[np.float64], n_stream_samples: int
) -> Callable[[NDArray[np.complex128]], NDArray[np.complex128]]:
    """Return a map, built once for all Taylor terms, from a stream to its batches' shifted rows."""
    n_batches = shift_samples.size
    if not shift_samples.any():
        return lambda stream: stream.reshape(n_batches, -1)
    # Row b's sample n is the stream's sample n - shift_b, wrapped round the period.
    sample_index = np.arange(n_stream_samples).reshape(n_batches, -1)
    source_index = (sample_index - shift_samples.astype(np.int64)[:, None]) % n_stream_samples
    return lambda stream: stream[source_index]


def thermal_noise(
    shape: int | tuple[int, ...], noise_power_w: float, *, rng: np.random.Generator
) -> NDArray[np.complex128]:
    """Draw circular complex Gaussian noise, ``noise_power_w`` per sample, half in I, half in Q.

    A whole-number ``shape`` is one axis, as NumPy's draws take it.
    """
    noise_power_w = real("noise_power_w", noise_power_w, lower=0.0, lower_closed=True)
    shape = (shape,) if isinstance(shape, int | np.integer) else tuple(shape)
    for size in shape:
        count("shape", size, minimum=0)
    generator("rng", rng)
    # + 0.0 turns -0.0, which passes the check, into the 0.0 NumPy's normal accepts as a scale.
    standard_deviation = np.sqrt(noise_power_w / 2.0) + 0.0
    real_part = rng.normal(0.0, standard_deviation, size=shape)
    imaginary_part = rng.normal(0.0, standard_deviation, size=shape)
    return np.asarray(real_part + 1j * imaginary_part, dtype=np.complex128)


def _add_noise(
    samples: NDArray[np.complex128], radar: Radar, rng: np.random.Generator | None
) -> NDArray[np.complex128]:
    """Add receiver noise unless ``rng`` is ``None``: at once, or channel by channel."""
    if rng is None:
        return samples
    noise_w = radar.receiver.noise_power_per_sample_w
    if samples.ndim < 3:  # a stream, or a cube without channels
        return samples + thermal_noise(samples.shape, noise_w, rng=rng)
    # One channel at a time, in place: the draws are a channel's plane, never a second cube.
    for channel in range(samples.shape[-1]):
        samples[..., channel] += thermal_noise(samples.shape[:2], noise_w, rng=rng)
    return samples
