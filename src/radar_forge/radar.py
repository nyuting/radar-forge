r"""The radar: transmitter, receiver, sites, and the route geometry of a target.

:class:`Transmitter`, :class:`Receiver` and :class:`Site` refuse a bad setting when built.
:class:`Radar` puts them at one site or two and gives the sample counts, the resolution, the
periods and the noise in the transmitted band. :meth:`Radar.geometry` returns each target's route
as a :class:`TargetGeometry`; :meth:`TargetGeometry.monostatic` builds one from a slant range.
The guide pages are ``docs/user-guide/01-radar-and-link-budget.md`` and, for the geometry,
``docs/user-guide/02-geometry-and-propagation.md``.

References
----------
.. [1] M. A. Richards, *Fundamentals of Radar Signal Processing*, 2nd ed., McGraw-Hill, 2014.
.. [2] N. J. Willis, *Bistatic Radar*, 2nd ed., SciTech Publishing, 2005.
.. [3] National Imagery and Mapping Agency, *Department of Defense World Geodetic
       System 1984*, NIMA TR8350.2, 3rd ed., Amendment 1, 2000.
.. [4] M. I. Skolnik, *Introduction to Radar Systems*, 3rd ed., McGraw-Hill, 2001.
.. [5] G. L. Charvat, *Small and Short-Range Radar Systems*, CRC Press, 2014.
.. [6] A. V. Oppenheim and R. W. Schafer, *Discrete-Time Signal Processing*, 3rd ed., Pearson, 2010.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from radar_forge._validation import instance, reals
from radar_forge.constants import (
    BOLTZMANN_JPK,
    SPEED_OF_LIGHT_MPS,
    STANDARD_NOISE_TEMPERATURE_K,
)
from radar_forge.coordinates import (
    enu_axes_in_ecef,
    enu_to_range_azimuth_elevation_rad,
    geodetic_to_enu_m,
)
from radar_forge.units import db_to_power

__all__ = [
    "Radar",
    "Receiver",
    "Site",
    "TargetGeometry",
    "Transmitter",
    "WaveformKind",
    "range_resolution_m",
    "sweep_rate_hzps",
]

WaveformKind = Literal["fmcw", "pulsed", "noise"]
"""Which waveform family a transmitter emits: deramped FMCW, a pulse train or a noise code."""


@dataclass(frozen=True)
class Transmitter:
    """A radar transmitter; when pulsed, its power is peak power and its chirp is the pulse.

    A continuous noise code has no chirp: ``chirp_duration_s`` is its correlation batch and
    ``prf_hz`` the batch rate.
    """

    carrier_frequency_hz: float
    bandwidth_hz: float
    transmit_power_w: float
    gain_tx_dbi: float
    chirp_duration_s: float
    prf_hz: float
    waveform: WaveformKind = "fmcw"

    def __post_init__(self) -> None:
        """Reject NaN, infinity, a non-positive quantity, a bad waveform, or a duty above one."""
        _check_finite(self, "carrier_frequency_hz", "bandwidth_hz", "transmit_power_w")
        _check_finite(self, "gain_tx_dbi", "chirp_duration_s", "prf_hz")
        _check_positive(self, "carrier_frequency_hz", "bandwidth_hz", "transmit_power_w")
        _check_positive(self, "chirp_duration_s", "prf_hz")
        if self.waveform not in ("fmcw", "pulsed", "noise"):
            msg = f"waveform must be 'noise', 'fmcw' or 'pulsed'; got {self.waveform!r}."
            raise ValueError(msg)
        if self.duty_cycle_linear > 1.0:
            msg = f"chirp_duration_s * prf_hz = {self.duty_cycle_linear:.4f} exceeds 1.0."
            raise ValueError(msg)

    @property
    def gain_tx_linear(self) -> float:
        """Transmit antenna gain as a linear factor."""
        return float(db_to_power(self.gain_tx_dbi))

    @property
    def wavelength_m(self) -> float:
        r"""Carrier wavelength :math:`\lambda = c/f_c`, m."""
        return SPEED_OF_LIGHT_MPS / self.carrier_frequency_hz

    @property
    def pulse_repetition_interval_s(self) -> float:
        """Time between chirp starts, s: the slow-time sample interval."""
        return 1.0 / self.prf_hz

    @property
    def duty_cycle_linear(self) -> float:
        """Fraction of time the transmitter is on, in (0, 1]."""
        return self.chirp_duration_s * self.prf_hz

    @property
    def sweep_rate_hzps(self) -> float:
        r"""Chirp slope :math:`\alpha = B/T_c`, Hz/s."""
        return float(sweep_rate_hzps(self.bandwidth_hz, self.chirp_duration_s))


def sweep_rate_hzps(bandwidth_hz: ArrayLike, chirp_duration_s: ArrayLike) -> NDArray[np.float64]:
    r"""Return the chirp slope :math:`\alpha = B/T_c`, Hz/s; both must be finite and above zero."""
    bandwidth_arr = np.asarray(bandwidth_hz, dtype=np.float64)
    duration_arr = np.asarray(chirp_duration_s, dtype=np.float64)
    if not np.all((bandwidth_arr > 0.0) & (bandwidth_arr < np.inf)):
        msg = "bandwidth_hz must be strictly positive and finite."
        raise ValueError(msg)
    if not np.all((duration_arr > 0.0) & (duration_arr < np.inf)):
        msg = "chirp_duration_s must be strictly positive and finite."
        raise ValueError(msg)
    result: NDArray[np.float64] = bandwidth_arr / duration_arr
    return result


@dataclass(frozen=True)
class Receiver:
    """A complex-baseband receiver; FMCW samples the deramped beat. Noise figure is at 290 K."""

    sample_rate_hz: float
    gain_rx_dbi: float
    noise_figure_db: float

    def __post_init__(self) -> None:
        """Reject NaN, infinity, a non-positive sample rate or a negative noise figure."""
        _check_finite(self, "sample_rate_hz", "gain_rx_dbi", "noise_figure_db")
        _check_positive(self, "sample_rate_hz")
        if self.noise_figure_db < 0.0:
            msg = "noise_figure_db must be non-negative; a receiver cannot improve the SNR."
            raise ValueError(msg)

    @property
    def gain_rx_linear(self) -> float:
        """Receive antenna gain as a linear factor."""
        return float(db_to_power(self.gain_rx_dbi))

    @property
    def noise_figure_linear(self) -> float:
        r"""Noise figure as a linear factor :math:`F \ge 1`."""
        return float(db_to_power(self.noise_figure_db))

    @property
    def noise_density_w_per_hz(self) -> float:
        r"""Thermal noise density :math:`N_0 = k T_0 F`, W/Hz (Skolnik [4]_, ch. 2)."""
        return BOLTZMANN_JPK * STANDARD_NOISE_TEMPERATURE_K * self.noise_figure_linear

    @property
    def noise_power_per_sample_w(self) -> float:
        r"""Noise in one complex sample, :math:`N_0 f_s`, W."""
        return self.noise_density_w_per_hz * self.sample_rate_hz


@dataclass(frozen=True)
class Site:
    """A fixed antenna position; ``altitude_m`` is above the WGS-84 ellipsoid (NIMA [3]_)."""

    latitude_deg: float
    longitude_deg: float
    altitude_m: float

    def __post_init__(self) -> None:
        """Reject NaN, infinity, or a latitude outside [-90, 90] degrees."""
        _check_finite(self, "latitude_deg", "longitude_deg", "altitude_m")
        if abs(self.latitude_deg) > 90.0:
            msg = f"latitude_deg must lie in [-90, 90]; got {self.latitude_deg!r}."
            raise ValueError(msg)

    def enu_m(self, origin: Site) -> NDArray[np.float64]:
        """Return this site in ``origin``'s east, north, up frame, ``(3,)``, m."""
        geodetic = (self.latitude_deg, self.longitude_deg, self.altitude_m)
        return geodetic_to_enu_m(
            *geodetic, origin.latitude_deg, origin.longitude_deg, origin.altitude_m
        )


@dataclass(frozen=True)
class TargetGeometry:
    r"""Each target's route, transmitter to target to receiver, as ``(n_targets,)`` arrays.

    Rates are positive receding.
    :math:`\beta` is the angle at the target (Willis [2]_, ch. 3); ``aod_rad`` and ``aoa_rad`` are
    ``(n_targets, 2)`` (azimuth clockwise from north, elevation up from the horizon), rad, each
    in its own site's frame.
    ``bistatic_range_acceleration_mps2`` is :math:`\ddot R_b`, zero by default.
    """

    range_tx_m: NDArray[np.float64]
    range_rx_m: NDArray[np.float64]
    bistatic_range_m: NDArray[np.float64]
    bistatic_range_rate_mps: NDArray[np.float64]
    bistatic_angle_rad: NDArray[np.float64]
    aod_rad: NDArray[np.float64]
    aoa_rad: NDArray[np.float64]
    bistatic_range_acceleration_mps2: NDArray[np.float64] = field(
        default_factory=lambda: np.zeros(())
    )

    def __post_init__(self) -> None:
        """Reject fields that disagree on the number of targets or are not finite.

        A scalar acceleration is stored as one a target.
        """
        if np.ndim(self.range_tx_m) != 1:
            msg = f"range_tx_m must have shape (n_targets,); got {np.shape(self.range_tx_m)}."
            raise ValueError(msg)
        n_targets = np.size(self.range_tx_m)
        if np.shape(self.bistatic_range_acceleration_mps2) == ():
            route_acceleration_mps2 = np.zeros(n_targets) + self.bistatic_range_acceleration_mps2
            object.__setattr__(self, "bistatic_range_acceleration_mps2", route_acceleration_mps2)
        for name, value in vars(self).items():
            expected = (n_targets, 2) if name in ("aod_rad", "aoa_rad") else (n_targets,)
            if np.shape(value) != expected:
                msg = f"{name} must have shape {expected}, as range_tx_m; got {np.shape(value)}."
                raise ValueError(msg)
            reals(name, value)

    @classmethod
    def monostatic(
        cls,
        range_m: ArrayLike,
        radial_velocity_mps: ArrayLike,
        *,
        azimuth_rad: ArrayLike = 0.0,
        elevation_rad: ArrayLike = 0.0,
        radial_acceleration_mps2: ArrayLike = 0.0,
    ) -> TargetGeometry:
        """Return one site's geometry: twice the slant range and its derivatives, beta 0.

        ``range_m`` must be finite and above zero, the others finite; each is ``(n_targets,)``
        or one for all. ``radial_velocity_mps`` and ``radial_acceleration_mps2`` are one-way,
        positive receding.
        """
        range_arr = np.atleast_1d(np.asarray(range_m, dtype=np.float64))
        if range_arr.ndim != 1:
            msg = f"range_m must have shape (n_targets,); got {range_arr.shape}."
            raise ValueError(msg)
        if not np.all((range_arr > 0.0) & (range_arr < np.inf)):
            msg = "every target must be off the site: range_m must be finite and > 0."
            raise ValueError(msg)
        motion = {
            "radial_velocity_mps": radial_velocity_mps,
            "azimuth_rad": azimuth_rad,
            "elevation_rad": elevation_rad,
            "radial_acceleration_mps2": radial_acceleration_mps2,
        }
        for name, value in motion.items():
            if np.shape(value) not in ((), (1,), range_arr.shape):
                msg = f"{name} must be one value or one per range_m, {range_arr.shape}."
                raise ValueError(msg)
            motion[name] = reals(name, value)
        range_arr, rate_arr, azimuth_arr, elevation_arr, acceleration_arr = np.broadcast_arrays(
            range_arr, *motion.values()
        )
        angles_rad = np.stack([azimuth_arr, elevation_arr], axis=-1)
        return cls(
            range_tx_m=range_arr.copy(),
            range_rx_m=range_arr.copy(),
            bistatic_range_m=2.0 * range_arr,
            bistatic_range_rate_mps=2.0 * rate_arr,
            bistatic_angle_rad=np.zeros(range_arr.shape),
            aod_rad=angles_rad,
            aoa_rad=angles_rad.copy(),
            bistatic_range_acceleration_mps2=2.0 * acceleration_arr,
        )


@dataclass(frozen=True)
class Radar:
    """A transmitter and a receiver; ``rx_site=None`` puts both at ``tx_site``, monostatic.

    Examples
    --------
    >>> tx = Transmitter(9.8e9, 2.0e6, 100.0, 30.0, 1.0e-3, 1.0e3)
    >>> radar = Radar(tx, Receiver(1.0e6, 30.0, 3.0), Site(36.0025, -78.941, 60.0))
    >>> radar.is_monostatic, radar.baseline_m, round(radar.range_period_m, 1)
    (True, 0.0, 149896.2)
    """

    transmitter: Transmitter
    receiver: Receiver
    tx_site: Site
    rx_site: Site | None = None

    def __post_init__(self) -> None:
        """Reject a pulsed sample rate below B; a noise code's not B, or batch not its PRI.

        The batch and the PRI are compared in whole samples (``n_samples_per_chirp``,
        ``n_samples_per_pri``). A part of the wrong type raises ``TypeError`` naming it.
        """
        parts = (
            ("transmitter", Transmitter, "a Transmitter"),
            ("receiver", Receiver, "a Receiver"),
            ("tx_site", Site, "a Site"),
            ("rx_site", Site | None, "a Site or None"),
        )
        for name, kind, expected in parts:
            instance(name, getattr(self, name), kind, expected)
        waveform, sample_rate_hz = self.transmitter.waveform, self.receiver.sample_rate_hz
        if waveform == "pulsed" and sample_rate_hz < self.transmitter.bandwidth_hz:
            msg = "a pulsed receiver's sample_rate_hz is below bandwidth_hz; the pulse would alias."
            raise ValueError(msg)
        if waveform == "noise" and sample_rate_hz != self.transmitter.bandwidth_hz:
            msg = "a noise code fills the sampled band: bandwidth_hz must equal sample_rate_hz."
            raise ValueError(msg)
        if waveform == "noise" and self.n_samples_per_pri != self.n_samples_per_chirp:
            msg = (
                "a noise code is continuous: its correlation batch fills its PRI, "
                "chirp_duration_s * prf_hz = 1."
            )
            raise ValueError(msg)

    @property
    def _receive_site(self) -> Site:
        return self.tx_site if self.rx_site is None else self.rx_site

    @property
    def is_monostatic(self) -> bool:
        """Whether transmitter and receiver share one site."""
        return self.rx_site is None or self.rx_site == self.tx_site

    @property
    def baseline_m(self) -> float:
        """Distance between the sites, m; 0.0 when monostatic."""
        return float(np.linalg.norm(self._receive_site.enu_m(self.tx_site)))

    @property
    def n_samples_per_chirp(self) -> int:
        """Fast-time samples spanning one chirp or pulse; a noise code's correlation batch."""
        return round(self.transmitter.chirp_duration_s * self.receiver.sample_rate_hz)

    @property
    def n_samples_per_pri(self) -> int:
        """Fast-time samples in one repetition interval: a cube's row length."""
        return round(self.transmitter.pulse_repetition_interval_s * self.receiver.sample_rate_hz)

    @property
    def wavelength_m(self) -> float:
        """Carrier wavelength, m."""
        return self.transmitter.wavelength_m

    @property
    def range_resolution_m(self) -> float:
        r"""Range resolution :math:`c/2B`, m: monostatic, and the bistatic best case."""
        return float(range_resolution_m(self.transmitter.bandwidth_hz))

    @property
    def delay_period_s(self) -> float:
        r"""Delay period the map wraps at: one PRI; FMCW :math:`f_s/\alpha`.

        Pulsed, the map wraps after ``round(PRI f_s)`` samples: the PRI when that is whole.
        FMCW, the sampled beat wraps at :math:`f_s` (Oppenheim and Schafer [6]_), so the delay
        period can pass the chirp cap, the latest echo a deramp receiver sees (Charvat [5]_, ch. 3).
        A noise code folds nothing: infinite.
        """
        if self.transmitter.waveform == "noise":
            return math.inf
        if self.transmitter.waveform == "pulsed":
            return self.transmitter.pulse_repetition_interval_s
        return self.receiver.sample_rate_hz / self.transmitter.sweep_rate_hzps

    @property
    def range_period_m(self) -> float:
        r"""Range period :math:`c\,\tau_{\mathrm{period}}`, m of route, where the range axis wraps.

        It is the axis's whole span unless the map is range-gated.
        Infinite for a noise code; its map's
        :attr:`~radar_forge.pipeline.RangeDopplerProduct.range_period_m` is its lag window's width.
        """
        # c tau written again: propagation.bistatic_range_from_delay_m imports this module.
        return SPEED_OF_LIGHT_MPS * self.delay_period_s

    @property
    def rate_period_mps(self) -> float:
        r"""Rate period :math:`\lambda\,\mathrm{PRF}` of the route's rate, m/s.

        It is twice the radial-velocity span for one site (Richards [1]_, ch. 3).
        """
        return self.wavelength_m * self.transmitter.prf_hz

    def sites_enu_m(self, origin: Site | None = None) -> NDArray[np.float64]:
        """Return both sites, transmitter first, ``(2, 3)``, in ``origin``'s frame (receiver's)."""
        origin_site = self._receive_site if origin is None else origin
        return np.stack([self.tx_site.enu_m(origin_site), self._receive_site.enu_m(origin_site)])

    def geometry(
        self,
        position_enu_m: ArrayLike,
        velocity_enu_mps: ArrayLike,
        *,
        acceleration_enu_mps2: ArrayLike | None = None,
        origin: Site | None = None,
    ) -> TargetGeometry:
        r"""Return the route geometry of targets at given positions, velocities, accelerations.

        Each is ``(n_targets, 3)`` in ``origin``'s ENU frame, by default the receiver's (Willis
        [2]_, ch. 3); one target, or a velocity or acceleration every target shares, may be
        ``(3,)``. A value that is NaN or infinite, or another shape, raises ``ValueError`` naming
        the argument.
        :math:`\beta` is :math:`\mathrm{atan2}(\lvert\hat u_T\times\hat u_R\rvert,
        \hat u_T\cdot\hat u_R)` of the legs' unit vectors: exactly 0 at zero baseline, :math:`\pi`
        on it.
        Without ``acceleration_enu_mps2``, :math:`\ddot R_b` is zero, not its value at
        :math:`\vec a = 0`.

        Examples
        --------
        >>> tx = Transmitter(9.8e9, 2.0e6, 100.0, 30.0, 1.0e-3, 1.0e3)
        >>> radar = Radar(tx, Receiver(1.0e6, 30.0, 3.0), Site(36.0025, -78.941, 60.0))
        >>> geometry = radar.geometry([0.0, 3000.0, 4000.0], [0.0, 30.0, 40.0])  # receding
        >>> float(geometry.bistatic_range_m[0]), float(geometry.bistatic_range_rate_mps[0])
        (10000.0, 100.0)
        """
        instance("origin", origin, Site | None, "a Site or None")
        origin_site = self._receive_site if origin is None else origin
        position_m = np.asarray(position_enu_m, dtype=np.float64)
        if position_m.ndim not in (1, 2) or position_m.shape[-1] != 3:
            msg = f"position_enu_m must have shape (3,) or (n_targets, 3); got {position_m.shape}."
            raise ValueError(msg)
        position_m = np.atleast_2d(position_m)
        if not np.all(np.isfinite(position_m)):
            msg = "position_enu_m must be finite; got NaN or infinity."
            raise ValueError(msg)
        n_targets = len(position_m)
        velocity_mps = _checked_motion("velocity_enu_mps", velocity_enu_mps, n_targets)
        target_acceleration_mps2 = None
        if acceleration_enu_mps2 is not None:
            target_acceleration_mps2 = _checked_motion(
                "acceleration_enu_mps2", acceleration_enu_mps2, n_targets
            )
        tx_enu_m, rx_enu_m = self.sites_enu_m(origin_site)
        offset_tx_m, offset_rx_m = position_m - tx_enu_m, position_m - rx_enu_m
        range_tx_m, range_rx_m = _slant_range_m(offset_tx_m), _slant_range_m(offset_rx_m)
        if not (np.all(range_tx_m > 0.0) and np.all(range_rx_m > 0.0)):
            msg = "every target must be off both sites: a direction from a site needs range > 0."
            raise ValueError(msg)
        unit_tx, aod_rad = _direction(offset_tx_m, range_tx_m, self.tx_site, origin_site)
        unit_rx, aoa_rad = _direction(offset_rx_m, range_rx_m, self._receive_site, origin_site)
        # atan2 of sine and cosine keeps its digits near 0 and pi, where the law of cosines'
        # arc cosine loses half of them.
        bistatic_angle_rad = np.arctan2(
            np.linalg.norm(np.cross(unit_tx, unit_rx), axis=-1), np.sum(unit_tx * unit_rx, axis=-1)
        )
        rate_tx_mps = np.sum(velocity_mps * unit_tx, axis=-1)
        rate_rx_mps = np.sum(velocity_mps * unit_rx, axis=-1)
        route_acceleration_mps2: ArrayLike = 0.0
        if target_acceleration_mps2 is not None:
            speed_squared = np.sum(velocity_mps**2, axis=-1)
            along_tx_mps2 = np.sum(target_acceleration_mps2 * unit_tx, axis=-1)
            turning_tx_mps2 = (speed_squared - rate_tx_mps**2) / range_tx_m
            along_rx_mps2 = np.sum(target_acceleration_mps2 * unit_rx, axis=-1)
            turning_rx_mps2 = (speed_squared - rate_rx_mps**2) / range_rx_m
            route_acceleration_mps2 = (
                along_tx_mps2 + turning_tx_mps2 + along_rx_mps2 + turning_rx_mps2
            )
        return TargetGeometry(
            range_tx_m=range_tx_m,
            range_rx_m=range_rx_m,
            bistatic_range_m=range_tx_m + range_rx_m,
            bistatic_range_rate_mps=rate_tx_mps + rate_rx_mps,
            bistatic_angle_rad=bistatic_angle_rad,
            aod_rad=aod_rad,
            aoa_rad=aoa_rad,
            bistatic_range_acceleration_mps2=np.asarray(route_acceleration_mps2, dtype=np.float64),
        )

    @property
    def noise_power_in_band_w(self) -> float:
        r"""Noise in the transmitted band, :math:`k T_0 B F`, W.

        :func:`~radar_forge.propagation.received_power_w` over it is the SNR in that band, before
        compression; a filter matched to the chirp gathers :math:`B T_c` times more.
        """
        return self.receiver.noise_density_w_per_hz * self.transmitter.bandwidth_hz


def range_resolution_m(bandwidth_hz: ArrayLike) -> NDArray[np.float64]:
    r"""Return the monostatic range resolution :math:`c/2B`, m (Richards [1]_, ch. 4)."""
    bandwidth_arr = np.asarray(bandwidth_hz, dtype=np.float64)
    if not np.all((bandwidth_arr > 0.0) & (bandwidth_arr < np.inf)):
        msg = "bandwidth_hz must be strictly positive and finite."
        raise ValueError(msg)
    result: NDArray[np.float64] = SPEED_OF_LIGHT_MPS / (2.0 * bandwidth_arr)
    return result


def _checked_motion(name: str, vector_enu: ArrayLike, n_targets: int) -> NDArray[np.float64]:
    """Return a velocity or acceleration as an array, or raise ``ValueError`` naming it.

    It must be finite, and ``(3,)`` or ``(1, 3)``, shared by every target, or one row per target.
    """
    vector_arr = np.asarray(vector_enu, dtype=np.float64)
    if vector_arr.shape not in ((3,), (1, 3), (n_targets, 3)):
        msg = (
            f"{name} must have shape (3,), (1, 3) or (n_targets, 3) = ({n_targets}, 3); "
            f"got {vector_arr.shape}."
        )
        raise ValueError(msg)
    if not np.all(np.isfinite(vector_arr)):
        msg = f"{name} must be finite; got NaN or infinity."
        raise ValueError(msg)
    return vector_arr


def _slant_range_m(offset_enu_m: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the length of each ENU vector, as ``enu_to_range_azimuth_elevation_rad`` does."""
    result: NDArray[np.float64] = np.sqrt(
        offset_enu_m[..., 0] ** 2 + offset_enu_m[..., 1] ** 2 + offset_enu_m[..., 2] ** 2
    )
    return result


def _direction(
    offset_enu_m: NDArray[np.float64], range_m: NDArray[np.float64], site: Site, origin: Site
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return the unit vector, and (azimuth, elevation) in ``site``'s own frame."""
    offset_site_m = offset_enu_m
    if site != origin:
        origin_axes = enu_axes_in_ecef(origin.latitude_deg, origin.longitude_deg)
        site_axes = enu_axes_in_ecef(site.latitude_deg, site.longitude_deg)
        offset_site_m = offset_enu_m @ (origin_axes @ site_axes.T)
    _, azimuth_rad, elevation_rad = enu_to_range_azimuth_elevation_rad(offset_site_m)
    unit_vector = offset_enu_m / range_m[..., None]
    return unit_vector, np.stack([azimuth_rad, elevation_rad], axis=-1)


def _check_finite(settings: Transmitter | Receiver | Site, *names: str) -> None:
    """Raise ``ValueError`` naming the first of ``names`` whose value is NaN or infinite.

    A value that is not a real number, or a bool, raises ``TypeError``, naming it too.
    """
    for name in names:
        value = getattr(settings, name)
        msg = f"{name} must be a real number; got {value!r}."
        if isinstance(value, bool):
            raise TypeError(msg)
        try:
            is_finite = math.isfinite(value)
        except TypeError as error:
            raise TypeError(msg) from error
        if not is_finite:
            msg = f"{name} must be finite; got {value!r}."
            raise ValueError(msg)


def _check_positive(settings: Transmitter | Receiver, *names: str) -> None:
    """Raise ``ValueError`` naming the first of ``names`` whose value is zero or less."""
    for name in names:
        value = getattr(settings, name)
        if value <= 0.0:
            msg = f"{name} must be strictly positive; got {value!r}."
            raise ValueError(msg)
