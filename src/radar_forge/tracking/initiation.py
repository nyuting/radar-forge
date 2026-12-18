r"""Track initiators: a new track's mean and covariance from one measurement.

:class:`DirectStateInitiator` writes a direct-state measurement's coordinates and their R into the
prior; :class:`SphericalInitiator` writes the mean and covariance of the true ENU position given
a spherical plot (:func:`spherical_to_enu_moments`). Every later update uses the measurement
model itself; converting is allowed only to seed a track.

References
----------
.. [1] Y. Bar-Shalom, X. R. Li and T. Kirubarajan, *Estimation with Applications to Tracking
       and Navigation*, Wiley, 2001.
.. [2] L. Jiao, Q. Pan, Y. Liang and F. Yang, "A nonlinear tracking algorithm with range-rate
       measurements based on unbiased measurement conversion," *Proc. 15th Int. Conf. Inf.
       Fusion (FUSION)*, 2012; arXiv:1412.5524.
.. [3] L. Mo, X. Song, Y. Zhou, Z. K. Sun and Y. Bar-Shalom, "Unbiased converted measurements
       for tracking," *IEEE Trans. Aerosp. Electron. Syst.*, vol. 34, no. 3, pp. 1023-1027,
       1998.
.. [4] Z. Duan, C. Han and X. R. Li, "Comments on 'Unbiased converted measurements for
       tracking'," *IEEE Trans. Aerosp. Electron. Syst.*, vol. 40, no. 4, pp. 1374-1377, 2004.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray

from radar_forge.tracking._linalg import symmetrise
from radar_forge.tracking.measurement import (
    DirectStateMeasurement,
    MeasurementModel,
    SphericalMeasurement,
)
from radar_forge.tracking.motion import check_covariances

__all__ = [
    "DirectStateInitiator",
    "Initiator",
    "Rows",
    "SphericalInitiator",
    "spherical_to_enu_moments",
]

Rows = tuple[NDArray[np.float64], NDArray[np.float64]]


class Initiator(Protocol):
    """Starts tracks from a prior ``(n_state,)``; the re-acquisition reset reads it too."""

    prior_mean: NDArray[np.float64]
    prior_covariance: NDArray[np.float64]

    def initiate(
        self,
        measurements: NDArray[np.float64],
        noise_covariance: NDArray[np.float64],
        model: MeasurementModel,
    ) -> Rows | None:
        """Return a mean and covariance per measurement, or None if ``model`` cannot seed."""
        ...


class _PriorInitiator:
    """A prior, checked once, and the rule for writing measured coordinates into it."""

    def __init__(self, prior_mean: ArrayLike, prior_covariance: ArrayLike) -> None:
        mean = np.array(prior_mean, dtype=np.float64)
        if mean.ndim != 1 or not np.all(np.isfinite(mean)):
            msg = f"prior_mean must be a finite vector; got shape {mean.shape}."
            raise ValueError(msg)
        self.prior_mean = mean
        shape = (len(mean), len(mean))
        self.prior_covariance = check_covariances(prior_covariance, shape, "prior_covariance")

    def _seed(
        self, rows: Sequence[int], values: NDArray[np.float64], blocks: NDArray[np.float64]
    ) -> Rows:
        """Copy the prior per measurement, and replace the measured rows and their block."""
        index = np.asarray(rows, dtype=np.intp)
        # Replacing a block the prior ties to other coordinates would leave cross terms that
        # no longer fit, and the covariance can stop being positive semidefinite.
        if np.any(np.delete(self.prior_covariance[index], index, axis=1) != 0):
            msg = f"the prior ties the measured coordinates {index.tolist()} to the others."
            raise ValueError(msg)
        mean = np.zeros((len(values), len(self.prior_mean))) + self.prior_mean
        covariance = np.zeros((len(values), *self.prior_covariance.shape)) + self.prior_covariance
        mean[:, index] = values
        covariance[:, index[:, None], index[None, :]] = blocks
        return mean, covariance


class DirectStateInitiator(_PriorInitiator):
    """Start a track by writing a direct-state measurement's coordinates and their R into a prior.

    Unmeasured coordinates keep the prior, whose measured block must be uncorrelated with the
    rest. ``seed_names`` copies only those, such as range while a folded rate is untrusted.
    A model that is not a :class:`~radar_forge.tracking.measurement.DirectStateMeasurement` starts
    none.

    References
    ----------
    Bar-Shalom [1], §5.5.
    """

    def __init__(
        self,
        prior_mean: ArrayLike,
        prior_covariance: ArrayLike,
        *,
        seed_names: Sequence[str] | None = None,
    ) -> None:
        super().__init__(prior_mean, prior_covariance)
        self.seed_names = None if seed_names is None else tuple(seed_names)

    def initiate(
        self,
        measurements: NDArray[np.float64],
        noise_covariance: NDArray[np.float64],
        model: MeasurementModel,
    ) -> Rows | None:
        """Return the seeded rows, or None for any other model."""
        if not isinstance(model, DirectStateMeasurement):
            return None
        names = self.seed_names or model.measurement_layout.names
        rows = np.asarray(model.measurement_layout.indices(names))
        blocks = noise_covariance[:, rows[:, None], rows[None, :]]
        return self._seed(model.state_layout.indices(names), measurements[:, rows], blocks)


def _angle_moments(
    angle_rad: NDArray[np.float64], sigma_rad: NDArray[np.float64]
) -> tuple[NDArray[np.float64], ...]:
    """Return E[cos a], E[sin a], E[cos² a], E[sin² a], E[sin a cos a] for a Gaussian angle.

    E[cos a] = λ cos ā with λ = exp(-sigma²/2); the double angle's damping is λ⁴.
    """
    damping, double_damping = np.exp(-(sigma_rad**2) / 2), np.exp(-2 * sigma_rad**2)
    cos_2a = np.cos(2 * angle_rad)
    return (
        damping * np.cos(angle_rad),
        damping * np.sin(angle_rad),
        (1 + double_damping * cos_2a) / 2,
        (1 - double_damping * cos_2a) / 2,
        double_damping * np.sin(2 * angle_rad) / 2,
    )


def spherical_to_enu_moments(
    range_m: ArrayLike,
    azimuth_rad: ArrayLike,
    elevation_rad: ArrayLike,
    sigma_range_m: ArrayLike,
    sigma_azimuth_rad: ArrayLike,
    sigma_elevation_rad: ArrayLike = 0.0,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    r"""Return the mean ENU offset ``(..., 3)`` and covariance of the true position given a plot.

    The true range and angles are taken as Gaussians about the measured ones; with p = r d,
    :math:`E[p] = r_m E[d]` and :math:`\operatorname{cov} p = (r_m^2 + \sigma_r^2) E[d d^T] -
    E[p] E[p]^T`, where :math:`E[\cos a] = \lambda \cos a_m` and λ = exp(-σ²/2). The seed's
    error is then zero-mean given the plot, so this covariance is consistent, and its mean
    squared error is smaller than that of the unbiased conversion, the naive point divided by
    λ per angle. It is not unbiased for a fixed target: averaged over the noise it is the target
    shrunk by λ² per angle, r(1 - λ²) short along the ray, 199 m in the example below (1.4 of
    its standard deviations along the ray) and 14 cm at 20 km with scenario 011's errors.
    Azimuth is clockwise from north; elevation 0 for a 2-D radar.

    >>> position_m, _ = spherical_to_enu_moments(20_000.0, 0.0, 0.0, 10.0, 0.1)
    >>> round(float(position_m[1]), 1)
    19900.2

    References
    ----------
    The mean here is the measurement-conditioned one, λ times the measured point, with its
    covariance: Duan, Han and Li [4] (*unverified*); Jiao, Pan, Liang and Yang [2], eqs.
    (8)-(14), position rows, their bearing from x (*unverified*). The unbiased conversion it
    beats divides by λ instead: Mo et al. [3].
    """
    given = (range_m, azimuth_rad, elevation_rad, sigma_range_m, sigma_azimuth_rad)
    values = np.broadcast_arrays(
        *(np.asarray(v, dtype=np.float64) for v in given),
        np.asarray(sigma_elevation_rad, dtype=np.float64),
    )
    radius_m, azimuth, elevation, sigma_r, sigma_az, sigma_el = values
    if not np.all(np.isfinite(values)) or np.any(radius_m <= 0) or np.any(np.stack(values[3:]) < 0):
        msg = "need finite values, positive ranges and nonnegative standard deviations."
        raise ValueError(msg)
    cos_az, sin_az, cos2_az, sin2_az, sincos_az = _angle_moments(azimuth, sigma_az)
    cos_el, sin_el, cos2_el, sin2_el, sincos_el = _angle_moments(elevation, sigma_el)
    direction = np.stack([cos_el * sin_az, cos_el * cos_az, sin_el], axis=-1)
    # E[d dᵀ]: azimuth and elevation are independent, so each entry factorises.
    rows = [
        [cos2_el * sin2_az, cos2_el * sincos_az, sincos_el * sin_az],
        [cos2_el * sincos_az, cos2_el * cos2_az, sincos_el * cos_az],
        [sincos_el * sin_az, sincos_el * cos_az, sin2_el],
    ]
    second_moment = np.stack([np.stack(row, axis=-1) for row in rows], axis=-2)
    position_m = radius_m[..., None] * direction
    outer = position_m[..., :, None] * position_m[..., None, :]
    covariance_m2 = (radius_m**2 + sigma_r**2)[..., None, None] * second_moment - outer
    return position_m, symmetrise(covariance_m2)


class SphericalInitiator(_PriorInitiator):
    """Start a track at the mean of its position given a spherical plot; the rest keeps the prior.

    Needs a :class:`~radar_forge.tracking.measurement.SphericalMeasurement` model that
    reports range and azimuth, with independent errors; the height keeps the prior when no
    elevation is reported (:func:`spherical_to_enu_moments`). Every later update uses the
    spherical model itself.
    """

    def initiate(
        self,
        measurements: NDArray[np.float64],
        noise_covariance: NDArray[np.float64],
        model: MeasurementModel,
    ) -> Rows | None:
        """Return the converted rows, or None for a model without range and azimuth."""
        if not isinstance(model, SphericalMeasurement) or not (
            {"range_m", "azimuth_rad"} <= set(model.names)
        ):
            return None
        names = [n for n in ("range_m", "azimuth_rad", "elevation_rad") if n in model.names]
        rows = np.asarray(model.measurement_layout.indices(names))
        block = noise_covariance[:, rows[:, None], rows[None, :]]
        if np.any(block != block * np.eye(len(rows))):
            msg = f"the spherical seed needs independent errors in {names}."
            raise ValueError(msg)
        value, sigma = measurements[:, rows], np.sqrt(np.diagonal(block, axis1=1, axis2=2))
        elevation = len(rows) == 3
        position_m, covariance_m2 = spherical_to_enu_moments(
            value[:, 0],
            value[:, 1],
            value[:, 2] if elevation else 0.0,
            sigma[:, 0],
            sigma[:, 1],
            sigma[:, 2] if elevation else 0.0,
        )
        layout = model.state_layout
        axes = [a for a in "xyz" if f"{a}_m" in layout.names and (a != "z" or elevation)]
        enu = np.array(["xyz".index(a) for a in axes])
        return self._seed(
            layout.indices([f"{a}_m" for a in axes]),
            (position_m + model.sensor_enu_m)[:, enu],
            covariance_m2[:, enu[:, None], enu[None, :]],
        )
