r"""The receive array: its geometry, steering vectors, beamformer weights and covariances.

The array frame's x runs along the face, to the right looking out; y is the boresight, from
which an azimuth turns towards +x; z is :math:`x \times y`, up when the boresight is horizontal.
``aoa_rad`` holds a compass azimuth and an elevation at the receive site; ``directions``
holds Cartesian unit vectors (x, y, z) in the array frame. The guide page is
``docs/user-guide/10-the-receive-array.md``.

References
----------
.. [1] H. L. Van Trees, *Optimum Array Processing*, Wiley, 2002.
.. [2] J. Capon, "High-resolution frequency-wavenumber spectrum analysis," *Proc. IEEE*,
       vol. 57, no. 8, pp. 1408-1418, 1969.
.. [3] T.-J. Shan, M. Wax and T. Kailath, "On spatial smoothing for direction-of-arrival
       estimation of coherent signals," *IEEE Trans. Acoust., Speech, Signal Process.*,
       vol. 33, no. 4, pp. 806-811, 1985.
.. [4] S. U. Pillai and B. H. Kwon, "Forward/backward spatial smoothing techniques for coherent
       signal identification," *IEEE Trans. Acoust., Speech, Signal Process.*, vol. 37, no. 1,
       pp. 8-15, 1989.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from radar_forge._validation import count, real, reals
from radar_forge.coordinates import directions_unit, enu_to_range_azimuth_elevation_rad

__all__ = [
    "ArrayGeometry",
    "apply_weights",
    "beam_power",
    "conventional_weights",
    "direction_cosine",
    "enu_to_array_frame",
    "forward_backward_average",
    "is_centro_symmetric",
    "mvdr_weights",
    "offset_direction_cosine",
    "rayleigh_width",
    "sample_covariance",
    "spatial_smoothing",
    "steering_vectors",
    "subarray",
    "uniform_linear_array",
]


@dataclass(frozen=True, eq=False)
class ArrayGeometry:
    """Receive element positions in the array frame, ``(n_rx, 3)``, m, and where the array looks.

    The boresight is a compass azimuth, clockwise from true north, and an elevation tilt.
    """

    element_positions_m: NDArray[np.float64]
    boresight_azimuth_deg: float = 0.0
    boresight_elevation_deg: float = 0.0

    def __post_init__(self) -> None:
        """Reject positions that are not finite ``(n_rx, 3)``, n_rx >= 1, or a non-finite angle."""
        positions = reals("element_positions_m", self.element_positions_m)
        if positions.ndim != 2 or positions.shape[1] != 3 or positions.shape[0] < 1:
            msg = f"element_positions_m must be (n_rx, 3), n_rx >= 1; got {positions.shape}."
            raise ValueError(msg)
        azimuth_deg = real("boresight_azimuth_deg", self.boresight_azimuth_deg)
        elevation_deg = real("boresight_elevation_deg", self.boresight_elevation_deg)
        object.__setattr__(self, "element_positions_m", positions)
        object.__setattr__(self, "boresight_azimuth_deg", azimuth_deg)
        object.__setattr__(self, "boresight_elevation_deg", elevation_deg)

    @property
    def n_rx(self) -> int:
        """Number of receive channels."""
        return int(self.element_positions_m.shape[0])


def uniform_linear_array(
    n_rx: int,
    spacing_wavelengths: float,
    wavelength_m: float,
    *,
    boresight_azimuth_deg: float = 0.0,
    boresight_elevation_deg: float = 0.0,
) -> ArrayGeometry:
    r"""Return ``n_rx`` elements along x, :math:`x_n = (n - (n_{rx}-1)/2)\,d`: phase centre at 0.

    :math:`d` is ``spacing_wavelengths`` times ``wavelength_m``. Centred, its steering vector is
    conjugate centro-symmetric, as :func:`forward_backward_average` needs.
    """
    n_rx = count("n_rx", n_rx)
    spacing_wavelengths = real("spacing_wavelengths", spacing_wavelengths, lower=0.0)
    wavelength_m = real("wavelength_m", wavelength_m, lower=0.0)
    positions_m = np.zeros((n_rx, 3))
    positions_m[:, 0] = (np.arange(n_rx) - (n_rx - 1) / 2.0) * spacing_wavelengths * wavelength_m
    return ArrayGeometry(positions_m, boresight_azimuth_deg, boresight_elevation_deg)


def rayleigh_width(geometry: ArrayGeometry, wavelength_m: float) -> float:
    r"""Return a linear array's Rayleigh width in direction cosine, :math:`\lambda/(n_{rx} d)`.

    :math:`d` is the mean spacing along x, the outermost elements' span over :math:`n_{rx} - 1`, and
    :math:`n_{rx} d` the aperture, each element counting for one spacing: one spacing more than
    that span. On a uniform line the conventional beam's first null lies
    :math:`\lambda/(n_{rx} d)` in :math:`u` from its peak.
    """
    wavelength_m = real("wavelength_m", wavelength_m, lower=0.0)
    if geometry.n_rx < 2:
        msg = "a Rayleigh width needs at least two elements."
        raise ValueError(msg)
    x_m = geometry.element_positions_m[:, 0]
    span_m = float(x_m.max()) - float(x_m.min())
    if not span_m > 0.0:
        msg = f"a Rayleigh width needs elements spread along x; all {geometry.n_rx} are at one x."
        raise ValueError(msg)
    spacing_m = span_m / (geometry.n_rx - 1)
    return wavelength_m / (geometry.n_rx * spacing_m)


def enu_to_array_frame(geometry: ArrayGeometry, directions_enu: ArrayLike) -> NDArray[np.float64]:
    """Rotate vectors ``(n, 3)`` from the receive site's ENU frame into the array frame.

    With the boresight horizontal, a direction's azimuth from boresight is its compass azimuth
    less the boresight's.
    """
    vectors = np.atleast_2d(np.asarray(directions_enu, dtype=np.float64))
    result: NDArray[np.float64] = vectors @ _array_axes(geometry).T
    return result


def _array_axes(geometry: ArrayGeometry) -> NDArray[np.float64]:
    """Return the array frame's x, y and z axes in ENU, as rows.

    x is horizontal, at the boresight's compass azimuth plus 90 degrees. As rows,
    ``enu @ axes.T`` dots an ENU vector with each axis, giving its array-frame components, and
    ``array @ axes`` sums the axes back into ENU.
    """
    boresight_azimuth_rad = np.radians(geometry.boresight_azimuth_deg)
    boresight_elevation_rad = np.radians(geometry.boresight_elevation_deg)
    boresight = directions_unit(boresight_azimuth_rad, boresight_elevation_rad)[0]
    right = np.array([np.cos(boresight_azimuth_rad), -np.sin(boresight_azimuth_rad), 0.0])
    return np.stack([right, boresight, np.cross(right, boresight)])


def direction_cosine(geometry: ArrayGeometry, aoa_rad: ArrayLike) -> NDArray[np.float64]:
    r"""Return the direction cosine :math:`u = \cos\mathrm{el}\,\sin\phi` of ``aoa_rad``, ``(n,)``.

    ``aoa_rad`` is ``(n, 2)``, as ``TargetGeometry.aoa_rad`` holds it; :math:`\phi` and el are
    the azimuth from boresight and the elevation in the array frame. A line along x sees only
    :math:`u`.
    """
    angles = _aoa_rows(aoa_rad)
    in_array = enu_to_array_frame(geometry, directions_unit(angles[:, 0], angles[:, 1]))
    result: NDArray[np.float64] = in_array[:, 0]
    return result


def _aoa_rows(aoa_rad: ArrayLike) -> NDArray[np.float64]:
    """Return ``aoa_rad`` as ``(n, 2)`` finite angles, a ``(2,)`` pair as one row; else raise."""
    angles = np.atleast_2d(reals("aoa_rad", aoa_rad))
    if angles.ndim != 2 or angles.shape[1] != 2:
        msg = f"aoa_rad must be (2,) or (n, 2), azimuth and elevation; got shape {angles.shape}."
        raise ValueError(msg)
    return angles


# A unit vector's array-frame y, or the 1 - u_x^2 - u_z^2 left for y^2, may round this far
# below 0 and still count as in the face.
_FACE_TOLERANCE = 1e-12


def offset_direction_cosine(
    geometry: ArrayGeometry, aoa_rad: ArrayLike, offset: float
) -> NDArray[np.float64]:
    r"""Return ``aoa_rad`` ``(n, 2)`` moved by ``offset`` in the direction cosine :math:`u`.

    Angles in and out are as :func:`direction_cosine` takes them. In the array frame x moves by
    ``offset``, z (the sine of the elevation there) is kept, and y is what the unit norm leaves,
    in front of the array. A non-finite angle or offset, a direction behind the face (array-frame
    y < 0), or a move out of the visible region, :math:`u^2 + \hat u_z^2 > 1`, raises
    ``ValueError``; each test lets round-off of up to 1e-12 through, so the face itself stays.
    The angles returned are those of
    :func:`~radar_forge.coordinates.enu_to_range_azimuth_elevation_rad`: the compass azimuth in
    :math:`[0, 2\pi)`, the elevation by :math:`\mathrm{atan2}`.
    """
    angles = _aoa_rows(aoa_rad)
    offset = real("offset", offset)
    in_array = enu_to_array_frame(geometry, directions_unit(angles[:, 0], angles[:, 1]))
    # The tolerance lets an endfire direction through, whose y rounds to about -1e-16.
    behind = in_array[:, 1] < -_FACE_TOLERANCE
    if np.any(behind):
        msg = (
            f"aoa_rad must lie in front of the array (array-frame y >= 0); row "
            f"{int(np.argmax(behind))} is behind the array, y = {in_array[behind][0, 1]:.3g}."
        )
        raise ValueError(msg)
    u_x, u_z = in_array[:, 0] + offset, in_array[:, 2]
    u_y_squared = 1.0 - u_x**2 - u_z**2
    if not np.all(u_y_squared >= -_FACE_TOLERANCE):
        msg = f"an offset of {offset} in direction cosine leaves the visible region."
        raise ValueError(msg)
    # Within the tolerance a negative y^2 is round-off of a direction in the face: y is 0.
    u_y = np.sqrt(np.maximum(u_y_squared, 0.0))
    moved_enu = np.stack([u_x, u_y, u_z], axis=-1) @ _array_axes(geometry)
    _, azimuth_rad, elevation_rad = enu_to_range_azimuth_elevation_rad(moved_enu)
    result: NDArray[np.float64] = np.stack([azimuth_rad, elevation_rad], axis=-1)
    return result


def steering_vectors(
    geometry: ArrayGeometry, directions: ArrayLike, wavelength_m: float
) -> NDArray[np.complex128]:
    r"""Return :math:`a_n(\hat u) = e^{+j2\pi p_n\cdot\hat u/\lambda}`, ``(n_rx, n_directions)``.

    ``directions`` is ``(n_directions, 3)`` unit vectors in the array frame, their norm not
    checked, and :math:`p_n` is element n's position; ``wavelength_m`` is finite and above 0.
    An element nearer the source has the shorter path, so against
    :func:`~radar_forge.propagation.propagation_phase_rad`'s :math:`-2\pi R_b/\lambda` it leads.
    Unnormalised, :math:`\|\mathbf a\|^2 = n_{rx}`; broadside, every element in the face (y = 0)
    is 1 (Van Trees [1]_, ch. 2, arrays and spatial filters).

    Examples
    --------
    30 degrees right of boresight, the element at larger x leads by :math:`\pi/2`:

    >>> ula = uniform_linear_array(2, 0.5, 0.03)
    >>> np.angle(steering_vectors(ula, directions_unit(np.pi / 6, 0.0), 0.03)[:, 0]) / np.pi
    array([-0.25,  0.25])
    """
    wavelength_m = real("wavelength_m", wavelength_m, lower=0.0)
    unit = np.atleast_2d(reals("directions", directions))
    if unit.ndim != 2 or unit.shape[1] != 3:
        msg = f"directions must be (3,) or (n_directions, 3); got shape {unit.shape}."
        raise ValueError(msg)
    phase_rad = 2.0 * np.pi * (geometry.element_positions_m @ unit.T) / wavelength_m
    result: NDArray[np.complex128] = np.exp(1j * phase_rad)
    return result


def conventional_weights(steering: ArrayLike) -> NDArray[np.complex128]:
    r"""Return the conventional (Bartlett) weights, :math:`\mathbf a/(\mathbf a^H\mathbf a)`.

    Column by column; distortionless, :math:`\mathbf w^H\mathbf a = 1`. On white noise of
    :math:`P_n` a channel, a steering vector's beam puts out :math:`P_n/n_{rx}` (Van Trees [1]_,
    ch. 2, arrays and spatial filters).
    """
    a = np.asarray(steering, dtype=np.complex128)
    result: NDArray[np.complex128] = a / np.sum(np.abs(a) ** 2, axis=0)
    return result


def mvdr_weights(
    covariance: ArrayLike, steering: ArrayLike, *, diagonal_loading_w: float = 0.0
) -> NDArray[np.complex128]:
    r"""Return Capon's weights :math:`\mathbf R^{-1}\mathbf a/(\mathbf a^H\mathbf R^{-1}\mathbf a)`.

    Column by column; distortionless, :math:`\mathbf w^H\mathbf a = 1`, with the least output
    power :math:`\mathbf w^H\mathbf R\mathbf w` of the loaded :math:`\mathbf R` (Capon [2]_,
    eqs. (18)-(20)).
    ``diagonal_loading_w``, W like the covariance, is added to each diagonal entry of
    :math:`\mathbf R`: an absolute amount, not a fraction of it, finite and at least 0.
    """
    loading_w = real("diagonal_loading_w", diagonal_loading_w, lower=0.0, lower_closed=True)
    a = _channel_rows("steering", steering)
    r = _square_covariance(covariance, a.shape[0], "the steering vectors' rows")
    loaded = r + loading_w * np.eye(r.shape[0])
    r_inverse_a = np.linalg.solve(loaded, a)
    result: NDArray[np.complex128] = r_inverse_a / np.sum(a.conj() * r_inverse_a, axis=0)
    return result


def apply_weights(weights: ArrayLike, cube: ArrayLike, *, axis: int = -1) -> NDArray[np.complex128]:
    r"""Return :math:`y = \mathbf w^H\mathbf x` along the channel ``axis`` of ``cube``.

    Weights ``(n_rx,)`` remove that axis; ``(n_rx, n_beams)`` put a beam axis last, so a cube
    ``(n_doppler_bins, n_range_bins, n_rx)`` gives ``(n_doppler_bins, n_range_bins, n_beams)``.
    The weight functions return weights and never apply them.
    """
    channels_last = np.moveaxis(np.asarray(cube, dtype=np.complex128), axis, -1)
    w = np.asarray(weights, dtype=np.complex128)
    result: NDArray[np.complex128] = channels_last @ w.conj()
    return result


def beam_power(weights: ArrayLike, covariance: ArrayLike) -> NDArray[np.float64]:
    r"""Return each beam's output power :math:`\mathbf w^H\mathbf R\mathbf w`, W.

    ``(n_beams,)`` for weights ``(n_rx, n_beams)``, a scalar for ``(n_rx,)``.
    """
    w = _channel_rows("weights", weights)
    r = _square_covariance(covariance, w.shape[0], "the weights' rows")
    result: NDArray[np.float64] = np.real(np.sum(w.conj() * (r @ w), axis=0))
    return result


def _channel_rows(name: str, values: ArrayLike) -> NDArray[np.complex128]:
    """Return ``values`` as a complex ``(n_rx,)`` or ``(n_rx, n_columns)`` array; else raise."""
    array = np.asarray(values, dtype=np.complex128)
    if array.ndim not in (1, 2) or array.shape[0] < 1:
        msg = f"{name} must be (n_rx,) or (n_rx, n_columns), n_rx >= 1; got shape {array.shape}."
        raise ValueError(msg)
    return array


def _square_covariance(
    covariance: ArrayLike, n_rx: int | None = None, n_rx_from: str = ""
) -> NDArray[np.complex128]:
    """Return ``covariance`` as one complex ``(n_rx, n_rx)`` matrix, n_rx >= 1; else raise.

    ``n_rx_from`` says where a given ``n_rx`` comes from, for the message.
    """
    r = np.asarray(covariance, dtype=np.complex128)
    square = r.ndim == 2 and r.shape[0] == r.shape[1] and r.shape[0] >= 1
    if not (square and n_rx in (None, r.shape[0])):
        size = "(n_rx, n_rx), n_rx >= 1" if n_rx is None else f"({n_rx}, {n_rx}), from {n_rx_from}"
        msg = f"covariance must be one square matrix, {size}; got shape {r.shape}."
        raise ValueError(msg)
    return r


def sample_covariance(snapshots: ArrayLike) -> NDArray[np.complex128]:
    r"""Return the sample covariance of snapshots ``(n_snapshots, n_rx)``, no mean removed.

    :math:`\hat{\mathbf R} = \frac1M\sum_m \mathbf x_m\mathbf x_m^H = \mathbf X^T\mathbf X^*/M`,
    with :math:`M` the number of snapshots and row :math:`m` of :math:`\mathbf X` snapshot
    :math:`\mathbf x_m`.
    """
    x = np.atleast_2d(np.asarray(snapshots, dtype=np.complex128))
    if x.ndim != 2 or x.shape[0] < 1 or x.shape[1] < 1:
        msg = f"snapshots must be (n_snapshots, n_rx), both >= 1; got shape {x.shape}."
        raise ValueError(msg)
    result: NDArray[np.complex128] = x.T @ x.conj() / x.shape[0]
    return result


def spatial_smoothing(covariance: ArrayLike, n_subarray_elements: int) -> NDArray[np.complex128]:
    r"""Return :math:`\frac1K\sum_{k=0}^{K-1}\mathbf R[k:k+L,\,k:k+L]`, the mean subarray block.

    :math:`L` is ``n_subarray_elements`` and :math:`K = n_{rx} - L + 1` the number of subarrays.
    Two echoes in one range-Doppler cell are coherent, their covariance of rank one; each subarray
    sees them at its own relative phase, so the mean decorrelates the pair once :math:`K \ge 2`.
    The result belongs to :func:`subarray`: a covariance with its steering vectors, resolving at
    :math:`\lambda/(L d)` (Shan, Wax and Kailath [3]_).
    """
    n_subarray_elements = count("n_subarray_elements", n_subarray_elements)
    r = _square_covariance(covariance)
    n_rx = r.shape[0]
    if not 1 <= n_subarray_elements <= n_rx:
        msg = f"n_subarray_elements must lie in [1, {n_rx}]; got {n_subarray_elements}."
        raise ValueError(msg)
    n_subarrays = n_rx - n_subarray_elements + 1
    # Row k lists subarray k's elements, k to k + L - 1, so blocks[k] is R[k:k+L, k:k+L].
    element_indices = np.arange(n_subarrays)[:, None] + np.arange(n_subarray_elements)
    blocks = r[element_indices[:, :, None], element_indices[:, None, :]]
    result: NDArray[np.complex128] = blocks.mean(axis=0)
    return result


def subarray(geometry: ArrayGeometry, n_elements: int) -> ArrayGeometry:
    """Return the first ``n_elements``, moved onto their own phase centre.

    A uniform line's subarrays are shifts of one another, so :func:`spatial_smoothing`'s result
    is a covariance with this one's steering vectors; centring keeps them conjugate
    centro-symmetric.
    """
    n_elements = count("n_elements", n_elements)
    if not 1 <= n_elements <= geometry.n_rx:
        msg = f"n_elements must lie in [1, {geometry.n_rx}]; got {n_elements}."
        raise ValueError(msg)
    positions_m = geometry.element_positions_m[:n_elements]
    return ArrayGeometry(
        positions_m - positions_m.mean(axis=0),
        geometry.boresight_azimuth_deg,
        geometry.boresight_elevation_deg,
    )


# Mirror pairs must sum to zero within this fraction of max(largest |coordinate|, 1 m), so
# within 1 nm for an array inside 1 m.
_SYMMETRY_TOLERANCE = 1e-9


def is_centro_symmetric(geometry: ArrayGeometry) -> bool:
    """Return whether element ``n`` mirrors element ``n_rx - 1 - n`` through the origin."""
    positions_m = geometry.element_positions_m
    scale_m = max(float(np.max(np.abs(positions_m))), 1.0)
    mirror_sum_m = positions_m + positions_m[::-1]
    return bool(np.all(np.abs(mirror_sum_m) <= _SYMMETRY_TOLERANCE * scale_m))


def forward_backward_average(
    covariance: ArrayLike, geometry: ArrayGeometry
) -> NDArray[np.complex128]:
    r"""Return :math:`\tfrac12(\mathbf R + J\mathbf R^*J)`, :math:`J` the exchange matrix.

    A centro-symmetric array's steering vector satisfies :math:`J\mathbf a^* = \mathbf a`, so the
    backward array sees the same sources at conjugated phases: the average decorrelates a pair
    unless their relative phase at the phase centre is 0 or :math:`\pi` (Pillai and Kwon [4]_).
    ``geometry`` is the array the covariance belongs to, a :func:`subarray` after smoothing.
    """
    r = _square_covariance(covariance, geometry.n_rx, "the geometry's elements")
    if not is_centro_symmetric(geometry):
        msg = (
            "forward-backward averaging needs a centro-symmetric array, element n mirroring "
            "element n_rx - 1 - n through the origin; this geometry is not."
        )
        raise ValueError(msg)
    backward = r[::-1, ::-1].conj()
    result: NDArray[np.complex128] = 0.5 * (r + backward)
    return result
