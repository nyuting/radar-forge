r"""The Gaussian filter over a bank of tracks: the KF, EKF and UKF written once.

A track is a row of a :class:`~radar_forge.tracking.bank.TrackBank`. :func:`predict` moves every
row; :func:`innovate` pairs every row with every measurement of a scan, ``(n_tracks, n_meas)``
innovations from one batched Cholesky factorisation, no loop over pairs; :func:`update` is the one
correction core, and :func:`update_weighted` the same core over a probabilistic association (PDA,
JPDA). The filters differ only in their :class:`Linearisation` [2]: :class:`TaylorLinearisation` (KF
on linear models, EKF otherwise) or :class:`UnscentedTransform` (UKF). Nothing asks which one it
holds; the core only asks whether H exists. An IMM bank also carries each mode's estimate and
probability, which :mod:`~radar_forge.tracking.imm` moves and corrects.

References
----------
.. [1] Y. Bar-Shalom, X. R. Li and T. Kirubarajan, *Estimation with Applications to Tracking
       and Navigation*, Wiley, 2001.
.. [2] S. Särkkä, *Bayesian Filtering and Smoothing*, Cambridge University Press, 2013.
.. [3] E. A. Wan and R. van der Merwe, "The unscented Kalman filter for nonlinear estimation,"
       *Proc. IEEE Adaptive Systems for Signal Processing, Communications, and Control
       Symposium*, 2000, pp. 153-158.
.. [4] Y. Bar-Shalom, F. Daum and J. Huang, "The probabilistic data association filter,"
       *IEEE Control Syst. Mag.*, vol. 29, no. 6, pp. 82-100, 2009.
.. [5] S. J. Julier, "The scaled unscented transformation," *Proc. American Control
       Conference*, 2002, pp. 4555-4559.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cache
from typing import Any, Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray

from radar_forge.tracking._linalg import symmetrise
from radar_forge.tracking.bank import TrackBank
from radar_forge.tracking.measurement import MeasurementModel
from radar_forge.tracking.motion import CoordinateLayout, MotionModel

__all__ = [
    "Innovation",
    "Linearisation",
    "MeasurementMoments",
    "TaylorLinearisation",
    "UnscentedTransform",
    "innovate",
    "predict",
    "update",
    "update_weighted",
]


def _transpose(matrix: NDArray[Any]) -> NDArray[Any]:
    """Swap the last two axes of a stack of matrices."""
    return np.swapaxes(matrix, -1, -2)


@dataclass(frozen=True, eq=False)
class MeasurementMoments:
    r"""What a linearisation says each row should measure.

    ``predicted_measurement`` :math:`\hat{z}` is ``(n_tracks, m)``, ``cross_covariance``
    :math:`P_{xz}` ``(n_tracks, n_state, m)``, ``predicted_measurement_covariance``
    :math:`H P H^T` ``(n_tracks, m, m)``, S without R; ``measurement_matrix`` is H
    ``(n_tracks, m, n_state)``, or None for a linearisation without one.
    """

    predicted_measurement: NDArray[np.float64]
    cross_covariance: NDArray[np.float64]
    predicted_measurement_covariance: NDArray[np.float64]
    measurement_matrix: NDArray[np.float64] | None = None


class Linearisation(Protocol):
    """How a Gaussian filter carries every row's mean and covariance through a function."""

    def predict(
        self, motion: MotionModel, bank: TrackBank, dt_s: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return predicted means ``(n_tracks, n)`` and covariances ``(n_tracks, n, n)``."""
        ...

    def measure(self, model: MeasurementModel, bank: TrackBank) -> MeasurementMoments:
        """Return the moments of the measurement each row should produce."""
        ...


@dataclass(frozen=True)
class TaylorLinearisation:
    r"""First-order Taylor: the KF on linear models, the EKF otherwise.

    With F and H the Jacobians at the mean this is the textbook filter line for line:
    :math:`\hat{x}^- = F \hat{x}`, :math:`P^- = F P F^T + Q`, :math:`P_{xz} = P^- H^T`,
    :math:`S - R = H P^- H^T`. The mean goes through the motion model, :math:`f(\hat{x})`,
    and the covariance through its Jacobian F; on a linear model f(x̂) is F x̂ to the bit. It
    hands H to the correction core, which then takes the Joseph form.

    References
    ----------
    Bar-Shalom [1], §5.2.4 (KF) and §10.3 (EKF).
    """

    def predict(
        self, motion: MotionModel, bank: TrackBank, dt_s: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        r"""Return :math:`f(\hat{x})` and :math:`F P F^T + Q` for every row."""
        transition = motion.jacobian(bank.mean, dt_s)
        noise = motion.process_noise(bank.mean, dt_s)
        mean = bank.state_layout.wrap(motion.transition(bank.mean, dt_s))
        return mean, symmetrise(transition @ bank.covariance @ _transpose(transition) + noise)

    def measure(self, model: MeasurementModel, bank: TrackBank) -> MeasurementMoments:
        r"""Return :math:`h(\hat{x})`, :math:`P H^T`, :math:`H P H^T` and H for every row."""
        matrix = model.jacobian(bank.mean)
        cross = bank.covariance @ _transpose(matrix)
        return MeasurementMoments(
            model.predicted_measurement(bank.mean), cross, matrix @ cross, matrix
        )


@cache
def _unscented_weights(
    alpha: float, beta: float, kappa: float, n_state: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return read-only mean and covariance weights, computed once per setting and size."""
    scale = alpha**2 * (n_state + kappa)
    if scale <= 0:
        msg = f"n_state + kappa must be positive; got {n_state + kappa}."
        raise ValueError(msg)
    mean_weights = np.full(2 * n_state + 1, 1 / (2 * scale))
    mean_weights[0] = 1 - n_state / scale
    covariance_weights = mean_weights.copy()
    covariance_weights[0] += 1 - alpha**2 + beta
    if covariance_weights[0] < 0:
        msg = (
            f"alpha={alpha}, beta={beta}, kappa={kappa} give the centre point a negative "
            f"covariance weight at n_state={n_state}; P - K S Kᵀ stays positive semidefinite "
            "only when every covariance weight is nonnegative. Use alpha nearer 1."
        )
        raise ValueError(msg)
    mean_weights.setflags(write=False)
    covariance_weights.setflags(write=False)
    return mean_weights, covariance_weights


@dataclass(frozen=True)
class UnscentedTransform:
    r"""The scaled unscented transform [5], the UKF's linearisation; points ``(n_tracks, 2n+1, n)``.

    :math:`\chi_{\pm i} = \hat{x} \pm \sqrt{c} L_i`, :math:`c = \alpha^2 (n + \kappa)`, with
    weights :math:`W^{(m)}_0 = 1 - n/c`, :math:`W^{(c)}_0 = W^{(m)}_0 + 1 - \alpha^2 + \beta`,
    :math:`W_i = 1/(2c)`, cached per size. Without H the core uses :math:`P^- - K S K^T`, the
    Schur complement of S, positive semidefinite only when every covariance weight is; so
    :math:`W^{(c)}_0 < 0` is refused, including the small :math:`\alpha` of [3] §3. Means are
    offsets from the centre point through the layout, so an azimuth wrap averages the short
    way. On linear models the ± pairs cancel and the centre deviation is zero, so the moments
    are the KF's for any accepted weights.

    >>> UnscentedTransform().weights(2)
    (array([0.  , 0.25, 0.25, 0.25, 0.25]), array([2.  , 0.25, 0.25, 0.25, 0.25]))

    References
    ----------
    Julier [5] (the scaled points and weights); Wan and van der Merwe [3], §3; Särkkä [2], ch. 5.
    """

    alpha: float = 1.0
    beta: float = 2.0
    kappa: float = 0.0

    def __post_init__(self) -> None:
        """Check the settings that do not depend on the state size."""
        finite = np.all(np.isfinite([self.alpha, self.beta, self.kappa]))
        if not (finite and self.alpha > 0 and self.beta >= 0):
            msg = f"need finite alpha > 0 and beta >= 0; got {self.alpha}, {self.beta}."
            raise ValueError(msg)

    def weights(self, n_state: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return the read-only mean and covariance weights, each ``(2 n_state + 1,)``."""
        return _unscented_weights(self.alpha, self.beta, self.kappa, n_state)

    def sigma_points(self, bank: TrackBank) -> NDArray[np.float64]:
        """Return every row's sigma points, ``(n_tracks, 2 n_state + 1, n_state)``."""
        n_state = bank.state_layout.dimension
        # The weights refuse n + kappa <= 0, which would put every sigma point on the mean.
        self.weights(n_state)
        # Row i of Lᵀ is column i of L, so each row of the offsets is one spread direction.
        root = _transpose(np.linalg.cholesky(bank.covariance))
        offsets = np.sqrt(self.alpha**2 * (n_state + self.kappa)) * root
        deviations = np.concatenate([np.zeros_like(offsets[:, :1]), offsets, -offsets], axis=1)
        return bank.state_layout.wrap(bank.mean[:, None, :] + deviations)

    def _moments(
        self, points: NDArray[np.float64], layout: CoordinateLayout
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return the weighted mean about the centre point, and each point's deviation."""
        mean_weights, _ = self.weights((points.shape[1] - 1) // 2)
        centre = points[:, :1, :]
        mean = layout.wrap(centre[:, 0] + mean_weights @ layout.residual(points, centre))
        return mean, layout.residual(points, mean[:, None, :])

    def predict(
        self, motion: MotionModel, bank: TrackBank, dt_s: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return the weighted mean and covariance of the moved points, plus Q."""
        _, covariance_weights = self.weights(bank.state_layout.dimension)
        moved = motion.transition(self.sigma_points(bank), dt_s[:, None])
        mean, deviation = self._moments(moved, bank.state_layout)
        spread = np.einsum("k,tki,tkj->tij", covariance_weights, deviation, deviation)
        return mean, symmetrise(spread + motion.process_noise(bank.mean, dt_s))

    def measure(self, model: MeasurementModel, bank: TrackBank) -> MeasurementMoments:
        r"""Return :math:`\hat{z}`, :math:`P_{xz}` and S without R from the pushed points."""
        _, covariance_weights = self.weights(bank.state_layout.dimension)
        points = self.sigma_points(bank)
        predicted, dz = self._moments(model.predicted_measurement(points), model.measurement_layout)
        dx = bank.state_layout.residual(points, bank.mean[:, None, :])
        cross = np.einsum("k,tki,tkj->tij", covariance_weights, dx, dz)
        spread = np.einsum("k,tki,tkj->tij", covariance_weights, dz, dz)
        return MeasurementMoments(predicted, cross, symmetrise(spread))


def predict(
    bank: TrackBank, motion: MotionModel, linearisation: Linearisation, time_s: float
) -> TrackBank:
    """Return every row predicted to ``time_s``, each by its own step; none may be later."""
    dt_s = time_s - bank.time_s
    mean, covariance = linearisation.predict(motion, bank, dt_s)
    return replace(bank, mean=mean, covariance=covariance, time_s=np.full_like(dt_s, time_s))


@dataclass(frozen=True, eq=False)
class Innovation:
    r"""Every row scored against every measurement of a scan.

    ``innovation`` :math:`\nu` is ``(n_tracks, n_meas, m)``, short way round;
    ``innovation_covariance`` S ``(n_tracks, n_meas, m, m)``, since each measurement has its
    own R; ``nis``, the normalised innovation squared :math:`\nu^T S^{-1} \nu`, and
    ``log_likelihood`` ``(n_tracks, n_meas)``; ``measurement_noise`` R ``(n_meas, m, m)``.
    The gate compares ``nis`` with a χ² threshold
    (:func:`~radar_forge.tracking.association.gate`).

    References
    ----------
    Bar-Shalom [1], §5.2.4 (the innovation and its covariance) and §5.2.6 (likelihood).
    """

    innovation: NDArray[np.float64]
    innovation_covariance: NDArray[np.float64]
    nis: NDArray[np.float64]
    log_likelihood: NDArray[np.float64]
    moments: MeasurementMoments
    measurement_noise: NDArray[np.float64]

    def take(self, rows: ArrayLike) -> Innovation:
        """Return the scoring of the bank rows at the indices ``rows``, in that order."""
        index = np.asarray(rows, dtype=np.intp)
        m = self.moments
        moments = MeasurementMoments(
            m.predicted_measurement[index],
            m.cross_covariance[index],
            m.predicted_measurement_covariance[index],
            None if m.measurement_matrix is None else m.measurement_matrix[index],
        )
        return Innovation(
            self.innovation[index],
            self.innovation_covariance[index],
            self.nis[index],
            self.log_likelihood[index],
            moments,
            self.measurement_noise,
        )


def innovate(
    bank: TrackBank,
    model: MeasurementModel,
    linearisation: Linearisation,
    measurements: ArrayLike,
    noise_covariance: ArrayLike,
) -> Innovation:
    r"""Score every row against every measurement ``(n_meas, m)``, all pairs at once.

    One Cholesky factor per pair, :math:`L L^T = S`; the whitened :math:`w = L^{-1} \nu` gives
    :math:`d^2 = w^T w` and :math:`\ln|S| = 2 \sum \ln L_{ii}`, so :math:`S^{-1}` is never
    formed. ``noise_covariance`` is ``(n_meas, m, m)``, or one ``(m, m)`` for all. Cost
    O(n_tracks n_meas m³).

    References
    ----------
    Bar-Shalom [1], §5.2.6 (likelihood) and §5.4.2 (NIS).
    """
    measurements = np.asarray(measurements, dtype=np.float64)
    n_meas, size = measurements.shape
    # A shared R becomes a read-only view per measurement, so every pair indexes its R alike.
    noise = np.broadcast_to(np.asarray(noise_covariance, dtype=np.float64), (n_meas, size, size))
    moments = linearisation.measure(model, bank)
    innovation = model.measurement_layout.residual(
        measurements[None, :, :], moments.predicted_measurement[:, None, :]
    )
    covariance = symmetrise(moments.predicted_measurement_covariance[:, None] + noise[None])
    root = np.linalg.cholesky(covariance)
    whitened = np.linalg.solve(root, innovation[..., None])[..., 0]
    nis = np.sum(whitened**2, axis=-1)
    log_determinant = 2 * np.sum(np.log(np.diagonal(root, axis1=-2, axis2=-1)), axis=-1)
    log_likelihood = -0.5 * (size * np.log(2 * np.pi) + log_determinant + nis)
    return Innovation(innovation, covariance, nis, log_likelihood, moments, noise)


def update(
    bank: TrackBank,
    innovation: Innovation,
    assigned: ArrayLike,
) -> TrackBank:
    r"""Correct each row with its measurement ``assigned`` ``(n_tracks,)``, -1 for none.

    :math:`K = P_{xz} S^{-1}` by solving, never inverting; the mean wraps by the *state*
    layout. With H (KF, EKF) the covariance is the Joseph form :math:`(I - K H) P^- (I -
    K H)^T + K R K^T`, positive semidefinite for any K; without H (UKF) it is :math:`P^- - K S
    K^T`. At the optimal gain the two are equal and differ only in roundoff.

    References
    ----------
    Bar-Shalom [1], §5.2.4; Särkkä [2], ch. 6.
    """
    choice = np.asarray(assigned, dtype=np.intp)
    rows = np.flatnonzero(choice >= 0)
    step, posterior = _correct(bank, innovation, rows, choice[rows])
    mean, full_covariance = bank.mean.copy(), bank.covariance.copy()
    mean[rows] = bank.state_layout.wrap(bank.mean[rows] + step)
    full_covariance[rows] = symmetrise(posterior)
    return replace(bank, mean=mean, covariance=full_covariance)


def _correct(
    bank: TrackBank, innovation: Innovation, rows: NDArray[np.intp], cols: NDArray[np.intp]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return the Kalman step (gain times innovation) and posterior covariance of each pair."""
    covariance = innovation.innovation_covariance[rows, cols]
    cross = innovation.moments.cross_covariance[rows]
    gain = _transpose(np.linalg.solve(covariance, _transpose(cross)))
    prior = bank.covariance[rows]
    matrix = innovation.moments.measurement_matrix
    if matrix is None:
        posterior = prior - gain @ covariance @ _transpose(gain)
    else:
        spread = np.eye(bank.state_layout.dimension) - gain @ matrix[rows]
        noise = innovation.measurement_noise[cols]
        posterior = spread @ prior @ _transpose(spread) + gain @ noise @ _transpose(gain)
    step = (gain @ innovation.innovation[rows, cols][..., None])[..., 0]
    return step, posterior


def update_weighted(bank: TrackBank, innovation: Innovation, weights: ArrayLike) -> TrackBank:
    r"""Correct each row with every measurement at once, by association weights.

    ``weights`` is ``(n_tracks, n_meas + 1)``, rows summing to one, the last column the
    probability that none is the target's. Each weighted pair is corrected by the core of
    :func:`update`, and the row becomes the moments of that mixture: :math:`\hat{x} = \hat{x}^-
    + \sum_j \beta_j K_j \nu_j`, :math:`P = \beta_0 P^- + \sum_j \beta_j (P_j + s_j s_j^T) -
    \bar{s} \bar{s}^T` with :math:`s_j = K_j \nu_j`. With one R for every measurement this is
    the PDA update, :math:`\beta_0 P^- + (1 - \beta_0) P^c + K (\sum_j \beta_j \nu_j \nu_j^T -
    \bar{\nu} \bar{\nu}^T) K^T`; with a one-hot row, the Kalman update.

    References
    ----------
    Bar-Shalom, Daum and Huang [4], the PDAF state and covariance update.
    """
    beta = np.asarray(weights, dtype=np.float64)
    rows, cols = np.nonzero(beta[:, :-1] > 0)
    step, posterior = _correct(bank, innovation, rows, cols)
    weight = beta[rows, cols]
    shift = np.zeros_like(bank.mean)
    np.add.at(shift, rows, weight[:, None] * step)
    outer = posterior + step[:, :, None] * step[:, None, :]
    covariance = beta[:, -1, None, None] * bank.covariance
    np.add.at(covariance, rows, weight[:, None, None] * outer)
    covariance -= shift[:, :, None] * shift[:, None, :]
    mean = bank.state_layout.wrap(bank.mean + shift)
    return replace(bank, mean=mean, covariance=symmetrise(covariance))
