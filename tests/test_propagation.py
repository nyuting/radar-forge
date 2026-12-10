"""Tests for propagation paths, the range equation, and point targets.

Ground truth is analytic: the transit time over the route, the Doppler sign of
the repo-wide convention (rate positive receding, Doppler positive closing),
the radar range equation in both forms, and the moments and distributions of
the Swerling models.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable

import numpy as np
import pytest
from scipy import stats

from radar_forge.constants import SPEED_OF_LIGHT_MPS
from radar_forge.propagation import (
    PointTarget,
    PropagationPaths,
    bistatic_range_from_delay_m,
    bistatic_range_rate_from_doppler_mps,
    dbsm_to_m2,
    doppler_rate_hzps,
    doppler_shift_hz,
    leakage_paths,
    line_of_sight_paths,
    m2_to_dbsm,
    path_amplitude_linear,
    propagation_delay_s,
    propagation_phase_rad,
    received_power_w,
    static_clutter_paths,
    swerling_rcs_m2,
    wavenumber_radpm,
)
from radar_forge.radar import Radar, Receiver, Site, TargetGeometry, Transmitter

DUKE = Site(36.00250, -78.94100, 60.0)
RDU = Site(35.87750, -78.78750, 25.0)
S1_RADAR = Radar(
    Transmitter(9.8e9, 2.0e6, 100.0, 30.0, 1.0e-3, 1.0e3), Receiver(1.0e6, 30.0, 3.0), DUKE
)
S1_PAIR = Radar(S1_RADAR.transmitter, S1_RADAR.receiver, tx_site=RDU, rx_site=DUKE)
WAVELENGTH_M = S1_RADAR.wavelength_m

# A nominal 77 GHz automotive front end, with the receive gain 3 dB below the
# transmit gain so that a formula squaring one gain cannot pass.
NOMINAL = {
    "transmit_power_w": 0.01,
    "gain_tx_linear": 10 ** (15.0 / 10.0),
    "gain_rx_linear": 10 ** (12.0 / 10.0),
    "wavelength_m": 3.896e-3,
    "rcs_m2": 10 ** (5.0 / 10.0),
}


def _bistatic_geometry(range_tx_m: float, range_rx_m: float, rate_mps: float) -> TargetGeometry:
    """A one-target bistatic geometry with distinct departure and arrival angles."""
    return TargetGeometry(
        range_tx_m=np.array([range_tx_m]),
        range_rx_m=np.array([range_rx_m]),
        bistatic_range_m=np.array([range_tx_m + range_rx_m]),
        bistatic_range_rate_mps=np.array([rate_mps]),
        bistatic_angle_rad=np.array([1.0]),
        aod_rad=np.array([[0.5, 0.1]]),
        aoa_rad=np.array([[3.6, 0.2]]),
    )


class TestPathRelations:
    def test_delay_is_the_route_at_the_speed_of_light(self) -> None:
        np.testing.assert_allclose(propagation_delay_s(27.0e3), 27.0e3 / 299_792_458.0, rtol=1e-15)

    def test_one_microsecond_of_delay_is_c_times_a_microsecond_of_route(self) -> None:
        np.testing.assert_allclose(bistatic_range_from_delay_m([0.0, 1.0e-6]), [0.0, 299.792458])
        np.testing.assert_allclose(
            bistatic_range_from_delay_m(propagation_delay_s(27.0e3)), 27.0e3, rtol=1e-15
        )

    def test_the_wavenumber_turns_one_wavelength_into_two_pi(self) -> None:
        wavenumber = wavenumber_radpm(S1_RADAR.transmitter.carrier_frequency_hz)
        np.testing.assert_allclose(wavenumber * WAVELENGTH_M, 2.0 * np.pi, rtol=1e-15)
        np.testing.assert_allclose(
            -wavenumber * 5.0 * WAVELENGTH_M,
            propagation_phase_rad(5.0 * WAVELENGTH_M, WAVELENGTH_M),
            rtol=1e-15,
        )

    def test_one_wavelength_of_route_is_one_cycle_of_lag(self) -> None:
        np.testing.assert_allclose(
            propagation_phase_rad(3.0 * WAVELENGTH_M, WAVELENGTH_M), -6.0 * np.pi, rtol=1e-15
        )

    def test_a_receding_route_has_negative_doppler(self) -> None:
        """The sign convention: f_D = -dR_b/dt / lambda, so lengthening is negative."""
        np.testing.assert_allclose(
            doppler_shift_hz([160.0, -160.0], WAVELENGTH_M),
            [-160.0 / WAVELENGTH_M, 160.0 / WAVELENGTH_M],
            rtol=1e-15,
        )

    def test_doppler_and_rate_are_inverses(self) -> None:
        rates_mps = np.array([-160.0, 0.0, 37.5, 900.0])
        # A divide then a multiply by the same wavelength: one ulp each way.
        np.testing.assert_allclose(
            bistatic_range_rate_from_doppler_mps(
                doppler_shift_hz(rates_mps, WAVELENGTH_M), WAVELENGTH_M
            ),
            rates_mps,
            rtol=1e-15,
        )

    def test_amplitude_squared_is_the_power_whatever_the_phase(self) -> None:
        power_w = np.array([1.0e-12, 4.0e-15, 0.0])
        phase_rad = np.array([0.3, -2.0e3, 1.0])
        amplitude = path_amplitude_linear(power_w, phase_rad)
        np.testing.assert_allclose(np.abs(amplitude) ** 2, power_w, rtol=1e-14)
        np.testing.assert_allclose(np.angle(amplitude[:1]), phase_rad[:1], rtol=1e-15)


class TestReceivedPower:
    def test_matches_the_bistatic_closed_form(self) -> None:
        """Catches lambda^1, one gain squared, or the ranges summed instead of multiplied."""
        range_tx_m, range_rx_m = 40.0, 55.0
        expected_w = (
            NOMINAL["transmit_power_w"]
            * NOMINAL["gain_tx_linear"]
            * NOMINAL["gain_rx_linear"]
            * NOMINAL["wavelength_m"] ** 2
            * NOMINAL["rcs_m2"]
        ) / ((4 * np.pi) ** 3 * range_tx_m**2 * range_rx_m**2)
        np.testing.assert_allclose(
            received_power_w(**NOMINAL, range_tx_m=range_tx_m, range_rx_m=range_rx_m),
            expected_w,
            rtol=1e-12,
        )

    def test_equal_ranges_are_the_monostatic_r4_form(self) -> None:
        """R_T = R_R = R reproduces Richards' P G G lambda^2 sigma / (4 pi)^3 R^4.

        rtol 1e-12, not equality: R^2 R^2 and R^4 round differently in the last bit.
        """
        range_m = np.array([42.0, 1.2e4])
        monostatic_w = (
            NOMINAL["transmit_power_w"]
            * NOMINAL["gain_tx_linear"]
            * NOMINAL["gain_rx_linear"]
            * NOMINAL["wavelength_m"] ** 2
            * NOMINAL["rcs_m2"]
        ) / ((4 * np.pi) ** 3 * range_m**4)
        np.testing.assert_allclose(
            received_power_w(**NOMINAL, range_tx_m=range_m, range_rx_m=range_m),
            monostatic_w,
            rtol=1e-12,
        )

    def test_doubling_a_monostatic_range_costs_twelve_db(self) -> None:
        power_w = received_power_w(**NOMINAL, range_tx_m=[50.0, 100.0], range_rx_m=[50.0, 100.0])
        np.testing.assert_allclose(power_w[0] / power_w[1], 16.0, rtol=1e-12)

    def test_power_follows_the_range_product_not_the_sum(self) -> None:
        """Swapped ranges and their geometric mean share R_T R_R, so share the power."""
        near_m, far_m = 1.0e3, 1.0e4
        mean_m = np.sqrt(near_m * far_m)
        power_w = received_power_w(
            **NOMINAL, range_tx_m=[near_m, far_m, mean_m], range_rx_m=[far_m, near_m, mean_m]
        )
        np.testing.assert_allclose(power_w[1:], power_w[0], rtol=1e-12)

    def test_loss_attenuates(self) -> None:
        lossless_w = received_power_w(**NOMINAL, range_tx_m=25.0, range_rx_m=25.0)
        lossy_w = received_power_w(**NOMINAL, range_tx_m=25.0, range_rx_m=25.0, loss_linear=10.0)
        np.testing.assert_allclose(lossy_w * 10.0, lossless_w, rtol=1e-12)

    def test_a_zero_cross_section_gives_zero_power_without_raising(self) -> None:
        """sigma = 0 is how a noise-only scene is built; the maths carries it."""
        assert received_power_w(**{**NOMINAL, "rcs_m2": 0.0}, range_tx_m=1e3, range_rx_m=1e3) == 0.0


class TestPropagationPaths:
    def _paths(self, n_paths: int = 3, **overrides: np.ndarray) -> PropagationPaths:
        fields = {
            "delay_s": np.full(n_paths, 1.0e-4),
            "doppler_hz": np.zeros(n_paths),
            "amplitude_linear": np.ones(n_paths, dtype=np.complex128),
            "aoa_rad": np.zeros((n_paths, 2)),
            "aod_rad": np.zeros((n_paths, 2)),
            "n_bounces": np.ones(n_paths, dtype=np.int_),
        }
        return PropagationPaths(**{**fields, **overrides})

    def test_rejects_mismatched_path_counts(self) -> None:
        with pytest.raises(ValueError, match="to match delay_s"):
            self._paths(doppler_hz=np.zeros(2))

    def test_rejects_angles_that_are_not_azimuth_elevation_pairs(self) -> None:
        with pytest.raises(ValueError, match=r"\(azimuth, elevation\)"):
            self._paths(aoa_rad=np.zeros((3, 3)))

    def test_rejects_a_doppler_rate_of_the_wrong_length(self) -> None:
        with pytest.raises(ValueError, match="doppler_rate_hzps"):
            self._paths(doppler_rate_hzps=np.zeros(2))

    def test_doppler_rate_defaults_to_zero_and_is_stored_per_path(self) -> None:
        np.testing.assert_array_equal(self._paths().doppler_rate_hzps, np.zeros(3))
        np.testing.assert_array_equal(
            self._paths(doppler_rate_hzps=np.asarray(5.0)).doppler_rate_hzps, [5.0, 5.0, 5.0]
        )

    def test_delay_and_bistatic_range_are_inverses(self) -> None:
        ranges_m = np.array([20.0e3, 27.0e3, 63.4e3])
        paths = self._paths(delay_s=propagation_delay_s(ranges_m))
        # A divide then a multiply by the same constant: one ulp each way.
        np.testing.assert_allclose(paths.bistatic_range_m, ranges_m, rtol=1e-15)


class TestBistaticRangeAt:
    """How long each route is at slow time t, under stop-and-hop."""

    def test_unchanged_at_time_zero(self) -> None:
        geometry = TargetGeometry.monostatic([10.0e3, 15.0e3], [-80.0, 40.0])
        paths = line_of_sight_paths(S1_RADAR, geometry, 10.0)
        np.testing.assert_array_equal(
            paths.bistatic_range_at_m(0.0, WAVELENGTH_M), paths.bistatic_range_m
        )

    def test_shape_is_slow_time_by_paths(self) -> None:
        paths = line_of_sight_paths(S1_RADAR, TargetGeometry.monostatic([1e4, 2e4, 3e4], 0.0), 10.0)
        assert paths.bistatic_range_at_m(np.arange(5) * 1e-3, WAVELENGTH_M).shape == (5, 3)

    def test_the_slope_is_the_bistatic_range_rate(self) -> None:
        """Catches the Doppler-to-rate sign: a receding route lengthens at +rate, unhalved."""
        paths = line_of_sight_paths(S1_PAIR, _bistatic_geometry(12.0e3, 15.0e3, 160.0), 10.0)
        slow_time_s = np.array([0.0, 0.25, 2.0])
        range_m = paths.bistatic_range_at_m(slow_time_s, WAVELENGTH_M)[:, 0]
        np.testing.assert_allclose(range_m, 27.0e3 + 160.0 * slow_time_s, rtol=1e-12)

    def test_a_doppler_rate_bends_the_route_quadratically(self) -> None:
        """R_b(t) = R_b(0) - lambda (f_D t + fdot t^2 / 2), the docstring's derivation."""
        base = line_of_sight_paths(S1_RADAR, TargetGeometry.monostatic(10.0e3, -40.0), 10.0)
        paths = PropagationPaths(
            base.delay_s,
            base.doppler_hz,
            base.amplitude_linear,
            base.aoa_rad,
            base.aod_rad,
            base.n_bounces,
            doppler_rate_hzps=np.array([300.0]),
        )
        slow_time_s = np.array([0.0, 0.5, 1.0, 3.0])
        expected_m = 20.0e3 - WAVELENGTH_M * (
            base.doppler_hz[0] * slow_time_s + 0.5 * 300.0 * slow_time_s**2
        )
        np.testing.assert_allclose(
            paths.bistatic_range_at_m(slow_time_s, WAVELENGTH_M)[:, 0], expected_m, rtol=1e-12
        )

    def test_a_doppler_jerk_adds_the_cubic_term(self) -> None:
        """R_b(t) gains -lambda fddot t^3 / 6: the third term of the same series."""
        base = line_of_sight_paths(S1_RADAR, TargetGeometry.monostatic(10.0e3, -40.0), 10.0)
        paths = dataclasses.replace(base, doppler_jerk_hzps2=np.array([50.0]))
        slow_time_s = np.array([0.0, 0.5, 1.0, 3.0])
        expected_m = 20.0e3 - WAVELENGTH_M * (
            base.doppler_hz[0] * slow_time_s + 50.0 * slow_time_s**3 / 6.0
        )
        np.testing.assert_allclose(
            paths.bistatic_range_at_m(slow_time_s, WAVELENGTH_M)[:, 0], expected_m, rtol=1e-12
        )

    def test_zero_jerk_leaves_the_quadratic_history_bit_for_bit(self) -> None:
        """The cubic term is added last, so a zero jerk adds exactly nothing."""
        base = line_of_sight_paths(S1_RADAR, TargetGeometry.monostatic(10.0e3, -40.0), 10.0)
        paths = dataclasses.replace(base, doppler_rate_hzps=np.array([300.0]))
        slow_time_s = np.linspace(0.0, 3.0, 7)[:, None]
        rate_mps = -WAVELENGTH_M * paths.doppler_hz
        acceleration_mps2 = -WAVELENGTH_M * paths.doppler_rate_hzps
        quadratic_m = (
            paths.bistatic_range_m
            + rate_mps * slow_time_s
            + 0.5 * acceleration_mps2 * slow_time_s**2
        )
        np.testing.assert_array_equal(
            paths.bistatic_range_at_m(slow_time_s[:, 0], WAVELENGTH_M), quadratic_m
        )


class TestDopplerRate:
    def test_a_closing_target_gaining_speed_has_a_positive_doppler_rate(self) -> None:
        """f_D' = -R_b''/lambda, the sign of doppler_shift_hz: closing faster raises f_D."""
        np.testing.assert_allclose(doppler_rate_hzps(-294.0, 0.0294), 10000.0, rtol=1e-12)

    def test_line_of_sight_paths_carry_the_routes_acceleration(self) -> None:
        geometry = TargetGeometry.monostatic(2500.0, -340.0, radial_acceleration_mps2=-147.1)
        paths = line_of_sight_paths(S1_RADAR, geometry, 0.1)
        np.testing.assert_allclose(paths.doppler_rate_hzps, 294.2 / WAVELENGTH_M, rtol=1e-12)
        np.testing.assert_array_equal(paths.doppler_jerk_hzps2, [0.0])


class TestLineOfSightPaths:
    def test_delay_is_the_two_way_transit_time(self) -> None:
        paths = line_of_sight_paths(S1_RADAR, TargetGeometry.monostatic(15_000.0, 0.0), 10.0)
        np.testing.assert_allclose(paths.delay_s, 2.0 * 15_000.0 / 299_792_458.0, rtol=1e-15)

    def test_a_receding_target_has_positive_rate_and_negative_doppler(self) -> None:
        """End to end from a velocity vector: away from the radar is +rate and -Doppler."""
        geometry = S1_RADAR.geometry(
            [[0.0, 10_000.0, 0.0]] * 2, [[0.0, 80.0, 0.0], [0.0, -80.0, 0.0]]
        )
        paths = line_of_sight_paths(S1_RADAR, geometry, 10.0)
        assert geometry.bistatic_range_rate_mps[0] > 0.0 > paths.doppler_hz[0]
        assert geometry.bistatic_range_rate_mps[1] < 0.0 < paths.doppler_hz[1]
        np.testing.assert_allclose(
            paths.doppler_hz, np.array([-160.0, 160.0]) / WAVELENGTH_M, rtol=1e-12
        )

    def test_amplitude_squared_is_the_received_power(self) -> None:
        """Keeps the cube on the scale of Receiver.noise_power_per_sample_w."""
        paths = line_of_sight_paths(S1_PAIR, _bistatic_geometry(12.0e3, 15.0e3, 0.0), 10.0)
        expected_w = received_power_w(
            transmit_power_w=100.0,
            gain_tx_linear=1e3,
            gain_rx_linear=1e3,
            wavelength_m=WAVELENGTH_M,
            rcs_m2=10.0,
            range_tx_m=12.0e3,
            range_rx_m=15.0e3,
        )
        np.testing.assert_allclose(np.abs(paths.amplitude_linear) ** 2, expected_w, rtol=1e-12)

    def test_supplied_gains_replace_the_boresight_gains(self) -> None:
        """A pattern can attenuate each path: 0.5 and 0.25 linear cost a factor eight."""
        geometry = TargetGeometry.monostatic(10_000.0, 0.0)
        boresight = line_of_sight_paths(S1_RADAR, geometry, 10.0)
        steered = line_of_sight_paths(
            S1_RADAR, geometry, 10.0, gain_tx_linear=500.0, gain_rx_linear=250.0
        )
        np.testing.assert_allclose(
            np.abs(boresight.amplitude_linear) ** 2 / np.abs(steered.amplitude_linear) ** 2,
            8.0,
            rtol=1e-12,
        )

    def test_a_zero_cross_section_target_returns_nothing(self) -> None:
        paths = line_of_sight_paths(S1_RADAR, TargetGeometry.monostatic(10_000.0, -80.0), 0.0)
        assert paths.amplitude_linear[0] == 0.0

    def test_each_path_is_its_own_target(self) -> None:
        """Catches broadcasting that reuses one target's range or rate for all of them."""
        ranges_m = np.array([9_000.0, 12_000.0, 15_000.0])
        rates_mps = np.array([-50.0, 20.0, 0.0])
        paths = line_of_sight_paths(S1_RADAR, TargetGeometry.monostatic(ranges_m, rates_mps), 10.0)
        np.testing.assert_allclose(paths.delay_s, 2.0 * ranges_m / SPEED_OF_LIGHT_MPS, rtol=1e-12)
        np.testing.assert_allclose(
            paths.doppler_hz, -2.0 * rates_mps / WAVELENGTH_M, rtol=1e-12, atol=0.0
        )
        np.testing.assert_array_equal(paths.n_bounces, [1, 1, 1])

    def test_rejects_a_negative_cross_section(self) -> None:
        """A negative sigma is a negative power, whose square root is NaN throughout the cube."""
        geometry = TargetGeometry.monostatic([10_000.0, 12_000.0], 0.0)
        with pytest.raises(ValueError, match="rcs_m2 must be non-negative"):
            line_of_sight_paths(S1_RADAR, geometry, [10.0, -1.0])

    @pytest.mark.parametrize("rcs_m2", [math.nan, math.inf], ids=["nan", "inf"])
    def test_rejects_a_cross_section_that_is_not_finite(self, rcs_m2: float) -> None:
        """Catches an infinite sigma passing to an infinite power, and NaN refused as negative."""
        geometry = TargetGeometry.monostatic([10_000.0, 12_000.0], 0.0)
        with pytest.raises(ValueError, match="rcs_m2 must be non-negative and finite"):
            line_of_sight_paths(S1_RADAR, geometry, [10.0, rcs_m2])

    @pytest.mark.parametrize(
        ("name", "range_m"),
        [("range_tx_m", 0.0), ("range_rx_m", 0.0), ("range_rx_m", math.inf)],
        ids=["on-transmitter", "on-receiver", "infinitely-far"],
    )
    def test_rejects_a_target_on_a_site(self, name: str, range_m: float) -> None:
        """Catches a hand-built zero range reaching the radar equation as inf, with a warning.

        With a zero cross-section too, the power was NaN. An infinite range is refused by the
        geometry itself.
        """
        geometry = TargetGeometry.monostatic([10_000.0, 12_000.0], 0.0)
        with pytest.raises(ValueError, match=name):
            on_site = dataclasses.replace(geometry, **{name: np.array([10_000.0, range_m])})
            line_of_sight_paths(S1_RADAR, on_site, 0.0)

    def test_a_bistatic_path_uses_the_whole_route_with_no_factor_of_two(self) -> None:
        paths = line_of_sight_paths(S1_PAIR, _bistatic_geometry(12.0e3, 15.0e3, 160.0), 10.0)
        np.testing.assert_allclose(paths.delay_s, 27.0e3 / SPEED_OF_LIGHT_MPS, rtol=1e-15)
        np.testing.assert_allclose(paths.doppler_hz, -160.0 / WAVELENGTH_M, rtol=1e-15)

    def test_departure_and_arrival_angles_are_kept_apart(self) -> None:
        paths = line_of_sight_paths(S1_PAIR, _bistatic_geometry(12.0e3, 15.0e3, 0.0), 10.0)
        np.testing.assert_array_equal(paths.aod_rad, [[0.5, 0.1]])
        np.testing.assert_array_equal(paths.aoa_rad, [[3.6, 0.2]])


class TestCrossSection:
    def test_twenty_dbsm_is_one_hundred_square_metres(self) -> None:
        """Catches a 20 log10 convention, a sign flip or a natural log: 10, 0.01, e^2 m^2."""
        np.testing.assert_allclose(dbsm_to_m2(20.0), 100.0, rtol=1e-12)

    def test_round_trips(self) -> None:
        rcs_dbsm = np.linspace(-30.0, 40.0, 71)
        np.testing.assert_allclose(m2_to_dbsm(dbsm_to_m2(rcs_dbsm)), rcs_dbsm, rtol=1e-12)

    def test_rejects_a_zero_area_in_decibels(self) -> None:
        with pytest.raises(ValueError, match="strictly positive"):
            m2_to_dbsm(0.0)

    @pytest.mark.parametrize("rcs_m2", [math.inf, -1.0], ids=["inf", "negative"])
    def test_rejects_an_area_that_is_infinite_or_negative_in_decibels(self, rcs_m2: float) -> None:
        """Catches inf passing to inf dBsm, a NaN hiding the bad entry, and a text allowing 0."""
        with pytest.raises(ValueError, match="rcs_m2 must be strictly positive and finite"):
            m2_to_dbsm([10.0, math.nan, rcs_m2])

    def test_an_absent_area_stays_nan(self) -> None:
        """Catches the NaN refusal coming back: an absent area converts to NaN, beside 10 dBsm."""
        np.testing.assert_array_equal(m2_to_dbsm([10.0, math.nan]), [10.0, math.nan])
        assert np.isnan(m2_to_dbsm(np.nan))

    def test_point_target_round_trips_through_dbsm(self) -> None:
        target = PointTarget.from_dbsm(13.0, name="light-aircraft")
        np.testing.assert_allclose(target.rcs_dbsm, 13.0, rtol=1e-12)
        assert target.name == "light-aircraft"

    def test_a_zero_cross_section_target_is_permitted_for_noise_only_runs(self) -> None:
        assert PointTarget(rcs_m2=0.0).rcs_dbsm == float("-inf")

    def test_rejects_a_negative_cross_section(self) -> None:
        with pytest.raises(ValueError, match="non-negative"):
            PointTarget(rcs_m2=-1.0)

    @pytest.mark.parametrize("rcs_m2", [math.nan, math.inf], ids=["nan", "inf"])
    def test_rejects_a_cross_section_that_is_not_finite(self, rcs_m2: float) -> None:
        """Catches ``nan < 0.0`` being false: a NaN or infinite target was accepted."""
        with pytest.raises(ValueError, match="rcs_m2 must be non-negative and finite"):
            PointTarget(rcs_m2=rcs_m2)


MEAN_RCS_M2 = 10.0
N_DRAWS = 200_000


def _chi_square_interval(degrees_of_freedom: int) -> tuple[float, float]:
    """99.9 % interval of the sample mean of N_DRAWS sigma_bar chi2_k / k draws."""
    total_dof = degrees_of_freedom * N_DRAWS
    lower, upper = stats.chi2.ppf([0.0005, 0.9995], total_dof) / total_dof
    return MEAN_RCS_M2 * lower, MEAN_RCS_M2 * upper


class TestSwerling:
    """Monte Carlo against the models' exact distributions, with fixed seeds."""

    def test_case_zero_is_the_mean_exactly(self) -> None:
        draws = swerling_rcs_m2(MEAN_RCS_M2, 0, (4, 3), rng=np.random.default_rng(1))
        np.testing.assert_array_equal(draws, np.full((4, 3), MEAN_RCS_M2))

    @pytest.mark.parametrize(("case", "degrees_of_freedom"), [(1, 2), (2, 2), (3, 4), (4, 4)])
    def test_sample_mean_lies_in_its_chi_square_interval(
        self, case: int, degrees_of_freedom: int
    ) -> None:
        """The sum of the draws is sigma_bar / k times a chi-square with k N_DRAWS dof."""
        draws = swerling_rcs_m2(MEAN_RCS_M2, case, (N_DRAWS,), rng=np.random.default_rng(20260911))
        lower, upper = _chi_square_interval(degrees_of_freedom)
        assert lower < float(np.mean(draws)) < upper

    @pytest.mark.parametrize(("case", "degrees_of_freedom"), [(1, 2), (3, 4)])
    def test_draws_follow_the_right_chi_square(self, case: int, degrees_of_freedom: int) -> None:
        """KS test against sigma_bar chi2_k / k; the wrong k (2 for 4) fails by far."""
        draws = swerling_rcs_m2(MEAN_RCS_M2, case, (20_000,), rng=np.random.default_rng(20260911))
        scale = MEAN_RCS_M2 / degrees_of_freedom
        assert stats.kstest(draws, stats.chi2(degrees_of_freedom, scale=scale).cdf).pvalue > 1e-3
        wrong = 6 - degrees_of_freedom
        assert stats.kstest(draws, stats.chi2(wrong, scale=MEAN_RCS_M2 / wrong).cdf).pvalue < 1e-6

    def test_cases_three_and_four_fluctuate_half_as_much(self) -> None:
        """Variance sigma_bar^2 against sigma_bar^2 / 2: a ratio of 2.

        Each sample variance has a relative standard error of about 0.6 % at
        2e5 draws, so the ratio is within 5 % at over six sigma.
        """
        rng = np.random.default_rng(20260911)
        exponential = swerling_rcs_m2(MEAN_RCS_M2, 1, (N_DRAWS,), rng=rng)
        chi_square_4 = swerling_rcs_m2(MEAN_RCS_M2, 3, (N_DRAWS,), rng=rng)
        np.testing.assert_allclose(np.var(exponential) / np.var(chi_square_4), 2.0, rtol=0.05)

    def test_a_per_target_mean_is_a_column_against_targets_by_pulses(self) -> None:
        """Two targets, three pulses: an (n_targets, 1) mean scales each target's own row.

        The same seed draws the same chi-square variates, so each row must be its
        target's mean times the unit-mean draws; a mean paired with the pulse
        axis instead would scale columns.
        """
        mean_rcs_m2 = np.array([[1.0], [100.0]])
        draws = swerling_rcs_m2(mean_rcs_m2, 2, (2, 3), rng=np.random.default_rng(3))
        unit = swerling_rcs_m2(1.0, 2, (2, 3), rng=np.random.default_rng(3))
        assert draws.shape == (2, 3)
        # One multiply and one divide in a different order.
        np.testing.assert_allclose(draws, mean_rcs_m2 * unit, rtol=1e-15)

    def test_rejects_an_unknown_case(self) -> None:
        with pytest.raises(ValueError, match="Swerling case"):
            swerling_rcs_m2(MEAN_RCS_M2, 5, (3,), rng=np.random.default_rng(1))

    @pytest.mark.parametrize(
        "mean_rcs_m2", [math.nan, math.inf, -1.0], ids=["nan", "inf", "negative"]
    )
    def test_rejects_a_mean_that_is_not_finite_and_non_negative(self, mean_rcs_m2: float) -> None:
        """Catches a negative mean drawing negative cross-sections, and NaN drawing NaN."""
        with pytest.raises(ValueError, match="mean_rcs_m2 must be non-negative and finite"):
            swerling_rcs_m2([10.0, mean_rcs_m2], 1, (2,), rng=np.random.default_rng(1))

    @pytest.mark.parametrize("case", [True, 1.0], ids=["bool", "float"])
    def test_rejects_a_case_that_is_not_an_integer(self, case: object) -> None:
        """Catches True and 1.0 passing as Swerling case 1, since both hash as 1."""
        with pytest.raises(TypeError, match="case must be an integer"):
            swerling_rcs_m2(MEAN_RCS_M2, case, (3,), rng=np.random.default_rng(1))  # type: ignore[arg-type]  # deliberately bad type


# --- Scenario 005: leakage and near clutter specified at the ADC ---


def _noise_radar() -> Radar:
    transmitter = Transmitter(9.8e9, 8.0e6, 1.0, 30.0, 50.0e-6, 20.0e3, waveform="noise")
    return Radar(transmitter, Receiver(8.0e6, 30.0, 3.0), Site(36.0025, -78.941, 60.0))


def test_leakage_sits_on_whole_lags_at_its_per_sample_level():
    """Lag m is a delay of m samples; INR is over k T0 F f_s, the noise in one sample."""
    radar = _noise_radar()
    paths = leakage_paths(radar, [0, 1, 2], [40.0, 30.0, 20.0])
    np.testing.assert_allclose(paths.delay_s * 8.0e6, [0.0, 1.0, 2.0], atol=1e-12)
    power_over_noise = np.abs(paths.amplitude_linear) ** 2 / radar.receiver.noise_power_per_sample_w
    # A dB-to-linear round trip: rtol 1e-12.
    np.testing.assert_allclose(power_over_noise, [1e4, 1e3, 1e2], rtol=1e-12)
    assert np.all(paths.doppler_hz == 0.0)
    assert np.all(paths.n_bounces == 0)  # leakage reflects off nothing


def test_moving_clutter_keeps_its_doppler_and_its_route():
    """A scatterer swaying at 2 Hz is a path at its bistatic route with that Doppler."""
    radar = _noise_radar()
    paths = static_clutter_paths(
        radar, [599.584916, 1498.96229], [30.0, 24.0], doppler_hz=[2.0, 0.0]
    )
    np.testing.assert_allclose(paths.bistatic_range_m, [599.584916, 1498.96229], rtol=1e-15)
    np.testing.assert_array_equal(paths.doppler_hz, [2.0, 0.0])
    with pytest.raises(ValueError, match="bistatic_range_m must be in 0 <="):
        static_clutter_paths(radar, [-1.0], [10.0])


def test_concatenated_paths_keep_every_field_in_order():
    """Joining leakage and clutter gives one path set, the first set's paths first."""
    radar = _noise_radar()
    leakage = leakage_paths(radar, [0, 1], [40.0, 30.0])
    clutter = static_clutter_paths(radar, [599.584916], [30.0], doppler_hz=2.0)
    joined = PropagationPaths.concatenate(leakage, clutter)
    assert joined.n_paths == 3
    np.testing.assert_array_equal(joined.delay_s, np.r_[leakage.delay_s, clutter.delay_s])
    np.testing.assert_array_equal(joined.doppler_hz, [0.0, 0.0, 2.0])
    np.testing.assert_array_equal(joined.aoa_rad.shape, (3, 2))


def _one_target_paths(**overrides: object) -> PropagationPaths:
    """Build one target's line-of-sight path from S1, with some arguments replaced."""
    arguments: dict[str, object] = {"rcs_m2": 10.0, **overrides}
    return line_of_sight_paths(S1_RADAR, TargetGeometry.monostatic(1.0e4, 30.0), **arguments)


_NOT_FINITE = (math.nan, math.inf, -math.inf)

# (call, the argument it varies, the bad values): each must be refused naming the argument.
_SCALAR_GUARDS = [
    (lambda v: _one_target_paths(gain_tx_linear=v), "gain_tx_linear", (*_NOT_FINITE, -1.0)),
    (lambda v: _one_target_paths(gain_rx_linear=v), "gain_rx_linear", (*_NOT_FINITE, -1.0)),
    (lambda v: _one_target_paths(scattering_phase_rad=v), "scattering_phase_rad", _NOT_FINITE),
    (lambda v: leakage_paths(S1_RADAR, [0.0, v], 0.0), "lags_samples", (*_NOT_FINITE, -1.0)),
    (lambda v: leakage_paths(S1_RADAR, [0.0], v), "inr_db", _NOT_FINITE),
    (lambda v: static_clutter_paths(S1_RADAR, v, 0.0), "bistatic_range_m", (*_NOT_FINITE, -1.0)),
    (lambda v: static_clutter_paths(S1_RADAR, 100.0, v), "cnr_db", _NOT_FINITE),
    (
        lambda v: static_clutter_paths(S1_RADAR, 100.0, 0.0, doppler_hz=v),
        "doppler_hz",
        _NOT_FINITE,
    ),
    (
        lambda v: _one_target_paths().bistatic_range_at_m([0.0, 1.0], v),
        "wavelength_m",
        (*_NOT_FINITE, 0.0),
    ),
    (lambda v: dbsm_to_m2([10.0, v]), "rcs_dbsm", (math.inf,)),
]


@pytest.mark.parametrize(
    ("call", "name", "value"),
    [(call, name, value) for call, name, values in _SCALAR_GUARDS for value in values],
    ids=[f"{name}={value}" for _, name, values in _SCALAR_GUARDS for value in values],
)
def test_an_argument_out_of_range_is_refused_by_name(
    call: Callable[[float], object], name: str, value: float
) -> None:
    """Catches a NaN or infinite gain, route, ratio or phase passing to a NaN amplitude."""
    with pytest.raises(ValueError, match=name):
        call(value)


def _paths_with(**overrides: object) -> PropagationPaths:
    columns: dict[str, object] = {
        "delay_s": np.full(1, 1.0e-4),
        "doppler_hz": np.zeros(1),
        "amplitude_linear": np.ones(1, dtype=np.complex128),
        "aoa_rad": np.zeros((1, 2)),
        "aod_rad": np.zeros((1, 2)),
        "n_bounces": np.ones(1, dtype=np.int_),
        **overrides,
    }
    return PropagationPaths(**columns)


@pytest.mark.parametrize(
    ("call", "name", "error"),
    [
        (lambda: _paths_with(delay_s=np.float64(1e-6)), "delay_s", TypeError),
        (lambda: _paths_with(delay_s=[1e-6]), "delay_s", TypeError),
        (lambda: _paths_with(delay_s=np.full(1, np.nan)), "delay_s", ValueError),
        (
            lambda: _paths_with(amplitude_linear=np.full(1, np.inf + 0j)),
            "amplitude_linear",
            ValueError,
        ),
        (lambda: _one_target_paths(rcs_m2=[1.0, 2.0, 3.0]), "rcs_m2", ValueError),
        (lambda: _one_target_paths(rcs_m2="a"), "rcs_m2", TypeError),
        (
            lambda: _one_target_paths(scattering_phase_rad=[0.0, 1.0, 2.0]),
            "scattering_phase_rad",
            ValueError,
        ),
        (lambda: line_of_sight_paths(S1_RADAR, None, 1.0), "geometry", TypeError),
        (
            lambda: line_of_sight_paths(None, TargetGeometry.monostatic(1.0e4, 0.0), 1.0),
            "radar",
            TypeError,
        ),
        (lambda: leakage_paths(S1_RADAR, [0.0, 1.0], [0.0, 1.0, 2.0]), "inr_db", ValueError),
        (lambda: PointTarget([1.0, 2.0]), "rcs_m2", TypeError),
        (lambda: PointTarget("a"), "rcs_m2", TypeError),
        (lambda: swerling_rcs_m2(1.0, 1, (2,), rng=None), "rng", TypeError),
        (lambda: swerling_rcs_m2(1.0, 1, (2,), rng=0), "rng", TypeError),
        (lambda: swerling_rcs_m2(1.0, 1, (-1,), rng=np.random.default_rng(0)), "shape", ValueError),
    ],
    ids=[
        "scalar-delay",
        "list-delay",
        "nan-delay",
        "inf-amplitude",
        "three-rcs-for-one",
        "string-rcs",
        "three-phases-for-one",
        "no-geometry",
        "no-radar",
        "two-lags-three-ratios",
        "array-point-target",
        "string-point-target",
        "no-rng",
        "seed-for-rng",
        "negative-shape",
    ],
)
def test_an_argument_of_the_wrong_type_or_shape_is_refused_by_name(
    call: Callable[[], object], name: str, error: type[Exception]
) -> None:
    """Catches an AttributeError or IndexError from deep inside, or the wrong argument blamed."""
    with pytest.raises(error, match=name):
        call()
