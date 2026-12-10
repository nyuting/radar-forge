"""Tests for the radar, its sites, and the route geometry of a target.

Ground truth: the scenario-001 parameter table (config/scenario_001_*.toml)
for the waveform limits and closed-form triangles for the bistatic geometry; the WGS-84
transforms are tested in ``test_coordinates.py``.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable
from fractions import Fraction

import numpy as np
import pytest

from radar_forge.constants import SPEED_OF_LIGHT_MPS
from radar_forge.coordinates import enu_to_range_azimuth_elevation_rad, geodetic_to_enu_m
from radar_forge.radar import (
    Radar,
    Receiver,
    Site,
    TargetGeometry,
    Transmitter,
    range_resolution_m,
    sweep_rate_hzps,
)

# Scenario 001 S1 (FMCW, low PRF: Doppler folds) and S2 (pulsed, medium PRF: range folds).
S1_TRANSMITTER = Transmitter(9.8e9, 2.0e6, 100.0, 30.0, 1.0e-3, 1.0e3, waveform="fmcw")
S1_RECEIVER = Receiver(1.0e6, 30.0, 3.0)
S2_TRANSMITTER = Transmitter(9.8e9, 2.0e6, 1.0e3, 30.0, 10.0e-6, 25.0e3, waveform="pulsed")
S2_RECEIVER = Receiver(2.5e6, 30.0, 3.0)

# The Duke receiver and the Raleigh-Durham transmitter of scenario 002.
DUKE = Site(36.00250, -78.94100, 60.0)
RDU = Site(35.87750, -78.78750, 25.0)

S1_RADAR = Radar(S1_TRANSMITTER, S1_RECEIVER, DUKE)
S2_RADAR = Radar(S2_TRANSMITTER, S2_RECEIVER, DUKE)
S1_PAIR = Radar(S1_TRANSMITTER, S1_RECEIVER, tx_site=RDU, rx_site=DUKE)


class TestTransmitter:
    def test_wavelength_at_x_band(self) -> None:
        """9.8 GHz gives 30.591 mm, the figure quoted throughout scenario 001."""
        np.testing.assert_allclose(S1_TRANSMITTER.wavelength_m, 0.030_591_067, rtol=1e-7)

    def test_fmcw_sweep_rate_is_two_ghz_per_second(self) -> None:
        """2 MHz over 1 ms is 2.000 GHz/s."""
        np.testing.assert_allclose(S1_TRANSMITTER.sweep_rate_hzps, 2.0e9, rtol=1e-12)

    def test_thirty_dbi_of_gain_is_a_factor_of_a_thousand(self) -> None:
        np.testing.assert_allclose(S1_TRANSMITTER.gain_tx_linear, 1000.0, rtol=1e-15)

    def test_fmcw_runs_at_full_duty(self) -> None:
        """Exactly 100% duty is permitted, and the formula is T * PRF."""
        np.testing.assert_allclose(S1_TRANSMITTER.duty_cycle_linear, 1.0, rtol=1e-12)

    @pytest.mark.parametrize(
        "field",
        ["carrier_frequency_hz", "bandwidth_hz", "transmit_power_w", "chirp_duration_s", "prf_hz"],
    )
    def test_rejects_non_positive_quantities(self, field: str) -> None:
        kwargs = {
            "carrier_frequency_hz": 9.8e9,
            "bandwidth_hz": 2.0e6,
            "transmit_power_w": 100.0,
            "gain_tx_dbi": 30.0,
            "chirp_duration_s": 1.0e-3,
            "prf_hz": 1.0e3,
        }
        kwargs[field] = 0.0
        with pytest.raises(ValueError, match=f"{field} must be strictly positive"):
            Transmitter(**kwargs)  # deliberately bad value

    def test_rejects_a_duty_cycle_above_one(self) -> None:
        """A chirp that has not finished when the next starts is not a waveform."""
        with pytest.raises(ValueError, match=r"exceeds 1\.0"):
            Transmitter(9.8e9, 2.0e6, 100.0, 30.0, chirp_duration_s=2.0e-3, prf_hz=1.0e3)

    def test_rejects_an_unknown_waveform(self) -> None:
        with pytest.raises(ValueError, match="'fmcw' or 'pulsed'"):
            Transmitter(
                9.8e9, 2.0e6, 100.0, 30.0, 1.0e-3, 1.0e3, waveform="cw"
            )  # deliberately bad value

    @pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
    @pytest.mark.parametrize(
        "field",
        [
            "carrier_frequency_hz",
            "bandwidth_hz",
            "transmit_power_w",
            "gain_tx_dbi",
            "chirp_duration_s",
            "prf_hz",
        ],
    )
    def test_rejects_a_setting_that_is_not_finite(self, field: str, value: float) -> None:
        """Catches ``nan <= 0.0`` being false: a NaN passed every check, and infinity most."""
        with pytest.raises(ValueError, match=f"{field} must be finite"):
            dataclasses.replace(S1_TRANSMITTER, **{field: value})


class TestReceiver:
    def test_noise_figure_of_three_db_is_about_a_factor_of_two(self) -> None:
        np.testing.assert_allclose(S1_RECEIVER.noise_figure_linear, 1.995_262, rtol=1e-6)

    def test_receive_gain_is_linear_as_the_noise_figure(self) -> None:
        np.testing.assert_allclose(S1_RECEIVER.gain_rx_linear, 1000.0, rtol=1e-15)
        np.testing.assert_allclose(Receiver(1.0e6, -3.0, 3.0).gain_rx_linear, 0.501_187, rtol=1e-6)

    def test_zero_db_noise_figure_is_unity(self) -> None:
        """Zero is the guard's boundary: a ``<= 0`` check would reject an ideal receiver."""
        np.testing.assert_allclose(Receiver(1.0e6, 30.0, 0.0).noise_figure_linear, 1.0, rtol=1e-15)

    def test_rejects_a_negative_noise_figure(self) -> None:
        with pytest.raises(ValueError, match="cannot improve the SNR"):
            Receiver(1.0e6, 30.0, -1.0)

    def test_rejects_a_non_positive_sample_rate(self) -> None:
        with pytest.raises(ValueError, match="strictly positive"):
            Receiver(0.0, 30.0, 3.0)

    @pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
    @pytest.mark.parametrize("field", ["sample_rate_hz", "gain_rx_dbi", "noise_figure_db"])
    def test_rejects_a_setting_that_is_not_finite(self, field: str, value: float) -> None:
        """Catches a NaN or infinite setting passing: NaN fails no comparison, the gain had none."""
        with pytest.raises(ValueError, match=f"{field} must be finite"):
            dataclasses.replace(S1_RECEIVER, **{field: value})

    def test_noise_density_is_kt0_times_the_noise_figure(self) -> None:
        """-174 dBm/Hz + F, the first line of every link budget."""
        density_dbm_per_hz = 10.0 * np.log10(S1_RECEIVER.noise_density_w_per_hz * 1e3)
        assert abs(density_dbm_per_hz - (-173.98 + 3.0)) < 0.01

    def test_noise_per_sample_fills_the_sampled_band_not_the_swept_one(self) -> None:
        """S1 sweeps 2 MHz but samples 1 MHz: each sample holds N0 fs, 3.01 dB below kT0BF."""
        ratio_db = 10.0 * np.log10(
            S1_RECEIVER.noise_power_per_sample_w / S1_RADAR.noise_power_in_band_w
        )
        np.testing.assert_allclose(ratio_db, 10.0 * np.log10(0.5), rtol=1e-12)


class TestSite:
    def test_rejects_an_impossible_latitude(self) -> None:
        with pytest.raises(ValueError, match=r"\[-90, 90\]"):
            Site(91.0, 103.0, 60.0)

    @pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
    @pytest.mark.parametrize("field", ["latitude_deg", "longitude_deg", "altitude_m"])
    def test_rejects_a_coordinate_that_is_not_finite(self, field: str, value: float) -> None:
        """Catches a NaN latitude passing ``abs(x) > 90``, and longitude and altitude unchecked."""
        with pytest.raises(ValueError, match=f"{field} must be finite"):
            dataclasses.replace(DUKE, **{field: value})

    def test_a_site_is_the_origin_of_its_own_frame(self) -> None:
        """Exactly zero, which is what makes a collocated radar exactly monostatic."""
        np.testing.assert_array_equal(DUKE.enu_m(DUKE), 0.0)


@pytest.mark.parametrize("value", ["30", None, np.array([5.0])], ids=["str", "none", "array"])
@pytest.mark.parametrize(
    ("settings", "field"),
    [(S1_TRANSMITTER, "gain_tx_dbi"), (S1_RECEIVER, "gain_rx_dbi"), (DUKE, "altitude_m")],
    ids=["transmitter", "receiver", "site"],
)
def test_a_setting_of_the_wrong_type_is_named(
    settings: Transmitter | Receiver | Site, field: str, value: object
) -> None:
    """Catches ``math.isfinite``'s TypeError naming no setting, as a quoted TOML number gets."""
    with pytest.raises(TypeError, match=f"{field} must be a real number") as raised:
        dataclasses.replace(settings, **{field: value})
    assert isinstance(raised.value.__cause__, TypeError)


class TestRadarLimits:
    """The scenario-001 waveform limits, now stated for the bistatic range and its rate."""

    def test_range_resolution_is_seventy_five_metres(self) -> None:
        """c/2B at 2 MHz is 74.95 m."""
        np.testing.assert_allclose(S1_RADAR.range_resolution_m, 74.948, rtol=1e-4)

    @pytest.mark.parametrize(
        "bandwidth_hz",
        [0.0, -2.0e6, math.nan, math.inf, [2.0e6, 0.0]],
        ids=["zero", "negative", "nan", "inf", "one"],
    )
    def test_a_resolution_needs_a_positive_bandwidth(self, bandwidth_hz: float) -> None:
        """Catches c/2B at zero bandwidth giving inf, warned; at a negative or inf one, silently."""
        with pytest.raises(ValueError, match="bandwidth_hz must be strictly positive"):
            range_resolution_m(bandwidth_hz)

    @pytest.mark.parametrize(
        ("bandwidth_hz", "chirp_duration_s", "named"),
        [
            (0.0, 1.0e-3, "bandwidth_hz"),
            (-2.0e6, 1.0e-3, "bandwidth_hz"),
            (math.nan, 1.0e-3, "bandwidth_hz"),
            (math.inf, 1.0e-3, "bandwidth_hz"),
            (2.0e6, 0.0, "chirp_duration_s"),
            (2.0e6, math.nan, "chirp_duration_s"),
            (2.0e6, math.inf, "chirp_duration_s"),
        ],
        ids=[
            "zero-band",
            "negative-band",
            "nan-band",
            "inf-band",
            "zero-chirp",
            "nan-chirp",
            "inf-chirp",
        ],
    )
    def test_a_sweep_rate_needs_a_positive_bandwidth_and_chirp(
        self, bandwidth_hz: float, chirp_duration_s: float, named: str
    ) -> None:
        """Catches B/T_c at a zero chirp giving inf, warned; a zero band or inf chirp, flat."""
        with pytest.raises(ValueError, match=f"^{named} must be strictly positive"):
            sweep_rate_hzps(bandwidth_hz, chirp_duration_s)

    def test_s1_range_period_is_c_fs_over_alpha(self) -> None:
        """FMCW folds where the beat alpha * R_b / c reaches fs: 149.9 km of R_b.

        That is the map's span; half is the 74.95 km slant that covers the
        track's 18.4 km.
        """
        expected_m = SPEED_OF_LIGHT_MPS * 1.0e6 / 2.0e9
        np.testing.assert_allclose(S1_RADAR.range_period_m, expected_m, rtol=1e-12)
        np.testing.assert_allclose(S1_RADAR.range_period_m / 2.0, 74_948.11, rtol=1e-6)

    def test_s2_range_period_is_c_over_prf(self) -> None:
        """One PRI of delay is c / PRF of route: 5.996 km of monostatic range, folding 16.6 km."""
        np.testing.assert_allclose(S2_RADAR.range_period_m, SPEED_OF_LIGHT_MPS / 25.0e3, rtol=1e-12)
        assert S2_RADAR.range_period_m / 2.0 < 16_600.0

    def test_rate_period_is_a_wavelength_per_pulse(self) -> None:
        """lambda * PRF of rate; a quarter is the old +/-7.65 and +/-191.2 m/s radial limits."""
        np.testing.assert_allclose(S1_RADAR.rate_period_mps, 30.591, rtol=1e-4)
        np.testing.assert_allclose(S1_RADAR.rate_period_mps / 4.0, 7.6478, rtol=1e-4)
        np.testing.assert_allclose(S2_RADAR.rate_period_mps / 4.0, 191.194, rtol=1e-5)

    def test_in_band_noise_power_is_ktbf(self) -> None:
        """-174 dBm/Hz + 10 log10(B) + F."""
        noise_dbm = 10.0 * np.log10(S1_RADAR.noise_power_in_band_w * 1e3)
        assert abs(noise_dbm - (-173.98 + 10.0 * np.log10(2.0e6) + 3.0)) < 0.01

    def test_samples_per_chirp_and_per_pri(self) -> None:
        """A pulsed cube spans the whole 40 us PRI (100 samples), not the 10 us pulse (25)."""
        assert (S1_RADAR.n_samples_per_chirp, S1_RADAR.n_samples_per_pri) == (1000, 1000)
        assert (S2_RADAR.n_samples_per_chirp, S2_RADAR.n_samples_per_pri) == (25, 100)

    def test_rejects_a_pulsed_receiver_that_would_alias(self) -> None:
        """A pulsed receiver must cover the signal bandwidth; FMCW need not."""
        with pytest.raises(ValueError, match="would alias"):
            Radar(S2_TRANSMITTER, Receiver(1.0e6, 30.0, 3.0), DUKE)

    def test_is_frozen(self) -> None:
        with pytest.raises(AttributeError):
            S1_RADAR.rx_site = RDU  # type: ignore[misc]  # frozen


class TestMonostaticAndBistatic:
    """One class for monostatic and bistatic: monostatic is the zero baseline, not an error."""

    @pytest.mark.parametrize("rx_site", [None, DUKE], ids=["rx-site-none", "rx-site-equal"])
    def test_collocated_sites_are_monostatic_with_zero_baseline(self, rx_site: Site | None) -> None:
        radar = Radar(S1_TRANSMITTER, S1_RECEIVER, DUKE, rx_site)
        assert radar.is_monostatic
        assert radar.baseline_m == 0.0

    def test_baseline_is_the_scenario_002_figure(self) -> None:
        """The two sites are 19.601 km apart, computed rather than assumed."""
        assert not S1_PAIR.is_monostatic
        assert abs(S1_PAIR.baseline_m - 19_601.0) < 0.5

    def test_sites_default_to_the_receiver_frame(self) -> None:
        """The receiver is the origin; the transmitter sits one baseline from it."""
        tx_enu_m, rx_enu_m = S1_PAIR.sites_enu_m()
        np.testing.assert_array_equal(rx_enu_m, 0.0)
        # The norm of the same vector computed the other way round: a rotation apart.
        np.testing.assert_allclose(np.linalg.norm(tx_enu_m), S1_PAIR.baseline_m, rtol=1e-12)

    def test_waveform_properties_do_not_depend_on_the_geometry(self) -> None:
        for name in (
            "wavelength_m",
            "noise_power_in_band_w",
            "n_samples_per_pri",
            "delay_period_s",
        ):
            assert getattr(S1_PAIR, name) == getattr(S1_RADAR, name)


def _targets_enu_m() -> tuple[np.ndarray, np.ndarray]:
    """Three targets around the Duke site, with unequal ranges and velocities."""
    position_enu_m = np.array(
        [[3000.0, 9000.0, 1500.0], [-7000.0, 2000.0, 900.0], [500.0, -12000.0, 2500.0]]
    )
    velocity_enu_mps = np.array([[40.0, -70.0, 0.0], [-20.0, 5.0, 3.0], [0.0, 80.0, -1.0]])
    return position_enu_m, velocity_enu_mps


def _exact_bistatic_angle_rad(
    tx_enu_m: np.ndarray, rx_enu_m: np.ndarray, target_enu_m: np.ndarray
) -> float:
    """beta at the target, in exact rational arithmetic on the float inputs, rounded at the end.

    atan2(|a x b|, a . b) of the legs a and b, which shares no code with ``Radar.geometry``: every
    product and sum is exact, so only the final square root and atan2 round.
    """
    target = [Fraction(float(x)) for x in np.ravel(target_enu_m)]
    leg_tx = [Fraction(float(x)) - t for x, t in zip(tx_enu_m, target, strict=True)]
    leg_rx = [Fraction(float(x)) - t for x, t in zip(rx_enu_m, target, strict=True)]
    cross = (
        leg_tx[1] * leg_rx[2] - leg_tx[2] * leg_rx[1],
        leg_tx[2] * leg_rx[0] - leg_tx[0] * leg_rx[2],
        leg_tx[0] * leg_rx[1] - leg_tx[1] * leg_rx[0],
    )
    dot = sum(a * b for a, b in zip(leg_tx, leg_rx, strict=True))
    return math.atan2(math.sqrt(sum(c * c for c in cross)), float(dot))


class TestGeometry:
    @pytest.mark.parametrize("rx_site", [None, DUKE], ids=["rx-site-none", "rx-site-equal"])
    def test_a_collocated_radar_reproduces_the_monostatic_geometry_exactly(
        self, rx_site: Site | None
    ) -> None:
        """Catches any arithmetic the zero-baseline route does differently from 2R and 2 dR/dt.

        Exact equality, not a tolerance: R + R is 2R, a sum of two equal dot
        products is twice one, and two equal unit vectors have a cross product of exactly 0.
        """
        position_enu_m, velocity_enu_mps = _targets_enu_m()
        geometry = Radar(S1_TRANSMITTER, S1_RECEIVER, DUKE, rx_site).geometry(
            position_enu_m, velocity_enu_mps
        )
        range_m, azimuth_rad, elevation_rad = enu_to_range_azimuth_elevation_rad(position_enu_m)
        range_rate_mps = np.sum(velocity_enu_mps * position_enu_m / range_m[:, None], axis=-1)
        expected = TargetGeometry.monostatic(
            range_m, range_rate_mps, azimuth_rad=azimuth_rad, elevation_rad=elevation_rad
        )
        for name in expected.__dataclass_fields__:
            np.testing.assert_array_equal(
                getattr(geometry, name), getattr(expected, name), err_msg=name
            )

    def test_a_receding_target_has_a_positive_rate(self) -> None:
        """The repo-wide convention: d(R_b)/dt, positive when the route lengthens."""
        geometry = S1_RADAR.geometry(
            [[0.0, 10_000.0, 0.0]] * 2, [[0.0, 50.0, 0.0], [0.0, -50.0, 0.0]]
        )
        np.testing.assert_allclose(geometry.bistatic_range_rate_mps, [100.0, -100.0], rtol=1e-12)

    @pytest.mark.parametrize("site_index", [0, 1], ids=["on-transmitter", "on-receiver"])
    def test_a_target_standing_on_a_site_is_rejected(self, site_index: int) -> None:
        """Catches a zero range dividing through to silent NaN angles and rate.

        Warnings are errors in this suite, so this also proves the check comes
        before any 0/0 in the unit vectors.
        """
        on_site_m = S1_PAIR.sites_enu_m()[site_index]
        targets_m = np.stack([on_site_m, on_site_m + np.array([0.0, 5_000.0, 1_000.0])])
        with pytest.raises(ValueError, match=r"range > 0"):
            S1_PAIR.geometry(targets_m, np.zeros(3))

    @pytest.mark.parametrize(
        "range_m",
        [0.0, -5.0, math.nan, math.inf, [1.0e4, 0.0]],
        ids=["zero", "negative", "nan", "inf", "one-of-two-zero"],
    )
    def test_a_monostatic_target_on_the_site_is_rejected(
        self, range_m: float | list[float]
    ) -> None:
        """Catches a zero range reaching the radar equation as infinite power.

        A negative range gave a finite power and a negative delay, with no warning.
        """
        with pytest.raises(ValueError, match="off the site: range_m must be finite and > 0"):
            TargetGeometry.monostatic(range_m, 0.0)

    def test_a_monostatic_geometry_of_no_targets_is_allowed(self) -> None:
        """Catches a range check that refuses no targets, which ``test_signal.py`` builds."""
        assert TargetGeometry.monostatic(np.zeros(0), 0.0).range_tx_m.shape == (0,)

    def test_a_hand_built_geometry_must_agree_on_the_number_of_targets(self) -> None:
        good = TargetGeometry.monostatic([1.0e4, 2.0e4], 0.0)
        with pytest.raises(ValueError, match=r"bistatic_range_rate_mps must have shape \(2,\)"):
            TargetGeometry(**{**vars(good), "bistatic_range_rate_mps": np.zeros(3)})
        with pytest.raises(ValueError, match=r"aoa_rad must have shape \(2, 2\)"):
            TargetGeometry(**{**vars(good), "aoa_rad": np.zeros(2)})

    def test_a_hand_built_geometry_with_a_scalar_range_asks_for_one_per_target(self) -> None:
        """Catches "range_tx_m must have shape (1,), as range_tx_m": the field blamed on itself."""
        good = TargetGeometry.monostatic(1.0e4, 0.0)
        with pytest.raises(
            ValueError, match=r"range_tx_m must have shape \(n_targets,\); got \(\)"
        ):
            TargetGeometry(**{**vars(good), "range_tx_m": np.float64(1.0e4)})

    @pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
    @pytest.mark.parametrize(
        "name", ["position_enu_m", "velocity_enu_mps", "acceleration_enu_mps2"]
    )
    def test_a_motion_that_is_not_finite_is_named(self, name: str, value: float) -> None:
        """Catches an infinite position giving NaN angles, and a NaN velocity a NaN rate, silently.

        A NaN position was refused, but as a target on a site.
        """
        position_enu_m, velocity_enu_mps = _targets_enu_m()
        motion = {
            "position_enu_m": position_enu_m,
            "velocity_enu_mps": velocity_enu_mps,
            "acceleration_enu_mps2": np.ones((3, 3)),
        }
        motion[name][1, 2] = value
        with pytest.raises(ValueError, match=f"{name} must be finite"):
            S1_PAIR.geometry(**motion)

    @pytest.mark.parametrize("shape", [(), (2,), (2, 3), (3, 2)])
    @pytest.mark.parametrize("name", ["velocity_enu_mps", "acceleration_enu_mps2"])
    def test_a_velocity_or_acceleration_of_the_wrong_shape_is_named(
        self, name: str, shape: tuple[int, ...]
    ) -> None:
        """Catches a scalar taken as (v, v, v), and numpy's broadcast error naming no argument."""
        position_enu_m, velocity_enu_mps = _targets_enu_m()
        motion = {"velocity_enu_mps": velocity_enu_mps, "acceleration_enu_mps2": np.ones((3, 3))}
        motion[name] = np.ones(shape)
        expected = rf"{name} must have shape \(3,\), \(1, 3\) or \(n_targets, 3\) = \(3, 3\)"
        with pytest.raises(ValueError, match=expected):
            S1_PAIR.geometry(position_enu_m, **motion)

    @pytest.mark.parametrize("shape", [(), (4,), (3, 2), (2, 2, 3)])
    def test_a_position_of_the_wrong_shape_is_named(self, shape: tuple[int, ...]) -> None:
        """Catches a scalar taken as (p, p, p), and numpy's broadcast error naming no argument."""
        with pytest.raises(ValueError, match=r"position_enu_m must have shape \(3,\) or"):
            S1_PAIR.geometry(np.full(shape, 5_000.0), np.zeros(3))

    @pytest.mark.parametrize("shape", [(3,), (1, 3)])
    def test_one_velocity_and_acceleration_may_serve_every_target(
        self, shape: tuple[int, ...]
    ) -> None:
        """Catches a shape guard that refuses a vector shared by all targets, as one per target."""
        position_enu_m, _ = _targets_enu_m()
        velocity_mps, acceleration_mps2 = np.array([40.0, -70.0, 5.0]), np.array([3.0, -9.0, 1.0])
        one_each = S1_PAIR.geometry(
            position_enu_m,
            np.broadcast_to(velocity_mps, (3, 3)),
            acceleration_enu_mps2=np.broadcast_to(acceleration_mps2, (3, 3)),
        )
        shared = S1_PAIR.geometry(
            position_enu_m,
            velocity_mps.reshape(shape),
            acceleration_enu_mps2=acceleration_mps2.reshape(shape),
        )
        for name in ("bistatic_range_rate_mps", "bistatic_range_acceleration_mps2"):
            np.testing.assert_array_equal(getattr(shared, name), getattr(one_each, name))

    @pytest.mark.parametrize("fraction", [1.0e-5, 1.0e-3, 0.5, 1.0 - 1.0e-3])
    def test_a_target_on_the_baseline_is_forward_scatter(self, fraction: float) -> None:
        """beta = pi and R_b = L, to the exact angle of the target's float position.

        Catches the law of cosines, whose arc cosine near -1 turns a cosine error d into an angle
        error sqrt(2 d): 4.4e-7 rad off 20 m from a site (fraction 1e-3), 3.7e-6 rad at 0.2 m.
        The atan2 form meets the exact angle to a few ulps of pi, so atol 1e-14.
        """
        tx_enu_m, rx_enu_m = S1_PAIR.sites_enu_m()
        on_baseline_m = tx_enu_m + fraction * (rx_enu_m - tx_enu_m)
        geometry = S1_PAIR.geometry(on_baseline_m, np.zeros(3))
        exact_rad = _exact_bistatic_angle_rad(tx_enu_m, rx_enu_m, on_baseline_m)
        np.testing.assert_allclose(geometry.bistatic_angle_rad, exact_rad, rtol=0.0, atol=1e-14)
        np.testing.assert_allclose(geometry.bistatic_angle_rad, np.pi, rtol=0.0, atol=1e-9)
        np.testing.assert_allclose(geometry.bistatic_range_m, S1_PAIR.baseline_m, rtol=1e-12)

    def test_a_target_nearly_in_line_beyond_a_site_has_a_small_bistatic_angle(self) -> None:
        """beta about 2e-7 rad: 10 km beyond the receiver, 3 mm off the baseline's line.

        Catches the law of cosines, 0.64 % off here, as its arc cosine near 1 loses half the
        digits. The atan2 form is 6e-11 off the exact angle; rtol 1e-9 bounds the rounding of
        the 1e4 m position, about 1e-16 rad.
        """
        tx_enu_m, rx_enu_m = S1_PAIR.sites_enu_m()
        along = (rx_enu_m - tx_enu_m) / S1_PAIR.baseline_m
        across = np.cross(along, [0.0, 0.0, 1.0])
        target_m = rx_enu_m + 10_000.0 * along + 3.0e-3 * across / np.linalg.norm(across)
        geometry = S1_PAIR.geometry(target_m, np.zeros(3))
        exact_rad = _exact_bistatic_angle_rad(tx_enu_m, rx_enu_m, target_m)
        assert 1.5e-7 < exact_rad < 2.5e-7
        np.testing.assert_allclose(geometry.bistatic_angle_rad, exact_rad, rtol=1e-9)

    def test_the_isosceles_right_triangle_has_a_right_bistatic_angle(self) -> None:
        """R_T = R_R = L / sqrt(2) puts the target at the corner of half a square: beta = pi / 2."""
        tx_enu_m, rx_enu_m = S1_PAIR.sites_enu_m()
        baseline_vector_m = rx_enu_m - tx_enu_m
        across = np.cross(baseline_vector_m, [0.0, 0.0, 1.0])
        target_m = (tx_enu_m + rx_enu_m) / 2.0 + across / np.linalg.norm(
            across
        ) * S1_PAIR.baseline_m / 2.0
        geometry = S1_PAIR.geometry(target_m, np.zeros(3))
        # A handful of float64 operations on 2e4 m lengths.
        np.testing.assert_allclose(
            geometry.range_tx_m, S1_PAIR.baseline_m / np.sqrt(2.0), rtol=1e-12
        )
        np.testing.assert_allclose(geometry.bistatic_angle_rad, np.pi / 2.0, rtol=1e-12)

    def test_the_rate_is_twice_the_speed_times_cos_half_beta_along_the_bisector(self) -> None:
        """Willis §6.1: a target moving along the bisector has rate 2 v cos(beta / 2).

        Unequal from the monostatic 2v, so a rate that ignores the second
        site's direction cannot pass; moving away from the baseline, so positive.
        """
        tx_enu_m, rx_enu_m = S1_PAIR.sites_enu_m()
        midpoint_m = (tx_enu_m + rx_enu_m) / 2.0
        across = np.cross(rx_enu_m - tx_enu_m, [0.0, 0.0, 1.0])
        bisector = across / np.linalg.norm(across)
        target_m = midpoint_m + 15_000.0 * bisector
        speed_mps = 80.0
        geometry = S1_PAIR.geometry(target_m, speed_mps * bisector)
        expected_mps = 2.0 * speed_mps * np.cos(geometry.bistatic_angle_rad / 2.0)
        assert 0.3 < geometry.bistatic_angle_rad[0] < 2.0  # far from both degenerate cases
        np.testing.assert_allclose(geometry.bistatic_range_rate_mps, expected_mps, rtol=1e-9)

    def test_motion_along_the_baseline_does_not_change_the_route(self) -> None:
        """The bistatic-only null: one range shortens as fast as the other lengthens."""
        tx_enu_m, rx_enu_m = S1_PAIR.sites_enu_m()
        along = (rx_enu_m - tx_enu_m) / S1_PAIR.baseline_m
        geometry = S1_PAIR.geometry(tx_enu_m + 0.4 * (rx_enu_m - tx_enu_m), 80.0 * along)
        # A cancellation to a true null: round-off on an 80 m/s scale.
        np.testing.assert_allclose(geometry.bistatic_range_rate_mps, 0.0, atol=1e-9)

    def test_look_angles_are_measured_in_each_site_frame_whatever_the_origin(self) -> None:
        """Catches departure angles read in the receiver's frame instead of the transmitter's.

        The same targets, given about either site, must give the same angles.
        Over this 19.6 km baseline the two frames' north axes differ by about
        0.09 deg of azimuth (the meridians converge), which is also asserted, so
        the test cannot pass by the frames being aligned.
        """
        latitude_deg = np.array([35.95, 36.05, 35.90])
        longitude_deg = np.array([-78.85, -78.70, -79.00])
        altitude_m = np.array([1500.0, 3000.0, 800.0])
        about_rx_m = geodetic_to_enu_m(
            latitude_deg, longitude_deg, altitude_m, 36.0025, -78.941, 60.0
        )
        about_tx_m = geodetic_to_enu_m(
            latitude_deg, longitude_deg, altitude_m, 35.8775, -78.7875, 25.0
        )
        from_rx = S1_PAIR.geometry(about_rx_m, np.zeros(3))
        from_tx = S1_PAIR.geometry(about_tx_m, np.zeros(3), origin=RDU)
        # Rotations of 2e4 m vectors in float64.
        np.testing.assert_allclose(from_rx.aod_rad, from_tx.aod_rad, rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(from_rx.aoa_rad, from_tx.aoa_rad, rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(from_rx.range_tx_m, from_tx.range_tx_m, rtol=1e-12)
        tx_enu_m, _ = S1_PAIR.sites_enu_m()
        _, azimuth_in_rx_axes_rad, _ = enu_to_range_azimuth_elevation_rad(about_rx_m - tx_enu_m)
        assert np.all(np.abs(azimuth_in_rx_axes_rad - from_rx.aod_rad[:, 0]) > np.radians(0.05))


# --- Scenario 005: a continuous noise code ---

NOISE_TRANSMITTER = Transmitter(9.8e9, 8.0e6, 1.0, 30.0, 50.0e-6, 20.0e3, waveform="noise")
DUKE = Site(36.0025, -78.941, 60.0)


def test_a_noise_codes_batch_is_its_pulse_at_duty_one():
    """The correlation batch stands in for the pulse: PRF is the batch rate, 400 samples a batch."""
    radar = Radar(NOISE_TRANSMITTER, Receiver(8.0e6, 30.0, 3.0), DUKE)
    assert NOISE_TRANSMITTER.duty_cycle_linear == 1.0
    assert radar.n_samples_per_chirp == radar.n_samples_per_pri == 400


def test_a_noise_code_fills_the_sampled_band():
    """A white code over f_s has bandwidth f_s; any other bandwidth labels a band not sent."""
    with pytest.raises(ValueError, match="fills the sampled band"):
        Radar(NOISE_TRANSMITTER, Receiver(16.0e6, 30.0, 3.0), DUKE)


def test_a_noise_code_folds_no_delay():
    """Batched correlation reads each lag whole: no delay period, so no range folds."""
    radar = Radar(NOISE_TRANSMITTER, Receiver(8.0e6, 30.0, 3.0), DUKE)
    assert math.isinf(radar.delay_period_s)
    assert math.isinf(radar.range_period_m)


def test_a_noise_codes_batch_must_fill_its_pri():
    """A continuous code has no gap: a batch shorter than the PRI would drop samples unseen."""
    gapped = Transmitter(9.8e9, 8.0e6, 1.0, 30.0, 50.0e-6, 10.0e3, waveform="noise")
    with pytest.raises(ValueError, match="fills its PRI"):
        Radar(gapped, Receiver(8.0e6, 30.0, 3.0), DUKE)


class TestRouteAcceleration:
    def test_acceleration_is_the_second_difference_of_the_route_over_a_short_arc(self) -> None:
        """Catches a dropped turning term: R'' = u.a + (|v|^2 - R'^2)/R on each leg.

        A bistatic target with velocity across both lines of sight and its own acceleration;
        the central second difference of R_b over +-1 ms agrees to rtol 1e-6 (its truncation
        error is of order jerk-free h^2 R'''' / 12, far smaller).
        """
        position_m = np.array([[4000.0, 9000.0, 1500.0], [-2000.0, 6000.0, 800.0]])
        velocity_mps = np.array([[150.0, -80.0, 20.0], [-60.0, 200.0, -5.0]])
        acceleration_mps2 = np.array([[3.0, -9.0, 1.0], [0.0, 25.0, -4.0]])
        step_s = 1.0e-3

        def route_m(time_s: float) -> np.ndarray:
            moved_m = position_m + velocity_mps * time_s + acceleration_mps2 * time_s**2 / 2
            return S1_PAIR.geometry(moved_m, velocity_mps).bistatic_range_m

        second_difference = (route_m(step_s) - 2 * route_m(0.0) + route_m(-step_s)) / step_s**2
        geometry = S1_PAIR.geometry(
            position_m, velocity_mps, acceleration_enu_mps2=acceleration_mps2
        )
        np.testing.assert_allclose(
            geometry.bistatic_range_acceleration_mps2, second_difference, rtol=1e-6
        )

    def test_without_an_acceleration_the_route_holds_its_rate(self) -> None:
        """No acceleration given is zero, not the turning term: trajectory scenarios stay put."""
        geometry = S1_PAIR.geometry([[4000.0, 9000.0, 1500.0]], [[150.0, -80.0, 20.0]])
        np.testing.assert_array_equal(geometry.bistatic_range_acceleration_mps2, [0.0])

    def test_monostatic_acceleration_is_twice_the_radial(self) -> None:
        geometry = TargetGeometry.monostatic(2500.0, -340.0, radial_acceleration_mps2=-147.1)
        np.testing.assert_array_equal(geometry.bistatic_range_acceleration_mps2, [-294.2])


class TestGuardsName:
    """Each public argument a guard refuses is named, with its range, in the error."""

    @pytest.mark.parametrize(
        ("name", "value"),
        [
            *[
                (name, value)
                for name in (
                    "range_m",
                    "radial_velocity_mps",
                    "azimuth_rad",
                    "elevation_rad",
                    "radial_acceleration_mps2",
                )
                for value in (math.nan, math.inf, -math.inf)
            ],
            ("range_m", 0.0),
        ],
    )
    def test_a_monostatic_argument_out_of_range_is_refused_by_name(
        self, name: str, value: float
    ) -> None:
        """Catches a NaN or infinite velocity, angle or acceleration passing to a NaN Doppler."""
        arguments = {"range_m": 1.0e4, "radial_velocity_mps": 0.0, name: value}
        with pytest.raises(ValueError, match=name):
            TargetGeometry.monostatic(**arguments)

    @pytest.mark.parametrize(
        ("range_m", "radial_velocity_mps", "name"),
        [(np.ones((2, 2)), 1.0, "range_m"), ([1.0, 2.0], [1.0, 2.0, 3.0], "radial_velocity_mps")],
        ids=["two-d-range", "three-rates-for-two"],
    )
    def test_a_monostatic_argument_of_the_wrong_shape_is_refused_by_name(
        self, range_m: object, radial_velocity_mps: object, name: str
    ) -> None:
        """Catches the error blaming range_tx_m, or naming no argument at all."""
        with pytest.raises(ValueError, match=f"^{name}"):
            TargetGeometry.monostatic(range_m, radial_velocity_mps)

    def test_a_hand_built_geometry_that_is_not_finite_is_refused_by_name(self) -> None:
        """Catches a NaN route rate reaching the generators as a NaN cube."""
        good = TargetGeometry.monostatic([1.0e4, 2.0e4], 0.0)
        with pytest.raises(ValueError, match="bistatic_range_rate_mps"):
            TargetGeometry(**{**vars(good), "bistatic_range_rate_mps": np.array([0.0, np.nan])})

    @pytest.mark.parametrize(
        ("build", "name"),
        [
            (lambda: Radar(None, S1_RECEIVER, DUKE), "transmitter"),
            (lambda: Radar(S1_TRANSMITTER, "rx", DUKE), "receiver"),
            (lambda: Radar(S1_TRANSMITTER, S1_RECEIVER, None), "tx_site"),
            (lambda: Radar(S1_TRANSMITTER, S1_RECEIVER, DUKE, "x"), "rx_site"),
            (lambda: S1_RADAR.geometry([1.0, 2.0, 3.0], [0.0, 0.0, 0.0], origin="x"), "origin"),
            (lambda: dataclasses.replace(S1_TRANSMITTER, prf_hz=True), "prf_hz"),
        ],
        ids=["transmitter", "receiver", "tx-site", "rx-site", "origin", "bool-prf"],
    )
    def test_an_argument_of_the_wrong_type_is_refused_by_name(
        self, build: Callable[[], object], name: str
    ) -> None:
        """Catches an AttributeError deep inside, or True taken as a PRF of 1 Hz."""
        with pytest.raises(TypeError, match=name):
            build()
