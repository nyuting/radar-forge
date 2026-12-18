"""The data chip, the tone interpolators, the polynomial-phase estimators and their bound.

Fast tests use noiseless tones and chips built from the range-frequency model, where the
truth is exact. The slow tests are a Monte Carlo: the chip of scenario 004's own
noiseless chain plus compressed noise, 500 trials, and the jerk. A trial adds
white noise matched-filtered along range, the chip's noise statistics (the keystone and the
Doppler-rate filter resample slow time near-unitarily); the chain itself runs once.
"""

from __future__ import annotations

import dataclasses
import re
from pathlib import Path

import numpy as np
import pytest

from radar_forge import datachip
from radar_forge.constants import SPEED_OF_LIGHT_MPS
from radar_forge.datachip import (
    FINE_METHODS,
    ChipProcessing,
    DataChip,
    cramer_rao_bounds,
    crop_range_doppler,
    crop_slow_time,
    estimate_fine,
    estimate_tone,
)
from radar_forge.dsp import delay_bin_centres_m, doppler_bin_centres_mps, matched_filter
from radar_forge.migration import compensate_migration, integrated_peak, pulse_compress
from radar_forge.pipeline import synthesise
from radar_forge.scenario import load_scenario, truth_geometry
from radar_forge.signal import lfm_chirp

REPO = Path(__file__).resolve().parents[1]

# Scenario 004's waveform: 9.8 GHz, 500 MHz LFM of 0.5 us at 600 MHz, PRF 50 kHz.
CARRIER_HZ, BANDWIDTH_HZ, CHIRP_S = 9.8e9, 500.0e6, 0.5e-6
SAMPLE_RATE_HZ, PRF_HZ, N_PULSES = 600.0e6, 50.0e3, 1024
WAVELENGTH_M = SPEED_OF_LIGHT_MPS / CARRIER_HZ
BIN_M = SPEED_OF_LIGHT_MPS / SAMPLE_RATE_HZ
# The nominal integrated SNR, 28.886 dB: the 004 configs' expected_snr_db.
NOMINAL_SNR = 10 ** (28.886 / 10)
TONE_METHODS = FINE_METHODS[:5]


def _processing(noise_power_w: float = 1.0, fold_factor: int = 0) -> ChipProcessing:
    return ChipProcessing(
        CARRIER_HZ,
        BANDWIDTH_HZ,
        SAMPLE_RATE_HZ,
        PRF_HZ,
        noise_power_w,
        keystone_applied=True,
        fold_factor=fold_factor,
    )


def _tone(offset_bins: float, n: int = 1024) -> np.ndarray:
    return np.exp(2j * np.pi * (100.0 + offset_bins) * np.arange(n) / n)


def _model_chip(
    delay_bins: float,
    rate_mps: float,
    acceleration_mps2: float = 0.0,
    jerk_mps3: float = 0.0,
    n_range: int = 33,
) -> np.ndarray:
    """A keystoned chip from the range-frequency model, the chirp's own spectrum, unit peak."""
    n_fft = 512
    frequency_hz = np.fft.fftfreq(n_fft, 1.0 / SAMPLE_RATE_HZ)
    spectrum = np.abs(np.fft.fft(lfm_chirp(BANDWIDTH_HZ, CHIRP_S, SAMPLE_RATE_HZ), n_fft)) ** 2
    tau_s = np.arange(N_PULSES)[:, None] / PRF_HZ
    scale = CARRIER_HZ / (CARRIER_HZ + frequency_hz)
    phase_m = (
        (CARRIER_HZ + frequency_hz) * delay_bins * BIN_M
        + CARRIER_HZ * rate_mps * tau_s
        + CARRIER_HZ * scale * acceleration_mps2 * tau_s**2 / 2
        + CARRIER_HZ * scale**2 * jerk_mps3 * tau_s**3 / 6
    )
    chip = np.fft.ifft(spectrum * np.exp(-2j * np.pi * phase_m / SPEED_OF_LIGHT_MPS), axis=1)
    return chip[:, :n_range] / np.abs(chip).max()


def _compressed_noise(rng: np.random.Generator, n_range: int, power_w: float) -> np.ndarray:
    """White noise matched-filtered along range, ``power_w`` per compressed cell.

    The fully overlapped part of the correlation of n_range + n_ref - 1 white samples: the
    compressed noise of any n_range cells of a longer record.
    """
    reference = lfm_chirp(BANDWIDTH_HZ, CHIRP_S, SAMPLE_RATE_HZ)
    sigma = np.sqrt(power_w / reference.size / 2)
    white = rng.normal(0, sigma, (N_PULSES, n_range + reference.size - 1, 2)) @ [1, 1j]
    full = matched_filter(white, reference, axis=1)
    return full[:, reference.size - 1 : reference.size - 1 + n_range]


def _settings_fields(scenario: object) -> dict[str, object]:
    """A scenario's [migration] table as compensate_migration's keyword arguments."""
    settings = scenario.migration  # type: ignore[attr-defined]
    return {
        "method": settings.method,
        "keystone": settings.keystone,
        "fold_factor_max": settings.fold_factor_max,
        "accelerations_mps2": settings.accelerations_mps2,
    }


class TestChip:
    def test_slow_time_chip_round_trips_exactly_and_clips_at_the_edge(self) -> None:
        """Integer cells map back with ==, metres are the parent's values, an edge clips."""
        parent = np.arange(8 * 40).reshape(8, 40) * (1 + 1j)
        range_m = delay_bin_centres_m(40, SAMPLE_RATE_HZ, range_gate_start_m=4800.0)
        rate_mps = doppler_bin_centres_mps(8, 1 / PRF_HZ, WAVELENGTH_M)
        chip = crop_slow_time(
            parent,
            2,
            range_bin_centres_m=range_m,
            rate_bin_centres_mps=rate_mps,
            processing=_processing(),
            half_width_bins=4,
        )
        assert chip.data.shape == (8, 7) and chip.range_offset == 0
        rows, cols = np.meshgrid(np.arange(8), np.arange(7), indexing="ij")
        parent_rows, parent_cols = chip.parent_index(rows, cols)
        np.testing.assert_array_equal(parent[parent_rows, parent_cols], chip.data)
        np.testing.assert_array_equal(chip.range_bin_centres_m, range_m[:7])
        np.testing.assert_allclose(chip.range_at_m(3.25), range_m[0] + 3.25 * BIN_M, rtol=1e-12)
        np.testing.assert_array_equal(chip.rate_bin_centres_mps, rate_mps)

    def test_doppler_chip_wraps_across_the_fold_and_keeps_the_parents_rates(self) -> None:
        """A Doppler crop through bin 0 takes the circle's far end, rate jump included."""
        parent = np.arange(16 * 40).reshape(16, 40) + 0j
        range_m = delay_bin_centres_m(40, SAMPLE_RATE_HZ)
        rate_mps = doppler_bin_centres_mps(16, 1 / PRF_HZ, WAVELENGTH_M)
        chip = crop_range_doppler(
            parent,
            1,
            38,
            range_bin_centres_m=range_m,
            rate_bin_centres_mps=rate_mps,
            processing=_processing(),
            half_width_bins=3,
        )
        assert chip.domain == "doppler" and chip.data.shape == (7, 5)
        rows, cols = np.meshgrid(np.arange(7), np.arange(5), indexing="ij")
        parent_rows, parent_cols = chip.parent_index(rows, cols)
        np.testing.assert_array_equal(parent_rows[:, 0], [14, 15, 0, 1, 2, 3, 4])
        np.testing.assert_array_equal(parent[parent_rows, parent_cols], chip.data)
        np.testing.assert_array_equal(chip.rate_bin_centres_mps, rate_mps[parent_rows[:, 0]])

    @pytest.mark.parametrize(
        ("crop", "name", "value", "error"),
        [
            *(
                (crop, name, value, error)
                for crop in ("slow_time", "range_doppler")
                for name, value, error in (
                    ("centre_range_bin", 20.0, TypeError),
                    ("centre_range_bin", 20.5, TypeError),
                    ("centre_range_bin", -1, ValueError),
                    ("centre_range_bin", 40, ValueError),
                    ("half_width_bins", 0, ValueError),
                    ("half_width_bins", np.nan, TypeError),
                    ("half_width_bins", 4.0, TypeError),
                )
            ),
            ("range_doppler", "centre_doppler_bin", 3.0, TypeError),
        ],
    )
    def test_a_bad_centre_or_half_width_is_refused_by_the_callers_name(
        self, crop: str, name: str, value: object, error: type[Exception]
    ) -> None:
        """The error names the argument at fault and the value it got, never another's."""
        arguments: dict[str, object] = {
            "centre_range_bin": 20,
            "range_bin_centres_m": np.arange(40.0),
            "rate_bin_centres_mps": np.arange(16.0),
            "processing": _processing(),
            "half_width_bins": 4,
        }
        if crop == "range_doppler":
            arguments["centre_doppler_bin"] = 3
        arguments[name] = value
        with pytest.raises(error, match=f"^{name} must.*got {value}"):
            if crop == "slow_time":
                crop_slow_time(np.ones((16, 40), complex), **arguments)  # type: ignore[arg-type]
            else:
                crop_range_doppler(np.ones((16, 40), complex), **arguments)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        ("name", "value", "error"),
        [
            ("noise_power_w", 0.0, ValueError),
            ("noise_power_w", -1.0, ValueError),
            ("noise_power_w", np.inf, ValueError),
            ("noise_power_w", np.nan, ValueError),
            ("carrier_frequency_hz", 0.0, ValueError),
            ("bandwidth_hz", -1.0, ValueError),
            ("sample_rate_hz", np.inf, ValueError),
            ("prf_hz", np.nan, ValueError),
            ("keystone_applied", 1, TypeError),
            ("fold_factor", 1.0, TypeError),
            ("compensated_acceleration_mps2", np.inf, ValueError),
            ("compensated_jerk_mps3", np.nan, ValueError),
            ("band_centre_hz", -np.inf, ValueError),
            ("band_extent_hz", 0.0, ValueError),
            ("band_extent_hz", np.nan, ValueError),
            ("noise_range_correlation", (), ValueError),
            ("noise_range_correlation", (0.5, 0.1), ValueError),
            ("noise_range_correlation", (1.0, np.inf), ValueError),
            ("noise_range_correlation", (1.0, 1.5), ValueError),
            ("noise_range_correlation", [1.0], TypeError),
        ],
    )
    def test_chip_processing_refuses_each_bad_field_by_name(
        self, name: str, value: object, error: type[Exception]
    ) -> None:
        """noise_power_w = 0 gave an infinite SNR and nan bounds; each field is now checked."""
        with pytest.raises(error, match=f"^{name} must"):
            dataclasses.replace(_processing(), **{name: value})

    @pytest.mark.parametrize(
        ("crop", "parent", "range_axis", "rate_axis", "name"),
        [
            (crop, parent, range_axis, rate_axis, name)
            for crop, data_name in (("slow_time", "data_rfst"), ("range_doppler", "data_rv"))
            for parent, range_axis, rate_axis, name in (
                (np.ones(40, complex), 40, 16, data_name),
                (np.ones((16, 40, 2, 2), complex), 40, 16, data_name),
                (np.ones((0, 40), complex), 40, 0, data_name),
                (np.ones((16, 0), complex), 0, 16, data_name),
                (np.ones((16, 40), complex), 39, 16, "range_bin_centres_m"),
                (np.ones((16, 40), complex), 40, 17, "rate_bin_centres_mps"),
            )
        ],
    )
    def test_a_parent_not_2d_or_3d_or_an_axis_not_its_length_is_refused(
        self, crop: str, parent: np.ndarray, range_axis: int, rate_axis: int, name: str
    ) -> None:
        """A range axis one short cut the chip's metres short in silence; 0 pulses made a chip."""
        arguments: dict[str, object] = {
            "range_bin_centres_m": np.arange(float(range_axis)),
            "rate_bin_centres_mps": np.arange(float(rate_axis)),
            "processing": _processing(),
        }
        with pytest.raises(ValueError, match=rf"^{name} must"):
            if crop == "slow_time":
                crop_slow_time(parent, 20, **arguments)  # type: ignore[arg-type]
            else:
                crop_range_doppler(parent, 3, 20, **arguments)  # type: ignore[arg-type]

    def test_a_0d_integer_array_is_an_integer_as_count_takes_it(self) -> None:
        """_integer refused np.array(20) where _validation.count, its sibling, takes one."""
        chip = crop_range_doppler(
            np.ones((16, 40), complex),
            np.array(3),
            np.array(20),
            range_bin_centres_m=np.arange(40.0),
            rate_bin_centres_mps=np.arange(16.0),
            processing=dataclasses.replace(_processing(), fold_factor=np.array(1)),
            half_width_bins=np.array(4),
        )
        assert (chip.axis0_offset, chip.range_offset) == (15, 16)

    def test_a_sixteen_bin_chip_keeps_the_target_energy(self) -> None:
        """+-16 range bins keep all but 0.05 dB of a compressed echo, worst offset.

        The echo is the chirp's own autocorrelation at 41 sub-bin offsets (computed -0.040 dB;
        +-4 bins would lose 0.144 dB).
        """
        n_fft = 8192
        spectrum = np.abs(np.fft.fft(lfm_chirp(BANDWIDTH_HZ, CHIRP_S, SAMPLE_RATE_HZ), n_fft)) ** 2
        index = np.fft.fftfreq(n_fft) * n_fft
        worst_db = 0.0
        for offset in np.linspace(-0.5, 0.5, 41):
            energy = (
                np.abs(
                    np.fft.ifft(spectrum * np.exp(-2j * np.pi * index * (1000 + offset) / n_fft))
                )
                ** 2
            )
            peak = int(np.argmax(energy))
            worst_db = min(
                worst_db, 10 * np.log10(energy[peak - 16 : peak + 17].sum() / energy.sum())
            )
        assert worst_db >= -0.05


class TestTone:
    @pytest.mark.parametrize(
        ("method", "bound"),
        [("quinn", 2e-6), ("jacobsen", 2e-6), ("candan", 1e-6), ("aboutanios_mulgrew", 1e-9)],
    )
    def test_interpolator_bias_on_a_noiseless_tone(self, method: str, bound: float) -> None:
        """The largest error over offsets in [-0.5, 0.5] on a 1024-point tone.

        Quinn and Jacobsen are biased O(1/N^2) (computed 1.18e-6), Candan corrects most of it
        (3.9e-7), and two Aboutanios-Mulgrew iterations reach rounding (5e-13).
        """
        errors = [
            abs(estimate_tone(_tone(o), method=method) - 100 - o)
            for o in np.linspace(-0.5, 0.5, 101)
        ]
        assert max(errors) <= bound

    def test_parabolic_interpolation_is_biased_by_nearly_a_quarter_of_a_bin(self) -> None:
        """The vertex through |X| misses a rectangular-window tone by up to 0.234 bins."""
        errors = [
            abs(estimate_tone(_tone(o), method="parabolic") - 100 - o)
            for o in np.linspace(-0.5, 0.5, 101)
        ]
        assert 0.23 < max(errors) < 0.24

    @pytest.mark.parametrize("method", TONE_METHODS)
    def test_a_tone_just_below_bin_zero_folds_into_zero_to_n(self, method: str) -> None:
        """A tone 1e-16 bins below bin 0 returns a value in [0, N), not N itself."""
        tone = np.exp(2j * np.pi * -1e-16 * np.arange(64) / 64)
        assert 0.0 <= estimate_tone(tone, method=method) < 64.0

    @pytest.mark.parametrize(
        "samples",
        [np.array(1 + 0j), np.ones((4, 4), complex), np.array([], complex), np.ones(2, complex)],
        ids=["0-d", "2-D", "empty", "two samples"],
    )
    def test_samples_not_one_tone_of_three_or_more_are_refused(self, samples: np.ndarray) -> None:
        with pytest.raises(ValueError, match="samples"):
            estimate_tone(samples)

    def test_an_infinite_sample_is_refused(self) -> None:
        samples = _tone(0.3)
        samples[5] = np.inf
        with pytest.raises(ValueError, match="samples"):
            estimate_tone(samples)

    @pytest.mark.parametrize(
        ("n_iterations", "error"),
        [(0, ValueError), (-1, ValueError), (2.0, TypeError), (np.nan, TypeError)],
    )
    def test_n_iterations_must_be_a_positive_integer(
        self, n_iterations: object, error: type[Exception]
    ) -> None:
        with pytest.raises(error, match="n_iterations"):
            estimate_tone(_tone(0.3), n_iterations=n_iterations)  # type: ignore[arg-type]

    def test_parabolic_is_bias_limited_while_aboutanios_mulgrew_reaches_the_bound(self) -> None:
        """At 28.89 dB integrated SNR, parabolic RMSE exceeds 3 CRB; A&M stays <= 1.15.

        400 trials, offsets uniform over a bin: the RMSE ratio is known to about 3.5 %.
        """
        rng = np.random.default_rng(20261106)
        n = 1024
        noise_sigma = np.sqrt(n / NOMINAL_SNR / 2)
        bound_bins = np.sqrt(6 / (NOMINAL_SNR / n * n * (n**2 - 1))) * n / (2 * np.pi)
        errors: dict[str, list[float]] = {"parabolic": [], "aboutanios_mulgrew": []}
        # One noisy tone a trial, every estimator on the same draw.
        for _ in range(400):
            offset = rng.uniform(-0.5, 0.5)
            samples = _tone(offset) + rng.normal(0, noise_sigma, (n, 2)) @ [1, 1j]
            for method, found in errors.items():
                found.append(estimate_tone(samples, method=method) - 100 - offset)
        ratio = {m: np.sqrt(np.mean(np.square(e))) / bound_bins for m, e in errors.items()}
        assert ratio["parabolic"] > 3.0
        assert ratio["aboutanios_mulgrew"] <= 1.15


class TestBound:
    def test_constant_rate_bound_is_the_closed_form_of_range_rate_and_phase(self) -> None:
        """The three-parameter bound, phase eliminated by hand (Schur complement).

        With k = 2 pi (f0 + f) / c, sigma^2 its variance over the band ((2 pi / c)^2 B^2 / 12)
        and t from pulse 0: var(R0) = D / (2 rho sigma^2 (D - sigma^2 mean(t)^2)),
        var(rate) = 1 / (2 rho (k0^2 + sigma^2) var(t)), D = k0^2 var(t) + sigma^2 mean(t^2).
        These are the delay bound c / (2 pi beta sqrt(2 rho)) inflated 3.2e-4 by the walk's
        coupling, and Rife and Boorstyn's tone bound tightened 1e-4 by it. rtol 1e-9: a 3 x 3
        inverse.
        """
        bound = cramer_rao_bounds(
            NOMINAL_SNR,
            n_pulses=N_PULSES,
            carrier_frequency_hz=CARRIER_HZ,
            bandwidth_hz=BANDWIDTH_HZ,
            prf_hz=PRF_HZ,
        )
        time_s = np.arange(N_PULSES) / PRF_HZ
        k0 = 2 * np.pi / WAVELENGTH_M
        spread = (2 * np.pi / SPEED_OF_LIGHT_MPS) ** 2 * BANDWIDTH_HZ**2 / 12
        d = k0**2 * time_s.var() + spread * np.mean(time_s**2)
        range_m = np.sqrt(d / (2 * NOMINAL_SNR * spread * (d - spread * time_s.mean() ** 2)))
        rate_mps = 1 / np.sqrt(2 * NOMINAL_SNR * (k0**2 + spread) * time_s.var())
        np.testing.assert_allclose(bound.sigma_bistatic_range_m, range_m, rtol=1e-9)
        np.testing.assert_allclose(bound.sigma_bistatic_range_rate_mps, rate_mps, rtol=1e-9)
        tone_mps = (
            WAVELENGTH_M * PRF_HZ / (2 * np.pi) * np.sqrt(6 / (NOMINAL_SNR * (N_PULSES**2 - 1)))
        )
        np.testing.assert_allclose(bound.sigma_bistatic_range_rate_mps, tone_mps, rtol=2e-4)
        assert np.isnan(bound.sigma_bistatic_range_acceleration_mps2)

    def test_acceleration_bound_is_peleg_porats_quadratic_coefficient(self) -> None:
        """var(c2) >= 90 / (rho N^4) for large N, so std(a) = lambda/(pi T^2) sqrt(90/(rho N^4))."""
        bound = cramer_rao_bounds(
            NOMINAL_SNR,
            n_pulses=N_PULSES,
            carrier_frequency_hz=CARRIER_HZ,
            bandwidth_hz=BANDWIDTH_HZ,
            prf_hz=PRF_HZ,
            polynomial_order=2,
        )
        expected = WAVELENGTH_M * PRF_HZ**2 / np.pi * np.sqrt(90 / (NOMINAL_SNR * N_PULSES**4))
        # rtol 1e-2: the large-N form drops terms of order 1/N.
        np.testing.assert_allclose(
            bound.sigma_bistatic_range_acceleration_mps2, expected, rtol=1e-2
        )

    @pytest.mark.parametrize(
        ("order", "error"), [(0, ValueError), (4, ValueError), (2.0, TypeError)]
    )
    def test_an_order_outside_one_to_three_gives_the_whole_range(
        self, order: object, error: type[Exception]
    ) -> None:
        """Order 0 said "1 <= polynomial_order" and 4 "1, 2 or 3": one message, the true range."""
        expected = (
            rf"^polynomial_order must be an integer, 1, 2 or 3; got {re.escape(repr(order))}\.$"
        )
        with pytest.raises(error, match=expected):
            cramer_rao_bounds(
                NOMINAL_SNR,
                n_pulses=N_PULSES,
                carrier_frequency_hz=CARRIER_HZ,
                bandwidth_hz=BANDWIDTH_HZ,
                prf_hz=PRF_HZ,
                polynomial_order=order,  # type: ignore[arg-type]
            )

    @pytest.mark.parametrize(
        ("name", "value", "error"),
        [
            ("snr_linear", np.inf, ValueError),
            ("snr_linear", 0.0, ValueError),
            ("snr_linear", np.nan, ValueError),
            ("prf_hz", 0.0, ValueError),
            ("prf_hz", np.inf, ValueError),
            ("prf_hz", np.nan, ValueError),
            ("bandwidth_hz", 0.0, ValueError),
            ("bandwidth_hz", -1.0, ValueError),
            ("carrier_frequency_hz", 0.0, ValueError),
            ("carrier_frequency_hz", -CARRIER_HZ, ValueError),
            ("n_pulses", 10.5, TypeError),
            ("n_pulses", 3, ValueError),
            ("polynomial_order", 0, ValueError),
            ("polynomial_order", 4, ValueError),
            ("polynomial_order", 2.0, TypeError),
        ],
    )
    def test_each_bad_argument_is_refused_by_its_own_name(
        self, name: str, value: object, error: type[Exception]
    ) -> None:
        """One fault, one message naming it; before, these returned nan or -0.0 bounds."""
        arguments: dict[str, object] = {
            "snr_linear": NOMINAL_SNR,
            "n_pulses": N_PULSES,
            "carrier_frequency_hz": CARRIER_HZ,
            "bandwidth_hz": BANDWIDTH_HZ,
            "prf_hz": PRF_HZ,
            "polynomial_order": 3,
        }
        arguments[name] = value
        with pytest.raises(error, match=rf"^{name} must.*; got {re.escape(repr(value))}\.$"):
            cramer_rao_bounds(**arguments)  # type: ignore[arg-type]


class TestEstimate:
    @pytest.mark.parametrize("method", ["aboutanios_mulgrew", "grft"])
    def test_noiseless_chip_returns_its_truth_in_parent_coordinates(self, method: str) -> None:
        """A noiseless chip at 13.37 bins and -683 m/s (a fifth of a Doppler bin off the grid)
        returns them within a twentieth of their bound at 28.89 dB."""
        rate_mps, delay = -683.0, 13.37
        chip = DataChip(
            _model_chip(delay, rate_mps),
            "slow_time",
            0,
            100,
            (N_PULSES, 1024),
            delay_bin_centres_m(1024, SAMPLE_RATE_HZ, range_gate_start_m=4800.0)[100:133],
            doppler_bin_centres_mps(N_PULSES, 1 / PRF_HZ, WAVELENGTH_M),
            _processing(),
        )
        found = estimate_fine(chip, method=method)
        bound = cramer_rao_bounds(
            NOMINAL_SNR,
            n_pulses=N_PULSES,
            carrier_frequency_hz=CARRIER_HZ,
            bandwidth_hz=BANDWIDTH_HZ,
            prf_hz=PRF_HZ,
        )
        truth_m = chip.range_bin_centres_m[0] + delay * BIN_M
        assert abs(found.bistatic_range_m - truth_m) < 0.05 * bound.sigma_bistatic_range_m
        assert (
            abs(found.bistatic_range_rate_mps - rate_mps)
            < 0.05 * bound.sigma_bistatic_range_rate_mps
        )
        assert found.method == method

    def test_noise_gain_is_the_focused_noise_of_compressed_noise(self) -> None:
        """Bug 39: the measured SNR took all of a cell's noise into the band, 0.058 dB low.

        Given the noise's correlation across range, the chirp's autocorrelation, the gain is
        the focused slow time's noise over P_n: 0.987 at 16.3 bins, matched by 200 chips of
        matched-filtered white noise within 3 of their 0.22 % standard errors. Without it the
        band is flat and the gain 1.
        """
        reference = lfm_chirp(BANDWIDTH_HZ, CHIRP_S, SAMPLE_RATE_HZ)
        autocorrelation = np.correlate(reference, reference, mode="full")[reference.size - 1 :]
        correlation = tuple(complex(r) for r in autocorrelation / autocorrelation[0])
        processing = dataclasses.replace(_processing(), noise_range_correlation=correlation)
        rng, delay_bins, focused = np.random.default_rng(39), 16.3, []
        for _ in range(200):
            chip = DataChip(
                _compressed_noise(rng, 33, 1.0),
                "slow_time",
                0,
                0,
                (N_PULSES, 33),
                delay_bin_centres_m(33, SAMPLE_RATE_HZ),
                doppler_bin_centres_mps(N_PULSES, 1 / PRF_HZ, WAVELENGTH_M),
                processing,
            )
            band = datachip._into_band(chip)
            focused.append(datachip._focus_range(band, delay_bins))
        measured = np.mean(np.abs(np.concatenate(focused)) ** 2)
        gain = datachip._noise_gain(band, delay_bins, 33, correlation)
        assert 0.98 < gain < 0.99
        assert abs(measured / gain - 1) < 3 / np.sqrt(len(focused) * N_PULSES)
        assert datachip._noise_gain(band, delay_bins, 33, None) == 1.0

    def test_measured_snr_is_over_the_noise_the_correlation_puts_in_band(self) -> None:
        """A noiseless chip's SNR plus 1 is its focused power over N P_n times the gain."""
        chip = DataChip(
            _model_chip(16.3, -10.0),
            "slow_time",
            0,
            0,
            (N_PULSES, 33),
            delay_bin_centres_m(33, SAMPLE_RATE_HZ),
            doppler_bin_centres_mps(N_PULSES, 1 / PRF_HZ, WAVELENGTH_M),
            _processing(noise_power_w=N_PULSES / NOMINAL_SNR),
        )
        processing = dataclasses.replace(chip.processing, noise_range_correlation=(1.0,))
        white = dataclasses.replace(chip, processing=processing)
        flat, found = estimate_fine(chip), estimate_fine(white)
        gain = (flat.snr_linear + 1) / (found.snr_linear + 1)
        # White noise keeps only the band's share of each cell's power: about B over f_s.
        band = datachip._into_band(white)
        expected = datachip._noise_gain(band, found.range_index, 33, (1.0,))
        assert 0.7 < gain < 0.9
        assert gain == pytest.approx(expected, rel=1e-3)

    def test_fold_factor_unfolds_the_reported_rate(self) -> None:
        """A small chip keystoned with F = 1 reports the folded rate less lambda PRF."""
        folded_mps = -670.45
        chip = crop_slow_time(
            _model_chip(16.2, folded_mps),
            16,
            range_bin_centres_m=delay_bin_centres_m(33, SAMPLE_RATE_HZ),
            rate_bin_centres_mps=doppler_bin_centres_mps(N_PULSES, 1 / PRF_HZ, WAVELENGTH_M),
            processing=_processing(fold_factor=1),
        )
        found = estimate_fine(chip)
        np.testing.assert_allclose(
            found.bistatic_range_rate_mps, folded_mps - WAVELENGTH_M * PRF_HZ, atol=1e-3
        )

    @pytest.mark.parametrize(
        ("method", "order", "error"),
        [
            *((method, order, ValueError) for method in FINE_METHODS for order in (0, 1, 4, 7)),
            ("aboutanios_mulgrew", 2.0, TypeError),
        ],
    )
    def test_polynomial_order_other_than_two_or_three_is_refused_by_every_method(
        self, method: str, order: object, error: type[Exception]
    ) -> None:
        """A tone method returned with polynomial_order 7; it fits constant rate whatever."""
        chip = crop_slow_time(
            np.ones((16, 40), complex),
            20,
            range_bin_centres_m=np.arange(40.0),
            rate_bin_centres_mps=np.arange(16.0),
            processing=_processing(),
        )
        expected = rf"^polynomial_order must be an integer, 2 or 3; got {re.escape(repr(order))}\.$"
        with pytest.raises(error, match=expected):
            estimate_fine(chip, method=method, polynomial_order=order)  # type: ignore[arg-type]

    def test_a_chip_of_one_range_bin_is_refused(self) -> None:
        """range_at_m needs two bins for its spacing; it raised IndexError past the estimate."""
        chip = DataChip(
            np.ones((16, 1), complex),
            "slow_time",
            0,
            0,
            (16, 1),
            np.zeros(1),
            np.zeros(16),
            _processing(),
        )
        with pytest.raises(ValueError, match=r"^chip must have 2 range bins"):
            estimate_fine(chip)
        with pytest.raises(ValueError, match="2 range bins"):
            chip.range_at_m(0.0)

    @pytest.mark.parametrize(
        ("method", "order", "n_pulses"), [("aboutanios_mulgrew", 2, 2), ("haf", 3, 6)]
    )
    def test_a_chip_too_short_for_its_method_is_refused(
        self, method: str, order: int, n_pulses: int
    ) -> None:
        """A tone needs 3 pulses; HAF's order-3 product at 6 pulses holds only 2."""
        chip = crop_slow_time(
            np.ones((n_pulses, 40), complex),
            20,
            range_bin_centres_m=np.arange(40.0),
            rate_bin_centres_mps=np.arange(float(n_pulses)),
            processing=_processing(),
        )
        with pytest.raises(ValueError, match=r"^chip must have"):
            estimate_fine(chip, method=method, polynomial_order=order)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        ("method", "order", "fewest"),
        [
            ("haf", 2, 5),
            ("haf", 3, 7),
            ("cpf", 2, 3),
            ("cpf", 3, 5),
            ("grft", 2, 3),
            ("grft", 3, 5),
        ],
    )
    def test_a_phase_method_fits_from_its_fewest_pulses_and_refuses_one_fewer(
        self, method: str, order: int, fewest: int
    ) -> None:
        """A 7-pulse floor for every phase method refused CPF and GRFT chips of 3 to 6 that fit.

        Noiseless, c1 = 0.11 and c2 = 0.004 cycles. At its fewest pulses each fit's phase lies
        within 1e-2 cycles of the truth at every pulse: the Aboutanios-Mulgrew tone's own bias
        at 3 pulses is 5.3e-3, while a broken fit (CPF at order 3 on 4 pulses) misses by cycles.
        """

        def chip(n_pulses: int) -> DataChip:
            pulse = np.exp(
                2j * np.pi * (0.11 * np.arange(n_pulses) + 0.004 * np.arange(n_pulses) ** 2)
            )
            return DataChip(
                pulse[:, None] * _model_chip(16.3, 0.0, n_range=33)[:1],
                "slow_time",
                0,
                0,
                (n_pulses, 33),
                np.arange(33) * BIN_M,
                np.zeros(n_pulses),
                _processing(),
            )

        found = estimate_fine(chip(fewest), method=method, polynomial_order=order)  # type: ignore[arg-type]
        pulse = np.arange(fewest)
        c1 = -found.bistatic_range_rate_mps / (WAVELENGTH_M * PRF_HZ) - 0.11
        c2 = -found.bistatic_range_acceleration_mps2 / (2 * WAVELENGTH_M * PRF_HZ**2) - 0.004
        c3 = 0.0 if order == 2 else -found.bistatic_range_jerk_mps3 / (6 * WAVELENGTH_M * PRF_HZ**3)
        assert np.max(np.abs(c1 * pulse + c2 * pulse**2 + c3 * pulse**3)) < 1e-2
        with pytest.raises(ValueError, match=rf"^chip must have {fewest} pulses or more"):
            estimate_fine(chip(fewest - 1), method=method, polynomial_order=order)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        ("centre_hz", "extent_hz", "names"),
        [
            (1.0e5, 1.0, "band_extent_hz and band_centre_hz"),
            (0.0, SAMPLE_RATE_HZ / 512, "band_extent_hz"),
        ],
    )
    def test_a_band_holding_fewer_than_three_fft_bins_is_refused(
        self, centre_hz: float, extent_hz: float, names: str
    ) -> None:
        """A band with no bins failed in numpy's FFT, one with a bin or two inside estimate_tone.

        1 Hz about 0 Hz holds one bin, about 100 kHz none: a centre given is named too.
        """
        processing = dataclasses.replace(
            _processing(), band_centre_hz=centre_hz, band_extent_hz=extent_hz
        )
        chip = crop_slow_time(
            np.ones((16, 40), complex),
            20,
            range_bin_centres_m=np.arange(40.0),
            rate_bin_centres_mps=np.arange(16.0),
            processing=processing,
        )
        with pytest.raises(ValueError, match=rf"^{names} must"):
            estimate_fine(chip)

    def test_a_bandwidth_holding_fewer_than_three_fft_bins_is_refused_by_name(self) -> None:
        """With no band_extent_hz the band is bandwidth_hz wide, and the error names it."""
        processing = dataclasses.replace(_processing(), bandwidth_hz=SAMPLE_RATE_HZ / 512)
        chip = crop_slow_time(
            np.ones((16, 40), complex),
            20,
            range_bin_centres_m=np.arange(40.0),
            rate_bin_centres_mps=np.arange(16.0),
            processing=processing,
        )
        with pytest.raises(ValueError, match=r"^bandwidth_hz must"):
            estimate_fine(chip)

    def _small_chip(self, bad_sample: complex | None = None) -> DataChip:
        data = _model_chip(16.3, -10.0)[:64]
        if bad_sample is not None:
            data[5, 7] = bad_sample
        return DataChip(
            data,
            "slow_time",
            0,
            0,
            (64, 33),
            np.arange(33) * BIN_M,
            np.zeros(64),
            _processing(),
        )

    def test_an_infinite_sample_in_the_chip_is_refused_by_name(self) -> None:
        """It raised snr_linear's error from inside, an argument the caller never wrote."""
        with pytest.raises(ValueError, match=r"^chip must hold finite samples.*; got \(inf\+0j\)"):
            estimate_fine(self._small_chip(np.inf))

    @pytest.mark.parametrize("method", ["aboutanios_mulgrew", "grft"])
    def test_a_missing_sample_leaves_every_estimate_missing(self, method: str) -> None:
        """A NaN sample raised cramer_rao_bounds' snr_linear error; nothing fills it in now."""
        found = estimate_fine(self._small_chip(complex(np.nan, 0.0)), method=method)  # type: ignore[arg-type]
        values = [v for k, v in dataclasses.asdict(found).items() if k not in ("method", "crb")]
        assert found.method == method
        assert np.all(np.isnan(values + list(dataclasses.asdict(found.crb).values())))

    def test_a_doppler_chip_is_refused(self) -> None:
        chip = crop_range_doppler(
            np.ones((16, 40), complex),
            3,
            20,
            range_bin_centres_m=np.arange(40.0),
            rate_bin_centres_mps=np.arange(16.0),
            processing=_processing(),
        )
        with pytest.raises(ValueError, match="slow-time chip"):
            estimate_fine(chip)


@pytest.fixture(scope="module")
def scenario_chips() -> dict[str, tuple[DataChip, object]]:
    """Each variant's noiseless chain at scan 0 to a chip at its peak, with the truth."""
    found = {}
    for variant in ("k1", "k2", "k3"):
        scenario = load_scenario(REPO / "config" / f"scenario_004_keystone_{variant}.toml")
        truth = truth_geometry(scenario)[0]
        radar, gate = scenario.radar, scenario.gates[0]
        clean = pulse_compress(
            synthesise(radar, truth, [0.1], N_PULSES, rng=None, gate=gate),
            radar,
            gate=gate,
        )
        compensated = compensate_migration(clean, radar, **_settings_fields(scenario))
        peak = integrated_peak(compensated.data_rfst, refine_range=False)
        processing = ChipProcessing(
            CARRIER_HZ,
            BANDWIDTH_HZ,
            SAMPLE_RATE_HZ,
            PRF_HZ,
            radar.receiver.noise_power_per_sample_w * radar.n_samples_per_chirp,
            keystone_applied=True,
            fold_factor=compensated.fold_factor,
            compensated_acceleration_mps2=compensated.acceleration_mps2,
        )
        chip = crop_slow_time(
            compensated.data_rfst,
            int(peak.range_bin),
            range_bin_centres_m=delay_bin_centres_m(
                1024, SAMPLE_RATE_HZ, range_gate_start_m=4800.0
            ),
            rate_bin_centres_mps=doppler_bin_centres_mps(N_PULSES, 1 / PRF_HZ, WAVELENGTH_M),
            processing=processing,
        )
        found[variant] = (chip, truth)
    return found


def _trials(
    chip: DataChip, snr_linear: float, n_trials: int, seed: int, **options: object
) -> np.ndarray:
    """Return ``(n_trials, 4)`` estimates (range, rate, acceleration, jerk) of noisy chips."""
    # The noise per compressed cell that makes the chip's integrated SNR snr_linear.
    nominal_w = chip.processing.noise_power_w
    noise_w = nominal_w * NOMINAL_SNR / snr_linear
    rng = np.random.default_rng(seed)
    errors = []
    # One noisy chip a trial.
    for _ in range(n_trials):
        noisy = DataChip(
            chip.data + _compressed_noise(rng, chip.data.shape[1], noise_w),
            chip.domain,
            chip.axis0_offset,
            chip.range_offset,
            chip.parent_shape,
            chip.range_bin_centres_m,
            chip.rate_bin_centres_mps,
            chip.processing,
        )
        found = estimate_fine(noisy, **options)  # type: ignore[arg-type]
        errors.append(
            [
                found.bistatic_range_m,
                found.bistatic_range_rate_mps,
                found.bistatic_range_acceleration_mps2,
                found.bistatic_range_jerk_mps3,
            ]
        )
    return np.array(errors)


def _bound(snr_linear: float, order: int) -> object:
    return cramer_rao_bounds(
        snr_linear,
        n_pulses=N_PULSES,
        carrier_frequency_hz=CARRIER_HZ,
        bandwidth_hz=BANDWIDTH_HZ,
        prf_hz=PRF_HZ,
        polynomial_order=order,
    )


# Slow: 500 estimates at each of two SNRs.
@pytest.mark.slow
@pytest.mark.parametrize("snr_db", [20.0, 28.886])
def test_aboutanios_mulgrew_range_and_rate_reach_the_bound_on_k1(scenario_chips, snr_db):
    """A&M on K1's chip, RMSE / CRB <= 1.15 for range and rate, 500 trials.

    500 trials know an RMSE to about 3 % (1/sqrt(1000)); 1.15 is about 4 sigma above the 1.01
    a pure tone reaches.
    """
    chip, truth = scenario_chips["k1"]
    snr = 10 ** (snr_db / 10)
    found = _trials(chip, snr, 500, 8)
    bound = _bound(snr, 1)
    range_error = found[:, 0] - truth.bistatic_range_m[0]
    rate_error = found[:, 1] - truth.bistatic_range_rate_mps[0]
    assert np.sqrt(np.mean(range_error**2)) / bound.sigma_bistatic_range_m <= 1.15
    assert np.sqrt(np.mean(rate_error**2)) / bound.sigma_bistatic_range_rate_mps <= 1.15


# Slow: 500 trials of three phase estimators.
@pytest.mark.slow
def test_grft_and_cpf_acceleration_approach_the_bound_on_k2(scenario_chips):
    """On K2's chip, acceleration RMSE / CRB: local GRFT <= 1.2, CPF <= 1.5, HAF finite.

    CPF's bound follows O'Shea: its phase-rate MSE is within 50 % of the bound at high SNR,
    1.22 in RMSE, with margin. HAF is the baseline, reported and not bounded.
    """
    chip, truth = scenario_chips["k2"]
    bound = _bound(NOMINAL_SNR, 2).sigma_bistatic_range_acceleration_mps2
    ratio = {}
    for method in ("grft", "cpf", "haf"):
        found = _trials(chip, NOMINAL_SNR, 500, 9, method=method)
        error = found[:, 2] - truth.bistatic_range_acceleration_mps2[0]
        ratio[method] = np.sqrt(np.mean(error**2)) / bound
    assert ratio["grft"] <= 1.2
    assert ratio["cpf"] <= 1.5
    assert np.isfinite(ratio["haf"])


# Slow: 100 cubic-model fits per variant.
@pytest.mark.slow
@pytest.mark.parametrize("variant", ["k1", "k2", "k3"])
def test_jerk_is_consistent_with_zero_where_the_dwell_cannot_see_it(scenario_chips, variant):
    """The cubic fit's jerk lies within 3 CRB of zero in >= 99 % of 100 trials.

    Over this burst jerk is unobservable: its bound is 4574 m/s^3, while 600 m/s^3 puts 0.02 rad
    at the burst's edges about its centre.
    """
    chip, _ = scenario_chips[variant]
    found = _trials(chip, NOMINAL_SNR, 100, 14, method="grft", polynomial_order=3)
    bound = _bound(NOMINAL_SNR, 3).sigma_bistatic_range_jerk_mps3
    assert np.mean(np.abs(found[:, 3]) <= 3 * bound) >= 0.99


# Slow: 200 cubic-model fits.
@pytest.mark.slow
def test_jerk_is_recovered_where_it_is_observable():
    """On a model chip with 44 rad of cubic phase, CPF + ML recover jerk within 1.5 CRB.

    -1.5e5 m/s^3 is 33 of the cubic model's bounds at 28.89 dB; 200 trials. The chip's peak is
    unit amplitude, so N / rho of noise per cell gives that SNR.
    """
    jerk_mps3 = -1.5e5
    chip = DataChip(
        _model_chip(16.3, -10.0, jerk_mps3=jerk_mps3),
        "slow_time",
        0,
        0,
        (N_PULSES, 33),
        delay_bin_centres_m(33, SAMPLE_RATE_HZ),
        doppler_bin_centres_mps(N_PULSES, 1 / PRF_HZ, WAVELENGTH_M),
        _processing(noise_power_w=N_PULSES / NOMINAL_SNR),
    )
    found = _trials(chip, NOMINAL_SNR, 200, 15, method="grft", polynomial_order=3)
    bound = _bound(NOMINAL_SNR, 3).sigma_bistatic_range_jerk_mps3
    assert np.sqrt(np.mean((found[:, 3] - jerk_mps3) ** 2)) / bound <= 1.5


def test_an_fmcw_chip_is_ranged_where_its_one_sided_band_lies():
    """A deramped FMCW profile's range spectrum is the sweep's fast time, (-f_s, 0].

    Read as a band centred on zero, the delay's phase ramp wraps inside it and a range a quarter
    of a bin off a bin centre lands 0.39 to 0.75 of a bin out; read where it lies, it is right.
    """
    n_samples, n_pulses, sample_rate_hz = 1000, 64, 1.0e6
    centred = ChipProcessing(9.8e9, 2.0e6, sample_rate_hz, 1.0e3, 1.0)
    one_sided = dataclasses.replace(
        centred, band_centre_hz=-sample_rate_hz / 2.0, band_extent_hz=sample_rate_hz
    )
    sample, pulse = np.arange(n_samples), np.arange(n_pulses)[:, None]
    errors: dict[str, list[float]] = {"centred": [], "one_sided": []}
    # Three beat tones, each a stationary deramped echo at a fractional range bin.
    for true_bin in (400.25, 400.5, 400.75):
        beat = np.exp(2j * np.pi * (true_bin * sample / n_samples + 0.13 * pulse))
        profiles = np.fft.fft(beat, axis=1)
        for name, processing in (("centred", centred), ("one_sided", one_sided)):
            chip = crop_slow_time(
                profiles,
                400,
                range_bin_centres_m=np.arange(n_samples) * 149.896229,
                rate_bin_centres_mps=np.arange(n_pulses) * 0.1,
                processing=processing,
            )
            found = estimate_fine(chip).range_index + chip.range_offset
            errors[name].append(abs(found - true_bin))
    assert min(errors["centred"]) > 0.3
    # The 33-bin crop cuts the profile's Dirichlet tails: 5e-3 of a bin at a quarter bin.
    assert max(errors["one_sided"]) < 1e-2
