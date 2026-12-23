r"""The ``keystone`` stage: a scenario run's check of ``migration`` against its ``[verify]``.

It is not the transform: it runs :mod:`radar_forge.migration` on scan 0 and records what it
measures. It writes ``migration.csv``, and ``keystone.png`` when the run renders figures. Its
``[verify]`` keys are listed in :mod:`radar_forge.verify.stepper`, and :func:`_check` holds the
bounds. The guide page is ``docs/user-guide/07-range-migration.md``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from radar_forge import figures, migration
from radar_forge.datachip import ChipProcessing, FineMethod, crop_slow_time, estimate_fine
from radar_forge.migration import (
    CompensatedPulses,
    compensate_migration,
    doppler_rate_compensation,
    integrated_peak,
    pulse_compress,
)
from radar_forge.pipeline import map_axes, scan_iq, synthesise
from radar_forge.radar import Radar
from radar_forge.settings import MigrationSettings
from radar_forge.signal import lfm_chirp
from radar_forge.units import power_to_db
from radar_forge.verify import stepper

__all__ = ["keystone"]

# Pulses left out at each end of the residual walk: the keystone's ringing spans tens of pulses,
# so this trims the track's edge only; the check's bound allows the rest.
_RINGING_PULSES = 1
# Range bins either side of the target that keystone.png shows.
_PLOT_HALF_WIDTH = 120


@stepper.stage(
    "keystone",
    "walk_bins",
    "walk_tolerance_bins",
    "residual_walk_max_bins",
    "uncompensated_loss_db",
    "keystone_only_loss_db",
    "dechirp_only_loss_db",
    "loss_tolerance_db",
    "keystone_only_loss_tolerance_db",
    "compensated_loss_min_db",
    "fold_factor",
    "acceleration_tolerance_mps2",
    "rate_error_max_crb",
)
def keystone(ctx: stepper.Context) -> stepper.Context:
    """Walk, losses, searches and fine estimates of the first target on scan 0."""
    scenario, verify = ctx.scenario, stepper.thresholds(ctx, "keystone")
    radar, n_pulses, gate = scenario.radar, scenario.n_pulses_per_burst[0], scenario.gates[0]
    truth = stepper.truth(ctx)[0]
    rcs_m2 = [target.rcs_m2 for target in scenario.targets]
    noiseless = pulse_compress(
        synthesise(radar, truth, rcs_m2, n_pulses, rng=None, gate=gate), radar, gate=gate
    )
    # N pulses added in phase: N^2 times one pulse's peak power.
    reference_w = integrated_peak(noiseless[:1]).power_linear * n_pulses**2
    csv_row: dict[str, Any] = {"scan": 0}

    def record_loss(name: str, data: NDArray[np.complex128]) -> float:
        csv_row[name] = ctx.record(
            name, float(power_to_db(integrated_peak(data).power_linear / reference_w))
        )
        return float(csv_row[name])

    peak_track = _peak_track_bins(noiseless)
    slope = np.polyfit(np.arange(n_pulses), peak_track, 1)[0]
    csv_row["walk_bins"] = ctx.record("walk_bins", abs(slope) * n_pulses)
    record_loss("uncompensated_loss_db", noiseless)
    carrier = radar.transmitter.carrier_frequency_hz
    sample_rate_hz = radar.receiver.sample_rate_hz
    compensated = _compensate(noiseless, radar, scenario.migration)
    # The keystone at fold factor 0: the method's own first step, unless it searched folds or
    # ran none.
    keystoned = compensated.keystone
    if keystoned is None:
        keystoned = migration.keystone(
            noiseless, carrier_frequency_hz=carrier, sample_rate_hz=sample_rate_hz
        )
    record_loss("keystone_only_loss_db", keystoned.data_rfst)
    # Asked for by [verify] or the method: for a constant rate the filter is the identity.
    if scenario.migration.method == "keystone_doppler_rate" or "dechirp_only_loss_db" in verify:
        dechirped = doppler_rate_compensation(
            noiseless,
            carrier_frequency_hz=carrier,
            sample_rate_hz=sample_rate_hz,
            prf_hz=radar.transmitter.prf_hz,
            accelerations_mps2=truth.bistatic_range_acceleration_mps2[:1],
        )
        record_loss("dechirp_only_loss_db", dechirped.data_rfst)
    residual_track = _peak_track_bins(compensated.data_rfst)[_RINGING_PULSES:-_RINGING_PULSES]
    csv_row["residual_walk_bins"] = ctx.record("residual_walk_bins", float(np.ptp(residual_track)))
    record_loss("compensated_loss_db", compensated.data_rfst)
    csv_row.update(_searches(ctx, compensated, truth.bistatic_range_acceleration_mps2[0]))
    csv_row.update(_estimates(ctx))
    _check(ctx, verify, csv_row)
    stepper.write_csv(ctx.out_dir / "migration.csv", [csv_row])
    if ctx.render:
        centre = int(np.rint(peak_track[0]))
        plot_columns = slice(max(0, centre - _PLOT_HALF_WIDTH), centre + _PLOT_HALF_WIDTH)
        range_axis_m, _ = map_axes(radar, n_pulses, gate=gate)
        panels = [("compressed", noiseless), ("keystone, F = 0", keystoned.data_rfst)]
        if compensated.rate is not None:
            label = f"keystone + Doppler rate, a = {compensated.acceleration_mps2:.0f} m/s$^2$"
            panels.append((label, compensated.data_rfst))
        elif compensated.fold_factor != 0:
            panels.append((f"keystone, F = {compensated.fold_factor}", compensated.data_rfst))
        figure = figures.render_range_slow_time(
            [(label, data[:, plot_columns]) for label, data in panels],
            range_axis_m[plot_columns],
            radar,
            title=f"{scenario.name}, scan 0, noiseless",
        )
        figures.save_figure(figure, ctx.out_dir / "keystone.png")
    return ctx


def _peak_track_bins(data_rfst: NDArray[np.complex128]) -> NDArray[np.float64]:
    """Return each pulse's range peak, fractional bins: the vertex of a parabola through |x|."""
    magnitude = np.abs(data_rfst)
    # The brightest bin, kept off the edges so it has a neighbour each side.
    peak = np.clip(np.argmax(magnitude, axis=1), 1, magnitude.shape[1] - 2)
    pulses = np.arange(magnitude.shape[0])
    below, centre, above = (magnitude[pulses, peak + k] for k in (-1, 0, 1))
    result: NDArray[np.float64] = peak + 0.5 * (below - above) / (below - 2.0 * centre + above)
    return result


def _compensate(
    data_rfst: NDArray[np.complex128], radar: Radar, settings: MigrationSettings
) -> CompensatedPulses:
    """Apply ``[migration]``, its fields unpacked as the pipeline does."""
    return compensate_migration(
        data_rfst,
        radar,
        method=settings.method,
        keystone=settings.keystone,
        fold_factor_max=settings.fold_factor_max,
        accelerations_mps2=settings.accelerations_mps2,
    )


def _searches(
    ctx: stepper.Context, compensated: CompensatedPulses, true_acceleration_mps2: float
) -> dict[str, float]:
    """Record the fold-factor and acceleration searches' curves and choices."""
    found: dict[str, float] = {}
    if compensated.fold is not None:
        curve_db = power_to_db(compensated.fold.integrated_peak_linear)
        for factor, value_db in zip(compensated.fold.fold_factors, curve_db, strict=True):
            print(f"    fold factor {factor:+d}: integrated peak {value_db:.2f} dB")
        found["fold_factor"] = ctx.record("fold_factor", compensated.fold_factor)
    if compensated.rate is not None:
        curve_db = power_to_db(compensated.rate.integrated_peak_linear[:, 0])
        for value_mps2, value_db in zip(compensated.rate.accelerations_mps2, curve_db, strict=True):
            print(f"    acceleration {value_mps2:+.1f} m/s^2: integrated peak {value_db:.3f} dB")
        found["acceleration_mps2"] = ctx.record("acceleration_mps2", compensated.acceleration_mps2)
        found["acceleration_error_mps2"] = ctx.record(
            "acceleration_error_mps2", compensated.acceleration_mps2 - true_acceleration_mps2
        )
    return found


def _estimates(ctx: stepper.Context) -> dict[str, Any]:
    """Correct scan 0 with noise as configured, crop a chip at its peak, estimate on it."""
    scenario = ctx.scenario
    radar, n_pulses, gate = scenario.radar, scenario.n_pulses_per_burst[0], scenario.gates[0]
    scan = next(scan_iq(scenario, n_scans=1))
    noisy = pulse_compress(scan.cubes[0], radar, gate=gate)
    compensated = _compensate(noisy, radar, scenario.migration)
    range_axis_m, rate_axis_mps = map_axes(radar, n_pulses, gate=gate)
    peak = integrated_peak(compensated.data_rfst, refine_range=False)
    chip = crop_slow_time(
        compensated.data_rfst,
        int(peak.range_bin),
        range_bin_centres_m=range_axis_m,
        rate_bin_centres_mps=rate_axis_mps,
        processing=_processing(radar, compensated, scenario.migration.method != "none"),
    )
    method: FineMethod = "grft" if compensated.rate is not None else "aboutanios_mulgrew"
    estimate = estimate_fine(chip, method=method)
    truth, crb = scan.truth, estimate.crb
    errors = {
        "range": (
            estimate.bistatic_range_m - truth.bistatic_range_m[0],
            crb.sigma_bistatic_range_m,
        ),
        "rate": (
            estimate.bistatic_range_rate_mps - truth.bistatic_range_rate_mps[0],
            crb.sigma_bistatic_range_rate_mps,
        ),
        "acceleration": (
            estimate.bistatic_range_acceleration_mps2 - truth.bistatic_range_acceleration_mps2[0],
            crb.sigma_bistatic_range_acceleration_mps2,
        ),
    }
    found: dict[str, Any] = {
        "estimator": method,
        "fine_fold_factor": compensated.fold_factor,
        "fine_snr_db": ctx.record("fine_snr_db", float(power_to_db(estimate.snr_linear))),
        "fine_bistatic_range_m": ctx.record("fine_bistatic_range_m", estimate.bistatic_range_m),
        "fine_bistatic_range_rate_mps": ctx.record(
            "fine_bistatic_range_rate_mps", estimate.bistatic_range_rate_mps
        ),
    }
    if compensated.rate is not None:
        found["fine_acceleration_mps2"] = ctx.record(
            "fine_acceleration_mps2", estimate.bistatic_range_acceleration_mps2
        )
    for name, (error, bound) in errors.items():
        if np.isfinite(bound):
            found[f"{name}_crb"] = ctx.record(f"{name}_crb", bound)
            found[f"{name}_error_crb"] = ctx.record(f"{name}_error_crb", error / bound)
    return found


def _processing(
    radar: Radar, compensated: CompensatedPulses, keystone_applied: bool
) -> ChipProcessing:
    """Return what a chip of ``compensated`` needs to know of its parent's processing."""
    transmitter, receiver = radar.transmitter, radar.receiver
    reference = lfm_chirp(
        transmitter.bandwidth_hz, transmitter.chirp_duration_s, receiver.sample_rate_hz
    )
    # White noise through the matched filter correlates across range as the reference does.
    autocorrelation = np.correlate(reference, reference, mode="full")[reference.size - 1 :]
    return ChipProcessing(
        carrier_frequency_hz=transmitter.carrier_frequency_hz,
        bandwidth_hz=transmitter.bandwidth_hz,
        sample_rate_hz=receiver.sample_rate_hz,
        prf_hz=transmitter.prf_hz,
        # The matched filter sums n_chirp unit-amplitude taps of per-sample noise.
        noise_power_w=receiver.noise_power_per_sample_w * radar.n_samples_per_chirp,
        noise_range_correlation=tuple(complex(r) for r in autocorrelation / autocorrelation[0]),
        keystone_applied=keystone_applied,
        fold_factor=compensated.fold_factor,
        compensated_acceleration_mps2=compensated.acceleration_mps2,
    )


def _check(ctx: stepper.Context, verify: dict[str, Any], measured: dict[str, Any]) -> None:
    """Check every threshold ``[verify]`` gives against what the stage measured."""
    tolerance_db = verify.get("loss_tolerance_db", 1.0)
    if "walk_bins" in verify:
        expected, within = verify["walk_bins"], verify.get("walk_tolerance_bins", 1.0)
        ctx.check(
            "keystone", "walk_bins", measured["walk_bins"], expected - within, expected + within
        )
    if "residual_walk_max_bins" in verify:
        high = verify["residual_walk_max_bins"]
        ctx.check("keystone", "residual_walk_bins", measured["residual_walk_bins"], 0.0, high)
    for key in ("uncompensated_loss_db", "keystone_only_loss_db", "dechirp_only_loss_db"):
        if key in verify:
            within = tolerance_db
            if key == "keystone_only_loss_db":
                within = verify.get("keystone_only_loss_tolerance_db", tolerance_db)
            expected = verify[key]
            ctx.check("keystone", key, measured[key], expected - within, expected + within)
    if "compensated_loss_min_db" in verify:
        # Both peaks are read on a 1/16-bin grid, so a perfect correction can read above 0 dB.
        low = verify["compensated_loss_min_db"]
        ctx.check(
            "keystone", "compensated_loss_db", measured["compensated_loss_db"], low, tolerance_db
        )
    if "fold_factor" in verify:
        expected = verify["fold_factor"]
        ctx.check("keystone", "fold_factor", measured.get("fold_factor", 0), expected, expected)
    if "acceleration_tolerance_mps2" in verify:
        within = verify["acceleration_tolerance_mps2"]
        error = abs(measured.get("acceleration_error_mps2", float("nan")))
        ctx.check("keystone", "acceleration_error_mps2", error, 0.0, within)
    if "rate_error_max_crb" in verify:
        error = abs(measured.get("rate_error_crb", float("nan")))
        ctx.check("keystone", "rate_error_crb", error, 0.0, verify["rate_error_max_crb"])
