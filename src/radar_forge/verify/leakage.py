r"""The ``leakage`` stage: a noise radar's cancellation set beside its uncancelled and clean maps.

The guide page is ``docs/user-guide/09-leakage-cancellation.md``. Each scan gives three maps:
cancelled, uncancelled (the stream as heard) and clean (the stream less the disturbance's own
echo: same code, noise and target). Only the first target is measured.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Iterator
from typing import Any

import numpy as np
from numpy.typing import NDArray

from radar_forge import clutter, figures, pipeline
from radar_forge.dsp import fold_into_period
from radar_forge.pipeline import RangeDopplerProduct
from radar_forge.propagation import disturbance_paths
from radar_forge.radar import TargetGeometry
from radar_forge.scenario import Scenario
from radar_forge.signal import cubic_amplifier, stream_baseband
from radar_forge.units import db_to_power, power_to_db
from radar_forge.verify import stepper

__all__ = ["leakage"]

# The floor window: Doppler and lag offsets from the target's cell, each side (216 cells). It
# stays off the cell's row and column, where a white code's sinc range response and Doppler
# straddle bias the floor.
_FLOOR_DOPPLER_BINS = np.array([2, 3, 4])
_FLOOR_LAG_BINS = np.arange(3, 21)
# cancellation.png zooms on the target: Doppler rows and lags drawn either side of its cell.
_FIGURE_ROWS, _FIGURE_LAGS = 32, 64
# Its colour scale over the clean floor: the uncancelled floor, 41 dB, near the top.
_FIGURE_RANGE_DB = 45.0

# The [verify] keys this stage reads.
_VERIFY_KEYS = (
    "cancellation_depth_db",
    "cancellation_tolerance_db",
    "floor_rise_db",
    "floor_rise_tolerance_db",
    "sinr_loss_db",
    "sinr_loss_tolerance_db",
    "detections_per_scan",
    "uncancelled_detections_per_scan",
    "acceptance_scans",
)


@stepper.stage("leakage", *_VERIFY_KEYS)
def leakage(ctx: stepper.Context) -> stepper.Context:
    """Measure each scan's cancellation: CA, floor rise, SINR loss, target detections; leakage.csv.

    After ``rd``, the stage reuses the cancellations ``rd`` kept on the context; run alone, it
    cancels each scan itself, with the scenario's ``[cancellation]`` table, as ``rd`` does.
    """
    scenario, thresholds = ctx.scenario, stepper.thresholds(ctx, "leakage")
    radar = scenario.radar
    n_pulses, n_range_lags = scenario.n_pulses_per_burst[0], scenario.n_range_lags[0]
    if radar.transmitter.waveform != "noise":
        msg = "the leakage stage needs a noise burst: a stream beside the code it sent."
        raise ValueError(msg)
    disturbance = disturbance_paths(radar, scenario.leakage, scenario.clutter)
    distortion = scenario.transmitter_distortion
    amplifier = None if distortion is None else functools.partial(cubic_amplifier, a3=distortion.a3)
    noise_w = radar.receiver.noise_power_per_sample_w
    n_basis, n_samples_per_fit = _fit_size(scenario, n_pulses * radar.n_samples_per_chirp)
    # Only the first acceptance_scans: the tolerances were derived for them.
    n_scans = min(ctx.n_scans, int(thresholds.get("acceptance_scans", ctx.n_scans)))
    csv_rows: list[dict[str, Any]] = []
    # Scans in order: each is measured before the next is taken.
    for scan, cancellation, cancelled_map in _cancelled_scans(ctx, n_scans):
        stream, code = scan.cubes[0].reshape(-1), scan.references[0].reshape(-1)
        # rng=None adds no noise: the disturbance's own echo, on the scan's code.
        disturbance_echo, _ = stream_baseband(
            disturbance, radar, n_pulses, rng=None, reference=code, amplifier=amplifier
        )
        maps = {
            name: pipeline.range_doppler_product(
                samples.reshape(n_pulses, -1), radar, reference=code, n_range_lags=n_range_lags
            )
            for name, samples in (("uncancelled", stream), ("clean", stream - disturbance_echo))
        }
        maps["cancelled"] = cancelled_map
        target_cell = _truth_cell(maps["clean"], scan.truth)
        floor_w = {name: _floor_w(product.rd_map, target_cell) for name, product in maps.items()}
        sinr_db = {
            name: math.nan
            if target_cell is None
            else float(power_to_db(np.abs(product.rd_map[target_cell]) ** 2 / floor_w[name]))
            for name, product in maps.items()
        }
        # rd has detected on the cancelled map already: its plots are reused when it ran.
        cancelled_plots = ctx.plots[scan.index] if len(ctx.plots) > scan.index else None
        target_detections = {
            "cancelled": _target_detections(
                maps["cancelled"], scenario, scan.truth, cancelled_plots
            ),
            "uncancelled": _target_detections(maps["uncancelled"], scenario, scan.truth),
        }
        csv_row: dict[str, Any] = {"scan": scan.index, "time_s": scan.time_s}
        # The ceiling on the scan's own disturbance: paths on one route add in phase.
        csv_row["disturbance_inr_db"] = float(
            power_to_db(np.mean(np.abs(disturbance_echo) ** 2) / noise_w)
        )
        csv_row["cancellation_depth_db"] = clutter.cancellation_depth_db(
            stream, cancellation.residual
        )
        # Through dB and back, not the ratio itself: the golden bound was made from the
        # rounded value. An uncancelled scan has no basis; its bound is 0 dB.
        csv_row["cancellation_depth_bound_db"] = (
            clutter.expected_cancellation_depth_db(
                float(db_to_power(csv_row["disturbance_inr_db"])), n_basis, n_samples_per_fit
            )
            if n_basis
            else 0.0
        )
        csv_row["floor_rise_db"] = float(power_to_db(floor_w["cancelled"] / floor_w["clean"]))
        csv_row["uncancelled_floor_rise_db"] = float(
            power_to_db(floor_w["uncancelled"] / floor_w["clean"])
        )
        csv_row["sinr_db"], csv_row["clean_sinr_db"] = sinr_db["cancelled"], sinr_db["clean"]
        csv_row["sinr_loss_db"] = sinr_db["clean"] - sinr_db["cancelled"]
        csv_row["uncancelled_sinr_db"] = sinr_db["uncancelled"]
        csv_row["target_detections"] = target_detections["cancelled"]
        csv_row["uncancelled_target_detections"] = target_detections["uncancelled"]
        csv_row["gram_condition_number_max"] = float(
            np.max(cancellation.gram_condition_number, initial=0)
        )
        for name, value in csv_row.items():
            if name not in ("scan", "time_s"):
                ctx.record(f"{name}[{scan.index}]", value)
        _check(ctx, thresholds, csv_row)
        csv_rows.append(csv_row)
        if scan.index == 0 and ctx.render and target_cell is not None:
            _draw(ctx, maps, target_cell, floor_w["clean"], scan.truth)
    stepper.write_csv(ctx.out_dir / "leakage.csv", csv_rows)
    return ctx


def _cancelled_scans(
    ctx: stepper.Context, n_scans: int
) -> Iterator[tuple[pipeline.ScanIq, clutter.CancellationResult, RangeDopplerProduct]]:
    """Yield the first scans, their cancellations and maps: rd's, kept on the context, or new."""
    if len(ctx.cancelled) >= n_scans:
        yield from ctx.cancelled[:n_scans]
        return
    # One scan at a time: synthesised, cancelled, mapped as rd maps it, handed out.
    for scan in pipeline.scan_iq(ctx.scenario, n_scans=n_scans):
        code, stream = scan.references[0], scan.cubes[0]
        cancellation = clutter.cancel(code, stream, ctx.scenario.cancellation)
        yield (
            scan,
            cancellation,
            pipeline.scan_products(ctx.scenario, scan, cancellation=cancellation)[0],
        )


def _fit_size(scenario: Scenario, n_samples: int) -> tuple[int, int]:
    """Return the canceller's basis size and the samples one fit sees (the CPI if uncancelled)."""
    settings = scenario.cancellation
    if settings is None or settings.method == "none":
        return 0, n_samples
    window = settings.n_samples_per_batch + 2 * settings.n_samples_extension
    n_samples_per_fit = min(window, n_samples) if settings.n_samples_per_batch else n_samples
    return settings.n_taps * len(settings.odd_orders), n_samples_per_fit


def _check(ctx: stepper.Context, thresholds: dict[str, Any], csv_row: dict[str, Any]) -> None:
    """Check one scan's row against the thresholds the scenario gives."""
    for key, tolerance_key in (
        ("cancellation_depth_db", "cancellation_tolerance_db"),
        ("floor_rise_db", "floor_rise_tolerance_db"),
        ("sinr_loss_db", "sinr_loss_tolerance_db"),
    ):
        if key in thresholds:
            expected, tolerance = thresholds[key], thresholds.get(tolerance_key, 0.0)
            ctx.check("leakage", key, csv_row[key], expected - tolerance, expected + tolerance)
    for key, column in (
        ("detections_per_scan", "target_detections"),
        ("uncancelled_detections_per_scan", "uncancelled_target_detections"),
    ):
        if key in thresholds:
            ctx.check("leakage", column, csv_row[column], thresholds[key], thresholds[key])


def _truth_cell(product: RangeDopplerProduct, truth: TargetGeometry) -> tuple[int, int] | None:
    """Return the first target's nearest map cell, ``(Doppler row, lag)``; ``None`` off the map.

    Within half a lag of the window's end the nearest lag would be past it: off the map too.
    """
    range_index, rate_index = product.index_of(
        truth.bistatic_range_m[0], truth.bistatic_range_rate_mps[0]
    )
    n_rate, n_lags = product.rd_map.shape
    if not np.isfinite(range_index) or np.rint(range_index) >= n_lags:
        return None
    return int(np.rint(rate_index)) % n_rate, int(np.rint(range_index))


def _floor_w(rd_map: NDArray[np.complex128], target_cell: tuple[int, int] | None) -> float:
    """Return the mean power of the floor window about the cell: Doppler wraps, lags do not."""
    if target_cell is None:
        return math.nan
    n_rate, n_lags = rd_map.shape
    doppler_offsets = np.concatenate([-_FLOOR_DOPPLER_BINS, _FLOOR_DOPPLER_BINS])
    lag_offsets = np.concatenate([-_FLOOR_LAG_BINS, _FLOOR_LAG_BINS])
    doppler_rows = (target_cell[0] + doppler_offsets) % n_rate
    lags = target_cell[1] + lag_offsets
    lags = lags[(lags >= 0) & (lags < n_lags)]
    return float(np.mean(np.abs(rd_map[np.ix_(doppler_rows, lags)]) ** 2))


def _target_detections(
    product: RangeDopplerProduct,
    scenario: Scenario,
    truth: TargetGeometry,
    plots: pipeline.Plots | None = None,
) -> int:
    """Return how many CFAR clusters lie within one bin of the first target on both axes.

    ``plots`` are the map's plots when another stage has made them; else CFAR runs here.
    """
    if plots is None:
        plots = pipeline.scan_plots([product], scenario.detection)
    if not plots.detections:
        return 0
    range_index, rate_index = product.index_of(
        truth.bistatic_range_m[0], truth.bistatic_range_rate_mps[0]
    )
    centroids = np.array([d.centroid_index for d in plots.detections])
    n_rate = product.rd_map.shape[0]
    rate_gap = fold_into_period(centroids[:, 0] - rate_index, n_rate, lower=-n_rate / 2)
    near = (np.abs(rate_gap) <= 1.0) & (np.abs(centroids[:, 1] - range_index) <= 1.0)
    return int(np.sum(near))


def _draw(
    ctx: stepper.Context,
    maps: dict[str, RangeDopplerProduct],
    target_cell: tuple[int, int],
    floor_w: float,
    truth: TargetGeometry,
) -> None:
    """Draw scan 0 about the target before and after cancellation: buried, then clear."""
    product = maps["clean"]
    n_rate, n_lags = product.rd_map.shape
    doppler_rows = slice(
        max(0, target_cell[0] - _FIGURE_ROWS), min(n_rate, target_cell[0] + _FIGURE_ROWS + 1)
    )
    lags = slice(
        max(0, target_cell[1] - _FIGURE_LAGS), min(n_lags, target_cell[1] + _FIGURE_LAGS + 1)
    )
    figure = figures.render_cancellation(
        maps["uncancelled"].rd_map[doppler_rows, lags],
        maps["cancelled"].rd_map[doppler_rows, lags],
        product.range_axis_m[lags],
        product.rate_axis_mps[doppler_rows],
        ctx.scenario.radar,
        floor_w=floor_w,
        truth_range_m=truth.bistatic_range_m,
        truth_rate_mps=truth.bistatic_range_rate_mps,
        title=f"{ctx.scenario.name}, scan 0",
        dynamic_range_db=_FIGURE_RANGE_DB,
    )
    figures.save_figure(figure, ctx.out_dir / "cancellation.png")
