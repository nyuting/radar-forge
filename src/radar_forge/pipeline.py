r"""The chain from a scenario to plots: each scan's IQ, range-Doppler maps and plots.

The guide pages are ``docs/user-guide/03-waveforms-and-signals.md`` for the IQ
(:func:`synthesise`, :func:`scan_iq`), ``docs/user-guide/04-range-doppler-processing.md`` for
the maps (:func:`map_axes`, :func:`range_doppler_product`, :func:`scan_products`) and
``docs/user-guide/05-detection.md`` for the plots (:func:`scan_plots`). The map axes carry
bistatic range :math:`R_T + R_R` and its rate, positive receding; nothing here halves them.

References
----------
.. [1] M. A. Richards, *Fundamentals of Radar Signal Processing*, 2nd ed., McGraw-Hill, 2014.
.. [2] K. Kulpa, *Signal Processing in Noise Waveform Radar*, Artech House, 2013.
"""

from __future__ import annotations

import dataclasses
import functools
import math
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, fields
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from radar_forge.array import (
    ArrayGeometry,
    apply_weights,
    conventional_weights,
    enu_to_array_frame,
    steering_vectors,
)
from radar_forge.clutter import CancellationResult, cancel, fill_notch
from radar_forge.coordinates import directions_unit
from radar_forge.detection import Detection, cfar_detect, cluster_detections
from radar_forge.dsp import (
    batched_correlation,
    delay_bin_centres_m,
    doppler_bin_centres_mps,
    doppler_fft,
    fold_range_rate_mps,
    range_bin_centres_m,
    range_doppler_map,
    unfold_doppler_dual_prf,
    unfold_range_dual_prf,
)
from radar_forge.migration import compensate_migration, pulse_compress
from radar_forge.propagation import PropagationPaths, disturbance_paths, line_of_sight_paths
from radar_forge.radar import Radar, TargetGeometry
from radar_forge.scenario import Scenario, scattering_phase_rad, truth_geometry
from radar_forge.settings import DetectionSettings, MigrationSettings
from radar_forge.signal import (
    RangeGate,
    cubic_amplifier,
    fmcw_deramp_baseband,
    noise_waveform,
    pulsed_baseband,
    stream_baseband,
)

__all__ = [
    "Plots",
    "RangeDopplerProduct",
    "ScanIq",
    "map_axes",
    "range_doppler_product",
    "scan_iq",
    "scan_plots",
    "scan_products",
    "synthesise",
]


def synthesise(
    radar: Radar,
    geometry: TargetGeometry,
    rcs_m2: ArrayLike,
    n_pulses: int,
    *,
    rng: np.random.Generator | None,
    gate: RangeGate | None = None,
    reference: ArrayLike | None = None,
    disturbance: PropagationPaths | None = None,
    amplifier: Callable[[NDArray[np.complex128]], NDArray[np.complex128]] | None = None,
    array: ArrayGeometry | None = None,
    scattering_phase_rad: ArrayLike = 0.0,
) -> NDArray[np.complex128]:
    """Return one burst's cube ``(n_pulses, n_samples)`` for line-of-sight targets.

    A pulsed burst records its ``gate`` (default: the whole PRI); FMCW records every sample. A
    noise burst's cube is its stream cut into batches: the targets and any ``disturbance`` paths
    on the code ``reference`` (noiseless and none given, the one ``default_rng(0)`` draws),
    through ``amplifier``. An ``array`` receives each path on its steering vector towards the
    path's ``aoa_rad``, and the cube gains a trailing channel axis.
    """
    if array is not None and radar.transmitter.waveform == "noise":
        msg = "a noise burst's stream has one channel: a receive array needs an FMCW burst."
        raise ValueError(msg)
    paths = line_of_sight_paths(radar, geometry, rcs_m2, scattering_phase_rad=scattering_phase_rad)
    response = None
    if array is not None:
        directions = directions_unit(paths.aoa_rad[:, 0], paths.aoa_rad[:, 1])
        in_array = enu_to_array_frame(array, directions)
        response = steering_vectors(array, in_array, radar.wavelength_m).T
    if radar.transmitter.waveform == "noise":
        n_samples = n_pulses * radar.n_samples_per_chirp
        if reference is None:
            reference = noise_waveform(n_samples, rng=rng or np.random.default_rng(0))
        if disturbance is not None:
            paths = PropagationPaths.concatenate(paths, disturbance)
        stream, _ = stream_baseband(
            paths, radar, n_pulses, rng=rng, reference=reference, amplifier=amplifier
        )
        return stream.reshape(n_pulses, -1)
    if radar.transmitter.waveform == "fmcw":
        return fmcw_deramp_baseband(paths, radar, n_pulses, rng=rng, rx_response_linear=response)
    gate = RangeGate() if gate is None else gate
    return pulsed_baseband(
        paths,
        radar,
        n_pulses,
        rng=rng,
        range_gate_start_m=gate.range_gate_start_m,
        n_gate_samples=gate.n_gate_samples,
        rx_response_linear=response,
    )


@dataclass(frozen=True)
class ScanIq:
    """One scan: its time, the targets' true geometry, and one cube per burst.

    A noise burst's cube is its received stream cut into batches, and ``references`` holds
    the code it sent, the same shape; empty for the other waveforms.
    """

    index: int
    time_s: float
    truth: TargetGeometry
    cubes: tuple[NDArray[np.complex128], ...]
    references: tuple[NDArray[np.complex128], ...] = ()


def scan_iq(scenario: Scenario, *, n_scans: int | None = None) -> Iterator[ScanIq]:
    """Play a scenario back one scan at a time, every burst drawing noise from one generator.

    A noise burst's stream also carries the scenario's leakage and near clutter. A generator, so
    a run holds one scan's cubes at a time. Consumed in order it replays bit
    for bit; skipping a scan changes the noise of every scan after it.
    """
    truths = truth_geometry(scenario)[:n_scans]
    rng = np.random.default_rng(scenario.seed)
    rcs_m2 = list(scenario.rcs_m2)
    array, phase_rad = scenario.array, scattering_phase_rad(scenario)
    radar, distortion = scenario.radar, scenario.transmitter_distortion
    disturbance = disturbance_paths(radar, scenario.leakage, scenario.clutter)
    amplifier = None if distortion is None else functools.partial(cubic_amplifier, a3=distortion.a3)
    # A loop over scans is the point: each scan is built and handed out before the next.
    for index, truth in enumerate(truths):
        if radar.transmitter.waveform == "noise":
            n_pulses = scenario.n_pulses_per_burst[0]
            code = noise_waveform(n_pulses * radar.n_samples_per_chirp, rng=rng)
            stream = synthesise(
                radar,
                truth,
                rcs_m2,
                n_pulses,
                rng=rng,
                reference=code,
                disturbance=disturbance,
                amplifier=amplifier,
            )
            references = (code.reshape(n_pulses, -1),)
            yield ScanIq(index, float(scenario.scan_times_s[index]), truth, (stream,), references)
            continue
        cubes = tuple(
            synthesise(
                radar,
                truth,
                rcs_m2,
                n_pulses,
                rng=rng,
                gate=gate,
                array=array,
                scattering_phase_rad=phase_rad[index],
            )
            for radar, n_pulses, gate in zip(
                scenario.radars, scenario.n_pulses_per_burst, scenario.gates, strict=True
            )
        )
        yield ScanIq(index, float(scenario.scan_times_s[index]), truth, cubes)


def map_axes(
    radar: Radar, n_pulses: int, *, gate: RangeGate | None = None, n_range_lags: int = 0
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return a burst's map axes: bistatic range of each range bin, and rate of each Doppler bin.

    FMCW range is the beat axis over one chirp's samples, bins :math:`c/B` apart; a pulsed bin
    is one sample of delay from the range gate's first,
    :func:`~radar_forge.dsp.delay_bin_centres_m` (no gate: the whole PRI from zero); a
    noise burst's is one lag of its correlation, the same axis from zero for ``m < n_range_lags``,
    a window that does not wrap (:attr:`~radar_forge.radar.Radar.delay_period_s`).
    """
    transmitter, sample_rate_hz = radar.transmitter, radar.receiver.sample_rate_hz
    gate = RangeGate() if gate is None else gate
    if transmitter.waveform == "noise":
        if n_range_lags < 1:
            msg = "a noise burst's map needs n_range_lags, its count of correlation lags."
            raise ValueError(msg)
        # Lag m is m samples of delay from zero: the ungated pulsed axis, c m / f_s.
        range_axis_m = delay_bin_centres_m(n_range_lags, sample_rate_hz)
    elif transmitter.waveform == "pulsed":
        range_axis_m = delay_bin_centres_m(
            gate.n_samples(radar), sample_rate_hz, range_gate_start_m=gate.range_gate_start_m
        )
    else:
        range_axis_m = range_bin_centres_m(
            radar.n_samples_per_chirp,
            transmitter.bandwidth_hz,
            transmitter.chirp_duration_s,
            sample_rate_hz,
        )
    pri_s = transmitter.pulse_repetition_interval_s
    return range_axis_m, doppler_bin_centres_mps(n_pulses, pri_s, radar.wavelength_m)


@dataclass(frozen=True)
class RangeDopplerProduct:
    """One burst's map ``(n_doppler_bins, n_range_bins)`` and its axes (:func:`map_axes`).

    Both axes are circles: a fractional index converts by the axis's own uniform formula, so an
    index past the last bin lies across the wrap, and a rate folds into
    ``(-period/2, +period/2]``, period = :attr:`rate_period_mps`. Two range axes are windows
    instead. A range-gated map's ends are not neighbours, though ``range_wraps`` stays ``True``:
    a range still folds into its index by the period (:meth:`index_of`). A noise burst's lags do
    not wrap: ``range_wraps`` is ``False``.
    The rate axis falls with index, its sign from :func:`~radar_forge.dsp.doppler_bin_centres_mps`.
    ``range_period_m`` is the range circle's circumference, m: the axis's span, except that a
    range-gated map is a window on a circle c times the PRI round
    (:attr:`~radar_forge.radar.Radar.range_period_m`); a noise map's is its lag window's width.
    A cube with a channel axis keeps each channel's map, ``channels`` ``(n_doppler_bins,
    n_range_bins, n_rx)``, and ``rd_map`` is their conventional beam at boresight.
    """

    rd_map: NDArray[np.complex128]
    range_axis_m: NDArray[np.float64]
    rate_axis_mps: NDArray[np.float64]
    range_period_m: float
    range_wraps: bool = True
    channels: NDArray[np.complex128] | None = None

    @property
    def range_bin_m(self) -> float:
        """Range bin width, m."""
        return float(self.range_axis_m[1] - self.range_axis_m[0])

    @property
    def rate_bin_mps(self) -> float:
        """Rate step from one Doppler bin to the next, m/s: negative."""
        return float(self.rate_axis_mps[1] - self.rate_axis_mps[0])

    @property
    def rate_period_mps(self) -> float:
        r"""Span of the rate axis, :math:`\lambda\,\mathrm{PRF}`, m/s."""
        return self.rate_axis_mps.size * abs(self.rate_bin_mps)

    def range_at_index_m(self, index: ArrayLike) -> NDArray[np.float64]:
        """Return the bistatic range at fractional range indices in ``[0, n_range_bins)``."""
        result: NDArray[np.float64] = self.range_axis_m[0] + np.asarray(index) * self.range_bin_m
        return result

    def rate_at_index_mps(self, index: ArrayLike) -> NDArray[np.float64]:
        """Return the folded rate at fractional Doppler indices, in ``(-period/2, +period/2]``."""
        rate_mps = self.rate_axis_mps[0] + np.asarray(index) * self.rate_bin_mps
        return fold_range_rate_mps(rate_mps, self.rate_period_mps)

    def index_of(
        self, bistatic_range_m: ArrayLike, rate_mps: ArrayLike
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return the fractional ``(range, Doppler)`` indices where unfolded values appear.

        A range off a window that does not wrap has no cell: its index is ``nan``.
        """
        range_offset_m = np.asarray(bistatic_range_m, dtype=np.float64) - self.range_axis_m[0]
        if self.range_wraps:
            range_index = np.mod(range_offset_m, self.range_period_m) / self.range_bin_m
        else:
            range_index = range_offset_m / self.range_bin_m
            inside = (range_index >= 0.0) & (range_index < self.range_axis_m.size)
            range_index = np.where(inside, range_index, np.nan)
        offset_mps = np.asarray(rate_mps) - self.rate_axis_mps[0]
        return range_index, np.mod(offset_mps / self.rate_bin_mps, self.rate_axis_mps.size)


def range_doppler_product(
    cube: ArrayLike,
    radar: Radar,
    *,
    gate: RangeGate | None = None,
    migration: MigrationSettings | None = None,
    reference: ArrayLike | None = None,
    n_range_lags: int = 0,
) -> RangeDopplerProduct:
    """Form one burst's map: FMCW, two FFTs; pulsed, compression, migration, the Doppler FFT.

    A pulsed chain applies ``migration`` between the two, so detection and tracking see the
    compensated map. A gated map's range circle is the PRI's. A noise burst's stream is
    correlated with its code, ``reference``, batch by batch over ``n_range_lags`` lags, then
    Doppler-transformed (Kulpa [2] ch. 3). No window on either axis.
    """
    samples = np.asarray(cube, dtype=np.complex128)
    if radar.transmitter.waveform == "noise":
        if reference is None:
            msg = "a noise burst's map needs its code: pass reference."
            raise ValueError(msg)
        n_batch = radar.n_samples_per_chirp
        correlation = batched_correlation(
            samples.reshape(-1), np.asarray(reference).reshape(-1), n_range_lags, n_batch
        )
        n_pulses = correlation.shape[0]
        rd_map = doppler_fft(correlation, axis=0)
        axes = map_axes(radar, n_pulses, n_range_lags=n_range_lags)
        return RangeDopplerProduct(rd_map, *axes, _span_m(axes[0]), range_wraps=False)
    if radar.transmitter.waveform == "pulsed":
        data_rfst = pulse_compress(samples, radar, gate=gate)
        if migration is not None:
            data_rfst = compensate_migration(
                data_rfst,
                radar,
                method=migration.method,
                keystone=migration.keystone,
                fold_factor_max=migration.fold_factor_max,
                accelerations_mps2=migration.accelerations_mps2,
            ).data_rfst
        rd_map = doppler_fft(data_rfst, axis=0)
    else:
        # A receiver samples only while the sweep runs: a row past its chirp holds noise alone.
        chirp = samples[:, : radar.n_samples_per_chirp]
        if chirp.ndim == 3:
            # One channel at a time into the map: the transforms' copies are a channel's.
            rd_map = np.empty(chirp.shape, dtype=np.complex128)
            for channel in range(chirp.shape[-1]):
                rd_map[..., channel] = range_doppler_map(
                    chirp[..., channel], fast_time_axis=1, slow_time_axis=0
                )
        else:
            rd_map = range_doppler_map(chirp, fast_time_axis=1, slow_time_axis=0)
    axes = map_axes(radar, samples.shape[0], gate=gate)
    windowed = gate is not None and not gate.is_whole_pri(radar)
    period_m = radar.range_period_m if windowed else _span_m(axes[0])
    if rd_map.ndim == 3:
        # Broadside every steering element is 1: the boresight beam is the channels' mean.
        beam = apply_weights(conventional_weights(np.ones(rd_map.shape[-1])), rd_map)
        return RangeDopplerProduct(beam, *axes, period_m, channels=rd_map)
    return RangeDopplerProduct(rd_map, *axes, period_m)


def _span_m(range_axis_m: NDArray[np.float64]) -> float:
    """Return a uniform range axis's whole width, m: its bin count times its bin width."""
    return range_axis_m.size * float(range_axis_m[1] - range_axis_m[0])


def scan_products(
    scenario: Scenario, scan: ScanIq, *, cancellation: CancellationResult | None = None
) -> list[RangeDopplerProduct]:
    """Return each burst's map of one scan, through its range gate and ``[migration]``.

    A noise stream is cancelled first, by ``[cancellation]`` unless ``cancellation`` is given,
    and each cell of the canceller's notch under the map's noise level is raised to it before
    CFAR sees it (:func:`~radar_forge.clutter.fill_notch`).
    """
    if not scan.references:
        return [
            range_doppler_product(cube, radar, gate=gate, migration=scenario.migration)
            for cube, radar, gate in zip(scan.cubes, scenario.radars, scenario.gates, strict=True)
        ]
    code, stream = scan.references[0], scan.cubes[0]
    result = cancellation or cancel(code, stream, scenario.cancellation)
    residual = result.residual.reshape(stream.shape)
    radar, n_range_lags = scenario.radar, scenario.n_range_lags[0]
    product = range_doppler_product(residual, radar, reference=code, n_range_lags=n_range_lags)
    settings = scenario.cancellation
    if settings is not None and settings.method != "none":
        product = dataclasses.replace(product, rd_map=fill_notch(product.rd_map, settings.n_taps))
    return [product]


@dataclass(frozen=True)
class Plots:
    """One scan's plots, every burst's, as columns ``(n_plots,)``.

    ``bistatic_range_m`` and ``folded_rate_mps`` are as the burst's map shows them;
    ``bistatic_range_rate_mps`` is the unfolded rate, nan until a fold is known. The sigmas are
    a bin over √12, the quantisation floor (Richards [1] §7.1). ``status`` says whether a plot
    reaches the tracker and, after dual-PRF pairing, why not; ``pair_id`` is -1 unpaired.
    """

    detections: tuple[Detection, ...]
    burst_index: NDArray[np.int64]
    bistatic_range_m: NDArray[np.float64]
    folded_rate_mps: NDArray[np.float64]
    bistatic_range_rate_mps: NDArray[np.float64]
    sigma_range_m: NDArray[np.float64]
    sigma_rate_mps: NDArray[np.float64]
    status: tuple[str, ...]
    pair_id: NDArray[np.int64]
    unfolded_range_m: NDArray[np.float64]

    @property
    def accepted(self) -> NDArray[np.intp]:
        """Indices of the plots that reach the tracker: the first burst's accepted ones."""
        accepted = np.array([s == "accepted" for s in self.status], dtype=bool)
        return np.flatnonzero(accepted & (self.burst_index == 0))


def scan_plots(products: Sequence[RangeDopplerProduct], settings: DetectionSettings) -> Plots:
    """Return one scan's plots from each burst's ``rd_map``; two bursts are paired and unfolded."""
    plots = [_burst_plots(product, settings, k) for k, product in enumerate(products)]
    if len(plots) == 1:
        return plots[0]
    return _pair(plots[0], plots[1], products, settings.max_bistatic_range_rate_mps)


def _burst_plots(
    product: RangeDopplerProduct, settings: DetectionSettings, burst_index: int
) -> Plots:
    """Return one burst's plots: CFAR along range, crossings grouped, sidelobes dropped.

    Range wraps only on a map whose axis is its whole range circle; a range-gated window or a
    noise map's lags clip at their ends.
    """
    power_w = np.abs(product.rd_map) ** 2
    n_range_bins = power_w.shape[1]
    # The cells past a window's ends were never recorded: the far end is not a neighbour.
    circular = (
        product.range_wraps and round(product.range_period_m / product.range_bin_m) == n_range_bins
    )
    detected, threshold_w = cfar_detect(
        power_w,
        settings.pfa,
        n_train=settings.n_train,
        n_guard=settings.n_guard,
        variant=settings.variant,
        axis=-1,
        wrap=circular,
    )
    bandwidth = settings.mean_shift_bandwidth_bins
    detections = cluster_detections(
        detected,
        power_w,
        threshold_w=threshold_w,
        wrap_axes=(0, 1) if circular else (0,),
        bandwidth_bins=bandwidth if bandwidth > 0.0 else None,
    )
    kept = _drop_sidelobes(detections, settings.merge_range_bins, n_range_bins, circular=circular)
    return _make_plots(product, kept, burst_index, settings.max_bistatic_range_rate_mps)


def _drop_sidelobes(
    detections: list[Detection], merge_range_bins: float, n_range_bins: int, *, circular: bool
) -> list[Detection]:
    """Keep each detection unless one already kept lies within ``merge_range_bins`` range bins.

    The gap is measured round the range circle when ``circular``, else straight; 0 keeps all.
    It relies on :func:`~radar_forge.detection.cluster_detections`' order, strongest first, and
    reads the range index, ``centroid_index[1]``.
    """
    if merge_range_bins <= 0.0:
        return detections
    kept: list[Detection] = []
    # A loop, because each detection is kept or dropped against those already kept.
    for detection in detections:
        gaps = [abs(detection.centroid_index[1] - other.centroid_index[1]) for other in kept]
        if circular:
            gaps = [min(gap, n_range_bins - gap) for gap in gaps]
        if all(gap > merge_range_bins for gap in gaps):
            kept.append(detection)
    return kept


def _make_plots(
    product: RangeDopplerProduct, detections: list[Detection], burst_index: int, max_rate_mps: float
) -> Plots:
    """Read each detection's centroid off the map's axes: a plot."""
    rate_index, range_index = np.array([d.centroid_index for d in detections]).reshape(-1, 2).T
    folded_mps = product.rate_at_index_mps(rate_index)
    # One burst wider than any rate the target can have cannot fold: its reading is the rate.
    unfolded_mps = folded_mps if product.rate_period_mps / 2.0 > max_rate_mps else np.nan
    ones = np.ones(len(detections))
    return Plots(
        tuple(detections),
        np.full(len(detections), burst_index, dtype=np.int64),
        product.range_at_index_m(range_index),
        folded_mps,
        unfolded_mps * ones,
        ones * abs(product.range_bin_m) / math.sqrt(12.0),
        ones * abs(product.rate_bin_mps) / math.sqrt(12.0),
        ("accepted",) * len(detections),
        np.full(len(detections), -1, dtype=np.int64),
        np.full(len(detections), np.nan),
    )


def _pair(
    first: Plots, second: Plots, products: Sequence[RangeDopplerProduct], max_rate_mps: float
) -> Plots:
    """Pair two bursts' plots by mutual strictly nearest range, then unfold each pair's rate.

    Ranges are unfolded as rates are, so maps of different periods still pair; a pair must agree
    within two bins of the coarser map in each (Richards [1] §5.5.4). A plot with no plot of the
    other burst within that range is ``missing_pair``; one with some, none of them a mutual
    strictly nearest partner, ``ambiguous_pair``; a pair whose rates agree on no value
    ``unresolved_rate``.
    """
    first_map, second_map = products
    range_tolerance_m = 2.0 * max(abs(first_map.range_bin_m), abs(second_map.range_bin_m))
    unfolded_m, mismatch_m = unfold_range_dual_prf(
        first.bistatic_range_m[:, None],
        second.bistatic_range_m[None, :],
        first_map.range_period_m,
        second_map.range_period_m,
        max_range_m=max(first_map.range_period_m, second_map.range_period_m),
        tolerance_m=range_tolerance_m,
    )
    compatible = mismatch_m <= range_tolerance_m
    mutual = compatible & _strictly_nearest(mismatch_m, 1) & _strictly_nearest(mismatch_m, 0)
    first_indices, second_indices = np.nonzero(mutual)
    rate_mps, _ = unfold_doppler_dual_prf(
        first.folded_rate_mps[first_indices],
        second.folded_rate_mps[second_indices],
        first_map.rate_period_mps,
        second_map.rate_period_mps,
        max_range_rate_mps=max_rate_mps,
        tolerance_mps=2.0 * max(abs(first_map.rate_bin_mps), abs(second_map.rate_bin_mps)),
    )
    members = np.concatenate([first_indices, first.burst_index.size + second_indices])
    both_mps = np.concatenate([rate_mps, rate_mps])
    status = np.array(["missing_pair"] * (len(first.status) + len(second.status)), dtype=object)
    status[np.concatenate([compatible.any(axis=1), compatible.any(axis=0)])] = "ambiguous_pair"
    status[members] = np.where(np.isfinite(both_mps), "accepted", "unresolved_rate")
    columns: dict[str, Any] = {
        f.name: np.concatenate([getattr(first, f.name), getattr(second, f.name)])
        for f in fields(Plots)
        if f.name not in ("detections", "status")
    }
    columns["pair_id"][members] = np.concatenate([np.arange(first_indices.size)] * 2)
    columns["bistatic_range_rate_mps"][members] = both_mps
    pair_range_m = unfolded_m[first_indices, second_indices]
    columns["unfolded_range_m"][members] = np.concatenate([pair_range_m] * 2)
    return Plots(detections=first.detections + second.detections, status=tuple(status), **columns)


def _strictly_nearest(gap_m: NDArray[np.float64], axis: int) -> NDArray[np.bool_]:
    """Mark the one smallest entry of each line along ``axis``; a tie marks none."""
    if gap_m.shape[axis] == 0:
        return np.zeros(gap_m.shape, dtype=bool)
    smallest = gap_m == gap_m.min(axis=axis, keepdims=True)
    return np.asarray(smallest & (smallest.sum(axis=axis, keepdims=True) == 1), dtype=bool)
