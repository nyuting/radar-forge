# 8. The data chip: range and rate between the bins

To report a target's range and range rate between the map's bins, and its acceleration, estimate
them on a crop of the data around its peak, the **data chip**. `radar_forge.datachip` crops
[page 7](07-range-migration.md)'s corrected pulses; scenario 004 centres the chip on the map's
brightest cell (`migration.integrated_peak`), not on a detection.

## What this stage does

**The problem.** A map reads a target at the centre of its cell, up to half a cell off: in
scenario 004, cells of 0.5 m of bistatic range by 1.49 m/s of rate. The data hold far more. At
K1's 28.89 dB on the map, the **Cramér-Rao bound** (CRB), the smallest standard deviation an
unbiased estimator can reach, is 8.4 mm and 0.021 m/s, about a sixtieth of a cell.

**The idea.** After the keystone the echo stays in one range bin. Down that column,
**[slow time](README.md#conventions-used-on-every-page)**, one sample a pulse, is a tone whose
frequency is the Doppler. Along a row, the FFT of a compressed pulse, its **range spectrum**,
carries the delay $\tau$ as $e^{-j 2\pi f \tau}$: a tone across the range frequencies $f$. Reading
each tone's frequency between DFT bins, from the DFT coefficients about its peak, gives rate and
range to a small fraction of a cell. An accelerating target's slow-time phase is a polynomial in
time; fitting it gives the acceleration too.

**An example**, scenario 004's K1 ([page 7](07-range-migration.md)): a 9.8 GHz radar sends 1024
pulses of 500 MHz at a rocket whose route is 5000 m long and shrinking at 680 m/s. Scan 0's
keystoned map peaks in Doppler bin 967 and range bin 400, which read 5000.04 m and −679.64 m/s
against the truth, 5000.00 m and −680.00 m/s. The chip is every pulse of range bins 384 to 416
of its parent, the corrected pulses. It keeps its offset and the parent's bin values, so its
estimates come in the parent's range and rate: 17 mm and 0.03 m/s out, 2.0 and 1.4 times the
bound at the SNR it measured:

```text
 range bin     384           400           416
 pulse 0        [ .  .  .  .  *  .  .  .  . ]    the chip: 1024 pulses x 33 range bins
 pulse 1023     [ .  .  .  .  *  .  .  .  . ]    of the parent's 1024 x 1024
   slow time, down the column: a tone at the Doppler  -> range rate -679.97 m/s
   range spectrum, the FFT along a row: a tone at the delay -> range 4999.983 m
```

**The whole method.** Crop the chip; take its range spectrum and keep the band. Twice in turn,
read slow time at the latest delay and estimate its tone, then undo that phase, sum the pulses and
estimate the delay's tone. For acceleration, a phase method, one of three, fits the polynomial.
Convert to the parent's range, rate (unfolded by page 7's fold factor) and acceleration, with the
bound at the measured SNR. Next: [equations](#quantities-and-equations),
[code](#how-it-works-step-by-step).

## Quantities and equations

Symbols used only on this page, beside [the notation](README.md#notation):

- $m$ the pulse, from 0, and $t = m\,T_{\mathrm{PRI}}$; $R_0$ the route's length at pulse 0; $A$
  the echo's amplitude; $h$ the chip's half-width in bins;
- $c_1, c_2, c_3$ the slow-time phase's coefficients, radians per pulse to the power; $z_m$ slow
  time, pulse $m$ at the focused delay; $\kappa$ the fold factor ([page 7](07-range-migration.md));
- $d$ the delay in chip range bins; $M$ the range FFT's length and $K$ its bins in the band;
- $P_n$ the noise power in one cell of the chip; $g$ the noise gain, focused slow time's noise
  over $P_n$; $\rho$ the integrated SNR, the map's peak over
  its noise; $B_{\mathrm{rms}} = B/\sqrt{12}$ the band's RMS width; $s_R$, $s_{\dot R}$ and
  $s_{\ddot R}$ the bound's standard deviations.

| Quantity | Symbol | Equation | In the code | Scenario 004 |
| :-- | :-- | :-- | :-- | :-- |
| Range bin; rate bin | — | $c/f_s$; $\lambda\,\mathrm{PRF}/N$ | `dsp.delay_bin_centres_m`, `dsp.doppler_bin_centres_mps` | 0.49965 m; 1.4937 m/s |
| Chip | — | $2h + 1$ range bins, every pulse | `crop_slow_time(half_width_bins=16)` | 1024 × 33 |
| Range FFT; bins in the band | $M$; $K$ | next power of two $\ge 4(2h+1)$; $\lvert f\rvert \le B/2$ | `_into_band` | 256; 213 |
| Slow-time phase | $\phi(m)$ | $-2\pi R_b(t)/\lambda = \phi_0 + c_1 m + c_2 m^2 + c_3 m^3$ | `_phase_rad` | — |
| Rate, at pulse 0 | $\dot R_b$ | $-\lambda\,(c_1/2\pi + \kappa)\,\mathrm{PRF}$ | `FineEstimate.bistatic_range_rate_mps` | K3: $\kappa$ = 1 |
| Acceleration; jerk | $\ddot R_b$; $\dddot R_b$ | $-\lambda c_2/(\pi T_{\mathrm{PRI}}^2)$; $-3\lambda c_3/(\pi T_{\mathrm{PRI}}^3)$, each plus what page 7 compensated | `.bistatic_range_acceleration_mps2`, `.bistatic_range_jerk_mps3` | — |
| Delay from the range tone at DFT bin $k$ | $d$ | $-k M/K$, the one nearest the last estimate, modulo $M$ | `_estimate_delay` | — |
| Integrated SNR, measured | $\hat\rho$ | $\lvert\sum_m z_m e^{-j\hat\phi(m)}\rvert^2/(N P_n g) - 1$ | `FineEstimate.snr_linear` | K1, noiseless: 28.76 dB |
| Bound on rate, constant rate | $s_{\dot R}$ | $\dfrac{\lambda\,\mathrm{PRF}}{2\pi}\sqrt{6/(\rho(N^2-1))}$ | `cramer_rao_bounds` | code: 0.020932 m/s at 28.89 dB (step 9) |
| Bound on range | $s_R$ | $c/(2\pi B_{\mathrm{rms}}\sqrt{2\rho})$ | `cramer_rao_bounds` | code: 8.4060 mm |
| Bound on acceleration; on rate with it | $s_{\ddot R}$ | $\lambda\,\mathrm{PRF}^2/\pi\cdot\sqrt{90/(\rho N^4)}$, large $N$ | `cramer_rao_bounds(polynomial_order=2)` | code: 7.917 m/s²; 0.0837 m/s |
| Bound on jerk; on acceleration and rate with it | — | the Fisher information's, order 3 | `cramer_rao_bounds(polynomial_order=3)` | code: 4574 m/s³; 47.46 m/s², 0.2089 m/s |

The echo on the chip is page 7's with the walk gone, and an accelerating target's range
curvature neglected: in the range spectrum, flat across the band,

$$ S(f, m) = A\,e^{-j 2\pi f R_0/c}\;e^{-j 2\pi f_c R_b(t)/c} $$

The first factor is the range tone, the same on every pulse; the second is slow time, the same
at every $f$. Each is read where the other is undone. A tone's frequency is read off its DFT's
peak bin $k$ and an offset $\delta$. Aboutanios and Mulgrew's interpolator, the default, evaluates
the DTFT, the Fourier sum at any frequency rather than only at the bins, half a bin either side,
$X_\pm$, and moves the estimate towards the larger until the two balance:

$$ \delta \leftarrow \delta + \tfrac12\,\mathrm{Re}\,\frac{X_+ + X_-}{X_+ - X_-} $$

The bounds fall as $1/\sqrt{\rho}$: ten times the SNR cuts each to about a third. Fitting
acceleration or jerk costs rate precision, since the rate at pulse 0 trades against them: the
rate's bound grows fourfold with acceleration, tenfold with jerk.

## How it works, step by step

Each step names its function in `datachip`. The input is `data_rfst`, `(n_pulses, n_range)`,
page 7's corrected pulses: in scenario 004, the `.data_rfst` of the `CompensatedPulses` that
`migration.compensate_migration` returns. The estimates come back in a frozen `FineEstimate`: its
`method`, `bistatic_range_m`, `bistatic_range_rate_mps`, `bistatic_range_acceleration_mps2`,
`bistatic_range_jerk_mps3` (nan where not fitted), `snr_linear`, the bound `crb`, `range_index` on
the chip and `doppler_index` on the parent's shifted Doppler axis.

1. **Crop.** `crop_slow_time(data_rfst, centre_range_bin, range_bin_centres_m=,
   rate_bin_centres_mps=, processing=, half_width_bins=16)` returns a `DataChip`: `data`,
   `(n_pulses, 2h + 1[, n_rx])`, a copy with any channel axis whole; `range_offset`, its first
   column in the parent; the parent's bin values; and `processing`. That `ChipProcessing` records
   what the parent's processing did: carrier, band, sample rate, PRF, the noise $P_n$ in one
   cell and, when known, its correlation across range, and page 7's fold factor and acceleration. A carrier, bandwidth, sample rate, PRF, noise
   or band extent not positive and finite, or a band centre not finite, raises `ValueError`; a
   fold factor not an integer, `keystone_applied` not a bool, or a correlation not a tuple,
   `TypeError`; a correlation not starting at 1, or larger than 1 in size, `ValueError`. [Try
   it](#try-it)'s first block builds the axes and the `ChipProcessing`. `parent_index` maps a chip cell back to the parent's, exactly,
   and `range_at_m` a fractional column to metres. Cropping is bookkeeping, with no method to
   choose.
   - **Width.** Sixteen bins either side keep all but 0.05 dB of a compressed echo's energy; at 4
     the chip loses 0.144 dB (`test_a_sixteen_bin_chip_keeps_the_target_energy`).
   - **Edges.** A chip past either end of the range axis is clipped there, and shorter. A centre
     outside the axis, `half_width_bins` below 1, or an axis not one value a parent bin raises
     `ValueError`; a float centre or half-width, even a whole one such as `integrated_peak`'s
     `range_bin`, raises `TypeError`, so cast it with `int`.
   - **A Doppler crop.** `crop_range_doppler` crops a shifted map instead and checks its range
     centre the same way. Its $2h + 1$ rows go round the Doppler circle: a chip across the edge
     carries the parent's rates as they are, jump included, and a Doppler centre past the axis
     wraps; a float Doppler centre raises `TypeError`. A chip wider than the axis is cut to its
     rows. Scenario 006's `doa` stage takes an array's snapshot from it.
2. **Into the band.** `estimate_fine(chip, method="aboutanios_mulgrew", polynomial_order=2)`
   first calls `_into_band`, which pads each pulse to $M$ range bins, four times the chip or
   more, takes the FFT along range and keeps the $K$ frequencies in the band. A compressed
   pulse's band is $B$ wide about zero, the default. A deramped FMCW profile's is one-sided,
   $(-f_s, 0]$, and `ChipProcessing(band_centre_hz=-f_s/2, band_extent_hz=f_s)` says so: read
   as centred, its delay's phase ramp would wrap inside the band, and a range off a bin centre
   lands up to 0.75 of a bin out (`test_an_fmcw_chip_is_ranged_where_its_one_sided_band_lies`).
   A Doppler chip, a chip with channels or an infinite sample, an unknown method, a chip of one
   range bin, fewer pulses than the method needs, or a band holding fewer than 3 of the $M$ bins
   raises `ValueError`. A tone needs 3 pulses; at orders 2 and 3, `"cpf"` and `"grft"` need 3
   and 5, `"haf"` 5 and 7. A NaN sample, a missing one, makes every estimate and bound NaN.
3. **Start** (`estimate_fine`). The first delay is the column of the brightest cell of the chip's
   own map, the FFT over its pulses, not the centre column. The target may sit off that column,
   and every pulse adds in phase at its cell, so noise rarely moves it.
4. **Slow time, a tone.** Focusing range at delay $d$, `_focus_range`, sums the band with the
   delay's phase ramp undone, $z_m = \frac1M\sum_f S(f, m)\,e^{+j2\pi f d/f_s}$: band-limited
   interpolation of each pulse at $d$. `estimate_tone(z, method=, n_iterations=2)` returns its
   frequency in bins of its $N$-point DFT, in $[0, N)$: $c_1 N/2\pi$, wrapped. Five interpolators:
   - `"aboutanios_mulgrew"`, the default: `n_iterations` of the update above, the DTFT evaluated
     directly (`_fourier.aboutanios_mulgrew`, shared with page 7's `integrated_peak`);
   - `"quinn"`, `"jacobsen"` and `"candan"`: one step from the peak and its two neighbours, each
     formula in the function's docstring. Cheaper, they err by about 1.3 to 1.5 bounds averaged
     over offsets at 28.9 dB ([Try it](#try-it)), up to 2 at the worst offset;
   - `"parabolic"`, the vertex of a parabola through $\lvert X\rvert$: the baseline, biased by
     up to 0.23 of a bin ([Try it](#try-it)).

   Interpolation on Fourier coefficients is the field's sub-bin estimator: a coarse FFT peak,
   then a fine step, Rife and Boorstyn's way to their maximum-likelihood estimate
   (*unverified*). Candan's correction, $\tan(\pi/N)/(\pi/N)$, matches his paper. Quinn's,
   Jacobsen's and Aboutanios and Mulgrew's formulas match theirs (*unverified*, each checked
   numerically). All assume a rectangular window, which slow time on a chip has.
5. **Range, a tone.** The pulses, summed with the slow-time phase taken out, leave $K$ values of
   the range spectrum: a tone at bin $k$. `_estimate_delay` reads it by `estimate_tone` and turns
   it into $d = -kM/K$ chip bins.
6. **Alternate** (`estimate_fine`'s loop). Steps 4 and 5 run twice, each focused by the other's
   latest estimate; then slow time is focused once more at the final $d$. The count is fixed,
   with no stopping test ([Limits](#limits)): the second pass reads slow time at the estimated
   delay, not the start column, and on 20 noisy model chips a third changed neither error.
7. **Polynomial phase** (`method="haf"`, `"cpf"` or `"grft"`). Steps 4 to 6 run with the
   Aboutanios-Mulgrew tone. Then, once, `_fit_polynomial_phase` fits $c_2$, and with
   `polynomial_order=3` also $c_3$, to the focused slow time, then $c_1$ by that tone on what is
   left, and range is focused again by that polynomial. Whatever the method, any other integer
   `polynomial_order` raises `ValueError`, and one not an integer, such as `2.0`, `TypeError`. A tone method fits constant rate at either order: its
   acceleration and jerk are nan, and on an accelerating target its rate falls near the burst's
   middle.
   - `"haf"`, the baseline: the **high-order ambiguity function** multiplies slow time by
     delayed, conjugated copies of itself, which leaves a tone at $2c_2\ell$ at lag
     $\ell = N/2$ (order 3: first one at $6c_3\ell^2$, at $\ell = N/3$). Peleg and Porat
     (*unverified*), lags included.
   - `"cpf"`: the **cubic phase function**
     $\mathrm{CP}(n, \Omega) = \sum_m z_{n+m} z_{n-m} e^{-j\Omega m^2}$ peaks at the phase's
     second derivative, $\Omega = 2c_2 + 6c_3 n$, at the centre $n$; order 3 reads it also a
     quarter of the burst either side. Its peak is found by an FFT over $m^2$, then a line
     search, within $\lvert\Omega\rvert \le 4\pi/N$. The CPF is O'Shea's (*unverified*); its
     slices and limit are the module's own, as Limits says.
   - `"grft"`: from the CPF's fit, Nelder-Mead maximises
     $\lvert\sum_m z_m e^{-j(c_1 m + c_2 m^2 + c_3 m^3)}\rvert$, the likelihood over the phase,
     range held at the focused delay: phase-only maximum likelihood, Peleg and Porat's, Xu et
     al.'s generalised Fourier transform ([Limits](#limits)).
8. **SNR and parent coordinates** (`estimate_fine`'s last lines, then `_in_parent_coordinates`).
   The chip's SNR is the focused sum's power over $N P_n g$, less the noise's own 1, floored at
   $10^{-12}$. The gain $g$ (`_noise_gain`) is the share of a cell's noise the focus keeps, from
   the noise's correlation across range; without one the band is flat and $g = 1$. The delay becomes `bistatic_range_m` by the parent's range axis. $c_1$ becomes
   the Doppler at pulse 0, the burst's first, plus $\kappa$ PRFs, then the rate through
   `propagation.bistatic_range_rate_from_doppler_mps`, which holds the sign. $c_2$ and $c_3$
   become the Doppler's first and second derivatives, then acceleration and jerk the same way,
   each plus what page 7 removed. `doppler_index` is $c_1$'s bin.
9. **The bound.** `cramer_rao_bounds(snr_linear, n_pulses=, carrier_frequency_hz=,
   bandwidth_hz=, prf_hz=, polynomial_order=1)` returns `CramerRaoBounds`: range, rate and, to
   the order asked, acceleration and jerk (nan beyond). It inverts the Fisher information of the
   echo with the walk in, $A\,e^{-j 2\pi (f_c + f) R_b(t)/c}$, amplitude and phase unknown (Kay,
   ch. 15; Peleg and Porat; both *unverified*). There the band's spread multiplies every motion
   term, which couples range to them. So without acceleration its rate bound is Rife and
   Boorstyn's tone bound, 1.1 parts in $10^4$ tighter, and its range bound the delay bound,
   3.2 parts in $10^4$ looser
   (`test_constant_rate_bound_is_the_closed_form_of_range_rate_and_phase`). `estimate_fine`
   gives it at the SNR it measured, to the order it fitted. An order outside 1 to 3, fewer
   pulses than the order plus 1, or an SNR, carrier, bandwidth or PRF that is not positive and
   finite (NaN included) raises `ValueError`, each naming its argument; an order or a pulse count
   that is not an integer raises `TypeError`.

## Try it

This builds K1's keystoned echo in noise at 28.89 dB, flat across its band, reads it off the
map's grid, then off a chip:

```python
import numpy as np

from radar_forge.constants import SPEED_OF_LIGHT_MPS
from radar_forge.datachip import ChipProcessing, crop_slow_time, estimate_fine
from radar_forge.dsp import delay_bin_centres_m, doppler_bin_centres_mps
from radar_forge.units import db_to_power

carrier_hz, sample_rate_hz, prf_hz, n_pulses = 9.8e9, 600e6, 50e3, 1024  # scenario 004's
range_axis_m = delay_bin_centres_m(128, sample_rate_hz, range_gate_start_m=4970.0)
rate_axis_mps = doppler_bin_centres_mps(n_pulses, 1 / prf_hz, SPEED_OF_LIGHT_MPS / carrier_hz)
f_hz = np.fft.fftfreq(128, 1 / sample_rate_hz)  # range frequency
in_band = np.abs(f_hz) <= 250e6  # the 500 MHz pulse's band
delay_ramp = np.exp(-2j * np.pi * f_hz * (5000.0 - range_axis_m[0]) / SPEED_OF_LIGHT_MPS)
route_m = 5000.0 - 680.0 * np.arange(n_pulses)[:, None] / prf_hz  # keystoned: no walk
slow_time = np.exp(-2j * np.pi * carrier_hz * route_m / SPEED_OF_LIGHT_MPS)
white = np.random.default_rng(1).normal(size=(n_pulses, 128, 2)) @ [1, 1j] / np.sqrt(2)
echo = slow_time * delay_ramp * np.sqrt(db_to_power(28.886) / n_pulses / in_band.sum())
data_rfst = np.fft.ifft(in_band * (echo + white), axis=1) * 128 / np.sqrt(in_band.sum())
rd_map = np.fft.fftshift(np.fft.fft(data_rfst, axis=0), axes=0)  # page 4's map
row, column = np.unravel_index(np.abs(rd_map).argmax(), rd_map.shape)
print(f"map:  {range_axis_m[column]:.4f} m, {rate_axis_mps[row]:.4f} m/s")
processing = ChipProcessing(carrier_hz, 500e6, sample_rate_hz, prf_hz, noise_power_w=1.0)
chip = crop_slow_time(
    data_rfst,
    int(column),
    range_bin_centres_m=range_axis_m,
    rate_bin_centres_mps=rate_axis_mps,
    processing=processing,
)
fine = estimate_fine(chip)
print(f"chip: {fine.bistatic_range_m:.4f} m, {fine.bistatic_range_rate_mps:.4f} m/s")
crb = fine.crb
print(f"crb:  {crb.sigma_bistatic_range_m:.4f} m, {crb.sigma_bistatic_range_rate_mps:.4f} m/s")
```

```text
map:  5000.0385 m, -679.6355 m/s
chip: 5000.0050 m, -680.0100 m/s
crb:  0.0088 m, 0.0220 m/s
```

Against the truth, 5000 m and −680 m/s, the chip is within one bound on each; the map is 4.4
and 16.6 bounds out. This prices the five interpolators on a 64-pulse tone, noiseless at 400
offsets, then in noise at the same integrated SNR, each error over the bound:

```python
import numpy as np

from radar_forge.datachip import FINE_METHODS, estimate_tone
from radar_forge.units import db_to_power

n, snr, rng = 64, db_to_power(28.886), np.random.default_rng(1)
bound_bins = np.sqrt(6 / (snr * (n**2 - 1))) * n / (2 * np.pi)  # Rife and Boorstyn
offsets = rng.uniform(-0.5, 0.5, 400)  # off bin 5, in bins
tones = np.exp(2j * np.pi * (5 + offsets[:, None]) * np.arange(n) / n)
noisy = tones + rng.normal(0, np.sqrt(n / snr / 2), (400, n, 2)) @ [1, 1j]
for method in FINE_METHODS[:5]:  # the tone methods
    bias = max(abs(estimate_tone(x, method=method) - 5 - o) for x, o in zip(tones, offsets))
    error = [estimate_tone(x, method=method) - 5 - o for x, o in zip(noisy, offsets)]
    rmse = np.sqrt(np.mean(np.square(error))) / bound_bins
    print(f"{method:<18} noiseless {bias:.1e} bins, noisy {rmse:.2f} bounds")
```

```text
aboutanios_mulgrew noiseless 3.1e-08 bins, noisy 1.02 bounds
parabolic          noiseless 2.3e-01 bins, noisy 12.05 bounds
quinn              noiseless 3.0e-04 bins, noisy 1.27 bounds
jacobsen           noiseless 3.0e-04 bins, noisy 1.52 bounds
candan             noiseless 1.0e-04 bins, noisy 1.52 bounds
```

Only Aboutanios-Mulgrew reaches the bound at every offset: Quinn's form loses most on a bin
centre, Jacobsen's and Candan's near half a bin off, and the parabola's bias swamps the noise.
This gives K2's echo, accelerating, to each method, noiseless:

```python
import numpy as np

from radar_forge.constants import SPEED_OF_LIGHT_MPS
from radar_forge.datachip import ChipProcessing, crop_slow_time, estimate_fine

carrier_hz, sample_rate_hz, prf_hz = 9.8e9, 600e6, 50e3  # scenario 004's radar
f_hz = np.fft.fftfreq(128, 1 / sample_rate_hz)
delay_ramp = np.exp(-2j * np.pi * f_hz * 30.0 / SPEED_OF_LIGHT_MPS)  # 30 m into the gate
pulse = np.fft.ifft((np.abs(f_hz) <= 250e6) * delay_ramp)  # its peak in range bin 60
t_s = np.arange(1024)[:, None] / prf_hz
route_m = 5000.0 - 680.0 * t_s - 294.2 * t_s**2 / 2  # K2, keystoned; range curvature left out
data_rfst = np.exp(-2j * np.pi * carrier_hz * route_m / SPEED_OF_LIGHT_MPS) * pulse
print(f"map peak: Doppler bin {(np.abs(np.fft.fft(data_rfst[:, 60])).argmax() + 512) % 1024}")
processing = ChipProcessing(carrier_hz, 500e6, sample_rate_hz, prf_hz, noise_power_w=1.0)
axes = {"range_bin_centres_m": np.arange(128.0), "rate_bin_centres_mps": np.zeros(1024)}
chip = crop_slow_time(data_rfst, 60, **axes, processing=processing)  # axes not printed
for method in ("aboutanios_mulgrew", "haf", "cpf", "grft"):
    fine = estimate_fine(chip, method=method)
    rate, acceleration = fine.bistatic_range_rate_mps, fine.bistatic_range_acceleration_mps2
    print(
        f"{method:<18} {rate:9.3f} m/s, {acceleration:8.2f} m/s2, "
        f"Doppler bin {fine.doppler_index:.2f}"
    )
```

```text
map peak: Doppler bin 969
aboutanios_mulgrew  -682.775 m/s,      nan m/s2, Doppler bin 969.10
haf                 -680.000 m/s,  -294.20 m/s2, Doppler bin 967.24
cpf                 -680.000 m/s,  -294.20 m/s2, Doppler bin 967.24
grft                -680.000 m/s,  -294.20 m/s2, Doppler bin 967.24
```

The phase methods give pulse 0's rate and Doppler; the tone, one rate for a changing one, lands
near the burst's middle, where the rate is −683.01 m/s. In noise they part: on K2's chip over 500
trials, the acceleration's RMS error stays under 1.2 bounds for `"grft"` and 1.5 for `"cpf"`
(`test_grft_and_cpf_acceleration_approach_the_bound_on_k2`).

## Try it in a scenario

Use [scenario 004 K1](../../config/scenario_004_keystone_k1.toml); its `keystone` stage crops a
chip at scan 0's keystoned peak, with noise, and estimates on it:

```bash
uv run python scripts/run_scenario.py config/scenario_004_keystone_k1.toml
```

It prints the opening's estimates as `fine_bistatic_range_m` and `fine_bistatic_range_rate_mps`,
the SNR it measured, `fine_snr_db = 28.6349`, the bounds at it, `range_crb = 0.00865255` and
`rate_crb = 0.0215462`, and each error over its bound, `range_error_crb = -2.00583` and
`rate_error_crb = 1.40655`. Its `[verify]` checks only the rate, within 3 bounds.

**Knob:** in a copy of the TOML, set `rcs_dbsm = -20.0` and run it with `--out runs/k1_weak`.
The SNR falls 10.20 dB, to `fine_snr_db = 18.43`, and the bounds widen 3.24-fold:
`range_crb = 0.0280149`, `rate_crb = 0.0697614`. The errors grow with them, the same noise draw
scaled, so in bounds they barely move (−1.98 and 1.44). Only `predicted_snr_db` fails,
rightly: `[verify]` expects 28.89 dB.

`_k2` estimates by `"grft"`, as its migration searched an acceleration: −306.96 m/s² against
the true −294.20, −1.58 of its 8.10 m/s² bound, and −679.862 m/s at pulse 0. `_k3` unfolds
the rate by its fold factor 1: −2199.99 m/s, not the folded −670.45.

## Things that look like bugs and aren't

**`fine_snr_db` reads 28.63, not the 28.89 the `geometry` stage predicts.** A noiseless chip
reads 0.13 dB under the prediction. The keystone loses about 0.08 dB (page 7), and keeping only
the band about 0.06 dB: the chirp's spectrum outside ±250 MHz holds 1.3 % of its power, which
the echo's focused sum loses twice over, coherently, and the noise once; the two losses overlap. This scan's noise
takes the rest.

**A phase method's `doppler_index` can miss the map's peak.** On a map with its acceleration
left in, its rate and Doppler are pulse 0's: 967.24 in [Try it](#try-it)'s third block. That map
peaks at the burst's mean Doppler, bin 969, while K2's corrected map peaks at pulse 0's, 967.
Compare a phase method with the truth at pulse 0, as K2's `[verify]` does.

## Limits

- **`"grft"` is not the GRFT.** It searches the phase alone: Peleg and Porat's phase-only maximum
  likelihood, Xu et al.'s generalised Fourier transform. Xu et al.'s generalised Radon-Fourier
  transform searches range and phase together; the two agree only while the echo stays in one
  range bin, as after the keystone.
- **Two alternations, not convergence.** The established way is the joint two-dimensional
  maximum likelihood (the GRFT above), or alternation run until the estimates stop moving.
- **A flat band.** The range tone and the bound take the echo as flat across $B$. A chirp's
  spectrum ripples, and a window tapers it: the interpolators then bias the delay, and
  $B_{\mathrm{rms}} = B/\sqrt{12}$ overstates the width, so the range bound is too tight.
  Without `noise_range_correlation` the SNR also takes all of a cell's noise as in band: scenario
  004's compressed chirp keeps 98.7 % there, so the SNR would read 0.058 dB low and each bound
  0.7 % loose. `verify/keystone` and `verify/doa` pass the correlation.
- **CPF's slices and limit.** O'Shea's two-slice estimator of $c_3$ reads the centre and a slice
  about $0.11N$ from it, chosen for the least error (*unverified*, as Wang and Yang report it);
  the code reads $N/4$ either side. The limit $\lvert\Omega\rvert \le 4\pi/N$, a Doppler sweeping
  at most two PRFs over the burst, is the module's own prior, not an aliasing bound: $\Omega$ is
  identifiable modulo $2\pi$.
- **HAF aliases past one PRF of sweep.** Its lag-$N/2$ tone wraps: at a Doppler sweeping 1.2
  PRFs over the burst, 89,622 m/s², it reads 0.8 PRF the other way, 59,748 m/s² of the wrong
  sign. Its rate is wrong too, −640.89 m/s against −680, and no error is raised. CPF and GRFT
  hold to 2 PRFs; K2 sweeps 0.004 PRF.
- **Jerk is unobservable in a 20 ms burst.** Its bound is 4574 m/s³ at 28.89 dB. On K1, K2 and
  K3 the cubic fit returns jerk within 3 bounds of zero in at least 99 of 100 trials. On a model
  chip with 44 rad of cubic phase (−1.5×10⁵ m/s³), where jerk is observable, its RMS error over
  200 trials stays under 1.5 bounds. Both are slow tests in `test_datachip.py`.
- **One echo, one channel, a slow-time chip.** The model holds one echo; a second inside the
  chip is not modelled. `estimate_fine` refuses a Doppler chip or one with channels: scenario
  006's `doa` stage estimates on its beam's profiles instead.
- **A chip the walk was not taken out of breaks the model.** With `[migration] method = "none"`,
  K1's chip reads 4995.99 m and −692.99 m/s: 81 rate bounds out. In this noisy run the range is
  not the burst's mean, 4993.04 m; noiseless, the chip reads 4992.86 m.
  `ChipProcessing.keystone_applied` records whether the keystone ran, but nothing reads it, so
  nothing guards against such a chip.

## References

*Unverified* marks a source not opened for this page; its clause rests on the module's
docstring and a numerical check.

- D. C. Rife and R. R. Boorstyn, "Single-tone parameter estimation from discrete-time
  observations," *IEEE Trans. Inf. Theory*, vol. 20, no. 5, pp. 591–598, 1974.
- B. G. Quinn, "Estimating frequency by interpolation using Fourier coefficients," *IEEE Trans.
  Signal Process.*, vol. 42, no. 5, pp. 1264–1268, 1994.
- E. Jacobsen and P. Kootsookos, "Fast, accurate frequency estimators," *IEEE Signal Process.
  Mag.*, vol. 24, no. 3, pp. 123–125, 2007.
- Ç. Candan, "A method for fine resolution frequency estimation from three DFT samples," *IEEE
  Signal Process. Lett.*, vol. 18, no. 6, pp. 351–354, 2011.
- E. Aboutanios and B. Mulgrew, "Iterative frequency estimation by interpolation on Fourier
  coefficients," *IEEE Trans. Signal Process.*, vol. 53, no. 4, pp. 1237–1242, 2005.
- S. Peleg and B. Porat, "Estimation and classification of polynomial-phase signals," *IEEE
  Trans. Inf. Theory*, vol. 37, no. 2, pp. 422–430, 1991; and "The Cramer-Rao lower bound for
  signals with constant amplitude and polynomial phase," *IEEE Trans. Signal Process.*, vol. 39,
  no. 3, pp. 749–752, 1991.
- P. O'Shea, "A fast algorithm for estimating the parameters of a quadratic FM signal," *IEEE
  Trans. Signal Process.*, vol. 52, no. 2, pp. 385–393, 2004.
- J. Xu, X.-G. Xia, S.-B. Peng, J. Yu, Y.-N. Peng and L.-C. Qian, "Radar maneuvering target
  motion estimation based on generalized Radon-Fourier transform," *IEEE Trans. Signal
  Process.*, vol. 60, no. 12, pp. 6190–6201, 2012 (its abstract opened).
- S. M. Kay, *Fundamentals of Statistical Signal Processing: Estimation Theory*, Prentice Hall,
  1993, ch. 15.
