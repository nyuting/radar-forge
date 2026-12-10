# 1. The radar and its link budget

Before you simulate a single sample, you want to know whether your radar can see the target: how
strong its echo is against the noise, how close two targets can be and still show as two, and where
the echo lands on the range-Doppler map (echo strength against range and range rate) that
[page 4](04-range-doppler-processing.md) builds. This page answers all three from the settings
(power, carrier, bandwidth, sample rate, antenna gains, noise figure, and the length and rate of the
chirps, or frequency sweeps); every later stage of [the chain](README.md#the-chain) reads them.

Skip this, and a target that is not where you expect has three suspects: an echo too weak to beat
the noise, an echo the radar puts in the wrong place, or a bug. Arithmetic on the settings tells
them apart before any data exists. Follow the power out to the target and back, and weigh what
returns against the receiver's noise: that is the **link budget**. Then the bandwidth sets how
finely the radar resolves range, and the pulse repetition frequency (PRF, chirps sent per second)
how fast a target can move, and for a pulsed radar how far, before its echo lands out of place.

## What this stage does

**An example.** Scenario 001 watches a light aircraft from a Durham rooftop. Its variants differ
in their bursts, runs of chirps at one PRF: S1 is low-PRF FMCW (frequency-modulated continuous
wave: chirps back to back), S2 medium-PRF pulsed at ten times the power, S3 FMCW at two PRFs.
Mixing each FMCW echo with the chirp going out, the **deramp**, leaves a steady **beat** tone
whose frequency grows with the echo's delay ([page 3](03-waveforms-and-signals.md)). S1's 100 W
at 9.8 GHz spreads twice and is caught once:

```
 P_t = 100 W, G_t = 30 dBi ──► spreads over 4π R_T² ──► target, σ = 10 m² ──► spreads over 4π R_R²
   ──► caught by an antenna of area G_r λ²/(4π), G_r = 30 dBi ──► P_r = 4.96e-15 W at 17.56 km
   ──► against the noise in the band, k T_0 F B = 1.60e-14 W: SNR = P_r / (k T_0 F B) = −5.08 dB
```

$P_t$ and $P_r$ are the power sent and received, $G_t$ and $G_r$ the antennas' gains, $R_T$ and
$R_R$ the distances out and back; $\sigma$ the radar cross-section (RCS), how large the target
looks; dBi, decibels over an antenna radiating equally every way; $\lambda$ the wavelength, 30.6 mm;
$k$ Boltzmann's constant; $T_0$ = 290 K; $F$ the noise figure, how much noisier the receiver is than
an ideal one at $T_0$ (3 dB, ×2); $B$ the chirp's 2 MHz band. This signal-to-noise ratio (SNR) is
the echo against all the noise in that band, before any processing. Deramping and page 4's range
FFT, together the filter matched to the chirp of length $T_c$ = 1 ms, gain $B T_c$ = 2000 times,
and the Doppler FFT lifts the SNR to 52.01 dB. The bandwidth alone sets the range resolution,
light's speed over twice it: 75 m of slant (straight-line) range.

**Where the echo lands.** Every range here is a **bistatic range**, the whole route from transmitter
to target to receiver, and every rate its time derivative, positive receding. One site makes a radar
monostatic, two bistatic; for one, a target 10 km out closing at 100 m/s is at 20 km and
−200 m/s ([the conventions](README.md#conventions-used-on-every-page)). The map's rate axis spans
the **rate period**, the wavelength times the PRF, 30.6 m/s in S1 at 1 kHz, centred on zero. S1's
aircraft recedes at 56.16 m/s, so its rate **folds**: the map shows it at its true range, 35.12 km,
but at −5.02 m/s, its rate less two periods. The range axis spans the **range period**, 149.9 km in
S1, set by its sample rate; a pulsed radar's is the route light covers between pulses. A farther
echo lands at its range less whole periods: S2's period is 11.99 km, so the aircraft shows at
11.14 km, 35.12 km less two periods.

**Why not make both periods large?** For a pulsed radar the PRF sets both, in opposite directions:
raise it and the rate period grows while the range period shrinks, their product fixed by the
carrier. An FMCW radar whose chirps fill each repetition, as S1's do, must shorten them to raise the
PRF: the sweep steepens, and the range period shrinks unless the sample rate rises.

In order, this stage:

1. describes the transmitter and receiver; a bad setting (a negative power, say) is a `ValueError`;
2. puts them at one site or two, as one radar;
3. derives the wavelength, the range resolution and the range and rate periods;
4. describes the target by its RCS;
5. finds the target's route to each antenna ([page 2](02-geometry-and-propagation.md));
6. computes the echo's power and divides it by the noise.

Next, [page 2](02-geometry-and-propagation.md) finds each target's route and echo,
[page 3](03-waveforms-and-signals.md) makes the samples, and page 4 turns them into the map.

## Quantities and equations

| Quantity | Symbol | Equation | In the code | Scenario 001 S1 |
| :-- | :-- | :-- | :-- | :-- |
| Wavelength | $\lambda$ | $\lambda = c / f_c$ | `Transmitter.wavelength_m` | 30.5911 mm |
| RCS from dBsm (decibels over 1 m²) | $\sigma$ | $\sigma = 10^{\sigma_{\mathrm{dBsm}}/10}$ | `dbsm_to_m2`, `PointTarget.from_dbsm` | 10.0 dBsm = 10.0 m² |
| Received power | $P_r$ | $P_r = \dfrac{P_t G_t G_r \lambda^2 \sigma}{(4\pi)^3 R_T^2 R_R^2 L}$ | `received_power_w` | 4.9590e-15 W at $R_T = R_R$ = 17 560.7 m |
| Noise density | $N_0$ | $N_0 = k T_0 F$ | `Receiver.noise_density_w_per_hz` | 7.9888e-21 W/Hz |
| Noise per complex sample | — | $N_0 f_s$ | `Receiver.noise_power_per_sample_w` | 7.9888e-15 W |
| Noise in the chirp band | — | $N_0 B = k T_0 B F$ | `Radar.noise_power_in_band_w` | 1.5978e-14 W |
| SNR in the band, before processing | SNR | $\mathrm{SNR} = P_r / (k T_0 B F)$ | `received_power_w / noise_power_in_band_w` | −5.08 dB |
| Range resolution | $\Delta R$ | $\Delta R = c / 2B$ | `Radar.range_resolution_m` | 74.9481 m |
| Range resolution of a bistatic pair, along the bisector | $\Delta R(\beta)$ | $\Delta R(\beta) = c / (2B\cos(\beta/2))$ | no function: `range_resolution_m / np.cos(beta / 2)` | 74.9481 m ($\beta$ = 0) |
| Pulse repetition interval | $T_{\mathrm{PRI}}$ | $T_{\mathrm{PRI}} = 1 / \mathrm{PRF}$ | `Transmitter.pulse_repetition_interval_s` | 1.000 ms |
| Duty cycle | $d$ | $d = T_c \cdot \mathrm{PRF}$ | `Transmitter.duty_cycle_linear` | 1.00 |
| Sweep rate | $\alpha$ | $\alpha = B / T_c$ | `Transmitter.sweep_rate_hzps` | 2.0000e9 Hz/s |
| Delay period | $\tau_{\mathrm{period}}$ | $f_s / \alpha$ (FMCW), $1/\mathrm{PRF}$ (pulsed) | `Radar.delay_period_s` | 500 µs |
| Range period | $R_{\mathrm{period}}$ | $c\,\tau_{\mathrm{period}}$: $c f_s / \alpha$ (FMCW), $c / \mathrm{PRF}$ (pulsed) | `Radar.range_period_m` | 149.896 km (74.948 km slant) |
| Rate period | $v_{\mathrm{period}}$ | $v_{\mathrm{period}} = \lambda\,\mathrm{PRF}$, shown as $\pm v_{\mathrm{period}}/2$ | `Radar.rate_period_mps` | 30.5911 m/s: ±15.2955 m/s (±7.6478 m/s radial) |
| Baseline | $L_b$ | distance between the two sites | `Radar.baseline_m` | 0.0 m |
| Bistatic angle | $\beta$ | the angle at the target between the legs, by atan2 ([page 2](02-geometry-and-propagation.md#quantities-and-equations)) | `TargetGeometry.bistatic_angle_rad` | 0 |

The S1 received power and SNR are for the target's true range at scan 0, the first, 17 560.7 m,
from `truth_geometry`. S1 is monostatic, so $R_T = R_R$, $L_b = 0$ and $\beta = 0$. Scenario 002's
X-band radar flies the S1 waveform over a 19 601.4 m baseline, with the same $R_{\mathrm{period}}$
and $v_{\mathrm{period}}$: neither depends on where the antennas stand. In the bistatic range
$R_b = R_T + R_R$ a resolution cell is always $c/B$ = 149.9 m; $\Delta R(\beta)$ is that cell on the
ground, along the bisector of $\beta$: 74.95 m at $\beta = 0$, 86.54 m at 60° and 105.99 m at 90°.

The radar equation, in Willis's bistatic form. One site has $R_T = R_R = R$, so power falls as
$1/R^4$ and doubling the range costs 12 dB. With two sites, $\sigma$ is the bistatic RCS; $L \ge 1$
is the total loss factor, linear (`loss_linear`):

$$P_r = \frac{P_t\, G_t\, G_r\, \lambda^2\, \sigma}{(4\pi)^3\, R_T^2\, R_R^2\, L}$$

The noise. Every noise power is $N_0$ times a bandwidth; which bandwidth depends on the question.
Over the transmitted band $B$ it gives the table's SNR, before any processing. MATLAB's
`radareqsnr` quotes instead a pulse's energy over $N_0$, what a filter matched to it sees, $B T_c$
times more ([Try it](#try-it)). A complex sample at rate $f_s$ holds the sampled band, $N_0 f_s$,
and that is what `signal` adds to the cube and the `geometry` stage prints: −140.98 dBW (decibels
over 1 W) in S1, 3.01 dB below $N_0 B$, as $f_s = B/2$. Double $B$ and the band's noise doubles,
3.01 dB, while $N_0 f_s$ does not move:

$$N_0 = k\, T_0\, F, \qquad \mathrm{SNR} = \frac{P_r}{N_0 B}$$

**The trade between the two periods.** A waveform that repeats every $T_{\mathrm{PRI}}$ cannot
tell a delay $\tau$ from $\tau + T_{\mathrm{PRI}}$. Its carrier phase, $-2\pi R_b/\lambda$, is
sampled once per repetition, so it cannot tell a Doppler shift $f$ from $f + \mathrm{PRF}$: rate
folds once the phase turns more than half a cycle between chirps, at
$|\dot R_b| = \lambda\,\mathrm{PRF}/2$. So the rate period is $\lambda/T_{\mathrm{PRI}}$, and its
product with a range period of one repetition, a pulsed radar's, does not depend on the PRF:

$$R_{\mathrm{period}}\, v_{\mathrm{period}} = \frac{c}{\mathrm{PRF}} \cdot \lambda\, \mathrm{PRF} = c\lambda$$

Textbooks quote the one-sided monostatic limits, $R_{ua} = c/(2\,\mathrm{PRF}) =
R_{\mathrm{period}}/2$ and $v_{ua} = \lambda\,\mathrm{PRF}/4 = v_{\mathrm{period}}/4$ of radial
velocity, so their $R_{ua}\, v_{ua} = c\lambda/8$: the same physics in another convention. A
designer uses the product three ways:

- **As a test.** Multiply the range span the radar must cover by the rate span, both of route. If
  the product is above $c\lambda$, no single PRF does both, and the choice is which axis folds: a
  low PRF keeps range and folds rate (S1); a high PRF keeps rate and folds range (S2, for this
  aircraft in this window); a medium PRF folds both a little. S2 is called medium because a target
  faster than ±382 m/s of bistatic range rate would fold there too.
- **To size the cure.** The folded axis is recovered from several PRFs (page 4), and the ratio of
  the product needed to $c\lambda$ says how far they must stretch it.
- **To compare bands.** $c\lambda = c^2/f_c$, so at 2.8 GHz it is 3.5 times what it is at
  9.8 GHz. Scenario 002 shows it: the same waveform and the same flight fold the rate in 107 of
  120 scans at X-band and in 42 at S-band.

An FMCW burst can only do worse. Its sample rate limits the beat frequency, and so the delay, to
$f_s/\alpha$. And a real FMCW radar, its chirps back to back, cannot place an echo that arrives
after its own chirp has ended: the **chirp cap**, a delay of $T_c$, $c T_c$ of route. A burst's
**reach**, the longest route it can place, is $c$ times the smaller of $f_s/\alpha$ and $T_c$; reach
times rate period is $c\lambda \cdot d \cdot \min(f_s/B, 1)$. S1 has $d = 1$ and $f_s/B = 0.5$: it
reaches half of $c\lambda$, limited by its sample rate, not its PRF. Raise an FMCW PRF at $d = 1$
and the chirp must shorten, $\alpha$ grows, and the range period $c f_s/\alpha$ shrinks with it
unless $f_s$ grows too: S3 runs 200 and 166.7 µs chirps at $f_s$ = 4 MHz.

## How it works, step by step

[Try it](#try-it) runs these steps on S1. Physical constants come from `radar_forge.constants`,
never typed in ([conventions](README.md#conventions-used-on-every-page)); $T_0$ is
`STANDARD_NOISE_TEMPERATURE_K`.

1. **The transmitter and the receiver** (`radar_forge.radar`). `Transmitter(carrier_frequency_hz,
   bandwidth_hz, transmit_power_w, gain_tx_dbi, chirp_duration_s, prf_hz, waveform)` and
   `Receiver(sample_rate_hz, gain_rx_dbi, noise_figure_db)` are frozen: they check their settings
   once, then only answer questions. Each raises a `ValueError` naming the setting it refuses (a
   `TypeError` for one that is not a number):
   - any setting that is NaN (not a number) or infinite, a gain included, because no radar has
     one and a NaN slips past every other check;
   - a frequency, bandwidth, power, chirp length, PRF or sample rate of zero or less, which has no
     physical meaning: `Transmitter(9.8e9, 2.0e6, -1.0, 30.0, 1.0e-3, 1.0e3)` raises
     `transmit_power_w must be strictly positive; got -1.0.`;
   - a duty cycle above 1, because the next chirp would start before this one ends;
   - a negative noise figure, because a receiver cannot improve the SNR;
   - a waveform other than `"fmcw"`, `"pulsed"` or `"noise"`, the three the generators build.

   The gains are decibels and may be negative. The transmitter derives `wavelength_m`,
   `pulse_repetition_interval_s`, `duty_cycle_linear`, `sweep_rate_hzps` and `gain_tx_linear`;
   the receiver `gain_rx_linear`, `noise_figure_linear`, `noise_density_w_per_hz` and
   `noise_power_per_sample_w`. In $N_0 = k T_0 F$, $T_0 F$ is the system temperature MATLAB's
   `radareqsnr` takes ([Limits](#limits)).
2. **The radar** (`radar_forge.radar`). `Site(latitude_deg, longitude_deg, altitude_m)` is where an
   antenna stands, altitude above the WGS-84 ellipsoid. `Radar(transmitter, receiver, tx_site,
   rx_site=None)` puts them together, monostatic with no `rx_site` and bistatic with one
   elsewhere: one class, as a monostatic radar is a bistatic one with a zero baseline. MATLAB's
   `radareqpow` does the same, taking one range for one site and a pair, `[TxRng RxRng]`, for
   two. It gives `is_monostatic`, `baseline_m`, `n_samples_per_chirp` and `n_samples_per_pri`,
   the row length of the `(n_pulses, n_samples)` cube. A `ValueError` comes from:
   - `Site`, at a latitude beyond ±90° or a coordinate that is NaN or infinite, which names no
     place on Earth;
   - `Radar`, at a pulsed receiver whose $f_s$ is below $B$, because the pulse would alias;
   - `Radar`, at a noise code whose $f_s$ is not $B$ exactly, because the code fills the sampled
     band, or whose `n_samples_per_pri` is not `n_samples_per_chirp`, because it is continuous.

   FMCW gets no check: its sample rate is free and, with the sweep rate, sets the range period.
3. **The resolution and the periods** (`radar_forge.radar`). `Radar.wavelength_m`,
   `range_resolution_m`, `delay_period_s`, `range_period_m`
   and `rate_period_mps`, the same for one site or two. $c/2B$ is MATLAB's `bw2rangeres`; the FMCW
   delay period $f_s/\alpha$ is the sampling theorem on the beat tone ([Limits](#limits)).
4. **The target** (`radar_forge.propagation`). `PointTarget.from_dbsm(10.0)` gives a target whose
   `rcs_m2` is 10.0. `dbsm_to_m2` and `m2_to_dbsm` convert arrays either way. `PointTarget` and
   `swerling_rcs_m2`'s mean refuse a cross-section that is negative, NaN or infinite. `m2_to_dbsm`
   refuses a negative or infinite one and zero, which has no decibel value, and returns NaN for
   NaN, an absent area. A scenario's `[[target]]` gives `rcs_dbsm`, and `Target.rcs_m2`
   (`radar_forge.settings`) converts it. `swerling_rcs_m2(mean_rcs_m2, case, shape, rng=rng)` draws
   fluctuating cross-sections about a mean, Swerling cases 1 to 4; case 0 returns the mean. Cases
   1 and 2 draw an exponential, 3 and 4 a χ² of four degrees of freedom: the laws MATLAB's
   `rcssignature` uses for cases 1 and 3.
5. **The geometry** (`radar_forge.radar`). `Radar.geometry(position_enu_m, velocity_enu_mps)`
   gives a `TargetGeometry` whose `range_tx_m`, `range_rx_m`, `bistatic_range_m`,
   `bistatic_range_rate_mps` and `bistatic_angle_rad` are each of shape `(n_targets,)`;
   [page 2](02-geometry-and-propagation.md) covers it.
6. **The power and the SNR** (`radar_forge.propagation`). `received_power_w`, the link budget and
   term for term MATLAB's `radareqpow`, takes
   keywords only: `transmit_power_w`, `gain_tx_linear`, `gain_rx_linear`, `wavelength_m`, `rcs_m2`
   (step 4's target), `range_tx_m` and `range_rx_m` (step 5's) and `loss_linear=1.0`. For one site,
   pass the slant range to both. Gains enter linear: `tx.gain_tx_linear` and `rx.gain_rx_linear` are
   `db_to_power` of the dBi values (`radar_forge.units` holds the four decibel conversions). Every
   argument broadcasts: ranges of shape `(n_targets,)` give powers of that shape. It checks
   nothing: a zero range returns `inf`, which the path builder refuses
   ([page 2](02-geometry-and-propagation.md#how-it-works-step-by-step), step 5).
   `Radar.noise_power_in_band_w` is the noise in the band $B$, $k T_0 B F$; the power over it is the
   SNR before processing, a linear ratio, and `power_to_db` gives decibels.

## Try it

This loads S1, computes its link budget at the target's scan-0 range and prints its periods:

```python
from radar_forge.propagation import received_power_w
from radar_forge.scenario import load_scenario, truth_geometry
from radar_forge.units import power_to_db

scenario = load_scenario("config/scenario_001_fmcw_low_prf.toml")
radar = scenario.radar  # one Transmitter and one Receiver; no [site.rx], so monostatic
tx, rx = radar.transmitter, radar.receiver
target = scenario.targets[0]
truth = truth_geometry(scenario)[0]  # scan 0
power_w = received_power_w(
    transmit_power_w=tx.transmit_power_w,
    gain_tx_linear=tx.gain_tx_linear,
    gain_rx_linear=rx.gain_rx_linear,
    wavelength_m=radar.wavelength_m,
    rcs_m2=target.rcs_m2,
    range_tx_m=truth.range_tx_m[0],
    range_rx_m=truth.range_rx_m[0],
)
rate_period_mps = radar.rate_period_mps
print(f"monostatic      {radar.is_monostatic}, baseline {radar.baseline_m:.1f} m")
print(f"R_T, R_R        {truth.range_tx_m[0]:.1f} m, {truth.range_rx_m[0]:.1f} m")
print(f"wavelength      {radar.wavelength_m * 1e3:.4f} mm")
print(f"rcs             {target.rcs_dbsm:.1f} dBsm = {target.rcs_m2:.1f} m^2")
print(f"received power  {power_w:.4e} W")
print(f"N0              {rx.noise_density_w_per_hz:.4e} W/Hz")
print(f"noise / sample  {rx.noise_power_per_sample_w:.4e} W")
print(f"noise in band   {radar.noise_power_in_band_w:.4e} W")
print(f"SNR in band     {power_to_db(power_w / radar.noise_power_in_band_w):.2f} dB")
print(f"SNR / sample    {power_to_db(power_w / rx.noise_power_per_sample_w):.2f} dB")
print(f"range res.      {radar.range_resolution_m:.4f} m")
print(f"PRI, duty       {tx.pulse_repetition_interval_s * 1e3:.3f} ms, {tx.duty_cycle_linear:.2f}")
print(f"sweep rate      {tx.sweep_rate_hzps:.4e} Hz/s")
print(f"range period    {radar.range_period_m / 1e3:.3f} km")
print(f"rate period     {rate_period_mps:.4f} m/s, +-{rate_period_mps / 4:.4f} m/s radial")
```

```text
monostatic      True, baseline 0.0 m
R_T, R_R        17560.7 m, 17560.7 m
wavelength      30.5911 mm
rcs             10.0 dBsm = 10.0 m^2
received power  4.9590e-15 W
N0              7.9888e-21 W/Hz
noise / sample  7.9888e-15 W
noise in band   1.5978e-14 W
SNR in band     -5.08 dB
SNR / sample    -2.07 dB
range res.      74.9481 m
PRI, duty       1.000 ms, 1.00
sweep rate      2.0000e+09 Hz/s
range period    149.896 km
rate period     30.5911 m/s, +-7.6478 m/s radial
```

The two SNRs reach the same map. Against the band's noise, one chirp's range FFT, the filter
matched to it, gains $B T_c = 2000$ (33.01 dB), so one chirp holds $E/N_0 = P_r T_c / N_0$ of
about 27.9 dB, the SNR `radareqsnr` quotes. The Doppler FFT over 256 chirps adds 24.1 dB:
52.01 dB. The per-sample SNR is 3.01 dB higher (the noise paragraph above says why); the map sums
1000 × 256 samples, 54.08 dB more: 52.01 dB again.

Now the trade. This prints, for each burst of the three scenario-001 variants, the range it can
reach, its rate period, and their product as a fraction of $c\lambda$:

```python
import math

from radar_forge.constants import SPEED_OF_LIGHT_MPS
from radar_forge.scenario import load_scenario

for name in ("fmcw_low_prf", "pulsed_medium_prf", "fmcw_dual_prf"):
    radars = load_scenario(f"config/scenario_001_{name}.toml").radars
    for radar in radars:
        tx = radar.transmitter
        map_delay_s = radar.delay_period_s  # where the map's range axis wraps
        # A deramp receiver cannot see an echo later than its own chirp.
        reach_s = min(map_delay_s, tx.chirp_duration_s) if tx.waveform == "fmcw" else map_delay_s
        range_m = SPEED_OF_LIGHT_MPS * reach_s
        rate_mps = radar.rate_period_mps
        limit = SPEED_OF_LIGHT_MPS * radar.wavelength_m  # c * lambda
        print(
            f"{name:18s} {tx.prf_hz:6.0f} Hz  reach {range_m / 1e3:7.3f} km  "
            f"period {rate_mps:7.3f} m/s  product / (c lambda) {range_m * rate_mps / limit:.3f}"
        )
    if len(radars) == 2:
        prfs = [round(radar.transmitter.prf_hz) for radar in radars]
        pair_mps = radars[0].wavelength_m * math.lcm(*prfs)
        print(f"{'':18s} the pair unfolds a rate period of {pair_mps:.3f} m/s")
```

```text
fmcw_low_prf         1000 Hz  reach 149.896 km  period  30.591 m/s  product / (c lambda) 0.500
pulsed_medium_prf   25000 Hz  reach  11.992 km  period 764.777 m/s  product / (c lambda) 1.000
fmcw_dual_prf        5000 Hz  reach  59.958 km  period 152.955 m/s  product / (c lambda) 1.000
fmcw_dual_prf        6000 Hz  reach  49.965 km  period 183.546 m/s  product / (c lambda) 1.000
                   the pair unfolds a rate period of 917.732 m/s
```

Each of S3's bursts reaches $c\lambda$ and no more, although `range_period_m`
reports 119.917 km and 99.931 km: that is where the map's range axis wraps, $c f_s/\alpha$, and
with $f_s = 2B$ its far half lies beyond the chirp ([Limits](#limits)). The second PRF's gain
shows only in the pair: 917.7 m/s, ±458.9 m/s, six times the first burst's period and five
times the second's ([page 4](04-range-doppler-processing.md) combines the readings). The scenario
searches only ±400 m/s, its `max_bistatic_range_rate_mps`.

## Try it in a scenario

The scenario file is [scenario 001](../../config/scenario_001_fmcw_low_prf.toml). Run three
scans of S1; the run goes to `runs/scenario_001_fmcw_low_prf/`:

```bash
uv run python scripts/run_scenario.py config/scenario_001_fmcw_low_prf.toml --scans 3
```

Each stage prints what it measured, checks it against the TOML's `[verify]` table, and gives its
wall time. The `geometry` stage is this page's link budget:

```text
[geometry]
  received_power_dbw = -143.046
  noise_power_per_sample_dbw = -140.975
  predicted_snr_db = 52.0115
  baseline_m = 0
  bistatic_angle_min_deg = 0
  bistatic_angle_max_deg = 0
  range_period_m = 149896
  rate_period_mps = 30.5911
  truth_in_map_fraction = 0
  check truth_in_map_fraction = 0 in [0.0, 0.25]: pass
  check predicted_snr_db = 52.0115 in [52.0, 52.019999999999996]: pass
```

Now copy the TOML to `config/` under a new name, so that its `trajectory_path` still resolves, set
`prf_hz = 800.0` (from 1.0e3) and run the copy. The chirp stays 1 ms long, so the duty cycle falls
to 0.8, the sweep rate does not change, and each 1250-sample row ends in 250 samples of noise
alone, which the map leaves out ([page 3's limits](03-waveforms-and-signals.md#limits)). `rate_period_mps` falls from 30.5911
to 24.4729 m/s, while `range_period_m` stays at 149896 m: for FMCW, lowering the PRF
costs rate and buys no range. In `rd_00000.png`, halved for one site, the red truth cross (receding
at 28.08 m/s) is off the figure in both runs; the dashed crosshair, where the folded truth must
appear, moves from −2.51 to +3.61 m/s, and the axis shrinks from ±7.65 to ±6.12 m/s. `truth.csv` is
identical in both runs: only where the radar puts the target changes. Every check still passes.

To go further, see [Task 1: Where does the tracker break?](../interns/tracker-breakpoint.md),
which starts from this page's link budget and lowers `transmit_power_w` until the radar misses.

## Things that look like bugs and aren't

**S1 samples at 1 MHz, half its 2 MHz bandwidth.** It samples the beat tone, not the sweep:
[page 3](03-waveforms-and-signals.md#things-that-look-like-bugs-and-arent) says why nothing aliases.

**S1's periods, 149.9 km and 30.59 m/s, are twice what a monostatic textbook gives.** They bound
the route and its rate, not slant range and radial velocity;
[the fold rule](README.md#conventions-used-on-every-page) says how each relates to the textbook's
limits.

## Limits

- Every scenario uses the non-fluctuating Swerling 0 target. `swerling_rcs_m2` draws Swerling
  1–4 cross-sections, but nothing in the scenario chain calls it. Extended, multi-scatterer
  targets are not modelled.
- `line_of_sight_paths` calls the radar equation without a loss, so $L = 1$.
- Noise is referred to $T_0$ = 290 K through the noise figure; antenna and sky temperature are
  not modelled.
- RCS is one number per target. It does not change with aspect angle, as a real aircraft's does by
  tens of decibels, nor with the bistatic angle; forward scatter near $\beta = \pi$ is not modelled.
- Both sites are stationary and perfectly synchronised in time and phase. No direct signal along
  the baseline is derived from the geometry; `leakage_paths` adds the transmitter's leakage only
  as a level set at the receiver's sampler (scenario 005).
- The FMCW $R_{\mathrm{period}}$ ignores the chirp cap of a real FMCW radar, and so does the
  simulator: it writes a full-length beat tone for any delay, so an S3 target at 80 km of route
  appears at 80 km at full strength, and one beyond $c f_s/\alpha$ folds. MATLAB's FMCW example
  makes the sweep five to six times the longest round trip, so even the farthest echo's beat fills
  most of the chirp; S1's chirp is twice its map's longest delay, and S3's half.

## References

- M. A. Richards, *Fundamentals of Radar Signal Processing*, 2nd ed., McGraw-Hill, 2014, ch. 2
  (the radar range equation, radar cross section, Swerling models), ch. 3 (Doppler and range
  ambiguities), ch. 5 (pulse Doppler processing).
- M. I. Skolnik, *Introduction to Radar Systems*, 3rd ed., McGraw-Hill, 2001, ch. 2 (receiver
  noise and the signal-to-noise ratio, radar cross section and its fluctuations).
- A. Harrison, *Introduction to Radar Using Python and MATLAB*, Artech House, 2020, ch. 4 (the
  radar range equation).
- G. L. Charvat, *Small and Short-Range Radar Systems*, CRC Press, 2014, ch. 3.
- N. J. Willis, *Bistatic Radar*, 2nd ed., SciTech Publishing, 2005, ch. 1 (the bistatic angle),
  ch. 3 (geometry), ch. 4 (the bistatic range equation, ovals of Cassini), ch. 7 (range
  resolution).
- MathWorks, "Automotive Adaptive Cruise Control Using FMCW Technology," Radar Toolbox.
- CODATA 2018 recommended values, https://physics.nist.gov/cuu/Constants/archive2018.html.
