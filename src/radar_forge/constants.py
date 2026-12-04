"""Physical constants — the single source of truth for the whole library.

Its page is ``docs/user-guide/01-radar-and-link-budget.md``, whose link budget takes
:math:`c`, :math:`k` and :math:`T_0` from here.

Every physical constant used anywhere in ``radar_forge`` is defined here, once,
and imported from here. Nothing else defines one, and nothing hardcodes a
literal for one.

Why this is a rule
------------------
A second definition of the speed of light is not a style problem, it is a
correctness problem: two modules silently disagreeing in the ninth digit
produces range errors that look like a calibration issue and take days to find.
Two mechanisms keep that from happening:

1. Every constant is annotated :data:`typing.Final`, so ``mypy`` rejects any
   reassignment — including ``radar_forge.constants.SPEED_OF_LIGHT_MPS = 3e8``
   from another module.
2. ``readability/check_code.py`` (run by the pre-commit and pre-push hooks)
   rejects any *other* file that assigns one of these names, and rejects the
   literal values appearing anywhere outside this module.

Names follow the unit-suffix convention in ``readability/code.md``.

References
----------
.. [1] CODATA 2018 recommended values,
       https://physics.nist.gov/cuu/Constants/archive2018.html
.. [2] M. I. Skolnik, *Introduction to Radar Systems*, 3rd ed., McGraw-Hill,
       2001, ch. 2 (the reference noise temperature :math:`T_0`) and ch. 8
       (atmospheric refraction: standard propagation).
.. [3] National Imagery and Mapping Agency, *Department of Defense World
       Geodetic System 1984*, NIMA TR8350.2, 3rd ed., Amendment 1, 2000, §3.2
       and Table 3.1 (defining parameters), Table 3.3 (derived constants).
"""

from __future__ import annotations

from typing import Final

__all__ = [
    "BOLTZMANN_JPK",
    "EARTH_RADIUS_M",
    "FOUR_THIRDS_EARTH_RADIUS_M",
    "SPEED_OF_LIGHT_MPS",
    "STANDARD_NOISE_TEMPERATURE_K",
    "WGS84_FLATTENING",
    "WGS84_SEMI_MAJOR_AXIS_M",
]

# --------------------------------------------------------------------------- #
# Exact, by SI definition
# --------------------------------------------------------------------------- #

SPEED_OF_LIGHT_MPS: Final[float] = 299_792_458.0
"""Speed of light in vacuum, m/s [1]_. Exact by the 2019 SI definition of the metre.

Use this, never 3e8. The 0.07% error in 3e8 is 70 cm of range error at 1 km —
larger than the range resolution of a 1 GHz-bandwidth automotive radar.
"""

BOLTZMANN_JPK: Final[float] = 1.380_649e-23
"""Boltzmann constant, J/K [1]_. Exact by the 2019 SI definition of the kelvin.

Thermal noise power in a bandwidth B is ``BOLTZMANN_JPK * T * B`` watts.
"""

# --------------------------------------------------------------------------- #
# Radar conventions
# --------------------------------------------------------------------------- #

STANDARD_NOISE_TEMPERATURE_K: Final[float] = 290.0
"""Reference noise temperature :math:`T_0`, K (Skolnik [2]_, ch. 2).

The conventional reference temperature against which noise figure is
defined. It is a
convention, not a measurement: do not substitute the actual ambient
temperature unless you are computing system noise temperature rather than
noise figure.
"""

EARTH_RADIUS_M: Final[float] = 6_371_008.771_4
"""Mean Earth radius, m (IUGG mean radius :math:`R_1`; [3]_, Table 3.3)."""

FOUR_THIRDS_EARTH_RADIUS_M: Final[float] = 4.0 / 3.0 * EARTH_RADIUS_M
"""Effective Earth radius for radar horizon calculations, m.

The standard 4/3 approximation models atmospheric refraction bending rays
towards the Earth, so the radar horizon sits further out than the geometric
one [2]_. Valid for a standard atmosphere only; it does not model ducting.
"""


# --------------------------------------------------------------------------- #
# Earth shape — WGS-84 reference ellipsoid
# --------------------------------------------------------------------------- #

WGS84_SEMI_MAJOR_AXIS_M: Final[float] = 6_378_137.0
"""WGS-84 ellipsoid semi-major axis :math:`a`, m. Defining constant of [3]_.

This is the *equatorial* radius of the reference ellipsoid, not a mean radius.
It is 7.1 km larger than :data:`EARTH_RADIUS_M`, and the two are not
interchangeable: use this one to convert geodetic latitude and longitude to
Cartesian coordinates, and :data:`EARTH_RADIUS_M` only where a spherical Earth
is good enough (radar horizon, great-circle rules of thumb).
"""

WGS84_FLATTENING: Final[float] = 1.0 / 298.257_223_563
"""WGS-84 ellipsoid flattening :math:`f = (a - b) / a`, dimensionless.

Defining constant of [3]_, given there as the inverse flattening
:math:`1/f = 298.257223563`. The polar radius is about 21 km shorter than the
equatorial radius, so the Earth is about 43 km shorter pole-to-pole than it is
wide; ignoring that puts a position error of up to ~20 km into a
geodetic-to-Cartesian conversion.

The first eccentricity squared follows as :math:`e^2 = f(2 - f)`; derive it
where it is needed rather than retyping a second constant here.
"""
