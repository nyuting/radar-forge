r"""Folding a value into one period: private, the guarded half-open fold several modules share.

In ``docs/user-guide/02-geometry-and-propagation.md``'s step "The route", :func:`fold` wraps
the azimuth of :func:`radar_forge.coordinates.enu_to_range_azimuth_elevation_rad` into
:math:`[0, 2\pi)`.

:func:`radar_forge.dsp.fold_into_period` is the public form, which checks the period. This one
lives here, not in ``dsp``, so that ``tracking/`` need not import the signal-processing chain
(``spec/tracker-001.md`` §2). Other wraps still use an unguarded ``np.mod`` or ``%``; some carry
a comment starting "Unguarded" that says what the open edge costs there.

References
----------
.. [1] M. A. Richards, *Fundamentals of Radar Signal Processing*, 2nd ed., McGraw-Hill, 2014.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = ["fold"]


def fold(value: ArrayLike, period: ArrayLike, *, lower: ArrayLike) -> NDArray[np.float64]:
    """Return ``value`` folded into ``[lower, lower + period)`` (Richards [1]_ §5.5.4).

    The period is not checked. ``lower = -period / 2`` gives the short way round, ``lower = 0``
    a compass azimuth.
    """
    value_arr = np.asarray(value, dtype=np.float64)
    lower_arr = np.asarray(lower, dtype=np.float64)
    upper_arr = lower_arr + np.asarray(period, dtype=np.float64)
    wrapped = np.mod(value_arr - lower_arr, period) + lower_arr
    # np.mod of a tiny negative offset rounds up to the divisor itself, which would
    # land on the open top edge; that point is the bottom of the next fold.
    result: NDArray[np.float64] = np.where(wrapped >= upper_arr, lower_arr, wrapped)
    return result
