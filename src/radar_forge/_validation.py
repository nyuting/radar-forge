"""Argument checks several modules share: an integer, a count, a real number in a range, a type.

Private. Each check names the argument its caller was passed and the range it accepts, and
raises ``ValueError`` for a bad value, ``TypeError`` for a bad type (the readability
plugin's ``python.md``, "Errors").
"""

from __future__ import annotations

import math
import operator
from types import UnionType

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = ["count", "generator", "instance", "integer", "real", "reals"]


def integer(name: str, value: object, accepted: str) -> int:
    """Return ``value`` as an ``int``: a Python or NumPy integer, or a 0-d integer array.

    ``16.0``, ``2.5``, NaN, infinity, a string or a bool raise ``TypeError``; ``accepted`` says
    in the message which integers the caller takes (a fold factor: any).
    """
    msg = f"{name} must be an integer, {accepted}; got {value!r}."
    if isinstance(value, bool | np.bool_):
        raise TypeError(msg)
    try:
        return operator.index(value)  # type: ignore[arg-type]  # the TypeError is the check
    except TypeError as error:
        raise TypeError(msg) from error


def count(name: str, value: object, *, minimum: int = 1) -> int:
    """Return ``value`` as an ``int``, as :func:`integer` does, of at least ``minimum``."""
    whole = integer(name, value, f"{minimum} <= {name}")
    if whole < minimum:
        msg = f"{name} must be an integer, {minimum} <= {name}; got {value!r}."
        raise ValueError(msg)
    return whole


def real(
    name: str,
    value: object,
    *,
    lower: float = -math.inf,
    upper: float = math.inf,
    lower_closed: bool = False,
) -> float:
    """Return ``value`` as a ``float`` if it is one real number with ``lower < value < upper``.

    ``lower_closed`` accepts ``lower`` itself. An array, a string or ``None`` raises ``TypeError``.
    """
    accepted = _accepted_range(name, lower, upper, lower_closed=lower_closed)
    is_array = isinstance(value, list | tuple) or (isinstance(value, np.ndarray) and value.ndim)
    if isinstance(value, bool | np.bool_ | str | bytes) or is_array:
        msg = f"{name} must be one real number, {accepted}; got {value!r}."
        raise TypeError(msg)
    try:
        number = float(value)  # type: ignore[arg-type]  # the TypeError is the check
    except (TypeError, ValueError) as error:
        msg = f"{name} must be one real number, {accepted}; got {value!r}."
        raise TypeError(msg) from error
    if not (_above(number, lower, lower_closed=lower_closed) and number < upper):
        msg = f"{name} must be in {accepted}; got {value!r}."
        raise ValueError(msg)
    return number


def reals(
    name: str,
    values: ArrayLike,
    *,
    lower: float = -math.inf,
    upper: float = math.inf,
    lower_closed: bool = False,
    nan_allowed: bool = False,
) -> NDArray[np.float64]:
    """Return ``values`` as a float array if every entry has ``lower < entry < upper``.

    ``nan_allowed`` lets NaN through, for a reading where NaN marks an absent one.
    """
    accepted = _accepted_range(name, lower, upper, lower_closed=lower_closed)
    msg = f"{name} must be real numbers, {accepted}; got {values!r}."
    if np.asarray(values).dtype.kind in "USO":  # text, or entries numpy cannot make one array of
        raise TypeError(msg)
    try:
        values_arr = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise TypeError(msg) from error
    inside = _above(values_arr, lower, lower_closed=lower_closed) & (values_arr < upper)
    if nan_allowed:
        inside |= np.isnan(values_arr)
    if not np.all(inside):
        msg = f"every entry of {name} must be in {accepted}; got {values_arr[~inside][0].item()!r}."
        raise ValueError(msg)
    return values_arr


def generator(name: str, rng: object) -> np.random.Generator:
    """Return ``rng`` if it is a ``numpy.random.Generator``; a seed or ``None`` is a TypeError."""
    if not isinstance(rng, np.random.Generator):
        msg = f"{name} must be a numpy.random.Generator, np.random.default_rng(seed); got {rng!r}."
        raise TypeError(msg)
    return rng


def instance(name: str, value: object, kind: type | UnionType, expected: str) -> None:
    """Raise ``TypeError`` naming ``name`` unless ``value`` is a ``kind``, ``expected`` in words."""
    if not isinstance(value, kind):
        msg = f"{name} must be {expected}; got {value!r}."
        raise TypeError(msg)


def _accepted_range(name: str, lower: float, upper: float, *, lower_closed: bool) -> str:
    """Return the range as the guard reads it, ``0 < bandwidth_hz < inf``."""
    return f"{lower:g} {'<=' if lower_closed else '<'} {name} < {upper:g}"


def _above(values: ArrayLike, lower: float, *, lower_closed: bool) -> NDArray[np.bool_]:
    """Return whether each value passes the lower end of the range; NaN never does."""
    values_arr = np.asarray(values, dtype=np.float64)
    result: NDArray[np.bool_] = values_arr >= lower if lower_closed else values_arr > lower
    return result
