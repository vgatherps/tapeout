"""Parameter validation helpers, strict Boost boundary checks, and wire float encoding."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np


def _is_bool(value: Any) -> bool:
    return isinstance(value, (bool, np.bool_))


def _contains_bool_in_nested(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return True
    if isinstance(value, (list, tuple)):
        return any(_contains_bool_in_nested(item) for item in value)
    return False


def float_to_wire(value: float | int | np.floating[Any] | np.integer[Any]) -> float | str:
    """Encode finite floats as JSON numbers and NaN/Inf as explicit wire strings.

    Rejects both Python ``bool``, ``np.bool_``, and non-numeric values.
    """
    if _is_bool(value) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise TypeError(f"wire float must be numeric (not bool), got {type(value).__name__}")
    f = float(value)
    if math.isnan(f):
        return "NaN"
    if math.isinf(f):
        return "Infinity" if f > 0 else "-Infinity"
    return f


def wire_to_float(value: float | int | str) -> float:
    """Decode a wire float representation back into a Python float."""
    if _is_bool(value):
        raise TypeError("bool is not a valid wire float")
    if isinstance(value, str):
        if value == "NaN":
            return float("nan")
        if value == "Infinity":
            return float("inf")
        if value == "-Infinity":
            return float("-inf")
        raise ValueError(f"invalid wire float string: {value!r}")
    if not isinstance(value, (int, float, np.integer, np.floating)):
        raise TypeError(f"invalid wire float type: {type(value).__name__}")
    return float(value)


def check_bounds(
    value: float | int | np.floating[Any] | np.integer[Any],
    *,
    name: str,
    min_inc: float | int | None = None,
    min_exc: float | int | None = None,
    max_inc: float | int | None = None,
    max_exc: float | int | None = None,
    allow_nan: bool = False,
) -> None:
    """Validate strict numeric boundary constraints (matching Boost-reflected C++ bounds)."""
    if _is_bool(value) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise TypeError(
            f"parameter {name!r} must be numeric (not bool), got {type(value).__name__}"
        )
    num = float(value) if isinstance(value, (float, np.floating)) else int(value)
    if isinstance(num, float) and math.isnan(num):
        if not allow_nan:
            raise ValueError(f"parameter {name!r} must not be NaN")
        return
    if min_inc is not None and num < min_inc:
        raise ValueError(f"parameter {name!r}={num} violates >= {min_inc}")
    if min_exc is not None and num <= min_exc:
        raise ValueError(f"parameter {name!r}={num} violates > {min_exc}")
    if max_inc is not None and num > max_inc:
        raise ValueError(f"parameter {name!r}={num} violates <= {max_inc}")
    if max_exc is not None and num >= max_exc:
        raise ValueError(f"parameter {name!r}={num} violates < {max_exc}")


def check_non_empty(value: Sequence[Any] | np.ndarray[Any, Any], *, name: str) -> None:
    """Ensure a sequence or array parameter is non-empty."""
    if len(value) == 0:
        raise ValueError(f"parameter {name!r} must be non-empty")


def validate_nested_lengths(value: Any, expected_shape: tuple[int, ...], *, name: str) -> None:
    """Validate that a nested Python sequence strictly matches expected_shape."""
    if not expected_shape:
        return
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(
            f"parameter {name!r} expected sequence of length {expected_shape[0]}, "
            f"got {type(value).__name__}"
        )
    if len(value) != expected_shape[0]:
        raise ValueError(
            f"parameter {name!r} expected length {expected_shape[0]}, got {len(value)}"
        )
    if len(expected_shape) > 1:
        for idx, item in enumerate(value):
            validate_nested_lengths(item, expected_shape[1:], name=f"{name}[{idx}]")


def coerce_tensor_param(
    value: Any,
    *,
    dtype: np.dtype[Any],
    ndim: int | None = None,
    shape: tuple[int, ...] | None = None,
    name: str,
) -> np.ndarray[Any, Any]:
    """Coerce numeric array-like parameter into a Fortran-order NumPy array of exact ``dtype``.

    Rejects bools (even mixed like ``[1, True]``), string/bytes/object arrays, silent float->int
    truncation, and mismatched ndim/shape (no silent C-order reshape).
    """
    if np.issubdtype(dtype, np.number) and _contains_bool_in_nested(value):
        raise TypeError(f"tensor parameter {name!r} must not contain bool elements")
    raw = np.asarray(value)
    is_non_numeric_raw = (
        raw.dtype == np.bool_
        or np.issubdtype(raw.dtype, np.str_)
        or np.issubdtype(raw.dtype, np.bytes_)
        or raw.dtype == object
    )
    if is_non_numeric_raw and np.issubdtype(dtype, np.number):
        raise TypeError(
            f"tensor parameter {name!r} must be numeric for dtype {dtype}, got {raw.dtype}"
        )
    if np.issubdtype(dtype, np.integer) and np.issubdtype(raw.dtype, np.floating):
        raise TypeError(
            f"tensor parameter {name!r} refuses silent float->int truncation "
            f"({raw.dtype} -> {dtype})"
        )
    if dtype == np.bool_ and raw.dtype != np.bool_:
        raise TypeError(
            f"tensor parameter {name!r} requires bool dtype, got {raw.dtype}"
        )
    arr = np.asfortranarray(raw, dtype=dtype)
    if arr.ndim == 0:
        raise ValueError(f"tensor parameter {name!r} must have ndim >= 1, got scalar")
    if ndim is not None and arr.ndim != ndim:
        raise ValueError(f"tensor parameter {name!r} expected ndim={ndim}, got {arr.ndim}")
    if shape is not None and arr.shape != shape:
        raise ValueError(f"tensor parameter {name!r} expected shape={shape}, got {arr.shape}")
    if any(d < 1 for d in arr.shape):
        raise ValueError(f"tensor parameter {name!r} cannot have 0-sized dims: {arr.shape}")
    return arr
