"""Clean tensor index normalization, output shape computation, and contiguity checks."""

from __future__ import annotations

from typing import Any

import numpy as np

from tapeout.ir.nodes import DimIndex, DimRange, DimSpec


def _check_int_index(val: Any) -> int:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise TypeError(f"tensor index must be int (not bool), got {type(val).__name__}")
    return int(val)


def normalize_indices(index: Any, shape: tuple[int, ...]) -> tuple[DimSpec, ...]:
    """Normalize Python ``__getitem__`` indices against ``shape`` into ``DimSpec``s.

    Cleanly rejects empty tuple ``()``, ``bool``, ``np.bool_``, ``None``, ``Ellipsis``,
    ``list``, negative/zero steps, and out-of-bounds or empty slices.
    """
    if index is None or index is Ellipsis:
        raise TypeError(f"unsupported tensor index {index!r}: use explicit ints or slices")
    if isinstance(index, list):
        raise TypeError("fancy list indexing is not supported; use int or slice")

    if isinstance(index, tuple):
        if len(index) == 0:
            raise IndexError("empty tuple () is not a valid tensor index")
        raw = index
    else:
        raw = (index,)

    if len(raw) > len(shape):
        raise IndexError(f"too many indices ({len(raw)}) for tensor of shape {shape}")

    dims: list[DimSpec] = []
    for axis, dim_size in enumerate(shape):
        if axis >= len(raw):
            dims.append(DimRange(0, dim_size, 1))
            continue

        item = raw[axis]
        if item is None or item is Ellipsis or isinstance(item, list):
            raise TypeError(f"unsupported index {item!r} at axis {axis}")

        if isinstance(item, slice):
            if item.step is not None:
                step = _check_int_index(item.step)
                if step <= 0:
                    raise ValueError(f"slice step must be positive at axis {axis}, got {step}")
            else:
                step = 1
            start_i = _check_int_index(item.start) if item.start is not None else None
            stop_i = _check_int_index(item.stop) if item.stop is not None else None
            start, stop, step = slice(start_i, stop_i, step).indices(dim_size)
            dr = DimRange(start=start, stop=stop, step=step)
            if dr.length == 0:
                raise ValueError(
                    f"empty slice {item!r} at axis {axis} for shape {shape} is disallowed"
                )
            dims.append(dr)
        else:
            idx = _check_int_index(item)
            if idx < 0:
                idx += dim_size
            if not (0 <= idx < dim_size):
                raise IndexError(f"index {item} out of bounds for axis {axis} with size {dim_size}")
            dims.append(DimIndex(idx))

    return tuple(dims)


def compute_output_shape(dims: tuple[DimSpec, ...]) -> tuple[int, ...]:
    """Return output shape after applying ``dims`` (empty tuple means 0D scalar)."""
    return tuple(d.length for d in dims if isinstance(d, DimRange))


def is_contiguous_col_major(input_shape: tuple[int, ...], dims: tuple[DimSpec, ...]) -> bool:
    """Return True iff slicing ``input_shape`` by ``dims`` forms a contiguous column-major block."""
    out_shape = compute_output_shape(dims)
    if len(out_shape) == 0:
        return True

    if len(input_shape) == 1:
        d0 = dims[0]
        return isinstance(d0, DimRange) and d0.step == 1

    if len(input_shape) == 2:
        d0, d1 = dims[0], dims[1]
        if isinstance(d0, DimRange) and isinstance(d1, DimIndex):
            return d0.step == 1
        if isinstance(d0, DimIndex) and isinstance(d1, DimRange):
            return d1.step == 1 and input_shape[0] == 1
        if isinstance(d0, DimRange) and isinstance(d1, DimRange):
            if d0.step != 1 or d1.step != 1:
                return False
            if d1.length == 1:
                return True
            return d0.start == 0 and d0.stop == input_shape[0]

    return False
