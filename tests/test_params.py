"""Tests for parameter validation, Boost bounds, float wire encoding, and tensor coercion."""

from __future__ import annotations

import math

import numpy as np
import pytest

from tapeout.types.params import (
    check_bounds,
    check_non_empty,
    coerce_tensor_param,
    float_to_wire,
    validate_nested_lengths,
    wire_to_float,
)


def test_float_wire_roundtrip_and_strict_type_rejection() -> None:
    assert float_to_wire(1.5) == 1.5
    assert float_to_wire(float("nan")) == "NaN"
    assert float_to_wire(float("inf")) == "Infinity"
    assert float_to_wire(float("-inf")) == "-Infinity"

    assert math.isnan(wire_to_float("NaN"))
    assert wire_to_float("Infinity") == float("inf")
    assert wire_to_float("-Infinity") == float("-inf")
    assert wire_to_float(3.25) == 3.25

    with pytest.raises(TypeError, match="numeric"):
        float_to_wire(True)
    with pytest.raises(TypeError, match="numeric"):
        float_to_wire(np.bool_(False))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="numeric"):
        float_to_wire("1.5")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="bool"):
        wire_to_float(True)
    with pytest.raises(ValueError, match="invalid wire float"):
        wire_to_float("not-a-float")


def test_check_bounds_rejects_bool_and_strings() -> None:
    check_bounds(5, name="n", min_inc=1, max_inc=10)
    check_bounds(0.5, name="alpha", min_exc=0.0, max_exc=1.0)
    check_bounds(float("nan"), name="x", allow_nan=True)

    with pytest.raises(TypeError, match="numeric"):
        check_bounds(True, name="n", min_inc=0)
    with pytest.raises(TypeError, match="numeric"):
        check_bounds(np.bool_(True), name="n", min_inc=0)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="numeric"):
        check_bounds("5", name="n", min_inc=0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="NaN"):
        check_bounds(float("nan"), name="x")
    with pytest.raises(ValueError, match="> 0.0"):
        check_bounds(0.0, name="alpha", min_exc=0.0)
    with pytest.raises(ValueError, match="< 1.0"):
        check_bounds(1.0, name="alpha", max_exc=1.0)


def test_coerce_tensor_param_fortran_and_strict_guards() -> None:
    arr = coerce_tensor_param([[1, 2], [3, 4]], dtype=np.dtype(np.float64), shape=(2, 2), name="w")
    assert arr.flags.f_contiguous
    assert arr.dtype == np.float64
    assert arr.shape == (2, 2)

    # Reject string, bool, mixed [1, True], float->int truncation, and string->bool
    with pytest.raises(TypeError, match="must be numeric"):
        coerce_tensor_param(["1.0", "2.0"], dtype=np.dtype(np.float64), name="w")
    with pytest.raises(TypeError, match="bool"):
        coerce_tensor_param([True, False], dtype=np.dtype(np.float64), name="w")
    with pytest.raises(TypeError, match="bool"):
        coerce_tensor_param([1, True], dtype=np.dtype(np.int64), name="w")
    with pytest.raises(TypeError, match="float->int"):
        coerce_tensor_param([1.5, 2.5], dtype=np.dtype(np.int64), name="w")
    with pytest.raises(TypeError, match="requires bool"):
        coerce_tensor_param(["false"], dtype=np.dtype(np.bool_), name="mask")

    # Reject silent reshape from 1D to 2D
    with pytest.raises(ValueError, match="expected shape"):
        coerce_tensor_param(
            [1.0, 2.0, 3.0, 4.0], dtype=np.dtype(np.float64), shape=(2, 2), name="w"
        )

    check_non_empty([1], name="xs")
    with pytest.raises(ValueError, match="non-empty"):
        check_non_empty([], name="xs")

    validate_nested_lengths([[1, 2], [3, 4]], (2, 2), name="grid")
    with pytest.raises(ValueError, match="expected length"):
        validate_nested_lengths([[1, 2], [3]], (2, 2), name="grid")
