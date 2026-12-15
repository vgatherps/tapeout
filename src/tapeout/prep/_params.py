"""Schema-directed validation of live typed and wire-decoded NodeCall parameters."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
from pydantic import BaseModel

from tapeout.prep.errors import GraphValidationError
from tapeout.prep.snapshot import DecodedParamStruct
from tapeout.registry import (
    F32_MAX,
    I64_MAX,
    I64_MIN,
    U64_MAX,
    ParamBounds,
    ParamFieldSpec,
    ParamsSpec,
)

_WIRE_FLOAT_TOKENS: frozenset[str] = frozenset({"NaN", "Infinity", "-Infinity"})

_NUMERIC_BOUND_CHECKS: tuple[
    tuple[str, Callable[[int | float, int | float], bool]],
    ...,
] = (
    ("min_inc", lambda v, b: v < b),
    ("min_exc", lambda v, b: v <= b),
    ("max_inc", lambda v, b: v > b),
    ("max_exc", lambda v, b: v >= b),
)


def _check_bounds(
    value: object,
    *,
    numeric_value: int | float | None,
    bounds: ParamBounds | None,
    context: str,
    node_id: int,
) -> None:
    if bounds is None:
        return
    for attr_name, fails in _NUMERIC_BOUND_CHECKS:
        bound = getattr(bounds, attr_name)
        if bound is None:
            continue
        if numeric_value is None or math.isnan(numeric_value) or fails(numeric_value, bound):
            raise GraphValidationError(
                f"{context} value {value!r} violates {attr_name}={bound!r}",
                node_id=node_id,
            )
    if bounds.non_empty and isinstance(value, str) and len(value) == 0:
        raise GraphValidationError(f"{context} violates non_empty=True", node_id=node_id)
    if bounds.allowed_values is not None and not any(
        isinstance(value, bool) == isinstance(cand, bool) and value == cand
        for cand in bounds.allowed_values
    ):
        raise GraphValidationError(
            f"{context} value {value!r} is not in allowed_values {bounds.allowed_values!r}",
            node_id=node_id,
        )


def _extract_struct_mapping(value: object) -> Mapping[str, Any] | None:
    """Return a field-name -> value mapping for any supported live or wire struct value."""
    if isinstance(value, DecodedParamStruct):
        return value.as_dict()
    if isinstance(value, BaseModel):
        return value.model_dump(mode="python")
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: getattr(value, f.name) for f in dataclasses.fields(value)}
    if isinstance(value, Mapping):
        return value
    return None


# ===== Per-Type Parameter Validators =====


def _validate_float_value(
    value: object, *, type_name: str, bounds: ParamBounds | None, context: str, node_id: int
) -> None:
    num: int | float
    if isinstance(value, str) and value in _WIRE_FLOAT_TOKENS:
        num = float(value)
    elif not isinstance(value, (bool, np.bool_)) and isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        try:
            fval = float(value)
        except OverflowError as exc:
            raise GraphValidationError(
                f"{context} numeric value overflows {type_name}",
                node_id=node_id,
            ) from exc
        if type_name == "f32" and math.isfinite(fval) and abs(fval) > F32_MAX:
            raise GraphValidationError(
                f"{context} value {value!r} overflows f32 range (max {F32_MAX})",
                node_id=node_id,
            )
        num = int(value) if isinstance(value, (int, np.integer)) else fval
    else:
        raise GraphValidationError(
            f"{context} expects {type_name} (number or 'NaN'/'Infinity'/'-Infinity'), "
            f"got {value!r} ({type(value).__name__})",
            node_id=node_id,
        )
    _check_bounds(value, numeric_value=num, bounds=bounds, context=context, node_id=node_id)


def _validate_int_value(
    value: object, *, type_name: str, bounds: ParamBounds | None, context: str, node_id: int
) -> None:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise GraphValidationError(
            f"{context} expects {type_name} integer, got {value!r} ({type(value).__name__})",
            node_id=node_id,
        )
    ival = int(value)
    lo, hi = (I64_MIN, I64_MAX) if type_name == "i64" else (0, U64_MAX)
    if not (lo <= ival <= hi):
        rendered = f"<{ival.bit_length()}-bit int>" if ival.bit_length() > 1024 else str(ival)
        raise GraphValidationError(
            f"{context} value {rendered} out of {type_name} range [{lo}, {hi}]",
            node_id=node_id,
        )
    _check_bounds(ival, numeric_value=ival, bounds=bounds, context=context, node_id=node_id)


def _validate_struct_value(
    value: object,
    *,
    fields: tuple[ParamFieldSpec, ...],
    context: str,
    node_id: int,
) -> None:
    mapping = _extract_struct_mapping(value)
    if mapping is None:
        raise GraphValidationError(
            f"{context} expects struct parameter, got {value!r} ({type(value).__name__})",
            node_id=node_id,
        )
    fields_by_name = {f.name: f for f in fields}
    for key in mapping:
        if key not in fields_by_name:
            raise GraphValidationError(
                f"{context} has unexpected struct field {key!r}",
                node_id=node_id,
            )
    for field_spec in fields:
        if field_spec.name not in mapping:
            raise GraphValidationError(
                f"{context} is missing required struct field {field_spec.name!r}",
                node_id=node_id,
            )
        _validate_value(
            mapping[field_spec.name],
            type_name=field_spec.type,
            fields=(),
            bounds=field_spec.bounds,
            context=f"{context}.{field_spec.name}",
            node_id=node_id,
        )


def _validate_value(
    value: object,
    *,
    type_name: str,
    fields: tuple[ParamFieldSpec, ...],
    bounds: ParamBounds | None,
    context: str,
    node_id: int,
) -> None:
    if type_name in ("f64", "f32"):
        _validate_float_value(
            value, type_name=type_name, bounds=bounds, context=context, node_id=node_id
        )
    elif type_name in ("i64", "u64"):
        _validate_int_value(
            value, type_name=type_name, bounds=bounds, context=context, node_id=node_id
        )
    elif type_name == "bool":
        if not isinstance(value, (bool, np.bool_)):
            raise GraphValidationError(
                f"{context} expects bool, got {value!r} ({type(value).__name__})",
                node_id=node_id,
            )
        _check_bounds(
            bool(value), numeric_value=None, bounds=bounds, context=context, node_id=node_id
        )
    elif type_name == "string":
        if not isinstance(value, str):
            raise GraphValidationError(
                f"{context} expects string, got {value!r} ({type(value).__name__})",
                node_id=node_id,
            )
        _check_bounds(value, numeric_value=None, bounds=bounds, context=context, node_id=node_id)
    elif type_name == "struct":
        _validate_struct_value(value, fields=fields, context=context, node_id=node_id)
    else:
        raise GraphValidationError(
            f"{context} has unsupported parameter schema type {type_name!r}",
            node_id=node_id,
        )


def validate_node_params(
    definition: str,
    params: object | None,
    schema: ParamsSpec | None,
    *,
    node_id: int,
) -> None:
    """Validate a ``NodeCall.params`` payload against the registry's ``ParamsSpec``."""
    if schema is None:
        if params is not None:
            raise GraphValidationError(
                f"node {definition!r} does not accept params",
                node_id=node_id,
            )
        return
    if params is None:
        raise GraphValidationError(
            f"node {definition!r} requires params",
            node_id=node_id,
        )
    _validate_value(
        params,
        type_name=schema.type,
        fields=schema.fields,
        bounds=schema.bounds,
        context=f"params on {definition!r}",
        node_id=node_id,
    )
