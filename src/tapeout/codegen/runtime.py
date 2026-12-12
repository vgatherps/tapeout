"""Lean runtime helpers imported by generated Python node & param modules."""

from __future__ import annotations

import math
from collections.abc import Hashable
from typing import Any

import numpy as np
from pydantic import BaseModel

from tapeout.ir.graph import Graph, resolve_graph
from tapeout.ir.refs import EventRef, ExternalRef
from tapeout.types.edge import Edge, ensure_same_graph
from tapeout.types.scalar import EventScalarFactory, Scalar

_I64_MIN = -(1 << 63)
_I64_MAX = (1 << 63) - 1
_U64_MAX = (1 << 64) - 1
_F32_MAX = 3.4028234663852886e38


def matches_arg(value: object, types: tuple[type[Any], ...], *, reject_bool: bool = False) -> bool:
    """Check ``isinstance(value, types)`` while optionally rejecting ``bool`` (subclass of int)."""
    if reject_bool and isinstance(value, bool):
        return False
    return isinstance(value, types)


def expect_value[E: Edge[Any]](op_name: str, value: Any, expected_cls: type[E]) -> E:
    """Validate that a CallableTarget returned an instance of ``expected_cls``."""
    if not isinstance(value, expected_cls):
        raise TypeError(
            f"{op_name}: expected {expected_cls.__name__}, got {type(value).__name__}"
        )
    return value


def expect_event[ES: Scalar[Any]](
    op_name: str, value: Any, expected_cls: EventScalarFactory[ES]
) -> ES:
    """Validate that a CallableTarget returned an event-bearing edge of ``expected_cls``."""
    cls_obj: object = expected_cls
    if not (isinstance(cls_obj, type) and isinstance(value, cls_obj)) or not isinstance(
        value, Edge
    ):
        cls_name = cls_obj.__name__ if isinstance(cls_obj, type) else repr(expected_cls)
        raise TypeError(f"{op_name}: expected event {cls_name}, got {type(value).__name__}")
    return expected_cls._make_event(as_event_ref(op_name, value), value.graph)


def as_event_ref(port_name: str, edge: Edge[Any]) -> EventRef:
    """Normalize an event or external edge's ref into an ``EventRef``."""
    ref = edge.ref
    if isinstance(ref, EventRef):
        return ref
    if isinstance(ref, ExternalRef):
        return EventRef(trigger=ref, data=ref)
    raise TypeError(
        f"event port {port_name!r} requires an event or external edge, "
        f"got untriggered {type(edge).__name__}"
    )


def validate_and_resolve_graph(
    graph: Graph | None,
    *checked_ports: tuple[str, Any, type[Edge[Any]], bool],
) -> Graph:
    """Validate every node input edge (type, eventness, same-graph, ambient graph) before mutation.

    Each entry in ``checked_ports`` is ``(port_name, value, expected_cls, require_event)``.
    """
    if graph is not None and not isinstance(graph, Graph):
        raise TypeError(f"`graph` must be a Graph or None, got {type(graph).__name__}")

    edges: list[Edge[Any]] = []
    for port_name, value, expected_cls, require_event in checked_ports:
        if not isinstance(value, expected_cls):
            raise TypeError(
                f"port {port_name!r} expected {expected_cls.__name__}, got {type(value).__name__}"
            )
        if require_event:
            as_event_ref(port_name, value)
        edges.append(value)

    if not edges:
        return resolve_graph(graph)

    inferred = ensure_same_graph(*edges)
    if graph is not None and graph is not inferred:
        raise ValueError("explicit `graph` does not match input edges' Graph")
    return inferred


def _type_err(msg: str, *, as_value_error: bool) -> Exception:
    return ValueError(msg) if as_value_error else TypeError(msg)


def validate_f64(name: str, value: Any, *, as_value_error: bool = False) -> float:
    """Strictly validate an ``f64`` parameter value (accepts int/float, rejects bool)."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise _type_err(
            f"param {name!r} expected float (f64), got {type(value).__name__}",
            as_value_error=as_value_error,
        )
    try:
        return float(value)
    except OverflowError as exc:
        raise ValueError(f"param {name!r} overflows f64") from exc


def validate_f32(name: str, value: Any, *, as_value_error: bool = False) -> float:
    """Strictly validate an ``f32`` parameter value (accepts int/float, rejects bool/overflow)."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise _type_err(
            f"param {name!r} expected float (f32), got {type(value).__name__}",
            as_value_error=as_value_error,
        )
    try:
        fval = float(value)
    except OverflowError as exc:
        raise ValueError(f"param {name!r} overflows f32") from exc
    if math.isfinite(fval) and abs(fval) > _F32_MAX:
        raise ValueError(f"param {name!r}={fval} overflows f32 range")
    return fval


def validate_i64(name: str, value: Any, *, as_value_error: bool = False) -> int:
    """Strictly validate an ``i64`` parameter value (rejects bool and out-of-range ints)."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise _type_err(
            f"param {name!r} expected int (i64), got {type(value).__name__}",
            as_value_error=as_value_error,
        )
    ival = int(value)
    if not (_I64_MIN <= ival <= _I64_MAX):
        raise ValueError(f"param {name!r}={ival} overflows i64 range")
    return ival


def validate_u64(name: str, value: Any, *, as_value_error: bool = False) -> int:
    """Strictly validate a ``u64`` parameter value (rejects bool and out-of-range ints)."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise _type_err(
            f"param {name!r} expected non-negative int (u64), got {type(value).__name__}",
            as_value_error=as_value_error,
        )
    ival = int(value)
    if not (0 <= ival <= _U64_MAX):
        raise ValueError(f"param {name!r}={ival} out of u64 range [0, 2^64-1]")
    return ival


def validate_bool(name: str, value: Any, *, as_value_error: bool = False) -> bool:
    """Strictly validate a ``bool`` parameter value."""
    if not isinstance(value, (bool, np.bool_)):
        raise _type_err(
            f"param {name!r} expected bool, got {type(value).__name__}",
            as_value_error=as_value_error,
        )
    return bool(value)


def validate_str(name: str, value: Any, *, as_value_error: bool = False) -> str:
    """Strictly validate a ``string`` parameter value."""
    if not isinstance(value, str):
        raise _type_err(
            f"param {name!r} expected str, got {type(value).__name__}",
            as_value_error=as_value_error,
        )
    return value


def validate_scalar_param(name: str, value: Any, param_type: str) -> Any:
    """Strictly validate a scalar C++ param value (bounds, range, and bool rejection)."""
    match param_type:
        case "f64":
            return validate_f64(name, value)
        case "f32":
            return validate_f32(name, value)
        case "i64":
            return validate_i64(name, value)
        case "u64":
            return validate_u64(name, value)
        case "bool":
            return validate_bool(name, value)
        case "string":
            return validate_str(name, value)
        case _:
            raise ValueError(f"unsupported scalar param type {param_type!r}")


def validate_param(name: str, value: Any, expected: str | type[Any]) -> Hashable:
    """Strictly validate a scalar or Pydantic BaseModel param and return the hashable value."""
    if isinstance(expected, str):
        validated: Hashable = validate_scalar_param(name, value, expected)
        return validated
    if not isinstance(value, expected):
        raise TypeError(
            f"param {name!r} expected {expected.__name__}, got {type(value).__name__}"
        )
    if not isinstance(value, BaseModel):
        raise TypeError(f"param struct {expected.__name__} must be a Pydantic BaseModel instance")
    return value
