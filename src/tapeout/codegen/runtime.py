"""Lean runtime helpers imported by generated Python node & param modules."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from pydantic import BaseModel

from tapeout.ir.graph import Graph, resolve_graph
from tapeout.ir.refs import EventRef, ExternalRef
from tapeout.ir.serialize import encode_wire_json
from tapeout.types.edge import Edge, ensure_same_graph

_I64_MIN = -(1 << 63)
_I64_MAX = (1 << 63) - 1
_U64_MAX = (1 << 64) - 1
_F32_MAX = 3.4028234663852886e38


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


def encode_param(name: str, value: Any, expected: str | type[Any]) -> str:
    """Validate and canonically JSON-encode a scalar or Pydantic BaseModel struct parameter."""
    if isinstance(expected, str):
        validated = validate_scalar_param(name, value, expected)
        return encode_wire_json(validated)
    if not isinstance(value, expected):
        raise TypeError(
            f"param {name!r} expected {expected.__name__}, got {type(value).__name__}"
        )
    if not isinstance(value, BaseModel):
        raise TypeError(f"param struct {expected.__name__} must be a Pydantic BaseModel instance")
    return encode_wire_json(value.model_dump(mode="python"))
