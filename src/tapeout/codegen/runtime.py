"""Lean runtime helpers imported by generated Python node & param modules."""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import numpy as np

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


def validate_scalar_param(name: str, value: Any, param_type: str) -> Any:
    """Strictly validate a scalar C++ param value (bounds, range, and bool rejection)."""
    is_bool = isinstance(value, (bool, np.bool_))
    if param_type in ("f64", "f32"):
        if is_bool or not isinstance(value, (int, float, np.integer, np.floating)):
            raise TypeError(
                f"param {name!r} expected float ({param_type}), got {type(value).__name__}"
            )
        try:
            fval = float(value)
        except OverflowError as exc:
            raise ValueError(f"param {name!r} overflows {param_type}") from exc
        if param_type == "f32" and math.isfinite(fval) and abs(fval) > _F32_MAX:
            raise ValueError(f"param {name!r}={fval} overflows f32 range")
        return fval
    if param_type == "i64":
        if is_bool or not isinstance(value, (int, np.integer)):
            raise TypeError(f"param {name!r} expected int (i64), got {type(value).__name__}")
        ival = int(value)
        if not (_I64_MIN <= ival <= _I64_MAX):
            raise ValueError(f"param {name!r}={ival} overflows i64 range")
        return ival
    if param_type == "u64":
        if is_bool or not isinstance(value, (int, np.integer)):
            raise TypeError(
                f"param {name!r} expected non-negative int (u64), got {type(value).__name__}"
            )
        ival = int(value)
        if not (0 <= ival <= _U64_MAX):
            raise ValueError(f"param {name!r}={ival} out of u64 range [0, 2^64-1]")
        return ival
    if param_type == "bool":
        if not is_bool:
            raise TypeError(f"param {name!r} expected bool, got {type(value).__name__}")
        return bool(value)
    if param_type == "string":
        if not isinstance(value, str):
            raise TypeError(f"param {name!r} expected str, got {type(value).__name__}")
        return value
    raise ValueError(f"unsupported scalar param type {param_type!r}")


def encode_param(name: str, value: Any, expected: str | type[Any]) -> str:
    """Validate and canonically JSON-encode a scalar or dataclass struct parameter."""
    if isinstance(expected, str):
        validated = validate_scalar_param(name, value, expected)
        return encode_wire_json(validated)
    if not isinstance(value, expected):
        raise TypeError(
            f"param {name!r} expected {expected.__name__}, got {type(value).__name__}"
        )
    if not dataclasses.is_dataclass(value) or isinstance(value, type):
        raise TypeError(f"param struct {expected.__name__} must be a dataclass instance")
    return encode_wire_json(dataclasses.asdict(value))
