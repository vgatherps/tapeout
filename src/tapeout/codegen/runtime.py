"""Lean runtime helpers imported by generated Python node & param modules."""

from __future__ import annotations

import math
from collections.abc import Hashable, Mapping
from typing import Any

import numpy as np
from pydantic import BaseModel

from tapeout.ir.graph import Graph, resolve_graph
from tapeout.ir.nodes import TensorSpec as TensorSpec
from tapeout.ir.refs import EventRef, ExternalRef, OutputRef, data_of
from tapeout.registry import (
    F32_MAX,
    I64_MAX,
    I64_MIN,
    U64_MAX,
    NodeSpec,
    ParamBounds,
    ResolvedFamilyCall,
    StructuralValue,
    TypeSpec,
    ValueType,
    build_value_type,
    coerce_structural_scalar,
    coerce_structural_value,
    exact_int_to_f32,
    exact_int_to_f64,
    extract_node_contract,
    extract_type_contract,
    resolve_node_family,
)
from tapeout.types.edge import Edge, ensure_same_graph
from tapeout.types.scalar import Scalar, ScalarFactory
from tapeout.types.tensor import Tensor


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


def tensor_data(tensor: Tensor[Any, Any, Any]) -> TensorSpec:
    """Materialize a tensor and strip any linked trigger for ordinary tensor reads."""
    spec = tensor.materialize()
    return TensorSpec(ref=data_of(spec.ref), shape=spec.shape)


def validate_and_resolve_graph(
    graph: Graph | None,
    *checked_ports: tuple[str, Any, type[Edge[Any]], bool],
    tensor_ports: tuple[tuple[str, Any, type[Scalar[Any]]], ...] = (),
) -> Graph:
    """Validate every node input edge (type, eventness, tensor element type, same-graph)."""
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

    for port_name, value, expected_elem_cls in tensor_ports:
        if not isinstance(value, Tensor):
            raise TypeError(
                f"tensor port {port_name!r} expected Tensor[{expected_elem_cls.__name__}], "
                f"got {type(value).__name__}"
            )
        if value.element_type is not expected_elem_cls:
            raise TypeError(
                f"tensor port {port_name!r} expected Tensor[{expected_elem_cls.__name__}], "
                f"got Tensor[{value.element_type.type_name()}]"
            )
        edges.append(value)

    if not edges:
        return resolve_graph(graph)

    inferred = ensure_same_graph(*edges)
    if graph is not None and graph is not inferred:
        raise ValueError("explicit `graph` does not match input edges' Graph")
    return inferred


def output_tensor[S: Scalar[Any]](
    graph: Graph,
    node_id: int,
    port: str,
    element_type: ScalarFactory[S],
    shape: tuple[int, ...],
    *,
    element_value_type: ValueType | None = None,
) -> Tensor[S, Any, Any]:
    """Wrap a node tensor output port as a typed ``Tensor`` handle."""
    expected_family = element_type.type_name()
    known = graph.known_value_type(OutputRef(node_id=node_id, port=port))
    if element_value_type is not None:
        if element_value_type.family != expected_family:
            raise TypeError(
                f"element_value_type {element_value_type.format_display()!r} does not match "
                f"tensor element family {expected_family!r}"
            )
        if known is not None and known != element_value_type:
            raise TypeError(
                f"element_value_type {element_value_type.format_display()!r} for node "
                f"{node_id}.{port} does not match backing graph type {known.format_display()!r}"
            )
        vt = element_value_type
        if known is None:
            graph.record_output_type(node_id, port, vt)
    elif known is not None:
        if known.family != expected_family:
            raise TypeError(
                f"recorded output type {known.format_display()!r} for node {node_id}.{port} "
                f"does not match tensor element family {expected_family!r}"
            )
        vt = known
    else:
        vt = ValueType.plain(expected_family)
        graph.record_output_type(node_id, port, vt)
    return Tensor(
        element_type,
        graph,
        spec=TensorSpec(ref=OutputRef(node_id=node_id, port=port), shape=shape),
        element_value_type=vt,
    )


def _type_err(msg: str, *, as_value_error: bool) -> Exception:
    return ValueError(msg) if as_value_error else TypeError(msg)


def validate_f64(name: str, value: Any, *, as_value_error: bool = False) -> float:
    """Strictly validate an ``f64`` runtime parameter (rejects bool and lossy integers)."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise _type_err(
            f"param {name!r} expected float (f64), got {type(value).__name__}",
            as_value_error=as_value_error,
        )
    if isinstance(value, (int, np.integer)):
        return exact_int_to_f64(int(value), context=f"param {name!r}")
    return float(value)


def validate_f32(name: str, value: Any, *, as_value_error: bool = False) -> float:
    """Strictly validate an ``f32`` runtime parameter (rejects bool, overflow, and lossy ints)."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise _type_err(
            f"param {name!r} expected float (f32), got {type(value).__name__}",
            as_value_error=as_value_error,
        )
    if isinstance(value, (int, np.integer)):
        return exact_int_to_f32(int(value), context=f"param {name!r}")
    fval = float(value)
    if math.isfinite(fval) and abs(fval) > F32_MAX:
        raise ValueError(f"param {name!r}={fval} overflows f32 range")
    return fval


def validate_i64(name: str, value: Any, *, as_value_error: bool = False) -> int:
    """Strictly validate an ``i64`` runtime parameter (rejects bool and out-of-range ints)."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise _type_err(
            f"param {name!r} expected int (i64), got {type(value).__name__}",
            as_value_error=as_value_error,
        )
    ival = int(value)
    if not (I64_MIN <= ival <= I64_MAX):
        raise ValueError(f"param {name!r}={ival} overflows i64 range")
    return ival


def validate_u64(name: str, value: Any, *, as_value_error: bool = False) -> int:
    """Strictly validate a ``u64`` runtime parameter (rejects bool and out-of-range ints)."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise _type_err(
            f"param {name!r} expected non-negative int (u64), got {type(value).__name__}",
            as_value_error=as_value_error,
        )
    ival = int(value)
    if not (0 <= ival <= U64_MAX):
        raise ValueError(f"param {name!r}={ival} out of u64 range [0, 2^64-1]")
    return ival


def validate_bool(name: str, value: Any, *, as_value_error: bool = False) -> bool:
    """Strictly validate a ``bool`` runtime parameter."""
    if not isinstance(value, (bool, np.bool_)):
        raise _type_err(
            f"param {name!r} expected bool, got {type(value).__name__}",
            as_value_error=as_value_error,
        )
    return bool(value)


def validate_str(name: str, value: Any, *, as_value_error: bool = False) -> str:
    """Strictly validate a ``string`` runtime parameter."""
    if not isinstance(value, str):
        raise _type_err(
            f"param {name!r} expected str, got {type(value).__name__}",
            as_value_error=as_value_error,
        )
    return value


def validate_scalar_param(name: str, value: Any, param_type: str) -> Any:
    """Strictly validate a scalar C++ runtime param value."""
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
    """Strictly validate a scalar or Pydantic BaseModel runtime param."""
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


def _to_bounds(raw: Mapping[str, Any] | None) -> ParamBounds | None:
    return ParamBounds.model_validate(raw) if raw is not None else None


def validate_nttp_param(
    name: str,
    value: Any,
    expected: str | type[Any],
    node_spec: NodeSpec | None = None,
    *,
    bounds: dict[str, Any] | None = None,
) -> StructuralValue:
    """Validate and coerce a scalar or Pydantic struct NTTP arg into a ``StructuralValue``."""
    if isinstance(expected, str):
        return coerce_structural_scalar(
            value,
            expected,
            bounds=_to_bounds(bounds),
            context=f"NTTP parameter {name!r}",
            as_value_error=False,
        )
    if not isinstance(value, expected):
        raise TypeError(
            f"NTTP parameter {name!r} expected {expected.__name__}, got {type(value).__name__}"
        )
    if not isinstance(value, BaseModel):
        raise TypeError(
            f"NTTP struct {expected.__name__} must be a Pydantic BaseModel instance"
        )
    assert node_spec is not None
    np_spec = node_spec.nttp_param_map()[name]
    return coerce_structural_value(
        np_spec,
        value,
        context=f"NTTP parameter {name!r}",
        as_value_error=True,
    )


def load_type_spec(raw: Mapping[str, Any]) -> TypeSpec:
    """Instantiate a validated ``TypeSpec`` once for generated value types."""
    return TypeSpec.model_validate(raw)


def load_node_spec(raw: Mapping[str, Any]) -> NodeSpec:
    """Instantiate a validated ``NodeSpec`` once for generated node factories."""
    return NodeSpec.model_validate(raw)


def build_parameterized_type(spec: TypeSpec, args: Mapping[str, Any]) -> ValueType:
    """Validate and construct a concrete ``ValueType`` for a parameterized external."""
    return build_value_type(spec, args, as_value_error=False)


def _transitive_type_contracts(
    roots: list[str],
    types_by_name: Mapping[str, TypeSpec],
    extracted: Mapping[str, TypeSpec],
) -> tuple[TypeSpec, ...]:
    seen: set[str] = set()
    pending = list(roots)
    while pending:
        tname = pending.pop()
        if tname in seen:
            continue
        seen.add(tname)
        tspec = types_by_name.get(tname)
        if tspec is not None:
            for field in tspec.fields:
                if field.type not in seen:
                    pending.append(field.type)
    return tuple(extracted[n] for n in sorted(seen) if n in extracted)


def precompute_type_contracts(specs: tuple[TypeSpec, ...]) -> dict[str, tuple[TypeSpec, ...]]:
    """Precompute each type's transitive semantic contract closure once at module import."""
    by_name = {s.name: s for s in specs}
    extracted = {s.name: extract_type_contract(s) for s in specs}
    return {
        s.name: _transitive_type_contracts([s.name], by_name, extracted)
        for s in specs
    }


def precompute_node_contracts(
    node_spec: NodeSpec,
    type_contracts: Mapping[str, tuple[TypeSpec, ...]],
) -> tuple[NodeSpec, tuple[TypeSpec, ...]]:
    """Precompute a node's semantic contract and transitive port value contracts once."""
    node_contract = extract_node_contract(node_spec)
    collected: dict[str, TypeSpec] = {}
    for method in node_spec.methods:
        for port in method.ports:
            if port.is_param:
                continue
            for tc in type_contracts.get(port.type, ()):
                collected.setdefault(tc.name, tc)
    return node_contract, tuple(collected[name] for name in sorted(collected))


def record_contracts(
    graph: Graph,
    type_contracts: tuple[TypeSpec, ...],
    node_contract: NodeSpec | None = None,
) -> None:
    """Record precomputed semantic contracts on ``graph`` without per-call recomputation."""
    if node_contract is not None:
        graph.record_node_contract(node_contract)
    for tc in type_contracts:
        graph.record_type_contract(tc)


def record_type_contract(graph: Graph, type_spec: TypeSpec) -> None:
    """Record the originating ``ValueFamilyContract`` for ``type_spec`` on ``graph``."""
    graph.record_type_contract(extract_type_contract(type_spec))


def record_node_contracts(
    graph: Graph,
    node_spec: NodeSpec,
    types_by_name: Mapping[str, TypeSpec],
) -> None:
    """Record ``node_spec``'s contract and all referenced value-family contracts on ``graph``."""
    type_contracts = precompute_type_contracts(tuple(types_by_name.values()))
    node_contract, node_type_contracts = precompute_node_contracts(node_spec, type_contracts)
    record_contracts(graph, node_type_contracts, node_contract)


def resolve_family_call(
    node_spec: NodeSpec,
    types_by_name: Mapping[str, TypeSpec],
    explicit_nttp: Mapping[str, Any],
    input_types: Mapping[str, ValueType],
    input_shapes: Mapping[str, tuple[int, ...] | None],
) -> ResolvedFamilyCall:
    """Run the unified template family resolver from generated node factories."""
    return resolve_node_family(
        node_spec,
        explicit_nttp,
        input_types,
        input_shapes,
        types_by_name,
    )
