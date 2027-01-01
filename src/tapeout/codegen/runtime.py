"""Lean runtime helpers imported by generated Python node & param modules."""

from __future__ import annotations

import math
from collections.abc import Callable, Hashable, Mapping
from collections.abc import Sequence as Sequence
from types import MappingProxyType
from typing import Annotated as Annotated
from typing import Any, Protocol, cast

import numpy as np
from pydantic import AfterValidator, BaseModel, BeforeValidator, TypeAdapter, ValidationInfo

from tapeout.ir.graph import Graph, resolve_graph
from tapeout.ir.nodes import EventTensorSpec as EventTensorSpec
from tapeout.ir.nodes import NodeCall, PerElement
from tapeout.ir.nodes import TensorSpec as TensorSpec
from tapeout.ir.refs import OutputRef
from tapeout.registry import (
    F32_MAX,
    I64_MAX,
    I64_MIN,
    U64_MAX,
    NodeSpec,
    ResolvedFamilyCall,
    StructuralScalar,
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
from tapeout.registry.contracts import (
    _first_difference,
    _semantic_wire,
    _transitive_type_contracts,
)
from tapeout.registry.family import check_output_shape
from tapeout.types.edge import Edge, NodeOutputs, ensure_same_graph
from tapeout.types.links import Value
from tapeout.types.scalar import Scalar, ScalarFactory
from tapeout.types.slice_utils import AXIS_HINT, RANK_HINT, broadcast_shape, conflicting_operands
from tapeout.types.tensor import Tensor
from tapeout.types.tensor import event_tensor as event_tensor


class Mappable[**P, R, M](Protocol):
    """A scalar factory with a separately typed generic map function."""

    __name__: str
    __qualname__: str
    map: M

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> R: ...


class mappable[M]:
    """Bind the generic map function before inferring the scalar call signature."""

    def __init__(self, mapped: M) -> None:
        self.mapped = mapped

    def __call__[**P, R](self, factory: Callable[P, R]) -> Mappable[P, R, M]:
        result = cast(Mappable[P, R, M], factory)
        result.map = self.mapped
        mapped = cast(Any, self.mapped)
        mapped.__name__, mapped.__qualname__ = "map", f"{result.__qualname__}.map"
        return result


class MappedOutputs[D: tuple[int, ...]](NodeOutputs):
    def __init__(self, graph: Graph, node_id: int, shape: D) -> None:
        super().__init__(graph, node_id)
        self._map_shape = shape


def map_call[D: tuple[int, ...]](
    graph: Graph | None,
    contracts: tuple[NodeSpec, tuple[TypeSpec, ...]],
    types: Mapping[str, TypeSpec],
    outputs: MappingProxyType[str, ValueType] | tuple[str, ...],
    *ports: tuple[str, Scalar[Any] | Tensor[Any, D, Any], type[Any], bool],
    nttp: tuple[tuple[str, Any, str | type[Any]], ...] = (),
    param: tuple[str, Any, str | type[Any] | TypeAdapter[Hashable]] | None = None,
) -> tuple[Graph, int, D]:
    """Validate against the scalar definition, then wire one call at the common shape."""
    node, type_contracts = contracts
    for name, value, cls, _ in ports:
        if not isinstance(value, (cls, Tensor)):
            raise TypeError(
                f"port {name!r} expected {cls.__name__} or Tensor[{cls.__name__}], "
                f"got {type(value).__name__}"
            )
    scalars = [p for p in ports if not isinstance(p[1], Tensor)]
    tensors = tuple((n, v, cls, ev) for n, v, cls, ev in ports if isinstance(v, Tensor))
    g = validate_and_resolve_graph(graph, *scalars, tensor_ports=tensors)
    if not tensors:
        raise TypeError(f"{node.name}.map requires at least one tensor input")
    shapes = [value.shape for _, value, _, _ in tensors]
    common = broadcast_shape(shapes)
    if common is None:
        i, j = conflicting_operands(shapes)
        hint = RANK_HINT if len(shapes[i]) != len(shapes[j]) else AXIS_HINT
        raise ValueError(
            f"{node.name}.map: port {tensors[i][0]!r} has shape {shapes[i]}, "
            f"but port {tensors[j][0]!r} has shape {shapes[j]}; {hint}"
        )
    shape = cast(D, common)

    nttp_args: tuple[tuple[str, StructuralValue], ...] = ()
    if isinstance(outputs, tuple):
        args = {
            name: validate_nttp_param(name, arg, expected, node)
            for name, arg, expected in nttp
        }
        nttp_args = tuple(args.items())
        input_types = {
            name: value.element_value_type if isinstance(value, Tensor) else value.value_type
            for name, value, _, _ in ports
        }
        family = resolve_family_call(node, types, args, input_types, {})
        outputs = resolved_output_types(family, outputs)
    params: Hashable | None = None
    if param is not None:
        name, raw, expected = param
        if isinstance(raw, PerElement):
            def validate_items(path: str, items: Any, rank: int) -> tuple[Hashable, ...]:
                items = _sequence(items)
                if not isinstance(items, (list, tuple)):
                    raise TypeError(f"{node.name}: per_element param {path!r} needs a sequence")
                return tuple(
                    validate_param(f"{path}[{i}]", item, expected)
                    if rank == 1 else validate_items(f"{path}[{i}]", item, rank - 1)
                    for i, item in enumerate(items)
                )

            params = PerElement(validate_items(name, raw.values, len(shape)))
            params.check_shape(node.name, shape)
        else:
            params = validate_param(name, raw, expected)
    # Reading tensor specs and event references below materializes lazy gathers.
    g._record_contracts(type_contracts, node)
    call = NodeCall(
        definition=node.name,
        map_shape=shape,
        inputs=tuple((n, v._to_data) for n, v, _, event in scalars if not event),
        events=tuple((n, v._to_event_ref()) for n, v, _, event in scalars if event),
        tensor_inputs=tuple((n, v.spec) for n, v, _, event in tensors if not event),
        tensor_events=tuple(
            (n, EventTensorSpec(v._to_event_ref(), v.shape)) for n, v, _, event in tensors if event
        ),
        nttp_args=nttp_args,
        params=params,
    )
    return g, g._add_generated_call(call, outputs), shape


def list_members(name: str, members: object, *, tensors: bool) -> tuple[Any, ...]:
    """Evaluate a lazy sequence once, before validating and wiring its edges."""
    if isinstance(members, Tensor):
        hint = "; use list(x) for its elements" if not tensors and members.ndim == 1 else ""
        raise TypeError(f"port {name!r} expected a sequence, got Tensor{hint}")
    if isinstance(members, (str, bytes)) or not isinstance(members, Sequence):
        raise TypeError(f"port {name!r} expected a sequence, got {type(members).__name__}")
    return tuple(members)


def _check_tensor(name: str, value: Any, element: type[Any]) -> None:
    if not isinstance(value, Tensor) or value.element_type is not element:
        actual = (
            f"Tensor[{value.element_type.type_name()}]"
            if isinstance(value, Tensor) else type(value).__name__
        )
        raise TypeError(f"tensor port {name} expected Tensor[{element.__name__}], got {actual}")


def validate_and_resolve_graph(
    graph: Graph | None,
    *checked_ports: tuple[str, Any, type[Edge[Any]], bool],
    tensor_ports: tuple[tuple[str, Any, type[ScalarFactory[Scalar[Value]]], bool], ...] = (),
    list_ports: tuple[tuple[str, Sequence[Any], type[Edge[Any]], bool], ...] = (),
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
            value._require_event(f"event port {port_name!r}")
        edges.append(value)

    for port_name, value, expected_elem_cls, require_event in tensor_ports:
        _check_tensor(repr(port_name), value, expected_elem_cls)
        if require_event:
            value._require_event(f"event port {port_name!r}")
        edges.append(value)

    inferred = ensure_same_graph(*edges) if edges else None
    for name, members, expected_cls, tensors in list_ports:
        for i, member in enumerate(members):
            if tensors:
                _check_tensor(f"{name}[{i}]", member, expected_cls)
            elif not isinstance(member, expected_cls):
                raise TypeError(
                    f"port {name}[{i}] expected {expected_cls.__name__}, "
                    f"got {type(member).__name__}"
                )
            if inferred is None:
                inferred = member.graph
            elif member.graph is not inferred:
                raise ValueError(f"port {name}[{i}] belongs to a different Graph")
    if inferred is None:
        return resolve_graph(graph)
    if graph is not None and graph is not inferred:
        raise ValueError("explicit `graph` does not match input edges' Graph")
    return inferred


def plain_output_types(families: Mapping[str, str]) -> MappingProxyType[str, ValueType]:
    """Build a shared output declaration once per non-template factory."""
    return MappingProxyType({port: ValueType.plain(family) for port, family in families.items()})


def resolved_output_types(
    call: ResolvedFamilyCall, outputs: tuple[str, ...]
) -> MappingProxyType[str, ValueType]:
    """Keep only outputs: the family resolver also returns input types."""
    return MappingProxyType({port: call.port_types[port] for port in outputs})


def output_tensor[S: Scalar[Value], D: tuple[int, ...]](
    graph: Graph,
    node_id: int,
    port: str,
    element_type: type[ScalarFactory[S]],
    shape: D,
    *,
    element_value_type: ValueType | None = None,
) -> Tensor[S, D, Value]:
    """Wrap a node tensor output port as a typed ``Tensor`` handle."""
    return Tensor(
        element_type,
        graph,
        spec=TensorSpec(ref=OutputRef(node_id=node_id, port=port), shape=shape),
        element_value_type=element_value_type,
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


def _leaf(validate: Callable[..., object]) -> BeforeValidator:
    def check(value: Any, info: ValidationInfo) -> object:
        return validate(info.field_name or info.context, value, as_value_error=True)

    return BeforeValidator(check)


def _sequence(value: Any) -> Any:
    # Keep inner array shapes and NumPy scalar types for their own validators.
    return list(value) if isinstance(value, np.ndarray) and value.ndim else value


F64 = Annotated[float, _leaf(validate_f64)]
F32 = Annotated[float, _leaf(validate_f32)]
I64 = Annotated[int, _leaf(validate_i64)]
U64 = Annotated[int, _leaf(validate_u64)]
BOOL = Annotated[bool, _leaf(validate_bool)]
STRING = Annotated[str, _leaf(validate_str)]
SEQUENCE = BeforeValidator(_sequence)
TUPLE = AfterValidator(tuple)


def _matrix_rows(value: Any) -> Any:
    if not isinstance(value, np.ndarray):
        return value
    if value.ndim != 2:
        raise ValueError(f"expected a two-dimensional matrix, got shape {value.shape}")
    if value.shape[0] == 0 and value.shape[1] != 0:
        raise ValueError(f"cannot encode matrix shape {value.shape}: [] represents a 0-by-0 matrix")
    return _sequence(value)


def _matrix(rows: Sequence[Sequence[float]], info: ValidationInfo) -> tuple[tuple[float, ...], ...]:
    cols = len(rows[0]) if rows else 0
    for row in rows:
        if len(row) != cols:
            name = info.field_name or info.context
            raise ValueError(f"{name}: rows have different lengths ({cols} and {len(row)})")
    return tuple(map(tuple, rows))


MATRIX_ROWS = BeforeValidator(_matrix_rows)
MATRIX = AfterValidator(_matrix)


def length(n: int) -> AfterValidator:
    def check(value: Sequence[Any]) -> Sequence[Any]:
        if len(value) != n:
            raise ValueError(f"expected {n} elements, got {len(value)}")
        return value

    return AfterValidator(check)


def param_adapter(annotation: Any) -> TypeAdapter[Hashable]:
    return TypeAdapter(annotation)


def validate_param(
    name: str, value: Any, expected: str | type[Any] | TypeAdapter[Hashable]
) -> Hashable:
    """Validate a scalar, container or generated model before recording a call."""
    if isinstance(value, PerElement):
        raise ValueError(f"param {name!r}: per_element values need .map()")
    if isinstance(expected, TypeAdapter):
        try:
            return expected.validate_python(value, context=name)
        except ValueError as error:
            raise ValueError(f"param {name!r}: {error}") from error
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


def validate_nttp_param(
    name: str,
    value: Any,
    expected: str | type[Any],
    node_spec: NodeSpec | None = None,
) -> StructuralValue:
    """Validate and coerce a scalar or Pydantic struct NTTP arg into a ``StructuralValue``."""
    if isinstance(expected, str):
        return coerce_structural_scalar(
            value,
            expected,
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


type TypeContracts = tuple[TypeSpec, ...]


def bind_split_types(
    contracts: Mapping[str, TypeContracts], expected: Mapping[str, Any]
) -> dict[str, TypeSpec]:
    """A separately generated factory must agree with the types it imports."""
    types: dict[str, TypeSpec] = {}
    for name, batch in contracts.items():
        root = batch[0]
        if root.name != name:
            raise ValueError(
                f"conflicting generated bindings for value family {name!r}: "
                f"{name}.name: expected {name!r}, found {root.name!r}; "
                "check the types module exports"
            )
        for spec in batch:
            if types.get(spec.name) is spec:
                continue
            if diff := _first_difference(expected[spec.name], _semantic_wire(spec), spec.name):
                raise ValueError(
                    f"conflicting generated bindings for value family {spec.name!r}: {diff}; "
                    "regenerate nodes and types from one registry"
                )
            types[spec.name] = spec
    return types


def precompute_type_contracts(
    specs: tuple[TypeSpec, ...],
) -> tuple[dict[str, TypeSpec], dict[str, tuple[TypeSpec, ...]]]:
    """Index the generated classes' declarations and their transitive contracts once."""
    by_name = {s.name: s for s in specs}
    extracted = {s.name: extract_type_contract(s) for s in specs}
    return by_name, {name: _transitive_type_contracts(name, extracted) for name in by_name}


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
            for tc in type_contracts[port.type]:
                collected.setdefault(tc.name, tc)
    return node_contract, tuple(collected[name] for name in sorted(collected))


def shape_params(call: ResolvedFamilyCall) -> dict[str, Any]:
    return {
        name: v.value if isinstance(v, StructuralScalar) else {k: s.value for k, s in v.fields}
        for name, v in call.nttp_args.items()
    }


def checked_shape(
    result: object, dims: tuple[int | str | None, ...], context: str
) -> tuple[int, ...]:
    if not isinstance(result, tuple) or any(
        isinstance(d, bool) or not isinstance(d, int) or d < 1 for d in result
    ):
        raise ValueError(f"{context} must return a tuple of positive ints, got {result!r}")
    shape = tuple(map(int, result))
    check_output_shape(shape, dims, context)
    return shape


def resolve_family_call(
    node_spec: NodeSpec,
    types_by_name: Mapping[str, TypeSpec],
    explicit_nttp: Mapping[str, Any],
    input_types: Mapping[str, ValueType],
    input_shapes: Mapping[str, tuple[int, ...] | None],
    aggregate_input_types: Mapping[str, Sequence[ValueType]] = {},
    aggregate_input_shapes: Mapping[str, Sequence[tuple[int, ...]]] = {},
) -> ResolvedFamilyCall:
    """Run the unified template family resolver from generated node factories."""
    return resolve_node_family(
        node_spec,
        explicit_nttp,
        input_types,
        input_shapes,
        types_by_name,
        aggregate_input_types=aggregate_input_types,
        aggregate_input_shapes=aggregate_input_shapes,
    )
