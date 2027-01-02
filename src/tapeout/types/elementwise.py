"""Tensor operators and mapped loops for scalar operators and methods."""

from __future__ import annotations

import inspect
import operator
from collections.abc import Callable
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Generic, NamedTuple, Protocol, TypeVar, cast, overload

import numpy as np

from tapeout.ir.graph import Graph, _scratch_graph
from tapeout.ir.nodes import FieldAccess, NodeCall, TensorSpec
from tapeout.ir.refs import Endpoint, ExternalRef, OutputRef
from tapeout.ir.tensor_view import tensor_view
from tapeout.registry import map_error
from tapeout.registry.contracts import _transitive_type_contracts
from tapeout.types.edge import ensure_same_graph
from tapeout.types.links import Value
from tapeout.types.scalar import Scalar, ScalarFactory, _endpoint_key
from tapeout.types.slice_utils import AXIS_HINT, RANK_HINT, broadcast_shape, conflicting_operands

if TYPE_CHECKING:
    from tapeout.registry.structural import ValueType
    from tapeout.types.tensor import Tensor

    class _Neg[R](Protocol):
        def __neg__(self) -> R: ...
    class _Pos[R](Protocol):
        def __pos__(self) -> R: ...
    class _Abs[R](Protocol):
        def __abs__(self) -> R: ...
    class _Invert[R](Protocol):
        def __invert__(self) -> R: ...
    class _Add[X, R](Protocol):
        def __add__(self, rhs: X, /) -> R: ...
    class _RAdd[X, R](Protocol):
        def __radd__(self, lhs: X, /) -> R: ...
    class _Sub[X, R](Protocol):
        def __sub__(self, rhs: X, /) -> R: ...
    class _RSub[X, R](Protocol):
        def __rsub__(self, lhs: X, /) -> R: ...
    class _Mul[X, R](Protocol):
        def __mul__(self, rhs: X, /) -> R: ...
    class _RMul[X, R](Protocol):
        def __rmul__(self, lhs: X, /) -> R: ...
    class _Truediv[X, R](Protocol):
        def __truediv__(self, rhs: X, /) -> R: ...
    class _RTruediv[X, R](Protocol):
        def __rtruediv__(self, lhs: X, /) -> R: ...
    class _Floordiv[X, R](Protocol):
        def __floordiv__(self, rhs: X, /) -> R: ...
    class _RFloordiv[X, R](Protocol):
        def __rfloordiv__(self, lhs: X, /) -> R: ...
    class _Mod[X, R](Protocol):
        def __mod__(self, rhs: X, /) -> R: ...
    class _RMod[X, R](Protocol):
        def __rmod__(self, lhs: X, /) -> R: ...
    class _Pow[X, R](Protocol):
        def __pow__(self, rhs: X, /) -> R: ...
    class _RPow[X, R](Protocol):
        def __rpow__(self, lhs: X, /) -> R: ...
    class _Lshift[X, R](Protocol):
        def __lshift__(self, rhs: X, /) -> R: ...
    class _RLshift[X, R](Protocol):
        def __rlshift__(self, lhs: X, /) -> R: ...
    class _Rshift[X, R](Protocol):
        def __rshift__(self, rhs: X, /) -> R: ...
    class _RRshift[X, R](Protocol):
        def __rrshift__(self, lhs: X, /) -> R: ...
    class _And[X, R](Protocol):
        def __and__(self, rhs: X, /) -> R: ...
    class _RAnd[X, R](Protocol):
        def __rand__(self, lhs: X, /) -> R: ...
    class _Xor[X, R](Protocol):
        def __xor__(self, rhs: X, /) -> R: ...
    class _RXor[X, R](Protocol):
        def __rxor__(self, lhs: X, /) -> R: ...
    class _Or[X, R](Protocol):
        def __or__(self, rhs: X, /) -> R: ...
    class _ROr[X, R](Protocol):
        def __ror__(self, lhs: X, /) -> R: ...
    class _Lt[X, R](Protocol):
        def __lt__(self, rhs: X, /) -> R: ...
    class _Le[X, R](Protocol):
        def __le__(self, rhs: X, /) -> R: ...
    class _Gt[X, R](Protocol):
        def __gt__(self, rhs: X, /) -> R: ...
    class _Ge[X, R](Protocol):
        def __ge__(self, rhs: X, /) -> R: ...

    class _MatMul[R: Scalar[Value]](Protocol):
        @staticmethod
        def _to_tensor_matmul(lhs: Any, rhs: Any, /) -> Tensor[R, tuple[int, int]]: ...

    type _Operand[X, D] = Elementwise[X, D] | X

E = TypeVar("E", covariant=True)
S = TypeVar("S", covariant=True)
X = TypeVar("X")
R = TypeVar("R", bound=Scalar[Value])
D = TypeVar("D", bound=tuple[int, ...])


class Elementwise(Generic[E, S]):
    def __neg__(self: Elementwise[_Neg[R], D]) -> Tensor[R, D]:
        return _apply("operator -", operator.neg, self)

    def __pos__(self: Elementwise[_Pos[R], D]) -> Tensor[R, D]:
        return _apply("operator +", operator.pos, self)

    def __abs__(self: Elementwise[_Abs[R], D]) -> Tensor[R, D]:
        return _apply("operator abs", operator.abs, self)

    def __invert__(self: Elementwise[_Invert[R], D]) -> Tensor[R, D]:
        return _apply("operator ~", operator.invert, self)

    def __add__(self: Elementwise[_Add[X, R], D], rhs: _Operand[X, D]) -> Tensor[R, D]:
        return _apply("operator +", operator.add, self, rhs)

    def __radd__(self: Elementwise[_RAdd[X, R], D], lhs: _Operand[X, D]) -> Tensor[R, D]:
        return _apply("operator +", operator.add, lhs, self)

    def __sub__(self: Elementwise[_Sub[X, R], D], rhs: _Operand[X, D]) -> Tensor[R, D]:
        return _apply("operator -", operator.sub, self, rhs)

    def __rsub__(self: Elementwise[_RSub[X, R], D], lhs: _Operand[X, D]) -> Tensor[R, D]:
        return _apply("operator -", operator.sub, lhs, self)

    def __mul__(self: Elementwise[_Mul[X, R], D], rhs: _Operand[X, D]) -> Tensor[R, D]:
        return _apply("operator *", operator.mul, self, rhs)

    def __rmul__(self: Elementwise[_RMul[X, R], D], lhs: _Operand[X, D]) -> Tensor[R, D]:
        return _apply("operator *", operator.mul, lhs, self)

    def __truediv__(self: Elementwise[_Truediv[X, R], D], rhs: _Operand[X, D]) -> Tensor[R, D]:
        return _apply("operator /", operator.truediv, self, rhs)

    def __rtruediv__(self: Elementwise[_RTruediv[X, R], D], lhs: _Operand[X, D]) -> Tensor[R, D]:
        return _apply("operator /", operator.truediv, lhs, self)

    def __floordiv__(self: Elementwise[_Floordiv[X, R], D], rhs: _Operand[X, D]) -> Tensor[R, D]:
        return _apply("operator //", operator.floordiv, self, rhs)

    def __rfloordiv__(self: Elementwise[_RFloordiv[X, R], D], lhs: _Operand[X, D]) -> Tensor[R, D]:
        return _apply("operator //", operator.floordiv, lhs, self)

    def __mod__(self: Elementwise[_Mod[X, R], D], rhs: _Operand[X, D]) -> Tensor[R, D]:
        return _apply("operator %", operator.mod, self, rhs)

    def __rmod__(self: Elementwise[_RMod[X, R], D], lhs: _Operand[X, D]) -> Tensor[R, D]:
        return _apply("operator %", operator.mod, lhs, self)

    def __pow__(self: Elementwise[_Pow[X, R], D], rhs: _Operand[X, D]) -> Tensor[R, D]:
        return _apply("operator **", operator.pow, self, rhs)

    def __rpow__(self: Elementwise[_RPow[X, R], D], lhs: _Operand[X, D]) -> Tensor[R, D]:
        return _apply("operator **", operator.pow, lhs, self)

    def __lshift__(self: Elementwise[_Lshift[X, R], D], rhs: _Operand[X, D]) -> Tensor[R, D]:
        return _apply("operator <<", operator.lshift, self, rhs)

    def __rlshift__(self: Elementwise[_RLshift[X, R], D], lhs: _Operand[X, D]) -> Tensor[R, D]:
        return _apply("operator <<", operator.lshift, lhs, self)

    def __rshift__(self: Elementwise[_Rshift[X, R], D], rhs: _Operand[X, D]) -> Tensor[R, D]:
        return _apply("operator >>", operator.rshift, self, rhs)

    def __rrshift__(self: Elementwise[_RRshift[X, R], D], lhs: _Operand[X, D]) -> Tensor[R, D]:
        return _apply("operator >>", operator.rshift, lhs, self)

    def __and__(self: Elementwise[_And[X, R], D], rhs: _Operand[X, D]) -> Tensor[R, D]:
        return _apply("operator &", operator.and_, self, rhs)

    def __rand__(self: Elementwise[_RAnd[X, R], D], lhs: _Operand[X, D]) -> Tensor[R, D]:
        return _apply("operator &", operator.and_, lhs, self)

    def __xor__(self: Elementwise[_Xor[X, R], D], rhs: _Operand[X, D]) -> Tensor[R, D]:
        return _apply("operator ^", operator.xor, self, rhs)

    def __rxor__(self: Elementwise[_RXor[X, R], D], lhs: _Operand[X, D]) -> Tensor[R, D]:
        return _apply("operator ^", operator.xor, lhs, self)

    def __or__(self: Elementwise[_Or[X, R], D], rhs: _Operand[X, D]) -> Tensor[R, D]:
        return _apply("operator |", operator.or_, self, rhs)

    def __ror__(self: Elementwise[_ROr[X, R], D], lhs: _Operand[X, D]) -> Tensor[R, D]:
        return _apply("operator |", operator.or_, lhs, self)

    def __lt__(self: Elementwise[_Lt[X, R], D], rhs: _Operand[X, D]) -> Tensor[R, D]:
        return _apply("operator <", operator.lt, self, rhs)

    def __le__(self: Elementwise[_Le[X, R], D], rhs: _Operand[X, D]) -> Tensor[R, D]:
        return _apply("operator <=", operator.le, self, rhs)

    def __gt__(self: Elementwise[_Gt[X, R], D], rhs: _Operand[X, D]) -> Tensor[R, D]:
        return _apply("operator >", operator.gt, self, rhs)

    def __ge__(self: Elementwise[_Ge[X, R], D], rhs: _Operand[X, D]) -> Tensor[R, D]:
        return _apply("operator >=", operator.ge, self, rhs)

    @overload
    def __matmul__(
        self: Elementwise[_MatMul[R], tuple[int, int]],
        rhs: Elementwise[_MatMul[R], tuple[int, int]],
    ) -> Tensor[R, tuple[int, int]]: ...

    @overload
    def __matmul__(
        self: Elementwise[_MatMul[R], tuple[int, int]], rhs: Elementwise[_MatMul[R], tuple[int]]
    ) -> Tensor[R, tuple[int]]: ...

    @overload
    def __matmul__(
        self: Elementwise[_MatMul[R], tuple[int]], rhs: Elementwise[_MatMul[R], tuple[int, int]]
    ) -> Tensor[R, tuple[int]]: ...

    @overload
    def __matmul__(
        self: Elementwise[_MatMul[R], tuple[int]], rhs: Elementwise[_MatMul[R], tuple[int]]
    ) -> R: ...

    def __matmul__(self, rhs: object) -> Any:
        return _matmul(cast("Tensor[Any, Any]", self), rhs)


def _checked_tensor_result(
    what: str, lhs: Tensor[Any, Any], out: object, shape: tuple[int, ...],
    element_type: type, value_type: ValueType, *, matmul_rhs: Tensor[Any, Any] | None = None,
) -> Tensor[Any, Any]:
    from tapeout.types.tensor import Tensor

    if (
        isinstance(out, Tensor) and out.graph is lhs.graph and not out.is_event
        and out.element_type is element_type and out.element_value_type == value_type
        and out.shape == shape
    ):
        return out

    if isinstance(out, Tensor):
        actual = f"{out.element_value_type.format_display()} tensor of shape {out.shape}"
        if out.is_event:
            actual += " with an event trigger"
        if out.graph is not lhs.graph:
            actual += " from another Graph"
    else:
        actual = "NotImplemented" if out is NotImplemented else type(out).__name__
    if matmul_rhs is None:
        operands, fallback = f"of shape {shape}", " or NotImplemented"
    else:
        operands, fallback = f"{lhs.shape} and {matmul_rhs.shape}", ""
    raise TypeError(
        f"{what} on {lhs.element_value_type.format_display()} tensors {operands}: "
        f"the handler returned {actual}; expected {value_type.format_display()} tensor "
        f"of shape {shape}{fallback}"
    )


def _matmul(lhs: Tensor[Any, Any], rhs: object) -> Any:
    from tapeout.types.tensor import Tensor

    if not isinstance(rhs, Tensor):
        return NotImplemented
    ensure_same_graph(lhs, rhs)
    elem = lhs.element_type
    value_type = lhs.element_value_type
    if rhs.element_type is not elem or value_type != rhs.element_value_type:
        raise TypeError(
            f"operator @: element types {value_type.format_display()} and "
            f"{rhs.element_value_type.format_display()} must match"
        )
    handler = getattr(elem, "_to_tensor_matmul", None)
    if handler is None:
        raise TypeError(f"operator @ isn't defined for {value_type.format_display()} tensors")
    if lhs.shape[-1] != rhs.shape[0]:
        raise ValueError(f"operator @: shapes {lhs.shape} and {rhs.shape} don't align")

    a = lhs.unsqueeze(0) if lhs.ndim == 1 else Tensor(_data=lhs._data)
    b = rhs.unsqueeze(1) if rhs.ndim == 1 else Tensor(_data=rhs._data)
    with lhs.graph:
        out = handler(a, b)
    shape = (a.shape[0], b.shape[1])
    out = _checked_tensor_result("operator @", lhs, out, shape, elem, value_type, matmul_rhs=rhs)
    if lhs.ndim == rhs.ndim == 2:
        return out
    result = out[0, 0] if lhs.ndim == rhs.ndim == 1 else out.squeeze()
    for tag in out.get_tags():
        result.tag(tag)
    return result


def _unsupported_types(args: tuple[object, ...]) -> tuple[str, ...]:
    from tapeout.types.tensor import Tensor

    return tuple(
        type(x).__name__ for x in args if not isinstance(x, (Tensor, Scalar, bool, int, float, str))
    )


def _apply_method(
    name: str, tensor: Tensor[Any, Any], /, *args: object, **kwargs: object,
) -> Tensor[Any, Any]:
    method = getattr(tensor.element_type, name)
    try:
        bound = inspect.signature(method).bind(tensor, *args, **kwargs)
    except TypeError as exc:
        raise TypeError(f"method {name}: {exc}") from exc

    def invoke(*values: object) -> object:
        try:
            return method(*values)
        except TypeError as exc:
            raise TypeError(f"method {name} cannot run on a tensor: {exc}") from exc

    result = _apply(f"method {name}", invoke, *bound.args)
    if result is NotImplemented:
        types = _unsupported_types(bound.args)
        raise TypeError(f"method {name}: unsupported argument types {types}")
    return result


def _apply(what: str, op: Callable[..., object], *args: object) -> Tensor[Any, Any]:
    from tapeout.types.tensor import Tensor

    # NumPy hands its scalars to scalar operators as Python numbers.
    args = tuple(x.item() if isinstance(x, np.generic) else x for x in args)
    if _unsupported_types(args):
        return cast("Tensor[Any, Any]", NotImplemented)
    edges = {i: x for i, x in enumerate(args) if isinstance(x, (Tensor, Scalar))}
    graph = ensure_same_graph(*edges.values())
    shapes = [x.shape for x in edges.values() if isinstance(x, Tensor)]
    shape = broadcast_shape(shapes)
    if shape is None:
        i, j = conflicting_operands(shapes)
        a, b = shapes[i], shapes[j]
        reason = (
            f"have different ranks; {RANK_HINT}" if len(a) != len(b)
            else f"don't broadcast; {AXIS_HINT}"
        )
        raise ValueError(f"{what}: shapes {a} and {b} {reason}")

    # Scalar operators can compare refs or call tapeout.order(), even on lazy operands.
    keys = {i: _endpoint_key(x._to_data) for i, x in edges.items()}
    trace = None
    lhs, rhs = args[0], args[-1]
    if (
        isinstance(lhs, Tensor) and isinstance(rhs, Tensor)
        and lhs.shape == rhs.shape
        and lhs.element_type is rhs.element_type
        and lhs.element_value_type == rhs.element_value_type
        and (handler := getattr(
            lhs.element_type, "_to_tensor_" + op.__name__.rstrip("_"), None
        )) is not None
        and all(
            tensor_view(graph.nodes, x._to_data).contiguous_offset() is not None
            for x in args if isinstance(x, Tensor)
        )
    ):
        # The stand-ins expose only the operands' relative order and whether they alias.
        first, last = keys[0], keys[len(args) - 1]
        key = (
            handler, lhs.element_type, lhs.element_value_type,
            first == last, first < last, tuple(graph._namespace_stack),
        )
        expected = graph._tensor_op_results.get(key)
        if expected is None:
            trace = _trace(what, op, args, graph, edges, keys, shape)
            expected = type(trace.result), trace.result.value_type
            graph._tensor_op_results[key] = expected
        with graph:
            plain: Tensor[Any, Any] = Tensor(_data=lhs._data)
            replacement = (
                handler(plain) if len(args) == 1 else handler(plain, Tensor(_data=rhs._data))
            )
        if replacement is not NotImplemented:
            return _checked_tensor_result(what, lhs, replacement, shape, *expected)

    if trace is None:
        trace = _trace(what, op, args, graph, edges, keys, shape)
    return _replay(graph, shape, trace)


class _Trace(NamedTuple):
    result: Scalar[Any]
    inputs: dict[ExternalRef, Scalar[Any] | Tensor[Any, Any]]
    nodes: list[tuple[int, NodeCall | FieldAccess]]
    shapes: dict[Endpoint, tuple[int, ...]]
    map_shapes: dict[int, tuple[int, ...]]


def _trace(
    what: str, op: Callable[..., object], args: tuple[object, ...], graph: Graph,
    edges: dict[int, Scalar[Any] | Tensor[Any, Any]], keys: dict[int, tuple[int, str]],
    shape: tuple[int, ...],
) -> _Trace:
    from tapeout.types.tensor import Tensor

    refs: dict[tuple[int, str], ExternalRef] = {}
    inputs: dict[ExternalRef, Scalar[Any] | Tensor[Any, Any]] = {}
    with _scratch_graph() as scratch:
        scratch._namespace_stack = list(graph._namespace_stack)
        values = list(args)
        for i in sorted(edges, key=keys.__getitem__):
            edge = edges[i]
            standin = refs.setdefault(keys[i], ExternalRef(f"_to_operand_{len(refs)}"))
            inputs[standin] = edge
            if isinstance(edge, Tensor):
                cls, vt = edge.element_type, edge.element_value_type
            else:
                cls, vt = cast(type[ScalarFactory[Any]], type(edge)), edge.value_type
            scratch.declare_scalar_external(standin.name, vt)
            values[i] = cls._make_value(standin, scratch)
        result = op(*values)

    def fail(reason: str) -> TypeError:
        return TypeError(f"{what} cannot run on a tensor: {reason}")

    if not isinstance(result, Scalar) or result.graph is not scratch or result.is_event:
        raise fail("it must return a plain scalar built from its operands")

    live: dict[int, NodeCall | FieldAccess] = {}
    pending = [result._to_data]
    while pending:
        ref = pending.pop()
        if isinstance(ref, ExternalRef):
            if ref not in inputs:
                raise fail(f"it declares external {ref.name!r}")
        elif ref.node_id not in live:
            node = scratch.nodes[ref.node_id]
            if isinstance(node, FieldAccess):
                pending.append(node.source)
            elif not isinstance(node, NodeCall):
                raise fail(f"it uses {type(node).__name__}")
            elif (
                node.tensor_inputs or node.aggregate_inputs or node.aggregate_tensor_inputs
                or node.events or node.tensor_events
            ):
                raise fail(f"{node.definition} takes more than plain scalar inputs")
            elif ref.node_id not in scratch._output_types:
                raise fail(f"{node.definition} wasn't built by a generated factory")
            else:
                pending.extend(r for _, r in node.inputs)
            if scratch.unique_names_for_node(ref.node_id):
                raise fail("it gives a node a unique name")
            live[ref.node_id] = node
    nodes = sorted(live.items())  # creation order

    shapes: dict[Endpoint, tuple[int, ...]] = {
        r: x.shape for r, x in inputs.items() if isinstance(x, Tensor)
    }
    map_shapes: dict[int, tuple[int, ...]] = {}
    for i, node in nodes:
        if isinstance(node, FieldAccess):
            if node.source in shapes:
                raise fail(f"it reads field {node.field_name!r} of an element")
        elif operands := [shapes[r] for _, r in node.inputs if r in shapes]:
            if reason := map_error(scratch._node_contracts[node.definition]):
                raise fail(f"{node.definition}: {reason}")
            # A unary step before a broadcast runs once per input, not once per result.
            local = broadcast_shape(operands)
            assert local is not None  # All operands already broadcast to the result shape.
            map_shapes[i] = local
            shapes.update((OutputRef(i, port), local) for port in scratch._output_types[i])
    if result._to_data not in shapes:
        raise fail("its result doesn't depend on a tensor")
    if shapes[result._to_data] != shape:
        raise fail(
            f"its result has shape {shapes[result._to_data]}, not {shape}, "
            "because it doesn't use every operand"
        )

    return _Trace(result, inputs, nodes, shapes, map_shapes)


def _replay(graph: Graph, shape: tuple[int, ...], trace: _Trace) -> Tensor[Any, Any]:
    from tapeout.types.tensor import Tensor

    result, inputs, nodes, shapes, map_shapes = trace
    scratch = result.graph
    contracts = {
        n.definition: scratch._node_contracts[n.definition]
        for _, n in nodes if isinstance(n, NodeCall)
    }
    families = [
        port.type for contract in contracts.values() for method in contract.methods
        for port in method.ports if not port.is_param
    ]
    # Only generated field reads record a type.
    families += [
        n.field_type.family for _, n in nodes
        if isinstance(n, FieldAccess) and n.field_type.family in scratch._type_contracts
    ]
    types = {
        t.name: t for family in families
        for t in _transitive_type_contracts(family, scratch._type_contracts)
    }
    graph._record_contracts(tuple(types.values()), *contracts.values())

    refs: dict[Endpoint, Endpoint] = {r: x._to_data for r, x in inputs.items()}
    for i, node in nodes:
        if isinstance(node, FieldAccess):
            new = graph.add_node(replace(node, source=refs[node.source]))
            refs[OutputRef(i, "field")] = OutputRef(new, "field")
        else:
            mapped = tuple(
                (k, TensorSpec(refs[r], shapes[r])) for k, r in node.inputs if r in shapes
            )
            call = replace(
                node, map_shape=map_shapes.get(i), tensor_inputs=mapped,
                inputs=tuple((k, refs[r]) for k, r in node.inputs if r not in shapes),
            )
            outputs = scratch._output_types[i]
            new = graph._add_generated_call(call, outputs)
            refs.update((OutputRef(i, port), OutputRef(new, port)) for port in outputs)
        graph.node_state(new).tag_set._include(scratch.node_state(i).tag_set.all_tags())

    out: Tensor[Any, Any] = Tensor(
        cast(type[ScalarFactory[Any]], type(result)), graph,
        spec=TensorSpec(refs[result._to_data], shape),
    )
    for tag in result.get_tags():
        out.tag(tag)
    return out
