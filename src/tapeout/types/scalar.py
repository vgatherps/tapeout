"""Open-set Scalar[L], StructValue[L], and factory Protocols for generated types.

Core ``tapeout`` intentionally defines NO hardcoded domain or primitive scalar types
(no built-in ``F64``/``F32``/``Bool``/etc.). Types form an open set produced by codegen;
any generated ``Scalar`` subclass implementing ``_make_value`` / ``_make_event`` /
``_make_external`` gets first-class static typing with ``Graph.add_external``,
``Graph.add_external_tensor``, ``StructValue._field``, and ``NodeOutputs``.
"""

from __future__ import annotations

from abc import abstractmethod
from dataclasses import dataclass
from typing import ClassVar, Generic, Protocol, TypedDict, overload

from typing_extensions import TypeVar

from tapeout.ir.graph import Graph, resolve_graph
from tapeout.ir.nodes import FieldAccess
from tapeout.ir.refs import Endpoint, EventRef, ExternalRef, Link, OutputRef
from tapeout.ir.tags import Tags
from tapeout.registry.structural import ValueType
from tapeout.types.edge import Edge, _resolve_value_type
from tapeout.types.links import PLAIN, Event, External, Value

L = TypeVar("L", covariant=True, bound=Value, default=Value)
_ValT = TypeVar("_ValT", covariant=True, bound="Scalar[Value]")
_EvT = TypeVar("_EvT", covariant=True, bound="Scalar[Event]")
_ExtT = TypeVar("_ExtT", covariant=True, bound="Edge[External]")


class _ScalarOptions(TypedDict, total=False):
    tags: Tags | None
    value_type: ValueType | None


@dataclass(frozen=True, slots=True)
class _ScalarSource(Generic[L]):
    data: Endpoint
    binding: L

    @staticmethod
    def from_ref(ref: Link | _ScalarSource[Value]) -> _ScalarSource[Value]:
        if isinstance(ref, _ScalarSource):
            return ref
        if isinstance(ref, EventRef):
            return _ScalarSource(ref.data, Event(ref.trigger))
        return _ScalarSource(ref, PLAIN)

    @staticmethod
    def declare(graph: Graph, name: str, value_type: ValueType | str) -> _ScalarSource[External]:
        decl = graph.declare_scalar_external(name, value_type)
        endpoint = ExternalRef(decl.name)
        return _ScalarSource(endpoint, External(endpoint))


class ScalarFactory(Protocol[_ValT]):
    """Structural protocol satisfied by any generated ``Scalar`` class (open type set)."""

    @classmethod
    def type_name(cls) -> str: ...

    @classmethod
    def _make_value(
        cls,
        ref: Endpoint,
        graph: Graph,
        *,
        tags: Tags | None = None,
        value_type: ValueType | None = None,
    ) -> _ValT: ...


class EventScalarFactory(Protocol[_EvT]):
    """Structural protocol satisfied by any generated ``Scalar`` class for event outputs."""

    @classmethod
    def type_name(cls) -> str: ...

    @classmethod
    def _make_event(
        cls,
        ref: EventRef,
        graph: Graph,
        *,
        tags: Tags | None = None,
        value_type: ValueType | None = None,
    ) -> _EvT: ...


class ExternalFactory(Protocol[_ExtT]):
    """Structural protocol satisfied by any generated scalar class supporting externals."""

    @classmethod
    def _make_external(cls, name: str, graph: Graph) -> _ExtT: ...


class Scalar(Edge[L], Generic[L]):
    """Base class for all generated scalar and struct-value edges in a Tapeout graph.

    ``L`` is covariant with ``External < Event < Value`` and default ``Value``:
    a bare annotation ``Price`` accepts plain outputs, events, and externals alike.
    """

    _to_named_methods: ClassVar[frozenset[str]] = frozenset()

    def __init__(
        self,
        source: _ScalarSource[L],
        graph: Graph,
        *,
        tags: Tags | None = None,
        value_type: ValueType | None = None,
    ) -> None:
        resolve_graph(graph)
        self._value_type = _resolve_value_type(
            graph, source.data, type(self).type_name(), value_type
        )
        self._endpoint = source.data
        super().__init__(source.binding, graph, source.data, tags=tags)

    @property
    def _to_data(self) -> Endpoint:
        return self._endpoint

    @overload
    def split(self: Scalar[Event]) -> Scalar[Event]: ...

    @overload
    def split(self) -> Scalar[Value]: ...

    @abstractmethod
    def split(self) -> Scalar[Value]:
        """Keep the scalar payload and any trigger on an independent handle."""

    def _split_source(self) -> _ScalarSource[Value]:
        return _ScalarSource(self._endpoint, self._split_binding())

    def _linked_source(self, source: Edge[Event]) -> _ScalarSource[Event]:
        return _ScalarSource(self._endpoint, self._linked_binding(source))

    @abstractmethod
    def trigger_like(self, event_source: Edge[Event]) -> Scalar[Event]:
        """Pair the scalar payload with the source's trigger."""

    @classmethod
    def type_name(cls) -> str:
        return cls.__name__

    @property
    def value_type(self) -> ValueType:
        """Return the structured concrete ``ValueType`` carried by this edge."""
        return self._value_type


class StructValue(Scalar[L], Generic[L]):
    """Base class for generated C++ struct edges exposing typed field projections."""

    def _field[F: Scalar[Value]](self, field_name: str, field_type: type[ScalarFactory[F]]) -> F:
        field_vt = ValueType.plain(field_type.type_name())
        node = FieldAccess(
            source=self._endpoint,
            field_name=field_name,
            field_type=field_vt,
        )
        node_id = self._graph.add_node(node)
        return field_type._make_value(
            OutputRef(node_id=node_id, port="field"), self._graph, value_type=field_vt
        )


def _endpoint_key(ref: Endpoint) -> tuple[int, str]:
    return (-1, ref.name) if isinstance(ref, ExternalRef) else (ref.node_id, ref.port)


def order[S: Edge[Value]](a: S, b: S) -> tuple[S, S]:
    """Order commutative operands by payload, keeping ties in caller order."""
    a_key = _endpoint_key(a._to_data)
    b_key = _endpoint_key(b._to_data)
    return (b, a) if b_key < a_key else (a, b)


def output_scalar[S: Scalar[Value]](
    graph: Graph,
    node_id: int,
    port: str,
    scalar_type: type[ScalarFactory[S]],
    *,
    value_type: ValueType | None = None,
) -> S:
    """Wrap a node output port as a typed scalar handle."""
    ref = OutputRef(node_id=node_id, port=port)
    return scalar_type._make_value(ref, graph, value_type=value_type)


def event_scalar[E: Scalar[Event]](
    graph: Graph,
    node_id: int,
    port: str,
    scalar_type: type[EventScalarFactory[E]],
    *,
    value_type: ValueType | None = None,
) -> E:
    """Wrap a node event output port as an event-linked scalar handle."""
    out_ref = OutputRef(node_id=node_id, port=port)
    ev_ref = EventRef(trigger=out_ref, data=out_ref)
    return scalar_type._make_event(ev_ref, graph, value_type=value_type)
