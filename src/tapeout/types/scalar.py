"""Open-set Scalar[L], StructValue[L], and factory Protocols for generated types.

Core ``tapeout`` intentionally defines NO hardcoded domain or primitive scalar types
(no built-in ``F64``/``F32``/``Bool``/etc.). Types form an open set produced by codegen;
any generated ``Scalar`` subclass implementing ``_make_value`` / ``_make_event`` /
``_make_external`` gets first-class static typing with ``Graph.add_external``,
``Graph.add_external_tensor``, ``StructValue._field``, and ``NodeOutputs``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Generic, Protocol, Self

from typing_extensions import TypeVar

from tapeout.ir.nodes import FieldAccess
from tapeout.ir.refs import Endpoint, EventRef, ExternalRef, Link, OutputRef, data_of
from tapeout.ir.tags import Tags
from tapeout.registry.structural import ValueType
from tapeout.types.edge import Edge, make_linked_event_ref
from tapeout.types.links import Event, External, Value

if TYPE_CHECKING:
    from tapeout.ir.graph import Graph

L = TypeVar("L", covariant=True, bound=Value, default=Value)
_ValT = TypeVar("_ValT", covariant=True, bound="Scalar[Value]")
_EvT = TypeVar("_EvT", covariant=True, bound="Scalar[Event]")
_ExtT = TypeVar("_ExtT", covariant=True, bound="Edge[External]")


class ScalarFactory(Protocol[_ValT]):
    """Structural protocol satisfied by any generated ``Scalar`` class (open type set)."""

    @classmethod
    def type_name(cls) -> str: ...

    @classmethod
    def _make_value(
        cls,
        ref: Link,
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

    def __init__(
        self,
        ref: Link,
        graph: Graph,
        *,
        tags: Tags | None = None,
        value_type: ValueType | None = None,
    ) -> None:
        super().__init__(ref, graph, tags=tags)
        expected_family = type(self).type_name()
        known = graph.known_value_type(ref)
        if value_type is not None:
            if value_type.family != expected_family:
                raise TypeError(
                    f"value_type {value_type.format_display()!r} does not match "
                    f"scalar family {expected_family!r}"
                )
            if known is not None and known != value_type:
                raise TypeError(
                    f"value_type {value_type.format_display()!r} does not match "
                    f"backing graph type {known.format_display()!r}"
                )
            resolved = value_type
        elif known is not None:
            if known.family != expected_family:
                raise TypeError(
                    f"backing graph type {known.format_display()!r} does not match "
                    f"scalar family {expected_family!r}"
                )
            resolved = known
        else:
            resolved = ValueType.plain(expected_family)
        self._value_type: ValueType = resolved

    @classmethod
    def type_name(cls) -> str:
        return cls.__name__

    @property
    def value_type(self) -> ValueType:
        """Return the structured concrete ``ValueType`` carried by this edge."""
        return self._value_type

    @classmethod
    def _make_value(
        cls,
        ref: Link,
        graph: Graph,
        *,
        tags: Tags | None = None,
        value_type: ValueType | None = None,
    ) -> Scalar[Value]:
        return cls(ref, graph, tags=tags, value_type=value_type)

    @classmethod
    def _make_event(
        cls,
        ref: EventRef,
        graph: Graph,
        *,
        tags: Tags | None = None,
        value_type: ValueType | None = None,
    ) -> Scalar[Event]:
        return cls(ref, graph, tags=tags, value_type=value_type)  # type: ignore[return-value]

    def split(self) -> Self:
        return type(self)(self.ref, self._graph, value_type=self._value_type)

    def trigger_like(self, event_source: Edge[Event]) -> Scalar[Event]:
        """Attach ``event_source``'s trigger to this scalar's data."""
        linked_ref = make_linked_event_ref(self, event_source)
        return type(self)._make_event(
            linked_ref, self._graph, value_type=self._value_type
        )


class StructValue(Scalar[L], Generic[L]):
    """Base class for generated C++ struct edges exposing typed field projections."""

    def _field[F: Scalar[Value]](self, field_name: str, field_type: ScalarFactory[F]) -> F:
        field_vt = ValueType.plain(field_type.type_name())
        node = FieldAccess(
            source=data_of(self.ref),
            field_name=field_name,
            field_type=field_vt,
        )
        node_id = self._graph.add_node(node)
        return field_type._make_value(
            OutputRef(node_id=node_id, port="field"), self._graph, value_type=field_vt
        )


def _endpoint_key(ref: Endpoint) -> tuple[int, str]:
    return (-1, ref.name) if isinstance(ref, ExternalRef) else (ref.node_id, ref.port)


def _order_key(ref: Link) -> tuple[tuple[int, str], ...]:
    if isinstance(ref, EventRef):
        return _endpoint_key(ref.data), _endpoint_key(ref.trigger)
    return (_endpoint_key(ref),)


def order[S: Scalar[Value]](a: S, b: S) -> tuple[S, S]:
    """Order commutative operands by producer ID and port, breaking ties by trigger."""
    return (b, a) if _order_key(b.ref) < _order_key(a.ref) else (a, b)


def _resolve_scalar_output_type(
    graph: Graph,
    node_id: int,
    port: str,
    expected_family: str,
    value_type: ValueType | None,
) -> ValueType | None:
    known = graph.known_value_type(OutputRef(node_id=node_id, port=port))
    if value_type is not None:
        if value_type.family != expected_family:
            raise TypeError(
                f"value_type {value_type.format_display()!r} does not match "
                f"scalar family {expected_family!r}"
            )
        if known is not None and known != value_type:
            raise TypeError(
                f"value_type {value_type.format_display()!r} for node {node_id}.{port} "
                f"does not match backing graph type {known.format_display()!r}"
            )
        if known is None:
            graph.record_output_type(node_id, port, value_type)
        return value_type
    if known is not None and known.family != expected_family:
        raise TypeError(
            f"recorded output type {known.format_display()!r} for node {node_id}.{port} "
            f"does not match scalar family {expected_family!r}"
        )
    return known


def output_scalar[S: Scalar[Value]](
    graph: Graph,
    node_id: int,
    port: str,
    scalar_type: ScalarFactory[S],
    *,
    value_type: ValueType | None = None,
) -> S:
    """Wrap a node output port as a typed scalar handle."""
    ref = OutputRef(node_id=node_id, port=port)
    resolved = _resolve_scalar_output_type(
        graph, node_id, port, scalar_type.type_name(), value_type
    )
    if resolved is None:
        return scalar_type._make_value(ref, graph)
    return scalar_type._make_value(ref, graph, value_type=resolved)


def event_scalar[E: Scalar[Event]](
    graph: Graph,
    node_id: int,
    port: str,
    scalar_type: EventScalarFactory[E],
    *,
    value_type: ValueType | None = None,
) -> E:
    """Wrap a node event output port as an event-linked scalar handle."""
    out_ref = OutputRef(node_id=node_id, port=port)
    ev_ref = EventRef(trigger=out_ref, data=out_ref)
    resolved = _resolve_scalar_output_type(
        graph, node_id, port, scalar_type.type_name(), value_type
    )
    if resolved is None:
        return scalar_type._make_event(ev_ref, graph)
    return scalar_type._make_event(ev_ref, graph, value_type=resolved)
