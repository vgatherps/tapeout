"""Sample generated-style user types for tests (core tapeout has NO hardcoded scalar types)."""

from __future__ import annotations

from typing import Generic

from typing_extensions import TypeVar

from tapeout import (
    Event,
    EventEdge,
    EventRef,
    External,
    ExternalRef,
    Graph,
    Link,
    Scalar,
    StructValue,
    Value,
    make_linked_event_ref,
    resolve_graph,
)
from tapeout.ir.tags import Tags
from tapeout.registry.structural import ValueType

L = TypeVar("L", covariant=True, bound=Value, default=Value)


class Price(Scalar[L], Generic[L]):
    """Example user-defined domain scalar type (as emitted by codegen)."""

    @classmethod
    def _make_value(
        cls,
        ref: Link,
        graph: Graph,
        *,
        tags: Tags | None = None,
        value_type: ValueType | None = None,
    ) -> Price[Value]:
        return Price(ref, graph, tags=tags, value_type=value_type)

    @classmethod
    def _make_event(
        cls,
        ref: EventRef,
        graph: Graph,
        *,
        tags: Tags | None = None,
        value_type: ValueType | None = None,
    ) -> Price[Event]:
        return Price(ref, graph, tags=tags, value_type=value_type)

    @classmethod
    def _make_external(cls, name: str, graph: Graph) -> Price[External]:
        graph.declare_scalar_external(name, cls.type_name())
        ext = ExternalRef(name)
        return Price(EventRef(trigger=ext, data=ext), graph)

    def trigger_like(self, event_source: EventEdge) -> Price[Event]:
        return Price(make_linked_event_ref(self, event_source), self._graph)

    @classmethod
    def external(cls, name: str, *, graph: Graph | None = None) -> Price[External]:
        return cls._make_external(name, resolve_graph(graph))


class Tick(Scalar[L], Generic[L]):
    """Example user-defined event/unit scalar type (as emitted by codegen)."""

    @classmethod
    def _make_value(
        cls,
        ref: Link,
        graph: Graph,
        *,
        tags: Tags | None = None,
        value_type: ValueType | None = None,
    ) -> Tick[Value]:
        return Tick(ref, graph, tags=tags, value_type=value_type)

    @classmethod
    def _make_event(
        cls,
        ref: EventRef,
        graph: Graph,
        *,
        tags: Tags | None = None,
        value_type: ValueType | None = None,
    ) -> Tick[Event]:
        return Tick(ref, graph, tags=tags, value_type=value_type)

    @classmethod
    def _make_external(cls, name: str, graph: Graph) -> Tick[External]:
        graph.declare_scalar_external(name, cls.type_name())
        ext = ExternalRef(name)
        return Tick(EventRef(trigger=ext, data=ext), graph)

    def trigger_like(self, event_source: EventEdge) -> Tick[Event]:
        return Tick(make_linked_event_ref(self, event_source), self._graph)


class OrderBookLevel(StructValue[L], Generic[L]):
    """Example user-defined C++ struct type exposing typed field projections."""

    @classmethod
    def _make_value(
        cls,
        ref: Link,
        graph: Graph,
        *,
        tags: Tags | None = None,
        value_type: ValueType | None = None,
    ) -> OrderBookLevel[Value]:
        return OrderBookLevel(ref, graph, tags=tags, value_type=value_type)

    @classmethod
    def _make_event(
        cls,
        ref: EventRef,
        graph: Graph,
        *,
        tags: Tags | None = None,
        value_type: ValueType | None = None,
    ) -> OrderBookLevel[Event]:
        return OrderBookLevel(ref, graph, tags=tags, value_type=value_type)

    @classmethod
    def _make_external(cls, name: str, graph: Graph) -> OrderBookLevel[External]:
        graph.declare_scalar_external(name, cls.type_name())
        ext = ExternalRef(name)
        return OrderBookLevel(EventRef(trigger=ext, data=ext), graph)

    def trigger_like(self, event_source: EventEdge) -> OrderBookLevel[Event]:
        return OrderBookLevel(make_linked_event_ref(self, event_source), self._graph)

    @property
    def bid(self) -> Price:
        return self._field("bid", Price)

    @property
    def ask(self) -> Price:
        return self._field("ask", Price)
