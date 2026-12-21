"""Sample generated-style user types for tests (core tapeout has NO hardcoded scalar types)."""

from __future__ import annotations

from typing import Generic, Unpack, overload

from typing_extensions import TypeVar

from tapeout import (
    Endpoint,
    Event,
    EventEdge,
    EventRef,
    External,
    Graph,
    Link,
    Scalar,
    StructValue,
    Value,
    resolve_graph,
)
from tapeout.types.scalar import _ScalarOptions, _ScalarSource

L = TypeVar("L", covariant=True, bound=Value, default=Value)


class Price(Scalar[L], Generic[L]):
    @overload
    def __init__(
        self: Price[Event], ref: EventRef, graph: Graph, **opts: Unpack[_ScalarOptions]
    ) -> None: ...

    @overload
    def __init__(
        self: Price[Value], ref: Endpoint, graph: Graph, **opts: Unpack[_ScalarOptions]
    ) -> None: ...

    @overload
    def __init__(
        self, ref: _ScalarSource[L], graph: Graph, **opts: Unpack[_ScalarOptions]
    ) -> None: ...

    def __init__(
        self: Price[Value],
        ref: Link | _ScalarSource[Value],
        graph: Graph,
        **opts: Unpack[_ScalarOptions],
    ) -> None:
        super().__init__(_ScalarSource.from_ref(ref), graph, **opts)

    @classmethod
    def _make_value(
        cls, ref: Endpoint, graph: Graph, **opts: Unpack[_ScalarOptions]
    ) -> Price[Value]:
        return Price(ref, graph, **opts)

    @classmethod
    def _make_event(
        cls, ref: EventRef, graph: Graph, **opts: Unpack[_ScalarOptions]
    ) -> Price[Event]:
        return Price(ref, graph, **opts)

    @classmethod
    def _make_external(cls, name: str, graph: Graph) -> Price[External]:
        return Price(_ScalarSource.declare(graph, name, cls.type_name()), graph)

    @overload
    def split(self: Price[Event]) -> Price[Event]: ...

    @overload
    def split(self) -> Price[Value]: ...

    def split(self) -> Price[Value]:
        return Price(self._split_source(), self._graph, value_type=self._value_type)

    def trigger_like(self, event_source: EventEdge) -> Price[Event]:
        return Price(
            self._linked_source(event_source), self._graph, value_type=self._value_type
        )

    @classmethod
    def external(cls, name: str, *, graph: Graph | None = None) -> Price[External]:
        return cls._make_external(name, resolve_graph(graph))


class Tick(Scalar[L], Generic[L]):
    @overload
    def __init__(
        self: Tick[Event], ref: EventRef, graph: Graph, **opts: Unpack[_ScalarOptions]
    ) -> None: ...

    @overload
    def __init__(
        self: Tick[Value], ref: Endpoint, graph: Graph, **opts: Unpack[_ScalarOptions]
    ) -> None: ...

    @overload
    def __init__(
        self, ref: _ScalarSource[L], graph: Graph, **opts: Unpack[_ScalarOptions]
    ) -> None: ...

    def __init__(
        self: Tick[Value],
        ref: Link | _ScalarSource[Value],
        graph: Graph,
        **opts: Unpack[_ScalarOptions],
    ) -> None:
        super().__init__(_ScalarSource.from_ref(ref), graph, **opts)

    @classmethod
    def _make_value(
        cls, ref: Endpoint, graph: Graph, **opts: Unpack[_ScalarOptions]
    ) -> Tick[Value]:
        return Tick(ref, graph, **opts)

    @classmethod
    def _make_event(
        cls, ref: EventRef, graph: Graph, **opts: Unpack[_ScalarOptions]
    ) -> Tick[Event]:
        return Tick(ref, graph, **opts)

    @classmethod
    def _make_external(cls, name: str, graph: Graph) -> Tick[External]:
        return Tick(_ScalarSource.declare(graph, name, cls.type_name()), graph)

    @overload
    def split(self: Tick[Event]) -> Tick[Event]: ...

    @overload
    def split(self) -> Tick[Value]: ...

    def split(self) -> Tick[Value]:
        return Tick(self._split_source(), self._graph, value_type=self._value_type)

    def trigger_like(self, event_source: EventEdge) -> Tick[Event]:
        return Tick(
            self._linked_source(event_source), self._graph, value_type=self._value_type
        )


class OrderBookLevel(StructValue[L], Generic[L]):
    @overload
    def __init__(
        self: OrderBookLevel[Event], ref: EventRef, graph: Graph, **opts: Unpack[_ScalarOptions]
    ) -> None: ...

    @overload
    def __init__(
        self: OrderBookLevel[Value], ref: Endpoint, graph: Graph, **opts: Unpack[_ScalarOptions]
    ) -> None: ...

    @overload
    def __init__(
        self, ref: _ScalarSource[L], graph: Graph, **opts: Unpack[_ScalarOptions]
    ) -> None: ...

    def __init__(
        self: OrderBookLevel[Value],
        ref: Link | _ScalarSource[Value],
        graph: Graph,
        **opts: Unpack[_ScalarOptions],
    ) -> None:
        super().__init__(_ScalarSource.from_ref(ref), graph, **opts)

    @classmethod
    def _make_value(
        cls, ref: Endpoint, graph: Graph, **opts: Unpack[_ScalarOptions]
    ) -> OrderBookLevel[Value]:
        return OrderBookLevel(ref, graph, **opts)

    @classmethod
    def _make_event(
        cls, ref: EventRef, graph: Graph, **opts: Unpack[_ScalarOptions]
    ) -> OrderBookLevel[Event]:
        return OrderBookLevel(ref, graph, **opts)

    @classmethod
    def _make_external(cls, name: str, graph: Graph) -> OrderBookLevel[External]:
        return OrderBookLevel(_ScalarSource.declare(graph, name, cls.type_name()), graph)

    @overload
    def split(self: OrderBookLevel[Event]) -> OrderBookLevel[Event]: ...

    @overload
    def split(self) -> OrderBookLevel[Value]: ...

    def split(self) -> OrderBookLevel[Value]:
        return OrderBookLevel(self._split_source(), self._graph, value_type=self._value_type)

    def trigger_like(self, event_source: EventEdge) -> OrderBookLevel[Event]:
        return OrderBookLevel(
            self._linked_source(event_source), self._graph, value_type=self._value_type
        )

    @property
    def bid(self) -> Price:
        return self._field("bid", Price)

    @property
    def ask(self) -> Price:
        return self._field("ask", Price)
