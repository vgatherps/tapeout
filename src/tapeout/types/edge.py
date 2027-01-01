"""Unified Edge[L] base class and NodeOutputs container for multi-output nodes."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Final, Generic, NoReturn, Self, overload

from typing_extensions import TypeVar

from tapeout.ir.graph import _GraphMismatch, resolve_graph
from tapeout.ir.refs import Endpoint, EventRef, Link, data_node_id
from tapeout.ir.tags import Tags, TagSet
from tapeout.registry.structural import ValueType
from tapeout.types.links import Event, External, Value

if TYPE_CHECKING:
    from tapeout.ir.graph import Graph
    from tapeout.types.scalar import EventScalarFactory, Scalar, ScalarFactory
    from tapeout.types.tensor import Tensor

L = TypeVar("L", covariant=True, bound=Value, default=Value)

EDGE_HAS_NO_TRUTH_VALUE = (
    "An edge has no value while the graph is built, so it has no truth value: "
    "`if edge:`, `a and b`, `a or b`, or `not a` would choose one branch for every call. "
    "Build the choice into the graph instead (e.g. bitwise `&`/`|`/`~` or `.select(...)`)."
)

EDGE_HAS_NO_EQUALITY = (
    "An edge has no value while the graph is built, so `==` and `!=` are disallowed "
    "(comparing handles as Python bools silently breaks graph logic). "
    "Use `a is b` / `a.ref == b.ref` for handle identity, or an explicit graph equality node."
)


def ensure_same_graph(*edges: Edge[Value]) -> Graph:
    """Verify all edges belong to the same Graph (and match any active ambient Graph)."""
    if not edges:
        raise ValueError("expected at least one Edge")
    g = resolve_graph(edges[0].graph)
    for edge in edges[1:]:
        if edge.graph is not g:
            raise _GraphMismatch("cannot combine edges from different Graph instances")
    return g


def _resolve_value_type(
    graph: Graph, ref: Endpoint, family: str, explicit: ValueType | None
) -> ValueType:
    """Resolve a scalar or tensor element against its payload before attaching tags."""
    known = graph.known_value_type(ref)
    if known is not None and explicit is not None and known != explicit:
        raise TypeError(
            f"value_type {str(explicit)!r} does not match backing graph type {str(known)!r}"
        )
    resolved = known or explicit or ValueType.plain(family)
    if resolved.family != family:
        raise TypeError(f"value type {str(resolved)!r} does not match scalar family {family!r}")
    return resolved


class Edge(ABC, Generic[L]):
    """Unified base class for every typed edge in a Tapeout graph.

    Scalar and tensor constructors validate the graph and payload before attaching tags here.
    """

    def __init__(
        self, binding: L, graph: Graph, data: Endpoint | TagSet, *, tags: Tags | None = None
    ) -> None:
        self._binding: Final[L] = binding
        self._graph: Graph = graph
        if tags is not None:
            self._tags: Tags = tags
        elif isinstance(data, TagSet):
            self._tags = data.new_tags(graph.current_namespace_tags())
        else:
            node_id = data_node_id(data)
            if node_id is not None:
                ns_tags = graph.current_namespace_tags()
                self._tags = graph.node_state(node_id).tag_set.new_tags(ns_tags)
            else:
                self._tags = Tags()

    def __bool__(self) -> NoReturn:
        raise TypeError(EDGE_HAS_NO_TRUTH_VALUE)

    def __eq__(self, other: object) -> NoReturn:
        raise TypeError(EDGE_HAS_NO_EQUALITY)

    def __ne__(self, other: object) -> NoReturn:
        raise TypeError(EDGE_HAS_NO_EQUALITY)

    @property
    @abstractmethod
    def _to_data(self) -> Endpoint:
        """Return the payload, materializing it if necessary."""

    @property
    def ref(self) -> Link:
        return self._binding._link(self._to_data)

    def _to_event_ref(self: Edge[Event]) -> EventRef:
        return self._binding._link(self._to_data)

    def _require_event(self, context: str) -> Event:
        if not isinstance(self._binding, Event):
            raise TypeError(f"{context} requires an event or external edge")
        return self._binding

    def _linked_binding(self, source: Edge[Event]) -> Event:
        ensure_same_graph(self, source)
        return Event(source._require_event("trigger_like()").trigger)

    def _split_binding(self) -> Value:
        if isinstance(self._binding, External):
            return Event(self._binding.trigger)
        return self._binding

    @property
    def graph(self) -> Graph:
        return self._graph

    @property
    def is_event(self) -> bool:
        """True if this edge carries a trigger (event output, trigger_like, or external)."""
        return isinstance(self._binding, Event)

    @property
    def is_external(self) -> bool:
        """True if this edge refers directly to a graph external input."""
        return isinstance(self._binding, External)

    @classmethod
    @abstractmethod
    def type_name(cls) -> str:
        """Canonical registry type name (e.g. 'F64', 'Price', 'Tensor')."""

    @overload
    def split(self: Edge[Event]) -> Edge[Event]: ...

    @overload
    def split(self) -> Edge[Value]: ...

    @abstractmethod
    def split(self) -> Edge[Value]:
        """Keep the payload and any trigger, but not tags or group membership."""

    def tag(self, name: str) -> Self:
        """Attach a tag to this reference (fluent)."""
        if not name:
            raise ValueError("tag name must be non-empty")
        self._tags.add(name)
        return self

    def has_tag(self, name: str) -> bool:
        return self._tags.has(name)

    def get_tags(self) -> frozenset[str]:
        return self._tags.snapshot()

    def unique_name(self, name: str) -> Self:
        """Attach a globally unique name to the producing node and register this handle."""
        node_id = data_node_id(self._to_data)
        if node_id is None:
            raise ValueError("cannot assign unique_name() to an external input")
        self._graph.register_unique_name(node_id, name, handle=self)
        return self

    def get_unique_names(self) -> tuple[str, ...]:
        """Return all unique names registered on this edge's producing node."""
        node_id = data_node_id(self._to_data)
        if node_id is None:
            return ()
        return self._graph.unique_names_for_node(node_id)

    def has_unique_name(self, name: str) -> bool:
        return name in self.get_unique_names()


EventEdge = Edge[Event]
ExternalEdge = Edge[External]


class NodeOutputs:
    """Base handle returned by multi-output node factories.

    Subclasses expose cached typed output properties while inheriting node-level ``tag()``,
    ``has_tag()``, ``get_tags()``, ``unique_name()``, and the ``__bool__`` truthiness guard.
    """

    def __init__(
        self,
        graph: Graph,
        node_id: int,
        *,
        port_shapes: dict[str, tuple[int, ...]] | None = None,
    ) -> None:
        resolve_graph(graph)
        self._graph: Graph = graph
        self._node_id: int = node_id
        ns_tags = graph.current_namespace_tags()
        self._tags: Tags = graph.node_state(node_id).tag_set.new_tags(ns_tags)
        self._port_cache: dict[str, Any] = {}
        self._port_shapes = port_shapes

    def __bool__(self) -> NoReturn:
        raise TypeError(EDGE_HAS_NO_TRUTH_VALUE)

    def __eq__(self, other: object) -> NoReturn:
        raise TypeError(EDGE_HAS_NO_EQUALITY)

    def __ne__(self, other: object) -> NoReturn:
        raise TypeError(EDGE_HAS_NO_EQUALITY)

    @property
    def graph(self) -> Graph:
        return self._graph

    @property
    def node_id(self) -> int:
        return self._node_id

    def _cached_scalar[S: Scalar[Value]](
        self, port: str, scalar_type: type[ScalarFactory[S]]
    ) -> S:
        cached: S | None = self._port_cache.get(port)
        if cached is not None:
            return cached
        from tapeout.ir.refs import OutputRef

        ref = OutputRef(node_id=self._node_id, port=port)
        handle = scalar_type._make_value(ref, self._graph, tags=self._tags)
        self._port_cache[port] = handle
        return handle

    def _cached_event_scalar[E: Scalar[Event]](
        self, port: str, scalar_type: type[EventScalarFactory[E]]
    ) -> E:
        cached: E | None = self._port_cache.get(port)
        if cached is not None:
            return cached
        from tapeout.ir.refs import OutputRef

        out_ref = OutputRef(node_id=self._node_id, port=port)
        ev_ref = EventRef(trigger=out_ref, data=out_ref)
        handle = scalar_type._make_event(ev_ref, self._graph, tags=self._tags)
        self._port_cache[port] = handle
        return handle

    def _cached_tensor[S: Scalar[Value], D: tuple[int, ...]](
        self, port: str, element_type: type[ScalarFactory[S]], shape: D
    ) -> Tensor[S, D]:
        cached: Tensor[S, D] | None = self._port_cache.get(port)
        if cached is not None:
            return cached
        from tapeout.ir.nodes import TensorSpec
        from tapeout.ir.refs import OutputRef
        from tapeout.types.tensor import Tensor

        handle: Tensor[S, D] = Tensor(
            element_type,
            self._graph,
            spec=TensorSpec(ref=OutputRef(node_id=self._node_id, port=port), shape=shape),
            tags=self._tags,
        )
        self._port_cache[port] = handle
        return handle

    def _cached_event_tensor[S: Scalar[Value], D: tuple[int, ...]](
        self, port: str, element_type: type[ScalarFactory[S]], shape: D
    ) -> Tensor[S, D, Event]:
        cached: Tensor[S, D, Event] | None = self._port_cache.get(port)
        if cached is not None:
            return cached
        from tapeout.types.tensor import event_tensor

        handle = event_tensor(
            self._graph, self._node_id, port, element_type, shape, tags=self._tags
        )
        self._port_cache[port] = handle
        return handle

    def tag(self, name: str) -> Self:
        if not name:
            raise ValueError("tag name must be non-empty")
        self._tags.add(name)
        return self

    def has_tag(self, name: str) -> bool:
        return self._tags.has(name)

    def get_tags(self) -> frozenset[str]:
        return self._tags.snapshot()

    def unique_name(self, name: str) -> Self:
        self._graph.register_unique_name(self._node_id, name, handle=self)
        return self

    def get_unique_names(self) -> tuple[str, ...]:
        return self._graph.unique_names_for_node(self._node_id)

    def has_unique_name(self, name: str) -> bool:
        return name in self.get_unique_names()
