"""Unified Edge[L] base class and NodeOutputs container for multi-output nodes."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Generic, NoReturn, Self

from typing_extensions import TypeVar

from tapeout.ir.graph import resolve_graph
from tapeout.ir.refs import EventRef, ExternalRef, Link, data_node_id, data_of
from tapeout.ir.tags import Tags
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
            raise ValueError("cannot combine edges from different Graph instances")
    return g


def _resolve_value_type(
    graph: Graph, ref: Link | None, family: str, explicit: ValueType | None
) -> ValueType:
    """Resolve a scalar or tensor element against its payload before attaching tags."""
    known = graph.known_value_type(ref) if ref is not None else None
    if known is not None and explicit is not None and known != explicit:
        raise TypeError(
            f"value_type {str(explicit)!r} does not match backing graph type {str(known)!r}"
        )
    resolved = known or explicit or ValueType.plain(family)
    if resolved.family != family:
        raise TypeError(f"value type {str(resolved)!r} does not match scalar family {family!r}")
    return resolved


def make_linked_event_ref(target: Edge[Value], event_source: Edge[Event]) -> EventRef:
    """Validate ``event_source`` is an event on the same graph and build a linked ``EventRef``."""
    ensure_same_graph(target, event_source)
    src_ref = event_source.ref
    if isinstance(src_ref, EventRef):
        trigger = src_ref.trigger
    elif isinstance(src_ref, ExternalRef):
        trigger = src_ref
    else:
        raise TypeError(
            "trigger_like() requires an event or external edge, got an untriggered OutputRef"
        )
    return EventRef(trigger=trigger, data=data_of(target.ref))


class Edge(ABC, Generic[L]):
    """Unified base class for every typed edge in a Tapeout graph.

    Shared by ``Scalar[L]``, ``StructValue[L]``, and ``Tensor[Elem, Shape, L]`` with zero
    duplication of tagging, unique naming, splitting, or ambient-graph validation.
    """

    def __init__(self, ref: Link | None, graph: Graph, *, tags: Tags | None = None) -> None:
        resolve_graph(graph)
        self._ref: Link | None = ref
        self._graph: Graph = graph
        if tags is not None:
            self._tags: Tags = tags
        elif ref is not None:
            node_id = data_node_id(ref)
            if node_id is not None:
                ns_tags = graph.current_namespace_tags()
                self._tags = graph.node_state(node_id).tag_set.new_tags(ns_tags)
            else:
                self._tags = Tags()
        else:
            self._tags = Tags(graph.current_namespace_tags())

    def __bool__(self) -> NoReturn:
        raise TypeError(EDGE_HAS_NO_TRUTH_VALUE)

    def __eq__(self, other: object) -> NoReturn:
        raise TypeError(EDGE_HAS_NO_EQUALITY)

    def __ne__(self, other: object) -> NoReturn:
        raise TypeError(EDGE_HAS_NO_EQUALITY)

    @property
    def ref(self) -> Link:
        if self._ref is None:
            raise RuntimeError("Edge has no materialized ref yet; call materialize() first")
        return self._ref

    @property
    def graph(self) -> Graph:
        return self._graph

    @property
    def is_event(self) -> bool:
        """True if this edge carries a trigger (event output, trigger_like, or external)."""
        return isinstance(self._ref, (EventRef, ExternalRef))

    @property
    def is_external(self) -> bool:
        """True if this edge refers directly to a graph external input."""
        if isinstance(self._ref, ExternalRef):
            return True
        return (
            isinstance(self._ref, EventRef)
            and isinstance(self._ref.trigger, ExternalRef)
            and self._ref.trigger == self._ref.data
        )

    @classmethod
    @abstractmethod
    def type_name(cls) -> str:
        """Canonical registry type name (e.g. 'F64', 'Price', 'Tensor')."""

    @abstractmethod
    def split(self) -> Self:
        """Create a fresh handle to the same underlying edge with independent Tags."""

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
        node_id = data_node_id(self.ref)
        if node_id is None:
            raise ValueError("cannot assign unique_name() to an external input")
        self._graph.register_unique_name(node_id, name, handle=self)
        return self

    def get_unique_names(self) -> tuple[str, ...]:
        """Return all unique names registered on this edge's producing node."""
        node_id = data_node_id(self._ref) if self._ref is not None else None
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
        self._port_shapes: dict[str, tuple[int, ...]] = port_shapes or {}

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

    def _cached_scalar[S: Scalar[Value]](self, port: str, scalar_type: ScalarFactory[S]) -> S:
        cached: S | None = self._port_cache.get(port)
        if cached is not None:
            return cached
        from tapeout.ir.refs import OutputRef

        ref = OutputRef(node_id=self._node_id, port=port)
        handle = scalar_type._make_value(ref, self._graph, tags=self._tags)
        self._port_cache[port] = handle
        return handle

    def _cached_event_scalar[E: Scalar[Event]](
        self, port: str, scalar_type: EventScalarFactory[E]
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

    def _cached_tensor[S: Scalar[Value]](
        self, port: str, element_type: ScalarFactory[S]
    ) -> Tensor[S]:
        cached: Tensor[S] | None = self._port_cache.get(port)
        if cached is not None:
            return cached
        from tapeout.ir.nodes import TensorSpec
        from tapeout.ir.refs import OutputRef
        from tapeout.types.tensor import Tensor

        shape = self._port_shapes[port]
        handle = Tensor(
            element_type,
            self._graph,
            spec=TensorSpec(ref=OutputRef(node_id=self._node_id, port=port), shape=shape),
            tags=self._tags,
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
