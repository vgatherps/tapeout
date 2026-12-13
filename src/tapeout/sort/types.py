"""Core data structures for event-aware topological sorting."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import NewType

NodeId = NewType("NodeId", int)
EventId = NewType("EventId", int)
EdgeId = NewType("EdgeId", int)


class ExecutionClass(Enum):
    """How a node's compiled code behaves with respect to register state.

    Drives live-variable tracking and scheduler regime selection.
    """

    INLINE = "inline"
    OPAQUE_CALL = "opaque_call"


@dataclass(frozen=True, slots=True)
class ExecutionHints:
    """Execution hints for live-variable tracking, splitting, and frame classification.

    The safe default is real work (`OPAQUE_CALL`, `weight=1`, `materializes=True`): an
    unhinted node conservatively clobbers registers, counts toward continuation cuts, and
    keeps its enclosing frame legitimate.
    """

    execution_class: ExecutionClass = ExecutionClass.OPAQUE_CALL
    weight: int = 1
    materializes: bool = True

    @classmethod
    def inline(cls) -> ExecutionHints:
        """Hints for an inline (non-clobbering) weight-1 node."""
        return cls(
            execution_class=ExecutionClass.INLINE,
            weight=1,
            materializes=True,
        )

    @classmethod
    def synthetic(cls) -> ExecutionHints:
        """Hints for a synthetic ordering/marker node that does not materialize."""
        return cls(
            execution_class=ExecutionClass.INLINE,
            weight=0,
            materializes=False,
        )


@dataclass(frozen=True, slots=True)
class PlainNode:
    """Regular compute node subject to event-frame subsumption."""

    triggered_events: tuple[EventId, ...] = ()


@dataclass(frozen=True, slots=True)
class EventHandler:
    """Event handler forced directly into a frame of its own event."""

    event: EventId
    triggered_events: tuple[EventId, ...] = ()


type NodeType = PlainNode | EventHandler


@dataclass
class ExecutionGraph:
    """Mutable builder and container for an event-aware execution graph."""

    nodes: dict[NodeId, list[NodeId]] = field(default_factory=dict)
    events: dict[EventId, NodeId] = field(default_factory=dict)
    external_events: set[EventId] = field(default_factory=set)
    node_types: dict[NodeId, NodeType] = field(default_factory=dict)
    execution_hints: dict[NodeId, ExecutionHints] = field(default_factory=dict)
    edge_consumers: dict[NodeId, set[EdgeId]] = field(default_factory=dict)
    node_outputs: dict[NodeId, set[EdgeId]] = field(default_factory=dict)

    def add_node(self, node_id: NodeId, deps: Iterable[NodeId] = ()) -> None:
        """Add or replace a node and its dependency list (defaults to `PlainNode`)."""
        self.nodes[node_id] = list(deps)
        self.node_types.setdefault(node_id, PlainNode())

    def add_event(self, event_id: EventId, producer: NodeId) -> None:
        """Register the single producer node for an internal event."""
        self.events[event_id] = producer

    def add_external_event(self, event_id: EventId) -> None:
        """Register an external entry-point event (no producer node)."""
        self.external_events.add(event_id)

    def set_node_type(self, node_id: NodeId, node_type: NodeType) -> None:
        """Set the node classification (`PlainNode` or `EventHandler`)."""
        self.node_types[node_id] = node_type

    def set_hints(self, node_id: NodeId, hints: ExecutionHints) -> None:
        """Set execution hints for a node."""
        self.execution_hints[node_id] = hints

    def add_output_edge(self, node_id: NodeId, edge_id: EdgeId) -> None:
        """Record an output edge produced by `node_id`."""
        self.node_outputs.setdefault(node_id, set()).add(edge_id)

    def add_consumed_edge(self, node_id: NodeId, edge_id: EdgeId) -> None:
        """Record an input edge consumed by `node_id`."""
        self.edge_consumers.setdefault(node_id, set()).add(edge_id)


@dataclass(frozen=True, slots=True)
class CutContinuation:
    """Continuation cut marker (function split hint for codegen)."""


@dataclass(frozen=True, slots=True)
class NodeItem:
    """Execute a single node in the plan."""

    node_id: NodeId


@dataclass(frozen=True, slots=True)
class ExecutionFrame:
    """Conditional frame associated with an event."""

    event_id: EventId
    items: tuple[ExecutionItem, ...]

    def nodes(self) -> list[NodeId]:
        """Return direct nodes in this frame in order (excluding subframes)."""
        return [item.node_id for item in self.items if isinstance(item, NodeItem)]

    def subframes(self) -> list[ExecutionFrame]:
        """Return direct subframes in this frame in order."""
        return [item for item in self.items if isinstance(item, ExecutionFrame)]

    def find_subframe(self, event_id: EventId) -> ExecutionFrame | None:
        """Return the first direct subframe for `event_id`, if any."""
        for item in self.items:
            if isinstance(item, ExecutionFrame) and item.event_id == event_id:
                return item
        return None


type ExecutionItem = NodeItem | ExecutionFrame | CutContinuation


def nodes_in_execution_order(items: Sequence[ExecutionItem]) -> list[NodeId]:
    """Collect all `NodeId`s in execution order using an explicit stack."""
    out: list[NodeId] = []
    stack: list[Iterator[ExecutionItem]] = [iter(items)]
    while stack:
        item = next(stack[-1], None)
        if item is None:
            stack.pop()
            continue
        if isinstance(item, NodeItem):
            out.append(item.node_id)
        elif isinstance(item, ExecutionFrame):
            stack.append(iter(item.items))
    return out


@dataclass(frozen=True)
class ExecutionPlan:
    """Validated event-aware execution schedule produced by the topological sort."""

    root: tuple[ExecutionItem, ...]
    node_types: Mapping[NodeId, NodeType]
    events: Mapping[EventId, NodeId]
    external_events: frozenset[EventId]

    def all_nodes(self) -> list[NodeId]:
        """Return all scheduled `NodeId`s recursively in execution order."""
        return nodes_in_execution_order(self.root)

    def node_count(self) -> int:
        """Return the total number of scheduled nodes in the plan."""
        return len(self.all_nodes())

    def root_nodes(self) -> list[NodeId]:
        """Return direct root-level nodes in execution order."""
        return [item.node_id for item in self.root if isinstance(item, NodeItem)]

    def root_frames(self) -> list[ExecutionFrame]:
        """Return direct root-level event frames in execution order."""
        return [item for item in self.root if isinstance(item, ExecutionFrame)]

    def find_root_frame(self, event_id: EventId) -> ExecutionFrame | None:
        """Return the first root-level frame for `event_id`, if any."""
        for item in self.root:
            if isinstance(item, ExecutionFrame) and item.event_id == event_id:
                return item
        return None

    def validate(self, graph: ExecutionGraph) -> None:
        """Validate this plan against `graph` using the independent validator."""
        from tapeout.sort.validation import validate_plan

        validate_plan(self, graph)
