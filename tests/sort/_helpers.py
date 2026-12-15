"""Shared test helpers and fluent graph builder for `tests/sort`."""

from __future__ import annotations

from collections.abc import Sequence

from tapeout.sort import (
    CutConfig,
    CutContinuation,
    EdgeId,
    EventHandler,
    EventId,
    ExecutionFrame,
    ExecutionGraph,
    ExecutionHints,
    ExecutionItem,
    ExecutionPlan,
    FifoScheduler,
    NodeId,
    NodeItem,
    PlainNode,
    topological_sort_with_scheduler,
)


def n(i: int) -> NodeId:
    """Wrap an integer as a `NodeId`."""
    return NodeId(i)


def e(i: int) -> EventId:
    """Wrap an integer as an `EventId`."""
    return EventId(i)


def edge(i: int) -> EdgeId:
    """Wrap an integer as an `EdgeId`."""
    return EdgeId(i)


def render(items: Sequence[ExecutionItem]) -> str:
    """Render plan items into compact canonical text (`N1 E2{N3} CUT`)."""
    parts: list[str] = []
    for item in items:
        if isinstance(item, NodeItem):
            parts.append(f"N{item.node_id}")
        elif isinstance(item, ExecutionFrame):
            parts.append(f"E{item.event_id}{{{render(item.items)}}}")
        else:
            parts.append("CUT")
    return " ".join(parts)


def count_cuts(items: Sequence[ExecutionItem]) -> int:
    """Count all `CutContinuation` markers recursively across `items`."""
    total = 0
    for item in items:
        if isinstance(item, CutContinuation):
            total += 1
        elif isinstance(item, ExecutionFrame):
            total += count_cuts(item.items)
    return total


def max_frame_depth(items: Sequence[ExecutionItem]) -> int:
    """Return the maximum nesting depth of `ExecutionFrame`s in `items`."""
    best = 0
    stack: list[tuple[Sequence[ExecutionItem], int]] = [(items, 0)]
    while stack:
        seq, depth = stack.pop()
        if depth > best:
            best = depth
        for item in seq:
            if isinstance(item, ExecutionFrame):
                stack.append((item.items, depth + 1))
    return best


class GraphBuilder:
    """Fluent test graph builder mirroring Breadboard's test DSL."""

    def __init__(self) -> None:
        self.graph = ExecutionGraph()

    def node(self, node_id: int, deps: Sequence[int] = ()) -> GraphBuilder:
        self.graph.add_node(n(node_id), [n(d) for d in deps])
        return self

    def event_handler(
        self,
        node_id: int,
        event_id: int,
        deps: Sequence[int] = (),
    ) -> GraphBuilder:
        self.graph.add_node(n(node_id), [n(d) for d in deps])
        self.graph.set_node_type(n(node_id), EventHandler(event=e(event_id)))
        return self

    def event(self, event_id: int, producer_id: int) -> GraphBuilder:
        ev = e(event_id)
        prod = n(producer_id)
        self.graph.add_event(ev, prod)
        existing = self.graph.node_types.get(prod)
        if isinstance(existing, EventHandler):
            self.graph.set_node_type(
                prod,
                EventHandler(
                    event=existing.event,
                    triggered_events=(*existing.triggered_events, ev),
                ),
            )
        elif isinstance(existing, PlainNode):
            self.graph.set_node_type(
                prod,
                PlainNode(triggered_events=(*existing.triggered_events, ev)),
            )
        else:
            self.graph.set_node_type(prod, PlainNode(triggered_events=(ev,)))
        return self

    def external_event(self, event_id: int) -> GraphBuilder:
        self.graph.add_external_event(e(event_id))
        return self

    def hints(self, node_id: int, hints: ExecutionHints) -> GraphBuilder:
        self.graph.set_hints(n(node_id), hints)
        return self

    def build(self) -> ExecutionGraph:
        return self.graph

    def sort(self, cut_config: CutConfig | None = None) -> ExecutionPlan:
        return topological_sort_with_scheduler(
            self.graph,
            FifoScheduler(),
            cut_config=cut_config if cut_config is not None else CutConfig(),
        )
