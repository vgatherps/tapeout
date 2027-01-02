"""Reachability indexing, forward closure, and graph restriction."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable
from collections.abc import Set as AbstractSet
from dataclasses import dataclass

from tapeout.sort.types import (
    EdgeId,
    EventHandler,
    EventId,
    ExecutionGraph,
    NodeId,
    NodeType,
    PlainNode,
)


@dataclass(frozen=True)
class ReachabilityIndex:
    """Deterministic adjacency index over an `ExecutionGraph`.

    Keys and adjacency lists are ordered in ascending ID order.
    """

    reverse_deps: dict[NodeId, list[NodeId]]
    event_handlers: dict[EventId, list[NodeId]]
    produced_events_by_node: dict[NodeId, list[EventId]]

    @classmethod
    def from_relations(
        cls,
        dependency_edges: Iterable[tuple[NodeId, NodeId]],
        event_handlers: Iterable[tuple[EventId, NodeId]],
        event_producers: Iterable[tuple[EventId, NodeId]],
    ) -> ReachabilityIndex:
        """Build a deterministic reachability index from raw relation triples."""
        raw_reverse: dict[NodeId, list[NodeId]] = {}
        for producer, consumer in dependency_edges:
            raw_reverse.setdefault(producer, []).append(consumer)
        reverse_deps = {
            producer: sorted(consumers)
            for producer, consumers in sorted(raw_reverse.items())
        }

        raw_handlers: dict[EventId, list[NodeId]] = {}
        for event_id, handler in event_handlers:
            raw_handlers.setdefault(event_id, []).append(handler)
        handlers_by_event = {
            event_id: sorted(handlers)
            for event_id, handlers in sorted(raw_handlers.items())
        }

        raw_produced: dict[NodeId, list[EventId]] = {}
        for event_id, producer in event_producers:
            raw_produced.setdefault(producer, []).append(event_id)
        produced_events_by_node = {
            producer: sorted(events)
            for producer, events in sorted(raw_produced.items())
        }

        return cls(
            reverse_deps=reverse_deps,
            event_handlers=handlers_by_event,
            produced_events_by_node=produced_events_by_node,
        )

    @classmethod
    def from_graph(cls, graph: ExecutionGraph) -> ReachabilityIndex:
        """Build a deterministic reachability index from an `ExecutionGraph`."""
        dependency_edges = (
            (dep, consumer)
            for consumer, deps in graph.nodes.items()
            for dep in deps
        )
        event_handlers = (
            (node_type.event, node_id)
            for node_id, node_type in graph.node_types.items()
            if isinstance(node_type, EventHandler)
        )
        event_producers = (
            (event_id, producer)
            for event_id, producer in graph.events.items()
        )
        return cls.from_relations(dependency_edges, event_handlers, event_producers)


def forward_closure(
    graph: ExecutionGraph,
    seed_events: Iterable[EventId] = (),
    *,
    seed_nodes: Iterable[NodeId] = (),
    index: ReachabilityIndex | None = None,
) -> set[NodeId]:
    """Compute forward reachability from handlers of `seed_events` and `seed_nodes`.

    Traverses `reverse_deps` into plain nodes and `produced_events_by_node ->
    event_handlers` for produced internal events. A data dependent that is itself an
    `EventHandler` is reached only through its event, matching Breadboard's
    `ForwardClosure`.
    """
    reach = index if index is not None else ReachabilityIndex.from_graph(graph)
    visited: set[NodeId] = set()
    queue: deque[NodeId] = deque()

    for event_id in seed_events:
        for handler in reach.event_handlers.get(event_id, ()):
            if handler not in visited:
                visited.add(handler)
                queue.append(handler)

    for node_id in seed_nodes:
        if node_id not in graph.nodes:
            raise ValueError(
                f"forward_closure: seed node {node_id} is not present in ExecutionGraph"
            )
        if node_id not in visited:
            visited.add(node_id)
            queue.append(node_id)

    while queue:
        node_id = queue.popleft()
        for dependent in reach.reverse_deps.get(node_id, ()):
            if isinstance(graph.node_types.get(dependent), EventHandler):
                continue
            if dependent not in visited:
                visited.add(dependent)
                queue.append(dependent)

        for produced_event in reach.produced_events_by_node.get(node_id, ()):
            for handler in reach.event_handlers.get(produced_event, ()):
                if handler not in visited:
                    visited.add(handler)
                    queue.append(handler)

    return visited


def restrict_to(graph: ExecutionGraph, keep: AbstractSet[NodeId]) -> ExecutionGraph:
    """Return a subgraph containing only nodes in `keep` and consistent metadata.

    - Retains only nodes in `keep` and their in-set dependencies.
    - Retains internal events whose producer is in `keep`, and external events that
      have at least one retained handler.
    - Filters `triggered_events` on retained nodes to retained events.
    - Rejects retained event handlers whose event is neither external nor produced by
      an in-set node.
    - Retains execution hints, outputs of kept nodes, and consumed edges that are
      produced by kept nodes.
    """
    out = ExecutionGraph()
    ordered_keep = sorted(keep)

    for node_id in ordered_keep:
        if node_id not in graph.nodes:
            raise ValueError(f"restrict_to: node {node_id} is not present in ExecutionGraph")
        out.nodes[node_id] = [dep for dep in graph.nodes[node_id] if dep in keep]

    for node_id, waits in graph.order_after.items():
        if node_id in keep:
            out.order_after[node_id] = waits.intersection(keep)

    out.events = {
        event_id: producer
        for event_id, producer in sorted(graph.events.items())
        if producer in keep
    }

    handler_events: set[EventId] = set()
    for node_id in ordered_keep:
        node_type = graph.node_types.get(node_id)
        if isinstance(node_type, EventHandler):
            handler_events.add(node_type.event)

    out.external_events = graph.external_events & handler_events
    valid_events: set[EventId] = set(out.events.keys()) | out.external_events

    for node_id in ordered_keep:
        node_type = graph.node_types.get(node_id)
        if node_type is None:
            raise ValueError(f"restrict_to: node {node_id} is missing node_type")
        restricted_type: NodeType
        if isinstance(node_type, PlainNode):
            restricted_type = PlainNode(
                triggered_events=tuple(
                    ev for ev in node_type.triggered_events if ev in valid_events
                )
            )
        else:
            if node_type.event not in valid_events:
                raise ValueError(
                    f"restrict_to: event handler {node_id} requires event {node_type.event}, "
                    "but no external event or in-set producer exists"
                )
            restricted_type = EventHandler(
                event=node_type.event,
                triggered_events=tuple(
                    ev for ev in node_type.triggered_events if ev in valid_events
                ),
            )
        out.node_types[node_id] = restricted_type

    for node_id in ordered_keep:
        if node_id in graph.execution_hints:
            out.execution_hints[node_id] = graph.execution_hints[node_id]

    kept_edges: set[EdgeId] = set()
    for node_id in ordered_keep:
        if node_id in graph.node_outputs:
            outputs = set(graph.node_outputs[node_id])
            out.node_outputs[node_id] = outputs
            kept_edges.update(outputs)

    for node_id in ordered_keep:
        if node_id in graph.edge_consumers:
            consumed = graph.edge_consumers[node_id] & kept_edges
            if consumed:
                out.edge_consumers[node_id] = consumed

    return out
