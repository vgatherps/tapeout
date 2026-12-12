"""Per-method AccessTable and CallGraph lowering + top-level prepare_graph entry point."""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from types import MappingProxyType

from tapeout.ir.graph import Graph
from tapeout.ir.nodes import (
    FieldAccess,
    GraphNode,
    NodeCall,
    TensorGather,
    TensorIndex,
    TensorReshape,
    TensorSlice,
    TensorTranspose,
)
from tapeout.ir.refs import EventRef, ExternalRef, OutputRef, data_of
from tapeout.prep.access_table import (
    AccessTable,
    CallId,
    CallKind,
    DataEdge,
    EventEdge,
    MethodAccess,
)
from tapeout.prep.dce import CompactedGraph, eliminate_dead_nodes
from tapeout.prep.errors import GraphValidationError
from tapeout.prep.registry import MethodDef, NodeRegistry
from tapeout.prep.snapshot import GraphSnapshot, snapshot_from_graph
from tapeout.prep.validator import iter_node_links, validate_graph

_EVENT_PORT_KINDS: frozenset[str] = frozenset({"event", "tensor_event"})


@dataclass(frozen=True)
class PreparedGraph:
    """Fully prepared graph with dense AccessTable, runtime call DAG, and event metadata."""

    compacted: CompactedGraph
    access_table: AccessTable
    call_deps: Mapping[CallId, tuple[CallId, ...]]
    event_producers: Mapping[OutputRef, CallId]
    external_events: frozenset[ExternalRef]
    trigger_group_seeds: Mapping[str, tuple[ExternalRef, ...]]

    def __post_init__(self) -> None:
        object.__setattr__(self, "call_deps", MappingProxyType(dict(self.call_deps)))
        object.__setattr__(
            self, "event_producers", MappingProxyType(dict(self.event_producers))
        )
        object.__setattr__(
            self, "trigger_group_seeds", MappingProxyType(dict(self.trigger_group_seeds))
        )


def _direct_transparent_sources(node: GraphNode) -> tuple[DataEdge, ...]:
    if isinstance(node, FieldAccess):
        return (data_of(node.source),)
    if isinstance(node, (TensorIndex, TensorSlice, TensorReshape, TensorTranspose)):
        return (data_of(node.source.ref),)
    if isinstance(node, TensorGather):
        return tuple(data_of(src) for src in node.sources)
    return ()


def _build_transparent_resolver(
    nodes: tuple[GraphNode, ...],
) -> Callable[[DataEdge], tuple[DataEdge, ...]]:
    """Return a memoized O(V+E), stack-safe resolver for transparent intermediate nodes."""
    memo: dict[int, tuple[DataEdge, ...]] = {}

    def resolve_transparent_node(start_id: int) -> tuple[DataEdge, ...]:
        if start_id in memo:
            return memo[start_id]

        stack: list[tuple[int, bool]] = [(start_id, False)]
        while stack:
            nid, expanded = stack.pop()
            if nid in memo:
                continue
            node = nodes[nid]
            if isinstance(node, NodeCall):
                continue
            if not expanded:
                stack.append((nid, True))
                for src in _direct_transparent_sources(node):
                    if (
                        isinstance(src, OutputRef)
                        and src.node_id not in memo
                        and not isinstance(nodes[src.node_id], NodeCall)
                    ):
                        stack.append((src.node_id, False))
            else:
                resolved: list[DataEdge] = []
                seen: set[DataEdge] = set()
                for src in _direct_transparent_sources(node):
                    sub_edges: tuple[DataEdge, ...]
                    if isinstance(src, OutputRef) and not isinstance(
                        nodes[src.node_id], NodeCall
                    ):
                        sub_edges = memo[src.node_id]
                    else:
                        sub_edges = (src,)
                    for edge in sub_edges:
                        if edge not in seen:
                            seen.add(edge)
                            resolved.append(edge)
                memo[nid] = tuple(resolved)

        return memo[start_id]

    def resolve_edge(edge: DataEdge) -> tuple[DataEdge, ...]:
        if isinstance(edge, OutputRef) and not isinstance(nodes[edge.node_id], NodeCall):
            return resolve_transparent_node(edge.node_id)
        return (edge,)

    return resolve_edge


def _collect_method_reads(
    node: NodeCall,
    method: MethodDef,
    resolve_edge: Callable[[DataEdge], tuple[DataEdge, ...]],
) -> tuple[DataEdge, ...]:
    """Collect exact per-method data reads, expanding aggregates and transparent views."""
    inputs_map = dict(node.inputs)
    tensor_inputs_map = dict(node.tensor_inputs)
    agg_inputs_map = dict(node.aggregate_inputs)
    agg_tensor_map = dict(node.aggregate_tensor_inputs)
    events_map = dict(node.events)
    tensor_events_map = dict(node.tensor_events)

    reads: list[DataEdge] = []
    seen: set[DataEdge] = set()

    def add_edge(raw_edge: DataEdge) -> None:
        for resolved in resolve_edge(raw_edge):
            if resolved not in seen:
                seen.add(resolved)
                reads.append(resolved)

    for port in method.ports:
        if port.access != "read" or port.kind == "param":
            continue
        if port.kind == "scalar":
            link = inputs_map.get(port.name)
            if link is not None:
                add_edge(data_of(link))
        elif port.kind == "tensor":
            tspec = tensor_inputs_map.get(port.name)
            if tspec is not None:
                add_edge(data_of(tspec.ref))
        elif port.kind == "event":
            ev = events_map.get(port.name)
            if ev is not None:
                add_edge(data_of(ev))
        elif port.kind == "tensor_event":
            tev = tensor_events_map.get(port.name)
            if tev is not None:
                add_edge(data_of(tev.ref))
        elif port.kind == "aggregate":
            links = agg_inputs_map.get(port.name)
            if links is not None:
                for agg_link in links:
                    add_edge(data_of(agg_link))
        elif port.kind == "aggregate_tensor":
            tspecs = agg_tensor_map.get(port.name)
            if tspecs is not None:
                for agg_tspec in tspecs:
                    add_edge(data_of(agg_tspec.ref))

    return tuple(reads)


def _collect_method_writes(
    graph_node_id: int,
    method: MethodDef,
) -> tuple[tuple[OutputRef, ...], tuple[OutputRef, ...]]:
    writes: list[OutputRef] = []
    event_writes: list[OutputRef] = []
    for port in method.ports:
        if port.access != "write":
            continue
        ref = OutputRef(node_id=graph_node_id, port=port.name)
        writes.append(ref)
        if port.kind in _EVENT_PORT_KINDS:
            event_writes.append(ref)
    return tuple(writes), tuple(event_writes)


def build_access_table_and_call_graph(compacted: CompactedGraph) -> PreparedGraph:
    """Lower a ``CompactedGraph`` into a per-method ``AccessTable`` and runtime call DAG."""
    snapshot = compacted.snapshot
    registry = compacted.registry
    nodes = snapshot.nodes
    resolve_edge = _build_transparent_resolver(nodes)

    calls: list[MethodAccess] = []
    node_handler_ids: dict[int, list[CallId]] = {}
    runtime_event_writers: dict[OutputRef, list[CallId]] = {}
    runtime_data_writers: dict[OutputRef, list[CallId]] = {}

    def emit_call(
        *,
        graph_node_id: int,
        kind: CallKind,
        method_name: str,
        event_port: str | None,
        reads: tuple[DataEdge, ...],
        writes: tuple[OutputRef, ...],
        event_writes: tuple[OutputRef, ...],
        trigger_event: EventEdge | None,
    ) -> CallId:
        call_id = CallId(len(calls))
        calls.append(
            MethodAccess(
                call_id=call_id,
                graph_node_id=graph_node_id,
                kind=kind,
                method_name=method_name,
                event_port=event_port,
                reads=reads,
                writes=writes,
                event_writes=event_writes,
                trigger_event=trigger_event,
            )
        )
        return call_id

    # Emit calls for each live NodeCall in ascending graph_node_id order.
    for nid, node in enumerate(nodes):
        if not isinstance(node, NodeCall):
            continue
        node_def = registry.nodes[node.definition]
        events_map = dict(node.events)
        tensor_events_map = dict(node.tensor_events)

        init_method = node_def.init_method()
        if init_method is not None:
            reads = _collect_method_reads(node, init_method, resolve_edge)
            writes, event_writes = _collect_method_writes(nid, init_method)
            emit_call(
                graph_node_id=nid,
                kind=CallKind.INIT,
                method_name=init_method.name,
                event_port=None,
                reads=reads,
                writes=writes,
                event_writes=event_writes,
                trigger_event=None,
            )

        for ev_method in node_def.event_methods():
            ev_port = ev_method.event_port
            if ev_port is None:
                continue
            wired_ev: EventRef | None = events_map.get(ev_port)
            if wired_ev is None:
                wired_tev = tensor_events_map.get(ev_port)
                if wired_tev is not None:
                    wired_ev = wired_tev.ref
            if wired_ev is None:
                continue

            reads = _collect_method_reads(node, ev_method, resolve_edge)
            writes, event_writes = _collect_method_writes(nid, ev_method)
            cid = emit_call(
                graph_node_id=nid,
                kind=CallKind.EVENT_HANDLER,
                method_name=ev_method.name,
                event_port=ev_port,
                reads=reads,
                writes=writes,
                event_writes=event_writes,
                trigger_event=wired_ev.trigger,
            )
            node_handler_ids.setdefault(nid, []).append(cid)
            for wref in writes:
                runtime_data_writers.setdefault(wref, []).append(cid)
            for ev_ref in event_writes:
                runtime_event_writers.setdefault(ev_ref, []).append(cid)

        compute_method = node_def.compute_method()
        if compute_method is not None:
            reads = _collect_method_reads(node, compute_method, resolve_edge)
            writes, event_writes = _collect_method_writes(nid, compute_method)
            cid = emit_call(
                graph_node_id=nid,
                kind=CallKind.COMPUTE,
                method_name=compute_method.name,
                event_port=None,
                reads=reads,
                writes=writes,
                event_writes=event_writes,
                trigger_event=None,
            )
            for wref in writes:
                runtime_data_writers.setdefault(wref, []).append(cid)
            for ev_ref in event_writes:
                runtime_event_writers.setdefault(ev_ref, []).append(cid)

        cleanup_method = node_def.cleanup_method()
        if cleanup_method is not None:
            reads = _collect_method_reads(node, cleanup_method, resolve_edge)
            writes, event_writes = _collect_method_writes(nid, cleanup_method)
            emit_call(
                graph_node_id=nid,
                kind=CallKind.CLEANUP,
                method_name=cleanup_method.name,
                event_port=None,
                reads=reads,
                writes=writes,
                event_writes=event_writes,
                trigger_event=None,
            )

    # Assign a single producer per internal event, synthesizing SYNTHETIC_EVENT_JOIN
    # whenever 2+ runtime calls write the same event output port.
    event_producers: dict[OutputRef, CallId] = {}
    synthetic_join_deps: dict[CallId, tuple[CallId, ...]] = {}
    for ev_ref, writer_ids in runtime_event_writers.items():
        unique_writers = tuple(sorted(set(writer_ids)))
        if len(unique_writers) == 1:
            event_producers[ev_ref] = unique_writers[0]
        else:
            join_id = emit_call(
                graph_node_id=ev_ref.node_id,
                kind=CallKind.SYNTHETIC_EVENT_JOIN,
                method_name=f"__event_join__:{ev_ref.port}",
                event_port=ev_ref.port,
                reads=(),
                writes=(),
                event_writes=(ev_ref,),
                trigger_event=None,
            )
            event_producers[ev_ref] = join_id
            synthetic_join_deps[join_id] = unique_writers

    access_table = AccessTable(tuple(calls))

    # Build deterministic runtime call dependencies.
    call_deps: dict[CallId, tuple[CallId, ...]] = {}
    for call in access_table.runtime_calls():
        if call.kind == CallKind.SYNTHETIC_EVENT_JOIN:
            call_deps[call.call_id] = synthetic_join_deps[call.call_id]
            continue

        deps: set[CallId] = set()
        # Data dependencies on all runtime writers of each read OutputRef
        for edge in call.reads:
            if isinstance(edge, OutputRef):
                for writer_id in runtime_data_writers.get(edge, ()):
                    deps.add(writer_id)

        # Trigger dependency for EVENT_HANDLER triggered by an internal event
        if isinstance(call.trigger_event, OutputRef):
            producer_id = event_producers.get(call.trigger_event)
            if producer_id is None:
                raise GraphValidationError(
                    f"EVENT_HANDLER {call.method_name!r} is triggered by internal event "
                    f"({call.trigger_event.node_id}, {call.trigger_event.port!r}) which has "
                    f"no active runtime event producer",
                    node_id=call.graph_node_id,
                    port=call.event_port,
                )
            deps.add(producer_id)

        # Strong handler-before-compute invariant on the same graph node
        if call.kind == CallKind.COMPUTE:
            for handler_id in node_handler_ids.get(call.graph_node_id, ()):
                deps.add(handler_id)

        deps.discard(call.call_id)
        call_deps[call.call_id] = tuple(sorted(deps))

    # Collect external events (event triggers + trigger group externals) and seeds.
    external_events: set[ExternalRef] = set()
    for call in access_table:
        if isinstance(call.trigger_event, ExternalRef):
            external_events.add(call.trigger_event)
    for node in snapshot.nodes:
        for link in iter_node_links(node):
            if isinstance(link, EventRef) and isinstance(link.trigger, ExternalRef):
                external_events.add(link.trigger)
    for out_decl in snapshot.outputs:
        if isinstance(out_decl.ref, EventRef) and isinstance(
            out_decl.ref.trigger, ExternalRef
        ):
            external_events.add(out_decl.ref.trigger)

    trigger_group_seeds: dict[str, tuple[ExternalRef, ...]] = {}
    for group_name, ext_names in snapshot.trigger_groups:
        seeds = tuple(ExternalRef(ext_name) for ext_name in ext_names)
        trigger_group_seeds[group_name] = seeds
        external_events.update(seeds)

    return PreparedGraph(
        compacted=compacted,
        access_table=access_table,
        call_deps=call_deps,
        event_producers=event_producers,
        external_events=frozenset(external_events),
        trigger_group_seeds=trigger_group_seeds,
    )


def prepare_graph(
    graph: Graph | GraphSnapshot,
    registry: NodeRegistry,
    *,
    extra_roots: Collection[int] = (),
) -> PreparedGraph:
    """Run the full prep pipeline: snapshot -> pre-DCE validate -> DCE -> AccessTable/CallGraph."""
    snapshot = snapshot_from_graph(graph) if isinstance(graph, Graph) else graph
    validated = validate_graph(snapshot, registry)
    compacted = eliminate_dead_nodes(validated, extra_roots=extra_roots)
    return build_access_table_and_call_graph(compacted)
