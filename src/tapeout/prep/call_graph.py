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
from tapeout.ir.refs import EventRef, ExternalRef, Link, OutputRef, data_of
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
    external_handler_calls: Mapping[ExternalRef, CallId]
    event_handler_calls: Mapping[OutputRef, CallId]

    def __post_init__(self) -> None:
        object.__setattr__(self, "call_deps", MappingProxyType(dict(self.call_deps)))
        object.__setattr__(
            self, "event_producers", MappingProxyType(dict(self.event_producers))
        )
        object.__setattr__(
            self, "trigger_group_seeds", MappingProxyType(dict(self.trigger_group_seeds))
        )
        object.__setattr__(
            self,
            "external_handler_calls",
            MappingProxyType(dict(self.external_handler_calls)),
        )
        object.__setattr__(
            self,
            "event_handler_calls",
            MappingProxyType(dict(self.event_handler_calls)),
        )


@dataclass(frozen=True)
class _ResolvedLinks:
    """Resolved leaf data edges and preserved EventRef triggers for a transparent link/node."""

    reads: tuple[DataEdge, ...]
    triggers: tuple[EventEdge, ...]


def _direct_transparent_links(node: GraphNode) -> tuple[Link, ...]:
    if isinstance(node, FieldAccess):
        return (node.source,)
    if isinstance(node, (TensorIndex, TensorSlice, TensorReshape, TensorTranspose)):
        return (node.source.ref,)
    if isinstance(node, TensorGather):
        return node.sources
    return ()


def _resolve_endpoint_from_memo(
    ep: DataEdge,
    nodes: tuple[GraphNode, ...],
    memo: Mapping[int, _ResolvedLinks],
) -> _ResolvedLinks:
    if isinstance(ep, OutputRef) and not isinstance(nodes[ep.node_id], NodeCall):
        return memo[ep.node_id]
    return _ResolvedLinks(reads=(ep,), triggers=())


def _resolve_single_link_from_memo(
    link: Link,
    nodes: tuple[GraphNode, ...],
    memo: Mapping[int, _ResolvedLinks],
) -> _ResolvedLinks:
    if isinstance(link, EventRef):
        inner = _resolve_endpoint_from_memo(link.data, nodes, memo)
        if link.trigger in inner.triggers:
            return inner
        return _ResolvedLinks(reads=inner.reads, triggers=(*inner.triggers, link.trigger))
    return _resolve_endpoint_from_memo(link, nodes, memo)


def _merge_resolved_links(parts: list[_ResolvedLinks]) -> _ResolvedLinks:
    if not parts:
        return _ResolvedLinks(reads=(), triggers=())
    if len(parts) == 1:
        return parts[0]

    reads: list[DataEdge] = []
    seen_reads: set[DataEdge] = set()
    triggers: list[EventEdge] = []
    seen_triggers: set[EventEdge] = set()
    for part in parts:
        for edge in part.reads:
            if edge not in seen_reads:
                seen_reads.add(edge)
                reads.append(edge)
        for trig in part.triggers:
            if trig not in seen_triggers:
                seen_triggers.add(trig)
                triggers.append(trig)
    return _ResolvedLinks(reads=tuple(reads), triggers=tuple(triggers))


def _build_transparent_resolver(
    nodes: tuple[GraphNode, ...],
) -> Callable[[Link], _ResolvedLinks]:
    """Return a memoized, stack-safe resolver for transparent views and gathers.

    Unary transparent views (FieldAccess, TensorIndex, TensorSlice, TensorReshape,
    TensorTranspose) whose source is a plain OutputRef share their parent's exact
    resolved tuple objects in O(1) without rebuilding N-element tuples.
    """
    memo: dict[int, _ResolvedLinks] = {}

    def resolve_transparent_node(start_id: int) -> _ResolvedLinks:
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
            links = _direct_transparent_links(node)
            if not expanded:
                stack.append((nid, True))
                for src_link in links:
                    ep = data_of(src_link)
                    if (
                        isinstance(ep, OutputRef)
                        and ep.node_id not in memo
                        and not isinstance(nodes[ep.node_id], NodeCall)
                    ):
                        stack.append((ep.node_id, False))
            else:
                if len(links) == 1:
                    # O(1) tuple sharing across unary transparent views.
                    memo[nid] = _resolve_single_link_from_memo(links[0], nodes, memo)
                else:
                    parts = [_resolve_single_link_from_memo(src, nodes, memo) for src in links]
                    memo[nid] = _merge_resolved_links(parts)

        return memo[start_id]

    def resolve_link(link: Link) -> _ResolvedLinks:
        ep = data_of(link)
        if isinstance(ep, OutputRef) and not isinstance(nodes[ep.node_id], NodeCall):
            resolve_transparent_node(ep.node_id)
        return _resolve_single_link_from_memo(link, nodes, memo)

    return resolve_link


def _collect_method_reads_and_triggers(
    node: NodeCall,
    method: MethodDef,
    resolve_link: Callable[[Link], _ResolvedLinks],
) -> _ResolvedLinks:
    """Collect exact per-method data reads and preserved EventRef read-triggers."""
    inputs_map = dict(node.inputs)
    tensor_inputs_map = dict(node.tensor_inputs)
    agg_inputs_map = dict(node.aggregate_inputs)
    agg_tensor_map = dict(node.aggregate_tensor_inputs)
    events_map = dict(node.events)
    tensor_events_map = dict(node.tensor_events)

    parts: list[_ResolvedLinks] = []

    for port in method.ports:
        if port.access != "read" or port.kind == "param":
            continue
        if port.kind == "scalar":
            link = inputs_map.get(port.name)
            if link is not None:
                parts.append(resolve_link(link))
        elif port.kind == "tensor":
            tspec = tensor_inputs_map.get(port.name)
            if tspec is not None:
                parts.append(resolve_link(tspec.ref))
        elif port.kind == "event":
            # Outer ev.trigger is the handler's own trigger_event; resolve ev.data so any
            # nested EventRef triggers inside transparent views are still preserved.
            ev = events_map.get(port.name)
            if ev is not None:
                parts.append(resolve_link(ev.data))
        elif port.kind == "tensor_event":
            tev = tensor_events_map.get(port.name)
            if tev is not None:
                parts.append(resolve_link(tev.ref.data))
        elif port.kind == "aggregate":
            links = agg_inputs_map.get(port.name)
            if links is not None:
                for agg_link in links:
                    parts.append(resolve_link(agg_link))
        elif port.kind == "aggregate_tensor":
            tspecs = agg_tensor_map.get(port.name)
            if tspecs is not None:
                for agg_tspec in tspecs:
                    parts.append(resolve_link(agg_tspec.ref))

    return _merge_resolved_links(parts)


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
    resolve_link = _build_transparent_resolver(nodes)
    ext_decl_order: dict[str, int] = {
        ext.name: idx for idx, ext in enumerate(snapshot.externals)
    }

    calls: list[MethodAccess] = []
    node_handler_ids: dict[int, list[CallId]] = {}
    node_external_handlers: dict[int, list[tuple[int, CallId]]] = {}
    runtime_event_writers: dict[OutputRef, list[CallId]] = {}
    runtime_data_writers: dict[OutputRef, list[CallId]] = {}
    call_read_triggers: dict[CallId, tuple[EventEdge, ...]] = {}

    def emit_call(
        *,
        graph_node_id: int | None,
        kind: CallKind,
        method_name: str,
        event_port: str | None,
        reads: tuple[DataEdge, ...],
        writes: tuple[OutputRef, ...],
        event_writes: tuple[OutputRef, ...],
        trigger_event: EventEdge | None,
        external_name: str | None = None,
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
                external_name=external_name,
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
            resolved = _collect_method_reads_and_triggers(node, init_method, resolve_link)
            writes, event_writes = _collect_method_writes(nid, init_method)
            emit_call(
                graph_node_id=nid,
                kind=CallKind.INIT,
                method_name=init_method.name,
                event_port=None,
                reads=resolved.reads,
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

            resolved = _collect_method_reads_and_triggers(node, ev_method, resolve_link)
            writes, event_writes = _collect_method_writes(nid, ev_method)
            cid = emit_call(
                graph_node_id=nid,
                kind=CallKind.EVENT_HANDLER,
                method_name=ev_method.name,
                event_port=ev_port,
                reads=resolved.reads,
                writes=writes,
                event_writes=event_writes,
                trigger_event=wired_ev.trigger,
            )
            if resolved.triggers:
                call_read_triggers[cid] = resolved.triggers
            node_handler_ids.setdefault(nid, []).append(cid)
            if isinstance(wired_ev.trigger, ExternalRef):
                node_external_handlers.setdefault(nid, []).append(
                    (ext_decl_order[wired_ev.trigger.name], cid)
                )
            for wref in writes:
                runtime_data_writers.setdefault(wref, []).append(cid)
            for ev_ref in event_writes:
                runtime_event_writers.setdefault(ev_ref, []).append(cid)

        compute_method = node_def.compute_method()
        if compute_method is not None:
            resolved = _collect_method_reads_and_triggers(node, compute_method, resolve_link)
            writes, event_writes = _collect_method_writes(nid, compute_method)
            cid = emit_call(
                graph_node_id=nid,
                kind=CallKind.COMPUTE,
                method_name=compute_method.name,
                event_port=None,
                reads=resolved.reads,
                writes=writes,
                event_writes=event_writes,
                trigger_event=None,
            )
            if resolved.triggers:
                call_read_triggers[cid] = resolved.triggers
            for wref in writes:
                runtime_data_writers.setdefault(wref, []).append(cid)
            for ev_ref in event_writes:
                runtime_event_writers.setdefault(ev_ref, []).append(cid)

        cleanup_method = node_def.cleanup_method()
        if cleanup_method is not None:
            resolved = _collect_method_reads_and_triggers(node, cleanup_method, resolve_link)
            writes, event_writes = _collect_method_writes(nid, cleanup_method)
            emit_call(
                graph_node_id=nid,
                kind=CallKind.CLEANUP,
                method_name=cleanup_method.name,
                event_port=None,
                reads=resolved.reads,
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

    # Collect all externals and internal event triggers referenced by live runtime calls.
    referenced_externals: set[str] = set()
    referenced_internal_triggers: set[OutputRef] = set()
    for call in calls:
        if call.kind not in (CallKind.COMPUTE, CallKind.EVENT_HANDLER):
            continue
        if isinstance(call.trigger_event, ExternalRef):
            referenced_externals.add(call.trigger_event.name)
        for edge in call.reads:
            if isinstance(edge, ExternalRef):
                referenced_externals.add(edge.name)
        for trig in call_read_triggers.get(call.call_id, ()):
            if isinstance(trig, ExternalRef):
                referenced_externals.add(trig.name)
            else:
                referenced_internal_triggers.add(trig)

    # Allocate one SYNTHETIC_EXTERNAL_HANDLER per referenced external in declaration order.
    external_handler_calls: dict[ExternalRef, CallId] = {}
    for ext in snapshot.externals:
        if ext.name not in referenced_externals:
            continue
        ext_ref = ExternalRef(ext.name)
        syn_ext_id = emit_call(
            graph_node_id=None,
            kind=CallKind.SYNTHETIC_EXTERNAL_HANDLER,
            method_name=f"__external_handler__:{ext.name}",
            event_port=None,
            reads=(),
            writes=(),
            event_writes=(),
            trigger_event=ext_ref,
            external_name=ext.name,
        )
        external_handler_calls[ext_ref] = syn_ext_id

    # Allocate one SYNTHETIC_EVENT_HANDLER per internal EventRef trigger referenced via
    # ordinary reads / transparent views / gathers (preserving event-frame guards).
    event_handler_calls: dict[OutputRef, CallId] = {}
    synthetic_event_handler_deps: dict[CallId, tuple[CallId, ...]] = {}
    for ev_ref in sorted(referenced_internal_triggers, key=lambda r: (r.node_id, r.port)):
        producer_id = event_producers.get(ev_ref)
        if producer_id is None:
            raise GraphValidationError(
                f"EventRef trigger ({ev_ref.node_id}, {ev_ref.port!r}) has no active "
                f"runtime event producer",
                node_id=ev_ref.node_id,
                port=ev_ref.port,
            )
        syn_ev_id = emit_call(
            graph_node_id=ev_ref.node_id,
            kind=CallKind.SYNTHETIC_EVENT_HANDLER,
            method_name=f"__event_handler__:{ev_ref.port}",
            event_port=ev_ref.port,
            reads=(),
            writes=(),
            event_writes=(),
            trigger_event=ev_ref,
        )
        event_handler_calls[ev_ref] = syn_ev_id
        synthetic_event_handler_deps[syn_ev_id] = (producer_id,)

    access_table = AccessTable(tuple(calls))

    # Build deterministic runtime call dependencies.
    call_deps: dict[CallId, tuple[CallId, ...]] = {}
    for call in access_table.runtime_calls():
        if call.kind == CallKind.SYNTHETIC_EVENT_JOIN:
            call_deps[call.call_id] = synthetic_join_deps[call.call_id]
            continue
        if call.kind == CallKind.SYNTHETIC_EXTERNAL_HANDLER:
            call_deps[call.call_id] = ()
            continue
        if call.kind == CallKind.SYNTHETIC_EVENT_HANDLER:
            call_deps[call.call_id] = synthetic_event_handler_deps[call.call_id]
            continue

        deps: set[CallId] = set()
        # Data dependencies: runtime writers of read OutputRefs, and SYNTHETIC_EXTERNAL_HANDLER
        # for read ExternalRefs (skipping an EVENT_HANDLER's own external trigger_event).
        for edge in call.reads:
            if isinstance(edge, OutputRef):
                for writer_id in runtime_data_writers.get(edge, ()):
                    deps.add(writer_id)
            elif not (call.kind == CallKind.EVENT_HANDLER and edge == call.trigger_event):
                deps.add(external_handler_calls[edge])

        # Preserved trigger dependencies from EventRefs encountered in ordinary reads/views.
        for trig in call_read_triggers.get(call.call_id, ()):
            if isinstance(trig, ExternalRef):
                deps.add(external_handler_calls[trig])
            else:
                deps.add(event_handler_calls[trig])

        # Trigger dependency for EVENT_HANDLER triggered by an internal event.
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

        # Declaration-order edges between handlers on distinct externals on the same node
        # (matching Breadboard builder.rs:1169-1185).
        if (
            call.kind == CallKind.EVENT_HANDLER
            and call.graph_node_id is not None
            and isinstance(call.trigger_event, ExternalRef)
        ):
            my_order = ext_decl_order[call.trigger_event.name]
            for earlier_order, earlier_cid in node_external_handlers.get(call.graph_node_id, ()):
                if earlier_order < my_order:
                    deps.add(earlier_cid)

        # Strong handler-before-compute invariant on the same graph node.
        if call.kind == CallKind.COMPUTE and call.graph_node_id is not None:
            for handler_id in node_handler_ids.get(call.graph_node_id, ()):
                deps.add(handler_id)

        deps.discard(call.call_id)
        call_deps[call.call_id] = tuple(sorted(deps))

    # Collect external events (event triggers + synthetic external handlers + trigger groups).
    external_events: set[ExternalRef] = set(external_handler_calls.keys())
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
        external_handler_calls=external_handler_calls,
        event_handler_calls=event_handler_calls,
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
