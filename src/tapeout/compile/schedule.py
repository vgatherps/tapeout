"""Lower ``PreparedGraph`` + ``GatherAllocationPlan`` into validated ``ExecutionPlan``s."""

from __future__ import annotations

import heapq
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType

from tapeout.emit.bindings import Entry
from tapeout.gather import GatherAllocationPlan, GatherCopy, plan_graph_gathers
from tapeout.ir.nodes import (
    FieldAccess,
    GraphNode,
    NodeCall,
    StructuralConstant,
    TensorGather,
    TensorIndex,
    TensorReshape,
    TensorSlice,
    TensorTranspose,
)
from tapeout.ir.refs import Endpoint, EventRef, ExternalRef, Link, OutputRef, data_of
from tapeout.prep._ir_walk import (
    TensorView,
    iter_link_endpoints,
    iter_node_call_links,
    iter_node_links,
    tensor_view,
)
from tapeout.prep.access_table import CallId, CallKind, MethodAccess
from tapeout.prep.call_graph import PreparedGraph
from tapeout.prep.validator import ValidatedGraph
from tapeout.sort import (
    CutConfig,
    EdgeId,
    EventHandler,
    EventId,
    ExecutionGraph,
    ExecutionHints,
    ExecutionPlan,
    NodeId,
    PlainNode,
    ReachabilityIndex,
    SchedulerFactory,
    forward_closure,
    restrict_to,
    topological_sort,
)

_SYNTHETIC_KINDS: frozenset[CallKind] = frozenset(
    {
        CallKind.SYNTHETIC_EVENT_JOIN,
        CallKind.SYNTHETIC_EXTERNAL_HANDLER,
        CallKind.SYNTHETIC_EVENT_HANDLER,
    }
)


@dataclass(frozen=True, slots=True)
class ScheduledCopy:
    """One gather scalar copy lowered into the execution schedule."""

    call_id: NodeId
    copy: GatherCopy
    source_node_id: int | None
    source_initialized_at_init: bool


@dataclass(frozen=True, slots=True)
class LoweredSchedule:
    """Validated schedules, construction order, and call/event bindings for a pruned graph.

    Validate ``propagation`` against ``graph``. ``entries["all"].plan`` reuses
    ``propagation`` unless it omits copies that cannot change after initialization.
    Validate that reduced plan and named trigger groups against
    ``restrict_to(graph, set(plan.all_nodes()))``.
    """

    prepared: PreparedGraph
    gather_plan: GatherAllocationPlan
    graph: ExecutionGraph
    events: Mapping[EventId, Endpoint]
    event_ids: Mapping[Endpoint, EventId]
    call_bindings: Mapping[NodeId, CallId | ScheduledCopy | None]
    instance_order: tuple[int, ...]
    init_copies: Mapping[int, tuple[NodeId, ...]]
    propagation: ExecutionPlan
    entries: Mapping[str, Entry]

    def __post_init__(self) -> None:
        object.__setattr__(self, "events", MappingProxyType(dict(self.events)))
        object.__setattr__(self, "event_ids", MappingProxyType(dict(self.event_ids)))
        object.__setattr__(self, "call_bindings", MappingProxyType(dict(self.call_bindings)))
        object.__setattr__(self, "init_copies", MappingProxyType(dict(self.init_copies)))
        object.__setattr__(self, "entries", MappingProxyType(dict(self.entries)))


def immovable_for_emit(
    validated: ValidatedGraph,
    *,
    extra_immovable: Iterable[Link] = (),
) -> frozenset[Endpoint]:
    """Return endpoints that cannot be nested ``in_place`` inside a gather buffer for ``emit``.

    ``tapeout.emit`` only allows registered non-event method outputs in ``BoardSpec.in_place``.
    Externals, event write ports, and caller-supplied pins are marked immovable here.
    Structural constants and scalar views are marked automatically by
    ``tapeout.gather.extract_gather_inputs``.
    """
    snapshot = validated.snapshot
    immovable: set[Endpoint] = {ExternalRef(ext.name) for ext in snapshot.externals}
    immovable.update(data_of(link) for link in extra_immovable)
    for nid, node in snapshot.nodes.items():
        if not isinstance(node, NodeCall):
            continue
        node_def = validated.registry.nodes[node.definition]
        for method in node_def.methods:
            for port in method.ports:
                if port.access == "write" and (port.is_event or port.immutable):
                    immovable.add(OutputRef(nid, port.name))
    return frozenset(immovable)


def _trace_upstream_instances(
    nodes: Mapping[int, GraphNode],
    start_links: Iterable[Link],
) -> set[int]:
    """Find construction dependencies through transparent views and gathers."""
    upstream: set[int] = set()
    visited_transparent: set[int] = set()
    stack: list[Link] = list(start_links)
    while stack:
        link = stack.pop()
        for ep in iter_link_endpoints(link):
            if not isinstance(ep, OutputRef):
                continue
            target = nodes[ep.node_id]
            if isinstance(target, (NodeCall, StructuralConstant)):
                upstream.add(ep.node_id)
            elif ep.node_id not in visited_transparent:
                visited_transparent.add(ep.node_id)
                stack.extend(iter_node_links(target))
    return upstream


def _compute_instance_order(validated: ValidatedGraph) -> tuple[int, ...]:
    """Construct live instances in dependency order, breaking ties by ascending ID."""
    nodes = validated.snapshot.nodes
    in_degree = {
        nid: 0 for nid, node in nodes.items() if isinstance(node, (NodeCall, StructuralConstant))
    }
    dependents: dict[int, list[int]] = {nid: [] for nid in in_degree}

    for nid in in_degree:
        node = nodes[nid]
        if isinstance(node, StructuralConstant):
            continue
        deps = _trace_upstream_instances(nodes, iter_node_links(node))
        deps.discard(nid)
        in_degree[nid] = len(deps)
        for dep in deps:
            dependents[dep].append(nid)

    ready = [nid for nid, deg in in_degree.items() if deg == 0]
    heapq.heapify(ready)
    order: list[int] = []
    while ready:
        nid = heapq.heappop(ready)
        order.append(nid)
        for dep in dependents[nid]:
            in_degree[dep] -= 1
            if in_degree[dep] == 0:
                heapq.heappush(ready, dep)

    if len(order) != len(in_degree):
        raise ValueError("cycle detected while computing construction order")
    return tuple(order)


def _is_init_written(validated: ValidatedGraph, ref: OutputRef) -> bool:
    node = validated.snapshot.nodes[ref.node_id]
    if isinstance(node, StructuralConstant):
        return True
    if not isinstance(node, NodeCall):
        return False
    node_def = validated.registry.nodes[node.definition]
    init_m = node_def.init_method()
    if init_m is None:
        return False
    return any(p.access == "write" and p.name == ref.port for p in init_m.ports)


def _register_events(
    prepared: PreparedGraph,
    graph: ExecutionGraph,
) -> tuple[dict[EventId, Endpoint], dict[Endpoint, EventId]]:
    """Assign deterministic ``EventId``s to external events first, then internal events."""
    events: dict[EventId, Endpoint] = {}
    event_ids: dict[Endpoint, EventId] = {}

    for ext in prepared.validated.snapshot.externals:
        ext_ref = ExternalRef(ext.name)
        if ext_ref in prepared.external_events:
            ev_id = EventId(len(events))
            events[ev_id] = ext_ref
            event_ids[ext_ref] = ev_id
            graph.add_external_event(ev_id)

    for ev_ref in sorted(prepared.event_producers, key=lambda r: (r.node_id, r.port)):
        ev_id = EventId(len(events))
        events[ev_id] = ev_ref
        event_ids[ev_ref] = ev_id
        graph.add_event(ev_id, NodeId(prepared.event_producers[ev_ref]))

    return events, event_ids


def _hints_for_call(prepared: PreparedGraph, call: MethodAccess) -> ExecutionHints:
    if call.kind in _SYNTHETIC_KINDS:
        return ExecutionHints.synthetic()
    if call.graph_node_id is not None:
        node = prepared.validated.snapshot.nodes[call.graph_node_id]
        if (
            isinstance(node, NodeCall)
            and not prepared.validated.registry.nodes[node.definition].has_state
        ):
            return ExecutionHints.inline()
    return ExecutionHints()


def lower_schedule(
    prepared: PreparedGraph,
    gather_plan: GatherAllocationPlan | None = None,
    *,
    extra_immovable: Iterable[Link] = (),
    scheduler: SchedulerFactory | None = None,
    cut_config: CutConfig | None = None,
) -> LoweredSchedule:
    """Lower ``prepared`` (+ gather plan) into construction order and sorted ``ExecutionPlan``s."""
    validated = prepared.validated
    snapshot = validated.snapshot
    if gather_plan is None:
        gather_plan = plan_graph_gathers(
            snapshot,
            extra_immovable=immovable_for_emit(validated, extra_immovable=extra_immovable),
        )

    graph = ExecutionGraph()
    events, event_ids = _register_events(prepared, graph)
    call_bindings: dict[NodeId, CallId | ScheduledCopy | None] = {}
    next_nid = len(prepared.access_table)

    ext_handlers: dict[ExternalRef, NodeId] = {
        ext_ref: NodeId(cid) for ext_ref, cid in prepared.external_handler_calls.items()
    }
    ev_handlers: dict[OutputRef, NodeId] = {
        ev_ref: NodeId(cid) for ev_ref, cid in prepared.event_handler_calls.items()
    }

    def ensure_external_handler(ext_ref: ExternalRef) -> NodeId:
        nonlocal next_nid
        existing = ext_handlers.get(ext_ref)
        if existing is not None:
            return existing
        if ext_ref not in event_ids:
            ev_id = EventId(len(events))
            events[ev_id] = ext_ref
            event_ids[ext_ref] = ev_id
            graph.add_external_event(ev_id)
        nid = NodeId(next_nid)
        next_nid += 1
        graph.add_node(nid, ())
        graph.set_node_type(nid, EventHandler(event=event_ids[ext_ref]))
        graph.set_hints(nid, ExecutionHints.synthetic())
        call_bindings[nid] = None
        ext_handlers[ext_ref] = nid
        return nid

    def ensure_event_handler(ev_ref: OutputRef) -> NodeId:
        nonlocal next_nid
        existing = ev_handlers.get(ev_ref)
        if existing is not None:
            return existing
        prod_cid = prepared.event_producers[ev_ref]
        nid = NodeId(next_nid)
        next_nid += 1
        graph.add_node(nid, (NodeId(prod_cid),))
        graph.set_node_type(nid, EventHandler(event=event_ids[ev_ref]))
        graph.set_hints(nid, ExecutionHints.synthetic())
        call_bindings[nid] = None
        ev_handlers[ev_ref] = nid
        return nid

    views: dict[Endpoint, TensorView] = {}

    def read_storage(
        ep: Endpoint, triggers: list[Endpoint] | None = None
    ) -> tuple[Endpoint, int | None]:
        while isinstance(ep, OutputRef):
            node = snapshot.nodes[ep.node_id]
            if isinstance(node, FieldAccess):
                if triggers is not None and isinstance(node.source, EventRef):
                    triggers.append(node.source.trigger)
                ep = data_of(node.source)
                continue
            if isinstance(node, TensorIndex):
                link = node.source.ref
                if triggers is not None and isinstance(link, EventRef):
                    triggers.append(link.trigger)
                ep = data_of(link)
            elif not isinstance(node, (TensorSlice, TensorReshape, TensorTranspose)):
                break
            if ep not in views:
                views[ep] = tensor_view(snapshot.nodes, ep)
            view = views[ep]
            if triggers is not None:
                triggers.extend(view.triggers)
            source = view.source
            if (
                isinstance(node, TensorIndex)
                and isinstance(source, OutputRef)
                and isinstance(snapshot.nodes[source.node_id], TensorGather)
            ):
                return source, view.source_index(node)
            return source, None
        return ep, None

    # 1. Reserve all destinations before wiring reads: graph IDs need not be topological.
    runtime_writers: dict[OutputRef, list[NodeId]] = defaultdict(list)
    for call in prepared.access_table.runtime_calls():
        if call.kind not in _SYNTHETIC_KINDS:
            for wref in call.writes:
                runtime_writers[wref].append(NodeId(call.call_id))

    copies_by_buffer: dict[int, dict[int, tuple[NodeId, GatherCopy]]] = defaultdict(dict)
    for copy in gather_plan.copy_operations:
        copies_by_buffer[copy.dest_buffer_id][copy.dest_index] = (NodeId(next_nid), copy)
        next_nid += 1

    # Each copy reads either a physical producer or an earlier copy. Resolve construction
    # readiness in propagation order below, once the latter's producer is known.
    copy_sources: dict[NodeId, tuple[GatherCopy, Endpoint | NodeId]] = {}
    for group in gather_plan.copy_source_groups:
        triggers: list[Endpoint] = []
        source, slot = read_storage(group.source, triggers)
        deps: set[NodeId] = set()
        upstream: Endpoint | NodeId = source
        if slot is not None:
            assert isinstance(source, OutputRef)
            inner = copies_by_buffer.get(source.node_id, {}).get(slot)
            if inner is not None:
                upstream = inner[0]
                deps.add(upstream)
            else:
                gather = snapshot.nodes[source.node_id]
                assert isinstance(gather, TensorGather)
                selected = gather.sources[slot]
                if isinstance(selected, EventRef):
                    triggers.append(selected.trigger)
                upstream = data_of(selected)

        if isinstance(upstream, ExternalRef):
            deps.add(ensure_external_handler(upstream))
        elif isinstance(upstream, OutputRef):
            deps.update(runtime_writers.get(upstream, ()))

        triggers.extend(link.trigger for link in group.original_links if isinstance(link, EventRef))
        for trig in dict.fromkeys(triggers):
            if isinstance(trig, ExternalRef):
                deps.add(ensure_external_handler(trig))
            else:
                deps.add(ensure_event_handler(trig))

        # Share the union of original triggers without duplicating it at every destination.
        shared = sorted(deps)
        if len(shared) > 1 and len(group.dest_indices) > 1:
            join = NodeId(next_nid)
            next_nid += 1
            graph.add_node(join, shared)
            graph.set_hints(join, ExecutionHints.synthetic())
            call_bindings[join] = None
            shared = [join]

        for index in group.dest_indices:
            cid, copy = copies_by_buffer[group.dest_buffer_id][index]
            graph.add_node(cid, shared)
            graph.set_hints(cid, ExecutionHints.inline())
            copy_sources[cid] = (copy, upstream)

    # 2. Precompute per-method lookup for gather copy dependencies (only if copies exist).
    methods_by_node: dict[int, dict[str, frozenset[str]]] = {}
    if copies_by_buffer:
        for nid, node in snapshot.nodes.items():
            if not isinstance(node, NodeCall):
                continue
            node_def = validated.registry.nodes[node.definition]
            methods_by_node[nid] = {
                m.name: frozenset(
                    p.name
                    for p in m.ports
                    if p.access == "read" and not p.is_param
                )
                for m in node_def.methods
            }

    # 3. Populate runtime MethodAccess nodes and single-writer live-variable edges.
    single_writer_edges: dict[OutputRef, EdgeId] = {}
    for ref, writers in sorted(runtime_writers.items(), key=lambda kv: (kv[0].node_id, kv[0].port)):
        if len(writers) == 1:
            eid = EdgeId(len(single_writer_edges))
            single_writer_edges[ref] = eid
            graph.add_output_edge(writers[0], eid)

    for call in prepared.access_table.runtime_calls():
        nid = NodeId(call.call_id)
        deps_set = {NodeId(d) for d in prepared.call_deps[call.call_id]}
        if (
            copies_by_buffer
            and call.kind not in _SYNTHETIC_KINDS
            and call.graph_node_id is not None
        ):
            ir_node = snapshot.nodes[call.graph_node_id]
            assert isinstance(ir_node, NodeCall)
            method_reads = methods_by_node[call.graph_node_id].get(call.method_name, frozenset())
            for link in iter_node_call_links(ir_node, method_reads):
                source, slot = read_storage(data_of(link))
                if isinstance(source, OutputRef) and source.node_id in copies_by_buffer:
                    slots = copies_by_buffer[source.node_id]
                    if slot is None:
                        deps_set.update(cid for cid, _ in slots.values())
                    elif slot in slots:
                        deps_set.add(slots[slot][0])

        triggered = tuple(
            event_ids[ev_ref]
            for ev_ref in call.event_writes
            if ev_ref in event_ids and prepared.event_producers.get(ev_ref) == call.call_id
        )
        graph.add_node(nid, sorted(deps_set))
        if call.kind in (
            CallKind.EVENT_HANDLER,
            CallKind.SYNTHETIC_EXTERNAL_HANDLER,
            CallKind.SYNTHETIC_EVENT_HANDLER,
        ):
            assert call.trigger_event is not None
            graph.set_node_type(
                nid, EventHandler(event=event_ids[call.trigger_event], triggered_events=triggered)
            )
        else:
            graph.set_node_type(nid, PlainNode(triggered_events=triggered))
        graph.set_hints(nid, _hints_for_call(prepared, call))
        call_bindings[nid] = None if call.kind in _SYNTHETIC_KINDS else call.call_id

        if call.kind not in _SYNTHETIC_KINDS:
            for ep in call.upstream_reads:
                if isinstance(ep, OutputRef) and ep in single_writer_edges:
                    graph.add_consumed_edge(nid, single_writer_edges[ep])

    for cid, (_, src_ref) in copy_sources.items():
        if isinstance(src_ref, OutputRef) and src_ref in single_writer_edges:
            graph.add_consumed_edge(cid, single_writer_edges[src_ref])

    # 4. Within a construction boundary the same copy-before-read order applies at init.
    def _run_sort(target: ExecutionGraph) -> ExecutionPlan:
        sched = scheduler() if scheduler is not None else None
        if cut_config is not None:
            return topological_sort(target, scheduler=sched, cut_config=cut_config)
        return topological_sort(target, scheduler=sched)

    full_plan = _run_sort(graph)
    init_only: set[NodeId] = set()
    instance_order = _compute_instance_order(validated)
    instance_pos = {nid: idx for idx, nid in enumerate(instance_order)}
    init_copies_map: dict[int, list[NodeId]] = defaultdict(list)
    if copy_sources:
        for cid in full_plan.all_nodes():
            if cid not in copy_sources:
                continue
            copy, src = copy_sources[cid]
            if isinstance(src, OutputRef):
                owner, ready = src.node_id, _is_init_written(validated, src)
            elif isinstance(src, ExternalRef):
                owner, ready = None, True
            else:
                prior = call_bindings[src]
                assert isinstance(prior, ScheduledCopy)
                owner, ready = prior.source_node_id, prior.source_initialized_at_init
            call_bindings[cid] = ScheduledCopy(cid, copy, owner, ready)
            if ready:
                boundary = 0 if owner is None else instance_pos[owner] + 1
                init_copies_map[boundary].append(cid)
                if all(dep in init_only for dep in graph.nodes[cid]):
                    init_only.add(cid)
    init_copies = {b: tuple(cids) for b, cids in sorted(init_copies_map.items())}

    # 5. A fixed slot is already populated. Keeping its unconditional copy as a runtime
    # dependency would pull a clock-triggered reader out of its event frame.
    all_externals = tuple(ext.name for ext in snapshot.externals)
    runtime = full_plan
    if init_only:
        runtime = _run_sort(restrict_to(graph, graph.nodes.keys() - init_only))
    entries: dict[str, Entry] = {"all": Entry(runtime, all_externals)}
    if snapshot.trigger_groups:
        reach = ReachabilityIndex.from_graph(graph)
        for group_name, ext_names in snapshot.trigger_groups:
            seed_evs = [
                event_ids[ExternalRef(name)]
                for name in ext_names
                if ExternalRef(name) in event_ids
            ]
            keep = forward_closure(graph, seed_events=seed_evs, index=reach)
            sub_graph = restrict_to(graph, keep)
            entries[group_name] = Entry(_run_sort(sub_graph), ext_names)

    return LoweredSchedule(
        prepared=prepared,
        gather_plan=gather_plan,
        graph=graph,
        events=events,
        event_ids=event_ids,
        call_bindings=call_bindings,
        instance_order=instance_order,
        init_copies=init_copies,
        propagation=full_plan,
        entries=entries,
    )


__all__ = [
    "LoweredSchedule",
    "ScheduledCopy",
    "immovable_for_emit",
    "lower_schedule",
]
