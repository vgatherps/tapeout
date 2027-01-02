"""Lower ``PreparedGraph`` + ``GatherAllocationPlan`` into validated ``ExecutionPlan``s."""

from __future__ import annotations

import heapq
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from itertools import groupby
from types import MappingProxyType

from tapeout.emit.bindings import Entry
from tapeout.gather import GatherAllocationPlan, GatherCopy, plan_graph_gathers
from tapeout.ir.nodes import (
    FieldAccess,
    GatherSource,
    NodeCall,
    TensorGather,
    TensorIndex,
    TensorReshape,
    TensorSlice,
    TensorTranspose,
)
from tapeout.ir.refs import Endpoint, ExternalRef, Link, OutputRef, data_of
from tapeout.ir.tensor_view import TensorView, tensor_view
from tapeout.prep._ir_walk import iter_link_endpoints, iter_node_call_links, iter_node_links
from tapeout.prep.access_table import CallId, CallKind, MethodAccess
from tapeout.prep.call_graph import PreparedGraph
from tapeout.prep.validator import ValidatedGraph
from tapeout.sort import (
    CutConfig,
    EdgeId,
    EventHandler,
    EventId,
    ExecutionClass,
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
    }
)


@dataclass(slots=True)
class _CopyRun:
    call_id: NodeId
    first: GatherCopy
    element: int | None
    count: int = 1
    source_stride: int = 1
    target_stride: int = 1

    def extend(self, element: int, dest: int) -> bool:
        assert self.element is not None
        source_delta = element - self.element
        target_delta = dest - self.first.dest_index
        if self.count == 1:
            if source_delta <= 0 or target_delta <= 0:
                return False
            self.source_stride = source_delta
            self.target_stride = target_delta
        elif (
            source_delta != self.count * self.source_stride
            or target_delta != self.count * self.target_stride
        ):
            return False
        self.count += 1
        return True


def _copy_runs(
    elements: Iterable[tuple[GatherCopy, tuple[Endpoint, int] | None]], next_nid: int
) -> tuple[dict[int, _CopyRun], int]:
    slots: dict[int, _CopyRun] = {}
    open_runs: dict[Endpoint, _CopyRun] = {}
    for copy, location in elements:
        if location is None:
            slots[copy.dest_index] = _CopyRun(NodeId(next_nid), copy, None)
        else:
            root, element = location
            current = open_runs.get(root)
            if current is not None and current.extend(element, copy.dest_index):
                slots[copy.dest_index] = current
                continue
            slots[copy.dest_index] = open_runs[root] = _CopyRun(NodeId(next_nid), copy, element)
        next_nid += 1
    return slots, next_nid


@dataclass(frozen=True, slots=True)
class ScheduledCopy:
    """One scheduled gather copy, starting at ``copy`` and spanning ``count`` slots."""

    call_id: NodeId
    copy: GatherCopy
    source_node_id: int | None
    source_initialized_at_init: bool
    count: int
    source_stride: int
    target_stride: int


type _Binding = CallId | tuple[CallId, ...] | ScheduledCopy | None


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
    call_bindings: Mapping[NodeId, _Binding]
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

    ``tapeout.emit`` only allows mutable, non-event registered method outputs in
    ``BoardSpec.in_place``. Externals, event write ports, immutable ``ConstOut`` outputs,
    and caller-supplied pins are marked immovable here. Scalar views are marked
    automatically by ``tapeout.gather.extract_gather_inputs``.
    """
    snapshot = validated.snapshot
    immovable: set[Endpoint] = {ExternalRef(ext.name) for ext in snapshot.externals}
    immovable.update(data_of(link) for link in extra_immovable)
    for nid, node_def in validated.node_defs.items():
        for method in node_def.methods:
            for port in method.ports:
                if port.access == "write" and (port.is_event or port.immutable):
                    immovable.add(OutputRef(nid, port.name))
    return frozenset(immovable)


def _compute_instance_order(validated: ValidatedGraph) -> tuple[int, ...]:
    """Construct live instances in dependency order, breaking ties by ascending ID."""
    nodes = validated.snapshot.nodes
    in_degree: dict[int, int] = {}
    dependents: dict[int, list[int]] = defaultdict(list)
    ready: list[int] = []
    transparent: list[int] = []

    def enqueue(nid: int) -> None:
        if isinstance(nodes[nid], NodeCall):
            heapq.heappush(ready, nid)
        else:
            transparent.append(nid)

    # Construction depends on the entire gather, not just the slot read at runtime.
    for nid, node in nodes.items():
        degree = 0
        for link in iter_node_links(node):
            for ep in iter_link_endpoints(link):
                if isinstance(ep, OutputRef):
                    dependents[ep.node_id].append(nid)
                    degree += 1
        in_degree[nid] = degree
        if not degree:
            enqueue(nid)

    order: list[int] = []
    while transparent or ready:
        # Expose every ready instance before choosing the smallest instance ID.
        if transparent:
            nid = transparent.pop()
        else:
            nid = heapq.heappop(ready)
            order.append(nid)
        for dep in dependents.get(nid, ()):
            in_degree[dep] -= 1
            if not in_degree[dep]:
                enqueue(dep)

    if any(in_degree.values()):
        raise ValueError("cycle detected while computing construction order")
    return tuple(order)


def _is_init_written(validated: ValidatedGraph, ref: OutputRef) -> bool:
    node_def = validated.node_defs.get(ref.node_id)
    if node_def is None:
        return False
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
        node_def = prepared.validated.node_defs[call.graph_node_id]
        if not node_def.has_state:
            return ExecutionHints.inline()
    return ExecutionHints()


def _fuse_map_exprs(
    prepared: PreparedGraph, instance_order: tuple[int, ...], graph: ExecutionGraph,
    call_bindings: dict[NodeId, _Binding], next_nid: int,
) -> None:
    """Keep each operation's event dependencies, but execute its code in the loop."""
    groups: dict[int, list[CallId]] = defaultdict(list)
    nodes = prepared.validated.snapshot.nodes
    for i in instance_order:
        node = nodes[i]
        assert isinstance(node, NodeCall)
        if node.map_expr is not None:
            (compute,) = prepared.access_table.calls_for_node(i)
            groups[node.map_expr].append(compute.call_id)

    owners: dict[NodeId, NodeId] = {}
    for members in groups.values():
        if len(members) == 1:
            continue
        loop = NodeId(next_nid)
        next_nid += 1
        # The loop runs wherever any member runs. The original calls are now
        # zero-cost markers, so readers still follow only the results they use.
        graph.add_node(loop, map(NodeId, members))
        graph.set_hints(loop, ExecutionHints(ExecutionClass.INLINE, weight=len(members)))
        call_bindings[loop] = tuple(members)
        for cid in members:
            marker = NodeId(cid)
            owners[marker] = loop
            graph.set_hints(marker, ExecutionHints.synthetic())
            call_bindings[marker] = None
            for edge in graph.node_outputs.pop(marker, ()):
                graph.add_output_edge(loop, edge)
            for edge in graph.edge_consumers.pop(marker, ()):
                graph.add_consumed_edge(loop, edge)
        if loop in graph.edge_consumers:
            graph.edge_consumers[loop].difference_update(graph.node_outputs[loop])

    if owners:
        for nid, deps in graph.nodes.items():
            reader = owners.get(nid, nid)
            for dep in deps:
                writer = owners.get(dep)
                if writer is not None and writer != reader:
                    graph.order_after.setdefault(reader, set()).add(writer)


def lower_schedule(
    prepared: PreparedGraph,
    gather_plan: GatherAllocationPlan | None = None,
    *,
    extra_immovable: Iterable[Link] = (),
    scheduler: SchedulerFactory | None = None,
    cut_config: CutConfig | None = None,
    groups_cold: bool = False,
) -> LoweredSchedule:
    """Lower ``prepared`` (+ gather plan) into construction order and sorted ``ExecutionPlan``s."""
    validated = prepared.validated
    snapshot = validated.snapshot
    if gather_plan is None:
        gather_plan = plan_graph_gathers(
            snapshot,
            extra_immovable=immovable_for_emit(validated, extra_immovable=extra_immovable),
        )

    views: dict[Endpoint, TensorView] = {}

    def view_for(ep: Endpoint) -> TensorView:
        if ep not in views:
            views[ep] = tensor_view(snapshot.nodes, ep)
        return views[ep]

    def copy_element(ep: GatherSource) -> tuple[Endpoint, int] | None:
        if isinstance(ep, ExternalRef):
            return None
        node = ep if isinstance(ep, TensorIndex) else snapshot.nodes[ep.node_id]
        if not isinstance(node, TensorIndex):
            return None
        view = view_for(node.source.ref)
        # A tensor port has the same writers and init boundary for every element.
        # A gather can have a different writer for each slot.
        if isinstance(view.source, OutputRef) and view.source.node_id not in validated.node_defs:
            return None
        return view.source, view.source_index(node)

    # Reserve all slots before wiring reads: graph IDs need not be topological.
    next_nid = len(prepared.access_table)
    copies_by_buffer: dict[int, dict[int, _CopyRun]] = {}
    for buffer_id, copies in groupby(gather_plan.copy_operations, lambda c: c.dest_buffer_id):
        gather = snapshot.nodes[buffer_id]
        assert isinstance(gather, TensorGather)
        elements = ((copy, copy_element(copy.source)) for copy in copies)
        if len(gather.shape) == 1 or min(gather.shape) == 1:
            slots, end = _copy_runs(elements, next_nid)
        else:
            matrix = list(elements)
            slots, end = _copy_runs(matrix, next_nid)
            height = gather.shape[0]
            # Keep contiguous copies of a whole column or at least 16 elements.
            # Replacing them with fewer strided loops slowed both Clang and GCC.
            if end > next_nid + 1 and not any(
                run.source_stride == run.target_stride == 1 and run.count >= min(height, 16)
                for run in slots.values()
            ):
                matrix.sort(key=lambda item: item[0].dest_index % height)
                rows, row_end = _copy_runs(matrix, next_nid)
                if row_end < end:
                    slots, end = rows, row_end
        copies_by_buffer[buffer_id] = slots
        next_nid = end

    graph = ExecutionGraph()
    events, event_ids = _register_events(prepared, graph)
    call_bindings: dict[NodeId, _Binding] = {}
    instance_order = _compute_instance_order(validated)
    ext_handlers: dict[ExternalRef, NodeId] = {
        ext_ref: NodeId(cid) for ext_ref, cid in prepared.external_handler_calls.items()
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

    def read_storage(ep: GatherSource) -> tuple[Endpoint, int | TensorView | None]:
        """Return the root and gather selection: one slot, a slice or None for all."""
        while isinstance(ep, OutputRef):
            node = snapshot.nodes[ep.node_id]
            if isinstance(node, FieldAccess):
                ep = node.source
                continue
            if isinstance(node, TensorIndex):
                ep = node
            elif not isinstance(node, (TensorSlice, TensorReshape, TensorTranspose)):
                return ep, None
            break
        if isinstance(ep, ExternalRef):
            return ep, None
        view = view_for(ep.source.ref if isinstance(ep, TensorIndex) else ep)
        source = view.source
        if isinstance(source, OutputRef) and isinstance(
            snapshot.nodes[source.node_id], TensorGather
        ):
            if isinstance(ep, TensorIndex):
                return source, view.source_index(ep)
            if view.has_slice:
                return source, view
        return source, None

    # 1. Wire each copy to its writers.
    runtime_writers: dict[OutputRef, list[NodeId]] = defaultdict(list)
    for call in prepared.access_table.runtime_calls():
        if call.kind not in _SYNTHETIC_KINDS:
            for wref in call.writes:
                runtime_writers[wref].append(NodeId(call.call_id))

    # Each copy reads either a physical producer or an earlier copy. Resolve construction
    # readiness in propagation order below, once the latter's producer is known.
    copy_sources: dict[NodeId, tuple[_CopyRun, Endpoint | NodeId]] = {}
    for group in gather_plan.copy_source_groups:
        buffer = copies_by_buffer[group.dest_buffer_id]
        starts = [
            run for i in group.dest_indices if (run := buffer[i]).first.dest_index == i
        ]
        if not starts:
            continue
        source, slot = read_storage(group.source)
        upstream: Endpoint | NodeId = source
        if slot is not None:
            assert isinstance(source, OutputRef) and isinstance(slot, int)
            inner = copies_by_buffer.get(source.node_id, {}).get(slot)
            if inner is not None:
                upstream = inner.call_id
            else:
                gather = snapshot.nodes[source.node_id]
                assert isinstance(gather, TensorGather)
                placed = gather.sources[slot]
                assert not isinstance(placed, TensorIndex)
                upstream = placed

        if isinstance(upstream, ExternalRef):
            shared = [ensure_external_handler(upstream)]
        elif isinstance(upstream, OutputRef):
            shared = runtime_writers.get(upstream, [])
        else:
            shared = [upstream]

        # Only separate runs need to share the wait for a multi-writer source.
        if len(shared) > 1 and len(starts) > 1:
            join = NodeId(next_nid)
            next_nid += 1
            graph.add_node(join, shared)
            graph.set_hints(join, ExecutionHints.synthetic())
            call_bindings[join] = None
            shared = [join]
        for run in starts:
            graph.add_node(run.call_id, shared)
            graph.set_hints(run.call_id, ExecutionHints.inline())
            copy_sources[run.call_id] = (run, upstream)

    # 2. Precompute per-method lookup for gather copy dependencies (only if copies exist).
    methods_by_node: dict[int, dict[str, frozenset[str]]] = {}
    if copies_by_buffer:
        for nid, node_def in validated.node_defs.items():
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
                source, selected = read_storage(data_of(link))
                if isinstance(source, OutputRef) and source.node_id in copies_by_buffer:
                    slots = copies_by_buffer[source.node_id]
                    if selected is None:
                        deps_set.update(run.call_id for run in slots.values())
                    elif isinstance(selected, TensorView):
                        for j in selected.source_indices():
                            if (item := slots.get(int(j))) is not None:
                                deps_set.add(item.call_id)
                    elif selected in slots:
                        deps_set.add(slots[selected].call_id)

        if call.kind not in _SYNTHETIC_KINDS:
            for ep in call.upstream_reads:
                if (
                    isinstance(ep, OutputRef) and ep in single_writer_edges
                    and runtime_writers[ep][0] != nid
                ):
                    graph.add_consumed_edge(nid, single_writer_edges[ep])

        triggered = tuple(
            event_ids[ev_ref]
            for ev_ref in call.event_writes
            if ev_ref in event_ids and prepared.event_producers.get(ev_ref) == call.call_id
        )
        graph.add_node(nid, sorted(deps_set))
        if call.kind in (
            CallKind.EVENT_HANDLER,
            CallKind.SYNTHETIC_EXTERNAL_HANDLER,
        ):
            assert call.trigger_event is not None
            graph.set_node_type(
                nid, EventHandler(event=event_ids[call.trigger_event], triggered_events=triggered)
            )
        else:
            graph.set_node_type(nid, PlainNode(triggered_events=triggered))
        graph.set_hints(nid, _hints_for_call(prepared, call))
        call_bindings[nid] = None if call.kind in _SYNTHETIC_KINDS else call.call_id

    for cid, (_, src_ref) in copy_sources.items():
        if isinstance(src_ref, OutputRef) and src_ref in single_writer_edges:
            graph.add_consumed_edge(cid, single_writer_edges[src_ref])

    _fuse_map_exprs(prepared, instance_order, graph, call_bindings, next_nid)

    # 4. Within a construction boundary the same copy-before-read order applies at init.
    def _run_sort(target: ExecutionGraph) -> ExecutionPlan:
        sched = scheduler() if scheduler is not None else None
        if cut_config is not None:
            return topological_sort(target, scheduler=sched, cut_config=cut_config)
        return topological_sort(target, scheduler=sched)

    full_plan = _run_sort(graph)
    init_only: set[NodeId] = set()
    instance_pos = {nid: idx for idx, nid in enumerate(instance_order)}
    init_copies_map: dict[int, list[NodeId]] = defaultdict(list)
    if copy_sources:
        for cid in full_plan.all_nodes():
            if cid not in copy_sources:
                continue
            run, src = copy_sources[cid]
            if isinstance(src, OutputRef):
                owner, ready = src.node_id, _is_init_written(validated, src)
            elif isinstance(src, ExternalRef):
                owner, ready = None, True
            else:
                prior = call_bindings[src]
                assert isinstance(prior, ScheduledCopy)
                owner, ready = prior.source_node_id, prior.source_initialized_at_init
            call_bindings[cid] = ScheduledCopy(
                cid, run.first, owner, ready, run.count, run.source_stride, run.target_stride
            )
            if ready:
                boundary = 0 if owner is None else instance_pos[owner] + 1
                init_copies_map[boundary].append(cid)
                if all(dep in init_only for dep in graph.nodes[cid]):
                    init_only.add(cid)
    init_copies = {b: tuple(cids) for b, cids in sorted(init_copies_map.items())}

    # 5. A fixed slot is already populated. Keeping its unconditional copy as a runtime
    # dependency would pull a reader of a handler's output out of its event frame.
    all_externals = tuple(ext.name for ext in snapshot.externals)
    runtime = full_plan
    if init_only:
        runtime = _run_sort(restrict_to(graph, graph.nodes.keys() - init_only))
    all_slow = groups_cold or any(group.name == "all" for group in snapshot.trigger_groups)
    entries = {"all": Entry(runtime, all_externals, slow=all_slow)}
    reach = None
    for trigger in snapshot.trigger_groups:
        if trigger.name == "all":
            continue
        if reach is None:
            reach = ReachabilityIndex.from_graph(graph)
        seed_evs = [
            event_ids[ext] for name in trigger.externals if (ext := ExternalRef(name)) in event_ids
        ]
        keep = forward_closure(graph, seed_events=seed_evs, index=reach)
        entries[trigger.name] = Entry(
            _run_sort(restrict_to(graph, keep)), trigger.externals, slow=groups_cold or trigger.slow
        )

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
