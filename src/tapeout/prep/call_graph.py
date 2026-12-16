"""Per-method AccessTable and runtime CallGraph lowering over a ValidatedGraph."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

from tapeout.ir.nodes import GraphNode, NodeCall, StructuralConstant, TensorGather, TensorIndex
from tapeout.ir.refs import Endpoint, EventRef, ExternalRef, Link, OutputRef, data_of
from tapeout.prep._ir_walk import (
    NodeCallPortMaps,
    TensorView,
    iter_node_links,
    node_call_port_maps,
    tensor_view,
)
from tapeout.prep.access_table import AccessTable, CallId, CallKind, MethodAccess
from tapeout.prep.errors import GraphValidationError
from tapeout.prep.registry import MethodSpec
from tapeout.prep.validator import ValidatedGraph


@dataclass(frozen=True, slots=True)
class PreparedGraph:
    """Fully prepared graph with dense AccessTable, runtime call DAG, and event metadata."""

    validated: ValidatedGraph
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


@dataclass(frozen=True, slots=True)
class _DepNode:
    """Persistent shared DAG node for O(1) union/prepend of upstream ``Endpoint`` sets."""

    items: tuple[Endpoint, ...] = ()
    children: tuple[_DepNode, ...] = ()


@dataclass(frozen=True, slots=True)
class _ResolvedLinks:
    """Persistent read and trigger DAGs resolved for a transparent IR node or link."""

    reads: _DepNode | None
    triggers: _DepNode | None


@dataclass(frozen=True, slots=True)
class _EmittedCallsState:
    calls: list[MethodAccess]
    node_handler_ids: dict[int, list[CallId]]
    node_external_handlers: dict[int, list[tuple[int, CallId]]]
    runtime_event_writers: dict[OutputRef, list[CallId]]
    runtime_data_writers: dict[OutputRef, list[CallId]]
    call_read_triggers: dict[CallId, tuple[Endpoint, ...]]


def _dep_prepend(ep: Endpoint, parent: _DepNode | None) -> _DepNode:
    if parent is None:
        return _DepNode(items=(ep,))
    if parent.items == (ep,) and not parent.children:
        return parent
    return _DepNode(items=(ep,), children=(parent,))


def _dep_merge(nodes: Sequence[_DepNode]) -> _DepNode | None:
    unique: list[_DepNode] = []
    seen_ids: set[int] = set()
    for node in nodes:
        nid = id(node)
        if nid not in seen_ids:
            seen_ids.add(nid)
            unique.append(node)
    if not unique:
        return None
    if len(unique) == 1:
        return unique[0]
    return _DepNode(children=tuple(unique))


class _TransparentResolver:
    """Stack-safe transparent view/gather resolver backed by shared ``_DepNode`` DAGs.

    - Unary views share their parent's exact ``_DepNode`` references in O(1) time/space.
    - Multi-input gathers build a single shared ``_DepNode`` union without copying descendant
      prefixes, eliminating quadratic blowup on growing gather-view chains.
    - Each ``TensorIndex`` traces its view chain to select one gather element,
      preserving triggers on the views and the selected source.
    - Flattening happens lazily once per consuming method via an iterative visited-id DFS.
    """

    def __init__(self, nodes: Mapping[int, GraphNode]) -> None:
        self._nodes = nodes
        self._memo: dict[int, _ResolvedLinks] = {}
        self._views: dict[int, tuple[TensorView, _DepNode | None]] = {}
        self.resolve_visits: int = 0

    def _effective_links(self, node: GraphNode) -> tuple[tuple[Link, ...], _DepNode | None]:
        """Select a single gather link without copying the view's triggers per element."""
        if not isinstance(node, TensorIndex):
            return tuple(iter_node_links(node)), None
        link = node.source.ref
        base = data_of(link)
        if not isinstance(base, OutputRef):
            return (link,), None
        if base.node_id not in self._views:
            view = tensor_view(self._nodes, base)
            shared = _DepNode(items=view.triggers) if view.triggers else None
            self._views[base.node_id] = (view, shared)
        view, triggers = self._views[base.node_id]
        source = view.source
        if isinstance(source, OutputRef):
            gather = self._nodes[source.node_id]
            if isinstance(gather, TensorGather):
                if isinstance(link, EventRef):
                    triggers = _dep_prepend(link.trigger, triggers)
                return (gather.sources[view.source_index(node)],), triggers
        return (link,), None

    def _is_transparent(self, ep: OutputRef) -> bool:
        return not isinstance(self._nodes[ep.node_id], (NodeCall, StructuralConstant))

    def _resolve_endpoint_from_memo(self, ep: Endpoint) -> _ResolvedLinks:
        if isinstance(ep, OutputRef) and self._is_transparent(ep):
            return self._memo[ep.node_id]
        return _ResolvedLinks(reads=_DepNode(items=(ep,)), triggers=None)

    def _resolve_link_from_memo(self, link: Link) -> _ResolvedLinks:
        if isinstance(link, EventRef):
            inner = self._resolve_endpoint_from_memo(link.data)
            return _ResolvedLinks(
                reads=inner.reads,
                triggers=_dep_prepend(link.trigger, inner.triggers),
            )
        return self._resolve_endpoint_from_memo(link)

    def _merge_parts(self, parts: Sequence[_ResolvedLinks]) -> _ResolvedLinks:
        if not parts:
            return _ResolvedLinks(reads=None, triggers=None)
        if len(parts) == 1:
            return parts[0]
        read_nodes = [p.reads for p in parts if p.reads is not None]
        trig_nodes = [p.triggers for p in parts if p.triggers is not None]
        return _ResolvedLinks(
            reads=_dep_merge(read_nodes),
            triggers=_dep_merge(trig_nodes),
        )

    def _resolve_transparent_node(self, start: OutputRef) -> _ResolvedLinks:
        if start.node_id in self._memo:
            return self._memo[start.node_id]

        stack: list[tuple[int, tuple[Link, ...] | None, _DepNode | None]] = [
            (start.node_id, None, None)
        ]
        while stack:
            nid, links, triggers = stack.pop()
            if nid in self._memo:
                continue
            if links is None:
                links, triggers = self._effective_links(self._nodes[nid])
                stack.append((nid, links, triggers))
                for src_link in links:
                    ep = data_of(src_link)
                    if (
                        isinstance(ep, OutputRef)
                        and ep.node_id not in self._memo
                        and self._is_transparent(ep)
                    ):
                        stack.append((ep.node_id, None, None))
            else:
                self.resolve_visits += len(links)
                if len(links) == 1 and triggers is None:
                    self._memo[nid] = self._resolve_link_from_memo(links[0])
                else:
                    parts = [self._resolve_link_from_memo(src) for src in links]
                    if triggers is not None:
                        parts.append(_ResolvedLinks(reads=None, triggers=triggers))
                    self._memo[nid] = self._merge_parts(parts)

        return self._memo[start.node_id]

    def resolve_link(self, link: Link) -> _ResolvedLinks:
        ep = data_of(link)
        if isinstance(ep, OutputRef) and self._is_transparent(ep):
            self._resolve_transparent_node(ep)
        return self._resolve_link_from_memo(link)

    def flatten(self, root: _DepNode | None) -> tuple[Endpoint, ...]:
        """Flatten a shared ``_DepNode`` DAG once via iterative DFS, visiting each node once."""
        if root is None:
            return ()
        result: list[Endpoint] = []
        seen_items: set[Endpoint] = set()
        seen_ids: set[int] = set()
        stack: list[_DepNode] = [root]
        while stack:
            node = stack.pop()
            nid = id(node)
            if nid in seen_ids:
                continue
            seen_ids.add(nid)
            self.resolve_visits += 1
            for item in node.items:
                if item not in seen_items:
                    seen_items.add(item)
                    result.append(item)
            for child in reversed(node.children):
                if id(child) not in seen_ids:
                    stack.append(child)
        return tuple(result)

    def resolve_method(
        self,
        port_maps: NodeCallPortMaps,
        method: MethodSpec,
    ) -> tuple[tuple[Endpoint, ...], tuple[Endpoint, ...]]:
        """Return flattened ``(upstream_reads, read_triggers)`` for ``method``."""
        parts: list[_ResolvedLinks] = []
        for port in method.ports:
            if port.access != "read" or port.is_param:
                continue
            if port.kind == "scalar":
                link = port_maps.inputs.get(port.name)
                if link is not None:
                    parts.append(self.resolve_link(link))
            elif port.kind == "tensor":
                tspec = port_maps.tensor_inputs.get(port.name)
                if tspec is not None:
                    parts.append(self.resolve_link(tspec.ref))
            elif port.kind == "event_payload":
                ev = port_maps.events.get(port.name)
                if ev is not None:
                    parts.append(self.resolve_link(ev.data))
            elif port.kind == "event_tensor_payload":
                tev = port_maps.tensor_events.get(port.name)
                if tev is not None:
                    parts.append(self.resolve_link(tev.ref.data))
            elif port.kind == "aggregate_scalar":
                links = port_maps.aggregate_inputs.get(port.name)
                if links is not None:
                    parts.extend(self.resolve_link(item) for item in links)
            elif port.kind == "aggregate_tensor":
                tspecs = port_maps.aggregate_tensor_inputs.get(port.name)
                if tspecs is not None:
                    parts.extend(self.resolve_link(item.ref) for item in tspecs)

        merged = self._merge_parts(parts)
        return self.flatten(merged.reads), self.flatten(merged.triggers)


def _emit_call(
    calls: list[MethodAccess],
    *,
    graph_node_id: int | None,
    kind: CallKind,
    method_name: str,
    event_port: str | None,
    upstream_reads: tuple[Endpoint, ...],
    writes: tuple[OutputRef, ...],
    event_writes: tuple[OutputRef, ...],
    trigger_event: Endpoint | None,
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
            upstream_reads=upstream_reads,
            writes=writes,
            event_writes=event_writes,
            trigger_event=trigger_event,
            external_name=external_name,
        )
    )
    return call_id


def _method_writes(
    graph_node_id: int,
    method: MethodSpec,
) -> tuple[tuple[OutputRef, ...], tuple[OutputRef, ...]]:
    writes: list[OutputRef] = []
    event_writes: list[OutputRef] = []
    for port in method.ports:
        if port.access != "write":
            continue
        ref = OutputRef(node_id=graph_node_id, port=port.name)
        writes.append(ref)
        if port.is_event:
            event_writes.append(ref)
    return tuple(writes), tuple(event_writes)


def _wired_event_trigger(
    port_maps: NodeCallPortMaps, method: MethodSpec
) -> tuple[str | None, Endpoint | None]:
    """Return `(event_port, trigger_event)` for an event method, or `(None, None)`."""
    if method.kind != "event" or method.event_port is None:
        return None, None
    ev_port = method.event_port
    wired_ev = port_maps.events.get(ev_port)
    if wired_ev is None:
        wired_tev = port_maps.tensor_events.get(ev_port)
        wired_ev = wired_tev.ref if wired_tev is not None else None
    return ev_port, (wired_ev.trigger if wired_ev is not None else None)


def _emit_node_calls(
    validated: ValidatedGraph,
    resolver: _TransparentResolver,
    ext_decl_order: Mapping[str, int],
) -> _EmittedCallsState:
    """Phase 1: Emit per-method calls for every live ``NodeCall`` in ascending node-ID order."""
    calls: list[MethodAccess] = []
    node_handler_ids: dict[int, list[CallId]] = {}
    node_external_handlers: dict[int, list[tuple[int, CallId]]] = {}
    runtime_event_writers: dict[OutputRef, list[CallId]] = {}
    runtime_data_writers: dict[OutputRef, list[CallId]] = {}
    call_read_triggers: dict[CallId, tuple[Endpoint, ...]] = {}

    kind_order = {"init": 0, "event": 1, "compute": 2, "cleanup": 3}
    call_kind_map = {
        "init": CallKind.INIT,
        "event": CallKind.EVENT_HANDLER,
        "compute": CallKind.COMPUTE,
        "cleanup": CallKind.CLEANUP,
    }

    for nid, node in validated.snapshot.nodes.items():
        if not isinstance(node, NodeCall):
            continue
        node_def = validated.registry.nodes[node.definition]
        port_maps = node_call_port_maps(node)
        emitted = sorted(node_def.methods, key=lambda m: kind_order[m.kind])

        for method in emitted:
            # 1. Resolve upstream reads/triggers, writes, and event trigger endpoint.
            upstream_reads, read_triggers = resolver.resolve_method(port_maps, method)
            writes, event_writes = _method_writes(nid, method)
            ev_port, trigger_event = _wired_event_trigger(port_maps, method)

            cid = _emit_call(
                calls,
                graph_node_id=nid,
                kind=call_kind_map[method.kind],
                method_name=method.name,
                event_port=ev_port,
                upstream_reads=upstream_reads,
                writes=writes,
                event_writes=event_writes,
                trigger_event=trigger_event,
            )

            # 2. Index runtime writers, read triggers, and per-node handler lists.
            if method.kind in ("compute", "event"):
                if read_triggers:
                    call_read_triggers[cid] = read_triggers
                for wref in writes:
                    runtime_data_writers.setdefault(wref, []).append(cid)
                for ev_ref in event_writes:
                    runtime_event_writers.setdefault(ev_ref, []).append(cid)

            if method.kind == "event":
                node_handler_ids.setdefault(nid, []).append(cid)
                if isinstance(trigger_event, ExternalRef):
                    node_external_handlers.setdefault(nid, []).append(
                        (ext_decl_order[trigger_event.name], cid)
                    )

    return _EmittedCallsState(
        calls=calls,
        node_handler_ids=node_handler_ids,
        node_external_handlers=node_external_handlers,
        runtime_event_writers=runtime_event_writers,
        runtime_data_writers=runtime_data_writers,
        call_read_triggers=call_read_triggers,
    )


def _synthesize_event_joins(
    state: _EmittedCallsState,
) -> tuple[dict[OutputRef, CallId], dict[CallId, tuple[CallId, ...]]]:
    """Phase 2: Assign one producer per internal event, adding joins for multi-writer events."""
    event_producers: dict[OutputRef, CallId] = {}
    join_deps: dict[CallId, tuple[CallId, ...]] = {}
    for ev_ref, writer_ids in state.runtime_event_writers.items():
        unique_writers = tuple(sorted(set(writer_ids)))
        if len(unique_writers) == 1:
            event_producers[ev_ref] = unique_writers[0]
        else:
            join_id = _emit_call(
                state.calls,
                graph_node_id=ev_ref.node_id,
                kind=CallKind.SYNTHETIC_EVENT_JOIN,
                method_name=f"__event_join__:{ev_ref.port}",
                event_port=ev_ref.port,
                upstream_reads=(),
                writes=(),
                event_writes=(ev_ref,),
                trigger_event=None,
            )
            event_producers[ev_ref] = join_id
            join_deps[join_id] = unique_writers
    return event_producers, join_deps


def _consumed_external_and_event_markers(
    call: MethodAccess,
    read_triggers: tuple[Endpoint, ...],
) -> tuple[list[ExternalRef], list[OutputRef]]:
    """Return the exact external and internal-event markers consumed by ``call``'s dependencies.

    Shared by marker synthesis and dependency wiring so no unreferenced synthetic marker
    is ever allocated (e.g., an ``EVENT_HANDLER`` triggered solely by ``tick`` skips its
    own trigger and matching payload and therefore requires no synthetic ``tick`` marker).
    """
    ext_markers: list[ExternalRef] = []
    ev_markers: list[OutputRef] = []
    is_handler = call.kind == CallKind.EVENT_HANDLER

    for ep in call.upstream_reads:
        if isinstance(ep, ExternalRef) and not (is_handler and ep == call.trigger_event):
            ext_markers.append(ep)

    for trig in read_triggers:
        if is_handler and trig == call.trigger_event:
            continue
        if isinstance(trig, ExternalRef):
            ext_markers.append(trig)
        else:
            ev_markers.append(trig)

    return ext_markers, ev_markers


def _synthesize_trigger_handlers(
    validated: ValidatedGraph,
    state: _EmittedCallsState,
    event_producers: Mapping[OutputRef, CallId],
) -> tuple[dict[ExternalRef, CallId], dict[OutputRef, CallId], dict[CallId, tuple[CallId, ...]]]:
    """Phase 3: Allocate synthetic external and internal-event markers only where consumed."""
    needed_externals: set[str] = set()
    needed_internal_events: set[OutputRef] = set()

    for call in state.calls:
        if call.kind not in (CallKind.COMPUTE, CallKind.EVENT_HANDLER):
            continue
        exts, evs = _consumed_external_and_event_markers(
            call, state.call_read_triggers.get(call.call_id, ())
        )
        needed_externals.update(e.name for e in exts)
        needed_internal_events.update(evs)

    external_handler_calls: dict[ExternalRef, CallId] = {}
    for ext in validated.snapshot.externals:
        if ext.name not in needed_externals:
            continue
        ext_ref = ExternalRef(ext.name)
        external_handler_calls[ext_ref] = _emit_call(
            state.calls,
            graph_node_id=None,
            kind=CallKind.SYNTHETIC_EXTERNAL_HANDLER,
            method_name=f"__external_handler__:{ext.name}",
            event_port=None,
            upstream_reads=(),
            writes=(),
            event_writes=(),
            trigger_event=ext_ref,
            external_name=ext.name,
        )

    event_handler_calls: dict[OutputRef, CallId] = {}
    syn_ev_deps: dict[CallId, tuple[CallId, ...]] = {}
    for ev_ref in sorted(needed_internal_events, key=lambda r: (r.node_id, r.port)):
        producer_id = event_producers.get(ev_ref)
        if producer_id is None:
            raise GraphValidationError(
                f"EventRef trigger ({ev_ref.node_id}, {ev_ref.port!r}) has no active "
                f"runtime event producer",
                node_id=ev_ref.node_id,
                port=ev_ref.port,
            )
        syn_ev_id = _emit_call(
            state.calls,
            graph_node_id=ev_ref.node_id,
            kind=CallKind.SYNTHETIC_EVENT_HANDLER,
            method_name=f"__event_handler__:{ev_ref.port}",
            event_port=ev_ref.port,
            upstream_reads=(),
            writes=(),
            event_writes=(),
            trigger_event=ev_ref,
        )
        event_handler_calls[ev_ref] = syn_ev_id
        syn_ev_deps[syn_ev_id] = (producer_id,)

    return external_handler_calls, event_handler_calls, syn_ev_deps


def _compute_runtime_call_deps(
    call: MethodAccess,
    state: _EmittedCallsState,
    event_producers: Mapping[OutputRef, CallId],
    external_handler_calls: Mapping[ExternalRef, CallId],
    event_handler_calls: Mapping[OutputRef, CallId],
    ext_decl_order: Mapping[str, int],
) -> tuple[CallId, ...]:
    """Compute sorted scheduling dependencies for one non-synthetic COMPUTE/EVENT_HANDLER call."""
    deps: set[CallId] = set()

    # 1. Data-read dependencies on all runtime writers of each upstream OutputRef.
    for ep in call.upstream_reads:
        if isinstance(ep, OutputRef):
            deps.update(state.runtime_data_writers.get(ep, ()))

    # 2. Synthetic marker dependencies for consumed externals and read-side triggers.
    ext_markers, ev_markers = _consumed_external_and_event_markers(
        call, state.call_read_triggers.get(call.call_id, ())
    )
    for ext_ref in ext_markers:
        deps.add(external_handler_calls[ext_ref])
    for ev_ref in ev_markers:
        deps.add(event_handler_calls[ev_ref])

    # 3. Internal event trigger producer dependency.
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

    # 4. Same-node ordering: external handler declaration order + handlers-before-compute.
    if (
        call.kind == CallKind.EVENT_HANDLER
        and call.graph_node_id is not None
        and isinstance(call.trigger_event, ExternalRef)
    ):
        my_order = ext_decl_order[call.trigger_event.name]
        for earlier_order, earlier_cid in state.node_external_handlers.get(call.graph_node_id, ()):
            if earlier_order < my_order:
                deps.add(earlier_cid)

    if call.kind == CallKind.COMPUTE and call.graph_node_id is not None:
        deps.update(state.node_handler_ids.get(call.graph_node_id, ()))

    deps.discard(call.call_id)
    return tuple(sorted(deps))


def _build_call_deps(
    access_table: AccessTable,
    state: _EmittedCallsState,
    event_producers: Mapping[OutputRef, CallId],
    join_deps: Mapping[CallId, tuple[CallId, ...]],
    external_handler_calls: Mapping[ExternalRef, CallId],
    event_handler_calls: Mapping[OutputRef, CallId],
    syn_ev_deps: Mapping[CallId, tuple[CallId, ...]],
    ext_decl_order: Mapping[str, int],
) -> dict[CallId, tuple[CallId, ...]]:
    """Phase 4: Compute deterministic runtime scheduling dependencies for every runtime call."""
    call_deps: dict[CallId, tuple[CallId, ...]] = {}
    for call in access_table.runtime_calls():
        if call.kind == CallKind.SYNTHETIC_EVENT_JOIN:
            call_deps[call.call_id] = join_deps[call.call_id]
        elif call.kind == CallKind.SYNTHETIC_EXTERNAL_HANDLER:
            call_deps[call.call_id] = ()
        elif call.kind == CallKind.SYNTHETIC_EVENT_HANDLER:
            call_deps[call.call_id] = syn_ev_deps[call.call_id]
        else:
            call_deps[call.call_id] = _compute_runtime_call_deps(
                call,
                state,
                event_producers,
                external_handler_calls,
                event_handler_calls,
                ext_decl_order,
            )
    return call_deps


def _collect_external_events(
    validated: ValidatedGraph,
    access_table: AccessTable,
    external_handler_calls: Mapping[ExternalRef, CallId],
) -> tuple[frozenset[ExternalRef], dict[str, tuple[ExternalRef, ...]]]:
    """Phase 5: Collect all referenced external events and trigger-group seeds."""
    external_events: set[ExternalRef] = set(external_handler_calls)
    for call in access_table:
        if isinstance(call.trigger_event, ExternalRef):
            external_events.add(call.trigger_event)
    for node in validated.snapshot.nodes.values():
        for link in iter_node_links(node):
            if isinstance(link, EventRef) and isinstance(link.trigger, ExternalRef):
                external_events.add(link.trigger)
    for out_decl in validated.snapshot.outputs:
        if isinstance(out_decl.ref, EventRef) and isinstance(out_decl.ref.trigger, ExternalRef):
            external_events.add(out_decl.ref.trigger)

    trigger_group_seeds: dict[str, tuple[ExternalRef, ...]] = {}
    for group_name, ext_names in validated.snapshot.trigger_groups:
        seeds = tuple(ExternalRef(ext_name) for ext_name in ext_names)
        trigger_group_seeds[group_name] = seeds
        external_events.update(seeds)

    return frozenset(external_events), trigger_group_seeds


def build_access_table_and_call_graph(validated: ValidatedGraph) -> PreparedGraph:
    """Lower a ``ValidatedGraph`` into a per-method ``AccessTable`` and runtime call DAG."""
    resolver = _TransparentResolver(validated.snapshot.nodes)
    ext_decl_order = {ext.name: idx for idx, ext in enumerate(validated.snapshot.externals)}

    state = _emit_node_calls(validated, resolver, ext_decl_order)
    event_producers, join_deps = _synthesize_event_joins(state)
    external_handler_calls, event_handler_calls, syn_ev_deps = _synthesize_trigger_handlers(
        validated, state, event_producers
    )
    access_table = AccessTable(tuple(state.calls))
    call_deps = _build_call_deps(
        access_table,
        state,
        event_producers,
        join_deps,
        external_handler_calls,
        event_handler_calls,
        syn_ev_deps,
        ext_decl_order,
    )
    external_events, trigger_group_seeds = _collect_external_events(
        validated, access_table, external_handler_calls
    )

    return PreparedGraph(
        validated=validated,
        access_table=access_table,
        call_deps=call_deps,
        event_producers=event_producers,
        external_events=external_events,
        trigger_group_seeds=trigger_group_seeds,
        external_handler_calls=external_handler_calls,
        event_handler_calls=event_handler_calls,
    )
