"""Per-method AccessTable and runtime CallGraph lowering over a ValidatedGraph."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

from tapeout.ir.nodes import (
    GatherSource,
    GraphNode,
    NodeCall,
    TensorGather,
    TensorIndex,
    TensorSlice,
)
from tapeout.ir.refs import Endpoint, EventRef, ExternalRef, OutputRef
from tapeout.ir.tensor_view import TensorView, tensor_view
from tapeout.prep._ir_walk import NodeCallPortMaps, node_call_port_maps, transparent_sources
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
    external_handler_calls: Mapping[ExternalRef, CallId]

    def __post_init__(self) -> None:
        object.__setattr__(self, "call_deps", MappingProxyType(dict(self.call_deps)))
        object.__setattr__(
            self, "event_producers", MappingProxyType(dict(self.event_producers))
        )
        object.__setattr__(
            self,
            "external_handler_calls",
            MappingProxyType(dict(self.external_handler_calls)),
        )


@dataclass(frozen=True, slots=True)
class _DepNode:
    """Shared subtree of upstream data dependencies."""

    items: tuple[Endpoint, ...] = ()
    children: tuple[_DepNode, ...] = ()


@dataclass(frozen=True, slots=True)
class _EmittedCallsState:
    calls: list[MethodAccess]
    node_handler_ids: dict[int, list[CallId]]
    node_external_handlers: dict[int, list[tuple[int, CallId]]]
    runtime_event_writers: dict[OutputRef, list[CallId]]
    runtime_data_writers: dict[OutputRef, list[CallId]]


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

    - Reshapes and transposes share their parent's ``_DepNode`` in O(1) time/space.
    - Multi-input gathers build a single shared ``_DepNode`` union without copying descendant
      prefixes, eliminating quadratic blowup on growing gather-view chains.
    - Indices and slices trace their view chains to select the gather elements they read.
    - Flattening happens lazily once per consuming method via an iterative visited-id DFS.
    """

    def __init__(self, nodes: Mapping[int, GraphNode]) -> None:
        self._nodes = nodes
        self._memo: dict[int, _DepNode] = {}
        self._views: dict[OutputRef, TensorView] = {}
        self._slots: dict[tuple[int, int], Endpoint] = {}

    def _view(self, base: OutputRef) -> TensorView:
        if base not in self._views:
            self._views[base] = tensor_view(self._nodes, base)
        return self._views[base]

    def _source(self, source: GatherSource) -> Endpoint:
        # Share the producer of every slot along a chain of indexed stacks.
        path: list[tuple[int, int]] | None = None
        while isinstance(source, TensorIndex):
            base = source.source.ref
            if isinstance(base, ExternalRef):
                source = base
                break
            view = self._view(base)
            if isinstance(view.source, ExternalRef):
                source = view.source
                break
            gather = self._nodes[view.source.node_id]
            if not isinstance(gather, TensorGather):
                source = view.source
                break
            key = (view.source.node_id, view.source_index(source))
            if key in self._slots:
                source = self._slots[key]
                break
            if path is None:
                path = []
            path.append(key)
            source = gather.sources[key[1]]
        if path:
            for key in path:
                self._slots[key] = source
        return source

    def _sources(self, nid: int) -> tuple[Endpoint, ...]:
        node = self._nodes[nid]
        if isinstance(node, TensorGather):
            return tuple(dict.fromkeys(self._source(s) for s in node.sources))
        if isinstance(node, TensorIndex):
            return (self._source(node),)
        if isinstance(node, TensorSlice) and isinstance(node.source.ref, OutputRef):
            view = self._view(OutputRef(nid, "value"))
            if isinstance(view.source, OutputRef):
                gather = self._nodes[view.source.node_id]
                if isinstance(gather, TensorGather):
                    return tuple(dict.fromkeys(
                        self._source(gather.sources[j]) for j in view.source_indices()
                    ))
            return (view.source,)
        return tuple(transparent_sources(node))

    def _is_transparent(self, ep: OutputRef) -> bool:
        return not isinstance(self._nodes[ep.node_id], NodeCall)

    def _resolved(self, ep: Endpoint) -> _DepNode:
        if isinstance(ep, OutputRef) and ep.node_id in self._memo:
            return self._memo[ep.node_id]
        return _DepNode(items=(ep,))

    def resolve_link(self, ep: Endpoint) -> _DepNode:
        if not isinstance(ep, OutputRef) or not self._is_transparent(ep):
            return _DepNode(items=(ep,))
        if ep.node_id in self._memo:
            return self._memo[ep.node_id]
        stack: list[tuple[int, tuple[Endpoint, ...] | None]] = [(ep.node_id, None)]
        while stack:
            nid, sources = stack.pop()
            if nid in self._memo:
                continue
            if sources is None:
                sources = self._sources(nid)
                stack.append((nid, sources))
                for src in sources:
                    if (
                        isinstance(src, OutputRef)
                        and src.node_id not in self._memo
                        and self._is_transparent(src)
                    ):
                        stack.append((src.node_id, None))
            else:
                if len(sources) == 1:
                    self._memo[nid] = self._resolved(sources[0])
                else:
                    self._memo[nid] = _DepNode(
                        children=tuple(self._resolved(src) for src in sources)
                    )
        return self._memo[ep.node_id]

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
    ) -> tuple[Endpoint, ...]:
        """Resolve all data reads, including the payloads of event ports."""
        parts: list[_DepNode] = []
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

        return self.flatten(_dep_merge(parts))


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

    kind_order = {"init": 0, "event": 1, "compute": 2}
    call_kind_map = {
        "init": CallKind.INIT,
        "event": CallKind.EVENT_HANDLER,
        "compute": CallKind.COMPUTE,
    }

    for nid, node in validated.snapshot.nodes.items():
        if not isinstance(node, NodeCall):
            continue
        node_def = validated.node_defs[nid]
        port_maps = node_call_port_maps(node)
        methods = (m for m in node_def.methods if m.kind != "cleanup")
        emitted = sorted(methods, key=lambda m: kind_order[m.kind])

        for method in emitted:
            upstream_reads = resolver.resolve_method(port_maps, method)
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

            if method.kind in ("compute", "event"):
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


def _external_reads(call: MethodAccess) -> Iterator[ExternalRef]:
    """A handler already waits for its own trigger, even when it also reads its data."""
    for ep in call.upstream_reads:
        if isinstance(ep, ExternalRef) and ep != call.trigger_event:
            yield ep


def _synthesize_external_handlers(
    validated: ValidatedGraph,
    state: _EmittedCallsState,
) -> dict[ExternalRef, CallId]:
    """Phase 3: Allocate external readiness markers only where consumed."""
    needed_externals = {
        ep.name
        for call in state.calls
        if call.kind in (CallKind.COMPUTE, CallKind.EVENT_HANDLER)
        for ep in _external_reads(call)
    }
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

    return external_handler_calls


def _compute_runtime_call_deps(
    call: MethodAccess,
    state: _EmittedCallsState,
    event_producers: Mapping[OutputRef, CallId],
    external_handler_calls: Mapping[ExternalRef, CallId],
    ext_decl_order: Mapping[str, int],
) -> tuple[CallId, ...]:
    """Compute sorted scheduling dependencies for one non-synthetic COMPUTE/EVENT_HANDLER call."""
    deps: set[CallId] = set()

    # 1. Data-read dependencies on all runtime writers of each upstream OutputRef.
    for ep in call.upstream_reads:
        if isinstance(ep, OutputRef):
            deps.update(state.runtime_data_writers.get(ep, ()))

    # 2. External data readiness.
    deps.update(external_handler_calls[ep] for ep in _external_reads(call))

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
    ext_decl_order: Mapping[str, int],
) -> dict[CallId, tuple[CallId, ...]]:
    """Phase 4: Compute deterministic runtime scheduling dependencies for every runtime call."""
    call_deps: dict[CallId, tuple[CallId, ...]] = {}
    for call in access_table.runtime_calls():
        if call.kind == CallKind.SYNTHETIC_EVENT_JOIN:
            call_deps[call.call_id] = join_deps[call.call_id]
        elif call.kind == CallKind.SYNTHETIC_EXTERNAL_HANDLER:
            call_deps[call.call_id] = ()
        else:
            call_deps[call.call_id] = _compute_runtime_call_deps(
                call,
                state,
                event_producers,
                external_handler_calls,
                ext_decl_order,
            )
    return call_deps


def _collect_external_events(
    validated: ValidatedGraph,
    access_table: AccessTable,
    external_handler_calls: Mapping[ExternalRef, CallId],
) -> frozenset[ExternalRef]:
    """Phase 5: Collect all referenced external events."""
    external_events: set[ExternalRef] = set(external_handler_calls)
    for call in access_table:
        if isinstance(call.trigger_event, ExternalRef):
            external_events.add(call.trigger_event)
    for out_decl in validated.snapshot.outputs:
        if isinstance(out_decl.ref, EventRef) and isinstance(out_decl.ref.trigger, ExternalRef):
            external_events.add(out_decl.ref.trigger)

    for _, ext_names in validated.snapshot.trigger_groups:
        external_events.update(ExternalRef(name) for name in ext_names)

    return frozenset(external_events)


def build_access_table_and_call_graph(validated: ValidatedGraph) -> PreparedGraph:
    """Lower a ``ValidatedGraph`` into a per-method ``AccessTable`` and runtime call DAG."""
    resolver = _TransparentResolver(validated.snapshot.nodes)
    ext_decl_order = {ext.name: idx for idx, ext in enumerate(validated.snapshot.externals)}

    state = _emit_node_calls(validated, resolver, ext_decl_order)
    event_producers, join_deps = _synthesize_event_joins(state)
    external_handler_calls = _synthesize_external_handlers(validated, state)
    access_table = AccessTable(tuple(state.calls))
    call_deps = _build_call_deps(
        access_table,
        state,
        event_producers,
        join_deps,
        external_handler_calls,
        ext_decl_order,
    )

    return PreparedGraph(
        validated=validated,
        access_table=access_table,
        call_deps=call_deps,
        event_producers=event_producers,
        external_events=_collect_external_events(validated, access_table, external_handler_calls),
        external_handler_calls=external_handler_calls,
    )
