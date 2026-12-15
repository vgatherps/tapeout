"""Visibility-root dead code elimination (DCE) and dense node-ID compaction."""

from __future__ import annotations

import dataclasses
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

from tapeout.ir.nodes import (
    EventTensorSpec,
    FieldAccess,
    GraphNode,
    NodeCall,
    OutputDecl,
    TensorGather,
    TensorIndex,
    TensorReshape,
    TensorSlice,
    TensorSpec,
    TensorTranspose,
)
from tapeout.ir.refs import Endpoint, EventRef, Link, OutputRef
from tapeout.prep._ir_walk import active_read_ports, iter_link_endpoints, iter_node_links
from tapeout.prep.errors import GraphValidationError
from tapeout.prep.registry import NodeRegistry
from tapeout.prep.snapshot import GraphSnapshot
from tapeout.prep.validator import FieldResolution, ValidatedGraph, ValueTypeInfo


@dataclass(frozen=True, slots=True)
class CompactedGraph:
    """Result of DCE and dense node-ID compaction (0..M-1 in ascending original order)."""

    snapshot: GraphSnapshot
    registry: NodeRegistry
    field_resolutions: Mapping[int, FieldResolution]
    old_to_new: Mapping[int, int]
    new_to_old: tuple[int, ...]
    node_output_types: Mapping[tuple[int, str], ValueTypeInfo] = field(
        default_factory=lambda: MappingProxyType({})
    )

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "field_resolutions", MappingProxyType(dict(self.field_resolutions))
        )
        object.__setattr__(self, "old_to_new", MappingProxyType(dict(self.old_to_new)))
        object.__setattr__(
            self, "node_output_types", MappingProxyType(dict(self.node_output_types))
        )


def _remap_endpoint(ep: Endpoint, old_to_new: Mapping[int, int]) -> Endpoint:
    if isinstance(ep, OutputRef):
        return OutputRef(node_id=old_to_new[ep.node_id], port=ep.port)
    return ep


def _remap_event_ref(ev: EventRef, old_to_new: Mapping[int, int]) -> EventRef:
    return EventRef(
        trigger=_remap_endpoint(ev.trigger, old_to_new),
        data=_remap_endpoint(ev.data, old_to_new),
    )


def _remap_link(link: Link, old_to_new: Mapping[int, int]) -> Link:
    if isinstance(link, EventRef):
        return _remap_event_ref(link, old_to_new)
    return _remap_endpoint(link, old_to_new)


def _remap_tensor_spec(spec: TensorSpec, old_to_new: Mapping[int, int]) -> TensorSpec:
    return TensorSpec(ref=_remap_link(spec.ref, old_to_new), shape=spec.shape)


def _remap_event_tensor_spec(
    spec: EventTensorSpec, old_to_new: Mapping[int, int]
) -> EventTensorSpec:
    return EventTensorSpec(ref=_remap_event_ref(spec.ref, old_to_new), shape=spec.shape)


def _remap_node(
    node: GraphNode,
    old_to_new: Mapping[int, int],
    *,
    active_reads: frozenset[str] | None,
) -> GraphNode:
    if isinstance(node, NodeCall):
        allowed = active_reads if active_reads is not None else frozenset()
        return dataclasses.replace(
            node,
            inputs=tuple((k, _remap_link(v, old_to_new)) for k, v in node.inputs if k in allowed),
            tensor_inputs=tuple(
                (k, _remap_tensor_spec(v, old_to_new))
                for k, v in node.tensor_inputs
                if k in allowed
            ),
            aggregate_inputs=tuple(
                (k, tuple(_remap_link(item, old_to_new) for item in vs))
                for k, vs in node.aggregate_inputs
                if k in allowed
            ),
            aggregate_tensor_inputs=tuple(
                (k, tuple(_remap_tensor_spec(item, old_to_new) for item in vs))
                for k, vs in node.aggregate_tensor_inputs
                if k in allowed
            ),
            events=tuple(
                (k, _remap_event_ref(v, old_to_new)) for k, v in node.events if k in allowed
            ),
            tensor_events=tuple(
                (k, _remap_event_tensor_spec(v, old_to_new))
                for k, v in node.tensor_events
                if k in allowed
            ),
        )
    if isinstance(node, FieldAccess):
        return dataclasses.replace(node, source=_remap_link(node.source, old_to_new))
    if isinstance(node, (TensorIndex, TensorSlice, TensorReshape, TensorTranspose)):
        return dataclasses.replace(node, source=_remap_tensor_spec(node.source, old_to_new))
    if isinstance(node, TensorGather):
        return dataclasses.replace(
            node, sources=tuple(_remap_link(s, old_to_new) for s in node.sources)
        )
    raise TypeError(f"unsupported GraphNode: {node!r}")


def _collect_visibility_roots(
    snapshot: GraphSnapshot,
    registry: NodeRegistry,
    extra_roots: Collection[int],
) -> list[int]:
    """Collect initial live root node IDs from extra_roots, outputs, and always_live nodes."""
    num_nodes = len(snapshot.nodes)
    roots: list[int] = []

    for root_id in extra_roots:
        if isinstance(root_id, bool) or not isinstance(root_id, int):
            raise GraphValidationError(f"extra_roots entries must be int node IDs, got {root_id!r}")
        if not (0 <= root_id < num_nodes):
            raise GraphValidationError(
                f"extra_roots node_id {root_id} out of range (0..{num_nodes - 1})",
                node_id=root_id,
            )
        roots.append(root_id)

    for out_decl in snapshot.outputs:
        for ep in iter_link_endpoints(out_decl.ref):
            if isinstance(ep, OutputRef):
                roots.append(ep.node_id)

    for nid, node in enumerate(snapshot.nodes):
        if isinstance(node, NodeCall) and registry.nodes[node.definition].always_live:
            roots.append(nid)

    return roots


def _trace_live_subgraph(
    snapshot: GraphSnapshot,
    registry: NodeRegistry,
    initial_roots: list[int],
) -> tuple[set[int], dict[int, frozenset[str]]]:
    """Backward-traverse active-method links from roots to find all live nodes."""
    live: set[int] = set()
    worklist: list[int] = []
    for root_id in initial_roots:
        if root_id not in live:
            live.add(root_id)
            worklist.append(root_id)

    active_reads_by_old_id: dict[int, frozenset[str]] = {}
    while worklist:
        cur_id = worklist.pop()
        cur_node = snapshot.nodes[cur_id]
        reads: frozenset[str] | None = None
        if isinstance(cur_node, NodeCall):
            reads = active_read_ports(registry.nodes[cur_node.definition], cur_node)
            active_reads_by_old_id[cur_id] = reads
        for link in iter_node_links(cur_node, allowed_ports=reads):
            for ep in iter_link_endpoints(link):
                if isinstance(ep, OutputRef) and ep.node_id not in live:
                    live.add(ep.node_id)
                    worklist.append(ep.node_id)

    return live, active_reads_by_old_id


def _compact_validated_graph(
    validated: ValidatedGraph,
    live: set[int],
    active_reads_by_old_id: Mapping[int, frozenset[str]],
) -> CompactedGraph:
    """Remap surviving nodes, outputs, field resolutions, and output types to dense 0..M-1."""
    snapshot = validated.snapshot
    new_to_old = tuple(sorted(live))
    old_to_new = {old_id: new_id for new_id, old_id in enumerate(new_to_old)}

    compacted_snapshot = GraphSnapshot(
        externals=snapshot.externals,
        nodes=tuple(
            _remap_node(
                snapshot.nodes[old_id],
                old_to_new,
                active_reads=active_reads_by_old_id.get(old_id),
            )
            for old_id in new_to_old
        ),
        tags=tuple(snapshot.tags[old_id] for old_id in new_to_old),
        unique_names=tuple(snapshot.unique_names[old_id] for old_id in new_to_old),
        outputs=tuple(
            OutputDecl(
                name=out_decl.name,
                ref=_remap_link(out_decl.ref, old_to_new),
                type_name=out_decl.type_name,
                shape=out_decl.shape,
            )
            for out_decl in snapshot.outputs
        ),
        trigger_groups=snapshot.trigger_groups,
    )

    compacted_fields: dict[int, FieldResolution] = {}
    for old_id in new_to_old:
        res = validated.field_resolutions.get(old_id)
        if res is not None:
            compacted_fields[old_to_new[old_id]] = FieldResolution(
                base=_remap_endpoint(res.base, old_to_new),
                field_path=res.field_path,
                resolved_type=res.resolved_type,
            )

    compacted_outputs = {
        (old_to_new[old_nid], port_name): type_info
        for (old_nid, port_name), type_info in validated.node_output_types.items()
        if old_nid in old_to_new
    }

    return CompactedGraph(
        snapshot=compacted_snapshot,
        registry=validated.registry,
        field_resolutions=compacted_fields,
        old_to_new=old_to_new,
        new_to_old=new_to_old,
        node_output_types=compacted_outputs,
    )


def eliminate_dead_nodes(
    validated: ValidatedGraph,
    *,
    extra_roots: Collection[int] = (),
) -> CompactedGraph:
    """Prune nodes unreachable from outputs, ``always_live`` NodeCalls, and ``extra_roots``.

    Follows only wires belonging to active methods on each live ``NodeCall`` (``init``,
    ``compute``, ``cleanup``, and wired ``event`` handlers), strips inactive-only wires
    from surviving ``NodeCall``s while preserving ``params``/``nttp_args``/``map_variant``
    via ``dataclasses.replace``, preserves all declared ``externals``, ``trigger_groups``,
    and remapped ``node_output_types``, and compacts live nodes in ascending original
    node-ID order to dense ``0..M-1``.
    """
    roots = _collect_visibility_roots(validated.snapshot, validated.registry, extra_roots)
    live, active_reads_by_old_id = _trace_live_subgraph(
        validated.snapshot, validated.registry, roots
    )
    return _compact_validated_graph(validated, live, active_reads_by_old_id)
