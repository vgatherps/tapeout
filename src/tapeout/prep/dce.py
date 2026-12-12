"""Visibility-root dead code elimination (DCE) and dense node-ID compaction."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass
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
from tapeout.ir.refs import EventRef, ExternalRef, Link, OutputRef
from tapeout.prep.errors import GraphValidationError
from tapeout.prep.registry import NodeRegistry
from tapeout.prep.snapshot import GraphSnapshot
from tapeout.prep.validator import (
    FieldResolution,
    ValidatedGraph,
    iter_link_endpoints,
    iter_node_links,
)


@dataclass(frozen=True)
class CompactedGraph:
    """Result of DCE and dense node-ID compaction (0..M-1 in ascending original order)."""

    snapshot: GraphSnapshot
    registry: NodeRegistry
    field_resolutions: Mapping[int, FieldResolution]
    old_to_new: Mapping[int, int]
    new_to_old: tuple[int, ...]

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "field_resolutions", MappingProxyType(dict(self.field_resolutions))
        )
        object.__setattr__(self, "old_to_new", MappingProxyType(dict(self.old_to_new)))


def _remap_endpoint(
    ep: OutputRef | ExternalRef, old_to_new: Mapping[int, int]
) -> OutputRef | ExternalRef:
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


def _remap_node(node: GraphNode, old_to_new: Mapping[int, int]) -> GraphNode:
    if isinstance(node, NodeCall):
        return NodeCall(
            definition=node.definition,
            inputs=tuple((k, _remap_link(v, old_to_new)) for k, v in node.inputs),
            tensor_inputs=tuple(
                (k, _remap_tensor_spec(v, old_to_new)) for k, v in node.tensor_inputs
            ),
            aggregate_inputs=tuple(
                (k, tuple(_remap_link(item, old_to_new) for item in vs))
                for k, vs in node.aggregate_inputs
            ),
            aggregate_tensor_inputs=tuple(
                (k, tuple(_remap_tensor_spec(item, old_to_new) for item in vs))
                for k, vs in node.aggregate_tensor_inputs
            ),
            events=tuple((k, _remap_event_ref(v, old_to_new)) for k, v in node.events),
            tensor_events=tuple(
                (k, _remap_event_tensor_spec(v, old_to_new)) for k, v in node.tensor_events
            ),
            nttp_args=node.nttp_args,
            params_json=node.params_json,
            map_variant=node.map_variant,
        )
    if isinstance(node, FieldAccess):
        return FieldAccess(
            source=_remap_link(node.source, old_to_new),
            field_name=node.field_name,
            field_type=node.field_type,
        )
    if isinstance(node, TensorIndex):
        return TensorIndex(
            source=_remap_tensor_spec(node.source, old_to_new),
            indices=node.indices,
            element_type=node.element_type,
        )
    if isinstance(node, TensorSlice):
        return TensorSlice(
            source=_remap_tensor_spec(node.source, old_to_new),
            dims=node.dims,
            output_shape=node.output_shape,
            element_type=node.element_type,
        )
    if isinstance(node, TensorGather):
        return TensorGather(
            sources=tuple(_remap_link(s, old_to_new) for s in node.sources),
            shape=node.shape,
            element_type=node.element_type,
        )
    if isinstance(node, TensorReshape):
        return TensorReshape(
            source=_remap_tensor_spec(node.source, old_to_new),
            shape=node.shape,
            element_type=node.element_type,
        )
    return TensorTranspose(
        source=_remap_tensor_spec(node.source, old_to_new),
        axes=node.axes,
        output_shape=node.output_shape,
        element_type=node.element_type,
    )


def eliminate_dead_nodes(
    validated: ValidatedGraph,
    *,
    extra_roots: Collection[int] = (),
) -> CompactedGraph:
    """Prune nodes unreachable from outputs, ``always_live`` NodeCalls, and ``extra_roots``.

    Preserves all declared ``externals`` and ``trigger_groups`` in declaration order,
    and compacts live nodes in ascending original node-ID order to dense ``0..M-1``.
    """
    snapshot = validated.snapshot
    registry = validated.registry
    num_nodes = len(snapshot.nodes)

    live: set[int] = set()
    worklist: list[int] = []

    def mark_live(node_id: int) -> None:
        if node_id not in live:
            live.add(node_id)
            worklist.append(node_id)

    # Validate and seed caller-supplied extra_roots
    for root_id in extra_roots:
        if isinstance(root_id, bool) or not isinstance(root_id, int):
            raise GraphValidationError(
                f"extra_roots entries must be int node IDs, got {root_id!r}"
            )
        if not (0 <= root_id < num_nodes):
            raise GraphValidationError(
                f"extra_roots node_id {root_id} out of range (0..{num_nodes - 1})",
                node_id=root_id,
            )
        mark_live(root_id)

    # Seed from all declared outputs (both trigger and data for EventRef)
    for out_decl in snapshot.outputs:
        for ep in iter_link_endpoints(out_decl.ref):
            if isinstance(ep, OutputRef):
                mark_live(ep.node_id)

    # Seed from NodeCalls marked always_live=True in the registry
    for nid, node in enumerate(snapshot.nodes):
        if isinstance(node, NodeCall) and registry.nodes[node.definition].always_live:
            mark_live(nid)

    # Iterative backward reachability across all links (including EventRef trigger & data)
    while worklist:
        cur_id = worklist.pop()
        for link in iter_node_links(snapshot.nodes[cur_id]):
            for ep in iter_link_endpoints(link):
                if isinstance(ep, OutputRef):
                    mark_live(ep.node_id)

    new_to_old = tuple(sorted(live))
    old_to_new = {old_id: new_id for new_id, old_id in enumerate(new_to_old)}

    compacted_nodes = tuple(
        _remap_node(snapshot.nodes[old_id], old_to_new) for old_id in new_to_old
    )
    compacted_tags = tuple(snapshot.tags[old_id] for old_id in new_to_old)
    compacted_unique_names = tuple(snapshot.unique_names[old_id] for old_id in new_to_old)
    compacted_outputs = tuple(
        OutputDecl(
            name=out_decl.name,
            ref=_remap_link(out_decl.ref, old_to_new),
            type_name=out_decl.type_name,
            shape=out_decl.shape,
        )
        for out_decl in snapshot.outputs
    )

    compacted_field_resolutions: dict[int, FieldResolution] = {}
    for old_id in new_to_old:
        res = validated.field_resolutions.get(old_id)
        if res is not None:
            compacted_field_resolutions[old_to_new[old_id]] = FieldResolution(
                base=_remap_endpoint(res.base, old_to_new),
                field_path=res.field_path,
                resolved_type=res.resolved_type,
            )

    compacted_snapshot = GraphSnapshot(
        externals=snapshot.externals,
        externals_by_name=snapshot.externals_by_name,
        nodes=compacted_nodes,
        tags=compacted_tags,
        unique_names=compacted_unique_names,
        outputs=compacted_outputs,
        trigger_groups=snapshot.trigger_groups,
    )

    return CompactedGraph(
        snapshot=compacted_snapshot,
        registry=registry,
        field_resolutions=compacted_field_resolutions,
        old_to_new=old_to_new,
        new_to_old=new_to_old,
    )
