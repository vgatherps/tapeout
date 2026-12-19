"""Visibility-root dead code elimination (DCE) preserving original graph node IDs."""

from __future__ import annotations

from collections.abc import Collection

from tapeout.ir.nodes import NodeCall
from tapeout.ir.refs import OutputRef
from tapeout.prep._ir_walk import iter_link_endpoints, iter_node_links
from tapeout.prep.errors import GraphValidationError
from tapeout.prep.registry import NodeRegistry
from tapeout.prep.snapshot import GraphSnapshot
from tapeout.prep.validator import ValidatedGraph


def _collect_visibility_roots(
    snapshot: GraphSnapshot,
    registry: NodeRegistry,
    extra_roots: Collection[int],
) -> list[int]:
    """Collect live roots from extra_roots, outputs, and always_live nodes."""
    roots: list[int] = []

    for root_id in extra_roots:
        if isinstance(root_id, bool) or not isinstance(root_id, int):
            raise GraphValidationError(f"extra_roots entries must be int node IDs, got {root_id!r}")
        if root_id not in snapshot.nodes:
            raise GraphValidationError(
                f"extra_roots node_id {root_id} does not exist in graph",
                node_id=root_id,
            )
        roots.append(root_id)

    for out_decl in snapshot.outputs:
        for ep in iter_link_endpoints(out_decl.ref):
            if isinstance(ep, OutputRef):
                roots.append(ep.node_id)

    for nid, node in snapshot.nodes.items():
        if isinstance(node, NodeCall) and registry.nodes[node.definition].always_live:
            roots.append(nid)

    return roots


def _trace_live_nodes(snapshot: GraphSnapshot, initial_roots: list[int]) -> set[int]:
    """Backward-traverse all input links from roots to find every reachable node."""
    live: set[int] = set(initial_roots)
    worklist: list[int] = list(live)

    while worklist:
        cur_node = snapshot.nodes[worklist.pop()]
        for link in iter_node_links(cur_node):
            for ep in iter_link_endpoints(link):
                if isinstance(ep, OutputRef) and ep.node_id not in live:
                    live.add(ep.node_id)
                    worklist.append(ep.node_id)

    return live


def eliminate_dead_nodes(
    validated: ValidatedGraph,
    *,
    extra_roots: Collection[int] = (),
) -> ValidatedGraph:
    """Drop nodes unreachable from outputs, ``always_live`` nodes, and ``extra_roots``.

    Surviving nodes are kept untouched under their original graph node IDs (no compaction,
    no node rewriting). Eliminated parameter-owning ``NodeCall`` IDs are recorded in
    ``snapshot.dead_params`` and their ``unique_names`` are retained so host parameter
    configs remain valid after DCE.
    """
    snapshot = validated.snapshot
    registry = validated.registry
    roots = _collect_visibility_roots(snapshot, registry, extra_roots)
    live = _trace_live_nodes(snapshot, roots)

    dead_params = snapshot.dead_params | frozenset(
        nid
        for nid, node in snapshot.nodes.items()
        if nid not in live
        and isinstance(node, NodeCall)
        and registry.nodes[node.definition].has_params
    )
    retained_named = live | dead_params

    live_snapshot = GraphSnapshot(
        externals=snapshot.externals,
        nodes={nid: node for nid, node in snapshot.nodes.items() if nid in live},
        tags={nid: tags for nid, tags in snapshot.tags.items() if nid in live},
        unique_names={
            nid: names for nid, names in snapshot.unique_names.items() if nid in retained_named
        },
        outputs=snapshot.outputs,
        trigger_groups=snapshot.trigger_groups,
        dead_params=dead_params,
        contracts=snapshot.contracts,
    )
    return ValidatedGraph(
        snapshot=live_snapshot,
        registry=registry,
        field_resolutions={
            nid: res for nid, res in validated.field_resolutions.items() if nid in live
        },
        node_output_types={
            key: info for key, info in validated.node_output_types.items() if key[0] in live
        },
        resolved_nttp_args={
            nid: args for nid, args in validated.resolved_nttp_args.items() if nid in live
        },
        resolved_port_types={
            key: vt for key, vt in validated.resolved_port_types.items() if key[0] in live
        },
        external_types=validated.external_types,
    )
