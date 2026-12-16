"""Top-level graph preparation facade combining snapshot, validation, DCE, and lowering."""

from __future__ import annotations

from collections.abc import Collection

from tapeout.ir.graph import Graph
from tapeout.prep.call_graph import PreparedGraph, build_access_table_and_call_graph
from tapeout.prep.dce import eliminate_dead_nodes
from tapeout.prep.registry import NodeRegistry
from tapeout.prep.snapshot import GraphSnapshot, snapshot_from_graph
from tapeout.prep.validator import validate_graph


def prepare_graph(
    graph: Graph | GraphSnapshot,
    registry: NodeRegistry,
    *,
    extra_roots: Collection[int] = (),
    require_contracts: bool = False,
) -> PreparedGraph:
    """Run the full prep pipeline: snapshot -> validate -> DCE -> AccessTable/CallGraph."""
    snapshot = snapshot_from_graph(graph) if isinstance(graph, Graph) else graph
    validated = validate_graph(snapshot, registry, require_contracts=require_contracts)
    live = eliminate_dead_nodes(validated, extra_roots=extra_roots)
    return build_access_table_and_call_graph(live)


__all__ = ["prepare_graph"]
