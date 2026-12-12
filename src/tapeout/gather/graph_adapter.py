"""Graph IR adapter for the flat bag-of-scalars gather allocation planner."""

from __future__ import annotations

from collections.abc import Set as AbstractSet

from tapeout.gather.plan import (
    Endpoint,
    GatherAllocationPlan,
    GatherBuffer,
    plan_gather,
)
from tapeout.ir.graph import Graph
from tapeout.ir.nodes import FieldAccess, TensorGather, TensorIndex
from tapeout.ir.refs import OutputRef


def plan_gather_from_graph(
    graph: Graph,
    *,
    extra_immovable: AbstractSet[Endpoint] = frozenset(),
) -> GatherAllocationPlan:
    """Build a ``GatherAllocationPlan`` directly from a Tapeout IR ``Graph``.

    Scans ``graph.nodes`` in ascending ``node_id`` order, creating one
    ``GatherBuffer`` per ``TensorGather`` node. Short-circuits immediately when the
    graph contains no ``TensorGather`` nodes. Otherwise, outputs of view nodes
    (``FieldAccess`` port ``"field"`` and ``TensorIndex`` port ``"element"``) are
    automatically marked immovable in addition to ``extra_immovable``.
    """
    nodes = graph.nodes
    buffers = [
        GatherBuffer(
            buffer_id=node_id,
            sources=node.sources,
            element_type=node.element_type,
        )
        for node_id, node in enumerate(nodes)
        if isinstance(node, TensorGather)
    ]
    if not buffers:
        return GatherAllocationPlan()

    immovable: set[Endpoint] = set(extra_immovable)
    for node_id, node in enumerate(nodes):
        if isinstance(node, FieldAccess):
            immovable.add(OutputRef(node_id, "field"))
        elif isinstance(node, TensorIndex):
            immovable.add(OutputRef(node_id, "element"))

    return plan_gather(buffers, immovable=immovable)
