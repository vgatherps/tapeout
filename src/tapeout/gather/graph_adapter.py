"""Graph IR / snapshot adapter for the flat bag-of-scalars gather allocation planner."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Protocol, runtime_checkable

from tapeout.gather.plan import GatherAllocationPlan, GatherBuffer, plan_gather
from tapeout.ir.nodes import FieldAccess, GraphNode, StructuralConstant, TensorGather, TensorIndex
from tapeout.ir.refs import Endpoint, Link, OutputRef, data_of


@runtime_checkable
class HasNodes(Protocol):
    """Read-only structural protocol for graphs and snapshots exposing ``.nodes``."""

    @property
    def nodes(self) -> Mapping[int, GraphNode]: ...


def extract_gather_inputs(
    source: HasNodes | Mapping[int, GraphNode],
    *,
    extra_immovable: Iterable[Link] = (),
) -> tuple[tuple[GatherBuffer, ...], frozenset[Endpoint]]:
    """Extract gather buffers and immovable endpoints from a graph or node mapping.

    Accepts any ``HasNodes`` object (``Graph``, ``GraphSnapshot``, etc.) or a
    ``Mapping[int, GraphNode]`` without importing ``tapeout.prep``. Because node IDs are
    invariant before and after DCE, every ``OutputRef`` and ``buffer_id`` stays in one
    ID space.

    Structural constants and view outputs (``FieldAccess`` port ``"field"`` and
    ``TensorIndex`` port ``"element"``) are immovable. Every pin in
    ``extra_immovable`` is canonicalized via ``data_of`` so ``EventRef`` pins restrict
    the data endpoint, not the trigger.
    """
    nodes = source.nodes if isinstance(source, HasNodes) else source
    buffers: list[GatherBuffer] = []
    immovable: set[Endpoint] = {data_of(link) for link in extra_immovable}

    for node_id in sorted(nodes):
        node = nodes[node_id]
        if isinstance(node, TensorGather):
            buffers.append(
                GatherBuffer(
                    buffer_id=node_id,
                    sources=node.sources,
                    element_type=node.element_type,
                )
            )
        elif isinstance(node, StructuralConstant):
            immovable.add(OutputRef(node_id, "output"))
        elif isinstance(node, FieldAccess):
            immovable.add(OutputRef(node_id, "field"))
        elif isinstance(node, TensorIndex):
            immovable.add(OutputRef(node_id, "element"))

    return tuple(buffers), frozenset(immovable)


def plan_graph_gathers(
    source: HasNodes | Mapping[int, GraphNode],
    *,
    extra_immovable: Iterable[Link] = (),
) -> GatherAllocationPlan:
    """Compute a ``GatherAllocationPlan`` directly from a graph, snapshot, or node mapping."""
    buffers, immovable = extract_gather_inputs(source, extra_immovable=extra_immovable)
    return plan_gather(buffers, immovable=immovable)
