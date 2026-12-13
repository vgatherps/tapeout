"""Graph IR / snapshot adapter for the flat bag-of-scalars gather allocation planner."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Protocol, runtime_checkable

from tapeout.gather.plan import GatherAllocationPlan, GatherBuffer, plan_gather
from tapeout.ir.nodes import FieldAccess, GraphNode, TensorGather, TensorIndex
from tapeout.ir.refs import Endpoint, Link, OutputRef, data_of


@runtime_checkable
class HasNodes(Protocol):
    """Read-only structural protocol for graphs and post-DCE snapshots exposing ``.nodes``."""

    @property
    def nodes(self) -> Sequence[GraphNode]: ...


def extract_gather_inputs(
    source: HasNodes | Sequence[GraphNode],
    *,
    extra_immovable: Iterable[Link] = (),
) -> tuple[tuple[GatherBuffer, ...], frozenset[Endpoint]]:
    """Extract gather buffers and immovable endpoints from ordered graph nodes.

    Accepts a ``Graph``, a read-only snapshot (``HasNodes``), or a plain node
    sequence without importing ``tapeout.prep``. View outputs (``FieldAccess``
    port ``"field"`` and ``TensorIndex`` port ``"element"``) are automatically
    marked immovable, and every pin in ``extra_immovable`` is canonicalized via
    ``data_of`` so ``EventRef`` pins restrict the data endpoint, not the trigger.
    Any ``OutputRef`` in ``extra_immovable`` must already be in ``source``'s
    node-ID space (taken from the compacted snapshot or remapped by the caller
    after DCE); ``data_of`` only strips triggers and never remaps node IDs.
    """
    nodes = source.nodes if isinstance(source, HasNodes) else source
    buffers: list[GatherBuffer] = []
    immovable: set[Endpoint] = {data_of(link) for link in extra_immovable}

    for node_id, node in enumerate(nodes):
        if isinstance(node, TensorGather):
            buffers.append(
                GatherBuffer(
                    buffer_id=node_id,
                    sources=node.sources,
                    element_type=node.element_type,
                )
            )
        elif isinstance(node, FieldAccess):
            immovable.add(OutputRef(node_id, "field"))
        elif isinstance(node, TensorIndex):
            immovable.add(OutputRef(node_id, "element"))

    return tuple(buffers), frozenset(immovable)


def plan_graph_gathers(
    source: HasNodes | Sequence[GraphNode],
    *,
    extra_immovable: Iterable[Link] = (),
) -> GatherAllocationPlan:
    """Compute a ``GatherAllocationPlan`` directly from a graph, snapshot, or node sequence."""
    buffers, immovable = extract_gather_inputs(source, extra_immovable=extra_immovable)
    return plan_gather(buffers, immovable=immovable)
