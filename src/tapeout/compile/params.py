"""Runtime parameter JSON export matching ``cpp/include/tapeout/detail/params.hpp``."""

from __future__ import annotations

import json
from collections.abc import Collection, Mapping
from typing import Any

from tapeout.gather.graph_adapter import HasNodes
from tapeout.ir.nodes import GraphNode, NodeCall, PerElement
from tapeout.ir.serialize import encode_wire_value


def export_params(
    source: HasNodes | Mapping[int, GraphNode],
    *,
    exclude_node_ids: Collection[int] = (),
) -> list[dict[str, Any]]:
    """Export one shared value or a set of per-element values for each parameter."""
    nodes = source.nodes if isinstance(source, HasNodes) else source
    excluded = frozenset(exclude_node_ids)
    records: list[dict[str, Any]] = []
    for nid in sorted(nodes):
        node = nodes[nid]
        if nid in excluded or not isinstance(node, NodeCall) or node.params is None:
            continue
        if isinstance(node.params, PerElement):
            records.append({"node_id": nid, "values": encode_wire_value(node.params.values)})
        else:
            records.append({"node_id": nid, "value": encode_wire_value(node.params)})
    return records


def export_params_json(
    source: HasNodes | Mapping[int, GraphNode],
    *,
    exclude_node_ids: Collection[int] = (),
) -> str:
    """Serialize node parameters into the RFC-8259 JSON array for the C++ board descriptor."""
    return json.dumps(
        export_params(source, exclude_node_ids=exclude_node_ids),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


__all__ = ["export_params", "export_params_json"]
