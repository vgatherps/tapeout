"""Runtime parameter JSON export matching ``cpp/include/tapeout/detail/params.hpp``."""

from __future__ import annotations

import json
from collections.abc import Collection
from typing import Any

from tapeout.ir import Graph, NodeCall, PerElement, encode_wire_value
from tapeout.prep import GraphSnapshot


def export_params(
    source: Graph | GraphSnapshot,
    *,
    exclude_node_ids: Collection[int] = (),
) -> list[dict[str, Any]]:
    """Export one shared value or a set of per-element values for each parameter."""
    nodes = source.nodes
    excluded = frozenset(exclude_node_ids)
    records: list[dict[str, Any]] = []
    for nid in sorted(nodes):
        node = nodes[nid]
        if nid in excluded or not isinstance(node, NodeCall) or node.params is None:
            continue
        names = (
            source.node_state(nid).unique_names
            if isinstance(source, Graph) else source.unique_names.get(nid, ())
        )
        record: dict[str, Any] = {"unique_name": min(names)} if names else {"node_id": nid}
        if isinstance(node.params, PerElement):
            record["values"] = encode_wire_value(node.params.values)
        else:
            record["value"] = encode_wire_value(node.params)
        records.append(record)
    return records


def export_params_json(
    source: Graph | GraphSnapshot,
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
