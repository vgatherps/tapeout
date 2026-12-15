"""Runtime parameter JSON export matching ``cpp/include/tapeout/detail/params.hpp``."""

from __future__ import annotations

import dataclasses
import json
import math
from collections.abc import Collection, Mapping
from typing import Any

import numpy as np
from pydantic import BaseModel

from tapeout.gather.graph_adapter import HasNodes
from tapeout.ir.nodes import GraphNode, NodeCall
from tapeout.prep.snapshot import DecodedParamStruct


def _encode_param_value(value: Any) -> Any:
    """Convert live Pydantic/Python or wire DecodedParamStruct params to strict JSON values."""
    if isinstance(value, DecodedParamStruct):
        return {k: _encode_param_value(v) for k, v in value.fields}
    if isinstance(value, BaseModel):
        return _encode_param_value(value.model_dump(mode="python"))
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _encode_param_value(dataclasses.asdict(value))
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        f = float(value)
        if math.isnan(f):
            return "NaN"
        if math.isinf(f):
            return "Infinity" if f > 0 else "-Infinity"
        return f
    if isinstance(value, np.ndarray):
        arr = np.asfortranarray(value)
        return {
            "shape": [int(d) for d in arr.shape],
            "data": [_encode_param_value(x) for x in arr.ravel(order="F")],
        }
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for k, v in value.items():
            if not isinstance(k, str):
                raise TypeError(f"param object keys must be str, got {type(k).__name__}: {k!r}")
            out[k] = _encode_param_value(v)
        return out
    if isinstance(value, (list, tuple)):
        return [_encode_param_value(v) for v in value]
    return value


def export_params(
    source: HasNodes | Mapping[int, GraphNode],
    *,
    exclude_node_ids: Collection[int] = (),
) -> list[dict[str, Any]]:
    """Build the runtime parameter record list ``[{"node_id": id, "value": ...}, ...]``."""
    nodes = source.nodes if isinstance(source, HasNodes) else source
    excluded = frozenset(exclude_node_ids)
    records: list[dict[str, Any]] = []
    for nid in sorted(nodes):
        node = nodes[nid]
        if nid in excluded or not isinstance(node, NodeCall) or node.params is None:
            continue
        records.append({"node_id": nid, "value": _encode_param_value(node.params)})
    return records


def export_params_json(
    source: HasNodes | Mapping[int, GraphNode],
    *,
    exclude_node_ids: Collection[int] = (),
) -> str:
    """Serialize node parameters into the RFC-8259 JSON array for ``board.h`` ``create()``."""
    return json.dumps(
        export_params(source, exclude_node_ids=exclude_node_ids),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


__all__ = ["export_params", "export_params_json"]
