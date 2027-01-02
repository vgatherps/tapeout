"""Deterministic graph.json v2 serialization (strict RFC-8259 JSON, no raw NaN/Inf)."""

from __future__ import annotations

import dataclasses
import json
import math
from collections.abc import Mapping
from typing import NotRequired, TypedDict

import numpy as np
from pydantic import BaseModel

from tapeout.ir.graph import Graph
from tapeout.ir.nodes import (
    DecodedParamStruct,
    DimIndex,
    DimRange,
    DimSpec,
    EventTensorSpec,
    FieldAccess,
    GraphNode,
    NodeCall,
    PerElement,
    TensorGather,
    TensorIndex,
    TensorReshape,
    TensorSlice,
    TensorSpec,
    TensorTranspose,
    _wire_dump,
)
from tapeout.ir.refs import Endpoint, EventRef, ExternalRef, Link
from tapeout.registry.structural import ValueType

type _Record = dict[str, object]


class _GraphRecord(TypedDict):
    schema_version: int
    externals: list[_Record]
    nodes: list[_Record]
    outputs: list[_Record]
    trigger_groups: list[_Record]
    contracts: NotRequired[_Record]


def encode_wire_value(value: object) -> object:
    """Convert params/models/floats/NumPy values into strict JSON-safe values (no raw NaN/Inf)."""
    if isinstance(value, DecodedParamStruct):
        return {k: encode_wire_value(v) for k, v in value.fields}
    if isinstance(value, BaseModel):
        token = _wire_dump.set(True)
        try:
            dumped = value.model_dump(mode="python")
        finally:
            _wire_dump.reset(token)
        return encode_wire_value(dumped)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: encode_wire_value(getattr(value, field.name))
            for field in dataclasses.fields(value)
        }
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
        return encode_wire_value(value.tolist())
    if isinstance(value, Mapping):
        out: _Record = {}
        for k, v in value.items():
            if not isinstance(k, str):
                raise TypeError(f"JSON object keys must be str, got {type(k).__name__}: {k!r}")
            out[k] = encode_wire_value(v)
        return out
    if isinstance(value, (list, tuple)):
        return [encode_wire_value(v) for v in value]
    return value


def _ser_value_type(vt: ValueType) -> _Record:
    return vt.to_wire()


def encode_wire_json(value: object) -> str:
    """Encode a parameter structure into a canonical, strict RFC-8259 JSON string."""
    return json.dumps(
        encode_wire_value(value),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _ser_endpoint(ref: Endpoint) -> _Record:
    if isinstance(ref, ExternalRef):
        return {"ext": ref.name}
    return {"node": int(ref.node_id), "port": ref.port}


def _ser_event(ref: EventRef) -> _Record:
    return {"event": {"trigger": _ser_endpoint(ref.trigger), "data": _ser_endpoint(ref.data)}}


def _ser_link(ref: Link) -> _Record:
    return _ser_event(ref) if isinstance(ref, EventRef) else _ser_endpoint(ref)


def _ser_tensor_spec(spec: TensorSpec | EventTensorSpec) -> _Record:
    return {"ref": _ser_link(spec.ref), "shape": list(spec.shape)}


def _ser_dim(dim: DimSpec) -> dict[str, int]:
    if isinstance(dim, DimIndex):
        return {"index": dim.index}
    if isinstance(dim, DimRange):
        return {"start": dim.start, "stop": dim.stop, "step": dim.step}
    raise TypeError(f"unsupported DimSpec: {dim!r}")


def _ser_node(node: GraphNode, tags: frozenset[str], unique_names: list[str]) -> _Record:
    meta: dict[str, list[str]] = {}
    if tags:
        meta["tags"] = sorted(tags)
    if unique_names:
        meta["unique_names"] = sorted(unique_names)

    if isinstance(node, NodeCall):
        payload: _Record = {
            "kind": "NodeCall",
            "definition": node.definition,
            "inputs": {k: _ser_endpoint(v) for k, v in node.inputs},
            "tensor_inputs": {k: _ser_tensor_spec(v) for k, v in node.tensor_inputs},
            "aggregate_inputs": {
                k: [_ser_endpoint(item) for item in vs] for k, vs in node.aggregate_inputs
            },
            "aggregate_tensor_inputs": {
                k: [_ser_tensor_spec(item) for item in vs]
                for k, vs in node.aggregate_tensor_inputs
            },
            "events": {k: _ser_event(v) for k, v in node.events},
            "tensor_events": {k: _ser_tensor_spec(v) for k, v in node.tensor_events},
        }
        if node.output_shapes:
            payload["output_shapes"] = {k: list(v) for k, v in node.output_shapes}
        if node.nttp_args:
            payload["nttp_args"] = {k: v.to_wire() for k, v in node.nttp_args}
        if isinstance(node.params, PerElement):
            payload["per_element_params"] = encode_wire_value(node.params.values)
        elif node.params is not None:
            payload["params"] = encode_wire_value(node.params)
        if node.map_shape is not None:
            payload["map_shape"] = list(node.map_shape)
        if node.map_expr is not None:
            payload["map_expr"] = node.map_expr
        payload.update(meta)
        return payload

    if isinstance(node, FieldAccess):
        return {
            "kind": "FieldAccess",
            "source": _ser_endpoint(node.source),
            "field": node.field_name,
            "field_type": _ser_value_type(node.field_type),
            **meta,
        }

    if isinstance(node, TensorIndex):
        return {
            "kind": "TensorIndex",
            "source": _ser_tensor_spec(node.source),
            "indices": list(node.indices),
            "element_type": _ser_value_type(node.element_type),
            **meta,
        }

    if isinstance(node, TensorSlice):
        return {
            "kind": "TensorSlice",
            "source": _ser_tensor_spec(node.source),
            "dims": [_ser_dim(d) for d in node.dims],
            "output_shape": list(node.output_shape),
            "element_type": _ser_value_type(node.element_type),
            **meta,
        }

    if isinstance(node, TensorGather):
        return {
            "kind": "TensorGather",
            "sources": [
                {"tensor": _ser_tensor_spec(s.source), "indices": list(s.indices)}
                if isinstance(s, TensorIndex) else _ser_endpoint(s)
                for s in node.sources
            ],
            "shape": list(node.shape),
            "element_type": _ser_value_type(node.element_type),
            **meta,
        }

    if isinstance(node, TensorReshape):
        return {
            "kind": "TensorReshape",
            "source": _ser_tensor_spec(node.source),
            "shape": list(node.shape),
            "element_type": _ser_value_type(node.element_type),
            **meta,
        }

    if isinstance(node, TensorTranspose):
        return {
            "kind": "TensorTranspose",
            "source": _ser_tensor_spec(node.source),
            "axes": list(node.axes),
            "output_shape": list(node.output_shape),
            "element_type": _ser_value_type(node.element_type),
            **meta,
        }

    raise TypeError(f"unsupported GraphNode: {node!r}")


def serialize_graph(graph: Graph) -> _GraphRecord:
    """Serialize a Graph into a strict JSON-safe graph.json v2 dictionary."""
    externals = []
    for ext in graph.externals.values():
        entry: _Record = {
            "name": ext.name,
            "kind": "tensor" if ext.is_tensor else "scalar",
            "type": _ser_value_type(ext.value_type),
        }
        if ext.shape is not None:
            entry["shape"] = list(ext.shape)
        externals.append(entry)

    nodes = []
    for node_id, node in graph.nodes.items():
        state = graph.node_state(node_id)
        nodes.append(_ser_node(node, state.tag_set.all_tags(), state.unique_names))

    outputs = []
    for decl in graph.outputs.values():
        out_entry: _Record = {
            "name": decl.name,
            "ref": _ser_link(decl.ref),
            "type": _ser_value_type(decl.value_type),
        }
        if decl.shape is not None:
            out_entry["shape"] = list(decl.shape)
        outputs.append(out_entry)

    trigger_groups: list[_Record] = [
        {"name": group.name, "externals": list(group.externals), "slow": group.slow}
        for group in graph.trigger_groups.values()
    ]

    result: _GraphRecord = {
        "schema_version": 2,
        "externals": externals,
        "nodes": nodes,
        "outputs": outputs,
        "trigger_groups": trigger_groups,
    }
    if not graph.contracts.is_empty:
        result["contracts"] = graph.contracts.to_wire()
    return result
