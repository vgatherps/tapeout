"""Deterministic graph.json v2 serialization (strict RFC-8259 JSON, no raw NaN/Inf)."""

from __future__ import annotations

import dataclasses
import json
import math
from collections.abc import Mapping
from typing import Any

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
    StructuralConstant,
    TensorGather,
    TensorIndex,
    TensorReshape,
    TensorSlice,
    TensorSpec,
    TensorTranspose,
    _wire_dump,
)
from tapeout.ir.refs import Endpoint, EventRef, ExternalRef, Link
from tapeout.registry.family import coerce_structural_value
from tapeout.registry.structural import (
    StructuralScalar,
    StructuralStruct,
    ValueType,
)


def encode_wire_value(value: Any) -> Any:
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
        arr = np.asfortranarray(value)
        return {
            "shape": [int(d) for d in arr.shape],
            "data": [encode_wire_value(x) for x in arr.ravel(order="F")],
        }
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for k, v in value.items():
            if not isinstance(k, str):
                raise TypeError(f"JSON object keys must be str, got {type(k).__name__}: {k!r}")
            out[k] = encode_wire_value(v)
        return out
    if isinstance(value, (list, tuple)):
        return [encode_wire_value(v) for v in value]
    return value


def _encode_nttp_value(
    value: Any, *, expected_param: Any = None, context: str
) -> dict[str, Any]:
    """Encode a structural NTTP argument using the strict tagged ``{"kind", "value"}`` format.

    Typed ``StructuralScalar`` and ``StructuralStruct`` values always emit the exact same
    tagged encoding regardless of whether an originating contract is recorded. Untyped
    authoring values are resolved against ``expected_param`` when a contract is available,
    or rejected rather than guessing an ambiguous wire type.
    """
    if isinstance(value, (StructuralScalar, StructuralStruct)):
        return value.to_wire()
    if expected_param is None:
        raise ValueError(
            f"{context}: cannot serialize untyped NTTP argument {value!r} without a recorded "
            f"node contract or explicit StructuralScalar/StructuralStruct"
        )
    raw_val = dict(value.fields) if isinstance(value, DecodedParamStruct) else value
    resolved = coerce_structural_value(expected_param, raw_val, context=context)
    return resolved.to_wire()


def _ser_value_type(vt: ValueType) -> dict[str, Any]:
    return vt.to_wire()


def encode_wire_json(value: Any) -> str:
    """Encode a parameter structure into a canonical, strict RFC-8259 JSON string."""
    return json.dumps(
        encode_wire_value(value),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _ser_endpoint(ref: Endpoint) -> dict[str, Any]:
    if isinstance(ref, ExternalRef):
        return {"ext": ref.name}
    return {"node": int(ref.node_id), "port": ref.port}


def _ser_link(ref: Link) -> dict[str, Any]:
    if isinstance(ref, EventRef):
        return {"event": {"trigger": _ser_endpoint(ref.trigger), "data": _ser_endpoint(ref.data)}}
    return _ser_endpoint(ref)


def _ser_tensor_spec(spec: TensorSpec) -> dict[str, Any]:
    return {"ref": _ser_link(spec.ref), "shape": [int(d) for d in spec.shape]}


def _ser_event_tensor_spec(spec: EventTensorSpec) -> dict[str, Any]:
    return {"ref": _ser_link(spec.ref), "shape": [int(d) for d in spec.shape]}


def _ser_dim(dim: DimSpec) -> dict[str, Any]:
    if isinstance(dim, DimIndex):
        return {"index": int(dim.index)}
    if isinstance(dim, DimRange):
        return {"start": int(dim.start), "stop": int(dim.stop), "step": int(dim.step)}
    raise TypeError(f"unsupported DimSpec: {dim!r}")


def _ser_node(
    node: GraphNode, tags: frozenset[str], unique_names: list[str], contracts: Any
) -> dict[str, Any]:
    meta: dict[str, Any] = {}
    if tags:
        meta["tags"] = sorted(tags)
    if unique_names:
        meta["unique_names"] = sorted(unique_names)

    if isinstance(node, NodeCall):
        payload: dict[str, Any] = {
            "kind": "NodeCall",
            "definition": node.definition,
            "inputs": {k: _ser_link(v) for k, v in node.inputs},
            "tensor_inputs": {k: _ser_tensor_spec(v) for k, v in node.tensor_inputs},
            "aggregate_inputs": {
                k: [_ser_link(item) for item in vs] for k, vs in node.aggregate_inputs
            },
            "aggregate_tensor_inputs": {
                k: [_ser_tensor_spec(item) for item in vs]
                for k, vs in node.aggregate_tensor_inputs
            },
            "events": {k: _ser_link(v) for k, v in node.events},
            "tensor_events": {
                k: _ser_event_tensor_spec(v) for k, v in node.tensor_events
            },
        }
        if node.nttp_args:
            nc = contracts.nodes.get(node.definition)
            param_map = {p.name: p for p in nc.nttp_params} if nc is not None else {}
            nttp_dict: dict[str, Any] = {}
            for k, v in node.nttp_args:
                if k in nttp_dict:
                    raise ValueError(
                        f"duplicate nttp_args key {k!r} on {node.definition!r}"
                    )
                nttp_dict[k] = _encode_nttp_value(
                    v,
                    expected_param=param_map.get(k),
                    context=f"node {node.definition!r} NTTP parameter {k!r}",
                )
            payload["nttp_args"] = nttp_dict
        if node.params is not None:
            payload["params"] = encode_wire_value(node.params)
        if node.map_variant is not None:
            payload["map_variant"] = node.map_variant
        payload.update(meta)
        return payload

    if isinstance(node, StructuralConstant):
        return {"kind": "StructuralConstant", "type": node.type, "value": node.value, **meta}

    if isinstance(node, FieldAccess):
        return {
            "kind": "FieldAccess",
            "source": _ser_link(node.source),
            "field": node.field_name,
            "field_type": _ser_value_type(node.field_type),
            **meta,
        }

    if isinstance(node, TensorIndex):
        return {
            "kind": "TensorIndex",
            "source": _ser_tensor_spec(node.source),
            "indices": [int(i) for i in node.indices],
            "element_type": _ser_value_type(node.element_type),
            **meta,
        }

    if isinstance(node, TensorSlice):
        return {
            "kind": "TensorSlice",
            "source": _ser_tensor_spec(node.source),
            "dims": [_ser_dim(d) for d in node.dims],
            "output_shape": [int(d) for d in node.output_shape],
            "element_type": _ser_value_type(node.element_type),
            **meta,
        }

    if isinstance(node, TensorGather):
        return {
            "kind": "TensorGather",
            "sources": [_ser_link(s) for s in node.sources],
            "shape": [int(d) for d in node.shape],
            "element_type": _ser_value_type(node.element_type),
            **meta,
        }

    if isinstance(node, TensorReshape):
        return {
            "kind": "TensorReshape",
            "source": _ser_tensor_spec(node.source),
            "shape": [int(d) for d in node.shape],
            "element_type": _ser_value_type(node.element_type),
            **meta,
        }

    if isinstance(node, TensorTranspose):
        return {
            "kind": "TensorTranspose",
            "source": _ser_tensor_spec(node.source),
            "axes": [int(a) for a in node.axes],
            "output_shape": [int(d) for d in node.output_shape],
            "element_type": _ser_value_type(node.element_type),
            **meta,
        }

    raise TypeError(f"unsupported GraphNode: {node!r}")


def serialize_graph(graph: Graph) -> dict[str, Any]:
    """Serialize a Graph into a strict JSON-safe graph.json v2 dictionary."""
    contracts = graph.contracts
    externals = []
    for ext in graph.externals.values():
        entry: dict[str, Any] = {
            "name": ext.name,
            "kind": "tensor" if ext.is_tensor else "scalar",
            "type": _ser_value_type(ext.value_type),
        }
        if ext.shape is not None:
            entry["shape"] = [int(d) for d in ext.shape]
        externals.append(entry)

    nodes = []
    for node_id, node in graph.nodes.items():
        state = graph.node_state(node_id)
        nodes.append(_ser_node(node, state.tag_set.all_tags(), state.unique_names, contracts))

    outputs = []
    for decl in graph.outputs.values():
        out_entry: dict[str, Any] = {
            "name": decl.name,
            "ref": _ser_link(decl.ref),
            "type": _ser_value_type(decl.value_type),
        }
        if decl.shape is not None:
            out_entry["shape"] = [int(d) for d in decl.shape]
        outputs.append(out_entry)

    trigger_groups = [
        {"name": name, "externals": list(exts)} for name, exts in graph.trigger_groups.items()
    ]

    result: dict[str, Any] = {
        "schema_version": 2,
        "externals": externals,
        "nodes": nodes,
        "outputs": outputs,
        "trigger_groups": trigger_groups,
    }
    if not graph.contracts.is_empty:
        result["contracts"] = graph.contracts.to_wire()
    return result
