"""Deterministic graph.json v2 serialization (strict JSON, no raw NaN/Inf)."""

from __future__ import annotations

from typing import Any

from tapeout.ir.graph import Graph, _encode_wire_value
from tapeout.ir.nodes import (
    DimIndex,
    DimRange,
    DimSpec,
    EventTensorSpec,
    FieldAccess,
    GraphNode,
    NodeCall,
    TensorGather,
    TensorIndex,
    TensorReshape,
    TensorSlice,
    TensorSpec,
    TensorTranspose,
)
from tapeout.ir.refs import EventRef, ExternalRef, Link, OutputRef


def _ser_endpoint(ref: OutputRef | ExternalRef) -> dict[str, Any]:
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


def _ser_node(node: GraphNode, tags: frozenset[str], unique_names: list[str]) -> dict[str, Any]:
    meta: dict[str, Any] = {}
    if tags:
        meta["tags"] = sorted(tags)
    if unique_names:
        meta["unique_names"] = sorted(unique_names)

    if isinstance(node, NodeCall):
        payload: dict[str, Any] = {
            "kind": "NodeCall",
            "definition": node.definition,
            "inputs": {k: _ser_link(v) for k, v in sorted(node.inputs)},
            "tensor_inputs": {k: _ser_tensor_spec(v) for k, v in sorted(node.tensor_inputs)},
            "aggregate_inputs": {
                k: [_ser_link(item) for item in vs] for k, vs in sorted(node.aggregate_inputs)
            },
            "aggregate_tensor_inputs": {
                k: [_ser_tensor_spec(item) for item in vs]
                for k, vs in sorted(node.aggregate_tensor_inputs)
            },
            "events": {k: _ser_link(v) for k, v in sorted(node.events)},
            "tensor_events": {
                k: _ser_event_tensor_spec(v) for k, v in sorted(node.tensor_events)
            },
        }
        if node.nttp_args:
            payload["nttp_args"] = {k: _encode_wire_value(v) for k, v in sorted(node.nttp_args)}
        if node.params_json is not None:
            payload["params_json"] = _encode_wire_value(node.params_json)
        if node.map_variant is not None:
            payload["map_variant"] = node.map_variant
        payload.update(meta)
        return payload

    if isinstance(node, FieldAccess):
        return {
            "kind": "FieldAccess",
            "source": _ser_link(node.source),
            "field": node.field_name,
            "field_type": node.field_type,
            **meta,
        }

    if isinstance(node, TensorIndex):
        return {
            "kind": "TensorIndex",
            "source": _ser_tensor_spec(node.source),
            "indices": [int(i) for i in node.indices],
            "element_type": node.element_type,
            **meta,
        }

    if isinstance(node, TensorSlice):
        return {
            "kind": "TensorSlice",
            "source": _ser_tensor_spec(node.source),
            "dims": [_ser_dim(d) for d in node.dims],
            "output_shape": [int(d) for d in node.output_shape],
            "element_type": node.element_type,
            **meta,
        }

    if isinstance(node, TensorGather):
        return {
            "kind": "TensorGather",
            "sources": [_ser_link(s) for s in node.sources],
            "shape": [int(d) for d in node.shape],
            "element_type": node.element_type,
            **meta,
        }

    if isinstance(node, TensorReshape):
        return {
            "kind": "TensorReshape",
            "source": _ser_tensor_spec(node.source),
            "shape": [int(d) for d in node.shape],
            "element_type": node.element_type,
            **meta,
        }

    if isinstance(node, TensorTranspose):
        return {
            "kind": "TensorTranspose",
            "source": _ser_tensor_spec(node.source),
            "axes": [int(a) for a in node.axes],
            "output_shape": [int(d) for d in node.output_shape],
            "element_type": node.element_type,
            **meta,
        }

    raise TypeError(f"unsupported GraphNode: {node!r}")


def serialize_graph(graph: Graph) -> dict[str, Any]:
    """Serialize a Graph into a strict JSON-safe graph.json v2 dictionary."""
    externals = []
    for ext in graph.externals.values():
        entry: dict[str, Any] = {
            "name": ext.name,
            "kind": ext.kind,
            "type": ext.type_name,
        }
        if ext.shape is not None:
            entry["shape"] = [int(d) for d in ext.shape]
        if ext.default_json is not None:
            entry["default_json"] = _encode_wire_value(ext.default_json)
        externals.append(entry)

    nodes = []
    for node_id, node in enumerate(graph.nodes):
        state = graph.node_state(node_id)
        nodes.append(_ser_node(node, state.tag_set.all_tags(), state.unique_names))

    outputs = []
    for decl in graph.outputs.values():
        out_entry: dict[str, Any] = {
            "name": decl.name,
            "ref": _ser_link(decl.ref),
            "type": decl.type_name,
        }
        if decl.shape is not None:
            out_entry["shape"] = [int(d) for d in decl.shape]
        outputs.append(out_entry)

    trigger_groups = [
        {"name": name, "externals": list(exts)} for name, exts in graph.trigger_groups.items()
    ]

    return {
        "schema_version": 2,
        "externals": externals,
        "nodes": nodes,
        "outputs": outputs,
        "trigger_groups": trigger_groups,
    }
