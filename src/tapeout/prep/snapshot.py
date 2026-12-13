"""Immutable GraphSnapshot capture and strict graph.json v2 deserializer."""

from __future__ import annotations

import math
from collections.abc import Hashable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np

from tapeout.ir.graph import Graph
from tapeout.ir.nodes import (
    DimIndex,
    DimRange,
    DimSpec,
    EventTensorSpec,
    ExternalDecl,
    FieldAccess,
    GraphNode,
    NodeCall,
    OutputDecl,
    TensorGather,
    TensorIndex,
    TensorReshape,
    TensorSlice,
    TensorSpec,
    TensorTranspose,
)
from tapeout.ir.refs import Endpoint, EventRef, ExternalRef, Link, OutputRef
from tapeout.prep.errors import GraphLoadError
from tapeout.registry._json import (
    loads_strict_json,
    require_int,
    require_list,
    require_mapping,
    require_str,
)

SUPPORTED_GRAPH_SCHEMA_VERSION = 2


@dataclass(frozen=True, slots=True)
class DecodedParamStruct:
    """Immutable, hashable wire-decoded parameter struct (sorted key-value pairs)."""

    fields: tuple[tuple[str, Hashable], ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "fields", tuple(sorted(self.fields)))

    def as_dict(self) -> dict[str, Hashable]:
        """Return a fresh dict copy of the decoded field values."""
        return dict(self.fields)

    def __getitem__(self, key: str) -> Hashable:
        for k, v in self.fields:
            if k == key:
                return v
        raise KeyError(key)

    def __contains__(self, key: object) -> bool:
        return any(k == key for k, _ in self.fields)


@dataclass(frozen=True, slots=True)
class GraphSnapshot:
    """Immutable snapshot of a Tapeout Graph IR (from a live Graph or graph.json v2)."""

    externals: tuple[ExternalDecl, ...]
    nodes: tuple[GraphNode, ...]
    tags: tuple[frozenset[str], ...]
    unique_names: tuple[tuple[str, ...], ...]
    outputs: tuple[OutputDecl, ...]
    trigger_groups: tuple[tuple[str, tuple[str, ...]], ...]
    externals_by_name: Mapping[str, ExternalDecl] = field(init=False)

    def __post_init__(self) -> None:
        by_name: dict[str, ExternalDecl] = {}
        for ext in self.externals:
            if ext.name in by_name:
                raise GraphLoadError(f"duplicate external {ext.name!r}")
            by_name[ext.name] = ext
        object.__setattr__(self, "externals_by_name", MappingProxyType(by_name))


def _validate_nttp_value(value: Any, *, context: str) -> None:
    """Reject non-finite floats in ``nttp_args`` so wire round-trips remain unambiguous."""
    if isinstance(value, (float, np.floating)):
        if not math.isfinite(float(value)):
            raise GraphLoadError(f"{context} must not contain non-finite float {value!r}")
        return
    if isinstance(value, (tuple, list)):
        for idx, item in enumerate(value):
            _validate_nttp_value(item, context=f"{context}[{idx}]")


def snapshot_from_graph(graph: Graph) -> GraphSnapshot:
    """Capture an immutable ``GraphSnapshot`` from a live ``tapeout.ir.Graph``.

    Typed ``NodeCall.params`` values (e.g. generated Pydantic models or scalars) are
    preserved untouched; only non-finite ``nttp_args`` are rejected here.
    """
    externals = tuple(graph.externals.values())
    nodes = tuple(graph.nodes)
    for idx, node in enumerate(nodes):
        if isinstance(node, NodeCall):
            for key, val in node.nttp_args:
                _validate_nttp_value(val, context=f"nodes[{idx}].nttp_args[{key!r}]")

    tags: list[frozenset[str]] = []
    unique_names: list[tuple[str, ...]] = []
    for node_id in range(len(nodes)):
        state = graph.node_state(node_id)
        tags.append(state.tag_set.all_tags())
        unique_names.append(tuple(sorted(state.unique_names)))

    return GraphSnapshot(
        externals=externals,
        nodes=nodes,
        tags=tuple(tags),
        unique_names=tuple(unique_names),
        outputs=tuple(graph.outputs.values()),
        trigger_groups=tuple((name, tuple(exts)) for name, exts in graph.trigger_groups.items()),
    )


def _parse_shape(raw: Any, *, context: str) -> tuple[int, ...]:
    items = require_list(raw, context=context, error_cls=GraphLoadError)
    return tuple(
        require_int(d, context=f"{context}[{i}]", error_cls=GraphLoadError)
        for i, d in enumerate(items)
    )


def _parse_endpoint(raw: Any, *, context: str) -> Endpoint:
    obj = require_mapping(raw, context=f"{context} endpoint", error_cls=GraphLoadError)
    keys = set(obj.keys())
    if keys == {"ext"}:
        return ExternalRef(
            require_str(obj["ext"], context=f"{context}.ext", error_cls=GraphLoadError)
        )
    if keys == {"node", "port"}:
        node_id = require_int(obj["node"], context=f"{context}.node", error_cls=GraphLoadError)
        port = require_str(obj["port"], context=f"{context}.port", error_cls=GraphLoadError)
        return OutputRef(node_id=node_id, port=port)
    raise GraphLoadError(f"{context} has invalid endpoint object keys {sorted(keys)!r}")


def _parse_event_ref(raw: Any, *, context: str) -> EventRef:
    obj = require_mapping(raw, context=context, error_cls=GraphLoadError)
    if set(obj.keys()) != {"event"}:
        raise GraphLoadError(f"{context} must be an event link object {{\"event\": ...}}")
    ev = require_mapping(obj["event"], context=f"{context}.event", error_cls=GraphLoadError)
    if set(ev.keys()) != {"trigger", "data"}:
        raise GraphLoadError(f"{context}.event must have exactly 'trigger' and 'data' keys")
    return EventRef(
        trigger=_parse_endpoint(ev["trigger"], context=f"{context}.event.trigger"),
        data=_parse_endpoint(ev["data"], context=f"{context}.event.data"),
    )


def _parse_link(raw: Any, *, context: str) -> Link:
    obj = require_mapping(raw, context=f"{context} link", error_cls=GraphLoadError)
    if "event" in obj:
        return _parse_event_ref(obj, context=context)
    return _parse_endpoint(obj, context=context)


def _parse_tensor_spec(raw: Any, *, context: str) -> TensorSpec:
    obj = require_mapping(raw, context=context, error_cls=GraphLoadError)
    if set(obj.keys()) != {"ref", "shape"}:
        raise GraphLoadError(f"{context} must be an object with 'ref' and 'shape'")
    return TensorSpec(
        ref=_parse_link(obj["ref"], context=f"{context}.ref"),
        shape=_parse_shape(obj["shape"], context=f"{context}.shape"),
    )


def _parse_event_tensor_spec(raw: Any, *, context: str) -> EventTensorSpec:
    obj = require_mapping(raw, context=context, error_cls=GraphLoadError)
    if set(obj.keys()) != {"ref", "shape"}:
        raise GraphLoadError(f"{context} must be an object with 'ref' and 'shape'")
    return EventTensorSpec(
        ref=_parse_event_ref(obj["ref"], context=f"{context}.ref"),
        shape=_parse_shape(obj["shape"], context=f"{context}.shape"),
    )


def _parse_dim(raw: Any, *, context: str) -> DimSpec:
    obj = require_mapping(raw, context=context, error_cls=GraphLoadError)
    keys = set(obj.keys())
    if keys == {"index"}:
        return DimIndex(
            index=require_int(obj["index"], context=f"{context}.index", error_cls=GraphLoadError)
        )
    if keys in ({"start", "stop"}, {"start", "stop", "step"}):
        return DimRange(
            start=require_int(obj["start"], context=f"{context}.start", error_cls=GraphLoadError),
            stop=require_int(obj["stop"], context=f"{context}.stop", error_cls=GraphLoadError),
            step=require_int(
                obj.get("step", 1), context=f"{context}.step", error_cls=GraphLoadError
            ),
        )
    raise GraphLoadError(f"{context} has invalid DimSpec keys {sorted(keys)!r}")


def _freeze_nttp_value(raw: Any, *, context: str) -> Hashable:
    if raw is None or isinstance(raw, (bool, str)):
        return raw
    if isinstance(raw, np.bool_):
        return bool(raw)
    if isinstance(raw, (int, np.integer)):
        return int(raw)
    if isinstance(raw, (float, np.floating)):
        fval = float(raw)
        if not math.isfinite(fval):
            raise GraphLoadError(f"{context} must not contain non-finite float {raw!r}")
        return fval
    if isinstance(raw, (list, tuple)):
        return tuple(
            _freeze_nttp_value(item, context=f"{context}[{i}]") for i, item in enumerate(raw)
        )
    raise GraphLoadError(
        f"{context} contains unsupported non-hashable value of type {type(raw).__name__}"
    )


def _freeze_wire_param(raw: Any, *, context: str) -> Hashable:
    """Convert a wire-decoded JSON parameter payload into an immutable, hashable value."""
    if raw is None or isinstance(raw, (bool, str)):
        return raw
    if isinstance(raw, np.bool_):
        return bool(raw)
    if isinstance(raw, (int, np.integer)):
        return int(raw)
    if isinstance(raw, (float, np.floating)):
        fval = float(raw)
        if not math.isfinite(fval):
            raise GraphLoadError(f"{context} must not contain raw non-finite float {raw!r}")
        return fval
    if isinstance(raw, Mapping):
        pairs: list[tuple[str, Hashable]] = []
        for k, v in raw.items():
            key = require_str(k, context=f"{context} key", error_cls=GraphLoadError)
            pairs.append((key, _freeze_wire_param(v, context=f"{context}.{key}")))
        return DecodedParamStruct(tuple(pairs))
    if isinstance(raw, (list, tuple)):
        return tuple(
            _freeze_wire_param(item, context=f"{context}[{i}]") for i, item in enumerate(raw)
        )
    raise GraphLoadError(
        f"{context} contains unsupported parameter value of type {type(raw).__name__}"
    )


def _parse_port_mapping(raw: Any, *, context: str) -> Mapping[str, Any]:
    if raw is None:
        return {}
    obj = require_mapping(raw, context=context, error_cls=GraphLoadError)
    for k in obj:
        require_str(k, context=f"{context} key", error_cls=GraphLoadError)
    return obj


def _parse_node_call(obj: Mapping[str, Any], *, ctx: str) -> NodeCall:
    definition = require_str(
        obj.get("definition"), context=f"{ctx}.definition", error_cls=GraphLoadError
    )
    inputs = tuple(
        (k, _parse_link(v, context=f"{ctx}.inputs[{k!r}]"))
        for k, v in _parse_port_mapping(obj.get("inputs"), context=f"{ctx}.inputs").items()
    )
    tensor_inputs = tuple(
        (k, _parse_tensor_spec(v, context=f"{ctx}.tensor_inputs[{k!r}]"))
        for k, v in _parse_port_mapping(
            obj.get("tensor_inputs"), context=f"{ctx}.tensor_inputs"
        ).items()
    )
    agg_inputs = tuple(
        (
            k,
            tuple(
                _parse_link(item, context=f"{ctx}.aggregate_inputs[{k!r}][{i}]")
                for i, item in enumerate(
                    require_list(
                        v, context=f"{ctx}.aggregate_inputs[{k!r}]", error_cls=GraphLoadError
                    )
                )
            ),
        )
        for k, v in _parse_port_mapping(
            obj.get("aggregate_inputs"), context=f"{ctx}.aggregate_inputs"
        ).items()
    )
    agg_tensor_inputs = tuple(
        (
            k,
            tuple(
                _parse_tensor_spec(item, context=f"{ctx}.aggregate_tensor_inputs[{k!r}][{i}]")
                for i, item in enumerate(
                    require_list(
                        v,
                        context=f"{ctx}.aggregate_tensor_inputs[{k!r}]",
                        error_cls=GraphLoadError,
                    )
                )
            ),
        )
        for k, v in _parse_port_mapping(
            obj.get("aggregate_tensor_inputs"), context=f"{ctx}.aggregate_tensor_inputs"
        ).items()
    )
    events = tuple(
        (k, _parse_event_ref(v, context=f"{ctx}.events[{k!r}]"))
        for k, v in _parse_port_mapping(obj.get("events"), context=f"{ctx}.events").items()
    )
    tensor_events = tuple(
        (k, _parse_event_tensor_spec(v, context=f"{ctx}.tensor_events[{k!r}]"))
        for k, v in _parse_port_mapping(
            obj.get("tensor_events"), context=f"{ctx}.tensor_events"
        ).items()
    )
    nttp_args = tuple(
        (k, _freeze_nttp_value(v, context=f"{ctx}.nttp_args[{k!r}]"))
        for k, v in _parse_port_mapping(obj.get("nttp_args"), context=f"{ctx}.nttp_args").items()
    )

    params: Hashable | None = None
    if "params" in obj:
        raw_params = obj["params"]
        if raw_params is None:
            raise GraphLoadError(
                f"{ctx}.params must not be null (omit 'params' when a node has no parameters)"
            )
        params = _freeze_wire_param(raw_params, context=f"{ctx}.params")

    raw_map_variant = obj.get("map_variant")
    map_variant = (
        require_str(raw_map_variant, context=f"{ctx}.map_variant", error_cls=GraphLoadError)
        if raw_map_variant is not None
        else None
    )

    return NodeCall(
        definition=definition,
        inputs=inputs,
        tensor_inputs=tensor_inputs,
        aggregate_inputs=agg_inputs,
        aggregate_tensor_inputs=agg_tensor_inputs,
        events=events,
        tensor_events=tensor_events,
        nttp_args=nttp_args,
        params=params,
        map_variant=map_variant,
    )


def _parse_node(raw: Any, *, node_idx: int) -> tuple[GraphNode, frozenset[str], tuple[str, ...]]:
    ctx = f"nodes[{node_idx}]"
    obj = require_mapping(raw, context=ctx, error_cls=GraphLoadError)

    raw_tags = require_list(obj.get("tags", []), context=f"{ctx}.tags", error_cls=GraphLoadError)
    tags = frozenset(
        require_str(t, context=f"{ctx}.tags[{i}]", error_cls=GraphLoadError)
        for i, t in enumerate(raw_tags)
    )
    raw_unique = require_list(
        obj.get("unique_names", []), context=f"{ctx}.unique_names", error_cls=GraphLoadError
    )
    unique_names = tuple(
        sorted(
            require_str(u, context=f"{ctx}.unique_names[{i}]", error_cls=GraphLoadError)
            for i, u in enumerate(raw_unique)
        )
    )
    kind = require_str(obj.get("kind"), context=f"{ctx}.kind", error_cls=GraphLoadError)

    node: GraphNode
    try:
        if kind == "NodeCall":
            node = _parse_node_call(obj, ctx=ctx)
        elif kind == "FieldAccess":
            node = FieldAccess(
                source=_parse_link(obj.get("source"), context=f"{ctx}.source"),
                field_name=require_str(
                    obj.get("field"), context=f"{ctx}.field", error_cls=GraphLoadError
                ),
                field_type=require_str(
                    obj.get("field_type"), context=f"{ctx}.field_type", error_cls=GraphLoadError
                ),
            )
        elif kind == "TensorIndex":
            raw_indices = require_list(
                obj.get("indices"), context=f"{ctx}.indices", error_cls=GraphLoadError
            )
            node = TensorIndex(
                source=_parse_tensor_spec(obj.get("source"), context=f"{ctx}.source"),
                indices=tuple(
                    require_int(idx, context=f"{ctx}.indices[{i}]", error_cls=GraphLoadError)
                    for i, idx in enumerate(raw_indices)
                ),
                element_type=require_str(
                    obj.get("element_type"),
                    context=f"{ctx}.element_type",
                    error_cls=GraphLoadError,
                ),
            )
        elif kind == "TensorSlice":
            raw_dims = require_list(
                obj.get("dims"), context=f"{ctx}.dims", error_cls=GraphLoadError
            )
            node = TensorSlice(
                source=_parse_tensor_spec(obj.get("source"), context=f"{ctx}.source"),
                dims=tuple(
                    _parse_dim(d, context=f"{ctx}.dims[{i}]") for i, d in enumerate(raw_dims)
                ),
                output_shape=_parse_shape(obj.get("output_shape"), context=f"{ctx}.output_shape"),
                element_type=require_str(
                    obj.get("element_type"),
                    context=f"{ctx}.element_type",
                    error_cls=GraphLoadError,
                ),
            )
        elif kind == "TensorGather":
            raw_sources = require_list(
                obj.get("sources"), context=f"{ctx}.sources", error_cls=GraphLoadError
            )
            node = TensorGather(
                sources=tuple(
                    _parse_link(s, context=f"{ctx}.sources[{i}]")
                    for i, s in enumerate(raw_sources)
                ),
                shape=_parse_shape(obj.get("shape"), context=f"{ctx}.shape"),
                element_type=require_str(
                    obj.get("element_type"),
                    context=f"{ctx}.element_type",
                    error_cls=GraphLoadError,
                ),
            )
        elif kind == "TensorReshape":
            node = TensorReshape(
                source=_parse_tensor_spec(obj.get("source"), context=f"{ctx}.source"),
                shape=_parse_shape(obj.get("shape"), context=f"{ctx}.shape"),
                element_type=require_str(
                    obj.get("element_type"),
                    context=f"{ctx}.element_type",
                    error_cls=GraphLoadError,
                ),
            )
        elif kind == "TensorTranspose":
            raw_axes = _parse_shape(obj.get("axes"), context=f"{ctx}.axes")
            if len(raw_axes) != 2:
                raise GraphLoadError(f"{ctx}.axes must have length 2, got {raw_axes!r}")
            raw_out_shape = _parse_shape(obj.get("output_shape"), context=f"{ctx}.output_shape")
            if len(raw_out_shape) != 2:
                raise GraphLoadError(
                    f"{ctx}.output_shape must have length 2, got {raw_out_shape!r}"
                )
            node = TensorTranspose(
                source=_parse_tensor_spec(obj.get("source"), context=f"{ctx}.source"),
                axes=(raw_axes[0], raw_axes[1]),
                output_shape=(raw_out_shape[0], raw_out_shape[1]),
                element_type=require_str(
                    obj.get("element_type"),
                    context=f"{ctx}.element_type",
                    error_cls=GraphLoadError,
                ),
            )
        else:
            raise GraphLoadError(f"{ctx} has unsupported node kind {kind!r}")
    except GraphLoadError:
        raise
    except (ValueError, TypeError, IndexError) as exc:
        raise GraphLoadError(f"{ctx}: {exc}") from exc

    return node, tags, unique_names


def load_graph_dict(data: Mapping[str, Any]) -> GraphSnapshot:
    """Deserialize a ``graph.json`` v2 dictionary into an immutable ``GraphSnapshot``."""
    obj = require_mapping(data, context="graph payload", error_cls=GraphLoadError)
    schema_version = obj.get("schema_version")
    if (
        isinstance(schema_version, bool)
        or not isinstance(schema_version, int)
        or schema_version != SUPPORTED_GRAPH_SCHEMA_VERSION
    ):
        raise GraphLoadError(
            f"unsupported graph schema_version {schema_version!r} "
            f"(expected {SUPPORTED_GRAPH_SCHEMA_VERSION})"
        )

    raw_externals = require_list(
        obj.get("externals"), context="graph 'externals'", error_cls=GraphLoadError
    )
    externals: list[ExternalDecl] = []
    for i, raw_ext in enumerate(raw_externals):
        ctx = f"externals[{i}]"
        eobj = require_mapping(raw_ext, context=ctx, error_cls=GraphLoadError)
        name = require_str(eobj.get("name"), context=f"{ctx}.name", error_cls=GraphLoadError)
        ext_kind = require_str(eobj.get("kind"), context=f"{ctx}.kind", error_cls=GraphLoadError)
        type_name = require_str(eobj.get("type"), context=f"{ctx}.type", error_cls=GraphLoadError)
        raw_shape = eobj.get("shape")
        if ext_kind == "scalar":
            if raw_shape is not None:
                raise GraphLoadError(f"{ctx}: scalar external {name!r} must not declare 'shape'")
            shape: tuple[int, ...] | None = None
        elif ext_kind == "tensor":
            shape = _parse_shape(raw_shape, context=f"{ctx}.shape")
        else:
            raise GraphLoadError(f"{ctx}: invalid external kind {ext_kind!r}")
        try:
            externals.append(ExternalDecl(name=name, type_name=type_name, shape=shape))
        except (ValueError, TypeError, IndexError) as exc:
            raise GraphLoadError(f"{ctx}: {exc}") from exc

    raw_nodes = require_list(obj.get("nodes"), context="graph 'nodes'", error_cls=GraphLoadError)
    nodes: list[GraphNode] = []
    tags: list[frozenset[str]] = []
    unique_names: list[tuple[str, ...]] = []
    for idx, raw_node in enumerate(raw_nodes):
        node, node_tags, node_uniques = _parse_node(raw_node, node_idx=idx)
        nodes.append(node)
        tags.append(node_tags)
        unique_names.append(node_uniques)

    raw_outputs = require_list(
        obj.get("outputs"), context="graph 'outputs'", error_cls=GraphLoadError
    )
    outputs: list[OutputDecl] = []
    seen_outputs: set[str] = set()
    for i, raw_out in enumerate(raw_outputs):
        ctx = f"outputs[{i}]"
        oobj = require_mapping(raw_out, context=ctx, error_cls=GraphLoadError)
        out_name = require_str(oobj.get("name"), context=f"{ctx}.name", error_cls=GraphLoadError)
        if out_name in seen_outputs:
            raise GraphLoadError(f"duplicate output {out_name!r}")
        seen_outputs.add(out_name)
        raw_out_shape = oobj.get("shape")
        outputs.append(
            OutputDecl(
                name=out_name,
                ref=_parse_link(oobj.get("ref"), context=f"{ctx}.ref"),
                type_name=require_str(
                    oobj.get("type"), context=f"{ctx}.type", error_cls=GraphLoadError
                ),
                shape=_parse_shape(raw_out_shape, context=f"{ctx}.shape")
                if raw_out_shape is not None
                else None,
            )
        )

    raw_groups = require_list(
        obj.get("trigger_groups", []),
        context="graph 'trigger_groups'",
        error_cls=GraphLoadError,
    )
    trigger_groups: list[tuple[str, tuple[str, ...]]] = []
    seen_groups: set[str] = set()
    for i, raw_group in enumerate(raw_groups):
        ctx = f"trigger_groups[{i}]"
        gobj = require_mapping(raw_group, context=ctx, error_cls=GraphLoadError)
        group_name = require_str(gobj.get("name"), context=f"{ctx}.name", error_cls=GraphLoadError)
        if group_name in seen_groups:
            raise GraphLoadError(f"duplicate trigger group {group_name!r}")
        seen_groups.add(group_name)
        raw_exts = require_list(
            gobj.get("externals"), context=f"{ctx}.externals", error_cls=GraphLoadError
        )
        trigger_groups.append(
            (
                group_name,
                tuple(
                    require_str(e, context=f"{ctx}.externals[{j}]", error_cls=GraphLoadError)
                    for j, e in enumerate(raw_exts)
                ),
            )
        )

    return GraphSnapshot(
        externals=tuple(externals),
        nodes=tuple(nodes),
        tags=tuple(tags),
        unique_names=tuple(unique_names),
        outputs=tuple(outputs),
        trigger_groups=tuple(trigger_groups),
    )


def load_graph_json(text: str) -> GraphSnapshot:
    """Parse strict RFC-8259 ``graph.json`` v2 text into an immutable ``GraphSnapshot``."""
    data = loads_strict_json(text, context="graph.json", error_cls=GraphLoadError)
    return load_graph_dict(data)
