"""Immutable GraphSnapshot and exact graph.json v2 deserializer."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, NoReturn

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
from tapeout.ir.refs import EventRef, ExternalRef, Link, OutputRef
from tapeout.ir.serialize import encode_wire_json
from tapeout.prep.errors import GraphPrepError

SUPPORTED_GRAPH_SCHEMA_VERSION = 2


@dataclass(frozen=True)
class GraphSnapshot:
    """Immutable snapshot of a Tapeout Graph IR (from live Graph or graph.json v2)."""

    externals: tuple[ExternalDecl, ...]
    externals_by_name: Mapping[str, ExternalDecl]
    nodes: tuple[GraphNode, ...]
    tags: tuple[frozenset[str], ...]
    unique_names: tuple[tuple[str, ...], ...]
    outputs: tuple[OutputDecl, ...]
    trigger_groups: tuple[tuple[str, tuple[str, ...]], ...]

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "externals_by_name", MappingProxyType(dict(self.externals_by_name))
        )


def snapshot_from_graph(graph: Graph) -> GraphSnapshot:
    """Capture an immutable ``GraphSnapshot`` from a live ``tapeout.ir.Graph``."""
    externals = tuple(graph.externals.values())
    externals_by_name = {ext.name: ext for ext in externals}
    nodes = graph.nodes

    tags: list[frozenset[str]] = []
    unique_names: list[tuple[str, ...]] = []
    for node_id in range(len(nodes)):
        state = graph.node_state(node_id)
        tags.append(state.tag_set.all_tags())
        unique_names.append(tuple(sorted(state.unique_names)))

    outputs = tuple(graph.outputs.values())
    trigger_groups = tuple((name, tuple(exts)) for name, exts in graph.trigger_groups.items())

    return GraphSnapshot(
        externals=externals,
        externals_by_name=externals_by_name,
        nodes=nodes,
        tags=tuple(tags),
        unique_names=tuple(unique_names),
        outputs=outputs,
        trigger_groups=trigger_groups,
    )


def _reject_json_constant(token: str) -> NoReturn:
    raise GraphPrepError(f"non-standard JSON constant {token!r} is not allowed in graph.json")


def _require_str(raw: Any, *, context: str, non_empty: bool = True) -> str:
    if not isinstance(raw, str):
        raise GraphPrepError(f"{context} must be a string, got {type(raw).__name__}")
    if non_empty and not raw:
        raise GraphPrepError(f"{context} must be non-empty")
    return raw


def _require_int(raw: Any, *, context: str) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise GraphPrepError(f"{context} must be an integer, got {raw!r}")
    return raw


def _parse_shape(raw: Any, *, context: str) -> tuple[int, ...]:
    if not isinstance(raw, list):
        raise GraphPrepError(f"{context} must be a list of integers")
    return tuple(_require_int(d, context=f"{context}[{i}]") for i, d in enumerate(raw))


def _parse_endpoint(raw: Any, *, context: str) -> OutputRef | ExternalRef:
    if not isinstance(raw, Mapping):
        raise GraphPrepError(f"{context} endpoint must be an object, got {type(raw).__name__}")
    keys = set(raw.keys())
    if keys == {"ext"}:
        return ExternalRef(_require_str(raw["ext"], context=f"{context}.ext"))
    if keys == {"node", "port"}:
        node_id = _require_int(raw["node"], context=f"{context}.node")
        port = _require_str(raw["port"], context=f"{context}.port")
        return OutputRef(node_id=node_id, port=port)
    raise GraphPrepError(f"{context} has invalid endpoint object keys {sorted(keys)!r}")


def _parse_event_ref(raw: Any, *, context: str) -> EventRef:
    if not isinstance(raw, Mapping) or set(raw.keys()) != {"event"}:
        raise GraphPrepError(f"{context} must be an event link object {{\"event\": ...}}")
    ev = raw["event"]
    if not isinstance(ev, Mapping) or set(ev.keys()) != {"trigger", "data"}:
        raise GraphPrepError(f"{context}.event must have exactly 'trigger' and 'data' keys")
    trigger = _parse_endpoint(ev["trigger"], context=f"{context}.event.trigger")
    data = _parse_endpoint(ev["data"], context=f"{context}.event.data")
    return EventRef(trigger=trigger, data=data)


def _parse_link(raw: Any, *, context: str) -> Link:
    if not isinstance(raw, Mapping):
        raise GraphPrepError(f"{context} link must be an object, got {type(raw).__name__}")
    if "event" in raw:
        return _parse_event_ref(raw, context=context)
    return _parse_endpoint(raw, context=context)


def _parse_tensor_spec(raw: Any, *, context: str) -> TensorSpec:
    if not isinstance(raw, Mapping) or set(raw.keys()) != {"ref", "shape"}:
        raise GraphPrepError(f"{context} must be an object with 'ref' and 'shape'")
    ref = _parse_link(raw["ref"], context=f"{context}.ref")
    shape = _parse_shape(raw["shape"], context=f"{context}.shape")
    return TensorSpec(ref=ref, shape=shape)


def _parse_event_tensor_spec(raw: Any, *, context: str) -> EventTensorSpec:
    if not isinstance(raw, Mapping) or set(raw.keys()) != {"ref", "shape"}:
        raise GraphPrepError(f"{context} must be an object with 'ref' and 'shape'")
    ref = _parse_event_ref(raw["ref"], context=f"{context}.ref")
    shape = _parse_shape(raw["shape"], context=f"{context}.shape")
    return EventTensorSpec(ref=ref, shape=shape)


def _parse_dim(raw: Any, *, context: str) -> DimSpec:
    if not isinstance(raw, Mapping):
        raise GraphPrepError(f"{context} must be an object")
    keys = set(raw.keys())
    if keys == {"index"}:
        return DimIndex(index=_require_int(raw["index"], context=f"{context}.index"))
    if keys == {"start", "stop", "step"} or keys == {"start", "stop"}:
        start = _require_int(raw["start"], context=f"{context}.start")
        stop = _require_int(raw["stop"], context=f"{context}.stop")
        step = _require_int(raw.get("step", 1), context=f"{context}.step")
        return DimRange(start=start, stop=stop, step=step)
    raise GraphPrepError(f"{context} has invalid DimSpec keys {sorted(keys)!r}")


def _freeze_nttp_value(raw: Any, *, context: str) -> Any:
    if isinstance(raw, (bool, int, float, str)) or raw is None:
        return raw
    if isinstance(raw, list):
        return tuple(_freeze_nttp_value(item, context=context) for item in raw)
    raise GraphPrepError(
        f"{context} contains unsupported non-hashable value of type {type(raw).__name__}"
    )


def _parse_port_mapping(raw: Any, *, context: str) -> Mapping[str, Any]:
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise GraphPrepError(f"{context} must be an object")
    for k in raw:
        _require_str(k, context=f"{context} key")
    return raw


def _parse_node(raw: Any, *, node_idx: int) -> tuple[GraphNode, frozenset[str], tuple[str, ...]]:
    ctx = f"nodes[{node_idx}]"
    if not isinstance(raw, Mapping):
        raise GraphPrepError(f"{ctx} must be an object")

    raw_tags = raw.get("tags", [])
    if not isinstance(raw_tags, list):
        raise GraphPrepError(f"{ctx}.tags must be a list")
    tags = frozenset(_require_str(t, context=f"{ctx}.tags[{i}]") for i, t in enumerate(raw_tags))

    raw_unique = raw.get("unique_names", [])
    if not isinstance(raw_unique, list):
        raise GraphPrepError(f"{ctx}.unique_names must be a list")
    unique_names = tuple(
        sorted(
            _require_str(u, context=f"{ctx}.unique_names[{i}]")
            for i, u in enumerate(raw_unique)
        )
    )

    kind = _require_str(raw.get("kind"), context=f"{ctx}.kind")

    if kind == "NodeCall":
        definition = _require_str(raw.get("definition"), context=f"{ctx}.definition")

        raw_inputs = _parse_port_mapping(raw.get("inputs"), context=f"{ctx}.inputs")
        inputs = tuple(
            (k, _parse_link(v, context=f"{ctx}.inputs[{k!r}]")) for k, v in raw_inputs.items()
        )

        raw_tensor_inputs = _parse_port_mapping(
            raw.get("tensor_inputs"), context=f"{ctx}.tensor_inputs"
        )
        tensor_inputs = tuple(
            (k, _parse_tensor_spec(v, context=f"{ctx}.tensor_inputs[{k!r}]"))
            for k, v in raw_tensor_inputs.items()
        )

        raw_agg_inputs = _parse_port_mapping(
            raw.get("aggregate_inputs"), context=f"{ctx}.aggregate_inputs"
        )
        agg_inputs_list: list[tuple[str, tuple[Link, ...]]] = []
        for k, v in raw_agg_inputs.items():
            if not isinstance(v, list):
                raise GraphPrepError(f"{ctx}.aggregate_inputs[{k!r}] must be a list")
            agg_inputs_list.append(
                (
                    k,
                    tuple(
                        _parse_link(item, context=f"{ctx}.aggregate_inputs[{k!r}][{i}]")
                        for i, item in enumerate(v)
                    ),
                )
            )

        raw_agg_tensor = _parse_port_mapping(
            raw.get("aggregate_tensor_inputs"), context=f"{ctx}.aggregate_tensor_inputs"
        )
        agg_tensor_list: list[tuple[str, tuple[TensorSpec, ...]]] = []
        for k, v in raw_agg_tensor.items():
            if not isinstance(v, list):
                raise GraphPrepError(f"{ctx}.aggregate_tensor_inputs[{k!r}] must be a list")
            agg_tensor_list.append(
                (
                    k,
                    tuple(
                        _parse_tensor_spec(
                            item, context=f"{ctx}.aggregate_tensor_inputs[{k!r}][{i}]"
                        )
                        for i, item in enumerate(v)
                    ),
                )
            )

        raw_events = _parse_port_mapping(raw.get("events"), context=f"{ctx}.events")
        events = tuple(
            (k, _parse_event_ref(v, context=f"{ctx}.events[{k!r}]")) for k, v in raw_events.items()
        )

        raw_tensor_events = _parse_port_mapping(
            raw.get("tensor_events"), context=f"{ctx}.tensor_events"
        )
        tensor_events = tuple(
            (k, _parse_event_tensor_spec(v, context=f"{ctx}.tensor_events[{k!r}]"))
            for k, v in raw_tensor_events.items()
        )

        raw_nttp = _parse_port_mapping(raw.get("nttp_args"), context=f"{ctx}.nttp_args")
        nttp_args = tuple(
            (k, _freeze_nttp_value(v, context=f"{ctx}.nttp_args[{k!r}]"))
            for k, v in raw_nttp.items()
        )

        params_json: str | None = None
        if "params_json" in raw and raw["params_json"] is not None:
            params_json = encode_wire_json(raw["params_json"])

        raw_map_variant = raw.get("map_variant")
        map_variant: str | None = None
        if raw_map_variant is not None:
            map_variant = _require_str(raw_map_variant, context=f"{ctx}.map_variant")

        node: GraphNode = NodeCall(
            definition=definition,
            inputs=inputs,
            tensor_inputs=tensor_inputs,
            aggregate_inputs=tuple(agg_inputs_list),
            aggregate_tensor_inputs=tuple(agg_tensor_list),
            events=events,
            tensor_events=tensor_events,
            nttp_args=nttp_args,
            params_json=params_json,
            map_variant=map_variant,
        )
        return node, tags, unique_names

    if kind == "FieldAccess":
        source = _parse_link(raw.get("source"), context=f"{ctx}.source")
        field_name = _require_str(raw.get("field"), context=f"{ctx}.field")
        field_type = _require_str(raw.get("field_type"), context=f"{ctx}.field_type")
        node = FieldAccess(source=source, field_name=field_name, field_type=field_type)
        return node, tags, unique_names

    if kind == "TensorIndex":
        source_spec = _parse_tensor_spec(raw.get("source"), context=f"{ctx}.source")
        raw_indices = raw.get("indices")
        if not isinstance(raw_indices, list):
            raise GraphPrepError(f"{ctx}.indices must be a list")
        indices = tuple(
            _require_int(idx, context=f"{ctx}.indices[{i}]") for i, idx in enumerate(raw_indices)
        )
        element_type = _require_str(raw.get("element_type"), context=f"{ctx}.element_type")
        try:
            node = TensorIndex(source=source_spec, indices=indices, element_type=element_type)
        except (ValueError, TypeError, IndexError) as exc:
            raise GraphPrepError(f"{ctx}: {exc}") from exc
        return node, tags, unique_names

    if kind == "TensorSlice":
        source_spec = _parse_tensor_spec(raw.get("source"), context=f"{ctx}.source")
        raw_dims = raw.get("dims")
        if not isinstance(raw_dims, list):
            raise GraphPrepError(f"{ctx}.dims must be a list")
        dims = tuple(_parse_dim(d, context=f"{ctx}.dims[{i}]") for i, d in enumerate(raw_dims))
        output_shape = _parse_shape(raw.get("output_shape"), context=f"{ctx}.output_shape")
        element_type = _require_str(raw.get("element_type"), context=f"{ctx}.element_type")
        node = TensorSlice(
            source=source_spec,
            dims=dims,
            output_shape=output_shape,
            element_type=element_type,
        )
        return node, tags, unique_names

    if kind == "TensorGather":
        raw_sources = raw.get("sources")
        if not isinstance(raw_sources, list):
            raise GraphPrepError(f"{ctx}.sources must be a list")
        sources = tuple(
            _parse_link(s, context=f"{ctx}.sources[{i}]") for i, s in enumerate(raw_sources)
        )
        shape = _parse_shape(raw.get("shape"), context=f"{ctx}.shape")
        element_type = _require_str(raw.get("element_type"), context=f"{ctx}.element_type")
        try:
            node = TensorGather(sources=sources, shape=shape, element_type=element_type)
        except (ValueError, TypeError, IndexError) as exc:
            raise GraphPrepError(f"{ctx}: {exc}") from exc
        return node, tags, unique_names

    if kind == "TensorReshape":
        source_spec = _parse_tensor_spec(raw.get("source"), context=f"{ctx}.source")
        shape = _parse_shape(raw.get("shape"), context=f"{ctx}.shape")
        element_type = _require_str(raw.get("element_type"), context=f"{ctx}.element_type")
        try:
            node = TensorReshape(source=source_spec, shape=shape, element_type=element_type)
        except (ValueError, TypeError, IndexError) as exc:
            raise GraphPrepError(f"{ctx}: {exc}") from exc
        return node, tags, unique_names

    if kind == "TensorTranspose":
        source_spec = _parse_tensor_spec(raw.get("source"), context=f"{ctx}.source")
        raw_axes = _parse_shape(raw.get("axes"), context=f"{ctx}.axes")
        if len(raw_axes) != 2:
            raise GraphPrepError(f"{ctx}.axes must have length 2, got {raw_axes!r}")
        raw_out_shape = _parse_shape(raw.get("output_shape"), context=f"{ctx}.output_shape")
        if len(raw_out_shape) != 2:
            raise GraphPrepError(f"{ctx}.output_shape must have length 2, got {raw_out_shape!r}")
        element_type = _require_str(raw.get("element_type"), context=f"{ctx}.element_type")
        axes: tuple[int, int] = (raw_axes[0], raw_axes[1])
        out_shape: tuple[int, int] = (raw_out_shape[0], raw_out_shape[1])
        try:
            node = TensorTranspose(
                source=source_spec,
                axes=axes,
                output_shape=out_shape,
                element_type=element_type,
            )
        except (ValueError, TypeError, IndexError) as exc:
            raise GraphPrepError(f"{ctx}: {exc}") from exc
        return node, tags, unique_names

    raise GraphPrepError(f"{ctx} has unsupported node kind {kind!r}")


def load_graph_dict(data: Mapping[str, Any]) -> GraphSnapshot:
    """Deserialize a graph.json v2 dictionary into an immutable ``GraphSnapshot``."""
    if not isinstance(data, Mapping):
        raise GraphPrepError("graph payload must be a JSON object")

    schema_version = data.get("schema_version")
    if (
        isinstance(schema_version, bool)
        or not isinstance(schema_version, int)
        or schema_version != SUPPORTED_GRAPH_SCHEMA_VERSION
    ):
        raise GraphPrepError(
            f"unsupported graph schema_version {schema_version!r} "
            f"(expected {SUPPORTED_GRAPH_SCHEMA_VERSION})"
        )

    raw_externals = data.get("externals")
    if not isinstance(raw_externals, list):
        raise GraphPrepError("graph 'externals' must be a list")

    externals: list[ExternalDecl] = []
    externals_by_name: dict[str, ExternalDecl] = {}
    for i, raw_ext in enumerate(raw_externals):
        ctx = f"externals[{i}]"
        if not isinstance(raw_ext, Mapping):
            raise GraphPrepError(f"{ctx} must be an object")
        name = _require_str(raw_ext.get("name"), context=f"{ctx}.name")
        if name in externals_by_name:
            raise GraphPrepError(f"duplicate external {name!r}")
        ext_kind = _require_str(raw_ext.get("kind"), context=f"{ctx}.kind")
        type_name = _require_str(raw_ext.get("type"), context=f"{ctx}.type")
        raw_shape = raw_ext.get("shape")
        if ext_kind == "scalar":
            if raw_shape is not None:
                raise GraphPrepError(f"{ctx}: scalar external {name!r} must not declare 'shape'")
            try:
                decl = ExternalDecl(name=name, type_name=type_name, shape=None)
            except (ValueError, TypeError, IndexError) as exc:
                raise GraphPrepError(f"{ctx}: {exc}") from exc
        elif ext_kind == "tensor":
            shape = _parse_shape(raw_shape, context=f"{ctx}.shape")
            try:
                decl = ExternalDecl(name=name, type_name=type_name, shape=shape)
            except (ValueError, TypeError, IndexError) as exc:
                raise GraphPrepError(f"{ctx}: {exc}") from exc
        else:
            raise GraphPrepError(f"{ctx}: invalid external kind {ext_kind!r}")
        externals.append(decl)
        externals_by_name[name] = decl

    raw_nodes = data.get("nodes")
    if not isinstance(raw_nodes, list):
        raise GraphPrepError("graph 'nodes' must be a list")

    nodes: list[GraphNode] = []
    tags: list[frozenset[str]] = []
    unique_names: list[tuple[str, ...]] = []
    for idx, raw_node in enumerate(raw_nodes):
        node, node_tags, node_uniques = _parse_node(raw_node, node_idx=idx)
        nodes.append(node)
        tags.append(node_tags)
        unique_names.append(node_uniques)

    raw_outputs = data.get("outputs")
    if not isinstance(raw_outputs, list):
        raise GraphPrepError("graph 'outputs' must be a list")

    outputs: list[OutputDecl] = []
    seen_outputs: set[str] = set()
    for i, raw_out in enumerate(raw_outputs):
        ctx = f"outputs[{i}]"
        if not isinstance(raw_out, Mapping):
            raise GraphPrepError(f"{ctx} must be an object")
        out_name = _require_str(raw_out.get("name"), context=f"{ctx}.name")
        if out_name in seen_outputs:
            raise GraphPrepError(f"duplicate output {out_name!r}")
        seen_outputs.add(out_name)
        ref = _parse_link(raw_out.get("ref"), context=f"{ctx}.ref")
        type_name = _require_str(raw_out.get("type"), context=f"{ctx}.type")
        raw_shape = raw_out.get("shape")
        out_shape: tuple[int, ...] | None = None
        if raw_shape is not None:
            out_shape = _parse_shape(raw_shape, context=f"{ctx}.shape")
        outputs.append(OutputDecl(name=out_name, ref=ref, type_name=type_name, shape=out_shape))

    raw_groups = data.get("trigger_groups", [])
    if not isinstance(raw_groups, list):
        raise GraphPrepError("graph 'trigger_groups' must be a list")

    trigger_groups: list[tuple[str, tuple[str, ...]]] = []
    seen_groups: set[str] = set()
    for i, raw_group in enumerate(raw_groups):
        ctx = f"trigger_groups[{i}]"
        if not isinstance(raw_group, Mapping):
            raise GraphPrepError(f"{ctx} must be an object")
        group_name = _require_str(raw_group.get("name"), context=f"{ctx}.name")
        if group_name in seen_groups:
            raise GraphPrepError(f"duplicate trigger group {group_name!r}")
        seen_groups.add(group_name)
        raw_group_exts = raw_group.get("externals")
        if not isinstance(raw_group_exts, list):
            raise GraphPrepError(f"{ctx}.externals must be a list")
        group_exts = tuple(
            _require_str(e, context=f"{ctx}.externals[{j}]")
            for j, e in enumerate(raw_group_exts)
        )
        trigger_groups.append((group_name, group_exts))

    return GraphSnapshot(
        externals=tuple(externals),
        externals_by_name=externals_by_name,
        nodes=tuple(nodes),
        tags=tuple(tags),
        unique_names=tuple(unique_names),
        outputs=tuple(outputs),
        trigger_groups=tuple(trigger_groups),
    )


def load_graph_json(text: str) -> GraphSnapshot:
    """Parse strict RFC-8259 graph.json v2 text into an immutable ``GraphSnapshot``."""
    try:
        data = json.loads(text, parse_constant=_reject_json_constant)
    except json.JSONDecodeError as exc:
        raise GraphPrepError(f"invalid graph JSON: {exc}") from exc
    return load_graph_dict(data)
