"""Immutable GraphSnapshot capture and Pydantic v2 strict graph.json v2 deserializer."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Hashable, Mapping
from dataclasses import dataclass, field
from itertools import chain
from types import MappingProxyType
from typing import Annotated, Any, Literal, cast

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from tapeout.ir.graph import Graph
from tapeout.ir.nodes import DecodedParamStruct as DecodedParamStruct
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
    StructuralConstant,
    TensorGather,
    TensorIndex,
    TensorReshape,
    TensorSlice,
    TensorSpec,
    TensorTranspose,
)
from tapeout.ir.refs import EventRef, ExternalRef, OutputRef, invalid_node_id_message
from tapeout.prep.errors import GraphLoadError
from tapeout.registry import (
    U64_MAX,
    AnyStructuralValue,
    GraphContracts,
    NttpParamContract,
    NttpScalarKind,
    StructuralScalar,
    StructuralStruct,
    UnboundScalar,
    UnboundStruct,
    ValueType,
    coerce_scalar_raw,
    unbound_from_wire,
    value_type_from_wire,
)
from tapeout.registry._json import loads_strict_json

SUPPORTED_GRAPH_SCHEMA_VERSION = 2

_WIRE_STRICT = ConfigDict(strict=True, extra="forbid")
type _NonEmptyStr = Annotated[str, Field(min_length=1)]
type _WireTypeField = _NonEmptyStr | dict[str, Any]


# ===== Public Immutable Snapshot Types =====


@dataclass(frozen=True, slots=True)
class GraphSnapshot:
    """Immutable snapshot of a Tapeout Graph IR (pre- or post-DCE, invariant node IDs)."""

    externals: tuple[ExternalDecl, ...]
    nodes: Mapping[int, GraphNode]
    tags: Mapping[int, frozenset[str]]
    unique_names: Mapping[int, tuple[str, ...]]
    outputs: tuple[OutputDecl, ...]
    trigger_groups: tuple[tuple[str, tuple[str, ...]], ...]
    dead_params: frozenset[int] = frozenset()
    contracts: GraphContracts = field(default_factory=GraphContracts)
    externals_by_name: Mapping[str, ExternalDecl] = field(init=False)

    def __post_init__(self) -> None:
        by_name: dict[str, ExternalDecl] = {}
        for ext in self.externals:
            if ext.name in by_name:
                raise GraphLoadError(f"duplicate external {ext.name!r}")
            by_name[ext.name] = ext
        for nid in chain(self.nodes, self.dead_params):
            if isinstance(nid, bool) or not isinstance(nid, int) or not 0 <= nid <= U64_MAX:
                raise GraphLoadError(invalid_node_id_message(nid))
        object.__setattr__(
            self, "nodes", MappingProxyType({nid: self.nodes[nid] for nid in sorted(self.nodes)})
        )
        object.__setattr__(self, "tags", MappingProxyType(dict(self.tags)))
        object.__setattr__(self, "unique_names", MappingProxyType(dict(self.unique_names)))
        object.__setattr__(self, "externals_by_name", MappingProxyType(by_name))


# ===== Live Graph Snapshot Capture & Value Freezing =====


def _validate_nttp_value(value: Any, *, context: str) -> None:
    """Reject non-finite floats in ``nttp_args`` so wire round-trips remain unambiguous."""
    if isinstance(value, (StructuralScalar, StructuralStruct, UnboundScalar, UnboundStruct)):
        return
    if isinstance(value, (float, np.floating)):
        if not math.isfinite(float(value)):
            raise GraphLoadError(f"{context} must not contain non-finite float {value!r}")
        return
    if isinstance(value, BaseModel):
        for fname in type(value).model_fields:
            _validate_nttp_value(getattr(value, fname), context=f"{context}.{fname}")
        return
    if isinstance(value, DecodedParamStruct):
        for k, v in value.fields:
            _validate_nttp_value(v, context=f"{context}.{k}")
        return
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        for f in dataclasses.fields(value):
            _validate_nttp_value(getattr(value, f.name), context=f"{context}.{f.name}")
        return
    if isinstance(value, Mapping):
        for k, v in value.items():
            _validate_nttp_value(v, context=f"{context}.{k}")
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
    nodes: dict[int, GraphNode] = {}
    tags: dict[int, frozenset[str]] = {}
    unique_names: dict[int, tuple[str, ...]] = {}
    for node_id, node in graph.nodes.items():
        if isinstance(node, NodeCall):
            for key, val in node.nttp_args:
                _validate_nttp_value(val, context=f"nodes[{node_id}].nttp_args[{key!r}]")
        nodes[node_id] = node
        state = graph.node_state(node_id)
        tags[node_id] = state.tag_set.all_tags()
        unique_names[node_id] = tuple(sorted(state.unique_names))

    return GraphSnapshot(
        externals=externals,
        nodes=nodes,
        tags=tags,
        unique_names=unique_names,
        outputs=tuple(graph.outputs.values()),
        trigger_groups=tuple((name, tuple(exts)) for name, exts in graph.trigger_groups.items()),
        contracts=graph.contracts,
    )


def _freeze_value(raw: Any, *, allow_mapping: bool, context: str) -> Hashable:
    """Convert JSON/NumPy param values into immutable, hashable Python values."""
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
    if allow_mapping and isinstance(raw, Mapping):
        pairs: list[tuple[str, Hashable]] = []
        for k, v in raw.items():
            if not isinstance(k, str) or not k:
                raise GraphLoadError(f"{context} key must be a non-empty string, got {k!r}")
            pairs.append((k, _freeze_value(v, allow_mapping=True, context=f"{context}.{k}")))
        return DecodedParamStruct(tuple(pairs))
    if isinstance(raw, (list, tuple)):
        return tuple(
            _freeze_value(item, allow_mapping=allow_mapping, context=f"{context}[{i}]")
            for i, item in enumerate(raw)
        )
    raise GraphLoadError(f"{context} contains unsupported value of type {type(raw).__name__}")


def _hydrate_param_arg(
    param: NttpParamContract, raw: AnyStructuralValue
) -> AnyStructuralValue:
    """Hydrate an unbound wire NTTP arg into a typed ``StructuralValue`` when matching contract."""
    if isinstance(raw, (StructuralScalar, StructuralStruct)):
        return raw
    try:
        if param.type != "struct":
            norm = coerce_scalar_raw(raw, param.type, context=param.name)
            return StructuralScalar(kind=cast(NttpScalarKind, param.type), value=norm)
        if not isinstance(raw, UnboundStruct):
            return raw
        raw_map = raw.as_dict()
        if set(raw_map.keys()) != {f.name for f in param.fields}:
            return raw
        typed_fields = tuple(
            (
                f.name,
                StructuralScalar(
                    kind=cast(NttpScalarKind, f.type),
                    value=coerce_scalar_raw(
                        raw_map[f.name], f.type, context=f"{param.name}.{f.name}"
                    ),
                ),
            )
            for f in param.fields
        )
        return StructuralStruct(typed_fields)
    except (TypeError, ValueError):
        return raw


def _hydrate_value_type(vt: ValueType, contracts: GraphContracts) -> ValueType:
    if not vt.is_parameterized:
        return vt
    tc = contracts.types.get(vt.family)
    if tc is None or not tc.nttp_params:
        return vt
    param_map = {p.name: p for p in tc.nttp_params}
    hydrated = tuple(
        (k, _hydrate_param_arg(param_map[k], v) if k in param_map else v)
        for k, v in vt.args
    )
    return ValueType(family=vt.family, args=hydrated)


def _decode_wire_type(raw: _WireTypeField, contracts: GraphContracts, *, context: str) -> ValueType:
    vt = value_type_from_wire(raw, context=context)
    return _hydrate_value_type(vt, contracts)


# ===== Declarative Pydantic v2 Wire Models (graph.json v2) =====


class _WireExternalRef(BaseModel):
    model_config = _WIRE_STRICT
    ext: _NonEmptyStr

    def to_ir(self) -> ExternalRef:
        return ExternalRef(self.ext)


class _WireOutputRef(BaseModel):
    model_config = _WIRE_STRICT
    node: int
    port: _NonEmptyStr

    def to_ir(self) -> OutputRef:
        return OutputRef(node_id=self.node, port=self.port)


type _WireEndpoint = _WireExternalRef | _WireOutputRef


class _WireEventBody(BaseModel):
    model_config = _WIRE_STRICT
    trigger: _WireEndpoint
    data: _WireEndpoint


class _WireEventRef(BaseModel):
    model_config = _WIRE_STRICT
    event: _WireEventBody

    def to_ir(self) -> EventRef:
        return EventRef(trigger=self.event.trigger.to_ir(), data=self.event.data.to_ir())


type _WireLink = _WireEventRef | _WireExternalRef | _WireOutputRef


class _WireTensorSpec(BaseModel):
    model_config = _WIRE_STRICT
    ref: _WireLink
    shape: list[int]

    def to_ir(self) -> TensorSpec:
        return TensorSpec(ref=self.ref.to_ir(), shape=tuple(self.shape))


class _WireEventTensorSpec(BaseModel):
    model_config = _WIRE_STRICT
    ref: _WireEventRef
    shape: list[int]

    def to_ir(self) -> EventTensorSpec:
        return EventTensorSpec(ref=self.ref.to_ir(), shape=tuple(self.shape))


class _WireDimIndex(BaseModel):
    model_config = _WIRE_STRICT
    index: int

    def to_ir(self) -> DimSpec:
        return DimIndex(index=self.index)


class _WireDimRange(BaseModel):
    model_config = _WIRE_STRICT
    start: int
    stop: int
    step: int = 1

    def to_ir(self) -> DimSpec:
        return DimRange(start=self.start, stop=self.stop, step=self.step)


type _WireDim = _WireDimIndex | _WireDimRange


class _WireNodeBase(BaseModel):
    model_config = ConfigDict(strict=True, extra="ignore")
    tags: list[_NonEmptyStr] = Field(default_factory=list)
    unique_names: list[_NonEmptyStr] = Field(default_factory=list)


class _WireNodeCall(_WireNodeBase):
    kind: Literal["NodeCall"]
    definition: _NonEmptyStr
    inputs: dict[_NonEmptyStr, _WireLink] = Field(default_factory=dict)
    tensor_inputs: dict[_NonEmptyStr, _WireTensorSpec] = Field(default_factory=dict)
    aggregate_inputs: dict[_NonEmptyStr, list[_WireLink]] = Field(default_factory=dict)
    aggregate_tensor_inputs: dict[_NonEmptyStr, list[_WireTensorSpec]] = Field(default_factory=dict)
    events: dict[_NonEmptyStr, _WireEventRef] = Field(default_factory=dict)
    tensor_events: dict[_NonEmptyStr, _WireEventTensorSpec] = Field(default_factory=dict)
    nttp_args: dict[_NonEmptyStr, Any] = Field(default_factory=dict)
    params: Any = None
    map_variant: _NonEmptyStr | None = None

    @model_validator(mode="before")
    @classmethod
    def _reject_null_params(cls, data: Any) -> Any:
        if isinstance(data, Mapping) and "params" in data and data["params"] is None:
            raise ValueError(
                "params must not be null (omit 'params' when a node has no parameters)"
            )
        return data

    def to_ir(self, ctx: str, contracts: GraphContracts) -> NodeCall:
        params = (
            _freeze_value(self.params, allow_mapping=True, context=f"{ctx}.params")
            if self.params is not None
            else None
        )
        node_contract = contracts.nodes.get(self.definition)
        nttp_param_map = (
            {p.name: p for p in node_contract.nttp_params} if node_contract is not None else {}
        )
        nttp_pairs: list[tuple[str, Hashable]] = []
        for k, v in self.nttp_args.items():
            unbound = unbound_from_wire(v, context=f"{ctx}.nttp_args[{k!r}]")
            hydrated = (
                _hydrate_param_arg(nttp_param_map[k], unbound) if k in nttp_param_map else unbound
            )
            nttp_pairs.append((k, hydrated))
        return NodeCall(
            definition=self.definition,
            inputs=tuple((k, v.to_ir()) for k, v in self.inputs.items()),
            tensor_inputs=tuple((k, v.to_ir()) for k, v in self.tensor_inputs.items()),
            aggregate_inputs=tuple(
                (k, tuple(item.to_ir() for item in vs)) for k, vs in self.aggregate_inputs.items()
            ),
            aggregate_tensor_inputs=tuple(
                (k, tuple(item.to_ir() for item in vs))
                for k, vs in self.aggregate_tensor_inputs.items()
            ),
            events=tuple((k, v.to_ir()) for k, v in self.events.items()),
            tensor_events=tuple((k, v.to_ir()) for k, v in self.tensor_events.items()),
            nttp_args=tuple(nttp_pairs),
            params=params,
            map_variant=self.map_variant,
        )


class _WireStructuralConstant(_WireNodeBase):
    model_config = _WIRE_STRICT
    kind: Literal["StructuralConstant"]
    type: Literal["F32", "F64"]
    value: int | float

    def to_ir(self, ctx: str, contracts: GraphContracts) -> StructuralConstant:
        del contracts
        try:
            return StructuralConstant(self.type, self.value)
        except ValueError as exc:
            raise GraphLoadError(f"{ctx}: {exc}") from exc


class _WireFieldAccess(_WireNodeBase):
    kind: Literal["FieldAccess"]
    source: _WireLink
    field_name: _NonEmptyStr = Field(alias="field")
    field_type: _WireTypeField

    def to_ir(self, ctx: str, contracts: GraphContracts) -> FieldAccess:
        return FieldAccess(
            source=self.source.to_ir(),
            field_name=self.field_name,
            field_type=_decode_wire_type(self.field_type, contracts, context=f"{ctx}.field_type"),
        )


class _WireTensorIndex(_WireNodeBase):
    kind: Literal["TensorIndex"]
    source: _WireTensorSpec
    indices: list[int]
    element_type: _WireTypeField

    def to_ir(self, ctx: str, contracts: GraphContracts) -> TensorIndex:
        return TensorIndex(
            source=self.source.to_ir(),
            indices=tuple(self.indices),
            element_type=_decode_wire_type(
                self.element_type, contracts, context=f"{ctx}.element_type"
            ),
        )


class _WireTensorSlice(_WireNodeBase):
    kind: Literal["TensorSlice"]
    source: _WireTensorSpec
    dims: list[_WireDim]
    output_shape: list[int]
    element_type: _WireTypeField

    def to_ir(self, ctx: str, contracts: GraphContracts) -> TensorSlice:
        return TensorSlice(
            source=self.source.to_ir(),
            dims=tuple(d.to_ir() for d in self.dims),
            output_shape=tuple(self.output_shape),
            element_type=_decode_wire_type(
                self.element_type, contracts, context=f"{ctx}.element_type"
            ),
        )


class _WireTensorGather(_WireNodeBase):
    kind: Literal["TensorGather"]
    sources: list[_WireLink]
    shape: list[int]
    element_type: _WireTypeField

    def to_ir(self, ctx: str, contracts: GraphContracts) -> TensorGather:
        return TensorGather(
            sources=tuple(s.to_ir() for s in self.sources),
            shape=tuple(self.shape),
            element_type=_decode_wire_type(
                self.element_type, contracts, context=f"{ctx}.element_type"
            ),
        )


class _WireTensorReshape(_WireNodeBase):
    kind: Literal["TensorReshape"]
    source: _WireTensorSpec
    shape: list[int]
    element_type: _WireTypeField

    def to_ir(self, ctx: str, contracts: GraphContracts) -> TensorReshape:
        return TensorReshape(
            source=self.source.to_ir(),
            shape=tuple(self.shape),
            element_type=_decode_wire_type(
                self.element_type, contracts, context=f"{ctx}.element_type"
            ),
        )


class _WireTensorTranspose(_WireNodeBase):
    kind: Literal["TensorTranspose"]
    source: _WireTensorSpec
    axes: tuple[int, int]
    output_shape: tuple[int, int]
    element_type: _WireTypeField

    @model_validator(mode="before")
    @classmethod
    def _coerce_pairs(cls, data: Any) -> Any:
        if isinstance(data, Mapping):
            out = dict(data)
            for key in ("axes", "output_shape"):
                if isinstance(out.get(key), list):
                    out[key] = tuple(out[key])
            return out
        return data

    def to_ir(self, ctx: str, contracts: GraphContracts) -> TensorTranspose:
        return TensorTranspose(
            source=self.source.to_ir(),
            axes=self.axes,
            output_shape=self.output_shape,
            element_type=_decode_wire_type(
                self.element_type, contracts, context=f"{ctx}.element_type"
            ),
        )


type _WireNode = Annotated[
    _WireNodeCall
    | _WireStructuralConstant
    | _WireFieldAccess
    | _WireTensorIndex
    | _WireTensorSlice
    | _WireTensorGather
    | _WireTensorReshape
    | _WireTensorTranspose,
    Field(discriminator="kind"),
]


class _WireScalarExternal(BaseModel):
    model_config = _WIRE_STRICT
    name: _NonEmptyStr
    kind: Literal["scalar"]
    type: _WireTypeField

    def to_ir(self, contracts: GraphContracts) -> ExternalDecl:
        return ExternalDecl(
            name=self.name,
            type_name=_decode_wire_type(self.type, contracts, context=f"external {self.name!r}"),
            shape=None,
        )


class _WireTensorExternal(BaseModel):
    model_config = _WIRE_STRICT
    name: _NonEmptyStr
    kind: Literal["tensor"]
    type: _WireTypeField
    shape: list[int]

    def to_ir(self, contracts: GraphContracts) -> ExternalDecl:
        return ExternalDecl(
            name=self.name,
            type_name=_decode_wire_type(self.type, contracts, context=f"external {self.name!r}"),
            shape=tuple(self.shape),
        )


type _WireExternal = Annotated[
    _WireScalarExternal | _WireTensorExternal, Field(discriminator="kind")
]


class _WireOutput(BaseModel):
    model_config = ConfigDict(strict=True, extra="ignore")
    name: _NonEmptyStr
    ref: _WireLink
    type: _WireTypeField
    shape: list[int] | None = None

    def to_ir(self, contracts: GraphContracts) -> OutputDecl:
        return OutputDecl(
            name=self.name,
            ref=self.ref.to_ir(),
            type_name=_decode_wire_type(self.type, contracts, context=f"output {self.name!r}"),
            shape=tuple(self.shape) if self.shape is not None else None,
        )


class _WireTriggerGroup(BaseModel):
    model_config = ConfigDict(strict=True, extra="ignore")
    name: _NonEmptyStr
    externals: list[_NonEmptyStr]


class _WireGraph(BaseModel):
    model_config = ConfigDict(strict=True, extra="ignore")
    schema_version: Literal[2]
    externals: list[_WireExternal]
    nodes: list[_WireNode]
    outputs: list[_WireOutput]
    trigger_groups: list[_WireTriggerGroup] = Field(default_factory=list)
    contracts: dict[str, Any] | None = None


# ===== Public Deserialization Entrypoints =====


def load_graph_dict(data: Mapping[str, Any]) -> GraphSnapshot:
    """Deserialize a ``graph.json`` v2 dictionary into an immutable ``GraphSnapshot``."""
    # 1. Validate the entire wire schema strictly via Pydantic v2.
    if not isinstance(data, Mapping):
        raise GraphLoadError(f"graph payload must be an object, got {type(data).__name__}")
    try:
        wire = _WireGraph.model_validate(data)
    except ValidationError as exc:
        raise GraphLoadError(f"invalid graph.json v2 payload: {exc}") from exc

    # 2. Parse optional originating contracts and convert wire models into immutable IR.
    try:
        contracts = (
            GraphContracts.from_wire(wire.contracts)
            if wire.contracts is not None
            else GraphContracts()
        )
        externals = tuple(ext.to_ir(contracts) for ext in wire.externals)
        nodes: dict[int, GraphNode] = {}
        tags: dict[int, frozenset[str]] = {}
        unique_names: dict[int, tuple[str, ...]] = {}
        for idx, raw_node in enumerate(wire.nodes):
            nodes[idx] = raw_node.to_ir(f"nodes[{idx}]", contracts)
            tags[idx] = frozenset(raw_node.tags)
            unique_names[idx] = tuple(sorted(raw_node.unique_names))

        outputs: list[OutputDecl] = []
        seen_outputs: set[str] = set()
        for out in wire.outputs:
            if out.name in seen_outputs:
                raise GraphLoadError(f"duplicate output {out.name!r}")
            seen_outputs.add(out.name)
            outputs.append(out.to_ir(contracts))

        trigger_groups: list[tuple[str, tuple[str, ...]]] = []
        seen_groups: set[str] = set()
        for group in wire.trigger_groups:
            if group.name in seen_groups:
                raise GraphLoadError(f"duplicate trigger group {group.name!r}")
            seen_groups.add(group.name)
            trigger_groups.append((group.name, tuple(group.externals)))
    except GraphLoadError:
        raise
    except (ValueError, TypeError, IndexError) as exc:
        raise GraphLoadError(str(exc)) from exc

    return GraphSnapshot(
        externals=externals,
        nodes=nodes,
        tags=tags,
        unique_names=unique_names,
        outputs=tuple(outputs),
        trigger_groups=tuple(trigger_groups),
        contracts=contracts,
    )


def load_graph_json(text: str) -> GraphSnapshot:
    """Parse strict RFC-8259 ``graph.json`` v2 text into an immutable ``GraphSnapshot``."""
    data = loads_strict_json(text, context="graph.json", error_cls=GraphLoadError)
    return load_graph_dict(data)
