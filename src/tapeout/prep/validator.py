"""Concrete graph validator, structural contract checker, and chained FieldAccess resolver."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from tapeout.ir.nodes import (
    DecodedParamStruct,
    DimIndex,
    DimRange,
    EventTensorSpec,
    FieldAccess,
    NodeCall,
    StructuralConstant,
    TensorGather,
    TensorIndex,
    TensorReshape,
    TensorSlice,
    TensorSpec,
    TensorTranspose,
)
from tapeout.ir.refs import Endpoint, EventRef, ExternalRef, Link, OutputRef, data_of
from tapeout.prep._ir_walk import (
    NodeCallPortMaps,
    iter_link_endpoints,
    iter_node_links,
    node_call_port_maps,
)
from tapeout.prep.errors import GraphValidationError
from tapeout.prep.registry import NodeDef, NodeRegistry, PortSpec
from tapeout.prep.snapshot import GraphSnapshot
from tapeout.registry import (
    ContractMismatchError,
    ResolvedFamilyCall,
    StructuralScalar,
    StructuralValue,
    ValueType,
    coerce_value_type_input,
    resolve_node_family,
    validate_value_type,
    verify_family_contracts,
)

PTRDIFF_MAX = (1 << 63) - 1
MAX_TENSOR_ELEMENTS = 1 << 62

_RESERVED_TRIGGER_GROUP_NAMES: frozenset[str] = frozenset({"all"})
_RESERVED_TRIGGER_GROUP_PREFIX = "__timer__"

# Known exact byte sizes for C++ primitive value types (resolved strictly by cpp_type on
# non-struct TypeDefs). Opaque user types with unknown C++ sizeof(T) map to None.
# For struct types, the sum of field byte sizes is strictly a lower bound (padded C++
# structs such as {double, float} occupy 16 bytes rather than 12), so the backend C++
# sizeof(T) overflow check is still required for both opaque types and padded structs.
_KNOWN_CPP_PRIMITIVE_BYTE_SIZES: dict[str, int] = {
    "double": 8,
    "int64_t": 8,
    "uint64_t": 8,
    "std::int64_t": 8,
    "std::uint64_t": 8,
    "float": 4,
    "int32_t": 4,
    "uint32_t": 4,
    "std::int32_t": 4,
    "std::uint32_t": 4,
    "bool": 1,
    "tapeout::Unit": 1,
    "to::Unit": 1,
    "uint8_t": 1,
    "int8_t": 1,
    "std::uint8_t": 1,
    "std::int8_t": 1,
}


@dataclass(frozen=True, slots=True, init=False)
class FieldResolution:
    """Flattened root endpoint and field access chain for a ``FieldAccess`` node."""

    base: Endpoint
    field_path: tuple[str, ...]
    resolved_type: ValueType

    def __init__(
        self,
        base: Endpoint,
        field_path: tuple[str, ...],
        resolved_type: ValueType | str,
    ) -> None:
        object.__setattr__(self, "base", base)
        object.__setattr__(self, "field_path", field_path)
        object.__setattr__(
            self,
            "resolved_type",
            coerce_value_type_input(resolved_type, context="FieldResolution.resolved_type"),
        )


@dataclass(frozen=True, slots=True, init=False)
class ValueTypeInfo:
    """Resolved value type of a graph endpoint (``shape is None`` means scalar)."""

    value_type: ValueType
    shape: tuple[int, ...] | None

    def __init__(self, value_type: ValueType | str, shape: tuple[int, ...] | None) -> None:
        object.__setattr__(
            self,
            "value_type",
            coerce_value_type_input(value_type, context="ValueTypeInfo.value_type"),
        )
        object.__setattr__(self, "shape", shape)

    @property
    def is_tensor(self) -> bool:
        return self.shape is not None


@dataclass(frozen=True, slots=True)
class ValidatedGraph:
    """Result of full validation over a ``GraphSnapshot`` and ``NodeRegistry``."""

    snapshot: GraphSnapshot
    registry: NodeRegistry
    field_resolutions: Mapping[int, FieldResolution]
    node_output_types: Mapping[tuple[int, str], ValueTypeInfo]
    resolved_nttp_args: Mapping[int, Mapping[str, StructuralValue]] = field(default_factory=dict)
    resolved_port_types: Mapping[tuple[int, str], ValueType] = field(default_factory=dict)
    external_types: Mapping[str, ValueType] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "field_resolutions", MappingProxyType(dict(self.field_resolutions))
        )
        object.__setattr__(
            self, "node_output_types", MappingProxyType(dict(self.node_output_types))
        )
        object.__setattr__(
            self,
            "resolved_nttp_args",
            MappingProxyType(
                {nid: MappingProxyType(dict(args)) for nid, args in self.resolved_nttp_args.items()}
            ),
        )
        object.__setattr__(
            self, "resolved_port_types", MappingProxyType(dict(self.resolved_port_types))
        )
        object.__setattr__(self, "external_types", MappingProxyType(dict(self.external_types)))


def _compute_known_min_byte_sizes(registry: NodeRegistry) -> dict[str, int | None]:
    """Compute a lower-bound element byte size once per type via iterative post-order DFS.

    Runs in O(V + E) time without Python recursion, resolving non-struct primitive sizes
    strictly from ``type_def.cpp_type`` and always summing field lower bounds for structs.
    """
    memo: dict[str, int | None] = {}
    visiting: set[str] = set()

    for start_name in registry.types:
        if start_name in memo:
            continue
        stack: list[tuple[str, int]] = [(start_name, 0)]
        visiting.add(start_name)
        while stack:
            cur_name, idx = stack[-1]
            type_def = registry.types.get(cur_name)
            if type_def is None:
                memo[cur_name] = None
            elif type_def.kind != "struct":
                memo[cur_name] = _KNOWN_CPP_PRIMITIVE_BYTE_SIZES.get(type_def.cpp_type)
            elif idx < len(type_def.fields):
                stack[-1] = (cur_name, idx + 1)
                field_type = type_def.fields[idx].type
                if field_type not in memo and field_type not in visiting:
                    visiting.add(field_type)
                    stack.append((field_type, 0))
                continue
            else:
                sizes = [memo.get(f.type) for f in type_def.fields]
                memo[cur_name] = None if any(s is None for s in sizes) else sum(
                    s for s in sizes if s is not None
                )
            visiting.discard(cur_name)
            stack.pop()

    return memo


class _GraphValidator:
    """Flat stateful validator executing contract, structural, typing, and wiring checks."""

    def __init__(
        self,
        snapshot: GraphSnapshot,
        registry: NodeRegistry,
        *,
        require_contracts: bool = False,
    ) -> None:
        self.snapshot = snapshot
        self.registry = registry
        self.require_contracts = require_contracts
        self.types_by_name = registry.spec.type_map()
        self.known_min_byte_sizes = _compute_known_min_byte_sizes(registry)
        self.external_types: dict[str, ValueType] = {}
        self.node_output_types: dict[tuple[int, str], ValueTypeInfo] = {}
        self.node_event_outputs: set[tuple[int, str]] = set()
        self.field_resolutions: dict[int, FieldResolution] = {}
        self.resolved_nttp_args: dict[int, Mapping[str, StructuralValue]] = {}
        self.resolved_port_types: dict[tuple[int, str], ValueType] = {}

    def run(self) -> ValidatedGraph:
        # Boundary 1: verify originating contracts against the independent C++ registry BEFORE
        # interpreting any template arguments or resolving any ports.
        self._verify_contracts()
        self._validate_externals()
        self._validate_metadata_and_trigger_groups()
        topo_order = self._validate_refs_and_toposort()

        for nid in topo_order:
            node = self.snapshot.nodes[nid]
            if isinstance(node, NodeCall):
                self._validate_node_call(nid, node)
            elif isinstance(node, StructuralConstant):
                registered = self.registry.types.get(node.type)
                if registered is None or registered.cpp_type != node.cpp_type:
                    raise GraphValidationError(
                        f"invalid structural constant type {node.type!r}", node_id=nid
                    )
                self.node_output_types[(nid, "output")] = ValueTypeInfo(
                    ValueType.plain(node.type), None
                )
            elif isinstance(node, FieldAccess):
                self._validate_field_access(nid, node)
            elif isinstance(node, TensorIndex):
                self._validate_tensor_index(nid, node)
            elif isinstance(node, TensorSlice):
                self._validate_tensor_slice(nid, node)
            elif isinstance(node, TensorGather):
                self._validate_tensor_gather(nid, node)
            elif isinstance(node, TensorReshape):
                self._validate_tensor_reshape(nid, node)
            elif isinstance(node, TensorTranspose):
                self._validate_tensor_transpose(nid, node)

        self._validate_outputs()
        return ValidatedGraph(
            snapshot=self.snapshot,
            registry=self.registry,
            field_resolutions=self.field_resolutions,
            node_output_types=self.node_output_types,
            resolved_nttp_args=self.resolved_nttp_args,
            resolved_port_types=self.resolved_port_types,
            external_types=self.external_types,
        )

    # ------------------------------------------------------------------
    # Boundary 1: Structural contract verification
    # ------------------------------------------------------------------

    def _verify_contracts(self) -> None:
        if self.snapshot.contracts.is_empty and not self.require_contracts:
            return
        used_types: set[str] = set()
        used_nodes: set[str] = set()
        for ext in self.snapshot.externals:
            used_types.add(ext.value_type.family)
        for out_decl in self.snapshot.outputs:
            used_types.add(out_decl.value_type.family)
        for node in self.snapshot.nodes.values():
            if isinstance(node, NodeCall):
                used_nodes.add(node.definition)
                if (nc := self.snapshot.contracts.nodes.get(node.definition)) is not None:
                    for m in nc.methods:
                        for p in m.ports:
                            if p.kind != "param":
                                used_types.add(p.type)
                if (nd := self.registry.nodes.get(node.definition)) is not None:
                    for m_spec in nd.methods:
                        for p_spec in m_spec.ports:
                            if not p_spec.is_param:
                                used_types.add(p_spec.type)
            elif isinstance(node, FieldAccess):
                used_types.add(node.field_type.family)
            elif isinstance(
                node, (TensorIndex, TensorSlice, TensorGather, TensorReshape, TensorTranspose)
            ):
                used_types.add(node.element_type.family)

        # Transitive closure over struct field types.
        worklist = list(used_types)
        while worklist:
            tname = worklist.pop()
            if (tc := self.snapshot.contracts.types.get(tname)) is not None:
                for f in tc.fields:
                    if f.type not in used_types:
                        used_types.add(f.type)
                        worklist.append(f.type)
            if (td := self.registry.types.get(tname)) is not None:
                for f in td.fields:
                    if f.type not in used_types:
                        used_types.add(f.type)
                        worklist.append(f.type)

        try:
            verify_family_contracts(
                self.snapshot.contracts,
                self.registry.spec,
                used_types=used_types,
                used_nodes=used_nodes,
                require_all=self.require_contracts,
            )
        except ContractMismatchError as exc:
            raise GraphValidationError(str(exc)) from exc

    # ------------------------------------------------------------------
    # Shape & storage helpers
    # ------------------------------------------------------------------

    def _check_elem_and_byte_bounds(
        self,
        elem_count: int,
        *,
        shape_desc: object,
        value_type: ValueType,
        context: str,
        node_id: int | None = None,
        port: str | None = None,
    ) -> None:
        if elem_count > MAX_TENSOR_ELEMENTS:
            raise GraphValidationError(
                f"{context} tensor shape {shape_desc!r} exceeds maximum element count "
                f"({elem_count} > {MAX_TENSOR_ELEMENTS})",
                node_id=node_id,
                port=port,
            )
        byte_size = self.known_min_byte_sizes.get(value_type.family)
        if byte_size is not None and elem_count * byte_size > PTRDIFF_MAX:
            raise GraphValidationError(
                f"{context} tensor shape {shape_desc!r} of type {value_type.format_display()!r} "
                f"({elem_count} elements * {byte_size} bytes = {elem_count * byte_size} bytes) "
                f"exceeds PTRDIFF_MAX ({PTRDIFF_MAX})",
                node_id=node_id,
                port=port,
            )

    def _validate_tensor_shape(
        self,
        shape: tuple[int, ...],
        *,
        value_type: ValueType,
        context: str,
        node_id: int | None = None,
        port: str | None = None,
    ) -> int:
        if len(shape) not in (1, 2):
            raise GraphValidationError(
                f"{context} tensor shape must have rank 1 or 2, got {shape!r}",
                node_id=node_id,
                port=port,
            )
        for d in shape:
            if isinstance(d, bool) or not isinstance(d, int) or d < 1:
                raise GraphValidationError(
                    f"{context} tensor dimensions must be ints >= 1, got {shape!r}",
                    node_id=node_id,
                    port=port,
                )
        elem_count = math.prod(shape)
        self._check_elem_and_byte_bounds(
            elem_count,
            shape_desc=shape,
            value_type=value_type,
            context=context,
            node_id=node_id,
            port=port,
        )
        return elem_count

    def _validate_tensor_port_decl(
        self,
        port_spec: PortSpec,
        *,
        resolved_shape: tuple[int, ...] | None,
        value_type: ValueType,
        context: str,
        node_id: int,
        port: str,
    ) -> tuple[int, ...]:
        """Validate a tensor write port declaration and return its concrete static shape."""
        if port_spec.ndim is not None and (
            isinstance(port_spec.ndim, bool)
            or not isinstance(port_spec.ndim, int)
            or port_spec.ndim not in (1, 2)
        ):
            raise GraphValidationError(
                f"{context} tensor port ndim must be 1 or 2, got {port_spec.ndim!r}",
                node_id=node_id,
                port=port,
            )
        if resolved_shape is None:
            raise GraphValidationError(
                f"active tensor {context} is missing a complete concrete static shape "
                f"(got dims={port_spec.dims!r})",
                node_id=node_id,
                port=port,
            )
        if port_spec.ndim is not None and len(resolved_shape) != port_spec.ndim:
            raise GraphValidationError(
                f"{context} tensor port declares ndim={port_spec.ndim} but resolved shape has "
                f"rank {len(resolved_shape)}",
                node_id=node_id,
                port=port,
            )
        self._validate_tensor_shape(
            resolved_shape,
            value_type=value_type,
            context=context,
            node_id=node_id,
            port=port,
        )
        return resolved_shape

    def _check_port_shape_constraints(
        self,
        shape: tuple[int, ...],
        port_spec: PortSpec,
        *,
        resolved_shape: tuple[int, ...] | None,
        resolved_nttp: Mapping[str, StructuralValue] = MappingProxyType({}),
        context: str,
        node_id: int,
        port: str,
    ) -> None:
        if port_spec.ndim is not None and len(shape) != port_spec.ndim:
            raise GraphValidationError(
                f"{context} expects tensor rank {port_spec.ndim}, got shape {shape!r}",
                node_id=node_id,
                port=port,
            )
        if port_spec.dims is not None:
            if len(shape) != len(port_spec.dims):
                raise GraphValidationError(
                    f"{context} expects tensor rank {len(port_spec.dims)} "
                    f"(dims={port_spec.dims!r}), got shape {shape!r}",
                    node_id=node_id,
                    port=port,
                )
            for axis, (actual, expected) in enumerate(zip(shape, port_spec.dims, strict=True)):
                if isinstance(expected, int) and actual != expected:
                    raise GraphValidationError(
                        f"{context} expects dim[{axis}] == {expected} "
                        f"(dims={port_spec.dims!r}), got shape {shape!r}",
                        node_id=node_id,
                        port=port,
                    )
                if isinstance(expected, str):
                    bound_sv = resolved_nttp.get(expected)
                    if (
                        isinstance(bound_sv, StructuralScalar)
                        and isinstance(bound_sv.value, int)
                        and not isinstance(bound_sv.value, bool)
                        and actual != bound_sv.value
                    ):
                        raise GraphValidationError(
                            f"{context} expects dim[{axis}] == {bound_sv.value} "
                            f"(from {expected!r} in dims={port_spec.dims!r}), got shape {shape!r}",
                            node_id=node_id,
                            port=port,
                        )
        if resolved_shape is not None and shape != resolved_shape:
            raise GraphValidationError(
                f"{context} expects resolved shape {resolved_shape!r}, got shape {shape!r}",
                node_id=node_id,
                port=port,
            )

    # ------------------------------------------------------------------
    # Link resolution & shared link checks
    # ------------------------------------------------------------------

    def _resolve_endpoint(
        self,
        ep: Endpoint,
        *,
        node_id: int | None,
        port: str | None,
    ) -> ValueTypeInfo:
        if isinstance(ep, ExternalRef):
            ext = self.snapshot.externals_by_name[ep.name]
            return ValueTypeInfo(value_type=self.external_types[ep.name], shape=ext.shape)
        info = self.node_output_types.get((ep.node_id, ep.port))
        if info is None:
            raise GraphValidationError(
                f"references unknown output port {ep.port!r} on node {ep.node_id}",
                node_id=node_id,
                port=port,
            )
        return info

    def _resolve_link(
        self,
        link: Link,
        *,
        node_id: int | None,
        port: str | None,
    ) -> ValueTypeInfo:
        if isinstance(link, EventRef):
            if (
                isinstance(link.trigger, OutputRef)
                and (link.trigger.node_id, link.trigger.port) not in self.node_event_outputs
            ):
                raise GraphValidationError(
                    f"EventRef trigger ({link.trigger.node_id}, {link.trigger.port!r}) "
                    f"is not an event write port",
                    node_id=node_id,
                    port=port,
                )
            return self._resolve_endpoint(link.data, node_id=node_id, port=port)
        return self._resolve_endpoint(link, node_id=node_id, port=port)

    def _check_scalar_link(
        self,
        link: Link,
        expected_type: ValueType,
        *,
        label: str,
        node_id: int | None,
        port: str | None,
    ) -> ValueTypeInfo:
        info = self._resolve_link(link, node_id=node_id, port=port)
        if info.shape is not None:
            raise GraphValidationError(
                f"{label} cannot read tensor of shape {info.shape!r}",
                node_id=node_id,
                port=port,
            )
        if info.value_type != expected_type:
            raise GraphValidationError(
                f"{label} expects type {expected_type.format_display()!r}, "
                f"got {info.value_type.format_display()!r}",
                node_id=node_id,
                port=port,
            )
        return info

    def _check_tensor_source_shape(
        self,
        src_info: ValueTypeInfo,
        expected_shape: tuple[int, ...],
        *,
        context: str,
        node_id: int | None,
        port: str | None,
    ) -> None:
        if src_info.shape is None:
            raise GraphValidationError(
                f"{context} requires a tensor source, got scalar of type "
                f"{src_info.value_type.format_display()!r}",
                node_id=node_id,
                port=port,
            )
        if src_info.shape != expected_shape:
            raise GraphValidationError(
                f"{context} wired shape {expected_shape!r} does not match source shape "
                f"{src_info.shape!r}",
                node_id=node_id,
                port=port,
            )

    def _check_tensor_port_spec(
        self,
        pname: str,
        port_spec: PortSpec,
        link: Link,
        wired_shape: tuple[int, ...],
        *,
        expected_type: ValueType,
        resolved_shape: tuple[int, ...] | None,
        resolved_nttp: Mapping[str, StructuralValue] = MappingProxyType({}),
        label: str,
        node_id: int,
    ) -> None:
        self._validate_tensor_shape(
            wired_shape,
            value_type=expected_type,
            context=label,
            node_id=node_id,
            port=pname,
        )
        src_info = self._resolve_link(link, node_id=node_id, port=pname)
        self._check_tensor_source_shape(
            src_info, wired_shape, context=label, node_id=node_id, port=pname
        )
        if src_info.value_type != expected_type:
            raise GraphValidationError(
                f"{label} expects element type {expected_type.format_display()!r}, "
                f"got {src_info.value_type.format_display()!r}",
                node_id=node_id,
                port=pname,
            )
        self._check_port_shape_constraints(
            wired_shape,
            port_spec,
            resolved_shape=resolved_shape,
            resolved_nttp=resolved_nttp,
            context=label,
            node_id=node_id,
            port=pname,
        )

    def _validate_concrete_type(
        self, value_type: ValueType, *, context: str, node_id: int | None = None
    ) -> ValueType:
        try:
            return validate_value_type(value_type, self.types_by_name, context=context)
        except (TypeError, ValueError) as exc:
            raise GraphValidationError(f"{context}: {exc}", node_id=node_id) from exc

    def _validate_unary_tensor_source(
        self,
        source: TensorSpec,
        element_type: ValueType,
        *,
        label: str,
        node_id: int,
    ) -> tuple[int, ValueType]:
        bound_elem = self._validate_concrete_type(element_type, context=label, node_id=node_id)
        elem_count = self._validate_tensor_shape(
            source.shape,
            value_type=bound_elem,
            context=f"{label} source",
            node_id=node_id,
        )
        src_info = self._resolve_link(source.ref, node_id=node_id, port=None)
        self._check_tensor_source_shape(
            src_info, source.shape, context=label, node_id=node_id, port=None
        )
        if src_info.value_type != bound_elem:
            raise GraphValidationError(
                f"{label} element_type {bound_elem.format_display()!r} does not match source type "
                f"{src_info.value_type.format_display()!r}",
                node_id=node_id,
            )
        return elem_count, bound_elem

    # ------------------------------------------------------------------
    # Graph-level checks
    # ------------------------------------------------------------------

    def _validate_externals(self) -> None:
        for ext in self.snapshot.externals:
            bound_vt = self._validate_concrete_type(
                ext.value_type, context=f"external {ext.name!r}"
            )
            self.external_types[ext.name] = bound_vt
            if ext.shape is not None:
                self._validate_tensor_shape(
                    ext.shape,
                    value_type=bound_vt,
                    context=f"external {ext.name!r}",
                )

    def _validate_metadata_and_trigger_groups(self) -> None:
        node_ids = self.snapshot.nodes.keys()
        if self.snapshot.tags.keys() != node_ids:
            raise GraphValidationError(
                f"snapshot tags keys ({len(self.snapshot.tags)}) do not match "
                f"node IDs ({len(node_ids)})"
            )
        if overlap := self.snapshot.dead_params & node_ids:
            raise GraphValidationError(
                f"snapshot dead_params overlaps live nodes: {sorted(overlap)}"
            )
        allowed_named = node_ids | self.snapshot.dead_params
        if extra_named := self.snapshot.unique_names.keys() - allowed_named:
            raise GraphValidationError(
                f"snapshot unique_names references unknown node IDs: {sorted(extra_named)}"
            )

        seen_unique_names: dict[str, int] = {}
        for node_id, names in self.snapshot.unique_names.items():
            for uname in names:
                if not uname:
                    raise GraphValidationError("unique_name must be non-empty", node_id=node_id)
                prev = seen_unique_names.get(uname)
                if prev is not None:
                    raise GraphValidationError(
                        f"duplicate unique_name {uname!r} (already assigned to node {prev})",
                        node_id=node_id,
                    )
                seen_unique_names[uname] = node_id

        seen_groups: set[str] = set()
        for group_name, ext_names in self.snapshot.trigger_groups:
            if not group_name:
                raise GraphValidationError("trigger group name must be non-empty")
            if group_name in _RESERVED_TRIGGER_GROUP_NAMES:
                raise GraphValidationError(f"trigger group name {group_name!r} is reserved")
            if group_name.startswith(_RESERVED_TRIGGER_GROUP_PREFIX):
                raise GraphValidationError(
                    f"trigger group name {group_name!r} uses reserved prefix "
                    f"{_RESERVED_TRIGGER_GROUP_PREFIX!r}"
                )
            if group_name in seen_groups:
                raise GraphValidationError(f"duplicate trigger group {group_name!r}")
            seen_groups.add(group_name)
            if not ext_names:
                raise GraphValidationError(
                    f"trigger group {group_name!r} must contain at least one external"
                )
            seen_exts: set[str] = set()
            for ext_name in ext_names:
                if ext_name in seen_exts:
                    raise GraphValidationError(
                        f"trigger group {group_name!r} lists duplicate external {ext_name!r}"
                    )
                seen_exts.add(ext_name)
                if ext_name not in self.snapshot.externals_by_name:
                    raise GraphValidationError(
                        f"trigger group {group_name!r} references unknown external {ext_name!r}"
                    )

    def _validate_refs_and_toposort(self) -> list[int]:
        nodes = self.snapshot.nodes
        externals = self.snapshot.externals_by_name

        def check_ep(ep: Endpoint, *, node_id: int | None) -> None:
            if isinstance(ep, OutputRef):
                if isinstance(ep.node_id, bool) or ep.node_id not in nodes:
                    raise GraphValidationError(
                        f"OutputRef references unknown node_id {ep.node_id} "
                        f"(graph has {len(nodes)} nodes)",
                        node_id=node_id,
                    )
                if not ep.port:
                    raise GraphValidationError("OutputRef port must be non-empty", node_id=node_id)
            elif ep.name not in externals:
                raise GraphValidationError(
                    f"ExternalRef references undeclared external {ep.name!r}",
                    node_id=node_id,
                )

        deps_per_node: dict[int, list[int]] = {}
        for nid, node in nodes.items():
            deps: list[int] = []
            seen: set[int] = set()
            for link in iter_node_links(node):
                for ep in iter_link_endpoints(link):
                    check_ep(ep, node_id=nid)
                    if isinstance(ep, OutputRef) and ep.node_id not in seen:
                        seen.add(ep.node_id)
                        deps.append(ep.node_id)
            deps_per_node[nid] = deps

        for out_decl in self.snapshot.outputs:
            for ep in iter_link_endpoints(out_decl.ref):
                check_ep(ep, node_id=None)

        # Iterative 3-color DFS (0=unvisited, 1=visiting, 2=done).
        color: dict[int, int] = {nid: 0 for nid in nodes}
        topo_order: list[int] = []
        for start in nodes:
            if color[start] != 0:
                continue
            color[start] = 1
            stack: list[tuple[int, int]] = [(start, 0)]
            while stack:
                cur, idx = stack[-1]
                cur_deps = deps_per_node[cur]
                if idx >= len(cur_deps):
                    color[cur] = 2
                    topo_order.append(cur)
                    stack.pop()
                    continue
                stack[-1] = (cur, idx + 1)
                dep = cur_deps[idx]
                if dep == cur:
                    raise GraphValidationError(f"self-loop detected on node {cur}", node_id=cur)
                if color[dep] == 1:
                    raise GraphValidationError(
                        f"cycle detected involving node {cur} -> node {dep}", node_id=cur
                    )
                if color[dep] == 0:
                    color[dep] = 1
                    stack.append((dep, 0))
        return topo_order

    # ------------------------------------------------------------------
    # Per-node validation
    # ------------------------------------------------------------------

    def _check_node_call_buckets(
        self,
        nid: int,
        node: NodeCall,
        expected_reads: Mapping[str, PortSpec],
        ports: NodeCallPortMaps,
    ) -> None:
        """Verify wired port kinds match declarations and every declared read port is supplied."""
        all_wired: set[str] = set()
        for bucket_name, expected_kind, bucket_map in ports.bucket_specs():
            for pname in bucket_map:
                pspec = expected_reads.get(pname)
                if pspec is None:
                    raise GraphValidationError(
                        f"unexpected port {pname!r} wired in {bucket_name} on {node.definition!r}",
                        node_id=nid,
                        port=pname,
                    )
                if pspec.kind != expected_kind:
                    raise GraphValidationError(
                        f"port {pname!r} on {node.definition!r} has kind {pspec.kind!r}, "
                        f"cannot wire in {bucket_name}",
                        node_id=nid,
                        port=pname,
                    )
                all_wired.add(pname)

        for pname, pspec in expected_reads.items():
            if pname not in all_wired:
                raise GraphValidationError(
                    f"missing required read port {pname!r} (kind={pspec.kind!r}) on "
                    f"{node.definition!r}",
                    node_id=nid,
                    port=pname,
                )

    def _check_node_call_input_links(
        self,
        nid: int,
        node: NodeCall,
        expected_reads: Mapping[str, PortSpec],
        ports: NodeCallPortMaps,
        resolved: ResolvedFamilyCall,
    ) -> None:
        """Type- and shape-check every scalar, event, tensor, and aggregate input link."""
        for pname, link in ports.inputs.items():
            self._check_scalar_link(
                link,
                resolved.port_types[pname],
                label=f"scalar port {pname!r} on {node.definition!r}",
                node_id=nid,
                port=pname,
            )

        for pname, ev in ports.events.items():
            if not isinstance(ev, EventRef):
                raise GraphValidationError(
                    f"event port {pname!r} on {node.definition!r} requires an EventRef, "
                    f"got {type(ev).__name__}",
                    node_id=nid,
                    port=pname,
                )
            self._check_scalar_link(
                ev,
                resolved.port_types[pname],
                label=f"scalar event port {pname!r} on {node.definition!r}",
                node_id=nid,
                port=pname,
            )

        for pname, tspec in ports.tensor_inputs.items():
            self._check_tensor_port_spec(
                pname,
                expected_reads[pname],
                tspec.ref,
                tspec.shape,
                expected_type=resolved.port_types[pname],
                resolved_shape=resolved.port_shapes[pname],
                resolved_nttp=resolved.nttp_args,
                label=f"tensor port {pname!r} on {node.definition!r}",
                node_id=nid,
            )

        for pname, tev_spec in ports.tensor_events.items():
            if not isinstance(tev_spec, EventTensorSpec) or not isinstance(tev_spec.ref, EventRef):
                raise GraphValidationError(
                    f"tensor event port {pname!r} on {node.definition!r} requires an "
                    f"EventTensorSpec wrapping an EventRef",
                    node_id=nid,
                    port=pname,
                )
            self._check_tensor_port_spec(
                pname,
                expected_reads[pname],
                tev_spec.ref,
                tev_spec.shape,
                expected_type=resolved.port_types[pname],
                resolved_shape=resolved.port_shapes[pname],
                resolved_nttp=resolved.nttp_args,
                label=f"tensor event port {pname!r} on {node.definition!r}",
                node_id=nid,
            )

        for pname, links in ports.aggregate_inputs.items():
            if not links:
                raise GraphValidationError(
                    f"aggregate port {pname!r} on {node.definition!r} must be non-empty",
                    node_id=nid,
                    port=pname,
                )
            for idx, link in enumerate(links):
                self._check_scalar_link(
                    link,
                    resolved.port_types[pname],
                    label=f"aggregate port {pname!r}[{idx}] on {node.definition!r}",
                    node_id=nid,
                    port=pname,
                )

        for pname, tspecs in ports.aggregate_tensor_inputs.items():
            if not tspecs:
                raise GraphValidationError(
                    f"aggregate_tensor port {pname!r} on {node.definition!r} must be non-empty",
                    node_id=nid,
                    port=pname,
                )
            for idx, tspec in enumerate(tspecs):
                self._check_tensor_port_spec(
                    pname,
                    expected_reads[pname],
                    tspec.ref,
                    tspec.shape,
                    expected_type=resolved.port_types[pname],
                    resolved_shape=resolved.port_shapes[pname],
                    resolved_nttp=resolved.nttp_args,
                    label=f"aggregate_tensor port {pname!r}[{idx}] on {node.definition!r}",
                    node_id=nid,
                )

    def _register_node_call_outputs(
        self,
        nid: int,
        node: NodeCall,
        node_def: NodeDef,
        resolved: ResolvedFamilyCall,
    ) -> None:
        """Validate concrete write shapes and record readable outputs and runtime event ports."""
        for pname, vt in resolved.port_types.items():
            self.resolved_port_types[(nid, pname)] = vt

        write_shapes: dict[str, tuple[int, ...] | None] = {}
        for method in node_def.methods:
            for pspec in method.ports:
                if pspec.access != "write" or pspec.name in write_shapes:
                    continue
                if pspec.is_tensor:
                    write_shapes[pspec.name] = self._validate_tensor_port_decl(
                        pspec,
                        resolved_shape=resolved.port_shapes[pspec.name],
                        value_type=resolved.port_types[pspec.name],
                        context=f"write port {pspec.name!r} on {node.definition!r}",
                        node_id=nid,
                        port=pspec.name,
                    )
                else:
                    write_shapes[pspec.name] = None

        for method in node_def.methods:
            if method.kind == "cleanup":
                continue
            for pspec in method.ports:
                if pspec.access == "write":
                    self.node_output_types[(nid, pspec.name)] = ValueTypeInfo(
                        value_type=resolved.port_types[pspec.name],
                        shape=write_shapes[pspec.name],
                    )

        for method in node_def.methods:
            if method.kind not in ("compute", "event"):
                continue
            for pspec in method.ports:
                if pspec.access == "write" and pspec.is_event:
                    self.node_event_outputs.add((nid, pspec.name))

    def _resolve_node_call_family(
        self,
        nid: int,
        node: NodeCall,
        node_def: NodeDef,
        ports: NodeCallPortMaps,
    ) -> ResolvedFamilyCall:
        """Resolve explicit + inferred NTTP arguments and concrete port ``ValueType``s/shapes."""
        provided: dict[str, Any] = {}
        for key, value in node.nttp_args:
            if key in provided:
                raise GraphValidationError(
                    f"duplicate NTTP argument {key!r} on {node.definition!r}",
                    node_id=nid,
                    port=key,
                )
            provided[key] = dict(value.fields) if isinstance(value, DecodedParamStruct) else value

        input_types: dict[str, ValueType] = {}
        input_shapes: dict[str, tuple[int, ...] | None] = {}
        agg_types: dict[str, list[ValueType]] = {}
        agg_shapes: dict[str, list[tuple[int, ...]]] = {}

        for pname, link in ports.inputs.items():
            info = self._resolve_link(link, node_id=nid, port=pname)
            if info.shape is None:
                input_types[pname] = info.value_type
        for pname, ev in ports.events.items():
            if isinstance(ev, EventRef):
                info = self._resolve_link(ev, node_id=nid, port=pname)
                if info.shape is None:
                    input_types[pname] = info.value_type
        for pname, tspec in ports.tensor_inputs.items():
            info = self._resolve_link(tspec.ref, node_id=nid, port=pname)
            input_types[pname] = info.value_type
            input_shapes[pname] = tspec.shape
        for pname, tev_spec in ports.tensor_events.items():
            if isinstance(tev_spec, EventTensorSpec) and isinstance(tev_spec.ref, EventRef):
                info = self._resolve_link(tev_spec.ref, node_id=nid, port=pname)
                input_types[pname] = info.value_type
                input_shapes[pname] = tev_spec.shape
        for pname, links in ports.aggregate_inputs.items():
            member_vts: list[ValueType] = []
            for link in links:
                info = self._resolve_link(link, node_id=nid, port=pname)
                if info.shape is None:
                    member_vts.append(info.value_type)
            if member_vts:
                agg_types[pname] = member_vts
        for pname, tspecs in ports.aggregate_tensor_inputs.items():
            member_vts_t: list[ValueType] = []
            member_shps_t: list[tuple[int, ...]] = []
            for tspec in tspecs:
                info = self._resolve_link(tspec.ref, node_id=nid, port=pname)
                member_vts_t.append(info.value_type)
                member_shps_t.append(tspec.shape)
            if member_vts_t:
                agg_types[pname] = member_vts_t
                agg_shapes[pname] = member_shps_t

        try:
            resolved = resolve_node_family(
                node_def.spec,
                provided,
                input_types,
                input_shapes,
                self.types_by_name,
                aggregate_input_types=agg_types,
                aggregate_input_shapes=agg_shapes,
            )
        except (TypeError, ValueError) as exc:
            raise GraphValidationError(str(exc), node_id=nid) from exc
        if resolved.nttp_args:
            self.resolved_nttp_args[nid] = MappingProxyType(dict(resolved.nttp_args))
        return resolved

    def _validate_node_call(self, nid: int, node: NodeCall) -> None:
        # 1. Resolve definition and check params/map_variant.
        node_def: NodeDef | None = self.registry.nodes.get(node.definition)
        if node_def is None:
            raise GraphValidationError(
                f"unknown node definition {node.definition!r}", node_id=nid
            )
        if node.map_variant is not None:
            raise GraphValidationError(
                f"map_variant {node.map_variant!r} on {node.definition!r} is not supported "
                f"(v2 NodeRegistry does not define mapped sibling variants)",
                node_id=nid,
            )
        if node_def.params is None and node.params is not None:
            raise GraphValidationError(
                f"node {node.definition!r} does not accept params", node_id=nid
            )
        if node_def.params is not None and node.params is None:
            raise GraphValidationError(
                f"node {node.definition!r} requires params", node_id=nid
            )

        # 2. Validate port bucket wiring, resolve template family, and check all input links.
        expected_reads = {
            pname: pspec
            for pname, pspec in node_def.all_read_ports().items()
            if not pspec.is_param
        }
        ports = node_call_port_maps(node, node_id=nid)
        self._check_node_call_buckets(nid, node, expected_reads, ports)
        resolved = self._resolve_node_call_family(nid, node, node_def, ports)
        self._check_node_call_input_links(nid, node, expected_reads, ports, resolved)

        # 3. Validate write shapes and register outputs for downstream consumers.
        self._register_node_call_outputs(nid, node, node_def, resolved)

    def _validate_field_access(self, nid: int, node: FieldAccess) -> None:
        src_info = self._resolve_link(node.source, node_id=nid, port=None)
        if src_info.shape is not None:
            raise GraphValidationError(
                f"FieldAccess requires a scalar struct source, got tensor of shape "
                f"{src_info.shape!r}",
                node_id=nid,
            )
        src_type = (
            self.registry.types.get(src_info.value_type.family)
            if not src_info.value_type.is_parameterized
            else None
        )
        if src_type is None or src_type.kind != "struct":
            raise GraphValidationError(
                f"FieldAccess source type {src_info.value_type.format_display()!r} "
                f"is not a registered struct",
                node_id=nid,
            )
        field_spec = src_type.get_field(node.field_name)
        if field_spec is None:
            raise GraphValidationError(
                f"struct type {src_type.name!r} has no field {node.field_name!r}",
                node_id=nid,
            )
        expected_field_vt = ValueType.plain(field_spec.type)
        bound_field_vt = self._validate_concrete_type(
            node.field_type,
            context=f"FieldAccess on {src_type.name}.{node.field_name}",
            node_id=nid,
        )
        if bound_field_vt != expected_field_vt:
            raise GraphValidationError(
                f"FieldAccess on {src_type.name}.{node.field_name} declares field_type "
                f"{bound_field_vt.format_display()!r}, expected {field_spec.type!r}",
                node_id=nid,
            )

        src_data = data_of(node.source)
        if (
            isinstance(src_data, OutputRef)
            and src_data.port == "field"
            and src_data.node_id in self.field_resolutions
        ):
            parent = self.field_resolutions[src_data.node_id]
            resolution = FieldResolution(
                base=parent.base,
                field_path=(*parent.field_path, node.field_name),
                resolved_type=expected_field_vt,
            )
        else:
            resolution = FieldResolution(
                base=src_data,
                field_path=(node.field_name,),
                resolved_type=expected_field_vt,
            )
        self.field_resolutions[nid] = resolution
        self.node_output_types[(nid, "field")] = ValueTypeInfo(
            value_type=expected_field_vt, shape=None
        )

    def _validate_tensor_index(self, nid: int, node: TensorIndex) -> None:
        _, bound_elem = self._validate_unary_tensor_source(
            node.source, node.element_type, label="TensorIndex", node_id=nid
        )
        if len(node.indices) != len(node.source.shape):
            raise GraphValidationError(
                f"TensorIndex expected {len(node.source.shape)} indices, got {len(node.indices)}",
                node_id=nid,
            )
        for axis, (idx, dim) in enumerate(zip(node.indices, node.source.shape, strict=True)):
            if isinstance(idx, bool) or not (0 <= idx < dim):
                raise GraphValidationError(
                    f"TensorIndex index {idx} out of bounds for axis {axis} (size {dim})",
                    node_id=nid,
                )
        self.node_output_types[(nid, "element")] = ValueTypeInfo(
            value_type=bound_elem, shape=None
        )

    def _validate_tensor_slice(self, nid: int, node: TensorSlice) -> None:
        _, bound_elem = self._validate_unary_tensor_source(
            node.source, node.element_type, label="TensorSlice", node_id=nid
        )
        if len(node.dims) != len(node.source.shape):
            raise GraphValidationError(
                f"TensorSlice dims length ({len(node.dims)}) does not match source rank "
                f"({len(node.source.shape)})",
                node_id=nid,
            )
        computed_dims: list[int] = []
        for axis, (dim_spec, axis_len) in enumerate(
            zip(node.dims, node.source.shape, strict=True)
        ):
            if isinstance(dim_spec, DimIndex):
                if isinstance(dim_spec.index, bool) or not (0 <= dim_spec.index < axis_len):
                    raise GraphValidationError(
                        f"TensorSlice DimIndex {dim_spec.index} out of bounds for axis {axis} "
                        f"(size {axis_len})",
                        node_id=nid,
                    )
            elif isinstance(dim_spec, DimRange):
                if isinstance(dim_spec.step, bool) or dim_spec.step < 1:
                    raise GraphValidationError(
                        f"TensorSlice DimRange step must be >= 1 on axis {axis}, "
                        f"got {dim_spec.step!r}",
                        node_id=nid,
                    )
                if (
                    isinstance(dim_spec.start, bool)
                    or isinstance(dim_spec.stop, bool)
                    or dim_spec.start < 0
                    or dim_spec.stop > axis_len
                    or dim_spec.stop <= dim_spec.start
                ):
                    raise GraphValidationError(
                        f"TensorSlice DimRange [{dim_spec.start}, {dim_spec.stop}) out of bounds "
                        f"or empty for axis {axis} (size {axis_len})",
                        node_id=nid,
                    )
                computed_dims.append(dim_spec.length)

        computed_shape = tuple(computed_dims)
        self._validate_tensor_shape(
            computed_shape,
            value_type=bound_elem,
            context="TensorSlice output",
            node_id=nid,
        )
        self._validate_tensor_shape(
            node.output_shape,
            value_type=bound_elem,
            context="TensorSlice output_shape",
            node_id=nid,
        )
        if node.output_shape != computed_shape:
            raise GraphValidationError(
                f"TensorSlice output_shape {node.output_shape!r} does not match computed slice "
                f"shape {computed_shape!r}",
                node_id=nid,
            )
        self.node_output_types[(nid, "value")] = ValueTypeInfo(
            value_type=bound_elem, shape=node.output_shape
        )

    def _validate_tensor_gather(self, nid: int, node: TensorGather) -> None:
        bound_elem = self._validate_concrete_type(
            node.element_type, context="TensorGather element_type", node_id=nid
        )
        expected_count = self._validate_tensor_shape(
            node.shape,
            value_type=bound_elem,
            context="TensorGather",
            node_id=nid,
        )
        if len(node.sources) != expected_count:
            raise GraphValidationError(
                f"TensorGather shape {node.shape!r} requires {expected_count} sources, "
                f"got {len(node.sources)}",
                node_id=nid,
            )
        for idx, src in enumerate(node.sources):
            self._check_scalar_link(
                src,
                bound_elem,
                label=f"TensorGather source[{idx}]",
                node_id=nid,
                port=None,
            )
        self.node_output_types[(nid, "value")] = ValueTypeInfo(
            value_type=bound_elem, shape=node.shape
        )

    def _validate_tensor_reshape(self, nid: int, node: TensorReshape) -> None:
        src_count, bound_elem = self._validate_unary_tensor_source(
            node.source, node.element_type, label="TensorReshape", node_id=nid
        )
        out_count = self._validate_tensor_shape(
            node.shape,
            value_type=bound_elem,
            context="TensorReshape target",
            node_id=nid,
        )
        if src_count != out_count:
            raise GraphValidationError(
                f"TensorReshape element count mismatch: {node.source.shape!r} ({src_count}) "
                f"vs {node.shape!r} ({out_count})",
                node_id=nid,
            )
        self.node_output_types[(nid, "value")] = ValueTypeInfo(
            value_type=bound_elem, shape=node.shape
        )

    def _validate_tensor_transpose(self, nid: int, node: TensorTranspose) -> None:
        _, bound_elem = self._validate_unary_tensor_source(
            node.source, node.element_type, label="TensorTranspose", node_id=nid
        )
        self._validate_tensor_shape(
            node.output_shape,
            value_type=bound_elem,
            context="TensorTranspose output_shape",
            node_id=nid,
        )
        if len(node.source.shape) != 2:
            raise GraphValidationError(
                f"TensorTranspose requires a 2D source tensor, got shape {node.source.shape!r}",
                node_id=nid,
            )
        if any(isinstance(a, bool) for a in node.axes) or node.axes != (1, 0):
            raise GraphValidationError(
                f"TensorTranspose axes must be (1, 0), got {node.axes!r}",
                node_id=nid,
            )
        expected_out = (node.source.shape[1], node.source.shape[0])
        if node.output_shape != expected_out:
            raise GraphValidationError(
                f"TensorTranspose output_shape {node.output_shape!r} does not match "
                f"expected transposed shape {expected_out!r}",
                node_id=nid,
            )
        self.node_output_types[(nid, "value")] = ValueTypeInfo(
            value_type=bound_elem, shape=node.output_shape
        )

    def _validate_outputs(self) -> None:
        seen_names: set[str] = set()
        for out_decl in self.snapshot.outputs:
            if not out_decl.name:
                raise GraphValidationError("output name must be non-empty")
            if out_decl.name in seen_names:
                raise GraphValidationError(f"duplicate output declaration {out_decl.name!r}")
            seen_names.add(out_decl.name)
            bound_vt = self._validate_concrete_type(
                out_decl.value_type, context=f"output {out_decl.name!r}"
            )
            if out_decl.shape is None:
                self._check_scalar_link(
                    out_decl.ref,
                    bound_vt,
                    label=f"scalar output {out_decl.name!r}",
                    node_id=None,
                    port=out_decl.name,
                )
            else:
                self._validate_tensor_shape(
                    out_decl.shape,
                    value_type=bound_vt,
                    context=f"output {out_decl.name!r}",
                    port=out_decl.name,
                )
                src_info = self._resolve_link(out_decl.ref, node_id=None, port=out_decl.name)
                if src_info.value_type != bound_vt:
                    raise GraphValidationError(
                        f"output {out_decl.name!r} expects type {bound_vt.format_display()!r}, "
                        f"got {src_info.value_type.format_display()!r}",
                        port=out_decl.name,
                    )
                self._check_tensor_source_shape(
                    src_info,
                    out_decl.shape,
                    context=f"output {out_decl.name!r}",
                    node_id=None,
                    port=out_decl.name,
                )


def validate_graph(
    snapshot: GraphSnapshot,
    registry: NodeRegistry,
    *,
    require_contracts: bool = False,
) -> ValidatedGraph:
    """Validate contracts, nodes, externals, outputs, and trigger groups before DCE."""
    return _GraphValidator(snapshot, registry, require_contracts=require_contracts).run()
