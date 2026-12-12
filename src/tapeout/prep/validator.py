"""Pre-DCE concrete graph validator and chained FieldAccess resolver."""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from types import MappingProxyType

from tapeout.ir.nodes import (
    DimIndex,
    DimRange,
    FieldAccess,
    GraphNode,
    NodeCall,
    TensorGather,
    TensorIndex,
    TensorReshape,
    TensorSlice,
    TensorTranspose,
)
from tapeout.ir.refs import EventRef, ExternalRef, Link, OutputRef, data_of
from tapeout.prep.errors import GraphValidationError
from tapeout.prep.registry import NodeDef, NodeRegistry, PortDef
from tapeout.prep.snapshot import GraphSnapshot

MAX_TENSOR_ELEMENTS = 1 << 62

_RESERVED_TRIGGER_GROUP_NAMES: frozenset[str] = frozenset({"all"})
_RESERVED_TRIGGER_GROUP_PREFIX = "__timer__"
_EVENT_PORT_KINDS: frozenset[str] = frozenset({"event", "tensor_event"})
_TENSOR_PORT_KINDS: frozenset[str] = frozenset({"tensor", "tensor_event", "aggregate_tensor"})


@dataclass(frozen=True)
class FieldResolution:
    """Flattened root endpoint and field access chain for a ``FieldAccess`` node."""

    base: OutputRef | ExternalRef
    field_path: tuple[str, ...]
    resolved_type: str


@dataclass(frozen=True)
class ValueTypeInfo:
    """Resolved value type of a graph endpoint (``shape is None`` means scalar)."""

    type_name: str
    shape: tuple[int, ...] | None

    @property
    def is_tensor(self) -> bool:
        return self.shape is not None


@dataclass(frozen=True)
class ValidatedGraph:
    """Result of full pre-DCE validation over a ``GraphSnapshot`` and ``NodeRegistry``."""

    snapshot: GraphSnapshot
    registry: NodeRegistry
    field_resolutions: Mapping[int, FieldResolution]
    node_output_types: Mapping[tuple[int, str], ValueTypeInfo]

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "field_resolutions", MappingProxyType(dict(self.field_resolutions))
        )
        object.__setattr__(
            self, "node_output_types", MappingProxyType(dict(self.node_output_types))
        )


def iter_node_links(node: GraphNode) -> Iterator[Link]:
    """Yield every ``Link`` referenced by a ``GraphNode`` in deterministic order."""
    if isinstance(node, NodeCall):
        for _, link in node.inputs:
            yield link
        for _, tspec in node.tensor_inputs:
            yield tspec.ref
        for _, links in node.aggregate_inputs:
            yield from links
        for _, tspecs in node.aggregate_tensor_inputs:
            for tspec in tspecs:
                yield tspec.ref
        for _, ev in node.events:
            yield ev
        for _, tev in node.tensor_events:
            yield tev.ref
    elif isinstance(node, FieldAccess):
        yield node.source
    elif isinstance(node, (TensorIndex, TensorSlice, TensorReshape, TensorTranspose)):
        yield node.source.ref
    elif isinstance(node, TensorGather):
        yield from node.sources


def iter_link_endpoints(link: Link) -> Iterator[OutputRef | ExternalRef]:
    """Yield all endpoints referenced by a ``Link`` (both trigger and data for ``EventRef``)."""
    if isinstance(link, EventRef):
        yield link.trigger
        yield link.data
    else:
        yield link


def _validate_tensor_shape(
    shape: tuple[int, ...],
    *,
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
    if elem_count > MAX_TENSOR_ELEMENTS:
        raise GraphValidationError(
            f"{context} tensor shape {shape!r} exceeds maximum element count "
            f"({elem_count} > {MAX_TENSOR_ELEMENTS})",
            node_id=node_id,
            port=port,
        )
    return elem_count


def _check_port_shape_constraints(
    shape: tuple[int, ...],
    port_def: PortDef,
    *,
    context: str,
    node_id: int | None = None,
    port: str | None = None,
) -> None:
    if port_def.ndim is not None and len(shape) != port_def.ndim:
        raise GraphValidationError(
            f"{context} expects tensor rank {port_def.ndim}, got shape {shape!r}",
            node_id=node_id,
            port=port,
        )
    if port_def.dims is not None:
        if len(shape) != len(port_def.dims):
            raise GraphValidationError(
                f"{context} expects tensor rank {len(port_def.dims)} "
                f"(dims={port_def.dims!r}), got shape {shape!r}",
                node_id=node_id,
                port=port,
            )
        for axis, (actual, expected) in enumerate(zip(shape, port_def.dims, strict=True)):
            if expected is not None and actual != expected:
                raise GraphValidationError(
                    f"{context} expects dim[{axis}] == {expected} "
                    f"(dims={port_def.dims!r}), got shape {shape!r}",
                    node_id=node_id,
                    port=port,
                )


def _validate_externals(snapshot: GraphSnapshot, registry: NodeRegistry) -> None:
    seen: set[str] = set()
    for ext in snapshot.externals:
        if ext.name in seen:
            raise GraphValidationError(f"duplicate external declaration {ext.name!r}")
        seen.add(ext.name)
        if snapshot.externals_by_name.get(ext.name) != ext:
            raise GraphValidationError(
                f"external {ext.name!r} is inconsistent with externals_by_name"
            )
        if ext.type_name not in registry.types:
            raise GraphValidationError(
                f"external {ext.name!r} references unknown type {ext.type_name!r}"
            )
        if ext.shape is not None:
            _validate_tensor_shape(ext.shape, context=f"external {ext.name!r}")
    if len(snapshot.externals_by_name) != len(seen):
        raise GraphValidationError(
            "snapshot externals_by_name contains entries not present in externals"
        )


def _validate_metadata_and_trigger_groups(snapshot: GraphSnapshot) -> None:
    num_nodes = len(snapshot.nodes)
    if len(snapshot.tags) != num_nodes:
        raise GraphValidationError(
            f"snapshot tags length ({len(snapshot.tags)}) does not match node count ({num_nodes})"
        )
    if len(snapshot.unique_names) != num_nodes:
        raise GraphValidationError(
            f"snapshot unique_names length ({len(snapshot.unique_names)}) does not match "
            f"node count ({num_nodes})"
        )

    seen_unique_names: dict[str, int] = {}
    for node_id, names in enumerate(snapshot.unique_names):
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
    for group_name, ext_names in snapshot.trigger_groups:
        if not group_name:
            raise GraphValidationError("trigger group name must be non-empty")
        if group_name in _RESERVED_TRIGGER_GROUP_NAMES:
            raise GraphValidationError(
                f"trigger group name {group_name!r} is reserved"
            )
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
            if ext_name not in snapshot.externals_by_name:
                raise GraphValidationError(
                    f"trigger group {group_name!r} references unknown external {ext_name!r}"
                )


def _validate_refs_and_toposort(snapshot: GraphSnapshot) -> list[int]:
    """Validate endpoint existence and compute topological order via iterative 3-color DFS."""
    num_nodes = len(snapshot.nodes)
    externals_by_name = snapshot.externals_by_name

    def check_endpoint(ep: OutputRef | ExternalRef, *, node_id: int | None) -> None:
        if isinstance(ep, OutputRef):
            if isinstance(ep.node_id, bool) or not (0 <= ep.node_id < num_nodes):
                raise GraphValidationError(
                    f"OutputRef references unknown node_id {ep.node_id} "
                    f"(graph has {num_nodes} nodes)",
                    node_id=node_id,
                )
            if not ep.port:
                raise GraphValidationError("OutputRef port must be non-empty", node_id=node_id)
        elif ep.name not in externals_by_name:
            raise GraphValidationError(
                f"ExternalRef references undeclared external {ep.name!r}",
                node_id=node_id,
            )

    deps_per_node: list[list[int]] = [[] for _ in range(num_nodes)]
    for nid, node in enumerate(snapshot.nodes):
        node_deps: list[int] = []
        seen_dep: set[int] = set()
        for link in iter_node_links(node):
            for ep in iter_link_endpoints(link):
                check_endpoint(ep, node_id=nid)
                if isinstance(ep, OutputRef) and ep.node_id not in seen_dep:
                    seen_dep.add(ep.node_id)
                    node_deps.append(ep.node_id)
        deps_per_node[nid] = node_deps

    for out_decl in snapshot.outputs:
        for ep in iter_link_endpoints(out_decl.ref):
            check_endpoint(ep, node_id=None)

    # Iterative 3-color DFS: 0 = unvisited, 1 = visiting, 2 = visited.
    # Dependencies are visited before dependents, so post-order is a valid topological order.
    color = [0] * num_nodes
    topo_order: list[int] = []
    for start in range(num_nodes):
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
                raise GraphValidationError(
                    f"self-loop detected on node {cur}",
                    node_id=cur,
                )
            dep_color = color[dep]
            if dep_color == 1:
                raise GraphValidationError(
                    f"cycle detected involving node {cur} -> node {dep}",
                    node_id=cur,
                )
            if dep_color == 0:
                color[dep] = 1
                stack.append((dep, 0))

    return topo_order


def _port_output_shape(port_def: PortDef) -> tuple[int, ...] | None:
    if port_def.kind not in _TENSOR_PORT_KINDS:
        return None
    if port_def.dims is not None and all(d is not None for d in port_def.dims):
        return tuple(d for d in port_def.dims if d is not None)
    # Empty tuple marks a tensor output whose static dims were left unspecified on PortDef.
    return ()


def _collect_bucket_map[T](
    entries: tuple[tuple[str, T], ...],
    *,
    bucket_name: str,
    node_id: int,
) -> dict[str, T]:
    result: dict[str, T] = {}
    for port_name, value in entries:
        if port_name in result:
            raise GraphValidationError(
                f"duplicate wiring for port {port_name!r} in {bucket_name}",
                node_id=node_id,
                port=port_name,
            )
        result[port_name] = value
    return result


def validate_graph(snapshot: GraphSnapshot, registry: NodeRegistry) -> ValidatedGraph:
    """Validate every node, external, output, and trigger group in ``snapshot`` before DCE."""
    _validate_externals(snapshot, registry)
    _validate_metadata_and_trigger_groups(snapshot)
    topo_order = _validate_refs_and_toposort(snapshot)

    node_output_types: dict[tuple[int, str], ValueTypeInfo] = {}
    node_event_outputs: set[tuple[int, str]] = set()
    node_write_port_defs: dict[tuple[int, str], PortDef] = {}
    field_resolutions: dict[int, FieldResolution] = {}

    def resolve_endpoint_type(
        ep: OutputRef | ExternalRef,
        *,
        consumer_node_id: int | None,
        port: str | None,
    ) -> ValueTypeInfo:
        if isinstance(ep, ExternalRef):
            ext = snapshot.externals_by_name[ep.name]
            return ValueTypeInfo(type_name=ext.type_name, shape=ext.shape)
        info = node_output_types.get((ep.node_id, ep.port))
        if info is None:
            raise GraphValidationError(
                f"references unknown output port {ep.port!r} on node {ep.node_id}",
                node_id=consumer_node_id,
                port=port,
            )
        return info

    def validate_event_trigger(
        trigger: OutputRef | ExternalRef,
        *,
        consumer_node_id: int | None,
        port: str | None,
    ) -> None:
        if isinstance(trigger, ExternalRef):
            return
        if (trigger.node_id, trigger.port) not in node_event_outputs:
            raise GraphValidationError(
                f"EventRef trigger ({trigger.node_id}, {trigger.port!r}) is not an "
                f"event write port",
                node_id=consumer_node_id,
                port=port,
            )

    def resolve_link(
        link: Link,
        *,
        consumer_node_id: int | None,
        port: str | None,
    ) -> ValueTypeInfo:
        if isinstance(link, EventRef):
            validate_event_trigger(link.trigger, consumer_node_id=consumer_node_id, port=port)
            return resolve_endpoint_type(link.data, consumer_node_id=consumer_node_id, port=port)
        return resolve_endpoint_type(link, consumer_node_id=consumer_node_id, port=port)

    def validate_tensor_source_shape(
        src_link: Link,
        src_info: ValueTypeInfo,
        expected_shape: tuple[int, ...],
        *,
        context: str,
        consumer_node_id: int | None,
        port: str | None,
    ) -> None:
        if src_info.shape is None:
            raise GraphValidationError(
                f"{context} requires a tensor source, got scalar of type {src_info.type_name!r}",
                node_id=consumer_node_id,
                port=port,
            )
        if src_info.shape:
            if src_info.shape != expected_shape:
                raise GraphValidationError(
                    f"{context} wired shape {expected_shape!r} does not match source shape "
                    f"{src_info.shape!r}",
                    node_id=consumer_node_id,
                    port=port,
                )
        else:
            # Producer is a NodeCall tensor write port with unspecified static dims.
            src_data = data_of(src_link)
            if isinstance(src_data, OutputRef):
                prod_port = node_write_port_defs.get((src_data.node_id, src_data.port))
                if prod_port is not None:
                    _check_port_shape_constraints(
                        expected_shape,
                        prod_port,
                        context=f"{context} (producer port {prod_port.name!r})",
                        node_id=consumer_node_id,
                        port=port,
                    )

    def validate_node_call(nid: int, node: NodeCall) -> None:
        node_def: NodeDef | None = registry.nodes.get(node.definition)
        if node_def is None:
            raise GraphValidationError(
                f"unknown node definition {node.definition!r}",
                node_id=nid,
            )

        if node_def.has_params and node.params_json is None:
            raise GraphValidationError(
                f"node {node.definition!r} requires params_json",
                node_id=nid,
            )
        if not node_def.has_params and node.params_json is not None:
            raise GraphValidationError(
                f"node {node.definition!r} does not accept params_json",
                node_id=nid,
            )

        expected_read_ports = {
            pname: pdef
            for pname, pdef in node_def.all_read_ports().items()
            if pdef.kind != "param"
        }

        wired_inputs = _collect_bucket_map(node.inputs, bucket_name="inputs", node_id=nid)
        wired_tensor_inputs = _collect_bucket_map(
            node.tensor_inputs, bucket_name="tensor_inputs", node_id=nid
        )
        wired_events = _collect_bucket_map(node.events, bucket_name="events", node_id=nid)
        wired_tensor_events = _collect_bucket_map(
            node.tensor_events, bucket_name="tensor_events", node_id=nid
        )
        wired_agg = _collect_bucket_map(
            node.aggregate_inputs, bucket_name="aggregate_inputs", node_id=nid
        )
        wired_agg_tensor = _collect_bucket_map(
            node.aggregate_tensor_inputs, bucket_name="aggregate_tensor_inputs", node_id=nid
        )

        bucket_specs: tuple[tuple[str, str, Mapping[str, object]], ...] = (
            ("inputs", "scalar", wired_inputs),
            ("tensor_inputs", "tensor", wired_tensor_inputs),
            ("events", "event", wired_events),
            ("tensor_events", "tensor_event", wired_tensor_events),
            ("aggregate_inputs", "aggregate", wired_agg),
            ("aggregate_tensor_inputs", "aggregate_tensor", wired_agg_tensor),
        )
        all_wired_names: set[str] = set()
        for bucket_name, expected_kind, bucket_map in bucket_specs:
            for pname in bucket_map:
                pdef = expected_read_ports.get(pname)
                if pdef is None:
                    raise GraphValidationError(
                        f"unexpected port {pname!r} wired in {bucket_name} on "
                        f"{node.definition!r}",
                        node_id=nid,
                        port=pname,
                    )
                if pdef.kind != expected_kind:
                    raise GraphValidationError(
                        f"port {pname!r} on {node.definition!r} has kind {pdef.kind!r}, "
                        f"cannot wire in {bucket_name}",
                        node_id=nid,
                        port=pname,
                    )
                all_wired_names.add(pname)

        # Every non-param read port on active methods (init, compute, cleanup, and any
        # wired event handler) is required.
        wired_event_ports = set(wired_events) | set(wired_tensor_events)
        for method in node_def.methods:
            if method.kind == "event" and method.event_port not in wired_event_ports:
                continue
            for pdef in method.ports:
                if pdef.access != "read" or pdef.kind == "param":
                    continue
                if pdef.name not in all_wired_names:
                    raise GraphValidationError(
                        f"missing required read port {pdef.name!r} (kind={pdef.kind!r}) on "
                        f"{node.definition!r}",
                        node_id=nid,
                        port=pdef.name,
                    )

        # Validate scalar inputs
        for pname, link in wired_inputs.items():
            pdef = expected_read_ports[pname]
            src_info = resolve_link(link, consumer_node_id=nid, port=pname)
            if src_info.shape is not None:
                raise GraphValidationError(
                    f"scalar port {pname!r} on {node.definition!r} cannot read tensor "
                    f"of shape {src_info.shape!r}",
                    node_id=nid,
                    port=pname,
                )
            if src_info.type_name != pdef.type:
                raise GraphValidationError(
                    f"port {pname!r} on {node.definition!r} expects type {pdef.type!r}, "
                    f"got {src_info.type_name!r}",
                    node_id=nid,
                    port=pname,
                )

        # Validate scalar event inputs
        for pname, ev in wired_events.items():
            pdef = expected_read_ports[pname]
            src_info = resolve_link(ev, consumer_node_id=nid, port=pname)
            if src_info.shape is not None:
                raise GraphValidationError(
                    f"scalar event port {pname!r} on {node.definition!r} cannot read tensor "
                    f"of shape {src_info.shape!r}",
                    node_id=nid,
                    port=pname,
                )
            if src_info.type_name != pdef.type:
                raise GraphValidationError(
                    f"event port {pname!r} on {node.definition!r} expects type {pdef.type!r}, "
                    f"got {src_info.type_name!r}",
                    node_id=nid,
                    port=pname,
                )

        # Helper for tensor specs
        def check_tensor_port_spec(
            pname: str,
            pdef: PortDef,
            link: Link,
            wired_shape: tuple[int, ...],
            *,
            label: str,
        ) -> None:
            _validate_tensor_shape(wired_shape, context=label, node_id=nid, port=pname)
            src_info = resolve_link(link, consumer_node_id=nid, port=pname)
            validate_tensor_source_shape(
                link,
                src_info,
                wired_shape,
                context=label,
                consumer_node_id=nid,
                port=pname,
            )
            if src_info.type_name != pdef.type:
                raise GraphValidationError(
                    f"{label} expects element type {pdef.type!r}, got {src_info.type_name!r}",
                    node_id=nid,
                    port=pname,
                )
            _check_port_shape_constraints(
                wired_shape, pdef, context=label, node_id=nid, port=pname
            )

        # Validate tensor inputs
        for pname, tspec in wired_tensor_inputs.items():
            pdef = expected_read_ports[pname]
            check_tensor_port_spec(
                pname,
                pdef,
                tspec.ref,
                tspec.shape,
                label=f"tensor port {pname!r} on {node.definition!r}",
            )

        # Validate tensor event inputs
        for pname, tev_spec in wired_tensor_events.items():
            pdef = expected_read_ports[pname]
            check_tensor_port_spec(
                pname,
                pdef,
                tev_spec.ref,
                tev_spec.shape,
                label=f"tensor event port {pname!r} on {node.definition!r}",
            )

        # Validate aggregate scalar inputs
        for pname, links in wired_agg.items():
            pdef = expected_read_ports[pname]
            if not links:
                raise GraphValidationError(
                    f"aggregate port {pname!r} on {node.definition!r} must be non-empty",
                    node_id=nid,
                    port=pname,
                )
            for idx, link in enumerate(links):
                src_info = resolve_link(link, consumer_node_id=nid, port=pname)
                if src_info.shape is not None:
                    raise GraphValidationError(
                        f"aggregate port {pname!r}[{idx}] on {node.definition!r} cannot read "
                        f"tensor of shape {src_info.shape!r}",
                        node_id=nid,
                        port=pname,
                    )
                if src_info.type_name != pdef.type:
                    raise GraphValidationError(
                        f"aggregate port {pname!r}[{idx}] on {node.definition!r} expects type "
                        f"{pdef.type!r}, got {src_info.type_name!r}",
                        node_id=nid,
                        port=pname,
                    )

        # Validate aggregate tensor inputs
        for pname, tspecs in wired_agg_tensor.items():
            pdef = expected_read_ports[pname]
            if not tspecs:
                raise GraphValidationError(
                    f"aggregate_tensor port {pname!r} on {node.definition!r} must be non-empty",
                    node_id=nid,
                    port=pname,
                )
            for idx, tspec in enumerate(tspecs):
                check_tensor_port_spec(
                    pname,
                    pdef,
                    tspec.ref,
                    tspec.shape,
                    label=f"aggregate_tensor port {pname!r}[{idx}] on {node.definition!r}",
                )

        # Register write ports produced by active methods on this NodeCall:
        # - data outputs require at least one active data-producing method (init, compute, or
        #   a wired event handler — NOT cleanup-only or unwired-handler-only).
        # - event outputs require at least one active runtime method (compute or a wired event
        #   handler — NOT init-only, cleanup-only, or unwired-handler-only).
        active_data_writes: dict[str, PortDef] = {}
        active_runtime_events: set[str] = set()
        for method in node_def.methods:
            is_wired_event = method.kind == "event" and method.event_port in wired_event_ports
            is_active_data = method.kind in ("init", "compute") or is_wired_event
            is_active_runtime = method.kind == "compute" or is_wired_event
            if not is_active_data:
                continue
            for pdef in method.ports:
                if pdef.access != "write":
                    continue
                active_data_writes.setdefault(pdef.name, pdef)
                if is_active_runtime and pdef.kind in _EVENT_PORT_KINDS:
                    active_runtime_events.add(pdef.name)

        for pname, pdef in active_data_writes.items():
            out_shape = _port_output_shape(pdef)
            if out_shape:
                _validate_tensor_shape(
                    out_shape,
                    context=f"write port {pname!r} on {node.definition!r}",
                    node_id=nid,
                    port=pname,
                )
            node_output_types[(nid, pname)] = ValueTypeInfo(type_name=pdef.type, shape=out_shape)
            node_write_port_defs[(nid, pname)] = pdef
            if pname in active_runtime_events:
                node_event_outputs.add((nid, pname))

    def validate_field_access(nid: int, node: FieldAccess) -> None:
        src_info = resolve_link(node.source, consumer_node_id=nid, port=None)
        if src_info.shape is not None:
            raise GraphValidationError(
                f"FieldAccess requires a scalar struct source, got tensor of shape "
                f"{src_info.shape!r}",
                node_id=nid,
            )
        src_type = registry.types.get(src_info.type_name)
        if src_type is None or src_type.kind != "struct":
            raise GraphValidationError(
                f"FieldAccess source type {src_info.type_name!r} is not a registered struct",
                node_id=nid,
            )
        field_def = src_type.get_field(node.field_name)
        if field_def is None:
            raise GraphValidationError(
                f"struct type {src_type.name!r} has no field {node.field_name!r}",
                node_id=nid,
            )
        if node.field_type != field_def.type:
            raise GraphValidationError(
                f"FieldAccess on {src_type.name}.{node.field_name} declares field_type "
                f"{node.field_type!r}, expected {field_def.type!r}",
                node_id=nid,
            )

        src_data = data_of(node.source)
        if (
            isinstance(src_data, OutputRef)
            and src_data.port == "field"
            and src_data.node_id in field_resolutions
        ):
            parent = field_resolutions[src_data.node_id]
            resolution = FieldResolution(
                base=parent.base,
                field_path=(*parent.field_path, node.field_name),
                resolved_type=field_def.type,
            )
        else:
            resolution = FieldResolution(
                base=src_data,
                field_path=(node.field_name,),
                resolved_type=field_def.type,
            )
        field_resolutions[nid] = resolution
        node_output_types[(nid, "field")] = ValueTypeInfo(type_name=field_def.type, shape=None)

    def validate_tensor_index(nid: int, node: TensorIndex) -> None:
        _validate_tensor_shape(node.source.shape, context="TensorIndex source", node_id=nid)
        src_info = resolve_link(node.source.ref, consumer_node_id=nid, port=None)
        validate_tensor_source_shape(
            node.source.ref,
            src_info,
            node.source.shape,
            context="TensorIndex",
            consumer_node_id=nid,
            port=None,
        )
        if node.element_type not in registry.types or src_info.type_name != node.element_type:
            raise GraphValidationError(
                f"TensorIndex element_type {node.element_type!r} does not match source type "
                f"{src_info.type_name!r}",
                node_id=nid,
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
        node_output_types[(nid, "element")] = ValueTypeInfo(
            type_name=node.element_type, shape=None
        )

    def validate_tensor_slice(nid: int, node: TensorSlice) -> None:
        _validate_tensor_shape(node.source.shape, context="TensorSlice source", node_id=nid)
        src_info = resolve_link(node.source.ref, consumer_node_id=nid, port=None)
        validate_tensor_source_shape(
            node.source.ref,
            src_info,
            node.source.shape,
            context="TensorSlice",
            consumer_node_id=nid,
            port=None,
        )
        if node.element_type not in registry.types or src_info.type_name != node.element_type:
            raise GraphValidationError(
                f"TensorSlice element_type {node.element_type!r} does not match source type "
                f"{src_info.type_name!r}",
                node_id=nid,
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
        _validate_tensor_shape(computed_shape, context="TensorSlice output", node_id=nid)
        _validate_tensor_shape(node.output_shape, context="TensorSlice output_shape", node_id=nid)
        if node.output_shape != computed_shape:
            raise GraphValidationError(
                f"TensorSlice output_shape {node.output_shape!r} does not match computed slice "
                f"shape {computed_shape!r}",
                node_id=nid,
            )
        node_output_types[(nid, "value")] = ValueTypeInfo(
            type_name=node.element_type, shape=node.output_shape
        )

    def validate_tensor_gather(nid: int, node: TensorGather) -> None:
        if node.element_type not in registry.types:
            raise GraphValidationError(
                f"TensorGather references unknown element_type {node.element_type!r}",
                node_id=nid,
            )
        expected_count = _validate_tensor_shape(
            node.shape, context="TensorGather", node_id=nid
        )
        if len(node.sources) != expected_count:
            raise GraphValidationError(
                f"TensorGather shape {node.shape!r} requires {expected_count} sources, "
                f"got {len(node.sources)}",
                node_id=nid,
            )
        for idx, src in enumerate(node.sources):
            src_info = resolve_link(src, consumer_node_id=nid, port=None)
            if src_info.shape is not None:
                raise GraphValidationError(
                    f"TensorGather source[{idx}] must be scalar, got tensor of shape "
                    f"{src_info.shape!r}",
                    node_id=nid,
                )
            if src_info.type_name != node.element_type:
                raise GraphValidationError(
                    f"TensorGather source[{idx}] expects type {node.element_type!r}, "
                    f"got {src_info.type_name!r}",
                    node_id=nid,
                )
        node_output_types[(nid, "value")] = ValueTypeInfo(
            type_name=node.element_type, shape=node.shape
        )

    def validate_tensor_reshape(nid: int, node: TensorReshape) -> None:
        src_count = _validate_tensor_shape(
            node.source.shape, context="TensorReshape source", node_id=nid
        )
        out_count = _validate_tensor_shape(
            node.shape, context="TensorReshape target", node_id=nid
        )
        if src_count != out_count:
            raise GraphValidationError(
                f"TensorReshape element count mismatch: {node.source.shape!r} ({src_count}) "
                f"vs {node.shape!r} ({out_count})",
                node_id=nid,
            )
        src_info = resolve_link(node.source.ref, consumer_node_id=nid, port=None)
        validate_tensor_source_shape(
            node.source.ref,
            src_info,
            node.source.shape,
            context="TensorReshape",
            consumer_node_id=nid,
            port=None,
        )
        if node.element_type not in registry.types or src_info.type_name != node.element_type:
            raise GraphValidationError(
                f"TensorReshape element_type {node.element_type!r} does not match source type "
                f"{src_info.type_name!r}",
                node_id=nid,
            )
        node_output_types[(nid, "value")] = ValueTypeInfo(
            type_name=node.element_type, shape=node.shape
        )

    def validate_tensor_transpose(nid: int, node: TensorTranspose) -> None:
        _validate_tensor_shape(node.source.shape, context="TensorTranspose source", node_id=nid)
        _validate_tensor_shape(
            node.output_shape, context="TensorTranspose output_shape", node_id=nid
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
        expected_out_shape = (node.source.shape[1], node.source.shape[0])
        if node.output_shape != expected_out_shape:
            raise GraphValidationError(
                f"TensorTranspose output_shape {node.output_shape!r} does not match "
                f"expected transposed shape {expected_out_shape!r}",
                node_id=nid,
            )
        src_info = resolve_link(node.source.ref, consumer_node_id=nid, port=None)
        validate_tensor_source_shape(
            node.source.ref,
            src_info,
            node.source.shape,
            context="TensorTranspose",
            consumer_node_id=nid,
            port=None,
        )
        if node.element_type not in registry.types or src_info.type_name != node.element_type:
            raise GraphValidationError(
                f"TensorTranspose element_type {node.element_type!r} does not match source type "
                f"{src_info.type_name!r}",
                node_id=nid,
            )
        node_output_types[(nid, "value")] = ValueTypeInfo(
            type_name=node.element_type, shape=node.output_shape
        )

    for nid in topo_order:
        node = snapshot.nodes[nid]
        if isinstance(node, NodeCall):
            validate_node_call(nid, node)
        elif isinstance(node, FieldAccess):
            validate_field_access(nid, node)
        elif isinstance(node, TensorIndex):
            validate_tensor_index(nid, node)
        elif isinstance(node, TensorSlice):
            validate_tensor_slice(nid, node)
        elif isinstance(node, TensorGather):
            validate_tensor_gather(nid, node)
        elif isinstance(node, TensorReshape):
            validate_tensor_reshape(nid, node)
        elif isinstance(node, TensorTranspose):
            validate_tensor_transpose(nid, node)

    # Validate declared outputs
    seen_output_names: set[str] = set()
    for out_decl in snapshot.outputs:
        if not out_decl.name:
            raise GraphValidationError("output name must be non-empty")
        if out_decl.name in seen_output_names:
            raise GraphValidationError(f"duplicate output declaration {out_decl.name!r}")
        seen_output_names.add(out_decl.name)
        if out_decl.type_name not in registry.types:
            raise GraphValidationError(
                f"output {out_decl.name!r} references unknown type {out_decl.type_name!r}"
            )
        src_info = resolve_link(out_decl.ref, consumer_node_id=None, port=out_decl.name)
        if src_info.type_name != out_decl.type_name:
            raise GraphValidationError(
                f"output {out_decl.name!r} expects type {out_decl.type_name!r}, "
                f"got {src_info.type_name!r}",
                port=out_decl.name,
            )
        if out_decl.shape is None:
            if src_info.shape is not None:
                raise GraphValidationError(
                    f"scalar output {out_decl.name!r} cannot reference tensor of shape "
                    f"{src_info.shape!r}",
                    port=out_decl.name,
                )
        else:
            _validate_tensor_shape(
                out_decl.shape,
                context=f"output {out_decl.name!r}",
                port=out_decl.name,
            )
            validate_tensor_source_shape(
                out_decl.ref,
                src_info,
                out_decl.shape,
                context=f"output {out_decl.name!r}",
                consumer_node_id=None,
                port=out_decl.name,
            )

    return ValidatedGraph(
        snapshot=snapshot,
        registry=registry,
        field_resolutions=field_resolutions,
        node_output_types=node_output_types,
    )
