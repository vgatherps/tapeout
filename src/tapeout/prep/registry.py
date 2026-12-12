"""Lean node_registry.json v2 schema and loader for graph preparation."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

from tapeout.prep.errors import RegistryError

SUPPORTED_SCHEMA_VERSION = 2

type TypeKind = Literal["builtin", "struct", "opaque"]
type PortAccess = Literal["read", "write"]
type PortKind = Literal[
    "scalar",
    "event",
    "param",
    "tensor",
    "tensor_event",
    "aggregate",
    "aggregate_tensor",
]
type MethodKind = Literal["init", "compute", "event", "cleanup"]

_VALID_TYPE_KINDS: frozenset[str] = frozenset({"builtin", "struct", "opaque"})
_VALID_PORT_ACCESS: frozenset[str] = frozenset({"read", "write"})
_VALID_PORT_KINDS: frozenset[str] = frozenset(
    {"scalar", "event", "param", "tensor", "tensor_event", "aggregate", "aggregate_tensor"}
)
_VALID_METHOD_KINDS: frozenset[str] = frozenset({"init", "compute", "event", "cleanup"})
_TENSOR_PORT_KINDS: frozenset[str] = frozenset({"tensor", "tensor_event", "aggregate_tensor"})
_EVENT_PORT_KINDS: frozenset[str] = frozenset({"event", "tensor_event"})
_READ_ONLY_PORT_KINDS: frozenset[str] = frozenset({"param", "aggregate", "aggregate_tensor"})


@dataclass(frozen=True)
class TypeField:
    """Single named field of a struct TypeDef."""

    name: str
    type: str


@dataclass(frozen=True)
class TypeDef:
    """Registered value type definition."""

    name: str
    cpp_type: str
    kind: TypeKind
    fields: tuple[TypeField, ...] = ()
    has_cleanup: bool = False

    def get_field(self, name: str) -> TypeField | None:
        """Return the field definition matching ``name``, or None if absent."""
        for field in self.fields:
            if field.name == name:
                return field
        return None


@dataclass(frozen=True)
class PortDef:
    """Single method port declaration."""

    name: str
    access: PortAccess
    kind: PortKind
    type: str
    ephemeral: bool = False
    ndim: int | None = None
    dims: tuple[int | None, ...] | None = None


@dataclass(frozen=True)
class MethodDef:
    """Single node method declaration (init, compute, event, or cleanup)."""

    kind: MethodKind
    name: str
    static: bool
    ports: tuple[PortDef, ...]
    event_port: str | None = None


@dataclass(frozen=True)
class NodeDef:
    """Registered node definition with methods and port lookup helpers."""

    name: str
    cpp_type: str
    has_state: bool
    methods: tuple[MethodDef, ...]
    always_live: bool = False
    has_params: bool = False

    def init_method(self) -> MethodDef | None:
        """Return the node's ``init`` method, or None if absent."""
        for method in self.methods:
            if method.kind == "init":
                return method
        return None

    def compute_method(self) -> MethodDef | None:
        """Return the node's ``compute`` method, or None if absent."""
        for method in self.methods:
            if method.kind == "compute":
                return method
        return None

    def cleanup_method(self) -> MethodDef | None:
        """Return the node's ``cleanup`` method, or None if absent."""
        for method in self.methods:
            if method.kind == "cleanup":
                return method
        return None

    def event_methods(self) -> tuple[MethodDef, ...]:
        """Return all ``event`` methods in declaration order."""
        return tuple(method for method in self.methods if method.kind == "event")

    def all_read_ports(self) -> dict[str, PortDef]:
        """Return all deduplicated read ports across methods in declaration order."""
        ports: dict[str, PortDef] = {}
        for method in self.methods:
            for port in method.ports:
                if port.access == "read" and port.name not in ports:
                    ports[port.name] = port
        return ports

    def all_write_ports(self) -> dict[str, PortDef]:
        """Return all deduplicated write ports across methods in declaration order."""
        ports: dict[str, PortDef] = {}
        for method in self.methods:
            for port in method.ports:
                if port.access == "write" and port.name not in ports:
                    ports[port.name] = port
        return ports

    def read_port(self, name: str) -> PortDef | None:
        """Return the read port matching ``name``, or None if absent."""
        return self.all_read_ports().get(name)

    def write_port(self, name: str) -> PortDef | None:
        """Return the write port matching ``name``, or None if absent."""
        return self.all_write_ports().get(name)


@dataclass(frozen=True)
class NodeRegistry:
    """Immutable validated registry of value types and node definitions."""

    types: Mapping[str, TypeDef]
    nodes: Mapping[str, NodeDef]

    def __post_init__(self) -> None:
        object.__setattr__(self, "types", MappingProxyType(dict(self.types)))
        object.__setattr__(self, "nodes", MappingProxyType(dict(self.nodes)))

    def get_type(self, name: str) -> TypeDef | None:
        return self.types.get(name)

    def get_node(self, name: str) -> NodeDef | None:
        return self.nodes.get(name)

    def require_type(self, name: str) -> TypeDef:
        type_def = self.types.get(name)
        if type_def is None:
            raise KeyError(f"unknown type {name!r}")
        return type_def

    def require_node(self, name: str) -> NodeDef:
        node_def = self.nodes.get(name)
        if node_def is None:
            raise KeyError(f"unknown node {name!r}")
        return node_def


def _require_non_empty_str(raw: Any, *, context: str) -> str:
    if not isinstance(raw, str) or not raw:
        raise RegistryError(f"{context} must be a non-empty string, got {raw!r}")
    return raw


def _require_bool(raw: Any, *, context: str) -> bool:
    if not isinstance(raw, bool):
        raise RegistryError(f"{context} must be a bool, got {raw!r}")
    return raw


def _require_positive_int(raw: Any, *, context: str) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 1:
        raise RegistryError(f"{context} must be an integer >= 1, got {raw!r}")
    return raw


def _parse_type_def(raw: Any) -> TypeDef:
    if not isinstance(raw, Mapping):
        raise RegistryError(f"type entry must be an object, got {type(raw).__name__}")
    name = _require_non_empty_str(raw.get("name"), context="type 'name'")
    cpp_type = _require_non_empty_str(raw.get("cpp_type"), context=f"type {name!r} 'cpp_type'")

    raw_kind = raw.get("kind")
    if not isinstance(raw_kind, str) or raw_kind not in _VALID_TYPE_KINDS:
        raise RegistryError(f"type {name!r} has invalid kind {raw_kind!r}")
    kind: TypeKind = raw_kind  # type: ignore[assignment]

    has_cleanup = _require_bool(
        raw.get("has_cleanup", False),
        context=f"type {name!r} 'has_cleanup'",
    )

    raw_fields = raw.get("fields")
    if kind != "struct":
        if raw_fields is not None:
            if not isinstance(raw_fields, list):
                raise RegistryError(f"type {name!r} 'fields' must be a list")
            if raw_fields:
                raise RegistryError(
                    f"non-struct type {name!r} (kind={kind!r}) must not declare fields"
                )
        return TypeDef(
            name=name,
            cpp_type=cpp_type,
            kind=kind,
            fields=(),
            has_cleanup=has_cleanup,
        )

    if not isinstance(raw_fields, list) or not raw_fields:
        raise RegistryError(f"struct type {name!r} must declare at least one field")

    fields: list[TypeField] = []
    seen_fields: set[str] = set()
    for raw_field in raw_fields:
        if not isinstance(raw_field, Mapping):
            raise RegistryError(f"struct type {name!r} field must be an object")
        fname = _require_non_empty_str(
            raw_field.get("name"), context=f"struct type {name!r} field 'name'"
        )
        ftype = _require_non_empty_str(
            raw_field.get("type"), context=f"struct type {name!r} field {fname!r} 'type'"
        )
        if fname in seen_fields:
            raise RegistryError(f"duplicate field {fname!r} in struct type {name!r}")
        seen_fields.add(fname)
        fields.append(TypeField(name=fname, type=ftype))

    return TypeDef(
        name=name,
        cpp_type=cpp_type,
        kind=kind,
        fields=tuple(fields),
        has_cleanup=has_cleanup,
    )


def _validate_struct_types(types_by_name: Mapping[str, TypeDef]) -> None:
    """Ensure struct field types exist and struct definitions are acyclic."""
    for type_def in types_by_name.values():
        if type_def.kind != "struct":
            continue
        for field in type_def.fields:
            if field.type not in types_by_name:
                raise RegistryError(
                    f"struct type {type_def.name!r} field {field.name!r} references "
                    f"unknown type {field.type!r}"
                )

    # Iterative 3-color DFS (0 = unvisited, 1 = visiting, 2 = done)
    color: dict[str, int] = {}
    for start_name, start_type in types_by_name.items():
        if start_type.kind != "struct" or color.get(start_name, 0) != 0:
            continue
        stack: list[tuple[str, int]] = [(start_name, 0)]
        color[start_name] = 1
        while stack:
            cur_name, idx = stack[-1]
            cur_type = types_by_name[cur_name]
            if idx >= len(cur_type.fields):
                color[cur_name] = 2
                stack.pop()
                continue
            stack[-1] = (cur_name, idx + 1)
            next_name = cur_type.fields[idx].type
            next_type = types_by_name[next_name]
            if next_type.kind != "struct":
                continue
            next_color = color.get(next_name, 0)
            if next_color == 1:
                raise RegistryError(
                    f"cyclic struct definition detected involving {cur_name!r} -> {next_name!r}"
                )
            if next_color == 0:
                color[next_name] = 1
                stack.append((next_name, 0))


def _parse_port_def(
    raw: Any,
    *,
    node_name: str,
    method_name: str,
    types_by_name: Mapping[str, TypeDef],
) -> PortDef:
    if not isinstance(raw, Mapping):
        raise RegistryError(
            f"node {node_name!r} method {method_name!r} port entry must be an object"
        )
    ctx = f"node {node_name!r} method {method_name!r}"
    name = _require_non_empty_str(raw.get("name"), context=f"{ctx} port 'name'")

    raw_access = raw.get("access")
    if not isinstance(raw_access, str) or raw_access not in _VALID_PORT_ACCESS:
        raise RegistryError(f"{ctx} port {name!r} has invalid access {raw_access!r}")
    access: PortAccess = raw_access  # type: ignore[assignment]

    raw_kind = raw.get("kind")
    if not isinstance(raw_kind, str):
        raise RegistryError(f"{ctx} port {name!r} has invalid kind {raw_kind!r}")

    # Normalize C++ registry dump wire spellings for event read ports.
    if raw_kind == "event_payload":
        if access != "read":
            raise RegistryError(
                f"{ctx} port {name!r} kind 'event_payload' is only valid for read ports"
            )
        normalized_kind = "event"
    elif raw_kind == "tensor_event_payload":
        if access != "read":
            raise RegistryError(
                f"{ctx} port {name!r} kind 'tensor_event_payload' is only valid for read ports"
            )
        normalized_kind = "tensor_event"
    elif raw_kind in _VALID_PORT_KINDS:
        normalized_kind = raw_kind
    else:
        raise RegistryError(f"{ctx} port {name!r} has invalid kind {raw_kind!r}")

    kind: PortKind = normalized_kind  # type: ignore[assignment]

    if kind in _READ_ONLY_PORT_KINDS and access != "read":
        raise RegistryError(f"{ctx} port {name!r} of kind {kind!r} must have access='read'")

    port_type = _require_non_empty_str(raw.get("type"), context=f"{ctx} port {name!r} 'type'")
    ephemeral = _require_bool(
        raw.get("ephemeral", False),
        context=f"{ctx} port {name!r} 'ephemeral'",
    )

    if kind != "param":
        type_def = types_by_name.get(port_type)
        if type_def is None:
            raise RegistryError(
                f"{ctx} port {name!r} references unknown type {port_type!r}"
            )
        if ephemeral and access == "write" and type_def.has_cleanup:
            raise RegistryError(
                f"{ctx} write port {name!r} cannot be ephemeral because type "
                f"{port_type!r} has has_cleanup=True"
            )

    raw_ndim = raw.get("ndim")
    ndim: int | None = None
    if raw_ndim is not None:
        if kind not in _TENSOR_PORT_KINDS:
            raise RegistryError(
                f"{ctx} port {name!r} of non-tensor kind {kind!r} must not declare 'ndim'"
            )
        ndim = _require_positive_int(raw_ndim, context=f"{ctx} port {name!r} 'ndim'")

    raw_dims = raw.get("dims")
    dims: tuple[int | None, ...] | None = None
    if raw_dims is not None:
        if kind not in _TENSOR_PORT_KINDS:
            raise RegistryError(
                f"{ctx} port {name!r} of non-tensor kind {kind!r} must not declare 'dims'"
            )
        if not isinstance(raw_dims, list) or not raw_dims:
            raise RegistryError(f"{ctx} port {name!r} 'dims' must be a non-empty list")
        parsed_dims: list[int | None] = []
        for idx, d in enumerate(raw_dims):
            if d is None:
                parsed_dims.append(None)
            else:
                parsed_dims.append(
                    _require_positive_int(d, context=f"{ctx} port {name!r} dims[{idx}]")
                )
        dims = tuple(parsed_dims)
        if ndim is not None and len(dims) != ndim:
            raise RegistryError(
                f"{ctx} port {name!r} declares ndim={ndim} but dims has length {len(dims)}"
            )

    return PortDef(
        name=name,
        access=access,
        kind=kind,
        type=port_type,
        ephemeral=ephemeral,
        ndim=ndim,
        dims=dims,
    )


def _parse_method_def(
    raw: Any,
    *,
    node_name: str,
    types_by_name: Mapping[str, TypeDef],
) -> MethodDef:
    if not isinstance(raw, Mapping):
        raise RegistryError(f"node {node_name!r} method entry must be an object")

    raw_kind = raw.get("kind")
    if not isinstance(raw_kind, str) or raw_kind not in _VALID_METHOD_KINDS:
        raise RegistryError(f"node {node_name!r} has invalid method kind {raw_kind!r}")
    kind: MethodKind = raw_kind  # type: ignore[assignment]

    name = _require_non_empty_str(raw.get("name"), context=f"node {node_name!r} method 'name'")
    static = _require_bool(
        raw.get("static", True), context=f"node {node_name!r} method {name!r} 'static'"
    )

    raw_ports = raw.get("ports", [])
    if not isinstance(raw_ports, list):
        raise RegistryError(f"node {node_name!r} method {name!r} 'ports' must be a list")

    ports: list[PortDef] = []
    seen_port_names: set[str] = set()
    for raw_port in raw_ports:
        port = _parse_port_def(
            raw_port,
            node_name=node_name,
            method_name=name,
            types_by_name=types_by_name,
        )
        if port.name in seen_port_names:
            raise RegistryError(
                f"duplicate port {port.name!r} in node {node_name!r} method {name!r}"
            )
        seen_port_names.add(port.name)
        ports.append(port)

    raw_event_port = raw.get("event_port")
    event_port: str | None = None
    event_read_ports = [p for p in ports if p.access == "read" and p.kind in _EVENT_PORT_KINDS]
    if kind == "event":
        if len(event_read_ports) != 1:
            raise RegistryError(
                f"node {node_name!r} event method {name!r} must declare exactly 1 event read "
                f"port, got {len(event_read_ports)}"
            )
        if raw_event_port is None:
            event_port = event_read_ports[0].name
        else:
            event_port = _require_non_empty_str(
                raw_event_port,
                context=f"node {node_name!r} event method {name!r} 'event_port'",
            )
            if event_port != event_read_ports[0].name:
                raise RegistryError(
                    f"node {node_name!r} event method {name!r} event_port {event_port!r} "
                    f"must match its event read port {event_read_ports[0].name!r}"
                )
    else:
        if raw_event_port is not None:
            raise RegistryError(
                f"node {node_name!r} non-event method {name!r} (kind={kind!r}) "
                f"must not declare 'event_port'"
            )
        if event_read_ports:
            raise RegistryError(
                f"node {node_name!r} non-event method {name!r} (kind={kind!r}) "
                f"must not declare event read port {event_read_ports[0].name!r}"
            )

    return MethodDef(
        kind=kind,
        name=name,
        static=static,
        ports=tuple(ports),
        event_port=event_port,
    )


def _parse_node_def(raw: Any, *, types_by_name: Mapping[str, TypeDef]) -> NodeDef:
    if not isinstance(raw, Mapping):
        raise RegistryError(f"node entry must be an object, got {type(raw).__name__}")
    name = _require_non_empty_str(raw.get("name"), context="node 'name'")
    cpp_type = _require_non_empty_str(raw.get("cpp_type"), context=f"node {name!r} 'cpp_type'")
    has_state = _require_bool(
        raw.get("has_state", False), context=f"node {name!r} 'has_state'"
    )
    always_live = _require_bool(
        raw.get("always_live", False), context=f"node {name!r} 'always_live'"
    )

    raw_methods = raw.get("methods")
    if not isinstance(raw_methods, list):
        raise RegistryError(f"node {name!r} 'methods' must be a list")

    methods: list[MethodDef] = []
    seen_method_names: set[str] = set()
    seen_singleton_kinds: set[str] = set()
    seen_event_ports: set[str] = set()
    ports_by_name: dict[str, PortDef] = {}
    has_param_port = False

    for raw_method in raw_methods:
        method = _parse_method_def(raw_method, node_name=name, types_by_name=types_by_name)
        if method.name in seen_method_names:
            raise RegistryError(f"duplicate method name {method.name!r} in node {name!r}")
        seen_method_names.add(method.name)

        if method.kind in ("init", "compute", "cleanup"):
            if method.kind in seen_singleton_kinds:
                raise RegistryError(
                    f"node {name!r} declares multiple {method.kind!r} methods"
                )
            seen_singleton_kinds.add(method.kind)
        elif method.event_port is not None:
            if method.event_port in seen_event_ports:
                raise RegistryError(
                    f"node {name!r} declares multiple event methods handling "
                    f"event_port {method.event_port!r}"
                )
            seen_event_ports.add(method.event_port)

        for port in method.ports:
            if port.kind == "param":
                has_param_port = True
            prev = ports_by_name.get(port.name)
            if prev is not None and prev != port:
                raise RegistryError(
                    f"node {name!r} port {port.name!r} has conflicting declarations across "
                    f"methods: {prev!r} vs {port!r}"
                )
            ports_by_name[port.name] = port

        methods.append(method)

    raw_params = raw.get("params")
    if raw_params is not None and not isinstance(raw_params, Mapping):
        raise RegistryError(f"node {name!r} 'params' must be an object or null")

    raw_has_params = raw.get("has_params")
    inferred_has_params = (raw_params is not None) or has_param_port
    if raw_has_params is not None:
        explicit_has_params = _require_bool(
            raw_has_params, context=f"node {name!r} 'has_params'"
        )
        if not explicit_has_params and inferred_has_params:
            raise RegistryError(
                f"node {name!r} sets has_params=False but declares params or param ports"
            )
        has_params = explicit_has_params
    else:
        has_params = inferred_has_params

    return NodeDef(
        name=name,
        cpp_type=cpp_type,
        has_state=has_state,
        methods=tuple(methods),
        always_live=always_live,
        has_params=has_params,
    )


def load_registry(source: Mapping[str, Any] | str | Path) -> NodeRegistry:
    """Parse and validate a ``node_registry.json`` v2 payload (dict, JSON str, or Path)."""
    data: Any
    try:
        if isinstance(source, Path):
            data = json.loads(source.read_text(encoding="utf-8"))
        elif isinstance(source, str):
            data = json.loads(source)
        else:
            data = source
    except json.JSONDecodeError as exc:
        raise RegistryError(f"invalid registry JSON: {exc}") from exc

    if not isinstance(data, Mapping):
        raise RegistryError("registry JSON root must be an object")

    schema_version = data.get("schema_version")
    if (
        isinstance(schema_version, bool)
        or not isinstance(schema_version, int)
        or schema_version != SUPPORTED_SCHEMA_VERSION
    ):
        raise RegistryError(
            f"unsupported registry schema_version {schema_version!r} "
            f"(expected {SUPPORTED_SCHEMA_VERSION})"
        )

    raw_types = data.get("types")
    if not isinstance(raw_types, list):
        raise RegistryError("registry 'types' must be a list")

    types_by_name: dict[str, TypeDef] = {}
    for raw_type in raw_types:
        type_def = _parse_type_def(raw_type)
        if type_def.name in types_by_name:
            raise RegistryError(f"duplicate type name {type_def.name!r} in registry")
        types_by_name[type_def.name] = type_def

    _validate_struct_types(types_by_name)

    raw_nodes = data.get("nodes")
    if not isinstance(raw_nodes, list):
        raise RegistryError("registry 'nodes' must be a list")

    nodes_by_name: dict[str, NodeDef] = {}
    for raw_node in raw_nodes:
        node_def = _parse_node_def(raw_node, types_by_name=types_by_name)
        if node_def.name in nodes_by_name:
            raise RegistryError(f"duplicate node name {node_def.name!r} in registry")
        nodes_by_name[node_def.name] = node_def

    return NodeRegistry(types=types_by_name, nodes=nodes_by_name)
