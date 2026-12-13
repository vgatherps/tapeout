"""Canonical neutral v2 node_registry.json schema model and structural validator."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from tapeout.registry._json import (
    checked_finite_float,
    load_strict_json_object,
    require_bool,
    require_int,
    require_list,
    require_mapping,
    require_str,
)

SUPPORTED_SCHEMA_VERSION = 2

SCALAR_PARAM_TYPES: frozenset[str] = frozenset({"f64", "f32", "i64", "u64", "bool", "string"})
NUMERIC_PARAM_TYPES: frozenset[str] = frozenset({"f64", "f32", "i64", "u64"})

I64_MIN = -(1 << 63)
I64_MAX = (1 << 63) - 1
U64_MAX = (1 << 64) - 1
F32_MAX = 3.4028234663852886e38

type TypeKind = Literal["builtin", "struct", "opaque"]
type PortAccess = Literal["read", "write"]
type PortKind = Literal[
    "scalar",
    "tensor",
    "aggregate_scalar",
    "aggregate_tensor",
    "event_payload",
    "event_tensor_payload",
    "event",
    "event_tensor",
    "param",
]
type MethodKind = Literal["init", "compute", "event", "cleanup"]
type ParamBoundScalar = int | float | bool | str

_VALID_TYPE_KINDS: frozenset[str] = frozenset({"builtin", "struct", "opaque"})
_VALID_PORT_ACCESS: frozenset[str] = frozenset({"read", "write"})
_VALID_READ_PORT_KINDS: frozenset[str] = frozenset(
    {
        "scalar",
        "tensor",
        "aggregate_scalar",
        "aggregate_tensor",
        "event_payload",
        "event_tensor_payload",
        "param",
    }
)
_VALID_WRITE_PORT_KINDS: frozenset[str] = frozenset(
    {"scalar", "tensor", "event", "event_tensor"}
)
_TENSOR_PORT_KINDS: frozenset[str] = frozenset(
    {"tensor", "aggregate_tensor", "event_tensor_payload", "event_tensor"}
)
_EVENT_PORT_KINDS: frozenset[str] = frozenset(
    {"event_payload", "event_tensor_payload", "event", "event_tensor"}
)
_EVENT_READ_PORT_KINDS: frozenset[str] = frozenset({"event_payload", "event_tensor_payload"})
_AGGREGATE_PORT_KINDS: frozenset[str] = frozenset({"aggregate_scalar", "aggregate_tensor"})
_VALID_METHOD_KINDS: frozenset[str] = frozenset({"init", "compute", "event", "cleanup"})
_VALID_PARAM_BOUND_KEYS: frozenset[str] = frozenset(
    {"min_inc", "min_exc", "max_inc", "max_exc", "non_empty", "allowed_values"}
)


class RegistryError(ValueError):
    """Raised when a ``node_registry.json`` v2 payload is malformed or violates structural rules."""


def unqualified_cpp_name(cpp_name: str) -> str:
    """Strip outer C++ namespace prefixes while respecting ``<...>`` template nesting."""
    depth = 0
    last_sep = -1
    i = 0
    while i < len(cpp_name):
        ch = cpp_name[i]
        if ch == "<":
            depth += 1
        elif ch == ">":
            depth = max(0, depth - 1)
        elif depth == 0 and ch == ":" and i + 1 < len(cpp_name) and cpp_name[i + 1] == ":":
            last_sep = i + 2
            i += 1
        i += 1
    return cpp_name[last_sep:] if last_sep != -1 else cpp_name


@dataclass(frozen=True, slots=True)
class TypeFieldSpec:
    """Single named field of a struct value type."""

    name: str
    type: str


@dataclass(frozen=True, slots=True)
class TypeSpec:
    """Registered C++ value type declaration."""

    name: str
    cpp_type: str
    kind: TypeKind
    fields: tuple[TypeFieldSpec, ...] = ()
    doc: str | None = None
    has_cleanup: bool = False

    @property
    def python_name(self) -> str:
        return unqualified_cpp_name(self.name)


@dataclass(frozen=True, slots=True)
class ParamBounds:
    """Typed scalar parameter constraint metadata."""

    min_inc: int | float | None = None
    min_exc: int | float | None = None
    max_inc: int | float | None = None
    max_exc: int | float | None = None
    non_empty: bool = False
    allowed_values: tuple[ParamBoundScalar, ...] | None = None


@dataclass(frozen=True, slots=True)
class ParamFieldSpec:
    """Single named scalar field of a flat parameter struct."""

    name: str
    type: str
    doc: str | None = None
    bounds: ParamBounds | None = None


@dataclass(frozen=True, slots=True)
class ParamsSpec:
    """Parameter declaration for a node's ``init`` ``Param`` port."""

    cpp_type: str
    type: str
    fields: tuple[ParamFieldSpec, ...] = ()
    bounds: ParamBounds | None = None

    @property
    def is_struct(self) -> bool:
        return self.type == "struct"

    @property
    def python_struct_name(self) -> str:
        return unqualified_cpp_name(self.cpp_type)


@dataclass(frozen=True, slots=True)
class PortSpec:
    """Single method port declaration."""

    name: str
    access: PortAccess
    kind: PortKind
    type: str
    ndim: int | None = None
    dims: tuple[int | None, ...] | None = None
    ephemeral: bool = False

    @property
    def is_tensor(self) -> bool:
        return self.kind in _TENSOR_PORT_KINDS

    @property
    def is_event(self) -> bool:
        return self.kind in _EVENT_PORT_KINDS

    @property
    def is_param(self) -> bool:
        return self.kind == "param"

    @property
    def is_aggregate(self) -> bool:
        return self.kind in _AGGREGATE_PORT_KINDS


@dataclass(frozen=True, slots=True)
class MethodSpec:
    """Single node method declaration (``init``, ``compute``, ``event``, or ``cleanup``)."""

    kind: MethodKind
    name: str
    is_static: bool
    event_port: str | None
    ports: tuple[PortSpec, ...]


@dataclass(frozen=True, slots=True)
class NodeSpec:
    """Registered C++ node declaration."""

    name: str
    cpp_type: str
    has_state: bool
    params: ParamsSpec | None
    methods: tuple[MethodSpec, ...]
    doc: str | None = None
    always_live: bool = False
    ephemeral: bool = False
    has_cleanup: bool = False


@dataclass(frozen=True, slots=True)
class RegistrySpec:
    """Canonical validated v2 registry model shared by codegen and prep."""

    schema_version: int
    types: tuple[TypeSpec, ...]
    nodes: tuple[NodeSpec, ...]
    fingerprint: str

    def type_map(self) -> dict[str, TypeSpec]:
        return {t.name: t for t in self.types}


def _optional_doc(raw: Mapping[str, Any], *, context: str) -> str | None:
    val = raw.get("doc")
    if val is None:
        return None
    return require_str(val, context=f"{context} 'doc'", non_empty=False, error_cls=RegistryError)


def _parse_type_spec(raw: Any) -> TypeSpec:
    obj = require_mapping(raw, context="type entry", error_cls=RegistryError)
    name = require_str(obj.get("name"), context="type 'name'", error_cls=RegistryError)
    cpp_type = require_str(
        obj.get("cpp_type"), context=f"type {name!r} 'cpp_type'", error_cls=RegistryError
    )
    raw_kind = obj.get("kind")
    if not isinstance(raw_kind, str) or raw_kind not in _VALID_TYPE_KINDS:
        raise RegistryError(f"type {name!r} has invalid kind {raw_kind!r}")
    kind: TypeKind = raw_kind  # type: ignore[assignment]

    doc = _optional_doc(obj, context=f"type {name!r}")
    has_cleanup = require_bool(
        obj.get("has_cleanup", False),
        context=f"type {name!r} 'has_cleanup'",
        error_cls=RegistryError,
    )

    raw_fields = obj.get("fields")
    if kind != "struct":
        if raw_fields is not None:
            checked = require_list(
                raw_fields, context=f"type {name!r} 'fields'", error_cls=RegistryError
            )
            if checked:
                raise RegistryError(
                    f"non-struct type {name!r} (kind={kind!r}) must not declare fields"
                )
        return TypeSpec(
            name=name,
            cpp_type=cpp_type,
            kind=kind,
            fields=(),
            doc=doc,
            has_cleanup=has_cleanup,
        )

    field_entries = require_list(
        raw_fields,
        context=f"struct type {name!r} 'fields'",
        non_empty=True,
        error_cls=RegistryError,
    )
    fields: list[TypeFieldSpec] = []
    seen_fields: set[str] = set()
    for raw_field in field_entries:
        fobj = require_mapping(
            raw_field, context=f"struct type {name!r} field", error_cls=RegistryError
        )
        fname = require_str(
            fobj.get("name"), context=f"struct type {name!r} field 'name'", error_cls=RegistryError
        )
        ftype = require_str(
            fobj.get("type"),
            context=f"struct type {name!r} field {fname!r} 'type'",
            error_cls=RegistryError,
        )
        if fname in seen_fields:
            raise RegistryError(f"duplicate field {fname!r} in struct type {name!r}")
        seen_fields.add(fname)
        fields.append(TypeFieldSpec(name=fname, type=ftype))

    return TypeSpec(
        name=name,
        cpp_type=cpp_type,
        kind=kind,
        fields=tuple(fields),
        doc=doc,
        has_cleanup=has_cleanup,
    )


def _validate_struct_types(types_by_name: Mapping[str, TypeSpec]) -> None:
    """Verify struct field references exist and struct type dependencies are acyclic."""
    for spec in types_by_name.values():
        if spec.kind != "struct":
            continue
        for field in spec.fields:
            if field.type not in types_by_name:
                raise RegistryError(
                    f"struct type {spec.name!r} field {field.name!r} references "
                    f"unknown type {field.type!r}"
                )

    # Iterative 3-color DFS (0=unvisited, 1=visiting, 2=done) handles arbitrary depth safely.
    color: dict[str, int] = {}
    for start_name, start_spec in types_by_name.items():
        if start_spec.kind != "struct" or color.get(start_name, 0) != 0:
            continue
        stack: list[tuple[str, int]] = [(start_name, 0)]
        color[start_name] = 1
        while stack:
            cur_name, idx = stack[-1]
            cur_spec = types_by_name[cur_name]
            if idx >= len(cur_spec.fields):
                color[cur_name] = 2
                stack.pop()
                continue
            stack[-1] = (cur_name, idx + 1)
            next_name = cur_spec.fields[idx].type
            next_spec = types_by_name[next_name]
            if next_spec.kind != "struct":
                continue
            next_color = color.get(next_name, 0)
            if next_color == 1:
                raise RegistryError(
                    f"cyclic struct definition detected involving {cur_name!r} -> {next_name!r}"
                )
            if next_color == 0:
                color[next_name] = 1
                stack.append((next_name, 0))


def _validate_param_type_name(type_name: str, *, context: str, allow_struct: bool) -> None:
    if type_name in SCALAR_PARAM_TYPES:
        return
    if type_name == "struct":
        if allow_struct:
            return
        raise RegistryError(f"{context} does not allow nested 'struct' parameter type")
    raise RegistryError(f"{context} has unsupported parameter type {type_name!r}")


def _validate_bound_scalar(raw: Any, *, type_name: str, context: str) -> ParamBoundScalar:
    if type_name in ("f64", "f32"):
        checked_finite_float(
            raw,
            context=context,
            max_abs=F32_MAX if type_name == "f32" else None,
            error_cls=RegistryError,
        )
        return raw  # type: ignore[no-any-return]
    if type_name == "i64":
        return require_int(
            raw, context=context, min_value=I64_MIN, max_value=I64_MAX, error_cls=RegistryError
        )
    if type_name == "u64":
        return require_int(
            raw, context=context, min_value=0, max_value=U64_MAX, error_cls=RegistryError
        )
    if type_name == "bool":
        return require_bool(raw, context=context, error_cls=RegistryError)
    if type_name == "string":
        return require_str(raw, context=context, non_empty=False, error_cls=RegistryError)
    raise RegistryError(f"{context} is not supported for parameter type {type_name!r}")


def _parse_param_bounds(raw: Any, *, type_name: str, context: str) -> ParamBounds | None:
    if raw is None:
        return None
    obj = require_mapping(raw, context=context, error_cls=RegistryError)
    if type_name not in SCALAR_PARAM_TYPES:
        raise RegistryError(
            f"{context} is only supported on scalar parameter types, not {type_name!r}"
        )

    numeric_bounds: dict[str, int | float | None] = {
        "min_inc": None,
        "min_exc": None,
        "max_inc": None,
        "max_exc": None,
    }
    non_empty = False
    allowed_values: tuple[ParamBoundScalar, ...] | None = None

    for key, val in obj.items():
        if not isinstance(key, str) or key not in _VALID_PARAM_BOUND_KEYS:
            raise RegistryError(f"{context} has unsupported bound key {key!r}")
        key_ctx = f"{context}.{key}"
        if key in numeric_bounds:
            if type_name not in NUMERIC_PARAM_TYPES:
                raise RegistryError(
                    f"{key_ctx} is only supported on numeric parameter types, not {type_name!r}"
                )
            if type_name in ("i64", "u64"):
                numeric_bounds[key] = require_int(
                    val,
                    context=key_ctx,
                    min_value=I64_MIN if type_name == "i64" else 0,
                    max_value=I64_MAX if type_name == "i64" else U64_MAX,
                    error_cls=RegistryError,
                )
            else:
                checked_finite_float(
                    val,
                    context=key_ctx,
                    max_abs=F32_MAX if type_name == "f32" else None,
                    error_cls=RegistryError,
                )
                numeric_bounds[key] = val
        elif key == "non_empty":
            if type_name != "string":
                raise RegistryError(
                    f"{key_ctx} is only supported on 'string' parameters, not {type_name!r}"
                )
            non_empty = require_bool(val, context=key_ctx, error_cls=RegistryError)
        elif key == "allowed_values":
            items = require_list(val, context=key_ctx, error_cls=RegistryError)
            allowed_values = tuple(
                _validate_bound_scalar(item, type_name=type_name, context=key_ctx)
                for item in items
            )

    return ParamBounds(
        min_inc=numeric_bounds["min_inc"],
        min_exc=numeric_bounds["min_exc"],
        max_inc=numeric_bounds["max_inc"],
        max_exc=numeric_bounds["max_exc"],
        non_empty=non_empty,
        allowed_values=allowed_values,
    )


def _parse_params_spec(raw: Any, *, node_name: str) -> ParamsSpec:
    ctx = f"node {node_name!r} 'params'"
    obj = require_mapping(raw, context=ctx, error_cls=RegistryError)
    if "default" in obj:
        raise RegistryError(f"{ctx} must not declare 'default'")

    cpp_type = require_str(
        obj.get("cpp_type"), context=f"{ctx} 'cpp_type'", error_cls=RegistryError
    )
    ptype = require_str(obj.get("type"), context=f"{ctx} 'type'", error_cls=RegistryError)
    _validate_param_type_name(ptype, context=f"{ctx} 'type'", allow_struct=True)
    bounds = _parse_param_bounds(obj.get("bounds"), type_name=ptype, context=f"{ctx} 'bounds'")

    raw_fields = obj.get("fields")
    if ptype != "struct":
        if raw_fields is not None:
            checked = require_list(raw_fields, context=f"{ctx} 'fields'", error_cls=RegistryError)
            if checked:
                raise RegistryError(f"{ctx} of non-struct type {ptype!r} must not declare fields")
        return ParamsSpec(cpp_type=cpp_type, type=ptype, fields=(), bounds=bounds)

    field_entries = require_list(
        raw_fields,
        context=f"{ctx} of type 'struct' 'fields'",
        non_empty=True,
        error_cls=RegistryError,
    )
    fields: list[ParamFieldSpec] = []
    seen_fields: set[str] = set()
    for raw_field in field_entries:
        fobj = require_mapping(raw_field, context=f"{ctx} field", error_cls=RegistryError)
        fname = require_str(
            fobj.get("name"), context=f"{ctx} field 'name'", error_cls=RegistryError
        )
        fctx = f"{ctx} field {fname!r}"
        if "default" in fobj:
            raise RegistryError(
                f"{fctx} must not declare 'default' (all parameter struct fields are required)"
            )
        ftype = require_str(fobj.get("type"), context=f"{fctx} 'type'", error_cls=RegistryError)
        _validate_param_type_name(ftype, context=f"{fctx} 'type'", allow_struct=False)
        fbounds = _parse_param_bounds(
            fobj.get("bounds"), type_name=ftype, context=f"{fctx} 'bounds'"
        )
        nested = fobj.get("fields")
        if nested is not None:
            checked_nested = require_list(
                nested, context=f"{fctx} 'fields'", error_cls=RegistryError
            )
            if checked_nested:
                raise RegistryError(f"{fctx} of scalar type {ftype!r} must not declare fields")
        if fname in seen_fields:
            raise RegistryError(f"duplicate param field {fname!r} in {ctx}")
        seen_fields.add(fname)
        fields.append(
            ParamFieldSpec(
                name=fname,
                type=ftype,
                doc=_optional_doc(fobj, context=fctx),
                bounds=fbounds,
            )
        )

    return ParamsSpec(cpp_type=cpp_type, type="struct", fields=tuple(fields), bounds=bounds)


def _parse_port_spec(
    raw: Any,
    *,
    node_name: str,
    method_name: str,
    types_by_name: Mapping[str, TypeSpec],
) -> PortSpec:
    ctx = f"node {node_name!r} method {method_name!r}"
    obj = require_mapping(raw, context=f"{ctx} port entry", error_cls=RegistryError)
    name = require_str(obj.get("name"), context=f"{ctx} port 'name'", error_cls=RegistryError)

    raw_access = obj.get("access")
    if not isinstance(raw_access, str) or raw_access not in _VALID_PORT_ACCESS:
        raise RegistryError(f"{ctx} port {name!r} has invalid access {raw_access!r}")
    access: PortAccess = raw_access  # type: ignore[assignment]

    raw_kind = obj.get("kind")
    valid_kinds = _VALID_READ_PORT_KINDS if access == "read" else _VALID_WRITE_PORT_KINDS
    if not isinstance(raw_kind, str) or raw_kind not in valid_kinds:
        raise RegistryError(
            f"{ctx} port {name!r} has invalid kind {raw_kind!r} for access={access!r}"
        )
    kind: PortKind = raw_kind  # type: ignore[assignment]

    port_type = require_str(
        obj.get("type"), context=f"{ctx} port {name!r} 'type'", error_cls=RegistryError
    )
    ephemeral = require_bool(
        obj.get("ephemeral", False),
        context=f"{ctx} port {name!r} 'ephemeral'",
        error_cls=RegistryError,
    )

    if kind == "param":
        _validate_param_type_name(
            port_type, context=f"{ctx} param port {name!r} 'type'", allow_struct=True
        )
    else:
        type_spec = types_by_name.get(port_type)
        if type_spec is None:
            raise RegistryError(f"{ctx} port {name!r} references unknown type {port_type!r}")
        if ephemeral and access == "write" and type_spec.has_cleanup:
            raise RegistryError(
                f"{ctx} write port {name!r} cannot be ephemeral because type "
                f"{port_type!r} has has_cleanup=True"
            )

    raw_ndim = obj.get("ndim")
    ndim: int | None = None
    if raw_ndim is not None:
        if kind not in _TENSOR_PORT_KINDS:
            raise RegistryError(
                f"{ctx} port {name!r} of non-tensor kind {kind!r} must not declare 'ndim'"
            )
        ndim = require_int(
            raw_ndim,
            context=f"{ctx} port {name!r} 'ndim'",
            min_value=1,
            max_value=2,
            error_cls=RegistryError,
        )

    raw_dims = obj.get("dims")
    dims: tuple[int | None, ...] | None = None
    if raw_dims is not None:
        if kind not in _TENSOR_PORT_KINDS:
            raise RegistryError(
                f"{ctx} port {name!r} of non-tensor kind {kind!r} must not declare 'dims'"
            )
        dim_list = require_list(
            raw_dims,
            context=f"{ctx} port {name!r} 'dims'",
            non_empty=True,
            error_cls=RegistryError,
        )
        if len(dim_list) not in (1, 2):
            raise RegistryError(
                f"{ctx} port {name!r} 'dims' must have rank 1 or 2, got length {len(dim_list)}"
            )
        parsed_dims: list[int | None] = []
        for idx, d in enumerate(dim_list):
            if d is None:
                parsed_dims.append(None)
            else:
                parsed_dims.append(
                    require_int(
                        d,
                        context=f"{ctx} port {name!r} dims[{idx}]",
                        min_value=1,
                        error_cls=RegistryError,
                    )
                )
        dims = tuple(parsed_dims)
        if ndim is not None and len(dims) != ndim:
            raise RegistryError(
                f"{ctx} port {name!r} declares ndim={ndim} but dims has length {len(dims)}"
            )

    return PortSpec(
        name=name,
        access=access,
        kind=kind,
        type=port_type,
        ndim=ndim,
        dims=dims,
        ephemeral=ephemeral,
    )


def _parse_method_spec(
    raw: Any,
    *,
    node_name: str,
    types_by_name: Mapping[str, TypeSpec],
) -> MethodSpec:
    obj = require_mapping(raw, context=f"node {node_name!r} method entry", error_cls=RegistryError)
    raw_kind = obj.get("kind")
    if not isinstance(raw_kind, str) or raw_kind not in _VALID_METHOD_KINDS:
        raise RegistryError(f"node {node_name!r} has invalid method kind {raw_kind!r}")
    kind: MethodKind = raw_kind  # type: ignore[assignment]

    name = require_str(
        obj.get("name"), context=f"node {node_name!r} method 'name'", error_cls=RegistryError
    )
    is_static = require_bool(
        obj.get("static", True),
        context=f"node {node_name!r} method {name!r} 'static'",
        error_cls=RegistryError,
    )
    if kind == "init" and not is_static:
        raise RegistryError(f"node {node_name!r} init method {name!r} must be static (static=True)")

    raw_ports = require_list(
        obj.get("ports", []),
        context=f"node {node_name!r} method {name!r} 'ports'",
        error_cls=RegistryError,
    )
    ports: list[PortSpec] = []
    seen_ports: dict[str, PortSpec] = {}
    for raw_port in raw_ports:
        port = _parse_port_spec(
            raw_port, node_name=node_name, method_name=name, types_by_name=types_by_name
        )
        prev_port = seen_ports.get(port.name)
        if prev_port is not None:
            if prev_port.access != port.access:
                raise RegistryError(
                    f"node {node_name!r} method {name!r} port {port.name!r} appears as both "
                    f"read and write"
                )
            raise RegistryError(
                f"duplicate port {port.name!r} in node {node_name!r} method {name!r}"
            )
        seen_ports[port.name] = port
        ports.append(port)

    param_ports = [p for p in ports if p.is_param]
    if kind == "init":
        if len(param_ports) > 1:
            raise RegistryError(
                f"node {node_name!r} init method {name!r} may declare at most 1 param port, "
                f"got {len(param_ports)}"
            )
    elif param_ports:
        raise RegistryError(
            f"node {node_name!r} non-init method {name!r} (kind={kind!r}) "
            f"must not declare param port {param_ports[0].name!r}"
        )

    raw_event_port = obj.get("event_port")
    event_port: str | None = None
    event_read_ports = [p for p in ports if p.access == "read" and p.kind in _EVENT_READ_PORT_KINDS]
    if kind == "event":
        if len(event_read_ports) != 1:
            raise RegistryError(
                f"node {node_name!r} event method {name!r} must declare exactly 1 event read "
                f"port, got {len(event_read_ports)}"
            )
        if raw_event_port is None:
            event_port = event_read_ports[0].name
        else:
            event_port = require_str(
                raw_event_port,
                context=f"node {node_name!r} event method {name!r} 'event_port'",
                error_cls=RegistryError,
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

    return MethodSpec(
        kind=kind,
        name=name,
        is_static=is_static,
        event_port=event_port,
        ports=tuple(ports),
    )


def _parse_node_spec(raw: Any, *, types_by_name: Mapping[str, TypeSpec]) -> NodeSpec:
    obj = require_mapping(raw, context="node entry", error_cls=RegistryError)
    name = require_str(obj.get("name"), context="node 'name'", error_cls=RegistryError)
    cpp_type = require_str(
        obj.get("cpp_type"), context=f"node {name!r} 'cpp_type'", error_cls=RegistryError
    )
    has_state = require_bool(
        obj.get("has_state", False), context=f"node {name!r} 'has_state'", error_cls=RegistryError
    )
    always_live = require_bool(
        obj.get("always_live", False),
        context=f"node {name!r} 'always_live'",
        error_cls=RegistryError,
    )
    ephemeral = require_bool(
        obj.get("ephemeral", False), context=f"node {name!r} 'ephemeral'", error_cls=RegistryError
    )
    has_cleanup = require_bool(
        obj.get("has_cleanup", False),
        context=f"node {name!r} 'has_cleanup'",
        error_cls=RegistryError,
    )
    doc = _optional_doc(obj, context=f"node {name!r}")

    if ephemeral and has_cleanup:
        raise RegistryError(f"node {name!r} cannot be both ephemeral=True and has_cleanup=True")

    raw_methods = require_list(
        obj.get("methods"),
        context=f"node {name!r} 'methods'",
        non_empty=True,
        error_cls=RegistryError,
    )
    methods: list[MethodSpec] = []
    seen_method_names: set[str] = set()
    seen_singleton_kinds: set[str] = set()
    seen_event_ports: set[str] = set()
    ports_by_name: dict[str, PortSpec] = {}
    init_param_port: PortSpec | None = None

    for raw_method in raw_methods:
        method = _parse_method_spec(raw_method, node_name=name, types_by_name=types_by_name)
        if not has_state and not method.is_static:
            raise RegistryError(
                f"stateless node {name!r} (has_state=False) method {method.name!r} "
                f"must be static (static=True)"
            )
        if ephemeral and method.kind == "cleanup":
            raise RegistryError(f"ephemeral node {name!r} must not declare a 'cleanup' method")
        if method.name in seen_method_names:
            raise RegistryError(f"duplicate method name {method.name!r} in node {name!r}")
        seen_method_names.add(method.name)

        if method.kind in ("init", "compute", "cleanup"):
            if method.kind in seen_singleton_kinds:
                raise RegistryError(f"node {name!r} declares multiple {method.kind!r} methods")
            seen_singleton_kinds.add(method.kind)
        elif method.event_port is not None:
            if method.event_port in seen_event_ports:
                raise RegistryError(
                    f"node {name!r} declares multiple event methods handling "
                    f"event_port {method.event_port!r}"
                )
            seen_event_ports.add(method.event_port)

        for port in method.ports:
            if port.is_param:
                init_param_port = port
            prev = ports_by_name.get(port.name)
            if prev is not None and prev != port:
                if prev.access != port.access:
                    raise RegistryError(
                        f"node {name!r} port {port.name!r} appears as both read and write"
                    )
                if prev.is_param or port.is_param:
                    raise RegistryError(
                        f"node {name!r} param port {port.name!r} collides with an input port"
                    )
                raise RegistryError(
                    f"node {name!r} port {port.name!r} has conflicting declarations across "
                    f"methods: {prev!r} vs {port!r}"
                )
            ports_by_name[port.name] = port

        methods.append(method)

    raw_params = obj.get("params")
    params = _parse_params_spec(raw_params, node_name=name) if raw_params is not None else None

    if params is not None and init_param_port is None:
        raise RegistryError(
            f"node {name!r} declares params without a corresponding param port in methods"
        )
    if params is None and init_param_port is not None:
        raise RegistryError(
            f"node {name!r} declares param port {init_param_port.name!r} without node.params"
        )
    if params is not None and init_param_port is not None and init_param_port.type != params.type:
        raise RegistryError(
            f"node {name!r} param port {init_param_port.name!r} type {init_param_port.type!r} "
            f"does not match node.params.type {params.type!r}"
        )

    raw_has_params = obj.get("has_params")
    if raw_has_params is not None:
        explicit = require_bool(
            raw_has_params, context=f"node {name!r} 'has_params'", error_cls=RegistryError
        )
        if explicit != (params is not None):
            raise RegistryError(
                f"node {name!r} sets has_params={explicit} which conflicts with declared params"
            )

    return NodeSpec(
        name=name,
        cpp_type=cpp_type,
        has_state=has_state,
        params=params,
        methods=tuple(methods),
        doc=doc,
        always_live=always_live,
        ephemeral=ephemeral,
        has_cleanup=has_cleanup,
    )


def _param_structural_signature(
    params: ParamsSpec,
) -> tuple[str, tuple[tuple[str, str], ...]]:
    return (params.type, tuple((f.name, f.type) for f in params.fields))


def load_registry_schema(source: Mapping[str, Any] | str | Path) -> RegistrySpec:
    """Parse and structurally validate a ``node_registry.json`` v2 payload."""
    data = load_strict_json_object(source, context="registry JSON", error_cls=RegistryError)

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

    try:
        fingerprint = hashlib.sha256(
            json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        ).hexdigest()
    except (TypeError, ValueError) as exc:
        raise RegistryError(f"registry payload is not valid JSON: {exc}") from exc

    raw_types = require_list(data.get("types"), context="registry 'types'", error_cls=RegistryError)
    types: list[TypeSpec] = []
    types_by_name: dict[str, TypeSpec] = {}
    types_by_cpp_type: dict[str, str] = {}
    for raw_type in raw_types:
        spec = _parse_type_spec(raw_type)
        if spec.name in types_by_name:
            raise RegistryError(f"duplicate type name {spec.name!r} in registry")
        prev_type = types_by_cpp_type.get(spec.cpp_type)
        if prev_type is not None:
            raise RegistryError(
                f"value types {prev_type!r} and {spec.name!r} share C++ type {spec.cpp_type!r}"
            )
        types_by_name[spec.name] = spec
        types_by_cpp_type[spec.cpp_type] = spec.name
        types.append(spec)

    _validate_struct_types(types_by_name)

    raw_nodes = require_list(data.get("nodes"), context="registry 'nodes'", error_cls=RegistryError)
    nodes: list[NodeSpec] = []
    seen_nodes: set[str] = set()
    params_by_cpp_type: dict[str, tuple[str, ParamsSpec]] = {}
    for raw_node in raw_nodes:
        node = _parse_node_spec(raw_node, types_by_name=types_by_name)
        if node.name in seen_nodes:
            raise RegistryError(f"duplicate node name {node.name!r} in registry")
        seen_nodes.add(node.name)
        if node.params is not None:
            prev_param = params_by_cpp_type.get(node.params.cpp_type)
            if prev_param is not None:
                prev_node_name, prev_spec = prev_param
                if _param_structural_signature(prev_spec) != _param_structural_signature(
                    node.params
                ):
                    raise RegistryError(
                        f"nodes {prev_node_name!r} and {node.name!r} declare conflicting "
                        f"parameter schemas for C++ type {node.params.cpp_type!r}"
                    )
            else:
                params_by_cpp_type[node.params.cpp_type] = (node.name, node.params)
        nodes.append(node)

    return RegistrySpec(
        schema_version=schema_version,
        types=tuple(types),
        nodes=tuple(nodes),
        fingerprint=fingerprint,
    )
