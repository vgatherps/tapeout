"""Canonical neutral v2 node_registry.json schema model and structural validator."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import (
    AliasChoices,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    ValidationError,
    model_validator,
)

from tapeout.registry._json import checked_finite_float, load_strict_json_object

# ===== Schema Constants & Type Aliases =====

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
_VALID_WRITE_PORT_KINDS: frozenset[str] = frozenset({"scalar", "tensor", "event", "event_tensor"})
_TENSOR_PORT_KINDS: frozenset[str] = frozenset(
    {"tensor", "aggregate_tensor", "event_tensor_payload", "event_tensor"}
)
_EVENT_PORT_KINDS: frozenset[str] = frozenset(
    {"event_payload", "event_tensor_payload", "event", "event_tensor"}
)
_EVENT_READ_PORT_KINDS: frozenset[str] = frozenset({"event_payload", "event_tensor_payload"})
_AGGREGATE_PORT_KINDS: frozenset[str] = frozenset({"aggregate_scalar", "aggregate_tensor"})

_SCHEMA_CFG = ConfigDict(frozen=True, strict=True, extra="ignore", populate_by_name=True)


def _list_to_tuple(value: Any) -> Any:
    """Allow JSON lists to populate immutable tuple fields under Pydantic strict mode."""
    return tuple(value) if isinstance(value, list) else value


def _null_or_list_to_tuple(value: Any) -> Any:
    if value is None:
        return ()
    return tuple(value) if isinstance(value, list) else value


type _Seq[T] = Annotated[tuple[T, ...], BeforeValidator(_list_to_tuple)]
type _OptSeq[T] = Annotated[tuple[T, ...], BeforeValidator(_null_or_list_to_tuple)]
type _NonEmptyStr = Annotated[str, Field(min_length=1)]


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


# ===== Shared Semantic Validators =====


def _validate_cpp_header(header: str | None, *, context: str) -> None:
    if header is None:
        return
    if any(
        part in (".", "..") or not re.fullmatch(r"[a-zA-Z0-9_.+-]+", part)
        for part in header.split("/")
    ):
        raise ValueError(f"{context}: invalid cpp_header {header!r}")


def _validate_param_type_name(type_name: str, *, context: str, allow_struct: bool) -> None:
    if type_name in SCALAR_PARAM_TYPES:
        return
    if type_name == "struct":
        if allow_struct:
            return
        raise ValueError(f"{context} does not allow nested 'struct' parameter type")
    raise ValueError(f"{context} has unsupported parameter type {type_name!r}")


def _validate_bound_scalar(value: Any, *, type_name: str, context: str) -> None:
    if type_name in ("f64", "f32"):
        checked_finite_float(
            value, context=context, max_abs=F32_MAX if type_name == "f32" else None
        )
    elif type_name in ("i64", "u64"):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{context} must be an integer, got {value!r}")
        lo, hi = (I64_MIN, I64_MAX) if type_name == "i64" else (0, U64_MAX)
        if not (lo <= value <= hi):
            raise ValueError(f"{context} out of {type_name} range [{lo}, {hi}]: {value!r}")
    elif type_name == "bool":
        if not isinstance(value, bool):
            raise ValueError(f"{context} must be a bool, got {value!r}")
    elif type_name == "string":
        if not isinstance(value, str):
            raise ValueError(f"{context} must be a string, got {value!r}")
    else:
        raise ValueError(f"{context} is not supported for parameter type {type_name!r}")


def _validate_param_bounds(bounds: ParamBounds | None, *, type_name: str, context: str) -> None:
    if bounds is None:
        return
    if type_name not in SCALAR_PARAM_TYPES:
        raise ValueError(
            f"{context} is only supported on scalar parameter types, not {type_name!r}"
        )
    for key in ("min_inc", "min_exc", "max_inc", "max_exc"):
        val = getattr(bounds, key)
        if val is not None:
            if type_name not in NUMERIC_PARAM_TYPES:
                raise ValueError(
                    f"{context}.{key} is only supported on numeric types, not {type_name!r}"
                )
            _validate_bound_scalar(val, type_name=type_name, context=f"{context}.{key}")
    if bounds.non_empty and type_name != "string":
        raise ValueError(f"{context}.non_empty is only supported on 'string', not {type_name!r}")
    if bounds.allowed_values is not None:
        for item in bounds.allowed_values:
            _validate_bound_scalar(item, type_name=type_name, context=f"{context}.allowed_values")


# ===== Public Immutable Pydantic v2 Schema Model =====


class TypeFieldSpec(BaseModel):
    """Single named field of a struct value type."""

    model_config = _SCHEMA_CFG
    name: _NonEmptyStr
    type: _NonEmptyStr


class TypeSpec(BaseModel):
    """Registered C++ value type declaration."""

    model_config = _SCHEMA_CFG
    name: _NonEmptyStr
    cpp_type: _NonEmptyStr
    kind: TypeKind
    fields: _OptSeq[TypeFieldSpec] = ()
    doc: str | None = None
    has_cleanup: bool = False
    cpp_header: str | None = None
    copy_assignable: bool = True

    @property
    def python_name(self) -> str:
        return unqualified_cpp_name(self.name)

    @model_validator(mode="after")
    def _check_type(self) -> TypeSpec:
        _validate_cpp_header(self.cpp_header, context=f"type {self.name!r}")
        if self.kind != "struct":
            if self.fields:
                raise ValueError(
                    f"non-struct type {self.name!r} (kind={self.kind!r}) must not declare fields"
                )
            return self
        if not self.fields:
            raise ValueError(f"struct type {self.name!r} 'fields' must be a non-empty list")
        seen: set[str] = set()
        for f in self.fields:
            if f.name in seen:
                raise ValueError(f"duplicate field {f.name!r} in struct type {self.name!r}")
            seen.add(f.name)
        return self


class ParamBounds(BaseModel):
    """Typed scalar parameter constraint metadata."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    min_inc: int | float | None = None
    min_exc: int | float | None = None
    max_inc: int | float | None = None
    max_exc: int | float | None = None
    non_empty: bool = False
    allowed_values: _Seq[ParamBoundScalar] | None = None


class ParamFieldSpec(BaseModel):
    """Single named scalar field of a flat parameter struct."""

    model_config = _SCHEMA_CFG
    name: _NonEmptyStr
    type: _NonEmptyStr
    doc: str | None = None
    bounds: ParamBounds | None = None

    @model_validator(mode="before")
    @classmethod
    def _reject_default_and_nested_fields(cls, data: Any) -> Any:
        if isinstance(data, Mapping):
            fname = data.get("name", "<unknown>")
            if "default" in data:
                raise ValueError(
                    f"param field {fname!r} must not declare 'default' "
                    f"(all parameter struct fields are required)"
                )
            if data.get("fields"):
                raise ValueError(f"param field {fname!r} of scalar type must not declare fields")
        return data

    @model_validator(mode="after")
    def _check_field(self) -> ParamFieldSpec:
        _validate_param_type_name(
            self.type, context=f"param field {self.name!r}", allow_struct=False
        )
        return self


class ParamsSpec(BaseModel):
    """Parameter declaration for a node's ``init`` ``Param`` port."""

    model_config = _SCHEMA_CFG
    cpp_type: _NonEmptyStr
    type: _NonEmptyStr
    fields: _OptSeq[ParamFieldSpec] = ()
    bounds: ParamBounds | None = None
    cpp_header: str | None = None

    @property
    def is_struct(self) -> bool:
        return self.type == "struct"

    @property
    def python_struct_name(self) -> str:
        return unqualified_cpp_name(self.cpp_type)

    @model_validator(mode="before")
    @classmethod
    def _reject_default(cls, data: Any) -> Any:
        if isinstance(data, Mapping) and "default" in data:
            raise ValueError("params must not declare 'default'")
        return data

    @model_validator(mode="after")
    def _check_params(self) -> ParamsSpec:
        ctx = f"params {self.cpp_type!r}"
        _validate_param_type_name(self.type, context=ctx, allow_struct=True)
        _validate_cpp_header(self.cpp_header, context=ctx)
        if self.type != "struct":
            if self.fields:
                raise ValueError(f"{ctx} of non-struct type {self.type!r} must not declare fields")
            if self.cpp_header is not None:
                raise ValueError(f"{ctx}: scalar params must not declare cpp_header")
            return self
        if not self.fields:
            raise ValueError(f"{ctx} of type 'struct' 'fields' must be a non-empty list")
        seen: set[str] = set()
        for f in self.fields:
            if f.name in seen:
                raise ValueError(f"duplicate param field {f.name!r} in {ctx}")
            seen.add(f.name)
        return self


class PortSpec(BaseModel):
    """Single method port declaration."""

    model_config = _SCHEMA_CFG
    name: _NonEmptyStr
    access: PortAccess
    kind: PortKind
    type: _NonEmptyStr
    ndim: int | None = None
    dims: _Seq[int | None] | None = None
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

    @model_validator(mode="after")
    def _check_port(self) -> PortSpec:
        valid_kinds = _VALID_READ_PORT_KINDS if self.access == "read" else _VALID_WRITE_PORT_KINDS
        if self.kind not in valid_kinds:
            raise ValueError(
                f"port {self.name!r} has invalid kind {self.kind!r} for access={self.access!r}"
            )
        if self.is_param:
            _validate_param_type_name(
                self.type, context=f"param port {self.name!r}", allow_struct=True
            )
            if self.ephemeral:
                raise ValueError(f"param port {self.name!r} cannot be ephemeral")
        elif self.ephemeral and (self.access != "write" or self.is_event):
            raise ValueError(
                f"port {self.name!r} cannot be ephemeral (only non-event write ports)"
            )

        # Tensor rank / dims constraints
        if self.ndim is not None:
            if not self.is_tensor:
                raise ValueError(f"non-tensor port {self.name!r} must not declare 'ndim'")
            if not (1 <= self.ndim <= 2):
                raise ValueError(
                    f"port {self.name!r} 'ndim' must be >= 1 and <= 2, got {self.ndim}"
                )
        if self.dims is not None:
            if not self.is_tensor:
                raise ValueError(f"non-tensor port {self.name!r} must not declare 'dims'")
            if len(self.dims) not in (1, 2):
                raise ValueError(f"port {self.name!r} 'dims' must have rank 1 or 2")
            for idx, dim in enumerate(self.dims):
                if dim is not None and dim < 1:
                    raise ValueError(f"port {self.name!r} dims[{idx}] must be >= 1, got {dim!r}")
            if self.ndim is not None and len(self.dims) != self.ndim:
                raise ValueError(
                    f"port {self.name!r} declares ndim={self.ndim} but dims has length "
                    f"{len(self.dims)}"
                )
        return self


class MethodSpec(BaseModel):
    """Single node method declaration (``init``, ``compute``, ``event``, or ``cleanup``)."""

    model_config = _SCHEMA_CFG
    kind: MethodKind
    name: _NonEmptyStr
    is_static: bool = Field(default=True, validation_alias=AliasChoices("static", "is_static"))
    event_port: str | None = None
    ports: _Seq[PortSpec] = ()

    @model_validator(mode="after")
    def _check_method(self) -> MethodSpec:
        if self.kind == "init" and not self.is_static:
            raise ValueError(f"init method {self.name!r} must be static (static=True)")

        # 1. Reject duplicate or read+write ports within a single method.
        seen: dict[str, PortSpec] = {}
        for port in self.ports:
            prev = seen.get(port.name)
            if prev is not None:
                if prev.access != port.access:
                    raise ValueError(
                        f"method {self.name!r} port {port.name!r} appears as both read and write"
                    )
                raise ValueError(f"duplicate port {port.name!r} in method {self.name!r}")
            seen[port.name] = port

        # 2. Enforce init-only param port rule.
        param_ports = [p for p in self.ports if p.is_param]
        if self.kind == "init":
            if len(param_ports) > 1:
                raise ValueError(f"init method {self.name!r} may declare at most 1 param port")
        elif param_ports:
            raise ValueError(
                f"non-init method {self.name!r} must not declare param port {param_ports[0].name!r}"
            )

        # 3. Enforce event_port / event-read-port alignment (defaulting event_port if omitted).
        event_reads = [
            p for p in self.ports if p.access == "read" and p.kind in _EVENT_READ_PORT_KINDS
        ]
        if self.kind == "event":
            if len(event_reads) != 1:
                raise ValueError(
                    f"event method {self.name!r} must declare exactly 1 event read port, "
                    f"got {len(event_reads)}"
                )
            if self.event_port is None:
                object.__setattr__(self, "event_port", event_reads[0].name)
            elif self.event_port != event_reads[0].name:
                raise ValueError(
                    f"event method {self.name!r} event_port {self.event_port!r} "
                    f"must match its event read port {event_reads[0].name!r}"
                )
        else:
            if self.event_port is not None:
                raise ValueError(f"non-event method {self.name!r} must not declare 'event_port'")
            if event_reads:
                raise ValueError(
                    f"non-event method {self.name!r} must not declare event read port "
                    f"{event_reads[0].name!r}"
                )
        return self


class NodeSpec(BaseModel):
    """Registered C++ node declaration."""

    model_config = _SCHEMA_CFG
    name: _NonEmptyStr
    cpp_type: _NonEmptyStr
    has_state: bool = False
    params: ParamsSpec | None = None
    methods: _Seq[MethodSpec]
    doc: str | None = None
    always_live: bool = False
    ephemeral: bool = False
    has_cleanup: bool = False
    cpp_header: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _check_has_params_flag(cls, data: Any) -> Any:
        if isinstance(data, Mapping) and "has_params" in data and data["has_params"] is not None:
            raw_flag = data["has_params"]
            if not isinstance(raw_flag, bool):
                raise ValueError(f"node {data.get('name')!r} 'has_params' must be a bool")
            if raw_flag != (data.get("params") is not None):
                raise ValueError(
                    f"node {data.get('name')!r} sets has_params={raw_flag} "
                    f"which conflicts with declared params"
                )
        return data

    @model_validator(mode="after")
    def _check_node(self) -> NodeSpec:
        _validate_cpp_header(self.cpp_header, context=f"node {self.name!r}")
        if self.ephemeral and self.has_cleanup:
            raise ValueError(
                f"node {self.name!r} cannot be both ephemeral=True and has_cleanup=True"
            )
        if not self.methods:
            raise ValueError(f"node {self.name!r} 'methods' must be a non-empty list")

        # 1. Validate method uniqueness, staticness, singletons, and cross-method port consistency.
        seen_names: set[str] = set()
        seen_singletons: set[str] = set()
        seen_event_ports: set[str] = set()
        ports_by_name: dict[str, PortSpec] = {}
        init_param: PortSpec | None = None

        for m in self.methods:
            if not self.has_state and not m.is_static:
                raise ValueError(
                    f"stateless node {self.name!r} method {m.name!r} must be static (static=True)"
                )
            if self.ephemeral and m.kind == "cleanup":
                raise ValueError(f"ephemeral node {self.name!r} must not declare 'cleanup'")
            if m.name in seen_names:
                raise ValueError(f"duplicate method name {m.name!r} in node {self.name!r}")
            seen_names.add(m.name)
            if m.kind in ("init", "compute", "cleanup"):
                if m.kind in seen_singletons:
                    raise ValueError(f"node {self.name!r} declares multiple {m.kind!r} methods")
                seen_singletons.add(m.kind)
            elif m.event_port is not None:
                if m.event_port in seen_event_ports:
                    raise ValueError(
                        f"node {self.name!r} declares multiple handlers for {m.event_port!r}"
                    )
                seen_event_ports.add(m.event_port)

            for p in m.ports:
                if p.is_param:
                    init_param = p
                prev = ports_by_name.get(p.name)
                if prev is not None:
                    if prev != p:
                        if prev.access != p.access:
                            raise ValueError(
                                f"node {self.name!r} port {p.name!r} appears as both read and write"
                            )
                        if prev.is_param or p.is_param:
                            raise ValueError(
                                f"node {self.name!r} param port {p.name!r} "
                                f"collides with an input port"
                            )
                        raise ValueError(
                            f"node {self.name!r} port {p.name!r} conflicts across methods"
                        )
                    if p.ephemeral:
                        raise ValueError(
                            f"node {self.name!r} port {p.name!r}: "
                            f"ephemeral output has only one writer"
                        )
                ports_by_name[p.name] = p

        # 2. Enforce params <-> init param port agreement and validate param bounds with node name.
        if self.params is not None:
            _validate_param_bounds(
                self.params.bounds,
                type_name=self.params.type,
                context=f"node {self.name!r} 'params' 'bounds'",
            )
            for pf in self.params.fields:
                _validate_param_bounds(
                    pf.bounds,
                    type_name=pf.type,
                    context=f"node {self.name!r} 'params' field {pf.name!r} 'bounds'",
                )
        if self.params is not None and init_param is None:
            raise ValueError(
                f"node {self.name!r} declares params without a corresponding param port in methods"
            )
        if self.params is None and init_param is not None:
            raise ValueError(
                f"node {self.name!r} declares param port {init_param.name!r} without node.params"
            )
        if (
            self.params is not None
            and init_param is not None
            and init_param.type != self.params.type
        ):
            raise ValueError(
                f"node {self.name!r} param port {init_param.name!r} type {init_param.type!r} "
                f"does not match node.params.type {self.params.type!r}"
            )
        return self


class RegistrySpec(BaseModel):
    """Canonical validated v2 registry model shared by codegen and prep."""

    model_config = _SCHEMA_CFG
    schema_version: Literal[2]
    types: _Seq[TypeSpec]
    nodes: _Seq[NodeSpec]
    fingerprint: str = ""

    def type_map(self) -> dict[str, TypeSpec]:
        return {t.name: t for t in self.types}

    @model_validator(mode="after")
    def _check_cross_references(self) -> RegistrySpec:
        # 1. Verify unique type names and unique C++ types, plus acyclic struct references.
        types_by_name: dict[str, TypeSpec] = {}
        types_by_cpp: dict[str, str] = {}
        for spec in self.types:
            if spec.name in types_by_name:
                raise ValueError(f"duplicate type name {spec.name!r} in registry")
            if (prev := types_by_cpp.get(spec.cpp_type)) is not None:
                raise ValueError(
                    f"value types {prev!r} and {spec.name!r} share C++ type {spec.cpp_type!r}"
                )
            types_by_name[spec.name] = spec
            types_by_cpp[spec.cpp_type] = spec.name
        _validate_struct_types(types_by_name)

        # 2. Verify unique node names, port type references, and cross-node param agreement.
        seen_nodes: set[str] = set()
        params_by_cpp: dict[str, tuple[str, ParamsSpec]] = {}
        for node in self.nodes:
            if node.name in seen_nodes:
                raise ValueError(f"duplicate node name {node.name!r} in registry")
            seen_nodes.add(node.name)
            for method in node.methods:
                for port in method.ports:
                    if port.is_param:
                        continue
                    type_spec = types_by_name.get(port.type)
                    if type_spec is None:
                        raise ValueError(
                            f"node {node.name!r} port {port.name!r} references unknown type "
                            f"{port.type!r}"
                        )
                    if port.ephemeral and not type_spec.copy_assignable:
                        raise ValueError(
                            f"node {node.name!r} ephemeral output {port.name!r} requires "
                            f"copy-assignable type {port.type!r}"
                        )
                    if port.ephemeral and type_spec.has_cleanup:
                        raise ValueError(
                            f"node {node.name!r} write port {port.name!r} cannot be ephemeral "
                            f"because type {port.type!r} has has_cleanup=True"
                        )
            if node.params is not None:
                sig = (node.params.type, tuple((f.name, f.type) for f in node.params.fields))
                prev_entry = params_by_cpp.get(node.params.cpp_type)
                if prev_entry is not None:
                    prev_node, prev_spec = prev_entry
                    prev_sig = (prev_spec.type, tuple((f.name, f.type) for f in prev_spec.fields))
                    if prev_sig != sig:
                        raise ValueError(
                            f"nodes {prev_node!r} and {node.name!r} declare conflicting "
                            f"parameter schemas for C++ type {node.params.cpp_type!r}"
                        )
                else:
                    params_by_cpp[node.params.cpp_type] = (node.name, node.params)
        return self


def _validate_struct_types(types_by_name: Mapping[str, TypeSpec]) -> None:
    """Verify struct field references exist and struct type dependencies are acyclic."""
    for spec in types_by_name.values():
        for field in spec.fields:
            if field.type not in types_by_name:
                raise ValueError(
                    f"struct type {spec.name!r} field {field.name!r} references "
                    f"unknown type {field.type!r}"
                )

    # Iterative 3-color DFS (0=unvisited, 1=visiting, 2=done).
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
            if types_by_name[next_name].kind != "struct":
                continue
            next_color = color.get(next_name, 0)
            if next_color == 1:
                raise ValueError(
                    f"cyclic struct definition detected involving {cur_name!r} -> {next_name!r}"
                )
            if next_color == 0:
                color[next_name] = 1
                stack.append((next_name, 0))


# ===== Public Entrypoint =====


def load_registry_schema(source: Mapping[str, Any] | str | Path) -> RegistrySpec:
    """Parse and structurally validate a ``node_registry.json`` v2 payload."""
    data = load_strict_json_object(source, context="registry JSON", error_cls=RegistryError)
    try:
        fingerprint = hashlib.sha256(
            json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        ).hexdigest()
    except (TypeError, ValueError) as exc:
        raise RegistryError(f"registry payload is not valid JSON: {exc}") from exc

    try:
        return RegistrySpec.model_validate({**data, "fingerprint": fingerprint})
    except ValidationError as exc:
        raise RegistryError(f"invalid registry schema: {exc}") from exc
