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
    PlainSerializer,
    ValidationError,
    model_validator,
)

from tapeout.registry._json import load_strict_json_object
from tapeout.registry.structural import (
    F32_MAX as F32_MAX,
)
from tapeout.registry.structural import (
    I64_MAX as I64_MAX,
)
from tapeout.registry.structural import (
    I64_MIN as I64_MIN,
)
from tapeout.registry.structural import (
    U64_MAX as U64_MAX,
)
from tapeout.registry.structural import (
    StructuralScalar,
    StructuralStruct,
    StructuralValue,
    coerce_scalar_raw,
    structural_value_from_wire,
)

# ===== Schema Constants & Type Aliases =====

SUPPORTED_SCHEMA_VERSION = 2

SCALAR_PARAM_TYPES: frozenset[str] = frozenset({"f64", "f32", "i64", "u64", "bool", "string"})
NTTP_SCALAR_TYPES: frozenset[str] = frozenset({"f64", "f32", "i64", "u64", "bool"})
NUMERIC_PARAM_TYPES: frozenset[str] = frozenset({"f64", "f32", "i64", "u64"})

type TypeKind = Literal["builtin", "struct", "opaque"]
type NttpSource = Literal["explicit", "inferred"]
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

# Known built-in / standard-library C++ scalar spellings mapped to their Tapeout param type
# (or None when unsupported by Tapeout). Custom typedef aliases (e.g. "Start") are omitted
# here and checked at C++ compile time via static_assert against the live header.
_KNOWN_CPP_SCALAR_TYPES: dict[str, str | None] = {
    "double": "f64",
    "float": "f32",
    "bool": "bool",
    "int64_t": "i64",
    "std::int64_t": "i64",
    "uint64_t": "u64",
    "std::uint64_t": "u64",
    "size_t": "u64",
    "std::size_t": "u64",
    "std::string": "string",
    "int": None,
    "unsigned": None,
    "unsigned int": None,
    "short": None,
    "unsigned short": None,
    "long": None,
    "unsigned long": None,
    "long long": None,
    "unsigned long long": None,
    "long double": None,
    "char": None,
    "signed char": None,
    "unsigned char": None,
    "int8_t": None,
    "std::int8_t": None,
    "uint8_t": None,
    "std::uint8_t": None,
    "int16_t": None,
    "std::int16_t": None,
    "uint16_t": None,
    "std::uint16_t": None,
    "int32_t": None,
    "std::int32_t": None,
    "uint32_t": None,
    "std::uint32_t": None,
}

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

_SCHEMA_CFG = ConfigDict(frozen=True, strict=True, extra="forbid", populate_by_name=True)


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


def _validate_scalar_cpp_type_consistency(
    type_name: str, cpp_type_str: str, *, context: str
) -> None:
    normalized = " ".join(cpp_type_str.strip().removeprefix("::").split())
    if normalized in _KNOWN_CPP_SCALAR_TYPES:
        expected = _KNOWN_CPP_SCALAR_TYPES[normalized]
        if expected != type_name:
            raise ValueError(
                f"{context}: cpp_type {cpp_type_str!r} is incompatible with declared type "
                f"{type_name!r}"
            )


def _validate_bound_scalar(value: Any, *, type_name: str, context: str) -> int | float | bool | str:
    if type_name in NTTP_SCALAR_TYPES:
        return coerce_scalar_raw(value, type_name, context=context)
    if type_name == "string":
        if not isinstance(value, str):
            raise ValueError(f"{context} must be a string, got {value!r}")
        return value
    raise ValueError(f"{context} is not supported for parameter type {type_name!r}")


def _validate_param_bounds(
    bounds: ParamBounds | None, *, type_name: str, context: str
) -> ParamBounds | None:
    if bounds is None:
        return None
    if type_name not in SCALAR_PARAM_TYPES:
        raise ValueError(
            f"{context} is only supported on scalar parameter types, not {type_name!r}"
        )
    updates: dict[str, Any] = {}
    for key in ("min_inc", "min_exc", "max_inc", "max_exc"):
        val = getattr(bounds, key)
        if val is not None:
            if type_name not in NUMERIC_PARAM_TYPES:
                raise ValueError(
                    f"{context}.{key} is only supported on numeric types, not {type_name!r}"
                )
            norm = _validate_bound_scalar(val, type_name=type_name, context=f"{context}.{key}")
            if type(norm) is not type(val) or norm != val:
                updates[key] = norm
    if bounds.non_empty and type_name != "string":
        raise ValueError(f"{context}.non_empty is only supported on 'string', not {type_name!r}")
    if bounds.allowed_values is not None:
        norm_allowed = tuple(
            _validate_bound_scalar(item, type_name=type_name, context=f"{context}.allowed_values")
            for item in bounds.allowed_values
        )
        if any(
            type(a) is not type(b) or a != b
            for a, b in zip(norm_allowed, bounds.allowed_values, strict=True)
        ):
            updates["allowed_values"] = norm_allowed
    return bounds.model_copy(update=updates) if updates else bounds


def check_value_against_bounds(
    value: int | float | bool | str,
    bounds: ParamBounds | None,
    *,
    context: str,
) -> None:
    """Enforce declared ``ParamBounds`` constraints on a validated scalar value."""
    if bounds is None:
        return
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if bounds.min_inc is not None and value < bounds.min_inc:
            raise ValueError(f"{context}={value!r} violates min_inc={bounds.min_inc!r}")
        if bounds.min_exc is not None and value <= bounds.min_exc:
            raise ValueError(f"{context}={value!r} violates min_exc={bounds.min_exc!r}")
        if bounds.max_inc is not None and value > bounds.max_inc:
            raise ValueError(f"{context}={value!r} violates max_inc={bounds.max_inc!r}")
        if bounds.max_exc is not None and value >= bounds.max_exc:
            raise ValueError(f"{context}={value!r} violates max_exc={bounds.max_exc!r}")
    if bounds.non_empty and isinstance(value, str) and not value:
        raise ValueError(f"{context} must be non-empty")
    if bounds.allowed_values is not None and not any(
        type(value) is type(allowed) and value == allowed for allowed in bounds.allowed_values
    ):
        raise ValueError(
            f"{context}={value!r} is not in allowed_values {list(bounds.allowed_values)!r}"
        )


# ===== Public Immutable Pydantic v2 Schema Model =====


class TypeFieldSpec(BaseModel):
    """Single named field of a struct value type."""

    model_config = _SCHEMA_CFG
    name: _NonEmptyStr
    type: _NonEmptyStr


class TypeArgParam(BaseModel):
    """Port template argument referencing a declared node template parameter."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    kind: Literal["parameter"] = "parameter"
    value: _NonEmptyStr


def _parse_structural_literal(raw: Any) -> StructuralValue:
    if isinstance(raw, (StructuralScalar, StructuralStruct)):
        return raw
    return structural_value_from_wire(raw, context="type_arg literal")


def _serialize_structural_literal(val: StructuralValue) -> dict[str, Any]:
    return val.to_wire()


_TaggedStructuralField = Annotated[
    StructuralScalar | StructuralStruct,
    BeforeValidator(_parse_structural_literal),
    PlainSerializer(_serialize_structural_literal, return_type=dict[str, Any]),
]


class TypeArgLiteral(BaseModel):
    """Port template argument bound to a fixed concrete structural literal."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    kind: Literal["literal"] = "literal"
    value: _TaggedStructuralField


TypeArgSpec = Annotated[TypeArgParam | TypeArgLiteral, Field(discriminator="kind")]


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
    cpp_type: _NonEmptyStr | None = None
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
        ctx = f"param field {self.name!r}"
        _validate_param_type_name(self.type, context=ctx, allow_struct=False)
        if self.cpp_type is not None:
            _validate_scalar_cpp_type_consistency(self.type, self.cpp_type, context=ctx)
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
            _validate_scalar_cpp_type_consistency(self.type, self.cpp_type, context=ctx)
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


class NttpParamSpec(ParamsSpec):
    """Named C++20 non-type template parameter declared on a templated C++ node or value type."""

    name: _NonEmptyStr
    source: NttpSource | None = None

    @model_validator(mode="after")
    def _check_nttp_types(self) -> NttpParamSpec:
        ctx = f"nttp_param {self.name!r} ({self.cpp_type!r})"
        if self.type != "struct":
            if self.type not in NTTP_SCALAR_TYPES:
                raise ValueError(
                    f"{ctx}: unsupported NTTP scalar type {self.type!r} "
                    f"(allowed: {sorted(NTTP_SCALAR_TYPES)})"
                )
            return self
        for f in self.fields:
            if f.type not in NTTP_SCALAR_TYPES:
                raise ValueError(
                    f"{ctx} field {f.name!r}: unsupported NTTP scalar type {f.type!r} "
                    f"(allowed: {sorted(NTTP_SCALAR_TYPES)})"
                )
            if f.cpp_type is None:
                raise ValueError(
                    f"{ctx} field {f.name!r}: NTTP struct field must declare 'cpp_type'"
                )
        return self


class TypeSpec(BaseModel):
    """Registered C++ value type declaration (concrete or parameterized family)."""

    model_config = _SCHEMA_CFG
    name: _NonEmptyStr
    cpp_type: _NonEmptyStr
    kind: TypeKind
    fields: _OptSeq[TypeFieldSpec] = ()
    nttp_params: _OptSeq[NttpParamSpec] = ()
    doc: str | None = None
    has_cleanup: bool = False
    cpp_header: str | None = None
    copy_assignable: bool = True

    @property
    def python_name(self) -> str:
        return unqualified_cpp_name(self.name)

    @property
    def is_parameterized(self) -> bool:
        return bool(self.nttp_params)

    @model_validator(mode="after")
    def _check_type(self) -> TypeSpec:
        _validate_cpp_header(self.cpp_header, context=f"type {self.name!r}")
        if self.nttp_params:
            if self.kind == "struct" or self.fields:
                raise ValueError(
                    f"parameterized value type {self.name!r} cannot be a struct type with "
                    f"projected fields"
                )
            seen_nttp: set[str] = set()
            normalized_nttp: list[NttpParamSpec] = []
            for np_spec in self.nttp_params:
                if np_spec.name in seen_nttp:
                    raise ValueError(
                        f"type {self.name!r} declares duplicate nttp_param {np_spec.name!r}"
                    )
                if np_spec.source == "inferred":
                    raise ValueError(
                        f"value type {self.name!r} nttp_param {np_spec.name!r} cannot have "
                        f"source='inferred'"
                    )
                seen_nttp.add(np_spec.name)
                norm_bounds = _validate_param_bounds(
                    np_spec.bounds,
                    type_name=np_spec.type,
                    context=f"type {self.name!r} 'nttp_params' {np_spec.name!r} 'bounds'",
                )
                norm_fields: list[ParamFieldSpec] = []
                fields_changed = False
                for pf in np_spec.fields:
                    pf_bounds = _validate_param_bounds(
                        pf.bounds,
                        type_name=pf.type,
                        context=(
                            f"type {self.name!r} 'nttp_params' {np_spec.name!r} "
                            f"field {pf.name!r} 'bounds'"
                        ),
                    )
                    if pf_bounds is not pf.bounds:
                        fields_changed = True
                        norm_fields.append(pf.model_copy(update={"bounds": pf_bounds}))
                    else:
                        norm_fields.append(pf)
                np_updates: dict[str, Any] = {}
                if np_spec.source != "explicit":
                    np_updates["source"] = "explicit"
                if norm_bounds is not np_spec.bounds:
                    np_updates["bounds"] = norm_bounds
                if fields_changed:
                    np_updates["fields"] = tuple(norm_fields)
                normalized_nttp.append(
                    np_spec.model_copy(update=np_updates) if np_updates else np_spec
                )
            object.__setattr__(self, "nttp_params", tuple(normalized_nttp))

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


class PortSpec(BaseModel):
    """Single method port declaration."""

    model_config = _SCHEMA_CFG
    name: _NonEmptyStr
    access: PortAccess
    kind: PortKind
    type: _NonEmptyStr
    type_args: _OptSeq[TypeArgSpec] = ()
    ndim: int | None = None
    dims: _Seq[int | str | None] | None = None
    ephemeral: bool = False
    immutable: bool = False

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
            if self.type_args:
                raise ValueError(f"param port {self.name!r} must not declare 'type_args'")
            if self.ephemeral:
                raise ValueError(f"param port {self.name!r} cannot be ephemeral")
            if self.immutable:
                raise ValueError(f"param port {self.name!r} cannot be immutable")
        elif self.ephemeral and (self.access != "write" or self.is_event):
            raise ValueError(
                f"port {self.name!r} cannot be ephemeral (only non-event write ports)"
            )
        elif self.immutable:
            if self.access != "write" or self.kind != "scalar":
                raise ValueError(
                    f"port {self.name!r} cannot be immutable (only scalar write ports)"
                )
            if self.ephemeral:
                raise ValueError(f"port {self.name!r} cannot be both ephemeral and immutable")

        # Tensor rank / dims constraints (dims may be int >= 1, symbolic str, or None)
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
                if isinstance(dim, str):
                    if not dim:
                        raise ValueError(f"port {self.name!r} dims[{idx}] symbolic name is empty")
                elif dim is not None and dim < 1:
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
    nttp_params: _OptSeq[NttpParamSpec] = ()
    methods: _Seq[MethodSpec]
    doc: str | None = None
    always_live: bool = False
    ephemeral: bool = False
    has_cleanup: bool = False
    cpp_header: str | None = None

    @property
    def has_immutable_outputs(self) -> bool:
        return any(p.immutable for m in self.methods for p in m.ports)

    def nttp_param_map(self) -> dict[str, NttpParamSpec]:
        return {np.name: np for np in self.nttp_params}

    def explicit_nttp_params(self) -> tuple[NttpParamSpec, ...]:
        return tuple(np for np in self.nttp_params if np.source != "inferred")

    def inferred_nttp_params(self) -> tuple[NttpParamSpec, ...]:
        return tuple(np for np in self.nttp_params if np.source == "inferred")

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
        has_immutable = False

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

            method_immutable = any(p.immutable for p in m.ports)
            if method_immutable:
                if m.kind != "init":
                    raise ValueError(
                        f"node {self.name!r} method {m.name!r}: "
                        f"immutable outputs are only allowed in init"
                    )
                has_immutable = True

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

        # 2. Enforce immutable-output node invariants (stateless, init-only, no read ports).
        if has_immutable:
            if self.has_state:
                raise ValueError(
                    f"node {self.name!r} with immutable outputs must be stateless (has_state=False)"
                )
            if len(self.methods) != 1 or self.methods[0].kind != "init":
                raise ValueError(
                    f"node {self.name!r} with immutable outputs must declare only an init method"
                )
            for p in self.methods[0].ports:
                if p.access == "read":
                    raise ValueError(
                        f"node {self.name!r} with immutable outputs cannot take "
                        f"read port {p.name!r}"
                    )
                if p.access == "write" and not p.immutable:
                    raise ValueError(
                        f"node {self.name!r} with immutable outputs cannot mix "
                        f"mutable output {p.name!r}"
                    )

        # 3. Enforce params <-> init param port agreement and validate param bounds with node name.
        if self.params is not None:
            norm_p_bounds = _validate_param_bounds(
                self.params.bounds,
                type_name=self.params.type,
                context=f"node {self.name!r} 'params' 'bounds'",
            )
            norm_p_fields: list[ParamFieldSpec] = []
            p_fields_changed = False
            for pf in self.params.fields:
                pf_bounds = _validate_param_bounds(
                    pf.bounds,
                    type_name=pf.type,
                    context=f"node {self.name!r} 'params' field {pf.name!r} 'bounds'",
                )
                if pf_bounds is not pf.bounds:
                    p_fields_changed = True
                    norm_p_fields.append(pf.model_copy(update={"bounds": pf_bounds}))
                else:
                    norm_p_fields.append(pf)
            p_updates: dict[str, Any] = {}
            if norm_p_bounds is not self.params.bounds:
                p_updates["bounds"] = norm_p_bounds
            if p_fields_changed:
                p_updates["fields"] = tuple(norm_p_fields)
            if p_updates:
                object.__setattr__(self, "params", self.params.model_copy(update=p_updates))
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

        # 4. Enforce nttp_params uniqueness, bounds, non-collision, and port bindings/sources.
        declared_nttp: dict[str, NttpParamSpec] = {}
        bounds_norm_nttp: list[NttpParamSpec] = []
        for np_spec in self.nttp_params:
            if np_spec.name in declared_nttp:
                raise ValueError(
                    f"node {self.name!r} declares duplicate nttp_param {np_spec.name!r}"
                )
            if np_spec.name in ports_by_name:
                raise ValueError(
                    f"node {self.name!r} nttp_param {np_spec.name!r} collides with a port name"
                )
            norm_np_bounds = _validate_param_bounds(
                np_spec.bounds,
                type_name=np_spec.type,
                context=f"node {self.name!r} 'nttp_params' {np_spec.name!r} 'bounds'",
            )
            norm_np_fields: list[ParamFieldSpec] = []
            np_fields_changed = False
            for pf in np_spec.fields:
                pf_bounds = _validate_param_bounds(
                    pf.bounds,
                    type_name=pf.type,
                    context=(
                        f"node {self.name!r} 'nttp_params' {np_spec.name!r} "
                        f"field {pf.name!r} 'bounds'"
                    ),
                )
                if pf_bounds is not pf.bounds:
                    np_fields_changed = True
                    norm_np_fields.append(pf.model_copy(update={"bounds": pf_bounds}))
                else:
                    norm_np_fields.append(pf)
            np_updates: dict[str, Any] = {}
            if norm_np_bounds is not np_spec.bounds:
                np_updates["bounds"] = norm_np_bounds
            if np_fields_changed:
                np_updates["fields"] = tuple(norm_np_fields)
            norm_np = np_spec.model_copy(update=np_updates) if np_updates else np_spec
            declared_nttp[norm_np.name] = norm_np
            bounds_norm_nttp.append(norm_np)

        bound_by_inputs: set[str] = set()
        for p in ports_by_name.values():
            if p.is_param:
                continue
            for idx, arg in enumerate(p.type_args):
                if isinstance(arg, TypeArgParam):
                    if arg.value not in declared_nttp:
                        raise ValueError(
                            f"node {self.name!r} port {p.name!r} type_args[{idx}] references "
                            f"unknown nttp_param {arg.value!r}"
                        )
                    if p.access == "read":
                        bound_by_inputs.add(arg.value)
            if p.dims is not None:
                for idx, dim in enumerate(p.dims):
                    if isinstance(dim, str):
                        ref_np = declared_nttp.get(dim)
                        if ref_np is None:
                            raise ValueError(
                                f"node {self.name!r} port {p.name!r} dims[{idx}] references "
                                f"unknown nttp_param {dim!r}"
                            )
                        if ref_np.type not in ("u64", "i64"):
                            raise ValueError(
                                f"node {self.name!r} port {p.name!r} dims[{idx}] symbolic dim "
                                f"{dim!r} requires integer nttp_param (u64/i64), got "
                                f"{ref_np.type!r}"
                            )
                        if p.access == "read":
                            bound_by_inputs.add(dim)

        normalized_nttp: list[NttpParamSpec] = []
        for np_spec in bounds_norm_nttp:
            is_bound = np_spec.name in bound_by_inputs
            if np_spec.source == "inferred" and not is_bound:
                raise ValueError(
                    f"node {self.name!r} inferred nttp_param {np_spec.name!r} is not bound by "
                    f"any input port"
                )
            if np_spec.source == "explicit" and is_bound:
                raise ValueError(
                    f"node {self.name!r} nttp_param {np_spec.name!r} is bound by an input port "
                    f"and must use source='inferred'"
                )
            resolved_source: NttpSource = "inferred" if is_bound else "explicit"
            normalized_nttp.append(
                np_spec
                if np_spec.source == resolved_source
                else np_spec.model_copy(update={"source": resolved_source})
            )
        if normalized_nttp:
            object.__setattr__(self, "nttp_params", tuple(normalized_nttp))
        return self


def _validate_literal_type_arg(
    value: StructuralValue, expected: NttpParamSpec, *, context: str
) -> None:
    if not expected.is_struct:
        if not isinstance(value, StructuralScalar):
            raise ValueError(
                f"{context}: expected scalar literal of kind {expected.type!r}, got struct"
            )
        if value.kind != expected.type:
            raise ValueError(
                f"{context}: literal kind mismatch: expected {expected.type!r}, got {value.kind!r}"
            )
        check_value_against_bounds(value.value, expected.bounds, context=context)
        return
    if not isinstance(value, StructuralStruct):
        raise ValueError(
            f"{context}: expected struct literal, got scalar of kind {value.kind!r}"
        )
    fmap = value.as_dict()
    expected_fields = {f.name: f for f in expected.fields}
    missing = [name for name in expected_fields if name not in fmap]
    if missing:
        raise ValueError(f"{context}: missing struct field(s) {missing}")
    extra = sorted(set(fmap) - set(expected_fields))
    if extra:
        raise ValueError(f"{context}: unexpected struct field(s) {extra}")
    for f in expected.fields:
        fval = fmap[f.name]
        fctx = f"{context}.{f.name}"
        if fval.kind != f.type:
            raise ValueError(
                f"{fctx}: literal kind mismatch: expected {f.type!r}, got {fval.kind!r}"
            )
        check_value_against_bounds(fval.value, f.bounds, context=fctx)


class RegistrySpec(BaseModel):
    """Canonical validated v2 registry model shared by codegen and prep."""

    model_config = ConfigDict(frozen=True, strict=True, extra="ignore", populate_by_name=True)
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
        params_by_cpp: dict[str, tuple[str, ParamsSpec]] = {}

        def _check_param_cpp_agreement(owner: str, pspec: ParamsSpec) -> None:
            sig = (pspec.type, tuple((f.name, f.type) for f in pspec.fields))
            prev_entry = params_by_cpp.get(pspec.cpp_type)
            if prev_entry is not None:
                prev_owner, prev_spec = prev_entry
                prev_sig = (prev_spec.type, tuple((f.name, f.type) for f in prev_spec.fields))
                cpp_mismatch = any(
                    pf.cpp_type is not None
                    and nf.cpp_type is not None
                    and pf.cpp_type != nf.cpp_type
                    for pf, nf in zip(prev_spec.fields, pspec.fields, strict=False)
                )
                if prev_sig != sig or cpp_mismatch:
                    raise ValueError(
                        f"{prev_owner} and {owner} declare conflicting "
                        f"parameter schemas for C++ type {pspec.cpp_type!r}"
                    )
            else:
                params_by_cpp[pspec.cpp_type] = (owner, pspec)

        for spec in self.types:
            if spec.name in types_by_name:
                raise ValueError(f"duplicate type name {spec.name!r} in registry")
            if (prev := types_by_cpp.get(spec.cpp_type)) is not None:
                raise ValueError(
                    f"value types {prev!r} and {spec.name!r} share C++ type {spec.cpp_type!r}"
                )
            types_by_name[spec.name] = spec
            types_by_cpp[spec.cpp_type] = spec.name
            for np_spec in spec.nttp_params:
                _check_param_cpp_agreement(f"type {spec.name!r}", np_spec)
        _validate_struct_types(types_by_name)

        # 2. Verify unique node names, port types, type_args, and cross-node param agreement.
        seen_nodes: set[str] = set()
        for node in self.nodes:
            if node.name in seen_nodes:
                raise ValueError(f"duplicate node name {node.name!r} in registry")
            seen_nodes.add(node.name)
            node_nttp_map = node.nttp_param_map()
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
                    if type_spec.nttp_params:
                        if len(port.type_args) != len(type_spec.nttp_params):
                            raise ValueError(
                                f"node {node.name!r} port {port.name!r} uses parameterized type "
                                f"{port.type!r} expecting {len(type_spec.nttp_params)} type_args, "
                                f"got {len(port.type_args)}"
                            )
                        for idx, (arg, expected_param) in enumerate(
                            zip(port.type_args, type_spec.nttp_params, strict=True)
                        ):
                            ctx = (
                                f"node {node.name!r} port {port.name!r} "
                                f"type_args[{idx}] ({expected_param.name})"
                            )
                            if isinstance(arg, TypeArgParam):
                                ref_np = node_nttp_map[arg.value]
                                ref_sig = (
                                    ref_np.type,
                                    tuple((f.name, f.type, f.cpp_type) for f in ref_np.fields),
                                )
                                exp_sig = (
                                    expected_param.type,
                                    tuple(
                                        (f.name, f.type, f.cpp_type)
                                        for f in expected_param.fields
                                    ),
                                )
                                if ref_sig != exp_sig:
                                    raise ValueError(
                                        f"{ctx}: nttp_param {arg.value!r} has type "
                                        f"{ref_np.type!r}, expected {expected_param.type!r}"
                                    )
                            else:
                                _validate_literal_type_arg(
                                    arg.value, expected_param, context=ctx
                                )
                    elif port.type_args:
                        raise ValueError(
                            f"node {node.name!r} port {port.name!r} supplies type_args for "
                            f"non-parameterized type {port.type!r}"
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
            all_param_specs: list[ParamsSpec] = [
                *([] if node.params is None else [node.params]),
                *node.nttp_params,
            ]
            for pspec in all_param_specs:
                _check_param_cpp_agreement(f"node {node.name!r}", pspec)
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
            if types_by_name[field.type].is_parameterized:
                raise ValueError(
                    f"struct type {spec.name!r} field {field.name!r} cannot reference "
                    f"parameterized value type {field.type!r}"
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
