"""Typed schema and validator for C++20 Tapeout registry JSON (schema_version == 2)."""

from __future__ import annotations

import hashlib
import json
import keyword
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

SUPPORTED_SCHEMA_VERSION = 2

SCALAR_PARAM_TYPES: frozenset[str] = frozenset({"f64", "f32", "i64", "u64", "bool", "string"})

RESERVED_STRUCT_FIELDS: frozenset[str] = frozenset(
    {
        "graph",
        "ref",
        "is_event",
        "is_external",
        "type_name",
        "split",
        "trigger_like",
        "external",
        "tag",
        "has_tag",
        "get_tags",
        "unique_name",
        "get_unique_names",
        "has_unique_name",
    }
)

RESERVED_NODE_OUTPUT_PORTS: frozenset[str] = frozenset(
    {
        "graph",
        "node_id",
        "tag",
        "has_tag",
        "get_tags",
        "unique_name",
        "get_unique_names",
        "has_unique_name",
    }
)

RESERVED_PARAM_FIELDS: frozenset[str] = frozenset(
    {
        "model_computed_fields",
        "model_config",
        "model_construct",
        "model_copy",
        "model_dump",
        "model_dump_json",
        "model_extra",
        "model_fields",
        "model_fields_set",
        "model_json_schema",
        "model_parametrized_name",
        "model_post_init",
        "model_rebuild",
        "model_validate",
        "model_validate_json",
        "model_validate_strings",
    }
)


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


def require_python_identifier(name: str, *, context: str) -> str:
    """Ensure ``name`` is a valid, non-keyword, non-private-prefix Python identifier."""
    if not name or not name.isidentifier() or keyword.iskeyword(name) or name == "__debug__":
        raise ValueError(f"invalid Python identifier {name!r} for {context}")
    if name.startswith("_to_"):
        raise ValueError(f"identifier {name!r} for {context} uses reserved '_to_' prefix")
    return name


def require_module_path(module_path: str, *, context: str) -> str:
    """Validate an absolute or relative Python module path for safe import emission."""
    if not module_path:
        raise ValueError(f"{context} must be non-empty")
    stripped = module_path.lstrip(".")
    if not stripped:
        raise ValueError(f"invalid module path {module_path!r} for {context}")
    for part in stripped.split("."):
        if not part.isidentifier() or keyword.iskeyword(part):
            raise ValueError(f"invalid module path {module_path!r} for {context}")
    return module_path


def docstring_literal(text: str) -> str:
    """Render a safe, injection-proof Python triple-quoted docstring literal."""
    escaped = text.replace("\\", "\\\\").replace('"""', '\\"\\"\\"')
    escaped = escaped.replace("\r", "\\r").replace("\n", "\\n")
    if escaped.endswith('"'):
        escaped = escaped[:-1] + '\\"'
    return f'"""{escaped}"""'


@dataclass(frozen=True)
class TypeFieldSpec:
    name: str
    type: str


@dataclass(frozen=True)
class TypeSpec:
    name: str
    cpp_type: str
    kind: Literal["builtin", "struct", "opaque"]
    fields: tuple[TypeFieldSpec, ...] = ()
    doc: str | None = None

    @property
    def python_name(self) -> str:
        return unqualified_cpp_name(self.name)


@dataclass(frozen=True)
class ParamFieldSpec:
    name: str
    type: str
    doc: str | None = None


@dataclass(frozen=True)
class ParamsSpec:
    cpp_type: str
    type: str
    fields: tuple[ParamFieldSpec, ...] = ()

    @property
    def is_struct(self) -> bool:
        return self.type == "struct"

    @property
    def python_struct_name(self) -> str:
        return unqualified_cpp_name(self.cpp_type)


@dataclass(frozen=True)
class PortSpec:
    name: str
    access: Literal["read", "write"]
    kind: Literal["scalar", "event_payload", "event", "param"]
    type: str


@dataclass(frozen=True)
class MethodSpec:
    kind: Literal["init", "compute", "event"]
    name: str
    is_static: bool
    event_port: str | None
    ports: tuple[PortSpec, ...]


@dataclass(frozen=True)
class NodeSpec:
    name: str
    cpp_type: str
    has_state: bool
    params: ParamsSpec | None
    methods: tuple[MethodSpec, ...]
    doc: str | None = None


@dataclass(frozen=True)
class ResolvedNodePorts:
    """Deduplicated node-level ports aggregated consistently across all methods of a node."""

    scalar_inputs: tuple[PortSpec, ...]
    event_inputs: tuple[PortSpec, ...]
    outputs: tuple[PortSpec, ...]
    param_port_name: str | None = None


@dataclass(frozen=True)
class RegistrySpec:
    schema_version: int
    types: tuple[TypeSpec, ...]
    nodes: tuple[NodeSpec, ...]
    fingerprint: str

    def type_map(self) -> dict[str, TypeSpec]:
        return {t.name: t for t in self.types}


def resolve_node_ports(
    node: NodeSpec,
    known_types: set[str],
    *,
    disallowed_input_names: frozenset[str] = frozenset(),
) -> ResolvedNodePorts:
    """Aggregate and validate ports across all methods of ``node``."""
    scalar_inputs: dict[str, PortSpec] = {}
    event_inputs: dict[str, PortSpec] = {}
    outputs: dict[str, PortSpec] = {}
    param_port_name: str | None = None

    for method in node.methods:
        for port in method.ports:
            if port.kind == "param":
                if port.access != "read":
                    raise ValueError(
                        f"node '{node.name}' param port '{port.name}' must have access='read'"
                    )
                require_python_identifier(port.name, context=f"node '{node.name}' param port")
                if port.name == "graph":
                    raise ValueError(
                        f"node '{node.name}' param port 'graph' collides with reserved kwarg"
                    )
                if port.name in disallowed_input_names:
                    raise ValueError(
                        f"node '{node.name}' param port {port.name!r} collides with generated "
                        f"type/param symbol"
                    )
                if node.params is None:
                    raise ValueError(
                        f"node '{node.name}' declares param port {port.name!r} without node.params"
                    )
                if port.type != node.params.type:
                    raise ValueError(
                        f"node '{node.name}' param port '{port.name}' type {port.type!r} "
                        f"does not match node.params.type {node.params.type!r}"
                    )
                if param_port_name is not None and param_port_name != port.name:
                    raise ValueError(
                        f"node '{node.name}' declares multiple param port names: "
                        f"{param_port_name!r} vs {port.name!r}"
                    )
                param_port_name = port.name
                continue
            require_python_identifier(port.name, context=f"node '{node.name}' port")
            if port.type not in known_types:
                raise ValueError(
                    f"node '{node.name}' port '{port.name}' references unknown type {port.type!r}"
                )

            if port.access == "read":
                if port.name == "graph":
                    raise ValueError(
                        f"node '{node.name}' input port 'graph' collides with reserved kwarg"
                    )
                if port.name in disallowed_input_names:
                    raise ValueError(
                        f"node '{node.name}' input port {port.name!r} collides with generated "
                        f"type/param symbol"
                    )
                if port.kind == "scalar":
                    target = scalar_inputs
                    other = event_inputs
                elif port.kind == "event_payload":
                    target = event_inputs
                    other = scalar_inputs
                else:
                    raise ValueError(
                        f"node '{node.name}' read port '{port.name}' has invalid kind {port.kind!r}"
                    )
                if port.name in other:
                    raise ValueError(
                        f"node '{node.name}' port '{port.name}' mixes scalar and event_payload"
                    )
                prev = target.get(port.name)
                if prev is not None and prev != port:
                    raise ValueError(
                        f"node '{node.name}' read port '{port.name}' inconsistent across methods: "
                        f"{prev!r} vs {port!r}"
                    )
                target[port.name] = port
            else:
                if port.kind not in ("scalar", "event"):
                    raise ValueError(
                        f"node '{node.name}' write port '{port.name}' has invalid kind "
                        f"{port.kind!r}"
                    )
                prev = outputs.get(port.name)
                if prev is not None and prev != port:
                    raise ValueError(
                        f"node '{node.name}' write port '{port.name}' inconsistent across methods: "
                        f"{prev!r} vs {port!r}"
                    )
                outputs[port.name] = port

    if node.params is not None and param_port_name is None:
        raise ValueError(
            f"node '{node.name}' declares params without a corresponding param port in methods"
        )
    if param_port_name is not None and (
        param_port_name in scalar_inputs or param_port_name in event_inputs
    ):
        raise ValueError(
            f"node '{node.name}' param port {param_port_name!r} collides with an input port"
        )

    overlap = (set(scalar_inputs) | set(event_inputs)) & set(outputs)
    if overlap:
        raise ValueError(
            f"node '{node.name}' port(s) {sorted(overlap)!r} appear as both read and write"
        )

    if len(outputs) > 1:
        for out_name in outputs:
            if out_name.startswith("_") or out_name in RESERVED_NODE_OUTPUT_PORTS:
                raise ValueError(
                    f"multi-output node '{node.name}' output '{out_name}' collides with "
                    f"reserved NodeOutputs member"
                )

    return ResolvedNodePorts(
        scalar_inputs=tuple(scalar_inputs.values()),
        event_inputs=tuple(event_inputs.values()),
        outputs=tuple(outputs.values()),
        param_port_name=param_port_name,
    )


def _parse_params(raw: dict[str, Any], *, node_name: str) -> ParamsSpec:
    cpp_type = str(raw["cpp_type"])
    param_type = str(raw["type"])
    if param_type == "struct":
        raw_fields = raw.get("fields", [])
        if not isinstance(raw_fields, list):
            raise ValueError(f"node '{node_name}' struct params 'fields' must be a list")
        fields: list[ParamFieldSpec] = []
        seen: set[str] = set()
        for f in raw_fields:
            fname = require_python_identifier(
                str(f["name"]), context=f"param struct '{cpp_type}' field"
            )
            if fname.startswith("_") or fname in RESERVED_PARAM_FIELDS:
                raise ValueError(
                    f"param struct '{cpp_type}' field {fname!r} collides with reserved "
                    f"Pydantic BaseModel member"
                )
            if fname in seen:
                raise ValueError(f"duplicate field {fname!r} in param struct '{cpp_type}'")
            seen.add(fname)
            ftype = str(f["type"])
            if ftype not in SCALAR_PARAM_TYPES:
                raise ValueError(
                    f"unsupported param field type {ftype!r} on '{cpp_type}.{fname}'"
                )
            fields.append(ParamFieldSpec(name=fname, type=ftype, doc=f.get("doc")))
        struct_py_name = unqualified_cpp_name(cpp_type)
        require_python_identifier(struct_py_name, context=f"param struct '{cpp_type}'")
        return ParamsSpec(cpp_type=cpp_type, type="struct", fields=tuple(fields))

    if param_type not in SCALAR_PARAM_TYPES:
        raise ValueError(f"node '{node_name}' has unsupported param type {param_type!r}")
    return ParamsSpec(cpp_type=cpp_type, type=param_type)


def _parse_type(raw: dict[str, Any]) -> TypeSpec:
    name = str(raw["name"])
    cpp_type = str(raw["cpp_type"])
    kind = raw.get("kind", "builtin")
    if kind not in ("builtin", "struct", "opaque"):
        raise ValueError(f"type '{name}' has invalid kind {kind!r}")
    py_name = unqualified_cpp_name(name)
    require_python_identifier(py_name, context=f"value type '{name}'")

    raw_fields = raw.get("fields", [])
    if kind != "struct" and raw_fields:
        raise ValueError(f"non-struct type '{name}' (kind={kind!r}) must not declare fields")

    fields: list[TypeFieldSpec] = []
    seen_fields: set[str] = set()
    for f in raw_fields:
        fname = require_python_identifier(str(f["name"]), context=f"struct type '{name}' field")
        if fname.startswith("_") or fname in RESERVED_STRUCT_FIELDS:
            raise ValueError(
                f"struct type '{name}' field '{fname}' collides with reserved Edge/Scalar member"
            )
        if fname in seen_fields:
            raise ValueError(f"duplicate field '{fname}' in struct type '{name}'")
        seen_fields.add(fname)
        fields.append(TypeFieldSpec(name=fname, type=str(f["type"])))

    if kind == "struct" and not fields:
        raise ValueError(f"struct type '{name}' must declare at least one field")
    return TypeSpec(
        name=name,
        cpp_type=cpp_type,
        kind=kind,
        fields=tuple(fields),
        doc=raw.get("doc"),
    )


def _parse_method(raw: dict[str, Any], *, node_name: str) -> MethodSpec:
    kind = raw["kind"]
    if kind not in ("init", "compute", "event"):
        raise ValueError(f"node '{node_name}' has unsupported method kind {kind!r}")
    ports: list[PortSpec] = []
    for p in raw.get("ports", []):
        access = p["access"]
        if access not in ("read", "write"):
            raise ValueError(f"node '{node_name}' port has invalid access {access!r}")
        pkind = p["kind"]
        if pkind not in ("scalar", "event_payload", "event", "param"):
            raise ValueError(f"node '{node_name}' port has invalid kind {pkind!r}")
        ports.append(
            PortSpec(name=str(p["name"]), access=access, kind=pkind, type=str(p["type"]))
        )
    return MethodSpec(
        kind=kind,
        name=str(raw["name"]),
        is_static=bool(raw.get("static", True)),
        event_port=raw.get("event_port"),
        ports=tuple(ports),
    )


def _claim_symbol(symbols: dict[str, str], name: str, owner: str) -> None:
    existing = symbols.get(name)
    if existing is not None:
        raise ValueError(
            f"Python symbol collision {name!r}: already claimed by {existing}, "
            f"cannot also assign to {owner}"
        )
    symbols[name] = owner


def load_registry(source: dict[str, Any] | str | Path) -> RegistrySpec:
    """Parse and validate a C++20 Tapeout registry JSON payload (dict, JSON str, or Path)."""
    if isinstance(source, Path):
        data = json.loads(source.read_text(encoding="utf-8"))
    elif isinstance(source, str):
        data = json.loads(source)
    else:
        data = source

    if not isinstance(data, dict):
        raise ValueError("registry JSON root must be an object")
    schema_version = data.get("schema_version")
    if schema_version != SUPPORTED_SCHEMA_VERSION:
        raise ValueError(
            f"unsupported registry schema_version {schema_version!r} "
            f"(expected {SUPPORTED_SCHEMA_VERSION})"
        )

    fingerprint = hashlib.sha256(
        json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()

    exported_symbols: dict[str, str] = {}
    types: list[TypeSpec] = []
    seen_type_names: set[str] = set()
    for raw_type in data.get("types", []):
        spec = _parse_type(raw_type)
        if spec.name in seen_type_names:
            raise ValueError(f"duplicate type name {spec.name!r} in registry")
        _claim_symbol(exported_symbols, spec.python_name, f"value type '{spec.name}'")
        seen_type_names.add(spec.name)
        types.append(spec)

    # Validate struct field references against registered types
    for spec in types:
        for field in spec.fields:
            if field.type not in seen_type_names:
                raise ValueError(
                    f"struct type '{spec.name}' field '{field.name}' references unknown type "
                    f"{field.type!r}"
                )

    nodes: list[NodeSpec] = []
    seen_param_structs: dict[str, ParamsSpec] = {}
    for raw_node in data.get("nodes", []):
        raw_name = str(raw_node["name"])
        if "<" in raw_name or ">" in raw_name:
            raise ValueError(
                f"C++ template specialization node name {raw_name!r} is not a valid Python "
                f"identifier; register a Python-valid alias or untemplated name"
            )
        nname = require_python_identifier(raw_name, context="node name")
        _claim_symbol(exported_symbols, nname, f"node '{nname}'")

        params = (
            _parse_params(raw_node["params"], node_name=nname)
            if raw_node.get("params") is not None
            else None
        )
        if params is not None and params.is_struct:
            sname = params.python_struct_name
            prev_param = seen_param_structs.get(sname)
            if prev_param is not None:
                if prev_param != params:
                    raise ValueError(
                        f"param struct {sname!r} declared inconsistently across nodes: "
                        f"{prev_param.cpp_type!r} vs {params.cpp_type!r}"
                    )
            else:
                _claim_symbol(exported_symbols, sname, f"param struct '{params.cpp_type}'")
                seen_param_structs[sname] = params

        methods = tuple(
            _parse_method(m, node_name=nname) for m in raw_node.get("methods", [])
        )
        node_spec = NodeSpec(
            name=nname,
            cpp_type=str(raw_node["cpp_type"]),
            has_state=bool(raw_node.get("has_state", False)),
            params=params,
            methods=methods,
            doc=raw_node.get("doc"),
        )
        nodes.append(node_spec)

    # Second pass: resolve ports (catching collisions with ALL types/param structs + Outputs class)
    type_and_param_names = frozenset(
        {t.python_name for t in types} | set(seen_param_structs.keys())
    )
    for node_spec in nodes:
        ports = resolve_node_ports(
            node_spec,
            seen_type_names,
            disallowed_input_names=type_and_param_names,
        )
        if len(ports.outputs) > 1:
            _claim_symbol(
                exported_symbols,
                f"{node_spec.name}Outputs",
                f"multi-output handle for node '{node_spec.name}'",
            )

    return RegistrySpec(
        schema_version=schema_version,
        types=tuple(types),
        nodes=tuple(nodes),
        fingerprint=fingerprint,
    )
