"""Python codegen validation and port resolution over the neutral ``tapeout.registry`` schema."""

from __future__ import annotations

import keyword
import re
from collections.abc import Container, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tapeout.registry import (
    SCALAR_PARAM_TYPES,
    SUPPORTED_SCHEMA_VERSION,
    MethodSpec,
    NodeSpec,
    ParamBounds,
    ParamFieldSpec,
    ParamsSpec,
    PortSpec,
    RegistryError,
    RegistrySpec,
    TypeFieldSpec,
    TypeSpec,
    load_registry_schema,
    unqualified_cpp_name,
)
from tapeout.registry._json import load_strict_json_object

_BUILTIN_CPP_TYPES: frozenset[str] = frozenset(
    {
        "bool", "char", "signed char", "unsigned char", "wchar_t", "char8_t", "char16_t",
        "char32_t", "float", "double", "long double", "int", "signed", "signed int",
        "unsigned", "unsigned int", "short", "short int", "signed short", "signed short int",
        "unsigned short", "unsigned short int", "long", "long int", "signed long",
        "signed long int", "unsigned long", "unsigned long int", "long long", "long long int",
        "signed long long", "signed long long int", "unsigned long long", "unsigned long long int",
    }
)

_CPP_KEYWORDS: frozenset[str] = frozenset(
    {
        "alignas", "alignof", "and", "and_eq", "asm", "auto", "bitand", "bitor", "bool", "break",
        "case", "catch", "char", "char8_t", "char16_t", "char32_t", "class", "compl", "concept",
        "const", "consteval", "constexpr", "constinit", "const_cast", "continue", "co_await",
        "co_return", "co_yield", "decltype", "default", "delete", "do", "double", "dynamic_cast",
        "else", "enum", "explicit", "export", "extern", "false", "float", "for", "friend", "goto",
        "if", "inline", "int", "long", "mutable", "namespace", "new", "noexcept", "not", "not_eq",
        "nullptr", "operator", "or", "or_eq", "private", "protected", "public", "register",
        "reinterpret_cast", "requires", "return", "short", "signed", "sizeof", "static",
        "static_assert", "static_cast", "struct", "switch", "template", "this", "thread_local",
        "throw", "true", "try", "typedef", "typeid", "typename", "union", "unsigned", "using",
        "virtual", "void", "volatile", "wchar_t", "while", "xor", "xor_eq",
    }
)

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

_CODEGEN_METHOD_KINDS: frozenset[str] = frozenset({"init", "compute", "event"})


def is_builtin_cpp_type(name: str) -> bool:
    """Arithmetic type spellings that must not receive a global ``::`` prefix."""
    return name in _BUILTIN_CPP_TYPES


def _cpp_identifier(name: str) -> bool:
    return name.isascii() and name.isidentifier() and name not in _CPP_KEYWORDS


def _cpp_type(value: str, *, context: str, allow_builtin: bool = False) -> str:
    if allow_builtin and is_builtin_cpp_type(value):
        return value
    if all(_cpp_identifier(part) for part in value.removeprefix("::").split("::")):
        return value
    raise ValueError(f"{context}: invalid cpp_type {value!r}; provide a public C++ name or alias")


def _field_name(value: str, *, context: str) -> str:
    if not _cpp_identifier(value):
        raise ValueError(f"{context}: invalid C++ field name {value!r}")
    return require_python_identifier(value, context=context)


def _cpp_header(value: str | None, *, context: str) -> str:
    if not isinstance(value, str) or any(
        part in (".", "..") or not re.fullmatch(r"[a-zA-Z0-9_.+-]+", part)
        for part in value.split("/")
    ):
        raise ValueError(
            f"{context}: cpp_header {value!r} must be relative to an include root, "
            "e.g. 'nodes/basic.hpp' (no '.' or '..' segments; use [A-Za-z0-9_.+-])"
        )
    return value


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
class ResolvedNodePorts:
    """Deduplicated node-level ports aggregated consistently across all methods of a node."""

    scalar_inputs: tuple[PortSpec, ...]
    event_inputs: tuple[PortSpec, ...]
    outputs: tuple[PortSpec, ...]
    param_port_name: str | None = None


def _register_param_port(
    node: NodeSpec,
    port: PortSpec,
    current_param: str | None,
    disallowed_input_names: frozenset[str],
) -> str:
    if port.access != "read":
        raise ValueError(f"node '{node.name}' param port '{port.name}' must have access='read'")
    if port.name == "graph":
        raise ValueError(f"node '{node.name}' param port 'graph' collides with reserved kwarg")
    if port.name in disallowed_input_names:
        raise ValueError(
            f"node '{node.name}' param port {port.name!r} collides with generated type/param symbol"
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
    if current_param is not None and current_param != port.name:
        raise ValueError(
            f"node '{node.name}' declares multiple param port names: "
            f"{current_param!r} vs {port.name!r}"
        )
    return port.name


def _register_read_port(
    node: NodeSpec,
    port: PortSpec,
    scalar_inputs: dict[str, PortSpec],
    event_inputs: dict[str, PortSpec],
    disallowed_input_names: frozenset[str],
) -> None:
    if port.name == "graph":
        raise ValueError(f"node '{node.name}' input port 'graph' collides with reserved kwarg")
    if port.name in disallowed_input_names:
        raise ValueError(
            f"node '{node.name}' input port {port.name!r} collides with generated type/param symbol"
        )
    if port.kind == "scalar":
        target, other = scalar_inputs, event_inputs
    elif port.kind == "event_payload":
        target, other = event_inputs, scalar_inputs
    else:
        raise ValueError(
            f"node '{node.name}' read port '{port.name}' has unsupported codegen kind {port.kind!r}"
        )
    if port.name in other:
        raise ValueError(f"node '{node.name}' port '{port.name}' mixes scalar and event_payload")
    prev = target.get(port.name)
    if prev is not None and prev != port:
        raise ValueError(
            f"node '{node.name}' read port '{port.name}' inconsistent across methods: "
            f"{prev!r} vs {port!r}"
        )
    target[port.name] = port


def _register_write_port(
    node: NodeSpec,
    port: PortSpec,
    outputs: dict[str, PortSpec],
) -> None:
    if port.kind not in ("scalar", "event"):
        raise ValueError(
            f"node '{node.name}' write port '{port.name}' has unsupported codegen "
            f"kind {port.kind!r}"
        )
    prev = outputs.get(port.name)
    if prev is not None and prev != port:
        raise ValueError(
            f"node '{node.name}' write port '{port.name}' inconsistent across methods: "
            f"{prev!r} vs {port!r}"
        )
    outputs[port.name] = port


def resolve_node_ports(
    node: NodeSpec,
    known_types: Container[str],
    *,
    disallowed_input_names: frozenset[str] = frozenset(),
) -> ResolvedNodePorts:
    """Aggregate ports across ``node`` methods and enforce Python binding naming rules."""
    scalar_inputs: dict[str, PortSpec] = {}
    event_inputs: dict[str, PortSpec] = {}
    outputs: dict[str, PortSpec] = {}
    param_port_name: str | None = None

    # 1. Partition ports across methods into param, scalar/event inputs, and outputs.
    for method in node.methods:
        for port in method.ports:
            require_python_identifier(port.name, context=f"node '{node.name}' port")
            if port.is_param:
                param_port_name = _register_param_port(
                    node, port, param_port_name, disallowed_input_names
                )
                continue
            if port.type not in known_types:
                raise ValueError(
                    f"node '{node.name}' port '{port.name}' references unknown type {port.type!r}"
                )
            if port.access == "read":
                _register_read_port(node, port, scalar_inputs, event_inputs, disallowed_input_names)
            else:
                _register_write_port(node, port, outputs)

    # 2. Enforce param/input/output non-overlap and multi-output reserved member names.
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


def _claim_symbol(symbols: dict[str, str], name: str, owner: str) -> None:
    existing = symbols.get(name)
    if existing is not None:
        raise ValueError(
            f"Python symbol collision {name!r}: already claimed by {existing}, "
            f"cannot also assign to {owner}"
        )
    symbols[name] = owner


def _validate_python_bindings(spec: RegistrySpec) -> None:
    """Enforce C++ header/identifier and Python binding rules on ``spec``."""
    exported_symbols: dict[str, str] = {}
    types_by_name: dict[str, TypeSpec] = {}

    for type_spec in spec.types:
        _cpp_type(
            type_spec.cpp_type,
            context=f"type '{type_spec.name}'",
            allow_builtin=type_spec.kind != "struct",
        )
        _cpp_header(type_spec.cpp_header, context=f"type '{type_spec.name}'")
        require_python_identifier(type_spec.python_name, context=f"value type '{type_spec.name}'")
        _claim_symbol(exported_symbols, type_spec.python_name, f"value type '{type_spec.name}'")
        types_by_name[type_spec.name] = type_spec
        for field in type_spec.fields:
            _field_name(field.name, context=f"struct type '{type_spec.name}' field")
            if field.name.startswith("_") or field.name in RESERVED_STRUCT_FIELDS:
                raise ValueError(
                    f"struct type '{type_spec.name}' field '{field.name}' collides with reserved "
                    f"Edge/Scalar member"
                )

    seen_param_structs: dict[str, ParamsSpec] = {}
    for node in spec.nodes:
        if "<" in node.name or ">" in node.name:
            raise ValueError(
                f"C++ template specialization node name {node.name!r} is not a valid Python "
                f"identifier; register a Python-valid alias or untemplated name"
            )
        require_python_identifier(node.name, context="node name")
        _cpp_type(node.cpp_type, context=f"node '{node.name}'")
        _cpp_header(node.cpp_header, context=f"node '{node.name}'")
        _claim_symbol(exported_symbols, node.name, f"node '{node.name}'")

        if node.params is not None:
            _cpp_type(
                node.params.cpp_type,
                context=f"node '{node.name}' params",
                allow_builtin=not node.params.is_struct,
            )
        if node.params is not None and node.params.is_struct:
            _cpp_header(node.params.cpp_header, context=f"param struct '{node.params.cpp_type}'")
            sname = node.params.python_struct_name
            require_python_identifier(sname, context=f"param struct '{node.params.cpp_type}'")
            for pfield in node.params.fields:
                _field_name(pfield.name, context=f"param struct '{node.params.cpp_type}' field")
                if pfield.name.startswith("_") or pfield.name in RESERVED_PARAM_FIELDS:
                    raise ValueError(
                        f"param struct '{node.params.cpp_type}' field {pfield.name!r} collides "
                        f"with reserved Pydantic BaseModel member"
                    )
            prev_param = seen_param_structs.get(sname)
            if prev_param is not None:
                if prev_param != node.params:
                    raise ValueError(
                        f"param struct {sname!r} declared inconsistently across nodes: "
                        f"{prev_param.cpp_type!r} vs {node.params.cpp_type!r}"
                    )
            else:
                _claim_symbol(exported_symbols, sname, f"param struct '{node.params.cpp_type}'")
                seen_param_structs[sname] = node.params

        for method in node.methods:
            if method.kind not in _CODEGEN_METHOD_KINDS:
                raise ValueError(
                    f"node '{node.name}' has unsupported codegen method kind {method.kind!r}"
                )
            if not _cpp_identifier(method.name):
                raise ValueError(
                    f"node '{node.name}' method name {method.name!r} is not a valid C++ identifier"
                )
            if method.kind == "event" and method.event_port is None:
                raise ValueError(
                    f"node '{node.name}' event method '{method.name}' requires event_port"
                )
            for port in method.ports:
                if port.ephemeral and not types_by_name[port.type].copy_assignable:
                    raise ValueError(
                        f"node '{node.name}' ephemeral output '{port.name}' requires "
                        f"copy-assignable type '{port.type}'"
                    )

    type_and_param_names = frozenset(
        {t.python_name for t in spec.types} | set(seen_param_structs.keys())
    )
    for node in spec.nodes:
        ports = resolve_node_ports(
            node, types_by_name, disallowed_input_names=type_and_param_names
        )
        if len(ports.outputs) > 1:
            _claim_symbol(
                exported_symbols,
                f"{node.name}Outputs",
                f"multi-output handle for node '{node.name}'",
            )


def _check_codegen_envelope(data: Mapping[str, Any]) -> None:
    """Enforce C++ codegen envelope rules not required by the neutral prep schema."""
    extra_keys = set(data) - {"schema_version", "types", "nodes"}
    if extra_keys:
        raise ValueError(
            f"registry payload contains unexpected top-level keys: {sorted(extra_keys)!r}"
        )
    raw_types = data.get("types")
    if isinstance(raw_types, list):
        for entry in raw_types:
            if isinstance(entry, Mapping):
                name = entry.get("name", "<unknown>")
                if "copy_assignable" not in entry or not isinstance(
                    entry["copy_assignable"], bool
                ):
                    raise ValueError(f"type '{name}': copy_assignable must be a bool")
                if "fields" in entry and not isinstance(entry["fields"], list):
                    raise ValueError(f"type '{name}': fields must be a list")
    raw_nodes = data.get("nodes")
    if isinstance(raw_nodes, list):
        for entry in raw_nodes:
            if isinstance(entry, Mapping):
                name = entry.get("name", "<unknown>")
                params = entry.get("params")
                if (
                    isinstance(params, Mapping)
                    and params.get("type") != "struct"
                    and "fields" in params
                ):
                    raise ValueError(f"node '{name}': scalar params must not declare fields")
                raw_methods = entry.get("methods")
                if isinstance(raw_methods, list):
                    for method in raw_methods:
                        if (
                            isinstance(method, Mapping)
                            and method.get("kind") == "event"
                            and "event_port" not in method
                        ):
                            mname = method.get("name", "<unknown>")
                            raise ValueError(
                                f"node '{name}' event method '{mname}' must declare event_port"
                            )


def load_registry(source: Mapping[str, Any] | str | Path) -> RegistrySpec:
    """Load a v2 registry via ``tapeout.registry`` and validate C++/Python codegen rules."""
    data = load_strict_json_object(source, context="registry", error_cls=ValueError)
    _check_codegen_envelope(data)
    spec = load_registry_schema(data)
    _validate_python_bindings(spec)
    return spec


__all__ = [
    "RESERVED_NODE_OUTPUT_PORTS",
    "RESERVED_PARAM_FIELDS",
    "RESERVED_STRUCT_FIELDS",
    "SCALAR_PARAM_TYPES",
    "SUPPORTED_SCHEMA_VERSION",
    "MethodSpec",
    "NodeSpec",
    "ParamBounds",
    "ParamFieldSpec",
    "ParamsSpec",
    "PortSpec",
    "RegistryError",
    "RegistrySpec",
    "ResolvedNodePorts",
    "TypeFieldSpec",
    "TypeSpec",
    "docstring_literal",
    "is_builtin_cpp_type",
    "load_registry",
    "require_module_path",
    "require_python_identifier",
    "resolve_node_ports",
    "unqualified_cpp_name",
]
