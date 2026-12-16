"""Python codegen validation and port resolution over the neutral ``tapeout.registry`` schema."""

from __future__ import annotations

import keyword
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tapeout.registry import (
    SCALAR_PARAM_TYPES,
    SUPPORTED_SCHEMA_VERSION,
    MethodSpec,
    NodeSpec,
    NttpParamSpec,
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

RESERVED_STRUCT_FIELDS: frozenset[str] = frozenset(
    {
        "graph",
        "ref",
        "is_event",
        "is_external",
        "type_name",
        "value_type",
        "split",
        "trigger_like",
        "external",
        "external_tensor",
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


def require_python_identifier(name: str, *, context: str) -> str:
    """Ensure ``name`` is a valid, non-keyword, non-private-prefix Python identifier."""
    if not name or not name.isidentifier() or keyword.iskeyword(name) or name == "__debug__":
        raise ValueError(f"invalid Python identifier {name!r} for {context}")
    if name == "_to" or name.startswith("_to_"):
        raise ValueError(f"identifier {name!r} for {context} uses reserved '_to' name/prefix")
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
    tensor_inputs: tuple[PortSpec, ...] = ()
    param_port_name: str | None = None
    nttp_params: tuple[NttpParamSpec, ...] = ()
    explicit_nttp_params: tuple[NttpParamSpec, ...] = ()
    inferred_nttp_params: tuple[NttpParamSpec, ...] = ()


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
    tensor_inputs: dict[str, PortSpec],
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
        target = scalar_inputs
        others = (tensor_inputs, event_inputs)
    elif port.kind == "tensor":
        target = tensor_inputs
        others = (scalar_inputs, event_inputs)
    elif port.kind == "event_payload":
        target = event_inputs
        others = (scalar_inputs, tensor_inputs)
    else:
        raise ValueError(
            f"node '{node.name}' read port '{port.name}' has unsupported codegen kind {port.kind!r}"
        )
    if any(port.name in other for other in others):
        raise ValueError(f"node '{node.name}' port '{port.name}' mixes incompatible input kinds")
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
    if port.kind not in ("scalar", "event", "tensor"):
        raise ValueError(
            f"node '{node.name}' write port '{port.name}' has unsupported codegen "
            f"kind {port.kind!r}"
        )
    if port.kind == "tensor" and (port.dims is None or any(d is None for d in port.dims)):
        raise ValueError(
            f"node '{node.name}' tensor output port '{port.name}' must declare complete "
            f"concrete or symbolic dims without wildcards, got dims={port.dims!r}"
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
    known_types: set[str],
    *,
    disallowed_input_names: frozenset[str] = frozenset(),
) -> ResolvedNodePorts:
    """Aggregate ports across ``node`` methods and enforce Python binding naming rules."""
    scalar_inputs: dict[str, PortSpec] = {}
    tensor_inputs: dict[str, PortSpec] = {}
    event_inputs: dict[str, PortSpec] = {}
    outputs: dict[str, PortSpec] = {}
    param_port_name: str | None = None

    # 1. Partition ports across methods into param, scalar/tensor/event inputs, and outputs.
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
                _register_read_port(
                    node, port, scalar_inputs, tensor_inputs, event_inputs, disallowed_input_names
                )
            else:
                _register_write_port(node, port, outputs)

    # 2. Validate nttp_params naming rules (explicit params become factory kwargs).
    explicit_nttps = node.explicit_nttp_params()
    inferred_nttps = node.inferred_nttp_params()
    nttp_names: set[str] = set()
    for np_spec in node.nttp_params:
        require_python_identifier(np_spec.name, context=f"node '{node.name}' NTTP parameter")
        if np_spec.source != "inferred":
            if np_spec.name == "graph":
                raise ValueError(
                    f"node '{node.name}' NTTP parameter 'graph' collides with reserved kwarg"
                )
            if np_spec.name in disallowed_input_names:
                raise ValueError(
                    f"node '{node.name}' NTTP parameter {np_spec.name!r} collides with generated "
                    f"type/param symbol"
                )
        nttp_names.add(np_spec.name)

    # 3. Enforce param/NTTP/input/output non-overlap and multi-output reserved member names.
    all_inputs = set(scalar_inputs) | set(tensor_inputs) | set(event_inputs)
    if node.params is not None and param_port_name is None:
        raise ValueError(
            f"node '{node.name}' declares params without a corresponding param port in methods"
        )
    if param_port_name is not None and (
        param_port_name in all_inputs or param_port_name in nttp_names
    ):
        raise ValueError(
            f"node '{node.name}' param port {param_port_name!r} collides with an input port"
        )
    nttp_overlap = nttp_names & (all_inputs | set(outputs))
    if nttp_overlap:
        raise ValueError(
            f"node '{node.name}' NTTP parameter(s) {sorted(nttp_overlap)!r} collide with data ports"
        )
    overlap = all_inputs & set(outputs)
    if overlap:
        raise ValueError(
            f"node '{node.name}' port(s) {sorted(overlap)!r} appear as both read and write"
        )
    if len(outputs) > 1:
        outputs_cls = f"{node.name}Outputs"
        explicit_names = {np.name for np in explicit_nttps}
        if (
            outputs_cls in all_inputs
            or outputs_cls in explicit_names
            or param_port_name == outputs_cls
        ):
            raise ValueError(
                f"multi-output node '{node.name}' argument {outputs_cls!r} collides with "
                f"generated NodeOutputs handle class"
            )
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
        tensor_inputs=tuple(tensor_inputs.values()),
        param_port_name=param_port_name,
        nttp_params=node.nttp_params,
        explicit_nttp_params=explicit_nttps,
        inferred_nttp_params=inferred_nttps,
    )


def _claim_symbol(symbols: dict[str, str], name: str, owner: str) -> None:
    existing = symbols.get(name)
    if existing is not None:
        raise ValueError(
            f"Python symbol collision {name!r}: already claimed by {existing}, "
            f"cannot also assign to {owner}"
        )
    symbols[name] = owner


def _param_struct_signature(spec: ParamsSpec) -> tuple[Any, ...]:
    return (
        spec.cpp_type,
        spec.cpp_header,
        spec.type,
        tuple((f.name, f.type, f.doc, f.bounds) for f in spec.fields),
        spec.bounds,
    )


def _param_field_cpp_types_conflict(a: ParamsSpec, b: ParamsSpec) -> bool:
    return any(
        fa.cpp_type is not None and fb.cpp_type is not None and fa.cpp_type != fb.cpp_type
        for fa, fb in zip(a.fields, b.fields, strict=False)
    )


def _register_param_struct(
    spec: ParamsSpec,
    seen_param_structs: dict[str, ParamsSpec],
    exported_symbols: dict[str, str],
) -> None:
    sname = spec.python_struct_name
    require_python_identifier(sname, context=f"param struct '{spec.cpp_type}'")
    for pfield in spec.fields:
        require_python_identifier(pfield.name, context=f"param struct '{spec.cpp_type}' field")
        if pfield.name.startswith("_") or pfield.name in RESERVED_PARAM_FIELDS:
            raise ValueError(
                f"param struct '{spec.cpp_type}' field {pfield.name!r} collides "
                f"with reserved Pydantic BaseModel member"
            )
    prev_param = seen_param_structs.get(sname)
    if prev_param is not None:
        if _param_struct_signature(prev_param) != _param_struct_signature(
            spec
        ) or _param_field_cpp_types_conflict(prev_param, spec):
            raise ValueError(
                f"param struct {sname!r} declared inconsistently across nodes: "
                f"{prev_param.cpp_type!r} vs {spec.cpp_type!r}"
            )
    else:
        _claim_symbol(exported_symbols, sname, f"param struct '{spec.cpp_type}'")
        seen_param_structs[sname] = spec


def validate_python_bindings(spec: RegistrySpec) -> None:
    """Enforce Python identifier, reserved-member, and symbol-uniqueness rules on ``spec``."""
    exported_symbols: dict[str, str] = {
        "REGISTRY_HASH": "module constant",
        "graph": "reserved factory keyword argument",
    }
    known_types: set[str] = set()
    seen_param_structs: dict[str, ParamsSpec] = {}

    for type_spec in spec.types:
        require_python_identifier(type_spec.python_name, context=f"value type '{type_spec.name}'")
        _claim_symbol(exported_symbols, type_spec.python_name, f"value type '{type_spec.name}'")
        known_types.add(type_spec.name)
        for field in type_spec.fields:
            require_python_identifier(field.name, context=f"struct type '{type_spec.name}' field")
            if field.name.startswith("_") or field.name in RESERVED_STRUCT_FIELDS:
                raise ValueError(
                    f"struct type '{type_spec.name}' field '{field.name}' collides with reserved "
                    f"Edge/Scalar member"
                )
        for np_spec in type_spec.nttp_params:
            require_python_identifier(
                np_spec.name, context=f"value type '{type_spec.name}' NTTP parameter"
            )
            if np_spec.name in ("cls", "name", "shape", "graph"):
                raise ValueError(
                    f"value type '{type_spec.name}' NTTP parameter {np_spec.name!r} collides "
                    f"with reserved external()/external_tensor() argument"
                )
            if np_spec.is_struct:
                _register_param_struct(np_spec, seen_param_structs, exported_symbols)

    for node in spec.nodes:
        if "<" in node.name or ">" in node.name:
            raise ValueError(
                f"C++ template specialization node name {node.name!r} is not a valid Python "
                f"identifier; register a Python-valid alias or untemplated name"
            )
        require_python_identifier(node.name, context="node name")
        _claim_symbol(exported_symbols, node.name, f"node '{node.name}'")

        if node.params is not None and node.params.is_struct:
            _register_param_struct(node.params, seen_param_structs, exported_symbols)
        for np_spec in node.nttp_params:
            if np_spec.is_struct:
                _register_param_struct(np_spec, seen_param_structs, exported_symbols)

        for method in node.methods:
            if method.kind not in _CODEGEN_METHOD_KINDS:
                raise ValueError(
                    f"node '{node.name}' has unsupported codegen method kind {method.kind!r}"
                )

    type_and_param_names = frozenset(
        {t.python_name for t in spec.types} | set(seen_param_structs.keys())
    )
    for node in spec.nodes:
        ports = resolve_node_ports(
            node, known_types, disallowed_input_names=type_and_param_names
        )
        if len(ports.outputs) > 1:
            _claim_symbol(
                exported_symbols,
                f"{node.name}Outputs",
                f"multi-output handle for node '{node.name}'",
            )


_validate_python_bindings = validate_python_bindings


def load_registry(source: Mapping[str, Any] | str | Path) -> RegistrySpec:
    """Load a v2 registry via ``tapeout.registry`` and validate Python codegen bindings."""
    spec = load_registry_schema(source)
    validate_python_bindings(spec)
    return spec


__all__ = [
    "RESERVED_NODE_OUTPUT_PORTS",
    "RESERVED_PARAM_FIELDS",
    "RESERVED_STRUCT_FIELDS",
    "SCALAR_PARAM_TYPES",
    "SUPPORTED_SCHEMA_VERSION",
    "MethodSpec",
    "NodeSpec",
    "NttpParamSpec",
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
    "load_registry",
    "require_module_path",
    "require_python_identifier",
    "resolve_node_ports",
    "unqualified_cpp_name",
    "validate_python_bindings",
]
