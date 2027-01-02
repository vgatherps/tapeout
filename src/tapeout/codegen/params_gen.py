"""Template-based frozen Pydantic BaseModel parameter struct generator."""

from __future__ import annotations

from tapeout.codegen.registry import (
    ParamsSpec,
    RegistrySpec,
    docstring_literal,
    validate_python_bindings,
)

PARAM_PYTHON_TYPE: dict[str, str] = {
    "f64": "_to_b.float",
    "f32": "_to_b.float",
    "i64": "_to_b.int",
    "u64": "_to_b.int",
    "bool": "_to_b.bool",
    "string": "_to_b.str",
}

PARAM_VALIDATOR: dict[str, str] = {
    "f64": "validate_f64",
    "f32": "validate_f32",
    "i64": "validate_i64",
    "u64": "validate_u64",
    "bool": "validate_bool",
    "string": "validate_str",
}


def collect_param_structs(registry: RegistrySpec) -> tuple[ParamsSpec, ...]:
    """Return deduplicated struct ParamsSpecs across all types and nodes in deterministic order."""
    seen: dict[str, ParamsSpec] = {}
    for type_spec in registry.types:
        for np_spec in type_spec.nttp_params:
            if np_spec.is_struct:
                seen.setdefault(np_spec.python_struct_name, np_spec)
    for node in registry.nodes:
        if node.params is not None:
            for spec in node.params.param_structs():
                seen.setdefault(spec.python_struct_name, spec)
        for np_spec in node.nttp_params:
            if np_spec.is_struct:
                seen.setdefault(np_spec.python_struct_name, np_spec)
    return tuple(seen.values())


def render_param_struct(spec: ParamsSpec) -> str:
    """Render one frozen Pydantic BaseModel for a C++ param struct with strict field checks."""
    cls = spec.python_struct_name
    doc = f"Generated parameter struct for C++ `{spec.cpp_type}`."
    lines = [
        f"class {cls}(_to_pydantic.BaseModel):",
        f"    {docstring_literal(doc)}",
        "",
        '    model_config = _to_pydantic.ConfigDict(frozen=True, extra="forbid")',
    ]
    lines.append("")
    for f in spec.fields:
        py_t = f.python_struct_name if f.is_struct else PARAM_PYTHON_TYPE[f.type]
        lines.append(f"    {f.name}: {py_t}")

    for f in spec.fields:
        if f.type not in PARAM_PYTHON_TYPE:
            continue
        py_t = PARAM_PYTHON_TYPE[f.type]
        validator = PARAM_VALIDATOR[f.type]
        lines.extend(
            [
                "",
                f'    @_to_pydantic.field_validator({f.name!r}, mode="before")',
                "    @_to_b.classmethod",
                f"    def _to_validate_{f.name}(cls, v: _to_Any) -> {py_t}:",
                f"        return _to_rt.{validator}({f.name!r}, v, as_value_error=True)",
            ]
        )
    return "\n".join(lines)


def generate_params_code(registry: RegistrySpec) -> str:
    """Generate a standalone Python module defining all param structs in ``registry``."""
    validate_python_bindings(registry)
    structs = collect_param_structs(registry)

    header_lines = [
        '"""Generated Tapeout parameter structs — DO NOT EDIT."""',
        "",
        "from __future__ import annotations",
    ]
    if structs:
        header_lines.extend(["", "import builtins as _to_b", "from typing import Any as _to_Any"])
        header_lines.extend(["", "import pydantic as _to_pydantic"])
        header_lines.extend(["", "import tapeout.codegen.runtime as _to_rt"])

    body_blocks = [f'REGISTRY_HASH = "{registry.fingerprint}"']
    for spec in structs:
        body_blocks.append(render_param_struct(spec))

    exports = sorted(["REGISTRY_HASH", *(s.python_struct_name for s in structs)])
    body_blocks.append("\n".join(["__all__ = [", *(f'    "{name}",' for name in exports), "]"]))
    return "\n".join(header_lines) + "\n\n" + "\n\n\n".join(body_blocks) + "\n"
