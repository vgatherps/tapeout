"""Template-based frozen Pydantic BaseModel parameter struct generator."""

from __future__ import annotations

from tapeout.codegen.registry import ParamsSpec, RegistrySpec, docstring_literal

PARAM_PYTHON_TYPE: dict[str, str] = {
    "f64": "float",
    "f32": "float",
    "i64": "int",
    "u64": "int",
    "bool": "bool",
    "string": "str",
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
    """Return deduplicated struct ParamsSpecs across all nodes in deterministic order."""
    seen: dict[str, ParamsSpec] = {}
    for node in registry.nodes:
        if node.params is not None and node.params.is_struct:
            sname = node.params.python_struct_name
            seen.setdefault(sname, node.params)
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
    if not spec.fields:
        return "\n".join(lines)

    lines.append("")
    for f in spec.fields:
        py_t = PARAM_PYTHON_TYPE[f.type]
        lines.append(f"    {f.name}: {py_t}")

    for f in spec.fields:
        py_t = PARAM_PYTHON_TYPE[f.type]
        validator = PARAM_VALIDATOR[f.type]
        lines.extend(
            [
                "",
                f'    @_to_pydantic.field_validator({f.name!r}, mode="before")',
                "    @classmethod",
                f"    def _to_validate_{f.name}(cls, v: _to_Any) -> {py_t}:",
                f"        return _to_rt.{validator}({f.name!r}, v, as_value_error=True)",
            ]
        )
    return "\n".join(lines)


def generate_params_code(registry: RegistrySpec) -> str:
    """Generate a standalone Python module defining all param structs in ``registry``."""
    structs = collect_param_structs(registry)
    has_fields = any(bool(s.fields) for s in structs)

    header_lines = [
        '"""Generated Tapeout parameter structs — DO NOT EDIT."""',
        "",
        "from __future__ import annotations",
    ]
    if has_fields:
        header_lines.extend(["", "from typing import Any as _to_Any"])
    if structs:
        header_lines.extend(["", "import pydantic as _to_pydantic"])
    if has_fields:
        header_lines.extend(["", "import tapeout.codegen.runtime as _to_rt"])

    body_blocks = [f'REGISTRY_HASH = "{registry.fingerprint}"']
    for spec in structs:
        body_blocks.append(render_param_struct(spec))

    exports = sorted(["REGISTRY_HASH", *(s.python_struct_name for s in structs)])
    body_blocks.append("\n".join(["__all__ = [", *(f'    "{name}",' for name in exports), "]"]))
    return "\n".join(header_lines) + "\n\n" + "\n\n\n".join(body_blocks) + "\n"
