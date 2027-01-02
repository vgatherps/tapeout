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


def param_annotation(t: ParamsSpec, *, struct_prefix: str = "") -> str:
    if t.type in PARAM_PYTHON_TYPE:
        return f"_to_rt.{t.type.upper()}"
    if t.is_struct:
        return struct_prefix + t.python_struct_name
    assert t.item is not None
    item = param_annotation(t.item, struct_prefix=struct_prefix)
    if t.type == "optional":
        return f"{item} | None"
    if t.type == "matrix":
        row = f"_to_rt.Annotated[_to_rt.Sequence[{item}], _to_rt.SEQUENCE]"
        return f"_to_rt.Annotated[_to_rt.Sequence[{row}], _to_rt.MATRIX_ROWS, _to_rt.MATRIX]"
    length = f", _to_rt.length({t.length})" if t.type == "array" else ""
    return f"_to_rt.Annotated[_to_rt.Sequence[{item}], _to_rt.SEQUENCE{length}, _to_rt.TUPLE]"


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
        default = " = None" if f.type == "optional" else ""
        annotation = param_annotation(f, struct_prefix="_to_model_")
        lines.append(f"    {f.name}: {annotation}{default}")
    # Pydantic resolves annotations in the class scope, where a field can hide its type.
    lines.extend(["", "", f"_to_model_{cls} = {cls}"])
    return "\n".join(lines)


def generate_params_code(registry: RegistrySpec) -> str:
    """Generate a standalone Python module defining all param structs in ``registry``."""
    validate_python_bindings(registry)
    structs = collect_param_structs(registry)

    header_lines = [
        '"""Generated Tapeout parameter structs — DO NOT EDIT."""',
        "",
        "# ruff: noqa: E501",
        "",
        "from __future__ import annotations",
    ]
    if structs:
        header_lines.extend(["", "import pydantic as _to_pydantic"])
        header_lines.extend(["", "import tapeout.codegen.runtime as _to_rt"])

    body_blocks = [f'REGISTRY_HASH = "{registry.fingerprint}"']
    for spec in structs:
        body_blocks.append(render_param_struct(spec))

    exports = sorted(["REGISTRY_HASH", *(s.python_struct_name for s in structs)])
    body_blocks.append("\n".join(["__all__ = [", *(f'    "{name}",' for name in exports), "]"]))
    return "\n".join(header_lines) + "\n\n" + "\n\n\n".join(body_blocks) + "\n"
