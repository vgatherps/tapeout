"""Template-based frozen dataclass parameter struct generator."""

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


def collect_param_structs(registry: RegistrySpec) -> tuple[ParamsSpec, ...]:
    """Return deduplicated struct ParamsSpecs across all nodes in deterministic order."""
    seen: dict[str, ParamsSpec] = {}
    for node in registry.nodes:
        if node.params is not None and node.params.is_struct:
            sname = node.params.python_struct_name
            seen.setdefault(sname, node.params)
    return tuple(seen.values())


def render_param_struct(spec: ParamsSpec) -> str:
    """Render one frozen dataclass for a C++ param struct with strict ``__post_init__`` checks."""
    cls = spec.python_struct_name
    doc = f"Generated parameter struct for C++ `{spec.cpp_type}`."
    lines = [
        "@_to_dataclass(frozen=True)",
        f"class {cls}:",
        f"    {docstring_literal(doc)}",
    ]
    if not spec.fields:
        return "\n".join(lines)

    lines.append("")
    for f in spec.fields:
        py_t = PARAM_PYTHON_TYPE[f.type]
        lines.append(f"    {f.name}: {py_t}")

    lines.extend(["", "    def __post_init__(self) -> None:"])
    for f in spec.fields:
        lines.extend(
            [
                "        object.__setattr__(",
                "            self,",
                f"            {f.name!r},",
                f"            _to_rt.validate_scalar_param({f.name!r}, self.{f.name}, {f.type!r}),",
                "        )",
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
    if structs:
        header_lines.extend(["", "from dataclasses import dataclass as _to_dataclass"])
    if has_fields:
        header_lines.extend(["", "import tapeout.codegen.runtime as _to_rt"])

    body_blocks = [f'REGISTRY_HASH = "{registry.fingerprint}"']
    for spec in structs:
        body_blocks.append(render_param_struct(spec))

    exports = sorted(["REGISTRY_HASH", *(s.python_struct_name for s in structs)])
    body_blocks.append("\n".join(["__all__ = [", *(f'    "{name}",' for name in exports), "]"]))
    return "\n".join(header_lines) + "\n\n" + "\n\n\n".join(body_blocks) + "\n"
