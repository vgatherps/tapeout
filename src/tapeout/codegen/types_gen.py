"""Template-based Python Scalar and StructValue type generator (open type set)."""

from __future__ import annotations

from tapeout.codegen.magic_gen import (
    render_literal_helpers,
    render_type_methods,
    resolve_magic_spec,
)
from tapeout.codegen.magic_spec import MagicSpec
from tapeout.codegen.registry import (
    RegistrySpec,
    TypeSpec,
    docstring_literal,
    require_module_path,
)


def render_type_class(
    spec: TypeSpec,
    type_py_names: dict[str, str],
    *,
    methods_code: str = "",
) -> str:
    """Render one covariant ``Scalar[L]`` or ``StructValue[L]`` subclass."""
    cls = spec.python_name
    base = "_to.StructValue[_to_L]" if spec.kind == "struct" else "_to.Scalar[_to_L]"
    doc = spec.doc or f"Generated {spec.kind} value type for C++ `{spec.cpp_type}`."

    lines = [
        f"class {cls}({base}, _to_Generic[_to_L]):",
        f"    {docstring_literal(doc)}",
        "",
        "    @classmethod",
        "    def type_name(cls) -> str:",
        f"        return {spec.name!r}",
        "",
        "    @classmethod",
        "    def _make_value(",
        "        cls,",
        "        ref: _to.Link,",
        "        graph: _to.Graph,",
        "        *,",
        "        tags: _to_Tags | None = None,",
        f"    ) -> {cls}[_to.Value]:",
        f"        return {cls}(ref, graph, tags=tags)",
        "",
        "    @classmethod",
        "    def _make_event(",
        "        cls,",
        "        ref: _to.EventRef,",
        "        graph: _to.Graph,",
        "        *,",
        "        tags: _to_Tags | None = None,",
        f"    ) -> {cls}[_to.Event]:",
        f"        return {cls}(ref, graph, tags=tags)",
        "",
        "    @classmethod",
        f"    def _make_external(cls, name: str, graph: _to.Graph) -> {cls}[_to.External]:",
        "        graph.declare_scalar_external(name, cls.type_name())",
        "        _to_ext = _to.ExternalRef(name)",
        f"        return {cls}(_to.EventRef(trigger=_to_ext, data=_to_ext), graph)",
        "",
        f"    def trigger_like(self, event_source: _to.EventEdge) -> {cls}[_to.Event]:",
        f"        return {cls}(_to.make_linked_event_ref(self, event_source), self._graph)",
        "",
        "    @classmethod",
        "    def external(",
        "        cls, name: str, *, graph: _to.Graph | None = None",
        f"    ) -> {cls}[_to.External]:",
        "        return cls._make_external(name, _to.resolve_graph(graph))",
    ]

    for field in spec.fields:
        field_py_type = type_py_names[field.type]
        lines.extend(
            [
                "",
                "    @property",
                f"    def {field.name}(self) -> {field_py_type}:",
                f"        return self._field({field.name!r}, {field_py_type})",
            ]
        )

    if methods_code:
        lines.extend(["", methods_code])

    return "\n".join(lines)


def generate_types_code(
    registry: RegistrySpec,
    *,
    magic: MagicSpec | None = None,
    nodes_module: str | None = None,
    params_module: str | None = None,
) -> str:
    """Generate a standalone Python module defining all value/struct types in ``registry``."""
    if nodes_module is not None:
        require_module_path(nodes_module, context="nodes_module")
    if params_module is not None:
        require_module_path(params_module, context="params_module")

    resolved_magic = resolve_magic_spec(registry, magic) if magic is not None else None
    type_py_names = {t.name: t.python_name for t in registry.types}
    has_types = bool(registry.types)
    needs_overload = resolved_magic is not None and resolved_magic.needs_overload
    needs_runtime = resolved_magic is not None and resolved_magic.needs_runtime

    header: list[str] = [
        '"""Generated Tapeout value types — DO NOT EDIT."""',
        "",
        "from __future__ import annotations",
    ]
    if has_types:
        typing_lines = ["from typing import Generic as _to_Generic"]
        if needs_overload:
            typing_lines.append("from typing import overload as _to_overload")
        local_lines = ["import tapeout as _to"]
        if needs_runtime:
            local_lines.append("import tapeout.codegen.runtime as _to_rt")
        local_lines.append("from tapeout.ir.tags import Tags as _to_Tags")
        header.extend(
            [
                "",
                *typing_lines,
                "",
                "from typing_extensions import TypeVar as _to_TypeVar",
                "",
                *local_lines,
            ]
        )

    body_preamble = [f'REGISTRY_HASH = "{registry.fingerprint}"']
    if has_types:
        body_preamble.append(
            '_to_L = _to_TypeVar("_to_L", covariant=True, bound=_to.Value, default=_to.Value)'
        )

    body_blocks = ["\n".join(body_preamble)]
    if resolved_magic is not None:
        body_blocks.extend(
            render_literal_helpers(
                resolved_magic,
                nodes_module=nodes_module,
                params_module=params_module,
            )
        )
    for spec in registry.types:
        methods_code = (
            render_type_methods(spec.name, resolved_magic, nodes_module=nodes_module)
            if resolved_magic is not None
            else ""
        )
        body_blocks.append(render_type_class(spec, type_py_names, methods_code=methods_code))

    exports = sorted(["REGISTRY_HASH", *(t.python_name for t in registry.types)])
    body_blocks.append("\n".join(["__all__ = [", *(f'    "{name}",' for name in exports), "]"]))
    return "\n".join(header) + "\n\n" + "\n\n\n".join(body_blocks) + "\n"
