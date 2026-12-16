"""Template-based Python Scalar and StructValue type generator (open type set)."""

from __future__ import annotations

from pprint import pformat

from tapeout.codegen.magic_gen import render_type_methods, resolve_magic_spec
from tapeout.codegen.magic_spec import MagicSpec
from tapeout.codegen.params_gen import PARAM_PYTHON_TYPE
from tapeout.codegen.registry import (
    RegistrySpec,
    TypeSpec,
    docstring_literal,
    validate_python_bindings,
)


def _format_type_spec_payload(spec: TypeSpec) -> str:
    raw = pformat(spec.model_dump(mode="python", exclude_none=True), width=80, sort_dicts=False)
    if "\n" not in raw:
        return raw
    first, *rest = raw.splitlines()
    return "\n".join([first, *("        " + line for line in rest)])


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
        "    _to_type_spec = _to_rt.load_type_spec(",
        f"        {_format_type_spec_payload(spec)}",
        "    )",
        "",
        "    @_to_b.classmethod",
        "    def type_name(cls) -> _to_b.str:",
        f"        return {spec.name!r}",
        "",
        "    @_to_b.classmethod",
        "    def _make_value(",
        "        cls,",
        "        ref: _to.Link,",
        "        graph: _to.Graph,",
        "        *,",
        "        tags: _to_Tags | None = None,",
        "        value_type: _to_ValueType | None = None,",
        f"    ) -> {cls}[_to.Value]:",
        "        return cls(ref, graph, tags=tags, value_type=value_type)",
        "",
        "    @_to_b.classmethod",
        "    def _make_event(",
        "        cls,",
        "        ref: _to.EventRef,",
        "        graph: _to.Graph,",
        "        *,",
        "        tags: _to_Tags | None = None,",
        "        value_type: _to_ValueType | None = None,",
        f"    ) -> {cls}[_to.Event]:",
        f'        return _to_cast("{cls}[_to.Event]", cls(',
        "            ref, graph, tags=tags, value_type=value_type",
        "        ))",
    ]

    if spec.is_parameterized:
        param_sig: list[str] = []
        dict_entries: list[str] = []
        forward_kwargs: list[str] = []
        for np_spec in spec.nttp_params:
            py_t = "_to_Any" if np_spec.is_struct else PARAM_PYTHON_TYPE[np_spec.type]
            param_sig.append(f"        {np_spec.name}: {py_t},")
            dict_entries.append(f"{np_spec.name!r}: {np_spec.name}")
            forward_kwargs.append(f"{np_spec.name}={np_spec.name}")
        args_dict = "{" + ", ".join(dict_entries) + "}"
        fwd_str = ", ".join(forward_kwargs)
        lines.extend(
            [
                "",
                f"    def trigger_like(self, event_source: _to.EventEdge) -> {cls}[_to.Event]:",
                f'        return _to_cast("{cls}[_to.Event]", _to_b.type(self)(',
                "            _to.make_linked_event_ref(self, event_source),",
                "            self._graph,",
                "            value_type=self._value_type,",
                "        ))",
                "",
                "    @_to_b.classmethod",
                "    def external(",
                "        cls,",
                "        name: _to_b.str,",
                "        *,",
                *param_sig,
                "        graph: _to.Graph | None = None,",
                f"    ) -> {cls}[_to.External]:",
                "        _to_g = _to.resolve_graph(graph)",
                "        _to_vt = _to_rt.build_parameterized_type(",
                f"            cls._to_type_spec, {args_dict}",
                "        )",
                "        _to_rt.record_contracts(_to_g, _to_TYPE_CONTRACTS[cls.type_name()])",
                "        _to_g.declare_scalar_external(name, _to_vt)",
                "        _to_ext = _to.ExternalRef(name)",
                f'        return _to_cast("{cls}[_to.External]", cls(',
                "            _to.EventRef(trigger=_to_ext, data=_to_ext),",
                "            _to_g,",
                "            value_type=_to_vt,",
                "        ))",
                "",
                "    @_to_b.classmethod",
                "    def _make_external_tensor(",
                "        cls,",
                "        name: _to_b.str,",
                "        shape: _to_b.tuple[_to_b.int, ...],",
                "        graph: _to.Graph,",
                "        /,",
                "        *,",
                *param_sig,
                "    ) -> _to.Tensor[",
                f"        {cls}[_to.Value], _to_b.tuple[_to_b.int, ...], _to.External",
                "    ]:",
                "        _to_vt = _to_rt.build_parameterized_type(",
                f"            cls._to_type_spec, {args_dict}",
                "        )",
                "        _to_rt.record_contracts(graph, _to_TYPE_CONTRACTS[cls.type_name()])",
                "        _to_decl = graph.declare_tensor_external(name, _to_vt, shape)",
                "        assert _to_decl.shape is not None",
                "        _to_ext = _to.ExternalRef(name)",
                "        return _to.Tensor(",
                "            cls,",
                "            graph,",
                "            spec=_to_rt.TensorSpec(",
                "                ref=_to.EventRef(trigger=_to_ext, data=_to_ext),",
                "                shape=_to_decl.shape,",
                "            ),",
                "            element_value_type=_to_vt,",
                "        )",
                "",
                "    @_to_b.classmethod",
                "    def external_tensor(",
                "        cls,",
                "        name: _to_b.str,",
                "        shape: _to_b.tuple[_to_b.int, ...],",
                "        *,",
                *param_sig,
                "        graph: _to.Graph | None = None,",
                "    ) -> _to.Tensor[",
                f"        {cls}[_to.Value], _to_b.tuple[_to_b.int, ...], _to.External",
                "    ]:",
                "        return cls._make_external_tensor(",
                f"            name, shape, _to.resolve_graph(graph), {fwd_str}",
                "        )",
            ]
        )
    else:
        lines.extend(
            [
                "",
                "    @_to_b.classmethod",
                "    def _make_external(",
                "        cls, name: _to_b.str, graph: _to.Graph",
                f"    ) -> {cls}[_to.External]:",
                "        _to_rt.record_contracts(graph, _to_TYPE_CONTRACTS[cls.type_name()])",
                "        _to_vt = _to_ValueType.plain(cls.type_name())",
                "        graph.declare_scalar_external(name, _to_vt)",
                "        _to_ext = _to.ExternalRef(name)",
                f'        return _to_cast("{cls}[_to.External]", cls(',
                "            _to.EventRef(trigger=_to_ext, data=_to_ext),",
                "            graph,",
                "            value_type=_to_vt,",
                "        ))",
                "",
                f"    def trigger_like(self, event_source: _to.EventEdge) -> {cls}[_to.Event]:",
                f'        return _to_cast("{cls}[_to.Event]", _to_b.type(self)(',
                "            _to.make_linked_event_ref(self, event_source),",
                "            self._graph,",
                "            value_type=self._value_type,",
                "        ))",
                "",
                "    @_to_b.classmethod",
                "    def external(",
                "        cls, name: _to_b.str, *, graph: _to.Graph | None = None",
                f"    ) -> {cls}[_to.External]:",
                "        return cls._make_external(name, _to.resolve_graph(graph))",
                "",
                "    @_to_b.classmethod",
                "    def _make_external_tensor(",
                "        cls,",
                "        name: _to_b.str,",
                "        shape: _to_b.tuple[_to_b.int, ...],",
                "        graph: _to.Graph,",
                "        /,",
                "    ) -> _to.Tensor[",
                f"        {cls}[_to.Value], _to_b.tuple[_to_b.int, ...], _to.External",
                "    ]:",
                "        _to_rt.record_contracts(graph, _to_TYPE_CONTRACTS[cls.type_name()])",
                "        _to_vt = _to_ValueType.plain(cls.type_name())",
                "        _to_decl = graph.declare_tensor_external(name, _to_vt, shape)",
                "        assert _to_decl.shape is not None",
                "        _to_ext = _to.ExternalRef(name)",
                "        return _to.Tensor(",
                "            cls,",
                "            graph,",
                "            spec=_to_rt.TensorSpec(",
                "                ref=_to.EventRef(trigger=_to_ext, data=_to_ext),",
                "                shape=_to_decl.shape,",
                "            ),",
                "            element_value_type=_to_vt,",
                "        )",
                "",
                "    @_to_b.classmethod",
                "    def external_tensor(",
                "        cls,",
                "        name: _to_b.str,",
                "        shape: _to_b.tuple[_to_b.int, ...],",
                "        *,",
                "        graph: _to.Graph | None = None,",
                "    ) -> _to.Tensor[",
                f"        {cls}[_to.Value], _to_b.tuple[_to_b.int, ...], _to.External",
                "    ]:",
                "        return cls._make_external_tensor(name, shape, _to.resolve_graph(graph))",
            ]
        )

    for field in spec.fields:
        field_py_type = type_py_names[field.type]
        lines.extend(
            [
                "",
                "    @_to_b.property",
                f"    def {field.name}(self) -> {field_py_type}:",
                "        _to_rt.record_contracts(",
                "            self._graph,",
                f"            _to_TYPE_CONTRACTS[{field.type!r}],",
                "        )",
                f"        return self._field({field.name!r}, {field_py_type})",
            ]
        )

    if methods_code:
        lines.extend(["", methods_code])

    return "\n".join(lines)


def render_type_contracts_block(registry: RegistrySpec) -> str:
    """Render module-level precomputed transitive value-family contract closure."""
    lines = ["_to_TYPE_CONTRACTS = _to_rt.precompute_type_contracts(("]
    for spec in registry.types:
        lines.append(f"    {spec.python_name}._to_type_spec,")
    lines.append("))")
    return "\n".join(lines)


def generate_types_code(
    registry: RegistrySpec,
    *,
    magic: MagicSpec | None = None,
) -> str:
    """Generate a standalone Python module defining all value/struct types in ``registry``."""
    validate_python_bindings(registry)
    resolved_magic = resolve_magic_spec(registry, magic) if magic is not None else None
    type_py_names = {t.name: t.python_name for t in registry.types}
    has_types = bool(registry.types)
    has_struct_type_nttp = any(
        np.is_struct for t in registry.types for np in t.nttp_params
    )
    needs_overload = resolved_magic is not None and resolved_magic.needs_overload

    header: list[str] = [
        '"""Generated Tapeout value types — DO NOT EDIT."""',
        "",
        "from __future__ import annotations",
    ]
    if has_types:
        typing_lines: list[str] = []
        if has_struct_type_nttp:
            typing_lines.append("from typing import Any as _to_Any")
        typing_lines.append("from typing import Generic as _to_Generic")
        typing_lines.append("from typing import cast as _to_cast")
        if needs_overload:
            typing_lines.append("from typing import overload as _to_overload")
        local_lines = [
            "import tapeout as _to",
            "import tapeout.codegen.runtime as _to_rt",
            "from tapeout.ir.tags import Tags as _to_Tags",
            "from tapeout.registry.structural import ValueType as _to_ValueType",
        ]
        header.extend(
            [
                "",
                "import builtins as _to_b",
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
    for spec in registry.types:
        methods_code = (
            render_type_methods(spec.name, resolved_magic)
            if resolved_magic is not None
            else ""
        )
        body_blocks.append(render_type_class(spec, type_py_names, methods_code=methods_code))

    if has_types:
        body_blocks.append(render_type_contracts_block(registry))

    exports = sorted(["REGISTRY_HASH", *(t.python_name for t in registry.types)])
    body_blocks.append("\n".join(["__all__ = [", *(f'    "{name}",' for name in exports), "]"]))
    return "\n".join(header) + "\n\n" + "\n\n\n".join(body_blocks) + "\n"
