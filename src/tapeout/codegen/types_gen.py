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
        "    _to_contracts: _to_rt.TypeContracts",
        "    _to_type_spec = _to_rt.load_type_spec(",
        f"        {_format_type_spec_payload(spec)}",
        "    )",
        "",
        "    @_to_b.classmethod",
        "    def type_name(cls) -> _to_b.str:",
        f"        return {spec.name!r}",
        "",
    ]

    # Constructor overloads belong on the concrete class. An inherited __init__
    # loses the specialized self type when mypy infers the link kind from a ref.
    for receiver, source in (
        (f"self: {cls}[_to.External]", "_to_scalar._ScalarSource[_to.External]"),
        (f"self: {cls}[_to.Event]", "_to.EventRef | _to_scalar._ScalarSource[_to.Event]"),
        (f"self: {cls}[_to.Value]", "_to.Endpoint | _to_scalar._ScalarSource[_to.Value]"),
    ):
        lines.extend([
            "    @_to_overload",
            "    def __init__(",
            f"        {receiver},",
            f"        ref: {source},",
            "        graph: _to.Graph,",
            "        **options: _to_Unpack[_to_scalar._ScalarOptions],",
            "    ) -> None: ...",
            "",
        ])
    lines.extend([
        "    def __init__(",
        f"        self: {cls}[_to.Value],",
        "        ref: _to.Link | _to_scalar._ScalarSource[_to.Value],",
        "        graph: _to.Graph,",
        "        **options: _to_Unpack[_to_scalar._ScalarOptions],",
        "    ) -> None:",
        "        _to_source = _to_scalar._ScalarSource.from_ref(ref)",
        "        _to.Scalar.__init__(self, _to_source, graph, **options)",
        "",
        "    @_to_b.classmethod",
        "    def _make_value(",
        "        cls, ref: _to.Endpoint, graph: _to.Graph,",
        "        **options: _to_Unpack[_to_scalar._ScalarOptions],",
        f"    ) -> {cls}[_to.Value]:",
        "        return cls(ref, graph, **options)",
        "",
        "    @_to_b.classmethod",
        "    def _make_event(",
        "        cls, ref: _to.EventRef, graph: _to.Graph,",
        "        **options: _to_Unpack[_to_scalar._ScalarOptions],",
        f"    ) -> {cls}[_to.Event]:",
        "        return cls(ref, graph, **options)",
        "",
        "    @_to_overload",
        f"    def split(self: {cls}[_to.Event]) -> {cls}[_to.Event]: ...",
        "",
        "    @_to_overload",
        f"    def split(self) -> {cls}[_to.Value]: ...",
        "",
        f"    def split(self) -> {cls}[_to.Value]:",
        "        return _to_b.type(self)(",
        "            self._split_source(), self._graph, value_type=self._value_type",
        "        )",
        "",
        f"    def trigger_like(self, event_source: _to.EventEdge) -> {cls}[_to.Event]:",
        "        return _to_b.type(self)(",
        "            self._linked_source(event_source), self._graph, value_type=self._value_type",
        "        )",
    ])

    param_sig: list[str] = []
    dict_entries: list[str] = []
    forward_kwargs: list[str] = []
    for param in spec.nttp_params:
        py_type = "_to_Any" if param.is_struct else PARAM_PYTHON_TYPE[param.type]
        param_sig.append(f"        {param.name}: {py_type},")
        dict_entries.append(f"{param.name!r}: {param.name}")
        forward_kwargs.append(f"{param.name}={param.name}")
    if spec.is_parameterized:
        value_type = [
            "        _to_vt: _to_ValueType = _to_rt.build_parameterized_type(",
            "            cls._to_type_spec, {" + ", ".join(dict_entries) + "}",
            "        )",
        ]
    else:
        value_type = ["        _to_vt = _to_ValueType.plain(cls.type_name())"]
        lines.extend([
            "",
            "    @_to_b.classmethod",
            "    def _make_external(",
            "        cls, name: _to_b.str, graph: _to.Graph",
            f"    ) -> {cls}[_to.External]:",
            "        return cls.external(name, graph=graph)",
        ])

    tensor_type = f"_to.Tensor[{cls}[_to.Value], _to_D, _to.External]"
    lines.extend([
        "",
        "    @_to_b.classmethod",
        "    def external(",
        "        cls, name: _to_b.str, *,",
        *param_sig,
        "        graph: _to.Graph | None = None,",
        f"    ) -> {cls}[_to.External]:",
        "        _to_g = _to.resolve_graph(graph)",
        *value_type,
        "        _to_g._record_contracts(cls._to_contracts)",
        "        _to_source = _to_scalar._ScalarSource.declare(_to_g, name, _to_vt)",
        "        return cls(_to_source, _to_g)",
        "",
        "    @_to_b.classmethod",
        "    def _make_external_tensor(",
        "        cls, name: _to_b.str, shape: _to_D, graph: _to.Graph, /,",
        *(["        *,", *param_sig] if param_sig else []),
        f"    ) -> {tensor_type}:",
        *value_type,
        "        graph._record_contracts(cls._to_contracts)",
        "        return _to.Tensor._declare_external(cls, graph, name, shape, _to_vt)",
        "",
        "    @_to_b.classmethod",
        "    def external_tensor(",
        "        cls, name: _to_b.str, shape: _to_D, *,",
        *param_sig,
        "        graph: _to.Graph | None = None,",
        f"    ) -> {tensor_type}:",
        "        return cls._make_external_tensor(",
        "            name, shape, _to.resolve_graph(graph),",
        *(f"            {kw}," for kw in forward_kwargs),
        "        )",
    ])

    for field in spec.fields:
        field_py_type = type_py_names[field.type]
        lines.extend(
            [
                "",
                "    @_to_b.property",
                f"    def {field.name}(self) -> {field_py_type}:",
                f"        self._graph._record_contracts({field_py_type}._to_contracts)",
                f"        return self._field({field.name!r}, {field_py_type})",
            ]
        )

    if methods_code:
        lines.extend(["", methods_code])

    return "\n".join(lines)


def render_type_contracts_block(registry: RegistrySpec) -> str:
    """Share the generated classes' type declarations with all factories."""
    lines = ["_to_TYPE_SPECS, _to_TYPE_CONTRACTS = _to_rt.precompute_type_contracts(("]
    for spec in registry.types:
        lines.append(f"    {spec.python_name}._to_type_spec,")
    lines.append("))")
    for spec in registry.types:
        lines.append(f"{spec.python_name}._to_contracts = _to_TYPE_CONTRACTS[{spec.name!r}]")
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

    header: list[str] = [
        '"""Generated Tapeout value types — DO NOT EDIT."""',
        "",
        "# ruff: noqa: E501",
        "",
        "from __future__ import annotations",
    ]
    if has_types:
        typing_lines: list[str] = []
        if has_struct_type_nttp:
            typing_lines.append("from typing import Any as _to_Any")
        typing_lines.append("from typing import Generic as _to_Generic")
        typing_lines.append("from typing import Unpack as _to_Unpack")
        typing_lines.append("from typing import overload as _to_overload")
        local_lines = [
            "import tapeout as _to",
            "import tapeout.codegen.runtime as _to_rt",
            "import tapeout.types.scalar as _to_scalar",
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
        body_preamble.append('_to_D = _to_TypeVar("_to_D", bound=_to_b.tuple[_to_b.int, ...])')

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
