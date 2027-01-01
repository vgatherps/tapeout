"""Template-based Python node factory and NodeOutputs generator."""

from __future__ import annotations

from pprint import pformat
from textwrap import fill
from typing import Any

from tapeout.codegen.params_gen import PARAM_PYTHON_TYPE, param_annotation
from tapeout.codegen.registry import (
    NodeSpec,
    PortSpec,
    RegistrySpec,
    ResolvedNodePorts,
    docstring_literal,
    output_class_names,
    require_module_path,
    resolve_node_ports,
    validate_python_bindings,
)
from tapeout.registry import map_error
from tapeout.registry.contracts import _semantic_wire, _transitive_type_contracts


def _format_literal(obj: Any, *, indent: int = 0) -> str:
    """Format a Python literal across lines so generated code stays <= 100 chars."""
    width = max(40, 88 - indent)
    raw = pformat(obj, width=width, sort_dicts=False)
    if indent == 0 or "\n" not in raw:
        return raw
    pad = " " * indent
    first, *rest = raw.splitlines()
    return "\n".join([first, *(pad + line for line in rest)])


def _outputs_class_name(node_name: str) -> str:
    return f"{node_name}Outputs"


def _output_type(port: PortSpec, element: str) -> str:
    if port.is_tensor:
        assert port.dims is not None
        link = ", _to.Event" if port.is_event else ""
        return f"_to.Tensor{len(port.dims)}D[{element}{link}]"
    return f"{element}[_to.Event]" if port.is_event else element


def node_needs_family_resolution(node: NodeSpec, ports: ResolvedNodePorts) -> bool:
    """Return True if a node factory requires runtime family/shape resolution."""
    if node.nttp_params:
        return True
    for p in (*ports.scalar_inputs, *ports.tensor_inputs, *ports.event_inputs, *ports.outputs):
        if p.type_args or p.is_tensor or p.length is not None:
            return True
    return False


def _escape_doc_line(text: str) -> str:
    escaped = text.replace("\\", "\\\\").replace('"""', '\\"\\"\\"')
    return escaped.replace("\r", "\\r").replace("\n", "\\n")


def _node_docstring_block(node: NodeSpec, ports: ResolvedNodePorts) -> str:
    base = node.doc or f"Create a `{node.name}` node (`{node.cpp_type}`)."
    notes: list[str] = []
    if ports.explicit_nttp_params:
        names = ", ".join(f"`{p.name}`" for p in ports.explicit_nttp_params)
        notes.append(
            f"Compile-time template parameter(s) (changing requires recompilation): {names}."
        )
    if ports.inferred_nttp_params:
        names = ", ".join(f"`{p.name}`" for p in ports.inferred_nttp_params)
        notes.append(f"Inferred compile-time template parameter(s): {names}.")
    if node.params is not None and ports.param_port_name is not None and node.nttp_params:
        notes.append(
            f"Runtime parameter (can change at board creation without recompilation): "
            f"`{ports.param_port_name}`."
        )
    if not notes:
        return f"    {docstring_literal(base)}"
    lines: list[str] = [f'    """{_escape_doc_line(base)}']
    for note in notes:
        lines.append("")
        for wrapped in fill(_escape_doc_line(note), width=88).splitlines():
            lines.append(f"    {wrapped}")
    lines.append('    """')
    return "\n".join(lines)


def add_shape_imports(
    header: list[str], resolved: list[tuple[NodeSpec, ResolvedNodePorts]]
) -> dict[str, str]:
    paths = {p.shape_fn for _, ports in resolved for p in ports.outputs if p.shape_fn}
    aliases = {path: f"_to_shape_fn_{i}" for i, path in enumerate(sorted(paths))}
    for path, alias in aliases.items():
        module, function = path.rsplit(".", 1)
        header.append(f"from {module} import {function} as {alias}")
    return aliases


def _signature(args: list[str], config: dict[str, str]) -> list[str]:
    lines = [f"    {arg}," for arg in args]
    lines.extend(f"    {name}: {annotation}," for name, annotation in config.items())
    lines.insert(1 if len(lines) == 1 else 0, "    *,")
    return [*lines, "    graph: _to.Graph | None = None,"]


def _map_block(
    node: NodeSpec,
    ports: ResolvedNodePorts,
    names: dict[str, str],
    checks: list[str],
    config_args: dict[str, str],
    param_expected: str | None,
    use_family: bool,
) -> str:
    inputs = (*ports.scalar_inputs, *ports.event_inputs)
    taken = {names[p.type] for p in (*inputs, *ports.outputs)}
    taken.update((p.name for p in ports.outputs), config_args.values())
    if node.params is not None:
        taken.update(s.python_struct_name for s in node.params.param_structs())
        assert ports.param_port_name is not None
        param_name = ports.param_port_name
        config_args = {**config_args, param_name: f"{config_args[param_name]} | _to.PerElement"}
    shape = "D"
    while shape in taken:
        shape += "_"
    dim = f"{shape}: _to_b.tuple[_to_b.int, ...]"
    lines: list[str] = []
    if len(ports.outputs) > 1:
        _, cls = output_class_names(node, len(ports.outputs))
        lines.append(f"class {cls}[{dim}](_to_rt.MappedOutputs[{shape}]):")
        doc = f"Typed multi-output handle for mapped C++ node `{node.cpp_type}`."
        lines.append(f"    {docstring_literal(doc)}")
        for out in ports.outputs:
            elem = names[out.type]
            lines.extend([
                "",
                "    @_to_b.property",
                f"    def {out.name}(self) -> _to.Tensor[{elem}, {shape}]:",
                f"        return self._cached_tensor({out.name!r}, {elem}, self._map_shape)",
            ])
        lines.extend(["", ""])
        result = f"{cls}[{shape}]"
        wrap = f"{cls}(_to_g, _to_nid, _to_shape)"
    else:
        out = ports.outputs[0]
        elem = names[out.type]
        result = f"_to.Tensor[{elem}, {shape}]"
        wrap = f"_to_rt.output_tensor(_to_g, _to_nid, {out.name!r}, {elem}, _to_shape)"

    args = []
    for p in inputs:
        elem = names[p.type]
        scalar = _output_type(p, elem)
        link = ", _to.Event" if p.is_event else ""
        tensor = f"_to.Tensor[{elem}, {shape}{link}]"
        args.append(f"{p.name}: {tensor if len(inputs) == 1 else f'{scalar} | {tensor}'}")
    outputs = (
        _format_literal(tuple(p.name for p in ports.outputs), indent=8)
        if use_family else f"_to_OUTPUT_TYPES_{node.name}"
    )
    lines.extend([
        f"def _to_map_{node.name}[{dim}](",
        *_signature(args, config_args),
        f") -> {result}:",
        "    _to_g, _to_nid, _to_shape = _to_rt.map_call(",
        f"        graph, _to_NODE_CONTRACTS_{node.name}, _to_TYPE_SPECS,",
        f"        {outputs},",
        *(f"        {check}," for check in checks),
    ])
    if ports.explicit_nttp_params:
        lines.append("        nttp=(")
        for spec in ports.explicit_nttp_params:
            expected = spec.python_struct_name if spec.is_struct else repr(spec.type)
            lines.append(f"            ({spec.name!r}, {spec.name}, {expected}),")
        lines.append("        ),")
    if param_expected is not None:
        name = ports.param_port_name
        lines.append(f"        param=({name!r}, {name}, {param_expected}),")
    lines.extend(["    )", f"    return {wrap}"])
    return "\n".join(lines)


def render_node_block(
    node: NodeSpec,
    ports: ResolvedNodePorts,
    type_py_names: dict[str, str],
    shape_aliases: dict[str, str],
) -> tuple[str, list[str]]:
    """Render a node's factory function (and ``Outputs`` class if multi-output).

    Returns ``(code, exported_symbol_names)``.
    """
    blocks: list[str] = []
    exports: list[str] = []
    use_family = node_needs_family_resolution(node, ports)

    node_payload = node.model_dump(mode="python", exclude_none=True)
    payload = _format_literal(node_payload, indent=4)
    blocks.append(
        f"_to_NODE_SPEC_{node.name} = _to_rt.load_node_spec(\n    {payload}\n)\n"
        f"_to_NODE_CONTRACTS_{node.name} = _to_rt.precompute_node_contracts(\n"
        f"    _to_NODE_SPEC_{node.name}, _to_TYPE_CONTRACTS\n"
        f")"
    )

    if not use_family:
        families = _format_literal({p.name: p.type for p in ports.outputs}, indent=4)
        blocks.append(
            f"_to_OUTPUT_TYPES_{node.name} = _to_rt.plain_output_types(\n    {families}\n)"
        )

    is_multi = len(ports.outputs) > 1
    if is_multi:
        out_cls = _outputs_class_name(node.name)
        exports.extend(output_class_names(node, len(ports.outputs)))
        out_doc = f"Typed multi-output handle for C++ node `{node.cpp_type}`."
        cls_lines = [
            f"class {out_cls}(_to.NodeOutputs):",
            f"    {docstring_literal(out_doc)}",
        ]
        for out in ports.outputs:
            py_t = type_py_names[out.type]
            cls_lines.extend(
                [
                    "",
                    "    @_to_b.property",
                    f"    def {out.name}(self) -> {_output_type(out, py_t)}:",
                ]
            )
            if out.is_tensor:
                assert out.dims is not None
                helper = "_cached_event_tensor" if out.is_event else "_cached_tensor"
                cls_lines.extend(
                    [
                        "        assert self._port_shapes is not None",
                        f"        _to_shape = self._port_shapes[{out.name!r}]",
                        f"        assert _to_b.len(_to_shape) == {len(out.dims)}",
                        f"        return self.{helper}({out.name!r}, {py_t}, _to_shape)",
                    ]
                )
            else:
                helper = "_cached_event_scalar" if out.is_event else "_cached_scalar"
                cls_lines.append(f"        return self.{helper}({out.name!r}, {py_t})")
        blocks.append("\n".join(cls_lines))

    scalars = [p for p in ports.scalar_inputs if not p.is_aggregate]
    tensors = [p for p in ports.tensor_inputs if not p.is_aggregate]
    scalar_lists = [p for p in ports.scalar_inputs if p.is_aggregate]
    tensor_lists = [p for p in ports.tensor_inputs if p.is_aggregate]
    lists = scalar_lists + tensor_lists
    arg_params: list[str] = []
    for p in scalars:
        arg_params.append(f"{p.name}: {type_py_names[p.type]}")
    for p in scalar_lists:
        arg_params.append(f"{p.name}: _to_rt.Sequence[{type_py_names[p.type]}]")
    for p in ports.tensor_inputs:
        rank = p.ndim if p.dims is None else len(p.dims)
        elem = type_py_names[p.type]
        if rank is None:
            args = f"{elem}, _to_b.tuple[_to_b.int, ...], _to.Event" if p.is_event else elem
            annotation = f"_to.Tensor[{args}]"
        else:
            link = ", _to.Event" if p.is_event else ""
            annotation = f"_to.Tensor{rank}D[{elem}{link}]"
        if p.is_aggregate:
            annotation = f"_to_rt.Sequence[{annotation}]"
        arg_params.append(f"{p.name}: {annotation}")
    for p in ports.event_inputs:
        arg_params.append(f"{p.name}: {type_py_names[p.type]}[_to.Event]")
    config_args = {
        spec.name: spec.python_struct_name if spec.is_struct else PARAM_PYTHON_TYPE[spec.type]
        for spec in ports.explicit_nttp_params
    }
    param_expected = None
    if (params := node.params) is not None:
        assert ports.param_port_name is not None
        if params.is_struct:
            annotation = param_expected = params.python_struct_name
        elif params.type in PARAM_PYTHON_TYPE:
            annotation = PARAM_PYTHON_TYPE[params.type]
            param_expected = repr(params.type)
        else:
            annotation = param_annotation(params)
            param_expected = f"_to_PARAM_{node.name}"
            blocks.append(f"{param_expected} = _to_rt.param_adapter({annotation})")
        config_args[ports.param_port_name] = annotation

    if len(ports.outputs) == 0:
        ret_type = "_to.NodeOutputs"
    elif len(ports.outputs) == 1:
        only = ports.outputs[0]
        ret_type = _output_type(only, type_py_names[only.type])
    else:
        ret_type = _outputs_class_name(node.name)

    exports.append(node.name)
    doc_block = _node_docstring_block(node, ports)
    fn_lines = [
        f"def {node.name}(",
        *_signature(arg_params, config_args),
        f") -> {ret_type}:",
        doc_block,
    ]

    for p in lists:
        fn_lines.append(
            f"    {p.name} = _to_rt.list_members({p.name!r}, {p.name}, tensors={p.is_tensor})"
        )

    checks: list[str] = []
    for p in scalars:
        checks.append(f"({p.name!r}, {p.name}, {type_py_names[p.type]}, False)")
    for p in ports.event_inputs:
        checks.append(f"({p.name!r}, {p.name}, {type_py_names[p.type]}, True)")
    if map_error(node) is None:
        blocks.append(_map_block(
            node, ports, type_py_names, checks, config_args, param_expected, use_family
        ))
        fn_lines.insert(0, f"@_to_rt.mappable(_to_map_{node.name})")
    tensor_checks: list[str] = [
        f"({p.name!r}, {p.name}, {type_py_names[p.type]}, {p.is_event})"
        for p in tensors
    ]
    if checks or tensor_checks or lists:
        fn_lines.append("    _to_g = _to_rt.validate_and_resolve_graph(")
        fn_lines.append("        graph,")
        for c in checks:
            fn_lines.append(f"        {c},")
        if tensor_checks:
            fn_lines.append("        tensor_ports=(")
            for tc in tensor_checks:
                fn_lines.append(f"            {tc},")
            fn_lines.append("        ),")
        if lists:
            fn_lines.append("        list_ports=(")
            for p in lists:
                fn_lines.append(
                    f"            ({p.name!r}, {p.name}, {type_py_names[p.type]}, {p.is_tensor}),"
                )
            fn_lines.append("        ),")
        fn_lines.append("    )")
    else:
        fn_lines.append("    _to_g = _to_rt.validate_and_resolve_graph(graph)")

    for idx, np_spec in enumerate(ports.explicit_nttp_params):
        if np_spec.is_struct:
            fn_lines.extend(
                [
                    f"    _to_nttp_{idx} = _to_rt.validate_nttp_param(",
                    f"        {np_spec.name!r},",
                    f"        {np_spec.name},",
                    f"        {np_spec.python_struct_name},",
                    f"        _to_NODE_SPEC_{node.name},",
                    "    )",
                ]
            )
        else:
            fn_lines.append(
                f"    _to_nttp_{idx} = _to_rt.validate_nttp_param("
                f"{np_spec.name!r}, {np_spec.name}, {np_spec.type!r})"
            )

    if use_family:
        explicit_entries = [
            f"{np_spec.name!r}: _to_nttp_{idx}"
            for idx, np_spec in enumerate(ports.explicit_nttp_params)
        ]
        in_type_entries = [
            *(f"{p.name!r}: {p.name}.value_type" for p in scalars),
            *(f"{p.name!r}: {p.name}.value_type" for p in ports.event_inputs),
            *(f"{p.name!r}: {p.name}.element_value_type" for p in tensors),
        ]
        in_shape_entries = [f"{p.name!r}: {p.name}.shape" for p in tensors]
        list_shape_entries = []
        for p in tensor_lists:
            fn_lines.append(
                f"    _to_shapes_{p.name} = _to_b.tuple(_to_x.shape for _to_x in {p.name})"
            )
            list_shape_entries.append(f"{p.name!r}: _to_shapes_{p.name}")

        def _fmt_dict(entries: list[str]) -> list[str]:
            if not entries:
                return ["        {},"]
            return ["        {", *(f"            {e}," for e in entries), "        },"]

        fn_lines.extend(
            [
                "    _to_fam = _to_rt.resolve_family_call(",
                f"        _to_NODE_SPEC_{node.name},",
                "        _to_TYPE_SPECS,",
                *_fmt_dict(explicit_entries),
                *_fmt_dict(in_type_entries),
                *_fmt_dict(in_shape_entries),
            ]
        )
        if lists:
            fn_lines.extend(_fmt_dict([
                f"{p.name!r}: [_to_x.{'element_value_type' if p.is_tensor else 'value_type'} "
                f"for _to_x in {p.name}]" for p in lists
            ]))
        if tensor_lists:
            fn_lines.extend(_fmt_dict(list_shape_entries))
        fn_lines.append("    )")
        in_shape_entries.extend(list_shape_entries)
        in_shape_entries.extend(
            f"{p.name!r}: ((),) * _to_b.len({p.name})" for p in scalar_lists
        )

    tensor_outputs = [p for p in ports.outputs if p.is_tensor]
    computed: list[str] = []
    for i, out in enumerate(tensor_outputs):
        if out.shape_fn is None:
            fn_lines.append(f"    _to_shape_{i} = _to_fam.port_shapes[{out.name!r}]")
            fn_lines.append(f"    assert _to_shape_{i} is not None")
            continue
        assert out.dims is not None
        alias = shape_aliases[out.shape_fn]
        context = f"node {node.name!r} output {out.name!r}: {out.shape_fn}"
        fn_lines.extend([
            f"    _to_shape_{i} = _to_rt.checked_shape(",
            f"        {alias}(",
            *(f"    {line}" for line in _fmt_dict(in_shape_entries)),
            "            _to_rt.shape_params(_to_fam),",
            "        ),",
            f"        {out.dims!r}, {context!r},",
            "    )",
        ])
        computed.append(f"({out.name!r}, _to_shape_{i})")

    if param_expected is not None:
        pname = ports.param_port_name
        fn_lines.append(
            f"    _to_params = _to_rt.validate_param({pname!r}, {pname}, {param_expected})"
        )

    fn_lines.extend(
        [
            "    _to_g._record_contracts(",
            f"        _to_NODE_CONTRACTS_{node.name}[1],",
            f"        _to_NODE_CONTRACTS_{node.name}[0],",
            "    )",
        ]
    )

    fn_lines.append("    _to_nid = _to_g._add_generated_call(")
    fn_lines.append("        _to.NodeCall(")
    fn_lines.append(f"            definition={node.name!r},")
    if computed:
        fn_lines.append(f"            output_shapes=({', '.join(computed)},),")
    if scalars:
        fn_lines.append("            inputs=(")
        for p in scalars:
            fn_lines.append(f"                ({p.name!r}, {p.name}._to_data),")
        fn_lines.append("            ),")
    for group, bucket, attr in (
        (scalar_lists, "aggregate_inputs", "_to_data"),
        (tensor_lists, "aggregate_tensor_inputs", "spec"),
    ):
        if not group:
            continue
        fn_lines.append(f"            {bucket}=(")
        for p in group:
            fn_lines.append(
                f"                ({p.name!r}, _to_b.tuple(_to_x.{attr} for _to_x in {p.name})),"
            )
        fn_lines.append("            ),")
    plain_tensors = [p for p in tensors if not p.is_event]
    tensor_events = [p for p in tensors if p.is_event]
    if plain_tensors:
        fn_lines.append("            tensor_inputs=(")
        for p in plain_tensors:
            fn_lines.append(f"                ({p.name!r}, {p.name}.spec),")
        fn_lines.append("            ),")
    if tensor_events:
        fn_lines.append("            tensor_events=(")
        for p in tensor_events:
            fn_lines.append(
                f"                ({p.name!r}, _to_rt.EventTensorSpec("
                f"{p.name}._to_event_ref(), {p.name}.shape)),"
            )
        fn_lines.append("            ),")
    if ports.event_inputs:
        fn_lines.append("            events=(")
        for p in ports.event_inputs:
            fn_lines.append(f"                ({p.name!r}, {p.name}._to_event_ref()),")
        fn_lines.append("            ),")
    if ports.explicit_nttp_params:
        fn_lines.append("            nttp_args=(")
        for idx, np_spec in enumerate(ports.explicit_nttp_params):
            fn_lines.append(f"                ({np_spec.name!r}, _to_nttp_{idx}),")
        fn_lines.append("            ),")
    if node.params is not None:
        fn_lines.append("            params=_to_params,")
    fn_lines.append("        ),")
    if use_family:
        names = _format_literal(tuple(p.name for p in ports.outputs), indent=12)
        fn_lines.extend(
            [
                "        _to_rt.resolved_output_types(",
                "            _to_fam,",
                f"            {names},",
                "        ),",
            ]
        )
    else:
        fn_lines.append(f"        _to_OUTPUT_TYPES_{node.name},")
    fn_lines.append("    )")

    if len(ports.outputs) == 0:
        fn_lines.append("    return _to.NodeOutputs(_to_g, _to_nid)")
    elif len(ports.outputs) == 1:
        only = ports.outputs[0]
        py_t = type_py_names[only.type]
        if only.is_tensor:
            assert only.dims is not None
            helper = "_to_rt.event_tensor" if only.is_event else "_to_rt.output_tensor"
            fn_lines.append(f"    assert _to_b.len(_to_shape_0) == {len(only.dims)}")
            fn_lines.append(
                f"    return {helper}(_to_g, _to_nid, {only.name!r}, {py_t}, _to_shape_0)"
            )
        else:
            helper = "_to.event_scalar" if only.is_event else "_to.output_scalar"
            fn_lines.append(f"    return {helper}(_to_g, _to_nid, {only.name!r}, {py_t})")
    elif tensor_outputs:
        fn_lines.extend(
            [
                f"    return {_outputs_class_name(node.name)}(",
                "        _to_g,",
                "        _to_nid,",
                "        port_shapes={",
                *(f"            {p.name!r}: _to_shape_{i}," for i, p in enumerate(tensor_outputs)),
                "        },",
                "    )",
            ]
        )
    else:
        fn_lines.append(f"    return {_outputs_class_name(node.name)}(_to_g, _to_nid)")

    blocks.append("\n".join(fn_lines))
    return "\n\n\n".join(blocks), exports


def generate_nodes_code(
    registry: RegistrySpec,
    *,
    types_module: str,
    params_module: str | None = None,
) -> str:
    """Generate a standalone Python module defining all node factories in ``registry``."""
    validate_python_bindings(registry)
    require_module_path(types_module, context="types_module")
    if params_module is not None:
        require_module_path(params_module, context="params_module")

    type_py_names = {t.name: t.python_name for t in registry.types}
    known_types = set(type_py_names)
    resolved = [(node, resolve_node_ports(node, known_types)) for node in registry.nodes]
    has_nodes = bool(resolved)

    used_types: set[str] = set()
    used_param_structs: set[str] = set()
    for node, ports in resolved:
        for p in (*ports.scalar_inputs, *ports.tensor_inputs, *ports.event_inputs, *ports.outputs):
            used_types.add(p.type)
        if (params := node.params) is not None:
            while params.item is not None:
                params = params.item
            if params.is_struct:
                used_param_structs.add(params.python_struct_name)
        for np_spec in ports.explicit_nttp_params:
            if np_spec.is_struct:
                used_param_structs.add(np_spec.python_struct_name)

    header: list[str] = [
        '"""Generated Tapeout node factories — DO NOT EDIT."""',
        "",
        "# ruff: noqa: E501",
        "",
        "from __future__ import annotations",
    ]

    if any(
        map_error(node) is None
        or len(ports.outputs) > 1
        or any(p.is_aggregate for p in (*ports.scalar_inputs, *ports.tensor_inputs))
        or any(p.is_tensor for p in ports.outputs)
        or any(p.is_event and p.ndim is None and p.dims is None for p in ports.tensor_inputs)
        or (node.params is not None and node.params.type in PARAM_PYTHON_TYPE)
        or any(not np_spec.is_struct for np_spec in ports.explicit_nttp_params)
        for node, ports in resolved
    ):
        header.extend(["", "import builtins as _to_b"])

    abs_from: list[tuple[str, list[str]]] = []
    rel_from: list[tuple[str, list[str]]] = []
    if used_types:
        target = rel_from if types_module.startswith(".") else abs_from
        target.append((types_module, sorted(type_py_names[t] for t in used_types)))
    if used_param_structs:
        if params_module is None:
            raise ValueError("params_module is required when registry nodes use struct params")
        target = rel_from if params_module.startswith(".") else abs_from
        target.append((params_module, sorted(used_param_structs)))

    if has_nodes or abs_from:
        header.append("")
        if has_nodes:
            header.extend(["import tapeout as _to", "import tapeout.codegen.runtime as _to_rt"])
        for mod, syms in sorted(abs_from, key=lambda kv: kv[0]):
            if len(syms) == 1 and " as " in syms[0]:
                header.append(f"from {mod} import {syms[0]}")
            else:
                header.extend([f"from {mod} import (", *(f"    {s}," for s in syms), ")"])

    shape_aliases = add_shape_imports(header, resolved)
    if rel_from:
        header.append("")
        for mod, syms in sorted(rel_from, key=lambda kv: kv[0]):
            header.extend([f"from {mod} import (", *(f"    {s}," for s in syms), ")"])

    body_blocks = [f'REGISTRY_HASH = "{registry.fingerprint}"']
    if used_types:
        specs = registry.type_map()
        roots = sorted(used_types)
        declarations = {
            spec.name: spec
            for name in roots
            for spec in _transitive_type_contracts(name, specs)
        }
        expected = {name: _semantic_wire(spec) for name, spec in declarations.items()}
        body_blocks.append("\n".join([
            "_to_TYPE_CONTRACTS = {",
            *(f"    {name!r}: {type_py_names[name]}._to_contracts," for name in roots),
            "}",
            "_to_TYPE_SPECS = _to_rt.bind_split_types(",
            "    _to_TYPE_CONTRACTS,",
            f"    {_format_literal(expected, indent=4)},",
            ")",
        ]))
    elif has_nodes:
        body_blocks.append(
            "_to_TYPE_SPECS, _to_TYPE_CONTRACTS = _to_rt.precompute_type_contracts(())"
        )
    all_exports = ["REGISTRY_HASH"]
    for node, ports in resolved:
        code, exports = render_node_block(node, ports, type_py_names, shape_aliases)
        body_blocks.append(code)
        all_exports.extend(exports)

    body_blocks.append(
        "\n".join(["__all__ = [", *(f'    "{name}",' for name in sorted(all_exports)), "]"])
    )
    return "\n".join(header) + "\n\n" + "\n\n\n".join(body_blocks) + "\n"
