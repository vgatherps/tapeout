"""Template-based Python node factory and NodeOutputs generator."""

from __future__ import annotations

from tapeout.codegen.params_gen import PARAM_PYTHON_TYPE
from tapeout.codegen.registry import (
    NodeSpec,
    RegistrySpec,
    ResolvedNodePorts,
    docstring_literal,
    require_module_path,
    resolve_node_ports,
)


def _outputs_class_name(node_name: str) -> str:
    return f"{node_name}Outputs"


def render_node_block(
    node: NodeSpec,
    ports: ResolvedNodePorts,
    type_py_names: dict[str, str],
) -> tuple[str, list[str]]:
    """Render a node's factory function (and ``Outputs`` class if multi-output).

    Returns ``(code, exported_symbol_names)``.
    """
    blocks: list[str] = []
    exports: list[str] = []

    is_multi = len(ports.outputs) > 1
    if is_multi:
        out_cls = _outputs_class_name(node.name)
        exports.append(out_cls)
        out_doc = f"Typed multi-output handle for C++ node `{node.cpp_type}`."
        cls_lines = [
            f"class {out_cls}(_to.NodeOutputs):",
            f"    {docstring_literal(out_doc)}",
        ]
        for out in ports.outputs:
            py_t = type_py_names[out.type]
            if out.kind == "event":
                cls_lines.extend(
                    [
                        "",
                        "    @_to_b.property",
                        f"    def {out.name}(self) -> {py_t}[_to.Event]:",
                        f"        return self._cached_event_scalar({out.name!r}, {py_t})",
                    ]
                )
            else:
                cls_lines.extend(
                    [
                        "",
                        "    @_to_b.property",
                        f"    def {out.name}(self) -> {py_t}:",
                        f"        return self._cached_scalar({out.name!r}, {py_t})",
                    ]
                )
        blocks.append("\n".join(cls_lines))

    arg_params: list[str] = []
    for p in ports.scalar_inputs:
        arg_params.append(f"{p.name}: {type_py_names[p.type]}")
    for p in ports.event_inputs:
        arg_params.append(f"{p.name}: {type_py_names[p.type]}[_to.Event]")
    if node.params is not None:
        if ports.param_port_name is None:
            raise ValueError(f"node '{node.name}' params missing resolved param_port_name")
        if node.params.is_struct:
            arg_params.append(f"{ports.param_port_name}: {node.params.python_struct_name}")
        else:
            arg_params.append(f"{ports.param_port_name}: {PARAM_PYTHON_TYPE[node.params.type]}")

    if len(ports.outputs) == 0:
        ret_type = "_to.NodeOutputs"
    elif len(ports.outputs) == 1:
        only = ports.outputs[0]
        py_t = type_py_names[only.type]
        ret_type = f"{py_t}[_to.Event]" if only.kind == "event" else py_t
    else:
        ret_type = _outputs_class_name(node.name)

    exports.append(node.name)
    doc = node.doc or f"Create a `{node.name}` node (`{node.cpp_type}`)."
    if len(arg_params) == 1:
        sig_lines = [
            f"    {arg_params[0]},",
            "    *,",
            "    graph: _to.Graph | None = None,",
        ]
    else:
        sig_lines = [
            "    *,",
            *(f"    {sp}," for sp in arg_params),
            "    graph: _to.Graph | None = None,",
        ]
    fn_lines = [
        f"def {node.name}(",
        *sig_lines,
        f") -> {ret_type}:",
        f"    {docstring_literal(doc)}",
    ]

    checks: list[str] = []
    for p in ports.scalar_inputs:
        checks.append(f"({p.name!r}, {p.name}, {type_py_names[p.type]}, False)")
    for p in ports.event_inputs:
        checks.append(f"({p.name!r}, {p.name}, {type_py_names[p.type]}, True)")
    if checks:
        fn_lines.append("    _to_g = _to_rt.validate_and_resolve_graph(")
        fn_lines.append("        graph,")
        for c in checks:
            fn_lines.append(f"        {c},")
        fn_lines.append("    )")
    else:
        fn_lines.append("    _to_g = _to_rt.validate_and_resolve_graph(graph)")

    if node.params is not None:
        assert ports.param_port_name is not None
        pname = ports.param_port_name
        expected_expr = (
            node.params.python_struct_name if node.params.is_struct else repr(node.params.type)
        )
        fn_lines.append(
            f"    _to_params = _to_rt.validate_param({pname!r}, {pname}, {expected_expr})"
        )

    fn_lines.append("    _to_nid = _to_g.add_node(")
    fn_lines.append("        _to.NodeCall(")
    fn_lines.append(f"            definition={node.name!r},")
    if ports.scalar_inputs:
        fn_lines.append("            inputs=(")
        for p in ports.scalar_inputs:
            fn_lines.append(f"                ({p.name!r}, _to_data_of({p.name}.ref)),")
        fn_lines.append("            ),")
    if ports.event_inputs:
        fn_lines.append("            events=(")
        for p in ports.event_inputs:
            fn_lines.append(
                f"                ({p.name!r}, _to_rt.as_event_ref({p.name!r}, {p.name})),"
            )
        fn_lines.append("            ),")
    if node.params is not None:
        fn_lines.append("            params=_to_params,")
    fn_lines.append("        )")
    fn_lines.append("    )")

    if len(ports.outputs) == 0:
        fn_lines.append("    return _to.NodeOutputs(_to_g, _to_nid)")
    elif len(ports.outputs) == 1:
        only = ports.outputs[0]
        py_t = type_py_names[only.type]
        helper = "_to.event_scalar" if only.kind == "event" else "_to.output_scalar"
        fn_lines.append(f"    return {helper}(_to_g, _to_nid, {only.name!r}, {py_t})")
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
    require_module_path(types_module, context="types_module")
    if params_module is not None:
        require_module_path(params_module, context="params_module")

    known_types = {t.name for t in registry.types}
    type_py_names = {t.name: t.python_name for t in registry.types}
    resolved = [(node, resolve_node_ports(node, known_types)) for node in registry.nodes]
    has_nodes = bool(resolved)
    needs_data_of = any(bool(ports.scalar_inputs) for _, ports in resolved)

    used_types: set[str] = set()
    used_param_structs: set[str] = set()
    for node, ports in resolved:
        for p in (*ports.scalar_inputs, *ports.event_inputs, *ports.outputs):
            used_types.add(type_py_names[p.type])
        if node.params is not None and node.params.is_struct:
            used_param_structs.add(node.params.python_struct_name)

    header: list[str] = [
        '"""Generated Tapeout node factories — DO NOT EDIT."""',
        "",
        "from __future__ import annotations",
    ]

    if any(
        len(ports.outputs) > 1 or (node.params is not None and not node.params.is_struct)
        for node, ports in resolved
    ):
        header.extend(["", "import builtins as _to_b"])

    abs_from: list[tuple[str, list[str]]] = []
    rel_from: list[tuple[str, list[str]]] = []
    if used_types:
        target = rel_from if types_module.startswith(".") else abs_from
        target.append((types_module, sorted(used_types)))
    if used_param_structs:
        if params_module is None:
            raise ValueError("params_module is required when registry nodes use struct params")
        target = rel_from if params_module.startswith(".") else abs_from
        target.append((params_module, sorted(used_param_structs)))
    if has_nodes and needs_data_of:
        abs_from.append(("tapeout.ir.refs", ["data_of as _to_data_of"]))

    if has_nodes or abs_from:
        header.append("")
        if has_nodes:
            header.extend(["import tapeout as _to", "import tapeout.codegen.runtime as _to_rt"])
        for mod, syms in sorted(abs_from, key=lambda kv: kv[0]):
            if len(syms) == 1 and " as " in syms[0]:
                header.append(f"from {mod} import {syms[0]}")
            else:
                header.extend([f"from {mod} import (", *(f"    {s}," for s in syms), ")"])

    if rel_from:
        header.append("")
        for mod, syms in sorted(rel_from, key=lambda kv: kv[0]):
            header.extend([f"from {mod} import (", *(f"    {s}," for s in syms), ")"])

    body_blocks = [f'REGISTRY_HASH = "{registry.fingerprint}"']
    all_exports = ["REGISTRY_HASH"]
    for node, ports in resolved:
        code, exports = render_node_block(node, ports, type_py_names)
        body_blocks.append(code)
        all_exports.extend(exports)

    body_blocks.append(
        "\n".join(["__all__ = [", *(f'    "{name}",' for name in sorted(all_exports)), "]"])
    )
    return "\n".join(header) + "\n\n" + "\n\n\n".join(body_blocks) + "\n"
