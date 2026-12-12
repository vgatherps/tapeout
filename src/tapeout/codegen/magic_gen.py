"""Validator and code generator for declarative MagicSpec methods on value types."""

from __future__ import annotations

from dataclasses import dataclass

from tapeout.codegen.magic_spec import (
    BINARY_DUNDERS,
    REFLECTED_DUNDERS,
    CallableTarget,
    MagicSpec,
    NodeTarget,
    OpMethod,
    OpTarget,
)
from tapeout.codegen.registry import (
    RESERVED_STRUCT_FIELDS,
    RegistrySpec,
    docstring_literal,
    resolve_node_ports,
)


@dataclass(frozen=True)
class ResolvedLiteral:
    type_name: str
    py_name: str
    py_types: tuple[str, ...]
    reject_bool: bool
    node_name: str
    param_struct_py: str | None
    param_field: str | None
    cast: str | None

    @property
    def type_hint(self) -> str:
        return " | ".join(self.py_types)

    @property
    def isinstance_types(self) -> str:
        if len(self.py_types) == 1:
            return self.py_types[0]
        return f"({', '.join(self.py_types)})"

    def literal_predicate(self, var: str) -> str:
        check = f"isinstance({var}, {self.isinstance_types})"
        if self.reject_bool:
            return f"not isinstance({var}, bool) and {check}"
        return check


@dataclass(frozen=True)
class ResolvedOverload:
    owner_py_name: str
    self_is_event: bool
    arg_type_names: tuple[str, ...]
    arg_py_names: tuple[str, ...]
    arg_is_event: tuple[bool, ...]
    allow_literals: tuple[bool, ...]
    return_type_name: str
    return_py_name: str
    return_is_event: bool
    target: OpTarget

    @property
    def return_hint(self) -> str:
        return f"{self.return_py_name}[_to.Event]" if self.return_is_event else self.return_py_name


@dataclass(frozen=True)
class ResolvedOpMethod:
    name: str
    params: tuple[str, ...]
    overloads: tuple[ResolvedOverload, ...]
    is_binary_dunder: bool
    reflected: str | None
    commutative: bool
    doc: str | None


@dataclass(frozen=True)
class ResolvedMagicSpec:
    literals: dict[str, ResolvedLiteral]
    used_literals: tuple[str, ...]
    methods_by_type: dict[str, tuple[ResolvedOpMethod, ...]]
    needs_overload: bool
    needs_runtime: bool


def _unique_ordered(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def resolve_magic_spec(registry: RegistrySpec, magic: MagicSpec) -> ResolvedMagicSpec:
    """Validate ``magic`` against ``registry`` and resolve all inferred types and ports."""
    type_map = registry.type_map()
    known_types = set(type_map)
    type_py_names = {t.name: t.python_name for t in registry.types}
    node_map = {n.name: n for n in registry.nodes}
    ports_map = {n.name: resolve_node_ports(n, known_types) for n in registry.nodes}

    disallowed_param_names = frozenset(
        {t.python_name for t in registry.types} | {n.name for n in registry.nodes}
    )

    resolved_literals: dict[str, ResolvedLiteral] = {}
    for type_name, lit in magic.literals.items():
        if type_name not in type_map:
            raise ValueError(f"MagicSpec.literals references unknown type {type_name!r}")
        if lit.node not in node_map:
            raise ValueError(
                f"LiteralSpec for {type_name!r} references unknown node {lit.node!r}"
            )
        node = node_map[lit.node]
        ports = ports_map[lit.node]
        if ports.scalar_inputs or ports.event_inputs:
            raise ValueError(
                f"LiteralSpec node {lit.node!r} for {type_name!r} must not have edge inputs"
            )
        if (
            len(ports.outputs) != 1
            or ports.outputs[0].kind != "scalar"
            or ports.outputs[0].type != type_name
        ):
            raise ValueError(
                f"LiteralSpec node {lit.node!r} must have a single scalar output of type "
                f"{type_name!r}"
            )
        if node.params is None or ports.param_port_name is None:
            raise ValueError(f"LiteralSpec node {lit.node!r} must declare a param")

        param_struct_py: str | None = None
        param_field: str | None = None
        if node.params.is_struct:
            param_struct_py = node.params.python_struct_name
            if len(node.params.fields) != 1:
                raise ValueError(
                    f"LiteralSpec node {lit.node!r} struct param {param_struct_py!r} must have "
                    f"exactly 1 field (found {len(node.params.fields)})"
                )
            only_field = node.params.fields[0].name
            if lit.param_field is not None and lit.param_field != only_field:
                raise ValueError(
                    f"LiteralSpec param_field {lit.param_field!r} not found on "
                    f"{param_struct_py!r} (expected {only_field!r})"
                )
            param_field = only_field
        else:
            if lit.param_field is not None:
                raise ValueError(
                    f"LiteralSpec for scalar-param node {lit.node!r} must not set param_field"
                )

        reject_bool = ("bool" not in lit.py_types) and (
            "int" in lit.py_types or "float" in lit.py_types
        )
        resolved_literals[type_name] = ResolvedLiteral(
            type_name=type_name,
            py_name=type_py_names[type_name],
            py_types=lit.py_types,
            reject_bool=reject_bool,
            node_name=lit.node,
            param_struct_py=param_struct_py,
            param_field=param_field,
            cast=lit.cast,
        )

    used_literals_list: list[str] = []
    methods_by_type: dict[str, tuple[ResolvedOpMethod, ...]] = {}
    needs_overload = False
    needs_runtime = False

    for owner_type, methods in magic.types.items():
        if owner_type not in type_map:
            raise ValueError(f"MagicSpec.types references unknown type {owner_type!r}")
        owner_spec = type_map[owner_type]
        owner_py = owner_spec.python_name
        seen_names: set[str] = set(RESERVED_STRUCT_FIELDS) | {f.name for f in owner_spec.fields}
        resolved_methods: list[ResolvedOpMethod] = []

        for method in methods:
            _validate_method_names(owner_type, method, seen_names, disallowed_param_names)
            resolved_overloads: list[ResolvedOverload] = []

            for ov in method.overloads:
                if len(method.params) == 1 and not ov.arg_types:
                    arg_types: tuple[str, ...] = (owner_type,)
                else:
                    if len(ov.arg_types) != len(method.params):
                        raise ValueError(
                            f"{owner_type}.{method.name}: expected {len(method.params)} arg_types, "
                            f"got {len(ov.arg_types)}"
                        )
                    arg_types = ov.arg_types

                if not ov.allow_literals:
                    allow_lits: tuple[bool, ...] = (False,) * len(method.params)
                else:
                    if len(ov.allow_literals) != len(method.params):
                        raise ValueError(
                            f"{owner_type}.{method.name}: expected {len(method.params)} "
                            f"allow_literals entries, got {len(ov.allow_literals)}"
                        )
                    allow_lits = ov.allow_literals

                for at, allow_lit in zip(arg_types, allow_lits, strict=True):
                    if at not in type_map:
                        raise ValueError(
                            f"{owner_type}.{method.name} references unknown arg type {at!r}"
                        )
                    if allow_lit:
                        if at not in resolved_literals:
                            raise ValueError(
                                f"{owner_type}.{method.name} enables allow_literals for {at!r}, "
                                f"which has no LiteralSpec in MagicSpec.literals"
                            )
                        used_literals_list.append(at)

                if isinstance(ov.target, NodeTarget):
                    if ov.target.node not in node_map:
                        raise ValueError(
                            f"{owner_type}.{method.name} references unknown node "
                            f"{ov.target.node!r}"
                        )
                    node = node_map[ov.target.node]
                    ports = ports_map[ov.target.node]
                    if node.params is not None:
                        raise ValueError(
                            f"{owner_type}.{method.name}: NodeTarget({ov.target.node!r}) cannot "
                            f"bind parameterized node directly; use CallableTarget"
                        )
                    all_in = {p.name: p for p in (*ports.scalar_inputs, *ports.event_inputs)}
                    expected_arity = 1 + len(method.params)
                    if len(ov.target.ports) != expected_arity or set(ov.target.ports) != set(
                        all_in
                    ):
                        raise ValueError(
                            f"{owner_type}.{method.name}: NodeTarget({ov.target.node!r}) ports "
                            f"{ov.target.ports!r} must match node input ports "
                            f"{tuple(all_in.keys())!r}"
                        )

                    bound_types = (owner_type, *arg_types)
                    for pname, btype in zip(ov.target.ports, bound_types, strict=True):
                        actual_type = all_in[pname].type
                        if actual_type != btype:
                            raise ValueError(
                                f"{owner_type}.{method.name}: port {pname!r} on node "
                                f"{ov.target.node!r} expects {actual_type!r}, got {btype!r}"
                            )
                    if method.reflected is not None and not method.commutative:
                        swapped = (arg_types[0], owner_type)
                        for pname, btype in zip(ov.target.ports, swapped, strict=True):
                            actual_type = all_in[pname].type
                            if actual_type != btype:
                                raise ValueError(
                                    f"{owner_type}.{method.reflected}: non-commutative reflected "
                                    f"swap passes {btype!r} to {ov.target.node}.{pname} "
                                    f"(expects {actual_type!r}); set commutative=True or bind "
                                    f"separately"
                                )

                    if len(ports.outputs) != 1:
                        raise ValueError(
                            f"{owner_type}.{method.name}: NodeTarget({ov.target.node!r}) requires "
                            f"a single-output node (found {len(ports.outputs)} outputs)"
                        )
                    out_port = ports.outputs[0]
                    ret_type = out_port.type
                    ret_is_event = out_port.kind == "event"
                    if ov.return_type is not None and ov.return_type != ret_type:
                        raise ValueError(
                            f"{owner_type}.{method.name}: declared return_type {ov.return_type!r} "
                            f"does not match {ov.target.node} output type {ret_type!r}"
                        )
                    if ov.return_is_event and not ret_is_event:
                        raise ValueError(
                            f"{owner_type}.{method.name}: declared return_is_event=True but "
                            f"{ov.target.node} output is scalar"
                        )
                    self_is_event = all_in[ov.target.ports[0]].kind == "event_payload"
                    arg_is_event = tuple(
                        all_in[pn].kind == "event_payload" for pn in ov.target.ports[1:]
                    )
                else:
                    if ov.return_type is None:
                        raise ValueError(
                            f"{owner_type}.{method.name}: CallableTarget requires explicit "
                            f"return_type"
                        )
                    if ov.return_type not in type_map:
                        raise ValueError(
                            f"{owner_type}.{method.name}: unknown return_type {ov.return_type!r}"
                        )
                    needs_runtime = True
                    ret_type = ov.return_type
                    ret_is_event = ov.return_is_event
                    self_is_event = False
                    arg_is_event = (False,) * len(method.params)

                resolved_overloads.append(
                    ResolvedOverload(
                        owner_py_name=owner_py,
                        self_is_event=self_is_event,
                        arg_type_names=arg_types,
                        arg_py_names=tuple(type_py_names[t] for t in arg_types),
                        arg_is_event=arg_is_event,
                        allow_literals=allow_lits,
                        return_type_name=ret_type,
                        return_py_name=type_py_names[ret_type],
                        return_is_event=ret_is_event,
                        target=ov.target,
                    )
                )

            if len(resolved_overloads) > 1:
                needs_overload = True

            resolved_methods.append(
                ResolvedOpMethod(
                    name=method.name,
                    params=method.params,
                    overloads=tuple(resolved_overloads),
                    is_binary_dunder=method.name in (BINARY_DUNDERS | REFLECTED_DUNDERS),
                    reflected=method.reflected,
                    commutative=method.commutative,
                    doc=method.doc,
                )
            )

        if resolved_methods:
            methods_by_type[owner_type] = tuple(resolved_methods)

    return ResolvedMagicSpec(
        literals=resolved_literals,
        used_literals=tuple(_unique_ordered(used_literals_list)),
        methods_by_type=methods_by_type,
        needs_overload=needs_overload,
        needs_runtime=needs_runtime,
    )


def _validate_method_names(
    owner_type: str,
    method: OpMethod,
    seen_names: set[str],
    disallowed_param_names: frozenset[str],
) -> None:
    if method.name in seen_names:
        raise ValueError(
            f"{owner_type}: method {method.name!r} collides with an existing field, "
            f"reserved member, or duplicate method"
        )
    seen_names.add(method.name)
    if method.reflected is not None:
        if method.reflected in seen_names:
            raise ValueError(
                f"{owner_type}: reflected method {method.reflected!r} collides with an existing "
                f"member or duplicate method"
            )
        seen_names.add(method.reflected)
    for p in method.params:
        if p in disallowed_param_names:
            raise ValueError(
                f"{owner_type}.{method.name}: param {p!r} collides with generated type/node symbol"
            )


def _arg_hint(
    ov: ResolvedOverload,
    index: int,
    literals: dict[str, ResolvedLiteral],
) -> str:
    base = ov.arg_py_names[index]
    if ov.arg_is_event[index]:
        base = f"{base}[_to.Event]"
    if ov.allow_literals[index]:
        lit = literals[ov.arg_type_names[index]]
        return f"{base} | {lit.type_hint}"
    return base


def _self_sig(ov: ResolvedOverload) -> str:
    if ov.self_is_event:
        return f"self: {ov.owner_py_name}[_to.Event]"
    return "self"


def render_literal_helpers(
    resolved: ResolvedMagicSpec,
    *,
    nodes_module: str | None = None,
    params_module: str | None = None,
) -> list[str]:
    """Render private predicate & lifter helpers for every ``LiteralSpec`` actually used."""
    blocks: list[str] = []
    for type_name in resolved.used_literals:
        lit = resolved.literals[type_name]
        py = lit.py_name
        pred = lit.literal_predicate("v")
        cast_expr = f"{lit.cast}(v)" if lit.cast is not None else "v"

        node_sym = f"_to_{lit.node_name}" if nodes_module else lit.node_name
        lift_lines = [
            f"def _to_lift_{py}(v: object, graph: _to.Graph) -> {py}:",
            f"    if isinstance(v, {py}):",
            "        return v",
            f"    assert {pred}",
        ]
        if nodes_module is not None:
            lift_lines.append(f"    from {nodes_module} import {lit.node_name} as {node_sym}")
        if lit.param_struct_py is not None:
            assert lit.param_field is not None
            if nodes_module is not None and params_module is None:
                raise ValueError(
                    f"params_module is required when LiteralSpec for {type_name!r} uses "
                    f"struct param {lit.param_struct_py!r} in split mode"
                )
            struct_sym = f"_to_{lit.param_struct_py}" if params_module else lit.param_struct_py
            if params_module is not None:
                lift_lines.append(
                    f"    from {params_module} import {lit.param_struct_py} as {struct_sym}"
                )
            ret_line = (
                f"    return {node_sym}({struct_sym}({lit.param_field}={cast_expr}), graph=graph)"
            )
            if len(ret_line) <= 100:
                lift_lines.append(ret_line)
            else:
                lift_lines.extend(
                    [
                        f"    return {node_sym}(",
                        f"        {struct_sym}({lit.param_field}={cast_expr}),",
                        "        graph=graph,",
                        "    )",
                    ]
                )
        else:
            lift_lines.append(f"    return {node_sym}({cast_expr}, graph=graph)")

        pred_line = f"    return isinstance(v, {py}) or ({pred})"
        if len(pred_line) <= 100:
            is_block = "\n".join([f"def _to_is_{py}_or_lit(v: object) -> bool:", pred_line])
        else:
            is_block = "\n".join(
                [
                    f"def _to_is_{py}_or_lit(v: object) -> bool:",
                    "    return (",
                    f"        isinstance(v, {py})",
                    f"        or ({pred})",
                    "    )",
                ]
            )
        blocks.append(is_block)
        blocks.append("\n".join(lift_lines))
    return blocks


def _render_target_call(
    method_name: str,
    ov: ResolvedOverload,
    arg_exprs: tuple[str, ...],
    indent: str,
    *,
    nodes_module: str | None,
) -> list[str]:
    lines: list[str] = []
    if isinstance(ov.target, NodeTarget):
        node_sym = f"_to_{ov.target.node}" if nodes_module else ov.target.node
        if nodes_module is not None:
            lines.append(f"{indent}from {nodes_module} import {ov.target.node} as {node_sym}")
        kwargs = [
            f"{pname}={expr}"
            for pname, expr in zip(ov.target.ports, arg_exprs, strict=True)
        ]
        single_line = f"{indent}return {node_sym}({', '.join(kwargs)})"
        if len(single_line) <= 100:
            lines.append(single_line)
        else:
            lines.append(f"{indent}return {node_sym}(")
            for kw in kwargs:
                lines.append(f"{indent}    {kw},")
            lines.append(f"{indent})")
        return lines

    assert isinstance(ov.target, CallableTarget)
    lines.append(f"{indent}from {ov.target.module} import {ov.target.function} as _to_fn")
    helper = "_to_rt.expect_event" if ov.return_is_event else "_to_rt.expect_value"
    call_expr = f"_to_fn({', '.join(arg_exprs)})"
    single_line = f"{indent}return {helper}({method_name!r}, {call_expr}, {ov.return_py_name})"
    if len(single_line) <= 100:
        lines.append(single_line)
    else:
        lines.extend(
            [
                f"{indent}return {helper}(",
                f"{indent}    {method_name!r},",
                f"{indent}    {call_expr},",
                f"{indent}    {ov.return_py_name},",
                f"{indent})",
            ]
        )
    return lines


def _render_overload_branch(
    method_name: str,
    ov: ResolvedOverload,
    param_vars: tuple[str, ...],
    *,
    swapped: bool,
    nodes_module: str | None,
) -> list[str]:
    preds: list[str] = []
    lifted_args: list[str] = []
    for i, var in enumerate(param_vars):
        py = ov.arg_py_names[i]
        if ov.allow_literals[i]:
            preds.append(f"_to_is_{py}_or_lit({var})")
            lifted_args.append(f"_to_lift_{py}({var}, self.graph)")
        else:
            preds.append(f"isinstance({var}, {py})")
            lifted_args.append(var)

    cond = " and ".join(preds)
    arg_exprs = (lifted_args[0], "self") if swapped else ("self", *lifted_args)

    cond_line = f"        if {cond}:"
    if len(cond_line) <= 100:
        lines = [cond_line]
    else:
        lines = ["        if ("]
        for idx, pred in enumerate(preds):
            prefix = "            " if idx == 0 else "            and "
            lines.append(f"{prefix}{pred}")
        lines.append("        ):")
    lines.extend(
        _render_target_call(method_name, ov, arg_exprs, "            ", nodes_module=nodes_module)
    )
    return lines


def _render_method(
    name: str,
    params: tuple[str, ...],
    overloads: tuple[ResolvedOverload, ...],
    literals: dict[str, ResolvedLiteral],
    *,
    returns_not_implemented: bool,
    swapped: bool,
    doc: str | None,
    nodes_module: str | None,
) -> str:
    lines: list[str] = []
    is_multi = len(overloads) > 1

    if is_multi:
        for ov in overloads:
            sig_parts = [_self_sig(ov)]
            for i, pname in enumerate(params):
                sig_parts.append(f"{pname}: {_arg_hint(ov, i, literals)}")
            sig = f"    def {name}({', '.join(sig_parts)}) -> {ov.return_hint}: ..."
            lines.append("    @_to_overload")
            if len(sig) <= 100:
                lines.append(sig)
            else:
                lines.extend(
                    [
                        f"    def {name}(",
                        *(f"        {part}," for part in sig_parts),
                        f"    ) -> {ov.return_hint}: ...",
                    ]
                )
            lines.append("")

        ret_union = " | ".join(_unique_ordered([ov.return_hint for ov in overloads]))
        impl_parts = ["self", *(f"{p}: object" for p in params)]
        impl_sig = f"    def {name}({', '.join(impl_parts)}) -> {ret_union}:"
        if len(impl_sig) <= 100:
            lines.append(impl_sig)
        else:
            lines.extend(
                [
                    f"    def {name}(",
                    *(f"        {part}," for part in impl_parts),
                    f"    ) -> {ret_union}:",
                ]
            )
        if doc:
            lines.append(f"        {docstring_literal(doc)}")
        for ov in overloads:
            lines.extend(
                _render_overload_branch(
                    name, ov, params, swapped=swapped, nodes_module=nodes_module
                )
            )
    else:
        ov = overloads[0]
        sig_parts = [_self_sig(ov)]
        for i, pname in enumerate(params):
            sig_parts.append(f"{pname}: {_arg_hint(ov, i, literals)}")
        sig = f"    def {name}({', '.join(sig_parts)}) -> {ov.return_hint}:"
        if len(sig) <= 100:
            lines.append(sig)
        else:
            lines.extend(
                [
                    f"    def {name}(",
                    *(f"        {part}," for part in sig_parts),
                    f"    ) -> {ov.return_hint}:",
                ]
            )
        if doc:
            lines.append(f"        {docstring_literal(doc)}")

        if not params:
            lines.extend(
                _render_target_call(name, ov, ("self",), "        ", nodes_module=nodes_module)
            )
            return "\n".join(lines)

        if not returns_not_implemented and not any(ov.allow_literals):
            arg_exprs = (params[0], "self") if swapped else ("self", *params)
            lines.extend(
                _render_target_call(name, ov, arg_exprs, "        ", nodes_module=nodes_module)
            )
            return "\n".join(lines)

        lines.extend(
            _render_overload_branch(name, ov, params, swapped=swapped, nodes_module=nodes_module)
        )

    if returns_not_implemented:
        lines.append("        return NotImplemented")
    else:
        type_exprs = [f"type({p}).__name__" for p in params]
        lines.extend(
            [
                "        raise TypeError(",
                f'            "{name}: unsupported operand types "',
                f"            + str(({', '.join(type_exprs)},))"
                if len(type_exprs) == 1
                else f"            + str(({', '.join(type_exprs)}))",
                "        )",
            ]
        )
    return "\n".join(lines)


def render_type_methods(
    type_name: str,
    resolved: ResolvedMagicSpec,
    *,
    nodes_module: str | None = None,
) -> str:
    """Render all magic and fluent methods for ``type_name`` (indented for a class body)."""
    methods = resolved.methods_by_type.get(type_name)
    if not methods:
        return ""

    blocks: list[str] = []
    for method in methods:
        blocks.append(
            _render_method(
                method.name,
                method.params,
                method.overloads,
                resolved.literals,
                returns_not_implemented=method.is_binary_dunder,
                swapped=False,
                doc=method.doc,
                nodes_module=nodes_module,
            )
        )
        if method.reflected is not None:
            if method.commutative and len(method.overloads) == 1:
                ov = method.overloads[0]
                lhs_hint = _arg_hint(ov, 0, resolved.literals)
                self_sig = _self_sig(ov)
                sig = (
                    f"    def {method.reflected}({self_sig}, lhs: {lhs_hint}) "
                    f"-> {ov.return_hint}:"
                )
                if len(sig) <= 100:
                    refl_lines = [sig, f"        return self.{method.name}(lhs)"]
                else:
                    refl_lines = [
                        f"    def {method.reflected}(",
                        f"        {self_sig},",
                        f"        lhs: {lhs_hint},",
                        f"    ) -> {ov.return_hint}:",
                        f"        return self.{method.name}(lhs)",
                    ]
                blocks.append("\n".join(refl_lines))
            else:
                blocks.append(
                    _render_method(
                        method.reflected,
                        ("lhs",),
                        method.overloads,
                        resolved.literals,
                        returns_not_implemented=True,
                        swapped=not method.commutative,
                        doc=None,
                        nodes_module=nodes_module,
                    )
                )

    return "\n\n".join(blocks)
