"""Validator and thin dispatch code generator for declarative MagicSpec methods."""

from __future__ import annotations

from dataclasses import dataclass

from tapeout.codegen.magic_spec import (
    BINARY_DUNDERS,
    BUILTIN_ARG_TYPES,
    REFLECTED_DUNDERS,
    UNARY_DUNDERS,
    MagicSpec,
    OpMethod,
    parse_target,
)
from tapeout.codegen.registry import RESERVED_STRUCT_FIELDS, RegistrySpec, docstring_literal


@dataclass(frozen=True)
class ResolvedArgTypes:
    """Resolved allowed types for one method parameter (Tapeout types and/or Python builtins)."""

    tapeout_py_names: tuple[str, ...]
    builtin_names: tuple[str, ...]

    @property
    def type_hint(self) -> str:
        return " | ".join((*self.tapeout_py_names, *self.builtin_names))

    def predicate(self, var: str) -> str:
        all_types = (*self.tapeout_py_names, *self.builtin_names)
        cls_expr = all_types[0] if len(all_types) == 1 else f"({', '.join(all_types)})"
        return f"_to_b.isinstance({var}, {cls_expr})"


@dataclass(frozen=True)
class ResolvedOverload:
    owner_py_name: str
    self_event: bool
    args: tuple[ResolvedArgTypes, ...]
    return_py_name: str
    returns_event: bool
    target_module: str
    target_function: str

    @property
    def return_hint(self) -> str:
        return f"{self.return_py_name}[_to.Event]" if self.returns_event else self.return_py_name


@dataclass(frozen=True)
class ResolvedOpMethod:
    name: str
    params: tuple[str, ...]
    overloads: tuple[ResolvedOverload, ...]
    is_binary_dunder: bool
    reflected: str | None
    commutative: bool
    reflected_target: tuple[str, str] | None
    doc: str | None


@dataclass(frozen=True)
class ResolvedTensorOp:
    name: str
    owner_py_name: str
    target_module: str
    target_function: str


@dataclass(frozen=True)
class ResolvedMagicSpec:
    methods_by_type: dict[str, tuple[ResolvedOpMethod, ...]]
    tensor_ops_by_type: dict[str, tuple[ResolvedTensorOp, ...]]


def _unique_ordered(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def resolve_magic_spec(registry: RegistrySpec, magic: MagicSpec) -> ResolvedMagicSpec:
    """Validate ``magic`` against ``registry`` and resolve all type/target metadata."""
    type_map = registry.type_map()
    type_py_names = {t.name: t.python_name for t in registry.types}
    disallowed_param_names = frozenset(
        {t.python_name for t in registry.types} | {n.name for n in registry.nodes}
    )

    methods_by_type: dict[str, tuple[ResolvedOpMethod, ...]] = {}

    for owner_type, methods in magic.types.items():
        if owner_type not in type_map:
            raise ValueError(f"MagicSpec.types references unknown type {owner_type!r}")
        owner_spec = type_map[owner_type]
        owner_py = owner_spec.python_name
        seen_names: set[str] = set(RESERVED_STRUCT_FIELDS) | {f.name for f in owner_spec.fields}
        resolved_methods: list[ResolvedOpMethod] = []

        for method in methods:
            _validate_method_names(owner_type, method, seen_names, disallowed_param_names)
            reflected_target = (
                parse_target(method.reflected_target)
                if method.reflected_target is not None
                else None
            )
            resolved_overloads: list[ResolvedOverload] = []

            for ov in method.overloads:
                raw_args: tuple[tuple[str, ...], ...]
                if len(method.params) == 1 and not ov.args:
                    raw_args = ((owner_type,),)
                else:
                    if len(ov.args) != len(method.params):
                        raise ValueError(
                            f"{owner_type}.{method.name}: expected {len(method.params)} args, "
                            f"got {len(ov.args)}"
                        )
                    raw_args = tuple(
                        (a,) if isinstance(a, str) else a for a in ov.args
                    )

                resolved_args: list[ResolvedArgTypes] = []
                for arg_tuple in raw_args:
                    tapeout_py: list[str] = []
                    builtins: list[str] = []
                    for tname in arg_tuple:
                        if ov.args and tname in BUILTIN_ARG_TYPES:
                            builtins.append(f"_to_b.{tname}")
                        elif tname in type_map:
                            tapeout_py.append(type_py_names[tname])
                        else:
                            raise ValueError(
                                f"{owner_type}.{method.name} references unknown arg type {tname!r}"
                            )
                    resolved_args.append(
                        ResolvedArgTypes(
                            tapeout_py_names=tuple(tapeout_py),
                            builtin_names=tuple(builtins),
                        )
                    )

                ret_type = ov.returns if ov.returns is not None else owner_type
                if ret_type not in type_map:
                    raise ValueError(
                        f"{owner_type}.{method.name} references unknown return type {ret_type!r}"
                    )
                t_mod, t_fn = parse_target(ov.target)

                resolved_overloads.append(
                    ResolvedOverload(
                        owner_py_name=owner_py,
                        self_event=ov.self_event,
                        args=tuple(resolved_args),
                        return_py_name=type_py_names[ret_type],
                        returns_event=ov.returns_event,
                        target_module=t_mod,
                        target_function=t_fn,
                    )
                )

            resolved_methods.append(
                ResolvedOpMethod(
                    name=method.name,
                    params=method.params,
                    overloads=tuple(resolved_overloads),
                    is_binary_dunder=method.name in (BINARY_DUNDERS | REFLECTED_DUNDERS),
                    reflected=method.reflected,
                    commutative=method.commutative,
                    reflected_target=reflected_target,
                    doc=method.doc,
                )
            )

        if resolved_methods:
            methods_by_type[owner_type] = tuple(resolved_methods)

    tensor_ops_by_type: dict[str, tuple[ResolvedTensorOp, ...]] = {}
    for owner_type, ops in magic.tensors.items():
        if owner_type not in type_map:
            raise ValueError(f"MagicSpec.tensors references unknown type {owner_type!r}")
        resolved_ops = []
        for name, target in ops.items():
            if name not in UNARY_DUNDERS | BINARY_DUNDERS:
                raise ValueError(
                    f"MagicSpec.tensors[{owner_type!r}]: {name!r} is not a unary or binary "
                    "operator such as '__neg__', '__add__' or '__matmul__'"
                )
            if name != "__matmul__":
                scalar = next((
                    ov for m in methods_by_type.get(owner_type, ()) if m.name == name
                    for ov in m.overloads
                    if not ov.args or ov.owner_py_name in ov.args[0].tapeout_py_names
                ), None)
                if scalar is None:
                    rhs = f" accepting {owner_type} on the right" if name in BINARY_DUNDERS else ""
                    raise ValueError(
                        f"MagicSpec.tensors[{owner_type!r}][{name!r}] needs {owner_type}.{name} "
                        f"in MagicSpec.types{rhs}; it runs when the handler returns NotImplemented"
                    )
                if scalar.self_event or scalar.returns_event:
                    raise ValueError(
                        f"{owner_type}.{name} must take and return plain scalars "
                        "to support a tensor override"
                    )
            resolved_ops.append(
                ResolvedTensorOp(name, type_py_names[owner_type], *parse_target(target))
            )
        tensor_ops_by_type[owner_type] = tuple(resolved_ops)

    return ResolvedMagicSpec(methods_by_type, tensor_ops_by_type)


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


def _self_sig(ov: ResolvedOverload) -> str:
    return f"self: {ov.owner_py_name}[_to.Event]" if ov.self_event else "self"


def _render_call(
    ov: ResolvedOverload | ResolvedTensorOp,
    arg_exprs: tuple[str, ...],
    indent: str,
    *,
    alias: str = "_to_fn",
    target_override: tuple[str, str] | None = None,
) -> list[str]:
    t_mod, t_fn = (
        target_override if target_override is not None else (ov.target_module, ov.target_function)
    )
    lines = [f"{indent}from {t_mod} import {t_fn} as {alias}"]
    single = f"{indent}return {alias}({', '.join(arg_exprs)})"
    if len(single) <= 100:
        lines.append(single)
    else:
        lines.append(f"{indent}return {alias}(")
        for expr in arg_exprs:
            lines.append(f"{indent}    {expr},")
        lines.append(f"{indent})")
    return lines


def _render_overload_branch(
    ov: ResolvedOverload,
    param_vars: tuple[str, ...],
    *,
    swapped: bool,
    alias: str = "_to_fn",
    target_override: tuple[str, str] | None = None,
) -> list[str]:
    preds = [arg.predicate(var) for arg, var in zip(ov.args, param_vars, strict=True)]
    cond = " and ".join(preds)
    arg_exprs = (param_vars[0], "self") if swapped else ("self", *param_vars)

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
        _render_call(ov, arg_exprs, "            ", alias=alias, target_override=target_override)
    )
    return lines


def _render_method(
    name: str,
    params: tuple[str, ...],
    overloads: tuple[ResolvedOverload, ...],
    *,
    returns_not_implemented: bool,
    swapped: bool,
    target_override: tuple[str, str] | None,
    doc: str | None,
) -> str:
    lines: list[str] = []
    is_multi = len(overloads) > 1

    if is_multi:
        for ov in overloads:
            sig_parts = [_self_sig(ov)]
            for arg, pname in zip(ov.args, params, strict=True):
                sig_parts.append(f"{pname}: {arg.type_hint}")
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
        impl_parts = ["self", *(f"{p}: _to_b.object" for p in params)]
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
        if returns_not_implemented:
            lines.append("        from builtins import NotImplemented as _to_NotImplemented")
        for idx, ov in enumerate(overloads):
            lines.extend(
                _render_overload_branch(
                    ov,
                    params,
                    swapped=swapped,
                    alias=f"_to_fn_{idx}",
                    target_override=target_override,
                )
            )
    else:
        ov = overloads[0]
        sig_parts = [_self_sig(ov)]
        for arg, pname in zip(ov.args, params, strict=True):
            sig_parts.append(f"{pname}: {arg.type_hint}")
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

        if not params or not returns_not_implemented:
            arg_exprs = (params[0], "self") if swapped else ("self", *params)
            lines.extend(_render_call(ov, arg_exprs, "        ", target_override=target_override))
            return "\n".join(lines)

        lines.append("        from builtins import NotImplemented as _to_NotImplemented")
        lines.extend(
            _render_overload_branch(
                ov,
                params,
                swapped=swapped,
                target_override=target_override,
            )
        )

    if returns_not_implemented:
        lines.append("        return _to_NotImplemented")
    else:
        type_exprs = [f"_to_b.type({p}).__name__" for p in params]
        lines.extend(
            [
                "        raise _to_b.TypeError(",
                f'            "{name}: unsupported operand types "',
                f"            + _to_b.str(({', '.join(type_exprs)},))"
                if len(type_exprs) == 1
                else f"            + _to_b.str(({', '.join(type_exprs)}))",
                "        )",
            ]
        )
    return "\n".join(lines)


def _render_tensor_hook(op: ResolvedTensorOp) -> str:
    matmul = op.name == "__matmul__"
    shape = "_to_b.tuple[_to_b.int, _to_b.int]" if matmul else "_to_b.tuple[_to_b.int, ...]"
    tensor = f"_to.Tensor[{op.owner_py_name}, {shape}]"
    result = tensor if matmul else "_to_b.object"
    args = ("lhs",) if op.name in UNARY_DUNDERS else ("lhs", "rhs")
    return "\n".join([
        "    @_to_b.staticmethod",
        f"    def _to_tensor_{op.name.strip('_')}(",
        *(f"        {arg}: {tensor}," for arg in args),
        f"    ) -> {result}:",
        *_render_call(op, args, "        "),
    ])


def render_type_methods(type_name: str, resolved: ResolvedMagicSpec) -> str:
    """Render all magic and fluent methods for ``type_name`` (indented for a class body)."""
    blocks: list[str] = []
    methods = resolved.methods_by_type.get(type_name, ())
    names = tuple(sorted(m.name for m in methods if not m.name.startswith("_")))
    if names:
        blocks.append(f"    _to_named_methods = _to_b.frozenset({names!r})")
    for method in methods:
        blocks.append(
            _render_method(
                method.name,
                method.params,
                method.overloads,
                returns_not_implemented=method.is_binary_dunder,
                swapped=False,
                target_override=None,
                doc=method.doc,
            )
        )
        if method.reflected is not None:
            if method.commutative and len(method.overloads) == 1:
                ov = method.overloads[0]
                lhs_hint = ov.args[0].type_hint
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
                        returns_not_implemented=True,
                        swapped=not method.commutative,
                        target_override=method.reflected_target,
                        doc=None,
                    )
                )

    blocks.extend(_render_tensor_hook(op) for op in resolved.tensor_ops_by_type.get(type_name, ()))
    return "\n\n".join(blocks)
