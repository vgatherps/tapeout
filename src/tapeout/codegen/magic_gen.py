"""Validator and thin dispatch code generator for declarative MagicSpec methods."""

from __future__ import annotations

from dataclasses import dataclass

from tapeout.codegen.magic_spec import (
    BINARY_DUNDERS,
    BUILTIN_ARG_TYPES,
    REFLECTED_DUNDERS,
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
    def reject_bool(self) -> bool:
        return ("bool" not in self.builtin_names) and (
            "int" in self.builtin_names or "float" in self.builtin_names
        )

    @property
    def type_hint(self) -> str:
        return " | ".join((*self.tapeout_py_names, *self.builtin_names))

    def predicate(self, var: str) -> str:
        all_types = (*self.tapeout_py_names, *self.builtin_names)
        if self.reject_bool:
            joined = ", ".join(all_types)
            tup = f"({joined},)" if len(all_types) == 1 else f"({joined})"
            return f"_to_rt.matches_arg({var}, {tup}, reject_bool=True)"
        cls_expr = all_types[0] if len(all_types) == 1 else f"({', '.join(all_types)})"
        return f"isinstance({var}, {cls_expr})"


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
class ResolvedMagicSpec:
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
    """Validate ``magic`` against ``registry`` and resolve all type/target metadata."""
    type_map = registry.type_map()
    type_py_names = {t.name: t.python_name for t in registry.types}
    disallowed_param_names = frozenset(
        {t.python_name for t in registry.types} | {n.name for n in registry.nodes}
    )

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
                    # OpOverload.__post_init__ normalized each entry to tuple[str, ...]
                    raw_args = tuple(
                        (a,) if isinstance(a, str) else a for a in ov.args
                    )

                resolved_args: list[ResolvedArgTypes] = []
                for arg_tuple in raw_args:
                    tapeout_py: list[str] = []
                    builtins: list[str] = []
                    for tname in arg_tuple:
                        if tname in BUILTIN_ARG_TYPES:
                            builtins.append(tname)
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
                needs_runtime = True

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
                    reflected_target=reflected_target,
                    doc=method.doc,
                )
            )

        if resolved_methods:
            methods_by_type[owner_type] = tuple(resolved_methods)

    return ResolvedMagicSpec(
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


def _self_sig(ov: ResolvedOverload) -> str:
    return f"self: {ov.owner_py_name}[_to.Event]" if ov.self_event else "self"


def _render_call(
    method_name: str,
    ov: ResolvedOverload,
    arg_exprs: tuple[str, ...],
    indent: str,
    *,
    target_override: tuple[str, str] | None = None,
) -> list[str]:
    t_mod, t_fn = target_override if target_override is not None else (
        ov.target_module,
        ov.target_function,
    )
    helper = "_to_rt.expect_event" if ov.returns_event else "_to_rt.expect_value"
    call_expr = f"_to_fn({', '.join(arg_exprs)})"
    lines = [f"{indent}from {t_mod} import {t_fn} as _to_fn"]
    single = f"{indent}return {helper}({method_name!r}, {call_expr}, {ov.return_py_name})"
    if len(single) <= 100:
        lines.append(single)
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
        _render_call(
            method_name,
            ov,
            arg_exprs,
            "            ",
            target_override=target_override,
        )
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
                    name,
                    ov,
                    params,
                    swapped=swapped,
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

        if not params:
            lines.extend(
                _render_call(
                    name,
                    ov,
                    ("self",),
                    "        ",
                    target_override=target_override,
                )
            )
            return "\n".join(lines)

        if not returns_not_implemented and not any(a.reject_bool for a in ov.args):
            arg_exprs = (params[0], "self") if swapped else ("self", *params)
            lines.extend(
                _render_call(
                    name,
                    ov,
                    arg_exprs,
                    "        ",
                    target_override=target_override,
                )
            )
            return "\n".join(lines)

        lines.extend(
            _render_overload_branch(
                name,
                ov,
                params,
                swapped=swapped,
                target_override=target_override,
            )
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


def render_type_methods(type_name: str, resolved: ResolvedMagicSpec) -> str:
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

    return "\n\n".join(blocks)
