"""Lower resolved calls and storage routes to addressable C++ expressions."""

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from itertools import batched, chain

from tapeout.emit._cpp import (
    cpp_type,
    field_name,
    is_arithmetic_cpp_type,
    is_builtin_cpp_type,
    node_header,
    require_header,
    value_header,
)
from tapeout.emit.bindings import (
    BoardSpec,
    BufferRef,
    Copy,
    Entry,
    Fused,
    Method,
    Ref,
    check_board,
)
from tapeout.emit.program import Arg, lower_program
from tapeout.emit.storage import Chunk, plan_storage
from tapeout.ir.refs import ExternalRef, OutputRef
from tapeout.registry import (
    MethodSpec,
    NttpParamSpec,
    ParamFieldSpec,
    ParamsSpec,
    PortSpec,
    RegistrySpec,
    StructuralScalar,
    StructuralStruct,
    StructuralValue,
    TypeSpec,
    ValueType,
    format_abi_type,
)
from tapeout.sort.types import NodeId, NodeItem

type Root = ExternalRef | OutputRef | BufferRef


def _param_matches(t: str, params: ParamsSpec) -> str:
    if params.is_struct:
        assert params.cpp_type is not None
        return f"std::is_same_v<{t}, {cpp_type(params.cpp_type)}>"
    if params.item is not None:
        check = f"tapeout::detail::param_kind<{t}> == tapeout::detail::ParamKind::{params.type}"
        if params.type == "array":
            check += f" && std::tuple_size_v<{t}> == {params.length}"
        return check + " && " + _param_matches(f"{t}::value_type", params.item)
    return f'tapeout::detail::param_scalar<{t}>().name == "{params.type}"'


def _map_offset(ref: Ref) -> str:
    if ref.strides is None:
        return "map_index"
    axes = ("map_index",) if len(ref.strides) == 1 else ("map_r", "map_c")
    return " + ".join(
        var if step == 1 else f"{var} * {step}"
        for var, step in zip(axes, ref.strides, strict=True) if step
    ) or "0"


def _render_scalar_literal(val: StructuralScalar) -> str:
    match val.kind:
        case "f64":
            assert isinstance(val.value, float)
            return repr(val.value)
        case "f32":
            assert isinstance(val.value, float)
            return f"{val.value!r}f"
        case "i64":
            assert isinstance(val.value, int) and not isinstance(val.value, bool)
            if val.value == -(1 << 63):
                return "(-9223372036854775807LL - 1)"
            return f"{val.value}LL"
        case "u64":
            assert isinstance(val.value, int) and not isinstance(val.value, bool)
            return f"{val.value}ULL"
        case "bool":
            assert isinstance(val.value, bool)
            return "true" if val.value else "false"
        case _:
            raise ValueError(f"unsupported structural scalar kind {val.kind!r}")


_STD_INT_ALIASES: dict[str, str] = {
    "size_t": "::std::size_t",
    "uint64_t": "::std::uint64_t",
    "int64_t": "::std::int64_t",
}


def _declared_scalar_cpp_type(declared_cpp_type: str) -> str:
    """Resolve a registry-declared scalar C++ type to an unambiguous C++ type-id."""
    return _STD_INT_ALIASES.get(
        declared_cpp_type.removeprefix("::"), cpp_type(declared_cpp_type)
    )


def _render_typed_integer(declared_cpp_type: str, literal: str) -> str:
    """Emit a validated integer in its declared C++ type without permitting narrowing."""
    t = _declared_scalar_cpp_type(declared_cpp_type)
    if " " in t:
        return f"std::type_identity_t<{t}>{{{literal}}}"
    return f"{t}{{{literal}}}"


def _render_nttp_literal(spec: NttpParamSpec, val: StructuralValue) -> str:
    if not spec.is_struct:
        assert isinstance(val, StructuralScalar)
        lit = _render_scalar_literal(val)
        if val.kind in ("i64", "u64"):
            return _render_typed_integer(spec.cpp_type, lit)
        return lit
    assert isinstance(val, StructuralStruct)
    t = cpp_type(spec.cpp_type)
    field_map = dict(val.fields)
    inits: list[str] = []
    for f in spec.fields:
        fname = field_name(f.name, f"NTTP struct {spec.cpp_type!r}")
        fval = field_map[f.name]
        lit = _render_scalar_literal(fval)
        if fval.kind in ("i64", "u64"):
            assert f.cpp_type is not None
            lit = _render_typed_integer(f.cpp_type, lit)
        inits.append(f".{fname} = {lit}")
    return f"{t}{{{', '.join(inits)}}}"


def _render_value_cpp_type(
    vt: ValueType,
    types_by_name: Mapping[str, TypeSpec],
    headers: set[str],
) -> str:
    type_spec = types_by_name[vt.family]
    headers.add(value_header(type_spec))
    base = cpp_type(type_spec.cpp_type)
    if not type_spec.nttp_params:
        return base
    arg_map = vt.arg_map()
    rendered_args: list[str] = []
    for np_spec in type_spec.nttp_params:
        if np_spec.is_struct:
            headers.add(
                require_header(np_spec.cpp_header, f"NTTP struct {np_spec.cpp_type!r}")
            )
        arg_val = arg_map[np_spec.name]
        assert isinstance(arg_val, (StructuralScalar, StructuralStruct))
        rendered_args.append(_render_nttp_literal(np_spec, arg_val))
    return f"{base}<{', '.join(rendered_args)}>"


def _maximum(expressions: list[str]) -> str:
    if len(expressions) == 1:
        return expressions[0]
    return "std::max({" + ", ".join(expressions) + "})"


def _tensor_alignment(array: str) -> str:
    return f"tapeout::detail::tensor_alignment<{array}>"


@dataclass
class _MapLoop:
    arrays: list[str] = field(default_factory=list)
    columns: list[str] = field(default_factory=list)
    locals: list[str] = field(default_factory=list)
    elements: dict[OutputRef, str] = field(default_factory=dict)
    strided: bool = False
    sliced: bool = False
    port_count: int = 0


class Render:
    def __init__(self, registry: RegistrySpec, spec: BoardSpec, reuse: bool) -> None:
        self.spec = spec
        self.bound = bound = check_board(registry, spec)
        self.types_by_name = types_by_name = registry.type_map()
        self.node_headers = {i: node_header(node) for i, node in bound.nodes.items()}
        self.headers = {
            self.node_headers[i]
            for i, node in bound.nodes.items()
            if node.has_state or node.has_immutable_outputs
        }
        self.param_structs: dict[str, ParamsSpec] = {}
        self.nttp_headers: dict[int, set[str]] = {}
        self._node_cpp_types: dict[int, str] = {}
        for i, node in bound.nodes.items():
            hdrs: set[str] = set()
            base_cpp = cpp_type(node.cpp_type)
            if node.params is not None:
                for struct in node.params.param_structs():
                    assert struct.cpp_type is not None
                    self.param_structs.setdefault(cpp_type(struct.cpp_type), struct)
            if node.nttp_params:
                resolved = bound.resolved_nttp_args[i]
                rendered_args: list[str] = []
                for np_spec in node.nttp_params:
                    if np_spec.is_struct:
                        hdrs.add(
                            require_header(
                                np_spec.cpp_header, f"NTTP struct {np_spec.cpp_type!r}"
                            )
                        )
                    else:
                        t = cpp_type(np_spec.cpp_type)
                        if t not in (
                            "::std::int64_t",
                            "::std::uint64_t",
                            "::std::size_t",
                            "::int64_t",
                            "::uint64_t",
                            "::size_t",
                        ) and not is_builtin_cpp_type(np_spec.cpp_type):
                            hdrs.add(self.node_headers[i])
                    rendered_args.append(_render_nttp_literal(np_spec, resolved[np_spec.name]))
                self._node_cpp_types[i] = f"{base_cpp}<{', '.join(rendered_args)}>"
            else:
                self._node_cpp_types[i] = base_cpp
            self.nttp_headers[i] = hdrs
            if node.has_state or node.has_immutable_outputs:
                self.headers.update(hdrs)

        self.lists = {
            (i, name): refs
            for i, instance in spec.instances.items()
            for name, refs in instance.reads.items() if isinstance(refs, tuple)
        }
        if any(refs and bound.shape_of(refs[0]) for refs in self.lists.values()):
            self.headers.add("tapeout/port.hpp")
        # Erased exports, assignments and list offsets don't enforce the source type.
        projections: dict[tuple[ValueType, tuple[str, ...]], ValueType] = {}
        sources = (call.source for call in spec.calls.values() if isinstance(call, Copy))
        for ref in chain(spec.outputs.values(), sources, *self.lists.values()):
            if ref.fields:
                key = (bound.types[ref.base], ref.fields)
                if key not in projections:
                    projections[key] = bound.type_of(ref)

        used: set[ValueType] = set(bound.types.values())
        used.update(projections.values())
        used.update(bound.port_types.values())
        ordered_used = sorted(
            used, key=lambda vt: format_abi_type(vt, types_by_name[vt.family])
        )
        self.types: dict[ValueType, str] = {
            vt: _render_value_cpp_type(vt, types_by_name, self.headers)
            for vt in ordered_used
        }
        self.cpp = {root: self.types[vt] for root, vt in bound.types.items()}
        self.slow = frozenset(i for i, e in enumerate(spec.entries.values()) if e.slow)
        self.layout = plan_storage(
            [e.plan for e in spec.entries.values()], bound.access,
            bound.candidates if reuse else {r: bound.types[r] for r in bound.loop_locals},
            force_slots=self.slow,
        )
        self.cleanups = {
            i: method for i, node in bound.nodes.items()
            for method in node.methods if method.kind == "cleanup"
        }
        self.cleanup_words = list(batched(self.cleanups, 64))
        self.cleanup_slots = {
            i: (word, bit) for word, instances in enumerate(self.cleanup_words)
            for bit, i in enumerate(instances)
        }
        self.flags: dict[ExternalRef | OutputRef, int] = self._init_flags()
        self.program = lower_program(
            spec, bound, self.layout, self.flags, self.cleanup_slots,
            {i: self.clear_flags(e) for i, e in enumerate(spec.entries.values()) if e.slow},
        ) if self.slow else None
        if self.program:
            # The thunk sees only an offset, even when a handler reads a projected field.
            for call in self.program.calls:
                for arg in call.args:
                    if not isinstance(arg, Arg):
                        continue
                    ref = arg.ref
                    if ref.fields:
                        projections[bound.types[ref.base], ref.fields] = bound.type_of(ref)
        self.verification_checks = self._build_verification_checks(projections)
        self.members: list[str] = ["std::int32_t pending = -1;"]
        if self.flags:
            self.members.append(f"bool flags[{len(self.flags)}] = {{}};")
        if self.cleanup_words:
            words = len(self.cleanup_words)
            self.members.append(f"std::uint64_t ran_summary[{(words + 63) // 64}]{{}};")
            self.members.append(f"std::uint64_t ran[{words}]{{}};")
        self._typed: set[int] = set()
        self._scratch()

        self._values: dict[Root, str] = {}
        self._temps: dict[OutputRef, str] = {}
        self.constants: list[str] = []
        self._constant_nodes: set[int] = set()
        self.init_members: list[str] = []
        self._init_storage_members()

    def _emit_nttp_verification(
        self,
        checks: list[str],
        verified_structs: set[tuple[str, tuple[ParamFieldSpec, ...]]],
        struct_arities: set[tuple[str, int]],
        *,
        cpp_inst: str,
        family_label: str,
        nttp_params: tuple[NttpParamSpec, ...],
    ) -> None:
        if not nttp_params:
            return
        checks.append(
            f"static_assert(tapeout::detail::verify_nttp_arity<"
            f"{cpp_inst}, {len(nttp_params)}>(), "
            f'"{family_label}: NTTP arity mismatch");'
        )
        for p_idx, np_spec in enumerate(nttp_params):
            if not np_spec.is_struct:
                expected_cpp_t = _declared_scalar_cpp_type(np_spec.cpp_type)
                msg = f"{family_label}: parameter {p_idx} ({np_spec.name}: {np_spec.type}) mismatch"
                checks.append(
                    f"static_assert(tapeout::detail::verify_nttp_scalar_arg<"
                    f'{cpp_inst}, {p_idx}, "{np_spec.name}", "{np_spec.type}", '
                    f'{expected_cpp_t}>(), "{msg}");'
                )
            else:
                struct_cpp = cpp_type(np_spec.cpp_type)
                msg = f"{family_label}: parameter {p_idx} ({np_spec.name}: struct) mismatch"
                checks.append(
                    f"static_assert(tapeout::detail::verify_nttp_struct_arg<"
                    f'{cpp_inst}, {p_idx}, "{np_spec.name}", {struct_cpp}>(), "{msg}");'
                )
                declaration = (struct_cpp, np_spec.fields)
                if declaration not in verified_structs:
                    verified_structs.add(declaration)
                    struct_arities.add((struct_cpp, len(np_spec.fields)))
                    for f in np_spec.fields:
                        fname = field_name(f.name, f"NTTP struct {np_spec.cpp_type!r}")
                        assert f.cpp_type is not None
                        expected_field_cpp = _declared_scalar_cpp_type(f.cpp_type)
                        fmsg = f"NTTP struct {np_spec.cpp_type} field {fname} ({f.type}) mismatch"
                        checks.append(
                            f"static_assert(tapeout::detail::verify_nttp_field_type<"
                            f'decltype({struct_cpp}::{fname}), "{f.type}", '
                            f'{expected_field_cpp}>(), "{fmsg}");'
                        )

    def _port_wrapper_type(self, i: int, port: PortSpec, *, verify: bool = False) -> str:
        if port.is_param:
            t = f"tapeout::detail::param_t<{self.node_cpp_type(i)}>"
            return f'tapeout::Param<{t}, "{port.name}">'
        t = self.types[self.bound.port_types[i, port.name]]
        if port.is_aggregate:
            count = len(self.lists[i, port.name])
            if port.is_tensor:
                assert port.dims is not None
                view = "Vector" if len(port.dims) == 1 else "Matrix"
                args = [t]
                for dim in port.dims:
                    if isinstance(dim, str):
                        size = self.bound.resolved_nttp_args[i][dim]
                        assert isinstance(size, StructuralScalar)
                        args.append(str(size.value))
                    else:
                        args.append("std::dynamic_extent" if dim is None else str(dim))
                t = f"tapeout::{view}<{', '.join(args)}>"
            wrapper = f'tapeout::ListIn<{t}, "{port.name}", {count}>'
            if verify and port.is_tensor and count:
                return f"tapeout::detail::TensorListPort<{wrapper}, list{i}_{port.name}>"
            return wrapper
        if port.is_tensor and i not in self.bound.map_sizes:
            ref = (
                Ref(OutputRef(i, port.name)) if port.access == "write"
                else self.spec.instances[i].reads[port.name]
            )
            assert isinstance(ref, Ref)
            shape = self.bound.shape_of(ref)
            assert shape is not None
            view = "Vector" if len(shape) == 1 else "Matrix"
            t = f"tapeout::{view}<{t}, {', '.join(map(str, shape))}>"
        if port.access == "read":
            wrapper = "EventIn" if port.is_event else "In"
        elif port.immutable:
            wrapper = "ConstOut"
        elif port.is_event:
            wrapper = "EventOut"
        else:
            wrapper = "EphemeralOut" if port.ephemeral else "Out"
        return f'tapeout::{wrapper}<{t}, "{port.name}">'

    def _build_verification_checks(
        self, projections: Mapping[tuple[ValueType, tuple[str, ...]], ValueType]
    ) -> list[str]:
        """Build compile-time static_assert checks verifying live C++ headers vs registry."""
        checks: list[str] = []
        verified_structs: set[tuple[str, tuple[ParamFieldSpec, ...]]] = set()
        struct_arities: set[tuple[str, int]] = set()

        # 1. Verify every distinct emitted value specialization (externals, buffers, ports).
        for vt, val_cpp in self.types.items():
            ts = self.types_by_name[vt.family]
            copy_assignable = "true" if ts.copy_assignable else "false"
            checks.append(
                f"static_assert(tapeout::detail::verify_value_contract<"
                f'{val_cpp}, {copy_assignable}>(), "value family {vt.family} contract mismatch");'
            )
            self._emit_nttp_verification(
                checks,
                verified_structs,
                struct_arities,
                cpp_inst=val_cpp,
                family_label=f"value family {vt.family}",
                nttp_params=ts.nttp_params,
            )

        for (root, fields), expected in projections.items():
            path = ".".join(field_name(name, f"type {root!r}") for name in fields)
            expr = f"std::declval<{self.types[root]}&>().{path}"
            checks.append(
                f"static_assert(std::is_same_v<std::remove_const_t<decltype({expr})>, "
                f'{self.types[expected]}>, "projected field {root.family}.{path} '
                'type does not match registry");'
            )

        # Instances of one specialization can receive different tensor sizes.
        verified_insts: set[tuple[str, tuple[str, ...]]] = set()
        for i, node in self.bound.nodes.items():
            inst_cpp = self._node_cpp_types[i]
            signatures = tuple(
                ", ".join(self._port_wrapper_type(i, port, verify=True) for port in method.ports)
                for method in node.methods
            )
            if (inst_cpp, signatures) in verified_insts:
                continue
            verified_insts.add((inst_cpp, signatures))
            if (params := node.params) is not None:
                t = f"tapeout::detail::param_t<{inst_cpp}>"
                match = _param_matches(t, params)
                checks.append(
                    f'static_assert({match}, "node family {node.name} parameter type mismatch");'
                )
            has_state = "true" if node.has_state else "false"
            checks.append(
                f"static_assert(tapeout::detail::verify_node_contract<"
                f'{inst_cpp}, {has_state}, {len(node.methods)}>(), '
                f'"node family {node.name} contract mismatch");'
            )
            for m_idx, method in enumerate(node.methods):
                is_static = "true" if method.is_static else "false"
                ports_suffix = f", {signatures[m_idx]}" if signatures[m_idx] else ""
                checks.append(
                    f"static_assert(tapeout::detail::verify_method_contract<"
                    f'{inst_cpp}, {m_idx}, tapeout::MethodKind::{method.kind}, '
                    f'"{method.name}", {is_static}{ports_suffix}>(), '
                    f'"node family {node.name} method {method.name} mismatch");'
                )
            self._emit_nttp_verification(
                checks,
                verified_structs,
                struct_arities,
                cpp_inst=inst_cpp,
                family_label=f"node family {node.name}",
                nttp_params=node.nttp_params,
            )
        for t, struct in self.param_structs.items():
            struct_arities.add((t, len(struct.fields)))
            for f in struct.fields:
                match = _param_matches(f"decltype({t}::{f.name})", f)
                checks.append(
                    f'static_assert({match}, "parameter struct {struct.cpp_type} '
                    f'field {f.name}: '
                    f'registry type {f.type} does not match the header");'
                )
        for struct_cpp, count in sorted(struct_arities):
            checks.append(
                f"static_assert(tapeout::detail::verify_param_struct_arity<"
                f'{struct_cpp}, {count}>(), "parameter struct {struct_cpp} field arity mismatch");'
            )
        return checks

    def node_cpp_type(self, i: int) -> str:
        """Return the fully qualified C++ type (including NTTP arguments) for instance ``i``."""
        return self._node_cpp_types[i]

    def _entry_flags(self, entry: Entry) -> Iterator[ExternalRef | OutputRef]:
        for name in entry.clears:
            yield ExternalRef(name)
        for call in entry.plan.all_nodes():
            op = self.spec.calls[call]
            if isinstance(op, Method):
                for port in self.bound.methods[call].ports:
                    if port.access == "write" and port.is_event:
                        yield OutputRef(op.instance, port.name)

    def _init_flags(self) -> dict[ExternalRef | OutputRef, int]:
        """Keep flags cleared by the same group together, including internal events."""
        flags: dict[ExternalRef | OutputRef, int] = {}
        for name in self._ordered_entries():
            entry = self.spec.entries[name]
            if name != "all" or self.slow:
                for flag in self._entry_flags(entry):
                    flags.setdefault(flag, len(flags))
        for name in self.spec.externals:
            flags.setdefault(ExternalRef(name), len(flags))
        for i, node in self.bound.nodes.items():
            for method in node.methods:
                for port in method.ports:
                    if port.access == "write" and port.is_event:
                        flags.setdefault(OutputRef(i, port.name), len(flags))
        return flags

    def _init_constexpr_constants(self, members: dict[Root | int, str]) -> None:
        """Emit in-place inline constexpr holders in board_layout.hpp for ConstOut nodes."""
        addressed = {
            ref.base.node_id for refs in self.lists.values() for ref in refs
            if isinstance(ref.base, OutputRef)
        }
        if self.program:
            addresses = chain(
                (arg for call in self.program.calls for arg in call.args if isinstance(arg, Arg)),
                (copy.source for copy in self.program.copies),
            )
            addressed.update(
                arg.ref.base.node_id for arg in addresses if isinstance(arg.ref.base, OutputRef)
            )
        for i, node in self.bound.nodes.items():
            if not node.has_immutable_outputs:
                continue
            self._constant_nodes.add(i)
            if i in addressed:
                members[i] = f"Const{i} c{i} = Const{i}::make();"
            init_m = node.methods[0]
            outs = [port for port in init_m.ports if port.access == "write"]
            args: list[str] = []
            inits: list[str] = []
            self.constants.append(f"struct Const{i} {{")
            for idx, port in enumerate(outs):
                root = OutputRef(i, port.name)
                out_t = self.cpp[root]
                self.constants.append(f"    {out_t} o{idx};")
                inits.append(f"o{idx}(tapeout::Value<{out_t}>::invalid())")
                args.append(f'tapeout::ConstOut<{out_t}, "{port.name}">{{o{idx}}}')
                self._values[root] = f"c{i}.o{idx}"
            pointer = f"{self.node_cpp_type(i)}::tapeout_methods::pointer<0>"
            call = f"(void){pointer}({', '.join(args)});"
            out_names = ", ".join(port.name for port in outs)
            self.constants.extend([
                f"    constexpr Const{i}() : {', '.join(inits)} {{",
                f"        {call}",
                "    }",
                f"    static consteval Const{i} make() {{ return Const{i}{{}}; }}",
                "};",
                f"inline constexpr Const{i} c{i}{{}};  "
                f"// ConstOut node {node.name} (outputs: {out_names})",
            ])

    def _ordered_entries(self) -> list[str]:
        return sorted(self.spec.entries, key=lambda k: (self.spec.entries[k].slow, k == "all"))

    def _storage_order(self) -> Iterator[Root | int]:
        """Visit fast named groups, then fast all, then slow groups."""
        for name in self._ordered_entries():
            for call in self.spec.entries[name].plan.all_nodes():
                op = self.spec.calls[call]
                if op is None:
                    continue
                if isinstance(op, Copy):
                    yield self.bound.resolve(op.source).base
                    yield op.target.base
                    continue
                if isinstance(op, Fused):
                    for m, method in zip(op.methods, self.bound.fused[call], strict=True):
                        yield from self._method_storage(m.instance, method)
                else:
                    yield from self._method_storage(op.instance, self.bound.methods[call])

    def _method_storage(self, i: int, method: MethodSpec) -> Iterator[Root | int]:
        instance = self.spec.instances[i]
        for port in method.ports:
            if port.access != "read":
                continue
            source = instance.reads[port.name]
            if isinstance(source, Ref):
                yield self.bound.resolve(source).base
                continue
            for ref in source:
                root = self.bound.resolve(ref).base
                if isinstance(root, OutputRef) and root.node_id in self._constant_nodes:
                    yield root.node_id  # Board copy for a list
                else:
                    yield root
        yield i
        for port in method.ports:
            if port.access == "write":
                output = OutputRef(i, port.name)
                dest = self.spec.in_place.get(output)
                yield dest.base if dest else output

    def _init_storage_members(self) -> None:
        spec = self.spec
        members: dict[Root | int, str] = {}
        self._init_constexpr_constants(members)
        for index, (root, t) in enumerate(self.cpp.items()):
            if root in spec.in_place or root in self._values or root in self.bound.loop_locals:
                continue
            name = f"v{index}"
            buffer = self.bound.buffers.get(root)
            if buffer is None:
                member = f"{t} {name} = (tapeout::Value<{t}>::invalid());"
            else:
                align = _tensor_alignment(f"{t}[{buffer.size}]")
                member = (
                    f"alignas({align}) tapeout::detail::FixedBuffer<{t}, {buffer.size}> {name};"
                )
            if isinstance(root, OutputRef) and root in self.layout.off_board:
                self._temps[root] = name
                # Construction skips event writers, but propagation can still read their outputs.
                self.init_members.append(member)
            else:
                self._values[root] = name
                members[root] = member
        for i, node in self.bound.nodes.items():
            if node.has_state:
                size = self.bound.map_sizes.get(i)
                extent = f"[{size}]" if size else ""
                members[i] = f"union {{ {self.node_cpp_type(i)} state{i}{extent}; }};"
        for key in self._storage_order():
            if declaration := members.pop(key, None):
                self.members.append(declaration)
        self.members.extend(members.values())
        if any(node.has_state for node in self.bound.nodes.values()):
            self.members.append("std::size_t constructed = 0;")

    def offset(self, ref: Ref, slot: int | None = None) -> str:
        root = self.bound.types[ref.base]
        path = ".".join(field_name(name, f"type {root!r}") for name in ref.fields)
        if slot is not None:
            offset = f"offsetof(Board, scratch) + offsetof(SlowScratch, s{slot})"
        else:
            member = self._values[ref.base]
            if ref.index is None:
                return f"offsetof(Board, {member}{'.' + path if path else ''})"
            offset = f"offsetof(Board, {member})"
        t = self.cpp[ref.base]
        if ref.index is not None:
            offset += f" + {ref.index} * sizeof({t})"
        if path:
            offset += f" + offsetof({t}, {path})"
        return offset

    def _list_entry(self, ref: Ref) -> str:
        ref = self.bound.resolve(ref)
        offset = self.offset(ref)
        shape = self.bound.shape_of(ref)
        if shape is None:
            return offset
        return f"{{{offset}, {{{', '.join(map(str, shape))}}}}}"

    def list_tables(self) -> list[str]:
        tables = []
        for (i, name), refs in self.lists.items():
            if refs:
                shape = self.bound.shape_of(refs[0])
                entry = (
                    f"tapeout::detail::ListTensor<{len(shape)}>" if shape else "std::uint32_t"
                )
                entries = ", ".join(map(self._list_entry, refs))
                tables.append(f"inline constexpr {entry} list{i}_{name}[] = {{\n    {entries}}};")
        if not tables:
            return []
        return [
            "#pragma GCC diagnostic push",
            '#pragma GCC diagnostic ignored "-Winvalid-offsetof"',
            *tables,
            "#pragma GCC diagnostic pop",
        ]

    def _extent(self, root: OutputRef) -> str:
        buffer = self.bound.buffers.get(root)
        return f"[{buffer.size}]" if buffer else ""

    def _slot_type(self, root: OutputRef) -> str:
        return self.cpp[root] + self._extent(root)

    def _packing(self, name: str, slots: Iterable[tuple[OutputRef, int]]) -> list[str]:
        cells: dict[int, set[tuple[str, str]]] = {}
        for root, index in slots:
            tensor = root in self.bound.buffers and root not in self.bound.loop_locals
            t = self._slot_type(root) if tensor else self.cpp[root]
            align = _tensor_alignment(t) if tensor else f"alignof({t})"
            cells.setdefault(index, set()).add((t, align))

        lines = [f"struct {name} {{"]
        for i in range(len(cells)):
            types = sorted(cells[i])
            align = _maximum([a for _, a in types])
            size = _maximum([f"sizeof({t})" for t, _ in types])
            lines.append(f"    alignas({align}) std::byte s{i}[{size}];")
        return [*lines, "};"]

    def _scratch(self) -> None:
        """Select the smaller packing per entry using the target's size and alignment."""
        self.packings: list[str] = []
        layouts: list[str] = []
        for i, routes in enumerate(self.layout.entries):
            if not routes.slots or i in self.slow:
                continue
            self.packings.extend(self._packing(f"Mixed{i}", routes.slots.items()))
            if routes.typed_slots is not routes.slots:
                self._typed.add(i)
                self.packings.extend(self._packing(f"Typed{i}", routes.typed_slots.items()))
                self.packings.extend([
                    f"inline constexpr bool typed{i} = sizeof(Typed{i}) < sizeof(Mixed{i});",
                    f"using Scratch{i} = std::conditional_t<typed{i}, Typed{i}, Mixed{i}>;",
                ])
                layouts.append(f"Scratch{i}")
            else:
                layouts.append(f"Mixed{i}")
        if self.program and self.program.scratch:
            slots = ((root, slot) for slot, root in self.program.scratch.items())
            self.packings.extend(self._packing("SlowScratch", slots))
            layouts.append("SlowScratch")
        size = _maximum([f"sizeof({t})" for t in layouts]) if layouts else "0"
        self.members.append(f"static constexpr std::size_t scratch_bytes = {size};")
        if layouts:
            align = _maximum([f"alignof({t})" for t in layouts])
            self.members.append(f"alignas({align}) std::byte scratch[scratch_bytes];")

    def flag(self, base: ExternalRef | OutputRef) -> str:
        return f"b->flags[{self.flags[base]}]"

    def clear_flags(self, entry: Entry) -> list[int]:
        return sorted({self.flags[flag] for flag in self._entry_flags(entry)})

    def locals(self, chunk: Chunk, entry: int) -> list[str]:
        slots = self.layout.entries[entry].slots
        locals_: list[str] = []
        for item in chunk:
            if not isinstance(item, NodeItem):
                continue
            access = self.bound.access[item.node_id]
            assert access is not None
            for root in access.writes:
                if root in self._temps and root not in slots:
                    t, extent = self.cpp[root], self._extent(root)
                    align = f"alignas({_tensor_alignment(t + extent)}) " if extent else ""
                    locals_.append(f"{align}{t} {self._temps[root]}{extent};")
        return locals_

    def _root(self, root: Root, entry: int | None, write: bool) -> str:
        if isinstance(root, OutputRef) and root.node_id in self._constant_nodes:
            return self._values[root]
        if not isinstance(root, OutputRef) or root not in self._temps:
            return f"b->{self._values[root]}" + (".values()" if root in self.bound.buffers else "")
        name = self._temps[root]
        if entry is None:
            return f"init.{name}" + (".values()" if root in self.bound.buffers else "")
        route = self.layout.entries[entry]
        if root not in route.slots:
            return name
        offset = f"offsetof(Mixed{entry}, s{route.slots[root]})"
        if entry in self._typed:
            typed = f"offsetof(Typed{entry}, s{route.typed_slots[root]})"
            offset = f"(typed{entry} ? {typed} : {offset})"
        address = f"b->scratch + {offset}"
        # Start the lifetime at the executed writer. Array new returns the first element.
        if write:
            ptr = f"::new ({address}) {self._slot_type(root)}"
        else:
            ptr = f"std::launder(reinterpret_cast<{self.cpp[root]}*>({address}))"
        return f"({ptr})" if root in self.bound.buffers else f"(*{ptr})"

    def value(
        self,
        ref: Ref,
        entry: int | None = None,
        *,
        write: bool = False,
        step: int = 0,
    ) -> str:
        ref = self.bound.resolve(ref)
        expr = self._root(ref.base, entry, write)
        if ref.index is not None:
            offset = f" + i * {step}" if step else ""
            expr += f"[{ref.index}{offset}]"
        for name in ref.fields:
            expr += "." + field_name(name, f"type {self.bound.types[ref.base]!r}")
        return expr

    def _loop(self, i: int, loop: _MapLoop | None, statement: str) -> str:
        if loop is None:
            return statement
        shape = self.spec.instances[i].map_shape
        assert shape is not None
        # Keep arrays intact for GCC unless the inner loop also reads a slice.
        binding = "auto* const " if loop.sliced else "auto&& "
        arrays = "".join(binding + array for array in loop.arrays)
        statement = "".join(loop.locals) + statement
        if len(shape) == 2 and loop.strided:
            rows, cols = shape
            columns = "".join(loop.columns)
            return (
                f"{{ {arrays}for (std::size_t map_c = 0; map_c < {cols}; ++map_c) "
                f"{{ {columns}for (std::size_t map_r = 0; map_r < {rows}; ++map_r) "
                f"{{ [[maybe_unused]] const std::size_t map_index = map_c * {rows} + map_r; "
                f"{statement} }} }} }}"
            )
        size = self.bound.map_sizes[i]
        return (
            f"{{ {arrays}for (std::size_t map_index = 0; map_index < {size}; ++map_index) "
            f"{{ {statement} }} }}"
        )

    def _mapped_arg(
        self, loop: _MapLoop, ref: Ref, write: bool, entry: int | None, position: int,
    ) -> str:
        root = ref.base
        if not write and isinstance(root, OutputRef) and root in loop.elements:
            return loop.elements[root]
        if write and root in self.bound.loop_locals:
            value = f"f{len(loop.locals)}"
            loop.locals.append(f"{self.cpp[root]} {value}; ")
        else:
            # A scratch write starts the whole array's lifetime, exactly once.
            array = self.value(ref, entry, write=write)
            name = f"map_arg{loop.port_count + position}"
            value = f"{name}[{_map_offset(ref)}]"
            if ref.index is not None:
                array = f"std::addressof({array})"
                if (
                    ref.strides is not None and len(ref.strides) == 2 and ref.strides[0] == 0
                    and is_arithmetic_cpp_type(self.cpp[root])
                ):
                    loop.columns.append(f"const auto {name}_col = {value}; ")
                    value = f"{name}_col"
                else:
                    loop.sliced = True
            loop.arrays.append(f"{name} = {array}; ")
            loop.strided |= ref.strides is not None
        if write:
            assert isinstance(root, OutputRef)
            loop.elements[root] = value
        return value

    def _call(self, i: int, method: MethodSpec, entry: int | None, loop: _MapLoop | None) -> str:
        instance = self.spec.instances[i]
        node = self.bound.nodes[i]
        args: list[str] = []
        for port in method.ports:
            if loop is not None and port.is_tensor:
                write = port.access == "write"
                ref = Ref(OutputRef(i, port.name)) if write else instance.reads[port.name]
                assert isinstance(ref, Ref)
                value = self._mapped_arg(loop, ref, write, entry, len(args))
            elif port.is_param:
                value = f"params.p{i}"
                if i in self.bound.map_sizes:
                    index_expr = f"{value}.size() == 1 ? 0 : map_index"
                    # Even a const vector<bool> can return a proxy instead of a bool.
                    value = f"static_cast<const Params::P{i}&>({value}[{index_expr}])"
            elif port.access == "write":
                root = OutputRef(i, port.name)
                value = self.value(Ref(root), entry, write=True)
                if port.is_event:
                    value += f", {self.flag(root)}"
            elif port.is_aggregate:
                table = f"list{i}_{port.name}" if self.lists[i, port.name] else "{}"
                value = f"b, {table}"
            else:
                ref = instance.reads[port.name]
                assert isinstance(ref, Ref)
                value = self.value(ref, entry)
                if port.is_tensor and ref.index is not None:
                    value = f"std::addressof({value})"
            args.append(f"{self._port_wrapper_type(i, port)}{{{value}}}")
        if loop is not None:
            loop.port_count += len(args)
        index = node.methods.index(method)
        pointer = f"{self.node_cpp_type(i)}::tapeout_methods::pointer<{index}>"
        target = pointer
        if not method.is_static:
            state = f"b->state{i}"
            if i in self.bound.map_sizes:
                state += "[map_index]"
            target = f"({state}.*{pointer})"
        return f"{target}({', '.join(args)})"

    def initialize(self, i: int) -> str:
        node = self.bound.nodes[i]
        t = self.node_cpp_type(i)
        init = next((m for m in node.methods if m.kind == "init"), None)
        loop = _MapLoop() if i in self.bound.map_sizes else None
        value = self._call(i, init, None, loop) if init else None
        if node.has_state:
            # Construct directly from the init result: even a move may be unavailable.
            expr = f"({value})" if value else "{}"
            index = "[map_index]" if i in self.bound.map_sizes else ""
            address = f"std::addressof(b->state{i}{index})"
            stmt = f"::new ({address}) {t}{expr}; ++b->constructed;"
        elif value:
            stmt = f"(void){value};"
        else:
            stmt = (
                f"if constexpr (!std::is_trivially_default_constructible_v<{t}> || "
                f"!std::is_trivially_destructible_v<{t}>) (void){t}{{}};"
            )
        return self._loop(i, loop, stmt)

    def cleanup(self, i: int) -> str:
        loop = _MapLoop() if i in self.bound.map_sizes else None
        expr = self._call(i, self.cleanups[i], None, loop)
        return self._loop(i, loop, expr + ";")

    def invoke(self, call: NodeId, entry: int | None) -> str:
        op = self.spec.calls[call]
        if op is None:
            return ""
        if isinstance(op, Fused):
            shared = _MapLoop()
            body = " ".join(
                self._call(m.instance, method, entry, shared) + ";"
                for m, method in zip(op.methods, self.bound.fused[call], strict=True)
            )
            return self._loop(op.methods[0].instance, shared, body)
        if isinstance(op, Method):
            method = self.bound.methods[call]
            if entry is None and method.kind == "event":
                return ""
            loop = _MapLoop() if op.instance in self.bound.map_sizes else None
            expr = self._call(op.instance, method, entry, loop)
            stmt = self._loop(op.instance, loop, expr + ";")
            if entry is not None and op.instance in self.cleanup_slots:
                # Set before the call so a method that throws is still cleaned up.
                word, bit = self.cleanup_slots[op.instance]
                return (
                    f"b->ran_summary[{word // 64}] |= std::uint64_t{{1}} << {word % 64}; "
                    f"b->ran[{word}] |= std::uint64_t{{1}} << {bit}; {stmt}"
                )
            return stmt
        multiple = op.count > 1
        # Neighbouring elements already vectorize. A field's elements aren't an array of its type.
        if (
            multiple and (op.source_stride, op.target_stride) != (1, 1)
            and not op.source.fields and not op.target.fields
        ):
            source = self.value(op.source, entry)
            target = self.value(op.target, entry, write=True)
            return (
                f"tapeout::detail::copy_steps<{op.count}, {op.target_stride}, {op.source_stride}>("
                f"std::addressof({target}), std::addressof({source}));"
            )
        source = self.value(op.source, entry, step=op.source_stride if multiple else 0)
        target = self.value(op.target, entry, write=True, step=op.target_stride if multiple else 0)
        prefix = f"for (std::size_t i = 0; i < {op.count}; ++i) " if multiple else ""
        return f"{prefix}{target} = std::as_const({source});"
