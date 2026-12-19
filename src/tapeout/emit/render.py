"""Lower resolved calls and storage routes to addressable C++ expressions."""

import struct
from collections.abc import Mapping

from tapeout.emit._cpp import (
    cpp_type,
    field_name,
    is_builtin_cpp_type,
    node_header,
    require_header,
    value_header,
)
from tapeout.emit.bindings import (
    BoardSpec,
    Buffer,
    BufferRef,
    Entry,
    Instance,
    Method,
    Ref,
    check_board,
)
from tapeout.emit.storage import Chunk, plan_storage
from tapeout.ir.nodes import StructuralConstant
from tapeout.ir.refs import ExternalRef, OutputRef
from tapeout.registry import (
    MethodSpec,
    NodeSpec,
    NttpParamSpec,
    PortSpec,
    RegistrySpec,
    StructuralScalar,
    StructuralStruct,
    StructuralValue,
    TypeSpec,
    ValueType,
    coerce_structural_scalar,
    format_abi_type,
)
from tapeout.sort.types import NodeId

type Root = ExternalRef | OutputRef | BufferRef


def _constant(constant: StructuralConstant) -> str:
    # Encode once at the target precision, preserving signed zero.
    scalar, fmt, width = ("float", ">f", 32) if constant.type == "F32" else ("double", ">d", 64)
    bits = int.from_bytes(struct.pack(fmt, constant.value), "big")
    literal = f"std::uint{width}_t{{0x{bits:x}}}"
    return f"tapeout::detail::StructuralConstant<{scalar}, {literal}>::output"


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


_NTTP_BOUNDS_CPP_TYPE: dict[str, str] = {
    "f64": "double",
    "f32": "float",
    "i64": "std::int64_t",
    "u64": "std::uint64_t",
    "bool": "bool",
}


def _render_nttp_bounds(spec: NttpParamSpec) -> str:
    bound_t = _NTTP_BOUNDS_CPP_TYPE[spec.type]
    bounds = spec.bounds
    if bounds is None:
        return f"tapeout::NttpBounds<{bound_t}>{{}}"
    inits: list[str] = []
    for attr in ("min_inc", "min_exc", "max_inc", "max_exc"):
        val = getattr(bounds, attr)
        if val is not None:
            scalar = coerce_structural_scalar(
                val, spec.type, context=f"NTTP parameter {spec.name!r} bound {attr}"
            )
            inits.append(f".has_{attr} = true")
            inits.append(f".{attr} = {_render_scalar_literal(scalar)}")
    return f"tapeout::NttpBounds<{bound_t}>{{{', '.join(inits)}}}"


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


def _port_wrapper_type(
    port: PortSpec,
    node: NodeSpec,
    port_cpp: str | None,
) -> str:
    if port.kind == "param":
        assert node.params is not None
        return f'tapeout::Param<{cpp_type(node.params.cpp_type)}, "{port.name}">'
    assert port_cpp is not None
    if port.access == "write":
        if port.immutable:
            wrapper = "ConstOut"
        elif port.kind == "event":
            wrapper = "EventOut"
        elif port.ephemeral:
            wrapper = "EphemeralOut"
        else:
            wrapper = "Out"
    else:
        wrapper = "EventIn" if port.kind == "event_payload" else "In"
    return f'tapeout::{wrapper}<{port_cpp}, "{port.name}">'


def _maximum(op: str, types: list[str]) -> str:
    if len(types) == 1:
        return f"{op}({types[0]})"
    return "std::max({" + ", ".join(f"{op}({t})" for t in types) + "})"


def _cells(slots: Mapping[OutputRef, int], cpp: Mapping[Root, str]) -> list[list[str]]:
    cells: list[set[str]] = [set() for _ in range(max(slots.values()) + 1)]
    for root, index in slots.items():
        cells[index].add(cpp[root])
    return [sorted(cell) for cell in cells]


def _packing(name: str, cells: list[list[str]]) -> list[str]:
    lines = [f"struct {name} {{"]
    for i, types in enumerate(cells):
        align, size = _maximum("alignof", types), _maximum("sizeof", types)
        lines.append(f"    alignas({align}) std::byte s{i}[{size}];")
    return [*lines, "};"]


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
        self.nttp_headers: dict[int, set[str]] = {}
        self._node_cpp_types: dict[int, str] = {}
        for i, node in bound.nodes.items():
            hdrs: set[str] = set()
            base_cpp = cpp_type(node.cpp_type)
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

        # A field can reach a port without ever having its own storage root.
        used: set[ValueType] = set(bound.types.values())
        used.update(bound.type_of(ref) for ref in spec.outputs.values() if ref.fields)
        used.update(bound.port_types.values())
        ordered_used = sorted(
            used, key=lambda vt: format_abi_type(vt, types_by_name[vt.family])
        )
        self.types: dict[ValueType, str] = {
            vt: _render_value_cpp_type(vt, types_by_name, self.headers)
            for vt in ordered_used
        }
        self.cpp = {root: self.types[vt] for root, vt in bound.types.items()}
        self.verification_checks: list[str] = self._build_verification_checks()
        self.layout = plan_storage(
            [e.plan for e in spec.entries.values()], bound.access, bound.candidates if reuse else {}
        )
        self.flags: dict[ExternalRef | OutputRef, int] = self._init_flags()
        self.members: list[str] = ["std::int32_t pending = -1;"]
        if self.flags:
            self.members.append(f"bool flags[{len(self.flags)}] = {{}};")
        self._typed: set[int] = set()
        self._scratch()

        self._values: dict[Root, str] = {}
        self._temps: dict[OutputRef, str] = {}
        self.constants: list[str] = []
        self.init_members: list[str] = []
        self._init_storage_members()

    def _emit_nttp_verification(
        self,
        checks: list[str],
        verified_structs: set[str],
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
                bounds_lit = _render_nttp_bounds(np_spec)
                bmsg = f"{family_label}: parameter {p_idx} ({np_spec.name}) bounds mismatch"
                checks.append(
                    f"static_assert(tapeout::detail::verify_nttp_bounds<"
                    f'{cpp_inst}, {p_idx}, {bounds_lit}>(), "{bmsg}");'
                )
            else:
                struct_cpp = cpp_type(np_spec.cpp_type)
                msg = f"{family_label}: parameter {p_idx} ({np_spec.name}: struct) mismatch"
                checks.append(
                    f"static_assert(tapeout::detail::verify_nttp_struct_arg<"
                    f'{cpp_inst}, {p_idx}, "{np_spec.name}", {struct_cpp}>(), "{msg}");'
                )
                if struct_cpp not in verified_structs:
                    verified_structs.add(struct_cpp)
                    amsg = f"NTTP struct {np_spec.cpp_type} field arity mismatch"
                    checks.append(
                        f"static_assert(tapeout::detail::verify_nttp_struct_arity<"
                        f'{struct_cpp}, {len(np_spec.fields)}>(), "{amsg}");'
                    )
                    for f in np_spec.fields:
                        assert f.cpp_type is not None
                        fname = field_name(f.name, f"NTTP struct {np_spec.cpp_type!r}")
                        expected_field_cpp = _declared_scalar_cpp_type(f.cpp_type)
                        fmsg = f"NTTP struct {np_spec.cpp_type} field {fname} ({f.type}) mismatch"
                        checks.append(
                            f"static_assert(tapeout::detail::verify_nttp_field_type<"
                            f'decltype({struct_cpp}::{fname}), "{f.type}", '
                            f'{expected_field_cpp}>(), "{fmsg}");'
                        )

    def _build_verification_checks(self) -> list[str]:
        """Build compile-time static_assert checks verifying live C++ headers vs registry."""
        checks: list[str] = []
        verified_structs: set[str] = set()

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
                cpp_inst=val_cpp,
                family_label=f"value family {vt.family}",
                nttp_params=ts.nttp_params,
            )

        # 2. Verify every distinct emitted node specialization.
        verified_insts: set[str] = set()
        for i, node in self.bound.nodes.items():
            inst_cpp = self._node_cpp_types[i]
            if inst_cpp in verified_insts:
                continue
            verified_insts.add(inst_cpp)
            has_state = "true" if node.has_state else "false"
            checks.append(
                f"static_assert(tapeout::detail::verify_node_contract<"
                f'{inst_cpp}, {has_state}, {len(node.methods)}>(), '
                f'"node family {node.name} contract mismatch");'
            )
            for m_idx, method in enumerate(node.methods):
                is_static = "true" if method.is_static else "false"
                port_types = [
                    _port_wrapper_type(
                        port,
                        node,
                        None
                        if port.is_param
                        else self.types[self.bound.port_types[(i, port.name)]],
                    )
                    for port in method.ports
                ]
                ports_suffix = (", " + ", ".join(port_types)) if port_types else ""
                checks.append(
                    f"static_assert(tapeout::detail::verify_method_contract<"
                    f'{inst_cpp}, {m_idx}, tapeout::MethodKind::{method.kind}, '
                    f'"{method.name}", {is_static}{ports_suffix}>(), '
                    f'"node family {node.name} method {method.name} mismatch");'
                )
            self._emit_nttp_verification(
                checks,
                verified_structs,
                cpp_inst=inst_cpp,
                family_label=f"node family {node.name}",
                nttp_params=node.nttp_params,
            )
        return checks

    def node_cpp_type(self, i: int) -> str:
        """Return the fully qualified C++ type (including NTTP arguments) for instance ``i``."""
        return self._node_cpp_types[i]

    def _init_flags(self) -> dict[ExternalRef | OutputRef, int]:
        """Assign contiguous flag indices to externals first, then internal event outputs."""
        flags: dict[ExternalRef | OutputRef, int] = {
            ExternalRef(name): i for i, name in enumerate(self.spec.externals)
        }
        for i, node in self.bound.nodes.items():
            for method in node.methods:
                for port in method.ports:
                    if port.kind == "event":
                        flags.setdefault(OutputRef(i, port.name), len(flags))
        return flags

    def _init_constexpr_constants(self) -> None:
        """Emit in-place inline constexpr holders in board_layout.hpp for ConstOut nodes."""
        for i, node in self.bound.nodes.items():
            if not node.has_immutable_outputs:
                continue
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
                "};",
                f"inline constexpr Const{i} c{i}{{}};  "
                f"// ConstOut node {node.name} (outputs: {out_names})",
            ])

    def _init_storage_members(self) -> None:
        """Partition storage roots into constants, temps, scalars, and buffers."""
        spec = self.spec
        self._init_constexpr_constants()
        scalars: list[str] = []
        buffers: list[str] = []
        for index, (root, t) in enumerate(self.cpp.items()):
            if root in spec.in_place or root in self._values:
                continue
            name = f"v{index}"
            if isinstance(root, OutputRef):
                source = spec.instances[root.node_id]
                if isinstance(source, StructuralConstant):
                    self._values[root] = _constant(source)
                    continue
                if root in self.layout.off_board:
                    self._temps[root] = name
                    self.init_members.append(f"{t} {name} = (tapeout::Value<{t}>::invalid());")
                    continue
            self._values[root] = f"b->{name}"
            if isinstance(root, BufferRef):
                size = spec.buffers[root].size
            elif isinstance(root, ExternalRef) and isinstance(
                ext := spec.externals[root.name], Buffer
            ):
                size = ext.size
            else:
                scalars.append(f"{t} {name} = (tapeout::Value<{t}>::invalid());")
                continue
            buffers.append(f"tapeout::detail::FixedBuffer<{t}, {size}> {name};")
            self._values[root] += ".values()"
        self.members.extend(sorted(scalars))
        self.members.extend(buffers)

    def _scratch(self) -> None:
        """Select the smaller packing per entry using the target's size and alignment."""
        self.packings: list[str] = []
        layouts: list[str] = []
        for i, routes in enumerate(self.layout.entries):
            if not routes.slots:
                continue
            mixed = _cells(routes.slots, self.cpp)
            self.packings.extend(_packing(f"Mixed{i}", mixed))
            if routes.typed_slots is not routes.slots:
                self._typed.add(i)
                self.packings.extend(_packing(f"Typed{i}", _cells(routes.typed_slots, self.cpp)))
                self.packings.extend([
                    f"inline constexpr bool typed{i} = sizeof(Typed{i}) < sizeof(Mixed{i});",
                    f"using Scratch{i} = std::conditional_t<typed{i}, Typed{i}, Mixed{i}>;",
                ])
                layouts.append(f"Scratch{i}")
            else:
                layouts.append(f"Mixed{i}")
        size = _maximum("sizeof", layouts) if layouts else "0"
        self.members.append(f"static constexpr std::size_t scratch_bytes = {size};")
        if layouts:
            align = _maximum("alignof", layouts)
            self.members.append(f"alignas({align}) std::byte scratch[scratch_bytes];")

    def flag(self, base: ExternalRef | OutputRef) -> str:
        return f"b->flags[{self.flags[base]}]"

    def clear_flags(self, entry: Entry) -> list[str]:
        flags = {self.flag(ExternalRef(name)) for name in entry.clears}
        for call in entry.plan.all_nodes():
            op = self.spec.calls[call]
            if isinstance(op, Method):
                for port in self.bound.methods[call].ports:
                    if port.kind == "event":
                        flags.add(self.flag(OutputRef(op.instance, port.name)))
        return sorted(flags)

    def locals(self, chunk: Chunk, entry: int) -> list[str]:
        slots = self.layout.entries[entry].slots
        locals_: list[str] = []
        for call in chunk.calls:
            access = self.bound.access[call]
            assert access is not None
            for root in access.writes:
                if root in self._temps and root not in slots:
                    locals_.append(f"{self.cpp[root]} {self._temps[root]};")
        return locals_

    def _root(self, root: Root, entry: int | None, write: bool) -> str:
        if not isinstance(root, OutputRef) or root not in self._temps:
            return self._values[root]
        name = self._temps[root]
        if entry is None:
            return f"init.{name}"
        route = self.layout.entries[entry]
        if root not in route.slots:
            return name
        offset = f"offsetof(Mixed{entry}, s{route.slots[root]})"
        if entry in self._typed:
            typed = f"offsetof(Typed{entry}, s{route.typed_slots[root]})"
            offset = f"(typed{entry} ? {typed} : {offset})"
        address = f"b->scratch + {offset}"
        t = self.cpp[root]
        # Start the trivial object's lifetime at the executed writer, never before a guard.
        if write:
            return f"(*::new ({address}) {t})"
        return f"(*std::launder(reinterpret_cast<{t}*>({address})))"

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

    def _call(self, i: int, method: MethodSpec, entry: int | None) -> str:
        instance = self.spec.instances[i]
        assert isinstance(instance, Instance)
        node = self.bound.nodes[i]
        args = []
        for port in method.ports:
            if port.kind == "param":
                assert node.params is not None
                wrapper, t, value = "Param", cpp_type(node.params.cpp_type), f"params.p{i}"
            elif port.access == "write":
                root = OutputRef(i, port.name)
                t = self.cpp[root]
                value = self.value(Ref(root), entry, write=True)
                if port.kind == "event":
                    wrapper = "EventOut"
                    value += f", {self.flag(root)}"
                else:
                    wrapper = "EphemeralOut" if port.ephemeral else "Out"
            else:
                wrapper = "EventIn" if port.kind == "event_payload" else "In"
                t = self.types[self.bound.port_types[(i, port.name)]]
                value = self.value(instance.reads[port.name], entry)
            args.append(f'tapeout::{wrapper}<{t}, "{port.name}">{{{value}}}')
        index = node.methods.index(method)
        pointer = f"{self.node_cpp_type(i)}::tapeout_methods::pointer<{index}>"
        target = pointer if method.is_static else f"(b->state{i}.*{pointer})"
        return f"{target}({', '.join(args)})"

    def initialize(self, i: int) -> str | None:
        for method in self.bound.nodes[i].methods:
            if method.kind == "init":
                return self._call(i, method, None)
        return None

    def invoke(self, call: NodeId, entry: int | None) -> str:
        op = self.spec.calls[call]
        if op is None:
            return ""
        if isinstance(op, Method):
            method = self.bound.methods[call]
            if entry is None and method.kind == "event":
                return ""
            return self._call(op.instance, method, entry) + ";"
        loop = op.count > 1
        source = self.value(op.source, entry, step=op.source_stride if loop else 0)
        target = self.value(op.target, entry, write=True, step=op.target_stride if loop else 0)
        prefix = f"for (std::size_t i = 0; i < {op.count}; ++i) " if loop else ""
        return f"{prefix}{target} = std::as_const({source});"
