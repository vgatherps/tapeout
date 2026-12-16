"""Lower resolved calls and storage routes to addressable C++ expressions."""

import struct
from collections.abc import Mapping

from tapeout.emit._cpp import cpp_type, field_name, node_header, value_header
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
from tapeout.registry import MethodSpec, RegistrySpec
from tapeout.sort.types import NodeId

type Root = ExternalRef | OutputRef | BufferRef


def _constant(constant: StructuralConstant) -> str:
    # Encode once at the target precision, preserving signed zero.
    scalar, fmt, width = ("float", ">f", 32) if constant.type == "F32" else ("double", ">d", 64)
    bits = int.from_bytes(struct.pack(fmt, constant.value), "big")
    literal = f"std::uint{width}_t{{0x{bits:x}}}"
    return f"tapeout::detail::StructuralConstant<{scalar}, {literal}>::output"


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
        self.node_headers = {i: node_header(node) for i, node in bound.nodes.items()}
        self.headers = {self.node_headers[i] for i, node in bound.nodes.items() if node.has_state}

        # A field can reach a port without ever having its own storage root.
        used = set(bound.types.values())
        used.update(bound.type_of(ref) for ref in spec.outputs.values() if ref.fields)
        used.update(
            port.type
            for node in bound.nodes.values()
            for method in node.methods
            for port in method.ports
            if not port.is_param
        )
        self.types: dict[str, str] = {}
        for value in registry.types:
            if value.name in used:
                self.headers.add(value_header(value))
                self.types[value.name] = cpp_type(value.cpp_type)
        self.cpp = {root: self.types[t] for root, t in bound.types.items()}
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
        self.init_members: list[str] = []
        self._init_storage_members()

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

    def _init_storage_members(self) -> None:
        """Partition storage roots into constants, temps, scalars, and buffers."""
        spec = self.spec
        scalars: list[str] = []
        buffers: list[str] = []
        for index, (root, t) in enumerate(self.cpp.items()):
            if root in spec.in_place:
                continue
            name = f"v{index}"
            if isinstance(root, OutputRef):
                source = spec.instances[root.node_id]
                if isinstance(source, StructuralConstant):
                    self._values[root] = _constant(source)
                    continue
                if root in self.layout.off_board:
                    self._temps[root] = name
                    self.init_members.append(f"{t} {name} = tapeout::Value<{t}>::invalid();")
                    continue
            self._values[root] = f"b->{name}"
            if isinstance(root, BufferRef):
                size = spec.buffers[root].size
            elif isinstance(root, ExternalRef) and isinstance(
                ext := spec.externals[root.name], Buffer
            ):
                size = ext.size
            else:
                scalars.append(f"{t} {name} = tapeout::Value<{t}>::invalid();")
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
                t = self.types[port.type]
                value = self.value(instance.reads[port.name], entry)
            args.append(f'tapeout::{wrapper}<{t}, "{port.name}">{{{value}}}')
        index = node.methods.index(method)
        pointer = f"{cpp_type(node.cpp_type)}::tapeout_methods::pointer<{index}>"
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
