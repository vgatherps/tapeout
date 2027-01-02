"""Lower runtime schedules to shared records, before assigning byte offsets."""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field, replace
from typing import Literal

from tapeout.emit.bindings import BoardSpec, BoundBoard, Copy, Fused, Ref
from tapeout.emit.storage import Layout, Routes, walk
from tapeout.ir.refs import Endpoint, OutputRef
from tapeout.registry import StructuralValue
from tapeout.sort import NodeItem


@dataclass(frozen=True)
class Arg:
    ref: Ref
    slot: int | None
    flag_or_count: int = 0


@dataclass(frozen=True)
class Call:
    instance: int
    method: int
    args: tuple[Arg, ...]
    ran: int


@dataclass(frozen=True)
class CopyRun:
    source: Arg
    target: Arg
    count: int
    source_stride: int
    target_stride: int


@dataclass(frozen=True)
class Step:
    kind: Literal["guard", "call", "copy"]
    index: int
    end: int = 0


def ranges(flags: list[int]) -> Iterator[tuple[int, int]]:
    first = 0
    for end, flag in enumerate(flags, 1):
        if end == len(flags) or flags[end] != flag + 1:
            yield flags[first], end - first
            first = end


@dataclass
class Program:
    calls: dict[Call, int] = field(default_factory=dict)
    copies: dict[CopyRun, int] = field(default_factory=dict)
    steps: list[Step] = field(default_factory=list)
    clears: list[tuple[int, int]] = field(default_factory=list)
    groups: dict[int, tuple[int, int, int, int]] = field(default_factory=dict)
    scratch: dict[int, OutputRef] = field(default_factory=dict)

    def arg(self, route: Routes, ref: Ref, flag_or_count: int = 0) -> Arg:
        if isinstance(ref.base, OutputRef) and ref.base in route.slots:
            slot = route.slots[ref.base]
            # Use one representative per slot so equivalent addresses compare equal.
            root = self.scratch.setdefault(slot, ref.base)
            if root != ref.base:
                ref = replace(ref, base=root)
            return Arg(ref, slot, flag_or_count)
        return Arg(ref, None, flag_or_count)


def lower_program(
    spec: BoardSpec, bound: BoundBoard, layout: Layout, flags: Mapping[Endpoint, int],
    cleanup_slots: Mapping[int, tuple[int, int]], clears: Mapping[int, list[int]],
) -> Program:
    program = Program()
    static: dict[tuple[str, tuple[tuple[str, StructuralValue], ...]], int] = {}

    def operation(name: str, route: Routes, item: NodeItem) -> Step:
        op = spec.calls[item.node_id]
        assert op is not None
        if isinstance(op, Copy):
            copy = CopyRun(
                program.arg(route, bound.resolve(op.source)), program.arg(route, op.target),
                op.count, op.source_stride, op.target_stride,
            )
            return Step("copy", program.copies.setdefault(copy, len(program.copies)))
        i = op.methods[0].instance if isinstance(op, Fused) else op.instance
        node = bound.nodes[i]
        context = f"slow group {name!r}, node {i} ({node.name})"
        if isinstance(op, Fused):
            raise ValueError(f"{context}: map_expr is not supported")
        if i in bound.map_sizes:
            raise ValueError(f"{context}: mapped nodes are not supported")
        method = bound.methods[item.node_id]
        args = []
        for port in method.ports:
            if port.is_aggregate or port.is_tensor:
                kind = "ListIn" if port.is_aggregate else "tensor"
                raise ValueError(f"{context}: {kind} port {port.name!r} is not supported")
            flag_or_count = 0
            if port.access == "write":
                root = OutputRef(i, port.name)
                ref = bound.resolve(Ref(root))
                if port.is_event:
                    flag_or_count = flags[root]
                elif root in route.slots:
                    flag_or_count = 1
            else:
                source = spec.instances[i].reads[port.name]
                assert isinstance(source, Ref)
                ref = bound.resolve(source)
            args.append(program.arg(route, ref, flag_or_count))
        word, bit = cleanup_slots.get(i, (0, -1))
        if not node.has_state:
            i = static.setdefault((node.name, tuple(bound.resolved_nttp_args[i].items())), i)
        call = Call(i, node.methods.index(method), tuple(args), 64 * word + bit)
        return Step("call", program.calls.setdefault(call, len(program.calls)))

    starts: dict[tuple[Step, ...], int] = {}
    offsets: dict[tuple[tuple[int, int], ...], int] = {}
    for index, name in enumerate(spec.entries):
        if index not in clears:
            continue
        route = layout.entries[index]
        steps: list[Step] = []
        opened: list[int] = []
        for _, item in walk(route.chunks):
            if item is None:
                start = opened.pop()
                steps[start] = Step("guard", steps[start].index, len(steps))
            elif isinstance(item, NodeItem):
                steps.append(operation(name, route, item))
            else:
                opened.append(len(steps))
                steps.append(Step("guard", flags[spec.events[item]]))
        sequence = tuple(steps)
        clear = tuple(ranges(clears[index]))
        if sequence not in starts:
            starts[sequence] = len(program.steps)
            program.steps.extend(sequence)
        if clear not in offsets:
            offsets[clear] = len(program.clears)
            program.clears.extend(clear)
        program.groups[index] = starts[sequence], len(steps), offsets[clear], len(clear)
    return program
