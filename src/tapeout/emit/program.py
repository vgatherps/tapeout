"""Lower runtime schedules to shared records, before assigning byte offsets."""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from typing import Literal

from tapeout.emit.bindings import (
    BoardSpec,
    BoundBoard,
    Construct,
    Copy,
    Fused,
    Ref,
    construction_steps,
)
from tapeout.emit.storage import Layout, Routes, walk
from tapeout.ir.refs import Endpoint, OutputRef
from tapeout.registry import MethodSpec, StructuralValue
from tapeout.sort import NodeItem


@dataclass(frozen=True)
class Arg:
    # A slot can hold both a mapped loop-local and a scalar. Keep the original
    # reference for type checks and offsets, but compare only physical addresses.
    ref: Ref = field(compare=False)
    address: Ref | tuple[int, int | None, tuple[str, ...]]
    flag_or_count: int = 0
    dims: tuple[int, ...] = ()

    @property
    def slot(self) -> int | None:
        return None if isinstance(self.address, Ref) else self.address[0]


@dataclass(frozen=True)
class ListArg:
    instance: int
    port: str


@dataclass(frozen=True)
class Call:
    instance: int
    method: int
    args: tuple[Arg | ListArg, ...]
    ran: int
    shape: tuple[int, ...] | None
    members: int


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
    calls: list[Call] = field(default_factory=list)
    copies: dict[CopyRun, int] = field(default_factory=dict)
    steps: list[Step] = field(default_factory=list)
    clears: list[tuple[int, int]] = field(default_factory=list)
    groups: dict[int, tuple[int, int, int, int]] = field(default_factory=dict)
    scratch: dict[int, OutputRef] = field(default_factory=dict)
    init: list[Construct | Step] = field(default_factory=list)

    def arg(
        self, route: Routes, ref: Ref, flag_or_count: int = 0, dims: tuple[int, ...] = (),
    ) -> Arg:
        if isinstance(ref.base, OutputRef) and ref.base in route.slots:
            slot = route.slots[ref.base]
            self.scratch.setdefault(slot, ref.base)
            return Arg(ref, (slot, ref.index, ref.fields), flag_or_count, dims)
        return Arg(ref, ref, flag_or_count, dims)


def lower_program(
    spec: BoardSpec, bound: BoundBoard, layout: Layout, flags: Mapping[Endpoint, int],
    cleanup_slots: Mapping[int, tuple[int, int]], clears: Mapping[int, list[int]],
    *, construction: bool = False,
) -> Program:
    program = Program()
    static: dict[tuple[str, tuple[tuple[str, StructuralValue], ...]], int] = {}

    def member(route: Routes, i: int, method: MethodSpec, count: int) -> Call:
        node = bound.nodes[i]
        instance = spec.instances[i]
        shape = instance.map_shape
        args: list[Arg | ListArg] = []
        for port in method.ports:
            if port.is_aggregate:
                args.append(ListArg(i, port.name))
                continue
            flag_or_count = 0
            if port.access == "write":
                root = OutputRef(i, port.name)
                ref = bound.resolve(Ref(root))
                if port.is_event:
                    flag_or_count = flags[root]
                elif root in route.slots:
                    tensor = port.is_tensor and root not in bound.loop_locals
                    flag_or_count = bound.buffers[root].size if tensor else 1
            else:
                source = instance.reads[port.name]
                assert isinstance(source, Ref)
                ref = bound.resolve(source)
            dims: tuple[int, ...] = ()
            if port.is_tensor and ref.base not in bound.loop_locals:
                dims = (ref.strides or (1, shape[0])) if shape else bound.shape_of(ref) or ()
            args.append(program.arg(route, ref, flag_or_count, dims))
        word, bit = cleanup_slots.get(i, (0, -1))
        if not node.has_state:
            i = static.setdefault((node.name, tuple(bound.resolved_nttp_args[i].items())), i)
        return Call(i, node.methods.index(method), tuple(args), 64 * word + bit, shape, count)

    offsets_by_call: dict[tuple[Call, ...], int] = {}

    def operation(route: Routes, item: NodeItem) -> Step:
        op = spec.calls[item.node_id]
        assert op is not None
        if isinstance(op, Copy):
            copy = CopyRun(
                program.arg(route, bound.resolve(op.source)), program.arg(route, op.target),
                op.count, op.source_stride, op.target_stride,
            )
            return Step("copy", program.copies.setdefault(copy, len(program.copies)))
        if isinstance(op, Fused):
            calls = tuple(
                member(route, m.instance, method, len(op.methods))
                for m, method in zip(op.methods, bound.fused[item.node_id], strict=True)
            )
        else:
            calls = (member(route, op.instance, bound.methods[item.node_id], 1),)
        if calls not in offsets_by_call:
            offsets_by_call[calls] = len(program.calls)
            program.calls.extend(calls)
        return Step("call", offsets_by_call[calls])

    if construction:
        # Propagation needs each temporary's initial value, even without an event.
        route = Routes((), {}, {})
        for action in construction_steps(spec):
            if isinstance(action, Construct):
                program.init.append(action)
            elif spec.calls[action] is not None and (
                action not in bound.methods or bound.methods[action].kind != "event"
            ):
                program.init.append(operation(route, NodeItem(action)))

    starts: dict[tuple[Step, ...], int] = {}
    offsets: dict[tuple[tuple[int, int], ...], int] = {}
    for index in clears:
        route = layout.entries[index]
        steps: list[Step] = []
        opened: list[int] = []
        for _, item in walk(route.chunks):
            if item is None:
                start = opened.pop()
                steps[start] = Step("guard", steps[start].index, len(steps))
            elif isinstance(item, NodeItem):
                steps.append(operation(route, item))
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
