"""Bind validated schedules to registry methods, typed locations and explicit copies."""

import math
import struct
import sys
from collections.abc import Mapping
from dataclasses import KW_ONLY, dataclass, field
from itertools import chain
from types import MappingProxyType
from typing import Literal

from tapeout.emit.storage import Access
from tapeout.ir.refs import Endpoint, ExternalRef, OutputRef
from tapeout.registry import MethodSpec, NodeSpec, RegistrySpec, TypeSpec
from tapeout.sort import EventHandler, EventId, ExecutionFrame, ExecutionPlan, NodeId, NodeItem


@dataclass(frozen=True)
class BufferRef:
    id: int


type _Root = Endpoint | BufferRef


@dataclass(frozen=True)
class Ref:
    """Select an element, then its fields. A bare buffer names the whole array."""

    base: _Root
    index: int | None = None
    fields: tuple[str, ...] = ()


@dataclass(frozen=True)
class Buffer:
    type: str
    size: int


@dataclass(frozen=True)
class Instance:
    definition: str
    reads: Mapping[str, Ref]


@dataclass(frozen=True)
class StructuralConstant:
    type: Literal["F32", "F64"]
    value: float


@dataclass(frozen=True)
class Method:
    instance: int
    name: str


@dataclass(frozen=True)
class Copy:
    source: Ref
    target: Ref
    _: KW_ONLY
    count: int = 1
    source_stride: int = 1
    target_stride: int = 1


@dataclass(frozen=True)
class Entry:
    plan: ExecutionPlan
    clears: tuple[str, ...]


@dataclass(frozen=True)
class BoardSpec:
    """Instances in construction order. Calls use schedule IDs; None is a synthetic call."""

    instances: Mapping[int, Instance | StructuralConstant]
    externals: Mapping[str, str | Buffer]
    buffers: Mapping[BufferRef, Buffer]
    calls: Mapping[NodeId, Method | Copy | None]
    events: Mapping[EventId, Endpoint]
    outputs: Mapping[str, Ref]
    entries: Mapping[str, Entry]
    propagation: ExecutionPlan
    in_place: Mapping[OutputRef, Ref] = field(default_factory=dict)
    output_events: Mapping[str, Endpoint] = field(default_factory=dict)
    init_copies: Mapping[int, tuple[NodeId, ...]] = field(default_factory=dict)
    dead_params: frozenset[int] = frozenset()
    unique_names: Mapping[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class BoundBoard:
    nodes: Mapping[int, NodeSpec]
    methods: Mapping[NodeId, MethodSpec]
    access: Mapping[NodeId, Access | None]
    candidates: Mapping[OutputRef, str]
    types: Mapping[_Root, str]
    _in_place: Mapping[OutputRef, Ref]
    _sizes: Mapping[_Root, int]
    _fields: Mapping[tuple[str, str], str]

    def resolve(self, ref: Ref) -> Ref:
        if not isinstance(ref.base, OutputRef) or ref.base not in self._in_place:
            return ref
        if ref.index is not None:
            raise ValueError(f"invalid element index for {ref}")
        dest = self._in_place[ref.base]
        return Ref(dest.base, dest.index, ref.fields) if ref.fields else dest

    def type_of(self, ref: Ref, *, scalar: bool = False) -> str:
        size = self._sizes.get(ref.base)
        if ref.index is not None:
            if size is None or type(ref.index) is not int or not 0 <= ref.index < size:
                raise ValueError(f"invalid element index for {ref}")
        elif size is not None and (scalar or ref.fields):
            raise ValueError(f"expected element index for {ref}")
        name = self.types.get(ref.base)
        if name is None:
            raise ValueError(f"unknown reference {ref}")
        for part in ref.fields:
            if (name, part) not in self._fields:
                raise ValueError(f"unknown field {name}.{part} in {ref}")
            name = self._fields[name, part]
        return name


def _check_schedule(spec: BoardSpec, board: BoundBoard) -> None:
    """Check only physical bindings. The sorter owns plan structure and ordering."""
    if not spec.entries:
        raise ValueError("missing default entry")
    if set(next(iter(spec.entries.values())).clears) != spec.externals.keys():
        raise ValueError("default entry must clear all externals")
    complete: dict[NodeId, EventId | None] = {}
    propagation = Entry(spec.propagation, tuple(spec.externals))
    for name, entry in chain((("propagation", propagation),), spec.entries.items()):
        clears = set(entry.clears)
        if len(clears) != len(entry.clears) or not clears <= spec.externals.keys():
            raise ValueError(f"invalid external clears for entry {name!r}: {entry.clears}")
        written: set[EventId] = set()
        pending = list(reversed(entry.plan.root))
        while pending:
            item = pending.pop()
            if isinstance(item, ExecutionFrame):
                event = item.event_id
                trigger = spec.events.get(event)
                if trigger is None:
                    raise ValueError(f"{name} missing event binding {event}")
                if isinstance(trigger, ExternalRef) != (event in entry.plan.external_events):
                    raise ValueError(f"{name} external event mismatch for {event}")
                if isinstance(trigger, ExternalRef) and trigger.name not in clears:
                    raise ValueError(f"{name} must clear external event {event}: {trigger}")
                if isinstance(trigger, OutputRef):
                    producer = board.access[entry.plan.events[event]]
                    if producer is not None and event not in producer.triggers:
                        raise ValueError(f"{name} producer of event {event} does not write flag")
                    if event not in written:
                        raise ValueError(f"{name} missing writer before event {event}: {trigger}")
                pending.extend(reversed(item.items))
            elif isinstance(item, NodeItem):
                key = item.node_id
                if key not in spec.calls:
                    raise ValueError(f"{name} missing call binding {key}")
                if (action := board.access[key]) is not None:
                    written.update(action.triggers)
                role = entry.plan.node_types[key]
                handler = role.event if isinstance(role, EventHandler) else None
                if entry is propagation:
                    complete[key] = handler
                    method = board.methods.get(key)
                    is_handler = method is not None and method.kind == "event"
                    if action is not None and is_handler != (handler is not None):
                        raise ValueError(f"call {key} has wrong handler role")
                elif key not in complete:
                    raise ValueError(f"{name} call {key} absent from propagation")
                elif handler != complete[key]:
                    raise ValueError(f"{name} call {key} changed handler role")
    for key, call in spec.calls.items():
        if key in complete or call is None:
            continue
        if isinstance(call, Copy) or board.methods[key].kind == "compute":
            raise ValueError(f"propagation missing call {key}: {call}")


def _cell(ref: Ref, offset: int = 0) -> Ref:
    """A field read depends on the writer of the entire element."""
    if not ref.fields and not offset:
        return ref
    return Ref(ref.base, None if ref.index is None else ref.index + offset)


def _claim_storage(
    spec: BoardSpec, board: BoundBoard, types: Mapping[str, TypeSpec],
) -> dict[Ref, bool | None]:
    ready: dict[Ref, bool | None] = {
        Ref(root): None for root in board.types
        if isinstance(root, OutputRef) and root not in spec.in_place
    }

    def claim(dest: Ref, expected: str, count: int = 1, stride: int = 1) -> None:
        if not isinstance(dest.base, BufferRef) or dest.index is None or dest.fields:
            raise ValueError(f"expected a whole owned buffer element: {dest}")
        if board.type_of(dest) != expected:
            raise ValueError(f"type mismatch: expected {expected} at {dest}")
        if dest.index + (count - 1) * stride >= board._sizes[dest.base]:
            raise ValueError(f"copy out of bounds at {dest}")
        for j in range(count):
            cell = _cell(dest, j * stride)
            if cell in ready:
                raise ValueError(f"overlapping writes to {cell}")
            ready[cell] = None

    for output, dest in spec.in_place.items():
        if output not in board.types or output.node_id not in board.nodes:
            raise ValueError(f"expected registered method output for {output}")
        claim(dest, board.types[output])
    for call in spec.calls.values():
        if not isinstance(call, Copy):
            continue
        for n in (call.count, call.source_stride, call.target_stride):
            if type(n) is not int or not 0 < n <= sys.maxsize:
                raise ValueError(f"copy count and strides must be positive integers: {call}")
        src, dst = call.source, call.target
        name = board.type_of(src, scalar=True)
        if not types[name].copy_assignable:
            raise ValueError(f"{name} is not copy assignable: {dst}")
        if board.resolve(src).base == dst.base:
            raise ValueError(f"copy requires distinct storage roots: {call}")
        if call.count > 1:
            if src.index is None:
                raise ValueError(f"strided copy requires explicit element indices: {call}")
            if src.index + (call.count - 1) * call.source_stride >= board._sizes[src.base]:
                raise ValueError(f"copy out of bounds at {src}")
        claim(dst, name, call.count, call.target_stride)
    return ready


def _check_construction(spec: BoardSpec, board: BoundBoard, types: Mapping[str, TypeSpec]) -> None:
    # None: declared but not constructed. False: constructed without an init writer.
    # Unclaimed elements and externals already hold the type's invalid value.
    ready = _claim_storage(spec, board, types)

    def initialized(source: Ref, context: str) -> bool:
        state = ready.get(source, True)
        if state is None:
            raise ValueError(f"{context} reads {source} before construction")
        return state

    for boundary in spec.init_copies:
        if type(boundary) is not int or not 0 <= boundary <= len(spec.instances):
            raise ValueError(f"invalid init copy boundary {boundary}")
    copied: set[NodeId] = set()
    for position, i in enumerate(chain(spec.instances, (None,))):
        for key in spec.init_copies.get(position, ()):
            copy = spec.calls.get(key)
            if not isinstance(copy, Copy) or key in copied:
                raise ValueError(f"invalid or duplicate init copy {key}")
            copied.add(key)
            source = board.resolve(copy.source)
            for j in range(copy.count):
                src = _cell(source, j * copy.source_stride)
                dst = _cell(copy.target, j * copy.target_stride)
                ready[dst] = initialized(src, f"init copy {key}")
        if i is None:
            break
        instance = spec.instances[i]
        if isinstance(instance, StructuralConstant):
            ready[Ref(OutputRef(i, "output"))] = True
            continue
        inputs: set[str] = set()
        writes: dict[Ref, bool] = {}
        for method in board.nodes[i].methods:
            for port in method.ports:
                if port.access == "write":
                    dest = board.resolve(Ref(OutputRef(i, port.name)))
                    writes[dest] = method.kind == "init" or writes.get(dest, False)
                elif port.kind != "param":
                    inputs.add(port.name)
                    if port.name not in instance.reads:
                        raise ValueError(f"missing input {i}:{port.name}")
                    ref = instance.reads[port.name]
                    if board.type_of(ref, scalar=True) != port.type:
                        raise ValueError(f"input {i}:{port.name} expects {port.type}, got {ref}")
                    if method.kind == "init":
                        context = f"init of instance {i}"
                        if not initialized(_cell(board.resolve(ref)), context):
                            raise ValueError(f"{context}: {ref} without an initializing writer")
        if extra := instance.reads.keys() - inputs:
            raise ValueError(f"unknown inputs on {i}: {sorted(extra)}")
        ready.update(writes)


def _check_constant(i: int, constant: StructuralConstant, types: Mapping[str, TypeSpec]) -> None:
    registered = types.get(constant.type)
    expected = {"F32": "float", "F64": "double"}.get(constant.type)
    if registered is None or registered.cpp_type != expected:
        raise ValueError(f"invalid structural constant type {constant.type!r} at instance {i}")
    if not isinstance(constant.value, float) or not math.isfinite(constant.value):
        raise ValueError(f"structural constant at instance {i} must be a finite float")
    if constant.type == "F32":
        try:
            struct.pack(">f", constant.value)
        except OverflowError as exc:
            raise ValueError(f"structural constant at instance {i} overflows F32") from exc


def _bind_calls(
    spec: BoardSpec, board: BoundBoard, events: Mapping[Endpoint, EventId],
    methods: dict[NodeId, MethodSpec], access: dict[NodeId, Access | None],
) -> None:
    runtime = {
        Method(i, m.name): m for i, node in board.nodes.items()
        for m in node.methods if m.kind in ("compute", "event")
    }
    for key, call in spec.calls.items():
        if call is None:
            access[key] = None
            continue
        if isinstance(call, Copy):
            source = board.resolve(call.source).base
            access[key] = Access((source,) if isinstance(source, OutputRef) else ())
            continue
        method = runtime.pop(call, None)
        if method is None:
            raise ValueError(f"call {key} has unknown or duplicate runtime method {call}")
        methods[key] = method
        instance = spec.instances[call.instance]
        assert isinstance(instance, Instance)
        reads: list[OutputRef] = []
        writes: list[OutputRef] = []
        for port in methods[key].ports:
            if port.access == "write":
                output = OutputRef(call.instance, port.name)
                if output not in spec.in_place:
                    writes.append(output)
            else:
                source = board.resolve(instance.reads[port.name]).base
                if isinstance(source, OutputRef):
                    reads.append(source)
        fired = tuple(events[w] for w in writes if w in events)
        access[key] = Access(tuple(reads), tuple(writes), fired)
    for ref, remaining in runtime.items():
        if remaining.kind == "compute":
            raise ValueError(f"missing compute binding for {ref}")


def check_board(registry: RegistrySpec, spec: BoardSpec) -> BoundBoard:
    """Bind typed graph IDs and plans already validated by the sorter."""
    for i in spec.dead_params:
        if i in spec.instances:
            raise ValueError(f"invalid eliminated parameter owner {i}")
    for name, i in spec.unique_names.items():
        if i not in spec.instances and i not in spec.dead_params:
            raise ValueError(f"unknown node {i} for unique name {name!r}")

    types = registry.type_map()
    names: dict[_Root, str] = {}
    sizes: dict[_Root, int] = {}
    triggers: set[Endpoint] = set()
    externals = ((ExternalRef(name), value) for name, value in spec.externals.items())
    for root, value in chain[tuple[_Root, str | Buffer]](externals, spec.buffers.items()):
        if isinstance(root, ExternalRef):
            triggers.add(root)
        if isinstance(value, Buffer):
            if type(value.size) is not int or not 0 < value.size <= sys.maxsize:
                raise ValueError(f"invalid buffer size for {root}")
            sizes[root] = value.size
            value = value.type
        if value not in types:
            raise ValueError(f"unknown type {value!r} for {root}")
        names[root] = value

    definitions = {node.name: node for node in registry.nodes}
    nodes: dict[int, NodeSpec] = {}
    methods: dict[NodeId, MethodSpec] = {}
    access: dict[NodeId, Access | None] = {}
    candidates: dict[OutputRef, str] = {}
    events = {trigger: event for event, trigger in spec.events.items()}
    if len(events) != len(spec.events):
        raise ValueError("multiple events share a trigger")
    for i, instance in spec.instances.items():
        if isinstance(instance, StructuralConstant):
            _check_constant(i, instance, types)
            names[OutputRef(i, "output")] = instance.type
            continue
        if instance.definition not in definitions:
            raise ValueError(f"unknown node definition {instance.definition!r} at instance {i}")
        nodes[i] = definitions[instance.definition]
        for method in nodes[i].methods:
            if method.kind == "cleanup":
                raise ValueError(f"native boards do not support cleanup methods on {nodes[i].name}")
            for port in method.ports:
                if port.is_aggregate or port.is_tensor:
                    raise ValueError(f"unsupported native port {port.name!r}: {port.kind}")
                if port.access != "write":
                    continue
                output = OutputRef(i, port.name)
                names[output] = port.type
                if port.kind == "event":
                    if output in spec.in_place:
                        raise ValueError(f"cannot place event output {output} in a buffer")
                    triggers.add(output)
                if port.ephemeral and output not in spec.in_place:
                    candidates[output] = port.type
    for trigger in events:
        if trigger not in triggers:
            raise ValueError(f"invalid trigger {trigger}")
    for name, trigger in spec.output_events.items():
        if name not in spec.outputs or trigger not in triggers:
            raise ValueError(f"invalid output event {name!r}: {trigger}")

    board = BoundBoard(
        MappingProxyType(nodes), MappingProxyType(methods), MappingProxyType(access),
        MappingProxyType(candidates), MappingProxyType(names),
        MappingProxyType(dict(spec.in_place)), MappingProxyType(sizes),
        MappingProxyType({(t.name, f.name): f.type for t in registry.types for f in t.fields}),
    )
    for exported in spec.outputs.values():
        board.type_of(exported)
        if isinstance(exported.base, OutputRef):
            candidates.pop(exported.base, None)
    _check_construction(spec, board, types)
    _bind_calls(spec, board, events, methods, access)
    _check_schedule(spec, board)
    return board
