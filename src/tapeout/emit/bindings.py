"""Bind sorted schedules to registry methods, typed locations and explicit copies."""

from __future__ import annotations

import math
import struct
import sys
from collections.abc import Iterator, Mapping
from dataclasses import KW_ONLY, dataclass, field, replace
from itertools import chain
from types import MappingProxyType
from typing import Literal

from tapeout.codegen.registry import MethodSpec, NodeSpec, RegistrySpec, TypeSpec
from tapeout.emit.storage import Access
from tapeout.ir.refs import ExternalRef, OutputRef
from tapeout.sort.types import (
    CutContinuation,
    EventHandler,
    EventId,
    ExecutionFrame,
    ExecutionItem,
    ExecutionPlan,
    NodeId,
    NodeItem,
)


@dataclass(frozen=True)
class BufferRef:
    id: int


@dataclass(frozen=True)
class ViewRef:
    id: int


type _Trigger = OutputRef | ExternalRef
type _Alias = OutputRef | ViewRef
type _Root = _Trigger | BufferRef | ViewRef


@dataclass(frozen=True)
class Ref:
    """Select a flattened element, then its fields. A bare buffer names the whole array."""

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
    """Compile-time value with one immutable port named `output` and no calls."""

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
    """Stable graph IDs in construction order. Call IDs belong to the sorted plans.

    None binds a synthetic call. The first runtime entry clears every external;
    propagation is the separate complete plan, including work unreachable at runtime.
    """

    instances: Mapping[int, Instance | StructuralConstant]
    externals: Mapping[str, str | Buffer]
    buffers: Mapping[BufferRef, Buffer]
    calls: Mapping[NodeId, Method | Copy | None]
    events: Mapping[EventId, _Trigger]
    outputs: Mapping[str, Ref]
    entries: Mapping[str, Entry]
    propagation: ExecutionPlan
    aliases: Mapping[_Alias, Ref] = field(default_factory=dict)
    output_events: Mapping[str, _Trigger] = field(default_factory=dict)
    # Run after this many instances (including structural constants), in tuple order.
    init_copies: Mapping[int, tuple[NodeId, ...]] = field(default_factory=dict)
    dead_params: frozenset[int] = frozenset()
    unique_names: Mapping[str, int] = field(default_factory=dict)


def _project(base: Ref, ref: Ref) -> Ref:
    if ref.index is None and not ref.fields:
        return base
    if ref.index is not None and (base.index is not None or base.fields):
        raise ValueError(f"cannot index projected value {base}")
    return Ref(base.base, base.index if ref.index is None else ref.index, base.fields + ref.fields)


def _check_root(root: _Root) -> None:
    if isinstance(root, OutputRef):
        i = root.node_id
    elif isinstance(root, (BufferRef, ViewRef)):
        i = root.id
    else:
        return
    if not _valid_id(i):
        raise ValueError(f"invalid ID in {root}")


def _flatten(aliases: Mapping[_Alias, Ref]) -> dict[_Alias, Ref]:
    resolved: dict[_Alias, Ref] = {}
    for root in aliases:
        if not isinstance(root, (OutputRef, ViewRef)):
            raise ValueError(f"invalid alias root {root}")
        _check_root(root)
        _check_root(aliases[root].base)
        path: dict[_Alias, Ref] = {}
        key: _Root = root
        while isinstance(key, (OutputRef, ViewRef)) and key in aliases and key not in resolved:
            if key in path:
                raise ValueError(f"alias cycle at {key}")
            path[key] = aliases[key]
            key = aliases[key].base
        for name, ref in reversed(path.items()):
            if isinstance(ref.base, (OutputRef, ViewRef)) and ref.base in resolved:
                ref = _project(resolved[ref.base], ref)
            resolved[name] = ref
    return resolved


@dataclass(frozen=True)
class _Locations:
    aliases: Mapping[_Alias, Ref]
    fields: Mapping[str, Mapping[str, str]]
    types: dict[_Root, str] = field(default_factory=dict)
    sizes: dict[_Root, int] = field(default_factory=dict)

    def add(self, root: _Root, value: str | Buffer) -> None:
        if isinstance(value, Buffer):
            if type(value.size) is not int or not 0 < value.size <= sys.maxsize:
                raise ValueError(f"buffer size must be a positive integer for {root}")
            self.sizes[root] = value.size
            value = value.type
        if value not in self.fields:
            raise ValueError(f"unknown type {value!r} for {root}")
        self.types[root] = value

    def resolve(self, ref: Ref) -> Ref:
        _check_root(ref.base)
        if isinstance(ref.base, (OutputRef, ViewRef)) and ref.base in self.aliases:
            return _project(self.aliases[ref.base], ref)
        return ref

    def location(self, ref: Ref, *, scalar: bool = False) -> tuple[Ref, str]:
        location = self.resolve(ref)
        name = self.types.get(location.base)
        if name is None:
            raise ValueError(f"unknown reference {ref}")
        size = self.sizes.get(location.base)
        if location.index is not None:
            if size is None or type(location.index) is not int or not 0 <= location.index < size:
                raise ValueError(f"invalid element index for {location}")
        elif size is not None and (scalar or location.fields):
            raise ValueError(f"expected element index for {location}")
        for part in location.fields:
            fields = self.fields[name]
            if part not in fields:
                raise ValueError(f"unknown field {name}.{part} in {ref}")
            name = fields[part]
        return location, name

    def check_copy(self, copy: Copy, types: Mapping[str, TypeSpec]) -> Copy:
        for n in (copy.count, copy.source_stride, copy.target_stride):
            if type(n) is not int or not 0 < n <= sys.maxsize:
                raise ValueError(f"copy count and strides must be positive integers: {copy}")
        if copy.count > 1 and (copy.source.index is None or copy.target.index is None):
            raise ValueError(f"strided copy requires explicit element indices: {copy}")
        src, source_type = self.location(copy.source, scalar=True)
        dst, target_type = self.location(copy.target, scalar=True)
        if not isinstance(dst.base, BufferRef) or dst.index is None:
            raise ValueError(f"copy target must be an owned buffer element: {dst}")
        if src.base == dst.base:
            raise ValueError(f"copy requires distinct storage roots: {copy}")
        if source_type != target_type:
            raise ValueError(f"copy type mismatch: {source_type} to {target_type}")
        if not types[target_type].copy_assignable:
            raise ValueError(f"copy target type {target_type} is not copy assignable: {dst}")
        if copy.count > 1:
            for ref, stride in ((src, copy.source_stride), (dst, copy.target_stride)):
                assert ref.index is not None
                if ref.index + (copy.count - 1) * stride >= self.sizes[ref.base]:
                    raise ValueError(f"copy out of bounds at {ref}")
        if src is copy.source and dst is copy.target:
            return copy
        return replace(copy, source=src, target=dst)


@dataclass(frozen=True)
class BoundBoard:
    nodes: Mapping[int, NodeSpec]
    methods: Mapping[NodeId, MethodSpec]
    access: Mapping[NodeId, Access | None]
    candidates: Mapping[OutputRef, str]
    types: Mapping[_Root, str]
    _locations: _Locations

    def resolve(self, ref: Ref) -> Ref:
        """Return the physical backing location, including any view projections."""
        return self._locations.resolve(ref)

    def type_of(self, ref: Ref) -> str:
        return self._locations.location(ref)[1]


def _check_plan_ids(plan: ExecutionPlan, context: str) -> None:
    """Verify node/event IDs referenced by `plan` are valid and external/internal disjoint."""
    roles = plan.node_types.values()
    handlers = (r.event for r in roles if isinstance(r, EventHandler))
    triggers = (e for r in roles for e in r.triggered_events)
    for i in chain(
        plan.node_types, plan.events, plan.events.values(), plan.external_events, handlers, triggers
    ):
        if not _valid_id(i):
            raise ValueError(f"{context} invalid ID {i!r}")
    if not plan.external_events.isdisjoint(plan.events):
        raise ValueError(f"{context} events are both external and internal")


def _check_plan_call(
    key: NodeId,
    frame: EventId | None,
    spec: BoardSpec,
    board: BoundBoard,
    plan: ExecutionPlan,
    context: str,
    scheduled: set[NodeId],
    invoked: set[Method],
    written: set[EventId],
    tested: set[EventId],
    complete: set[NodeId] | None,
) -> None:
    """Validate one scheduled NodeItem's binding, handler role, write order, and uniqueness."""
    if not _valid_id(key):
        raise ValueError(f"{context} invalid call ID {key!r}")
    if key in scheduled:
        raise ValueError(f"{context} duplicate scheduled call {key}")
    scheduled.add(key)
    if key not in spec.calls:
        raise ValueError(f"{context} missing call binding {key}")
    role = plan.node_types.get(key)
    if role is None:
        raise ValueError(f"{context} missing role for call {key}")
    if isinstance(role, EventHandler) and role.event != frame:
        raise ValueError(f"{context} call {key} outside handler event {role.event}")
    if complete is not None:
        if key not in complete:
            raise ValueError(f"{context} call {key} absent from propagation")
        if _handled(role) != _handled(spec.propagation.node_types[key]):
            raise ValueError(f"{context} call {key} changed handler role")
    call = spec.calls[key]
    if call is None:
        return
    handler = isinstance(call, Method) and board.methods[key].kind == "event"
    if isinstance(role, EventHandler) != handler:
        raise ValueError(f"{context} call {key} has wrong handler role")
    access = board.access[key]
    assert access is not None
    if not tested.isdisjoint(access.triggers):
        raise ValueError(f"{context} call {key} writes after first event frame")
    written.update(access.triggers)
    if isinstance(call, Method):
        if call in invoked:
            raise ValueError(f"{context} call {key} duplicates method {call}")
        invoked.add(call)


def _check_plan_frame(
    event: EventId,
    frame: EventId | None,
    spec: BoardSpec,
    board: BoundBoard,
    plan: ExecutionPlan,
    context: str,
    clears: set[str],
    active: set[EventId],
    scheduled: set[NodeId],
    written: set[EventId],
    tested: set[EventId],
) -> None:
    """Validate an ExecutionFrame opening: nesting, external clearing, or producer precedence."""
    if not _valid_id(event):
        raise ValueError(f"{context} invalid event ID {event!r}")
    if event in active:
        raise ValueError(f"{context} event {event} nested in its own frame")
    trigger = spec.events.get(event)
    if trigger is None:
        raise ValueError(f"{context} missing event binding {event}")
    if event in plan.external_events:
        if frame is not None:
            raise ValueError(f"{context} external event {event} nested in {frame}")
        if not isinstance(trigger, ExternalRef) or trigger.name not in clears:
            raise ValueError(f"{context} must clear external event {event}: {trigger}")
    else:
        producer = plan.events.get(event)
        if producer is None:
            raise ValueError(f"{context} missing producer for event {event}")
        if producer not in spec.calls:
            raise ValueError(f"{context} missing producer call binding {producer}")
        if event not in written:
            raise ValueError(f"{context} missing writer before event {event}: {trigger}")
        if producer not in scheduled:
            raise ValueError(f"{context} missing producer call {producer} before {event}")
        writer = board.access[producer]
        if writer is not None and event not in writer.triggers:
            raise ValueError(f"{context} producer {producer} does not write {trigger}")
        tested.add(event)


def _check_plan(
    spec: BoardSpec,
    board: BoundBoard,
    plan: ExecutionPlan,
    context: str,
    clears: set[str],
    complete: set[NodeId] | None = None,
) -> set[NodeId]:
    # An ordering join may be the nominal producer. Every actual writer must run
    # before the first test of the physical flag, even in a different frame.
    _check_plan_ids(plan, context)
    scheduled: set[NodeId] = set()
    invoked: set[Method] = set()
    written: set[EventId] = set()
    tested: set[EventId] = set()
    active: set[EventId] = set()
    stack: list[tuple[EventId | None, Iterator[ExecutionItem]]] = [(None, iter(plan.root))]
    while stack:
        frame, items = stack[-1]
        item = next(items, None)
        if item is None:
            stack.pop()
            if frame is not None:
                active.remove(frame)
        elif isinstance(item, NodeItem):
            _check_plan_call(
                item.node_id, frame, spec, board, plan, context,
                scheduled, invoked, written, tested, complete,
            )
        elif isinstance(item, ExecutionFrame):
            _check_plan_frame(
                item.event_id, frame, spec, board, plan, context,
                clears, active, scheduled, written, tested,
            )
            active.add(item.event_id)
            stack.append((item.event_id, iter(item.items)))
        elif not isinstance(item, CutContinuation):
            raise ValueError(f"{context} unknown plan item {item!r}")
    return scheduled


def _handled(role: object) -> EventId | None:
    return role.event if isinstance(role, EventHandler) else None


# Copies at a boundary have negative offsets and precede the instance at offset zero.
type _Order = tuple[int, int]
type _Writer = OutputRef | NodeId


def _overlap(a: tuple[str, ...], b: tuple[str, ...]) -> bool:
    common = min(len(a), len(b))
    return a[:common] == b[:common]


@dataclass
class _Construction:
    positions: Mapping[int, int]
    initialized: set[OutputRef] = field(default_factory=set)
    copies: dict[NodeId, Copy] = field(default_factory=dict)
    order: dict[NodeId, _Order] = field(default_factory=dict)
    owners: dict[tuple[BufferRef, int], list[tuple[tuple[str, ...], _Writer]]] = field(
        default_factory=dict
    )

    def claim(self, ref: Ref, writer: _Writer, count: int = 1, stride: int = 1) -> None:
        assert isinstance(ref.base, BufferRef) and ref.index is not None
        for index in range(ref.index, ref.index + count * stride, stride):
            fields = self.owners.setdefault((ref.base, index), [])
            if any(_overlap(path, ref.fields) for path, _ in fields):
                raise ValueError(f"overlapping writes to {ref.base} element {index}: {ref.fields}")
            fields.append((ref.fields, writer))

    def check_source(self, ref: Ref, order: _Order, context: str, *, required: bool) -> None:
        # Early assignments may sample invalid pre-compute values. If an initializer
        # relies on one, trace its exact fields and strided element back to the source.
        pending = [ref]
        while pending:
            source = pending.pop()
            root = source.base
            if isinstance(root, OutputRef):
                self.check_output(root, order, context, required)
            elif isinstance(root, BufferRef):
                assert source.index is not None
                for path, writer in self.owners.get((root, source.index), ()):
                    if not _overlap(path, source.fields):
                        continue
                    if isinstance(writer, OutputRef):
                        self.check_output(writer, order, context, required)
                        continue
                    position = self.order.get(writer)
                    if position is None:
                        raise ValueError(f"{context} reads {source} without init copy {writer}")
                    if position >= order:
                        raise ValueError(
                            f"{context} reads {source} before construction by copy at boundary "
                            f"{position[0]} (call {writer})"
                        )
                    if required:
                        copy = self.copies[writer]
                        assert copy.target.index is not None
                        i = (source.index - copy.target.index) // copy.target_stride
                        selected = _element(copy, i)
                        suffix = source.fields[len(path):]
                        if suffix:
                            selected = replace(selected, fields=selected.fields + suffix)
                        pending.append(selected)

    def check_output(self, root: OutputRef, order: _Order, context: str, required: bool) -> None:
        if self.positions[root.node_id] >= order[0]:
            raise ValueError(
                f"{context} reads {root} before construction of instance {root.node_id}"
            )
        if required and root not in self.initialized:
            raise ValueError(f"{context} reads {root} without an initializing writer")


def _element(copy: Copy, i: int) -> Ref:
    if i == 0:
        return copy.source
    assert copy.source.index is not None
    return replace(copy.source, index=copy.source.index + i * copy.source_stride)


def _check_reads(
    locations: _Locations, spec: BoardSpec, nodes: Mapping[int, NodeSpec], init: _Construction
) -> None:
    for i, node in nodes.items():
        instance = spec.instances[i]
        assert isinstance(instance, Instance)
        reads = instance.reads
        inputs: set[str] = set()
        for method in node.methods:
            for port in method.ports:
                if port.access != "read" or port.kind == "param":
                    continue
                inputs.add(port.name)
                if port.name not in reads:
                    raise ValueError(f"missing input {i}:{node.name}.{port.name}")
                ref, actual = locations.location(reads[port.name], scalar=True)
                if actual != port.type:
                    raise ValueError(
                        f"input {i}:{node.name}.{port.name} expects {port.type}, got {actual}"
                    )
                if method.kind == "init":
                    init.check_source(
                        ref, (init.positions[i], 0), f"init of instance {i}", required=True
                    )
        if extra := reads.keys() - inputs:
            raise ValueError(f"unknown inputs on {i}:{node.name}: {sorted(extra)}")


def _bind_storage(
    spec: BoardSpec, locations: _Locations, init: _Construction, types: Mapping[str, TypeSpec],
    triggers: set[_Trigger],
) -> None:
    for key, ref in locations.aliases.items():
        actual = locations.location(ref)[1]
        if isinstance(key, OutputRef):
            if key in triggers:
                raise ValueError(f"cannot alias event output {key}")
            if key not in locations.types or isinstance(
                spec.instances[key.node_id], StructuralConstant
            ):
                raise ValueError(f"expected registered method output for alias {key}")
            expected = locations.types[key]
            if not isinstance(ref.base, BufferRef) or ref.index is None or actual != expected:
                raise ValueError(f"output {key} requires an owned {expected} buffer element")
            init.claim(ref, key)
        else:
            locations.types[key] = actual

    for boundary, copies in spec.init_copies.items():
        if type(boundary) is not int or not 0 <= boundary <= len(spec.instances):
            raise ValueError(f"invalid init copy boundary {boundary}")
        for offset, call_id in enumerate(copies, -len(copies)):
            if not _valid_id(call_id) or not isinstance(spec.calls.get(call_id), Copy):
                raise ValueError(f"init copy {call_id} does not name a copy")
            if call_id in init.order:
                raise ValueError(f"duplicate init copy {call_id}")
            init.order[call_id] = boundary, offset

    for call_id, call in spec.calls.items():
        if isinstance(call, Copy):
            copy = init.copies[call_id] = locations.check_copy(call, types)
            init.claim(copy.target, call_id, copy.count, copy.target_stride)
    for call_id, position in init.order.items():
        copy = init.copies[call_id]
        if isinstance(copy.source.base, ExternalRef):
            continue
        for i in range(copy.count):
            init.check_source(_element(copy, i), position, f"init copy {call_id}", required=False)


def _bind_calls(
    spec: BoardSpec, runtime: Mapping[Method, MethodSpec], locations: _Locations,
    copies: Mapping[NodeId, Copy], events: Mapping[_Trigger, EventId],
) -> tuple[dict[NodeId, MethodSpec], dict[NodeId, Access | None]]:
    methods: dict[NodeId, MethodSpec] = {}
    access: dict[NodeId, Access | None] = {}
    for key, call in spec.calls.items():
        if call is None:
            access[key] = None
        elif isinstance(call, Copy):
            source = copies[key].source.base
            access[key] = Access((source,) if isinstance(source, OutputRef) else ())
        else:
            if not _valid_id(call.instance):
                raise ValueError(f"invalid graph node ID in runtime method {call}")
            if call not in runtime:
                raise ValueError(f"unknown runtime method for call {key}: {call}")
            method = methods[key] = runtime[call]
            instance = spec.instances[call.instance]
            assert isinstance(instance, Instance)
            reads: list[OutputRef] = []
            writes: list[OutputRef] = []
            triggers: list[EventId] = []
            for port in method.ports:
                if port.access == "write":
                    root = OutputRef(call.instance, port.name)
                    if root not in spec.aliases:
                        writes.append(root)
                    if port.kind == "event" and root in events:
                        triggers.append(events[root])
                elif port.kind != "param":
                    source = locations.resolve(instance.reads[port.name]).base
                    if isinstance(source, OutputRef):
                        reads.append(source)
            access[key] = Access(tuple(reads), tuple(writes), tuple(triggers))
    return methods, access


def _check_schedules(
    spec: BoardSpec, board: BoundBoard, runtime: Mapping[Method, MethodSpec]
) -> None:
    complete = _check_plan(spec, board, spec.propagation, "propagation", set(spec.externals))
    computes = {call for call, method in runtime.items() if method.kind == "compute"}
    for key, call in spec.calls.items():
        if isinstance(call, Copy) and key not in complete:
            raise ValueError(f"propagation missing copy {key}")
        if isinstance(call, Method) and board.methods[key].kind == "compute":
            if key not in complete:
                raise ValueError(f"propagation missing compute call {key}: {call}")
            computes.discard(call)
    if computes:
        missing = next(call for call in runtime if call in computes)
        raise ValueError(f"missing compute binding for {missing}")
    for name, entry in spec.entries.items():
        clears = set(entry.clears)
        if len(clears) != len(entry.clears) or not clears <= spec.externals.keys():
            raise ValueError(f"invalid external clears for entry {name!r}: {entry.clears}")
        _check_plan(spec, board, entry.plan, f"entry {name!r}", clears, complete)


def _check_constant(i: int, constant: StructuralConstant, types: Mapping[str, TypeSpec]) -> None:
    value = constant.value
    registered = types.get(constant.type)
    if constant.type not in ("F32", "F64") or registered is None or registered.cpp_type != (
        "float" if constant.type == "F32" else "double"
    ):
        raise ValueError(f"invalid structural constant type {constant.type!r} at instance {i}")
    if not isinstance(value, float) or not math.isfinite(value):
        raise ValueError(
            f"structural constant at instance {i} must be a finite float, got {value!r}"
        )
    if constant.type == "F32":
        try:
            struct.pack(">f", value)
        except OverflowError as exc:
            raise ValueError(f"structural constant at instance {i} overflows F32") from exc


def _valid_id(i: int) -> bool:
    return type(i) is int and 0 <= i < 2**64


def _check_board_header(spec: BoardSpec) -> None:
    """Validate default entry clearing, dead-param owners, unique names, and ID ranges."""
    if not spec.entries:
        raise ValueError("missing default entry")
    if set(next(iter(spec.entries.values())).clears) != spec.externals.keys():
        raise ValueError("default entry must clear all externals")
    for i in spec.dead_params:
        if not _valid_id(i) or i in spec.instances:
            raise ValueError(f"invalid eliminated parameter owner {i}")
    for name, i in spec.unique_names.items():
        if not _valid_id(i) or (i not in spec.instances and i not in spec.dead_params):
            raise ValueError(f"unknown node {i} for unique name {name!r}")
    for i in chain(spec.calls, spec.events):
        if not _valid_id(i):
            raise ValueError(f"invalid call or event ID {i!r}")


def _register_instances(
    spec: BoardSpec,
    registry: RegistrySpec,
    types: Mapping[str, TypeSpec],
    locations: _Locations,
    init: _Construction,
    triggers: set[_Trigger],
) -> tuple[dict[int, NodeSpec], dict[Method, MethodSpec], dict[OutputRef, str]]:
    """Register node instances and structural constants, collecting write ports and candidates."""
    definitions = {node.name: node for node in registry.nodes}
    nodes: dict[int, NodeSpec] = {}
    runtime: dict[Method, MethodSpec] = {}
    candidates: dict[OutputRef, str] = {}
    for i, instance in spec.instances.items():
        if not _valid_id(i):
            raise ValueError(f"invalid graph node ID {i}")
        if isinstance(instance, StructuralConstant):
            _check_constant(i, instance, types)
            output = OutputRef(i, "output")
            locations.add(output, instance.type)
            init.initialized.add(output)
            continue
        if instance.definition not in definitions:
            raise ValueError(f"unknown node definition {instance.definition!r} at instance {i}")
        node = nodes[i] = definitions[instance.definition]
        for method in node.methods:
            if method.kind != "init":
                runtime[Method(i, method.name)] = method
            for port in method.ports:
                if port.access == "write":
                    output = OutputRef(i, port.name)
                    locations.add(output, port.type)
                    if method.kind == "init":
                        init.initialized.add(output)
                    if port.kind == "event":
                        triggers.add(output)
                    if port.ephemeral and output not in spec.aliases:
                        candidates[output] = port.type
    return nodes, runtime, candidates


def _bind_output_and_event_triggers(
    spec: BoardSpec,
    locations: _Locations,
    triggers: set[_Trigger],
    candidates: dict[OutputRef, str],
) -> dict[_Trigger, EventId]:
    """Pin exported outputs off-ephemeral and map each physical trigger to a unique EventId."""
    for ref in spec.outputs.values():
        base = locations.location(ref)[0].base
        if isinstance(base, OutputRef):
            candidates.pop(base, None)
    for name, trigger in spec.output_events.items():
        _check_root(trigger)
        if name not in spec.outputs or trigger not in triggers:
            raise ValueError(f"invalid output event {name!r}: {trigger}")
    events: dict[_Trigger, EventId] = {}
    for event, trigger in spec.events.items():
        _check_root(trigger)
        if trigger not in triggers:
            raise ValueError(f"invalid trigger for event {event}: {trigger}")
        if (other := events.setdefault(trigger, event)) != event:
            raise ValueError(f"events {other} and {event} share trigger {trigger}")
    return events


def check_board(registry: RegistrySpec, spec: BoardSpec) -> BoundBoard:
    """Check bindings and construction without sorting or inferring reachability."""
    # 1. Validate top-level entry clearing, unique names, and ID ranges.
    _check_board_header(spec)

    # 2. Register externals, owned buffers, and node instances into the location table.
    types = registry.type_map()
    fields = {t.name: {f.name: f.type for f in t.fields} for t in registry.types}
    locations = _Locations(MappingProxyType(_flatten(spec.aliases)), fields)
    triggers: set[_Trigger] = set()
    for name, external in spec.externals.items():
        locations.add(ExternalRef(name), external)
        triggers.add(ExternalRef(name))
    for key, buffer in spec.buffers.items():
        if not isinstance(key, BufferRef):
            raise ValueError(f"expected BufferRef for owned buffer {key}")
        _check_root(key)
        locations.add(key, buffer)

    init = _Construction({i: pos for pos, i in enumerate(spec.instances)})
    nodes, runtime, candidates = _register_instances(
        spec, registry, types, locations, init, triggers
    )

    # 3. Validate storage aliases, init copies, port reads, exported outputs, and event triggers.
    _bind_storage(spec, locations, init, types, triggers)
    _check_reads(locations, spec, nodes, init)
    events = _bind_output_and_event_triggers(spec, locations, triggers, candidates)

    # 4. Bind runtime calls and validate all entry schedules.
    methods, access = _bind_calls(spec, runtime, locations, init.copies, events)
    board = BoundBoard(
        MappingProxyType(nodes), MappingProxyType(methods), MappingProxyType(access),
        MappingProxyType(candidates), MappingProxyType(locations.types), locations,
    )
    _check_schedules(spec, board, runtime)
    return board
