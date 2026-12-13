"""Bind a validated schedule to registry methods, typed lvalues and explicit copies."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import KW_ONLY, dataclass, field

from tapeout.codegen.registry import MethodSpec, NodeSpec, RegistrySpec
from tapeout.ir.refs import ExternalRef, OutputRef
from tapeout.sort.types import (
    EventHandler,
    EventId,
    ExecutionFrame,
    ExecutionItem,
    ExecutionPlan,
    NodeId,
    NodeItem,
)

type _Root = OutputRef | ExternalRef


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
    """Instances in construction order, default entry first. None binds a synthetic call.

    Method outputs use the instance index in OutputRef. Buffers and views use distinct
    upstream IDs; they don't need a corresponding instance.
    """

    instances: tuple[Instance, ...]
    externals: Mapping[str, str | Buffer]
    buffers: Mapping[OutputRef, Buffer]
    calls: Mapping[NodeId, Method | Copy | None]
    events: Mapping[EventId, _Root]
    outputs: Mapping[str, Ref]
    entries: Mapping[str, Entry]
    aliases: Mapping[OutputRef, Ref] = field(default_factory=dict)
    output_events: Mapping[str, _Root] = field(default_factory=dict)
    # Run these copies after constructing the given number of instances, before propagation.
    init_copies: Mapping[int, tuple[NodeId, ...]] = field(default_factory=dict)


def _project(base: Ref, ref: Ref) -> Ref:
    if ref.index is None and not ref.fields:
        return base
    if ref.index is not None and (base.index is not None or base.fields):
        raise ValueError(f"cannot index projected value {base}")
    return Ref(base.base, base.index if ref.index is None else ref.index, base.fields + ref.fields)


def _flatten(aliases: Mapping[OutputRef, Ref]) -> dict[OutputRef, Ref]:
    resolved: dict[OutputRef, Ref] = {}
    for root in aliases:
        if root in resolved:
            continue
        path: dict[OutputRef, Ref] = {}
        key: _Root = root
        while isinstance(key, OutputRef) and key in aliases and key not in resolved:
            if key in path:
                raise ValueError(f"alias cycle at {key}")
            path[key] = aliases[key]
            key = aliases[key].base
        for name, ref in reversed(path.items()):
            if isinstance(ref.base, OutputRef) and ref.base in resolved:
                ref = _project(resolved[ref.base], ref)
            resolved[name] = ref
    return resolved


@dataclass(frozen=True)
class BoundBoard:
    nodes: tuple[NodeSpec, ...]
    methods: Mapping[NodeId, MethodSpec]
    types: Mapping[_Root, str]
    _aliases: Mapping[OutputRef, Ref]
    _sizes: Mapping[_Root, int]
    _fields: Mapping[str, Mapping[str, str]]

    def resolve(self, ref: Ref) -> Ref:
        """Return the physical backing location, including any view projections."""
        if isinstance(ref.base, OutputRef) and ref.base in self._aliases:
            return _project(self._aliases[ref.base], ref)
        return ref

    def type_of(self, ref: Ref) -> str:
        return self._location(ref)[1]

    def _location(self, ref: Ref, *, scalar: bool = False) -> tuple[Ref, str]:
        location = self.resolve(ref)
        name = self.types.get(location.base)
        if name is None:
            raise ValueError(f"unknown reference {ref}")
        size = self._sizes.get(location.base)
        if location.index is not None:
            if size is None or not 0 <= location.index < size:
                raise ValueError(f"invalid element index for {location}")
        elif size is not None and (scalar or location.fields):
            raise ValueError(f"expected element index for {location}")
        for part in location.fields:
            fields = self._fields[name]
            if part not in fields:
                raise ValueError(f"unknown field {name}.{part} in {ref}")
            name = fields[part]
        return location, name

    def _check_copy(self, copy: Copy) -> None:
        if min(copy.count, copy.source_stride, copy.target_stride) <= 0:
            raise ValueError(f"copy count and strides must be positive: {copy}")
        src, source_type = self._location(copy.source, scalar=True)
        dst, target_type = self._location(copy.target, scalar=True)
        if not isinstance(dst.base, OutputRef) or dst.index is None:
            raise ValueError(f"copy target must be an owned buffer element: {dst}")
        if src.base == dst.base:
            raise ValueError(f"copy requires distinct storage roots: {copy}")
        if source_type != target_type:
            raise ValueError(f"copy type mismatch: {source_type} to {target_type}")
        if copy.count > 1:
            for ref, stride in ((src, copy.source_stride), (dst, copy.target_stride)):
                if (
                    ref.index is None
                    or ref.index + (copy.count - 1) * stride >= self._sizes[ref.base]
                ):
                    raise ValueError(f"copy out of bounds at {ref}")


def _check_entry(
    spec: BoardSpec,
    name: str,
    entry: Entry,
    methods: Mapping[NodeId, MethodSpec],
    writes: Mapping[NodeId, set[OutputRef]],
) -> None:
    plan = entry.plan
    clears = set(entry.clears)
    if len(clears) != len(entry.clears) or not clears <= spec.externals.keys():
        raise ValueError(f"invalid external clears for entry {name!r}: {entry.clears}")

    # A synthetic join can be the scheduled producer. Check the actual writing methods,
    # not just the join: no writer may change a flag after its first guard test.
    written: set[OutputRef] = set()
    tested: set[OutputRef] = set()
    stack: list[Iterator[ExecutionItem]] = [iter(plan.root)]
    while stack:
        item = next(stack[-1], None)
        if item is None:
            stack.pop()
        elif isinstance(item, NodeItem):
            key = item.node_id
            if key not in spec.calls:
                raise ValueError(f"entry {name!r} missing call binding {key}")
            call = spec.calls[key]
            if call is None:
                continue
            role = plan.node_types[key]
            handler = isinstance(call, Method) and methods[key].kind == "event"
            if isinstance(role, EventHandler) != handler:
                raise ValueError(f"entry {name!r} call {key} has wrong handler role")
            if key in writes:
                if tested & writes[key]:
                    raise ValueError(f"entry {name!r} call {key} writes after first event frame")
                written.update(writes[key])
        elif isinstance(item, ExecutionFrame):
            event = item.event_id
            trigger = spec.events.get(event)
            if trigger is None:
                raise ValueError(f"entry {name!r} missing event binding {event}")
            if event in plan.external_events:
                if not isinstance(trigger, ExternalRef) or trigger.name not in clears:
                    raise ValueError(f"entry {name!r} must clear external event {event}: {trigger}")
            else:
                producer = plan.events[event]
                if not isinstance(trigger, OutputRef) or trigger not in written:
                    raise ValueError(
                        f"entry {name!r} missing writer before event {event}: {trigger}"
                    )
                if spec.calls[producer] is not None and (
                    producer not in writes or trigger not in writes[producer]
                ):
                    raise ValueError(f"entry {name!r} producer {producer} does not write {trigger}")
                tested.add(trigger)
            stack.append(iter(item.items))


# At boundary i, copies run in tuple order (negative positions) before instance i (zero).
type _Order = tuple[int, int]
type _Owners = dict[OutputRef, dict[int, list[tuple[tuple[str, ...], _Order | None]]]]


def _overlap(a: tuple[str, ...], b: tuple[str, ...]) -> bool:
    common = min(len(a), len(b))
    return a[:common] == b[:common]


def _claim(
    owners: _Owners, ref: Ref, order: _Order | None, count: int = 1, stride: int = 1
) -> None:
    assert isinstance(ref.base, OutputRef) and ref.index is not None
    elements = owners.setdefault(ref.base, {})
    for index in range(ref.index, ref.index + count * stride, stride):
        fields = elements.setdefault(index, [])
        if any(_overlap(path, ref.fields) for path, _ in fields):
            raise ValueError(f"overlapping writes to {ref.base} element {index}: {ref.fields}")
        fields.append((ref.fields, order))


def _check_init_source(
    ref: Ref, owners: _Owners, order: _Order, context: str, count: int = 1, stride: int = 1
) -> None:
    """Check physical storage, including projections of in-place and copied values."""
    if isinstance(ref.base, ExternalRef):
        return
    if ref.index is None:
        if ref.base.node_id >= order[0]:
            raise ValueError(
                f"{context} reads {ref} before construction of instance {ref.base.node_id}"
            )
        return

    elements = owners.get(ref.base)
    if not elements:
        return
    for index in range(ref.index, ref.index + count * stride, stride):
        for path, producer in elements.get(index, ()):
            if producer is not None and producer >= order and _overlap(path, ref.fields):
                kind = "instance" if producer[1] == 0 else "copy at boundary"
                raise ValueError(
                    f"{context} reads {ref.base} element {index} before construction "
                    f"by {kind} {producer[0]}"
                )


def _check_reads(board: BoundBoard, spec: BoardSpec, owners: _Owners) -> None:
    for i, node in enumerate(board.nodes):
        reads = spec.instances[i].reads
        inputs: set[str] = set()
        for method in node.methods:
            for port in method.ports:
                if port.access != "read" or port.kind == "param":
                    continue
                inputs.add(port.name)
                if port.name not in reads:
                    raise ValueError(f"missing input {i}:{node.name}.{port.name}")
                ref, actual = board._location(reads[port.name], scalar=True)
                if actual != port.type:
                    raise ValueError(
                        f"input {i}:{node.name}.{port.name} expects {port.type}, got {actual}"
                    )
                if method.kind == "init":
                    _check_init_source(ref, owners, (i, 0), f"init of instance {i}")
        if extra := reads.keys() - inputs:
            raise ValueError(f"unknown inputs on {i}:{node.name}: {sorted(extra)}")


def check_board(registry: RegistrySpec, spec: BoardSpec) -> BoundBoard:
    """Check the emitter inputs, without repeating dependency or schedule validation."""
    if not spec.entries:
        raise ValueError("missing default entry")
    default = next(iter(spec.entries.values()))
    if set(default.clears) != spec.externals.keys():
        raise ValueError("default entry must clear all externals")

    fields = {t.name: {f.name: f.type for f in t.fields} for t in registry.types}
    types: dict[_Root, str] = {}
    sizes: dict[_Root, int] = {}
    for name, external in spec.externals.items():
        root = ExternalRef(name)
        if isinstance(external, Buffer):
            sizes[root] = external.size
            types[root] = external.type
        else:
            types[root] = external
    for key, buffer in spec.buffers.items():
        sizes[key] = buffer.size
        types[key] = buffer.type
    for base, type_name in types.items():
        if type_name not in fields:
            raise ValueError(f"unknown type {type_name!r} for {base}")
        if base in sizes and sizes[base] <= 0:
            raise ValueError(f"buffer size must be positive for {base}")

    definitions = {node.name: node for node in registry.nodes}
    nodes: list[NodeSpec] = []
    runtime: dict[Method, MethodSpec] = {}
    triggers: set[_Root] = {ExternalRef(name) for name in spec.externals}
    for i, instance in enumerate(spec.instances):
        if instance.definition not in definitions:
            raise ValueError(f"unknown node definition {instance.definition!r} at instance {i}")
        node = definitions[instance.definition]
        nodes.append(node)
        for method in node.methods:
            if method.kind != "init":
                runtime[Method(i, method.name)] = method
            for port in method.ports:
                if port.access == "write":
                    output = OutputRef(i, port.name)
                    if output in spec.buffers:
                        raise ValueError(f"buffer conflicts with method output {output}")
                    types[output] = port.type
                    if port.kind == "event":
                        triggers.add(output)

    methods: dict[NodeId, MethodSpec] = {}
    writes: dict[NodeId, set[OutputRef]] = {}
    computes = {call for call, method in runtime.items() if method.kind == "compute"}
    for call_id, call in spec.calls.items():
        if isinstance(call, Method):
            if call not in runtime:
                raise ValueError(f"unknown runtime method for call {call_id}: {call}")
            method = methods[call_id] = runtime[call]
            for port in method.ports:
                if port.kind == "event":
                    writes.setdefault(call_id, set()).add(OutputRef(call.instance, port.name))
            if call_id in default.plan.node_types:
                computes.discard(call)
        elif isinstance(call, Copy) and call_id not in default.plan.node_types:
            raise ValueError(f"default entry missing copy {call_id}")
    aliases = _flatten(spec.aliases)
    board = BoundBoard(tuple(nodes), methods, types, aliases, sizes, fields)
    owners: _Owners = {}
    for key, ref in aliases.items():
        if key in spec.buffers or key in triggers:
            raise ValueError(f"cannot alias buffer or event output {key}")
        actual = board.type_of(ref)
        if key in types:
            if (
                not isinstance(ref.base, OutputRef)
                or ref.base not in spec.buffers
                or ref.index is None
                or actual != types[key]
            ):
                raise ValueError(f"output {key} requires an owned {types[key]} buffer element")
            _claim(owners, ref, (key.node_id, 0))
        types[key] = actual

    init: dict[NodeId, tuple[_Order, Copy]] = {}
    for boundary, copies in spec.init_copies.items():
        if not 0 <= boundary <= len(nodes):
            raise ValueError(f"invalid init copy boundary {boundary}")
        for offset, call_id in enumerate(copies, -len(copies)):
            operation = spec.calls.get(call_id)
            if not isinstance(operation, Copy):
                raise ValueError(f"init copy {call_id} does not name a copy")
            if call_id in init:
                raise ValueError(f"duplicate init copy {call_id}")
            init[call_id] = (boundary, offset), operation

    # Runtime-only copies own their destination too, but don't supply an init value.
    for call_id, call in spec.calls.items():
        if isinstance(call, Copy):
            board._check_copy(call)
            order = init[call_id][0] if call_id in init else None
            _claim(owners, board.resolve(call.target), order, call.count, call.target_stride)

    _check_reads(board, spec, owners)
    for call_id, (position, operation) in init.items():
        _check_init_source(
            board.resolve(operation.source), owners, position, f"init copy {call_id}",
            operation.count, operation.source_stride,
        )

    for ref in spec.outputs.values():
        board.type_of(ref)
    for name, trigger in spec.output_events.items():
        if name not in spec.outputs or trigger not in triggers:
            raise ValueError(f"invalid output event {name!r}: {trigger}")
    for event, trigger in spec.events.items():
        if trigger not in triggers:
            raise ValueError(f"invalid trigger for event {event}: {trigger}")
    for name, entry in spec.entries.items():
        _check_entry(spec, name, entry, methods, writes)
    if computes:
        raise ValueError(f"default entry missing compute {next(iter(computes))}")
    return board
