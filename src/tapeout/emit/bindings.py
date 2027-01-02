"""Bind validated schedules to registry methods, typed locations and explicit copies."""

import math
import sys
from collections.abc import Iterator, Mapping
from dataclasses import KW_ONLY, dataclass, field
from itertools import chain
from types import MappingProxyType

from tapeout.emit._cpp import is_arithmetic_cpp_type
from tapeout.emit.storage import Access, TensorSlot
from tapeout.ir.nodes import _canonical_output_shapes
from tapeout.ir.refs import Endpoint, ExternalRef, OutputRef, invalid_node_id_message
from tapeout.registry import (
    U64_MAX,
    MethodSpec,
    NodeSpec,
    RegistrySpec,
    StructuralScalar,
    StructuralStruct,
    StructuralValue,
    TypeSpec,
    ValueType,
    coerce_structural_value,
    coerce_value_type_input,
    map_error,
    map_expr_error,
    mapped_node_spec,
    resolve_port_shape,
    resolve_port_type,
    validate_value_type,
)
from tapeout.registry.family import recorded_output_shapes
from tapeout.sort import EventHandler, EventId, ExecutionFrame, ExecutionPlan, NodeId, NodeItem


@dataclass(frozen=True)
class BufferRef:
    id: int


type _Root = Endpoint | BufferRef


def _buffer_shape(shape: tuple[int, ...]) -> tuple[int, ...]:
    if len(shape) not in (1, 2) or any(
        isinstance(d, bool) or not isinstance(d, int) or d < 1 for d in shape
    ):
        raise ValueError(f"invalid buffer size {shape}")
    return tuple(map(int, shape))


@dataclass(frozen=True)
class Ref:
    """An index selects a scalar unless a shape describes a slice starting there."""

    base: _Root
    index: int | None = None
    fields: tuple[str, ...] = ()
    shape: tuple[int, ...] | None = None
    strides: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        if self.shape is not None:
            object.__setattr__(self, "shape", _buffer_shape(self.shape))
        if self.strides is not None and (
            self.shape is None or len(self.strides) != len(self.shape)
            or any(type(s) is not int or s < 0 for s in self.strides)
        ):
            raise ValueError(f"invalid strides {self.strides} for shape {self.shape}")


@dataclass(frozen=True, init=False)
class Buffer:
    type: ValueType
    shape: tuple[int, ...]
    size: int

    def __init__(self, type: ValueType | str, size: int | tuple[int, ...]) -> None:
        vt = coerce_value_type_input(type, context="Buffer.type")
        shape = _buffer_shape(size if isinstance(size, tuple) else (size,))
        count = math.prod(shape)
        if count > sys.maxsize:
            raise ValueError(f"invalid buffer size {shape}")
        object.__setattr__(self, "type", vt)
        object.__setattr__(self, "shape", shape)
        object.__setattr__(self, "size", count)


@dataclass(frozen=True)
class Instance:
    definition: str
    reads: Mapping[str, Ref | tuple[Ref, ...]]
    nttp_args: Mapping[str, StructuralValue] = field(default_factory=dict)
    output_shapes: tuple[tuple[str, tuple[int, ...]], ...] = ()
    map_shape: tuple[int, ...] | None = None
    mapped_ports: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        normalized: dict[str, StructuralValue] = {}
        for k, v in sorted(self.nttp_args.items()):
            if not isinstance(k, str) or not k:
                raise ValueError(
                    f"Instance nttp_args key on {self.definition!r} must be a non-empty string, "
                    f"got {k!r}"
                )
            if not isinstance(v, (StructuralScalar, StructuralStruct)):
                raise TypeError(
                    f"Instance nttp_arg {k!r} on {self.definition!r} must be a StructuralValue "
                    f"(StructuralScalar or StructuralStruct), got {type(v).__name__}"
                )
            normalized[k] = v
        object.__setattr__(self, "nttp_args", MappingProxyType(normalized))
        if self.map_shape is not None:
            object.__setattr__(self, "map_shape", _buffer_shape(self.map_shape))
        elif self.mapped_ports:
            raise ValueError(f"Instance of {self.definition!r} has mapped_ports but no map_shape")
        if self.output_shapes:
            shapes = _canonical_output_shapes(self.definition, self.output_shapes)
            object.__setattr__(self, "output_shapes", shapes)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Instance):
            return NotImplemented
        return (
            self.definition == other.definition
            and self.reads == other.reads
            and self.output_shapes == other.output_shapes
            and self.map_shape == other.map_shape
            and self.mapped_ports == other.mapped_ports
            and tuple(self.nttp_args.items()) == tuple(other.nttp_args.items())
        )

    def __hash__(self) -> int:
        return hash(
            (
                self.definition,
                tuple(sorted(self.reads.items())),
                tuple(self.nttp_args.items()),
                self.output_shapes,
                self.map_shape,
                self.mapped_ports,
            )
        )


@dataclass(frozen=True)
class Method:
    instance: int
    name: str


@dataclass(frozen=True)
class Fused:
    methods: tuple[Method, ...]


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
    slow: bool = False


@dataclass(frozen=True)
class BoardSpec:
    """Instances in construction order. Calls use schedule IDs; None is a synthetic call."""

    instances: Mapping[int, Instance]
    externals: Mapping[str, ValueType | str | Buffer]
    buffers: Mapping[BufferRef, Buffer]
    calls: Mapping[NodeId, Method | Fused | Copy | None]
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
class Construct:
    instance: int


def construction_steps(spec: BoardSpec) -> Iterator[Construct | NodeId]:
    """Place copies after their producers, before the next initializer can read them."""
    yield from spec.init_copies.get(0, ())
    for boundary, i in enumerate(spec.instances, start=1):
        yield Construct(i)
        yield from spec.init_copies.get(boundary, ())
    yield from spec.propagation.all_nodes()


@dataclass(frozen=True)
class BoundBoard:
    nodes: Mapping[int, NodeSpec]
    methods: Mapping[NodeId, MethodSpec]
    fused: Mapping[NodeId, tuple[MethodSpec, ...]]
    loop_locals: frozenset[OutputRef]
    access: Mapping[NodeId, Access | None]
    candidates: Mapping[OutputRef, ValueType | TensorSlot]
    types: Mapping[_Root, ValueType]
    _in_place: Mapping[OutputRef, Ref]
    buffers: Mapping[_Root, Buffer]
    _fields: Mapping[tuple[str, str], ValueType]
    port_types: Mapping[tuple[int, str], ValueType] = field(default_factory=dict)
    resolved_nttp_args: Mapping[int, Mapping[str, StructuralValue]] = field(default_factory=dict)
    map_sizes: Mapping[int, int] = field(default_factory=dict)

    def resolve(self, ref: Ref) -> Ref:
        if not isinstance(ref.base, OutputRef) or ref.base not in self._in_place:
            return ref
        if ref.index is not None:
            raise ValueError(f"invalid element index for {ref}")
        dest = self._in_place[ref.base]
        return Ref(dest.base, dest.index, ref.fields) if ref.fields else dest

    def shape_of(self, ref: Ref) -> tuple[int, ...] | None:
        if ref.index is not None:
            return ref.shape
        buffer = self.buffers.get(ref.base)
        return buffer.shape if buffer is not None else None

    def type_of(self, ref: Ref, *, scalar: bool = False, strided: bool = False) -> ValueType:
        if ref.strides is not None and not strided:
            raise ValueError(f"only a mapped input can read with strides: {ref}")
        buffer = self.buffers.get(ref.base)
        if ref.index is not None:
            if buffer is None or type(ref.index) is not int or not 0 <= ref.index < buffer.size:
                raise ValueError(f"invalid element index for {ref}")
            if ref.shape is not None:
                last = math.prod(ref.shape) - 1 if ref.strides is None else sum(
                    (n - 1) * s for n, s in zip(ref.shape, ref.strides, strict=True)
                )
                if ref.index + last >= buffer.size:
                    raise ValueError(f"slice out of bounds for {ref}")
        elif ref.shape is not None:
            raise ValueError(f"missing slice offset for {ref}")
        if (scalar or ref.fields) and self.shape_of(ref) is not None:
            raise ValueError(f"expected element index for {ref}")
        vt = self.types.get(ref.base)
        if vt is None:
            raise ValueError(f"unknown reference {ref}")
        for part in ref.fields:
            if vt.args or (vt.family, part) not in self._fields:
                raise ValueError(f"unknown field {vt.format_display()}.{part} in {ref}")
            vt = self._fields[vt.family, part]
        return vt


def _entry_flags(spec: BoardSpec, bound: BoundBoard, entry: Entry) -> Iterator[Endpoint]:
    for name in entry.clears:
        yield ExternalRef(name)
    for call in entry.plan.all_nodes():
        op = spec.calls[call]
        if isinstance(op, Method):
            for port in bound.methods[call].ports:
                if port.access == "write" and port.is_event:
                    yield OutputRef(op.instance, port.name)


def flag_indices(
    spec: BoardSpec, bound: BoundBoard, order: list[str], has_slow: bool,
) -> dict[Endpoint, int]:
    """Keep flags cleared by the same group together, including internal events."""
    flags: dict[Endpoint, int] = {}
    for name in order:
        if name != "all" or has_slow:
            for flag in _entry_flags(spec, bound, spec.entries[name]):
                flags.setdefault(flag, len(flags))
    for name in spec.externals:
        flags.setdefault(ExternalRef(name), len(flags))
    for i, node in bound.nodes.items():
        for method in node.methods:
            for port in method.ports:
                if port.access == "write" and port.is_event:
                    flags.setdefault(OutputRef(i, port.name), len(flags))
    return flags


def cleared_flags(
    spec: BoardSpec, bound: BoundBoard, flags: Mapping[Endpoint, int], entry: Entry,
) -> list[int]:
    return sorted({flags[flag] for flag in _entry_flags(spec, bound, entry)})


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
        if isinstance(call, (Copy, Fused)) or board.methods[key].kind == "compute":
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

    def claim(dest: Ref, expected: ValueType, count: int = 1, stride: int = 1) -> None:
        if not isinstance(dest.base, BufferRef) or dest.index is None or dest.fields:
            raise ValueError(f"expected a whole owned buffer element: {dest}")
        if board.type_of(dest, scalar=True) != expected:
            raise ValueError(f"type mismatch: expected {expected.format_display()} at {dest}")
        if dest.index + (count - 1) * stride >= board.buffers[dest.base].size:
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
        vt = board.type_of(src, scalar=True)
        base_type = types[vt.family]
        if not base_type.copy_assignable:
            raise ValueError(f"{vt.format_display()} is not copy assignable: {dst}")
        resolved = board.resolve(src)
        if resolved.base == dst.base:
            if call.count > 1:
                raise ValueError(f"multi-element copy requires distinct storage roots: {call}")
            if resolved.index == dst.index:
                raise ValueError(f"copy requires distinct storage elements: {call}")
        if call.count > 1:
            if src.index is None:
                raise ValueError(f"strided copy requires explicit element indices: {call}")
            if src.index + (call.count - 1) * call.source_stride >= board.buffers[src.base].size:
                raise ValueError(f"copy out of bounds at {src}")
        claim(dst, vt, call.count, call.target_stride)
    return ready


def _offsets(ref: Ref, shape: tuple[int, ...]) -> Iterator[int]:
    start = ref.index or 0
    if ref.strides is None:
        yield from range(start, start + math.prod(shape))
        return
    row_step = ref.strides[0]
    col_step = ref.strides[1] if len(shape) == 2 else 0
    for col in range(shape[1] if col_step else 1):
        for row in range(shape[0] if row_step else 1):
            yield start + col * col_step + row * row_step


def _check_construction(spec: BoardSpec, board: BoundBoard, types: Mapping[str, TypeSpec]) -> None:
    # None: declared but not constructed. False: constructed without an init writer.
    # Unclaimed elements and externals already hold the type's invalid value.
    ready = _claim_storage(spec, board, types)

    def initialized(source: Ref, context: str) -> bool:
        if isinstance(source.base, BufferRef) and (shape := board.shape_of(source)) is not None:
            return all(
                initialized(Ref(source.base, j), context) for j in _offsets(source, shape)
            )
        if isinstance(source.base, OutputRef) and source.index is not None:
            source = Ref(source.base)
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
            copy_source = board.resolve(copy.source)
            for j in range(copy.count):
                src = _cell(copy_source, j * copy.source_stride)
                dst = _cell(copy.target, j * copy.target_stride)
                ready[dst] = initialized(src, f"init copy {key}")
        if i is None:
            break
        instance = spec.instances[i]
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
                    source = instance.reads[port.name]
                    if isinstance(source, tuple) != port.is_aggregate:
                        raise ValueError(f"input {i}:{port.name} expects {port.kind}")
                    expected = board.port_types[i, port.name]
                    refs = source if isinstance(source, tuple) else (source,)
                    for j, ref in enumerate(refs):
                        name = f"{port.name}[{j}]" if port.is_aggregate else port.name
                        if port.dims is not None:
                            shape = board.shape_of(ref)
                            if shape is None or len(shape) != len(port.dims):
                                raise ValueError(
                                    f"input {i}:{name} expects a tensor of rank {len(port.dims)}, "
                                    f"got {ref} with shape {shape}"
                                )
                            if i in board.map_sizes and shape != port.dims:
                                raise ValueError(
                                    f"input {i}:{name} expects shape {port.dims}, got {shape}"
                                )
                        if board.type_of(
                            ref, scalar=not port.is_tensor, strided=i in board.map_sizes,
                        ) != expected:
                            raise ValueError(
                                f"input {i}:{name} expects {expected.format_display()}, got {ref}"
                            )
                        if method.kind == "init":
                            context = f"init of instance {i} input {name}"
                            if not initialized(_cell(board.resolve(ref)), context):
                                raise ValueError(f"{context}: {ref} without an initializing writer")
        if extra := instance.reads.keys() - inputs:
            raise ValueError(f"unknown inputs on {i}: {sorted(extra)}")
        ready.update(writes)


def _check_instance_nttp_args(
    i: int, instance: Instance, node: NodeSpec
) -> dict[str, StructuralValue]:
    expected = node.nttp_param_map()
    provided = instance.nttp_args
    if not expected and not provided:
        return {}
    missing = [name for name in expected if name not in provided]
    if missing:
        raise ValueError(
            f"instance {i} ({node.name}) missing required NTTP argument(s): {missing}"
        )
    extra = sorted(set(provided) - set(expected))
    if extra:
        raise ValueError(
            f"instance {i} ({node.name}) received unexpected NTTP argument(s): {extra}"
        )
    normalized: dict[str, StructuralValue] = {}
    for np_spec in node.nttp_params:
        normalized[np_spec.name] = coerce_structural_value(
            np_spec,
            provided[np_spec.name],
            context=f"instance {i} ({node.name}) NTTP parameter {np_spec.name!r}",
        )
    return normalized


def _loop_locals(
    spec: BoardSpec, candidates: dict[OutputRef, ValueType | TensorSlot],
) -> frozenset[OutputRef]:
    owners = {
        m.instance: key for key, call in spec.calls.items()
        if isinstance(call, Fused) for m in call.methods
    }
    if not owners:
        return frozenset()
    local = {root for root in candidates if root.node_id in owners}
    for i, instance in spec.instances.items():
        for source in instance.reads.values():
            # List members have already been removed from candidates.
            if (
                isinstance(source, Ref) and isinstance(source.base, OutputRef)
                and (source.index is not None or owners.get(i) != owners.get(source.base.node_id))
            ):
                local.discard(source.base)
    for call in spec.calls.values():
        if isinstance(call, Copy) and isinstance(call.source.base, OutputRef):
            local.discard(call.source.base)
    for root in local:
        # One scalar per loop-local output, even when a slow group needs a slot.
        kind = candidates[root]
        assert isinstance(kind, TensorSlot) and isinstance(kind.element, ValueType)
        candidates[root] = kind.element
    return frozenset(local)


def _check_fused(key: NodeId, call: Fused, spec: BoardSpec, board: BoundBoard) -> None:
    shape = spec.instances[call.methods[0].instance].map_shape
    positions = {m.instance: j for j, m in enumerate(call.methods)}
    for j, m in enumerate(call.methods):
        i = m.instance
        instance = spec.instances[i]
        if reason := map_expr_error(board.nodes[i]):
            raise ValueError(f"fused call {key}: instance {i} {reason}")
        if instance.map_shape is None or instance.map_shape != shape:
            raise ValueError(
                f"fused call {key}: instance {i} maps {instance.map_shape}, expected {shape}"
            )
        for ref in instance.reads.values():
            assert isinstance(ref, Ref)
            if not isinstance(ref.base, OutputRef) or ref.base.node_id not in positions:
                continue
            if positions[ref.base.node_id] >= j:
                raise ValueError(f"fused call {key} reads {ref} before its writer")
            if ref.index is not None:
                raise ValueError(f"fused call {key} must read all of {ref.base} in order")


def _bind_calls(
    spec: BoardSpec, board: BoundBoard, events: Mapping[Endpoint, EventId],
    methods: dict[NodeId, MethodSpec], fused: dict[NodeId, tuple[MethodSpec, ...]],
    access: dict[NodeId, Access | None],
) -> None:
    runtime = {
        Method(i, m.name): m for i, node in board.nodes.items()
        for m in node.methods if m.kind in ("compute", "event")
    }

    def take(key: NodeId, m: Method) -> MethodSpec:
        method = runtime.pop(m, None)
        if method is None:
            raise ValueError(f"call {key} has unknown or duplicate runtime method {m}")
        return method

    for key, call in spec.calls.items():
        if call is None:
            access[key] = None
            continue
        if isinstance(call, Copy):
            root = board.resolve(call.source).base
            access[key] = Access((root,) if isinstance(root, OutputRef) else ())
            continue
        if isinstance(call, Fused):
            members = call.methods
            specs = fused[key] = tuple(take(key, m) for m in members)
            _check_fused(key, call, spec, board)
        else:
            members = (call,)
            methods[key] = take(key, call)
            specs = (methods[key],)
        reads: list[OutputRef] = []
        writes: list[OutputRef] = []
        for m, method in zip(members, specs, strict=True):
            instance = spec.instances[m.instance]
            for port in method.ports:
                if port.access == "write":
                    output = OutputRef(m.instance, port.name)
                    if output not in spec.in_place:
                        writes.append(output)
                elif not port.is_param:
                    source = instance.reads[port.name]
                    for member in source if isinstance(source, tuple) else (source,):
                        root = board.resolve(member).base
                        if isinstance(root, OutputRef):
                            reads.append(root)
        if isinstance(call, Fused):
            # Storage planning sees the whole loop as one read-before-write operation.
            internal = set(writes)
            reads = [ref for ref in reads if ref not in internal]
        fired = tuple(events[w] for w in writes if w in events)
        access[key] = Access(tuple(reads), tuple(writes), fired)
    for ref, remaining in runtime.items():
        if remaining.kind == "compute":
            raise ValueError(f"missing compute binding for {ref}")


def check_board(registry: RegistrySpec, spec: BoardSpec) -> BoundBoard:
    """Bind typed graph IDs and plans already validated by the sorter."""
    for i in chain(spec.instances, spec.dead_params, spec.unique_names.values()):
        if isinstance(i, bool) or not isinstance(i, int) or not 0 <= i <= U64_MAX:
            raise ValueError(invalid_node_id_message(i))
    for i in spec.dead_params:
        if i in spec.instances:
            raise ValueError(f"invalid eliminated parameter owner {i}")
    for name, i in spec.unique_names.items():
        if i not in spec.instances and i not in spec.dead_params:
            raise ValueError(f"unknown node {i} for unique name {name!r}")

    types = registry.type_map()
    names: dict[_Root, ValueType] = {}
    buffers: dict[_Root, Buffer] = {}
    triggers: set[Endpoint] = set()
    externals = ((ExternalRef(name), value) for name, value in spec.externals.items())
    for root, value in chain[tuple[_Root, ValueType | str | Buffer]](
        externals, spec.buffers.items()
    ):
        if isinstance(root, ExternalRef):
            triggers.add(root)
        if isinstance(value, Buffer):
            buffers[root] = value
            raw_vt = value.type
        else:
            raw_vt = coerce_value_type_input(value, context=f"type for {root}")
        try:
            validated_vt = validate_value_type(raw_vt, types, context=f"type for {root}")
        except (TypeError, ValueError) as exc:
            raise ValueError(f"unknown or invalid type {raw_vt!r} for {root}: {exc}") from exc
        names[root] = validated_vt

    definitions = {node.name: node for node in registry.nodes}
    nodes: dict[int, NodeSpec] = {}
    map_sizes: dict[int, int] = {}
    methods: dict[NodeId, MethodSpec] = {}
    fused: dict[NodeId, tuple[MethodSpec, ...]] = {}
    access: dict[NodeId, Access | None] = {}
    candidates: dict[OutputRef, ValueType | TensorSlot] = {}
    port_types: dict[tuple[int, str], ValueType] = {}
    resolved_nttp_by_inst: dict[int, Mapping[str, StructuralValue]] = {}
    events = {trigger: event for event, trigger in spec.events.items()}
    if len(events) != len(spec.events):
        raise ValueError("multiple events share a trigger")
    for i, instance in spec.instances.items():
        if instance.definition not in definitions:
            raise ValueError(f"unknown node definition {instance.definition!r} at instance {i}")
        nodes[i] = definitions[instance.definition]
        if instance.map_shape is not None:
            if reason := map_error(nodes[i]):
                raise ValueError(f"cannot map {instance.definition!r} at instance {i}: {reason}")
            if not instance.mapped_ports or not instance.mapped_ports <= instance.reads.keys():
                raise ValueError(f"invalid mapped inputs at instance {i}: {instance.mapped_ports}")
            nodes[i] = mapped_node_spec(nodes[i], instance.map_shape, instance.mapped_ports)
            map_sizes[i] = math.prod(instance.map_shape)
        resolved_nttp = _check_instance_nttp_args(i, instance, nodes[i])
        resolved_nttp_by_inst[i] = MappingProxyType(resolved_nttp)
        recorded = recorded_output_shapes(nodes[i], instance.output_shapes)
        for method in nodes[i].methods:
            for port in method.ports:
                if port.is_tensor and port.dims is None:
                    raise ValueError(f"unsupported native port {port.name!r}: {port.kind}")
                if port.is_param:
                    continue
                concrete = resolve_port_type(port, resolved_nttp, types)
                port_types[(i, port.name)] = concrete
                if port.access != "write":
                    continue
                output = OutputRef(i, port.name)
                names[output] = concrete
                if port.is_event:
                    if output in spec.in_place:
                        raise ValueError(f"cannot place event output {output} in a buffer")
                    triggers.add(output)
                if port.is_tensor:
                    if output in spec.in_place:
                        raise ValueError(f"cannot place tensor output {output} in a gather")
                    shape = (
                        recorded[port.name] if port.shape_fn is not None
                        else resolve_port_shape(port, resolved_nttp)
                    )
                    if shape is None:
                        raise ValueError(f"tensor output {output} needs a fixed shape")
                    buffers[output] = Buffer(concrete, shape)
                    if port.ephemeral:
                        candidates[output] = TensorSlot(
                            concrete, buffers[output].size,
                            arithmetic=is_arithmetic_cpp_type(types[concrete.family].cpp_type),
                        )
                    continue
                if port.immutable:
                    if output in spec.in_place:
                        raise ValueError(f"cannot place immutable output {output} in a buffer")
                    continue
                if port.ephemeral and output not in spec.in_place:
                    candidates[output] = concrete
    for trigger in events:
        if trigger not in triggers:
            raise ValueError(f"invalid trigger {trigger}")
    for name, trigger in spec.output_events.items():
        if name not in spec.outputs or trigger not in triggers:
            raise ValueError(f"invalid output event {name!r}: {trigger}")

    for exported in spec.outputs.values():
        if isinstance(exported.base, OutputRef):
            candidates.pop(exported.base, None)
    for instance in spec.instances.values():
        for source in instance.reads.values():
            if isinstance(source, tuple):
                for ref in source:
                    if isinstance(ref.base, OutputRef):
                        candidates.pop(ref.base, None)
    board = BoundBoard(
        MappingProxyType(nodes), MappingProxyType(methods), MappingProxyType(fused),
        _loop_locals(spec, candidates), MappingProxyType(access),
        MappingProxyType(candidates), MappingProxyType(names),
        MappingProxyType(dict(spec.in_place)), MappingProxyType(buffers),
        MappingProxyType(
            {(t.name, f.name): ValueType.plain(f.type) for t in registry.types for f in t.fields}
        ),
        MappingProxyType(port_types),
        MappingProxyType(resolved_nttp_by_inst),
        MappingProxyType(map_sizes),
    )
    for exported in spec.outputs.values():
        board.type_of(exported)
    _check_construction(spec, board, types)
    _bind_calls(spec, board, events, methods, fused, access)
    _check_schedule(spec, board)
    return board
