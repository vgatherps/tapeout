"""Route complete-overwrite outputs across a family of runtime entry points."""

from collections import defaultdict
from collections.abc import Hashable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from heapq import heappop, heappush
from types import MappingProxyType

from tapeout.ir.refs import OutputRef
from tapeout.sort.types import (
    CutContinuation,
    EventId,
    ExecutionFrame,
    ExecutionItem,
    ExecutionPlan,
    NodeId,
    NodeItem,
)

_MAX_LOCAL_TENSOR_ELEMENTS = 64


@dataclass(frozen=True)
class TensorSlot:
    element: Hashable
    size: int
    arithmetic: bool


@dataclass(frozen=True)
class Access:
    reads: tuple[OutputRef, ...] = ()
    writes: tuple[OutputRef, ...] = ()
    triggers: tuple[EventId, ...] = ()


@dataclass(frozen=True)
class Chunk:
    """Run calls, then go to next unless event is false. A None target returns."""

    calls: tuple[NodeId, ...]
    next: int | None
    event: EventId | None = None
    skip: int | None = None


@dataclass(frozen=True)
class Routes:
    """Two colorings of the same scratch lifetimes, keyed by output root."""

    chunks: tuple[Chunk, ...]
    slots: Mapping[OutputRef, int]
    typed_slots: Mapping[OutputRef, int]


@dataclass(frozen=True)
class Layout:
    """An off-board use without a slot is local to the chunk."""

    off_board: frozenset[OutputRef]
    entries: tuple[Routes, ...]


def chunks(plan: ExecutionPlan, access: Mapping[NodeId, Access | None]) -> tuple[Chunk, ...]:
    """Lower a validated schedule. Only explicit None bindings are synthetic."""
    blocks: list[tuple[tuple[NodeId, ...], EventId | None]] = []
    skips: dict[int, int] = {}
    calls: list[NodeId] = []
    pending: list[EventId] = []
    opened: list[int] = []
    cut = False
    stack: list[Iterator[ExecutionItem]] = [iter(plan.root)]
    while stack:
        try:
            item = next(stack[-1])
        except StopIteration:
            stack.pop()
            if pending:
                pending.pop()  # Empty frame, including any cuts inside it.
                continue
            if calls:
                blocks.append((tuple(calls), None))
                calls.clear()
            if opened:
                skips[opened.pop()] = len(blocks)
            continue
        if isinstance(item, ExecutionFrame):
            pending.append(item.event_id)
            stack.append(iter(item.items))
        elif isinstance(item, NodeItem):
            if access[item.node_id] is None:
                continue
            # Delay tests until the first real call. The first test terminates the
            # preceding run, unless a frame exit already closed it at a join.
            for event in pending:
                opened.append(len(blocks))
                blocks.append((tuple(calls), event))
                calls.clear()
            pending.clear()
            if cut and calls:
                blocks.append((tuple(calls), None))
                calls.clear()
            cut = False
            calls.append(item.node_id)
        elif isinstance(item, CutContinuation):
            if not pending:
                cut = True
        else:
            raise TypeError(f"Unknown execution item: {item!r}")

    def target(index: int) -> int | None:
        return index if index < len(blocks) else None

    return tuple(
        Chunk(run, target(i + 1), event, target(skips[i]) if event is not None else None)
        for i, (run, event) in enumerate(blocks)
    )


# Lexicographic order is execution order: chunk index, then call index within it.
type _Position = tuple[int, int]


# Keep the frame's bit index separate from the enclosing and implied guards.
# Retaining a full-width mask for every sibling costs quadratic space.
type _Guards = int | tuple[int, int]


def _bits(guards: _Guards) -> int:
    if isinstance(guards, int):
        return guards
    outer, bit = guards
    return outer | (1 << bit)


@dataclass
class _Lifetime:
    value: OutputRef
    first: _Position
    last: _Position
    guards: _Guards

    def covered_by(self, guards: _Guards) -> bool:
        if self.guards == guards or not self.guards:
            return True
        required = _bits(self.guards)
        return required & _bits(guards) == required


def _lifetimes(
    runs: tuple[Chunk, ...], access: Mapping[NodeId, Access | None],
    external_events: frozenset[EventId], eligible: set[OutputRef], writers: dict[OutputRef, NodeId],
) -> dict[OutputRef, _Lifetime]:
    lives: dict[OutputRef, _Lifetime] = {}
    tested: dict[EventId, int] = {}
    implied: dict[EventId, _Guards] = {}
    frames: list[tuple[int | None, _Guards]] = []
    guards: _Guards = 0
    for i, run in enumerate(runs):
        while frames and frames[-1][0] == i:
            _, guards = frames.pop()
        for j, call in enumerate(run.calls):
            action = access[call]
            assert action is not None
            # A fired flag proves only the guards common to all physical writers,
            # not the guards of the nominal (possibly synthetic) producer.
            for event in action.triggers:
                if event in external_events:
                    raise ValueError(f"Call {call} writes external event {event}")
                if event in tested:
                    raise ValueError(f"Call {call} writes event {event} after its first test")
                previous = implied.setdefault(event, guards)
                if previous != guards:
                    implied[event] = _bits(previous) & _bits(guards)

            # Read before writing: the call cannot supply its own input.
            for value in action.reads:
                if value not in eligible:
                    continue
                life = lives.get(value)
                if life is None or not life.covered_by(guards):
                    eligible.remove(value)  # May need a previous update's value.
                else:
                    life.last = i, j
            for value in action.writes:
                if value not in eligible:
                    continue
                if writers.setdefault(value, call) != call:
                    eligible.remove(value)
                else:
                    start = i, j
                    lives[value] = _Lifetime(value, start, start, guards)

        if run.event is not None:
            frames.append((run.skip, guards))
            bit = tested.setdefault(run.event, len(tested))
            guards = (_bits(guards) | _bits(implied.get(run.event, 0)), bit)
    return lives


def _color(
    crossing: list[_Lifetime], types: Mapping[OutputRef, Hashable] | None,
) -> Mapping[OutputRef, int]:
    active: list[tuple[_Position, int, int]] = []
    free: defaultdict[int, list[int]] = defaultdict(list)
    kind_ids: dict[Hashable, int] = {}
    slots: dict[OutputRef, int] = {}
    count = 0
    for life in crossing:
        # Closed intervals: a last input read and first output write in the same
        # call cannot alias, even when the two values have the same type.
        while active and active[0][0] < life.first:
            _, slot, kind = heappop(active)
            heappush(free[kind], slot)
        raw_kind: Hashable = types[life.value] if types is not None else None
        kind = kind_ids.setdefault(raw_kind, len(kind_ids))
        if free[kind]:
            slot = heappop(free[kind])
        else:
            slot = count
            count += 1
        heappush(active, (life.last, slot, kind))
        slots[life.value] = slot
    return MappingProxyType(slots)


def _route(
    runs: tuple[Chunk, ...], lives: dict[OutputRef, _Lifetime],
    off_board: frozenset[OutputRef], candidates: Mapping[OutputRef, Hashable],
) -> Routes:
    def needs_slot(life: _Lifetime) -> bool:
        kind = candidates[life.value]
        return life.first[0] != life.last[0] or (
            isinstance(kind, TensorSlot)
            and (not kind.arithmetic or kind.size > _MAX_LOCAL_TENSOR_ELEMENTS)
        )

    # Insertion order is writer order, so the coloring sweep needs no sort.
    scratch = [life for life in lives.values() if life.value in off_board and needs_slot(life)]
    slots = _color(scratch, None)
    kinds: dict[int, Hashable] = {}
    for value, slot in slots.items():
        kind = candidates[value]
        if kinds.setdefault(slot, kind) != kind:
            return Routes(runs, slots, _color(scratch, candidates))
    return Routes(runs, slots, slots)


def plan_storage(
    plans: Sequence[ExecutionPlan], access: Mapping[NodeId, Access | None],
    candidates: Mapping[OutputRef, Hashable],
) -> Layout:
    """Plan validated runtime entries together. An uncovered read pins every entry.

    Candidates must overwrite on every call and not escape. Construction uses
    separate temporaries, so construction-only candidates need no persistent field.
    """
    eligible = set(candidates)
    writers: dict[OutputRef, NodeId] = {}
    entries = []
    for plan in plans:
        runs = chunks(plan, access)
        lives = _lifetimes(runs, access, plan.external_events, eligible, writers)
        entries.append((runs, lives))
    off_board = frozenset(eligible)
    routes = tuple(_route(runs, lives, off_board, candidates) for runs, lives in entries)
    return Layout(off_board, routes)
