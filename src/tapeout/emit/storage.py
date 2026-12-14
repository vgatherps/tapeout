"""Route complete-overwrite outputs across a family of runtime entry points."""

from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import chain

from tapeout.ir.refs import OutputRef
from tapeout.sort.types import (
    EventId,
    ExecutionFrame,
    ExecutionItem,
    ExecutionPlan,
    NodeId,
    NodeItem,
)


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


type _Access = Mapping[NodeId, Access | None]
type _Use = tuple[NodeId, OutputRef]


@dataclass(frozen=True)
class Routes:
    """Two colorings of the same cross-chunk lifetimes, keyed by call and root."""

    chunks: tuple[Chunk, ...]
    slots: Mapping[_Use, int]
    typed_slots: Mapping[_Use, int]


@dataclass(frozen=True)
class Layout:
    """An off-board use without a slot is local to the chunk."""

    off_board: frozenset[OutputRef]
    entries: tuple[Routes, ...]


def chunks(plan: ExecutionPlan, access: _Access) -> tuple[Chunk, ...]:
    """Lower a validated schedule. Only explicit None bindings are synthetic."""
    blocks: list[tuple[tuple[NodeId, ...], EventId | None]] = []
    skips: dict[int, int] = {}
    calls: list[NodeId] = []
    pending: list[EventId] = []
    opened: list[int] = []
    cut = False
    stack: list[Iterator[ExecutionItem]] = [iter(plan.root)]
    while stack:
        item = next(stack[-1], None)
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
        elif item is None:
            stack.pop()
            if pending:
                pending.pop()  # Empty frame, including any cuts inside it.
                continue
            if calls:
                blocks.append((tuple(calls), None))
                calls.clear()
            if opened:
                skips[opened.pop()] = len(blocks)
        elif not pending:
            cut = True

    def target(index: int) -> int | None:
        return index if index < len(blocks) else None

    return tuple(
        Chunk(run, target(i + 1), event, target(skips[i]) if event is not None else None)
        for i, (run, event) in enumerate(blocks)
    )


def _guarded(
    runs: tuple[Chunk, ...], access: _Access,
) -> Iterator[tuple[NodeId, Access, frozenset[EventId]]]:
    # PlanGuards' innermost-parent chain cannot express an independent physical
    # enclosure. Keep all enclosures and intersect closed facts at real writers,
    # not the nominal (possibly synthetic) producer. All writers precede the test.
    implied: dict[EventId, frozenset[EventId]] = {}
    frames: list[tuple[EventId, int | None]] = []
    for i, run in enumerate(runs):
        while frames and frames[-1][1] == i:
            frames.pop()
        if run.calls:
            facts: set[EventId] = set()
            # Each implication set is already transitively closed. In a producer
            # chain the innermost event usually accounts for every outer test.
            for event, _ in reversed(frames):
                if event not in facts:
                    facts.add(event)
                    facts.update(implied.get(event, ()))
            guards = frozenset(facts)
            for call in run.calls:
                action = access[call]
                assert action is not None
                for event in action.triggers:
                    implied[event] = implied[event] & guards if event in implied else guards
                yield call, action, guards
        if run.event is not None:
            frames.append((run.event, run.skip))


def _root(parents: dict[_Use, _Use], key: _Use) -> _Use:
    """Find the shared lifetime of definitions reaching a common read."""
    parents.setdefault(key, key)
    while parents[key] != key:
        parents[key] = parents[parents[key]]
        key = parents[key]
    return key


def _connect(
    runs: tuple[Chunk, ...], access: _Access, eligible: set[OutputRef],
) -> dict[_Use, _Use]:
    parents: dict[_Use, _Use] = {}
    writers: defaultdict[OutputRef, list[tuple[NodeId, frozenset[EventId]]]] = defaultdict(list)
    # Firing an event guarantees every output common to its possible producers
    # has been written since the first of them, even under unrelated guards.
    first: dict[EventId, dict[OutputRef, NodeId]] = {}
    previous: dict[OutputRef, tuple[frozenset[EventId], _Use]] = {}
    for call, action, guards in _guarded(runs, access):
        for value in action.reads:
            if value not in eligible:
                continue
            if value in action.writes:
                # Starting a new object in the slot would invalidate this very input.
                eligible.remove(value)
                continue
            prior = previous.get(value)
            if prior is not None and prior[0] == guards:
                if prior[1][0] != call:  # Two ports can consume the same root.
                    parents[call, value] = prior[1]
                continue
            read = (call, value)
            previous[value] = guards, read
            guaranteed = {first[e][value] for e in guards if e in first and value in first[e]}
            later: list[frozenset[EventId]] = []
            for writer, required in reversed(writers[value]):
                # If both endpoints execute, an intervening definition may be
                # inevitable even when neither endpoint alone guarantees it.
                both = required | guards if later else guards
                if not any(kill <= both for kill in later):
                    source = _root(parents, (writer, value))
                    parents[read] = source
                    read = source
                    later.append(required)
                if required <= guards or writer in guaranteed:
                    break
            else:
                eligible.remove(value)  # May need a value from a previous update.
        for event in action.triggers:
            if event not in first:
                first[event] = {v: call for v in action.writes if v in eligible}
            else:
                first[event] = {v: k for v, k in first[event].items() if v in action.writes}
        for value in action.writes:
            if value in eligible:
                previous.pop(value, None)
                if not guards:
                    writers[value].clear()
                writers[value].append((call, guards))
    return parents


# Lexicographic order is execution order: chunk index, then call index within it.
type _Position = tuple[int, int]


@dataclass
class _Lifetime:
    value: OutputRef
    first: _Position
    last: _Position
    calls: list[NodeId]


def _color(
    crossing: list[_Lifetime], types: Mapping[OutputRef, str] | None,
) -> dict[_Use, int]:
    active: list[tuple[_Position, int, str | None]] = []
    free: defaultdict[str | None, list[int]] = defaultdict(list)
    slots: dict[_Use, int] = {}
    count = 0
    for life in crossing:
        # Closed intervals: a last input read and first output write in the same
        # call cannot alias, even when the two values have the same type.
        while active and active[0][0] < life.first:
            _, slot, kind = heappop(active)
            heappush(free[kind], slot)
        kind = types[life.value] if types is not None else None
        if free[kind]:
            slot = heappop(free[kind])
        else:
            slot = count
            count += 1
        heappush(active, (life.last, slot, kind))
        for call in life.calls:
            slots[call, life.value] = slot
    return slots


def _route(
    runs: tuple[Chunk, ...], access: _Access, parents: dict[_Use, _Use],
    off_board: frozenset[OutputRef], candidates: Mapping[OutputRef, str],
) -> Routes:
    if not parents or not off_board:
        empty: dict[_Use, int] = {}
        return Routes(runs, empty, empty)
    # First use in schedule order also gives the sweep order for coloring.
    lives: dict[_Use, _Lifetime] = {}
    for i, run in enumerate(runs):
        for j, call in enumerate(run.calls):
            action = access[call]
            assert action is not None
            for value in chain(action.reads, action.writes):
                key = call, value
                if value not in off_board or key not in parents:
                    continue  # Persistent, or a dead write to a local sink.
                group = _root(parents, key)
                if group not in lives:
                    lives[group] = _Lifetime(value, (i, j), (i, j), [call])
                else:
                    life = lives[group]
                    life.last = i, j
                    life.calls.append(call)
    crossing = [life for life in lives.values() if life.first[0] != life.last[0]]
    slots = _color(crossing, None)
    kinds: dict[int, str] = {}
    for (_, value), slot in slots.items():
        kind = candidates[value]
        if kinds.setdefault(slot, kind) != kind:
            return Routes(runs, slots, _color(crossing, candidates))
    return Routes(runs, slots, slots)


def plan_storage(
    plans: Sequence[ExecutionPlan], access: _Access, candidates: Mapping[OutputRef, str],
) -> Layout:
    """Plan validated runtime entries together. An uncovered read pins every entry.

    Candidates exclude escaping values. Construction uses separate temporaries,
    so a candidate with only construction uses needs no persistent field either.
    """
    eligible = set(candidates)
    entries = [chunks(plan, access) for plan in plans]
    groups = [_connect(runs, access, eligible) if eligible else {} for runs in entries]
    off_board = frozenset(eligible)
    routes = tuple(
        _route(runs, access, parents, off_board, candidates)
        for runs, parents in zip(entries, groups, strict=True)
    )
    return Layout(off_board, routes)
