"""Route complete-overwrite outputs across a family of runtime entry points."""

from collections import defaultdict
from collections.abc import Collection, Iterator, Mapping, Sequence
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


@dataclass(frozen=True)
class Chunk:
    calls: tuple[NodeId, ...]
    guards: tuple[EventId, ...]


@dataclass(frozen=True)
class Routes:
    chunks: tuple[Chunk, ...]
    local: frozenset[OutputRef]
    slots: Mapping[OutputRef, int]


@dataclass(frozen=True)
class Layout:
    """Off-board values need no persistent field across the entire family of entries.

    Each entry routes only the values it touches. Use off_board and local for membership,
    not declaration order; walk the scheduled calls to emit declarations.
    """
    off_board: frozenset[OutputRef]
    entries: tuple[Routes, ...]


def chunks(plan: ExecutionPlan) -> tuple[Chunk, ...]:
    """Split straight-line runs at cuts and both boundaries of every physical frame."""
    runs: list[Chunk] = []
    calls: list[NodeId] = []
    guards: list[EventId] = []
    stack: list[Iterator[ExecutionItem]] = [iter(plan.root)]
    while stack:
        item = next(stack[-1], None)
        if isinstance(item, NodeItem):
            calls.append(item.node_id)
            continue

        if calls:
            runs.append(Chunk(tuple(calls), tuple(guards)))
            calls.clear()
        if isinstance(item, ExecutionFrame):
            guards.append(item.event_id)
            stack.append(iter(item.items))
        elif item is None:
            stack.pop()
            if stack:
                guards.pop()
    return tuple(runs)


def plan_storage(
    plans: Sequence[ExecutionPlan],
    access: Mapping[NodeId, Access],
    candidates: Collection[OutputRef],
) -> Layout:
    """Consider only unpinned candidates, with access supplied even for synthetic calls.

    Flags must be stable from first test through the end of the entry. Thus a read
    implies an earlier write ran if all the writer's physical guards enclose the
    reader too, even in reopened frames. Any uncovered read needs persistent storage
    in *every* entry, since the previous value could come from any of them.
    """
    entries = tuple(chunks(plan) for plan in plans)
    eligible = set(candidates)
    read: set[OutputRef] = set()
    for runs in entries:
        writers: defaultdict[OutputRef, set[frozenset[EventId]]] = defaultdict(set)
        for run in runs:
            guards = frozenset(run.guards)
            for call in run.calls:
                action = access[call]
                # Only strictly earlier calls can supply this call's inputs.
                for value in action.reads:
                    if value in eligible:
                        if any(writer <= guards for writer in writers[value]):
                            read.add(value)
                        else:
                            eligible.remove(value)
                for value in action.writes:
                    if value in eligible:
                        writers[value].add(guards)

    # A covered runtime read also witnesses a runtime writer.
    off_board = frozenset(read.intersection(eligible))
    return Layout(off_board, tuple(_route(runs, access, off_board) for runs in entries))


# Lexicographic order is execution order: chunk index, then call index within it.
type _Position = tuple[int, int]


def _route(
    runs: tuple[Chunk, ...], access: Mapping[NodeId, Access], off_board: frozenset[OutputRef]
) -> Routes:
    if not off_board:
        return Routes(runs, off_board, {})
    first: dict[OutputRef, _Position] = {}
    last: dict[OutputRef, _Position] = {}
    for i, run in enumerate(runs):
        for j, call in enumerate(run.calls):
            action = access[call]
            pos = (i, j)
            # Even a dead store can clobber another value's live slot.
            for value in chain(action.reads, action.writes):
                if value in off_board:
                    first.setdefault(value, pos)
                    last[value] = pos

    local = frozenset(v for v in first if first[v][0] == last[v][0])
    crossing = [v for v in first if v not in local]
    crossing.sort(key=lambda v: (first[v], last[v], v.node_id, v.port))
    active: list[tuple[_Position, int]] = []
    free: list[int] = []
    slots: dict[OutputRef, int] = {}
    for value in crossing:
        # Skipped frames remove calls but never reorder them. Intervals are closed:
        # a last input read and a first output write in one call must not alias.
        while active and active[0][0] < first[value]:
            _, slot = heappop(active)
            heappush(free, slot)
        slot = heappop(free) if free else len(active)
        slots[value] = slot
        heappush(active, (last[value], slot))
    return Routes(runs, local, slots)
