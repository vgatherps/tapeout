"""Storage decisions for runtime plans sharing a board."""

from collections.abc import Iterator
from random import Random

import pytest

from tapeout.emit.storage import Access, Chunk, chunks, plan_storage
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


def call(i: int) -> NodeItem:
    return NodeItem(NodeId(i))


def frame(event: int, *items: ExecutionItem) -> ExecutionFrame:
    return ExecutionFrame(EventId(event), items)


def plan(*items: ExecutionItem) -> ExecutionPlan:
    return ExecutionPlan(items, {}, {}, frozenset())


cut = CutContinuation()
a = OutputRef(0, "a")
b = OutputRef(0, "b")
c = OutputRef(1, "a")


def test_chunks_preserve_nesting_across_cuts_and_skip_empty_runs() -> None:
    schedule = plan(
        cut,
        call(1),
        call(2),
        frame(7, call(3), frame(8, cut, call(4), cut, cut, call(5)), call(6)),
        call(7),
        frame(9),
        call(8),
        cut,
    )
    e, f = EventId(7), EventId(8)
    assert chunks(schedule) == (
        Chunk((NodeId(1), NodeId(2)), ()),
        Chunk((NodeId(3),), (e,)),
        Chunk((NodeId(4),), (e, f)),
        Chunk((NodeId(5),), (e, f)),
        Chunk((NodeId(6),), (e,)),
        Chunk((NodeId(7),), ()),
        Chunk((NodeId(8),), ()),
    )


def test_deep_frames_are_iterative() -> None:
    item: ExecutionItem = call(0)
    events = tuple(map(EventId, range(2000)))
    for event in reversed(events):
        item = frame(event, item)
    assert chunks(plan(item)) == (Chunk((NodeId(0),), events),)


def test_missing_access_is_not_an_empty_synthetic_call() -> None:
    with pytest.raises(KeyError, match="42"):
        plan_storage([plan(call(42))], {}, [])


@pytest.mark.parametrize(
    "schedule",
    [
        plan(frame(7, call(1)), call(2)),  # skipped write, root read
        plan(frame(7, frame(8, call(1))), frame(8, call(2))),  # missing outer guard
        plan(call(2), call(1)),  # late writer
        plan(call(3)),  # same-call write is not earlier
        plan(call(2)),  # group holding the reader alone
    ],
)
def test_one_uncovered_read_pins_every_entry(schedule: ExecutionPlan) -> None:
    access = {
        NodeId(1): Access(writes=(a,)),
        NodeId(2): Access(reads=(a,)),
        NodeId(3): Access(reads=(a,), writes=(a,)),
    }
    layout = plan_storage([plan(call(1), cut, call(2)), schedule], access, [a])
    assert not layout.off_board
    assert all(not entry.local and not entry.slots for entry in layout.entries)


def test_reopened_frame_covers_nested_reader_despite_another_optional_writer() -> None:
    schedule = plan(frame(7, call(1)), frame(9, call(2)), frame(8, frame(7, call(3))))
    access = {
        NodeId(1): Access(writes=(a,)),
        NodeId(2): Access(writes=(a, b)),
        NodeId(3): Access(reads=(a, b)),
    }
    layout = plan_storage([schedule], access, [a, b])
    assert layout.off_board == {a}
    assert layout.entries[0].slots == {a: 0}


def test_entry_specific_locals_slots_and_absence() -> None:
    access = {
        NodeId(1): Access(writes=(a, b, c)),
        NodeId(2): Access(reads=(a, c)),
        NodeId(3): Access(),
    }
    plans = [plan(call(1), call(2)), plan(call(1), cut, call(2)), plan(call(1)), plan(call(3))]
    layout = plan_storage(plans, access, [a, b])  # b never read, c pinned by caller
    assert layout.off_board == {a}
    local, split, writer, absent = layout.entries
    assert local.local == {a} and not local.slots
    assert split.slots == {a: 0} and not split.local
    assert writer.local == {a} and not writer.slots
    assert not absent.local and not absent.slots


def test_closed_intervals_and_lowest_free_slot_per_entry() -> None:
    access = {
        NodeId(1): Access(writes=(a,)),
        NodeId(2): Access(reads=(a,), writes=(b,)),
        NodeId(3): Access(reads=(b,)),
        NodeId(4): Access(writes=(c,)),
        NodeId(5): Access(reads=(c,)),
    }
    first = plan(call(1), cut, call(2), cut, call(3), call(4), cut, call(5))
    second = plan(call(4), call(1), cut, call(2), cut, call(3), call(5))
    one, two = plan_storage([first, second], access, [c, b, a]).entries
    assert one.slots == {a: 0, b: 1, c: 0}
    assert two.slots == {c: 0, a: 1, b: 2}


def test_dead_store_after_last_read_extends_lifetime() -> None:
    access = {
        NodeId(1): Access(writes=(a,)),
        NodeId(2): Access(reads=(a,)),
        NodeId(3): Access(writes=(b,)),
        NodeId(4): Access(writes=(a,)),
        NodeId(5): Access(reads=(b,)),
    }
    schedule = plan(call(1), cut, call(2), call(3), cut, call(4), call(5))
    write_only = plan(call(1), call(3), cut, call(4), call(5))
    for entry in plan_storage([schedule, write_only], access, [a, b]).entries:
        assert entry.slots == {a: 0, b: 1}


def _executed(items: tuple[ExecutionItem, ...], mask: int) -> Iterator[NodeId]:
    for item in items:
        if isinstance(item, NodeItem):
            yield item.node_id
        elif isinstance(item, ExecutionFrame) and mask & (1 << item.event_id):
            yield from _executed(item.items, mask)


def test_random_guarded_updates_match_persistent_write_stamps() -> None:
    rng = Random(823)
    values = [OutputRef(i, "out") for i in range(8)]
    for _ in range(30):
        items: list[ExecutionItem] = []
        access: dict[NodeId, Access] = {}
        for i, value in enumerate(values):
            # Interleave new lifetimes with optional overwrites of earlier values.
            start = len(access)
            write = call(start)
            items.append(frame(rng.randrange(3), write) if rng.randrange(2) else write)
            access[NodeId(start)] = Access(writes=(value,))
            previous = values[rng.randrange(i + 1)]
            if rng.randrange(3):
                items.append(frame(rng.randrange(3), call(start + 1)))
                access[NodeId(start + 1)] = Access(writes=(previous,))
            if rng.randrange(2):
                items.append(cut)
            reader = len(access)
            read = call(reader)
            items.append(frame(rng.randrange(3), read) if rng.randrange(2) else read)
            access[NodeId(reader)] = Access(reads=(previous, value))

        schedule = plan(*items)
        layout = plan_storage([schedule], access, values)
        entry = layout.entries[0]
        board = dict.fromkeys(values, -1)
        persistent = board.copy()
        for mask in range(8):
            expected: list[int] = []
            for node in _executed(schedule.root, mask):
                expected.extend(board[v] for v in access[node].reads)
                for value in access[node].writes:
                    board[value] = mask * len(access) + node

            actual = []
            scratch: dict[int, int] = {}
            for run in entry.chunks:
                if not all(mask & (1 << event) for event in run.guards):
                    continue
                local: dict[OutputRef, int] = {}
                for node in run.calls:
                    for value in access[node].reads:
                        if value in entry.local:
                            actual.append(local[value])
                        elif value in entry.slots:
                            actual.append(scratch[entry.slots[value]])
                        else:
                            actual.append(persistent[value])
                    for value in access[node].writes:
                        stamp = mask * len(access) + node
                        if value in entry.local:
                            local[value] = stamp
                        elif value in entry.slots:
                            scratch[entry.slots[value]] = stamp
                        else:
                            persistent[value] = stamp
            assert actual == expected
