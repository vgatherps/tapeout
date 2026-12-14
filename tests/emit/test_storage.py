"""Storage decisions for runtime plans sharing a board."""

from collections.abc import Iterator, Mapping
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


def _executed(schedule: ExecutionPlan, fired: set[EventId]) -> Iterator[NodeId]:
    """Interpret the original tree, including synthetic markers and empty frames."""
    todo = list(reversed(schedule.root))
    while todo:
        item = todo.pop()
        if isinstance(item, NodeItem):
            yield item.node_id
        elif isinstance(item, ExecutionFrame) and item.event_id in fired:
            todo.extend(reversed(item.items))


def _taken(runs: tuple[Chunk, ...], fired: set[EventId]) -> Iterator[Chunk]:
    index: int | None = 0 if runs else None
    while index is not None:
        run = runs[index]
        yield run
        taken = run.event is None or run.event in fired
        target = run.next if taken else run.skip
        assert target is None or target > index
        index = target


def test_continuations_preserve_cuts_and_prune_empty_frames_before_splitting() -> None:
    schedule = plan(
        cut,
        call(1),
        frame(3, cut, frame(2, call(9))),
        call(2),
        frame(0, call(3), frame(1, cut, call(4), cut, cut, call(5)), call(6)),
        call(7),
        frame(2),
        call(8),
        cut,
    )
    access: dict[NodeId, Access | None] = dict.fromkeys(schedule.all_nodes(), Access())
    access[NodeId(9)] = None
    assert chunks(schedule, access) == (
        Chunk((NodeId(1), NodeId(2)), 1, EventId(0), 5),
        Chunk((NodeId(3),), 2, EventId(1), 4),
        Chunk((NodeId(4),), 3),
        Chunk((NodeId(5),), 4),
        Chunk((NodeId(6),), 5),
        Chunk((NodeId(7), NodeId(8)), None),
    )
    assert not chunks(plan(cut, frame(1, call(9)), cut), access)


def test_leading_adjacent_and_reopened_tests_match_tree_on_every_mask() -> None:
    schedule = plan(
        frame(0, frame(1, call(0)), call(1)),
        frame(2, call(2), cut, call(3)),
        frame(0, call(4)),
        frame(1, cut, call(5)),
        frame(2),
        call(6),
        frame(1, frame(2, call(7))),
    )
    access: dict[NodeId, Access | None] = dict.fromkeys(schedule.all_nodes(), Access())
    access[NodeId(5)] = None
    runs = chunks(schedule, access)
    for mask in range(8):
        fired = {EventId(i) for i in range(3) if mask & (1 << i)}
        expected = [node for node in _executed(schedule, fired) if access[node] is not None]
        assert [node for run in _taken(runs, fired) for node in run.calls] == expected


def test_deep_frames_are_iterative() -> None:
    item: ExecutionItem = call(0)
    for event in reversed(range(2000)):
        item = frame(event, item)
    schedule = plan(item, call(1))
    access = {NodeId(0): Access(writes=(a,)), NodeId(1): Access(reads=(a,))}
    layout = plan_storage([schedule], access, {a: "f64"})
    assert not layout.off_board
    runs = layout.entries[0].chunks
    all_fired = set(map(EventId, range(2000)))
    for fired in (set[EventId](), all_fired, all_fired - {EventId(1000)}):
        actual = [node for run in _taken(runs, fired) for node in run.calls]
        assert actual == list(_executed(schedule, fired))


def test_missing_access_is_not_an_empty_synthetic_call() -> None:
    with pytest.raises(KeyError, match="42"):
        plan_storage([plan(frame(1, call(42)))], {}, {})


@pytest.mark.parametrize(
    "schedule",
    [
        plan(frame(7, call(1)), call(2)),  # skipped write, root read
        plan(frame(7, frame(8, call(1))), frame(8, call(2))),  # missing outer guard
        plan(call(2), call(1)),  # late writer
        plan(call(3)),  # same-call write is not earlier
        plan(call(1), cut, call(3)),  # replacing the object would invalidate the input
        plan(call(2)),  # group holding the reader alone
    ],
)
def test_one_uncovered_read_pins_every_entry(schedule: ExecutionPlan) -> None:
    access = {
        NodeId(1): Access(writes=(a,)),
        NodeId(2): Access(reads=(a,)),
        NodeId(3): Access(reads=(a,), writes=(a,)),
    }
    layout = plan_storage([plan(call(1), cut, call(2)), schedule], access, {a: "f64"})
    assert not layout.off_board
    assert all(not entry.slots and not entry.typed_slots for entry in layout.entries)


def test_transitive_implication_uses_all_physical_writers_not_the_join() -> None:
    # Both writers of 3 are enclosed by 0 but have unrelated innermost tests.
    # Event 4 therefore guarantees 0, not 1 or 2, even outside those frames.
    schedule = ExecutionPlan(
        (
            frame(0, call(1), frame(1, call(2)), frame(2, call(3))),
            call(4),
            frame(3, call(5)),
            frame(4, call(6)),
        ),
        {}, {EventId(3): NodeId(4), EventId(4): NodeId(5)}, frozenset(),
    )
    access = {
        NodeId(1): Access(writes=(a,)),
        NodeId(2): Access(writes=(b,), triggers=(EventId(3),)),
        NodeId(3): Access(writes=(c,), triggers=(EventId(3),)),
        NodeId(4): None,
        NodeId(5): Access(triggers=(EventId(4),)),
        NodeId(6): Access(reads=(a, b, c)),
    }
    layout = plan_storage([schedule], access, {a: "f64", b: "f64", c: "f64"})
    assert layout.off_board == {a}
    slots = layout.entries[0].slots
    assert slots[NodeId(1), a] == slots[NodeId(6), a]


def test_alternative_trigger_writers_each_overwrite_the_payload() -> None:
    schedule = plan(call(0), frame(0, call(1)), frame(1, call(2)), frame(2, call(3), call(4)))
    writers = Access(writes=(a,), triggers=(EventId(2),))
    access = {
        NodeId(0): Access(writes=(a,)),
        NodeId(1): writers,
        NodeId(2): writers,
        NodeId(3): Access(reads=(a, a)),
        NodeId(4): Access(reads=(a,)),
    }
    for entry in (schedule, plan(*schedule.root[1:])):
        layout = plan_storage([entry], access, {a: "f64"})
        assert layout.off_board == {a}
        slots = layout.entries[0].slots
        assert (NodeId(0), a) not in slots  # overwritten on every path to a read
        assert len({slots[NodeId(i), a] for i in range(1, 5)}) == 1
        _compare_updates([entry], access, {a: "f64"})


def test_deep_trigger_chain_implies_its_first_writer() -> None:
    depth = 2000
    access = {NodeId(depth): Access(reads=(a,))}
    nested: ExecutionItem = call(depth)
    for i in reversed(range(depth)):
        nested = frame(i, call(i), nested)
        access[NodeId(i)] = Access(writes=(a,) if i == 0 else (), triggers=(EventId(i + 1),))
    schedule = plan(nested, frame(depth, call(depth + 1)))
    access[NodeId(depth + 1)] = Access(reads=(a,))
    layout = plan_storage([schedule], access, {a: "f64"})
    assert layout.off_board == {a}
    assert layout.entries[0].slots[NodeId(0), a] == layout.entries[0].slots[NodeId(depth + 1), a]


def test_independent_trigger_writer_can_fire_without_linked_payload() -> None:
    # The nominal producer sits under A. B can still fire the physical flag.
    access = {
        NodeId(1): Access(writes=(a,), triggers=(EventId(2),)),
        NodeId(2): Access(triggers=(EventId(2),)),
        NodeId(3): None,
        NodeId(4): Access(reads=(a,)),
    }
    schedule = ExecutionPlan(
        (frame(0, call(1)), frame(1, call(2)), frame(0, call(3)), frame(2, call(4))),
        {}, {EventId(2): NodeId(3)}, frozenset({EventId(0), EventId(1)}),
    )
    assert not plan_storage([schedule], access, {a: "f64"}).off_board
    # A writer in a different entry cannot prove anything here, nor can the marker.
    absent = plan(frame(0, call(5), call(3)), frame(2, call(4)))
    access[NodeId(5)] = Access(writes=(a,))
    only_a = plan(frame(0, call(1)), frame(2, call(4)))
    assert plan_storage([only_a], access, {a: "f64"}).off_board == {a}
    assert not plan_storage([only_a, absent], access, {a: "f64"}).off_board


def test_write_only_and_construction_only_values_need_no_board_or_scratch() -> None:
    construction = OutputRef(2, "init")
    access = {
        NodeId(1): Access(writes=(a, b, c)),
        NodeId(2): Access(reads=(a, c)),
        NodeId(3): Access(),
    }
    plans = [plan(call(1), call(2)), plan(call(1), cut, call(2)), plan(call(1)), plan(call(3))]
    layout = plan_storage(plans, access, {a: "f64", b: "f64", construction: "f64"})
    assert layout.off_board == {a, b, construction}  # c escapes
    local, split, writer, absent = layout.entries
    assert not local.slots and not writer.slots and not absent.slots
    assert set(split.slots) == {(NodeId(1), a), (NodeId(2), a)}


def test_killing_overwrite_splits_lifetimes_but_optional_writers_share_a_slot() -> None:
    access = {
        NodeId(1): Access(writes=(a,)),
        NodeId(2): Access(reads=(a,)),
        NodeId(3): Access(writes=(b,)),
        NodeId(4): Access(writes=(a,)),
        NodeId(5): Access(reads=(b,)),
        NodeId(6): Access(writes=(a,)),
        NodeId(7): Access(writes=(a,)),
        NodeId(8): Access(reads=(a,)),
    }
    schedule = plan(
        call(1), cut, call(2), call(3), cut, frame(0, call(4)), call(5),
        frame(1, call(6)), frame(0, call(7)), frame(1, call(8)),
    )
    entry, = plan_storage([schedule], access, {a: "f64", b: "f64"}).entries
    assert (NodeId(4), a) not in entry.slots  # dead sink, cannot clobber b
    assert entry.slots[NodeId(1), a] == entry.slots[NodeId(3), b] == entry.slots[NodeId(6), a]
    assert entry.slots[NodeId(6), a] == entry.slots[NodeId(7), a] == entry.slots[NodeId(8), a]


def test_second_definition_can_use_a_different_slot_for_the_same_root() -> None:
    access = {
        NodeId(1): Access(writes=(a,)),
        NodeId(2): Access(reads=(a,)),
        NodeId(3): Access(writes=(b,)),
        NodeId(4): Access(writes=(a,)),
        NodeId(5): Access(reads=(a, b)),
    }
    schedule = plan(call(1), cut, call(2), call(3), cut, call(4), cut, call(5))
    types = {a: "f64", b: "f64"}
    entry, = plan_storage([schedule], access, types).entries
    assert entry.slots[NodeId(1), a] == entry.slots[NodeId(3), b]
    assert entry.slots[NodeId(1), a] != entry.slots[NodeId(4), a]
    _compare_updates([schedule], access, types)


def test_overwrite_guaranteed_only_when_writer_and_reader_both_run() -> None:
    access = {
        NodeId(1): Access(writes=(a,)),
        NodeId(2): Access(writes=(a,)),
        NodeId(3): Access(writes=(a,)),
        NodeId(4): Access(reads=(a,)),
    }
    schedule = plan(call(1), frame(0, call(2)), frame(0, frame(1, call(3))), frame(1, call(4)))
    entry, = plan_storage([schedule], access, {a: "f64"}).entries
    assert (NodeId(2), a) not in entry.slots
    assert entry.slots[NodeId(1), a] == entry.slots[NodeId(3), a] == entry.slots[NodeId(4), a]
    _compare_updates([schedule], access, {a: "f64"})


def test_mixed_and_type_grouped_slots_keep_same_call_inputs_and_outputs_distinct() -> None:
    # Big [0,2], double [1,3], double [3,5], Big [4,6]. Mixed coloring alone
    # would give both slots the footprint of Big. Grouping needs only one Big.
    d = OutputRef(2, "big")
    access = {
        NodeId(0): Access(writes=(a,)),
        NodeId(1): Access(writes=(b,)),
        NodeId(2): Access(reads=(a,)),
        NodeId(3): Access(reads=(b,), writes=(c,)),
        NodeId(4): Access(writes=(d,)),
        NodeId(5): Access(reads=(c,)),
        NodeId(6): Access(reads=(d,)),
    }
    overlap = plan(call(0), call(1), cut, call(2), call(3), call(4), cut, call(5), call(6))
    disjoint = plan(call(0), cut, call(2), call(1), cut, call(3))
    first, second = plan_storage(
        [overlap, disjoint], access, {a: "Big", b: "f64", c: "f64", d: "Big"},
    ).entries
    assert first.slots.keys() == first.typed_slots.keys()
    for slots in (first.slots, first.typed_slots):
        assert slots[NodeId(3), b] != slots[NodeId(3), c]
    assert first.slots[NodeId(0), a] != first.slots[NodeId(4), d]
    assert first.typed_slots[NodeId(0), a] == first.typed_slots[NodeId(4), d]
    assert second.slots[NodeId(0), a] == second.slots[NodeId(1), b]
    assert second.typed_slots[NodeId(0), a] != second.typed_slots[NodeId(1), b]
    _compare_updates([overlap, disjoint], access, {a: "Big", b: "f64", c: "f64", d: "Big"})


def _compare_updates(
    schedules: list[ExecutionPlan], access: Mapping[NodeId, Access], types: dict[OutputRef, str],
) -> None:
    layout = plan_storage(schedules, access, types)
    internal = {e for action in access.values() for e in action.triggers}
    for typed in (False, True):
        board = dict.fromkeys(types, -1)
        persistent = board.copy()
        for mask in range(8):
            for group, schedule in enumerate(schedules):
                entry = layout.entries[group]
                slots = entry.typed_slots if typed else entry.slots
                expected: list[int] = []
                external = {EventId(i) for i in range(3) if mask & (1 << i)} - internal
                fired = external.copy()
                for node in _executed(schedule, fired):
                    fired.update(access[node].triggers)
                    expected.extend(board[v] for v in access[node].reads)
                    for value in access[node].writes:
                        board[value] = mask * len(access) + node

                actual = []
                scratch: dict[int, int] = {}
                fired = external.copy()
                for run in _taken(entry.chunks, fired):
                    local: dict[OutputRef, int] = {}
                    for node in run.calls:
                        fired.update(access[node].triggers)
                        for value in access[node].reads:
                            if value not in layout.off_board:
                                actual.append(persistent[value])
                            elif (node, value) in slots:
                                actual.append(scratch[slots[node, value]])
                            else:
                                actual.append(local[value])
                        for value in access[node].writes:
                            stamp = mask * len(access) + node
                            if value not in layout.off_board:
                                persistent[value] = stamp
                            elif (node, value) in slots:
                                scratch[slots[node, value]] = stamp
                            else:
                                local[value] = stamp
                assert actual == expected


def test_random_guarded_updates_match_persistent_write_stamps() -> None:
    rng = Random(823)
    values = [OutputRef(i, "out") for i in range(8)]
    types = {value: "f64" if i % 2 else "point" for i, value in enumerate(values)}
    for _ in range(30):
        schedules = []
        access: dict[NodeId, Access] = {}
        for _group in range(2):
            items: list[ExecutionItem] = []
            for i, value in enumerate(values):
                start = len(access)
                write = call(start)
                items.append(frame(rng.randrange(3), write) if rng.randrange(2) else write)
                trigger = EventId(i + 3)
                access[NodeId(start)] = Access(writes=(value,), triggers=(trigger,))
                previous = values[rng.randrange(i + 1)]
                if rng.randrange(3):
                    items.append(frame(rng.randrange(3), call(start + 1)))
                    access[NodeId(start + 1)] = Access(writes=(previous,))
                if rng.randrange(2):
                    items.append(cut)
                reader = len(access)
                read = call(reader)
                if rng.randrange(2):
                    read_guard = frame(trigger, read)
                    if rng.randrange(2):
                        read_guard = frame(rng.randrange(3), read_guard)
                    items.append(read_guard)
                else:
                    items.append(read)
                access[NodeId(reader)] = Access(reads=(previous, value))
            schedules.append(plan(*items))
        _compare_updates(schedules, access, types)
