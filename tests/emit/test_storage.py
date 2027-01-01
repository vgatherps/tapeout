"""Storage decisions for runtime plans sharing a board."""

from collections.abc import Iterator, Mapping, MutableMapping
from random import Random
from typing import cast

import pytest

from tapeout.emit.storage import Access, Chunk, TensorSlot, chunks, plan_storage, walk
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


def _taken(runs: tuple[Chunk, ...], fired: set[EventId]) -> Iterator[tuple[int, NodeId]]:
    enabled = [True]
    for index, item in walk(runs):
        if isinstance(item, NodeItem):
            if enabled[-1]:
                yield index, item.node_id
        elif item is None:
            enabled.pop()
        else:
            enabled.append(enabled[-1] and item in fired)


def test_cuts_split_real_calls_but_not_empty_frames() -> None:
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
    runs = chunks(schedule, access)
    taken = list(_taken(runs, {EventId(0), EventId(1)}))
    assert [node for _, node in taken] == list(range(1, 9))
    owners = {node: index for index, node in taken}
    assert owners[NodeId(1)] == owners[NodeId(2)]
    assert owners[NodeId(4)] != owners[NodeId(5)]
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
        assert [node for _, node in _taken(runs, fired)] == expected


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
        actual = [node for _, node in _taken(runs, fired)]
        assert actual == list(_executed(schedule, fired))


def test_missing_access_is_not_an_empty_synthetic_call() -> None:
    with pytest.raises(KeyError, match="42"):
        plan_storage([plan(frame(1, call(42)))], {}, {})


def test_unknown_item_is_not_a_cut() -> None:
    with pytest.raises(TypeError, match="Unknown execution item"):
        chunks(plan(cast(ExecutionItem, object())), {})


def test_trigger_preconditions_hold_even_without_candidates() -> None:
    access = {NodeId(0): Access(triggers=(EventId(7),)), NodeId(1): Access()}
    external = ExecutionPlan((call(0),), {}, {}, frozenset({EventId(7)}))
    with pytest.raises(ValueError, match="external event 7"):
        plan_storage([external], access, {})
    with pytest.raises(ValueError, match="event 7 after"):
        plan_storage([plan(frame(7, call(1)), call(0))], access, {})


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
    assert not layout.entries[0].slots


def test_multiple_trigger_writers_do_not_make_a_shared_payload_ephemeral() -> None:
    schedule = plan(frame(0, call(1)), frame(1, call(2)), frame(2, call(3)))
    writers = Access(writes=(a,), triggers=(EventId(2),))
    access = {NodeId(1): writers, NodeId(2): writers, NodeId(3): Access(reads=(a, a))}
    layout = plan_storage([schedule], access, {a: "f64"})
    assert not layout.off_board
    _compare_updates([schedule], access, {a: "f64"})


def test_sparse_reopened_event_reuses_its_guard() -> None:
    event = 10**12
    schedule = plan(frame(event, call(0)), frame(event, call(1)))
    access = {NodeId(0): Access(writes=(a,)), NodeId(1): Access(reads=(a,))}
    layout = plan_storage([schedule], access, {a: "f64"})
    assert layout.off_board == {a}
    assert not layout.entries[0].slots


def test_values_live_across_a_split_frame_do_not_alias_its_scratch() -> None:
    schedule = plan(call(0), frame(1, call(1), cut, call(2)), call(3))
    access = {
        NodeId(0): Access(writes=(a, b)),
        NodeId(1): Access(reads=(a,), writes=(c,)),
        NodeId(2): Access(reads=(c,)),
        NodeId(3): Access(reads=(a, b)),
    }
    kinds = dict.fromkeys((a, b, c), "f64")
    layout = plan_storage([schedule], access, kinds)
    assert layout.off_board == {a, b, c}
    slots = layout.entries[0].slots
    assert slots.keys() == {a, b, c}
    assert len(set(slots.values())) == 3
    _compare_updates([schedule], access, kinds)


def test_many_short_frames_split_without_losing_a_live_input() -> None:
    schedule = plan(call(0), *(frame(i % 3, call(i)) for i in range(1, 201)), cut, call(201))
    access = {NodeId(i): Access(reads=(a,)) for i in range(1, 202)}
    access[NodeId(0)] = Access(writes=(a,))
    layout = plan_storage([schedule], access, {a: "f64"})
    assert layout.entries[0].slots.keys() == {a}
    _compare_updates([schedule], access, {a: "f64"})


def test_sibling_guards_imply_the_shared_tick_but_not_each_other() -> None:
    values = [OutputRef(i, "value") for i in range(128)]
    tick = OutputRef(0, "tick")
    access: dict[NodeId, Access | None] = {
        NodeId(0): Access(writes=(tick,), triggers=tuple(EventId(i) for i in range(len(values))))
    }
    frames = [frame(1000, call(0))]
    for i, value in enumerate(values):
        writer = 2 * i + 1
        access[NodeId(writer)] = Access(writes=(value,))
        access[NodeId(writer + 1)] = Access(reads=(tick, value, values[0]))
        frames.append(frame(i, call(writer), cut, call(writer + 1)))
    layout = plan_storage([plan(*frames)], access, dict.fromkeys([tick, *values], "f64"))
    assert layout.off_board == {tick, *values[1:]}
    assert layout.entries[0].slots.keys() == layout.off_board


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
    assert layout.entries[0].slots.keys() == {a}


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
    absent = plan(frame(0, call(3)), frame(2, call(4)))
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
    assert split.slots.keys() == {a}
    assert split.slots is split.typed_slots


def test_scratch_groups_tensors_by_element_and_length() -> None:
    d = OutputRef(2, "out")
    access = {
        NodeId(0): Access(writes=(a,)),
        NodeId(1): Access(writes=(b,)),
        NodeId(2): Access(writes=(c,)),
        NodeId(3): Access(writes=(d,)),
    }
    kinds = {
        a: TensorSlot("f64", 65, arithmetic=True), b: TensorSlot("f64", 66, arithmetic=True),
        c: TensorSlot("f32", 65, arithmetic=True), d: TensorSlot("f64", 65, arithmetic=True),
    }
    schedule = plan(call(0), call(1), call(2), call(3))
    (route,) = plan_storage([schedule], access, kinds).entries
    assert len(set(route.slots.values())) == 1
    assert len(set(route.typed_slots.values())) == 3
    assert route.typed_slots[a] == route.typed_slots[d]


def test_distinct_writers_across_entries_pin_even_dead_results() -> None:
    access = {
        NodeId(0): Access(writes=(a, b)),
        NodeId(1): Access(writes=(a, b)),
        NodeId(2): Access(reads=(a,)),
    }
    plans = [plan(call(0), cut, call(2)), plan(call(1), cut, call(2))]
    layout = plan_storage(plans, access, {a: "f64", b: "f64"})
    assert not layout.off_board
    assert all(not entry.slots for entry in layout.entries)


def test_shared_writer_has_one_lifetime_per_entry() -> None:
    access = {
        NodeId(0): Access(writes=(a,), triggers=(EventId(3),)),
        NodeId(1): Access(reads=(a, a)),
        NodeId(2): Access(writes=(a,)),  # Not scheduled.
    }
    plans = [plan(), plan(call(0), call(1)), plan(frame(0, call(0)), cut, frame(3, call(1)))]
    layout = plan_storage(plans, access, {a: "f64"})
    empty, local, split = layout.entries
    assert not empty.chunks and not empty.slots and not local.slots
    assert split.slots.keys() == {a}
    _compare_updates(plans, access, {a: "f64"})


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
    assert first.slots.keys() == first.typed_slots.keys() == {a, b, c, d}
    for slots in (first.slots, first.typed_slots):
        assert slots[b] != slots[c]
        with pytest.raises(TypeError):
            cast(MutableMapping[OutputRef, int], slots)[a] = 99
    assert first.slots[a] != first.slots[d]
    assert first.typed_slots[a] == first.typed_slots[d]
    assert second.slots[a] == second.slots[b]
    assert second.typed_slots[a] != second.typed_slots[b]
    _compare_updates([overlap, disjoint], access, {a: "Big", b: "f64", c: "f64", d: "Big"})


def _compare_updates(
    schedules: list[ExecutionPlan], access: Mapping[NodeId, Access], types: dict[OutputRef, str],
) -> None:
    layout = plan_storage(schedules, access, types)
    internal = {e for action in access.values() for e in action.triggers}
    for typed in (False, True):
        rng = Random(727)
        board = dict.fromkeys(types, -1)
        persistent = board.copy()
        for mask in range(16):
            for group, schedule in enumerate(schedules):
                # Try every input mask with all triggers firing, then allow each
                # writer to return without firing. Both interpreters see the same choices.
                emitted = {
                    node: [e for e in action.triggers if mask < 8 or rng.randrange(2)]
                    for node, action in access.items()
                }
                base = (mask * len(schedules) + group) * len(access)
                entry = layout.entries[group]
                slots = entry.typed_slots if typed else entry.slots
                expected: list[int] = []
                external = {EventId(i) for i in range(3) if mask & (1 << i)} - internal
                fired = external.copy()
                for node in _executed(schedule, fired):
                    fired.update(emitted[node])
                    expected.extend(board[v] for v in access[node].reads)
                    for value in access[node].writes:
                        board[value] = base + node

                actual = []
                scratch: dict[int, int] = {}
                fired = external.copy()
                local: dict[tuple[int, OutputRef], int] = {}
                for index, node in _taken(entry.chunks, fired):
                    fired.update(emitted[node])
                    for value in access[node].reads:
                        if value not in layout.off_board:
                            actual.append(persistent[value])
                        elif value in slots:
                            actual.append(scratch[slots[value]])
                        else:
                            actual.append(local[index, value])
                    for value in access[node].writes:
                        stamp = base + node
                        if value not in layout.off_board:
                            persistent[value] = stamp
                        elif value in slots:
                            scratch[slots[value]] = stamp
                        else:
                            local[index, value] = stamp
                assert actual == expected


def test_random_guarded_updates_match_persistent_write_stamps() -> None:
    rng = Random(823)
    values = [OutputRef(i, "out") for i in range(8)]
    types = {value: "f64" if i % 2 else "point" for i, value in enumerate(values)}
    for _ in range(30):
        schedules = []
        access = {
            NodeId(i): Access(writes=(value,), triggers=(EventId(i + 3),))
            for i, value in enumerate(values)
        }
        for _group in range(2):
            items: list[ExecutionItem] = []
            for i, value in enumerate(values):
                write = call(i)
                items.append(frame(rng.randrange(3), write) if rng.randrange(2) else write)
                trigger = EventId(i + 3)
                previous = values[rng.randrange(i + 1)]
                if rng.randrange(3) == 0:
                    other = NodeId(len(access))
                    items.append(frame(rng.randrange(3), call(other)))
                    access[other] = Access(writes=(previous,), triggers=(trigger,))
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
