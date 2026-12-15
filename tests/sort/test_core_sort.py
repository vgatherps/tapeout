"""Tests for the core event-aware topological sort engine."""

from __future__ import annotations

import random
from collections import deque
from typing import Any

import pytest

from tapeout.sort import (
    CutContinuation,
    EventHandler,
    EventId,
    ExecutionClass,
    ExecutionGraph,
    ExecutionHints,
    FifoScheduler,
    NodeId,
    NodeItem,
    PlainNode,
    SortError,
    SortView,
    topological_sort,
    topological_sort_with_scheduler,
    validate_graph,
    validate_plan,
)
from tapeout.sort.engine import _sort_with_stats, _SortEngine
from tests.sort._helpers import GraphBuilder, e, edge, n, render

# ===== Pre-sort Graph Validation =====


def test_validate_graph_checks() -> None:
    # 1. Missing dependency
    g1 = ExecutionGraph()
    g1.add_node(n(1), [n(999)])
    with pytest.raises(SortError, match="non-existent node"):
        validate_graph(g1)

    # 2. Handler requires non-existent event
    g2 = ExecutionGraph()
    g2.add_node(n(1))
    g2.set_node_type(n(1), EventHandler(event=e(999)))
    with pytest.raises(SortError, match="non-existent event"):
        validate_graph(g2)

    # 3. Node triggers unknown event
    g3 = ExecutionGraph()
    g3.add_node(n(1))
    g3.set_node_type(n(1), PlainNode(triggered_events=(e(88),)))
    with pytest.raises(SortError, match="triggers unknown event"):
        validate_graph(g3)

    # 4. Event producer does not exist
    g4 = ExecutionGraph()
    g4.add_event(e(1), n(42))
    with pytest.raises(SortError, match="produced by non-existent node"):
        validate_graph(g4)

    # 5. Event producer does not trigger its event
    g5 = ExecutionGraph()
    g5.add_node(n(1))
    g5.add_event(e(1), n(1))
    with pytest.raises(SortError, match="does not trigger it"):
        validate_graph(g5)

    # 6. Event both external and internal
    g6 = (
        GraphBuilder()
        .external_event(3)
        .event_handler(2, 3)
        .node(1, [2])
        .event(3, 1)
        .build()
    )
    with pytest.raises(SortError, match="registered both as external and as produced"):
        topological_sort_with_scheduler(g6, FifoScheduler())

    # 7. Invalid ExecutionHints.weight: negative, bool, float, NaN, and str all raise SortError
    invalid_weights: list[Any] = [-1, True, False, 1.5, float("nan"), "1"]
    for bad_weight in invalid_weights:
        g_bad = ExecutionGraph()
        g_bad.add_node(n(1))
        g_bad.set_hints(n(1), ExecutionHints(weight=bad_weight))
        with pytest.raises(SortError, match="invalid weight"):
            validate_graph(g_bad)

    # 8. Unknown node keys in node_outputs or edge_consumers raise SortError
    g_out = ExecutionGraph()
    g_out.add_node(n(1))
    g_out.add_output_edge(n(999), edge(1))
    with pytest.raises(SortError, match="node_outputs is missing from nodes"):
        validate_graph(g_out)

    g_cons = ExecutionGraph()
    g_cons.add_node(n(1))
    g_cons.add_consumed_edge(n(999), edge(1))
    with pytest.raises(SortError, match="edge_consumers is missing from nodes"):
        validate_graph(g_cons)


# ===== Public API & Single-Use Engine Contract =====


def test_topological_sort_default_and_callable_scheduler_factory() -> None:
    g = GraphBuilder().node(1).node(2, [1]).node(3, [1]).build()
    plan_default = topological_sort(g)
    plan_factory = topological_sort_with_scheduler(g, FifoScheduler)
    plan_instance = topological_sort_with_scheduler(g, FifoScheduler())
    assert plan_default == plan_factory == plan_instance
    assert render(plan_default.root) == "N1 N2 N3"


def test_sort_engine_rejects_second_run() -> None:
    g = GraphBuilder().node(1).build()
    engine = _SortEngine(g)
    first = engine.run(FifoScheduler())
    assert render(first) == "N1"
    with pytest.raises(SortError, match="already been run"):
        engine.run(FifoScheduler())


def test_sort_view_exposes_minimal_read_only_surface() -> None:
    g = GraphBuilder().node(1).hints(1, ExecutionHints.inline()).build()
    observed: list[tuple[ExecutionClass, int, bool, int]] = []

    class _InspectingFifo(FifoScheduler):
        def add_ready(self, nodes: list[NodeId], view: SortView) -> None:
            for nid in nodes:
                observed.append(
                    (
                        view.execution_class(nid),
                        view.weight(nid),
                        view.materializes(nid),
                        view.cut_epoch(),
                    )
                )
            super().add_ready(nodes, view)

    topological_sort_with_scheduler(g, _InspectingFifo())
    assert observed == [(ExecutionClass.INLINE, 1, True, 0)]


# ===== Basic DAGs & Cycles =====


def test_empty_single_chain_diamond_and_duplicate_deps() -> None:
    empty = GraphBuilder().sort()
    assert empty.root == ()

    # Duplicate dependencies on the same edge must be deduplicated cleanly.
    plan = (
        GraphBuilder()
        .node(1)
        .node(2, [1, 1, 1])
        .node(3, [1, 2, 2])
        .sort()
    )
    assert render(plan.root) == "N1 N2 N3"


def test_cycle_and_self_loop_detection() -> None:
    with pytest.raises(SortError, match="Cannot make progress"):
        GraphBuilder().node(1, [2]).node(2, [1]).sort()

    with pytest.raises(SortError, match="Cannot make progress"):
        GraphBuilder().node(1, [1]).sort()


# ===== External, Internal, Nested & Split Frames =====


def test_ready_external_frames_open_in_ascending_event_id() -> None:
    plan = (
        GraphBuilder()
        .external_event(3)
        .external_event(1)
        .external_event(2)
        .event_handler(10, 3)
        .event_handler(20, 1)
        .event_handler(30, 2)
        .sort()
    )
    assert [f.event_id for f in plan.root_frames()] == [e(1), e(2), e(3)]
    assert render(plan.root) == "E1{N20} E2{N30} E3{N10}"


def test_internal_event_chain_deep_nesting_10_levels() -> None:
    depth = 10
    b = GraphBuilder().external_event(1)
    for i in range(1, depth):
        b.event_handler(i, i).event(i + 1, i)
    b.event_handler(depth, depth)

    plan = b.sort()
    expected = f"E{depth}{{N{depth}}}"
    for i in range(depth - 1, 0, -1):
        expected = f"E{i}{{N{i} {expected}}}"
    assert render(plan.root) == expected


def test_split_frame_reentry_and_no_explicit_cut_on_legitimate_exit() -> None:
    plan = (
        GraphBuilder()
        .node(1)
        .event(1, 1)
        .event_handler(2, 1)
        .node(3, [1, 2])
        .event_handler(4, 1, [3])
        .sort()
    )
    assert render(plan.root) == "N1 E1{N2} N3 E1{N4}"
    assert not any(isinstance(item, CutContinuation) for item in plan.root)


def test_nested_frame_handler_becomes_ready_after_child() -> None:
    plan = (
        GraphBuilder()
        .external_event(1)
        .event_handler(1, 1)
        .event(2, 1)
        .event_handler(2, 2)
        .event_handler(3, 1, [2])
        .sort()
    )
    assert render(plan.root) == "E1{N1 E2{N2} N3}"


# ===== Plain-Call Subsumption, LCA & Held Plain Calls =====


def _shared_event_graph(call_3_depends_on_6: bool) -> ExecutionGraph:
    b = (
        GraphBuilder()
        .external_event(1)
        .external_event(2)
        .event_handler(1, 1)
        .event(3, 1)
        .event_handler(2, 2)
        .event_handler(4, 3, [2])
        .event_handler(6, 1, [4])
    )
    if call_3_depends_on_6:
        b.event_handler(3, 3, [6])
    else:
        b.event_handler(3, 3)
    return b.node(5, [3, 4]).build()


def test_plain_call_runs_under_shared_event_both_orders() -> None:
    p1 = topological_sort_with_scheduler(_shared_event_graph(True), FifoScheduler())
    assert render(p1.root) == "E1{N1} E2{N2} E3{N4} E1{N6 E3{N3 N5}}"

    p2 = topological_sort_with_scheduler(_shared_event_graph(False), FifoScheduler())
    assert render(p2.root) == "E1{N1 E3{N3}} E2{N2} E3{N4 N5} E1{N6}"


def _pulse_graph(z: int, a: int) -> ExecutionGraph:
    return (
        GraphBuilder()
        .external_event(z)
        .external_event(a)
        .event_handler(1, z)
        .event_handler(2, z)
        .event(9, 2)
        .event_handler(3, a)
        .event_handler(4, 9, [3])
        .node(5, [4, 1])
        .build()
    )


def test_held_plain_call_opens_frame_at_root_when_z_has_lower_id() -> None:
    p1 = topological_sort_with_scheduler(_pulse_graph(1, 2), FifoScheduler())
    assert render(p1.root) == "E1{N1 N2} E2{N3} E9{N4} E1{N5}"

    p2 = topological_sort_with_scheduler(_pulse_graph(2, 1), FifoScheduler())
    assert render(p2.root) == "E1{N3} E2{N1 N2 E9{N4} N5}"


def test_held_call_taken_by_later_frame_inside_another_frame() -> None:
    plan = (
        GraphBuilder()
        .external_event(1)
        .event_handler(1, 1)
        .event(2, 1)
        .event_handler(2, 2)
        .event(3, 2)
        .event_handler(3, 1, [2])
        .event_handler(4, 3, [3])
        .event_handler(5, 2, [4])
        .node(6, [2, 4])
        .sort()
    )
    assert render(plan.root) == "E1{N1 E2{N2} N3 E3{N4} E2{N5 N6}}"


def test_join_of_producers_in_different_frames_runs_under_lca() -> None:
    plan = (
        GraphBuilder()
        .external_event(1)
        .event_handler(1, 1)
        .event(2, 1)
        .event_handler(2, 2)
        .node(3, [1])
        .node(4, [2])
        .node(5, [3, 4])
        .event(3, 5)
        .event_handler(6, 3)
        .sort()
    )
    assert render(plan.root) == "E1{N1 N3 E2{N2 N4} N5 E3{N6}}"


def test_cross_level_reentry_into_reopened_sibling_frame() -> None:
    plan = (
        GraphBuilder()
        .external_event(1)
        .external_event(10)
        .event_handler(1, 1)
        .event(2, 1)
        .event_handler(2, 2)
        .event(3, 2)
        .event_handler(10, 10)
        .event_handler(4, 1, [10])
        .event_handler(5, 2, [4])
        .event_handler(6, 3, [5])
        .sort()
    )
    assert render(plan.root) == "E1{N1 E2{N2}} E10{N10} E1{N4 E2{N5 E3{N6}}}"


def test_pre_ready_internal_event_handler_waits_for_producer() -> None:
    plan = (
        GraphBuilder()
        .event_handler(1, 1)
        .node(10)
        .event(1, 10)
        .sort()
    )
    assert render(plan.root) == "N10 E1{N1}"


def test_enter_e3_inside_reopened_e1_without_reopening_e2() -> None:
    plan = (
        GraphBuilder()
        .external_event(1)
        .external_event(10)
        .event_handler(1, 1)
        .event(2, 1)
        .event_handler(2, 2)
        .event(3, 2)
        .event_handler(10, 10)
        .event_handler(4, 1, [10])
        .event_handler(6, 3, [4])
        .sort()
    )
    assert render(plan.root) == "E1{N1 E2{N2}} E10{N10} E1{N4 E3{N6}}"


def test_non_producer_triggering_internal_event_before_registered_producer() -> None:
    g = ExecutionGraph()
    g.add_node(n(1))
    g.set_node_type(n(1), PlainNode(triggered_events=(e(1),)))
    g.add_node(n(2), [n(1)])
    g.set_node_type(n(2), PlainNode(triggered_events=(e(1),)))
    g.add_event(e(1), n(2))
    g.add_node(n(3))
    g.set_node_type(n(3), EventHandler(event=e(1)))

    plan = topological_sort_with_scheduler(g, FifoScheduler())
    assert render(plan.root) == "N1 N2 E1{N3}"


# ===== Weight-0 Free Queue & Trivial vs Legitimate Frames =====


def test_weight_zero_free_queue_emits_before_scheduler() -> None:
    copy_hints = ExecutionHints(
        execution_class=ExecutionClass.INLINE, weight=0, materializes=True
    )
    plan = (
        GraphBuilder()
        .node(1)
        .node(2, [1])
        .node(3, [1])
        .hints(3, copy_hints)
        .node(4, [1])
        .sort()
    )
    assert render(plan.root) == "N1 N3 N2 N4"


def test_trivial_synthetic_frame_does_not_reset_cut_tracking() -> None:
    b = GraphBuilder()
    b.node(1)
    for i in range(2, 16):
        b.node(i, [i - 1])
    b.event(1, 15)
    b.event_handler(100, 1)
    b.hints(100, ExecutionHints.synthetic())
    b.node(16, [15, 100])
    for i in range(17, 26):
        b.node(i, [i - 1])

    plan_trivial = b.sort()
    trivial_cuts = sum(1 for item in plan_trivial.root if isinstance(item, CutContinuation))
    assert trivial_cuts == 1

    g_legit = b.build()
    g_legit.set_hints(
        n(100),
        ExecutionHints(
            execution_class=ExecutionClass.INLINE, weight=0, materializes=True
        ),
    )
    plan_legit = topological_sort_with_scheduler(g_legit, FifoScheduler())
    legit_cuts = sum(1 for item in plan_legit.root if isinstance(item, CutContinuation))
    assert legit_cuts == 0


def test_frame_entry_resets_cut_weight_so_child_handler_has_no_leading_cut() -> None:
    b = GraphBuilder()
    b.node(1)
    for i in range(2, 22):
        b.node(i, [i - 1])
    b.event(1, 21)
    b.event_handler(22, 1)

    plan = b.sort()
    frame_e1 = plan.find_root_frame(e(1))
    assert frame_e1 is not None
    assert frame_e1.items == (NodeItem(n(22)),)
    assert not any(isinstance(item, CutContinuation) for item in plan.root)


def test_trivial_frame_after_21_calls_restores_parent_weight_and_still_cuts() -> None:
    b = GraphBuilder()
    b.node(1)
    for i in range(2, 22):
        b.node(i, [i - 1])
    b.event(1, 21)
    b.event_handler(100, 1)
    b.hints(100, ExecutionHints.synthetic())
    b.node(22, [21, 100])

    plan = b.sort()
    frame_e1 = plan.find_root_frame(e(1))
    assert frame_e1 is not None
    assert frame_e1.items == (NodeItem(n(100)),)
    assert plan.root[-3:] == (frame_e1, CutContinuation(), NodeItem(n(22)))


# ===== Scheduler Contract Enforcement =====


def test_scheduler_contract_violations() -> None:
    class HoldNoneScheduler:
        name = "HoldNoneScheduler"

        def __init__(self) -> None:
            self._q: deque[NodeId] = deque()

        def add_ready(self, nodes: list[NodeId], view: SortView) -> None:
            del view
            self._q.extend(nodes)

        def next_node(self, view: SortView) -> NodeId | None:
            del view
            return None

    g = GraphBuilder().external_event(1).event_handler(1, 1).node(2).build()
    with pytest.raises(SortError, match="returned None while holding 1"):
        topological_sort_with_scheduler(g, HoldNoneScheduler())

    class InventScheduler:
        name = "InventScheduler"

        def __init__(self) -> None:
            self._done = False

        def add_ready(self, nodes: list[NodeId], view: SortView) -> None:
            del nodes, view

        def next_node(self, view: SortView) -> NodeId | None:
            del view
            if not self._done:
                self._done = True
                return n(2)
            return None

    g2 = GraphBuilder().node(1).node(2, [1]).build()
    with pytest.raises(SortError, match="which it was not given"):
        topological_sort_with_scheduler(g2, InventScheduler())

    class RepeatScheduler:
        name = "RepeatScheduler"

        def __init__(self) -> None:
            self._given: list[NodeId] = []

        def add_ready(self, nodes: list[NodeId], view: SortView) -> None:
            del view
            self._given.extend(nodes)

        def next_node(self, view: SortView) -> NodeId | None:
            del view
            return self._given[0] if self._given else None

    with pytest.raises(SortError, match="which is already scheduled"):
        topological_sort_with_scheduler(g2, RepeatScheduler())


# ===== Seeded Randomized Property Tests =====


def _make_random_graph(rng: random.Random, num_nodes: int, num_ext: int) -> ExecutionGraph:
    g = ExecutionGraph()
    for ev_id in range(1, num_ext + 1):
        g.add_external_event(e(ev_id))

    next_ev_id = num_ext + 1
    available_events: list[EventId] = [e(i) for i in range(1, num_ext + 1)]
    event_producer_idx: dict[EventId, int] = {}

    for i in range(1, num_nodes + 1):
        max_deps = min(4, i - 1)
        k = rng.randint(0, max_deps)
        deps = [n(d) for d in rng.sample(range(1, i), k)] if k > 0 else []
        g.add_node(n(i), deps)

        if available_events and rng.random() < 0.45:
            ev = rng.choice(available_events)
            assert event_producer_idx.get(ev, 0) < i
            g.set_node_type(n(i), EventHandler(event=ev))

        num_emit = rng.choices([0, 1, 2], weights=[60, 32, 8])[0]
        if num_emit > 0:
            emitted: list[EventId] = []
            for _ in range(num_emit):
                ev = e(next_ev_id)
                next_ev_id += 1
                g.add_event(ev, n(i))
                available_events.append(ev)
                event_producer_idx[ev] = i
                emitted.append(ev)
            nt = g.node_types[n(i)]
            if isinstance(nt, EventHandler):
                g.set_node_type(
                    n(i), EventHandler(event=nt.event, triggered_events=tuple(emitted))
                )
            else:
                g.set_node_type(n(i), PlainNode(triggered_events=tuple(emitted)))

        hint_roll = rng.random()
        if hint_roll < 0.35:
            g.set_hints(n(i), ExecutionHints.inline())
        elif hint_roll < 0.50:
            g.set_hints(n(i), ExecutionHints.synthetic())
        elif hint_roll < 0.60:
            g.set_hints(
                n(i),
                ExecutionHints(
                    execution_class=ExecutionClass.INLINE, weight=0, materializes=True
                ),
            )

    return g


@pytest.mark.parametrize("seed", range(60))
def test_random_dag_with_events_always_validates_and_is_deterministic(seed: int) -> None:
    rng = random.Random(seed)
    num_nodes = rng.randint(5, 60)
    num_ext = rng.randint(1, 5)
    g = _make_random_graph(rng, num_nodes=num_nodes, num_ext=num_ext)

    plan1 = topological_sort_with_scheduler(g, FifoScheduler())
    plan2 = topological_sort_with_scheduler(g, FifoScheduler())

    validate_plan(plan1, g)
    assert plan1 == plan2
    assert plan1.node_count() == num_nodes


def test_deep_50_level_nested_events() -> None:
    depth = 50
    b = GraphBuilder().external_event(1)
    for i in range(1, depth):
        b.event_handler(i, i).event(i + 1, i)
    b.event_handler(depth, depth)

    plan = b.sort()
    assert plan.node_count() == depth
    frame = plan.find_root_frame(e(1))
    assert frame is not None
    for level in range(1, depth):
        assert frame.nodes() == [n(level)]
        frame = frame.find_subframe(e(level + 1))
        assert frame is not None
    assert frame.nodes() == [n(depth)]


def test_validate_graph_wide_producer_2000_events() -> None:
    num_events = 2000
    g = ExecutionGraph()
    g.add_node(n(1))
    ev_ids = tuple(e(i) for i in range(1, num_events + 1))
    g.set_node_type(n(1), PlainNode(triggered_events=ev_ids))
    for ev in ev_ids:
        g.add_event(ev, n(1))

    validate_graph(g)

    g.set_node_type(n(1), PlainNode(triggered_events=ev_ids[:-1]))
    with pytest.raises(SortError, match="does not trigger it"):
        validate_graph(g)


# ===== Adversarial Scaling Regressions =====


def _build_adversarial_split_frame_graph(m: int) -> ExecutionGraph:
    """Adversarial split-frame reentry graph:
    - External A (e1) produces X (e3).
    - External B (e2) unlocks M handlers of X, which run in X at root and produce Y_0..Y_{M-1}.
    - A reopens, unlocks all M Y handlers, then alternates A and X handlers M times while
      all M Y events remain pending in producer path {X} (incompatible with {A, X}).
    """
    b = GraphBuilder()
    b.external_event(1).external_event(2)
    b.event_handler(1, 1).event(3, 1)
    b.event_handler(2, 2)

    x_root_ids: list[int] = []
    for i in range(m):
        nid = 10 + i
        ev_y = 1000 + i
        b.event_handler(nid, 3, [2]).event(ev_y, nid)
        x_root_ids.append(nid)

    reopen_a = 10_000
    b.event_handler(reopen_a, 1, [x_root_ids[-1]])
    for i in range(m):
        b.event_handler(20_000 + i, 1000 + i, [reopen_a])

    prev = reopen_a
    for i in range(m):
        x_step = 30_000 + 2 * i
        a_step = 30_000 + 2 * i + 1
        b.event_handler(x_step, 3, [prev])
        b.event_handler(a_step, 1, [x_step])
        prev = a_step

    return b.build()


def test_adversarial_split_frame_reentry_avoids_quadratic_eligibility_checks() -> None:
    counts: dict[int, int] = {}
    visits: dict[int, int] = {}
    for m in (100, 400):
        g = _build_adversarial_split_frame_graph(m)
        plan, stats = _sort_with_stats(g, scheduler=FifoScheduler())
        assert plan == topological_sort_with_scheduler(g, FifoScheduler())

        e1_frames = [f for f in plan.root_frames() if f.event_id == e(1)]
        assert len(e1_frames) == 2
        assert sum(1 for sf in e1_frames[1].subframes() if sf.event_id == e(3)) == m
        assert sum(1 for f in plan.root_frames() if int(f.event_id) >= 1000) == m
        assert stats.final_retained_heap_entries == 0
        counts[m] = stats.eligibility_checks
        visits[m] = stats.frame_parent_visits

    assert counts[100] <= 1
    assert counts[400] <= 1
    assert visits[100] <= 1
    assert visits[400] <= 1


def _build_unwind_chain_graph(depth: int) -> ExecutionGraph:
    """Nest A_1 -> ... -> A_d; each level i > 1 emits Y_i whose handler is unlocked by a
    second handler of A_{i-1} after A_i closes, so Y_i runs immediately in A_{i-1}."""
    b = GraphBuilder().external_event(1)
    for i in range(1, depth):
        b.event_handler(i, i).event(i + 1, i)
        if i > 1:
            b.event(10_000 + i, i)
    b.event_handler(depth, depth).event(10_000 + depth, depth)

    for i in range(2, depth + 1):
        h2 = 10_000 + i
        hy = 20_000 + i
        b.event_handler(h2, i - 1, [i])
        b.event_handler(hy, 10_000 + i, [h2])
    return b.build()


def test_unwind_chain_spent_paths_avoid_cubic_parent_visits() -> None:
    visits_by_depth: dict[int, int] = {}
    for depth in (50, 100, 200):
        g = _build_unwind_chain_graph(depth)
        plan, stats = _sort_with_stats(g, scheduler=FifoScheduler())
        assert plan == topological_sort_with_scheduler(g, FifoScheduler())

        frame = plan.find_root_frame(e(1))
        assert frame is not None
        for i in range(1, depth):
            subframes = list(frame.subframes())
            assert [sf.event_id for sf in subframes] == [e(i + 1), e(10_000 + i + 1)]
            assert subframes[1].nodes() == [n(20_000 + i + 1)]
            frame = subframes[0]

        assert stats.final_retained_heap_entries == 0
        assert stats.eligibility_checks == 0
        visits_by_depth[depth] = stats.frame_parent_visits

    assert visits_by_depth == {50: 0, 100: 0, 200: 0}


def _build_single_barrier_unwind_graph(depth: int) -> ExecutionGraph:
    """Nest A_1 -> ... -> A_d; each A_i (i >= 2) emits Y_i with ascending IDs.
    A single second A_1 handler waits for A_d, then unlocks all Y_2..Y_d together
    so back in A_1 every closed path is active and compatible at once."""
    b = GraphBuilder().external_event(1)
    for i in range(1, depth):
        b.event_handler(i, i).event(i + 1, i)
        if i >= 2:
            b.event(10_000 + i, i)
    b.event_handler(depth, depth).event(10_000 + depth, depth)

    barrier_a1 = 50_000
    b.event_handler(barrier_a1, 1, [depth])
    for i in range(2, depth + 1):
        b.event_handler(60_000 + i, 10_000 + i, [barrier_a1])
    return b.build()


def test_single_barrier_unwind_scales_linearly_in_parent_visits() -> None:
    visits_by_depth: dict[int, int] = {}
    for depth in (25, 50, 100):
        g = _build_single_barrier_unwind_graph(depth)
        plan, stats = _sort_with_stats(g, scheduler=FifoScheduler())
        assert plan == topological_sort_with_scheduler(g, FifoScheduler())

        # Back in A_1, after A_2 closes, Y_2..Y_d must open in strictly ascending event ID order.
        a1 = plan.find_root_frame(e(1))
        assert a1 is not None
        subframes = list(a1.subframes())
        assert subframes[0].event_id == e(2)
        expected_y_events = [e(10_000 + i) for i in range(2, depth + 1)]
        assert [sf.event_id for sf in subframes[1:]] == expected_y_events
        for i, sf in enumerate(subframes[1:], start=2):
            assert sf.nodes() == [n(60_000 + i)]

        assert stats.final_retained_heap_entries == 0
        visits_by_depth[depth] = stats.frame_parent_visits

    # Memoized trie walk + single active-frame compatible heap visits each trie node at most once:
    # strictly O(d) parent visits (doubling depth doubles visits, never 4x or 8x).
    for depth in (25, 50, 100):
        assert visits_by_depth[depth] <= depth
    assert visits_by_depth[50] <= 2.1 * visits_by_depth[25]
    assert visits_by_depth[100] <= 2.1 * visits_by_depth[50]


def _build_nested_reentry_unwind_graph(depth: int) -> ExecutionGraph:
    """Extend `_build_single_barrier_unwind_graph`: when `barrier_a1` releases Y_2..Y_d,
    it also releases one more handler for each A_2..A_d (with A IDs ascending and below
    all Y IDs), forcing nested re-entry A_2 -> ... -> A_d while all closed Y paths are active."""
    b = GraphBuilder().external_event(1)
    for i in range(1, depth):
        b.event_handler(i, i).event(i + 1, i)
        if i >= 2:
            b.event(10_000 + i, i)
    b.event_handler(depth, depth).event(10_000 + depth, depth)

    barrier_a1 = 50_000
    b.event_handler(barrier_a1, 1, [depth])
    for i in range(2, depth + 1):
        b.event_handler(60_000 + i, 10_000 + i, [barrier_a1])
        b.event_handler(70_000 + i, i, [barrier_a1])
    return b.build()


def test_nested_reentry_unwind_keeps_retained_heap_entries_linear() -> None:
    peak_retained_by_depth: dict[int, int] = {}
    for depth in (25, 50, 100):
        g = _build_nested_reentry_unwind_graph(depth)
        plan, stats = _sort_with_stats(g, scheduler=FifoScheduler())
        assert plan == topological_sort_with_scheduler(g, FifoScheduler())

        # A_1 has two subframes: first pass A_2..A_d, then re-entered pass A_2..A_d.
        a1 = plan.find_root_frame(e(1))
        assert a1 is not None
        a1_subframes = list(a1.subframes())
        assert [sf.event_id for sf in a1_subframes] == [e(2), e(2)]

        # Re-entry descends A_2 -> ... -> A_d in ascending order before taking any Y,
        # then unwinds taking Y_d inside A_d down to Y_2 inside A_2 (per Rule 3).
        cur = a1_subframes[1]
        for level in range(2, depth):
            assert cur.event_id == e(level)
            assert cur.nodes() == [n(70_000 + level)]
            sfs = list(cur.subframes())
            assert [sf.event_id for sf in sfs] == [e(level + 1), e(10_000 + level)]
            assert sfs[1].nodes() == [n(60_000 + level)]
            cur = sfs[0]
        assert cur.event_id == e(depth)
        assert cur.nodes() == [n(70_000 + depth)]
        leaf_sfs = list(cur.subframes())
        assert [sf.event_id for sf in leaf_sfs] == [e(10_000 + depth)]
        assert leaf_sfs[0].nodes() == [n(60_000 + depth)]

        assert stats.final_retained_heap_entries == 0
        peak_retained_by_depth[depth] = stats.peak_retained_heap_entries

    # Single active-frame query cache keeps peak retained heap entries strictly O(d)
    # rather than Theta(d^2) across simultaneously open suspended frames.
    for depth in (25, 50, 100):
        assert peak_retained_by_depth[depth] <= 5 * depth
    assert peak_retained_by_depth[50] <= 2.1 * peak_retained_by_depth[25]
    assert peak_retained_by_depth[100] <= 2.1 * peak_retained_by_depth[50]


def _build_reopened_ancestors_unlocking_y_graph(depth: int) -> ExecutionGraph:
    """Nest A_1 -> ... -> A_d producing Y at the bottom. After closing to root, external B
    unlocks a second handler for each A_2..A_d (deeper events have smaller IDs so they
    reopen separately at root, deepest first), and each unlocks a distinct handler of Y."""
    b = GraphBuilder()
    ev_a1 = depth + 1
    ev_b = depth + 2
    ev_y = 10_000
    b.external_event(ev_a1).external_event(ev_b)

    def ev_a(k: int) -> int:
        return ev_a1 if k == 1 else depth + 2 - k

    for k in range(1, depth):
        b.event_handler(k, ev_a(k)).event(ev_a(k + 1), k)
    b.event_handler(depth, ev_a(depth)).event(ev_y, depth)

    hb = 10_000
    b.event_handler(hb, ev_b, [depth])
    for k in range(2, depth + 1):
        h2 = 20_000 + k
        hy = 30_000 + k
        b.event_handler(h2, ev_a(k), [hb])
        b.event_handler(hy, ev_y, [h2])
    return b.build()


def test_reopened_ancestors_unlocking_y_avoid_quadratic_stale_heap_accumulation() -> None:
    max_retained_by_depth: dict[int, int] = {}
    max_y_entries_by_depth: dict[int, int] = {}

    for depth in (50, 100, 200):
        g = _build_reopened_ancestors_unlocking_y_graph(depth)
        plan, stats = _sort_with_stats(g, scheduler=FifoScheduler(), track_event=e(10_000))
        assert plan == topological_sort_with_scheduler(g, FifoScheduler())

        root_frames = list(plan.root_frames())
        assert len(root_frames) == depth + 1
        assert root_frames[0].event_id == e(depth + 1)
        assert root_frames[1].event_id == e(depth + 2)
        expected_reopened_evs = [e(2 + i) for i in range(depth - 1)]
        assert [f.event_id for f in root_frames[2:]] == expected_reopened_evs
        for rf in root_frames[2:]:
            sfs = list(rf.subframes())
            assert [sf.event_id for sf in sfs] == [e(10_000)]

        assert stats.final_retained_heap_entries == 0
        max_retained_by_depth[depth] = stats.peak_retained_heap_entries
        max_y_entries_by_depth[depth] = stats.peak_tracked_event_entries

    # Y retains at most 3 heap entries (root + active closed path + at most 1 open frame),
    # and total retained entries stay strictly linear in active events (<= 2 * depth + 1).
    for depth in (50, 100, 200):
        assert max_y_entries_by_depth[depth] <= 3
        assert max_retained_by_depth[depth] <= 2 * depth + 1
    assert max_retained_by_depth[200] <= 2.1 * max_retained_by_depth[100]
