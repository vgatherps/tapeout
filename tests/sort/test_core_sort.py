"""Tests for the core event-aware topological sort engine."""

from __future__ import annotations

from collections import deque

import pytest

from tapeout.sort import (
    CutContinuation,
    EventHandler,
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
)
from tapeout.sort.engine import _SortEngine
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
    invalid_weights: tuple[object, ...] = (-1, True, False, 1.5, float("nan"), "1")
    for bad_weight in invalid_weights:
        g_bad = ExecutionGraph()
        g_bad.add_node(n(1))
        bad_hints = ExecutionHints()
        object.__setattr__(bad_hints, "weight", bad_weight)
        g_bad.set_hints(n(1), bad_hints)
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
    observed: list[tuple[ExecutionClass, int, int]] = []

    class _InspectingFifo(FifoScheduler):
        def add_ready(self, nodes: list[NodeId], view: SortView) -> None:
            for nid in nodes:
                observed.append((view.execution_class(nid), view.weight(nid), view.cut_epoch()))
            super().add_ready(nodes, view)

    topological_sort_with_scheduler(g, _InspectingFifo())
    assert observed == [(ExecutionClass.INLINE, 1, 0)]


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


def test_lower_event_id_wins_over_event_from_closed_child_frame() -> None:
    plan = (
        GraphBuilder()
        .external_event(1)
        .event_handler(1, 1)
        .event(2, 1)
        .event_handler(2, 2)
        .event(9, 2)
        .event_handler(3, 1, [2])
        .event(3, 3)
        .event_handler(4, 9, [3])
        .event_handler(5, 3)
        .sort()
    )
    assert render(plan.root) == "E1{N1 E2{N2} N3 E3{N5} E9{N4}}"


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


# ===== Weight-0 Free Queue & Cuts Across Frames =====


def test_weight_zero_free_queue_emits_before_scheduler() -> None:
    plan = (
        GraphBuilder()
        .node(1)
        .node(2, [1])
        .node(3, [1])
        .hints(3, ExecutionHints.synthetic())
        .node(4, [1])
        .sort()
    )
    assert render(plan.root) == "N1 N3 N2 N4"


def test_zero_weight_frames_do_not_reset_cut_tracking() -> None:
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

    assert sum(isinstance(item, CutContinuation) for item in b.sort().root) == 1


def test_handler_counts_towards_the_same_cut_as_its_producer() -> None:
    b = GraphBuilder()
    b.node(1)
    for i in range(2, 22):
        b.node(i, [i - 1])
    b.event(1, 21)
    b.event_handler(22, 1)

    plan = b.sort()
    frame_e1 = plan.find_root_frame(e(1))
    assert frame_e1 is not None
    assert frame_e1.items == (CutContinuation(), NodeItem(n(22)))
    assert not any(isinstance(item, CutContinuation) for item in plan.root)


def test_cut_waits_for_real_work_after_a_synthetic_frame() -> None:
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
