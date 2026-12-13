"""Tests for `FscHeadroomScheduler`, cut heuristics, burst-break scaling, and 10k-node graphs."""

from __future__ import annotations

import random
from collections.abc import Sequence

import pytest

from tapeout.sort import (
    CutContinuation,
    EventHandler,
    EventId,
    ExecutionGraph,
    ExecutionHints,
    FifoScheduler,
    FscHeadroomPolicy,
    FscHeadroomScheduler,
    NodeId,
    NodeItem,
    PlainNode,
    SortError,
    SortView,
    topological_sort,
    topological_sort_with_scheduler,
    validate_plan,
)
from tapeout.sort.engine import _sort_with_stats, _SortEngine
from tests.sort._helpers import count_cuts, e, edge, max_frame_depth, n, render
from tests.sort.test_differential_oracle import (
    RefLiveTracker,
    RefSortView,
    brute_force_breadboard_oracle,
)

# ===== Helpers =====


def _build_inline_graph(node_ids: Sequence[int]) -> ExecutionGraph:
    g = ExecutionGraph()
    for nid in node_ids:
        g.add_node(n(nid))
        g.set_hints(n(nid), ExecutionHints.inline())
    return g


def _add_opaque(g: ExecutionGraph, nid: int) -> None:
    g.add_node(n(nid))
    g.set_hints(n(nid), ExecutionHints())


def _wire_live_drivers(g: ExecutionGraph, count: int) -> None:
    # Declare sink node N899 explicitly so the graph satisfies validate_graph.
    g.add_node(n(899))
    g.set_hints(n(899), ExecutionHints())
    for i in range(count):
        prod = n(900 + i)
        ed = edge(900 + i)
        g.add_node(prod)
        g.set_hints(prod, ExecutionHints.inline())
        g.add_output_edge(prod, ed)
        g.add_consumed_edge(n(899), ed)


def _drive_live(engine: _SortEngine, count: int) -> None:
    for i in range(count):
        engine._live_tracker.mark_node_scheduled(n(900 + i))


# ===== FscHeadroomScheduler Unit Tests =====


def test_headroom_reaches_oldest_inline_within_reach_and_stops_beyond() -> None:
    # 3 cohorts of 16 inline nodes (1..48): reach=2 reaches cohort 0 -> node 1.
    g = _build_inline_graph(list(range(1, 49)))
    engine = _SortEngine(g)
    sched = FscHeadroomScheduler()
    sched.add_ready([n(i) for i in range(1, 49)], engine._view)
    assert sched.next_node(engine._view) == n(1)

    # 4 cohorts: node 1 is inline in cohort 0, 2..48 opaque, 49 inline in cohort 3.
    # Cohort 0 is beyond reach=2 from cohort 3, so newest cohort's node 49 is popped.
    g2 = ExecutionGraph()
    g2.add_node(n(1))
    g2.set_hints(n(1), ExecutionHints.inline())
    for nid in range(2, 49):
        _add_opaque(g2, nid)
    g2.add_node(n(49))
    g2.set_hints(n(49), ExecutionHints.inline())

    engine2 = _SortEngine(g2)
    sched2 = FscHeadroomScheduler()
    sched2.add_ready([n(i) for i in range(1, 50)], engine2._view)
    assert sched2.next_node(engine2._view) == n(49)


def test_headroom_skips_old_opaque_and_handles_removed_middle() -> None:
    # Cohort 0: opaque 1..16, Cohort 1: inline 17..32, Cohort 2: inline 33.
    g = ExecutionGraph()
    for nid in range(1, 17):
        _add_opaque(g, nid)
    for nid in range(17, 34):
        g.add_node(n(nid))
        g.set_hints(n(nid), ExecutionHints.inline())

    engine = _SortEngine(g)
    sched = FscHeadroomScheduler()
    sched.add_ready([n(i) for i in range(1, 34)], engine._view)

    for expected in range(17, 33):
        assert sched.next_node(engine._view) == n(expected)
    assert sched.next_node(engine._view) == n(33)
    assert sched.next_node(engine._view) == n(1)


def test_headroom_gates_storage_cap_live_cap_and_cut_epoch() -> None:
    # Storage frontier at cap (32) closes widening -> pops newest cohort (node 17).
    g = _build_inline_graph(list(range(1, 33)))
    _wire_live_drivers(g, 32)
    engine = _SortEngine(g)
    _drive_live(engine, 32)
    engine._live_tracker.mark_node_scheduled(n(9999))  # clear live, keep frontier=32
    assert engine._view.live_count() == 0
    assert engine._view.storage_frontier_count() == 32
    sched = FscHeadroomScheduler()
    sched.add_ready([n(i) for i in range(1, 33)], engine._view)
    assert sched.next_node(engine._view) == n(17)

    # Live count at cap (10) closes widening -> pops newest cohort (node 17).
    g_live = _build_inline_graph(list(range(1, 33)))
    _wire_live_drivers(g_live, 10)
    engine_live = _SortEngine(g_live)
    _drive_live(engine_live, 10)
    assert engine_live._view.live_count() == 10
    sched_live = FscHeadroomScheduler()
    sched_live.add_ready([n(i) for i in range(1, 33)], engine_live._view)
    assert sched_live.next_node(engine_live._view) == n(17)

    # Cut epoch flips mode to opaque -> pops opaque node 4 ahead of inline 1..3.
    g_cut = _build_inline_graph([1, 2, 3])
    _add_opaque(g_cut, 4)
    engine_cut = _SortEngine(g_cut)
    sched_cut = FscHeadroomScheduler()
    sched_cut.add_ready([n(1), n(2), n(3), n(4)], engine_cut._view)
    engine_cut._cut_tracker.on_cut()
    assert sched_cut.next_node(engine_cut._view) == n(4)


def test_headroom_burst_break_interleaves_retiring_inline_storage_only_and_set_view() -> None:
    """Exercise burst-break under BOTH `_SortView` and an independent set-based `RefSortView`.

    After 4 opaque pops clear register-live state to 0 while keeping storage_frontier == 32,
    burst-break must rely strictly on the storage-retirement half of
    `is_retiring_or_consumes_live`:
    - Variant 1 (sole reader): picks node 17 (first retiring inline in newest eligible cohort).
    - Variant 2 (node 18 shares edge 117): skips non-retiring 17 and picks node 18.
    """

    def _build_burst_graph(*, share_117_with_18: bool) -> ExecutionGraph:
        g = _build_inline_graph(list(range(1, 33)))
        for nid in range(33, 49):
            _add_opaque(g, nid)
        for nid in range(1, 33):
            prod = n(100 + nid)
            ed = edge(100 + nid)
            g.add_node(prod)
            g.set_hints(prod, ExecutionHints.inline())
            g.add_output_edge(prod, ed)
            g.add_consumed_edge(n(nid), ed)
        if share_117_with_18:
            g.add_consumed_edge(n(18), edge(117))
        return g

    for share_117_with_18, expected_target in ((False, n(17)), (True, n(18))):
        g = _build_burst_graph(share_117_with_18=share_117_with_18)

        # 1. Production `_SortView` backed by incremental O(1) `LiveVariableTracker`.
        engine = _SortEngine(g)
        for nid in range(1, 33):
            engine._live_tracker.mark_node_scheduled(n(100 + nid))
        assert engine._view.storage_frontier_count() == 32

        sched = FscHeadroomScheduler()
        sched.add_ready([n(i) for i in range(1, 49)], engine._view)
        engine._live_tracker.clear_all()
        engine._cut_tracker.on_cut()

        for expected in range(33, 37):
            picked = sched.next_node(engine._view)
            assert picked == n(expected)
            engine._live_tracker.mark_node_scheduled(picked)

        assert engine._view.live_count() == 0
        assert engine._view.storage_frontier_count() == 32
        assert engine._view.consumes_live(n(17)) is False
        assert engine._view.is_retiring_or_consumes_live(n(17)) is (not share_117_with_18)
        assert sched.next_node(engine._view) == expected_target

        # 2. Independent set-based `RefSortView` implementing `SortView`.
        ref_tracker = RefLiveTracker(g.node_outputs, g.edge_consumers, g.execution_hints)
        ref_view = RefSortView(ref_tracker, g.execution_hints)
        for nid in range(1, 33):
            ref_tracker.mark_node_scheduled(n(100 + nid))
        sched_ref = FscHeadroomScheduler()
        sched_ref.add_ready([n(i) for i in range(1, 49)], ref_view)
        ref_tracker.clear_all()
        ref_tracker.notify_cut()

        for expected in range(33, 37):
            picked = sched_ref.next_node(ref_view)
            assert picked == n(expected)
            ref_tracker.mark_node_scheduled(picked)

        assert ref_view.live_count() == 0
        assert ref_view.storage_frontier_count() == 32
        assert ref_view.consumes_live(n(17)) is False
        assert sched_ref.next_node(ref_view) == expected_target


def test_headroom_policy_is_reusable_and_single_instance_reuse_is_rejected() -> None:
    """PR #15 regression: two independent ready nodes (inline N1, opaque N2).

    - Passing `FscHeadroomPolicy()` twice to `topological_sort_with_scheduler` produces
      identical plans matching fresh default `topological_sort(g)` calls (N1 then N2).
    - Reusing a single `FscHeadroomScheduler()` instance across two sorts is rejected
      with `SortError` rather than silently leaking sticky-mode state.
    """
    g = ExecutionGraph()
    g.add_node(n(1))
    g.set_hints(n(1), ExecutionHints.inline())
    g.add_node(n(2))
    g.set_hints(n(2), ExecutionHints())

    policy = FscHeadroomPolicy()
    reused_first = topological_sort_with_scheduler(g, policy)
    reused_second = topological_sort_with_scheduler(g, policy)
    fresh_first = topological_sort(g)
    fresh_second = topological_sort(g)

    assert render(reused_first.root) == "N1 N2"
    assert reused_first == reused_second == fresh_first == fresh_second

    single_use = FscHeadroomScheduler()
    first = topological_sort_with_scheduler(g, single_use)
    assert render(first.root) == "N1 N2"
    with pytest.raises(SortError, match="FscHeadroomPolicy"):
        topological_sort_with_scheduler(g, single_use)


def test_subclassing_headroom_scheduler_override_add_ready_runs_directly() -> None:
    """PR #15 regression: subclassing `FscHeadroomScheduler` and overriding `add_ready`
    must be invoked directly by `_SortEngine` (both via factory and direct instance)."""

    class ReversingHeadroomScheduler(FscHeadroomScheduler):
        def add_ready(self, nodes: list[NodeId], view: SortView) -> None:
            super().add_ready(list(reversed(nodes)), view)

    g = _build_inline_graph([1, 2])

    plan_via_factory = topological_sort_with_scheduler(
        g, lambda: ReversingHeadroomScheduler()
    )
    assert render(plan_via_factory.root) == "N2 N1"

    direct = ReversingHeadroomScheduler()
    plan_via_instance = topological_sort_with_scheduler(g, direct)
    assert render(plan_via_instance.root) == "N2 N1"

    with pytest.raises(SortError, match="single-use"):
        topological_sort_with_scheduler(g, direct)


def _build_adversarial_burst_break_graph(m: int) -> ExecutionGraph:
    """PR #15 adversarial burst-break graph:
    - 1 opaque producer P (node 1) with M outputs.
    - 4 inline consumers (nodes 2..5) each reading all M outputs (so none retires any edge
      while all 4 remain unscheduled, and registers are cold after opaque P).
    - A chain of M opaque calls (nodes 100..100+M-1) with no edge accesses.
    """
    g = ExecutionGraph()
    g.add_node(n(1))
    g.set_hints(n(1), ExecutionHints())
    for i in range(1, m + 1):
        g.add_output_edge(n(1), edge(i))

    for cid in range(2, 6):
        g.add_node(n(cid), [n(1)])
        g.set_hints(n(cid), ExecutionHints.inline())
        for i in range(1, m + 1):
            g.add_consumed_edge(n(cid), edge(i))

    for step in range(m):
        oid = 100 + step
        dep = n(1) if step == 0 else n(oid - 1)
        g.add_node(n(oid), [dep])
        g.set_hints(n(oid), ExecutionHints())

    return g


def test_adversarial_burst_break_scales_linearly_and_matches_reference_oracle() -> None:
    ops_by_m: dict[int, int] = {}
    for m in (100, 200, 400):
        g = _build_adversarial_burst_break_graph(m)
        plan, stats = _sort_with_stats(g)
        expected = brute_force_breadboard_oracle(g, scheduler_kind="headroom")
        assert plan == expected
        ops_by_m[m] = stats.maintenance_edge_ops

    # With O(1) incremental counters, burst-break performs zero input-edge scans and
    # total edge maintenance work scales strictly linearly with M (~2x per doubling).
    assert ops_by_m[200] <= 2.1 * ops_by_m[100]
    assert ops_by_m[400] <= 2.1 * ops_by_m[200]


# ===== Cut Heuristics & Frame Isolation Integration =====


def test_cut_transition_accumulation_and_force_thresholds() -> None:
    # Transition threshold (10): 15 opaque nodes -> inline producer (delta > 0) -> consumer.
    g_trans = ExecutionGraph()
    for i in range(1, 16):
        g_trans.add_node(n(i), [n(i - 1)] if i > 1 else [])
        g_trans.set_hints(n(i), ExecutionHints())
    g_trans.add_node(n(16), [n(15)])
    g_trans.set_hints(n(16), ExecutionHints.inline())
    g_trans.add_output_edge(n(16), edge(1600))
    g_trans.add_node(n(17), [n(16)])
    g_trans.add_consumed_edge(n(17), edge(1600))

    plan_trans = topological_sort(g_trans)
    assert count_cuts(plan_trans.root) == 1
    assert plan_trans.root.index(CutContinuation()) < plan_trans.root.index(NodeItem(n(16)))

    # 30-node chain matching Breadboard's snapshot (cut before N22).
    g_chain = ExecutionGraph()
    for i in range(1, 31):
        g_chain.add_node(n(i), [n(i - 1)] if i > 1 else [])
        g_chain.set_hints(
            n(i), ExecutionHints.inline() if i % 3 != 0 else ExecutionHints()
        )
        if i % 2 == 0:
            g_chain.add_output_edge(n(i), edge(i * 100))

    plan_chain = topological_sort(g_chain)
    before = " ".join(f"N{i}" for i in range(1, 22))
    after = " ".join(f"N{i}" for i in range(22, 31))
    assert render(plan_chain.root) == f"{before} CUT {after}"

    # Force threshold (50) with sustained nonzero live state across 70 inline nodes.
    g_force = ExecutionGraph()
    for i in range(1, 71):
        g_force.add_node(n(i), [n(i - 1)] if i > 1 else [])
        g_force.set_hints(n(i), ExecutionHints.inline())
        g_force.add_output_edge(n(i), edge(i))
        g_force.add_consumed_edge(n(71), edge(i))
    g_force.add_node(n(71), [n(70)])

    plan_force = topological_sort(g_force)
    assert count_cuts(plan_force.root) == 1


def test_cut_continuation_clears_register_live_and_preserves_storage_frontier() -> None:
    g = ExecutionGraph()
    for i in range(1, 52):
        g.add_node(n(i), [n(i - 1)] if i > 1 else [])
        g.set_hints(n(i), ExecutionHints.inline())
        g.add_output_edge(n(i), edge(i))
        g.add_consumed_edge(n(77), edge(i))
    for i in range(52, 77):
        g.add_node(n(i), [n(i - 1)])
        g.set_hints(n(i), ExecutionHints.inline())
    g.add_node(n(77), [n(76)])
    g.set_hints(n(77), ExecutionHints.inline())

    observed_live: dict[NodeId, int] = {}
    observed_frontier: dict[NodeId, int] = {}

    class _RecordingFifo(FifoScheduler):
        def next_node(self, view: SortView) -> NodeId | None:
            nxt = super().next_node(view)
            if nxt is not None:
                observed_live[nxt] = view.live_count()
                observed_frontier[nxt] = view.storage_frontier_count()
            return nxt

    plan = topological_sort_with_scheduler(g, _RecordingFifo())
    cut_positions = [
        idx for idx, item in enumerate(plan.root) if isinstance(item, CutContinuation)
    ]
    assert len(cut_positions) == 2
    assert plan.root[cut_positions[0] + 1] == NodeItem(n(52))
    assert plan.root[cut_positions[1] + 1] == NodeItem(n(73))

    assert observed_live[n(52)] == 51
    assert observed_live[n(53)] == 0
    assert observed_frontier[n(52)] == 51
    assert observed_frontier[n(53)] == 51
    assert observed_frontier[n(74)] == 51
    assert observed_frontier[n(77)] == 51


def test_opaque_node_not_leaked_into_grandchild_frame() -> None:
    g = ExecutionGraph()
    g.add_external_event(e(1))

    g.add_node(n(1))
    g.set_node_type(n(1), EventHandler(event=e(1), triggered_events=(e(2),)))
    g.add_event(e(2), n(1))
    g.set_hints(n(1), ExecutionHints.inline())
    for ed in (101, 102, 103):
        g.add_output_edge(n(1), edge(ed))

    g.add_node(n(2))
    g.set_node_type(n(2), EventHandler(event=e(2)))

    # Opaque plain node depending on N1: must stay in E1, never leak into E2.
    g.add_node(n(10), [n(1)])

    for i in range(11, 14):
        g.add_node(n(i), [n(1)])
        g.set_hints(n(i), ExecutionHints.inline())
        g.add_output_edge(n(i), edge(i * 100))

    g.add_node(n(99), [n(10), n(11), n(12), n(13)])
    for i in range(11, 14):
        g.add_consumed_edge(n(99), edge(i * 100))

    plan = topological_sort(g)
    e1_frame = plan.find_root_frame(e(1))
    assert e1_frame is not None
    assert n(10) in e1_frame.nodes()
    e2_frame = e1_frame.find_subframe(e(2))
    assert e2_frame is not None
    assert n(10) not in e2_frame.nodes()
    assert plan.node_count() == 7


# ===== 10,000-Node / 1,000-Internal-Event Fixture =====


def _build_10k_benchmark_graph() -> ExecutionGraph:
    """Build a 10,000-node DAG with 1,000 internal events across 5-level nested chains."""
    rng = random.Random(42)
    g = ExecutionGraph()
    num_ext = 8
    for ev_id in range(1, num_ext + 1):
        g.add_external_event(e(ev_id))

    next_node = 1
    next_event = num_ext + 1
    next_edge = 1

    for branch in range(10):
        ext_ev = e((branch % num_ext) + 1)
        branch_nodes: list[int] = []
        active_chain_events: list[EventId] = [ext_ev]
        seg_start = 0

        for step in range(1000):
            nid = next_node
            next_node += 1

            deps: list[NodeId] = []
            if step == 0:
                deps = []
            elif step % 10 == 0:
                if len(active_chain_events) >= 5:
                    deps = [n(branch_nodes[0]), n(branch_nodes[-1])]
                else:
                    deps = [n(branch_nodes[-1])]
            elif step % 10 == 1:
                deps = [n(branch_nodes[-1])]
                seg_start = len(branch_nodes)
            else:
                pool = branch_nodes[max(seg_start, len(branch_nodes) - 8) :]
                k = min(len(pool), rng.choice([1, 1, 2]))
                deps = [n(d) for d in rng.sample(pool, k)]

            g.add_node(n(nid), deps)

            if step % 2 == 0:
                ed = edge(next_edge)
                next_edge += 1
                g.add_output_edge(n(nid), ed)
                if deps:
                    prev_outs = g.node_outputs.get(deps[0])
                    if prev_outs:
                        for p_edge in prev_outs:
                            g.add_consumed_edge(n(nid), p_edge)

            if step % 3 != 0:
                g.set_hints(n(nid), ExecutionHints.inline())

            emitted: tuple[EventId, ...] = ()
            if step % 10 == 0:
                ev = e(next_event)
                next_event += 1
                g.add_event(ev, n(nid))
                emitted = (ev,)

            if step == 0:
                g.set_node_type(n(nid), EventHandler(event=ext_ev, triggered_events=emitted))
            elif step % 10 == 1:
                target_ev = active_chain_events[-1]
                g.set_node_type(n(nid), EventHandler(event=target_ev, triggered_events=emitted))
            elif emitted:
                g.set_node_type(n(nid), PlainNode(triggered_events=emitted))

            if emitted:
                if len(active_chain_events) >= 5:
                    active_chain_events = [ext_ev, emitted[0]]
                else:
                    active_chain_events.append(emitted[0])

            branch_nodes.append(nid)

    assert len(g.nodes) == 10_000
    assert len(g.events) == 1_000
    return g


def test_10k_nodes_1k_internal_events_correctness_determinism_and_validate_flag() -> None:
    g = _build_10k_benchmark_graph()

    plan1 = topological_sort(g, validate=True)
    plan2 = topological_sort_with_scheduler(g, FscHeadroomScheduler())
    plan_unchecked = topological_sort(g, validate=False)

    validate_plan(plan1, g)
    validate_plan(plan_unchecked, g)
    assert plan1.node_count() == 10_000
    assert plan1 == plan2 == plan_unchecked
    assert max_frame_depth(plan1.root) == 5
