"""Unit tests for LiveVariableTracker, FscHeadroomScheduler, cut heuristics, and 10k-node perf."""

from __future__ import annotations

import random
from collections import deque
from collections.abc import Sequence

from tapeout.sort import (
    CutConfig,
    CutContinuation,
    EdgeId,
    EventHandler,
    EventId,
    ExecutionClass,
    ExecutionFrame,
    ExecutionGraph,
    ExecutionHints,
    ExecutionItem,
    ExecutionPlan,
    FifoScheduler,
    FscHeadroomScheduler,
    LiveVariableTracker,
    NodeId,
    NodeItem,
    PlainNode,
    SortContext,
    SortView,
    topological_sort,
    topological_sort_with_scheduler,
    validate_plan,
)


def n(i: int) -> NodeId:
    return NodeId(i)


def e(i: int) -> EventId:
    return EventId(i)


def edge(i: int) -> EdgeId:
    return EdgeId(i)


def render(items: Sequence[ExecutionItem]) -> str:
    parts: list[str] = []
    for item in items:
        if isinstance(item, NodeItem):
            parts.append(f"N{item.node_id}")
        elif isinstance(item, ExecutionFrame):
            parts.append(f"E{item.event_id}{{{render(item.items)}}}")
        else:
            parts.append("CUT")
    return " ".join(parts)


def count_cuts(items: Sequence[ExecutionItem]) -> int:
    total = 0
    for item in items:
        if isinstance(item, CutContinuation):
            total += 1
        elif isinstance(item, ExecutionFrame):
            total += count_cuts(item.items)
    return total


def max_frame_depth(items: Sequence[ExecutionItem]) -> int:
    best = 0
    stack: list[tuple[Sequence[ExecutionItem], int]] = [(items, 0)]
    while stack:
        seq, depth = stack.pop()
        if depth > best:
            best = depth
        for item in seq:
            if isinstance(item, ExecutionFrame):
                stack.append((item.items, depth + 1))
    return best


class _PlainView:
    """Thin SortView wrapper without SortContext fast-path attributes."""

    def __init__(self, inner: SortView) -> None:
        self._inner = inner

    def live_count(self) -> int:
        return self._inner.live_count()

    def storage_frontier_count(self) -> int:
        return self._inner.storage_frontier_count()

    def consumes_live(self, node: NodeId) -> bool:
        return self._inner.consumes_live(node)

    def storage_delta(self, node: NodeId) -> tuple[int, int]:
        return self._inner.storage_delta(node)

    def cut_epoch(self) -> int:
        return self._inner.cut_epoch()

    def execution_class(self, node: NodeId) -> ExecutionClass:
        return self._inner.execution_class(node)


# ===== LiveVariableTracker Unit Tests =====


def test_live_tracker_starts_empty_and_ignores_unconsumed_outputs() -> None:
    empty = LiveVariableTracker({}, {}, {})
    assert empty.count_live() == 0
    assert empty.count_storage_frontier() == 0
    assert empty.cut_epoch() == 0
    assert empty.live_edges() == frozenset()

    tracker = LiveVariableTracker(
        node_outputs={n(1): {edge(100)}},
        edge_consumers={},
        execution_hints={n(1): ExecutionHints.inline()},
    )
    assert tracker.compute_delta(n(1)) == 0
    assert tracker.storage_delta(n(1)) == (0, 0)
    tracker.mark_node_scheduled(n(1))
    assert tracker.count_live() == 0
    assert tracker.count_storage_frontier() == 0


def test_live_tracker_clobber_vs_storage_frontier_and_last_consumer() -> None:
    tracker = LiveVariableTracker(
        node_outputs={n(1): {edge(100)}},
        edge_consumers={n(2): {edge(100)}, n(3): {edge(100)}},
        execution_hints={
            n(1): ExecutionHints.inline(),
            n(2): ExecutionHints.inline(),
            # n(3) and n(99) default to OPAQUE_CALL
        },
    )

    assert tracker.compute_delta(n(1)) == 1
    assert tracker.storage_delta(n(1)) == (1, 0)
    tracker.mark_node_scheduled(n(1))
    assert tracker.count_live() == 1
    assert tracker.count_storage_frontier() == 1
    assert tracker.live_edges() == frozenset({edge(100)})
    assert tracker.consumes_live(n(2)) is True
    assert tracker.storage_delta(n(2)) == (0, 0)

    # First consumer runs (edge still needed by n(3)).
    tracker.mark_node_scheduled(n(2))
    assert tracker.count_live() == 1
    assert tracker.count_storage_frontier() == 1
    assert tracker.storage_delta(n(3)) == (0, 1)

    # Unmentioned opaque node 99 clobbers registers, NOT storage frontier.
    assert tracker.compute_delta(n(99)) == -1
    tracker.mark_node_scheduled(n(99))
    assert tracker.count_live() == 0
    assert tracker.count_storage_frontier() == 1
    assert tracker.consumes_live(n(3)) is False
    assert tracker.storage_delta(n(3)) == (0, 1)

    # Last consumer retires storage frontier edge.
    tracker.mark_node_scheduled(n(3))
    assert tracker.count_live() == 0
    assert tracker.count_storage_frontier() == 0


def test_live_tracker_diamond_and_clear_all_preserves_consumer_tracking() -> None:
    tracker = LiveVariableTracker(
        node_outputs={
            n(1): {edge(100)},
            n(2): {edge(200)},
            n(3): {edge(300)},
        },
        edge_consumers={
            n(2): {edge(100)},
            n(3): {edge(100)},
            n(4): {edge(200), edge(300)},
        },
        execution_hints={
            n(1): ExecutionHints.inline(),
            n(2): ExecutionHints.inline(),
            n(3): ExecutionHints.inline(),
            n(4): ExecutionHints.inline(),
        },
    )

    tracker.mark_node_scheduled(n(1))
    assert tracker.count_live() == 1
    tracker.mark_node_scheduled(n(2))
    assert tracker.count_live() == 2
    assert tracker.compute_delta(n(3)) == 0  # +1 (edge 300) -1 (edge 100 dies)
    tracker.mark_node_scheduled(n(3))
    assert tracker.count_live() == 2
    assert tracker.compute_delta(n(4)) == -2
    assert tracker.storage_delta(n(4)) == (0, 2)
    tracker.mark_node_scheduled(n(4))
    assert tracker.count_live() == 0
    assert tracker.count_storage_frontier() == 0

    # clear_all preserves consumer refcounts and notify_cut is additive only.
    t2 = LiveVariableTracker(
        node_outputs={n(1): {edge(100)}},
        edge_consumers={n(2): {edge(100)}, n(3): {edge(100)}},
        execution_hints={n(1): ExecutionHints.inline(), n(2): ExecutionHints.inline()},
    )
    t2.mark_node_scheduled(n(1))
    t2.notify_cut()
    assert t2.cut_epoch() == 1
    assert t2.count_live() == 1  # untouched by notify_cut
    t2.mark_node_scheduled(n(2))
    t2.clear_all()
    assert t2.count_live() == 0
    assert t2.count_storage_frontier() == 1
    t2.mark_node_scheduled(n(1))
    assert t2.count_live() == 1
    t2.mark_node_scheduled(n(3))
    assert t2.count_live() == 0
    assert t2.count_storage_frontier() == 0


def test_live_tracker_self_consumed_edge() -> None:
    # Sole consumer: node 1 both produces and consumes edge 100 -> immediately retired.
    # Predicted deltas must match actual live and storage-frontier changes (0 / (0, 0)).
    sole = LiveVariableTracker(
        node_outputs={n(1): {edge(100)}},
        edge_consumers={n(1): {edge(100)}},
        execution_hints={n(1): ExecutionHints.inline()},
    )
    live_before = sole.count_live()
    frontier_before = sole.count_storage_frontier()
    pred_live = sole.compute_delta(n(1))
    pred_created, pred_retired = sole.storage_delta(n(1))
    assert pred_live == 0
    assert (pred_created, pred_retired) == (0, 0)

    sole.mark_node_scheduled(n(1))
    assert sole.count_live() - live_before == pred_live
    assert sole.count_storage_frontier() - frontier_before == pred_created - pred_retired
    assert sole.count_live() == 0
    assert sole.count_storage_frontier() == 0

    # Re-marking after exhaustion must NOT resurrect edge 100.
    assert sole.compute_delta(n(1)) == 0
    assert sole.storage_delta(n(1)) == (0, 0)
    sole.mark_node_scheduled(n(1))
    assert sole.count_live() == 0
    assert sole.count_storage_frontier() == 0

    # Shared consumer: node 1 produces and consumes edge 100, and node 2 also consumes it.
    # Edge 100 must remain live/in-frontier until node 2 runs, with exact delta predictions.
    shared = LiveVariableTracker(
        node_outputs={n(1): {edge(100)}},
        edge_consumers={n(1): {edge(100)}, n(2): {edge(100)}},
        execution_hints={n(1): ExecutionHints.inline(), n(2): ExecutionHints.inline()},
    )
    assert shared.compute_delta(n(1)) == 1
    assert shared.storage_delta(n(1)) == (1, 0)
    shared.mark_node_scheduled(n(1))
    assert shared.count_live() == 1
    assert shared.count_storage_frontier() == 1
    assert shared.compute_delta(n(2)) == -1
    assert shared.storage_delta(n(2)) == (0, 1)

    shared.mark_node_scheduled(n(2))
    assert shared.count_live() == 0
    assert shared.count_storage_frontier() == 0

    # Re-marking producer node 1 after its last consumer (node 2) must NOT resurrect edge 100.
    assert shared.compute_delta(n(1)) == 0
    assert shared.storage_delta(n(1)) == (0, 0)
    shared.mark_node_scheduled(n(1))
    assert shared.count_live() == 0
    assert shared.count_storage_frontier() == 0

    # Inline sole-consumer self-consumed node after an opaque predecessor of weight 11
    # must NOT trigger a needless transition cut (compute_delta == 0, not > 0).
    g = ExecutionGraph()
    g.add_node(n(1))
    # OPAQUE_CALL, weight 11 > transition_threshold (10)
    g.set_hints(n(1), ExecutionHints(weight=11))
    g.add_node(n(2), [n(1)])
    g.set_hints(n(2), ExecutionHints.inline())
    g.add_output_edge(n(2), edge(100))
    g.add_consumed_edge(n(2), edge(100))

    plan = topological_sort(g)
    assert count_cuts(plan.root) == 0
    assert render(plan.root) == "N1 N2"


# ===== FscHeadroomScheduler Unit Tests =====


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
    for i in range(count):
        prod = n(900 + i)
        ed = edge(900 + i)
        g.add_node(prod)
        g.set_hints(prod, ExecutionHints.inline())
        g.add_output_edge(prod, ed)
        g.add_consumed_edge(n(899), ed)


def _drive_live(ctx: SortContext, count: int) -> None:
    for i in range(count):
        ctx.live_tracker.mark_node_scheduled(n(900 + i))


def test_headroom_reaches_oldest_inline_within_reach_and_stops_beyond() -> None:
    # 3 cohorts of 16 inline nodes (1..48): reach=2 reaches cohort 0 -> node 1.
    g = _build_inline_graph(list(range(1, 49)))
    ctx = SortContext(g)
    sched = FscHeadroomScheduler()
    sched.add_ready([n(i) for i in range(1, 49)], ctx)
    assert sched.next_node(ctx) == n(1)

    # 4 cohorts: node 1 is inline in cohort 0, 2..48 opaque, 49 inline in cohort 3.
    # Cohort 0 is beyond reach=2 from cohort 3, so newest cohort's node 49 is popped.
    g2 = ExecutionGraph()
    g2.add_node(n(1))
    g2.set_hints(n(1), ExecutionHints.inline())
    for nid in range(2, 49):
        _add_opaque(g2, nid)
    g2.add_node(n(49))
    g2.set_hints(n(49), ExecutionHints.inline())

    ctx2 = SortContext(g2)
    sched2 = FscHeadroomScheduler()
    sched2.add_ready([n(i) for i in range(1, 50)], ctx2)
    assert sched2.next_node(ctx2) == n(49)


def test_headroom_skips_old_opaque_and_handles_removed_middle() -> None:
    # Cohort 0: opaque 1..16, Cohort 1: inline 17..32, Cohort 2: inline 33.
    # Inline widening skips cohort 0 (all opaque), drains cohort 1 completely and
    # removes the emptied middle cohort, then drains cohort 2 (33), then opaque 1..16.
    g = ExecutionGraph()
    for nid in range(1, 17):
        _add_opaque(g, nid)
    for nid in range(17, 34):
        g.add_node(n(nid))
        g.set_hints(n(nid), ExecutionHints.inline())

    ctx = SortContext(g)
    sched = FscHeadroomScheduler()
    sched.add_ready([n(i) for i in range(1, 34)], ctx)

    for expected in range(17, 33):
        assert sched.next_node(ctx) == n(expected)
    assert sched.next_node(ctx) == n(33)
    assert sched.next_node(ctx) == n(1)


def test_headroom_gates_storage_cap_live_cap_and_cut_epoch() -> None:
    # Storage frontier at cap (32) closes widening -> pops newest cohort (node 17).
    g = _build_inline_graph(list(range(1, 33)))
    _wire_live_drivers(g, 32)
    ctx = SortContext(g)
    _drive_live(ctx, 32)
    ctx.live_tracker.mark_node_scheduled(n(9999))  # clear live, keep frontier=32
    assert ctx.live_count() == 0
    assert ctx.storage_frontier_count() == 32
    sched = FscHeadroomScheduler()
    sched.add_ready([n(i) for i in range(1, 33)], ctx)
    assert sched.next_node(ctx) == n(17)

    # Live count at cap (10) closes widening -> pops newest cohort (node 17).
    g_live = _build_inline_graph(list(range(1, 33)))
    _wire_live_drivers(g_live, 10)
    ctx_live = SortContext(g_live)
    _drive_live(ctx_live, 10)
    assert ctx_live.live_count() == 10
    sched_live = FscHeadroomScheduler()
    sched_live.add_ready([n(i) for i in range(1, 33)], ctx_live)
    assert sched_live.next_node(ctx_live) == n(17)

    # Cut epoch flips mode to opaque -> pops opaque node 4 ahead of inline 1..3.
    g_cut = _build_inline_graph([1, 2, 3])
    _add_opaque(g_cut, 4)
    ctx_cut = SortContext(g_cut)
    sched_cut = FscHeadroomScheduler()
    sched_cut.add_ready([n(1), n(2), n(3), n(4)], ctx_cut)
    ctx_cut.live_tracker.notify_cut()
    assert sched_cut.next_node(ctx_cut) == n(4)


def test_headroom_burst_break_interleaves_retiring_inline() -> None:
    # Cohort 0: inline 1..16 (retiring), Cohort 1: inline 17..32 (retiring),
    # Cohort 2: opaque 33..48 (newest cohort).
    # Drive opaque_run to 4 via 4 opaque pops first (after a cut flips mode to opaque),
    # then the 5th pop must break the opaque burst and specifically pick node 17
    # (first retiring inline node in the newest eligible cohort, Cohort 1) through
    # BOTH the fast SortContext view and the plain SortView fallback.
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

    for use_plain_view in (False, True):
        ctx = SortContext(g)
        for nid in range(1, 33):
            ctx.live_tracker.mark_node_scheduled(n(100 + nid))
        assert ctx.storage_frontier_count() == 32

        view: SortView = _PlainView(ctx) if use_plain_view else ctx
        sched = FscHeadroomScheduler()
        sched.add_ready([n(i) for i in range(1, 49)], view)
        ctx.live_tracker.notify_cut()  # flip to OPAQUE_CALL

        # First 4 pops consume opaque nodes 33..36 (reaching break_burst == 4).
        for expected in range(33, 37):
            assert sched.next_node(view) == n(expected)

        # 5th pop triggers burst break and specifically picks node 17.
        assert sched.next_node(view) == n(17)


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
    # 51 inline producers whose outputs are consumed at the end (node 77), then 25 inline
    # calls (52..76) with no outputs.
    # - Force cut fires before call 52, clearing register-live edges to 0 while preserving
    #   storage_frontier_count == 51.
    # - Because register-live is now 0, accumulation cut (threshold 20) fires before call 73.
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

    # After cut before call 52 (which runs before call 52 executes), call 53 observes
    # register-live cleared to 0 while storage_frontier stays 51 across both cuts.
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


# ===== 10,000-Node / 1,000-Internal-Event Performance Benchmark =====


def _build_10k_benchmark_graph() -> ExecutionGraph:
    """Build a 10,000-node DAG with 1,000 internal events across 5-level nested chains."""
    rng = random.Random(42)
    g = ExecutionGraph()
    num_ext = 8
    for ev_id in range(1, num_ext + 1):
        g.add_external_event(e(ev_id))

    # 10 parallel branches x 1,000 nodes each = 10,000 nodes total.
    # Each branch emits 100 internal events (total 1,000 internal events) arranged as
    # repeating 5-level nested chains (ext -> e1 -> e2 -> e3 -> e4), with every emitter
    # depending on the previous step (zero dependency-free plain emitters).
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
                # Every emitter depends on the previous step in the chain.
                # When resetting from depth 5 back to ext_ev, join with branch_nodes[0]
                # (anchored in ext_ev) so the emitter's LCA place is ext_ev.
                if len(active_chain_events) >= 5:
                    deps = [n(branch_nodes[0]), n(branch_nodes[-1])]
                else:
                    deps = [n(branch_nodes[-1])]
            elif step % 10 == 1:
                # Handler for the newly emitted internal event depends on its producer.
                deps = [n(branch_nodes[-1])]
                seg_start = len(branch_nodes)
            else:
                # Plain compute nodes depend on 1..2 recent nodes within the current segment
                # so they stay subsumed inside the active nested event frame.
                pool = branch_nodes[max(seg_start, len(branch_nodes) - 8) :]
                k = min(len(pool), rng.choice([1, 1, 2]))
                deps = [n(d) for d in rng.sample(pool, k)]

            g.add_node(n(nid), deps)

            # Wire data edges corresponding to deps for realistic live tracking.
            if step % 2 == 0:
                ed = edge(next_edge)
                next_edge += 1
                g.add_output_edge(n(nid), ed)
                if deps:
                    prev_outs = g.node_outputs.get(deps[0])
                    if prev_outs:
                        for p_edge in prev_outs:
                            g.add_consumed_edge(n(nid), p_edge)

            # Mix inline and opaque nodes (~65% inline, 35% opaque).
            if step % 3 != 0:
                g.set_hints(n(nid), ExecutionHints.inline())

            # Emit an internal event every 10 steps -> exactly 100 per branch = 1,000 total.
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


def test_10k_nodes_1k_internal_events_correctness_and_determinism() -> None:
    g = _build_10k_benchmark_graph()

    plan1 = topological_sort(g)
    plan2 = topological_sort_with_scheduler(g, FscHeadroomScheduler())

    validate_plan(plan1, g)
    assert plan1.node_count() == 10_000
    assert plan1 == plan2
    assert max_frame_depth(plan1.root) == 5


def _brute_force_breadboard_oracle(
    graph: ExecutionGraph,
    cut_config: CutConfig | None = None,
) -> ExecutionPlan:
    """Independent brute-force Breadboard sort oracle using FIFO scheduling.

    Scans all unscheduled nodes and all events directly on every step with zero path
    trie, cursor, heap, or active-index optimizations, serving as an airtight
    differential oracle for `SortContext`.
    """
    cfg = cut_config if cut_config is not None else CutConfig()
    all_nodes = sorted(graph.nodes.keys())
    all_events = sorted(set(graph.events.keys()) | graph.external_events)
    deps_map: dict[NodeId, frozenset[NodeId]] = {
        nid: frozenset(graph.nodes[nid]) for nid in all_nodes
    }

    tracker = LiveVariableTracker(
        graph.node_outputs, graph.edge_consumers, graph.execution_hints
    )
    scheduled: set[NodeId] = set()
    call_frame: dict[NodeId, int] = {}
    call_anchor: dict[NodeId, EventId | None] = {}
    frames: list[tuple[int | None, EventId | None]] = [(None, None)]
    event_parent: dict[EventId, EventId | None] = {
        ev: None for ev in graph.external_events
    }
    event_depth: dict[EventId, int] = {ev: 1 for ev in graph.external_events}

    def frame_events(f_idx: int) -> set[EventId]:
        out: set[EventId] = set()
        curr: int | None = f_idx
        while curr is not None:
            parent_idx, ev = frames[curr]
            if ev is not None:
                out.add(ev)
            curr = parent_idx
        return out

    def lca(evs: Sequence[EventId | None]) -> EventId | None:
        if not evs:
            return None
        shared = evs[0]
        for other in evs[1:]:
            if shared is None or other is None:
                return None
            while event_depth[shared] > event_depth[other]:
                shared = event_parent[shared]
                assert shared is not None
            while event_depth[other] > event_depth[shared]:
                other = event_parent[other]
                assert other is not None
            while shared != other:
                shared = event_parent[shared]
                other = event_parent[other]
                if shared is None or other is None:
                    return None
        return shared

    def plain_place(nid: NodeId) -> EventId | None:
        return lca([call_anchor[d] for d in deps_map[nid]])

    def deps_satisfied(nid: NodeId) -> bool:
        return deps_map[nid].issubset(scheduled)

    def node_weight(nid: NodeId) -> int:
        hints = graph.execution_hints.get(nid)
        return 1 if hints is None else hints.weight

    def node_materializes(nid: NodeId) -> bool:
        hints = graph.execution_hints.get(nid)
        return True if hints is None else hints.materializes

    weight_since_cut = 0
    prev_live = 0

    def run_frame(
        f_idx: int, cur_ev: EventId | None, saved_weight: int
    ) -> tuple[list[ExecutionItem], bool]:
        nonlocal weight_since_cut, prev_live
        items: list[ExecutionItem] = []
        ready_free: deque[NodeId] = deque()
        fifo: deque[NodeId] = deque()
        offered: set[NodeId] = set()
        has_mat = False

        def offer(nodes: Sequence[NodeId]) -> None:
            for nid in nodes:
                offered.add(nid)
                if node_weight(nid) == 0:
                    ready_free.append(nid)
                else:
                    fifo.append(nid)

        def pull_for_frame() -> list[NodeId]:
            handlers: list[NodeId] = []
            plains: list[NodeId] = []
            for nid in all_nodes:
                if nid in scheduled or nid in offered or not deps_satisfied(nid):
                    continue
                nt = graph.node_types[nid]
                if isinstance(nt, EventHandler):
                    if cur_ev is not None and nt.event == cur_ev:
                        handlers.append(nid)
                elif plain_place(nid) == cur_ev:
                    plains.append(nid)
            return handlers + plains

        def has_ready_handler(ev: EventId) -> bool:
            for nid in all_nodes:
                if nid in scheduled or not deps_satisfied(nid):
                    continue
                nt = graph.node_types[nid]
                if isinstance(nt, EventHandler) and nt.event == ev:
                    return True
            return False

        def find_next_event() -> EventId | None:
            if f_idx == 0:
                for ev in all_events:
                    if ev in graph.external_events and has_ready_handler(ev):
                        return ev
                for ev in all_events:
                    if (
                        ev in graph.events
                        and graph.events[ev] in scheduled
                        and has_ready_handler(ev)
                    ):
                        return ev
                held_events: list[EventId] = []
                for nid in all_nodes:
                    if nid in scheduled or not deps_satisfied(nid):
                        continue
                    if isinstance(graph.node_types[nid], PlainNode):
                        place = plain_place(nid)
                        if place is not None:
                            held_events.append(place)
                return min(held_events) if held_events else None

            open_set = frame_events(f_idx)
            for ev in all_events:
                if ev not in graph.events or ev in open_set:
                    continue
                prod = graph.events[ev]
                if prod not in scheduled:
                    continue
                if not open_set.issubset(frame_events(call_frame[prod])):
                    continue
                if has_ready_handler(ev):
                    return ev
            return None

        offer(pull_for_frame())

        while True:
            if ready_free:
                nid = ready_free.popleft()
            elif fifo:
                nid = fifo.popleft()
            else:
                pulled = pull_for_frame()
                if pulled:
                    offer(pulled)
                    continue
                next_ev = find_next_event()
                if next_ev is not None:
                    child_idx = len(frames)
                    frames.append((f_idx, next_ev))
                    parent_weight = weight_since_cut
                    weight_since_cut = 0
                    child_items, child_mat = run_frame(child_idx, next_ev, parent_weight)
                    items.append(
                        ExecutionFrame(event_id=next_ev, items=tuple(child_items))
                    )
                    if child_mat:
                        has_mat = True
                        tracker.clear_all()
                        weight_since_cut = 0
                        prev_live = 0
                        tracker.notify_cut()
                    else:
                        weight_since_cut = parent_weight
                    continue
                break

            w = node_weight(nid)
            if w != 0 and (
                weight_since_cut > cfg.force_threshold
                or (
                    prev_live == 0
                    and (
                        weight_since_cut > cfg.accumulation_threshold
                        or (
                            weight_since_cut > cfg.transition_threshold
                            and tracker.compute_delta(nid) > 0
                        )
                    )
                )
            ):
                items.append(CutContinuation())
                tracker.clear_all()
                prev_live = 0
                weight_since_cut = 0
                tracker.notify_cut()

            items.append(NodeItem(nid))
            if node_materializes(nid):
                has_mat = True
            scheduled.add(nid)
            tracker.mark_node_scheduled(nid)
            weight_since_cut += w
            prev_live = tracker.count_live()
            call_frame[nid] = f_idx
            call_anchor[nid] = cur_ev

            for ev_id in graph.node_types[nid].triggered_events:
                if graph.events.get(ev_id) == nid and ev_id not in event_depth:
                    event_parent[ev_id] = cur_ev
                    event_depth[ev_id] = 1 if cur_ev is None else event_depth[cur_ev] + 1

            # Offer newly unlocked direct dependents eligible for this frame in ascending ID order.
            newly_ready: list[NodeId] = []
            for cand in all_nodes:
                if cand in scheduled or cand in offered or nid not in deps_map[cand]:
                    continue
                if not deps_satisfied(cand):
                    continue
                nt = graph.node_types[cand]
                if isinstance(nt, EventHandler):
                    if cur_ev is not None and nt.event == cur_ev:
                        newly_ready.append(cand)
                elif plain_place(cand) == cur_ev:
                    newly_ready.append(cand)
            if newly_ready:
                offer(newly_ready)

        del saved_weight
        return items, has_mat

    root_items, _ = run_frame(0, None, 0)
    return ExecutionPlan(
        root=tuple(root_items),
        node_types=dict(graph.node_types),
        events=dict(graph.events),
        external_events=frozenset(graph.external_events),
    )


def _make_seeded_differential_graph(seed: int) -> ExecutionGraph:
    rng = random.Random(20_000 + seed)
    g = ExecutionGraph()
    num_ext = rng.randint(1, 4)
    for ev_id in range(1, num_ext + 1):
        g.add_external_event(e(ev_id))

    available_events: list[EventId] = [e(i) for i in range(1, num_ext + 1)]
    next_ev = num_ext + 1
    next_edge = 1
    num_nodes = rng.randint(8, 36)

    for i in range(1, num_nodes + 1):
        k = rng.randint(0, min(4, i - 1))
        deps = [n(d) for d in rng.sample(range(1, i), k)] if k > 0 else []
        g.add_node(n(i), deps)
        hint_roll = rng.random()
        if hint_roll < 0.5:
            g.set_hints(n(i), ExecutionHints.inline())
        elif hint_roll < 0.65:
            g.set_hints(n(i), ExecutionHints.synthetic())
        elif hint_roll < 0.72:
            g.set_hints(
                n(i),
                ExecutionHints(
                    execution_class=ExecutionClass.INLINE, weight=0, materializes=True
                ),
            )

        if rng.random() < 0.65:
            ed = edge(next_edge)
            next_edge += 1
            g.add_output_edge(n(i), ed)
        for dep in deps:
            for dep_edge in g.node_outputs.get(dep, ()):
                if rng.random() < 0.7:
                    g.add_consumed_edge(n(i), dep_edge)

        emitted: list[EventId] = []
        num_emit = rng.choices([0, 1, 2], weights=[68, 26, 6])[0]
        for _ in range(num_emit):
            ev = e(next_ev)
            next_ev += 1
            g.add_event(ev, n(i))
            emitted.append(ev)

        if available_events and rng.random() < 0.5:
            g.set_node_type(
                n(i),
                EventHandler(
                    event=rng.choice(available_events),
                    triggered_events=tuple(emitted),
                ),
            )
        elif emitted:
            g.set_node_type(n(i), PlainNode(triggered_events=tuple(emitted)))

        available_events.extend(emitted)

    return g


def test_200_seeded_graphs_differential_against_bruteforce_oracle() -> None:
    cut_cfg = CutConfig(
        transition_threshold=4,
        accumulation_threshold=8,
        force_threshold=16,
    )
    for seed in range(200):
        g = _make_seeded_differential_graph(seed)
        expected = _brute_force_breadboard_oracle(g, cut_config=cut_cfg)
        actual_fifo = topological_sort_with_scheduler(
            g, FifoScheduler(), cut_config=cut_cfg
        )
        validate_plan(expected, g)
        assert actual_fifo == expected, f"FIFO mismatch on seed {seed}"

        # Also validate FscHeadroomScheduler determinism on every graph.
        actual_headroom = topological_sort(g, cut_config=cut_cfg)
        validate_plan(actual_headroom, g)
        assert actual_headroom == topological_sort(g, cut_config=cut_cfg)


def test_validate_flag_parity_and_sortview_fallback() -> None:
    """`validate=False` and custom `SortView` fallback match the fast path identically."""
    g = _build_10k_benchmark_graph()
    plan_validated = topological_sort(g, validate=True)
    plan_unchecked = topological_sort(g, validate=False)
    assert plan_validated == plan_unchecked
    validate_plan(plan_unchecked, g)

    class _FallbackScheduler(FscHeadroomScheduler):
        def add_ready(self, nodes: list[NodeId], view: SortView) -> None:
            super().add_ready(nodes, _PlainView(view))

        def next_node(self, view: SortView) -> NodeId | None:
            return super().next_node(_PlainView(view))

    plan_fallback = topological_sort_with_scheduler(g, _FallbackScheduler())
    assert plan_fallback == plan_validated
