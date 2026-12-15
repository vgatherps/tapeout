"""Tests for `WavefrontScheduler`, ILP interleaving, cut draining, and 10k-node scaling."""

from __future__ import annotations

import random

import pytest

from tapeout.sort import (
    CutConfig,
    CutContinuation,
    EventHandler,
    EventId,
    ExecutionGraph,
    ExecutionHints,
    FifoScheduler,
    NodeId,
    NodeItem,
    PlainNode,
    SortError,
    SortView,
    WavefrontConfig,
    WavefrontPolicy,
    WavefrontScheduler,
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


def _build_parallel_signal_chains(num_chains: int, depth: int) -> ExecutionGraph:
    """Build `num_chains` independent inline arithmetic pipelines of length `depth`."""
    g = ExecutionGraph()
    next_edge = 1
    for c in range(num_chains):
        base = c * depth
        for step in range(depth):
            nid = n(base + step + 1)
            deps = [n(base + step)] if step > 0 else []
            g.add_node(nid, deps)
            g.set_hints(nid, ExecutionHints.inline())
            if step > 0:
                g.add_consumed_edge(nid, edge(next_edge - 1))
            if step < depth - 1:
                g.add_output_edge(nid, edge(next_edge))
                next_edge += 1
    return g


def _add_opaque(g: ExecutionGraph, nid: int) -> None:
    g.add_node(n(nid))
    g.set_hints(n(nid), ExecutionHints())


# ===== WavefrontScheduler Unit Tests =====


def test_wavefront_expands_to_w_low_and_round_robins_parallel_chains() -> None:
    """With 8 independent chains of depth 4 and w_low=4, the scheduler opens 4 chains
    (delta=+1), interleaves them in lockstep FIFO order via bucket 0, and as soon as a
    chain retires (delta=-1) immediately refills the freed slot with the next chain."""
    g = _build_parallel_signal_chains(num_chains=8, depth=4)
    cfg = WavefrontConfig(w_low=4, w_high=6, drain_weight=100, opaque_drain_weight=50)
    plan = topological_sort(
        g,
        wavefront_config=cfg,
        cut_config=CutConfig(
            transition_threshold=100, accumulation_threshold=200, force_threshold=500
        ),
    )

    order = [item.node_id for item in plan.root if isinstance(item, NodeItem)]
    # Step 0 of first 4 chains opens live=4: N1, N5, N9, N13
    assert order[:4] == [n(1), n(5), n(9), n(13)]
    # Step 1 of those 4 chains cruises in bucket 0 FIFO round-robin: N2, N6, N10, N14
    assert order[4:8] == [n(2), n(6), n(10), n(14)]
    # Step 2 produces terminal sinks (delta=-1); each sink retires immediately and opens
    # the next waiting chain to keep the 4-wide wavefront full without stalling:
    assert order[8:14] == [n(3), n(4), n(17), n(7), n(8), n(21)]


def test_wavefront_drains_live_before_cut_for_zero_spill() -> None:
    """When approaching `drain_weight`, the scheduler stops expanding new chains so
    in-flight chains finish and hit `live == 0`, triggering a clean cut well before
    `force_threshold`."""
    g = _build_parallel_signal_chains(num_chains=20, depth=3)
    cfg = WavefrontConfig(w_low=4, w_high=6, drain_weight=15, opaque_drain_weight=10)
    cut_cfg = CutConfig(transition_threshold=10, accumulation_threshold=20, force_threshold=50)
    plan = topological_sort(g, wavefront_config=cfg, cut_config=cut_cfg)

    # Every chunk between cuts stays well below force_threshold=50 because live drains to 0.
    chunk_len = 0
    cuts = 0
    for item in plan.root:
        if isinstance(item, CutContinuation):
            assert chunk_len < cut_cfg.force_threshold
            chunk_len = 0
            cuts += 1
        elif isinstance(item, NodeItem):
            chunk_len += 1
    assert cuts >= 1


def test_wavefront_opaque_swap_only_at_live_zero_and_frontier_cap_retire() -> None:
    """Opaque calls never clobber an active inline register wavefront, run once live==0,
    and yield to retiring inline work when storage_frontier >= frontier_cap."""
    g = ExecutionGraph()
    # Producer N1 (inline) -> edge 10 -> consumer N2 (inline, delta=-1 once N1 runs).
    g.add_node(n(1))
    g.set_hints(n(1), ExecutionHints.inline())
    g.add_output_edge(n(1), edge(10))
    g.add_node(n(2), [n(1)])
    g.set_hints(n(2), ExecutionHints.inline())
    g.add_consumed_edge(n(2), edge(10))
    # Independent opaque node N3.
    _add_opaque(g, 3)

    # Start with N1 running (live=1); N2 and N3 are both ready -> N2 MUST run before N3.
    engine = _SortEngine(g)
    sched = WavefrontScheduler()
    engine._live_tracker.mark_node_scheduled(n(1))
    assert engine._view.live_count() == 1
    sched.add_ready([n(2), n(3)], engine._view)
    assert sched.next_node(engine._view) == n(2)
    assert sched.next_node(engine._view) == n(3)

    # At live==0 with low frontier, opaque runs ahead of inline.
    g2 = ExecutionGraph()
    g2.add_node(n(1))
    g2.set_hints(n(1), ExecutionHints.inline())
    _add_opaque(g2, 2)
    engine2 = _SortEngine(g2)
    sched2 = WavefrontScheduler()
    sched2.add_ready([n(1), n(2)], engine2._view)
    assert sched2.next_node(engine2._view) == n(2)
    assert sched2.next_node(engine2._view) == n(1)

    # At live==0 with frontier >= frontier_cap and a retiring inline node, inline breaks in.
    g3 = ExecutionGraph()
    g3.add_node(n(1))
    g3.set_hints(n(1), ExecutionHints())  # opaque producer -> frontier=1, live=0
    g3.add_output_edge(n(1), edge(10))
    g3.add_node(n(2), [n(1)])
    g3.set_hints(n(2), ExecutionHints.inline())
    g3.add_consumed_edge(n(2), edge(10))
    g3.add_node(n(3), [n(1)])
    g3.set_hints(n(3), ExecutionHints())

    # Works identically under production `_SortView` and independent `RefSortView`.
    for use_ref in (False, True):
        if not use_ref:
            eng = _SortEngine(g3)
            eng._live_tracker.mark_node_scheduled(n(1))
            view: SortView = eng._view
        else:
            rt = RefLiveTracker(g3.node_outputs, g3.edge_consumers, g3.execution_hints)
            rt.mark_node_scheduled(n(1))
            view = RefSortView(rt, g3.execution_hints)

        assert view.live_count() == 0
        assert view.storage_frontier_count() == 1
        assert view.storage_frontier_delta(n(2)) == -1
        sched3 = WavefrontScheduler(WavefrontConfig(frontier_cap=1))
        sched3.add_ready([n(2), n(3)], view)
        # N2 retires storage frontier while opaque N3 does not -> N2 breaks in first.
        assert sched3.next_node(view) == n(2)
        assert sched3.next_node(view) == n(3)


def test_wavefront_dirty_reposition_on_fanout_2_to_1() -> None:
    """When edge 10 drops from 2 consumers to 1, the surviving consumer is promoted in O(1)
    from bucket 0 to bucket -1 and runs ahead of another bucket-0 inline node."""
    g = ExecutionGraph()
    g.add_node(n(1))
    g.set_hints(n(1), ExecutionHints.inline())
    g.add_output_edge(n(1), edge(10))
    for cid in (2, 3, 4):
        g.add_node(n(cid), [n(1)])
        g.set_hints(n(cid), ExecutionHints.inline())
    g.add_consumed_edge(n(2), edge(10))
    g.add_consumed_edge(n(4), edge(10))

    engine = _SortEngine(g)
    engine._live_tracker.mark_node_scheduled(n(1))
    sched = WavefrontScheduler()
    # Initially N2, N3, N4 all have compute_delta == 0 -> all in bucket 0.
    sched.add_ready([n(2), n(3), n(4)], engine._view)
    assert sched.next_node(engine._view) == n(2)
    engine._live_tracker.mark_node_scheduled(n(2))
    # N4 is now sole consumer of live edge 10 (delta=-1), so it overtakes N3 (delta=0).
    assert sched.next_node(engine._view) == n(4)
    assert sched.next_node(engine._view) == n(3)


def test_wavefront_policy_reusable_and_single_instance_reuse_rejected() -> None:
    """`WavefrontPolicy` is stateless and reusable; reusing a `WavefrontScheduler` fails."""
    g = ExecutionGraph()
    g.add_node(n(1))
    g.set_hints(n(1), ExecutionHints.inline())
    g.add_node(n(2))
    g.set_hints(n(2), ExecutionHints())

    policy = WavefrontPolicy()
    reused_first = topological_sort_with_scheduler(g, policy)
    reused_second = topological_sort_with_scheduler(g, policy)
    fresh_first = topological_sort(g)

    assert reused_first == reused_second == fresh_first

    single_use = WavefrontScheduler()
    topological_sort_with_scheduler(g, single_use)
    with pytest.raises(SortError, match="WavefrontPolicy"):
        topological_sort_with_scheduler(g, single_use)


def test_subclassing_wavefront_scheduler_override_add_ready_runs_directly() -> None:
    """Subclassing `WavefrontScheduler` and overriding `add_ready` is invoked directly."""

    class ReversingWavefrontScheduler(WavefrontScheduler):
        def add_ready(self, nodes: list[NodeId], view: SortView) -> None:
            super().add_ready(list(reversed(nodes)), view)

    g = ExecutionGraph()
    for nid in (1, 2):
        g.add_node(n(nid))
        g.set_hints(n(nid), ExecutionHints.inline())

    plan_via_factory = topological_sort_with_scheduler(
        g, lambda: ReversingWavefrontScheduler()
    )
    assert render(plan_via_factory.root) == "N2 N1"

    direct = ReversingWavefrontScheduler()
    plan_via_instance = topological_sort_with_scheduler(g, direct)
    assert render(plan_via_instance.root) == "N2 N1"

    with pytest.raises(SortError, match="single-use"):
        topological_sort_with_scheduler(g, direct)


def _build_adversarial_fanout_graph(m: int) -> ExecutionGraph:
    """Adversarial fan-out graph: opaque producer P with M outputs, 4 inline readers
    consuming all M outputs, plus a chain of M opaque nodes."""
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


def test_adversarial_fanout_scales_linearly_and_matches_reference_oracle() -> None:
    ops_by_m: dict[int, int] = {}
    for m in (100, 200, 400):
        g = _build_adversarial_fanout_graph(m)
        plan, stats = _sort_with_stats(g)
        expected = brute_force_breadboard_oracle(g, scheduler_kind="wavefront")
        assert plan == expected
        ops_by_m[m] = stats.maintenance_edge_ops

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
    plan2 = topological_sort_with_scheduler(g, WavefrontScheduler())
    plan_unchecked = topological_sort(g, validate=False)

    validate_plan(plan1, g)
    validate_plan(plan_unchecked, g)
    assert plan1.node_count() == 10_000
    assert plan1 == plan2 == plan_unchecked
    assert max_frame_depth(plan1.root) == 5
