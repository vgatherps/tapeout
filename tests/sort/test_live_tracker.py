"""Unit and randomized parity tests for `LiveVariableTracker`."""

from __future__ import annotations

import random

import pytest

from tapeout.sort import (
    EdgeId,
    ExecutionGraph,
    ExecutionHints,
    LiveVariableTracker,
    NodeId,
    SortError,
    topological_sort,
)
from tests.sort._helpers import count_cuts, edge, n, render
from tests.sort.test_differential_oracle import RefLiveTracker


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
    assert tracker.is_retiring_or_consumes_live(n(2)) is True
    assert tracker.storage_delta(n(2)) == (0, 0)

    # First consumer runs (edge still needed by n(3)).
    tracker.mark_node_scheduled(n(2))
    assert tracker.count_live() == 1
    assert tracker.count_storage_frontier() == 1
    assert tracker.storage_delta(n(3)) == (0, 1)
    assert tracker.is_retiring_or_consumes_live(n(3)) is True

    # Unmentioned opaque node 99 clobbers registers, NOT storage frontier.
    assert tracker.compute_delta(n(99)) == -1
    tracker.mark_node_scheduled(n(99))
    assert tracker.count_live() == 0
    assert tracker.count_storage_frontier() == 1
    assert tracker.consumes_live(n(3)) is False
    assert tracker.storage_delta(n(3)) == (0, 1)
    assert tracker.is_retiring_or_consumes_live(n(3)) is True

    # Last consumer retires storage frontier edge.
    tracker.mark_node_scheduled(n(3))
    assert tracker.count_live() == 0
    assert tracker.count_storage_frontier() == 0
    assert tracker.is_retiring_or_consumes_live(n(3)) is False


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

    # Re-marking producer node 1 after its last consumer must NOT resurrect edge 100.
    assert shared.compute_delta(n(1)) == 0
    assert shared.storage_delta(n(1)) == (0, 0)
    shared.mark_node_scheduled(n(1))
    assert shared.count_live() == 0
    assert shared.count_storage_frontier() == 0

    # Inline sole-consumer self-consumed node after an opaque predecessor of weight 11
    # must NOT trigger a needless transition cut.
    g = ExecutionGraph()
    g.add_node(n(1))
    g.set_hints(n(1), ExecutionHints(weight=11))
    g.add_node(n(2), [n(1)])
    g.set_hints(n(2), ExecutionHints.inline())
    g.add_output_edge(n(2), edge(100))
    g.add_consumed_edge(n(2), edge(100))

    plan = topological_sort(g)
    assert count_cuts(plan.root) == 0
    assert render(plan.root) == "N1 N2"


def test_live_tracker_wide_disjoint_node_constant_time_queries() -> None:
    width = 2000
    g = ExecutionGraph()
    g.add_node(n(1))
    g.set_hints(n(1), ExecutionHints(weight=11))
    g.add_node(n(2), [n(1)])
    g.set_hints(n(2), ExecutionHints.inline())
    g.add_node(n(3), [n(2)])
    g.set_hints(n(3), ExecutionHints.inline())

    for i in range(width):
        in_edge = edge(i + 1)
        out_edge = edge(width + i + 1)
        g.add_output_edge(n(1), in_edge)
        g.add_consumed_edge(n(2), in_edge)
        g.add_output_edge(n(2), out_edge)
        g.add_consumed_edge(n(3), out_edge)

    tracker = LiveVariableTracker(g.node_outputs, g.edge_consumers, g.execution_hints)
    tracker.mark_node_scheduled(n(1))
    assert tracker.count_live() == 0
    assert tracker.count_storage_frontier() == width

    ops_before_queries = tracker._maintenance_edge_ops
    assert tracker.compute_delta(n(2)) == width
    assert tracker.storage_delta(n(2)) == (width, width)
    assert tracker.is_retiring_or_consumes_live(n(2)) is True
    assert tracker._maintenance_edge_ops == ops_before_queries

    tracker.mark_node_scheduled(n(2))
    assert tracker.count_live() == width
    assert tracker.count_storage_frontier() == width

    assert tracker.compute_delta(n(3)) == -width
    assert tracker.storage_delta(n(3)) == (0, width)
    tracker.mark_node_scheduled(n(3))
    assert tracker.count_live() == 0
    assert tracker.count_storage_frontier() == 0

    plan = topological_sort(g)
    assert render(plan.root) == "N1 CUT N2 N3"


def test_live_tracker_mixed_self_consumer_node() -> None:
    tracker = LiveVariableTracker(
        node_outputs={
            n(1): {edge(1), edge(2)},
            n(2): {edge(10), edge(11), edge(20), edge(30)},
        },
        edge_consumers={
            n(2): {edge(1), edge(2), edge(20), edge(30)},
            n(3): {edge(2), edge(10), edge(30)},
        },
        execution_hints={
            n(1): ExecutionHints.inline(),
            n(2): ExecutionHints.inline(),
            n(3): ExecutionHints.inline(),
        },
    )

    tracker.mark_node_scheduled(n(1))
    assert tracker.count_live() == 2
    assert tracker.count_storage_frontier() == 2

    live_before = tracker.count_live()
    frontier_before = tracker.count_storage_frontier()
    pred_live = tracker.compute_delta(n(2))
    pred_created, pred_retired = tracker.storage_delta(n(2))
    assert pred_live == 1
    assert (pred_created, pred_retired) == (2, 1)

    tracker.mark_node_scheduled(n(2))
    assert tracker.count_live() - live_before == pred_live
    assert tracker.count_storage_frontier() - frontier_before == pred_created - pred_retired
    assert tracker.live_edges() == frozenset({edge(2), edge(10), edge(30)})
    assert tracker.count_storage_frontier() == 3

    # Clear register-live state while frontier still holds {2, 10, 30}.
    tracker.clear_all()
    assert tracker.compute_delta(n(2)) == 2
    assert tracker.storage_delta(n(2)) == (0, 0)

    assert tracker.storage_delta(n(3)) == (0, 3)
    tracker.mark_node_scheduled(n(3))
    assert tracker.count_live() == 0
    assert tracker.count_storage_frontier() == 0

    # After exhaustion, re-marking node 2 predicts 0 and resurrects nothing.
    assert tracker.compute_delta(n(2)) == 0
    assert tracker.storage_delta(n(2)) == (0, 0)
    tracker.mark_node_scheduled(n(2))
    assert tracker.count_live() == 0
    assert tracker.count_storage_frontier() == 0


def test_unknown_edge_consumer_in_inline_chain_rejected_at_sort_boundary() -> None:
    # 22-call inline chain where N1 produces an edge consumed only by nonexistent N999:
    # must fail pre-sort validation rather than silently keeping the edge live forever.
    g = ExecutionGraph()
    for i in range(1, 23):
        g.add_node(n(i), [n(i - 1)] if i > 1 else [])
        g.set_hints(n(i), ExecutionHints.inline())
    g.add_output_edge(n(1), edge(100))
    g.add_consumed_edge(n(999), edge(100))

    with pytest.raises(SortError, match="edge_consumers is missing from nodes"):
        topological_sort(g)


def test_multi_producer_edge_rejected_by_validate_graph_and_live_tracker() -> None:
    from tapeout.sort import validate_graph

    # Both consumed and unconsumed duplicate-producer edges must be rejected.
    g = ExecutionGraph()
    g.add_node(n(1))
    g.add_node(n(2))
    g.add_node(n(3), [n(1), n(2)])
    g.add_output_edge(n(1), edge(42))
    g.add_output_edge(n(2), edge(42))
    g.add_consumed_edge(n(3), edge(42))

    with pytest.raises(SortError, match=r"Edge 42 has multiple producers"):
        validate_graph(g)

    with pytest.raises(SortError, match=r"Edge 42 has multiple producers"):
        topological_sort(g)

    with pytest.raises(ValueError, match=r"Edge 42 has multiple producers"):
        LiveVariableTracker(g.node_outputs, g.edge_consumers, g.execution_hints)

    # Also verify rejection even when the duplicated edge has zero consumers.
    g_unconsumed = ExecutionGraph()
    g_unconsumed.add_node(n(1))
    g_unconsumed.add_node(n(2))
    g_unconsumed.add_output_edge(n(1), edge(99))
    g_unconsumed.add_output_edge(n(2), edge(99))
    with pytest.raises(SortError, match=r"Edge 99 has multiple producers"):
        validate_graph(g_unconsumed)
    with pytest.raises(ValueError, match=r"Edge 99 has multiple producers"):
        LiveVariableTracker(
            node_outputs={n(1): {edge(99)}, n(2): {edge(99)}},
            edge_consumers={},
            execution_hints={},
        )


def test_shared_edge_readers_scale_linearly_in_maintenance_edge_ops() -> None:
    """M readers reading K shared edges must incur strictly linear maintenance_edge_ops."""
    from tapeout.sort.engine import _sort_with_stats

    k_edges = 8
    ops_by_m: dict[int, int] = {}
    for m_readers in (100, 200, 400):
        g = ExecutionGraph()
        g.add_node(n(1))
        g.set_hints(n(1), ExecutionHints.inline())
        for e_i in range(1, k_edges + 1):
            g.add_output_edge(n(1), edge(e_i))

        for r in range(1, m_readers + 1):
            rid = 10 + r
            g.add_node(n(rid), [n(1)])
            # Interleave inline and opaque readers so both live hits and clear_all paths fire.
            if r % 5 == 0:
                g.set_hints(n(rid), ExecutionHints())
            else:
                g.set_hints(n(rid), ExecutionHints.inline())
            for e_i in range(1, k_edges + 1):
                g.add_consumed_edge(n(rid), edge(e_i))

        _, stats = _sort_with_stats(g)
        ops_by_m[m_readers] = stats.maintenance_edge_ops

    # Total edge incidences = K * M; maintenance_edge_ops must double when M doubles.
    assert ops_by_m[200] <= 2.1 * ops_by_m[100]
    assert ops_by_m[400] <= 2.1 * ops_by_m[200]


def _assert_tracker_equal(
    actual: LiveVariableTracker,
    ref: RefLiveTracker,
    nodes: list[NodeId],
    seed: int,
    step_label: str,
) -> None:
    assert actual.count_live() == ref.count_live(), (seed, step_label)
    assert actual.count_storage_frontier() == ref.count_storage_frontier(), (
        seed,
        step_label,
    )
    assert actual.live_edges() == ref.live_edges(), (seed, step_label)
    for nid in nodes:
        assert actual.consumes_live(nid) == ref.consumes_live(nid), (
            seed,
            step_label,
            nid,
        )
        assert actual.is_retiring_or_consumes_live(nid) == ref.is_retiring_or_consumes_live(
            nid
        ), (seed, step_label, nid)
        assert actual.storage_delta(nid) == ref.storage_delta(nid), (
            seed,
            step_label,
            nid,
        )
        assert actual.storage_frontier_delta(nid) == ref.storage_frontier_delta(nid), (
            seed,
            step_label,
            nid,
        )
        assert actual.compute_delta(nid) == ref.compute_delta(nid), (
            seed,
            step_label,
            nid,
        )


def test_live_tracker_dirty_nodes_on_fanout_and_clear_all() -> None:
    """XOR transition 2->1 and clear_all() must report exactly the affected sole consumer."""
    tracker = LiveVariableTracker(
        node_outputs={n(1): {edge(10)}},
        edge_consumers={n(2): {edge(10)}, n(3): {edge(10)}},
        execution_hints={
            n(1): ExecutionHints.inline(),
            n(2): ExecutionHints.inline(),
            n(3): ExecutionHints.inline(),
        },
    )
    assert tracker.drain_dirty_nodes() == ()

    # Producer activates edge(10) with 2 consumers -> neither is sole yet.
    tracker.mark_node_scheduled(n(1))
    assert tracker.drain_dirty_nodes() == ()

    # First consumer drops remaining 2 -> 1 -> n(3) becomes dirty sole consumer.
    tracker.mark_node_scheduled(n(2))
    assert tracker.drain_dirty_nodes() == (n(3),)
    assert tracker.drain_dirty_nodes() == ()
    assert tracker.compute_delta(n(3)) == -1
    assert tracker.storage_frontier_delta(n(3)) == -1

    # clear_all() drops edge(10) from live (keeping frontier) -> n(3) is dirty again.
    tracker.clear_all()
    assert tracker.drain_dirty_nodes() == (n(3),)
    assert tracker.compute_delta(n(3)) == 0
    assert tracker.storage_frontier_delta(n(3)) == -1


def test_200_seeded_randomized_live_tracker_parity_with_set_reference() -> None:
    """Exercise every incremental counter transition under the single-writer-per-EdgeId
    contract (including self-consumed edges with 1 or 2+ consumers, out-of-order consumers,
    clear_all, dirty-node notifications, and repeated marks) against `RefLiveTracker`."""
    for seed in range(200):
        rng = random.Random(70_000 + seed)
        num_nodes = rng.randint(4, 14)
        num_edges = rng.randint(3, 18)
        nodes = [n(i) for i in range(1, num_nodes + 1)]
        edges = [edge(i) for i in range(1, num_edges + 1)]

        outputs: dict[NodeId, set[EdgeId]] = {}
        consumers: dict[NodeId, set[EdgeId]] = {}
        hints: dict[NodeId, ExecutionHints] = {}
        for nid in nodes:
            if rng.random() < 0.65:
                hints[nid] = ExecutionHints.inline()
            else:
                hints[nid] = ExecutionHints()
        for ed in edges:
            # Single producer per EdgeId (matching Breadboard's (call, port) keying).
            prod = rng.choice(nodes)
            outputs.setdefault(prod, set()).add(ed)
            # Assign 0..4 consumers (naturally includes self-consumed sole & shared edges).
            k_cons = rng.randint(0, min(4, num_nodes))
            for cons in rng.sample(nodes, k=k_cons):
                consumers.setdefault(cons, set()).add(ed)

        actual = LiveVariableTracker(outputs, consumers, hints)
        ref = RefLiveTracker(outputs, consumers, hints)

        _assert_tracker_equal(actual, ref, nodes, seed, "init")
        order = list(nodes)
        rng.shuffle(order)
        scheduled: set[NodeId] = set()
        for step_i, nid in enumerate(order):
            actual.mark_node_scheduled(nid)
            ref.mark_node_scheduled(nid)
            scheduled.add(nid)
            _assert_tracker_equal(actual, ref, nodes, seed, f"mark-{step_i}-{nid}")
            # Every unscheduled node whose relevant delta changed must appear in dirty_nodes.
            actual_dirty = set(actual.drain_dirty_nodes())
            ref_dirty = set(ref.drain_dirty_nodes()) - scheduled
            assert ref_dirty <= actual_dirty, (seed, step_i, ref_dirty - actual_dirty)

            if rng.random() < 0.25:
                actual.clear_all()
                ref.clear_all()
                _assert_tracker_equal(actual, ref, nodes, seed, f"clear-{step_i}")
                actual_dirty = set(actual.drain_dirty_nodes())
                ref_dirty = set(ref.drain_dirty_nodes()) - scheduled
                assert ref_dirty <= actual_dirty, (seed, step_i, ref_dirty - actual_dirty)
            if rng.random() < 0.2:
                extra = rng.choice(nodes)
                actual.mark_node_scheduled(extra)
                ref.mark_node_scheduled(extra)
                scheduled.add(extra)
                _assert_tracker_equal(actual, ref, nodes, seed, f"remark-{step_i}-{extra}")
                actual.drain_dirty_nodes()
                ref.drain_dirty_nodes()
