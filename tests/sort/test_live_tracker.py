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
    assert tracker.storage_delta(n(3)) == (0, 1)

    # Last consumer retires storage frontier edge.
    tracker.mark_node_scheduled(n(3))
    assert tracker.count_live() == 0
    assert tracker.count_storage_frontier() == 0


def test_live_tracker_diamond_and_clear_all_preserves_consumer_tracking() -> None:
    tracker = LiveVariableTracker(
        node_outputs={n(1): {edge(100)}, n(2): {edge(200)}, n(3): {edge(300)}},
        edge_consumers={n(2): {edge(100)}, n(3): {edge(100)}, n(4): {edge(200), edge(300)}},
        execution_hints={n(i): ExecutionHints.inline() for i in range(1, 5)},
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

    # clear_all preserves consumer refcounts.
    t2 = LiveVariableTracker(
        node_outputs={n(1): {edge(100)}},
        edge_consumers={n(2): {edge(100)}, n(3): {edge(100)}},
        execution_hints={n(1): ExecutionHints.inline(), n(2): ExecutionHints.inline()},
    )
    t2.mark_node_scheduled(n(1))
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
    assert sole.compute_delta(n(1)) == 0
    assert sole.storage_delta(n(1)) == (0, 0)
    sole.mark_node_scheduled(n(1))
    assert sole.count_live() == 0
    assert sole.count_storage_frontier() == 0

    # Re-marking after exhaustion must NOT resurrect edge 100.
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


def test_live_tracker_wide_disjoint_node_queries_and_transition_cut() -> None:
    width = 200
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
    assert tracker.compute_delta(n(2)) == width
    assert tracker.storage_delta(n(2)) == (width, width)

    tracker.mark_node_scheduled(n(2))
    assert tracker.count_live() == width
    assert tracker.count_storage_frontier() == width
    assert tracker.compute_delta(n(3)) == -width
    assert tracker.storage_delta(n(3)) == (0, width)

    tracker.mark_node_scheduled(n(3))
    assert tracker.count_live() == 0
    assert tracker.count_storage_frontier() == 0
    assert render(topological_sort(g).root) == "N1 CUT N2 N3"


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
        execution_hints={n(i): ExecutionHints.inline() for i in range(1, 4)},
    )

    tracker.mark_node_scheduled(n(1))
    assert tracker.count_live() == 2
    assert tracker.count_storage_frontier() == 2
    assert tracker.compute_delta(n(2)) == 1
    assert tracker.storage_delta(n(2)) == (2, 1)

    tracker.mark_node_scheduled(n(2))
    assert tracker.live_edges() == frozenset({edge(2), edge(10), edge(30)})
    assert tracker.count_storage_frontier() == 3

    tracker.clear_all()
    assert tracker.compute_delta(n(2)) == 2
    assert tracker.storage_delta(n(2)) == (0, 0)
    assert tracker.storage_delta(n(3)) == (0, 3)

    tracker.mark_node_scheduled(n(3))
    assert tracker.count_live() == 0
    assert tracker.count_storage_frontier() == 0
    assert tracker.compute_delta(n(2)) == 0
    assert tracker.storage_delta(n(2)) == (0, 0)
    tracker.mark_node_scheduled(n(2))
    assert tracker.count_live() == 0
    assert tracker.count_storage_frontier() == 0


def test_unknown_edge_consumer_and_multi_producer_edge_rejected() -> None:
    from tapeout.sort import validate_graph

    g_missing = ExecutionGraph()
    for i in range(1, 4):
        g_missing.add_node(n(i), [n(i - 1)] if i > 1 else [])
        g_missing.set_hints(n(i), ExecutionHints.inline())
    g_missing.add_output_edge(n(1), edge(100))
    g_missing.add_consumed_edge(n(999), edge(100))
    with pytest.raises(SortError, match="edge_consumers is missing from nodes"):
        topological_sort(g_missing)

    g = ExecutionGraph()
    g.add_node(n(1))
    g.add_node(n(2))
    g.add_node(n(3), [n(1), n(2)])
    g.add_output_edge(n(1), edge(42))
    g.add_output_edge(n(2), edge(42))
    g.add_consumed_edge(n(3), edge(42))

    with pytest.raises(SortError, match=r"Edge 42 has multiple producers"):
        validate_graph(g)
    with pytest.raises(ValueError, match=r"Edge 42 has multiple producers"):
        LiveVariableTracker(g.node_outputs, g.edge_consumers, g.execution_hints)

    # Rejection holds even when the duplicated edge has zero consumers.
    with pytest.raises(ValueError, match=r"Edge 99 has multiple producers"):
        LiveVariableTracker(
            node_outputs={n(1): {edge(99)}, n(2): {edge(99)}},
            edge_consumers={},
            execution_hints={},
        )


def _assert_tracker_equal(
    actual: LiveVariableTracker,
    ref: RefLiveTracker,
    nodes: list[NodeId],
    seed: int,
    step_label: str,
) -> None:
    assert actual.count_live() == ref.count_live(), (seed, step_label)
    assert actual.count_storage_frontier() == ref.count_storage_frontier(), (seed, step_label)
    assert actual.live_edges() == ref.live_edges(), (seed, step_label)
    for nid in nodes:
        assert actual.storage_delta(nid) == ref.storage_delta(nid), (seed, step_label, nid)
        assert actual.storage_frontier_delta(nid) == ref.storage_frontier_delta(nid), (
            seed,
            step_label,
            nid,
        )
        assert actual.compute_delta(nid) == ref.compute_delta(nid), (seed, step_label, nid)


def test_live_tracker_dirty_nodes_on_fanout_and_clear_all() -> None:
    """XOR transition 2->1 and clear_all() must report exactly the affected sole consumer."""
    tracker = LiveVariableTracker(
        node_outputs={n(1): {edge(10)}},
        edge_consumers={n(2): {edge(10)}, n(3): {edge(10)}},
        execution_hints={n(i): ExecutionHints.inline() for i in range(1, 4)},
    )
    assert tracker.drain_dirty_nodes() == ()

    tracker.mark_node_scheduled(n(1))
    assert tracker.drain_dirty_nodes() == ()

    tracker.mark_node_scheduled(n(2))
    assert tracker.drain_dirty_nodes() == (n(3),)
    assert tracker.drain_dirty_nodes() == ()
    assert tracker.compute_delta(n(3)) == -1
    assert tracker.storage_frontier_delta(n(3)) == -1

    tracker.clear_all()
    assert tracker.drain_dirty_nodes() == (n(3),)
    assert tracker.compute_delta(n(3)) == 0
    assert tracker.storage_frontier_delta(n(3)) == -1


def test_seeded_randomized_live_tracker_parity_with_set_reference() -> None:
    """Exercise every incremental counter transition under the single-writer-per-EdgeId
    contract against `RefLiveTracker`."""
    for seed in range(40):
        rng = random.Random(70_000 + seed)
        num_nodes = rng.randint(4, 14)
        num_edges = rng.randint(3, 18)
        nodes = [n(i) for i in range(1, num_nodes + 1)]
        edges = [edge(i) for i in range(1, num_edges + 1)]

        outputs: dict[NodeId, set[EdgeId]] = {}
        consumers: dict[NodeId, set[EdgeId]] = {}
        hints: dict[NodeId, ExecutionHints] = {
            nid: ExecutionHints.inline() if rng.random() < 0.65 else ExecutionHints()
            for nid in nodes
        }
        for ed in edges:
            prod = rng.choice(nodes)
            outputs.setdefault(prod, set()).add(ed)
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
