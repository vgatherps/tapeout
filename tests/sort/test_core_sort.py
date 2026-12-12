"""Tests for the core event-aware topological sort engine."""

from __future__ import annotations

import random
from collections import deque
from collections.abc import Sequence

import pytest

from tapeout.sort import (
    CutConfig,
    CutContinuation,
    EventHandler,
    EventId,
    ExecutionClass,
    ExecutionFrame,
    ExecutionGraph,
    ExecutionHints,
    ExecutionItem,
    ExecutionPlan,
    FifoScheduler,
    NodeId,
    NodeItem,
    PlainNode,
    SortError,
    SortView,
    topological_sort_with_scheduler,
    validate_graph,
    validate_plan,
)


def n(i: int) -> NodeId:
    return NodeId(i)


def e(i: int) -> EventId:
    return EventId(i)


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


class GraphBuilder:
    """Fluent test graph builder mirroring Breadboard's test DSL."""

    def __init__(self) -> None:
        self.graph = ExecutionGraph()

    def node(self, node_id: int, deps: Sequence[int] = ()) -> GraphBuilder:
        self.graph.add_node(n(node_id), [n(d) for d in deps])
        return self

    def event_handler(
        self,
        node_id: int,
        event_id: int,
        deps: Sequence[int] = (),
    ) -> GraphBuilder:
        self.graph.add_node(n(node_id), [n(d) for d in deps])
        self.graph.set_node_type(n(node_id), EventHandler(event=e(event_id)))
        return self

    def event(self, event_id: int, producer_id: int) -> GraphBuilder:
        ev = e(event_id)
        prod = n(producer_id)
        self.graph.add_event(ev, prod)
        existing = self.graph.node_types.get(prod)
        if isinstance(existing, EventHandler):
            self.graph.set_node_type(
                prod,
                EventHandler(
                    event=existing.event,
                    triggered_events=(*existing.triggered_events, ev),
                ),
            )
        elif isinstance(existing, PlainNode):
            self.graph.set_node_type(
                prod,
                PlainNode(triggered_events=(*existing.triggered_events, ev)),
            )
        else:
            self.graph.set_node_type(prod, PlainNode(triggered_events=(ev,)))
        return self

    def external_event(self, event_id: int) -> GraphBuilder:
        self.graph.add_external_event(e(event_id))
        return self

    def hints(self, node_id: int, hints: ExecutionHints) -> GraphBuilder:
        self.graph.set_hints(n(node_id), hints)
        return self

    def build(self) -> ExecutionGraph:
        return self.graph

    def sort(self, cut_config: CutConfig | None = None) -> ExecutionPlan:
        return topological_sort_with_scheduler(
            self.graph,
            FifoScheduler(),
            cut_config=cut_config if cut_config is not None else CutConfig(),
        )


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

    # 7. Negative or boolean ExecutionHints.weight
    g7 = ExecutionGraph()
    g7.add_node(n(1))
    g7.set_hints(n(1), ExecutionHints(weight=-1))
    with pytest.raises(SortError, match="invalid weight"):
        validate_graph(g7)

    g8 = ExecutionGraph()
    g8.add_node(n(1))
    g8.set_hints(n(1), ExecutionHints(weight=True))
    with pytest.raises(SortError, match="invalid weight"):
        validate_graph(g8)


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
    # Producer P (node 2) runs inside E1 -> E2 and produces internal E3.
    # E2 closes, E1 closes (so E2's frame instance is closed).
    # Later, E1 reopens (handler 4), E2 reopens (handler 5), and handler 6 of E3 becomes
    # ready inside the reopened E2 frame: E3 must be enterable inside reopened E2!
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
    # Handler N1 has in_degree == 0 and handler_id (1) < producer_id (10), so it is
    # seeded as ready before producer N10 runs. E1 must open only after N10 executes.
    plan = (
        GraphBuilder()
        .event_handler(1, 1)
        .node(10)
        .event(1, 10)
        .sort()
    )
    assert render(plan.root) == "N10 E1{N1}"


def test_enter_e3_inside_reopened_e1_without_reopening_e2() -> None:
    # Producer N2 runs inside E1 -> E2 and emits E3. Both frames close, E10 runs,
    # then E1 reopens (N4) and N6 (handler of E3) becomes ready without reopening E2.
    # Because {E1} <= PathEvents(P(E3)) = {E1, E2}, E3 must open directly inside E1.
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
    # N1 is NOT the registered producer of E1, yet lists E1 in triggered_events and runs
    # before registered producer N2. Pre-ready handler N3 must still wait until N2 runs.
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
    # 1 -> 2 (w=1), 1 -> 3 (w=0 copy), 1 -> 4 (w=1); 3 must emit before 2 and 4.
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
    # 15 real root nodes (weight 15), then a trivial frame containing only a synthetic
    # handler (weight=0, materializes=False), then 10 more real root nodes depending on
    # the synthetic handler + a root node.
    # Because the frame is trivial, cut weight MUST NOT reset at the frame exit, so the
    # accumulation threshold (20) triggers a cut during the second batch of root nodes!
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

    # Contrast: if handler 100 is weight=0 BUT materializes=True (e.g. inline copy),
    # the frame is LEGITIMATE and DOES reset cut tracking, so no cut occurs in 16..25.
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


# ===== Scheduler Contract Enforcement =====


def test_scheduler_contract_violations() -> None:
    # 1. Returns None while holding a ready call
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

    # 2. Returns a node it was not given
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

    # 3. Returns an already-scheduled node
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
        # Choose acyclic dependencies strictly from earlier nodes 1..i-1.
        max_deps = min(4, i - 1)
        k = rng.randint(0, max_deps)
        deps = [n(d) for d in rng.sample(range(1, i), k)] if k > 0 else []
        g.add_node(n(i), deps)

        # Randomly make this an EventHandler for an existing event (external or internal
        # produced by an earlier node, guaranteeing acyclicity with event order).
        if available_events and rng.random() < 0.45:
            ev = rng.choice(available_events)
            # Only require that producer (if internal) isn't a descendant (always true
            # since producer < i).
            assert event_producer_idx.get(ev, 0) < i
            g.set_node_type(n(i), EventHandler(event=ev))

        # Randomly emit 0..2 new internal events from node i.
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
                g.set_node_type(n(i), EventHandler(event=nt.event, triggered_events=tuple(emitted)))
            else:
                g.set_node_type(n(i), PlainNode(triggered_events=tuple(emitted)))

        # Mix execution hints (opaque, inline, synthetic, weight-0 materializing).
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

    # Removing one event from triggered_events must still be rejected.
    g.set_node_type(n(1), PlainNode(triggered_events=ev_ids[:-1]))
    with pytest.raises(SortError, match="does not trigger it"):
        validate_graph(g)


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

    # Reopen A after root X frame finishes; unlock all M Y handlers inside reopened A.
    reopen_a = 10_000
    b.event_handler(reopen_a, 1, [x_root_ids[-1]])
    for i in range(m):
        b.event_handler(20_000 + i, 1000 + i, [reopen_a])

    # Alternate X (nested inside A) and A handlers M times.
    prev = reopen_a
    for i in range(m):
        x_step = 30_000 + 2 * i
        a_step = 30_000 + 2 * i + 1
        b.event_handler(x_step, 3, [prev])
        b.event_handler(a_step, 1, [x_step])
        prev = a_step

    return b.build()


def test_adversarial_split_frame_reentry_avoids_quadratic_eligibility_checks() -> None:
    from tapeout.sort.engine import SortContext

    counts: dict[int, int] = {}
    for m in (100, 400):
        g = _build_adversarial_split_frame_graph(m)
        validate_graph(g)
        ctx = SortContext(g)
        root = ctx.run(FifoScheduler())
        plan = ExecutionPlan(
            root=root,
            node_types=dict(g.node_types),
            events=dict(g.events),
            external_events=frozenset(g.external_events),
        )
        validate_plan(plan, g)
        # Determinism check
        assert plan == topological_sort_with_scheduler(g, FifoScheduler())
        # Verify the adversarial topology actually exercised M reopened A->X subframes
        # while all M Y_i frames remained pending until root.
        e1_frames = [f for f in plan.root_frames() if f.event_id == e(1)]
        assert len(e1_frames) == 2
        assert sum(1 for sf in e1_frames[1].subframes() if sf.event_id == e(3)) == m
        assert sum(1 for f in plan.root_frames() if int(f.event_id) >= 1000) == m
        counts[m] = ctx._eligibility_checks

    # With canonical path IDs + per-path scan cursors, checks stay O(1) across M reentries.
    assert counts[100] <= 10
    assert counts[400] <= 10
    assert counts[400] == counts[100]


def test_frame_entry_resets_cut_weight_so_child_handler_has_no_leading_cut() -> None:
    # 21 opaque weight-1 calls at root (w_acc == 21 after call 21), last emits E1 with 1 handler.
    # Entering E1 resets weight_since_last_cut to 0, so E1{N22} has NO CutContinuation before N22.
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
    # 21 opaque weight-1 calls at root (w_acc == 21 after call 21), then a trivial frame
    # containing only a weight-0 materializes=False synthetic handler, then root call 22.
    # Entering E1 saves weight=21 and resets to 0; exiting trivial E1 restores weight=21,
    # so root call 22 still triggers a CutContinuation right before N22.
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


