"""Unit tests for sort reachability and independent plan validation."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import pytest

from tapeout.sort import (
    EventHandler,
    ExecutionFrame,
    ExecutionGraph,
    ExecutionHints,
    ExecutionItem,
    ExecutionPlan,
    NodeItem,
    PlainNode,
    PlanValidationError,
    ReachabilityIndex,
    forward_closure,
    restrict_to,
    validate_plan,
)
from tests.sort._helpers import GraphBuilder, e, edge, n


def _call(i: int) -> NodeItem:
    return NodeItem(n(i))


def _frame(ev: int, items: list[ExecutionItem]) -> ExecutionFrame:
    return ExecutionFrame(event_id=e(ev), items=tuple(items))


def _make_plan(graph: ExecutionGraph, root: list[ExecutionItem]) -> ExecutionPlan:
    return ExecutionPlan(
        root=tuple(root),
        node_types=dict(graph.node_types),
        events=dict(graph.events),
        external_events=frozenset(graph.external_events),
    )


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


# ===== ReachabilityIndex, forward_closure, restrict_to =====


def test_reachability_index_from_relations_is_deterministic() -> None:
    idx = ReachabilityIndex.from_relations(
        dependency_edges=[(n(2), n(5)), (n(1), n(4)), (n(1), n(2))],
        event_handlers=[(e(2), n(9)), (e(1), n(5)), (e(1), n(3))],
        event_producers=[(e(2), n(1)), (e(1), n(1)), (e(3), n(2))],
    )
    assert list(idx.reverse_deps.keys()) == [n(1), n(2)]
    assert idx.reverse_deps[n(1)] == [n(2), n(4)]
    assert idx.reverse_deps[n(2)] == [n(5)]
    assert idx.event_handlers[e(1)] == [n(3), n(5)]
    assert idx.event_handlers[e(2)] == [n(9)]
    assert idx.produced_events_by_node[n(1)] == [e(1), e(2)]
    assert idx.produced_events_by_node[n(2)] == [e(3)]


def test_forward_closure_reaches_plain_dependents_and_produced_handlers_only() -> None:
    # Handler n(10) for e(2) data-depends on n(2) but must NOT enter e(1)'s closure.
    g = (
        GraphBuilder()
        .external_event(1)
        .external_event(2)
        .event_handler(1, 1)
        .node(2, [1])
        .event(3, 2)
        .event_handler(3, 3)
        .node(4, [3])
        .event_handler(10, 2, [2])
        .node(11, [10])
        .build()
    )
    assert forward_closure(g, [e(1)]) == {n(1), n(2), n(3), n(4)}
    idx = ReachabilityIndex.from_graph(g)
    assert forward_closure(g, [e(1)], index=idx) == {n(1), n(2), n(3), n(4)}
    assert forward_closure(g, [e(2)], index=idx) == {n(10), n(11)}


def test_restrict_to_filters_graph_and_rejects_invalid_subsets() -> None:
    b = (
        GraphBuilder()
        .external_event(1)
        .external_event(2)
        .event_handler(1, 1)
        .hints(1, ExecutionHints.inline())
        .event_handler(2, 2)
        .event(4, 2)
        .node(3, [1, 2])
        .event(3, 3)
        .event_handler(4, 3)
    )
    g = b.build()
    g.add_output_edge(n(1), edge(100))
    g.add_output_edge(n(2), edge(200))
    g.add_consumed_edge(n(3), edge(100))
    g.add_consumed_edge(n(3), edge(200))
    g.set_node_type(n(3), PlainNode(triggered_events=(e(3), e(4))))

    sub = restrict_to(g, {n(1), n(3), n(4)})
    assert set(sub.nodes.keys()) == {n(1), n(3), n(4)}
    assert sub.nodes[n(3)] == [n(1)]
    assert sub.events == {e(3): n(3)}
    assert sub.external_events == {e(1)}
    assert sub.node_types[n(3)] == PlainNode(triggered_events=(e(3),))
    assert sub.execution_hints == {n(1): ExecutionHints.inline()}
    assert sub.node_outputs == {n(1): {edge(100)}}
    assert sub.edge_consumers == {n(3): {edge(100)}}

    with pytest.raises(ValueError, match="not present"):
        restrict_to(g, {n(99)})
    with pytest.raises(ValueError, match="no external event or in-set producer"):
        restrict_to(g, {n(4)})


def test_forward_closure_seed_nodes_for_timer_callback_and_restrict_to() -> None:
    g = (
        GraphBuilder()
        .external_event(1)
        .event_handler(1, 1)
        .node(2, [1])
        .node(10)
        .event(5, 10)
        .node(11, [10])
        .event_handler(12, 5)
        .node(13, [12, 11])
        .event_handler(20, 1, [11])
        .build()
    )
    g.add_output_edge(n(10), edge(100))
    g.add_consumed_edge(n(11), edge(100))

    closure = forward_closure(g, seed_nodes=[n(10)])
    assert closure == {n(10), n(11), n(12), n(13)}

    sub = restrict_to(g, closure)
    assert set(sub.nodes.keys()) == {n(10), n(11), n(12), n(13)}
    assert sub.events == {e(5): n(10)}
    assert sub.external_events == set()
    assert sub.node_outputs == {n(10): {edge(100)}}
    assert sub.edge_consumers == {n(11): {edge(100)}}

    assert forward_closure(g, [e(1)], seed_nodes=[n(10)]) == {
        n(1), n(2), n(10), n(11), n(12), n(13), n(20),
    }
    with pytest.raises(ValueError, match="not present"):
        forward_closure(g, seed_nodes=[n(999)])


# ===== Independent Plan Validator (All 5 Rules) =====


@dataclass(frozen=True)
class _InvalidPlanCase:
    name: str
    build: Callable[[], tuple[ExecutionGraph, ExecutionPlan]]
    match: str


def _ext_and_internal_graph() -> ExecutionGraph:
    return (
        GraphBuilder()
        .node(1)
        .event(2, 1)
        .event_handler(2, 2)
        .external_event(1)
        .event_handler(3, 1)
        .build()
    )


def _invalid_plan_cases() -> list[_InvalidPlanCase]:
    def r1_missing() -> tuple[ExecutionGraph, ExecutionPlan]:
        g = GraphBuilder().node(1).node(2, [1]).build()
        return g, _make_plan(g, [_call(1)])

    def r1_duplicate() -> tuple[ExecutionGraph, ExecutionPlan]:
        g = GraphBuilder().node(1).build()
        return g, _make_plan(g, [_call(1), _call(1)])

    def r1_unknown_call() -> tuple[ExecutionGraph, ExecutionPlan]:
        g = GraphBuilder().node(1).build()
        return g, _make_plan(g, [_call(1), _call(99)])

    def r1_dep_order() -> tuple[ExecutionGraph, ExecutionPlan]:
        g = GraphBuilder().node(1).node(2, [1]).build()
        return g, _make_plan(g, [_call(2), _call(1)])

    def r1_wait_order() -> tuple[ExecutionGraph, ExecutionPlan]:
        # A reader can wait for a writer without sharing its trigger.
        g = GraphBuilder().external_event(1).event_handler(1, 1).node(2).build()
        g.order_after[n(2)] = {n(1)}
        _make_plan(g, [_frame(1, [_call(1)]), _call(2)]).validate(g)
        return g, _make_plan(g, [_call(2), _frame(1, [_call(1)])])

    def r1_unknown_event() -> tuple[ExecutionGraph, ExecutionPlan]:
        g = GraphBuilder().external_event(1).event_handler(2, 1).build()
        return g, _make_plan(g, [_frame(1, [_call(2)]), _frame(7, [])])

    def r1_bad_node_types() -> tuple[ExecutionGraph, ExecutionPlan]:
        g = GraphBuilder().external_event(1).event_handler(2, 1).build()
        return g, ExecutionPlan(
            (_frame(1, [_call(2)]),), {n(2): PlainNode()}, {}, frozenset({e(1)})
        )

    def r1_bad_events() -> tuple[ExecutionGraph, ExecutionPlan]:
        g = GraphBuilder().external_event(1).event_handler(2, 1).build()
        return g, ExecutionPlan(
            (_frame(1, [_call(2)]),), dict(g.node_types), {e(5): n(2)}, frozenset({e(1)})
        )

    def r1_bad_external_events() -> tuple[ExecutionGraph, ExecutionPlan]:
        g = GraphBuilder().external_event(1).event_handler(2, 1).build()
        return g, ExecutionPlan((_frame(1, [_call(2)]),), dict(g.node_types), {}, frozenset())

    def r1_dual_event() -> tuple[ExecutionGraph, ExecutionPlan]:
        g = GraphBuilder().external_event(3).node(1).event(3, 1).build()
        return g, _make_plan(g, [_call(1)])

    def r2_ext_nested() -> tuple[ExecutionGraph, ExecutionPlan]:
        g = _ext_and_internal_graph()
        return g, _make_plan(g, [_call(1), _frame(2, [_call(2), _frame(1, [_call(3)])])])

    def r2_self_enclosing() -> tuple[ExecutionGraph, ExecutionPlan]:
        g = GraphBuilder().external_event(1).event_handler(2, 1).event_handler(3, 1, [2]).build()
        return g, _make_plan(g, [_frame(1, [_call(2), _frame(1, [_call(3)])])])

    def r3_before_producer() -> tuple[ExecutionGraph, ExecutionPlan]:
        g = _ext_and_internal_graph()
        return g, _make_plan(g, [_frame(2, [_call(2)]), _call(1), _frame(1, [_call(3)])])

    def r3_enclosing_subset() -> tuple[ExecutionGraph, ExecutionPlan]:
        g = _ext_and_internal_graph()
        return g, _make_plan(g, [_call(1), _frame(1, [_call(3), _frame(2, [_call(2)])])])

    def r4_handler_at_root() -> tuple[ExecutionGraph, ExecutionPlan]:
        g = GraphBuilder().node(1).event(2, 1).event_handler(2, 2).build()
        return g, _make_plan(g, [_call(1), _call(2)])

    def r4_handler_wrong_frame() -> tuple[ExecutionGraph, ExecutionPlan]:
        g = (
            GraphBuilder()
            .external_event(1)
            .external_event(2)
            .event_handler(3, 1)
            .event_handler(4, 2)
            .build()
        )
        return g, _make_plan(g, [_frame(1, [_call(3), _call(4)]), _frame(2, [])])

    def r5_dep_free_in_frame() -> tuple[ExecutionGraph, ExecutionPlan]:
        g = GraphBuilder().external_event(1).event_handler(1, 1).node(2).build()
        return g, _make_plan(g, [_frame(1, [_call(1), _call(2)])])

    def r5_deeper_than_shared() -> tuple[ExecutionGraph, ExecutionPlan]:
        g = GraphBuilder().node(1).external_event(1).event_handler(2, 1).node(3, [1, 2]).build()
        return g, _make_plan(g, [_call(1), _frame(1, [_call(2), _call(3)])])

    def r5_shallower_than_shared() -> tuple[ExecutionGraph, ExecutionPlan]:
        g = GraphBuilder().external_event(1).event_handler(1, 1).node(2, [1]).build()
        return g, _make_plan(g, [_frame(1, [_call(1)]), _call(2)])

    def r5_pulse_counter_at_root() -> tuple[ExecutionGraph, ExecutionPlan]:
        g = _pulse_graph(1, 2)
        items: list[ExecutionItem] = [
            _frame(1, [_call(1), _call(2)]),
            _frame(2, [_call(3)]),
            _frame(9, [_call(4)]),
            _call(5),
        ]
        return g, _make_plan(g, items)

    def r5_pulse_counter_in_pulse() -> tuple[ExecutionGraph, ExecutionPlan]:
        g = _pulse_graph(1, 2)
        items: list[ExecutionItem] = [
            _frame(1, [_call(1), _call(2)]),
            _frame(2, [_call(3)]),
            _frame(9, [_call(4), _call(5)]),
        ]
        return g, _make_plan(g, items)

    return [
        _InvalidPlanCase("r1_missing", r1_missing, "rule 1.*every call exactly once"),
        _InvalidPlanCase("r1_duplicate", r1_duplicate, "rule 1.*every call exactly once"),
        _InvalidPlanCase("r1_unknown_call", r1_unknown_call, "rule 1.*known calls"),
        _InvalidPlanCase("r1_dep_order", r1_dep_order, "rule 1.*dependencies first"),
        _InvalidPlanCase("r1_wait_order", r1_wait_order, "rule 1.*dependencies first"),
        _InvalidPlanCase("r1_unknown_event", r1_unknown_event, "rule 1.*known events"),
        _InvalidPlanCase("r1_bad_node_types", r1_bad_node_types, "rule 1.*node_types"),
        _InvalidPlanCase("r1_bad_events", r1_bad_events, "rule 1.*events"),
        _InvalidPlanCase("r1_bad_ext_events", r1_bad_external_events, "rule 1.*external_events"),
        _InvalidPlanCase("r1_dual_event", r1_dual_event, "rule 1.*both as external"),
        _InvalidPlanCase("r2_ext_nested", r2_ext_nested, "rule 2.*external frames open at root"),
        _InvalidPlanCase("r2_self_enclosing", r2_self_enclosing, "rule 2.*encloses itself"),
        _InvalidPlanCase("r3_before_producer", r3_before_producer, "rule 3.*after its producer"),
        _InvalidPlanCase("r3_enclosing_subset", r3_enclosing_subset, "rule 3.*enclose the"),
        _InvalidPlanCase("r4_handler_at_root", r4_handler_at_root, "rule 4.*inside its event"),
        _InvalidPlanCase("r4_handler_wrong_frame", r4_handler_wrong_frame, "rule 4.*inside its"),
        _InvalidPlanCase("r5_dep_free_in_frame", r5_dep_free_in_frame, "rule 5"),
        _InvalidPlanCase("r5_deeper_than_shared", r5_deeper_than_shared, "rule 5"),
        _InvalidPlanCase("r5_shallower_than_shared", r5_shallower_than_shared, "rule 5"),
        _InvalidPlanCase("r5_pulse_at_root", r5_pulse_counter_at_root, "rule 5.*dependencies"),
        _InvalidPlanCase("r5_pulse_in_pulse", r5_pulse_counter_in_pulse, "rule 5.*dependencies"),
    ]


@pytest.mark.parametrize("case", _invalid_plan_cases(), ids=lambda c: c.name)
def test_validate_plan_rejects_rule_violations(case: _InvalidPlanCase) -> None:
    graph, plan = case.build()
    with pytest.raises(PlanValidationError, match=case.match):
        validate_plan(plan, graph)


def test_validate_plan_accepts_split_reopened_and_equivalent_closed_event_sets() -> None:
    # Rule 3 valid at root and nested inside producer's frame
    g_root = _ext_and_internal_graph()
    validate_plan(
        _make_plan(g_root, [_call(1), _frame(2, [_call(2)]), _frame(1, [_call(3)])]), g_root
    )

    g_nested = (
        GraphBuilder()
        .external_event(1)
        .event_handler(1, 1)
        .node(2, [1])
        .event(2, 2)
        .event_handler(3, 2)
        .build()
    )
    validate_plan(
        _make_plan(g_nested, [_frame(1, [_call(1), _call(2), _frame(2, [_call(3)])])]),
        g_nested,
    )

    # Rule 5 valid across reopened external frame and equivalent closed event sets
    g_reopen = (
        GraphBuilder()
        .node(3)
        .external_event(1)
        .event_handler(1, 1)
        .node(2, [1, 3])
        .event_handler(4, 1, [2])
        .node(5, [1, 4])
        .build()
    )
    validate_plan(
        _make_plan(
            g_reopen,
            [_call(3), _frame(1, [_call(1)]), _call(2), _frame(1, [_call(4), _call(5)])],
        ),
        g_reopen,
    )

    g_equiv = (
        GraphBuilder()
        .external_event(1)
        .external_event(2)
        .event_handler(1, 1)
        .event(3, 1)
        .event_handler(2, 2)
        .event_handler(4, 3, [2])
        .event_handler(6, 1, [4])
        .event_handler(3, 3, [6])
        .node(5, [3, 4])
        .build()
    )
    validate_plan(
        _make_plan(
            g_equiv,
            [
                _frame(1, [_call(1)]),
                _frame(2, [_call(2)]),
                _frame(3, [_call(4)]),
                _frame(1, [_call(6), _frame(3, [_call(3)])]),
                _frame(3, [_call(5)]),
            ],
        ),
        g_equiv,
    )


def test_deep_nested_event_chain_iterative_traversal() -> None:
    depth = 1200
    g = ExecutionGraph()
    g.add_external_event(e(0))
    for i in range(depth):
        g.add_node(n(i))
        if i + 1 < depth:
            g.set_node_type(n(i), EventHandler(event=e(i), triggered_events=(e(i + 1),)))
            g.add_event(e(i + 1), n(i))
        else:
            g.set_node_type(n(i), EventHandler(event=e(i)))

    current: ExecutionFrame = _frame(depth - 1, [_call(depth - 1)])
    for i in range(depth - 2, -1, -1):
        current = _frame(i, [_call(i), current])

    plan = _make_plan(g, [current])
    validate_plan(plan, g)
    assert plan.all_nodes() == [n(i) for i in range(depth)]
