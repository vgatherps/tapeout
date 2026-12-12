"""Unit tests for sort core types, reachability, PlanGuards, and independent plan validation."""

from __future__ import annotations

import pytest

from tapeout.sort import (
    CutContinuation,
    EdgeId,
    EventChains,
    EventHandler,
    EventId,
    ExecutionClass,
    ExecutionFrame,
    ExecutionGraph,
    ExecutionHints,
    ExecutionItem,
    ExecutionPlan,
    NodeId,
    NodeItem,
    PlainNode,
    PlanGuards,
    PlanValidationError,
    ReachabilityIndex,
    forward_closure,
    nodes_in_execution_order,
    restrict_to,
    validate_plan,
)


def n(i: int) -> NodeId:
    return NodeId(i)


def e(i: int) -> EventId:
    return EventId(i)


def edge(i: int) -> EdgeId:
    return EdgeId(i)


def call(i: int) -> NodeItem:
    return NodeItem(n(i))


def frame(ev: int, items: list[ExecutionItem]) -> ExecutionFrame:
    return ExecutionFrame(event_id=e(ev), items=tuple(items))


def make_plan(graph: ExecutionGraph, root: list[ExecutionItem]) -> ExecutionPlan:
    return ExecutionPlan(
        root=tuple(root),
        node_types=dict(graph.node_types),
        events=dict(graph.events),
        external_events=frozenset(graph.external_events),
    )


def add_event_with_trigger(graph: ExecutionGraph, event_id: int, producer_id: int) -> None:
    ev = e(event_id)
    prod = n(producer_id)
    graph.add_event(ev, prod)
    existing = graph.node_types.get(prod)
    if isinstance(existing, EventHandler):
        graph.set_node_type(
            prod,
            EventHandler(
                event=existing.event,
                triggered_events=(*existing.triggered_events, ev),
            ),
        )
    elif isinstance(existing, PlainNode):
        graph.set_node_type(
            prod,
            PlainNode(triggered_events=(*existing.triggered_events, ev)),
        )
    else:
        graph.set_node_type(prod, PlainNode(triggered_events=(ev,)))


# ===== Core Types & Plan Helpers =====


def test_execution_hints_defaults_and_constructors() -> None:
    default = ExecutionHints()
    assert default.execution_class == ExecutionClass.OPAQUE_CALL
    assert default.weight == 1
    assert default.materializes is True

    inline = ExecutionHints.inline()
    assert inline.execution_class == ExecutionClass.INLINE
    assert inline.weight == 1
    assert inline.materializes is True

    synth = ExecutionHints.synthetic()
    assert synth.execution_class == ExecutionClass.INLINE
    assert synth.weight == 0
    assert synth.materializes is False


def test_graph_builder_helpers_and_plan_queries() -> None:
    g = ExecutionGraph()
    g.add_external_event(e(1))
    g.add_node(n(1))
    g.set_hints(n(1), ExecutionHints.inline())
    g.add_output_edge(n(1), edge(10))
    g.add_node(n(2), [n(1)])
    g.set_node_type(n(2), EventHandler(event=e(1), triggered_events=(e(2),)))
    g.add_event(e(2), n(2))
    g.add_consumed_edge(n(2), edge(10))
    g.add_node(n(3))
    g.set_node_type(n(3), EventHandler(event=e(2)))

    assert g.nodes[n(2)] == [n(1)]
    assert g.execution_hints[n(1)] == ExecutionHints.inline()
    assert g.node_outputs[n(1)] == {edge(10)}
    assert g.edge_consumers[n(2)] == {edge(10)}

    inner = frame(2, [call(3)])
    outer = frame(1, [call(2), CutContinuation(), inner])
    plan = make_plan(g, [call(1), CutContinuation(), outer])

    assert plan.all_nodes() == [n(1), n(2), n(3)]
    assert nodes_in_execution_order(plan.root) == [n(1), n(2), n(3)]
    assert plan.node_count() == 3
    assert plan.root_nodes() == [n(1)]
    assert plan.root_frames() == [outer]
    assert plan.find_root_frame(e(1)) == outer
    assert plan.find_root_frame(e(99)) is None
    assert outer.nodes() == [n(2)]
    assert outer.subframes() == [inner]
    assert outer.find_subframe(e(2)) == inner
    assert outer.find_subframe(e(99)) is None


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
    # External e(1) -> handler n(1) -> plain n(2) -> produces e(3) -> handler n(3) -> plain n(4)
    # External e(2) -> handler n(10) which ALSO data-depends on n(2)!
    # Forward closure from {e(1)} must NOT pull in n(10) via reverse_deps because n(10)
    # is an EventHandler for e(2), which was not triggered.
    g = ExecutionGraph()
    g.add_external_event(e(1))
    g.add_external_event(e(2))
    g.add_node(n(1))
    g.set_node_type(n(1), EventHandler(event=e(1)))
    g.add_node(n(2), [n(1)])
    add_event_with_trigger(g, 3, 2)
    g.add_node(n(3))
    g.set_node_type(n(3), EventHandler(event=e(3)))
    g.add_node(n(4), [n(3)])
    g.add_node(n(10), [n(2)])
    g.set_node_type(n(10), EventHandler(event=e(2)))
    g.add_node(n(11), [n(10)])

    closure = forward_closure(g, [e(1)])
    assert closure == {n(1), n(2), n(3), n(4)}

    # With prebuilt index produces identical set
    idx = ReachabilityIndex.from_graph(g)
    assert forward_closure(g, [e(1)], index=idx) == {n(1), n(2), n(3), n(4)}
    assert forward_closure(g, [e(2)], index=idx) == {n(10), n(11)}


def test_restrict_to_filters_graph_and_edges_cleanly() -> None:
    g = ExecutionGraph()
    g.add_external_event(e(1))
    g.add_external_event(e(2))

    # Branch 1 (kept)
    g.add_node(n(1))
    g.set_node_type(n(1), EventHandler(event=e(1)))
    g.set_hints(n(1), ExecutionHints.inline())
    g.add_output_edge(n(1), edge(100))

    # Branch 2 (dropped)
    g.add_node(n(2))
    g.set_node_type(n(2), EventHandler(event=e(2)))
    g.add_output_edge(n(2), edge(200))

    # Node 3 depends on both n(1) and n(2), consumes both edges,
    # and triggers e(3) (kept) and e(4) (dropped).
    g.add_node(n(3), [n(1), n(2)])
    g.add_consumed_edge(n(3), edge(100))
    g.add_consumed_edge(n(3), edge(200))
    add_event_with_trigger(g, 3, 3)
    # Also attach a trigger to e(4) whose producer is dropped n(2)
    add_event_with_trigger(g, 4, 2)
    g.set_node_type(n(3), PlainNode(triggered_events=(e(3), e(4))))

    # Handler for e(3) (kept)
    g.add_node(n(4))
    g.set_node_type(n(4), EventHandler(event=e(3)))

    sub = restrict_to(g, {n(1), n(3), n(4)})
    assert set(sub.nodes.keys()) == {n(1), n(3), n(4)}
    assert sub.nodes[n(3)] == [n(1)]  # n(2) filtered out
    assert sub.events == {e(3): n(3)}  # e(4) dropped
    assert sub.external_events == {e(1)}  # e(2) dropped (no retained handler)
    assert sub.node_types[n(3)] == PlainNode(triggered_events=(e(3),))
    assert sub.execution_hints == {n(1): ExecutionHints.inline()}
    assert sub.node_outputs == {n(1): {edge(100)}}
    assert sub.edge_consumers == {n(3): {edge(100)}}  # edge(200) dropped


def test_restrict_to_rejects_unknown_node_and_orphaned_handler() -> None:
    g = ExecutionGraph()
    g.add_node(n(1))
    add_event_with_trigger(g, 1, 1)
    g.add_node(n(2))
    g.set_node_type(n(2), EventHandler(event=e(1)))

    with pytest.raises(ValueError, match="not present"):
        restrict_to(g, {n(99)})

    # Keeping handler n(2) without producer n(1) must fail
    with pytest.raises(ValueError, match="no external event or in-set producer"):
        restrict_to(g, {n(2)})


# ===== EventChains & PlanGuards =====


def test_event_chains_lca() -> None:
    chains = EventChains()
    chains.insert(e(1), None)
    chains.insert(e(2), e(1))
    chains.insert(e(3), e(2))
    chains.insert(e(4), e(1))
    chains.insert(e(5), None)
    # Re-inserting an existing event is a no-op
    chains.insert(e(2), None)
    assert chains.contains(e(2))
    assert chains.parent(e(2)) == e(1)

    assert chains.deepest_common([]) is None
    assert chains.deepest_common([e(3)]) == e(3)
    assert chains.deepest_common([e(3), e(4)]) == e(1)
    assert chains.deepest_common([e(3), e(2)]) == e(2)
    assert chains.deepest_common([e(3), e(5)]) is None
    assert chains.deepest_common([e(3), None]) is None


def test_plan_guards_multi_producer_and_single_producer() -> None:
    root: list[ExecutionItem] = [
        frame(1, [call(1), call(2)]),
        frame(2, [call(4)]),
        frame(3, [call(5)]),
    ]
    both = {e(3): [n(2), n(4)]}
    guards_both = PlanGuards.from_plan(root, lambda ev: both.get(ev, ()))
    assert guards_both.shared([n(5)]) == e(3)
    assert guards_both.shared([n(5), n(1)]) is None
    assert guards_both.shared([n(5), n(2)]) is None
    assert guards_both.shared([n(5), n(4)]) is None

    one = {e(3): [n(2)]}
    guards_one = PlanGuards.from_plan(root, lambda ev: one.get(ev, ()))
    assert guards_one.shared([n(5), n(1)]) == e(1)
    assert guards_one.shared([n(5), n(4)]) is None
    # Unknown call counts as at root
    assert guards_one.shared([n(5), n(999)]) is None


def test_plan_guards_implied_by_sorted_ascending() -> None:
    root: list[ExecutionItem] = [
        frame(10, [call(1), frame(2, [call(2), frame(30, [call(3)])])])
    ]
    producers = {e(2): [n(1)], e(30): [n(2)]}
    guards = PlanGuards.from_plan(root, lambda ev: producers.get(ev, ()))

    assert guards.implied_by(lambda ev: ev == e(30)) == [e(2), e(10)]
    assert guards.implied_by(lambda ev: ev == e(2)) == [e(10)]
    assert guards.implied_by(lambda ev: ev == e(10)) == []


# ===== Independent Plan Validator (All 5 Rules) =====


def test_validate_rule_1_maps_and_calls() -> None:
    g = ExecutionGraph()
    g.add_node(n(1))
    g.add_node(n(2), [n(1)])

    # Missing call
    with pytest.raises(PlanValidationError, match=r"^rule 1 \(every call exactly once\)"):
        validate_plan(make_plan(g, [call(1)]), g)

    # Duplicate call
    g1 = ExecutionGraph()
    g1.add_node(n(1))
    with pytest.raises(PlanValidationError, match=r"^rule 1 \(every call exactly once\)"):
        validate_plan(make_plan(g1, [call(1), call(1)]), g1)

    # Unknown call
    with pytest.raises(PlanValidationError, match=r"^rule 1 \(known calls\)"):
        validate_plan(make_plan(g1, [call(1), call(99)]), g1)

    # Dependency order violated
    with pytest.raises(PlanValidationError, match=r"^rule 1 \(dependencies first\)"):
        validate_plan(make_plan(g, [call(2), call(1)]), g)

    # Unknown frame event
    g_ext = ExecutionGraph()
    g_ext.add_external_event(e(1))
    g_ext.add_node(n(2))
    g_ext.set_node_type(n(2), EventHandler(event=e(1)))
    with pytest.raises(PlanValidationError, match=r"^rule 1 \(known events\)"):
        validate_plan(make_plan(g_ext, [frame(1, [call(2)]), frame(7, [])]), g_ext)

    # Plan metadata mismatch: node_types, events, external_events
    valid = make_plan(g_ext, [frame(1, [call(2)])])
    valid.validate(g_ext)

    bad_nt = ExecutionPlan(
        root=valid.root,
        node_types={n(2): PlainNode()},
        events=valid.events,
        external_events=valid.external_events,
    )
    with pytest.raises(PlanValidationError, match=r"^rule 1 \(plan maps equal.*node_types"):
        bad_nt.validate(g_ext)

    bad_ev = ExecutionPlan(
        root=valid.root,
        node_types=valid.node_types,
        events={e(5): n(2)},
        external_events=valid.external_events,
    )
    with pytest.raises(PlanValidationError, match=r"^rule 1 \(plan maps equal.*events"):
        bad_ev.validate(g_ext)

    bad_ext = ExecutionPlan(
        root=valid.root,
        node_types=valid.node_types,
        events=valid.events,
        external_events=frozenset(),
    )
    with pytest.raises(
        PlanValidationError, match=r"^rule 1 \(plan maps equal.*external_events"
    ):
        bad_ext.validate(g_ext)

    # Dual external + produced event
    g_dual = ExecutionGraph()
    g_dual.add_external_event(e(3))
    g_dual.add_node(n(1))
    add_event_with_trigger(g_dual, 3, 1)
    with pytest.raises(PlanValidationError, match=r"^rule 1 \(known events\).*both as external"):
        validate_plan(make_plan(g_dual, [call(1)]), g_dual)


def test_validate_rule_2_external_at_root_and_no_self_enclosing() -> None:
    g = ExecutionGraph()
    g.add_node(n(1))
    add_event_with_trigger(g, 2, 1)
    g.add_node(n(2))
    g.set_node_type(n(2), EventHandler(event=e(2)))
    g.add_external_event(e(1))
    g.add_node(n(3))
    g.set_node_type(n(3), EventHandler(event=e(1)))

    with pytest.raises(PlanValidationError, match=r"^rule 2 \(external frames open at root\)"):
        validate_plan(
            make_plan(g, [call(1), frame(2, [call(2), frame(1, [call(3)])])]),
            g,
        )

    # Event enclosing itself
    g_self = ExecutionGraph()
    g_self.add_external_event(e(1))
    g_self.add_node(n(2))
    g_self.set_node_type(n(2), EventHandler(event=e(1)))
    g_self.add_node(n(3), [n(2)])
    g_self.set_node_type(n(3), EventHandler(event=e(1)))

    with pytest.raises(PlanValidationError, match=r"^rule 2 \(no event encloses itself\)"):
        validate_plan(
            make_plan(g_self, [frame(1, [call(2), frame(1, [call(3)])])]),
            g_self,
        )


def test_validate_rule_3_internal_frame_after_producer_and_enclosing_subset() -> None:
    g = ExecutionGraph()
    g.add_node(n(1))
    add_event_with_trigger(g, 2, 1)
    g.add_node(n(2))
    g.set_node_type(n(2), EventHandler(event=e(2)))
    g.add_external_event(e(1))
    g.add_node(n(3))
    g.set_node_type(n(3), EventHandler(event=e(1)))

    # Before producer
    with pytest.raises(PlanValidationError, match=r"^rule 3 \(frame after its producer\)"):
        validate_plan(
            make_plan(g, [frame(2, [call(2)]), call(1), frame(1, [call(3)])]),
            g,
        )

    # Inside external frame e(1) when producer n(1) ran at root
    with pytest.raises(
        PlanValidationError, match=r"^rule 3 \(enclosing events also enclose the producer\)"
    ):
        validate_plan(
            make_plan(g, [call(1), frame(1, [call(3), frame(2, [call(2)])])]),
            g,
        )

    # Valid at root after producer
    validate_plan(
        make_plan(g, [call(1), frame(2, [call(2)]), frame(1, [call(3)])]),
        g,
    )

    # Valid nested inside producer's frame
    g_nested = ExecutionGraph()
    g_nested.add_external_event(e(1))
    g_nested.add_node(n(1))
    g_nested.set_node_type(n(1), EventHandler(event=e(1)))
    g_nested.add_node(n(2), [n(1)])
    add_event_with_trigger(g_nested, 2, 2)
    g_nested.add_node(n(3))
    g_nested.set_node_type(n(3), EventHandler(event=e(2)))
    validate_plan(
        make_plan(g_nested, [frame(1, [call(1), call(2), frame(2, [call(3)])])]),
        g_nested,
    )


def test_validate_rule_4_handler_directly_in_own_frame() -> None:
    g = ExecutionGraph()
    g.add_node(n(1))
    add_event_with_trigger(g, 2, 1)
    g.add_node(n(2))
    g.set_node_type(n(2), EventHandler(event=e(2)))

    with pytest.raises(
        PlanValidationError, match=r"^rule 4 \(handler inside its event's frame\)"
    ):
        validate_plan(make_plan(g, [call(1), call(2)]), g)

    # Handler inside wrong event's frame
    g2 = ExecutionGraph()
    g2.add_external_event(e(1))
    g2.add_external_event(e(2))
    g2.add_node(n(3))
    g2.set_node_type(n(3), EventHandler(event=e(1)))
    g2.add_node(n(4))
    g2.set_node_type(n(4), EventHandler(event=e(2)))

    with pytest.raises(
        PlanValidationError, match=r"^rule 4 \(handler inside its event's frame\)"
    ):
        validate_plan(
            make_plan(g2, [frame(1, [call(3), call(4)]), frame(2, [])]),
            g2,
        )


def test_validate_rule_5_plain_call_closed_event_set_intersection() -> None:
    # Dependency-free plain call in a frame -> rejected
    g0 = ExecutionGraph()
    g0.add_external_event(e(1))
    g0.add_node(n(1))
    g0.set_node_type(n(1), EventHandler(event=e(1)))
    g0.add_node(n(2))
    with pytest.raises(PlanValidationError, match=r"^rule 5"):
        validate_plan(make_plan(g0, [frame(1, [call(1), call(2)])]), g0)

    # Plain call deeper than deps share (root + frame 1 -> must be root)
    g1 = ExecutionGraph()
    g1.add_node(n(1))
    g1.add_external_event(e(1))
    g1.add_node(n(2))
    g1.set_node_type(n(2), EventHandler(event=e(1)))
    g1.add_node(n(3), [n(1), n(2)])
    with pytest.raises(PlanValidationError, match=r"^rule 5"):
        validate_plan(make_plan(g1, [call(1), frame(1, [call(2), call(3)])]), g1)

    # Plain call shallower than deps share (frame 1 only -> must be in frame 1)
    g2 = ExecutionGraph()
    g2.add_external_event(e(1))
    g2.add_node(n(1))
    g2.set_node_type(n(1), EventHandler(event=e(1)))
    g2.add_node(n(2), [n(1)])
    with pytest.raises(PlanValidationError, match=r"^rule 5"):
        validate_plan(make_plan(g2, [frame(1, [call(1)]), call(2)]), g2)

    # Reopened external frame with plain call depending on handlers in both instances
    g3 = ExecutionGraph()
    g3.add_node(n(3))
    g3.add_external_event(e(1))
    g3.add_node(n(1))
    g3.set_node_type(n(1), EventHandler(event=e(1)))
    g3.add_node(n(2), [n(1), n(3)])
    g3.add_node(n(4), [n(2)])
    g3.set_node_type(n(4), EventHandler(event=e(1)))
    g3.add_node(n(5), [n(1), n(4)])
    validate_plan(
        make_plan(
            g3,
            [call(3), frame(1, [call(1)]), call(2), frame(1, [call(4), call(5)])],
        ),
        g3,
    )

    # Different nesting path with identical closed event set {e(3), e(1)} -> accepted
    g4 = ExecutionGraph()
    g4.add_external_event(e(1))
    g4.add_external_event(e(2))
    g4.add_node(n(1))
    g4.set_node_type(n(1), EventHandler(event=e(1), triggered_events=(e(3),)))
    g4.add_event(e(3), n(1))
    g4.add_node(n(2))
    g4.set_node_type(n(2), EventHandler(event=e(2)))
    g4.add_node(n(4), [n(2)])
    g4.set_node_type(n(4), EventHandler(event=e(3)))
    g4.add_node(n(6), [n(4)])
    g4.set_node_type(n(6), EventHandler(event=e(1)))
    g4.add_node(n(3), [n(6)])
    g4.set_node_type(n(3), EventHandler(event=e(3)))
    g4.add_node(n(5), [n(3), n(4)])

    validate_plan(
        make_plan(
            g4,
            [
                frame(1, [call(1)]),
                frame(2, [call(2)]),
                frame(3, [call(4)]),
                frame(1, [call(6), frame(3, [call(3)])]),
                frame(3, [call(5)]),
            ],
        ),
        g4,
    )


def _pulse_graph(z: int, a: int) -> ExecutionGraph:
    """Externals z and a; S_z (1) and emitter (2) handle z, emitter produces pulse (9);
    S_a (3) handles a; pulse handler (4) reads a; counter (5) reads pulse handler and S_z.
    """
    g = ExecutionGraph()
    g.add_external_event(e(z))
    g.add_external_event(e(a))
    g.add_node(n(1))
    g.set_node_type(n(1), EventHandler(event=e(z)))
    g.add_node(n(2))
    g.set_node_type(n(2), EventHandler(event=e(z)))
    add_event_with_trigger(g, 9, 2)
    g.add_node(n(3))
    g.set_node_type(n(3), EventHandler(event=e(a)))
    g.add_node(n(4), [n(3)])
    g.set_node_type(n(4), EventHandler(event=e(9)))
    g.add_node(n(5), [n(4), n(1)])
    return g


def test_validate_rejects_counter_at_root_although_its_dependencies_share_z() -> None:
    g = _pulse_graph(1, 2)
    with pytest.raises(
        PlanValidationError,
        match=r"^rule 5 \(plain call runs under the events its dependencies share\)",
    ):
        validate_plan(
            make_plan(
                g,
                [
                    frame(1, [call(1), call(2)]),
                    frame(2, [call(3)]),
                    frame(9, [call(4)]),
                    call(5),
                ],
            ),
            g,
        )


def test_validate_rejects_counter_inside_pulse_which_only_one_dependency_has() -> None:
    g = _pulse_graph(1, 2)
    with pytest.raises(
        PlanValidationError,
        match=r"^rule 5 \(plain call runs under the events its dependencies share\)",
    ):
        validate_plan(
            make_plan(
                g,
                [
                    frame(1, [call(1), call(2)]),
                    frame(2, [call(3)]),
                    frame(9, [call(4), call(5)]),
                ],
            ),
            g,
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

    # Build nested ExecutionFrame tree iteratively (innermost out)
    current: ExecutionFrame = frame(depth - 1, [call(depth - 1)])
    for i in range(depth - 2, -1, -1):
        current = frame(i, [call(i), current])

    plan = make_plan(g, [current])

    validate_plan(plan, g)
    assert plan.all_nodes() == [n(i) for i in range(depth)]

    guards = PlanGuards.from_plan(
        plan.root,
        lambda ev: (g.events[ev],) if ev in g.events else (),
    )
    assert guards.shared([n(depth - 1), n(depth // 2)]) == e(depth // 2)
    assert guards.shared([n(depth - 1), n(0)]) == e(0)
    assert guards.implied_by(lambda ev: ev == e(depth - 1)) == [e(i) for i in range(depth - 1)]


def test_forward_closure_seed_nodes_for_timer_callback_and_restrict_to() -> None:
    # Timer callback n(10) is a PlainNode writing a plain value to plain n(11) and
    # triggering internal event e(5) -> handler n(12) -> plain n(13).
    # Unrelated external e(1) -> handler n(1) -> plain n(2), and handler n(20) for e(1)
    # data-depends on n(11) (must NOT be pulled in by plain data dependency).
    g = ExecutionGraph()
    g.add_external_event(e(1))
    g.add_node(n(1))
    g.set_node_type(n(1), EventHandler(event=e(1)))
    g.add_node(n(2), [n(1)])

    g.add_node(n(10))
    g.add_output_edge(n(10), edge(100))
    add_event_with_trigger(g, 5, 10)
    g.add_node(n(11), [n(10)])
    g.add_consumed_edge(n(11), edge(100))
    g.add_node(n(12))
    g.set_node_type(n(12), EventHandler(event=e(5)))
    g.add_node(n(13), [n(12), n(11)])

    g.add_node(n(20), [n(11)])
    g.set_node_type(n(20), EventHandler(event=e(1)))

    closure = forward_closure(g, seed_nodes=[n(10)])
    assert closure == {n(10), n(11), n(12), n(13)}

    sub = restrict_to(g, closure)
    assert set(sub.nodes.keys()) == {n(10), n(11), n(12), n(13)}
    assert sub.events == {e(5): n(10)}
    assert sub.external_events == set()
    assert sub.nodes[n(11)] == [n(10)]
    assert sub.nodes[n(13)] == [n(12), n(11)]
    assert sub.node_outputs == {n(10): {edge(100)}}
    assert sub.edge_consumers == {n(11): {edge(100)}}

    # Combining seed_events and seed_nodes unions both closures
    combined = forward_closure(g, [e(1)], seed_nodes=[n(10)])
    assert combined == {n(1), n(2), n(10), n(11), n(12), n(13), n(20)}

    # Unknown seed node is rejected
    with pytest.raises(ValueError, match="not present"):
        forward_closure(g, seed_nodes=[n(999)])

