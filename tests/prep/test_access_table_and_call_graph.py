"""Tests for per-method AccessTable, runtime CallGraph lowering, and prepare_graph."""

from __future__ import annotations

from pathlib import Path

from tapeout.ir.graph import Graph
from tapeout.ir.nodes import (
    NodeCall,
    TensorGather,
    TensorIndex,
    TensorReshape,
    TensorSpec,
)
from tapeout.ir.refs import EventRef, ExternalRef, OutputRef
from tapeout.prep import (
    AccessTable,
    CallId,
    CallKind,
    DecodedParamStruct,
    MethodAccess,
    PreparedGraph,
    load_graph_json,
    load_registry,
    prepare_graph,
)
from tapeout.prep.call_graph import _TransparentResolver
from tests.prep.builders import (
    BASIC_REGISTRY_PATH,
    import_generated_basic_module,
    make_registry,
    method,
    node_def,
    port,
)


def _reachable_from_externals(
    prepared: PreparedGraph,
    seeds: set[ExternalRef],
) -> set[CallId]:
    """Forward closure over runtime deps AND produced internal events (mirroring sort)."""
    dependents: dict[CallId, list[CallId]] = {}
    for cid, deps in prepared.call_deps.items():
        for dep in deps:
            dependents.setdefault(dep, []).append(cid)

    handlers_by_internal_event: dict[OutputRef, list[CallId]] = {}
    for call in prepared.access_table.runtime_calls():
        if isinstance(call.trigger_event, OutputRef):
            handlers_by_internal_event.setdefault(call.trigger_event, []).append(call.call_id)

    events_by_producer: dict[CallId, list[OutputRef]] = {}
    for ev_ref, prod_id in prepared.event_producers.items():
        events_by_producer.setdefault(prod_id, []).append(ev_ref)

    visited: set[CallId] = set()
    worklist: list[CallId] = []

    def push(cid: CallId) -> None:
        if cid not in visited:
            visited.add(cid)
            worklist.append(cid)

    for call in prepared.access_table.runtime_calls():
        if isinstance(call.trigger_event, ExternalRef) and call.trigger_event in seeds:
            push(call.call_id)

    while worklist:
        cur = worklist.pop()
        for nxt in dependents.get(cur, ()):
            # Non-synthetic EVENT_HANDLERs activate via their trigger_event, not arbitrary data.
            if prepared.access_table[nxt].kind == CallKind.EVENT_HANDLER:
                continue
            push(nxt)
        for ev_ref in events_by_producer.get(cur, ()):
            for h_cid in handlers_by_internal_event.get(ev_ref, ()):
                push(h_cid)

    return visited


def test_real_generated_pipeline_and_no_legacy_edge_aliases(tmp_path: Path) -> None:
    import tapeout.prep as prep_mod

    assert not hasattr(prep_mod, "DataEdge")
    assert not hasattr(prep_mod, "EventEdge")

    m = import_generated_basic_module(tmp_path, "_tapeout_prep_cg_basic")
    reg = load_registry(BASIC_REGISTRY_PATH)

    with Graph() as g:
        px = m.F64.external("px")
        tick = m.Unit.external("tick")
        c = m.Constant(m.ConstantInit(value=10.0))
        cnt = m.Counter(trigger=tick, new_value=px, initial=1.0)
        summed = m.Add(a=c, b=cnt)
        alert = m.ThresholdAlert(threshold=c, value=summed)
        logged = m.EventLogger(alert.alert)
        g.add_output("logged", logged)
        g.add_trigger_group("ticks", [tick])

    live_prep = prepare_graph(g, reg)
    wire_prep = prepare_graph(load_graph_json(g.to_json()), reg)

    assert live_prep.access_table == wire_prep.access_table
    assert dict(live_prep.call_deps) == dict(wire_prep.call_deps)
    assert dict(live_prep.event_producers) == dict(wire_prep.event_producers)
    assert live_prep.external_events == wire_prep.external_events
    assert live_prep.trigger_group_seeds == {"ticks": (ExternalRef("tick"),)}


def test_vecsum_gather_duplicate_x_upstream_reads_vs_pruned_ir() -> None:
    """MethodAccess.upstream_reads is deduplicated scheduling deps, NOT raw gather storage."""
    reg = make_registry(
        node_def(
            "VecSum",
            method(
                "compute",
                "compute",
                port("v", "read", "tensor", "F64", ndim=1, dims=(2,)),
                port("out", "write", "scalar", "F64"),
            ),
        )
    )
    g = Graph()
    g.declare_scalar_external("x", "F64")
    gath_id = g.add_node(
        TensorGather(sources=(ExternalRef("x"), ExternalRef("x")), shape=(2,), element_type="F64")
    )
    vs_id = g.add_node(
        NodeCall(
            definition="VecSum",
            tensor_inputs=(("v", TensorSpec(OutputRef(gath_id, "value"), (2,))),),
        )
    )
    g.add_output_ref("out", OutputRef(vs_id, "out"), type_name="F64")

    prepared = prepare_graph(g, reg)
    vs_calls = [c for c in prepared.access_table if c.kind == CallKind.COMPUTE]
    assert len(vs_calls) == 1
    assert vs_calls[0].graph_node_id == vs_id
    # Scheduling dependency set deduplicates (x, x) -> (x,)
    assert vs_calls[0].upstream_reads == (ExternalRef("x"),)
    # Post-DCE snapshot retains the TensorGather with both slots at its original ID
    pruned_nodes = prepared.validated.snapshot.nodes
    pruned_vs = pruned_nodes[vs_id]
    assert isinstance(pruned_vs, NodeCall)
    v_ref = dict(pruned_vs.tensor_inputs)["v"].ref
    assert v_ref == OutputRef(gath_id, "value")
    gather_node = pruned_nodes[gath_id]
    assert isinstance(gather_node, TensorGather)
    assert gather_node.sources == (ExternalRef("x"), ExternalRef("x"))


def test_self_triggered_counter_needs_no_synthetic_marker_and_ordinary_reader_restores_it() -> None:
    single_handler_reg = make_registry(
        node_def(
            "TickCounter",
            method("init", "init", port("value", "write", "scalar", "F64")),
            method(
                "event",
                "on_increment",
                port("trigger", "read", "event_payload", "Unit"),
                port("value", "write", "scalar", "F64"),
                is_static=False,
            ),
            has_state=True,
        ),
    )

    # TickCounter triggered ONLY by tick: tick stays in external_events, NO synthetic marker!
    g_only = Graph()
    g_only.declare_scalar_external("tick", "Unit")
    cnt_id = g_only.add_node(
        NodeCall(
            definition="TickCounter",
            events=(("trigger", EventRef(ExternalRef("tick"), ExternalRef("tick"))),),
        )
    )
    g_only.add_output_ref("v", OutputRef(cnt_id, "value"), type_name="F64")

    prep_only = prepare_graph(g_only, single_handler_reg)
    assert ExternalRef("tick") in prep_only.external_events
    assert ExternalRef("tick") not in prep_only.external_handler_calls
    assert not any(
        c.kind == CallKind.SYNTHETIC_EXTERNAL_HANDLER for c in prep_only.access_table
    )
    inc_call = next(c for c in prep_only.access_table if c.kind == CallKind.EVENT_HANDLER)
    assert prep_only.call_deps[inc_call.call_id] == ()
    assert inc_call.call_id in _reachable_from_externals(prep_only, {ExternalRef("tick")})

    # Adding an ordinary reader of `tick` (or data external `x`) creates the synthetic marker!
    reg_read = make_registry(
        node_def(
            "Counter",
            method("init", "init", port("value", "write", "scalar", "F64")),
            method(
                "event",
                "on_increment",
                port("trigger", "read", "event_payload", "F64"),
                port("value", "write", "scalar", "F64"),
                is_static=False,
            ),
            has_state=True,
        ),
        node_def(
            "Add",
            method(
                "compute",
                "compute",
                port("a", "read", "scalar", "F64"),
                port("b", "read", "scalar", "F64"),
                port("output", "write", "scalar", "F64"),
            ),
        ),
    )
    g_both = Graph()
    g_both.declare_scalar_external("tick", "F64")
    c_id = g_both.add_node(
        NodeCall(
            definition="Counter",
            events=(("trigger", EventRef(ExternalRef("tick"), ExternalRef("tick"))),),
        )
    )
    add_id = g_both.add_node(
        NodeCall(
            definition="Add",
            inputs=(("a", ExternalRef("tick")), ("b", OutputRef(c_id, "value"))),
        )
    )
    g_both.add_output_ref("out", OutputRef(add_id, "output"), type_name="F64")

    prep_both = prepare_graph(g_both, reg_read)
    assert ExternalRef("tick") in prep_both.external_handler_calls
    syn_tick = prep_both.external_handler_calls[ExternalRef("tick")]
    add_call = next(c for c in prep_both.access_table if c.kind == CallKind.COMPUTE)
    c_inc = next(c for c in prep_both.access_table if c.kind == CallKind.EVENT_HANDLER)
    assert syn_tick in prep_both.call_deps[add_call.call_id]
    assert c_inc.call_id in prep_both.call_deps[add_call.call_id]
    assert syn_tick not in prep_both.call_deps[c_inc.call_id]


def test_external_data_readiness_and_internal_event_trigger_preservation() -> None:
    reg = load_registry(BASIC_REGISTRY_PATH)

    # 1. Add(x, x) reachable from x via SYNTHETIC_EXTERNAL_HANDLER
    g1 = Graph()
    g1.declare_scalar_external("x", "F64")
    add1 = g1.add_node(
        NodeCall(definition="Add", inputs=(("a", ExternalRef("x")), ("b", ExternalRef("x"))))
    )
    g1.add_output_ref("out", OutputRef(add1, "output"), type_name="F64")
    p1 = prepare_graph(g1, reg)
    add1_cid = next(c.call_id for c in p1.access_table if c.kind == CallKind.COMPUTE)
    assert add1_cid in _reachable_from_externals(p1, {ExternalRef("x")})

    # 2. x -> Pulse -> EventLogger(log=EventRef(pulse, constant)) with init-only payload
    g2 = Graph()
    g2.declare_scalar_external("x", "F64")
    c_id = g2.add_node(
        NodeCall(definition="Constant", params=DecodedParamStruct((("value", 5.0),)))
    )
    pulse_id = g2.add_node(NodeCall(definition="Pulse", inputs=(("input", ExternalRef("x")),)))
    log_id = g2.add_node(
        NodeCall(
            definition="EventLogger",
            events=(("log", EventRef(OutputRef(pulse_id, "pulse"), OutputRef(c_id, "output"))),),
        )
    )
    g2.add_output_ref("last", OutputRef(log_id, "last"), type_name="F64")
    p2 = prepare_graph(g2, reg)
    log_cid = next(c.call_id for c in p2.access_table if c.kind == CallKind.EVENT_HANDLER)
    assert log_cid in _reachable_from_externals(p2, {ExternalRef("x")})

    # 3. Ordinary read with linked internal EventRef preserves event-frame guard via
    #    SYNTHETIC_EVENT_HANDLER
    g3 = Graph()
    g3.declare_scalar_external("x", "F64")
    c3 = g3.add_node(
        NodeCall(definition="Constant", params=DecodedParamStruct((("value", 1.0),)))
    )
    p3_id = g3.add_node(NodeCall(definition="Pulse", inputs=(("input", ExternalRef("x")),)))
    linked = EventRef(trigger=OutputRef(p3_id, "pulse"), data=OutputRef(c3, "output"))
    add3 = g3.add_node(
        NodeCall(definition="Add", inputs=(("a", linked), ("b", OutputRef(c3, "output"))))
    )
    g3.add_output_ref("out", OutputRef(add3, "output"), type_name="F64")
    p3 = prepare_graph(g3, reg)
    pulse_ev = OutputRef(p3_id, "pulse")
    assert pulse_ev in p3.event_handler_calls
    syn_ev = p3.event_handler_calls[pulse_ev]
    add3_cid = next(
        c.call_id
        for c in p3.access_table
        if c.graph_node_id == add3 and c.kind == CallKind.COMPUTE
    )
    assert syn_ev in p3.call_deps[add3_cid]
    assert add3_cid in _reachable_from_externals(p3, {ExternalRef("x")})


def test_two_counter_delayed_reset_declaration_order_and_multi_writer_event_join() -> None:
    reg = load_registry(BASIC_REGISTRY_PATH)

    # Declare reset BEFORE tick. Upstream counter increments on tick; target resets on
    # EventRef(reset, upstream.value) and increments on tick ->
    # upstream_inc -> target_reset -> target_inc.
    g = Graph()
    g.declare_scalar_external("reset", "F64")
    g.declare_scalar_external("tick", "Unit")
    up_id = g.add_node(
        NodeCall(
            definition="Counter",
            events=(
                ("trigger", EventRef(ExternalRef("tick"), ExternalRef("tick"))),
                ("new_value", EventRef(ExternalRef("reset"), ExternalRef("reset"))),
            ),
            params=0.0,
        )
    )
    tgt_id = g.add_node(
        NodeCall(
            definition="Counter",
            events=(
                ("trigger", EventRef(ExternalRef("tick"), ExternalRef("tick"))),
                ("new_value", EventRef(ExternalRef("reset"), OutputRef(up_id, "value"))),
            ),
            params=0.0,
        )
    )
    g.add_output_ref("val", OutputRef(tgt_id, "value"), type_name="F64")

    prep = prepare_graph(g, reg)
    up_inc = next(
        c.call_id
        for c in prep.access_table.calls_for_node(up_id)
        if c.method_name == "on_increment"
    )
    tgt_calls = prep.access_table.calls_for_node(tgt_id)
    tgt_reset = next(c.call_id for c in tgt_calls if c.method_name == "on_reset")
    tgt_inc = next(c.call_id for c in tgt_calls if c.method_name == "on_increment")

    assert up_inc in prep.call_deps[tgt_reset]
    assert tgt_reset in prep.call_deps[tgt_inc]

    # Multi-writer internal event -> SYNTHETIC_EVENT_JOIN keeps writers distinct from producer
    mw_reg = make_registry(
        node_def(
            "DualEmitter",
            method(
                "event",
                "on_a",
                port("ev_a", "read", "event_payload", "Unit"),
                port("fired", "write", "event", "F64"),
                is_static=False,
            ),
            method(
                "event",
                "on_b",
                port("ev_b", "read", "event_payload", "Unit"),
                port("fired", "write", "event", "F64"),
                is_static=False,
            ),
            has_state=True,
        ),
        node_def(
            "Sink",
            method(
                "event",
                "on_in",
                port("inp", "read", "event_payload", "F64"),
                port("out", "write", "scalar", "F64"),
                is_static=False,
            ),
            has_state=True,
        ),
    )
    gm = Graph()
    gm.declare_scalar_external("a", "Unit")
    gm.declare_scalar_external("b", "Unit")
    em_id = gm.add_node(
        NodeCall(
            definition="DualEmitter",
            events=(
                ("ev_a", EventRef(ExternalRef("a"), ExternalRef("a"))),
                ("ev_b", EventRef(ExternalRef("b"), ExternalRef("b"))),
            ),
        )
    )
    snk_id = gm.add_node(
        NodeCall(
            definition="Sink",
            events=(("inp", EventRef(OutputRef(em_id, "fired"), OutputRef(em_id, "fired"))),),
        )
    )
    gm.add_output_ref("out", OutputRef(snk_id, "out"), type_name="F64")
    pm = prepare_graph(gm, mw_reg)
    fired_ref = OutputRef(em_id, "fired")
    real_writers = pm.access_table.event_writers_of(fired_ref)
    assert len(real_writers) == 2
    join_id = pm.event_producers[fired_ref]
    assert pm.access_table[join_id].kind == CallKind.SYNTHETIC_EVENT_JOIN
    assert pm.call_deps[join_id] == real_writers


def test_linear_resolution_on_growing_gather_chains_and_fan_out_fan_in() -> None:
    """PR #18 linearity regressions: growing chains & fan-out/fan-in stay O(N), never O(N^2)."""
    n = 150

    # 1. Direct growing chain: G_0 = gather(x_0, x_1), G_i = gather(G_{i-1}[0], x_{i+1}).
    #    Direct TensorIndex(TensorGather) resolves straight to x_0 -> reads (x_0, x_{n+1}).
    reg_v2 = make_registry(
        node_def(
            "Vec2",
            method(
                "compute",
                "compute",
                port("v", "read", "tensor", "F64", ndim=1, dims=(2,)),
                port("out", "write", "scalar", "F64"),
            ),
        )
    )
    g_direct = Graph()
    for i in range(n + 2):
        g_direct.declare_scalar_external(f"x{i}", "F64")
    cur_g = g_direct.add_node(
        TensorGather(sources=(ExternalRef("x0"), ExternalRef("x1")), shape=(2,), element_type="F64")
    )
    for i in range(1, n + 1):
        idx_id = g_direct.add_node(
            TensorIndex(
                source=TensorSpec(OutputRef(cur_g, "value"), (2,)), indices=(0,), element_type="F64"
            )
        )
        cur_g = g_direct.add_node(
            TensorGather(
                sources=(OutputRef(idx_id, "element"), ExternalRef(f"x{i + 1}")),
                shape=(2,),
                element_type="F64",
            )
        )
    c_direct = g_direct.add_node(
        NodeCall(
            definition="Vec2",
            tensor_inputs=(("v", TensorSpec(OutputRef(cur_g, "value"), (2,))),),
        )
    )
    g_direct.add_output_ref("out", OutputRef(c_direct, "out"), type_name="F64")
    prep_direct = prepare_graph(g_direct, reg_v2)
    res_direct = _TransparentResolver(prep_direct.validated.snapshot.nodes)
    direct_node = prep_direct.validated.snapshot.nodes[c_direct]
    assert isinstance(direct_node, NodeCall)
    final_v = dict(direct_node.tensor_inputs)["v"].ref
    reads_direct = res_direct.flatten(res_direct.resolve_link(final_v).reads)
    assert reads_direct == (ExternalRef("x0"), ExternalRef(f"x{n + 1}"))
    assert res_direct.resolve_visits < 10 * n

    # 2. The same selection through reshape must still read only x_0 and x_{n+1}.
    g_grow = Graph()
    for i in range(n + 2):
        g_grow.declare_scalar_external(f"x{i}", "F64")
    cur = g_grow.add_node(
        TensorGather(sources=(ExternalRef("x0"), ExternalRef("x1")), shape=(2,), element_type="F64")
    )
    for i in range(1, n + 1):
        rs = g_grow.add_node(
            TensorReshape(
                source=TensorSpec(OutputRef(cur, "value"), (2,)), shape=(1, 2), element_type="F64"
            )
        )
        ix = g_grow.add_node(
            TensorIndex(
                source=TensorSpec(OutputRef(rs, "value"), (1, 2)),
                indices=(0, 0),
                element_type="F64",
            )
        )
        cur = g_grow.add_node(
            TensorGather(
                sources=(OutputRef(ix, "element"), ExternalRef(f"x{i + 1}")),
                shape=(2,),
                element_type="F64",
            )
        )
    c_grow = g_grow.add_node(
        NodeCall(
            definition="Vec2",
            tensor_inputs=(("v", TensorSpec(OutputRef(cur, "value"), (2,))),),
        )
    )
    g_grow.add_output_ref("out", OutputRef(c_grow, "out"), type_name="F64")
    prep_grow = prepare_graph(g_grow, reg_v2)
    res_grow = _TransparentResolver(prep_grow.validated.snapshot.nodes)
    grow_node = prep_grow.validated.snapshot.nodes[c_grow]
    assert isinstance(grow_node, NodeCall)
    grow_v = dict(grow_node.tensor_inputs)["v"].ref
    reads_grow = res_grow.flatten(res_grow.resolve_link(grow_v).reads)
    assert reads_grow == reads_direct
    assert res_grow.resolve_visits < 10 * n  # Strictly linear (quadratic would be > 11,000)

    # 3. Trigger-bearing unary reshape chain (N distinct external triggers) stays linear
    g_trig = Graph()
    g_trig.declare_tensor_external("base", "F64", (1,))
    cur_ref: OutputRef | ExternalRef = ExternalRef("base")
    for i in range(n):
        tname = f"t{i}"
        g_trig.declare_scalar_external(tname, "Unit")
        rs_id = g_trig.add_node(
            TensorReshape(
                source=TensorSpec(EventRef(ExternalRef(tname), cur_ref), (1,)),
                shape=(1,),
                element_type="F64",
            )
        )
        cur_ref = OutputRef(rs_id, "value")
    reg_v1 = make_registry(
        node_def(
            "Vec1",
            method(
                "compute",
                "compute",
                port("v", "read", "tensor", "F64", ndim=1, dims=(1,)),
                port("out", "write", "scalar", "F64"),
            ),
        )
    )
    c_trig = g_trig.add_node(
        NodeCall(definition="Vec1", tensor_inputs=(("v", TensorSpec(cur_ref, (1,))),))
    )
    g_trig.add_output_ref("out", OutputRef(c_trig, "out"), type_name="F64")
    prep_trig = prepare_graph(g_trig, reg_v1)
    res_trig = _TransparentResolver(prep_trig.validated.snapshot.nodes)
    trig_node = prep_trig.validated.snapshot.nodes[c_trig]
    assert isinstance(trig_node, NodeCall)
    trig_v = dict(trig_node.tensor_inputs)["v"].ref
    trigs = res_trig.flatten(res_trig.resolve_link(trig_v).triggers)
    assert len(trigs) == n
    assert res_trig.resolve_visits < 6 * n


def test_access_table_dense_id_invariant() -> None:
    bad = (
        MethodAccess(
            call_id=CallId(1),
            graph_node_id=0,
            kind=CallKind.COMPUTE,
            method_name="compute",
            event_port=None,
            upstream_reads=(),
            writes=(),
            event_writes=(),
            trigger_event=None,
        ),
    )
    try:
        AccessTable(bad)
    except ValueError as exc:
        assert "dense CallIds" in str(exc)
    else:
        raise AssertionError("expected ValueError for non-dense CallId")


def test_2d_tensor_index_of_gather_column_major_and_trigger_isolation() -> None:
    """2D TensorGather uses column-major layout and isolates per-slot triggers."""
    reg = make_registry(
        node_def(
            "Pass",
            method(
                "compute",
                "compute",
                port("x", "read", "scalar", "F64"),
                port("out", "write", "scalar", "F64"),
            ),
        )
    )
    g = Graph()
    for name in ("s00", "s10", "s01", "s11", "t0", "t1"):
        g.declare_scalar_external(name, "F64")
    # Column-major (2, 2): [0]=(0,0), [1]=(1,0), [2]=(0,1), [3]=(1,1)
    ev0 = EventRef(trigger=ExternalRef("t0"), data=ExternalRef("s00"))
    ev1 = EventRef(trigger=ExternalRef("t1"), data=ExternalRef("s01"))
    gather_id = g.add_node(
        TensorGather(
            sources=(ev0, ExternalRef("s10"), ev1, ExternalRef("s11")),
            shape=(2, 2),
            element_type="F64",
        )
    )
    # Index (0, 1) -> flat slot 0 + 1 * 2 = 2 -> ev1 (must NOT pull t0 or s00/s10/s11).
    idx_id = g.add_node(
        TensorIndex(
            source=TensorSpec(OutputRef(gather_id, "value"), (2, 2)),
            indices=(0, 1),
            element_type="F64",
        )
    )
    # Index (1, 0) -> flat slot 1 + 0 * 2 = 1 -> plain s10 (no trigger).
    idx_plain = g.add_node(
        TensorIndex(
            source=TensorSpec(OutputRef(gather_id, "value"), (2, 2)),
            indices=(1, 0),
            element_type="F64",
        )
    )
    c_ev = g.add_node(NodeCall(definition="Pass", inputs=(("x", OutputRef(idx_id, "element")),)))
    c_plain = g.add_node(
        NodeCall(definition="Pass", inputs=(("x", OutputRef(idx_plain, "element")),))
    )
    g.add_output_ref("out_ev", OutputRef(c_ev, "out"), type_name="F64")
    g.add_output_ref("out_plain", OutputRef(c_plain, "out"), type_name="F64")

    prepared = prepare_graph(g, reg)
    res = _TransparentResolver(prepared.validated.snapshot.nodes)

    ev_call = next(
        a
        for a in prepared.access_table.runtime_calls()
        if a.upstream_reads == (ExternalRef("s01"),)
    )
    plain_call = next(
        a
        for a in prepared.access_table.runtime_calls()
        if a.upstream_reads == (ExternalRef("s10"),)
    )
    assert ev_call.upstream_reads == (ExternalRef("s01"),)
    assert plain_call.upstream_reads == (ExternalRef("s10"),)
    assert ev_call.graph_node_id == c_ev
    assert plain_call.graph_node_id == c_plain

    ev_node = prepared.validated.snapshot.nodes[c_ev]
    plain_node = prepared.validated.snapshot.nodes[c_plain]
    assert isinstance(ev_node, NodeCall)
    assert isinstance(plain_node, NodeCall)
    assert res.flatten(res.resolve_link(dict(ev_node.inputs)["x"]).triggers) == (
        ExternalRef("t1"),
    )
    assert res.flatten(res.resolve_link(dict(plain_node.inputs)["x"]).triggers) == ()


def test_fan_out_fan_in_reshape_dedup_is_linear() -> None:
    """Fan-out/fan-in through TensorReshape shares _DepNode identity in O(N) visits."""
    n = 120
    g = Graph()
    xs = [g.declare_scalar_external(f"x{i}", "F64") for i in range(n)]
    g0 = g.add_node(
        TensorGather(
            sources=tuple(ExternalRef(ext.name) for ext in xs),
            shape=(n,),
            element_type="F64",
        )
    )
    rs = g0
    shape: tuple[int, ...] = (n,)
    ticks = [ExternalRef(f"tick{i}") for i in range(n)]
    for tick in ticks:
        g.declare_scalar_external(tick.name, "Unit")
        source = TensorSpec(EventRef(tick, OutputRef(rs, "value")), shape)
        rs = g.add_node(TensorReshape(source, (1, n), "F64"))
        shape = (1, n)
    elems = [
        OutputRef(
            g.add_node(
                TensorIndex(
                    source=TensorSpec(OutputRef(rs, "value"), (1, n)),
                    indices=(0, i),
                    element_type="F64",
                )
            ),
            "element",
        )
        for i in range(n)
    ]
    g2 = g.add_node(TensorGather(sources=tuple(elems), shape=(n,), element_type="F64"))
    reg = make_registry(
        node_def(
            "VecN",
            method(
                "compute",
                "compute",
                port("v", "read", "tensor", "F64", ndim=1, dims=(n,)),
                port("out", "write", "scalar", "F64"),
            ),
        )
    )
    c = g.add_node(
        NodeCall(
            definition="VecN",
            tensor_inputs=(("v", TensorSpec(OutputRef(g2, "value"), (n,))),),
        )
    )
    g.add_output_ref("out", OutputRef(c, "out"), type_name="F64")

    prepared = prepare_graph(g, reg)
    res = _TransparentResolver(prepared.validated.snapshot.nodes)
    last_node = prepared.validated.snapshot.nodes[c]
    assert isinstance(last_node, NodeCall)
    resolved = res.resolve_link(dict(last_node.tensor_inputs)["v"].ref)
    assert res.flatten(resolved.reads) == tuple(ExternalRef(ext.name) for ext in xs)
    assert set(res.flatten(resolved.triggers)) == set(ticks)
    assert res.resolve_visits < 6 * n


def test_prepared_snapshot_feeds_gather_planner_with_invariant_ids() -> None:
    """Post-DCE PreparedGraph.validated.snapshot passes straight into plan_graph_gathers."""
    from tapeout.gather import GatherCopy, NestingInfo, plan_graph_gathers

    reg = make_registry(
        node_def(
            "Producer",
            method(
                "compute",
                "compute",
                port("x", "read", "scalar", "F64"),
                port("value", "write", "scalar", "F64"),
            ),
        ),
        node_def(
            "Vec2",
            method(
                "compute",
                "compute",
                port("v", "read", "tensor", "F64", ndim=1, dims=(2,)),
                port("out", "write", "scalar", "F64"),
            ),
        ),
    )
    g = Graph()
    g.declare_scalar_external("dead_in", "F64")
    g.declare_scalar_external("a", "F64")
    g.declare_scalar_external("b", "F64")
    dead_id = g.add_node(NodeCall(definition="Producer", inputs=(("x", ExternalRef("dead_in")),)))
    p1_id = g.add_node(NodeCall(definition="Producer", inputs=(("x", ExternalRef("a")),)))
    p2_id = g.add_node(NodeCall(definition="Producer", inputs=(("x", ExternalRef("b")),)))
    gather_id = g.add_node(
        TensorGather(
            sources=(OutputRef(p1_id, "value"), OutputRef(p2_id, "value")),
            shape=(2,),
            element_type="F64",
        )
    )
    consumer_id = g.add_node(
        NodeCall(
            definition="Vec2",
            tensor_inputs=(("v", TensorSpec(OutputRef(gather_id, "value"), (2,))),),
        )
    )
    g.add_output_ref("out", OutputRef(consumer_id, "out"), type_name="F64")
    assert (dead_id, p1_id, p2_id, gather_id, consumer_id) == (0, 1, 2, 3, 4)

    prepared = prepare_graph(g, reg)
    assert dead_id not in prepared.validated.snapshot.nodes
    assert tuple(prepared.validated.snapshot.nodes) == (p1_id, p2_id, gather_id, consumer_id)

    # Pin p1 directly using its original pre-DCE OutputRef — zero remapping!
    plan = plan_graph_gathers(
        prepared.validated.snapshot, extra_immovable={OutputRef(p1_id, "value")}
    )
    assert plan.nesting_allocations == {OutputRef(p2_id, "value"): NestingInfo(gather_id, 1)}
    assert plan.copy_operations == (GatherCopy(gather_id, OutputRef(p1_id, "value"), 0, "F64"),)

