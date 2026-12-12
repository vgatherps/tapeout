"""End-to-end tests for per-method AccessTable, CallGraph lowering, and prepare_graph."""

from __future__ import annotations

import copy
from typing import Any

import pytest

from tapeout.ir import (
    DimIndex,
    DimRange,
    EventRef,
    ExternalRef,
    FieldAccess,
    Graph,
    NodeCall,
    OutputRef,
    TensorGather,
    TensorIndex,
    TensorReshape,
    TensorSlice,
    TensorSpec,
    TensorTranspose,
    encode_wire_json,
)
from tapeout.prep import (
    CallId,
    CallKind,
    CompactedGraph,
    GraphValidationError,
    NodeRegistry,
    build_access_table_and_call_graph,
    load_registry,
    prepare_graph,
    snapshot_from_graph,
)

from .test_registry_and_snapshot import BASIC_REGISTRY_V2


def _make_call_graph_registry() -> NodeRegistry:
    raw: dict[str, Any] = copy.deepcopy(BASIC_REGISTRY_V2)
    raw["nodes"].extend(
        [
            {
                "name": "BBOProducer",
                "cpp_type": "tapeout_test::BBOProducer",
                "has_state": False,
                "methods": [
                    {
                        "kind": "compute",
                        "name": "compute",
                        "static": True,
                        "ports": [
                            {"name": "bbo", "access": "write", "kind": "scalar", "type": "BBO"}
                        ],
                    }
                ],
            },
            {
                "name": "DualHandler",
                "cpp_type": "tapeout_test::DualHandler",
                "has_state": True,
                "methods": [
                    {
                        "kind": "init",
                        "name": "init",
                        "static": True,
                        "ports": [
                            {"name": "out", "access": "write", "kind": "scalar", "type": "F64"}
                        ],
                    },
                    {
                        "kind": "event",
                        "name": "on_a",
                        "static": False,
                        "event_port": "ev_a",
                        "ports": [
                            {
                                "name": "ev_a",
                                "access": "read",
                                "kind": "event_payload",
                                "type": "F64",
                            },
                            {"name": "cfg_a", "access": "read", "kind": "scalar", "type": "F64"},
                            {"name": "out", "access": "write", "kind": "scalar", "type": "F64"},
                        ],
                    },
                    {
                        "kind": "event",
                        "name": "on_b",
                        "static": False,
                        "event_port": "ev_b",
                        "ports": [
                            {
                                "name": "ev_b",
                                "access": "read",
                                "kind": "event_payload",
                                "type": "F64",
                            },
                            {"name": "cfg_b", "access": "read", "kind": "scalar", "type": "F64"},
                            {"name": "out", "access": "write", "kind": "scalar", "type": "F64"},
                        ],
                    },
                    {
                        "kind": "compute",
                        "name": "compute",
                        "static": False,
                        "ports": [
                            {"name": "cfg_c", "access": "read", "kind": "scalar", "type": "F64"},
                            {"name": "out", "access": "write", "kind": "scalar", "type": "F64"},
                        ],
                    },
                    {
                        "kind": "cleanup",
                        "name": "cleanup",
                        "static": False,
                        "ports": [],
                    },
                ],
            },
            {
                "name": "DualAlert",
                "cpp_type": "tapeout_test::DualAlert",
                "has_state": True,
                "methods": [
                    {
                        "kind": "event",
                        "name": "on_high",
                        "static": False,
                        "event_port": "high_ev",
                        "ports": [
                            {
                                "name": "high_ev",
                                "access": "read",
                                "kind": "event_payload",
                                "type": "F64",
                            },
                            {"name": "alert", "access": "write", "kind": "event", "type": "F64"},
                        ],
                    },
                    {
                        "kind": "event",
                        "name": "on_low",
                        "static": False,
                        "event_port": "low_ev",
                        "ports": [
                            {
                                "name": "low_ev",
                                "access": "read",
                                "kind": "event_payload",
                                "type": "F64",
                            },
                            {"name": "alert", "access": "write", "kind": "event", "type": "F64"},
                        ],
                    },
                ],
            },
            {
                "name": "VecSum",
                "cpp_type": "tapeout_test::VecSum",
                "has_state": False,
                "methods": [
                    {
                        "kind": "compute",
                        "name": "compute",
                        "static": True,
                        "ports": [
                            {
                                "name": "v",
                                "access": "read",
                                "kind": "tensor",
                                "type": "F64",
                                "ndim": 1,
                                "dims": [2],
                            },
                            {"name": "out", "access": "write", "kind": "scalar", "type": "F64"},
                        ],
                    }
                ],
            },
        ]
    )
    return load_registry(raw)


def test_per_method_read_isolation_and_handler_before_compute() -> None:
    reg = _make_call_graph_registry()
    g = Graph()
    g.declare_scalar_external("x", "F64")
    g.declare_scalar_external("y", "F64")
    g.declare_scalar_external("ev_a", "F64")
    g.declare_scalar_external("ev_b", "F64")

    x, y = ExternalRef("x"), ExternalRef("y")
    ev_a, ev_b = ExternalRef("ev_a"), ExternalRef("ev_b")

    # Three distinct upstream producers for cfg_a, cfg_b, cfg_c
    prod_a = g.add_node(NodeCall(definition="Add", inputs=(("a", x), ("b", x))))
    prod_b = g.add_node(NodeCall(definition="Add", inputs=(("a", x), ("b", y))))
    prod_c = g.add_node(NodeCall(definition="Add", inputs=(("a", y), ("b", y))))

    dual = g.add_node(
        NodeCall(
            definition="DualHandler",
            inputs=(
                ("cfg_a", OutputRef(prod_a, "output")),
                ("cfg_b", OutputRef(prod_b, "output")),
                ("cfg_c", OutputRef(prod_c, "output")),
            ),
            events=(
                ("ev_a", EventRef(ev_a, ev_a)),
                ("ev_b", EventRef(ev_b, ev_b)),
            ),
        )
    )
    g.add_output_ref("result", OutputRef(dual, "out"), type_name="F64")

    prepared = prepare_graph(g, reg)
    table = prepared.access_table

    # Locate calls by graph node
    c_prod_a = table.calls_for_node(prod_a)[0]
    c_prod_b = table.calls_for_node(prod_b)[0]
    c_prod_c = table.calls_for_node(prod_c)[0]

    dual_calls = table.calls_for_node(dual)
    assert [c.kind for c in dual_calls] == [
        CallKind.INIT,
        CallKind.EVENT_HANDLER,
        CallKind.EVENT_HANDLER,
        CallKind.COMPUTE,
        CallKind.CLEANUP,
    ]
    c_init, c_on_a, c_on_b, c_compute, c_cleanup = dual_calls

    # Exact per-method read isolation!
    ext_x = prepared.external_handler_calls[x]
    ext_y = prepared.external_handler_calls[y]
    assert prepared.call_deps[c_prod_a.call_id] == (ext_x,)
    assert prepared.call_deps[c_prod_b.call_id] == tuple(sorted((ext_x, ext_y)))
    assert prepared.call_deps[c_prod_c.call_id] == (ext_y,)

    assert c_on_a.reads == (ev_a, OutputRef(prod_a, "output"))
    assert c_on_a.trigger_event == ev_a
    assert prepared.call_deps[c_on_a.call_id] == (c_prod_a.call_id,)

    # ev_a was declared before ev_b, so on_b also carries the declaration-order edge from on_a
    # (without adding any extra read to on_b.reads).
    assert c_on_b.reads == (ev_b, OutputRef(prod_b, "output"))
    assert c_on_b.trigger_event == ev_b
    assert prepared.call_deps[c_on_b.call_id] == tuple(sorted((c_prod_b.call_id, c_on_a.call_id)))

    # COMPUTE reads ONLY cfg_c, and depends on prod_c PLUS BOTH wired handlers
    assert c_compute.reads == (OutputRef(prod_c, "output"),)
    assert prepared.call_deps[c_compute.call_id] == tuple(
        sorted((c_prod_c.call_id, c_on_a.call_id, c_on_b.call_id))
    )

    # INIT and CLEANUP are NOT runtime calls and NOT keys in call_deps
    assert c_init.call_id not in prepared.call_deps
    assert c_cleanup.call_id not in prepared.call_deps
    assert c_init not in table.runtime_calls()
    assert c_cleanup not in table.runtime_calls()
    assert table.writers_of(OutputRef(dual, "out")) == (
        c_init.call_id,
        c_on_a.call_id,
        c_on_b.call_id,
        c_compute.call_id,
    )

    # All referenced externals (data reads and event triggers) are external events
    assert prepared.external_events == frozenset({x, y, ev_a, ev_b})


def test_counter_threshold_alert_pulse_bbo_trigger_like_and_trigger_groups() -> None:
    reg = _make_call_graph_registry()
    g = Graph()
    g.declare_scalar_external("tick", "Unit")
    g.declare_scalar_external("price_in", "F64")
    g.declare_scalar_external("unused_ext", "F64")
    g.declare_trigger_group("fast", ["tick", "price_in"])

    tick = ExternalRef("tick")
    price_in = ExternalRef("price_in")

    # Constant (init-only, no runtime calls!)
    thresh_id = g.add_node(
        NodeCall(definition="Constant", params_json=encode_wire_json({"value": 100.0}))
    )

    # Counter with only on_increment wired (on_reset unwired -> no Call emitted for on_reset)
    counter_id = g.add_node(
        NodeCall(
            definition="Counter",
            events=(("trigger", EventRef(tick, tick)),),
            params_json=encode_wire_json(0.0),
        )
    )

    # BBOProducer -> MidPrice + chained FieldAccess(bid.price)
    bbo_id = g.add_node(NodeCall(definition="BBOProducer"))
    mid_id = g.add_node(
        NodeCall(definition="MidPrice", inputs=(("bbo", OutputRef(bbo_id, "bbo")),))
    )
    bid_id = g.add_node(
        FieldAccess(source=OutputRef(bbo_id, "bbo"), field_name="bid", field_type="Level")
    )
    bid_price_id = g.add_node(
        FieldAccess(source=OutputRef(bid_id, "field"), field_name="price", field_type="F64")
    )

    # ThresholdAlert reads Constant.output + MidPrice.mid, emits single-writer event 'alert'
    alert_id = g.add_node(
        NodeCall(
            definition="ThresholdAlert",
            inputs=(
                ("threshold", OutputRef(thresh_id, "output")),
                ("value", OutputRef(mid_id, "mid")),
            ),
        )
    )

    # Pulse triggered from price_in -> feeds EventLogger via trigger_like with data=bid_price
    pulse_id = g.add_node(NodeCall(definition="Pulse", inputs=(("input", price_in),)))
    logger_id = g.add_node(
        NodeCall(
            definition="EventLogger",
            events=(
                (
                    "log",
                    EventRef(
                        trigger=OutputRef(pulse_id, "pulse"),
                        data=OutputRef(bid_price_id, "field"),
                    ),
                ),
            ),
        )
    )

    # Downstream Add combining Counter.value and EventLogger.last
    sum_id = g.add_node(
        NodeCall(
            definition="Add",
            inputs=(
                ("a", OutputRef(counter_id, "value")),
                ("b", OutputRef(logger_id, "last")),
            ),
        )
    )
    g.add_output_ref("sum", OutputRef(sum_id, "output"), type_name="F64")
    g.add_output_ref(
        "alert_out",
        EventRef(OutputRef(alert_id, "alert"), OutputRef(alert_id, "alert")),
        type_name="F64",
    )

    # Verify prepare_graph works identically on Graph and GraphSnapshot
    prepared = prepare_graph(g, reg)
    assert prepared == prepare_graph(snapshot_from_graph(g), reg)

    table = prepared.access_table
    o2n = prepared.compacted.old_to_new

    # Constant has only INIT call; ThresholdAlert does NOT depend on Constant.init in runtime deps
    thresh_calls = table.calls_for_node(o2n[thresh_id])
    assert len(thresh_calls) == 1 and thresh_calls[0].kind == CallKind.INIT

    # Counter has INIT + on_increment (on_reset was unwired!)
    counter_calls = table.calls_for_node(o2n[counter_id])
    assert [(c.kind, c.method_name) for c in counter_calls] == [
        (CallKind.INIT, "init"),
        (CallKind.EVENT_HANDLER, "on_increment"),
    ]
    counter_inc = counter_calls[1]

    # Single-writer internal events (ThresholdAlert.alert, Pulse.pulse) have NO synthetic join
    alert_compute = table.calls_for_node(o2n[alert_id])[0]
    pulse_compute = table.calls_for_node(o2n[pulse_id])[0]
    bbo_compute = table.calls_for_node(o2n[bbo_id])[0]
    mid_compute = table.calls_for_node(o2n[mid_id])[0]
    assert prepared.event_producers[OutputRef(o2n[alert_id], "alert")] == alert_compute.call_id
    assert prepared.event_producers[OutputRef(o2n[pulse_id], "pulse")] == pulse_compute.call_id
    assert prepared.call_deps[alert_compute.call_id] == (mid_compute.call_id,)

    # EventLogger.on_log uses trigger_like(trigger=Pulse.pulse, data=FieldAccess(BBO.bid.price)):
    # reads transparently resolve through FieldAccess to BBOProducer.bbo, AND deps include BOTH
    # BBOProducer.compute (data) AND Pulse.compute (trigger)!
    logger_on_log = [
        c for c in table.calls_for_node(o2n[logger_id]) if c.kind == CallKind.EVENT_HANDLER
    ][0]
    assert logger_on_log.reads == (OutputRef(o2n[bbo_id], "bbo"),)
    assert logger_on_log.trigger_event == OutputRef(o2n[pulse_id], "pulse")
    assert prepared.call_deps[logger_on_log.call_id] == tuple(
        sorted((bbo_compute.call_id, pulse_compute.call_id))
    )

    # Downstream Add depends on Counter.on_increment (NOT Counter.init) and EventLogger.on_log
    sum_compute = table.calls_for_node(o2n[sum_id])[0]
    assert prepared.call_deps[sum_compute.call_id] == tuple(
        sorted((counter_inc.call_id, logger_on_log.call_id))
    )

    # Trigger group seeds and external_events
    assert prepared.trigger_group_seeds == {"fast": (tick, price_in)}
    assert prepared.external_events == frozenset({tick, price_in})


def test_synthetic_event_join_for_multi_writer_event() -> None:
    reg = _make_call_graph_registry()
    g = Graph()
    g.declare_scalar_external("hi", "F64")
    g.declare_scalar_external("lo", "F64")
    hi, lo = ExternalRef("hi"), ExternalRef("lo")

    dual_alert = g.add_node(
        NodeCall(
            definition="DualAlert",
            events=(
                ("high_ev", EventRef(hi, hi)),
                ("low_ev", EventRef(lo, lo)),
            ),
        )
    )
    logger = g.add_node(
        NodeCall(
            definition="EventLogger",
            events=(
                (
                    "log",
                    EventRef(
                        trigger=OutputRef(dual_alert, "alert"),
                        data=OutputRef(dual_alert, "alert"),
                    ),
                ),
            ),
        )
    )
    g.add_output_ref("logged", OutputRef(logger, "last"), type_name="F64")

    prepared = prepare_graph(g, reg)
    table = prepared.access_table
    alert_ref = OutputRef(dual_alert, "alert")

    on_high, on_low = table.event_writers_of(alert_ref)
    assert table[on_high].method_name == "on_high"
    assert table[on_low].method_name == "on_low"

    # Multi-writer event must synthesize a SYNTHETIC_EVENT_JOIN call
    join_id: CallId = prepared.event_producers[alert_ref]
    join_call = table[join_id]
    assert join_call.kind == CallKind.SYNTHETIC_EVENT_JOIN
    assert join_call.graph_node_id == dual_alert
    assert join_call.event_port == "alert"
    assert prepared.call_deps[join_id] == (on_high, on_low)
    assert join_call in table.runtime_calls()

    # Downstream EventLogger.on_log depends on join_id (as well as writers via payload read)
    on_log = [c for c in table.calls_for_node(logger) if c.kind == CallKind.EVENT_HANDLER][0]
    assert join_id in prepared.call_deps[on_log.call_id]
    assert on_high in prepared.call_deps[on_log.call_id]
    assert on_low in prepared.call_deps[on_log.call_id]


def test_transparent_tensor_gather_and_view_chain_pass_through() -> None:
    reg = _make_call_graph_registry()
    g = Graph()
    g.declare_scalar_external("x", "F64")
    g.declare_scalar_external("y", "F64")
    x, y = ExternalRef("x"), ExternalRef("y")

    add1 = g.add_node(NodeCall(definition="Add", inputs=(("a", x), ("b", x))))
    add2 = g.add_node(NodeCall(definition="Add", inputs=(("a", y), ("b", y))))

    # Diamond DAG of transparent tensor nodes:
    # TensorGather (2, 2) -> TensorTranspose (2, 2) -> TensorReshape (2, 2) -> TensorSlice (2,)
    gather_id = g.add_node(
        TensorGather(
            sources=(
                OutputRef(add1, "output"),
                OutputRef(add2, "output"),
                x,
                OutputRef(add1, "output"),
            ),
            shape=(2, 2),
            element_type="F64",
        )
    )
    trans_id = g.add_node(
        TensorTranspose(
            source=TensorSpec(OutputRef(gather_id, "value"), (2, 2)),
            axes=(1, 0),
            output_shape=(2, 2),
            element_type="F64",
        )
    )
    reshape_id = g.add_node(
        TensorReshape(
            source=TensorSpec(OutputRef(trans_id, "value"), (2, 2)),
            shape=(2, 2),
            element_type="F64",
        )
    )
    slice_id = g.add_node(
        TensorSlice(
            source=TensorSpec(OutputRef(reshape_id, "value"), (2, 2)),
            dims=(DimIndex(0), DimRange(0, 2, 1)),
            output_shape=(2,),
            element_type="F64",
        )
    )
    idx_id = g.add_node(
        TensorIndex(
            source=TensorSpec(OutputRef(slice_id, "value"), (2,)),
            indices=(1,),
            element_type="F64",
        )
    )

    vecsum = g.add_node(
        NodeCall(
            definition="VecSum",
            tensor_inputs=(("v", TensorSpec(OutputRef(slice_id, "value"), (2,))),),
        )
    )
    final_add = g.add_node(
        NodeCall(
            definition="Add",
            inputs=(
                ("a", OutputRef(vecsum, "out")),
                ("b", OutputRef(idx_id, "element")),
            ),
        )
    )
    g.add_output_ref("final", OutputRef(final_add, "output"), type_name="F64")

    prepared = prepare_graph(g, reg)
    table = prepared.access_table
    o2n = prepared.compacted.old_to_new

    c_add1 = table.calls_for_node(o2n[add1])[0]
    c_add2 = table.calls_for_node(o2n[add2])[0]
    c_vecsum = table.calls_for_node(o2n[vecsum])[0]
    c_final = table.calls_for_node(o2n[final_add])[0]

    # Transparent tensor intermediates produce NO calls of their own
    for trans_nid in (gather_id, trans_id, reshape_id, slice_id, idx_id):
        assert table.calls_for_node(o2n[trans_nid]) == ()

    # VecSum reads resolve transitively and deduplicated to add1, add2, x
    ext_x = prepared.external_handler_calls[x]
    assert c_vecsum.reads == (
        OutputRef(o2n[add1], "output"),
        OutputRef(o2n[add2], "output"),
        x,
    )
    assert prepared.call_deps[c_vecsum.call_id] == tuple(
        sorted((c_add1.call_id, c_add2.call_id, ext_x))
    )

    # final_add reads vecsum.out AND through TensorIndex -> TensorSlice -> ... -> add1, add2, x
    assert prepared.call_deps[c_final.call_id] == tuple(
        sorted((c_add1.call_id, c_add2.call_id, c_vecsum.call_id, ext_x))
    )


def test_event_producers_init_compute_handler_compute_and_missing_producer_error() -> None:
    raw: dict[str, Any] = copy.deepcopy(BASIC_REGISTRY_V2)
    raw["nodes"].extend(
        [
            {
                "name": "InitOnlyEvent",
                "cpp_type": "InitOnlyEvent",
                "has_state": False,
                "methods": [
                    {
                        "kind": "init",
                        "name": "init",
                        "static": True,
                        "ports": [
                            {"name": "ev", "access": "write", "kind": "event", "type": "F64"}
                        ],
                    }
                ],
            },
            {
                "name": "InitAndComputeEvent",
                "cpp_type": "InitAndComputeEvent",
                "has_state": False,
                "methods": [
                    {
                        "kind": "init",
                        "name": "init",
                        "static": True,
                        "ports": [
                            {"name": "ev", "access": "write", "kind": "event", "type": "F64"}
                        ],
                    },
                    {
                        "kind": "compute",
                        "name": "compute",
                        "static": True,
                        "ports": [
                            {"name": "x", "access": "read", "kind": "scalar", "type": "F64"},
                            {"name": "ev", "access": "write", "kind": "event", "type": "F64"},
                        ],
                    },
                ],
            },
            {
                "name": "HandlerAndComputeEvent",
                "cpp_type": "HandlerAndComputeEvent",
                "has_state": True,
                "methods": [
                    {
                        "kind": "event",
                        "name": "on_tick",
                        "static": False,
                        "event_port": "tick",
                        "ports": [
                            {
                                "name": "tick",
                                "access": "read",
                                "kind": "event_payload",
                                "type": "F64",
                            },
                            {"name": "alert", "access": "write", "kind": "event", "type": "F64"},
                        ],
                    },
                    {
                        "kind": "compute",
                        "name": "compute",
                        "static": False,
                        "ports": [
                            {"name": "x", "access": "read", "kind": "scalar", "type": "F64"},
                            {"name": "alert", "access": "write", "kind": "event", "type": "F64"},
                        ],
                    },
                ],
            },
        ]
    )
    reg = load_registry(raw)

    # 1. init + compute both writing same EventOut -> single runtime producer is compute (no join)
    g1 = Graph()
    g1.declare_scalar_external("x", "F64")
    ic = g1.add_node(NodeCall(definition="InitAndComputeEvent", inputs=(("x", ExternalRef("x")),)))
    lg1 = g1.add_node(
        NodeCall(
            definition="EventLogger",
            events=(("log", EventRef(OutputRef(ic, "ev"), OutputRef(ic, "ev"))),),
        )
    )
    g1.add_output_ref("out", OutputRef(lg1, "last"), type_name="F64")

    p1 = prepare_graph(g1, reg)
    t1 = p1.access_table
    ic_calls = t1.calls_for_node(ic)
    assert [c.kind for c in ic_calls] == [CallKind.INIT, CallKind.COMPUTE]
    ic_compute = ic_calls[1]
    assert p1.event_producers[OutputRef(ic, "ev")] == ic_compute.call_id
    assert all(c.kind != CallKind.SYNTHETIC_EVENT_JOIN for c in t1)

    # 2. EVENT_HANDLER + COMPUTE writing same EventOut -> SYNTHETIC_EVENT_JOIN(handler, compute)
    g2 = Graph()
    g2.declare_scalar_external("x", "F64")
    g2.declare_scalar_external("t", "F64")
    hc = g2.add_node(
        NodeCall(
            definition="HandlerAndComputeEvent",
            inputs=(("x", ExternalRef("x")),),
            events=(("tick", EventRef(ExternalRef("t"), ExternalRef("t"))),),
        )
    )
    lg2 = g2.add_node(
        NodeCall(
            definition="EventLogger",
            events=(("log", EventRef(OutputRef(hc, "alert"), OutputRef(hc, "alert"))),),
        )
    )
    g2.add_output_ref("out", OutputRef(lg2, "last"), type_name="F64")

    p2 = prepare_graph(g2, reg)
    t2 = p2.access_table
    hc_handler, hc_compute = t2.event_writers_of(OutputRef(hc, "alert"))
    assert t2[hc_handler].kind == CallKind.EVENT_HANDLER
    assert t2[hc_compute].kind == CallKind.COMPUTE
    assert hc_handler in p2.call_deps[hc_compute]

    join_id = p2.event_producers[OutputRef(hc, "alert")]
    assert t2[join_id].kind == CallKind.SYNTHETIC_EVENT_JOIN
    assert p2.call_deps[join_id] == (hc_handler, hc_compute)

    lg2_handler = [c for c in t2.calls_for_node(lg2) if c.kind == CallKind.EVENT_HANDLER][0]
    assert join_id in p2.call_deps[lg2_handler.call_id]

    # 3. init-only EventOut consumed by EVENT_HANDLER -> rejected by prepare_graph
    g3 = Graph()
    init_ev = g3.add_node(NodeCall(definition="InitOnlyEvent"))
    lg3 = g3.add_node(
        NodeCall(
            definition="EventLogger",
            events=(("log", EventRef(OutputRef(init_ev, "ev"), OutputRef(init_ev, "ev"))),),
        )
    )
    g3.add_output_ref("out", OutputRef(lg3, "last"), type_name="F64")

    with pytest.raises(GraphValidationError, match="not an event write port"):
        prepare_graph(g3, reg)

    # Defense-in-depth: build_access_table_and_call_graph itself raises GraphValidationError
    # if handed an unvalidated CompactedGraph with an EVENT_HANDLER triggered by init-only event.
    snap3 = snapshot_from_graph(g3)
    unvalidated_compacted = CompactedGraph(
        snapshot=snap3,
        registry=reg,
        field_resolutions={},
        old_to_new={0: 0, 1: 1},
        new_to_old=(0, 1),
    )
    with pytest.raises(GraphValidationError, match="no active runtime event producer") as exc_info:
        build_access_table_and_call_graph(unvalidated_compacted)
    assert exc_info.value.node_id == lg3
    assert exc_info.value.port == "log"


def _reachable_from_external(prepared: Any, seed_ext: ExternalRef) -> set[CallId]:
    """Simple forward reachability helper over PreparedGraph for trigger-group checks."""
    reverse_deps: dict[CallId, list[CallId]] = {}
    for consumer, deps in prepared.call_deps.items():
        for dep in deps:
            reverse_deps.setdefault(dep, []).append(consumer)

    table = prepared.access_table
    visited: set[CallId] = set()
    queue: list[CallId] = []
    for call in table.runtime_calls():
        if call.trigger_event == seed_ext:
            visited.add(call.call_id)
            queue.append(call.call_id)

    while queue:
        cur = queue.pop()
        for nxt in reverse_deps.get(cur, ()):
            nxt_call = table[nxt]
            if nxt_call.kind in (
                CallKind.EVENT_HANDLER,
                CallKind.SYNTHETIC_EXTERNAL_HANDLER,
                CallKind.SYNTHETIC_EVENT_HANDLER,
            ):
                continue
            if nxt not in visited:
                visited.add(nxt)
                queue.append(nxt)
    return visited


def test_synthetic_external_handler_for_external_reads_and_reachability() -> None:
    reg = _make_call_graph_registry()

    # Case 1: Add(x, x) depends on SYNTHETIC_EXTERNAL_HANDLER(x) and is reachable from x-only group
    g1 = Graph()
    g1.declare_scalar_external("x", "F64")
    g1.declare_trigger_group("x_only", ["x"])
    x = ExternalRef("x")
    add_id = g1.add_node(NodeCall(definition="Add", inputs=(("a", x), ("b", x))))
    g1.add_output_ref("out", OutputRef(add_id, "output"), type_name="F64")

    p1 = prepare_graph(g1, reg)
    t1 = p1.access_table
    syn_x_id = p1.external_handler_calls[x]
    syn_x = t1[syn_x_id]
    assert syn_x.kind == CallKind.SYNTHETIC_EXTERNAL_HANDLER
    assert syn_x.graph_node_id is None
    assert syn_x.external_name == "x"
    assert syn_x.trigger_event == x
    assert p1.call_deps[syn_x_id] == ()
    assert syn_x in t1.runtime_calls()

    add_call = t1.calls_for_node(add_id)[0]
    assert p1.call_deps[add_call.call_id] == (syn_x_id,)
    assert add_call.call_id in _reachable_from_external(p1, x)

    # Case 2: Add(x, Counter(tick).value) depends on BOTH SYNTHETIC_EXTERNAL_HANDLER(x)
    # AND Counter.on_increment (not just tick!).
    g2 = Graph()
    g2.declare_scalar_external("x", "F64")
    g2.declare_scalar_external("tick", "Unit")
    g2.declare_trigger_group("x_only", ["x"])
    g2.declare_trigger_group("tick_only", ["tick"])
    tick = ExternalRef("tick")
    counter_id = g2.add_node(
        NodeCall(
            definition="Counter",
            events=(("trigger", EventRef(tick, tick)),),
            params_json=encode_wire_json(0.0),
        )
    )
    add2_id = g2.add_node(
        NodeCall(
            definition="Add",
            inputs=(("a", x), ("b", OutputRef(counter_id, "value"))),
        )
    )
    g2.add_output_ref("out", OutputRef(add2_id, "output"), type_name="F64")

    p2 = prepare_graph(g2, reg)
    t2 = p2.access_table
    syn_x2 = p2.external_handler_calls[x]
    counter_inc = [
        c for c in t2.calls_for_node(counter_id) if c.kind == CallKind.EVENT_HANDLER
    ][0]
    add2_call = t2.calls_for_node(add2_id)[0]

    assert p2.call_deps[counter_inc.call_id] == ()
    assert p2.call_deps[add2_call.call_id] == tuple(sorted((syn_x2, counter_inc.call_id)))
    assert add2_call.call_id in _reachable_from_external(p2, x)
    assert add2_call.call_id in _reachable_from_external(p2, tick)
    assert counter_inc.call_id not in _reachable_from_external(p2, x)


def test_event_ref_trigger_preserved_in_plain_reads_and_transparent_views() -> None:
    reg = _make_call_graph_registry()
    g = Graph()
    g.declare_scalar_external("x", "F64")
    g.declare_scalar_external("tick", "Unit")
    x = ExternalRef("x")
    tick = ExternalRef("tick")

    src1 = g.add_node(NodeCall(definition="Add", inputs=(("a", x), ("b", x))))
    pulse = g.add_node(NodeCall(definition="Pulse", inputs=(("input", x),)))
    pulse_ev = OutputRef(pulse, "pulse")

    # 1. Plain scalar reads carrying internal (pulse) and external (tick) EventRef triggers
    plain_int = g.add_node(
        NodeCall(
            definition="Add",
            inputs=(
                ("a", EventRef(trigger=pulse_ev, data=OutputRef(src1, "output"))),
                ("b", OutputRef(src1, "output")),
            ),
        )
    )
    plain_ext = g.add_node(
        NodeCall(
            definition="Add",
            inputs=(
                ("a", EventRef(trigger=tick, data=OutputRef(src1, "output"))),
                ("b", OutputRef(src1, "output")),
            ),
        )
    )

    # 2. Gathered links with BOTH internal (pulse) and external (tick) triggers through reshape
    gather = g.add_node(
        TensorGather(
            sources=(
                EventRef(trigger=pulse_ev, data=OutputRef(src1, "output")),
                EventRef(trigger=tick, data=OutputRef(src1, "output")),
            ),
            shape=(2,),
            element_type="F64",
        )
    )
    reshaped = g.add_node(
        TensorReshape(
            source=TensorSpec(OutputRef(gather, "value"), (2,)),
            shape=(2,),
            element_type="F64",
        )
    )
    vecsum = g.add_node(
        NodeCall(
            definition="VecSum",
            tensor_inputs=(("v", TensorSpec(OutputRef(reshaped, "value"), (2,))),),
        )
    )

    # 3. Transparent FieldAccess wrapping an EventRef with internal trigger
    bbo = g.add_node(NodeCall(definition="BBOProducer"))
    bid = g.add_node(
        FieldAccess(
            source=EventRef(trigger=pulse_ev, data=OutputRef(bbo, "bbo")),
            field_name="bid",
            field_type="Level",
        )
    )
    bid_price = g.add_node(
        FieldAccess(source=OutputRef(bid, "field"), field_name="price", field_type="F64")
    )
    fa_consumer = g.add_node(
        NodeCall(
            definition="Add",
            inputs=(("a", OutputRef(bid_price, "field")), ("b", OutputRef(src1, "output"))),
        )
    )

    g.add_output_ref("o1", OutputRef(plain_int, "output"), type_name="F64")
    g.add_output_ref("o2", OutputRef(plain_ext, "output"), type_name="F64")
    g.add_output_ref("o3", OutputRef(vecsum, "out"), type_name="F64")
    g.add_output_ref("o4", OutputRef(fa_consumer, "output"), type_name="F64")

    prepared = prepare_graph(g, reg)
    table = prepared.access_table
    o2n = prepared.compacted.old_to_new

    c_src1 = table.calls_for_node(o2n[src1])[0]
    c_pulse = table.calls_for_node(o2n[pulse])[0]
    c_bbo = table.calls_for_node(o2n[bbo])[0]
    c_plain_int = table.calls_for_node(o2n[plain_int])[0]
    c_plain_ext = table.calls_for_node(o2n[plain_ext])[0]
    c_vecsum = table.calls_for_node(o2n[vecsum])[0]
    c_fa = table.calls_for_node(o2n[fa_consumer])[0]

    # SYNTHETIC_EVENT_HANDLER for Pulse.pulse
    pulse_ref = OutputRef(o2n[pulse], "pulse")
    syn_pulse_id = prepared.event_handler_calls[pulse_ref]
    syn_pulse = table[syn_pulse_id]
    assert syn_pulse.kind == CallKind.SYNTHETIC_EVENT_HANDLER
    assert syn_pulse.trigger_event == pulse_ref
    assert prepared.call_deps[syn_pulse_id] == (c_pulse.call_id,)
    assert syn_pulse in table.runtime_calls()

    syn_tick_id = prepared.external_handler_calls[tick]

    # Plain scalar read with internal trigger depends on BOTH data producer and syn_pulse
    assert prepared.call_deps[c_plain_int.call_id] == tuple(
        sorted((c_src1.call_id, syn_pulse_id))
    )
    # Plain scalar read with external trigger depends on BOTH data producer and syn_tick
    assert prepared.call_deps[c_plain_ext.call_id] == tuple(
        sorted((c_src1.call_id, syn_tick_id))
    )
    # Gathered + reshaped links preserve data + BOTH internal and external triggers
    assert prepared.call_deps[c_vecsum.call_id] == tuple(
        sorted((c_src1.call_id, syn_pulse_id, syn_tick_id))
    )
    # Chained FieldAccess preserves data + internal trigger
    assert prepared.call_deps[c_fa.call_id] == tuple(
        sorted((c_bbo.call_id, c_src1.call_id, syn_pulse_id))
    )


def test_external_handler_declaration_order_edges() -> None:
    reg = _make_call_graph_registry()

    # 1. Exact two-counter reset/tick ordering test in BOTH declaration orders
    def build_counter(first_ext: str, second_ext: str) -> tuple[Any, CallId, CallId]:
        g = Graph()
        for name in (first_ext, second_ext):
            g.declare_scalar_external(name, "F64" if name == "reset" else "Unit")
        reset_ref = ExternalRef("reset")
        tick_ref = ExternalRef("tick")
        cid = g.add_node(
            NodeCall(
                definition="Counter",
                events=(
                    ("trigger", EventRef(tick_ref, tick_ref)),
                    ("new_value", EventRef(reset_ref, reset_ref)),
                ),
                params_json=encode_wire_json(0.0),
            )
        )
        g.add_output_ref("v", OutputRef(cid, "value"), type_name="F64")
        p = prepare_graph(g, reg)
        calls = {
            c.method_name: c.call_id
            for c in p.access_table.calls_for_node(cid)
            if c.kind == CallKind.EVENT_HANDLER
        }
        return p, calls["on_increment"], calls["on_reset"]

    # reset declared before tick -> on_increment depends on on_reset
    p_rt, inc_rt, rst_rt = build_counter("reset", "tick")
    assert p_rt.call_deps[rst_rt] == ()
    assert p_rt.call_deps[inc_rt] == (rst_rt,)

    # tick declared before reset -> on_reset depends on on_increment
    p_tr, inc_tr, rst_tr = build_counter("tick", "reset")
    assert p_tr.call_deps[inc_tr] == ()
    assert p_tr.call_deps[rst_tr] == (inc_tr,)

    # 2. Same external on two handlers of the same node -> NO ordering edge between them
    g_same = Graph()
    g_same.declare_scalar_external("ev", "F64")
    ev = ExternalRef("ev")
    da = g_same.add_node(
        NodeCall(
            definition="DualAlert",
            events=(("high_ev", EventRef(ev, ev)), ("low_ev", EventRef(ev, ev))),
        )
    )
    g_same.add_output_ref("a", OutputRef(da, "alert"), type_name="F64")
    p_same = prepare_graph(g_same, reg)
    on_high, on_low = p_same.access_table.event_writers_of(OutputRef(da, "alert"))
    assert p_same.call_deps[on_high] == ()
    assert p_same.call_deps[on_low] == ()

    # 3. Three distinct externals (a, b, c) + internal event handler on one node:
    # every earlier->later pair gets a direct edge so omitting the middle external preserves a -> c
    raw_tri = copy.deepcopy(BASIC_REGISTRY_V2)
    raw_tri["nodes"].append(
        {
            "name": "QuadHandler",
            "cpp_type": "tapeout_test::QuadHandler",
            "has_state": True,
            "methods": [
                {
                    "kind": "event",
                    "name": f"on_{k}",
                    "static": False,
                    "event_port": f"ev_{k}",
                    "ports": [
                        {
                            "name": f"ev_{k}",
                            "access": "read",
                            "kind": "event_payload",
                            "type": "Unit",
                        },
                        {"name": "out", "access": "write", "kind": "scalar", "type": "F64"},
                    ],
                }
                for k in ("a", "b", "c", "int")
            ],
        }
    )
    tri_reg = load_registry(raw_tri)
    g_tri = Graph()
    g_tri.declare_scalar_external("x", "F64")
    g_tri.declare_scalar_external("ext_a", "Unit")
    g_tri.declare_scalar_external("ext_b", "Unit")
    g_tri.declare_scalar_external("ext_c", "Unit")
    pulse_id = g_tri.add_node(NodeCall(definition="Pulse", inputs=(("input", ExternalRef("x")),)))
    quad_id = g_tri.add_node(
        NodeCall(
            definition="QuadHandler",
            events=(
                ("ev_a", EventRef(ExternalRef("ext_a"), ExternalRef("ext_a"))),
                ("ev_b", EventRef(ExternalRef("ext_b"), ExternalRef("ext_b"))),
                ("ev_c", EventRef(ExternalRef("ext_c"), ExternalRef("ext_c"))),
                ("ev_int", EventRef(OutputRef(pulse_id, "pulse"), OutputRef(pulse_id, "pulse"))),
            ),
        )
    )
    g_tri.add_output_ref("o", OutputRef(quad_id, "out"), type_name="F64")
    p_tri = prepare_graph(g_tri, tri_reg)
    qcalls = {
        c.method_name: c.call_id
        for c in p_tri.access_table.calls_for_node(quad_id)
        if c.kind == CallKind.EVENT_HANDLER
    }
    pulse_cid = p_tri.access_table.calls_for_node(pulse_id)[0].call_id
    assert p_tri.call_deps[qcalls["on_a"]] == ()
    assert p_tri.call_deps[qcalls["on_b"]] == (qcalls["on_a"],)
    # Direct edge from on_a to on_c (in addition to on_b -> on_c) survives omitting ext_b!
    assert p_tri.call_deps[qcalls["on_c"]] == tuple(sorted((qcalls["on_a"], qcalls["on_b"])))
    # Internal-event handler gets NO ordering edges with external-triggered handlers
    assert p_tri.call_deps[qcalls["on_int"]] == (pulse_cid,)


def test_linear_tuple_sharing_across_wide_gather_and_deep_unary_views() -> None:
    width = 500
    depth = 500
    raw = copy.deepcopy(BASIC_REGISTRY_V2)
    raw["nodes"].append(
        {
            "name": "WideVecSum",
            "cpp_type": "tapeout_test::WideVecSum",
            "has_state": False,
            "methods": [
                {
                    "kind": "compute",
                    "name": "compute",
                    "static": True,
                    "ports": [
                        {
                            "name": "v",
                            "access": "read",
                            "kind": "tensor",
                            "type": "F64",
                            "ndim": 1,
                            "dims": [width],
                        },
                        {"name": "out", "access": "write", "kind": "scalar", "type": "F64"},
                    ],
                }
            ],
        }
    )
    reg = load_registry(raw)

    g = Graph()
    sources: list[OutputRef] = []
    for i in range(width):
        ext_name = f"x_{i}"
        g.declare_scalar_external(ext_name, "F64")
        ext_ref = ExternalRef(ext_name)
        nid = g.add_node(NodeCall(definition="Add", inputs=(("a", ext_ref), ("b", ext_ref))))
        sources.append(OutputRef(nid, "output"))

    gather_id = g.add_node(
        TensorGather(sources=tuple(sources), shape=(width,), element_type="F64")
    )
    cur_id = gather_id
    first_reshape_id = -1
    for step in range(depth):
        cur_id = g.add_node(
            TensorReshape(
                source=TensorSpec(OutputRef(cur_id, "value"), (width,)),
                shape=(width,),
                element_type="F64",
            )
        )
        if step == 0:
            first_reshape_id = cur_id

    sum_first = g.add_node(
        NodeCall(
            definition="WideVecSum",
            tensor_inputs=(("v", TensorSpec(OutputRef(first_reshape_id, "value"), (width,))),),
        )
    )
    sum_last = g.add_node(
        NodeCall(
            definition="WideVecSum",
            tensor_inputs=(("v", TensorSpec(OutputRef(cur_id, "value"), (width,))),),
        )
    )
    g.add_output_ref("o1", OutputRef(sum_first, "out"), type_name="F64")
    g.add_output_ref("o2", OutputRef(sum_last, "out"), type_name="F64")

    prepared = prepare_graph(g, reg)
    table = prepared.access_table
    o2n = prepared.compacted.old_to_new

    c_first = table.calls_for_node(o2n[sum_first])[0]
    c_last = table.calls_for_node(o2n[sum_last])[0]
    assert len(c_first.reads) == width
    # Exact tuple identity sharing across all 500 unary views!
    assert c_first.reads is c_last.reads

