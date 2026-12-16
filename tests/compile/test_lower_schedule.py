"""Tests for ExecutionGraph, gather-copy, construction-order, and trigger-group lowering."""

from __future__ import annotations

from pathlib import Path

from tapeout.compile import ScheduledCopy, immovable_for_emit, lower_schedule
from tapeout.ir.graph import Graph
from tapeout.ir.nodes import (
    DimIndex,
    DimRange,
    EventTensorSpec,
    ExternalDecl,
    NodeCall,
    OutputDecl,
    TensorGather,
    TensorIndex,
    TensorReshape,
    TensorSlice,
    TensorSpec,
    TensorTranspose,
)
from tapeout.ir.refs import EventRef, ExternalRef, OutputRef
from tapeout.prep import (
    DecodedParamStruct,
    GraphSnapshot,
    NodeRegistry,
    index_registry,
    load_registry,
    prepare_graph,
)
from tapeout.registry import RegistrySpec, StructuralScalar
from tapeout.sort import ExecutionHints, FifoScheduler, restrict_to, validate_plan
from tests.emit import REGISTRY_PATH
from tests.prep.builders import (
    import_generated_basic_module,
    make_registry,
    method,
    node_def,
    port,
)


def test_lower_schedule_multi_writer_counter_and_trigger_groups(tmp_path: Path) -> None:
    """Real generated graph with multi-writer Counter.value and trigger groups validates cleanly."""
    m = import_generated_basic_module(tmp_path, "_tapeout_compile_sched_basic")
    reg = load_registry(REGISTRY_PATH)

    with Graph() as g:
        px = m.F64.external("px")
        tick = m.Unit.external("tick")
        reset = m.F64.external("reset")
        _dead = m.Add(a=px, b=px)
        c = m.Constant(m.ConstantInit(value=10.0))
        cnt = m.Counter(trigger=tick, new_value=reset, initial=1.0)
        total = m.Add(a=c, b=cnt)
        alert = m.ThresholdAlert(threshold=c, value=total)
        logged = m.EventLogger(alert.alert)
        g.add_output("logged", logged)
        g.add_output("count", cnt)
        g.add_trigger_group("ticks_only", [tick])
        g.add_trigger_group("resets_only", [reset])

    prepared = prepare_graph(g, reg)
    sched = lower_schedule(prepared)

    # Full plan validates against the lowered ExecutionGraph (incl. WavefrontScheduler!).
    validate_plan(sched.propagation, sched.graph)
    assert list(sched.entries) == ["all", "ticks_only", "resets_only"]
    assert sched.entries["all"].clears == ("px", "tick", "reset")
    assert sched.entries["ticks_only"].clears == ("tick",)
    assert sched.entries["resets_only"].clears == ("reset",)

    # Original sparse node IDs are preserved in construction order (dead node 0 omitted).
    assert 0 not in sched.instance_order
    assert sched.instance_order == (
        c.ref.node_id,
        cnt.ref.node_id,
        total.ref.node_id,
        alert.node_id,
        logged.ref.node_id,
    )

    # Multi-writer Counter.value has 2 runtime writers so it is NOT registered as a single-writer
    # EdgeId, while single-writer Add.output IS registered.
    from tapeout.sort import NodeId

    cnt_calls = {
        NodeId(c_entry.call_id)
        for c_entry in prepared.access_table.calls_for_node(cnt.ref.node_id)
        if c_entry.kind.value == "event_handler"
    }
    assert len(cnt_calls) == 2
    assert all(len(sched.graph.node_outputs.get(cid, set())) == 0 for cid in cnt_calls)

    # Trigger group "ticks_only" schedules on_increment but NOT on_reset.
    tick_nodes = set(sched.entries["ticks_only"].plan.all_nodes())
    tick_methods = {
        prepared.access_table[binding].method_name
        for nid in tick_nodes
        if isinstance(binding := sched.call_bindings[nid], int)
    }
    assert "on_increment" in tick_methods
    assert "on_reset" not in tick_methods
    assert "on_log" in tick_methods


def test_immovable_for_emit_pins_externals_and_event_outputs() -> None:
    reg = load_registry(REGISTRY_PATH)
    g = Graph()
    g.declare_scalar_external("x", "F64")
    pulse_id = g.add_node(NodeCall(definition="Pulse", inputs=(("input", ExternalRef("x")),)))
    add_id = g.add_node(
        NodeCall(definition="Add", inputs=(("a", ExternalRef("x")), ("b", ExternalRef("x"))))
    )
    g.add_output_ref("p", OutputRef(pulse_id, "pulse"), type_name="Unit")
    g.add_output_ref("a", OutputRef(add_id, "output"), type_name="F64")

    prepared = prepare_graph(g, reg)
    pinned = immovable_for_emit(prepared.validated)
    assert ExternalRef("x") in pinned
    assert OutputRef(pulse_id, "pulse") in pinned
    assert OutputRef(add_id, "output") not in pinned


def test_lower_schedule_gather_copies_triggers_and_init_copy_boundaries() -> None:
    """Gather copies pin externals, preserve EventRef triggers, and populate init_copies."""
    reg = make_registry(
        node_def(
            "Const",
            method("init", "init", port("out", "write", "scalar", "F64")),
        ),
        node_def(
            "Producer",
            method(
                "compute",
                "compute",
                port("x", "read", "scalar", "F64"),
                port("out", "write", "scalar", "F64"),
            ),
        ),
        node_def(
            "Vec3",
            method(
                "compute",
                "compute",
                port("v", "read", "tensor", "F64", ndim=1, dims=(3,)),
                port("sum", "write", "scalar", "F64"),
            ),
        ),
    )
    g = Graph()
    g.declare_scalar_external("x", "F64")
    g.declare_scalar_external("clk", "Unit")
    c_id = g.add_node(NodeCall(definition="Const"))
    p_id = g.add_node(NodeCall(definition="Producer", inputs=(("x", ExternalRef("x")),)))
    # Slot 0: ExternalRef("x") (immovable -> copied at boundary 0)
    # Slot 1: OutputRef(p_id, "out") (movable -> nested in-place)
    # Slot 2: EventRef(clk, OutputRef(c_id, "out")) (duplicate/init-only -> copied if pinned,
    #         or let's duplicate c_id so slot 2 nests and let's pin c_id via extra_immovable!)
    gath_id = g.add_node(
        TensorGather(
            sources=(
                ExternalRef("x"),
                OutputRef(p_id, "out"),
                EventRef(trigger=ExternalRef("clk"), data=OutputRef(c_id, "out")),
            ),
            shape=(3,),
            element_type="F64",
        )
    )
    v_id = g.add_node(
        NodeCall(
            definition="Vec3",
            tensor_inputs=(("v", TensorSpec(OutputRef(gath_id, "value"), (3,))),),
        )
    )
    g.add_output_ref("sum", OutputRef(v_id, "sum"), type_name="F64")
    g.declare_trigger_group("clk_only", ["clk"])

    prepared = prepare_graph(g, reg)
    sched = lower_schedule(prepared, extra_immovable={OutputRef(c_id, "out")})
    validate_plan(sched.propagation, sched.graph)

    # Producer output nested in-place at slot 1; ExternalRef("x") and pinned Const copied!
    assert OutputRef(p_id, "out") in sched.gather_plan.nesting_allocations
    copies = [b for b in sched.call_bindings.values() if isinstance(b, ScheduledCopy)]
    assert len(copies) == 2
    by_slot = {sc.copy.dest_index: sc for sc in copies}
    assert by_slot[0].source_node_id is None
    assert by_slot[0].source_initialized_at_init is True
    assert by_slot[2].source_node_id == c_id
    assert by_slot[2].source_initialized_at_init is True

    # init_copies: ExternalRef copy at boundary 0, Const copy right after Const's construction!
    c_pos = sched.instance_order.index(c_id)
    assert sched.init_copies == {
        0: (by_slot[0].call_id,),
        c_pos + 1: (by_slot[2].call_id,),
    }

    # Both copies precede Vec3.compute in the full schedule.
    order = sched.propagation.all_nodes()
    vec3_nid = next(
        nid
        for nid, b in sched.call_bindings.items()
        if isinstance(b, int) and prepared.access_table[b].graph_node_id == v_id
    )
    assert order.index(by_slot[0].call_id) < order.index(vec3_nid)
    assert order.index(by_slot[2].call_id) < order.index(vec3_nid)

    # Trigger group "clk_only" reaches the clk-triggered slot-2 copy and Vec3.compute!
    clk_nodes = set(sched.entries["clk_only"].plan.all_nodes())
    assert by_slot[2].call_id in clk_nodes
    assert vec3_nid in clk_nodes
    assert by_slot[0].call_id not in clk_nodes


def test_literal_is_copied_into_gather_before_its_consumer_is_constructed() -> None:
    base_reg = load_registry(REGISTRY_PATH).spec
    const_node = load_registry(
        {
            "schema_version": 2,
            "types": [{"name": "F64", "cpp_type": "double", "kind": "builtin"}],
            "nodes": [
                {
                    "name": "ConstantF64",
                    "cpp_type": "tapeout::ConstantF64",
                    "cpp_header": "tapeout/constant.hpp",
                    "has_state": False,
                    "nttp_params": [
                        {"name": "value", "cpp_type": "double", "type": "f64"},
                    ],
                    "methods": [
                        {
                            "kind": "init",
                            "name": "init",
                            "is_static": True,
                            "ports": [
                                {
                                    "name": "output",
                                    "access": "write",
                                    "kind": "scalar",
                                    "type": "F64",
                                    "immutable": True,
                                },
                            ],
                        }
                    ],
                }
            ],
        }
    ).spec.nodes[0]
    reg = index_registry(base_reg.model_copy(update={"nodes": (*base_reg.nodes, const_node)}))
    source = OutputRef(7, "output")
    element = OutputRef(1, "element")
    snapshot = GraphSnapshot(
        externals=(),
        nodes={
            0: NodeCall("Add", inputs=(("a", element), ("b", element))),
            1: TensorIndex(TensorSpec(OutputRef(2, "value"), (1,)), (0,), "F64"),
            2: TensorGather((source,), (1,), "F64"),
            7: NodeCall("ConstantF64", nttp_args=(("value", StructuralScalar("f64", 3.0)),)),
        },
        tags={nid: frozenset() for nid in (0, 1, 2, 7)},
        unique_names={nid: () for nid in (0, 1, 2, 7)},
        outputs=(OutputDecl("sum", OutputRef(0, "output"), "F64"),),
        trigger_groups=(),
    )
    schedule = lower_schedule(prepare_graph(snapshot, reg))
    assert schedule.instance_order == (7, 0)
    (copy_id,) = schedule.init_copies[1]
    copy = schedule.call_bindings[copy_id]
    assert isinstance(copy, ScheduledCopy)
    assert copy.copy.source == source and copy.copy.dest_buffer_id == 2


def test_repeated_source_shares_dependencies_and_preserves_each_trigger() -> None:
    g = Graph()
    g.declare_scalar_external("x", "F64")
    ticks = [f"tick{i}" for i in range(64)]
    for tick in ticks:
        g.declare_scalar_external(tick, "Unit")
    links = tuple(EventRef(ExternalRef(t), ExternalRef("x")) for t in ticks)
    buf = g.add_node(TensorGather(links, (len(ticks),), "F64"))
    g.add_output_ref("values", OutputRef(buf, "value"), type_name="F64", shape=(len(ticks),))
    g.declare_trigger_group("first", [ticks[0]])
    g.declare_trigger_group("last", [ticks[-1]])

    sched = lower_schedule(prepare_graph(g, make_registry()))
    validate_plan(sched.propagation, sched.graph)
    assert sum(map(len, sched.graph.nodes.values())) <= 3 * len(ticks)
    for group in ("first", "last"):
        copies = {
            binding.copy.dest_index
            for nid in sched.entries[group].plan.all_nodes()
            if isinstance(binding := sched.call_bindings[nid], ScheduledCopy)
        }
        assert copies == set(range(len(ticks)))


def test_aggregate_and_tensor_event_readers_wait_for_their_own_gather_slots() -> None:
    out = port("out", "write", "scalar", "F64")
    scalars = port("items", "read", "aggregate_scalar", "F64")
    tensors = port("items", "read", "aggregate_tensor", "F64", ndim=1, dims=(2,))
    payload = port("items", "read", "event_tensor_payload", "F64", ndim=1, dims=(2,))
    reg = make_registry(
        node_def("Scalars", method("compute", "sum", scalars, out)),
        node_def("Tensors", method("compute", "total", tensors, out)),
        node_def(
            "Event", method("event", "on_tick", payload, out, is_static=False), has_state=True
        ),
    )
    g = Graph()
    for name in ("x", "y"):
        g.declare_scalar_external(name, "F64")
    buf = g.add_node(TensorGather((ExternalRef("x"), ExternalRef("y")), (2,), "F64"))
    vec = TensorSpec(OutputRef(buf, "value"), (2,))
    idx = g.add_node(TensorIndex(vec, (1,), "F64"))
    event = EventTensorSpec(EventRef(ExternalRef("x"), OutputRef(buf, "value")), (2,))
    readers = (
        NodeCall("Scalars", aggregate_inputs=(("items", (OutputRef(idx, "element"),)),)),
        NodeCall("Tensors", aggregate_tensor_inputs=(("items", (vec,)),)),
        NodeCall("Event", tensor_events=(("items", event),)),
    )
    for reader in readers:
        g.add_output_ref(reader.definition, OutputRef(g.add_node(reader), "out"), type_name="F64")
    g.declare_trigger_group("x_only", ["x"])

    sched = lower_schedule(prepare_graph(g, reg), scheduler=FifoScheduler)
    validate_plan(sched.propagation, sched.graph)
    order = sched.propagation.all_nodes()
    methods = {
        sched.prepared.access_table[b].method_name: nid
        for nid, b in sched.call_bindings.items() if isinstance(b, int)
    }
    copies = {
        b.copy.dest_index: nid
        for nid, b in sched.call_bindings.items() if isinstance(b, ScheduledCopy)
    }
    assert order.index(copies[1]) < order.index(methods["sum"])
    assert methods["sum"] not in sched.entries["x_only"].plan.all_nodes()
    for name in ("total", "on_tick"):
        assert set(copies.values()) <= set(sched.graph.nodes[methods[name]])


def _registry_with_constant_f64(base: RegistrySpec | None = None) -> NodeRegistry:
    base_reg = load_registry(REGISTRY_PATH).spec if base is None else base
    const_node = load_registry(
        {
            "schema_version": 2,
            "types": [{"name": "F64", "cpp_type": "double", "kind": "builtin"}],
            "nodes": [
                {
                    "name": "ConstantF64",
                    "cpp_type": "tapeout::ConstantF64",
                    "cpp_header": "tapeout/constant.hpp",
                    "has_state": False,
                    "nttp_params": [
                        {"name": "value", "cpp_type": "double", "type": "f64"},
                    ],
                    "methods": [
                        {
                            "kind": "init",
                            "name": "init",
                            "is_static": True,
                            "ports": [
                                {
                                    "name": "output",
                                    "access": "write",
                                    "kind": "scalar",
                                    "type": "F64",
                                    "immutable": True,
                                },
                            ],
                        }
                    ],
                }
            ],
        }
    ).spec.nodes[0]
    return index_registry(base_reg.model_copy(update={"nodes": (*base_reg.nodes, const_node)}))


def test_indexed_method_reads_keep_only_selected_sources_and_view_triggers() -> None:
    g = Graph()
    for name in ("x", "y", "clk"):
        g.declare_scalar_external(name, "F64")
        g.declare_trigger_group(f"{name}_only", [name])
    x, y, clk = ExternalRef("x"), ExternalRef("y"), ExternalRef("clk")

    def pulse(name: str, index: TensorIndex) -> OutputRef:
        element = OutputRef(g.add_node(index), "element")
        reader = g.add_node(NodeCall("Pulse", inputs=(("input", element),)))
        event = OutputRef(reader, "pulse")
        g.add_output_ref(name, EventRef(event, event), type_name="Unit")
        return event

    buf = g.add_node(TensorGather((x, EventRef(clk, y)), (2,), "F64"))
    row = g.add_node(TensorReshape(TensorSpec(OutputRef(buf, "value"), (2,)), (1, 2), "F64"))
    first = pulse("first", TensorIndex(TensorSpec(OutputRef(row, "value"), (1, 2)), (0, 0), "F64"))

    fixed = g.add_node(
        NodeCall("ConstantF64", nttp_args=(("value", StructuralScalar("f64", 1.0)),))
    )
    values = g.add_node(TensorGather((OutputRef(fixed, "output"), y), (2,), "F64"))
    clocked = TensorSpec(EventRef(clk, OutputRef(values, "value")), (2,))
    view = g.add_node(TensorSlice(clocked, (DimRange(0, 1),), (1,), "F64"))
    tick = pulse("tick", TensorIndex(TensorSpec(OutputRef(view, "value"), (1,)), (0,), "F64"))

    sched = lower_schedule(prepare_graph(g, _registry_with_constant_f64()))
    runtime = sched.entries["all"].plan
    validate_plan(sched.propagation, sched.graph)
    validate_plan(runtime, restrict_to(sched.graph, set(runtime.all_nodes())))
    (init_copy,) = sched.init_copies[sched.instance_order.index(fixed) + 1]
    assert init_copy in sched.propagation.all_nodes() and init_copy not in runtime.all_nodes()
    for event, trigger in ((first, x), (tick, clk)):
        reader = sched.graph.events[sched.event_ids[event]]
        frame = runtime.find_root_frame(sched.event_ids[trigger])
        assert frame is not None and reader in frame.nodes()
        for ref in (x, y, clk):
            plan = sched.entries[f"{ref.name}_only"].plan
            assert (reader in plan.all_nodes()) == (ref == trigger)


def test_nested_copy_follows_column_major_views_to_initialized_slot() -> None:
    g = Graph()
    for name in ("x", "y"):
        g.declare_scalar_external(name, "F64")
    literal = g.add_node(
        NodeCall("ConstantF64", nttp_args=(("value", StructuralScalar("f64", 3.0)),))
    )
    sources = (ExternalRef("x"), OutputRef(literal, "output"), ExternalRef("y"), ExternalRef("x"))
    buf = g.add_node(TensorGather(sources, (4,), "F64"))
    matrix = g.add_node(TensorReshape(TensorSpec(OutputRef(buf, "value"), (4,)), (2, 2), "F64"))
    trans = g.add_node(
        TensorTranspose(TensorSpec(OutputRef(matrix, "value"), (2, 2)), (1, 0), (2, 2), "F64")
    )
    column = g.add_node(
        TensorSlice(
            TensorSpec(OutputRef(trans, "value"), (2, 2)),
            (DimRange(0, 2), DimIndex(1)), (2,), "F64",
        )
    )
    idx = g.add_node(TensorIndex(TensorSpec(OutputRef(column, "value"), (2,)), (0,), "F64"))
    outer = g.add_node(TensorGather((OutputRef(idx, "element"),), (1,), "F64"))
    g.add_output_ref("value", OutputRef(outer, "value"), type_name="F64", shape=(1,))

    sched = lower_schedule(prepare_graph(g, _registry_with_constant_f64(make_registry().spec)))
    inner_id, outer_id = sched.init_copies[1]
    inner_copy = sched.call_bindings[inner_id]
    outer_copy = sched.call_bindings[outer_id]
    assert isinstance(inner_copy, ScheduledCopy) and inner_copy.copy.dest_index == 1
    assert isinstance(outer_copy, ScheduledCopy) and outer_copy.copy.dest_buffer_id == outer
    assert inner_id in sched.graph.nodes[outer_id]


def test_lower_schedule_topologically_orders_out_of_order_wire_instances() -> None:
    """Out-of-order wire JSON node IDs are still topologically ordered for construction."""
    reg = load_registry(REGISTRY_PATH)
    # Node 0 (Add) depends on Node 1 (Constant): valid DAG, non-topological ID order!
    snap = GraphSnapshot(
        externals=(ExternalDecl("x", "F64"),),
        nodes={
            0: NodeCall(
                definition="Add",
                inputs=(("a", OutputRef(1, "output")), ("b", ExternalRef("x"))),
            ),
            1: NodeCall(
                definition="Constant",
                params=DecodedParamStruct((("value", 7.0),)),
            ),
        },
        tags={0: frozenset(), 1: frozenset()},
        unique_names={0: (), 1: ()},
        outputs=(OutputDecl("y", OutputRef(0, "output"), "F64"),),
        trigger_groups=(),
    )
    prepared = prepare_graph(snap, reg)
    sched = lower_schedule(prepared)
    assert sched.instance_order == (1, 0)
    validate_plan(sched.propagation, sched.graph)


def test_lower_schedule_multi_writer_internal_event_join_and_synthetic_hints() -> None:
    """Multi-writer internal event uses SYNTHETIC_EVENT_JOIN as sole registered producer."""
    reg = make_registry(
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
    g = Graph()
    g.declare_scalar_external("a", "Unit")
    g.declare_scalar_external("b", "Unit")
    em_id = g.add_node(
        NodeCall(
            definition="DualEmitter",
            events=(
                ("ev_a", EventRef(ExternalRef("a"), ExternalRef("a"))),
                ("ev_b", EventRef(ExternalRef("b"), ExternalRef("b"))),
            ),
        )
    )
    snk_id = g.add_node(
        NodeCall(
            definition="Sink",
            events=(("inp", EventRef(OutputRef(em_id, "fired"), OutputRef(em_id, "fired"))),),
        )
    )
    g.add_output_ref("out", OutputRef(snk_id, "out"), type_name="F64")
    g.declare_trigger_group("only_a", ["a"])

    prepared = prepare_graph(g, reg)
    sched = lower_schedule(prepared)
    validate_plan(sched.propagation, sched.graph)

    fired_ev = sched.event_ids[OutputRef(em_id, "fired")]
    join_nid = sched.graph.events[fired_ev]
    assert sched.call_bindings[join_nid] is None
    assert sched.graph.execution_hints[join_nid] == ExecutionHints.synthetic()

    # In "only_a", on_a -> join -> Sink.on_in are all reached; on_b is excluded.
    a_nodes = set(sched.entries["only_a"].plan.all_nodes())
    a_methods = {
        prepared.access_table[b].method_name
        for nid in a_nodes
        if isinstance(b := sched.call_bindings[nid], int)
    }
    assert a_methods == {"on_a", "on_in"}
    assert join_nid in a_nodes
