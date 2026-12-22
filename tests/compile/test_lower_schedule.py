"""Tests for ExecutionGraph, gather-copy, construction-order, and trigger-group lowering."""

from __future__ import annotations

from pathlib import Path

import pytest

from tapeout.compile import (
    LoweredSchedule,
    ScheduledCopy,
    immovable_for_emit,
    lower_board,
    lower_schedule,
)
from tapeout.emit import BufferRef, Copy, Ref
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
from tapeout.sort import ExecutionHints, FifoScheduler, NodeId, restrict_to, validate_plan
from tests.emit import REGISTRY_PATH
from tests.prep.builders import (
    import_generated_basic_module,
    make_registry,
    method,
    node_def,
    port,
)


def _runtime_node(sched: LoweredSchedule, graph_node: int) -> NodeId:
    (node,) = (
        nid
        for nid, binding in sched.call_bindings.items()
        if isinstance(binding, int)
        and sched.prepared.access_table[binding].graph_node_id == graph_node
    )
    return node


def test_ordinary_reads_follow_real_writers_in_each_entry(tmp_path: Path) -> None:
    m = import_generated_basic_module(tmp_path, "_tapeout_sched_samples")
    with Graph() as g:
        x = m.F64.external("x")
        a = m.Unit.external("a")
        b = m.F64.external("b")
        sample = x.trigger_like(a)
        y = m.Add(a=sample, b=x)
        assert y.ref == m.Add(a=x, b=x).ref
        last = m.EventLogger(sample)
        z = m.Add(a=last, b=last)
        independent = m.Add(a=b, b=b)
        mixed = m.Add(a=last, b=independent)
        g.add_output("y", y)
        g.add_output("z", z)
        g.add_output("mixed", mixed)
        g.add_trigger_group("x_only", [x])
        g.add_trigger_group("a_only", [a])
        g.add_trigger_group("b_only", [b])

    sched = lower_schedule(prepare_graph(g, load_registry(REGISTRY_PATH)))
    y_id, logger, z_id, other, mix = (
        _runtime_node(sched, edge.ref.node_id) for edge in (y, last, z, independent, mixed)
    )
    assert sched.graph.nodes[z_id] == [logger]
    assert set(sched.graph.nodes[mix]) == {logger, other}

    full = sched.entries["all"].plan
    x_frame = full.find_root_frame(sched.event_ids[ExternalRef("x")])
    a_frame = full.find_root_frame(sched.event_ids[ExternalRef("a")])
    b_frame = full.find_root_frame(sched.event_ids[ExternalRef("b")])
    assert x_frame is not None and y_id in x_frame.nodes()
    assert a_frame is not None and a_frame.nodes().index(logger) < a_frame.nodes().index(z_id)
    assert b_frame is not None and other in b_frame.nodes()
    assert mix in full.root_nodes()
    order = full.all_nodes()
    assert max(order.index(logger), order.index(other)) < order.index(mix)

    # Restricting to one writer drops the other dependency, so mixed moves into its frame.
    for name, expected in (
        ("x", {y_id}),
        ("a", {logger, z_id, mix}),
        ("b", {other, mix}),
    ):
        plan = sched.entries[f"{name}_only"].plan
        frame = plan.find_root_frame(sched.event_ids[ExternalRef(name)])
        assert frame is not None and expected <= set(frame.nodes())
        assert set(plan.all_nodes()) & {y_id, logger, z_id, other, mix} == expected


def test_indexed_tensor_outputs_follow_their_own_writer() -> None:
    sides = ("left", "right")
    reg = make_registry(
        node_def(
            "Pair",
            *(
                method(
                    "event",
                    f"on_{side}",
                    port(f"tick_{side}", "read", "event_payload", "Unit"),
                    port(side, "write", "tensor", "F64", ndim=1, dims=(2,)),
                    is_static=False,
                )
                for side in sides
            ),
            has_state=True,
        ),
        node_def(
            "Read",
            method(
                "compute", "compute",
                port("x", "read", "scalar", "F64"),
                port("out", "write", "scalar", "F64"),
            ),
        ),
    )
    g = Graph()
    for side in sides:
        g.declare_scalar_external(side, "Unit")
        g.declare_trigger_group(f"{side}_only", [side])
    events = tuple((f"tick_{s}", EventRef(ExternalRef(s), ExternalRef(s))) for s in sides)
    pair = g.add_node(NodeCall("Pair", events=events))
    readers = {}
    for side in sides:
        tensor = TensorSpec(OutputRef(pair, side), (2,))
        index = g.add_node(TensorIndex(tensor, (0,), "F64"))
        reader = g.add_node(NodeCall("Read", inputs=(("x", OutputRef(index, "element")),)))
        readers[side] = reader
        g.add_output_ref(side + "_out", OutputRef(reader, "out"), type_name="F64")

    prepared = prepare_graph(g, reg)
    sched = lower_schedule(prepared)
    reader_ids = {side: _runtime_node(sched, reader) for side, reader in readers.items()}
    for side, reader in readers.items():
        (call,) = prepared.access_table.calls_for_node(reader)
        assert call.upstream_reads == (OutputRef(pair, side),)
        plan = sched.entries[f"{side}_only"].plan
        assert set(plan.all_nodes()).intersection(reader_ids.values()) == {reader_ids[side]}


def test_compute_event_payload_read_does_not_wait_for_firing(tmp_path: Path) -> None:
    m = import_generated_basic_module(tmp_path, "_tapeout_sched_alert")
    with Graph() as g:
        x = m.F64.external("x")
        limit = m.F64.external("limit")
        alert = m.ThresholdAlert(threshold=limit, value=x).alert
        plain = m.Add(a=alert, b=alert)
        logged = m.EventLogger(alert)
        g.add_output("plain", plain)
        g.add_output("logged", logged)
        g.add_trigger_group("x_only", [x])

    sched = lower_schedule(prepare_graph(g, load_registry(REGISTRY_PATH)))
    event = sched.event_ids[alert.ref.trigger]
    producer = sched.graph.events[event]
    reader = _runtime_node(sched, plain.ref.node_id)
    handler = _runtime_node(sched, logged.ref.node_id)
    assert sched.graph.nodes[reader] == [producer]
    full = sched.entries["all"].plan
    assert full.root_nodes().index(producer) < full.root_nodes().index(reader)
    fired = full.find_root_frame(event)
    assert fired is not None and handler in fired.nodes()
    restricted = sched.entries["x_only"].plan
    frame = restricted.find_root_frame(sched.event_ids[ExternalRef("x")])
    assert frame is not None and frame.nodes().index(producer) < frame.nodes().index(reader)
    assert handler in restricted.all_nodes()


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


def test_lower_schedule_gather_copies_and_init_copy_boundaries() -> None:
    """A pinned constant is copied at construction, an external also at runtime."""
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
    # Slot 2: pinned init-only output
    gath_id = g.add_node(
        TensorGather(
            sources=(
                ExternalRef("x"),
                OutputRef(p_id, "out"),
                OutputRef(c_id, "out"),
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

    runtime = sched.entries["all"].plan.all_nodes()
    assert by_slot[2].call_id not in runtime
    assert runtime.index(by_slot[0].call_id) < runtime.index(vec3_nid)
    assert not sched.entries["clk_only"].plan.all_nodes()


def test_literal_is_copied_into_gather_before_its_consumer_is_constructed() -> None:
    reg = _registry_with_constant_f64()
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


def test_repeated_source_shares_dependencies_on_all_runtime_writers() -> None:
    g = Graph()
    g.declare_scalar_external("tick", "Unit")
    g.declare_scalar_external("reset", "F64")
    tick, reset = ExternalRef("tick"), ExternalRef("reset")
    counter = g.add_node(
        NodeCall(
            "Counter",
            events=(("trigger", EventRef(tick, tick)), ("new_value", EventRef(reset, reset))),
            params=0.0,
        )
    )
    value = OutputRef(counter, "value")
    size = 64
    buf = g.add_node(TensorGather((value,) * size, (size,), "F64"))
    g.add_output_ref("values", OutputRef(buf, "value"), type_name="F64", shape=(size,))
    g.declare_trigger_group("tick_only", ["tick"])
    g.declare_trigger_group("reset_only", ["reset"])

    sched = lower_schedule(prepare_graph(g, load_registry(REGISTRY_PATH)))
    validate_plan(sched.propagation, sched.graph)
    copies = {
        binding.copy.dest_index: nid
        for nid, binding in sched.call_bindings.items()
        if isinstance(binding, ScheduledCopy)
    }
    assert set(copies) == set(range(1, size))
    writers = {
        sched.prepared.access_table[binding].method_name: nid
        for nid, binding in sched.call_bindings.items()
        if isinstance(binding, int)
    }
    assert set(writers) == {"on_increment", "on_reset"}
    (join,) = sched.graph.nodes[copies[1]]
    assert set(sched.graph.nodes[join]) == set(writers.values())
    assert all(sched.graph.nodes[nid] == [join] for nid in copies.values())
    for group, method_name in (("tick_only", "on_increment"), ("reset_only", "on_reset")):
        order = sched.entries[group].plan.all_nodes()
        assert set(order) & set(writers.values()) == {writers[method_name]}
        assert order.index(writers[method_name]) < order.index(join)
        assert set(copies.values()) <= set(order[order.index(join) + 1 :])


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


def test_indexed_reads_wait_for_selected_writer_and_copy_through_views() -> None:
    g = Graph()
    for name in ("x", "a", "b"):
        g.declare_scalar_external(name, "F64")
        g.declare_trigger_group(f"{name}_only", [name])

    def sample(name: str) -> OutputRef:
        event = EventRef(ExternalRef(name), ExternalRef("x"))
        logger = g.add_node(NodeCall("EventLogger", events=(("log", event),)))
        return OutputRef(logger, "last")

    first, second = sample("a"), sample("b")
    fixed = g.add_node(
        NodeCall("ConstantF64", nttp_args=(("value", StructuralScalar("f64", 1.0)),))
    )
    buf = g.add_node(TensorGather((first, second, OutputRef(fixed, "output")), (3,), "F64"))
    row = g.add_node(TensorReshape(TensorSpec(OutputRef(buf, "value"), (3,)), (1, 3), "F64"))
    view = g.add_node(
        TensorSlice(
            TensorSpec(OutputRef(row, "value"), (1, 3)), (DimIndex(0), DimRange(1, 3)), (2,), "F64"
        )
    )
    tail = TensorSpec(OutputRef(view, "value"), (2,))
    selected = OutputRef(g.add_node(TensorIndex(tail, (0,), "F64")), "element")
    literal = OutputRef(g.add_node(TensorIndex(tail, (1,), "F64")), "element")
    add = g.add_node(NodeCall("Add", inputs=(("a", selected), ("b", literal))))
    g.add_output_ref("sum", OutputRef(add, "output"), type_name="F64")

    registry = _registry_with_constant_f64()
    prepared = prepare_graph(g, registry)
    sched = lower_schedule(prepared, extra_immovable={first, second})
    runtime = sched.entries["all"].plan
    validate_plan(sched.propagation, sched.graph)
    validate_plan(runtime, restrict_to(sched.graph, set(runtime.all_nodes())))
    copies = {
        binding.copy.dest_index: nid
        for nid, binding in sched.call_bindings.items()
        if isinstance(binding, ScheduledCopy)
    }
    assert sched.init_copies[sched.instance_order.index(fixed) + 1] == (copies[2],)
    assert copies[2] in sched.propagation.all_nodes() and copies[2] not in runtime.all_nodes()
    reader = _runtime_node(sched, add)
    writer = _runtime_node(sched, second.node_id)
    assert copies[1] in sched.graph.nodes[reader] and copies[0] not in sched.graph.nodes[reader]
    for plan in (runtime, sched.entries["b_only"].plan):
        frame = plan.find_root_frame(sched.event_ids[ExternalRef("b")])
        assert frame is not None
        order = frame.nodes()
        assert order.index(writer) < order.index(copies[1]) < order.index(reader)
    for name in ("x_only", "a_only"):
        assert {writer, copies[1], reader}.isdisjoint(sched.entries[name].plan.all_nodes())
    assert copies[0] in sched.entries["a_only"].plan.all_nodes()

    board = lower_board(g, registry)
    assert board.instances[add].reads == {"a": Ref(BufferRef(buf), 1), "b": Ref(BufferRef(buf), 2)}


def test_sliced_gather_waits_only_for_selected_copies_through_views() -> None:
    reg = make_registry(node_def("Read", method(
        "compute", "read",
        port("x", "read", "tensor", "F64", ndim=2, dims=(None, None)),
        port("out", "write", "scalar", "F64"),
    )))
    g = Graph()
    x, y, z = (ExternalRef(g.declare_scalar_external(n, "F64").name) for n in "xyz")
    g.declare_trigger_group("z_only", ["z"])
    buf = g.add_node(TensorGather((x, y, z, x, z, y), (6,), "F64"))
    vec = TensorSpec(OutputRef(buf, "value"), (6,))
    matrix = g.add_node(TensorReshape(vec, (2, 3), "F64"))
    trans = g.add_node(
        TensorTranspose(TensorSpec(OutputRef(matrix, "value"), (2, 3)), (1, 0), (3, 2), "F64")
    )
    whole = TensorSpec(OutputRef(trans, "value"), (3, 2))
    column = g.add_node(TensorSlice(whole, (DimRange(0, 3), DimIndex(1)), (3,), "F64"))
    row = g.add_node(TensorReshape(TensorSpec(OutputRef(column, "value"), (3,)), (1, 3), "F64"))
    part = TensorSpec(OutputRef(row, "value"), (1, 3))

    def reader(name: str, tensor: TensorSpec) -> int:
        nid = g.add_node(NodeCall("Read", tensor_inputs=(("x", tensor),)))
        g.add_output_ref(name, OutputRef(nid, "out"), type_name="F64")
        return nid

    sliced, full = reader("sliced", part), reader("full", whole)
    sched = lower_schedule(prepare_graph(g, reg))
    (call,) = sched.prepared.access_table.calls_for_node(sliced)
    assert call.upstream_reads == (y, x)
    copies = {
        b.copy.dest_index: nid
        for nid, b in sched.call_bindings.items() if isinstance(b, ScheduledCopy)
    }
    subset, all_slots = _runtime_node(sched, sliced), _runtime_node(sched, full)
    assert set(copies.values()).intersection(sched.graph.nodes[subset]) == {
        copies[1], copies[3], copies[5]
    }
    assert set(copies.values()) <= set(sched.graph.nodes[all_slots])
    z_only = sched.entries["z_only"].plan.all_nodes()
    assert subset not in z_only and all_slots in z_only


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

    registry = _registry_with_constant_f64(make_registry().spec)
    sched = lower_schedule(prepare_graph(g, registry))
    inner_id, outer_id = sched.init_copies[1]
    inner_copy = sched.call_bindings[inner_id]
    outer_copy = sched.call_bindings[outer_id]
    assert isinstance(inner_copy, ScheduledCopy) and inner_copy.copy.dest_index == 1
    assert isinstance(outer_copy, ScheduledCopy) and outer_copy.copy.dest_buffer_id == outer
    assert inner_id in sched.graph.nodes[outer_id]

    board = lower_board(g, registry)
    assert board.calls[outer_id] == Copy(Ref(BufferRef(buf), 1), Ref(BufferRef(outer), 0))


@pytest.mark.parametrize("depth", [0, 32])
def test_many_readers_select_distinct_slots_of_one_shared_view(depth: int) -> None:
    g = Graph()
    n = 32
    sources = tuple(ExternalRef(g.declare_scalar_external(f"x{i}", "F64").name) for i in range(n))
    buf = g.add_node(TensorGather(sources, (n,), "F64"))
    view = TensorSpec(OutputRef(buf, "value"), (n,))
    for _ in range(depth):
        reshape = g.add_node(TensorReshape(view, (1, n), "F64"))
        view = TensorSpec(OutputRef(reshape, "value"), (1, n))
    readers = []
    for i in range(n):
        index = g.add_node(TensorIndex(view, (0, i) if depth else (i,), "F64"))
        item = OutputRef(index, "element")
        reader = g.add_node(NodeCall("Add", inputs=(("a", item), ("b", item))))
        g.add_output_ref(f"sum{i}", OutputRef(reader, "output"), type_name="F64")
        readers.append(reader)

    registry = load_registry(REGISTRY_PATH)
    prepared = prepare_graph(g, registry)
    board = lower_board(g, registry)
    for i, reader in enumerate(readers):
        (call,) = prepared.access_table.calls_for_node(reader)
        assert call.upstream_reads == (sources[i],)
        slot = Ref(BufferRef(buf), i)
        assert board.instances[reader].reads == {"a": slot, "b": slot}


def test_construction_drains_views_before_choosing_next_ready_instance() -> None:
    # Reader 0 selects constant 1, but construction must also wait for the other slot (2).
    # As soon as both are ready it wins the tie with independent instance 3.
    item = OutputRef(4, "element")
    first, second = OutputRef(1, "output"), OutputRef(2, "output")

    def constant(value: float) -> NodeCall:
        return NodeCall("Constant", params=DecodedParamStruct((("value", value),)))

    snap = GraphSnapshot(
        externals=(),
        nodes={
            0: NodeCall("Add", inputs=(("a", item), ("b", item))),
            1: constant(1.0),
            2: constant(2.0),
            3: constant(3.0),
            4: TensorIndex(TensorSpec(OutputRef(5, "value"), (1, 3)), (0, 2), "F64"),
            5: TensorReshape(TensorSpec(OutputRef(6, "value"), (3,)), (1, 3), "F64"),
            6: TensorGather((first, second, first), (3,), "F64"),
        },
        tags={nid: frozenset() for nid in range(7)},
        unique_names={},
        outputs=(
            OutputDecl("sum", OutputRef(0, "output"), "F64"),
            OutputDecl("independent", OutputRef(3, "output"), "F64"),
        ),
        trigger_groups=(),
    )
    board = lower_board(snap, load_registry(REGISTRY_PATH))
    assert tuple(board.instances) == (1, 2, 0, 3)
    assert board.instances[0].reads["a"] == Ref(BufferRef(6), 2)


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
