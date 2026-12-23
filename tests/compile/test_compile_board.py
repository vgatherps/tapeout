"""Generate graphs in Python, build them with CMake and exercise the C++ server over stdio."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from tapeout.compile import compile_board, export_params_json, lower_board
from tapeout.emit import BufferRef, Copy, Ref, emit_board
from tapeout.ir.graph import Graph
from tapeout.ir.nodes import (
    DimRange,
    ExternalDecl,
    FieldAccess,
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
from tapeout.prep import DecodedParamStruct, GraphSnapshot, load_graph_json
from tapeout.registry import RegistrySpec, StructuralScalar, load_registry_schema
from tapeout.types import Tensor
from tests.emit import REGISTRY_PATH
from tests.emit.server import Server, build_server
from tests.prep.builders import import_generated_basic_module, make_registry, method, node_def, port


def _registry_with_constant_f64() -> RegistrySpec:
    base_registry = load_registry_schema(REGISTRY_PATH)
    const_node = load_registry_schema(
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
    ).nodes[0]
    return base_registry.model_copy(update={"nodes": (*base_registry.nodes, const_node)})


def check_transcript(
    run: Server,
    *steps: tuple[dict[str, Any], dict[str, Any]],
    params: str | None = None,
) -> None:
    replies = run([cmd for cmd, _ in steps], params)
    for (cmd, expected), reply in zip(steps, replies, strict=True):
        if expected == {"status": "error"}:
            assert reply["status"] == "error" and reply["message"], (cmd, reply)
        else:
            assert reply == {"status": "ok", **expected}, cmd


def test_mapped_factories_on_the_server(tmp_path: Path) -> None:
    m = import_generated_basic_module(tmp_path, "_tapeout_mapped_basic")
    with Graph() as g:
        x = m.F64.external_tensor("x", (2,))
        offset = m.F64.external("offset")
        tick = m.Unit.external("tick")
        counts = m.Counter.map(trigger=tick, new_value=x, initial=0)
        total = m.Add.map(a=x, b=counts)
        pair = m.Interleaved.map(m.Add.map(a=total, b=offset))
        g.add_output("negated", pair.negated)
        g.add_output("doubled", pair.doubled)
        matrix = m.F64.external_tensor("matrix", (2, 2))
        shifted = m.Add.map(a=offset, b=matrix)
        assert shifted.shape == (2, 2)
        g.add_output("shifted", shifted)

    board = compile_board(g, load_registry_schema(REGISTRY_PATH))
    check_transcript(
        build_server(tmp_path, board),
        ({"cmd": "set_external", "name": "x", "value": [2, 5]}, {}),
        ({"cmd": "set_external", "name": "offset", "value": 3}, {}),
        ({"cmd": "set_external", "name": "matrix", "value": [1, 2, 4, 8]}, {}),
        ({"cmd": "call"}, {}),
        ({"cmd": "get_output", "name": "shifted"}, {"data": [4, 5, 7, 11]}),
        ({"cmd": "get_output", "name": "negated"}, {"data": [-7, -13]}),
        ({"cmd": "set_external", "name": "tick", "value": None}, {}),
        ({"cmd": "call"}, {}),
        ({"cmd": "get_output", "name": "doubled"}, {"data": [16, 28]}),
        params=export_params_json(g),
    )


def test_end_to_end_generated_dsl_to_compiled_board_live_and_wire(tmp_path: Path) -> None:
    """Named groups, event flags and retained payloads with both forms of runtime parameters."""
    m = import_generated_basic_module(tmp_path, "_tapeout_e2e_basic")
    registry = load_registry_schema(REGISTRY_PATH)

    with Graph() as g:
        px = m.F64.external("px")
        tick = m.Unit.external("tick")
        reset = m.F64.external("reset")

        # Eliminated nodes: non-param Add and param-owning Constant with unique_name!
        _dead_add = m.Add(a=px, b=px).unique_name("dead_add")
        _dead_const = m.Constant(m.ConstantInit(value=999.0)).unique_name("dead_limit")

        limit = m.Constant(m.ConstantInit(value=10.0)).unique_name("limit")
        cnt = m.Counter(trigger=tick, new_value=reset, initial=8.0).unique_name("counter")
        total = m.Add(a=cnt, b=px).unique_name("total")
        alert = m.ThresholdAlert(threshold=limit, value=total)
        logged = m.EventLogger(alert.alert)

        g.add_output("count", cnt)
        g.add_output("total", total)
        g.add_output("logged", logged)
        g.add_output("alert_val", alert.alert)
        g.add_trigger_group("ticks_only", [tick])
        g.add_trigger_group("px_only", [px])

    wire_snap = load_graph_json(g.to_json())
    live_spec = lower_board(g, registry)
    wire_spec = lower_board(wire_snap, registry)
    assert live_spec == wire_spec
    assert live_spec.unique_names == {
        "dead_limit": _dead_const.ref.node_id,
        "limit": limit.ref.node_id,
        "counter": cnt.ref.node_id,
    }
    assert live_spec.dead_params == frozenset({_dead_const.ref.node_id})

    bundle = compile_board(g, registry, name="signal_board", chunks_per_tu=2)
    params_json = export_params_json(g)

    # Also test overriding via unique_name (including eliminated "dead_limit")!
    named_params = json.dumps(
        [
            {"unique_name": "limit", "value": {"value": 10.0}},
            {"unique_name": "counter", "value": 8.0},
            {"unique_name": "dead_limit", "value": {"value": 12345.0}},
        ]
    )

    run = build_server(tmp_path, bundle)
    count = {"cmd": "get_output", "name": "count"}
    total_out = {"cmd": "get_output", "name": "total"}
    alert_out = {"cmd": "get_event", "name": "alert_val"}
    logged_out = {"cmd": "get_output", "name": "logged"}
    fired = {"data": 11, "fired": True}
    cleared = {"data": 11, "fired": False}
    for params in (params_json, named_params):
        check_transcript(
            run,
            (count, {"data": 8}),
            (total_out, {"data": None}),
            (alert_out, {"data": None, "fired": False}),
            ({"cmd": "set_external", "name": "tick", "value": None}, {}),
            ({"cmd": "call_group", "name": "ticks_only"}, {}),
            (count, {"data": 9}),
            (alert_out, {"data": None, "fired": False}),
            ({"cmd": "set_external", "name": "px", "value": 2.0}, {}),
            ({"cmd": "call_group_main_only", "name": "px_only"}, {}),
            (total_out, {"data": 11}),
            ({"cmd": "get_event", "name": "total"}, {"status": "error"}),
            ({"cmd": "get_output", "name": "alert_val"}, {"status": "error"}),
            (alert_out, fired),
            (logged_out, {"data": 11}),
            # A rejected write must not clean up the previous call.
            ({"cmd": "set_external", "name": "px", "value": "bad"}, {"status": "error"}),
            (alert_out, fired),
            ({"cmd": "call_cleanup"}, {}),
            (alert_out, cleared),
            ({"cmd": "set_external", "name": "reset", "value": 1.0}, {}),
            ({"cmd": "call_main_only"}, {}),
            (count, {"data": 1}),
            (total_out, {"data": 3}),
            (alert_out, cleared),
            (logged_out, {"data": 11}),
            params=params,
        )


def test_overlapping_groups_propagate_repeated_and_nested_copies(tmp_path: Path) -> None:
    m = import_generated_basic_module(tmp_path)
    registry = load_registry_schema(REGISTRY_PATH)
    with Graph() as g:
        x = m.F64.external("x")
        a = m.Unit.external("a")
        b = m.Unit.external("b")
        g.add_trigger_group("xa", [x, a])
        g.add_trigger_group("xb", [x, b])

        # Index the actual buffers, not the lazy bags that index straight back to x.
        inner: Tensor[Any, tuple[int]] = Tensor(m.F64, g, spec=Tensor.from_1d([x, x]).spec)
        nested: Tensor[Any, tuple[int]] = Tensor(
            m.F64, g, spec=Tensor.from_1d([inner[1], inner[0], inner[1]]).spec
        )
        last_a = m.EventLogger(nested[0].trigger_like(a))
        last_b = m.EventLogger(nested[1].trigger_like(b))
        samples = Tensor.from_1d([last_a, nested[2], last_b])
        g.add_output("inner", inner)
        g.add_output("nested", nested)
        g.add_output("samples", samples.trigger_like(x))

    run = build_server(tmp_path, compile_board(g, registry))
    inner_out = {"cmd": "get_output", "name": "inner"}
    nested_out = {"cmd": "get_output", "name": "nested"}
    samples_out = {"cmd": "get_event", "name": "samples"}
    check_transcript(
        run,
        ({"cmd": "set_external", "name": "x", "value": 3}, {}),
        ({"cmd": "set_external", "name": "a", "value": None}, {}),
        ({"cmd": "set_external", "name": "b", "value": None}, {}),
        ({"cmd": "call_group_main_only", "name": "xa"}, {}),
        (inner_out, {"data": [3, 3]}),
        (nested_out, {"data": [3, 3, 3]}),
        (samples_out, {"data": [3, 3, 0], "fired": True}),
        # b is still pending. Its handler must read the new copy, not the one from xa.
        ({"cmd": "set_external", "name": "x", "value": 8}, {}),
        ({"cmd": "call_group_main_only", "name": "xb"}, {}),
        (inner_out, {"data": [8, 8]}),
        (nested_out, {"data": [8, 8, 8]}),
        (samples_out, {"data": [3, 8, 8], "fired": True}),
    )


def test_external_plain_and_sampled_exports(tmp_path: Path) -> None:
    """The same buffer can be exported with its own trigger, no trigger, or another one."""
    m = import_generated_basic_module(tmp_path)
    registry = load_registry_schema(REGISTRY_PATH)
    with Graph() as g:
        matrix = m.F64.external_tensor("matrix", (2, 3))
        a = m.Unit.external("a")
        b = m.Unit.external("b")
        x = m.F64.external("x")
        plain = matrix.T.T
        transposed: Tensor[Any, tuple[int, int]] = Tensor(m.F64, g, spec=matrix.T.spec)
        flattened = Tensor(m.F64, g, spec=matrix.reshape(6).spec)
        rotated = flattened.reshape(3, 2)
        before = g.node_count
        recovered = transposed.T
        assert recovered.ref == flattened.reshape(2, 3).ref == plain.ref == ExternalRef("matrix")
        assert rotated.reshape(2, 3).ref == plain.ref
        assert g.node_count == before
        sampled = recovered.trigger_like(a).trigger_like(b)
        g.add_output("original", matrix)
        assert g.output_name_for(plain) is None
        assert g.output_name_for(sampled) is None
        g.add_output("plain", plain)
        g.add_output("sampled", sampled)
        g.add_output("last", m.EventLogger(x.trigger_like(a).trigger_like(b)))
        assert g.output_name_for(matrix) == "original"
        assert g.output_name_for(plain) == "plain"
        assert g.output_name_for(sampled) == "sampled"

    bundle = compile_board(g, registry)
    assert bundle == compile_board(load_graph_json(g.to_json()), registry)
    run = build_server(tmp_path, bundle)
    data = [1, 2, 3, 4, 5, 6]
    original = {"cmd": "get_event", "name": "original"}
    sampled_out = {"cmd": "get_event", "name": "sampled"}
    last = {"cmd": "get_output", "name": "last"}
    fired = {"data": data, "fired": True}
    idle = {"data": data, "fired": False}
    check_transcript(
        run,
        ({"cmd": "set_external", "name": "matrix", "value": data}, {}),
        ({"cmd": "call_main_only"}, {}),
        (original, fired),
        ({"cmd": "get_output", "name": "plain"}, {"data": data}),
        ({"cmd": "get_event", "name": "plain"}, {"status": "error"}),
        (sampled_out, idle),
        ({"cmd": "set_external", "name": "x", "value": 7}, {}),
        ({"cmd": "set_external", "name": "a", "value": None}, {}),
        ({"cmd": "call_main_only"}, {}),
        (original, idle),
        (sampled_out, idle),
        (last, {"data": 0}),
        ({"cmd": "set_external", "name": "x", "value": 9}, {}),
        ({"cmd": "call"}, {}),
        (last, {"data": 0}),
        ({"cmd": "set_external", "name": "b", "value": None}, {}),
        ({"cmd": "call_main_only"}, {}),
        (original, idle),
        (sampled_out, fired),
        (last, {"data": 9}),
        ({"cmd": "call_cleanup"}, {}),
        (sampled_out, idle),
    )


def test_end_to_end_field_access_tensor_index_and_gather_buffer(tmp_path: Path) -> None:
    """FieldAccess chains, tensor externals, TensorIndex, and in-place + copy TensorGather."""
    registry = _registry_with_constant_f64()

    g = Graph()
    g.declare_tensor_external("books", "BBO", (2,))
    g.declare_scalar_external("bias", "F64")

    # books[1].bid.price via TensorIndex -> FieldAccess -> FieldAccess
    book1 = g.add_node(
        TensorIndex(
            source=TensorSpec(ExternalRef("books"), (2,)), indices=(1,), element_type="BBO"
        )
    )
    bid1 = g.add_node(
        FieldAccess(source=OutputRef(book1, "element"), field_name="bid", field_type="Level")
    )
    bid_px = g.add_node(
        FieldAccess(source=OutputRef(bid1, "field"), field_name="price", field_type="F64")
    )
    summed = g.add_node(
        NodeCall(
            definition="Add",
            inputs=(("a", OutputRef(bid_px, "field")), ("b", ExternalRef("bias"))),
        )
    )
    fixed_id = g.add_node(
        NodeCall(
            definition="ConstantF64",
            nttp_args=(("value", StructuralScalar("f64", 2.5)),),
        )
    )
    g.register_unique_name(fixed_id, "literal")
    fixed_ref = OutputRef(fixed_id, "output")
    g.add_output_ref("fixed", fixed_ref, type_name="F64")
    gathered = g.add_node(
        TensorGather(
            sources=(
                OutputRef(summed, "output"), ExternalRef("bias"), OutputRef(bid_px, "field"),
                fixed_ref, OutputRef(summed, "output"),
            ),
            shape=(5,),
            element_type="F64",
        )
    )
    g.add_output_ref("vec", OutputRef(gathered, "value"), type_name="F64", shape=(5,))
    g.add_output_ref("bid_px", OutputRef(bid_px, "field"), type_name="F64")
    g.add_output_ref("snapshot", ExternalRef("books"), type_name="BBO", shape=(2,))

    spec = lower_board(g, registry)
    assert OutputRef(summed, "output") in spec.in_place
    assert fixed_ref not in spec.in_place
    assert not spec.unique_names
    assert spec == lower_board(load_graph_json(g.to_json()), registry)

    bundle = compile_board(g, registry, name="gather_board")
    run = build_server(tmp_path, bundle, main=Path(__file__).with_name("book_server.cpp"))
    book = {"bid": {"price": 100.25, "size": 5}, "ask": {"price": "inf", "size": 7}}
    books = [None, book]
    snapshot = {"cmd": "get_output", "name": "snapshot"}
    vec = {"cmd": "get_output", "name": "vec"}
    check_transcript(
        run,
        ({"cmd": "get_output", "name": "fixed"}, {"data": 2.5}),
        (vec, {"data": [None, None, None, 2.5, None]}),
        ({"cmd": "set_external", "name": "books", "value": books}, {}),
        ({"cmd": "set_external", "name": "bias", "value": 0.75}, {}),
        ({"cmd": "call"}, {}),
        (vec, {"data": [101, 0.75, 100.25, 2.5, 101]}),
        ({"cmd": "get_output", "name": "bid_px"}, {"data": 100.25}),
        (snapshot, {"data": books}),
        ({"cmd": "set_external", "name": "bias", "value": 1.75}, {}),
        ({"cmd": "call"}, {}),
        (vec, {"data": [102, 1.75, 100.25, 2.5, 102]}),
        ({"cmd": "get_event", "name": "snapshot"}, {"status": "error"}),
        ({"cmd": "set_external", "name": "books", "value": [book]}, {"status": "error"}),
        ({"cmd": "set_external", "name": "books", "value": [book, {}]}, {"status": "error"}),
        (snapshot, {"data": books}),  # No partial write if the second BBO fails to decode.
    )


def test_public_board_paths_reject_invalid_physical_bindings() -> None:
    read = port("x", "read", "scalar", "F64")
    write = port("out", "write", "scalar", "F64")
    registry = make_registry(
        node_def("Compute", method("compute", "compute", read, write)),
        node_def("Seed", method("init", "init", read)),
    )
    g = Graph()
    g.declare_scalar_external("x", "F64")
    producer = g.add_node(NodeCall("Compute", inputs=(("x", ExternalRef("x")),)))
    computed = OutputRef(producer, "out")
    g.add_output_ref("value", computed, type_name="F64")
    seed = g.add_node(NodeCall("Seed", inputs=(("x", computed),)))

    # The types match, but compute has not run when Seed initializes.
    with pytest.raises(ValueError, match="without an initializing writer"):
        lower_board(g, registry, extra_roots=(seed,))
    with pytest.raises(ValueError, match="without an initializing writer"):
        compile_board(load_graph_json(g.to_json()), registry.spec, extra_roots=(seed,))

    # Without the extra root the consumer is dead. An independently supplied spec
    # must still be checked if a caller tries to index the scalar output.
    spec = lower_board(g, registry)
    with pytest.raises(ValueError, match="invalid element index"):
        emit_board(registry.spec, replace(spec, outputs={"value": Ref(computed, 0)}))


def test_native_indexed_views_keep_physical_slots_and_projected_fields(tmp_path: Path) -> None:
    books, other = ExternalRef("books"), ExternalRef("other")
    pulse = OutputRef(1, "pulse")
    selected = OutputRef(2, "element")
    last, unrelated = OutputRef(7, "last"), OutputRef(8, "last")
    flattened = TensorSpec(OutputRef(3, "value"), (4,))
    snap = GraphSnapshot(
        externals=(ExternalDecl("books", "BBO", (2, 3)), ExternalDecl("other", "F64")),
        nodes={
            # inner.T[1:, :].reshape(4) selects physical slots [2, 4, 3, 5].
            0: TensorGather((selected, OutputRef(13, "element")), (2,), "F64"),
            1: NodeCall("Pulse", inputs=(("input", selected),)),
            2: TensorIndex(flattened, (1,), "F64"),
            3: TensorReshape(TensorSpec(OutputRef(4, "value"), (2, 2)), (4,), "F64"),
            4: TensorSlice(
                TensorSpec(OutputRef(5, "value"), (3, 2)),
                (DimRange(1, 3), DimRange(0, 2)), (2, 2), "F64",
            ),
            5: TensorTranspose(TensorSpec(OutputRef(6, "value"), (2, 3)), (1, 0), (3, 2), "F64"),
            6: TensorGather(
                (unrelated, unrelated, unrelated, last, last, unrelated), (2, 3), "F64"
            ),
            7: NodeCall("EventLogger", events=(("log", EventRef(books, OutputRef(9, "field"))),)),
            8: NodeCall("EventLogger", events=(("log", EventRef(other, other)),)),
            9: FieldAccess(OutputRef(10, "field"), "price", "F64"),
            10: FieldAccess(OutputRef(11, "element"), "bid", "Level"),
            11: TensorIndex(TensorSpec(OutputRef(12, "value"), (3, 2)), (2, 0), "BBO"),
            12: TensorTranspose(TensorSpec(books, (2, 3)), (1, 0), (3, 2), "BBO"),
            13: TensorIndex(flattened, (2,), "F64"),
        },
        tags={nid: frozenset() for nid in range(14)},
        unique_names={},
        outputs=(
            OutputDecl("pair", OutputRef(0, "value"), "F64", (2,)),
            OutputDecl("selected", selected, "F64"),
            OutputDecl("positive", EventRef(pulse, pulse), "Unit"),
        ),
        trigger_groups=(("other_only", ("other",)),),
    )
    registry = load_registry_schema(REGISTRY_PATH)
    spec = lower_board(snap, registry)
    assert spec.outputs["selected"] == Ref(BufferRef(6), 4)
    assert spec.instances[7].reads["log"] == Ref(books, 4, ("bid", "price"))
    assert Copy(Ref(BufferRef(6), 4), Ref(BufferRef(0), 0)) in spec.calls.values()
    assert Copy(Ref(BufferRef(6), 3), Ref(BufferRef(0), 1)) in spec.calls.values()

    bundle = compile_board(snap, registry)
    run = build_server(tmp_path, bundle, main=Path(__file__).with_name("book_server.cpp"))
    book = {"bid": {"price": 41.25, "size": 5}, "ask": {"price": 42, "size": 7}}
    data = [None, None, None, None, book, None]
    pair = {"cmd": "get_output", "name": "pair"}
    positive = {"cmd": "get_event", "name": "positive"}
    check_transcript(
        run,
        ({"cmd": "set_external", "name": "books", "value": data}, {}),
        ({"cmd": "call_main_only"}, {}),
        ({"cmd": "get_output", "name": "selected"}, {"data": 41.25}),
        (pair, {"data": [41.25, 41.25]}),
        (positive, {"data": None, "fired": True}),
        ({"cmd": "set_external", "name": "other", "value": 99}, {}),
        ({"cmd": "call_group_main_only", "name": "other_only"}, {}),
        (positive, {"data": None, "fired": False}),
        (pair, {"data": [41.25, 41.25]}),
    )


def test_end_to_end_out_of_order_wire_snapshot_and_shared_dso(tmp_path: Path) -> None:
    """Out-of-order wire GraphSnapshot compiles to a shared library and loads via dlopen."""
    registry = load_registry_schema(REGISTRY_PATH)

    x, clk, other = ExternalRef("x"), ExternalRef("clk"), ExternalRef("other")
    pulse = OutputRef(7, "pulse")
    last = OutputRef(11, "last")
    clocked = OutputRef(13, "pulse")
    snap = GraphSnapshot(
        externals=(
            ExternalDecl("x", "F64"), ExternalDecl("clk", "Unit"), ExternalDecl("other", "F64")
        ),
        nodes={
            0: NodeCall(
                definition="Add",
                inputs=(("a", OutputRef(1, "output")), ("b", ExternalRef("x"))),
            ),
            1: NodeCall(
                definition="Constant",
                params=DecodedParamStruct((("value", 5.5),)),
            ),
            # The outer gather has the lower ID, but must read the inner copy after it runs.
            2: TensorGather((OutputRef(3, "element"),), (1,), "F64"),
            3: TensorIndex(TensorSpec(OutputRef(4, "value"), (2,)), (0,), "F64"),
            4: TensorGather((x, x), (2,), "F64"),
            5: TensorGather((x, other), (2,), "F64"),
            6: TensorIndex(TensorSpec(OutputRef(5, "value"), (2,)), (0,), "F64"),
            7: NodeCall("Pulse", inputs=(("input", OutputRef(6, "element")),)),
            # last lives in slot 0. The outer gather reads the copy in slot 1.
            8: TensorGather((OutputRef(9, "element"),), (1,), "F64"),
            9: TensorIndex(TensorSpec(OutputRef(10, "value"), (2,)), (1,), "F64"),
            10: TensorGather((last, last), (2,), "F64"),
            11: NodeCall("EventLogger", events=(("log", EventRef(clk, x)),)),
            12: TensorIndex(TensorSpec(OutputRef(8, "value"), (1,)), (0,), "F64"),
            13: NodeCall("Pulse", inputs=(("input", OutputRef(12, "element")),)),
        },
        tags={nid: frozenset() for nid in range(14)},
        unique_names={1: ("offset",)},
        outputs=(
            OutputDecl("y", OutputRef(0, "output"), "F64"),
            OutputDecl("nested", OutputRef(2, "value"), "F64", (1,)),
            OutputDecl("positive", EventRef(pulse, pulse), "Unit"),
            OutputDecl("copied", OutputRef(8, "value"), "F64", (1,)),
            OutputDecl("clocked", EventRef(clocked, clocked), "Unit"),
        ),
        trigger_groups=(("other_only", ("other",)),),
    )

    bundle = compile_board(snap, registry, name="dso_board", shared=True)
    params_json = export_params_json(snap)

    run = build_server(tmp_path, bundle)
    positive = {"cmd": "get_event", "name": "positive"}
    clocked_out = {"cmd": "get_event", "name": "clocked"}
    copied = {"cmd": "get_output", "name": "copied"}
    check_transcript(
        run,
        ({"cmd": "set_external", "name": "x", "value": 4.5}, {}),
        ({"cmd": "call_main_only"}, {}),
        ({"cmd": "get_output", "name": "y"}, {"data": 10}),
        ({"cmd": "get_output", "name": "nested"}, {"data": [4.5]}),
        (positive, {"data": None, "fired": True}),
        (clocked_out, {"data": None, "fired": False}),
        (copied, {"data": [0]}),
        ({"cmd": "set_external", "name": "other", "value": 7.0}, {}),
        ({"cmd": "call_group_main_only", "name": "other_only"}, {}),
        (positive, {"data": None, "fired": False}),
        ({"cmd": "set_external", "name": "clk", "value": None}, {}),
        ({"cmd": "call_main_only"}, {}),
        (clocked_out, {"data": None, "fired": True}),
        (copied, {"data": [4.5]}),
        ({"cmd": "call_cleanup"}, {}),
        ({"cmd": "set_external", "name": "x", "value": -2.0}, {}),
        ({"cmd": "call_main_only"}, {}),
        (clocked_out, {"data": None, "fired": False}),
        (copied, {"data": [4.5]}),
        ({"cmd": "call_cleanup"}, {}),
        ({"cmd": "set_external", "name": "clk", "value": None}, {}),
        ({"cmd": "call_main_only"}, {}),
        (clocked_out, {"data": None, "fired": False}),
        (copied, {"data": [-2]}),
        params=params_json,
    )
