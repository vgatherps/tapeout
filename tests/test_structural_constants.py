from __future__ import annotations

import json
import math
import sys
from collections.abc import Iterator
from typing import Any

import pytest

from tapeout import EventRef, Graph, NodeCall, OutputRef
from tapeout.codegen.generate import main as codegen_cli
from tapeout.compile import export_params, immovable_for_emit
from tapeout.gather import GatherCopy, plan_graph_gathers
from tapeout.ir import TensorGather, TensorIndex, TensorSpec
from tapeout.prep import (
    GraphLoadError,
    GraphValidationError,
    ValueTypeInfo,
    load_graph_dict,
    load_graph_json,
    load_registry,
    prepare_graph,
    snapshot_from_graph,
)
from tapeout.registry import StructuralScalar
from tests.test_magic_spec import (
    _import_module_from_path,
    _render_typed_ops,
    _rich_registry_dict,
    _write_spec_files,
)


@pytest.fixture(scope="module")
def ops(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Any]:
    root = tmp_path_factory.mktemp("literal_ops")
    registry = root / "registry.json"
    registry.write_text(json.dumps(_rich_registry_dict()), encoding="utf-8")
    magic = _write_spec_files(root, "literal", "_literal_ops")
    bundle = root / "_literal_bundle.py"
    assert codegen_cli([str(registry), *magic, "-o", str(bundle)]) == 0
    impl = root / "_literal_ops.py"
    impl.write_text(_render_typed_ops(bundle.stem), encoding="utf-8")
    with pytest.MonkeyPatch.context() as patch:
        module = _import_module_from_path(bundle.stem, bundle)
        patch.setitem(sys.modules, bundle.stem, module)
        patch.setitem(sys.modules, impl.stem, _import_module_from_path(impl.stem, impl))
        yield module


def test_implicit_literal_is_not_a_runtime_assignment(ops: Any) -> None:
    g = Graph()
    x = g.add_external("x", ops.F64)
    total = x + 2
    assert total.ref == (x + 2.0).ref
    g.add_output("total", total)
    runtime = ops.Constant(ops.ConstantInit(value=2.0), graph=g)
    assert runtime.ref != ops.ConstantF64(2, graph=g).ref
    assert export_params(g) == [{"node_id": runtime.ref.node_id, "value": {"value": 2.0}}]

    wire = g.to_dict()["nodes"]
    assert wire[0]["kind"] == "NodeCall"
    assert wire[0]["definition"] == "ConstantF64"
    assert wire[0]["nttp_args"] == {"value": {"kind": "f64", "value": 2.0}}
    assert "params" not in wire[0]
    assert [node["params"] for node in wire if "params" in node] == [{"value": 2.0}]
    snapshot = load_graph_json(g.to_json())
    for nodes in (g.nodes, snapshot.nodes):
        literal, add, explicit = nodes.values()
        assert literal == NodeCall(
            "ConstantF64", nttp_args=(("value", StructuralScalar("f64", 2.0)),)
        )
        assert isinstance(add, NodeCall) and OutputRef(0, "output") in dict(add.inputs).values()
        assert isinstance(explicit, NodeCall) and explicit.params is not None
    registry = load_registry(_rich_registry_dict())
    prepared = prepare_graph(snapshot, registry)
    assert prepared == prepare_graph(g, registry)
    assert set(prepared.validated.snapshot.nodes) == {0, 1}
    assert not prepared.event_producers
    (compute,) = [c for c in prepared.access_table.runtime_calls() if c.graph_node_id == 1]
    assert OutputRef(0, "output") in compute.upstream_reads


@pytest.mark.parametrize("sign", [-1, 1])
def test_lossy_integers_rejected_and_exact_integers_accepted(ops: Any, sign: int) -> None:
    graph = Graph()
    lower = 2**54
    upper = lower + 2**31
    midpoint = lower + 2**30
    f32_max_int = ((1 << 24) - 1) << 104
    for bad in (
        sign * (2**24 + 1),
        sign * (midpoint - 1),
        sign * midpoint,
        sign * (midpoint + 1),
        sign * (f32_max_int + 2**102),
    ):
        with pytest.raises(ValueError, match=rf"{bad}.*f32"):
            ops.ConstantF32(bad, graph=graph)
    for bad in (
        sign * (2**53 + 1),
        sign * (midpoint - 1),
        sign * (midpoint + 1),
    ):
        with pytest.raises(ValueError, match=rf"{bad}.*f64"):
            ops.ConstantF64(bad, graph=graph)
    assert graph.node_count == 0

    exact_f32 = ops.ConstantF32(sign * (2**24 + 2), graph=graph)
    exact_upper = ops.ConstantF32(sign * upper, graph=graph)
    exact_f64 = ops.ConstantF64(sign * (2**53 + 2), graph=graph)
    assert exact_f32.ref != exact_upper.ref
    assert exact_f64.ref.node_id == 2
    assert graph.nodes[0] == NodeCall(
        "ConstantF32", nttp_args=(("value", StructuralScalar("f32", float(sign * (2**24 + 2)))),)
    )
    assert graph.nodes[1] == NodeCall(
        "ConstantF32", nttp_args=(("value", StructuralScalar("f32", float(sign * upper))),)
    )
    assert graph.nodes[2] == NodeCall(
        "ConstantF64", nttp_args=(("value", StructuralScalar("f64", float(sign * (2**53 + 2)))),)
    )

    wire = graph.to_dict()
    wire_bad_f32 = {
        **wire,
        "nodes": [
            {
                **wire["nodes"][0],
                "nttp_args": {"value": {"kind": "f32", "value": sign * (midpoint + 1)}},
            }
        ]
        + wire["nodes"][1:],
    }
    with pytest.raises(GraphLoadError, match=rf"{sign * (midpoint + 1)}.*f32"):
        load_graph_dict(wire_bad_f32)
    wire_bad_f64 = {
        **wire,
        "nodes": wire["nodes"][:2]
        + [
            {
                **wire["nodes"][2],
                "nttp_args": {"value": {"kind": "f64", "value": sign * (2**53 + 1)}},
            }
        ],
    }
    with pytest.raises(GraphLoadError, match=rf"{sign * (2**53 + 1)}.*f64"):
        load_graph_dict(wire_bad_f64)


def test_target_precision_signed_zero_and_metadata_survive_pruning(ops: Any) -> None:
    g = Graph()
    ops.ConstantF64(10, graph=g)
    delta = 2.0**-25
    rounded = ops.ConstantF32(1 + delta, graph=g).tag("rounded").unique_name("one")
    assert isinstance(rounded, ops.F32) and not rounded.is_event
    assert rounded.ref == ops.ConstantF32(1, graph=g).ref
    assert rounded.ref != ops.ConstantF64(1, graph=g).ref
    assert ops.ConstantF64(1 + delta, graph=g).ref != ops.ConstantF64(1, graph=g).ref
    g.add_output("one", rounded)
    for name, factory in (("F32", ops.ConstantF32), ("F64", ops.ConstantF64)):
        negative = factory(-0.0, graph=g)
        assert negative.ref != factory(0.0, graph=g).ref
        g.add_output(name, negative)
    assert ops.ConstantF32(-1e-100, graph=g).ref == ops.ConstantF32(-0.0, graph=g).ref

    snapshot = load_graph_json(g.to_json())
    assert snapshot == snapshot_from_graph(g)
    prepared = prepare_graph(snapshot, load_registry(_rich_registry_dict()))
    live = prepared.validated.snapshot
    assert live.tags[1] == {"rounded"} and live.unique_names[1] == ("one",)
    assert live.nodes[1] == NodeCall(
        "ConstantF32", nttp_args=(("value", StructuralScalar("f32", 1.0)),)
    )
    assert prepared.validated.node_output_types[1, "output"] == ValueTypeInfo("F32", None)
    for out in live.outputs[1:]:
        assert isinstance(out.ref, OutputRef)
        node = live.nodes[out.ref.node_id]
        assert isinstance(node, NodeCall)
        val = dict(node.nttp_args)["value"]
        assert (
            isinstance(val, StructuralScalar)
            and isinstance(val.value, float)
            and math.copysign(1, val.value) == -1
        )
        assert node.definition == f"Constant{out.name}"
    assert not prepared.access_table.runtime_calls() and not prepared.external_events


def test_gather_copies_literals_and_index_reads_the_literal(ops: Any) -> None:
    g = Graph()
    ops.ConstantF64(0, graph=g)
    source = ops.ConstantF64(3, graph=g)
    gather = g.add_node(TensorGather((source.ref,), (1,), "F64"))
    tensor = TensorSpec(OutputRef(gather, "value"), (1,))
    index = g.add_node(TensorIndex(tensor, (0,), "F64"))
    read = g.add_node(NodeCall("Neg", inputs=(("x", OutputRef(index, "element")),)))
    g.add_output_ref("neg", OutputRef(read, "output"), type_name="F64")
    prepared = prepare_graph(g, load_registry(_rich_registry_dict()))
    plan = plan_graph_gathers(
        prepared.validated.snapshot,
        extra_immovable=immovable_for_emit(prepared.validated),
    )
    literal = OutputRef(1, "output")
    assert plan.copy_operations == (GatherCopy(gather, literal, 0, "F64"),)
    (compute,) = prepared.access_table.runtime_calls()
    assert compute.upstream_reads == (literal,)
    assert prepared.call_deps[compute.call_id] == ()


def test_invalid_literals_fail_before_registration_or_dce(ops: Any) -> None:
    g = Graph()
    with pytest.raises(TypeError, match="expected finite float"):
        ops.ConstantF64(True, graph=g)
    for value in (math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError, match="finite float"):
            ops.ConstantF64(value, graph=g)
    with pytest.raises(ValueError, match="overflows target float"):
        ops.ConstantF32(1e100, graph=g)
    assert g.node_count == 0

    ops.ConstantF32(1, graph=g)
    payload = g.to_dict()
    node = payload["nodes"][0]
    for wrong_kind in ({"kind": "bool", "value": True}, {"kind": "f64", "value": 1e100}):
        bad_snap = load_graph_dict(
            {**payload, "nodes": [{**node, "nttp_args": {"value": wrong_kind}}]}
        )
        with pytest.raises(GraphValidationError):
            prepare_graph(bad_snap, load_registry(_rich_registry_dict()))
    for bad_wire in (
        {"kind": "f32", "value": 1e100},
        {"kind": "f32", "value": float("nan")},
        True,
        1e100,
        "1.0",
        float("nan"),
    ):
        with pytest.raises(GraphLoadError):
            load_graph_dict({**payload, "nodes": [{**node, "nttp_args": {"value": bad_wire}}]})


def test_literal_cannot_trigger_an_event(ops: Any) -> None:
    g = Graph()
    literal = ops.ConstantF64(1, graph=g).ref
    assert isinstance(literal, OutputRef)
    g.add_output_ref("event", EventRef(literal, literal), type_name="F64")
    with pytest.raises(GraphValidationError, match="not an event write port"):
        prepare_graph(g, load_registry(_rich_registry_dict()))


def test_signed_zero_distinction_in_snapshot_and_board_spec(ops: Any) -> None:
    """+0.0 and -0.0 remain distinct in GraphSnapshot equality and lowered BoardSpec equality."""
    from tapeout.compile import lower_board

    reg = load_registry(_rich_registry_dict())

    g_pos = Graph()
    g_pos.add_output("z", ops.ConstantF64(0.0, graph=g_pos))

    g_neg = Graph()
    g_neg.add_output("z", ops.ConstantF64(-0.0, graph=g_neg))

    snap_pos = snapshot_from_graph(g_pos)
    snap_neg = snapshot_from_graph(g_neg)
    assert snap_pos != snap_neg
    assert snap_pos.nodes[0] != snap_neg.nodes[0]
    assert hash(snap_pos.nodes[0]) != hash(snap_neg.nodes[0])

    spec_pos = lower_board(g_pos, reg)
    spec_neg = lower_board(g_neg, reg)
    assert spec_pos != spec_neg
    assert spec_pos == lower_board(load_graph_json(g_pos.to_json()), reg)
    assert spec_neg == lower_board(load_graph_json(g_neg.to_json()), reg)


def test_shared_fixed_literal_with_different_runtime_params(ops: Any) -> None:
    """Two graphs sharing a fixed ConstantF64 with different runtime params share one BoardSpec."""
    from tapeout.compile import lower_board

    reg = load_registry(_rich_registry_dict())

    def build(runtime_offset: float) -> Graph:
        with Graph() as g:
            x = g.add_external("x", ops.F64)
            fixed = ops.ConstantF64(2.5)
            offset = ops.Constant(ops.ConstantInit(value=runtime_offset)).unique_name("offset")
            y = ops.Add(a=ops.Add(a=x, b=fixed), b=offset)
            g.add_output("y", y)
        return g

    g_a = build(10.0)
    g_b = build(-4.5)

    # Identical compiled BoardSpec (same structural literal), distinct runtime parameter JSONs.
    assert lower_board(g_a, reg) == lower_board(g_b, reg)
    assert export_params(g_a) != export_params(g_b)
    assert export_params(g_a) == [{"unique_name": "offset", "value": {"value": 10.0}}]
    assert export_params(g_b) == [{"unique_name": "offset", "value": {"value": -4.5}}]
