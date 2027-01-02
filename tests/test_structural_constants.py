from __future__ import annotations

import json
import math
import sys
from collections.abc import Iterator
from types import ModuleType

import pytest

from tapeout import EventRef, Graph, NodeCall, OutputRef
from tapeout.codegen.generate import main as codegen_cli
from tapeout.compile import export_params, immovable_for_emit, lower_board
from tapeout.gather import GatherCopy, plan_graph_gathers
from tapeout.ir import TensorGather, TensorIndex, TensorSpec
from tapeout.prep import (
    GraphValidationError,
    ValueTypeInfo,
    load_graph_dict,
    load_graph_json,
    load_registry,
    prepare_graph,
    snapshot_from_graph,
)
from tapeout.registry import StructuralScalar
from tests.emit._generated import load_generated_module
from tests.test_magic_spec import (
    _render_typed_ops,
    _rich_registry_dict,
    _write_spec_files,
)


@pytest.fixture(scope="module")
def ops(tmp_path_factory: pytest.TempPathFactory) -> Iterator[ModuleType]:
    root = tmp_path_factory.mktemp("literal_ops")
    registry = root / "registry.json"
    registry.write_text(json.dumps(_rich_registry_dict()), encoding="utf-8")
    magic = _write_spec_files(root, "literal", "_literal_ops")
    bundle = root / "_literal_bundle.py"
    assert codegen_cli([str(registry), *magic, "-o", str(bundle)]) == 0
    impl = root / "_literal_ops.py"
    impl.write_text(_render_typed_ops(bundle.stem), encoding="utf-8")
    with pytest.MonkeyPatch.context() as patch:
        bundle_mod = load_generated_module(bundle)
        patch.setitem(sys.modules, bundle.stem, bundle_mod)
        patch.setitem(sys.modules, impl.stem, load_generated_module(impl))
        yield bundle_mod


def test_implicit_literal_is_not_a_runtime_assignment(ops: ModuleType) -> None:
    g = Graph()
    x = g.add_external("x", ops.F64)
    total = x + 2
    assert total.ref == (x + 2.0).ref
    g.add_output("total", total)
    runtime = ops.Constant(ops.ConstantInit(value=2.0), graph=g)
    assert isinstance(runtime.ref, OutputRef)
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


def test_target_precision_signed_zero_and_metadata_survive_pruning(ops: ModuleType) -> None:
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


def test_gather_copies_literals_and_index_reads_the_literal(ops: ModuleType) -> None:
    g = Graph()
    ops.ConstantF64(0, graph=g)
    source = ops.ConstantF64(3, graph=g)
    assert isinstance(source.ref, OutputRef)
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


def test_invalid_literals_fail_before_registration_or_dce(ops: ModuleType) -> None:
    g = Graph()
    with pytest.raises(TypeError, match="expected finite float"):
        ops.ConstantF64(True, graph=g)
    for value in (math.nan, math.inf):
        with pytest.raises(ValueError, match="finite float"):
            ops.ConstantF64(value, graph=g)
    with pytest.raises(ValueError, match="overflows target float"):
        ops.ConstantF32(1e100, graph=g)
    with pytest.raises(ValueError, match="f32"):
        ops.ConstantF32(2**24 + 1, graph=g)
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


def test_literal_cannot_trigger_an_event(ops: ModuleType) -> None:
    g = Graph()
    literal = ops.ConstantF64(1, graph=g).ref
    assert isinstance(literal, OutputRef)
    g.add_output_ref("event", EventRef(literal, literal), type_name="F64")
    with pytest.raises(GraphValidationError, match="not an event write port"):
        prepare_graph(g, load_registry(_rich_registry_dict()))


def test_signed_zero_distinction_in_snapshot_and_board_spec(ops: ModuleType) -> None:
    """+0.0 and -0.0 remain distinct in GraphSnapshot equality and lowered BoardSpec equality."""
    reg = load_registry(_rich_registry_dict())
    g_pos, g_neg = Graph(), Graph()
    g_pos.add_output("z", ops.ConstantF64(0.0, graph=g_pos))
    g_neg.add_output("z", ops.ConstantF64(-0.0, graph=g_neg))

    snap_pos, snap_neg = snapshot_from_graph(g_pos), snapshot_from_graph(g_neg)
    assert snap_pos != snap_neg and snap_pos.nodes[0] != snap_neg.nodes[0]
    assert hash(snap_pos.nodes[0]) != hash(snap_neg.nodes[0])

    spec_pos, spec_neg = lower_board(g_pos, reg), lower_board(g_neg, reg)
    assert spec_pos != spec_neg
    assert spec_pos == lower_board(load_graph_json(g_pos.to_json()), reg)
    assert spec_neg == lower_board(load_graph_json(g_neg.to_json()), reg)


def test_shared_fixed_literal_with_different_runtime_params(ops: ModuleType) -> None:
    """Two graphs sharing a fixed ConstantF64 with different runtime params share one BoardSpec."""
    reg = load_registry(_rich_registry_dict())

    def build(runtime_offset: float) -> Graph:
        with Graph() as g:
            x = g.add_external("x", ops.F64)
            fixed = ops.ConstantF64(2.5)
            offset = ops.Constant(ops.ConstantInit(value=runtime_offset)).unique_name("offset")
            g.add_output("y", ops.Add(a=ops.Add(a=x, b=fixed), b=offset))
        return g

    g_a, g_b = build(10.0), build(-4.5)
    assert lower_board(g_a, reg) == lower_board(g_b, reg)
    assert export_params(g_a) == [{"unique_name": "offset", "value": {"value": 10.0}}]
    assert export_params(g_b) == [{"unique_name": "offset", "value": {"value": -4.5}}]
