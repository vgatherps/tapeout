from __future__ import annotations

import json
import math
import sys
from collections.abc import Iterator
from typing import Any

import pytest

from tapeout import EventRef, Graph, NodeCall, OutputRef
from tapeout.codegen.generate import main as codegen_cli
from tapeout.compile import export_params
from tapeout.emit import StructuralConstant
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
from tests.prep.builders import make_registry, type_spec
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
    assert runtime.ref != g.add_constant(2, ops.F64).ref
    assert export_params(g) == [{"node_id": runtime.ref.node_id, "value": {"value": 2.0}}]

    wire = g.to_dict()["nodes"]
    assert wire[0] == {"kind": "StructuralConstant", "type": "F64", "value": 2.0}
    assert [node["params"] for node in wire if "params" in node] == [{"value": 2.0}]
    snapshot = load_graph_json(g.to_json())
    for nodes in (g.nodes, snapshot.nodes):
        literal, add, explicit = nodes.values()
        assert literal == StructuralConstant("F64", 2.0)
        assert isinstance(add, NodeCall) and OutputRef(0, "output") in dict(add.inputs).values()
        assert isinstance(explicit, NodeCall) and explicit.params is not None
    registry = load_registry(_rich_registry_dict())
    prepared = prepare_graph(snapshot, registry)
    assert prepared == prepare_graph(g, registry)
    assert set(prepared.validated.snapshot.nodes) == {0, 1}
    assert not prepared.access_table.calls_for_node(0)
    assert not prepared.event_producers
    (compute,) = prepared.access_table.calls_for_node(1)
    assert OutputRef(0, "output") in compute.upstream_reads


@pytest.mark.parametrize("sign", [-1, 1])
def test_integer_rounds_once_to_f32(ops: Any, sign: int) -> None:
    graph = Graph()
    lower = 2**54
    upper = lower + 2**31
    midpoint = lower + 2**30
    assert graph.add_constant(sign * midpoint, ops.F32).ref == graph.add_constant(
        sign * lower, ops.F32
    ).ref
    above = graph.add_constant(sign * (midpoint + 1), ops.F32)
    assert above.ref == graph.add_constant(sign * upper, ops.F32).ref
    assert len(graph.nodes) == 2
    wire = graph.to_dict()
    wire["nodes"][1]["value"] = sign * (midpoint + 1)
    assert load_graph_dict(wire).nodes[1] == StructuralConstant("F32", float(sign * upper))


def test_target_precision_signed_zero_and_metadata_survive_pruning(ops: Any) -> None:
    g = Graph()
    g.add_constant(10, ops.F64)
    delta = 2.0**-25
    rounded = g.add_constant(1 + delta, ops.F32).tag("rounded").unique_name("one")
    assert isinstance(rounded, ops.F32) and not rounded.is_event
    assert rounded.ref == g.add_constant(1, ops.F32).ref
    assert rounded.ref != g.add_constant(1, ops.F64).ref
    assert g.add_constant(1 + delta, ops.F64).ref != g.add_constant(1, ops.F64).ref
    g.add_output("one", rounded)
    for scalar in (ops.F32, ops.F64):
        negative = g.add_constant(-0.0, scalar)
        assert negative.ref != g.add_constant(0.0, scalar).ref
        g.add_output(scalar.type_name(), negative)
    assert g.add_constant(-1e-100, ops.F32).ref == g.add_constant(-0.0, ops.F32).ref

    snapshot = load_graph_json(g.to_json())
    assert snapshot == snapshot_from_graph(g)
    graph = prepare_graph(snapshot, load_registry(_rich_registry_dict()))
    live = graph.validated.snapshot
    assert live.tags[1] == {"rounded"} and live.unique_names[1] == ("one",)
    assert live.nodes[1] == StructuralConstant("F32", 1.0)
    assert graph.validated.node_output_types[1, "output"] == ValueTypeInfo("F32", None)
    for out in live.outputs[1:]:
        assert isinstance(out.ref, OutputRef)
        node = live.nodes[out.ref.node_id]
        assert isinstance(node, StructuralConstant) and math.copysign(1, node.value) == -1
        assert node.type == out.name
    assert not graph.access_table.calls and not graph.external_events


def test_gather_copies_literals_and_index_reads_the_literal(ops: Any) -> None:
    g = Graph()
    g.add_constant(0, ops.F64)
    source = g.add_constant(3, ops.F64)
    gather = g.add_node(TensorGather((source.ref,), (1,), "F64"))
    tensor = TensorSpec(OutputRef(gather, "value"), (1,))
    index = g.add_node(TensorIndex(tensor, (0,), "F64"))
    read = g.add_node(NodeCall("Neg", inputs=(("x", OutputRef(index, "element")),)))
    g.add_output_ref("neg", OutputRef(read, "output"), type_name="F64")
    prepared = prepare_graph(g, load_registry(_rich_registry_dict()))
    plan = plan_graph_gathers(prepared.validated.snapshot)
    literal = OutputRef(1, "output")
    assert plan.copy_operations == (GatherCopy(gather, literal, 0, "F64"),)
    (compute,) = prepared.access_table.calls
    assert compute.upstream_reads == (literal,)
    assert prepared.call_deps[compute.call_id] == ()


def test_invalid_literals_fail_before_registration_or_dce(ops: Any) -> None:
    g = Graph()
    for value in (True, math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError, match="finite float"):
            g.add_constant(value, ops.F64)
    with pytest.raises(ValueError, match="overflows F32"):
        g.add_constant(1e100, ops.F32)
    with pytest.raises(ValueError, match="structural constant type"):
        g.add_constant(1, ops.Price)
    assert g.node_count == 0
    g.add_constant(1, ops.F32)
    wrong = make_registry(
        include_defaults=False, extra_types=(type_spec("F32", cpp_type="double"),)
    )
    with pytest.raises(GraphValidationError, match="node 0.*F32"):
        prepare_graph(g, wrong)
    payload = g.to_dict()
    node = payload["nodes"][0]
    for change in ({"value": True}, {"value": 1e100}, {"type": "I64"}, {"params": 1}):
        with pytest.raises(GraphLoadError):
            load_graph_dict({**payload, "nodes": [{**node, **change}]})


def test_literal_cannot_trigger_an_event(ops: Any) -> None:
    g = Graph()
    literal = g.add_constant(1, ops.F64).ref
    assert isinstance(literal, OutputRef)
    g.add_output_ref("event", EventRef(literal, literal), type_name="F64")
    with pytest.raises(GraphValidationError, match="not an event write port"):
        prepare_graph(g, make_registry())
