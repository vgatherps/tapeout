"""Tests for tapeout.prep registry indexing and GraphSnapshot live/wire loading."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from tapeout.codegen import load_registry as load_codegen_registry
from tapeout.ir.graph import Graph
from tapeout.ir.nodes import (
    DimIndex,
    DimRange,
    EventTensorSpec,
    FieldAccess,
    NodeCall,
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
    GraphLoadError,
    GraphSnapshot,
    NodeDef,
    PortSpec,
    RegistryError,
    load_graph_dict,
    load_graph_json,
    load_registry,
    snapshot_from_graph,
)
from tapeout.registry import StructuralScalar
from tests.prep.builders import BASIC_REGISTRY_PATH, import_generated_basic_module


def test_real_cpp_basic_registry_shared_between_codegen_and_prep() -> None:
    codegen_spec = load_codegen_registry(BASIC_REGISTRY_PATH)
    prep_reg = load_registry(BASIC_REGISTRY_PATH)

    assert prep_reg.spec == codegen_spec
    assert prep_reg.fingerprint == codegen_spec.fingerprint
    assert set(prep_reg.types) == {"BBO", "F64", "LabelledReading", "Level", "Point2D", "Unit"}
    assert set(prep_reg.nodes) == {
        "Add",
        "Constant",
        "Counter",
        "EventLogger",
        "Interleaved",
        "LabelledReadingProducer",
        "MidPrice",
        "PointProducer",
        "Pulse",
        "ThresholdAlert",
    }

    bbo = prep_reg.require_type("BBO")
    bid = bbo.get_field("bid")
    assert bid is not None and bid.type == "Level"
    assert bbo.get_field("missing") is None

    counter = prep_reg.require_node("Counter")
    assert isinstance(counter, NodeDef)
    assert counter.has_state is True
    assert counter.has_params is True
    assert counter.init_method() is not None
    assert counter.compute_method() is None
    assert [m.name for m in counter.event_methods()] == ["on_increment", "on_reset"]
    assert counter.event_method_for_port("trigger") == counter.event_methods()[0]
    assert counter.event_method_for_port("missing") is None
    assert counter.read_port("initial") == PortSpec(
        name="initial", access="read", kind="param", type="f64"
    )
    assert counter.write_port("value") == PortSpec(
        name="value", access="write", kind="scalar", type="F64"
    )
    # Precomputed mapping is cached, not rebuilt per lookup
    assert counter.all_read_ports() is counter.all_read_ports()
    assert counter.all_write_ports() is counter.all_write_ports()

    with pytest.raises(KeyError, match="MissingType"):
        prep_reg.require_type("MissingType")
    with pytest.raises(KeyError, match="MissingNode"):
        prep_reg.require_node("MissingNode")


def test_real_generated_constant_counter_and_add_through_live_and_wire_snapshots(
    tmp_path: Path,
) -> None:
    m = import_generated_basic_module(tmp_path)

    with Graph() as g:
        px = m.F64.external("px")
        tick = m.Unit.external("tick")
        const_cfg = m.ConstantInit(value=10.5)
        c = m.Constant(const_cfg).tag("cfg").unique_name("const_0")
        cnt = m.Counter(trigger=tick, new_value=px, initial=1.25).tag("stateful")
        summed = m.Add(a=c, b=cnt)
        g.add_output("sum", summed)
        g.add_trigger_group("main", [px, tick])

    live = snapshot_from_graph(g)
    wire = load_graph_json(g.to_json())

    assert isinstance(live, GraphSnapshot)
    assert live.externals == wire.externals
    assert dict(live.externals_by_name) == dict(wire.externals_by_name)
    assert live.tags == wire.tags
    assert live.unique_names == wire.unique_names
    assert live.outputs == wire.outputs
    assert live.trigger_groups == wire.trigger_groups
    assert len(live.nodes) == len(wire.nodes) == 3

    # Constant (struct param): live preserves typed Pydantic BaseModel; wire uses DecodedParamStruct
    live_const, wire_const = live.nodes[0], wire.nodes[0]
    assert isinstance(live_const, NodeCall) and isinstance(wire_const, NodeCall)
    assert live_const.params == const_cfg
    assert type(live_const.params) is m.ConstantInit
    assert wire_const.params == DecodedParamStruct(fields=(("value", 10.5),))
    assert wire_const.params["value"] == 10.5
    assert "value" in wire_const.params
    assert hash(wire_const) == hash(wire_const)

    # Counter (scalar param): identical float value on both paths
    live_cnt, wire_cnt = live.nodes[1], wire.nodes[1]
    assert isinstance(live_cnt, NodeCall) and isinstance(wire_cnt, NodeCall)
    assert live_cnt.params == 1.25
    assert wire_cnt.params == 1.25
    assert live_cnt == wire_cnt

    # Add (parameterless): params is None on both paths
    live_add, wire_add = live.nodes[2], wire.nodes[2]
    assert isinstance(live_add, NodeCall) and isinstance(wire_add, NodeCall)
    assert live_add.params is None
    assert wire_add.params is None
    assert live_add == wire_add


def test_wire_round_trip_all_ir_node_kinds() -> None:
    g = Graph()
    g.declare_scalar_external("x", "F64")
    g.declare_tensor_external("mat", "F64", (2, 3))
    g.declare_scalar_external("bbo", "BBO")
    g.declare_tensor_external("ev_t", "F64", (4,))

    fa_id = g.add_node(FieldAccess(source=ExternalRef("bbo"), field_name="bid", field_type="Level"))
    ti_id = g.add_node(
        TensorIndex(
            source=TensorSpec(ref=ExternalRef("mat"), shape=(2, 3)),
            indices=(1, 2),
            element_type="F64",
        )
    )
    ts_id = g.add_node(
        TensorSlice(
            source=TensorSpec(ref=ExternalRef("mat"), shape=(2, 3)),
            dims=(DimIndex(0), DimRange(0, 3, 1)),
            output_shape=(3,),
            element_type="F64",
        )
    )
    tg_id = g.add_node(
        TensorGather(
            sources=(ExternalRef("x"), OutputRef(ti_id, "element")),
            shape=(2,),
            element_type="F64",
        )
    )
    tr_id = g.add_node(
        TensorReshape(
            source=TensorSpec(ref=ExternalRef("mat"), shape=(2, 3)),
            shape=(3, 2),
            element_type="F64",
        )
    )
    tt_id = g.add_node(
        TensorTranspose(
            source=TensorSpec(ref=ExternalRef("mat"), shape=(2, 3)),
            axes=(1, 0),
            output_shape=(3, 2),
            element_type="F64",
        )
    )
    call_id = g.add_node(
        NodeCall(
            definition="Rich",
            inputs=(("s", OutputRef(fa_id, "field")),),
            tensor_inputs=(("t", TensorSpec(OutputRef(ts_id, "slice"), (3,))),),
            aggregate_inputs=(("agg", (ExternalRef("x"), OutputRef(ti_id, "element"))),),
            aggregate_tensor_inputs=(
                (
                    "agg_t",
                    (
                        TensorSpec(OutputRef(tg_id, "tensor"), (2,)),
                        TensorSpec(OutputRef(tr_id, "tensor"), (3, 2)),
                    ),
                ),
            ),
            events=(("ev", EventRef(ExternalRef("x"), ExternalRef("x"))),),
            tensor_events=(
                (
                    "tev",
                    EventTensorSpec(
                        EventRef(ExternalRef("ev_t"), ExternalRef("ev_t")),
                        (4,),
                    ),
                ),
            ),
            nttp_args=(
                ("Width", StructuralScalar("u64", 4)),
                ("Scale", StructuralScalar("f64", -0.0)),
            ),
            params=float("inf"),
        )
    )
    g.add_output_ref("out", OutputRef(call_id, "y"), type_name="F64")
    g.add_output_ref("t_out", OutputRef(tt_id, "tensor"), type_name="F64", shape=(3, 2))
    pair = EventRef(ExternalRef("x"), OutputRef(tt_id, "tensor"))
    g.add_output_ref("sample", pair, type_name="F64", shape=(3, 2))

    live = snapshot_from_graph(g)
    wire = load_graph_json(g.to_json())

    assert {k: v for k, v in live.nodes.items() if k != call_id} == {
        k: v for k, v in wire.nodes.items() if k != call_id
    }
    live_call = live.nodes[call_id]
    wire_call = wire.nodes[call_id]
    assert isinstance(live_call, NodeCall) and isinstance(wire_call, NodeCall)
    assert wire.outputs == live.outputs
    assert wire_call.events == live_call.events
    assert wire_call.tensor_events == live_call.tensor_events
    assert live_call.params == float("inf")
    # Quoted wire token "Infinity" preserved distinctly on wire until schema validation
    assert wire_call.params == "Infinity"
    # Structural NTTP args round-trip as exact StructuralScalar values (including -0.0).
    assert wire_call.nttp_args == (
        ("Scale", StructuralScalar("f64", -0.0)),
        ("Width", StructuralScalar("u64", 4)),
    )


def test_wire_rejects_wrong_link_kinds() -> None:
    x = {"ext": "x"}
    event = {"event": {"trigger": {"ext": "tick"}, "data": x}}
    tensor = {"ref": event, "shape": [2]}
    f64 = {"family": "F64", "args": {}}
    call = {"kind": "NodeCall", "definition": "Rich"}
    for node in (
        {**call, "inputs": {"a": event}},
        {**call, "aggregate_inputs": {"items": [x, event]}},
        {**call, "tensor_inputs": {"t": tensor}},
        {**call, "aggregate_tensor_inputs": {"items": [tensor]}},
        {**call, "events": {"ev": x}},
        {**call, "tensor_events": {"ev": {"ref": x, "shape": [2]}}},
        {"kind": "FieldAccess", "source": event, "field": "x", "field_type": f64},
        {"kind": "TensorIndex", "source": tensor, "indices": [0], "element_type": f64},
        {"kind": "TensorGather", "sources": [x, event], "shape": [2], "element_type": f64},
    ):
        with pytest.raises(GraphLoadError, match=r"nodes\.0\."):
            load_graph_dict({"schema_version": 2, "externals": [], "nodes": [node], "outputs": []})


def test_wire_tensor_dimensions_cannot_round_to_the_producer_shape() -> None:
    g = Graph()
    g.declare_tensor_external("x", "F64", (1,))
    x = ExternalRef("x")
    rolling = g.add_node(NodeCall("RollingTensor", tensor_inputs=(("x", TensorSpec(x, (1,))),)))
    sample = g.add_node(
        NodeCall("Sample", tensor_events=(("x", EventTensorSpec(EventRef(x, x), (1,))),))
    )
    for node, bucket, dim in ((rolling, "tensor_inputs", 1.5), (sample, "tensor_events", True)):
        payload = g.to_dict()
        payload["nodes"][node][bucket]["x"]["shape"] = [dim]
        with pytest.raises(GraphLoadError, match=rf"{bucket}\.x\.shape"):
            load_graph_json(json.dumps(payload))


def test_wire_tensor_coordinates_require_integers() -> None:
    g = Graph()
    g.declare_tensor_external("m", "F64", (2, 3))
    m = TensorSpec(ExternalRef("m"), (2, 3))
    index = g.add_node(TensorIndex(m, (0, 1), "F64"))
    row = g.add_node(TensorSlice(m, (DimIndex(0), DimRange(0, 3)), (3,), "F64"))

    payload = g.to_dict()
    payload["nodes"][index]["indices"][0] = 0.5
    with pytest.raises(GraphLoadError, match="indices"):
        load_graph_json(json.dumps(payload))

    payload = g.to_dict()
    payload["nodes"][row]["dims"][1]["step"] = True
    with pytest.raises(GraphLoadError, match="step"):
        load_graph_json(json.dumps(payload))


def test_wire_gather_index_error_names_the_slot() -> None:
    g = Graph()
    g.declare_tensor_external("v", "F64", (2,))
    v = TensorSpec(ExternalRef("v"), (2,))
    first = g.add_node(TensorIndex(v, (0,), "F64"))
    gather = g.add_node(
        TensorGather((OutputRef(first, "element"), TensorIndex(v, (1,), "F64")), (2,), "F64")
    )
    payload = g.to_dict()
    payload["nodes"][gather]["sources"][1]["indices"] = [2]
    with pytest.raises(GraphLoadError, match=rf"nodes\[{gather}\]\.sources\[1\].*2 out of bounds"):
        load_graph_dict(payload)


def test_wire_square_transpose_rejects_identity_axes() -> None:
    g = Graph()
    g.declare_tensor_external("m", "F32", (2, 2))
    square = TensorSpec(ExternalRef("m"), (2, 2))
    swap = g.add_node(TensorTranspose(square, (1, 0), (2, 2), "F32"))
    payload = g.to_dict()
    payload["nodes"][swap]["axes"] = [0, 1]
    with pytest.raises(GraphLoadError, match="TensorTranspose axes"):
        load_graph_json(json.dumps(payload))


def test_omitted_params_vs_explicit_null_and_strict_wire_errors() -> None:
    base = {
        "schema_version": 2,
        "externals": [],
        "nodes": [{"kind": "NodeCall", "definition": "Add"}],
        "outputs": [],
        "trigger_groups": [],
    }
    # Omitted params -> None
    snap = load_graph_dict(base)
    assert isinstance(snap.nodes[0], NodeCall) and snap.nodes[0].params is None

    # Explicit "params": null -> rejected at wire boundary
    with_null = {
        **base,
        "nodes": [{"kind": "NodeCall", "definition": "Add", "params": None}],
    }
    with pytest.raises(GraphLoadError, match="must not be null"):
        load_graph_dict(with_null)

    # Duplicate keys in JSON rejected
    dup_json = (
        '{"schema_version": 2, "externals": [], "nodes": ['
        '{"kind": "NodeCall", "definition": "Add", '
        '"inputs": {"a": {"ext": "x"}, "a": {"ext": "y"}}}], '
        '"outputs": [], "trigger_groups": []}'
    )
    with pytest.raises(GraphLoadError, match="duplicate JSON object key"):
        load_graph_json(dup_json)

    # Overflowing numeric literal 1e309 rejected, whereas quoted "Infinity" is accepted
    overflow_json = (
        '{"schema_version": 2, "externals": [], "nodes": ['
        '{"kind": "NodeCall", "definition": "Counter", "params": 1e309}], '
        '"outputs": [], "trigger_groups": []}'
    )
    with pytest.raises(GraphLoadError, match="non-finite numeric literal"):
        load_graph_json(overflow_json)

    quoted_inf_json = (
        '{"schema_version": 2, "externals": [], "nodes": ['
        '{"kind": "NodeCall", "definition": "Counter", "params": "Infinity"}], '
        '"outputs": [], "trigger_groups": []}'
    )
    snap_inf = load_graph_json(quoted_inf_json)
    assert isinstance(snap_inf.nodes[0], NodeCall) and snap_inf.nodes[0].params == "Infinity"


def test_non_finite_nttp_args_rejected_on_live_and_wire() -> None:
    with pytest.raises(ValueError, match="must be a finite float"):
        StructuralScalar("f64", float("inf"))
    with pytest.raises(TypeError, match="must be a StructuralValue"):
        NodeCall(definition="Add", nttp_args=(("Limit", float("inf")),))  # type: ignore[arg-type]

    with pytest.raises(GraphLoadError, match="must be a finite float"):
        load_graph_dict(
            {
                "schema_version": 2,
                "externals": [],
                "nodes": [
                    {
                        "kind": "NodeCall",
                        "definition": "Add",
                        "nttp_args": {"Limit": {"kind": "f64", "value": float("nan")}},
                    }
                ],
                "outputs": [],
                "trigger_groups": [],
            }
        )


def _sparse_snapshot(live_id: int, dead_id: int) -> GraphSnapshot:
    return GraphSnapshot(
        externals=(),
        nodes={7: NodeCall(definition="Add"), live_id: NodeCall(definition="Constant", params=1.0)},
        tags={},
        unique_names={},
        outputs=(),
        trigger_groups=(),
        dead_params=frozenset({dead_id}),
    )


@pytest.mark.parametrize(("live_id", "dead_id"), [(0, 2**64 - 1), (2**64 - 1, 0)])
def test_sparse_snapshot_preserves_uint64_boundaries(live_id: int, dead_id: int) -> None:
    snapshot = _sparse_snapshot(live_id, dead_id)
    assert tuple(snapshot.nodes) == tuple(sorted((7, live_id)))
    assert snapshot.dead_params == {dead_id}


@pytest.mark.parametrize("bad_id", [-1, 2**64, True, False, 1.5, "1"])
def test_sparse_snapshot_rejects_invalid_live_and_dead_ids(bad_id: Any) -> None:
    for live_id, dead_id in ((bad_id, 2), (2, bad_id)):
        with pytest.raises(GraphLoadError, match="unsigned 64-bit") as exc:
            _sparse_snapshot(live_id, dead_id)
        assert f"got {bad_id!r}" in str(exc.value)


def test_oversized_ids_cannot_mask_graph_load_errors() -> None:
    huge = 1 << 16_384
    for live_id, dead_id in ((huge, 2), (2, huge)):
        with pytest.raises(GraphLoadError, match="16385-bit integer"):
            _sparse_snapshot(live_id, dead_id)


def test_snapshot_rejects_duplicate_externals_and_bad_registry_propagates_registry_error() -> None:
    with pytest.raises(GraphLoadError, match="duplicate external"):
        load_graph_dict(
            {
                "schema_version": 2,
                "externals": [
                    {"name": "x", "kind": "scalar", "type": {"family": "F64", "args": {}}},
                    {"name": "x", "kind": "scalar", "type": {"family": "F64", "args": {}}},
                ],
                "nodes": [],
                "outputs": [],
                "trigger_groups": [],
            }
        )

    with pytest.raises(RegistryError, match="schema_version"):
        load_registry({"schema_version": 99, "types": [], "nodes": []})
