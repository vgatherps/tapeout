"""Tests for tapeout.prep registry indexing and GraphSnapshot live/wire loading."""

from __future__ import annotations

import json
from dataclasses import dataclass
from types import ModuleType
from typing import Literal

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
    TriggerGroupDecl,
)
from tapeout.ir.refs import EventRef, ExternalRef, OutputRef
from tapeout.prep import (
    DecodedParamStruct,
    GraphLoadError,
    GraphPrepError,
    GraphSnapshot,
    NodeDef,
    NodeRegistry,
    PortSpec,
    RegistryError,
    load_graph_dict,
    load_graph_json,
    load_registry,
    prepare_graph,
    snapshot_from_graph,
)
from tapeout.registry import StructuralScalar
from tests.prep.builders import BASIC_REGISTRY_PATH


@dataclass(frozen=True, slots=True)
class _BadWireMutation:
    node_id: int
    kind: Literal["indices", "step", "axes", "gather_oob", "shape"]
    match: str


def test_registry_indexing_lookups_and_caching(basic_registry: NodeRegistry) -> None:
    codegen_spec = load_codegen_registry(BASIC_REGISTRY_PATH)
    assert basic_registry.spec == codegen_spec
    assert basic_registry.fingerprint == codegen_spec.fingerprint

    bbo = basic_registry.require_type("BBO")
    bid = bbo.get_field("bid")
    assert bid is not None and bid.type == "Level"
    assert bbo.get_field("missing") is None

    counter = basic_registry.require_node("Counter")
    assert isinstance(counter, NodeDef)
    assert counter.has_state and counter.has_params
    assert counter.init_method() is not None and counter.compute_method() is None
    assert [m.name for m in counter.event_methods()] == ["on_increment", "on_reset"]
    assert counter.event_method_for_port("trigger") == counter.event_methods()[0]
    assert counter.event_method_for_port("missing") is None
    assert counter.read_port("initial") == PortSpec(
        name="initial", access="read", kind="param", type="f64"
    )
    assert counter.write_port("value") == PortSpec(
        name="value", access="write", kind="scalar", type="F64"
    )
    assert counter.all_read_ports() is counter.all_read_ports()
    assert counter.all_write_ports() is counter.all_write_ports()

    with pytest.raises(KeyError, match="MissingType"):
        basic_registry.require_type("MissingType")
    with pytest.raises(KeyError, match="MissingNode"):
        basic_registry.require_node("MissingNode")
    with pytest.raises(RegistryError, match="schema_version"):
        load_registry({"schema_version": 99, "types": [], "nodes": []})


def test_real_generated_constant_counter_and_add_through_live_and_wire_snapshots(
    basic_mod: ModuleType,
) -> None:
    m = basic_mod
    with Graph() as g:
        px = m.F64.external("px")
        tick = m.Unit.external("tick")
        const_cfg = m.ConstantInit(value=10.5)
        c = m.Constant(const_cfg).tag("cfg").unique_name("const_0")
        cnt = m.Counter(trigger=tick, new_value=px, initial=1.25).tag("stateful")
        g.add_output("sum", m.Add(a=c, b=cnt))
        g.add_trigger_group("main", [px, tick], slow=True)
        g.declare_trigger_group("all", ["tick", "px"], slow=True)

    live = snapshot_from_graph(g)
    wire = load_graph_json(g.to_json())

    assert isinstance(live, GraphSnapshot)
    assert live.externals == wire.externals
    assert dict(live.externals_by_name) == dict(wire.externals_by_name)
    assert live.tags == wire.tags
    assert live.unique_names == wire.unique_names
    assert live.outputs == wire.outputs
    assert live.trigger_groups == wire.trigger_groups == (
        TriggerGroupDecl("main", ("px", "tick"), slow=True),
        TriggerGroupDecl("all", ("tick", "px"), slow=True),
    )
    assert len(live.nodes) == len(wire.nodes) == 3

    live_const, wire_const = live.nodes[0], wire.nodes[0]
    assert isinstance(live_const, NodeCall) and isinstance(wire_const, NodeCall)
    assert live_const.params == const_cfg and type(live_const.params) is m.ConstantInit
    assert wire_const.params == DecodedParamStruct(fields=(("value", 10.5),))
    assert wire_const.params["value"] == 10.5 and "value" in wire_const.params
    assert hash(wire_const) == hash(wire_const)

    assert live.nodes[1] == wire.nodes[1]
    assert live.nodes[2] == wire.nodes[2]


@pytest.mark.parametrize(
    ("name", "members", "slow", "reason"),
    [
        ("all", [], False, "reserved"),
        ("all", ["x"], True, "no externals or all"),
        ("empty", [], True, "at least one"),
        ("", ["x"], False, "name"),
        ("__timer__tick", ["x"], False, "reserved"),
        ("existing", ["y"], True, "duplicate trigger group"),
        ("twice", ["x", "x"], False, "duplicate external"),
        ("missing", ["z"], True, "unknown external"),
        ("invalid", ["x"], 1, "slow"),
    ],
)
def test_rejected_trigger_groups(
    basic_registry: NodeRegistry, name: str, members: list[str], slow: bool, reason: str
) -> None:
    g = Graph()
    g.declare_scalar_external("x", "F64")
    g.declare_scalar_external("y", "F64")
    g.declare_trigger_group("existing", ["x"])
    wire = g.to_dict()
    wire["trigger_groups"].append({"name": name, "externals": members, "slow": slow})
    with pytest.raises(ValueError, match=reason) as live_error:
        g.declare_trigger_group(name, members, slow=slow)
    with pytest.raises(GraphPrepError, match=reason) as wire_error:
        prepare_graph(load_graph_json(json.dumps(wire)), basic_registry)
    assert f"trigger group {name!r}" in str(live_error.value)
    if not isinstance(wire_error.value, GraphLoadError):
        assert f"trigger group {name!r}" in str(wire_error.value)


def test_wire_group_requires_slow() -> None:
    wire = Graph().to_dict()
    wire["trigger_groups"].append({"name": "legacy", "externals": ["x"]})
    with pytest.raises(GraphLoadError, match="slow"):
        load_graph_dict(wire)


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
                ("tev", EventTensorSpec(EventRef(ExternalRef("ev_t"), ExternalRef("ev_t")), (4,))),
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
    g.add_output_ref(
        "sample",
        EventRef(ExternalRef("x"), OutputRef(tt_id, "tensor")),
        type_name="F64",
        shape=(3, 2),
    )

    live = snapshot_from_graph(g)
    wire = load_graph_json(g.to_json())

    assert {k: v for k, v in live.nodes.items() if k != call_id} == {
        k: v for k, v in wire.nodes.items() if k != call_id
    }
    live_call, wire_call = live.nodes[call_id], wire.nodes[call_id]
    assert isinstance(live_call, NodeCall) and isinstance(wire_call, NodeCall)
    assert wire.outputs == live.outputs
    assert wire_call.events == live_call.events
    assert wire_call.tensor_events == live_call.tensor_events
    assert live_call.params == float("inf") and wire_call.params == "Infinity"
    assert wire_call.nttp_args == (
        ("Scale", StructuralScalar("f64", -0.0)),
        ("Width", StructuralScalar("u64", 4)),
    )


def test_wire_rejects_wrong_link_kinds_coords_and_transpose() -> None:
    x: dict[str, object] = {"ext": "x"}
    event: dict[str, object] = {"event": {"trigger": {"ext": "tick"}, "data": x}}
    tensor: dict[str, object] = {"ref": event, "shape": [2]}
    f64: dict[str, object] = {"family": "F64", "args": {}}
    call: dict[str, object] = {"kind": "NodeCall", "definition": "Rich"}

    for node in (
        {**call, "inputs": {"a": event}},
        {**call, "aggregate_inputs": {"items": [x, event]}},
        {**call, "tensor_inputs": {"t": tensor}},
        {**call, "events": {"ev": x}},
        {**call, "tensor_events": {"ev": {"ref": x, "shape": [2]}}},
        {"kind": "FieldAccess", "source": event, "field": "x", "field_type": f64},
        {"kind": "TensorGather", "sources": [x, event], "shape": [2], "element_type": f64},
    ):
        with pytest.raises(GraphLoadError, match=r"nodes\.0\."):
            load_graph_dict({"schema_version": 2, "externals": [], "nodes": [node], "outputs": []})

    # Non-integer shape/coordinate/step, out-of-bounds inline gather source, and identity transpose
    g = Graph()
    g.declare_tensor_external("m", "F64", (2, 2))
    m_ext = ExternalRef("m")
    m_spec = TensorSpec(m_ext, (2, 2))
    ti = g.add_node(TensorIndex(m_spec, (0, 1), "F64"))
    ts = g.add_node(TensorSlice(m_spec, (DimIndex(0), DimRange(0, 2)), (2,), "F64"))
    tt = g.add_node(TensorTranspose(m_spec, (1, 0), (2, 2), "F64"))
    tg = g.add_node(
        TensorGather((OutputRef(ti, "element"), TensorIndex(m_spec, (1, 0), "F64")), (2,), "F64")
    )
    rolling = g.add_node(NodeCall("RollingTensor", tensor_inputs=(("x", m_spec),)))

    bad_mutations: tuple[_BadWireMutation, ...] = (
        _BadWireMutation(ti, "indices", "indices"),
        _BadWireMutation(ts, "step", "step"),
        _BadWireMutation(tt, "axes", "TensorTranspose axes"),
        _BadWireMutation(tg, "gather_oob", rf"nodes\[{tg}\]\.sources\[1\].*2 out of bounds"),
        _BadWireMutation(rolling, "shape", r"tensor_inputs\.x\.shape"),
    )
    for mutation in bad_mutations:
        payload = json.loads(g.to_json())
        nid = mutation.node_id
        if mutation.kind == "indices":
            payload["nodes"][nid]["indices"][0] = 0.5
        elif mutation.kind == "step":
            payload["nodes"][nid]["dims"][1]["step"] = True
        elif mutation.kind == "axes":
            payload["nodes"][nid]["axes"] = [0, 1]
        elif mutation.kind == "gather_oob":
            payload["nodes"][nid]["sources"][1]["indices"] = [2, 0]
        else:
            payload["nodes"][nid]["tensor_inputs"]["x"]["shape"] = [2, 1.5]
        with pytest.raises(GraphLoadError, match=mutation.match):
            load_graph_json(json.dumps(payload))


def test_omitted_params_vs_explicit_null_strict_json_and_nttp_wire_errors() -> None:
    base: dict[str, object] = {
        "schema_version": 2,
        "externals": [],
        "nodes": [{"kind": "NodeCall", "definition": "Add"}],
        "outputs": [],
        "trigger_groups": [],
    }
    snap = load_graph_dict(base)
    assert isinstance(snap.nodes[0], NodeCall) and snap.nodes[0].params is None

    with pytest.raises(GraphLoadError, match="must not be null"):
        load_graph_dict(
            {**base, "nodes": [{"kind": "NodeCall", "definition": "Add", "params": None}]}
        )

    dup_json = (
        '{"schema_version": 2, "externals": [], "nodes": ['
        '{"kind": "NodeCall", "definition": "Add", '
        '"inputs": {"a": {"ext": "x"}, "a": {"ext": "y"}}}], '
        '"outputs": [], "trigger_groups": []}'
    )
    with pytest.raises(GraphLoadError, match="duplicate JSON object key"):
        load_graph_json(dup_json)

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

    with pytest.raises(GraphLoadError, match="must be a finite float"):
        load_graph_dict({
            **base,
            "nodes": [{
                "kind": "NodeCall",
                "definition": "Add",
                "nttp_args": {"Limit": {"kind": "f64", "value": float("nan")}},
            }],
        })

    with pytest.raises(GraphLoadError, match="duplicate external"):
        load_graph_dict({
            **base,
            "externals": [
                {"name": "x", "kind": "scalar", "type": {"family": "F64", "args": {}}},
                {"name": "x", "kind": "scalar", "type": {"family": "F64", "args": {}}},
            ],
            "nodes": [],
        })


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


def test_sparse_snapshot_uint64_boundaries_and_invalid_ids() -> None:
    for live_id, dead_id in ((0, 2**64 - 1), (2**64 - 1, 0)):
        snapshot = _sparse_snapshot(live_id, dead_id)
        assert tuple(snapshot.nodes) == tuple(sorted((7, live_id)))
        assert snapshot.dead_params == {dead_id}

    for bad_id in (-1, 2**64, True, False):
        for live_id, dead_id in ((bad_id, 2), (2, bad_id)):
            with pytest.raises(GraphLoadError, match="unsigned 64-bit"):
                _sparse_snapshot(live_id, dead_id)

    huge = 1 << 16_384
    for live_id, dead_id in ((huge, 2), (2, huge)):
        with pytest.raises(GraphLoadError, match="16385-bit integer"):
            _sparse_snapshot(live_id, dead_id)
