"""Tests for pre-DCE concrete graph validation, FieldAccess resolution, and DCE compaction."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from tapeout.ir.graph import Graph
from tapeout.ir.nodes import (
    DimIndex,
    DimRange,
    EventTensorSpec,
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
from tapeout.prep import (
    DecodedParamStruct,
    FieldResolution,
    GraphSnapshot,
    GraphValidationError,
    ParamBounds,
    ValueTypeInfo,
    eliminate_dead_nodes,
    load_graph_json,
    load_registry,
    snapshot_from_graph,
    validate_graph,
)
from tapeout.registry import F32_MAX
from tests.prep.builders import (
    BASIC_REGISTRY_PATH,
    import_generated_basic_module,
    make_registry,
    method,
    node_def,
    port,
    scalar_params,
    struct_params,
    type_spec,
)


def test_real_generated_constant_counter_add_validate_and_compact_live_and_wire(
    tmp_path: Path,
) -> None:
    m = import_generated_basic_module(tmp_path, "_tapeout_prep_val_basic")
    reg = load_registry(BASIC_REGISTRY_PATH)

    with Graph() as g:
        px = m.F64.external("px")
        tick = m.Unit.external("tick")
        # Dead predecessor dropped by DCE so surviving node IDs shift!
        _dead = m.Add(a=px, b=px)
        const_cfg = m.ConstantInit(value=42.5)
        c = m.Constant(const_cfg)
        cnt = m.Counter(trigger=tick, new_value=px, initial=3.5)
        total = m.Add(a=c, b=cnt)
        g.add_output("total", total)

    for is_wire, snap in (
        (False, snapshot_from_graph(g)),
        (True, load_graph_json(g.to_json())),
    ):
        validated = validate_graph(snap, reg)
        compacted = eliminate_dead_nodes(validated)

        assert compacted.new_to_old == (1, 2, 3)
        assert dict(compacted.old_to_new) == {1: 0, 2: 1, 3: 2}
        assert len(compacted.snapshot.nodes) == 3

        c_node, cnt_node, add_node = compacted.snapshot.nodes
        assert isinstance(c_node, NodeCall)
        assert isinstance(cnt_node, NodeCall)
        assert isinstance(add_node, NodeCall)
        assert cnt_node.params == 3.5
        assert add_node.params is None
        if is_wire:
            assert c_node.params == DecodedParamStruct(fields=(("value", 42.5),))
        else:
            assert c_node.params == const_cfg
            assert type(c_node.params) is m.ConstantInit

        # Compacted graph revalidates cleanly
        revalidated = validate_graph(compacted.snapshot, reg)
        assert revalidated.node_output_types == compacted.node_output_types


def test_live_malformed_event_bindings_rejected_pre_dce() -> None:
    reg = load_registry(BASIC_REGISTRY_PATH)
    g = Graph()
    g.declare_scalar_external("x", "F64")
    # Hand-built live NodeCall passing raw ExternalRef into events instead of EventRef
    bad_ev = NodeCall(
        definition="EventLogger",
        events=(("log", ExternalRef("x")),),  # type: ignore[arg-type]
    )
    nid = g.add_node(bad_ev)
    g.add_output_ref("last", OutputRef(nid, "last"), type_name="F64")

    with pytest.raises(GraphValidationError, match="requires an EventRef") as exc_info:
        validate_graph(snapshot_from_graph(g), reg)
    assert exc_info.value.node_id == nid
    assert exc_info.value.port == "log"

    # Same check for tensor_events wrapping a non-EventRef
    t_reg = make_registry(
        node_def(
            "TensorLogger",
            method(
                "event",
                "on_t",
                port("ev", "read", "event_tensor_payload", "F64", ndim=1, dims=(4,)),
                port("out", "write", "scalar", "F64"),
                is_static=False,
            ),
            has_state=True,
        )
    )
    gt = Graph()
    gt.declare_tensor_external("vec", "F64", (4,))
    bad_tev = NodeCall(
        definition="TensorLogger",
        tensor_events=(("ev", EventTensorSpec(ExternalRef("vec"), (4,))),),  # type: ignore[arg-type]
    )
    tnid = gt.add_node(bad_tev)
    with pytest.raises(GraphValidationError, match="EventTensorSpec wrapping an EventRef") as texc:
        validate_graph(snapshot_from_graph(gt), t_reg)
    assert texc.value.node_id == tnid
    assert texc.value.port == "ev"


def test_cleanup_tensor_write_storage_validated_without_exposing_as_readable_or_trigger() -> None:
    # Case 1: cleanup writes tensor with missing concrete dims -> rejected pre-DCE!
    bad_cleanup_reg = make_registry(
        node_def(
            "BadCleanup",
            method("compute", "compute", port("out", "write", "scalar", "F64")),
            method(
                "cleanup",
                "cleanup",
                port("buf", "write", "tensor", "F64", ndim=1),
                is_static=False,
            ),
            has_state=True,
            has_cleanup=True,
        )
    )
    g1 = Graph()
    nid1 = g1.add_node(NodeCall(definition="BadCleanup"))
    g1.add_output_ref("out", OutputRef(nid1, "out"), type_name="F64")
    with pytest.raises(GraphValidationError, match="missing a complete concrete static shape"):
        validate_graph(snapshot_from_graph(g1), bad_cleanup_reg)

    # Case 2: missing-shape tensor port shared only between cleanup and an unwired event handler
    shared_unwired_reg = make_registry(
        node_def(
            "SharedCleanup",
            method("compute", "compute", port("out", "write", "scalar", "F64")),
            method(
                "event",
                "on_ev",
                port("ev", "read", "event_payload", "Unit"),
                port("buf", "write", "tensor", "F64", ndim=1),
                is_static=False,
            ),
            method(
                "cleanup",
                "cleanup",
                port("buf", "write", "tensor", "F64", ndim=1),
                is_static=False,
            ),
            has_state=True,
            has_cleanup=True,
        )
    )
    g2 = Graph()
    nid2 = g2.add_node(NodeCall(definition="SharedCleanup"))
    g2.add_output_ref("out", OutputRef(nid2, "out"), type_name="F64")
    with pytest.raises(GraphValidationError, match="missing a complete concrete static shape"):
        validate_graph(snapshot_from_graph(g2), shared_unwired_reg)

    # Case 3: valid concrete cleanup write passes, but is NOT readable nor a valid event trigger
    ok_cleanup_reg = make_registry(
        node_def(
            "GoodCleanup",
            method("compute", "compute", port("out", "write", "scalar", "F64")),
            method(
                "cleanup",
                "cleanup",
                port("buf", "write", "tensor", "F64", ndim=1, dims=(4,)),
                port("done", "write", "event", "Unit"),
                is_static=False,
            ),
            has_state=True,
            has_cleanup=True,
        )
    )
    g3 = Graph()
    nid3 = g3.add_node(NodeCall(definition="GoodCleanup"))
    g3.add_output_ref("out", OutputRef(nid3, "out"), type_name="F64")
    validated = validate_graph(snapshot_from_graph(g3), ok_cleanup_reg)
    assert (nid3, "out") in validated.node_output_types
    assert (nid3, "buf") not in validated.node_output_types
    assert (nid3, "done") not in validated.node_output_types

    # Trying to read cleanup-only output fails
    g3_bad_read = Graph()
    nid3b = g3_bad_read.add_node(NodeCall(definition="GoodCleanup"))
    g3_bad_read.add_output_ref("buf", OutputRef(nid3b, "buf"), type_name="F64", shape=(4,))
    with pytest.raises(GraphValidationError, match="unknown output port 'buf'"):
        validate_graph(snapshot_from_graph(g3_bad_read), ok_cleanup_reg)

    # Trying to trigger off cleanup-only event fails
    g3_bad_ev = Graph()
    nid3c = g3_bad_ev.add_node(NodeCall(definition="GoodCleanup"))
    g3_bad_ev.add_output_ref(
        "ev_out",
        EventRef(trigger=OutputRef(nid3c, "done"), data=OutputRef(nid3c, "out")),
        type_name="F64",
    )
    with pytest.raises(GraphValidationError, match="not an event write port"):
        validate_graph(snapshot_from_graph(g3_bad_ev), ok_cleanup_reg)


@pytest.mark.parametrize(
    ("param_type", "bounds", "bad_value", "match"),
    [
        ("f64", None, True, "expects f64"),
        ("f64", None, 10**400, "overflows f64"),
        ("f32", None, 1e100, "overflows f32"),
        ("f32", None, -1e100, "overflows f32"),
        ("i64", None, True, "expects i64"),
        ("i64", None, 1 << 63, "out of i64 range"),
        ("u64", None, -1, "out of u64 range"),
        ("bool", None, 1, "expects bool"),
        ("string", ParamBounds(non_empty=True), "", "non_empty=True"),
        ("f64", ParamBounds(min_inc=0.0), -0.1, "min_inc"),
        ("f64", ParamBounds(min_inc=0.0), "NaN", "min_inc"),
        ("f64", ParamBounds(min_exc=0.0), 0.0, "min_exc"),
        ("f64", ParamBounds(max_inc=10.0), 10.1, "max_inc"),
        ("f64", ParamBounds(max_exc=10.0), 10.0, "max_exc"),
        ("i64", ParamBounds(allowed_values=(1, 2)), 3, "allowed_values"),
        ("string", ParamBounds(allowed_values=("fast", "safe")), "other", "allowed_values"),
    ],
)
def test_scalar_param_validation_rejects_bad_values_and_bounds(
    param_type: str,
    bounds: ParamBounds | None,
    bad_value: Any,
    match: str,
) -> None:
    reg = make_registry(
        node_def(
            "ParamNode",
            method("init", "init", port("p", "read", "param", param_type)),
            params=scalar_params(param_type, bounds=bounds),
        )
    )
    g = Graph()
    nid = g.add_node(NodeCall(definition="ParamNode", params=bad_value))
    with pytest.raises(GraphValidationError, match=match) as exc_info:
        validate_graph(snapshot_from_graph(g), reg)
    assert exc_info.value.node_id == nid


def test_f32_boundary_and_struct_param_validation_including_missing_and_unexpected() -> None:
    reg = make_registry(
        node_def(
            "F32Node",
            method("init", "init", port("p", "read", "param", "f32")),
            params=scalar_params("f32"),
        ),
        node_def(
            "StructNode",
            method("init", "init", port("cfg", "read", "param", "struct")),
            params=struct_params("app::Cfg", ("scale", "f32"), ("label", "string")),
        ),
        node_def(
            "NoParam",
            method("compute", "compute", port("out", "write", "scalar", "F64")),
        ),
    )

    for ok_val in (F32_MAX, -F32_MAX, "Infinity", "-Infinity", "NaN", float("inf")):
        g = Graph()
        g.add_node(NodeCall(definition="F32Node", params=ok_val))
        validate_graph(snapshot_from_graph(g), reg)

    # Missing params diagnostic uses "requires params"
    g_missing = Graph()
    g_missing.add_node(NodeCall(definition="F32Node"))
    with pytest.raises(GraphValidationError, match="requires params"):
        validate_graph(snapshot_from_graph(g_missing), reg)

    # Unexpected params diagnostic uses "does not accept params"
    g_extra = Graph()
    g_extra.add_node(NodeCall(definition="NoParam", params=1.0))
    with pytest.raises(GraphValidationError, match="does not accept params"):
        validate_graph(snapshot_from_graph(g_extra), reg)

    # Struct param nested f32 overflow + missing field + extra field
    for bad_struct, match in (
        (DecodedParamStruct((("scale", 1e100), ("label", "ok"))), "overflows f32"),
        (DecodedParamStruct((("scale", 1.0),)), "missing required struct field 'label'"),
        (DecodedParamStruct((("scale", 1.0), ("label", "ok"), ("bogus", 1))), "unexpected"),
    ):
        gs = Graph()
        gs.add_node(NodeCall(definition="StructNode", params=bad_struct))
        with pytest.raises(GraphValidationError, match=match):
            validate_graph(snapshot_from_graph(gs), reg)


def test_ptrdiff_max_struct_sizing_dag_and_deep_chain() -> None:
    # 1. F64 (1 << 61,) needs 2^64 bytes > PTRDIFF_MAX
    base_reg = make_registry()
    g_big = Graph()
    g_big.declare_tensor_external("huge", "F64", (1 << 61,))
    with pytest.raises(GraphValidationError, match="PTRDIFF_MAX"):
        validate_graph(snapshot_from_graph(g_big), base_reg)

    # 2. Struct named "Timestamp" with two F64 fields has 16-byte lower bound (not 8!)
    ts_reg = make_registry(
        extra_types=(
            type_spec(
                "Timestamp",
                cpp_type="app::Timestamp",
                kind="struct",
                fields=(("sec", "F64"), ("nsec", "F64")),
            ),
            type_spec("Opaque", cpp_type="app::Opaque", kind="opaque"),
        )
    )
    g_ts = Graph()
    g_ts.declare_tensor_external("ts", "Timestamp", (1 << 59,))
    with pytest.raises(GraphValidationError, match="PTRDIFF_MAX"):
        validate_graph(snapshot_from_graph(g_ts), ts_reg)

    # Opaque type defers sizeof(T) check to backend C++ (passes element limit)
    g_op = Graph()
    g_op.declare_tensor_external("op", "Opaque", (1 << 59,))
    validate_graph(snapshot_from_graph(g_op), ts_reg)

    # 3. 36-level shared-child DAG T_0..T_35 (would be 2^35 recursive calls if not memoized)
    dag_types = [type_spec("T0", cpp_type="app::T0", kind="struct", fields=(("v", "F64"),))]
    for i in range(1, 36):
        dag_types.append(
            type_spec(
                f"T{i}",
                cpp_type=f"app::T{i}",
                kind="struct",
                fields=(("a", f"T{i - 1}"), ("b", f"T{i - 1}")),
            )
        )
    dag_reg = make_registry(extra_types=tuple(dag_types))
    g_dag = Graph()
    g_dag.declare_tensor_external("d", "T35", (1,))
    validate_graph(snapshot_from_graph(g_dag), dag_reg)

    # 4. 1,500-deep struct chain (exceeds Python default recursion limit)
    chain_types = [type_spec("C0", cpp_type="app::C0", kind="struct", fields=(("v", "F64"),))]
    for i in range(1, 1500):
        chain_types.append(
            type_spec(
                f"C{i}", cpp_type=f"app::C{i}", kind="struct", fields=(("inner", f"C{i - 1}"),)
            )
        )
    chain_reg = make_registry(extra_types=tuple(chain_types))
    g_chain = Graph()
    g_chain.declare_tensor_external("c", "C1499", (1,))
    validate_graph(snapshot_from_graph(g_chain), chain_reg)


def test_dual_handler_dce_prunes_unwired_handler_inputs_and_restores_when_wired() -> None:
    reg = make_registry(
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
        node_def(
            "DualHandler",
            method(
                "compute",
                "compute",
                port("cfg_c", "read", "scalar", "F64"),
                port("out", "write", "scalar", "F64"),
                is_static=False,
            ),
            method(
                "event",
                "on_a",
                port("ev_a", "read", "event_payload", "Unit"),
                port("cfg_a", "read", "scalar", "F64"),
                port("out", "write", "scalar", "F64"),
                is_static=False,
            ),
            method(
                "event",
                "on_b",
                port("ev_b", "read", "event_payload", "Unit"),
                port("out", "write", "scalar", "F64"),
                is_static=False,
            ),
            has_state=True,
        ),
    )

    # Unwired ev_a: cfg_a is still validated pre-DCE, but Add is eliminated by DCE!
    g = Graph()
    g.declare_scalar_external("x", "F64")
    g.declare_scalar_external("y", "F64")
    g.declare_scalar_external("tick", "Unit")
    add_id = g.add_node(
        NodeCall(definition="Add", inputs=(("a", ExternalRef("x")), ("b", ExternalRef("x"))))
    )
    dh_id = g.add_node(
        NodeCall(
            definition="DualHandler",
            inputs=(("cfg_c", ExternalRef("y")), ("cfg_a", OutputRef(add_id, "output"))),
        )
    )
    g.add_output_ref("out", OutputRef(dh_id, "out"), type_name="F64")

    validated = validate_graph(snapshot_from_graph(g), reg)
    compacted = eliminate_dead_nodes(validated)
    assert compacted.new_to_old == (dh_id,)
    surviving = compacted.snapshot.nodes[0]
    assert isinstance(surviving, NodeCall)
    assert surviving.inputs == (("cfg_c", ExternalRef("y")),)
    validate_graph(compacted.snapshot, reg)

    # Wiring ev_a brings Add back!
    g_wired = Graph()
    g_wired.declare_scalar_external("x", "F64")
    g_wired.declare_scalar_external("y", "F64")
    g_wired.declare_scalar_external("tick", "Unit")
    add2 = g_wired.add_node(
        NodeCall(definition="Add", inputs=(("a", ExternalRef("x")), ("b", ExternalRef("x"))))
    )
    dh2 = g_wired.add_node(
        NodeCall(
            definition="DualHandler",
            inputs=(("cfg_c", ExternalRef("y")), ("cfg_a", OutputRef(add2, "output"))),
            events=(("ev_a", EventRef(ExternalRef("tick"), ExternalRef("tick"))),),
        )
    )
    g_wired.add_output_ref("out", OutputRef(dh2, "out"), type_name="F64")
    comp2 = eliminate_dead_nodes(validate_graph(snapshot_from_graph(g_wired), reg))
    assert comp2.new_to_old == (add2, dh2)


def test_field_access_chaining_transparent_tensors_always_live_and_error_cases() -> None:
    reg = load_registry(BASIC_REGISTRY_PATH)
    g = Graph()
    g.declare_scalar_external("bbo", "BBO")
    g.declare_tensor_external("mat", "F64", (2, 3))
    bid_id = g.add_node(
        FieldAccess(source=ExternalRef("bbo"), field_name="bid", field_type="Level")
    )
    px_id = g.add_node(
        FieldAccess(source=OutputRef(bid_id, "field"), field_name="price", field_type="F64")
    )
    idx_id = g.add_node(
        TensorIndex(
            source=TensorSpec(ExternalRef("mat"), (2, 3)), indices=(0, 1), element_type="F64"
        )
    )
    gath_id = g.add_node(
        TensorGather(
            sources=(OutputRef(px_id, "field"), OutputRef(idx_id, "element")),
            shape=(2,),
            element_type="F64",
        )
    )
    sl_id = g.add_node(
        TensorSlice(
            source=TensorSpec(ExternalRef("mat"), (2, 3)),
            dims=(DimIndex(1), DimRange(0, 2, 1)),
            output_shape=(2,),
            element_type="F64",
        )
    )
    rs_id = g.add_node(
        TensorReshape(
            source=TensorSpec(OutputRef(sl_id, "value"), (2,)), shape=(1, 2), element_type="F64"
        )
    )
    tr_id = g.add_node(
        TensorTranspose(
            source=TensorSpec(OutputRef(rs_id, "value"), (1, 2)),
            axes=(1, 0),
            output_shape=(2, 1),
            element_type="F64",
        )
    )
    g.add_output_ref("gath", OutputRef(gath_id, "value"), type_name="F64", shape=(2,))
    g.add_output_ref("tr", OutputRef(tr_id, "value"), type_name="F64", shape=(2, 1))

    validated = validate_graph(snapshot_from_graph(g), reg)
    assert validated.field_resolutions[px_id] == FieldResolution(
        base=ExternalRef("bbo"), field_path=("bid", "price"), resolved_type="F64"
    )
    assert validated.node_output_types[(tr_id, "value")] == ValueTypeInfo("F64", (2, 1))

    # Unsupported map_variant rejected pre-DCE even when node is dead
    g_map = Graph()
    g_map.declare_scalar_external("x", "F64")
    g_map.add_node(
        NodeCall(
            definition="Add",
            inputs=(("a", ExternalRef("x")), ("b", ExternalRef("x"))),
            map_variant="unary",
        )
    )
    with pytest.raises(GraphValidationError, match="map_variant"):
        validate_graph(snapshot_from_graph(g_map), reg)

    # Cycle rejected pre-DCE
    cycle_snap = GraphSnapshot(
        externals=(ExternalDecl("x", "F64"),),
        nodes=(
            NodeCall(
                definition="Add",
                inputs=(("a", OutputRef(1, "output")), ("b", ExternalRef("x"))),
            ),
            NodeCall(
                definition="Add",
                inputs=(("a", OutputRef(0, "output")), ("b", ExternalRef("x"))),
            ),
        ),
        tags=(frozenset(), frozenset()),
        unique_names=((), ()),
        outputs=(OutputDecl("y", OutputRef(0, "output"), "F64"),),
        trigger_groups=(),
    )
    with pytest.raises(GraphValidationError, match="cycle detected"):
        validate_graph(cycle_snap, reg)

    # always_live and extra_roots retain nodes without outputs
    al_reg = make_registry(
        node_def(
            "Sink",
            method("compute", "compute", port("x", "read", "scalar", "F64")),
            always_live=True,
        ),
        node_def("Dead", method("compute", "compute", port("out", "write", "scalar", "F64"))),
    )
    g_al = Graph()
    g_al.declare_scalar_external("x", "F64")
    s_id = g_al.add_node(NodeCall(definition="Sink", inputs=(("x", ExternalRef("x")),)))
    d_id = g_al.add_node(NodeCall(definition="Dead"))
    val_al = validate_graph(snapshot_from_graph(g_al), al_reg)
    assert eliminate_dead_nodes(val_al).new_to_old == (s_id,)
    assert eliminate_dead_nodes(val_al, extra_roots=(d_id,)).new_to_old == (s_id, d_id)
