"""Tests for pre-DCE concrete graph validation, FieldAccess resolution, and DCE pruning."""

from __future__ import annotations

from pathlib import Path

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
    ValidatedGraph,
    ValueTypeInfo,
    eliminate_dead_nodes,
    load_graph_json,
    load_registry,
    prepare_graph,
    snapshot_from_graph,
    validate_graph,
)
from tapeout.registry import NodeSpec, NttpParamSpec, PortSpec, StructuralScalar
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


def test_real_generated_constant_counter_add_validate_and_prune_live_and_wire(
    tmp_path: Path,
) -> None:
    m = import_generated_basic_module(tmp_path, "_tapeout_prep_val_basic")
    reg = load_registry(BASIC_REGISTRY_PATH)

    with Graph() as g:
        px = m.F64.external("px")
        tick = m.Unit.external("tick")
        # Dead predecessors dropped by DCE; surviving node IDs MUST stay identical to pre-DCE.
        dead_add = m.Add(a=px, b=px).unique_name("dead_add")
        dead_const = m.Constant(m.ConstantInit(value=99.0)).unique_name("dead_const")
        const_cfg = m.ConstantInit(value=42.5)
        c = m.Constant(const_cfg).unique_name("live_const")
        cnt = m.Counter(trigger=tick, new_value=px, initial=3.5)
        total = m.Add(a=c, b=cnt)
        g.add_output("total", total)

    dead_add_id = dead_add.ref.node_id
    dead_const_id = dead_const.ref.node_id
    c_id = c.ref.node_id
    cnt_id = cnt.ref.node_id
    total_id = total.ref.node_id
    assert (dead_add_id, dead_const_id, c_id, cnt_id, total_id) == (0, 1, 2, 3, 4)

    for is_wire, snap in (
        (False, snapshot_from_graph(g)),
        (True, load_graph_json(g.to_json())),
    ):
        validated = validate_graph(snap, reg)
        pruned = eliminate_dead_nodes(validated)
        assert isinstance(pruned, ValidatedGraph)
        pruned_snap = pruned.snapshot

        assert tuple(pruned_snap.nodes) == (c_id, cnt_id, total_id)
        assert dead_add_id not in pruned_snap.nodes
        assert dead_const_id not in pruned_snap.nodes
        assert pruned_snap.dead_params == frozenset({dead_const_id})
        assert dict(pruned_snap.unique_names) == {
            dead_const_id: ("dead_const",),
            c_id: ("live_const",),
            cnt_id: (),
            total_id: (),
        }
        assert pruned_snap.outputs == snap.outputs

        # Surviving nodes are untouched (same objects, never rewritten by DCE).
        for nid in (c_id, cnt_id, total_id):
            assert pruned_snap.nodes[nid] is snap.nodes[nid]

        c_node = pruned_snap.nodes[c_id]
        cnt_node = pruned_snap.nodes[cnt_id]
        add_node = pruned_snap.nodes[total_id]
        assert isinstance(c_node, NodeCall)
        assert isinstance(cnt_node, NodeCall)
        assert isinstance(add_node, NodeCall)
        assert dict(add_node.inputs) == {
            "a": OutputRef(c_id, "output"),
            "b": OutputRef(cnt_id, "value"),
        }
        assert cnt_node.params == 3.5
        assert add_node.params is None
        if is_wire:
            assert c_node.params == DecodedParamStruct(fields=(("value", 42.5),))
        else:
            assert c_node.params == const_cfg
            assert type(c_node.params) is m.ConstantInit

        # Post-DCE GraphSnapshot revalidates directly via validate_graph!
        revalidated = validate_graph(pruned_snap, reg)
        assert revalidated.node_output_types == pruned.node_output_types


def test_live_malformed_event_bindings_rejected_pre_dce() -> None:
    x = ExternalRef("x")
    with pytest.raises(TypeError, match="event port 'log' on 'EventLogger' requires an EventRef"):
        NodeCall("EventLogger", events=(("log", x),))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="EventTensorSpec.ref requires an EventRef"):
        EventTensorSpec(x, (4,))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="event port 'ev' on 'TensorLogger'"):
        NodeCall(
            "TensorLogger",
            tensor_events=(("ev", TensorSpec(x, (4,))),),  # type: ignore[arg-type]
        )


def test_dead_tensor_event_must_match_its_data_producer_live_and_wire() -> None:
    reg = make_registry(
        node_def(
            "Sample",
            method(
                "event",
                "on_sample",
                port("xs", "read", "event_tensor_payload", "F64", dims=(2,)),
                port("out", "write", "scalar", "F64"),
            ),
        )
    )
    g = Graph()
    g.declare_scalar_external("tick", "Unit")
    g.declare_tensor_external("values", "F64", (3,))
    sample = EventRef(ExternalRef("tick"), ExternalRef("values"))
    # The claimed shape fits the port, but not the payload. Nothing reads this call.
    nid = g.add_node(NodeCall("Sample", tensor_events=(("xs", EventTensorSpec(sample, (2,))),)))
    for graph in (g, load_graph_json(g.to_json())):
        with pytest.raises(
            GraphValidationError, match=r"wired shape \(2,\) does not match source shape \(3,\)"
        ) as err:
            prepare_graph(graph, reg)
        assert (err.value.node_id, err.value.port) == (nid, "xs")


def test_aggregate_tensor_members_determine_output_shape_live_and_wire() -> None:
    reg = make_registry(
        NodeSpec(
            name="Sum",
            cpp_type="app::Sum",
            nttp_params=(NttpParamSpec(name="n", type="u64", cpp_type="std::size_t"),),
            methods=(
                method(
                    "compute",
                    "compute",
                    PortSpec(
                        name="xs", access="read", kind="aggregate_tensor", type="F64", dims=("n",)
                    ),
                    PortSpec(name="out", access="write", kind="tensor", type="F64", dims=("n",)),
                ),
            ),
        )
    )

    def graph_with_last_member(size: int) -> tuple[Graph, int]:
        g = Graph()
        g.declare_tensor_external("a", "F64", (3,))
        g.declare_tensor_external("b", "F64", (size,))
        members = (TensorSpec(ExternalRef("a"), (3,)), TensorSpec(ExternalRef("b"), (size,)))
        nid = g.add_node(NodeCall("Sum", aggregate_tensor_inputs=(("xs", members),)))
        g.add_output_ref("total", OutputRef(nid, "out"), type_name="F64", shape=(3,))
        return g, nid

    valid, nid = graph_with_last_member(3)
    for graph in (valid, load_graph_json(valid.to_json())):
        result = prepare_graph(graph, reg).validated
        assert result.resolved_nttp_args[nid] == {"n": StructuralScalar("u64", 3)}
        assert result.node_output_types[nid, "out"] == ValueTypeInfo("F64", (3,))

    invalid, _ = graph_with_last_member(4)
    for graph in (invalid, load_graph_json(invalid.to_json())):
        with pytest.raises(
            GraphValidationError,
            match=r"conflicting bindings for template parameter 'n'.*port 'xs'\[1\] dims\[0\]",
        ):
            prepare_graph(graph, reg)


@pytest.mark.parametrize("dims", [(None, "k"), ("k", None)])
def test_empty_list_length_cannot_bind_zero_matrix_axis(dims: tuple[str | None, ...]) -> None:
    weights = PortSpec(
        name="weights", access="read", kind="aggregate_scalar", type="F64", length="k"
    )
    blocks = PortSpec(
        name="blocks", access="read", kind="aggregate_tensor", type="F64", dims=dims
    )
    registry = make_registry(NodeSpec(
        name="Weighted", cpp_type="Weighted", has_state=False,
        nttp_params=(NttpParamSpec(name="k", type="u64", cpp_type="std::size_t"),),
        methods=(method("compute", "compute", weights, blocks),),
    ))
    graph = Graph()
    graph.add_node(NodeCall(
        "Weighted", aggregate_inputs=(("weights", ()),), aggregate_tensor_inputs=(("blocks", ()),)
    ))
    with pytest.raises(GraphValidationError, match="blocks.*invalid dimension 0"):
        prepare_graph(graph, registry)


def test_scalar_aggregate_reports_tensor_member_before_unifying_later_types() -> None:
    reg = make_registry(
        node_def(
            "Sum",
            method(
                "compute",
                "compute",
                port("xs", "read", "aggregate_scalar", "F64"),
                port("out", "write", "scalar", "F64"),
            ),
        )
    )
    g = Graph()
    g.declare_scalar_external("a", "F64")
    g.declare_tensor_external("b", "F64", (3,))
    g.declare_scalar_external("c", "I64")
    members = (ExternalRef("a"), ExternalRef("b"), ExternalRef("c"))
    g.add_node(NodeCall("Sum", aggregate_inputs=(("xs", members),)))
    with pytest.raises(GraphValidationError, match=r"port 'xs'\[1\].*cannot read tensor"):
        prepare_graph(g, reg)


def test_output_only_event_keeps_both_producers_live() -> None:
    reg = load_registry(BASIC_REGISTRY_PATH)
    g = Graph()
    g.declare_scalar_external("x", "F64")
    x = ExternalRef("x")
    trigger = g.add_node(NodeCall("Pulse", inputs=(("input", x),)))
    data = g.add_node(NodeCall("Add", inputs=(("a", x), ("b", x))))
    pair = EventRef(OutputRef(trigger, "pulse"), OutputRef(data, "output"))
    g.add_output_ref("sample", pair, type_name="F64")
    for snapshot in (snapshot_from_graph(g), load_graph_json(g.to_json())):
        live = eliminate_dead_nodes(validate_graph(snapshot, reg)).snapshot
        assert set(live.nodes) == {trigger, data}
        assert live.outputs[0].ref == pair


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
    g2.declare_scalar_external("tick", "Unit")
    nid2 = g2.add_node(
        NodeCall(
            definition="SharedCleanup",
            events=(("ev", EventRef(ExternalRef("tick"), ExternalRef("tick"))),),
        )
    )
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


def test_params_are_opaque_json_descriptors_checked_only_for_presence() -> None:
    reg = make_registry(
        node_def(
            "ScalarParamNode",
            method("init", "init", port("p", "read", "param", "f32")),
            params=scalar_params("f32"),
        ),
        node_def(
            "StructParamNode",
            method("init", "init", port("cfg", "read", "param", "struct")),
            params=struct_params("app::Cfg", ("scale", "f32"), ("label", "string")),
        ),
        node_def(
            "NoParam",
            method("compute", "compute", port("out", "write", "scalar", "F64")),
        ),
    )

    # Open JSON / opaque param payloads pass through prep untouched for C++ runtime JSON decoding.
    for payload in (
        1.5,
        "Infinity",
        DecodedParamStruct((("scale", 2.0), ("extra_nested", (("k", (1, 2, 3)),)))),
    ):
        g = Graph()
        g.add_node(NodeCall(definition="StructParamNode", params=payload))
        validated = validate_graph(snapshot_from_graph(g), reg)
        node = validated.snapshot.nodes[0]
        assert isinstance(node, NodeCall)
        assert node.params == payload

    # Missing params diagnostic uses "requires params"
    g_missing = Graph()
    nid_missing = g_missing.add_node(NodeCall(definition="ScalarParamNode"))
    with pytest.raises(GraphValidationError, match="requires params") as exc_missing:
        validate_graph(snapshot_from_graph(g_missing), reg)
    assert exc_missing.value.node_id == nid_missing

    # Unexpected params diagnostic uses "does not accept params"
    g_extra = Graph()
    nid_extra = g_extra.add_node(NodeCall(definition="NoParam", params=1.0))
    with pytest.raises(GraphValidationError, match="does not accept params") as exc_extra:
        validate_graph(snapshot_from_graph(g_extra), reg)
    assert exc_extra.value.node_id == nid_extra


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


def test_dual_handler_requires_all_event_ports_and_dce_never_mutates_nodes() -> None:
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

    # Omitting any declared event port is rejected at validation time (no unwired handlers).
    g_missing = Graph()
    g_missing.declare_scalar_external("x", "F64")
    g_missing.declare_scalar_external("y", "F64")
    g_missing.declare_scalar_external("tick", "Unit")
    add_missing = g_missing.add_node(
        NodeCall(definition="Add", inputs=(("a", ExternalRef("x")), ("b", ExternalRef("x"))))
    )
    dh_missing = g_missing.add_node(
        NodeCall(
            definition="DualHandler",
            inputs=(("cfg_c", ExternalRef("y")), ("cfg_a", OutputRef(add_missing, "output"))),
            events=(("ev_a", EventRef(ExternalRef("tick"), ExternalRef("tick"))),),
        )
    )
    g_missing.add_output_ref("out", OutputRef(dh_missing, "out"), type_name="F64")
    with pytest.raises(GraphValidationError, match="missing required read port 'ev_b'"):
        validate_graph(snapshot_from_graph(g_missing), reg)

    # Fully wired node keeps inputs untouched through DCE while unrelated dead nodes are dropped.
    g_wired = Graph()
    g_wired.declare_scalar_external("x", "F64")
    g_wired.declare_scalar_external("y", "F64")
    g_wired.declare_scalar_external("tick_a", "Unit")
    g_wired.declare_scalar_external("tick_b", "Unit")
    dead_add = g_wired.add_node(
        NodeCall(definition="Add", inputs=(("a", ExternalRef("y")), ("b", ExternalRef("y"))))
    )
    live_add = g_wired.add_node(
        NodeCall(definition="Add", inputs=(("a", ExternalRef("x")), ("b", ExternalRef("x"))))
    )
    dh = g_wired.add_node(
        NodeCall(
            definition="DualHandler",
            inputs=(("cfg_c", ExternalRef("y")), ("cfg_a", OutputRef(live_add, "output"))),
            events=(
                ("ev_a", EventRef(ExternalRef("tick_a"), ExternalRef("tick_a"))),
                ("ev_b", EventRef(ExternalRef("tick_b"), ExternalRef("tick_b"))),
            ),
        )
    )
    g_wired.add_output_ref("out", OutputRef(dh, "out"), type_name="F64")
    pre = validate_graph(snapshot_from_graph(g_wired), reg)
    post = eliminate_dead_nodes(pre)
    assert dead_add not in post.snapshot.nodes
    assert tuple(post.snapshot.nodes) == (live_add, dh)
    assert post.snapshot.nodes[dh] is pre.snapshot.nodes[dh]
    validate_graph(post.snapshot, reg)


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
        nodes={
            0: NodeCall(
                definition="Add",
                inputs=(("a", OutputRef(1, "output")), ("b", ExternalRef("x"))),
            ),
            1: NodeCall(
                definition="Add",
                inputs=(("a", OutputRef(0, "output")), ("b", ExternalRef("x"))),
            ),
        },
        tags={0: frozenset(), 1: frozenset()},
        unique_names={0: (), 1: ()},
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
    assert tuple(eliminate_dead_nodes(val_al).snapshot.nodes) == (s_id,)
    assert tuple(eliminate_dead_nodes(val_al, extra_roots=(d_id,)).snapshot.nodes) == (s_id, d_id)
