"""Tests for pre-DCE graph validation, FieldAccess resolution, and visibility-root DCE."""

from __future__ import annotations

import copy
from typing import Any

import pytest

from tapeout.ir import (
    DimIndex,
    DimRange,
    EventRef,
    EventTensorSpec,
    ExternalDecl,
    ExternalRef,
    FieldAccess,
    Graph,
    NodeCall,
    OutputDecl,
    OutputRef,
    TensorGather,
    TensorIndex,
    TensorReshape,
    TensorSlice,
    TensorSpec,
    TensorTranspose,
    encode_wire_json,
)
from tapeout.prep import (
    FieldResolution,
    GraphPrepError,
    GraphSnapshot,
    GraphValidationError,
    NodeRegistry,
    RegistryError,
    ValueTypeInfo,
    eliminate_dead_nodes,
    load_graph_dict,
    load_graph_json,
    load_registry,
    snapshot_from_graph,
    validate_graph,
)

from .test_registry_and_snapshot import BASIC_REGISTRY_V2


def _make_extended_registry() -> NodeRegistry:
    raw: dict[str, Any] = copy.deepcopy(BASIC_REGISTRY_V2)
    raw["nodes"].extend(
        [
            {
                "name": "BBOProducer",
                "cpp_type": "tapeout_test::BBOProducer",
                "has_state": False,
                "methods": [
                    {
                        "kind": "compute",
                        "name": "compute",
                        "static": True,
                        "ports": [
                            {"name": "bbo", "access": "write", "kind": "scalar", "type": "BBO"}
                        ],
                    }
                ],
            },
            {
                "name": "AlwaysLiveSink",
                "cpp_type": "tapeout_test::AlwaysLiveSink",
                "has_state": True,
                "always_live": True,
                "methods": [
                    {
                        "kind": "compute",
                        "name": "compute",
                        "static": True,
                        "ports": [
                            {"name": "x", "access": "read", "kind": "scalar", "type": "F64"}
                        ],
                    }
                ],
            },
            {
                "name": "VecSum",
                "cpp_type": "tapeout_test::VecSum",
                "has_state": False,
                "methods": [
                    {
                        "kind": "compute",
                        "name": "compute",
                        "static": True,
                        "ports": [
                            {
                                "name": "v",
                                "access": "read",
                                "kind": "tensor",
                                "type": "F64",
                                "ndim": 1,
                                "dims": [4],
                            },
                            {"name": "out", "access": "write", "kind": "scalar", "type": "F64"},
                        ],
                    }
                ],
            },
            {
                "name": "MatConsumer",
                "cpp_type": "tapeout_test::MatConsumer",
                "has_state": False,
                "methods": [
                    {
                        "kind": "event",
                        "name": "on_mat",
                        "static": False,
                        "event_port": "ev",
                        "ports": [
                            {
                                "name": "ev",
                                "access": "read",
                                "kind": "tensor_event",
                                "type": "F64",
                                "ndim": 2,
                                "dims": [None, 2],
                            },
                            {
                                "name": "scalars",
                                "access": "read",
                                "kind": "aggregate",
                                "type": "F64",
                            },
                            {
                                "name": "mats",
                                "access": "read",
                                "kind": "aggregate_tensor",
                                "type": "F64",
                                "ndim": 2,
                                "dims": [3, 2],
                            },
                            {
                                "name": "out",
                                "access": "write",
                                "kind": "tensor",
                                "type": "F64",
                                "ndim": 1,
                                "dims": [2],
                            },
                        ],
                    }
                ],
            },
            {
                "name": "DynTensorOut",
                "cpp_type": "tapeout_test::DynTensorOut",
                "has_state": False,
                "methods": [
                    {
                        "kind": "compute",
                        "name": "compute",
                        "static": True,
                        "ports": [
                            {"name": "x", "access": "read", "kind": "scalar", "type": "F64"},
                            {
                                "name": "out",
                                "access": "write",
                                "kind": "tensor",
                                "type": "F64",
                                "ndim": 1,
                            },
                        ],
                    }
                ],
            },
        ]
    )
    return load_registry(raw)


def test_registry_raises_registry_error() -> None:
    with pytest.raises(RegistryError, match="schema_version"):
        load_registry({"schema_version": 99, "types": [], "nodes": []})


def test_pre_dce_catches_dead_broken_field_access_and_node_call() -> None:
    reg = _make_extended_registry()

    # Dead FieldAccess on non-struct F64 is NOT wired to any output, must still fail pre-DCE!
    g = Graph()
    g.declare_scalar_external("x", "F64")
    x = ExternalRef("x")
    live_id = g.add_node(NodeCall(definition="Add", inputs=(("a", x), ("b", x))))
    dead_fa = g.add_node(FieldAccess(source=x, field_name="price", field_type="F64"))
    g.add_output_ref("sum", OutputRef(live_id, "output"), type_name="F64")

    with pytest.raises(GraphValidationError, match="not a registered struct") as exc_info:
        validate_graph(snapshot_from_graph(g), reg)
    assert exc_info.value.node_id == dead_fa

    # Dead NodeCall with wrong port type must fail pre-DCE!
    g2 = Graph()
    g2.declare_scalar_external("x", "F64")
    g2.declare_scalar_external("bbo", "BBO")
    live2 = g2.add_node(NodeCall(definition="Add", inputs=(("a", x), ("b", x))))
    dead_bad = g2.add_node(
        NodeCall(definition="Add", inputs=(("a", ExternalRef("bbo")), ("b", x)))
    )
    g2.add_output_ref("sum", OutputRef(live2, "output"), type_name="F64")

    with pytest.raises(GraphValidationError, match="expects type 'F64'") as exc_info2:
        validate_graph(snapshot_from_graph(g2), reg)
    assert exc_info2.value.node_id == dead_bad
    assert exc_info2.value.port == "a"


def test_external_metadata_and_trigger_group_validation() -> None:
    reg = _make_extended_registry()

    # Unknown external type
    g_unknown = Graph()
    g_unknown.declare_scalar_external("x", "MissingType")
    with pytest.raises(GraphValidationError, match="unknown type"):
        validate_graph(snapshot_from_graph(g_unknown), reg)

    # Huge external tensor exceeding 2**62 elements
    huge_ext = ExternalDecl("huge", "F64", shape=(1 << 32, 1 << 31))
    snap_huge = GraphSnapshot(
        externals=(huge_ext,),
        externals_by_name={"huge": huge_ext},
        nodes=(),
        tags=(),
        unique_names=(),
        outputs=(),
        trigger_groups=(),
    )
    with pytest.raises(GraphValidationError, match="maximum element count"):
        validate_graph(snap_huge, reg)

    # Duplicate unique names across nodes
    ext_x = ExternalDecl("x", "F64")
    n0 = NodeCall(definition="Add", inputs=(("a", ExternalRef("x")), ("b", ExternalRef("x"))))
    snap_dup_uname = GraphSnapshot(
        externals=(ext_x,),
        externals_by_name={"x": ext_x},
        nodes=(n0, n0),
        tags=(frozenset(), frozenset()),
        unique_names=(("dup",), ("dup",)),
        outputs=(),
        trigger_groups=(),
    )
    with pytest.raises(GraphValidationError, match="duplicate unique_name"):
        validate_graph(snap_dup_uname, reg)

    # Reserved trigger group names ("all" and "__timer__*" prefix)
    for bad_name in ("all", "__timer__1s"):
        snap_tg = GraphSnapshot(
            externals=(ext_x,),
            externals_by_name={"x": ext_x},
            nodes=(),
            tags=(),
            unique_names=(),
            outputs=(),
            trigger_groups=((bad_name, ("x",)),),
        )
        with pytest.raises(GraphValidationError, match="reserved"):
            validate_graph(snap_tg, reg)

    # Unknown external in trigger group & empty group & duplicate external
    for bad_groups in (
        (("g1", ("missing",)),),
        (("g1", ()),),
        (("g1", ("x", "x")),),
    ):
        snap_tg2 = GraphSnapshot(
            externals=(ext_x,),
            externals_by_name={"x": ext_x},
            nodes=(),
            tags=(),
            unique_names=(),
            outputs=(),
            trigger_groups=bad_groups,
        )
        with pytest.raises(GraphValidationError):
            validate_graph(snap_tg2, reg)


def test_cycle_self_loop_and_deep_chain_iterative_dfs() -> None:
    reg = _make_extended_registry()
    ext_x = ExternalDecl("x", "F64")

    # Self-loop
    self_loop = GraphSnapshot(
        externals=(ext_x,),
        externals_by_name={"x": ext_x},
        nodes=(
            NodeCall(
                definition="Add",
                inputs=(("a", OutputRef(0, "output")), ("b", ExternalRef("x"))),
            ),
        ),
        tags=(frozenset(),),
        unique_names=((),),
        outputs=(),
        trigger_groups=(),
    )
    with pytest.raises(GraphValidationError, match="self-loop"):
        validate_graph(self_loop, reg)

    # 2-node cycle via EventRef.trigger
    cycle_snap = GraphSnapshot(
        externals=(ext_x,),
        externals_by_name={"x": ext_x},
        nodes=(
            NodeCall(
                definition="ThresholdAlert",
                inputs=(("threshold", ExternalRef("x")), ("value", OutputRef(1, "last"))),
            ),
            NodeCall(
                definition="EventLogger",
                events=(
                    (
                        "log",
                        EventRef(
                            trigger=OutputRef(0, "alert"),
                            data=OutputRef(0, "alert"),
                        ),
                    ),
                ),
            ),
        ),
        tags=(frozenset(), frozenset()),
        unique_names=((), ()),
        outputs=(),
        trigger_groups=(),
    )
    with pytest.raises(GraphValidationError, match="cycle"):
        validate_graph(cycle_snap, reg)

    # Deep chain of 3,000 nodes: must NOT hit Python RecursionError in validation or DCE!
    depth = 3000
    g = Graph()
    g.declare_scalar_external("x", "F64")
    prev: OutputRef | ExternalRef = ExternalRef("x")
    for _ in range(depth):
        nid = g.add_node(NodeCall(definition="Add", inputs=(("a", prev), ("b", ExternalRef("x")))))
        prev = OutputRef(nid, "output")
    assert isinstance(prev, OutputRef)
    g.add_output_ref("final", prev, type_name="F64")

    validated = validate_graph(snapshot_from_graph(g), reg)
    assert validated.node_output_types[(depth - 1, "output")] == ValueTypeInfo("F64", None)
    compacted = eliminate_dead_nodes(validated)
    assert len(compacted.snapshot.nodes) == depth


def test_node_call_bucket_params_event_trigger_and_tensor_constraints() -> None:
    reg = _make_extended_registry()

    # Missing params_json on Constant
    g_no_params = Graph()
    g_no_params.add_node(NodeCall(definition="Constant"))
    with pytest.raises(GraphValidationError, match="requires params_json"):
        validate_graph(snapshot_from_graph(g_no_params), reg)

    # Unexpected params_json on Add
    g_extra_params = Graph()
    g_extra_params.declare_scalar_external("x", "F64")
    g_extra_params.add_node(
        NodeCall(
            definition="Add",
            inputs=(("a", ExternalRef("x")), ("b", ExternalRef("x"))),
            params_json=encode_wire_json(1.0),
        )
    )
    with pytest.raises(GraphValidationError, match="does not accept params_json"):
        validate_graph(snapshot_from_graph(g_extra_params), reg)

    # Missing required scalar read port
    g_missing = Graph()
    g_missing.declare_scalar_external("x", "F64")
    g_missing.add_node(NodeCall(definition="Add", inputs=(("a", ExternalRef("x")),)))
    with pytest.raises(GraphValidationError, match="missing required read port 'b'"):
        validate_graph(snapshot_from_graph(g_missing), reg)

    # Wrong bucket (scalar port wired in tensor_inputs)
    g_bucket = Graph()
    g_bucket.declare_tensor_external("v", "F64", (4,))
    g_bucket.add_node(
        NodeCall(
            definition="Add",
            tensor_inputs=(("a", TensorSpec(ExternalRef("v"), (4,))),),
        )
    )
    with pytest.raises(GraphValidationError, match="cannot wire in tensor_inputs"):
        validate_graph(snapshot_from_graph(g_bucket), reg)

    # EventRef.trigger pointing to non-event output port (Add.output)
    g_bad_trig = Graph()
    g_bad_trig.declare_scalar_external("x", "F64")
    add_id = g_bad_trig.add_node(
        NodeCall(definition="Add", inputs=(("a", ExternalRef("x")), ("b", ExternalRef("x"))))
    )
    g_bad_trig.add_node(
        NodeCall(
            definition="EventLogger",
            events=(("log", EventRef(trigger=OutputRef(add_id, "output"), data=ExternalRef("x"))),),
        )
    )
    with pytest.raises(GraphValidationError, match="not an event write port"):
        validate_graph(snapshot_from_graph(g_bad_trig), reg)

    # Tensor dims constraint mismatch on VecSum (expects dims=[4], gets [3])
    g_dims = Graph()
    g_dims.declare_tensor_external("v3", "F64", (3,))
    g_dims.add_node(
        NodeCall(definition="VecSum", tensor_inputs=(("v", TensorSpec(ExternalRef("v3"), (3,))),))
    )
    with pytest.raises(GraphValidationError, match="dim\\[0\\] == 4"):
        validate_graph(snapshot_from_graph(g_dims), reg)

    # Empty aggregate rejected
    g_empty_agg = Graph()
    g_empty_agg.declare_tensor_external("m", "F64", (3, 2))
    m_ref = ExternalRef("m")
    g_empty_agg.add_node(
        NodeCall(
            definition="MatConsumer",
            tensor_events=(("ev", EventTensorSpec(EventRef(m_ref, m_ref), (3, 2))),),
            aggregate_inputs=(("scalars", ()),),
            aggregate_tensor_inputs=(("mats", (TensorSpec(m_ref, (3, 2)),)),),
        )
    )
    with pytest.raises(GraphValidationError, match="must be non-empty"):
        validate_graph(snapshot_from_graph(g_empty_agg), reg)

    # Unspecified-dim tensor output (DynTensorOut ndim=1) matches valid 1D consumer & rejects 2D
    g_dyn = Graph()
    g_dyn.declare_scalar_external("x", "F64")
    dyn_id = g_dyn.add_node(NodeCall(definition="DynTensorOut", inputs=(("x", ExternalRef("x")),)))
    vs_id = g_dyn.add_node(
        NodeCall(
            definition="VecSum",
            tensor_inputs=(("v", TensorSpec(OutputRef(dyn_id, "out"), (4,))),),
        )
    )
    g_dyn.add_output_ref("s", OutputRef(vs_id, "out"), type_name="F64")
    dyn_validated = validate_graph(snapshot_from_graph(g_dyn), reg)
    assert dyn_validated.node_output_types[(dyn_id, "out")] == ValueTypeInfo("F64", (4,))

    # Adding a conflicting declared output shape on the same dynamic port must fail
    g_dyn.add_output_ref("t", OutputRef(dyn_id, "out"), type_name="F64", shape=(7,))
    with pytest.raises(GraphValidationError, match="does not match source shape"):
        validate_graph(snapshot_from_graph(g_dyn), reg)

    # Conflicting views (TensorReshape vs TensorSlice/TensorIndex) and EventRef alias must fail
    g_dyn_views = Graph()
    g_dyn_views.declare_scalar_external("x", "F64")
    dyn_v = g_dyn_views.add_node(
        NodeCall(definition="DynTensorOut", inputs=(("x", ExternalRef("x")),))
    )
    g_dyn_views.add_node(
        TensorReshape(
            source=TensorSpec(OutputRef(dyn_v, "out"), (6,)),
            shape=(2, 3),
            element_type="F64",
        )
    )
    g_dyn_views.add_node(
        TensorIndex(
            source=TensorSpec(EventRef(ExternalRef("x"), OutputRef(dyn_v, "out")), (4,)),
            indices=(0,),
            element_type="F64",
        )
    )
    with pytest.raises(GraphValidationError, match="does not match source shape"):
        validate_graph(snapshot_from_graph(g_dyn_views), reg)

    g_dyn_bad = Graph()
    g_dyn_bad.declare_scalar_external("x", "F64")
    dyn_id2 = g_dyn_bad.add_node(
        NodeCall(definition="DynTensorOut", inputs=(("x", ExternalRef("x")),))
    )
    g_dyn_bad.add_output_ref("bad2d", OutputRef(dyn_id2, "out"), type_name="F64", shape=(2, 2))
    with pytest.raises(GraphValidationError, match="expects tensor rank 1"):
        validate_graph(snapshot_from_graph(g_dyn_bad), reg)


def test_nested_struct_field_resolution_and_tensor_nodes() -> None:
    reg = _make_extended_registry()
    g = Graph()
    g.declare_scalar_external("bbo", "BBO")
    g.declare_tensor_external("mat", "F64", (2, 3))

    bbo_prod = g.add_node(NodeCall(definition="BBOProducer"))
    bid_id = g.add_node(
        FieldAccess(source=OutputRef(bbo_prod, "bbo"), field_name="bid", field_type="Level")
    )
    price_id = g.add_node(
        FieldAccess(source=OutputRef(bid_id, "field"), field_name="price", field_type="F64")
    )

    ext_ask_id = g.add_node(
        FieldAccess(source=ExternalRef("bbo"), field_name="ask", field_type="Level")
    )
    ext_size_id = g.add_node(
        FieldAccess(source=OutputRef(ext_ask_id, "field"), field_name="size", field_type="F64")
    )

    mat = ExternalRef("mat")
    idx_id = g.add_node(
        TensorIndex(source=TensorSpec(mat, (2, 3)), indices=(0, 1), element_type="F64")
    )
    slice_id = g.add_node(
        TensorSlice(
            source=TensorSpec(mat, (2, 3)),
            dims=(DimIndex(1), DimRange(0, 3, 2)),
            output_shape=(2,),
            element_type="F64",
        )
    )
    gather_id = g.add_node(
        TensorGather(
            sources=(
                OutputRef(price_id, "field"),
                OutputRef(ext_size_id, "field"),
                OutputRef(idx_id, "element"),
                OutputRef(price_id, "field"),
            ),
            shape=(2, 2),
            element_type="F64",
        )
    )
    reshape_id = g.add_node(
        TensorReshape(
            source=TensorSpec(OutputRef(gather_id, "value"), (2, 2)),
            shape=(4,),
            element_type="F64",
        )
    )
    transpose_id = g.add_node(
        TensorTranspose(
            source=TensorSpec(mat, (2, 3)),
            axes=(1, 0),
            output_shape=(3, 2),
            element_type="F64",
        )
    )

    g.add_output_ref("s", OutputRef(slice_id, "value"), type_name="F64", shape=(2,))
    g.add_output_ref("r", OutputRef(reshape_id, "value"), type_name="F64", shape=(4,))
    g.add_output_ref("t", OutputRef(transpose_id, "value"), type_name="F64", shape=(3, 2))

    validated = validate_graph(snapshot_from_graph(g), reg)
    assert validated.field_resolutions[bid_id] == FieldResolution(
        base=OutputRef(bbo_prod, "bbo"), field_path=("bid",), resolved_type="Level"
    )
    assert validated.field_resolutions[price_id] == FieldResolution(
        base=OutputRef(bbo_prod, "bbo"), field_path=("bid", "price"), resolved_type="F64"
    )
    assert validated.field_resolutions[ext_size_id] == FieldResolution(
        base=ExternalRef("bbo"), field_path=("ask", "size"), resolved_type="F64"
    )

    # Invalid TensorSlice output_shape caught
    g_bad_slice = Graph()
    g_bad_slice.declare_tensor_external("mat", "F64", (2, 3))
    g_bad_slice.add_node(
        TensorSlice(
            source=TensorSpec(ExternalRef("mat"), (2, 3)),
            dims=(DimIndex(0), DimRange(0, 3, 2)),
            output_shape=(3,),  # actual is (2,)
            element_type="F64",
        )
    )
    with pytest.raises(GraphValidationError, match="does not match computed slice shape"):
        validate_graph(snapshot_from_graph(g_bad_slice), reg)

    # Invalid TensorTranspose output_shape caught
    g_bad_tr = Graph()
    g_bad_tr.declare_tensor_external("mat", "F64", (2, 3))
    g_bad_tr.add_node(
        TensorTranspose(
            source=TensorSpec(ExternalRef("mat"), (2, 3)),
            axes=(1, 0),
            output_shape=(2, 3),  # expected (3, 2)
            element_type="F64",
        )
    )
    with pytest.raises(GraphValidationError, match="expected transposed shape"):
        validate_graph(snapshot_from_graph(g_bad_tr), reg)

    # Declared output type/shape mismatch caught
    g_bad_out = Graph()
    g_bad_out.declare_tensor_external("mat", "F64", (2, 3))
    g_bad_out.add_output_ref("bad", ExternalRef("mat"), type_name="F64", shape=None)
    with pytest.raises(GraphValidationError, match="cannot reference tensor"):
        validate_graph(snapshot_from_graph(g_bad_out), reg)


def test_dce_trigger_like_always_live_extra_roots_and_dense_compaction() -> None:
    reg = _make_extended_registry()
    g = Graph()
    g.declare_scalar_external("x", "F64")
    g.declare_scalar_external("unused_ext", "F64")
    g.declare_scalar_external("bbo", "BBO")
    g.declare_trigger_group("grp_a", ["x", "unused_ext"])
    g.declare_trigger_group("grp_b", ["bbo"])

    x = ExternalRef("x")
    # Node 0: dead Add
    dead_add = g.add_node(NodeCall(definition="Add", inputs=(("a", x), ("b", x))))
    g.node_state(dead_add).tag_set.new_tags(frozenset({"dead"}))
    g.register_unique_name(dead_add, "dead_add")

    # Node 1: Pulse (event trigger source for trigger_like!)
    pulse_id = g.add_node(NodeCall(definition="Pulse", inputs=(("input", x),)))

    # Node 2: BBOProducer -> Node 3: bid -> Node 4: price (data source for trigger_like!)
    bbo_prod = g.add_node(NodeCall(definition="BBOProducer"))
    bid_id = g.add_node(
        FieldAccess(source=OutputRef(bbo_prod, "bbo"), field_name="bid", field_type="Level")
    )
    price_id = g.add_node(
        FieldAccess(source=OutputRef(bid_id, "field"), field_name="price", field_type="F64")
    )
    g.node_state(price_id).tag_set.new_tags(frozenset({"bid_price"}))
    g.register_unique_name(price_id, "best_bid")

    # Node 5: EventLogger fed by trigger_like (trigger=Pulse.pulse, data=price.field)
    logger_id = g.add_node(
        NodeCall(
            definition="EventLogger",
            events=(
                (
                    "log",
                    EventRef(
                        trigger=OutputRef(pulse_id, "pulse"),
                        data=OutputRef(price_id, "field"),
                    ),
                ),
            ),
        )
    )

    # Node 6: Constant feeding AlwaysLiveSink (Node 7) — no declared output, kept via always_live!
    const_for_live = g.add_node(
        NodeCall(definition="Constant", params_json=encode_wire_json({"value": 42.0}))
    )
    always_live_id = g.add_node(
        NodeCall(
            definition="AlwaysLiveSink",
            inputs=(("x", OutputRef(const_for_live, "output")),),
        )
    )

    # Node 8: Constant kept ONLY when passed via extra_roots
    extra_const = g.add_node(
        NodeCall(definition="Constant", params_json=encode_wire_json({"value": 7.0}))
    )

    g.add_output_ref("logged", OutputRef(logger_id, "last"), type_name="F64")

    validated = validate_graph(snapshot_from_graph(g), reg)

    # Invalid extra_roots rejected
    with pytest.raises(GraphValidationError, match="out of range"):
        eliminate_dead_nodes(validated, extra_roots=[999])

    # Without extra_roots: nodes {1, 2, 3, 4, 5, 6, 7} live; {0, 8} pruned!
    compacted = eliminate_dead_nodes(validated)
    assert compacted.new_to_old == (
        pulse_id,
        bbo_prod,
        bid_id,
        price_id,
        logger_id,
        const_for_live,
        always_live_id,
    )
    assert dead_add not in compacted.old_to_new
    assert extra_const not in compacted.old_to_new
    assert len(compacted.snapshot.nodes) == 7

    # All externals (including unused_ext) and trigger_groups preserved in declaration order
    assert tuple(e.name for e in compacted.snapshot.externals) == ("x", "unused_ext", "bbo")
    assert compacted.snapshot.trigger_groups == (
        ("grp_a", ("x", "unused_ext")),
        ("grp_b", ("bbo",)),
    )

    # Remapped FieldResolution points to new BBOProducer ID
    new_price = compacted.old_to_new[price_id]
    new_bbo_prod = compacted.old_to_new[bbo_prod]
    assert compacted.field_resolutions[new_price] == FieldResolution(
        base=OutputRef(new_bbo_prod, "bbo"),
        field_path=("bid", "price"),
        resolved_type="F64",
    )
    assert compacted.snapshot.tags[new_price] == frozenset({"bid_price"})
    assert compacted.snapshot.unique_names[new_price] == ("best_bid",)

    # Remapped EventLogger points to new Pulse & new price IDs
    new_logger = compacted.old_to_new[logger_id]
    logger_node = compacted.snapshot.nodes[new_logger]
    assert isinstance(logger_node, NodeCall)
    assert logger_node.events == (
        (
            "log",
            EventRef(
                trigger=OutputRef(compacted.old_to_new[pulse_id], "pulse"),
                data=OutputRef(new_price, "field"),
            ),
        ),
    )
    assert compacted.snapshot.outputs == (
        OutputDecl(name="logged", ref=OutputRef(new_logger, "last"), type_name="F64", shape=None),
    )

    # Re-validating the compacted snapshot succeeds cleanly!
    revalidated = validate_graph(compacted.snapshot, reg)
    assert revalidated.field_resolutions[new_price] == compacted.field_resolutions[new_price]

    # With extra_roots=[extra_const]: node 8 is retained too
    compacted_with_extra = eliminate_dead_nodes(validated, extra_roots=[extra_const])
    assert extra_const in compacted_with_extra.old_to_new
    assert len(compacted_with_extra.snapshot.nodes) == 8


def test_active_method_event_and_data_outputs_and_bool_dims() -> None:
    raw: dict[str, Any] = copy.deepcopy(BASIC_REGISTRY_V2)
    raw["nodes"].extend(
        [
            {
                "name": "InitOnlyEvent",
                "cpp_type": "InitOnlyEvent",
                "has_state": False,
                "methods": [
                    {
                        "kind": "init",
                        "name": "init",
                        "static": True,
                        "ports": [
                            {"name": "ev", "access": "write", "kind": "event", "type": "F64"}
                        ],
                    }
                ],
            },
            {
                "name": "InitAndComputeEvent",
                "cpp_type": "InitAndComputeEvent",
                "has_state": False,
                "methods": [
                    {
                        "kind": "init",
                        "name": "init",
                        "static": True,
                        "ports": [
                            {"name": "ev", "access": "write", "kind": "event", "type": "F64"}
                        ],
                    },
                    {
                        "kind": "compute",
                        "name": "compute",
                        "static": True,
                        "ports": [
                            {"name": "x", "access": "read", "kind": "scalar", "type": "F64"},
                            {"name": "ev", "access": "write", "kind": "event", "type": "F64"},
                        ],
                    },
                ],
            },
            {
                "name": "HandlerOnlyOut",
                "cpp_type": "HandlerOnlyOut",
                "has_state": True,
                "methods": [
                    {
                        "kind": "event",
                        "name": "on_ev",
                        "static": False,
                        "event_port": "trig",
                        "ports": [
                            {
                                "name": "trig",
                                "access": "read",
                                "kind": "event_payload",
                                "type": "F64",
                            },
                            {"name": "val", "access": "write", "kind": "scalar", "type": "F64"},
                            {"name": "alert", "access": "write", "kind": "event", "type": "F64"},
                        ],
                    }
                ],
            },
        ]
    )
    reg = load_registry(raw)

    # 1. init-only EventOut consumed by EventRef -> rejected with GraphValidationError
    g1 = Graph()
    init_ev = g1.add_node(NodeCall(definition="InitOnlyEvent"))
    g1.add_node(
        NodeCall(
            definition="EventLogger",
            events=(
                ("log", EventRef(OutputRef(init_ev, "ev"), OutputRef(init_ev, "ev"))),
            ),
        )
    )
    with pytest.raises(GraphValidationError, match="not an event write port"):
        validate_graph(snapshot_from_graph(g1), reg)

    # 2. unwired-handler-only EventOut consumed by EventRef -> rejected
    g2 = Graph()
    g2.declare_scalar_external("x", "F64")
    ho = g2.add_node(NodeCall(definition="HandlerOnlyOut"))  # trig unwired!
    g2.add_node(
        NodeCall(
            definition="EventLogger",
            events=(("log", EventRef(OutputRef(ho, "alert"), ExternalRef("x"))),),
        )
    )
    with pytest.raises(GraphValidationError, match="not an event write port"):
        validate_graph(snapshot_from_graph(g2), reg)

    # 3. unwired-handler-only data output consumed downstream -> rejected
    g3 = Graph()
    g3.declare_scalar_external("x", "F64")
    ho3 = g3.add_node(NodeCall(definition="HandlerOnlyOut"))  # trig unwired!
    g3.add_node(
        NodeCall(
            definition="Add",
            inputs=(("a", OutputRef(ho3, "val")), ("b", ExternalRef("x"))),
        )
    )
    with pytest.raises(GraphValidationError, match="unknown output port 'val'"):
        validate_graph(snapshot_from_graph(g3), reg)

    # 4. init + compute both writing EventOut -> accepted!
    g4 = Graph()
    g4.declare_scalar_external("x", "F64")
    ic = g4.add_node(NodeCall(definition="InitAndComputeEvent", inputs=(("x", ExternalRef("x")),)))
    lg = g4.add_node(
        NodeCall(
            definition="EventLogger",
            events=(("log", EventRef(OutputRef(ic, "ev"), OutputRef(ic, "ev"))),),
        )
    )
    g4.add_output_ref("out", OutputRef(lg, "last"), type_name="F64")
    validate_graph(snapshot_from_graph(g4), reg)

    # 5. bool dims in TensorSlice.output_shape and TensorTranspose.output_shape rejected
    g_slice_bool = Graph()
    g_slice_bool.declare_tensor_external("m", "F64", (2, 2))
    g_slice_bool.add_node(
        TensorSlice(
            source=TensorSpec(ExternalRef("m"), (2, 2)),
            dims=(DimIndex(0), DimRange(0, 1, 1)),
            output_shape=(True,),
            element_type="F64",
        )
    )
    with pytest.raises(GraphValidationError, match="dimensions must be ints >= 1"):
        validate_graph(snapshot_from_graph(g_slice_bool), reg)

    g_tr_bool = Graph()
    g_tr_bool.declare_tensor_external("m", "F64", (1, 1))
    g_tr_bool.add_node(
        TensorTranspose(
            source=TensorSpec(ExternalRef("m"), (1, 1)),
            axes=(1, 0),
            output_shape=(True, True),
            element_type="F64",
        )
    )
    with pytest.raises(GraphValidationError, match="dimensions must be ints >= 1"):
        validate_graph(snapshot_from_graph(g_tr_bool), reg)


def test_loader_wraps_ir_constructor_and_json_errors() -> None:
    base: dict[str, Any] = {
        "schema_version": 2,
        "externals": [
            {"name": "x", "kind": "scalar", "type": "F64"},
            {"name": "m", "kind": "tensor", "type": "F64", "shape": [2, 3]},
            {"name": "v", "kind": "tensor", "type": "F64", "shape": [4]},
        ],
        "nodes": [],
        "outputs": [],
        "trigger_groups": [],
    }

    # Invalid tensor external rank (rank 3) -> GraphPrepError
    with pytest.raises(GraphPrepError, match="rank 1 or 2"):
        load_graph_dict(
            {
                **base,
                "externals": [
                    {"name": "bad3d", "kind": "tensor", "type": "F64", "shape": [2, 2, 2]}
                ],
            }
        )

    # Bad TensorIndex index count -> GraphPrepError
    with pytest.raises(GraphPrepError, match="expected 2 indices"):
        load_graph_dict(
            {
                **base,
                "nodes": [
                    {
                        "kind": "TensorIndex",
                        "source": {"ref": {"ext": "m"}, "shape": [2, 3]},
                        "indices": [0],
                        "element_type": "F64",
                    }
                ],
            }
        )

    # Bad TensorGather source count -> GraphPrepError
    with pytest.raises(GraphPrepError, match="requires 4 sources"):
        load_graph_dict(
            {
                **base,
                "nodes": [
                    {
                        "kind": "TensorGather",
                        "sources": [{"ext": "x"}, {"ext": "x"}],
                        "shape": [2, 2],
                        "element_type": "F64",
                    }
                ],
            }
        )

    # Bad TensorReshape size -> GraphPrepError
    with pytest.raises(GraphPrepError, match="cannot reshape"):
        load_graph_dict(
            {
                **base,
                "nodes": [
                    {
                        "kind": "TensorReshape",
                        "source": {"ref": {"ext": "v"}, "shape": [4]},
                        "shape": [3],
                        "element_type": "F64",
                    }
                ],
            }
        )

    # Bad TensorTranspose axes and bad source rank -> GraphPrepError
    with pytest.raises(GraphPrepError, match="axes must be"):
        load_graph_dict(
            {
                **base,
                "nodes": [
                    {
                        "kind": "TensorTranspose",
                        "source": {"ref": {"ext": "m"}, "shape": [2, 3]},
                        "axes": [0, 1],
                        "output_shape": [2, 3],
                        "element_type": "F64",
                    }
                ],
            }
        )
    with pytest.raises(GraphPrepError, match="2D source tensor"):
        load_graph_dict(
            {
                **base,
                "nodes": [
                    {
                        "kind": "TensorTranspose",
                        "source": {"ref": {"ext": "v"}, "shape": [4]},
                        "axes": [1, 0],
                        "output_shape": [1, 4],
                        "element_type": "F64",
                    }
                ],
            }
        )

    # Malformed JSON -> GraphPrepError / RegistryError
    with pytest.raises(GraphPrepError, match="invalid graph JSON"):
        load_graph_json("{not valid json")
    with pytest.raises(RegistryError, match="invalid registry JSON"):
        load_registry("{not valid json")


def test_unread_tensor_write_rank_and_known_dims_rejected_pre_dce() -> None:
    payload = copy.deepcopy(BASIC_REGISTRY_V2)
    payload["nodes"].extend(
        [
            {
                "name": "BadRankWrite",
                "cpp_type": "tapeout_test::BadRankWrite",
                "has_state": False,
                "methods": [
                    {
                        "kind": "compute",
                        "name": "compute",
                        "static": True,
                        "ports": [
                            {"name": "x", "access": "read", "kind": "scalar", "type": "F64"},
                            {
                                "name": "live_out",
                                "access": "write",
                                "kind": "scalar",
                                "type": "F64",
                            },
                            {
                                "name": "unread_t",
                                "access": "write",
                                "kind": "tensor",
                                "type": "F64",
                                "ndim": 3,
                            },
                        ],
                    }
                ],
            },
            {
                "name": "BadPartialDimWrite",
                "cpp_type": "tapeout_test::BadPartialDimWrite",
                "has_state": False,
                "methods": [
                    {
                        "kind": "compute",
                        "name": "compute",
                        "static": True,
                        "ports": [
                            {"name": "x", "access": "read", "kind": "scalar", "type": "F64"},
                            {
                                "name": "live_out",
                                "access": "write",
                                "kind": "scalar",
                                "type": "F64",
                            },
                            {
                                "name": "unread_big",
                                "access": "write",
                                "kind": "tensor",
                                "type": "F64",
                                "ndim": 2,
                                "dims": [None, 1 << 61],
                            },
                        ],
                    }
                ],
            },
        ]
    )
    reg = load_registry(payload)

    # Node kept live via scalar output, unread tensor write has ndim=3
    g1 = Graph()
    g1.declare_scalar_external("x", "F64")
    n1 = g1.add_node(NodeCall(definition="BadRankWrite", inputs=(("x", ExternalRef("x")),)))
    g1.add_output_ref("o", OutputRef(n1, "live_out"), type_name="F64")
    with pytest.raises(GraphValidationError, match="ndim must be 1 or 2"):
        validate_graph(snapshot_from_graph(g1), reg)

    # Node kept live via scalar output, unread partial-dims tensor write overflows PTRDIFF_MAX
    g2 = Graph()
    g2.declare_scalar_external("x", "F64")
    n2 = g2.add_node(NodeCall(definition="BadPartialDimWrite", inputs=(("x", ExternalRef("x")),)))
    g2.add_output_ref("o", OutputRef(n2, "live_out"), type_name="F64")
    with pytest.raises(GraphValidationError, match="PTRDIFF_MAX"):
        validate_graph(snapshot_from_graph(g2), reg)


def test_tensor_byte_size_limit_ptrdiff_max() -> None:
    reg = _make_extended_registry()

    # F64 (8 bytes): (1 << 61,) needs 2^64 bytes > PTRDIFF_MAX -> rejected
    g_over = Graph()
    g_over.declare_tensor_external("big", "F64", (1 << 61,))
    with pytest.raises(GraphValidationError, match="PTRDIFF_MAX"):
        validate_graph(snapshot_from_graph(g_over), reg)

    # F64 (8 bytes): (1 << 60,) needs 2^63 bytes > PTRDIFF_MAX -> rejected
    g_exact_over = Graph()
    g_exact_over.declare_tensor_external("exact_over", "F64", (1 << 60,))
    with pytest.raises(GraphValidationError, match="PTRDIFF_MAX"):
        validate_graph(snapshot_from_graph(g_exact_over), reg)

    # F64 (8 bytes): ((1 << 60) - 1,) needs 2^63 - 8 <= PTRDIFF_MAX -> accepted (no allocation)
    g_ok = Graph()
    g_ok.declare_tensor_external("max_ok", "F64", ((1 << 60) - 1,))
    validate_graph(snapshot_from_graph(g_ok), reg)

    # Struct Point2D (2 * F64 = 16 bytes): (1 << 59,) needs 2^63 > PTRDIFF_MAX -> rejected
    g_struct_over = Graph()
    g_struct_over.declare_tensor_external("pts", "Point2D", (1 << 59,))
    with pytest.raises(GraphValidationError, match="PTRDIFF_MAX"):
        validate_graph(snapshot_from_graph(g_struct_over), reg)

    # Struct Point2D (16 bytes): ((1 << 59) - 1,) -> accepted
    g_struct_ok = Graph()
    g_struct_ok.declare_tensor_external("pts_ok", "Point2D", ((1 << 59) - 1,))
    validate_graph(snapshot_from_graph(g_struct_ok), reg)


def test_map_variant_rejected_explicitly() -> None:
    reg = _make_extended_registry()
    g = Graph()
    g.declare_scalar_external("x", "F64")
    g.add_node(
        NodeCall(
            definition="Add",
            inputs=(("a", ExternalRef("x")), ("b", ExternalRef("x"))),
            map_variant="unary",
        )
    )
    with pytest.raises(GraphValidationError, match="map_variant.*not supported"):
        validate_graph(snapshot_from_graph(g), reg)


def test_params_json_schema_validation_live_and_wire_pre_dce() -> None:
    reg = _make_extended_registry()

    # Live Graph: wrong type (bool for f64), malformed JSON, explicit null — even when dead!
    for bad_params, pattern in [
        ("true", "expects f64"),
        ("{bad json", "invalid params_json"),
        ("null", "expects f64"),
        ("1e309", "non-finite numeric literal"),
        ('{"a":1,"a":2}', "duplicate JSON object key"),
    ]:
        g = Graph()
        g.add_node(NodeCall(definition="Counter", params_json=bad_params))
        with pytest.raises(GraphValidationError, match=pattern):
            validate_graph(snapshot_from_graph(g), reg)

    # Loaded wire JSON: explicit "params_json": null on Counter is preserved and rejected pre-DCE
    wire_null = (
        '{"schema_version":2,"externals":[],"nodes":['
        '{"kind":"NodeCall","definition":"Counter","params_json":null}'
        '],"outputs":[],"trigger_groups":[]}'
    )
    snap_null = load_graph_json(wire_null)
    with pytest.raises(GraphValidationError, match="expects f64"):
        validate_graph(snap_null, reg)

    # Loaded wire JSON: wire float tokens ("NaN", "Infinity", "-Infinity") accepted for f64
    for tok in ("NaN", "Infinity", "-Infinity"):
        wire_tok = (
            '{"schema_version":2,"externals":[],"nodes":['
            f'{{"kind":"NodeCall","definition":"Counter","params_json":"{tok}"}}'
            '],"outputs":[],"trigger_groups":[]}'
        )
        validate_graph(load_graph_json(wire_tok), reg)

    # Struct params on Constant: missing field, extra field, wrong field type, null
    for bad_struct, pattern in [
        ("null", "expects struct object"),
        (encode_wire_json({}), "missing required struct field 'value'"),
        (encode_wire_json({"value": 1.0, "extra": 2.0}), "unexpected struct field 'extra'"),
        (encode_wire_json({"value": True}), "expects f64"),
    ]:
        g = Graph()
        g.add_node(NodeCall(definition="Constant", params_json=bad_struct))
        with pytest.raises(GraphValidationError, match=pattern):
            validate_graph(snapshot_from_graph(g), reg)

    # Rich schema covering i64, u64, bool, string, vec<T>, tensor<...>, defaults, and bounds
    rich_reg = load_registry(
        {
            "schema_version": 2,
            "types": [{"name": "F64", "cpp_type": "double", "kind": "builtin"}],
            "nodes": [
                {
                    "name": "RichNode",
                    "cpp_type": "app::RichNode",
                    "has_state": False,
                    "params": {
                        "cpp_type": "app::RichParams",
                        "type": "struct",
                        "fields": [
                            {
                                "name": "rate",
                                "type": "f64",
                                "bounds": {"min_exc": 0.0, "max_inc": 1.0},
                            },
                            {"name": "count", "type": "i64", "bounds": {"min_inc": -10}},
                            {"name": "size", "type": "u64"},
                            {"name": "enabled", "type": "bool", "default": False},
                            {
                                "name": "mode",
                                "type": "string",
                                "bounds": {"non_empty": True, "allowed_values": ["a", "b"]},
                            },
                            {"name": "vec", "type": "vec<f64>", "bounds": {"non_empty": True}},
                            {"name": "mat", "type": "tensor<f64, 2, 2>"},
                        ],
                    },
                    "methods": [
                        {
                            "kind": "init",
                            "name": "init",
                            "static": True,
                            "ports": [
                                {"name": "p", "access": "read", "kind": "param", "type": "struct"},
                                {"name": "out", "access": "write", "kind": "scalar", "type": "F64"},
                            ],
                        }
                    ],
                }
            ],
        }
    )

    valid_payload: dict[str, Any] = {
        "rate": 0.5,
        "count": -10,
        "size": (1 << 64) - 1,
        "mode": "a",
        "vec": [1.0, "Infinity"],
        "mat": {"shape": [2, 2], "data": [1.0, 2.0, 3.0, 4.0]},
    }
    g_rich = Graph()
    g_rich.add_node(NodeCall(definition="RichNode", params_json=encode_wire_json(valid_payload)))
    validate_graph(snapshot_from_graph(g_rich), rich_reg)

    invalid_mutations: list[tuple[dict[str, Any], str]] = [
        ({**valid_payload, "rate": 0.0}, "min_exc"),
        ({**valid_payload, "rate": "NaN"}, "min_exc"),
        ({**valid_payload, "count": -11}, "min_inc"),
        ({**valid_payload, "count": 1 << 63}, "out of i64 range"),
        ({**valid_payload, "size": -1}, "out of u64 range"),
        ({**valid_payload, "enabled": 1}, "expects bool"),
        ({**valid_payload, "mode": ""}, "non_empty"),
        ({**valid_payload, "mode": "c"}, "allowed_values"),
        ({**valid_payload, "vec": []}, "non_empty"),
        ({**valid_payload, "mat": {"shape": [2, 3], "data": [1.0] * 6}}, "expects dim"),
    ]
    for mutated_payload, expected_err in invalid_mutations:
        g_bad = Graph()
        g_bad.add_node(
            NodeCall(definition="RichNode", params_json=encode_wire_json(mutated_payload))
        )
        with pytest.raises(GraphValidationError, match=expected_err):
            validate_graph(snapshot_from_graph(g_bad), rich_reg)


