"""Unit tests and scaling verification for Tapeout's flat bag-of-scalars gather planner."""

from __future__ import annotations

import time
from typing import cast

import pytest

from tapeout.gather import (
    CopySourceGroup,
    Endpoint,
    GatherAllocationPlan,
    GatherBuffer,
    GatherCopy,
    GatherPlanError,
    NestingInfo,
    plan_gather,
    plan_gather_from_graph,
    validate_gather_plan,
)
from tapeout.ir import (
    EventRef,
    ExternalRef,
    FieldAccess,
    Graph,
    NodeCall,
    OutputRef,
    TensorGather,
    TensorIndex,
    TensorSpec,
)


def _ext(name: str) -> ExternalRef:
    return ExternalRef(name)


def _out(node_id: int, port: str = "value") -> OutputRef:
    return OutputRef(node_id, port)


def _gather_buffers_and_immovables(
    graph: Graph,
    *,
    extra_immovable: frozenset[Endpoint] = frozenset(),
) -> tuple[list[GatherBuffer], set[Endpoint]]:
    buffers: list[GatherBuffer] = []
    immovable: set[Endpoint] = set(extra_immovable)
    for nid, node in enumerate(graph.nodes):
        if isinstance(node, TensorGather):
            buffers.append(GatherBuffer(nid, node.sources, node.element_type))
        elif isinstance(node, FieldAccess):
            immovable.add(OutputRef(nid, "field"))
        elif isinstance(node, TensorIndex):
            immovable.add(OutputRef(nid, "element"))
    return buffers, immovable


# ---------------------------------------------------------------------------
# Core planner & graph adapter scenarios (ported from Breadboard gather_plan.rs)
# ---------------------------------------------------------------------------


def test_empty_buffers_and_empty_graph() -> None:
    plan_empty = plan_gather([])
    assert plan_empty.nesting_allocations == {}
    assert plan_empty.copy_operations == ()
    assert plan_empty.copy_source_groups == ()
    validate_gather_plan(plan_empty, [])

    g = Graph()
    plan_graph = plan_gather_from_graph(g)
    assert plan_graph == plan_empty

    # Graph with nodes but zero TensorGather nodes also produces an empty plan.
    g.declare_scalar_external("a", "F64")
    g.add_node(NodeCall(definition="Identity", inputs=(("x", _ext("a")),)))
    assert plan_gather_from_graph(g) == plan_empty


def test_single_buffer_nests_all_sources_with_element_indices() -> None:
    g = Graph()
    g.declare_scalar_external("a", "F64")
    g.declare_scalar_external("b", "F64")
    gid = g.add_node(
        TensorGather(sources=(_ext("a"), _ext("b")), shape=(2,), element_type="F64")
    )

    plan = plan_gather_from_graph(g)
    buffers, immovable = _gather_buffers_and_immovables(g)
    validate_gather_plan(plan, buffers, immovable=immovable)

    assert len(plan.nesting_allocations) == 2
    assert plan.get_nesting(_ext("a")) == NestingInfo(buffer_id=gid, element_index=0)
    assert plan.get_nesting(_ext("b")) == NestingInfo(buffer_id=gid, element_index=1)
    assert plan.get_nesting(_ext("unused")) is None
    assert plan.copy_operations == ()
    assert plan.copy_source_groups == ()


def test_2d_gather_uses_typed_element_indices_not_byte_offsets() -> None:
    count = 15
    g = Graph()
    sources: list[ExternalRef] = []
    for i in range(count):
        name = f"s{i}"
        g.declare_scalar_external(name, "F64")
        sources.append(_ext(name))

    gid = g.add_node(
        TensorGather(sources=tuple(sources), shape=(3, 5), element_type="F64")
    )
    plan = plan_gather_from_graph(g)
    buffers, immovable = _gather_buffers_and_immovables(g)
    validate_gather_plan(plan, buffers, immovable=immovable)

    for i, src in enumerate(sources):
        assert plan.nesting_allocations[src] == NestingInfo(
            buffer_id=gid, element_index=i
        )
    assert plan.copy_operations == ()


def test_duplicate_source_within_one_buffer_first_nests_rest_copy() -> None:
    buf = GatherBuffer(buffer_id=10, sources=(_ext("x"), _ext("x"), _ext("x")), element_type="F64")
    plan = plan_gather([buf])
    validate_gather_plan(plan, [buf])

    assert plan.nesting_allocations == {_ext("x"): NestingInfo(10, 0)}
    assert plan.copy_operations == (
        GatherCopy(source=_ext("x"), dest_buffer_id=10, dest_index=1, element_type="F64"),
        GatherCopy(source=_ext("x"), dest_buffer_id=10, dest_index=2, element_type="F64"),
    )
    assert plan.copy_source_groups == (
        CopySourceGroup(
            dest_buffer_id=10,
            source=_ext("x"),
            dest_indices=(1, 2),
            element_type="F64",
        ),
    )


def test_conflict_winner_by_more_inplace_eligible_sources() -> None:
    # Lower id has more eligible sources (1 vs 0) -> buffer 10 wins.
    b10 = GatherBuffer(10, (_ext("a"), _ext("x")), "F64")
    b11 = GatherBuffer(11, (_ext("a"),), "F64")
    plan1 = plan_gather([b10, b11])
    validate_gather_plan(plan1, [b10, b11])

    assert plan1.nesting_allocations[_ext("a")] == NestingInfo(10, 0)
    assert plan1.nesting_allocations[_ext("x")] == NestingInfo(10, 1)
    assert plan1.copy_operations == (
        GatherCopy(_ext("a"), dest_buffer_id=11, dest_index=0, element_type="F64"),
    )

    # Higher id has more eligible sources (2 vs 0) -> buffer 11 wins!
    b20 = GatherBuffer(10, (_ext("a"),), "F64")
    b21 = GatherBuffer(11, (_ext("a"), _ext("x"), _ext("y")), "F64")
    plan2 = plan_gather([b20, b21])
    validate_gather_plan(plan2, [b20, b21])

    assert plan2.nesting_allocations[_ext("a")] == NestingInfo(11, 0)
    assert plan2.copy_operations == (
        GatherCopy(_ext("a"), dest_buffer_id=10, dest_index=0, element_type="F64"),
    )


def test_conflict_scoring_deduplicates_duplicates_and_excludes_immovables() -> None:
    # Buffer 10 has duplicate eligible source `x` twice -> distinct eligible count = 1.
    # Buffer 11 has two distinct eligible sources `y`, `z` -> distinct eligible count = 2.
    b10 = GatherBuffer(10, (_ext("a"), _ext("x"), _ext("x")), "F64")
    b11 = GatherBuffer(11, (_ext("a"), _ext("y"), _ext("z")), "F64")
    plan = plan_gather([b10, b11])
    validate_gather_plan(plan, [b10, b11])
    assert plan.nesting_allocations[_ext("a")] == NestingInfo(11, 0)

    # Immovable sources do not count toward in-place-eligible score.
    # Buffer 10 has 2 immovable sources -> eligible count = 0.
    # Buffer 11 has 1 movable unique source -> eligible count = 1 -> buffer 11 wins.
    immovable: frozenset[Endpoint] = frozenset({_out(1, "field"), _out(2, "field")})
    c10 = GatherBuffer(10, (_ext("a"), _out(1, "field"), _out(2, "field")), "F64")
    c11 = GatherBuffer(11, (_ext("a"), _ext("y")), "F64")
    plan_imm = plan_gather([c10, c11], immovable=immovable)
    validate_gather_plan(plan_imm, [c10, c11], immovable=immovable)
    assert plan_imm.nesting_allocations[_ext("a")] == NestingInfo(11, 0)


def test_conflict_tie_breaks_to_lower_buffer_id() -> None:
    # Equal non-zero eligible counts (1 vs 1) -> lower buffer_id 11 wins over 13.
    b13 = GatherBuffer(13, (_ext("a"), _ext("y")), "F64")
    b11 = GatherBuffer(11, (_ext("a"), _ext("x")), "F64")
    plan = plan_gather([b13, b11])
    validate_gather_plan(plan, [b13, b11])

    assert plan.nesting_allocations[_ext("a")] == NestingInfo(11, 0)
    assert plan.copy_operations == (
        GatherCopy(_ext("a"), dest_buffer_id=13, dest_index=0, element_type="F64"),
    )

    # Wide fanout with all zero eligible counts (0 vs 0 vs ...) -> lowest buffer_id 10 wins.
    fanout = [GatherBuffer(bid, (_ext("a"),), "F64") for bid in range(10, 15)]
    plan_fanout = plan_gather(fanout)
    validate_gather_plan(plan_fanout, fanout)

    assert plan_fanout.nesting_allocations == {_ext("a"): NestingInfo(10, 0)}
    assert [c.dest_buffer_id for c in plan_fanout.copy_operations] == [11, 12, 13, 14]
    assert all(c.source == _ext("a") and c.dest_index == 0 for c in plan_fanout.copy_operations)


def test_immovable_field_access_and_tensor_index_via_graph_adapter() -> None:
    g = Graph()
    g.declare_scalar_external("a", "F64")
    g.declare_scalar_external("b", "F64")
    g.declare_scalar_external("point", "Point")
    g.declare_tensor_external("t", "F64", (4,))

    fa_x = g.add_node(FieldAccess(source=_ext("point"), field_name="x", field_type="F64"))
    fa_y = g.add_node(FieldAccess(source=_ext("point"), field_name="y", field_type="F64"))
    ti = g.add_node(
        TensorIndex(source=TensorSpec(_ext("t"), (4,)), indices=(2,), element_type="F64")
    )
    gid = g.add_node(
        TensorGather(
            sources=(
                _ext("a"),
                OutputRef(fa_x, "field"),
                OutputRef(ti, "element"),
                OutputRef(fa_y, "field"),
                _ext("b"),
            ),
            shape=(5,),
            element_type="F64",
        )
    )

    plan = plan_gather_from_graph(g)
    buffers, immovable = _gather_buffers_and_immovables(g)
    validate_gather_plan(plan, buffers, immovable=immovable)

    # Only a (slot 0) and b (slot 4) nest; FieldAccess and TensorIndex outputs always copy.
    assert plan.nesting_allocations == {
        _ext("a"): NestingInfo(gid, 0),
        _ext("b"): NestingInfo(gid, 4),
    }
    assert plan.copy_operations == (
        GatherCopy(OutputRef(fa_x, "field"), gid, 1, "F64"),
        GatherCopy(OutputRef(ti, "element"), gid, 2, "F64"),
        GatherCopy(OutputRef(fa_y, "field"), gid, 3, "F64"),
    )
    assert plan.copy_source_groups == (
        CopySourceGroup(gid, OutputRef(fa_x, "field"), (1,), "F64"),
        CopySourceGroup(gid, OutputRef(ti, "element"), (2,), "F64"),
        CopySourceGroup(gid, OutputRef(fa_y, "field"), (3,), "F64"),
    )


def test_extra_immovable_externals_in_graph_adapter() -> None:
    g = Graph()
    g.declare_scalar_external("a", "F64")
    g.declare_scalar_external("b", "F64")
    gid = g.add_node(
        TensorGather(sources=(_ext("a"), _ext("b")), shape=(2,), element_type="F64")
    )

    extra: frozenset[Endpoint] = frozenset({_ext("a")})
    plan = plan_gather_from_graph(g, extra_immovable=extra)
    buffers, immovable = _gather_buffers_and_immovables(g, extra_immovable=extra)
    validate_gather_plan(plan, buffers, immovable=immovable)

    assert plan.nesting_allocations == {_ext("b"): NestingInfo(gid, 1)}
    assert plan.copy_operations == (GatherCopy(_ext("a"), gid, 0, "F64"),)


def test_event_ref_canonicalization_output_and_external() -> None:
    g = Graph()
    g.declare_scalar_external("clk", "F64")
    g.declare_scalar_external("x", "F64")
    g.declare_scalar_external("point", "Point")

    prod_id = g.add_node(NodeCall(definition="Producer", inputs=(("in", _ext("x")),)))
    trig_id = g.add_node(NodeCall(definition="Clock", inputs=(("in", _ext("clk")),)))
    fa_id = g.add_node(FieldAccess(source=_ext("point"), field_name="x", field_type="F64"))

    # Linked node event + direct OutputRef alias the same OutputRef(prod_id, "value").
    linked_node_ev = EventRef(
        trigger=OutputRef(trig_id, "trigger"),
        data=OutputRef(prod_id, "value"),
    )
    # Native node event aliases OutputRef(prod_id, "tick").
    native_node_ev = EventRef(
        trigger=OutputRef(prod_id, "tick"),
        data=OutputRef(prod_id, "tick"),
    )
    # Linked external event aliases ExternalRef("x").
    linked_ext_ev = EventRef(
        trigger=_ext("clk"),
        data=_ext("x"),
    )
    # Linked event pointing at an immovable FieldAccess remains immovable!
    immovable_ev = EventRef(
        trigger=_ext("clk"),
        data=OutputRef(fa_id, "field"),
    )

    gid = g.add_node(
        TensorGather(
            sources=(
                linked_node_ev,
                OutputRef(prod_id, "value"),
                native_node_ev,
                linked_ext_ev,
                _ext("x"),
                immovable_ev,
            ),
            shape=(6,),
            element_type="F64",
        )
    )

    plan = plan_gather_from_graph(g)
    buffers, immovable = _gather_buffers_and_immovables(g)
    validate_gather_plan(plan, buffers, immovable=immovable)

    assert plan.get_nesting(linked_node_ev) == NestingInfo(gid, 0)
    assert plan.get_nesting(OutputRef(prod_id, "value")) == NestingInfo(gid, 0)
    assert plan.get_nesting(native_node_ev) == NestingInfo(gid, 2)
    assert plan.get_nesting(linked_ext_ev) == NestingInfo(gid, 3)
    assert plan.get_nesting(_ext("x")) == NestingInfo(gid, 3)
    assert plan.get_nesting(immovable_ev) is None

    assert plan.copy_operations == (
        GatherCopy(OutputRef(prod_id, "value"), gid, 1, "F64"),
        GatherCopy(_ext("x"), gid, 4, "F64"),
        GatherCopy(OutputRef(fa_id, "field"), gid, 5, "F64"),
    )


def test_copy_source_groups_ordering_and_mixed_element_types() -> None:
    # Interleaved copies across two buffers with distinct element types (zero TypeRegistry).
    f1, f2, f3 = _out(1, "field"), _out(2, "field"), _out(3, "field")
    immovable: frozenset[Endpoint] = frozenset({f1, f2, f3})

    b10 = GatherBuffer(10, (f1, f2, f1, f3, f2), "F32")
    b20 = GatherBuffer(20, (_ext("p"), f2, _ext("p"), f1), "Point")

    plan = plan_gather([b20, b10], immovable=immovable)
    validate_gather_plan(plan, [b20, b10], immovable=immovable)

    assert plan.nesting_allocations == {_ext("p"): NestingInfo(20, 0)}
    assert plan.copy_operations == (
        GatherCopy(f1, 10, 0, "F32"),
        GatherCopy(f2, 10, 1, "F32"),
        GatherCopy(f1, 10, 2, "F32"),
        GatherCopy(f3, 10, 3, "F32"),
        GatherCopy(f2, 10, 4, "F32"),
        GatherCopy(f2, 20, 1, "Point"),
        GatherCopy(_ext("p"), 20, 2, "Point"),
        GatherCopy(f1, 20, 3, "Point"),
    )
    assert plan.copy_source_groups == (
        CopySourceGroup(10, f1, (0, 2), "F32"),
        CopySourceGroup(10, f2, (1, 4), "F32"),
        CopySourceGroup(10, f3, (3,), "F32"),
        CopySourceGroup(20, f2, (1,), "Point"),
        CopySourceGroup(20, _ext("p"), (2,), "Point"),
        CopySourceGroup(20, f1, (3,), "Point"),
    )


def test_unsorted_buffer_input_determinism_and_immutability() -> None:
    buffers = [
        GatherBuffer(30, (_ext("s0"), _ext("s1"), _ext("u30")), "F64"),
        GatherBuffer(10, (_ext("s0"), _ext("s1"), _ext("s0")), "F64"),
        GatherBuffer(20, (_ext("s1"), _ext("u20a"), _ext("u20b")), "F64"),
    ]
    plan_a = plan_gather(buffers)
    plan_b = plan_gather(list(reversed(buffers)))
    plan_c = plan_gather([buffers[1], buffers[2], buffers[0]])

    assert plan_a == plan_b == plan_c
    assert list(plan_a.nesting_allocations.items()) == list(plan_b.nesting_allocations.items())
    assert list(plan_a.nesting_allocations.items()) == list(plan_c.nesting_allocations.items())

    # Nesting map is read-only (MappingProxyType).
    with pytest.raises(TypeError):
        cast(dict[Endpoint, NestingInfo], plan_a.nesting_allocations)[_ext("new")] = NestingInfo(
            0, 0
        )


def test_input_validation_errors() -> None:
    # Duplicate buffer_id
    b1 = GatherBuffer(5, (_ext("a"),), "F64")
    b2 = GatherBuffer(5, (_ext("b"),), "F64")
    with pytest.raises(GatherPlanError, match="duplicate gather buffer_id 5"):
        plan_gather([b1, b2])
    with pytest.raises(GatherPlanError, match="duplicate gather buffer_id 5"):
        validate_gather_plan(GatherAllocationPlan(), [b1, b2])

    # Invalid GatherBuffer fields
    with pytest.raises(GatherPlanError, match="non-negative int"):
        GatherBuffer(-1, (_ext("a"),), "F64")
    with pytest.raises(GatherPlanError, match="non-negative int"):
        GatherBuffer(True, (_ext("a"),), "F64")
    with pytest.raises(GatherPlanError, match="at least one source"):
        GatherBuffer(0, (), "F64")
    with pytest.raises(GatherPlanError, match="element_type must be non-empty"):
        GatherBuffer(0, (_ext("a"),), "")


# ---------------------------------------------------------------------------
# Independent verifier (validate_gather_plan) failure-mode coverage
# ---------------------------------------------------------------------------


def test_validate_rejects_immovable_in_nesting() -> None:
    buf = GatherBuffer(10, (_ext("a"),), "F64")
    bad = GatherAllocationPlan(
        nesting_allocations={_ext("a"): NestingInfo(10, 0)},
        copy_operations=(),
        copy_source_groups=(),
    )
    with pytest.raises(GatherPlanError, match="immovable source"):
        validate_gather_plan(bad, [buf], immovable=frozenset({_ext("a")}))


def test_validate_rejects_nesting_errors() -> None:
    buf = GatherBuffer(10, (_ext("a"), _ext("a"), _ext("b")), "F64")

    # Unknown buffer_id
    bad_buf = GatherAllocationPlan(
        nesting_allocations={_ext("a"): NestingInfo(99, 0)},
    )
    with pytest.raises(GatherPlanError, match="unknown buffer_id 99"):
        validate_gather_plan(bad_buf, [buf])

    # Out-of-range element_index
    bad_idx = GatherAllocationPlan(
        nesting_allocations={_ext("a"): NestingInfo(10, 5)},
    )
    with pytest.raises(GatherPlanError, match="out of range"):
        validate_gather_plan(bad_idx, [buf])

    # Bool element_index
    bad_bool = GatherAllocationPlan(
        nesting_allocations={_ext("a"): NestingInfo(10, False)},
    )
    with pytest.raises(GatherPlanError, match="not bool"):
        validate_gather_plan(bad_bool, [buf])

    # Two sources claiming the same slot
    bad_collision = GatherAllocationPlan(
        nesting_allocations={
            _ext("a"): NestingInfo(10, 0),
            _ext("b"): NestingInfo(10, 0),
        },
    )
    with pytest.raises(GatherPlanError, match="multiple sources nest in slot"):
        validate_gather_plan(bad_collision, [buf])

    # Nested source does not match buffer slot source
    bad_mismatch = GatherAllocationPlan(
        nesting_allocations={_ext("b"): NestingInfo(10, 0)},
    )
    with pytest.raises(GatherPlanError, match="does not match buffer source"):
        validate_gather_plan(bad_mismatch, [buf])

    # Nested at second occurrence instead of first occurrence
    bad_non_first = GatherAllocationPlan(
        nesting_allocations={
            _ext("a"): NestingInfo(10, 1),
            _ext("b"): NestingInfo(10, 2),
        },
        copy_operations=(GatherCopy(_ext("a"), 10, 0, "F64"),),
        copy_source_groups=(CopySourceGroup(10, _ext("a"), (0,), "F64"),),
    )
    with pytest.raises(GatherPlanError, match="first occurrence is 0"):
        validate_gather_plan(bad_non_first, [buf])


def test_validate_rejects_copy_and_coverage_errors() -> None:
    b10 = GatherBuffer(10, (_ext("a"), _ext("b")), "F64")
    b20 = GatherBuffer(20, (_ext("a"),), "F32")

    # Unsorted copy_operations (wrong buffer order)
    unsorted_bufs = GatherAllocationPlan(
        nesting_allocations={},
        copy_operations=(
            GatherCopy(_ext("a"), 20, 0, "F32"),
            GatherCopy(_ext("a"), 10, 0, "F64"),
            GatherCopy(_ext("b"), 10, 1, "F64"),
        ),
    )
    with pytest.raises(GatherPlanError, match="not sorted"):
        validate_gather_plan(unsorted_bufs, [b10, b20])

    # Unsorted copy_operations (wrong slot order within same buffer)
    unsorted_slots = GatherAllocationPlan(
        nesting_allocations={},
        copy_operations=(
            GatherCopy(_ext("b"), 10, 1, "F64"),
            GatherCopy(_ext("a"), 10, 0, "F64"),
        ),
    )
    with pytest.raises(GatherPlanError, match="not sorted"):
        validate_gather_plan(unsorted_slots, [b10])

    # Copy targeting unknown buffer
    unknown_copy_buf = GatherAllocationPlan(
        nesting_allocations={_ext("a"): NestingInfo(10, 0), _ext("b"): NestingInfo(10, 1)},
        copy_operations=(GatherCopy(_ext("a"), 99, 0, "F64"),),
    )
    with pytest.raises(GatherPlanError, match="unknown buffer_id 99"):
        validate_gather_plan(unknown_copy_buf, [b10])

    # Copy out of range dest_index
    oob_copy = GatherAllocationPlan(
        nesting_allocations={_ext("a"): NestingInfo(10, 0), _ext("b"): NestingInfo(10, 1)},
        copy_operations=(GatherCopy(_ext("a"), 10, 2, "F64"),),
    )
    with pytest.raises(GatherPlanError, match="out of range"):
        validate_gather_plan(oob_copy, [b10])

    # Duplicate copy targeting same slot
    dup_copy = GatherAllocationPlan(
        nesting_allocations={_ext("b"): NestingInfo(10, 1)},
        copy_operations=(
            GatherCopy(_ext("a"), 10, 0, "F64"),
            GatherCopy(_ext("a"), 10, 0, "F64"),
        ),
    )
    with pytest.raises(GatherPlanError, match="duplicate copy_operation"):
        validate_gather_plan(dup_copy, [b10])

    # Slot BOTH nested and copied
    both = GatherAllocationPlan(
        nesting_allocations={_ext("a"): NestingInfo(10, 0), _ext("b"): NestingInfo(10, 1)},
        copy_operations=(GatherCopy(_ext("a"), 10, 0, "F64"),),
        copy_source_groups=(CopySourceGroup(10, _ext("a"), (0,), "F64"),),
    )
    with pytest.raises(GatherPlanError, match="both nested and copied"):
        validate_gather_plan(both, [b10])

    # Slot NEITHER nested nor copied
    missing = GatherAllocationPlan(
        nesting_allocations={_ext("a"): NestingInfo(10, 0)},
        copy_operations=(),
        copy_source_groups=(),
    )
    with pytest.raises(GatherPlanError, match="neither nested nor copied"):
        validate_gather_plan(missing, [b10])

    # Copy with wrong source
    wrong_src = GatherAllocationPlan(
        nesting_allocations={_ext("b"): NestingInfo(10, 1)},
        copy_operations=(GatherCopy(_ext("b"), 10, 0, "F64"),),
        copy_source_groups=(CopySourceGroup(10, _ext("b"), (0,), "F64"),),
    )
    with pytest.raises(GatherPlanError, match="has source"):
        validate_gather_plan(wrong_src, [b10])

    # Copy with wrong element_type
    wrong_type = GatherAllocationPlan(
        nesting_allocations={_ext("b"): NestingInfo(10, 1)},
        copy_operations=(GatherCopy(_ext("a"), 10, 0, "F32"),),
        copy_source_groups=(CopySourceGroup(10, _ext("a"), (0,), "F32"),),
    )
    with pytest.raises(GatherPlanError, match="has element_type"):
        validate_gather_plan(wrong_type, [b10])


def test_validate_rejects_copy_source_group_errors() -> None:
    f1, f2 = _out(1, "field"), _out(2, "field")
    immovable: frozenset[Endpoint] = frozenset({f1, f2})
    buf = GatherBuffer(10, (f1, f2, f1), "F64")
    valid_copies = (
        GatherCopy(f1, 10, 0, "F64"),
        GatherCopy(f2, 10, 1, "F64"),
        GatherCopy(f1, 10, 2, "F64"),
    )

    # Empty dest_indices
    empty_group = GatherAllocationPlan(
        nesting_allocations={},
        copy_operations=valid_copies,
        copy_source_groups=(CopySourceGroup(10, f1, (), "F64"),),
    )
    with pytest.raises(GatherPlanError, match="empty dest_indices"):
        validate_gather_plan(empty_group, [buf], immovable=immovable)

    # Out-of-order copy_source_groups
    wrong_order = GatherAllocationPlan(
        nesting_allocations={},
        copy_operations=valid_copies,
        copy_source_groups=(
            CopySourceGroup(10, f2, (1,), "F64"),
            CopySourceGroup(10, f1, (0, 2), "F64"),
        ),
    )
    with pytest.raises(GatherPlanError, match="not ordered by"):
        validate_gather_plan(wrong_order, [buf], immovable=immovable)

    # Duplicate copy_source_group for same (dest_buffer_id, source)
    dup_group = GatherAllocationPlan(
        nesting_allocations={},
        copy_operations=valid_copies,
        copy_source_groups=(
            CopySourceGroup(10, f1, (0,), "F64"),
            CopySourceGroup(10, f2, (1,), "F64"),
            CopySourceGroup(10, f1, (2,), "F64"),
        ),
    )
    with pytest.raises(GatherPlanError, match="duplicate copy_source_group"):
        validate_gather_plan(dup_group, [buf], immovable=immovable)

    # Missing group / mismatched partition
    missing_group = GatherAllocationPlan(
        nesting_allocations={},
        copy_operations=valid_copies,
        copy_source_groups=(CopySourceGroup(10, f1, (0, 2), "F64"),),
    )
    with pytest.raises(GatherPlanError, match="do not exactly partition"):
        validate_gather_plan(missing_group, [buf], immovable=immovable)

    # Wrong element_type on group
    wrong_group_type = GatherAllocationPlan(
        nesting_allocations={},
        copy_operations=valid_copies,
        copy_source_groups=(
            CopySourceGroup(10, f1, (0, 2), "F32"),
            CopySourceGroup(10, f2, (1,), "F64"),
        ),
    )
    with pytest.raises(GatherPlanError, match="do not exactly partition"):
        validate_gather_plan(wrong_group_type, [buf], immovable=immovable)


def test_validate_rejects_bool_ids_and_indices() -> None:
    # Use buffer_id=1 and indices 0/1 where True==1 and False==0 would otherwise match!
    buf = GatherBuffer(1, (_ext("a"), _ext("a")), "F64")
    immovable: frozenset[Endpoint] = frozenset({_ext("a")})

    # NestingInfo.buffer_id = True
    bad_nest_buf = GatherAllocationPlan(
        nesting_allocations={_ext("a"): NestingInfo(True, 0)},
        copy_operations=(GatherCopy(_ext("a"), 1, 1, "F64"),),
        copy_source_groups=(CopySourceGroup(1, _ext("a"), (1,), "F64"),),
    )
    with pytest.raises(GatherPlanError, match="buffer_id must be an int \\(not bool\\)"):
        validate_gather_plan(bad_nest_buf, [buf])

    # NestingInfo.element_index = False
    bad_nest_idx = GatherAllocationPlan(
        nesting_allocations={_ext("a"): NestingInfo(1, False)},
        copy_operations=(GatherCopy(_ext("a"), 1, 1, "F64"),),
        copy_source_groups=(CopySourceGroup(1, _ext("a"), (1,), "F64"),),
    )
    with pytest.raises(GatherPlanError, match="element_index must be an int \\(not bool\\)"):
        validate_gather_plan(bad_nest_idx, [buf])

    # GatherCopy.dest_buffer_id = True
    bad_copy_buf = GatherAllocationPlan(
        nesting_allocations={},
        copy_operations=(
            GatherCopy(_ext("a"), True, 0, "F64"),
            GatherCopy(_ext("a"), 1, 1, "F64"),
        ),
        copy_source_groups=(CopySourceGroup(1, _ext("a"), (0, 1), "F64"),),
    )
    with pytest.raises(GatherPlanError, match="dest_buffer_id must be an int \\(not bool\\)"):
        validate_gather_plan(bad_copy_buf, [buf], immovable=immovable)

    # GatherCopy.dest_index = False
    bad_copy_idx = GatherAllocationPlan(
        nesting_allocations={},
        copy_operations=(
            GatherCopy(_ext("a"), 1, False, "F64"),
            GatherCopy(_ext("a"), 1, 1, "F64"),
        ),
        copy_source_groups=(CopySourceGroup(1, _ext("a"), (0, 1), "F64"),),
    )
    with pytest.raises(GatherPlanError, match="dest_index must be an int \\(not bool\\)"):
        validate_gather_plan(bad_copy_idx, [buf], immovable=immovable)

    # CopySourceGroup.dest_buffer_id = True
    valid_copies = (
        GatherCopy(_ext("a"), 1, 0, "F64"),
        GatherCopy(_ext("a"), 1, 1, "F64"),
    )
    bad_group_buf = GatherAllocationPlan(
        nesting_allocations={},
        copy_operations=valid_copies,
        copy_source_groups=(CopySourceGroup(True, _ext("a"), (0, 1), "F64"),),
    )
    with pytest.raises(GatherPlanError, match="dest_buffer_id must be an int \\(not bool\\)"):
        validate_gather_plan(bad_group_buf, [buf], immovable=immovable)

    # CopySourceGroup.dest_indices containing bool (False, True)
    bad_group_idx = GatherAllocationPlan(
        nesting_allocations={},
        copy_operations=valid_copies,
        copy_source_groups=(CopySourceGroup(1, _ext("a"), (0, True), "F64"),),
    )
    with pytest.raises(GatherPlanError, match="dest_indices must be ints \\(not bool\\)"):
        validate_gather_plan(bad_group_idx, [buf], immovable=immovable)


# ---------------------------------------------------------------------------
# Linear-scaling O(sum |B|) performance verification
# ---------------------------------------------------------------------------


def test_linear_scaling_1000_buffers_64_slots_heavy_conflicts() -> None:
    num_buffers = 1_000
    slots_per_buffer = 64

    # Construct 1,000 buffers x 64 slots = 64,000 slots with:
    # - 16 globally shared "hot" sources (contested across ALL 1,000 buffers!)
    # - 16 ring-shared sources (shared between neighboring buffers)
    # - 8 intra-buffer duplicates
    # - 8 immovable FieldAccess sources
    # - 16 buffer-unique movable sources (varying slightly by buffer to exercise conflict scoring)
    hot_sources = [OutputRef(i, "hot") for i in range(16)]
    immovable_sources = [OutputRef(10_000 + i, "field") for i in range(8)]
    immovable: frozenset[Endpoint] = frozenset(immovable_sources)

    buffers: list[GatherBuffer] = []
    for b in range(num_buffers):
        ring_sources = [OutputRef(20_000 + ((b + k) % num_buffers), "ring") for k in range(16)]
        unique_count = 16 - (b % 4)
        unique_sources = [OutputRef(100_000 + b * 32 + k, "uniq") for k in range(unique_count)]
        # Pad remaining slots with intra-buffer duplicates of hot/unique sources
        dup_needed = slots_per_buffer - (
            len(hot_sources) + len(ring_sources) + len(immovable_sources) + len(unique_sources)
        )
        dup_sources = [hot_sources[k % len(hot_sources)] for k in range(dup_needed)]
        sources = tuple(
            hot_sources + ring_sources + immovable_sources + unique_sources + dup_sources
        )
        assert len(sources) == slots_per_buffer
        buffers.append(GatherBuffer(buffer_id=b, sources=sources, element_type="F64"))

    t0 = time.perf_counter()
    plan = plan_gather(buffers, immovable=immovable)
    plan_elapsed = time.perf_counter() - t0

    t1 = time.perf_counter()
    validate_gather_plan(plan, buffers, immovable=immovable)
    validate_elapsed = time.perf_counter() - t1

    # Buffer 0 has the highest unique_count (16) and lowest buffer_id -> wins all 16 hot sources.
    for idx, src in enumerate(hot_sources):
        assert plan.nesting_allocations[src] == NestingInfo(buffer_id=0, element_index=idx)

    # Every total slot is accounted for: nested + copies == 64,000.
    assert len(plan.nesting_allocations) + len(plan.copy_operations) == (
        num_buffers * slots_per_buffer
    )
    # O(sum |B|) planner must complete rapidly on 64,000 slots (~0.35s actual).
    assert plan_elapsed < 2.0, f"plan_gather took {plan_elapsed:.3f}s (expected < 2.0s)"
    assert validate_elapsed < 2.0, (
        f"validate_gather_plan took {validate_elapsed:.3f}s (expected < 2.0s)"
    )
