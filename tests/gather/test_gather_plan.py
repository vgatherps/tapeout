"""Unit tests and stress verification for Tapeout's flat bag-of-scalars gather planner."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from typing import cast

import pytest

from tapeout.gather import (
    CopySourceGroup,
    Endpoint,
    GatherAllocationPlan,
    GatherBuffer,
    GatherCopy,
    GatherPlanError,
    HasNodes,
    NestingInfo,
    extract_gather_inputs,
    plan_gather,
    plan_graph_gathers,
    validate_gather_plan,
)
from tapeout.ir import (
    EventRef,
    ExternalRef,
    FieldAccess,
    Graph,
    GraphNode,
    Link,
    NodeCall,
    OutputRef,
    TensorGather,
    TensorIndex,
    TensorSpec,
)
from tests._sample_types import Price, Tick


def _ext(name: str) -> ExternalRef:
    return ExternalRef(name)


def _out(node_id: int, port: str = "value") -> OutputRef:
    return OutputRef(node_id, port)


def _buf(bid: int, *srcs: Link, element_type: str = "F64") -> GatherBuffer:
    return GatherBuffer(buffer_id=bid, sources=srcs, element_type=element_type)


def _plan_and_verify(
    buffers: Sequence[GatherBuffer],
    *,
    immovable: AbstractSet[Endpoint] = frozenset(),
) -> GatherAllocationPlan:
    plan = plan_gather(buffers, immovable=immovable)
    validate_gather_plan(plan, buffers, immovable=immovable)
    return plan


def _plan_source_and_verify(
    source: HasNodes | Sequence[GraphNode],
    *,
    extra_immovable: Iterable[Link] = (),
) -> GatherAllocationPlan:
    plan = plan_graph_gathers(source, extra_immovable=extra_immovable)
    buffers, immovable = extract_gather_inputs(source, extra_immovable=extra_immovable)
    validate_gather_plan(plan, buffers, immovable=immovable)
    return plan


# ---------------------------------------------------------------------------
# Core planner & graph adapter scenarios
# ---------------------------------------------------------------------------


def test_empty_buffers_and_empty_sources() -> None:
    empty = _plan_and_verify([])
    assert empty.nesting_allocations == {}
    assert empty.copy_operations == ()
    assert empty.copy_source_groups == ()

    g = Graph()
    assert _plan_source_and_verify(g) == empty
    assert _plan_source_and_verify(()) == empty

    g.declare_scalar_external("a", "F64")
    g.add_node(NodeCall(definition="Identity", inputs=(("x", _ext("a")),)))
    assert _plan_source_and_verify(g) == empty


def test_single_buffer_and_2d_typed_element_indices() -> None:
    g = Graph()
    g.declare_scalar_external("a", "F64")
    g.declare_scalar_external("b", "F64")
    gid = g.add_node(TensorGather(sources=(_ext("a"), _ext("b")), shape=(2,), element_type="F64"))

    plan = _plan_source_and_verify(g)
    assert plan.get_nesting(_ext("a")) == NestingInfo(gid, 0)
    assert plan.get_nesting(_ext("b")) == NestingInfo(gid, 1)
    assert plan.get_nesting(_ext("unused")) is None
    assert plan.copy_operations == ()
    assert plan.copy_source_groups == ()

    # 2D gather (3x5) uses flat 0..14 typed element_index with zero TypeRegistry / byte offsets.
    g2 = Graph()
    srcs = tuple(_ext(f"s{i}") for i in range(15))
    for s in srcs:
        g2.declare_scalar_external(s.name, "F64")
    gid2 = g2.add_node(TensorGather(sources=srcs, shape=(3, 5), element_type="F64"))
    plan2 = _plan_source_and_verify(g2)
    assert [plan2.nesting_allocations[s] for s in srcs] == [NestingInfo(gid2, i) for i in range(15)]
    assert plan2.copy_operations == ()


def test_duplicate_source_within_one_buffer_first_nests_rest_copy() -> None:
    plan = _plan_and_verify([_buf(10, _ext("x"), _ext("x"), _ext("x"))])
    assert plan.nesting_allocations == {_ext("x"): NestingInfo(10, 0)}
    assert plan.copy_operations == (
        GatherCopy(10, _ext("x"), 1, "F64"),
        GatherCopy(10, _ext("x"), 2, "F64"),
    )
    assert plan.copy_source_groups == (
        CopySourceGroup(10, _ext("x"), (1, 2), "F64", (_ext("x"),)),
    )


def test_conflict_winner_scoring_and_tie_breaking() -> None:
    # Lower id has more uncontested eligible sources (1 vs 0) -> buffer 10 wins.
    plan1 = _plan_and_verify([_buf(10, _ext("a"), _ext("x")), _buf(11, _ext("a"))])
    assert plan1.nesting_allocations[_ext("a")] == NestingInfo(10, 0)
    assert plan1.copy_operations == (GatherCopy(11, _ext("a"), 0, "F64"),)

    # Higher id has more uncontested eligible sources (2 vs 0) -> buffer 11 wins.
    plan2 = _plan_and_verify([_buf(10, _ext("a")), _buf(11, _ext("a"), _ext("x"), _ext("y"))])
    assert plan2.nesting_allocations[_ext("a")] == NestingInfo(11, 0)
    assert plan2.copy_operations == (GatherCopy(10, _ext("a"), 0, "F64"),)

    # Duplicate uncontested source counts once: 10 has 1 distinct (`x`), 11 has 2 (`y`, `z`).
    plan_dup = _plan_and_verify(
        [_buf(10, _ext("a"), _ext("x"), _ext("x")), _buf(11, _ext("a"), _ext("y"), _ext("z"))]
    )
    assert plan_dup.nesting_allocations[_ext("a")] == NestingInfo(11, 0)

    # Immovable sources do not count toward in-place-eligible score.
    imm: frozenset[Endpoint] = frozenset({_out(1, "field"), _out(2, "field")})
    plan_imm = _plan_and_verify(
        [_buf(10, _ext("a"), _out(1, "field"), _out(2, "field")), _buf(11, _ext("a"), _ext("y"))],
        immovable=imm,
    )
    assert plan_imm.nesting_allocations[_ext("a")] == NestingInfo(11, 0)

    # Equal non-zero scores (1 vs 1) break to lower buffer_id 11 over 13.
    plan_tie = _plan_and_verify(
        [_buf(13, _ext("a"), _ext("y")), _buf(11, _ext("a"), _ext("x"))]
    )
    assert plan_tie.nesting_allocations[_ext("a")] == NestingInfo(11, 0)
    assert plan_tie.copy_operations == (GatherCopy(13, _ext("a"), 0, "F64"),)

    # Wide fanout with all zero scores breaks to lowest buffer_id 10.
    plan_fan = _plan_and_verify([_buf(bid, _ext("a")) for bid in range(10, 15)])
    assert plan_fan.nesting_allocations == {_ext("a"): NestingInfo(10, 0)}
    assert [c.dest_buffer_id for c in plan_fan.copy_operations] == [11, 12, 13, 14]


def test_conflict_scoring_counts_only_uncontested_movable_sources() -> None:
    # Regression: 10:[a, s, t], 11:[a, u], 12:[s, t].
    # Only `u` is uncontested, so buffer 11 scores 1 while 10 and 12 score 0 -> `a` nests in 11.
    plan = _plan_and_verify(
        [
            _buf(10, _ext("a"), _ext("s"), _ext("t")),
            _buf(11, _ext("a"), _ext("u")),
            _buf(12, _ext("s"), _ext("t")),
        ]
    )
    assert plan.nesting_allocations == {
        _ext("s"): NestingInfo(10, 1),
        _ext("t"): NestingInfo(10, 2),
        _ext("a"): NestingInfo(11, 0),
        _ext("u"): NestingInfo(11, 1),
    }
    assert plan.copy_operations == (
        GatherCopy(10, _ext("a"), 0, "F64"),
        GatherCopy(12, _ext("s"), 0, "F64"),
        GatherCopy(12, _ext("t"), 1, "F64"),
    )


def test_immovable_views_via_graph_adapter() -> None:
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
                _out(fa_x, "field"),
                _out(ti, "element"),
                _out(fa_y, "field"),
                _ext("b"),
            ),
            shape=(5,),
            element_type="F64",
        )
    )
    plan = _plan_source_and_verify(g)
    assert plan.nesting_allocations == {
        _ext("a"): NestingInfo(gid, 0),
        _ext("b"): NestingInfo(gid, 4),
    }
    assert plan.copy_operations == (
        GatherCopy(gid, _out(fa_x, "field"), 1, "F64"),
        GatherCopy(gid, _out(ti, "element"), 2, "F64"),
        GatherCopy(gid, _out(fa_y, "field"), 3, "F64"),
    )


def test_post_dce_surviving_sequence_and_has_nodes_protocol() -> None:
    # Pre-DCE graph has dead [x, y] before live [x, x]; dead buffer wins `x` via unique `y`.
    g = Graph()
    g.declare_scalar_external("x", "F64")
    g.declare_scalar_external("y", "F64")
    dead_id = g.add_node(
        TensorGather(sources=(_ext("x"), _ext("y")), shape=(2,), element_type="F64")
    )
    live_id = g.add_node(
        TensorGather(sources=(_ext("x"), _ext("x")), shape=(2,), element_type="F64")
    )

    pre_plan = _plan_source_and_verify(g)
    assert pre_plan.nesting_allocations[_ext("x")] == NestingInfo(dead_id, 0)
    assert pre_plan.copy_operations == (
        GatherCopy(live_id, _ext("x"), 0, "F64"),
        GatherCopy(live_id, _ext("x"), 1, "F64"),
    )

    # Post-DCE surviving node sequence remaps live buffer to dense ID 0 and lets it own `x`.
    surviving: tuple[GraphNode, ...] = (g.nodes[live_id],)

    @dataclass(frozen=True)
    class _ReadOnlySnapshot:
        nodes: tuple[GraphNode, ...]

    snap = _ReadOnlySnapshot(nodes=surviving)
    assert isinstance(snap, HasNodes)

    for post_source in (surviving, snap):
        post_plan = _plan_source_and_verify(post_source)
        assert post_plan.nesting_allocations == {_ext("x"): NestingInfo(0, 0)}
        assert post_plan.copy_operations == (GatherCopy(0, _ext("x"), 1, "F64"),)
        assert post_plan.copy_source_groups == (
            CopySourceGroup(0, _ext("x"), (1,), "F64", (_ext("x"),)),
        )


def test_post_dce_shifted_output_id_pin_requires_compacted_id_space() -> None:
    # Pre-DCE graph: dead node 0, producer 1, producer 2 (both port "value"), and gather of both.
    g = Graph()
    g.declare_scalar_external("a", "F64")
    g.declare_scalar_external("b", "F64")
    dead_id = g.add_node(NodeCall(definition="Dead", inputs=(("in", _ext("a")),)))
    prod1_id = g.add_node(NodeCall(definition="Producer1", inputs=(("in", _ext("a")),)))
    prod2_id = g.add_node(NodeCall(definition="Producer2", inputs=(("in", _ext("b")),)))
    gather_id = g.add_node(
        TensorGather(
            sources=(_out(prod1_id, "value"), _out(prod2_id, "value")),
            shape=(2,),
            element_type="F64",
        )
    )
    assert (dead_id, prod1_id, prod2_id, gather_id) == (0, 1, 2, 3)

    # Compacted post-DCE sequence drops dead node 0: producers 1 and 2 shift to IDs 0 and 1,
    # and the gather shifts to ID 2 with remapped source OutputRefs.
    old_to_new = {prod1_id: 0, prod2_id: 1, gather_id: 2}
    compacted_nodes: tuple[GraphNode, ...] = (
        g.nodes[prod1_id],
        g.nodes[prod2_id],
        TensorGather(
            sources=(_out(0, "value"), _out(1, "value")),
            shape=(2,),
            element_type="F64",
        ),
    )

    pre_dce_prod1_pin = _out(prod1_id, "value")  # OutputRef(1, "value") in pre-DCE space
    remapped_prod1_pin = _out(old_to_new[pre_dce_prod1_pin.node_id], pre_dce_prod1_pin.port)
    assert pre_dce_prod1_pin == OutputRef(1, "value")
    assert remapped_prod1_pin == OutputRef(0, "value")

    # Passing the remapped OutputRef(0, "value") pins producer 1 (copy at slot 0; producer 2 nests).
    plan_remapped = _plan_source_and_verify(compacted_nodes, extra_immovable={remapped_prod1_pin})
    assert plan_remapped.nesting_allocations == {_out(1, "value"): NestingInfo(2, 1)}
    assert plan_remapped.copy_operations == (GatherCopy(2, _out(0, "value"), 0, "F64"),)
    assert plan_remapped.copy_source_groups == (
        CopySourceGroup(2, _out(0, "value"), (0,), "F64", (_out(0, "value"),)),
    )

    # Passing un-remapped OutputRef(1, "value") silently pins shifted producer 2 instead.
    plan_unremapped = _plan_source_and_verify(compacted_nodes, extra_immovable={pre_dce_prod1_pin})
    assert plan_unremapped.nesting_allocations == {_out(0, "value"): NestingInfo(2, 0)}
    assert plan_unremapped.copy_operations == (GatherCopy(2, _out(1, "value"), 1, "F64"),)
    assert plan_unremapped.copy_source_groups == (
        CopySourceGroup(2, _out(1, "value"), (1,), "F64", (_out(1, "value"),)),
    )


def test_extra_immovable_canonicalizes_typed_event_refs() -> None:
    # Generated externals expose x.ref = EventRef(x, x) and
    # x.trigger_like(tick).ref = EventRef(tick, x); both must pin x, NOT tick.
    g = Graph()
    x = g.add_external("x", Price)
    tick = g.add_external("tick", Tick)
    x_on_tick = x.trigger_like(tick)

    assert x.ref == EventRef(trigger=_ext("x"), data=_ext("x"))
    assert x_on_tick.ref == EventRef(trigger=_ext("tick"), data=_ext("x"))
    gid = g.add_node(
        TensorGather(sources=(x_on_tick.ref, tick.ref), shape=(2,), element_type="Price")
    )

    for pin in (x.ref, x_on_tick.ref):
        _, immovable = extract_gather_inputs(g, extra_immovable={pin})
        assert immovable == frozenset({_ext("x")})
        plan = _plan_source_and_verify(g, extra_immovable={pin})
        assert plan.nesting_allocations == {_ext("tick"): NestingInfo(gid, 1)}
        assert plan.get_nesting(x.ref) is None
        assert plan.get_nesting(tick.ref) == NestingInfo(gid, 1)
        assert plan.copy_operations == (GatherCopy(gid, _ext("x"), 0, "Price"),)
        assert plan.copy_source_groups == (
            CopySourceGroup(gid, _ext("x"), (0,), "Price", (x_on_tick.ref,)),
        )


def test_event_ref_canonicalization_and_trigger_preservation() -> None:
    g = Graph()
    g.declare_scalar_external("clk", "F64")
    g.declare_scalar_external("x", "F64")
    g.declare_scalar_external("point", "Point")

    prod_id = g.add_node(NodeCall(definition="Producer", inputs=(("in", _ext("x")),)))
    trig_id = g.add_node(NodeCall(definition="Clock", inputs=(("in", _ext("clk")),)))
    fa_id = g.add_node(FieldAccess(source=_ext("point"), field_name="x", field_type="F64"))

    linked_node = EventRef(trigger=_out(trig_id, "trigger"), data=_out(prod_id, "value"))
    native_node = EventRef(trigger=_out(prod_id, "tick"), data=_out(prod_id, "tick"))
    linked_ext = EventRef(trigger=_ext("clk"), data=_ext("x"))
    immovable_ev = EventRef(trigger=_ext("clk"), data=_out(fa_id, "field"))

    prod_val = _out(prod_id, "value")
    gid = g.add_node(
        TensorGather(
            sources=(linked_node, prod_val, native_node, linked_ext, _ext("x"), immovable_ev),
            shape=(6,),
            element_type="F64",
        )
    )
    plan = _plan_source_and_verify(g)
    assert plan.get_nesting(linked_node) == NestingInfo(gid, 0)
    assert plan.get_nesting(prod_val) == NestingInfo(gid, 0)
    assert plan.get_nesting(native_node) == NestingInfo(gid, 2)
    assert plan.get_nesting(linked_ext) == NestingInfo(gid, 3)
    assert plan.get_nesting(immovable_ev) is None
    assert plan.copy_source_groups == (
        CopySourceGroup(gid, prod_val, (1,), "F64", (linked_node, prod_val)),
        CopySourceGroup(gid, _ext("x"), (4,), "F64", (linked_ext, _ext("x"))),
        CopySourceGroup(gid, _out(fa_id, "field"), (5,), "F64", (immovable_ev,)),
    )

    # Trigger only on nested slot, plus multiple distinct triggers deduped in first-seen order.
    ev1 = EventRef(trigger=_ext("clk1"), data=_ext("x"))
    ev2 = EventRef(trigger=_ext("clk2"), data=_ext("x"))
    assert _plan_and_verify([_buf(10, ev1, _ext("x"))]).copy_source_groups == (
        CopySourceGroup(10, _ext("x"), (1,), "F64", (ev1, _ext("x"))),
    )
    assert _plan_and_verify([_buf(10, ev1, ev2, ev1)]).copy_source_groups == (
        CopySourceGroup(10, _ext("x"), (1, 2), "F64", (ev1, ev2)),
    )
    assert _plan_and_verify([_buf(20, _ext("x"), ev1, ev2, _ext("x"))]).copy_source_groups == (
        CopySourceGroup(20, _ext("x"), (1, 2, 3), "F64", (_ext("x"), ev1, ev2)),
    )


def test_copy_source_groups_ordering_and_mixed_element_types() -> None:
    f1, f2, f3 = _out(1, "field"), _out(2, "field"), _out(3, "field")
    b10 = _buf(10, f1, f2, f1, f3, f2, element_type="F32")
    b20 = _buf(20, _ext("p"), f2, _ext("p"), f1, element_type="Point")
    plan = _plan_and_verify([b20, b10], immovable=frozenset({f1, f2, f3}))
    assert plan.nesting_allocations == {_ext("p"): NestingInfo(20, 0)}
    assert plan.copy_source_groups == (
        CopySourceGroup(10, f1, (0, 2), "F32", (f1,)),
        CopySourceGroup(10, f2, (1, 4), "F32", (f2,)),
        CopySourceGroup(10, f3, (3,), "F32", (f3,)),
        CopySourceGroup(20, f2, (1,), "Point", (f2,)),
        CopySourceGroup(20, _ext("p"), (2,), "Point", (_ext("p"),)),
        CopySourceGroup(20, f1, (3,), "Point", (f1,)),
    )


def test_unsorted_buffer_input_determinism_and_immutability() -> None:
    buffers = [
        _buf(30, _ext("s0"), _ext("s1"), _ext("u30")),
        _buf(10, _ext("s0"), _ext("s1"), _ext("s0")),
        _buf(20, _ext("s1"), _ext("u20a"), _ext("u20b")),
    ]
    plan_a = _plan_and_verify(buffers)
    plan_b = _plan_and_verify(list(reversed(buffers)))
    plan_c = _plan_and_verify([buffers[1], buffers[2], buffers[0]])

    assert plan_a == plan_b == plan_c
    assert list(plan_a.nesting_allocations.items()) == list(plan_b.nesting_allocations.items())
    assert list(plan_a.nesting_allocations.items()) == list(plan_c.nesting_allocations.items())

    with pytest.raises(TypeError):
        mapping = cast(dict[Endpoint, NestingInfo], plan_a.nesting_allocations)
        mapping[_ext("new")] = NestingInfo(0, 0)


def test_input_validation_errors() -> None:
    dup = [_buf(5, _ext("a")), _buf(5, _ext("b"))]
    with pytest.raises(GatherPlanError, match="duplicate gather buffer_id 5"):
        plan_gather(dup)
    with pytest.raises(GatherPlanError, match="duplicate gather buffer_id 5"):
        validate_gather_plan(GatherAllocationPlan(), dup)

    for bad_args, match in [
        ((-1, (_ext("a"),), "F64"), "non-negative int"),
        ((True, (_ext("a"),), "F64"), "buffer_id must be an int"),
        ((cast(int, 1.5), (_ext("a"),), "F64"), "buffer_id must be an int"),
        ((0, (), "F64"), "at least one source"),
        ((0, (_ext("a"),), ""), "element_type must be non-empty"),
    ]:
        with pytest.raises(GatherPlanError, match=match):
            GatherBuffer(*bad_args)


# ---------------------------------------------------------------------------
# Independent verifier (validate_gather_plan) negative test table
# ---------------------------------------------------------------------------

_A, _B, _S, _T, _U, _X = (_ext(k) for k in ("a", "b", "s", "t", "u", "x"))
_F1, _F2 = _out(1, "field"), _out(2, "field")
_IMM: frozenset[Endpoint] = frozenset({_F1, _F2})
_IMM_X: frozenset[Endpoint] = frozenset({_X})
_EV1, _EV2 = EventRef(_ext("clk1"), _X), EventRef(_ext("clk2"), _X)
_A_B = [_buf(10, _A)]
_AB = [_buf(10, _A, _B)]
_X1 = [_buf(1, _X)]
_XX1 = [_buf(1, _X, _X)]
_F12 = [_buf(10, _F1, _F2, _F1)]


def _c(bid: int, src: Endpoint, idx: int, ty: str = "F64") -> GatherCopy:
    return GatherCopy(bid, src, idx, ty)


def _g(
    bid: int, src: Endpoint, idxs: tuple[int, ...], links: tuple[Link, ...] | None = None,
    ty: str = "F64",
) -> CopySourceGroup:
    return CopySourceGroup(bid, src, idxs, ty, links if links is not None else (src,))


def _p(
    nest: dict[Endpoint, NestingInfo] | None = None,
    copies: tuple[GatherCopy, ...] = (),
    groups: tuple[CopySourceGroup, ...] = (),
) -> GatherAllocationPlan:
    return GatherAllocationPlan(nest or {}, copies, groups)


_F12_CPY = (_c(10, _F1, 0), _c(10, _F2, 1), _c(10, _F1, 2))
_N = NestingInfo
_NO_IMM: frozenset[Endpoint] = frozenset()

_INVALID_CASES: list[
    tuple[str, Sequence[GatherBuffer], frozenset[Endpoint], GatherAllocationPlan, str]
] = [
    ("immovable_nested", _A_B, frozenset({_A}), _p({_A: _N(10, 0)}), "immovable source"),
    ("nesting_bool_coords", _X1, _NO_IMM, _p({_X: _N(True, False)}), "nesting buffer_id"),
    ("nesting_bool_index", _X1, _NO_IMM, _p({_X: _N(1, False)}), "nesting element_index"),
    ("nesting_float_buf", _X1, _NO_IMM, _p({_X: _N(cast(int, 1.0), 0)}), "nesting buffer_id"),
    ("nesting_float_index", _X1, _NO_IMM, _p({_X: _N(1, cast(int, 0.0))}), "nesting element_index"),
    ("nesting_unknown_buf", _A_B, _NO_IMM, _p({_A: _N(99, 0)}), "unknown buffer_id 99"),
    ("nesting_oob_index", _A_B, _NO_IMM, _p({_A: _N(10, 5)}), "out of range"),
    ("nesting_collision", _AB, _NO_IMM, _p({_A: _N(10, 0), _B: _N(10, 0)}), "multiple sources"),
    ("nesting_reversed_order", [_buf(0, _A, _B)], _NO_IMM,
     _p({_B: _N(0, 1), _A: _N(0, 0)}), "strictly increasing"),
    ("nesting_src_mismatch", _AB, _NO_IMM, _p({_B: _N(10, 0)}), "does not match"),
    ("nesting_not_first", [_buf(10, _A, _A, _B)], _NO_IMM,
     _p({_A: _N(10, 1), _B: _N(10, 2)}, (_c(10, _A, 0),), (_g(10, _A, (0,)),)),
     "first occurrence is 0"),
    ("copy_bool_buf", _X1, _IMM_X,
     _p(copies=(_c(True, _X, 0),), groups=(_g(1, _X, (0,)),)), "copy dest_buffer_id"),
    ("copy_bool_index", _X1, _IMM_X,
     _p(copies=(_c(1, _X, False),), groups=(_g(1, _X, (0,)),)), "copy dest_index"),
    ("copy_float_buf", _X1, _IMM_X,
     _p(copies=(_c(cast(int, 1.0), _X, 0),), groups=(_g(1, _X, (0,)),)), "copy dest_buffer_id"),
    ("copy_float_index", _X1, _IMM_X,
     _p(copies=(_c(1, _X, cast(int, 0.0)),), groups=(_g(1, _X, (0,)),)), "copy dest_index"),
    ("copies_unsorted_bufs", [_buf(10, _A), _buf(20, _A, element_type="F32")], _NO_IMM,
     _p(copies=(_c(20, _A, 0, "F32"), _c(10, _A, 0))), "not sorted"),
    ("copies_unsorted_slots", _AB, _NO_IMM,
     _p(copies=(_c(10, _B, 1), _c(10, _A, 0))), "not sorted"),
    ("copy_unknown_buf", _A_B, _NO_IMM,
     _p({_A: _N(10, 0)}, (_c(99, _A, 0),)), "unknown buffer_id 99"),
    ("copy_oob_index", _A_B, _NO_IMM, _p({_A: _N(10, 0)}, (_c(10, _A, 1),)), "out of range"),
    ("copy_duplicate_slot", _AB, _NO_IMM,
     _p({_B: _N(10, 1)}, (_c(10, _A, 0), _c(10, _A, 0))), "duplicate copy_operation"),
    ("slot_both_nested_copied", _AB, _NO_IMM,
     _p({_A: _N(10, 0), _B: _N(10, 1)}, (_c(10, _A, 0),)), "both nested and copied"),
    ("slot_uncovered", _AB, _NO_IMM, _p({_A: _N(10, 0)}), "neither nested nor copied"),
    ("copy_wrong_source", _AB, _NO_IMM, _p({_B: _N(10, 1)}, (_c(10, _B, 0),)), "has source"),
    ("copy_wrong_type", _AB, _NO_IMM,
     _p({_B: _N(10, 1)}, (_c(10, _A, 0, "F32"),)), "has element_type"),
    ("copy_only_movable", [_buf(0, _A)], _NO_IMM,
     _p(copies=(_c(0, _A, 0),), groups=(_g(0, _A, (0,)),)), "missing from nesting_allocations"),
    ("wrong_tie_break", [_buf(0, _A), _buf(1, _A)], _NO_IMM,
     _p({_A: _N(1, 0)}, (_c(0, _A, 0),), (_g(0, _A, (0,)),)), "expected winner"),
    ("wrong_conflict_winner", [_buf(10, _A, _S, _T), _buf(11, _A, _U), _buf(12, _S, _T)], _NO_IMM,
     _p(
         {_A: _N(10, 0), _S: _N(10, 1), _T: _N(10, 2), _U: _N(11, 1)},
         (_c(11, _A, 0), _c(12, _S, 0), _c(12, _T, 1)),
         (_g(11, _A, (0,)), _g(12, _S, (0,)), _g(12, _T, (1,))),
     ), "expected winner"),
    ("group_bool_buf", _X1, _IMM_X,
     _p(copies=(_c(1, _X, 0),), groups=(_g(True, _X, (0,)),)), "copy_source_group dest_buffer_id"),
    ("group_float_buf", _X1, _IMM_X,
     _p(copies=(_c(1, _X, 0),), groups=(_g(cast(int, 1.0), _X, (0,)),)),
     "copy_source_group dest_buffer_id"),
    ("group_bool_first_index", _X1, _IMM_X,
     _p(copies=(_c(1, _X, 0),), groups=(_g(1, _X, (False,)),)), "copy_source_group dest_index"),
    ("group_float_first_index", _X1, _IMM_X,
     _p(copies=(_c(1, _X, 0),), groups=(_g(1, _X, (cast(int, 0.0),)),)),
     "copy_source_group dest_index"),
    ("group_bool_later_index", _XX1, _IMM_X,
     _p(copies=(_c(1, _X, 0), _c(1, _X, 1)), groups=(_g(1, _X, (0, True)),)),
     "copy_source_group dest_index"),
    ("group_float_later_index", _XX1, _IMM_X,
     _p(copies=(_c(1, _X, 0), _c(1, _X, 1)), groups=(_g(1, _X, (0, cast(int, 1.0))),)),
     "copy_source_group dest_index"),
    ("group_empty_indices", _F12, _IMM,
     _p(copies=_F12_CPY, groups=(_g(10, _F1, ()),)), "empty dest_indices"),
    ("group_out_of_order", _F12, _IMM,
     _p(copies=_F12_CPY, groups=(_g(10, _F2, (1,)), _g(10, _F1, (0, 2)))), "not ordered by"),
    ("group_duplicate_src", _F12, _IMM,
     _p(copies=_F12_CPY, groups=(_g(10, _F1, (0,)), _g(10, _F2, (1,)), _g(10, _F1, (2,)))),
     "duplicate copy_source_group"),
    ("group_missing_partition", _F12, _IMM,
     _p(copies=_F12_CPY, groups=(_g(10, _F1, (0, 2)),)), "do not exactly partition"),
    ("group_wrong_type", _F12, _IMM,
     _p(copies=_F12_CPY, groups=(_g(10, _F1, (0, 2), ty="F32"), _g(10, _F2, (1,)))),
     "do not exactly partition"),
    ("orig_links_drop_nested", [_buf(10, _EV1, _X)], _NO_IMM,
     _p({_X: _N(10, 0)}, (_c(10, _X, 1),), (_g(10, _X, (1,), (_X,)),)), "original_links"),
    ("orig_links_wrong_order", [_buf(10, _EV1, _X)], _NO_IMM,
     _p({_X: _N(10, 0)}, (_c(10, _X, 1),), (_g(10, _X, (1,), (_X, _EV1)),)), "original_links"),
    ("orig_links_duplicates", [_buf(10, _EV1, _EV2, _EV1)], _NO_IMM,
     _p({_X: _N(10, 0)}, (_c(10, _X, 1), _c(10, _X, 2)),
        (_g(10, _X, (1, 2), (_EV1, _EV2, _EV1)),)), "original_links"),
]


@pytest.mark.parametrize(
    ("buffers", "immovable", "plan", "error_match"),
    [case[1:] for case in _INVALID_CASES],
    ids=[case[0] for case in _INVALID_CASES],
)
def test_validate_gather_plan_rejects_invalid_plans(
    buffers: Sequence[GatherBuffer],
    immovable: frozenset[Endpoint],
    plan: GatherAllocationPlan,
    error_match: str,
) -> None:
    with pytest.raises(GatherPlanError, match=error_match):
        validate_gather_plan(plan, buffers, immovable=immovable)


# ---------------------------------------------------------------------------
# Large-scale stress verification (1,000 buffers x 64 slots, heavy conflicts)
# ---------------------------------------------------------------------------


def test_stress_1000_buffers_64_slots_heavy_conflicts() -> None:
    num_buffers, slots_per_buffer = 1_000, 64
    hot_sources = [OutputRef(i, "hot") for i in range(16)]
    immovable_sources = [OutputRef(10_000 + i, "field") for i in range(8)]
    immovable: frozenset[Endpoint] = frozenset(immovable_sources)

    buffers: list[GatherBuffer] = []
    expected_unique_total = 0
    for b in range(num_buffers):
        ring_sources = [OutputRef(20_000 + ((b + k) % num_buffers), "ring") for k in range(16)]
        unique_count = 16 - (b % 4)
        expected_unique_total += unique_count
        unique_sources = [OutputRef(100_000 + b * 32 + k, "uniq") for k in range(unique_count)]
        dup_needed = slots_per_buffer - (
            len(hot_sources) + len(ring_sources) + len(immovable_sources) + len(unique_sources)
        )
        dup_sources = [hot_sources[k % len(hot_sources)] for k in range(dup_needed)]
        sources = tuple(
            hot_sources + ring_sources + immovable_sources + unique_sources + dup_sources
        )
        assert len(sources) == slots_per_buffer
        buffers.append(GatherBuffer(buffer_id=b, sources=sources, element_type="F64"))

    plan = _plan_and_verify(buffers, immovable=immovable)

    for idx, src in enumerate(hot_sources):
        assert plan.nesting_allocations[src] == NestingInfo(0, idx)
    assert all(imm not in plan.nesting_allocations for imm in immovable_sources)

    expected_nestings = len(hot_sources) + num_buffers + expected_unique_total
    assert len(plan.nesting_allocations) == expected_nestings
    assert len(plan.copy_operations) == num_buffers * slots_per_buffer - expected_nestings

    buf1_hot0 = [
        g for g in plan.copy_source_groups if g.dest_buffer_id == 1 and g.source == hot_sources[0]
    ]
    assert buf1_hot0 == [CopySourceGroup(1, hot_sources[0], (0, 55), "F64", (hot_sources[0],))]
