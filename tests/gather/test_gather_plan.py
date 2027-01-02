"""Unit tests and stress verification for Tapeout's flat bag-of-scalars gather planner."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass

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
from tests._sample_types import Price


def _ext(name: str) -> ExternalRef:
    return ExternalRef(name)


def _out(node_id: int, port: str = "value") -> OutputRef:
    return OutputRef(node_id, port)


def _buf(bid: int, *srcs: Endpoint, element_type: str = "F64") -> GatherBuffer:
    return GatherBuffer(buffer_id=bid, sources=srcs, element_type=element_type)


def _plan_and_verify(
    buffers: Sequence[GatherBuffer], *, immovable: AbstractSet[Endpoint] = frozenset()
) -> GatherAllocationPlan:
    plan = plan_gather(buffers, immovable=immovable)
    validate_gather_plan(plan, buffers, immovable=immovable)
    return plan


def _plan_source_and_verify(
    source: HasNodes | Mapping[int, GraphNode], *, extra_immovable: Iterable[Link] = ()
) -> GatherAllocationPlan:
    plan = plan_graph_gathers(source, extra_immovable=extra_immovable)
    buffers, immovable = extract_gather_inputs(source, extra_immovable=extra_immovable)
    validate_gather_plan(plan, buffers, immovable=immovable)
    return plan


def test_empty_single_2d_and_duplicate_sources() -> None:
    empty = _plan_and_verify([])
    assert empty == GatherAllocationPlan()
    g = Graph()
    assert _plan_source_and_verify(g) == _plan_source_and_verify({}) == empty
    g.declare_scalar_external("a", "F64")
    g.add_node(NodeCall(definition="Identity", inputs=(("x", _ext("a")),)))
    assert _plan_source_and_verify(g) == empty

    # Single 1D buffer & 2D (3x5) flat element indices
    g.declare_scalar_external("b", "F64")
    gid = g.add_node(TensorGather(sources=(_ext("a"), _ext("b")), shape=(2,), element_type="F64"))
    plan = _plan_source_and_verify(g)
    assert plan.get_nesting(_ext("a")) == NestingInfo(gid, 0)
    assert plan.get_nesting(_ext("b")) == NestingInfo(gid, 1)
    assert plan.get_nesting(_ext("unused")) is None and plan.copy_operations == ()

    g2 = Graph()
    srcs = tuple(_ext(f"s{i}") for i in range(15))
    for s in srcs:
        g2.declare_scalar_external(s.name, "F64")
    gid2 = g2.add_node(TensorGather(sources=srcs, shape=(3, 5), element_type="F64"))
    plan2 = _plan_source_and_verify(g2)
    assert [plan2.nesting_allocations[s] for s in srcs] == [NestingInfo(gid2, i) for i in range(15)]

    # Duplicate source within one buffer: first nests, rest copy
    dup = _plan_and_verify([_buf(10, _ext("x"), _ext("x"), _ext("x"))])
    assert dup.nesting_allocations == {_ext("x"): NestingInfo(10, 0)}
    assert dup.copy_operations == (
        GatherCopy(10, _ext("x"), 1, "F64"),
        GatherCopy(10, _ext("x"), 2, "F64"),
    )
    assert dup.copy_source_groups == (CopySourceGroup(10, _ext("x"), (1, 2), "F64"),)


def test_conflict_winner_scoring_and_tie_breaking() -> None:
    a, x, y, z, s, t, u = (_ext(k) for k in "axyzstu")
    # Uncontested count wins regardless of buffer_id order
    p1 = _plan_and_verify([_buf(10, a, x), _buf(11, a)])
    assert p1.nesting_allocations[a] == NestingInfo(10, 0)
    assert p1.copy_operations == (GatherCopy(11, a, 0, "F64"),)

    p2 = _plan_and_verify([_buf(10, a), _buf(11, a, x, y)])
    assert p2.nesting_allocations[a] == NestingInfo(11, 0)
    # Duplicate uncontested source counts once
    p_dup = _plan_and_verify([_buf(10, a, x, x), _buf(11, a, y, z)])
    assert p_dup.nesting_allocations[a] == NestingInfo(11, 0)
    # Immovable sources excluded from score
    imm: frozenset[Endpoint] = frozenset({_out(1, "field"), _out(2, "field")})
    assert (
        _plan_and_verify(
            [_buf(10, a, _out(1, "field"), _out(2, "field")), _buf(11, a, y)], immovable=imm
        ).nesting_allocations[a]
        == NestingInfo(11, 0)
    )
    # Ties break to lowest buffer_id
    p_tie = _plan_and_verify([_buf(13, a, y), _buf(11, a, x)])
    assert p_tie.nesting_allocations[a] == NestingInfo(11, 0)
    p_fan = _plan_and_verify([_buf(bid, a) for bid in range(10, 15)])
    assert p_fan.nesting_allocations == {a: NestingInfo(10, 0)}
    assert [c.dest_buffer_id for c in p_fan.copy_operations] == [11, 12, 13, 14]
    # Contested sources do not count: only `u` is uncontested -> buffer 11 wins `a`
    p_unc = _plan_and_verify([_buf(10, a, s, t), _buf(11, a, u), _buf(12, s, t)])
    assert p_unc.nesting_allocations == {
        s: NestingInfo(10, 1), t: NestingInfo(10, 2), a: NestingInfo(11, 0), u: NestingInfo(11, 1),
    }


def test_immovable_views_and_event_ref_pins() -> None:
    g = Graph()
    g.declare_scalar_external("a", "F64")
    g.declare_scalar_external("b", "F64")
    g.declare_scalar_external("point", "Point")
    g.declare_tensor_external("t", "F64", (4,))
    fa_x = g.add_node(FieldAccess(source=_ext("point"), field_name="x", field_type="F64"))
    element = TensorIndex(TensorSpec(_ext("t"), (4,)), (2,), "F64")
    ti = g.add_node(element)
    gid = g.add_node(
        TensorGather(
            sources=(_ext("a"), _out(fa_x, "field"), _out(ti, "element"), _ext("b"), element),
            shape=(5,),
            element_type="F64",
        )
    )
    plan = _plan_source_and_verify(g)
    assert plan.nesting_allocations == {
        _ext("a"): NestingInfo(gid, 0),
        _ext("b"): NestingInfo(gid, 3),
    }
    assert plan.copy_operations == (
        GatherCopy(gid, _out(fa_x, "field"), 1, "F64"),
        GatherCopy(gid, _out(ti, "element"), 2, "F64"),
        GatherCopy(gid, element, 4, "F64"),
    )

    # EventRef pins canonicalize to data endpoint without pinning trigger
    g2 = Graph()
    x, tick = g2.add_external("x", Price), g2.add_external("tick", Price)
    gid2 = g2.add_node(TensorGather((_ext("x"), _ext("tick")), (2,), "Price"))
    for pin in (x.ref, x.trigger_like(tick).ref):
        _, immovable = extract_gather_inputs(g2, extra_immovable={pin})
        assert immovable == frozenset({_ext("x")})
        p2 = _plan_source_and_verify(g2, extra_immovable={pin})
        assert p2.nesting_allocations == {_ext("tick"): NestingInfo(gid2, 1)}
        assert p2.get_nesting(x.ref) is None and p2.get_nesting(tick.ref) == NestingInfo(gid2, 1)

    g3 = Graph()
    val, trig = _out(g3.add_node(NodeCall("Producer"))), _out(g3.add_node(NodeCall("Clock")))
    gid3 = g3.add_node(TensorGather((val, trig, val), (3,), "F64"))
    out_pin = EventRef(trig, val)
    p3 = _plan_source_and_verify(g3, extra_immovable={out_pin})
    assert p3.get_nesting(out_pin) is None
    assert p3.nesting_allocations == {trig: NestingInfo(gid3, 1)}
    assert p3.copy_source_groups == (CopySourceGroup(gid3, val, (0, 2), "F64"),)


def test_post_dce_sparse_mapping_has_nodes_protocol_and_original_id_pins() -> None:
    g = Graph()
    for name in ("x", "y", "a", "b"):
        g.declare_scalar_external(name, "F64")
    dead_id = g.add_node(TensorGather((_ext("x"), _ext("y"), _ext("a"), _ext("b")), (4,), "F64"))
    prod1_id = g.add_node(NodeCall(definition="Producer1", inputs=(("in", _ext("a")),)))
    prod2_id = g.add_node(NodeCall(definition="Producer2", inputs=(("in", _ext("b")),)))
    live_id = g.add_node(
        TensorGather(
            (_ext("x"), _ext("x"), _out(prod1_id, "value"), _out(prod2_id, "value")), (4,), "F64"
        )
    )
    assert _plan_source_and_verify(g).nesting_allocations[_ext("x")] == NestingInfo(dead_id, 0)

    surviving: dict[int, GraphNode] = {
        live_id: g.nodes[live_id], prod2_id: g.nodes[prod2_id], prod1_id: g.nodes[prod1_id],
    }

    @dataclass(frozen=True)
    class _ReadOnlySnapshot:
        nodes: Mapping[int, GraphNode]

    snap = _ReadOnlySnapshot(nodes=surviving)
    assert isinstance(snap, HasNodes)
    prod1_pin = _out(prod1_id, "value")
    for post_source in (surviving, snap):
        post_plan = _plan_source_and_verify(post_source, extra_immovable={prod1_pin})
        assert post_plan.nesting_allocations == {
            _ext("x"): NestingInfo(live_id, 0), _out(prod2_id, "value"): NestingInfo(live_id, 3),
        }
        assert post_plan.copy_operations == (
            GatherCopy(live_id, _ext("x"), 1, "F64"), GatherCopy(live_id, prod1_pin, 2, "F64"),
        )


def test_copy_source_groups_ordering_determinism_and_input_errors() -> None:
    f1, f2, f3 = _out(1, "field"), _out(2, "field"), _out(3, "field")
    b10 = _buf(10, f1, f2, f1, f3, f2, element_type="F32")
    b20 = _buf(20, _ext("p"), f2, _ext("p"), f1, element_type="Point")
    plan = _plan_and_verify([b20, b10], immovable=frozenset({f1, f2, f3}))
    assert plan.nesting_allocations == {_ext("p"): NestingInfo(20, 0)}
    assert plan.copy_source_groups == (
        CopySourceGroup(10, f1, (0, 2), "F32"),
        CopySourceGroup(10, f2, (1, 4), "F32"),
        CopySourceGroup(10, f3, (3,), "F32"),
        CopySourceGroup(20, f2, (1,), "Point"),
        CopySourceGroup(20, _ext("p"), (2,), "Point"),
        CopySourceGroup(20, f1, (3,), "Point"),
    )

    buffers = [
        _buf(30, _ext("s0"), _ext("s1"), _ext("u30")),
        _buf(10, _ext("s0"), _ext("s1"), _ext("s0")),
        _buf(20, _ext("s1"), _ext("u20a"), _ext("u20b")),
    ]
    p_a, p_b = _plan_and_verify(buffers), _plan_and_verify(list(reversed(buffers)))
    assert p_a == p_b
    assert list(p_a.nesting_allocations.items()) == list(p_b.nesting_allocations.items())

    dup = [_buf(5, _ext("a")), _buf(5, _ext("b"))]
    with pytest.raises(GatherPlanError, match="duplicate gather buffer_id 5"):
        plan_gather(dup)
    with pytest.raises(GatherPlanError, match="duplicate gather buffer_id 5"):
        validate_gather_plan(GatherAllocationPlan(), dup)
    for err_match, buf_id, srcs, elem_type in (
        ("non-negative int", -1, (_ext("a"),), "F64"),
        ("buffer_id must be an int", True, (_ext("a"),), "F64"),
        ("at least one source", 0, (), "F64"),
        ("element_type must be non-empty", 0, (_ext("a"),), ""),
    ):
        with pytest.raises(GatherPlanError, match=err_match):
            GatherBuffer(buf_id, srcs, elem_type)


@dataclass(frozen=True)
class _InvalidCase:
    name: str
    buffers: tuple[GatherBuffer, ...]
    immovable: frozenset[Endpoint]
    plan: GatherAllocationPlan
    match: str


_A, _B, _S, _T, _U = (_ext(k) for k in ("a", "b", "s", "t", "u"))
_F1, _F2 = _out(1, "field"), _out(2, "field")
_IMMOVABLE_FIELDS: frozenset[Endpoint] = frozenset({_F1, _F2})
_NO_IMMOVABLE: frozenset[Endpoint] = frozenset()
_BUF_A = (_buf(10, _A),)
_BUF_AB = (_buf(10, _A, _B),)
_BUF_FIELDS = (_buf(10, _F1, _F2, _F1),)


def _copy(bid: int, src: Endpoint, idx: int, ty: str = "F64") -> GatherCopy:
    return GatherCopy(bid, src, idx, ty)


def _group(bid: int, src: Endpoint, idxs: tuple[int, ...], ty: str = "F64") -> CopySourceGroup:
    return CopySourceGroup(bid, src, idxs, ty)


def _plan(
    nest: dict[Endpoint, NestingInfo] | None = None,
    copies: tuple[GatherCopy, ...] = (),
    groups: tuple[CopySourceGroup, ...] = (),
) -> GatherAllocationPlan:
    return GatherAllocationPlan(nest or {}, copies, groups)


_FIELD_COPIES = (_copy(10, _F1, 0), _copy(10, _F2, 1), _copy(10, _F1, 2))

_INVALID_CASES: tuple[_InvalidCase, ...] = (
    _InvalidCase(
        "immovable_nested", _BUF_A, frozenset({_A}), _plan({_A: NestingInfo(10, 0)}), "immovable",
    ),
    _InvalidCase(
        "nesting_unknown_buf",
        _BUF_A,
        _NO_IMMOVABLE,
        _plan({_A: NestingInfo(99, 0)}),
        "unknown buffer_id",
    ),
    _InvalidCase(
        "nesting_oob", _BUF_A, _NO_IMMOVABLE, _plan({_A: NestingInfo(10, 5)}), "out of range",
    ),
    _InvalidCase(
        "nesting_collision",
        _BUF_AB,
        _NO_IMMOVABLE,
        _plan({_A: NestingInfo(10, 0), _B: NestingInfo(10, 0)}),
        "multiple sources",
    ),
    _InvalidCase(
        "nesting_order",
        (_buf(0, _A, _B),),
        _NO_IMMOVABLE,
        _plan({_B: NestingInfo(0, 1), _A: NestingInfo(0, 0)}),
        "increasing",
    ),
    _InvalidCase(
        "nesting_src_mismatch",
        _BUF_AB,
        _NO_IMMOVABLE,
        _plan({_B: NestingInfo(10, 0)}),
        "does not match",
    ),
    _InvalidCase(
        "nesting_not_first",
        (_buf(10, _A, _A, _B),),
        _NO_IMMOVABLE,
        _plan(
            {_A: NestingInfo(10, 1), _B: NestingInfo(10, 2)},
            (_copy(10, _A, 0),),
            (_group(10, _A, (0,)),),
        ),
        "first",
    ),
    _InvalidCase(
        "copies_unsorted",
        _BUF_AB,
        _NO_IMMOVABLE,
        _plan(copies=(_copy(10, _B, 1), _copy(10, _A, 0))),
        "not sorted",
    ),
    _InvalidCase(
        "copy_unknown_buf",
        _BUF_A,
        _NO_IMMOVABLE,
        _plan({_A: NestingInfo(10, 0)}, (_copy(99, _A, 0),)),
        "unknown buffer_id",
    ),
    _InvalidCase(
        "copy_oob",
        _BUF_A,
        _NO_IMMOVABLE,
        _plan({_A: NestingInfo(10, 0)}, (_copy(10, _A, 1),)),
        "out of range",
    ),
    _InvalidCase(
        "copy_dup_slot",
        _BUF_AB,
        _NO_IMMOVABLE,
        _plan({_B: NestingInfo(10, 1)}, (_copy(10, _A, 0), _copy(10, _A, 0))),
        "duplicate",
    ),
    _InvalidCase(
        "both_nested_copied",
        _BUF_AB,
        _NO_IMMOVABLE,
        _plan({_A: NestingInfo(10, 0), _B: NestingInfo(10, 1)}, (_copy(10, _A, 0),)),
        "both",
    ),
    _InvalidCase(
        "slot_uncovered",
        _BUF_AB,
        _NO_IMMOVABLE,
        _plan({_A: NestingInfo(10, 0)}),
        "neither nested nor copied",
    ),
    _InvalidCase(
        "copy_wrong_src",
        _BUF_AB,
        _NO_IMMOVABLE,
        _plan({_B: NestingInfo(10, 1)}, (_copy(10, _B, 0),)),
        "has source",
    ),
    _InvalidCase(
        "copy_wrong_type",
        _BUF_AB,
        _NO_IMMOVABLE,
        _plan({_B: NestingInfo(10, 1)}, (_copy(10, _A, 0, "F32"),)),
        "element_type",
    ),
    _InvalidCase(
        "copy_only_movable",
        (_buf(0, _A),),
        _NO_IMMOVABLE,
        _plan(copies=(_copy(0, _A, 0),), groups=(_group(0, _A, (0,)),)),
        "missing from nesting_allocations",
    ),
    _InvalidCase(
        "wrong_winner",
        (_buf(10, _A, _S, _T), _buf(11, _A, _U), _buf(12, _S, _T)),
        _NO_IMMOVABLE,
        _plan(
            {
                _A: NestingInfo(10, 0),
                _S: NestingInfo(10, 1),
                _T: NestingInfo(10, 2),
                _U: NestingInfo(11, 1),
            },
            (_copy(11, _A, 0), _copy(12, _S, 0), _copy(12, _T, 1)),
            (_group(11, _A, (0,)), _group(12, _S, (0,)), _group(12, _T, (1,))),
        ),
        "expected winner",
    ),
    _InvalidCase(
        "group_empty",
        _BUF_FIELDS,
        _IMMOVABLE_FIELDS,
        _plan(copies=_FIELD_COPIES, groups=(_group(10, _F1, ()),)),
        "empty",
    ),
    _InvalidCase(
        "group_order",
        _BUF_FIELDS,
        _IMMOVABLE_FIELDS,
        _plan(copies=_FIELD_COPIES, groups=(_group(10, _F2, (1,)), _group(10, _F1, (0, 2)))),
        "not ordered by",
    ),
    _InvalidCase(
        "group_dup_src",
        _BUF_FIELDS,
        _IMMOVABLE_FIELDS,
        _plan(
            copies=_FIELD_COPIES,
            groups=(_group(10, _F1, (0,)), _group(10, _F2, (1,)), _group(10, _F1, (2,))),
        ),
        "duplicate copy_source_group",
    ),
    _InvalidCase(
        "group_missing",
        _BUF_FIELDS,
        _IMMOVABLE_FIELDS,
        _plan(copies=_FIELD_COPIES, groups=(_group(10, _F1, (0, 2)),)),
        "do not exactly partition",
    ),
    _InvalidCase(
        "group_wrong_slots",
        _BUF_FIELDS,
        _IMMOVABLE_FIELDS,
        _plan(copies=_FIELD_COPIES, groups=(_group(10, _F1, (0,)), _group(10, _F2, (1, 2)))),
        "exactly partition",
    ),
)


@pytest.mark.parametrize("case", _INVALID_CASES, ids=lambda c: c.name)
def test_validate_gather_plan_rejects_invalid_plans(case: _InvalidCase) -> None:
    with pytest.raises(GatherPlanError, match=case.match):
        validate_gather_plan(case.plan, case.buffers, immovable=case.immovable)


def test_stress_50_buffers_16_slots_heavy_conflicts() -> None:
    num_buffers, slots_per_buffer = 50, 16
    hot = [OutputRef(i, "hot") for i in range(4)]
    imm_list = [OutputRef(10_000 + i, "field") for i in range(2)]
    immovable: frozenset[Endpoint] = frozenset(imm_list)

    buffers: list[GatherBuffer] = []
    expected_unique = 0
    for b in range(num_buffers):
        ring = [OutputRef(20_000 + ((b + k) % num_buffers), "ring") for k in range(4)]
        u_cnt = 4 - (b % 3)
        expected_unique += u_cnt
        uniq = [OutputRef(100_000 + b * 8 + k, "uniq") for k in range(u_cnt)]
        dup_n = slots_per_buffer - (len(hot) + len(ring) + len(imm_list) + len(uniq))
        dups = [hot[k % len(hot)] for k in range(dup_n)]
        sources = tuple(hot + ring + imm_list + uniq + dups)
        assert len(sources) == slots_per_buffer
        buffers.append(GatherBuffer(buffer_id=b, sources=sources, element_type="F64"))

    plan = _plan_and_verify(buffers, immovable=immovable)
    for idx, src in enumerate(hot):
        assert plan.nesting_allocations[src] == NestingInfo(0, idx)
    assert all(imm not in plan.nesting_allocations for imm in imm_list)
    expected_nestings = len(hot) + num_buffers + expected_unique
    assert len(plan.nesting_allocations) == expected_nestings
    assert len(plan.copy_operations) == num_buffers * slots_per_buffer - expected_nestings
    assert [
        g for g in plan.copy_source_groups if g.dest_buffer_id == 1 and g.source == hot[0]
    ] == [CopySourceGroup(1, hot[0], (0, 13), "F64")]
