"""Tests for Tensor, State-3 LazyBag retention, views, reshape, unsqueeze/squeeze, and stack ops."""

from __future__ import annotations

import json
from typing import assert_type

import numpy as np
import pytest

from tapeout import Event, EventRef, ExternalRef, Graph, LazyBag, Tensor, Tensor1D, Tensor2D, Value
from tapeout.ir import Tags
from tapeout.ir.nodes import (
    EventTensorSpec,
    GatherSource,
    TensorGather,
    TensorReshape,
    TensorSpec,
    TensorTranspose,
)
from tapeout.ir.refs import OutputRef, data_of
from tapeout.ir.tensor_view import tensor_view
from tests._sample_types import Price, Tick


def test_state3_lazy_bag_retains_symbolic_slicing_after_materialize() -> None:
    g = Graph()
    a = g.add_external("a", Price)
    b = g.add_external("b", Price)
    c = g.add_external("c", Price)
    d = g.add_external("d", Price)

    with g.namespace("signals"), g.namespace("alpha"):
        mat = Tensor.from_2d([[a, b], [c, d]]).tag("weights")

    assert_type(mat, Tensor2D[Price[Value], Value])
    assert (mat.is_lazy, mat.has_bag, g.node_count) == (True, True, 0)

    # Pre-materialize symbolic slicing/transpose/reshape emit ZERO nodes
    assert mat[1, 0].ref == data_of(c.ref)
    assert mat[:, 1][0].ref == data_of(b.ref)
    assert mat.T[0, 1].ref == data_of(c.ref)
    assert [mat.reshape(4)[i].ref for i in range(4)] == [ExternalRef(x) for x in "acbd"]
    assert g.node_count == 0

    # unique_name() materializes eagerly, attaches tags, and registers immediately
    mat.unique_name("w_mat")
    assert (mat.is_lazy, mat.has_bag, g.node_count) == (False, True, 1)
    assert isinstance(g.nodes[0], TensorGather)
    assert g.node_state(0).tag_set.all_tags() == frozenset({"signals", "signals/alpha", "weights"})
    assert g.get_by_unique_name("w_mat", Tensor) is mat

    # State 3: post-materialization indexing & slicing STILL resolve symbolically (0 new nodes)
    assert mat[1, 0].ref == data_of(c.ref)
    assert mat[:, 1].is_lazy
    assert g.node_count == 1

    clone = mat.split()
    assert clone.get_tags() == frozenset()


def test_lazy_tensor_trigger_like_and_output_name_for() -> None:
    g1 = Graph()
    g2 = Graph()
    a = g1.add_external("a", Price)
    b = g1.add_external("b", Price)
    other_ev = g2.add_external("tick", Tick)
    same_ev = g1.add_external("tick", Tick)

    vec = Tensor.from_1d([a, b])
    assert (vec.is_lazy, g1.node_count) == (True, 0)

    # Read-only output_name_for does NOT materialize a lazy tensor
    assert g1.output_name_for(vec) is None
    assert (vec.is_lazy, g1.node_count) == (True, 0)

    # Failed trigger_like validates BEFORE materializing
    with pytest.raises(ValueError, match="different Graph"):
        vec.trigger_like(other_ev)
    assert (vec.is_lazy, g1.node_count) == (True, 0)

    ev_vec = vec.trigger_like(same_ev)
    assert_type(ev_vec, Tensor1D[Price[Value], Event])
    assert ev_vec.is_event and not ev_vec.is_external
    assert a.trigger_like(ev_vec).ref == a.trigger_like(same_ev).ref
    assert g1.output_name_for(ev_vec) is None
    assert vec.is_lazy and ev_vec.is_lazy and g1.node_count == 0

    g1.add_output("v", ev_vec)
    assert g1.output_name_for(vec.trigger_like(same_ev)) == "v"
    assert g1.output_name_for(vec) is None
    vec.unique_name("n")
    assert vec.trigger_like(same_ev).get_unique_names() == ("n",)
    assert g1.node_count == 1


def _elements(tensor: Tensor[Price]) -> tuple[GatherSource, ...]:
    """Return the scalars a node reading ``tensor`` sees, in column-major order."""
    nodes = tensor.graph.nodes
    view = tensor_view(nodes, tensor.materialize().ref)
    assert view.contiguous_offset() is not None
    assert isinstance(view.source, OutputRef)
    gather = nodes[view.source.node_id]
    assert isinstance(gather, TensorGather)
    if not view.transforms:
        return gather.sources
    return tuple(gather.sources[i] for i in view.source_indices())


def _gather_count(g: Graph) -> int:
    return sum(isinstance(node, TensorGather) for node in g.nodes.values())


@pytest.mark.parametrize("order", [(0, 1, 2, 3, 4), (4, 3, 2, 1, 0), (2, 0, 4, 1, 3)])
def test_views_share_one_gather_in_any_order(order: tuple[int, ...]) -> None:
    g = Graph()
    a, b, c, d, e, f = (g.add_external(x, Price) for x in "abcdef")
    m = Tensor.from_2d([[a, d], [b, e], [c, f]])
    views: list[tuple[Tensor[Price], str]] = [
        (m, "abcdef"),
        (m.reshape(2, 3), "abcdef"),
        (m[:, 1], "def"),
        (m.reshape(6)[1:5], "bcde"),
        (m.reshape(6)[1:5].reshape(2, 2)[:, 1], "de"),
    ]
    assert g.node_count == 0
    for i in order:
        tensor, names = views[i]
        assert _elements(tensor) == tuple(ExternalRef(x) for x in names)
    assert _gather_count(g) == 1

    for tensor, names in ((m[1, :], "be"), (m.T, "adbecf"), (m[::2, 0], "ac")):
        before = _gather_count(g)
        assert _elements(tensor) == tuple(ExternalRef(x) for x in names)
        assert _gather_count(g) == before + 1

    before = g.node_count
    assert m[:, 1][2].ref == ExternalRef("f")
    assert m.reshape(6)[1:5].reshape(2, 2).T[1, 0].ref == ExternalRef("d")
    assert g.node_count == before


@pytest.mark.parametrize("transpose", [False, True])
def test_slice_keeps_its_tags_when_its_reshape_is_used_first(transpose: bool) -> None:
    g = Graph()
    a, b, c, d = (g.add_external(x, Price) for x in "abcd")
    m = Tensor.from_2d([[a, c], [b, d]]).tag("matrix")
    with g.namespace("prices"):
        col = m[:, 1:].tag("column")
    view = (col.T if transpose else col.reshape(2)).tag("view")
    g.add_output("view", view)
    assert not col.is_lazy
    assert [g.node_state(i).tag_set.all_tags() for i in g.nodes] == [
        {"matrix"}, {"prices", "column"}, {"view"}
    ]
    col.tag("late")
    assert g.node_state(1).tag_set.all_tags() == {"prices", "column", "late"}
    assert g.node_count == 3 and col[1, 0].ref == ExternalRef("d")


def test_stored_views_still_reject_another_ambient_graph() -> None:
    g = Graph()
    a, b = (g.add_external(x, Price) for x in "ab")
    m = Tensor.from_2d([[a, b]])
    view = m.reshape(2, 1).tag("view")
    m.T.materialize()
    with Graph(), pytest.raises(ValueError, match="ambient"):
        view.materialize()
    assert view.is_lazy and not g.node_state(0).tag_set.all_tags()


def test_unused_full_slice_does_not_tag_its_source() -> None:
    g = Graph()
    a, b, c = (g.add_external(x, Price) for x in "abc")
    vec = Tensor.from_1d([a, b]).tag("vector")
    with g.namespace("stack"):
        Tensor.hstack([vec[:], Tensor.from_1d([c])])
    full = vec[:].tag("full")
    g.add_output("vector", vec)
    assert g.node_state(0).tag_set.all_tags() == {"vector"}
    assert full.ref == vec.ref and g.node_count == 1
    assert g.node_state(0).tag_set.all_tags() == {"vector", "full"}


def test_bag_uses_only_scalar_data() -> None:
    g = Graph()
    x = g.add_external("x", Price)
    a = g.add_external("a", Tick)
    b = g.add_external("b", Tick)
    linked = x.trigger_like(a)
    vec = Tensor.from_1d([linked]).trigger_like(b)
    assert_type(Tensor.from_1d([x.trigger_like(a)])[0], Price[Value])
    assert_type(vec[0], Price[Value])
    plain = vec[0]
    assert not plain.is_event and plain.ref == ExternalRef("x")
    assert plain.trigger_like(b).ref == EventRef(ExternalRef("b"), ExternalRef("x"))
    mat = Tensor.from_2d([[x, linked], [linked, x]])
    assert_type(mat, Tensor2D[Price[Value], Value])
    assert_type(Tensor.from_2d([(x, linked), (plain, x)]), Tensor2D[Price[Value], Value])
    mixed: Tensor2D[Price[Value]] = Tensor.from_2d([[x, linked], [plain, x]])
    assert mixed[1, 0].ref == plain.ref and not mixed[0, 1].is_event
    assert_type(Tensor.from_2d([[linked]])[0, 0], Price[Value])
    stacked = Tensor.hstack([vec[:], mat.trigger_like(b)[:, 1]])
    assert not stacked[2].is_event and g.node_count == 0
    assert _elements(stacked) == (ExternalRef("x"),) * 3
    assert _elements(vec) == (ExternalRef("x"),)
    assert vec[0].ref == ExternalRef("x") and not vec[0].is_event
    assert linked.ref == EventRef(ExternalRef("a"), ExternalRef("x"))
    assert g.node_count == 2


def test_dense_tensor_rejects_event_spec() -> None:
    g = Graph()
    m = g.add_external_tensor("m", Price, (2,))
    ref = m.ref
    assert isinstance(ref, EventRef)
    event = EventTensorSpec(ref, m.shape)
    with pytest.raises(TypeError, match="requires a TensorSpec"):
        Tensor(Price, g, spec=event)  # type: ignore[call-overload]


def test_explicit_bag_cannot_substitute_an_unrelated_spec() -> None:
    g = Graph()
    a = g.add_external("a", Price)
    b = g.add_external("b", Price)
    bag = LazyBag(Price, (2,), (a.trigger_like(b), b), g)
    assert_type(bag.at(0), Price[Value])
    assert bag.at(0).ref == ExternalRef("a")
    vec = Tensor(Price, g, bag=bag)
    unrelated = Tensor.from_1d([b, a]).materialize()
    with pytest.raises(ValueError, match="spec"):
        Tensor(Price, g, bag=bag, spec=unrelated)
    assert vec.is_lazy
    assert _elements(vec) == (ExternalRef("a"), ExternalRef("b"))
    with pytest.raises(AttributeError):
        bag.shape = (1, 2)  # type: ignore[misc]
    with pytest.raises(AttributeError):
        bag.graph = Graph()  # type: ignore[misc]
    assert vec.shape == vec.spec.shape == (2,) and vec[1].graph is g
    with pytest.raises(ValueError, match="spec"):
        Tensor(Price, g, bag=bag, spec=unrelated)
    with pytest.raises(ValueError, match="different Graph"):
        Tensor(Price, Graph(), bag=bag)


def test_bag_at_requires_one_integer_per_axis() -> None:
    g = Graph()
    a, b, c, d = (g.add_external(name, Price) for name in "abcd")
    bag = LazyBag(Price, (2, 2), (a, b, c, d), g)
    assert bag.at(-1, 0).ref == ExternalRef("b")
    assert bag.at(0, -1).ref == ExternalRef("c")
    with pytest.raises(TypeError, match="integer index"):
        bag.at(slice(None), 1)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="integer index"):
        bag.at(1, slice(None))  # type: ignore[arg-type]


def test_foreign_bag_rejection_does_not_subscribe_tags() -> None:
    foreign = Graph()
    x = foreign.add_external("x", Price)
    bag = LazyBag(Price, (1,), [x], foreign)
    tags = Tags({"before"})
    with Graph(), pytest.raises(ValueError, match="ambient"):
        Tensor(Price, foreign, bag=bag, tags=tags)
    tags.add("after")
    valid = Tensor(Price, foreign, bag=bag).tag("valid")
    foreign.add_output("out", valid)
    assert foreign.node_state(0).tag_set.all_tags() == {"valid"}


def test_explicit_tags_keep_both_gathers_up_to_date() -> None:
    g = Graph()
    tags = Tags()
    a, b = (g.add_external(name, Price) for name in "ab")
    left = Tensor(Price, g, bag=LazyBag(Price, (1,), (a,), g), tags=tags)
    right = Tensor(Price, g, bag=LazyBag(Price, (1,), (b,), g), tags=tags)
    g.add_output("left", left)
    g.add_output("right", right)
    left.tag("late")
    assert [node["tags"] for node in g.to_dict()["nodes"]] == [["late"], ["late"]]


def test_dense_stack_adds_one_node() -> None:
    g = Graph()
    a = g.add_external_tensor("a", Price, (100,))
    b = g.add_external_tensor("b", Price, (100,))
    x = g.add_external_tensor("x", Price, (3, 100))
    y = g.add_external_tensor("y", Price, (3, 100))
    stacked = Tensor.hstack([a, b])
    g.add_output("across", stacked)
    assert g.node_count == 1
    g.add_output("down", Tensor.vstack([x, y]))
    assert g.node_count == 2
    assert stacked[150].ref == b[50].ref

    indexed = Tensor.from_1d([v[i] for v in (a, b) for i in range(100)])
    assert indexed.ref == stacked.ref
    # Materialize the explicit gather first for the opposite order.
    reversed_rows = Tensor.from_1d([v[i] for v in (b, a) for i in range(100)])
    assert reversed_rows.ref == Tensor.hstack([b, a]).ref

    rows = Tensor.vstack([x[2, :], x[0, :]])
    direct = Tensor.from_2d([[x[r, c] for c in range(100)] for r in (2, 0)])
    assert rows.ref == direct.ref
    assert Tensor.from_1d([x[:, c][1] for c in range(100)]).ref == Tensor.hstack([x[1, :]]).ref


def test_dense_stack_tags_new_and_reused_indices_when_selected() -> None:
    g = Graph()
    v = g.add_external_tensor("v", Price, (2,))
    v[0].tag("first")
    with g.namespace("stack"):
        stacked = Tensor.vstack([v, v])
    with g.namespace("select"):
        stacked[1, 0]
        stacked[0, 1]
    assert [node["tags"] for node in g.to_dict()["nodes"]] == [["first", "select"], ["select"]]


def test_lazy_link_and_split_share_realization() -> None:
    g = Graph()
    x = g.add_external("x", Price)
    clock = g.add_external("clock", Tick)
    with g.namespace("inputs"):
        vec = Tensor.from_1d([x]).tag("original")
    alias = vec.split().tag("alias")
    with g.namespace("sampling"):
        linked = alias.trigger_like(clock)
    late = linked.split()
    vec.split().tag("temporary")
    assert vec.get_tags() == {"inputs", "original"}
    assert alias.get_tags() == {"alias"}
    assert linked.get_tags() == {"sampling"}
    assert late.get_unique_names() == () and not late.has_unique_name("v")
    assert x.trigger_like(linked).ref == x.trigger_like(clock).ref
    assert g.output_name_for(linked) is None and g.node_count == 0

    exported = g.add_output("sampled", linked)
    assert exported.ref == EventRef(ExternalRef("clock"), OutputRef(0, "value"))
    assert not vec.is_lazy and not alias.is_lazy and not late.is_lazy
    assert g.output_name_for(vec) is None and g.output_name_for(late) == "sampled"
    g.add_output("plain", alias)
    assert g.output_name_for(vec) == "plain"
    assert g.output_name_for(linked) == "sampled"
    tags = g.node_state(0).tag_set
    before = {"inputs", "original", "alias", "temporary", "sampling"}
    assert tags.all_tags() == before
    late.tag("late").unique_name("v")
    alias.tag("updated")
    vec.split().tag("after")
    assert tags.all_tags() == before | {"late", "updated", "after"}
    assert vec.has_unique_name("v") and g.get_by_unique_name("v", Tensor) is late
    assert linked.get_tags() == {"sampling"} and late.get_tags() == {"late"}
    assert vec.get_tags() == {"inputs", "original"} and g.node_count == 1


@pytest.mark.parametrize("materialize_first", [False, True])
def test_inverse_recovers_realized_rectangular_bag(materialize_first: bool) -> None:
    g = Graph()
    a, b, c, d, e, f = (g.add_external(x, Price) for x in "abcdef")
    m = Tensor.from_2d([[a, b, c], [d, e, f]]).tag("original")
    if materialize_first:
        g.add_output("matrix", m)
    linked = m.trigger_like(a)
    t = linked.T.tag("transposed")
    flat = linked.reshape(6).tag("flat")
    restored = t.trigger_like(b).T
    identity = linked.reshape(2, 3)
    back = flat.reshape(2, 3)
    if not materialize_first:
        assert g.output_name_for(restored) is None and g.node_count == 0
        g.add_output("matrix", m)
    for view in (restored, identity, back, t.T, flat.reshape(2, 3)):
        assert g.output_name_for(view) == "matrix"
        assert not view.is_event and view.get_tags() == set()
        assert view[1, 0].ref == ExternalRef("d")
    assert g.node_count == 1
    restored.tag("recovered")
    assert m.get_tags() == {"original"} and not identity.has_tag("recovered")
    assert g.node_state(0).tag_set.all_tags() == {"original", "recovered"}
    g.add_output("transpose", t)
    g.add_output("flat", flat)
    assert g.node_state(1).tag_set.all_tags() == {"transposed"}
    assert g.node_state(2).tag_set.all_tags() == {"flat"}
    assert g.output_name_for(t.T) == "matrix"
    assert g.output_name_for(t.T.T) == "transpose"
    assert g.output_name_for(flat.reshape(2, 3).reshape(6)) == "flat"
    assert g.output_name_for(flat.reshape(3, 2).reshape(2, 3)) == "matrix"
    assert g.output_name_for(m.T) == "transpose" and not m.T.has_tag("transposed")
    assert g.node_count == 3


@pytest.mark.parametrize("shape", [(1, 1), (1, 6), (2, 3), (3, 4)])
def test_alternating_lazy_views_keep_column_major_order(shape: tuple[int, int]) -> None:
    g = Graph()
    indices = np.arange(np.prod(shape)).reshape(shape)
    rows = [[g.add_external(f"x{i}", Price) for i in row] for row in indices]
    view = Tensor.from_2d(rows)
    for _ in range(3):
        view = view.T.reshape(shape)
        indices = indices.T.reshape(shape, order="F")
        assert [[view[r, c].ref for c in range(shape[1])] for r in range(shape[0])] == [
            [ExternalRef(f"x{i}") for i in row] for row in indices
        ]
    assert g.node_count == 0
    flat = view.reshape(indices.size)
    expected = tuple(ExternalRef(f"x{i}") for i in indices.ravel(order="F"))
    assert _elements(flat) == expected
    assert _elements(view) == expected
    assert _elements(view.T) == tuple(ExternalRef(f"x{i}") for i in indices.flat)


def test_duplicate_gather_preserves_symbolic_order_and_tags() -> None:
    g = Graph()
    a, b, c, d, e, f = (g.add_external(name, Price) for name in "abcdef")
    original = Tensor.from_2d([[a, b, c], [d, e, f]])
    g.add_output("flat", Tensor.from_1d([a, b, c, d, e, f]))
    transposed = original.T
    flat = transposed.reshape(6).tag("early")
    flat.materialize()
    flat.tag("late")
    assert g.output_name_for(flat) == "flat" and g.node_count == 1
    assert g.node_state(0).tag_set.all_tags() == {"early", "late"}
    assert flat[1].ref == transposed[1, 0].ref == ExternalRef("b")
    assert _elements(transposed) == tuple(ExternalRef(x) for x in "abcdef")
    assert _elements(original) == tuple(ExternalRef(x) for x in "adbecf")


def test_recreated_views_keep_their_exports_and_pending_tags() -> None:
    g = Graph()
    a, b, c, d, e, f = (g.add_external(x, Price) for x in "abcdef")
    m = Tensor.from_2d([[a, b, c], [d, e, f]])
    m.T.reshape(6).tag("pending")
    g.add_output("transposed", m.T.tag("first"))
    assert g.output_name_for(m.T) == "transposed"
    assert g.output_name_for(m.T.T) is None and g.node_count == 1
    m.T.tag("late")
    assert _elements(m.T.reshape(6)) == tuple(ExternalRef(x) for x in "abcdef")
    assert _elements(m.T.T) == tuple(ExternalRef(x) for x in "adbecf")
    assert g.node_state(0).tag_set.all_tags() == {"first", "late"}
    assert g.node_state(1).tag_set.all_tags() == {"pending"}
    assert not g.node_state(2).tag_set.all_tags()


def test_transposed_order_across_consumers() -> None:
    g = Graph()
    a, b, c, d, e, f = (g.add_external(x, Price) for x in "abcdef")
    m = Tensor.from_2d([[a, b, c], [d, e, f]])
    t = m.T
    assert t.shape == (3, 2) and t[1, 0].ref == ExternalRef("b")
    assert t[:, 1][2].ref == ExternalRef("f") and g.node_count == 0
    horizontal = Tensor.hstack([t, t[:, :1]])
    vertical = Tensor.vstack([t, t[1, :]])
    flat = t.reshape(6)
    reshaped = t.reshape(2, 3)
    assert reshaped[0, 2].ref == ExternalRef("e") and g.node_count == 0
    assert _elements(t) == tuple(ExternalRef(x) for x in "abcdef")
    assert _elements(t.T) == tuple(ExternalRef(x) for x in "adbecf")
    assert not m.is_lazy and t[1, 1].ref == ExternalRef("e") and g.node_count == 2
    for tensor, order in (
        (t[::2, :], "acdf"),
        (t[1, :], "be"),
        (flat, "abcdef"),
        (reshaped, "abcdef"),
        (horizontal, "abcdefabc"),
        (vertical, "abcbdefe"),
    ):
        assert _elements(tensor) == tuple(ExternalRef(x) for x in order)
    square = Tensor.from_2d([[a, b], [d, e]])
    assert _elements(square.T) == tuple(ExternalRef(x) for x in "abde")


def test_dense_reshape_boundaries() -> None:
    g = Graph()
    m = g.add_external_tensor("m", Price, (2, 3))
    square = g.add_external_tensor("square", Price, (3, 3))
    transposed: Tensor2D[Price] = Tensor(Price, g, spec=square.T.spec)
    assert transposed.ref != data_of(square.ref)
    assert transposed.T.spec == square.spec and transposed.T.T.spec == transposed.spec

    a, b, c, d, e, f = (g.add_external(x, Price) for x in "abcdef")
    gathered = Tensor.from_2d([[a, b], [c, d], [e, f]])
    dense = Tensor(Price, g, spec=gathered.spec)
    assert m.T.reshape(6).ref != m.reshape(6).ref
    for view in (m.T, square[:, 1:], dense):
        flat = view.reshape(6)
        rewrapped = Tensor(Price, g, spec=flat.spec)
        assert rewrapped.reshape(3, 2).spec == flat.reshape(3, 2).spec == view.spec
        for result in (flat, rewrapped.reshape(2, 3)):
            assert isinstance(result.ref, OutputRef)
            node = g.nodes[result.ref.node_id]
            assert isinstance(node, TensorReshape) and node.source == view.spec


def test_dense_inverse_rejects_mismatched_shape() -> None:
    g = Graph()
    m = g.add_external_tensor("m", Price, (2, 3))
    bad_flat = Tensor(Price, g, spec=TensorSpec(m.reshape(6).spec.ref, (3, 2)))
    with pytest.raises(ValueError, match="TensorReshape shape"):
        bad_flat.reshape(2, 3)
    bad_swap: Tensor2D[Price] = Tensor(Price, g, spec=TensorSpec(m.T.spec.ref, (2, 3)))
    with pytest.raises(ValueError, match="TensorTranspose shape"):
        _ = bad_swap.T


def test_column_and_vector_slice_select_same_storage_indices() -> None:
    g = Graph()
    m = g.add_external_tensor("m", Price, (3, 4))
    v = g.add_external_tensor("v", Price, (12,))
    column = tensor_view(g.nodes, m[:, 1].spec.ref).source_indices()
    run = tensor_view(g.nodes, v[3:6].spec.ref).source_indices()
    assert not column.flags.writeable
    np.testing.assert_array_equal(column, [3, 4, 5])
    np.testing.assert_array_equal(run, column)


def test_view_of_lazy_gather_selects_without_materializing() -> None:
    g = Graph()
    a, b, c = (g.add_external(name, Price) for name in "abc")
    x = Tensor.from_1d([a, b, c])
    selected = x.view[::2]
    assert selected.is_lazy and x.is_lazy and g.node_count == 0
    assert _elements(selected) == (data_of(a.ref), data_of(c.ref))
    assert x.is_lazy


def test_realized_tensor_views_reshape_unsqueeze_squeeze_and_stacking() -> None:
    g = Graph()
    m = g.add_external_tensor("m", Price, (4, 3))

    col_view = m.view[:, 1]
    assert_type(col_view, Tensor1D[Price[Value], Value])
    assert col_view.shape == (4,)
    with pytest.raises(ValueError, match="non-contiguous"):
        _ = m.view[1, :]

    e0 = m[0, 2]
    e1 = m[np.int64(0), np.int64(2)]
    assert_type(e0, Price[Value])
    assert e0.ref == e1.ref

    # Double transpose peephole fold: m.T.T -> m without emitting a second TensorTranspose
    before = g.node_count
    mt = m.T
    assert isinstance(mt.ref, OutputRef)
    assert isinstance(g.nodes[mt.ref.node_id], TensorTranspose)
    mtt = mt.T
    assert mtt.ref == data_of(m.ref)
    assert g.node_count == before + 1

    # Reshape accepts both variadic and tuple forms (and rejects bool/float dims)
    r1 = m.reshape(12)
    r1_tup = m.reshape((12,))
    assert r1.ref == r1_tup.ref
    r2 = r1.reshape((3, 4))
    assert_type(r2, Tensor2D[Price[Value], Value])
    assert r2.shape == (3, 4)
    identity = m.reshape(4, 3)
    assert identity.ref == data_of(m.ref) and not identity.is_event
    with pytest.raises(TypeError, match="ints"):
        m.reshape(4.0, 3)  # type: ignore[call-overload]
    with pytest.raises(TypeError, match="ints"):
        m.reshape(True, 12)
    with pytest.raises(ValueError, match=">= 1"):
        m.reshape(0, 12)
    with pytest.raises(ValueError, match="cannot reshape"):
        m.reshape(13)

    # unsqueeze & squeeze
    u0 = r1.unsqueeze(0)
    u1 = r1.unsqueeze(1)
    assert_type(u0, Tensor2D[Price[Value], Value])
    assert u0.shape == (1, 12) and u1.shape == (12, 1)
    assert u0.squeeze().shape == (12,)
    assert u1.squeeze(1).shape == (12,)
    with pytest.raises(ValueError, match="axis 0"):
        u1.squeeze(0)

    # hstack & vstack on lazy bags stay zero-node
    a = g.add_external("a", Price)
    b = g.add_external("b", Price)
    c = g.add_external("c", Price)
    d = g.add_external("d", Price)
    before_stack = g.node_count
    v1 = Tensor.from_1d([a, b])
    v2 = Tensor.from_1d([c, d])
    h1d = Tensor.hstack([v1, v2])
    assert_type(h1d, Tensor1D[Price[Value], Value])
    assert h1d.shape == (4,) and h1d[2].ref == data_of(c.ref)

    vstacked = Tensor.vstack([v1, v2])
    assert_type(vstacked, Tensor2D[Price[Value], Value])
    assert vstacked.shape == (2, 2)
    assert vstacked[0, 1].ref == data_of(b.ref) and vstacked[1, 0].ref == data_of(c.ref)

    h2d = Tensor.hstack([vstacked, vstacked])
    assert_type(h2d, Tensor2D[Price[Value], Value])
    assert h2d.shape == (2, 4)
    assert g.node_count == before_stack

    # Rank-erased Tensor[Price] supports __getitem__ under strict mypy
    def first_slice(t: Tensor[Price]) -> Price | Tensor[Price]:
        return t[0]

    assert first_slice(v1).ref == data_of(a.ref)


def test_numpy_slice_coordinates_round_trip_as_integers() -> None:
    g = Graph()
    m = g.add_external_tensor("m", Price, (4, 3))
    column = m[np.int64(-3) : np.int64(4) : np.int64(2), np.int64(-1)]
    assert column.shape == (2,)
    assert json.loads(g.to_json())["nodes"][0]["dims"] == [
        {"start": 1, "stop": 4, "step": 2},
        {"index": 2},
    ]


def test_none_index_adds_axis() -> None:
    g = Graph()
    v = g.add_external_tensor("v", Price, (4,))
    m = g.add_external_tensor("m", Price, (4, 3))
    col = v[:, None]
    row = v.view[None, :]
    assert_type(col, Tensor2D[Price[Value], Value])
    assert_type(row, Tensor2D[Price[Value], Value])
    assert col.shape == (4, 1)
    assert v[None].shape == row.shape == (1, 4)
    tail = v[None, 1:]
    assert tail.shape == (1, 3)
    assert tensor_view(g.nodes, tail.spec.ref).contiguous_offset() == 1
    first = m[:, 0, None]
    assert isinstance(first, Tensor) and first.shape == (4, 1)
    assert tensor_view(g.nodes, first.spec.ref).contiguous_offset() == 0
    with pytest.raises(ValueError, match="non-contiguous"):
        _ = v.view[None, ::2]
    with pytest.raises(IndexError, match="gives 3 dimensions; tensors have at most 2"):
        _ = m[None, :, :]
    with pytest.raises(IndexError, match=r"None needs a tensor result.*scalar from \(0, None\)"):
        _ = v[0, None]


def test_tensor_validation_rejections() -> None:
    g = Graph()
    v = g.add_external_tensor("v", Price, (4,))

    with pytest.raises(IndexError, match="empty tuple"):
        _ = v[()]
    with pytest.raises(TypeError, match="not bool"):
        _ = v[True]
    with pytest.raises(TypeError, match="not bool"):
        _ = v[np.bool_(False)]  # type: ignore[call-overload]
    with pytest.raises(TypeError, match="unsupported"):
        _ = v[...]  # type: ignore[call-overload]
    with pytest.raises(TypeError, match="fancy list"):
        _ = v[[0, 1]]  # type: ignore[call-overload]
    with pytest.raises(ValueError, match="positive"):
        _ = v[::-1]
    with pytest.raises(ValueError, match="empty slice"):
        _ = v[2:2]
    with pytest.raises(IndexError, match="out of bounds"):
        _ = v[4]

    with pytest.raises(TypeError, match="Scalar edges"):
        Tensor.from_1d([1.0, 2.0])  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="Scalar edges"):
        Tensor.from_1d([v])  # type: ignore[arg-type]

    x = g.add_external("x", Price)
    with pytest.raises(ValueError, match="different Graph"):
        Tensor.from_2d([[x, Graph().add_external("x", Price)]])
    with pytest.raises(TypeError, match="Price.*Tick"):
        Tensor.from_1d([x, g.add_external("tick", Tick)])  # type: ignore[arg-type]
