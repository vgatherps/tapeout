"""Tests for Tensor, State-3 LazyBag retention, views, reshape, unsqueeze/squeeze, and stack ops."""

from __future__ import annotations

from typing import assert_type

import numpy as np
import pytest

from tapeout import Event, External, Graph, Tensor, Tensor1D, Tensor2D, Value
from tapeout.ir.nodes import TensorGather, TensorTranspose
from tapeout.ir.refs import OutputRef, data_of
from tests._sample_types import Price, Tick


def test_state3_lazy_bag_retains_symbolic_slicing_after_materialize() -> None:
    g = Graph()
    a = g.add_external("a", Price)
    b = g.add_external("b", Price)
    c = g.add_external("c", Price)
    d = g.add_external("d", Price)

    with g.namespace("signals"), g.namespace("alpha"):
        mat = Tensor.from_2d([[a, b], [c, d]]).tag("weights")

    assert_type(mat, Tensor2D[Price[External], Value])
    assert (mat.is_lazy, mat.has_bag, g.node_count) == (True, True, 0)

    # Pre-materialize symbolic slicing/transpose/reshape emit ZERO nodes
    assert mat[1, 0].ref == c.ref
    assert mat[:, 1][0].ref == b.ref
    assert mat.T[0, 1].ref == c.ref
    assert [mat.reshape(4)[i].ref for i in range(4)] == [a.ref, c.ref, b.ref, d.ref]
    assert g.node_count == 0

    # unique_name() materializes eagerly, attaches tags, and registers immediately
    mat.unique_name("w_mat")
    assert (mat.is_lazy, mat.has_bag, g.node_count) == (False, True, 1)
    assert isinstance(g.nodes[0], TensorGather)
    assert g.node_state(0).tag_set.all_tags() == frozenset({"signals", "signals/alpha", "weights"})
    assert g.get_by_unique_name("w_mat", Tensor) is mat

    # State 3: post-materialization indexing & slicing STILL resolve symbolically (0 new nodes)
    assert mat[1, 0].ref == c.ref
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
    assert_type(ev_vec, Tensor1D[Price[External], Event])
    assert ev_vec.is_event and not ev_vec.is_external
    assert a.trigger_like(ev_vec).ref == a.trigger_like(same_ev).ref
    assert g1.output_name_for(ev_vec) is None
    assert vec.is_lazy and ev_vec.is_lazy and g1.node_count == 0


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
    assert_type(h1d, Tensor1D[Price[External], Value])
    assert h1d.shape == (4,) and h1d[2].ref == c.ref

    vstacked = Tensor.vstack([v1, v2])
    assert_type(vstacked, Tensor2D[Price[External], Value])
    assert vstacked.shape == (2, 2)
    assert vstacked[0, 1].ref == b.ref and vstacked[1, 0].ref == c.ref

    h2d = Tensor.hstack([vstacked, vstacked])
    assert_type(h2d, Tensor2D[Price[External], Value])
    assert h2d.shape == (2, 4)
    assert g.node_count == before_stack

    # Rank-erased Tensor[Price] supports __getitem__ under strict mypy
    def first_slice(t: Tensor[Price]) -> Price | Tensor[Price]:
        return t[0]

    assert first_slice(v1).ref == a.ref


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
    with pytest.raises(TypeError, match="unsupported"):
        _ = v[None]  # type: ignore[call-overload]
    with pytest.raises(TypeError, match="fancy list"):
        _ = v[[0, 1]]  # type: ignore[call-overload]
    with pytest.raises(ValueError, match="positive"):
        _ = v[::-1]
    with pytest.raises(ValueError, match="empty slice"):
        _ = v[2:2]
    with pytest.raises(IndexError, match="out of bounds"):
        _ = v[4]

    with pytest.raises(TypeError, match="Scalar edges"):
        Tensor.from_1d([1.0, 2.0])  # type: ignore[type-var]
    with pytest.raises(TypeError, match="Scalar edges"):
        Tensor.from_1d([v])  # type: ignore[type-var]
