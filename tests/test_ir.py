"""Tests for core Graph IR, canonical dedup, ref/invariant validation, and strict JSON."""

from __future__ import annotations

import json

import numpy as np
import pytest

from tapeout.ir import (
    EventRef,
    ExternalRef,
    Graph,
    NodeCall,
    OutputDecl,
    OutputRef,
    TensorGather,
    TensorIndex,
    TensorReshape,
    TensorSpec,
    active_graph,
    resolve_graph,
)


def test_canonical_port_order_and_nttp_dedup() -> None:
    g = Graph()
    g.declare_external("a", kind="scalar", type_name="F64")
    g.declare_external("b", kind="scalar", type_name="F64")
    a = ExternalRef("a")
    b = ExternalRef("b")

    # Identical calls with different input tuple order deduplicate to the same node_id
    n1 = g.add_node(
        NodeCall(
            definition="Add",
            inputs=(("a", a), ("b", b)),
            nttp_args=(("Buckets", 16), ("Flag", True)),
            params_json={"x": 1, "y": "ok"},
        )
    )
    n2 = g.add_node(
        NodeCall(
            definition="Add",
            inputs=(("b", b), ("a", a)),
            nttp_args=(("Flag", True), ("Buckets", 16)),
            params_json={"y": "ok", "x": 1},
        )
    )
    # bool True vs int 1 in nttp_args must NOT collide
    n3 = g.add_node(
        NodeCall(
            definition="Add",
            inputs=(("a", a), ("b", b)),
            nttp_args=(("Buckets", 16), ("Flag", 1)),
            params_json={"x": 1, "y": "ok"},
        )
    )
    assert n1 == n2
    assert n1 != n3

    # Non-string dict keys are rejected so dedup and JSON stay 1:1
    with pytest.raises(TypeError, match="keys must be str"):
        g.add_node(NodeCall(definition="Bad", params_json={2: "int_key"}))


def test_ref_external_and_node_invariant_validation() -> None:
    g = Graph()
    with pytest.raises(ValueError, match="non-empty"):
        g.declare_external("", kind="scalar", type_name="F64")
    with pytest.raises(ValueError, match="requires a shape"):
        g.declare_external("v", kind="tensor", type_name="F64")
    with pytest.raises(ValueError, match="must not specify a shape"):
        g.declare_external("s", kind="scalar", type_name="F64", shape=(2,))

    with pytest.raises(ValueError, match="undeclared external"):
        g.add_node(NodeCall(definition="Add", inputs=(("a", ExternalRef("missing")),)))
    with pytest.raises(ValueError, match="unknown node_id"):
        g.add_node(NodeCall(definition="Add", inputs=(("a", OutputRef(99, "out")),)))

    # Tensor external normalizes list/ndarray defaults and rejects mismatched shapes
    arr = np.array([1.0, 2.0], dtype=np.float32)
    d1 = g.declare_external("v", kind="tensor", type_name="F32", shape=(2,), default_json=arr)
    d2 = g.declare_external(
        "v", kind="tensor", type_name="F32", shape=(2,), default_json=[1.0, 2.0]
    )
    assert d1 is d2
    assert d1.default_json == {"shape": [2], "data": [1.0, 2.0]}

    with pytest.raises(ValueError, match="does not match"):
        g.declare_external("v2", kind="tensor", type_name="F32", shape=(2, 2), default_json=[1, 2])

    # Built-in tensor node invariants
    ext = ExternalRef("v")
    spec = TensorSpec(ext, (2,))
    with pytest.raises(ValueError, match="requires 4 sources"):
        g.add_node(TensorGather(sources=(ext, ext), shape=(2, 2), element_type="F32"))
    with pytest.raises(ValueError, match="cannot reshape"):
        g.add_node(TensorReshape(source=spec, shape=(3,), element_type="F32"))
    with pytest.raises(IndexError, match="out of bounds"):
        g.add_node(TensorIndex(source=spec, indices=(2,), element_type="F32"))


def test_ambient_graph_context_namespaces_and_snapshots() -> None:
    assert active_graph() is None
    with pytest.raises(RuntimeError, match="no active"):
        resolve_graph()

    g1 = Graph()
    g2 = Graph()
    with g1 as active:
        assert active is g1
        assert active_graph() is g1
        assert resolve_graph() is g1
        assert resolve_graph(g1) is g1

        # Cross-graph mutation is blocked while g1 is active
        with pytest.raises(ValueError, match="ambient"):
            g2.declare_external("x", kind="scalar", type_name="F64")
        with pytest.raises(ValueError, match="ambient"):
            resolve_graph(g2)

        # Hierarchical namespaces reject '/' inside a segment
        with g1.namespace("sig_q"), g1.namespace("market_a"):
            assert g1.current_namespace_tags() == frozenset({"sig_q", "sig_q/market_a"})
        with pytest.raises(ValueError, match="'/'"), g1.namespace("bad/name"):
            pass

        before = g1.snapshot_node_ids()
        g1.declare_external("x", kind="scalar", type_name="F64")
        nid = g1.add_node(NodeCall(definition="Id", inputs=(("x", ExternalRef("x")),)))
        after = g1.snapshot_node_ids()
        assert after - before == frozenset({nid})

    assert active_graph() is None


def test_trigger_group_outputs_and_strict_json() -> None:
    g = Graph()
    g.declare_external("x", kind="scalar", type_name="F64", default_json=float("nan"))
    ext = ExternalRef("x")

    with pytest.raises(ValueError, match="duplicate"):
        g.declare_trigger_group("dup", ["x", "x"])
    with pytest.raises(ValueError, match="unknown external"):
        g.declare_trigger_group("bad", ["missing"])
    g.declare_trigger_group("fast", ["x"])
    assert g.trigger_groups == {"fast": ("x",)}

    nid = g.add_node(
        NodeCall(
            definition="Scale",
            events=(("on_x", EventRef(ext, ext)),),
            params_json={"scale": float("inf")},
        )
    )
    out_ref = OutputRef(nid, "out")
    decl = g.add_output_ref("out", out_ref, type_name="F64")
    assert decl == OutputDecl(name="out", ref=out_ref, type_name="F64", shape=None)
    assert g.output_name_for_ref(out_ref) == "out"

    raw_json = g.to_json()
    parsed = json.loads(raw_json)
    assert parsed["schema_version"] == 2
    assert parsed["externals"][0]["default_json"] == "NaN"
    assert parsed["nodes"][0]["params_json"]["scale"] == "Infinity"
    assert parsed["outputs"][0] == {
        "name": "out",
        "ref": {"node": 0, "port": "out"},
        "type": "F64",
    }
