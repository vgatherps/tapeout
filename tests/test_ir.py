"""Tests for core Graph IR, native hashable dedup, ambient context, and strict JSON."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace

import numpy as np
import pytest
from pydantic import BaseModel, ConfigDict

from tapeout.ir import (
    DimIndex,
    DimRange,
    EventRef,
    EventTensorSpec,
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
    active_graph,
    encode_wire_json,
    resolve_graph,
)
from tapeout.registry import StructuralScalar


class _SampleParamModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    x: int
    y: str


@dataclass(frozen=True)
class _ScaleParams:
    scale: float
    bias: float


def test_native_hashable_node_dedup() -> None:
    g = Graph()
    g.declare_scalar_external("a", "F64")
    g.declare_scalar_external("b", "F64")
    a = ExternalRef("a")
    b = ExternalRef("b")

    # NodeCall stores explicit typed hashable params (not eager JSON strings)
    c1 = NodeCall(
        definition="Add",
        inputs=(("a", a), ("b", b)),
        nttp_args=(("Buckets", StructuralScalar("u64", 16)),),
        params=_SampleParamModel(x=1, y="ok"),
    )
    c2 = NodeCall(
        definition="Add",
        inputs=(("b", b), ("a", a)),
        nttp_args=(("Buckets", StructuralScalar("u64", 16)),),
        params=_SampleParamModel(x=1, y="ok"),
    )
    c3 = NodeCall(
        definition="Add",
        inputs=(("a", a), ("b", b)),
        nttp_args=(("Buckets", StructuralScalar("u64", 32)),),
        params=_SampleParamModel(x=1, y="ok"),
    )
    assert c1 == c2 and hash(c1) == hash(c2)
    assert c1.params == _SampleParamModel(x=1, y="ok")
    assert g.add_node(c1) != g.add_node(c2)

    plain = g.add_node(replace(c1, params=None))
    assert plain == g.add_node(replace(c2, params=None))
    assert plain != g.add_node(replace(c3, params=None))

    # Unhashable params and raw non-StructuralValue nttp_args are rejected immediately on NodeCall
    with pytest.raises(TypeError, match="must be hashable"):
        NodeCall(definition="Bad", params={"x": 1})  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="must be a StructuralValue"):
        NodeCall(definition="Bad", nttp_args=(("Buckets", 16),))  # type: ignore[arg-type]

    # Non-string dict keys are rejected by encode_wire_json
    with pytest.raises(TypeError, match="keys must be str"):
        encode_wire_json({2: "int_key"})


def test_external_ref_and_node_invariant_validation() -> None:
    g = Graph()
    with pytest.raises(ValueError, match="non-empty"):
        g.declare_scalar_external("", "F64")
    with pytest.raises(ValueError, match=">= 1"):
        g.declare_tensor_external("v", "F64", (0,))

    d1 = g.declare_tensor_external("v", "F32", (2,))
    d2 = g.declare_tensor_external("v", "F32", (2,))
    assert d1 is d2
    with pytest.raises(ValueError, match="already declared"):
        g.declare_scalar_external("v", "F32")
    with pytest.raises(ValueError, match="already declared"):
        g.declare_tensor_external("v", "F32", (3,))

    with pytest.raises(ValueError, match="undeclared external"):
        g.add_node(NodeCall(definition="Add", inputs=(("a", ExternalRef("missing")),)))
    with pytest.raises(ValueError, match="unknown node_id"):
        g.add_node(NodeCall(definition="Add", inputs=(("a", OutputRef(99, "out")),)))

    # Built-in tensor node invariants checked on node construction
    ext = ExternalRef("v")
    spec = TensorSpec(ext, (2,))
    with pytest.raises(ValueError, match="requires 4 sources"):
        TensorGather(sources=(ext, ext), shape=(2, 2), element_type="F32")
    with pytest.raises(ValueError, match="cannot reshape"):
        TensorReshape(source=spec, shape=(3,), element_type="F32")
    with pytest.raises(IndexError, match="out of bounds"):
        TensorIndex(source=spec, indices=(2,), element_type="F32")
    with pytest.raises(
        ValueError, match="TensorGather source 0 has element type F32, expected F64"
    ):
        TensorGather((TensorIndex(spec, (1,), "F32"),), (1,), "F64")


def test_raw_inputs_reject_events_in_data_positions() -> None:
    x = ExternalRef("x")
    event = EventRef(ExternalRef("tick"), x)
    with pytest.raises(TypeError, match="a requires an Endpoint"):
        NodeCall("Add", inputs=(("a", event),))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="xs requires an Endpoint"):
        NodeCall("Sum", aggregate_inputs=(("xs", (x, event)),))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="FieldAccess.source"):
        FieldAccess(event, "price", "F64")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="TensorGather source"):
        TensorGather((x, event), (2,), "F64")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="TensorSpec.ref"):
        TensorSpec(event, (2,))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="EventRef.data"):
        EventRef(x, event)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="EventRef.trigger"):
        EventRef(event, x)  # type: ignore[arg-type]


def test_raw_tensor_reads_require_data_specs() -> None:
    event = EventTensorSpec(EventRef(ExternalRef("tick"), ExternalRef("v")), (2, 3))
    with pytest.raises(TypeError, match="requires a TensorSpec"):
        NodeCall("Reduce", tensor_inputs=(("v", event),))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="requires a TensorSpec"):
        NodeCall("Sum", aggregate_tensor_inputs=(("vs", (event,)),))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="TensorIndex.source"):
        TensorIndex(event, (0, 1), "F64")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="TensorReshape.source"):
        TensorReshape(event, (6,), "F64")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="TensorTranspose.source"):
        TensorTranspose(event, (1, 0), (3, 2), "F64")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="TensorSlice.source"):
        TensorSlice(event, (DimRange(0, 1), DimRange(1, 3)), (1, 2), "F64")  # type: ignore[arg-type]


def test_raw_tensor_shapes_reject_lossy_dimensions() -> None:
    x = ExternalRef("x")
    with pytest.raises(TypeError, match="TensorSpec dimensions"):
        TensorSpec(x, (1.5,))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="EventTensorSpec dimensions"):
        EventTensorSpec(EventRef(x, x), (True,))
    with pytest.raises(TypeError, match="output 'y' dimensions"):
        OutputDecl("y", x, "F64", (True,))

    m = TensorSpec(x, (2, 1))
    with pytest.raises(TypeError, match="TensorSlice output dimensions"):
        TensorSlice(m, (DimIndex(0), DimRange(0, 1)), (True,), "F64")
    with pytest.raises(TypeError, match="TensorTranspose output dimensions"):
        TensorTranspose(m, (1, 0), (True, 2), "F64")


def test_raw_tensor_coordinates_require_integers() -> None:
    m = TensorSpec(ExternalRef("m"), (2, 3))
    with pytest.raises(TypeError, match="TensorIndex"):
        TensorIndex(m, (0.5, 2), "F64")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="DimIndex"):
        DimIndex(False)
    with pytest.raises(TypeError, match="DimRange.start"):
        DimRange(0.5, 2)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="TensorTranspose axis"):
        TensorTranspose(m, (True, 0), (3, 2), "F64")


def test_square_transpose_rejects_identity_axes() -> None:
    square = TensorSpec(ExternalRef("m"), (2, 2))
    with pytest.raises(ValueError, match="TensorTranspose axes"):
        TensorTranspose(square, (0, 1), (2, 2), "F32")


def test_ambient_graph_context_forbids_nesting_and_cross_graph() -> None:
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

        # Re-entrant nesting of the SAME graph is allowed and must not clear on inner exit
        with g1 as inner:
            assert inner is g1
            assert active_graph() is g1
        assert active_graph() is g1

        # Nesting a DIFFERENT graph is disallowed and must leave g1 active
        with pytest.raises(RuntimeError, match="different Graph"), g2:
            pass
        assert active_graph() is g1

        # Cross-graph mutation is blocked while g1 is active
        with pytest.raises(ValueError, match="ambient"):
            g2.declare_scalar_external("x", "F64")
        with pytest.raises(ValueError, match="ambient"):
            resolve_graph(g2)

        # Hierarchical namespaces reject '/' inside a segment
        with g1.namespace("sig_q"), g1.namespace("market_a"):
            assert g1.current_namespace_tags() == frozenset({"sig_q", "sig_q/market_a"})
        with pytest.raises(ValueError, match="'/'"), g1.namespace("bad/name"):
            pass

        before = g1.snapshot_node_ids()
        g1.declare_scalar_external("x", "F64")
        nid = g1.add_node(NodeCall(definition="Id", inputs=(("x", ExternalRef("x")),)))
        assert g1.snapshot_node_ids() - before == frozenset({nid})

    assert active_graph() is None


def test_trigger_group_outputs_and_strict_json() -> None:
    g = Graph()
    g.declare_scalar_external("x", "F64")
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
            params=_ScaleParams(scale=float("inf"), bias=float("nan")),
        )
    )
    out_ref = OutputRef(nid, "out")
    decl = g.add_output_ref("out", out_ref, type_name="F64")
    assert decl == OutputDecl(name="out", ref=out_ref, type_name="F64", shape=None)
    assert g.output_name_for_ref(out_ref) == "out"

    parsed = json.loads(g.to_json())
    assert parsed["schema_version"] == 2
    assert parsed["externals"] == [
        {"name": "x", "kind": "scalar", "type": {"family": "F64", "args": {}}}
    ]
    assert parsed["nodes"][0]["params"] == {"bias": "NaN", "scale": "Infinity"}
    assert parsed["outputs"] == [
        {
            "name": "out",
            "ref": {"node": 0, "port": "out"},
            "type": {"family": "F64", "args": {}},
        }
    ]
    weights = np.array([[1.0, 2.0], [3.0, np.inf]])
    assert json.loads(encode_wire_json({"w": weights})) == {"w": [[1.0, 2.0], [3.0, "Infinity"]]}


def test_endpoint_alias_and_data_of() -> None:
    import tapeout
    from tapeout.ir import Endpoint, data_of

    ext: Endpoint = ExternalRef("tick")
    out: Endpoint = OutputRef(0, "val")
    ev = EventRef(trigger=ext, data=out)

    assert tapeout.Endpoint is Endpoint
    assert data_of(ext) == ext
    assert data_of(out) == out
    assert data_of(ev) == out

