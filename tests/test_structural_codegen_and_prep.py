"""Tests for generic structural constants across IR dedup, Python codegen, and prep."""

from __future__ import annotations

import copy
import importlib
import inspect
import json
import math
import struct
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import numpy as np
import pytest
from pydantic import ValidationError, field_serializer

from tapeout import EventRef, Graph, OutputRef, Tensor, event_scalar, output_scalar
from tapeout.codegen import (
    generate_bundle,
    generate_nodes_code,
    generate_params_code,
    generate_types_code,
    load_registry,
)
from tapeout.codegen.generate import generate_split_init_code
from tapeout.codegen.runtime import output_tensor
from tapeout.ir import encode_wire_value, serialize_graph
from tapeout.ir.nodes import (
    DecodedParamStruct,
    NodeCall,
    TensorGather,
    TensorIndex,
    TensorReshape,
    TensorSpec,
    TensorTranspose,
)
from tapeout.ir.refs import Endpoint, ExternalRef, data_of
from tapeout.prep import (
    GraphLoadError,
    GraphValidationError,
    NodeRegistry,
    ValueTypeInfo,
    build_access_table_and_call_graph,
    index_registry,
    load_graph_dict,
    load_graph_json,
    prepare_graph,
    snapshot_from_graph,
    validate_graph,
)
from tapeout.prep import load_registry as load_prep_registry
from tapeout.registry import (
    F32_MAX,
    RegistryError,
    StructuralScalar,
    StructuralStruct,
    StructuralValue,
    ValueType,
    coerce_structural_scalar,
    load_registry_schema,
    normalize_f32,
)
from tapeout.types.links import External, Value
from tapeout.types.scalar import Scalar
from tests.emit._generated import generate_and_load
from tests.registry_builders import (
    JsonObject,
    _compute,
    _init_node,
    _lit,
    _nttp,
    _opaque,
    _param_ref,
    _port,
    _registry,
    _struct_type,
)


def _structural_registry_dict() -> JsonObject:
    affine_fields: list[JsonObject] = [
        {"name": "scale", "type": "f32", "cpp_type": "float"},
        {"name": "offset", "type": "f64", "cpp_type": "double"},
        {"name": "count", "type": "i64", "cpp_type": "std::int64_t"},
        {"name": "enabled", "type": "bool", "cpp_type": "bool"},
    ]
    affine_cfg = _nttp(
        "cfg", "struct", "app::AffineCfg", cpp_header="app/affine.hpp", fields=affine_fields
    )
    return _registry(
        include_f32=True,
        nodes=[
            _init_node(
                "ConstantF64",
                _port("out", "write", "F64", immutable=True),
                nttp_params=[_nttp("value", "f64", "double")],
                cpp_type="tapeout::ConstantF64",
            ),
            _init_node(
                "ConstantF32",
                _port("out", "write", "F32", immutable=True),
                nttp_params=[_nttp("value", "f32", "float")],
                cpp_type="tapeout::ConstantF32",
            ),
            _compute(
                "ScaleConst",
                _port("x"),
                _port("out", "write"),
                nttp_params=[_nttp("factor", "f64", "double")],
                cpp_header="app/scale.hpp",
            ),
            _compute(
                "AffineStructConst",
                _port("x"),
                _port("out", "write"),
                nttp_params=[affine_cfg],
                cpp_header="app/affine.hpp",
            ),
            _compute(
                "AffineRuntimeStruct",
                _port("x"),
                _port("out", "write"),
                params={
                    "cpp_type": "app::AffineCfg",
                    "cpp_header": "app/affine.hpp",
                    "type": "struct",
                    "fields": affine_fields,
                },
                extra_methods=[
                    {
                        "kind": "init",
                        "name": "init",
                        "is_static": True,
                        "ports": [_port("cfg", "read", "struct", kind="param")],
                    }
                ],
                has_state=True,
                cpp_header="app/affine.hpp",
            ),
            _compute(
                "ScaleAndBias",
                _port("x"),
                _port("out", "write"),
                nttp_params=[_nttp("scale", "f64", "double")],
                params={"cpp_type": "double", "type": "f64"},
                extra_methods=[
                    {
                        "kind": "init",
                        "name": "init",
                        "is_static": True,
                        "ports": [_port("bias", "read", "f64", kind="param")],
                    }
                ],
                has_state=True,
                cpp_header="app/scale_bias.hpp",
            ),
            _init_node(
                "RuntimeF32",
                _port("value", "read", "f32", kind="param"),
                _port("output", "write", "F32"),
                params={"cpp_type": "float", "type": "f32"},
                cpp_type="tapeout::RuntimeConstantF32",
            ),
        ],
    )


def _family_registry_payload() -> JsonObject:
    """Shared Vec<n> + tensor family registry (also imported by tests/test_elementwise.py)."""
    n_inf = _nttp("n", source="inferred")
    n_exp = _nttp("n", source="explicit")
    vec_n = [_param_ref("n")]
    return _registry(
        types=[_opaque("Vec", [_nttp("n")])],
        nodes=[
            _compute(
                "FillVec",
                _port("v"),
                _port("out", "write", "Vec", type_args=vec_n),
                nttp_params=[n_exp],
            ),
            _compute(
                "RollingVector",
                _port("x", "read", "Vec", type_args=vec_n),
                _port("out", "write", "Vec", type_args=vec_n),
                nttp_params=[n_inf, _nttp("window", source="explicit")],
                has_state=True,
            ),
            _compute(
                "DotVec",
                _port("a", "read", "Vec", type_args=vec_n),
                _port("b", "read", "Vec", type_args=vec_n),
                _port("out", "write"),
                nttp_params=[n_inf],
            ),
            _compute(
                "RollingTensor",
                _port("x", "read", kind="tensor", ndim=1, dims=["n"]),
                _port("out", "write", kind="tensor", ndim=1, dims=["n"]),
                nttp_params=[n_inf],
                has_state=True,
            ),
            _compute(
                "DotTensor",
                _port("a", "read", kind="tensor", ndim=1, dims=["n"]),
                _port("b", "read", kind="tensor", ndim=1, dims=["n"]),
                _port("out", "write"),
                nttp_params=[n_inf],
            ),
            _compute(
                "Shift",
                _port("x"),
                _port("out", "write"),
                nttp_params=[
                    _nttp("offset", "u64", "std::uint64_t"),
                    _nttp(
                        "cfg",
                        "struct",
                        "app::ShiftCfg",
                        fields=[{"name": "step", "cpp_type": "std::uint64_t", "type": "u64"}],
                    ),
                ],
            ),
        ],
    )


def _cfg_registry() -> JsonObject:
    cfg = _nttp(
        "cfg",
        "struct",
        "app::Config",
        cpp_header="f.hpp",
        fields=[{"name": "value", "type": "i64", "cpp_type": "std::int64_t"}],
    )
    return _registry(
        types=[_opaque("FilterVal", [cfg], cpp_header="f.hpp")],
        nodes=[
            _compute(
                "Filter", _port("x"), _port("out", "write"), nttp_params=[cfg], cpp_header="f.hpp"
            )
        ],
    )


def _import_split_pkg(
    tmp_path: Path, pkg_name: str, raw: Mapping[str, object]
) -> ModuleType:
    schema = load_registry_schema(raw)
    pkg = tmp_path / pkg_name
    pkg.mkdir()
    (pkg / "types.py").write_text(generate_types_code(schema), encoding="utf-8")
    (pkg / "nodes.py").write_text(
        generate_nodes_code(schema, types_module=".types"), encoding="utf-8"
    )
    (pkg / "__init__.py").write_text(generate_split_init_code(schema), encoding="utf-8")
    sys.path.insert(0, str(tmp_path))
    try:
        return importlib.import_module(pkg_name)
    finally:
        sys.path.remove(str(tmp_path))
        for k in list(sys.modules):
            if k == pkg_name or k.startswith(f"{pkg_name}."):
                sys.modules.pop(k, None)


@dataclass(frozen=True)
class _Bundle:
    mod: ModuleType
    registry: NodeRegistry


@pytest.fixture(scope="module")
def structural_bundle(tmp_path_factory: pytest.TempPathFactory) -> _Bundle:
    spec = load_registry(_structural_registry_dict())
    root = tmp_path_factory.mktemp("structural_mod")
    mod = generate_and_load(root, spec, name="_mod_structural")
    return _Bundle(mod=mod, registry=index_registry(spec))


@pytest.fixture(scope="module")
def family_bundle(tmp_path_factory: pytest.TempPathFactory) -> _Bundle:
    spec = load_registry(_family_registry_payload())
    root = tmp_path_factory.mktemp("family_mod")
    mod = generate_and_load(root, spec, name="_mod_family")
    return _Bundle(mod=mod, registry=index_registry(spec))


@pytest.fixture(scope="module", params=["bundle", "split"])
def output_bundle(
    tmp_path_factory: pytest.TempPathFactory, request: pytest.FixtureRequest
) -> _Bundle:
    x_port, out = _port("x"), _port("out", "write")
    block = _port("block", "write", kind="tensor", ndim=1, dims=[2])
    n, n_inf, len_inf = _nttp("n"), _nttp("n", source="inferred"), _nttp("len", source="inferred")
    vec_n = [_param_ref("n")]
    raw = _registry(
        include_f32=True,
        types=[_opaque("Vec", [n])],
        nodes=[
            _compute("Sink", x_port),
            _compute("Pair", x_port, out, block),
            _compute("Scale", x_port, out, nttp_params=[n]),
            _compute(
                "Flatten",
                _port("x", "read", "Vec", kind="tensor", type_args=vec_n, ndim=2, dims=[2, 3]),
                _port("flat", "write", "Vec", kind="tensor", type_args=vec_n, ndim=1, dims=["n"]),
                out,
                _port("grid", "write", kind="tensor", ndim=2, dims=[3, 2]),
                nttp_params=[n],
            ),
            _compute(
                "Expand",
                x_port,
                _port("block", "write", kind="tensor", ndim=1, dims=["n"]),
                nttp_params=[n],
            ),
            _compute(
                "FillVec",
                x_port,
                _port("out", "write", "Vec", type_args=vec_n),
                nttp_params=[_nttp("n", source="explicit")],
            ),
            _compute(
                "EmitVec",
                x_port,
                _port("ev", "write", "Vec", kind="event", type_args=vec_n),
                nttp_params=[_nttp("n", source="explicit")],
            ),
            _compute(
                "SplitVec",
                x_port,
                _port("val", "write", "Vec", type_args=vec_n),
                _port("ev", "write", "Vec", kind="event", type_args=vec_n),
                nttp_params=[_nttp("n", source="explicit")],
            ),
            _compute(
                "RollingVector",
                _port("x", "read", "Vec", type_args=vec_n),
                _port("out", "write", "Vec", type_args=vec_n),
                nttp_params=[n_inf, _nttp("window", source="explicit")],
                has_state=True,
            ),
            _compute(
                "OnVecEvent",
                _port("ev", "read", "Vec", kind="event_payload", type_args=vec_n),
                _port("out", "write", "Vec", type_args=vec_n),
                nttp_params=[n_inf],
                method_kind="event",
                method_name="on_ev",
            ),
            _compute(
                "PassVecTensor",
                _port("x", "read", "Vec", kind="tensor", type_args=vec_n, ndim=1, dims=["len"]),
                _port("out", "write", "Vec", kind="tensor", type_args=vec_n, ndim=1, dims=["len"]),
                nttp_params=[n_inf, len_inf],
            ),
        ],
    )
    spec = load_registry(raw)
    root = tmp_path_factory.mktemp(f"output_mod_{request.param}")
    if request.param == "split":
        mod = _import_split_pkg(root, "_output_types_split", raw)
    else:
        mod = generate_and_load(root, spec, name="_output_types_bundle")
    return _Bundle(mod=mod, registry=index_registry(spec))


# ---------------------------------------------------------------------------
# Dedup, signed-zero, scalar normalization, codegen validation, and prep
# ---------------------------------------------------------------------------


def test_normalize_f32_and_dedup_distinguish_signed_zero_and_types(
    structural_bundle: _Bundle,
) -> None:
    mod = structural_bundle.mod
    exact_val = (1 << 24) + 2
    assert normalize_f32(exact_val, context="x") == float(exact_val)
    assert struct.pack(">f", normalize_f32(-0.0, context="x")) == b"\x80\x00\x00\x00"
    with pytest.raises(ValueError, match="f32"):
        normalize_f32((1 << 24) + 1, context="x")
    with pytest.raises(ValueError, match="overflows.*f32"):
        normalize_f32(F32_MAX + 2.0**102, context="x")

    # Non-StructuralValue args fail immediately at NodeCall construction.
    for bad in (1.0, True, {"scale": 1.0}, DecodedParamStruct((("scale", 1.0),))):
        with pytest.raises(TypeError, match="must be a StructuralValue"):
            NodeCall("ConstantF32", nttp_args=(("value", cast(StructuralValue, bad)),))

    with Graph() as g:
        x = mod.F64.external("x")
        assert mod.ConstantF64(1.5).ref == mod.ConstantF64(1.5).ref
        assert mod.ConstantF64(0.0).ref != mod.ConstantF64(-0.0).ref
        assert mod.ConstantF32(exact_val).ref == mod.ConstantF32(float(exact_val)).ref
        assert mod.ConstantF32(1.0 + 2.0**-25).ref == mod.ConstantF32(1.0).ref

        # Direct NodeCall deduplicates with generated factory and populates known_value_type.
        nid_direct = g.add_node(
            NodeCall("ConstantF32", nttp_args=(("value", StructuralScalar("f32", 2.0)),))
        )
        assert g.known_value_type(OutputRef(nid_direct, "out")) is None
        c_fac = mod.ConstantF32(2.0)
        assert isinstance(c_fac.ref, OutputRef) and nid_direct == c_fac.ref.node_id
        assert g.known_value_type(c_fac.ref) == ValueType.plain("F32")

        # Failed factory call leaves graph unchanged.
        before = g.node_count
        with pytest.raises(ValueError, match="overflows target float"):
            mod.ConstantF32(F32_MAX + 2.0**102)
        assert g.node_count == before

        # Struct structural constants distinguish +0.0 vs -0.0 inside fields.
        cfg_pos = mod.AffineCfg(scale=1.0, offset=0.0, count=2, enabled=True)
        cfg_neg = mod.AffineCfg(scale=1.0, offset=-0.0, count=2, enabled=True)
        assert (
            mod.AffineStructConst(x=x, cfg=cfg_pos).ref
            == mod.AffineStructConst(x=x, cfg=cfg_pos).ref
        )
        assert (
            mod.AffineStructConst(x=x, cfg=cfg_pos).ref
            != mod.AffineStructConst(x=x, cfg=cfg_neg).ref
        )

        # Combined Const + runtime Param stays independent (not deduplicated).
        assert (
            mod.ScaleAndBias(x=x, scale=2.0, bias=1.0).ref
            != mod.ScaleAndBias(x=x, scale=2.0, bias=1.0).ref
        )

    # Direct NodeCall dedup distinguishes bool/i64/u64/f64 and np.float32 signed zero.
    g2 = Graph()
    ids = {
        g2.add_node(NodeCall("Any", nttp_args=(("v", sv),)))
        for sv in (
            StructuralScalar("bool", False),
            StructuralScalar("i64", 0),
            StructuralScalar("u64", 0),
            StructuralScalar("f64", 0.0),
            StructuralScalar("f64", -0.0),
            coerce_structural_scalar(np.float32(0.0), "f32", context="p"),
            coerce_structural_scalar(np.float32(-0.0), "f32", context="n"),
        )
    }
    assert len(ids) == 7


def test_codegen_structural_validation_split_and_docstring(
    structural_bundle: _Bundle,
) -> None:
    spec = load_registry(_structural_registry_dict())
    mod = structural_bundle.mod

    assert "class AffineCfg(" in generate_params_code(spec)
    assert "validate_nttp_param" in generate_nodes_code(
        spec, types_module=".types", params_module=".params"
    )
    assert "AffineCfg" in generate_split_init_code(spec)

    doc = mod.ScaleAndBias.__doc__ or ""
    assert all(tok in doc for tok in ("recompilation", "`scale`", "board creation", "`bias`"))

    with Graph() as g:
        x = mod.F64.external("x")
        with pytest.raises(TypeError, match="expected finite float"):
            mod.ConstantF64(True)
        for bad in (math.nan, math.inf):
            with pytest.raises(ValueError, match="finite float"):
                mod.ConstantF64(bad)
        with pytest.raises(ValueError, match="overflows.*f32"):
            mod.ConstantF32(1e40)
        with pytest.raises(ValueError, match="f32"):
            mod.RuntimeF32((1 << 24) + 1)
        with pytest.raises(ValidationError, match="f32"):
            mod.AffineCfg(scale=(1 << 24) + 1, offset=0.0, count=1, enabled=True)
        with pytest.raises(TypeError, match="expected AffineCfg"):
            mod.AffineStructConst(x=x, cfg={"scale": 1.0})

        # Struct f32 field is normalized directly to binary32.
        out = mod.AffineStructConst(
            x=x, cfg=mod.AffineCfg(scale=1.1, offset=-0.0, count=-5, enabled=False)
        )
        assert isinstance(out.ref, OutputRef)
        node = g.nodes[out.ref.node_id]
        assert isinstance(node, NodeCall)
        stored_cfg = dict(node.nttp_args)["cfg"]
        assert isinstance(stored_cfg, StructuralStruct)
        assert (
            dict(stored_cfg.fields)["scale"].value == struct.unpack(">f", struct.pack(">f", 1.1))[0]
        )


def test_runtime_f64_requires_exact_integers(structural_bundle: _Bundle) -> None:
    mod = structural_bundle.mod
    with Graph() as g:
        x = mod.F64.external("x")
        exact = mod.ScaleAndBias(x=x, scale=1, bias=2**53 + 2)
        call = g.nodes[exact.ref.node_id]
        assert isinstance(call, NodeCall) and call.params == 2**53 + 2
        with pytest.raises(ValueError, match="9007199254740993.*f64"):
            mod.ScaleAndBias(x=x, scale=1, bias=2**53 + 1)


def test_struct_field_f64_requires_exact_integers(structural_bundle: _Bundle) -> None:
    mod = structural_bundle.mod
    with pytest.raises(ValidationError, match="9007199254740993.*f64"):
        mod.AffineCfg(scale=1, offset=2**53 + 1, count=1, enabled=True)


def test_prep_validation_wire_roundtrip_and_decoded_reserialization(
    structural_bundle: _Bundle,
) -> None:
    mod, prep_reg = structural_bundle.mod, structural_bundle.registry
    with Graph() as g:
        x = mod.F64.external("x")
        scaled = mod.ScaleConst(x=mod.ConstantF64(2.5), factor=3.0)
        affine = mod.AffineStructConst(
            x=scaled, cfg=mod.AffineCfg(scale=0.5, offset=1.25, count=7, enabled=True)
        )
        g.add_output("a", affine)
        g.add_output("b", mod.ScaleAndBias(x=x, scale=4.0, bias=0.25))

    validated = validate_graph(snapshot_from_graph(g), prep_reg)
    assert len(build_access_table_and_call_graph(validated).access_table.calls) > 0

    wire_snap = load_graph_json(g.to_json())
    wire_val = validate_graph(wire_snap, prep_reg)
    assert wire_val.resolved_nttp_args == validated.resolved_nttp_args

    # Reusing a wire-decoded NodeCall (StructuralStruct) in a new Graph re-serializes cleanly.
    decoded_affine = next(
        n
        for n in wire_snap.nodes.values()
        if isinstance(n, NodeCall) and n.definition == "AffineStructConst"
    )
    assert isinstance(dict(decoded_affine.nttp_args)["cfg"], StructuralStruct)
    g2 = Graph()
    g2.declare_scalar_external("x", "F64")
    g2.add_node(
        NodeCall(
            "AffineStructConst",
            inputs=(("x", ExternalRef("x")),),
            nttp_args=decoded_affine.nttp_args,
        )
    )
    assert (
        validate_graph(load_graph_json(g2.to_json()), prep_reg).resolved_nttp_args[0]
        == (
            wire_val.resolved_nttp_args[
                next(i for i, n in wire_snap.nodes.items() if n == decoded_affine)
            ]
        )
    )

    # Validation rejects missing, extra, or mistyped NTTP args (live and wire round-trip).
    for bad_args, pat in (
        ((), "missing required NTTP argument"),
        (
            (("value", StructuralScalar("f64", 1.0)), ("extra", StructuralScalar("i64", 2))),
            "unexpected NTTP argument",
        ),
        ((("value", StructuralScalar("u64", 3)),), r"expected f64, got StructuralScalar\('u64'\)"),
    ):
        g_bad = Graph()
        g_bad.add_node(NodeCall(definition="ConstantF64", nttp_args=bad_args))
        for snap in (snapshot_from_graph(g_bad), load_graph_json(g_bad.to_json())):
            with pytest.raises(GraphValidationError, match=pat):
                validate_graph(snap, prep_reg)

    # Non-finite float nested inside a structural struct is rejected at factory call.
    with Graph():
        x_bad = mod.F64.external("x")
        with pytest.raises(ValueError, match="finite float"):
            mod.AffineStructConst(
                x=x_bad, cfg=mod.AffineCfg(scale=1.0, offset=math.nan, count=1, enabled=True)
            )


def test_duplicate_nttp_as_dict_and_field_serializer_safety(
    structural_bundle: _Bundle,
) -> None:
    mod, prep_reg = structural_bundle.mod, structural_bundle.registry
    with pytest.raises(ValueError, match="duplicate nttp_args key 'value'"):
        NodeCall(
            definition="ConstantF64",
            nttp_args=(
                ("value", StructuralScalar("f64", 1.0)),
                ("value", StructuralScalar("f64", 2.0)),
            ),
        )

    @dataclass(frozen=True)
    class DisplayStruct:
        factor: float
        shift: int

        def as_dict(self) -> dict[str, object]:
            return {"factor": "CORRUPTED", "shift": -999}

    assert encode_wire_value(DisplayStruct(factor=2.5, shift=7)) == {"factor": 2.5, "shift": 7}

    # Subclass with @field_serializer must not alter structural wire encoding.
    custom_cfg_cls = type(
        "CustomConfig",
        (mod.AffineCfg,),
        {"serialize_count": field_serializer("count")(lambda _self, v: v + 1)},
    )
    with Graph() as g:
        x = mod.F64.external("x")
        out = mod.AffineStructConst(
            x=x, cfg=custom_cfg_cls(scale=2.0, offset=1.5, count=3, enabled=True)
        )
        g.add_output("out", out)
    live = prepare_graph(g, prep_reg).validated.resolved_nttp_args
    wire = prepare_graph(load_graph_json(g.to_json()), prep_reg).validated.resolved_nttp_args
    assert live == wire
    resolved_cfg = next(iter(wire.values()))["cfg"]
    assert isinstance(resolved_cfg, StructuralStruct)
    assert dict(resolved_cfg.fields)["count"] == StructuralScalar("i64", 3)


def test_stale_runtime_param_contract_prevents_rounding_an_exact_integer(
    structural_bundle: _Bundle,
) -> None:
    mod, original = structural_bundle.mod, structural_bundle.registry
    with Graph() as graph:
        x = mod.F64.external("x")
        y = mod.ScaleAndBias(x=x, scale=1.0, bias=16_777_217)
        graph.add_output("y", y)

    raw = _structural_registry_dict()
    nodes = raw["nodes"]
    scale = next(n for n in nodes if n["name"] == "ScaleAndBias")
    scale["params"] = {"cpp_type": "float", "type": "f32"}
    scale["methods"][0]["ports"][0]["type"] = "f32"
    changed = index_registry(load_registry(raw))

    assert isinstance(y.ref, OutputRef)
    for target in (graph, load_graph_json(graph.to_json())):
        call = prepare_graph(target, original).validated.snapshot.nodes[y.ref.node_id]
        assert isinstance(call, NodeCall) and call.params == 16_777_217.0
        with pytest.raises(GraphValidationError) as exc_info:
            prepare_graph(target, changed)
        msg = str(exc_info.value)
        assert "node family 'ScaleAndBias'" in msg
        assert "methods[0].ports[0].type: expected 'f64', found 'f32'" in msg


def test_obsolete_bounds_rejected_in_registry_and_saved_contracts(
    structural_bundle: _Bundle,
) -> None:
    mod = structural_bundle.mod
    with Graph() as g:
        x_in = mod.F64.external("x")
        cfg = mod.AffineCfg(scale=1, offset=0, count=1, enabled=True)
        x_rt = mod.AffineRuntimeStruct(x=x_in, cfg=cfg)
        x_const = mod.AffineStructConst(x=x_rt, cfg=cfg)
        g.add_output("out", mod.ScaleAndBias(x=x_const, scale=1, bias=0))

    raw = _structural_registry_dict()
    wire = json.loads(g.to_json())
    raw_nodes = raw["nodes"]
    for declarations, payload, loader, err in (
        ({str(n["name"]): n for n in raw_nodes}, raw, load_registry_schema, RegistryError),
        (wire["contracts"]["nodes"], wire, load_graph_json, GraphLoadError),
    ):
        for decl in (
            declarations["ScaleAndBias"]["params"],
            declarations["ScaleAndBias"]["nttp_params"][0],
            declarations["AffineRuntimeStruct"]["params"]["fields"][0],
            declarations["AffineStructConst"]["nttp_params"][0]["fields"][0],
        ):
            decl["bounds"] = {}
            with pytest.raises(err, match="bounds"):
                loader(json.dumps(payload))
            del decl["bounds"]


# ---------------------------------------------------------------------------
# Unsigned u64, .map, family inference, Tensor specialization & dense inverses
# ---------------------------------------------------------------------------


def test_unsigned_template_arguments_in_generated_calls_and_json(
    family_bundle: _Bundle,
) -> None:
    mod, prep_reg = family_bundle.mod, family_bundle.registry
    maximum = (1 << 64) - 1
    with Graph() as g:
        x = mod.F64.external("x")
        cfg = mod.ShiftCfg(step=maximum)
        y = mod.Shift(x=x, offset=0, cfg=cfg)
        g.add_output("y", y)

        for bad in (-1, 1 << 64):
            with pytest.raises(ValueError, match="offset.*u64 range"):
                mod.Shift(x=x, offset=bad, cfg=cfg)
            with pytest.raises(ValueError, match="step.*u64 range"):
                mod.ShiftCfg(step=bad)
            with pytest.raises(ValueError, match="step.*u64 range"):
                mod.Shift(x=x, offset=0, cfg=cfg.model_copy(update={"step": bad}))

    saved = g.to_json()
    assert isinstance(y.ref, OutputRef)
    validated = prepare_graph(load_graph_json(saved), prep_reg).validated
    assert validated.resolved_nttp_args[y.ref.node_id] == {
        "offset": StructuralScalar("u64", 0),
        "cfg": StructuralStruct((("step", StructuralScalar("u64", maximum)),)),
    }
    for bad in (-1, 1 << 64):
        wire = json.loads(saved)
        args = wire["nodes"][y.ref.node_id]["nttp_args"]
        args["offset"]["value"] = bad
        with pytest.raises(GraphLoadError, match="u64 range"):
            load_graph_json(json.dumps(wire))
        args["offset"]["value"] = 0
        args["cfg"]["value"]["step"]["value"] = bad
        with pytest.raises(GraphLoadError, match="u64 range"):
            load_graph_json(json.dumps(wire))


def test_map_shares_parameter_struct_and_infers_element_types(
    structural_bundle: _Bundle, family_bundle: _Bundle
) -> None:
    ms, mf = structural_bundle.mod, family_bundle.mod
    with Graph() as g1:
        x = ms.F64.external_tensor("x", (3,))
        cfg = ms.AffineCfg(scale=2, offset=1, count=4, enabled=True)
        y = ms.AffineRuntimeStruct.map(x=x, cfg=cfg)
        z = ms.AffineStructConst.map(x=y, cfg=cfg)
        with pytest.raises(TypeError, match="expected AffineCfg"):
            ms.AffineRuntimeStruct.map(x=x, cfg=cfg.model_dump())
        scalar = ms.AffineStructConst(x=x[0], cfg=cfg)
    assert (
        isinstance(y.ref, OutputRef)
        and isinstance(z.ref, OutputRef)
        and isinstance(scalar.ref, OutputRef)
    )
    runtime, mapped, ordinary = (
        g1.nodes[y.ref.node_id],
        g1.nodes[z.ref.node_id],
        g1.nodes[scalar.ref.node_id],
    )
    assert isinstance(runtime, NodeCall) and runtime.params == cfg
    assert (
        isinstance(mapped, NodeCall)
        and isinstance(ordinary, NodeCall)
        and mapped.nttp_args == ordinary.nttp_args
    )

    with Graph() as g2:
        t = mf.F64.external_tensor("x", (2, 4))
        v = mf.FillVec.map(v=t, n=3)
        rolled = mf.RollingVector.map(x=v, window=7)
        assert rolled.shape == (2, 4)
        assert rolled.element_value_type == ValueType("Vec", (("n", StructuralScalar("u64", 3)),))
        assert isinstance(rolled.ref, OutputRef)
        call = g2.nodes[rolled.ref.node_id]
        assert isinstance(call, NodeCall) and call.nttp_args == (
            ("window", StructuralScalar("u64", 7)),
        )
        with pytest.raises(ValueError, match="conflicting bindings.*'n'"):
            mf.DotVec.map(a=rolled, b=mf.Vec.external("b", n=5))


def test_family_resolution_inferred_nttps_and_propagation_live_and_wire(
    family_bundle: _Bundle,
) -> None:
    mod, prep_reg = family_bundle.mod, family_bundle.registry
    assert list(inspect.signature(mod.RollingVector).parameters) == ["x", "window", "graph"]
    assert list(inspect.signature(mod.RollingTensor).parameters) == ["x", "graph"]
    assert list(inspect.signature(mod.DotVec).parameters) == ["a", "b", "graph"]

    vec3 = ValueType("Vec", (("n", StructuralScalar("u64", 3)),))
    vec7 = ValueType("Vec", (("n", StructuralScalar("u64", 7)),))
    with Graph() as g:
        s = mod.F64.external("s")
        v3, v7 = mod.FillVec(v=s, n=3), mod.FillVec(v=s, n=7)
        r3, r7 = mod.RollingVector(x=v3, window=10), mod.RollingVector(x=v7, window=4)
        assert r3.value_type == vec3 and r7.value_type == vec7
        d3, d7 = mod.DotVec(a=v3, b=r3), mod.DotVec(a=v7, b=r7)
        with pytest.raises(ValueError, match="conflicting bindings"):
            mod.DotVec(a=v3, b=v7)

        t32, t16 = mod.F64.external_tensor("t32", (32,)), mod.F64.external_tensor("t16", (16,))
        rt32 = mod.RollingTensor(x=t32)
        assert rt32.shape == (32,)
        dt32 = mod.DotTensor(a=t32, b=rt32)
        with pytest.raises(ValueError, match="conflicting bindings"):
            mod.DotTensor(a=t32, b=t16)
        for name, out in (("d3", d3), ("d7", d7), ("dt32", dt32), ("r3", r3)):
            g.add_output(name, out)

    live_prep = prepare_graph(g, prep_reg)
    wire_prep = prepare_graph(load_graph_json(json.dumps(serialize_graph(g))), prep_reg)
    assert live_prep.validated.resolved_nttp_args == wire_prep.validated.resolved_nttp_args
    assert live_prep.validated.node_output_types == wire_prep.validated.node_output_types

    resolved: list[tuple[str, dict[str, StructuralValue]]] = [
        (node.definition, dict(args))
        for nid, args in live_prep.validated.resolved_nttp_args.items()
        if isinstance(node := live_prep.validated.snapshot.nodes[nid], NodeCall)
    ]

    def _u64(v: int) -> StructuralValue:
        return StructuralScalar("u64", v)

    assert ("RollingVector", {"n": _u64(3), "window": _u64(10)}) in resolved
    assert ("DotVec", {"n": _u64(7)}) in resolved
    assert ("RollingTensor", {"n": _u64(32)}) in resolved

    # Conflicting sizes also fail in prep when bypassing factories.
    with Graph() as g_bad:
        g_bad.declare_scalar_external("a3", vec3)
        g_bad.declare_scalar_external("b5", ValueType("Vec", (("n", _u64(5)),)))
        nid = g_bad.add_node(
            NodeCall("DotVec", inputs=(("a", ExternalRef("a3")), ("b", ExternalRef("b5"))))
        )
        g_bad.add_output_ref("out", OutputRef(nid, "out"), type_name="F64")
    for target in (g_bad, load_graph_json(json.dumps(serialize_graph(g_bad)))):
        with pytest.raises(GraphValidationError, match="conflicting bindings"):
            prepare_graph(target, prep_reg)


def test_concrete_parameterized_type_preserved_through_tensor_operations(
    family_bundle: _Bundle,
) -> None:
    mod, prep_reg = family_bundle.mod, family_bundle.registry
    vec3 = ValueType("Vec", (("n", StructuralScalar("u64", 3)),))

    with Graph() as g:
        v3_a = mod.Vec.external("v3_a", n=3)
        v3_b = mod.Vec.external("v3_b", n=3)
        v5 = mod.Vec.external("v5", n=5)
        with pytest.raises(TypeError, match=r"Vec<n=3>.*Vec<n=5>"):
            Tensor.from_1d([v3_a, v5])
        with pytest.raises(TypeError, match=r"Vec<n=3>.*Vec<n=5>"):
            Tensor.from_2d([[v3_a, v5]])

        t3, t5 = Tensor.from_1d([v3_a, v3_b]), Tensor.from_1d([v5])
        with pytest.raises(TypeError, match=r"Vec<n=3>.*Vec<n=5>"):
            Tensor.hstack([t3, t5])
        with pytest.raises(TypeError, match=r"Vec<n=3>.*Vec<n=5>"):
            Tensor.vstack([t3, Tensor.from_1d([v5, v5])])

        ext_t1 = mod.Vec.external_tensor("ext_t1", (2, 2), n=3)
        ext_t2 = g.add_external_tensor("ext_t2", mod.Vec, (2, 2), n=3)
        assert ext_t1.element_value_type == ext_t2.element_value_type == vec3
        ext_rolled = mod.RollingVector(x=ext_t1[0, 1], window=4)
        assert ext_rolled.value_type == vec3

        spec = t3.materialize()
        assert isinstance(spec.ref, OutputRef)
        gather_node = g.nodes[spec.ref.node_id]
        assert isinstance(gather_node, TensorGather) and gather_node.element_type == vec3

        t3_rewrapped = Tensor(mod.Vec, g, spec=spec)
        assert t3_rewrapped.element_value_type == vec3
        elem0 = t3_rewrapped[0]
        assert (
            isinstance(elem0, Scalar)
            and elem0.value_type == vec3
            and isinstance(elem0.ref, OutputRef)
        )
        idx_node = g.nodes[elem0.ref.node_id]
        assert isinstance(idx_node, TensorIndex) and idx_node.element_type == vec3

        rolled = mod.RollingVector(x=elem0, window=4)
        assert g.add_output("t3", t3).value_type == vec3
        g.add_output("rolled", rolled)
        g.add_output("ext_rolled", ext_rolled)

    live_prep = prepare_graph(g, prep_reg)
    wire_prep = prepare_graph(load_graph_json(g.to_json()), prep_reg)
    assert live_prep.validated.resolved_nttp_args == wire_prep.validated.resolved_nttp_args
    assert live_prep.validated.external_types["ext_t1"] == vec3
    assert live_prep.validated.external_types["ext_t2"] == vec3

    with Graph():
        with pytest.raises(ValueError, match="ambient"):
            Tensor.from_1d([v3_a, v5])
        with pytest.raises(ValueError, match="ambient"):
            Tensor.from_2d([[v3_a, v5]])


@pytest.mark.parametrize("direct_first", [False, True])
def test_dense_inverse_keeps_specialization(tmp_path: Path, direct_first: bool) -> None:
    raw = _family_registry_payload()
    vec_n = [_param_ref("n")]
    nodes = raw["nodes"]
    nodes.append(
        _compute(
            "PassMatrix",
            _port("x", "read", "Vec", kind="tensor", type_args=vec_n, ndim=2, dims=[None, None]),
            _port("out", "write", "Vec", kind="tensor", type_args=vec_n, ndim=2, dims=[2, 3]),
            nttp_params=[_nttp("n", source="inferred")],
        )
    )
    mod = generate_and_load(tmp_path, load_registry(raw), name=f"matrix_bundle_{direct_first}")
    vec3 = ValueType("Vec", (("n", StructuralScalar("u64", 3)),))
    with Graph() as g:
        external = mod.Vec.external_tensor("m", (2, 3), n=3)
        generated = mod.PassMatrix(x=external)
        for name, m, other in (
            ("external", external, Tensor(mod.Vec, g, spec=external.spec)),
            ("generated", generated, mod.PassMatrix(x=external)),
        ):
            if direct_first:
                direct = other.reshape(3, 2)
            linked = m.trigger_like(external)
            before = g.node_count
            t = linked.T.tag("transpose")
            assert isinstance(g.nodes[before], TensorTranspose)
            first = mod.PassMatrix(x=t)
            after_first = g.node_count
            restored = t.T
            assert restored.ref == data_of(m.ref) and not restored.is_event
            assert restored.element_value_type == vec3 and t.element_value_type == vec3
            assert restored.get_tags() == set() and g.node_count == after_first
            assert linked.reshape(2, 3).ref == restored.ref
            flat = linked.reshape(6)
            assert isinstance(g.nodes[after_first], TensorReshape)
            assert flat.reshape(2, 3).ref == restored.ref and g.node_count == after_first + 1
            assert mod.PassMatrix(x=t).ref == first.ref
            second = mod.PassMatrix(x=restored)
            assert second.ref == mod.PassMatrix(x=m).ref and second.ref != first.ref
            g.add_output(name + "_transpose", first)
            g.add_output(name + "_original", second)
            g.add_output(name + "_flat", flat)

            chained = flat.reshape(3, 2)
            if not direct_first:
                direct = other.reshape(3, 2)
            rewrapped = Tensor(mod.Vec, g, spec=flat.spec)
            recovered = rewrapped.reshape(2, 3)
            assert (
                recovered.ref == restored.ref
                and not recovered.is_event
                and recovered.element_value_type == vec3
            )
            for view in (flat, chained):
                assert isinstance(view.ref, OutputRef)
                node = g.nodes[view.ref.node_id]
                assert isinstance(node, TensorReshape) and node.source == m.spec
            g.add_output(name + "_reshaped", chained)
            consumer = mod.PassMatrix(x=chained)
            g.add_output(name + "_consumer", consumer)
            for view in (direct, rewrapped.reshape(3, 2)):
                assert view.ref == chained.ref and view.element_value_type == vec3
                assert g.output_name_for(view) == name + "_reshaped"
                assert mod.PassMatrix(x=view).ref == consumer.ref

    registry = load_prep_registry(raw)
    assert prepare_graph(g, registry).validated.node_output_types == (
        prepare_graph(load_graph_json(g.to_json()), registry).validated.node_output_types
    )


def test_aggregate_tensor_symbolic_dims_enforced_across_all_members() -> None:
    raw = _registry(
        nodes=[
            _compute(
                "AggSymbolic",
                _port("xs", "read", kind="aggregate_tensor", dims=["n", None]),
                _port("out", "write"),
                nttp_params=[_nttp("n", source="inferred")],
            )
        ]
    )
    prep_reg = load_prep_registry(raw)

    def _run(shape_b: tuple[int, int]) -> NodeCall:
        with Graph() as g:
            g.declare_tensor_external("a", "F64", (3, 2))
            g.declare_tensor_external("b", "F64", shape_b)
            nid = g.add_node(
                NodeCall(
                    definition="AggSymbolic",
                    aggregate_tensor_inputs=(
                        (
                            "xs",
                            (
                                TensorSpec(ExternalRef("a"), (3, 2)),
                                TensorSpec(ExternalRef("b"), shape_b),
                            ),
                        ),
                    ),
                )
            )
            g.add_output_ref("out", OutputRef(nid, "out"), type_name="F64")
        prep = prepare_graph(g, prep_reg)
        assert dict(prep.validated.resolved_nttp_args[nid]) == {"n": StructuralScalar("u64", 3)}
        node = g.nodes[nid]
        assert isinstance(node, NodeCall)
        return node

    _run((3, 5))
    with pytest.raises(
        GraphValidationError,
        match=r"conflicting bindings for template parameter 'n'.*port 'xs'\[1\] dims\[0\]",
    ):
        _run((5, 2))


# ---------------------------------------------------------------------------
# Codegen symbol / keyword / cls / element_type collisions
# ---------------------------------------------------------------------------


def test_codegen_rejects_shadowing_reserved_names_and_cls_nttp(tmp_path: Path) -> None:
    # 1. Outputs handle collision & reserved '_to' on node NTTP.
    for bad_name, pat in (
        ("PairOutputs", "collides with generated NodeOutputs handle class"),
        ("_to", "reserved '_to'"),
    ):
        raw = _registry(
            nodes=[
                _init_node(
                    "Pair",
                    _port("a", "write", immutable=True),
                    _port("b", "write", immutable=True),
                    nttp_params=[_nttp(bad_name, "f64", "double")],
                )
            ]
        )
        with pytest.raises(ValueError, match=pat):
            load_registry(raw)
        schema = load_registry_schema(raw)
        with pytest.raises(ValueError, match=pat):
            generate_bundle(schema)
        with pytest.raises(ValueError, match=pat):
            generate_nodes_code(schema, types_module=".types")

    # 2. NTTP named 'F64' shadowing generated type symbol.
    shadow_schema = load_registry_schema(
        _registry(
            nodes=[
                _init_node(
                    "BadConst",
                    _port("out", "write", immutable=True),
                    nttp_params=[_nttp("F64", "f64", "double")],
                )
            ]
        )
    )
    for gen in (generate_bundle, lambda s: generate_nodes_code(s, types_module=".types")):
        with pytest.raises(ValueError, match="collides with generated type/param symbol"):
            gen(shadow_schema)

    # 3. Reserved module/kwarg names ('graph', 'REGISTRY_HASH') claimed by structs.
    for reserved in ("graph", "REGISTRY_HASH"):
        rschema = load_registry_schema(
            _registry(
                nodes=[
                    _compute(
                        "UseReserved",
                        _port("x"),
                        _port("y", "write"),
                        nttp_params=[
                            _nttp(
                                "cfg",
                                "struct",
                                f"app::{reserved}",
                                cpp_header="bad.hpp",
                                fields=[{"name": "a", "type": "f64", "cpp_type": "double"}],
                            )
                        ],
                    )
                ]
            )
        )
        for gen in (
            generate_bundle,
            generate_params_code,
            generate_types_code,
            generate_split_init_code,
            lambda s: generate_nodes_code(s, types_module=".types", params_module=".params"),
        ):
            with pytest.raises(ValueError, match="Python symbol collision"):
                gen(rschema)

    # 4. 'cls' on value-type NTTP is rejected across entrypoints.
    cls_schema = load_registry_schema(
        _registry(types=[_opaque("BadVec", [_nttp("cls")])], include_f64=False)
    )
    for gen in (generate_bundle, generate_types_code):
        with pytest.raises(ValueError, match=r"reserved external\(\)/external_tensor\(\) argument"):
            gen(cls_schema)

    # 5. Node named TYPES and value family `Vec` with NTTP also named `Vec` work in bundle & split.
    types_raw = _registry(
        nodes=[
            _init_node(
                "TYPES",
                _port("output", "write", immutable=True),
                nttp_params=[_nttp("value", "f64", "double")],
            )
        ]
    )

    for types_mod in (
        generate_and_load(tmp_path, load_registry_schema(types_raw), name="types_node_bundle"),
        _import_split_pkg(tmp_path, "split_types_pkg", types_raw),
    ):
        with Graph() as g:
            g.add_output("c", types_mod.TYPES(3.5))
        assert g.node_count == 1

    vec_raw = _registry(types=[_opaque("Vec", [_nttp("Vec")])], include_f64=False)
    prep_vec = load_prep_registry(vec_raw)
    expected_vt = ValueType("Vec", (("Vec", StructuralScalar("u64", 4)),))
    for vec_mod in (
        generate_and_load(tmp_path, load_registry_schema(vec_raw), name="vec_shadow_bundle"),
        _import_split_pkg(tmp_path, "split_vec_shadow_pkg", vec_raw),
    ):
        with Graph() as g:
            v = vec_mod.Vec.external("v", Vec=4)
            vt = vec_mod.Vec.external_tensor("vt", (2,), Vec=4)
            assert v.value_type == expected_vt and vt.element_value_type == expected_vt
            g.add_output("out_v", v)
            g.add_output("out_vt", vt)
        assert prepare_graph(g, prep_vec).validated.external_types["v"] == expected_vt


def test_add_external_tensor_forwards_element_type_and_self_nttp_without_collision(
    tmp_path: Path,
) -> None:
    raw = _registry(
        types=[
            _opaque("Vec", [_nttp("element_type"), _nttp("self")]),
            _opaque("Sized", [_nttp("n")]),
        ]
    )
    mod = generate_and_load(tmp_path, load_registry(raw), name="collision_ext_tensor")
    prep_reg = load_prep_registry(raw)
    expected_vt = ValueType(
        "Vec", (("element_type", StructuralScalar("u64", 3)), ("self", StructuralScalar("u64", 5)))
    )
    expected_sized = ValueType("Sized", (("n", StructuralScalar("u64", 8)),))

    with Graph() as g:
        prices = g.add_external_tensor(name="prices", element_type=mod.F64, shape=(100,))
        partial_kw = g.add_external_tensor("partial", element_type=mod.F64, shape=(4,))
        sized_kw = g.add_external_tensor(name="sized", element_type=mod.Sized, shape=(2,), n=8)
        t1 = mod.Vec.external_tensor("v1", (2,), element_type=3, self=5)
        t2 = g.add_external_tensor("v2", mod.Vec, (2,), element_type=3, self=5)
        assert prices.element_value_type == partial_kw.element_value_type == ValueType.plain("F64")
        assert sized_kw.element_value_type == expected_sized
        assert t1.element_value_type == t2.element_value_type == expected_vt
        for name, out in (
            ("o_p", prices),
            ("o_k", partial_kw),
            ("o_s", sized_kw),
            ("o1", t1),
            ("o2", t2),
        ):
            g.add_output(name, out)

        add_ext: Any = g.add_external_tensor
        with pytest.raises(TypeError, match="missing required argument: 'shape'"):
            add_ext("bad", mod.F64)
        with pytest.raises(TypeError, match="takes 3 positional arguments"):
            add_ext("bad", mod.F64, (2,), 99)

    ext_types = prepare_graph(g, prep_reg, require_contracts=True).validated.external_types
    assert (
        ext_types["sized"] == expected_sized and ext_types["v1"] == ext_types["v2"] == expected_vt
    )


def test_tensor_ndim_without_dims_and_wildcard_output_dims_rejected_in_codegen(
    tmp_path: Path,
) -> None:
    rank_raw = _registry(
        nodes=[
            _compute("MatReduce", _port("x", "read", kind="tensor", ndim=2), _port("out", "write"))
        ]
    )
    mod = generate_and_load(tmp_path, load_registry(rank_raw), name="ndim_only")
    with Graph() as g:
        t1 = g.add_external_tensor("t1", mod.F64, (4,))
        t2 = g.add_external_tensor("t2", mod.F64, (2, 3))
        with pytest.raises(ValueError, match="expects rank 2"):
            mod.MatReduce(x=t1)
        g.add_output("out", mod.MatReduce(x=t2))

    wild_schema = load_registry_schema(
        _registry(
            nodes=[
                _compute(
                    "WildOut",
                    _port("out", "write", kind="tensor", ndim=2, dims=["n", None]),
                    nttp_params=[_nttp("n", source="explicit")],
                )
            ]
        )
    )
    for gen in (generate_bundle, lambda s: generate_nodes_code(s, types_module=".types")):
        with pytest.raises(ValueError, match="without wildcards"):
            gen(wild_schema)


# ---------------------------------------------------------------------------
# Transitive field contracts + atomic rollback on conflicting bindings
# ---------------------------------------------------------------------------


def test_bbo_external_records_transitive_field_contracts_and_detects_nested_drift(
    tmp_path: Path,
) -> None:
    def _book_reg(qty_type: str) -> JsonObject:
        return _registry(
            include_f32=True,
            types=[
                _struct_type(
                    "Level",
                    [{"name": "price", "type": "F64"}, {"name": "qty", "type": qty_type}],
                    cpp_header="book.hpp",
                ),
                _struct_type(
                    "BBO",
                    [{"name": "bid", "type": "Level"}, {"name": "ask", "type": "Level"}],
                    cpp_header="book.hpp",
                ),
            ],
        )

    raw = _book_reg("F64")
    mod = generate_and_load(tmp_path, load_registry(raw), name="bbo_contracts")
    reg, mutated_reg = load_prep_registry(raw), load_prep_registry(_book_reg("F32"))

    with Graph() as g_scalar:
        g_scalar.add_output("book", mod.BBO.external("book"))
    with Graph() as g_tensor:
        g_tensor.add_output("books", mod.BBO.external_tensor("books", (2,)))

    for g in (g_scalar, g_tensor):
        assert set(g.contracts.types) == {"BBO", "Level", "F64"}
        for target in (g, load_graph_json(g.to_json())):
            prepare_graph(target, reg, require_contracts=True)
            for strict in (False, True):
                with pytest.raises(
                    GraphValidationError, match="fields\\[1\\]\\.type: expected 'F64', found 'F32'"
                ):
                    prepare_graph(target, mutated_reg, require_contracts=strict)


def test_rejected_binding_batch_reserves_neither_node_nor_transitive_types(tmp_path: Path) -> None:
    def _pair_reg(version: str, member: str) -> JsonObject:
        return _registry(
            types=[
                _opaque("Detail", cpp_type=f"{version}::Detail"),
                _struct_type("Pair", [{"name": "first", "type": member}], cpp_type="Pair"),
            ],
            nodes=[
                _compute(
                    "MakePair",
                    _port("out", "write", "Pair"),
                    cpp_type=f"{version}::MakePair",
                    method_name="make",
                )
            ],
        )

    raw = _pair_reg("A", "F64")
    a = generate_and_load(tmp_path, load_registry(raw), name="pair_a")
    b = generate_and_load(tmp_path, load_registry(_pair_reg("B", "Detail")), name="pair_b")
    equiv = generate_and_load(tmp_path, load_registry(raw), name="pair_equiv")

    with Graph() as graph:
        a.Pair.external("input")
        with pytest.raises(ValueError, match="conflicting generated bindings.*Pair"):
            b.MakePair()
        graph.add_output("pair", a.MakePair())
        graph.add_output("detail", a.Detail.external("detail"))
        graph.add_output("first", equiv.MakePair().first)

    reg = index_registry(load_registry(raw))
    for target in (graph, load_graph_json(graph.to_json())):
        prepare_graph(target, reg, require_contracts=True)


# ---------------------------------------------------------------------------
# Strict tagged wire format & extra="forbid" graph wire mutations
# ---------------------------------------------------------------------------


def test_strict_tagged_graph_wire_format_with_and_without_contracts(tmp_path: Path) -> None:
    raw = _cfg_registry()
    prep_reg = load_prep_registry(raw)
    mod = generate_and_load(tmp_path, load_registry(raw), name="strict_wire_filter")
    cfg_struct = StructuralStruct((("value", StructuralScalar("i64", 3)),))
    filter_vt = ValueType("FilterVal", (("cfg", cfg_struct),))

    with Graph() as g_no:
        g_no.declare_scalar_external("x", "F64")
        g_no.declare_scalar_external("fv", filter_vt)
        nid = g_no.add_node(
            NodeCall("Filter", inputs=(("x", ExternalRef("x")),), nttp_args=(("cfg", cfg_struct),))
        )
        g_no.add_output_ref("out", OutputRef(nid, "out"), type_name="F64")
        g_no.add_output_ref(
            "fv_out", EventRef(ExternalRef("fv"), ExternalRef("fv")), type_name=filter_vt
        )

    with Graph() as g_with:
        x = mod.F64.external("x")
        fv = mod.FilterVal.external("fv", cfg=mod.Config(value=3))
        g_with.add_output("out", mod.Filter(x=x, cfg=mod.Config(value=3)))
        g_with.add_output("fv_out", fv)

    d_no, d_with = g_no.to_dict(), g_with.to_dict()
    assert "contracts" not in d_no and "contracts" in d_with
    assert d_no["externals"] == d_with["externals"]
    assert d_no["nodes"] == d_with["nodes"] and d_no["outputs"] == d_with["outputs"]

    for g_case in (g_no, g_with):
        assert prepare_graph(g_case, prep_reg).validated.resolved_nttp_args == (
            prepare_graph(load_graph_json(g_case.to_json()), prep_reg).validated.resolved_nttp_args
        )

    # Tagged scalar {"kind": "i64", "value": 3} is never turned into Config{.value = 3}.
    for base in (d_no, d_with):
        node_bad = {
            **base,
            "nodes": [{**base["nodes"][0], "nttp_args": {"cfg": {"kind": "i64", "value": 3}}}],
        }
        ext_bad = {
            **base,
            "externals": [
                base["externals"][0],
                {
                    **base["externals"][1],
                    "type": {"family": "FilterVal", "args": {"cfg": {"kind": "i64", "value": 3}}},
                },
            ],
        }
        for bad in (node_bad, ext_bad):
            with pytest.raises(GraphValidationError, match="expected NTTP struct value"):
                prepare_graph(load_graph_json(json.dumps(bad)), prep_reg)

    # Malformed bare scalars/structs/strings fail immediately at decode.
    for bad_payload in (
        {**d_no, "nodes": [{**d_no["nodes"][0], "nttp_args": {"cfg": 3}}]},
        {**d_no, "nodes": [{**d_no["nodes"][0], "nttp_args": {"cfg": {"value": 3}}}]},
        {**d_no, "externals": [{**d_no["externals"][0], "type": "F64"}, d_no["externals"][1]]},
        {
            **d_no,
            "externals": [
                d_no["externals"][0],
                {
                    **d_no["externals"][1],
                    "type": {"family": "FilterVal", "args": {"cfg": {"value": 3}}},
                },
            ],
        },
    ):
        with pytest.raises(GraphLoadError):
            load_graph_json(json.dumps(bad_payload))


@dataclass(frozen=True)
class _WireFixture:
    payload: JsonObject
    registry: NodeRegistry


@pytest.fixture(scope="module")
def strict_wire_fixture(tmp_path_factory: pytest.TempPathFactory) -> _WireFixture:
    raw = _registry(
        types=[
            _struct_type("Pair", [{"name": "x", "type": "F64"}]),
            _opaque("Matrix", [_nttp("rows"), _nttp("cols")], cpp_header="m.hpp"),
            _opaque(
                "CfgBuf",
                [
                    _nttp(
                        "cfg",
                        "struct",
                        "app::WindowCfg",
                        cpp_header="m.hpp",
                        fields=[
                            {"name": "window", "type": "u64", "cpp_type": "std::size_t"},
                            {"name": "scale", "type": "f64", "cpp_type": "double"},
                        ],
                    )
                ],
                cpp_header="m.hpp",
            ),
        ],
        nodes=[
            _compute(
                "MatOp",
                _port("m", "read", "Matrix", type_args=[_param_ref("rows"), _param_ref("cols")]),
                _port("fixed", "read", "Matrix", type_args=[_lit("u64", 2), _lit("u64", 2)]),
                _port(
                    "out",
                    "write",
                    "CfgBuf",
                    type_args=[
                        _lit(
                            "struct",
                            {
                                "window": {"kind": "u64", "value": 3},
                                "scale": {"kind": "f64", "value": 1.5},
                            },
                        )
                    ],
                ),
                nttp_params=[
                    _nttp("rows", source="inferred"),
                    _nttp("cols", source="inferred"),
                    _nttp("k", source="explicit"),
                ],
                cpp_header="m.hpp",
            )
        ],
    )
    root = tmp_path_factory.mktemp("strict_wire_forbid")
    mod = generate_and_load(root, load_registry(raw), name="strict_forbid_mod")
    with Graph() as g:
        m = mod.Matrix.external("m", rows=3, cols=4)
        fixed = mod.Matrix.external("fixed", rows=2, cols=2)
        pair = mod.Pair.external("pair")
        g.add_trigger_group("tg_m", [m, fixed])
        g.add_output("out", mod.MatOp(m=m, fixed=fixed, k=5))
        g.add_output("px", pair.x)
        g.add_output("gathered", Tensor.from_1d([pair.x, pair.x]))
    payload = json.loads(g.to_json())
    return _WireFixture(payload=payload, registry=load_prep_registry(raw))


@pytest.mark.parametrize(
    "path",
    [
        (),
        ("externals", 0),
        ("nodes", 0),
        ("nodes", 1),
        ("nodes", 2),
        ("outputs", 0),
        ("trigger_groups", 0),
        ("contracts",),
        ("contracts", "types", "Matrix"),
        ("contracts", "nodes", "MatOp"),
        ("contracts", "nodes", "MatOp", "nttp_params", 0),
        ("contracts", "types", "CfgBuf", "nttp_params", 0, "fields", 0),
        ("contracts", "nodes", "MatOp", "methods", 0, "ports", 1, "type_args", 0),
        ("nodes", 0, "nttp_args", "k"),
    ],
)
def test_graph_wire_forbids_unknown_fields(
    strict_wire_fixture: _WireFixture, path: tuple[str | int, ...]
) -> None:
    mutated = copy.deepcopy(strict_wire_fixture.payload)
    target: Any = mutated
    for key in path:
        target = target[key]
    target["unexpected_extra_key"] = 1
    with pytest.raises(GraphLoadError):
        load_graph_dict(mutated)


def test_graph_wire_rejects_typo_or_null_contracts_and_allows_contract_free(
    strict_wire_fixture: _WireFixture,
) -> None:
    payload, prep_reg = strict_wire_fixture.payload, strict_wire_fixture.registry
    prepare_graph(load_graph_dict(payload), prep_reg)

    typo = copy.deepcopy(payload)
    typo["contract"] = typo.pop("contracts")
    with pytest.raises(GraphLoadError):
        load_graph_dict(typo)

    null_c = copy.deepcopy(payload)
    null_c["contracts"] = None
    with pytest.raises(GraphLoadError, match="contracts must not be null"):
        load_graph_dict(null_c)

    bare_ta = copy.deepcopy(payload)
    port_obj = bare_ta["contracts"]["nodes"]["MatOp"]["methods"][0]["ports"][1]
    port_obj["type_args"] = [{"value": 2}, {"value": 2}]
    with pytest.raises(GraphLoadError):
        load_graph_dict(bare_ta)

    # Positive control: deliberately contract-free graph with typed values prepares cleanly.
    free_wire = {k: v for k, v in payload.items() if k != "contracts"}
    assert prepare_graph(load_graph_dict(free_wire), prep_reg).validated.resolved_nttp_args[0] == {
        "rows": StructuralScalar("u64", 3),
        "cols": StructuralScalar("u64", 4),
        "k": StructuralScalar("u64", 5),
    }


# ---------------------------------------------------------------------------
# Output dims, mixed output shapes, and unified rewrap/output-type checks
# ---------------------------------------------------------------------------


def test_output_dimensions_must_be_positive(output_bundle: _Bundle) -> None:
    mod, registry = output_bundle.mod, output_bundle.registry
    with Graph() as g:
        matrix = mod.Vec.external_tensor("matrix", (2, 3), n=0)
        with pytest.raises(ValueError, match="flat.*invalid dimension 0"):
            mod.Flatten(matrix)
        x = mod.F64.external("x")
        with pytest.raises(ValueError, match="block.*invalid dimension 0"):
            mod.Expand(x=x, n=0)
        expanded = mod.Expand(x=x, n=6)
        assert expanded.shape == (6,)
        g.add_output("expanded", expanded)

    assert isinstance(expanded.ref, OutputRef)
    for source in (g, load_graph_json(g.to_json())):
        validated = prepare_graph(source, registry, require_contracts=True).validated
        assert validated.node_output_types[expanded.ref.node_id, "block"] == ValueTypeInfo(
            "F64", (6,)
        )

    wire = json.loads(g.to_json())
    wire["nodes"][expanded.ref.node_id]["nttp_args"]["n"]["value"] = 0
    with pytest.raises(GraphValidationError, match="block.*invalid dimension 0"):
        prepare_graph(load_graph_json(json.dumps(wire)), registry)


@pytest.mark.parametrize("tensor_first", [False, True], ids=["scalar-first", "tensor-first"])
def test_mixed_output_shapes(output_bundle: _Bundle, tensor_first: bool) -> None:
    mod, registry = output_bundle.mod, output_bundle.registry
    vec6 = ValueType("Vec", (("n", StructuralScalar("u64", 6)),))
    with Graph() as g:
        matrix = mod.Vec.external_tensor("matrix", (2, 3), n=6)
        result = mod.Flatten(matrix)
        if tensor_first:
            flat, grid, scalar = result.flat, result.grid, result.out
        else:
            scalar, grid, flat = result.out, result.grid, result.flat
        assert flat.shape == (6,) and flat.element_value_type == vec6
        assert grid.shape == (
            3,
            2,
        ) and grid.element_value_type == scalar.value_type == ValueType.plain("F64")
        g.add_output("flat", flat)
        g.add_output("grid", grid)
        g.add_output("scalar", scalar)

    for source in (g, load_graph_json(g.to_json())):
        outputs = prepare_graph(
            source, registry, require_contracts=True
        ).validated.node_output_types
        assert outputs[result.node_id, "flat"] == ValueTypeInfo(vec6, (6,))
        assert outputs[result.node_id, "grid"] == ValueTypeInfo("F64", (3, 2))
        assert outputs[result.node_id, "out"] == ValueTypeInfo("F64", None)


def test_rewrap_recovers_concrete_types_and_rejects_mismatches_without_mutation(
    output_bundle: _Bundle,
) -> None:
    """Rewrapping scalars, events, multi-outputs, and tensors recovers concrete ValueType,
    reports foreign-graph errors first, and never mutates tags or recorded types on mismatch."""
    mod, registry = output_bundle.mod, output_bundle.registry
    f64 = ValueType.plain("F64")
    vec3 = ValueType("Vec", (("n", StructuralScalar("u64", 3)),))
    vec5 = ValueType("Vec", (("n", StructuralScalar("u64", 5)),))

    # 1. Foreign rewrap checks ambient graph before port/family validation and never adds tags.
    with Graph() as foreign:
        pair = mod.Pair(mod.F64.external("x"))
        f_scalar, f_tensor = pair.out, pair.block
    missing = OutputRef(pair.node_id, "missing")
    with foreign.namespace("invalid"):
        for wrap, pat in (
            (lambda: mod.F64(missing, foreign), "unknown output port 'missing'"),
            (
                lambda: Tensor(mod.F64, foreign, spec=TensorSpec(missing, f_tensor.shape)),
                "unknown output port 'missing'",
            ),
            (lambda: mod.F32(f_scalar.ref, foreign), "does not match scalar family 'F32'"),
            (
                lambda: Tensor(mod.F32, foreign, spec=f_tensor.spec),
                "does not match scalar family 'F32'",
            ),
        ):
            with Graph(), pytest.raises(ValueError, match="ambient"):
                wrap()
            with pytest.raises(TypeError, match=pat):
                wrap()
    assert not foreign.node_state(pair.node_id).tag_set.all_tags()
    assert mod.F64(f_scalar.ref, foreign).value_type == f64
    assert Tensor(mod.F64, foreign, spec=f_tensor.spec).element_value_type == f64

    # 2. Output types are known immediately before port access; rewraps recover Vec<n>.
    with Graph() as g:
        x = mod.F64.external("x")
        clock = mod.F32.external("clock")
        sink = mod.Sink(x)
        with pytest.raises(TypeError, match="unknown output port 'out'"):
            g.known_value_type(OutputRef(sink.node_id, "out"))

        # External Vec<3> rewrap + conflict rejection.
        v_ext = mod.Vec.external("v", n=3)
        assert mod.Vec(v_ext.ref, g).value_type == vec3
        assert (
            mod.RollingVector(x=mod.Vec(v_ext.ref, g), window=4).ref
            == mod.RollingVector(x=v_ext, window=4).ref
        )
        with pytest.raises(TypeError, match="does not match backing graph type"):
            mod.Vec(v_ext.ref, g, value_type=vec5)
        with pytest.raises(TypeError, match="does not match scalar family 'F64'"):
            mod.F64(v_ext.ref, g)

        # Single-output scalar Vec<3>: direct & output_scalar rewrap; conflicting Vec<5> fails.
        v_out = mod.FillVec(x=x, n=3)
        assert isinstance(v_out.ref, OutputRef)
        with pytest.raises(TypeError, match="does not match backing graph type"):
            output_scalar(g, v_out.ref.node_id, v_out.ref.port, mod.Vec, value_type=vec5)
        with pytest.raises(TypeError, match="does not match scalar family 'F64'"):
            output_scalar(g, v_out.ref.node_id, v_out.ref.port, mod.F64)
        v_rewrap = output_scalar(g, v_out.ref.node_id, v_out.ref.port, mod.Vec)
        assert v_rewrap.value_type == vec3 and mod.Vec(v_out.ref, g).value_type == vec3
        assert (
            mod.RollingVector(x=v_rewrap, window=4).ref == mod.RollingVector(x=v_out, window=4).ref
        )

        # Event Vec<3> + multi-output SplitVec<8>.
        ev_out = mod.EmitVec(x=x, n=3)
        assert isinstance(ev_out.ref, EventRef) and isinstance(ev_out.ref.data, OutputRef)
        with pytest.raises(TypeError, match="does not match backing graph type"):
            event_scalar(g, ev_out.ref.data.node_id, ev_out.ref.data.port, mod.Vec, value_type=vec5)
        ev_rewrap = event_scalar(g, ev_out.ref.data.node_id, ev_out.ref.data.port, mod.Vec)
        assert ev_rewrap.value_type == vec3
        assert mod.OnVecEvent(ev=ev_rewrap).ref == mod.OnVecEvent(ev=ev_out).ref

        sp = mod.SplitVec(x=x, n=8)
        vec8 = ValueType("Vec", (("n", StructuralScalar("u64", 8)),))
        sp_val = output_scalar(g, sp.node_id, "val", mod.Vec)
        sp_ev = event_scalar(g, sp.node_id, "ev", mod.Vec)
        assert sp_val.value_type == sp_ev.value_type == vec8
        assert mod.OnVecEvent(ev=sp_ev).ref == mod.OnVecEvent(ev=sp.ev).ref

        # Tensor NodeCall output: Tensor & output_tensor recover Vec<3>, reject F64 & Vec<5>.
        vt_in = mod.Vec.external_tensor("vt", (2,), n=3)
        vt_out = mod.PassVecTensor(x=vt_in)
        assert isinstance(vt_out.ref, OutputRef)
        with pytest.raises(TypeError, match="does not match scalar family 'F64'"):
            Tensor(mod.F64, g, spec=vt_out.spec)
        with pytest.raises(TypeError, match="does not match backing graph type"):
            output_tensor(
                g, vt_out.ref.node_id, vt_out.ref.port, mod.Vec, (2,), element_value_type=vec5
            )
        with pytest.raises(TypeError, match="does not match backing graph type"):
            Tensor(mod.Vec, g, spec=vt_out.spec, element_value_type=vec5)
        vt_rewrap = output_tensor(g, vt_out.ref.node_id, vt_out.ref.port, mod.Vec, (2,))
        assert vt_rewrap.element_value_type == vec3
        assert Tensor(mod.Vec, g, spec=vt_out.spec).element_value_type == vec3
        assert g.output_type(vt_out.ref.node_id, vt_out.ref.port) == vec3

        # Linked EventRef preserves underlying data type and rejects wrong family.
        scaled = mod.Scale(x=x, n=3)
        assert isinstance(scaled.ref, OutputRef)
        linked = EventRef(trigger=ExternalRef("clock"), data=scaled.ref)
        assert mod.F64(linked, g).value_type == f64
        with pytest.raises(TypeError, match="F32"):
            mod.F32(linked, g)

        g.add_output("scaled", scaled.trigger_like(clock))
        g.add_output("r", mod.RollingVector(x=v_rewrap, window=4))
        g.add_output("ev", mod.OnVecEvent(ev=ev_rewrap))
        g.add_output("sp_ev", mod.OnVecEvent(ev=sp_ev))
        g.add_output("vt", vt_rewrap)

    live = prepare_graph(g, registry, require_contracts=True)
    wire = prepare_graph(load_graph_json(g.to_json()), registry, require_contracts=True)
    assert live.validated.node_output_types == wire.validated.node_output_types
    assert live.validated.resolved_nttp_args == wire.validated.resolved_nttp_args


# ---------------------------------------------------------------------------
# Ordinary tensor/view trigger normalization vs event ports
# ---------------------------------------------------------------------------


def test_ordinary_views_normalize_triggers_while_preserving_event_ports(tmp_path: Path) -> None:
    raw = _registry(
        nodes=[
            _compute("Add", _port("a"), _port("b"), _port("out", "write"), cpp_header="ops.hpp"),
            _compute(
                "Reduce",
                _port("t", "read", kind="tensor", ndim=1),
                _port("out", "write"),
                cpp_header="ops.hpp",
            ),
            _compute(
                "OnScalarEvent",
                _port("ev", "read", kind="event_payload"),
                _port("out", "write"),
                cpp_header="ops.hpp",
                method_kind="event",
                method_name="on_ev",
            ),
        ]
    )
    mod = generate_and_load(tmp_path, load_registry(raw), name="view_trigger_norm")
    prep_reg = load_prep_registry(raw)

    with Graph():
        t = mod.F64.external_tensor("t", (4,))
        x = mod.F64.external("x")
        clock = mod.F64.external("clock")

        assert mod.Reduce(t=t).ref == mod.Reduce(t=t.trigger_like(clock)).ref
        assert (
            mod.Add(a=t[0], b=x).ref
            == mod.Add(a=t[0].trigger_like(clock), b=x).ref
            == mod.Add(a=t.trigger_like(clock)[0], b=x).ref
        )
        assert (
            mod.Reduce(t=t[:]).ref
            == mod.Reduce(t=t[:].trigger_like(clock)).ref
            == mod.Reduce(t=t.trigger_like(clock)[:]).ref
        )
        assert mod.Reduce(t=t.reshape(4)).ref == mod.Reduce(t=t.trigger_like(clock).reshape(4)).ref
        assert (
            mod.Reduce(t=t.reshape(2, 2).T.reshape(4)).ref
            == mod.Reduce(
                t=t.trigger_like(clock).reshape(2, 2).trigger_like(clock).T.reshape(4)
            ).ref
        )
        assert mod.OnScalarEvent(ev=x).ref != mod.OnScalarEvent(ev=x.trigger_like(clock)).ref

    # Prepared graphs for plain, outer-triggered, and inner-triggered reads have no clock dep.
    def _build_add(
        tv: Tensor[Scalar[Value], tuple[int], External],
        xv: Scalar[External],
        cv: Scalar[External],
        variant: int,
    ) -> Any:
        elem = (
            tv[0]
            if variant == 0
            else (tv[0].trigger_like(cv) if variant == 1 else tv.trigger_like(cv)[0])
        )
        return mod.Add(a=elem, b=xv)

    def _build_reduce(
        tv: Tensor[Scalar[Value], tuple[int], External],
        _xv: Scalar[External],
        cv: Scalar[External],
        variant: int,
    ) -> Any:
        sliced = (
            tv[:]
            if variant == 0
            else (tv[:].trigger_like(cv) if variant == 1 else tv.trigger_like(cv)[:])
        )
        return mod.Reduce(t=sliced)

    for make_out in (_build_add, _build_reduce):
        preps = []
        for variant in (0, 1, 2):
            with Graph() as g_v:
                tv = mod.F64.external_tensor("t", (4,))
                xv = mod.F64.external("x")
                cv = mod.F64.external("clock")
                g_v.add_output("out", make_out(tv, xv, cv, variant))
            p = prepare_graph(g_v, prep_reg)
            assert ExternalRef("clock") not in p.external_events
            preps.append(p)
        assert preps[0].call_deps == preps[1].call_deps == preps[2].call_deps
        assert preps[0].access_table == preps[1].access_table == preps[2].access_table

    with Graph() as g_ev:
        t_e, clk_e = mod.F64.external_tensor("t", (4,)), mod.F64.external("clock")
        g_ev.add_output("out", mod.OnScalarEvent(ev=t_e[0].trigger_like(clk_e)))
    assert ExternalRef("clock") in prepare_graph(g_ev, prep_reg).external_events

    with pytest.raises(TypeError, match="TensorSpec.ref requires an Endpoint"):
        TensorSpec(cast(Endpoint, EventRef(ExternalRef("clock"), ExternalRef("t"))), (4,))
