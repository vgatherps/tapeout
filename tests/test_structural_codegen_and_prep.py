"""Tests for generic structural constants across IR dedup, Python codegen, and prep."""

from __future__ import annotations

import importlib.util
import math
import struct
import sys
from pathlib import Path
from typing import Any

import pytest

from tapeout import Graph
from tapeout.codegen import (
    generate_bundle,
    generate_nodes_code,
    generate_params_code,
    load_registry,
)
from tapeout.codegen.generate import generate_split_init_code
from tapeout.ir.nodes import NodeCall
from tapeout.ir.refs import ExternalRef
from tapeout.prep import (
    GraphLoadError,
    GraphValidationError,
    NodeRegistry,
    build_access_table_and_call_graph,
    index_registry,
    load_graph_json,
    snapshot_from_graph,
    validate_graph,
)
from tapeout.registry import (
    StructuralScalar,
    StructuralStruct,
    ValueType,
    normalize_f32,
)


def _structural_registry_dict() -> dict[str, Any]:
    return {
        "schema_version": 2,
        "types": [
            {"name": "F64", "cpp_type": "double", "kind": "builtin"},
            {"name": "F32", "cpp_type": "float", "kind": "builtin"},
        ],
        "nodes": [
            {
                "name": "ConstantF64",
                "cpp_type": "tapeout::ConstantF64",
                "cpp_header": "tapeout/constant.hpp",
                "has_state": False,
                "nttp_params": [
                    {"name": "value", "cpp_type": "double", "type": "f64"},
                ],
                "methods": [
                    {
                        "kind": "init",
                        "name": "init",
                        "is_static": True,
                        "ports": [
                            {
                                "name": "out",
                                "access": "write",
                                "kind": "scalar",
                                "type": "F64",
                                "immutable": True,
                            },
                        ],
                    }
                ],
            },
            {
                "name": "ConstantF32",
                "cpp_type": "tapeout::ConstantF32",
                "cpp_header": "tapeout/constant.hpp",
                "has_state": False,
                "nttp_params": [
                    {"name": "value", "cpp_type": "float", "type": "f32"},
                ],
                "methods": [
                    {
                        "kind": "init",
                        "name": "init",
                        "is_static": True,
                        "ports": [
                            {
                                "name": "out",
                                "access": "write",
                                "kind": "scalar",
                                "type": "F32",
                                "immutable": True,
                            },
                        ],
                    }
                ],
            },
            {
                "name": "ScaleConst",
                "cpp_type": "app::ScaleConst",
                "cpp_header": "app/scale.hpp",
                "has_state": False,
                "nttp_params": [
                    {"name": "factor", "cpp_type": "double", "type": "f64"},
                ],
                "methods": [
                    {
                        "kind": "compute",
                        "name": "compute",
                        "is_static": True,
                        "ports": [
                            {"name": "x", "access": "read", "kind": "scalar", "type": "F64"},
                            {"name": "out", "access": "write", "kind": "scalar", "type": "F64"},
                        ],
                    }
                ],
            },
            {
                "name": "AffineStructConst",
                "cpp_type": "app::AffineStructConst",
                "cpp_header": "app/affine.hpp",
                "has_state": False,
                "nttp_params": [
                    {
                        "name": "cfg",
                        "cpp_type": "app::AffineCfg",
                        "cpp_header": "app/affine.hpp",
                        "type": "struct",
                        "fields": [
                            {"name": "scale", "type": "f32", "cpp_type": "float"},
                            {"name": "offset", "type": "f64", "cpp_type": "double"},
                            {"name": "count", "type": "i64", "cpp_type": "std::int64_t"},
                            {"name": "enabled", "type": "bool", "cpp_type": "bool"},
                        ],
                    }
                ],
                "methods": [
                    {
                        "kind": "compute",
                        "name": "compute",
                        "is_static": True,
                        "ports": [
                            {"name": "x", "access": "read", "kind": "scalar", "type": "F64"},
                            {"name": "out", "access": "write", "kind": "scalar", "type": "F64"},
                        ],
                    }
                ],
            },
            {
                "name": "AffineRuntimeStruct",
                "cpp_type": "app::AffineRuntimeStruct",
                "cpp_header": "app/affine.hpp",
                "has_state": True,
                "params": {
                    "cpp_type": "app::AffineCfg",
                    "cpp_header": "app/affine.hpp",
                    "type": "struct",
                    "fields": [
                        {"name": "scale", "type": "f32", "cpp_type": "float"},
                        {"name": "offset", "type": "f64", "cpp_type": "double"},
                        {"name": "count", "type": "i64", "cpp_type": "std::int64_t"},
                        {"name": "enabled", "type": "bool", "cpp_type": "bool"},
                    ],
                },
                "methods": [
                    {
                        "kind": "init",
                        "name": "init",
                        "is_static": True,
                        "ports": [
                            {"name": "cfg", "access": "read", "kind": "param", "type": "struct"},
                        ],
                    },
                    {
                        "kind": "compute",
                        "name": "compute",
                        "is_static": False,
                        "ports": [
                            {"name": "x", "access": "read", "kind": "scalar", "type": "F64"},
                            {"name": "out", "access": "write", "kind": "scalar", "type": "F64"},
                        ],
                    },
                ],
            },
            {
                "name": "ScaleAndBias",
                "cpp_type": "app::ScaleAndBias",
                "cpp_header": "app/scale_bias.hpp",
                "has_state": True,
                "params": {"cpp_type": "double", "type": "f64"},
                "nttp_params": [
                    {"name": "scale", "cpp_type": "double", "type": "f64"},
                ],
                "methods": [
                    {
                        "kind": "init",
                        "name": "init",
                        "is_static": True,
                        "ports": [
                            {"name": "bias", "access": "read", "kind": "param", "type": "f64"},
                        ],
                    },
                    {
                        "kind": "compute",
                        "name": "compute",
                        "is_static": False,
                        "ports": [
                            {"name": "x", "access": "read", "kind": "scalar", "type": "F64"},
                            {"name": "out", "access": "write", "kind": "scalar", "type": "F64"},
                        ],
                    },
                ],
            },
            {
                "name": "RuntimeF32",
                "cpp_type": "tapeout::RuntimeConstantF32",
                "cpp_header": "tapeout/constant.hpp",
                "has_state": False,
                "params": {"cpp_type": "float", "type": "f32"},
                "methods": [
                    {
                        "kind": "init",
                        "name": "init",
                        "is_static": True,
                        "ports": [
                            {"name": "value", "access": "read", "kind": "param", "type": "f32"},
                            {"name": "output", "access": "write", "kind": "scalar", "type": "F32"},
                        ],
                    }
                ],
            },
        ],
    }


def _import_code(tmp_path: Path, name: str, code: str) -> Any:
    mod_path = tmp_path / f"{name}.py"
    mod_path.write_text(code, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(name, mod_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop(name, None)
    return mod


def test_normalize_f32_rejects_lossy_integers_and_preserves_signed_zero() -> None:
    exact_val = (1 << 24) + 2
    assert normalize_f32(exact_val, context="x") == float(exact_val)
    assert normalize_f32(-exact_val, context="x") == float(-exact_val)

    lossy = (1 << 24) + 1
    with pytest.raises(ValueError, match=f"{lossy}.*f32"):
        normalize_f32(lossy, context="x")

    f32_max_int = ((1 << 24) - 1) << 104
    assert normalize_f32(f32_max_int, context="x") == float(f32_max_int)
    over = f32_max_int + (1 << 102)
    with pytest.raises(ValueError, match=f"{over}.*overflows.*f32"):
        normalize_f32(over, context="x")

    # Negative zero sign bit is preserved.
    neg_zero = normalize_f32(-0.0, context="x")
    assert struct.pack(">f", neg_zero) == b"\x80\x00\x00\x00"


def test_graph_dedup_distinguishes_signed_zero_and_types(tmp_path: Path) -> None:
    mod = _import_code(tmp_path, "_mod_dedup", generate_bundle(_structural_registry_dict()))
    with Graph() as g:
        x = mod.F64.external("x")

        # Identical structural constants deduplicate.
        c1 = mod.ConstantF64(1.5)
        c2 = mod.ConstantF64(1.5)
        assert c1.ref == c2.ref

        # +0.0 and -0.0 stay distinct.
        p0 = mod.ConstantF64(0.0)
        n0 = mod.ConstantF64(-0.0)
        assert p0.ref != n0.ref

        # Exact F32 integer deduplicates with its equal float, while float precision normalizes.
        exact_f32 = (1 << 24) + 2
        f1 = mod.ConstantF32(exact_f32)
        f2 = mod.ConstantF32(float(exact_f32))
        assert f1.ref == f2.ref
        assert mod.ConstantF32(1.0 + 2.0**-25).ref == mod.ConstantF32(1.0).ref

        # Failed factory call leaves graph unchanged.
        before = g.node_count
        with pytest.raises(ValueError, match=f"{(1 << 24) + 1}.*f32"):
            mod.ConstantF32((1 << 24) + 1)
        assert g.node_count == before

        # Struct structural constants distinguish +0.0 vs -0.0 inside fields.
        cfg_pos = mod.AffineCfg(scale=1.0, offset=0.0, count=2, enabled=True)
        cfg_neg = mod.AffineCfg(scale=1.0, offset=-0.0, count=2, enabled=True)
        s1 = mod.AffineStructConst(x=x, cfg=cfg_pos)
        s2 = mod.AffineStructConst(x=x, cfg=cfg_pos)
        s3 = mod.AffineStructConst(x=x, cfg=cfg_neg)
        assert s1.ref == s2.ref
        assert s1.ref != s3.ref

        # Combined Const + runtime Param stays independent (not deduplicated).
        sb1 = mod.ScaleAndBias(x=x, scale=2.0, bias=1.0)
        sb2 = mod.ScaleAndBias(x=x, scale=2.0, bias=1.0)
        assert sb1.ref != sb2.ref

    # Direct NodeCall dedup distinguishes bool/int/uint/float and signed zero via StructuralScalar.
    g2 = Graph()
    id_bool = g2.add_node(
        NodeCall(definition="Any", nttp_args=(("v", StructuralScalar("bool", False)),))
    )
    id_int = g2.add_node(
        NodeCall(definition="Any", nttp_args=(("v", StructuralScalar("i64", 0)),))
    )
    id_uint = g2.add_node(
        NodeCall(definition="Any", nttp_args=(("v", StructuralScalar("u64", 0)),))
    )
    id_flt = g2.add_node(
        NodeCall(definition="Any", nttp_args=(("v", StructuralScalar("f64", 0.0)),))
    )
    id_nflt = g2.add_node(
        NodeCall(definition="Any", nttp_args=(("v", StructuralScalar("f64", -0.0)),))
    )
    assert len({id_bool, id_int, id_uint, id_flt, id_nflt}) == 5


def test_codegen_structural_validation_and_split_generation(tmp_path: Path) -> None:
    spec = load_registry(_structural_registry_dict())
    mod = _import_code(tmp_path, "_mod_struct_cg", generate_bundle(spec))

    # Split mode also emits shared struct and structural node factories cleanly.
    params_code = generate_params_code(spec)
    nodes_code = generate_nodes_code(spec, types_module=".types", params_module=".params")
    init_code = generate_split_init_code(spec)
    assert "class AffineCfg(" in params_code
    assert "validate_nttp_param" in nodes_code
    assert "AffineCfg" in init_code

    with Graph() as g:
        x = mod.F64.external("x")
        with pytest.raises(TypeError, match="expected finite float"):
            mod.ConstantF64(True)
        with pytest.raises(ValueError, match="finite float"):
            mod.ConstantF64(math.nan)
        with pytest.raises(ValueError, match="finite float"):
            mod.ConstantF64(math.inf)
        with pytest.raises(ValueError, match="overflows.*f32"):
            mod.ConstantF32(1e40)
        with pytest.raises(TypeError, match="expected AffineCfg"):
            mod.AffineStructConst(x=x, cfg={"scale": 1.0})

        # Struct f32 field is normalized directly to binary32.
        cfg = mod.AffineCfg(scale=1.1, offset=-0.0, count=-5, enabled=False)
        out = mod.AffineStructConst(x=x, cfg=cfg)
        node = g.nodes[out.ref.node_id]
        assert isinstance(node, NodeCall)
        stored_cfg = dict(node.nttp_args)["cfg"]
        assert isinstance(stored_cfg, StructuralStruct)
        f32_expected = struct.unpack(">f", struct.pack(">f", 1.1))[0]
        assert dict(stored_cfg.fields)["scale"].value == f32_expected


def test_prep_validation_wire_roundtrip_and_call_graph(tmp_path: Path) -> None:
    reg_dict = _structural_registry_dict()
    spec = load_registry(reg_dict)
    prep_reg = index_registry(spec)
    mod = _import_code(tmp_path, "_mod_prep", generate_bundle(spec))

    with Graph() as g:
        x = mod.F64.external("x")
        c = mod.ConstantF64(2.5)
        scaled = mod.ScaleConst(x=c, factor=3.0)
        affine = mod.AffineStructConst(
            x=scaled,
            cfg=mod.AffineCfg(scale=0.5, offset=1.25, count=7, enabled=True),
        )
        sb = mod.ScaleAndBias(x=x, scale=4.0, bias=0.25)
        g.add_output("a", affine)
        g.add_output("b", sb)

    # Live snapshot validates and builds a clean call graph.
    live_snap = snapshot_from_graph(g)
    validated = validate_graph(live_snap, prep_reg)
    prepared = build_access_table_and_call_graph(validated)
    assert len(prepared.access_table.calls) > 0

    # JSON wire round-trip hydrates structural structs via StructuralStruct.
    wire_snap = load_graph_json(g.to_json())
    wire_validated = validate_graph(wire_snap, prep_reg)
    struct_nodes = [
        n
        for n in wire_validated.snapshot.nodes.values()
        if isinstance(n, NodeCall) and n.definition == "AffineStructConst"
    ]
    assert len(struct_nodes) == 1
    assert isinstance(dict(struct_nodes[0].nttp_args)["cfg"], StructuralStruct)

    # Validation rejects missing, extra, or mistyped NTTP arguments.
    g_bad = Graph()
    g_bad.add_node(NodeCall(definition="ConstantF64"))
    with pytest.raises(GraphValidationError, match="missing required NTTP argument"):
        validate_graph(snapshot_from_graph(g_bad), prep_reg)

    g_extra = Graph()
    g_extra.add_node(
        NodeCall(
            definition="ConstantF64",
            nttp_args=(
                ("value", StructuralScalar("f64", 1.0)),
                ("extra", StructuralScalar("i64", 2)),
            ),
        )
    )
    with pytest.raises(GraphValidationError, match="unexpected NTTP argument"):
        validate_graph(snapshot_from_graph(g_extra), prep_reg)

    g_type = Graph()
    g_type.add_node(
        NodeCall(definition="ConstantF64", nttp_args=(("value", StructuralScalar("bool", True)),))
    )
    with pytest.raises(GraphValidationError, match=r"expected f64, got StructuralScalar\('bool'\)"):
        validate_graph(snapshot_from_graph(g_type), prep_reg)

    # Non-finite float nested inside a structural struct is rejected at factory/value construction,
    # and raw AffineCfg is rejected immediately at NodeCall construction.
    bad_cfg = mod.AffineCfg(scale=1.0, offset=math.nan, count=1, enabled=True)
    with pytest.raises(TypeError, match="must be a StructuralValue"):
        NodeCall(
            definition="AffineStructConst",
            inputs=(("x", ExternalRef("x")),),
            nttp_args=(("cfg", bad_cfg),),
        )
    with Graph():
        x_bad = mod.F64.external("x")
        with pytest.raises(ValueError, match="finite float"):
            mod.AffineStructConst(x=x_bad, cfg=bad_cfg)


@pytest.mark.parametrize("sign", [1, -1])
def test_lossy_integers_rejected_across_runtime_structural_struct_and_wire(
    tmp_path: Path, sign: int
) -> None:
    import json

    from pydantic import ValidationError

    reg_dict = _structural_registry_dict()
    spec = load_registry(reg_dict)
    mod = _import_code(tmp_path, f"_mod_lossy_int_{sign + 1}", generate_bundle(spec))

    lower = 2**54
    midpoint = lower + 2**30
    f32_max_int = ((1 << 24) - 1) << 104
    lossy_f32_values = (
        sign * (2**24 + 1),
        sign * (midpoint - 1),
        sign * midpoint,
        sign * (midpoint + 1),
        sign * (f32_max_int + 2**102),
    )
    lossy_f64_values = (
        sign * (2**53 + 1),
        sign * (midpoint - 1),
        sign * (midpoint + 1),
    )
    exact_f32 = sign * (2**24 + 2)
    exact_f64 = sign * (2**53 + 2)

    with Graph() as g:
        x = mod.F64.external("x")

        # Valid exact integers succeed for structural, runtime, and struct fields.
        c32 = mod.ConstantF32(exact_f32)
        r32 = mod.RuntimeF32(exact_f32)
        c64 = mod.ConstantF64(exact_f64)
        sb = mod.ScaleAndBias(x=x, scale=exact_f64, bias=exact_f64)
        cfg_ok = mod.AffineCfg(scale=exact_f32, offset=exact_f64, count=1, enabled=True)
        a_ok = mod.AffineStructConst(x=x, cfg=cfg_ok)
        assert cfg_ok.scale == float(exact_f32)
        assert cfg_ok.offset == float(exact_f64)
        assert r32.ref != c32.ref
        assert c64.ref != sb.ref
        g.add_output("a_ok", a_ok)

        count_before = g.node_count

        # Lossy F32 integers fail across structural scalar, runtime scalar, struct, and wire.
        for bad in lossy_f32_values:
            pat = f"{bad}.*f32"
            with pytest.raises(ValueError, match=pat):
                mod.ConstantF32(bad)
            with pytest.raises(ValueError, match=pat):
                mod.RuntimeF32(bad)
            with pytest.raises(ValidationError, match=pat):
                mod.AffineCfg(scale=bad, offset=0.0, count=1, enabled=True)
            assert g.node_count == count_before

            # Wire JSON scalar structural constant & wire JSON struct field fail at decode.
            wire_scalar = {
                "schema_version": 2,
                "externals": [],
                "nodes": [
                    {
                        "kind": "NodeCall",
                        "definition": "ConstantF32",
                        "nttp_args": {"value": {"kind": "f32", "value": bad}},
                    }
                ],
                "outputs": [],
            }
            with pytest.raises(GraphLoadError, match=pat):
                load_graph_json(json.dumps(wire_scalar))

            wire_struct = json.loads(g.to_json())
            wire_struct["nodes"][a_ok.ref.node_id]["nttp_args"]["cfg"]["value"]["scale"] = {
                "kind": "f32",
                "value": bad,
            }
            with pytest.raises(GraphLoadError, match=pat):
                load_graph_json(json.dumps(wire_struct))

        # Lossy F64 integers fail across structural scalar, runtime scalar, struct, and wire.
        for bad in lossy_f64_values:
            pat = f"{bad}.*f64"
            with pytest.raises(ValueError, match=pat):
                mod.ConstantF64(bad)
            with pytest.raises(ValueError, match=pat):
                mod.ScaleAndBias(x=x, scale=1.0, bias=bad)
            with pytest.raises(ValueError, match=pat):
                mod.ScaleAndBias(x=x, scale=bad, bias=1.0)
            with pytest.raises(ValidationError, match=pat):
                mod.AffineCfg(scale=1.0, offset=bad, count=1, enabled=True)
            assert g.node_count == count_before

            wire_struct = json.loads(g.to_json())
            wire_struct["nodes"][a_ok.ref.node_id]["nttp_args"]["cfg"]["value"]["offset"] = {
                "kind": "f64",
                "value": bad,
            }
            with pytest.raises(GraphLoadError, match=pat):
                load_graph_json(json.dumps(wire_struct))


def test_numpy_float_signed_zero_dedup_and_decoded_struct_reserialization(
    tmp_path: Path,
) -> None:
    import numpy as np

    reg_dict = _structural_registry_dict()
    spec = load_registry(reg_dict)
    prep_reg = index_registry(spec)
    mod = _import_code(tmp_path, "_mod_np_reserial", generate_bundle(spec))

    # Direct IR NodeCalls with coerced np.float32(-0.0/0.0) stay distinct.
    from tapeout.registry import coerce_structural_scalar

    g_np = Graph()
    id_neg = g_np.add_node(
        NodeCall(
            "ConstantF32",
            nttp_args=(
                ("value", coerce_structural_scalar(np.float32(-0.0), "f32", context="neg")),
            ),
        )
    )
    id_pos = g_np.add_node(
        NodeCall(
            "ConstantF32",
            nttp_args=(
                ("value", coerce_structural_scalar(np.float32(0.0), "f32", context="pos")),
            ),
        )
    )
    assert id_neg != id_pos
    snap_np = snapshot_from_graph(g_np)
    validate_graph(snap_np, prep_reg)
    n_neg, n_pos = snap_np.nodes[id_neg], snap_np.nodes[id_pos]
    assert isinstance(n_neg, NodeCall) and isinstance(n_pos, NodeCall)
    s_neg = dict(n_neg.nttp_args)["value"]
    s_pos = dict(n_pos.nttp_args)["value"]
    assert isinstance(s_neg, StructuralScalar) and isinstance(s_pos, StructuralScalar)
    assert isinstance(s_neg.value, float) and isinstance(s_pos.value, float)
    assert math.copysign(1.0, s_neg.value) == -1.0
    assert math.copysign(1.0, s_pos.value) == 1.0

    # Reusing a wire-decoded NodeCall (StructuralStruct) in a new Graph re-serializes cleanly.
    with Graph() as g1:
        x = mod.F64.external("x")
        out = mod.AffineStructConst(
            x=x,
            cfg=mod.AffineCfg(scale=2.0, offset=1.5, count=3, enabled=True),
        )
        g1.add_output("out", out)
    decoded_snap = load_graph_json(g1.to_json())
    decoded_node = decoded_snap.nodes[0]
    assert isinstance(decoded_node, NodeCall)
    assert isinstance(dict(decoded_node.nttp_args)["cfg"], StructuralStruct)

    g2 = Graph()
    g2.declare_scalar_external("x", "F64")
    nid2 = g2.add_node(decoded_node)
    assert nid2 == 0
    reloaded = load_graph_json(g2.to_json())
    reloaded_val = validate_graph(reloaded, prep_reg)
    decoded_val = validate_graph(decoded_snap, prep_reg)
    assert reloaded_val.resolved_nttp_args == decoded_val.resolved_nttp_args


def test_codegen_rejects_outputs_handle_and_to_shadowing() -> None:
    from tapeout.registry import load_registry_schema

    def _pair_registry(const_name: str) -> dict[str, Any]:
        return {
            "schema_version": 2,
            "types": [{"name": "F64", "cpp_type": "double", "kind": "builtin"}],
            "nodes": [
                {
                    "name": "Pair",
                    "cpp_type": "app::Pair",
                    "has_state": False,
                    "nttp_params": [
                        {"name": const_name, "cpp_type": "double", "type": "f64"},
                    ],
                    "methods": [
                        {
                            "kind": "init",
                            "name": "init",
                            "is_static": True,
                            "ports": [
                                {
                                    "name": "a",
                                    "access": "write",
                                    "kind": "scalar",
                                    "type": "F64",
                                    "immutable": True,
                                },
                                {
                                    "name": "b",
                                    "access": "write",
                                    "kind": "scalar",
                                    "type": "F64",
                                    "immutable": True,
                                },
                            ],
                        }
                    ],
                }
            ],
        }

    for bad_name, pattern in (
        ("PairOutputs", "collides with generated NodeOutputs handle class"),
        ("_to", "reserved '_to'"),
    ):
        raw = _pair_registry(bad_name)
        with pytest.raises(ValueError, match=pattern):
            load_registry(raw)
        schema = load_registry_schema(raw)
        with pytest.raises(ValueError, match=pattern):
            generate_bundle(schema)
        with pytest.raises(ValueError, match=pattern):
            generate_nodes_code(schema, types_module=".types")


def _family_registry_payload() -> dict[str, Any]:
    return {
        "schema_version": 2,
        "types": [
            {"name": "F64", "cpp_type": "double", "kind": "builtin"},
            {
                "name": "Vec",
                "cpp_type": "app::Vec",
                "cpp_header": "nodes/vec.hpp",
                "kind": "opaque",
                "nttp_params": [
                    {
                        "name": "n",
                        "cpp_type": "std::size_t",
                        "type": "u64",
                    }
                ],
            },
        ],
        "nodes": [
            {
                "name": "FillVec",
                "cpp_type": "app::FillVec",
                "cpp_header": "nodes/vec.hpp",
                "has_state": False,
                "nttp_params": [
                    {
                        "name": "n",
                        "cpp_type": "std::size_t",
                        "type": "u64",
                        "source": "explicit",
                    }
                ],
                "methods": [
                    {
                        "kind": "compute",
                        "name": "compute",
                        "static": True,
                        "ports": [
                            {"name": "v", "access": "read", "kind": "scalar", "type": "F64"},
                            {
                                "name": "out",
                                "access": "write",
                                "kind": "scalar",
                                "type": "Vec",
                                "type_args": [{"kind": "parameter", "value": "n"}],
                            },
                        ],
                    }
                ],
            },
            {
                "name": "RollingVector",
                "cpp_type": "app::RollingVector",
                "cpp_header": "nodes/vec.hpp",
                "has_state": True,
                "nttp_params": [
                    {
                        "name": "n",
                        "cpp_type": "std::size_t",
                        "type": "u64",
                        "source": "inferred",
                    },
                    {
                        "name": "window",
                        "cpp_type": "std::size_t",
                        "type": "u64",
                        "source": "explicit",
                    },
                ],
                "methods": [
                    {
                        "kind": "compute",
                        "name": "compute",
                        "static": False,
                        "ports": [
                            {
                                "name": "x",
                                "access": "read",
                                "kind": "scalar",
                                "type": "Vec",
                                "type_args": [{"kind": "parameter", "value": "n"}],
                            },
                            {
                                "name": "out",
                                "access": "write",
                                "kind": "scalar",
                                "type": "Vec",
                                "type_args": [{"kind": "parameter", "value": "n"}],
                            },
                        ],
                    }
                ],
            },
            {
                "name": "DotVec",
                "cpp_type": "app::DotVec",
                "cpp_header": "nodes/vec.hpp",
                "has_state": False,
                "nttp_params": [
                    {
                        "name": "n",
                        "cpp_type": "std::size_t",
                        "type": "u64",
                        "source": "inferred",
                    }
                ],
                "methods": [
                    {
                        "kind": "compute",
                        "name": "compute",
                        "static": True,
                        "ports": [
                            {
                                "name": "a",
                                "access": "read",
                                "kind": "scalar",
                                "type": "Vec",
                                "type_args": [{"kind": "parameter", "value": "n"}],
                            },
                            {
                                "name": "b",
                                "access": "read",
                                "kind": "scalar",
                                "type": "Vec",
                                "type_args": [{"kind": "parameter", "value": "n"}],
                            },
                            {"name": "out", "access": "write", "kind": "scalar", "type": "F64"},
                        ],
                    }
                ],
            },
            {
                "name": "RollingTensor",
                "cpp_type": "app::RollingTensor",
                "cpp_header": "nodes/vec.hpp",
                "has_state": True,
                "nttp_params": [
                    {
                        "name": "n",
                        "cpp_type": "std::size_t",
                        "type": "u64",
                        "source": "inferred",
                    }
                ],
                "methods": [
                    {
                        "kind": "compute",
                        "name": "compute",
                        "static": False,
                        "ports": [
                            {
                                "name": "x",
                                "access": "read",
                                "kind": "tensor",
                                "type": "F64",
                                "ndim": 1,
                                "dims": ["n"],
                            },
                            {
                                "name": "out",
                                "access": "write",
                                "kind": "tensor",
                                "type": "F64",
                                "ndim": 1,
                                "dims": ["n"],
                            },
                        ],
                    }
                ],
            },
            {
                "name": "DotTensor",
                "cpp_type": "app::DotTensor",
                "cpp_header": "nodes/vec.hpp",
                "has_state": False,
                "nttp_params": [
                    {
                        "name": "n",
                        "cpp_type": "std::size_t",
                        "type": "u64",
                        "source": "inferred",
                    }
                ],
                "methods": [
                    {
                        "kind": "compute",
                        "name": "compute",
                        "static": True,
                        "ports": [
                            {
                                "name": "a",
                                "access": "read",
                                "kind": "tensor",
                                "type": "F64",
                                "ndim": 1,
                                "dims": ["n"],
                            },
                            {
                                "name": "b",
                                "access": "read",
                                "kind": "tensor",
                                "type": "F64",
                                "ndim": 1,
                                "dims": ["n"],
                            },
                            {"name": "out", "access": "write", "kind": "scalar", "type": "F64"},
                        ],
                    }
                ],
            },
            {
                "name": "Shift",
                "cpp_type": "app::Shift",
                "cpp_header": "nodes/vec.hpp",
                "has_state": False,
                "nttp_params": [
                    {
                        "name": "offset",
                        "cpp_type": "std::uint64_t",
                        "type": "u64",
                    },
                    {
                        "name": "cfg",
                        "cpp_type": "app::ShiftCfg",
                        "type": "struct",
                        "fields": [
                            {"name": "step", "cpp_type": "std::uint64_t", "type": "u64"},
                        ],
                    },
                ],
                "methods": [
                    {
                        "kind": "compute",
                        "name": "compute",
                        "static": True,
                        "ports": [
                            {"name": "x", "access": "read", "kind": "scalar", "type": "F64"},
                            {"name": "out", "access": "write", "kind": "scalar", "type": "F64"},
                        ],
                    }
                ],
            },
        ],
    }


def test_unsigned_template_arguments_in_generated_calls_and_json(tmp_path: Path) -> None:
    import json

    from tapeout.prep import prepare_graph

    schema = load_registry(_family_registry_payload())
    mod = _import_code(tmp_path, "shift_bundle", generate_bundle(schema))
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
            # Pydantic's model_copy skips field validation. The factory must still check it.
            with pytest.raises(ValueError, match="step.*u64 range"):
                mod.Shift(x=x, offset=0, cfg=cfg.model_copy(update={"step": bad}))

    saved = g.to_json()
    validated = prepare_graph(load_graph_json(saved), index_registry(schema)).validated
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


def test_map_shares_parameter_struct_and_explicit_template(tmp_path: Path) -> None:
    m = _import_code(tmp_path, "map_params", generate_bundle(_structural_registry_dict()))
    with Graph() as g:
        x = m.F64.external_tensor("x", (3,))
        cfg = m.AffineCfg(scale=2, offset=1, count=4, enabled=True)
        y = m.AffineRuntimeStruct.map(x=x, cfg=cfg)
        z = m.AffineStructConst.map(x=y, cfg=cfg)
        with pytest.raises(TypeError, match="expected AffineCfg"):
            m.AffineRuntimeStruct.map(x=x, cfg=cfg.model_dump())
        scalar = m.AffineStructConst(x=x[0], cfg=cfg)
    runtime = g.nodes[y.ref.node_id]
    mapped = g.nodes[z.ref.node_id]
    ordinary = g.nodes[scalar.ref.node_id]
    assert isinstance(runtime, NodeCall) and runtime.params == cfg
    assert isinstance(mapped, NodeCall) and isinstance(ordinary, NodeCall)
    assert mapped.nttp_args == ordinary.nttp_args


def test_map_infers_templates_from_element_types_and_rejects_conflicts(tmp_path: Path) -> None:
    m = _import_code(tmp_path, "map_vec", generate_bundle(_family_registry_payload()))
    with Graph() as g:
        x = m.F64.external_tensor("x", (2, 4))
        v = m.FillVec.map(v=x, n=3)
        y = m.RollingVector.map(x=v, window=7)
        assert y.shape == (2, 4)
        assert y.element_value_type == ValueType("Vec", (("n", StructuralScalar("u64", 3)),))
        call = g.nodes[y.ref.node_id]
        assert isinstance(call, NodeCall)
        assert call.nttp_args == (("window", StructuralScalar("u64", 7)),)
        with pytest.raises(ValueError, match="conflicting bindings.*'n'"):
            m.DotVec.map(a=y, b=m.Vec.external("b", n=5))


def test_family_resolution_inferred_nttps_and_propagation_live_and_wire(tmp_path: Path) -> None:
    import inspect
    import json

    from tapeout.ir import serialize_graph
    from tapeout.ir.refs import OutputRef
    from tapeout.prep import load_registry as load_prep_registry
    from tapeout.prep import prepare_graph

    raw = _family_registry_payload()
    mod = _import_code(tmp_path, "family_bundle", generate_bundle(raw))
    prep_reg = load_prep_registry(raw)

    # Inferred parameter 'n' is omitted from RollingVector and RollingTensor signatures.
    assert list(inspect.signature(mod.RollingVector).parameters) == ["x", "window", "graph"]
    assert list(inspect.signature(mod.RollingTensor).parameters) == ["x", "graph"]
    assert list(inspect.signature(mod.DotVec).parameters) == ["a", "b", "graph"]

    from tapeout.registry import StructuralScalar, ValueType

    vec3 = ValueType("Vec", (("n", StructuralScalar("u64", 3)),))
    vec7 = ValueType("Vec", (("n", StructuralScalar("u64", 7)),))

    with Graph() as g:
        s = mod.F64.external("s")
        v3 = mod.FillVec(v=s, n=3)
        v7 = mod.FillVec(v=s, n=7)
        assert v3.value_type == vec3
        assert v7.value_type == vec7

        # Two previously unspecified sizes (3 and 7) propagate through RollingVector -> DotVec.
        r3 = mod.RollingVector(x=v3, window=10)
        r7 = mod.RollingVector(x=v7, window=4)
        assert r3.value_type == vec3
        assert r7.value_type == vec7
        d3 = mod.DotVec(a=v3, b=r3)
        d7 = mod.DotVec(a=v7, b=r7)

        # Conflicting input sizes rejected before emission.
        with pytest.raises(ValueError, match="conflicting bindings"):
            mod.DotVec(a=v3, b=v7)

        # Symbolic tensor dims share the same inference/propagation machinery.
        t32 = g.add_external_tensor("t32", mod.F64, (32,))
        t16 = g.add_external_tensor("t16", mod.F64, (16,))
        rt32 = mod.RollingTensor(x=t32)
        assert rt32.shape == (32,)
        dt32 = mod.DotTensor(a=t32, b=rt32)
        with pytest.raises(ValueError, match="conflicting bindings"):
            mod.DotTensor(a=t32, b=t16)

        g.add_output("d3", d3)
        g.add_output("d7", d7)
        g.add_output("dt32", dt32)
        g.add_output("r3", r3)

    # Identical resolution for live Graph and wire-roundtripped graph.json.
    live_prep = prepare_graph(g, prep_reg)
    wire_prep = prepare_graph(load_graph_json(json.dumps(serialize_graph(g))), prep_reg)
    assert live_prep.validated.resolved_nttp_args == wire_prep.validated.resolved_nttp_args
    assert live_prep.validated.node_output_types == wire_prep.validated.node_output_types

    # Verify inferred sizes are resolved in ValidatedGraph.resolved_nttp_args.
    resolved_by_def: list[tuple[str, dict[str, Any]]] = []
    for nid, args in live_prep.validated.resolved_nttp_args.items():
        ir_node = live_prep.validated.snapshot.nodes[nid]
        if isinstance(ir_node, NodeCall):
            resolved_by_def.append((ir_node.definition, dict(args)))
    def u(v: int) -> StructuralScalar:
        return StructuralScalar("u64", v)
    assert ("RollingVector", {"n": u(3), "window": u(10)}) in resolved_by_def
    assert ("RollingVector", {"n": u(7), "window": u(4)}) in resolved_by_def
    assert ("DotVec", {"n": u(3)}) in resolved_by_def
    assert ("DotVec", {"n": u(7)}) in resolved_by_def
    assert ("RollingTensor", {"n": u(32)}) in resolved_by_def
    assert ("DotTensor", {"n": u(32)}) in resolved_by_def

    # Conflicting sizes must also fail in prep when bypassing the factories.

    with Graph() as g_bad:
        g_bad.declare_scalar_external("a3", vec3)
        g_bad.declare_scalar_external("b5", ValueType("Vec", (("n", StructuralScalar("u64", 5)),)))
        dot_nid = g_bad.add_node(
            NodeCall(
                definition="DotVec",
                inputs=(("a", ExternalRef("a3")), ("b", ExternalRef("b5"))),
            )
        )
        g_bad.add_output_ref("out", OutputRef(dot_nid, "out"), type_name="F64")
    with pytest.raises(GraphValidationError, match="conflicting bindings"):
        prepare_graph(g_bad, prep_reg)
    with pytest.raises(GraphValidationError, match="conflicting bindings"):
        prepare_graph(load_graph_json(json.dumps(serialize_graph(g_bad))), prep_reg)


def test_mixed_node_docstring_distinguishes_nttp_and_runtime_param(tmp_path: Path) -> None:
    mod = _import_code(tmp_path, "mixed_doc_bundle", generate_bundle(_structural_registry_dict()))
    doc = mod.ScaleAndBias.__doc__ or ""
    assert "recompilation" in doc
    assert "`scale`" in doc
    assert "board creation" in doc
    assert "`bias`" in doc


def test_duplicate_nttp_args_and_custom_as_dict_wire_safety() -> None:
    from dataclasses import dataclass

    with pytest.raises(ValueError, match="duplicate nttp_args key 'value'"):
        NodeCall(
            definition="ConstantF64",
            nttp_args=(
                ("value", StructuralScalar("f64", 1.0)),
                ("value", StructuralScalar("f64", 2.0)),
            ),
        )

    # Arbitrary dataclass with a custom display as_dict() must not corrupt wire encoding.
    @dataclass(frozen=True)
    class DisplayStruct:
        factor: float
        shift: int

        def as_dict(self) -> dict[str, Any]:
            return {"factor": "DISPLAY_CORRUPTED", "shift": -999}

    from tapeout.ir import encode_wire_value

    encoded = encode_wire_value(DisplayStruct(factor=2.5, shift=7))
    assert encoded == {"factor": 2.5, "shift": 7}


def test_unified_signed_zero_identity_for_nodecall_mapping_and_snapshot() -> None:
    from collections.abc import Iterator, Mapping

    from tapeout.ir.refs import OutputRef
    from tapeout.prep import snapshot_from_graph

    class FrozenMap(Mapping[str, Any]):
        def __init__(self, data: dict[str, Any]) -> None:
            self._items = tuple(sorted(data.items()))
            self._data = dict(data)

        def __getitem__(self, key: str) -> Any:
            return self._data[key]

        def __iter__(self) -> Iterator[str]:
            return iter(self._data)

        def __len__(self) -> int:
            return len(self._data)

        def __hash__(self) -> int:
            return hash(self._items)

    pos_call = NodeCall(
        definition="ConstantF64", nttp_args=(("value", StructuralScalar("f64", 0.0)),)
    )
    neg_call = NodeCall(
        definition="ConstantF64", nttp_args=(("value", StructuralScalar("f64", -0.0)),)
    )
    assert pos_call != neg_call
    assert len({pos_call, neg_call}) == 2

    pos_struct = NodeCall(
        definition="Affine",
        nttp_args=(("cfg", StructuralStruct((("scale", StructuralScalar("f64", 0.0)),))),),
    )
    neg_struct = NodeCall(
        definition="Affine",
        nttp_args=(("cfg", StructuralStruct((("scale", StructuralScalar("f64", -0.0)),))),),
    )
    assert pos_struct != neg_struct

    pos_map = NodeCall(definition="Affine", params=FrozenMap({"scale": 0.0}))
    neg_map = NodeCall(definition="Affine", params=FrozenMap({"scale": -0.0}))
    assert pos_map != neg_map

    with Graph() as g_dedup:
        id_p = g_dedup.add_node(pos_struct)
        id_n = g_dedup.add_node(neg_struct)
        assert id_p != id_n

    with Graph() as g_pos:
        p = g_pos.add_node(pos_call)
        g_pos.add_output_ref("out", OutputRef(p, "output"), type_name="F64")
    with Graph() as g_neg:
        n = g_neg.add_node(neg_call)
        g_neg.add_output_ref("out", OutputRef(n, "output"), type_name="F64")
    assert snapshot_from_graph(g_pos) != snapshot_from_graph(g_neg)


def test_all_codegen_entrypoints_validate_shadowing_and_reserved_names() -> None:
    from tapeout.codegen import generate_params_code, generate_types_code
    from tapeout.codegen.generate import generate_split_init_code
    from tapeout.registry import load_registry_schema

    # NTTP named 'F64' on a single-F64-output node must fail in ALL codegen entrypoints.
    shadow_raw = {
        "schema_version": 2,
        "types": [{"name": "F64", "cpp_type": "double", "kind": "builtin"}],
        "nodes": [
            {
                "name": "BadConst",
                "cpp_type": "app::BadConst",
                "has_state": False,
                "nttp_params": [{"name": "F64", "cpp_type": "double", "type": "f64"}],
                "methods": [
                    {
                        "kind": "init",
                        "name": "init",
                        "static": True,
                        "ports": [
                            {
                                "name": "out",
                                "access": "write",
                                "kind": "scalar",
                                "type": "F64",
                                "immutable": True,
                            }
                        ],
                    }
                ],
            }
        ],
    }
    schema = load_registry_schema(shadow_raw)
    with pytest.raises(ValueError, match="collides with generated type/param symbol"):
        generate_bundle(schema)
    with pytest.raises(ValueError, match="collides with generated type/param symbol"):
        generate_nodes_code(schema, types_module=".types")

    # Reserved module/kwarg names ('graph', 'REGISTRY_HASH') cannot be claimed by structs.
    for reserved in ("graph", "REGISTRY_HASH"):
        struct_raw = {
            "schema_version": 2,
            "types": [{"name": "F64", "cpp_type": "double", "kind": "builtin"}],
            "nodes": [
                {
                    "name": "UseReserved",
                    "cpp_type": "app::UseReserved",
                    "has_state": False,
                    "nttp_params": [
                        {
                            "name": "cfg",
                            "cpp_type": f"app::{reserved}",
                            "cpp_header": "nodes/bad.hpp",
                            "type": "struct",
                            "fields": [{"name": "a", "type": "f64", "cpp_type": "double"}],
                        }
                    ],
                    "methods": [
                        {
                            "kind": "compute",
                            "name": "compute",
                            "static": True,
                            "ports": [
                                {"name": "x", "access": "read", "kind": "scalar", "type": "F64"},
                                {"name": "y", "access": "write", "kind": "scalar", "type": "F64"},
                            ],
                        }
                    ],
                }
            ],
        }
        rschema = load_registry_schema(struct_raw)
        with pytest.raises(ValueError, match="Python symbol collision"):
            generate_bundle(rschema)
        with pytest.raises(ValueError, match="Python symbol collision"):
            generate_params_code(rschema)
        with pytest.raises(ValueError, match="Python symbol collision"):
            generate_types_code(rschema)
        with pytest.raises(ValueError, match="Python symbol collision"):
            generate_split_init_code(rschema)
        with pytest.raises(ValueError, match="Python symbol collision"):
            generate_nodes_code(rschema, types_module=".types", params_module=".params")


def test_nttp_subclass_field_serializer_does_not_alter_wire_roundtrip(tmp_path: Path) -> None:
    """NTTP wire encoding reads declared fields directly and ignores @field_serializer."""
    from pydantic import field_serializer

    from tapeout.prep import load_registry as load_prep_registry
    from tapeout.prep import prepare_graph

    raw = _structural_registry_dict()
    mod = _import_code(tmp_path, "ser_nttp_bundle", generate_bundle(raw))
    prep_reg = load_prep_registry(raw)

    affine_cfg_base: Any = mod.AffineCfg

    class CustomConfig(affine_cfg_base):  # type: ignore[misc]
        @field_serializer("count")
        def serialize_count(self, value: int) -> int:
            return value + 1

    with Graph() as g:
        x = mod.F64.external("x")
        cfg = CustomConfig(scale=2.0, offset=1.5, count=3, enabled=True)
        out = mod.AffineStructConst(x=x, cfg=cfg)
        g.add_output("out", out)

    live_prep = prepare_graph(g, prep_reg)
    wire_snap = load_graph_json(g.to_json())
    wire_prep = prepare_graph(wire_snap, prep_reg)
    assert live_prep.validated.resolved_nttp_args == wire_prep.validated.resolved_nttp_args
    resolved_cfg = next(iter(wire_prep.validated.resolved_nttp_args.values()))["cfg"]
    assert isinstance(resolved_cfg, StructuralStruct)
    assert dict(resolved_cfg.fields)["count"] == StructuralScalar("i64", 3)


def test_f32_float_above_f32_max_rejected_without_mutating_graph(tmp_path: Path) -> None:
    """Finite binary64 floats above F32_MAX (e.g. F32_MAX + 2**102) fail loudly without mutation."""
    import json

    from tapeout.prep import load_registry as load_prep_registry
    from tapeout.prep import prepare_graph
    from tapeout.registry import F32_MAX

    raw = _structural_registry_dict()
    mod = _import_code(tmp_path, "f32_ovf_bundle", generate_bundle(raw))
    prep_reg = load_prep_registry(raw)

    over = F32_MAX + 2.0**102
    with Graph() as g:
        for bad in (over, -over):
            with pytest.raises(ValueError, match="overflows target float"):
                mod.ConstantF32(bad)
        assert g.node_count == 0
        ok = mod.ConstantF32(F32_MAX)
        g.add_output("ok", ok)

    prepare_graph(g, prep_reg)
    payload = g.to_dict()
    prepare_graph(load_graph_json(json.dumps(payload)), prep_reg)
    for bad in (over, -over):
        bad_payload = {
            **payload,
            "nodes": [
                {**payload["nodes"][0], "nttp_args": {"value": {"kind": "f32", "value": bad}}}
            ],
        }
        with pytest.raises(GraphLoadError, match="overflows target float"):
            load_graph_json(json.dumps(bad_payload))


def test_concrete_parameterized_type_preserved_through_tensor_operations(tmp_path: Path) -> None:
    """Tensor ops, external_tensor, gather, index, auto-rewrap, and add_output preserve Vec<3>."""
    from tapeout.ir.nodes import TensorGather, TensorIndex
    from tapeout.prep import load_registry as load_prep_registry
    from tapeout.prep import prepare_graph
    from tapeout.types.scalar import Scalar
    from tapeout.types.tensor import Tensor

    raw = _family_registry_payload()
    mod = _import_code(tmp_path, "tensor_vec_bundle", generate_bundle(raw))
    prep_reg = load_prep_registry(raw)
    vec3 = ValueType("Vec", (("n", StructuralScalar("u64", 3)),))

    with Graph() as g:
        v3_a = mod.Vec.external("v3_a", n=3)
        v3_b = mod.Vec.external("v3_b", n=3)
        v5 = mod.Vec.external("v5", n=5)

        # Mixing Vec<3> and Vec<5> must fail immediately at Tensor construction.
        with pytest.raises(TypeError, match=r"Vec<n=3>.*Vec<n=5>"):
            Tensor.from_1d([v3_a, v5])
        with pytest.raises(TypeError, match=r"Vec<n=3>.*Vec<n=5>"):
            Tensor.from_2d([[v3_a, v5]])

        t3 = Tensor.from_1d([v3_a, v3_b])
        t5 = Tensor.from_1d([v5])
        with pytest.raises(TypeError, match=r"Vec<n=3>.*Vec<n=5>"):
            Tensor.hstack([t3, t5])
        with pytest.raises(TypeError, match=r"Vec<n=3>.*Vec<n=5>"):
            Tensor.vstack([t3, Tensor.from_1d([v5, v5])])

        # External tensor via generated helper AND Graph.add_external_tensor(**nttp_args).
        ext_t1 = mod.Vec.external_tensor("ext_t1", (2, 2), n=3)
        ext_t2 = g.add_external_tensor("ext_t2", mod.Vec, (2, 2), n=3)
        assert ext_t1.element_value_type == vec3
        assert ext_t2.element_value_type == vec3
        ext_elem = ext_t1[0, 1]
        assert ext_elem.value_type == vec3
        ext_rolled = mod.RollingVector(x=ext_elem, window=4)
        assert ext_rolled.value_type == vec3

        # Materializing preserves Vec<3> on TensorGather.
        spec = t3.materialize()
        gather_node = g.nodes[spec.ref.node_id]  # type: ignore[union-attr]
        assert isinstance(gather_node, TensorGather)
        assert gather_node.element_type == vec3

        # Rewrapping a materialized TensorSpec automatically infers Vec<3> from Graph!
        t3_no_bag = Tensor(mod.Vec, g, spec=spec)
        assert t3_no_bag.element_value_type == vec3
        elem0 = t3_no_bag[0]
        assert isinstance(elem0, Scalar)
        assert elem0.value_type == vec3
        idx_node = g.nodes[elem0.ref.node_id]  # type: ignore[union-attr]
        assert isinstance(idx_node, TensorIndex)
        assert idx_node.element_type == vec3

        # Chaining indexed Vec<3> into RollingVector infers n=3 automatically.
        rolled = mod.RollingVector(x=elem0, window=4)
        assert rolled.value_type == vec3

        out_t = g.add_output("t3", t3)
        assert out_t.value_type == vec3
        g.add_output("rolled", rolled)
        g.add_output("ext_rolled", ext_rolled)

    live_prep = prepare_graph(g, prep_reg)
    wire_prep = prepare_graph(load_graph_json(g.to_json()), prep_reg)
    assert live_prep.validated.resolved_nttp_args == wire_prep.validated.resolved_nttp_args
    assert live_prep.validated.node_output_types == wire_prep.validated.node_output_types
    assert live_prep.validated.external_types["ext_t1"] == vec3
    assert live_prep.validated.external_types["ext_t2"] == vec3

    with Graph():
        with pytest.raises(ValueError, match="ambient"):
            Tensor.from_1d([v3_a, v5])
        with pytest.raises(ValueError, match="ambient"):
            Tensor.from_2d([[v3_a, v5]])


@pytest.mark.parametrize("direct_first", [False, True])
def test_dense_inverse_keeps_specialization(tmp_path: Path, direct_first: bool) -> None:
    from tapeout import Tensor
    from tapeout.ir.nodes import TensorReshape, TensorTranspose
    from tapeout.ir.refs import data_of
    from tapeout.prep import load_registry as load_prep_registry
    from tapeout.prep import prepare_graph

    raw = _family_registry_payload()
    port = {
        "kind": "tensor", "type": "Vec", "type_args": [{"kind": "parameter", "value": "n"}],
        "ndim": 2, "dims": [None, None],
    }
    raw["nodes"].append({
        "name": "PassMatrix", "cpp_type": "app::PassMatrix", "cpp_header": "nodes/vec.hpp",
        "nttp_params": [
            {"name": "n", "type": "u64", "cpp_type": "std::size_t", "source": "inferred"},
        ],
        "methods": [{
            "kind": "compute", "name": "compute", "static": True,
            "ports": [
                {**port, "name": "x", "access": "read"},
                {**port, "name": "out", "access": "write", "dims": [2, 3]},
            ],
        }],
    })
    mod = _import_code(tmp_path, "matrix_bundle", generate_bundle(raw))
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
            assert recovered.ref == restored.ref and not recovered.is_event
            assert recovered.element_value_type == vec3
            for view in (flat, chained):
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
    live = prepare_graph(g, registry)
    wire = prepare_graph(load_graph_json(g.to_json()), registry)
    assert live.validated.node_output_types == wire.validated.node_output_types


def test_aggregate_tensor_symbolic_dims_enforced_across_all_members() -> None:
    """Aggregate tensor port with dims=['n', None] checks 'n' on every member, not just [0]."""
    from tapeout.ir.nodes import TensorSpec
    from tapeout.ir.refs import ExternalRef, OutputRef
    from tapeout.prep import load_registry as load_prep_registry
    from tapeout.prep import prepare_graph

    reg_dict = {
        "schema_version": 2,
        "types": [{"name": "F64", "cpp_type": "double", "kind": "builtin"}],
        "nodes": [
            {
                "name": "AggSymbolic",
                "cpp_type": "app::AggSymbolic",
                "has_state": False,
                "nttp_params": [
                    {
                        "name": "n",
                        "cpp_type": "std::size_t",
                        "type": "u64",
                        "source": "inferred",
                    }
                ],
                "methods": [
                    {
                        "kind": "compute",
                        "name": "compute",
                        "static": True,
                        "ports": [
                            {
                                "name": "xs",
                                "access": "read",
                                "kind": "aggregate_tensor",
                                "type": "F64",
                                "dims": ["n", None],
                            },
                            {
                                "name": "out",
                                "access": "write",
                                "kind": "scalar",
                                "type": "F64",
                            },
                        ],
                    }
                ],
            }
        ],
    }
    prep_reg = load_prep_registry(reg_dict)

    # Matching axis 0 (3) with different wildcard axis 1 (2 and 5) succeeds.
    with Graph() as g_ok:
        g_ok.declare_tensor_external("a", "F64", (3, 2))
        g_ok.declare_tensor_external("b", "F64", (3, 5))
        nid = g_ok.add_node(
            NodeCall(
                definition="AggSymbolic",
                aggregate_tensor_inputs=(
                    (
                        "xs",
                        (
                            TensorSpec(ExternalRef("a"), (3, 2)),
                            TensorSpec(ExternalRef("b"), (3, 5)),
                        ),
                    ),
                ),
            )
        )
        g_ok.add_output_ref("out", OutputRef(nid, "out"), type_name="F64")
    prep_ok = prepare_graph(g_ok, prep_reg)
    assert dict(prep_ok.validated.resolved_nttp_args[nid]) == {"n": StructuralScalar("u64", 3)}

    # Mismatched axis 0 (3 vs 5) must fail loudly even though axis 1 is a wildcard.
    with Graph() as g_bad:
        g_bad.declare_tensor_external("a", "F64", (3, 2))
        g_bad.declare_tensor_external("b", "F64", (5, 2))
        nid_bad = g_bad.add_node(
            NodeCall(
                definition="AggSymbolic",
                aggregate_tensor_inputs=(
                    (
                        "xs",
                        (
                            TensorSpec(ExternalRef("a"), (3, 2)),
                            TensorSpec(ExternalRef("b"), (5, 2)),
                        ),
                    ),
                ),
            )
        )
        g_bad.add_output_ref("out", OutputRef(nid_bad, "out"), type_name="F64")
    with pytest.raises(
        GraphValidationError,
        match=r"conflicting bindings for template parameter 'n'.*port 'xs'\[1\] dims\[0\]",
    ):
        prepare_graph(g_bad, prep_reg)


def test_cls_nttp_rejected_and_types_node_family_works_in_bundled_and_split(
    tmp_path: Path,
) -> None:
    """Reject 'cls' on value-type NTTP and ensure a node named TYPES never collides."""
    import importlib
    import sys

    from tapeout.codegen import generate_types_code
    from tapeout.codegen.generate import generate_split_init_code
    from tapeout.registry import load_registry_schema

    cls_raw = {
        "schema_version": 2,
        "types": [
            {
                "name": "BadVec",
                "cpp_type": "app::BadVec",
                "cpp_header": "vec.hpp",
                "kind": "opaque",
                "nttp_params": [{"name": "cls", "cpp_type": "std::size_t", "type": "u64"}],
            }
        ],
        "nodes": [],
    }
    cls_schema = load_registry_schema(cls_raw)
    with pytest.raises(ValueError, match=r"reserved external\(\)/external_tensor\(\) argument"):
        generate_bundle(cls_schema)
    with pytest.raises(ValueError, match=r"reserved external\(\)/external_tensor\(\) argument"):
        generate_types_code(cls_schema)

    types_node_raw = {
        "schema_version": 2,
        "types": [{"name": "F64", "cpp_type": "double", "kind": "builtin"}],
        "nodes": [
            {
                "name": "TYPES",
                "cpp_type": "app::TYPES",
                "has_state": False,
                "nttp_params": [{"name": "value", "cpp_type": "double", "type": "f64"}],
                "methods": [
                    {
                        "kind": "init",
                        "name": "init",
                        "static": True,
                        "ports": [
                            {
                                "name": "output",
                                "access": "write",
                                "kind": "scalar",
                                "type": "F64",
                                "immutable": True,
                            }
                        ],
                    }
                ],
            }
        ],
    }
    types_schema = load_registry_schema(types_node_raw)

    # Bundled mode: import and call TYPES(value=3.5) without clobbering _to_TYPE_SPECS.
    bundled_mod = _import_code(tmp_path, "types_node_bundle", generate_bundle(types_schema))
    with Graph() as g_b:
        c = bundled_mod.TYPES(3.5)
        g_b.add_output("c", c)
    assert g_b.node_count == 1

    # Split mode: import package and call TYPES(value=3.5).
    pkg_dir = tmp_path / "split_types_pkg"
    pkg_dir.mkdir()
    (pkg_dir / "__init__.py").write_text(
        generate_split_init_code(types_schema), encoding="utf-8"
    )
    (pkg_dir / "types.py").write_text(generate_types_code(types_schema), encoding="utf-8")
    (pkg_dir / "nodes.py").write_text(
        generate_nodes_code(types_schema, types_module=".types"), encoding="utf-8"
    )
    sys.path.insert(0, str(tmp_path))
    try:
        split_pkg = importlib.import_module("split_types_pkg")
        with Graph() as g_s:
            c2 = split_pkg.TYPES(3.5)
            g_s.add_output("c2", c2)
        assert g_s.node_count == 1
    finally:
        sys.path.remove(str(tmp_path))
        for k in list(sys.modules):
            if k == "split_types_pkg" or k.startswith("split_types_pkg."):
                sys.modules.pop(k, None)


def test_value_family_nttp_param_named_after_class_works_in_bundled_and_split(
    tmp_path: Path,
) -> None:
    """A value family `Vec` with NTTP parameter also named `Vec` instantiates via cls(...)."""
    import importlib
    import sys

    from tapeout.codegen import generate_types_code
    from tapeout.codegen.generate import generate_split_init_code
    from tapeout.prep import load_registry as load_prep_registry
    from tapeout.prep import prepare_graph
    from tapeout.registry import load_registry_schema

    raw = {
        "schema_version": 2,
        "types": [
            {
                "name": "Vec",
                "cpp_type": "app::Vec",
                "cpp_header": "vec.hpp",
                "kind": "opaque",
                "nttp_params": [{"name": "Vec", "cpp_type": "std::size_t", "type": "u64"}],
            }
        ],
        "nodes": [],
    }
    schema = load_registry_schema(raw)
    prep_reg = load_prep_registry(raw)
    expected_vt = ValueType("Vec", (("Vec", StructuralScalar("u64", 4)),))

    bundled_mod = _import_code(tmp_path, "vec_shadow_bundle", generate_bundle(schema))
    with Graph() as g_b:
        v = bundled_mod.Vec.external("v", Vec=4)
        vt = bundled_mod.Vec.external_tensor("vt", (2,), Vec=4)
        assert v.value_type == expected_vt
        assert vt.element_value_type == expected_vt
        g_b.add_output("out_v", v)
        g_b.add_output("out_vt", vt)
    prep_b = prepare_graph(g_b, prep_reg)
    assert prep_b.validated.external_types["v"] == expected_vt
    assert prep_b.validated.external_types["vt"] == expected_vt

    pkg_dir = tmp_path / "split_vec_shadow_pkg"
    pkg_dir.mkdir()
    (pkg_dir / "__init__.py").write_text(generate_split_init_code(schema), encoding="utf-8")
    (pkg_dir / "types.py").write_text(generate_types_code(schema), encoding="utf-8")
    (pkg_dir / "nodes.py").write_text(
        generate_nodes_code(schema, types_module=".types"), encoding="utf-8"
    )
    sys.path.insert(0, str(tmp_path))
    try:
        split_pkg = importlib.import_module("split_vec_shadow_pkg")
        with Graph() as g_s:
            vs = split_pkg.Vec.external("v", Vec=4)
            assert vs.value_type == expected_vt
            g_s.add_output("out_v", vs)
        prep_s = prepare_graph(g_s, prep_reg)
        assert prep_s.validated.external_types["v"] == expected_vt
    finally:
        sys.path.remove(str(tmp_path))
        for k in list(sys.modules):
            if k == "split_vec_shadow_pkg" or k.startswith("split_vec_shadow_pkg."):
                sys.modules.pop(k, None)


def test_stale_bindings_detected_against_reordered_registry_and_unrelated_additions_pass(
    tmp_path: Path,
) -> None:
    """Boundary 1: stale bindings vs reordered Matrix<Cols, Rows> fail; unrelated additions pass."""
    from tapeout.prep import load_registry as load_prep_registry
    from tapeout.prep import prepare_graph

    old_raw: dict[str, Any] = {
        "schema_version": 2,
        "types": [
            {"name": "F64", "cpp_type": "double", "kind": "builtin"},
            {
                "name": "Matrix",
                "cpp_type": "app::Matrix",
                "cpp_header": "mat.hpp",
                "kind": "opaque",
                "nttp_params": [
                    {"name": "rows", "cpp_type": "std::size_t", "type": "u64"},
                    {"name": "cols", "cpp_type": "std::size_t", "type": "u64"},
                ],
            },
        ],
        "nodes": [
            {
                "name": "MatTrace",
                "cpp_type": "app::MatTrace",
                "cpp_header": "mat.hpp",
                "has_state": False,
                "nttp_params": [
                    {
                        "name": "rows",
                        "cpp_type": "std::size_t",
                        "type": "u64",
                        "source": "inferred",
                    },
                    {
                        "name": "cols",
                        "cpp_type": "std::size_t",
                        "type": "u64",
                        "source": "inferred",
                    },
                ],
                "methods": [
                    {
                        "kind": "compute",
                        "name": "compute",
                        "static": True,
                        "ports": [
                            {
                                "name": "m",
                                "access": "read",
                                "kind": "scalar",
                                "type": "Matrix",
                                "type_args": [
                                    {"kind": "parameter", "value": "rows"},
                                    {"kind": "parameter", "value": "cols"},
                                ],
                            },
                            {
                                "name": "out",
                                "access": "write",
                                "kind": "scalar",
                                "type": "F64",
                            },
                        ],
                    }
                ],
            }
        ],
    }

    old_mod = _import_code(tmp_path, "old_matrix_bundle", generate_bundle(old_raw))
    with Graph() as g:
        m = old_mod.Matrix.external("m", rows=3, cols=5)
        tr = old_mod.MatTrace(m=m)
        g.add_output("tr", tr)

    wire_json = g.to_json()

    # 1. Unrelated registry additions & doc/header edits MUST NOT invalidate existing graphs.
    extended_raw = {
        **old_raw,
        "types": [
            *old_raw["types"],
            {"name": "UnrelatedType", "cpp_type": "app::Unrelated", "kind": "opaque"},
        ],
        "nodes": [
            {**old_raw["nodes"][0], "doc": "Updated docstring"},
            {
                "name": "UnrelatedNode",
                "cpp_type": "app::UnrelatedNode",
                "has_state": False,
                "methods": [
                    {
                        "kind": "compute",
                        "name": "compute",
                        "static": True,
                        "ports": [
                            {"name": "x", "access": "read", "kind": "scalar", "type": "F64"},
                            {"name": "y", "access": "write", "kind": "scalar", "type": "F64"},
                        ],
                    }
                ],
            },
        ],
    }
    extended_reg = load_prep_registry(extended_raw)
    prep_live = prepare_graph(g, extended_reg)
    prep_wire = prepare_graph(load_graph_json(wire_json), extended_reg)
    assert prep_live.validated.resolved_nttp_args == prep_wire.validated.resolved_nttp_args

    # 2. Reordered value family Matrix<Cols, Rows> MUST fail with actionable diagnostic.
    reordered_raw = {
        **old_raw,
        "types": [
            old_raw["types"][0],
            {
                **old_raw["types"][1],
                "nttp_params": [
                    {"name": "cols", "cpp_type": "std::size_t", "type": "u64"},
                    {"name": "rows", "cpp_type": "std::size_t", "type": "u64"},
                ],
            },
        ],
    }
    reordered_reg = load_prep_registry(reordered_raw)
    for target in (g, load_graph_json(wire_json)):
        with pytest.raises(GraphValidationError) as exc_info:
            prepare_graph(target, reordered_reg)
        msg = str(exc_info.value)
        assert "Template contract mismatch: value family 'Matrix'" in msg
        assert "nttp_params[0].name: expected 'rows', found 'cols'" in msg
        assert "regenerate Python bindings" in msg


def test_stale_runtime_param_contract_prevents_rounding_an_exact_integer(tmp_path: Path) -> None:
    from tapeout.prep import prepare_graph

    raw = _structural_registry_dict()
    mod = _import_code(tmp_path, "bias_f64", generate_bundle(raw))
    original = index_registry(load_registry(raw))
    with Graph() as graph:
        x = mod.F64.external("x")
        y = mod.ScaleAndBias(x=x, scale=1.0, bias=16_777_217)
        graph.add_output("y", y)

    scale = next(n for n in raw["nodes"] if n["name"] == "ScaleAndBias")
    scale["params"] = {"cpp_type": "float", "type": "f32"}
    scale["methods"][0]["ports"][0]["type"] = "f32"
    changed = index_registry(load_registry(raw))

    for target in (graph, load_graph_json(graph.to_json())):
        prepared = prepare_graph(target, original)
        call = prepared.validated.snapshot.nodes[y.ref.node_id]
        assert isinstance(call, NodeCall) and call.params == 16_777_217.0
        with pytest.raises(GraphValidationError) as exc_info:
            prepare_graph(target, changed)
        msg = str(exc_info.value)
        assert "node family 'ScaleAndBias'" in msg
        assert "methods[0].ports[0].type: expected 'f64', found 'f32'" in msg
        assert "regenerate Python bindings" in msg


def test_lossy_integers_rejected_in_value_type_args_and_raw_wire_json(tmp_path: Path) -> None:
    """16777217 for f32 and 9007199254740993 for f64 fail in value args and raw wire JSON."""
    import json

    from tapeout.prep import load_registry as load_prep_registry
    from tapeout.prep import prepare_graph

    raw = {
        "schema_version": 2,
        "types": [
            {"name": "F64", "cpp_type": "double", "kind": "builtin"},
            {
                "name": "Scaled",
                "cpp_type": "app::Scaled",
                "cpp_header": "scaled.hpp",
                "kind": "opaque",
                "nttp_params": [
                    {"name": "k32", "cpp_type": "float", "type": "f32"},
                    {"name": "k64", "cpp_type": "double", "type": "f64"},
                ],
            },
        ],
        "nodes": [],
    }
    mod = _import_code(tmp_path, "lossy_value_bundle", generate_bundle(raw))
    prep_reg = load_prep_registry(raw)

    with Graph() as g:
        with pytest.raises(ValueError, match="cannot be represented exactly as f32"):
            mod.Scaled.external("bad32", k32=16_777_217, k64=1.0)
        with pytest.raises(ValueError, match="cannot be represented exactly as f64"):
            mod.Scaled.external("bad64", k32=1.0, k64=9_007_199_254_740_993)
        ok = mod.Scaled.external("ok", k32=16_777_216, k64=9_007_199_254_740_992)
        g.add_output("out", ok)

    # Exact powers of two succeed both live and through wire JSON.
    prepare_graph(g, prep_reg)
    payload = g.to_dict()
    prepare_graph(load_graph_json(json.dumps(payload)), prep_reg)

    # Raw wire JSON tampering with lossy integer in value_type args fails immediately at decode.
    bad_payload = {
        **payload,
        "externals": [
            {
                **payload["externals"][0],
                "type": {
                    "family": "Scaled",
                    "args": {
                        "k32": {"kind": "f32", "value": 16_777_217},
                        "k64": {"kind": "f64", "value": 1.0},
                    },
                },
            }
        ],
    }
    with pytest.raises(GraphLoadError, match="cannot be represented exactly as f32"):
        load_graph_json(json.dumps(bad_payload))


def test_bbo_external_records_transitive_field_contracts_and_detects_nested_drift(
    tmp_path: Path,
) -> None:
    """Scalar and tensor externals record transitive field contracts (BBO -> Level -> F64)."""
    from tapeout.prep import load_registry as load_prep_registry
    from tapeout.prep import prepare_graph

    raw: dict[str, Any] = {
        "schema_version": 2,
        "types": [
            {"name": "F64", "cpp_type": "double", "kind": "builtin"},
            {"name": "F32", "cpp_type": "float", "kind": "builtin"},
            {
                "name": "Level",
                "cpp_type": "app::Level",
                "cpp_header": "book.hpp",
                "kind": "struct",
                "fields": [
                    {"name": "price", "type": "F64"},
                    {"name": "qty", "type": "F64"},
                ],
            },
            {
                "name": "BBO",
                "cpp_type": "app::BBO",
                "cpp_header": "book.hpp",
                "kind": "struct",
                "fields": [
                    {"name": "bid", "type": "Level"},
                    {"name": "ask", "type": "Level"},
                ],
            },
        ],
        "nodes": [],
    }
    mod = _import_code(tmp_path, "bbo_contracts_bundle", generate_bundle(raw))
    reg = load_prep_registry(raw)

    with Graph() as g_scalar:
        g_scalar.add_output("book", mod.BBO.external("book"))
    with Graph() as g_tensor:
        g_tensor.add_output("books", mod.BBO.external_tensor("books", (2,)))

    for g in (g_scalar, g_tensor):
        assert set(g.contracts.types) == {"BBO", "Level", "F64"}
        prepare_graph(g, reg, require_contracts=True)
        prepare_graph(load_graph_json(g.to_json()), reg, require_contracts=True)

    # Mutate nested Level (qty: F64 -> F32) while leaving BBO unchanged.
    mutated_raw = {
        **raw,
        "types": [
            raw["types"][0],
            raw["types"][1],
            {
                **raw["types"][2],
                "fields": [
                    {"name": "price", "type": "F64"},
                    {"name": "qty", "type": "F32"},
                ],
            },
            raw["types"][3],
        ],
    }
    mutated_reg = load_prep_registry(mutated_raw)

    for g in (g_scalar, g_tensor):
        for target in (g, load_graph_json(g.to_json())):
            for strict in (False, True):
                with pytest.raises(GraphValidationError, match="Level") as exc_info:
                    prepare_graph(target, mutated_reg, require_contracts=strict)
                assert "fields[1].type: expected 'F64', found 'F32'" in str(exc_info.value)


def test_dataclass_as_dict_helper_ignored_in_external_live_and_wire_prep(
    tmp_path: Path,
) -> None:
    """Dataclass as_dict() helper never overrides declared fields (3 vs 4)."""
    from dataclasses import dataclass

    from tapeout.ir.refs import OutputRef
    from tapeout.prep import load_registry as load_prep_registry
    from tapeout.prep import prepare_graph

    @dataclass(frozen=True)
    class Config:
        count: int

        def as_dict(self) -> dict[str, int]:
            return {"count": self.count + 1}

    raw: dict[str, Any] = {
        "schema_version": 2,
        "types": [
            {"name": "F64", "cpp_type": "double", "kind": "builtin"},
            {
                "name": "Filtered",
                "cpp_type": "app::Filtered",
                "cpp_header": "f.hpp",
                "kind": "opaque",
                "nttp_params": [
                    {
                        "name": "cfg",
                        "cpp_type": "app::Config",
                        "cpp_header": "f.hpp",
                        "type": "struct",
                        "fields": [{"name": "count", "type": "i64", "cpp_type": "std::int64_t"}],
                    }
                ],
            },
        ],
        "nodes": [
            {
                "name": "UseCfg",
                "cpp_type": "app::UseCfg",
                "cpp_header": "f.hpp",
                "has_state": False,
                "nttp_params": [
                    {
                        "name": "cfg",
                        "cpp_type": "app::Config",
                        "cpp_header": "f.hpp",
                        "type": "struct",
                        "fields": [{"name": "count", "type": "i64", "cpp_type": "std::int64_t"}],
                    }
                ],
                "methods": [
                    {
                        "kind": "compute",
                        "name": "compute",
                        "static": True,
                        "ports": [
                            {"name": "x", "access": "read", "kind": "scalar", "type": "F64"},
                            {"name": "out", "access": "write", "kind": "scalar", "type": "F64"},
                        ],
                    }
                ],
            }
        ],
    }
    mod = _import_code(tmp_path, "dc_as_dict_bundle", generate_bundle(raw))
    prep_reg = load_prep_registry(raw)
    cfg = Config(count=3)
    expected_cfg = StructuralStruct((("count", StructuralScalar("i64", 3)),))

    # 1. Generated value-family external accepting dataclass Config(count=3) must bind 3.
    with Graph() as g_ext:
        f = mod.Filtered.external("f", cfg=cfg)
        assert f.value_type.arg_map()["cfg"] == expected_cfg
        g_ext.add_output("f_out", f)
    p_ext_live = prepare_graph(g_ext, prep_reg)
    p_ext_wire = prepare_graph(load_graph_json(g_ext.to_json()), prep_reg)
    assert p_ext_live.validated.external_types["f"].arg_map()["cfg"] == expected_cfg
    assert p_ext_wire.validated.external_types["f"].arg_map()["cfg"] == expected_cfg

    # 2. Coercing Config(count=3) selects dataclass field 3 over as_dict(), while raw Config is
    #    rejected immediately by NodeCall.
    from tapeout.registry import coerce_structural_value

    coerced = coerce_structural_value(
        prep_reg.nodes["UseCfg"].spec.nttp_params[0], cfg, context="UseCfg.cfg"
    )
    assert coerced == expected_cfg
    with pytest.raises(TypeError, match="must be a StructuralValue"):
        NodeCall(
            "UseCfg",
            inputs=(("x", ExternalRef("x")),),
            nttp_args=(("cfg", cfg),),  # type: ignore[arg-type]
        )

    with Graph() as g_node:
        g_node.declare_scalar_external("x", "F64")
        nid = g_node.add_node(
            NodeCall("UseCfg", inputs=(("x", ExternalRef("x")),), nttp_args=(("cfg", coerced),))
        )
        g_node.add_output_ref("out", OutputRef(nid, "out"), type_name="F64")
    p_live = prepare_graph(g_node, prep_reg)
    assert p_live.validated.resolved_nttp_args[nid]["cfg"] == expected_cfg
    p_wire = prepare_graph(load_graph_json(g_node.to_json()), prep_reg)
    assert p_wire.validated.resolved_nttp_args[nid]["cfg"] == expected_cfg


def test_direct_node_call_typed_structural_scalar_mismatch_preserved_across_wire() -> None:
    """Explicit StructuralScalar('u64', 3) on an f64 param fails both live and after wire JSON."""
    from tapeout.ir.refs import OutputRef
    from tapeout.prep import load_registry as load_prep_registry
    from tapeout.prep import prepare_graph

    prep_reg = load_prep_registry(_structural_registry_dict())

    # Explicitly typed StructuralScalar("u64", 3) must fail both live AND after serialization.
    with Graph() as g_bad:
        nid = g_bad.add_node(
            NodeCall("ConstantF64", nttp_args=(("value", StructuralScalar("u64", 3)),))
        )
        g_bad.add_output_ref("out", OutputRef(nid, "out"), type_name="F64")
    with pytest.raises(GraphValidationError, match=r"expected f64, got StructuralScalar\('u64'\)"):
        prepare_graph(g_bad, prep_reg)
    wire_dict = g_bad.to_dict()
    assert wire_dict["nodes"][0]["nttp_args"]["value"] == {"kind": "u64", "value": 3}
    with pytest.raises(GraphValidationError, match=r"expected f64, got StructuralScalar\('u64'\)"):
        prepare_graph(load_graph_json(g_bad.to_json()), prep_reg)

    # Explicitly typed StructuralScalar("f64", 3) succeeds both live and after wire round-trip.
    with Graph() as g_ok:
        nid_ok = g_ok.add_node(
            NodeCall("ConstantF64", nttp_args=(("value", StructuralScalar("f64", 3)),))
        )
        g_ok.add_output_ref("out", OutputRef(nid_ok, "out"), type_name="F64")
    assert prepare_graph(g_ok, prep_reg).validated.resolved_nttp_args == (
        prepare_graph(load_graph_json(g_ok.to_json()), prep_reg).validated.resolved_nttp_args
    )


def test_tensor_factory_mismatch_rejected_and_node_call_vec_tensor_rewrap_recovers_type(
    tmp_path: Path,
) -> None:
    """Tensor rejects factory/backing mismatch and recovers Vec<3> on NodeCall tensor outputs."""
    from tapeout.prep import load_registry as load_prep_registry
    from tapeout.prep import prepare_graph
    from tapeout.types.tensor import Tensor

    raw: dict[str, Any] = {
        "schema_version": 2,
        "types": [
            {"name": "F64", "cpp_type": "double", "kind": "builtin"},
            {"name": "F32", "cpp_type": "float", "kind": "builtin"},
            {
                "name": "Vec",
                "cpp_type": "app::Vec",
                "cpp_header": "vec.hpp",
                "kind": "opaque",
                "nttp_params": [{"name": "n", "cpp_type": "std::size_t", "type": "u64"}],
            },
        ],
        "nodes": [
            {
                "name": "PassVecTensor",
                "cpp_type": "app::PassVecTensor",
                "cpp_header": "vec.hpp",
                "has_state": False,
                "nttp_params": [
                    {
                        "name": "n",
                        "cpp_type": "std::size_t",
                        "type": "u64",
                        "source": "inferred",
                    },
                    {
                        "name": "len",
                        "cpp_type": "std::size_t",
                        "type": "u64",
                        "source": "inferred",
                    },
                ],
                "methods": [
                    {
                        "kind": "compute",
                        "name": "compute",
                        "static": True,
                        "ports": [
                            {
                                "name": "x",
                                "access": "read",
                                "kind": "tensor",
                                "type": "Vec",
                                "type_args": [{"kind": "parameter", "value": "n"}],
                                "ndim": 1,
                                "dims": ["len"],
                            },
                            {
                                "name": "out",
                                "access": "write",
                                "kind": "tensor",
                                "type": "Vec",
                                "type_args": [{"kind": "parameter", "value": "n"}],
                                "ndim": 1,
                                "dims": ["len"],
                            },
                        ],
                    }
                ],
            }
        ],
    }
    mod = _import_code(tmp_path, "tensor_rewrap_bundle", generate_bundle(raw))
    prep_reg = load_prep_registry(raw)
    vec3 = ValueType("Vec", (("n", StructuralScalar("u64", 3)),))

    with Graph() as g:
        f64_spec = mod.F64.external_tensor("x", (3,)).materialize()
        with pytest.raises(TypeError, match="does not match scalar family 'F32'"):
            Tensor(mod.F32, g, spec=f64_spec)

        v_in = mod.Vec.external_tensor("v_in", (2,), n=3)
        v_out = mod.PassVecTensor(x=v_in)
        node_spec = v_out.materialize()

        # Rewrapping a NodeCall tensor output recovers Vec<n=3> automatically.
        rewrapped = Tensor(mod.Vec, g, spec=node_spec)
        assert rewrapped.element_value_type == vec3
        elem0 = rewrapped[0]
        assert not isinstance(elem0, Tensor)
        assert elem0.value_type == vec3

        # Rewrapping with the wrong factory family fails immediately.
        with pytest.raises(TypeError, match="does not match scalar family 'F64'"):
            Tensor(mod.F64, g, spec=node_spec)

        g.add_output("out", rewrapped)

    prepare_graph(g, prep_reg, require_contracts=True)


def test_tensor_ndim_without_dims_and_wildcard_output_dims_rejected_in_codegen(
    tmp_path: Path,
) -> None:
    """ndim=2 without dims rejects rank-1 inputs; output dims=['n', None] fails codegen."""
    from tapeout.registry import load_registry_schema

    rank_only_raw: dict[str, Any] = {
        "schema_version": 2,
        "types": [{"name": "F64", "cpp_type": "double", "kind": "builtin"}],
        "nodes": [
            {
                "name": "MatReduce",
                "cpp_type": "app::MatReduce",
                "has_state": False,
                "methods": [
                    {
                        "kind": "compute",
                        "name": "compute",
                        "static": True,
                        "ports": [
                            {
                                "name": "x",
                                "access": "read",
                                "kind": "tensor",
                                "type": "F64",
                                "ndim": 2,
                            },
                            {
                                "name": "out",
                                "access": "write",
                                "kind": "scalar",
                                "type": "F64",
                            },
                        ],
                    }
                ],
            }
        ],
    }
    mod = _import_code(tmp_path, "ndim_only_bundle", generate_bundle(rank_only_raw))
    with Graph() as g:
        t1 = g.add_external_tensor("t1", mod.F64, (4,))
        t2 = g.add_external_tensor("t2", mod.F64, (2, 3))
        with pytest.raises(ValueError, match="expects rank 2"):
            mod.MatReduce(x=t1)
        out = mod.MatReduce(x=t2)
        g.add_output("out", out)

    wildcard_out_raw: dict[str, Any] = {
        "schema_version": 2,
        "types": [{"name": "F64", "cpp_type": "double", "kind": "builtin"}],
        "nodes": [
            {
                "name": "WildOut",
                "cpp_type": "app::WildOut",
                "has_state": False,
                "nttp_params": [
                    {"name": "n", "cpp_type": "std::size_t", "type": "u64", "source": "explicit"}
                ],
                "methods": [
                    {
                        "kind": "compute",
                        "name": "compute",
                        "static": True,
                        "ports": [
                            {
                                "name": "out",
                                "access": "write",
                                "kind": "tensor",
                                "type": "F64",
                                "ndim": 2,
                                "dims": ["n", None],
                            }
                        ],
                    }
                ],
            }
        ],
    }
    schema = load_registry_schema(wildcard_out_raw)
    with pytest.raises(ValueError, match="without wildcards"):
        generate_bundle(schema)
    with pytest.raises(ValueError, match="without wildcards"):
        generate_nodes_code(schema, types_module=".types")


def test_add_external_tensor_forwards_element_type_and_self_nttp_without_collision(
    tmp_path: Path,
) -> None:
    """Graph.add_external_tensor preserves keyword calls AND forwards colliding NTTP kwargs."""
    from tapeout.prep import load_registry as load_prep_registry
    from tapeout.prep import prepare_graph

    raw: dict[str, Any] = {
        "schema_version": 2,
        "types": [
            {"name": "F64", "cpp_type": "double", "kind": "builtin"},
            {
                "name": "Vec",
                "cpp_type": "app::Vec",
                "cpp_header": "vec.hpp",
                "kind": "opaque",
                "nttp_params": [
                    {"name": "element_type", "cpp_type": "std::size_t", "type": "u64"},
                    {"name": "self", "cpp_type": "std::size_t", "type": "u64"},
                ],
            },
            {
                "name": "Sized",
                "cpp_type": "app::Sized",
                "cpp_header": "vec.hpp",
                "kind": "opaque",
                "nttp_params": [
                    {"name": "n", "cpp_type": "std::size_t", "type": "u64"},
                ],
            },
        ],
        "nodes": [],
    }
    mod = _import_code(tmp_path, "collision_ext_tensor_bundle", generate_bundle(raw))
    prep_reg = load_prep_registry(raw)
    expected_vt = ValueType(
        "Vec",
        (
            ("element_type", StructuralScalar("u64", 3)),
            ("self", StructuralScalar("u64", 5)),
        ),
    )
    expected_sized = ValueType("Sized", (("n", StructuralScalar("u64", 8)),))

    with Graph() as g:
        # Ordinary keyword calls (non-templated and non-colliding templated) continue to work.
        prices = g.add_external_tensor(name="prices", element_type=mod.F64, shape=(100,))
        partial_kw = g.add_external_tensor("partial", element_type=mod.F64, shape=(4,))
        sized_kw = g.add_external_tensor(name="sized", element_type=mod.Sized, shape=(2,), n=8)
        # Positional call with NTTP kwargs named `element_type` and `self` forwards without clash.
        t1 = mod.Vec.external_tensor("v1", (2,), element_type=3, self=5)
        t2 = g.add_external_tensor("v2", mod.Vec, (2,), element_type=3, self=5)
        assert prices.element_value_type == ValueType.plain("F64")
        assert partial_kw.element_value_type == ValueType.plain("F64")
        assert sized_kw.element_value_type == expected_sized
        assert t1.element_value_type == expected_vt
        assert t2.element_value_type == expected_vt
        g.add_output("o_prices", prices)
        g.add_output("o_partial", partial_kw)
        g.add_output("o_sized", sized_kw)
        g.add_output("o1", t1)
        g.add_output("o2", t2)

        # Missing required arg and too many positional args raise clear TypeErrors.
        with pytest.raises(TypeError, match="missing required argument: 'shape'"):
            g.add_external_tensor("bad", mod.F64)  # type: ignore[call-overload]
        with pytest.raises(TypeError, match="takes 3 positional arguments"):
            g.add_external_tensor("bad", mod.F64, (2,), 99)  # type: ignore[call-overload]

    prep = prepare_graph(g, prep_reg, require_contracts=True)
    assert prep.validated.external_types["prices"] == ValueType.plain("F64")
    assert prep.validated.external_types["partial"] == ValueType.plain("F64")
    assert prep.validated.external_types["sized"] == expected_sized
    assert prep.validated.external_types["v1"] == expected_vt
    assert prep.validated.external_types["v2"] == expected_vt


def test_precomputed_contracts_share_type_table_and_detect_independent_binding_conflict(
    tmp_path: Path,
) -> None:
    """Generated nodes share the module's extracted type contracts; independent conflicts fail."""
    raw_v1: dict[str, Any] = {
        "schema_version": 2,
        "types": [
            {"name": "F64", "cpp_type": "double", "kind": "builtin"},
            {
                "name": "Pair",
                "cpp_type": "app::Pair",
                "cpp_header": "p.hpp",
                "kind": "struct",
                "fields": [{"name": "a", "type": "F64"}],
            },
        ],
        "nodes": [
            {
                "name": "PassA",
                "cpp_type": "app::PassA",
                "cpp_header": "p.hpp",
                "has_state": False,
                "methods": [
                    {
                        "kind": "compute",
                        "name": "compute",
                        "static": True,
                        "ports": [
                            {"name": "x", "access": "read", "kind": "scalar", "type": "Pair"},
                            {"name": "out", "access": "write", "kind": "scalar", "type": "F64"},
                        ],
                    }
                ],
            },
            {
                "name": "PassB",
                "cpp_type": "app::PassB",
                "cpp_header": "p.hpp",
                "has_state": False,
                "methods": [
                    {
                        "kind": "compute",
                        "name": "compute",
                        "static": True,
                        "ports": [
                            {"name": "x", "access": "read", "kind": "scalar", "type": "Pair"},
                            {"name": "out", "access": "write", "kind": "scalar", "type": "F64"},
                        ],
                    }
                ],
            },
        ],
    }
    raw_v2 = {
        **raw_v1,
        "types": [
            raw_v1["types"][0],
            {
                **raw_v1["types"][1],
                "fields": [{"name": "a", "type": "F64"}, {"name": "b", "type": "F64"}],
            },
        ],
    }
    mod_v1 = _import_code(tmp_path, "shared_contracts_v1", generate_bundle(raw_v1))
    mod_v2 = _import_code(tmp_path, "shared_contracts_v2", generate_bundle(raw_v2))

    # Same module shares identical extracted TypeSpec objects between types and all nodes.
    pair_from_types = dict((tc.name, tc) for tc in mod_v1._to_TYPE_CONTRACTS["Pair"])["Pair"]
    pair_from_a = dict((tc.name, tc) for tc in mod_v1._to_NODE_CONTRACTS_PassA[1])["Pair"]
    pair_from_b = dict((tc.name, tc) for tc in mod_v1._to_NODE_CONTRACTS_PassB[1])["Pair"]
    assert pair_from_a is pair_from_types
    assert pair_from_b is pair_from_types

    # Conflicting independent bindings in the same Graph still fail semantic comparison.
    with Graph() as g:
        p = mod_v1.Pair.external("p")
        g.add_output("out", mod_v1.PassA(x=p))
        with pytest.raises(ValueError, match="conflicting generated bindings.*Pair"):
            mod_v2.Pair.external("p2")


def test_rejected_binding_batch_reserves_neither_node_nor_transitive_types(tmp_path: Path) -> None:
    from tapeout.prep import prepare_graph

    def registry(version: str, member: str) -> dict[str, Any]:
        return {
            "schema_version": 2,
            "types": [
                {"name": "F64", "cpp_type": "double", "kind": "builtin"},
                {"name": "Detail", "cpp_type": f"{version}::Detail", "kind": "opaque"},
                {
                    "name": "Pair",
                    "cpp_type": "Pair",
                    "kind": "struct",
                    "fields": [{"name": "first", "type": member}],
                },
            ],
            "nodes": [
                {
                    "name": "MakePair",
                    "cpp_type": f"{version}::MakePair",
                    "methods": [
                        {
                            "kind": "compute",
                            "name": "make",
                            "ports": [
                                {
                                    "name": "out", "access": "write",
                                    "kind": "scalar", "type": "Pair",
                                }
                            ],
                        }
                    ],
                }
            ],
        }

    raw = registry("A", "F64")
    a = _import_code(tmp_path, "pair_a", generate_bundle(raw))
    b = _import_code(tmp_path, "pair_b", generate_bundle(registry("B", "Detail")))
    equivalent = _import_code(tmp_path, "pair_equivalent", generate_bundle(raw))

    with Graph() as graph:
        a.Pair.external("input")
        with pytest.raises(ValueError, match="conflicting generated bindings.*Pair"):
            b.MakePair()
        graph.add_output("pair", a.MakePair())
        graph.add_output("detail", a.Detail.external("detail"))
        graph.add_output("first", equivalent.MakePair().first)

    reg = index_registry(load_registry(raw))
    for target in (graph, load_graph_json(graph.to_json())):
        prepare_graph(target, reg, require_contracts=True)


def test_split_module_value_type_named_tuple_imports_and_runs_factory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Split package with value type named 'tuple' on a 0-param 1-output node imports and runs."""
    import importlib

    from tapeout.codegen import generate_nodes_code, generate_types_code
    from tapeout.codegen.generate import generate_split_init_code
    from tapeout.prep import load_registry as load_prep_registry
    from tapeout.prep import prepare_graph
    from tapeout.registry import load_registry_schema

    raw: dict[str, Any] = {
        "schema_version": 2,
        "types": [
            {"name": "tuple", "cpp_type": "app::TupleVal", "cpp_header": "t.hpp", "kind": "opaque"}
        ],
        "nodes": [
            {
                "name": "MakeTuple",
                "cpp_type": "app::MakeTuple",
                "cpp_header": "t.hpp",
                "has_state": False,
                "methods": [
                    {
                        "kind": "compute",
                        "name": "compute",
                        "static": True,
                        "ports": [
                            {"name": "x", "access": "read", "kind": "scalar", "type": "tuple"},
                            {"name": "out", "access": "write", "kind": "scalar", "type": "tuple"},
                        ],
                    }
                ],
            }
        ],
    }
    schema = load_registry_schema(raw)
    pkg_name = "tuple_shadow_split_pkg"
    pkg_dir = tmp_path / pkg_name
    pkg_dir.mkdir()
    (pkg_dir / "types.py").write_text(generate_types_code(schema), encoding="utf-8")
    (pkg_dir / "nodes.py").write_text(
        generate_nodes_code(schema, types_module=".types"), encoding="utf-8"
    )
    (pkg_dir / "__init__.py").write_text(generate_split_init_code(schema), encoding="utf-8")

    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.invalidate_caches()
    pkg = importlib.import_module(pkg_name)

    with Graph() as g:
        x = pkg.tuple.external("x")
        y = pkg.MakeTuple(x=x)
        g.add_output("out", y)

    prep_reg = load_prep_registry(raw)
    prepare_graph(g, prep_reg, require_contracts=True)
    prepare_graph(load_graph_json(g.to_json()), prep_reg, require_contracts=True)


def test_direct_node_call_dataclass_mapping_live_and_reloaded_agree_on_declared_field() -> None:
    """Direct NodeCall with dataclass implementing Mapping binds declared field (3) live & wire."""
    from collections.abc import Iterator, Mapping
    from dataclasses import dataclass

    from tapeout.ir.refs import ExternalRef, OutputRef
    from tapeout.prep import load_registry as load_prep_registry
    from tapeout.prep import prepare_graph

    @dataclass(frozen=True)
    class Config(Mapping[str, int]):
        count: int

        def __getitem__(self, key: str) -> int:
            if key != "count":
                raise KeyError(key)
            return self.count + 1

        def __iter__(self) -> Iterator[str]:
            return iter(("count",))

        def __len__(self) -> int:
            return 1

    raw: dict[str, Any] = {
        "schema_version": 2,
        "types": [{"name": "F64", "cpp_type": "double", "kind": "builtin"}],
        "nodes": [
            {
                "name": "UseCfg",
                "cpp_type": "app::UseCfg",
                "cpp_header": "f.hpp",
                "has_state": False,
                "nttp_params": [
                    {
                        "name": "cfg",
                        "cpp_type": "app::Config",
                        "cpp_header": "f.hpp",
                        "type": "struct",
                        "fields": [{"name": "count", "type": "i64", "cpp_type": "std::int64_t"}],
                    }
                ],
                "methods": [
                    {
                        "kind": "compute",
                        "name": "compute",
                        "static": True,
                        "ports": [
                            {"name": "x", "access": "read", "kind": "scalar", "type": "F64"},
                            {"name": "out", "access": "write", "kind": "scalar", "type": "F64"},
                        ],
                    }
                ],
            }
        ],
    }
    from tapeout.registry import coerce_structural_value

    prep_reg = load_prep_registry(raw)
    cfg = Config(3)
    assert cfg["count"] == 4
    expected_cfg = StructuralStruct((("count", StructuralScalar("i64", 3)),))
    coerced = coerce_structural_value(
        prep_reg.nodes["UseCfg"].spec.nttp_params[0], cfg, context="UseCfg.cfg"
    )
    assert coerced == expected_cfg

    with pytest.raises(TypeError, match="must be a StructuralValue"):
        NodeCall(
            "UseCfg",
            inputs=(("x", ExternalRef("x")),),
            nttp_args=(("cfg", cfg),),  # type: ignore[arg-type]
        )

    with Graph() as g:
        g.declare_scalar_external("x", "F64")
        nid = g.add_node(
            NodeCall(
                "UseCfg",
                inputs=(("x", ExternalRef("x")),),
                nttp_args=(("cfg", coerced),),
            )
        )
        g.add_output_ref("out", OutputRef(nid, "out"), type_name="F64")

    p_live = prepare_graph(g, prep_reg)
    assert p_live.validated.resolved_nttp_args[nid]["cfg"] == expected_cfg
    p_wire = prepare_graph(load_graph_json(g.to_json()), prep_reg)
    assert p_wire.validated.resolved_nttp_args[nid]["cfg"] == expected_cfg
    assert p_live.validated.resolved_nttp_args == p_wire.validated.resolved_nttp_args


def test_strict_tagged_graph_wire_format_with_and_without_contracts(tmp_path: Path) -> None:
    """Strict tagged wire format never turns scalar 3 into Config{value=3}, ignores contract
    presence when encoding typed args, and rejects bare scalars/structs/strings at decode."""
    import json

    from tapeout.ir.refs import EventRef, ExternalRef, OutputRef
    from tapeout.prep import load_registry as load_prep_registry
    from tapeout.prep import prepare_graph

    raw: dict[str, Any] = {
        "schema_version": 2,
        "types": [
            {"name": "F64", "cpp_type": "double", "kind": "builtin"},
            {
                "name": "FilterVal",
                "cpp_type": "app::FilterVal",
                "cpp_header": "f.hpp",
                "kind": "opaque",
                "nttp_params": [
                    {
                        "name": "cfg",
                        "cpp_type": "app::Config",
                        "cpp_header": "f.hpp",
                        "type": "struct",
                        "fields": [{"name": "value", "type": "i64", "cpp_type": "std::int64_t"}],
                    }
                ],
            },
        ],
        "nodes": [
            {
                "name": "Filter",
                "cpp_type": "app::Filter",
                "cpp_header": "f.hpp",
                "has_state": False,
                "nttp_params": [
                    {
                        "name": "cfg",
                        "cpp_type": "app::Config",
                        "cpp_header": "f.hpp",
                        "type": "struct",
                        "fields": [{"name": "value", "type": "i64", "cpp_type": "std::int64_t"}],
                    }
                ],
                "methods": [
                    {
                        "kind": "compute",
                        "name": "compute",
                        "static": True,
                        "ports": [
                            {"name": "x", "access": "read", "kind": "scalar", "type": "F64"},
                            {"name": "out", "access": "write", "kind": "scalar", "type": "F64"},
                        ],
                    }
                ],
            }
        ],
    }
    prep_reg = load_prep_registry(raw)
    mod = _import_code(tmp_path, "strict_wire_filter_bundle", generate_bundle(raw))
    cfg_struct = StructuralStruct((("value", StructuralScalar("i64", 3)),))
    filter_vt = ValueType("FilterVal", (("cfg", cfg_struct),))
    expected_cfg_wire = {"kind": "struct", "value": {"value": {"kind": "i64", "value": 3}}}
    expected_vt_wire = {"family": "FilterVal", "args": {"cfg": expected_cfg_wire}}

    # 1. Typed node NTTP args and external ValueType args produce IDENTICAL wire encodings
    #    whether originating contracts are present or absent.
    with Graph() as g_no_contracts:
        g_no_contracts.declare_scalar_external("x", "F64")
        g_no_contracts.declare_scalar_external("fv", filter_vt)
        nid = g_no_contracts.add_node(
            NodeCall(
                "Filter",
                inputs=(("x", ExternalRef("x")),),
                nttp_args=(("cfg", cfg_struct),),
            )
        )
        g_no_contracts.add_output_ref("out", OutputRef(nid, "out"), type_name="F64")
        g_no_contracts.add_output_ref(
            "fv_out", EventRef(ExternalRef("fv"), ExternalRef("fv")), type_name=filter_vt
        )

    with Graph() as g_with_contracts:
        x = mod.F64.external("x")
        fv = mod.FilterVal.external("fv", cfg=mod.Config(value=3))
        out = mod.Filter(x=x, cfg=mod.Config(value=3))
        g_with_contracts.add_output("out", out)
        g_with_contracts.add_output("fv_out", fv)

    d_no = g_no_contracts.to_dict()
    d_with = g_with_contracts.to_dict()
    assert "contracts" not in d_no and "contracts" in d_with
    assert d_no["externals"] == d_with["externals"]
    assert d_no["nodes"] == d_with["nodes"]
    assert d_no["outputs"] == d_with["outputs"]
    assert d_no["externals"][0]["type"] == {"family": "F64", "args": {}}
    assert d_no["externals"][1]["type"] == expected_vt_wire
    assert d_no["nodes"][0]["nttp_args"]["cfg"] == expected_cfg_wire

    # Both graphs prepare identically live and after JSON round-trip.
    for g_case in (g_no_contracts, g_with_contracts):
        p_live = prepare_graph(g_case, prep_reg)
        p_wire = prepare_graph(load_graph_json(g_case.to_json()), prep_reg)
        assert p_live.validated.resolved_nttp_args == p_wire.validated.resolved_nttp_args
        assert p_live.validated.external_types == p_wire.validated.external_types

    # 2. Merge-blocker reproducer: integer 3 for Config{int64_t value} is ALWAYS rejected —
    #    raw int fails immediately at NodeCall construction, and StructuralScalar('i64', 3) fails
    #    in live prep and after wire round-trip (never turned into Config{.value = 3}).
    with pytest.raises(TypeError, match="must be a StructuralValue"):
        NodeCall(
            "Filter",
            inputs=(("x", ExternalRef("x")),),
            nttp_args=(("cfg", 3),),  # type: ignore[arg-type]
        )

    with Graph() as g_bad_scalar:
        g_bad_scalar.declare_scalar_external("x", "F64")
        nid_bad = g_bad_scalar.add_node(
            NodeCall(
                "Filter",
                inputs=(("x", ExternalRef("x")),),
                nttp_args=(("cfg", StructuralScalar("i64", 3)),),
            )
        )
        g_bad_scalar.add_output_ref("out", OutputRef(nid_bad, "out"), type_name="F64")
    with pytest.raises(GraphValidationError, match="expected NTTP struct value"):
        prepare_graph(g_bad_scalar, prep_reg)
    with pytest.raises(GraphValidationError, match="expected NTTP struct value"):
        prepare_graph(load_graph_json(g_bad_scalar.to_json()), prep_reg)

    # Explicitly tagged scalar {"kind": "i64", "value": 3} for Filter.cfg or FilterVal.cfg
    # decodes cleanly as StructuralScalar("i64", 3) and is REJECTED by prep (never turned
    # into Config{.value = 3}), both with and without contracts!
    for base_dict in (d_no, d_with):
        scalar_node_wire = {
            **base_dict,
            "nodes": [
                {**base_dict["nodes"][0], "nttp_args": {"cfg": {"kind": "i64", "value": 3}}}
            ],
        }
        with pytest.raises(GraphValidationError, match="expected NTTP struct value"):
            prepare_graph(load_graph_json(json.dumps(scalar_node_wire)), prep_reg)

        scalar_ext_wire = {
            **base_dict,
            "externals": [
                base_dict["externals"][0],
                {
                    **base_dict["externals"][1],
                    "type": {
                        "family": "FilterVal",
                        "args": {"cfg": {"kind": "i64", "value": 3}},
                    },
                },
            ],
        }
        with pytest.raises(GraphValidationError, match="expected NTTP struct value"):
            prepare_graph(load_graph_json(json.dumps(scalar_ext_wire)), prep_reg)

    # 3. Malformed bare scalars, bare structs, and bare string types on wire fail AT DECODE.
    bare_node_scalar = {
        **d_no,
        "nodes": [{**d_no["nodes"][0], "nttp_args": {"cfg": 3}}],
    }
    with pytest.raises(GraphLoadError, match="expected tagged structural object"):
        load_graph_json(json.dumps(bare_node_scalar))

    bare_node_struct = {
        **d_no,
        "nodes": [{**d_no["nodes"][0], "nttp_args": {"cfg": {"value": 3}}}],
    }
    with pytest.raises(GraphLoadError, match="must contain exactly 'kind' and 'value'"):
        load_graph_json(json.dumps(bare_node_struct))

    bare_ext_string = {
        **d_no,
        "externals": [
            {**d_no["externals"][0], "type": "F64"},
            d_no["externals"][1],
        ],
    }
    with pytest.raises(GraphLoadError):
        load_graph_json(json.dumps(bare_ext_string))

    bare_ext_arg = {
        **d_no,
        "externals": [
            d_no["externals"][0],
            {
                **d_no["externals"][1],
                "type": {"family": "FilterVal", "args": {"cfg": {"value": 3}}},
            },
        ],
    }
    with pytest.raises(GraphLoadError, match="must contain exactly 'kind' and 'value'"):
        load_graph_json(json.dumps(bare_ext_arg))

    # Recording type contract on g_no_contracts keeps external wire encoding identical.
    with g_no_contracts:
        mod.FilterVal.external("fv", cfg=mod.Config(value=3))
    assert g_no_contracts.to_dict()["externals"] == d_no["externals"]


def test_obsolete_bounds_rejected_in_registry_and_saved_contracts(tmp_path: Path) -> None:
    import json

    from tapeout.registry import RegistryError, load_registry_schema

    raw = _structural_registry_dict()
    mod = _import_code(tmp_path, "param_contracts", generate_bundle(raw))
    with Graph() as g:
        x = mod.F64.external("x")
        cfg = mod.AffineCfg(scale=1, offset=0, count=1, enabled=True)
        x = mod.AffineRuntimeStruct(x=x, cfg=cfg)
        x = mod.AffineStructConst(x=x, cfg=cfg)
        g.add_output("out", mod.ScaleAndBias(x=x, scale=1, bias=0))

    wire = json.loads(g.to_json())
    for declarations, payload, load, error in (
        ({n["name"]: n for n in raw["nodes"]}, raw, load_registry_schema, RegistryError),
        (wire["contracts"]["nodes"], wire, load_graph_json, GraphLoadError),
    ):
        for declaration in (
            declarations["ScaleAndBias"]["params"],
            declarations["ScaleAndBias"]["nttp_params"][0],
            declarations["AffineRuntimeStruct"]["params"]["fields"][0],
            declarations["AffineStructConst"]["nttp_params"][0]["fields"][0],
        ):
            declaration["bounds"] = {}
            with pytest.raises(error, match="bounds"):
                load(json.dumps(payload))
            del declaration["bounds"]


def test_graph_wire_forbids_unknown_fields_and_accepts_contract_free_positive_control(
    tmp_path: Path,
) -> None:
    """Graph wire decoder rejects unknown fields everywhere (graph, nodes, outputs, trigger
    groups, embedded contracts, and tagged args) while allowing deliberately contract-free IR
    with fully typed values."""
    import copy

    from tapeout.ir.refs import ExternalRef, OutputRef
    from tapeout.prep import load_graph_dict, prepare_graph
    from tapeout.prep import load_registry as load_prep_registry

    raw_v1: dict[str, Any] = {
        "schema_version": 2,
        "types": [
            {"name": "F64", "cpp_type": "double", "kind": "builtin"},
            {
                "name": "Pair",
                "cpp_type": "app::Pair",
                "cpp_header": "p.hpp",
                "kind": "struct",
                "fields": [{"name": "x", "type": "F64"}],
            },
            {
                "name": "Matrix",
                "cpp_type": "app::Matrix",
                "cpp_header": "m.hpp",
                "kind": "opaque",
                "nttp_params": [
                    {"name": "rows", "cpp_type": "std::size_t", "type": "u64"},
                    {"name": "cols", "cpp_type": "std::size_t", "type": "u64"},
                ],
            },
            {
                "name": "CfgBuf",
                "cpp_type": "app::CfgBuf",
                "cpp_header": "m.hpp",
                "kind": "opaque",
                "nttp_params": [
                    {
                        "name": "cfg",
                        "cpp_type": "app::WindowCfg",
                        "cpp_header": "m.hpp",
                        "type": "struct",
                        "fields": [
                            {"name": "window", "type": "u64", "cpp_type": "std::size_t"},
                            {"name": "scale", "type": "f64", "cpp_type": "double"},
                        ],
                    }
                ],
            },
        ],
        "nodes": [
            {
                "name": "MatOp",
                "cpp_type": "app::MatOp",
                "cpp_header": "m.hpp",
                "has_state": False,
                "nttp_params": [
                    {
                        "name": "rows",
                        "cpp_type": "std::size_t",
                        "type": "u64",
                        "source": "inferred",
                    },
                    {
                        "name": "cols",
                        "cpp_type": "std::size_t",
                        "type": "u64",
                        "source": "inferred",
                    },
                    {
                        "name": "k",
                        "cpp_type": "std::size_t",
                        "type": "u64",
                        "source": "explicit",
                    },
                ],
                "methods": [
                    {
                        "kind": "compute",
                        "name": "compute",
                        "static": True,
                        "ports": [
                            {
                                "name": "m",
                                "access": "read",
                                "kind": "scalar",
                                "type": "Matrix",
                                "type_args": [
                                    {"kind": "parameter", "value": "rows"},
                                    {"kind": "parameter", "value": "cols"},
                                ],
                            },
                            {
                                "name": "fixed",
                                "access": "read",
                                "kind": "scalar",
                                "type": "Matrix",
                                "type_args": [
                                    {"kind": "literal", "value": {"kind": "u64", "value": 2}},
                                    {"kind": "literal", "value": {"kind": "u64", "value": 2}},
                                ],
                            },
                            {
                                "name": "out",
                                "access": "write",
                                "kind": "scalar",
                                "type": "CfgBuf",
                                "type_args": [
                                    {
                                        "kind": "literal",
                                        "value": {
                                            "kind": "struct",
                                            "value": {
                                                "window": {"kind": "u64", "value": 3},
                                                "scale": {"kind": "f64", "value": 1.5},
                                            },
                                        },
                                    }
                                ],
                            },
                        ],
                    }
                ],
            }
        ],
    }

    prep_reg = load_prep_registry(raw_v1)
    mod = _import_code(tmp_path, "strict_extra_forbid_bundle", generate_bundle(raw_v1))

    from tapeout.types.tensor import Tensor

    with Graph() as g:
        m = mod.Matrix.external("m", rows=3, cols=4)
        fixed = mod.Matrix.external("fixed", rows=2, cols=2)
        pair = mod.Pair.external("pair")
        g.add_trigger_group("tg_m", [m, fixed])
        out = mod.MatOp(m=m, fixed=fixed, k=5)
        g.add_output("out", out)
        g.add_output("px", pair.x)
        g.add_output("gathered", Tensor.from_1d([pair.x, pair.x]))

    import json

    payload: dict[str, Any] = json.loads(g.to_json())
    # Sanity check: valid generated graph with fixed literal, inferred reference, and struct
    # literal in serialized contracts loads and prepares cleanly.
    ports_wire = payload["contracts"]["nodes"]["MatOp"]["methods"][0]["ports"]
    assert ports_wire[0]["type_args"] == [
        {"kind": "parameter", "value": "rows"},
        {"kind": "parameter", "value": "cols"},
    ]
    assert ports_wire[1]["type_args"] == [
        {"kind": "literal", "value": {"kind": "u64", "value": 2}},
        {"kind": "literal", "value": {"kind": "u64", "value": 2}},
    ]
    assert ports_wire[2]["type_args"] == [
        {
            "kind": "literal",
            "value": {
                "kind": "struct",
                "value": {
                    "scale": {"kind": "f64", "value": 1.5},
                    "window": {"kind": "u64", "value": 3},
                },
            },
        }
    ]
    prepare_graph(load_graph_dict(payload), prep_reg)

    # 1. Typo "contract" instead of "contracts" MUST fail at decode (never silently drop!).
    typo_payload = copy.deepcopy(payload)
    typo_payload["contract"] = typo_payload.pop("contracts")
    with pytest.raises(GraphLoadError):
        load_graph_dict(typo_payload)

    # 2. Explicit null contracts MUST fail at decode.
    null_contracts = copy.deepcopy(payload)
    null_contracts["contracts"] = None
    with pytest.raises(GraphLoadError, match="contracts must not be null"):
        load_graph_dict(null_contracts)

    # 3. Unknown fields on graph, node variants, outputs, trigger groups, embedded contracts,
    #    and alongside a valid tagged argument all fail at decode.
    def _mutate(fn: Any) -> dict[str, Any]:
        p = copy.deepcopy(payload)
        fn(p)
        return p

    bad_payloads = [
        _mutate(lambda p: p.__setitem__("extra_graph", 1)),
        _mutate(lambda p: p["externals"][0].__setitem__("extra_ext", 1)),
        _mutate(lambda p: p["nodes"][0].__setitem__("extra_node_call", 1)),
        _mutate(lambda p: p["nodes"][1].__setitem__("extra_field_access", 1)),
        _mutate(lambda p: p["nodes"][2].__setitem__("extra_gather", 1)),
        _mutate(lambda p: p["outputs"][0].__setitem__("extra_output", 1)),
        _mutate(lambda p: p["trigger_groups"][0].__setitem__("extra_tg", 1)),
        _mutate(lambda p: p["contracts"].__setitem__("extra_contracts", {})),
        _mutate(lambda p: p["contracts"]["types"]["Matrix"].__setitem__("extra_type_c", 1)),
        _mutate(lambda p: p["contracts"]["nodes"]["MatOp"].__setitem__("extra_node_c", 1)),
        _mutate(
            lambda p: p["contracts"]["nodes"]["MatOp"]["nttp_params"][0].__setitem__(
                "extra_np", 1
            )
        ),
        _mutate(
            lambda p: p["contracts"]["types"]["CfgBuf"]["nttp_params"][0]["fields"][0].__setitem__(
                "extra_field_c", 1
            )
        ),
        _mutate(
            lambda p: p["contracts"]["nodes"]["MatOp"]["methods"][0]["ports"][1]["type_args"][
                0
            ].__setitem__("extra_ta", 1)
        ),
        # Extra field alongside a valid tagged argument on a NodeCall.
        _mutate(
            lambda p: p["nodes"][0]["nttp_args"]["k"].__setitem__("extra_tagged", 1)
        ),
        # Bare literal inside embedded contract type_args is rejected.
        _mutate(
            lambda p: p["contracts"]["nodes"]["MatOp"]["methods"][0]["ports"][1].__setitem__(
                "type_args", [{"value": 2}, {"value": 2}]
            )
        ),
    ]
    for bad in bad_payloads:
        with pytest.raises(GraphLoadError):
            load_graph_dict(bad)

    # 4. Positive control: a deliberately contract-free graph with fully typed values loads
    #    and prepares cleanly.
    with Graph() as g_free:
        m_vt = ValueType(
            "Matrix",
            (("rows", StructuralScalar("u64", 3)), ("cols", StructuralScalar("u64", 4))),
        )
        f_vt = ValueType(
            "Matrix",
            (("rows", StructuralScalar("u64", 2)), ("cols", StructuralScalar("u64", 2))),
        )
        out_vt = ValueType(
            "CfgBuf",
            (
                (
                    "cfg",
                    StructuralStruct(
                        (
                            ("window", StructuralScalar("u64", 3)),
                            ("scale", StructuralScalar("f64", 1.5)),
                        )
                    ),
                ),
            ),
        )
        g_free.declare_scalar_external("m", m_vt)
        g_free.declare_scalar_external("fixed", f_vt)
        nid = g_free.add_node(
            NodeCall(
                "MatOp",
                inputs=(("m", ExternalRef("m")), ("fixed", ExternalRef("fixed"))),
                nttp_args=(("k", StructuralScalar("u64", 5)),),
            )
        )
        g_free.add_output_ref("out", OutputRef(nid, "out"), type_name=out_vt)

    free_payload = g_free.to_dict()
    assert "contracts" not in free_payload
    prepared_free = prepare_graph(load_graph_dict(free_payload), prep_reg)
    assert prepared_free.validated.resolved_nttp_args[nid] == {
        "rows": StructuralScalar("u64", 3),
        "cols": StructuralScalar("u64", 4),
        "k": StructuralScalar("u64", 5),
    }


def test_mixed_runtime_and_template_config_codegen_is_order_independent(tmp_path: Path) -> None:
    """Shared Config used by both runtime Param and template Nttp generates one usable Python
    class when declarations match and rejects conflicts regardless of node order."""
    from tapeout.prep import load_graph_json, prepare_graph
    from tapeout.prep import load_registry as load_prep_registry

    def _runtime_node(window_cpp: str) -> dict[str, Any]:
        return {
            "name": "RuntimeFilter",
            "cpp_type": "app::RuntimeFilter",
            "cpp_header": "f.hpp",
            "has_state": True,
            "params": {
                "cpp_type": "app::Config",
                "cpp_header": "f.hpp",
                "type": "struct",
                "fields": [{"name": "window", "type": "u64", "cpp_type": window_cpp}],
            },
            "methods": [
                {
                    "kind": "init",
                    "name": "init",
                    "static": True,
                    "ports": [
                        {"name": "cfg", "access": "read", "kind": "param", "type": "struct"}
                    ],
                },
                {
                    "kind": "compute",
                    "name": "compute",
                    "static": False,
                    "ports": [
                        {"name": "x", "access": "read", "kind": "scalar", "type": "F64"},
                        {"name": "out", "access": "write", "kind": "scalar", "type": "F64"},
                    ],
                },
            ],
        }

    def _template_node(name: str, window_cpp: str) -> dict[str, Any]:
        return {
            "name": name,
            "cpp_type": f"app::{name}",
            "cpp_header": "f.hpp",
            "has_state": False,
            "nttp_params": [
                {
                    "name": "cfg",
                    "cpp_type": "app::Config",
                    "cpp_header": "f.hpp",
                    "type": "struct",
                    "fields": [{"name": "window", "type": "u64", "cpp_type": window_cpp}],
                }
            ],
            "methods": [
                {
                    "kind": "compute",
                    "name": "compute",
                    "static": True,
                    "ports": [
                        {"name": "x", "access": "read", "kind": "scalar", "type": "F64"},
                        {"name": "out", "access": "write", "kind": "scalar", "type": "F64"},
                    ],
                }
            ],
        }

    def _reg(nodes: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "schema_version": 2,
            "types": [{"name": "F64", "cpp_type": "double", "kind": "builtin"}],
            "nodes": nodes,
        }

    # Matching mixed runtime + template declarations produce one usable Config class in both orders.
    rt_sz = _runtime_node("std::size_t")
    tpl_sz = _template_node("TemplateFilter", "std::size_t")
    for idx, order in enumerate(([rt_sz, tpl_sz], [tpl_sz, rt_sz])):
        raw = _reg(order)
        mod = _import_code(tmp_path, f"mixed_cfg_ok_{idx}", generate_bundle(raw))
        prep_reg = load_prep_registry(raw)
        with Graph() as g:
            x = mod.F64.external("x")
            cfg = mod.Config(window=7)
            y_rt = mod.RuntimeFilter(x=x, cfg=cfg)
            y_tpl = mod.TemplateFilter(x=y_rt, cfg=cfg)
            g.add_output("out", y_tpl)
        prepared_live = prepare_graph(g, prep_reg)
        prepared_wire = prepare_graph(load_graph_json(g.to_json()), prep_reg)
        assert prepared_live.validated.resolved_nttp_args == (
            prepared_wire.validated.resolved_nttp_args
        )

    # Conflicting declarations fail binding generation regardless of node order.
    tpl_u64 = _template_node("TemplateFilterU64", "std::uint64_t")
    for bad_order in (
        [rt_sz, tpl_sz, tpl_u64],
        [rt_sz, tpl_u64, tpl_sz],
        [tpl_sz, rt_sz, tpl_u64],
        [tpl_u64, rt_sz, tpl_sz],
    ):
        with pytest.raises(ValueError, match="conflicting parameter schemas"):
            generate_bundle(_reg(bad_order))


def test_nodecall_requires_structural_value_and_dedups_with_factory(tmp_path: Path) -> None:
    """NodeCall.nttp_args accepts only StructuralValue and shares identity with factories."""
    from tapeout.ir.nodes import DecodedParamStruct
    from tapeout.ir.refs import OutputRef
    from tapeout.prep import load_registry as load_prep_registry
    from tapeout.prep import prepare_graph

    reg_dict = _structural_registry_dict()
    mod = _import_code(tmp_path, "nodecall_sv_only", generate_bundle(reg_dict))
    prep_reg = load_prep_registry(reg_dict)

    # Raw Python values (floats, ints, bools, dicts, decoded structs, dataclasses) fail immediately.
    raw_bad: list[Any] = [
        1.0,
        3,
        True,
        {"scale": 1.0},
        DecodedParamStruct((("scale", 1.0),)),
        mod.AffineCfg(scale=1.0, offset=0.0, count=1, enabled=True),
    ]
    for bad in raw_bad:
        with pytest.raises(TypeError, match="must be a StructuralValue"):
            NodeCall("ConstantF32", nttp_args=(("value", bad),))

    # Direct typed NodeCall deduplicates with generated factory, preserves -0.0 vs +0.0,
    # and keeps runtime-parameterized calls independent.
    with Graph() as g:
        x = mod.F64.external("x")
        nid_direct = g.add_node(
            NodeCall("ConstantF32", nttp_args=(("value", StructuralScalar("f32", 1.0)),))
        )
        assert g.known_value_type(OutputRef(nid_direct, "out")) is None
        c_fac = mod.ConstantF32(1.0)
        assert isinstance(c_fac.ref, OutputRef)
        assert nid_direct == c_fac.ref.node_id
        assert g.known_value_type(c_fac.ref) == ValueType.plain("F32")

        c_pos = mod.ConstantF32(0.0)
        c_neg = mod.ConstantF32(-0.0)
        nid_neg = g.add_node(
            NodeCall("ConstantF32", nttp_args=(("value", StructuralScalar("f32", -0.0)),))
        )
        assert isinstance(c_pos.ref, OutputRef) and isinstance(c_neg.ref, OutputRef)
        assert c_pos.ref.node_id != c_neg.ref.node_id
        assert nid_neg == c_neg.ref.node_id

        sb1 = mod.ScaleAndBias(x=x, scale=2.0, bias=1.0)
        sb2 = mod.ScaleAndBias(x=x, scale=2.0, bias=1.0)
        assert sb1.ref != sb2.ref

        g.add_output("c1", c_fac)
        g.add_output("c_pos", c_pos)
        g.add_output("c_neg", c_neg)
        g.add_output("sb1", sb1)
        g.add_output("sb2", sb2)

    p_live = prepare_graph(g, prep_reg)
    p_wire = prepare_graph(load_graph_json(g.to_json()), prep_reg)
    assert p_live.validated.resolved_nttp_args == p_wire.validated.resolved_nttp_args


@pytest.fixture(params=["bundle", "split"])
def generated_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> tuple[Any, NodeRegistry]:
    import importlib

    from tapeout.codegen import generate_types_code

    x_port = {"name": "x", "access": "read", "kind": "scalar", "type": "F64"}
    out = {"name": "out", "access": "write", "kind": "scalar", "type": "F64"}
    alert = {**out, "name": "alert", "kind": "event"}
    block = {**out, "name": "block", "kind": "tensor", "ndim": 1, "dims": [2]}

    n = {"name": "n", "type": "u64", "cpp_type": "std::size_t"}
    vec = {"type": "Vec", "type_args": [{"kind": "parameter", "value": "n"}]}
    matrix = {**block, **vec, "name": "x", "access": "read", "ndim": 2, "dims": [2, 3]}
    flat = {**block, **vec, "name": "flat", "dims": ["n"]}
    grid = {**block, "name": "grid", "ndim": 2, "dims": [3, 2]}

    def compute(name: str, *ports: dict[str, Any]) -> dict[str, Any]:
        return {
            "name": name,
            "cpp_type": name,
            "methods": [{"kind": "compute", "name": "run", "ports": ports}],
        }

    schema = load_registry(
        {
            "schema_version": 2,
            "types": [
                {"name": "F64", "cpp_type": "double", "kind": "builtin"},
                {"name": "F32", "cpp_type": "float", "kind": "builtin"},
                {"name": "Vec", "cpp_type": "Vec", "kind": "opaque", "nttp_params": [n]},
            ],
            "nodes": [
                compute("Sink", x_port),
                compute("Pass", x_port, out),
                compute("Emit", x_port, alert),
                compute("Split", x_port, out, alert),
                compute("Pack", x_port, block),
                compute("Pair", x_port, out, block),
                {**compute("Scale", x_port, out), "nttp_params": [n]},
                {**compute("Flatten", matrix, flat, out, grid), "nttp_params": [n]},
                {
                    **compute("Expand", x_port, {**block, "dims": ["n"]}),
                    "nttp_params": [n],
                },
            ],
        }
    )
    if request.param == "split":
        pkg = tmp_path / "_output_types_split"
        pkg.mkdir()
        (pkg / "types.py").write_text(generate_types_code(schema))
        (pkg / "nodes.py").write_text(generate_nodes_code(schema, types_module=".types"))
        (pkg / "__init__.py").write_text(generate_split_init_code(schema))
        monkeypatch.syspath_prepend(str(tmp_path))
        try:
            mod = importlib.import_module(pkg.name)
        finally:
            for suffix in ("", ".nodes", ".types"):
                sys.modules.pop(pkg.name + suffix, None)
    else:
        mod = _import_code(tmp_path, "_output_types_bundle", generate_bundle(schema))
    return mod, index_registry(schema)


def test_foreign_rewrap_reports_ambient_graph_first(
    generated_outputs: tuple[Any, NodeRegistry],
) -> None:
    from tapeout import EventRef, OutputRef, Tensor
    from tapeout.ir.nodes import TensorSpec

    mod, _ = generated_outputs
    with Graph() as foreign:
        pair = mod.Pair(mod.F64.external("x"))
        scalar, tensor = pair.out, pair.block

    missing = OutputRef(pair.node_id, "missing")
    event = EventRef(trigger=ExternalRef("x"), data=missing)
    bad_spec = TensorSpec(ref=missing, shape=tensor.shape)
    wrong_port = "unknown output port 'missing'"
    wrong_family = "does not match scalar family 'F32'"
    with foreign.namespace("invalid"):
        for wrap, message in (
            (lambda: mod.F64(missing, foreign), wrong_port),
            (lambda: mod.F64(event, foreign), wrong_port),
            (lambda: Tensor(mod.F64, foreign, spec=bad_spec), wrong_port),
            (lambda: mod.F32(scalar.ref, foreign), wrong_family),
            (lambda: Tensor(mod.F32, foreign, spec=tensor.spec), wrong_family),
        ):
            with Graph(), pytest.raises(ValueError, match="ambient"):
                wrap()
            with pytest.raises(TypeError, match=message):
                wrap()
    assert not foreign.node_state(pair.node_id).tag_set.all_tags()
    assert mod.F64(scalar.ref, foreign).value_type == scalar.value_type
    restored = Tensor(mod.F64, foreign, spec=tensor.spec)
    assert restored.element_value_type == tensor.element_value_type


def test_output_dimensions_must_be_positive(generated_outputs: tuple[Any, NodeRegistry]) -> None:
    import json

    from tapeout.prep import ValueTypeInfo, prepare_graph

    mod, registry = generated_outputs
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
def test_mixed_output_shapes(
    generated_outputs: tuple[Any, NodeRegistry], tensor_first: bool
) -> None:
    from tapeout.prep import ValueTypeInfo, prepare_graph

    mod, registry = generated_outputs
    vec6 = ValueType("Vec", (("n", StructuralScalar("u64", 6)),))
    with Graph() as g:
        matrix = mod.Vec.external_tensor("matrix", (2, 3), n=6)
        result = mod.Flatten(matrix)
        if tensor_first:
            flat, grid, scalar = result.flat, result.grid, result.out
        else:
            scalar, grid, flat = result.out, result.grid, result.flat
        assert matrix.ndim == 2 and matrix.shape == (2, 3)
        assert flat.ndim == 1 and flat.shape == (6,)
        assert grid.ndim == 2 and grid.shape == (3, 2)
        assert flat.element_value_type == vec6
        assert grid.element_value_type == scalar.value_type == ValueType.plain("F64")
        g.add_output("flat", flat)
        g.add_output("grid", grid)
        g.add_output("scalar", scalar)

    for source in (g, load_graph_json(g.to_json())):
        validated = prepare_graph(source, registry, require_contracts=True).validated
        outputs = validated.node_output_types
        assert outputs[result.node_id, "flat"] == ValueTypeInfo(vec6, (6,))
        assert outputs[result.node_id, "grid"] == ValueTypeInfo("F64", (3, 2))
        assert outputs[result.node_id, "out"] == ValueTypeInfo("F64", None)


def test_generated_output_types_before_access(generated_outputs: tuple[Any, NodeRegistry]) -> None:
    from types import MappingProxyType

    from tapeout import EventRef, OutputRef, Tensor, event_scalar, output_scalar
    from tapeout.codegen.runtime import output_tensor
    from tapeout.ir.nodes import TensorSpec
    from tapeout.prep import prepare_graph

    mod, registry = generated_outputs
    f64 = ValueType.plain("F64")
    f32 = ValueType.plain("F32")
    with Graph() as g:
        x = mod.F64.external("x")
        sink = mod.Sink(x)
        with pytest.raises(TypeError, match="unknown output port 'out'"):
            g.known_value_type(OutputRef(sink.node_id, "out"))

        y = mod.Pass(x)
        with g.namespace("invalid"), pytest.raises(TypeError, match="F32"):
            mod.F32(y.ref, g)
        assert not g.node_state(y.ref.node_id).tag_set.all_tags()
        assert g.known_value_type(y.ref) == f64
        assert mod.F64(y.ref, g).value_type == f64
        assert mod.Pass(x).ref == y.ref

        z = mod.Pass(y)
        with pytest.raises(TypeError, match="F32"):
            output_scalar(g, z.ref.node_id, "out", mod.F32, value_type=f32)
        assert g.known_value_type(z.ref) == f64
        assert output_scalar(g, z.ref.node_id, "out", mod.F64).value_type == f64
        assert mod.Pass(y).ref == z.ref

        ev = mod.Emit(x)
        ev_id = ev.ref.data.node_id
        with pytest.raises(TypeError, match="F32"):
            event_scalar(g, ev_id, "alert", mod.F32, value_type=f32)
        assert g.known_value_type(ev.ref) == f64
        assert event_scalar(g, ev_id, "alert", mod.F64).ref == ev.ref
        assert mod.Emit(x).ref == ev.ref

        t = mod.Pack(x)
        with g.namespace("invalid"), pytest.raises(TypeError, match="F32"):
            Tensor(mod.F32, g, spec=t.spec)
        assert not g.node_state(t.ref.node_id).tag_set.all_tags()
        assert g.known_value_type(t.ref) == f64
        assert Tensor(mod.F64, g, spec=t.spec).element_value_type == f64
        assert mod.Pack(x).ref == t.ref

        u = mod.Pack(y)
        with pytest.raises(TypeError, match="F32"):
            output_tensor(g, u.ref.node_id, "block", mod.F32, (2,), element_value_type=f32)
        assert g.known_value_type(u.ref) == f64
        assert output_tensor(g, u.ref.node_id, "block", mod.F64, (2,)).element_value_type == f64
        assert mod.Pack(y).ref == u.ref

        parts = mod.Split(x)
        nid = parts.node_id
        with pytest.raises(TypeError, match="F32"):
            mod.F32(OutputRef(nid, "out"), g)
        with pytest.raises(TypeError, match="F32"):
            event_scalar(g, nid, "alert", mod.F32, value_type=f32)
        call = g.nodes[nid]
        assert isinstance(call, NodeCall)
        # A bad declaration must neither add an earlier port nor change a later one.
        for bad in (
            {"out": f64, "alert": f32},
            {"extra": f32, "out": f64, "alert": f32},
            {"out": f64},
        ):
            with pytest.raises(TypeError, match="conflicting concrete output types"):
                g._add_generated_call(call, MappingProxyType(bad))
        with pytest.raises(TypeError, match="unknown output port 'extra'"):
            mod.F32(OutputRef(nid, "extra"), g)
        assert mod.Split(x).node_id == nid
        assert parts.out.value_type == parts.alert.value_type == f64

        pair = mod.Pair(x)
        spec = TensorSpec(ref=OutputRef(pair.node_id, "block"), shape=(2,))
        with pytest.raises(TypeError, match="F32"):
            Tensor(mod.F32, g, spec=spec)
        assert pair.block.spec == spec
        assert pair.block.element_value_type == f64

        scaled = mod.Scale(x=x, n=3)
        with pytest.raises(TypeError, match="F32"):
            mod.F32(scaled.ref, g)
        with pytest.raises(TypeError, match="unknown output port 'x'"):
            mod.F64(OutputRef(scaled.ref.node_id, "x"), g)
        assert mod.Scale(x=x, n=3).ref == scaled.ref
        clock = mod.F32.external("clock")
        linked = EventRef(trigger=ExternalRef("clock"), data=scaled.ref)
        assert mod.F64(linked, g).value_type == f64
        with pytest.raises(TypeError, match="F32"):
            mod.F32(linked, g)
        g.add_output("scaled", scaled.trigger_like(clock))
        g.add_output("z", z)
        g.add_output("alert", ev)
        g.add_output("t", t)
        g.add_output("u", u)
        g.add_output("part", parts.alert)
        g.add_output("block", pair.block)

    live = prepare_graph(g, registry, require_contracts=True)
    wire = prepare_graph(load_graph_json(g.to_json()), registry, require_contracts=True)
    assert live.validated.node_output_types == wire.validated.node_output_types
    assert live.validated.resolved_nttp_args == wire.validated.resolved_nttp_args


def test_output_scalar_and_event_scalar_recover_specialized_value_types(tmp_path: Path) -> None:
    """output_scalar and event_scalar preserve ValueType for single- and multi-output nodes."""
    from tapeout.ir.refs import OutputRef
    from tapeout.prep import load_registry as load_prep_registry
    from tapeout.prep import prepare_graph
    from tapeout.types.scalar import event_scalar, output_scalar

    raw: dict[str, Any] = {
        "schema_version": 2,
        "types": [
            {"name": "F64", "cpp_type": "double", "kind": "builtin"},
            {
                "name": "Vec",
                "cpp_type": "app::Vec",
                "cpp_header": "vec.hpp",
                "kind": "opaque",
                "nttp_params": [
                    {
                        "name": "n",
                        "cpp_type": "std::size_t",
                        "type": "u64",
                    }
                ],
            },
        ],
        "nodes": [
            {
                "name": "FillVec",
                "cpp_type": "app::FillVec",
                "cpp_header": "vec.hpp",
                "has_state": False,
                "nttp_params": [
                    {
                        "name": "n",
                        "cpp_type": "std::size_t",
                        "type": "u64",
                        "source": "explicit",
                    }
                ],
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
                                "kind": "scalar",
                                "type": "Vec",
                                "type_args": [{"kind": "parameter", "value": "n"}],
                            },
                        ],
                    }
                ],
            },
            {
                "name": "EmitVec",
                "cpp_type": "app::EmitVec",
                "cpp_header": "vec.hpp",
                "has_state": False,
                "nttp_params": [
                    {
                        "name": "n",
                        "cpp_type": "std::size_t",
                        "type": "u64",
                        "source": "explicit",
                    }
                ],
                "methods": [
                    {
                        "kind": "compute",
                        "name": "compute",
                        "static": True,
                        "ports": [
                            {"name": "x", "access": "read", "kind": "scalar", "type": "F64"},
                            {
                                "name": "ev",
                                "access": "write",
                                "kind": "event",
                                "type": "Vec",
                                "type_args": [{"kind": "parameter", "value": "n"}],
                            },
                        ],
                    }
                ],
            },
            {
                "name": "SplitVec",
                "cpp_type": "app::SplitVec",
                "cpp_header": "vec.hpp",
                "has_state": False,
                "nttp_params": [
                    {
                        "name": "n",
                        "cpp_type": "std::size_t",
                        "type": "u64",
                        "source": "explicit",
                    }
                ],
                "methods": [
                    {
                        "kind": "compute",
                        "name": "compute",
                        "static": True,
                        "ports": [
                            {"name": "x", "access": "read", "kind": "scalar", "type": "F64"},
                            {
                                "name": "val",
                                "access": "write",
                                "kind": "scalar",
                                "type": "Vec",
                                "type_args": [{"kind": "parameter", "value": "n"}],
                            },
                            {
                                "name": "ev",
                                "access": "write",
                                "kind": "event",
                                "type": "Vec",
                                "type_args": [{"kind": "parameter", "value": "n"}],
                            },
                        ],
                    }
                ],
            },
            {
                "name": "RollingVector",
                "cpp_type": "app::RollingVector",
                "cpp_header": "vec.hpp",
                "has_state": True,
                "nttp_params": [
                    {
                        "name": "n",
                        "cpp_type": "std::size_t",
                        "type": "u64",
                        "source": "inferred",
                    },
                    {
                        "name": "window",
                        "cpp_type": "std::size_t",
                        "type": "u64",
                        "source": "explicit",
                    },
                ],
                "methods": [
                    {
                        "kind": "compute",
                        "name": "compute",
                        "static": False,
                        "ports": [
                            {
                                "name": "x",
                                "access": "read",
                                "kind": "scalar",
                                "type": "Vec",
                                "type_args": [{"kind": "parameter", "value": "n"}],
                            },
                            {
                                "name": "out",
                                "access": "write",
                                "kind": "scalar",
                                "type": "Vec",
                                "type_args": [{"kind": "parameter", "value": "n"}],
                            },
                        ],
                    }
                ],
            },
            {
                "name": "OnVecEvent",
                "cpp_type": "app::OnVecEvent",
                "cpp_header": "vec.hpp",
                "has_state": False,
                "nttp_params": [
                    {
                        "name": "n",
                        "cpp_type": "std::size_t",
                        "type": "u64",
                        "source": "inferred",
                    }
                ],
                "methods": [
                    {
                        "kind": "event",
                        "name": "on_ev",
                        "static": True,
                        "ports": [
                            {
                                "name": "ev",
                                "access": "read",
                                "kind": "event_payload",
                                "type": "Vec",
                                "type_args": [{"kind": "parameter", "value": "n"}],
                            },
                            {
                                "name": "out",
                                "access": "write",
                                "kind": "scalar",
                                "type": "Vec",
                                "type_args": [{"kind": "parameter", "value": "n"}],
                            },
                        ],
                    }
                ],
            },
        ],
    }
    mod = _import_code(tmp_path, "rewrap_vec_bundle", generate_bundle(raw))
    prep_reg = load_prep_registry(raw)

    with Graph() as g:
        x = mod.F64.external("x")

        # 1. Single-output scalar producer
        v = mod.FillVec(x=x, n=32)
        assert isinstance(v.ref, OutputRef)
        w = output_scalar(g, v.ref.node_id, v.ref.port, mod.Vec)
        assert (
            w.value_type == v.value_type == ValueType("Vec", (("n", StructuralScalar("u64", 32)),))
        )
        r_direct = mod.RollingVector(x=v, window=5)
        r_rewrap = mod.RollingVector(x=w, window=5)
        assert r_rewrap.ref == r_direct.ref
        assert r_rewrap.value_type == w.value_type

        # 2. Single-output event producer
        ev = mod.EmitVec(x=x, n=16)
        assert isinstance(ev.ref.data, OutputRef)
        ev_w = event_scalar(g, ev.ref.data.node_id, ev.ref.data.port, mod.Vec)
        assert (
            ev_w.value_type
            == ev.value_type
            == ValueType("Vec", (("n", StructuralScalar("u64", 16)),))
        )
        o_direct = mod.OnVecEvent(ev=ev)
        o_rewrap = mod.OnVecEvent(ev=ev_w)
        assert o_rewrap.ref == o_direct.ref

        # 3. Multi-output producer (both scalar and event ports recorded)
        sp = mod.SplitVec(x=x, n=8)
        sp_val = output_scalar(g, sp.node_id, "val", mod.Vec)
        sp_ev = event_scalar(g, sp.node_id, "ev", mod.Vec)
        assert (
            sp_val.value_type
            == sp.val.value_type
            == ValueType("Vec", (("n", StructuralScalar("u64", 8)),))
        )
        assert (
            sp_ev.value_type
            == sp.ev.value_type
            == ValueType("Vec", (("n", StructuralScalar("u64", 8)),))
        )
        assert (
            mod.RollingVector(x=sp_val, window=3).ref == mod.RollingVector(x=sp.val, window=3).ref
        )
        assert mod.OnVecEvent(ev=sp_ev).ref == mod.OnVecEvent(ev=sp.ev).ref

        # Family mismatch on rewrap raises TypeError immediately.
        with pytest.raises(TypeError, match="does not match scalar family 'F64'"):
            output_scalar(g, v.ref.node_id, v.ref.port, mod.F64)
        with pytest.raises(TypeError, match="does not match scalar family 'F64'"):
            event_scalar(g, ev.ref.data.node_id, ev.ref.data.port, mod.F64)

        g.add_output("r", r_rewrap)
        g.add_output("o", o_rewrap)
        g.add_output("sp_r", mod.RollingVector(x=sp_val, window=3))
        g.add_output("sp_o", mod.OnVecEvent(ev=sp_ev))

    p_live = prepare_graph(g, prep_reg)
    p_wire = prepare_graph(load_graph_json(g.to_json()), prep_reg)
    assert p_live.validated.resolved_nttp_args == p_wire.validated.resolved_nttp_args


def test_ordinary_tensor_reads_strip_linked_triggers(tmp_path: Path) -> None:
    """Ordinary tensor inputs strip linked triggers while event ports remain triggered."""
    from tapeout.ir.nodes import TensorSpec
    from tapeout.ir.refs import OutputRef
    from tapeout.prep import load_registry as load_prep_registry
    from tapeout.prep import prepare_graph

    raw: dict[str, Any] = {
        "schema_version": 2,
        "types": [{"name": "F64", "cpp_type": "double", "kind": "builtin"}],
        "nodes": [
            {
                "name": "Reduce",
                "cpp_type": "app::Reduce",
                "cpp_header": "ops.hpp",
                "has_state": False,
                "methods": [
                    {
                        "kind": "compute",
                        "name": "compute",
                        "static": True,
                        "ports": [
                            {
                                "name": "t",
                                "access": "read",
                                "kind": "tensor",
                                "type": "F64",
                                "ndim": 1,
                            },
                            {"name": "out", "access": "write", "kind": "scalar", "type": "F64"},
                        ],
                    }
                ],
            },
            {
                "name": "OnScalarEvent",
                "cpp_type": "app::OnScalarEvent",
                "cpp_header": "ops.hpp",
                "has_state": False,
                "methods": [
                    {
                        "kind": "event",
                        "name": "on_ev",
                        "static": True,
                        "ports": [
                            {
                                "name": "ev",
                                "access": "read",
                                "kind": "event_payload",
                                "type": "F64",
                            },
                            {"name": "out", "access": "write", "kind": "scalar", "type": "F64"},
                        ],
                    }
                ],
            },
        ],
    }
    mod = _import_code(tmp_path, "tensor_strip_trigger_bundle", generate_bundle(raw))
    prep_reg = load_prep_registry(raw)

    with Graph() as g:
        t = mod.F64.external_tensor("t", (4,))
        x = mod.F64.external("x")
        clock = mod.F64.external("clock")

        r_plain = mod.Reduce(t=t)
        r_trig = mod.Reduce(t=t.trigger_like(clock))
        assert r_plain.ref == r_trig.ref
        assert isinstance(r_plain.ref, OutputRef)
        reduce_node = g.nodes[r_plain.ref.node_id]
        assert isinstance(reduce_node, NodeCall)
        assert reduce_node.tensor_inputs == (("t", TensorSpec(ref=ExternalRef("t"), shape=(4,))),)

        # Event ports still preserve distinct linked triggers.
        ev_plain = mod.OnScalarEvent(ev=x)
        ev_clock = mod.OnScalarEvent(ev=x.trigger_like(clock))
        assert ev_plain.ref != ev_clock.ref

    # Separate graphs with plain vs trigger_like ordinary tensor read prepare identically
    # and never introduce a trigger dependency on `clock`.
    with Graph() as g_plain:
        t_p = mod.F64.external_tensor("t", (4,))
        mod.F64.external("clock")
        g_plain.add_output("out", mod.Reduce(t=t_p))

    with Graph() as g_trig:
        t_t = mod.F64.external_tensor("t", (4,))
        clk_t = mod.F64.external("clock")
        g_trig.add_output("out", mod.Reduce(t=t_t.trigger_like(clk_t)))

    prep_plain = prepare_graph(g_plain, prep_reg)
    prep_trig = prepare_graph(g_trig, prep_reg)
    assert prep_plain.call_deps == prep_trig.call_deps
    assert prep_plain.access_table == prep_trig.access_table
    assert ExternalRef("clock") not in prep_trig.external_events


def test_ordinary_views_normalize_triggers_while_preserving_event_ports(
    tmp_path: Path,
) -> None:
    """Indexed/sliced/transposed/reshaped reads drop clock triggers without breaking events."""
    from tapeout.ir.nodes import TensorSpec
    from tapeout.ir.refs import EventRef
    from tapeout.prep import load_registry as load_prep_registry
    from tapeout.prep import prepare_graph

    raw: dict[str, Any] = {
        "schema_version": 2,
        "types": [{"name": "F64", "cpp_type": "double", "kind": "builtin"}],
        "nodes": [
            {
                "name": "Add",
                "cpp_type": "app::Add",
                "cpp_header": "ops.hpp",
                "has_state": False,
                "methods": [
                    {
                        "kind": "compute",
                        "name": "compute",
                        "static": True,
                        "ports": [
                            {"name": "a", "access": "read", "kind": "scalar", "type": "F64"},
                            {"name": "b", "access": "read", "kind": "scalar", "type": "F64"},
                            {"name": "out", "access": "write", "kind": "scalar", "type": "F64"},
                        ],
                    }
                ],
            },
            {
                "name": "Reduce",
                "cpp_type": "app::Reduce",
                "cpp_header": "ops.hpp",
                "has_state": False,
                "methods": [
                    {
                        "kind": "compute",
                        "name": "compute",
                        "static": True,
                        "ports": [
                            {
                                "name": "t",
                                "access": "read",
                                "kind": "tensor",
                                "type": "F64",
                                "ndim": 1,
                            },
                            {"name": "out", "access": "write", "kind": "scalar", "type": "F64"},
                        ],
                    }
                ],
            },
            {
                "name": "OnScalarEvent",
                "cpp_type": "app::OnScalarEvent",
                "cpp_header": "ops.hpp",
                "has_state": False,
                "methods": [
                    {
                        "kind": "event",
                        "name": "on_ev",
                        "static": True,
                        "ports": [
                            {
                                "name": "ev",
                                "access": "read",
                                "kind": "event_payload",
                                "type": "F64",
                            },
                            {"name": "out", "access": "write", "kind": "scalar", "type": "F64"},
                        ],
                    }
                ],
            },
        ],
    }
    mod = _import_code(tmp_path, "view_trigger_norm_bundle", generate_bundle(raw))
    prep_reg = load_prep_registry(raw)

    # 1. Deduplication across indexing, slicing, reshape, and transpose views.
    with Graph():
        t = mod.F64.external_tensor("t", (4,))
        x = mod.F64.external("x")
        clock = mod.F64.external("clock")

        a1 = mod.Add(a=t[0], b=x)
        a2 = mod.Add(a=t[0].trigger_like(clock), b=x)
        a3 = mod.Add(a=t.trigger_like(clock)[0], b=x)
        assert a1.ref == a2.ref == a3.ref

        s1 = mod.Reduce(t=t[:])
        s2 = mod.Reduce(t=t[:].trigger_like(clock))
        s3 = mod.Reduce(t=t.trigger_like(clock)[:])
        assert s1.ref == s2.ref == s3.ref

        rs1 = mod.Reduce(t=t.reshape(4))
        rs2 = mod.Reduce(t=t.trigger_like(clock).reshape(4))
        assert rs1.ref == rs2.ref

        tr1 = mod.Reduce(t=t.reshape(2, 2).T.reshape(4))
        tr2 = mod.Reduce(t=t.trigger_like(clock).reshape(2, 2).trigger_like(clock).T.reshape(4))
        assert tr1.ref == tr2.ref

    # 2. Prepared graphs for t[0], t[0].trigger_like(clock), and t.trigger_like(clock)[0]
    #    are identical and carry no `clock` marker or dependency.
    preps_idx = []
    for variant in ("plain", "outer", "inner"):
        with Graph() as g_idx:
            t_i = mod.F64.external_tensor("t", (4,))
            x_i = mod.F64.external("x")
            clk_i = mod.F64.external("clock")
            if variant == "plain":
                out_i = mod.Add(a=t_i[0], b=x_i)
            elif variant == "outer":
                out_i = mod.Add(a=t_i[0].trigger_like(clk_i), b=x_i)
            else:
                out_i = mod.Add(a=t_i.trigger_like(clk_i)[0], b=x_i)
            g_idx.add_output("out", out_i)
        p = prepare_graph(g_idx, prep_reg)
        assert ExternalRef("clock") not in p.external_events
        preps_idx.append(p)
    assert preps_idx[0].call_deps == preps_idx[1].call_deps == preps_idx[2].call_deps
    assert preps_idx[0].access_table == preps_idx[1].access_table == preps_idx[2].access_table

    # Same check for t[:], t[:].trigger_like(clock), and t.trigger_like(clock)[:].
    preps_sl = []
    for variant in ("plain", "outer", "inner"):
        with Graph() as g_sl:
            t_s = mod.F64.external_tensor("t", (4,))
            clk_s = mod.F64.external("clock")
            if variant == "plain":
                out_s = mod.Reduce(t=t_s[:])
            elif variant == "outer":
                out_s = mod.Reduce(t=t_s[:].trigger_like(clk_s))
            else:
                out_s = mod.Reduce(t=t_s.trigger_like(clk_s)[:])
            g_sl.add_output("out", out_s)
        p = prepare_graph(g_sl, prep_reg)
        assert ExternalRef("clock") not in p.external_events
        preps_sl.append(p)
    assert preps_sl[0].call_deps == preps_sl[1].call_deps == preps_sl[2].call_deps
    assert preps_sl[0].access_table == preps_sl[1].access_table == preps_sl[2].access_table

    # 3. Explicit event ports still preserve the `clock` trigger.
    with Graph() as g_ev:
        t_e = mod.F64.external_tensor("t", (4,))
        clk_e = mod.F64.external("clock")
        g_ev.add_output("out", mod.OnScalarEvent(ev=t_e[0].trigger_like(clk_e)))
    prep_ev = prepare_graph(g_ev, prep_reg)
    assert ExternalRef("clock") in prep_ev.external_events

    # 4. Raw IR must already have projected the ordinary tensor to data.
    with pytest.raises(TypeError, match="TensorSpec.ref requires an Endpoint"):
        TensorSpec(EventRef(ExternalRef("clock"), ExternalRef("t")), (4,))  # type: ignore[arg-type]


def test_direct_scalar_rewrap_and_conflicting_explicit_type_rejection(tmp_path: Path) -> None:
    """Direct constructors recover known concrete types and conflicting rewraps never overwrite."""
    from tapeout import Tensor
    from tapeout.codegen.runtime import output_tensor
    from tapeout.ir.refs import OutputRef
    from tapeout.prep import load_registry as load_prep_registry
    from tapeout.prep import prepare_graph
    from tapeout.types.scalar import event_scalar, output_scalar

    raw: dict[str, Any] = {
        "schema_version": 2,
        "types": [
            {"name": "F64", "cpp_type": "double", "kind": "builtin"},
            {
                "name": "Vec",
                "cpp_type": "app::Vec",
                "cpp_header": "vec.hpp",
                "kind": "opaque",
                "nttp_params": [
                    {
                        "name": "n",
                        "cpp_type": "std::size_t",
                        "type": "u64",
                    }
                ],
            },
        ],
        "nodes": [
            {
                "name": "FillVec",
                "cpp_type": "app::FillVec",
                "cpp_header": "vec.hpp",
                "has_state": False,
                "nttp_params": [
                    {
                        "name": "n",
                        "cpp_type": "std::size_t",
                        "type": "u64",
                        "source": "explicit",
                    }
                ],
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
                                "kind": "scalar",
                                "type": "Vec",
                                "type_args": [{"kind": "parameter", "value": "n"}],
                            },
                        ],
                    }
                ],
            },
            {
                "name": "EmitVec",
                "cpp_type": "app::EmitVec",
                "cpp_header": "vec.hpp",
                "has_state": False,
                "nttp_params": [
                    {
                        "name": "n",
                        "cpp_type": "std::size_t",
                        "type": "u64",
                        "source": "explicit",
                    }
                ],
                "methods": [
                    {
                        "kind": "compute",
                        "name": "compute",
                        "static": True,
                        "ports": [
                            {"name": "x", "access": "read", "kind": "scalar", "type": "F64"},
                            {
                                "name": "ev",
                                "access": "write",
                                "kind": "event",
                                "type": "Vec",
                                "type_args": [{"kind": "parameter", "value": "n"}],
                            },
                        ],
                    }
                ],
            },
            {
                "name": "RollingVector",
                "cpp_type": "app::RollingVector",
                "cpp_header": "vec.hpp",
                "has_state": True,
                "nttp_params": [
                    {
                        "name": "n",
                        "cpp_type": "std::size_t",
                        "type": "u64",
                        "source": "inferred",
                    },
                    {
                        "name": "window",
                        "cpp_type": "std::size_t",
                        "type": "u64",
                        "source": "explicit",
                    },
                ],
                "methods": [
                    {
                        "kind": "compute",
                        "name": "compute",
                        "static": False,
                        "ports": [
                            {
                                "name": "x",
                                "access": "read",
                                "kind": "scalar",
                                "type": "Vec",
                                "type_args": [{"kind": "parameter", "value": "n"}],
                            },
                            {
                                "name": "out",
                                "access": "write",
                                "kind": "scalar",
                                "type": "Vec",
                                "type_args": [{"kind": "parameter", "value": "n"}],
                            },
                        ],
                    }
                ],
            },
            {
                "name": "PassVecTensor",
                "cpp_type": "app::PassVecTensor",
                "cpp_header": "vec.hpp",
                "has_state": False,
                "nttp_params": [
                    {
                        "name": "n",
                        "cpp_type": "std::size_t",
                        "type": "u64",
                        "source": "inferred",
                    },
                    {
                        "name": "len",
                        "cpp_type": "std::size_t",
                        "type": "u64",
                        "source": "inferred",
                    },
                ],
                "methods": [
                    {
                        "kind": "compute",
                        "name": "compute",
                        "static": True,
                        "ports": [
                            {
                                "name": "x",
                                "access": "read",
                                "kind": "tensor",
                                "type": "Vec",
                                "type_args": [{"kind": "parameter", "value": "n"}],
                                "ndim": 1,
                                "dims": ["len"],
                            },
                            {
                                "name": "out",
                                "access": "write",
                                "kind": "tensor",
                                "type": "Vec",
                                "type_args": [{"kind": "parameter", "value": "n"}],
                                "ndim": 1,
                                "dims": ["len"],
                            },
                        ],
                    }
                ],
            },
        ],
    }
    mod = _import_code(tmp_path, "rewrap_immutable_bundle", generate_bundle(raw))
    prep_reg = load_prep_registry(raw)
    vec3 = ValueType("Vec", (("n", StructuralScalar("u64", 3)),))
    vec5 = ValueType("Vec", (("n", StructuralScalar("u64", 5)),))

    with Graph() as g:
        x = mod.F64.external("x")

        # 1. Direct external construction preserves Vec<3> and rejects Vec<5> / wrong family.
        v_ext = mod.Vec.external("v", n=3)
        restored_ext = mod.Vec(v_ext.ref, g)
        assert restored_ext.value_type == vec3
        assert mod.Vec(ExternalRef("v"), g).value_type == vec3
        assert (
            mod.RollingVector(x=restored_ext, window=4).ref
            == mod.RollingVector(x=v_ext, window=4).ref
        )
        with pytest.raises(TypeError, match="does not match backing graph type"):
            mod.Vec(v_ext.ref, g, value_type=vec5)
        with pytest.raises(TypeError, match="does not match scalar family 'F64'"):
            mod.F64(v_ext.ref, g)

        # 2. Direct output construction preserves Vec<3>; conflicting Vec<5> rewrap fails
        #    without overwriting the recorded type, so a subsequent Vec<3> rewrap succeeds.
        v_out = mod.FillVec(x=x, n=3)
        assert isinstance(v_out.ref, OutputRef)
        restored_out = mod.Vec(v_out.ref, g)
        assert restored_out.value_type == vec3
        assert (
            mod.RollingVector(x=restored_out, window=4).ref
            == mod.RollingVector(x=v_out, window=4).ref
        )
        with pytest.raises(TypeError, match="does not match backing graph type"):
            output_scalar(g, v_out.ref.node_id, v_out.ref.port, mod.Vec, value_type=vec5)
        with pytest.raises(TypeError, match="does not match backing graph type"):
            mod.Vec(v_out.ref, g, value_type=vec5)
        # Subsequent ordinary and explicit Vec<3> rewraps still see Vec<3>.
        assert output_scalar(g, v_out.ref.node_id, v_out.ref.port, mod.Vec).value_type == vec3
        assert (
            output_scalar(
                g, v_out.ref.node_id, v_out.ref.port, mod.Vec, value_type=vec3
            ).value_type
            == vec3
        )
        assert mod.Vec(v_out.ref, g).value_type == vec3

        # 3. Event output also rejects conflicting Vec<5> without corrupting Vec<3>.
        ev_out = mod.EmitVec(x=x, n=3)
        assert isinstance(ev_out.ref.data, OutputRef)
        with pytest.raises(TypeError, match="does not match backing graph type"):
            event_scalar(
                g, ev_out.ref.data.node_id, ev_out.ref.data.port, mod.Vec, value_type=vec5
            )
        assert (
            event_scalar(g, ev_out.ref.data.node_id, ev_out.ref.data.port, mod.Vec).value_type
            == vec3
        )

        # 4. output_tensor preserves known Vec<3> when element_value_type is omitted and rejects
        #    conflicting Vec<5> without overwriting.
        vt_in = mod.Vec.external_tensor("vt", (2,), n=3)
        vt_out = mod.PassVecTensor(x=vt_in)
        assert isinstance(vt_out.ref, OutputRef)
        with pytest.raises(TypeError, match="does not match backing graph type"):
            output_tensor(
                g, vt_out.ref.node_id, vt_out.ref.port, mod.Vec, (2,), element_value_type=vec5
            )
        with pytest.raises(TypeError, match="does not match backing graph type"):
            Tensor(mod.Vec, g, spec=vt_out.spec, element_value_type=vec5)
        rewrapped_t = output_tensor(g, vt_out.ref.node_id, vt_out.ref.port, mod.Vec, (2,))
        assert rewrapped_t.element_value_type == vec3
        assert g.output_type(vt_out.ref.node_id, vt_out.ref.port) == vec3
        assert mod.PassVecTensor(x=vt_in).ref == vt_out.ref

        g.add_output("r_ext", mod.RollingVector(x=restored_ext, window=4))
        g.add_output("r_out", mod.RollingVector(x=restored_out, window=4))
        g.add_output("vt_out", rewrapped_t)

    p_live = prepare_graph(g, prep_reg)
    p_wire = prepare_graph(load_graph_json(g.to_json()), prep_reg)
    assert p_live.validated.resolved_nttp_args == p_wire.validated.resolved_nttp_args




