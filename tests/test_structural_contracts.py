"""Unit tests for canonical structural values, ValueType, family resolution, and contracts."""

from __future__ import annotations

from typing import Any

import pytest

from tapeout.registry import (
    F32_MAX,
    ContractMismatchError,
    GraphContracts,
    RegistryError,
    StructuralScalar,
    StructuralStruct,
    ValueType,
    build_value_type,
    coerce_structural_scalar,
    extract_node_contract,
    extract_type_contract,
    format_abi_type,
    load_registry_schema,
    resolve_node_family,
    validate_value_type,
    value_type_from_wire,
    verify_family_contracts,
)


def _matrix_and_rolling_registry(
    *, swap_matrix: bool = False, extra_node: bool = False
) -> dict[str, Any]:
    matrix_params = [
        {"name": "rows", "cpp_type": "std::size_t", "type": "u64", "bounds": {"min_inc": 1}},
        {"name": "cols", "cpp_type": "std::size_t", "type": "u64", "bounds": {"min_inc": 1}},
    ]
    if swap_matrix:
        matrix_params = list(reversed(matrix_params))

    nodes: list[dict[str, Any]] = [
        {
            "name": "RollingVector",
            "cpp_type": "RollingVector",
            "cpp_header": "nodes/rolling.hpp",
            "has_state": True,
            "doc": "Rolling vector window" if not extra_node else "Updated doc string only",
            "nttp_params": [
                {
                    "name": "n",
                    "cpp_type": "std::size_t",
                    "type": "u64",
                    "source": "inferred",
                    "bounds": {"min_inc": 1},
                },
                {
                    "name": "window",
                    "cpp_type": "std::size_t",
                    "type": "u64",
                    "source": "explicit",
                    "bounds": {"min_inc": 1},
                },
            ],
            "methods": [
                {
                    "kind": "compute",
                    "name": "compute",
                    "is_static": False,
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
            "cpp_type": "DotVec",
            "cpp_header": "nodes/rolling.hpp",
            "has_state": False,
            "nttp_params": [
                {
                    "name": "n",
                    "cpp_type": "std::size_t",
                    "type": "u64",
                    "source": "inferred",
                    "bounds": {"min_inc": 1},
                }
            ],
            "methods": [
                {
                    "kind": "compute",
                    "name": "compute",
                    "is_static": True,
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
            "name": "AggMat",
            "cpp_type": "AggMat",
            "cpp_header": "nodes/agg.hpp",
            "has_state": False,
            "nttp_params": [
                {
                    "name": "n",
                    "cpp_type": "std::size_t",
                    "type": "u64",
                    "source": "inferred",
                    "bounds": {"min_inc": 1},
                }
            ],
            "methods": [
                {
                    "kind": "compute",
                    "name": "compute",
                    "is_static": True,
                    "ports": [
                        {
                            "name": "xs",
                            "access": "read",
                            "kind": "aggregate_tensor",
                            "type": "F64",
                            "ndim": 2,
                            "dims": ["n", None],
                        },
                        {"name": "out", "access": "write", "kind": "scalar", "type": "F64"},
                    ],
                }
            ],
        },
    ]
    if extra_node:
        nodes.append(
            {
                "name": "UnrelatedNode",
                "cpp_type": "UnrelatedNode",
                "cpp_header": "nodes/unrelated.hpp",
                "has_state": False,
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
            }
        )

    return {
        "schema_version": 2,
        "types": [
            {
                "name": "F64",
                "cpp_type": "double",
                "cpp_header": "tapeout/value.hpp",
                "kind": "builtin",
            },
            {
                "name": "Vec",
                "cpp_type": "Vec",
                "cpp_header": "nodes/vec.hpp",
                "kind": "opaque",
                "nttp_params": [
                    {
                        "name": "n",
                        "cpp_type": "std::size_t",
                        "type": "u64",
                        "bounds": {"min_inc": 1},
                    }
                ],
            },
            {
                "name": "Matrix",
                "cpp_type": "Matrix",
                "cpp_header": "nodes/matrix.hpp",
                "kind": "opaque",
                "nttp_params": matrix_params,
            },
        ],
        "nodes": nodes,
    }


def test_structural_scalar_exactness_and_signed_zero() -> None:
    pos0 = StructuralScalar("f64", 0.0)
    neg0 = StructuralScalar("f64", -0.0)
    assert pos0 != neg0
    assert hash(pos0) != hash(neg0)

    f32_pos0 = StructuralScalar("f32", 0.0)
    f32_neg0 = StructuralScalar("f32", -0.0)
    assert f32_pos0 != f32_neg0
    assert f32_pos0 != pos0

    assert StructuralScalar("i64", 1) != StructuralScalar("u64", 1)
    assert StructuralScalar("u64", 1) != StructuralScalar("bool", True)

    # Exact integer-to-float boundaries
    assert coerce_structural_scalar(16777216, "f32", context="x") == StructuralScalar(
        "f32", 16777216.0
    )
    with pytest.raises(ValueError, match="cannot be represented exactly as f32"):
        coerce_structural_scalar(16777217, "f32", context="x")

    assert coerce_structural_scalar(9007199254740992, "f64", context="x") == StructuralScalar(
        "f64", 9007199254740992.0
    )
    with pytest.raises(ValueError, match="cannot be represented exactly as f64"):
        coerce_structural_scalar(9007199254740993, "f64", context="x")

    # Overflow just above F32_MAX (both signs) must fail rather than round back to F32_MAX
    with pytest.raises(ValueError, match="overflows.*f32"):
        coerce_structural_scalar(F32_MAX + 2.0**102, "f32", context="x")
    with pytest.raises(ValueError, match="overflows.*f32"):
        coerce_structural_scalar(-(F32_MAX + 2.0**102), "f32", context="x")


def test_value_type_structured_round_trip_and_abi_order() -> None:
    reg = load_registry_schema(_matrix_and_rolling_registry())
    types = reg.type_map()

    with pytest.raises(ValueError, match="bare family name"):
        ValueType.plain("Vec<32>")

    vt = build_value_type(types["Matrix"], {"rows": 3, "cols": 5})
    assert vt.family == "Matrix"
    assert vt.arg_map() == {
        "rows": StructuralScalar("u64", 3),
        "cols": StructuralScalar("u64", 5),
    }
    # ABI formatting uses family declaration order (rows, cols), even though args are stored sorted.
    assert format_abi_type(vt, types["Matrix"]) == "Matrix<3,5>"

    wire = vt.to_wire()
    assert wire == {
        "family": "Matrix",
        "args": {
            "cols": {"kind": "u64", "value": 5},
            "rows": {"kind": "u64", "value": 3},
        },
    }
    decoded = value_type_from_wire(wire)
    assert decoded == vt
    revalidated = validate_value_type(decoded, types)
    assert revalidated == vt

    # Plain type uses the exact same {family, args} wire shape; no bare string or omitted args.
    plain = ValueType.plain("F64")
    assert plain.to_wire() == {"family": "F64", "args": {}}
    assert value_type_from_wire({"family": "F64", "args": {}}) == plain
    with pytest.raises(ValueError, match="expected structured type object"):
        value_type_from_wire("F64")
    with pytest.raises(ValueError, match="missing key"):
        value_type_from_wire({"family": "F64"})


def test_structural_struct_equality_and_hashing() -> None:
    s1 = StructuralStruct((("b", StructuralScalar("f32", -0.0)), ("a", StructuralScalar("u64", 2))))
    s2 = StructuralStruct((("a", StructuralScalar("u64", 2)), ("b", StructuralScalar("f32", -0.0))))
    s3 = StructuralStruct((("a", StructuralScalar("u64", 2)), ("b", StructuralScalar("f32", 0.0))))
    assert s1 == s2
    assert hash(s1) == hash(s2)
    assert s1 != s3


def test_resolve_node_family_unification_and_aggregate_dims() -> None:
    reg = load_registry_schema(_matrix_and_rolling_registry())
    types = reg.type_map()
    nodes = {n.name: n for n in reg.nodes}

    vec32 = build_value_type(types["Vec"], {"n": 32})
    vec16 = build_value_type(types["Vec"], {"n": 16})

    res = resolve_node_family(
        nodes["RollingVector"],
        {"window": 100},
        {"x": vec32},
        {},
        types,
    )
    assert res.nttp_args == {
        "n": StructuralScalar("u64", 32),
        "window": StructuralScalar("u64", 100),
    }
    assert res.port_types["out"] == vec32

    with pytest.raises(ValueError, match="conflicting bindings for template parameter 'n'"):
        resolve_node_family(nodes["DotVec"], {}, {"a": vec32, "b": vec16}, {}, types)

    # Aggregate tensor dims=["n", None]: (3, 2) + (3, 5) passes; (3, 2) + (5, 2) fails.
    ok = resolve_node_family(
        nodes["AggMat"],
        {},
        {},
        {},
        types,
        aggregate_input_types={"xs": [ValueType.plain("F64"), ValueType.plain("F64")]},
        aggregate_input_shapes={"xs": [(3, 2), (3, 5)]},
    )
    assert ok.nttp_args == {"n": StructuralScalar("u64", 3)}

    with pytest.raises(ValueError, match="conflicting bindings for template parameter 'n'"):
        resolve_node_family(
            nodes["AggMat"],
            {},
            {},
            {},
            types,
            aggregate_input_types={"xs": [ValueType.plain("F64"), ValueType.plain("F64")]},
            aggregate_input_shapes={"xs": [(3, 2), (5, 2)]},
        )


def test_contract_verification_catches_reordered_params_and_ignores_unrelated_additions() -> None:
    old_reg = load_registry_schema(_matrix_and_rolling_registry(swap_matrix=False))
    new_reg_reordered = load_registry_schema(_matrix_and_rolling_registry(swap_matrix=True))
    new_reg_extended = load_registry_schema(
        _matrix_and_rolling_registry(swap_matrix=False, extra_node=True)
    )

    contracts = GraphContracts(
        types={t.name: extract_type_contract(t) for t in old_reg.types},
        nodes={n.name: extract_node_contract(n) for n in old_reg.nodes},
    )
    # Round-trip through wire dict
    assert GraphContracts.from_wire(contracts.to_wire()) == contracts

    # Unrelated node addition + doc change must NOT invalidate existing contracts
    verify_family_contracts(
        contracts,
        new_reg_extended,
        used_types={"F64", "Vec", "Matrix"},
        used_nodes={"RollingVector"},
    )

    # Swapped Matrix<Rows, Cols> -> Matrix<Cols, Rows> MUST fail with actionable diagnostic
    with pytest.raises(ContractMismatchError) as exc_info:
        verify_family_contracts(
            contracts,
            new_reg_reordered,
            used_types={"Matrix"},
            used_nodes=set(),
        )
    msg = str(exc_info.value)
    assert "Template contract mismatch: value family 'Matrix'" in msg
    assert "nttp_params[0].name: expected 'rows', found 'cols'" in msg
    assert "nttp_params[1]" not in msg
    assert "regenerate Python bindings" in msg


def test_contract_reports_first_changed_field_even_when_other_declarations_drift() -> None:
    raw = _matrix_and_rolling_registry()
    rolling = load_registry_schema(raw).nodes[0]
    contracts = GraphContracts(nodes={rolling.name: extract_node_contract(rolling)})
    raw["nodes"][0]["always_live"] = True
    raw["nodes"][0]["methods"][0]["name"] = "run"
    updated = load_registry_schema(raw)

    with pytest.raises(ContractMismatchError) as exc_info:
        verify_family_contracts(contracts, updated, used_types=(), used_nodes=(rolling.name,))
    msg = str(exc_info.value)
    assert "node family 'RollingVector'" in msg
    assert "always_live: expected False, found True" in msg
    assert "methods" not in msg


def test_registry_schema_rejects_lossy_integer_literal_type_arg() -> None:
    payload = {
        "schema_version": 2,
        "types": [
            {
                "name": "ScaledF32",
                "cpp_type": "ScaledF32",
                "kind": "opaque",
                "nttp_params": [{"name": "k", "cpp_type": "float", "type": "f32"}],
            }
        ],
        "nodes": [
            {
                "name": "UseBadLit",
                "cpp_type": "UseBadLit",
                "has_state": False,
                "methods": [
                    {
                        "kind": "compute",
                        "name": "compute",
                        "is_static": True,
                        "ports": [
                            {
                                "name": "x",
                                "access": "read",
                                "kind": "scalar",
                                "type": "ScaledF32",
                                "type_args": [
                                    {"kind": "literal", "value": {"kind": "f32", "value": 16777217}}
                                ],
                            }
                        ],
                    }
                ],
            }
        ],
    }
    with pytest.raises(RegistryError, match="cannot be represented exactly as f32"):
        load_registry_schema(payload)


def test_dataclass_as_dict_helper_cannot_override_declared_fields() -> None:
    """extract_struct_fields reads declared dataclass fields directly, ignoring as_dict()."""
    from dataclasses import dataclass

    from tapeout.registry import coerce_structural_value, extract_struct_fields

    @dataclass(frozen=True)
    class Config:
        count: int

        def as_dict(self) -> dict[str, int]:
            return {"count": self.count + 1}

    reg = load_registry_schema(
        {
            "schema_version": 2,
            "types": [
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
                            "fields": [
                                {"name": "count", "type": "i64", "cpp_type": "std::int64_t"}
                            ],
                        }
                    ],
                }
            ],
            "nodes": [],
        }
    )
    cfg = Config(count=3)
    assert extract_struct_fields(cfg, context="test") == {"count": 3}
    vt = build_value_type(reg.type_map()["Filtered"], {"cfg": cfg})
    bound_cfg = vt.arg_map()["cfg"]
    assert bound_cfg == StructuralStruct((("count", StructuralScalar("i64", 3)),))
    coerced = coerce_structural_value(reg.type_map()["Filtered"].nttp_params[0], cfg, context="t")
    assert coerced == StructuralStruct((("count", StructuralScalar("i64", 3)),))


def test_resolve_node_family_enforces_ndim_when_dims_is_absent() -> None:
    """Rank check must fire when a tensor port sets ndim=2 without dims."""
    reg = load_registry_schema(
        {
            "schema_version": 2,
            "types": [{"name": "F64", "cpp_type": "double", "kind": "builtin"}],
            "nodes": [
                {
                    "name": "MatOnly",
                    "cpp_type": "app::MatOnly",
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
    )
    types = reg.type_map()
    node = reg.nodes[0]
    resolve_node_family(node, {}, {"x": ValueType.plain("F64")}, {"x": (3, 4)}, types)
    with pytest.raises(ValueError, match="expects rank 2"):
        resolve_node_family(node, {}, {"x": ValueType.plain("F64")}, {"x": (3,)}, types)


def test_strict_tagged_structural_wire_codec_and_mismatch_preservation() -> None:
    """Strict {kind, value} and {family, args} wire codec preserves explicit types & mismatches."""
    import json

    from tapeout.registry import extract_struct_fields, structural_value_from_wire
    from tapeout.registry._json import loads_strict_json

    # Scalar vs single-field struct named "value" have unambiguous, distinct encodings.
    scalar_u64 = StructuralScalar("u64", 3)
    struct_val = StructuralStruct((("value", StructuralScalar("u64", 3)),))
    assert scalar_u64.to_wire() == {"kind": "u64", "value": 3}
    assert struct_val.to_wire() == {
        "kind": "struct",
        "value": {"value": {"kind": "u64", "value": 3}},
    }
    assert structural_value_from_wire(scalar_u64.to_wire()) == scalar_u64
    assert structural_value_from_wire(struct_val.to_wire()) == struct_val
    assert structural_value_from_wire(scalar_u64.to_wire()) != structural_value_from_wire(
        struct_val.to_wire()
    )

    # Signed zero preserved across JSON round-trip for f32 and f64.
    for kind in ("f32", "f64"):
        neg0 = StructuralScalar(kind, -0.0)
        pos0 = StructuralScalar(kind, 0.0)
        dec_neg = structural_value_from_wire(
            loads_strict_json(json.dumps(neg0.to_wire()), context="t")
        )
        dec_pos = structural_value_from_wire(
            loads_strict_json(json.dumps(pos0.to_wire()), context="t")
        )
        assert dec_neg == neg0
        assert dec_pos == pos0
        assert dec_neg != dec_pos

    # Explicit scalar and aggregate kind mismatches STAY invalid after ValueType wire round-trip.
    reg = load_registry_schema(
        {
            "schema_version": 2,
            "types": [
                {
                    "name": "Scale",
                    "cpp_type": "app::Scale",
                    "cpp_header": "s.hpp",
                    "kind": "opaque",
                    "nttp_params": [{"name": "gain", "cpp_type": "double", "type": "f64"}],
                },
                {
                    "name": "Filtered",
                    "cpp_type": "app::Filtered",
                    "cpp_header": "s.hpp",
                    "kind": "opaque",
                    "nttp_params": [
                        {
                            "name": "cfg",
                            "cpp_type": "app::Config",
                            "cpp_header": "s.hpp",
                            "type": "struct",
                            "fields": [
                                {"name": "count", "type": "i64", "cpp_type": "std::int64_t"}
                            ],
                        }
                    ],
                },
            ],
            "nodes": [],
        }
    )
    types = reg.type_map()

    vt_scalar_bad = ValueType("Scale", (("gain", StructuralScalar("u64", 3)),))
    with pytest.raises(ValueError, match=r"expected f64, got StructuralScalar\('u64'\)"):
        validate_value_type(vt_scalar_bad, types)
    rt_scalar_bad = value_type_from_wire(vt_scalar_bad.to_wire())
    assert rt_scalar_bad == vt_scalar_bad
    with pytest.raises(ValueError, match=r"expected f64, got StructuralScalar\('u64'\)"):
        validate_value_type(rt_scalar_bad, types)

    vt_agg_bad = ValueType(
        "Filtered",
        (("cfg", StructuralStruct((("count", StructuralScalar("u64", 3)),))),),
    )
    with pytest.raises(ValueError, match=r"expected i64, got StructuralScalar\('u64'\)"):
        validate_value_type(vt_agg_bad, types)
    rt_agg_bad = value_type_from_wire(vt_agg_bad.to_wire())
    assert rt_agg_bad == vt_agg_bad
    with pytest.raises(ValueError, match=r"expected i64, got StructuralScalar\('u64'\)"):
        validate_value_type(rt_agg_bad, types)

    # StructuralScalar is never mistaken for a user dataclass by extract_struct_fields.
    with pytest.raises(ValueError, match="expected NTTP struct value"):
        extract_struct_fields(StructuralScalar("i64", 3), context="test")

    # Reject bare scalars, bare structs, legacy $kind, missing/extra keys, unknown variants,
    # wrong payload types, out-of-range ints, lossy ints, and duplicate JSON keys.
    bad_wire_values: list[Any] = [
        3,
        True,
        {"value": 3},
        {"$kind": "u64", "value": 3},
        {"kind": "u64"},
        {"value": 3},
        {"kind": "u64", "value": 3, "extra": 1},
        {"kind": "string", "value": "hi"},
        {"kind": "u64", "value": -1},
        {"kind": "u64", "value": 1 << 64},
        {"kind": "i64", "value": True},
        {"kind": "i64", "value": 1.5},
        {"kind": "bool", "value": 1},
        {"kind": "f64", "value": (1 << 53) + 1},
        {"kind": "f32", "value": (1 << 24) + 1},
        {"kind": "struct", "value": {}},
        {"kind": "struct", "value": 3},
        {"kind": "struct", "value": {"x": 3}},
        {
            "kind": "struct",
            "value": {"nested": {"kind": "struct", "value": {"a": {"kind": "i64", "value": 1}}}},
        },
    ]
    for bad in bad_wire_values:
        with pytest.raises(ValueError):
            structural_value_from_wire(bad, context="bad")

    with pytest.raises(ValueError, match="duplicate JSON object key"):
        loads_strict_json('{"kind":"u64","kind":"i64","value":3}', context="dup")

    for bad_vt in (
        "F64",
        {"family": "F64"},
        {"family": "F64", "args": {}, "extra": 1},
        {"family": "Scale", "args": {"gain": 3.0}},
        {"family": "F64", "args": []},
    ):
        with pytest.raises(ValueError):
            value_type_from_wire(bad_vt, context="bad_vt")


def test_float_allowed_values_normalizes_exact_ints_and_rejects_lossy_ints() -> None:
    """Float bounds allowed_values=[1] retains (1.0,), accepts 1 & 1.0, rejects lossy ints."""
    from tapeout.registry import RegistryError, coerce_structural_scalar
    from tapeout.registry.schema import ParamBounds

    reg = load_registry_schema(
        {
            "schema_version": 2,
            "types": [{"name": "F64", "cpp_type": "double", "kind": "builtin"}],
            "nodes": [
                {
                    "name": "Gain64",
                    "cpp_type": "app::Gain64",
                    "has_state": False,
                    "nttp_params": [
                        {
                            "name": "g",
                            "cpp_type": "double",
                            "type": "f64",
                            "bounds": {"allowed_values": [1, 2.5]},
                        },
                        {
                            "name": "g32",
                            "cpp_type": "float",
                            "type": "f32",
                            "bounds": {"allowed_values": [1]},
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
                }
            ],
        }
    )
    node = reg.nodes[0]
    g_bounds = node.nttp_params[0].bounds
    assert g_bounds is not None and g_bounds.allowed_values == (1.0, 2.5)
    assert all(type(v) is float for v in g_bounds.allowed_values)
    g32_bounds = node.nttp_params[1].bounds
    assert g32_bounds is not None and g32_bounds.allowed_values == (1.0,)
    assert type(g32_bounds.allowed_values[0]) is float

    types = reg.type_map()
    r1 = resolve_node_family(node, {"g": 1, "g32": 1}, {"x": ValueType.plain("F64")}, {}, types)
    r2 = resolve_node_family(node, {"g": 1.0, "g32": 1.0}, {"x": ValueType.plain("F64")}, {}, types)
    assert r1.nttp_args == r2.nttp_args
    assert r1.nttp_args["g"] == StructuralScalar("f64", 1.0)
    assert r1.nttp_args["g32"] == StructuralScalar("f32", 1.0)

    with pytest.raises(ValueError, match="allowed_values"):
        resolve_node_family(node, {"g": 2.0, "g32": 1.0}, {"x": ValueType.plain("F64")}, {}, types)

    # Standalone coerce_structural_scalar also normalizes unvalidated ParamBounds.
    assert coerce_structural_scalar(
        1, "f64", bounds=ParamBounds(allowed_values=(1,)), context="standalone"
    ) == StructuralScalar("f64", 1.0)

    # Lossy integer conversions in allowed_values are rejected for both f64 and f32.
    for kind, cpp_t, lossy in (
        ("f64", "double", (1 << 53) + 1),
        ("f32", "float", (1 << 24) + 1),
    ):
        with pytest.raises(RegistryError, match="cannot be represented exactly"):
            load_registry_schema(
                {
                    "schema_version": 2,
                    "types": [{"name": "F64", "cpp_type": "double", "kind": "builtin"}],
                    "nodes": [
                        {
                            "name": "BadAllowed",
                            "cpp_type": "app::BadAllowed",
                            "has_state": False,
                            "nttp_params": [
                                {
                                    "name": "g",
                                    "cpp_type": cpp_t,
                                    "type": kind,
                                    "bounds": {"allowed_values": [lossy]},
                                }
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
                                            "kind": "scalar",
                                            "type": "F64",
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
            )


def test_contract_extraction_preserves_literal_struct_fields_named_doc_and_cpp_header() -> None:
    """Changing literal struct fields named 'doc'/'cpp_header' fails verification; docs pass."""

    def _make_reg(*, literal_doc: int, literal_hdr: int, schema_doc: str, schema_hdr: str) -> Any:
        return load_registry_schema(
            {
                "schema_version": 2,
                "types": [
                    {"name": "F64", "cpp_type": "double", "kind": "builtin"},
                    {
                        "name": "Tagged",
                        "cpp_type": "app::Tagged",
                        "cpp_header": schema_hdr,
                        "doc": schema_doc,
                        "kind": "opaque",
                        "nttp_params": [
                            {
                                "name": "meta",
                                "cpp_type": "app::Meta",
                                "cpp_header": schema_hdr,
                                "type": "struct",
                                "fields": [
                                    {
                                        "name": "doc",
                                        "type": "i64",
                                        "cpp_type": "std::int64_t",
                                        "doc": schema_doc,
                                    },
                                    {
                                        "name": "cpp_header",
                                        "type": "i64",
                                        "cpp_type": "std::int64_t",
                                        "doc": schema_doc,
                                    },
                                ],
                            }
                        ],
                    },
                ],
                "nodes": [
                    {
                        "name": "UseLiteralMeta",
                        "cpp_type": "app::UseLiteralMeta",
                        "cpp_header": schema_hdr,
                        "doc": schema_doc,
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
                                        "kind": "scalar",
                                        "type": "Tagged",
                                        "type_args": [
                                            {
                                                "kind": "literal",
                                                "value": {
                                                    "kind": "struct",
                                                    "value": {
                                                        "doc": {
                                                            "kind": "i64",
                                                            "value": literal_doc,
                                                        },
                                                        "cpp_header": {
                                                            "kind": "i64",
                                                            "value": literal_hdr,
                                                        },
                                                    },
                                                },
                                            }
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
        )

    reg_a = _make_reg(literal_doc=1, literal_hdr=10, schema_doc="v1", schema_hdr="v1/meta.hpp")
    reg_doc_only = _make_reg(
        literal_doc=1, literal_hdr=10, schema_doc="v2 updated docs", schema_hdr="v2/meta.hpp"
    )
    reg_lit_doc_changed = _make_reg(
        literal_doc=2, literal_hdr=10, schema_doc="v1", schema_hdr="v1/meta.hpp"
    )
    reg_lit_hdr_changed = _make_reg(
        literal_doc=1, literal_hdr=20, schema_doc="v1", schema_hdr="v1/meta.hpp"
    )

    contracts = GraphContracts(
        types={t.name: extract_type_contract(t) for t in reg_a.types},
        nodes={n.name: extract_node_contract(n) for n in reg_a.nodes},
    )
    wire_contracts = GraphContracts.from_wire(contracts.to_wire())
    for c in (contracts, wire_contracts):
        # Schema docstring / cpp_header changes still pass verification.
        verify_family_contracts(
            c, reg_doc_only, used_types=("Tagged", "F64"), used_nodes=("UseLiteralMeta",)
        )

        # Literal struct field changes on 'doc' or 'cpp_header' MUST fail verification.
        for mutated, expected_diff in (
            (reg_lit_doc_changed, "doc.value: expected 1, found 2"),
            (reg_lit_hdr_changed, "cpp_header.value: expected 10, found 20"),
        ):
            with pytest.raises(ContractMismatchError) as exc_info:
                verify_family_contracts(
                    c,
                    mutated,
                    used_types=("Tagged", "F64"),
                    used_nodes=("UseLiteralMeta",),
                )
            path = "methods[0].ports[0].type_args[0].value.value"
            assert f"{path}.{expected_diff}" in str(exc_info.value)


def test_dataclass_implementing_mapping_uses_declared_fields() -> None:
    """A frozen dataclass implementing Mapping reads declared fields before Mapping.__getitem__."""
    from collections.abc import Iterator, Mapping
    from dataclasses import dataclass

    from tapeout.registry import coerce_structural_value, extract_struct_fields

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

    cfg = Config(3)
    assert cfg["count"] == 4
    assert extract_struct_fields(cfg, context="test") == {"count": 3}

    reg = load_registry_schema(
        {
            "schema_version": 2,
            "types": [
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
                            "fields": [
                                {"name": "count", "type": "i64", "cpp_type": "std::int64_t"}
                            ],
                        }
                    ],
                }
            ],
            "nodes": [],
        }
    )
    coerced = coerce_structural_value(reg.type_map()["Filtered"].nttp_params[0], cfg, context="t")
    assert coerced == StructuralStruct((("count", StructuralScalar("i64", 3)),))


def test_discriminated_type_args_and_struct_field_cpp_type_contracts() -> None:
    """Port type_args use discriminated parameter/literal variants with tagged structural values,
    ValueType.is_bound / is_bound_structural_value are removed, and NTTP struct field cpp_type
    is required, round-tripped in contracts, and diffed on drift."""
    import json

    import tapeout.registry as reg_mod
    from tapeout.registry import TypeArgLiteral, TypeArgParam

    assert not hasattr(ValueType, "is_bound")
    assert not hasattr(reg_mod, "is_bound_structural_value")

    def _make_reg(
        *,
        window_cpp_type: str = "std::size_t",
        fixed_arg: dict[str, Any] | None = None,
        struct_arg: dict[str, Any] | None = None,
        ref_arg: dict[str, Any] | None = None,
    ) -> Any:
        return load_registry_schema(
            {
                "schema_version": 2,
                "types": [
                    {"name": "F64", "cpp_type": "double", "kind": "builtin"},
                    {
                        "name": "Vec",
                        "cpp_type": "app::Vec",
                        "cpp_header": "v.hpp",
                        "kind": "opaque",
                        "nttp_params": [
                            {
                                "name": "n",
                                "cpp_type": "std::size_t",
                                "type": "u64",
                                "bounds": {"min_inc": 1},
                            }
                        ],
                    },
                    {
                        "name": "CfgBuf",
                        "cpp_type": "app::CfgBuf",
                        "cpp_header": "v.hpp",
                        "kind": "opaque",
                        "nttp_params": [
                            {
                                "name": "cfg",
                                "cpp_type": "app::WindowCfg",
                                "cpp_header": "v.hpp",
                                "type": "struct",
                                "fields": [
                                    {
                                        "name": "window",
                                        "type": "u64",
                                        "cpp_type": window_cpp_type,
                                    },
                                    {"name": "scale", "type": "f64", "cpp_type": "double"},
                                ],
                            }
                        ],
                    },
                ],
                "nodes": [
                    {
                        "name": "Mix",
                        "cpp_type": "app::Mix",
                        "cpp_header": "v.hpp",
                        "has_state": False,
                        "nttp_params": [
                            {
                                "name": "n",
                                "cpp_type": "std::size_t",
                                "type": "u64",
                                "source": "inferred",
                                "bounds": {"min_inc": 1},
                            }
                        ],
                        "methods": [
                            {
                                "kind": "compute",
                                "name": "compute",
                                "static": True,
                                "ports": [
                                    {
                                        "name": "dyn",
                                        "access": "read",
                                        "kind": "scalar",
                                        "type": "Vec",
                                        "type_args": [
                                            ref_arg or {"kind": "parameter", "value": "n"}
                                        ],
                                    },
                                    {
                                        "name": "fixed",
                                        "access": "read",
                                        "kind": "scalar",
                                        "type": "Vec",
                                        "type_args": [
                                            fixed_arg
                                            or {
                                                "kind": "literal",
                                                "value": {"kind": "u64", "value": 4},
                                            }
                                        ],
                                    },
                                    {
                                        "name": "out",
                                        "access": "write",
                                        "kind": "scalar",
                                        "type": "CfgBuf",
                                        "type_args": [
                                            struct_arg
                                            or {
                                                "kind": "literal",
                                                "value": {
                                                    "kind": "struct",
                                                    "value": {
                                                        "window": {"kind": "u64", "value": 3},
                                                        "scale": {"kind": "f64", "value": -0.0},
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
        )

    reg_a = _make_reg()
    mix_ports = reg_a.nodes[0].methods[0].ports
    assert mix_ports[0].type_args == (TypeArgParam(value="n"),)
    assert mix_ports[1].type_args == (TypeArgLiteral(value=StructuralScalar("u64", 4)),)
    assert mix_ports[2].type_args == (
        TypeArgLiteral(
            value=StructuralStruct(
                (
                    ("scale", StructuralScalar("f64", -0.0)),
                    ("window", StructuralScalar("u64", 3)),
                )
            )
        ),
    )

    # Contracts serialize and deserialize with the exact tagged format, preserving field cpp_type
    # and signed zero.
    contracts = GraphContracts(
        types={t.name: extract_type_contract(t) for t in reg_a.types},
        nodes={n.name: extract_node_contract(n) for n in reg_a.nodes},
    )
    wire = json.loads(json.dumps(contracts.to_wire()))
    wire_ports = wire["nodes"]["Mix"]["methods"][0]["ports"]
    assert wire_ports[0]["type_args"] == [{"kind": "parameter", "value": "n"}]
    assert wire_ports[1]["type_args"] == [
        {"kind": "literal", "value": {"kind": "u64", "value": 4}}
    ]
    assert wire_ports[2]["type_args"] == [
        {
            "kind": "literal",
            "value": {
                "kind": "struct",
                "value": {
                    "scale": {"kind": "f64", "value": -0.0},
                    "window": {"kind": "u64", "value": 3},
                },
            },
        }
    ]
    assert wire["types"]["CfgBuf"]["nttp_params"][0]["fields"][0]["cpp_type"] == "std::size_t"
    rt_contracts = GraphContracts.from_wire(wire)
    verify_family_contracts(rt_contracts, reg_a, used_types=("Vec", "CfgBuf"), used_nodes=("Mix",))

    # Field cpp_type drift (std::size_t -> std::uint64_t) is caught by contract verification.
    reg_u64 = _make_reg(window_cpp_type="std::uint64_t")
    with pytest.raises(ContractMismatchError) as exc_info:
        verify_family_contracts(
            rt_contracts, reg_u64, used_types=("Vec", "CfgBuf"), used_nodes=("Mix",)
        )
    assert (
        "nttp_params[0].fields[0].cpp_type: expected 'std::size_t', found 'std::uint64_t'"
        in str(exc_info.value)
    )

    # Signed zero drift (-0.0 -> +0.0) in a literal struct type_arg is caught by verification.
    reg_pos_zero = _make_reg(
        struct_arg={
            "kind": "literal",
            "value": {
                "kind": "struct",
                "value": {
                    "window": {"kind": "u64", "value": 3},
                    "scale": {"kind": "f64", "value": 0.0},
                },
            },
        }
    )
    for recorded in (contracts, rt_contracts):
        with pytest.raises(ContractMismatchError) as exc_info:
            verify_family_contracts(
                recorded, reg_pos_zero, used_types=("Vec", "CfgBuf"), used_nodes=("Mix",)
            )
        assert (
            "methods[0].ports[2].type_args[0].value.value.scale.value: expected -0.0, found 0.0"
            in str(exc_info.value)
        )

    # Bare legacy type_args, extra fields, and mismatched scalar/struct kinds are all rejected.
    for bad_fixed in (
        {"value": 4},
        {"param": "n"},
        {"kind": "literal", "value": 4},
        {"kind": "literal", "value": {"kind": "i64", "value": 4}},
        {"kind": "literal", "value": {"kind": "u64", "value": 4}, "extra": 1},
        {"kind": "literal", "value": {"kind": "u64", "value": 4, "extra": 1}},
    ):
        with pytest.raises(RegistryError):
            _make_reg(fixed_arg=bad_fixed)

    for bad_ref in (
        {"param": "n"},
        {"kind": "parameter", "value": "n", "extra": 1},
    ):
        with pytest.raises(RegistryError):
            _make_reg(ref_arg=bad_ref)

    for bad_struct in (
        {"value": {"window": 3, "scale": 1.0}},
        {"kind": "literal", "value": {"window": 3, "scale": 1.0}},
        {
            "kind": "literal",
            "value": {
                "kind": "struct",
                "value": {
                    "window": {"kind": "i64", "value": 3},
                    "scale": {"kind": "f64", "value": 1.0},
                },
            },
        },
        {"kind": "literal", "value": {"kind": "u64", "value": 3}},
    ):
        with pytest.raises(RegistryError):
            _make_reg(struct_arg=bad_struct)

    # Missing cpp_type on any ParamFieldSpec (runtime or NTTP struct field) is rejected.
    with pytest.raises(RegistryError, match="cpp_type"):
        load_registry_schema(
            {
                "schema_version": 2,
                "types": [
                    {
                        "name": "BadCfg",
                        "cpp_type": "app::BadCfg",
                        "cpp_header": "v.hpp",
                        "kind": "opaque",
                        "nttp_params": [
                            {
                                "name": "cfg",
                                "cpp_type": "app::WindowCfg",
                                "cpp_header": "v.hpp",
                                "type": "struct",
                                "fields": [{"name": "window", "type": "u64"}],
                            }
                        ],
                    }
                ],
                "nodes": [],
            }
        )


def test_mixed_runtime_and_template_config_agreement_is_order_independent_and_root_forbids_extra(
) -> None:
    """Shared Config across runtime Param and template Nttp must agree regardless of node order,
    missing runtime field cpp_type is rejected, and RegistrySpec root forbids unknown keys."""

    def _runtime_node(window_cpp: str | None) -> dict[str, Any]:
        field: dict[str, Any] = {"name": "window", "type": "u64"}
        if window_cpp is not None:
            field["cpp_type"] = window_cpp
        return {
            "name": "RuntimeFilter",
            "cpp_type": "app::RuntimeFilter",
            "cpp_header": "f.hpp",
            "has_state": True,
            "params": {
                "cpp_type": "app::Config",
                "cpp_header": "f.hpp",
                "type": "struct",
                "fields": [field],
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

    def _reg(nodes: list[dict[str, Any]], **extra: Any) -> dict[str, Any]:
        return {
            "schema_version": 2,
            "types": [{"name": "F64", "cpp_type": "double", "kind": "builtin"}],
            "nodes": nodes,
            **extra,
        }

    # 1. Missing runtime field cpp_type is rejected outright (no silent skip).
    with pytest.raises(RegistryError, match="cpp_type"):
        load_registry_schema(
            _reg(
                [
                    _runtime_node(None),
                    _template_node("TplA", "std::size_t"),
                    _template_node("TplB", "std::uint64_t"),
                ]
            )
        )

    # 2. Matching mixed runtime + template Config passes in every order.
    rt_ok = _runtime_node("std::size_t")
    tpl_a = _template_node("TplA", "std::size_t")
    tpl_b = _template_node("TplB", "std::size_t")
    for order in ([rt_ok, tpl_a, tpl_b], [tpl_a, rt_ok, tpl_b], [tpl_a, tpl_b, rt_ok]):
        spec = load_registry_schema(_reg(order))
        assert len(spec.nodes) == 3

    # 3. Conflicting window cpp_type (std::size_t vs std::uint64_t) fails in EVERY node order!
    tpl_u64 = _template_node("TplU64", "std::uint64_t")
    for bad_order in (
        [rt_ok, tpl_a, tpl_u64],
        [rt_ok, tpl_u64, tpl_a],
        [tpl_a, rt_ok, tpl_u64],
        [tpl_u64, rt_ok, tpl_a],
    ):
        with pytest.raises(RegistryError, match="conflicting parameter schemas"):
            load_registry_schema(_reg(bad_order))

    # 4. Registry root forbids unknown keys (including smuggled 'fingerprint').
    with pytest.raises(RegistryError, match="unexpected_root_key"):
        load_registry_schema(_reg([rt_ok], unexpected_root_key=1))
    with pytest.raises(RegistryError, match="fingerprint"):
        load_registry_schema(_reg([rt_ok], fingerprint="deadbeef"))


