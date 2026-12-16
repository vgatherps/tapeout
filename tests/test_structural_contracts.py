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
                            "type_args": [{"param": "n"}],
                        },
                        {
                            "name": "out",
                            "access": "write",
                            "kind": "scalar",
                            "type": "Vec",
                            "type_args": [{"param": "n"}],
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
                            "type_args": [{"param": "n"}],
                        },
                        {
                            "name": "b",
                            "access": "read",
                            "kind": "scalar",
                            "type": "Vec",
                            "type_args": [{"param": "n"}],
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
    assert wire == {"family": "Matrix", "args": {"cols": 5, "rows": 3}}
    decoded = value_type_from_wire(wire)
    revalidated = validate_value_type(decoded, types)
    assert revalidated == vt

    # Plain type uses bare string on wire and accepts object shorthand too.
    plain = ValueType.plain("F64")
    assert plain.to_wire() == "F64"
    assert value_type_from_wire("F64") == plain
    assert value_type_from_wire({"family": "F64"}) == plain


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
    assert "parameter 0: expected rows (u64), found cols (u64)" in msg
    assert "parameter 1: expected cols (u64), found rows (u64)" in msg
    assert "regenerate Python bindings" in msg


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
                                "type_args": [{"value": 16777217}],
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
                            "fields": [{"name": "count", "type": "i64"}],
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


def test_tagged_scalar_wire_decoding_preserves_explicit_kind() -> None:
    from tapeout.registry import unbound_from_wire

    decoded = unbound_from_wire({"$kind": "u64", "value": 3}, context="test")
    assert decoded == StructuralScalar("u64", 3)
    with pytest.raises(ValueError, match="tagged structural scalar"):
        unbound_from_wire({"$kind": "u64", "value": 3, "extra": 1}, context="test")

