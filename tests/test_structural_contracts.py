"""Unit tests for canonical structural values, ValueType, family resolution, and contracts."""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from dataclasses import dataclass

import pytest

from tapeout.registry import (
    F32_MAX,
    ContractMismatchError,
    GraphContracts,
    RegistryError,
    RegistrySpec,
    StructuralScalar,
    StructuralStruct,
    TypeArgLiteral,
    TypeArgParam,
    ValueType,
    build_value_type,
    coerce_structural_scalar,
    coerce_structural_value,
    extract_node_contract,
    extract_struct_fields,
    extract_type_contract,
    format_abi_type,
    load_registry_schema,
    resolve_node_family,
    structural_value_from_wire,
    validate_value_type,
    value_type_from_wire,
    verify_family_contracts,
)
from tapeout.registry._json import loads_strict_json
from tests.registry_builders import (
    JsonObject,
    _compute,
    _lit,
    _nttp,
    _opaque,
    _param_ref,
    _port,
    _registry,
)


def _matrix_and_rolling_registry(
    *, swap_matrix: bool = False, extra_node: bool = False, always_live: bool = False
) -> JsonObject:
    matrix_params = [_nttp("rows"), _nttp("cols")]
    if swap_matrix:
        matrix_params.reverse()
    n_inferred = _nttp("n", source="inferred")
    vec_n = [_param_ref("n")]
    nodes = [
        _compute(
            "RollingVector",
            _port("x", "read", "Vec", type_args=vec_n),
            _port("out", "write", "Vec", type_args=vec_n),
            nttp_params=[n_inferred, _nttp("window", source="explicit")],
            has_state=True,
            cpp_type="RollingVector",
            cpp_header="nodes/rolling.hpp",
            doc="Updated doc string only" if extra_node else "Rolling vector window",
            always_live=always_live,
        ),
        _compute(
            "DotVec",
            _port("a", "read", "Vec", type_args=vec_n),
            _port("b", "read", "Vec", type_args=vec_n),
            _port("out", "write"),
            nttp_params=[n_inferred],
            cpp_type="DotVec",
            cpp_header="nodes/rolling.hpp",
        ),
        _compute(
            "AggMat",
            _port("xs", "read", kind="aggregate_tensor", ndim=2, dims=["n", None]),
            _port("out", "write"),
            nttp_params=[n_inferred],
            cpp_type="AggMat",
            cpp_header="nodes/agg.hpp",
        ),
    ]
    if extra_node:
        nodes.append(
            _compute(
                "UnrelatedNode",
                _port("x", "read"), _port("out", "write"),
                cpp_type="UnrelatedNode",
                cpp_header="nodes/unrelated.hpp",
            )
        )
    return _registry(
        types=[
            _opaque("Vec", [_nttp("n")], cpp_type="Vec", cpp_header="nodes/vec.hpp"),
            _opaque("Matrix", matrix_params, cpp_type="Matrix", cpp_header="nodes/matrix.hpp"),
        ],
        nodes=nodes,
    )


def _extract_contracts(reg: RegistrySpec) -> GraphContracts:
    return GraphContracts(
        types={t.name: extract_type_contract(t) for t in reg.types},
        nodes={n.name: extract_node_contract(n) for n in reg.nodes},
    )


def test_structural_scalar_exactness_and_signed_zero() -> None:
    pos0, neg0 = StructuralScalar("f64", 0.0), StructuralScalar("f64", -0.0)
    assert pos0 != neg0 and hash(pos0) != hash(neg0)
    assert StructuralScalar("f32", 0.0) != StructuralScalar("f32", -0.0)
    assert StructuralScalar("f32", 0.0) != pos0
    assert StructuralScalar("i64", 1) != StructuralScalar("u64", 1)
    assert StructuralScalar("u64", 1) != StructuralScalar("bool", True)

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
    for sign in (1.0, -1.0):
        with pytest.raises(ValueError, match="overflows.*f32"):
            coerce_structural_scalar(sign * (F32_MAX + 2.0**102), "f32", context="x")


def test_structural_struct_equality_and_hashing() -> None:
    s1 = StructuralStruct((("b", StructuralScalar("f32", -0.0)), ("a", StructuralScalar("u64", 2))))
    s2 = StructuralStruct((("a", StructuralScalar("u64", 2)), ("b", StructuralScalar("f32", -0.0))))
    s3 = StructuralStruct((("a", StructuralScalar("u64", 2)), ("b", StructuralScalar("f32", 0.0))))
    assert s1 == s2 and hash(s1) == hash(s2) and s1 != s3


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
    # ABI formatting uses declaration order (rows, cols) even though args are stored sorted.
    assert format_abi_type(vt, types["Matrix"]) == "Matrix<3,5>"

    wire = vt.to_wire()
    assert wire == {
        "family": "Matrix",
        "args": {"cols": {"kind": "u64", "value": 5}, "rows": {"kind": "u64", "value": 3}},
    }
    decoded = value_type_from_wire(wire)
    assert decoded == vt and validate_value_type(decoded, types) == vt

    plain = ValueType.plain("F64")
    assert plain.to_wire() == {"family": "F64", "args": {}}
    assert value_type_from_wire({"family": "F64", "args": {}}) == plain


def test_resolve_node_family_unification_aggregate_dims_and_ndim() -> None:
    raw = _matrix_and_rolling_registry()
    nodes_list = raw["nodes"]
    nodes_list.append(
        _compute("MatOnly", _port("x", "read", kind="tensor", ndim=2), _port("out", "write"))
    )
    reg = load_registry_schema(raw)
    types = reg.type_map()
    nodes = {n.name: n for n in reg.nodes}

    vec32 = build_value_type(types["Vec"], {"n": 32})
    vec16 = build_value_type(types["Vec"], {"n": 16})

    res = resolve_node_family(nodes["RollingVector"], {"window": 100}, {"x": vec32}, {}, types)
    assert res.nttp_args == {
        "n": StructuralScalar("u64", 32),
        "window": StructuralScalar("u64", 100),
    }
    assert res.port_types["out"] == vec32

    with pytest.raises(ValueError, match="conflicting bindings for template parameter 'n'"):
        resolve_node_family(nodes["DotVec"], {}, {"a": vec32, "b": vec16}, {}, types)

    f64 = ValueType.plain("F64")
    ok = resolve_node_family(
        nodes["AggMat"],
        {},
        {},
        {},
        types,
        aggregate_input_types={"xs": [f64, f64]},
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
            aggregate_input_types={"xs": [f64, f64]},
            aggregate_input_shapes={"xs": [(3, 2), (5, 2)]},
        )

    # Rank check fires when a tensor port sets ndim=2 without dims.
    resolve_node_family(nodes["MatOnly"], {}, {"x": f64}, {"x": (3, 4)}, types)
    with pytest.raises(ValueError, match="expects rank 2"):
        resolve_node_family(nodes["MatOnly"], {}, {"x": f64}, {"x": (3,)}, types)


def test_contract_verification_reordered_params_unrelated_additions_and_first_diff() -> None:
    old_reg = load_registry_schema(_matrix_and_rolling_registry())
    new_reg_reordered = load_registry_schema(_matrix_and_rolling_registry(swap_matrix=True))
    new_reg_extended = load_registry_schema(_matrix_and_rolling_registry(extra_node=True))
    contracts = _extract_contracts(old_reg)
    assert GraphContracts.from_wire(contracts.to_wire()) == contracts

    verify_family_contracts(
        contracts,
        new_reg_extended,
        used_types={"F64", "Vec", "Matrix"},
        used_nodes={"RollingVector"},
    )

    with pytest.raises(ContractMismatchError) as exc_info:
        verify_family_contracts(contracts, new_reg_reordered, used_types={"Matrix"}, used_nodes=())
    msg = str(exc_info.value)
    assert "Template contract mismatch: value family 'Matrix'" in msg
    assert "nttp_params[0].name: expected 'rows', found 'cols'" in msg
    assert "nttp_params[1]" not in msg and "regenerate Python bindings" in msg

    # Reports first changed field even when later method declarations also drift.
    drifted_raw = _matrix_and_rolling_registry(always_live=True)
    drifted_raw["nodes"][0]["methods"][0]["name"] = "run"
    with pytest.raises(ContractMismatchError) as exc_info:
        verify_family_contracts(
            contracts,
            load_registry_schema(drifted_raw),
            used_types=(),
            used_nodes=("RollingVector",),
        )
    msg = str(exc_info.value)
    assert "always_live: expected False, found True" in msg and "methods" not in msg


def test_registry_schema_rejects_lossy_integer_literal_type_arg() -> None:
    raw = _registry(
        types=[_opaque("ScaledF32", [_nttp("k", "f32", "float")])],
        nodes=[
            _compute(
                "UseBadLit", _port("x", "read", "ScaledF32", type_args=[_lit("f32", 16777217)])
            )
        ],
        include_f64=False,
    )
    with pytest.raises(RegistryError, match="cannot be represented exactly as f32"):
        load_registry_schema(raw)


def test_dataclass_extract_struct_fields_ignores_as_dict_and_mapping() -> None:
    @dataclass(frozen=True)
    class AsDictCfg:
        count: int

        def as_dict(self) -> dict[str, int]:
            return {"count": self.count + 1}

    @dataclass(frozen=True)
    class MappingCfg(Mapping[str, int]):
        count: int

        def __getitem__(self, key: str) -> int:
            if key != "count":
                raise KeyError(key)
            return self.count + 1

        def __iter__(self) -> Iterator[str]:
            return iter(("count",))

        def __len__(self) -> int:
            return 1

    cfg_param = _nttp(
        "cfg",
        "struct",
        "app::Config",
        cpp_header="f.hpp",
        fields=[{"name": "count", "type": "i64", "cpp_type": "std::int64_t"}],
    )
    reg = load_registry_schema(
        _registry(types=[_opaque("Filtered", [cfg_param])], include_f64=False)
    )
    expected = StructuralStruct((("count", StructuralScalar("i64", 3)),))
    for cfg in (AsDictCfg(3), MappingCfg(3)):
        assert extract_struct_fields(cfg, context="test") == {"count": 3}
        assert (
            build_value_type(reg.type_map()["Filtered"], {"cfg": cfg}).arg_map()["cfg"] == expected
        )
        assert (
            coerce_structural_value(reg.type_map()["Filtered"].nttp_params[0], cfg, context="t")
            == expected
        )


def test_strict_tagged_structural_wire_codec_and_mismatch_preservation() -> None:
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

    for kind in ("f32", "f64"):
        neg0, pos0 = StructuralScalar(kind, -0.0), StructuralScalar(kind, 0.0)
        dec_neg = structural_value_from_wire(
            loads_strict_json(json.dumps(neg0.to_wire()), context="t")
        )
        dec_pos = structural_value_from_wire(
            loads_strict_json(json.dumps(pos0.to_wire()), context="t")
        )
        assert dec_neg == neg0 and dec_pos == pos0 and dec_neg != dec_pos

    reg = load_registry_schema(
        _registry(
            types=[
                _opaque("Scale", [_nttp("gain", "f64", "double")]),
                _opaque(
                    "Filtered",
                    [
                        _nttp(
                            "cfg",
                            "struct",
                            "app::Config",
                            cpp_header="s.hpp",
                            fields=[{"name": "count", "type": "i64", "cpp_type": "std::int64_t"}],
                        )
                    ],
                ),
            ],
            include_f64=False,
        )
    )
    types = reg.type_map()

    for bad_vt, pattern in (
        (
            ValueType("Scale", (("gain", StructuralScalar("u64", 3)),)),
            r"expected f64, got StructuralScalar\('u64'\)",
        ),
        (
            ValueType(
                "Filtered", (("cfg", StructuralStruct((("count", StructuralScalar("u64", 3)),))),)
            ),
            r"expected i64, got StructuralScalar\('u64'\)",
        ),
    ):
        rt = value_type_from_wire(bad_vt.to_wire())
        assert rt == bad_vt
        for candidate in (bad_vt, rt):
            with pytest.raises(ValueError, match=pattern):
                validate_value_type(candidate, types)

    with pytest.raises(ValueError, match="expected NTTP struct value"):
        extract_struct_fields(StructuralScalar("i64", 3), context="test")
    with pytest.raises(ValueError, match="duplicate JSON object key"):
        loads_strict_json('{"kind":"u64","kind":"i64","value":3}', context="dup")


@pytest.mark.parametrize(
    "bad_wire",
    [
        3,
        True,
        {"value": 3},
        {"$kind": "u64", "value": 3},
        {"kind": "u64"},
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
    ],
)
def test_wire_rejects_malformed_structural_value(bad_wire: object) -> None:
    with pytest.raises(ValueError):
        structural_value_from_wire(bad_wire, context="bad")


@pytest.mark.parametrize(
    "bad_vt",
    [
        "F64",
        {"family": "F64"},
        {"family": "F64", "args": {}, "extra": 1},
        {"family": "Scale", "args": {"gain": 3.0}},
        {"family": "F64", "args": []},
    ],
)
def test_wire_rejects_malformed_value_type(bad_vt: object) -> None:
    with pytest.raises(ValueError):
        value_type_from_wire(bad_vt, context="bad_vt")


def test_contract_extraction_preserves_literal_struct_fields_named_doc_and_cpp_header() -> None:
    def _make_reg(
        *, literal_doc: int, literal_hdr: int, schema_doc: str, schema_hdr: str
    ) -> RegistrySpec:
        meta = _nttp(
            "meta",
            "struct",
            "app::Meta",
            cpp_header=schema_hdr,
            fields=[
                {"name": "doc", "type": "i64", "cpp_type": "std::int64_t", "doc": schema_doc},
                {
                    "name": "cpp_header",
                    "type": "i64",
                    "cpp_type": "std::int64_t",
                    "doc": schema_doc,
                },
            ],
        )
        lit_meta = _lit(
            "struct",
            {
                "doc": {"kind": "i64", "value": literal_doc},
                "cpp_header": {"kind": "i64", "value": literal_hdr},
            },
        )
        return load_registry_schema(
            _registry(
                types=[_opaque("Tagged", [meta], cpp_header=schema_hdr, doc=schema_doc)],
                nodes=[
                    _compute(
                        "UseLiteralMeta",
                        _port("x", "read", "Tagged", type_args=[lit_meta]), _port("out", "write"),
                        cpp_header=schema_hdr,
                        doc=schema_doc,
                    )
                ],
            )
        )

    reg_a = _make_reg(literal_doc=1, literal_hdr=10, schema_doc="v1", schema_hdr="v1/meta.hpp")
    reg_doc_only = _make_reg(
        literal_doc=1, literal_hdr=10, schema_doc="v2", schema_hdr="v2/meta.hpp"
    )
    reg_lit_doc = _make_reg(
        literal_doc=2, literal_hdr=10, schema_doc="v1", schema_hdr="v1/meta.hpp"
    )
    reg_lit_hdr = _make_reg(
        literal_doc=1, literal_hdr=20, schema_doc="v1", schema_hdr="v1/meta.hpp"
    )

    contracts = _extract_contracts(reg_a)
    for c in (contracts, GraphContracts.from_wire(contracts.to_wire())):
        verify_family_contracts(
            c, reg_doc_only, used_types=("Tagged", "F64"), used_nodes=("UseLiteralMeta",)
        )
        for mutated, expected_diff in (
            (reg_lit_doc, "doc.value: expected 1, found 2"),
            (reg_lit_hdr, "cpp_header.value: expected 10, found 20"),
        ):
            with pytest.raises(ContractMismatchError) as exc_info:
                verify_family_contracts(
                    c, mutated, used_types=("Tagged", "F64"), used_nodes=("UseLiteralMeta",)
                )
            assert f"methods[0].ports[0].type_args[0].value.value.{expected_diff}" in str(
                exc_info.value
            )


def _mix_registry(
    *,
    window_cpp_type: str | None = "std::size_t",
    fixed_arg: JsonObject | None = None,
    struct_arg: JsonObject | None = None,
    ref_arg: JsonObject | None = None,
) -> RegistrySpec:
    win_field: JsonObject = {"name": "window", "type": "u64"}
    if window_cpp_type is not None:
        win_field["cpp_type"] = window_cpp_type
    cfg_param = _nttp(
        "cfg",
        "struct",
        "app::WindowCfg",
        cpp_header="v.hpp",
        fields=[win_field, {"name": "scale", "type": "f64", "cpp_type": "double"}],
    )
    default_struct = _lit(
        "struct",
        {"window": {"kind": "u64", "value": 3}, "scale": {"kind": "f64", "value": -0.0}},
    )
    return load_registry_schema(
        _registry(
            types=[_opaque("Vec", [_nttp("n")]), _opaque("CfgBuf", [cfg_param])],
            nodes=[
                _compute(
                    "Mix",
                    _port("dyn", "read", "Vec", type_args=[ref_arg or _param_ref("n")]),
                    _port("fixed", "read", "Vec", type_args=[fixed_arg or _lit("u64", 4)]),
                    _port("out", "write", "CfgBuf", type_args=[struct_arg or default_struct]),
                    nttp_params=[_nttp("n", source="inferred")],
                )
            ],
        )
    )


def test_discriminated_type_args_and_struct_field_cpp_type_contracts() -> None:
    reg_a = _mix_registry()
    mix_ports = reg_a.nodes[0].methods[0].ports
    assert mix_ports[0].type_args == (TypeArgParam(value="n"),)
    assert mix_ports[1].type_args == (TypeArgLiteral(value=StructuralScalar("u64", 4)),)
    assert mix_ports[2].type_args == (
        TypeArgLiteral(
            value=StructuralStruct(
                (("scale", StructuralScalar("f64", -0.0)), ("window", StructuralScalar("u64", 3)))
            )
        ),
    )

    contracts = _extract_contracts(reg_a)
    wire = json.loads(json.dumps(contracts.to_wire()))
    assert wire["types"]["CfgBuf"]["nttp_params"][0]["fields"][0]["cpp_type"] == "std::size_t"
    rt_contracts = GraphContracts.from_wire(wire)
    verify_family_contracts(rt_contracts, reg_a, used_types=("Vec", "CfgBuf"), used_nodes=("Mix",))

    # Field cpp_type drift (std::size_t -> std::uint64_t) is caught by contract verification.
    with pytest.raises(
        ContractMismatchError,
        match=(
            r"nttp_params\[0\]\.fields\[0\]\.cpp_type: "
            r"expected 'std::size_t', found 'std::uint64_t'"
        ),
    ):
        verify_family_contracts(
            rt_contracts,
            _mix_registry(window_cpp_type="std::uint64_t"),
            used_types=("Vec", "CfgBuf"),
            used_nodes=("Mix",),
        )

    # Signed zero drift (-0.0 -> +0.0) in a literal struct type_arg is caught.
    reg_pos0 = _mix_registry(
        struct_arg=_lit(
            "struct",
            {"window": {"kind": "u64", "value": 3}, "scale": {"kind": "f64", "value": 0.0}},
        )
    )
    for recorded in (contracts, rt_contracts):
        with pytest.raises(
            ContractMismatchError,
            match=(
                r"methods\[0\]\.ports\[2\]\.type_args\[0\]\.value\.value\.scale\.value: "
                r"expected -0\.0, found 0\.0"
            ),
        ):
            verify_family_contracts(
                recorded, reg_pos0, used_types=("Vec", "CfgBuf"), used_nodes=("Mix",)
            )

    # Missing cpp_type on NTTP struct field is rejected.
    with pytest.raises(RegistryError, match="cpp_type"):
        _mix_registry(window_cpp_type=None)


@pytest.mark.parametrize(
    ("slot", "bad_arg"),
    [
        ("fixed_arg", {"value": 4}),
        ("fixed_arg", {"param": "n"}),
        ("fixed_arg", {"kind": "literal", "value": 4}),
        ("fixed_arg", {"kind": "literal", "value": {"kind": "i64", "value": 4}}),
        ("fixed_arg", {"kind": "literal", "value": {"kind": "u64", "value": 4}, "extra": 1}),
        ("fixed_arg", {"kind": "literal", "value": {"kind": "u64", "value": 4, "extra": 1}}),
        ("ref_arg", {"param": "n"}),
        ("ref_arg", {"kind": "parameter", "value": "n", "extra": 1}),
        ("struct_arg", {"value": {"window": 3, "scale": 1.0}}),
        ("struct_arg", {"kind": "literal", "value": {"window": 3, "scale": 1.0}}),
        (
            "struct_arg",
            _lit(
                "struct",
                {"window": {"kind": "i64", "value": 3}, "scale": {"kind": "f64", "value": 1.0}},
            ),
        ),
        ("struct_arg", _lit("u64", 3)),
    ],
)
def test_registry_rejects_malformed_type_arg(slot: str, bad_arg: JsonObject) -> None:
    kwargs: dict[str, JsonObject] = {slot: bad_arg}
    with pytest.raises(RegistryError):
        _mix_registry(
            fixed_arg=kwargs.get("fixed_arg"),
            struct_arg=kwargs.get("struct_arg"),
            ref_arg=kwargs.get("ref_arg"),
        )


def test_mixed_runtime_and_template_config_agreement_and_root_forbids_extra() -> None:
    def _runtime_node(window_cpp: str | None) -> JsonObject:
        field: JsonObject = {"name": "window", "type": "u64"}
        if window_cpp is not None:
            field["cpp_type"] = window_cpp
        return _compute(
            "RuntimeFilter",
            _port("x", "read"), _port("out", "write"),
            params={
                "cpp_type": "app::Config",
                "cpp_header": "f.hpp",
                "type": "struct",
                "fields": [field],
            },
            extra_methods=[
                {
                    "kind": "init",
                    "name": "init",
                    "static": True,
                    "ports": [_port("cfg", "read", "struct", kind="param")],
                }
            ],
            has_state=True,
            cpp_header="f.hpp",
        )

    def _template_node(name: str, window_cpp: str) -> JsonObject:
        return _compute(
            name,
            _port("x", "read"), _port("out", "write"),
            nttp_params=[
                _nttp(
                    "cfg",
                    "struct",
                    "app::Config",
                    cpp_header="f.hpp",
                    fields=[{"name": "window", "type": "u64", "cpp_type": window_cpp}],
                )
            ],
            cpp_header="f.hpp",
        )

    with pytest.raises(RegistryError, match="cpp_type"):
        load_registry_schema(
            _registry(nodes=[_runtime_node(None), _template_node("TplA", "std::size_t")])
        )

    rt_ok = _runtime_node("std::size_t")
    tpl_a = _template_node("TplA", "std::size_t")
    tpl_b = _template_node("TplB", "std::size_t")
    for order in ([rt_ok, tpl_a, tpl_b], [tpl_a, rt_ok, tpl_b], [tpl_a, tpl_b, rt_ok]):
        assert len(load_registry_schema(_registry(nodes=order)).nodes) == 3

    tpl_u64 = _template_node("TplU64", "std::uint64_t")
    for bad_order in ([rt_ok, tpl_a, tpl_u64], [tpl_a, rt_ok, tpl_u64], [tpl_u64, rt_ok, tpl_a]):
        with pytest.raises(RegistryError, match="conflicting parameter schemas"):
            load_registry_schema(_registry(nodes=bad_order))

    with pytest.raises(RegistryError, match="unexpected_root_key"):
        load_registry_schema(_registry(nodes=[rt_ok], extra={"unexpected_root_key": 1}))
    with pytest.raises(RegistryError, match="fingerprint"):
        load_registry_schema(_registry(nodes=[rt_ok], extra={"fingerprint": "deadbeef"}))
