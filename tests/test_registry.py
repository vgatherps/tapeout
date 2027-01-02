"""Tests for the shared neutral v2 registry schema (tapeout.registry)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pytest

from tapeout.codegen import load_registry as load_codegen_registry
from tapeout.registry import (
    MethodSpec,
    NodeSpec,
    ParamFieldSpec,
    ParamsSpec,
    PortSpec,
    RegistryError,
    RegistrySpec,
    TypeSpec,
    load_registry_schema,
)
from tests.registry_builders import JsonObject

BASIC_REGISTRY_PATH = (
    Path(__file__).resolve().parent.parent / "cpp" / "tests" / "golden" / "basic_registry.json"
)


def _port(
    name: str,
    access: str,
    kind: str,
    typ: str,
    *,
    ndim: int | None = None,
    dims: Sequence[int | str | None] | None = None,
    length: int | str | None = None,
    ephemeral: bool | None = None,
    immutable: bool | None = None,
    type_args: Sequence[JsonObject] | None = None,
) -> JsonObject:
    p: JsonObject = {"name": name, "access": access, "kind": kind, "type": typ}
    if ndim is not None:
        p["ndim"] = ndim
    if dims is not None:
        p["dims"] = list(dims)
    if length is not None:
        p["length"] = length
    if ephemeral is not None:
        p["ephemeral"] = ephemeral
    if immutable is not None:
        p["immutable"] = immutable
    if type_args is not None:
        p["type_args"] = list(type_args)
    return p


def _method(
    kind: str,
    name: str,
    ports: Sequence[JsonObject],
    *,
    static: bool = True,
) -> JsonObject:
    return {"kind": kind, "name": name, "static": static, "ports": list(ports)}


def _struct_params(
    cpp_type: str,
    fields: Sequence[tuple[str, str, str]],
    *,
    cpp_header: str | None = None,
) -> JsonObject:
    p: JsonObject = {
        "cpp_type": cpp_type,
        "type": "struct",
        "fields": [{"name": fn, "type": ft, "cpp_type": ct} for fn, ft, ct in fields],
    }
    if cpp_header is not None:
        p["cpp_header"] = cpp_header
    return p


def _init_param(port_type: str = "struct", name: str = "cfg") -> JsonObject:
    return _method("init", "init", [_port(name, "read", "param", port_type)])


def _minimal_node(
    name: str = "N",
    *,
    cpp_type: str | None = None,
    has_state: bool = False,
    params: JsonObject | None = None,
    methods: Sequence[JsonObject] | None = None,
    cpp_header: object | None = None,
    always_live: bool | None = None,
    nttp_params: Sequence[JsonObject] | None = None,
) -> JsonObject:
    node: JsonObject = {
        "name": name,
        "cpp_type": cpp_type or f"app::{name}",
        "has_state": has_state,
        "methods": list(methods)
        if methods is not None
        else [_method("compute", "compute", [_port("out", "write", "scalar", "F64")])],
    }
    if params is not None:
        node["params"] = params
    if cpp_header is not None:
        node["cpp_header"] = cpp_header
    if always_live is not None:
        node["always_live"] = always_live
    if nttp_params is not None:
        node["nttp_params"] = list(nttp_params)
    return node


def _base_registry(
    *,
    types: Sequence[JsonObject] | None = None,
    nodes: Sequence[JsonObject] | None = None,
) -> JsonObject:
    return {
        "schema_version": 2,
        "types": list(types)
        if types is not None
        else [
            {"name": "F64", "cpp_type": "double", "kind": "builtin"},
            {"name": "Unit", "cpp_type": "tapeout::Unit", "kind": "opaque"},
        ],
        "nodes": list(nodes) if nodes is not None else [],
    }


def test_real_cpp_basic_registry_matches_across_neutral_and_codegen() -> None:
    neutral = load_registry_schema(BASIC_REGISTRY_PATH)
    codegen = load_codegen_registry(BASIC_REGISTRY_PATH)
    assert isinstance(neutral, RegistrySpec)
    assert neutral == codegen
    assert neutral.schema_version == 2
    assert len(neutral.types) == 6
    assert len(neutral.nodes) == 10
    assert set(neutral.type_map()) == {"BBO", "F64", "LabelledReading", "Level", "Point2D", "Unit"}

    by_name = {n.name: n for n in neutral.nodes}
    assert isinstance(by_name["Constant"], NodeSpec)
    assert by_name["Constant"].params == ParamsSpec(
        cpp_type="tapeout_test::ConstantInit",
        type="struct",
        cpp_header="nodes/basic.hpp",
        fields=(ParamFieldSpec(name="value", type="f64", cpp_type="double"),),
    )
    assert by_name["Counter"].params == ParamsSpec(cpp_type="double", type="f64")
    assert by_name["Counter"].methods[1] == MethodSpec(
        kind="event",
        name="on_increment",
        is_static=False,
        event_port="trigger",
        ports=(
            PortSpec(name="trigger", access="read", kind="event_payload", type="Unit"),
            PortSpec(name="value", access="write", kind="scalar", type="F64"),
        ),
    )


def test_strict_json_rejects_duplicate_keys_raw_nan_inf_and_overflow() -> None:
    with pytest.raises(RegistryError, match="duplicate JSON object key"):
        load_registry_schema('{"schema_version": 2, "types": [], "types": [], "nodes": []}')
    with pytest.raises(RegistryError, match="non-standard JSON constant"):
        load_registry_schema('{"schema_version": 2, "types": [], "nodes": [], "extra": NaN}')
    with pytest.raises(RegistryError, match="non-finite numeric literal"):
        load_registry_schema('{"schema_version": 2, "types": [], "nodes": [], "extra": 1e309}')
    with pytest.raises(RegistryError, match="must be an object"):
        load_registry_schema("[]")
    with pytest.raises(RegistryError, match="schema_version"):
        load_registry_schema({"schema_version": True, "types": [], "nodes": []})


def test_empty_param_struct_rejected_by_both_neutral_and_codegen() -> None:
    bad = _minimal_node(
        "BadEmpty", params=_struct_params("app::EmptyCfg", ()), methods=[_init_param()]
    )
    payload = _base_registry(nodes=[bad])
    with pytest.raises(RegistryError, match="non-empty list"):
        load_registry_schema(payload)
    with pytest.raises(RegistryError, match="non-empty list"):
        load_codegen_registry(payload)


def test_value_type_uniqueness_and_struct_acyclicity() -> None:
    count_t: JsonObject = {"name": "Count", "cpp_type": "int", "kind": "builtin"}
    i32_t: JsonObject = {"name": "I32", "cpp_type": "int", "kind": "builtin"}
    for types in ([count_t, i32_t], [i32_t, count_t]):
        with pytest.raises(RegistryError, match="share C\\+\\+ type 'int'"):
            load_registry_schema(_base_registry(types=types))

    t_a: JsonObject = {
        "name": "A", "cpp_type": "app::A", "kind": "struct", "fields": [{"name": "b", "type": "B"}],
    }
    t_b: JsonObject = {
        "name": "B", "cpp_type": "app::B", "kind": "struct", "fields": [{"name": "a", "type": "A"}],
    }
    with pytest.raises(RegistryError, match="cyclic struct"):
        load_registry_schema(_base_registry(types=[t_a, t_b]))

    empty_s: JsonObject = {
        "name": "Empty", "cpp_type": "app::Empty", "kind": "struct", "fields": [],
    }
    with pytest.raises(RegistryError, match="non-empty list"):
        load_registry_schema(_base_registry(types=[empty_s]))


def test_cross_node_param_cpp_type_structural_agreement() -> None:
    cpp_for = {"f64": "double", "bool": "bool"}

    def _pair(first_type: str, second_type: str) -> JsonObject:
        p1 = _struct_params("app::Config", (("value", first_type, cpp_for[first_type]),))
        p2 = _struct_params("app::Config", (("value", second_type, cpp_for[second_type]),))
        return _base_registry(
            nodes=[
                _minimal_node("N1", params=p1, methods=[_init_param()]),
                _minimal_node("N2", params=p2, methods=[_init_param()]),
            ]
        )

    assert len(load_registry_schema(_pair("f64", "f64")).nodes) == 2
    for a, b in (("f64", "bool"), ("bool", "f64")):
        with pytest.raises(RegistryError, match="conflicting parameter schemas"):
            load_registry_schema(_pair(a, b))


def test_node_method_and_tensor_port_rules() -> None:
    with pytest.raises(RegistryError, match="non-empty list"):
        load_registry_schema(_base_registry(nodes=[_minimal_node("Empty", methods=[])]))

    bad_init = _minimal_node(
        "BadInit", has_state=True, methods=[_method("init", "init", [], static=False)]
    )
    with pytest.raises(RegistryError, match="init method .* must be static"):
        load_registry_schema(_base_registry(nodes=[bad_init]))

    bad_stateless = _minimal_node(
        "BadStateless", methods=[_method("compute", "compute", [], static=False)]
    )
    with pytest.raises(RegistryError, match="stateless node .* must be static"):
        load_registry_schema(_base_registry(nodes=[bad_stateless]))

    cleanup = _method("cleanup", "cleanup", [], static=False)
    with pytest.raises(RegistryError, match="OnlyCleanup.*method other than cleanup"):
        load_registry_schema(_base_registry(nodes=[
            _minimal_node("OnlyCleanup", has_state=True, methods=[cleanup]),
        ]))

    rank3_port = _port("t", "write", "tensor", "F64", ndim=3)
    rank3_node = _minimal_node("Rank3", methods=[_method("compute", "compute", [rank3_port])])
    with pytest.raises(RegistryError, match="<= 2"):
        load_registry_schema(_base_registry(nodes=[rank3_node]))

    ev_ports = [
        _port("ev_mat", "read", "event_tensor_payload", "F64", ndim=2, dims=[2, 3]),
        _port("agg_s", "read", "aggregate_scalar", "F64"),
        _port("agg_t", "read", "aggregate_tensor", "F64", ndim=1, dims=[None]),
        _port("out_ev", "write", "event_tensor", "F64", ndim=1, dims=[4]),
    ]
    rich = load_registry_schema(
        _base_registry(
            nodes=[
                _minimal_node(
                    "TensorWorker",
                    has_state=True,
                    always_live=True,
                    methods=[
                        _method("event", "on_mat", ev_ports, static=False),
                        cleanup,
                    ],
                )
            ]
        )
    )
    node = rich.nodes[0]
    assert node.always_live is True
    assert node.methods[0].event_port == "ev_mat"
    ev_port, agg_s, agg_t, out_ev = node.methods[0].ports
    assert ev_port.is_tensor and ev_port.is_event and not ev_port.is_param
    assert agg_s.is_aggregate and not agg_s.is_tensor
    assert agg_t.is_aggregate and agg_t.is_tensor
    assert out_ev.is_tensor and out_ev.is_event
    assert isinstance(rich.types[0], TypeSpec)


@pytest.mark.parametrize(
    "header",
    [1, "", "/x", "../x", "a//x", 'x"y', "x\n#include <y>", "x y", "café.hpp"],
)
def test_supplied_headers_require_safe_relative_paths(header: object) -> None:
    payload = _base_registry(nodes=[_minimal_node(cpp_header=header)])
    with pytest.raises(RegistryError, match="cpp_header"):
        load_registry_schema(payload)
    if header == "../x":
        type_payload = _base_registry()
        type_payload["types"][0]["cpp_header"] = header
        with pytest.raises(RegistryError, match="cpp_header"):
            load_registry_schema(type_payload)


def test_list_length_binds_inferred_nttp_and_requires_integer_param() -> None:
    p = _port("xs", "read", "aggregate_tensor", "F64", dims=[2], length="n")
    param: JsonObject = {
        "name": "n", "cpp_type": "std::size_t", "type": "u64", "source": "inferred",
    }
    node = _minimal_node(nttp_params=[param], methods=[_method("compute", "compute", [p])])
    spec = load_registry_schema(_base_registry(nodes=[node])).nodes[0]
    assert spec.methods[0].ports[0].length == spec.inferred_nttp_params()[0].name == "n"

    param["source"] = "explicit"
    with pytest.raises(RegistryError, match="must use source='inferred'"):
        load_registry_schema(_base_registry(nodes=[node]))

    p_scalar = _port("xs", "read", "aggregate_scalar", "F64", length="n")
    node_missing = _minimal_node(methods=[_method("compute", "compute", [p_scalar])])
    with pytest.raises(RegistryError, match="length references unknown nttp_param 'n'"):
        load_registry_schema(_base_registry(nodes=[node_missing]))

    node_missing["nttp_params"] = [{"name": "n", "cpp_type": "double", "type": "f64"}]
    with pytest.raises(RegistryError, match="length.*requires integer nttp_param"):
        load_registry_schema(_base_registry(nodes=[node_missing]))


def test_event_tensor_and_nonassignable_ephemeral_rules() -> None:
    with pytest.raises(ValueError, match="only non-event write ports"):
        PortSpec(
            name="bar", type="F64", kind="event_tensor", access="write", dims=(4,), ephemeral=True
        )

    payload = _base_registry(nodes=[_minimal_node("Producer")])
    payload["types"][0]["copy_assignable"] = False
    assert not load_registry_schema(payload).types[0].copy_assignable

    payload["nodes"][0]["methods"][0]["ports"][0]["ephemeral"] = True
    with pytest.raises(RegistryError, match="Producer.*out.*copy-assignable.*F64"):
        load_registry_schema(payload)


def test_unified_v2_cpp_headers_copy_assignable_and_single_writer_ephemeral() -> None:
    eph_out = _port("out", "write", "scalar", "F64", ephemeral=True)
    payload = _base_registry(
        types=[
            {
                "name": "F64", "cpp_type": "double", "kind": "builtin",
                "cpp_header": "tapeout/types.hpp", "copy_assignable": True,
            },
            {
                "name": "Handle", "cpp_type": "app::Handle", "kind": "opaque",
                "cpp_header": "app-v2/handle_impl.h++", "copy_assignable": False,
            },
        ],
        nodes=[
            _minimal_node(
                "Producer",
                cpp_header="app/producer.hpp",
                params=_struct_params(
                    "app::ProducerCfg",
                    (("gain", "f64", "double"),),
                    cpp_header="app/producer_cfg.hpp",
                ),
                methods=[_init_param(), _method("compute", "compute", [eph_out])],
            )
        ],
    )
    spec = load_registry_schema(payload)
    assert spec.types[0].cpp_header == "tapeout/types.hpp"
    assert spec.types[1].copy_assignable is False
    assert spec.types[1].cpp_header == "app-v2/handle_impl.h++"
    assert spec.nodes[0].cpp_header == "app/producer.hpp"
    assert spec.nodes[0].params is not None
    assert spec.nodes[0].params.cpp_header == "app/producer_cfg.hpp"

    with pytest.raises(RegistryError, match="scalar params must not declare cpp_header"):
        load_registry_schema(
            _base_registry(
                nodes=[
                    _minimal_node(
                        "BadScalarHdr",
                        params={"cpp_type": "double", "type": "f64", "cpp_header": "x.hpp"},
                        methods=[_init_param("f64", "p")],
                    )
                ]
            )
        )

    tick_port = _port("tick", "read", "event_payload", "Unit")
    with pytest.raises(RegistryError, match="only one writer"):
        load_registry_schema(
            _base_registry(
                nodes=[
                    _minimal_node(
                        "TwoWriters",
                        methods=[
                            _method("compute", "compute", [eph_out]),
                            _method("event", "on_tick", [tick_port, eph_out]),
                        ],
                    )
                ]
            )
        )


def test_nttp_params_and_immutable_outputs_schema() -> None:
    imm_out = _port("output", "write", "scalar", "F64", immutable=True)
    x_in = _port("x", "read", "scalar", "F64")
    y_out = _port("y", "write", "scalar", "F64")
    payload = _base_registry(
        nodes=[
            _minimal_node(
                "ConstantF64",
                nttp_params=[{"name": "value", "cpp_type": "double", "type": "f64"}],
                methods=[_method("init", "init", [imm_out])],
            ),
            _minimal_node(
                "ScaleBy",
                nttp_params=[{
                    "name": "cfg", "cpp_type": "app::ScaleCfg", "cpp_header": "nodes/scale.hpp",
                    "type": "struct",
                    "fields": [{"name": "factor", "type": "f64", "cpp_type": "double"}],
                }],
                methods=[_method("compute", "compute", [x_in, y_out])],
            ),
        ]
    )
    spec = load_registry_schema(payload)
    assert spec.nodes[0].has_immutable_outputs and spec.nodes[0].nttp_params[0].name == "value"
    assert not spec.nodes[1].has_immutable_outputs and spec.nodes[1].nttp_params[0].is_struct

    str_nttp: JsonObject = {"name": "label", "cpp_type": "std::string", "type": "string"}
    str_node = _minimal_node("StringNttp", nttp_params=[str_nttp])
    with pytest.raises(RegistryError, match="unsupported NTTP scalar type 'string'"):
        load_registry_schema(_base_registry(nodes=[str_node]))

    str_field: JsonObject = {"name": "label", "type": "string", "cpp_type": "std::string"}
    str_cfg: JsonObject = {
        "name": "cfg", "cpp_type": "app::BadCfg", "cpp_header": "nodes/bad.hpp",
        "type": "struct", "fields": [str_field],
    }
    with pytest.raises(RegistryError, match="unsupported NTTP scalar type 'string'"):
        load_registry_schema(
            _base_registry(nodes=[_minimal_node("StringFieldNttp", nttp_params=[str_cfg])])
        )

    with pytest.raises(RegistryError, match="collides with a port name"):
        load_registry_schema(
            _base_registry(
                nodes=[
                    _minimal_node(
                        "CollideNttp",
                        nttp_params=[{"name": "x", "cpp_type": "double", "type": "f64"}],
                        methods=[_method("compute", "compute", [x_in])],
                    )
                ]
            )
        )

    bad_const = _minimal_node("BadConstOut", methods=[_method("compute", "compute", [imm_out])])
    with pytest.raises(RegistryError, match="immutable outputs are only allowed in init"):
        load_registry_schema(_base_registry(nodes=[bad_const]))

    const_read = _minimal_node(
        "ConstOutWithRead", methods=[_method("init", "init", [x_in, imm_out])]
    )
    with pytest.raises(RegistryError, match="cannot take read port"):
        load_registry_schema(_base_registry(nodes=[const_read]))

    i64_field: JsonObject = {"name": "v", "type": "i64", "cpp_type": "std::int64_t"}
    with pytest.raises(RegistryError, match="conflicting parameter schemas"):
        load_registry_schema(
            _base_registry(
                nodes=[
                    _minimal_node(
                        "RuntimeUser",
                        params=_struct_params("app::Shared", (("v", "f64", "double"),)),
                        methods=[_init_param("struct", "p")],
                    ),
                    _minimal_node(
                        "TemplateUser",
                        nttp_params=[{
                            "name": "c", "cpp_type": "app::Shared", "type": "struct",
                            "fields": [i64_field],
                        }],
                    ),
                ]
            )
        )


def test_template_family_contract_schema() -> None:
    """Unified family contract covers parameterized value types and symbolic tensor dims."""
    f64_type: JsonObject = {"name": "F64", "cpp_type": "double", "kind": "builtin"}
    vec_type: JsonObject = {
        "name": "Vec", "cpp_type": "app::Vec", "cpp_header": "nodes/vec.hpp", "kind": "opaque",
        "nttp_params": [{"name": "n", "cpp_type": "std::size_t", "type": "u64"}],
    }
    n_arg: list[JsonObject] = [{"kind": "parameter", "value": "n"}]
    n_inf: JsonObject = {
        "name": "n", "cpp_type": "std::size_t", "type": "u64", "source": "inferred",
    }
    win_exp: JsonObject = {
        "name": "window", "cpp_type": "std::size_t", "type": "u64", "source": "explicit",
    }
    payload = _base_registry(
        types=[f64_type, vec_type],
        nodes=[
            _minimal_node(
                "RollingVector",
                has_state=True,
                nttp_params=[n_inf, win_exp],
                methods=[
                    _method(
                        "compute",
                        "compute",
                        [
                            _port("x", "read", "scalar", "Vec", type_args=n_arg),
                            _port("out", "write", "scalar", "Vec", type_args=n_arg),
                        ],
                        static=False,
                    )
                ],
            ),
            _minimal_node(
                "RollingTensor",
                has_state=True,
                nttp_params=[{"name": "n", "cpp_type": "std::size_t", "type": "u64"}],
                methods=[
                    _method(
                        "compute",
                        "compute",
                        [
                            _port("x", "read", "tensor", "F64", ndim=1, dims=["n"]),
                            _port("out", "write", "tensor", "F64", ndim=1, dims=["n"]),
                        ],
                        static=False,
                    )
                ],
            ),
        ],
    )
    spec = load_registry_schema(payload)
    assert spec.types[1].is_parameterized and spec.types[1].nttp_params[0].source == "explicit"
    rv, rt = spec.nodes
    assert [p.name for p in rv.inferred_nttp_params()] == ["n"]
    assert [p.name for p in rv.explicit_nttp_params()] == ["window"]
    assert [p.name for p in rt.inferred_nttp_params()] == ["n"]

    bare_out = _port("out", "write", "scalar", "Vec")
    bare_node = _minimal_node("BareVec", methods=[_method("compute", "compute", [bare_out])])
    with pytest.raises(RegistryError, match="expecting 1 type_args, got 0"):
        load_registry_schema(_base_registry(types=[f64_type, vec_type], nodes=[bare_node]))

    vec_out = _port("out", "write", "scalar", "Vec", type_args=n_arg)
    with pytest.raises(RegistryError, match="not bound by any input port"):
        load_registry_schema(
            _base_registry(
                types=[f64_type, vec_type],
                nodes=[
                    _minimal_node(
                        "UnboundFill",
                        nttp_params=[n_inf],
                        methods=[_method("compute", "compute", [vec_out])],
                    )
                ],
            )
        )

    bad_nttps: tuple[JsonObject, ...] = (
        {"name": "scale", "cpp_type": "float", "type": "f64"},
        {"name": "count", "cpp_type": "std::uint32_t", "type": "u64"},
    )
    for bad_nttp in bad_nttps:
        with pytest.raises(RegistryError, match="incompatible with declared type"):
            load_registry_schema(
                _base_registry(nodes=[_minimal_node("BadCpp", nttp_params=[bad_nttp])])
            )

    with pytest.raises(RegistryError, match="cannot be a struct type with projected fields"):
        load_registry_schema(
            _base_registry(
                types=[
                    f64_type,
                    {
                        "name": "Sample", "cpp_type": "ns::Sample", "cpp_header": "sample.hpp",
                        "kind": "struct", "fields": [{"name": "x", "type": "F64"}],
                        "nttp_params": [{"name": "n", "cpp_type": "std::size_t", "type": "u64"}],
                    },
                ]
            )
        )
