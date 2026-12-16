"""Tests for the shared neutral v2 registry schema (tapeout.registry)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from tapeout.codegen import load_registry as load_codegen_registry
from tapeout.registry import (
    F32_MAX,
    MethodSpec,
    NodeSpec,
    ParamBounds,
    ParamFieldSpec,
    ParamsSpec,
    PortSpec,
    RegistryError,
    RegistrySpec,
    TypeSpec,
    load_registry_schema,
)

BASIC_REGISTRY_PATH = (
    Path(__file__).resolve().parent.parent / "cpp" / "tests" / "golden" / "basic_registry.json"
)


def _minimal_node(
    name: str = "N",
    *,
    cpp_type: str | None = None,
    has_state: bool = False,
    params: dict[str, Any] | None = None,
    methods: list[dict[str, Any]] | None = None,
    **extra: Any,
) -> dict[str, Any]:
    node: dict[str, Any] = {
        "name": name,
        "cpp_type": cpp_type or f"app::{name}",
        "has_state": has_state,
        "methods": methods
        if methods is not None
        else [
            {
                "kind": "compute",
                "name": "compute",
                "static": True,
                "ports": [{"name": "out", "access": "write", "kind": "scalar", "type": "F64"}],
            }
        ],
        **extra,
    }
    if params is not None:
        node["params"] = params
    return node


def _base_registry(
    *,
    types: list[dict[str, Any]] | None = None,
    nodes: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "schema_version": 2,
        "types": types
        if types is not None
        else [
            {"name": "F64", "cpp_type": "double", "kind": "builtin"},
            {"name": "Unit", "cpp_type": "tapeout::Unit", "kind": "opaque"},
        ],
        "nodes": nodes if nodes is not None else [],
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
    payload = _base_registry(
        nodes=[
            _minimal_node(
                "BadEmpty",
                params={"cpp_type": "app::EmptyCfg", "type": "struct", "fields": []},
                methods=[
                    {
                        "kind": "init",
                        "name": "init",
                        "static": True,
                        "ports": [
                            {"name": "cfg", "access": "read", "kind": "param", "type": "struct"}
                        ],
                    }
                ],
            )
        ],
    )
    with pytest.raises(RegistryError, match="non-empty list"):
        load_registry_schema(payload)
    with pytest.raises(RegistryError, match="non-empty list"):
        load_codegen_registry(payload)


def test_huge_integer_in_float_bounds_and_allowed_values_raises_contextual_registry_error() -> None:
    huge_int = 10**400

    for bound_key, bound_val in (
        ("min_inc", huge_int),
        ("max_exc", huge_int),
        ("allowed_values", [1.0, huge_int]),
    ):
        # Top-level scalar param
        scalar_payload = _base_registry(
            nodes=[
                _minimal_node(
                    "HugeScalarNode",
                    params={
                        "cpp_type": "double",
                        "type": "f64",
                        "bounds": {bound_key: bound_val},
                    },
                    methods=[
                        {
                            "kind": "init",
                            "name": "init",
                            "static": True,
                            "ports": [
                                {"name": "p", "access": "read", "kind": "param", "type": "f64"}
                            ],
                        }
                    ],
                )
            ]
        )
        raw_json = json.dumps(scalar_payload)
        with pytest.raises(RegistryError, match=r"HugeScalarNode.*overflows finite float"):
            load_registry_schema(raw_json)

        # Struct field param
        struct_payload = _base_registry(
            nodes=[
                _minimal_node(
                    "HugeStructNode",
                    params={
                        "cpp_type": "app::Cfg",
                        "type": "struct",
                        "fields": [
                            {
                                "name": "gain",
                                "type": "f64",
                                "cpp_type": "double",
                                "bounds": {bound_key: bound_val},
                            }
                        ],
                    },
                    methods=[
                        {
                            "kind": "init",
                            "name": "init",
                            "static": True,
                            "ports": [
                                {"name": "cfg", "access": "read", "kind": "param", "type": "struct"}
                            ],
                        }
                    ],
                )
            ]
        )
        with pytest.raises(RegistryError, match=r"HugeStructNode.*gain.*overflows finite float"):
            load_registry_schema(struct_payload)


def test_param_bounds_typed_dataclass_and_f32_limits() -> None:
    payload = _base_registry(
        nodes=[
            _minimal_node(
                "Bounded",
                params={
                    "cpp_type": "app::BoundedCfg",
                    "type": "struct",
                    "fields": [
                        {
                            "name": "scale",
                            "type": "f32",
                            "cpp_type": "float",
                            "bounds": {"min_inc": 0.0, "max_inc": F32_MAX},
                        },
                        {
                            "name": "mode",
                            "type": "string",
                            "cpp_type": "std::string",
                            "bounds": {"non_empty": True, "allowed_values": ["fast", "safe"]},
                        },
                    ],
                },
                methods=[
                    {
                        "kind": "init",
                        "name": "init",
                        "static": True,
                        "ports": [
                            {"name": "cfg", "access": "read", "kind": "param", "type": "struct"}
                        ],
                    }
                ],
            )
        ]
    )
    spec = load_registry_schema(payload)
    params = spec.nodes[0].params
    assert params is not None
    assert params.fields[0].bounds == ParamBounds(min_inc=0.0, max_inc=F32_MAX)
    assert params.fields[1].bounds == ParamBounds(non_empty=True, allowed_values=("fast", "safe"))

    # f32 bound overflow rejected
    overflow_payload = _base_registry(
        nodes=[
            _minimal_node(
                "F32Overflow",
                params={"cpp_type": "float", "type": "f32", "bounds": {"max_inc": 1e100}},
                methods=[
                    {
                        "kind": "init",
                        "name": "init",
                        "static": True,
                        "ports": [{"name": "x", "access": "read", "kind": "param", "type": "f32"}],
                    }
                ],
            )
        ]
    )
    with pytest.raises(RegistryError, match=r"F32Overflow.*overflows target float"):
        load_registry_schema(overflow_payload)


def test_value_type_uniqueness_and_struct_acyclicity() -> None:
    # Duplicate cpp_type in both orders
    for types in (
        [
            {"name": "Count", "cpp_type": "int", "kind": "builtin"},
            {"name": "I32", "cpp_type": "int", "kind": "builtin"},
        ],
        [
            {"name": "I32", "cpp_type": "int", "kind": "builtin"},
            {"name": "Count", "cpp_type": "int", "kind": "builtin"},
        ],
    ):
        with pytest.raises(RegistryError, match="share C\\+\\+ type 'int'"):
            load_registry_schema(_base_registry(types=types))

    # Cyclic struct
    with pytest.raises(RegistryError, match="cyclic struct"):
        load_registry_schema(
            _base_registry(
                types=[
                    {
                        "name": "A",
                        "cpp_type": "app::A",
                        "kind": "struct",
                        "fields": [{"name": "b", "type": "B"}],
                    },
                    {
                        "name": "B",
                        "cpp_type": "app::B",
                        "kind": "struct",
                        "fields": [{"name": "a", "type": "A"}],
                    },
                ]
            )
        )

    # Empty struct value type rejected
    with pytest.raises(RegistryError, match="non-empty list"):
        load_registry_schema(
            _base_registry(
                types=[{"name": "Empty", "cpp_type": "app::Empty", "kind": "struct", "fields": []}]
            )
        )


def test_cross_node_param_cpp_type_structural_agreement() -> None:
    cpp_for = {"f64": "double", "bool": "bool"}

    def _pair(first_type: str, second_type: str) -> dict[str, Any]:
        return _base_registry(
            nodes=[
                _minimal_node(
                    "N1",
                    params={
                        "cpp_type": "app::Config",
                        "type": "struct",
                        "fields": [
                            {"name": "value", "type": first_type, "cpp_type": cpp_for[first_type]}
                        ],
                    },
                    methods=[
                        {
                            "kind": "init",
                            "name": "init",
                            "static": True,
                            "ports": [
                                {"name": "cfg", "access": "read", "kind": "param", "type": "struct"}
                            ],
                        }
                    ],
                ),
                _minimal_node(
                    "N2",
                    params={
                        "cpp_type": "app::Config",
                        "type": "struct",
                        "fields": [
                            {"name": "value", "type": second_type, "cpp_type": cpp_for[second_type]}
                        ],
                    },
                    methods=[
                        {
                            "kind": "init",
                            "name": "init",
                            "static": True,
                            "ports": [
                                {"name": "cfg", "access": "read", "kind": "param", "type": "struct"}
                            ],
                        }
                    ],
                ),
            ]
        )

    assert len(load_registry_schema(_pair("f64", "f64")).nodes) == 2
    with pytest.raises(RegistryError, match="conflicting parameter schemas"):
        load_registry_schema(_pair("f64", "bool"))
    with pytest.raises(RegistryError, match="conflicting parameter schemas"):
        load_registry_schema(_pair("bool", "f64"))


def test_node_method_port_tensor_and_ephemeral_rules() -> None:
    # Empty methods rejected
    with pytest.raises(RegistryError, match="non-empty list"):
        load_registry_schema(_base_registry(nodes=[_minimal_node("Empty", methods=[])]))

    # Non-static init rejected
    with pytest.raises(RegistryError, match="init method .* must be static"):
        load_registry_schema(
            _base_registry(
                nodes=[
                    _minimal_node(
                        "BadInit",
                        has_state=True,
                        methods=[{"kind": "init", "name": "init", "static": False, "ports": []}],
                    )
                ]
            )
        )

    # Non-static compute on stateless node rejected
    with pytest.raises(RegistryError, match="stateless node .* must be static"):
        load_registry_schema(
            _base_registry(
                nodes=[
                    _minimal_node(
                        "BadStateless",
                        has_state=False,
                        methods=[
                            {"kind": "compute", "name": "compute", "static": False, "ports": []}
                        ],
                    )
                ]
            )
        )

    # ephemeral + has_cleanup rejected
    with pytest.raises(RegistryError, match="ephemeral=True and has_cleanup=True"):
        load_registry_schema(
            _base_registry(nodes=[_minimal_node("BadEph", ephemeral=True, has_cleanup=True)])
        )

    # ephemeral write port on has_cleanup type rejected
    with pytest.raises(RegistryError, match="cannot be ephemeral"):
        load_registry_schema(
            _base_registry(
                types=[
                    {
                        "name": "Handle",
                        "cpp_type": "app::Handle",
                        "kind": "opaque",
                        "has_cleanup": True,
                    }
                ],
                nodes=[
                    _minimal_node(
                        "BadPortEph",
                        methods=[
                            {
                                "kind": "compute",
                                "name": "compute",
                                "static": True,
                                "ports": [
                                    {
                                        "name": "h",
                                        "access": "write",
                                        "kind": "scalar",
                                        "type": "Handle",
                                        "ephemeral": True,
                                    }
                                ],
                            }
                        ],
                    )
                ],
            )
        )

    # Tensor ndim must be 1 or 2
    with pytest.raises(RegistryError, match="<= 2"):
        load_registry_schema(
            _base_registry(
                nodes=[
                    _minimal_node(
                        "Rank3",
                        methods=[
                            {
                                "kind": "compute",
                                "name": "compute",
                                "static": True,
                                "ports": [
                                    {
                                        "name": "t",
                                        "access": "write",
                                        "kind": "tensor",
                                        "type": "F64",
                                        "ndim": 3,
                                    }
                                ],
                            }
                        ],
                    )
                ]
            )
        )

    # Valid tensor, aggregate, event_tensor, and cleanup node parses cleanly
    rich = load_registry_schema(
        _base_registry(
            nodes=[
                _minimal_node(
                    "TensorWorker",
                    has_state=True,
                    always_live=True,
                    has_cleanup=True,
                    methods=[
                        {
                            "kind": "event",
                            "name": "on_mat",
                            "static": False,
                            "ports": [
                                {
                                    "name": "ev_mat",
                                    "access": "read",
                                    "kind": "event_tensor_payload",
                                    "type": "F64",
                                    "ndim": 2,
                                    "dims": [2, 3],
                                },
                                {
                                    "name": "agg_s",
                                    "access": "read",
                                    "kind": "aggregate_scalar",
                                    "type": "F64",
                                },
                                {
                                    "name": "agg_t",
                                    "access": "read",
                                    "kind": "aggregate_tensor",
                                    "type": "F64",
                                    "ndim": 1,
                                    "dims": [None],
                                },
                                {
                                    "name": "out_ev",
                                    "access": "write",
                                    "kind": "event_tensor",
                                    "type": "F64",
                                    "ndim": 1,
                                    "dims": [4],
                                },
                            ],
                        },
                        {"kind": "cleanup", "name": "cleanup", "static": False, "ports": []},
                    ],
                )
            ]
        )
    )
    node = rich.nodes[0]
    assert node.always_live is True
    assert node.has_cleanup is True
    assert node.methods[0].event_port == "ev_mat"
    ev_port, agg_s, agg_t, out_ev = node.methods[0].ports
    assert ev_port.is_tensor and ev_port.is_event and not ev_port.is_param
    assert agg_s.is_aggregate and not agg_s.is_tensor
    assert agg_t.is_aggregate and agg_t.is_tensor
    assert out_ev.is_tensor and out_ev.is_event
    assert isinstance(rich.types[0], TypeSpec)


@pytest.mark.parametrize(
    "header",
    [
        1, "", ".", "/x", "C:/x", "a\\x", "../x", "a/../x", "./x", "a/./x", "a//x", "a/",
        'x"y', "x>y", "x\n#include <y>", "x\0y", "x y", "café.hpp",
    ],
)
@pytest.mark.parametrize("section", ["types", "nodes"])
def test_supplied_headers_require_safe_relative_paths(section: str, header: object) -> None:
    payload = _base_registry(nodes=[_minimal_node()])
    payload[section][0]["cpp_header"] = header
    with pytest.raises(RegistryError, match="cpp_header"):
        load_registry_schema(payload)


def test_nonassignable_type_allows_ordinary_but_not_ephemeral_output() -> None:
    payload = _base_registry(nodes=[_minimal_node("Producer")])
    payload["types"][0]["copy_assignable"] = False
    assert not load_registry_schema(payload).types[0].copy_assignable

    payload["nodes"][0]["methods"][0]["ports"][0]["ephemeral"] = True
    with pytest.raises(RegistryError, match="Producer.*out.*copy-assignable.*F64"):
        load_registry_schema(payload)


def test_unified_v2_cpp_headers_copy_assignable_and_single_writer_ephemeral() -> None:
    payload = _base_registry(
        types=[
            {
                "name": "F64",
                "cpp_type": "double",
                "kind": "builtin",
                "cpp_header": "tapeout/types.hpp",
                "copy_assignable": True,
            },
            {
                "name": "Handle",
                "cpp_type": "app::Handle",
                "kind": "opaque",
                "cpp_header": "app-v2/handle_impl.h++",
                "copy_assignable": False,
            },
        ],
        nodes=[
            _minimal_node(
                "Producer",
                cpp_header="app/producer.hpp",
                params={
                    "cpp_type": "app::ProducerCfg",
                    "type": "struct",
                    "cpp_header": "app/producer_cfg.hpp",
                    "fields": [{"name": "gain", "type": "f64", "cpp_type": "double"}],
                },
                methods=[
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
                        "static": True,
                        "ports": [
                            {
                                "name": "out",
                                "access": "write",
                                "kind": "scalar",
                                "type": "F64",
                                "ephemeral": True,
                            }
                        ],
                    },
                ],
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

    # Scalar params must not declare cpp_header.
    with pytest.raises(RegistryError, match="scalar params must not declare cpp_header"):
        load_registry_schema(
            _base_registry(
                nodes=[
                    _minimal_node(
                        "BadScalarHdr",
                        params={"cpp_type": "double", "type": "f64", "cpp_header": "x.hpp"},
                        methods=[
                            {
                                "kind": "init",
                                "name": "init",
                                "static": True,
                                "ports": [
                                    {
                                        "name": "p",
                                        "access": "read",
                                        "kind": "param",
                                        "type": "f64",
                                    }
                                ],
                            }
                        ],
                    )
                ]
            )
        )

    # Ephemeral outputs may only have a single writer method.
    with pytest.raises(RegistryError, match="only one writer"):
        load_registry_schema(
            _base_registry(
                nodes=[
                    _minimal_node(
                        "TwoWriters",
                        methods=[
                            {
                                "kind": "compute",
                                "name": "compute",
                                "static": True,
                                "ports": [
                                    {
                                        "name": "out",
                                        "access": "write",
                                        "kind": "scalar",
                                        "type": "F64",
                                        "ephemeral": True,
                                    }
                                ],
                            },
                            {
                                "kind": "event",
                                "name": "on_tick",
                                "static": True,
                                "ports": [
                                    {
                                        "name": "tick",
                                        "access": "read",
                                        "kind": "event_payload",
                                        "type": "Unit",
                                    },
                                    {
                                        "name": "out",
                                        "access": "write",
                                        "kind": "scalar",
                                        "type": "F64",
                                        "ephemeral": True,
                                    },
                                ],
                            },
                        ],
                    )
                ]
            )
        )


def test_nttp_params_and_immutable_outputs_schema() -> None:
    payload = _base_registry(
        nodes=[
            _minimal_node(
                "ConstantF64",
                nttp_params=[{"name": "value", "cpp_type": "double", "type": "f64"}],
                methods=[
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
                            },
                        ],
                    }
                ],
            ),
            _minimal_node(
                "ScaleBy",
                nttp_params=[
                    {
                        "name": "cfg",
                        "cpp_type": "app::ScaleCfg",
                        "cpp_header": "nodes/scale.hpp",
                        "type": "struct",
                        "fields": [{"name": "factor", "type": "f64", "cpp_type": "double"}],
                    }
                ],
                methods=[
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
            ),
        ]
    )
    spec = load_registry_schema(payload)
    assert spec.nodes[0].has_immutable_outputs
    assert spec.nodes[0].nttp_params[0].name == "value"
    assert not spec.nodes[1].has_immutable_outputs
    assert spec.nodes[1].nttp_params[0].is_struct

    # String NTTP scalar rejected (not a C++20 structural type)
    with pytest.raises(RegistryError, match="unsupported NTTP scalar type 'string'"):
        load_registry_schema(
            _base_registry(
                nodes=[
                    _minimal_node(
                        "StringNttp",
                        nttp_params=[
                            {"name": "label", "cpp_type": "std::string", "type": "string"}
                        ],
                    )
                ]
            )
        )

    # String field in NTTP struct rejected
    with pytest.raises(RegistryError, match="unsupported NTTP scalar type 'string'"):
        load_registry_schema(
            _base_registry(
                nodes=[
                    _minimal_node(
                        "StringFieldNttp",
                        nttp_params=[
                            {
                                "name": "cfg",
                                "cpp_type": "app::BadCfg",
                                "cpp_header": "nodes/bad.hpp",
                                "type": "struct",
                                "fields": [
                                    {"name": "label", "type": "string", "cpp_type": "std::string"}
                                ],
                            }
                        ],
                    )
                ]
            )
        )

    # NTTP name colliding with a port name rejected
    with pytest.raises(RegistryError, match="collides with a port name"):
        load_registry_schema(
            _base_registry(
                nodes=[
                    _minimal_node(
                        "CollideNttp",
                        nttp_params=[{"name": "x", "cpp_type": "double", "type": "f64"}],
                        methods=[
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
                                    }
                                ],
                            }
                        ],
                    )
                ]
            )
        )

    # Immutable output in compute rejected
    with pytest.raises(RegistryError, match="immutable outputs are only allowed in init"):
        load_registry_schema(
            _base_registry(
                nodes=[
                    _minimal_node(
                        "BadConstOut",
                        methods=[
                            {
                                "kind": "compute",
                                "name": "compute",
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
                    )
                ]
            )
        )

    # Read port on ConstOut init rejected
    with pytest.raises(RegistryError, match="cannot take read port"):
        load_registry_schema(
            _base_registry(
                nodes=[
                    _minimal_node(
                        "ConstOutWithRead",
                        methods=[
                            {
                                "kind": "init",
                                "name": "init",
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
                                        "immutable": True,
                                    },
                                ],
                            }
                        ],
                    )
                ]
            )
        )

    # Cross-node conflict between runtime params struct and nttp_params struct rejected
    with pytest.raises(RegistryError, match="conflicting parameter schemas"):
        load_registry_schema(
            _base_registry(
                nodes=[
                    _minimal_node(
                        "RuntimeUser",
                        params={
                            "cpp_type": "app::Shared",
                            "type": "struct",
                            "fields": [{"name": "v", "type": "f64", "cpp_type": "double"}],
                        },
                        methods=[
                            {
                                "kind": "init",
                                "name": "init",
                                "static": True,
                                "ports": [
                                    {
                                        "name": "p",
                                        "access": "read",
                                        "kind": "param",
                                        "type": "struct",
                                    }
                                ],
                            }
                        ],
                    ),
                    _minimal_node(
                        "TemplateUser",
                        nttp_params=[
                            {
                                "name": "c",
                                "cpp_type": "app::Shared",
                                "type": "struct",
                                "fields": [
                                    {"name": "v", "type": "i64", "cpp_type": "std::int64_t"}
                                ],
                            }
                        ],
                    ),
                ]
            )
        )


def test_template_family_contract_schema() -> None:
    """Unified family contract covers parameterized value types and symbolic tensor dims."""
    vec_type = {
        "name": "Vec",
        "cpp_type": "app::Vec",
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
    }
    payload = _base_registry(
        types=[
            {"name": "F64", "cpp_type": "double", "kind": "builtin"},
            vec_type,
        ],
        nodes=[
            _minimal_node(
                "RollingVector",
                has_state=True,
                nttp_params=[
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
                methods=[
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
            ),
            _minimal_node(
                "RollingTensor",
                has_state=True,
                nttp_params=[
                    {"name": "n", "cpp_type": "std::size_t", "type": "u64"},
                    {
                        "name": "window",
                        "cpp_type": "std::size_t",
                        "type": "u64",
                        "bounds": {"min_inc": 1},
                    },
                ],
                methods=[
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
            ),
        ],
    )
    spec = load_registry_schema(payload)
    assert spec.types[1].is_parameterized
    rv = spec.nodes[0]
    assert [p.name for p in rv.inferred_nttp_params()] == ["n"]
    assert [p.name for p in rv.explicit_nttp_params()] == ["window"]
    rt = spec.nodes[1]
    assert [p.name for p in rt.inferred_nttp_params()] == ["n"]
    assert [p.name for p in rt.explicit_nttp_params()] == ["window"]

    # Bare parameterized ValueType without type_args is rejected (fixes bare Vec trap)
    with pytest.raises(RegistryError, match="expecting 1 type_args, got 0"):
        load_registry_schema(
            _base_registry(
                types=[{"name": "F64", "cpp_type": "double", "kind": "builtin"}, vec_type],
                nodes=[
                    _minimal_node(
                        "BareVec",
                        methods=[
                            {
                                "kind": "compute",
                                "name": "compute",
                                "static": True,
                                "ports": [
                                    {
                                        "name": "out",
                                        "access": "write",
                                        "kind": "scalar",
                                        "type": "Vec",
                                    }
                                ],
                            }
                        ],
                    )
                ],
            )
        )

    # Unbound inferred NTTP parameter is rejected
    with pytest.raises(RegistryError, match="not bound by any input port"):
        load_registry_schema(
            _base_registry(
                types=[{"name": "F64", "cpp_type": "double", "kind": "builtin"}, vec_type],
                nodes=[
                    _minimal_node(
                        "UnboundFill",
                        nttp_params=[
                            {
                                "name": "n",
                                "cpp_type": "std::size_t",
                                "type": "u64",
                                "source": "inferred",
                            }
                        ],
                        methods=[
                            {
                                "kind": "compute",
                                "name": "compute",
                                "static": True,
                                "ports": [
                                    {
                                        "name": "out",
                                        "access": "write",
                                        "kind": "scalar",
                                        "type": "Vec",
                                        "type_args": [{"kind": "parameter", "value": "n"}],
                                    }
                                ],
                            }
                        ],
                    )
                ],
            )
        )

    # Mismatched (type, cpp_type) scalar parameter metadata is rejected
    with pytest.raises(RegistryError, match="incompatible with declared type"):
        load_registry_schema(
            _base_registry(
                nodes=[
                    _minimal_node(
                        "BadScalarCppType",
                        nttp_params=[{"name": "scale", "cpp_type": "float", "type": "f64"}],
                    )
                ]
            )
        )

    with pytest.raises(RegistryError, match="incompatible with declared type"):
        load_registry_schema(
            _base_registry(
                nodes=[
                    _minimal_node(
                        "BadUint32CppType",
                        nttp_params=[
                            {"name": "count", "cpp_type": "std::uint32_t", "type": "u64"}
                        ],
                    )
                ]
            )
        )

    # Parameterized struct value types with projected fields are rejected at schema validation
    with pytest.raises(RegistryError, match="cannot be a struct type with projected fields"):
        load_registry_schema(
            _base_registry(
                types=[
                    {"name": "F64", "cpp_type": "double", "kind": "builtin"},
                    {
                        "name": "Sample",
                        "cpp_type": "ns::Sample",
                        "cpp_header": "sample.hpp",
                        "kind": "struct",
                        "fields": [{"name": "x", "type": "F64"}],
                        "nttp_params": [{"name": "n", "cpp_type": "std::size_t", "type": "u64"}],
                    },
                ]
            )
        )
