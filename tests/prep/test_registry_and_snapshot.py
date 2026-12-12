"""Tests for lean node_registry v2 loading and GraphSnapshot round-tripping."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tapeout.ir import (
    DimIndex,
    DimRange,
    EventRef,
    EventTensorSpec,
    ExternalRef,
    FieldAccess,
    Graph,
    NodeCall,
    OutputRef,
    TensorGather,
    TensorIndex,
    TensorReshape,
    TensorSlice,
    TensorSpec,
    TensorTranspose,
    encode_wire_json,
)
from tapeout.prep import (
    MethodDef,
    NodeDef,
    ParamField,
    ParamSchema,
    PortDef,
    TypeDef,
    TypeField,
    load_graph_dict,
    load_graph_json,
    load_registry,
    snapshot_from_graph,
)

# Full fixture matching origin/nodedef/08-registry-dump:cpp/tests/golden/basic_registry.json
BASIC_REGISTRY_V2: dict[str, Any] = {
    "schema_version": 2,
    "types": [
        {
            "name": "BBO",
            "cpp_type": "tapeout_test::BBO",
            "kind": "struct",
            "fields": [
                {"name": "bid", "type": "Level"},
                {"name": "ask", "type": "Level"},
            ],
        },
        {"name": "F64", "cpp_type": "double", "kind": "opaque"},
        {
            "name": "LabelledReading",
            "cpp_type": "tapeout_test::LabelledReading",
            "kind": "opaque",
        },
        {
            "name": "Level",
            "cpp_type": "tapeout_test::Level",
            "kind": "struct",
            "fields": [
                {"name": "price", "type": "F64"},
                {"name": "size", "type": "F64"},
            ],
        },
        {
            "name": "Point2D",
            "cpp_type": "tapeout_test::Point2D",
            "kind": "struct",
            "fields": [
                {"name": "x", "type": "F64"},
                {"name": "y", "type": "F64"},
            ],
        },
        {"name": "Unit", "cpp_type": "tapeout::Unit", "kind": "opaque"},
    ],
    "nodes": [
        {
            "name": "Add",
            "cpp_type": "tapeout_test::Add",
            "has_state": False,
            "methods": [
                {
                    "kind": "compute",
                    "name": "compute",
                    "static": True,
                    "ports": [
                        {"name": "a", "access": "read", "kind": "scalar", "type": "F64"},
                        {"name": "b", "access": "read", "kind": "scalar", "type": "F64"},
                        {"name": "output", "access": "write", "kind": "scalar", "type": "F64"},
                    ],
                }
            ],
        },
        {
            "name": "Constant",
            "cpp_type": "tapeout_test::Constant",
            "has_state": False,
            "params": {
                "cpp_type": "tapeout_test::ConstantInit",
                "type": "struct",
                "fields": [{"name": "value", "type": "f64"}],
            },
            "methods": [
                {
                    "kind": "init",
                    "name": "init",
                    "static": True,
                    "ports": [
                        {
                            "name": "init_data",
                            "access": "read",
                            "kind": "param",
                            "type": "struct",
                        },
                        {"name": "output", "access": "write", "kind": "scalar", "type": "F64"},
                    ],
                }
            ],
        },
        {
            "name": "Counter",
            "cpp_type": "tapeout_test::Counter",
            "has_state": True,
            "params": {"cpp_type": "double", "type": "f64"},
            "methods": [
                {
                    "kind": "init",
                    "name": "init",
                    "static": True,
                    "ports": [
                        {"name": "initial", "access": "read", "kind": "param", "type": "f64"},
                        {"name": "value", "access": "write", "kind": "scalar", "type": "F64"},
                    ],
                },
                {
                    "kind": "event",
                    "name": "on_increment",
                    "static": False,
                    "event_port": "trigger",
                    "ports": [
                        {
                            "name": "trigger",
                            "access": "read",
                            "kind": "event_payload",
                            "type": "Unit",
                        },
                        {"name": "value", "access": "write", "kind": "scalar", "type": "F64"},
                    ],
                },
                {
                    "kind": "event",
                    "name": "on_reset",
                    "static": False,
                    "event_port": "new_value",
                    "ports": [
                        {
                            "name": "new_value",
                            "access": "read",
                            "kind": "event_payload",
                            "type": "F64",
                        },
                        {"name": "value", "access": "write", "kind": "scalar", "type": "F64"},
                    ],
                },
            ],
        },
        {
            "name": "EventLogger",
            "cpp_type": "tapeout_test::EventLogger",
            "has_state": True,
            "methods": [
                {
                    "kind": "init",
                    "name": "init",
                    "static": True,
                    "ports": [
                        {"name": "last", "access": "write", "kind": "scalar", "type": "F64"}
                    ],
                },
                {
                    "kind": "event",
                    "name": "on_log",
                    "static": False,
                    "event_port": "log",
                    "ports": [
                        {
                            "name": "log",
                            "access": "read",
                            "kind": "event_payload",
                            "type": "F64",
                        },
                        {"name": "last", "access": "write", "kind": "scalar", "type": "F64"},
                    ],
                },
            ],
        },
        {
            "name": "Interleaved",
            "cpp_type": "tapeout_test::Interleaved",
            "has_state": False,
            "methods": [
                {
                    "kind": "compute",
                    "name": "compute",
                    "static": True,
                    "ports": [
                        {"name": "negated", "access": "write", "kind": "scalar", "type": "F64"},
                        {"name": "input", "access": "read", "kind": "scalar", "type": "F64"},
                        {"name": "doubled", "access": "write", "kind": "scalar", "type": "F64"},
                    ],
                }
            ],
        },
        {
            "name": "LabelledReadingProducer",
            "cpp_type": "tapeout_test::LabelledReadingProducer",
            "has_state": False,
            "methods": [
                {
                    "kind": "compute",
                    "name": "compute",
                    "static": True,
                    "ports": [
                        {
                            "name": "reading",
                            "access": "write",
                            "kind": "scalar",
                            "type": "LabelledReading",
                        }
                    ],
                }
            ],
        },
        {
            "name": "MidPrice",
            "cpp_type": "tapeout_test::MidPrice",
            "has_state": False,
            "methods": [
                {
                    "kind": "compute",
                    "name": "compute",
                    "static": True,
                    "ports": [
                        {"name": "bbo", "access": "read", "kind": "scalar", "type": "BBO"},
                        {"name": "mid", "access": "write", "kind": "scalar", "type": "F64"},
                    ],
                }
            ],
        },
        {
            "name": "PointProducer",
            "cpp_type": "tapeout_test::PointProducer",
            "has_state": False,
            "methods": [
                {
                    "kind": "compute",
                    "name": "compute",
                    "static": True,
                    "ports": [
                        {"name": "point", "access": "write", "kind": "scalar", "type": "Point2D"}
                    ],
                }
            ],
        },
        {
            "name": "Pulse",
            "cpp_type": "tapeout_test::Pulse",
            "has_state": False,
            "methods": [
                {
                    "kind": "compute",
                    "name": "compute",
                    "static": True,
                    "ports": [
                        {"name": "input", "access": "read", "kind": "scalar", "type": "F64"},
                        {"name": "pulse", "access": "write", "kind": "event", "type": "Unit"},
                    ],
                }
            ],
        },
        {
            "name": "ThresholdAlert",
            "cpp_type": "tapeout_test::ThresholdAlert",
            "has_state": False,
            "methods": [
                {
                    "kind": "compute",
                    "name": "compute",
                    "static": True,
                    "ports": [
                        {"name": "threshold", "access": "read", "kind": "scalar", "type": "F64"},
                        {"name": "value", "access": "read", "kind": "scalar", "type": "F64"},
                        {"name": "output", "access": "write", "kind": "scalar", "type": "F64"},
                        {"name": "alert", "access": "write", "kind": "event", "type": "F64"},
                    ],
                }
            ],
        },
    ],
}


def test_load_basic_registry_v2_and_sources(tmp_path: Path) -> None:
    reg_from_dict = load_registry(BASIC_REGISTRY_V2)
    reg_from_str = load_registry(json.dumps(BASIC_REGISTRY_V2))
    reg_path = tmp_path / "basic_registry.json"
    reg_path.write_text(json.dumps(BASIC_REGISTRY_V2), encoding="utf-8")
    reg_from_path = load_registry(reg_path)

    assert reg_from_dict == reg_from_str == reg_from_path
    assert set(reg_from_dict.types) == {
        "BBO",
        "F64",
        "LabelledReading",
        "Level",
        "Point2D",
        "Unit",
    }
    assert reg_from_dict.require_type("BBO") == TypeDef(
        name="BBO",
        cpp_type="tapeout_test::BBO",
        kind="struct",
        fields=(TypeField("bid", "Level"), TypeField("ask", "Level")),
        has_cleanup=False,
    )
    assert reg_from_dict.require_type("BBO").get_field("bid") == TypeField("bid", "Level")
    assert reg_from_dict.require_type("BBO").get_field("missing") is None

    counter = reg_from_dict.require_node("Counter")
    assert counter.has_state is True
    assert counter.has_params is True
    assert counter.always_live is False
    assert counter.init_method() is not None
    assert counter.compute_method() is None
    assert counter.cleanup_method() is None
    assert [m.name for m in counter.event_methods()] == ["on_increment", "on_reset"]
    # event_payload is normalized to kind="event"
    assert counter.event_methods()[0].ports[0] == PortDef(
        name="trigger", access="read", kind="event", type="Unit"
    )
    assert set(counter.all_read_ports()) == {"initial", "trigger", "new_value"}
    assert set(counter.all_write_ports()) == {"value"}
    assert counter.write_port("value") == PortDef(
        name="value", access="write", kind="scalar", type="F64"
    )
    assert counter.write_port("missing") is None

    # Codegen fixture uses kind="builtin" for F64/Unit
    codegen_fixture = {
        "schema_version": 2,
        "types": [
            {"name": "F64", "cpp_type": "double", "kind": "builtin"},
            {"name": "Unit", "cpp_type": "tapeout::Unit", "kind": "builtin"},
        ],
        "nodes": [BASIC_REGISTRY_V2["nodes"][0]],
    }
    reg_codegen = load_registry(codegen_fixture)
    assert reg_codegen.require_type("F64").kind == "builtin"
    assert reg_codegen.get_node("Missing") is None
    with pytest.raises(KeyError):
        reg_codegen.require_node("Missing")
    with pytest.raises(KeyError):
        reg_codegen.require_type("Missing")


def test_registry_tensors_aggregates_ephemeral_always_live_and_event_port_inference() -> None:
    raw = {
        "schema_version": 2,
        "types": [
            {"name": "F64", "cpp_type": "double", "kind": "builtin"},
            {"name": "Handle", "cpp_type": "app::Handle", "kind": "opaque", "has_cleanup": True},
        ],
        "nodes": [
            {
                "name": "MatrixSink",
                "cpp_type": "app::MatrixSink",
                "has_state": True,
                "always_live": True,
                "methods": [
                    {
                        "kind": "event",
                        "name": "on_mat",
                        "static": False,
                        # Omit event_port to test inference from single tensor_event read port
                        "ports": [
                            {
                                "name": "mat_ev",
                                "access": "read",
                                "kind": "tensor_event",
                                "type": "F64",
                                "ndim": 2,
                                "dims": [None, 4],
                            },
                            {
                                "name": "weights",
                                "access": "read",
                                "kind": "aggregate_tensor",
                                "type": "F64",
                                "ndim": 1,
                                "dims": [4],
                            },
                            {
                                "name": "scalars",
                                "access": "read",
                                "kind": "aggregate",
                                "type": "F64",
                            },
                            {
                                "name": "out",
                                "access": "write",
                                "kind": "tensor",
                                "type": "F64",
                                "ephemeral": True,
                                "ndim": 1,
                                "dims": [4],
                            },
                        ],
                    },
                    {
                        "kind": "cleanup",
                        "name": "cleanup",
                        "static": False,
                        "ports": [],
                    },
                ],
            }
        ],
    }
    reg = load_registry(raw)
    node = reg.require_node("MatrixSink")
    assert isinstance(node, NodeDef)
    assert node.always_live is True
    assert node.has_params is False
    assert node.cleanup_method() == MethodDef(
        kind="cleanup", name="cleanup", static=False, ports=()
    )
    ev_method = node.event_methods()[0]
    assert ev_method.event_port == "mat_ev"
    assert node.read_port("mat_ev") == PortDef(
        name="mat_ev",
        access="read",
        kind="tensor_event",
        type="F64",
        ndim=2,
        dims=(None, 4),
    )
    assert node.write_port("out") == PortDef(
        name="out",
        access="write",
        kind="tensor",
        type="F64",
        ephemeral=True,
        ndim=1,
        dims=(4,),
    )


def test_registry_malformed_rejections() -> None:
    def mutated(fn: Any) -> dict[str, Any]:
        payload = copy.deepcopy(BASIC_REGISTRY_V2)
        fn(payload)
        return payload

    # Bad schema version
    with pytest.raises(ValueError, match="schema_version"):
        load_registry(mutated(lambda d: d.__setitem__("schema_version", 1)))
    with pytest.raises(ValueError, match="schema_version"):
        load_registry(mutated(lambda d: d.__setitem__("schema_version", True)))

    # Duplicate type name
    with pytest.raises(ValueError, match="duplicate type"):
        load_registry(
            mutated(
                lambda d: d["types"].append(
                    {"name": "F64", "cpp_type": "double", "kind": "builtin"}
                )
            )
        )

    # Empty struct fields
    with pytest.raises(ValueError, match="at least one field"):
        load_registry(
            mutated(
                lambda d: d["types"].append(
                    {"name": "Empty", "cpp_type": "Empty", "kind": "struct", "fields": []}
                )
            )
        )

    # Non-struct with fields
    with pytest.raises(ValueError, match="must not declare fields"):
        load_registry(
            mutated(
                lambda d: d["types"].append(
                    {
                        "name": "BadOpaque",
                        "cpp_type": "BadOpaque",
                        "kind": "opaque",
                        "fields": [{"name": "x", "type": "F64"}],
                    }
                )
            )
        )

    # Duplicate struct field
    with pytest.raises(ValueError, match="duplicate field"):
        load_registry(
            mutated(
                lambda d: d["types"].append(
                    {
                        "name": "Dup",
                        "cpp_type": "Dup",
                        "kind": "struct",
                        "fields": [{"name": "x", "type": "F64"}, {"name": "x", "type": "F64"}],
                    }
                )
            )
        )

    # Unknown struct field type
    with pytest.raises(ValueError, match="unknown type"):
        load_registry(
            mutated(
                lambda d: d["types"].append(
                    {
                        "name": "BadRef",
                        "cpp_type": "BadRef",
                        "kind": "struct",
                        "fields": [{"name": "x", "type": "NoSuchType"}],
                    }
                )
            )
        )

    # Direct cyclic struct
    with pytest.raises(ValueError, match="cyclic struct"):
        load_registry(
            mutated(
                lambda d: d["types"].append(
                    {
                        "name": "SelfRef",
                        "cpp_type": "SelfRef",
                        "kind": "struct",
                        "fields": [{"name": "next", "type": "SelfRef"}],
                    }
                )
            )
        )

    # Mutual cyclic structs A -> B -> A
    with pytest.raises(ValueError, match="cyclic struct"):
        load_registry(
            mutated(
                lambda d: d["types"].extend(
                    [
                        {
                            "name": "CycA",
                            "cpp_type": "CycA",
                            "kind": "struct",
                            "fields": [{"name": "b", "type": "CycB"}],
                        },
                        {
                            "name": "CycB",
                            "cpp_type": "CycB",
                            "kind": "struct",
                            "fields": [{"name": "a", "type": "CycA"}],
                        },
                    ]
                )
            )
        )

    # Duplicate node name
    with pytest.raises(ValueError, match="duplicate node"):
        load_registry(mutated(lambda d: d["nodes"].append(copy.deepcopy(d["nodes"][0]))))

    # Duplicate method name within a node
    def dup_method(d: dict[str, Any]) -> None:
        counter = next(n for n in d["nodes"] if n["name"] == "Counter")
        counter["methods"].append(copy.deepcopy(counter["methods"][1]))

    with pytest.raises(ValueError, match="duplicate method"):
        load_registry(mutated(dup_method))

    # Duplicate port name within a method
    def dup_port(d: dict[str, Any]) -> None:
        add = next(n for n in d["nodes"] if n["name"] == "Add")
        add["methods"][0]["ports"].append(
            {"name": "a", "access": "read", "kind": "scalar", "type": "F64"}
        )

    with pytest.raises(ValueError, match="duplicate port"):
        load_registry(mutated(dup_port))

    # Conflicting port across methods on same node (different type)
    def conflict_type(d: dict[str, Any]) -> None:
        counter = next(n for n in d["nodes"] if n["name"] == "Counter")
        counter["methods"][2]["ports"][1]["type"] = "Unit"

    with pytest.raises(ValueError, match="conflicting declarations"):
        load_registry(mutated(conflict_type))

    # Conflicting port across methods on same node (read vs write)
    def conflict_access(d: dict[str, Any]) -> None:
        counter = next(n for n in d["nodes"] if n["name"] == "Counter")
        counter["methods"].append(
            {
                "kind": "compute",
                "name": "compute",
                "static": False,
                "ports": [{"name": "value", "access": "read", "kind": "scalar", "type": "F64"}],
            }
        )

    with pytest.raises(ValueError, match="conflicting declarations"):
        load_registry(mutated(conflict_access))

    # Unknown port value type (non-param)
    def unknown_port_type(d: dict[str, Any]) -> None:
        add = next(n for n in d["nodes"] if n["name"] == "Add")
        add["methods"][0]["ports"][0]["type"] = "MissingType"

    with pytest.raises(ValueError, match="unknown type"):
        load_registry(mutated(unknown_port_type))

    # Ephemeral write port on type with has_cleanup=True
    def ephemeral_cleanup(d: dict[str, Any]) -> None:
        d["types"].append(
            {"name": "Owned", "cpp_type": "Owned", "kind": "opaque", "has_cleanup": True}
        )
        d["nodes"].append(
            {
                "name": "BadEph",
                "cpp_type": "BadEph",
                "has_state": False,
                "methods": [
                    {
                        "kind": "compute",
                        "name": "compute",
                        "static": True,
                        "ports": [
                            {
                                "name": "out",
                                "access": "write",
                                "kind": "scalar",
                                "type": "Owned",
                                "ephemeral": True,
                            }
                        ],
                    }
                ],
            }
        )

    with pytest.raises(ValueError, match="ephemeral"):
        load_registry(mutated(ephemeral_cleanup))

    # Missing event_port when 0 event read ports exist
    def bad_event_infer(d: dict[str, Any]) -> None:
        d["nodes"].append(
            {
                "name": "BadEv",
                "cpp_type": "BadEv",
                "has_state": False,
                "methods": [
                    {
                        "kind": "event",
                        "name": "on_bad",
                        "static": False,
                        "ports": [
                            {"name": "x", "access": "read", "kind": "scalar", "type": "F64"}
                        ],
                    }
                ],
            }
        )

    with pytest.raises(ValueError, match="event read port"):
        load_registry(mutated(bad_event_infer))

    # Non-tensor port declaring ndim
    def bad_ndim(d: dict[str, Any]) -> None:
        add = next(n for n in d["nodes"] if n["name"] == "Add")
        add["methods"][0]["ports"][0]["ndim"] = 1

    with pytest.raises(ValueError, match="must not declare 'ndim'"):
        load_registry(mutated(bad_ndim))

    # Tensor port with ndim != len(dims)
    def mismatched_ndim_dims(d: dict[str, Any]) -> None:
        d["nodes"].append(
            {
                "name": "BadShape",
                "cpp_type": "BadShape",
                "has_state": False,
                "methods": [
                    {
                        "kind": "compute",
                        "name": "compute",
                        "static": True,
                        "ports": [
                            {
                                "name": "m",
                                "access": "read",
                                "kind": "tensor",
                                "type": "F64",
                                "ndim": 2,
                                "dims": [4],
                            }
                        ],
                    }
                ],
            }
        )

    with pytest.raises(ValueError, match="ndim=2"):
        load_registry(mutated(mismatched_ndim_dims))

    # Float schema_version (2.0) rejected
    with pytest.raises(ValueError, match="schema_version"):
        load_registry(mutated(lambda d: d.__setitem__("schema_version", 2.0)))

    # Event read port on non-event methods (init, compute, cleanup) rejected
    for non_ev_kind in ("init", "compute", "cleanup"):
        def bad_non_ev_read(d: dict[str, Any], kind: str = non_ev_kind) -> None:
            d["nodes"].append(
                {
                    "name": f"Bad_{kind}",
                    "cpp_type": f"Bad_{kind}",
                    "has_state": False,
                    "methods": [
                        {
                            "kind": kind,
                            "name": kind,
                            "static": True,
                            "ports": [
                                {
                                    "name": "ev",
                                    "access": "read",
                                    "kind": "event",
                                    "type": "F64",
                                }
                            ],
                        }
                    ],
                }
            )

        with pytest.raises(ValueError, match="must not declare event read port"):
            load_registry(mutated(bad_non_ev_read))

    # Event method declaring >1 event read port rejected (even with explicit event_port)
    def multi_ev_read(d: dict[str, Any]) -> None:
        d["nodes"].append(
            {
                "name": "MultiEvRead",
                "cpp_type": "MultiEvRead",
                "has_state": False,
                "methods": [
                    {
                        "kind": "event",
                        "name": "on_both",
                        "static": False,
                        "event_port": "ev1",
                        "ports": [
                            {"name": "ev1", "access": "read", "kind": "event", "type": "F64"},
                            {
                                "name": "ev2",
                                "access": "read",
                                "kind": "tensor_event",
                                "type": "F64",
                            },
                        ],
                    }
                ],
            }
        )

    with pytest.raises(ValueError, match="exactly 1 event read port"):
        load_registry(mutated(multi_ev_read))

    # Two event methods on the same NodeDef sharing the same event_port rejected
    def shared_event_port(d: dict[str, Any]) -> None:
        d["nodes"].append(
            {
                "name": "SharedEvPort",
                "cpp_type": "SharedEvPort",
                "has_state": True,
                "methods": [
                    {
                        "kind": "event",
                        "name": "on_first",
                        "static": False,
                        "event_port": "trig",
                        "ports": [
                            {"name": "trig", "access": "read", "kind": "event", "type": "F64"}
                        ],
                    },
                    {
                        "kind": "event",
                        "name": "on_second",
                        "static": False,
                        "event_port": "trig",
                        "ports": [
                            {"name": "trig", "access": "read", "kind": "event", "type": "F64"}
                        ],
                    },
                ],
            }
        )

    with pytest.raises(ValueError, match="multiple event methods handling event_port"):
        load_registry(mutated(shared_event_port))


def test_graph_snapshot_round_trip_all_variants() -> None:
    g = Graph()
    g.declare_scalar_external("x", "F64")
    g.declare_scalar_external("bbo", "BBO")
    g.declare_tensor_external("mat", "F64", (2, 3))
    g.declare_trigger_group("fast", ["x", "mat"])

    x = ExternalRef("x")
    bbo = ExternalRef("bbo")
    mat = ExternalRef("mat")

    # 1. FieldAccess (chained BBO -> bid -> price)
    with g.namespace("market"), g.namespace("book"):
        bid_id = g.add_node(FieldAccess(source=bbo, field_name="bid", field_type="Level"))
        g.node_state(bid_id).tag_set.new_tags(g.current_namespace_tags())
        price_id = g.add_node(
            FieldAccess(source=OutputRef(bid_id, "field"), field_name="price", field_type="F64")
        )
        # Register unique names out of sorted order to verify canonical round-trip
        g.register_unique_name(price_id, "z_price")
        g.register_unique_name(price_id, "a_price")

    # 2. TensorIndex
    elem_id = g.add_node(
        TensorIndex(source=TensorSpec(mat, (2, 3)), indices=(1, 2), element_type="F64")
    )

    # 3. TensorSlice (both DimIndex and DimRange with step)
    slice_id = g.add_node(
        TensorSlice(
            source=TensorSpec(mat, (2, 3)),
            dims=(DimIndex(0), DimRange(0, 3, 2)),
            output_shape=(2,),
            element_type="F64",
        )
    )

    # 4. TensorGather
    gather_id = g.add_node(
        TensorGather(
            sources=(
                x,
                OutputRef(price_id, "field"),
                OutputRef(elem_id, "element"),
                EventRef(trigger=x, data=OutputRef(price_id, "field")),
            ),
            shape=(2, 2),
            element_type="F64",
        )
    )

    # 5. TensorReshape
    reshape_id = g.add_node(
        TensorReshape(
            source=TensorSpec(OutputRef(gather_id, "value"), (2, 2)),
            shape=(4,),
            element_type="F64",
        )
    )

    # 6. TensorTranspose
    transpose_id = g.add_node(
        TensorTranspose(
            source=TensorSpec(mat, (2, 3)),
            axes=(1, 0),
            output_shape=(3, 2),
            element_type="F64",
        )
    )

    # 7. NodeCall with all 6 port buckets, nttp_args, params_json (NaN/Inf/ndarray), map_variant
    call_id = g.add_node(
        NodeCall(
            definition="ComplexNode",
            inputs=(("s", OutputRef(price_id, "field")),),
            tensor_inputs=(("t", TensorSpec(OutputRef(transpose_id, "value"), (3, 2))),),
            aggregate_inputs=(("agg", (x, OutputRef(elem_id, "element"))),),
            aggregate_tensor_inputs=(
                (
                    "agg_t",
                    (
                        TensorSpec(OutputRef(slice_id, "value"), (2,)),
                        TensorSpec(OutputRef(reshape_id, "value"), (4,)),
                    ),
                ),
            ),
            events=(("ev", EventRef(trigger=x, data=OutputRef(price_id, "field"))),),
            tensor_events=(
                (
                    "tev",
                    EventTensorSpec(
                        ref=EventRef(trigger=mat, data=OutputRef(transpose_id, "value")),
                        shape=(3, 2),
                    ),
                ),
            ),
            nttp_args=(("Buckets", 16), ("Mode", "fast")),
            params_json=encode_wire_json(
                {
                    "nan_val": float("nan"),
                    "pos_inf": float("inf"),
                    "neg_inf": float("-inf"),
                    "weights": np.array([[1.0, 2.0], [3.0, 4.0]]),
                    "label": "test",
                }
            ),
            map_variant="row_wise",
        )
    )
    g.node_state(call_id).tag_set.new_tags(frozenset({"hot", "strategy/alpha"}))

    g.add_output_ref("scalar_out", OutputRef(call_id, "out"), type_name="F64")
    g.add_output_ref("tensor_out", OutputRef(reshape_id, "value"), type_name="F64", shape=(4,))
    g.add_output_ref(
        "event_out",
        EventRef(trigger=x, data=OutputRef(call_id, "out")),
        type_name="F64",
    )

    snap_direct = snapshot_from_graph(g)
    json_text = g.to_json()
    snap_loaded = load_graph_json(json_text)

    assert snap_loaded == snap_direct
    assert snap_loaded.unique_names[price_id] == ("a_price", "z_price")
    assert snap_loaded.tags[bid_id] == frozenset({"market", "market/book"})
    assert snap_loaded.tags[call_id] == frozenset({"hot", "strategy/alpha"})
    assert snap_loaded.trigger_groups == (("fast", ("x", "mat")),)
    call_node = snap_loaded.nodes[call_id]
    assert isinstance(call_node, NodeCall)
    assert call_node.params_json == (
        '{"label":"test","nan_val":"NaN","neg_inf":"-Infinity","pos_inf":"Infinity",'
        '"weights":{"data":[1.0,3.0,2.0,4.0],"shape":[2,2]}}'
    )


def test_load_graph_rejections() -> None:
    base = {
        "schema_version": 2,
        "externals": [],
        "nodes": [],
        "outputs": [],
        "trigger_groups": [],
    }
    assert load_graph_dict(base).nodes == ()

    # Bad schema_version (int, float, bool)
    with pytest.raises(ValueError, match="schema_version"):
        load_graph_dict({**base, "schema_version": 1})
    with pytest.raises(ValueError, match="schema_version"):
        load_graph_dict({**base, "schema_version": 2.0})
    with pytest.raises(ValueError, match="schema_version"):
        load_graph_dict({**base, "schema_version": True})

    # Raw NaN in JSON rejected strictly
    with pytest.raises(ValueError, match="non-standard JSON constant"):
        load_graph_json('{"schema_version":2,"externals":[],"nodes":[],"outputs":[],"x":NaN}')

    # Duplicate externals
    with pytest.raises(ValueError, match="duplicate external"):
        load_graph_dict(
            {
                **base,
                "externals": [
                    {"name": "a", "kind": "scalar", "type": "F64"},
                    {"name": "a", "kind": "scalar", "type": "F64"},
                ],
            }
        )

    # Scalar external with shape
    with pytest.raises(ValueError, match="must not declare 'shape'"):
        load_graph_dict(
            {
                **base,
                "externals": [{"name": "a", "kind": "scalar", "type": "F64", "shape": [2]}],
            }
        )

    # Unknown node kind
    with pytest.raises(ValueError, match="unsupported node kind"):
        load_graph_dict({**base, "nodes": [{"kind": "Bogus"}]})

    # Non-event link inside NodeCall.events
    with pytest.raises(ValueError, match="event link object"):
        load_graph_dict(
            {
                **base,
                "externals": [{"name": "x", "kind": "scalar", "type": "F64"}],
                "nodes": [
                    {
                        "kind": "NodeCall",
                        "definition": "Counter",
                        "events": {"trigger": {"ext": "x"}},
                    }
                ],
            }
        )

    # Duplicate outputs
    with pytest.raises(ValueError, match="duplicate output"):
        load_graph_dict(
            {
                **base,
                "externals": [{"name": "x", "kind": "scalar", "type": "F64"}],
                "outputs": [
                    {"name": "o", "ref": {"ext": "x"}, "type": "F64"},
                    {"name": "o", "ref": {"ext": "x"}, "type": "F64"},
                ],
            }
        )


def test_params_json_omitted_vs_explicit_null_round_trip() -> None:
    g = Graph()
    omitted_id = g.add_node(NodeCall(definition="Counter", params_json=None))
    explicit_null_id = g.add_node(
        NodeCall(definition="Counter", params_json=encode_wire_json(None))
    )

    live_snap = snapshot_from_graph(g)
    wire_text = g.to_json()
    loaded_snap = load_graph_json(wire_text)

    assert loaded_snap == live_snap

    omitted_node = loaded_snap.nodes[omitted_id]
    null_node = loaded_snap.nodes[explicit_null_id]
    assert isinstance(omitted_node, NodeCall)
    assert isinstance(null_node, NodeCall)
    assert omitted_node.params_json is None
    assert null_node.params_json == "null"

    # Confirm serialized wire JSON distinguishes omitted key vs explicit null
    raw = json.loads(wire_text)
    assert "params_json" not in raw["nodes"][omitted_id]
    assert "params_json" in raw["nodes"][explicit_null_id]
    assert raw["nodes"][explicit_null_id]["params_json"] is None


def test_strict_json_rejects_duplicate_keys_and_overflow_floats(tmp_path: Path) -> None:
    # Duplicate object keys inside NodeCall.inputs in graph.json
    dup_graph_json = (
        '{"schema_version":2,"externals":[{"name":"x","kind":"scalar","type":"F64"},'
        '{"name":"y","kind":"scalar","type":"F64"}],'
        '"nodes":[{"kind":"NodeCall","definition":"Add",'
        '"inputs":{"a":{"ext":"x"},"a":{"ext":"y"}}}],"outputs":[],"trigger_groups":[]}'
    )
    with pytest.raises(ValueError, match="duplicate JSON object key"):
        load_graph_json(dup_graph_json)

    # Duplicate object keys in registry JSON (both str and Path)
    dup_reg_json = '{"schema_version":2,"schema_version":2,"types":[],"nodes":[]}'
    with pytest.raises(ValueError, match="duplicate JSON object key"):
        load_registry(dup_reg_json)
    dup_reg_path = tmp_path / "dup_registry.json"
    dup_reg_path.write_text(dup_reg_json, encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON object key"):
        load_registry(dup_reg_path)

    # Overflowing numeric literals (1e309 and -1e309) rejected in graph.json and registry JSON
    overflow_graph_json = (
        '{"schema_version":2,"externals":[],"nodes":[{"kind":"NodeCall",'
        '"definition":"Counter","params_json":1e309}],"outputs":[],"trigger_groups":[]}'
    )
    with pytest.raises(ValueError, match="non-finite numeric literal"):
        load_graph_json(overflow_graph_json)

    neg_overflow_graph_json = (
        '{"schema_version":2,"externals":[],"nodes":[{"kind":"NodeCall",'
        '"definition":"Counter","params_json":-1e309}],"outputs":[],"trigger_groups":[]}'
    )
    with pytest.raises(ValueError, match="non-finite numeric literal"):
        load_graph_json(neg_overflow_graph_json)

    overflow_reg_json = (
        '{"schema_version":2,"types":[{"name":"F64","cpp_type":"double","kind":"builtin"}],'
        '"nodes":[{"name":"C","cpp_type":"C","has_state":false,'
        '"params":{"cpp_type":"double","type":"f64","bounds":{"max_inc":1e309}},'
        '"methods":[{"kind":"init","name":"init","static":true,'
        '"ports":[{"name":"p","access":"read","kind":"param","type":"f64"}]}]}]}'
    )
    with pytest.raises(ValueError, match="non-finite numeric literal"):
        load_registry(overflow_reg_json)

    # Explicitly quoted wire tokens ("Infinity", "-Infinity", "NaN") remain allowed
    quoted_wire_json = (
        '{"schema_version":2,"externals":[],"nodes":[{"kind":"NodeCall",'
        '"definition":"Counter","params_json":{"pos":"Infinity","neg":"-Infinity","nan":"NaN"}}],'
        '"outputs":[],"trigger_groups":[]}'
    )
    snap = load_graph_json(quoted_wire_json)
    node = snap.nodes[0]
    assert isinstance(node, NodeCall)
    assert node.params_json == '{"nan":"NaN","neg":"-Infinity","pos":"Infinity"}'


def test_registry_param_schema_retention_and_cpp_param_rules() -> None:
    reg = load_registry(BASIC_REGISTRY_V2)

    counter = reg.require_node("Counter")
    assert counter.has_params is True
    assert counter.params == ParamSchema(cpp_type="double", type="f64")

    constant = reg.require_node("Constant")
    assert constant.has_params is True
    assert constant.params == ParamSchema(
        cpp_type="tapeout_test::ConstantInit",
        type="struct",
        fields=(ParamField(name="value", type="f64"),),
    )
    assert constant.params.get_field("value") == ParamField(name="value", type="f64")
    assert constant.params.get_field("missing") is None

    add_node = reg.require_node("Add")
    assert add_node.has_params is False
    assert add_node.params is None

    # Rich struct ParamSchema with defaults, bounds, vec<T>, tensor<...>, and nested struct
    rich_reg = load_registry(
        {
            "schema_version": 2,
            "types": [{"name": "F64", "cpp_type": "double", "kind": "builtin"}],
            "nodes": [
                {
                    "name": "RichConfigNode",
                    "cpp_type": "app::RichConfigNode",
                    "has_state": True,
                    "params": {
                        "cpp_type": "app::RichConfig",
                        "type": "struct",
                        "fields": [
                            {
                                "name": "alpha",
                                "type": "f64",
                                "default": 0.5,
                                "bounds": {"min_exc": 0.0, "max_inc": 1.0},
                            },
                            {
                                "name": "weights",
                                "type": "vec<f64>",
                                "bounds": {"non_empty": True},
                            },
                            {
                                "name": "kernel",
                                "type": "tensor<f64, 2, 3>",
                            },
                            {
                                "name": "nested",
                                "type": "struct",
                                "fields": [
                                    {
                                        "name": "mode",
                                        "type": "string",
                                        "bounds": {"allowed_values": ["fast", "exact"]},
                                    }
                                ],
                            },
                        ],
                    },
                    "methods": [
                        {
                            "kind": "init",
                            "name": "init",
                            "static": True,
                            "ports": [
                                {
                                    "name": "cfg",
                                    "access": "read",
                                    "kind": "param",
                                    "type": "struct",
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
    rich = rich_reg.require_node("RichConfigNode")
    assert rich.params is not None
    assert rich.params.get_field("alpha") == ParamField(
        name="alpha",
        type="f64",
        has_default=True,
        default=0.5,
        bounds={"min_exc": 0.0, "max_inc": 1.0},
    )
    nested_field = rich.params.get_field("nested")
    assert nested_field is not None
    assert nested_field.get_field("mode") == ParamField(
        name="mode",
        type="string",
        bounds={"allowed_values": ("fast", "exact")},
    )

    def mutated(fn: Any) -> dict[str, Any]:
        payload = copy.deepcopy(BASIC_REGISTRY_V2)
        fn(payload)
        return payload

    # 1. Reject param port on non-init methods (compute, event, cleanup)
    for bad_kind in ("compute", "event", "cleanup"):
        def add_non_init_param(d: dict[str, Any], kind: str = bad_kind) -> None:
            ports: list[dict[str, Any]] = [
                {"name": "p", "access": "read", "kind": "param", "type": "f64"}
            ]
            method: dict[str, Any] = {
                "kind": kind,
                "name": f"m_{kind}",
                "static": True,
                "ports": ports,
            }
            if kind == "event":
                ports.append(
                    {"name": "ev", "access": "read", "kind": "event_payload", "type": "Unit"}
                )
                method["event_port"] = "ev"
            d["nodes"].append(
                {
                    "name": f"BadParam_{kind}",
                    "cpp_type": f"BadParam_{kind}",
                    "has_state": False,
                    "params": {"cpp_type": "double", "type": "f64"},
                    "methods": [method],
                }
            )

        with pytest.raises(ValueError, match="non-init method.*must not declare param port"):
            load_registry(mutated(add_non_init_param))

    # 2. Reject more than one param port on init
    def two_init_params(d: dict[str, Any]) -> None:
        d["nodes"].append(
            {
                "name": "TwoParams",
                "cpp_type": "TwoParams",
                "has_state": False,
                "params": {"cpp_type": "double", "type": "f64"},
                "methods": [
                    {
                        "kind": "init",
                        "name": "init",
                        "static": True,
                        "ports": [
                            {"name": "p1", "access": "read", "kind": "param", "type": "f64"},
                            {"name": "p2", "access": "read", "kind": "param", "type": "f64"},
                        ],
                    }
                ],
            }
        )

    with pytest.raises(ValueError, match="at most 1 param port"):
        load_registry(mutated(two_init_params))

    # 3a. Reject param port whose type disagrees with params.type
    def mismatched_param_type(d: dict[str, Any]) -> None:
        counter_node = next(n for n in d["nodes"] if n["name"] == "Counter")
        counter_node["methods"][0]["ports"][0]["type"] = "i64"

    with pytest.raises(ValueError, match="disagrees with params.type"):
        load_registry(mutated(mismatched_param_type))

    # 3b. Reject params block with no init param port
    def params_without_port(d: dict[str, Any]) -> None:
        add_n = next(n for n in d["nodes"] if n["name"] == "Add")
        add_n["params"] = {"cpp_type": "double", "type": "f64"}

    with pytest.raises(ValueError, match="no init param port"):
        load_registry(mutated(params_without_port))

    # 3c. Reject init param port with no params block
    def port_without_params(d: dict[str, Any]) -> None:
        counter_node = next(n for n in d["nodes"] if n["name"] == "Counter")
        del counter_node["params"]

    with pytest.raises(ValueError, match="without 'params' schema"):
        load_registry(mutated(port_without_params))

    # 3d. Keep param types strictly separate from graph value types (e.g. "F64" rejected as param)
    def value_type_as_param(d: dict[str, Any]) -> None:
        counter_node = next(n for n in d["nodes"] if n["name"] == "Counter")
        counter_node["params"]["type"] = "F64"
        counter_node["methods"][0]["ports"][0]["type"] = "F64"

    with pytest.raises(ValueError, match="invalid parameter type"):
        load_registry(mutated(value_type_as_param))


def test_registry_rejects_duplicate_cpp_type_in_both_orders() -> None:
    count_type = {"name": "Count", "cpp_type": "int", "kind": "opaque"}
    i32_type = {"name": "I32", "cpp_type": "int", "kind": "opaque"}

    for types_list in ([count_type, i32_type], [i32_type, count_type]):
        with pytest.raises(ValueError, match="share the C\\+\\+ type 'int'"):
            load_registry(
                {
                    "schema_version": 2,
                    "types": types_list,
                    "nodes": [],
                }
            )

