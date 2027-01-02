"""End-to-end tests for tapeout.codegen against C++ basic_registry.json and adversarial cases."""

from __future__ import annotations

import ast
import importlib.util
import inspect
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, get_type_hints

import numpy as np
import pytest
from pydantic import BaseModel, ValidationError

from tapeout import ExternalRef, Graph, NodeCall, Tensor, per_element
from tapeout.codegen import (
    generate_bundle,
    generate_nodes_code,
    generate_params_code,
    generate_types_code,
    load_registry,
)
from tapeout.codegen.generate import main as codegen_cli
from tapeout.codegen.registry import unqualified_cpp_name
from tests.prep.builders import import_generated_basic_module

BASIC_REGISTRY_PATH = (
    Path(__file__).resolve().parent.parent / "cpp" / "tests" / "golden" / "basic_registry.json"
)

_F64 = {"name": "F64", "cpp_type": "double", "kind": "builtin"}


def _import_module_from_path(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop(name, None)
    return mod


@pytest.mark.parametrize(
    "data",
    [
        {}, {"config": {}}, {"types": []}, {"nodes": []},
        {"types": [], "nodes": []},
        {"schema_version": 1, "types": [], "nodes": []},
        {"schema_version": True, "types": [], "nodes": []},
        {"schema_version": 2, "types": None, "nodes": []},
        {"schema_version": 2, "types": [], "nodes": {}},
    ],
)
def test_registry_requires_v2_schema_and_types_nodes_arrays(data: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="registry"):
        load_registry(data)


def test_registry_rejects_duplicate_keys_before_json_can_drop_them(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="duplicate.*types"):
        load_registry('{"schema_version": 2, "types": [null], "types": [], "nodes": []}')
    path = tmp_path / "registry.json"
    path.write_text(
        '{"schema_version": 2, "types": [], "nodes": [{"name": "Old", "name": "New", '
        '"cpp_type": "New", "cpp_header": "new.hpp"}]}'
    )
    with pytest.raises(ValueError, match="duplicate.*name"):
        load_registry(path)


def test_registry_identifies_headers_and_write_only_outputs() -> None:
    registry = load_registry(BASIC_REGISTRY_PATH)
    types = registry.type_map()
    assert types["F64"].cpp_header == "tapeout/value.hpp"
    assert types["F64"].copy_assignable
    assert types["Level"].cpp_header == "nodes/structs.hpp"
    nodes = {node.name: node for node in registry.nodes}
    assert nodes["Add"].cpp_header == "nodes/basic.hpp"
    assert nodes["MidPrice"].cpp_header == "nodes/structs.hpp"
    assert [p.name for p in nodes["Add"].methods[0].ports if p.ephemeral] == ["output"]
    assert not any(p.ephemeral for m in nodes["Counter"].methods for p in m.ports)


_COMPUTE = {"kind": "compute", "name": "run"}
_INIT = {"kind": "init", "name": "setup"}
_NODE = {"name": "Read", "cpp_type": "Read", "methods": [_COMPUTE]}
_CONFIG = {
    "cpp_type": "Config",
    "type": "struct",
    "fields": [{"name": "x", "type": "i64", "cpp_type": "std::int64_t"}],
}
_PARAM_INIT = {
    **_INIT, "ports": [{"name": "cfg", "access": "read", "kind": "param", "type": "struct"}],
}
_PAYLOAD = {"name": "tick", "kind": "event_payload", "access": "read", "type": "F64"}
_EVENT = {"kind": "event", "name": "on_tick", "ports": [_PAYLOAD]}


def test_python_registry_uses_shared_defaults_without_headers() -> None:
    node = {**_NODE, "params": _CONFIG, "methods": [_PARAM_INIT, _EVENT]}
    registry = load_registry(
        {
            "schema_version": 2,
            "types": [{**_F64, "fields": None}],
            "nodes": [node],
        }
    )
    value = registry.types[0]
    assert value.cpp_header is None and value.copy_assignable and not value.fields
    read = registry.nodes[0]
    assert read.cpp_header is None
    assert read.params is not None and read.params.cpp_header is None
    assert read.methods[1].event_port == "tick"
    with pytest.raises(ValueError, match="other"):
        load_registry(
            {
                "schema_version": 2,
                "types": [{**_F64, "fields": None}],
                "nodes": [node],
                "other": [],
            }
        )


@pytest.mark.parametrize(
    "bad",
    [
        {"fields": "ab"}, {"doc": 123}, {"name": 1},
        {"cpp_type": ""}, {"cpp_type": None}, {"cpp_type": 123},
        {"copy_assignable": None}, {"copy_assignable": "false"}, {"copy_assignable": 1},
    ],
)
def test_malformed_value_descriptors(bad: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match=next(iter(bad))):
        load_registry({"schema_version": 2, "types": [{**_F64, **bad}], "nodes": []})


@pytest.mark.parametrize(
    ("name", "error"),
    [(None, r"fields\.0\.name"), ("lambda", "invalid Python identifier 'lambda'")],
)
def test_value_and_param_fields_require_python_names(name: str | None, error: str) -> None:
    quote = {
        "name": "Quote",
        "cpp_type": "Quote",
        "kind": "struct",
        "fields": [{"name": name, "type": "F64"}],
    }
    with pytest.raises(ValueError, match=error):
        load_registry({"schema_version": 2, "types": [_F64, quote], "nodes": []})

    params = {**_CONFIG, "fields": [{"name": name, "type": "i64", "cpp_type": "std::int64_t"}]}
    node = {**_NODE, "params": params, "methods": [_PARAM_INIT]}
    with pytest.raises(ValueError, match=error):
        load_registry({"schema_version": 2, "types": [], "nodes": [node]})


def test_duplicate_cpp_value_type() -> None:
    with pytest.raises(ValueError, match="share C\\+\\+ type 'double'"):
        load_registry(
            {"schema_version": 2, "types": [_F64, {**_F64, "name": "Other"}], "nodes": []}
        )


@pytest.mark.parametrize(
    ("bad", "error"),
    [
        ({"doc": 123}, "doc"),
        ({"cpp_type": None}, "cpp_type"),
        ({"cpp_type": 123}, "cpp_type"),
        ({"cpp_type": ""}, "cpp_type"),
        ({"has_state": "false"}, "has_state"),
        ({"params": {**_CONFIG, "cpp_type": None}}, "cpp_type"),
        ({"params": {**_CONFIG, "cpp_type": 123}}, "cpp_type"),
        ({"params": {**_CONFIG, "cpp_type": ""}}, "cpp_type"),
        ({"params": "f64"}, "params"),
        ({"params": {"type": "f64", "cpp_type": "double", "cpp_header": "x"}}, "scalar params"),
        (
            {"params": {**_CONFIG, "cpp_header": "cfg//unsafe.hpp"}, "methods": [_PARAM_INIT]},
            "Config.*invalid cpp_header",
        ),
        (
            {
                "params": {**_CONFIG, "cpp_header": "cfg.hpp", "fields": [0]},
                "methods": [_PARAM_INIT],
            },
            "fields",
        ),
        (
            {
                "params": {
                    **_CONFIG,
                    "cpp_header": "cfg.hpp",
                    "fields": [{"name": "x", "type": "f64", "cpp_type": "double", "doc": 1}],
                },
                "methods": [_PARAM_INIT],
            },
            "doc",
        ),
        ({"methods": None}, "methods"),
        ({"methods": []}, "non-empty list"),
        ({"methods": [None]}, "methods"),
        ({"methods": [{**_COMPUTE, "ports": [None]}]}, "ports"),
        ({"methods": [{**_COMPUTE, "static": "false"}]}, "static"),
        ({"methods": [{**_COMPUTE, "static": False}]}, "stateless"),
        ({"methods": [{**_INIT, "static": False}], "has_state": True}, "static"),
        ({"methods": [{**_COMPUTE, "name": ""}]}, "name"),
        ({"methods": [_INIT, {**_COMPUTE, "name": "setup"}]}, "duplicate method"),
        ({"methods": [_INIT, {**_INIT, "name": "again"}]}, "multiple 'init'"),
        ({"methods": [_COMPUTE, {**_COMPUTE, "name": "again"}]}, "multiple 'compute'"),
        ({"methods": [{**_EVENT, "event_port": "other"}]}, "event_port"),
        ({"methods": [{**_EVENT, "ports": []}]}, "exactly 1 event read port"),
        ({"methods": [_EVENT, {**_EVENT, "name": "again"}]}, "multiple handlers"),
        ({"methods": [{**_COMPUTE, "ports": [_PAYLOAD]}]}, "event read port"),
    ],
)
def test_invalid_node_descriptors(bad: dict[str, Any], error: str) -> None:
    with pytest.raises(ValueError, match=error):
        load_registry({"schema_version": 2, "types": [_F64], "nodes": [{**_NODE, **bad}]})


def test_only_init_may_read_params_even_if_the_same_port_is_reused() -> None:
    param = {"name": "initial", "access": "read", "kind": "param", "type": "f64"}
    node = {
        **_NODE, "params": {"type": "f64", "cpp_type": "double"},
        "methods": [{**_INIT, "ports": [param]}, {**_COMPUTE, "ports": [param]}],
    }
    with pytest.raises(ValueError, match="non-init.*initial"):
        load_registry({"schema_version": 2, "types": [], "nodes": [node]})


def test_only_ordinary_ports_can_repeat_and_only_across_methods() -> None:
    from tapeout.codegen import resolve_node_ports

    source = {"name": "x", "access": "read", "kind": "scalar", "type": "F64"}
    output: dict[str, Any] = {**source, "name": "result", "access": "write"}
    ports = [source, output]
    node = {**_NODE, "methods": [{**_INIT, "ports": ports}, {**_COMPUTE, "ports": ports}]}
    data = {"schema_version": 2, "types": [_F64], "nodes": [node]}
    registry = load_registry(data)
    resolved = resolve_node_ports(registry.nodes[0], {"F64"})
    assert [p.name for p in resolved.scalar_inputs] == ["x"]
    assert [p.name for p in resolved.outputs] == ["result"]

    output["ephemeral"] = True
    with pytest.raises(ValueError, match="result.*one writer"):
        load_registry(data)
    ports[:] = [source, source]
    with pytest.raises(ValueError, match="duplicate port.*x"):
        load_registry(data)


def test_param_struct_requires_fields() -> None:
    node = {
        "name": "Read", "cpp_type": "Read", "cpp_header": "read.hpp",
        "params": {"cpp_type": "Config", "cpp_header": "cfg.hpp", "type": "struct", "fields": []},
        "methods": [_PARAM_INIT],
    }
    with pytest.raises(ValueError, match="Config.*non-empty list"):
        load_registry({"schema_version": 2, "types": [], "nodes": [node]})


def test_public_aliases_and_method_order_survive_loading() -> None:
    node = {
        "name": "Scale",
        "cpp_type": "::user::ScaleAlias",
        "cpp_header": "user/scale.hpp",
        "has_state": True,
        "params": {
            "cpp_type": "user::ConfigAlias", "cpp_header": "user/config.hpp", "type": "struct",
            "fields": [{"name": "factor", "type": "f64", "cpp_type": "double"}],
        },
        "methods": [
            {
                "kind": "init", "name": "setup", "static": True,
                "ports": [{"name": "cfg", "access": "read", "kind": "param", "type": "struct"}],
            },
            {"kind": "compute", "name": "apply", "static": False},
        ],
    }
    scale = load_registry({"schema_version": 2, "types": [], "nodes": [node]}).nodes[0]
    assert scale.cpp_type == "::user::ScaleAlias"
    assert scale.params is not None and scale.params.cpp_type == "user::ConfigAlias"
    assert scale.params.cpp_header == "user/config.hpp"
    assert [(m.name, m.is_static) for m in scale.methods] == [("setup", True), ("apply", False)]


@pytest.mark.parametrize(
    ("access", "kind"),
    [("read", "scalar"), ("read", "param"), ("read", "event_payload"), ("write", "event")],
)
def test_only_scalar_writes_can_be_ephemeral(access: str, kind: str) -> None:
    data = json.loads(BASIC_REGISTRY_PATH.read_text())
    port = next(
        p for node in data["nodes"] for m in node["methods"] for p in m["ports"]
        if p["access"] == access and p["kind"] == kind
    )
    port["ephemeral"] = True
    with pytest.raises(ValueError, match="cannot be ephemeral"):
        load_registry(data)


@pytest.mark.parametrize("marker", [1, "false", None])
def test_ephemeral_is_a_boolean(marker: object) -> None:
    data = json.loads(BASIC_REGISTRY_PATH.read_text())
    add = next(node for node in data["nodes"] if node["name"] == "Add")
    add["methods"][0]["ports"][-1]["ephemeral"] = marker
    with pytest.raises(ValueError, match="ephemeral.*boolean|bool_type"):
        load_registry(data)


def test_ephemeral_writers_must_agree_even_in_init() -> None:
    data = json.loads(BASIC_REGISTRY_PATH.read_text())
    counter = next(node for node in data["nodes"] if node["name"] == "Counter")
    init = next(m for m in counter["methods"] if m["kind"] == "init")
    next(p for p in init["ports"] if p["access"] == "write")["ephemeral"] = True
    with pytest.raises(ValueError, match="Counter.*value.*conflicts across methods"):
        load_registry(data)


def _matrix_bindings(tmp_path: Path, *, stacked: bool) -> Any:
    matrix = {"type": "matrix", "item": {"type": "f64", "cpp_type": "double"}}
    x = {"name": "x", "access": "read", "kind": "scalar", "type": "F64"}
    y = {**x, "name": "y", "access": "write"}
    params = {"type": "list", "item": matrix} if stacked else matrix
    param = {"name": "weights", "access": "read", "kind": "param", "type": params["type"]}
    node = {
        **_NODE,
        "params": params,
        "methods": [{**_INIT, "ports": [param]}, {**_COMPUTE, "ports": [x, y]}],
    }
    registry = load_registry({"schema_version": 2, "nodes": [node], "types": [_F64]})
    path = tmp_path / "weights.py"
    path.write_text(generate_bundle(registry))
    return _import_module_from_path("weights", path)


@pytest.mark.parametrize("mapped", [False, True])
def test_matrix_params_keep_numpy_shapes(tmp_path: Path, mapped: bool) -> None:
    m = _matrix_bindings(tmp_path, stacked=not mapped)
    with Graph():
        source = m.F64.external("x")

        def read(weights: Any) -> None:
            if mapped:
                m.Read.map(x=Tensor.from_1d([source, source]), weights=per_element(weights))
            else:
                m.Read(x=source, weights=weights)

        stack = np.empty((2, 0, 3))
        for values in (list(stack), stack):
            with pytest.raises(ValueError, match=r"cannot encode matrix shape \(0, 3\)"):
                read(values)
        with pytest.raises(ValueError, match="expected float"):
            read(np.zeros((2, 1, 3), dtype="datetime64[ns]"))


def test_map_contract_conflict_leaves_inputs_lazy(tmp_path: Path) -> None:
    a = _matrix_bindings(tmp_path, stacked=True)
    b = _matrix_bindings(tmp_path, stacked=False)
    with Graph() as g:
        a.Read(x=a.F64.external("a"), weights=[[[1]]])
        x = b.F64.external("b")
        v = Tensor.from_1d([x, x])
        count = len(g.nodes)
        with pytest.raises(ValueError, match="conflicting generated bindings.*'Read'"):
            b.Read.map(x=v, weights=[[1]])
        assert len(g.nodes) == count
        assert v.is_lazy


@pytest.mark.parametrize("split", [False, True])
def test_graph_int_does_not_shadow_param_types(tmp_path: Path, split: bool) -> None:
    value = {**_F64, "name": "int", "cpp_type": "int"}
    param = {"name": "cfg", "access": "read", "kind": "param", "type": "struct"}
    output = {"name": "out", "access": "write", "kind": "scalar", "type": "int"}
    node: dict[str, Any] = {
        **_NODE,
        "params": {
            **_CONFIG,
            "fields": [
                {"name": "x", "type": "i64", "cpp_type": "std::int64_t"},
                {"name": "Band", "type": "optional", "item": {**_CONFIG, "cpp_type": "Band"}},
            ],
        },
        "methods": [{**_INIT, "ports": [param, output]}],
    }
    other = {
        "name": "Limit", "cpp_type": "Limit",
        "params": {"type": "u64", "cpp_type": "std::uint64_t", "fields": []},
        "methods": [{**_INIT, "ports": [{**param, "type": "u64"}, output]}],
    }
    data = {"schema_version": 2, "types": [value], "nodes": [node, other]}
    scalar = load_registry(data).nodes[1].params
    assert scalar is not None and scalar.cpp_header is None and not scalar.fields

    source = tmp_path / "registry.json"
    source.write_text(json.dumps(data))
    target = tmp_path / ("ints" if split else "ints.py")
    codegen_cli([str(source), "--split-dir" if split else "-o", str(target)])
    name = "_tapeout_test_ints"
    try:
        m = _import_module_from_path(name, target / "__init__.py" if split else target)
        assert get_type_hints(m.Limit)["cfg"] is int
        assert get_type_hints(m.Limit)["return"] is m.int
        assert m.Config(x=1, Band={"x": 5}).Band == m.Band(x=5)
        with Graph() as graph:
            assert type(m.Read(m.Config(x=-3))) is m.int
            assert type(m.Limit(4)) is m.int
        assert [n["params"] for n in json.loads(graph.to_json())["nodes"]] == [
            {"x": -3, "Band": None}, 4
        ]
    finally:
        for child in ("types", "params", "nodes"):
            sys.modules.pop(f"{name}.{child}", None)


@pytest.mark.parametrize("split", [False, True], ids=["bundle", "split"])
def test_shadowed_family_preserves_inferred_dimension_and_explicit_zero(
    tmp_path: Path, split: bool
) -> None:
    from tapeout.registry import StructuralScalar, ValueType

    n = {"name": "n", "type": "u64", "cpp_type": "std::size_t"}
    bias = {"name": "bias", "type": "f64", "cpp_type": "double"}
    value = {"name": "tuple", "kind": "opaque", "cpp_type": "Tuple", "nttp_params": [n, bias]}
    x = {"name": "x", "access": "read", "type": "F64", "kind": "tensor", "dims": ["n"]}
    out = {
        "name": "out",
        "access": "write",
        "type": "tuple",
        "kind": "scalar",
        "type_args": [{"kind": "parameter", "value": arg} for arg in ("n", "bias")],
    }
    node = {
        **_NODE,
        "nttp_params": [n, bias],
        "methods": [{**_COMPUTE, "ports": [x, out]}],
    }
    data = {"schema_version": 2, "types": [_F64, value], "nodes": [node]}
    source = tmp_path / "registry.json"
    source.write_text(json.dumps(data))
    target = tmp_path / ("family" if split else "family.py")
    codegen_cli([str(source), "--split-dir" if split else "-o", str(target)])
    name = "_tapeout_test_family"
    try:
        m = _import_module_from_path(name, target / "__init__.py" if split else target)
        with Graph():
            samples = m.F64.external_tensor("samples", (3,))
            neg = m.Read(x=samples, bias=-0.0)
            pos = m.Read(x=samples, bias=0.0)
            assert type(neg) is m.tuple
            assert neg.value_type == ValueType(
                "tuple",
                (("n", StructuralScalar("u64", 3)), ("bias", StructuralScalar("f64", -0.0))),
            )
            assert pos.value_type != neg.value_type
            assert pos.ref != neg.ref
    finally:
        for child in ("types", "nodes"):
            sys.modules.pop(f"{name}.{child}", None)


def test_generate_bundle_from_real_cpp_basic_registry(tmp_path: Path) -> None:
    registry = load_registry(BASIC_REGISTRY_PATH)
    code = generate_bundle(registry)
    ast.parse(code)

    mod_path = tmp_path / "basic_gen.py"
    mod_path.write_text(code, encoding="utf-8")
    m = _import_module_from_path("_tapeout_test_basic_gen", mod_path)
    assert registry.fingerprint == m.REGISTRY_HASH

    # Generated param structs are frozen Pydantic BaseModels with extra="forbid"
    assert issubclass(m.ConstantInit, BaseModel)
    init_cfg = m.ConstantInit(value=100)
    assert init_cfg.value == 100.0
    assert m.ConstantInit.model_validate_json('{"value": 100.0}') == init_cfg
    with pytest.raises(ValidationError):
        init_cfg.value = 200.0
    with pytest.raises(ValidationError):
        m.ConstantInit(value=1.0, bogus=2.0)
    with pytest.raises(ValidationError, match="expected float"):
        m.ConstantInit(value=True)
    with pytest.raises(ValidationError, match="expected float"):
        m.ConstantInit(value="1.0")

    with Graph() as g:
        px = m.F64.external("px")
        tick = m.Unit.external("tick")
        # 1-arg nodes accept BOTH positional and keyword (with exact C++ param port name)
        thresh = m.Constant(init_cfg)
        thresh_kw = m.Constant(init_data=m.ConstantInit(value=100.0))
        assert thresh.ref != thresh_kw.ref

        summed = m.Add(a=px, b=thresh)
        # Multi-arg nodes remain strictly keyword-only
        with pytest.raises(TypeError):
            m.Add(px, thresh)

        # Scalar inputs strip triggers via data_of, so plain & trigger_like edges deduplicate!
        summed_dup = m.Add(a=summed, b=thresh)
        summed_dup_ev = m.Add(a=summed.trigger_like(tick), b=thresh)
        assert summed_dup.ref == summed_dup_ev.ref

        alert = m.ThresholdAlert(threshold=thresh, value=summed).tag("risk").unique_name("alert_0")
        logged = m.EventLogger(alert.alert)
        raw_px = m.F64(ExternalRef("px"), g)
        assert m.Add(a=raw_px, b=thresh).ref == summed.ref
        with pytest.raises(TypeError, match="requires an event or external"):
            m.EventLogger(log=raw_px)

        # Counter uses exact C++ param port name `initial`
        counted = m.Counter(trigger=tick, new_value=px, initial=1.5)
        inter = m.Interleaved(counted)
        assert m.Interleaved(input=counted).node_id == inter.node_id

        g.add_trigger_group("ticks", [px, tick])
        g.add_output("logged", logged)
        g.add_output("negated", inter.negated)
        g.add_output("doubled", inter.doubled)

    assert g.get_by_unique_name("alert_0", m.ThresholdAlertOutputs) is alert
    assert alert.output is alert.output
    assert alert.alert.is_event and not alert.alert.is_external

    # Runtime validation
    with pytest.raises(TypeError, match="requires an event or external"):
        m.EventLogger(summed)
    with pytest.raises(TypeError, match="expected F64"):
        m.Add(a=tick, b=px)
    with pytest.raises(TypeError, match="Graph or None"):
        m.Constant(m.ConstantInit(value=1.0), graph="not-a-graph")
    with pytest.raises(TypeError, match="expected ConstantInit"):
        m.Constant(1.0, graph=g)
    with pytest.raises(TypeError, match="expected float"):
        m.Counter(trigger=tick, new_value=px, initial=True, graph=g)

    # Typed hashable params stay typed on IR NodeCall; JSON encoding happens at wire boundary
    const_node = g.nodes[0]
    assert isinstance(const_node, NodeCall)
    assert const_node.params == m.ConstantInit(value=100.0)
    assert type(const_node.params) is m.ConstantInit

    serialized = json.loads(g.to_json())
    assert serialized["schema_version"] == 2
    assert serialized["nodes"][0]["params"] == {"value": 100.0}
    assert serialized["nodes"][1]["params"] == {"value": 100.0}
    add_node = serialized["nodes"][2]
    assert add_node["definition"] == "Add"
    assert add_node["inputs"]["a"] == {"ext": "px"}
    assert add_node["inputs"]["b"] == {"node": 0, "port": "output"}


def test_map_preserves_scalar_factory_and_excludes_event_outputs(tmp_path: Path) -> None:
    m = import_generated_basic_module(tmp_path)
    assert hasattr(m.Add, "map")
    assert not hasattr(m.ThresholdAlert, "map")
    assert (m.Add.map.__name__, m.Add.map.__qualname__) == ("map", "Add.map")
    assert str(inspect.signature(m.Add)) == (
        "(*, a: 'F64', b: 'F64', graph: '_to.Graph | None' = None) -> 'F64'"
    )
    assert get_type_hints(m.Add) == {"a": m.F64, "b": m.F64, "graph": Graph | None, "return": m.F64}
    assert m.Add.__doc__ == "Create a `Add` node (`tapeout_test::Add`)."


def test_mapped_handle_name_is_reserved() -> None:
    registry = json.loads(BASIC_REGISTRY_PATH.read_text())
    registry["types"].append(
        {"name": "InterleavedMappedOutputs", "cpp_type": "Other", "kind": "opaque"}
    )
    with pytest.raises(ValueError, match="InterleavedMappedOutputs"):
        load_registry(registry)


def test_map_builds_one_call_for_a_thousand_elements(tmp_path: Path) -> None:
    m = import_generated_basic_module(tmp_path)
    with Graph() as g:
        x = m.F64.external_tensor("x", (1000,))
        y = m.Add.map(a=x, b=x)
    assert y.shape == (1000,)
    (call,) = g.nodes.values()
    assert isinstance(call, NodeCall) and call.map_shape == (1000,)
    assert "Add" in g.contracts.nodes


def test_map_requires_a_tensor_and_compatible_shapes(tmp_path: Path) -> None:
    m = import_generated_basic_module(tmp_path)
    with Graph():
        scalar = m.F64.external("s")
        v = m.F64.external_tensor("v", (6,))
        matrix = m.F64.external_tensor("m", (2, 3))
        with pytest.raises(TypeError, match="at least one tensor"):
            m.Add.map(a=scalar, b=scalar)
        with pytest.raises(TypeError, match=r"^Add\.map\(\) missing .*'b'"):
            m.Add.map(a=v)
        with pytest.raises(ValueError, match=r"'a'.*\(6,\).*'b'.*\(2, 3\).*use v\[None, :\]"):
            m.Add.map(a=v, b=matrix)


def test_map_checks_element_types_and_event_inputs(tmp_path: Path) -> None:
    m = import_generated_basic_module(tmp_path)
    with Graph():
        v = m.F64.external_tensor("v", (2,))
        tick = m.Unit.external("tick")
        with pytest.raises(TypeError, match=r"port 'a' expected F64 or Tensor\[F64\], got Unit"):
            m.Add.map(a=tick, b=v)
        with pytest.raises(TypeError, match=r"port 'b' expected Tensor\[F64\], got Tensor\[Unit\]"):
            m.Add.map(a=v, b=m.Unit.external_tensor("ticks", (2,)))
        with pytest.raises(TypeError, match="event port 'log' requires an event"):
            m.EventLogger.map(m.Add.map(a=v, b=v))
        with pytest.raises(TypeError, match="event port 'new_value' requires an event"):
            m.Counter.map(trigger=m.Unit.external_tensor("t", (2,)), new_value=v[0], initial=0)


def test_map_respects_input_explicit_and_ambient_graphs(tmp_path: Path) -> None:
    m = import_generated_basic_module(tmp_path)
    x = m.F64.external_tensor("x", (2,), graph=Graph())
    y = m.F64.external("y", graph=Graph())
    with pytest.raises(ValueError, match="different Graph instances"):
        m.Add.map(a=x, b=y)
    with pytest.raises(ValueError, match="explicit `graph`"):
        m.Add.map(a=x, b=x, graph=y.graph)
    with Graph(), pytest.raises(ValueError, match="ambient"):
        m.Add.map(a=x, b=x)


def test_event_tensor_without_declared_rank(tmp_path: Path) -> None:
    payload = {**_PAYLOAD, "kind": "event_tensor_payload"}
    node = {**_NODE, "methods": [{**_EVENT, "ports": [payload]}]}
    source = tmp_path / "registry.json"
    source.write_text(json.dumps({"schema_version": 2, "types": [_F64], "nodes": [node]}))
    codegen_cli([str(source), "--split-dir", str(tmp_path / "bindings")])
    client = tmp_path / "client.py"
    client.write_text("""\
from bindings import F64, Read
from tapeout import Graph, NodeCall

with Graph() as g:
    clock = F64.external("clock")
    vector = F64.external_tensor("v", (3,))
    matrix = F64.external_tensor("m", (2, 3))
    Read(vector)
    sampled = matrix.trigger_like(clock)
    call = g.nodes[Read(sampled).node_id]
    assert isinstance(call, NodeCall)
    (name, event), = call.tensor_events
    assert name == "tick" and event.ref == sampled.ref and event.shape == (2, 3)
""")
    subprocess.run([sys.executable, "-m", "mypy", "--strict", str(tmp_path)], check=True)
    subprocess.run([sys.executable, str(client)], check=True)


@pytest.mark.parametrize("split", [False, True], ids=["bundle", "split"])
def test_generated_external_event_roles(tmp_path: Path, split: bool) -> None:
    registry = json.loads(BASIC_REGISTRY_PATH.read_text())
    registry["types"].append({
        "name": "Vec", "kind": "opaque", "cpp_type": "Vec",
        "nttp_params": [{"name": "n", "type": "u64", "cpp_type": "std::size_t"}],
    })
    block = {
        "name": "block", "access": "write", "kind": "tensor", "type": "F64",
        "ndim": 2, "dims": [2, 3],
    }
    row = {**block, "name": "row", "ndim": 1, "dims": [3]}
    scalars = [
        {"name": name, "access": "write", "kind": "scalar", "type": "F64"}
        for name in ("D", "other")
    ]
    for name, outputs in (("Pack", [block]), ("Pair", [row, block]), ("Split", scalars)):
        ports = [{"name": "x", "access": "read", "kind": "scalar", "type": "F64"}, *outputs]
        registry["nodes"].append({
            "name": name, "cpp_type": name, "methods": [{**_COMPUTE, "ports": ports}],
        })
    source = tmp_path / "registry.json"
    source.write_text(json.dumps(registry))
    target = tmp_path / ("bindings" if split else "bindings.py")
    codegen_cli([str(source), "--split-dir" if split else "-o", str(target)])
    client = tmp_path / "client.py"
    valid = """from typing import assert_type
from bindings import (
    Add, EventLogger, F64, Interleaved, InterleavedMappedOutputs, Pack, Pair, ThresholdAlert, Vec
)
from tapeout import Event, EventRef, External, ExternalRef, Graph, Tensor, Tensor1D, Tensor2D, Value

factory_name: str = Add.__name__
g = Graph()
x = F64.external("x", graph=g)
clock = F64.external("clock", graph=g)
split = x.split()
linked = x.trigger_like(x)
pair = EventRef(ExternalRef("x"), ExternalRef("x"))
rewrapped = F64(pair, g)
bare = F64(ExternalRef("x"), g)
assert_type(x, F64[External])
assert_type(split, F64[Event])
assert_type(linked, F64[Event])
assert_type(rewrapped, F64[Event])
assert_type(bare, F64[Value])
assert_type(EventLogger(split), F64[Value])
assert EventLogger(x).ref == EventLogger(rewrapped).ref == EventLogger(split).ref
on_clock = x.trigger_like(clock)
assert EventLogger(on_clock).ref != EventLogger(x).ref
assert EventLogger(on_clock.trigger_like(x)).ref == EventLogger(x).ref
total = Add(a=split, b=linked)
assert total.ref == Add(a=x, b=bare).ref
assert_type(total.split(), F64[Value])
assert_type(ThresholdAlert(value=x, threshold=split).alert.split(), F64[Event])
m = F64.external_tensor("m", (2, 3), graph=g)
plain = m.T.T
sampled = plain.trigger_like(x).trigger_like(clock)
assert_type(m, Tensor2D[F64, External])
assert_type(m.split(), Tensor2D[F64, Event])
assert_type(plain.split(), Tensor2D[F64, Value])
assert_type(sampled.split(), Tensor2D[F64, Event])
vector = F64.external_tensor("vector", (3,), graph=g)
assert_type(Add.map(a=vector, b=x), Tensor[F64, tuple[int]])
assert_type(Add.map(a=x, b=m), Tensor[F64, tuple[int, int]])
assert_type(Interleaved.map(m).negated, Tensor2D[F64, Value])
mapped: InterleavedMappedOutputs[tuple[int, int]] = Interleaved.map(m)
mapped.unique_name("mapped")
assert g.get_by_unique_name("mapped", InterleavedMappedOutputs) is mapped
assert_type(EventLogger.map(sampled), Tensor2D[F64, Value])
assert_type(Pack(x).T.T, Tensor2D[F64, Value])
assert_type(Pair(x).block.T.T, Tensor2D[F64, Value])
assert_type(Pair(x).row, Tensor1D[F64, Value])
assert_type(Tensor.from_1d([x]), Tensor1D[F64[Value], Value])
assert_type(Tensor.from_1d([on_clock])[0], F64[Value])
assert_type(Tensor.from_2d([[on_clock, split]]), Tensor2D[F64[Value], Value])
mixed = Tensor.from_2d([[x, on_clock, total], [total, split, x]])
assert_type(mixed, Tensor2D[F64[Value], Value])
assert_type(Tensor.from_2d([(x, on_clock), (total, split)]), Tensor2D[F64[Value], Value])
assert_type(Tensor.from_2d([[x], [x]]), Tensor2D[F64[Value], Value])
assert_type(mixed.trigger_like(clock).T[0, 1], F64[Value])
assert Add(a=mixed[0, 1], b=x).ref == Add(a=x, b=x).ref
vec = Vec.external("price", n=5, graph=g)
prices = Tensor.from_1d([vec, vec.trigger_like(x)])
assert_type(prices.trigger_like(clock)[0], Vec[Value])
assert prices[1].value_type == vec.value_type
v = Vec.external_tensor("vec", (2, 3), n=5, graph=g)
assert_type(v.T.T, Tensor2D[Vec, Value])
assert_type(v.split(), Tensor2D[Vec, Event])
assert v.split().element_value_type == v.T.T.element_value_type == v.element_value_type
g.add_trigger_group("originals", [x, m, v])
"""
    invalid = [
        ("EventLogger(total.split())", "arg-type"),
        ("EventLogger(bare)", "arg-type"),
        ("EventLogger(mixed.trigger_like(clock)[0, 1])", "arg-type"),
        ("x.trigger_like(prices[0])", "arg-type"),
        ("x.trigger_like(plain)", "arg-type"),
        ("m.trigger_like(bare)", "arg-type"),
        *((f'g.add_trigger_group("bad", [{member}])', "list-item") for member in (
            "x.split()", "linked", "rewrapped", "F64(pair, g)", "F64(x.ref, g)", "bare",
            "F64[External](pair, g)", "m.split()", "v.split()",
            "plain", "m.reshape(2, 3)", "m.trigger_like(m)", "Tensor(F64, g, spec=m.spec)",
        )),
    ]
    static_errors = [
        *invalid,
        ("Add.map(a=v, b=x)", "arg-type"),
        ("EventLogger.map(clock)", "arg-type"),
        ("ThresholdAlert.map(value=m, threshold=x)", "attr-defined"),
    ]
    client.write_text(valid + "\n".join(line for line, _ in static_errors))
    check = subprocess.run(
        [sys.executable, "-m", "mypy", "--strict", str(tmp_path)],
        text=True, capture_output=True,
    )
    errors = [line for line in check.stdout.splitlines() if ": error:" in line]
    assert check.returncode == 1 and len(errors) == len(static_errors), check.stdout + check.stderr
    for number, ((_, code), error) in enumerate(
        zip(static_errors, errors, strict=True), start=valid.count("\n") + 1
    ):
        assert f"client.py:{number}: error:" in error and f"[{code}]" in error, check.stdout

    runtime = [valid, "import pytest"]
    for line, code in invalid:
        message = "requires external handles" if code == "list-item" else "requires an event"
        runtime.append(f"with pytest.raises(TypeError, match={message!r}):\n    {line}")
    client.write_text("\n".join(runtime))
    subprocess.run([sys.executable, str(client)], check=True)


def test_split_factories_check_nested_declarations_from_package_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tapeout.prep import index_registry, load_graph_json, prepare_graph

    package = "_shared_book_types"
    codegen_cli([str(BASIC_REGISTRY_PATH), "--split-dir", str(tmp_path / package)])
    monkeypatch.syspath_prepend(str(tmp_path))
    raw = json.loads(BASIC_REGISTRY_PATH.read_text())
    raw["nodes"] = [node for node in raw["nodes"] if node["name"] == "MidPrice"]
    types = {spec["name"]: spec for spec in raw["types"]}
    types["Level"]["cpp_header"] = "other.hpp"
    types["Point2D"]["cpp_type"] = "Unrelated"

    def factories(name: str) -> Any:
        module = tmp_path / f"{name}.py"
        module.write_text(generate_nodes_code(load_registry(raw), types_module=package))
        return _import_module_from_path(name, module)

    try:
        prices = factories("_standalone_prices")
        with Graph() as graph:
            graph.add_output("mid", prices.MidPrice(bbo=prices.BBO.external("book")))
        registry = index_registry(load_registry(BASIC_REGISTRY_PATH))
        for source in (graph, load_graph_json(graph.to_json())):
            prepare_graph(source, registry, require_contracts=True)

        # BBO and its nested F64 have both been checked before the F64 export.
        for alias in ("BBO", "Point2D"):
            with monkeypatch.context() as patch:
                shared = sys.modules[package]
                patch.setattr(shared, "F64", getattr(shared, alias))
                with pytest.raises(ValueError, match=f"expected 'F64', found '{alias}'"):
                    factories("_aliased_prices")

        # A factory with only a struct port doesn't otherwise depend on F64.
        raw["nodes"][0]["methods"][0]["ports"] = [
            {"name": "book", "access": "write", "type": "BBO", "kind": "scalar"}
        ]
        raw["types"].append({"name": "F32", "cpp_type": "float", "kind": "builtin"})
        for field in types["Level"]["fields"]:
            field["type"] = "F32"
        diagnostic = r"Level.fields\[0\].type: expected 'F32', found 'F64'"
        with pytest.raises(ValueError, match=diagnostic):
            factories("_stale_prices")

        types["BBO"]["name"] = "old::BBO"
        raw["nodes"][0]["methods"][0]["ports"][0]["type"] = "old::BBO"
        with pytest.raises(ValueError, match="BBO.name: expected 'old::BBO', found 'BBO'"):
            factories("_renamed_book")
    finally:
        for suffix in ("", ".types", ".nodes", ".params"):
            sys.modules.pop(package + suffix, None)


def test_generated_bundle_split_empty_and_shadowing_pass_strict_mypy_and_ruff(
    tmp_path: Path,
) -> None:
    # 1. Single-module bundle + nested parent dir creation
    bundle_file = tmp_path / "nested" / "basic_bundle.py"
    assert codegen_cli([str(BASIC_REGISTRY_PATH), "-o", str(bundle_file)]) == 0

    # 2. Split modules (relative & --package absolute imports)
    pkg_dir = tmp_path / "basic_pkg"
    assert codegen_cli([str(BASIC_REGISTRY_PATH), "--split-dir", str(pkg_dir)]) == 0
    abs_pkg_dir = tmp_path / "abs_pkg"
    assert (
        codegen_cli(
            [str(BASIC_REGISTRY_PATH), "--split-dir", str(abs_pkg_dir), "--package", "abs_pkg"]
        )
        == 0
    )

    # 3. Empty registry split & bundle (must have ZERO ruff F401/I001!)
    empty_reg = load_registry({"schema_version": 2, "types": [], "nodes": []})
    empty_dir = tmp_path / "empty_pkg"
    empty_dir.mkdir()
    (empty_dir / "__init__.py").write_text("", encoding="utf-8")
    (empty_dir / "types.py").write_text(generate_types_code(empty_reg), encoding="utf-8")
    (empty_dir / "params.py").write_text(generate_params_code(empty_reg), encoding="utf-8")
    (empty_dir / "nodes.py").write_text(
        generate_nodes_code(empty_reg, types_module=".types"), encoding="utf-8"
    )
    empty_bundle = tmp_path / "empty_bundle.py"
    empty_bundle.write_text(generate_bundle(empty_reg), encoding="utf-8")

    # 4. Adversarial registry: user types named Event/Scalar/Graph/BaseModel/ConfigDict,
    #    node named NodeCall, input ports named `params` & `output_scalar`,
    #    and nasty docstrings with triple quotes & backslashes!
    shadow_reg = {
        "schema_version": 2,
        "types": [
            {
                "name": "user::Event",
                "cpp_type": 'user::Event /* """ \\n " */',
                "kind": "opaque",
                "doc": 'Has """ triple quotes, \\backslash, and trailing "',
            },
            *(
                {
                    "name": name, "cpp_type": f"user::{name}", "kind": "builtin",
                }
                for name in ("Scalar", "Graph", "BaseModel", "ConfigDict")
            ),
        ],
        "nodes": [
            {
                "name": "NodeCall",
                "cpp_type": "user::NodeCall",
                "has_state": False,
                "params": {
                    "cpp_type": "user::UserCfg",
                    "type": "struct",
                    "fields": [{"name": "enabled", "type": "bool", "cpp_type": "bool"}],
                },
                "methods": [
                    {
                        "kind": "init",
                        "name": "init",
                        "ports": [
                            {
                                "name": "cfg",
                                "access": "read",
                                "kind": "param",
                                "type": "struct",
                            }
                        ],
                    },
                    {
                        "kind": "compute",
                        "name": "compute",
                        "ports": [
                            {
                                "name": "output_scalar",
                                "access": "read",
                                "kind": "scalar",
                                "type": "user::Event",
                            },
                            {
                                "name": "params",
                                "access": "read",
                                "kind": "scalar",
                                "type": "BaseModel",
                            },
                            {
                                "name": "out",
                                "access": "write",
                                "kind": "scalar",
                                "type": "Scalar",
                            },
                        ],
                    },
                ],
            }
        ],
    }
    shadow_bundle = tmp_path / "shadow_bundle.py"
    shadow_bundle.write_text(generate_bundle(shadow_reg), encoding="utf-8")

    # A mapped node whose generated lines can't fit in 100 characters
    long_source = tmp_path / "long.json"
    long_source.write_text(json.dumps({
        "schema_version": 2,
        "types": [{"name": "VolumeWeightedAveragePrice", "cpp_type": "Vwap", "kind": "opaque"}],
        "nodes": [{
            "name": "ExponentiallyWeightedMovingAverage", "cpp_type": "Ewma",
            "methods": [{"kind": "compute", "name": "compute", "ports": [
                {"name": name, "access": access, "kind": "scalar",
                 "type": "VolumeWeightedAveragePrice"}
                for name, access in (
                    ("current_volume_weighted_price", "read"),
                    ("previous_volume_weighted_price", "read"),
                    ("fast_volume_weighted_average", "write"),
                    ("slow_volume_weighted_average", "write"),
                )
            ]}],
        }],
    }), encoding="utf-8")
    long_bundle, long_dir = tmp_path / "long_bundle.py", tmp_path / "long_pkg"
    codegen_cli([str(long_source), "-o", str(long_bundle)])
    codegen_cli([str(long_source), "--split-dir", str(long_dir)])
    for path in (long_bundle, long_dir / "nodes.py"):
        assert max(map(len, path.read_text(encoding="utf-8").splitlines())) > 100

    # 5. Typed consumer verifying exact static types from generated modules
    consumer = tmp_path / "consumer.py"
    consumer.write_text(
        """from __future__ import annotations

from typing import assert_type

from abs_pkg import Add as AbsAdd, F64 as AbsF64
from basic_pkg import (
    F64,
    Add,
    Constant,
    ConstantInit,
    Counter,
    EventLogger,
    Interleaved,
    InterleavedOutputs,
    ThresholdAlert,
    ThresholdAlertOutputs,
    Unit,
)
from shadow_bundle import (
    BaseModel as UserBaseModel,
    Event as UserEvent,
    NodeCall as UserNode,
    Scalar as UserScalar,
    UserCfg,
)
from tapeout import Event, External, Graph, Tensor2D, Value


def build() -> Graph:
    with Graph() as g:
        px = g.add_external("px", F64)
        tick = g.add_external("tick", Unit)
        mat = g.add_external_tensor("mat", F64, (2, 3))
        assert_type(px, F64[External])
        assert_type(tick, Unit[External])
        assert_type(mat, Tensor2D[F64[Value], External])

        c = Constant(ConstantInit(value=1.0))
        c_kw = Constant(init_data=ConstantInit(value=1.0))
        s = Add(a=px, b=c)
        assert_type(c_kw, F64[Value])
        assert_type(s, F64[Value])

        ta = ThresholdAlert(threshold=c, value=s)
        assert_type(ta, ThresholdAlertOutputs)
        assert_type(ta.output, F64[Value])
        assert_type(ta.alert, F64[Event])

        log = EventLogger(ta.alert)
        cnt = Counter(trigger=tick, new_value=px, initial=0.0)
        inter = Interleaved(cnt)
        assert_type(log, F64[Value])
        assert_type(inter, InterleavedOutputs)

        ax = g.add_external("ax", AbsF64)
        assert_type(AbsAdd(a=ax, b=ax), AbsF64[Value])

        ue = g.add_external("ue", UserEvent)
        ub = g.add_external("ub", UserBaseModel)
        us = UserNode(output_scalar=ue, params=ub, cfg=UserCfg(enabled=True))
        assert_type(us, UserScalar[Value])
    return g
""",
        encoding="utf-8",
    )

    mypy_res = subprocess.run(
        [sys.executable, "-m", "mypy", "--strict", str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert mypy_res.returncode == 0, f"mypy failed:\n{mypy_res.stdout}\n{mypy_res.stderr}"

    ruff_res = subprocess.run(
        [
            sys.executable,
            "-m",
            "ruff",
            "check",
            str(bundle_file),
            str(pkg_dir),
            str(abs_pkg_dir),
            str(empty_dir),
            str(empty_bundle),
            str(shadow_bundle),
            str(long_bundle),
            str(long_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ruff_res.returncode == 0, f"ruff failed:\n{ruff_res.stdout}\n{ruff_res.stderr}"


def test_open_set_custom_struct_types_overflow_and_sink(tmp_path: Path) -> None:
    custom_registry = {
        "schema_version": 2,
        "types": [
            {
                "name": "trading::Price", "cpp_type": "trading::Price", "kind": "opaque",
                "cpp_header": "trading/price.hpp", "copy_assignable": True,
            },
            {
                "name": "trading::Quote",
                "cpp_type": "trading::Quote",
                "cpp_header": "trading/quote.hpp",
                "copy_assignable": True,
                "kind": "struct",
                "fields": [
                    {"name": "bid", "type": "trading::Price"},
                    {"name": "ask", "type": "trading::Price"},
                ],
            },
        ],
        "nodes": [
            {
                "name": "Pulse",
                "cpp_type": "trading::Pulse",
                "cpp_header": "trading/nodes.hpp",
                "has_state": False,
                "params": {
                    "cpp_type": "trading::PulseCfg",
                    "cpp_header": "trading/config.hpp",
                    "type": "struct",
                    "fields": [
                        {"name": "count", "type": "u64", "cpp_type": "std::uint64_t"},
                        {"name": "delta", "type": "i64", "cpp_type": "std::int64_t"},
                        {"name": "scale", "type": "f32", "cpp_type": "float"},
                        {"name": "enabled", "type": "bool", "cpp_type": "bool"},
                        {"name": "label", "type": "string", "cpp_type": "std::string"},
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
                            }
                        ],
                    },
                    {
                        "kind": "compute",
                        "name": "compute",
                        "static": True,
                        "ports": [
                            {
                                "name": "q",
                                "access": "read",
                                "kind": "scalar",
                                "type": "trading::Quote",
                            },
                            {
                                "name": "fired",
                                "access": "write",
                                "kind": "event",
                                "type": "trading::Price",
                            },
                        ],
                    },
                ],
            },
            {
                "name": "AuditSink",
                "cpp_type": "trading::AuditSink",
                "cpp_header": "trading/nodes.hpp",
                "has_state": True,
                "methods": [
                    {
                        "kind": "event",
                        "name": "on_fire",
                        "static": False,
                        "event_port": "ev",
                        "ports": [
                            {
                                "name": "ev",
                                "access": "read",
                                "kind": "event_payload",
                                "type": "trading::Price",
                            }
                        ],
                    }
                ],
            },
        ],
    }

    code = generate_bundle(custom_registry)
    mod_path = tmp_path / "trading_gen.py"
    mod_path.write_text(code, encoding="utf-8")
    m = _import_module_from_path("_tapeout_test_trading_gen", mod_path)

    with Graph() as g:
        q = g.add_external("q", m.Quote)
        assert q.bid.type_name() == "trading::Price"
        cfg = m.PulseCfg(count=3, delta=-2, scale=1.5, enabled=True, label="main")
        ev = m.Pulse(q=q, cfg=cfg)
        assert ev.is_event and not ev.is_external
        sink = m.AuditSink(ev).unique_name("audit")
        assert g.get_by_unique_name("audit", type(sink)) is sink

    # Numeric range, overflow, and strict type checks via Pydantic ValidationError
    with pytest.raises(ValidationError, match="u64"):
        m.PulseCfg(count=-1, delta=0, scale=1.0, enabled=True, label="x")
    with pytest.raises(ValidationError, match="u64"):
        m.PulseCfg(count=1 << 64, delta=0, scale=1.0, enabled=True, label="x")
    with pytest.raises(ValidationError, match="i64"):
        m.PulseCfg(count=1, delta=1 << 63, scale=1.0, enabled=True, label="x")
    with pytest.raises(ValidationError, match="f32"):
        m.PulseCfg(count=1, delta=0, scale=1e300, enabled=True, label="x")
    with pytest.raises(ValidationError, match="overflows"):
        m.PulseCfg(count=1, delta=0, scale=10**400, enabled=True, label="x")
    with pytest.raises(ValidationError, match="expected bool"):
        m.PulseCfg(count=1, delta=0, scale=1.0, enabled=1, label="x")


def test_registry_validation_rejects_collisions_templates_and_invalid_ports() -> None:
    assert unqualified_cpp_name("ns::Config<std::string>") == "Config<std::string>"

    # Template specialization node name rejected with clear message
    with pytest.raises(ValueError, match="template specialization"):
        load_registry(
            {
                "schema_version": 2,
                "types": [],
                "nodes": [
                    {
                        "name": "EMA<double>",
                        "cpp_type": "ns::EMA<double>",
                        "cpp_header": "nodes.hpp",
                        "has_state": True,
                        "methods": [_COMPUTE],
                    }
                ],
            }
        )

    # Non-struct type declaring fields rejected
    with pytest.raises(ValueError, match="must not declare fields"):
        load_registry(
            {
                "schema_version": 2,
                "types": [
                    {
                        **_F64,
                        "fields": [{"name": "x", "type": "F64"}],
                    }
                ],
                "nodes": [],
            }
        )

    # Struct field starting with '_' rejected
    with pytest.raises(ValueError, match="reserved"):
        load_registry(
            {
                "schema_version": 2,
                "types": [
                    _F64,
                    {
                        "name": "BadStruct",
                        "cpp_type": "BadStruct",
                        "cpp_header": "bad.hpp",
                        "copy_assignable": True,
                        "kind": "struct",
                        "fields": [{"name": "_graph", "type": "F64"}],
                    },
                ],
                "nodes": [],
            }
        )

    def _port(name: str, access: str, kind: str, typ: str) -> dict[str, str]:
        return {"name": name, "access": access, "kind": kind, "type": typ}

    # Multi-output {Node}Outputs symbol collision rejected
    with pytest.raises(ValueError, match="AlertOutputs"):
        load_registry(
            {
                "schema_version": 2,
                "types": [_F64],
                "nodes": [
                    {
                        "name": "Alert",
                        "cpp_type": "Alert",
                        "cpp_header": "nodes.hpp",
                        "has_state": False,
                        "methods": [
                            {
                                "kind": "compute",
                                "name": "compute",
                                "ports": [
                                    _port("a", "write", "scalar", "F64"),
                                    _port("b", "write", "scalar", "F64"),
                                ],
                            }
                        ],
                    },
                    {
                        "name": "AlertOutputs",
                        "cpp_type": "AlertOutputs",
                        "cpp_header": "nodes.hpp",
                        "has_state": False,
                        "methods": [{"kind": "compute", "name": "run"}],
                    },
                ],
            }
        )

    # Order-independent param struct vs later node name collision rejected
    with pytest.raises(ValueError, match="Foo"):
        load_registry(
            {
                "schema_version": 2,
                "types": [],
                "nodes": [
                    {
                        "name": "First",
                        "cpp_type": "First",
                        "cpp_header": "nodes.hpp",
                        "has_state": False,
                        "params": {
                            "cpp_type": "ns::Foo",
                            "cpp_header": "foo.hpp",
                            "type": "struct",
                            "fields": [{"name": "enabled", "type": "bool", "cpp_type": "bool"}],
                        },
                        "methods": [
                            {
                                "kind": "init",
                                "name": "init",
                                "ports": [_port("cfg", "read", "param", "struct")],
                            }
                        ],
                    },
                    {
                        "name": "Foo",
                        "cpp_type": "ns::FooNode",
                        "cpp_header": "nodes.hpp",
                        "methods": [_COMPUTE],
                    },
                ],
            }
        )

    # Param struct field colliding with Pydantic BaseModel member rejected
    with pytest.raises(ValueError, match="Pydantic BaseModel"):
        load_registry(
            {
                "schema_version": 2,
                "types": [],
                "nodes": [
                    {
                        "name": "BadParam",
                        "cpp_type": "BadParam",
                        "cpp_header": "nodes.hpp",
                        "has_state": False,
                        "params": {
                            "cpp_type": "ns::BadCfg",
                            "cpp_header": "config.hpp",
                            "type": "struct",
                            "fields": [
                                {"name": "model_config", "type": "f64", "cpp_type": "double"}
                            ],
                        },
                        "methods": [
                            {
                                "kind": "init",
                                "name": "init",
                                "ports": [_port("cfg", "read", "param", "struct")],
                            }
                        ],
                    }
                ],
            }
        )

    # node.params declared without corresponding param port in methods rejected
    with pytest.raises(ValueError, match="without a corresponding param port"):
        load_registry(
            {
                "schema_version": 2,
                "types": [],
                "nodes": [
                    {
                        "name": "MissingParamPort",
                        "cpp_type": "MissingParamPort",
                        "cpp_header": "nodes.hpp",
                        "has_state": False,
                        "params": {"cpp_type": "double", "type": "f64"},
                        "methods": [{"kind": "init", "name": "init"}],
                    }
                ],
            }
        )

    # param port declared without node.params rejected
    with pytest.raises(ValueError, match="without node.params"):
        load_registry(
            {
                "schema_version": 2,
                "types": [],
                "nodes": [
                    {
                        "name": "StrayParamPort",
                        "cpp_type": "StrayParamPort",
                        "cpp_header": "nodes.hpp",
                        "has_state": False,
                        "methods": [
                            {
                                "kind": "init",
                                "name": "init",
                                "ports": [_port("initial", "read", "param", "f64")],
                            }
                        ],
                    }
                ],
            }
        )

    # param port colliding with scalar input port rejected
    with pytest.raises(ValueError, match="DupParamInput.*x.*collides"):
        load_registry(
            {
                "schema_version": 2,
                "types": [_F64],
                "nodes": [
                    {
                        "name": "DupParamInput",
                        "cpp_type": "DupParamInput",
                        "cpp_header": "nodes.hpp",
                        "has_state": False,
                        "params": {"cpp_type": "double", "type": "f64"},
                        "methods": [
                            {
                                "kind": "init",
                                "name": "init",
                                "ports": [_port("x", "read", "param", "f64")],
                            },
                            {
                                "kind": "compute",
                                "name": "compute",
                                "ports": [_port("x", "read", "scalar", "F64")],
                            },
                        ],
                    }
                ],
            }
        )

    # Input port colliding with generated type name rejected
    with pytest.raises(ValueError, match="collides with generated"):
        load_registry(
            {
                "schema_version": 2,
                "types": [_F64],
                "nodes": [
                    {
                        "name": "BadPort",
                        "cpp_type": "BadPort",
                        "cpp_header": "nodes.hpp",
                        "has_state": False,
                        "methods": [
                            {
                                "kind": "compute",
                                "name": "compute",
                                "ports": [_port("F64", "read", "scalar", "F64")],
                            }
                        ],
                    }
                ],
            }
        )

    # Port appearing as both read and write rejected
    with pytest.raises(ValueError, match="both read and write"):
        load_registry(
            {
                "schema_version": 2,
                "types": [_F64],
                "nodes": [
                    {
                        "name": "InOut",
                        "cpp_type": "InOut",
                        "cpp_header": "nodes.hpp",
                        "has_state": False,
                        "methods": [
                            {
                                "kind": "compute",
                                "name": "compute",
                                "ports": [_port("x", "read", "scalar", "F64")],
                            },
                            {
                                "kind": "init",
                                "name": "init",
                                "ports": [_port("x", "write", "scalar", "F64")],
                            }
                        ],
                    }
                ],
            }
        )
