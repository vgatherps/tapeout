"""End-to-end tests for tapeout.codegen against C++ basic_registry.json and adversarial cases."""

from __future__ import annotations

import ast
import inspect
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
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
    resolve_node_ports,
)
from tapeout.codegen.generate import main as codegen_cli
from tapeout.codegen.registry import unqualified_cpp_name
from tests.emit._generated import generate_and_load, load_generated_module
from tests.prep.builders import import_generated_basic_module
from tests.registry_builders import JsonObject

BASIC_REGISTRY_PATH = (
    Path(__file__).resolve().parent.parent / "cpp" / "tests" / "golden" / "basic_registry.json"
)


@dataclass(frozen=True, slots=True)
class _InvalidRegistryCase:
    payload: JsonObject
    match: str


_F64: JsonObject = {"name": "F64", "cpp_type": "double", "kind": "builtin"}
_COMPUTE: JsonObject = {"kind": "compute", "name": "run"}
_INIT: JsonObject = {"kind": "init", "name": "setup"}
_NODE: JsonObject = {"name": "Read", "cpp_type": "Read", "methods": [_COMPUTE]}
_CONFIG: JsonObject = {
    "cpp_type": "Config",
    "type": "struct",
    "fields": [{"name": "x", "type": "i64", "cpp_type": "std::int64_t"}],
}
_PARAM_INIT: JsonObject = {
    **_INIT,
    "ports": [{"name": "cfg", "access": "read", "kind": "param", "type": "struct"}],
}
_PAYLOAD: JsonObject = {
    "name": "tick",
    "kind": "event_payload",
    "access": "read",
    "type": "F64",
}
_EVENT: JsonObject = {"kind": "event", "name": "on_tick", "ports": [_PAYLOAD]}


def _port(name: str, access: str, kind: str, typ: str) -> JsonObject:
    return {"name": name, "access": access, "kind": kind, "type": typ}


@pytest.fixture(scope="module")
def basic_mod(tmp_path_factory: pytest.TempPathFactory) -> ModuleType:
    return import_generated_basic_module(
        tmp_path_factory.mktemp("codegen_basic"), "_tapeout_test_codegen_basic"
    )


def test_python_identifier_and_repeated_ordinary_port_resolution() -> None:
    quote = {
        "name": "Quote",
        "cpp_type": "Quote",
        "kind": "struct",
        "fields": [{"name": "lambda", "type": "F64"}],
    }
    with pytest.raises(ValueError, match="invalid Python identifier 'lambda'"):
        load_registry({"schema_version": 2, "types": [_F64, quote], "nodes": []})

    params = {**_CONFIG, "fields": [{"name": "lambda", "type": "i64", "cpp_type": "std::int64_t"}]}
    bad_node = {**_NODE, "params": params, "methods": [_PARAM_INIT]}
    with pytest.raises(ValueError, match="invalid Python identifier 'lambda'"):
        load_registry({"schema_version": 2, "types": [], "nodes": [bad_node]})

    source = _port("x", "read", "scalar", "F64")
    output = _port("result", "write", "scalar", "F64")
    ports = [source, output]
    node = {**_NODE, "methods": [{**_INIT, "ports": ports}, {**_COMPUTE, "ports": ports}]}
    registry = load_registry({"schema_version": 2, "types": [_F64], "nodes": [node]})
    resolved = resolve_node_ports(registry.nodes[0], {"F64"})
    assert [p.name for p in resolved.scalar_inputs] == ["x"]
    assert [p.name for p in resolved.outputs] == ["result"]


def _matrix_bindings(tmp_path: Path, *, stacked: bool) -> ModuleType:
    matrix: JsonObject = {"type": "matrix", "item": {"type": "f64", "cpp_type": "double"}}
    x: JsonObject = {"name": "x", "access": "read", "kind": "scalar", "type": "F64"}
    y: JsonObject = {**x, "name": "y", "access": "write"}
    params: JsonObject = {"type": "list", "item": matrix} if stacked else matrix
    param: JsonObject = {
        "name": "weights", "access": "read", "kind": "param", "type": params["type"]
    }
    node: JsonObject = {
        **_NODE,
        "params": params,
        "methods": [{**_INIT, "ports": [param]}, {**_COMPUTE, "ports": [x, y]}],
    }
    registry = load_registry({"schema_version": 2, "nodes": [node], "types": [_F64]})
    return generate_and_load(tmp_path, registry, name="weights")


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
    param = _port("cfg", "read", "param", "struct")
    output = _port("out", "write", "scalar", "int")
    node = {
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
        "name": "Limit",
        "cpp_type": "Limit",
        "params": {"type": "u64", "cpp_type": "std::uint64_t", "fields": []},
        "methods": [{**_INIT, "ports": [{**param, "type": "u64"}, output]}],
    }
    data = {"schema_version": 2, "types": [value], "nodes": [node, other]}
    source = tmp_path / "registry.json"
    source.write_text(json.dumps(data))
    target = tmp_path / ("ints" if split else "ints.py")
    codegen_cli([str(source), "--split-dir" if split else "-o", str(target)])
    name = "_tapeout_test_ints"
    try:
        m = load_generated_module(target / "__init__.py" if split else target, name=name)
        assert get_type_hints(m.Limit)["cfg"] is int
        assert get_type_hints(m.Limit)["return"] is m.int
        assert m.Config(x=1, Band={"x": 5}).Band == m.Band(x=5)
        with Graph() as graph:
            assert type(m.Read(m.Config(x=-3))) is m.int
            assert type(m.Limit(4)) is m.int
        assert [n["params"] for n in json.loads(graph.to_json())["nodes"]] == [
            {"x": -3, "Band": None}, 4,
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
    node = {**_NODE, "nttp_params": [n, bias], "methods": [{**_COMPUTE, "ports": [x, out]}]}
    source = tmp_path / "registry.json"
    source.write_text(json.dumps({"schema_version": 2, "types": [_F64, value], "nodes": [node]}))
    target = tmp_path / ("family" if split else "family.py")
    codegen_cli([str(source), "--split-dir" if split else "-o", str(target)])
    name = "_tapeout_test_family"
    try:
        m = load_generated_module(target / "__init__.py" if split else target, name=name)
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
    m = load_generated_module(mod_path, name="_tapeout_test_basic_gen")
    assert registry.fingerprint == m.REGISTRY_HASH

    assert issubclass(m.ConstantInit, BaseModel)
    init_cfg = m.ConstantInit(value=100)
    with pytest.raises(ValidationError, match="extra_forbidden"):
        m.ConstantInit(value=100, bogus=2)
    with pytest.raises(ValidationError, match="frozen_instance"):
        init_cfg.value = 5
    assert init_cfg.value == 100.0
    assert m.ConstantInit.model_validate_json('{"value": 100.0}') == init_cfg

    with Graph() as g:
        px = m.F64.external("px")
        tick = m.Unit.external("tick")
        thresh = m.Constant(init_cfg)
        thresh_kw = m.Constant(init_data=m.ConstantInit(value=100.0))
        assert thresh.ref != thresh_kw.ref

        summed = m.Add(a=px, b=thresh)
        with pytest.raises(TypeError):
            m.Add(px, thresh)

        # Scalar inputs strip triggers via data_of, so plain & trigger_like edges deduplicate!
        assert m.Add(a=summed, b=thresh).ref == m.Add(a=summed.trigger_like(tick), b=thresh).ref

        alert = m.ThresholdAlert(threshold=thresh, value=summed).tag("risk").unique_name("alert_0")
        logged = m.EventLogger(alert.alert)
        raw_px = m.F64(ExternalRef("px"), g)
        assert m.Add(a=raw_px, b=thresh).ref == summed.ref
        with pytest.raises(TypeError, match="requires an event or external"):
            m.EventLogger(log=raw_px)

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

    const_node = g.nodes[0]
    assert isinstance(const_node, NodeCall)
    assert const_node.params == m.ConstantInit(value=100.0)
    assert type(const_node.params) is m.ConstantInit

    serialized = json.loads(g.to_json())
    assert serialized["schema_version"] == 2
    assert serialized["nodes"][0]["params"] == {"value": 100.0}
    add_node = serialized["nodes"][2]
    assert add_node["definition"] == "Add"
    assert add_node["inputs"] == {"a": {"ext": "px"}, "b": {"node": 0, "port": "output"}}


def test_map_factory_metadata_shapes_types_and_graph_isolation(basic_mod: ModuleType) -> None:
    m = basic_mod
    assert hasattr(m.Add, "map") and not hasattr(m.ThresholdAlert, "map")
    assert (m.Add.map.__name__, m.Add.map.__qualname__) == ("map", "Add.map")
    assert str(inspect.signature(m.Add)) == (
        "(*, a: 'F64', b: 'F64', graph: '_to.Graph | None' = None) -> 'F64'"
    )
    assert get_type_hints(m.Add) == {"a": m.F64, "b": m.F64, "graph": Graph | None, "return": m.F64}
    assert m.Add.__doc__ == "Create a `Add` node (`tapeout_test::Add`)."

    # Reserved mapped handle name rejected
    registry = json.loads(BASIC_REGISTRY_PATH.read_text())
    registry["types"].append(
        {"name": "InterleavedMappedOutputs", "cpp_type": "Other", "kind": "opaque"}
    )
    with pytest.raises(ValueError, match="InterleavedMappedOutputs"):
        load_registry(registry)

    # Single mapped call for 1,000 elements
    with Graph() as g:
        x = m.F64.external_tensor("x", (1000,))
        y = m.Add.map(a=x, b=x)
    assert y.shape == (1000,)
    (call,) = g.nodes.values()
    assert isinstance(call, NodeCall) and call.map_shape == (1000,)
    assert "Add" in g.contracts.nodes

    # Shape, element type, and event checks
    with Graph():
        scalar = m.F64.external("s")
        v = m.F64.external_tensor("v", (6,))
        v2 = m.F64.external_tensor("v2", (2,))
        matrix = m.F64.external_tensor("m", (2, 3))
        tick = m.Unit.external("tick")
        with pytest.raises(TypeError, match="at least one tensor"):
            m.Add.map(a=scalar, b=scalar)
        with pytest.raises(TypeError, match=r"^Add\.map\(\) missing .*'b'"):
            m.Add.map(a=v)
        with pytest.raises(ValueError, match=r"'a'.*\(6,\).*'b'.*\(2, 3\).*use v\[None, :\]"):
            m.Add.map(a=v, b=matrix)
        with pytest.raises(TypeError, match=r"port 'a' expected F64 or Tensor\[F64\], got Unit"):
            m.Add.map(a=tick, b=v2)
        with pytest.raises(TypeError, match=r"port 'b' expected Tensor\[F64\], got Tensor\[Unit\]"):
            m.Add.map(a=v2, b=m.Unit.external_tensor("ticks", (2,)))
        with pytest.raises(TypeError, match="event port 'log' requires an event"):
            m.EventLogger.map(m.Add.map(a=v2, b=v2))
        with pytest.raises(TypeError, match="event port 'new_value' requires an event"):
            m.Counter.map(trigger=m.Unit.external_tensor("t", (2,)), new_value=v2[0], initial=0)

    # Graph isolation
    gx = m.F64.external_tensor("x", (2,), graph=Graph())
    gy = m.F64.external("y", graph=Graph())
    with pytest.raises(ValueError, match="different Graph instances"):
        m.Add.map(a=gx, b=gy)
    with pytest.raises(ValueError, match="explicit `graph`"):
        m.Add.map(a=gx, b=gx, graph=gy.graph)
    with Graph(), pytest.raises(ValueError, match="ambient"):
        m.Add.map(a=gx, b=gx)


def test_generated_external_event_roles_bundle_and_split(tmp_path: Path) -> None:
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
    scalars = [_port(name, "write", "scalar", "F64") for name in ("D", "other")]
    for name, outputs in (("Pack", [block]), ("Pair", [row, block]), ("Split", scalars)):
        ports = [_port("x", "read", "scalar", "F64"), *outputs]
        registry["nodes"].append({
            "name": name, "cpp_type": name, "methods": [{**_COMPUTE, "ports": ports}],
        })
    source = tmp_path / "registry.json"
    source.write_text(json.dumps(registry))
    codegen_cli([str(source), "-o", str(tmp_path / "bundle_bindings.py")])
    codegen_cli([str(source), "--split-dir", str(tmp_path / "split_bindings")])

    def _client_valid(mod_name: str) -> str:
        return f"""from typing import assert_type
from {mod_name} import (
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

    # Single mypy --strict invocation checks BOTH bundle and split consumers together!
    clients = [("client_bundle.py", "bundle_bindings"), ("client_split.py", "split_bindings")]
    valid_texts: dict[str, str] = {}
    for fname, mod_name in clients:
        valid = _client_valid(mod_name)
        valid_texts[fname] = valid
        (tmp_path / fname).write_text(valid + "\n".join(line for line, _ in static_errors))

    check = subprocess.run(
        [sys.executable, "-m", "mypy", "--strict", str(tmp_path)],
        text=True, capture_output=True,
    )
    errors = [line for line in check.stdout.splitlines() if ": error:" in line]
    assert check.returncode == 1 and len(errors) == 2 * len(static_errors), (
        check.stdout + check.stderr
    )
    for fname, _ in clients:
        file_errors = [line for line in errors if f"{fname}:" in line]
        assert len(file_errors) == len(static_errors), check.stdout
        for number, ((_, code), error) in enumerate(
            zip(static_errors, file_errors, strict=True), start=valid_texts[fname].count("\n") + 1
        ):
            assert f"{fname}:{number}: error:" in error and f"[{code}]" in error, check.stdout

    # Verify runtime assertions + TypeError guards for both bundle and split.
    for fname, _ in clients:
        runtime = [valid_texts[fname], "import pytest"]
        for line, code in invalid:
            message = "requires external handles" if code == "list-item" else "requires an event"
            runtime.append(f"with pytest.raises(TypeError, match={message!r}):\n    {line}")
        (tmp_path / fname).write_text("\n".join(runtime))
        subprocess.run([sys.executable, str(tmp_path / fname)], check=True)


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

    def factories(name: str) -> ModuleType:
        module = tmp_path / f"{name}.py"
        module.write_text(generate_nodes_code(load_registry(raw), types_module=package))
        return load_generated_module(module)

    try:
        prices = factories("_standalone_prices")
        with Graph() as graph:
            graph.add_output("mid", prices.MidPrice(bbo=prices.BBO.external("book")))
        registry = index_registry(load_registry(BASIC_REGISTRY_PATH))
        for source in (graph, load_graph_json(graph.to_json())):
            prepare_graph(source, registry, require_contracts=True)

        for alias in ("BBO", "Point2D"):
            with monkeypatch.context() as patch:
                shared = sys.modules[package]
                patch.setattr(shared, "F64", getattr(shared, alias))
                with pytest.raises(ValueError, match=f"expected 'F64', found '{alias}'"):
                    factories("_aliased_prices")

        raw["nodes"][0]["methods"][0]["ports"] = [_port("book", "write", "scalar", "BBO")]
        raw["types"].append({"name": "F32", "cpp_type": "float", "kind": "builtin"})
        for field in types["Level"]["fields"]:
            field["type"] = "F32"
        with pytest.raises(
            ValueError, match=r"Level.fields\[0\].type: expected 'F32', found 'F64'"
        ):
            factories("_stale_prices")

        types["BBO"]["name"] = "old::BBO"
        raw["nodes"][0]["methods"][0]["ports"][0]["type"] = "old::BBO"
        with pytest.raises(ValueError, match="BBO.name: expected 'old::BBO', found 'BBO'"):
            factories("_renamed_book")
    finally:
        for suffix in ("", ".types", ".nodes", ".params"):
            sys.modules.pop(package + suffix, None)


def test_generated_bundle_split_empty_shadowing_and_unranked_event_pass_mypy_and_ruff(
    tmp_path: Path,
) -> None:
    # 1. Single-module bundle + nested parent dir creation + split (relative & --package absolute)
    bundle_file = tmp_path / "nested" / "basic_bundle.py"
    assert codegen_cli([str(BASIC_REGISTRY_PATH), "-o", str(bundle_file)]) == 0
    pkg_dir = tmp_path / "basic_pkg"
    assert codegen_cli([str(BASIC_REGISTRY_PATH), "--split-dir", str(pkg_dir)]) == 0
    abs_pkg_dir = tmp_path / "abs_pkg"
    assert (
        codegen_cli(
            [str(BASIC_REGISTRY_PATH), "--split-dir", str(abs_pkg_dir), "--package", "abs_pkg"]
        )
        == 0
    )

    # 2. Empty registry split & bundle (must have ZERO ruff F401/I001!)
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

    # 3. Event tensor without declared rank
    ev_payload = {**_PAYLOAD, "kind": "event_tensor_payload"}
    ev_source = tmp_path / "unranked_ev.json"
    ev_reg = {
        "schema_version": 2,
        "types": [_F64],
        "nodes": [{**_NODE, "methods": [{**_EVENT, "ports": [ev_payload]}]}],
    }
    ev_source.write_text(json.dumps(ev_reg))
    ev_pkg = tmp_path / "ev_bindings"
    assert codegen_cli([str(ev_source), "--split-dir", str(ev_pkg)]) == 0

    # 4. Adversarial registry: user types shadowing core names + nasty docstrings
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
                {"name": name, "cpp_type": f"user::{name}", "kind": "builtin"}
                for name in ("Scalar", "Graph", "BaseModel", "ConfigDict")
            ),
        ],
        "nodes": [{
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
                    "kind": "init", "name": "init",
                    "ports": [_port("cfg", "read", "param", "struct")],
                },
                {
                    "kind": "compute",
                    "name": "compute",
                    "ports": [
                        _port("output_scalar", "read", "scalar", "user::Event"),
                        _port("params", "read", "scalar", "BaseModel"),
                        _port("out", "write", "scalar", "Scalar"),
                    ],
                },
            ],
        }],
    }
    shadow_bundle = tmp_path / "shadow_bundle.py"
    shadow_bundle.write_text(generate_bundle(shadow_reg), encoding="utf-8")

    # 5. Mapped node whose generated lines exceed 100 chars (must still pass ruff!)
    long_source = tmp_path / "long.json"
    long_source.write_text(json.dumps({
        "schema_version": 2,
        "types": [{"name": "VolumeWeightedAveragePrice", "cpp_type": "Vwap", "kind": "opaque"}],
        "nodes": [{
            "name": "ExponentiallyWeightedMovingAverage", "cpp_type": "Ewma",
            "methods": [{"kind": "compute", "name": "compute", "ports": [
                _port(name, access, "scalar", "VolumeWeightedAveragePrice")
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

    # 6. Typed consumer verifying exact static types + unranked event tensor runtime behavior
    consumer = tmp_path / "consumer.py"
    consumer.write_text(
        """from __future__ import annotations

from typing import assert_type

from abs_pkg import Add as AbsAdd, F64 as AbsF64
from basic_pkg import (
    F64, Add, Constant, ConstantInit, Counter, EventLogger, Interleaved,
    InterleavedOutputs, ThresholdAlert, ThresholdAlertOutputs, Unit,
)
from ev_bindings import F64 as EvF64, Read as EvRead
from shadow_bundle import (
    BaseModel as UserBaseModel, Event as UserEvent, NodeCall as UserNode,
    Scalar as UserScalar, UserCfg,
)
from tapeout import Event, External, Graph, NodeCall, Tensor2D, Value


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

        assert_type(EventLogger(ta.alert), F64[Value])
        cnt = Counter(trigger=tick, new_value=px, initial=0.0)
        assert_type(Interleaved(cnt), InterleavedOutputs)

        ax = g.add_external("ax", AbsF64)
        assert_type(AbsAdd(a=ax, b=ax), AbsF64[Value])

        ue = g.add_external("ue", UserEvent)
        ub = g.add_external("ub", UserBaseModel)
        u_out = UserNode(output_scalar=ue, params=ub, cfg=UserCfg(enabled=True))
        assert_type(u_out, UserScalar[Value])

    with Graph() as g_ev:
        clock = EvF64.external("clock")
        EvRead(EvF64.external_tensor("v", (3,)))
        sampled = EvF64.external_tensor("m", (2, 3)).trigger_like(clock)
        call = g_ev.nodes[EvRead(sampled).node_id]
        assert isinstance(call, NodeCall)
        (name, event), = call.tensor_events
        assert name == "tick" and event.ref == sampled.ref and event.shape == (2, 3)
    return g


if __name__ == "__main__":
    build()
""",
        encoding="utf-8",
    )

    mypy_res = subprocess.run(
        [sys.executable, "-m", "mypy", "--strict", str(tmp_path)],
        capture_output=True, text=True, check=False,
    )
    assert mypy_res.returncode == 0, f"mypy failed:\n{mypy_res.stdout}\n{mypy_res.stderr}"
    subprocess.run([sys.executable, str(consumer)], check=True)

    ruff_res = subprocess.run(
        [
            sys.executable, "-m", "ruff", "check",
            str(bundle_file), str(pkg_dir), str(abs_pkg_dir), str(empty_dir),
            str(empty_bundle), str(shadow_bundle), str(long_bundle), str(long_dir), str(ev_pkg),
        ],
        capture_output=True, text=True, check=False,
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
                "name": "trading::Quote", "cpp_type": "trading::Quote",
                "cpp_header": "trading/quote.hpp", "copy_assignable": True, "kind": "struct",
                "fields": [
                    {"name": "bid", "type": "trading::Price"},
                    {"name": "ask", "type": "trading::Price"},
                ],
            },
        ],
        "nodes": [
            {
                "name": "Pulse", "cpp_type": "trading::Pulse", "cpp_header": "trading/nodes.hpp",
                "has_state": False,
                "params": {
                    "cpp_type": "trading::PulseCfg", "cpp_header": "trading/config.hpp",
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
                        "kind": "init", "name": "init", "static": True,
                        "ports": [_port("cfg", "read", "param", "struct")],
                    },
                    {
                        "kind": "compute", "name": "compute", "static": True,
                        "ports": [
                            _port("q", "read", "scalar", "trading::Quote"),
                            _port("fired", "write", "event", "trading::Price"),
                        ],
                    },
                ],
            },
            {
                "name": "AuditSink", "cpp_type": "trading::AuditSink",
                "cpp_header": "trading/nodes.hpp", "has_state": True,
                "methods": [{
                    "kind": "event", "name": "on_fire", "static": False, "event_port": "ev",
                    "ports": [_port("ev", "read", "event_payload", "trading::Price")],
                }],
            },
        ],
    }

    m = generate_and_load(tmp_path, custom_registry, name="_tapeout_test_trading_gen")

    with Graph() as g:
        q = g.add_external("q", m.Quote)
        assert q.bid.type_name() == "trading::Price"
        cfg = m.PulseCfg(count=3, delta=-2, scale=1.5, enabled=True, label="main")
        ev = m.Pulse(q=q, cfg=cfg)
        assert ev.is_event and not ev.is_external
        sink = m.AuditSink(ev).unique_name("audit")
        assert g.get_by_unique_name("audit", type(sink)) is sink

    base_cfg: JsonObject = {
        "count": 1, "delta": 0, "scale": 1.0, "enabled": True, "label": "x",
    }
    bad_cfgs: tuple[tuple[JsonObject, str], ...] = (
        ({"count": -1}, "u64"),
        ({"count": 1 << 64}, "u64"),
        ({"delta": 1 << 63}, "i64"),
        ({"scale": 1e300}, "f32"),
        ({"scale": 10**400}, "overflows"),
        ({"enabled": 1}, "expected bool"),
    )
    for kwargs, match in bad_cfgs:
        with pytest.raises(ValidationError, match=match):
            m.PulseCfg(**{**base_cfg, **kwargs})


def test_codegen_validation_rejects_collisions_templates_and_invalid_ports() -> None:
    assert unqualified_cpp_name("ns::Config<std::string>") == "Config<std::string>"

    def _reg(types: list[JsonObject], nodes: list[JsonObject]) -> JsonObject:
        return {"schema_version": 2, "types": types, "nodes": nodes}

    def _node(
        name: str,
        methods: list[JsonObject],
        *,
        cpp_type: str | None = None,
        params: JsonObject | None = None,
    ) -> JsonObject:
        node: JsonObject = {
            "name": name,
            "cpp_type": cpp_type or name,
            "has_state": False,
            "methods": methods,
        }
        if params is not None:
            node["params"] = params
        return node

    def _m(kind: str, name: str, ports: list[JsonObject]) -> JsonObject:
        return {"kind": kind, "name": name, "ports": ports}

    cfg_init: list[JsonObject] = [_m("init", "init", [_port("cfg", "read", "param", "struct")])]
    cases: tuple[_InvalidRegistryCase, ...] = (
        _InvalidRegistryCase(
            _reg([], [_node("EMA<double>", [_COMPUTE], cpp_type="ns::EMA<double>")]),
            "template specialization",
        ),
        _InvalidRegistryCase(
            _reg([{**_F64, "fields": [{"name": "x", "type": "F64"}]}], []),
            "must not declare fields",
        ),
        _InvalidRegistryCase(
            _reg(
                [
                    _F64,
                    {
                        "name": "BadStruct", "cpp_type": "BadStruct", "kind": "struct",
                        "fields": [{"name": "_graph", "type": "F64"}],
                    },
                ],
                [],
            ),
            "reserved",
        ),
        _InvalidRegistryCase(
            _reg(
                [_F64],
                [
                    _node("Alert", [_m("compute", "compute", [
                        _port("a", "write", "scalar", "F64"),
                        _port("b", "write", "scalar", "F64"),
                    ])]),
                    _node("AlertOutputs", [_COMPUTE]),
                ],
            ),
            "AlertOutputs",
        ),
        _InvalidRegistryCase(
            _reg(
                [],
                [
                    _node(
                        "First",
                        cfg_init,
                        params={
                            "cpp_type": "ns::Foo", "type": "struct",
                            "fields": [{"name": "enabled", "type": "bool", "cpp_type": "bool"}],
                        },
                    ),
                    _node("Foo", [_COMPUTE], cpp_type="ns::FooNode"),
                ],
            ),
            "Foo",
        ),
        _InvalidRegistryCase(
            _reg(
                [],
                [
                    _node(
                        "BadParam",
                        cfg_init,
                        params={
                            "cpp_type": "ns::BadCfg", "type": "struct",
                            "fields": [
                                {"name": "model_config", "type": "f64", "cpp_type": "double"},
                            ],
                        },
                    )
                ],
            ),
            "Pydantic BaseModel",
        ),
        _InvalidRegistryCase(
            _reg(
                [],
                [
                    _node(
                        "MissingParamPort",
                        [{"kind": "init", "name": "init"}],
                        params={"cpp_type": "double", "type": "f64"},
                    )
                ],
            ),
            "without a corresponding param port",
        ),
        _InvalidRegistryCase(
            _reg([], [_node("StrayParamPort", [_m("init", "init", [
                _port("initial", "read", "param", "f64"),
            ])])]),
            "without node.params",
        ),
        _InvalidRegistryCase(
            _reg(
                [_F64],
                [
                    _node(
                        "DupParamInput",
                        [
                            _m("init", "init", [_port("x", "read", "param", "f64")]),
                            _m("compute", "compute", [_port("x", "read", "scalar", "F64")]),
                        ],
                        params={"cpp_type": "double", "type": "f64"},
                    )
                ],
            ),
            "DupParamInput.*x.*collides",
        ),
        _InvalidRegistryCase(
            _reg([_F64], [_node("BadPort", [_m("compute", "compute", [
                _port("F64", "read", "scalar", "F64"),
            ])])]),
            "collides with generated",
        ),
        _InvalidRegistryCase(
            _reg(
                [_F64],
                [_node("InOut", [
                    _m("compute", "compute", [_port("x", "read", "scalar", "F64")]),
                    _m("init", "init", [_port("x", "write", "scalar", "F64")]),
                ])],
            ),
            "both read and write",
        ),
    )
    for case in cases:
        with pytest.raises(ValueError, match=case.match):
            load_registry(case.payload)
