"""End-to-end tests for tapeout.codegen against C++ basic_registry.json and adversarial cases."""

from __future__ import annotations

import ast
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from tapeout import ExternalRef, Graph
from tapeout.codegen import (
    generate_bundle,
    generate_nodes_code,
    generate_params_code,
    generate_types_code,
    load_registry,
)
from tapeout.codegen.generate import main as codegen_cli
from tapeout.codegen.registry import unqualified_cpp_name

BASIC_REGISTRY_PATH = (
    Path(__file__).resolve().parent.parent / "cpp" / "tests" / "golden" / "basic_registry.json"
)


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
        assert thresh.ref == thresh_kw.ref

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
        # Raw ExternalRef is also accepted on event ports (consistent with Edge.is_event)
        raw_px = m.F64(ExternalRef("px"), g)
        _ = m.EventLogger(log=raw_px)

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
    from tapeout import NodeCall

    const_node = g.nodes[0]
    assert isinstance(const_node, NodeCall)
    assert const_node.params == m.ConstantInit(value=100.0)
    assert type(const_node.params) is m.ConstantInit

    serialized = json.loads(g.to_json())
    assert serialized["schema_version"] == 2
    add_node = serialized["nodes"][1]
    assert add_node["definition"] == "Add"
    assert add_node["inputs"]["a"] == {"ext": "px"}
    assert serialized["nodes"][0]["params"] == {"value": 100.0}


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
    #    node named NodeCall, param struct, input port named `params` & `output_scalar`,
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
            {"name": "Scalar", "cpp_type": "user::Scalar", "kind": "builtin"},
            {"name": "Graph", "cpp_type": "user::Graph", "kind": "builtin"},
            {"name": "BaseModel", "cpp_type": "user::BaseModel", "kind": "builtin"},
            {"name": "ConfigDict", "cpp_type": "user::ConfigDict", "kind": "builtin"},
        ],
        "nodes": [
            {
                "name": "NodeCall",
                "cpp_type": "user::NodeCall",
                "has_state": False,
                "params": {
                    "cpp_type": "user::EmptyCfg",
                    "type": "struct",
                    "fields": [{"name": "v", "type": "f64"}],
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
    EmptyCfg,
    Event as UserEvent,
    NodeCall as UserNode,
    Scalar as UserScalar,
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
        us = UserNode(output_scalar=ue, params=ub, cfg=EmptyCfg(v=1.0))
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
            {"name": "trading::Price", "cpp_type": "trading::Price", "kind": "opaque"},
            {
                "name": "trading::Quote",
                "cpp_type": "trading::Quote",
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
                "has_state": False,
                "params": {
                    "cpp_type": "trading::PulseCfg",
                    "type": "struct",
                    "fields": [
                        {"name": "count", "type": "u64"},
                        {"name": "delta", "type": "i64"},
                        {"name": "scale", "type": "f32"},
                        {"name": "enabled", "type": "bool"},
                        {"name": "label", "type": "string"},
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


def test_registry_validation_rejects_collisions_templates_and_bad_schemas() -> None:
    assert unqualified_cpp_name("ns::Config<std::string>") == "Config<std::string>"

    with pytest.raises(ValueError, match="schema_version"):
        load_registry({"schema_version": 1, "types": [], "nodes": []})

    # Template specialization node name rejected with clear message
    dummy_compute = [{"kind": "compute", "name": "compute", "static": True, "ports": []}]
    with pytest.raises(ValueError, match="template specialization"):
        load_registry(
            {
                "schema_version": 2,
                "types": [],
                "nodes": [
                    {
                        "name": "EMA<double>",
                        "cpp_type": "ns::EMA<double>",
                        "has_state": True,
                        "methods": dummy_compute,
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
                        "name": "F64",
                        "cpp_type": "double",
                        "kind": "builtin",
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
                    {"name": "F64", "cpp_type": "double", "kind": "builtin"},
                    {
                        "name": "BadStruct",
                        "cpp_type": "BadStruct",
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
                "types": [{"name": "F64", "cpp_type": "double", "kind": "builtin"}],
                "nodes": [
                    {
                        "name": "Alert",
                        "cpp_type": "Alert",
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
                        "has_state": False,
                        "methods": dummy_compute,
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
                        "has_state": False,
                        "params": {
                            "cpp_type": "ns::Foo",
                            "type": "struct",
                            "fields": [{"name": "v", "type": "f64"}],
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
                        "has_state": False,
                        "methods": dummy_compute,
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
                        "has_state": False,
                        "params": {
                            "cpp_type": "ns::BadCfg",
                            "type": "struct",
                            "fields": [{"name": "model_config", "type": "f64"}],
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
                        "has_state": False,
                        "params": {"cpp_type": "double", "type": "f64"},
                        "methods": dummy_compute,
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
    with pytest.raises(ValueError, match="collides with an input port"):
        load_registry(
            {
                "schema_version": 2,
                "types": [{"name": "F64", "cpp_type": "double", "kind": "builtin"}],
                "nodes": [
                    {
                        "name": "DupParamInput",
                        "cpp_type": "DupParamInput",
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
                "types": [{"name": "F64", "cpp_type": "double", "kind": "builtin"}],
                "nodes": [
                    {
                        "name": "BadPort",
                        "cpp_type": "BadPort",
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
                "types": [{"name": "F64", "cpp_type": "double", "kind": "builtin"}],
                "nodes": [
                    {
                        "name": "InOut",
                        "cpp_type": "InOut",
                        "has_state": False,
                        "methods": [
                            {
                                "kind": "compute",
                                "name": "compute",
                                "ports": [
                                    _port("x", "read", "scalar", "F64"),
                                    _port("x", "write", "scalar", "F64"),
                                ],
                            }
                        ],
                    }
                ],
            }
        )
