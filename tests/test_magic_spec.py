"""End-to-end tests for declarative MagicSpec codegen (single-module, split, mypy, ruff)."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from tapeout import Graph, NodeCall
from tapeout.codegen import (
    CallableTarget,
    LiteralSpec,
    MagicSpec,
    NodeTarget,
    OpMethod,
    OpOverload,
    binary_op,
    generate_bundle,
    load_registry,
    resolve_magic_spec,
    unary_op,
)
from tapeout.codegen.generate import main as codegen_cli


def _port(name: str, access: str, kind: str, typ: str) -> dict[str, str]:
    return {"name": name, "access": access, "kind": kind, "type": typ}


def _rich_registry_dict() -> dict[str, Any]:
    return {
        "schema_version": 2,
        "types": [
            {"name": "F64", "cpp_type": "double", "kind": "builtin"},
            {"name": "F32", "cpp_type": "float", "kind": "builtin"},
            {"name": "Unit", "cpp_type": "tapeout::Unit", "kind": "builtin"},
            {"name": "FancyBool", "cpp_type": "tapeout::FancyBool", "kind": "builtin"},
            {"name": "trading::Price", "cpp_type": "trading::Price", "kind": "opaque"},
            {"name": "trading::Spread", "cpp_type": "trading::Spread", "kind": "opaque"},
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
                "name": "Constant",
                "cpp_type": "ops::Constant",
                "has_state": False,
                "params": {
                    "cpp_type": "ops::ConstantInit",
                    "type": "struct",
                    "fields": [{"name": "value", "type": "f64"}],
                },
                "methods": [
                    {
                        "kind": "init",
                        "name": "init",
                        "ports": [
                            _port("init_data", "read", "param", "struct"),
                            _port("output", "write", "scalar", "F64"),
                        ],
                    }
                ],
            },
            {
                "name": "ConstF32",
                "cpp_type": "ops::ConstF32",
                "has_state": False,
                "params": {"cpp_type": "float", "type": "f32"},
                "methods": [
                    {
                        "kind": "init",
                        "name": "init",
                        "ports": [
                            _port("value", "read", "param", "f32"),
                            _port("output", "write", "scalar", "F32"),
                        ],
                    }
                ],
            },
            {
                "name": "Add",
                "cpp_type": "ops::Add",
                "has_state": False,
                "methods": [
                    {
                        "kind": "compute",
                        "name": "compute",
                        "ports": [
                            _port("a", "read", "scalar", "F64"),
                            _port("b", "read", "scalar", "F64"),
                            _port("output", "write", "scalar", "F64"),
                        ],
                    }
                ],
            },
            {
                "name": "Sub",
                "cpp_type": "ops::Sub",
                "has_state": False,
                "methods": [
                    {
                        "kind": "compute",
                        "name": "compute",
                        "ports": [
                            _port("a", "read", "scalar", "F64"),
                            _port("b", "read", "scalar", "F64"),
                            _port("output", "write", "scalar", "F64"),
                        ],
                    }
                ],
            },
            {
                "name": "Neg",
                "cpp_type": "ops::Neg",
                "has_state": False,
                "methods": [
                    {
                        "kind": "compute",
                        "name": "compute",
                        "ports": [
                            _port("x", "read", "scalar", "F64"),
                            _port("output", "write", "scalar", "F64"),
                        ],
                    }
                ],
            },
            {
                "name": "ClampF64",
                "cpp_type": "ops::ClampF64",
                "has_state": False,
                "methods": [
                    {
                        "kind": "compute",
                        "name": "compute",
                        "ports": [
                            _port("value", "read", "scalar", "F64"),
                            _port("lo", "read", "scalar", "F64"),
                            _port("hi", "read", "scalar", "F64"),
                            _port("output", "write", "scalar", "F64"),
                        ],
                    }
                ],
            },
            {
                "name": "EventLogger",
                "cpp_type": "ops::EventLogger",
                "has_state": True,
                "methods": [
                    {
                        "kind": "event",
                        "name": "on_log",
                        "event_port": "log",
                        "ports": [
                            _port("log", "read", "event_payload", "F64"),
                            _port("last", "write", "scalar", "F64"),
                        ],
                    }
                ],
            },
            {
                "name": "BoolToEvent",
                "cpp_type": "ops::BoolToEvent",
                "has_state": False,
                "methods": [
                    {
                        "kind": "compute",
                        "name": "compute",
                        "ports": [
                            _port("flag", "read", "scalar", "FancyBool"),
                            _port("fired", "write", "event", "Unit"),
                        ],
                    }
                ],
            },
            {
                "name": "SelectF64",
                "cpp_type": "ops::SelectF64",
                "has_state": False,
                "methods": [
                    {
                        "kind": "compute",
                        "name": "compute",
                        "ports": [
                            _port("flag", "read", "scalar", "FancyBool"),
                            _port("if_true", "read", "scalar", "F64"),
                            _port("if_false", "read", "scalar", "F64"),
                            _port("output", "write", "scalar", "F64"),
                        ],
                    }
                ],
            },
            {
                "name": "SelectF32",
                "cpp_type": "ops::SelectF32",
                "has_state": False,
                "methods": [
                    {
                        "kind": "compute",
                        "name": "compute",
                        "ports": [
                            _port("flag", "read", "scalar", "FancyBool"),
                            _port("if_true", "read", "scalar", "F32"),
                            _port("if_false", "read", "scalar", "F32"),
                            _port("output", "write", "scalar", "F32"),
                        ],
                    }
                ],
            },
            {
                "name": "PriceDiff",
                "cpp_type": "trading::PriceDiff",
                "has_state": False,
                "methods": [
                    {
                        "kind": "compute",
                        "name": "compute",
                        "ports": [
                            _port("a", "read", "scalar", "trading::Price"),
                            _port("b", "read", "scalar", "trading::Price"),
                            _port("spread", "write", "scalar", "trading::Spread"),
                        ],
                    }
                ],
            },
            {
                "name": "PriceShift",
                "cpp_type": "trading::PriceShift",
                "has_state": False,
                "methods": [
                    {
                        "kind": "compute",
                        "name": "compute",
                        "ports": [
                            _port("price", "read", "scalar", "trading::Price"),
                            _port("delta", "read", "scalar", "trading::Spread"),
                            _port("out", "write", "scalar", "trading::Price"),
                        ],
                    }
                ],
            },
            {
                "name": "QuoteMid",
                "cpp_type": "trading::QuoteMid",
                "has_state": False,
                "methods": [
                    {
                        "kind": "compute",
                        "name": "compute",
                        "ports": [
                            _port("bid", "read", "scalar", "trading::Price"),
                            _port("ask", "read", "scalar", "trading::Price"),
                            _port("mid", "write", "scalar", "trading::Price"),
                        ],
                    }
                ],
            },
        ],
    }


def _rich_magic_spec(*, helper_module: str | None = None) -> MagicSpec:
    quote_methods: tuple[OpMethod, ...] = ()
    if helper_module is not None:
        quote_methods = (
            unary_op(
                "mid",
                CallableTarget(helper_module, "quote_mid"),
                return_type="trading::Price",
                doc="Compute midpoint price via custom helper.",
            ),
        )
    return MagicSpec(
        literals={
            "F64": LiteralSpec(py_types=("float", "int"), node="Constant", cast="float"),
            "F32": LiteralSpec(py_types=("float", "int"), node="ConstF32", cast="float"),
        },
        types={
            "F64": (
                binary_op(
                    "__add__",
                    NodeTarget("Add", ("a", "b")),
                    reflected="__radd__",
                    commutative=True,
                    allow_literal=True,
                ),
                binary_op(
                    "__sub__",
                    NodeTarget("Sub", ("a", "b")),
                    reflected="__rsub__",
                    commutative=False,
                    allow_literal=True,
                ),
                unary_op("__neg__", NodeTarget("Neg", ("x",))),
                unary_op("log", NodeTarget("EventLogger", ("log",))),
                OpMethod(
                    name="clamp",
                    params=("lo", "hi"),
                    overloads=(
                        OpOverload(
                            arg_types=("F64", "F64"),
                            allow_literals=(True, True),
                            target=NodeTarget("ClampF64", ("value", "lo", "hi")),
                        ),
                    ),
                ),
            ),
            "FancyBool": (
                unary_op("as_trigger", NodeTarget("BoolToEvent", ("flag",))),
                OpMethod(
                    name="select",
                    params=("if_true", "if_false"),
                    overloads=(
                        OpOverload(
                            arg_types=("F64", "F64"),
                            allow_literals=(True, True),
                            target=NodeTarget("SelectF64", ("flag", "if_true", "if_false")),
                        ),
                        OpOverload(
                            arg_types=("F32", "F32"),
                            allow_literals=(False, False),
                            target=NodeTarget("SelectF32", ("flag", "if_true", "if_false")),
                        ),
                    ),
                ),
            ),
            "trading::Price": (
                binary_op(
                    "__sub__",
                    NodeTarget("PriceDiff", ("a", "b")),
                    rhs_type="trading::Price",
                    return_type="trading::Spread",
                ),
                binary_op(
                    "__add__",
                    NodeTarget("PriceShift", ("price", "delta")),
                    reflected="__radd__",
                    commutative=True,
                    rhs_type="trading::Spread",
                    return_type="trading::Price",
                ),
            ),
            **(
                {"trading::Quote": quote_methods}
                if quote_methods
                else {}
            ),
        },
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


def test_magic_spec_runtime_semantics_and_zero_mutation_on_reject(tmp_path: Path) -> None:
    registry = load_registry(_rich_registry_dict())
    code = generate_bundle(registry, magic=_rich_magic_spec())
    mod_path = tmp_path / "magic_bundle.py"
    mod_path.write_text(code, encoding="utf-8")
    m = _import_module_from_path("_tapeout_test_magic_bundle", mod_path)

    # Works even with explicit Graph (no `with Graph()` ambient context!)
    g = Graph()
    px = g.add_external("px", m.F64)
    f32 = g.add_external("f32", m.F32)
    flag = g.add_external("flag", m.FancyBool)
    quote = g.add_external("quote", m.Quote)

    # Commutative + literal lifting: `px + 1.0` and `1.0 + px` CSE-dedup to the EXACT same node!
    s1 = px + 1.0
    s2 = 1.0 + px
    s3 = px + 1
    assert s1.ref == s2.ref == s3.ref

    # Non-commutative reflected `-`: `px - 2.0` vs `2.0 - px` swap a/b cleanly
    d1 = px - 2.0
    d2 = 2.0 - px
    assert d1.ref != d2.ref
    d1_node = g.nodes[d1.ref.node_id]
    d2_node = g.nodes[d2.ref.node_id]
    assert isinstance(d1_node, NodeCall) and isinstance(d2_node, NodeCall)
    assert dict(d1_node.inputs)["a"] != dict(d2_node.inputs)["a"]
    assert dict(d1_node.inputs)["a"] == dict(d2_node.inputs)["b"]

    # Unary, event-requiring, event-returning, and multi-arg literal lifting
    neg = -px
    logged = px.log()
    trig = flag.as_trigger()
    assert trig.is_event and not trig.is_external
    clamped = neg.clamp(0.0, 10)
    assert isinstance(clamped, m.F64)
    assert isinstance(logged, m.F64)

    # Multi-overload `select`
    sel_f64 = flag.select(px, 0.5)
    sel_f32 = flag.select(f32, f32)
    assert isinstance(sel_f64, m.F64)
    assert isinstance(sel_f32, m.F32)

    # Open-set cross-type dimensional ops: Price - Price -> Spread, Price + Spread & Spread + Price
    spr = quote.ask - quote.bid
    assert isinstance(spr, m.Spread)
    shifted_r = quote.bid + spr
    shifted_l = spr + quote.bid
    assert isinstance(shifted_r, m.Price)
    assert shifted_r.ref == shifted_l.ref

    # Bool is strictly rejected on float/int literal lifting
    with pytest.raises(TypeError):
        _ = px + True
    with pytest.raises(TypeError):
        _ = True + px
    with pytest.raises(TypeError):
        _ = px - False

    # Binary dunders return NotImplemented so custom RHS __radd__ runs!
    class _CustomRhs:
        def __radd__(self, lhs: object) -> str:
            return f"delegated:{type(lhs).__name__}"

    assert (px + _CustomRhs()) == "delegated:F64"

    # Zero graph mutation when an overload check fails (must NOT leak Constant(1.0)!)
    before_count = g.node_count
    with pytest.raises(TypeError, match="select: unsupported operand types"):
        flag.select(999.0, f32)
    assert g.node_count == before_count


def test_magic_spec_cli_split_callable_target_passes_strict_mypy_and_ruff(
    tmp_path: Path,
) -> None:
    reg_file = tmp_path / "registry.json"
    reg_file.write_text(json.dumps(_rich_registry_dict()), encoding="utf-8")

    # User helper module for CallableTarget escape hatch
    helper_file = tmp_path / "user_ops.py"
    helper_file.write_text(
        """from __future__ import annotations

from typing import Any


def quote_mid(q: Any) -> Any:
    from magic_pkg.nodes import QuoteMid

    return QuoteMid(bid=q.bid, ask=q.ask)
""",
        encoding="utf-8",
    )

    spec_file = tmp_path / "magic_spec_user.py"
    spec_file.write_text(
        """from __future__ import annotations

from tapeout.codegen import (
    CallableTarget,
    LiteralSpec,
    MagicSpec,
    NodeTarget,
    OpMethod,
    OpOverload,
    binary_op,
    unary_op,
)

SPEC = MagicSpec(
    literals={
        "F64": LiteralSpec(py_types=("float", "int"), node="Constant", cast="float"),
        "F32": LiteralSpec(py_types=("float", "int"), node="ConstF32", cast="float"),
    },
    types={
        "F64": (
            binary_op(
                "__add__",
                NodeTarget("Add", ("a", "b")),
                reflected="__radd__",
                commutative=True,
                allow_literal=True,
            ),
            binary_op(
                "__sub__",
                NodeTarget("Sub", ("a", "b")),
                reflected="__rsub__",
                commutative=False,
                allow_literal=True,
            ),
            unary_op("__neg__", NodeTarget("Neg", ("x",))),
            unary_op("log", NodeTarget("EventLogger", ("log",))),
            OpMethod(
                name="clamp",
                params=("lo", "hi"),
                overloads=(
                    OpOverload(
                        arg_types=("F64", "F64"),
                        allow_literals=(True, True),
                        target=NodeTarget("ClampF64", ("value", "lo", "hi")),
                    ),
                ),
            ),
        ),
        "FancyBool": (
            unary_op("as_trigger", NodeTarget("BoolToEvent", ("flag",))),
            OpMethod(
                name="select",
                params=("if_true", "if_false"),
                overloads=(
                    OpOverload(
                        arg_types=("F64", "F64"),
                        allow_literals=(True, True),
                        target=NodeTarget("SelectF64", ("flag", "if_true", "if_false")),
                    ),
                    OpOverload(
                        arg_types=("F32", "F32"),
                        allow_literals=(False, False),
                        target=NodeTarget("SelectF32", ("flag", "if_true", "if_false")),
                    ),
                ),
            ),
        ),
        "trading::Price": (
            binary_op(
                "__sub__",
                NodeTarget("PriceDiff", ("a", "b")),
                rhs_type="trading::Price",
                return_type="trading::Spread",
            ),
            binary_op(
                "__add__",
                NodeTarget("PriceShift", ("price", "delta")),
                reflected="__radd__",
                commutative=True,
                rhs_type="trading::Spread",
                return_type="trading::Price",
            ),
        ),
        "trading::Quote": (
            unary_op(
                "mid",
                CallableTarget("user_ops", "quote_mid"),
                return_type="trading::Price",
            ),
        ),
    },
)
""",
        encoding="utf-8",
    )

    bundle_file = tmp_path / "magic_bundle.py"
    pkg_dir = tmp_path / "magic_pkg"
    abs_pkg_dir = tmp_path / "abs_magic_pkg"
    spec_ref = f"{spec_file}:SPEC"

    assert codegen_cli([str(reg_file), "--magic", spec_ref, "-o", str(bundle_file)]) == 0
    assert codegen_cli([str(reg_file), "--magic", spec_ref, "--split-dir", str(pkg_dir)]) == 0
    assert (
        codegen_cli(
            [
                str(reg_file),
                "--magic",
                spec_ref,
                "--split-dir",
                str(abs_pkg_dir),
                "--package",
                "abs_magic_pkg",
            ]
        )
        == 0
    )

    # Typed consumer verifying every overload, reflected op, event method, and escape hatch!
    consumer = tmp_path / "consumer.py"
    consumer.write_text(
        """from __future__ import annotations

from typing import assert_type

from magic_pkg import F32, F64, FancyBool, Price, Quote, Spread, Unit
from tapeout import Event, Graph, Value


def build() -> Graph:
    with Graph() as g:
        px = g.add_external("px", F64)
        f32 = g.add_external("f32", F32)
        flag = g.add_external("flag", FancyBool)
        q = g.add_external("q", Quote)

        s = (px + 1.0) + (2.0 - px)
        assert_type(s, F64[Value])
        assert_type(-s, F64[Value])
        assert_type(s.clamp(0.0, 1.0), F64[Value])
        assert_type(px.log(), F64[Value])

        ev = flag.as_trigger()
        assert_type(ev, Unit[Event])
        assert_type(flag.select(px, 0.0), F64[Value])
        assert_type(flag.select(f32, f32), F32[Value])

        spr = q.ask - q.bid
        assert_type(spr, Spread[Value])
        assert_type(q.bid + spr, Price[Value])
        assert_type(spr + q.bid, Price[Value])
        assert_type(q.mid(), Price[Value])
    return g
""",
        encoding="utf-8",
    )

    # Also execute consumer at runtime to verify zero circular imports in split mode!
    sys.path.insert(0, str(tmp_path))
    try:
        cons_mod = _import_module_from_path("_tapeout_test_magic_consumer", consumer)
        built_graph = cons_mod.build()
        assert built_graph.node_count > 0
    finally:
        sys.path.remove(str(tmp_path))
        for mod_name in list(sys.modules):
            if (
                mod_name == "magic_pkg"
                or mod_name.startswith("magic_pkg.")
                or mod_name == "user_ops"
            ):
                sys.modules.pop(mod_name, None)

    mypy_res = subprocess.run(
        [sys.executable, "-m", "mypy", "--strict", "--warn-unreachable", str(tmp_path)],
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
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ruff_res.returncode == 0, f"ruff failed:\n{ruff_res.stdout}\n{ruff_res.stderr}"


def test_magic_spec_validation_catches_misconfigurations() -> None:
    reg = load_registry(_rich_registry_dict())

    # Unknown type
    with pytest.raises(ValueError, match="unknown type"):
        resolve_magic_spec(
            reg,
            MagicSpec(types={"Missing": (unary_op("__neg__", NodeTarget("Neg", ("x",))),)}),
        )

    # Missing LiteralSpec when allow_literal=True
    with pytest.raises(ValueError, match="no LiteralSpec"):
        resolve_magic_spec(
            reg,
            MagicSpec(
                types={
                    "F64": (
                        binary_op("__add__", NodeTarget("Add", ("a", "b")), allow_literal=True),
                    )
                }
            ),
        )

    # Wrong port type on NodeTarget
    with pytest.raises(ValueError, match="expects 'F64', got 'F32'"):
        resolve_magic_spec(
            reg,
            MagicSpec(
                types={
                    "F64": (
                        binary_op("__add__", NodeTarget("Add", ("a", "b")), rhs_type="F32"),
                    )
                }
            ),
        )

    # Non-commutative reflected swap type mismatch on heterogeneous types
    with pytest.raises(ValueError, match="non-commutative reflected swap"):
        resolve_magic_spec(
            reg,
            MagicSpec(
                types={
                    "trading::Price": (
                        binary_op(
                            "__add__",
                            NodeTarget("PriceShift", ("price", "delta")),
                            reflected="__radd__",
                            commutative=False,
                            rhs_type="trading::Spread",
                        ),
                    )
                }
            ),
        )

    # Method colliding with struct field
    with pytest.raises(ValueError, match="collides with an existing field"):
        resolve_magic_spec(
            reg,
            MagicSpec(
                types={
                    "trading::Quote": (
                        unary_op(
                            "bid",
                            CallableTarget("user_ops", "quote_mid"),
                            return_type="trading::Price",
                        ),
                    )
                }
            ),
        )

    # Parameterized node rejected as NodeTarget
    with pytest.raises(ValueError, match="cannot bind parameterized node"):
        resolve_magic_spec(
            reg,
            MagicSpec(
                types={
                    "F64": (unary_op("bad", NodeTarget("Constant", ("init_data",))),)
                }
            ),
        )

    # CallableTarget requires explicit return_type
    with pytest.raises(ValueError, match="requires explicit return_type"):
        resolve_magic_spec(
            reg,
            MagicSpec(
                types={"F64": (unary_op("custom", CallableTarget("user_ops", "fn")),)}
            ),
        )
