"""End-to-end tests for thin function-dispatch MagicSpec codegen and Edge bool/eq guards."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from tapeout import Graph, NodeCall, order
from tapeout.codegen import (
    MagicSpec,
    OpMethod,
    OpOverload,
    binary_op,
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
            {"name": "int", "cpp_type": "int", "kind": "builtin"},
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
                "name": "ConstantF64",
                "cpp_type": "tapeout::ConstantF64",
                "cpp_header": "tapeout/constant.hpp",
                "has_state": False,
                "nttp_params": [
                    {"name": "value", "cpp_type": "double", "type": "f64"},
                ],
                "methods": [
                    {
                        "kind": "init",
                        "name": "init",
                        "is_static": True,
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
            },
            {
                "name": "ConstantF32",
                "cpp_type": "tapeout::ConstantF32",
                "cpp_header": "tapeout/constant.hpp",
                "has_state": False,
                "nttp_params": [
                    {"name": "value", "cpp_type": "float", "type": "f32"},
                ],
                "methods": [
                    {
                        "kind": "init",
                        "name": "init",
                        "is_static": True,
                        "ports": [
                            {
                                "name": "output",
                                "access": "write",
                                "kind": "scalar",
                                "type": "F32",
                                "immutable": True,
                            },
                        ],
                    }
                ],
            },
            {
                "name": "Constant",
                "cpp_type": "ops::Constant",
                "has_state": False,
                "params": {
                    "cpp_type": "ops::ConstantInit",
                    "type": "struct",
                    "fields": [{"name": "value", "type": "f64", "cpp_type": "double"}],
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
                "name": "Less",
                "cpp_type": "ops::Less",
                "has_state": False,
                "methods": [
                    {
                        "kind": "compute",
                        "name": "compute",
                        "ports": [
                            _port("a", "read", "scalar", "F64"),
                            _port("b", "read", "scalar", "F64"),
                            _port("output", "write", "scalar", "FancyBool"),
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
                "name": "BoolAnd",
                "cpp_type": "ops::BoolAnd",
                "has_state": False,
                "methods": [
                    {
                        "kind": "compute",
                        "name": "compute",
                        "ports": [
                            _port("a", "read", "scalar", "FancyBool"),
                            _port("b", "read", "scalar", "FancyBool"),
                            _port("output", "write", "scalar", "FancyBool"),
                        ],
                    }
                ],
            },
            {
                "name": "BoolNot",
                "cpp_type": "ops::BoolNot",
                "has_state": False,
                "methods": [
                    {
                        "kind": "compute",
                        "name": "compute",
                        "ports": [
                            _port("x", "read", "scalar", "FancyBool"),
                            _port("output", "write", "scalar", "FancyBool"),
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
                "name": "MatMul",
                "cpp_type": "tapeout_test::MatMul",
                "has_state": False,
                "nttp_params": [
                    {"name": dim, "cpp_type": "std::size_t", "type": "u64", "source": "inferred"}
                    for dim in ("M", "K", "N")
                ],
                "methods": [{
                    "kind": "compute",
                    "name": "compute",
                    "is_static": True,
                    "ports": [
                        {**_port("a", "read", "tensor", "F64"), "ndim": 2, "dims": ["M", "K"]},
                        {**_port("b", "read", "tensor", "F64"), "ndim": 2, "dims": ["K", "N"]},
                        {**_port("out", "write", "tensor", "F64"), "ndim": 2, "dims": ["M", "N"]},
                    ],
                }],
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


def _render_typed_ops(pkg_import: str) -> str:
    return f"""from __future__ import annotations

from {pkg_import} import (
    F32,
    F64,
    Add,
    BoolAnd,
    BoolNot,
    BoolToEvent,
    ClampF64,
    ConstantF64,
    EventLogger,
    FancyBool,
    Less,
    MatMul,
    Neg,
    Price,
    PriceDiff,
    PriceShift,
    Quote,
    QuoteMid,
    SelectF32,
    SelectF64,
    Spread,
    Sub,
    Unit,
)
from tapeout import Event, Graph, Tensor, Tensor2D, order


def add_tensors(a: Tensor[F64], b: Tensor[F64]) -> object:
    if a.ndim != 1:
        return NotImplemented
    a, b = order(a, b)
    return Add.map(a=a, b=b)


def neg_tensor(a: Tensor[F64]) -> object:
    return Neg.map(a)


def matmul_f64(a: Tensor2D[F64], b: Tensor2D[F64]) -> Tensor2D[F64]:
    return MatMul(a=a, b=b)


def _as_f64(val: F64 | float | int, graph: Graph) -> F64:
    if isinstance(val, F64):
        return val
    return ConstantF64(val, graph=graph)


def add_f64(lhs: F64, rhs: F64 | float | int) -> F64:
    a, b = order(lhs, _as_f64(rhs, lhs.graph))
    return Add(a=a, b=b)


def sub_f64(lhs: F64 | float | int, rhs: F64 | float | int) -> F64:
    g = lhs.graph if isinstance(lhs, F64) else (rhs.graph if isinstance(rhs, F64) else None)
    assert g is not None
    return Sub(a=_as_f64(lhs, g), b=_as_f64(rhs, g))


def neg_f64(x: F64) -> F64:
    return Neg(x)


def less_f64(lhs: F64, rhs: F64) -> FancyBool:
    return Less(a=lhs, b=rhs)


def greater_f64(lhs: F64, rhs: F64) -> FancyBool:
    return Less(a=rhs, b=lhs)


def log_f64(x: F64[Event]) -> F64:
    return EventLogger(x)


def clamp_f64(x: F64, lo: F64 | float | int, hi: F64 | float | int) -> F64:
    return ClampF64(value=x, lo=_as_f64(lo, x.graph), hi=_as_f64(hi, x.graph))


def bool_and(lhs: FancyBool, rhs: FancyBool) -> FancyBool:
    a, b = order(lhs, rhs)
    return BoolAnd(a=a, b=b)


def bool_not(x: FancyBool) -> FancyBool:
    return BoolNot(x)


def bool_as_trigger(flag: FancyBool) -> Unit[Event]:
    return BoolToEvent(flag)


def select_f64(flag: FancyBool, if_true: F64 | float | int, if_false: F64 | float | int) -> F64:
    return SelectF64(
        flag=flag,
        if_true=_as_f64(if_true, flag.graph),
        if_false=_as_f64(if_false, flag.graph),
    )


def select_f32(flag: FancyBool, if_true: F32, if_false: F32) -> F32:
    return SelectF32(flag=flag, if_true=if_true, if_false=if_false)


def price_diff(lhs: Price, rhs: Price) -> Spread:
    return PriceDiff(a=lhs, b=rhs)


def price_shift(price: Price, delta: Spread) -> Price:
    return PriceShift(price=price, delta=delta)


def quote_mid(q: Quote) -> Price:
    return QuoteMid(bid=q.bid, ask=q.ask)
"""


def _write_spec_files(tmp_path: Path, prefix: str, ops_mod: str) -> list[str]:
    basics_spec = tmp_path / f"{prefix}_basics_magic.py"
    basics_spec.write_text(
        f"""from __future__ import annotations

from tapeout.codegen import MagicSpec, OpMethod, OpOverload, binary_op, unary_op

SPEC = MagicSpec(
    tensors={{"F64": {{
        "__matmul__": "{ops_mod}:matmul_f64",
        "__add__": "{ops_mod}:add_tensors",
        "__neg__": "{ops_mod}:neg_tensor",
    }}}},
    types={{
        "F64": (
            binary_op(
                "__add__",
                "{ops_mod}:add_f64",
                rhs=("F64", "float", "int"),
                reflected="__radd__",
                commutative=True,
            ),
            binary_op(
                "__sub__",
                "{ops_mod}:sub_f64",
                rhs=("F64", "float", "int"),
                reflected="__rsub__",
            ),
            unary_op("__neg__", "{ops_mod}:neg_f64"),
            binary_op("__lt__", "{ops_mod}:less_f64", rhs="F64", returns="FancyBool"),
            binary_op("__gt__", "{ops_mod}:greater_f64", rhs="F64", returns="FancyBool"),
            unary_op("log", "{ops_mod}:log_f64", self_event=True),
            OpMethod(
                name="clamp",
                params=("lo", "hi"),
                overloads=(
                    OpOverload(
                        args=(("F64", "float", "int"), ("F64", "float", "int")),
                        returns="F64",
                        target="{ops_mod}:clamp_f64",
                    ),
                ),
            ),
        ),
        "FancyBool": (
            binary_op("__and__", "{ops_mod}:bool_and", reflected="__rand__", commutative=True),
            unary_op("__invert__", "{ops_mod}:bool_not"),
            unary_op("as_trigger", "{ops_mod}:bool_as_trigger", returns="Unit", returns_event=True),
            OpMethod(
                name="select",
                params=("if_true", "if_false"),
                overloads=(
                    OpOverload(
                        args=(("F64", "float", "int"), ("F64", "float", "int")),
                        returns="F64",
                        target="{ops_mod}:select_f64",
                    ),
                    OpOverload(
                        args=("F32", "F32"),
                        returns="F32",
                        target="{ops_mod}:select_f32",
                    ),
                ),
            ),
        ),
    }}
)
""",
        encoding="utf-8",
    )

    trading_spec = tmp_path / f"{prefix}_trading_magic.py"
    trading_spec.write_text(
        f"""from __future__ import annotations

from tapeout.codegen import MagicSpec, binary_op, unary_op

SPEC = MagicSpec(
    types={{
        "trading::Price": (
            binary_op(
                "__sub__",
                "{ops_mod}:price_diff",
                rhs="trading::Price",
                returns="trading::Spread",
            ),
            binary_op(
                "__add__",
                "{ops_mod}:price_shift",
                rhs="trading::Spread",
                reflected="__radd__",
                commutative=True,
            ),
        ),
        "trading::Quote": (
            unary_op("mid", "{ops_mod}:quote_mid", returns="trading::Price"),
        ),
    }}
)
""",
        encoding="utf-8",
    )
    return ["--magic", f"{basics_spec}:SPEC", "--magic", f"{trading_spec}:SPEC"]


def test_magic_spec_end_to_end_merge_guards_mypy_and_ruff(tmp_path: Path) -> None:
    reg_file = tmp_path / "registry.json"
    reg_file.write_text(json.dumps(_rich_registry_dict()), encoding="utf-8")

    # 1. Split package using relative `.ops` handwritten implementations (zero Any!)
    pkg_dir = tmp_path / "magic_pkg"
    pkg_magic = _write_spec_files(tmp_path, "pkg", ".ops")
    assert codegen_cli([str(reg_file), *pkg_magic, "--split-dir", str(pkg_dir)]) == 0
    (pkg_dir / "ops.py").write_text(_render_typed_ops("magic_pkg"), encoding="utf-8")

    # 2. Single-module bundle with its own typed handwritten ops module
    bundle_file = tmp_path / "magic_bundle.py"
    bundle_magic = _write_spec_files(tmp_path, "bundle", "bundle_ops")
    assert codegen_cli([str(reg_file), *bundle_magic, "-o", str(bundle_file)]) == 0
    (tmp_path / "bundle_ops.py").write_text(_render_typed_ops("magic_bundle"), encoding="utf-8")

    # 3. Absolute-import split package (--package)
    abs_pkg_dir = tmp_path / "abs_magic_pkg"
    abs_magic = _write_spec_files(tmp_path, "abs", "abs_magic_pkg.ops")
    assert (
        codegen_cli(
            [
                str(reg_file),
                *abs_magic,
                "--split-dir",
                str(abs_pkg_dir),
                "--package",
                "abs_magic_pkg",
            ]
        )
        == 0
    )
    (abs_pkg_dir / "ops.py").write_text(_render_typed_ops("abs_magic_pkg"), encoding="utf-8")

    # Typed consumer verifying static types + runtime execution in split mode
    consumer = tmp_path / "consumer.py"
    consumer.write_text(
        """from __future__ import annotations

from typing import Any, assert_type

from magic_pkg import F32, F64, FancyBool, Price, Quote, Spread, Unit
from tapeout import Event, Graph, Tensor, Value


def tensor_types() -> None:
    with Graph():
        vector = F64.external_tensor("v", (2,))
        matrix = F64.external_tensor("m", (2, 2))
        prices = Price.external_tensor("prices", (2,))
        scalar = F64.external("offset")
        f32s = F32.external_tensor("f32s", (2,))
        assert_type(matrix @ matrix, Tensor[F64, tuple[int, int]])
        assert_type(matrix @ vector, Tensor[F64, tuple[int]])
        assert_type(vector @ matrix, Tensor[F64, tuple[int]])
        assert_type(vector @ vector, F64[Value])
        vector @ f32s  # type: ignore[operator]
        prices @ prices  # type: ignore[misc, operator]
        assert_type(vector + vector, Tensor[F64, tuple[int]])
        assert_type(vector.clamp(0.0, 1.0), Tensor[Any, tuple[int]])
        list(vector)  # type: ignore[call-overload]
        vector[0] = scalar  # type: ignore[misc]
        del vector[0]  # type: ignore[misc]
        scalar in vector  # type: ignore[misc]
        round(vector)  # type: ignore[call-overload]
        assert_type(-matrix, Tensor[F64, tuple[int, int]])
        assert_type(prices - prices, Tensor[Spread, tuple[int]])
        assert_type(scalar + vector, Tensor[F64, tuple[int]])
        assert_type(2.0 - matrix, Tensor[F64, tuple[int, int]])
        assert_type(vector < vector, Tensor[FancyBool, tuple[int]])
        assert_type(vector < scalar, Tensor[FancyBool, tuple[int]])
        assert_type(scalar < vector, Tensor[FancyBool, tuple[int]])
        vector < matrix  # type: ignore[operator]
        vector + prices  # type: ignore[operator]
        vector + matrix  # type: ignore[operator]
        -prices  # type: ignore[misc]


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

        both = flag & (~flag)
        assert_type(both, FancyBool[Value])
        ev = both.as_trigger()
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

    sys.path.insert(0, str(tmp_path))
    try:
        cons_mod = _import_module_from_path("_tapeout_test_magic_consumer", consumer)
        built = cons_mod.build()
        assert built.node_count > 0

        import magic_pkg  # type: ignore[import-not-found]

        g = Graph()
        px = g.add_external("px", magic_pkg.F64)
        f32 = g.add_external("f32", magic_pkg.F32)
        flag = g.add_external("flag", magic_pkg.FancyBool)
        q = g.add_external("q", magic_pkg.Quote)

        # Commutative + dedups `px + 1.0` and `1.0 + px`
        assert (px + 1.0).ref == (1.0 + px).ref
        assert (px + 1).ref == (px + 1.0).ref

        other = g.add_external("other", magic_pkg.F64)
        assert (px + other).ref == (other + px).ref
        one = magic_pkg.ConstantF64(1, graph=g)
        early, late = -px, -other
        assert (late + 1).ref == (one + late).ref
        total = late + early
        assert total.ref == (early + late).ref
        add = g.nodes[total.ref.node_id]
        assert isinstance(add, NodeCall)
        assert dict(add.inputs) == {"a": early.ref, "b": late.ref}
        assert (late + px).ref == (px + late).ref
        assert (late - early).ref != (early - late).ref

        # Equal payloads stay in caller order, regardless of the trigger.
        x, y = early.trigger_like(other), early.trigger_like(px)
        assert order(y, x)[0] is y
        assert order(x, y)[0] is x
        assert order(x, early)[0] is x
        assert (x + late).ref == (late + y).ref == total.ref

        # Non-commutative reflected `-` swaps operands `(lhs, self)`
        d1 = px - 2.0
        d2 = 2.0 - px
        n1, n2 = g.nodes[d1.ref.node_id], g.nodes[d2.ref.node_id]
        assert isinstance(n1, NodeCall) and isinstance(n2, NodeCall)
        assert dict(n1.inputs)["a"] == dict(n2.inputs)["b"]

        # Bitwise bool operators work; Python `bool`/`and`/`or`/`not`/`==`/`!=` all raise loudly!
        inverted = ~flag
        assert (flag & inverted).ref == (inverted & flag).ref
        assert isinstance(flag & inverted, magic_pkg.FancyBool)
        with pytest.raises(TypeError, match="truth value"):
            bool(px)
        with pytest.raises(TypeError, match="truth value"):
            _ = px or f32
        with pytest.raises(TypeError, match="truth value"):
            _ = px and f32
        with pytest.raises(TypeError, match="truth value"):
            _ = not flag
        with pytest.raises(TypeError, match="disallowed"):
            _ = px == px
        with pytest.raises(TypeError, match="disallowed"):
            _ = px != 0.0

        # Unmatched binary dunder returns NotImplemented so custom RHS __radd__ runs
        class _CustomRhs:
            def __radd__(self, lhs: object) -> str:
                return f"delegated:{type(lhs).__name__}"

        assert (px + _CustomRhs()) == "delegated:F64"

        # Mismatched multi-overload select raises TypeError without mutating graph
        before = g.node_count
        with pytest.raises(TypeError, match="select: unsupported operand types"):
            flag.select(999.0, f32)
        assert g.node_count == before

        # Cross-type + escape hatch
        spr = q.ask - q.bid
        assert (q.bid + spr).ref == (spr + q.bid).ref
        assert isinstance(q.mid(), magic_pkg.Price)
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


@pytest.mark.parametrize("method", [
    unary_op("__neg__", "ops:neg", self_event=True),
    unary_op("__neg__", "ops:neg", returns_event=True),
    binary_op("__add__", "ops:add", self_event=True),
    OpMethod("__add__", params=("rhs",), overloads=(
        OpOverload("ops:add_literal", args=("float",)),
        OpOverload("ops:add_event", returns_event=True),
        OpOverload("ops:add"),
    )),
])
def test_tensor_override_needs_plain_scalar_overload(method: OpMethod) -> None:
    spec = MagicSpec(types={"F64": (method,)}, tensors={"F64": {method.name: "ops:tensor"}})
    with pytest.raises(ValueError, match=rf"F64.{method.name}.*plain scalar"):
        resolve_magic_spec(load_registry(_rich_registry_dict()), spec)


def test_magic_spec_validation_forbids_eq_ne_bool_and_collisions() -> None:
    reg = load_registry(_rich_registry_dict())

    # __eq__, __ne__, __bool__ are outright forbidden
    for bad in ("__eq__", "__ne__", "__bool__"):
        with pytest.raises(ValueError, match="forbidden"):
            OpMethod(
                name=bad,
                params=("rhs",) if bad != "__bool__" else (),
                overloads=(OpOverload(target="user_ops:fn"),),
            )

    # Invalid target syntax rejected
    with pytest.raises(ValueError, match="module.path:function_name"):
        OpOverload(target="no_colon_here")

    # Unknown type rejected
    with pytest.raises(ValueError, match="unknown type"):
        resolve_magic_spec(
            reg,
            MagicSpec(types={"Missing": (unary_op("__neg__", "user_ops:neg"),)}),
        )

    # Unknown arg type rejected
    with pytest.raises(ValueError, match="unknown arg type"):
        resolve_magic_spec(
            reg,
            MagicSpec(types={"F64": (binary_op("__add__", "user_ops:add", rhs="Bogus"),)}),
        )

    # Method colliding with struct field rejected
    with pytest.raises(ValueError, match="collides with an existing field"):
        resolve_magic_spec(
            reg,
            MagicSpec(
                types={
                    "trading::Quote": (
                        unary_op("bid", "user_ops:mid", returns="trading::Price"),
                    )
                }
            ),
        )

    # MagicSpec.merge rejects duplicate method collisions
    s1 = MagicSpec(types={"F64": (unary_op("__neg__", "user_ops:neg"),)})
    s2 = MagicSpec(types={"F64": (unary_op("__neg__", "user_ops:neg2"),)})
    with pytest.raises(ValueError, match="MagicSpec.merge collision"):
        MagicSpec.merge(s1, s2)

    matmul = {"__matmul__": "user_ops:matmul"}
    with pytest.raises(ValueError, match="MagicSpec.tensors references unknown type 'Missing'"):
        resolve_magic_spec(reg, MagicSpec(tensors={"Missing": matmul}))
    with pytest.raises(ValueError, match="'__radd__' is not a unary or binary operator"):
        resolve_magic_spec(reg, MagicSpec(tensors={"F64": {"__radd__": "user_ops:add"}}))
    with pytest.raises(ValueError, match="needs F64.__add__ in MagicSpec.types"):
        resolve_magic_spec(reg, MagicSpec(tensors={"F64": {"__add__": "user_ops:add"}}))
    with pytest.raises(ValueError, match="F64.__sub__.*accepting F64 on the right"):
        resolve_magic_spec(reg, MagicSpec(
            types={"F64": (binary_op("__sub__", "user_ops:sub", rhs="float"),)},
            tensors={"F64": {"__sub__": "user_ops:sub_vectors"}},
        ))
    spec = MagicSpec(tensors={"F64": matmul})
    with pytest.raises(ValueError, match="tensor F64.__matmul__ defined twice"):
        MagicSpec.merge(spec, spec)
