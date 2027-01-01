"""Tensor operator handlers and scalar operator mapping."""

import copy
import operator
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

from tapeout import ExternalRef, Graph, NodeCall, OutputRef, Tensor, active_graph, map_expr, order
from tapeout.codegen import MagicSpec, OpMethod, OpOverload, binary_op, unary_op
from tapeout.codegen.magic_spec import BINARY_DUNDERS, REFLECTED_DUNDERS, UNARY_DUNDERS
from tapeout.registry import RegistrySpec, load_registry_schema
from tests.compile.test_compile_board import _registry_with_constant_f64
from tests.emit import dump_registry
from tests.emit._generated import generate_and_load
from tests.emit.server import run_board
from tests.test_magic_spec import _port, _render_typed_ops, _rich_registry_dict
from tests.test_structural_codegen_and_prep import _family_registry_payload


def _bindings(
    tmp_path: Path, registry: RegistrySpec | dict[str, Any], magic: MagicSpec,
    monkeypatch: pytest.MonkeyPatch,
) -> ModuleType:
    module = generate_and_load(tmp_path, registry, name="element_ops", magic=magic)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return module


_ADD = binary_op(
    "__add__", "element_ops:add_f64", rhs=("F64", "float"), reflected="__radd__", commutative=True
)
_NEG = unary_op("__neg__", "element_ops:neg_f64")


@pytest.fixture
def m(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    registry = _rich_registry_dict()
    ports = [
        _port("a", "read", "scalar", "F64"),
        _port("b", "read", "scalar", "F64"),
        _port("out", "write", "scalar", "F64"),
    ]
    registry["nodes"].append({
        "name": "Mul", "cpp_type": "Mul", "has_state": False,
        "methods": [{"kind": "compute", "name": "compute", "ports": ports}],
    })
    flagged = [
        _port("x", "read", "scalar", "F64"),
        _port("out", "write", "scalar", "F64"),
        _port("fired", "write", "event", "Unit"),
    ]
    registry["nodes"].append({
        "name": "Flagged", "cpp_type": "Flagged", "has_state": False,
        "methods": [{"kind": "compute", "name": "compute", "ports": flagged}],
    })
    magic = MagicSpec(types={
        "F64": (
            _ADD, _NEG, unary_op("__pos__", "element_ops:identity"),
            unary_op("log", "element_ops:log_f64", self_event=True),
            OpMethod(
                name="clamp", params=("lo", "hi"),
                overloads=(OpOverload(
                    target="element_ops:clamp_f64", args=(("F64", "float"), ("F64", "float")),
                ),),
            ),
            binary_op("__sub__", "element_ops:sub_f64", rhs=("F64", "float"), reflected="__rsub__"),
            binary_op("__mul__", "element_ops:mul", rhs="float", reflected="__rmul__",
                      commutative=True),
            binary_op("__lt__", "element_ops:less", returns="FancyBool"),
        ),
        "FancyBool": (binary_op("__and__", "element_ops:bool_and"),),
        "trading::Price": (
            binary_op("__sub__", "element_ops:above_bid", rhs="trading::Quote",
                      returns="trading::Spread"),
        ),
        "trading::Quote": (unary_op("__neg__", "element_ops:quote_mid", returns="trading::Price"),),
    })
    mod = _bindings(tmp_path, registry, magic, monkeypatch)
    exec(_render_typed_ops(mod.__name__), vars(mod))
    vars(mod)["identity"] = lambda x: x
    vars(mod)["above_bid"] = lambda price, quote: mod.PriceDiff(a=price, b=quote.bid)
    vars(mod)["less"] = lambda a, b: mod.Less(a=a, b=b)
    vars(mod)["mul"] = lambda x, y: mod.Mul(a=x, b=mod.ConstantF64(y))
    return mod


@pytest.mark.parametrize("shape", [(3,), (2, 3)])
def test_tensor_operators_match_map(m: ModuleType, shape: tuple[int, ...]) -> None:
    with Graph():
        t = m.F64.external_tensor("a", shape)
        s = m.F64.external("b")
        flag = m.FancyBool.external_tensor("flag", shape)
        assert (t + t).ref == m.Add.map(a=t, b=t).ref
        assert (t + s).ref == (s + t).ref == m.Add.map(a=t, b=s).ref
        assert (t + 1.0).ref == (1.0 + t).ref == m.Add.map(a=t, b=m.ConstantF64(1)).ref
        assert (2.0 - t).ref == m.Sub.map(a=m.ConstantF64(2), b=t).ref
        assert (t - s).ref == m.Sub.map(a=t, b=s).ref
        assert (-t).ref == m.Neg.map(t).ref
        assert (+t).spec == t.spec and not (+t).is_event
        assert (s < t).ref == m.Less.map(a=s, b=t).ref
        quiet = (t < s) & flag
        assert quiet.element_type is m.FancyBool and quiet.shape == shape
        assert quiet.ref == m.BoolAnd.map(a=flag, b=m.Less.map(a=t, b=s)).ref


def test_map_expr_uses_scalar_operators(m: ModuleType) -> None:
    with Graph() as g:
        x = +m.F64.external_tensor("x", (3,))
        y = m.F64.external_tensor("y", (3,))
        m.F64._to_tensor_add = lambda a, b: a
        assert (x + y).ref == x.ref
        result = map_expr(operator.add, x, y)
        assert isinstance(result.ref, OutputRef)
        call = g.nodes[result.ref.node_id]
        assert isinstance(call, NodeCall) and call.definition == "Add"


def test_map_expr_shares_whole_expressions_only(m: ModuleType) -> None:
    def spread(a: Any, b: Any) -> Any:
        return -(a - b)

    with Graph():
        x = m.F64.external_tensor("x", (3,))
        y = m.F64.external_tensor("y", (3,))
        a = map_expr(spread, x, y)
        assert map_expr(spread, x, y).ref == a.ref
        assert map_expr(spread, y, x).ref != a.ref
        assert (-(x - y)).ref != a.ref


@pytest.mark.parametrize("has_output", [True, False])
def test_map_expr_keeps_unused_checks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, has_output: bool,
) -> None:
    registry = _rich_registry_dict()
    ports = [_port("x", "read", "scalar", "F64")]
    if has_output:
        ports.append(_port("out", "write", "scalar", "F64"))
    registry["nodes"].append({
        "name": "Check", "cpp_type": "Check", "has_state": False, "always_live": True,
        "methods": [{"kind": "compute", "name": "compute", "ports": ports}],
    })
    m = _bindings(tmp_path, registry, MagicSpec(types={}), monkeypatch)

    def checked(a: Any) -> Any:
        m.Check(x=m.Neg(a))
        return m.Add(a=a, b=a)

    with Graph() as g:
        x = m.F64.external_tensor("x", (3,))
        if not has_output:
            with pytest.raises(TypeError, match="Check.*at least one output"):
                map_expr(checked, x)
            return
        g.add_output("result", map_expr(checked, x))
        calls = [n for n in g.nodes.values() if isinstance(n, NodeCall)]
        assert [n.definition for n in calls] == ["Neg", "Check", "Add"]
        assert calls[0].map_expr is not None
        assert all(n.map_expr == calls[0].map_expr for n in calls)


def test_map_expr_diagnoses_captured_edges_and_smaller_results(m: ModuleType) -> None:
    with Graph():
        x = m.F64.external_tensor("x", (3, 1))
        y = m.F64.external_tensor("y", (3, 4))
        offset = m.F64.external("offset")
        with pytest.raises(TypeError, match="map_expr.*pass graph values as arguments"):
            map_expr(lambda a: a + offset, x)
        with pytest.raises(TypeError, match="map_expr.*pass graph values as arguments"):
            map_expr(lambda a: y + a, x)
        with pytest.raises(TypeError, match=r"result 2 has shape \(3, 1\), expected \(3, 4\)"):
            map_expr(lambda a, b: (a + b, a + a), x, y)


def test_named_method_runs_on_each_element(m: ModuleType) -> None:
    with Graph() as g:
        t = m.F64.external_tensor("t", (3, 4))
        s = m.F64.external("s")
        lo = m.F64.external_tensor("lo", (3, 4))
        v = m.F64.external_tensor("v", (3,))
        one = m.ConstantF64(1.0)
        expected = m.ClampF64.map(value=t, lo=s, hi=one)
        assert t.clamp(s, 1.0).ref == copy.copy(t).clamp(hi=1.0, lo=s).ref == expected.ref
        for lower in (lo, v[:, None]):
            assert t.clamp(lower, 1.0).ref == m.ClampF64.map(value=t, lo=lower, hi=one).ref
        before = _state(g)
        with pytest.raises(AttributeError, match=r"Tensor\[F64\] has no attribute 'nope'"):
            t.nope()
        with pytest.raises(TypeError, match="method clamp: .*missing .*'hi'"):
            t.clamp(lo=s)
        with pytest.raises(
            TypeError, match=r"method clamp: unsupported argument types \('list',\)",
        ):
            t.clamp([], 1.0)
        with pytest.raises(TypeError, match="method log cannot run on a tensor: .*event"):
            t.log()
        assert _state(g) == before


def test_broadcast_matches_map_and_rejects_rank(m: ModuleType) -> None:
    with Graph() as g:
        t = m.F64.external_tensor("a", (3, 4))
        c = m.F64.external_tensor("c", (3,))
        w = m.F64.external_tensor("w", (4,))
        column, row = c[:, None], w[None, :]
        assert (t + column).ref == m.Add.map(a=t, b=column).ref
        assert (column + row).shape == m.Add.map(a=column, b=row).shape == (3, 4)
        vars(m)["sub_f64"] = lambda a, b: m.Add(a=a, b=m.Neg(b))
        assert (t - column).ref == m.Add.map(a=t, b=m.Neg.map(column)).ref
        before = _state(g)
        with pytest.raises(ValueError, match=r"different ranks; use v\[None, :\].*v\[:, None\]"):
            _ = t + w
        vars(m)["sub_f64"] = lambda a, b: m.Neg(a)
        with pytest.raises(TypeError, match=r"shape \(1, 4\).*\(3, 4\).*doesn't use every operand"):
            _ = row - t
        assert _state(g) == before


def test_broadcast_on_server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "nodes.hpp").symlink_to(Path(__file__).resolve().parents[1] / "bench/nodes.hpp")
    registry = load_registry_schema(dump_registry(tmp_path, """\
#include "nodes.hpp"
#include <nodes/basic.hpp>
#include <tapeout/registry.hpp>
#include <iostream>
tapeout::Register<bench::Multiply> multiply{};
tapeout::Register<tapeout_test::Add> add{};
tapeout::Register<tapeout_test::Interleaved> interleaved{};
tapeout::Register<tapeout_test::Counter> counter{};
int main() { return tapeout::dump_registry(std::cout, std::cerr); }
"""))
    m = _bindings(tmp_path, registry, MagicSpec(types={"F64": (
        binary_op("__sub__", "element_ops:subtract"),
        binary_op("__mul__", "element_ops:multiply"),
    )}), monkeypatch)
    vars(m)["subtract"] = lambda a, b: m.Add(a=a, b=m.Interleaved(b).negated)
    vars(m)["multiply"] = lambda a, b: m.Multiply(a=a, b=b)
    with Graph() as g:
        matrix = m.F64.external_tensor("matrix", (3, 4))
        v = m.F64.external_tensor("v", (3,))
        w = m.F64.external_tensor("w", (4,))
        ticks = m.Unit.external_tensor("ticks", (3, 4))
        g.add_output("centered", matrix - v[:, None])
        g.add_output("scaled", matrix * w[None, :])
        g.add_output("relative", matrix - matrix[1, :][None, :])
        g.add_output("sampled", m.Counter.map(
            trigger=ticks, new_value=w[None, :].trigger_like(w), initial=0,
        ))
    with run_board(tmp_path, g, registry) as board:
        board.set(matrix=list(range(1, 13)), v=[1, 3, 5], w=[2, 3, 4, 5])
        board.call()
        assert board.get("centered") == [0, -1, -2, 3, 2, 1, 6, 5, 4, 9, 8, 7]
        assert board.get("scaled") == [2, 4, 6, 12, 15, 18, 28, 32, 36, 50, 55, 60]
        assert board.get("relative") == [-1, 0, 1] * 4
        assert board.get("sampled") == [2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5]


def test_shared_calls_and_literal(m: ModuleType) -> None:
    with Graph() as g:
        t = m.F64.external_tensor("z", (1000,))
        u = m.F64.external_tensor("a", (1000,))
        assert (t + u).ref == (u + t).ref == m.Add.map(a=u, b=t).ref
        assert g.node_count == 1
        assert (t + 1.0).ref == (1.0 + t).ref
        calls = [n for n in g.nodes.values() if isinstance(n, NodeCall)]
        assert [(n.definition, n.map_shape) for n in calls] == [
            ("Add", (1000,)), ("ConstantF64", None), ("Add", (1000,)),
        ]


def test_order_materializes_lazy_tensors_left_to_right(m: ModuleType) -> None:
    with Graph():
        a, b = m.F64.external("a"), m.F64.external("b")
        x, y = Tensor.from_1d([a, b]), Tensor.from_1d([b, a])
        assert order(x, y)[0] is x
        assert order(y, x)[0] is x
        column = m.F64.external_tensor("matrix", (2, 2))[:, 1]
        assert order(column, y)[0] is y
        split = column.split()
        assert order(split, column)[0] is split


def test_operand_identity_and_order_match_scalars(m: ModuleType) -> None:
    with Graph():
        a, b = m.F64.external("a"), m.F64.external("b")

        later = m.Neg.map(m.F64.external_tensor("t", (2,)))
        bag = Tensor.from_1d([a, b])
        assert (later + bag).ref == (bag + later).ref
        swapped = Tensor.from_1d([b, a])
        assert (Tensor.from_1d([b, b]) + swapped).ref == (swapped + Tensor.from_1d([b, b])).ref

        vars(m)["add_f64"] = lambda x, y: m.Neg(x) if x.ref == y.ref else m.Sub(a=x, b=y)
        assert (a + a).ref == m.Neg(a).ref
        assert (later + later.split()).ref == m.Neg.map(later).ref
        fresh = [Tensor.from_1d([a, a]) for _ in range(2)]
        assert (fresh[0] + fresh[1]).ref == m.Neg.map(fresh[0]).ref
        assert (later + a).ref == m.Sub.map(a=later, b=a).ref


def test_replay_only_live_nodes_and_tags(m: ModuleType) -> None:
    calls = []

    def twice(x: Any) -> Any:
        calls.append(x)
        m.PriceDiff(a=m.Price.external("unused"), b=m.Quote.external("dead").bid)
        with x.graph.namespace("shift"):
            shifted = (x + 1.0).tag("inside")
        return m.Neg(shifted).tag("result")

    vars(m)["neg_f64"] = twice
    with Graph() as graph, graph.namespace("prices"):
        t = m.F64.external_tensor("t", (3,))
        result = -t
        assert len(calls) == 1
        assert active_graph() is graph
        assert set(graph.contracts.nodes) == {"ConstantF64", "Add", "Neg"}
        assert set(graph.contracts.types) == {"F64"}
        assert graph.node_count == 3
        assert all(graph.node_state(i).tag_set.all_tags() >= {"prices"} for i in graph.nodes)
        assert graph.node_state(1).tag_set.all_tags() == {"prices", "prices/shift", "inside"}
        assert result.get_tags() == {"prices", "result"}
        assert result.ref == m.Neg.map(m.Add.map(a=t, b=m.ConstantF64(1))).ref


def test_nested_field_reads_record_the_same_types_as_scalars(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    registry = _rich_registry_dict()
    registry["types"].append({
        "name": "Outer", "cpp_type": "Outer", "kind": "struct",
        "fields": [{"name": "quote", "type": "trading::Quote"}],
    })
    above_bid = binary_op(
        "__sub__", "element_ops:above_bid", rhs="Outer", returns="trading::Spread"
    )
    magic = MagicSpec(types={"trading::Price": (above_bid,)})
    m = _bindings(tmp_path, registry, magic, monkeypatch)
    vars(m)["above_bid"] = lambda price, outer: m.PriceDiff(a=price, b=outer.quote.bid)
    recorded = []
    for mapped in (False, True):
        g = Graph()
        g.declare_scalar_external("o", "Outer")
        outer = m.Outer(ExternalRef("o"), g)
        price = (
            m.Price.external_tensor("p", (2,), graph=g) if mapped
            else m.Price.external("p", graph=g)
        )
        _ = price - outer
        recorded.append(set(g.contracts.types))
    assert recorded[0] == recorded[1] == {"trading::Price", "trading::Quote", "trading::Spread"}


def test_tensor_handler_replaces_same_shape_operator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    registry = _rich_registry_dict()
    registry["nodes"].append({
        "name": "AddVectors", "cpp_type": "AddVectors", "has_state": False,
        "nttp_params": [
            {"name": "n", "cpp_type": "std::size_t", "type": "u64", "source": "inferred"}
        ],
        "methods": [{"kind": "compute", "name": "compute", "ports": [
            {**_port("a", "read", "tensor", "F64"), "ndim": 1, "dims": ["n"]},
            {**_port("b", "read", "tensor", "F64"), "ndim": 1, "dims": ["n"]},
            {**_port("out", "write", "tensor", "F64"), "ndim": 1, "dims": ["n"]},
        ]}],
    })
    spec = MagicSpec(
        types={"F64": (_ADD, binary_op("__sub__", "element_ops:sub_f64", rhs="float"))},
        tensors={"F64": {"__add__": "element_ops:add_vectors"}},
    )
    m = _bindings(tmp_path, registry, spec, monkeypatch)
    exec(_render_typed_ops(m.__name__), vars(m))

    def add_vectors(a: Any, b: Any) -> object:
        assert a.ndim == 1
        if a.shape[0] < 4:
            return NotImplemented
        return m.AddVectors(a=a, b=b)

    vars(m)["add_vectors"] = add_vectors
    foreign = m.F64.external_tensor("other", (3,), graph=Graph())
    with Graph():
        big = m.F64.external_tensor("big", (4,))
        big2 = m.F64.external_tensor("big2", (4,))
        small = m.F64.external_tensor("small", (3,))
        small2 = m.F64.external_tensor("small2", (3,))
        one = m.F64.external_tensor("one", (1,))
        assert (big + big2).ref == m.AddVectors(a=big, b=big2).ref
        assert (big + one).ref == m.Add.map(a=big, b=one).ref
        assert (small + small2).ref == m.Add.map(a=small, b=small2).ref
        assert (small + small).ref == m.Add.map(a=small, b=small).ref
        assert (big + 1.0).ref == m.Add.map(a=big, b=m.ConstantF64(1)).ref

        matrix = m.F64.external_tensor("matrix", (2, 4))
        row = matrix[1, :]
        assert (row + big).ref == (big + row).ref == m.Add.map(a=big, b=row).ref
        segment = matrix.reshape(8)[1:5]
        assert (big + segment).ref == m.AddVectors(a=big, b=segment).ref
        other = m.F64.external_tensor("other", (4, 2))
        assert (matrix.T + other).ref == m.Add.map(a=other, b=matrix.T).ref

        with pytest.raises(TypeError, match="unsupported operand type.*-.*'F64' and 'F64'"):
            _ = big - big

        for wrong, message in [
            (small[:2], r"shape \(2,\).*expected.*\(3,\)"),
            (m.F32.external_tensor("f32", (3,)), "F32.*expected.*F64"),
            (foreign, "another Graph"),
            (small.trigger_like(big), "event trigger"),
        ]:
            vars(m)["add_vectors"] = lambda a, b, wrong=wrong: wrong
            with pytest.raises(TypeError, match=rf"operator \+.*{message}"):
                _ = small + small


def test_tensor_handler_uses_scalar_result_type(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    diff = binary_op("__sub__", "element_ops:price_diff", returns="trading::Spread")
    spec = MagicSpec(
        types={"trading::Price": (diff,)},
        tensors={"trading::Price": {"__sub__": "element_ops:diff_tensors"}},
    )
    m = _bindings(tmp_path, _rich_registry_dict(), spec, monkeypatch)
    vars(m)["price_diff"] = lambda x, y: m.PriceDiff(a=x, b=y)
    with Graph():
        a = m.Price.external_tensor("a", (2,))
        b = m.Price.external_tensor("b", (2,))
        vars(m)["diff_tensors"] = lambda x, y: m.PriceDiff.map(a=x, b=y)
        assert (a - b).ref == m.PriceDiff.map(a=a, b=b).ref
        vars(m)["diff_tensors"] = lambda x, y: x
        with pytest.raises(TypeError, match="returned trading::Price.*expected trading::Spread"):
            _ = a - b


def test_tensor_override_preserves_scalar_alias_checks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = MagicSpec(types={"F64": (_ADD,)}, tensors={"F64": {"__add__": "element_ops:add"}})
    m = _bindings(tmp_path, _rich_registry_dict(), spec, monkeypatch)
    vars(m)["add_f64"] = (
        lambda x, y: x.trigger_like(m.Unit.external("tick")) if x.ref == y.ref else x
    )
    vars(m)["add"] = lambda x, y: m.Add.map(a=x, b=m.ConstantF64(1))
    g = Graph()
    a = m.F64.external_tensor("a", (2,), graph=g)
    b = m.F64.external_tensor("b", (2,), graph=g)
    assert (a + b).ref == m.Add.map(a=a, b=m.ConstantF64(1, graph=g)).ref
    assert active_graph() is None
    with pytest.raises(TypeError, match="plain scalar"):
        _ = a + a.split()

    event_sum: Any = type("EventSum", (m.F64,), {
        "__add__": lambda x, y: x.trigger_like(m.Unit.external("tick")),
    })
    c = event_sum.external_tensor("c", (2,), graph=g)
    d = event_sum.external_tensor("d", (2,), graph=g)
    with pytest.raises(TypeError, match="plain scalar"):
        _ = c + d


def test_every_operator_runs_its_own_function(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    registry = _rich_registry_dict()
    binary = sorted(d.strip("_") for d in BINARY_DUNDERS - {"__matmul__"})
    unary = sorted(d.strip("_") for d in UNARY_DUNDERS)
    for name in (*binary, *unary):
        inputs = [_port(p, "read", "scalar", "F64") for p in ("ab" if name in binary else "a")]
        ports = [*inputs, _port("out", "write", "scalar", "F64")]
        registry["nodes"].append({
            "name": f"Op_{name}", "cpp_type": f"Op_{name}", "has_state": False,
            "methods": [{"kind": "compute", "name": "compute", "ports": ports}],
        })
    reflected = {name for name in binary if f"__r{name}__" in REFLECTED_DUNDERS}
    methods = [
        binary_op(f"__{name}__", f"element_ops:run_{name}",
                  reflected=f"__r{name}__" if name in reflected else None)
        for name in binary
    ] + [unary_op(f"__{name}__", f"element_ops:run_{name}") for name in unary]
    hooks = {f"__{name}__": f"element_ops:tensor_{name}" for name in (*binary, *unary)}
    spec = MagicSpec(types={"F64": tuple(methods)}, tensors={"F64": hooks})
    m = _bindings(tmp_path, registry, spec, monkeypatch)

    def in_order(node: Any) -> Callable[[Any, Any], Any]:
        return lambda a, b: node(a=a, b=b)

    def swapped(node: Any) -> Callable[[Any, Any], Any]:
        return lambda a, b: node.map(a=b, b=a)

    for name in binary:
        node = getattr(m, f"Op_{name}")
        setattr(m, f"run_{name}", in_order(node))
        setattr(m, f"tensor_{name}", swapped(node))
    for name in unary:
        setattr(m, f"run_{name}", getattr(m, f"Op_{name}"))
        setattr(m, f"tensor_{name}", lambda x, name=name: getattr(m, f"Op_{name}").map(x).tag(name))

    with Graph():
        t = m.F64.external_tensor("t", (2,))
        u = m.F64.external_tensor("u", (2,))
        s = m.F64.external("s")
        for name in binary:
            run, node = getattr(operator, f"__{name}__"), getattr(m, f"Op_{name}")
            assert run(t, u).ref == node.map(a=u, b=t).ref, name
            assert run(t, s).ref == node.map(a=t, b=s).ref, name
            if name in reflected:
                assert run(s, t).ref == node.map(a=s, b=t).ref, name
        for name in unary:
            node = getattr(m, f"Op_{name}")
            result = getattr(operator, f"__{name}__")(t)
            assert result.ref == node.map(t).ref and result.has_tag(name), name

        vars(m)["tensor_pos"] = lambda x: x
        vars(m)["tensor_or"] = lambda x, y: y
        for result in (+t, u | t.trigger_like(u)):
            assert result.spec == t.spec and not result.is_event


def test_parameters_and_template_arguments_are_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    registry = _rich_registry_dict()
    registry["nodes"].append({
        "name": "Gain", "cpp_type": "Gain", "has_state": True,
        "params": {"cpp_type": "double", "type": "f64"},
        "methods": [
            {"kind": "init", "name": "init", "ports": [_port("gain", "read", "param", "f64")]},
            {"kind": "compute", "name": "compute", "ports": [
                _port("x", "read", "scalar", "F64"), _port("out", "write", "scalar", "F64"),
            ]},
        ],
    })
    m = _bindings(tmp_path, registry, MagicSpec(types={"F64": (_NEG,)}), monkeypatch)
    vars(m)["neg_f64"] = lambda x: m.Gain(x=x, gain=0.5)
    with Graph() as g:
        t = m.F64.external_tensor("t", (2,))
        with pytest.raises(TypeError, match=r"Gain.*runtime parameters.*RuntimeConstant.*\.map"):
            map_expr(m.neg_f64, t)
        (-t, m.Gain.map(x=t, gain=0.5))
        scaled, expected = g.nodes.values()
        assert scaled == expected and isinstance(scaled, NodeCall) and scaled.params == 0.5

    m = _bindings(
        tmp_path, _family_registry_payload(),
        MagicSpec(
            types={"Vec": (unary_op("__neg__", "element_ops:roll"),)},
            tensors={"Vec": {"__matmul__": "element_ops:matmul"}},
        ),
        monkeypatch,
    )
    vars(m)["roll"] = lambda v: m.RollingVector(x=v, window=4)
    with Graph():
        v = m.Vec.external_tensor("v", (2, 2), n=3)
        rolled = -v
        assert rolled.ref == m.RollingVector.map(x=v, window=4).ref
        assert rolled.element_value_type == v.element_value_type

        other = m.Vec.external_tensor("other", (2, 2), n=4)
        vars(m)["matmul"] = lambda a, b: other
        with pytest.raises(TypeError, match="returned Vec<n=4>.*expected Vec<n=3>"):
            _ = v @ v


def _state(g: Graph) -> object:
    return dict(g.nodes), g.contracts, dict(g._output_types)


def test_matmul_handler_can_return_either_matrix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = MagicSpec(tensors={"F64": {"__matmul__": "element_ops:matmul"}})
    m = _bindings(tmp_path, _rich_registry_dict(), spec, monkeypatch)
    with Graph():
        a = m.F64.external_tensor("a", (2, 2))
        eye = m.F64.external_tensor("eye", (2, 2))
        vars(m)["matmul"] = lambda x, y: y if x.spec == eye.spec else x
        for result in (a @ eye, eye @ a.trigger_like(eye)):
            assert result.spec == a.spec and not result.is_event


def test_matmul_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = MagicSpec(tensors={"F64": {"__matmul__": "element_ops:matmul"}})
    m = _bindings(tmp_path, _rich_registry_dict(), spec, monkeypatch)
    with Graph() as g:
        a = m.F64.external_tensor("a", (2, 3))
        b = m.F64.external_tensor("b", (3, 2))
        v = m.F64.external_tensor("v", (3,))
        f32 = m.F32.external_tensor("f32", (3,))
        price = m.Price.external_tensor("price", (3,))
    before = _state(g)
    with pytest.raises(ValueError, match=r"operator @: shapes \(2, 3\) and \(2, 3\) don't align"):
        _ = a @ a
    with pytest.raises(TypeError, match="operator @: element types F64 and F32 must match"):
        _ = a @ f32
    with pytest.raises(TypeError, match="operator @ isn't defined for trading::Price tensors"):
        _ = price @ price
    with pytest.raises(TypeError):
        _ = np.ones(2) @ a
    with pytest.raises(TypeError):
        _ = a @ np.ones(3)
    vars(m)["matmul"] = lambda x, y: x
    with pytest.raises(TypeError, match=r"shape \(2, 3\).*expected F64 tensor of shape \(2, 2\)"):
        _ = a @ b
    assert _state(g) == before

    vars(m)["matmul"] = lambda x, y: y
    with pytest.raises(TypeError, match=r"shape \(3, 1\).*expected F64 tensor of shape \(2, 1\)"):
        _ = a @ v
    vars(m)["matmul"] = lambda x, y: m.MatMul(a=x, b=y).trigger_like(m.Unit.external("tick"))
    with pytest.raises(TypeError, match="event trigger"):
        _ = v @ v
    assert active_graph() is None


@pytest.mark.parametrize("ambient", [True, False])
def test_ambient_restored_after_scalar_error(m: ModuleType, ambient: bool) -> None:
    from contextlib import nullcontext

    g = Graph()
    with g if ambient else nullcontext():
        t = m.F64.external_tensor("t", (1,), graph=g)
        assert (-t).ref == m.Neg.map(t).ref
        assert active_graph() is (g if ambient else None)
        before = _state(g)
        with pytest.raises(TypeError, match="unsupported operand type.*[+]: 'F64' and 'str'"):
            _ = t + "no"
        assert active_graph() is (g if ambient else None)
        assert _state(g) == before


def test_bad_graph_and_shape_are_atomic(m: ModuleType) -> None:
    g = Graph()
    t = m.F64.external_tensor("t", (2,), graph=g)
    u = m.F64.external_tensor("u", (3,), graph=g)
    other = m.F64.external("s", graph=Graph())
    before = _state(g)
    with pytest.raises(ValueError, match=r"[+].*\(2,\).*\(3,\)"):
        _ = t + u
    with pytest.raises(ValueError, match="different Graph"):
        _ = t + other
    with Graph(), pytest.raises(ValueError, match="ambient"):
        _ = -t
    assert _state(g) == before


@pytest.mark.parametrize(("op", "message"), [
    (lambda m, x: m.BoolToEvent((x + 1.0) < x).split(), "-.*plain scalar"),
    (lambda m, x: m.Flagged(x).out, "-.*Flagged: event output 'fired'"),
    (lambda m, x: m.ConstantF64(1.0), "-.*depend on a tensor"),
    (lambda m, x: x.trigger_like(m.Unit.external("tick")), "-.*plain scalar"),
    (lambda m, x: m.EventLogger(x.trigger_like(m.Unit.external("tick"))), "-.*EventLogger takes"),
    (lambda m, x: m.Add.map(a=Tensor.from_1d([x]), b=x)[0], "-.*uses TensorIndex"),
    (lambda m, x: x + m.F64.external("0"), "-.*external '0'"),
    (lambda m, x: m.Neg(x).unique_name("n"), "-.*unique name"),
    (lambda m, x: m.F64(OutputRef(x.graph.add_node(NodeCall("Neg", (("x", x.ref),))), "output"),
                        x.graph), "-.*Neg wasn't built"),
    (lambda m, x: 1, "-.*plain scalar"),
])
def test_unsupported_operator_is_atomic(
    m: ModuleType, op: Callable[[Any, Any], Any], message: str
) -> None:
    vars(m)["neg_f64"] = lambda x: op(m, x)
    with Graph() as g:
        t = m.F64.external_tensor("t", (1,))
        before = _state(g)
        with pytest.raises(TypeError, match=message):
            _ = operator.neg(t)
        assert _state(g) == before


def test_field_projection_is_atomic(m: ModuleType) -> None:
    with Graph() as g:
        t = m.Quote.external_tensor("quotes", (2,))
        before = _state(g)
        with pytest.raises(TypeError, match="-.*field 'bid'"):
            _ = -t
        assert _state(g) == before


def test_conflicting_bindings_are_atomic(
    m: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    registry = _rich_registry_dict()
    next(n for n in registry["nodes"] if n["name"] == "Neg")["has_state"] = True
    stale = _bindings(tmp_path, registry, MagicSpec(types={"F64": (_NEG,)}), monkeypatch)
    vars(stale)["neg_f64"] = lambda x: stale.Neg(stale.Add(a=x, b=x))
    with Graph() as g:
        m.Neg(m.F64.external("s"))
        t = stale.F64.external_tensor("t", (2,))
        before = _state(g)
        with pytest.raises(ValueError, match="conflicting generated bindings.*'Neg'"):
            _ = -t
        assert _state(g) == before


def test_shared_struct_field(m: ModuleType) -> None:
    with Graph():
        prices = m.Price.external_tensor("prices", (2,))
        quote = m.Quote.external("quote")
        assert (prices - quote).ref == m.PriceDiff.map(a=prices, b=quote.bid).ref


def test_foreign_reflection_and_numpy(m: ModuleType) -> None:
    class Foreign:
        def __radd__(self, lhs: object) -> object:
            return lhs

    with Graph() as g:
        t = m.F64.external_tensor("t", (3,))
        assert t + Foreign() is t
        for two in (np.float64(2), np.float32(2)):
            assert (two * t).ref == (t * two).ref == m.Mul.map(a=t, b=m.ConstantF64(2)).ref
        before = _state(g)
        with pytest.raises(TypeError, match="'F64' and 'int'"):
            _ = t * np.int64(2)
        with pytest.raises(TypeError):
            _ = np.ones(3) + t
        assert _state(g) == before


def test_payloads_and_views(m: ModuleType) -> None:
    with Graph():
        t = m.F64.external_tensor("a", (2, 2))
        s = m.F64.external("s")
        tick = m.Unit.external("tick")
        linked = t.trigger_like(tick) + s.trigger_like(tick)
        assert not linked.is_event and linked.ref == m.Add.map(a=t, b=s).ref
        assert (-t.T).ref == m.Neg.map(t.T).ref
        column = t[:, 1]
        gathered = Tensor.from_1d([s, s])
        assert (column + gathered).ref == m.Add.map(a=column, b=gathered).ref


def test_operator_chain_on_server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    registry = _registry_with_constant_f64()
    m = _bindings(tmp_path, registry, MagicSpec(types={"F64": (_ADD, _NEG)}), monkeypatch)
    vars(m)["add_f64"] = lambda x, y: m.Add(a=x, b=y if isinstance(y, m.F64) else m.ConstantF64(y))
    vars(m)["neg_f64"] = lambda x: m.Interleaved(x).negated
    with Graph() as g:
        t = m.F64.external_tensor("t", (2,))
        offset = m.F64.external("offset")
        g.add_output("out", -(t + offset) + 1.0)
    with run_board(tmp_path, g, registry) as board:
        board.set(t=[2, -5], offset=3)
        board.call()
        assert board.get("out") == [-4, 3]
