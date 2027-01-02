"""Exercise a prebuilt node library through the same stdio protocol as compiled boards."""

import json
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from random import Random
from types import ModuleType

import pytest

from tapeout import Graph, Scalar, Tensor, map_expr, per_element
from tapeout.compile import compile_board, export_params_json, plan_board
from tapeout.ir import EventRef, ExternalRef, NodeCall, OutputRef
from tapeout.ir.nodes import DecodedParamStruct
from tapeout.registry import RegistrySpec, StructuralScalar, load_registry_schema
from tests.emit import _CPP, dump_registry
from tests.emit.server import (
    JsonObject,
    Server,
    build_interpreter,
    build_server,
    interpreted_server,
)
from tests.emit.test_output_shapes import bindings
from tests.emit.test_structural_constants_emit import _CUSTOM_HEADER

_HEADER = _CUSTOM_HEADER + """\
#include <nodes/structs.hpp>
#include <cstdio>
#include <stdexcept>
struct TracedInit {
    double value;
    static TracedInit init(tapeout::Param<double, "initial"> initial) {
        if (*initial < 0) throw std::runtime_error("bad initial value");
        return {*initial};
    }
    ~TracedInit() { std::fprintf(stderr, "destroy %.0f\\n", value); }
    void compute(tapeout::In<double, "x"> x, tapeout::Out<double, "out"> out) {
        out.set(value + *x);
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, TracedInit, init),
                                             TAPEOUT_METHOD(compute, TracedInit, compute)>;
};
TAPEOUT_TYPE(TracedInit, "custom_structural.hpp");
struct Alignment {
    static void compute(tapeout::In<tapeout::Vector<double>, "x"> x,
                        tapeout::Out<double, "out"> out) {
        out.set(static_cast<double>(reinterpret_cast<std::uintptr_t>(x.span().data()) % 32));
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, Alignment, compute)>;
};
TAPEOUT_TYPE(Alignment, "custom_structural.hpp");
template <std::size_t N> struct Sum {
    static void compute(tapeout::In<struct_test::Vec<N>, "v"> v, tapeout::Out<double, "out"> out) {
        double sum = 0;
        for (double element : (*v).data) sum += element;
        out.set(sum);
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, Sum, compute)>;
};
TAPEOUT_TEMPLATE(Sum, "custom_structural.hpp", tapeout::Nttp<std::size_t, "n">);
struct ReadLevel {
    static void compute(tapeout::In<struct_test::ImmovableVal, "x"> x,
                        tapeout::Out<tapeout_test::Level, "out"> out) {
        out.set({static_cast<double>(x.valid_ref()->tag), x.valid_ref()->x});
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, ReadLevel, compute)>;
};
TAPEOUT_TYPE(ReadLevel, "custom_structural.hpp");
struct CleanupOrder {
    static inline int next = 0;
    int previous = 0;
    void on_tick(tapeout::EventIn<tapeout::Unit, "tick">, tapeout::Out<double, "out"> out) {
        out.set(previous);
    }
    void cleanup() noexcept { previous = ++next; }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(event, CleanupOrder, on_tick),
                                             TAPEOUT_METHOD(cleanup, CleanupOrder, cleanup)>;
};
TAPEOUT_TYPE(CleanupOrder, "custom_structural.hpp");
"""

_REGISTRATION = """\
#include "custom_structural.hpp"
#include <nodes/basic.cpp>
#include <nodes/mapped.hpp>
#include <nodes/cleanup.hpp>
#include <nodes/lists.cpp>
#include <nodes/tensors.hpp>
#include <nodes/params.hpp>
struct Weighted {
    double weight;
    static Weighted init(tapeout::Param<std::array<double, 1024>, "weights"> p) {
        return {(*p)[0]};
    }
    void compute(tapeout::In<double, "x">, tapeout::Out<double, "out"> out) { out.set(weight); }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, Weighted, init),
                                             TAPEOUT_METHOD(compute, Weighted, compute)>;
};
TAPEOUT_TYPE(Weighted, "weights.hpp");
tapeout::Register<Weighted> weighted{};
tapeout::Register<tapeout_test::InitBias> bias{};
tapeout::Register<TracedInit> traced{};
tapeout::Register<Alignment> alignment{};
tapeout::RegisterFamily<tapeout_test::Repeat> repeat{};
tapeout::RegisterInstance<tapeout_test::Repeat<3>> repeat3{};
tapeout::Register<tapeout_test::SignedValue> sign{};
tapeout::Register<tapeout_test::RejectNegative> check_sign{};
tapeout::RegisterFamily<tapeout_test::SampleSum> samples{};
tapeout::RegisterInstance<tapeout_test::SampleSum<3>> three{};
tapeout::RegisterFamily<struct_test::ConstantPoint> points{};
tapeout::RegisterFamily<struct_test::TemplateFilter> filters{};
tapeout::RegisterInstance<struct_test::TemplateFilter<struct_test::SizeCfg{5}>> five{};
tapeout::RegisterFamily<struct_test::ConstImmovable> family{};
tapeout::RegisterInstance<struct_test::ConstImmovable<11.0, 1>> immovable{};
tapeout::RegisterFamily<struct_test::FillVec> fill{};
tapeout::RegisterInstance<struct_test::FillVec<3>> fill3{};
tapeout::RegisterFamily<Sum> sums{};
tapeout::RegisterInstance<Sum<3>> sum3{};
tapeout::Register<ReadLevel> read_level{};
tapeout::Register<CleanupOrder> order{};
tapeout::Register<tapeout_test::MidPrice> mid{};
tapeout::Register<tapeout_test::MakeBook> make_book{};
tapeout::Register<tapeout_test::ListSum> sum{};
tapeout::Register<tapeout_test::SumTensors> tensors{};
tapeout::Register<tapeout_test::TickVolume> volume{};
tapeout::Register<tapeout_test::ScratchCount> scratch{};
tapeout::Register<tapeout_test::CleanupCount> cleanups{};
tapeout::RegisterFamily<tapeout::ConstantF64> literal{};
tapeout::RegisterFamily<tapeout_test::DotTensor> dot{};
tapeout::RegisterInstance<tapeout_test::DotTensor<3>> dot3{};
tapeout::RegisterFamily<tapeout_test::BarBuilder> bar{};
tapeout::RegisterInstance<tapeout_test::BarBuilder<3>> bar3{};
"""


@dataclass(frozen=True)
class Library:
    plugin: Path
    raw: str
    registry: RegistrySpec
    module: ModuleType

    def plan(self, root: Path, g: Graph, registry: RegistrySpec | None = None, *,
             server: Server | None = None) -> Server:
        path = root / "plan.json"
        path.write_text(plan_board(g, registry or self.registry))
        return interpreted_server(self.plugin, path, server=server)


@pytest.fixture(scope="session")
def library(tmp_path_factory: pytest.TempPathFactory) -> Library:
    root = tmp_path_factory.mktemp("interpreter")
    (root / "custom_structural.hpp").write_text(_HEADER)
    raw = dump_registry(root, _REGISTRATION + """\
#include <iostream>
int main() { return tapeout::dump_registry(std::cout, std::cerr); }
""").read_text()
    registry = load_registry_schema(json.loads(raw))
    return Library(build_interpreter(root, _REGISTRATION), raw, registry,
                   bindings(root, registry))


def test_parameters_and_init_propagation_reach_outputs(tmp_path: Path, library: Library) -> None:
    raw = json.loads(library.raw)
    constant = next(n for n in raw["nodes"] if n["name"] == "Constant")
    constant["params"]["cpp_header"] = "moved.hpp"
    registry = load_registry_schema(raw)
    m = library.module
    with Graph() as g:
        tick = m.Unit.external("tick")
        reset = m.F64.external("reset")
        count = m.Counter(trigger=tick, new_value=reset, initial=1).unique_name("counter")
        bias = m.Constant(m.ConstantInit(value=2.0)).unique_name("bias")
        g.add_output("count", count)
        g.add_output("total", m.Add(a=count, b=bias))
    params = ('[{"unique_name":"bias","value":{"value":2}},'
              '{"unique_name":"counter","value":13}]')
    with library.plan(tmp_path, g, registry).start(params) as board:
        assert board.get("count") == 13
        assert board.get("total") == 15


def test_templated_value_between_nodes(tmp_path: Path, library: Library) -> None:
    m = library.module
    with Graph() as g:
        x = m.F64.external("x")
        g.add_output("sum", m.Sum(v=m.FillVec(x=x, n=3)))
    with library.plan(tmp_path, g).start() as board:
        board.set(x=2)
        board.call()
        assert board.get("sum") == 12


def test_external_only_needs_no_template_instance(tmp_path: Path, library: Library) -> None:
    g = Graph()
    g.declare_scalar_external("input", "Point2D")
    g.add_output_ref("point", ExternalRef("input"), type_name="Point2D")
    with library.plan(tmp_path, g).start():
        pass


def test_template_struct_with_same_fields_is_not_interchangeable(
    tmp_path: Path, library: Library,
) -> None:
    raw = json.loads(library.raw)
    node = next(n for n in raw["nodes"] if n["name"] == "TemplateFilter")
    node["nttp_params"][0]["cpp_type"] = "other::SizeCfg"
    registry = load_registry_schema(raw)
    m = bindings(tmp_path, registry)
    with Graph() as g:
        g.add_output("out", m.TemplateFilter(x=m.F64.external("x"), cfg=m.SizeCfg(window=5)))
    with pytest.raises(subprocess.CalledProcessError) as failure, library.plan(
        tmp_path, g, registry,
    ).start():
        pass
    assert "TemplateFilter" in failure.value.stderr
    assert "/nttp_params/0/cpp_type" in failure.value.stderr


def test_unregistered_instance_names_node_and_value(tmp_path: Path, library: Library) -> None:
    g = Graph()
    g.declare_scalar_external("x", "F64")
    x = ExternalRef("x")
    sample = g.add_node(NodeCall(
        "SampleSum", nttp_args=(("scale", StructuralScalar("u64", 2)),),
        inputs=(("x", x),), events=(("tick", EventRef(x, x)),),
    ))
    g.add_output_ref("sum", OutputRef(sample, "total"), type_name="F64")
    with pytest.raises(subprocess.CalledProcessError) as failure, library.plan(tmp_path, g).start(
        export_params_json(g)
    ):
        pass
    assert f"node {sample}: tapeout_test::SampleSum with scale=2" in failure.value.stderr
    assert "add tapeout::RegisterInstance<tapeout_test::SampleSum<2>>" in failure.value.stderr


def test_many_trigger_groups(tmp_path: Path, library: Library) -> None:
    m = library.module
    with Graph() as g:
        x = m.F64.external("x")
        y = m.F64.external("y")
        g.add_output("out", m.Add(a=x, b=y))
        for i in range(300):
            g.add_trigger_group(f"group{i}", [x])
    with library.plan(tmp_path, g).start() as board:
        board.set(y=7)
        for i in range(300):
            board.set(x=i)
            board.call(f"group{i}")
            assert board.get("out") == i + 7


def test_interpreter_matches_compiled_board(tmp_path: Path, library: Library) -> None:
    (tmp_path / "custom_structural.hpp").write_text(_HEADER)
    m = library.module
    with Graph() as g:
        px = m.F64.external("px")
        tick = m.Unit.external("tick")
        reset = m.F64.external("reset")
        count = m.Counter(trigger=tick, new_value=reset, initial=1).unique_name("counter")
        total = m.Add(a=px, b=count)
        limit = m.Constant(m.ConstantInit(value=8.0)).unique_name("limit")
        g.add_output("sum", m.Add(a=count, b=limit))
        g.add_output("constant", m.ReadLevel(x=m.ConstImmovable(x=11.0, tag=1)).size)
        alert = m.ThresholdAlert(threshold=limit, value=total).alert
        g.add_output("logged", m.EventLogger(alert))
        g.add_output("alert", alert)
        g.add_output("count", count)
        pulse = m.Pulse(px)
        g.add_output("pulse", pulse)
        g.add_output("pulse_order", m.CleanupOrder(tick=pulse))
        g.add_output("tick_order", m.CleanupOrder(tick=tick))
        g.add_trigger_group("price", [px])

    commands: list[Mapping[str, object]] = [
        {"cmd": "get_output", "name": "count"},
        {"cmd": "get_output", "name": "sum"},
        {"cmd": "get_output", "name": "constant"},
        {"cmd": "set_external", "name": "reset", "value": 5},
        {"cmd": "set_external", "name": "px", "value": 9},
        {"cmd": "call_group_main_only", "name": "price"},
        {"cmd": "get_event", "name": "pulse"},
        {"cmd": "get_output", "name": "count"},
        {"cmd": "get_output", "name": "logged"},
        {"cmd": "call_cleanup"},
        {"cmd": "get_event", "name": "pulse"},
        # The price group didn't consume the pending reset.
        {"cmd": "call_main_only"},
        {"cmd": "get_output", "name": "count"},
        {"cmd": "get_event", "name": "alert"},
        {"cmd": "get_output", "name": "logged"},
        {"cmd": "set_external", "name": "px", "value": -6},
        {"cmd": "get_event", "name": "alert"},
        {"cmd": "call_group", "name": "price"},
        {"cmd": "get_event", "name": "alert"},
        {"cmd": "get_output", "name": "logged"},
        {"cmd": "set_external", "name": "tick", "value": None},
        {"cmd": "call_main_only"},
        {"cmd": "call"},
        {"cmd": "get_output", "name": "count"},
        *(
            command
            for _ in range(2)
            for command in (
                {"cmd": "set_external", "name": "tick", "value": None},
                {"cmd": "set_external", "name": "px", "value": 1},
                {"cmd": "call"},
            )
        ),
        {"cmd": "get_output", "name": "pulse_order"},
        {"cmd": "get_output", "name": "tick_order"},
    ]
    server = build_server(tmp_path, compile_board(g, library.registry))
    params = ('[{"unique_name":"limit","value":{"value":10}},'
              '{"unique_name":"counter","value":13}]')
    expected = server.exchange(commands, params)
    assert all(reply["status"] == "ok" for reply in expected)
    assert [reply["data"] for reply in expected[:3]] == [13, 23, 11]
    interpreter = library.plan(tmp_path, g, server=server)
    assert interpreter.exchange(commands, params) == expected

    # A stale field type must fail even if the supplied value would fit both types.
    raw = json.loads(library.raw)
    constant = next(node for node in raw["nodes"] if node["name"] == "Constant")
    constant["params"]["fields"][0].update(type="f32", cpp_type="float")
    stale = Graph()
    node = stale.add_node(NodeCall("Constant", params=DecodedParamStruct((("value", 10.0),))))
    stale.add_output_ref("limit", OutputRef(node, "output"), type_name="F64")
    interpreter = library.plan(tmp_path, stale, load_registry_schema(raw))
    with (
        pytest.raises(subprocess.CalledProcessError) as failure,
        interpreter.start(export_params_json(stale)),
    ):
        pass
    assert "Constant differs at /params/fields/0/" in failure.value.stderr


def test_projected_type_in_another_namespace(tmp_path: Path, library: Library) -> None:
    raw = json.loads(library.raw)
    level = next(t for t in raw["types"] if t["name"] == "Level")
    level["cpp_type"] = "other::Level"
    registry = load_registry_schema(raw)
    m = bindings(tmp_path, registry)
    with Graph() as g:
        g.add_output("bid", m.BBO.external("book").bid)
    with pytest.raises(subprocess.CalledProcessError) as failure, library.plan(
        tmp_path, g, registry,
    ).start():
        pass
    assert "Level differs at /cpp_type" in failure.value.stderr


def test_empty_tensor_list_still_checks_rank(tmp_path: Path, library: Library) -> None:
    raw = json.loads(library.raw)
    node = next(n for n in raw["nodes"] if n["name"] == "SumTensors")
    node["methods"][0]["ports"][0].update(ndim=2, dims=[None, None])
    registry = load_registry_schema(raw)
    m = bindings(tmp_path, registry)
    with Graph() as g:
        g.add_output("sum", m.SumTensors([]))
    with pytest.raises(subprocess.CalledProcessError) as failure, library.plan(
        tmp_path, g, registry,
    ).start():
        pass
    assert "SumTensors differs at /methods/0/ports/0/dims" in failure.value.stderr

def test_cleanup_only_once_per_active_node(tmp_path: Path, library: Library) -> None:
    m = library.module
    with Graph() as g:
        x, y, z = (m.F64.external(name) for name in "xyz")
        g.add_output("active", m.CleanupCount(buy=x, sell=y))
        g.add_output("idle", m.CleanupCount(buy=z, sell=x))
        g.add_trigger_group("y", [y])
    with library.plan(tmp_path, g).start() as board:
        board.set(x=1, y=1)
        board.call("y")
        board.set(y=2)
        board.call()
        assert board.get("active") == 1
        assert board.get("idle") == 0
        board.set(x=2)
        board.call()
        assert board.get("active") == 2
        assert board.get("idle") == 1


def test_scratch_preserves_overlapping_values(tmp_path: Path, library: Library) -> None:
    m = library.module
    with Graph() as g:
        x = m.F64.external("x")
        y = m.F64.external("y")
        a = m.Add(a=x, b=y)
        b = m.Add(a=a, b=y)
        g.add_output("total", m.Add(a=a, b=b))
        g.add_trigger_group("price", [x], slow=True)
    with library.plan(tmp_path, g).start() as board:
        board.set(x=3, y=7)
        board.call("price")
        assert board.get("total") == 27
        board.set(y=2)
        board.call()
        assert board.get("total") == 12

    # Equal-sized intermediates can reuse a slot, but not its first tensor's shape.
    with Graph() as g:
        vector = m.F64.external_tensor("vector", (6,))
        matrix = m.F64.external_tensor("matrix", (2, 3))
        g.add_output("alignment", m.Alignment(x=vector))
        for key, x in (("v", vector), ("m", matrix)):
            tmp = m.Add.map(a=x, b=x)
            g.add_output(key, m.Add.map(a=tmp, b=x))
            g.add_trigger_group(key, [x])
    with library.plan(tmp_path, g).start() as board:
        board.set(vector=[1] * 6, matrix=[2] * 6)
        board.call()
        assert board.get("alignment") == 0
        assert board.get("v") == [3] * 6
        assert board.get("m") == [6] * 6


def test_wrong_parameter_type(tmp_path: Path, library: Library) -> None:
    m = library.module
    with Graph() as g:
        g.add_output("out", m.Constant(m.ConstantInit(value=1.0)).unique_name("bias"))
    with pytest.raises(subprocess.CalledProcessError) as failure, library.plan(tmp_path, g).start(
        '[{"unique_name":"bias","value":{"value":true}}]'
    ):
        pass
    assert "bias.value" in failure.value.stderr


def _compare(
    root: Path, g: Graph, library: Library, commands: Sequence[Mapping[str, object]], *,
    node_source: Path | None = None, main: Path | None = None,
) -> list[JsonObject]:
    server = build_server(
        root, compile_board(g, library.registry), main=main, node_source=node_source,
    )
    params = export_params_json(g)
    expected = server.exchange(commands, params)
    slow = root / "slow"
    slow.mkdir()
    cold = build_server(
        slow, compile_board(g, library.registry, groups_cold=True),
        main=main, node_source=node_source,
    )
    assert cold.exchange(commands, params) == expected
    interpreter = library.plan(root, g, server=server)
    assert interpreter.exchange(commands, params) == expected
    return expected


def test_tensor_ports_and_cleanup_match_compiled_board(tmp_path: Path, library: Library) -> None:
    lists = _CPP / "tests/nodes/lists.cpp"
    m = library.module
    with Graph() as g:
        book = m.BBO.external("book")
        trade = m.F64.external_tensor("trade", (3,))
        missing = m.F64.external("missing")
        c = m.ConstantF64(3.0)
        prices = Tensor.from_1d([book.bid.price, m.MidPrice(bbo=book), c])
        bar = m.BarBuilder(trade=trade)
        g.add_output("prices", prices)
        g.add_output("ask", book.ask.price)
        g.add_output("bar", bar)
        g.add_output("dot", m.DotTensor(a=bar, b=prices))
        g.add_output("sum", m.ListSum([book.ask.size, missing, trade[2], book.ask.size, c]))
        g.add_output("tensors", m.SumTensors(tensors=[prices, trade[1:]]))
        g.add_output("volume", m.TickVolume(buy=m.F64.external("buy"), sell=m.F64.external("sell")))
        g.add_output("calls", m.ScratchCount(x=trade[0]))
    commands: list[Mapping[str, object]] = [
        {"cmd": "get_output", "name": "prices"},
        {"cmd": "set_external", "name": "book", "value": {
            "bid": {"price": 2, "size": 9}, "ask": {"price": 6, "size": 7},
        }},
        {"cmd": "set_external", "name": "trade", "value": [1, 2, 4]},
        {"cmd": "call_main_only"},
        {"cmd": "get_event", "name": "bar"},
        *({"cmd": "get_output", "name": name}
          for name in ("prices", "ask", "dot", "sum", "tensors", "calls")),
        {"cmd": "set_external", "name": "buy", "value": -2},
        {"cmd": "call_main_only"},
        {"cmd": "call_cleanup"},
        {"cmd": "set_external", "name": "sell", "value": 5},
        {"cmd": "call"},
        {"cmd": "get_output", "name": "volume"},
    ]
    replies = _compare(tmp_path, g, library, commands, node_source=lists,
                       main=Path(__file__).parents[1] / "compile/book_server.cpp")
    assert [r.get("message") for r in replies if r["status"] != "ok"] == ["negative trade"]
    assert replies[4]["fired"]
    assert [r["data"] for r in replies[5:11]] == [[2, 4, 3], 6, 22, 21, 15, 1]
    assert replies[-1]["data"] == 5

    # Shape functions can disagree with a specialization even when declarations match.
    m = bindings(tmp_path, library.registry, repeat='(2 * params["N"] + 1,)')
    with Graph() as g:
        g.add_output("out", m.Repeat(m.F64.external_tensor("x", (3,))))
    with pytest.raises(subprocess.CalledProcessError) as failure, library.plan(tmp_path, g).start():
        pass
    assert "the graph passes shape (7,), the library declares (6,)" in failure.value.stderr


def test_large_map_shares_one_parameter_record(tmp_path: Path, library: Library) -> None:
    m = library.module
    with Graph() as g:
        # One array fits easily, but copying it per element would require 4 GiB.
        x = m.F64.external_tensor("x", (1 << 19,))
        y = m.Weighted.map(x=x, weights=[3.0] * 1024)
        g.add_output("last", y[(1 << 19) - 1])
    with library.plan(tmp_path, g).start(export_params_json(g)) as board:
        assert board.get("last") == 3


def test_mapped_state_and_views_match_compiled_board(tmp_path: Path, library: Library) -> None:
    m = library.module

    def signal(a: Scalar, b: Scalar) -> tuple[Scalar, Scalar]:
        shifted = m.Add(a=a, b=b)
        doubled = m.Add(a=shifted, b=shifted)
        return shifted, m.RejectNegative(x=doubled)

    with Graph() as g:
        x = m.F64.external_tensor("x", (2, 3))
        column = m.F64.external_tensor("column", (3,))
        shifted, checked = map_expr(signal, x.T, column[:, None])
        g.add_output("shifted", shifted)
        g.add_output("checked", checked)
        reset = m.F64.external_tensor("reset", (3, 2))
        initial = per_element([[1, 4], [2, 5], [3, 6]])
        tick = m.Unit.external("tick")
        counts = m.Counter.map(trigger=tick, new_value=reset, initial=initial)
        g.add_output("shared", m.Counter.map(trigger=tick, new_value=reset, initial=7))
        g.add_output("biased", m.InitBias.map(x=counts))
        g.add_output("calls", m.ScratchCount.map(x=counts))
        negate = per_element([[True, False], [False, True], [False, False]])
        g.add_output("signed", m.SignedValue.map(x=counts, negate=negate))
        # The scalar book reuses the scratch slot of the one inside the loop.
        mids = map_expr(lambda a: m.MidPrice(m.MakeBook(a)), reset[:, 0])
        book = m.MakeBook(mids[0])
        g.add_output("prices", m.Add(a=book.bid.price, b=book.ask.price))

    commands: list[Mapping[str, object]] = [
        {"cmd": "get_output", "name": "biased"},
        {"cmd": "set_external", "name": "x", "value": [1, 2, 3, 4, 5, 6]},
        {"cmd": "set_external", "name": "column", "value": [10, 20, 30]},
        {"cmd": "set_external", "name": "tick", "value": None},
        {"cmd": "call"},
        *({"cmd": "get_output", "name": name}
          for name in ("shifted", "biased", "calls", "signed", "shared")),
        {"cmd": "set_external", "name": "reset", "value": [8, 6, 4, 2, 0, -2]},
        {"cmd": "call"},
        {"cmd": "get_output", "name": "biased"},
        {"cmd": "get_output", "name": "calls"},
        {"cmd": "get_output", "name": "prices"},
        {"cmd": "set_external", "name": "x", "value": [2, 5, -40, 3, 6, 4]},
        {"cmd": "call"},
        {"cmd": "get_output", "name": "shifted"},
        {"cmd": "get_output", "name": "checked"},
    ]
    replies = _compare(tmp_path, g, library, commands)
    assert [r.get("message") for r in replies if r["status"] != "ok"] == ["negative element"]
    assert replies[0]["data"] == [2, 4, 6, 8, 10, 12]
    assert replies[5]["data"] == [11, 23, 35, 12, 24, 36]
    assert replies[7]["data"] == replies[13]["data"] == [1] * 6
    assert replies[8]["data"] == [-2, 3, 4, 5, -6, 7]
    assert replies[9]["data"] == [8] * 6
    assert replies[12]["data"] == [9, 8, 7, 6, 5, 4]
    assert replies[14]["data"] == 20
    # The second element threw after writing shifted and before writing checked.
    assert replies[-2]["data"] == [12, -20, 35, 12, 24, 36]
    assert replies[-1]["data"] == [24, 46, 70, 24, 48, 72]


def test_mapped_init_unwinds_completed_states(tmp_path: Path, library: Library) -> None:
    m = library.module
    (tmp_path / "custom_structural.hpp").write_text(_HEADER)
    with Graph() as g:
        x = m.F64.external_tensor("x", (4,))
        g.add_output("out", m.TracedInit.map(x=x, initial=per_element([3, 4, -1, 5])))
    compiled = build_server(tmp_path, compile_board(g, library.registry))
    params = export_params_json(g)
    for server in (compiled, library.plan(tmp_path, g, server=compiled)):
        with pytest.raises(subprocess.CalledProcessError) as failure, server.start(params):
            pass
        stderr = failure.value.stderr
        assert "bad initial value" in stderr
        destroyed = [s for s in stderr.splitlines() if s.startswith("destroy")]
        assert destroyed == ["destroy 4", "destroy 3"]


def test_random_graphs_match_compiled_board(tmp_path: Path, library: Library) -> None:
    m = library.module
    commands: list[Mapping[str, object]] = []
    def signal(a: Scalar, b: Scalar) -> tuple[Scalar, Scalar]:
        first = m.Add(a=a, b=a)
        return first, m.Add(a=first, b=b)

    # Independent graphs share one compilation.
    with Graph() as g:
        for seed in range(4):
            rng = Random(seed)
            n = rng.randint(2, 7)
            p = f"s{seed}_"
            tick = m.Unit.external(p + "tick")
            reset = m.F64.external_tensor(p + "reset", (n,))
            x = m.F64.external(p + "x")
            initial = [rng.randint(-5, 5) for _ in range(n)]
            count = m.Counter.map(trigger=tick, new_value=reset, initial=per_element(initial))
            doubled, y = map_expr(signal, count, x)
            for _ in range(rng.randint(1, 5)):
                y = m.Add.map(a=y, b=rng.choice([doubled, count, x, y]))
            total = m.Add(a=x, b=y[rng.randrange(n)])
            alert = m.ThresholdAlert(threshold=doubled[0], value=total).alert
            g.add_trigger_group(p + "price", [x])
            g.add_output(p + "sum", total)
            g.add_output(p + "tensor", y)
            g.add_output(p + "logged", m.EventLogger(alert))
            g.add_output(p + "cleanups", m.CleanupCount(buy=x, sell=alert))
            g.add_output(p + "pulse", m.Pulse(input=doubled[0]))
            for i in range(12):
                update = rng.choice(["reset", "tick"])
                values = [rng.randint(-5, 5) for _ in range(n)] if update == "reset" else None
                commands.extend([
                    {"cmd": "set_external", "name": p + update, "value": values},
                    {"cmd": "set_external", "name": p + "x", "value": rng.randint(-9, 9)},
                    {"cmd": "call_group_main_only", "name": p + "price"} if i % 3
                    else {"cmd": "call_main_only"},
                    {"cmd": "get_event", "name": p + "pulse"},
                    *({"cmd": "get_output", "name": p + name}
                      for name in ("sum", "tensor", "logged", "cleanups")),
                ])
    replies = _compare(tmp_path, g, library, commands)
    assert all(r["status"] == "ok" for r in replies)
    assert {r["fired"] for r in replies if "fired" in r} == {True, False}
