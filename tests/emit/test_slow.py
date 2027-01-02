"""Compiled and table-driven groups share one board and one pending update."""

from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from random import Random
from types import ModuleType

import pytest

from tapeout import Graph, Scalar, Value, map_expr
from tapeout.compile import export_params_json, lower_board
from tapeout.emit import (
    BoardSpec,
    Buffer,
    BufferRef,
    Copy,
    Entry,
    Instance,
    Method,
    Ref,
    emit_board,
)
from tapeout.ir.refs import ExternalRef, OutputRef
from tapeout.registry import RegistrySpec, StructuralScalar, load_registry_schema
from tapeout.sort import ExecutionGraph, NodeId, NodeItem
from tests.emit import (
    _CPP,
    REGISTRY_PATH,
    _compile_init_expect_failure,
    compile_cpp,
    dump_registry,
    plan,
    registry_with_constant_f64,
)
from tests.emit._generated import generate_and_load
from tests.emit.server import BoardError, build_server
from tests.emit.test_execution import _with_point_writer
from tests.emit.test_structural_constants_emit import _dump_header

pytestmark = pytest.mark.usefixtures("explicit_groups")


@pytest.fixture(scope="module")
def registry(tmp_path_factory: pytest.TempPathFactory) -> RegistrySpec:
    return load_registry_schema(dump_registry(tmp_path_factory.mktemp("slow"), """
        #include <nodes/basic.hpp>
        #include <nodes/cleanup.hpp>
        #include <nodes/mapped.hpp>
        #include <nodes/lists.hpp>
        #include <nodes/tensors.hpp>
        #include <tapeout/registry.hpp>
        #include <iostream>
        tapeout::Register<tapeout_test::TickVolume> volume{};
        tapeout::Register<tapeout_test::ThresholdAlert> alert{};
        tapeout::Register<tapeout_test::Counter> counter{};
        tapeout::Register<tapeout_test::Add> add{};
        tapeout::Register<tapeout_test::ScratchCount> scratch{};
        tapeout::Register<tapeout_test::RejectNegative> check{};
        tapeout::Register<tapeout_test::ReverseThree> reverse{};
        tapeout::Register<tapeout_test::SumTensors> sum_tensors{};
        tapeout::Register<tapeout_test::MakeBook> make_book{};
        tapeout::Register<tapeout_test::MidPrice> mid{};
        tapeout::Register<tapeout_test::Quote> quote{};
        tapeout::Register<tapeout_test::CornerDifference> difference{};
        int main() { return tapeout::dump_registry(std::cout, std::cerr); }
    """))


def test_pending_events_and_throwing_handlers(tmp_path: Path, registry: RegistrySpec) -> None:
    nodes = generate_and_load(tmp_path, registry)
    with Graph() as graph:
        buy = nodes.F64.external("buy")
        sell = nodes.F64.external("sell")
        tick = nodes.Unit.external("tick")
        volume = nodes.TickVolume(buy=buy, sell=sell)
        alert = nodes.ThresholdAlert(value=volume, threshold=buy).alert
        graph.add_output("volume", volume)
        graph.add_output("alert", alert)
        graph.add_output("count", nodes.Counter(trigger=tick, new_value=alert, initial=9.0))
        graph.add_trigger_group("sales", [sell])
        graph.add_trigger_group("buys", [buy])
    spec = lower_board(graph, registry)
    sales = replace(spec.entries["sales"], slow=True)
    mixed = replace(spec, entries={**spec.entries, "sales": sales})
    params = export_params_json(graph)
    fast = {"cmd": "call_group_main_only", "name": "buys"}
    slow = {"cmd": "call_group_main_only", "name": "sales"}
    output = {"cmd": "get_output", "name": "volume"}
    fired = {"cmd": "get_event", "name": "alert"}
    commands: list[Mapping[str, object]] = [
        {"cmd": "set_external", "name": "buy", "value": 2},
        {"cmd": "set_external", "name": "sell", "value": 5},
        slow, output, fired, {"cmd": "get_output", "name": "count"},
        {"cmd": "set_external", "name": "tick", "value": None}, {"cmd": "call"},
        {"cmd": "get_output", "name": "count"},
        {"cmd": "set_external", "name": "buy", "value": 10},
        {"cmd": "set_external", "name": "sell", "value": 1},
        slow, {"cmd": "get_output", "name": "count"},
        fast, output, fired, {"cmd": "call_cleanup"}, fired,
        {"cmd": "set_external", "name": "buy", "value": 3},
        {"cmd": "set_external", "name": "sell", "value": 7},
        fast, slow, output, fired,
        {"cmd": "set_external", "name": "tick", "value": None}, fired,
        {"cmd": "call"}, {"cmd": "get_output", "name": "count"},
        {"cmd": "set_external", "name": "buy", "value": 4},
        {"cmd": "set_external", "name": "sell", "value": -1},
        slow, fast, output,
        {"cmd": "set_external", "name": "buy", "value": -2},
        {"cmd": "set_external", "name": "sell", "value": 8},
        fast, slow, output, fired, {"cmd": "call_cleanup"}, fired,
    ]
    expected = build_server(tmp_path, emit_board(registry, spec)).exchange(commands, params)
    assert sum(r.get("message") == "negative trade" for r in expected) == 2
    assert expected[4]["fired"] and expected[5]["data"] == 5
    assert expected[8]["data"] == expected[12]["data"] == 6
    other = tmp_path / "mixed"
    other.mkdir()
    assert build_server(other, emit_board(registry, mixed)).exchange(commands, params) == expected


def test_shared_scratch_and_fast_locals(tmp_path: Path) -> None:
    registry = _with_point_writer(tmp_path)
    nodes = generate_and_load(tmp_path, registry)
    with Graph() as graph:
        x = nodes.F64.external("x")
        y = nodes.F64.external("y")
        twice = nodes.Add(a=x, b=x)
        point = nodes.MakePoint(twice)
        subtotal = nodes.Add(a=point.y, b=x)
        graph.add_output("a", nodes.Add(a=twice, b=subtotal))
        graph.add_output("b", nodes.Interleaved(nodes.Add(a=y, b=y)).negated)
        graph.add_trigger_group("x", [x])
        graph.add_trigger_group("y", [y])
    spec = lower_board(graph, registry)
    spec = replace(spec, entries={
        name: replace(entry, slow=name != "all") for name, entry in spec.entries.items()
    })
    compile_cpp(tmp_path, """
        #include <host.hpp>
        #include <nodes/structs.hpp>
        int main() {
            Host h(lookup("board"));
            assert(h.api.scratch_bytes == 2*sizeof(double) + sizeof(tapeout_test::Point2D));
            auto x = h.input("x"), y = h.input("y");
            *static_cast<double*>(x.data) = 4;
            *static_cast<double*>(y.data) = 6;
            x.mark(); y.mark();
            h.run("y"); h.run("x");
            assert(value(h.output("a")) == 23 && value(h.output("b")) == -12);
            *static_cast<double*>(x.data) = 1;
            x.mark(); h.run();
            assert(value(h.output("a")) == 8);
        }
    """, board=emit_board(registry, spec, shared=False))


def test_stepped_field_copy_and_constant(tmp_path: Path) -> None:
    copy, add, project, scatter = map(NodeId, range(4))
    graph = ExecutionGraph()
    graph.add_node(copy)
    graph.add_node(add, [copy])
    graph.add_node(project)
    graph.add_node(scatter, [project])
    main = plan(graph, NodeItem(copy), NodeItem(add), NodeItem(project), NodeItem(scatter))
    prices, bids, saved = map(BufferRef, range(3))
    spec = BoardSpec(
        instances={
            0: Instance("ConstantF64", {}, {"value": StructuralScalar("f64", 4.0)}),
            1: Instance("Add", {"a": Ref(prices, 3), "b": Ref(OutputRef(0, "output"))}),
        },
        externals={"books": Buffer("BBO", 3)},
        buffers={prices: Buffer("F64", 4), bids: Buffer("F64", 2), saved: Buffer("F64", 3)},
        calls={
            copy: Copy(Ref(ExternalRef("books"), 0, ("ask", "price")), Ref(prices, 0),
                       count=2, source_stride=2, target_stride=3),
            add: Method(1, "compute"),
            project: Copy(Ref(ExternalRef("books"), 0, ("bid", "price")), Ref(bids, 0), count=2),
            scatter: Copy(Ref(bids, 0), Ref(saved, 0), count=2, target_stride=2),
        },
        events={}, propagation=main, entries={"all": Entry(main, ("books",), slow=True)},
        outputs={
            "first": Ref(prices, 0), "last": Ref(OutputRef(1, "output")), "bid": Ref(saved, 2),
        },
    )
    compile_cpp(tmp_path, """
        #include <host.hpp>
        #include <nodes/structs.hpp>
        int main() {
            Host h(lookup("board"));
            auto input = h.input("books");
            auto* books = static_cast<tapeout_test::BBO*>(input.data);
            books[0].ask.price = 3; books[2].ask.price = 10;
            books[0].bid = {2, 9}; books[1].bid.price = 7;
            input.mark(); h.run();
            assert(value(h.output("first")) == 3 && value(h.output("last")) == 14);
            assert(value(h.output("bid")) == 7);
        }
    """, board=emit_board(registry_with_constant_f64(), spec, shared=False))


def test_slow_handler_checks_projected_field_type(tmp_path: Path) -> None:
    registry = load_registry_schema(REGISTRY_PATH)
    nodes = generate_and_load(tmp_path, registry)
    with Graph() as graph:
        point = nodes.Point2D.external("point")
        graph.add_output("last", nodes.EventLogger(point.x.trigger_like(point)))
    spec = lower_board(graph, registry)
    spec = replace(spec, entries={"all": replace(spec.entries["all"], slow=True)})
    header = "nodes/structs.hpp"
    (tmp_path / "nodes").mkdir()
    source = (_CPP / "tests" / header).read_text()
    (tmp_path / header).write_text(source.replace("double x;", "float x;"))
    error = _compile_init_expect_failure(tmp_path, emit_board(registry, spec))
    assert "projected field Point2D.x type does not match registry" in error


def test_template_specializations_retain_outputs_on_throw(tmp_path: Path) -> None:
    registry, _ = _dump_header(tmp_path, """
        #pragma once
        #include <tapeout/node.hpp>
        #include <stdexcept>
        template <double Factor> struct Scale {
            static void compute(tapeout::In<double, "x"> x, tapeout::EphemeralOut<double, "y"> y) {
                if (*x < 0) throw std::runtime_error("negative input");
                y.set(Factor * *x);
            }
            using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, Scale, compute)>;
        };
        TAPEOUT_TEMPLATE(Scale, "custom_structural.hpp", tapeout::Nttp<double, "factor">);
    """, ["tapeout::RegisterFamily<Scale>"])
    nodes = generate_and_load(tmp_path, registry)
    with Graph() as graph:
        x = nodes.F64.external("x")
        graph.add_output("two", nodes.Scale(x=x, factor=2.0))
        graph.add_output("three", nodes.Scale(x=x, factor=3.0))
    spec = lower_board(graph, registry)
    spec = replace(spec, entries={"all": replace(spec.entries["all"], slow=True)})
    with build_server(tmp_path, emit_board(registry, spec)).start() as board:
        board.set(x=4)
        board.call()
        board.set(x=-1)
        with pytest.raises(BoardError, match="negative input"):
            board.call()
        assert (board.get("two"), board.get("three")) == (8, 12)


def test_many_groups_share_one_runner(tmp_path: Path) -> None:
    registry = load_registry_schema(REGISTRY_PATH)
    nodes = generate_and_load(tmp_path, registry)
    with Graph() as graph:
        x = nodes.F64.external("x")
        graph.add_output("sum", nodes.Add(a=x, b=x))
    spec = lower_board(graph, registry)
    entry = replace(spec.entries["all"], slow=True)
    spec = replace(spec, entries=dict.fromkeys((f"g{i}" for i in range(300)), entry))
    files = emit_board(registry, spec, shared=False)
    assert not any(name.startswith("chunks_") for name in files)
    compile_cpp(tmp_path, """
        #include <host.hpp>
        int main() {
            Host h(lookup("board"));
            auto x = h.input("x");
            auto first = h.api.group(h.board, 0);
            assert(h.api.groups.size == 300);
            for (int i = 0; i < 300; ++i) {
                auto handle = h.api.group(h.board, i);
                assert(handle.run == first.run);
                *static_cast<double*>(x.data) = i;
                x.mark();
                assert(!handle.run(handle.target));
                assert(value(h.output("sum")) == 2*i);
            }
        }
    """, board=files)


def test_fused_throw_stops_at_current_element(tmp_path: Path, registry: RegistrySpec) -> None:
    m = generate_and_load(tmp_path, registry)

    def checked(a: Scalar[Value], b: Scalar[Value]) -> tuple[Scalar[Value], Scalar[Value]]:
        local = m.Add(a=a, b=b)
        doubled = m.Add(a=local, b=local)
        return doubled, m.RejectNegative(doubled)

    with Graph() as graph:
        x = m.F64.external_tensor("x", (3, 2))
        y = m.F64.external_tensor("y", (2, 1))
        before, after = map_expr(checked, x.T, y)
        graph.add_output("before", before)
        graph.add_output("after", after)
        graph.add_output("count", m.ScratchCount.map(x=x))
        # The scalar book reuses the loop-local book's slot, including its field offsets.
        mids = map_expr(lambda a: m.MidPrice(m.MakeBook(a)), x[:, 0])
        book = m.MakeBook(mids[0])
        graph.add_output("prices", m.Add(a=book.bid.price, b=book.ask.price))
        graph.add_trigger_group("check", [x, y])
    spec = lower_board(graph, registry)
    check = replace(spec.entries["check"], slow=True)
    mixed = replace(spec, entries={**spec.entries, "check": check})
    compile_cpp(tmp_path, """
        #include <host.hpp>
        #include <nodes/structs.hpp>
        #include <algorithm>
        int main() {
            Host h(lookup("board"));
            assert(h.api.scratch_bytes == sizeof(double) + sizeof(tapeout_test::BBO));
            auto x = h.input("x"), y = h.input("y");
            double xs[] = {1, 2, 3, 4, 5, 6}, ys[] = {10, 20};
            std::copy_n(xs, 6, static_cast<double*>(x.data));
            std::copy_n(ys, 2, static_cast<double*>(y.data));
            x.mark(); y.mark(); h.run();
            double bad[] = {7, 8, 9, -50, 11, 12};
            x.finish_cleanup();
            std::copy_n(bad, 6, static_cast<double*>(x.data));
            x.mark();
            expect_runtime_error([&] { h.run("check"); }, "negative element");
            double before[] = {34, -60, 24, 50, 26, 52};
            double after[] = {34, 48, 24, 50, 26, 52};
            auto data = [&](auto name) { return static_cast<const double*>(h.output(name).data); };
            assert(std::equal(before, before + 6, data("before")));
            assert(std::equal(after, after + 6, data("after")));
            x.finish_cleanup();
            xs[0] = 8;
            std::copy_n(xs, 6, static_cast<double*>(x.data));
            x.mark(); h.run("check"); h.run("check");
            assert(value(h.output("prices")) == 20);
            auto* count = data("count");
            for (int i = 0; i < 6; ++i) assert(count[i] == 1);
        }
    """, board=emit_board(registry, mixed, shared=False))


def _random_graph(m: ModuleType, rng: Random) -> Graph:
    with Graph() as graph:
        buy = m.F64.external("buy")
        sell = m.F64.external("sell")
        x = m.F64.external_tensor("x", (3, 2))
        tick = m.Unit.external("tick")
        volume = m.TickVolume(buy=buy, sell=sell)
        counts = m.Counter.map(trigger=tick, new_value=x, initial=rng.randrange(10))
        total = m.SumTensors([m.ReverseThree(x[:, 0]), counts[:, 1]])
        values = [buy, sell, volume, counts[rng.randrange(3), rng.randrange(2)], total]
        for _ in range(rng.randint(2, 8)):
            values.append(m.Add(a=values[-1], b=rng.choice(values)))
        graph.add_output("sum", values[-1])
        graph.add_output("volume", volume)
        graph.add_output("alert", m.ThresholdAlert(value=values[-1], threshold=sell).alert)
        book = m.Quote(price=sell).book
        graph.add_output("book", book)
        graph.add_output("difference", m.CornerDifference(book))
        graph.add_output("grid", map_expr(
            lambda a, b: m.Add(a=m.Add(a=a, b=b), b=a), counts.T, rng.choice(values)
        ))
        for i, external in enumerate((buy, sell, x, tick)):
            graph.add_trigger_group(f"g{i}", [external])
        graph.add_trigger_group("pair", rng.sample([buy, sell, x, tick], 2))
    return graph


def _compare_random(tmp_path: Path, registry: RegistrySpec, m: ModuleType, seed: int) -> None:
    rng = Random(seed)
    graph = _random_graph(m, rng)
    spec = lower_board(graph, registry)
    names = list(spec.entries)
    slow = rng.sample(names, rng.randrange(1, len(names)))
    mixed = replace(spec, entries={
        name: replace(e, slow=name in slow) for name, e in spec.entries.items()
    })
    commands: list[Mapping[str, object]] = [
        {"cmd": "set_external", "name": "buy", "value": -1},
        {"cmd": "call_group_main_only", "name": "g0"},
        {"cmd": "get_output", "name": "volume"},
        {"cmd": "set_external", "name": "x", "value": rng.sample(range(30), 6)},
        {"cmd": "set_external", "name": "sell", "value": 1},
        {"cmd": "call"},
    ]
    for _ in range(30):
        for name in rng.sample(["buy", "sell", "tick", "x"], rng.randrange(4)):
            value: object = rng.randint(-3, 9)
            if name == "tick":
                value = None
            elif name == "x":
                value = rng.sample(range(30), 6)
            commands.append({"cmd": "set_external", "name": name, "value": value})
        cmd = rng.choice(("call_group", "call_group_main_only"))
        commands.append({"cmd": cmd, "name": rng.choice(names)})
        commands.extend({"cmd": "get_output", "name": name} for name in ("grid", "sum", "volume"))
        commands.append({"cmd": "get_event", "name": "alert"})
        commands.append({"cmd": "get_event", "name": "book"})
        commands.append({"cmd": "get_output", "name": "difference"})
        if rng.randrange(3) == 0:
            commands.append({"cmd": "call_cleanup"})
    params = export_params_json(graph)
    expected = build_server(tmp_path, emit_board(registry, spec)).exchange(commands, params)
    assert expected[1].get("message") == "negative trade"
    other = tmp_path / "mixed"
    other.mkdir()
    assert build_server(other, emit_board(registry, mixed)).exchange(commands, params) == expected


@pytest.mark.parametrize("seed", [13, 31, 79])
def test_random_mixed_groups(tmp_path: Path, registry: RegistrySpec, seed: int) -> None:
    _compare_random(tmp_path, registry, generate_and_load(tmp_path, registry), seed)
