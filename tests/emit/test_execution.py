"""Run the real registered methods, including guarded handlers and resolved buffer views."""

import json
from pathlib import Path

from tapeout import Graph, NodeCall
from tapeout.compile import compile_board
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
from tapeout.ir.refs import EventRef, ExternalRef, OutputRef
from tapeout.registry import (
    MethodSpec,
    NodeSpec,
    PortSpec,
    RegistrySpec,
    load_registry_schema,
)
from tapeout.sort import (
    CutContinuation,
    EventHandler,
    EventId,
    ExecutionGraph,
    NodeId,
    NodeItem,
    PlainNode,
    restrict_to,
)
from tests.emit import REGISTRY_PATH, compile_cpp, dump_registry, frame, plan


def test_cleanup_preserves_marks_between_consecutive_ranges(tmp_path: Path) -> None:
    names = tuple(f"x{i}" for i in range(13))
    main = plan(ExecutionGraph())
    spec = BoardSpec(
        instances={}, externals=dict.fromkeys(names, "F64"), buffers={}, calls={}, events={},
        outputs={}, propagation=main,
        entries={
            "all": Entry(main, names),
            "overlap": Entry(main, ("x10", "x2", "x0")),
            "some": Entry(main, ("x10", "x2", "x9", "x3", "x11")),
            "slow": Entry(main, ("x10", "x2", "x9", "x3", "x11"), slow=True),
        },
    )
    compile_cpp(tmp_path, """
        #include <host.hpp>
        int main() {
            Host h(lookup("board"));
            for (const auto& input : h.api.inputs) h.input(input.name).mark();
            h.run("some");
            h.api.cleanup(h.board);
            for (std::size_t i = 0; i < h.api.inputs.size; ++i) {
                bool cleared = i == 2 || i == 3 || (9 <= i && i <= 11);
                assert(*h.input(h.api.inputs[i].name).flag == !cleared);
            }
            h.input("x2").mark();
            h.input("x3").mark();
            h.run("overlap");
            h.api.cleanup(h.board);
            assert(!*h.input("x0").flag && !*h.input("x2").flag);
            assert(*h.input("x3").flag);
            for (const auto& input : h.api.inputs) h.input(input.name).mark();
            h.run("slow");
            h.api.cleanup(h.board);
            assert(!*h.input("x11").flag && !*h.input("x2").flag);
            assert(*h.input("x0").flag);
        }
    """, board=emit_board(load_registry_schema(REGISTRY_PATH), spec, shared=False))


def test_alert_logs_price_and_samples_counter(tmp_path: Path) -> None:
    tick, reset, price, alert, pulse = map(EventId, range(5))
    inc, set_count, quote, check, log, add, copy, signal, sample = map(NodeId, range(9))
    graph = ExecutionGraph(
        nodes={
            inc: [],
            set_count: [inc],
            quote: [],
            check: [quote],
            log: [check],
            add: [log],
            copy: [add],
            signal: [copy],
            sample: [check, inc, set_count],
        },
        node_types={
            inc: EventHandler(tick),
            set_count: EventHandler(reset),
            quote: EventHandler(price),
            check: PlainNode((alert,)),
            log: EventHandler(alert),
            add: PlainNode(),
            copy: PlainNode(),
            signal: PlainNode((pulse,)),
            sample: EventHandler(alert),
        },
        events={alert: check, pulse: signal},
        external_events={tick, reset, price},
    )
    ticks = frame(tick, inc)
    main = plan(
        graph,
        ticks,
        frame(reset, set_count),
        frame(price, quote, check, frame(alert, log, CutContinuation(), add, copy, signal)),
        frame(alert, sample),
    )
    limit = Ref(OutputRef(0, "output"))
    count = Ref(OutputRef(1, "value"))
    fired = OutputRef(2, "alert")
    last = Ref(OutputRef(3, "last"))
    stored = BufferRef(0)
    total = Ref(stored, 0)
    positive = OutputRef(5, "pulse")
    ticks_in, reset_in, px = ExternalRef("tick"), ExternalRef("reset"), ExternalRef("px")
    spec = BoardSpec(
        instances={
            0: Instance("Constant", {}),
            1: Instance("Counter", {"trigger": Ref(ticks_in), "new_value": Ref(reset_in)}),
            2: Instance("ThresholdAlert", {"threshold": limit, "value": Ref(px)}),
            3: Instance("EventLogger", {"log": Ref(fired)}),
            4: Instance("Add", {"a": last, "b": limit}),
            5: Instance("Pulse", {"input": total}),
            6: Instance("EventLogger", {"log": count}),
        },
        externals={"tick": "Unit", "reset": "F64", "px": "F64"},
        buffers={stored: Buffer("F64", 1)},
        calls={
            inc: Method(1, "on_increment"),
            set_count: Method(1, "on_reset"),
            quote: None,
            check: Method(2, "compute"),
            log: Method(3, "on_log"),
            add: Method(4, "compute"),
            copy: Copy(Ref(OutputRef(4, "output")), total),
            signal: Method(5, "compute"),
            sample: Method(6, "on_log"),
        },
        events={tick: ticks_in, reset: reset_in, price: px, alert: fired, pulse: positive},
        outputs={
            "count": count,
            "plain count": count,
            "last": last,
            "total": total,
            "sample": Ref(OutputRef(6, "last")),
            "price": Ref(OutputRef(2, "output")),
        },
        output_events={"count": ticks_in, "last": fired, "total": positive, "price": px},
        propagation=main,
        entries={
            "all": Entry(main, ("tick", "reset", "px")),
            "ticks only": Entry(plan(restrict_to(graph, {inc}), ticks), ("tick",)),
        },
    )
    files = emit_board(load_registry_schema(REGISTRY_PATH), spec, shared=False, chunks_per_tu=1)
    compile_cpp(tmp_path, r"""
        #include <host.hpp>
        #include <cmath>

        int main() {
            const auto& d = lookup("board");
            auto params = R"([{"node_id":0,"value":{"value":10}},{"node_id":1,"value":4}])";
            Host a(d, params), b(d, params);
            auto tick = a.input("tick"), px = a.input("px"), reset = b.input("reset");
            auto count = a.output("count"), last = a.output("last"), total = a.output("total");
            auto price = a.output("price"), sample = a.output("sample");
            auto plain = a.output("plain count");
            assert(plain.data == count.data && !plain.fired);
            assert(d.outputs[find_name(d.outputs, "count")].is_event);
            assert(!d.outputs[find_name(d.outputs, "plain count")].is_event);
            assert(d.input(a.board, d.inputs.size).data == nullptr);
            assert(d.output(a.board, d.outputs.size).data == nullptr);
            auto missing = d.input(nullptr, 0);
            assert(!missing.data && !missing.flag && !missing.pending);
            assert(!missing.board && !missing.cleanup);
            auto view = d.output(nullptr, 0);
            assert(!view.data && !view.fired);

            // Propagation ignores both guards but skips the handlers and clears the pulse.
            assert(value(count) == 4 && value(last) == 0 && value(total) == 10);
            assert(std::isnan(value(price)) && !*last.fired && !*total.fired);
            *static_cast<double*>(px.data) = 12;
            assert(!*price.fired);
            tick.mark();
            px.mark();
            assert(*price.fired && std::isnan(value(price)) && value(count) == 4);

            a.run("ticks only");
            assert(value(count) == 5 && *count.fired && *price.fired);
            assert(value(last) == 0 && !*last.fired);
            a.run(); // clean up only the tick; price is still marked
            assert(!*count.fired && *price.fired && *last.fired && *total.fired);
            assert(value(last) == 12 && value(total) == 22 && value(sample) == 5);

            *static_cast<double*>(reset.data) = 9;
            reset.mark();
            b.run();
            assert(value(b.output("count")) == 9 && value(b.output("last")) == 0);
            assert(!*b.output("last").fired && value(count) == 5 && *last.fired);

            *static_cast<double*>(px.data) = 8; // only a mark causes cleanup
            assert(*last.fired && *total.fired && *price.fired && value(price) == 12);
            tick.mark();
            assert(!*last.fired && !*total.fired && !*price.fired);
            a.run();
            assert(value(count) == 6 && !*last.fired && value(sample) == 5);
            px.mark();
            a.run();
            assert(value(price) == 8 && *price.fired && !*last.fired);
            assert(value(last) == 12 && value(total) == 22 && value(sample) == 5);
            d.cleanup(a.board);
            assert(!*price.fired);

            *static_cast<double*>(px.data) = 15;
            px.mark();
            a.run();
            assert(value(last) == 15 && value(sample) == 6 && *last.fired);
            d.cleanup(a.board);
            assert(!*last.fired && !*total.fired);
        }
    """, board=files)


def test_deep_event_chain_recovers_after_a_handler_throws(tmp_path: Path) -> None:
    (tmp_path / "relay.hpp").write_text("""\
#pragma once
#include <stdexcept>
#include <tapeout/node.hpp>
struct Relay {
    static void on_x(tapeout::EventIn<double, "x"> x, tapeout::EventOut<double, "y"> y) {
        if (*x == -1) throw std::runtime_error("relay failed");
        if (*x == 0) return;
        *y = *x + 1;
        y.trigger();
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(event, Relay, on_x)>;
};
TAPEOUT_TYPE(Relay, "relay.hpp");
""")
    registry = dump_registry(tmp_path, """\
#include "relay.hpp"
#include <tapeout/registry.hpp>
#include <iostream>
tapeout::Register<Relay> relay{};
int main() { return tapeout::dump_registry(std::cout, std::cerr); }
""")
    g = Graph()
    g.declare_scalar_external("start", "F64")
    event = EventRef(ExternalRef("start"), ExternalRef("start"))
    for _ in range(300):
        relay = g.add_node(NodeCall("Relay", events=(("x", event),)))
        end = OutputRef(relay, "y")
        event = EventRef(end, end)
    g.add_output_ref("end", event, type_name="F64")
    compile_cpp(tmp_path, """
        #include <host.hpp>
        int main() {
            Host host(lookup("board"));
            auto start = host.input("start");
            auto end = host.output("end");
            auto send = [&](double x) {
                *static_cast<double*>(start.data) = x;
                start.mark();
                host.run();
            };
            expect_runtime_error([&] { send(-300); }, "relay failed");
            send(2);
            assert(*end.fired && value(end) == 302);
            send(0);
            assert(!*end.fired && value(end) == 302);
        }
    """, board=compile_board(g, load_registry_schema(registry), shared=False))


def test_values_survive_a_cut_inside_a_conditional_handler(tmp_path: Path) -> None:
    tick = EventId(0)
    outer, local, sample, inner, save, total = map(NodeId, range(6))
    graph = ExecutionGraph(
        nodes={outer: [], local: [outer], sample: [outer], inner: [sample],
               save: [inner], total: [outer, local]},
        node_types={i: EventHandler(tick) if i == sample else PlainNode()
                    for i in (outer, local, sample, inner, save, total)},
        external_events={tick},
    )
    main = plan(graph, NodeItem(outer), NodeItem(local),
                frame(tick, sample, inner, CutContinuation(), save), NodeItem(total))
    x = Ref(ExternalRef("x"))
    twice = Ref(OutputRef(outer, "output"))
    last = Ref(OutputRef(sample, "last"))
    four = Ref(OutputRef(inner, "output"))
    spec = BoardSpec(
        instances={
            outer: Instance("Add", {"a": x, "b": x}),
            local: Instance("Add", {"a": x, "b": twice}),
            sample: Instance("EventLogger", {"log": twice}),
            inner: Instance("Add", {"a": last, "b": twice}),
            save: Instance("Add", {"a": four, "b": four}),
            total: Instance("Add", {"a": twice, "b": Ref(OutputRef(local, "output"))}),
        },
        externals={"x": "F64"}, buffers={}, events={tick: ExternalRef("x")},
        calls={i: Method(i, "on_log" if i == sample else "compute") for i in graph.nodes},
        outputs={
            "inside": Ref(OutputRef(save, "output")),
            "after": Ref(OutputRef(total, "output")),
        },
        entries={"all": Entry(main, ("x",)), "slow": Entry(main, ("x",), slow=True)},
        propagation=main,
    )
    compile_cpp(tmp_path, """
        #include <host.hpp>
        int main() {
            Host host(lookup("board"));
            auto x = host.input("x");
            *static_cast<double*>(x.data) = 2;
            x.mark();
            host.run();
            assert(value(host.output("inside")) == 16 && value(host.output("after")) == 10);
            *static_cast<double*>(x.data) = 3;
            host.run();
            assert(value(host.output("inside")) == 16 && value(host.output("after")) == 15);
            *static_cast<double*>(x.data) = 4;
            host.run("slow");
            assert(value(host.output("inside")) == 16 && value(host.output("after")) == 20);
        }
    """, board=emit_board(load_registry_schema(REGISTRY_PATH), spec, shared=False, chunks_per_tu=1))


def test_throwing_producer_does_not_replay_its_trigger(tmp_path: Path) -> None:
    (tmp_path / "signal.hpp").write_text("""
        #pragma once
        #include <tapeout/node.hpp>
        struct Cell {
            Cell() = default;
            Cell(const Cell&) = delete;
            Cell& operator=(const Cell&) = default;
            explicit Cell(int n) : value(n) {}
            int value;
        };
        template<> struct tapeout::ValueSpec<Cell> {
            static Cell invalid() noexcept { return Cell(-1); }
            static void invalidate(Cell& c) noexcept { c.value = -1; }
            static bool is_valid(const Cell& c) noexcept { return c.value >= 0; }
        };
        struct Signal {
            static void compute(tapeout::In<double, "x"> x,
                                tapeout::EphemeralOut<Cell, "sample"> sample,
                                tapeout::EventOut<double, "edge"> edge) {
                sample.set(Cell(5));
                if (*x > 0) {
                    *edge = *x;
                    edge.trigger();
                    throw 1;
                }
            }
            using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, Signal, compute)>;
        };
    """)
    raw = json.loads(REGISTRY_PATH.read_text())
    raw["types"].append({
        "name": "Cell", "cpp_type": "Cell", "kind": "opaque",
        "cpp_header": "signal.hpp", "copy_assignable": True,
    })
    raw["nodes"].append({
        "name": "Signal", "cpp_type": "Signal", "cpp_header": "signal.hpp",
        "methods": [{"name": "compute", "kind": "compute", "static": True, "ports": [
            {"name": "x", "type": "F64", "kind": "scalar", "access": "read"},
            {"name": "sample", "type": "Cell", "kind": "scalar", "access": "write",
             "ephemeral": True},
            {"name": "edge", "type": "F64", "kind": "event", "access": "write"},
        ]}],
    })
    fire, log = NodeId(0), NodeId(1)
    event = EventId(1)
    graph = ExecutionGraph(
        nodes={fire: [], log: [fire]},
        node_types={fire: PlainNode((event,)), log: EventHandler(event)},
        events={event: fire},
    )
    main = plan(graph, NodeItem(fire), CutContinuation(), frame(event, log))
    edge, cells = OutputRef(0, "edge"), BufferRef(0)
    spec = BoardSpec(
        instances={
            0: Instance("Signal", {"x": Ref(ExternalRef("x"))}),
            1: Instance("EventLogger", {"log": Ref(edge)}),
        },
        externals={"x": "F64"}, buffers={cells: Buffer("Cell", 2)},
        in_place={OutputRef(0, "sample"): Ref(cells, 0)},
        calls={fire: Method(0, "compute"), log: Method(1, "on_log")},
        events={event: edge}, entries={"all": Entry(main, ("x",))}, propagation=main,
        outputs={"last": Ref(OutputRef(1, "last")), "cells": Ref(cells)},
        output_events={"last": edge},
    )
    files = emit_board(load_registry_schema(raw), spec, shared=False, chunks_per_tu=1)
    compile_cpp(tmp_path, """
        #include <host.hpp>
        #include <signal.hpp>
        int main() {
            Host host(lookup("board"));
            auto x = host.input("x");
            auto last = host.output("last");
            auto cells = static_cast<const Cell*>(host.output("cells").data);
            assert(cells[0].value == 5 && cells[1].value == -1);
            *static_cast<double*>(x.data) = 9;
            x.mark();
            expect_runtime_error([&] { host.run(); }, "unknown C++ exception");
            assert(*last.fired);
            *static_cast<double*>(x.data) = -1;
            x.mark();
            assert(!*last.fired);
            host.run();
            assert(value(last) == 0);
        }
    """, board=files)


def test_strided_books_nested_prices_and_in_place_sum(tmp_path: Path) -> None:
    update = EventId(0)
    feed, gather, mid, add = map(NodeId, range(4))
    graph = ExecutionGraph(external_events={update})
    graph.add_node(feed)
    graph.set_node_type(feed, EventHandler(update))
    graph.add_node(gather, [feed])
    graph.add_node(mid, [gather])
    graph.add_node(add, [gather, mid])
    main = plan(graph, frame(update, feed, gather, CutContinuation(), mid, add))
    books, sums = BufferRef(0), BufferRef(1)
    bid = Ref(books, 1, ("bid", "price"))
    result = OutputRef(1, "output")
    source = ExternalRef("feed")
    spec = BoardSpec(
        instances={
            0: Instance("MidPrice", {"bbo": Ref(books, 4)}),
            1: Instance("Add", {"a": bid, "b": Ref(OutputRef(0, "mid"))}),
        },
        externals={"feed": Buffer("BBO", 3)},
        buffers={books: Buffer("BBO", 5), sums: Buffer("F64", 2)},
        calls={
            feed: None,
            gather: Copy(Ref(source, 0), Ref(books, 1), count=2, source_stride=2, target_stride=3),
            mid: Method(0, "compute"),
            add: Method(1, "compute"),
        },
        events={update: source},
        outputs={
            "books": Ref(books), "view": Ref(books), "bid": bid,
            "sums": Ref(sums), "sum": Ref(result),
        },
        in_place={result: Ref(sums, 1)},
        entries={"all": Entry(main, ("feed",))},
        propagation=main,
    )
    files = emit_board(load_registry_schema(REGISTRY_PATH), spec, shared=False)
    compile_cpp(tmp_path, """
        #include <host.hpp>
        #include <nodes/structs.hpp>
        #include <cmath>

        int main() {
            Host host(lookup("board"));
            auto input = host.input("feed");
            auto bid = host.output("bid"), sum = host.output("sum");
            auto books = static_cast<const tapeout_test::BBO*>(host.output("books").data);
            assert(host.output("view").data == books && host.api.outputs[1].count == 5);
            auto sums = static_cast<const double*>(host.output("sums").data);
            assert(host.api.inputs[0].type == "BBO" && host.api.inputs[0].count == 3);
            assert(std::isnan(value(bid)) && std::isnan(value(sum)));
            auto feed = static_cast<tapeout_test::BBO*>(input.data);
            feed[0] = {{7, 1}, {9, 2}};
            feed[1] = {{99, 3}, {101, 4}};
            feed[2] = {{20, 5}, {24, 6}};
            input.mark();
            host.run();
            assert(value(bid) == 7 && books[4].ask.size == 6);
            assert(std::isnan(books[2].bid.price) && std::isnan(sums[0]));
            assert(sums[1] == 29 && sum.data == &sums[1]);
        }
    """, board=files)


def _with_point_writer(tmp_path: Path) -> RegistrySpec:
    (tmp_path / "point.hpp").write_text("""
        #pragma once
        #include <nodes/structs.hpp>

        struct MakePoint {
            static void compute(tapeout::In<double, "x"> x,
                                tapeout::EphemeralOut<tapeout_test::Point2D, "point"> point) {
                point.set({*x, *x + 3});
            }
            using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, MakePoint, compute)>;
        };
    """)
    base = load_registry_schema(REGISTRY_PATH)
    make_point = NodeSpec(
        name="MakePoint",
        cpp_type="MakePoint",
        cpp_header="point.hpp",
        has_state=False,
        methods=(
            MethodSpec(
                name="compute",
                kind="compute",
                is_static=True,
                ports=(
                    PortSpec(name="x", kind="scalar", access="read", type="F64"),
                    PortSpec(
                        name="point",
                        kind="scalar",
                        access="write",
                        type="Point2D",
                        ephemeral=True,
                    ),
                ),
            ),
        ),
    )
    return base.model_copy(update={"nodes": (*base.nodes, make_point)})


def test_cross_type_cuts_local_group_and_held_input(tmp_path: Path) -> None:
    x, y = EventId(0), EventId(1)
    read_x, read_y, point, scale, subtotal, hold, total, bias = map(NodeId, range(8))
    graph = ExecutionGraph(external_events={x, y})
    graph.add_node(read_x)
    graph.set_node_type(read_x, EventHandler(x))
    graph.add_node(read_y)
    graph.set_node_type(read_y, EventHandler(y))
    graph.add_node(point, [read_x])
    graph.add_node(scale, [point])
    graph.add_node(subtotal, [scale, read_x])
    graph.add_node(bias, [read_x])
    graph.add_node(hold, [subtotal, bias])
    graph.add_node(total, [hold, read_y])

    # Bias stays live while the point and subtotal share a second slot.
    main = plan(
        graph,
        frame(x, read_x, bias, point, CutContinuation(), scale, subtotal, CutContinuation(), hold),
        frame(y, read_y),
        NodeItem(total),
    )
    x_only = plan(
        restrict_to(graph, {read_x, point, scale, subtotal, hold, total, bias}),
        frame(x, read_x, bias, point, scale, subtotal, CutContinuation(), hold, total),
    )
    y_only = plan(restrict_to(graph, {read_y, total}), frame(y, read_y, total))
    left, right = ExternalRef("x"), ExternalRef("y")
    spec = BoardSpec(
        instances={
            0: Instance("MakePoint", {"x": Ref(left)}),
            1: Instance("Interleaved", {"input": Ref(OutputRef(0, "point"), fields=("y",))}),
            2: Instance("Add", {"a": Ref(OutputRef(1, "doubled")), "b": Ref(left)}),
            3: Instance("Add", {"a": Ref(OutputRef(2, "output")),
                                "b": Ref(OutputRef(5, "output"))}),
            4: Instance("Add", {"a": Ref(OutputRef(3, "output")), "b": Ref(right)}),
            5: Instance("Add", {"a": Ref(left), "b": Ref(left)}),
        },
        externals={"x": "F64", "y": "F64"},
        buffers={},
        calls={
            read_x: None,
            read_y: None,
            point: Method(0, "compute"),
            scale: Method(1, "compute"),
            subtotal: Method(2, "compute"),
            hold: Method(3, "compute"),
            total: Method(4, "compute"),
            bias: Method(5, "compute"),
        },
        events={x: left, y: right},
        outputs={"total": Ref(OutputRef(4, "output"))},
        propagation=main,
        entries={
            "all": Entry(main, ("x", "y")),
            "x": Entry(x_only, ("x",)),
            "y": Entry(y_only, ("y",)),
        },
    )
    registry = _with_point_writer(tmp_path)
    compile_cpp(tmp_path, """
        #include <host.hpp>
        #include <cmath>
        #include <limits>

        static void write(tapeout::abi::Input input, double x) {
            *static_cast<double*>(input.data) = x;
            input.mark();
        }

        static void exercise(const tapeout::abi::Descriptor& d) {
            Host host(d);
            auto x = host.input("x"), y = host.input("y");
            auto total = host.output("total");
            assert(std::isnan(value(total)));
            write(x, 2);
            write(y, 1);
            host.run();
            assert(value(total) == 17); // 2*(x+3) + x + 2*x + y

            write(y, 5);
            host.run("y"); // hold the previous subtotal plus bias
            assert(value(total) == 21);
            write(x, -1);
            host.run("x"); // local point, subtotal across a cut
            assert(value(total) == 6);
            write(y, 8);
            host.run(); // skip the whole x frame
            assert(value(total) == 9);

            write(x, std::numeric_limits<double>::quiet_NaN());
            host.run();
            assert(std::isnan(value(total)));
            write(x, 4);
            host.run();
            assert(value(total) == 34);
        }

        int main() {
            const auto& a = lookup("dedicated");
            const auto& b = lookup("reused");
            assert(a.scratch_bytes == 0 && b.scratch_bytes > 0);
            // Only compiled groups can reuse the point's slot for a double.
            assert(slow_groups ? b.board_bytes == a.board_bytes : b.board_bytes < a.board_bytes);
            exercise(a);
            exercise(b);
        }
    """,
        dedicated=emit_board(registry, spec, name="dedicated", reuse=False, shared=False),
        reused=emit_board(registry, spec, name="reused", shared=False),
    )
