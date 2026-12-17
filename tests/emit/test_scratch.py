"""Compare dedicated and reused storage across entry changes on the same boards."""

import json
from pathlib import Path

from tapeout.emit import BoardSpec, Entry, Instance, Method, Ref, emit_board
from tapeout.ir.refs import ExternalRef, OutputRef
from tapeout.registry import RegistrySpec, load_registry_schema
from tapeout.sort import (
    CutContinuation,
    EventHandler,
    EventId,
    ExecutionGraph,
    NodeId,
    NodeItem,
    restrict_to,
)
from tests.emit import REGISTRY_PATH, compile_cpp, frame, plan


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
    registry = json.loads(REGISTRY_PATH.read_text())
    registry["nodes"].append({
        "name": "MakePoint",
        "cpp_type": "MakePoint",
        "cpp_header": "point.hpp",
        "has_state": False,
        "methods": [{
            "name": "compute",
            "kind": "compute",
            "static": True,
            "ports": [
                {"name": "x", "kind": "scalar", "access": "read", "type": "F64"},
                {"name": "point", "kind": "scalar", "access": "write", "type": "Point2D",
                 "ephemeral": True},
            ],
        }],
    })
    return load_registry_schema(registry)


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
            assert(b.board_bytes < a.board_bytes);
            exercise(a);
            exercise(b);
        }
    """,
        dedicated=emit_board(registry, spec, name="dedicated", reuse=False, shared=False),
        reused=emit_board(registry, spec, name="reused", shared=False),
    )
