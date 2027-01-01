"""Exercise construction and initialization order through the host ABI."""

from pathlib import Path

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
from tapeout.registry import load_registry_schema
from tapeout.sort.types import ExecutionPlan, NodeId, NodeItem, PlainNode
from tests.emit import compile_cpp


def _schedule(*calls: NodeId) -> ExecutionPlan:
    return ExecutionPlan(
        root=tuple(NodeItem(call) for call in calls),
        node_types={call: PlainNode() for call in calls},
        events={},
        external_events=frozenset(),
    )


def test_repeated_empty_initializers_do_not_grow_board(tmp_path: Path) -> None:
    (tmp_path / "tick.hpp").write_text("""\
#pragma once
#include <tapeout/node.hpp>
struct Tick {
    static inline int count = 0;
    [[nodiscard]] static Tick init() { ++count; return {}; }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, Tick, init)>;
};
""")
    registry = load_registry_schema({
        "schema_version": 2,
        "types": [],
        "nodes": [{
            "name": "Tick",
            "cpp_type": "Tick",
            "cpp_header": "tick.hpp",
            "methods": [{"kind": "init", "name": "init", "static": True, "ports": []}],
        }],
    })

    def ticks(name: str, count: int) -> dict[str, str]:
        spec = BoardSpec(
            instances={i: Instance("Tick", {}) for i in range(count)},
            externals={}, buffers={}, calls={}, events={}, outputs={},
            entries={"all": Entry(_schedule(), ())}, propagation=_schedule(),
        )
        return emit_board(registry, spec, name=name, shared=False)

    compile_cpp(tmp_path, """\
#include <host.hpp>
#include <tick.hpp>
int main() {
    assert(tapeout_boards_v4.size == 2);
    assert(lookup("single").board_bytes == lookup("many").board_bytes);
    Host many(lookup("many"));
    assert(Tick::count == 100);
    many.run();
    assert(Tick::count == 100);
    Host single(lookup("single"));
    assert(Tick::count == 101);
}
""", single=ticks("single", 1), many=ticks("many", 100))


def test_external_buffer_uses_invalid_factory_from_public_header(tmp_path: Path) -> None:
    (tmp_path / "board_layout.hpp").write_text("""\
#pragma once
#include <tapeout/node.hpp>
struct alignas(64) Price {
    explicit Price(int n) : value(n) {}
    Price(const Price&) = delete;
    Price& operator=(const Price&) = delete;
    int value;
};
template<> struct tapeout::ValueSpec<Price> {
    static Price invalid() noexcept { return Price(-1); }
    static void invalidate(Price& p) noexcept { p.value = -1; }
    static bool is_valid(const Price& p) noexcept { return p.value >= 0; }
};
""")
    registry = load_registry_schema({
        "schema_version": 2,
        "types": [{
            "name": "Price", "cpp_type": "Price", "cpp_header": "board_layout.hpp",
            "kind": "opaque", "copy_assignable": False,
        }],
        "nodes": [],
    })
    name = "prices\n#error not a directive"
    prices = ExternalRef(name)
    spec = BoardSpec(
        instances={}, externals={name: Buffer("Price", 100 * 100)}, buffers={}, calls={}, events={},
        outputs={"prices": Ref(prices)}, entries={"all": Entry(_schedule(), (name,))},
        propagation=_schedule(),
    )
    compile_cpp(tmp_path, r"""
#include <host.hpp>
#include <board_layout.hpp>
#include <cstdint>
#include <typeinfo>
int main() {
    Host host(lookup("board"));
    auto input = host.input("prices\n#error not a directive");
    auto prices = static_cast<const Price*>(host.output("prices").data);
    assert(host.api.inputs[0].count == 10000 && host.api.outputs[0].count == 10000);
    assert(host.api.outputs[0].type == "Price");
    assert(host.api.outputs[0].cpp_type == typeid(Price).name());
    assert(reinterpret_cast<std::uintptr_t>(prices) % alignof(Price) == 0);
    assert(input.data == prices);
    for (int i = 0; i < 10000; ++i) assert(prices[i].value == -1);
    static_cast<Price*>(input.data)[9999].value = 42;
    assert(prices[9999].value == 42);
}
""", board=emit_board(registry, spec, shared=False))


def test_immovable_state_captures_ordered_init_copies_before_propagation(tmp_path: Path) -> None:
    (tmp_path / "nodes.hpp").write_text("""\
#pragma once
#include <tapeout/node.hpp>
using Output = tapeout::Out<double, "value">;
struct Zero {
    double x;
    void compute(Output out) { out.set(x); }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, Zero, compute)>;
};
struct Params { double bias; };
struct Board {
    const double saved;
    explicit Board(double v) : saved(v) {}
    Board(const Board&) = delete;
    Board(Board&&) = delete;
    static Board init(tapeout::In<double, "input"> input,
                      tapeout::Param<Params, "config"> config) {
        return Board(*input + config->bias);
    }
    void compute(Output out) const { out.set(saved); }
    void compute(Output out) { out.set(-1); } // not registered
    using Selected = void (Board::*)(Output) const;
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, Board, init),
        TAPEOUT_OVERLOAD(compute, Board, compute, Selected)>;
};
""")
    (tmp_path / "seed.hpp").write_text("""\
#pragma once
#include <tapeout/node.hpp>
using Start = double;
struct Seed {
    using Output = tapeout::Out<double, "value">;
    static Seed init(tapeout::Param<Start, "start"> start, Output out) {
        out.set(*start);
        return {};
    }
    static void compute(Output out) { out.set(42); }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, Seed, init),
                                             TAPEOUT_METHOD(compute, Seed, compute)>;
};
""")
    output = {"name": "value", "kind": "scalar", "type": "F64", "access": "write"}
    compute = {"kind": "compute", "name": "compute", "static": False, "ports": [output]}
    registry = load_registry_schema({
        "schema_version": 2,
        "types": [{"name": "F64", "cpp_type": "double", "cpp_header": "tapeout/value.hpp",
                   "kind": "builtin", "copy_assignable": True}],
        "nodes": [
            {
                "name": "Zero", "cpp_type": "Zero", "cpp_header": "nodes.hpp",
                "has_state": True, "methods": [compute],
            },
            {
                "name": "Seed", "cpp_type": "Seed", "cpp_header": "seed.hpp",
                "params": {"cpp_type": "Start", "type": "f64"},
                "methods": [
                    {"kind": "init", "name": "init", "static": True, "ports": [
                        {"name": "start", "kind": "param", "type": "f64", "access": "read"},
                        output,
                    ]},
                    {**compute, "static": True},
                ],
            },
            {
                "name": "Board", "cpp_type": "Board", "cpp_header": "nodes.hpp",
                "has_state": True,
                "params": {
                    "cpp_type": "Params", "cpp_header": "nodes.hpp", "type": "struct",
                    "fields": [{"name": "bias", "type": "f64", "cpp_type": "double"}],
                },
                "methods": [
                    {"kind": "init", "name": "init", "static": True, "ports": [
                        {"name": "input", "kind": "scalar", "type": "F64", "access": "read"},
                        {"name": "config", "kind": "param", "type": "struct", "access": "read"},
                    ]},
                    compute,
                ],
            },
        ],
    })
    zero, seed, first, second, saved, unwritten = map(NodeId, range(6))
    a, b = BufferRef(0), BufferRef(1)
    spec = BoardSpec(
        instances={
            0: Instance("Zero", {}),
            9: Instance("Seed", {}),
            2: Instance("Board", {"input": Ref(b, 0)}),
            3: Instance("Board", {"input": Ref(a, 0)}),
        },
        externals={},
        buffers={a: Buffer("F64", 2), b: Buffer("F64", 1)},
        calls={
            zero: Method(0, "compute"),
            seed: Method(9, "compute"),
            first: Copy(Ref(OutputRef(9, "value")), Ref(a, 1)),
            second: Copy(Ref(a, 1), Ref(b, 0)),
            saved: Method(2, "compute"),
            unwritten: Method(3, "compute"),
        },
        init_copies={2: (first, second)},
        events={},
        outputs={
            "saved": Ref(OutputRef(2, "value")),
            "unwritten": Ref(OutputRef(3, "value")),
            "now": Ref(b, 0),
            "zero": Ref(OutputRef(0, "value")),
        },
        entries={"all": Entry(_schedule(), ())},
        propagation=_schedule(zero, seed, first, second, saved, unwritten),
    )
    compile_cpp(tmp_path, r"""
#include <host.hpp>
#include <cmath>
int main() {
    const auto& d = lookup("board");
    Host a(d, R"([{"node_id":9,"value":10},{"node_id":2,"value":{"bias":3}},
                   {"node_id":3,"value":{"bias":1}}])");
    Host b(d, R"([{"node_id":9,"value":2},{"node_id":2,"value":{"bias":-1}},
                   {"node_id":3,"value":{"bias":1}}])");
    Host c(d, R"([{"node_id":9,"value":"NaN"},{"node_id":2,"value":{"bias":-1}},
                   {"node_id":3,"value":{"bias":1}}])");
    assert(std::isnan(value(c.output("saved"))));
    assert(std::isnan(value(a.output("unwritten"))));
    auto saved = a.output("saved");
    assert(value(saved) == 13 && value(b.output("saved")) == 1);
    assert(value(a.output("now")) == 42 && value(a.output("zero")) == 0);
    a.run();
    assert(value(saved) == 13 && value(b.output("saved")) == 1);
}
""", board=emit_board(registry, spec, shared=False))
