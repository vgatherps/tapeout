"""Exercise the generated machine-stack, lifetime and constant contracts."""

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
from tapeout.registry import StructuralScalar, load_registry_schema
from tapeout.sort.types import CutContinuation, ExecutionPlan, NodeId, NodeItem, PlainNode
from tests.emit import compile_cpp, dump_registry

_EMPTY = ExecutionPlan((), {}, {}, frozenset())


def test_state_and_output_can_point_into_themselves(tmp_path: Path) -> None:
    (tmp_path / "self.hpp").write_text("""\
#pragma once
#include <tapeout/node.hpp>

struct Cell {
    double value = 1;
    double* current = &value;
    Cell() = default;
    Cell(const Cell& other) : value(other.value) {}
    Cell& operator=(const Cell&) = delete;
};
template<> struct tapeout::ValueSpec<Cell> {
    static Cell invalid() noexcept { return {}; }
    static void invalidate(Cell& c) noexcept { c.value = 0; }
    static bool is_valid(const Cell& c) noexcept { return c.value != 0; }
};
struct Update {
    double value = 1;
    double* current = &value;
    void compute(tapeout::Out<Cell, "cell"> cell, tapeout::Out<double, "state"> state,
                 tapeout::Out<double, "observed"> observed) {
        value = 2;
        *current = 5;
        state.set(value);
        (*cell).value = 3;
        *(*cell).current = 7;
        observed.set((*cell).value);
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, Update, compute)>;
};
TAPEOUT_TYPE(Cell, "self.hpp");
TAPEOUT_TYPE(Update, "self.hpp");
""")
    registry = load_registry_schema(dump_registry(tmp_path, """\
#include "self.hpp"
#include <tapeout/registry.hpp>
#include <iostream>
tapeout::Register<Update> update{};
int main() { return tapeout::dump_registry(std::cout, std::cerr); }
"""))
    key = NodeId(0)
    plan = ExecutionPlan((NodeItem(key),), {key: PlainNode()}, {}, frozenset())
    spec = BoardSpec(
        instances={0: Instance("Update", {})}, externals={}, buffers={}, events={},
        calls={key: Method(0, "compute")}, propagation=plan, entries={"all": Entry(plan, ())},
        outputs={name: Ref(OutputRef(0, name)) for name in ("state", "observed")},
    )
    compile_cpp(tmp_path, """\
#include <host.hpp>
int main() {
    Host h(lookup("board"));
    h.run();
    assert(value(h.output("state")) == 5);
    assert(value(h.output("observed")) == 7);
}
""", optimization="-O3", board=emit_board(registry, spec, shared=False))


def test_out_of_line_ephemeral_chain_on_small_stack(tmp_path: Path) -> None:
    # The initialization outputs alone need 640 KB. Runtime stack use depends
    # on the largest scheduled chunk, not the number of continuations.
    (tmp_path / "step.hpp").write_text("""\
#pragma once
#include <tapeout/node.hpp>
struct Payload { int step; int padding[31]; };
static_assert(sizeof(Payload) == 128);
template<> struct tapeout::ValueSpec<Payload> {
    static Payload invalid() noexcept { return {}; }
    static void invalidate(Payload& p) noexcept { p = {}; }
    static bool is_valid(const Payload& p) noexcept { return p.step > 0; }
};
struct Step {
    static inline int constructed = 0, calls = 0, fail_at = 0;
    Step() { ++constructed; }
    static void compute(tapeout::EphemeralOut<Payload, "output">);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, Step, compute)>;
};
""")
    registry = load_registry_schema({
        "schema_version": 2,
        "types": [{"name": "Payload", "cpp_type": "Payload", "cpp_header": "step.hpp",
                   "kind": "opaque", "copy_assignable": True}],
        "nodes": [{
            "name": "Step", "cpp_type": "::Step", "cpp_header": "step.hpp",
            "methods": [{"name": "compute", "kind": "compute", "static": True, "ports": [
                {"name": "output", "type": "Payload", "access": "write", "kind": "scalar",
                 "ephemeral": True},
            ]}],
        }],
    })
    ids = list(map(NodeId, range(5001)))
    nodes = {i: PlainNode() for i in ids}

    def schedule(width: int) -> ExecutionPlan:
        items: list[NodeItem | CutContinuation] = []
        for i in ids:
            if i and i % width == 0:
                items.append(CutContinuation())
            items.append(NodeItem(i))
        return ExecutionPlan(tuple(items), nodes, {}, frozenset())

    deep = schedule(1)
    spec = BoardSpec(
        instances={i: Instance("Step", {}) for i in ids}, externals={}, buffers={}, events={},
        calls={i: Method(i, "compute") for i in ids},
        outputs={"last": Ref(OutputRef(ids[-1], "output"))},
        entries={"deep": Entry(deep, ()), "wide": Entry(schedule(51), ())}, propagation=deep,
    )
    files = emit_board(registry, spec, shared=False, chunks_per_tu=2501)
    files["probe.cpp"] = """\
#include <step.hpp>
void Step::compute(tapeout::EphemeralOut<Payload, "output"> out) {
    if (++calls == fail_at) throw 1;
    out.set(Payload{calls, {}});
}
"""
    compile_cpp(tmp_path, """\
#include <host.hpp>
#include <pthread.h>
#include <step.hpp>
void* run(void*) {
    Host b(lookup("board"));
    assert(b.api.scratch_bytes == 0);
    assert(b.api.board_bytes < 2 * sizeof(Payload));
    assert(Step::constructed == 5001);
    auto last = static_cast<const Payload*>(b.output("last").data);
    assert(last->step == 5001);
    for (auto group : {"deep", "wide"}) {
        const int before = last->step;
        Step::fail_at = before + 2502;
        expect_runtime_error([&] { b.run(group); }, "unknown C++ exception");
        assert(Step::calls == Step::fail_at && last->step == before);
        b.run(group);
        assert(last->step == Step::fail_at + 5001);
    }
    return nullptr;
}
int main() {
    pthread_attr_t attr;
    pthread_t thread;
    assert(pthread_attr_init(&attr) == 0);
    assert(pthread_attr_setstacksize(&attr, 256 * 1024) == 0);
    assert(pthread_create(&thread, &attr, run, nullptr) == 0);
    assert(pthread_attr_destroy(&attr) == 0);
    assert(pthread_join(thread, nullptr) == 0);
}
""", board=files)


def test_disjoint_large_values_do_not_inflate_both_live_doubles(tmp_path: Path) -> None:
    (tmp_path / "sizes.hpp").write_text("""\
#pragma once
#include <tapeout/node.hpp>
struct alignas(64) Block {
    double data[512];
    // A mutable lvalue would select this over the implicit trivial const copy.
    template <class T> Block& operator=(T&) = delete;
};
template<> struct tapeout::ValueSpec<Block> {
    static Block invalid() noexcept { return {}; }
    static void invalidate(Block& b) noexcept { b = {}; }
    static bool is_valid(const Block& b) noexcept { return b.data[0] != 0; }
};
using Input = tapeout::In<double, "x">;
struct Wide {
    static void compute(Input x, tapeout::EphemeralOut<Block, "block"> block) {
        block.set(Block{{*x + 1}});
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, Wide, compute)>;
};
struct Pair {
    static void compute(Input x, tapeout::EphemeralOut<double, "a"> a,
                        tapeout::EphemeralOut<double, "b"> b) {
        a.set(*x + 2);
        b.set(*x + 3);
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, Pair, compute)>;
};
""")
    registry = load_registry_schema({
        "schema_version": 2,
        "types": [
            {"name": "Block", "cpp_type": "Block", "cpp_header": "sizes.hpp",
             "kind": "opaque", "copy_assignable": True},
            {"name": "F64", "cpp_type": "double", "cpp_header": "tapeout/value.hpp",
             "kind": "builtin", "copy_assignable": True},
        ],
        "nodes": [{
            "name": node, "cpp_type": node, "cpp_header": "sizes.hpp",
            "methods": [{"kind": "compute", "name": "compute", "static": True, "ports": [
                {"name": "x", "type": "F64", "access": "read", "kind": "scalar"},
                *({"name": name, "type": t, "access": "write", "kind": "scalar", "ephemeral": True}
                  for name in names),
            ]}],
        } for node, t, names in [("Wide", "Block", ["block"]), ("Pair", "F64", ["a", "b"])]],
    })
    x = Ref(ExternalRef("x"))
    blocks, pair, gathered = BufferRef(0), BufferRef(1), BufferRef(2)
    a, b = Ref(OutputRef(1, "a")), Ref(OutputRef(1, "b"))
    first, save_first, split, save_b, last, save_last, save_a = map(NodeId, range(7))
    # The first block dies before a and b start. The last starts after b dies,
    # while a is still needed. Mixed slots would reserve two 4 KiB blocks.
    calls: dict[NodeId, Method | Copy | None] = {
        first: Method(0, "compute"),
        save_first: Copy(Ref(OutputRef(0, "block")), Ref(blocks, 0)),
        split: Method(1, "compute"),
        save_b: Copy(b, Ref(pair, 1)),
        last: Method(2, "compute"),
        save_last: Copy(Ref(OutputRef(2, "block")), Ref(blocks, 1)),
        save_a: Copy(a, Ref(pair, 0)),
        NodeId(7): Copy(Ref(blocks, 0), Ref(gathered, 0), count=2, target_stride=2),
    }
    plan = ExecutionPlan(
        (NodeItem(first), CutContinuation(), NodeItem(save_first), NodeItem(split),
         CutContinuation(), NodeItem(save_b), NodeItem(last), CutContinuation(),
         NodeItem(save_last), NodeItem(save_a), NodeItem(NodeId(7))),
        {i: PlainNode() for i in calls}, {}, frozenset(),
    )
    spec = BoardSpec(
        instances={0: Instance("Wide", {"x": x}), 1: Instance("Pair", {"x": x}),
                   2: Instance("Wide", {"x": a})},
        externals={"x": "F64"},
        buffers={blocks: Buffer("Block", 2), pair: Buffer("F64", 2), gathered: Buffer("Block", 3)},
        calls=calls, events={}, outputs={"blocks": Ref(blocks), "pair": Ref(pair),
                                        "gathered": Ref(gathered)},
        entries={"all": Entry(plan, ("x",))}, propagation=plan,
    )
    compile_cpp(tmp_path, """\
#include <host.hpp>
#include <sizes.hpp>
int main() {
    Host b(lookup("board"));
    assert(b.api.scratch_bytes == sizeof(Block) + alignof(Block));
    auto x = b.input("x");
    auto blocks = static_cast<const Block*>(b.output("blocks").data);
    auto pair = static_cast<const double*>(b.output("pair").data);
    auto gathered = static_cast<const Block*>(b.output("gathered").data);
    for (double v : {1., -4.}) {
        *static_cast<double*>(x.data) = v;
        x.mark();
        b.run();
        assert(blocks[0].data[0] == v + 1 && blocks[1].data[0] == v + 3);
        assert(gathered[0].data[0] == v + 1 && gathered[2].data[0] == v + 3);
        assert(pair[0] == v + 2 && pair[1] == v + 3);
    }
}
""", board=emit_board(registry, spec, shared=False, chunks_per_tu=1))


def test_throw_destroys_only_live_states_then_buffer_in_reverse(tmp_path: Path) -> None:
    (tmp_path / "tracked.hpp").write_text("""\
#pragma once
#include <tapeout/node.hpp>
#include <cassert>
struct Tracked {
    static inline int live = 0, attempts = 0;
    int id;
    explicit Tracked(int i) : id(i) {}
    Tracked(Tracked&&) = delete;
    ~Tracked() { assert(id == --live); }
    static Tracked init() {
        if (++attempts == 3) throw 1;
        return Tracked(live++);
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, Tracked, init)>;
};
struct Element : Tracked { using Tracked::Tracked; };
template<> struct tapeout::ValueSpec<Element> {
    static Element invalid() noexcept { return Element(Tracked::live++); }
    static void invalidate(Element&) noexcept {}
    static bool is_valid(const Element&) noexcept { return false; }
};
""")
    registry = load_registry_schema({
        "schema_version": 2,
        "types": [{"name": "Element", "cpp_type": "Element", "cpp_header": "tracked.hpp",
                   "kind": "opaque", "copy_assignable": False}],
        "nodes": [{
            "name": "Tracked", "cpp_type": "Tracked", "cpp_header": "tracked.hpp",
            "has_state": True,
            "methods": [{"kind": "init", "name": "init", "static": True, "ports": []}],
        }],
    })
    spec = BoardSpec(
        instances={i: Instance("Tracked", {}) for i in (8, 2, 17, 4)},
        externals={"input": Buffer("Element", 3)}, buffers={}, calls={}, events={}, outputs={},
        entries={"all": Entry(_EMPTY, ("input",))}, propagation=_EMPTY,
    )
    compile_cpp(tmp_path, """\
#include <host.hpp>
#include <tracked.hpp>
int main() {
    expect_runtime_error([] { lookup("board").create("[]"); }, "unknown C++ exception");
    assert(Tracked::attempts == 3 && Tracked::live == 0);
}
""", board=emit_board(registry, spec, shared=False))


def test_runtime_and_structural_float_constants(tmp_path: Path) -> None:
    registry = dump_registry(tmp_path, """\
#include <tapeout/constant.hpp>
#include <tapeout/registry.hpp>
#include <iostream>

static const tapeout::RegisterFamily<tapeout::ConstantF32> const_f32{};
static const tapeout::RegisterFamily<tapeout::ConstantF64> const_f64{};
static const tapeout::Register<tapeout::RuntimeConstantF32> f32{};
static const tapeout::Register<tapeout::RuntimeConstantF64> f64{};

int main() { return tapeout::dump_registry(std::cout, std::cerr); }
""")
    spec = BoardSpec(
        instances={
            2: Instance("ConstantF32", {}, {"value": StructuralScalar("f32", -0.0)}),
            3: Instance("ConstantF64", {}, {"value": StructuralScalar("f64", 0.0)}),
            7: Instance("RuntimeConstantF32", {}),
            9: Instance("RuntimeConstantF64", {}),
        },
        externals={}, buffers={}, calls={}, events={},
        outputs={str(i): Ref(OutputRef(i, "output")) for i in (2, 3, 7, 9)},
        entries={"all": Entry(_EMPTY, ())}, propagation=_EMPTY,
    )
    compile_cpp(tmp_path, """\
#include <host.hpp>
#include <cmath>
int main() {
    Host a(lookup("board"), R"([{"node_id":9,"value":4},{"node_id":7,"value":7}])");
    Host b(lookup("board"), R"([{"node_id":7,"value":2},{"node_id":9,"value":9}])");
    a.run();
    const float negative = *static_cast<const float*>(a.output("2").data);
    const double positive = value(b.output("3"));
    assert(negative == 0 && std::signbit(negative));
    assert(positive == 0 && !std::signbit(positive));
    assert(a.output("2").data == b.output("2").data);
    assert(*static_cast<const float*>(a.output("7").data) == 7 && value(a.output("9")) == 4);
    assert(*static_cast<const float*>(b.output("7").data) == 2 && value(b.output("9")) == 9);
}
""", board=emit_board(load_registry_schema(registry), spec, shared=False))
