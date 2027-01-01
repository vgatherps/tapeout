"""Host configuration is validated before constructing any node."""

from pathlib import Path

from tapeout.compile import compile_board, export_params_json
from tapeout.emit import BoardSpec, Entry, Instance, Ref, emit_board
from tapeout.ir import Graph, OutputRef
from tapeout.prep import load_graph_json, load_registry
from tapeout.registry import StructuralScalar, load_registry_schema
from tapeout.sort.types import ExecutionPlan
from tests.emit import compile_cpp, dump_registry
from tests.prep.builders import BASIC_REGISTRY_PATH, import_generated_basic_module


def test_independent_parameters_on_one_compiled_board(tmp_path: Path) -> None:
    m = import_generated_basic_module(tmp_path)
    registry = load_registry(BASIC_REGISTRY_PATH)

    def configured(left: float, right: float) -> Graph:
        with Graph() as graph:
            a = m.Constant(m.ConstantInit(value=left)).unique_name("left")
            m.Constant(m.ConstantInit(value=-1)).unique_name("removed")
            b = m.Constant(m.ConstantInit(value=right)).unique_name("right")
            graph.add_output("a", a)
            graph.add_output("b", b)
        return graph

    default = configured(5, 5)
    changed = load_graph_json(configured(7, 11).to_json())
    compile_cpp(
        tmp_path,
        f"""
        #include <host.hpp>
        #include <cassert>
        #include <string_view>
        int main() {{
            const auto& d = *tapeout_boards_v4[0];
            assert(!d.group(nullptr, 0).run);
            auto check = [&](std::string_view json, double a, double b) {{
                Host board(d, json);
                assert(!d.group(board.board, d.groups.size).run);
                assert(value(board.output("a")) == a);
                assert(value(board.output("b")) == b);
            }};
            check(R"({export_params_json(default)})", 5, 5);
            check(R"({export_params_json(changed)})", 7, 11);
        }}
        """,
        board=compile_board(default, registry, shared=False),
    )


def test_create_preserves_long_initializer_error(tmp_path: Path) -> None:
    (tmp_path / "failing.hpp").write_text("""\
#pragma once
#include <tapeout/node.hpp>
#include <stdexcept>
#include <string>
struct Failing {
    static Failing init() { throw std::logic_error(std::string(1024, 'x') + " end"); }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, Failing, init)>;
};
""")
    registry = load_registry_schema({
        "schema_version": 2,
        "types": [],
        "nodes": [{
            "name": "Failing", "cpp_type": "Failing", "cpp_header": "failing.hpp",
            "methods": [{"kind": "init", "name": "init", "static": True, "ports": []}],
        }],
    })
    empty = ExecutionPlan((), {}, {}, frozenset())
    spec = BoardSpec(
        instances={0: Instance("Failing", {})},
        externals={}, buffers={}, events={}, calls={}, outputs={},
        propagation=empty, entries={"all": Entry(empty, ())},
    )
    compile_cpp(tmp_path, """\
#include <host.hpp>
#include <string>
int main() {
    const auto& d = lookup("board");
    expect_runtime_error([&] { Host{d}; }, std::string(1024, 'x') + " end");
}
""", board=emit_board(registry, spec, shared=False))


def test_sparse_configuration_and_explicit_selectors(tmp_path: Path) -> None:
    (tmp_path / "config.hpp").write_text("""\
#pragma once
#include <cstdint>
#include <string>
#include <tapeout/type.hpp>
struct Config {
    std::int64_t low;
    std::uint64_t high;
    bool enabled;
    std::string label;
    float scale = std::stof(label); // must not run when JSON supplies the field
    float bias;
};
TAPEOUT_TYPE(Config, "config.hpp");
""")
    (tmp_path / "configured.hpp").write_text("""\
#pragma once
#include <tapeout/node.hpp>
struct Config;
struct Configured {
    inline static int calls = 0;
    static Configured init(tapeout::Param<Config, "config">, tapeout::Out<double, "out">);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, Configured, init)>;
};
TAPEOUT_TYPE(Configured, "configured.hpp");
""")
    node = """\
#include "configured.hpp"
#include "config.hpp"
Configured Configured::init(tapeout::Param<Config, "config"> p, tapeout::Out<double, "out"> out) {
    ++calls;
    if (p->low == INT64_MIN && p->high == UINT64_MAX && p->enabled && p->label == "abc")
        out.set(p->scale - p->bias);
    return {};
}
"""
    registry = dump_registry(tmp_path, node + """
#include <nodes/basic.hpp>
#include <tapeout/constant.hpp>
#include <tapeout/registry.hpp>
#include <iostream>

static const tapeout::Register<Configured> configured{};
static const tapeout::Register<tapeout_test::Constant> constant{};
static const tapeout::RegisterFamily<tapeout::ConstantF64> fixed{};

int main() { return tapeout::dump_registry(std::cout, std::cerr); }
""")
    empty = ExecutionPlan((), {}, {}, frozenset())
    spec = BoardSpec(
        instances={
            9: Instance("Configured", {}),
            38: Instance("Constant", {}),
            51: Instance("ConstantF64", {}, {"value": StructuralScalar("f64", 2.0)}),
        },
        externals={},
        buffers={},
        events={},
        calls={},
        propagation=empty,
        outputs={"scale": Ref(OutputRef(9, "out")), "quantity": Ref(OutputRef(38, "output"))},
        entries={"all": Entry(empty, ())},
        unique_names={"9": 38, "old": 65},
        dead_params=frozenset({65}),
    )
    bundle = emit_board(load_registry_schema(registry), spec, shared=False)
    assert "TAPEOUT_INIT Board* create_board(" in bundle["create.cpp"]
    assert "TAPEOUT_INIT static void load_params_0(" in bundle["create.cpp"]
    bundle["configured.cpp"] = node
    compile_cpp(
        tmp_path,
        r"""
        #include <host.hpp>
        #include <tapeout/detail/params.hpp>
        #include <configured.hpp>
        #include <cassert>
        #include <cmath>
        #include <string>
        #include <string_view>
        #include <type_traits>
        static_assert(!std::is_copy_constructible_v<tapeout::detail::Parameters>);
        static_assert(!std::is_copy_assignable_v<tapeout::detail::Parameters>);
        static_assert(!std::is_move_constructible_v<tapeout::detail::Parameters>);
        static_assert(!std::is_move_assignable_v<tapeout::detail::Parameters>);
        int main() {
            const auto& d = *tapeout_boards_v4[0];
            const std::string cfg = R"({"node_id":9,"value":{"low":-9223372036854775808,)"
                R"("high":18446744073709551615,"enabled":true,"label":"abc","bias":1,"scale":1.25}})";
            const std::string qty = R"({"unique_name":"9","value":{"value":"-Infinity"}})";
            {
                Host b(d, "[" + qty + "," + cfg + R"(,{"unique_name":"old","value":null}])");
                assert(Configured::calls == 1);
                assert(value(b.output("scale")) == 0.25);
                assert(value(b.output("quantity")) == -INFINITY);
            }
            auto reject = [&](std::string_view json, std::string_view reason) {
                char* error = nullptr;
                auto* board = d.create(json.data(), json.size(), &error);
                assert(!board && std::string_view(error).find(reason) != std::string_view::npos);
                d.free_error(error);
                assert(Configured::calls == 1);
            };
            const auto both = "[" + cfg + "," + qty;
            reject({}, "invalid parameter JSON");
            reject("[]", "missing parameter for node 9");
            reject("[" + cfg + "]", "missing parameter \"9\" (node 38)");
            reject("{}", "expected parameter array");
            reject(both + R"(,{"node_id":38,"value":1}])", "duplicate parameter for node 38");
            reject(both + R"(,{"node_id":51,"value":2}])", "unexpected parameter for node 51");
            reject(both + R"(,{"node_id":5,"value":0}])", "unexpected parameter for node 5");
            reject(both + R"(,{"node_id":65,"node_id":65,"value":0}])",
                   "duplicate parameter field");
            reject(both + R"(,{"node_id":65,"unique_name":"old","value":0}])",
                   "one parameter selector");
            reject(both + R"(,{"node_id":65.0,"value":0}])", "node_id: expected an integer");
            reject(both + R"(,{"unique_name":"unknown","value":0}])", "unknown parameter name");
            reject(both + "]" + std::string("\0garbage", 8), "invalid parameter JSON");
            auto invalid = [&](std::string key, std::string replacement, const char* reason) {
                auto json = both + "]";
                json.replace(json.find(key), key.size(), replacement);
                reject(json, reason);
            };
            invalid("-9223372036854775808", "9223372036854775808", "node 9.low");
            invalid("18446744073709551615", "18446744073709551616", "node 9.high");
            invalid("18446744073709551615", "-1", "node 9.high");
            invalid("true", "1", "node 9.enabled");
            invalid("\"abc\"", "false", "node 9.label");
            invalid("1.25", "1e39", "node 9.scale: number out of range");
            invalid("1.25", "16777217",
                    "node 9.scale: 16777217 cannot be represented exactly as f32");
            invalid("1.25", "-16777217",
                    "node 9.scale: -16777217 cannot be represented exactly as f32");
            invalid("1.25", "true", "node 9.scale: expected a number");
            invalid("1.25", "1,\"scale\":2", "duplicate parameter field: scale");
            invalid("scale", "unexpected", "node 9: unknown field unexpected");
            invalid("-Infinity", "inf", "9.value");
            invalid("\"-Infinity\"", "9007199254740993",
                    "9.value: 9007199254740993 cannot be represented exactly as f64");
            invalid("\"-Infinity\"", "-9007199254740993",
                    "9.value: -9007199254740993 cannot be represented exactly as f64");
            // Raw JSON integers outside [INT64_MIN, UINT64_MAX] must never silently round.
            invalid("\"-Infinity\"", "18446744073709551617",
                    "9.value: 18446744073709551617 cannot be represented exactly as f64");
            invalid("\"-Infinity\"", "-9223372036854775809",
                    "9.value: -9223372036854775809 cannot be represented exactly as f64");
            invalid("1.25", "18446744073709551617",
                    "node 9.scale: 18446744073709551617 cannot be represented exactly as f32");
            invalid("1.25", "-9223372036854775809",
                    "node 9.scale: -9223372036854775809 cannot be represented exactly as f32");
            // Exact power of two 2^128 overflows float max (2^128 - 2^104).
            invalid("1.25", "340282366920938463463374607431768211456",
                    "node 9.scale: number out of range");
            {
                auto exact = both + "]";
                exact.replace(exact.find("\"bias\":1"), 8, "\"bias\":2");
                exact.replace(exact.find("1.25"), 4, "16777218");
                exact.replace(exact.find("\"-Infinity\""), 11, "9007199254740994");
                Host ok(d, exact);
                assert(Configured::calls == 2);
                assert(value(ok.output("scale")) == 16777216.0);
                assert(value(ok.output("quantity")) == 9007199254740994.0);
            }
            {
                // Exact powers of two outside int64/uint64 range are accepted controls.
                auto pow2 = both + "]";
                pow2.replace(pow2.find("\"bias\":1"), 8, "\"bias\":0");
                pow2.replace(pow2.find("1.25"), 4, "170141183460469231731687303715884105728");
                pow2.replace(pow2.find("\"-Infinity\""), 11, "-18446744073709551616");
                Host ok(d, pow2);
                assert(Configured::calls == 3);
                assert(value(ok.output("scale")) == static_cast<double>(std::ldexp(1.0f, 127)));
                assert(value(ok.output("quantity")) == -std::ldexp(1.0, 64));
            }
            {
                auto pow2_pos = both + "]";
                pow2_pos.replace(pow2_pos.find("\"bias\":1"), 8, "\"bias\":0");
                pow2_pos.replace(pow2_pos.find("1.25"), 4, "18446744073709551616");
                pow2_pos.replace(pow2_pos.find("\"-Infinity\""), 11, "18446744073709551616");
                Host ok(d, pow2_pos);
                assert(Configured::calls == 4);
                assert(value(ok.output("scale")) == static_cast<double>(std::ldexp(1.0f, 64)));
                assert(value(ok.output("quantity")) == std::ldexp(1.0, 64));
            }
        }
    """,
        board=bundle,
    )
