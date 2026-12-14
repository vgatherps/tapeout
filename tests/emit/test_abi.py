"""Host configuration is validated before constructing any node."""

import json
from pathlib import Path

from tapeout.codegen import load_registry
from tapeout.emit import BoardSpec, Entry, Instance, Ref, StructuralConstant, emit_board
from tapeout.ir.refs import OutputRef
from tapeout.sort.types import ExecutionPlan
from tests.emit import REGISTRY_PATH, compile_cpp


def test_sparse_configuration_and_explicit_selectors(tmp_path: Path) -> None:
    (tmp_path / "configured.hpp").write_text("""\
#pragma once
#include <cstdint>
#include <string>
#include <tapeout/node.hpp>
struct Config {
    std::int64_t low;
    std::uint64_t high;
    bool enabled;
    std::string label;
    float scale = std::stof(label); // must not run when JSON supplies the field
};
struct Configured {
    inline static int calls = 0;
    static Configured init(tapeout::Param<Config, "config"> p, tapeout::Out<double,"out"> out) {
        ++calls;
        if (p->low == INT64_MIN && p->high == UINT64_MAX && p->enabled && p->label == "abc")
            out.set(p->scale);
        return {};
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, Configured, init)>;
};
""")
    raw = json.loads(REGISTRY_PATH.read_text())
    raw["nodes"].append(
        {
            "name": "Configured",
            "cpp_type": "Configured",
            "cpp_header": "configured.hpp",
            "params": {
                "type": "struct",
                "cpp_type": "Config",
                "fields": [
                    {"name": name, "type": kind}
                    for name, kind in [
                        ("low", "i64"),
                        ("high", "u64"),
                        ("enabled", "bool"),
                        ("label", "string"),
                        ("scale", "f32"),
                    ]
                ],
            },
            "methods": [
                {
                    "kind": "init",
                    "name": "init",
                    "static": True,
                    "ports": [
                        {"name": "config", "kind": "param", "type": "struct", "access": "read"},
                        {"name": "out", "kind": "scalar", "type": "F64", "access": "write"},
                    ],
                }
            ],
        }
    )
    empty = ExecutionPlan((), {}, {}, frozenset())
    spec = BoardSpec(
        instances={
            9: Instance("Configured", {}),
            38: Instance("Constant", {}),
            51: StructuralConstant("F64", 2.0),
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
    bundle = emit_board(load_registry(raw), spec, shared=False)
    compile_cpp(
        tmp_path,
        r"""
        #include <tapeout/board.h>
        #include <configured.hpp>
        #include <cassert>
        #include <cmath>
        #include <string>
        int main() {
            const auto& d = *tapeout_boards[0];
            tapeout_error error{};
            auto create = [&](const std::string& json) {
                return d.create(json.data(), json.size(), &error);
            };
            const std::string cfg = R"({"node_id":9,"value":{"low":-9223372036854775808,)"
                R"("high":18446744073709551615,"enabled":true,"label":"abc","scale":1.25}})";
            const std::string qty = R"({"unique_name":"9","value":{"value":"-Infinity"}})";
            auto* b = create("[" + qty + "," + cfg + R"(,{"unique_name":"old","value":null}])");
            assert(b && Configured::calls == 1);
            assert(*static_cast<const double*>(d.output(b, 0).data) == 1.25);
            assert(*static_cast<const double*>(d.output(b, 1).data) == -INFINITY);
            d.destroy(b);
            auto reject = [&](const std::string& json, const char* reason) {
                error.message[0] = 0;
                assert(!create(json) && Configured::calls == 1);
                assert(std::string(error.message).find(reason) != std::string::npos);
            };
            const auto both = "[" + cfg + "," + qty;
            reject("[]", "missing parameter for node 9");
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
            invalid("1.25", "true", "node 9.scale: expected a number");
            invalid("1.25", "1,\"scale\":2", "duplicate parameter field: scale");
            invalid("scale", "unexpected", "node 9: missing field scale");
            invalid("-Infinity", "inf", "node 38.value");
            assert(!d.create(nullptr, 0, nullptr));
        }
    """,
        board=bundle,
    )
