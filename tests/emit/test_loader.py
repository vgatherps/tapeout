"""Load boards and value types from independently compiled C++ libraries."""

import subprocess
import sys
from pathlib import Path

from tapeout.emit import BoardSpec, Entry, Instance, Method, Ref, emit_board
from tapeout.ir.refs import ExternalRef, OutputRef
from tapeout.registry import StructuralScalar, load_registry_schema
from tapeout.sort import ExecutionGraph, NodeId, NodeItem
from tests.emit import REGISTRY_PATH, compile_cpp, dump_registry, plan


def test_load_two_versions_and_reload_while_the_other_is_live(tmp_path: Path) -> None:
    base_registry = load_registry_schema(REGISTRY_PATH)
    const_node = load_registry_schema(
        {
            "schema_version": 2,
            "types": [{"name": "F64", "cpp_type": "double", "kind": "builtin"}],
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
                }
            ],
        }
    ).nodes[0]
    registry = base_registry.model_copy(update={"nodes": (*base_registry.nodes, const_node)})
    add = NodeId(0)
    graph = ExecutionGraph()
    graph.add_node(add)
    main = plan(graph, NodeItem(add))

    def version(bias: float) -> dict[str, str]:
        spec = BoardSpec(
            instances={
                2: Instance("ConstantF64", {}, {"value": StructuralScalar("f64", bias)}),
                9: Instance("Add", {"a": Ref(ExternalRef("x")), "b": Ref(OutputRef(2, "output"))}),
            },
            externals={"x": "F64"}, buffers={}, calls={add: Method(9, "compute")}, events={},
            outputs={"sum": Ref(OutputRef(9, "output"))},
            entries={"all": Entry(main, ("x",))}, propagation=main,
        )
        return emit_board(registry, spec, name="x + Δ")

    compile_cpp(tmp_path, """
        #include <host.hpp>
        #include <dlfcn.h>

        static const tapeout_descriptor& descriptor(void* library) {
            assert(library);
            auto d = static_cast<const tapeout_descriptor*>(dlsym(library, "tapeout_board_v1"));
            assert(d && named(d->name, "x + Δ"));
            return *d;
        }

        static double evaluate(const Host& host, double x) {
            auto input = host.input("x");
            *static_cast<double*>(input.data) = x;
            tapeout_mark(input);
            host.run();
            return value(host.output("sum"));
        }

        int main(int argc, char** argv) {
            assert(argc == 3);
            auto second = dlopen(argv[2], RTLD_NOW | RTLD_LOCAL);
            {
                Host b(descriptor(second));
                auto sum = b.output("sum");
                for (int i = 0; i < 2; ++i) {
                    auto first = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
                    #ifdef RTLD_NOLOAD
                    auto probe = dlopen(argv[1], RTLD_NOW | RTLD_NOLOAD);
                    assert(probe && dlclose(probe) == 0);
                    #endif
                    {
                        Host a(descriptor(first));
                        assert(evaluate(a, i) == i + 3);
                        assert(evaluate(b, i) == i + 7);
                    }
                    assert(dlclose(first) == 0);
                    #ifdef RTLD_NOLOAD
                    assert(!dlopen(argv[1], RTLD_NOW | RTLD_NOLOAD));
                    #endif
                    assert(value(sum) == i + 7 && evaluate(b, 10) == 17);
                }
            }
            assert(dlclose(second) == 0);
        }
    """, shared=True, first=version(3.0), second=version(7.0))

    darwin = sys.platform == "darwin"
    flags = ["-gUj"] if darwin else ["-D", "--defined-only", "-j"]
    for directory in ("first", "second"):
        library = tmp_path / directory / "board.so"
        symbols = subprocess.check_output(["nm", *flags, library], text=True)
        assert symbols.split() == ["_tapeout_board_v1" if darwin else "tapeout_board_v1"]


def test_external_only_value_uses_exported_provider_header(tmp_path: Path) -> None:
    registry = dump_registry(tmp_path, """
        #include <nodes/count.hpp>
        #include <tapeout/registry.hpp>
        #include <iostream>

        struct ReadCount {
            static void compute(tapeout::In<describe_fixture::Count, "count">) {}
            using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, ReadCount, compute)>;
        };
        TAPEOUT_TYPE(ReadCount, "dump.cpp");

        int main() {
            const tapeout::NodeDesc nodes[] = {tapeout::describe<ReadCount>()};
            const auto result = tapeout::registry_json(nodes);
            std::cerr << result.error;
            std::cout << result.json;
            return !result.error.empty();
        }
    """)
    empty = plan(ExecutionGraph())
    spec = BoardSpec(
        instances={}, externals={"count": "Count"}, buffers={}, calls={}, events={},
        outputs={"total": Ref(ExternalRef("count"))},
        entries={"all": Entry(empty, ("count",))}, propagation=empty,
    )
    board = emit_board(load_registry_schema(registry), spec, shared=False)
    compile_cpp(tmp_path, """
        #include <host.hpp>
        #include <nodes/count.hpp>

        int main() {
            using describe_fixture::Count;
            Host host(lookup("board"));
            auto input = host.input("count");
            auto total = static_cast<const Count*>(host.output("total").data);
            assert(*total == -1);
            *static_cast<Count*>(input.data) = 9007199254740993LL;
            tapeout_mark(input);
            host.run();
            assert(*total == 9007199254740993LL);
        }
    """, board=board)
