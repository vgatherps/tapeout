"""Load boards and value types from independently compiled C++ libraries."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tapeout import Graph
from tapeout.compile import compile_board
from tapeout.emit import (
    BoardSpec,
    Buffer,
    Entry,
    Instance,
    Method,
    Ref,
    emit_board,
)
from tapeout.ir.refs import ExternalRef, OutputRef
from tapeout.registry import StructuralScalar, load_registry_schema
from tapeout.sort import ExecutionGraph, NodeId, NodeItem
from tests.emit import _CPP, REGISTRY_PATH, compile_cpp, dump_registry, plan
from tests.prep.builders import import_generated_basic_module


@pytest.mark.skipif(sys.platform != "linux", reason="mixed C++ runtimes require Linux")
def test_load_across_libcxx_and_libstdcxx(tmp_path: Path) -> None:
    clang = shutil.which("clang++-18") or shutil.which("clang++")
    gcc = shutil.which("g++-13") or shutil.which("g++")
    if not clang or not gcc:
        pytest.skip("requires Clang and GCC")
    libcxx = [clang, "-stdlib=libc++"]
    if subprocess.run(
        [*libcxx, "-std=c++20", "-x", "c++", "-", "-o", tmp_path / "probe"],
        input=b"#include <string_view>\nint main() {}\n", capture_output=True,
    ).returncode:
        pytest.skip("requires libc++ headers and runtime")

    m = import_generated_basic_module(tmp_path)
    with Graph() as graph:
        x = m.F64.external("x")
        graph.add_output("sum", m.Add(a=x, b=x))
    board = compile_board(graph, load_registry_schema(REGISTRY_PATH))
    for board_cxx, host_cxx in [(libcxx, [gcc]), ([gcc], libcxx)]:
        directory = tmp_path / Path(board_cxx[0]).name
        directory.mkdir()
        compile_cpp(directory, """
            #include <host.hpp>
            #include <tapeout/board.hpp>

            int main(int, char** argv) {
                auto board = tapeout::Board::load(argv[1]);
                assert(board.inputs()[0].type == board.outputs()[0].type);
                assert(board.inputs()[0].name != board.outputs()[0].name);
                board.input<double>("x").set(3);
                board.group("all")();
                assert(*board.output<double>("sum") == 6);
                expect_runtime_error([&] { tapeout::Board::load(argv[1], "{}"); },
                                     "expected parameter array");
            }
        """, shared=True, link_host=True, board_cxx=board_cxx, host_cxx=host_cxx, board=board)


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
            externals={"x": "F64", "tick": "Unit"}, buffers={},
            calls={add: Method(9, "compute")}, events={},
            outputs={"sum": Ref(OutputRef(9, "output")), "tick": Ref(ExternalRef("tick"))},
            output_events={"tick": ExternalRef("tick")},
            entries={"all": Entry(main, ("x", "tick"))}, propagation=main,
        )
        return emit_board(registry, spec, name="x + Δ")

    compile_cpp(tmp_path, """
        #include <tapeout/board.hpp>
        #include <cassert>
        #include <dlfcn.h>
        #include <exception>
        #include <string>
        #include <string_view>
        #include <type_traits>
        #include <utility>

        using tapeout::Board;
        static_assert(!std::is_copy_constructible_v<Board> && !std::is_copy_assignable_v<Board>);

        template <class P>
        concept Loadable = requires(P path) { Board::load(path); };
        static_assert(!Loadable<std::nullptr_t>);

        template <class V>
        concept HasFired = requires(V v) { v.fired(); };

        template <class V>
        constexpr bool one_way = !HasFired<V> && HasFired<Board::EventView<V>>
            && std::is_convertible_v<Board::EventView<V>, V>
            && !std::is_convertible_v<V, Board::EventView<V>>;
        static_assert(one_way<Board::Output<double>>);
        static_assert(one_way<Board::OutputBuffer<double>>);

        static void reject(const char* path, std::string_view params, std::string_view reason) {
            try {
                Board::load(path, params);
            } catch (const std::exception& error) {
                assert(std::string_view(error.what()).find(reason) != std::string_view::npos);
                return;
            }
            assert(false);
        }

        int main(int argc, char** argv) {
            assert(argc == 3);
            reject(nullptr, "[]", "empty board path");
            reject("", "[]", "empty board path");
            reject((std::string(argv[1]) + ".missing").c_str(), "[]", ".missing");
            reject(argv[1], "{}", "expected parameter array");
            #ifdef RTLD_NOLOAD
            assert(!dlopen(argv[1], RTLD_NOW | RTLD_NOLOAD));
            #endif

            auto second = Board::load(std::filesystem::path(argv[2]));
            assert(second.name() == "x + Δ");
            assert(second.groups().size() == 1 && second.groups()[0].name == "all");
            assert(!second.outputs()[0].is_event && second.outputs()[1].is_event);
            auto x = second.input<double>("x");
            auto sum = second.output<double>("sum");
            auto tick = second.input<tapeout::Unit>("tick");
            auto signal = second.event<tapeout::Unit>("tick");
            auto run = second.group("all");
            assert(!sum.valid_ref() && !signal.fired());
            auto b = std::move(second);
            for (int i = 0; i < 2; ++i) {
                {
                    auto a = Board::load(argv[1]);
                    #ifdef RTLD_NOLOAD
                    auto probe = dlopen(argv[1], RTLD_NOW | RTLD_NOLOAD);
                    assert(probe);
                    auto d = static_cast<const tapeout::abi::Descriptor*>(
                        dlsym(probe, "tapeout_board_v4"));
                    assert(d && d->name == "x + Δ");
                    assert(dlclose(probe) == 0);
                    #endif
                    a.input<double>("x").set(i);
                    a.group("all")();
                    x.set(i);
                    tick.mark();
                    run();
                    assert(*a.output<double>("sum") == i + 3);
                    assert(*sum == i + 7 && signal.fired());
                }
                #ifdef RTLD_NOLOAD
                assert(!dlopen(argv[1], RTLD_NOW | RTLD_NOLOAD));
                #endif
                assert(*sum == i + 7);
                x.set(10);
                assert(!signal.fired());
                run();
                assert(*sum == 17);
                b.cleanup();
            }
        }
    """, shared=True, link_host=True, first=version(3.0), second=version(7.0))

    darwin = sys.platform == "darwin"
    flags = ["-gUj"] if darwin else ["-D", "--defined-only", "-j"]
    for directory in ("first", "second"):
        library = tmp_path / directory / "board.so"
        symbols = subprocess.check_output(["nm", *flags, library], text=True)
        assert symbols.split() == ["_tapeout_board_v4" if darwin else "tapeout_board_v4"]


def test_load_by_filename_keeps_other_instance_alive(tmp_path: Path) -> None:
    empty = plan(ExecutionGraph())
    spec = BoardSpec(
        instances={}, externals={"x": "F64"}, buffers={}, calls={}, events={},
        outputs={"latest": Ref(ExternalRef("x"))},
        entries={"all": Entry(empty, ("x",))}, propagation=empty,
    )
    board = emit_board(load_registry_schema(REGISTRY_PATH), spec)
    compile_cpp(tmp_path, """
        #include <tapeout/board.hpp>
        #include <cassert>
        #include <filesystem>

        int main(int, char** argv) {
            const std::filesystem::path path = argv[1];
            std::filesystem::current_path(path.parent_path());
            auto first = tapeout::Board::load(path.filename());
            first.input<double>("x").set(7);
            {
                auto second = tapeout::Board::load(path);
                second.input<double>("x").set(9);
                assert(*second.output<double>("latest") == 9);
            }
            first.group("all")();
            assert(*first.output<double>("latest") == 7);
        }
    """, shared=True, link_host=True, board=board)


def test_bind_rejects_same_name_with_different_size_or_alignment(tmp_path: Path) -> None:
    empty = plan(ExecutionGraph())
    spec = BoardSpec(
        instances={}, externals={"origin": "Point2D", "bids": Buffer("Level", 3)},
        buffers={}, calls={}, events={}, outputs={"prices": Ref(ExternalRef("bids"))},
        entries={"all": Entry(empty, ("origin", "bids"))}, propagation=empty,
    )
    board = emit_board(load_registry_schema(REGISTRY_PATH), spec)
    original = (_CPP / "tests/nodes/structs.hpp").read_text()
    (tmp_path / "host_types.hpp").write_text(
        original.replace("double y;", "double y; double z = 0;")
        .replace("struct Level {", "struct alignas(16) Level {")
    )
    compile_cpp(tmp_path, """
        #include <tapeout/board.hpp>
        #include "host_types.hpp"
        #include <cassert>
        #include <stdexcept>
        #include <string_view>

        int main(int, char** argv) {
            auto board = tapeout::Board::load(argv[1]);
            try {
                board.input<tapeout_test::Point2D>("origin");
                assert(false);
            } catch (const std::invalid_argument& error) {
                std::string_view message = error.what();
                assert(message.find("origin") != message.npos);
                assert(message.find("Point2D") != message.npos);
                assert(message.find("board size 16") != message.npos);
                assert(message.find("host size 24") != message.npos);
            }
            try {
                board.output_buffer<tapeout_test::Level>("prices");
                assert(false);
            } catch (const std::invalid_argument& error) {
                std::string_view message = error.what();
                assert(message.find("prices") != message.npos);
                assert(message.find("Level") != message.npos);
                assert(message.find("alignment 8") != message.npos);
                assert(message.find("alignment 16") != message.npos);
            }
        }
    """, shared=True, link_host=True, board=board)


def test_linked_groups_can_share_one_function_with_different_targets(tmp_path: Path) -> None:
    compile_cpp(tmp_path, """
        #include <tapeout/board.hpp>
        #include <cassert>

        using namespace tapeout::abi;
        struct Step { double* count; double by; };
        struct Counter { double count = 0; Step steps[2] = {{&count, 1}, {&count, -1}}; };
        char* run(void* target) noexcept {
            auto* step = static_cast<Step*>(target);
            *step->count += step->by;
            return nullptr;
        }
        constexpr Group groups[] = {{String::from("up")}, {String::from("down")}};
        const Port count = {
            String::from("count"), String::from("F64"), String::from(typeid(double).name()),
            sizeof(double), alignof(double), 0, false,
        };
        const Descriptor counter = {
            String::from("counter"), sizeof(Counter), 0, {}, {&count, 1}, {groups, 2},
            [](const char*, std::size_t, char**) noexcept -> void* { return new Counter; },
            nullptr,
            [](void* p) noexcept { delete static_cast<Counter*>(p); },
            nullptr,
            [](void* p, std::size_t) noexcept {
                return View{&static_cast<Counter*>(p)->count, nullptr};
            },
            [](void* p, std::size_t i) noexcept {
                return GroupHandle{&static_cast<Counter*>(p)->steps[i], run};
            },
            nullptr,
        };
        const Descriptor* const catalog[] = {&counter};
        const Array<const Descriptor*> tapeout_boards_v4 = {catalog, 1};

        int main() {
            auto board = tapeout::Board::linked("counter");
            auto up = board.group("up");
            auto down = board.group("down");
            auto value = board.output<double>("count");
            down();
            assert(*value == -1);
            up();
            assert(*value == 0);
        }
    """, shared=True, link_host=True)


def test_borrowing_input_buffer_clears_last_event_before_mark(tmp_path: Path) -> None:
    empty = plan(ExecutionGraph())
    batch = ExternalRef("batch")
    spec = BoardSpec(
        instances={}, externals={"batch": Buffer("F64", 2)}, buffers={}, calls={}, events={},
        outputs={"received": Ref(batch)}, output_events={"received": batch},
        entries={"all": Entry(empty, ("batch",))}, propagation=empty,
    )
    board = emit_board(load_registry_schema(REGISTRY_PATH), spec, shared=False)
    compile_cpp(tmp_path, """
        #include <tapeout/board.hpp>
        #include <cassert>

        int main() {
            auto board = tapeout::Board::linked("board");
            auto batch = board.input_buffer<double>("batch");
            auto received = board.event_buffer<double>("received");
            batch.values()[0] = 7;
            batch.mark();
            board.group("all")();
            assert(received.fired());
            auto next = batch.values();
            assert(!received.fired());
            assert(next[0] == 7);
        }
    """, link_host=True, board=board)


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
        instances={}, externals={"count": "Count", "batch": Buffer("Count", 2)},
        buffers={}, calls={}, events={},
        outputs={"total": Ref(ExternalRef("count")), "counts": Ref(ExternalRef("batch"))},
        output_events={"counts": ExternalRef("batch")},
        entries={"all": Entry(empty, ("count", "batch"))}, propagation=empty,
    )
    board = emit_board(load_registry_schema(registry), spec, shared=False)
    compile_cpp(tmp_path, """
        #include <tapeout/board.hpp>
        #include <nodes/count.hpp>
        #include <cassert>
        #include <concepts>
        #include <exception>
        #include <span>
        #include <string_view>

        template <class T>
        concept Dereferenceable = requires(T output) { *output; };

        static void rejects(auto operation) {
            try {
                operation();
            } catch (const std::exception&) {
                return;
            }
            assert(false);
        }

        int main() {
            using describe_fixture::Count;
            auto board = tapeout::Board::linked("board");
            auto inputs = board.inputs();
            auto outputs = board.outputs();
            static_assert(std::same_as<decltype(inputs), std::span<const tapeout::abi::Port>>);
            static_assert(std::same_as<decltype(outputs), std::span<const tapeout::abi::Port>>);
            assert(inputs.size() == 2 && inputs[0].count == 0 && inputs[1].count == 2);
            assert(outputs.size() == 2 && outputs[0].count == 0 && outputs[1].count == 2);
            assert(inputs[0].type == "Count" && inputs[0].cpp_type == typeid(Count).name());
            assert(outputs[1].name == "counts" && outputs[1].is_event);
            auto input = board.input<Count>("count");
            auto total = board.output<Count>("total");
            static_assert(!Dereferenceable<decltype(total)>);
            assert(!total.valid_ref());
            auto batch = board.input_buffer<Count>("batch");
            auto counts = board.event_buffer<Count>("counts");
            tapeout::Board::OutputBuffer<Count> payload = counts;
            static_assert(std::same_as<decltype(batch.values()), std::span<Count>>);
            static_assert(std::same_as<decltype(counts.values()), std::span<const Count>>);
            assert(batch.values().size() == 2 && counts.values().size() == 2);
            rejects([&] { board.input<Count>("batch"); });
            rejects([&] { board.event<Count>("total"); });
            rejects([&] { board.output_buffer<Count>("counts"); });
            rejects([&] { board.output<Count>("counts"); });
            rejects([&] { board.input_buffer<float>("batch"); });
            rejects([&] { board.output_buffer<double>("counts"); });
            input.set(9007199254740993LL);
            batch.values()[0] = 41;
            batch.values()[1] = 42;
            assert(!counts.fired());
            batch.mark();
            board.group("all")();
            assert(total.valid_ref() && *total.valid_ref() == 9007199254740993LL);
            assert(counts.fired() && payload.values()[0] == 41 && payload.values()[1] == 42);
            board.cleanup();
            assert(!counts.fired());
        }
    """, link_host=True, board=board)
