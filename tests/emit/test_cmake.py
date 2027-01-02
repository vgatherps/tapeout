"""Build emitted bundles from a separate CMake project with an existing node library."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tapeout import Graph
from tapeout.compile import compile_board, export_params_json
from tapeout.emit import BoardSpec, Entry, Instance, Method, Ref, emit_board, emit_catalog
from tapeout.ir.refs import ExternalRef, OutputRef
from tapeout.registry import load_registry_schema
from tapeout.sort import ExecutionGraph, NodeId, NodeItem
from tests.emit import _reflectcpp_include, plan
from tests.emit._generated import generate_and_load
from tests.emit.server import Server


@pytest.mark.parametrize("manifest", [
    "set(_tapeout_board_sources create.cpp)",
    "set(_tapeout_board_type STATIC)",
    "set(_tapeout_board_type MODULE)\nset(_tapeout_board_sources create.cpp)",
])
def test_invalid_board_manifest(tmp_path: Path, manifest: str) -> None:
    helper = Path(__file__).resolve().parents[2] / "cmake/TapeoutBoard.cmake"
    (tmp_path / "board.cmake").write_text(manifest)
    script = tmp_path / "consume.cmake"
    script.write_text(f"""\
include("{helper}")
set(_tapeout_board_type SHARED)
set(_tapeout_board_sources stale.cpp)
tapeout_add_board(plugin DIRECTORY .)
""")
    result = subprocess.run(
        ["cmake", "-P", script], cwd=tmp_path, capture_output=True, text=True
    )
    assert result.returncode != 0
    assert "Invalid board manifest" in result.stderr and "board.cmake" in result.stderr


def test_downstream_shared_and_static_boards(tmp_path: Path) -> None:
    (tmp_path / "scale.hpp").write_text("""\
#pragma once
#include <tapeout/node.hpp>
struct Scale {
    double factor;
    static Scale init(tapeout::Param<double, "factor">);
    void compute(tapeout::In<double, "x">, tapeout::Out<double, "y">);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, Scale, init),
                                             TAPEOUT_METHOD(compute, Scale, compute)>;
};
TAPEOUT_TYPE(Scale, "scale.hpp");
""")
    (tmp_path / "scale.cpp").write_text("""\
#include "scale.hpp"
#include <stdexcept>
Scale Scale::init(tapeout::Param<double, "factor"> p) { return {*p}; }
void Scale::compute(tapeout::In<double, "x"> x, tapeout::Out<double, "y"> y) {
    if (*x < 0) throw std::runtime_error("negative input");
    y.set(*x * factor);
}
""")
    (tmp_path / "register.cpp").write_text("""\
#include "scale.hpp"
#include <tapeout/registry.hpp>
static const tapeout::Register<Scale> scale{};
""")
    (tmp_path / "CMakeLists.txt").write_text("""\
cmake_minimum_required(VERSION 3.24)
project(consumer LANGUAGES CXX)
add_subdirectory("${TAPEOUT_SOURCE_DIR}" tapeout)
tapeout_add_node_library(TARGET scale SOURCES scale.cpp register.cpp REGISTRY scale.json)
target_include_directories(scale PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
if(BUILD_BOARDS)
    include(boards.cmake)
endif()
""")
    build = tmp_path / "build"
    configure = [
        "cmake", "-G", "Ninja", "-S", str(tmp_path), "-B", str(build),
        f"-DTAPEOUT_SOURCE_DIR={Path(__file__).resolve().parents[2]}",
        f"-DFETCHCONTENT_SOURCE_DIR_REFLECTCPP={_reflectcpp_include().parent}",
    ]
    subprocess.run(configure, check=True, env={"CXX": "clang++", **os.environ})
    subprocess.run(["cmake", "--build", build, "--target", "scale_generate"], check=True)
    registry = load_registry_schema(build / "scale.json")

    def write_board(name: str, files: dict[str, str]) -> None:
        directory = tmp_path / name
        directory.mkdir(exist_ok=True)
        for filename, text in files.items():
            path = directory / filename
            if not path.exists() or path.read_text() != text:
                path.write_text(text)

    scale = generate_and_load(tmp_path, registry, name="scale")
    with Graph() as prices:
        x = scale.F64.external("x")
        y = scale.Scale(x=x, factor=3.0)
        prices.add_output("y", y.trigger_like(x))
        prices.add_trigger_group("repeat", [x])
    write_board("prices", compile_board(prices, registry, name="prices", shared=False))
    params = export_params_json(prices)
    override = json.dumps([{"node_id": y.ref.node_id, "value": 7}])

    compute = NodeId(0)
    graph = ExecutionGraph()
    graph.add_node(compute)
    main = plan(graph, NodeItem(compute))
    spec = BoardSpec(
        instances={9: Instance("Scale", {"x": Ref(ExternalRef("x"))})},
        externals={"x": "F64"}, buffers={}, calls={compute: Method(9, "compute")}, events={},
        outputs={"y": Ref(OutputRef(9, "y"))}, propagation=main,
        output_events={"y": ExternalRef("x")},
        entries={"all": Entry(main, ("x",)), "repeat": Entry(main, ("x",))},
    )

    def generate_plugin(chunks_per_tu: int = 16) -> None:
        name = "live, board"
        write_board(name, emit_board(registry, spec, name=name, chunks_per_tu=chunks_per_tu))

    generate_plugin(chunks_per_tu=1)
    write_board("ask", emit_board(registry, spec, name="ask", shared=False))
    (tmp_path / "catalog.cpp").write_text(emit_catalog(["prices", "ask"]))
    (tmp_path / "main.cpp").write_text("""\
#include <tapeout/board.hpp>
#include <cassert>
#include <cmath>
#include <exception>
#include <string_view>

using tapeout::Board;

static void rejects(auto operation, std::string_view reason) {
    try {
        operation();
    } catch (const std::exception& error) {
        assert(std::string_view(error.what()).find(reason) != std::string_view::npos);
        return;
    }
    assert(false);
}

static void check(Board board) {
    auto x = board.input<double>("x");
    auto y = board.event<double>("y");
    Board::Output<double> value = y;
    auto run = board.group("all");
    assert(!value.valid_ref() && std::isnan(*y) && !y.fired());
    x.set(4);
    run();
    assert(y.fired() && value.valid_ref() && *value.valid_ref() == 12);
    x.set(5);
    board.group("repeat")();
    assert(*y == 15);
    x.set(-1);
    rejects(run, "negative input");
    assert(y.fired() && *y == 15);
    board.cleanup();
    assert(!y.fired() && *value == 15);
    rejects([&] { board.output<double>("y"); }, "is an event");
    rejects([&] { board.input<float>("x"); }, "F64");
    rejects([&] { board.output<float>("y"); }, "F64");
    rejects([&] { board.input_buffer<double>("x"); }, "scalar");
    rejects([&] { board.output_buffer<double>("y"); }, "scalar");
    rejects([&] { board.input<double>("y"); }, "y");
    rejects([&] { board.output<double>("x"); }, "x");
    rejects([&] { board.group("absent"); }, "absent");
}

int main(int argc, char** argv) {
    assert(argc == 5 && tapeout_boards_v4.size == 2);
    rejects([] { Board::linked("absent"); }, "absent");
    rejects([] { Board::linked("ask"); }, "missing parameter for node 9");
    rejects([&] { Board::load(argv[2]); }, "tapeout_board_v4");

    auto other = Board::linked("prices", argv[4]);
    auto y = other.event<double>("y");
    other.input<double>("x").set(2);
    other.group("all")();
    check(Board::linked("prices", argv[3]));
    assert(y.fired() && *y == 14);
    other.input<double>("x").set(4);
    other.group("repeat")();
    assert(y.fired() && *y == 28);

    constexpr auto params = R"([{"node_id":9,"value":3}])";
    check(Board::linked("ask", params));
    check(Board::load(argv[1], params));
}
""")
    (tmp_path / "boards.cmake").write_text("""\
tapeout_add_board(plugin DIRECTORY "live, board" NODES scale)
target_compile_options(plugin PRIVATE -Werror)
tapeout_add_board(prices DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/prices" NODES scale)
tapeout_add_board(ask DIRECTORY ask NODES scale)
add_library(provider SHARED scale.cpp)
target_link_libraries(provider PRIVATE tapeout_headers)
add_executable(host main.cpp catalog.cpp)
target_compile_options(host PRIVATE -UNDEBUG)
target_link_libraries(host PRIVATE tapeout_host prices ask)
file(GENERATE OUTPUT server.path CONTENT "$<TARGET_FILE:tapeout_server>")
file(GENERATE OUTPUT plugin.path CONTENT "$<TARGET_FILE:plugin>")
file(GENERATE OUTPUT provider.path CONTENT "$<TARGET_FILE:provider>")
""")
    subprocess.run([*configure, "-DBUILD_BOARDS=ON"], check=True)

    def build_and_run() -> None:
        subprocess.run([
            "cmake", "--build", build, "--parallel", "4", "--target", "plugin", "provider", "host",
        ], check=True)
        library = (build / "plugin.path").read_text()
        provider = (build / "provider.path").read_text()
        subprocess.run([build / "host", library, provider, params, override], check=True)
        darwin = sys.platform == "darwin"
        flags = ["-gUj"] if darwin else ["-D", "--defined-only", "-j"]
        symbols = subprocess.check_output(["nm", *flags, library], text=True)
        assert symbols.split() == ["_tapeout_board_v4" if darwin else "tapeout_board_v4"]

    build_and_run()
    subprocess.run(["cmake", "--build", build, "--target", "tapeout_server"], check=True)
    server = Server(((build / "server.path").read_text(), (build / "plugin.path").read_text()))
    with server.start('[{"node_id":9,"value":3}]') as board:
        board.set(x=4)
        board.call(cleanup=False)
        assert board.event("y") == (12, True)

    # Regroup both entries into one file. Compiling the stale second file would define repeat twice.
    generate_plugin()
    build_and_run()
