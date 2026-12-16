"""Build emitted bundles from a separate CMake project with an existing node library."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from tapeout.emit import BoardSpec, Entry, Instance, Method, Ref, emit_board, emit_catalog
from tapeout.ir.refs import ExternalRef, OutputRef
from tapeout.registry import load_registry_schema
from tapeout.sort import ExecutionGraph, NodeId, NodeItem
from tests.emit import _reflectcpp_include, plan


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
Scale Scale::init(tapeout::Param<double, "factor"> p) { return {*p}; }
void Scale::compute(tapeout::In<double, "x"> x, tapeout::Out<double, "y"> y) {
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
    compute = NodeId(0)
    graph = ExecutionGraph()
    graph.add_node(compute)
    main = plan(graph, NodeItem(compute))
    spec = BoardSpec(
        instances={9: Instance("Scale", {"x": Ref(ExternalRef("x"))})},
        externals={"x": "F64"}, buffers={}, calls={compute: Method(9, "compute")}, events={},
        outputs={"y": Ref(OutputRef(9, "y"))}, propagation=main,
        entries={"all": Entry(main, ("x",)), "repeat": Entry(main, ("x",))},
    )

    def generate(name: str, *, shared: bool, chunks_per_tu: int = 16) -> None:
        directory = tmp_path / name
        directory.mkdir(exist_ok=True)
        files = emit_board(registry, spec, name=name, shared=shared, chunks_per_tu=chunks_per_tu)
        for filename, text in files.items():
            path = directory / filename
            if not path.exists() or path.read_text() != text:
                path.write_text(text)

    generate("live, board", shared=True, chunks_per_tu=1)
    static = ["bid", "ask"]
    for name in static:
        generate(name, shared=False)
    (tmp_path / "catalog.cpp").write_text(emit_catalog(static))
    (tmp_path / "main.cpp").write_text("""\
#include <host.hpp>
#include <dlfcn.h>

static void check(const tapeout_descriptor& descriptor) {
    Host host(descriptor, R"([{"node_id":9,"value":3}])");
    auto x = host.input("x");
    auto y = host.output("y");
    *static_cast<double*>(x.data) = 4;
    tapeout_mark(x);
    host.run();
    assert(value(y) == 12);
    *static_cast<double*>(x.data) = 5;
    tapeout_mark(x);
    host.run("repeat");
    assert(value(y) == 15);
}

int main(int argc, char** argv) {
    assert(argc == 2 && tapeout_board_count == 2);
    check(lookup("bid"));
    check(lookup("ask"));
    auto library = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    assert(library);
    auto d = static_cast<const tapeout_descriptor*>(dlsym(library, "tapeout_board_v1"));
    assert(d && named(d->name, "live, board"));
    check(*d);
    assert(dlclose(library) == 0);
}
""")
    (tmp_path / "boards.cmake").write_text("""\
tapeout_add_board(plugin DIRECTORY "live, board" NODES scale)
target_compile_options(plugin PRIVATE -Werror)
tapeout_add_board(bid DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/bid" NODES scale)
tapeout_add_board(ask DIRECTORY ask NODES scale)
add_executable(host main.cpp catalog.cpp)
target_include_directories(host PRIVATE "${TAPEOUT_SOURCE_DIR}/tests/emit")
target_compile_options(host PRIVATE -UNDEBUG)
target_link_libraries(host PRIVATE tapeout_headers bid ask ${CMAKE_DL_LIBS})
file(GENERATE OUTPUT plugin.path CONTENT "$<TARGET_FILE:plugin>")
""")
    subprocess.run([*configure, "-DBUILD_BOARDS=ON"], check=True)

    def build_and_run() -> None:
        subprocess.run([
            "cmake", "--build", build, "--parallel", "4", "--target", "plugin", "host",
        ], check=True)
        library = (build / "plugin.path").read_text()
        subprocess.run([build / "host", library], check=True)
        darwin = sys.platform == "darwin"
        flags = ["-gUj"] if darwin else ["-D", "--defined-only", "-j"]
        symbols = subprocess.check_output(["nm", *flags, library], text=True)
        assert symbols.split() == ["_tapeout_board_v1" if darwin else "tapeout_board_v1"]

    build_and_run()
    # Regroup both entries into one file. Compiling the stale second file would define repeat twice.
    generate("live, board", shared=True)
    build_and_run()
