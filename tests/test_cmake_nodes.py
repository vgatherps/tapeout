"""Build a downstream project's node library and use its generated bindings."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tapeout import Graph
from tapeout.codegen import load_registry
from tests.emit import _reflectcpp_include
from tests.emit._generated import load_generated_module

ROOT = Path(__file__).resolve().parents[1]

REGISTRATION = """\
#include <nodes/basic.hpp>
#include <tapeout/registry.hpp>
static const tapeout::Register<tapeout_test::%s> registration{};
"""

MAGIC_OPS = """\
from tapeout.codegen import MagicSpec, binary_op

MAGIC = MagicSpec(
    types={"F64": (binary_op("__add__", "ops:add_f64", rhs="F64"),)}
)


def add_f64(lhs, rhs):
    return lhs, rhs
"""


@pytest.fixture
def configure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    # A private checkout lets the test change generator inputs without touching the source tree.
    vendor = tmp_path / "tapeout"
    vendor.mkdir()
    shutil.copyfile(ROOT / "CMakeLists.txt", vendor / "CMakeLists.txt")
    for tree in ("cmake", "cpp/include", "cpp/src", "src/tapeout"):
        shutil.copytree(ROOT / tree, vendor / tree, ignore=shutil.ignore_patterns("__pycache__"))
    (tmp_path / "CMakeLists.txt").write_text("""\
cmake_minimum_required(VERSION 3.24)
project(consumer LANGUAGES CXX)
add_subdirectory(tapeout)
add_subdirectory(nodes)
""")
    nodes = tmp_path / "nodes"
    nodes.mkdir()
    header = nodes / "include/nodes/basic.hpp"
    header.parent.mkdir(parents=True)
    shutil.copyfile(ROOT / "cpp/tests/nodes/basic.hpp", header)
    (nodes / "add.cpp").write_text(REGISTRATION % "Add")
    (nodes / "constant.cpp").write_text(REGISTRATION % "Constant")

    monkeypatch.delenv("PYTHONPATH", raising=False)
    return [
        "cmake",
        "-G", "Ninja",
        "-S", str(tmp_path),
        "-B", str(tmp_path / "build space"),
        "-DCMAKE_DISABLE_FIND_PACKAGE_doctest=ON",
        "-DCMAKE_DISABLE_FIND_PACKAGE_Eigen3=ON",
        f"-DFETCHCONTENT_SOURCE_DIR_EIGEN={tmp_path / 'missing-eigen'}",
        f"-DFETCHCONTENT_SOURCE_DIR_REFLECTCPP={_reflectcpp_include().parent}",
    ]


def test_cmake_nodes_build_regen_magic_and_errors(
    tmp_path: Path, configure: list[str]
) -> None:
    vendor = tmp_path / "tapeout"
    nodes = tmp_path / "nodes"
    ops_file = nodes / "ops.py"
    ops_file.write_text(MAGIC_OPS)
    (nodes / "CMakeLists.txt").write_text("""\
tapeout_add_node_library(TARGET my_nodes SOURCES add.cpp constant.cpp
    REGISTRY "generated files/nodes.json"
    PYTHON_MODULE "${CMAKE_BINARY_DIR}/python/consumer_nodes.py"
    MAGIC ops.py:MAGIC)
target_include_directories(my_nodes PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
tapeout_dump_program(dump_empty)
""")
    header = nodes / "include/nodes/basic.hpp"
    second = nodes / "constant.cpp"
    build = tmp_path / "build space"
    registry = build / "nodes/generated files/nodes.json"
    module = build / "python/consumer_nodes.py"
    compile_nodes = ["cmake", "--build", str(build)]

    # 1. Configure + build registry, Python bindings with MAGIC, and dump_empty program
    subprocess.run([*configure, f"-DPython3_EXECUTABLE={sys.executable}"], check=True)
    subprocess.run(compile_nodes, check=True)
    assert {n.name for n in load_registry(registry).nodes} == {"Add", "Constant"}
    assert "def __add__(" in module.read_text()

    empty = subprocess.run([build / "nodes/dump_empty"], capture_output=True, text=True)
    assert empty.returncode != 0 and "No nodes are registered" in empty.stderr

    lib = load_generated_module(module)
    assert load_registry(registry).fingerprint == lib.REGISTRY_HASH
    with Graph() as graph:
        offset = lib.Constant(lib.ConstantInit(value=2.5))
        graph.add_output("result", lib.Add(a=lib.F64.external("x"), b=offset))
    calls = json.loads(graph.to_json())["nodes"]
    assert calls[0]["params"] == {"value": 2.5}
    assert calls[1]["inputs"]["a"] == {"ext": "x"}

    # 2a. MAGIC spec edit regenerates only the Python module (not the C++ registry)
    before_mtime = module.stat().st_mtime_ns
    before_registry_mtime = registry.stat().st_mtime_ns
    ops_file.write_text(ops_file.read_text() + "\n# touched\n")
    subprocess.run(compile_nodes, check=True)
    assert module.stat().st_mtime_ns > before_mtime
    assert registry.stat().st_mtime_ns == before_registry_mtime

    # 2b. Header edit regenerates registry + Python module cleanly
    header.write_text(header.read_text().replace('"a"', '"lhs"'))
    subprocess.run(compile_nodes, check=True)
    changed = load_registry(registry)
    assert changed.nodes[0].methods[0].ports[0].name == "lhs"
    assert changed.fingerprint == load_generated_module(module).REGISTRY_HASH

    # 3. Codegen failure leaves existing bindings intact and removes .tmp file
    edge_file = vendor / "src/tapeout/types/edge.py"
    original_edge = edge_file.read_text()
    good_reg, good_mod = registry.read_bytes(), module.read_bytes()
    partial = module.with_suffix(".py.tmp")
    partial.write_text("interrupted generation")
    edge_file.write_text('raise RuntimeError("broken generator dependency")\n')
    failure = subprocess.run(compile_nodes, capture_output=True, text=True)
    assert failure.returncode != 0
    assert "broken generator dependency" in failure.stdout + failure.stderr
    assert not partial.exists() and module.read_bytes() == good_mod

    # 4. Duplicate registration fails the build without corrupting previous outputs
    edge_file.write_text(original_edge)
    second.write_text(REGISTRATION % "Add")
    dup_fail = subprocess.run(compile_nodes, capture_output=True, text=True)
    assert dup_fail.returncode != 0
    assert "tapeout_test::Add" in dup_fail.stdout + dup_fail.stderr
    assert (registry.read_bytes(), module.read_bytes()) == (good_reg, good_mod)


def test_cmake_nodes_without_python_and_bad_magic_error(
    tmp_path: Path, configure: list[str]
) -> None:
    nodes = tmp_path / "nodes"
    (nodes / "ops.py").write_text(MAGIC_OPS)
    (nodes / "vendor").mkdir()
    (nodes / "vendor/third_party.hpp").write_text("inline void f() { int unused; }\n")
    (nodes / "add.cpp").write_text(
        '#include <third_party.hpp>\nstatic_assert(__cplusplus > 202002L);\n'
        + REGISTRATION % "Add"
    )
    (nodes / "CMakeLists.txt").write_text("""\
tapeout_add_node_library(TARGET my_nodes SOURCES add.cpp
    REGISTRY "generated files/nodes.json" INTERPRETER plugin)
target_compile_features(my_nodes PRIVATE cxx_std_23)
target_compile_options(my_nodes PRIVATE -Wconversion -Werror -Wunused-variable)
target_include_directories(my_nodes SYSTEM PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/vendor")
target_include_directories(my_nodes PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
""")
    build = tmp_path / "build space"
    subprocess.run([*configure, "-DCMAKE_DISABLE_FIND_PACKAGE_Python3=ON"], check=True)
    subprocess.run(["cmake", "--build", str(build)], check=True)
    assert {n.name for n in load_registry(build / "nodes/generated files/nodes.json").nodes} == {
        "Add"
    }

    # MAGIC without PYTHON_MODULE is rejected at configure time.
    bad_build = tmp_path / "build_bad_magic"
    (nodes / "CMakeLists.txt").write_text("""\
tapeout_add_node_library(TARGET my_nodes SOURCES add.cpp
    REGISTRY nodes.json
    MAGIC ops.py:MAGIC)
target_include_directories(my_nodes PRIVATE include)
""")
    bad_cfg = [arg if arg != str(build) else str(bad_build) for arg in configure]
    res = subprocess.run(bad_cfg, capture_output=True, text=True)
    assert res.returncode != 0
    assert "MAGIC requires PYTHON_MODULE" in res.stderr
