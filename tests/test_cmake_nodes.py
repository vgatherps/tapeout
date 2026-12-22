"""Build a downstream project's node library and use its generated bindings."""

import importlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

from tapeout import Graph
from tapeout.codegen import load_registry
from tests.emit import _reflectcpp_include

ROOT = Path(__file__).resolve().parents[1]

REGISTRATION = """\
#include <nodes/basic.hpp>
#include <tapeout/registry.hpp>
static const tapeout::Register<tapeout_test::%s> registration{};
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


def test_dump_program(tmp_path: Path, configure: list[str]) -> None:
    (tmp_path / "nodes/CMakeLists.txt").write_text("""\
foreach(node IN ITEMS add constant)
    add_library(${node} STATIC ${node}.cpp)
    target_include_directories(${node} PRIVATE include)
    target_link_libraries(${node} PRIVATE tapeout_registry)
endforeach()
tapeout_dump_program(dump_both add constant)
tapeout_dump_program(dump_empty)
""")
    build = tmp_path / "build space"
    subprocess.run(configure, check=True)
    subprocess.run(["cmake", "--build", build], check=True)
    combined = subprocess.check_output([build / "nodes/dump_both"], text=True)
    assert {n.name for n in load_registry(combined).nodes} == {"Add", "Constant"}
    empty = subprocess.run([build / "nodes/dump_empty"], capture_output=True, text=True)
    assert empty.returncode != 0
    assert "No nodes are registered" in empty.stderr


def test_codegen_failure(tmp_path: Path, configure: list[str]) -> None:
    (tmp_path / "nodes/CMakeLists.txt").write_text("""\
tapeout_add_node_library(TARGET my_nodes SOURCES add.cpp
    REGISTRY nodes.json PYTHON_MODULE nodes.py)
target_include_directories(my_nodes PRIVATE include)
""")
    build = tmp_path / "build space"
    subprocess.run([*configure, f"-DPython3_EXECUTABLE={sys.executable}"], check=True)
    subprocess.run(["cmake", "--build", build], check=True)
    module = build / "nodes/nodes.py"
    good = module.read_bytes()
    partial = module.with_suffix(".py.tmp")
    partial.write_text("interrupted generation")
    (tmp_path / "tapeout/src/tapeout/types/edge.py").write_text(
        'raise RuntimeError("broken generator dependency")\n'
    )
    failure = subprocess.run(["cmake", "--build", build], capture_output=True, text=True)
    assert failure.returncode != 0
    assert "broken generator dependency" in failure.stdout + failure.stderr
    assert not partial.exists()
    assert module.read_bytes() == good


def test_cmake_nodes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, configure: list[str]) -> None:
    vendor = tmp_path / "tapeout"
    nodes = tmp_path / "nodes"
    (nodes / "CMakeLists.txt").write_text("""\
if(BINDINGS)
    set(bindings PYTHON_MODULE "${CMAKE_BINARY_DIR}/python/consumer_nodes.py")
endif()
tapeout_add_node_library(TARGET my_nodes SOURCES add.cpp constant.cpp
    REGISTRY "generated files/nodes.json" ${bindings})
target_include_directories(my_nodes PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
""")
    header = nodes / "include/nodes/basic.hpp"
    second = nodes / "constant.cpp"
    build = tmp_path / "build space"
    registry = build / "nodes/generated files/nodes.json"
    module = build / "python/consumer_nodes.py"
    compile_nodes = ["cmake", "--build", str(build)]
    subprocess.run([*configure, "-DCMAKE_DISABLE_FIND_PACKAGE_Python3=ON"], check=True)
    subprocess.run(compile_nodes, check=True)
    assert {n.name for n in load_registry(registry).nodes} == {"Add", "Constant"}
    assert not module.exists()

    subprocess.run(
        [
            *configure,
            "-DBINDINGS=ON",
            "-DCMAKE_DISABLE_FIND_PACKAGE_Python3=OFF",
            f"-DPython3_EXECUTABLE={sys.executable}",
        ],
        check=True,
    )
    subprocess.run([*compile_nodes, "--target", "my_nodes_generate"], check=True)
    monkeypatch.syspath_prepend(str(module.parent))

    def import_nodes() -> ModuleType:
        try:
            return importlib.import_module("consumer_nodes")
        finally:
            sys.modules.pop("consumer_nodes", None)

    lib = import_nodes()
    assert load_registry(registry).fingerprint == lib.REGISTRY_HASH
    with Graph() as graph:
        offset = lib.Constant(lib.ConstantInit(value=2.5))
        graph.add_output("result", lib.Add(a=lib.F64.external("x"), b=offset))
    calls = json.loads(graph.to_json())["nodes"]
    assert calls[0]["params"] == {"value": 2.5}
    assert calls[1]["inputs"]["a"] == {"ext": "x"}

    original = registry.read_bytes(), module.read_bytes()
    times = registry.stat().st_mtime_ns, module.stat().st_mtime_ns
    subprocess.run(compile_nodes, check=True)
    assert (registry.stat().st_mtime_ns, module.stat().st_mtime_ns) == times
    for missing in (module, registry):
        missing.unlink()
        subprocess.run(compile_nodes, check=True)
        assert (registry.read_bytes(), module.read_bytes()) == original

    for dependency in ("__init__.py", "codegen/generate.py", "registry/schema.py"):
        before = module.stat().st_mtime_ns
        (vendor / "src/tapeout" / dependency).touch()
        subprocess.run(compile_nodes, check=True)
        assert module.stat().st_mtime_ns > before

    header.write_text(header.read_text().replace('"a"', '"lhs"'))
    subprocess.run(compile_nodes, check=True)
    changed = load_registry(registry)
    assert changed.nodes[0].methods[0].ports[0].name == "lhs"
    assert changed.fingerprint == import_nodes().REGISTRY_HASH

    second.write_text(REGISTRATION % "Counter")
    subprocess.run(compile_nodes, check=True)
    changed = load_registry(registry)
    assert {n.name for n in changed.nodes} == {"Add", "Counter"}
    assert changed.fingerprint == import_nodes().REGISTRY_HASH

    good = registry.read_bytes(), module.read_bytes()
    second.write_text(REGISTRATION % "Add")
    failure = subprocess.run(compile_nodes, capture_output=True, text=True)
    assert failure.returncode != 0
    assert "tapeout_test::Add" in failure.stdout + failure.stderr
    assert (registry.read_bytes(), module.read_bytes()) == good


def test_cmake_nodes_magic(tmp_path: Path, configure: list[str]) -> None:
    nodes = tmp_path / "nodes"
    ops_file = nodes / "ops.py"
    ops_file.write_text(
        """\
from tapeout.codegen import MagicSpec, binary_op

MAGIC = MagicSpec(
    types={
        "F64": (binary_op("__add__", "ops:add_f64", rhs="F64"),),
    }
)


def add_f64(lhs, rhs):
    return lhs, rhs
"""
    )
    (nodes / "CMakeLists.txt").write_text(
        """\
tapeout_add_node_library(TARGET my_nodes SOURCES add.cpp
    REGISTRY nodes.json
    PYTHON_MODULE "${CMAKE_BINARY_DIR}/python/magic_nodes.py"
    MAGIC ops.py:MAGIC)
target_include_directories(my_nodes PRIVATE include)
"""
    )
    build = tmp_path / "build space"
    module = build / "python/magic_nodes.py"
    subprocess.run([*configure, f"-DPython3_EXECUTABLE={sys.executable}"], check=True)
    subprocess.run(["cmake", "--build", str(build)], check=True)
    assert "def __add__(" in module.read_text()

    # Touching the magic spec triggers regeneration of the Python module.
    before = module.stat().st_mtime_ns
    ops_file.write_text(ops_file.read_text() + "\n# touched\n")
    subprocess.run(["cmake", "--build", str(build)], check=True)
    assert module.stat().st_mtime_ns > before

    # MAGIC without PYTHON_MODULE is rejected at configure time.
    bad_build = tmp_path / "build_bad_magic"
    (nodes / "CMakeLists.txt").write_text(
        """\
tapeout_add_node_library(TARGET my_nodes SOURCES add.cpp
    REGISTRY nodes.json
    MAGIC ops.py:MAGIC)
target_include_directories(my_nodes PRIVATE include)
"""
    )
    bad_cfg = [
        arg if arg != str(build) else str(bad_build) for arg in configure
    ]
    res = subprocess.run(bad_cfg, capture_output=True, text=True)
    assert res.returncode != 0
    assert "MAGIC requires PYTHON_MODULE" in res.stderr

