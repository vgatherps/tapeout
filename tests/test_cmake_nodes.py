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


def test_cmake_nodes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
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
    (nodes / "CMakeLists.txt").write_text("""\
if(BINDINGS)
    set(bindings PYTHON_MODULE "${CMAKE_BINARY_DIR}/python/consumer_nodes.py")
endif()
tapeout_add_node_library(TARGET my_nodes SOURCES add.cpp constant.cpp
    REGISTRY "generated files/nodes.json" ${bindings})
target_include_directories(my_nodes PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
""")
    header = nodes / "include/nodes/basic.hpp"
    header.parent.mkdir(parents=True)
    shutil.copyfile(ROOT / "cpp/tests/nodes/basic.hpp", header)
    registration = """\
#include <nodes/basic.hpp>
#include <tapeout/registry.hpp>
static const tapeout::Register<tapeout_test::%s> registration{};
"""
    (nodes / "add.cpp").write_text(registration % "Add")
    second = nodes / "constant.cpp"
    second.write_text(registration % "Constant")

    build = tmp_path / "build space"
    registry = build / "nodes/generated files/nodes.json"
    module = build / "python/consumer_nodes.py"
    monkeypatch.delenv("PYTHONPATH", raising=False)
    configure = [
        "cmake",
        "-G", "Ninja",
        "-S", str(tmp_path),
        "-B", str(build),
        "-DCMAKE_DISABLE_FIND_PACKAGE_doctest=ON",
        f"-DFETCHCONTENT_SOURCE_DIR_REFLECTCPP={_reflectcpp_include().parent}",
    ]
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

    for dependency in ("codegen/generate.py", "registry/schema.py"):
        before = module.stat().st_mtime_ns
        (vendor / "src/tapeout" / dependency).touch()
        subprocess.run(compile_nodes, check=True)
        assert module.stat().st_mtime_ns > before

    header.write_text(header.read_text().replace('"a"', '"lhs"'))
    subprocess.run(compile_nodes, check=True)
    changed = load_registry(registry)
    assert changed.nodes[0].methods[0].ports[0].name == "lhs"
    assert changed.fingerprint == import_nodes().REGISTRY_HASH

    second.write_text(registration % "Counter")
    subprocess.run(compile_nodes, check=True)
    changed = load_registry(registry)
    assert {n.name for n in changed.nodes} == {"Add", "Counter"}
    assert changed.fingerprint == import_nodes().REGISTRY_HASH

    good = registry.read_bytes(), module.read_bytes()
    second.write_text(registration % "Add")
    failure = subprocess.run(compile_nodes, capture_output=True, text=True)
    assert failure.returncode != 0
    assert "tapeout_test::Add" in failure.stdout + failure.stderr
    assert (registry.read_bytes(), module.read_bytes()) == good
