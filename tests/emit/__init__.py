"""Build validated schedules and run generated C++ against the test node library."""

import os
import shlex
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tapeout.emit import emit_catalog
from tapeout.sort import (
    EventId,
    ExecutionFrame,
    ExecutionGraph,
    ExecutionItem,
    ExecutionPlan,
    NodeId,
    NodeItem,
)

_CPP = Path(__file__).resolve().parents[2] / "cpp"
REGISTRY_PATH = Path(
    os.environ.get("TAPEOUT_TEST_REGISTRY", _CPP / "tests/golden/basic_registry.json")
)


def frame(event: EventId, *items: NodeId | ExecutionItem) -> ExecutionFrame:
    return ExecutionFrame(event, tuple(NodeItem(i) if isinstance(i, int) else i for i in items))


def plan(graph: ExecutionGraph, *items: ExecutionItem) -> ExecutionPlan:
    schedule = ExecutionPlan(
        items, graph.node_types, graph.events, frozenset(graph.external_events)
    )
    schedule.validate(graph)
    return schedule


def _compiler(cxx: list[str] | None = None) -> list[str]:
    compiler = [
        *(cxx or shlex.split(os.environ.get("CXX", "clang++"))),
        *shlex.split(os.environ.get("CXXFLAGS", "")),
        "-std=c++20", "-fno-lto",
    ]
    if sys.platform != "darwin":
        compiler.append("-pthread")
    return compiler


def _reflectcpp_include() -> Path:
    if raw := os.environ.get("TAPEOUT_REFLECTCPP_INCLUDE"):
        return Path(raw)
    if raw := os.environ.get("FETCHCONTENT_SOURCE_DIR_REFLECTCPP"):
        return Path(raw) / "include"
    build = Path(os.environ.get("TAPEOUT_BUILD_DIR", _CPP.parent / "build"))
    return build / "_deps/reflectcpp-src/include"


def dump_registry(tmp_path: Path, source: str, *, node_source: Path | None = None) -> Path:
    unit = tmp_path / "dump.cpp"
    unit.write_text(
        "#if !__has_include(<rfl/field_names_t.hpp>)\n"
        '#error "Configure CMake or set TAPEOUT_REFLECTCPP_INCLUDE to reflect-cpp/include"\n'
        "#endif\n" + source,
        encoding="utf-8",
    )
    exe = tmp_path / "dump"
    subprocess.run([
        *_compiler(), f"-I{_CPP / 'include'}", f"-I{_CPP / 'tests'}",
        "-isystem", str(_reflectcpp_include()),
        unit, _CPP / "src/registry.cpp", *([node_source] if node_source else []), "-o", exe,
    ], check=True)
    registry = tmp_path / "registry.json"
    registry.write_bytes(subprocess.check_output([exe]))
    return registry


def _compile_init(tmp_path: Path, bundle: dict[str, str]) -> subprocess.CompletedProcess[str]:
    """Compile only the translation unit that checks the board against its headers."""
    board_dir = tmp_path / "board_init"
    board_dir.mkdir(exist_ok=True)
    for filename, text in bundle.items():
        (board_dir / filename).write_text(text, encoding="utf-8")
    return subprocess.run(
        [
            *_compiler(), "-Wall", "-Wextra", "-Wpedantic", "-Werror",
            "-iquote", str(board_dir), f"-I{tmp_path}",
            f"-I{_CPP / 'include'}", f"-I{_CPP / 'tests'}",
            "-c", str(board_dir / "init.cpp"), "-o", str(board_dir / "init.o"),
        ],
        capture_output=True,
        text=True,
    )


def _compile_init_expect_failure(tmp_path: Path, bundle: dict[str, str]) -> str:
    proc = _compile_init(tmp_path, bundle)
    assert proc.returncode != 0, "expected init.cpp compilation to fail loudly"
    return proc.stderr


def _compile_init_expect_success(tmp_path: Path, bundle: dict[str, str]) -> None:
    proc = _compile_init(tmp_path, bundle)
    assert proc.returncode == 0, f"expected init.cpp to compile cleanly:\n{proc.stderr}"


def compile_cpp(
    tmp_path: Path, source: str, *, shared: bool = False, link_host: bool = False,
    board_cxx: list[str] | None = None, host_cxx: list[str] | None = None,
    **boards: dict[str, str],
) -> None:
    """Compile the host and named bundles. Pass shared library paths to main in order."""
    compiler = _compiler(board_cxx)
    host_compiler = _compiler(host_cxx) if host_cxx else compiler
    darwin = sys.platform == "darwin"
    if shared:
        # GCC exports runtime helpers on Darwin and can pin a DSO via unique symbols on ELF.
        options = ["-nodefaultexport" if darwin else "-fno-gnu-unique"]
        if darwin and any(f.startswith("-fsanitize=") and "address" in f for f in compiler):
            options.append("-fsanitize-address-use-odr-indicator")
        for option in options:
            if subprocess.run(
                [*compiler, option, "-E", "-x", "c++", "-"], input=b"", capture_output=True
            ).returncode == 0:
                compiler.append(option)

    def compile_unit(unit: Path) -> Path:
        obj = (tmp_path / unit.name if unit.parent == _CPP / "src" else unit).with_suffix(".o")
        subprocess.run([
            *(host_compiler if obj.parent == tmp_path else compiler),
            "-Wall", "-Wextra", "-Wpedantic", "-Werror", "-UNDEBUG",
            "-fPIC", "-fvisibility=hidden", "-fvisibility-inlines-hidden",
            "-O0" if unit.name == "create.cpp" else "-O2",
            "-iquote", str(unit.parent), f"-I{tmp_path}", f"-I{Path(__file__).parent}",
            f"-I{_CPP / 'include'}", f"-I{_CPP / 'tests'}",
            "-c", str(unit), "-o", str(obj),
        ], check=True)
        return obj

    def write_unit(directory: Path, filename: str, text: str) -> Path:
        path = directory / filename
        path.write_text(text, encoding="utf-8")
        return path

    units = [write_unit(tmp_path, "main.cpp", source)]
    if link_host:
        units.append(_CPP / "src/board.cpp")
    if not shared:
        units.append(write_unit(tmp_path, "catalog.cpp", emit_catalog(list(boards))))
    for name, files in boards.items():
        directory = tmp_path / name
        directory.mkdir()
        for filename, text in files.items():
            path = write_unit(directory, filename, text)
            if path.suffix == ".cpp":
                units.append(path)

    with ThreadPoolExecutor(max_workers=4) as pool:
        objects = list(pool.map(compile_unit, units))

    libraries = []
    if shared:
        for name in boards:
            directory = tmp_path / name
            library = directory / "board.so"
            flags = (
                ["-dynamiclib", f"-Wl,-exported_symbols_list,{directory / 'exports.list'}"]
                if darwin else ["-shared", f"-Wl,--version-script={directory / 'exports.map'}"]
            )
            bundle = [obj for obj in objects if obj.parent == directory]
            subprocess.run([*compiler, *flags, *bundle, "-o", library], check=True)
            libraries.append(library)
        objects = [obj for obj in objects if obj.parent == tmp_path]

    exe = tmp_path / "main"
    libs = ["-ldl"] if shared or link_host else []
    subprocess.run([*host_compiler, *objects, *libs, "-o", exe], check=True)
    subprocess.run([exe, *libraries], check=True)
