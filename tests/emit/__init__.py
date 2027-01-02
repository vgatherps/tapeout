"""Build validated schedules and run generated C++ against the test node library."""

import atexit
import functools
import hashlib
import os
import shlex
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from tapeout.emit import emit_catalog
from tapeout.registry import RegistrySpec, load_registry_schema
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
_WARNINGS = ("-Wall", "-Wextra", "-Wpedantic", "-Werror")


@functools.cache
def _cache_dir() -> Path:
    directory = tempfile.TemporaryDirectory(prefix="tapeout-test-cache-")
    atexit.register(directory.cleanup)
    return Path(directory.name)


def _compile_to(cmd: Sequence[str], target: Path) -> Path:
    subprocess.run([*cmd, "-o", str(target)], check=True)
    return target


@functools.cache
def _is_clang(compiler: tuple[str, ...]) -> bool:
    out = subprocess.run(
        [*compiler, "-dM", "-E", "-x", "c++", "-"],
        input="",
        capture_output=True,
        text=True,
        check=True,
    )
    return any(line.startswith("#define __clang__") for line in out.stdout.splitlines())


@functools.cache
def _probe_compile_flag(compiler: tuple[str, ...], flag: str) -> bool:
    return (
        subprocess.run(
            [*compiler, flag, "-E", "-x", "c++", "-"], input=b"", capture_output=True
        ).returncode
        == 0
    )


@functools.cache
def _probe_link_flag(compiler: tuple[str, ...], flag: str) -> bool:
    with tempfile.TemporaryDirectory(prefix="tapeout-link-probe-") as tmp:
        src = Path(tmp) / "probe.cpp"
        out = Path(tmp) / ("probe.dylib" if sys.platform == "darwin" else "probe.so")
        src.write_text(
            'extern "C" int tapeout_probe();\nextern "C" int tapeout_probe() { return 0; }\n',
            encoding="utf-8",
        )
        shared_flag = "-dynamiclib" if sys.platform == "darwin" else "-shared"
        return (
            subprocess.run(
                [*compiler, shared_flag, flag, str(src), "-o", str(out)],
                capture_output=True,
            ).returncode
            == 0
        )


def _reflectcpp_include() -> Path:
    if raw := os.environ.get("TAPEOUT_REFLECTCPP_INCLUDE"):
        return Path(raw)
    if raw := os.environ.get("FETCHCONTENT_SOURCE_DIR_REFLECTCPP"):
        return Path(raw) / "include"
    build = Path(os.environ.get("TAPEOUT_BUILD_DIR") or _CPP.parent / "build")
    return build / "_deps/reflectcpp-src/include"


def _nlohmann_json_include() -> Path | None:
    build = Path(os.environ.get("TAPEOUT_BUILD_DIR") or _CPP.parent / "build")
    cache = build / "CMakeCache.txt"
    if cache.is_file():
        for line in cache.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("nlohmann_json_DIR:") and "=" in line:
                dir_path = Path(line.split("=", 1)[1].strip())
                if (dir_path / "nlohmann/json.hpp").is_file():
                    return dir_path
                for parent in (dir_path, *dir_path.parents[:4]):
                    inc = parent / "include"
                    if (inc / "nlohmann/json.hpp").is_file():
                        return inc
                break
    for candidate in (
        Path("/opt/homebrew/include"),
        Path("/usr/local/include"),
        Path("/usr/include"),
    ):
        if (candidate / "nlohmann/json.hpp").is_file():
            return candidate
    return None


@dataclass(frozen=True, slots=True)
class _Toolchain:
    cxx: tuple[str, ...]
    cxxflags: tuple[str, ...]
    sanitize: bool
    reflectcpp: Path
    nlohmann_json: Path | None
    is_gnu: bool
    plugin_extra_compile: tuple[str, ...]
    plugin_extra_link: tuple[str, ...]

    @property
    def compiler_flags(self) -> tuple[str, ...]:
        flags = [*self.cxx, *self.cxxflags, "-std=c++20", "-fno-lto"]
        if sys.platform != "darwin":
            flags.append("-pthread")
        if self.sanitize:
            flags.extend(("-fsanitize=address,undefined", "-fno-omit-frame-pointer"))
        return tuple(flags)

    @property
    def base_compile(self) -> tuple[str, ...]:
        return (*self.compiler_flags, *_WARNINGS)

    @property
    def algebraic_flags(self) -> tuple[str, ...]:
        return (
            ("-fopenmp-simd", "-DTAPEOUT_OPENMP_SIMD") if self.is_gnu else ("-fno-signed-zeros",)
        )

    @property
    def board_compile(self) -> tuple[str, ...]:
        return (
            *self.base_compile,
            "-UNDEBUG",
            "-fPIC",
            "-fvisibility=hidden",
            "-fvisibility-inlines-hidden",
            *self.algebraic_flags,
            *self.plugin_extra_compile,
        )

    @property
    def link_flags(self) -> tuple[str, ...]:
        flags = [*self.cxx, *self.cxxflags, "-fno-lto"]
        if sys.platform != "darwin":
            flags.append("-pthread")
        if self.sanitize:
            flags.append("-fsanitize=address,undefined")
        return tuple(flags)

    @property
    def dl_libs(self) -> tuple[str, ...]:
        return () if sys.platform == "darwin" else ("-ldl",)

    @property
    def nlohmann_json_flags(self) -> tuple[str, ...]:
        # Passing -isystem /usr/include precedes C++ stdlib headers and breaks #include_next.
        if self.nlohmann_json is None or self.nlohmann_json == Path("/usr/include"):
            return ()
        return ("-isystem", str(self.nlohmann_json))

    @property
    def key_digest(self) -> str:
        parts = (
            *self.cxx,
            "|",
            *self.cxxflags,
            "|",
            str(self.sanitize),
            "|",
            str(self.reflectcpp),
            "|",
            str(self.nlohmann_json),
        )
        return hashlib.sha256("\0".join(parts).encode("utf-8")).hexdigest()[:16]


@functools.cache
def _build_toolchain(
    cxx: tuple[str, ...], cxxflags: tuple[str, ...], sanitize: bool,
    reflectcpp: Path, nlohmann_json: Path | None,
) -> _Toolchain:
    is_gnu = not _is_clang(cxx)
    probe_cmd = (*cxx, *cxxflags, "-std=c++20")
    has_asan = sanitize or any(
        f.startswith("-fsanitize=") and "address" in f for f in cxxflags
    )
    extra_compile: list[str] = []
    extra_link: list[str] = []
    if sys.platform == "darwin":
        if is_gnu and _probe_link_flag(probe_cmd, "-nodefaultexport"):
            extra_link.append("-nodefaultexport")
        elif not is_gnu and has_asan:
            extra_compile.extend(("-Xclang", "-fsanitize-address-use-odr-indicator"))
    elif _probe_compile_flag(probe_cmd, "-fno-gnu-unique"):
        extra_compile.append("-fno-gnu-unique")
    return _Toolchain(
        cxx, cxxflags, sanitize, reflectcpp, nlohmann_json, is_gnu,
        tuple(extra_compile), tuple(extra_link),
    )


def _current_toolchain(compiler: list[str] | None = None) -> _Toolchain:
    cxx = tuple(compiler or shlex.split(os.environ.get("CXX") or "clang++"))
    cxxflags = tuple(shlex.split(os.environ.get("CXXFLAGS", "")))
    raw_san = os.environ.get("TAPEOUT_SANITIZE", "OFF").strip().upper()
    sanitize = raw_san in {"ON", "1", "TRUE", "YES"}
    return _build_toolchain(
        cxx, cxxflags, sanitize, _reflectcpp_include(), _nlohmann_json_include()
    )


def _compiler() -> list[str]:
    return list(_current_toolchain().compiler_flags)


@functools.cache
def _cached_pch(
    name: str, header_body: str, compile_flags: tuple[str, ...], is_gnu: bool
) -> Path | None:
    """Build and cache a Clang precompiled header matching ``compile_flags``."""
    if is_gnu:
        return None
    digest = hashlib.sha256(
        "\0".join(("pch", name, header_body, *compile_flags)).encode("utf-8")
    ).hexdigest()[:16]
    header = _cache_dir() / f"{name}_{digest}.hpp"
    header.write_text(header_body, encoding="utf-8")
    return _compile_to(
        [*compile_flags, "-x", "c++-header", str(header)],
        _cache_dir() / f"{name}_{digest}.pch",
    )


def _params_pch(toolchain: _Toolchain) -> Path | None:
    """Shared Clang PCH for ``tapeout/detail/params.hpp`` across emit and server builds."""
    return _cached_pch(
        "params",
        "#include <tapeout/detail/params.hpp>\n",
        (*toolchain.board_compile, "-O0", f"-I{_CPP / 'include'}", *toolchain.nlohmann_json_flags),
        toolchain.is_gnu,
    )


@functools.cache
def _cached_board_obj(toolchain: _Toolchain) -> Path:
    src = _CPP / "src/board.cpp"
    return _compile_to(
        [*toolchain.base_compile, "-O2", "-fPIC", f"-I{_CPP / 'include'}", "-c", str(src)],
        _cache_dir() / f"board_{toolchain.key_digest}.o",
    )


@functools.cache
def _cached_registry_obj(toolchain: _Toolchain) -> Path:
    src = _CPP / "src/registry.cpp"
    return _compile_to(
        [
            *toolchain.compiler_flags,
            f"-I{_CPP / 'include'}",
            f"-I{_CPP / 'tests'}",
            "-isystem",
            str(toolchain.reflectcpp),
            *toolchain.nlohmann_json_flags,
            "-fPIC",
            "-c",
            str(src),
        ],
        _cache_dir() / f"registry_{toolchain.key_digest}.o",
    )


def frame(event: EventId, *items: NodeId | ExecutionItem) -> ExecutionFrame:
    return ExecutionFrame(event, tuple(NodeItem(i) if isinstance(i, int) else i for i in items))


def plan(graph: ExecutionGraph, *items: ExecutionItem) -> ExecutionPlan:
    schedule = ExecutionPlan(
        items, graph.node_types, graph.events, frozenset(graph.external_events)
    )
    schedule.validate(graph)
    return schedule


def dump_registry(tmp_path: Path, source: str, *, node_source: Path | None = None) -> Path:
    toolchain = _current_toolchain()
    reflectcpp = toolchain.reflectcpp
    if not (reflectcpp / "rfl/field_names_t.hpp").is_file():
        raise RuntimeError(
            f"reflect-cpp headers not found at {reflectcpp} (missing rfl/field_names_t.hpp). "
            "Configure CMake or set TAPEOUT_REFLECTCPP_INCLUDE to reflect-cpp/include."
        )
    common = (
        *toolchain.compiler_flags,
        f"-I{_CPP / 'include'}",
        f"-I{_CPP / 'tests'}",
        "-isystem",
        str(reflectcpp),
        *toolchain.nlohmann_json_flags,
    )
    registry_obj = _cached_registry_obj(toolchain)
    pch = _cached_pch(
        "registry",
        "#include <tapeout/registry.hpp>\n#include <iostream>\n",
        common,
        toolchain.is_gnu,
    )
    unit = tmp_path / "dump.cpp"
    unit.write_text(source, encoding="utf-8")
    unit_obj = tmp_path / "dump.o"
    pch_flags = ("-include-pch", str(pch)) if pch is not None else ()
    subprocess.run([*common, *pch_flags, "-c", str(unit), "-o", str(unit_obj)], check=True)
    link_inputs = [str(unit_obj), str(registry_obj)]
    if node_source is not None:
        node_obj = tmp_path / "node.o"
        subprocess.run([*common, "-c", str(node_source), "-o", str(node_obj)], check=True)
        link_inputs.append(str(node_obj))
    exe = tmp_path / "dump"
    subprocess.run([*toolchain.link_flags, *link_inputs, "-o", str(exe)], check=True)
    registry = tmp_path / "registry.json"
    registry.write_bytes(subprocess.check_output([exe]))
    return registry


def registry_with_constant_f64(
    base: RegistrySpec | None = None, *, include_f32: bool = False
) -> RegistrySpec:
    """Return ``base`` (defaulting to basic_registry.json) with ConstantF64 (and optional F32)."""
    target = load_registry_schema(REGISTRY_PATH) if base is None else base
    specs = [("F64", "double", "f64", "ConstantF64")]
    if include_f32:
        specs.append(("F32", "float", "f32", "ConstantF32"))
    extra = load_registry_schema({
        "schema_version": 2,
        "types": [{"name": t, "cpp_type": cpp, "kind": "builtin"} for t, cpp, _, _ in specs],
        "nodes": [{
            "name": name, "cpp_type": f"tapeout::{name}", "cpp_header": "tapeout/constant.hpp",
            "has_state": False,
            "nttp_params": [{"name": "value", "cpp_type": cpp, "type": scalar}],
            "methods": [{"kind": "init", "name": "init", "is_static": True, "ports": [{
                "name": "output", "access": "write", "kind": "scalar", "type": t, "immutable": True,
            }]}],
        } for t, cpp, scalar, name in specs],
    })
    types = target.types
    if include_f32 and "F32" not in target.type_map():
        types = (*types, extra.type_map()["F32"])
    return target.model_copy(update={"types": types, "nodes": (*target.nodes, *extra.nodes)})


def _compile_init(tmp_path: Path, bundle: Mapping[str, str]) -> subprocess.CompletedProcess[str]:
    """Compile only the translation unit that checks the board against its headers."""
    toolchain = _current_toolchain()
    board_dir = tmp_path / "board_init"
    board_dir.mkdir(exist_ok=True)
    for filename, text in bundle.items():
        (board_dir / filename).write_text(text, encoding="utf-8")
    return subprocess.run(
        [
            *toolchain.base_compile,
            "-iquote",
            str(board_dir),
            f"-I{tmp_path}",
            f"-I{_CPP / 'include'}",
            f"-I{_CPP / 'tests'}",
            *toolchain.nlohmann_json_flags,
            "-c",
            str(board_dir / "init.cpp"),
            "-o",
            str(board_dir / "init.o"),
        ],
        capture_output=True,
        text=True,
    )


def _compile_init_expect_failure(tmp_path: Path, bundle: Mapping[str, str]) -> str:
    proc = _compile_init(tmp_path, bundle)
    assert proc.returncode != 0, "expected init.cpp compilation to fail loudly"
    return proc.stderr


def _compile_init_expect_success(tmp_path: Path, bundle: Mapping[str, str]) -> None:
    proc = _compile_init(tmp_path, bundle)
    assert proc.returncode == 0, f"expected init.cpp to compile cleanly:\n{proc.stderr}"


def _compile_units(
    toolchain: _Toolchain, directory: Path, tmp_path: Path, files: Mapping[str, str],
    *, node_source: Path | None = None,
) -> list[Path]:
    units: list[Path] = []
    for filename, text in files.items():
        path = directory / filename
        path.write_text(text, encoding="utf-8")
        if path.suffix == ".cpp":
            units.append(path)
    flags = (
        *toolchain.board_compile, "-iquote", str(directory), f"-I{tmp_path}",
        f"-I{Path(__file__).parent}", f"-I{_CPP / 'include'}", f"-I{_CPP / 'tests'}",
        "-isystem", str(toolchain.reflectcpp), *toolchain.nlohmann_json_flags,
    )
    pch = _params_pch(toolchain) if "create.cpp" in files else None

    def compile_unit(unit: Path) -> Path:
        create = unit.name == "create.cpp"
        pch_flags = ("-include-pch", str(pch)) if create and pch else ()
        return _compile_to(
            [*flags, "-O0" if create else "-O2", *pch_flags, "-c", str(unit)],
            unit.with_suffix(".o"),
        )

    with ThreadPoolExecutor(max_workers=4) as pool:
        objects = list(pool.map(compile_unit, units))
    if node_source is not None:
        objects.append(_compile_to([*flags, "-O2", "-c", str(node_source)], directory / "node.o"))
    return objects


def _build_shared_board(
    toolchain: _Toolchain, directory: Path, bundle: Mapping[str, str],
    *, node_source: Path | None = None, extra_objects: Sequence[Path] = (),
) -> Path:
    directory.mkdir()
    objects = [*extra_objects, *_compile_units(
        toolchain, directory, directory.parent, bundle, node_source=node_source
    )]
    if sys.platform == "darwin":
        flags = ("-dynamiclib", "-Xlinker", "-exported_symbols_list", "-Xlinker",
                 str(directory / "exports.list"))
    else:
        flags = ("-shared", "-Xlinker", "--version-script", "-Xlinker",
                 str(directory / "exports.map"))
    return _compile_to(
        [*toolchain.link_flags, *flags, *toolchain.plugin_extra_link, *map(str, objects)],
        directory / "board.so",
    )


def compile_cpp(
    tmp_path: Path, source: str, *, shared: bool = False, link_host: bool = False,
    board_cxx: list[str] | None = None, host_cxx: list[str] | None = None,
    **boards: dict[str, str],
) -> None:
    """Compile the host and named bundles. Pass shared library paths to main in order."""
    toolchain = _current_toolchain(board_cxx)
    host = _current_toolchain(host_cxx) if host_cxx else toolchain
    sources = {"main.cpp": source}
    if not shared:
        sources["catalog.cpp"] = emit_catalog(list(boards))
    objects = _compile_units(host, tmp_path, tmp_path, sources)
    if link_host:
        objects.append(_cached_board_obj(host))
    libraries: list[Path] = []
    for name, files in boards.items():
        directory = tmp_path / name
        if shared:
            libraries.append(_build_shared_board(toolchain, directory, files))
        else:
            directory.mkdir()
            objects.extend(_compile_units(toolchain, directory, tmp_path, files))
    libs = host.dl_libs if shared or link_host else ()
    exe = _compile_to([*host.link_flags, *map(str, objects), *libs], tmp_path / "main")
    subprocess.run([exe, *libraries], check=True)
