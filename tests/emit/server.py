"""Build a generated board and drive it live from a test."""

import functools
import json
import subprocess
import tempfile
import threading
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import IO

from tapeout import Graph
from tapeout.compile import compile_board, export_params_json
from tapeout.registry import RegistrySpec
from tests.emit import (
    _CPP,
    _build_shared_board,
    _cache_dir,
    _cached_board_obj,
    _compile_to,
    _compile_units,
    _current_toolchain,
    _Toolchain,
)

_TIMEOUT = 10

type JsonValue = None | bool | int | float | str | list[JsonValue] | dict[str, JsonValue]
type JsonObject = dict[str, JsonValue]


@dataclass(frozen=True, slots=True)
class _ServerRuntime:
    board_obj: Path
    server_obj: Path
    default_server: Path


@functools.cache
def _server_runtime(toolchain: _Toolchain) -> _ServerRuntime:
    rt_dir = _cache_dir() / f"server_rt_{toolchain.key_digest}"
    rt_dir.mkdir(parents=True, exist_ok=True)
    board_obj = _cached_board_obj(toolchain)
    includes = (
        f"-I{_CPP / 'include'}",
        "-isystem",
        str(toolchain.reflectcpp),
        *toolchain.nlohmann_json_flags,
    )
    sources = (
        (_CPP / "src/server.cpp", rt_dir / "server.o"),
        (_CPP / "src/server_main.cpp", rt_dir / "server_main.o"),
    )

    def compile_one(pair: tuple[Path, Path]) -> Path:
        src, dst = pair
        return _compile_to([*toolchain.base_compile, "-fPIC", *includes, "-c", str(src)], dst)

    with ThreadPoolExecutor(max_workers=2) as pool:
        server_obj, main_obj = list(pool.map(compile_one, sources))

    default_server = _compile_to(
        [*toolchain.link_flags, str(board_obj), str(server_obj), str(main_obj), *toolchain.dl_libs],
        rt_dir / "tapeout_server",
    )
    return _ServerRuntime(board_obj, server_obj, default_server)


def _build_custom_server(
    toolchain: _Toolchain, runtime: _ServerRuntime, main: Path, tmp_path: Path
) -> Path:
    resolved = main.resolve()
    main_obj = tmp_path / "main.o"
    subprocess.run(
        [
            *toolchain.base_compile,
            "-iquote",
            str(resolved.parent),
            f"-I{_CPP / 'include'}",
            f"-I{_CPP / 'tests'}",
            f"-I{tmp_path}",
            "-isystem",
            str(toolchain.reflectcpp),
            *toolchain.nlohmann_json_flags,
            "-c",
            str(resolved),
            "-o",
            str(main_obj),
        ],
        check=True,
    )
    server_exe = tmp_path / "test_server"
    subprocess.run(
        [
            *toolchain.link_flags,
            str(runtime.board_obj),
            str(runtime.server_obj),
            str(main_obj),
            *toolchain.dl_libs,
            "-o",
            str(server_exe),
        ],
        check=True,
    )
    return server_exe


class BoardError(Exception):
    """The board rejected a command. It is still running."""


class Board:
    """One running board. Its state lasts until the ``start`` block ends."""

    def __init__(self, process: subprocess.Popen[str], stderr: IO[str]) -> None:
        self._process = process
        self._stderr = stderr

    def set(self, /, **externals: object) -> None:
        """Set externals in order. ``None`` marks a pulse or an invalid value."""
        for name, value in externals.items():
            self._run("set_external", name=name, value=value)

    def call(self, group: str | None = None, *, cleanup: bool = True) -> None:
        """Run every trigger or one named group. Skip cleanup to see which events fired."""
        command = "call" if group is None else "call_group"
        if group is None:
            self._run(command if cleanup else f"{command}_main_only")
        else:
            self._run(command if cleanup else f"{command}_main_only", name=group)

    def cleanup(self) -> None:
        self._run("call_cleanup")

    def get(self, name: str) -> JsonValue:
        """Read a plain output. An invalid value is ``None``."""
        return self._run("get_output", name=name)["data"]

    def event(self, name: str) -> tuple[JsonValue, bool]:
        """Read an event output as its value and whether it fired."""
        reply = self._run("get_event", name=name)
        fired = reply["fired"]
        assert isinstance(fired, bool)
        return reply["data"], fired

    def _run(self, command: str, **fields: object) -> JsonObject:
        reply = self.send({"cmd": command, **fields})
        if reply["status"] != "ok":
            message = reply["message"]
            assert isinstance(message, str)
            raise BoardError(message)
        return reply

    def send(self, command: Mapping[str, object] | str) -> JsonObject:
        """Send one raw command and return the raw reply."""
        line = command if isinstance(command, str) else json.dumps(command, allow_nan=False)
        assert "\n" not in line, "send one command at a time"
        stdin, stdout = self._process.stdin, self._process.stdout
        assert stdin is not None and stdout is not None
        timed_out = False

        def stop() -> None:
            nonlocal timed_out
            timed_out = True
            self._process.kill()

        timer = threading.Timer(_TIMEOUT, stop)
        timer.start()
        try:
            stdin.write(line + "\n")
            stdin.flush()
            reply = stdout.readline()
        except BrokenPipeError:
            reply = ""
        finally:
            timer.cancel()
            timer.join()
        if timed_out:
            raise subprocess.TimeoutExpired(self._process.args, _TIMEOUT)
        if not reply:
            self._process.wait()
            raise self._exit_error()
        try:
            result: JsonObject = json.loads(reply)
        except json.JSONDecodeError as error:
            error.add_note(f"board wrote {reply!r} instead of a reply")
            raise
        return result

    def _exit_error(self) -> subprocess.CalledProcessError:
        return subprocess.CalledProcessError(
            self._process.returncode, self._process.args, stderr=self._read_stderr()
        )

    def _read_stderr(self) -> str:
        self._stderr.seek(0)
        return self._stderr.read()


@dataclass(frozen=True, slots=True)
class Server:
    """A built board. Every ``start`` runs it in a new process."""

    args: tuple[str, ...]

    @contextmanager
    def start(self, params: str | None = None) -> Iterator[Board]:
        with (
            tempfile.TemporaryFile("w+", encoding="utf-8", errors="replace") as stderr,
            tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".json") as config,
        ):
            args = list(self.args)
            if params is not None:
                config.write(params)
                config.flush()
                args.append(config.name)
            process = subprocess.Popen(
                args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr, encoding="utf-8"
            )
            board = Board(process, stderr)
            try:
                yield board
                extra, _ = process.communicate(timeout=_TIMEOUT)
                if process.returncode:
                    raise board._exit_error()
                assert not extra, f"unread output: {extra}"
            except BaseException as error:
                try:
                    process.communicate(timeout=1)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.communicate()
                error.add_note(
                    f"board exit status {process.returncode}, stderr:\n{board._read_stderr()}"
                )
                raise

    def exchange(
        self, commands: Sequence[Mapping[str, object] | str], params: str | None = None
    ) -> list[JsonObject]:
        """Send raw commands to a new board and return the raw replies."""
        with self.start(params) as board:
            return [board.send(command) for command in commands]


@dataclass(frozen=True, slots=True)
class PreparedServer:
    """A built board paired with its exported default parameters."""

    server: Server
    params_json: str

    @contextmanager
    def start(self, params: str | None = None) -> Iterator[Board]:
        with self.server.start(self.params_json if params is None else params) as board:
            yield board


@contextmanager
def run_board(
    tmp_path: Path, graph: Graph, registry: RegistrySpec, *, main: Path | None = None,
    node_source: Path | None = None,
) -> Iterator[Board]:
    """Compile and start ``graph`` with its own parameters."""
    server = build_server(
        tmp_path, compile_board(graph, registry), main=main, node_source=node_source
    )
    with server.start(export_params_json(graph)) as board:
        yield board


def build_server(
    tmp_path: Path, bundle: Mapping[str, str], *, main: Path | None = None,
    node_source: Path | None = None,
) -> Server:
    toolchain = _current_toolchain()
    runtime = _server_runtime(toolchain)
    server_exe = (
        runtime.default_server
        if main is None
        else _build_custom_server(toolchain, runtime, main, tmp_path)
    )

    plugin = _build_shared_board(toolchain, tmp_path / "board", bundle, node_source=node_source)
    return Server((str(server_exe), str(plugin)))


@functools.cache
def _interpreter_runtime(toolchain: _Toolchain) -> list[Path]:
    directory = _cache_dir() / f"interpreter_{toolchain.key_digest}"
    directory.mkdir()
    return _compile_units(toolchain, directory, directory, {
        name: f'#define TAPEOUT_INTERPRETER\n#include "{_CPP / "src" / name}"\n'
        for name in ("registry.cpp", "interpreter.cpp")
    })


def build_interpreter(tmp_path: Path, registration: str) -> Path:
    """Build a shared library of node implementations, independent of any graph."""
    toolchain = _current_toolchain()
    return _build_shared_board(toolchain, tmp_path / "plugin", {
        "nodes.cpp": "#define TAPEOUT_INTERPRETER\n" + registration,
        "exports.list": "_tapeout_interpreter_v4\n",
        "exports.map": "{ global: tapeout_interpreter_v4; local: *; };\n",
    }, extra_objects=_interpreter_runtime(toolchain))


def interpreted_server(plugin: Path, plan: Path, *, server: Server | None = None) -> Server:
    exe = server.args[0] if server else str(_server_runtime(_current_toolchain()).default_server)
    return Server((exe, "--interpret", str(plugin), str(plan)))
