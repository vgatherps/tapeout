"""Build a generated board and drive it live from a test."""

import json
import os
import subprocess
import tempfile
import threading
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any

from tapeout import Graph
from tapeout.compile import compile_board, export_params_json
from tapeout.registry import RegistrySpec
from tests.emit import _reflectcpp_include

_TIMEOUT = 10


class BoardError(Exception):
    """The board rejected a command. It is still running."""


class Board:
    """One running board. Its state lasts until the ``start`` block ends."""

    def __init__(self, process: subprocess.Popen[str], stderr: IO[str]) -> None:
        self._process = process
        self._stderr = stderr

    def set(self, /, **externals: Any) -> None:
        """Set externals in order. ``None`` marks a pulse or an invalid value."""
        for name, value in externals.items():
            self._run("set_external", name=name, value=value)

    def call(self, group: str | None = None, *, cleanup: bool = True) -> None:
        """Run every trigger or one named group. Skip cleanup to see which events fired."""
        command = "call" if group is None else "call_group"
        name = {} if group is None else {"name": group}
        self._run(command if cleanup else f"{command}_main_only", **name)

    def cleanup(self) -> None:
        self._run("call_cleanup")

    def get(self, name: str) -> Any:
        """Read a plain output. An invalid value is ``None``."""
        return self._run("get_output", name=name)["data"]

    def event(self, name: str) -> tuple[Any, bool]:
        """Read an event output as its value and whether it fired."""
        reply = self._run("get_event", name=name)
        return reply["data"], reply["fired"]

    def _run(self, command: str, **fields: Any) -> dict[str, Any]:
        reply = self.send({"cmd": command, **fields})
        if reply["status"] != "ok":
            raise BoardError(reply["message"])
        return reply

    def send(self, command: dict[str, Any] | str) -> dict[str, Any]:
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
            result: dict[str, Any] = json.loads(reply)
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


@dataclass(frozen=True)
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
        self, commands: Sequence[dict[str, Any] | str], params: str | None = None
    ) -> list[dict[str, Any]]:
        """Send raw commands to a new board and return the raw replies."""
        with self.start(params) as board:
            return [board.send(command) for command in commands]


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
    source = Path(__file__).resolve().parents[2]
    board = tmp_path / "board"
    board.mkdir()
    for name, text in bundle.items():
        (board / name).write_text(text, encoding="utf-8")

    (tmp_path / "CMakeLists.txt").write_text("""\
cmake_minimum_required(VERSION 3.24)
project(board_test LANGUAGES CXX)
add_subdirectory("${TAPEOUT_SOURCE_DIR}" tapeout)
tapeout_add_board(plugin DIRECTORY board)
if(NODE_SOURCE)
    target_sources(plugin PRIVATE "${NODE_SOURCE}")
endif()
target_compile_options(plugin PRIVATE $<TARGET_PROPERTY:tapeout_server,COMPILE_OPTIONS>)
target_link_options(plugin PRIVATE $<TARGET_PROPERTY:tapeout_testing,INTERFACE_LINK_OPTIONS>)
target_include_directories(plugin PRIVATE
    "${TAPEOUT_SOURCE_DIR}/cpp/tests" "${CMAKE_CURRENT_SOURCE_DIR}")
if(SERVER_MAIN)
    add_executable(test_server "${SERVER_MAIN}")
    target_include_directories(test_server PRIVATE
        "${TAPEOUT_SOURCE_DIR}/cpp/tests" "${CMAKE_CURRENT_SOURCE_DIR}")
    target_compile_options(test_server PRIVATE $<TARGET_PROPERTY:tapeout_server,COMPILE_OPTIONS>)
    target_link_libraries(test_server PRIVATE tapeout_testing)
    set(server test_server)
else()
    set(server tapeout_server)
endif()
add_custom_target(run_files DEPENDS plugin ${server})
file(GENERATE OUTPUT server.path CONTENT "$<TARGET_FILE:${server}>")
file(GENERATE OUTPUT plugin.path CONTENT "$<TARGET_FILE:plugin>")
""", encoding="utf-8")
    build = tmp_path / "build"
    subprocess.run([
        "cmake", "-G", "Ninja", "-S", tmp_path, "-B", build,
        f"-DTAPEOUT_SOURCE_DIR={source}",
        f"-DTAPEOUT_SANITIZE={os.environ.get('TAPEOUT_SANITIZE', 'OFF')}",
        f"-DFETCHCONTENT_SOURCE_DIR_REFLECTCPP={_reflectcpp_include().parent}",
        f"-DSERVER_MAIN={main.resolve() if main else ''}",
        f"-DNODE_SOURCE={node_source.resolve() if node_source else ''}",
    ], check=True, env={"CXX": "clang++", **os.environ})
    subprocess.run([
        "cmake", "--build", build, "--parallel", "4", "--target", "run_files",
    ], check=True)
    return Server(tuple(
        (build / f"{name}.path").read_text(encoding="utf-8") for name in ("server", "plugin")
    ))
