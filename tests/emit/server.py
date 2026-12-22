"""Build an emitted shared board and send test transcripts to the C++ server."""

import json
import os
import subprocess
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from tests.emit import _reflectcpp_include

type Server = Callable[..., list[dict[str, Any]]]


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
    server = (build / "server.path").read_text(encoding="utf-8")
    plugin = (build / "plugin.path").read_text(encoding="utf-8")

    def run(
        commands: Sequence[dict[str, Any] | str], params: str | None = None
    ) -> list[dict[str, Any]]:
        args = [server, plugin]
        if params is not None:
            config = tmp_path / "params.json"
            config.write_text(params, encoding="utf-8")
            args.append(str(config))
        lines = (c if isinstance(c, str) else json.dumps(c, allow_nan=False) for c in commands)
        result = subprocess.run(
            args, input="".join(line + "\n" for line in lines), capture_output=True,
            encoding="utf-8", check=True, timeout=10,
        )
        replies = [json.loads(line) for line in result.stdout.splitlines()]
        assert len(replies) == len(commands), result.stderr
        return replies

    return run
