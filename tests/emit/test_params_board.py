"""Runtime parameters from registration through generated bindings and native loading."""

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from tapeout import Graph
from tapeout.codegen import generate_bundle
from tapeout.compile import compile_board, export_params_json
from tapeout.prep import load_graph_json
from tapeout.registry import RegistrySpec, load_registry_schema
from tests.emit import _compile_init_expect_failure, dump_registry
from tests.emit.server import Server, build_server
from tests.test_codegen import _import_module_from_path


@pytest.fixture(scope="module")
def registry(tmp_path_factory: pytest.TempPathFactory) -> RegistrySpec:
    path = dump_registry(tmp_path_factory.mktemp("params"), """\
#include <nodes/params.hpp>
#include <tapeout/registry.hpp>
#include <iostream>

tapeout::Register<tapeout_test::Clamp> clamp{};

int main() { return tapeout::dump_registry(std::cout, std::cerr); }
""")
    return load_registry_schema(path)


def _bindings(directory: Path, registry: RegistrySpec) -> Any:
    path = directory / "param_nodes.py"
    path.write_text(generate_bundle(registry))
    return _import_module_from_path(path.stem, path)


def _graph(m: Any) -> Graph:
    with Graph() as g:
        x = m.F64.external("x")
        cfg = m.ClampConfig(band={"lo": -1, "hi": 3}, gain=m.string(scale=2), label="test")
        g.add_output("clamped", m.Clamp(x=x, cfg=cfg))
    return g


@pytest.fixture(scope="module")
def board(tmp_path_factory: pytest.TempPathFactory, registry: RegistrySpec) -> tuple[Server, str]:
    directory = tmp_path_factory.mktemp("board")
    graph = _graph(_bindings(directory, registry))
    saved = load_graph_json(graph.to_json())
    server = build_server(directory, compile_board(saved, registry, require_contracts=True))
    return server, export_params_json(graph)


def test_nested_struct_param_reaches_node(board: tuple[Server, str]) -> None:
    server, params = board
    with server.start(params) as b:
        b.set(x=9)
        b.call()
        assert b.get("clamped") == 6
        b.set(x=-5)
        b.call()
        assert b.get("clamped") == -2


@pytest.mark.parametrize(("band", "error"), [
    ({"lo": 0, "hi": "x"}, "band.hi: expected a number"),
    ({"hi": 2}, "band: missing field lo"),
    ({"lo": 0, "hi": 2, "mid": 1}, "band: unknown field mid"),
])
def test_bad_nested_param_names_path(
    board: tuple[Server, str], band: dict[str, object], error: str
) -> None:
    server, params = board
    records = json.loads(params)
    records[0]["value"]["band"] = band
    with pytest.raises(subprocess.CalledProcessError) as exc:
        server.exchange([], params=json.dumps(records))
    assert f"node {records[0]['node_id']}.{error}" in exc.value.stderr


def test_stale_nested_field_type_fails_build(tmp_path: Path, registry: RegistrySpec) -> None:
    raw = registry.model_dump(
        mode="json", by_alias=True, exclude_none=True, exclude={"fingerprint"}
    )
    raw["nodes"][0]["params"]["fields"][0]["fields"][1].update(type="f32", cpp_type="float")
    stale = load_registry_schema(raw)
    bundle = compile_board(_graph(_bindings(tmp_path, stale)), stale)
    message = "parameter struct tapeout_test::Band field hi: registry type f32 does not match"
    assert message in _compile_init_expect_failure(tmp_path, bundle)
