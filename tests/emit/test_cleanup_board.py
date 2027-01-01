"""Per-update state shared by a node's handlers."""

from typing import Any

import pytest

from tapeout import Graph
from tapeout.codegen import generate_bundle
from tapeout.registry import RegistrySpec, load_registry_schema
from tests.emit import dump_registry
from tests.test_codegen import _import_module_from_path


@pytest.fixture(scope="module")
def registry(tmp_path_factory: pytest.TempPathFactory) -> RegistrySpec:
    return load_registry_schema(dump_registry(tmp_path_factory.mktemp("cleanup"), """\
#include <nodes/cleanup.hpp>
#include <tapeout/registry.hpp>
#include <iostream>

tapeout::Register<tapeout_test::TickVolume> volume{};
int main() { return tapeout::dump_registry(std::cout, std::cerr); }
"""))


@pytest.fixture(scope="module")
def nodes(registry: RegistrySpec, tmp_path_factory: pytest.TempPathFactory) -> Any:
    path = tmp_path_factory.mktemp("cleanup") / "cleanup_nodes.py"
    path.write_text(generate_bundle(registry))
    return _import_module_from_path(path.stem, path)


def test_python_wires_a_node_with_cleanup(nodes: Any) -> None:
    with Graph() as g:
        buy = nodes.F64.external("buy")
        sell = nodes.F64.external("sell")
        volume = nodes.TickVolume(buy=buy, sell=sell)
        g.add_output("volume", volume)
        assert isinstance(volume, nodes.F64)
