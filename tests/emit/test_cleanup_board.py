"""Per-update state shared by a node's handlers."""

from pathlib import Path
from typing import Any

import pytest

from tapeout import Graph
from tapeout.codegen import generate_bundle
from tapeout.compile import compile_board
from tapeout.registry import RegistrySpec, load_registry_schema
from tests.emit import dump_registry
from tests.emit.server import BoardError, build_server, run_board
from tests.test_codegen import _import_module_from_path


@pytest.fixture(scope="module")
def registry(tmp_path_factory: pytest.TempPathFactory) -> RegistrySpec:
    return load_registry_schema(dump_registry(tmp_path_factory.mktemp("cleanup"), """\
#include <nodes/cleanup.hpp>
#include <tapeout/registry.hpp>
#include <iostream>

tapeout::Register<tapeout_test::TickVolume> volume{};
tapeout::Register<tapeout_test::ScratchCount> count{};
tapeout::Register<tapeout_test::CleanupCount> cleanups{};
int main() { return tapeout::dump_registry(std::cout, std::cerr); }
"""))


@pytest.fixture(scope="module")
def nodes(registry: RegistrySpec, tmp_path_factory: pytest.TempPathFactory) -> Any:
    path = tmp_path_factory.mktemp("cleanup") / "cleanup_nodes.py"
    path.write_text(generate_bundle(registry))
    return _import_module_from_path(path.stem, path)


def test_cleanup_runs_after_construction_host_reads_and_a_failed_update(
    tmp_path: Path, registry: RegistrySpec, nodes: Any,
) -> None:
    with Graph() as g:
        buy = nodes.F64.external("buy")
        sell = nodes.F64.external("sell")
        g.add_output("volume", nodes.TickVolume(buy=buy, sell=sell))
        g.add_output("count", nodes.ScratchCount(x=buy))

    with run_board(tmp_path, g, registry) as board:
        assert board.get("count") == 1
        board.set(buy=2, sell=3)
        board.call(cleanup=False)
        assert board.get("count") == 1
        assert board.get("volume") == 5

        board.set(buy=4)
        board.call()
        assert board.get("count") == 1
        assert board.get("volume") == 4

        board.set(sell=-1)
        with pytest.raises(BoardError, match="negative trade"):
            board.call()
        board.set(buy=1)
        board.call()
        assert board.get("volume") == 1


def test_cleanup_runs_once_per_active_node_across_words(
    tmp_path: Path, registry: RegistrySpec, nodes: Any,
) -> None:
    with Graph() as g:
        other = nodes.F64.external("other")
        buys = nodes.F64.external_tensor("buys", (64,))
        sell = nodes.F64.external("sell")
        g.add_output("idle", nodes.CleanupCount(buy=other, sell=sell))
        for i in range(64):
            buy = buys[i].trigger_like(buys)
            g.add_output(f"active_{i}", nodes.CleanupCount(buy=buy, sell=other))
        g.add_trigger_group("buys", [buys])

    server = build_server(tmp_path, compile_board(g, registry, chunks_per_tu=1))
    with server.start() as board:
        board.set(buys=[1] * 64, other=2)
        board.call("buys")
        board.set(buys=[3] * 64)
        board.call()
        assert board.get("idle") == 0
        assert board.get("active_63") == 1

        board.set(sell=4)
        board.call()
        assert board.get("idle") == 1
        board.set(other=5)
        board.call()
        assert board.get("active_0") == 2
        assert board.get("active_63") == 2


def test_mapped_cleanup_resets_every_element(
    tmp_path: Path, registry: RegistrySpec, nodes: Any,
) -> None:
    with Graph() as g:
        buys = nodes.F64.external_tensor("buys", (2,))
        sells = nodes.F64.external_tensor("sells", (2,))
        g.add_output("volume", nodes.TickVolume.map(buy=buys, sell=sells))

    with run_board(tmp_path, g, registry) as board:
        board.set(buys=[1, 2])
        board.call()
        board.set(buys=[3, 4])
        board.call()
        assert board.get("volume") == [3, 4]
