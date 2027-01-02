"""Per-update state shared by a node's handlers."""

from dataclasses import replace

import pytest

from tapeout import Graph
from tapeout.compile import lower_board
from tapeout.emit import emit_board
from tapeout.registry import RegistrySpec, load_registry_schema
from tests.emit import dump_registry
from tests.emit._generated import generate_and_load
from tests.emit.server import BoardError, Server, build_server


@pytest.fixture(scope="module")
def registry(tmp_path_factory: pytest.TempPathFactory) -> RegistrySpec:
    return load_registry_schema(
        dump_registry(
            tmp_path_factory.mktemp("cleanup"),
            """\
#include <nodes/cleanup.hpp>
#include <tapeout/registry.hpp>
#include <iostream>

tapeout::Register<tapeout_test::TickVolume> volume{};
tapeout::Register<tapeout_test::ScratchCount> count{};
tapeout::Register<tapeout_test::CleanupCount> cleanups{};
int main() { return tapeout::dump_registry(std::cout, std::cerr); }
""",
        )
    )


@pytest.fixture(scope="module")
def cleanup_server(
    tmp_path_factory: pytest.TempPathFactory, registry: RegistrySpec
) -> Server:
    directory = tmp_path_factory.mktemp("cleanup_board")
    nodes = generate_and_load(directory, registry, name="cleanup_nodes")
    with Graph() as g:
        buy = nodes.F64.external("buy")
        sell = nodes.F64.external("sell")
        g.add_output("volume", nodes.TickVolume(buy=buy, sell=sell))
        g.add_output("count", nodes.ScratchCount(x=buy))

        buys = nodes.F64.external_tensor("buys", (2,))
        sells = nodes.F64.external_tensor("sells", (2,))
        g.add_output("mapped_volume", nodes.TickVolume.map(buy=buys, sell=sells))

        other = nodes.F64.external("other")
        many = nodes.F64.external_tensor("many", (64,))
        g.add_output("idle", nodes.CleanupCount(buy=other, sell=sell))
        for i in range(64):
            active = many[i].trigger_like(many)
            g.add_output(f"active_{i}", nodes.CleanupCount(buy=active, sell=other))
        g.add_trigger_group("many", [many])
    spec = lower_board(g, registry)
    slow = replace(spec.entries["many"], slow=True)
    spec = replace(spec, entries={**spec.entries, "many_slow": slow})
    return build_server(directory, emit_board(registry, spec, chunks_per_tu=1))


def test_cleanup_runs_after_construction_host_reads_and_a_failed_update(
    cleanup_server: Server,
) -> None:
    with cleanup_server.start() as board:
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


@pytest.mark.parametrize("group", ["many", "many_slow"])
def test_cleanup_runs_once_per_active_node_across_words(cleanup_server: Server, group: str) -> None:
    with cleanup_server.start() as board:
        board.set(many=[1] * 64, other=2)
        board.call(group)
        board.set(many=[3] * 64)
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


def test_mapped_cleanup_resets_every_element(cleanup_server: Server) -> None:
    with cleanup_server.start() as board:
        board.set(buys=[1, 2])
        board.call()
        board.set(buys=[3, 4])
        board.call()
        assert board.get("mapped_volume") == [3, 4]
