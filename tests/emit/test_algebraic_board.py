"""Algebraic nodes combine across calls. Other nodes still compute their own results in order."""

from pathlib import Path

from tapeout.ir import ExternalRef, Graph, NodeCall, OutputRef
from tapeout.ir.refs import Endpoint
from tapeout.registry import load_registry_schema
from tests.emit import dump_registry
from tests.emit.server import run_board


def test_only_algebraic_nodes_are_reordered(tmp_path: Path) -> None:
    registry = load_registry_schema(dump_registry(tmp_path, """\
#include <nodes/algebraic.hpp>
#include <tapeout/registry.hpp>
#include <iostream>

tapeout::Register<tapeout_test::AlgebraicAdd> add{};
tapeout::Register<tapeout_test::AlgebraicSubtract> subtract{};
tapeout::Register<tapeout_test::OrderedAdd> ordered{};
tapeout::Register<tapeout_test::CheckNumber> check{};
int main() { return tapeout::dump_registry(std::cout, std::cerr); }
"""))
    g = Graph()
    a, b = ExternalRef("a"), ExternalRef("b")
    for name in ("a", "b"):
        g.declare_scalar_external(name, "F64")

    def call(node: str, **inputs: Endpoint) -> OutputRef:
        return OutputRef(g.add_node(NodeCall(node, inputs=tuple(inputs.items()))), "out")

    difference = call("AlgebraicSubtract", a=a, b=b)
    total = call("OrderedAdd", a=a, b=b)
    check = call("CheckNumber", x=call("AlgebraicAdd", a=a, b=b)).node_id
    for name, value in {
        "cancelled": call("AlgebraicAdd", a=difference, b=b),
        "in_order": call("OrderedAdd", a=difference, b=b),
        # The algebraic reader may look through this sum, but can't change it.
        "total": total,
        "reader": call("AlgebraicSubtract", a=total, b=b),
        "input_ok": OutputRef(check, "input_ok"),
        "result_ok": OutputRef(check, "result_ok"),
    }.items():
        g.add_output_ref(name, value, type_name="F64")

    with run_board(tmp_path, g, registry) as board:
        # 1 - 1e100 rounds to -1e100. Adding 1e100 back in order loses the 1.
        board.set(a=1, b=1e100)
        board.call()
        assert board.get("cancelled") == 1
        assert board.get("in_order") == 0
        assert board.get("total") == 1e100
        assert board.get("input_ok") == board.get("result_ok") == 1

        for a_value, b_value in ((1, None), (None, 1), ("inf", "-inf")):
            board.set(a=a_value, b=b_value)
            board.call()
            assert board.get("input_ok") == board.get("result_ok") == 0
            assert board.get("in_order") is None
            assert board.get("total") is None
