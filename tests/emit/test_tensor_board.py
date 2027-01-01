"""Tensor ports from a C++ registry through the Python graph and native server."""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Callable, Iterator
from dataclasses import replace
from enum import IntEnum
from pathlib import Path
from types import ModuleType

import pytest

from tapeout import EventRef, ExternalRef, Graph, NodeCall, OutputRef, Scalar
from tapeout.codegen import MagicSpec
from tapeout.compile import compile_board, export_params_json, lower_board
from tapeout.emit import Buffer, Ref, emit_board
from tapeout.ir import EventTensorSpec
from tapeout.ir.nodes import TensorGather
from tapeout.registry import RegistrySpec, StructuralScalar, load_registry_schema
from tapeout.types import Tensor
from tests.emit import (
    _CPP,
    _compile_init_expect_failure,
    _compile_init_expect_success,
    compile_cpp,
    dump_registry,
)
from tests.emit._generated import generate_and_load
from tests.emit.server import Board, PreparedServer, build_server, run_board


@pytest.fixture(scope="module")
def registry_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return dump_registry(
        tmp_path_factory.mktemp("tensor_boards"),
        """\
#include "nodes/basic.hpp"
#include "nodes/tensors.hpp"
#include <tapeout/constant.hpp>
#include <tapeout/registry.hpp>
#include <iostream>

tapeout::RegisterFamily<tapeout_test::DotTensor> dot{};
tapeout::RegisterFamily<tapeout_test::RollingTensor> rolling{};
tapeout::Register<tapeout_test::SwapPair> swap_pair{};
tapeout::RegisterFamily<tapeout_test::BarBuilder> bars{};
tapeout::Register<tapeout_test::OrderBook> order_book{};
tapeout::Register<tapeout_test::Quote> quote{};
tapeout::RegisterFamily<tapeout_test::MatMul> matmul{};
tapeout::RegisterFamily<tapeout_test::RowSums> rows{};
tapeout::Register<tapeout_test::Sum> sum{};
tapeout::Register<tapeout_test::ReverseThree> reverse{};
tapeout::Register<tapeout_test::CornerDifference> corners{};
tapeout::Register<tapeout_test::Snapshot> snapshot{};
tapeout::Register<tapeout_test::ScalarSnapshot> scalar_snapshot{};
tapeout::Register<tapeout_test::Add> add{};
tapeout::Register<tapeout_test::ThresholdAlert> alert{};
tapeout::RegisterFamily<tapeout_test::Unpack> unpack{};
tapeout::Register<tapeout::RuntimeConstantF64> constant{};

int main() { return tapeout::dump_registry(std::cout, std::cerr); }
""",
        node_source=_CPP / "tests/nodes/sum.cpp",
    )


@pytest.fixture(scope="module")
def registry(registry_path: Path) -> RegistrySpec:
    return load_registry_schema(registry_path)


@pytest.fixture(scope="module")
def m(registry_path: Path) -> ModuleType:
    return generate_and_load(registry_path.parent, registry_path, name="tensor_boards")


# --- Tensor registry & factory checks (merged from test_tensor_registry.py) ---


def test_mixed_matrix_dimensions(registry_path: Path) -> None:
    nodes = json.loads(registry_path.read_text())["nodes"]
    method = next(node for node in nodes if node["name"] == "RowSums")["methods"][0]
    assert method["event_port"] == "a"
    assert method["ports"][0]["kind"] == "event_tensor_payload"
    assert method["ports"][0]["dims"] == ["R", None]


@pytest.mark.parametrize(
    ("name", "dims"),
    [
        ("DotTensor", {"a": ["n"], "b": ["n"]}),
        ("ReverseThree", {"x": [3], "out": [3]}),
        ("MatMul", {"a": ["M", "K"], "b": ["K", "N"], "out": ["M", "N"]}),
        ("Sum", {"x": [None]}),
    ],
)
def test_dump_tensor_dimensions(
    registry_path: Path, name: str, dims: dict[str, list[int | str | None]]
) -> None:
    nodes = json.loads(registry_path.read_text())["nodes"]
    ports = next(node for node in nodes if node["name"] == name)["methods"][0]["ports"]
    assert {p["name"]: (p["ndim"], p["dims"]) for p in ports if p["kind"] == "tensor"} == {
        key: (len(shape), shape) for key, shape in dims.items()
    }


def test_literal_vector_size(m: ModuleType) -> None:
    with Graph():
        assert m.ReverseThree(m.F64.external_tensor("x", (3,))).shape == (3,)
        with pytest.raises(ValueError, match=r"expects dim\[0\] == 3"):
            m.ReverseThree(m.F64.external_tensor("y", (4,)))


def test_infer_element_argument_and_tensor_length(m: ModuleType) -> None:
    with Graph():
        x = m.Vec.external_tensor("x", (7,), d=3)
        assert m.Unpack(x).shape == (3, 7)


def test_dot_rejects_conflicting_lengths(m: ModuleType) -> None:
    with Graph():
        a = m.F64.external_tensor("a", (32,))
        b = m.F64.external_tensor("b", (16,))
        with pytest.raises(ValueError, match="conflicting bindings"):
            m.DotTensor(a=a, b=b)


def test_dynamic_columns_are_independent(m: ModuleType) -> None:
    with Graph():
        a = m.F64.external_tensor("a", (3, 5))
        b = m.F64.external_tensor("b", (3, 7))
        assert m.RowSums(a=a, b=b).shape == (3,)
        assert m.RowSums(a=a, b=b.trigger_like(a)).ref == m.RowSums(a=a, b=b).ref


def test_window_preserves_external_trigger_and_data(m: ModuleType) -> None:
    with Graph() as g:
        x = m.F64.external_tensor("x", (32,))
        y = m.RollingTensor(x=x, window=100)
        assert y.shape == (32,)
        assert isinstance(y.ref, OutputRef) and isinstance(x.ref, EventRef)
        call = g.nodes[y.ref.node_id]
        assert isinstance(call, NodeCall)
        assert call.tensor_events == (("x", EventTensorSpec(x.ref, (32,))),)


def test_window_samples_plain_data_on_another_trigger(m: ModuleType) -> None:
    with Graph() as g:
        x = m.F64.external_tensor("x", (32,))
        tick = m.F64.external("tick")
        data = m.RollingTensor(x=x, window=2)
        y = m.RollingTensor(x=data.trigger_like(tick), window=5)
        assert isinstance(y.ref, OutputRef) and isinstance(data.ref, OutputRef)
        call = g.nodes[y.ref.node_id]
        assert isinstance(call, NodeCall)
        sampled = EventRef(trigger=ExternalRef("tick"), data=data.ref)
        assert call.tensor_events == (("x", EventTensorSpec(sampled, (32,))),)


def test_window_rejects_plain_data(m: ModuleType) -> None:
    with Graph():
        x = m.F64.external_tensor("x", (32,))
        data = m.RollingTensor(x=x, window=2)
        with pytest.raises(TypeError, match="event port 'x' requires an event"):
            m.RollingTensor(x=data, window=5)


# --- Batched board 1: events, rolling windows, and sampling ---


@pytest.fixture(scope="module")
def event_server(
    tmp_path_factory: pytest.TempPathFactory, registry: RegistrySpec, m: ModuleType
) -> PreparedServer:
    with Graph() as g:
        # BarBuilder
        bar = m.BarBuilder(trade=m.F64.external_tensor("trade", (2,)))
        g.add_output("bar", bar)
        g.add_output("first", bar[0])
        g.add_output("values", bar[:])
        g.add_output("sum", m.RollingTensor(x=bar, window=2))
        g.add_output("dot", m.DotTensor(a=bar, b=bar))

        # OrderBook (two writers)
        bid = m.F64.external_tensor("bid", (2,))
        ask = m.F64.external_tensor("ask", (2,))
        book = m.OrderBook(bid=bid, ask=ask)
        g.add_output("book", book)
        g.add_output("book_sum", m.RollingTensor(x=book[:, 1].trigger_like(book), window=2))

        # Quote (scalar and matrix event outputs)
        quote = m.Quote(price=m.F64.external("price"))
        assert isinstance(quote.mid, m.F64) and not quote.mid.is_event
        assert quote.book.is_event and quote.book.shape == (2, 1)
        assert quote.book.element_type is m.F64
        g.add_output("mid", quote.mid)
        g.add_output("quote_book", quote.book)

        # Rolling dot only advances on rx
        rx = m.F64.external_tensor("rx", (32,))
        ry = m.RollingTensor(x=rx, window=100)
        g.add_output("rz", m.DotTensor(a=rx, b=ry))
        g.add_output("other", m.F64.external("other"))

        # Float vector samples on double tick
        fx = m.F32.external_tensor("fx", (2,))
        ftick = m.F64.external("ftick")
        g.add_output("swapped", m.SwapPair(x=fx.trigger_like(ftick)))

        # Window samples current data once per tick
        wx = m.F64.external_tensor("wx", (2,))
        wtick = m.F64.external("wtick")
        g.add_output("wsum", m.RollingTensor(x=wx.trigger_like(wtick), window=2))

        # Unexported tensor survives between updates
        hx = m.F64.external_tensor("hx", (2,))
        htick = m.F64.external("htick")
        held = m.RollingTensor(x=hx.trigger_like(htick), window=1)
        g.add_output("hdot", m.DotTensor(a=hx, b=held))

        # Event samples column and scalar node reads element
        cx = m.F64.external_tensor("cx", (3, 4))
        ctick = m.F64.external("ctick")
        cy = m.RollingTensor(x=cx[:, 1:3].reshape(6).trigger_like(ctick), window=1)
        g.add_output("sample", cy)
        g.add_output("csum", m.Add(a=cy[3], b=cy[0]))

    server = build_server(tmp_path_factory.mktemp("event_boards"), compile_board(g, registry))
    return PreparedServer(server, export_params_json(g))


@pytest.fixture
def event_board(event_server: PreparedServer) -> Iterator[Board]:
    with event_server.start() as board:
        yield board


def test_tensor_handler_runs_once_only_when_triggered(event_board: Board) -> None:
    event_board.set(trade=[0, 7])
    event_board.call()
    assert event_board.get("sum") == [None, None]
    event_board.set(trade=[2, 3])
    event_board.call()
    assert event_board.get("sum") == [2, 3]
    event_board.set(trade=[0, 9])
    event_board.call()
    assert event_board.get("sum") == [2, 3]


def test_tensor_event_cleanup_keeps_values(event_board: Board) -> None:
    event_board.set(trade=[2, 3])
    event_board.call(cleanup=False)
    assert event_board.event("bar") == ([2, 3], True)
    event_board.cleanup()
    assert event_board.event("bar") == ([2, 3], False)


def test_exported_tensor_event_buffer_reports_writes_and_fires(event_board: Board) -> None:
    event_board.set(trade=[0, 7])
    event_board.call(cleanup=False)
    assert event_board.event("bar") == ([0, 7], False)
    event_board.set(trade=[2, 3])
    event_board.call(cleanup=False)
    assert event_board.event("bar") == ([2, 3], True)


def test_plain_tensor_input_reads_untriggered_write(event_board: Board) -> None:
    event_board.set(trade=[0, 7])
    event_board.call()
    assert event_board.get("dot") == 49


def test_tensor_event_element_and_slice_export_plain_values(event_board: Board) -> None:
    event_board.set(trade=[2, 3])
    event_board.call(cleanup=False)
    assert event_board.get("first") == 2
    assert event_board.get("values") == [2, 3]
    event_board.set(trade=[0, 7])
    event_board.call(cleanup=False)
    assert event_board.get("first") == 0
    assert event_board.get("values") == [0, 7]


def test_two_writers_fire_once_with_the_latest_column(event_board: Board) -> None:
    event_board.set(bid=[9, 2], ask=[11, 4])
    event_board.call(cleanup=False)
    assert event_board.event("book") == ([9, 2, 11, 4], True)
    assert event_board.get("book_sum") == [11, 4]
    event_board.set(bid=[10, 3])
    event_board.call(cleanup=False)
    assert event_board.event("book") == ([10, 3, 11, 4], True)
    assert event_board.get("book_sum") == [22, 8]
    event_board.set(ask=[12, 5])
    event_board.call(cleanup=False)
    assert event_board.event("book") == ([10, 3, 12, 5], True)
    assert event_board.get("book_sum") == [23, 9]


def test_tensor_event_cannot_be_placed_in_a_gather(
    registry: RegistrySpec, m: ModuleType
) -> None:
    with Graph() as g:
        bar = m.BarBuilder(trade=m.F64.external_tensor("trade", (2,)))
        g.add_output("reversed", Tensor.from_1d([bar[1], bar[0]]))
    spec = lower_board(g, registry)
    (gather,) = spec.buffers
    assert isinstance(bar.ref, EventRef) and isinstance(bar.ref.data, OutputRef)
    with pytest.raises(ValueError, match="cannot place (event|tensor) output"):
        emit_board(registry, replace(spec, in_place={bar.ref.data: Ref(gather, 0)}))


def test_scalar_and_matrix_event_outputs(event_board: Board) -> None:
    event_board.set(price=10)
    event_board.call(cleanup=False)
    assert event_board.get("mid") == 10
    assert event_board.event("quote_book") == ([9, 11], True)


def test_rolling_dot_only_advances_on_x(event_board: Board) -> None:
    assert event_board.get("rz") is None
    event_board.set(rx=[1] * 32)
    event_board.call()
    assert event_board.get("rz") == 32
    event_board.set(other=7)
    event_board.call()
    assert event_board.get("rz") == 32
    event_board.set(rx=[2] * 32)
    event_board.call()
    assert event_board.get("rz") == 192


def test_float_vector_samples_on_double_tick(event_board: Board) -> None:
    event_board.set(fx=[1.5, -2.25])
    event_board.call()
    assert event_board.get("swapped") == [None, None]
    event_board.set(ftick=1)
    event_board.call()
    assert event_board.get("swapped") == [-2.25, 1.5]


def test_window_samples_current_data_once_per_tick(event_board: Board) -> None:
    event_board.set(wx=[2, 3])
    event_board.call()
    assert event_board.get("wsum") == [None, None]
    event_board.set(wtick=1)
    event_board.call()
    assert event_board.get("wsum") == [2, 3]
    event_board.set(wx=[4, 5])
    event_board.call()
    assert event_board.get("wsum") == [2, 3]
    event_board.set(wtick=1)
    event_board.call()
    assert event_board.get("wsum") == [6, 8]
    event_board.set(wtick=1)
    event_board.call()
    assert event_board.get("wsum") == [8, 10]


def test_unexported_tensor_survives_between_updates(event_board: Board) -> None:
    event_board.set(hx=[2, 3], htick=1)
    event_board.call()
    event_board.set(hx=[5, 7])
    event_board.call()
    assert event_board.get("hdot") == 31


def test_event_samples_column_and_scalar_node_reads_element(event_board: Board) -> None:
    event_board.set(cx=list(range(1, 13)))
    event_board.call()
    assert event_board.get("csum") is None
    event_board.set(ctick=1)
    event_board.call()
    assert event_board.get("sample") == [4, 5, 6, 7, 8, 9]
    assert event_board.get("csum") == 11


# --- Batched board 2: rolling window parameter overrides & creation validation ---


@pytest.fixture(scope="module")
def rolling_board(
    tmp_path_factory: pytest.TempPathFactory, registry: RegistrySpec, m: ModuleType
) -> PreparedServer:
    with Graph() as g:
        x = m.F64.external_tensor("x", (2,))
        g.add_output("a", m.RollingTensor(x=x, window=1))
        g.add_output("b", m.RollingTensor(x=x, window=2))

    spec = lower_board(g, registry)
    a, b = spec.instances.values()
    assert a.nttp_args == b.nttp_args == {"n": StructuralScalar("u64", 2)}
    server = build_server(tmp_path_factory.mktemp("rolling"), emit_board(registry, spec))
    return PreparedServer(server, export_params_json(g))


def test_two_windows_share_a_type_and_can_change_at_creation(
    rolling_board: PreparedServer,
) -> None:
    defaults = rolling_board.params_json
    params = json.loads(defaults)
    params[0]["value"] = 3
    for config, expected in [(defaults, [4, 5]), (json.dumps(params), [7, 10])]:
        with rolling_board.start(config) as board:
            board.set(x=[1, 2])
            board.call()
            board.set(x=[2, 3])
            board.call()
            board.set(x=[4, 5])
            board.call()
            assert board.get("a") == expected
            assert board.get("b") == [6, 8]


def test_zero_window_rejected_at_board_creation(rolling_board: PreparedServer) -> None:
    params = json.loads(rolling_board.params_json)
    params[1]["value"] = 0
    with (
        pytest.raises(subprocess.CalledProcessError) as failure,
        rolling_board.start(json.dumps(params)),
    ):
        pass
    assert failure.value.returncode == 1
    assert "RollingTensor window must be positive" in failure.value.stderr


# --- Batched board 3: matrices, views, gathers, and out-of-line Sum ---


@pytest.fixture(scope="module")
def matrix_server(
    tmp_path_factory: pytest.TempPathFactory, registry: RegistrySpec, m: ModuleType
) -> PreparedServer:
    with Graph() as g:
        # One out-of-line Sum at two lengths
        s5 = m.F64.external_tensor("s5", (5,))
        g.add_output("five", m.Sum(s5))
        g.add_output(
            "seven", m.Sum(Tensor.from_1d([s5[0], s5[1], s5[2], s5[3], s5[4], s5[1], s5[4]]))
        )

        # Dynamic matrix receives rows then columns
        cd = m.F64.external_tensor("cd", (2, 3))
        g.add_output("difference", m.CornerDifference(cd))

        # Output buffer is column-major and separate from inputs
        ma = m.F64.external_tensor("ma", (2, 2))
        square = m.MatMul(a=ma, b=ma)
        g.add_output("square", square)
        mdata = m.F64.external_tensor("mdata", (2, 3))
        g.add_output("rows", m.RowSums(a=mdata, b=square))

        # MatMul elements, columns, and reshape
        ca = m.F64.external_tensor("ca", (3, 1))
        cb = m.F64.external_tensor("cb", (1, 4))
        c = m.MatMul(a=ca, b=cb)
        g.add_output("element", c[1, 2])
        g.add_output("column_sum", m.Sum(x=c[:, 1]))
        g.add_output("total", m.Sum(x=c.reshape(12)))
        g.add_output("corners", Tensor.from_1d([c[0, 0], c[2, 3]]))
        g.add_output("c", c)
        g.add_output("col", c[:, 1])
        g.add_output("one", c[1:2, 2])
        g.add_output("block", c[:, 1:3].reshape(6)[1:5])

        # Gather from output refreshes in both groups
        ga = m.F64.external_tensor("ga", (3, 1))
        gb = m.F64.external_tensor("gb", (1, 4))
        gc = m.MatMul(a=ga, b=gb)
        g.add_trigger_group("left", [ga])
        g.add_trigger_group("right", [gb])
        g.add_output("pair", Tensor.from_1d([gc.T[2, 1], gc[2, 3]]))

        # Scalar through transpose and irregular reshape
        tx = m.F64.external_tensor("tx", (3, 4))
        g.add_output("transposed", tx.T[0, 1])
        g.add_output("flat", tx.T.reshape(12)[5])
        g.add_output("run", tx[:2, 1:3].reshape(4)[2:])

        # Gather slice ignores updates to other slots
        gx, gy = m.F64.external("gx"), m.F64.external("gy")
        dense: Tensor[Scalar, tuple[int]] = Tensor(
            m.F64, g, spec=Tensor.from_1d([gx, gy]).spec
        )
        gtotal = m.Sum(x=dense[:1])
        alert = m.ThresholdAlert(value=gtotal, threshold=m.RuntimeConstantF64(value=0.0))
        g.add_output("alert", alert.alert)
        g.add_output("both", dense)

        # Views of a shared gather (row and transpose each need their own -> 3 gathers)
        gathers_before = sum(isinstance(node, TensorGather) for node in g.nodes.values())
        vx = [m.F64.external(f"vx{i}") for i in range(6)]
        mat = Tensor.from_2d([[vx[0], vx[3]], [vx[1], vx[4]], [vx[2], vx[5]]])
        views: dict[str, tuple[Tensor[Scalar, tuple[int, ...]], int]] = {
            "v_column": (mat[:, 1], 3),
            "v_middle": (mat.reshape(6)[1:5], 4),
            "v_wide": (mat.reshape(2, 3), 6),
            "v_row": (mat[1, :], 2),
            "v_flipped": (mat.T, 6),
        }
        for name, (view, count) in views.items():
            g.add_output(name, view)
            g.add_output(f"{name}_sum", m.Sum(x=view.reshape(count)))
        gathers_after = sum(isinstance(node, TensorGather) for node in g.nodes.values())
        assert gathers_after - gathers_before == 3

    server = build_server(
        tmp_path_factory.mktemp("matrix_boards"),
        compile_board(g, registry),
        node_source=_CPP / "tests/nodes/sum.cpp",
    )
    return PreparedServer(server, export_params_json(g))


@pytest.fixture
def matrix_board(matrix_server: PreparedServer) -> Iterator[Board]:
    with matrix_server.start() as board:
        yield board


def test_one_out_of_line_sum_at_two_lengths(matrix_board: Board) -> None:
    matrix_board.set(s5=[1, 2, 3, 4, 5])
    matrix_board.call()
    assert matrix_board.get("five") == 15
    assert matrix_board.get("seven") == 22


def test_dynamic_matrix_receives_rows_then_columns(matrix_board: Board) -> None:
    matrix_board.set(cd=[1, 2, 3, 4, 5, 6])
    matrix_board.call()
    assert matrix_board.get("difference") == 5 - 2


def test_output_buffer_is_column_major_and_separate_from_inputs(matrix_board: Board) -> None:
    matrix_board.set(ma=[1, 2, 3, 4], mdata=[1, 2, 3, 4, 5, 6])
    matrix_board.call()
    assert matrix_board.get("square") == [7, 10, 15, 22]
    assert matrix_board.get("rows") == [31, 44]


def test_matmul_elements_columns_and_reshape(matrix_board: Board) -> None:
    values = [1, 2, 3, 10, 20, 30, 100, 200, 300, 1000, 2000, 3000]
    matrix_board.set(ca=[1, 2, 3], cb=[1, 10, 100, 1000])
    matrix_board.call()
    assert matrix_board.get("element") == 200
    assert matrix_board.get("column_sum") == 60
    assert matrix_board.get("total") == 6666
    assert matrix_board.get("corners") == [1, 3000]
    assert matrix_board.get("c") == values
    assert matrix_board.get("col") == [10, 20, 30]
    assert matrix_board.get("one") == [200]
    assert matrix_board.get("block") == [20, 30, 100, 200]


def test_gather_from_output_refreshes_in_both_groups(matrix_board: Board) -> None:
    matrix_board.set(ga=[1, 2, 3], gb=[1, 10, 100, 1000])
    matrix_board.call()
    assert matrix_board.get("pair") == [200, 3000]
    matrix_board.set(ga=[4, 5, 6])
    matrix_board.call("left")
    assert matrix_board.get("pair") == [500, 6000]
    matrix_board.set(gb=[2, 20, 200, 2000])
    matrix_board.call("right")
    assert matrix_board.get("pair") == [1000, 12000]


def test_scalar_through_transpose_and_irregular_reshape(matrix_board: Board) -> None:
    matrix_board.set(tx=list(range(1, 13)))
    matrix_board.call()
    assert matrix_board.get("transposed") == 2
    assert matrix_board.get("flat") == 5
    assert matrix_board.get("run") == [7, 8]


def test_gather_slice_ignores_updates_to_other_slots(matrix_board: Board) -> None:
    matrix_board.set(gx=3)
    matrix_board.call(cleanup=False)
    assert matrix_board.event("alert") == (3, True)
    matrix_board.set(gy=7)
    matrix_board.call(cleanup=False)
    assert matrix_board.event("alert") == (3, False)
    assert matrix_board.get("both") == [3, 7]
    matrix_board.set(gx=5)
    matrix_board.call(cleanup=False)
    assert matrix_board.event("alert") == (5, True)


def test_views_of_a_shared_gather(matrix_board: Board) -> None:
    expected = {
        "v_column": [3, 4, 5],
        "v_middle": [1, 2, 3, 4],
        "v_wide": [0, 1, 2, 3, 4, 5],
        "v_row": [1, 4],
        "v_flipped": [0, 3, 1, 4, 2, 5],
    }
    matrix_board.set(**{f"vx{i}": i for i in range(6)})
    matrix_board.call(cleanup=False)
    for name, values in expected.items():
        assert matrix_board.get(name) == values
        assert matrix_board.get(f"{name}_sum") == sum(values)


# --- Batched board 4: init-time snapshots & gather readiness ---


@pytest.fixture(scope="module")
def init_server(
    tmp_path_factory: pytest.TempPathFactory, registry: RegistrySpec, m: ModuleType
) -> PreparedServer:
    with Graph() as g:
        # Init reads element only after its producer
        v1 = [m.RuntimeConstantF64(value=float(i)) for i in range(4)]
        y1 = m.Snapshot(Tensor.from_1d(v1))
        g.add_output("last", m.ScalarSnapshot(y1[3]))

        # Init checks only selected gather slots
        v2 = [m.RuntimeConstantF64(value=float(i)) for i in range(4)]
        late = m.Add(a=v2[0], b=v2[1])
        gathered = Tensor.from_1d([late, *v2, late])
        dense: Tensor[Scalar, tuple[int]] = Tensor(m.F64, g, spec=gathered.materialize())
        g.add_output("copy", m.Snapshot(dense[1:5]))
        g.add_output("tail", dense[3:5])

        # Init reads gather and node output
        a = m.RuntimeConstantF64(value=2.0)
        b = m.RuntimeConstantF64(value=3.0)
        first = m.Snapshot(Tensor.from_1d([a, b, a, b]))
        g.add_output("copy2", m.Snapshot(first))

    server = build_server(tmp_path_factory.mktemp("init_boards"), compile_board(g, registry))
    return PreparedServer(server, export_params_json(g))


def test_init_reads_element_only_after_its_producer(
    init_server: PreparedServer, registry: RegistrySpec, m: ModuleType
) -> None:
    with init_server.start() as board:
        assert board.get("last") == 3

    with Graph() as g:
        values = [m.RuntimeConstantF64(value=float(i)) for i in range(4)]
        y = m.Snapshot(Tensor.from_1d(values))
        g.add_output("last", m.ScalarSnapshot(y[3]))
    spec = lower_board(g, registry)
    *early, producer, reader = spec.instances
    instances = {i: spec.instances[i] for i in (*early, reader, producer)}
    with pytest.raises(ValueError, match="init of instance .*before construction"):
        emit_board(registry, replace(spec, instances=instances))


def test_init_checks_only_selected_gather_slots(init_server: PreparedServer) -> None:
    with init_server.start() as board:
        assert board.get("copy") == [0, 1, 2, 3]
        assert board.get("tail") == [2, 3]


def test_init_reads_gather_and_node_output(init_server: PreparedServer) -> None:
    with init_server.start() as board:
        assert board.get("copy2") == [2, 3, 2, 3]


# --- Standalone magic @ operator board & header / lowering / view checks ---


def test_matmul_operator_on_every_rank_pair(
    tmp_path: Path, registry_path: Path, registry: RegistrySpec, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = MagicSpec(tensors={"F64": {"__matmul__": "element_ops:matmul"}})
    bound = generate_and_load(tmp_path, registry_path, name="element_ops", magic=spec)
    monkeypatch.setitem(sys.modules, bound.__name__, bound)

    def matmul(a: _Matrix, b: _Matrix) -> _Matrix:
        product: _Matrix = bound.MatMul(a=a, b=b).tag("product")
        return product

    monkeypatch.setattr(bound, "matmul", matmul, raising=False)
    with Graph() as g:
        a = bound.F64.external_tensor("a", (2, 3))
        b = bound.F64.external_tensor("b", (3, 2))
        v = bound.F64.external_tensor("v", (3,))
        u = bound.F64.external_tensor("u", (2,))
        mv, dot = a @ v, v @ v
        assert mv.shape == (2,) and type(dot) is bound.F64
        assert mv.get_tags() == dot.get_tags() == {"product"}
        g.add_output("mm", a @ b)
        g.add_output("mv", mv)
        g.add_output("vm", u @ a)
        g.add_output("dot", dot)

    with run_board(tmp_path, g, registry) as board:
        values = [1, 2, 3, 4, 5, 6]
        board.set(a=values, b=values, v=[1, 2, 3], u=[1, 10])
        board.call()
        assert board.get("mm") == [22, 28, 49, 64]
        assert board.get("mv") == [22, 28]
        assert board.get("vm") == [21, 43, 65]
        assert board.get("dot") == 14


_SIZE_ERROR = "tapeout: tensor size in the graph differs from the size this port declares"


@pytest.fixture
def header(tmp_path: Path) -> Path:
    path = tmp_path / "nodes/tensors.hpp"
    path.parent.mkdir()
    path.write_text((_CPP / "tests/nodes/tensors.hpp").read_text())
    return path


def test_tensor_signature_rejects_changed_width(
    tmp_path: Path, registry: RegistrySpec, m: ModuleType, header: Path
) -> None:
    with Graph() as g:
        g.add_output("copy", m.Snapshot(m.F64.external_tensor("x", (4,))))
    bundle = compile_board(g, registry)
    _compile_init_expect_success(tmp_path, bundle)
    header.write_text(header.read_text().replace("width = 4", "width = 3"))
    assert _SIZE_ERROR in _compile_init_expect_failure(tmp_path, bundle)


def test_dynamic_header_accepts_previously_fixed_ports(
    tmp_path: Path, registry: RegistrySpec, m: ModuleType, header: Path
) -> None:
    with Graph() as g:
        g.add_output("reverse", m.ReverseThree(m.F64.external_tensor("x", (3,))))
    bundle = compile_board(g, registry, name="reverse", shared=False)
    header.write_text(header.read_text().replace("Vector<double, 3>", "Vector<double>"))
    compile_cpp(
        tmp_path,
        """\
#include <tapeout/board.hpp>
#include <cassert>
int main() {
    auto board = tapeout::Board::linked("reverse");
    auto input = board.input_buffer<double>("x");
    for (int i = 0; i < 3; ++i) input.values()[i] = i + 1;
    input.mark();
    board.group("all")();
    const auto values = board.output_buffer<double>("reverse").values();
    assert(values[0] == 3 && values[1] == 2 && values[2] == 1);
}
""",
        link_host=True,
        reverse=bundle,
    )


def test_uncalled_instance_checks_its_own_input_size(
    tmp_path: Path, registry: RegistrySpec, m: ModuleType, header: Path
) -> None:
    with Graph() as g:
        five = m.F64.external_tensor("five", (2, 5))
        g.add_output("first", m.RowSums(a=five, b=five))
        g.add_output("other", m.F64.external_tensor("seven", (2, 7)))
    spec = lower_board(g, registry)
    ((i, first),) = spec.instances.items()
    unused = replace(first, reads={**first.reads, "b": Ref(ExternalRef("seven"))})
    bundle = emit_board(registry, replace(spec, instances={i: first, i + 1: unused}))
    header.write_text(header.read_text().replace('R>, "b">', 'R, 5>, "b">'))
    assert _SIZE_ERROR in _compile_init_expect_failure(tmp_path, bundle)


@pytest.mark.parametrize(
    "port",
    [
        'In<Vector<double>, "other">',
        'In<Vector<float>, "x">',
        'In<Matrix<double>, "x">',
        'EventIn<Vector<double>, "x">',
    ],
)
def test_tensor_signature_requires_exact_port(
    tmp_path: Path, registry: RegistrySpec, m: ModuleType, header: Path, port: str
) -> None:
    with Graph() as g:
        g.add_output("sum", m.Sum(m.F64.external_tensor("x", (5,))))
    bundle = compile_board(g, registry)
    header.write_text(header.read_text().replace('In<Vector<double>, "x">', port))
    assert "port types/names do not match" in _compile_init_expect_failure(tmp_path, bundle)


type _Matrix = Tensor[Scalar, tuple[int, int]]
type _AnyTensor = Tensor[Scalar, tuple[int, ...]]
type _Slice = slice[int | None, int | None, int | None]
type _TensorIndex = int | _Slice | tuple[int | _Slice, ...]


@pytest.mark.parametrize("export", [False, True], ids=["input", "export"])
@pytest.mark.parametrize(
    ("name", "select"),
    [
        ("m.T", lambda x: x.T),
        ("m[1, :]", lambda x: x[1, :]),
        ("m[::2, 0]", lambda x: x[::2, 0]),
        ("m.T[:, 0]", lambda x: x.T[:, 0]),
        ("m.T.reshape(12)", lambda x: x.T.reshape(12)),
        ("m[:2, :2].reshape(4)", lambda x: x[0:2, 0:2].reshape(4)),
    ],
)
def test_noncontiguous_view_names_port_and_view(
    registry: RegistrySpec,
    m: ModuleType,
    name: str,
    select: Callable[[_Matrix], _AnyTensor],
    export: bool,
) -> None:
    with Graph() as g:
        x = m.F64.external_tensor("m", (3, 4))
        view = select(x)
        result: _AnyTensor | Scalar
        if export:
            result, port = view, "output 'bad'"
        elif view.ndim == 2:
            result, port = m.MatMul(a=view, b=x), "MatMul.a"
        else:
            result, port = m.Sum(x=view), "Sum.x"
        g.add_output("bad", result)

    with pytest.raises(ValueError, match="non-contiguous") as exc:
        compile_board(g, registry)
    message = str(exc.value)
    assert port in message and name in message
    assert "reorders the data" in message and "gather the elements" in message


@pytest.mark.parametrize(
    ("source", "index"),
    [
        (lambda x: x.T, (slice(None), 0)),
        (lambda x: x[:2, :], (slice(None), slice(2))),
        (lambda x: x.T.reshape(12), slice(2)),
    ],
)
def test_view_rejects_same_slices_as_lowering_without_adding_nodes(
    registry: RegistrySpec,
    m: ModuleType,
    source: Callable[[_Matrix], _AnyTensor],
    index: _TensorIndex,
) -> None:
    with Graph() as g:
        x = source(m.F64.external_tensor("m", (3, 4)))
        before = g.node_count
        with pytest.raises(ValueError, match="non-contiguous"):
            _ = x.view[index]
        assert g.node_count == before
        g.add_output("bad", x[index])

    with pytest.raises(ValueError, match="non-contiguous"):
        compile_board(g, registry)


@pytest.mark.parametrize(
    ("source", "index"),
    [
        (lambda m: m.F64.external_tensor("x", (3, 4)).T, (0, slice(None))),
        (lambda m: m.F64.external_tensor("x", (3, 4)), (1, slice(0, 1))),
        (lambda m: m.F64.external_tensor("x", (3,)), slice(0, 1, 2)),
        (lambda m: m.F64.external_tensor("x", (3, 4)), (slice(0, 1, 2), 0)),
        (lambda m: m.F64.external_tensor("x", (3, 4)).T.reshape(12), slice(0, 12, 4)),
    ],
)
def test_view_accepts_same_slices_as_lowering(
    registry: RegistrySpec,
    m: ModuleType,
    source: Callable[[ModuleType], _AnyTensor],
    index: _TensorIndex,
) -> None:
    with Graph() as g:
        x = source(m)
        selected = x[index]
        view = x.view[index]
        assert isinstance(selected, Tensor) and isinstance(view, Tensor)
        g.add_output("result", selected)
        assert view.spec == selected.spec

    compile_board(g, registry)


def test_double_transpose_and_one_row_are_contiguous(
    tmp_path: Path, registry: RegistrySpec, m: ModuleType
) -> None:
    with Graph() as g:
        x = m.F64.external_tensor("x", (3, 4))
        row = m.F64.external_tensor("row", (1, 4))
        g.add_output("matrix", x.T.T)
        g.add_output("middle", x.T[1:3, :].T)
        g.add_output("row", row[0, :])
        c = m.MatMul(a=x[:, 1:2], b=row)
        g.add_output("c", c)
        g.add_output("col", c[:, 2])
        g.add_output("element", c[1, 2])

    compile_cpp(
        tmp_path,
        """\
#include <host.hpp>
int main() {
    Host board(lookup("views"));
    auto x = board.input("x"), row = board.input("row");
    auto* matrix = static_cast<double*>(x.data);
    for (int i = 0; i < 12; ++i) matrix[i] = i + 1;
    for (int i = 0; i < 4; ++i) static_cast<double*>(row.data)[i] = 1 << i;
    x.mark();
    row.mark();
    board.run();
    assert(board.output("matrix").data == matrix);
    assert(board.output("middle").data == matrix + 3);
    assert(board.output("row").data == row.data);
    auto* c = static_cast<const double*>(board.output("c").data);
    assert(board.output("col").data == c + 6);
    assert(board.output("element").data == c + 7);
    assert(value(board.output("element")) == 20);
}
""",
        views=compile_board(g, registry, name="views", shared=False),
    )


def test_reject_row_as_tensor_event_data(registry: RegistrySpec, m: ModuleType) -> None:
    with Graph() as g:
        x = m.F64.external_tensor("x", (3, 4))
        tick = m.F64.external("tick")
        g.add_output("bad", m.RollingTensor(x=x[1, :].trigger_like(tick), window=1))
    with pytest.raises(ValueError, match=r"RollingTensor.x: non-contiguous .*x\[1, :\]"):
        compile_board(g, registry)


def test_export_slice_must_fit_its_storage(registry: RegistrySpec, m: ModuleType) -> None:
    with Graph() as g:
        x = m.F64.external_tensor("x", (3, 4))
        g.add_output("last", x[:, 3])
    spec = lower_board(g, registry)
    oversized = replace(spec.outputs["last"], shape=(4,))
    with pytest.raises(ValueError, match="slice out of bounds"):
        emit_board(registry, replace(spec, outputs={"last": oversized}))


def test_init_rejects_late_tensor_slice(registry: RegistrySpec, m: ModuleType) -> None:
    with Graph() as g:
        y = m.Snapshot(m.F64.external_tensor("x", (4,)))
        g.add_output("copy", m.Snapshot(y[:]))
    spec = lower_board(g, registry)
    with pytest.raises(ValueError, match="init of instance .*before construction"):
        emit_board(registry, replace(spec, instances=dict(reversed(list(spec.instances.items())))))


def test_init_rejects_uninitialized_slot_in_slice(
    registry: RegistrySpec, m: ModuleType
) -> None:
    with Graph() as g:
        values = [m.RuntimeConstantF64(value=float(i)) for i in range(4)]
        late = m.Add(a=values[0], b=values[1])
        gathered = Tensor.from_1d([*values, late])
        dense: Tensor[Scalar, tuple[int]] = Tensor(m.F64, g, spec=gathered.materialize())
        g.add_output("copy", m.Snapshot(dense[1:5]))
    with pytest.raises(ValueError, match="without an initializing writer"):
        compile_board(g, registry)


def test_init_rejects_late_gather_producer(registry: RegistrySpec, m: ModuleType) -> None:
    with Graph() as g:
        values = [m.RuntimeConstantF64(value=float(i)) for i in range(4)]
        g.add_output("copy", m.Snapshot(Tensor.from_1d(values)))
    spec = lower_board(g, registry)
    *early, late, reader = spec.instances
    instances = {i: spec.instances[i] for i in (*early, reader, late)}
    with pytest.raises(ValueError, match="init of instance .*before construction"):
        emit_board(registry, replace(spec, instances=instances))


def test_init_rejects_late_tensor_producer(registry: RegistrySpec, m: ModuleType) -> None:
    with Graph() as g:
        first = m.Snapshot(m.F64.external_tensor("x", (4,)))
        g.add_output("copy", m.Snapshot(first))
    spec = lower_board(g, registry)
    with pytest.raises(ValueError, match="init of instance .*before construction"):
        emit_board(registry, replace(spec, instances=dict(reversed(list(spec.instances.items())))))


def test_init_rejects_tensor_without_init_writer(
    registry: RegistrySpec, m: ModuleType
) -> None:
    with Graph() as g:
        x = m.F64.external_tensor("x", (4,))
        g.add_output("copy", m.Snapshot(m.RollingTensor(x=x, window=2)))
    with pytest.raises(ValueError, match="without an initializing writer"):
        lower_board(g, registry)


def test_external_accepts_int_enum_dimension(registry: RegistrySpec, m: ModuleType) -> None:
    class Width(IntEnum):
        ONE = 1
        FOUR = 4

    with Graph() as g:
        g.add_output("copy", m.Snapshot(m.F64.external_tensor("x", (Width.FOUR,))))
        matrix = m.F64.external_tensor("matrix", (2, 3))
        row = m.F64.external_tensor("row", (Width.ONE, 3))
        total = m.Add.map(a=matrix, b=row)
        g.add_output("total", total)
    board = lower_board(g, registry)
    assert board.instances[total.ref.node_id].reads["b"] == Ref(
        ExternalRef("row"), 0, shape=(2, 3), strides=(0, 1)
    )
    x = board.externals["x"]
    assert isinstance(x, Buffer)
    assert x.shape == (4,) and type(x.shape[0]) is int
