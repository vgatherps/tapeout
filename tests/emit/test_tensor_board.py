"""Tensor ports from a C++ registry through the Python graph and native server."""

import json
import subprocess
from collections.abc import Callable, Iterator
from dataclasses import replace
from enum import IntEnum
from pathlib import Path
from typing import Any

import pytest

from tapeout import Graph
from tapeout.codegen import MagicSpec, generate_bundle
from tapeout.compile import compile_board, export_params_json, lower_board
from tapeout.emit import Buffer, Ref, emit_board
from tapeout.ir.nodes import TensorGather
from tapeout.ir.refs import ExternalRef
from tapeout.registry import RegistrySpec, StructuralScalar, load_registry_schema
from tapeout.types import Tensor
from tests.emit import (
    _CPP,
    _compile_init_expect_failure,
    _compile_init_expect_success,
    compile_cpp,
    dump_registry,
)
from tests.emit.server import Board, Server, build_server, run_board
from tests.test_codegen import _import_module_from_path
from tests.test_elementwise import _bindings


@pytest.fixture(scope="module")
def registry_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return dump_registry(tmp_path_factory.mktemp("tensor_boards"), """\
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
tapeout::Register<tapeout::RuntimeConstantF64> constant{};

int main() { return tapeout::dump_registry(std::cout, std::cerr); }
""", node_source=_CPP / "tests/nodes/sum.cpp")


@pytest.fixture(scope="module")
def registry(registry_path: Path) -> RegistrySpec:
    return load_registry_schema(registry_path)


@pytest.fixture(scope="module")
def m(registry_path: Path) -> Any:
    path = registry_path.with_name("tensor_boards.py")
    path.write_text(generate_bundle(registry_path))
    return _import_module_from_path(path.stem, path)


@pytest.fixture(scope="module")
def bar_server(
    tmp_path_factory: pytest.TempPathFactory, registry: RegistrySpec, m: Any
) -> tuple[Server, str]:
    with Graph() as g:
        bar = m.BarBuilder(trade=m.F64.external_tensor("trade", (2,)))
        g.add_output("bar", bar)
        g.add_output("first", bar[0])
        g.add_output("values", bar[:])
        g.add_output("sum", m.RollingTensor(x=bar, window=2))
        g.add_output("dot", m.DotTensor(a=bar, b=bar))
    server = build_server(tmp_path_factory.mktemp("bars"), compile_board(g, registry))
    return server, export_params_json(g)


@pytest.fixture
def bar_board(bar_server: tuple[Server, str]) -> Iterator[Board]:
    server, params = bar_server
    with server.start(params) as board:
        yield board


def test_tensor_handler_runs_once_only_when_triggered(bar_board: Board) -> None:
    bar_board.set(trade=[0, 7])
    bar_board.call()
    assert bar_board.get("sum") == [None, None]
    bar_board.set(trade=[2, 3])
    bar_board.call()
    assert bar_board.get("sum") == [2, 3]
    bar_board.set(trade=[0, 9])
    bar_board.call()
    assert bar_board.get("sum") == [2, 3]


def test_tensor_event_cleanup_keeps_values(bar_board: Board) -> None:
    bar_board.set(trade=[2, 3])
    bar_board.call(cleanup=False)
    assert bar_board.event("bar") == ([2, 3], True)
    bar_board.cleanup()
    assert bar_board.event("bar") == ([2, 3], False)


def test_exported_tensor_event_buffer_reports_writes_and_fires(bar_board: Board) -> None:
    bar_board.set(trade=[0, 7])
    bar_board.call(cleanup=False)
    assert bar_board.event("bar") == ([0, 7], False)
    bar_board.set(trade=[2, 3])
    bar_board.call(cleanup=False)
    assert bar_board.event("bar") == ([2, 3], True)


def test_plain_tensor_input_reads_untriggered_write(bar_board: Board) -> None:
    bar_board.set(trade=[0, 7])
    bar_board.call()
    assert bar_board.get("dot") == 49


def test_tensor_event_element_and_slice_export_plain_values(bar_board: Board) -> None:
    bar_board.set(trade=[2, 3])
    bar_board.call(cleanup=False)
    assert bar_board.get("first") == 2
    assert bar_board.get("values") == [2, 3]
    bar_board.set(trade=[0, 7])
    bar_board.call(cleanup=False)
    assert bar_board.get("first") == 0
    assert bar_board.get("values") == [0, 7]


def test_two_writers_fire_once_with_the_latest_column(
    tmp_path: Path, registry: RegistrySpec, m: Any
) -> None:
    with Graph() as g:
        bid = m.F64.external_tensor("bid", (2,))
        ask = m.F64.external_tensor("ask", (2,))
        book = m.OrderBook(bid=bid, ask=ask)
        g.add_output("book", book)
        g.add_output("sum", m.RollingTensor(x=book[:, 1].trigger_like(book), window=2))

    with run_board(tmp_path, g, registry) as board:
        board.set(bid=[9, 2], ask=[11, 4])
        board.call(cleanup=False)
        assert board.event("book") == ([9, 2, 11, 4], True)
        assert board.get("sum") == [11, 4]
        board.set(bid=[10, 3])
        board.call(cleanup=False)
        assert board.event("book") == ([10, 3, 11, 4], True)
        assert board.get("sum") == [22, 8]
        board.set(ask=[12, 5])
        board.call(cleanup=False)
        assert board.event("book") == ([10, 3, 12, 5], True)
        assert board.get("sum") == [23, 9]


def test_tensor_event_cannot_be_placed_in_a_gather(registry: RegistrySpec, m: Any) -> None:
    with Graph() as g:
        bar = m.BarBuilder(trade=m.F64.external_tensor("trade", (2,)))
        g.add_output("reversed", Tensor.from_1d([bar[1], bar[0]]))
    spec = lower_board(g, registry)
    (gather,) = spec.buffers
    with pytest.raises(ValueError, match="cannot place (event|tensor) output"):
        emit_board(registry, replace(spec, in_place={bar.ref.data: Ref(gather, 0)}))


def test_scalar_and_matrix_event_outputs(tmp_path: Path, registry: RegistrySpec, m: Any) -> None:
    with Graph() as g:
        quote = m.Quote(price=m.F64.external("price"))
        assert isinstance(quote.mid, m.F64) and not quote.mid.is_event
        assert quote.book.is_event and quote.book.shape == (2, 1)
        assert quote.book.element_type is m.F64
        g.add_output("mid", quote.mid)
        g.add_output("book", quote.book)

    with run_board(tmp_path, g, registry) as board:
        board.set(price=10)
        board.call(cleanup=False)
        assert board.get("mid") == 10
        assert board.event("book") == ([9, 11], True)


def test_rolling_dot_only_advances_on_x(tmp_path: Path, registry: RegistrySpec, m: Any) -> None:
    with Graph() as g:
        x = m.F64.external_tensor("x", (32,))
        y = m.RollingTensor(x=x, window=100)
        g.add_output("z", m.DotTensor(a=x, b=y))
        g.add_output("other", m.F64.external("other"))

    with run_board(tmp_path, g, registry) as board:
        assert board.get("z") is None
        board.set(x=[1] * 32)
        board.call()
        assert board.get("z") == 32
        board.set(other=7)
        board.call()
        assert board.get("z") == 32
        board.set(x=[2] * 32)
        board.call()
        assert board.get("z") == 192


@pytest.fixture(scope="module")
def rolling_board(
    tmp_path_factory: pytest.TempPathFactory, registry: RegistrySpec, m: Any
) -> tuple[Server, str]:
    with Graph() as g:
        x = m.F64.external_tensor("x", (2,))
        g.add_output("a", m.RollingTensor(x=x, window=1))
        g.add_output("b", m.RollingTensor(x=x, window=2))

    spec = lower_board(g, registry)
    a, b = spec.instances.values()
    assert a.nttp_args == b.nttp_args == {"n": StructuralScalar("u64", 2)}
    server = build_server(tmp_path_factory.mktemp("rolling"), emit_board(registry, spec))
    return server, export_params_json(g)


def test_two_windows_share_a_type_and_can_change_at_creation(
    rolling_board: tuple[Server, str],
) -> None:
    server, defaults = rolling_board
    params = json.loads(defaults)
    params[0]["value"] = 3
    for config, expected in [(defaults, [4, 5]), (json.dumps(params), [7, 10])]:
        with server.start(config) as board:
            board.set(x=[1, 2])
            board.call()
            board.set(x=[2, 3])
            board.call()
            board.set(x=[4, 5])
            board.call()
            assert board.get("a") == expected
            assert board.get("b") == [6, 8]


def test_zero_window_rejected_at_board_creation(rolling_board: tuple[Server, str]) -> None:
    server, defaults = rolling_board
    params = json.loads(defaults)
    params[1]["value"] = 0
    with pytest.raises(subprocess.CalledProcessError) as failure, server.start(json.dumps(params)):
        pass
    assert failure.value.returncode == 1
    assert "RollingTensor window must be positive" in failure.value.stderr


def test_float_vector_samples_on_double_tick(
    tmp_path: Path, registry: RegistrySpec, m: Any
) -> None:
    with Graph() as g:
        x = m.F32.external_tensor("x", (2,))
        tick = m.F64.external("tick")
        g.add_output("swapped", m.SwapPair(x=x.trigger_like(tick)))

    with run_board(tmp_path, g, registry) as board:
        board.set(x=[1.5, -2.25])
        board.call()
        assert board.get("swapped") == [None, None]
        board.set(tick=1)
        board.call()
        assert board.get("swapped") == [-2.25, 1.5]


def test_window_samples_current_data_once_per_tick(
    tmp_path: Path, registry: RegistrySpec, m: Any
) -> None:
    with Graph() as g:
        x = m.F64.external_tensor("x", (2,))
        tick = m.F64.external("tick")
        g.add_output("sum", m.RollingTensor(x=x.trigger_like(tick), window=2))

    with run_board(tmp_path, g, registry) as board:
        board.set(x=[2, 3])
        board.call()
        assert board.get("sum") == [None, None]
        board.set(tick=1)
        board.call()
        assert board.get("sum") == [2, 3]
        board.set(x=[4, 5])
        board.call()
        assert board.get("sum") == [2, 3]
        board.set(tick=1)
        board.call()
        assert board.get("sum") == [6, 8]
        board.set(tick=1)
        board.call()
        assert board.get("sum") == [8, 10]


def test_unexported_tensor_survives_between_updates(
    tmp_path: Path, registry: RegistrySpec, m: Any
) -> None:
    with Graph() as g:
        x = m.F64.external_tensor("x", (2,))
        tick = m.F64.external("tick")
        held = m.RollingTensor(x=x.trigger_like(tick), window=1)
        g.add_output("dot", m.DotTensor(a=x, b=held))

    with run_board(tmp_path, g, registry) as board:
        board.set(x=[2, 3], tick=1)
        board.call()
        board.set(x=[5, 7])
        board.call()
        assert board.get("dot") == 31


def test_one_out_of_line_sum_at_two_lengths(tmp_path: Path, registry: RegistrySpec, m: Any) -> None:
    with Graph() as g:
        x = m.F64.external_tensor("x", (5,))
        g.add_output("five", m.Sum(x))
        g.add_output("seven", m.Sum(Tensor.from_1d([x[0], x[1], x[2], x[3], x[4], x[1], x[4]])))

    with run_board(tmp_path, g, registry, node_source=_CPP / "tests/nodes/sum.cpp") as board:
        board.set(x=[1, 2, 3, 4, 5])
        board.call()
        assert board.get("five") == 15
        assert board.get("seven") == 22


_SIZE_ERROR = "tapeout: tensor size in the graph differs from the size this port declares"


@pytest.fixture
def header(tmp_path: Path) -> Path:
    path = tmp_path / "nodes/tensors.hpp"
    path.parent.mkdir()
    path.write_text((_CPP / "tests/nodes/tensors.hpp").read_text())
    return path


def test_tensor_signature_rejects_changed_width(
    tmp_path: Path, registry: RegistrySpec, m: Any, header: Path
) -> None:
    with Graph() as g:
        g.add_output("copy", m.Snapshot(m.F64.external_tensor("x", (4,))))
    bundle = compile_board(g, registry)
    _compile_init_expect_success(tmp_path, bundle)
    header.write_text(header.read_text().replace("width = 4", "width = 3"))
    assert _SIZE_ERROR in _compile_init_expect_failure(tmp_path, bundle)


def test_dynamic_header_accepts_previously_fixed_ports(
    tmp_path: Path, registry: RegistrySpec, m: Any, header: Path
) -> None:
    with Graph() as g:
        g.add_output("reverse", m.ReverseThree(m.F64.external_tensor("x", (3,))))
    bundle = compile_board(g, registry, name="reverse", shared=False)
    header.write_text(header.read_text().replace("Vector<double, 3>", "Vector<double>"))
    compile_cpp(tmp_path, """\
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
""", link_host=True, reverse=bundle)


def test_uncalled_instance_checks_its_own_input_size(
    tmp_path: Path, registry: RegistrySpec, m: Any, header: Path
) -> None:
    with Graph() as g:
        five = m.F64.external_tensor("five", (2, 5))
        g.add_output("first", m.RowSums(a=five, b=five))
        g.add_output("other", m.F64.external_tensor("seven", (2, 7)))
    spec = lower_board(g, registry)
    (i, first), = spec.instances.items()
    unused = replace(first, reads={**first.reads, "b": Ref(ExternalRef("seven"))})
    bundle = emit_board(registry, replace(spec, instances={i: first, i + 1: unused}))
    header.write_text(header.read_text().replace('R>, "b">', 'R, 5>, "b">'))
    assert _SIZE_ERROR in _compile_init_expect_failure(tmp_path, bundle)


@pytest.mark.parametrize("port", [
    'In<Vector<double>, "other">', 'In<Vector<float>, "x">', 'In<Matrix<double>, "x">',
    'EventIn<Vector<double>, "x">',
])
def test_tensor_signature_requires_exact_port(
    tmp_path: Path, registry: RegistrySpec, m: Any, header: Path, port: str
) -> None:
    with Graph() as g:
        g.add_output("sum", m.Sum(m.F64.external_tensor("x", (5,))))
    bundle = compile_board(g, registry)
    header.write_text(header.read_text().replace('In<Vector<double>, "x">', port))
    assert "port types/names do not match" in _compile_init_expect_failure(tmp_path, bundle)


def test_dynamic_matrix_receives_rows_then_columns(
    tmp_path: Path, registry: RegistrySpec, m: Any
) -> None:
    with Graph() as g:
        data = m.F64.external_tensor("data", (2, 3))
        g.add_output("difference", m.CornerDifference(data))

    with run_board(tmp_path, g, registry) as board:
        board.set(data=[1, 2, 3, 4, 5, 6])
        board.call()
        assert board.get("difference") == 5 - 2


def test_output_buffer_is_column_major_and_separate_from_inputs(
    tmp_path: Path, registry: RegistrySpec, m: Any
) -> None:
    with Graph() as g:
        a = m.F64.external_tensor("a", (2, 2))
        square = m.MatMul(a=a, b=a)
        g.add_output("square", square)
        data = m.F64.external_tensor("data", (2, 3))
        g.add_output("rows", m.RowSums(a=data, b=square))

    with run_board(tmp_path, g, registry) as board:
        board.set(a=[1, 2, 3, 4], data=[1, 2, 3, 4, 5, 6])
        board.call()
        assert board.get("square") == [7, 10, 15, 22]
        assert board.get("rows") == [31, 44]


def test_matmul_operator_on_every_rank_pair(
    tmp_path: Path, registry_path: Path, registry: RegistrySpec, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = MagicSpec(tensors={"F64": {"__matmul__": "element_ops:matmul"}})
    m = _bindings(registry_path, spec, monkeypatch)
    m.matmul = lambda a, b: m.MatMul(a=a, b=b).tag("product")
    with Graph() as g:
        a = m.F64.external_tensor("a", (2, 3))
        b = m.F64.external_tensor("b", (3, 2))
        v = m.F64.external_tensor("v", (3,))
        u = m.F64.external_tensor("u", (2,))
        mv, dot = a @ v, v @ v
        assert mv.shape == (2,) and type(dot) is m.F64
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


def test_matmul_elements_columns_and_reshape(
    tmp_path: Path, registry: RegistrySpec, m: Any
) -> None:
    with Graph() as g:
        a = m.F64.external_tensor("a", (3, 1))
        b = m.F64.external_tensor("b", (1, 4))
        c = m.MatMul(a=a, b=b)
        g.add_output("element", c[1, 2])
        g.add_output("column_sum", m.Sum(x=c[:, 1]))
        g.add_output("total", m.Sum(x=c.reshape(12)))
        g.add_output("corners", Tensor.from_1d([c[0, 0], c[2, 3]]))
        g.add_output("c", c)
        g.add_output("col", c[:, 1])
        g.add_output("one", c[1:2, 2])
        g.add_output("block", c[:, 1:3].reshape(6)[1:5])

    values = [1, 2, 3, 10, 20, 30, 100, 200, 300, 1000, 2000, 3000]
    with run_board(tmp_path, g, registry, node_source=_CPP / "tests/nodes/sum.cpp") as board:
        board.set(a=[1, 2, 3], b=[1, 10, 100, 1000])
        board.call()
        assert board.get("element") == 200
        assert board.get("column_sum") == 60
        assert board.get("total") == 6666
        assert board.get("corners") == [1, 3000]
        assert board.get("c") == values
        assert board.get("col") == [10, 20, 30]
        assert board.get("one") == [200]
        assert board.get("block") == [20, 30, 100, 200]


def test_gather_from_output_refreshes_in_both_groups(
    tmp_path: Path, registry: RegistrySpec, m: Any
) -> None:
    with Graph() as g:
        a = m.F64.external_tensor("a", (3, 1))
        b = m.F64.external_tensor("b", (1, 4))
        c = m.MatMul(a=a, b=b)
        g.add_trigger_group("left", [a])
        g.add_trigger_group("right", [b])
        g.add_output("pair", Tensor.from_1d([c.T[2, 1], c[2, 3]]))

    with run_board(tmp_path, g, registry) as board:
        board.set(a=[1, 2, 3], b=[1, 10, 100, 1000])
        board.call()
        assert board.get("pair") == [200, 3000]
        board.set(a=[4, 5, 6])
        board.call("left")
        assert board.get("pair") == [500, 6000]
        board.set(b=[2, 20, 200, 2000])
        board.call("right")
        assert board.get("pair") == [1000, 12000]


@pytest.mark.parametrize("export", [False, True], ids=["input", "export"])
@pytest.mark.parametrize(("name", "select"), [
    ("m.T", lambda x: x.T),
    ("m[1, :]", lambda x: x[1, :]),
    ("m[::2, 0]", lambda x: x[::2, 0]),
    ("m.T[:, 0]", lambda x: x.T[:, 0]),
    ("m.T.reshape(12)", lambda x: x.T.reshape(12)),
    ("m[:2, :2].reshape(4)", lambda x: x[0:2, 0:2].reshape(4)),
])
def test_noncontiguous_view_names_port_and_view(
    registry: RegistrySpec, m: Any, name: str, select: Callable[[Any], Any], export: bool
) -> None:
    with Graph() as g:
        x = m.F64.external_tensor("m", (3, 4))
        view = select(x)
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


@pytest.mark.parametrize(("source", "index"), [
    (lambda m: m.T, (slice(None), 0)),
    (lambda m: m[:2, :], (slice(None), slice(2))),
    (lambda m: m.T.reshape(12), slice(2)),
])
def test_view_rejects_same_slices_as_lowering_without_adding_nodes(
    registry: RegistrySpec, m: Any, source: Callable[[Any], Any], index: Any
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


@pytest.mark.parametrize(("shape", "source", "index"), [
    ((3, 4), lambda m: m.T, (0, slice(None))),
    ((3, 4), lambda m: m, (1, slice(0, 1))),
    ((3,), lambda v: v, slice(0, 1, 2)),
    ((3, 4), lambda m: m, (slice(0, 1, 2), 0)),
    ((3, 4), lambda m: m.T.reshape(12), slice(0, 12, 4)),
])
def test_view_accepts_same_slices_as_lowering(
    registry: RegistrySpec, m: Any, shape: tuple[int, ...], source: Callable[[Any], Any], index: Any
) -> None:
    with Graph() as g:
        x = source(m.F64.external_tensor("x", shape))
        selected = x[index]
        g.add_output("result", selected)
        assert x.view[index].spec == selected.spec

    compile_board(g, registry)


def test_scalar_through_transpose_and_irregular_reshape(
    tmp_path: Path, registry: RegistrySpec, m: Any
) -> None:
    with Graph() as g:
        x = m.F64.external_tensor("x", (3, 4))
        g.add_output("transposed", x.T[0, 1])
        g.add_output("flat", x.T.reshape(12)[5])
        g.add_output("run", x[:2, 1:3].reshape(4)[2:])

    with run_board(tmp_path, g, registry) as board:
        board.set(x=list(range(1, 13)))
        board.call()
        assert board.get("transposed") == 2
        assert board.get("flat") == 5
        assert board.get("run") == [7, 8]


def test_double_transpose_and_one_row_are_contiguous(
    tmp_path: Path, registry: RegistrySpec, m: Any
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

    compile_cpp(tmp_path, """\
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
""", views=compile_board(g, registry, name="views", shared=False))


def test_event_samples_column_and_scalar_node_reads_element(
    tmp_path: Path, registry: RegistrySpec, m: Any
) -> None:
    with Graph() as g:
        x = m.F64.external_tensor("x", (3, 4))
        tick = m.F64.external("tick")
        y = m.RollingTensor(x=x[:, 1:3].reshape(6).trigger_like(tick), window=1)
        g.add_output("sample", y)
        g.add_output("sum", m.Add(a=y[3], b=y[0]))

    with run_board(tmp_path, g, registry) as board:
        board.set(x=list(range(1, 13)))
        board.call()
        assert board.get("sum") is None
        board.set(tick=1)
        board.call()
        assert board.get("sample") == [4, 5, 6, 7, 8, 9]
        assert board.get("sum") == 11


def test_reject_row_as_tensor_event_data(registry: RegistrySpec, m: Any) -> None:
    with Graph() as g:
        x = m.F64.external_tensor("x", (3, 4))
        tick = m.F64.external("tick")
        g.add_output("bad", m.RollingTensor(x=x[1, :].trigger_like(tick), window=1))
    with pytest.raises(ValueError, match=r"RollingTensor.x: non-contiguous .*x\[1, :\]"):
        compile_board(g, registry)


def test_init_reads_element_only_after_its_producer(
    tmp_path: Path, registry: RegistrySpec, m: Any
) -> None:
    with Graph() as g:
        values = [m.RuntimeConstantF64(value=float(i)) for i in range(4)]
        y = m.Snapshot(Tensor.from_1d(values))
        g.add_output("last", m.ScalarSnapshot(y[3]))
    spec = lower_board(g, registry)
    server = build_server(tmp_path, emit_board(registry, spec))
    with server.start(export_params_json(g)) as board:
        assert board.get("last") == 3

    *early, producer, reader = spec.instances
    instances = {i: spec.instances[i] for i in (*early, reader, producer)}
    with pytest.raises(ValueError, match="init of instance .*before construction"):
        emit_board(registry, replace(spec, instances=instances))


def test_gather_slice_ignores_updates_to_other_slots(
    tmp_path: Path, registry: RegistrySpec, m: Any
) -> None:
    with Graph() as g:
        x, y = m.F64.external("x"), m.F64.external("y")
        dense = Tensor(m.F64, g, spec=Tensor.from_1d([x, y]).spec)
        total = m.Sum(x=dense[:1])
        alert = m.ThresholdAlert(value=total, threshold=m.RuntimeConstantF64(value=0.0))
        g.add_output("alert", alert.alert)
        g.add_output("both", dense)

    with run_board(tmp_path, g, registry, node_source=_CPP / "tests/nodes/sum.cpp") as board:
        board.set(x=3)
        board.call(cleanup=False)
        assert board.event("alert") == (3, True)
        board.set(y=7)
        board.call(cleanup=False)
        assert board.event("alert") == (3, False)
        assert board.get("both") == [3, 7]
        board.set(x=5)
        board.call(cleanup=False)
        assert board.event("alert") == (5, True)


def test_init_checks_only_selected_gather_slots(
    tmp_path: Path, registry: RegistrySpec, m: Any
) -> None:
    with Graph() as g:
        values = [m.RuntimeConstantF64(value=float(i)) for i in range(4)]
        late = m.Add(a=values[0], b=values[1])
        gathered = Tensor.from_1d([late, *values, late])
        dense = Tensor(m.F64, g, spec=gathered.materialize())
        g.add_output("copy", m.Snapshot(dense[1:5]))
        g.add_output("tail", dense[3:5])

    spec = lower_board(g, registry)
    server = build_server(tmp_path, emit_board(registry, spec))
    with server.start(export_params_json(g)) as board:
        assert board.get("copy") == [0, 1, 2, 3]
        assert board.get("tail") == [2, 3]


def test_views_of_a_shared_gather(tmp_path: Path, registry: RegistrySpec, m: Any) -> None:
    with Graph() as g:
        x = [m.F64.external(f"x{i}") for i in range(6)]
        mat = Tensor.from_2d([[x[0], x[3]], [x[1], x[4]], [x[2], x[5]]])
        views = {
            "column": (mat[:, 1], [3, 4, 5]),
            "middle": (mat.reshape(6)[1:5], [1, 2, 3, 4]),
            "wide": (mat.reshape(2, 3), [0, 1, 2, 3, 4, 5]),
            "row": (mat[1, :], [1, 4]),
            "flipped": (mat.T, [0, 3, 1, 4, 2, 5]),
        }
        for name, (view, values) in views.items():
            g.add_output(name, view)
            g.add_output(f"{name}_sum", m.Sum(x=view.reshape(len(values))))
        # The row and the transpose each need their own.
        assert sum(isinstance(node, TensorGather) for node in g.nodes.values()) == 3
    with run_board(tmp_path, g, registry, node_source=_CPP / "tests/nodes/sum.cpp") as board:
        board.set(**{f"x{i}": i for i in range(6)})
        board.call(cleanup=False)
        for name, (_, values) in views.items():
            assert board.get(name) == values
        for name, (_, values) in views.items():
            assert board.get(f"{name}_sum") == sum(values)


def test_export_slice_must_fit_its_storage(registry: RegistrySpec, m: Any) -> None:
    with Graph() as g:
        x = m.F64.external_tensor("x", (3, 4))
        g.add_output("last", x[:, 3])
    spec = lower_board(g, registry)
    oversized = replace(spec.outputs["last"], shape=(4,))
    with pytest.raises(ValueError, match="slice out of bounds"):
        emit_board(registry, replace(spec, outputs={"last": oversized}))


def test_init_rejects_late_tensor_slice(registry: RegistrySpec, m: Any) -> None:
    with Graph() as g:
        y = m.Snapshot(m.F64.external_tensor("x", (4,)))
        g.add_output("copy", m.Snapshot(y[:]))
    spec = lower_board(g, registry)
    with pytest.raises(ValueError, match="init of instance .*before construction"):
        emit_board(registry, replace(spec, instances=dict(reversed(list(spec.instances.items())))))


def test_init_rejects_uninitialized_slot_in_slice(registry: RegistrySpec, m: Any) -> None:
    with Graph() as g:
        values = [m.RuntimeConstantF64(value=float(i)) for i in range(4)]
        late = m.Add(a=values[0], b=values[1])
        gathered = Tensor.from_1d([*values, late])
        dense = Tensor(m.F64, g, spec=gathered.materialize())
        g.add_output("copy", m.Snapshot(dense[1:5]))
    with pytest.raises(ValueError, match="without an initializing writer"):
        compile_board(g, registry)


def test_init_reads_gather_and_node_output(tmp_path: Path, registry: RegistrySpec, m: Any) -> None:
    with Graph() as g:
        a = m.RuntimeConstantF64(value=2.0)
        b = m.RuntimeConstantF64(value=3.0)
        first = m.Snapshot(Tensor.from_1d([a, b, a, b]))
        g.add_output("copy", m.Snapshot(first))

    with run_board(tmp_path, g, registry) as board:
        assert board.get("copy") == [2, 3, 2, 3]


def test_init_rejects_late_gather_producer(registry: RegistrySpec, m: Any) -> None:
    with Graph() as g:
        values = [m.RuntimeConstantF64(value=float(i)) for i in range(4)]
        g.add_output("copy", m.Snapshot(Tensor.from_1d(values)))
    spec = lower_board(g, registry)
    *early, late, reader = spec.instances
    instances = {i: spec.instances[i] for i in (*early, reader, late)}
    with pytest.raises(ValueError, match="init of instance .*before construction"):
        emit_board(registry, replace(spec, instances=instances))


def test_init_rejects_late_tensor_producer(registry: RegistrySpec, m: Any) -> None:
    with Graph() as g:
        first = m.Snapshot(m.F64.external_tensor("x", (4,)))
        g.add_output("copy", m.Snapshot(first))
    spec = lower_board(g, registry)
    with pytest.raises(ValueError, match="init of instance .*before construction"):
        emit_board(registry, replace(spec, instances=dict(reversed(list(spec.instances.items())))))


def test_init_rejects_tensor_without_init_writer(registry: RegistrySpec, m: Any) -> None:
    with Graph() as g:
        x = m.F64.external_tensor("x", (4,))
        g.add_output("copy", m.Snapshot(m.RollingTensor(x=x, window=2)))
    with pytest.raises(ValueError, match="without an initializing writer"):
        lower_board(g, registry)


def test_external_accepts_int_enum_dimension(registry: RegistrySpec, m: Any) -> None:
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
