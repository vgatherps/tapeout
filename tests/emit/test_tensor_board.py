"""Tensor ports from a C++ registry through the Python graph and native server."""

import json
import subprocess
from collections.abc import Callable
from dataclasses import replace
from enum import IntEnum
from functools import partial
from pathlib import Path
from typing import Any

import pytest

from tapeout import Graph
from tapeout.codegen import generate_bundle
from tapeout.compile import compile_board, export_params_json, lower_board
from tapeout.emit import Buffer, BufferRef, Ref, emit_board
from tapeout.emit.bindings import check_board
from tapeout.ir.refs import ExternalRef, OutputRef
from tapeout.registry import RegistrySpec, StructuralScalar, load_registry_schema
from tapeout.types import Tensor
from tests.compile.test_compile_board import check_transcript
from tests.emit import (
    _CPP,
    _compile_init_expect_failure,
    _compile_init_expect_success,
    compile_cpp,
    dump_registry,
)
from tests.emit.server import Server, build_server
from tests.test_codegen import _import_module_from_path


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
""")


@pytest.fixture(scope="module")
def registry(registry_path: Path) -> RegistrySpec:
    return load_registry_schema(registry_path)


@pytest.fixture(scope="module")
def m(registry_path: Path) -> Any:
    path = registry_path.with_name("tensor_boards.py")
    path.write_text(generate_bundle(registry_path))
    return _import_module_from_path(path.stem, path)


@pytest.fixture(scope="module")
def bar_board(
    tmp_path_factory: pytest.TempPathFactory, registry: RegistrySpec, m: Any
) -> Callable[..., None]:
    with Graph() as g:
        bar = m.BarBuilder(trade=m.F64.external_tensor("trade", (2,)))
        g.add_output("bar", bar)
        g.add_output("first", bar[0])
        g.add_output("values", bar[:])
        g.add_output("sum", m.RollingTensor(x=bar, window=2))
        g.add_output("dot", m.DotTensor(a=bar, b=bar))
    run = build_server(tmp_path_factory.mktemp("bars"), compile_board(g, registry))
    return partial(check_transcript, run, params=export_params_json(g))


def test_tensor_handler_runs_once_only_when_triggered(bar_board: Callable[..., None]) -> None:
    total = {"cmd": "get_output", "name": "sum"}
    bar_board(
        ({"cmd": "set_external", "name": "trade", "value": [0, 7]}, {}),
        ({"cmd": "call"}, {}), (total, {"data": [None, None]}),
        ({"cmd": "set_external", "name": "trade", "value": [2, 3]}, {}),
        ({"cmd": "call"}, {}), (total, {"data": [2, 3]}),
        ({"cmd": "set_external", "name": "trade", "value": [0, 9]}, {}),
        ({"cmd": "call"}, {}), (total, {"data": [2, 3]}),
    )


def test_tensor_event_cleanup_keeps_values(bar_board: Callable[..., None]) -> None:
    bar = {"cmd": "get_event", "name": "bar"}
    bar_board(
        ({"cmd": "set_external", "name": "trade", "value": [2, 3]}, {}),
        ({"cmd": "call_main_only"}, {}), (bar, {"data": [2, 3], "fired": True}),
        ({"cmd": "call_cleanup"}, {}), (bar, {"data": [2, 3], "fired": False}),
    )


def test_exported_tensor_event_buffer_reports_writes_and_fires(
    bar_board: Callable[..., None],
) -> None:
    bar = {"cmd": "get_event", "name": "bar"}
    bar_board(
        ({"cmd": "set_external", "name": "trade", "value": [0, 7]}, {}),
        ({"cmd": "call_main_only"}, {}), (bar, {"data": [0, 7], "fired": False}),
        ({"cmd": "set_external", "name": "trade", "value": [2, 3]}, {}),
        ({"cmd": "call_main_only"}, {}), (bar, {"data": [2, 3], "fired": True}),
    )


def test_plain_tensor_input_reads_untriggered_write(bar_board: Callable[..., None]) -> None:
    bar_board(
        ({"cmd": "set_external", "name": "trade", "value": [0, 7]}, {}),
        ({"cmd": "call"}, {}),
        ({"cmd": "get_output", "name": "dot"}, {"data": 49}),
    )


def test_tensor_event_element_and_slice_export_plain_values(bar_board: Callable[..., None]) -> None:
    first = {"cmd": "get_output", "name": "first"}
    values = {"cmd": "get_output", "name": "values"}
    bar_board(
        ({"cmd": "set_external", "name": "trade", "value": [2, 3]}, {}),
        ({"cmd": "call_main_only"}, {}),
        (first, {"data": 2}), (values, {"data": [2, 3]}),
        ({"cmd": "set_external", "name": "trade", "value": [0, 7]}, {}),
        ({"cmd": "call_main_only"}, {}),
        (first, {"data": 0}), (values, {"data": [0, 7]}),
    )


def test_two_writers_fire_once_with_the_latest_column(
    tmp_path: Path, registry: RegistrySpec, m: Any
) -> None:
    with Graph() as g:
        bid = m.F64.external_tensor("bid", (2,))
        ask = m.F64.external_tensor("ask", (2,))
        book = m.OrderBook(bid=bid, ask=ask)
        g.add_output("book", book)
        g.add_output("sum", m.RollingTensor(x=book[:, 1].trigger_like(book), window=2))

    run = build_server(tmp_path, compile_board(g, registry))
    current = {"cmd": "get_event", "name": "book"}
    total = {"cmd": "get_output", "name": "sum"}
    check_transcript(
        run,
        ({"cmd": "set_external", "name": "bid", "value": [9, 2]}, {}),
        ({"cmd": "set_external", "name": "ask", "value": [11, 4]}, {}),
        ({"cmd": "call_main_only"}, {}),
        (current, {"data": [9, 2, 11, 4], "fired": True}), (total, {"data": [11, 4]}),
        ({"cmd": "set_external", "name": "bid", "value": [10, 3]}, {}),
        ({"cmd": "call_main_only"}, {}),
        (current, {"data": [10, 3, 11, 4], "fired": True}), (total, {"data": [22, 8]}),
        ({"cmd": "set_external", "name": "ask", "value": [12, 5]}, {}),
        ({"cmd": "call_main_only"}, {}),
        (current, {"data": [10, 3, 12, 5], "fired": True}), (total, {"data": [23, 9]}),
        params=export_params_json(g),
    )


def test_tensor_event_cannot_be_placed_in_a_gather(registry: RegistrySpec, m: Any) -> None:
    with Graph() as g:
        bar = m.BarBuilder(trade=m.F64.external_tensor("trade", (2,)))
        g.add_output("reversed", Tensor.from_1d([bar[1], bar[0]]))
    spec = lower_board(g, registry)
    (gather,) = spec.buffers
    with pytest.raises(ValueError, match="cannot place (event|tensor) output"):
        emit_board(registry, replace(spec, in_place={bar.ref.data: Ref(gather, 0)}))


@pytest.mark.parametrize("method", ["Snapshot.init", "RollingTensor.on_x"])
def test_tensor_input_cannot_read_its_own_output(
    registry: RegistrySpec, m: Any, method: str,
) -> None:
    with Graph() as g:
        x = m.F64.external_tensor("x", (4,))
        y = m.Snapshot(x) if method == "Snapshot.init" else m.RollingTensor(x=x, window=2)
        g.add_output("y", y)
    spec = lower_board(g, registry)
    (i, node), = spec.instances.items()
    node = replace(node, reads={"x": Ref(OutputRef(i, "out"))})
    with pytest.raises(ValueError, match=rf"{method}.*input 'x' overlaps output 'out'"):
        check_board(registry, replace(spec, instances={i: node}))


def test_in_place_sum_must_write_outside_its_input_slice(registry: RegistrySpec, m: Any) -> None:
    with Graph() as g:
        g.add_output("sum", m.Sum(m.F64.external_tensor("x", (2,))))
    spec = lower_board(g, registry)
    (i, node), = spec.instances.items()
    gather = BufferRef(0)
    node = replace(node, reads={"x": Ref(gather, 1, shape=(2,))})
    spec = replace(spec, instances={i: node}, buffers={gather: Buffer("F64", 4)})
    out = OutputRef(i, "out")
    with pytest.raises(ValueError, match="Sum.compute.*input 'x' overlaps output 'out'"):
        check_board(registry, replace(spec, in_place={out: Ref(gather, 2)}))
    board = replace(spec, in_place={out: Ref(gather, 3)})
    assert check_board(registry, board).resolve(Ref(out)) == Ref(gather, 3)


def test_scalar_and_matrix_event_outputs(tmp_path: Path, registry: RegistrySpec, m: Any) -> None:
    with Graph() as g:
        quote = m.Quote(price=m.F64.external("price"))
        assert isinstance(quote.mid, m.F64) and not quote.mid.is_event
        assert quote.book.is_event and quote.book.shape == (2, 1)
        assert quote.book.element_type is m.F64
        g.add_output("mid", quote.mid)
        g.add_output("book", quote.book)

    run = build_server(tmp_path, compile_board(g, registry))
    check_transcript(
        run,
        ({"cmd": "set_external", "name": "price", "value": 10}, {}),
        ({"cmd": "call_main_only"}, {}),
        ({"cmd": "get_output", "name": "mid"}, {"data": 10}),
        ({"cmd": "get_event", "name": "book"}, {"data": [9, 11], "fired": True}),
    )


def test_rolling_dot_only_advances_on_x(tmp_path: Path, registry: RegistrySpec, m: Any) -> None:
    with Graph() as g:
        x = m.F64.external_tensor("x", (32,))
        y = m.RollingTensor(x=x, window=100)
        g.add_output("z", m.DotTensor(a=x, b=y))
        g.add_output("other", m.F64.external("other"))

    run = build_server(tmp_path, compile_board(g, registry))
    z = {"cmd": "get_output", "name": "z"}
    check_transcript(
        run,
        (z, {"data": None}),
        ({"cmd": "set_external", "name": "x", "value": [1] * 32}, {}),
        ({"cmd": "call"}, {}), (z, {"data": 32}),
        ({"cmd": "set_external", "name": "other", "value": 7}, {}),
        ({"cmd": "call"}, {}), (z, {"data": 32}),
        ({"cmd": "set_external", "name": "x", "value": [2] * 32}, {}),
        ({"cmd": "call"}, {}), (z, {"data": 192}),
        params=export_params_json(g),
    )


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
    run = build_server(tmp_path_factory.mktemp("rolling"), emit_board(registry, spec))
    return run, export_params_json(g)


def test_two_windows_share_a_type_and_can_change_at_creation(
    rolling_board: tuple[Server, str],
) -> None:
    run, defaults = rolling_board
    params = json.loads(defaults)
    params[0]["value"] = 3
    for config, expected in [(defaults, [4, 5]), (json.dumps(params), [7, 10])]:
        check_transcript(
            run,
            ({"cmd": "set_external", "name": "x", "value": [1, 2]}, {}),
            ({"cmd": "call"}, {}),
            ({"cmd": "set_external", "name": "x", "value": [2, 3]}, {}),
            ({"cmd": "call"}, {}),
            ({"cmd": "set_external", "name": "x", "value": [4, 5]}, {}),
            ({"cmd": "call"}, {}),
            ({"cmd": "get_output", "name": "a"}, {"data": expected}),
            ({"cmd": "get_output", "name": "b"}, {"data": [6, 8]}),
            params=config,
        )


def test_zero_window_rejected_at_board_creation(rolling_board: tuple[Server, str]) -> None:
    run, defaults = rolling_board
    params = json.loads(defaults)
    params[1]["value"] = 0
    with pytest.raises(subprocess.CalledProcessError) as failure:
        run([], params=json.dumps(params))
    assert failure.value.returncode == 1
    assert "RollingTensor window must be positive" in failure.value.stderr


def test_float_vector_samples_on_double_tick(
    tmp_path: Path, registry: RegistrySpec, m: Any
) -> None:
    with Graph() as g:
        x = m.F32.external_tensor("x", (2,))
        tick = m.F64.external("tick")
        g.add_output("swapped", m.SwapPair(x=x.trigger_like(tick)))

    run = build_server(tmp_path, compile_board(g, registry))
    swapped = {"cmd": "get_output", "name": "swapped"}
    check_transcript(
        run,
        ({"cmd": "set_external", "name": "x", "value": [1.5, -2.25]}, {}),
        ({"cmd": "call"}, {}), (swapped, {"data": [None, None]}),
        ({"cmd": "set_external", "name": "tick", "value": 1}, {}),
        ({"cmd": "call"}, {}), (swapped, {"data": [-2.25, 1.5]}),
    )


def test_window_samples_current_data_once_per_tick(
    tmp_path: Path, registry: RegistrySpec, m: Any
) -> None:
    with Graph() as g:
        x = m.F64.external_tensor("x", (2,))
        tick = m.F64.external("tick")
        g.add_output("sum", m.RollingTensor(x=x.trigger_like(tick), window=2))

    run = build_server(tmp_path, compile_board(g, registry))
    total = {"cmd": "get_output", "name": "sum"}
    pulse = {"cmd": "set_external", "name": "tick", "value": 1}
    check_transcript(
        run,
        ({"cmd": "set_external", "name": "x", "value": [2, 3]}, {}),
        ({"cmd": "call"}, {}), (total, {"data": [None, None]}),
        (pulse, {}), ({"cmd": "call"}, {}), (total, {"data": [2, 3]}),
        ({"cmd": "set_external", "name": "x", "value": [4, 5]}, {}),
        ({"cmd": "call"}, {}), (total, {"data": [2, 3]}),
        (pulse, {}), ({"cmd": "call"}, {}), (total, {"data": [6, 8]}),
        (pulse, {}), ({"cmd": "call"}, {}), (total, {"data": [8, 10]}),
        params=export_params_json(g),
    )


def test_unexported_tensor_survives_between_updates(
    tmp_path: Path, registry: RegistrySpec, m: Any
) -> None:
    with Graph() as g:
        x = m.F64.external_tensor("x", (2,))
        tick = m.F64.external("tick")
        held = m.RollingTensor(x=x.trigger_like(tick), window=1)
        g.add_output("dot", m.DotTensor(a=x, b=held))

    run = build_server(tmp_path, compile_board(g, registry))
    check_transcript(
        run,
        ({"cmd": "set_external", "name": "x", "value": [2, 3]}, {}),
        ({"cmd": "set_external", "name": "tick", "value": 1}, {}),
        ({"cmd": "call"}, {}),
        ({"cmd": "set_external", "name": "x", "value": [5, 7]}, {}),
        ({"cmd": "call"}, {}), ({"cmd": "get_output", "name": "dot"}, {"data": 31}),
        params=export_params_json(g),
    )


def test_one_out_of_line_sum_at_two_lengths(tmp_path: Path, registry: RegistrySpec, m: Any) -> None:
    with Graph() as g:
        x = m.F64.external_tensor("x", (5,))
        g.add_output("five", m.Sum(x))
        g.add_output("seven", m.Sum(Tensor.from_1d([x[0], x[1], x[2], x[3], x[4], x[1], x[4]])))

    run = build_server(
        tmp_path, compile_board(g, registry), node_source=_CPP / "tests/nodes/sum.cpp"
    )
    check_transcript(
        run,
        ({"cmd": "set_external", "name": "x", "value": [1, 2, 3, 4, 5]}, {}),
        ({"cmd": "call"}, {}),
        ({"cmd": "get_output", "name": "five"}, {"data": 15}),
        ({"cmd": "get_output", "name": "seven"}, {"data": 22}),
    )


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

    run = build_server(tmp_path, compile_board(g, registry))
    check_transcript(
        run,
        ({"cmd": "set_external", "name": "data", "value": [1, 2, 3, 4, 5, 6]}, {}),
        ({"cmd": "call"}, {}),
        ({"cmd": "get_output", "name": "difference"}, {"data": 5 - 2}),
    )


def test_output_buffer_is_column_major_and_separate_from_inputs(
    tmp_path: Path, registry: RegistrySpec, m: Any
) -> None:
    with Graph() as g:
        a = m.F64.external_tensor("a", (2, 2))
        square = m.MatMul(a=a, b=a)
        g.add_output("square", square)
        data = m.F64.external_tensor("data", (2, 3))
        g.add_output("rows", m.RowSums(a=data, b=square))

    run = build_server(tmp_path, compile_board(g, registry))
    check_transcript(
        run,
        ({"cmd": "set_external", "name": "a", "value": [1, 2, 3, 4]}, {}),
        ({"cmd": "set_external", "name": "data", "value": [1, 2, 3, 4, 5, 6]}, {}),
        ({"cmd": "call"}, {}),
        ({"cmd": "get_output", "name": "square"}, {"data": [7, 10, 15, 22]}),
        ({"cmd": "get_output", "name": "rows"}, {"data": [31, 44]}),
    )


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

    run = build_server(
        tmp_path, compile_board(g, registry), node_source=_CPP / "tests/nodes/sum.cpp"
    )
    values = [1, 2, 3, 10, 20, 30, 100, 200, 300, 1000, 2000, 3000]
    check_transcript(
        run,
        ({"cmd": "set_external", "name": "a", "value": [1, 2, 3]}, {}),
        ({"cmd": "set_external", "name": "b", "value": [1, 10, 100, 1000]}, {}),
        ({"cmd": "call"}, {}),
        ({"cmd": "get_output", "name": "element"}, {"data": 200}),
        ({"cmd": "get_output", "name": "column_sum"}, {"data": 60}),
        ({"cmd": "get_output", "name": "total"}, {"data": 6666}),
        ({"cmd": "get_output", "name": "corners"}, {"data": [1, 3000]}),
        ({"cmd": "get_output", "name": "c"}, {"data": values}),
        ({"cmd": "get_output", "name": "col"}, {"data": [10, 20, 30]}),
        ({"cmd": "get_output", "name": "one"}, {"data": [200]}),
        ({"cmd": "get_output", "name": "block"}, {"data": [20, 30, 100, 200]}),
    )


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

    run = build_server(tmp_path, compile_board(g, registry))
    pair = {"cmd": "get_output", "name": "pair"}
    check_transcript(
        run,
        ({"cmd": "set_external", "name": "a", "value": [1, 2, 3]}, {}),
        ({"cmd": "set_external", "name": "b", "value": [1, 10, 100, 1000]}, {}),
        ({"cmd": "call"}, {}), (pair, {"data": [200, 3000]}),
        ({"cmd": "set_external", "name": "a", "value": [4, 5, 6]}, {}),
        ({"cmd": "call_group", "name": "left"}, {}), (pair, {"data": [500, 6000]}),
        ({"cmd": "set_external", "name": "b", "value": [2, 20, 200, 2000]}, {}),
        ({"cmd": "call_group", "name": "right"}, {}), (pair, {"data": [1000, 12000]}),
    )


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

    run = build_server(tmp_path, compile_board(g, registry))
    check_transcript(
        run,
        ({"cmd": "set_external", "name": "x", "value": list(range(1, 13))}, {}),
        ({"cmd": "call"}, {}),
        ({"cmd": "get_output", "name": "transposed"}, {"data": 2}),
        ({"cmd": "get_output", "name": "flat"}, {"data": 5}),
        ({"cmd": "get_output", "name": "run"}, {"data": [7, 8]}),
    )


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

    run = build_server(tmp_path, compile_board(g, registry))
    check_transcript(
        run,
        ({"cmd": "set_external", "name": "x", "value": list(range(1, 13))}, {}),
        ({"cmd": "call"}, {}), ({"cmd": "get_output", "name": "sum"}, {"data": None}),
        ({"cmd": "set_external", "name": "tick", "value": 1}, {}),
        ({"cmd": "call"}, {}),
        ({"cmd": "get_output", "name": "sample"}, {"data": [4, 5, 6, 7, 8, 9]}),
        ({"cmd": "get_output", "name": "sum"}, {"data": 11}),
        params=export_params_json(g),
    )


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
    run = build_server(tmp_path, emit_board(registry, spec))
    check_transcript(
        run, ({"cmd": "get_output", "name": "last"}, {"data": 3}), params=export_params_json(g)
    )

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

    run = build_server(
        tmp_path, compile_board(g, registry), node_source=_CPP / "tests/nodes/sum.cpp"
    )
    read = {"cmd": "get_event", "name": "alert"}
    check_transcript(
        run,
        ({"cmd": "set_external", "name": "x", "value": 3}, {}),
        ({"cmd": "call_main_only"}, {}), (read, {"data": 3, "fired": True}),
        ({"cmd": "set_external", "name": "y", "value": 7}, {}),
        ({"cmd": "call_main_only"}, {}), (read, {"data": 3, "fired": False}),
        ({"cmd": "get_output", "name": "both"}, {"data": [3, 7]}),
        ({"cmd": "set_external", "name": "x", "value": 5}, {}),
        ({"cmd": "call_main_only"}, {}), (read, {"data": 5, "fired": True}),
        params=export_params_json(g),
    )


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
    run = build_server(tmp_path, emit_board(registry, spec))
    check_transcript(
        run,
        ({"cmd": "get_output", "name": "copy"}, {"data": [0, 1, 2, 3]}),
        ({"cmd": "get_output", "name": "tail"}, {"data": [2, 3]}),
        params=export_params_json(g),
    )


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

    run = build_server(tmp_path, compile_board(g, registry))
    check_transcript(
        run, ({"cmd": "get_output", "name": "copy"}, {"data": [2, 3, 2, 3]}),
        params=export_params_json(g),
    )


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
        FOUR = 4

    with Graph() as g:
        g.add_output("copy", m.Snapshot(m.F64.external_tensor("x", (Width.FOUR,))))
    x = lower_board(g, registry).externals["x"]
    assert isinstance(x, Buffer)
    assert x.shape == (4,) and type(x.shape[0]) is int
