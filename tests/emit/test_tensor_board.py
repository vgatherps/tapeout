"""Whole tensor ports from a C++ registry through the Python graph and native server."""

from dataclasses import replace
from enum import IntEnum
from pathlib import Path
from typing import Any

import pytest

from tapeout import Graph
from tapeout.codegen import generate_bundle
from tapeout.compile import compile_board, export_params_json, lower_board
from tapeout.emit import Buffer, Ref, emit_board
from tapeout.ir.refs import ExternalRef
from tapeout.registry import RegistrySpec, load_registry_schema
from tapeout.types import Tensor
from tests.compile.test_compile_board import check_transcript
from tests.emit import (
    _CPP,
    _compile_init_expect_failure,
    _compile_init_expect_success,
    compile_cpp,
    dump_registry,
)
from tests.emit.server import build_server
from tests.test_codegen import _import_module_from_path


@pytest.fixture(scope="module")
def registry_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return dump_registry(tmp_path_factory.mktemp("tensor_boards"), """\
#include "nodes/tensors.hpp"
#include <tapeout/constant.hpp>
#include <tapeout/registry.hpp>
#include <iostream>

tapeout::RegisterFamily<tapeout_test::DotTensor> dot{};
tapeout::RegisterFamily<tapeout_test::RollingTensor> rolling{};
tapeout::RegisterFamily<tapeout_test::TensorWindowSum> window{};
tapeout::RegisterFamily<tapeout_test::MatMul> matmul{};
tapeout::RegisterFamily<tapeout_test::RowSums> rows{};
tapeout::Register<tapeout_test::Sum> sum{};
tapeout::Register<tapeout_test::ReverseThree> reverse{};
tapeout::Register<tapeout_test::CornerDifference> corners{};
tapeout::Register<tapeout_test::Snapshot> snapshot{};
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
    )


def test_window_samples_current_data_once_per_tick(
    tmp_path: Path, registry: RegistrySpec, m: Any
) -> None:
    with Graph() as g:
        x = m.F32.external_tensor("x", (2,))
        tick = m.F64.external("tick")
        g.add_output("sum", m.TensorWindowSum(x=x.trigger_like(tick), window=2))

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
