"""Lists of vectors and matrices from C++ registration to a running board."""

import json
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from tapeout import Graph, Tensor
from tapeout.codegen import generate_bundle
from tapeout.compile import compile_board, export_params_json, lower_board
from tapeout.prep import load_graph_json
from tapeout.registry import RegistrySpec, load_registry_schema
from tests.compile.test_compile_board import check_transcript
from tests.emit import _CPP, _compile_init_expect_failure, compile_cpp, dump_registry
from tests.emit.server import Server, build_server
from tests.test_codegen import _import_module_from_path


@pytest.fixture(scope="module")
def registry(tmp_path_factory: pytest.TempPathFactory) -> RegistrySpec:
    path = dump_registry(tmp_path_factory.mktemp("tensor_lists"), """\
#include <nodes/basic.hpp>
#include <nodes/lists.hpp>
#include <tapeout/constant.hpp>
#include <tapeout/registry.hpp>
#include <iostream>

tapeout::Register<tapeout_test::ConcatTensors> concat{};
tapeout::RegisterFamily<tapeout_test::StackTensors> stack{};
tapeout::Register<tapeout_test::SumTensors> sum{};
tapeout::Register<tapeout_test::InitialTensorSum> initial{};
tapeout::Register<tapeout_test::SumLevelSizes> levels{};
tapeout::Register<tapeout_test::LastCorners> corners{};
tapeout::Register<tapeout_test::ShiftValues> shift{};
tapeout::Register<tapeout_test::Add> add{};
tapeout::Register<tapeout::RuntimeConstantF64> runtime{};
tapeout::Register<tapeout::RuntimeConstantF32> single{};

int main() { return tapeout::dump_registry(std::cout, std::cerr); }
""")
    return load_registry_schema(path)


@pytest.fixture(scope="module")
def m(registry: RegistrySpec, tmp_path_factory: pytest.TempPathFactory) -> Any:
    directory = tmp_path_factory.mktemp("list_bindings")
    shapes = directory / "list_shapes.py"
    shapes.write_text('''\
def concat(inputs, params):
    assert isinstance(inputs["tensors"], tuple)
    return (sum(n for (n,) in inputs["tensors"]),)

def count(inputs, params):
    n = len(inputs["values"])
    assert inputs == {"values": ((),) * n}
    return (n,)
''')
    nodes = directory / "tensor_list_nodes.py"
    nodes.write_text(generate_bundle(registry))
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(sys.modules, shapes.stem, _import_module_from_path(shapes.stem, shapes))
        module = _import_module_from_path(nodes.stem, nodes)
    shapes.unlink()
    return module


def test_mypy_checks_tensor_list_ranks(tmp_path: Path, registry: RegistrySpec) -> None:
    (tmp_path / "nodes.py").write_text(generate_bundle(registry))
    (tmp_path / "list_shapes.pyi").write_text("""\
def concat(inputs: dict[str, tuple[tuple[int], ...]], params: dict[str, object]) -> tuple[int]: ...
def count(inputs: dict[str, tuple[tuple[()], ...]], params: dict[str, object]) -> tuple[int]: ...
""")
    (tmp_path / "client.py").write_text("""\
from collections.abc import Sequence
from nodes import F64, ConcatTensors, LastCorners
from tapeout import Tensor1D, Tensor2D

def check(rows: Sequence[Tensor1D[F64]], matrices: Sequence[Tensor2D[F64]]) -> None:
    ConcatTensors(rows)
    LastCorners(matrices)
    ConcatTensors(matrices)  # type: ignore[arg-type]
    LastCorners(rows)  # type: ignore[arg-type]
""")
    subprocess.run([sys.executable, "-m", "mypy", "--strict", str(tmp_path)], check=True)


@pytest.fixture(scope="module")
def vectors(m: Any, registry: RegistrySpec, tmp_path_factory: pytest.TempPathFactory) -> Server:
    with Graph() as g:
        a = m.F64.external_tensor("a", (2,))
        b = m.F64.external_tensor("b", (3,))
        joined = m.ConcatTensors(tensors=[a, b])
        g.add_output("joined", joined)
        g.add_output("twice", m.Add(a=joined[3], b=joined[3]))
        g.add_output("stack", m.StackTensors(tensors=[a, b[1:]]))
        g.add_output("empty", m.SumTensors([]))
        g.add_output("shifted", m.ShiftValues(values=[a[0], a[1]], by=b[0]))
    return build_server(tmp_path_factory.mktemp("vectors"), compile_board(g, registry))


def test_join_different_lengths_and_read_element_three(vectors: Server) -> None:
    check_transcript(
        vectors,
        ({"cmd": "set_external", "name": "a", "value": [1, 2]}, {}),
        ({"cmd": "set_external", "name": "b", "value": [3, 4, 5]}, {}),
        ({"cmd": "call"}, {}),
        ({"cmd": "get_output", "name": "joined"}, {"data": [1, 2, 3, 4, 5]}),
        ({"cmd": "get_output", "name": "twice"}, {"data": 8}),
    )


def test_stack_infers_row_count_and_width(vectors: Server) -> None:
    check_transcript(
        vectors,
        ({"cmd": "set_external", "name": "a", "value": [1, 2]}, {}),
        ({"cmd": "set_external", "name": "b", "value": [9, 3, 4]}, {}),
        ({"cmd": "call"}, {}),
        ({"cmd": "get_output", "name": "stack"}, {"data": [1, 3, 2, 4]}),
    )


def test_stack_rejects_unequal_lengths(m: Any) -> None:
    with Graph(), pytest.raises(ValueError, match="conflicting bindings.*'k'"):
        m.StackTensors([m.F64.external_tensor("a", (2,)), m.F64.external_tensor("b", (3,))])


def test_stack_rejects_matrix(m: Any) -> None:
    with Graph(), pytest.raises(ValueError, match="expects rank 1"):
        m.StackTensors([m.F64.external_tensor("a", (2, 2))])


def test_sum_of_empty_tensor_list_is_zero(vectors: Server) -> None:
    check_transcript(vectors, ({"cmd": "get_output", "name": "empty"}, {"data": 0}))


def test_join_empty_list_rejects_zero_output_size(m: Any) -> None:
    with Graph(), pytest.raises(ValueError, match=r"positive ints, got \(0,\)"):
        m.ConcatTensors([])


def test_stack_empty_list_leaves_width_unbound(m: Any) -> None:
    with Graph(), pytest.raises(ValueError, match="unbound template parameter.*'k'"):
        m.StackTensors([])


def test_scalar_list_shapes_size_vector_and_omit_single_scalar(vectors: Server) -> None:
    check_transcript(
        vectors,
        ({"cmd": "set_external", "name": "a", "value": [1, 2]}, {}),
        ({"cmd": "set_external", "name": "b", "value": [3, 4, 5]}, {}),
        ({"cmd": "call"}, {}),
        ({"cmd": "get_output", "name": "shifted"}, {"data": [4, 5]}),
    )


def test_mix_column_gather_and_ephemeral_tensor(
    tmp_path: Path, registry: RegistrySpec, m: Any
) -> None:
    with Graph() as g:
        matrix = m.F64.external_tensor("m", (2, 2))
        a, b = m.F64.external("a"), m.F64.external("b")
        gathered = Tensor.from_1d([b, a, b])
        shifted = m.ShiftValues(values=[b], by=a)
        g.add_output("joined", m.ConcatTensors([matrix[:, 1], gathered, shifted]))
        g.add_output("corners", m.LastCorners([matrix[:, :1], matrix]))
        g.add_trigger_group("a_only", [a])
    check_transcript(
        build_server(tmp_path, compile_board(g, registry)),
        ({"cmd": "set_external", "name": "m", "value": [1, 2, 3, 4]}, {}),
        ({"cmd": "set_external", "name": "a", "value": 5}, {}),
        ({"cmd": "set_external", "name": "b", "value": 6}, {}),
        ({"cmd": "call"}, {}),
        ({"cmd": "get_output", "name": "joined"}, {"data": [3, 4, 6, 5, 6, 11]}),
        ({"cmd": "get_output", "name": "corners"}, {"data": 6}),
        ({"cmd": "set_external", "name": "a", "value": 7}, {}),
        ({"cmd": "call_group", "name": "a_only"}, {}),
        ({"cmd": "get_output", "name": "joined"}, {"data": [3, 4, 6, 7, 6, 13]}),
    )


def test_struct_slice_uses_level_stride(tmp_path: Path, registry: RegistrySpec, m: Any) -> None:
    with Graph() as g:
        book = m.Level.external_tensor("book", (4,))
        g.add_output("size", m.SumLevelSizes([book[2:]]))
    compile_cpp(tmp_path, """\
#include <host.hpp>
#include <nodes/lists.hpp>
int main() {
    Host h(lookup("board"));
    auto book = h.input("book");
    auto* levels = static_cast<tapeout_test::Level*>(book.data);
    levels[1] = {101, 5};
    levels[2] = {102, 7};
    levels[3] = {103, 11};
    book.mark();
    h.run();
    assert(value(h.output("size")) == 18);
}
""", board=compile_board(g, registry, shared=False))


@pytest.mark.parametrize("view", ["row", "step", "transpose"])
def test_non_contiguous_view_names_member(m: Any, registry: RegistrySpec, view: str) -> None:
    with Graph() as g:
        matrix = m.F64.external_tensor("m", (2, 2))
        vector = m.F64.external_tensor("x", (4,))
        if view == "transpose":
            output = m.LastCorners([matrix, matrix.T])
            port = "LastCorners.matrices"
        else:
            output = m.ConcatTensors([vector, matrix[0, :] if view == "row" else vector[::2]])
            port = "ConcatTensors.tensors"
        g.add_output("out", output)
    with pytest.raises(ValueError, match=rf"{port}\[1\]: non-contiguous"):
        lower_board(g, registry)


def _expect_stale_size_error(
    tmp_path: Path, bundle: dict[str, str], original_port: str, fixed_port: str
) -> None:
    header = tmp_path / "nodes/lists.hpp"
    header.parent.mkdir()
    original = (_CPP / "tests/nodes/lists.hpp").read_text()
    header.write_text(original.replace(original_port, fixed_port, 1))
    error = _compile_init_expect_failure(tmp_path, bundle)
    assert "tapeout: tensor size in the graph differs from the size this port declares" in error


@pytest.mark.parametrize("lengths", [(3, 2), (2, 3)], ids=["bad-first", "bad-second"])
def test_stale_fixed_header_checks_each_vector(
    tmp_path: Path, m: Any, registry: RegistrySpec, lengths: tuple[int, int]
) -> None:
    with Graph() as g:
        a = m.F64.external_tensor("a", (lengths[0],))
        b = m.F64.external_tensor("b", (lengths[1],))
        g.add_output("joined", m.ConcatTensors([a, b]))
    _expect_stale_size_error(
        tmp_path, compile_board(g, registry),
        'ListIn<Vector<double>, "tensors">', 'ListIn<Vector<double, 2>, "tensors">'
    )


def test_stale_fixed_header_checks_second_matrix_columns(
    tmp_path: Path, m: Any, registry: RegistrySpec
) -> None:
    with Graph() as g:
        a = m.F64.external_tensor("a", (2, 2))
        b = m.F64.external_tensor("b", (2, 3))
        g.add_output("corners", m.LastCorners([a, b]))
    _expect_stale_size_error(
        tmp_path, compile_board(g, registry),
        'ListIn<Matrix<double, 2>, "matrices">', 'ListIn<Matrix<double, 2, 2>, "matrices">'
    )


def test_init_requires_last_selected_element_of_second_gather(
    m: Any, registry: RegistrySpec
) -> None:
    with Graph() as g:
        a, b = m.RuntimeConstantF64(1.0), m.RuntimeConstantF64(2.0)
        first = Tensor.from_1d([a, b])
        late = m.Add(a=a, b=b)
        dense = Tensor(m.F64, g, spec=Tensor.from_1d([a, b, late, a]).materialize())
        g.add_output("total", m.InitialTensorSum([first, dense[1:3]]))
    with pytest.raises(ValueError, match=r"tensors\[1\].*without an initializing writer"):
        lower_board(g, registry)


def test_saved_join_compiles_without_shape_module(
    tmp_path: Path, registry: RegistrySpec, m: Any
) -> None:
    with Graph() as g:
        a = m.F64.external_tensor("a", (2,))
        g.add_output("joined", m.ConcatTensors([a, a[:1]]))
    saved = load_graph_json(g.to_json())
    check_transcript(
        build_server(tmp_path, compile_board(saved, registry, require_contracts=True)),
        ({"cmd": "set_external", "name": "a", "value": [1, 2]}, {}),
        ({"cmd": "call"}, {}),
        ({"cmd": "get_output", "name": "joined"}, {"data": [1, 2, 1]}),
    )


def test_lazy_tensor_sequence_evaluates_each_member_once(m: Any) -> None:
    class LazyVectors(Sequence[Any]):
        def __len__(self) -> int:
            return 2

        def __getitem__(self, index: int | slice) -> Any:
            return Tensor.from_1d([m.RuntimeConstantF64((2.0, 4.0)[index])])

    with Graph() as g:
        g.add_output("joined", m.ConcatTensors(LazyVectors()))
    assert [p["value"] for p in json.loads(export_params_json(g))] == [2.0, 4.0]


def test_tensor_list_rejects_wrong_element_and_graph_before_wiring(m: Any) -> None:
    other = m.F64.external_tensor("other", (1,), graph=Graph())
    with Graph() as g:
        a = m.F64.external_tensor("a", (1,))
        wrong = m.F32.external_tensor("wrong", (1,))
        before = g.to_json()
        with pytest.raises(TypeError, match=r"tensors\[1\].*F64"):
            m.ConcatTensors([a, wrong])
        with pytest.raises(ValueError, match=r"tensors\[1\].*Graph"):
            m.ConcatTensors([a, other])
        assert g.to_json() == before
