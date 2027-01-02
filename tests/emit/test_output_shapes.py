"""Python output shapes from registration through compiled C++ calls."""

import json
import subprocess
import sys
from dataclasses import replace
from enum import IntEnum
from pathlib import Path
from types import ModuleType
from typing import NamedTuple, cast

import pytest

from tapeout import Graph, NodeCall
from tapeout.codegen import generate_bundle
from tapeout.codegen.generate import main as codegen_cli
from tapeout.codegen.runtime import checked_shape
from tapeout.compile import compile_board, lower_board
from tapeout.emit import Instance, emit_board
from tapeout.ir.refs import OutputRef
from tapeout.prep import GraphValidationError, load_graph_dict, load_graph_json
from tapeout.registry import (
    MethodSpec,
    NodeSpec,
    PortSpec,
    RegistrySpec,
    StructuralScalar,
    load_registry_schema,
)
from tests.emit import _CPP, _compile_init_expect_failure, dump_registry
from tests.emit._generated import generate_and_load, load_generated_module
from tests.emit.server import Server, build_server


@pytest.fixture(scope="module")
def registry_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return dump_registry(
        tmp_path_factory.mktemp("shapes"),
        """\
#include "nodes/tensors.hpp"
#include <tapeout/registry.hpp>
#include <iostream>

tapeout::Register<tapeout_test::Softmax> softmax{};
tapeout::RegisterFamily<tapeout_test::Repeat> repeat{};
tapeout::RegisterFamily<tapeout_test::Longer> longer{};
tapeout::RegisterFamily<tapeout_test::TilePrefix> tile{};
tapeout::RegisterFamily<tapeout_test::DotTensor> dot{};
tapeout::Register<tapeout_test::ReverseThree> reverse{};
tapeout::Register<tapeout_test::ThreeRows> rows{};
tapeout::RegisterFamily<tapeout_test::BarBuilder> bars{};
tapeout::Register<tapeout_test::Quote> quote{};
tapeout::RegisterFamily<tapeout_test::RollingTensor> rolling{};
tapeout::RegisterFamily<tapeout_test::MatMul> matmul{};
tapeout::RegisterFamily<tapeout_test::RowSums> row_sums{};
tapeout::Register<tapeout_test::Sum> sum{};

int main() { return tapeout::dump_registry(std::cout, std::cerr); }
""",
        node_source=_CPP / "tests/nodes/sum.cpp",
    )


@pytest.fixture(scope="module")
def registry(registry_path: Path) -> RegistrySpec:
    return load_registry_schema(registry_path)


def write_shapes(tmp_path: Path, repeat: str) -> Path:
    functions = tmp_path / "tensor_shapes.py"
    functions.write_text(f'''\
type Inputs = dict[str, tuple[int, ...]]

def like_x(inputs: Inputs, params: dict[str, object]) -> tuple[int, ...]:
    return inputs["x"]

def repeated(inputs: Inputs, params: dict[str, int]) -> tuple[int]:
    return {repeat}

def longer(inputs: Inputs, params: dict[str, int]) -> tuple[int]:
    return (max(params["N"], params["M"]),)

def tiles(inputs: Inputs, params: dict[str, object]) -> tuple[int, int]:
    cfg = params["cfg"]
    assert type(cfg) is dict and type(cfg["copies"]) is int
    assert type(cfg["scale"]) is float and type(cfg["reverse"]) is bool
    assert params["N"] == inputs["x"][0]
    return (inputs["x"][0] // 2 + 1, cfg["copies"])
''')
    return functions


def bindings(
    tmp_path: Path, registry: RegistrySpec, repeat: str = '(2 * params["N"],)'
) -> ModuleType:
    functions = write_shapes(tmp_path, repeat)
    with pytest.MonkeyPatch.context() as patch:
        module = load_generated_module(functions)
        patch.setitem(sys.modules, functions.stem, module)
        return generate_and_load(tmp_path, registry)


@pytest.fixture(scope="module")
def shapes_board(tmp_path_factory: pytest.TempPathFactory, registry: RegistrySpec) -> Server:
    directory = tmp_path_factory.mktemp("shapes_board")
    m = bindings(directory, registry)
    with Graph() as graph:
        for n in (5, 7):
            y = m.Softmax(m.F64.external_tensor(f"x{n}", (n,)))
            assert y.shape == (n,)
            graph.add_output(f"y{n}", y)
            graph.add_output(f"fourth{n}", y[3])

        ry = m.Repeat(m.F64.external_tensor("rx", (4,)))
        assert ry.shape == (8,)
        dot = m.DotTensor(a=ry, b=ry)
        graph.add_output("dot", dot)

        cfg = m.TileConfig(copies=2, scale=2.5, reverse=True)
        out = m.TilePrefix(x=m.F64.external_tensor("tx", (6,)), cfg=cfg)
        assert out.tiles.shape == (4, 2) and out.copy.shape == (6,)
        graph.add_output("tiles", out.tiles)
        graph.add_output("copy", out.copy)

        sy = m.Repeat(m.F64.external_tensor("sx", (2,)))
        graph.add_output("sy", sy)

    # Compile from saved JSON after removing tensor_shapes.py to prove no shape module is needed.
    (directory / "tensor_shapes.py").unlink()
    saved = load_graph_json(graph.to_json())
    assert isinstance(sy.ref, OutputRef)
    call = saved.nodes[sy.ref.node_id]
    assert isinstance(call, NodeCall) and call.output_shapes == (("y", (4,)),)
    spec = lower_board(saved, registry)
    assert spec.instances[dot.ref.node_id].nttp_args["n"] == StructuralScalar("u64", 8)
    return build_server(directory, emit_board(registry, spec))


def test_shape_functions_report_only_non_template_sizes(registry_path: Path) -> None:
    nodes = json.loads(registry_path.read_text())["nodes"]
    dims = {
        (node["name"], port["name"]): port["dims"]
        for node in nodes
        for port in node["methods"][0]["ports"]
        if "shape_fn" in port
    }
    assert dims["ThreeRows", "y"] == [3, None]
    assert dims["TilePrefix", "copy"] == [None]
    assert dims["TilePrefix", "tiles"] == [None, None]
    assert dims["Repeat", "y"] == [None]
    assert dims["Longer", "y"] == [None]


def test_instance_shape_order_does_not_affect_identity() -> None:
    shapes = (("copy", (6,)), ("tiles", (4, 2)))
    instance = Instance("TilePrefix", {}, output_shapes=shapes)
    assert replace(instance, output_shapes=shapes[::-1]) in {instance}


@pytest.mark.parametrize("node", [NodeCall("Repeat"), Instance("Repeat", {})])
@pytest.mark.parametrize("key", ["", 1])
def test_output_shape_keys_must_be_nonempty_strings(
    node: NodeCall | Instance, key: str | int
) -> None:
    with pytest.raises(ValueError, match="non-empty string"):
        replace(node, output_shapes=((cast(str, key), (4,)),))


@pytest.mark.parametrize("node", [NodeCall("Repeat"), Instance("Repeat", {})])
def test_duplicate_output_shapes_are_rejected(node: NodeCall | Instance) -> None:
    with pytest.raises(ValueError, match="duplicate output shape"):
        replace(node, output_shapes=(("y", (7,)), ("y", (8,))))


def test_instance_rejects_invalid_dimensions() -> None:
    with pytest.raises(ValueError, match="Repeat.y"):
        Instance("Repeat", {}, output_shapes=(("y", (0,)),))


def test_shape_function_result_uses_plain_tuple_and_int() -> None:
    class Size(IntEnum):
        FOUR = 4

    class Shape(NamedTuple):
        length: Size

    result = checked_shape(Shape(Size.FOUR), (None,), "repeat")
    assert type(result) is tuple
    assert type(result[0]) is int


@pytest.mark.parametrize("path", ["nodes.__debug__", "__debug__.size"])
def test_shape_function_path_rejects_debug(path: str) -> None:
    with pytest.raises(ValueError, match="invalid shape_fn path"):
        PortSpec(name="y", access="write", kind="tensor", type="F64", dims=(None,), shape_fn=path)


def test_shape_function_port_rejects_parameter_dimension() -> None:
    with pytest.raises(ValueError, match="'N'.*shape_fn"):
        PortSpec(
            name="y",
            access="write",
            kind="tensor",
            type="F64",
            dims=("N", None),
            shape_fn="shapes.like_x",
        )


def test_split_package_calls_shape_function(tmp_path: Path, registry_path: Path) -> None:
    write_shapes(tmp_path, "(9,)")
    codegen_cli([str(registry_path), "--split-dir", str(tmp_path / "split_nodes")])
    client = tmp_path / "client.py"
    client.write_text("""\
from split_nodes import F64, Repeat
from tapeout import Graph

with Graph():
    assert Repeat(F64.external_tensor("x", (4,))).shape == (9,)
""")
    subprocess.run([sys.executable, str(client)], check=True)


def test_distinct_output_shapes_get_distinct_node_ids(
    tmp_path: Path, registry: RegistrySpec
) -> None:
    m = bindings(tmp_path, registry)
    with Graph() as graph:
        y = m.Softmax(m.F64.external_tensor("x", (5,)))
        assert isinstance(y.ref, OutputRef)
        call = graph.nodes[y.ref.node_id]
        assert isinstance(call, NodeCall)
        other = replace(call, output_shapes=(("y", (7,)),))
        assert graph.add_node(other) != y.ref.node_id


def test_softmax_lengths_and_index(shapes_board: Server) -> None:
    for n in (5, 7):
        with shapes_board.start() as board:
            board.set(**{f"x{n}": [0] * n})
            board.call()
            assert board.get(f"y{n}") == [1 / n] * n
            assert board.get(f"fourth{n}") == 1 / n


def test_repeat_infers_downstream_template(shapes_board: Server) -> None:
    with shapes_board.start() as board:
        board.set(rx=[1, 2, 3, 4])
        board.call()
        assert board.get("dot") == 60


_SIZE_ERROR = "tapeout: tensor size in the graph differs from the size this port declares"


def test_shape_function_must_match_fixed_rows(tmp_path: Path, registry: RegistrySpec) -> None:
    m = bindings(tmp_path, registry)
    with Graph(), pytest.raises(ValueError, match=r"ThreeRows.*'y'.*tensor_shapes\.like_x.*3"):
        m.ThreeRows(m.F64.external_tensor("x", (4, 2)))


def test_recorded_shape_must_match_fixed_rows(tmp_path: Path, registry: RegistrySpec) -> None:
    m = bindings(tmp_path, registry)
    with Graph() as graph:
        y = m.ThreeRows(m.F64.external_tensor("x", (3, 2)))
        assert y.shape == (3, 2)
    wire = json.loads(graph.to_json())
    wire["nodes"][0]["output_shapes"]["y"] = [4, 2]
    with pytest.raises(GraphValidationError, match="ThreeRows.*'y'.*3"):
        lower_board(load_graph_dict(wire), registry)


def test_wrong_fixed_length_fails_in_cpp(tmp_path: Path, registry: RegistrySpec) -> None:
    m = bindings(tmp_path, registry, "(7,)")
    with Graph() as graph:
        y = m.Repeat(m.F64.external_tensor("x", (4,)))
        assert y.shape == (7,)
        graph.add_output("y", y)
    error = _compile_init_expect_failure(tmp_path, compile_board(graph, registry))
    assert _SIZE_ERROR in error


def test_uncalled_instance_checks_its_own_fixed_dimensions(
    tmp_path: Path, registry: RegistrySpec
) -> None:
    m = bindings(tmp_path, registry)
    with Graph() as graph:
        cfg = m.TileConfig(copies=2, scale=2.5, reverse=True)
        out = m.TilePrefix(x=m.F64.external_tensor("x", (6,)), cfg=cfg)
        graph.add_output("tiles", out.tiles)
    spec = lower_board(graph, registry)
    (first,) = spec.instances
    uncalled = replace(spec.instances[first], output_shapes=(("copy", (6,)), ("tiles", (3, 2))))
    board = replace(spec, instances={**spec.instances, first + 1: uncalled})
    error = _compile_init_expect_failure(tmp_path, emit_board(registry, board))
    assert _SIZE_ERROR in error


def test_event_shape_uses_explicit_struct_and_inferred_size(shapes_board: Server) -> None:
    with shapes_board.start() as board:
        board.set(tx=[1, 2, 3, 4, 5, 6])
        board.call(cleanup=False)
        assert board.event("tiles") == ([15, 12.5, 10, 7.5] * 2, True)
        assert board.get("copy") == [1, 2, 3, 4, 5, 6]


@pytest.mark.parametrize("result", [(2, 3), (0,), (-1,), (2.5,), (True,), [2]])
def test_invalid_shape_names_node_port_and_function(
    tmp_path: Path, registry: RegistrySpec, result: object
) -> None:
    m = bindings(tmp_path, registry, repr(result))
    with Graph(), pytest.raises(ValueError, match=r"Repeat.*'y'.*tensor_shapes\.repeated"):
        m.Repeat(m.F64.external_tensor("x", (4,)))


def test_saved_graph_compiles_without_shape_module(shapes_board: Server) -> None:
    with shapes_board.start() as board:
        board.set(sx=[2, 4])
        board.call()
        assert board.get("sy") == [2, 4, 2, 4]


@pytest.mark.parametrize(
    ("node", "shapes", "message"),
    [
        ("Repeat", {}, "missing recorded shape.*'y'"),
        ("ReverseThree", {"out": [3]}, "unexpected recorded shape.*'out'"),
        ("Repeat", {"y": [2, 2]}, "rank 1"),
        ("Repeat", {"y": [1 << 61]}, "PTRDIFF_MAX"),
    ],
)
def test_prep_checks_recorded_shapes(
    tmp_path: Path, registry: RegistrySpec, node: str, shapes: dict[str, list[int]], message: str
) -> None:
    m = bindings(tmp_path, registry)
    with Graph() as graph:
        getattr(m, node)(m.F64.external_tensor("x", (3,)))
    wire = json.loads(graph.to_json())
    wire["nodes"][0]["output_shapes"] = shapes
    with pytest.raises(GraphValidationError, match=message):
        lower_board(load_graph_dict(wire), registry)


def test_mypy_strict_checks_shape_functions_tensor_ranks_and_lists(
    tmp_path: Path, registry: RegistrySpec
) -> None:
    # 1. Typed shape functions and tensor rank/trigger signatures.
    bindings(tmp_path, registry)
    tensor_valid = """\
from typing import assert_type
from nodes import F64, BarBuilder, MatMul, Quote, RollingTensor, RowSums, Sum
from tapeout import Event, Graph, Tensor1D, Tensor2D

with Graph():
    v = F64.external_tensor("v", (2,))
    m = F64.external_tensor("m", (2, 2))
    Sum(v)
    bar = assert_type(BarBuilder(v), Tensor1D[F64, Event])
    Sum(bar)
    quote = Quote(v[0])
    assert_type(quote.mid, F64)
    assert_type(quote.book, Tensor2D[F64, Event])
    RowSums(a=quote.book, b=m)
    RowSums(a=m, b=MatMul(a=m, b=m))
    data = RollingTensor(x=v, window=2)
    RollingTensor(x=data.trigger_like(v), window=2)
"""
    tensor_invalid = [
        "Sum(m)",
        "MatMul(a=m, b=v)",
        "RowSums(a=v, b=m)",
        "RollingTensor(x=data, window=2)",
    ]
    (tmp_path / "tensor_client.py").write_text(
        tensor_valid + "".join(f"    {call}\n" for call in tensor_invalid)
    )

    # 2. Tensor list rank signatures.
    f64 = registry.type_map()["F64"]
    list_registry = RegistrySpec(
        schema_version=2,
        types=(f64,),
        nodes=(
            NodeSpec(
                name="ConcatTensors", cpp_type="tapeout_test::ConcatTensors",
                cpp_header="nodes/lists.hpp", has_state=False,
                methods=(MethodSpec(
                    name="compute", kind="compute", is_static=True,
                    ports=(
                        PortSpec(name="tensors", access="read", kind="aggregate_tensor",
                                 type="F64", dims=(None,)),
                        PortSpec(name="joined", access="write", kind="tensor", type="F64",
                                 dims=(None,), shape_fn="list_shapes.concat"),
                    ),
                ),),
            ),
            NodeSpec(
                name="LastCorners", cpp_type="tapeout_test::LastCorners",
                cpp_header="nodes/lists.hpp", has_state=False,
                methods=(MethodSpec(
                    name="compute", kind="compute", is_static=True,
                    ports=(
                        PortSpec(name="matrices", access="read", kind="aggregate_tensor",
                                 type="F64", dims=(2, None)),
                        PortSpec(name="total", access="write", kind="scalar", type="F64"),
                    ),
                ),),
            ),
        ),
    )
    (tmp_path / "list_nodes.py").write_text(generate_bundle(list_registry))
    (tmp_path / "list_shapes.pyi").write_text("""\
def concat(inputs: dict[str, tuple[tuple[int], ...]], params: dict[str, object]) -> tuple[int]: ...
""")
    list_valid = """\
from collections.abc import Sequence
from list_nodes import F64, ConcatTensors, LastCorners
from tapeout import Tensor1D, Tensor2D

def check(rows: Sequence[Tensor1D[F64]], matrices: Sequence[Tensor2D[F64]]) -> None:
    ConcatTensors(rows)
    LastCorners(matrices)
"""
    list_invalid = [
        "ConcatTensors(matrices)",
        "LastCorners(rows)",
    ]
    (tmp_path / "list_client.py").write_text(
        list_valid + "".join(f"    {call}\n" for call in list_invalid)
    )

    check = subprocess.run(
        [sys.executable, "-m", "mypy", "--strict", str(tmp_path)], text=True, capture_output=True
    )
    errors = [line for line in check.stdout.splitlines() if ": error:" in line]
    expected_total = len(tensor_invalid) + len(list_invalid)
    assert check.returncode == 1 and len(errors) == expected_total, check.stdout + check.stderr

    tensor_errors = [e for e in errors if "tensor_client.py:" in e]
    assert len(tensor_errors) == len(tensor_invalid), check.stdout
    for number, error in enumerate(tensor_errors, start=tensor_valid.count("\n") + 1):
        assert f"tensor_client.py:{number}: error:" in error and "[arg-type]" in error, check.stdout

    list_errors = [e for e in errors if "list_client.py:" in e]
    assert len(list_errors) == len(list_invalid), check.stdout
    for number, error in enumerate(list_errors, start=list_valid.count("\n") + 1):
        assert f"list_client.py:{number}: error:" in error and "[arg-type]" in error, check.stdout
