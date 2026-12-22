"""Python output shapes from registration through compiled C++ calls."""

import json
import subprocess
import sys
from dataclasses import replace
from enum import IntEnum
from pathlib import Path
from typing import Any, NamedTuple

import pytest

from tapeout import Graph, NodeCall
from tapeout.codegen import generate_bundle
from tapeout.codegen.generate import main as codegen_cli
from tapeout.codegen.runtime import checked_shape
from tapeout.compile import compile_board, lower_board
from tapeout.emit import Instance, emit_board
from tapeout.prep import GraphValidationError, load_graph_dict, load_graph_json
from tapeout.registry import PortSpec, RegistrySpec, StructuralScalar, load_registry_schema
from tests.compile.test_compile_board import check_transcript
from tests.emit import _compile_init_expect_failure, dump_registry
from tests.emit.server import build_server
from tests.test_codegen import _import_module_from_path


@pytest.fixture(scope="module")
def registry_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return dump_registry(tmp_path_factory.mktemp("shapes"), """\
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

int main() { return tapeout::dump_registry(std::cout, std::cerr); }
""")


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


def bindings(tmp_path: Path, registry: RegistrySpec, repeat: str = '(2 * params["N"],)') -> Any:
    functions = write_shapes(tmp_path, repeat)
    nodes = tmp_path / "nodes.py"
    nodes.write_text(generate_bundle(registry))
    with pytest.MonkeyPatch.context() as patch:
        module = _import_module_from_path(functions.stem, functions)
        patch.setitem(sys.modules, functions.stem, module)
        return _import_module_from_path(nodes.stem, nodes)


def test_shape_functions_report_only_non_template_sizes(registry_path: Path) -> None:
    nodes = json.loads(registry_path.read_text())["nodes"]
    dims = {
        (node["name"], port["name"]): port["dims"]
        for node in nodes for port in node["methods"][0]["ports"] if "shape_fn" in port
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
def test_output_shape_keys_must_be_nonempty_strings(node: Any, key: Any) -> None:
    with pytest.raises(ValueError, match="non-empty string"):
        replace(node, output_shapes=((key, (4,)),))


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
        PortSpec(name="y", access="write", kind="tensor", type="F64", dims=("N", None),
                 shape_fn="shapes.like_x")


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
        call = graph.nodes[y.ref.node_id]
        assert isinstance(call, NodeCall)
        other = replace(call, output_shapes=(("y", (7,)),))
        assert graph.add_node(other) != y.ref.node_id


def test_softmax_lengths_and_index(tmp_path: Path, registry: RegistrySpec) -> None:
    m = bindings(tmp_path, registry)
    with Graph() as graph:
        for n in (5, 7):
            y = m.Softmax(m.F64.external_tensor(f"x{n}", (n,)))
            assert y.shape == (n,)
            graph.add_output(f"y{n}", y)
            graph.add_output(f"fourth{n}", y[3])

    run = build_server(tmp_path, compile_board(graph, registry))
    for n in (5, 7):
        check_transcript(
            run,
            ({"cmd": "set_external", "name": f"x{n}", "value": [0] * n}, {}),
            ({"cmd": "call"}, {}),
            ({"cmd": "get_output", "name": f"y{n}"}, {"data": [1 / n] * n}),
            ({"cmd": "get_output", "name": f"fourth{n}"}, {"data": 1 / n}),
        )


def test_repeat_infers_downstream_template(tmp_path: Path, registry: RegistrySpec) -> None:
    m = bindings(tmp_path, registry)
    with Graph() as graph:
        y = m.Repeat(m.F64.external_tensor("x", (4,)))
        assert y.shape == (8,)
        dot = m.DotTensor(a=y, b=y)
        graph.add_output("dot", dot)
    spec = lower_board(graph, registry)
    assert spec.instances[dot.ref.node_id].nttp_args["n"] == StructuralScalar("u64", 8)
    run = build_server(tmp_path, emit_board(registry, spec))
    check_transcript(
        run,
        ({"cmd": "set_external", "name": "x", "value": [1, 2, 3, 4]}, {}),
        ({"cmd": "call"}, {}), ({"cmd": "get_output", "name": "dot"}, {"data": 60}),
    )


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
    uncalled = replace(
        spec.instances[first], output_shapes=(("copy", (6,)), ("tiles", (3, 2)))
    )
    board = replace(spec, instances={**spec.instances, first + 1: uncalled})
    error = _compile_init_expect_failure(tmp_path, emit_board(registry, board))
    assert _SIZE_ERROR in error


def test_event_shape_uses_explicit_struct_and_inferred_size(
    tmp_path: Path, registry: RegistrySpec
) -> None:
    m = bindings(tmp_path, registry)
    with Graph() as graph:
        cfg = m.TileConfig(copies=2, scale=2.5, reverse=True)
        out = m.TilePrefix(x=m.F64.external_tensor("x", (6,)), cfg=cfg)
        assert out.tiles.shape == (4, 2) and out.copy.shape == (6,)
        graph.add_output("tiles", out.tiles)
        graph.add_output("copy", out.copy)
    run = build_server(tmp_path, compile_board(graph, registry))
    check_transcript(
        run,
        ({"cmd": "set_external", "name": "x", "value": [1, 2, 3, 4, 5, 6]}, {}),
        ({"cmd": "call_main_only"}, {}),
        ({"cmd": "get_event", "name": "tiles"}, {"data": [15, 12.5, 10, 7.5] * 2, "fired": True}),
        ({"cmd": "get_output", "name": "copy"}, {"data": [1, 2, 3, 4, 5, 6]}),
    )


@pytest.mark.parametrize("result", [(2, 3), (0,), (-1,), (2.5,), (True,), [2]])
def test_invalid_shape_names_node_port_and_function(
    tmp_path: Path, registry: RegistrySpec, result: object
) -> None:
    m = bindings(tmp_path, registry, repr(result))
    with Graph(), pytest.raises(ValueError, match=r"Repeat.*'y'.*tensor_shapes\.repeated"):
        m.Repeat(m.F64.external_tensor("x", (4,)))


def test_saved_graph_compiles_without_shape_module(tmp_path: Path, registry: RegistrySpec) -> None:
    m = bindings(tmp_path, registry)
    with Graph() as graph:
        y = m.Repeat(m.F64.external_tensor("x", (2,)))
        graph.add_output("y", y)
    (tmp_path / "tensor_shapes.py").unlink()
    saved = load_graph_json(graph.to_json())
    call = saved.nodes[y.ref.node_id]
    assert isinstance(call, NodeCall) and call.output_shapes == (("y", (4,)),)
    run = build_server(tmp_path, compile_board(saved, registry))
    check_transcript(
        run,
        ({"cmd": "set_external", "name": "x", "value": [2, 4]}, {}),
        ({"cmd": "call"}, {}), ({"cmd": "get_output", "name": "y"}, {"data": [2, 4, 2, 4]}),
    )


@pytest.mark.parametrize(("node", "shapes", "message"), [
    ("Repeat", {}, "missing recorded shape.*'y'"),
    ("ReverseThree", {"out": [3]}, "unexpected recorded shape.*'out'"),
    ("Repeat", {"y": [2, 2]}, "rank 1"),
    ("Repeat", {"y": [1 << 61]}, "PTRDIFF_MAX"),
])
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


def test_mypy_accepts_typed_shape_functions(tmp_path: Path, registry: RegistrySpec) -> None:
    bindings(tmp_path, registry)
    subprocess.run([sys.executable, "-m", "mypy", "--strict", str(tmp_path)], check=True)
