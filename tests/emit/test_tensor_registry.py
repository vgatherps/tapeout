"""Tensor factories generated from a registered C++ node library."""

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from tapeout import EventRef, ExternalRef, Graph, NodeCall
from tapeout.codegen import generate_bundle
from tapeout.ir import EventTensorSpec
from tests.emit import dump_registry
from tests.test_codegen import _import_module_from_path


@pytest.fixture(scope="module")
def tensor_registry(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return dump_registry(
        tmp_path_factory.mktemp("tensor_registry"),
        """\
#include "nodes/tensors.hpp"
#include <tapeout/registry.hpp>
#include <iostream>

tapeout::RegisterFamily<tapeout_test::DotTensor> dot{};
tapeout::RegisterFamily<tapeout_test::BarBuilder> bars{};
tapeout::Register<tapeout_test::Quote> quote{};
tapeout::RegisterFamily<tapeout_test::TensorWindowSum> window{};
tapeout::Register<tapeout_test::Sum> sum{};
tapeout::Register<tapeout_test::ReverseThree> reverse{};
tapeout::RegisterFamily<tapeout_test::MatMul> matmul{};
tapeout::RegisterFamily<tapeout_test::RowSums> rows{};
tapeout::RegisterFamily<tapeout_test::Unpack> unpack{};

int main() { return tapeout::dump_registry(std::cout, std::cerr); }
""",
    )


@pytest.fixture(scope="module")
def tensors(tensor_registry: Path) -> Any:
    path = tensor_registry.with_name("tensor_nodes.py")
    path.write_text(generate_bundle(tensor_registry))
    return _import_module_from_path(path.stem, path)


def test_mixed_matrix_dimensions(tensor_registry: Path) -> None:
    nodes = json.loads(tensor_registry.read_text())["nodes"]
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
    tensor_registry: Path, name: str, dims: dict[str, list[int | str | None]]
) -> None:
    nodes = json.loads(tensor_registry.read_text())["nodes"]
    ports = next(node for node in nodes if node["name"] == name)["methods"][0]["ports"]
    assert {p["name"]: (p["ndim"], p["dims"]) for p in ports if p["kind"] == "tensor"} == {
        key: (len(shape), shape) for key, shape in dims.items()
    }


def test_literal_vector_size(tensors: Any) -> None:
    with Graph():
        assert tensors.ReverseThree(tensors.F64.external_tensor("x", (3,))).shape == (3,)
        with pytest.raises(ValueError, match=r"expects dim\[0\] == 3"):
            tensors.ReverseThree(tensors.F64.external_tensor("y", (4,)))


def test_infer_element_argument_and_tensor_length(tensors: Any) -> None:
    with Graph():
        x = tensors.Vec.external_tensor("x", (7,), d=3)
        assert tensors.Unpack(x).shape == (3, 7)


def test_dot_rejects_conflicting_lengths(tensors: Any) -> None:
    with Graph():
        a = tensors.F64.external_tensor("a", (32,))
        b = tensors.F64.external_tensor("b", (16,))
        with pytest.raises(ValueError, match="conflicting bindings"):
            tensors.DotTensor(a=a, b=b)


def test_dynamic_columns_are_independent(tensors: Any) -> None:
    with Graph():
        a = tensors.F64.external_tensor("a", (3, 5))
        b = tensors.F64.external_tensor("b", (3, 7))
        assert tensors.RowSums(a=a, b=b).shape == (3,)
        assert tensors.RowSums(a=a, b=b.trigger_like(a)).ref == tensors.RowSums(a=a, b=b).ref


def test_window_preserves_external_trigger_and_data(tensors: Any) -> None:
    with Graph() as g:
        x = tensors.F32.external_tensor("x", (32,))
        y = tensors.TensorWindowSum(x=x, window=100)
        assert y.shape == (32,)
        call = g.nodes[y.ref.node_id]
        assert isinstance(call, NodeCall)
        assert call.tensor_events == (("x", EventTensorSpec(x.ref, (32,))),)


def test_window_samples_plain_data_on_another_trigger(tensors: Any) -> None:
    with Graph() as g:
        x = tensors.F32.external_tensor("x", (32,))
        tick = tensors.F64.external("tick")
        data = tensors.TensorWindowSum(x=x, window=2)
        y = tensors.TensorWindowSum(x=data.trigger_like(tick), window=5)
        call = g.nodes[y.ref.node_id]
        assert isinstance(call, NodeCall)
        sampled = EventRef(trigger=ExternalRef("tick"), data=data.ref)
        assert call.tensor_events == (("x", EventTensorSpec(sampled, (32,))),)


def test_window_rejects_plain_data(tensors: Any) -> None:
    with Graph():
        x = tensors.F32.external_tensor("x", (32,))
        data = tensors.TensorWindowSum(x=x, window=2)
        with pytest.raises(TypeError, match="event port 'x' requires an event"):
            tensors.TensorWindowSum(x=data, window=5)


def test_mypy_checks_tensor_input_rank_and_trigger(tensor_registry: Path, tmp_path: Path) -> None:
    (tmp_path / "nodes.py").write_text(generate_bundle(tensor_registry))
    valid = """\
from typing import assert_type
from nodes import F32, F64, BarBuilder, MatMul, Quote, RowSums, Sum, TensorWindowSum
from tapeout import Event, Graph, Tensor1D, Tensor2D

with Graph():
    v = F64.external_tensor("v", (2,))
    m = F64.external_tensor("m", (2, 2))
    x = F32.external_tensor("x", (2,))
    Sum(v)
    bar = assert_type(BarBuilder(v), Tensor1D[F64, Event])
    Sum(bar)
    quote = Quote(v[0])
    assert_type(quote.mid, F64)
    assert_type(quote.book, Tensor2D[F64, Event])
    RowSums(a=quote.book, b=m)
    RowSums(a=m, b=MatMul(a=m, b=m))
    data = TensorWindowSum(x=x, window=2)
    TensorWindowSum(x=data.trigger_like(v), window=2)
"""
    invalid = [
        "Sum(m)",
        "MatMul(a=m, b=v)",
        "RowSums(a=v, b=m)",
        "TensorWindowSum(x=data, window=2)",
    ]
    client = tmp_path / "client.py"
    client.write_text(valid + "".join(f"    {call}\n" for call in invalid))
    check = subprocess.run(
        [sys.executable, "-m", "mypy", "--strict", str(tmp_path)], text=True, capture_output=True
    )
    errors = [line for line in check.stdout.splitlines() if ": error:" in line]
    assert check.returncode == 1 and len(errors) == len(invalid), check.stdout + check.stderr
    for number, error in enumerate(errors, start=valid.count("\n") + 1):
        assert f"client.py:{number}: error:" in error and "[arg-type]" in error, check.stdout
