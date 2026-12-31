"""Reject unsupported scalar definitions and malformed mapped calls before DCE."""

import json
from dataclasses import replace

import pytest

from tapeout.emit import Instance
from tapeout.ir import EventRef, EventTensorSpec, ExternalRef, Graph, NodeCall, TensorSpec
from tapeout.prep import (
    GraphLoadError,
    GraphValidationError,
    load_graph_json,
    load_registry,
    prepare_graph,
)
from tapeout.registry import NodeSpec, PortSpec, map_error
from tests.prep.builders import BASIC_REGISTRY_PATH, method, node_def, port, scalar_params

_X = port("x", "read", "scalar", "F64")
_Y = port("y", "write", "scalar", "F64")


@pytest.mark.parametrize(("node", "reason"), [
    (node_def("Source", method("init", "init", port("p", "read", "param", "f64"), _Y),
              params=scalar_params("f64")), "at least one input"),
    (node_def("Sink", method("compute", "compute", _X)), "at least one output"),
    (node_def("VectorIn", method("compute", "compute", port("x", "read", "tensor", "F64"), _Y)),
     "port 'x'"),
    (node_def("MatrixOut", method("compute", "compute", _X, port("y", "write", "tensor", "F64"))),
     "port 'y'"),
    (node_def("EventIn", method("event", "on_x", port("x", "read", "event_tensor_payload", "F64"),
                                _Y)), "port 'x'"),
    (node_def("List", method("compute", "sum", port("xs", "read", "aggregate_scalar", "F64"), _Y)),
     "port 'xs'"),
    (node_def("Tensors", method("compute", "sum", port("xs", "read", "aggregate_tensor", "F64"),
                                _Y)), "port 'xs'"),
    (node_def("Signal", method("compute", "compute", _X, port("y", "write", "event", "F64"))),
     "event output 'y'"),
    (node_def("Fixed", method("init", "init", PortSpec(
        name="out", access="write", type="F64", kind="scalar", immutable=True,
    ))), "ConstOut 'out'"),
    (node_def("Clean", method("compute", "compute", _X, _Y), method("cleanup", "cleanup")),
     "cleanup"),
], ids=lambda item: item.name if isinstance(item, NodeSpec) else None)
def test_map_error_names_refused_kind(node: NodeSpec, reason: str) -> None:
    error = map_error(node)
    assert error is not None and reason in error


def test_cannot_map_event_output_even_on_dead_node() -> None:
    g = Graph()
    g.declare_tensor_external("x", "F64", (2,))
    x = TensorSpec(ExternalRef("x"), (2,))
    g.add_node(NodeCall("Pulse", map_shape=(2,), tensor_inputs=(("input", x),)))
    with pytest.raises(GraphValidationError, match="node 0: .*Pulse.*event output 'pulse'"):
        prepare_graph(g, load_registry(BASIC_REGISTRY_PATH))


def test_map_requires_tensor_input() -> None:
    g = Graph()
    g.declare_scalar_external("x", "F64")
    x = ExternalRef("x")
    g.add_node(NodeCall("Add", map_shape=(2,), inputs=(("a", x), ("b", x))))
    with pytest.raises(GraphValidationError, match="node 0: .*Add.*at least one tensor input"):
        prepare_graph(g, load_registry(BASIC_REGISTRY_PATH))


@pytest.mark.parametrize(("shape", "error"), [
    ((), ValueError), ((0,), ValueError), ((-1, 2), ValueError),
    ((1, 2, 3), ValueError), ((True,), TypeError),
])
def test_invalid_map_shape(shape: tuple[int, ...], error: type[Exception]) -> None:
    with pytest.raises(error, match="Interleaved map_shape"):
        NodeCall("Interleaved", map_shape=shape)

    g = Graph()
    g.add_node(NodeCall("Interleaved", map_shape=(1,)))
    wire = json.loads(g.to_json())
    wire["nodes"][0]["map_shape"] = shape
    with pytest.raises(GraphLoadError, match="map_shape"):
        load_graph_json(json.dumps(wire))


def test_map_shape_must_be_a_tuple() -> None:
    with pytest.raises(TypeError, match="Add map_shape must be a tuple"):
        NodeCall("Add", map_shape=[2, 3])  # type: ignore[arg-type]


def test_mapped_ports_need_a_map_shape() -> None:
    with pytest.raises(ValueError, match="'Add' has mapped_ports but no map_shape"):
        Instance("Add", {}, mapped_ports=frozenset({"a"}))


def test_different_map_shape_is_not_deduplicated_or_broadcast() -> None:
    g = Graph()
    g.declare_tensor_external("x", "F64", (2, 3))
    x = TensorSpec(ExternalRef("x"), (2, 3))
    call = NodeCall("Interleaved", map_shape=x.shape, tensor_inputs=(("input", x),))
    g.add_node(call)
    g.add_node(replace(call, map_shape=(3, 2)))
    with pytest.raises(GraphValidationError, match="node 1: .*Interleaved.*'input'.*shape"):
        prepare_graph(g, load_registry(BASIC_REGISTRY_PATH))


def test_tensor_event_must_match_map_shape() -> None:
    g = Graph()
    g.declare_tensor_external("x", "F64", (4,))
    x = ExternalRef("x")
    event = EventTensorSpec(EventRef(x, x), (4,))
    g.add_node(NodeCall("EventLogger", map_shape=(2, 2), tensor_events=(("log", event),)))
    with pytest.raises(GraphValidationError, match="node 0: .*EventLogger.*'log'.*shape"):
        prepare_graph(g, load_registry(BASIC_REGISTRY_PATH))
