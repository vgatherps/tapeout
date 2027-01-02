"""Runtime assignments keep their names or original graph IDs through pruning."""

from __future__ import annotations

import json
from collections.abc import Hashable
from dataclasses import dataclass
from types import ModuleType

import pytest

from tapeout.compile import export_params_json
from tapeout.ir import Graph, NodeCall
from tapeout.prep import (
    GraphValidationError,
    NodeRegistry,
    load_graph_dict,
    load_graph_json,
    prepare_graph,
    snapshot_from_graph,
)


@pytest.mark.parametrize("value", [False, 0, 0.0, ""])
def test_repeated_call_object_owns_two_falsey_assignments(value: Hashable) -> None:
    graph = Graph()
    call = NodeCall("Source", params=value)
    first = graph.add_node(call)
    second = graph.add_node(call)
    assert first != second
    assert json.loads(export_params_json(graph)) == [
        {"node_id": first, "value": value},
        {"node_id": second, "value": value},
    ]


@dataclass(frozen=True)
class _Config:
    value: float
    children: tuple[_Config, ...] = ()


def test_nested_descriptors_keep_wire_objects_and_nonfinite_strings() -> None:
    graph = Graph()
    graph.add_node(NodeCall("Plain"))
    assert export_params_json(graph) == "[]"
    config = _Config(float("nan"), (_Config(float("inf")), _Config(float("-inf"))))
    graph.add_node(NodeCall("Source", params=config))
    payload = export_params_json(graph)
    assert payload == export_params_json(snapshot_from_graph(graph))
    assert payload == export_params_json(load_graph_json(graph.to_json()))
    assert json.loads(payload) == [{
        "node_id": 1,
        "value": {
            "value": "NaN",
            "children": [
                {"value": "Infinity", "children": []},
                {"value": "-Infinity", "children": []},
            ],
        },
    }]


def test_parameter_aliases_survive_pruning_with_original_ids(
    basic_mod: ModuleType, basic_registry: NodeRegistry
) -> None:
    m = basic_mod
    with Graph() as graph:
        cfg = m.ConstantInit(value=3)
        removed = m.Constant(cfg).unique_name("removed")
        m.Add(a=removed, b=removed).unique_name("unused_sum")
        kept = m.Constant(cfg).unique_name("kept").unique_name("also_kept")
        total = m.Add(a=kept, b=kept).unique_name("total")
        assert total.ref == m.Add(a=kept, b=kept).ref
        graph.add_output("sum", total)

    wire = load_graph_json(graph.to_json())
    assert export_params_json(graph) == export_params_json(wire)
    assert json.loads(export_params_json(graph)) == [
        {"unique_name": "removed", "value": {"value": 3.0}},
        {"unique_name": "also_kept", "value": {"value": 3.0}},
    ]
    for original in (graph, wire):
        live = prepare_graph(original, basic_registry).validated.snapshot
        assert set(live.nodes) == {2, 3}
        assert live.dead_params == {0}
        assert live.unique_names[0] == ("removed",)
        assert set(live.unique_names[2]) == {"also_kept", "kept"}
        assert json.loads(export_params_json(live)) == [
            {"unique_name": "also_kept", "value": {"value": 3.0}}
        ]

    conflicting = graph.to_dict()
    conflicting["nodes"][2]["unique_names"] = ["removed"]
    with pytest.raises(GraphValidationError, match="duplicate unique_name 'removed'"):
        prepare_graph(load_graph_dict(conflicting), basic_registry)
