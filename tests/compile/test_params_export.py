"""Tests for export_params / export_params_json."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from pydantic import (
    BaseModel,
    SerializationInfo,
    SerializerFunctionWrapHandler,
    field_serializer,
    model_serializer,
)

from tapeout.compile import export_params, export_params_json
from tapeout.ir import DecodedParamStruct, Graph, NodeCall, encode_wire_value
from tapeout.ir.refs import OutputRef
from tapeout.prep import (
    load_graph_json,
    load_registry,
    prepare_graph,
    snapshot_from_graph,
)
from tests.emit import REGISTRY_PATH
from tests.prep.builders import import_generated_basic_module


def test_live_decoded_constant_params_survive_graph_json_round_trip() -> None:
    g = Graph()
    node_id = g.add_node(
        NodeCall(definition="Constant", params=DecodedParamStruct((("value", 5.0),)))
    )
    g.add_output_ref("out", OutputRef(node_id, "output"), type_name="F64")

    graph_json = g.to_json()
    assert json.loads(graph_json)["nodes"][node_id]["params"] == {"value": 5.0}
    live_json = export_params_json(g)
    assert json.loads(live_json) == [{"node_id": node_id, "value": {"value": 5.0}}]
    assert export_params_json(load_graph_json(graph_json)) == live_json


@dataclass(frozen=True)
class _DataclassParams:
    bounds: DecodedParamStruct


class _ModelParams(BaseModel, frozen=True):
    bounds: DecodedParamStruct


class _OpaqueParams(BaseModel, frozen=True):
    bounds: object


@pytest.mark.parametrize("params_type", [_DataclassParams, _ModelParams, _OpaqueParams])
def test_nested_decoded_params_survive_graph_json_round_trip(
    params_type: type[_DataclassParams | _ModelParams | _OpaqueParams],
) -> None:
    limit = DecodedParamStruct((("max", float("inf")), ("min", None)))
    params = params_type(bounds=DecodedParamStruct((("limits", (limit,)),)))
    expected = {"bounds": {"limits": [{"max": "Infinity", "min": None}]}}
    assert encode_wire_value(params) == expected

    g = Graph()
    node_id = g.add_node(NodeCall(definition="Nested", params=params))
    graph_json = g.to_json()
    assert json.loads(graph_json)["nodes"][node_id]["params"] == expected
    live_json = export_params_json(g)
    assert json.loads(live_json) == [{"node_id": node_id, "value": expected}]
    assert export_params_json(load_graph_json(graph_json)) == live_json


def test_wire_encoding_respects_pydantic_serializers_and_normal_dumps() -> None:
    class Params(_ModelParams, frozen=True):
        scale: int

        @field_serializer("scale")
        def serialize_scale(self, value: int, info: SerializationInfo) -> str:
            return f"{value}x" if info.context is None else "custom"

        @model_serializer(mode="wrap")
        def serialize_params(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
            return {"settings": handler(self)}

    params = Params(bounds=DecodedParamStruct((("min", 1),)), scale=2)
    assert encode_wire_value(params) == {"settings": {"bounds": {"min": 1}, "scale": "2x"}}
    assert params.model_dump() == {
        "settings": {"bounds": {"fields": (("min", 1),)}, "scale": "2x"}
    }


def test_export_params_json_matches_live_wire_and_post_dce_snapshots(tmp_path: Path) -> None:
    m = import_generated_basic_module(tmp_path, "_tapeout_compile_params_basic")
    reg = load_registry(REGISTRY_PATH)

    with Graph() as g:
        px = m.F64.external("px")
        tick = m.Unit.external("tick")
        dead_const = m.Constant(m.ConstantInit(value=99.0))
        live_const = m.Constant(m.ConstantInit(value=float("-inf")))
        cnt = m.Counter(trigger=tick, new_value=px, initial=float("nan"))
        out = m.Add(a=live_const, b=cnt)
        g.add_output("out", out)

    dead_id = dead_const.ref.node_id
    live_const_id = live_const.ref.node_id
    cnt_id = cnt.ref.node_id

    live_json = export_params_json(g)
    snap_json = export_params_json(snapshot_from_graph(g))
    wire_snap = load_graph_json(g.to_json())
    wire_json = export_params_json(wire_snap)
    assert live_json == snap_json == wire_json

    assert json.loads(live_json) == [
        {"node_id": dead_id, "value": {"value": 99.0}},
        {"node_id": live_const_id, "value": {"value": "-Infinity"}},
        {"node_id": cnt_id, "value": "NaN"},
    ]

    # Post-DCE snapshot keeps identical original node IDs and excludes dead_id.
    prepared = prepare_graph(g, reg)
    post_snap = prepared.validated.snapshot
    assert post_snap.dead_params == frozenset({dead_id})
    post_json = export_params_json(post_snap)
    assert json.loads(post_json) == [
        {"node_id": live_const_id, "value": {"value": "-Infinity"}},
        {"node_id": cnt_id, "value": "NaN"},
    ]
    assert export_params(g, exclude_node_ids={dead_id}) == export_params(post_snap)
