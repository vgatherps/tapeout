"""Generate graphs in Python, build them with CMake and exercise the C++ server over stdio."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from tapeout.codegen import generate_bundle
from tapeout.compile import compile_board, export_params_json, lower_board
from tapeout.emit import BufferRef, Copy, Ref, emit_board
from tapeout.ir.graph import Graph
from tapeout.ir.nodes import (
    DimRange,
    ExternalDecl,
    FieldAccess,
    NodeCall,
    OutputDecl,
    TensorGather,
    TensorIndex,
    TensorReshape,
    TensorSlice,
    TensorSpec,
    TensorTranspose,
)
from tapeout.ir.refs import EventRef, ExternalRef, OutputRef
from tapeout.prep import DecodedParamStruct, GraphSnapshot, load_graph_json
from tapeout.registry import RegistrySpec, StructuralScalar, load_registry_schema
from tapeout.types import Tensor
from tests.emit import REGISTRY_PATH, dump_registry
from tests.emit.server import BoardError, build_server, run_board
from tests.prep.builders import import_generated_basic_module, make_registry, method, node_def, port
from tests.test_codegen import _import_module_from_path


def _registry_with_constant_f64() -> RegistrySpec:
    base_registry = load_registry_schema(REGISTRY_PATH)
    const_node = load_registry_schema(
        {
            "schema_version": 2,
            "types": [{"name": "F64", "cpp_type": "double", "kind": "builtin"}],
            "nodes": [
                {
                    "name": "ConstantF64",
                    "cpp_type": "tapeout::ConstantF64",
                    "cpp_header": "tapeout/constant.hpp",
                    "has_state": False,
                    "nttp_params": [
                        {"name": "value", "cpp_type": "double", "type": "f64"},
                    ],
                    "methods": [
                        {
                            "kind": "init",
                            "name": "init",
                            "is_static": True,
                            "ports": [
                                {
                                    "name": "output",
                                    "access": "write",
                                    "kind": "scalar",
                                    "type": "F64",
                                    "immutable": True,
                                },
                            ],
                        }
                    ],
                }
            ],
        }
    ).nodes[0]
    return base_registry.model_copy(update={"nodes": (*base_registry.nodes, const_node)})


def test_mapped_factories_on_the_server(tmp_path: Path) -> None:
    m = import_generated_basic_module(tmp_path, "_tapeout_mapped_basic")
    with Graph() as g:
        x = m.F64.external_tensor("x", (2,))
        offset = m.F64.external("offset")
        tick = m.Unit.external("tick")
        counts = m.Counter.map(trigger=tick, new_value=x, initial=0)
        total = m.Add.map(a=x, b=counts)
        pair = m.Interleaved.map(m.Add.map(a=total, b=offset))
        g.add_output("negated", pair.negated)
        g.add_output("doubled", pair.doubled)
        matrix = m.F64.external_tensor("matrix", (2, 2))
        shifted = m.Add.map(a=offset, b=matrix)
        assert shifted.shape == (2, 2)
        g.add_output("shifted", shifted)

    with run_board(tmp_path, g, load_registry_schema(REGISTRY_PATH)) as board:
        board.set(x=[2, 5], offset=3, matrix=[1, 2, 4, 8])
        board.call()
        assert board.get("shifted") == [4, 5, 7, 11]
        assert board.get("negated") == [-7, -13]
        board.set(tick=None)
        board.call()
        assert board.get("doubled") == [16, 28]


def test_end_to_end_generated_dsl_to_compiled_board_live_and_wire(tmp_path: Path) -> None:
    """Named groups, event flags and retained payloads with both forms of runtime parameters."""
    m = import_generated_basic_module(tmp_path, "_tapeout_e2e_basic")
    registry = load_registry_schema(REGISTRY_PATH)

    with Graph() as g:
        px = m.F64.external("px")
        tick = m.Unit.external("tick")
        reset = m.F64.external("reset")

        # Eliminated nodes: non-param Add and param-owning Constant with unique_name!
        _dead_add = m.Add(a=px, b=px).unique_name("dead_add")
        _dead_const = m.Constant(m.ConstantInit(value=999.0)).unique_name("dead_limit")

        limit = m.Constant(m.ConstantInit(value=10.0)).unique_name("limit")
        cnt = m.Counter(trigger=tick, new_value=reset, initial=8.0).unique_name("counter")
        total = m.Add(a=cnt, b=px).unique_name("total")
        alert = m.ThresholdAlert(threshold=limit, value=total)
        logged = m.EventLogger(alert.alert)

        g.add_output("count", cnt)
        g.add_output("total", total)
        g.add_output("logged", logged)
        g.add_output("alert_val", alert.alert)
        g.add_trigger_group("ticks_only", [tick])
        g.add_trigger_group("px_only", [px])

    wire_snap = load_graph_json(g.to_json())
    live_spec = lower_board(g, registry)
    wire_spec = lower_board(wire_snap, registry)
    assert live_spec == wire_spec
    assert live_spec.unique_names == {
        "dead_limit": _dead_const.ref.node_id,
        "limit": limit.ref.node_id,
        "counter": cnt.ref.node_id,
    }
    assert live_spec.dead_params == frozenset({_dead_const.ref.node_id})

    bundle = compile_board(g, registry, name="signal_board", chunks_per_tu=2)
    params_json = export_params_json(g)

    # Also test overriding via unique_name (including eliminated "dead_limit")!
    named_params = json.dumps(
        [
            {"unique_name": "limit", "value": {"value": 10.0}},
            {"unique_name": "counter", "value": 8.0},
            {"unique_name": "dead_limit", "value": {"value": 12345.0}},
        ]
    )

    server = build_server(tmp_path, bundle)
    for params in (params_json, named_params):
        with server.start(params) as board:
            assert board.get("count") == 8
            assert board.get("total") is None
            assert board.event("alert_val") == (None, False)
            board.set(tick=None)
            board.call("ticks_only")
            assert board.get("count") == 9
            assert board.event("alert_val") == (None, False)
            board.set(px=2.0)
            board.call("px_only", cleanup=False)
            assert board.get("total") == 11
            with pytest.raises(BoardError):
                board.event("total")
            with pytest.raises(BoardError):
                board.get("alert_val")
            assert board.event("alert_val") == (11, True)
            assert board.get("logged") == 11
            # A rejected write must not clean up the previous call.
            with pytest.raises(BoardError):
                board.set(px="bad")
            assert board.event("alert_val") == (11, True)
            board.cleanup()
            assert board.event("alert_val") == (11, False)
            board.set(reset=1.0)
            board.call(cleanup=False)
            assert board.get("count") == 1
            assert board.get("total") == 3
            assert board.event("alert_val") == (11, False)
            assert board.get("logged") == 11


@pytest.mark.parametrize(
    "indices, field, counts",
    [
        ((0, 1), False, [2]),
        ((1, 0), False, [1, 1]),
        ((1, 1), False, [1, 1]),
        ((0, 1), True, [1, 1]),
    ],
)
def test_only_consecutive_whole_elements_share_a_copy(
    tmp_path: Path, indices: tuple[int, int], field: bool, counts: list[int]
) -> None:
    m = import_generated_basic_module(tmp_path)
    with Graph() as g:
        x = (m.Level if field else m.F64).external_tensor("x", (2,))
        g.add_output("values", Tensor.from_1d([x[i].price if field else x[i] for i in indices]))

    calls = lower_board(g, load_registry_schema(REGISTRY_PATH)).calls
    assert [call.count for call in calls.values() if isinstance(call, Copy)] == counts


def test_vstack_copies_rows_of_wide_matrices(tmp_path: Path) -> None:
    m = import_generated_basic_module(tmp_path)
    with Graph() as g:
        a = m.F64.external_tensor("a", (2, 7))
        b = m.F64.external_tensor("b", (2, 7))
        g.add_output("stack", Tensor.vstack([a, b]))
        g.add_output("repeat", Tensor.vstack([a[0, :], a[0, :]]))

    spec = lower_board(g, load_registry_schema(REGISTRY_PATH))
    copies = [op for op in spec.calls.values() if isinstance(op, Copy)]
    assert len(copies) == 6
    for name, sources in (("stack", "aabb"), ("repeat", "aa")):
        for row, source in enumerate(sources):
            assert Copy(
                Ref(ExternalRef(source), row % 2 if name == "stack" else 0),
                Ref(spec.outputs[name].base, row),
                count=7, source_stride=2, target_stride=len(sources),
            ) in copies


def test_hstack_slice_only_fires_for_its_input(tmp_path: Path) -> None:
    m = import_generated_basic_module(tmp_path)
    with Graph() as g:
        x = m.F64.external_tensor("x", (3,))
        y = m.F64.external_tensor("y", (2,))
        stacked: Tensor[Any, tuple[int]] = Tensor(m.F64, g, spec=Tensor.hstack([x, y]).spec)
        tail = stacked[1:3]
        doubled = m.Add.map(a=tail, b=tail)
        zero = m.Constant(m.ConstantInit(value=0.0))
        g.add_output("stacked", stacked)
        g.add_output("alert", m.ThresholdAlert(value=doubled[1], threshold=zero).alert)
        g.add_trigger_group("left", [x])
        g.add_trigger_group("right", [y])

    with run_board(tmp_path, g, load_registry_schema(REGISTRY_PATH)) as board:
        board.set(x=[1, 3, 5], y=[7, 9])
        board.call(cleanup=False)
        assert board.get("stacked") == [1, 3, 5, 7, 9]
        assert board.event("alert") == (10, True)
        board.set(y=[6, 8])
        board.call("right", cleanup=False)
        assert board.get("stacked") == [1, 3, 5, 6, 8]
        assert board.event("alert") == (10, False)
        board.set(x=[2, 4, 6])
        board.call("left", cleanup=False)
        assert board.event("alert") == (12, True)


def test_dense_stack_round_trips_and_fires_per_input(tmp_path: Path) -> None:
    m = import_generated_basic_module(tmp_path)
    registry = load_registry_schema(REGISTRY_PATH)
    with Graph() as g:
        prefix = m.F64.external_tensor("prefix", (1,))
        a = m.F64.external_tensor("a", (2,))
        b = m.F64.external_tensor("b", (3,))
        rows = Tensor.vstack([Tensor.hstack([prefix, a]), b])
        tail = rows[:, 1:]
        doubled = m.Add.map(a=tail, b=tail)
        zero = m.Constant(m.ConstantInit(value=0.0))
        g.add_output("rows", rows)
        g.add_output("doubled", doubled)
        g.add_output("alert", m.ThresholdAlert(value=doubled[0, 0], threshold=zero).alert)
        g.add_trigger_group("skipped", [prefix])
        g.add_trigger_group("included", [a])

    bundle = compile_board(g, registry)
    assert bundle == compile_board(load_graph_json(g.to_json()), registry)
    with build_server(tmp_path, bundle).start(export_params_json(g)) as board:
        board.set(prefix=[1], a=[2, 3], b=[4, 5, 6])
        board.call(cleanup=False)
        assert board.get("doubled") == [4, 10, 6, 12]
        assert board.event("alert") == (4, True)
        board.set(prefix=[7])
        board.call("skipped", cleanup=False)
        assert board.get("rows") == [7, 4, 2, 5, 3, 6]
        assert board.event("alert") == (4, False)
        board.set(a=[8, 9])
        board.call("included", cleanup=False)
        assert board.get("doubled") == [16, 10, 18, 12]
        assert board.event("alert") == (16, True)


def test_vstack_rows_and_transposed_gather_copy_with_steps(tmp_path: Path) -> None:
    m = import_generated_basic_module(tmp_path)
    with Graph() as g:
        rows = [m.F64.external_tensor(f"r{i}", (4,)) for i in range(3)]
        x = m.F64.external_tensor("x", (2, 3))
        g.add_output("rows", Tensor.vstack(rows))
        g.add_output("transpose", Tensor.from_2d([[x[c, r] for c in range(2)] for r in range(3)]))
        # Copies run in groups of 16, then one at a time.
        wide = m.F64.external_tensor("wide", (2, 35))
        g.add_output("row", Tensor.from_1d([wide[1, c] for c in range(35)]))
        g.add_output("reverse", Tensor.from_1d([rows[1][i] for i in reversed(range(4))]))
        g.add_trigger_group("middle", [rows[1]])

    with run_board(tmp_path, g, load_registry_schema(REGISTRY_PATH)) as board:
        board.set(r0=[1, 2, 3, 4], r1=[5, 6, 7, 8], r2=[9, 10, 11, 12], x=[1, 2, 3, 4, 5, 6])
        board.call()
        assert board.get("rows") == [1, 5, 9, 2, 6, 10, 3, 7, 11, 4, 8, 12]
        assert board.get("transpose") == [1, 3, 5, 2, 4, 6]
        board.set(wide=list(range(70)))
        board.call()
        assert board.get("row") == list(range(1, 70, 2))
        assert board.get("reverse") == [8, 7, 6, 5]
        board.set(r0=[0, 0, 0, 0], r1=[13, 14, 15, 16], x=[6, 5, 4, 3, 2, 1])
        board.call("middle")
        assert board.get("rows") == [1, 13, 9, 2, 14, 10, 3, 15, 11, 4, 16, 12]
        assert board.get("reverse") == [16, 15, 14, 13]
        board.call()
        assert board.get("transpose") == [6, 4, 2, 5, 3, 1]


def test_vstack_rows_lower_to_one_copy_each(tmp_path: Path) -> None:
    m = import_generated_basic_module(tmp_path)
    with Graph() as g:
        rows = [m.F64.external_tensor(f"r{i}", (4,)) for i in range(3)]
        g.add_output("rows", Tensor.vstack(rows))
        x = m.F64.external_tensor("x", (3, 4))
        g.add_output("selected", Tensor.vstack([x[2, :], x[0, :]]))
        g.add_output("row", Tensor.hstack([x[1:2, c] for c in range(4)]))
        g.add_output("flat", Tensor.hstack([x[:, c] for c in range(4)]))

    spec = lower_board(g, load_registry_schema(REGISTRY_PATH))
    dest = spec.outputs["rows"].base
    selected = spec.outputs["selected"].base
    copies = [call for call in spec.calls.values() if isinstance(call, Copy)]
    assert len(copies) == 7
    assert Copy(
        Ref(ExternalRef("x"), 1), Ref(spec.outputs["row"].base, 0), count=4, source_stride=3
    ) in copies
    assert Copy(Ref(ExternalRef("x"), 0), Ref(spec.outputs["flat"].base, 0), count=12) in copies
    for i in range(3):
        assert Copy(Ref(ExternalRef(f"r{i}"), 0), Ref(dest, i), count=4, target_stride=3) in copies
    for i, row in enumerate((2, 0)):
        assert Copy(
            Ref(ExternalRef("x"), row), Ref(selected, i), count=4, source_stride=3, target_stride=2
        ) in copies


def test_gather_keeps_placed_output_between_adjacent_source_elements(tmp_path: Path) -> None:
    m = import_generated_basic_module(tmp_path)
    with Graph() as g:
        x = m.F64.external_tensor("x", (4,))
        total = m.Add(a=x[0], b=x[3])
        values = Tensor.from_1d([x[0], x[1], total, x[2], x[3], x[1], total])
        g.add_output("values", values)

    with run_board(tmp_path, g, load_registry_schema(REGISTRY_PATH)) as board:
        board.set(x=[2, 4, 8, 16])
        board.call()
        assert board.get("values") == [2, 4, 18, 8, 16, 4, 18]


def test_initializer_reads_ready_run_before_rest_of_gather_is_computed(tmp_path: Path) -> None:
    registry = dump_registry(tmp_path, """\
#include "nodes/basic.hpp"
#include "nodes/tensors.hpp"
#include <tapeout/constant.hpp>
#include <tapeout/registry.hpp>
#include <iostream>
tapeout::Register<tapeout_test::Snapshot> snapshot{};
tapeout::Register<tapeout_test::Add> add{};
tapeout::Register<tapeout::RuntimeConstantF64> constant{};
int main() { return tapeout::dump_registry(std::cout, std::cerr); }
""")
    path = tmp_path / "snapshot_nodes.py"
    path.write_text(generate_bundle(registry))
    m = _import_module_from_path(path.stem, path)
    with Graph() as g:
        values = [m.RuntimeConstantF64(value=float(i)) for i in range(4)]
        ready = m.Snapshot(Tensor.from_1d(values))
        late = m.Add.map(a=ready, b=m.F64.external("offset"))
        both: Tensor[Any, tuple[int]] = Tensor(m.F64, g, spec=Tensor.hstack([ready, late]).spec)
        g.add_output("initial", m.Snapshot(both[:4]))
        g.add_output("middle", Tensor.from_1d([both[3], both[4]]))

    with run_board(tmp_path, g, load_registry_schema(registry)) as board:
        assert board.get("initial") == [0, 1, 2, 3]
        assert board.get("middle") == [3, None]
        board.set(offset=9)
        board.call()
        assert board.get("middle") == [3, 9]


def test_overlapping_groups_propagate_repeated_and_nested_copies(tmp_path: Path) -> None:
    m = import_generated_basic_module(tmp_path)
    registry = load_registry_schema(REGISTRY_PATH)
    with Graph() as g:
        x = m.F64.external("x")
        a = m.Unit.external("a")
        b = m.Unit.external("b")
        g.add_trigger_group("xa", [x, a])
        g.add_trigger_group("xb", [x, b])

        # Index the actual buffers, not the lazy bags that index straight back to x.
        inner: Tensor[Any, tuple[int]] = Tensor(m.F64, g, spec=Tensor.from_1d([x, x]).spec)
        nested: Tensor[Any, tuple[int]] = Tensor(
            m.F64, g, spec=Tensor.from_1d([inner[1], inner[0], inner[1]]).spec
        )
        last_a = m.EventLogger(nested[0].trigger_like(a))
        last_b = m.EventLogger(nested[1].trigger_like(b))
        samples = Tensor.from_1d([last_a, nested[2], last_b])
        g.add_output("inner", inner)
        g.add_output("nested", nested)
        g.add_output("samples", samples.trigger_like(x))

    with run_board(tmp_path, g, registry) as board:
        board.set(x=3, a=None, b=None)
        board.call("xa", cleanup=False)
        assert board.get("inner") == [3, 3]
        assert board.get("nested") == [3, 3, 3]
        assert board.event("samples") == ([3, 3, 0], True)
        # b is still pending. Its handler must read the new copy, not the one from xa.
        board.set(x=8)
        board.call("xb", cleanup=False)
        assert board.get("inner") == [8, 8]
        assert board.get("nested") == [8, 8, 8]
        assert board.event("samples") == ([3, 8, 8], True)


def test_external_plain_and_sampled_exports(tmp_path: Path) -> None:
    """The same buffer can be exported with its own trigger, no trigger, or another one."""
    m = import_generated_basic_module(tmp_path)
    registry = load_registry_schema(REGISTRY_PATH)
    with Graph() as g:
        matrix = m.F64.external_tensor("matrix", (2, 3))
        a = m.Unit.external("a")
        b = m.Unit.external("b")
        x = m.F64.external("x")
        plain = matrix.T.T
        transposed: Tensor[Any, tuple[int, int]] = Tensor(m.F64, g, spec=matrix.T.spec)
        flattened = Tensor(m.F64, g, spec=matrix.reshape(6).spec)
        rotated = flattened.reshape(3, 2)
        before = g.node_count
        recovered = transposed.T
        assert recovered.ref == flattened.reshape(2, 3).ref == plain.ref == ExternalRef("matrix")
        assert rotated.reshape(2, 3).ref == plain.ref
        assert g.node_count == before
        sampled = recovered.trigger_like(a).trigger_like(b)
        g.add_output("original", matrix)
        assert g.output_name_for(plain) is None
        assert g.output_name_for(sampled) is None
        g.add_output("plain", plain)
        g.add_output("sampled", sampled)
        g.add_output("last", m.EventLogger(x.trigger_like(a).trigger_like(b)))
        assert g.output_name_for(matrix) == "original"
        assert g.output_name_for(plain) == "plain"
        assert g.output_name_for(sampled) == "sampled"

    bundle = compile_board(g, registry)
    assert bundle == compile_board(load_graph_json(g.to_json()), registry)
    server = build_server(tmp_path, bundle)
    data = [1, 2, 3, 4, 5, 6]
    with server.start() as board:
        board.set(matrix=data)
        board.call(cleanup=False)
        assert board.event("original") == (data, True)
        assert board.get("plain") == data
        with pytest.raises(BoardError):
            board.event("plain")
        assert board.event("sampled") == (data, False)
        board.set(x=7, a=None)
        board.call(cleanup=False)
        assert board.event("original") == (data, False)
        assert board.event("sampled") == (data, False)
        assert board.get("last") == 0
        board.set(x=9)
        board.call()
        assert board.get("last") == 0
        board.set(b=None)
        board.call(cleanup=False)
        assert board.event("original") == (data, False)
        assert board.event("sampled") == (data, True)
        assert board.get("last") == 9
        board.cleanup()
        assert board.event("sampled") == (data, False)


def test_end_to_end_field_access_tensor_index_and_gather_buffer(tmp_path: Path) -> None:
    """FieldAccess chains, tensor externals, TensorIndex, and in-place + copy TensorGather."""
    registry = _registry_with_constant_f64()

    g = Graph()
    g.declare_tensor_external("books", "BBO", (2,))
    g.declare_scalar_external("bias", "F64")

    # books[1].bid.price via TensorIndex -> FieldAccess -> FieldAccess
    book1 = g.add_node(
        TensorIndex(
            source=TensorSpec(ExternalRef("books"), (2,)), indices=(1,), element_type="BBO"
        )
    )
    bid1 = g.add_node(
        FieldAccess(source=OutputRef(book1, "element"), field_name="bid", field_type="Level")
    )
    bid_px = g.add_node(
        FieldAccess(source=OutputRef(bid1, "field"), field_name="price", field_type="F64")
    )
    summed = g.add_node(
        NodeCall(
            definition="Add",
            inputs=(("a", OutputRef(bid_px, "field")), ("b", ExternalRef("bias"))),
        )
    )
    fixed_id = g.add_node(
        NodeCall(
            definition="ConstantF64",
            nttp_args=(("value", StructuralScalar("f64", 2.5)),),
        )
    )
    g.register_unique_name(fixed_id, "literal")
    fixed_ref = OutputRef(fixed_id, "output")
    g.add_output_ref("fixed", fixed_ref, type_name="F64")
    gathered = g.add_node(
        TensorGather(
            sources=(
                OutputRef(summed, "output"), ExternalRef("bias"), OutputRef(bid_px, "field"),
                fixed_ref, OutputRef(summed, "output"),
            ),
            shape=(5,),
            element_type="F64",
        )
    )
    g.add_output_ref("vec", OutputRef(gathered, "value"), type_name="F64", shape=(5,))
    g.add_output_ref("bid_px", OutputRef(bid_px, "field"), type_name="F64")
    g.add_output_ref("snapshot", ExternalRef("books"), type_name="BBO", shape=(2,))

    spec = lower_board(g, registry)
    assert OutputRef(summed, "output") in spec.in_place
    assert fixed_ref not in spec.in_place
    assert not spec.unique_names
    assert spec == lower_board(load_graph_json(g.to_json()), registry)

    bundle = compile_board(g, registry, name="gather_board")
    server = build_server(tmp_path, bundle, main=Path(__file__).with_name("book_server.cpp"))
    book = {"bid": {"price": 100.25, "size": 5}, "ask": {"price": "inf", "size": 7}}
    books = [None, book]
    with server.start() as board:
        assert board.get("fixed") == 2.5
        assert board.get("vec") == [None, None, None, 2.5, None]
        board.set(books=books, bias=0.75)
        board.call()
        assert board.get("vec") == [101, 0.75, 100.25, 2.5, 101]
        assert board.get("bid_px") == 100.25
        assert board.get("snapshot") == books
        board.set(bias=1.75)
        board.call()
        assert board.get("vec") == [102, 1.75, 100.25, 2.5, 102]
        with pytest.raises(BoardError):
            board.event("snapshot")
        with pytest.raises(BoardError):
            board.set(books=[book])
        with pytest.raises(BoardError):
            board.set(books=[book, {}])
        # No partial write if the second BBO fails to decode.
        assert board.get("snapshot") == books


def test_public_board_paths_reject_invalid_physical_bindings() -> None:
    read = port("x", "read", "scalar", "F64")
    write = port("out", "write", "scalar", "F64")
    registry = make_registry(
        node_def("Compute", method("compute", "compute", read, write)),
        node_def("Seed", method("init", "init", read)),
    )
    g = Graph()
    g.declare_scalar_external("x", "F64")
    producer = g.add_node(NodeCall("Compute", inputs=(("x", ExternalRef("x")),)))
    computed = OutputRef(producer, "out")
    g.add_output_ref("value", computed, type_name="F64")
    seed = g.add_node(NodeCall("Seed", inputs=(("x", computed),)))

    # The types match, but compute has not run when Seed initializes.
    with pytest.raises(ValueError, match="without an initializing writer"):
        lower_board(g, registry, extra_roots=(seed,))
    with pytest.raises(ValueError, match="without an initializing writer"):
        compile_board(load_graph_json(g.to_json()), registry.spec, extra_roots=(seed,))

    # Without the extra root the consumer is dead. An independently supplied spec
    # must still be checked if a caller tries to index the scalar output.
    spec = lower_board(g, registry)
    with pytest.raises(ValueError, match="invalid element index"):
        emit_board(registry.spec, replace(spec, outputs={"value": Ref(computed, 0)}))


def test_native_indexed_views_keep_physical_slots_and_projected_fields(tmp_path: Path) -> None:
    books, other = ExternalRef("books"), ExternalRef("other")
    pulse = OutputRef(1, "pulse")
    selected = OutputRef(2, "element")
    last, unrelated = OutputRef(7, "last"), OutputRef(8, "last")
    flattened = TensorSpec(OutputRef(3, "value"), (4,))
    snap = GraphSnapshot(
        externals=(ExternalDecl("books", "BBO", (2, 3)), ExternalDecl("other", "F64")),
        nodes={
            # inner.T[1:, :].reshape(4) selects physical slots [2, 4, 3, 5].
            0: TensorGather((selected, OutputRef(13, "element")), (2,), "F64"),
            1: NodeCall("Pulse", inputs=(("input", selected),)),
            2: TensorIndex(flattened, (1,), "F64"),
            3: TensorReshape(TensorSpec(OutputRef(4, "value"), (2, 2)), (4,), "F64"),
            4: TensorSlice(
                TensorSpec(OutputRef(5, "value"), (3, 2)),
                (DimRange(1, 3), DimRange(0, 2)), (2, 2), "F64",
            ),
            5: TensorTranspose(TensorSpec(OutputRef(6, "value"), (2, 3)), (1, 0), (3, 2), "F64"),
            6: TensorGather(
                (unrelated, unrelated, unrelated, last, last, unrelated), (2, 3), "F64"
            ),
            7: NodeCall("EventLogger", events=(("log", EventRef(books, OutputRef(9, "field"))),)),
            8: NodeCall("EventLogger", events=(("log", EventRef(other, other)),)),
            9: FieldAccess(OutputRef(10, "field"), "price", "F64"),
            10: FieldAccess(OutputRef(11, "element"), "bid", "Level"),
            11: TensorIndex(TensorSpec(OutputRef(12, "value"), (3, 2)), (2, 0), "BBO"),
            12: TensorTranspose(TensorSpec(books, (2, 3)), (1, 0), (3, 2), "BBO"),
            13: TensorIndex(flattened, (2,), "F64"),
        },
        tags={nid: frozenset() for nid in range(14)},
        unique_names={},
        outputs=(
            OutputDecl("pair", OutputRef(0, "value"), "F64", (2,)),
            OutputDecl("selected", selected, "F64"),
            OutputDecl("positive", EventRef(pulse, pulse), "Unit"),
        ),
        trigger_groups=(("other_only", ("other",)),),
    )
    registry = load_registry_schema(REGISTRY_PATH)
    spec = lower_board(snap, registry)
    assert spec.outputs["selected"] == Ref(BufferRef(6), 4)
    assert spec.instances[7].reads["log"] == Ref(books, 4, ("bid", "price"))
    assert Copy(Ref(BufferRef(6), 4), Ref(BufferRef(0), 0)) in spec.calls.values()
    assert Copy(Ref(BufferRef(6), 3), Ref(BufferRef(0), 1)) in spec.calls.values()

    bundle = compile_board(snap, registry)
    server = build_server(tmp_path, bundle, main=Path(__file__).with_name("book_server.cpp"))
    book = {"bid": {"price": 41.25, "size": 5}, "ask": {"price": 42, "size": 7}}
    data = [None, None, None, None, book, None]
    with server.start() as board:
        board.set(books=data)
        board.call(cleanup=False)
        assert board.get("selected") == 41.25
        assert board.get("pair") == [41.25, 41.25]
        assert board.event("positive") == (None, True)
        board.set(other=99)
        board.call("other_only", cleanup=False)
        assert board.event("positive") == (None, False)
        assert board.get("pair") == [41.25, 41.25]


def test_end_to_end_out_of_order_wire_snapshot_and_shared_dso(tmp_path: Path) -> None:
    """Out-of-order wire GraphSnapshot compiles to a shared library and loads via dlopen."""
    registry = load_registry_schema(REGISTRY_PATH)

    x, clk, other = ExternalRef("x"), ExternalRef("clk"), ExternalRef("other")
    pulse = OutputRef(7, "pulse")
    last = OutputRef(11, "last")
    clocked = OutputRef(13, "pulse")
    snap = GraphSnapshot(
        externals=(
            ExternalDecl("x", "F64"), ExternalDecl("clk", "Unit"), ExternalDecl("other", "F64")
        ),
        nodes={
            0: NodeCall(
                definition="Add",
                inputs=(("a", OutputRef(1, "output")), ("b", ExternalRef("x"))),
            ),
            1: NodeCall(
                definition="Constant",
                params=DecodedParamStruct((("value", 5.5),)),
            ),
            # The outer gather has the lower ID, but must read the inner copy after it runs.
            2: TensorGather((OutputRef(3, "element"),), (1,), "F64"),
            3: TensorIndex(TensorSpec(OutputRef(4, "value"), (2,)), (0,), "F64"),
            4: TensorGather((x, x), (2,), "F64"),
            5: TensorGather((x, other), (2,), "F64"),
            6: TensorIndex(TensorSpec(OutputRef(5, "value"), (2,)), (0,), "F64"),
            7: NodeCall("Pulse", inputs=(("input", OutputRef(6, "element")),)),
            # last lives in slot 0. The outer gather reads the copy in slot 1.
            8: TensorGather((OutputRef(9, "element"),), (1,), "F64"),
            9: TensorIndex(TensorSpec(OutputRef(10, "value"), (2,)), (1,), "F64"),
            10: TensorGather((last, last), (2,), "F64"),
            11: NodeCall("EventLogger", events=(("log", EventRef(clk, x)),)),
            12: TensorIndex(TensorSpec(OutputRef(8, "value"), (1,)), (0,), "F64"),
            13: NodeCall("Pulse", inputs=(("input", OutputRef(12, "element")),)),
        },
        tags={nid: frozenset() for nid in range(14)},
        unique_names={1: ("offset",)},
        outputs=(
            OutputDecl("y", OutputRef(0, "output"), "F64"),
            OutputDecl("nested", OutputRef(2, "value"), "F64", (1,)),
            OutputDecl("positive", EventRef(pulse, pulse), "Unit"),
            OutputDecl("copied", OutputRef(8, "value"), "F64", (1,)),
            OutputDecl("clocked", EventRef(clocked, clocked), "Unit"),
        ),
        trigger_groups=(("other_only", ("other",)),),
    )

    bundle = compile_board(snap, registry, name="dso_board", shared=True)
    params_json = export_params_json(snap)

    server = build_server(tmp_path, bundle)
    with server.start(params_json) as board:
        board.set(x=4.5)
        board.call(cleanup=False)
        assert board.get("y") == 10
        assert board.get("nested") == [4.5]
        assert board.event("positive") == (None, True)
        assert board.event("clocked") == (None, False)
        assert board.get("copied") == [0]
        board.set(other=7.0)
        board.call("other_only", cleanup=False)
        assert board.event("positive") == (None, False)
        board.set(clk=None)
        board.call(cleanup=False)
        assert board.event("clocked") == (None, True)
        assert board.get("copied") == [4.5]
        board.cleanup()
        board.set(x=-2.0)
        board.call(cleanup=False)
        assert board.event("clocked") == (None, False)
        assert board.get("copied") == [4.5]
        board.cleanup()
        board.set(clk=None)
        board.call(cleanup=False)
        assert board.event("clocked") == (None, False)
        assert board.get("copied") == [-2]
