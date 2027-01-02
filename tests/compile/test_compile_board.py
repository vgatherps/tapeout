"""Generate graphs in Python, compile them to boards, and exercise the C++ server over stdio."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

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
    TriggerGroupDecl,
)
from tapeout.ir.refs import EventRef, ExternalRef, OutputRef
from tapeout.prep import DecodedParamStruct, GraphSnapshot, load_graph_json
from tapeout.registry import RegistrySpec, StructuralScalar, load_registry_schema
from tapeout.types import Scalar, Tensor
from tests.emit import REGISTRY_PATH, dump_registry, registry_with_constant_f64
from tests.emit._generated import generate_and_load
from tests.emit.server import BoardError, JsonObject, PreparedServer, build_server, run_board
from tests.prep.builders import (
    import_generated_basic_module,
    make_registry,
    method,
    node_def,
    port,
)


def _registry_with_constant_f64() -> RegistrySpec:
    return registry_with_constant_f64()


@pytest.mark.usefixtures("explicit_groups")
def test_slow_groups_match_compiled_replies(tmp_path: Path) -> None:
    registry = load_registry_schema(REGISTRY_PATH)
    m = generate_and_load(tmp_path, registry)
    commands: list[JsonObject] = [
        {"cmd": "set_external", "name": "x", "value": 2},
        {"cmd": "set_external", "name": "y", "value": 3},
        {"cmd": "call_group", "name": "prices"},
        {"cmd": "get_output", "name": "sum"},
        {"cmd": "set_external", "name": "y", "value": 7},
        {"cmd": "call"},
        {"cmd": "get_output", "name": "sum"},
        {"cmd": "set_external", "name": "y", "value": 9},
        {"cmd": "call_group", "name": "sizes"},
        {"cmd": "get_output", "name": "sum"},
    ]

    def run(mode: str, fast_groups: set[str]) -> list[JsonObject]:
        with Graph() as g:
            x, y = m.F64.external("x"), m.F64.external("y")
            g.add_output("sum", m.Add(a=x, b=y))
            g.add_trigger_group("prices", [x], slow=mode == "mixed")
            g.add_trigger_group("sizes", [y])
            if mode == "mixed":
                g.set_all_group_slow()
        snapshot = load_graph_json(g.to_json())
        spec = lower_board(snapshot, registry, groups_cold=mode == "cold")
        assert {name for name, entry in spec.entries.items() if not entry.slow} == fast_groups
        files = compile_board(snapshot, registry, groups_cold=mode == "cold", chunks_per_tu=1)
        # This graph has one call per group, so each compiled group needs one file.
        assert sum(name.startswith("chunks_") for name in files) == len(fast_groups)
        directory = tmp_path / mode
        directory.mkdir()
        return build_server(directory, files).exchange(commands)

    expected = run("normal", {"all", "prices", "sizes"})
    assert [expected[i]["data"] for i in (3, 6, 9)] == [5, 9, 11]
    assert run("mixed", {"sizes"}) == expected
    assert run("cold", set()) == expected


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
        if field:
            levels = m.Level.external_tensor("x", (2,))
            values = [levels[i].price for i in indices]
        else:
            x = m.F64.external_tensor("x", (2,))
            values = [x[i] for i in indices]
        g.add_output("values", Tensor.from_1d(values))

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


@pytest.fixture(scope="module")
def basic_gather_board(tmp_path_factory: pytest.TempPathFactory) -> PreparedServer:
    tmp_path = tmp_path_factory.mktemp("basic_gather_board")
    m = import_generated_basic_module(tmp_path, "_tapeout_basic_gather")
    registry = load_registry_schema(REGISTRY_PATH)
    with Graph() as g:
        # 1. hstack slice only fires for its input
        hx = m.F64.external_tensor("hx", (3,))
        hy = m.F64.external_tensor("hy", (2,))
        stacked = Tensor.hstack([hx, hy])
        htail = stacked[1:3]
        hdoubled = m.Add.map(a=htail, b=htail)
        hzero = m.Constant(m.ConstantInit(value=0.0))
        g.add_output("h_stacked", stacked)
        g.add_output("h_alert", m.ThresholdAlert(value=hdoubled[1], threshold=hzero).alert)
        g.add_trigger_group("h_left", [hx])
        g.add_trigger_group("h_right", [hy])

        # 2. dense stack round-trips and fires per input
        dprefix = m.F64.external_tensor("dprefix", (1,))
        da = m.F64.external_tensor("da", (2,))
        db = m.F64.external_tensor("db", (3,))
        drows = Tensor.vstack([Tensor.hstack([dprefix, da]), db])
        dtail = drows[:, 1:]
        ddoubled = m.Add.map(a=dtail, b=dtail)
        dzero = m.Constant(m.ConstantInit(value=0.0))
        g.add_output("d_rows", drows)
        g.add_output("d_doubled", ddoubled)
        g.add_output("d_alert", m.ThresholdAlert(value=ddoubled[0, 0], threshold=dzero).alert)
        g.add_trigger_group("d_skipped", [dprefix])
        g.add_trigger_group("d_included", [da])

        # 3. vstack rows and transposed gather copy with steps
        vrows = [m.F64.external_tensor(f"vr{i}", (4,)) for i in range(3)]
        vx = m.F64.external_tensor("vx", (2, 3))
        g.add_output("v_rows", Tensor.vstack(vrows))
        g.add_output(
            "v_transpose", Tensor.from_2d([[vx[c, r] for c in range(2)] for r in range(3)])
        )
        g.add_output("v_reverse", Tensor.from_1d([vrows[1][i] for i in reversed(range(4))]))
        # Copies run in groups of 16, then one at a time.
        wide = m.F64.external_tensor("wide", (2, 35))
        g.add_output("v_wide_row", Tensor.from_1d([wide[1, c] for c in range(35)]))
        g.add_trigger_group("v_middle", [vrows[1]])

        # 4. gather keeps placed output between adjacent source elements
        gx = m.F64.external_tensor("gx", (4,))
        gtotal = m.Add(a=gx[0], b=gx[3])
        g.add_output(
            "g_values", Tensor.from_1d([gx[0], gx[1], gtotal, gx[2], gx[3], gx[1], gtotal])
        )

        # 5. overlapping groups propagate repeated and nested copies
        ox = m.F64.external("ox")
        oa = m.Unit.external("oa")
        ob = m.Unit.external("ob")
        g.add_trigger_group("o_xa", [ox, oa])
        g.add_trigger_group("o_xb", [ox, ob])
        inner = Tensor.from_1d([ox, ox])
        nested = Tensor.from_1d([inner[1], inner[0], inner[1]])
        last_a = m.EventLogger(nested[0].trigger_like(oa))
        last_b = m.EventLogger(nested[1].trigger_like(ob))
        samples = Tensor.from_1d([last_a, nested[2], last_b])
        g.add_output("o_inner", inner)
        g.add_output("o_nested", nested)
        g.add_output("o_samples", samples.trigger_like(ox))

        # 6. external plain and sampled exports
        matrix = m.F64.external_tensor("ematrix", (2, 3))
        ea = m.Unit.external("ea")
        eb = m.Unit.external("eb")
        ex = m.F64.external("ex")
        plain = matrix.T.T
        transposed: Tensor[Scalar, tuple[int, int]] = Tensor(m.F64, g, spec=matrix.T.spec)
        flattened = Tensor(m.F64, g, spec=matrix.reshape(6).spec)
        rotated = flattened.reshape(3, 2)
        before = g.node_count
        recovered = transposed.T
        assert recovered.ref == flattened.reshape(2, 3).ref == plain.ref == ExternalRef("ematrix")
        assert rotated.reshape(2, 3).ref == plain.ref
        assert g.node_count == before
        sampled = recovered.trigger_like(ea).trigger_like(eb)
        g.add_output("e_original", matrix)
        assert g.output_name_for(plain) is None
        assert g.output_name_for(sampled) is None
        g.add_output("e_plain", plain)
        g.add_output("e_sampled", sampled)
        g.add_output("e_last", m.EventLogger(ex.trigger_like(ea).trigger_like(eb)))
        assert g.output_name_for(matrix) == "e_original"
        assert g.output_name_for(plain) == "e_plain"
        assert g.output_name_for(sampled) == "e_sampled"

    bundle = compile_board(g, registry)
    assert bundle == compile_board(load_graph_json(g.to_json()), registry)
    return PreparedServer(build_server(tmp_path, bundle), export_params_json(g))


def test_hstack_slice_only_fires_for_its_input(basic_gather_board: PreparedServer) -> None:
    with basic_gather_board.start() as board:
        board.set(hx=[1, 3, 5], hy=[7, 9])
        board.call(cleanup=False)
        assert board.get("h_stacked") == [1, 3, 5, 7, 9]
        assert board.event("h_alert") == (10, True)
        board.set(hy=[6, 8])
        board.call("h_right", cleanup=False)
        assert board.get("h_stacked") == [1, 3, 5, 6, 8]
        assert board.event("h_alert") == (10, False)
        board.set(hx=[2, 4, 6])
        board.call("h_left", cleanup=False)
        assert board.event("h_alert") == (12, True)


def test_dense_stack_round_trips_and_fires_per_input(
    basic_gather_board: PreparedServer,
) -> None:
    with basic_gather_board.start() as board:
        board.set(dprefix=[1], da=[2, 3], db=[4, 5, 6])
        board.call(cleanup=False)
        assert board.get("d_doubled") == [4, 10, 6, 12]
        assert board.event("d_alert") == (4, True)
        board.set(dprefix=[7])
        board.call("d_skipped", cleanup=False)
        assert board.get("d_rows") == [7, 4, 2, 5, 3, 6]
        assert board.event("d_alert") == (4, False)
        board.set(da=[8, 9])
        board.call("d_included", cleanup=False)
        assert board.get("d_doubled") == [16, 10, 18, 12]
        assert board.event("d_alert") == (16, True)


def test_vstack_rows_and_transposed_gather_copy_with_steps(
    basic_gather_board: PreparedServer,
) -> None:
    with basic_gather_board.start() as board:
        board.set(vr0=[1, 2, 3, 4], vr1=[5, 6, 7, 8], vr2=[9, 10, 11, 12], vx=[1, 2, 3, 4, 5, 6])
        board.call()
        assert board.get("v_rows") == [1, 5, 9, 2, 6, 10, 3, 7, 11, 4, 8, 12]
        assert board.get("v_transpose") == [1, 3, 5, 2, 4, 6]
        assert board.get("v_reverse") == [8, 7, 6, 5]
        board.set(wide=list(range(70)))
        board.call()
        assert board.get("v_wide_row") == list(range(1, 70, 2))
        board.set(vr0=[0, 0, 0, 0], vr1=[13, 14, 15, 16], vx=[6, 5, 4, 3, 2, 1])
        board.call("v_middle")
        assert board.get("v_rows") == [1, 13, 9, 2, 14, 10, 3, 15, 11, 4, 16, 12]
        assert board.get("v_reverse") == [16, 15, 14, 13]
        board.call()
        assert board.get("v_transpose") == [6, 4, 2, 5, 3, 1]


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


def test_gather_keeps_placed_output_between_adjacent_source_elements(
    basic_gather_board: PreparedServer,
) -> None:
    with basic_gather_board.start() as board:
        board.set(gx=[2, 4, 8, 16])
        board.call()
        assert board.get("g_values") == [2, 4, 18, 8, 16, 4, 18]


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
    m = generate_and_load(tmp_path, registry, name="snapshot_nodes")
    with Graph() as g:
        values = [m.RuntimeConstantF64(value=float(i)) for i in range(4)]
        ready = m.Snapshot(Tensor.from_1d(values))
        late = m.Add.map(a=ready, b=m.F64.external("offset"))
        both = Tensor.hstack([ready, late])
        g.add_output("initial", m.Snapshot(both[:4]))
        g.add_output("middle", Tensor.from_1d([both[3], both[4]]))
    with run_board(tmp_path, g, load_registry_schema(registry)) as board:
        assert board.get("initial") == [0, 1, 2, 3]
        assert board.get("middle") == [3, None]
        board.set(offset=9)
        board.call()
        assert board.get("middle") == [3, 9]


def test_overlapping_groups_propagate_repeated_and_nested_copies(
    basic_gather_board: PreparedServer,
) -> None:
    with basic_gather_board.start() as board:
        board.set(ox=3, oa=None, ob=None)
        board.call("o_xa", cleanup=False)
        assert board.get("o_inner") == [3, 3]
        assert board.get("o_nested") == [3, 3, 3]
        assert board.event("o_samples") == ([3, 3, 0], True)
        # ob is still pending. Its handler must read the new copy, not the one from o_xa.
        board.set(ox=8)
        board.call("o_xb", cleanup=False)
        assert board.get("o_inner") == [8, 8]
        assert board.get("o_nested") == [8, 8, 8]
        assert board.event("o_samples") == ([3, 8, 8], True)


def test_external_plain_and_sampled_exports(basic_gather_board: PreparedServer) -> None:
    """The same buffer can be exported with its own trigger, no trigger, or another one."""
    data = [1, 2, 3, 4, 5, 6]
    with basic_gather_board.start() as board:
        board.set(ematrix=data)
        board.call(cleanup=False)
        assert board.event("e_original") == (data, True)
        assert board.get("e_plain") == data
        with pytest.raises(BoardError):
            board.event("e_plain")
        assert board.event("e_sampled") == (data, False)
        board.set(ex=7, ea=None)
        board.call(cleanup=False)
        assert board.event("e_original") == (data, False)
        assert board.event("e_sampled") == (data, False)
        assert board.get("e_last") == 0
        board.set(ex=9)
        board.call()
        assert board.get("e_last") == 0
        board.set(eb=None)
        board.call(cleanup=False)
        assert board.event("e_original") == (data, False)
        assert board.event("e_sampled") == (data, True)
        assert board.get("e_last") == 9
        board.cleanup()
        assert board.event("e_sampled") == (data, False)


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
        trigger_groups=(TriggerGroupDecl("other_only", ("other",)),),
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
        trigger_groups=(TriggerGroupDecl("other_only", ("other",)),),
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
