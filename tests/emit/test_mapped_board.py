"""Mapped scalar calls, from graph IR through a native board."""

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from tapeout import map_expr
from tapeout.compile import compile_board, export_params_json, lower_board
from tapeout.emit import Ref
from tapeout.emit.bindings import check_board
from tapeout.ir import (
    DimIndex,
    DimRange,
    EventRef,
    EventTensorSpec,
    ExternalRef,
    Graph,
    NodeCall,
    OutputRef,
    TensorGather,
    TensorIndex,
    TensorReshape,
    TensorSlice,
    TensorSpec,
    TensorTranspose,
    data_of,
)
from tapeout.prep import load_graph_json
from tapeout.registry import RegistrySpec, StructuralScalar, load_registry_schema
from tests.emit import compile_cpp, dump_registry
from tests.emit.server import Server, build_server, run_board
from tests.emit.test_ephemeral_tensor import run
from tests.emit.test_output_shapes import bindings


@pytest.fixture(scope="module")
def registry(tmp_path_factory: pytest.TempPathFactory) -> RegistrySpec:
    return load_registry_schema(dump_registry(tmp_path_factory.mktemp("mapped"), """\
#include <nodes/basic.hpp>
#include <nodes/mapped.hpp>
#include <nodes/tensors.hpp>
#include <tapeout/constant.hpp>
#include <tapeout/registry.hpp>
#include <iostream>

tapeout::Register<tapeout_test::Add> add{};
tapeout::Register<tapeout_test::Counter> counter{};
tapeout::Register<tapeout_test::CountComputes> computes{};
tapeout::Register<tapeout_test::InitBias> bias{};
tapeout::Register<tapeout_test::Interleaved> interleaved{};
tapeout::RegisterFamily<tapeout_test::SampleSum> samples{};
tapeout::Register<tapeout_test::Snapshot> snapshot{};
tapeout::Register<tapeout_test::ReverseThree> reverse{};
tapeout::Register<tapeout::RuntimeConstantF64> constant{};
int main() { return tapeout::dump_registry(std::cout, std::cerr); }
"""))


def tensor(g: Graph, name: str, *shape: int) -> TensorSpec:
    g.declare_tensor_external(name, "F64", shape)
    return TensorSpec(ExternalRef(name), shape)


def add(g: Graph, a: TensorSpec, b: TensorSpec | ExternalRef) -> TensorSpec:
    call = NodeCall(
        "Add", map_shape=a.shape,
        tensor_inputs=(("a", a), ("b", b)) if isinstance(b, TensorSpec) else (("a", a),),
        inputs=(("b", b),) if isinstance(b, ExternalRef) else (),
    )
    return TensorSpec(OutputRef(g.add_node(call), "output"), a.shape)


def test_map_expr_returns_each_result(tmp_path: Path, registry: RegistrySpec) -> None:
    m = bindings(tmp_path, registry)

    def signal(a: Any, off: Any) -> tuple[Any, Any]:
        return m.Add(a=a, b=off), m.Add(a=m.Add(a=a, b=off), b=a)

    with Graph() as g:
        x = m.F64.external_tensor("x", (3,))
        first, second = map_expr(signal, x, m.F64.external("offset"))
        g.add_output("first", first)
        g.add_output("second", second)
    with run_board(tmp_path, g, registry) as board:
        board.set(x=[2, 5, 7], offset=3)
        board.call()
        assert board.get("first") == [5, 8, 10]
        assert board.get("second") == [7, 13, 17]
        board.set(offset=-1)
        board.call()
        assert board.get("first") == [1, 4, 6]
        assert board.get("second") == [3, 9, 13]


def test_map_expr_rejects_state_without_adding_nodes(
    tmp_path: Path, registry: RegistrySpec,
) -> None:
    m = bindings(tmp_path, registry)
    with Graph() as g:
        x = m.F64.external_tensor("x", (3,))
        with pytest.raises(TypeError, match=r"map_expr\(.*\).*CountComputes keeps state"):
            map_expr(lambda a: m.CountComputes(x=m.Add(a=a, b=a)), x)
        assert g.node_count == 0


def test_shared_scalar_preserves_per_element_validity(
    tmp_path: Path, registry: RegistrySpec,
) -> None:
    g = Graph()
    g.declare_scalar_external("offset", "F64")
    y = add(g, tensor(g, "x", 3), ExternalRef("offset"))
    g.add_output_ref("y", y.ref, type_name="F64", shape=y.shape)
    with run_board(tmp_path, g, registry) as board:
        board.set(offset=2, x=[1, None, 6])
        board.call()
        assert board.get("y") == [3, None, 8]


@pytest.fixture(scope="module")
def counters(tmp_path_factory: pytest.TempPathFactory, registry: RegistrySpec) -> Server:
    g = Graph()
    x = tensor(g, "x", 3)
    g.declare_scalar_external("tick", "Unit")
    g.declare_scalar_external("reset", "Unit")
    tick = ExternalRef("tick")
    reset = EventTensorSpec(EventRef(ExternalRef("reset"), x.ref), x.shape)
    count = g.add_node(NodeCall(
        "Counter", map_shape=x.shape, params=0.0,
        events=(("trigger", EventRef(tick, tick)),), tensor_events=(("new_value", reset),),
    ))
    g.add_output_ref("count", OutputRef(count, "value"), type_name="F64", shape=x.shape)
    return build_server(tmp_path_factory.mktemp("counters"), compile_board(g, registry))


def test_tensor_reset_and_shared_pulse_keep_independent_counts(counters: Server) -> None:
    with counters.start('[{"node_id":0,"value":0}]') as board:
        board.set(x=[2, 3, 7], reset=None)
        board.call()
        assert board.get("count") == [2, 3, 7]
        board.set(x=[9, 9, 9])
        board.call()
        assert board.get("count") == [2, 3, 7]
        board.set(tick=None)
        board.call()
        assert board.get("count") == [3, 4, 8]


def test_parameter_override_initializes_every_counter(counters: Server) -> None:
    with counters.start('[{"node_id":0,"value":11}]') as board:
        assert board.get("count") == [11, 11, 11]
        board.set(tick=None)
        board.call()
        assert board.get("count") == [12, 12, 12]


def test_scalar_event_samples_tensor_with_shared_scale(
    tmp_path: Path, registry: RegistrySpec,
) -> None:
    g = Graph()
    x = tensor(g, "x", 2)
    g.declare_scalar_external("tick", "F64")
    tick = ExternalRef("tick")
    samples = g.add_node(NodeCall(
        "SampleSum", map_shape=x.shape, nttp_args=(("scale", StructuralScalar("u64", 3)),),
        events=(("tick", EventRef(tick, tick)),), tensor_inputs=(("x", x),),
    ))
    g.add_output_ref("sum", OutputRef(samples, "total"), type_name="F64", shape=x.shape)
    with run_board(tmp_path, g, registry) as board:
        board.set(x=[1, 4], tick=2)
        board.call()
        assert board.get("sum") == [5, 14]
        board.set(x=[5, 1])
        board.call()
        assert board.get("sum") == [5, 14]
        board.set(tick=1)
        board.call()
        assert board.get("sum") == [21, 18]


def bias_graph() -> Graph:
    g = Graph()
    one, three, five, seven = (
        OutputRef(g.add_node(NodeCall("RuntimeConstantF64", params=x)), "output")
        for x in (1.0, 3.0, 5.0, 7.0)
    )
    first = g.add_node(NodeCall("InitBias", inputs=(("x", one),)))
    inputs = OutputRef(first, "out"), three, five, seven
    gather = g.add_node(TensorGather(inputs, (4,), "F64"))
    x = TensorSpec(OutputRef(gather, "value"), (4,))
    mapped = g.add_node(NodeCall("InitBias", tensor_inputs=(("x", x),), map_shape=x.shape))
    y = TensorSpec(OutputRef(mapped, "out"), x.shape)
    snapshot = g.add_node(NodeCall("Snapshot", tensor_inputs=(("x", y),)))
    g.add_output_ref("initial", OutputRef(snapshot, "out"), type_name="F64", shape=x.shape)
    g.add_output_ref("computed", y.ref, type_name="F64", shape=x.shape)
    return g


def test_each_init_reads_writes_and_keeps_its_own_element(
    tmp_path: Path, registry: RegistrySpec,
) -> None:
    g = bias_graph()
    with run_board(tmp_path, g, registry) as board:
        assert board.get("initial") == [3, 4, 6, 8]
        assert board.get("computed") == [4, 6, 10, 14]


def test_immovable_states_destroy_only_completed_elements_in_reverse(
    tmp_path: Path, registry: RegistrySpec,
) -> None:
    g = bias_graph()
    computed = TensorSpec(data_of(g.outputs["computed"].ref), (4,))
    last = g.add_node(TensorIndex(computed, (3,), "F64"))
    after = g.add_node(NodeCall("InitBias", inputs=(("x", OutputRef(last, "element")),)))
    g.add_output_ref("after", OutputRef(after, "out"), type_name="F64")
    compile_cpp(tmp_path, """\
#include <host.hpp>
#include <nodes/mapped.hpp>
int main() {
    using tapeout_test::InitBias;
    const auto& board = lookup("board");
    auto params = R"(""" + export_params_json(g) + """)";
    InitBias::fail_on = 5;
    expect_runtime_error([&] { Host{board, params}; }, "bad bias");
    assert(InitBias::destroyed == std::vector<double>({3, 2, 1}));
    InitBias::destroyed.clear();
    InitBias::fail_on = 2;  // the first mapped element
    expect_runtime_error([&] { Host{board, params}; }, "bad bias");
    assert(InitBias::destroyed == std::vector<double>({1}));
    InitBias::destroyed.clear();
    InitBias::fail_on = -1;
    { Host h(board, params); }
    assert(InitBias::destroyed == std::vector<double>({8, 7, 5, 3, 2, 1}));
}
""", board=compile_board(g, registry, shared=False))


def test_two_outputs_feed_export_and_ordinary_tensor_node(
    tmp_path: Path, registry: RegistrySpec,
) -> None:
    g = Graph()
    x = tensor(g, "x", 3)
    pair = g.add_node(NodeCall("Interleaved", tensor_inputs=(("input", x),), map_shape=x.shape))
    doubled = TensorSpec(OutputRef(pair, "doubled"), x.shape)
    rev = g.add_node(NodeCall("ReverseThree", tensor_inputs=(("x", doubled),)))
    g.add_output_ref("negative", OutputRef(pair, "negated"), type_name="F64", shape=x.shape)
    g.add_output_ref("reverse", OutputRef(rev, "out"), type_name="F64", shape=x.shape)
    with run_board(tmp_path, g, registry) as board:
        board.set(x=[1, 4, 7])
        board.call()
        assert board.get("negative") == [-1, -4, -7]
        assert board.get("reverse") == [14, 8, 2]


def test_matrix_and_column_follow_column_major_positions(
    tmp_path: Path, registry: RegistrySpec,
) -> None:
    g = Graph()
    x, y = tensor(g, "x", 2, 3), tensor(g, "y", 2, 3)
    matrix = add(g, x, y)
    middle = g.add_node(TensorSlice(x, (DimRange(0, 2), DimIndex(1)), (2,), "F64"))
    column = add(g, TensorSpec(OutputRef(middle, "value"), (2,)), tensor(g, "z", 2))
    g.add_output_ref("matrix", matrix.ref, type_name="F64", shape=matrix.shape)
    g.add_output_ref("column", column.ref, type_name="F64", shape=column.shape)
    with run_board(tmp_path, g, registry) as board:
        board.set(x=[1, 2, 3, 4, 5, 6], y=[9, 6, 3, 0, 8, 7], z=[10, 20])
        board.call()
        assert board.get("matrix") == [10, 8, 6, 4, 13, 13]
        assert board.get("column") == [13, 24]


@pytest.mark.parametrize("n", [64, 65])
def test_mapped_ephemeral_chain_at_local_and_scratch_sizes(
    tmp_path: Path, registry: RegistrySpec, n: int,
) -> None:
    g = Graph()
    x = tensor(g, "x", n)
    y = add(g, add(g, x, x), x)
    g.add_output_ref("y", y.ref, type_name="F64", shape=y.shape)
    run(tmp_path, f"""
        Host h(lookup("board"));
        struct alignas(32) Scratch {{ double data[{n}]; }};
        assert(h.api.scratch_bytes == ({n} <= 64 ? 0 : sizeof(Scratch)));
        write(h, "x", {n});
        h.run();
        auto y = static_cast<const double*>(h.output("y").data);
        for (int i = 0; i < {n}; ++i) assert(y[i] == 3 * (i + 1));
    """, board=compile_board(g, registry, shared=False))


def test_indexed_result_feeds_scalar_and_gather(tmp_path: Path, registry: RegistrySpec) -> None:
    g = Graph()
    x = tensor(g, "x", 3)
    y = add(g, x, x)
    first, last = (OutputRef(g.add_node(TensorIndex(y, (i,), "F64")), "element") for i in (0, 2))
    total = g.add_node(NodeCall("Add", inputs=(("a", last), ("b", first))))
    gathered = g.add_node(TensorGather((last, first, last), (3,), "F64"))
    g.add_output_ref("sum", OutputRef(total, "output"), type_name="F64")
    g.add_output_ref("gather", OutputRef(gathered, "value"), type_name="F64", shape=(3,))
    with run_board(tmp_path, g, registry) as board:
        board.set(x=[5, 2, 4])
        board.call()
        assert board.get("sum") == 18
        assert board.get("gather") == [8, 10, 8]


def test_mapped_json_round_trip_emits_the_same_board(
    tmp_path: Path, registry: RegistrySpec,
) -> None:
    g = bias_graph()
    wire = g.to_json()
    assert [n["map_shape"] for n in json.loads(wire)["nodes"] if "map_shape" in n] == [[4]]
    files = compile_board(load_graph_json(wire), registry)
    assert files == compile_board(g, registry)
    server = build_server(tmp_path, files)
    with server.start(export_params_json(g)) as board:
        assert board.get("computed") == [4, 6, 10, 14]


def test_mapped_binding_rejects_shorter_slice(registry: RegistrySpec) -> None:
    g = Graph()
    v = tensor(g, "v", 3)
    y = add(g, v, v)
    g.add_output_ref("out", y.ref, type_name="F64", shape=y.shape)
    board = lower_board(g, registry)
    instance = board.instances[0]
    reads = {**instance.reads, "a": Ref(ExternalRef("v"), 0, shape=(2,))}
    bad = replace(board, instances={0: replace(instance, reads=reads)})
    with pytest.raises(ValueError, match=r"input 0:a expects shape \(3,\), got \(2,\)"):
        check_board(registry, bad)


def test_one_gather_update_runs_compute_for_every_element(
    tmp_path: Path, registry: RegistrySpec,
) -> None:
    g = Graph()
    g.declare_scalar_external("x", "F64")
    g.declare_scalar_external("y", "F64")
    gather = g.add_node(TensorGather((ExternalRef("x"), ExternalRef("y")), (2,), "F64"))
    pair = TensorSpec(OutputRef(gather, "value"), (2,))
    counts = g.add_node(NodeCall("CountComputes", map_shape=(2,), tensor_inputs=(("x", pair),)))
    g.add_output_ref("calls", OutputRef(counts, "count"), type_name="F64", shape=(2,))
    with run_board(tmp_path, g, registry) as board:
        assert board.get("calls") == [1, 1]
        board.set(x=9)
        board.call()
        assert board.get("calls") == [2, 2]


def test_mapped_add_reads_row_transpose_and_step(tmp_path: Path, registry: RegistrySpec) -> None:
    g = Graph()
    x = tensor(g, "x", 3, 4)
    for name, view in (
        ("row", TensorSlice(x, (DimIndex(1), DimRange(0, 4)), (4,), "F64")),
        ("transpose", TensorTranspose(x, (1, 0), (4, 3), "F64")),
        ("step", TensorSlice(x, (DimRange(0, 3), DimRange(0, 4, 2)), (3, 2), "F64")),
    ):
        a = TensorSpec(OutputRef(g.add_node(view), "value"), view.output_shape)
        y = add(g, a, a)
        g.add_output_ref(name, y.ref, type_name="F64", shape=y.shape)
    with run_board(tmp_path, g, registry) as board:
        for start in (1, 20):
            board.set(x=list(range(start, start + 12)))
            board.call()
            assert board.get("row") == [2 * (start + i) for i in (1, 4, 7, 10)]
            assert board.get("transpose") == [
                2 * (start + i) for i in (0, 3, 6, 9, 1, 4, 7, 10, 2, 5, 8, 11)
            ]
            assert board.get("step") == [2 * (start + i) for i in (0, 1, 2, 6, 7, 8)]


def test_mapped_rejects_view_without_steps(registry: RegistrySpec) -> None:
    g = Graph()
    x = tensor(g, "x", 3, 4)
    t = g.add_node(TensorTranspose(x, (1, 0), (4, 3), "F64"))
    flat = g.add_node(TensorReshape(TensorSpec(OutputRef(t, "value"), (4, 3)), (12,), "F64"))
    a = TensorSpec(OutputRef(flat, "value"), (12,))
    y = add(g, a, a)
    g.add_output_ref("out", y.ref, type_name="F64", shape=y.shape)
    with pytest.raises(ValueError, match=r"Add.a: non-contiguous tensor view x.T.reshape\(12\)"):
        lower_board(g, registry)
