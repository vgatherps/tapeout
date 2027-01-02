"""Mapped scalar calls, from graph IR through a native board."""

from __future__ import annotations

import json
import random
from dataclasses import replace
from pathlib import Path
from types import ModuleType

import pytest

from tapeout import Scalar, Tensor, Tensor1D, map_expr
from tapeout.compile import compile_board, export_params_json, lower_board
from tapeout.emit import Copy, Method, Ref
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
from tapeout.sort import EventId, ExecutionFrame, ExecutionItem, NodeItem
from tests.emit import compile_cpp, dump_registry
from tests.emit._generated import generate_and_load
from tests.emit.server import PreparedServer, Server, build_server
from tests.emit.test_ephemeral_tensor import run


@pytest.fixture(scope="module")
def registry(tmp_path_factory: pytest.TempPathFactory) -> RegistrySpec:
    return load_registry_schema(
        dump_registry(
            tmp_path_factory.mktemp("mapped"),
            """\
#include <nodes/basic.hpp>
#include <nodes/cleanup.hpp>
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
tapeout::Register<tapeout_test::EventLogger> logger{};
tapeout::Register<tapeout_test::Pulse> pulse{};
tapeout::Register<tapeout_test::ScratchCount> scratch{};
tapeout::RegisterFamily<tapeout_test::SampleSum> samples{};
tapeout::Register<tapeout_test::Snapshot> snapshot{};
tapeout::Register<tapeout_test::ReverseThree> reverse{};
tapeout::Register<tapeout::RuntimeConstantF64> constant{};
int main() { return tapeout::dump_registry(std::cout, std::cerr); }
""",
        )
    )


@pytest.fixture(scope="module")
def m(tmp_path_factory: pytest.TempPathFactory, registry: RegistrySpec) -> ModuleType:
    return generate_and_load(tmp_path_factory.mktemp("mapped_nodes"), registry)


def tensor(g: Graph, name: str, *shape: int) -> TensorSpec:
    g.declare_tensor_external(name, "F64", shape)
    return TensorSpec(ExternalRef(name), shape)


def add(g: Graph, a: TensorSpec, b: TensorSpec | ExternalRef) -> TensorSpec:
    call = NodeCall(
        "Add",
        map_shape=a.shape,
        tensor_inputs=(("a", a), ("b", b)) if isinstance(b, TensorSpec) else (("a", a),),
        inputs=(("b", b),) if isinstance(b, ExternalRef) else (),
    )
    return TensorSpec(OutputRef(g.add_node(call), "output"), a.shape)


@pytest.fixture(scope="module")
def mapped_expr_board(
    tmp_path_factory: pytest.TempPathFactory, registry: RegistrySpec, m: ModuleType
) -> Server:
    def partial_signal(
        a: Scalar, off: Scalar
    ) -> tuple[Scalar, Scalar, Scalar]:
        s = m.Add(a=a, b=off)
        pair = m.Interleaved(input=s)
        return m.Add(a=pair.doubled, b=s), pair.negated, s

    def broadcast_signal(a: Scalar, b: Scalar, c: Scalar) -> Scalar:
        first = m.Add(a=a, b=a)
        column = m.Add(a=b, b=b)
        result: Scalar = m.Add(a=m.Add(a=first, b=column), b=c)
        return result

    def combine(a: Scalar, b: Scalar) -> Scalar:
        result: Scalar = m.Add(a=m.Add(a=a, b=a), b=b)
        return result

    with Graph() as g:
        # 1. Partial updates and escaping outputs
        x = m.F64.external_tensor("x", (3,))
        triple, negative, s = map_expr(partial_signal, x, m.F64.external("offset"))
        g.add_output("triple", triple)
        g.add_output("negative", negative)
        g.add_output("reverse", m.ReverseThree(x=negative))
        g.add_output("ends", Tensor.from_1d([s[2], s[0]]))
        tick = m.Unit.external("tick")
        g.add_trigger_group("sample", [tick])
        g.add_output("middle", m.EventLogger(log=s[1].trigger_like(tick)))

        # 2. Next to the same operator
        nx = m.F64.external_tensor("nx", (3,))
        ny = m.ReverseThree(x=m.Add.map(a=nx, b=nx))
        g.add_output("ntotal", map_expr(combine, nx, ny))

        # 3. Broadcast and transpose reads
        bx = m.F64.external_tensor("bx", (2, 3))
        by = m.F64.external_tensor("by", (2, 1))
        bz = m.F64.external_tensor("bz", (3, 2))
        g.add_output("bsignal", map_expr(broadcast_signal, bx, by, bz.T))

        # 4. Two independent results
        px = m.F64.external_tensor("px", (3,))
        py = m.F64.external_tensor("py", (3,))
        p, q = map_expr(lambda a, b: (m.Add(a=a, b=a), m.Add(a=b, b=b)), px, py)
        g.add_output("q", q)
        g.add_output("pulse", m.Pulse(input=p[0]))
        g.add_trigger_group("only_py", [py])

    files = compile_board(g, registry)
    assert compile_board(load_graph_json(g.to_json()), registry) == files
    return build_server(tmp_path_factory.mktemp("mapped_expr"), files)


def test_map_expr_rejects_state_without_adding_nodes(m: ModuleType) -> None:
    def stateful(a: Scalar) -> Scalar:
        result: Scalar = m.CountComputes(x=m.Add(a=a, b=a))
        return result

    with Graph() as g:
        x = m.F64.external_tensor("x", (3,))
        with pytest.raises(TypeError, match=r"map_expr\(.*\).*CountComputes keeps state"):
            map_expr(stateful, x)
        assert g.node_count == 0


def test_map_expr_keeps_only_scalar_temporaries(
    tmp_path: Path, registry: RegistrySpec, m: ModuleType
) -> None:
    def signal(a: Scalar, b: Scalar) -> Scalar:
        result: Scalar = m.Add(a=m.Add(a=a, b=b), b=m.Add(a=b, b=b))
        return result

    with Graph() as g:
        x = m.F64.external_tensor("x", (4096,))
        y = m.F64.external_tensor("y", (4096,))
        g.add_output("signal", map_expr(signal, x, y))
    run(
        tmp_path,
        """
        Host h(lookup("board"));
        assert(h.api.scratch_bytes == (slow_groups ? 2 * sizeof(double) : 0));
        assert(h.api.board_bytes < 4 * 4096 * sizeof(double));
        write(h, "x", 4096);
        write(h, "y", 4096, 10);
        h.run();
        auto out = static_cast<const double*>(h.output("signal").data);
        for (int i = 0; i < 4096; ++i) assert(out[i] == 4 * i + 31);
        """,
        board=compile_board(g, registry, shared=False),
    )


def test_map_expr_partial_updates_and_escaping_outputs(mapped_expr_board: Server) -> None:
    with mapped_expr_board.start("[]") as board:
        board.set(x=[1, 4, 7], offset=2)
        board.call()
        assert board.get("triple") == [9, 18, 27]
        assert board.get("negative") == [-3, -6, -9]
        board.set(x=[4, 5, 1])
        board.call()
        assert board.get("reverse") == [-3, -7, -6]
        board.set(offset=-1)
        board.call()
        assert board.get("triple") == [9, 12, 0]
        assert board.get("ends") == [0, 3]
        board.set(tick=None)
        board.call("sample")
        assert board.get("middle") == 4


def test_map_expr_does_not_repeat_an_unrelated_pulse(mapped_expr_board: Server) -> None:
    with mapped_expr_board.start("[]") as board:
        board.set(px=[1, 2, 3], py=[4, 5, 6])
        board.call(cleanup=False)
        fired = [board.event("pulse")[1]]
        board.cleanup()
        for i, group in enumerate(("only_py", None), 1):
            board.set(py=[i, 2, 3])
            board.call(group, cleanup=False)
            assert board.get("q") == [2 * i, 4, 6]
            fired.append(board.event("pulse")[1])
            board.cleanup()
        assert fired == [True, False, False]


def test_map_expr_reader_events_match_separate_maps(registry: RegistrySpec, m: ModuleType) -> None:
    def events(seed: int, fused: bool) -> dict[tuple[str, Method | Copy], EventId | None]:
        rng = random.Random(seed)

        def pair[E: Scalar](a: Tensor1D[E], b: Tensor1D[E]) -> tuple[Tensor1D[E], ...]:
            add = m.Add if fused else m.Add.map
            chained = rng.choice((True, False))

            def compute[T: Scalar | Tensor1D[Scalar]](x: T, y: T) -> tuple[T, T]:
                first = add(a=x, b=x)
                return first, add(a=first if chained else y, b=y)

            return map_expr(compute, a, b) if fused else compute(a, b)

        with Graph() as g:
            inputs = [m.F64.external_tensor(name, (3,)) for name in ("x", "y", "z")]
            for mask in range(1, 7):
                g.add_trigger_group(f"g{mask}", [x for i, x in enumerate(inputs) if mask >> i & 1])
            x, y, z = rng.sample(inputs, 3)
            p, q = pair(x, y)
            r, s = pair(rng.choice((p, q)), z)
            inside = g.snapshot_node_ids()
            values = [p, q, r, s, m.Add.map(a=p, b=q)]
            for i in range(5):
                a, b = rng.sample(values, 2)
                values.append(m.Add.map(a=a, b=b))
                g.add_output(f"sum{i}", values[-1])
            g.add_output("both", values[4])
            g.add_output("count", m.CountComputes(x=m.ScratchCount(x=r[0])))
            g.add_output("sample", m.EventLogger(log=s[1].trigger_like(m.Pulse(input=q[0]))))
            gathered = Tensor.from_1d([p[2], p[0], p[1]])
            g.add_output("reverse", m.ReverseThree(x=gathered))

        board = lower_board(g, registry)
        result: dict[tuple[str, Method | Copy], EventId | None] = {}

        def visit(group: str, items: tuple[ExecutionItem, ...], event: EventId | None) -> None:
            for item in items:
                if isinstance(item, ExecutionFrame):
                    visit(group, item.items, item.event_id)
                elif isinstance(item, NodeItem):
                    op = board.calls[item.node_id]
                    if isinstance(op, Copy) or isinstance(op, Method) and op.instance not in inside:
                        result[group, op] = event

        for name, entry in board.entries.items():
            visit(name, entry.plan.root, None)
        return result

    for seed in range(12):
        assert events(seed, True) == events(seed, False), seed


def test_map_expr_next_to_the_same_operator(mapped_expr_board: Server) -> None:
    with mapped_expr_board.start("[]") as board:
        board.set(nx=[1, 5, 7])
        board.call()
        assert board.get("ntotal") == [16, 20, 16]


def test_map_expr_later_reads_broadcast_and_transpose(mapped_expr_board: Server) -> None:
    with mapped_expr_board.start("[]") as board:
        board.set(bx=[1, 2, 3, 4, 5, 6], by=[10, 20], bz=[1, 2, 3, 4, 5, 6])
        board.call()
        assert board.get("bsignal") == [23, 48, 28, 53, 33, 58]
        board.set(by=[0, 1])
        board.call()
        assert board.get("bsignal") == [3, 10, 8, 15, 13, 20]


def test_map_expr_rejects_indexed_feedback(registry: RegistrySpec, m: ModuleType) -> None:
    with Graph() as g:
        x = m.F64.external_tensor("x", (3,))
        doubled = m.Add.map(a=x, b=x)
        g.add_output("total", m.Add.map(a=doubled, b=doubled[2]))
    wire = json.loads(g.to_json())
    for node in wire["nodes"]:
        if node["kind"] == "NodeCall":
            node["map_expr"] = 0
    with pytest.raises(ValueError, match="fused call .* must read all of .* in order"):
        lower_board(load_graph_json(json.dumps(wire)), registry)


@pytest.fixture(scope="module")
def counters(tmp_path_factory: pytest.TempPathFactory, registry: RegistrySpec) -> Server:
    g = Graph()
    x = tensor(g, "x", 3)
    g.declare_scalar_external("tick", "Unit")
    g.declare_scalar_external("reset", "Unit")
    tick = ExternalRef("tick")
    reset = EventTensorSpec(EventRef(ExternalRef("reset"), x.ref), x.shape)
    count = g.add_node(
        NodeCall(
            "Counter",
            map_shape=x.shape,
            params=0.0,
            events=(("trigger", EventRef(tick, tick)),),
            tensor_events=(("new_value", reset),),
        )
    )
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


def _add_bias_subgraph(g: Graph) -> TensorSpec:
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
    return y


def bias_graph() -> Graph:
    g = Graph()
    _add_bias_subgraph(g)
    return g


@pytest.fixture(scope="module")
def mapped_ir_board(
    tmp_path_factory: pytest.TempPathFactory, registry: RegistrySpec
) -> PreparedServer:
    g = Graph()

    # 1. Shared scalar preserves per-element validity
    g.declare_scalar_external("soffset", "F64")
    sy = add(g, tensor(g, "sx", 3), ExternalRef("soffset"))
    g.add_output_ref("sy", sy.ref, type_name="F64", shape=sy.shape)

    # 2. Scalar event samples tensor with shared scale
    ex = tensor(g, "ex", 2)
    g.declare_scalar_external("etick", "F64")
    etick = ExternalRef("etick")
    samples = g.add_node(
        NodeCall(
            "SampleSum",
            map_shape=ex.shape,
            nttp_args=(("scale", StructuralScalar("u64", 3)),),
            events=(("tick", EventRef(etick, etick)),),
            tensor_inputs=(("x", ex),),
        )
    )
    g.add_output_ref("esum", OutputRef(samples, "total"), type_name="F64", shape=ex.shape)

    # 3. InitBias per-element init
    _add_bias_subgraph(g)

    # 4. Two outputs feed export and ordinary tensor node
    ix = tensor(g, "ix", 3)
    pair = g.add_node(NodeCall("Interleaved", tensor_inputs=(("input", ix),), map_shape=ix.shape))
    doubled = TensorSpec(OutputRef(pair, "doubled"), ix.shape)
    rev = g.add_node(NodeCall("ReverseThree", tensor_inputs=(("x", doubled),)))
    g.add_output_ref("inegative", OutputRef(pair, "negated"), type_name="F64", shape=ix.shape)
    g.add_output_ref("ireverse", OutputRef(rev, "out"), type_name="F64", shape=ix.shape)

    # 5. Matrix and column follow column-major positions
    mx, my = tensor(g, "mx", 2, 3), tensor(g, "my", 2, 3)
    matrix = add(g, mx, my)
    middle = g.add_node(TensorSlice(mx, (DimRange(0, 2), DimIndex(1)), (2,), "F64"))
    column = add(g, TensorSpec(OutputRef(middle, "value"), (2,)), tensor(g, "mz", 2))
    g.add_output_ref("matrix", matrix.ref, type_name="F64", shape=matrix.shape)
    g.add_output_ref("column", column.ref, type_name="F64", shape=column.shape)

    # 6. Indexed result feeds scalar and gather
    rx = tensor(g, "rx", 3)
    ry = add(g, rx, rx)
    first, last = (OutputRef(g.add_node(TensorIndex(ry, (i,), "F64")), "element") for i in (0, 2))
    total = g.add_node(NodeCall("Add", inputs=(("a", last), ("b", first))))
    gathered = g.add_node(TensorGather((last, first, last), (3,), "F64"))
    g.add_output_ref("rsum", OutputRef(total, "output"), type_name="F64")
    g.add_output_ref("rgather", OutputRef(gathered, "value"), type_name="F64", shape=(3,))

    # 7. One gather update runs compute for every element
    g.declare_scalar_external("cx", "F64")
    g.declare_scalar_external("cy", "F64")
    cg = g.add_node(TensorGather((ExternalRef("cx"), ExternalRef("cy")), (2,), "F64"))
    cpair = TensorSpec(OutputRef(cg, "value"), (2,))
    counts = g.add_node(NodeCall("CountComputes", map_shape=(2,), tensor_inputs=(("x", cpair),)))
    g.add_output_ref("calls", OutputRef(counts, "count"), type_name="F64", shape=(2,))

    # 8. Mapped add reads row, transpose, and step
    vx = tensor(g, "vx", 3, 4)
    for name, view in (
        ("vrow", TensorSlice(vx, (DimIndex(1), DimRange(0, 4)), (4,), "F64")),
        ("vtranspose", TensorTranspose(vx, (1, 0), (4, 3), "F64")),
        ("vstep", TensorSlice(vx, (DimRange(0, 3), DimRange(0, 4, 2)), (3, 2), "F64")),
    ):
        va = TensorSpec(OutputRef(g.add_node(view), "value"), view.output_shape)
        vy = add(g, va, va)
        g.add_output_ref(name, vy.ref, type_name="F64", shape=vy.shape)

    server = build_server(tmp_path_factory.mktemp("mapped_ir"), compile_board(g, registry))
    return PreparedServer(server, export_params_json(g))


def test_shared_scalar_preserves_per_element_validity(mapped_ir_board: PreparedServer) -> None:
    with mapped_ir_board.start() as board:
        board.set(soffset=2, sx=[1, None, 6])
        board.call()
        assert board.get("sy") == [3, None, 8]


def test_scalar_event_samples_tensor_with_shared_scale(mapped_ir_board: PreparedServer) -> None:
    with mapped_ir_board.start() as board:
        board.set(ex=[1, 4], etick=2)
        board.call()
        assert board.get("esum") == [5, 14]
        board.set(ex=[5, 1])
        board.call()
        assert board.get("esum") == [5, 14]
        board.set(etick=1)
        board.call()
        assert board.get("esum") == [21, 18]


def test_each_init_reads_writes_and_keeps_its_own_element(
    mapped_ir_board: PreparedServer,
) -> None:
    with mapped_ir_board.start() as board:
        assert board.get("initial") == [3, 4, 6, 8]
        assert board.get("computed") == [4, 6, 10, 14]


def test_immovable_states_destroy_only_completed_elements_in_reverse(
    tmp_path: Path, registry: RegistrySpec
) -> None:
    g = bias_graph()
    computed = TensorSpec(data_of(g.outputs["computed"].ref), (4,))
    last = g.add_node(TensorIndex(computed, (3,), "F64"))
    after = g.add_node(NodeCall("InitBias", inputs=(("x", OutputRef(last, "element")),)))
    g.add_output_ref("after", OutputRef(after, "out"), type_name="F64")
    compile_cpp(
        tmp_path,
        """\
#include <host.hpp>
#include <nodes/mapped.hpp>
int main() {
    using tapeout_test::InitBias;
    const auto& board = lookup("board");
    auto params = R"("""
        + export_params_json(g)
        + """)";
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
""",
        board=compile_board(g, registry, shared=False),
    )


def test_two_outputs_feed_export_and_ordinary_tensor_node(
    mapped_ir_board: PreparedServer,
) -> None:
    with mapped_ir_board.start() as board:
        board.set(ix=[1, 4, 7])
        board.call()
        assert board.get("inegative") == [-1, -4, -7]
        assert board.get("ireverse") == [14, 8, 2]


def test_matrix_and_column_follow_column_major_positions(
    mapped_ir_board: PreparedServer,
) -> None:
    with mapped_ir_board.start() as board:
        board.set(mx=[1, 2, 3, 4, 5, 6], my=[9, 6, 3, 0, 8, 7], mz=[10, 20])
        board.call()
        assert board.get("matrix") == [10, 8, 6, 4, 13, 13]
        assert board.get("column") == [13, 24]


def test_mapped_ephemeral_chain_at_local_and_scratch_sizes(
    tmp_path: Path, registry: RegistrySpec
) -> None:
    boards: dict[str, dict[str, str]] = {}
    for n in (64, 65):
        g = Graph()
        x = tensor(g, "x", n)
        y = add(g, add(g, x, x), x)
        g.add_output_ref("y", y.ref, type_name="F64", shape=y.shape)
        boards[f"b{n}"] = compile_board(g, registry, name=f"b{n}", shared=False)
    run(
        tmp_path,
        """
        for (auto [name, n] : {std::pair{"b64", 64}, std::pair{"b65", 65}}) {
            Host h(lookup(name));
            struct alignas(32) Scratch65 { double data[65]; };
            auto small = slow_groups ? 64 * sizeof(double) : 0;
            assert(h.api.scratch_bytes == (n <= 64 ? small : sizeof(Scratch65)));
            write(h, "x", n);
            h.run();
            auto y = static_cast<const double*>(h.output("y").data);
            for (int i = 0; i < n; ++i) assert(y[i] == 3 * (i + 1));
        }
        """,
        **boards,
    )


def test_indexed_result_feeds_scalar_and_gather(mapped_ir_board: PreparedServer) -> None:
    with mapped_ir_board.start() as board:
        board.set(rx=[5, 2, 4])
        board.call()
        assert board.get("rsum") == 18
        assert board.get("rgather") == [8, 10, 8]


def test_mapped_json_round_trip_emits_the_same_board(registry: RegistrySpec) -> None:
    g = bias_graph()
    wire = g.to_json()
    assert [n["map_shape"] for n in json.loads(wire)["nodes"] if "map_shape" in n] == [[4]]
    assert compile_board(load_graph_json(wire), registry) == compile_board(g, registry)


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
    mapped_ir_board: PreparedServer,
) -> None:
    with mapped_ir_board.start() as board:
        assert board.get("calls") == [1, 1]
        board.set(cx=9)
        board.call()
        assert board.get("calls") == [2, 2]


def test_mapped_add_reads_row_transpose_and_step(mapped_ir_board: PreparedServer) -> None:
    with mapped_ir_board.start() as board:
        for start in (1, 20):
            board.set(vx=list(range(start, start + 12)))
            board.call()
            assert board.get("vrow") == [2 * (start + i) for i in (1, 4, 7, 10)]
            assert board.get("vtranspose") == [
                2 * (start + i) for i in (0, 3, 6, 9, 1, 4, 7, 10, 2, 5, 8, 11)
            ]
            assert board.get("vstep") == [2 * (start + i) for i in (0, 1, 2, 6, 7, 8)]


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
