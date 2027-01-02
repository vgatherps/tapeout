"""Scalar and tensor lists from registration through Python and the native board."""

import json
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from types import GenericAlias, ModuleType
from typing import get_type_hints, overload

import pytest

from tapeout import Graph, NodeCall, Scalar
from tapeout.compile import compile_board, export_params_json, lower_board
from tapeout.emit import Ref, emit_board
from tapeout.ir.refs import EventRef, ExternalRef
from tapeout.prep import GraphValidationError, load_graph_json
from tapeout.registry import RegistrySpec, load_registry_schema
from tapeout.types import Tensor
from tests.emit import (
    _CPP,
    _compile_init_expect_failure,
    _compile_init_expect_success,
    compile_cpp,
    dump_registry,
)
from tests.emit._generated import generate_and_load, load_generated_module
from tests.emit.server import PreparedServer, Server, build_server


@pytest.fixture(scope="module")
def registry(tmp_path_factory: pytest.TempPathFactory) -> RegistrySpec:
    path = dump_registry(
        tmp_path_factory.mktemp("list_registry"),
        """\
#include <nodes/basic.hpp>
#include <nodes/lists.hpp>
#include <tapeout/constant.hpp>
#include <tapeout/registry.hpp>
#include <iostream>

tapeout::Register<tapeout_test::ListSum> sum{};
tapeout::Register<tapeout_test::PairSum> pair{};
tapeout::Register<tapeout_test::FirstPrice> price{};
tapeout::RegisterFamily<tapeout_test::ListSize> size{};
tapeout::RegisterFamily<tapeout_test::Changes> changes{};
tapeout::RegisterFamily<tapeout_test::PortfolioVariance> variance{};
tapeout::Register<tapeout_test::ConcatTensors> concat{};
tapeout::RegisterFamily<tapeout_test::StackTensors> stack{};
tapeout::Register<tapeout_test::SumTensors> sum_tensors{};
tapeout::Register<tapeout_test::InitialTensorSum> initial{};
tapeout::Register<tapeout_test::SumLevelSizes> levels{};
tapeout::Register<tapeout_test::LastCorners> corners{};
tapeout::Register<tapeout_test::ShiftValues> shift{};
tapeout::Register<tapeout_test::Add> add{};
tapeout::Register<tapeout_test::MidPrice> mid{};
tapeout::RegisterFamily<tapeout::ConstantF64> constant{};
tapeout::Register<tapeout::RuntimeConstantF64> runtime{};
tapeout::Register<tapeout::RuntimeConstantF32> single{};

int main() { return tapeout::dump_registry(std::cout, std::cerr); }
""",
        node_source=_CPP / "tests/nodes/lists.cpp",
    )
    return load_registry_schema(path)


@pytest.fixture(scope="module")
def m(registry: RegistrySpec, tmp_path_factory: pytest.TempPathFactory) -> ModuleType:
    directory = tmp_path_factory.mktemp("lists")
    shapes = directory / "list_shapes.py"
    shapes.write_text('''\
def concat(inputs, params):
    assert isinstance(inputs["tensors"], tuple)
    return (sum(n for (n,) in inputs["tensors"]),)

def count(inputs, params):
    n = len(inputs["values"])
    assert inputs == {"values": ((),) * n}
    return (n,)
''')
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(sys.modules, shapes.stem, load_generated_module(shapes))
        module = generate_and_load(directory, registry, name="list_nodes")
    shapes.unlink()
    return module


def test_list_of_external_element_field_duplicate_and_struct_slice(
    tmp_path: Path, registry: RegistrySpec, m: ModuleType
) -> None:
    with Graph() as scalar_g:
        a = m.F64.external("a")
        x = m.F64.external_tensor("x", (3,))
        book = m.Level.external("book")
        scalar_g.add_output("total", m.ListSum(values=[a, x[1], book.price, a]))
        ladder = m.Level.external_tensor("ladder", (2,))
        scalar_g.add_output("size", m.ListSum(values=[ladder[1].size]))

    with Graph() as struct_g:
        sbook = m.Level.external_tensor("book", (4,))
        struct_g.add_output("size", m.SumLevelSizes([sbook[2:]]))

    compile_cpp(
        tmp_path,
        """\
#include <host.hpp>
#include <nodes/lists.cpp>
int main() {
    {
        Host h(lookup("scalar_list"));
        auto a = h.input("a"), x = h.input("x"), book = h.input("book");
        *static_cast<double*>(a.data) = 1;
        auto* v = static_cast<double*>(x.data);
        v[0] = 5; v[1] = 2; v[2] = 7;
        *static_cast<tapeout_test::Level*>(book.data) = {3, 10};
        auto ladder = h.input("ladder");
        static_cast<tapeout_test::Level*>(ladder.data)[1] = {42, 8};
        a.mark(); x.mark(); book.mark(); ladder.mark(); h.run();
        assert(value(h.output("total")) == 7);
        assert(value(h.output("size")) == 8);
    }
    {
        Host h(lookup("struct_slice"));
        auto book = h.input("book");
        auto* levels = static_cast<tapeout_test::Level*>(book.data);
        levels[1] = {101, 5};
        levels[2] = {102, 7};
        levels[3] = {103, 11};
        book.mark();
        h.run();
        assert(value(h.output("size")) == 18);
    }
}
""",
        scalar_list=compile_board(scalar_g, registry, name="scalar_list", shared=False),
        struct_slice=compile_board(struct_g, registry, name="struct_slice", shared=False),
    )


@pytest.fixture(scope="module")
def sums(
    m: ModuleType, registry: RegistrySpec, tmp_path_factory: pytest.TempPathFactory
) -> PreparedServer:
    with Graph() as g:
        a = m.F64.external("a")
        b = m.F64.external("b")
        empty = m.ListSum(values=[])
        g.add_output("empty", empty)
        g.add_output("length", m.ListSize(values=[]))
        g.add_output("three", m.ListSum(values=(a, b, a)))
        g.add_output("five", m.ListSum(values=[a, a, a, b, b]))
        g.add_output("plus_empty", m.Add(a=a, b=empty))
        g.add_trigger_group("prices", [a])

        weights = list(m.F64.external_tensor("weights", (2,)))
        cov = m.F64.external_tensor("cov", (2, 2))
        g.add_output("variance", m.PortfolioVariance(weights=weights, cov=cov))

        pair_values = [m.RuntimeConstantF64(3.0), m.ConstantF64(4.0)]
        g.add_output("pair_total", m.PairSum(values=pair_values, tick=m.F64.external("ptick")))

    saved = load_graph_json(g.to_json())
    server = build_server(
        tmp_path_factory.mktemp("sums"),
        compile_board(saved, registry, require_contracts=True),
        node_source=_CPP / "tests/nodes/lists.cpp",
    )
    return PreparedServer(server, export_params_json(saved))


def test_one_out_of_line_sum_handles_three_five_and_zero(sums: PreparedServer) -> None:
    with sums.start() as board:
        board.set(a=2, b=7)
        board.call()
        assert board.get("three") == 11
        assert board.get("five") == 20
        assert board.get("empty") == 0
        assert board.get("length") == 0


def test_saved_lists_ready_before_first_named_update(sums: PreparedServer) -> None:
    with sums.start() as board:
        board.set(a=4)
        board.call("prices")
        assert board.get("plus_empty") == 4
        assert board.get("three") == 8


def test_list_sum_skips_invalid_members_including_all_invalid(sums: PreparedServer) -> None:
    with sums.start() as board:
        board.set(b=4)
        board.call()
        assert board.get("three") == 4
        board.set(b=None)
        board.call()
        assert board.get("three") == 0


def test_portfolio_variance_with_list_and_identity_matrix(sums: PreparedServer) -> None:
    with sums.start() as board:
        board.set(weights=[1, 2], cov=[1, 0, 0, 1])
        board.call()
        assert board.get("variance") == 5


def test_init_and_event_share_ready_list(sums: PreparedServer) -> None:
    with sums.start() as board:
        assert board.get("pair_total") == 7
        board.set(ptick=2)
        board.call()
        assert board.get("pair_total") == 9


@pytest.fixture(scope="module")
def changes(
    m: ModuleType, registry: RegistrySpec, tmp_path_factory: pytest.TempPathFactory
) -> Server:
    with Graph() as g:
        a = m.F64.external("a")
        b = m.F64.external("b")
        tick = m.F64.external("tick")
        delta = m.Changes(values=[m.Add(a=a, b=b), b], tick=tick)
        g.add_output("delta", delta)
    return build_server(tmp_path_factory.mktemp("changes"), compile_board(g, registry))


def test_changes_infers_length_and_keeps_each_members_history(changes: Server) -> None:
    with changes.start() as board:
        board.set(a=1, b=4, tick=1)
        board.call()
        assert board.get("delta") == [5, 4]
        board.set(b=2, tick=1)
        board.call()
        assert board.get("delta") == [-2, -2]
        board.set(a=7, tick=1)
        board.call()
        assert board.get("delta") == [6, 0]


def test_list_producer_precedes_event_but_cannot_trigger_it(changes: Server) -> None:
    with changes.start() as board:
        board.set(a=1, b=3)
        board.call()
        assert board.get("delta") == [None, None]
        board.set(a=10, tick=1)
        board.call()
        assert board.get("delta") == [13, 3]


def test_list_reads_const_gather_and_ephemeral(
    tmp_path: Path, registry: RegistrySpec, m: ModuleType
) -> None:
    with Graph() as g:
        x = m.F64.external("x")
        c = m.ConstantF64(3.0)
        nested = m.Add(a=x, b=c)
        temporary = m.Add(a=x, b=x)
        g.add_output("buffer", Tensor.from_1d([x, nested]))
        g.add_output("total", m.ListSum([nested, temporary, c]))
        g.add_trigger_group("prices", [x])
    spec = lower_board(g, registry)
    assert nested.ref in spec.in_place
    compile_cpp(
        tmp_path,
        """\
#include <host.hpp>
#include <nodes/lists.cpp>
int main() {
    for (auto name : {"reused", "dedicated"}) {
        Host h(lookup(name));
        assert(value(h.output("total")) == 3);
        auto x = h.input("x");
        *static_cast<double*>(x.data) = 2;
        x.mark();
        h.run("prices");
        assert(value(h.output("total")) == 12);
        *static_cast<double*>(x.data) = 5;
        x.mark();
        h.run();
        assert(value(h.output("total")) == 21);
    }
}
""",
        reused=emit_board(registry, spec, name="reused", reuse=True, shared=False),
        dedicated=emit_board(registry, spec, name="dedicated", reuse=False, shared=False),
    )


def test_init_names_member_without_initializing_writer(
    registry: RegistrySpec, m: ModuleType
) -> None:
    with Graph() as g:
        a = m.F64.external("a")
        g.add_output("total", m.PairSum(values=[a, m.Add(a=a, b=a)], tick=a))
    with pytest.raises(ValueError, match=r"values\[1\].*without an initializing writer"):
        lower_board(g, registry)


def test_wrong_member_type_and_graph_leave_graph_unchanged(m: ModuleType) -> None:
    other = m.F64.external("other", graph=Graph())
    with Graph() as g:
        a = m.F64.external("a")
        single = m.F32.external("single")
        before = g.to_json()
        with pytest.raises(TypeError, match=r"values\[1\].*F64"):
            m.ListSum([a, single])
        with pytest.raises(ValueError, match=r"values\[1\].*Graph"):
            m.ListSum([a, other])
        assert g.to_json() == before


type _Slice = slice[int | None, int | None, int | None]


def test_lazy_sequence_creates_each_runtime_parameter_once(m: ModuleType) -> None:
    class LazyValues(Sequence[Scalar]):
        def __len__(self) -> int:
            return 2

        @overload
        def __getitem__(self, index: int) -> Scalar: ...

        @overload
        def __getitem__(self, index: _Slice) -> Sequence[Scalar]: ...

        def __getitem__(self, index: int | _Slice) -> Scalar | Sequence[Scalar]:
            values = [3.0, 7.0]
            if isinstance(index, slice):
                return [m.RuntimeConstantF64(v) for v in values[index]]
            value: Scalar = m.RuntimeConstantF64(values[index])
            return value

    with Graph() as g:
        g.add_output("size", m.ListSize(LazyValues()))
    assert [p["value"] for p in json.loads(export_params_json(g))] == [3.0, 7.0]


@pytest.mark.parametrize("port", ["tick", "values"])
def test_board_distinguishes_single_and_list_inputs(
    m: ModuleType, registry: RegistrySpec, port: str
) -> None:
    with Graph() as g:
        a = m.F64.external("a")
        g.add_output("delta", m.Changes(values=[a], tick=a))
    spec = lower_board(g, registry)
    ((i, instance),) = spec.instances.items()
    ref = Ref(ExternalRef("a"))
    reads = {**instance.reads, port: (ref,) if port == "tick" else ref}
    with pytest.raises(ValueError, match=rf"input {i}:{port} expects"):
        emit_board(registry, replace(spec, instances={i: replace(instance, reads=reads)}))


def test_sequence_argument_and_empty_list_graph_inference(m: ModuleType) -> None:
    assert get_type_hints(m.ListSum)["values"] == GenericAlias(Sequence, (m.F64,))
    with pytest.raises(RuntimeError, match="no Graph"):
        m.ListSum([])
    g = Graph()
    assert m.ListSum([], graph=g).graph is g
    assert m.ListSum((m.F64.external("a", graph=g),)).graph is g
    a = m.F64.external("b", graph=g)
    with Graph() as active:
        assert m.ListSum([]).graph is active
        with pytest.raises(ValueError, match="ambient"):
            m.Add(a=a, b=a)
        with pytest.raises(ValueError, match="ambient"):
            m.ListSum([a])
        with pytest.raises(ValueError, match="explicit `graph` does not match"):
            m.ListSum([a], graph=active)


def test_list_rejects_non_sequences_and_only_suggests_list_for_vectors(m: ModuleType) -> None:
    with Graph() as g:
        a = m.F64.external("a")
        vector = m.F64.external_tensor("x", (2,))
        matrix = m.F64.external_tensor("m", (2, 2))
        before = g.to_json()
        with pytest.raises(TypeError, match=r"list\(x\)"):
            m.ListSum(vector)
        for bad in (matrix, "", b"", a, iter([a])):
            with pytest.raises(TypeError, match="values") as err:
                m.ListSum(bad)
            assert "list(x)" not in str(err.value)
        assert g.to_json() == before


def test_literal_and_conflicting_lengths_rejected_before_graph_change(m: ModuleType) -> None:
    with Graph() as g:
        a = m.F64.external("a")
        matrix = m.F64.external_tensor("m", (2, 2))
        before = g.to_json()
        with pytest.raises(ValueError, match="values.*length 2"):
            m.PairSum(values=[a], tick=a)
        with pytest.raises(ValueError, match="conflicting bindings.*'n'"):
            m.PortfolioVariance(weights=[a], cov=matrix)
        assert g.to_json() == before


def test_saved_graph_checks_list_length(registry: RegistrySpec) -> None:
    g = Graph()
    g.declare_scalar_external("a", "F64")
    a = ExternalRef("a")
    g.add_node(
        NodeCall(
            "PairSum",
            aggregate_inputs=(("values", (a,)),),
            events=(("tick", EventRef(a, a)),),
        )
    )
    with pytest.raises(GraphValidationError, match="values.*length 2"):
        lower_board(load_graph_json(g.to_json()), registry)


@pytest.mark.parametrize("changed", ['In<double, "values">', 'ListIn<double, "values", 3>'])
def test_list_signature_rejects_stale_kind_or_count(
    tmp_path: Path, registry: RegistrySpec, m: ModuleType, changed: str
) -> None:
    with Graph() as g:
        a = m.F64.external("a")
        g.add_output("sum", m.ListSum([a, a]))
    header = tmp_path / "nodes/lists.hpp"
    header.parent.mkdir()
    original = (_CPP / "tests/nodes/lists.hpp").read_text()
    header.write_text(original.replace('ListIn<double, "values">', changed))
    error = _compile_init_expect_failure(tmp_path, compile_board(g, registry))
    assert "method port types/names do not match" in error


def test_list_field_rejects_derived_cpp_type(
    tmp_path: Path, registry: RegistrySpec, m: ModuleType
) -> None:
    with Graph() as g:
        book = m.BBO.external("book")
        g.add_output("price", m.FirstPrice([book.bid]))
    bundle = compile_board(g, registry)
    _compile_init_expect_success(tmp_path, bundle)
    header = tmp_path / "nodes/structs.hpp"
    header.parent.mkdir()
    original = (_CPP / "tests/nodes/structs.hpp").read_text()
    header.write_text(
        original.replace(
            "    Level bid;",
            """\
    struct Extended : Level { Extended(Level v) : Level(v) {} };
    Extended bid;""",
        )
    )
    assert "projected field BBO.bid type does not match" in _compile_init_expect_failure(
        tmp_path, bundle
    )


@pytest.fixture(scope="module")
def vectors(
    m: ModuleType, registry: RegistrySpec, tmp_path_factory: pytest.TempPathFactory
) -> Server:
    with Graph() as g:
        a = m.F64.external_tensor("a", (2,))
        b = m.F64.external_tensor("b", (3,))
        joined = m.ConcatTensors(tensors=[a, b])
        g.add_output("joined", joined)
        g.add_output("twice", m.Add(a=joined[3], b=joined[3]))
        g.add_output("stack", m.StackTensors(tensors=[a, b[1:]]))
        g.add_output("empty", m.SumTensors([]))
        g.add_output("shifted", m.ShiftValues(values=[a[0], a[1]], by=b[0]))

        matrix = m.F64.external_tensor("m", (2, 2))
        ma, mb = m.F64.external("ma"), m.F64.external("mb")
        gathered = Tensor.from_1d([mb, ma, mb])
        mshifted = m.ShiftValues(values=[mb], by=ma)
        g.add_output("mjoined", m.ConcatTensors([matrix[:, 1], gathered, mshifted]))
        g.add_output("corners", m.LastCorners([matrix[:, :1], matrix]))
        g.add_trigger_group("a_only", [ma])

    # Compiled from saved JSON after list_shapes.py was unlinked in the m fixture.
    saved = load_graph_json(g.to_json())
    return build_server(
        tmp_path_factory.mktemp("vectors"),
        compile_board(saved, registry, require_contracts=True),
    )


def test_join_different_lengths_and_read_element_three(vectors: Server) -> None:
    with vectors.start() as board:
        board.set(a=[1, 2], b=[3, 4, 5])
        board.call()
        assert board.get("joined") == [1, 2, 3, 4, 5]
        assert board.get("twice") == 8


def test_stack_infers_row_count_and_width(vectors: Server) -> None:
    with vectors.start() as board:
        board.set(a=[1, 2], b=[9, 3, 4])
        board.call()
        assert board.get("stack") == [1, 3, 2, 4]


def test_stack_rejects_unequal_lengths(m: ModuleType) -> None:
    with Graph(), pytest.raises(ValueError, match="conflicting bindings.*'k'"):
        m.StackTensors([m.F64.external_tensor("a", (2,)), m.F64.external_tensor("b", (3,))])


def test_stack_rejects_matrix(m: ModuleType) -> None:
    with Graph(), pytest.raises(ValueError, match="expects rank 1"):
        m.StackTensors([m.F64.external_tensor("a", (2, 2))])


def test_sum_of_empty_tensor_list_is_zero(vectors: Server) -> None:
    with vectors.start() as board:
        assert board.get("empty") == 0


def test_join_empty_list_rejects_zero_output_size(m: ModuleType) -> None:
    with Graph(), pytest.raises(ValueError, match=r"positive ints, got \(0,\)"):
        m.ConcatTensors([])


def test_stack_empty_list_leaves_width_unbound(m: ModuleType) -> None:
    with Graph(), pytest.raises(ValueError, match="unbound template parameter.*'k'"):
        m.StackTensors([])


def test_scalar_list_shapes_size_vector_and_omit_single_scalar(vectors: Server) -> None:
    with vectors.start() as board:
        board.set(a=[1, 2], b=[3, 4, 5])
        board.call()
        assert board.get("shifted") == [4, 5]


def test_mix_column_gather_and_ephemeral_tensor(vectors: Server) -> None:
    with vectors.start() as board:
        board.set(m=[1, 2, 3, 4], ma=5, mb=6)
        board.call()
        assert board.get("mjoined") == [3, 4, 6, 5, 6, 11]
        assert board.get("corners") == 6
        board.set(ma=7)
        board.call("a_only")
        assert board.get("mjoined") == [3, 4, 6, 7, 6, 13]


@pytest.mark.parametrize("view", ["row", "step", "transpose"])
def test_non_contiguous_view_names_member(
    m: ModuleType, registry: RegistrySpec, view: str
) -> None:
    with Graph() as g:
        matrix = m.F64.external_tensor("m", (2, 2))
        vector = m.F64.external_tensor("x", (4,))
        if view == "transpose":
            output: Scalar | Tensor[Scalar, tuple[int]] = m.LastCorners([matrix, matrix.T])
            port = "LastCorners.matrices"
        else:
            output = m.ConcatTensors([vector, matrix[0, :] if view == "row" else vector[::2]])
            port = "ConcatTensors.tensors"
        g.add_output("out", output)
    with pytest.raises(ValueError, match=rf"{port}\[1\]: non-contiguous"):
        lower_board(g, registry)


def _expect_stale_size_error(
    tmp_path: Path, bundle: dict[str, str], original_port: str, fixed_port: str
) -> None:
    header = tmp_path / "nodes/lists.hpp"
    header.parent.mkdir()
    original = (_CPP / "tests/nodes/lists.hpp").read_text()
    header.write_text(original.replace(original_port, fixed_port, 1))
    error = _compile_init_expect_failure(tmp_path, bundle)
    assert "tapeout: tensor size in the graph differs from the size this port declares" in error


@pytest.mark.parametrize("lengths", [(3, 2), (2, 3)], ids=["bad-first", "bad-second"])
def test_stale_fixed_header_checks_each_vector(
    tmp_path: Path, m: ModuleType, registry: RegistrySpec, lengths: tuple[int, int]
) -> None:
    with Graph() as g:
        a = m.F64.external_tensor("a", (lengths[0],))
        b = m.F64.external_tensor("b", (lengths[1],))
        g.add_output("joined", m.ConcatTensors([a, b]))
    _expect_stale_size_error(
        tmp_path,
        compile_board(g, registry),
        'ListIn<Vector<double>, "tensors">',
        'ListIn<Vector<double, 2>, "tensors">',
    )


def test_stale_fixed_header_checks_second_matrix_columns(
    tmp_path: Path, m: ModuleType, registry: RegistrySpec
) -> None:
    with Graph() as g:
        a = m.F64.external_tensor("a", (2, 2))
        b = m.F64.external_tensor("b", (2, 3))
        g.add_output("corners", m.LastCorners([a, b]))
    _expect_stale_size_error(
        tmp_path,
        compile_board(g, registry),
        'ListIn<Matrix<double, 2>, "matrices">',
        'ListIn<Matrix<double, 2, 2>, "matrices">',
    )


def test_init_requires_last_selected_element_of_second_gather(
    m: ModuleType, registry: RegistrySpec
) -> None:
    with Graph() as g:
        a, b = m.RuntimeConstantF64(1.0), m.RuntimeConstantF64(2.0)
        first = Tensor.from_1d([a, b])
        late = m.Add(a=a, b=b)
        dense: Tensor[Scalar, tuple[int]] = Tensor(
            m.F64, g, spec=Tensor.from_1d([a, b, late, a]).materialize()
        )
        g.add_output("total", m.InitialTensorSum([first, dense[1:3]]))
    with pytest.raises(ValueError, match=r"tensors\[1\].*without an initializing writer"):
        lower_board(g, registry)


def test_lazy_tensor_sequence_evaluates_each_member_once(m: ModuleType) -> None:
    class LazyVectors(Sequence[Tensor[Scalar, tuple[int]]]):
        def __len__(self) -> int:
            return 2

        @overload
        def __getitem__(self, index: int) -> Tensor[Scalar, tuple[int]]: ...

        @overload
        def __getitem__(self, index: _Slice) -> Sequence[Tensor[Scalar, tuple[int]]]: ...

        def __getitem__(
            self, index: int | _Slice
        ) -> Tensor[Scalar, tuple[int]] | Sequence[Tensor[Scalar, tuple[int]]]:
            values = [2.0, 4.0]
            if isinstance(index, slice):
                return [Tensor.from_1d([m.RuntimeConstantF64(v)]) for v in values[index]]
            return Tensor.from_1d([m.RuntimeConstantF64(values[index])])

    with Graph() as g:
        g.add_output("joined", m.ConcatTensors(LazyVectors()))
    assert [p["value"] for p in json.loads(export_params_json(g))] == [2.0, 4.0]


def test_tensor_list_rejects_wrong_element_and_graph_before_wiring(m: ModuleType) -> None:
    other = m.F64.external_tensor("other", (1,), graph=Graph())
    with Graph() as g:
        a = m.F64.external_tensor("a", (1,))
        wrong = m.F32.external_tensor("wrong", (1,))
        before = g.to_json()
        with pytest.raises(TypeError, match=r"tensors\[1\].*F64"):
            m.ConcatTensors([a, wrong])
        with pytest.raises(ValueError, match=r"tensors\[1\].*Graph"):
            m.ConcatTensors([a, other])
        assert g.to_json() == before
