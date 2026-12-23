"""Scalar lists from registration through Python and the native board."""

import json
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, get_type_hints

import pytest

from tapeout import Graph, NodeCall
from tapeout.codegen import generate_bundle
from tapeout.compile import compile_board, export_params_json, lower_board
from tapeout.emit import Ref, emit_board
from tapeout.ir.refs import EventRef, ExternalRef
from tapeout.prep import GraphValidationError, load_graph_json
from tapeout.registry import RegistrySpec, load_registry_schema
from tapeout.types import Tensor
from tests.compile.test_compile_board import check_transcript
from tests.emit import (
    _CPP,
    _compile_init_expect_failure,
    _compile_init_expect_success,
    compile_cpp,
    dump_registry,
)
from tests.emit.server import Server, build_server
from tests.test_codegen import _import_module_from_path


@pytest.fixture(scope="module")
def registry(tmp_path_factory: pytest.TempPathFactory) -> RegistrySpec:
    path = dump_registry(tmp_path_factory.mktemp("list_registry"), """\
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
tapeout::Register<tapeout_test::Add> add{};
tapeout::Register<tapeout_test::MidPrice> mid{};
tapeout::RegisterFamily<tapeout::ConstantF64> constant{};
tapeout::Register<tapeout::RuntimeConstantF64> runtime{};
tapeout::Register<tapeout::RuntimeConstantF32> single{};

int main() { return tapeout::dump_registry(std::cout, std::cerr); }
""")
    return load_registry_schema(path)


@pytest.fixture(scope="module")
def m(registry: RegistrySpec, tmp_path_factory: pytest.TempPathFactory) -> Any:
    path = tmp_path_factory.mktemp("lists") / "list_nodes.py"
    path.write_text(generate_bundle(registry))
    return _import_module_from_path(path.stem, path)


def test_list_of_external_element_field_and_duplicate(
    tmp_path: Path, registry: RegistrySpec, m: Any
) -> None:
    with Graph() as g:
        a = m.F64.external("a")
        x = m.F64.external_tensor("x", (3,))
        book = m.Level.external("book")
        g.add_output("total", m.ListSum(values=[a, x[1], book.price, a]))
        ladder = m.Level.external_tensor("ladder", (2,))
        g.add_output("size", m.ListSum(values=[ladder[1].size]))
    compile_cpp(tmp_path, """\
#include <host.hpp>
#include <nodes/lists.cpp>
int main() {
    Host h(lookup("board"));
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
""", board=compile_board(g, registry, shared=False))


@pytest.fixture(scope="module")
def sums(m: Any, registry: RegistrySpec, tmp_path_factory: pytest.TempPathFactory) -> Server:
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
    saved = load_graph_json(g.to_json())
    return build_server(
        tmp_path_factory.mktemp("sums"), compile_board(saved, registry, require_contracts=True),
        node_source=_CPP / "tests/nodes/lists.cpp",
    )


def test_one_out_of_line_sum_handles_three_five_and_zero(sums: Server) -> None:
    check_transcript(
        sums,
        ({"cmd": "set_external", "name": "a", "value": 2}, {}),
        ({"cmd": "set_external", "name": "b", "value": 7}, {}),
        ({"cmd": "call"}, {}),
        ({"cmd": "get_output", "name": "three"}, {"data": 11}),
        ({"cmd": "get_output", "name": "five"}, {"data": 20}),
        ({"cmd": "get_output", "name": "empty"}, {"data": 0}),
        ({"cmd": "get_output", "name": "length"}, {"data": 0}),
    )


def test_saved_lists_ready_before_first_named_update(sums: Server) -> None:
    check_transcript(
        sums,
        ({"cmd": "set_external", "name": "a", "value": 4}, {}),
        ({"cmd": "call_group", "name": "prices"}, {}),
        ({"cmd": "get_output", "name": "plus_empty"}, {"data": 4}),
        ({"cmd": "get_output", "name": "three"}, {"data": 8}),
    )


def test_list_sum_skips_invalid_members_including_all_invalid(sums: Server) -> None:
    check_transcript(
        sums,
        ({"cmd": "set_external", "name": "b", "value": 4}, {}),
        ({"cmd": "call"}, {}),
        ({"cmd": "get_output", "name": "three"}, {"data": 4}),
        ({"cmd": "set_external", "name": "b", "value": None}, {}),
        ({"cmd": "call"}, {}),
        ({"cmd": "get_output", "name": "three"}, {"data": 0}),
    )


@pytest.fixture(scope="module")
def changes(m: Any, registry: RegistrySpec, tmp_path_factory: pytest.TempPathFactory) -> Server:
    with Graph() as g:
        a = m.F64.external("a")
        b = m.F64.external("b")
        tick = m.F64.external("tick")
        delta = m.Changes(values=[m.Add(a=a, b=b), b], tick=tick)
        g.add_output("delta", delta)
    return build_server(tmp_path_factory.mktemp("changes"), compile_board(g, registry))


def test_changes_infers_length_and_keeps_each_members_history(changes: Server) -> None:
    tick = {"cmd": "set_external", "name": "tick", "value": 1}
    delta = {"cmd": "get_output", "name": "delta"}
    check_transcript(
        changes,
        ({"cmd": "set_external", "name": "a", "value": 1}, {}),
        ({"cmd": "set_external", "name": "b", "value": 4}, {}),
        (tick, {}), ({"cmd": "call"}, {}), (delta, {"data": [5, 4]}),
        ({"cmd": "set_external", "name": "b", "value": 2}, {}),
        (tick, {}), ({"cmd": "call"}, {}), (delta, {"data": [-2, -2]}),
        ({"cmd": "set_external", "name": "a", "value": 7}, {}),
        (tick, {}), ({"cmd": "call"}, {}), (delta, {"data": [6, 0]}),
    )


def test_list_producer_precedes_event_but_cannot_trigger_it(changes: Server) -> None:
    delta = {"cmd": "get_output", "name": "delta"}
    check_transcript(
        changes,
        ({"cmd": "set_external", "name": "a", "value": 1}, {}),
        ({"cmd": "set_external", "name": "b", "value": 3}, {}),
        ({"cmd": "call"}, {}), (delta, {"data": [None, None]}),
        ({"cmd": "set_external", "name": "a", "value": 10}, {}),
        ({"cmd": "set_external", "name": "tick", "value": 1}, {}),
        ({"cmd": "call"}, {}), (delta, {"data": [13, 3]}),
    )


def test_list_table_with_non_standard_layout_state(
    tmp_path: Path, m: Any, registry: RegistrySpec
) -> None:
    with Graph() as g:
        a = m.F64.external("a")
        g.add_output("delta", m.Changes(values=[a, a], tick=a))
    _compile_init_expect_success(tmp_path, compile_board(g, registry))


@pytest.mark.parametrize("reuse", [True, False])
def test_list_reads_const_gather_and_ephemeral(
    tmp_path: Path, registry: RegistrySpec, m: Any, reuse: bool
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
    run = build_server(
        tmp_path, emit_board(registry, spec, reuse=reuse),
        node_source=_CPP / "tests/nodes/lists.cpp",
    )
    check_transcript(
        run,
        ({"cmd": "get_output", "name": "total"}, {"data": 3}),
        ({"cmd": "set_external", "name": "x", "value": 2}, {}),
        ({"cmd": "call_group", "name": "prices"}, {}),
        ({"cmd": "get_output", "name": "total"}, {"data": 12}),
        ({"cmd": "set_external", "name": "x", "value": 5}, {}),
        ({"cmd": "call"}, {}),
        ({"cmd": "get_output", "name": "total"}, {"data": 21}),
    )


def test_portfolio_variance_with_list_and_identity_matrix(
    tmp_path: Path, registry: RegistrySpec, m: Any
) -> None:
    with Graph() as g:
        weights = list(m.F64.external_tensor("weights", (2,)))
        cov = m.F64.external_tensor("cov", (2, 2))
        g.add_output("variance", m.PortfolioVariance(weights=weights, cov=cov))
    check_transcript(
        build_server(tmp_path, compile_board(g, registry)),
        ({"cmd": "set_external", "name": "weights", "value": [1, 2]}, {}),
        ({"cmd": "set_external", "name": "cov", "value": [1, 0, 0, 1]}, {}),
        ({"cmd": "call"}, {}),
        ({"cmd": "get_output", "name": "variance"}, {"data": 5}),
    )


def test_init_and_event_share_ready_list(tmp_path: Path, registry: RegistrySpec, m: Any) -> None:
    with Graph() as g:
        values = [m.RuntimeConstantF64(3.0), m.ConstantF64(4.0)]
        g.add_output("total", m.PairSum(values=values, tick=m.F64.external("tick")))
    check_transcript(
        build_server(tmp_path, compile_board(g, registry)),
        ({"cmd": "get_output", "name": "total"}, {"data": 7}),
        ({"cmd": "set_external", "name": "tick", "value": 2}, {}),
        ({"cmd": "call"}, {}),
        ({"cmd": "get_output", "name": "total"}, {"data": 9}),
        params=export_params_json(g),
    )


def test_init_names_member_without_initializing_writer(registry: RegistrySpec, m: Any) -> None:
    with Graph() as g:
        a = m.F64.external("a")
        g.add_output("total", m.PairSum(values=[a, m.Add(a=a, b=a)], tick=a))
    with pytest.raises(ValueError, match=r"values\[1\].*without an initializing writer"):
        lower_board(g, registry)


def test_wrong_member_type_and_graph_leave_graph_unchanged(m: Any) -> None:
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


def test_lazy_sequence_creates_each_runtime_parameter_once(m: Any) -> None:
    class LazyValues(Sequence[Any]):
        def __len__(self) -> int:
            return 2

        def __getitem__(self, index: int | slice) -> Any:
            return m.RuntimeConstantF64((3.0, 7.0)[index])

    with Graph() as g:
        g.add_output("size", m.ListSize(LazyValues()))
    assert [p["value"] for p in json.loads(export_params_json(g))] == [3.0, 7.0]


@pytest.mark.parametrize("port", ["tick", "values"])
def test_board_distinguishes_single_and_list_inputs(
    m: Any, registry: RegistrySpec, port: str
) -> None:
    with Graph() as g:
        a = m.F64.external("a")
        g.add_output("delta", m.Changes(values=[a], tick=a))
    spec = lower_board(g, registry)
    (i, instance), = spec.instances.items()
    ref = Ref(ExternalRef("a"))
    reads = {**instance.reads, port: (ref,) if port == "tick" else ref}
    with pytest.raises(ValueError, match=rf"input {i}:{port} expects"):
        emit_board(registry, replace(spec, instances={i: replace(instance, reads=reads)}))


def test_sequence_argument_and_empty_list_graph_inference(m: Any) -> None:
    assert get_type_hints(m.ListSum)["values"] == Sequence[m.F64]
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


def test_list_rejects_non_sequences_and_only_suggests_list_for_vectors(m: Any) -> None:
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


def test_literal_and_conflicting_lengths_rejected_before_graph_change(m: Any) -> None:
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
    g.add_node(NodeCall(
        "PairSum", aggregate_inputs=(("values", (a,)),), events=(("tick", EventRef(a, a)),)
    ))
    with pytest.raises(GraphValidationError, match="values.*length 2"):
        lower_board(load_graph_json(g.to_json()), registry)


@pytest.mark.parametrize("changed", ['In<double, "values">', 'ListIn<double, "values", 3>'])
def test_list_signature_rejects_stale_kind_or_count(
    tmp_path: Path, registry: RegistrySpec, m: Any, changed: str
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
    tmp_path: Path, registry: RegistrySpec, m: Any
) -> None:
    with Graph() as g:
        book = m.BBO.external("book")
        g.add_output("price", m.FirstPrice([book.bid]))
    bundle = compile_board(g, registry)
    _compile_init_expect_success(tmp_path, bundle)
    header = tmp_path / "nodes/structs.hpp"
    header.parent.mkdir()
    original = (_CPP / "tests/nodes/structs.hpp").read_text()
    header.write_text(original.replace("    Level bid;", """\
    struct Extended : Level { Extended(Level v) : Level(v) {} };
    Extended bid;"""))
    assert "projected field BBO.bid type does not match" in _compile_init_expect_failure(
        tmp_path, bundle
    )
