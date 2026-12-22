"""Compare native tensor temporaries with dedicated buffers."""

from pathlib import Path
from random import Random
from typing import Any

import pytest

from tapeout import Graph
from tapeout.compile import compile_board
from tapeout.registry import RegistrySpec, load_registry_schema
from tapeout.sort import CutConfig
from tapeout.types import Tensor
from tests.emit import compile_cpp, dump_registry
from tests.emit.test_output_shapes import bindings


@pytest.fixture(scope="module")
def registry(tmp_path_factory: pytest.TempPathFactory) -> RegistrySpec:
    return load_registry_schema(dump_registry(tmp_path_factory.mktemp("ephemeral"), """\
#include "nodes/basic.hpp"
#include "nodes/ephemeral.hpp"
#include <tapeout/registry.hpp>
#include <iostream>

tapeout::RegisterFamily<tapeout_test::MatMul> matmul{};
tapeout::RegisterFamily<tapeout_test::EphemeralMatMul> temporary{};
tapeout::Register<tapeout_test::Sum> sum{};
tapeout::Register<tapeout_test::Add> add{};
tapeout::Register<tapeout_test::ScaleVector> scale{};
tapeout::Register<tapeout_test::EphemeralScale> ephemeral{};
tapeout::Register<tapeout_test::MakePoints> points{};
tapeout::Register<tapeout_test::Round> round_{};
tapeout::Register<tapeout_test::SumCounts> counts{};
tapeout::Register<tapeout_test::CheckAlignment> alignment{};
tapeout::Register<tapeout_test::FillMatrix> fill{};
tapeout::RegisterFamily<tapeout_test::DotTensor> dot{};

int main() { return tapeout::dump_registry(std::cout, std::cerr); }
"""))


@pytest.fixture(scope="module")
def m(tmp_path_factory: pytest.TempPathFactory, registry: RegistrySpec) -> Any:
    return bindings(tmp_path_factory.mktemp("ephemeral_nodes"), registry)


def run(tmp_path: Path, body: str, **boards: dict[str, str]) -> None:
    compile_cpp(tmp_path, """\
#include <host.hpp>
#include <nodes/structs.hpp>
#include <nodes/sum.cpp>
#include <cmath>
#include <limits>
#include <thread>

void write(Host& h, const char* name, int n, double first = 1) {
    auto x = h.input(name);
    for (int i = 0; i < n; ++i) static_cast<double*>(x.data)[i] = first + i;
    x.mark();
}

int main() {
""" + body + "\n}\n", shared=False, link_host=False, optimization="-O2", **boards)


def test_dot_reads_identical_and_overlapping_vectors(
    tmp_path: Path, registry: RegistrySpec, m: Any,
) -> None:
    with Graph() as g:
        x = m.F64.external_tensor("x", (9,))
        g.add_output("same", m.DotTensor(a=x, b=x))
        g.add_output("shifted", m.DotTensor(a=x[:8], b=x[1:]))
    run(tmp_path, """
        Host h(lookup("board"));
        write(h, "x", 9);
        h.run();
        assert(value(h.output("same")) == 285);
        assert(value(h.output("shifted")) == 240);
    """, board=compile_board(g, registry, shared=False))


def test_tensor_alignment_during_construction_and_update(
    tmp_path: Path, registry: RegistrySpec, m: Any,
) -> None:
    with Graph() as g:
        x = m.F64.external_tensor("x", (5,))
        gather = Tensor.from_1d([x[i] for i in reversed(range(5))])
        y = m.CheckAlignment(x=x, gather=gather)
        g.add_output("values", y.values)
        g.add_output("floats", y.floats)
        g.add_output("local", m.Sum(y.local))
        g.add_output("local2", m.Sum(y.local2))
        g.add_output("scratch", m.Add(a=m.Sum(y.large), b=y.points[0].x))
    run(tmp_path, """
        Host h(lookup("board"));
        write(h, "x", 5);
        h.run();
        assert(value(h.output("local")) == 30);
        assert(value(h.output("local2")) == 30);
        assert(value(h.output("scratch")) == 65 * 5 + 1);
    """, board=compile_board(g, registry, shared=False))


def test_matmul_sum_uses_less_board_storage(tmp_path: Path, registry: RegistrySpec, m: Any) -> None:
    boards = {}
    for name, multiply in [("dedicated", m.MatMul), ("local", m.EphemeralMatMul)]:
        with Graph() as g:
            x = m.F64.external_tensor("x", (2, 2))
            g.add_output("total", m.Sum(multiply(a=x, b=x).reshape(4)))
        boards[name] = compile_board(g, registry, name=name, shared=False)
    run(tmp_path, """
        assert(lookup("local").board_bytes < lookup("dedicated").board_bytes);
        assert(lookup("local").scratch_bytes == 0);
        for (auto name : {"dedicated", "local"}) {
            Host h(lookup(name));
            write(h, "x", 4);
            h.run();
            assert(value(h.output("total")) == 54); // 7 + 10 + 15 + 22
        }
    """, **boards)


def test_shape_function_at_local_and_scratch_sizes(
    tmp_path: Path, registry: RegistrySpec, m: Any,
) -> None:
    with Graph() as g:
        large = m.EphemeralScale(m.F64.external_tensor("x", (65,)))
        small = m.EphemeralScale(large[:64])
        g.add_output("sum64", m.Sum(small))
        g.add_output("sum65", m.Sum(large))
    run(tmp_path, """
        Host h(lookup("board"));
        // The two lifetimes overlap, so this only fits when the 64-element tensor is local.
        struct alignas(32) Scratch { double large[65]; };
        assert(h.api.scratch_bytes == sizeof(Scratch));
        write(h, "x", 65);
        h.run();
        assert(value(h.output("sum64")) == 2 * 64 * 65);
        assert(value(h.output("sum65")) == 65 * 66);
    """, board=compile_board(g, registry, shared=False))


def test_small_struct_tensor_uses_scratch_but_doubles_stay_local(
    tmp_path: Path, registry: RegistrySpec, m: Any,
) -> None:
    with Graph() as g:
        doubles = m.EphemeralScale(m.F64.external_tensor("x", (2,)))
        points = m.MakePoints(doubles)
        g.add_output("total", m.Add(a=points[0].x, b=points[1].y))
    run(tmp_path, """
        Host h(lookup("board"));
        // The double input and Point2D output overlap in MakePoints.
        assert(h.api.scratch_bytes == 2 * sizeof(tapeout_test::Point2D));
        write(h, "x", 2);
        h.run();
        assert(value(h.output("total")) == 10);
    """, board=compile_board(g, registry, shared=False))


def test_small_standard_integer_tensor_stays_local(
    tmp_path: Path, registry: RegistrySpec, m: Any,
) -> None:
    with Graph() as g:
        g.add_output("total", m.SumCounts(m.Round(m.F64.external_tensor("x", (2,)))))
    run(tmp_path, """
        Host h(lookup("board"));
        assert(h.api.scratch_bytes == 0);
        write(h, "x", 2);
        h.run();
        assert(value(h.output("total")) == 3);
    """, board=compile_board(g, registry, shared=False))


def test_only_disjoint_large_tensors_share_scratch(
    tmp_path: Path, registry: RegistrySpec, m: Any,
) -> None:
    with Graph() as g:
        a = m.EphemeralScale(m.F64.external_tensor("x", (128,)))
        b = m.EphemeralScale(a)
        c = m.EphemeralScale(b)
        g.add_output("total", m.Sum(c))
    run(tmp_path, """
        Host h(lookup("board"));
        // a and c share a slot. b overlaps each of them in a single call.
        assert(h.api.scratch_bytes == 2 * 128 * sizeof(double));
        write(h, "x", 128);
        h.run();
        assert(value(h.output("total")) == 4 * 128 * 129);
    """, board=compile_board(g, registry, shared=False))


def test_export_and_reader_in_another_group_keep_values(
    tmp_path: Path, registry: RegistrySpec, m: Any,
) -> None:
    with Graph() as g:
        x = m.F64.external_tensor("x", (65,))
        y = m.F64.external_tensor("y", (65,))
        g.add_trigger_group("y_only", [y])
        held = m.EphemeralScale(x)
        g.add_output("dot", m.DotTensor(a=held, b=y))
        g.add_output("scaled", m.EphemeralScale(y))
    run(tmp_path, """
        Host h(lookup("board"));
        assert(h.api.scratch_bytes == 0);
        auto scaled = static_cast<const double*>(h.output("scaled").data);
        write(h, "x", 65);
        write(h, "y", 65);
        h.run();
        assert(scaled[0] == 2 && scaled[64] == 130);
        write(h, "x", 65, 100);
        write(h, "y", 65, 2);
        h.run("y_only");
        assert(scaled[0] == 4 && scaled[64] == 132);
        double expected = 0;
        for (int i = 1; i <= 65; ++i) expected += 2 * i * (i + 1);
        assert(value(h.output("dot")) == expected);
    """, board=compile_board(g, registry, shared=False))


@pytest.mark.parametrize("split", [False, True])
def test_slice_element_and_gather_keep_their_source_alive(
    tmp_path: Path, registry: RegistrySpec, m: Any, split: bool,
) -> None:
    with Graph() as g:
        a, b, c = (m.EphemeralScale(m.F64.external_tensor(k, (5,))) for k in "abc")
        g.add_output("slice", m.Sum(a[1:4]))
        g.add_output("element", m.Add(a=b[3], b=b[4]))
        g.add_output("gather", Tensor.from_1d([c[4], c[0], c[2]]))
    cuts = CutConfig(force_threshold=0) if split else None
    run(tmp_path, f"""
        Host h(lookup("board"));
        assert(h.api.scratch_bytes {'> 0' if split else '== 0'});
        write(h, "a", 5);
        write(h, "b", 5, 10);
        write(h, "c", 5, 20);
        h.run();
        assert(value(h.output("slice")) == 18);
        assert(value(h.output("element")) == 54);
        auto data = static_cast<const double*>(h.output("gather").data);
        assert(data[0] == 48 && data[1] == 40 && data[2] == 44);
    """, board=compile_board(g, registry, shared=False, cut_config=cuts))


def test_million_elements_during_creation_and_update(
    tmp_path: Path, registry: RegistrySpec, m: Any,
) -> None:
    with Graph() as g:
        matrix = m.FillMatrix(m.F64.external("x"))
        g.add_output("total", m.Sum(matrix.reshape(1_000_000)))
    run(tmp_path, """
        std::thread([] {
            Host h(lookup("board"));
            assert(h.api.scratch_bytes == 1'000'000 * sizeof(double));
            assert(std::isnan(value(h.output("total"))));
            write(h, "x", 1, 3);
            h.run();
            assert(value(h.output("total")) == 3'000'000);
            write(h, "x", 1, std::numeric_limits<double>::quiet_NaN());
            h.run();
            assert(std::isnan(value(h.output("total"))));
        }).join();
    """, board=compile_board(g, registry, shared=False))


def test_random_guarded_tensor_updates_match_out(
    tmp_path: Path, registry: RegistrySpec, m: Any,
) -> None:
    boards = {}
    for name, scale in [("dedicated", m.ScaleVector), ("reused", m.EphemeralScale)]:
        rng = Random(823)
        with Graph() as g:
            sources = [m.F64.external_tensor(k, (72,)) for k in "abc"]
            for k, x in zip("abc", sources, strict=True):
                g.add_trigger_group(k, [x])
            for i in range(12):
                x = rng.choice(sources)
                n = rng.choice([4, 16, 65, 72])
                v = scale(x[:n])
                for _ in range(rng.randrange(1, 5)):
                    v = scale(v)
                y = rng.choice(sources)
                g.add_output(f"dot{i}", m.DotTensor(a=v, b=y[:n]))
        boards[name] = compile_board(g, registry, name=name, shared=False,
                                     cut_config=CutConfig(force_threshold=2))
    run(tmp_path, """
        Host a(lookup("dedicated")), b(lookup("reused"));
        assert(b.api.scratch_bytes > 0 && b.api.board_bytes < a.api.board_bytes);
        const char* names[] = {"a", "b", "c"};
        for (int i = 0; i < 64; ++i) {
            int mask = i == 0 ? 7 : i % 8;
            for (auto h : {&a, &b}) {
                for (int j = 0; j < 3; ++j) {
                    if (mask & (1 << j)) write(*h, names[j], 72, i - 2 * j);
                }
                h->run(mask == 1 ? "a" : mask == 2 ? "b" : mask == 4 ? "c" : "all");
            }
            for (const auto& port : a.api.outputs)
                assert(value(a.output(port.name)) == value(b.output(port.name)));
        }
    """, **boards)
