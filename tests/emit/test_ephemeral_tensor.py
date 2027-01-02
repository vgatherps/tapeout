"""Compare native tensor temporaries with dedicated buffers."""

import sys
from pathlib import Path
from random import Random
from types import ModuleType

import pytest

from tapeout import Graph
from tapeout.compile import compile_board
from tapeout.registry import RegistrySpec, load_registry_schema
from tapeout.sort import CutConfig
from tapeout.types import Tensor
from tests.emit import _CPP, compile_cpp, dump_registry
from tests.emit._generated import generate_and_load, load_generated_module


@pytest.fixture(scope="module")
def registry(tmp_path_factory: pytest.TempPathFactory) -> RegistrySpec:
    return load_registry_schema(
        dump_registry(
            tmp_path_factory.mktemp("ephemeral"),
            """\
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
""",
            node_source=_CPP / "tests/nodes/sum.cpp",
        )
    )


@pytest.fixture(scope="module")
def m(tmp_path_factory: pytest.TempPathFactory, registry: RegistrySpec) -> ModuleType:
    directory = tmp_path_factory.mktemp("ephemeral_nodes")
    shapes = directory / "tensor_shapes.py"
    shapes.write_text(
        'def like_x(inputs: dict[str, tuple[int, ...]], params: dict[str, object])'
        ' -> tuple[int, ...]:\n    return inputs["x"]\n',
        encoding="utf-8",
    )
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(sys.modules, shapes.stem, load_generated_module(shapes))
        return generate_and_load(directory, registry)


def run(tmp_path: Path, body: str, **boards: dict[str, str]) -> None:
    compile_cpp(
        tmp_path,
        """\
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
"""
        + body
        + "\n}\n",
        shared=False,
        link_host=False,
        board_cxx=None,
        host_cxx=None,
        **boards,
    )


def test_local_scratch_alignment_and_disjoint_reuse(
    tmp_path: Path, registry: RegistrySpec, m: ModuleType
) -> None:
    boards: dict[str, dict[str, str]] = {}

    with Graph() as g:
        x = m.F64.external_tensor("x", (5,))
        gather = Tensor.from_1d([x[i] for i in reversed(range(5))])
        y = m.CheckAlignment(x=x, gather=gather)
        g.add_output("values", y.values)
        g.add_output("floats", y.floats)
        g.add_output("local", m.Sum(y.local))
        g.add_output("local2", m.Sum(y.local2))
        g.add_output("scratch", m.Add(a=m.Sum(y.large), b=y.points[0].x))
    boards["align"] = compile_board(g, registry, name="align", shared=False)

    for name, multiply in [("dedicated", m.MatMul), ("local", m.EphemeralMatMul)]:
        with Graph() as g:
            mat = m.F64.external_tensor("x", (2, 2))
            g.add_output("total", m.Sum(multiply(a=mat, b=mat).reshape(4)))
        boards[name] = compile_board(g, registry, name=name, shared=False)

    with Graph() as g:
        large = m.EphemeralScale(m.F64.external_tensor("x", (65,)))
        small = m.EphemeralScale(large[:64])
        g.add_output("sum64", m.Sum(small))
        g.add_output("sum65", m.Sum(large))
    boards["threshold"] = compile_board(g, registry, name="threshold", shared=False)

    with Graph() as g:
        doubles = m.EphemeralScale(m.F64.external_tensor("x", (2,)))
        points = m.MakePoints(doubles)
        g.add_output("total", m.Add(a=points[0].x, b=points[1].y))
    boards["struct_scratch"] = compile_board(g, registry, name="struct_scratch", shared=False)

    with Graph() as g:
        g.add_output("total", m.SumCounts(m.Round(m.F64.external_tensor("x", (2,)))))
    boards["int_local"] = compile_board(g, registry, name="int_local", shared=False)

    with Graph() as g:
        a = m.EphemeralScale(m.F64.external_tensor("x", (128,)))
        b = m.EphemeralScale(a)
        c = m.EphemeralScale(b)
        g.add_output("total", m.Sum(c))
    boards["disjoint"] = compile_board(g, registry, name="disjoint", shared=False)

    run(
        tmp_path,
        """
        {
            Host h(lookup("align"));
            write(h, "x", 5);
            h.run();
            assert(value(h.output("local")) == 30);
            assert(value(h.output("local2")) == 30);
            assert(value(h.output("scratch")) == 65 * 5 + 1);
        }
        {
            if (!slow_groups) assert(lookup("local").board_bytes < lookup("dedicated").board_bytes);
            assert(lookup("local").scratch_bytes == (slow_groups ? 4 * sizeof(double) : 0));
            for (auto name : {"dedicated", "local"}) {
                Host h(lookup(name));
                write(h, "x", 4);
                h.run();
                assert(value(h.output("total")) == 54); // 7 + 10 + 15 + 22
            }
        }
        {
            Host h(lookup("threshold"));
            // The two lifetimes overlap. Only compiled groups keep the smaller tensor local.
            struct alignas(32) Scratch { double large[65]; };
            auto small = slow_groups ? 64 * sizeof(double) : 0;
            assert(h.api.scratch_bytes == sizeof(Scratch) + small);
            write(h, "x", 65);
            h.run();
            assert(value(h.output("sum64")) == 2 * 64 * 65);
            assert(value(h.output("sum65")) == 65 * 66);
        }
        {
            Host h(lookup("struct_scratch"));
            // The double input and Point2D output overlap in MakePoints.
            struct alignas(32) Both { double x[2]; alignas(32) tapeout_test::Point2D points[2]; };
            assert(h.api.scratch_bytes ==
                   (slow_groups ? sizeof(Both) : 2 * sizeof(tapeout_test::Point2D)));
            write(h, "x", 2);
            h.run();
            assert(value(h.output("total")) == 10);
        }
        {
            Host h(lookup("int_local"));
            assert(h.api.scratch_bytes == (slow_groups ? 2 * sizeof(std::int64_t) : 0));
            write(h, "x", 2);
            h.run();
            assert(value(h.output("total")) == 3);
        }
        {
            Host h(lookup("disjoint"));
            // a and c share a slot. b overlaps each of them in a single call.
            assert(h.api.scratch_bytes == 2 * 128 * sizeof(double));
            write(h, "x", 128);
            h.run();
            assert(value(h.output("total")) == 4 * 128 * 129);
        }
        """,
        **boards,
    )


def test_group_lifetime_views_and_million_elements(
    tmp_path: Path, registry: RegistrySpec, m: ModuleType
) -> None:
    boards: dict[str, dict[str, str]] = {}

    with Graph() as g:
        x = m.F64.external_tensor("x", (65,))
        y = m.F64.external_tensor("y", (65,))
        g.add_trigger_group("y_only", [y])
        held = m.EphemeralScale(x)
        g.add_output("dot", m.DotTensor(a=held, b=y))
        g.add_output("scaled", m.EphemeralScale(y))
    boards["groups"] = compile_board(g, registry, name="groups", shared=False)

    with Graph() as g:
        a, b, c = (m.EphemeralScale(m.F64.external_tensor(k, (5,))) for k in "abc")
        g.add_output("slice", m.Sum(a[1:4]))
        g.add_output("element", m.Add(a=b[3], b=b[4]))
        g.add_output("gather", Tensor.from_1d([c[4], c[0], c[2]]))
    boards["views_local"] = compile_board(g, registry, name="views_local", shared=False)
    boards["views_split"] = compile_board(
        g, registry, name="views_split", shared=False, cut_config=CutConfig(force_threshold=0)
    )

    with Graph() as g:
        matrix = m.FillMatrix(m.F64.external("x"))
        g.add_output("total", m.Sum(matrix.reshape(1_000_000)))
    boards["million"] = compile_board(g, registry, name="million", shared=False)

    run(
        tmp_path,
        """
        {
            Host h(lookup("groups"));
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
        }
        for (auto [name, split] :
             {std::pair{"views_local", false}, std::pair{"views_split", true}}) {
            Host h(lookup(name));
            assert((split || slow_groups) ? h.api.scratch_bytes > 0 : h.api.scratch_bytes == 0);
            write(h, "a", 5);
            write(h, "b", 5, 10);
            write(h, "c", 5, 20);
            h.run();
            assert(value(h.output("slice")) == 18);
            assert(value(h.output("element")) == 54);
            auto data = static_cast<const double*>(h.output("gather").data);
            assert(data[0] == 48 && data[1] == 40 && data[2] == 44);
        }
        std::thread([] {
            Host h(lookup("million"));
            assert(h.api.scratch_bytes == 1'000'000 * sizeof(double));
            assert(std::isnan(value(h.output("total"))));
            write(h, "x", 1, 3);
            h.run();
            assert(value(h.output("total")) == 3'000'000);
            write(h, "x", 1, std::numeric_limits<double>::quiet_NaN());
            h.run();
            assert(std::isnan(value(h.output("total"))));
        }).join();
        """,
        **boards,
    )


def test_random_guarded_tensor_updates_match_out(
    tmp_path: Path, registry: RegistrySpec, m: ModuleType
) -> None:
    boards: dict[str, dict[str, str]] = {}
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
        boards[name] = compile_board(
            g,
            registry,
            name=name,
            shared=False,
            cut_config=CutConfig(force_threshold=2),
        )
    run(
        tmp_path,
        """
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
        """,
        **boards,
    )
