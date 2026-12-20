"""End-to-end emit & C++20 compilation tests for templated NTTP nodes and ConstOut."""

from __future__ import annotations

import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tapeout import Graph
from tapeout.codegen import generate_bundle
from tapeout.compile import compile_board, export_params_json, lower_board
from tapeout.emit import BoardSpec, Buffer, BufferRef, Entry, Instance, Ref
from tapeout.emit.bindings import check_board
from tapeout.ir.nodes import NodeCall, TensorGather, TensorIndex, TensorSpec
from tapeout.ir.refs import ExternalRef, OutputRef
from tapeout.prep import load_graph_json
from tapeout.registry import (
    RegistrySpec,
    StructuralScalar,
    StructuralStruct,
    coerce_structural_scalar,
    load_registry_schema,
)
from tapeout.sort.types import ExecutionPlan
from tests.emit import compile_cpp, dump_registry
from tests.emit.server import build_server

_CUSTOM_HEADER = """\
#pragma once
#include <array>
#include <cstdint>
#include <limits>
#include <tapeout/constant.hpp>
#include <tapeout/node.hpp>

namespace struct_test {

struct Point2D {
    double x;
    double y;
};

struct ImmovableVal {
    double x = 0.0;
    std::int64_t tag = 0;

    constexpr ImmovableVal() = default;
    constexpr ImmovableVal(double x_, std::int64_t tag_) : x(x_), tag(tag_) {}
    ImmovableVal(const ImmovableVal&) = delete;
    ImmovableVal& operator=(const ImmovableVal&) = delete;
    ImmovableVal(ImmovableVal&&) = delete;
    ImmovableVal& operator=(ImmovableVal&&) = delete;
};

struct AffineCfg {
    float scale;
    double offset;
    std::int64_t low;
    std::uint64_t high;
    bool enabled;
};

}  // namespace struct_test

template <>
struct tapeout::ValueSpec<struct_test::Point2D> {
    static constexpr struct_test::Point2D invalid() noexcept { return {0.0, 0.0}; }
    static constexpr void invalidate(struct_test::Point2D& p) noexcept { p = {0.0, 0.0}; }
    static constexpr bool is_valid(const struct_test::Point2D& p) noexcept {
        return p.x == p.x && p.y == p.y;
    }
};

template <>
struct tapeout::ValueSpec<struct_test::ImmovableVal> {
    static constexpr struct_test::ImmovableVal invalid() noexcept { return {}; }
    static constexpr void invalidate(struct_test::ImmovableVal& v) noexcept {
        v.x = 0.0;
        v.tag = 0;
    }
    static constexpr bool is_valid(const struct_test::ImmovableVal& v) noexcept {
        return v.x == v.x;
    }
};

TAPEOUT_TYPE(struct_test::Point2D, "custom_structural.hpp",
             TAPEOUT_FIELD(struct_test::Point2D, x),
             TAPEOUT_FIELD(struct_test::Point2D, y));
TAPEOUT_TYPE(struct_test::ImmovableVal, "custom_structural.hpp");
TAPEOUT_TYPE(struct_test::AffineCfg, "custom_structural.hpp");

namespace struct_test {

template <double X, double Y>
struct ConstantPoint {
    static constexpr ConstantPoint init(tapeout::ConstOut<Point2D, "out"> out) {
        out.set(Point2D{X, Y});
        return {};
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, ConstantPoint, init)>;
};

template <double X, std::int64_t Tag>
struct ConstImmovable {
    static constexpr ConstImmovable init(tapeout::ConstOut<ImmovableVal, "out"> out) {
        (*out).x = X;
        (*out).tag = Tag;
        return {};
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, ConstImmovable, init)>;
};

template <double X, std::int64_t Tag, double Extra>
struct ConstImmovablePair {
    static constexpr ConstImmovablePair init(tapeout::ConstOut<ImmovableVal, "first"> first,
                                             tapeout::ConstOut<double, "second"> second) {
        (*first).x = X;
        (*first).tag = Tag;
        second.set(Extra);
        return {};
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, ConstImmovablePair, init)>;
};

template <double A, float B>
struct ConstPair {
    static constexpr ConstPair init(tapeout::ConstOut<double, "first"> first,
                                    tapeout::ConstOut<float, "second"> second) {
        first.set(A);
        second.set(B);
        return {};
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, ConstPair, init)>;
};

template <double Factor>
struct ScaleConst {
    static void compute(tapeout::In<double, "x"> x, tapeout::Out<double, "out"> out) {
        out.set(*x * Factor);
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, ScaleConst, compute)>;
};

struct AddF64 {
    static void compute(tapeout::In<double, "a"> a, tapeout::In<double, "b"> b,
                        tapeout::Out<double, "out"> out) {
        out.set(*a + *b);
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, AddF64, compute)>;
};

template <AffineCfg Cfg>
struct AffineStructConst {
    static void compute(tapeout::In<double, "x"> x, tapeout::Out<double, "out"> out) {
        if constexpr (Cfg.enabled) {
            if (Cfg.low == INT64_MIN && Cfg.high == UINT64_MAX) {
                out.set(*x * static_cast<double>(Cfg.scale) + Cfg.offset);
                return;
            }
        }
        out.set(0.0);
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, AffineStructConst, compute)>;
};

template <double Scale>
struct ScaleAndBias {
    double bias = 0.0;
    static ScaleAndBias init(tapeout::Param<double, "bias"> b) {
        return ScaleAndBias{*b};
    }
    void compute(tapeout::In<double, "x"> x, tapeout::Out<double, "out"> out) {
        out.set(*x * Scale + bias);
    }
    using tapeout_methods = tapeout::methods<
        TAPEOUT_METHOD(init, ScaleAndBias, init),
        TAPEOUT_METHOD(compute, ScaleAndBias, compute)>;
};

template <std::uint64_t Window>
struct WindowSum {
    static_assert(Window > 0, "WindowSum requires Window > 0");
    std::array<double, Window> ring{};
    std::uint64_t pos = 0;
    std::uint64_t count = 0;
    double sum = 0.0;

    static WindowSum init() { return {}; }
    void compute(tapeout::In<double, "x"> x, tapeout::Out<double, "out"> out) {
        if (!x.is_valid()) {
            out.invalidate();
            return;
        }
        if (count == Window) {
            sum -= ring[pos];
        } else {
            ++count;
        }
        ring[pos] = *x;
        sum += *x;
        pos = (pos + 1) % Window;
        out.set(sum);
    }
    using tapeout_methods = tapeout::methods<
        TAPEOUT_METHOD(init, WindowSum, init),
        TAPEOUT_METHOD(compute, WindowSum, compute)>;
};

}  // namespace struct_test

TAPEOUT_TEMPLATE(struct_test::ConstantPoint, "custom_structural.hpp",
                 tapeout::Nttp<double, "x">, tapeout::Nttp<double, "y">);
TAPEOUT_TEMPLATE(struct_test::ConstImmovable, "custom_structural.hpp",
                 tapeout::Nttp<double, "x">, tapeout::Nttp<std::int64_t, "tag">);
TAPEOUT_TEMPLATE(struct_test::ConstImmovablePair, "custom_structural.hpp",
                 tapeout::Nttp<double, "x">, tapeout::Nttp<std::int64_t, "tag">,
                 tapeout::Nttp<double, "extra">);
TAPEOUT_TEMPLATE(struct_test::ConstPair, "custom_structural.hpp",
                 tapeout::Nttp<double, "a">, tapeout::Nttp<float, "b">);
TAPEOUT_TEMPLATE(struct_test::ScaleConst, "custom_structural.hpp",
                 tapeout::Nttp<double, "factor">);
TAPEOUT_TYPE(struct_test::AddF64, "custom_structural.hpp");
TAPEOUT_TEMPLATE(struct_test::AffineStructConst, "custom_structural.hpp",
                 tapeout::Nttp<struct_test::AffineCfg, "cfg">);
TAPEOUT_TEMPLATE(struct_test::ScaleAndBias, "custom_structural.hpp",
                 tapeout::Nttp<double, "scale">);
TAPEOUT_TEMPLATE(struct_test::WindowSum, "custom_structural.hpp",
                 tapeout::Nttp<std::uint64_t, "window",
                               tapeout::min_inc<std::uint64_t>(1)>);

namespace struct_test {

template <std::size_t N>
struct Vec {
    std::array<double, N> data{};
};

}  // namespace struct_test

template <std::size_t N>
struct tapeout::ValueSpec<struct_test::Vec<N>> {
    static constexpr struct_test::Vec<N> invalid() noexcept {
        struct_test::Vec<N> v{};
        v.data.fill(std::numeric_limits<double>::quiet_NaN());
        return v;
    }
    static constexpr void invalidate(struct_test::Vec<N>& v) noexcept {
        v.data.fill(std::numeric_limits<double>::quiet_NaN());
    }
    static constexpr bool is_valid(const struct_test::Vec<N>& v) noexcept {
        return v.data[0] == v.data[0];
    }
};

template <std::size_t N>
struct tapeout::AlwaysLoadable<struct_test::Vec<N>> : std::true_type {};

TAPEOUT_TEMPLATE(struct_test::Vec, "custom_structural.hpp",
                 tapeout::Nttp<std::size_t, "n",
                               tapeout::min_inc<std::size_t>(1)>);

namespace struct_test {

template <std::size_t N>
struct FillVec {
    static void compute(tapeout::In<double, "x"> x, tapeout::Out<Vec<N>, "out"> out) {
        if (!x.is_valid()) {
            out.invalidate();
            return;
        }
        Vec<N> v{};
        for (std::size_t i = 0; i < N; ++i) {
            v.data[i] = *x * static_cast<double>(i + 1);
        }
        out.set(v);
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, FillVec, compute)>;
};

template <std::size_t N, std::size_t Window>
struct RollingVector {
    std::array<double, N * Window> ring{};
    std::array<double, N> acc{};
    std::size_t pos = 0;
    std::size_t count = 0;

    static RollingVector init() { return {}; }
    void compute(tapeout::In<Vec<N>, "x"> x, tapeout::Out<Vec<N>, "out"> out) {
        if (!x.is_valid()) {
            out.invalidate();
            return;
        }
        const auto& cur = *x;
        if (count == Window) {
            for (std::size_t i = 0; i < N; ++i) {
                acc[i] -= ring[pos * N + i];
            }
        } else {
            ++count;
        }
        for (std::size_t i = 0; i < N; ++i) {
            ring[pos * N + i] = cur.data[i];
            acc[i] += cur.data[i];
        }
        pos = (pos + 1) % Window;
        Vec<N> res{};
        res.data = acc;
        out.set(res);
    }
    using tapeout_methods = tapeout::methods<
        TAPEOUT_METHOD(init, RollingVector, init),
        TAPEOUT_METHOD(compute, RollingVector, compute)>;
};

template <std::size_t N>
struct DotVec {
    static void compute(tapeout::In<Vec<N>, "a"> a, tapeout::In<Vec<N>, "b"> b,
                        tapeout::Out<double, "out"> out) {
        if (!a.is_valid() || !b.is_valid()) {
            out.invalidate();
            return;
        }
        double sum = 0.0;
        for (std::size_t i = 0; i < N; ++i) {
            sum += (*a).data[i] * (*b).data[i];
        }
        out.set(sum);
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, DotVec, compute)>;
};

}  // namespace struct_test

TAPEOUT_TEMPLATE(struct_test::FillVec, "custom_structural.hpp",
                 tapeout::Nttp<std::size_t, "n",
                               tapeout::min_inc<std::size_t>(1)>);
TAPEOUT_TEMPLATE(struct_test::RollingVector, "custom_structural.hpp",
                 tapeout::Nttp<std::size_t, "n",
                               tapeout::min_inc<std::size_t>(1)>,
                 tapeout::Nttp<std::size_t, "window",
                               tapeout::min_inc<std::size_t>(1)>);
TAPEOUT_TEMPLATE(struct_test::DotVec, "custom_structural.hpp",
                 tapeout::Nttp<std::size_t, "n",
                               tapeout::min_inc<std::size_t>(1)>);
"""

_DUMP_MAIN = """\
#include "custom_structural.hpp"
#include <tapeout/registry.hpp>
#include <iostream>

static const tapeout::RegisterFamily<tapeout::ConstantF64> r_c64{};
static const tapeout::RegisterFamily<tapeout::ConstantF32> r_c32{};
static const tapeout::RegisterFamily<struct_test::ConstantPoint> r_pt{};
static const tapeout::RegisterFamily<struct_test::ConstImmovable> r_immov{};
static const tapeout::RegisterFamily<struct_test::ConstImmovablePair> r_immov_pair{};
static const tapeout::RegisterFamily<struct_test::ConstPair> r_pair{};
static const tapeout::RegisterFamily<struct_test::ScaleConst> r_scale{};
static const tapeout::Register<struct_test::AddF64> r_add{};
static const tapeout::RegisterFamily<struct_test::AffineStructConst> r_affine{};
static const tapeout::RegisterFamily<struct_test::ScaleAndBias> r_sb{};
static const tapeout::RegisterFamily<struct_test::WindowSum> r_wsum{};
static const tapeout::RegisterFamily<struct_test::FillVec> r_fill{};
static const tapeout::RegisterFamily<struct_test::RollingVector> r_roll{};
static const tapeout::RegisterFamily<struct_test::DotVec> r_dot{};

int main() { return tapeout::dump_registry(std::cout, std::cerr); }
"""


@pytest.fixture(scope="module")
def structural_fixture(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Any, Any]:
    root = tmp_path_factory.mktemp("structural_emit")
    (root / "custom_structural.hpp").write_text(_CUSTOM_HEADER, encoding="utf-8")
    raw_json = dump_registry(root, _DUMP_MAIN)
    registry = load_registry_schema(raw_json)
    code = generate_bundle(registry)
    mod_path = root / "_struct_emit_mod.py"
    mod_path.write_text(code, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("_struct_emit_mod", mod_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_struct_emit_mod"] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop("_struct_emit_mod", None)
    return root, registry, mod


def test_end_to_end_templated_nttp_nodes_compile_and_run(
    tmp_path: Path, structural_fixture: tuple[Path, Any, Any]
) -> None:
    root, registry, m = structural_fixture
    (tmp_path / "custom_structural.hpp").write_text(
        (root / "custom_structural.hpp").read_text(encoding="utf-8"), encoding="utf-8"
    )

    exact_f32_big = (1 << 54) + (1 << 31)
    exact_f32_small = (1 << 24) + 2
    with Graph() as g:
        x = m.F64.external("x")

        c64_pos = m.ConstantF64(0.0)
        c64_neg = m.ConstantF64(-0.0)
        c32_big = m.ConstantF32(exact_f32_big)
        c32_small = m.ConstantF32(exact_f32_small)
        c32_neg = m.ConstantF32(-0.0)
        pt = m.ConstantPoint(x=3.5, y=-4.25)
        immov = m.ConstImmovable(x=9.5, tag=42)
        immov_pair = m.ConstImmovablePair(x=-6.25, tag=7, extra=11.5)
        pair = m.ConstPair(a=10.5, b=2.25)

        scaled = m.ScaleConst(x=x, factor=2.5)
        added = m.AddF64(a=scaled, b=pair.first)

        # Gather containing an immutable ConstantF64 must copy at init, never nest in_place.
        gather_id = g.add_node(TensorGather((c64_neg.ref, added.ref), (2,), "F64"))
        idx_const = g.add_node(
            TensorIndex(TensorSpec(OutputRef(gather_id, "value"), (2,)), (0,), "F64")
        )
        idx_dyn = g.add_node(
            TensorIndex(TensorSpec(OutputRef(gather_id, "value"), (2,)), (1,), "F64")
        )

        # Struct NTTP with exact large F32 integer scale and if constexpr branch.
        affine = m.AffineStructConst(
            x=x,
            cfg=m.AffineCfg(
                scale=exact_f32_big,
                offset=1.25,
                low=-(1 << 63),
                high=(1 << 64) - 1,
                enabled=True,
            ),
        )

        # Combined NTTP + runtime parameter.
        sb = m.ScaleAndBias(x=x, scale=3.0, bias=7.0).unique_name("sb")

        # Stateful templated nodes whose internal storage (std::array<double, Window>)
        # depends on the template parameter.
        w3 = m.WindowSum(x=x, window=3)
        w5 = m.WindowSum(x=x, window=5)

        # Direct IR NodeCalls with coerced np.float32(-0.0/0.0) stay distinct in C++.
        np_neg_id = g.add_node(
            NodeCall(
                "ConstantF32",
                nttp_args=(
                    ("value", coerce_structural_scalar(np.float32(-0.0), "f32", context="neg")),
                ),
            )
        )
        np_pos_id = g.add_node(
            NodeCall(
                "ConstantF32",
                nttp_args=(
                    ("value", coerce_structural_scalar(np.float32(0.0), "f32", context="pos")),
                ),
            )
        )
        assert np_neg_id != np_pos_id

        g.add_output("pos0", c64_pos)
        g.add_output("neg0", c64_neg)
        g.add_output("f32_big", c32_big)
        g.add_output("f32_small", c32_small)
        g.add_output("f32_neg0", c32_neg)
        g.add_output("pt", pt)
        g.add_output("immov", immov)
        g.add_output("immov_first", immov_pair.first)
        g.add_output("immov_second", immov_pair.second)
        g.add_output("pair_second", pair.second)
        g.add_output_ref("gather_const", OutputRef(idx_const, "element"), type_name="F64")
        g.add_output_ref("gather_dyn", OutputRef(idx_dyn, "element"), type_name="F64")
        g.add_output("affine", affine)
        g.add_output("sb", sb)
        g.add_output("w3", w3)
        g.add_output("w5", w5)
        g.add_output_ref("np_neg0", OutputRef(np_neg_id, "output"), type_name="F32")
        g.add_output_ref("np_pos0", OutputRef(np_pos_id, "output"), type_name="F32")

    # Wire JSON round-trip lowers and emits byte-for-byte identical C++ (preserving -0.0/F32 bits).
    wire_snap = load_graph_json(g.to_json())
    live_spec = lower_board(g, registry)
    wire_spec = lower_board(wire_snap, registry)
    assert live_spec == wire_spec
    assert c64_neg.ref not in live_spec.in_place

    bundle = compile_board(g, registry, name="structural_board", shared=False)
    wire_bundle = compile_board(wire_snap, registry, name="structural_board", shared=False)
    assert bundle == wire_bundle

    # ConstOut nodes live in board_layout.hpp as in-place inline constexpr holders outside Board.
    layout_hpp = bundle["board_layout.hpp"]
    init_cpp = bundle["init.cpp"]
    assert "inline constexpr Const" in layout_hpp
    assert "// ConstOut node ConstantF64 (outputs: output)" in layout_hpp
    assert "// ConstOut node ConstImmovable (outputs: out)" in layout_hpp
    assert "::struct_test::WindowSum<::std::uint64_t{3ULL}>" in layout_hpp
    assert "::struct_test::WindowSum<::std::uint64_t{5ULL}>" in layout_hpp
    assert "::tapeout::ConstantF64<-0.0>" in layout_hpp
    assert "::tapeout::ConstantF32<-0.0f>" in layout_hpp
    # Plain typed literals only: never std::bit_cast or static_cast for NTTP literals.
    assert "std::bit_cast" not in layout_hpp
    assert "std::bit_cast" not in init_cpp
    assert "static_cast<" not in layout_hpp
    # ConstOut nodes are verified by static_assert in init.cpp, never runtime-constructed in init_0.
    assert "verify_node_contract<::tapeout::ConstantF64<0.0>" in init_cpp
    init_fn = init_cpp.split("static void init_0(", 1)[1]
    assert "ConstantF64<" not in init_fn
    assert "ConstImmovable<" not in init_fn

    params_default = export_params_json(g)
    params_override = json.dumps([{"unique_name": "sb", "value": -2.0}])

    compile_cpp(
        tmp_path,
        f"""
        #include <host.hpp>
        #include "custom_structural.hpp"
        #include <atomic>
        #include <cmath>
        #include <cstdint>
        #include <cstdlib>
        #include <new>

        static std::atomic<std::size_t> g_allocs{{0}};
        static std::atomic<bool> g_count_allocs{{false}};

        void* operator new(std::size_t size) {{
            if (g_count_allocs.load(std::memory_order_relaxed)) {{
                g_allocs.fetch_add(1, std::memory_order_relaxed);
            }}
            void* p = std::malloc(size == 0 ? 1 : size);
            if (!p) throw std::bad_alloc();
            return p;
        }}
        void operator delete(void* p) noexcept {{ std::free(p); }}
        void operator delete(void* p, std::size_t) noexcept {{ std::free(p); }}

        int main() {{
            const auto& d = lookup("structural_board");
            const float expected_big = static_cast<float>((1ULL << 54) + (1ULL << 31));
            const float expected_small = static_cast<float>((1ULL << 24) + 2ULL);
            {{
                Host h(d, {json.dumps(params_default)});
                // Signed zero preserved for F64, F32, GatherCopy, and direct np.float32 nodes.
                double pos0 = *static_cast<const double*>(h.output("pos0").data);
                double neg0 = *static_cast<const double*>(h.output("neg0").data);
                double gather_c = *static_cast<const double*>(h.output("gather_const").data);
                float f32_neg0 = *static_cast<const float*>(h.output("f32_neg0").data);
                float f32_big = *static_cast<const float*>(h.output("f32_big").data);
                float f32_small = *static_cast<const float*>(h.output("f32_small").data);
                float np_neg0 = *static_cast<const float*>(h.output("np_neg0").data);
                float np_pos0 = *static_cast<const float*>(h.output("np_pos0").data);
                assert(pos0 == 0.0 && !std::signbit(pos0));
                assert(neg0 == 0.0 && std::signbit(neg0));
                assert(gather_c == 0.0 && std::signbit(gather_c));
                assert(f32_neg0 == 0.0f && std::signbit(f32_neg0));
                assert(f32_big == expected_big);
                assert(f32_small == expected_small);
                assert(np_neg0 == 0.0f && std::signbit(np_neg0));
                assert(np_pos0 == 0.0f && !std::signbit(np_pos0));

                const auto& pt = *static_cast<const struct_test::Point2D*>(h.output("pt").data);
                assert(pt.x == 3.5 && pt.y == -4.25);

                // Noncopyable/nonmovable ValueType in both single- and multi-output ConstOut.
                const auto& immov =
                    *static_cast<const struct_test::ImmovableVal*>(h.output("immov").data);
                assert(immov.x == 9.5 && immov.tag == 42);
                const auto& immov_first =
                    *static_cast<const struct_test::ImmovableVal*>(h.output("immov_first").data);
                assert(immov_first.x == -6.25 && immov_first.tag == 7);
                assert(value(h.output("immov_second")) == 11.5);
                assert(*static_cast<const float*>(h.output("pair_second").data) == 2.25f);

                // Drive x = 1, 2, 3, 4, 5, 6 and verify WindowSum<3>, WindowSum<5>,
                // affine, sb, and ZERO heap allocations per run.
                const double inputs[6] = {{1.0, 2.0, 3.0, 4.0, 5.0, 6.0}};
                const double exp_w3[6] = {{1.0, 3.0, 6.0, 9.0, 12.0, 15.0}};
                const double exp_w5[6] = {{1.0, 3.0, 6.0, 10.0, 15.0, 20.0}};
                g_allocs.store(0, std::memory_order_relaxed);
                g_count_allocs.store(true, std::memory_order_relaxed);
                for (int step = 0; step < 6; ++step) {{
                    auto inp = h.input("x");
                    *static_cast<double*>(inp.data) = inputs[step];
                    inp.mark();
                    h.run();
                    assert(value(h.output("w3")) == exp_w3[step]);
                    assert(value(h.output("w5")) == exp_w5[step]);
                }}
                g_count_allocs.store(false, std::memory_order_relaxed);
                assert(g_allocs.load(std::memory_order_relaxed) == 0);

                assert(value(h.output("gather_dyn")) == 6.0 * 2.5 + 10.5);
                assert(
                    value(h.output("affine"))
                    == 6.0 * static_cast<double>(expected_big) + 1.25
                );
                assert(value(h.output("sb")) == 6.0 * 3.0 + 7.0);
            }}
            {{
                // Same compiled board with swapped runtime bias param keeps NTTP scale=3.0.
                Host h(d, {json.dumps(params_override)});
                auto inp = h.input("x");
                *static_cast<double*>(inp.data) = 4.0;
                inp.mark();
                h.run();
                assert(value(h.output("sb")) == 4.0 * 3.0 - 2.0);
            }}
        }}
        """,
        structural_board=bundle,
    )


def test_shared_board_hides_inline_constexpr_symbols(
    tmp_path: Path, structural_fixture: tuple[Path, Any, Any]
) -> None:
    _root, registry, m = structural_fixture
    with Graph() as g:
        c = m.ConstantF64(42.0)
        g.add_output("answer", c)

    bundle = compile_board(g, registry, name="const_shared", shared=True)
    compile_cpp(
        tmp_path,
        """
        #include <host.hpp>
        #include <dlfcn.h>

        int main(int argc, char** argv) {
            assert(argc == 2);
            void* lib = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
            assert(lib);
            const auto* d = static_cast<const tapeout::abi::Descriptor*>(
                dlsym(lib, "tapeout_board_v2"));
            assert(d);
            {
                Host h(*d);
                assert(value(h.output("answer")) == 42.0);
            }
            assert(dlclose(lib) == 0);
        }
        """,
        shared=True,
        const_shared=bundle,
    )
    darwin = sys.platform == "darwin"
    flags = ["-gUj"] if darwin else ["-D", "--defined-only", "-j"]
    library = tmp_path / "const_shared" / "board.so"
    symbols = subprocess.check_output(["nm", *flags, library], text=True)
    assert symbols.split() == ["_tapeout_board_v2" if darwin else "tapeout_board_v2"]


def test_check_board_validates_nttp_args_and_immutable_in_place(
    structural_fixture: tuple[Path, Any, Any],
) -> None:
    _root, registry, _m = structural_fixture
    empty = ExecutionPlan((), {}, {}, frozenset())

    # Missing required NTTP argument.
    with pytest.raises(ValueError, match="missing required NTTP argument"):
        check_board(
            registry,
            BoardSpec(
                instances={0: Instance("ConstantF64", {})},
                externals={},
                buffers={},
                calls={},
                events={},
                outputs={"v": Ref(OutputRef(0, "output"))},
                entries={"all": Entry(empty, ())},
                propagation=empty,
            ),
        )

    # Raw non-StructuralValue NTTP args fail immediately at Instance construction.
    with pytest.raises(TypeError, match="must be a StructuralValue"):
        Instance("ConstantF64", {}, {"value": 1.0})  # type: ignore[dict-item]

    # Unexpected NTTP argument.
    with pytest.raises(ValueError, match="unexpected NTTP argument"):
        check_board(
            registry,
            BoardSpec(
                instances={
                    0: Instance(
                        "ConstantF64",
                        {},
                        {
                            "value": StructuralScalar("f64", 1.0),
                            "bogus": StructuralScalar("f64", 2.0),
                        },
                    )
                },
                externals={},
                buffers={},
                calls={},
                events={},
                outputs={"v": Ref(OutputRef(0, "output"))},
                entries={"all": Entry(empty, ())},
                propagation=empty,
            ),
        )

    # Mistyped StructuralScalar kind rejected by check_board.
    with pytest.raises(ValueError, match=r"expected f64, got StructuralScalar\('u64'\)"):
        check_board(
            registry,
            BoardSpec(
                instances={0: Instance("ConstantF64", {}, {"value": StructuralScalar("u64", 1)})},
                externals={},
                buffers={},
                calls={},
                events={},
                outputs={"v": Ref(OutputRef(0, "output"))},
                entries={"all": Entry(empty, ())},
                propagation=empty,
            ),
        )

    # Non-finite and lossy integer NTTP values are rejected at StructuralScalar construction.
    with pytest.raises(ValueError, match="finite float"):
        StructuralScalar("f64", math.nan)
    with pytest.raises(ValueError, match="16777217.*f32"):
        StructuralScalar("f32", (1 << 24) + 1)
    f32_over = (((1 << 24) - 1) << 104) + (1 << 102)
    with pytest.raises(ValueError, match=f"{f32_over}.*f32"):
        StructuralScalar("f32", f32_over)
    with pytest.raises(ValueError, match="9007199254740993.*f64"):
        StructuralScalar("f64", (1 << 53) + 1)

    # Placing an immutable ConstOut output in_place inside a buffer is rejected.
    with pytest.raises(ValueError, match="cannot place immutable output"):
        check_board(
            registry,
            BoardSpec(
                instances={0: Instance("ConstantF64", {}, {"value": StructuralScalar("f64", 1.0)})},
                externals={},
                buffers={BufferRef(1): Buffer("F64", 1)},
                calls={},
                events={},
                outputs={"v": Ref(OutputRef(0, "output"))},
                entries={"all": Entry(empty, ())},
                propagation=empty,
                in_place={OutputRef(0, "output"): Ref(BufferRef(1), 0)},
            ),
        )


def test_templated_family_rolling_vector_end_to_end(
    tmp_path: Path, structural_fixture: tuple[Path, Any, Any]
) -> None:
    """RegisterFamily<RollingVector> supports arbitrary vector sizes without pre-instantiation."""
    root, registry, m = structural_fixture
    (tmp_path / "custom_structural.hpp").write_text(
        (root / "custom_structural.hpp").read_text(encoding="utf-8"), encoding="utf-8"
    )

    with Graph() as g:
        x = m.F64.external("x")
        ext_v3 = m.Vec.external("ext_v3", n=3)

        # Two previously unspecified sizes (3 and 5) in one graph; n is inferred by RollingVector
        # and DotVec without being passed at the Python call site.
        v3 = m.FillVec(x=x, n=3)
        roll3 = m.RollingVector(x=v3, window=2)
        dot3 = m.DotVec(a=roll3, b=ext_v3)

        v5 = m.FillVec(x=x, n=5)
        roll5 = m.RollingVector(x=v5, window=3)
        dot5 = m.DotVec(a=roll5, b=v5)

        g.add_output("roll3", roll3)
        g.add_output("dot3", dot3)
        g.add_output("dot5", dot5)

    wire_snap = load_graph_json(g.to_json())
    bundle = compile_board(g, registry, name="family_board", shared=False)
    wire_bundle = compile_board(wire_snap, registry, name="family_board", shared=False)
    assert bundle == wire_bundle
    size_cpp = "::" + registry.type_map()["Vec"].nttp_params[0].cpp_type
    assert (
        f"::struct_test::RollingVector<{size_cpp}{{3ULL}}, {size_cpp}{{2ULL}}>"
        in bundle["board_layout.hpp"]
    )
    assert (
        f"::struct_test::RollingVector<{size_cpp}{{5ULL}}, {size_cpp}{{3ULL}}>"
        in bundle["board_layout.hpp"]
    )
    assert f"::struct_test::Vec<{size_cpp}{{3ULL}}>" in bundle["board_layout.hpp"]
    assert f"::struct_test::Vec<{size_cpp}{{5ULL}}>" in bundle["board_layout.hpp"]

    compile_cpp(
        tmp_path,
        """
        #include <host.hpp>
        #include "custom_structural.hpp"
        #include <cassert>

        int main() {
            const auto& d = lookup("family_board");
            Host h(d);

            auto ext = h.input("ext_v3");
            *static_cast<struct_test::Vec<3>*>(ext.data) = struct_test::Vec<3>{{1.0, 2.0, 3.0}};
            ext.mark();

            // Step 1: x = 1.0 -> v3 = [1, 2, 3], roll3 = [1, 2, 3], dot3 = 1+4+9 = 14
            //                    v5 = [1, 2, 3, 4, 5], roll5 = [1, 2, 3, 4, 5], dot5 = 55
            {
                auto inp = h.input("x");
                *static_cast<double*>(inp.data) = 1.0;
                inp.mark();
                h.run();
                const auto& r3 = *static_cast<const struct_test::Vec<3>*>(h.output("roll3").data);
                assert(r3.data[0] == 1.0 && r3.data[1] == 2.0 && r3.data[2] == 3.0);
                assert(value(h.output("dot3")) == 14.0);
                assert(value(h.output("dot5")) == 55.0);
            }
            // Step 2: x = 2.0 -> v3 = [2, 4, 6], roll3 (window=2) = [3, 6, 9], dot3 = 42
            //                    v5 = [2..10], roll5 = [3, 6, 9, 12, 15], dot5 = 3*55*2 = 330
            {
                auto inp = h.input("x");
                *static_cast<double*>(inp.data) = 2.0;
                inp.mark();
                h.run();
                const auto& r3 = *static_cast<const struct_test::Vec<3>*>(h.output("roll3").data);
                assert(r3.data[0] == 3.0 && r3.data[1] == 6.0 && r3.data[2] == 9.0);
                assert(value(h.output("dot3")) == 42.0);
                assert(value(h.output("dot5")) == 330.0);
            }
            // Step 3: x = 4.0 -> v3 = [4, 8, 12], roll3 (window=2) = [6, 12, 18], dot3 = 84
            //                    v5 = [4..20], roll5 (window=3) = [7, 14, 21, 28, 35],
            //                    dot5 = 7 * 4 * 55 = 1540
            {
                auto inp = h.input("x");
                *static_cast<double*>(inp.data) = 4.0;
                inp.mark();
                h.run();
                const auto& r3 = *static_cast<const struct_test::Vec<3>*>(h.output("roll3").data);
                assert(r3.data[0] == 6.0 && r3.data[1] == 12.0 && r3.data[2] == 18.0);
                assert(value(h.output("dot3")) == 84.0);
                assert(value(h.output("dot5")) == 1540.0);
            }
        }
        """,
        family_board=bundle,
    )


def test_rolling_vector_from_external_tensor_over_stdio(
    tmp_path: Path, structural_fixture: tuple[Path, Any, Any]
) -> None:
    root, registry, m = structural_fixture
    (tmp_path / "custom_structural.hpp").symlink_to(root / "custom_structural.hpp")

    with Graph() as g:
        vectors = m.Vec.external_tensor("vectors", (2,), n=3)
        g.add_output("rolling", m.RollingVector(x=vectors[1], window=5))

    bundle = compile_board(g, registry, name="rolling_board")
    assert bundle == compile_board(load_graph_json(g.to_json()), registry, name="rolling_board")

    run = build_server(tmp_path, bundle, main=Path(__file__).with_name("vec_server.cpp"))
    commands: list[dict[str, Any]] = []
    expected: list[dict[str, Any]] = []
    for sample, total in (
        ([1, 10, -2], [1, 10, -2]),
        ([2, 10, 3], [3, 20, 1]),
        ([3, 10, -4], [6, 30, -3]),
        ([4, 10, 5], [10, 40, 2]),
        ([5, 10, -6], [15, 50, -4]),
        ([6, 10, 7], [20, 50, 5]),  # Evicts the first vector.
    ):
        values = [{"data": [100, 200, 300]}, {"data": sample}]
        commands.extend([
            {"cmd": "set_external", "name": "vectors", "value": values},
            {"cmd": "call"},
            {"cmd": "get_output", "name": "rolling"},
        ])
        expected.extend([
            {"status": "ok"},
            {"status": "ok"},
            {"status": "ok", "data": {"data": total}},
        ])

    assert run(commands) == expected


def _compile_init_expect_failure(tmp_path: Path, bundle: dict[str, str]) -> str:
    """Compile generated init.cpp directly and return stderr after asserting compile failure."""
    from tests.emit import _CPP, _compiler

    board_dir = tmp_path / "board"
    board_dir.mkdir(exist_ok=True)
    for filename, text in bundle.items():
        (board_dir / filename).write_text(text, encoding="utf-8")
    proc = subprocess.run(
        [
            *_compiler(),
            "-Wall",
            "-Wextra",
            "-Wpedantic",
            "-Werror",
            "-iquote",
            str(board_dir),
            f"-I{tmp_path}",
            f"-I{_CPP / 'include'}",
            "-c",
            str(board_dir / "init.cpp"),
            "-o",
            str(board_dir / "init.o"),
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0, "expected init.cpp compilation to fail loudly"
    return proc.stderr


def test_specialization_drift_fails_compilation(tmp_path: Path) -> None:
    """Specialization adding init() beyond the family contract fails at compile time."""
    (tmp_path / "drift.hpp").write_text(
        """\
#pragma once
#include <cstddef>
#include <tapeout/node.hpp>

namespace drift_test {

template <std::size_t N>
struct Drifting {
    int state = 0;
    void compute(tapeout::In<double, "x"> x, tapeout::Out<double, "out"> out) {
        out.set(*x + static_cast<double>(state));
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, Drifting, compute)>;
};

// Specialization <5> drifts from the primary family by adding an init() method!
template <>
struct Drifting<5> {
    int state = 0;
    static Drifting init() { return Drifting{10}; }
    void compute(tapeout::In<double, "x"> x, tapeout::Out<double, "out"> out) {
        out.set(*x + static_cast<double>(state));
    }
    using tapeout_methods = tapeout::methods<
        TAPEOUT_METHOD(init, Drifting, init),
        TAPEOUT_METHOD(compute, Drifting, compute)>;
};

}  // namespace drift_test

TAPEOUT_TEMPLATE(drift_test::Drifting, "drift.hpp",
                 tapeout::Nttp<std::size_t, "n",
                               tapeout::min_inc<std::size_t>(1)>);
""",
        encoding="utf-8",
    )
    reg_path = dump_registry(
        tmp_path,
        """\
#include "drift.hpp"
#include <tapeout/registry.hpp>
#include <iostream>
static const tapeout::RegisterFamily<drift_test::Drifting> r_drift{};
int main() { return tapeout::dump_registry(std::cout, std::cerr); }
""",
    )
    registry = load_registry_schema(reg_path)
    with Graph() as g:
        g.declare_scalar_external("x", "F64")
        nid = g.add_node(
            NodeCall(
                "Drifting",
                inputs=(("x", ExternalRef("x")),),
                nttp_args=(("n", StructuralScalar("u64", 5)),),
            )
        )
        g.add_output_ref("out", OutputRef(nid, "out"), type_name="F64")

    bundle = compile_board(g, registry, name="drift_board", shared=False)
    stderr = _compile_init_expect_failure(tmp_path, bundle)
    assert "specialization method count does not match registry family contract" in stderr


def test_stale_header_nttp_mismatch_fails_compilation(tmp_path: Path) -> None:
    """Stale headers narrowing a scalar NTTP or NTTP struct field fail loudly at compile time."""
    header_v1 = """\
#pragma once
#include <cstdint>
#include <tapeout/node.hpp>

namespace stale_test {

struct Cfg {
    std::uint64_t limit;
};

}  // namespace stale_test

TAPEOUT_TYPE(stale_test::Cfg, "stale.hpp");

namespace stale_test {

template <Cfg C>
struct UseCfg {
    static void compute(tapeout::In<double, "x"> x, tapeout::Out<double, "out"> out) {
        out.set(*x + static_cast<double>(C.limit));
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, UseCfg, compute)>;
};

template <double Gain>
struct UseGain {
    static void compute(tapeout::In<double, "x"> x, tapeout::Out<double, "out"> out) {
        out.set(*x * Gain);
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, UseGain, compute)>;
};

}  // namespace stale_test

TAPEOUT_TEMPLATE(stale_test::UseCfg, "stale.hpp",
                 tapeout::Nttp<stale_test::Cfg, "cfg">);
TAPEOUT_TEMPLATE(stale_test::UseGain, "stale.hpp",
                 tapeout::Nttp<double, "gain">);
"""
    (tmp_path / "stale.hpp").write_text(header_v1, encoding="utf-8")
    reg_path = dump_registry(
        tmp_path,
        """\
#include "stale.hpp"
#include <tapeout/registry.hpp>
#include <iostream>
static const tapeout::RegisterFamily<stale_test::UseCfg> r_cfg{};
static const tapeout::RegisterFamily<stale_test::UseGain> r_gain{};
int main() { return tapeout::dump_registry(std::cout, std::cerr); }
""",
    )
    registry = load_registry_schema(reg_path)

    # Case 1: struct field narrowed from std::uint64_t to std::uint32_t with value 2^32 + 1.
    case1_dir = tmp_path / "case_struct"
    case1_dir.mkdir()
    (case1_dir / "stale.hpp").write_text(
        header_v1.replace("std::uint64_t limit;", "std::uint32_t limit;"),
        encoding="utf-8",
    )
    with Graph() as g1:
        g1.declare_scalar_external("x", "F64")
        n1 = g1.add_node(
            NodeCall(
                "UseCfg",
                inputs=(("x", ExternalRef("x")),),
                nttp_args=(
                    ("cfg", StructuralStruct((("limit", StructuralScalar("u64", (1 << 32) + 1)),))),
                ),
            )
        )
        g1.add_output_ref("out", OutputRef(n1, "out"), type_name="F64")
    bundle1 = compile_board(g1, registry, name="stale_struct", shared=False)
    stderr1 = _compile_init_expect_failure(case1_dir, bundle1)
    assert (
        "NTTP struct field type does not match registry" in stderr1
        or "narrowing" in stderr1.lower()
    )

    # Case 1b: struct field narrowed from std::uint64_t to std::uint32_t with small value 1
    # (not a narrowing error on its own — caught specifically by verify_nttp_field_type).
    with Graph() as g1b:
        g1b.declare_scalar_external("x", "F64")
        n1b = g1b.add_node(
            NodeCall(
                "UseCfg",
                inputs=(("x", ExternalRef("x")),),
                nttp_args=(("cfg", StructuralStruct((("limit", StructuralScalar("u64", 1)),))),),
            )
        )
        g1b.add_output_ref("out", OutputRef(n1b, "out"), type_name="F64")
    bundle1b = compile_board(g1b, registry, name="stale_struct_small", shared=False)
    stderr1b = _compile_init_expect_failure(case1_dir, bundle1b)
    assert "NTTP struct field type does not match registry" in stderr1b

    # Case 2a: scalar NTTP narrowed from double to float (rejected by C++20 narrowing or
    # verify_nttp_scalar_arg — never silently narrowed).
    case2_dir = tmp_path / "case_scalar"
    case2_dir.mkdir()
    (case2_dir / "stale.hpp").write_text(
        header_v1.replace("template <double Gain>", "template <float Gain>").replace(
            'tapeout::Nttp<double, "gain">', 'tapeout::Nttp<float, "gain">'
        ),
        encoding="utf-8",
    )
    with Graph() as g2:
        g2.declare_scalar_external("x", "F64")
        n2 = g2.add_node(
            NodeCall(
                "UseGain",
                inputs=(("x", ExternalRef("x")),),
                nttp_args=(("gain", StructuralScalar("f64", 1.5)),),
            )
        )
        g2.add_output_ref("out", OutputRef(n2, "out"), type_name="F64")
    bundle2 = compile_board(g2, registry, name="stale_scalar", shared=False)
    stderr2 = _compile_init_expect_failure(case2_dir, bundle2)
    assert (
        "scalar NTTP type does not match registry" in stderr2
        or "converted constant expression" in stderr2
        or "narrowing" in stderr2.lower()
    )

    # Case 2b: scalar NTTP changed from uint64_t to int64_t with small value 5
    # (converts cleanly in C++20 — caught specifically by verify_nttp_scalar_arg).
    case3_dir = tmp_path / "case_scalar_sign"
    case3_dir.mkdir()
    (case3_dir / "stale.hpp").write_text(
        header_v1.replace("template <double Gain>", "template <std::int64_t Gain>").replace(
            'tapeout::Nttp<double, "gain">', 'tapeout::Nttp<std::int64_t, "gain">'
        ),
        encoding="utf-8",
    )
    # Dump a u64 registry then compile against an i64 header.
    reg_u64_dir = tmp_path / "case_u64_reg"
    reg_u64_dir.mkdir()
    u64_hdr = header_v1.replace("template <double Gain>", "template <std::uint64_t Gain>").replace(
        'tapeout::Nttp<double, "gain">', 'tapeout::Nttp<std::uint64_t, "gain">'
    )
    (reg_u64_dir / "stale.hpp").write_text(u64_hdr, encoding="utf-8")
    reg_u64 = load_registry_schema(
        dump_registry(
            reg_u64_dir,
            """\
#include "stale.hpp"
#include <tapeout/registry.hpp>
#include <iostream>
static const tapeout::RegisterFamily<stale_test::UseGain> r_gain{};
int main() { return tapeout::dump_registry(std::cout, std::cerr); }
""",
        )
    )
    with Graph() as g3:
        g3.declare_scalar_external("x", "F64")
        n3 = g3.add_node(
            NodeCall(
                "UseGain",
                inputs=(("x", ExternalRef("x")),),
                nttp_args=(("gain", StructuralScalar("u64", 5)),),
            )
        )
        g3.add_output_ref("out", OutputRef(n3, "out"), type_name="F64")
    bundle3 = compile_board(g3, reg_u64, name="stale_sign", shared=False)
    stderr3 = _compile_init_expect_failure(case3_dir, bundle3)
    assert "scalar NTTP type does not match registry" in stderr3


def _compile_init_expect_success(tmp_path: Path, bundle: dict[str, str]) -> None:
    """Compile generated init.cpp directly and assert zero errors."""
    from tests.emit import _CPP, _compiler

    board_dir = tmp_path / "board_ok"
    board_dir.mkdir(exist_ok=True)
    for filename, text in bundle.items():
        (board_dir / filename).write_text(text, encoding="utf-8")
    proc = subprocess.run(
        [
            *_compiler(),
            "-Wall",
            "-Wextra",
            "-Wpedantic",
            "-Werror",
            "-iquote",
            str(board_dir),
            f"-I{tmp_path}",
            f"-I{_CPP / 'include'}",
            "-c",
            str(board_dir / "init.cpp"),
            "-o",
            str(board_dir / "init.o"),
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"expected init.cpp to compile cleanly:\n{proc.stderr}"


def test_swapped_same_typed_nttp_params_fail_compilation_with_positive_control(
    tmp_path: Path,
) -> None:
    """Reordering same-typed NTTP parameters (Fast, Slow -> Slow, Fast) fails loudly."""
    header_orig = """\
#pragma once
#include <cstddef>
#include <tapeout/node.hpp>

namespace swap_test {

template <std::size_t Fast, std::size_t Slow>
struct MovingAveragePair {
    static void compute(tapeout::In<double, "x"> x, tapeout::Out<double, "out"> out) {
        out.set(*x + static_cast<double>(Fast) * 1000.0 + static_cast<double>(Slow));
    }
    using tapeout_methods = tapeout::methods<
        TAPEOUT_METHOD(compute, MovingAveragePair, compute)>;
};

}  // namespace swap_test

TAPEOUT_TEMPLATE(swap_test::MovingAveragePair, "swap.hpp",
                 tapeout::Nttp<std::size_t, "fast", tapeout::min_inc<std::size_t>(1)>,
                 tapeout::Nttp<std::size_t, "slow", tapeout::min_inc<std::size_t>(1)>);
"""
    (tmp_path / "swap.hpp").write_text(header_orig, encoding="utf-8")
    reg_path = dump_registry(
        tmp_path,
        """\
#include "swap.hpp"
#include <tapeout/registry.hpp>
#include <iostream>
static const tapeout::RegisterFamily<swap_test::MovingAveragePair> r_ma{};
int main() { return tapeout::dump_registry(std::cout, std::cerr); }
""",
    )
    registry = load_registry_schema(reg_path)
    with Graph() as g:
        g.declare_scalar_external("x", "F64")
        nid = g.add_node(
            NodeCall(
                "MovingAveragePair",
                inputs=(("x", ExternalRef("x")),),
                nttp_args=(
                    ("fast", StructuralScalar("u64", 5)),
                    ("slow", StructuralScalar("u64", 100)),
                ),
            )
        )
        g.add_output_ref("out", OutputRef(nid, "out"), type_name="F64")

    bundle = compile_board(g, registry, name="swap_board", shared=False)

    # Positive control: original (fast, slow) header compiles cleanly.
    _compile_init_expect_success(tmp_path, bundle)

    # Reordered (slow, fast) header must fail loudly at compile time.
    swapped_dir = tmp_path / "swapped"
    swapped_dir.mkdir()
    header_swapped = header_orig.replace(
        "template <std::size_t Fast, std::size_t Slow>",
        "template <std::size_t Slow, std::size_t Fast>",
    ).replace(
        'tapeout::Nttp<std::size_t, "fast", tapeout::min_inc<std::size_t>(1)>,\n'
        '                 tapeout::Nttp<std::size_t, "slow", tapeout::min_inc<std::size_t>(1)>',
        'tapeout::Nttp<std::size_t, "slow", tapeout::min_inc<std::size_t>(1)>,\n'
        '                 tapeout::Nttp<std::size_t, "fast", tapeout::min_inc<std::size_t>(1)>',
    )
    (swapped_dir / "swap.hpp").write_text(header_swapped, encoding="utf-8")
    stderr = _compile_init_expect_failure(swapped_dir, bundle)
    assert "NTTP parameter name/order does not match registry" in stderr


def test_throwing_destructor_specialization_fails_compilation_with_positive_control(
    tmp_path: Path,
) -> None:
    """A specialization with noexcept(false) destructor fails even if probes passed registration."""
    (tmp_path / "dtor.hpp").write_text(
        """\
#pragma once
#include <cstddef>
#include <tapeout/node.hpp>

namespace dtor_test {

template <std::size_t N>
struct MaybeThrowDtor {
    double acc = 0.0;
    ~MaybeThrowDtor() noexcept(N != 5) {}
    void compute(tapeout::In<double, "x"> x, tapeout::Out<double, "out"> out) {
        acc += *x;
        out.set(acc);
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, MaybeThrowDtor, compute)>;
};

}  // namespace dtor_test

TAPEOUT_TEMPLATE(dtor_test::MaybeThrowDtor, "dtor.hpp",
                 tapeout::Nttp<std::size_t, "n", tapeout::min_inc<std::size_t>(1)>);
""",
        encoding="utf-8",
    )
    reg_path = dump_registry(
        tmp_path,
        """\
#include "dtor.hpp"
#include <tapeout/registry.hpp>
#include <iostream>
static const tapeout::RegisterFamily<dtor_test::MaybeThrowDtor> r_dtor{};
int main() { return tapeout::dump_registry(std::cout, std::cerr); }
""",
    )
    registry = load_registry_schema(reg_path)

    # Positive control: N=3 has noexcept(true) destructor and compiles cleanly.
    with Graph() as g_ok:
        g_ok.declare_scalar_external("x", "F64")
        n_ok = g_ok.add_node(
            NodeCall(
                "MaybeThrowDtor",
                inputs=(("x", ExternalRef("x")),),
                nttp_args=(("n", StructuralScalar("u64", 3)),),
            )
        )
        g_ok.add_output_ref("out", OutputRef(n_ok, "out"), type_name="F64")
    _compile_init_expect_success(
        tmp_path, compile_board(g_ok, registry, name="dtor_ok", shared=False)
    )

    # N=5 has noexcept(false) destructor and MUST fail compile-time verification.
    with Graph() as g_bad:
        g_bad.declare_scalar_external("x", "F64")
        n_bad = g_bad.add_node(
            NodeCall(
                "MaybeThrowDtor",
                inputs=(("x", ExternalRef("x")),),
                nttp_args=(("n", StructuralScalar("u64", 5)),),
            )
        )
        g_bad.add_output_ref("out", OutputRef(n_bad, "out"), type_name="F64")
    stderr = _compile_init_expect_failure(
        tmp_path, compile_board(g_bad, registry, name="dtor_bad", shared=False)
    )
    assert "destructor must be noexcept" in stderr


def test_nttp_subclass_field_serializer_emits_identical_live_and_wire_bundles(
    structural_fixture: tuple[Path, Any, Any],
) -> None:
    """A Pydantic @field_serializer on an NTTP struct subclass never alters emitted C++."""
    from pydantic import field_serializer

    _root, registry, m = structural_fixture
    affine_base: Any = m.AffineCfg

    class CustomAffineCfg(affine_base):  # type: ignore[misc]
        @field_serializer("low")
        def serialize_low(self, value: int) -> int:
            return value + 1

    with Graph() as g:
        x = m.F64.external("x")
        cfg = CustomAffineCfg(scale=2.0, offset=1.5, low=7, high=9, enabled=True)
        out = m.AffineStructConst(x=x, cfg=cfg)
        g.add_output("out", out)

    wire_snap = load_graph_json(g.to_json())
    live_bundle = compile_board(g, registry, name="ser_board", shared=False)
    wire_bundle = compile_board(wire_snap, registry, name="ser_board", shared=False)
    assert live_bundle == wire_bundle
    assert ".low = ::std::int64_t{7LL}" in live_bundle["init.cpp"]
    assert ".low = ::std::int64_t{8LL}" not in live_bundle["init.cpp"]


def _import_generated(tmp_path: Path, name: str, code: str) -> Any:
    path = tmp_path / f"{name}.py"
    path.write_text(code, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _matrix_header(*, swapped: bool) -> str:
    if not swapped:
        mat_tpl = "template <std::size_t Rows, std::size_t Cols>"
        mat_nttp = (
            'tapeout::Nttp<std::size_t, "rows", tapeout::min_inc<std::size_t>(1)>,\n'
            '                 tapeout::Nttp<std::size_t, "cols", tapeout::min_inc<std::size_t>(1)>'
        )
        mat_use = "Matrix<Rows, Cols>"
    else:
        mat_tpl = "template <std::size_t Cols, std::size_t Rows>"
        mat_nttp = (
            'tapeout::Nttp<std::size_t, "cols", tapeout::min_inc<std::size_t>(1)>,\n'
            '                 tapeout::Nttp<std::size_t, "rows", tapeout::min_inc<std::size_t>(1)>'
        )
        mat_use = "Matrix<Cols, Rows>"
    return f"""\
#pragma once
#include <array>
#include <cstddef>
#include <limits>
#include <tapeout/node.hpp>

namespace mat_test {{

{mat_tpl}
struct Matrix {{
    std::array<double, Rows * Cols> data{{}};
}};

}}  // namespace mat_test

template <std::size_t A, std::size_t B>
struct tapeout::ValueSpec<mat_test::Matrix<A, B>> {{
    static constexpr mat_test::Matrix<A, B> invalid() noexcept {{
        mat_test::Matrix<A, B> m{{}};
        m.data.fill(std::numeric_limits<double>::quiet_NaN());
        return m;
    }}
    static constexpr void invalidate(mat_test::Matrix<A, B>& m) noexcept {{
        m.data.fill(std::numeric_limits<double>::quiet_NaN());
    }}
    static constexpr bool is_valid(const mat_test::Matrix<A, B>& m) noexcept {{
        return m.data[0] == m.data[0];
    }}
}};

template <std::size_t A, std::size_t B>
struct tapeout::AlwaysLoadable<mat_test::Matrix<A, B>> : std::true_type {{}};

TAPEOUT_TEMPLATE(mat_test::Matrix, "mat.hpp",
                 {mat_nttp});

namespace mat_test {{

template <std::size_t Rows, std::size_t Cols>
struct MatSum {{
    static void compute(tapeout::In<{mat_use}, "m"> m, tapeout::Out<double, "out"> out) {{
        double acc = 0.0;
        for (double v : (*m).data) acc += v;
        out.set(acc);
    }}
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, MatSum, compute)>;
}};

}}  // namespace mat_test

TAPEOUT_TEMPLATE(mat_test::MatSum, "mat.hpp",
                 tapeout::Nttp<std::size_t, "rows", tapeout::min_inc<std::size_t>(1)>,
                 tapeout::Nttp<std::size_t, "cols", tapeout::min_inc<std::size_t>(1)>);
"""


def _matrix_registry(directory: Path, *, swapped: bool) -> RegistrySpec:
    (directory / "mat.hpp").write_text(_matrix_header(swapped=swapped), encoding="utf-8")
    reg_path = dump_registry(
        directory,
        """\
#include "mat.hpp"
#include <tapeout/registry.hpp>
#include <iostream>
static const tapeout::RegisterFamily<mat_test::MatSum> r_sum{};
int main() { return tapeout::dump_registry(std::cout, std::cerr); }
""",
    )
    return load_registry_schema(reg_path)


@pytest.fixture(scope="module")
def matrix_fixture(tmp_path_factory: pytest.TempPathFactory) -> tuple[RegistrySpec, Any]:
    root = tmp_path_factory.mktemp("matrix")
    registry = _matrix_registry(root, swapped=False)
    return registry, _import_generated(root, "mat_orig_mod", generate_bundle(registry))


def test_shared_board_binds_concrete_value_types(
    tmp_path: Path, matrix_fixture: tuple[RegistrySpec, Any]
) -> None:
    registry, mod = matrix_fixture
    (tmp_path / "mat.hpp").write_text(_matrix_header(swapped=False), encoding="utf-8")
    with Graph() as g:
        g.add_output("one", mod.Matrix.external("m", rows=3, cols=5))
        g.add_output("many", mod.Matrix.external_tensor("batch", (2,), rows=3, cols=5))

    compile_cpp(
        tmp_path,
        """
        #include <tapeout/board.hpp>
        #include "mat.hpp"
        #include <cassert>
        #include <stdexcept>

        int main(int argc, char** argv) {
            using M = mat_test::Matrix<3, 5>;
            using Transposed = mat_test::Matrix<5, 3>;
            assert(argc == 2);
            auto board = tapeout::Board::load(argv[1]);
            for (const auto& port : board.inputs()) {
                assert(port.type == "Matrix<3,5>");
                assert(port.count == (port.name == "batch" ? 2 : 0));
                assert(!port.is_event);
            }
            for (const auto& port : board.outputs()) {
                assert(port.type == "Matrix<3,5>");
                assert(port.count == (port.name == "many" ? 2 : 0));
                assert(port.is_event);
            }
            auto one = board.event<M>("one");
            auto many = board.event_buffer<M>("many");
            board.input<M>("m").set(M{{7}});
            assert(one.fired() && (*one).data[0] == 7 && !many.fired());
            auto batch = board.input_buffer<M>("batch");
            batch.values()[1] = M{{9}};
            batch.mark();
            assert(many.fired() && many.values()[1].data[0] == 9);

            try {
                board.input<Transposed>("m");
                assert(false);
            } catch (const std::invalid_argument&) {}
            try {
                board.input_buffer<Transposed>("batch");
                assert(false);
            } catch (const std::invalid_argument&) {}
        }
        """,
        shared=True,
        link_host=True,
        matrix=compile_board(g, registry, shared=True),
    )


def test_swapped_value_template_params_fail_compilation_for_external_buffer_and_port(
    tmp_path: Path, matrix_fixture: tuple[RegistrySpec, Any]
) -> None:
    """Boundary 2: Matrix<Rows, Cols> -> <Cols, Rows> header swap fails for externals,
    buffers, and node ports, with original header passing as positive control."""
    registry, mod = matrix_fixture
    orig_dir = tmp_path / "orig"
    orig_dir.mkdir()
    (orig_dir / "mat.hpp").write_text(_matrix_header(swapped=False), encoding="utf-8")

    # Case A: external + buffer element + node port using Matrix<3, 5>.
    with Graph() as g_full:
        m_ext = mod.Matrix.external("m_ext", rows=3, cols=5)
        m_buf = mod.Matrix.external_tensor("m_buf", (2,), rows=3, cols=5)
        s1 = mod.MatSum(m=m_ext)
        s2 = mod.MatSum(m=m_buf[0])
        g_full.add_output("s1", s1)
        g_full.add_output("s2", s2)
        g_full.add_output("m_out", m_ext)

    bundle_full = compile_board(g_full, registry, name="mat_full", shared=False)
    # Positive control: original Matrix<Rows, Cols> header compiles cleanly.
    _compile_init_expect_success(orig_dir, bundle_full)

    # Case B: external-only board (no node at all — verifies value specialization directly).
    with Graph() as g_ext_only:
        m_only = mod.Matrix.external("m_only", rows=3, cols=5)
        g_ext_only.add_output("m_only_out", m_only)

    bundle_ext_only = compile_board(g_ext_only, registry, name="mat_ext_only", shared=False)
    _compile_init_expect_success(orig_dir, bundle_ext_only)

    # Reordered value header: Matrix<Cols, Rows> MUST fail compilation for both bundles
    # with diagnostic naming Matrix and parameter 0 (rows: u64).
    swapped_dir = tmp_path / "swapped"
    swapped_dir.mkdir()
    (swapped_dir / "mat.hpp").write_text(_matrix_header(swapped=True), encoding="utf-8")

    for name, bundle in (("full", bundle_full), ("ext_only", bundle_ext_only)):
        case_dir = swapped_dir / name
        case_dir.mkdir()
        (case_dir / "mat.hpp").write_text(_matrix_header(swapped=True), encoding="utf-8")
        stderr = _compile_init_expect_failure(case_dir, bundle)
        assert "NTTP parameter name/order does not match registry" in stderr
        assert "Matrix" in stderr
        assert "rows" in stderr


def test_stale_bindings_against_matching_reordered_registry_and_headers_caught_in_prep(
    tmp_path: Path, matrix_fixture: tuple[RegistrySpec, Any]
) -> None:
    """Boundary 1 end-to-end: old Matrix<Rows, Cols> bindings vs NEW matching registry+headers
    for Matrix<Cols, Rows> fail in compile_board/prepare_graph before any C++ is emitted."""
    from tapeout.prep import GraphValidationError

    _, old_mod = matrix_fixture

    with Graph() as g:
        m = old_mod.Matrix.external("m", rows=3, cols=5)
        s = old_mod.MatSum(m=m)
        g.add_output("s", s)

    wire_snap = load_graph_json(g.to_json())

    # New C++ header AND freshly dumped new registry both have Matrix<Cols, Rows>.
    new_reg = _matrix_registry(tmp_path, swapped=True)

    for target in (g, wire_snap):
        with pytest.raises(GraphValidationError) as exc_info:
            compile_board(target, new_reg, name="stale_mat", shared=False)
        msg = str(exc_info.value)
        assert "Template contract mismatch: value family 'Matrix'" in msg
        assert "parameter 0: expected rows (u64), found cols (u64)" in msg
        assert "parameter 1: expected cols (u64), found rows (u64)" in msg


def test_stale_header_added_defaulted_nttp_struct_field_fails_compilation_with_positive_control(
    tmp_path: Path,
) -> None:
    """Adding a defaulted field to an NTTP struct fails compilation for node & value families."""

    def _cfg_header(*, extra_defaulted: bool) -> str:
        extra_field = "    bool normalize = true;\n" if extra_defaulted else ""
        return f"""\
#pragma once
#include <cstdint>
#include <limits>
#include <tapeout/node.hpp>
#include <tapeout/value.hpp>

namespace arity_test {{

struct Cfg {{
    std::uint64_t window;
{extra_field}}};

}}  // namespace arity_test

TAPEOUT_TYPE(arity_test::Cfg, "cfg.hpp");

namespace arity_test {{

template <Cfg C>
struct CfgVal {{
    double v = 0.0;
}};

}}  // namespace arity_test

template <arity_test::Cfg C>
struct tapeout::ValueSpec<arity_test::CfgVal<C>> {{
    static constexpr arity_test::CfgVal<C> invalid() noexcept {{
        return arity_test::CfgVal<C>{{std::numeric_limits<double>::quiet_NaN()}};
    }}
    static constexpr void invalidate(arity_test::CfgVal<C>& x) noexcept {{
        x.v = std::numeric_limits<double>::quiet_NaN();
    }}
    static constexpr bool is_valid(const arity_test::CfgVal<C>& x) noexcept {{
        return x.v == x.v;
    }}
}};

template <arity_test::Cfg C>
struct tapeout::AlwaysLoadable<arity_test::CfgVal<C>> : std::true_type {{}};

TAPEOUT_TEMPLATE(arity_test::CfgVal, "cfg.hpp",
                 tapeout::Nttp<arity_test::Cfg, "cfg">);

namespace arity_test {{

template <Cfg C>
struct UseCfg {{
    static void compute(tapeout::In<double, "x"> x, tapeout::Out<double, "out"> out) {{
        out.set(*x + static_cast<double>(C.window));
    }}
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, UseCfg, compute)>;
}};

template <Cfg C>
struct ReadCfgVal {{
    static void compute(tapeout::In<CfgVal<C>, "v"> v, tapeout::Out<double, "out"> out) {{
        out.set((*v).v + static_cast<double>(C.window));
    }}
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, ReadCfgVal, compute)>;
}};

}}  // namespace arity_test

TAPEOUT_TEMPLATE(arity_test::UseCfg, "cfg.hpp",
                 tapeout::Nttp<arity_test::Cfg, "cfg">);
TAPEOUT_TEMPLATE(arity_test::ReadCfgVal, "cfg.hpp",
                 tapeout::Nttp<arity_test::Cfg, "cfg">);
"""

    orig_dir = tmp_path / "orig"
    orig_dir.mkdir()
    (orig_dir / "cfg.hpp").write_text(_cfg_header(extra_defaulted=False), encoding="utf-8")
    registry = load_registry_schema(
        dump_registry(
            orig_dir,
            """\
#include "cfg.hpp"
#include <tapeout/registry.hpp>
#include <iostream>
static const tapeout::RegisterFamily<arity_test::UseCfg> r_node{};
static const tapeout::RegisterFamily<arity_test::ReadCfgVal> r_val{};
int main() { return tapeout::dump_registry(std::cout, std::cerr); }
""",
        )
    )
    mod = _import_generated(tmp_path, "cfg_arity_bindings", generate_bundle(registry))

    with Graph() as g_node:
        x = mod.F64.external("x")
        y = mod.UseCfg(x=x, cfg=mod.Cfg(window=4))
        g_node.add_output("out", y)
    bundle_node = compile_board(g_node, registry, name="cfg_node_board", shared=False)

    with Graph() as g_val:
        v = mod.CfgVal.external("v", cfg=mod.Cfg(window=4))
        g_val.add_output("v_out", v)
    bundle_val = compile_board(g_val, registry, name="cfg_val_board", shared=False)

    # Positive controls: matching header compiles cleanly with -Wall -Wextra -Wpedantic -Werror.
    _compile_init_expect_success(orig_dir, bundle_node)
    _compile_init_expect_success(orig_dir, bundle_val)

    # Stale header adding `bool normalize = true;` must fail compile-time arity verification.
    for label, bundle in (("node", bundle_node), ("val", bundle_val)):
        stale_dir = tmp_path / f"stale_{label}"
        stale_dir.mkdir()
        (stale_dir / "cfg.hpp").write_text(_cfg_header(extra_defaulted=True), encoding="utf-8")
        stderr = _compile_init_expect_failure(stale_dir, bundle)
        assert "NTTP struct has extra/defaulted fields not present in registry" in stderr


def test_stale_header_nttp_bounds_change_fails_compilation_with_positive_control(
    tmp_path: Path,
) -> None:
    """Tightening declared NttpBounds fails compilation; probe-only changes still pass."""

    def _bounds_header(*, min_val: int, probes: tuple[int, int]) -> str:
        p0, p1 = probes
        return f"""\
#pragma once
#include <cstddef>
#include <limits>
#include <tapeout/node.hpp>
#include <tapeout/value.hpp>

namespace bounds_test {{

template <std::size_t N>
struct BoundedVal {{
    double v = static_cast<double>(N);
}};

}}  // namespace bounds_test

template <std::size_t N>
struct tapeout::ValueSpec<bounds_test::BoundedVal<N>> {{
    static constexpr bounds_test::BoundedVal<N> invalid() noexcept {{
        return bounds_test::BoundedVal<N>{{std::numeric_limits<double>::quiet_NaN()}};
    }}
    static constexpr void invalidate(bounds_test::BoundedVal<N>& x) noexcept {{
        x.v = std::numeric_limits<double>::quiet_NaN();
    }}
    static constexpr bool is_valid(const bounds_test::BoundedVal<N>& x) noexcept {{
        return x.v == x.v;
    }}
}};

template <std::size_t N>
struct tapeout::AlwaysLoadable<bounds_test::BoundedVal<N>> : std::true_type {{}};

TAPEOUT_TEMPLATE(
    bounds_test::BoundedVal, "bounds.hpp",
    tapeout::Nttp<std::size_t, "n",
                  tapeout::min_inc<std::size_t>({min_val}).with_probes({p0}, {p1})>);

namespace bounds_test {{

template <std::size_t N>
struct BoundedNode {{
    static void compute(tapeout::In<double, "x"> x, tapeout::Out<double, "out"> out) {{
        out.set(*x + static_cast<double>(N));
    }}
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, BoundedNode, compute)>;
}};

template <std::size_t N>
struct ReadBoundedVal {{
    static void compute(tapeout::In<BoundedVal<N>, "v"> v, tapeout::Out<double, "out"> out) {{
        out.set((*v).v + static_cast<double>(N));
    }}
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, ReadBoundedVal, compute)>;
}};

}}  // namespace bounds_test

TAPEOUT_TEMPLATE(
    bounds_test::BoundedNode, "bounds.hpp",
    tapeout::Nttp<std::size_t, "n",
                  tapeout::min_inc<std::size_t>({min_val}).with_probes({p0}, {p1})>);
TAPEOUT_TEMPLATE(
    bounds_test::ReadBoundedVal, "bounds.hpp",
    tapeout::Nttp<std::size_t, "n",
                  tapeout::min_inc<std::size_t>({min_val}).with_probes({p0}, {p1})>);
"""

    orig_dir = tmp_path / "orig"
    orig_dir.mkdir()
    (orig_dir / "bounds.hpp").write_text(
        _bounds_header(min_val=1, probes=(1, 2)), encoding="utf-8"
    )
    registry = load_registry_schema(
        dump_registry(
            orig_dir,
            """\
#include "bounds.hpp"
#include <tapeout/registry.hpp>
#include <iostream>
static const tapeout::RegisterFamily<bounds_test::BoundedNode> r_node{};
static const tapeout::RegisterFamily<bounds_test::ReadBoundedVal> r_val{};
int main() { return tapeout::dump_registry(std::cout, std::cerr); }
""",
        )
    )
    mod = _import_generated(tmp_path, "bounds_check_bindings", generate_bundle(registry))

    with Graph() as g_node:
        x = mod.F64.external("x")
        y = mod.BoundedNode(x=x, n=4)
        g_node.add_output("out", y)
    bundle_node = compile_board(g_node, registry, name="bounds_node_board", shared=False)

    with Graph() as g_val:
        v = mod.BoundedVal.external("v", n=4)
        g_val.add_output("v_out", v)
    bundle_val = compile_board(g_val, registry, name="bounds_val_board", shared=False)

    # Positive controls: matching header and probe-only header changes compile cleanly.
    _compile_init_expect_success(orig_dir, bundle_node)
    _compile_init_expect_success(orig_dir, bundle_val)

    probes_dir = tmp_path / "probes_only"
    probes_dir.mkdir()
    (probes_dir / "bounds.hpp").write_text(
        _bounds_header(min_val=1, probes=(2, 5)), encoding="utf-8"
    )
    _compile_init_expect_success(probes_dir, bundle_node)
    _compile_init_expect_success(probes_dir, bundle_val)

    # Stale header tightening min_inc(1) -> min_inc(8) must fail compile-time bounds verification
    # for both node and value families even though n=4 has no duplicate static_assert.
    for label, bundle in (("node", bundle_node), ("val", bundle_val)):
        stale_dir = tmp_path / f"stale_{label}"
        stale_dir.mkdir()
        (stale_dir / "bounds.hpp").write_text(
            _bounds_header(min_val=8, probes=(8, 9)), encoding="utf-8"
        )
        stderr = _compile_init_expect_failure(stale_dir, bundle)
        assert "specialization NTTP bounds do not match registry" in stderr


def test_borrowed_static_tapeout_methods_alias_fails_compilation_with_positive_control(
    tmp_path: Path,
) -> None:
    """Scale<5> reusing Scale<2>::tapeout_methods fails compilation; proper Scale<5> runs 5x."""

    def _scale_header(*, borrow_alias: bool) -> str:
        methods_decl = (
            "using tapeout_methods = Scale<2>::tapeout_methods;"
            if borrow_alias
            else "using tapeout_methods = "
            "tapeout::methods<TAPEOUT_METHOD(compute, Scale, compute)>;"
        )
        return f"""\
#pragma once
#include <cstddef>
#include <tapeout/node.hpp>

namespace alias_dispatch_test {{

template <std::size_t N>
struct Scale {{
    static void compute(tapeout::In<double, "x"> x, tapeout::Out<double, "out"> out) {{
        out.set(*x * static_cast<double>(N));
    }}
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, Scale, compute)>;
}};

template <>
struct Scale<5> {{
    static void compute(tapeout::In<double, "x"> x, tapeout::Out<double, "out"> out) {{
        out.set(*x * 5.0);
    }}
    {methods_decl}
}};

}}  // namespace alias_dispatch_test

TAPEOUT_TEMPLATE(alias_dispatch_test::Scale, "scale_alias.hpp",
                 tapeout::Nttp<std::size_t, "n", tapeout::min_inc<std::size_t>(1)>);
"""

    good_dir = tmp_path / "good"
    good_dir.mkdir()
    (good_dir / "scale_alias.hpp").write_text(_scale_header(borrow_alias=False), encoding="utf-8")
    registry = load_registry_schema(
        dump_registry(
            good_dir,
            """\
#include "scale_alias.hpp"
#include <tapeout/registry.hpp>
#include <iostream>
static const tapeout::RegisterFamily<alias_dispatch_test::Scale> r_scale{};
int main() { return tapeout::dump_registry(std::cout, std::cerr); }
""",
        )
    )
    mod = _import_generated(tmp_path, "scale_alias_bindings", generate_bundle(registry))

    with Graph() as g:
        x = mod.F64.external("x")
        y = mod.Scale(x=x, n=5)
        g.add_output("out", y)
    bundle = compile_board(g, registry, name="scale5_board", shared=False)

    # Negative control: Scale<5> borrowing Scale<2>::tapeout_methods MUST fail at compile time.
    bad_dir = tmp_path / "bad"
    bad_dir.mkdir()
    (bad_dir / "scale_alias.hpp").write_text(_scale_header(borrow_alias=True), encoding="utf-8")
    stderr = _compile_init_expect_failure(bad_dir, bundle)
    assert "specialization method tag owner does not match node specialization" in stderr

    # Positive control: properly declared Scale<5> compiles and computes 10.0 * 5 = 50.0.
    compile_cpp(
        good_dir,
        """
        #include <host.hpp>
        #include <cassert>

        int main() {
            const auto& d = lookup("scale5_board");
            Host h(d);
            auto inp = h.input("x");
            *static_cast<double*>(inp.data) = 10.0;
            inp.mark();
            h.run();
            assert(value(h.output("out")) == 50.0);
        }
        """,
        scale5_board=bundle,
    )


def test_auto_and_fixed_integer_nttp_templates_compile_and_run(tmp_path: Path) -> None:
    """template<auto N> and fixed-type integer NTTP families deduce exact declared C++ types."""
    (tmp_path / "auto_nttp.hpp").write_text(
        """\
#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <tapeout/node.hpp>
#include <tapeout/value.hpp>

namespace auto_nttp_test {

template <auto N>
struct AutoVec {
    static_assert(std::is_same_v<decltype(N), std::size_t>,
                  "AutoVec<N> must deduce exact std::size_t");
    std::array<double, N> data{};
};

}  // namespace auto_nttp_test

template <auto N>
struct tapeout::ValueSpec<auto_nttp_test::AutoVec<N>> {
    static constexpr auto_nttp_test::AutoVec<N> invalid() noexcept {
        auto_nttp_test::AutoVec<N> v{};
        v.data.fill(std::numeric_limits<double>::quiet_NaN());
        return v;
    }
    static constexpr void invalidate(auto_nttp_test::AutoVec<N>& v) noexcept {
        v.data.fill(std::numeric_limits<double>::quiet_NaN());
    }
    static constexpr bool is_valid(const auto_nttp_test::AutoVec<N>& v) noexcept {
        return v.data[0] == v.data[0];
    }
};

template <auto N>
struct tapeout::AlwaysLoadable<auto_nttp_test::AutoVec<N>> : std::true_type {};

TAPEOUT_TEMPLATE(auto_nttp_test::AutoVec, "auto_nttp.hpp",
                 tapeout::Nttp<std::size_t, "n", tapeout::min_inc<std::size_t>(1)>);

namespace auto_nttp_test {

template <auto N>
struct AutoScale {
    static_assert(std::is_same_v<decltype(N), std::size_t>,
                  "AutoScale<N> must deduce exact std::size_t");
    static void compute(tapeout::In<double, "x"> x, tapeout::Out<double, "out"> out) {
        out.set(*x * static_cast<double>(N));
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, AutoScale, compute)>;
};

template <auto Delta>
struct AutoSignedOffset {
    static_assert(std::is_same_v<decltype(Delta), std::int64_t>,
                  "AutoSignedOffset<Delta> must deduce exact std::int64_t");
    static void compute(tapeout::In<double, "x"> x, tapeout::Out<double, "out"> out) {
        out.set(*x + static_cast<double>(Delta));
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, AutoSignedOffset, compute)>;
};

template <std::size_t N>
struct FixedScale {
    static void compute(tapeout::In<AutoVec<N>, "v"> v, tapeout::Out<double, "out"> out) {
        double acc = 0.0;
        for (double elem : (*v).data) acc += elem;
        out.set(acc * static_cast<double>(N));
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, FixedScale, compute)>;
};

}  // namespace auto_nttp_test

TAPEOUT_TEMPLATE(auto_nttp_test::AutoScale, "auto_nttp.hpp",
                 tapeout::Nttp<std::size_t, "n", tapeout::min_inc<std::size_t>(1)>);
TAPEOUT_TEMPLATE(auto_nttp_test::AutoSignedOffset, "auto_nttp.hpp",
                 tapeout::Nttp<std::int64_t, "delta">);
TAPEOUT_TEMPLATE(auto_nttp_test::FixedScale, "auto_nttp.hpp",
                 tapeout::Nttp<std::size_t, "n", tapeout::min_inc<std::size_t>(1)>);
""",
        encoding="utf-8",
    )
    registry = load_registry_schema(
        dump_registry(
            tmp_path,
            """\
#include "auto_nttp.hpp"
#include <tapeout/registry.hpp>
#include <iostream>
static const tapeout::RegisterFamily<auto_nttp_test::AutoScale> r_auto{};
static const tapeout::RegisterFamily<auto_nttp_test::AutoSignedOffset> r_off{};
static const tapeout::RegisterFamily<auto_nttp_test::FixedScale> r_fixed{};
int main() { return tapeout::dump_registry(std::cout, std::cerr); }
""",
        )
    )
    mod = _import_generated(tmp_path, "auto_nttp_bindings", generate_bundle(registry))

    with Graph() as g:
        x = mod.F64.external("x")
        v = mod.AutoVec.external("v", n=3)
        a = mod.AutoScale(x=x, n=5)
        b = mod.AutoSignedOffset(x=a, delta=-7)
        c = mod.FixedScale(v=v)
        g.add_output("scaled_offset", b)
        g.add_output("vec_scaled", c)

    bundle = compile_board(g, registry, name="auto_nttp_board", shared=False)
    compile_cpp(
        tmp_path,
        """
        #include <host.hpp>
        #include "auto_nttp.hpp"
        #include <cassert>

        int main() {
            const auto& d = lookup("auto_nttp_board");
            Host h(d);
            auto x_in = h.input("x");
            *static_cast<double*>(x_in.data) = 10.0;
            x_in.mark();

            auto v_in = h.input("v");
            *static_cast<auto_nttp_test::AutoVec<std::size_t{3}>*>(v_in.data) =
                auto_nttp_test::AutoVec<std::size_t{3}>{{1.0, 2.0, 3.0}};
            v_in.mark();

            h.run();
            assert(value(h.output("scaled_offset")) == 43.0);
            assert(value(h.output("vec_scaled")) == 18.0);
        }
        """,
        auto_nttp_board=bundle,
    )


def test_stale_header_scalar_nttp_cpp_type_identity_with_positive_control(
    tmp_path: Path,
) -> None:
    """verify_nttp_scalar_arg checks C++ type identity (not spelling or kind alone).

    Covers:
    1. Matching-header positive control (compiles and runs).
    2. Aliased spelling positive control (different spelling, same C++ type -> passes).
    3. std::size_t -> std::uint64_t header change: passes on platforms where they alias,
       fails on platforms where they are distinct.
    4. Guaranteed-distinct 64-bit unsigned type (same 'u64' kind, legal fixed-parameter
       conversion) fails compilation on every 64-bit platform for both node and value
       families.
    """
    import copy
    import json

    from tapeout.registry.structural import StructuralScalar, ValueType
    from tests.emit import _compiler

    header_size_t = """\
#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <tapeout/node.hpp>
#include <tapeout/value.hpp>

namespace stale_u64_id {

using SameU64 = std::size_t;
using DistinctU64 = std::conditional_t<
    std::is_same_v<std::size_t, std::uint64_t>,
    unsigned long long,
    std::uint64_t>;

template <std::size_t N>
struct Vec {
    std::array<double, N> data{};
};

}  // namespace stale_u64_id

template <std::size_t N>
struct tapeout::ValueSpec<stale_u64_id::Vec<N>> {
    static constexpr stale_u64_id::Vec<N> invalid() noexcept {
        stale_u64_id::Vec<N> v{};
        v.data.fill(std::numeric_limits<double>::quiet_NaN());
        return v;
    }
    static constexpr void invalidate(stale_u64_id::Vec<N>& v) noexcept {
        v.data.fill(std::numeric_limits<double>::quiet_NaN());
    }
    static constexpr bool is_valid(const stale_u64_id::Vec<N>& v) noexcept {
        return v.data[0] == v.data[0];
    }
};

template <std::size_t N>
struct tapeout::AlwaysLoadable<stale_u64_id::Vec<N>> : std::true_type {};

TAPEOUT_TEMPLATE(stale_u64_id::Vec, "stale_u64_id.hpp",
                 tapeout::Nttp<std::size_t, "n", tapeout::min_inc<std::size_t>(1)>);

namespace stale_u64_id {

template <std::size_t N>
struct Scale {
    static void compute(tapeout::In<double, "x"> x, tapeout::Out<double, "out"> out) {
        out.set(*x * static_cast<double>(N));
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, Scale, compute)>;
};

template <std::size_t N>
struct SumVec {
    static void compute(tapeout::In<Vec<N>, "v"> v, tapeout::Out<double, "out"> out) {
        double acc = 0.0;
        for (double elem : (*v).data) acc += elem;
        out.set(acc);
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, SumVec, compute)>;
};

struct Config {
    std::size_t window;
};

template <Config Cfg>
struct Filter {
    static void compute(tapeout::In<double, "x"> x, tapeout::Out<double, "out"> out) {
        out.set(*x * static_cast<double>(Cfg.window));
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, Filter, compute)>;
};

}  // namespace stale_u64_id

TAPEOUT_TYPE(stale_u64_id::Config, "stale_u64_id.hpp");
TAPEOUT_TEMPLATE(stale_u64_id::Scale, "stale_u64_id.hpp",
                 tapeout::Nttp<std::size_t, "n", tapeout::min_inc<std::size_t>(1)>);
TAPEOUT_TEMPLATE(stale_u64_id::SumVec, "stale_u64_id.hpp",
                 tapeout::Nttp<std::size_t, "n", tapeout::min_inc<std::size_t>(1)>);
TAPEOUT_TEMPLATE(stale_u64_id::Filter, "stale_u64_id.hpp",
                 tapeout::Nttp<stale_u64_id::Config, "cfg",
                               tapeout::probes(stale_u64_id::Config{1},
                                               stale_u64_id::Config{2})>);
"""

    good_dir = tmp_path / "good"
    good_dir.mkdir()
    (good_dir / "stale_u64_id.hpp").write_text(header_size_t, encoding="utf-8")

    raw_path = dump_registry(
        good_dir,
        """\
#include "stale_u64_id.hpp"
#include <tapeout/registry.hpp>
#include <iostream>
static const tapeout::RegisterFamily<stale_u64_id::Scale> r_scale{};
static const tapeout::RegisterFamily<stale_u64_id::SumVec> r_sum{};
static const tapeout::RegisterFamily<stale_u64_id::Filter> r_filter{};
int main() { return tapeout::dump_registry(std::cout, std::cerr); }
""",
    )
    raw = json.loads(raw_path.read_text(encoding="utf-8"))
    registry = load_registry_schema(raw)

    # 1. Matching-header positive control (compile and execute scalar, value, and struct NTTPs).
    mod = _import_generated(good_dir, "stale_u64_id_bindings", generate_bundle(registry))
    with Graph() as g:
        x = mod.F64.external("x")
        v = mod.Vec.external("v", n=3)
        g.add_output("scaled", mod.Scale(x=x, n=5))
        g.add_output("summed", mod.SumVec(v=v))
        g.add_output("filtered", mod.Filter(x=x, cfg=mod.Config(window=4)))

    bundle_good = compile_board(g, registry, name="stale_u64_good", shared=False)
    compile_cpp(
        good_dir,
        """
        #include <host.hpp>
        #include "stale_u64_id.hpp"
        #include <cassert>

        int main() {
            const auto& d = lookup("stale_u64_good");
            Host h(d);
            auto x_in = h.input("x");
            *static_cast<double*>(x_in.data) = 10.0;
            x_in.mark();
            auto v_in = h.input("v");
            *static_cast<stale_u64_id::Vec<3>*>(v_in.data) =
                stale_u64_id::Vec<3>{{1.0, 2.0, 4.0}};
            v_in.mark();
            h.run();
            assert(value(h.output("scaled")) == 50.0);
            assert(value(h.output("summed")) == 7.0);
            assert(value(h.output("filtered")) == 40.0);
        }
        """,
        stale_u64_good=bundle_good,
    )

    # 2. Aliased-spelling positive control: SameU64 is an alias for std::size_t,
    #    so comparing type identity (not spelling) must still pass.
    raw_same = copy.deepcopy(raw)
    for node in raw_same["nodes"]:
        if node["name"] == "Scale":
            node["nttp_params"][0]["cpp_type"] = "stale_u64_id::SameU64"
    reg_same = load_registry_schema(raw_same)
    with Graph() as g_scale:
        g_scale.declare_scalar_external("x", "F64")
        n_scale = g_scale.add_node(
            NodeCall(
                "Scale",
                inputs=(("x", ExternalRef("x")),),
                nttp_args=(("n", StructuralScalar("u64", 5)),),
            )
        )
        g_scale.add_output_ref("out", OutputRef(n_scale, "out"), type_name="F64")
    bundle_same = compile_board(g_scale, reg_same, name="stale_u64_same_alias", shared=False)
    assert "::stale_u64_id::SameU64" in bundle_same["init.cpp"]
    _compile_init_expect_success(good_dir, bundle_same)

    # 3. Header changed from std::size_t to std::uint64_t against a std::size_t registry:
    #    passes on targets where std::size_t aliases std::uint64_t, fails where distinct.
    raw_size_t = copy.deepcopy(raw)
    for node in raw_size_t["nodes"]:
        if node["name"] == "Scale":
            node["nttp_params"][0]["cpp_type"] = "std::size_t"
    reg_size_t = load_registry_schema(raw_size_t)
    bundle_size_t = compile_board(g_scale, reg_size_t, name="stale_u64_size_t", shared=False)
    assert "::std::size_t>()" in bundle_size_t["init.cpp"]

    u64_dir = tmp_path / "uint64_header"
    u64_dir.mkdir()
    (u64_dir / "stale_u64_id.hpp").write_text(
        header_size_t.replace(
            "template <std::size_t N>\nstruct Scale",
            "template <std::uint64_t N>\nstruct Scale",
        ).replace(
            'TAPEOUT_TEMPLATE(stale_u64_id::Scale, "stale_u64_id.hpp",\n'
            '                 tapeout::Nttp<std::size_t, "n", tapeout::min_inc<std::size_t>(1)>);',
            'TAPEOUT_TEMPLATE(stale_u64_id::Scale, "stale_u64_id.hpp",\n'
            '                 tapeout::Nttp<std::uint64_t, "n",'
            " tapeout::min_inc<std::uint64_t>(1)>);",
        ),
        encoding="utf-8",
    )
    probe_cpp = tmp_path / "probe_size_t_alias.cpp"
    probe_cpp.write_text(
        "#include <cstddef>\n#include <cstdint>\n#include <type_traits>\n"
        "static_assert(std::is_same_v<std::size_t, std::uint64_t>);\n",
        encoding="utf-8",
    )
    size_t_aliases_u64 = (
        subprocess.run(
            [*_compiler(), "-fsyntax-only", str(probe_cpp)],
            capture_output=True,
            text=True,
        ).returncode
        == 0
    )
    if size_t_aliases_u64:
        _compile_init_expect_success(u64_dir, bundle_size_t)
    else:
        stderr_u64 = _compile_init_expect_failure(u64_dir, bundle_size_t)
        assert "scalar NTTP C++ type does not match registry" in stderr_u64

    # 4a. Guaranteed-distinct 64-bit unsigned type on fixed-parameter node family Scale:
    #     Scale<DistinctU64{5ULL}> converts cleanly to template<std::size_t N> and satisfies
    #     nttp_scalar<std::size_t>().name == "u64", but fails std::is_same_v identity check.
    raw_distinct_node = copy.deepcopy(raw)
    for node in raw_distinct_node["nodes"]:
        if node["name"] == "Scale":
            node["nttp_params"][0]["cpp_type"] = "stale_u64_id::DistinctU64"
    reg_distinct_node = load_registry_schema(raw_distinct_node)
    bundle_distinct_node = compile_board(
        g_scale, reg_distinct_node, name="stale_u64_distinct_node", shared=False
    )
    stderr_node = _compile_init_expect_failure(good_dir, bundle_distinct_node)
    assert "scalar NTTP C++ type does not match registry" in stderr_node

    # 4b. Guaranteed-distinct 64-bit unsigned type on fixed-parameter value family Vec:
    raw_distinct_val = copy.deepcopy(raw)
    for ts in raw_distinct_val["types"]:
        if ts["name"] == "Vec":
            ts["nttp_params"][0]["cpp_type"] = "stale_u64_id::DistinctU64"
    reg_distinct_val = load_registry_schema(raw_distinct_val)
    with Graph() as g_vec:
        g_vec.declare_scalar_external(
            "v", ValueType("Vec", (("n", StructuralScalar("u64", 3)),))
        )
        n_sum = g_vec.add_node(NodeCall("SumVec", inputs=(("v", ExternalRef("v")),)))
        g_vec.add_output_ref("out", OutputRef(n_sum, "out"), type_name="F64")
    bundle_distinct_val = compile_board(
        g_vec, reg_distinct_val, name="stale_u64_distinct_val", shared=False
    )
    stderr_val = _compile_init_expect_failure(good_dir, bundle_distinct_val)
    assert "scalar NTTP C++ type does not match registry" in stderr_val

    # 5. Structural NTTP field-only C++ type identity checks (Config::window):
    #    5a. Same-type alias control (SameU64 aliases std::size_t -> passes).
    with Graph() as g_filter:
        g_filter.declare_scalar_external("x", "F64")
        n_filt = g_filter.add_node(
            NodeCall(
                "Filter",
                inputs=(("x", ExternalRef("x")),),
                nttp_args=(
                    ("cfg", StructuralStruct((("window", StructuralScalar("u64", 5)),))),
                ),
            )
        )
        g_filter.add_output_ref("out", OutputRef(n_filt, "out"), type_name="F64")

    raw_field_same = copy.deepcopy(raw)
    for node in raw_field_same["nodes"]:
        if node["name"] == "Filter":
            node["nttp_params"][0]["fields"][0]["cpp_type"] = "stale_u64_id::SameU64"
    reg_field_same = load_registry_schema(raw_field_same)
    bundle_field_same = compile_board(
        g_filter, reg_field_same, name="stale_u64_field_same_alias", shared=False
    )
    assert "::stale_u64_id::SameU64>()" in bundle_field_same["init.cpp"]
    _compile_init_expect_success(good_dir, bundle_field_same)

    #    5b. Field-only std::size_t -> std::uint64_t header change:
    #        passes when aliased, fails when distinct.
    raw_field_size_t = copy.deepcopy(raw)
    for node in raw_field_size_t["nodes"]:
        if node["name"] == "Filter":
            node["nttp_params"][0]["fields"][0]["cpp_type"] = "std::size_t"
    reg_field_size_t = load_registry_schema(raw_field_size_t)
    bundle_field_size_t = compile_board(
        g_filter, reg_field_size_t, name="stale_u64_field_size_t", shared=False
    )
    assert "::std::size_t>()" in bundle_field_size_t["init.cpp"]
    u64_field_dir = tmp_path / "uint64_field_header"
    u64_field_dir.mkdir()
    (u64_field_dir / "stale_u64_id.hpp").write_text(
        header_size_t.replace(
            "struct Config {\n    std::size_t window;\n};",
            "struct Config {\n    std::uint64_t window;\n};",
        ),
        encoding="utf-8",
    )
    if size_t_aliases_u64:
        _compile_init_expect_success(u64_field_dir, bundle_field_size_t)
    else:
        stderr_field_u64 = _compile_init_expect_failure(u64_field_dir, bundle_field_size_t)
        assert "NTTP struct field C++ type does not match registry" in stderr_field_u64

    #    5c. Field-only guaranteed-distinct 64-bit unsigned type (DistinctU64 vs std::size_t):
    #        Filter<Config{.window = DistinctU64{5ULL}}> compiles cleanly and matches 'u64' kind,
    #        but fails verify_nttp_field_type's std::is_same_v identity check.
    raw_field_distinct = copy.deepcopy(raw)
    for node in raw_field_distinct["nodes"]:
        if node["name"] == "Filter":
            node["nttp_params"][0]["fields"][0]["cpp_type"] = "stale_u64_id::DistinctU64"
    reg_field_distinct = load_registry_schema(raw_field_distinct)
    bundle_field_distinct = compile_board(
        g_filter, reg_field_distinct, name="stale_u64_field_distinct", shared=False
    )
    stderr_field = _compile_init_expect_failure(good_dir, bundle_field_distinct)
    assert "NTTP struct field C++ type does not match registry" in stderr_field


def test_registry_dump_bindings_and_serialized_graph_with_fixed_inferred_and_struct_literal_ports(
    tmp_path: Path,
) -> None:
    """End-to-end: C++ registry dump -> generated bindings -> serialized graph contracts with a
    fixed scalar literal port, an inferred parameter port, and a struct literal port -> native
    compile and execute."""
    import json

    from tapeout.prep import load_graph_json

    (tmp_path / "port_literals.hpp").write_text(
        """\
#pragma once
#include <array>
#include <cstddef>
#include <limits>
#include <tapeout/node.hpp>
#include <tapeout/value.hpp>

namespace port_lit {

struct WindowCfg {
    std::size_t window;
    double scale;
};

template <std::size_t N>
struct Vec {
    std::array<double, N> data{};
};

template <WindowCfg Cfg>
struct CfgBuf {
    std::array<double, Cfg.window> data{};
};

}  // namespace port_lit

TAPEOUT_TYPE(port_lit::WindowCfg, "port_literals.hpp");

template <std::size_t N>
struct tapeout::ValueSpec<port_lit::Vec<N>> {
    static constexpr port_lit::Vec<N> invalid() noexcept {
        port_lit::Vec<N> v{};
        v.data.fill(std::numeric_limits<double>::quiet_NaN());
        return v;
    }
    static constexpr void invalidate(port_lit::Vec<N>& v) noexcept {
        v.data.fill(std::numeric_limits<double>::quiet_NaN());
    }
    static constexpr bool is_valid(const port_lit::Vec<N>& v) noexcept {
        return v.data[0] == v.data[0];
    }
};
template <std::size_t N>
struct tapeout::AlwaysLoadable<port_lit::Vec<N>> : std::true_type {};
TAPEOUT_TEMPLATE(port_lit::Vec, "port_literals.hpp",
                 tapeout::Nttp<std::size_t, "n", tapeout::min_inc<std::size_t>(1)>);

template <port_lit::WindowCfg Cfg>
struct tapeout::ValueSpec<port_lit::CfgBuf<Cfg>> {
    static constexpr port_lit::CfgBuf<Cfg> invalid() noexcept {
        port_lit::CfgBuf<Cfg> v{};
        v.data.fill(std::numeric_limits<double>::quiet_NaN());
        return v;
    }
    static constexpr void invalidate(port_lit::CfgBuf<Cfg>& v) noexcept {
        v.data.fill(std::numeric_limits<double>::quiet_NaN());
    }
    static constexpr bool is_valid(const port_lit::CfgBuf<Cfg>& v) noexcept {
        return v.data[0] == v.data[0];
    }
};
template <port_lit::WindowCfg Cfg>
struct tapeout::AlwaysLoadable<port_lit::CfgBuf<Cfg>> : std::true_type {};
TAPEOUT_TEMPLATE(port_lit::CfgBuf, "port_literals.hpp",
                 tapeout::Nttp<port_lit::WindowCfg, "cfg",
                               tapeout::probes(port_lit::WindowCfg{1, 1.0},
                                               port_lit::WindowCfg{2, 2.0})>);

namespace port_lit {

template <std::size_t N>
struct Combine {
    static void compute(tapeout::In<Vec<N>, "dyn"> dyn,
                        tapeout::In<Vec<2>, "fixed"> fixed,
                        tapeout::Out<CfgBuf<WindowCfg{2, 2.5}>, "out"> out) {
        double sum_dyn = 0.0;
        for (double v : (*dyn).data) sum_dyn += v;
        CfgBuf<WindowCfg{2, 2.5}> res{};
        res.data[0] = (sum_dyn + (*fixed).data[0]) * 2.5;
        res.data[1] = (sum_dyn + (*fixed).data[1]) * 2.5;
        out.set(res);
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, Combine, compute)>;
};

}  // namespace port_lit

TAPEOUT_TEMPLATE(port_lit::Combine, "port_literals.hpp",
                 tapeout::Nttp<std::size_t, "n", tapeout::min_inc<std::size_t>(1)>);
""",
        encoding="utf-8",
    )

    raw_path = dump_registry(
        tmp_path,
        """\
#include "port_literals.hpp"
#include <tapeout/registry.hpp>
#include <iostream>
static const tapeout::RegisterFamily<port_lit::Combine> r_combine{};
int main() { return tapeout::dump_registry(std::cout, std::cerr); }
""",
    )
    raw = json.loads(raw_path.read_text(encoding="utf-8"))
    raw_ports = raw["nodes"][0]["methods"][0]["ports"]
    assert raw_ports[0]["type_args"] == [{"kind": "parameter", "value": "n"}]
    assert raw_ports[1]["type_args"] == [
        {"kind": "literal", "value": {"kind": "u64", "value": 2}}
    ]
    assert raw_ports[2]["type_args"] == [
        {
            "kind": "literal",
            "value": {
                "kind": "struct",
                "value": {
                    "window": {"kind": "u64", "value": 2},
                    "scale": {"kind": "f64", "value": 2.5},
                },
            },
        }
    ]

    registry = load_registry_schema(raw)
    mod = _import_generated(tmp_path, "port_lit_bindings", generate_bundle(registry))
    with Graph() as g:
        dyn = mod.Vec.external("dyn", n=3)
        fixed = mod.Vec.external("fixed", n=2)
        out = mod.Combine(dyn=dyn, fixed=fixed)
        g.add_output("out", out)

    graph_json = g.to_json()
    graph_dict = json.loads(graph_json)
    contract_ports = graph_dict["contracts"]["nodes"]["Combine"]["methods"][0]["ports"]
    assert contract_ports[0]["type_args"] == [{"kind": "parameter", "value": "n"}]
    assert contract_ports[1]["type_args"] == [
        {"kind": "literal", "value": {"kind": "u64", "value": 2}}
    ]
    assert contract_ports[2]["type_args"] == [
        {
            "kind": "literal",
            "value": {
                "kind": "struct",
                "value": {
                    "scale": {"kind": "f64", "value": 2.5},
                    "window": {"kind": "u64", "value": 2},
                },
            },
        }
    ]

    bundle_live = compile_board(g, registry, name="port_lit_board", shared=False)
    bundle_wire = compile_board(
        load_graph_json(graph_json), registry, name="port_lit_board", shared=False
    )
    assert bundle_live == bundle_wire

    compile_cpp(
        tmp_path,
        """
        #include <host.hpp>
        #include "port_literals.hpp"
        #include <cassert>

        int main() {
            const auto& d = lookup("port_lit_board");
            Host h(d);
            auto dyn_in = h.input("dyn");
            *static_cast<port_lit::Vec<3>*>(dyn_in.data) =
                port_lit::Vec<3>{{1.0, 2.0, 3.0}};
            dyn_in.mark();
            auto fixed_in = h.input("fixed");
            *static_cast<port_lit::Vec<2>*>(fixed_in.data) =
                port_lit::Vec<2>{{4.0, 10.0}};
            fixed_in.mark();
            h.run();
            const auto& out = *static_cast<const port_lit::CfgBuf<port_lit::WindowCfg{2, 2.5}>*>(
                h.output("out").data);
            assert(out.data[0] == 25.0);
            assert(out.data[1] == 40.0);
        }
        """,
        port_lit_board=bundle_wire,
    )


def test_mixed_runtime_and_template_size_t_config_and_direct_size_t_param_native(
    tmp_path: Path,
) -> None:
    """Mixed runtime + template Config{std::size_t window} and direct Param<std::size_t>
    compile, execute with independent runtime instances, and reject -1 and 2^64."""
    (tmp_path / "size_t_cfg.hpp").write_text(
        """\
#pragma once
#include <cstddef>
#include <cstdint>
#include <tapeout/node.hpp>

namespace sz_cfg {

struct Config {
    std::size_t window;
};

}  // namespace sz_cfg

TAPEOUT_TYPE(sz_cfg::Config, "size_t_cfg.hpp");

namespace sz_cfg {

struct RuntimeFilter {
    std::size_t window = 0;

    static RuntimeFilter init(tapeout::Param<Config, "cfg"> cfg) { return {cfg->window}; }

    void compute(tapeout::In<double, "x"> x, tapeout::Out<double, "out"> out) {
        out.set(*x + static_cast<double>(window));
    }

    using tapeout_methods = tapeout::methods<
        TAPEOUT_METHOD(init, RuntimeFilter, init),
        TAPEOUT_METHOD(compute, RuntimeFilter, compute)>;
};

template <Config C>
struct TemplateFilter {
    static void compute(tapeout::In<double, "x"> x, tapeout::Out<double, "out"> out) {
        out.set(*x + static_cast<double>(C.window) * 100.0);
    }

    using tapeout_methods = tapeout::methods<
        TAPEOUT_METHOD(compute, TemplateFilter, compute)>;
};

struct DirectWindow {
    std::size_t window = 0;

    static DirectWindow init(tapeout::Param<std::size_t, "window"> w) { return {*w}; }

    void compute(tapeout::In<double, "x"> x, tapeout::Out<double, "out"> out) {
        const double bonus =
            (window == ~std::size_t{0}) ? 999.0 : static_cast<double>(window);
        out.set(*x + bonus);
    }

    using tapeout_methods = tapeout::methods<
        TAPEOUT_METHOD(init, DirectWindow, init),
        TAPEOUT_METHOD(compute, DirectWindow, compute)>;
};

}  // namespace sz_cfg

TAPEOUT_TYPE(sz_cfg::RuntimeFilter, "size_t_cfg.hpp");
TAPEOUT_TEMPLATE(sz_cfg::TemplateFilter, "size_t_cfg.hpp",
                 tapeout::Nttp<sz_cfg::Config, "cfg">);
TAPEOUT_TYPE(sz_cfg::DirectWindow, "size_t_cfg.hpp");
""",
        encoding="utf-8",
    )

    reg_path = dump_registry(
        tmp_path,
        """\
#include "size_t_cfg.hpp"
#include <tapeout/registry.hpp>
#include <iostream>

static const tapeout::Register<sz_cfg::RuntimeFilter> r_rt{};
static const tapeout::RegisterFamily<sz_cfg::TemplateFilter> r_tpl{};
static const tapeout::Register<sz_cfg::DirectWindow> r_dir{};

int main() { return tapeout::dump_registry(std::cout, std::cerr); }
""",
    )
    registry = load_registry_schema(reg_path)
    mod_path = tmp_path / "size_t_cfg_bindings.py"
    mod_path.write_text(generate_bundle(registry), encoding="utf-8")
    spec = importlib.util.spec_from_file_location("size_t_cfg_bindings", mod_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["size_t_cfg_bindings"] = mod
    spec.loader.exec_module(mod)

    with Graph() as g:
        x = mod.F64.external("x")
        y_rt = mod.RuntimeFilter(x=x, cfg=mod.Config(window=3)).unique_name("rt_cfg")
        y_tpl = mod.TemplateFilter(x=x, cfg=mod.Config(window=7))
        y_dir = mod.DirectWindow(x=x, window=5).unique_name("direct_w")
        g.add_output("rt", y_rt)
        g.add_output("tpl", y_tpl)
        g.add_output("dir_out", y_dir)

    graph_json = g.to_json()
    bundle_live = compile_board(g, registry, name="sz_board", shared=False)
    bundle_wire = compile_board(
        load_graph_json(graph_json), registry, name="sz_board", shared=False
    )
    assert bundle_live == bundle_wire
    assert 'scalar<decltype(::sz_cfg::Config::window), "u64">()' in bundle_wire["create.cpp"]
    direct_params = next(n for n in registry.nodes if n.name == "DirectWindow").params
    assert direct_params is not None
    assert f'scalar<::{direct_params.cpp_type}, "u64">()' in bundle_wire["create.cpp"]

    # Also verify explicit "std::size_t" registry metadata (as dumped on macOS where
    # std::size_t != std::uint64_t) emits <cstddef> and scalar<::std::size_t, "u64">().
    raw_sz = json.loads(reg_path.read_text(encoding="utf-8"))
    for node_entry in raw_sz["nodes"]:
        if node_entry["name"] == "DirectWindow":
            node_entry["params"]["cpp_type"] = "std::size_t"
        elif node_entry["name"] == "RuntimeFilter":
            node_entry["params"]["fields"][0]["cpp_type"] = "std::size_t"
        elif node_entry["name"] == "TemplateFilter":
            node_entry["nttp_params"][0]["fields"][0]["cpp_type"] = "std::size_t"
    reg_sz = load_registry_schema(raw_sz)
    mod_sz_path = tmp_path / "size_t_cfg_sz_bindings.py"
    mod_sz_path.write_text(generate_bundle(reg_sz), encoding="utf-8")
    spec_sz = importlib.util.spec_from_file_location("size_t_cfg_sz_bindings", mod_sz_path)
    assert spec_sz is not None and spec_sz.loader is not None
    mod_sz = importlib.util.module_from_spec(spec_sz)
    sys.modules["size_t_cfg_sz_bindings"] = mod_sz
    spec_sz.loader.exec_module(mod_sz)
    with Graph() as g_sz:
        x_sz = mod_sz.F64.external("x")
        g_sz.add_output(
            "rt", mod_sz.RuntimeFilter(x=x_sz, cfg=mod_sz.Config(window=3)).unique_name("rt_cfg")
        )
        g_sz.add_output("tpl", mod_sz.TemplateFilter(x=x_sz, cfg=mod_sz.Config(window=7)))
        g_sz.add_output("dir_out", mod_sz.DirectWindow(x=x_sz, window=5).unique_name("direct_w"))
    bundle_sz = compile_board(
        load_graph_json(g_sz.to_json()), reg_sz, name="sz_board", shared=False
    )
    assert "#include <cstddef>" in bundle_sz["params.hpp"]
    assert 'scalar<::std::size_t, "u64">()' in bundle_sz["create.cpp"]

    default_params = export_params_json(g)
    compile_cpp(
        tmp_path,
        f"""
        #include <host.hpp>
        #include <cassert>
        #include <string>

        int main() {{
            const auto& d = lookup("sz_board");
            const std::string p1 = R"JSON({default_params})JSON";

            // Instance 1: default runtime cfg.window=3, direct window=5, template window=7.
            {{
                Host h(d, p1);
                auto xin = h.input("x");
                *static_cast<double*>(xin.data) = 10.0;
                xin.mark();
                h.run();
                assert(*static_cast<const double*>(h.output("rt").data) == 13.0);
                assert(*static_cast<const double*>(h.output("tpl").data) == 710.0);
                assert(*static_cast<const double*>(h.output("dir_out").data) == 15.0);
            }}

            // Instance 2: change runtime cfg.window=42 and direct window=UINT64_MAX;
            // template window must remain fixed at 7.
            {{
                const std::string p2 = R"JSON([
                    {{"unique_name":"rt_cfg","value":{{"window":42}}}},
                    {{"unique_name":"direct_w","value":18446744073709551615}}
                ])JSON";
                Host h(d, p2);
                auto xin = h.input("x");
                *static_cast<double*>(xin.data) = 10.0;
                xin.mark();
                h.run();
                assert(*static_cast<const double*>(h.output("rt").data) == 52.0);
                assert(*static_cast<const double*>(h.output("tpl").data) == 710.0);
                assert(*static_cast<const double*>(h.output("dir_out").data) == 1009.0);
            }}

            // Reject -1 and 2^64 on both Config::window and direct Param<std::size_t>.
            auto expect_reject = [&](const std::string& bad_json, const char* expected) {{
                try {{
                    Host h(d, bad_json);
                    assert(false);
                }} catch (const std::runtime_error& error) {{
                    assert(std::string_view(error.what()).find(expected) != std::string_view::npos);
                }}
            }};

            expect_reject(
                R"JSON([
                    {{"unique_name":"rt_cfg","value":{{"window":-1}}}},
                    {{"unique_name":"direct_w","value":5}}
                ])JSON",
                "expected an unsigned integer");
            expect_reject(
                R"JSON([
                    {{"unique_name":"rt_cfg","value":{{"window":18446744073709551616}}}},
                    {{"unique_name":"direct_w","value":5}}
                ])JSON",
                "integer out of range");
            expect_reject(
                R"JSON([
                    {{"unique_name":"rt_cfg","value":{{"window":3}}}},
                    {{"unique_name":"direct_w","value":-1}}
                ])JSON",
                "expected an unsigned integer");
            expect_reject(
                R"JSON([
                    {{"unique_name":"rt_cfg","value":{{"window":3}}}},
                    {{"unique_name":"direct_w","value":18446744073709551616}}
                ])JSON",
                "integer out of range");
        }}
        """,
        sz_board=bundle_sz,
    )



