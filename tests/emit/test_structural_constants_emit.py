"""End-to-end emit & C++20 compilation tests for templated NTTP nodes and ConstOut."""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from tapeout import Graph, Scalar, Value
from tapeout.compile import compile_board, export_params_json, lower_board
from tapeout.ir.nodes import DecodedParamStruct, NodeCall, TensorGather, TensorIndex, TensorSpec
from tapeout.ir.refs import ExternalRef, OutputRef
from tapeout.prep import load_graph_json
from tapeout.registry import (
    RegistrySpec,
    StructuralScalar,
    StructuralStruct,
    ValueType,
    coerce_structural_scalar,
    load_registry_schema,
)
from tests.emit import (
    _compile_init_expect_failure,
    _compile_init_expect_success,
    compile_cpp,
    dump_registry,
)
from tests.emit._generated import generate_and_load
from tests.emit.server import build_server


@dataclass(frozen=True)
class StructuralFixture:
    root: Path
    header_text: str
    raw_json: str
    registry: RegistrySpec
    mod: ModuleType


_CUSTOM_HEADER = """\
#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <tapeout/constant.hpp>
#include <tapeout/node.hpp>
#include <tapeout/value.hpp>

#define TO_C(T) using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, T, compute)>
#define TO_I(T) using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, T, init)>
#define TO_IC(T) using tapeout_methods = tapeout::methods< \\
    TAPEOUT_METHOD(init, T, init), TAPEOUT_METHOD(compute, T, compute)>

namespace struct_test {
using SameU64 = std::size_t;
using DistinctU64 = std::conditional_t<
    std::is_same_v<std::size_t, std::uint64_t>, unsigned long long, std::uint64_t>;

template <typename T> struct NanVecSpec {
    static constexpr T invalid() noexcept {
        T v{}; v.data.fill(std::numeric_limits<double>::quiet_NaN()); return v;
    }
    static constexpr void invalidate(T& v) noexcept {
        v.data.fill(std::numeric_limits<double>::quiet_NaN());
    }
    static constexpr bool is_valid(const T& v) noexcept { return v.data[0] == v.data[0]; }
};

struct Point2D { double x; double y; unsigned char color[3]{}; };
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
    float scale; double offset; std::int64_t low; std::uint64_t high; bool enabled;
};
struct WindowCfg { std::size_t window; double scale; };
struct SizeCfg { std::size_t window; };

template <std::size_t N> struct Vec {
    static_assert(N > 0, "Vec requires N > 0"); std::array<double, N> data{};
};
template <std::size_t Rows, std::size_t Cols> struct Matrix {
    static_assert(Rows > 0 && Cols > 0); std::array<double, Rows * Cols> data{};
};
template <auto N> struct AutoVec {
    static_assert(N > 0 && std::is_same_v<decltype(N), std::size_t>);
    std::array<double, N> data{};
};
template <WindowCfg Cfg> struct CfgBuf {
    static_assert(Cfg.window > 0); std::array<double, Cfg.window> data{};
};
}  // namespace struct_test

template <> struct tapeout::ValueSpec<struct_test::Point2D> {
    static constexpr struct_test::Point2D invalid() noexcept { return {0.0, 0.0}; }
    static constexpr void invalidate(struct_test::Point2D& p) noexcept { p = {0.0, 0.0}; }
    static constexpr bool is_valid(const struct_test::Point2D& p) noexcept {
        return p.x == p.x && p.y == p.y;
    }
};
template <> struct tapeout::ValueSpec<struct_test::ImmovableVal> {
    static constexpr struct_test::ImmovableVal invalid() noexcept { return {}; }
    static constexpr void invalidate(struct_test::ImmovableVal& v) noexcept { v.x = 0; v.tag = 0; }
    static constexpr bool is_valid(const struct_test::ImmovableVal& v) noexcept {
        return v.x == v.x;
    }
};
template <std::size_t N> struct tapeout::ValueSpec<struct_test::Vec<N>>
    : struct_test::NanVecSpec<struct_test::Vec<N>> {};
template <std::size_t N> struct tapeout::AlwaysLoadable<struct_test::Vec<N>> : std::true_type {};
template <std::size_t A, std::size_t B> struct tapeout::ValueSpec<struct_test::Matrix<A, B>>
    : struct_test::NanVecSpec<struct_test::Matrix<A, B>> {};
template <std::size_t A, std::size_t B>
struct tapeout::AlwaysLoadable<struct_test::Matrix<A, B>> : std::true_type {};
template <auto N> struct tapeout::ValueSpec<struct_test::AutoVec<N>>
    : struct_test::NanVecSpec<struct_test::AutoVec<N>> {};
template <auto N> struct tapeout::AlwaysLoadable<struct_test::AutoVec<N>> : std::true_type {};
template <struct_test::WindowCfg Cfg> struct tapeout::ValueSpec<struct_test::CfgBuf<Cfg>>
    : struct_test::NanVecSpec<struct_test::CfgBuf<Cfg>> {};
template <struct_test::WindowCfg Cfg>
struct tapeout::AlwaysLoadable<struct_test::CfgBuf<Cfg>> : std::true_type {};

TAPEOUT_TYPE(struct_test::Point2D, "custom_structural.hpp",
             TAPEOUT_FIELD(struct_test::Point2D, x), TAPEOUT_FIELD(struct_test::Point2D, y));
TAPEOUT_TYPE(struct_test::ImmovableVal, "custom_structural.hpp");
TAPEOUT_TYPE(struct_test::AffineCfg, "custom_structural.hpp");
TAPEOUT_TYPE(struct_test::WindowCfg, "custom_structural.hpp");
TAPEOUT_TYPE(struct_test::SizeCfg, "custom_structural.hpp");
TAPEOUT_TEMPLATE(struct_test::Vec, "custom_structural.hpp",
                 tapeout::Nttp<std::size_t, "n", 8, 16>);
TAPEOUT_TEMPLATE(struct_test::Matrix, "custom_structural.hpp",
                 tapeout::Nttp<std::size_t, "rows">, tapeout::Nttp<std::size_t, "cols">);
TAPEOUT_TEMPLATE(struct_test::AutoVec, "custom_structural.hpp", tapeout::Nttp<std::size_t, "n">);
TAPEOUT_TEMPLATE(struct_test::CfgBuf, "custom_structural.hpp",
                 tapeout::Nttp<struct_test::WindowCfg, "cfg",
                               struct_test::WindowCfg{1, 1.0}, struct_test::WindowCfg{2, 2.0}>);

namespace struct_test {
template <double X, double Y> struct ConstantPoint {
    static constexpr ConstantPoint init(tapeout::ConstOut<Point2D, "out"> out) {
        out.set(Point2D{X, Y}); return {};
    }
    TO_I(ConstantPoint);
};
template <double X, std::int64_t Tag> struct ConstImmovable {
    static constexpr ConstImmovable init(tapeout::ConstOut<ImmovableVal, "out"> out) {
        (*out).x = std::is_constant_evaluated() ? X : 23.0; (*out).tag = Tag; return {};
    }
    TO_I(ConstImmovable);
};
struct ReadImmovable {
    static void compute(tapeout::In<ImmovableVal, "single"> single,
                        tapeout::ListIn<ImmovableVal, "items", 1> items,
                        tapeout::Out<double, "plain"> plain,
                        tapeout::Out<double, "listed"> listed) {
        plain.set(single.valid_ref()->x); listed.set(items.valid_ref(0)->x);
    }
    TO_C(ReadImmovable);
};
template <double X, std::int64_t Tag, double Extra> struct ConstImmovablePair {
    static constexpr ConstImmovablePair init(tapeout::ConstOut<ImmovableVal, "first"> first,
                                             tapeout::ConstOut<double, "second"> second) {
        (*first).x = X; (*first).tag = Tag; second.set(Extra); return {};
    }
    TO_I(ConstImmovablePair);
};
template <double A, float B> struct ConstPair {
    static constexpr ConstPair init(tapeout::ConstOut<double, "first"> first,
                                    tapeout::ConstOut<float, "second"> second) {
        first.set(A); second.set(B); return {};
    }
    TO_I(ConstPair);
};
template <double Factor> struct ScaleConst {
    static void compute(tapeout::In<double, "x"> x, tapeout::Out<double, "out"> out) {
        out.set(*x * Factor);
    }
    TO_C(ScaleConst);
};
struct AddF64 {
    static void compute(tapeout::In<double, "a"> a, tapeout::In<double, "b"> b,
                        tapeout::Out<double, "out"> out) { out.set(*a + *b); }
    TO_C(AddF64);
};
template <AffineCfg Cfg> struct AffineStructConst {
    static void compute(tapeout::In<double, "x"> x, tapeout::Out<double, "out"> out) {
        if constexpr (Cfg.enabled) {
            if (Cfg.low == INT64_MIN && Cfg.high == UINT64_MAX) {
                out.set(*x * static_cast<double>(Cfg.scale) + Cfg.offset); return;
            }
        }
        out.set(0.0);
    }
    TO_C(AffineStructConst);
};
template <double Scale> struct ScaleAndBias {
    double bias = 0.0;
    static ScaleAndBias init(tapeout::Param<double, "bias"> b) { return ScaleAndBias{*b}; }
    void compute(tapeout::In<double, "x"> x, tapeout::Out<double, "out"> out) {
        out.set(*x * Scale + bias);
    }
    TO_IC(ScaleAndBias);
};
template <std::uint64_t Window> struct WindowSum {
    static_assert(Window > 0, "WindowSum requires Window > 0");
    std::array<double, Window> ring{};
    std::uint64_t pos = 0, count = 0;
    double sum = 0.0;
    static WindowSum init() { return {}; }
    void compute(tapeout::In<double, "x"> x, tapeout::Out<double, "out"> out) {
        if (!x.is_valid()) { out.invalidate(); return; }
        if (count == Window) sum -= ring[pos]; else ++count;
        ring[pos] = *x; sum += *x; pos = (pos + 1) % Window; out.set(sum);
    }
    TO_IC(WindowSum);
};
template <std::size_t N> struct FillVec {
    static void compute(tapeout::In<double, "x"> x, tapeout::Out<Vec<N>, "out"> out) {
        if (!x.is_valid()) { out.invalidate(); return; }
        Vec<N> v{};
        for (std::size_t i = 0; i < N; ++i) v.data[i] = *x * static_cast<double>(i + 1);
        out.set(v);
    }
    TO_C(FillVec);
};
template <std::size_t N, std::size_t Window> struct RollingVector {
    static_assert(Window > 0, "RollingVector requires Window > 0");
    std::array<double, N * Window> ring{};
    std::array<double, N> acc{};
    std::size_t pos = 0, count = 0;
    static RollingVector init() { return {}; }
    void on_x(tapeout::EventIn<Vec<N>, "x"> x, tapeout::Out<Vec<N>, "out"> out) {
        if (!x.is_valid()) { out.invalidate(); return; }
        const auto& cur = *x;
        if (count == Window) { for (std::size_t i = 0; i < N; ++i) acc[i] -= ring[pos * N + i]; }
        else { ++count; }
        for (std::size_t i = 0; i < N; ++i) {
            ring[pos * N + i] = cur.data[i]; acc[i] += cur.data[i];
        }
        pos = (pos + 1) % Window;
        Vec<N> res{}; res.data = acc; out.set(res);
    }
    using tapeout_methods = tapeout::methods<
        TAPEOUT_METHOD(init, RollingVector, init), TAPEOUT_METHOD(event, RollingVector, on_x)>;
};
template <std::size_t N> struct DotVec {
    static void compute(tapeout::In<Vec<N>, "a"> a, tapeout::In<Vec<N>, "b"> b,
                        tapeout::Out<double, "out"> out) {
        if (!a.is_valid() || !b.is_valid()) { out.invalidate(); return; }
        double s = 0.0; for (std::size_t i = 0; i < N; ++i) s += (*a).data[i] * (*b).data[i];
        out.set(s);
    }
    TO_C(DotVec);
};
// MatSum brings Matrix into the registry for the external-value tests.
template <std::size_t Rows, std::size_t Cols> struct MatSum {
    static void compute(tapeout::In<Matrix<Rows, Cols>, "m"> m, tapeout::Out<double, "out"> out) {
        double acc = 0.0; for (double v : (*m).data) acc += v; out.set(acc);
    }
    TO_C(MatSum);
};
template <std::size_t N> struct ExplicitScale {

    static void compute(tapeout::In<double, "x"> x, tapeout::Out<double, "out"> out) {
        out.set(*x * static_cast<double>(N));
    }
    TO_C(ExplicitScale);
};
template <> struct ExplicitScale<5> {
    static void compute(tapeout::In<double, "x"> x, tapeout::Out<double, "out"> out) {
        out.set(*x * 5.0);
    }
    TO_C(ExplicitScale<5>);
};
template <std::size_t N> struct Drifting {
    int state = 0;
    void compute(tapeout::In<double, "x"> x, tapeout::Out<double, "out"> out) {
        out.set(*x + static_cast<double>(state));
    }
    TO_C(Drifting);
};
template <> struct Drifting<5> {
    int state = 0;
    static Drifting init() { return Drifting{10}; }
    void compute(tapeout::In<double, "x"> x, tapeout::Out<double, "out"> out) {
        out.set(*x + static_cast<double>(state));
    }
    TO_IC(Drifting);
};
template <std::size_t N> struct MaybeThrowDtor {
    double acc = 0.0;
    ~MaybeThrowDtor() noexcept(N != 5) {}
    void compute(tapeout::In<double, "x"> x, tapeout::Out<double, "out"> out) {
        if (!x.is_valid()) { out.invalidate(); return; }
        acc += *x; out.set(acc);
    }
    TO_C(MaybeThrowDtor);
};
template <std::size_t Fast, std::size_t Slow> struct MovingAveragePair {
    static void compute(tapeout::In<double, "x"> x, tapeout::Out<double, "out"> out) {
        out.set(*x + static_cast<double>(Fast) * 1000.0 + static_cast<double>(Slow));
    }
    TO_C(MovingAveragePair);
};
template <auto N> struct AutoScale {
    static_assert(std::is_same_v<decltype(N), std::size_t>);
    static void compute(tapeout::In<double, "x"> x, tapeout::Out<double, "out"> out) {
        out.set(*x * static_cast<double>(N));
    }
    TO_C(AutoScale);
};
template <auto Delta> struct AutoSignedOffset {
    static_assert(std::is_same_v<decltype(Delta), std::int64_t>);
    static void compute(tapeout::In<double, "x"> x, tapeout::Out<double, "out"> out) {
        out.set(*x + static_cast<double>(Delta));
    }
    TO_C(AutoSignedOffset);
};
template <std::size_t N> struct FixedScale {
    static void compute(tapeout::In<AutoVec<N>, "v"> v, tapeout::Out<double, "out"> out) {
        double acc = 0.0; for (double elem : (*v).data) acc += elem;
        out.set(acc * static_cast<double>(N));
    }
    TO_C(FixedScale);
};
template <std::size_t N> struct Combine {
    static void compute(tapeout::In<Vec<N>, "dyn"> dyn, tapeout::In<Vec<2>, "fixed"> fixed,
                        tapeout::Out<CfgBuf<WindowCfg{2, 2.5}>, "out"> out) {
        double s = 0.0; for (double v : (*dyn).data) s += v;
        CfgBuf<WindowCfg{2, 2.5}> res{};
        res.data[0] = (s + (*fixed).data[0]) * 2.5; res.data[1] = (s + (*fixed).data[1]) * 2.5;
        out.set(res);
    }
    TO_C(Combine);
};
struct RuntimeFilter {
    std::size_t window = 0;
    static RuntimeFilter init(tapeout::Param<SizeCfg, "cfg"> cfg) { return {cfg->window}; }
    void compute(tapeout::In<double, "x"> x, tapeout::Out<double, "out"> out) {
        out.set(*x + static_cast<double>(window));
    }
    TO_IC(RuntimeFilter);
};
template <SizeCfg C> struct TemplateFilter {
    static void compute(tapeout::In<double, "x"> x, tapeout::Out<double, "out"> out) {
        out.set(*x + static_cast<double>(C.window) * 100.0);
    }
    TO_C(TemplateFilter);
};
struct DirectWindow {
    std::size_t window = 0;
    static DirectWindow init(tapeout::Param<std::size_t, "window"> w) { return {*w}; }
    void compute(tapeout::In<double, "x"> x, tapeout::Out<double, "out"> out) {
        out.set(*x + ((window == ~std::size_t{0}) ? 999.0 : static_cast<double>(window)));
    }
    TO_IC(DirectWindow);
};
}  // namespace struct_test

TAPEOUT_TEMPLATE(struct_test::ConstantPoint, "custom_structural.hpp",
                 tapeout::Nttp<double, "x">, tapeout::Nttp<double, "y">);
TAPEOUT_TEMPLATE(struct_test::ConstImmovable, "custom_structural.hpp",
                 tapeout::Nttp<double, "x">, tapeout::Nttp<std::int64_t, "tag">);
TAPEOUT_TYPE(struct_test::ReadImmovable, "custom_structural.hpp");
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
                 tapeout::Nttp<std::uint64_t, "window">);
TAPEOUT_TEMPLATE(struct_test::FillVec, "custom_structural.hpp", tapeout::Nttp<std::size_t, "n">);
TAPEOUT_TEMPLATE(struct_test::RollingVector, "custom_structural.hpp",
                 tapeout::Nttp<std::size_t, "n", 8, 16>,
                 tapeout::Nttp<std::size_t, "window", 8, 16>);
TAPEOUT_TEMPLATE(struct_test::DotVec, "custom_structural.hpp", tapeout::Nttp<std::size_t, "n">);
TAPEOUT_TEMPLATE(struct_test::MatSum, "custom_structural.hpp",
                 tapeout::Nttp<std::size_t, "rows">, tapeout::Nttp<std::size_t, "cols">);
TAPEOUT_TEMPLATE(struct_test::ExplicitScale, "custom_structural.hpp",
                 tapeout::Nttp<std::size_t, "n">);
TAPEOUT_TEMPLATE(struct_test::Drifting, "custom_structural.hpp", tapeout::Nttp<std::size_t, "n">);
TAPEOUT_TEMPLATE(struct_test::MaybeThrowDtor, "custom_structural.hpp",
                 tapeout::Nttp<std::size_t, "n">);
TAPEOUT_TEMPLATE(struct_test::MovingAveragePair, "custom_structural.hpp",
                 tapeout::Nttp<std::size_t, "fast">, tapeout::Nttp<std::size_t, "slow">);
TAPEOUT_TEMPLATE(struct_test::AutoScale, "custom_structural.hpp", tapeout::Nttp<std::size_t, "n">);
TAPEOUT_TEMPLATE(struct_test::AutoSignedOffset, "custom_structural.hpp",
                 tapeout::Nttp<std::int64_t, "delta">);
TAPEOUT_TEMPLATE(struct_test::FixedScale, "custom_structural.hpp",
                 tapeout::Nttp<std::size_t, "n">);
TAPEOUT_TEMPLATE(struct_test::Combine, "custom_structural.hpp", tapeout::Nttp<std::size_t, "n">);
TAPEOUT_TYPE(struct_test::RuntimeFilter, "custom_structural.hpp");
TAPEOUT_TEMPLATE(struct_test::TemplateFilter, "custom_structural.hpp",
                 tapeout::Nttp<struct_test::SizeCfg, "cfg",
                               struct_test::SizeCfg{1}, struct_test::SizeCfg{2}>);
TAPEOUT_TYPE(struct_test::DirectWindow, "custom_structural.hpp");
"""

_REGISTRATIONS: tuple[str, ...] = (
    "tapeout::RegisterFamily<tapeout::ConstantF64>",
    "tapeout::RegisterFamily<tapeout::ConstantF32>",
    *(
        f"tapeout::Register<struct_test::{n}>"
        for n in ("ReadImmovable", "AddF64", "RuntimeFilter", "DirectWindow")
    ),
    *(
        f"tapeout::RegisterFamily<struct_test::{n}>"
        for n in (
            "ConstantPoint", "ConstImmovable", "ConstImmovablePair", "ConstPair",
            "ScaleConst", "AffineStructConst", "ScaleAndBias", "WindowSum",
            "FillVec", "RollingVector", "DotVec", "MatSum", "ExplicitScale",
            "Drifting", "MaybeThrowDtor", "MovingAveragePair", "AutoScale",
            "AutoSignedOffset", "FixedScale", "Combine", "TemplateFilter",
        )
    ),
)


def _dump_header(
    directory: Path,
    header: str,
    registrations: Sequence[str],
    *,
    header_name: str = "custom_structural.hpp",
) -> tuple[RegistrySpec, str]:
    (directory / header_name).write_text(header, encoding="utf-8")
    reg_lines = "\n".join(f"static const {d} r_{i}{{}};" for i, d in enumerate(registrations))
    main_cpp = (
        f'#include "{header_name}"\n'
        "#include <tapeout/registry.hpp>\n#include <iostream>\n"
        f"{reg_lines}\n"
        "int main() { return tapeout::dump_registry(std::cout, std::cerr); }\n"
    )
    raw_text = dump_registry(directory, main_cpp).read_text(encoding="utf-8")
    return load_registry_schema(raw_text), raw_text


def _replace_checked(text: str, old: str, new: str) -> str:
    assert old in text, f"Expected snippet not found in header: {old!r}"
    return text.replace(old, new)


def _with_cpp_type(raw_json: str, cpp_type: str, *paths: tuple[str | int, ...]) -> RegistrySpec:
    payload = json.loads(raw_json)
    for section, name, *path in paths:
        entry = next(item for item in payload[str(section)] if item["name"] == name)
        for key in path:
            entry = entry[key]
        entry["cpp_type"] = cpp_type
    return load_registry_schema(payload)


@pytest.fixture(scope="module")
def structural_fixture(tmp_path_factory: pytest.TempPathFactory) -> StructuralFixture:
    root = tmp_path_factory.mktemp("structural_emit")
    registry, raw_json = _dump_header(root, _CUSTOM_HEADER, _REGISTRATIONS)
    mod = generate_and_load(root, registry, name="_struct_emit_mod")
    return StructuralFixture(root, _CUSTOM_HEADER, raw_json, registry, mod)


def test_end_to_end_templated_nttp_nodes_compile_and_run(
    tmp_path: Path, structural_fixture: StructuralFixture
) -> None:
    """Covers ConstOut (incl. immovable plain + ListIn), signed zero, struct NTTPs, NTTP +
    runtime param override, zero-alloc WindowSum<N>, auto NTTP deduction, port literals,
    ExplicitScale<5>, MovingAveragePair, and MaybeThrowDtor<3> in one native run."""
    registry, m = structural_fixture.registry, structural_fixture.mod
    (tmp_path / "custom_structural.hpp").write_text(
        structural_fixture.header_text, encoding="utf-8"
    )

    # Verify Combine's dumped raw registry port type_args (inferred, scalar lit, struct lit).
    combine_entry = next(
        n for n in json.loads(structural_fixture.raw_json)["nodes"] if n["name"] == "Combine"
    )
    raw_ports = combine_entry["methods"][0]["ports"]
    expected_combine_args = [
        [{"kind": "parameter", "value": "n"}],
        [{"kind": "literal", "value": {"kind": "u64", "value": 2}}],
        [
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
        ],
    ]
    assert [p["type_args"] for p in raw_ports] == expected_combine_args

    exact_f32_big = (1 << 54) + (1 << 31)
    exact_f32_small = (1 << 24) + 2
    with Graph() as g:
        x = m.F64.external("x")
        av = m.AutoVec.external("av", n=3)
        dyn_v = m.Vec.external("dyn_v", n=3)
        fixed_v = m.Vec.external("fixed_v", n=2)

        c64_pos, c64_neg = m.ConstantF64(0.0), m.ConstantF64(-0.0)
        c32_big = m.ConstantF32(exact_f32_big)
        c32_small = m.ConstantF32(exact_f32_small)
        c32_neg = m.ConstantF32(-0.0)
        pt = m.ConstantPoint(x=3.5, y=-4.25)
        immov = m.ConstImmovable(x=9.5, tag=-(1 << 63))
        read_immov = m.ReadImmovable(single=immov, items=[immov])
        immov_pair = m.ConstImmovablePair(x=-6.25, tag=(1 << 63) - 1, extra=11.5)
        pair = m.ConstPair(a=10.5, b=2.25)

        added = m.AddF64(a=m.ScaleConst(x=x, factor=2.5), b=pair.first)
        assert isinstance(c64_neg.ref, OutputRef) and isinstance(added.ref, OutputRef)
        gather_id = g.add_node(TensorGather((c64_neg.ref, added.ref), (2,), "F64"))
        idx_const = g.add_node(
            TensorIndex(TensorSpec(OutputRef(gather_id, "value"), (2,)), (0,), "F64")
        )
        idx_dyn = g.add_node(
            TensorIndex(TensorSpec(OutputRef(gather_id, "value"), (2,)), (1,), "F64")
        )

        affine = m.AffineStructConst(
            x=x,
            cfg=m.AffineCfg(
                scale=exact_f32_big, offset=1.25, low=-(1 << 63), high=(1 << 64) - 1, enabled=True
            ),
        )
        sb = m.ScaleAndBias(x=x, scale=3.0, bias=7.0).unique_name("sb")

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

        for name, node in (
            ("pos0", c64_pos),
            ("neg0", c64_neg),
            ("f32_big", c32_big),
            ("f32_small", c32_small),
            ("f32_neg0", c32_neg),
            ("pt", pt),
            ("immov", immov),
            ("immov_plain", read_immov.plain),
            ("immov_listed", read_immov.listed),
            ("immov_first", immov_pair.first),
            ("immov_second", immov_pair.second),
            ("pair_second", pair.second),
            ("affine", affine),
            ("sb", sb),
            ("w3", m.WindowSum(x=x, window=3)),
            ("w5", m.WindowSum(x=x, window=5)),
            ("auto_offset", m.AutoSignedOffset(x=m.AutoScale(x=x, n=5), delta=-7)),
            ("auto_zero", m.AutoScale(x=x, n=0)),
            ("fixed_vec_scaled", m.FixedScale(v=av)),
            ("combined", m.Combine(dyn=dyn_v, fixed=fixed_v)),
            ("scale5", m.ExplicitScale(x=x, n=5)),
            ("ma_pair", m.MovingAveragePair(x=x, fast=5, slow=100)),
            ("dtor_ok", m.MaybeThrowDtor(x=x, n=3)),
        ):
            g.add_output(name, node)
        g.add_output_ref("gather_const", OutputRef(idx_const, "element"), type_name="F64")
        g.add_output_ref("gather_dyn", OutputRef(idx_dyn, "element"), type_name="F64")
        g.add_output_ref("np_neg0", OutputRef(np_neg_id, "output"), type_name="F32")
        g.add_output_ref("np_pos0", OutputRef(np_pos_id, "output"), type_name="F32")

    graph_json = g.to_json()
    contract_ports = json.loads(graph_json)["contracts"]["nodes"]["Combine"]["methods"][0]["ports"]
    assert [p["type_args"] for p in contract_ports] == expected_combine_args

    wire_snap = load_graph_json(graph_json)
    live_spec = lower_board(g, registry)
    assert live_spec == lower_board(wire_snap, registry)
    assert c64_neg.ref not in live_spec.in_place

    bundle = compile_board(g, registry, name="structural_board", shared=False)
    assert bundle == compile_board(wire_snap, registry, name="structural_board", shared=False)

    layout_hpp, init_cpp = bundle["board_layout.hpp"], bundle["init.cpp"]
    for snippet in (
        "inline constexpr Const",
        "// ConstOut node ConstantF64 (outputs: output)",
        "// ConstOut node ConstImmovable (outputs: out)",
        "::struct_test::WindowSum<::std::uint64_t{3ULL}>",
        "::struct_test::WindowSum<::std::uint64_t{5ULL}>",
        "::tapeout::ConstantF64<-0.0>",
        "::tapeout::ConstantF32<-0.0f>",
    ):
        assert snippet in layout_hpp
    assert "std::bit_cast" not in layout_hpp and "std::bit_cast" not in init_cpp
    assert "static_cast<" not in layout_hpp
    assert "verify_node_contract<::tapeout::ConstantF64<0.0>" in init_cpp
    init_fn = init_cpp.split("static void init_0(", 1)[1]
    assert "ConstantF64<" not in init_fn and "ConstImmovable<" not in init_fn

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
            if (g_count_allocs.load(std::memory_order_relaxed))
                g_allocs.fetch_add(1, std::memory_order_relaxed);
            void* p = std::malloc(size == 0 ? 1 : size);
            if (!p) throw std::bad_alloc();
            return p;
        }}
        void operator delete(void* p) noexcept {{ std::free(p); }}
        void operator delete(void* p, std::size_t) noexcept {{ std::free(p); }}

        int main() {{
            const auto& d = lookup("structural_board");
            const float exp_big = static_cast<float>((1ULL << 54) + (1ULL << 31));
            const float exp_small = static_cast<float>((1ULL << 24) + 2ULL);
            {{
                Host h(d, {json.dumps(params_default)});
                auto out_f64 = [&](const char* k) {{
                    return *static_cast<const double*>(h.output(k).data);
                }};
                auto out_f32 = [&](const char* k) {{
                    return *static_cast<const float*>(h.output(k).data);
                }};
                assert(out_f64("pos0") == 0.0 && !std::signbit(out_f64("pos0")));
                assert(out_f64("neg0") == 0.0 && std::signbit(out_f64("neg0")));
                assert(out_f64("gather_const") == 0.0 && std::signbit(out_f64("gather_const")));
                assert(out_f32("f32_neg0") == 0.0f && std::signbit(out_f32("f32_neg0")));
                assert(out_f32("f32_big") == exp_big && out_f32("f32_small") == exp_small);
                assert(out_f32("np_neg0") == 0.0f && std::signbit(out_f32("np_neg0")));
                assert(out_f32("np_pos0") == 0.0f && !std::signbit(out_f32("np_pos0")));

                const auto& pt = *static_cast<const struct_test::Point2D*>(h.output("pt").data);
                assert(pt.x == 3.5 && pt.y == -4.25);

                const auto& immov =
                    *static_cast<const struct_test::ImmovableVal*>(h.output("immov").data);
                assert(immov.x == 9.5 && immov.tag == INT64_MIN);
                assert(value(h.output("immov_plain")) == 9.5);
                assert(value(h.output("immov_listed")) == 9.5);
                const auto& immov_first =
                    *static_cast<const struct_test::ImmovableVal*>(h.output("immov_first").data);
                assert(immov_first.x == -6.25 && immov_first.tag == INT64_MAX);
                assert(value(h.output("immov_second")) == 11.5);
                assert(out_f32("pair_second") == 2.25f);

                auto av_in = h.input("av");
                *static_cast<struct_test::AutoVec<std::size_t{{3}}>*>(av_in.data) =
                    struct_test::AutoVec<std::size_t{{3}}>{{{{1.0, 2.0, 3.0}}}};
                av_in.mark();
                auto dyn_in = h.input("dyn_v");
                *static_cast<struct_test::Vec<3>*>(dyn_in.data) =
                    struct_test::Vec<3>{{{{1.0, 2.0, 3.0}}}};
                dyn_in.mark();
                auto fix_in = h.input("fixed_v");
                *static_cast<struct_test::Vec<2>*>(fix_in.data) =
                    struct_test::Vec<2>{{{{4.0, 10.0}}}};
                fix_in.mark();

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
                assert(value(h.output("affine")) == 6.0 * static_cast<double>(exp_big) + 1.25);
                assert(value(h.output("sb")) == 6.0 * 3.0 + 7.0);
                assert(value(h.output("auto_offset")) == 6.0 * 5.0 - 7.0);
                assert(value(h.output("auto_zero")) == 0.0);
                assert(value(h.output("fixed_vec_scaled")) == 18.0);
                const auto& comb = *static_cast<
                    const struct_test::CfgBuf<struct_test::WindowCfg{{2, 2.5}}>*>(
                    h.output("combined").data);
                assert(comb.data[0] == 25.0 && comb.data[1] == 40.0);
                assert(value(h.output("scale5")) == 30.0);
                assert(value(h.output("ma_pair")) == 6.0 + 5000.0 + 100.0);
                assert(value(h.output("dtor_ok")) == 21.0);
            }}
            {{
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
    tmp_path: Path, structural_fixture: StructuralFixture
) -> None:
    registry, m = structural_fixture.registry, structural_fixture.mod
    with Graph() as g:
        g.add_output("answer", m.ConstantF64(42.0))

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
                dlsym(lib, "tapeout_board_v4"));
            assert(d);
            { Host h(*d); assert(value(h.output("answer")) == 42.0); }
            assert(dlclose(lib) == 0);
        }
        """,
        shared=True,
        const_shared=bundle,
    )
    darwin = sys.platform == "darwin"
    flags = ["-gUj"] if darwin else ["-D", "--defined-only", "-j"]
    lib = tmp_path / "const_shared" / "board.so"
    assert subprocess.check_output(["nm", *flags, lib], text=True).split() == [
        "_tapeout_board_v4" if darwin else "tapeout_board_v4"
    ]


def test_templated_family_rolling_vector_and_non_probe_instantiation(
    tmp_path: Path, structural_fixture: StructuralFixture
) -> None:
    """RegisterFamily<RollingVector> supports arbitrary non-probe sizes (3, 5, 32) even after
    header-only changes to registration probes (8,16 -> 4,8)."""
    registry, m = structural_fixture.registry, structural_fixture.mod

    with Graph() as g:
        x = m.F64.external("x")
        offset = m.F64.external("offset")
        ext_v3 = m.Vec.external("ext_v3", n=3)
        ext_v32 = m.Vec.external("ext_v32", n=32)

        v3 = m.FillVec(x=m.AddF64(a=x, b=offset), n=3)
        roll3 = m.RollingVector(x=v3.trigger_like(x), window=2)
        v5 = m.FillVec(x=x, n=5)
        roll5 = m.RollingVector(x=v5.trigger_like(x), window=3)

        for name, out in (
            ("v3", v3),
            ("roll3", roll3),
            ("dot3", m.DotVec(a=roll3, b=ext_v3)),
            ("dot5", m.DotVec(a=roll5, b=v5)),
            ("roll32", m.RollingVector(x=ext_v32, window=32)),
        ):
            g.add_output(name, out)

    wire_snap = load_graph_json(g.to_json())
    bundle = compile_board(g, registry, name="family_board", shared=False)
    assert bundle == compile_board(wire_snap, registry, name="family_board", shared=False)
    sz = "::" + registry.type_map()["Vec"].nttp_params[0].cpp_type
    layout = bundle["board_layout.hpp"]
    assert f"::struct_test::RollingVector<{sz}{{3ULL}}, {sz}{{2ULL}}>" in layout
    assert f"::struct_test::RollingVector<{sz}{{5ULL}}, {sz}{{3ULL}}>" in layout
    assert f"::struct_test::RollingVector<{sz}{{32ULL}}, {sz}{{32ULL}}>" in layout

    (tmp_path / "custom_structural.hpp").write_text(
        _replace_checked(structural_fixture.header_text, ", 8, 16>", ", 4, 8>"),
        encoding="utf-8",
    )
    compile_cpp(
        tmp_path,
        """
        #include <host.hpp>
        #include "custom_structural.hpp"
        #include <cassert>

        int main() {
            Host h(lookup("family_board"));
            auto offset = h.input("offset"), inp = h.input("x");
            *static_cast<double*>(offset.data) = 0.0; offset.mark();
            auto ext = h.input("ext_v3");
            *static_cast<struct_test::Vec<3>*>(ext.data) = struct_test::Vec<3>{{1.0, 2.0, 3.0}};
            ext.mark();
            const auto& r3 = *static_cast<const struct_test::Vec<3>*>(h.output("roll3").data);

            *static_cast<double*>(inp.data) = 1.0; inp.mark(); h.run();
            assert(r3.data[0] == 1.0 && r3.data[1] == 2.0 && r3.data[2] == 3.0);
            assert(value(h.output("dot3")) == 14.0 && value(h.output("dot5")) == 55.0);

            // Offset updates v3 without triggering roll3.
            *static_cast<double*>(offset.data) = 2.0; offset.mark(); h.run();
            assert(static_cast<const struct_test::Vec<3>*>(h.output("v3").data)->data[0] == 3.0);
            assert(r3.data[0] == 1.0 && r3.data[1] == 2.0 && r3.data[2] == 3.0);
            *static_cast<double*>(offset.data) = 0.0; offset.mark();

            *static_cast<double*>(inp.data) = 2.0; inp.mark(); h.run();
            assert(r3.data[0] == 3.0 && r3.data[1] == 6.0 && r3.data[2] == 9.0);
            assert(value(h.output("dot3")) == 42.0 && value(h.output("dot5")) == 330.0);

            *static_cast<double*>(inp.data) = 4.0; inp.mark(); h.run();
            assert(r3.data[0] == 6.0 && r3.data[1] == 12.0 && r3.data[2] == 18.0);
            assert(value(h.output("dot3")) == 84.0 && value(h.output("dot5")) == 1540.0);

            // Non-probe Vec<32> / window=32 eviction over 33 ticks.
            auto x32 = h.input("ext_v32");
            static_cast<struct_test::Vec<32>*>(x32.data)->data.fill(1.0);
            for (int i = 0; i < 33; ++i) { x32.mark(); h.run(); }
            const auto& r32 = *static_cast<const struct_test::Vec<32>*>(h.output("roll32").data);
            assert(r32.data[31] == 32.0);
        }
        """,
        family_board=bundle,
    )


def test_rolling_vector_from_external_tensor_over_stdio(
    tmp_path: Path, structural_fixture: StructuralFixture
) -> None:
    registry, m = structural_fixture.registry, structural_fixture.mod
    (tmp_path / "custom_structural.hpp").symlink_to(
        structural_fixture.root / "custom_structural.hpp"
    )
    with Graph() as g:
        vectors = m.Vec.external_tensor("vectors", (2,), n=3)
        g.add_output("rolling", m.RollingVector(x=vectors[1].trigger_like(vectors), window=5))

    bundle = compile_board(g, registry, name="rolling_board")
    assert bundle == compile_board(load_graph_json(g.to_json()), registry, name="rolling_board")

    server = build_server(tmp_path, bundle, main=Path(__file__).with_name("vec_server.cpp"))
    with server.start() as board:
        for sample, total in (
            ([1, 10, -2], [1, 10, -2]),
            ([2, 10, 3], [3, 20, 1]),
            ([3, 10, -4], [6, 30, -3]),
            ([4, 10, 5], [10, 40, 2]),
            ([5, 10, -6], [15, 50, -4]),
            ([6, 10, 7], [20, 50, 5]),  # Evicts the first vector.
        ):
            board.set(vectors=[{"data": [100, 200, 300]}, {"data": sample}])
            board.call()
            assert board.get("rolling") == {"data": total}


def test_shared_board_binds_concrete_value_types(
    tmp_path: Path, structural_fixture: StructuralFixture
) -> None:
    registry, m = structural_fixture.registry, structural_fixture.mod
    (tmp_path / "custom_structural.hpp").write_text(
        structural_fixture.header_text, encoding="utf-8"
    )
    with Graph() as g:
        g.add_output("one", m.Matrix.external("m", rows=3, cols=5))
        g.add_output("many", m.Matrix.external_tensor("batch", (2,), rows=3, cols=5))

    compile_cpp(
        tmp_path,
        """
        #include <tapeout/board.hpp>
        #include "custom_structural.hpp"
        #include <cassert>
        #include <stdexcept>

        int main(int argc, char** argv) {
            using M = struct_test::Matrix<3, 5>;
            using Transposed = struct_test::Matrix<5, 3>;
            assert(argc == 2);
            auto board = tapeout::Board::load(argv[1]);
            for (const auto& p : board.inputs()) {
                assert(p.type == "Matrix<3,5>" && p.count == (p.name == "batch" ? 2 : 0));
                assert(!p.is_event);
            }
            for (const auto& p : board.outputs()) {
                assert(p.type == "Matrix<3,5>" && p.count == (p.name == "many" ? 2 : 0));
                assert(p.is_event);
            }
            auto one = board.event<M>("one");
            auto many = board.event_buffer<M>("many");
            board.input<M>("m").set(M{{7}});
            assert(one.fired() && (*one).data[0] == 7 && !many.fired());
            auto batch = board.input_buffer<M>("batch");
            batch.values()[1] = M{{9}}; batch.mark();
            assert(many.fired() && many.values()[1].data[0] == 9);
            try { board.input<Transposed>("m"); assert(false); }
            catch (const std::invalid_argument&) {}
            try { board.input_buffer<Transposed>("batch"); assert(false); }
            catch (const std::invalid_argument&) {}
        }
        """,
        shared=True,
        link_host=True,
        matrix=compile_board(g, registry, shared=True),
    )


def test_mixed_runtime_and_template_size_t_config_and_direct_size_t_param_native(
    tmp_path: Path, structural_fixture: StructuralFixture
) -> None:
    """Mixed runtime + template SizeCfg{std::size_t window} and direct Param<std::size_t>
    compile, execute with independent runtime instances, and reject -1 and 2^64."""
    (tmp_path / "custom_structural.hpp").write_text(
        structural_fixture.header_text, encoding="utf-8"
    )
    reg_sz = _with_cpp_type(
        structural_fixture.raw_json, "std::size_t",
        ("nodes", "DirectWindow", "params"),
        ("nodes", "RuntimeFilter", "params", "fields", 0),
        ("nodes", "TemplateFilter", "nttp_params", 0, "fields", 0),
    )
    mod_sz = generate_and_load(tmp_path, reg_sz, name="size_t_cfg_sz_bindings")
    with Graph() as g:
        x = mod_sz.F64.external("x")
        g.add_output(
            "rt", mod_sz.RuntimeFilter(x=x, cfg=mod_sz.SizeCfg(window=3)).unique_name("rt_cfg")
        )
        g.add_output("tpl", mod_sz.TemplateFilter(x=x, cfg=mod_sz.SizeCfg(window=7)))
        g.add_output("dir_out", mod_sz.DirectWindow(x=x, window=5).unique_name("direct_w"))

    bundle = compile_board(load_graph_json(g.to_json()), reg_sz, name="sz_board", shared=False)
    assert bundle == compile_board(g, reg_sz, name="sz_board", shared=False)

    default_params = export_params_json(g)
    compile_cpp(
        tmp_path,
        f"""
        #include <host.hpp>
        #include <cassert>
        #include <string>

        int main() {{
            const auto& d = lookup("sz_board");
            auto check_run = [&](const std::string& p, double rt, double tpl, double dir) {{
                Host h(d, p);
                auto xin = h.input("x"); *static_cast<double*>(xin.data) = 10.0; xin.mark();
                h.run();
                assert(*static_cast<const double*>(h.output("rt").data) == rt);
                assert(*static_cast<const double*>(h.output("tpl").data) == tpl);
                assert(*static_cast<const double*>(h.output("dir_out").data) == dir);
            }};
            check_run(R"JSON({default_params})JSON", 13.0, 710.0, 15.0);
            check_run(
                R"JSON([{{"unique_name":"rt_cfg","value":{{"window":42}}}},
                        {{"unique_name":"direct_w","value":18446744073709551615}}])JSON",
                52.0, 710.0, 1009.0);

            auto expect_reject = [&](const std::string& bad, const char* expected) {{
                try {{ Host h(d, bad); assert(false); }}
                catch (const std::runtime_error& e) {{
                    assert(std::string_view(e.what()).find(expected) != std::string_view::npos);
                }}
            }};
            expect_reject(
                R"JSON([{{"unique_name":"rt_cfg","value":{{"window":-1}}}},
                        {{"unique_name":"direct_w","value":5}}])JSON",
                "expected an unsigned integer");
            expect_reject(
                R"JSON([{{"unique_name":"rt_cfg","value":{{"window":18446744073709551616}}}},
                        {{"unique_name":"direct_w","value":5}}])JSON",
                "integer out of range");
            expect_reject(
                R"JSON([{{"unique_name":"rt_cfg","value":{{"window":3}}}},
                        {{"unique_name":"direct_w","value":-1}}])JSON",
                "expected an unsigned integer");
            expect_reject(
                R"JSON([{{"unique_name":"rt_cfg","value":{{"window":3}}}},
                        {{"unique_name":"direct_w","value":18446744073709551616}}])JSON",
                "integer out of range");
        }}
        """,
        sz_board=bundle,
    )


# ---------------------------------------------------------------------------
# Compile-time safety gates (1 crisp check per distinct C++20 static_assert)
# ---------------------------------------------------------------------------


_EXTRA_FIELD = ((
    "struct SizeCfg { std::size_t window; };",
    "struct SizeCfg { std::size_t window; bool normalize = true; };",
),)
_ARITY_ERROR = "parameter struct has extra/defaulted fields not present in registry"
_ORDER_ERROR = "NTTP parameter name/order does not match registry"


@pytest.mark.parametrize(("output", "changes", "diagnostics"), [
    pytest.param(
        lambda m: m.WindowSum(x=m.F64.external("x"), window=0),
        (), ("WindowSum requires Window > 0",), id="window0",
    ),
    pytest.param(
        lambda m: m.Drifting(x=m.F64.external("x"), n=5),
        (), ("specialization method count does not match registry family contract",), id="drift",
    ),
    pytest.param(
        lambda m: m.ExplicitScale(x=m.F64.external("x"), n=5),
        ((
            "TO_C(ExplicitScale<5>);",
            "using tapeout_methods = ExplicitScale<2>::tapeout_methods;",
        ),),
        ("specialization method tag owner does not match node specialization",),
        id="borrowed_alias",
    ),
    pytest.param(
        lambda m: m.MaybeThrowDtor(x=m.F64.external("x"), n=5),
        (), ("destructor must be noexcept",), id="throwing_dtor",
    ),
    pytest.param(
        lambda m: m.MovingAveragePair(x=m.F64.external("x"), fast=5, slow=100),
        ((
            "template <std::size_t Fast, std::size_t Slow> struct MovingAveragePair",
            "template <std::size_t Slow, std::size_t Fast> struct MovingAveragePair",
        ), (
            'tapeout::Nttp<std::size_t, "fast">, tapeout::Nttp<std::size_t, "slow">',
            'tapeout::Nttp<std::size_t, "slow">, tapeout::Nttp<std::size_t, "fast">',
        )),
        (_ORDER_ERROR,), id="swap_node",
    ),
    pytest.param(
        lambda m: m.Matrix.external("m", rows=3, cols=5),
        ((
            "template <std::size_t Rows, std::size_t Cols> struct Matrix",
            "template <std::size_t Cols, std::size_t Rows> struct Matrix",
        ), (
            'TAPEOUT_TEMPLATE(struct_test::Matrix, "custom_structural.hpp",\n                 '
            'tapeout::Nttp<std::size_t, "rows">, tapeout::Nttp<std::size_t, "cols">);',
            'TAPEOUT_TEMPLATE(struct_test::Matrix, "custom_structural.hpp",\n                 '
            'tapeout::Nttp<std::size_t, "cols">, tapeout::Nttp<std::size_t, "rows">);',
        )),
        (_ORDER_ERROR, "Matrix", "rows"), id="swap_val",
    ),
    pytest.param(
        lambda m: m.RuntimeFilter(x=m.F64.external("x"), cfg=m.SizeCfg(window=4)),
        _EXTRA_FIELD, (_ARITY_ERROR,), id="rt_arity",
    ),
    pytest.param(
        lambda m: m.TemplateFilter(x=m.F64.external("x"), cfg=m.SizeCfg(window=4)),
        _EXTRA_FIELD, (_ARITY_ERROR,), id="nttp_arity",
    ),
])
def test_compile_time_safety_gates(
    tmp_path: Path, structural_fixture: StructuralFixture,
    output: Callable[[ModuleType], Scalar[Value]],
    changes: tuple[tuple[str, str], ...], diagnostics: tuple[str, ...],
) -> None:
    header = structural_fixture.header_text
    for old, new in changes:
        header = _replace_checked(header, old, new)
    (tmp_path / "custom_structural.hpp").write_text(header, encoding="utf-8")
    with Graph() as graph:
        graph.add_output("out", output(structural_fixture.mod))
    bundle = compile_board(graph, structural_fixture.registry, shared=False)
    stderr = _compile_init_expect_failure(tmp_path, bundle)
    for message in diagnostics:
        assert message in stderr


@pytest.mark.parametrize("case", ["same_alias", "distinct_node", "distinct_val", "distinct_field"])
def test_stale_header_nttp_cpp_type_identity(
    tmp_path: Path, structural_fixture: StructuralFixture, case: str,
) -> None:
    (tmp_path / "custom_structural.hpp").write_text(
        structural_fixture.header_text, encoding="utf-8"
    )
    scalar = ("nodes", "ExplicitScale", "nttp_params", 0)
    fields = (
        ("nodes", "RuntimeFilter", "params", "fields", 0),
        ("nodes", "TemplateFilter", "nttp_params", 0, "fields", 0),
    )
    paths: tuple[tuple[str | int, ...], ...]
    diagnostic = "scalar NTTP C++ type does not match registry"
    graph = Graph()
    if case == "distinct_val":
        paths = (("types", "Vec", "nttp_params", 0),)
        graph.declare_scalar_external("v", ValueType("Vec", (("n", StructuralScalar("u64", 3)),)))
        value = ExternalRef("v")
        last = graph.add_node(NodeCall("DotVec", inputs=(("a", value), ("b", value))))
    else:
        graph.declare_scalar_external("x", "F64")
        inputs = (("x", ExternalRef("x")),)
        if case == "distinct_field":
            # A runtime parameter uses this struct before the template argument does.
            paths = fields
            diagnostic = "NTTP struct field C++ type does not match registry"
            last = graph.add_node(NodeCall(
                "RuntimeFilter", inputs=inputs, params=DecodedParamStruct((("window", 3),)),
            ))
        else:
            paths = (scalar, *fields) if case == "same_alias" else (scalar,)
            last = graph.add_node(NodeCall(
                "ExplicitScale", inputs=inputs, nttp_args=(("n", StructuralScalar("u64", 5)),),
            ))
        if case != "distinct_node":
            cfg = StructuralStruct((("window", StructuralScalar("u64", 4)),))
            last = graph.add_node(NodeCall(
                "TemplateFilter", inputs=(("x", OutputRef(last, "out")),),
                nttp_args=(("cfg", cfg),),
            ))
    graph.add_output_ref("out", OutputRef(last, "out"), type_name="F64")
    cpp_type = "struct_test::SameU64" if case == "same_alias" else "struct_test::DistinctU64"
    registry = _with_cpp_type(structural_fixture.raw_json, cpp_type, *paths)
    bundle = compile_board(graph, registry, name=case, shared=False)
    if case == "same_alias":
        assert "::struct_test::SameU64>()" in bundle["init.cpp"]
        _compile_init_expect_success(tmp_path, bundle)
    else:
        assert diagnostic in _compile_init_expect_failure(tmp_path, bundle)
