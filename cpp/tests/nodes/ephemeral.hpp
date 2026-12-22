#pragma once

#include "structs.hpp"
#include "tensors.hpp"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <type_traits>

template <>
struct tapeout::ValueSpec<std::int64_t> {
    static std::int64_t invalid() noexcept { return 0; }
    static void invalidate(std::int64_t& v) noexcept { v = invalid(); }
    static bool is_valid(const std::int64_t& v) noexcept { return v != 0; }
};
template <>
struct tapeout::AlwaysLoadable<std::int64_t> : std::true_type {};
TAPEOUT_TYPE(std::int64_t, "nodes/ephemeral.hpp");

namespace tapeout_test {

using tapeout::EphemeralOut;

template <std::size_t M, std::size_t K, std::size_t N>
struct EphemeralMatMul {
    static void compute(In<Matrix<double, M, K>, "a"> a, In<Matrix<double, K, N>, "b"> b,
                        EphemeralOut<Matrix<double, M, N>, "out"> out) {
        MatMul<M, K, N>::compute(a, b, Out<Matrix<double, M, N>, "out">{out.data()});
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, EphemeralMatMul, compute)>;
};

template <class Output>
struct Scale {
    static void compute(In<Vector<double>, "x"> x, Output y) {
        for (std::size_t i = 0; i < y.size(); ++i) y[i] = 2 * x[i];
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, Scale, compute)>;
    using tapeout_shapes = tapeout::shapes<tapeout::Shape<"y", "tensor_shapes.like_x">>;
};

using ScaleVector = Scale<Out<Vector<double>, "y">>;
using EphemeralScale = Scale<EphemeralOut<Vector<double>, "y">>;

struct MakePoints {
    static void compute(In<Vector<double, 2>, "x"> x, EphemeralOut<Vector<Point2D, 2>, "points"> points) {
        for (std::size_t i = 0; i < x.size(); ++i) points[i] = {x[i], 2 * x[i]};
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, MakePoints, compute)>;
};

struct Round {
    static void compute(In<Vector<double, 2>, "x"> x, EphemeralOut<Vector<std::int64_t, 2>, "counts"> counts) {
        for (std::size_t i = 0; i < x.size(); ++i) counts[i] = static_cast<std::int64_t>(x[i]);
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, Round, compute)>;
};

struct SumCounts {
    static void compute(In<Vector<std::int64_t, 2>, "counts"> counts, Out<double, "out"> out) {
        *out = static_cast<double>(counts[0] + counts[1]);
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, SumCounts, compute)>;
};

struct CheckAlignment {
    static void compute(In<Vector<double, 5>, "x"> x, In<Vector<double, 5>, "gather"> gather,
                        Out<Vector<double, 5>, "values"> values, Out<Vector<float, 8>, "floats"> floats,
                        EphemeralOut<Vector<double, 5>, "local"> local,
                        EphemeralOut<Vector<double, 5>, "local2"> local2,
                        EphemeralOut<Vector<double, 65>, "large"> large,
                        EphemeralOut<Vector<Point2D, 3>, "points"> points) {
        auto check = [](const auto& port) {
            assert(reinterpret_cast<std::uintptr_t>(port.data()) % 32 == 0);
        };
        check(x);
        check(gather);
        check(values);
        check(floats);
        // Two locals: one alone can land on the boundary by chance.
        check(local);
        check(local2);
        check(large);
        check(points);
        for (std::size_t i = 0; i < x.size(); ++i) values[i] = local[i] = local2[i] = x[i] + gather[i];
        for (float& v : floats.span()) v = static_cast<float>(x[0]);
        for (double& v : large.span()) v = gather[0];
        for (auto& p : points.span()) p = {x[0], gather[0]};
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, CheckAlignment, compute)>;
};

struct FillMatrix {
    static void compute(In<double, "x"> x, EphemeralOut<Matrix<double, 1000, 1000>, "out"> out) {
        if (!x.is_valid()) return out.invalidate();
        for (double& v : out.span()) v = *x;
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, FillMatrix, compute)>;
};

}  // namespace tapeout_test

TAPEOUT_TEMPLATE(tapeout_test::EphemeralMatMul, "nodes/ephemeral.hpp", tapeout::Nttp<std::size_t, "M">,
                 tapeout::Nttp<std::size_t, "K">, tapeout::Nttp<std::size_t, "N">);
TAPEOUT_TYPE(tapeout_test::ScaleVector, "nodes/ephemeral.hpp");
TAPEOUT_TYPE(tapeout_test::EphemeralScale, "nodes/ephemeral.hpp");
TAPEOUT_TYPE(tapeout_test::MakePoints, "nodes/ephemeral.hpp");
TAPEOUT_TYPE(tapeout_test::Round, "nodes/ephemeral.hpp");
TAPEOUT_TYPE(tapeout_test::SumCounts, "nodes/ephemeral.hpp");
TAPEOUT_TYPE(tapeout_test::CheckAlignment, "nodes/ephemeral.hpp");
TAPEOUT_TYPE(tapeout_test::FillMatrix, "nodes/ephemeral.hpp");
