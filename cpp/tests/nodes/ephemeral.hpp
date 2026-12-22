#pragma once

#include "structs.hpp"
#include "tensors.hpp"

#include <cstddef>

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
TAPEOUT_TYPE(tapeout_test::FillMatrix, "nodes/ephemeral.hpp");
