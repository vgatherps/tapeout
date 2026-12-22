#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include <tapeout/eigen.hpp>

#include "nodes/sample.hpp"
#include "nodes/tensors.hpp"

#include <array>
#include <concepts>
#include <span>

namespace eigen_tests {

using tapeout::EventIn;
using tapeout::EventOut;
using tapeout::In;
using tapeout::Matrix;
using tapeout::Out;
using tapeout::Vector;

template <class P>
concept Mappable = requires(P p) { as_eigen(p); };

static_assert(!Mappable<In<Vector<overloads::Sample>, "x">>);
static_assert(!Mappable<EventIn<Matrix<overloads::Sample, 2, 3>, "x">>);

TEST_CASE("Eigen MatMul matches the 2x3 by 3x4 loops") {
    const double left[]{1, 4, -2, 5, 3, 6};
    const double right[]{2, 3, 5, 7, -11, 13, 17, 19, 23, -29, 31, 37};
    std::array<double, 8> expected{}, result{};
    In<Matrix<double, 2, 3>, "a"> a{left};
    In<Matrix<double, 3, 4>, "b"> b{right};
    tapeout_test::MatMul<2, 3, 4>::compute(a, b, Out<Matrix<double, 2, 4>, "out">{expected.data()});

    SUBCASE("fixed sizes") {
        Out<Matrix<double, 2, 4>, "out"> out{result.data()};
        static_assert(std::same_as<decltype(as_eigen(a)), Eigen::Map<const Eigen::Matrix<double, 2, 3>>>);
        as_eigen(out).noalias() = as_eigen(a) * as_eigen(b);
    }
    SUBCASE("ephemeral output with dynamic columns") {
        tapeout::EphemeralOut<Matrix<double, 2, 4>, "out"> fixed{result.data()};
        tapeout::EphemeralOut<Matrix<double, 2>, "out"> out = fixed;
        as_eigen(out).noalias() = as_eigen(a) * as_eigen(b);
    }
    SUBCASE("dynamic sizes") {
        In<Matrix<double>, "a"> x{left, 2, 3};
        In<Matrix<double>, "b"> y{right, 3, 4};
        Out<Matrix<double>, "out"> out{result.data(), 2, 4};
        static_assert(std::same_as<decltype(as_eigen(out)), Eigen::Map<Eigen::MatrixXd>>);
        as_eigen(out).noalias() = as_eigen(x) * as_eigen(y);
    }
    CHECK(result == expected);
}

TEST_CASE("A fixed row stride survives a dynamic column count") {
    double values[]{1, 2, 3, 4, 5, 6};
    Matrix<double, 2> m{values, 3};
    auto row = as_eigen(m.row(1));
    static_assert(decltype(row)::InnerStrideAtCompileTime == 2);
    static_assert(decltype(row)::ColsAtCompileTime == Eigen::Dynamic);
    CHECK(row == Eigen::RowVector3d(2, 4, 6));
    row[2] = 7;
    CHECK(as_eigen(m)(1, 2) == 7);
    CHECK(as_eigen(m.col(2))[0] == 5);
}

TEST_CASE("A dynamic row stride comes from the input, not the column count") {
    const double values[]{1, 2, 3, 4, 5, 6};
    EventIn<Matrix<double, std::dynamic_extent, 3>, "x"> x{values, 2};
    auto row = tapeout::as_eigen(x.row(1));
    static_assert(decltype(row)::InnerStrideAtCompileTime == Eigen::Dynamic);
    static_assert(decltype(row)::ColsAtCompileTime == 3);
    static_assert(std::same_as<decltype(row.data()), const double*>);
    CHECK(row == Eigen::RowVector3d(2, 4, 6));
    CHECK(as_eigen(x).data() == values);
}

TEST_CASE("Vector maps borrow the payload without triggering an event") {
    const float input[]{2, 3, 5};
    float output[3]{};
    bool fired = false;
    EventIn<Vector<float, 3>, "x"> x{input};
    EventOut<Vector<float>, "y"> y{output, 3, fired};
    static_assert(std::same_as<decltype(as_eigen(x)), Eigen::Map<const Eigen::Vector3f>>);
    static_assert(std::same_as<decltype(as_eigen(y)), Eigen::Map<Eigen::VectorXf>>);
    as_eigen(y) = 2 * as_eigen(x);
    CHECK(as_eigen(Vector<const float>{output, 3}) == Eigen::Vector3f(4, 6, 10));
    CHECK_FALSE(fired);
}

TEST_CASE("A one-row matrix still maps consecutive elements") {
    const double input[]{1, 2, 3};
    const Matrix<const double, 1, 3> m{input};
    CHECK(as_eigen(m) == Eigen::RowVector3d(1, 2, 3));
}

}  // namespace eigen_tests
