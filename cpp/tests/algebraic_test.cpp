#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include <tapeout/algebraic.hpp>
#include <tapeout/tensor.hpp>

#include <array>
#include <cmath>
#include <concepts>
#include <limits>
#include <span>

using tapeout::Algebraic;
using tapeout::algebraic_dot;
using tapeout::algebraic_sum;

static constexpr double invalid = std::numeric_limits<double>::quiet_NaN();
static constexpr double inf = std::numeric_limits<double>::infinity();

// Hide a value from the optimizer, which would otherwise answer the checks at compile time.
static double opaque(double x) {
    volatile double hidden = x;
    return hidden;
}

TEST_CASE("arithmetic stays algebraic with plain numbers on either side") {
    constexpr Algebraic x = 6.0;
    static_assert(std::same_as<decltype(x + 1.0), Algebraic<double>>);
    static_assert(std::same_as<decltype(2 * x), Algebraic<double>>);
    static_assert(std::same_as<decltype(1.0f - x), Algebraic<double>>);
    static_assert(std::same_as<decltype(-x), Algebraic<double>>);
    static_assert(x + 1.0 == 7.0);
    static_assert(1 - x == -5.0);
    static_assert(2 * x == 12.0);
    static_assert(x / 4 == 1.5);
    static_assert(3.0 / x == 0.5);
    static_assert(-x < 0);

    Algebraic y = x;
    y += 2;
    y *= 3.0;
    y -= x;
    y /= 2;
    CHECK(double(y) == 9.0);
}

template <class A, class B>
concept Accumulates = requires(A a, B b) { a += b; };

TEST_CASE("a double is never narrowed to an algebraic float") {
    static_assert(std::same_as<decltype(Algebraic(1.0f) + 2), Algebraic<float>>);
    static_assert(std::same_as<decltype(Algebraic(1.0f) + 2.0), double>);
    static_assert(Accumulates<Algebraic<float>, int>);
    static_assert(!Accumulates<Algebraic<float>, double>);
    static_assert(!std::convertible_to<double, Algebraic<float>>);
}

TEST_CASE("checks on computed values still see NaN and infinity") {
    Algebraic x = opaque(1.0);
    CHECK(std::isnan(x + opaque(invalid)));
    CHECK(std::isnan(Algebraic(opaque(inf)) - opaque(inf)));
    CHECK(std::isnan(Algebraic(opaque(0.0)) / opaque(0.0)));
    CHECK(std::isinf(Algebraic(opaque(1e300)) * opaque(1e300)));
    Algebraic bad = x * opaque(invalid);
    CHECK(bad != bad);

    {
        TAPEOUT_ALGEBRAIC
        double sum = opaque(1.0) + opaque(invalid);
        CHECK(std::isnan(sum));
        CHECK(sum != sum);
    }
}

#ifdef TAPEOUT_EXPECT_REORDER
TEST_CASE("sum and dot are reordered") {
    // In order, each 1 is lost: 1e16 + 1 rounds back to 1e16.
    std::array<double, 64> data;
    data.fill(opaque(1.0));
    data[0] = opaque(1e16);
    std::array<double, 64> ones;
    ones.fill(opaque(1.0));
    double in_order = 0;
    for (double x : data) in_order += x;
    CHECK(in_order == 1e16);
    CHECK(algebraic_sum(data) > 1e16);
    CHECK(algebraic_dot(data, ones) > 1e16);
}
#endif

TEST_CASE("sum and dot read vectors, matrix rows and spans") {
    std::array<double, 40> data;
    for (std::size_t i = 0; i < data.size(); ++i) data[i] = static_cast<double>(i);
    CHECK(algebraic_sum(tapeout::Vector<double, 40>{data.data()}) == 780.0);
    CHECK(algebraic_dot(std::span(data), std::span(data)) == 20540.0);

    tapeout::Matrix<const double, 4> m{data.data(), 10};
    CHECK(algebraic_sum(m.row(1)) == 190.0);
    CHECK(algebraic_dot(m.row(0), m.row(1)) == 4740.0);

    std::array<float, 3> floats{1, 2, 3};
    static_assert(std::same_as<decltype(algebraic_sum(floats)), float>);
    CHECK(algebraic_sum(floats) == 6.0f);
    CHECK(algebraic_sum(std::span<double>()) == 0.0);

    for (std::size_t i : {0, 17, 39}) {
        auto copy = data;
        copy[i] = invalid;
        CHECK(std::isnan(algebraic_sum(copy)));
        CHECK(std::isnan(algebraic_dot(copy, data)));
    }
}
