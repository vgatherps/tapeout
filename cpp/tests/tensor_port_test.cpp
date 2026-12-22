#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "nodes/sample.hpp"

#include <tapeout/detail/storage.hpp>
#include <tapeout/node_rules.hpp>

#include <array>
#include <cstddef>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

using overloads::Sample;
using tapeout::EventIn;
using tapeout::In;
using tapeout::Matrix;
using tapeout::Out;
using tapeout::Vector;

template <std::size_t N>
struct DotTensor {
    static void compute(In<Vector<double, N>, "a"> a, In<Vector<double, N>, "b"> b, Out<double, "out"> out) {
        double sum = 0;
        for (std::size_t i = 0; i < N; ++i) sum += a[i] * b[i];
        out.set(sum);
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, DotTensor, compute)>;
};
TAPEOUT_TEMPLATE(DotTensor, "tensor_port_test.cpp", tapeout::Nttp<std::size_t, "n">);

template <std::size_t N, std::size_t Window>
struct TensorWindowSum {
    std::array<std::array<float, N>, Window> history{};
    std::size_t next = 0;

    void on_x(EventIn<Vector<float, N>, "x"> x, Out<Vector<float, N>, "sum"> sum) {
        for (std::size_t i = 0; i < N; ++i) {
            history[next][i] = x[i];
            sum[i] = 0;
            for (const auto& sample : history) sum[i] += sample[i];
        }
        next = (next + 1) % Window;
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(event, TensorWindowSum, on_x)>;
};
TAPEOUT_TEMPLATE(TensorWindowSum, "tensor_port_test.cpp", tapeout::Nttp<std::size_t, "n">,
                 tapeout::Nttp<std::size_t, "window">);

struct UpdateFirst {
    static void on_first(EventIn<double, "first"> x, Out<Vector<double>, "y"> y) { y[0] = *x; }
    static void on_last(EventIn<double, "last"> x, Out<Vector<double>, "y"> y) { y[y.size() - 1] = *x; }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(event, UpdateFirst, on_first),
                                             TAPEOUT_METHOD(event, UpdateFirst, on_last)>;
};
TAPEOUT_TYPE(UpdateFirst, "tensor_port_test.cpp");

TEST_CASE("DotTensor multiplies two fixed vectors") {
    static_assert(tapeout::check_node<DotTensor<4>>());
    const double values[]{1, 2, 3, 4};
    double result = 0;
    DotTensor<4>::compute(In<Vector<double, 4>, "a">{values}, In<Vector<double, 4>, "b">{values},
                          Out<double, "out">{result});
    CHECK(result == 30);
}

TEST_CASE("TensorWindowSum keeps the last two events") {
    static_assert(tapeout::check_node<TensorWindowSum<1, 2>>());
    TensorWindowSum<1, 2> node;
    tapeout::detail::FixedBuffer<float, 1> output;
    for (const float x : {1.f, 2.f, 3.f}) {
        node.on_x(EventIn<Vector<float, 1>, "x">{&x}, Out<Vector<float, 1>, "sum">{output.values()});
    }
    CHECK(output.values()[0] == 5);
}

TEST_CASE("An empty vector needs no backing storage") {
    const std::vector<double> values;
    const In<Vector<double>, "x"> input{values.data(), values.size()};
    CHECK(input.span().empty());
    double* storage = nullptr;
    Out<Vector<double>, "y"> output{storage, 0};
    CHECK(output.span().empty());
}

TEST_CASE("matrix inputs with no columns have empty rows") {
    constexpr In<Matrix<double, 2>, "x"> x{static_cast<const double*>(nullptr), 0};
    static_assert(x.row(1).data() == nullptr);
    static_assert(x.row(1).size() == 0);
}

TEST_CASE("Tensor handlers leave unwritten elements alone") {
    static_assert(tapeout::check_node<UpdateFirst>());
    tapeout::detail::FixedBuffer<double, 3> buffer;
    auto& values = buffer.values();
    const In<Vector<double>, "result"> result{values, 3};
    CHECK_FALSE(result.is_valid(0));
    const double first = 5, last = 9;
    UpdateFirst::on_last(EventIn<double, "last">{last}, Out<Vector<double>, "y">{values, 3});
    UpdateFirst::on_first(EventIn<double, "first">{first}, Out<Vector<double>, "y">{values, 3});
    CHECK(result[0] == first);
    CHECK(result.valid_ref(1) == nullptr);
    CHECK(result[2] == last);
}

TEST_CASE("Matrix ports share column-major storage and inputs are read-only") {
    double values[]{0, 1, 2, 3, 4, 5};
    const Out<Matrix<double, 2>, "y"> y{values, 3};
    const EventIn<Matrix<double>, "x"> x{values, 2, 3};
    const In<Matrix<double, std::dynamic_extent, 3>, "z"> z{values, 2};
    static_assert(std::is_same_v<decltype(x(0, 0)), const double&>);
    static_assert(std::is_same_v<decltype(z.row(0)[0]), const double&>);
    static_assert(std::is_same_v<decltype(x.col(0)[0]), const double&>);
    static_assert(std::is_same_v<decltype(z.span()), std::span<const double>>);
    static_assert(std::is_same_v<decltype(x.data()), const double*>);
    CHECK(x.rows() == 2);
    CHECK(x.cols() == 3);
    CHECK(z.size() == 6);
    y.row(1)[1] = 10;
    y.col(2)[0] = 11;
    CHECK(x(1, 1) == 10);
    CHECK(z.span()[4] == 11);
    CHECK(x.valid_ref(0, 2) == values + 4);
    y.invalidate();
    for (std::size_t i = 0; i < x.size(); ++i) CHECK_FALSE(x.is_valid(i % 2, i / 2));
}

template <class P>
concept UncheckedRead = requires(P p) { p.data(); } || requires(P p) { p.span(); } || requires(P p) { p[0]; } ||
                        requires(P p) { p(0, 0); } || requires(P p) { p.row(0); } || requires(P p) { p.col(0); };

template <class P>
concept WholeValidity = requires(P p) { p.is_valid(); } || requires(P p) { p.valid_ref(); };

static_assert(!UncheckedRead<In<Vector<Sample>, "x">>);
static_assert(!UncheckedRead<EventIn<Vector<Sample, 2>, "x">>);
static_assert(!UncheckedRead<In<Matrix<Sample, 2, 2>, "x">>);
static_assert(!UncheckedRead<EventIn<Matrix<Sample>, "x">>);
static_assert(!WholeValidity<In<Vector<double>, "x">>);
static_assert(!WholeValidity<EventIn<Matrix<double>, "x">>);

TEST_CASE("Checked inputs borrow only valid elements, even for nonassignable values") {
    Sample values[]{{1}, {-1}, {2}, {-1}};
    const In<Vector<Sample>, "v"> v{values + 1, 3};
    const EventIn<Matrix<Sample, 2, 2>, "m"> m{values};
    CHECK(v.size() == 3);
    CHECK_FALSE(v.is_valid(0));
    CHECK(v.valid_ref(1) == values + 2);
    CHECK(m.valid_ref(0, 1) == values + 2);
    CHECK(m.valid_ref(1, 0) == nullptr);
    Out<Matrix<Sample, 2, 2>, "out"> out{values};
    out(1, 0).value = 7;
    CHECK(m.is_valid(1, 0));
    Out<Vector<Sample>, "tail">{values + 1, 3}.invalidate();
    CHECK(m.is_valid(0, 0));
    CHECK_FALSE(v.is_valid(0));
    CHECK_FALSE(v.is_valid(1));
}

using FixedInput = In<Vector<double, 4>, "x">;
using DynamicOutput = Out<Matrix<double>, "y">;
struct Derived : Sample { double extra; };
static_assert(!std::is_constructible_v<FixedInput, std::nullptr_t>);
static_assert(!std::is_constructible_v<In<Vector<Sample, 2>, "x">, Derived*>);
static_assert(!std::is_constructible_v<EventIn<Vector<Sample>, "x">, const Derived*, std::size_t>);
static_assert(!std::is_constructible_v<Out<Matrix<Sample>, "y">, Derived*, std::size_t, std::size_t>);
static_assert(!std::is_convertible_v<const double*, FixedInput>);
static_assert(!std::is_constructible_v<FixedInput, double*, std::size_t>);
static_assert(!std::is_constructible_v<DynamicOutput, double*, std::size_t>);
static_assert(!std::is_constructible_v<DynamicOutput, const double*, std::size_t, std::size_t>);
static_assert(std::is_same_v<decltype(std::declval<FixedInput>()[0]), const double&>);
static_assert(std::is_same_v<decltype(std::declval<FixedInput>().span()), std::span<const double, 4>>);
