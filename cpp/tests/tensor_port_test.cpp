#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "nodes/sample.hpp"
#include "nodes/tensors.hpp"

#include <tapeout/detail/storage.hpp>
#include <tapeout/node_rules.hpp>

#include <cstddef>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#ifdef EIGEN_WORLD_VERSION
#error "Core tensor headers must not include Eigen"
#endif

using overloads::Sample;
using tapeout::EventIn;
using tapeout::EventOut;
using tapeout::In;
using tapeout::Matrix;
using tapeout::Out;
using tapeout::Vector;

using tapeout_test::DotTensor;
using tapeout_test::RollingTensor;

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

TEST_CASE("RollingTensor keeps the last two events") {
    static_assert(tapeout::check_node<RollingTensor<1>>());
    auto node = RollingTensor<1>::init(tapeout::Param<std::size_t, "window">{std::size_t{2}});
    double output = 0;
    for (const double x : {1.0, 2.0, 3.0}) {
        node.on_x(EventIn<Vector<double, 1>, "x">{&x}, Out<Vector<double, 1>, "out">{&output});
    }
    CHECK(output == 5);
}

TEST_CASE("RollingTensor keeps a small sample when it replaces a large one") {
    auto node = RollingTensor<1>::init(tapeout::Param<std::size_t, "window">{std::size_t{1}});
    double output = 0;
    for (const double sample : {0x1p54, 1.0}) {
        node.on_x(EventIn<Vector<double, 1>, "x">{&sample}, Out<Vector<double, 1>, "out">{&output});
        CHECK(output == sample);
    }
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
    static_assert(std::is_trivially_destructible_v<decltype(buffer)>);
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

struct FlagProxy {
    bool value = false;
    operator bool&() { return value; }
};

static_assert(!std::is_constructible_v<EventOut<Vector<double, 2>, "v">, double*, FlagProxy>);
static_assert(!std::is_constructible_v<EventOut<Vector<double>, "v">, double*, std::size_t, FlagProxy&>);
static_assert(!std::is_constructible_v<EventOut<Matrix<double>, "m">, double*, std::size_t, std::size_t, FlagProxy>);

struct DerivedSample : Sample {};
static_assert(std::is_constructible_v<EventOut<Vector<Sample, 2>, "v">, Sample*, bool&>);
static_assert(!std::is_constructible_v<EventOut<Vector<Sample, 2>, "v">, DerivedSample*, bool&>);
static_assert(!std::is_constructible_v<EventOut<Vector<Sample>, "v">, DerivedSample*, std::size_t, bool&>);
static_assert(!std::is_constructible_v<EventOut<Matrix<Sample>, "m">, DerivedSample*, std::size_t, std::size_t, bool&>);
static_assert(!std::is_constructible_v<EventOut<Vector<double, 2>, "v">, std::nullptr_t, bool&>);
static_assert(std::is_convertible_v<EventOut<Vector<double, 5>, "y">, EventOut<Vector<double>, "y">>);
static_assert(!std::is_convertible_v<EventOut<Vector<double, 5>, "y">, EventOut<Vector<double, 4>, "y">>);
static_assert(!std::is_convertible_v<EventOut<Matrix<double, 2, 3>, "y">, EventOut<Matrix<double, 4>, "y">>);

TEST_CASE("A dynamic tensor event writes and triggers the original fixed argument") {
    bool fired = false;
    double values[6]{};
    EventOut<Matrix<double, 2>, "m"> out = EventOut<Matrix<double, 2, 3>, "m">{values, fired};
    CHECK(out.cols() == 3);
    out(1, 2) = 7;
    CHECK(values[5] == 7);
    CHECK_FALSE(fired);
    out.trigger();
    CHECK(fired);
}

TEST_CASE("Tensor events take dynamic sizes before the flag and only fire on trigger") {
    bool fired = false;
    double values[]{1, 2, 3, 4, 5, 6};
    EventOut<Vector<double>, "v"> v{values, 6, fired};
    EventOut<Matrix<double, 2>, "m"> m{values, 3, fired};
    EventOut<Matrix<double>, "out"> out{values, 2, 3, fired};
    CHECK(out.rows() == 2);
    CHECK(out.cols() == 3);
    out.row(1)[2] = 9;
    CHECK(m.col(2)[1] == 9);
    CHECK(v[5] == 9);
    v.invalidate();
    CHECK_FALSE(tapeout::Value<double>::is_valid(out(1, 2)));
    CHECK_FALSE(fired);
    out.trigger();
    CHECK(fired);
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

TEST_CASE("Fixed tensor arguments supply only the dimensions the port leaves dynamic") {
    double values[]{0, 1, 2, 3, 4, 5};
    using Fixed = Matrix<double, 2, 3>;
    Out<Matrix<double, 2>, "out"> out = Out<Fixed, "out">{values};
    EventIn<Matrix<double, std::dynamic_extent, 3>, "x"> x = EventIn<Fixed, "x">{values};
    CHECK(out.cols() == 3);
    CHECK(x.rows() == 2);
    out(1, 2) = 42;
    CHECK(x(1, 2) == 42);
    In<Vector<double>, "v"> v = In<Vector<double, 6>, "v">{values};
    CHECK(v.size() == 6);
    CHECK(v[5] == 42);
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

TEST_CASE("A tensor event can publish partially valid nonassignable samples") {
    Sample values[]{{1}, {2}};
    bool fired = false;
    EventOut<Vector<Sample, 2>, "samples"> out{values, fired};
    const EventIn<Vector<Sample, 2>, "x"> in{values};
    out.invalidate();
    out[1].value = 7;
    CHECK_FALSE(fired);
    out.trigger();
    CHECK(fired);
    CHECK(in.valid_ref(0) == nullptr);
    REQUIRE(in.valid_ref(1) != nullptr);
    CHECK(in.valid_ref(1)->value == 7);
}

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
static_assert(!std::is_convertible_v<In<Vector<double, 5>, "x">, FixedInput>);
static_assert(!std::is_convertible_v<Out<Matrix<double, 2, 3>, "y">, Out<Matrix<double, 3, 2>, "y">>);
static_assert(!std::is_convertible_v<EventIn<Matrix<double, 2, 3>, "x">, EventIn<Matrix<double, 4>, "x">>);
static_assert(!std::is_convertible_v<In<Matrix<double, 2, 3>, "x">, In<Matrix<double, std::dynamic_extent, 4>, "x">>);
static_assert(!std::is_convertible_v<In<Vector<double>, "x">, FixedInput>);
static_assert(!std::is_convertible_v<In<Matrix<double, 3>, "x">, In<Matrix<double>, "x">>);
static_assert(!std::is_convertible_v<FixedInput, In<Vector<double>, "y">>);
static_assert(!std::is_convertible_v<FixedInput, EventIn<Vector<double>, "x">>);
static_assert(!std::is_convertible_v<FixedInput, In<Vector<float>, "x">>);
static_assert(!std::is_convertible_v<FixedInput, In<Matrix<double>, "x">>);

TEST_CASE("only a matching fixed input competes with the dynamic overload") {
    struct Overloads {
        static bool dynamic(FixedInput) { return false; }
        static bool dynamic(In<Vector<double>, "x">) { return true; }
    };
    double values[5]{};
    CHECK_FALSE(Overloads::dynamic(FixedInput{values}));
    CHECK(Overloads::dynamic(In<Vector<double, 5>, "x">{values}));
}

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
