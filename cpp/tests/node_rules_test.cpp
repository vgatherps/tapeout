#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include <tapeout/node_rules.hpp>

#include <array>
#include <cstdint>
#include <string_view>
#include <type_traits>

namespace rules_fixture {

union Bits {
    double real;
    std::uint64_t raw;
};

enum class Side { none, buy, sell };

}  // namespace rules_fixture

template <>
struct tapeout::ValueSpec<int> {
    static constexpr std::string_view name = "I32";
    static int invalid() noexcept { return -1; }
    static void invalidate(int& v) noexcept { v = invalid(); }
    static bool is_valid(const int& v) noexcept { return v >= 0; }
};

template <>
struct tapeout::AlwaysLoadable<int> : std::true_type {};

template <>
struct tapeout::ValueSpec<rules_fixture::Side> {
    static rules_fixture::Side invalid() noexcept { return rules_fixture::Side::none; }
    static void invalidate(rules_fixture::Side& v) noexcept { v = invalid(); }
    static bool is_valid(const rules_fixture::Side& v) noexcept { return v != invalid(); }
};

template <>
struct tapeout::ValueSpec<rules_fixture::Bits> {
    static rules_fixture::Bits invalid() noexcept { return {.raw = 0}; }
    static void invalidate(rules_fixture::Bits& v) noexcept { v = invalid(); }
    static bool is_valid(const rules_fixture::Bits& v) noexcept { return v.raw != 0; }
};

TAPEOUT_TYPE(int, "node_rules_test.cpp");

namespace rules_fixture {

using tapeout::EventIn;
using tapeout::In;
using tapeout::Out;
using tapeout::Param;

struct StatefulWithoutInit {
    double total;
    void compute(In<double, "input"> input, Out<double, "output"> output) {
        total += *input;
        output.set(total);
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, StatefulWithoutInit, compute)>;
};

struct EmptyWithInit {
    static EmptyWithInit init(Out<double, "output"> output) noexcept {
        output.set(0.0);
        return {};
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, EmptyWithInit, init)>;
};

struct QualifiedMethods {
    double gain;
    static QualifiedMethods init(Out<double, "output"> output) noexcept {
        output.set(0.0);
        return {.gain = 1.0};
    }
    void compute(In<double, "input"> input, Out<double, "output"> output) & { output.set(*input * gain); }
    void on_a(EventIn<tapeout::Unit, "a">, Out<double, "output"> output) const & noexcept { output.set(gain); }
    void on_b(EventIn<tapeout::Unit, "b">, Out<double, "output"> output) const noexcept { output.set(gain); }
    void on_c(EventIn<tapeout::Unit, "c">, Out<double, "output"> output) noexcept { output.set(gain); }
    using tapeout_methods = tapeout::methods<
        TAPEOUT_METHOD(init, QualifiedMethods, init), TAPEOUT_METHOD(compute, QualifiedMethods, compute),
        TAPEOUT_METHOD(event, QualifiedMethods, on_a), TAPEOUT_METHOD(event, QualifiedMethods, on_b),
        TAPEOUT_METHOD(event, QualifiedMethods, on_c)>;
};

struct InitialSide {
    struct Settings {
        std::int64_t quantity;
    };
    static InitialSide init(Param<Settings, "settings"> settings, Out<Side, "side"> side) {
        side.set(settings->quantity > 0 ? Side::buy : Side::sell);
        return {};
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, InitialSide, init)>;
};

struct IntAndUnion {
    static void compute(In<int, "count"> count, Out<Bits, "bits"> bits) {
        bits.set({.raw = static_cast<std::uint64_t>(*count)});
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, IntAndUnion, compute)>;
};

struct ConstPorts {
    static void compute(const In<double, "input"> input, const Out<double, "output"> output) {
        auto copy = output;
        copy.set(*input);
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, ConstPorts, compute)>;
};

struct Counter {
    int count;
    void compute() { ++count; }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, Counter, compute)>;
};

struct ManyPorts {
    static void compute(
        In<double, "in0">, In<double, "in1">, In<double, "in2">, In<double, "in3">, In<double, "in4">,
        In<double, "in5">, In<double, "in6">, In<double, "in7">, In<double, "in8">, In<double, "in9">,
        In<double, "in10">, In<double, "in11">, In<double, "in12">, In<double, "in13">, In<double, "in14">,
        In<double, "in15">, In<double, "in16">, In<double, "in17">, In<double, "in18">, In<double, "in19">,
        In<double, "in20">, In<double, "in21">, In<double, "in22">, In<double, "in23">, In<double, "in24">,
        In<double, "in25">, In<double, "in26">, In<double, "in27">, In<double, "in28">, In<double, "in29">,
        In<double, "in30">, In<double, "in31">, In<double, "in32">, In<double, "in33">, In<double, "in34">,
        In<double, "in35">, In<double, "in36">, In<double, "in37">, In<double, "in38">, In<double, "in39">,
        In<double, "in40">, In<double, "in41">, In<double, "in42">, In<double, "in43">, In<double, "in44">,
        In<double, "in45">, In<double, "in46">, In<double, "in47">, In<double, "in48">, In<double, "in49">,
        In<double, "in50">, In<double, "in51">, In<double, "in52">, In<double, "in53">, In<double, "in54">,
        In<double, "in55">, In<double, "in56">, In<double, "in57">, In<double, "in58">, In<double, "in59">,
        In<double, "in60">, In<double, "in61">, In<double, "in62">, In<double, "in63">, In<double, "in64">,
        In<double, "in65">, In<double, "in66">, In<double, "in67">, In<double, "in68">, In<double, "in69">,
        In<double, "in70">, In<double, "in71">, In<double, "in72">, In<double, "in73">, In<double, "in74">,
        In<double, "in75">, In<double, "in76">, In<double, "in77">, In<double, "in78">, In<double, "in79">,
        In<double, "in80">, In<double, "in81">, In<double, "in82">, In<double, "in83">, In<double, "in84">,
        In<double, "in85">, In<double, "in86">, In<double, "in87">, In<double, "in88">, In<double, "in89">,
        In<double, "in90">, In<double, "in91">, In<double, "in92">, In<double, "in93">, In<double, "in94">,
        In<double, "in95">, In<double, "in96">, In<double, "in97">, In<double, "in98">, In<double, "in99">,
        In<double, "in100">, In<double, "in101">, In<double, "in102">, In<double, "in103">, In<double, "in104">,
        In<double, "in105">, In<double, "in106">, In<double, "in107">, In<double, "in108">, In<double, "in109">,
        In<double, "in110">, In<double, "in111">, In<double, "in112">, In<double, "in113">, In<double, "in114">,
        In<double, "in115">, In<double, "in116">, In<double, "in117">, In<double, "in118">, In<double, "in119">,
        In<double, "in120">, In<double, "in121">, In<double, "in122">, In<double, "in123">, In<double, "in124">,
        In<double, "in125">, In<double, "in126">, In<double, "in127">, In<double, "in128">, In<double, "in129">,
        In<double, "in130">, In<double, "in131">, In<double, "in132">, In<double, "in133">, In<double, "in134">,
        In<double, "in135">, In<double, "in136">, In<double, "in137">, In<double, "in138">, In<double, "in139">,
        In<double, "in140">, In<double, "in141">, In<double, "in142">, In<double, "in143">, In<double, "in144">,
        In<double, "in145">, In<double, "in146">, In<double, "in147">, In<double, "in148">, In<double, "in149">,
        In<double, "in150">, In<double, "in151">, In<double, "in152">, In<double, "in153">, In<double, "in154">,
        In<double, "in155">, In<double, "in156">, In<double, "in157">, In<double, "in158">, In<double, "in159">,
        Out<double, "output">);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, ManyPorts, compute)>;
};

}  // namespace rules_fixture

TAPEOUT_TYPE(rules_fixture::StatefulWithoutInit, "node_rules_test.cpp");
TAPEOUT_TYPE(rules_fixture::EmptyWithInit, "node_rules_test.cpp");
TAPEOUT_TYPE(rules_fixture::QualifiedMethods, "node_rules_test.cpp");
TAPEOUT_TYPE(rules_fixture::InitialSide, "node_rules_test.cpp");
TAPEOUT_TYPE(rules_fixture::IntAndUnion, "node_rules_test.cpp");
TAPEOUT_TYPE(rules_fixture::ConstPorts, "node_rules_test.cpp");
TAPEOUT_TYPE(rules_fixture::Counter, "node_rules_test.cpp");
TAPEOUT_TYPE(rules_fixture::ManyPorts, "node_rules_test.cpp");
TAPEOUT_TYPE(rules_fixture::Side, "node_rules_test.cpp");
TAPEOUT_TYPE(rules_fixture::Bits, "node_rules_test.cpp");
TAPEOUT_TYPE(rules_fixture::InitialSide::Settings, "node_rules_test.cpp");

// --- Port / Tensor / Type constructibility & convertibility checks (no compile_fail needed) ---

namespace port_type_checks {

using tapeout::EventOut;
using tapeout::In;
using tapeout::ListIn;
using tapeout::Out;
using tapeout::Param;
using tapeout::Vector;

struct DoubleProxy {
    double* target;
    operator double&() const { return *target; }
};

struct PointWithMethod {
    double x;
    double length() const;
};

struct Unassignable {
    double value;
    Unassignable& operator=(const Unassignable&) = delete;
};

static_assert(std::is_constructible_v<In<double, "a">, const double&>);
static_assert(!std::is_constructible_v<In<double, "a">, const float&>);
static_assert(!std::is_constructible_v<In<double, "a">, double&&>);
static_assert(!std::is_constructible_v<In<double, "a">, volatile double&>);
static_assert(!std::is_constructible_v<In<double, "a">, const double&&>);

static_assert(std::is_constructible_v<Param<double, "gain">, const double&>);
static_assert(!std::is_constructible_v<Param<double, "gain">, const float&>);

static_assert(!std::is_convertible_v<const double&, In<double, "a">>);
static_assert(!std::is_convertible_v<double&, Out<double, "output">>);
static_assert(!std::is_convertible_v<In<double, "bb">, In<double, "b">>);
static_assert(!std::is_convertible_v<In<double, "value">, In<double, "threshold">>);

template <class B>
concept CanBracedEventOut = requires(double& payload, B& fired) { EventOut<double, "event">{payload, {fired}}; };

template <class T>
concept CanFunctionField = requires { tapeout::detail::field<"length", T>(&T::length); };

static_assert(std::is_constructible_v<EventOut<double, "event">, double&, bool&>);
static_assert(!std::is_constructible_v<EventOut<double, "event">, DoubleProxy, bool&>);
static_assert(!CanBracedEventOut<bool>);

static_assert(std::is_convertible_v<ListIn<double, "xs", 3>, ListIn<double, "xs">>);
static_assert(!std::is_convertible_v<ListIn<double, "xs", 3>, ListIn<double, "xs", 4>>);
static_assert(std::is_constructible_v<ListIn<double, "xs", 4>, const double*, const std::uint32_t (&)[4]>);
static_assert(!std::is_constructible_v<ListIn<double, "xs", 4>, const double*, const std::uint32_t (&)[3]>);

static_assert(std::is_trivially_default_constructible_v<Unassignable> &&
              !tapeout::detail::ephemeral_value_v<Unassignable>);
static_assert(!tapeout::detail::Tensor<tapeout::detail::SteppedRow<double, 2, 3>> &&
              !tapeout::ValueType<tapeout::detail::SteppedRow<double, 2, 3>>);
static_assert(!std::is_convertible_v<Vector<const double>, Vector<double>>);

static_assert(requires { tapeout::detail::field<"x", PointWithMethod>(&PointWithMethod::x); });
static_assert(!CanFunctionField<PointWithMethod>);

// detail::tensor_size_fits edge cases
constexpr std::size_t max_doubles = PTRDIFF_MAX / sizeof(double);
static_assert(tapeout::detail::tensor_size_fits<double>(0, 0));
static_assert(tapeout::detail::tensor_size_fits<double>(SIZE_MAX, 0));
static_assert(tapeout::detail::tensor_size_fits<double>(max_doubles, 1));
static_assert(!tapeout::detail::tensor_size_fits<double>(max_doubles + 1, 1));
static_assert(!tapeout::detail::tensor_size_fits<double>(1, max_doubles + 1));
static_assert(!tapeout::detail::tensor_size_fits<double>(SIZE_MAX / 2 + 1, 2));
static_assert(!tapeout::detail::tensor_size_fits<double>(std::size_t{1} << 32, std::size_t{1} << 32));

// detail::valid_shape_path edge cases
static_assert(tapeout::detail::valid_shape_path("nodes.size"));
static_assert(tapeout::detail::valid_shape_path("pkg.sub_mod.shape_fn"));
static_assert(!tapeout::detail::valid_shape_path(""));
static_assert(!tapeout::detail::valid_shape_path("size"));
static_assert(!tapeout::detail::valid_shape_path(".size"));
static_assert(!tapeout::detail::valid_shape_path("nodes."));
static_assert(!tapeout::detail::valid_shape_path("nodes..size"));
static_assert(!tapeout::detail::valid_shape_path("nodes.class.size"));
static_assert(!tapeout::detail::valid_shape_path("nodes.__debug__.size"));
static_assert(!tapeout::detail::valid_shape_path("nodes.1bad"));

}  // namespace port_type_checks

using namespace rules_fixture;

TEST_CASE("a stateful value-initializable node without init is accepted") {
    CHECK(tapeout::check_node<StatefulWithoutInit>());
}

TEST_CASE("an empty node with init is accepted") {
    CHECK(tapeout::check_node<EmptyWithInit>());
}

TEST_CASE("ref-qualified, const, noexcept and static noexcept methods are accepted") {
    CHECK(tapeout::check_node<QualifiedMethods>());
}

TEST_CASE("const ports passed by value are accepted") {
    CHECK(tapeout::check_node<ConstPorts>());
}

TEST_CASE("compute can take no ports") {
    CHECK(tapeout::check_node<Counter>());
}

TEST_CASE("a method with 161 ports stays within the constant-evaluation step limit") {
    CHECK(tapeout::check_node<ManyPorts>());
}

TEST_CASE("a nested parameter and an enum retain their public names") {
    CHECK(tapeout::check_node<InitialSide>());
    CHECK(tapeout::CppType<InitialSide>::name == "rules_fixture::InitialSide");
    CHECK(tapeout::CppType<InitialSide::Settings>::name == "rules_fixture::InitialSide::Settings");
    CHECK(tapeout::CppType<Side>::name == "rules_fixture::Side");
    CHECK(tapeout::Value<Side>::name == "Side");
}

TEST_CASE("a fundamental and a union can be value types") {
    CHECK(tapeout::check_node<IntAndUnion>());
    CHECK(tapeout::Value<Bits>::name == "Bits");
}
