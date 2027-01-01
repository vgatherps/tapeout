#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "nodes/count.hpp"
#include "nodes/tensors.hpp"

#include <tapeout/constant.hpp>
#include <tapeout/describe.hpp>

#include <array>
#include <bit>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace describe_fixture {

using tapeout_test::Vec;

struct CountNode {
    static CountNode init(tapeout::Param<std::int64_t, "initial">, tapeout::Out<Count, "total">) { return {}; }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, CountNode, init)>;
};

struct Settings {
    double gain;
    double bias;
    float decay;
    std::int64_t offset;
    std::uint64_t count;
    bool enabled;
    std::string label;
};

struct Configured {
    static Configured init(tapeout::Param<Settings, "settings">) { return {}; }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, Configured, init)>;
};

struct Samples {
    double values[4];
};

struct Range {
    double lower;
    float upper;
    bool valid;
};

}  // namespace describe_fixture

TAPEOUT_TYPE(describe_fixture::CountNode, "describe_test.cpp");

TEST_CASE("custom integer values own a header independently of scalar parameters") {
    auto desc = tapeout::describe<describe_fixture::CountNode>();
    REQUIRE(desc.params.has_value());
    CHECK(desc.params->cpp_type == "std::int64_t");
    CHECK(desc.params->type == "i64");
    REQUIRE(desc.value_types.size() == 1);
    CHECK(desc.value_types.front().cpp_type == "describe_fixture::Count");
    CHECK(desc.value_types.front().cpp_header == "nodes/count.hpp");
}

template <>
struct tapeout::ValueSpec<describe_fixture::Range> {
    static describe_fixture::Range invalid() noexcept { return {}; }
    static void invalidate(describe_fixture::Range& v) noexcept { v.valid = false; }
    static bool is_valid(const describe_fixture::Range& v) noexcept { return v.valid; }
};

TAPEOUT_TYPE(describe_fixture::Range, "describe_test.cpp",
             TAPEOUT_FIELD(describe_fixture::Range, upper), TAPEOUT_FIELD(describe_fixture::Range, lower));

template <>
struct tapeout::ValueSpec<describe_fixture::Samples> {
    static describe_fixture::Samples invalid() noexcept { return {{-1.0, -1.0, -1.0, -1.0}}; }
    static void invalidate(describe_fixture::Samples& v) noexcept { v = invalid(); }
    static bool is_valid(const describe_fixture::Samples& v) noexcept { return v.values[0] >= 0.0; }
};

namespace describe_fixture {

struct ReportRange {
    static void compute(tapeout::Out<Range, "range">) {}
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, ReportRange, compute)>;
};

struct SampleWindow {
    static void compute(tapeout::In<double, "input">, tapeout::Out<Samples, "samples">) {}
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, SampleWindow, compute)>;
};

}  // namespace describe_fixture

template <>
struct tapeout::ValueSpec<std::array<int, 1>> {
    static constexpr std::string_view name = "IntsOne";
    static std::array<int, 1> invalid() noexcept { return {-1}; }
    static void invalidate(std::array<int, 1>& v) noexcept { v = invalid(); }
    static bool is_valid(const std::array<int, 1>& v) noexcept { return v[0] >= 0; }
};

template <>
struct tapeout::ValueSpec<std::array<int, 2>> {
    static constexpr std::string_view name = "IntsTwo";
    static std::array<int, 2> invalid() noexcept { return {-1, -1}; }
    static void invalidate(std::array<int, 2>& v) noexcept { v = invalid(); }
    static bool is_valid(const std::array<int, 2>& v) noexcept { return v[0] >= 0; }
};

namespace describe_fixture {

using One = std::array<int, 1>;
using Two = std::array<int, 2>;

struct ArrayPair {
    static void compute(tapeout::In<std::array<int, 1>, "first">,
                        tapeout::In<std::array<int, 1>, "again">,
                        tapeout::Out<std::array<int, 2>, "both">) {}
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, ArrayPair, compute)>;
};

}  // namespace describe_fixture

template <>
struct tapeout::ValueSpec<unsigned int> {
    static unsigned int invalid() noexcept { return 0; }
    static void invalidate(unsigned int& v) noexcept { v = invalid(); }
    static bool is_valid(const unsigned int& v) noexcept { return v != 0; }
};

TAPEOUT_TYPE(std::uint32_t, "describe_test.cpp");

namespace describe_fixture {

struct UnsignedCount {
    static void compute(tapeout::In<unsigned int, "count">, tapeout::Out<double, "value">) {}
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, UnsignedCount, compute)>;
};

}  // namespace describe_fixture

TAPEOUT_TYPE(describe_fixture::Configured, "describe_test.cpp");
TAPEOUT_TYPE(describe_fixture::Samples, "describe_test.cpp");
TAPEOUT_TYPE(describe_fixture::SampleWindow, "describe_test.cpp");
TAPEOUT_TYPE(describe_fixture::One, "describe_test.cpp");
TAPEOUT_TYPE(describe_fixture::Two, "describe_test.cpp");
TAPEOUT_TYPE(describe_fixture::ArrayPair, "describe_test.cpp");
TAPEOUT_TYPE(describe_fixture::UnsignedCount, "describe_test.cpp");
TAPEOUT_TYPE(describe_fixture::Settings, "describe_test.cpp");
TAPEOUT_TYPE(describe_fixture::ReportRange, "describe_test.cpp");

using tapeout::PortAccess;
using tapeout::PortKind;

TEST_CASE("parameters retain declaration order even for adjacent fields of the same type") {
    const auto d = tapeout::describe<describe_fixture::Configured>();
    REQUIRE(d.params.has_value());
    CHECK(d.params->cpp_type == "describe_fixture::Settings");
    CHECK(d.params->type == "struct");
    const auto& fields = d.params->fields;
    REQUIRE(fields.size() == 7);
    CHECK(fields[0].name == "gain");
    CHECK(fields[0].type == "f64");
    CHECK(fields[1].name == "bias");
    CHECK(fields[1].type == "f64");
    CHECK(fields[2].type == "f32");
    CHECK(fields[3].type == "i64");
    CHECK(fields[4].type == "u64");
    CHECK(fields[5].type == "bool");
    CHECK(fields[6].type == "string");
    CHECK(d.value_types.empty());
}

TEST_CASE("only explicitly projected value fields are exposed, in projection order") {
    const auto d = tapeout::describe<describe_fixture::ReportRange>();
    const std::vector<tapeout::TypeDesc> expected{
        {"Range", "describe_fixture::Range", "describe_test.cpp", true, "struct", {{"upper", "F32"}, {"lower", "F64"}}},
        {"F32", "float", "tapeout/value.hpp", true, "opaque", {}},
        {"F64", "double", "tapeout/value.hpp", true, "opaque", {}},
    };
    CHECK(d.value_types == expected);
}

TEST_CASE("a value type with a C array can be opaque") {
    const tapeout::NodeDesc d = tapeout::describe<describe_fixture::SampleWindow>();
    const std::vector<tapeout::TypeDesc> expected{
        {"F64", "double", "tapeout/value.hpp", true, "opaque", {}},
        {"Samples", "describe_fixture::Samples", "describe_test.cpp", true, "opaque", {}},
    };
    CHECK(d.value_types == expected);
}

TEST_CASE("different specializations use their declared public aliases, once each") {
    const tapeout::NodeDesc d = tapeout::describe<describe_fixture::ArrayPair>();
    const std::vector<tapeout::TypeDesc> expected{
        {"IntsOne", "describe_fixture::One", "describe_test.cpp", true, "opaque", {}},
        {"IntsTwo", "describe_fixture::Two", "describe_test.cpp", true, "opaque", {}},
    };
    CHECK(d.value_types == expected);
}

TEST_CASE("the default registry name follows the C++ alias on both ports and type descriptions") {
    const tapeout::NodeDesc d = tapeout::describe<describe_fixture::UnsignedCount>();
    CHECK(d.name == "UnsignedCount");
    CHECK(d.cpp_type == "describe_fixture::UnsignedCount");
    REQUIRE(d.methods.size() == 1);
    REQUIRE(d.methods[0].ports.size() == 2);
    CHECK(d.methods[0].ports[0].name == "count");
    CHECK(d.methods[0].ports[0].access == PortAccess::read);
    CHECK(d.methods[0].ports[0].kind == PortKind::scalar);
    CHECK(d.methods[0].ports[0].type == "uint32_t");
    const std::vector<tapeout::TypeDesc> expected{
        {"uint32_t", "std::uint32_t", "describe_test.cpp", true, "opaque", {}},
        {"F64", "double", "tapeout/value.hpp", true, "opaque", {}},
    };
    CHECK(d.value_types == expected);
}

namespace describe_fixture {

struct ScaleConfig {
    double factor;
    std::int64_t shift;
};

template <ScaleConfig Cfg, bool Clamp>
struct ScaleAndShift {
    double offset;
    static ScaleAndShift init(tapeout::Param<double, "offset"> off) { return {*off}; }
    void compute(tapeout::In<double, "x">, tapeout::Out<double, "y">) const {}
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, ScaleAndShift, init),
                                             TAPEOUT_METHOD(compute, ScaleAndShift, compute)>;
};

template <std::size_t N>
struct FillVec {
    static void compute(tapeout::In<double, "v">, tapeout::Out<Vec<N>, "out">) {}
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, FillVec, compute)>;
};

template <std::size_t N, std::size_t Window>
struct RollingVector {
    static_assert(Window > 0);
    std::array<double, N * Window> history{};
    void on_x(tapeout::EventIn<Vec<N>, "x">, tapeout::Out<Vec<N>, "out">) {}
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(event, RollingVector, on_x)>;
};

struct FixedVec4 {
    static void compute(tapeout::In<Vec<4>, "x">, tapeout::Out<Vec<4>, "out">) {}
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, FixedVec4, compute)>;
};

template <std::size_t N>
struct BadOffsetVec {
    static void compute(tapeout::In<Vec<N>, "x">, tapeout::Out<Vec<N + 1>, "out">) {}
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, BadOffsetVec, compute)>;
};

template <std::size_t M, std::size_t N>
struct BadSumVec {
    static void compute(tapeout::In<Vec<M>, "a">, tapeout::In<Vec<N>, "b">, tapeout::Out<Vec<M + N>, "out">) {}
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, BadSumVec, compute)>;
};

template <std::size_t N>
struct BadStateFamily {
    std::array<double, N> buf{};
    void compute(tapeout::In<double, "x">, tapeout::Out<double, "out">) {}
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, BadStateFamily, compute)>;
};

template <>
struct BadStateFamily<3> {
    static void compute(tapeout::In<double, "x">, tapeout::Out<double, "out">) {}
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, BadStateFamily, compute)>;
};

template <std::size_t N>
struct BadMethodFamily {
    double acc = 0.0;
    void compute(tapeout::In<double, "x">, tapeout::Out<double, "out">) {}
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, BadMethodFamily, compute)>;
};

template <>
struct BadMethodFamily<3> {
    double acc = 10.0;
    static BadMethodFamily init() { return {10.0}; }
    void compute(tapeout::In<double, "x">, tapeout::Out<double, "out">) {}
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, BadMethodFamily, compute),
                                             TAPEOUT_METHOD(init, BadMethodFamily, init)>;
};

}  // namespace describe_fixture

TAPEOUT_TYPE(describe_fixture::ScaleConfig, "describe_test.cpp");
TAPEOUT_TEMPLATE(describe_fixture::ScaleAndShift, "describe_test.cpp",
                 tapeout::Nttp<describe_fixture::ScaleConfig, "cfg">, tapeout::Nttp<bool, "clamp">);
TAPEOUT_TEMPLATE(describe_fixture::FillVec, "describe_test.cpp", tapeout::Nttp<std::size_t, "n">);
TAPEOUT_TEMPLATE(describe_fixture::RollingVector, "describe_test.cpp",
                 tapeout::Nttp<std::size_t, "n">, tapeout::Nttp<std::size_t, "window">);
TAPEOUT_TYPE(describe_fixture::FixedVec4, "describe_test.cpp");
TAPEOUT_TEMPLATE(describe_fixture::BadOffsetVec, "describe_test.cpp", tapeout::Nttp<std::size_t, "n">);
TAPEOUT_TEMPLATE(describe_fixture::BadSumVec, "describe_test.cpp",
                 tapeout::Nttp<std::size_t, "m">, tapeout::Nttp<std::size_t, "n">);
TAPEOUT_TEMPLATE(describe_fixture::BadStateFamily, "describe_test.cpp", tapeout::Nttp<std::size_t, "n">);
TAPEOUT_TEMPLATE(describe_fixture::BadMethodFamily, "describe_test.cpp", tapeout::Nttp<std::size_t, "n">);

TEST_CASE("ConstantF32 describes an f32 NTTP parameter and an immutable ConstOut port") {
    const auto d32 = tapeout::describe_family<tapeout::ConstantF32>();
    CHECK(d32.error.empty());
    CHECK_FALSE(d32.has_state);
    REQUIRE(d32.nttp_params.size() == 1);
    CHECK(d32.nttp_params[0].schema.type == "f32");
    CHECK(d32.methods[0].ports[0].immutable == true);
}

TEST_CASE("templated nodes support struct NTTPs and runtime Params") {
    const auto d = tapeout::describe_family<describe_fixture::ScaleAndShift>();
    CHECK(d.error.empty());
    CHECK(d.name == "ScaleAndShift");
    CHECK(d.cpp_type == "describe_fixture::ScaleAndShift");
    CHECK(d.has_state);
    REQUIRE(d.params.has_value());
    CHECK(d.params->type == "f64");
    REQUIRE(d.nttp_params.size() == 2);
    CHECK(d.nttp_params[0].name == "cfg");
    CHECK(d.nttp_params[0].source == "explicit");
    CHECK(d.nttp_params[0].schema.type == "struct");
    CHECK(d.nttp_params[0].schema.cpp_type == "describe_fixture::ScaleConfig");
    REQUIRE(d.nttp_params[0].schema.fields.size() == 2);
    CHECK(d.nttp_params[0].schema.fields[0].name == "factor");
    CHECK(d.nttp_params[0].schema.fields[1].name == "shift");
    CHECK(d.nttp_params[1].name == "clamp");
    CHECK(d.nttp_params[1].source == "explicit");
    CHECK(d.nttp_params[1].schema.type == "bool");
}

TEST_CASE("family contract infers parameterized value type arguments and distinguishes fixed literals") {
    const auto rolling = tapeout::describe_family<describe_fixture::RollingVector>();
    REQUIRE(rolling.error.empty());
    CHECK(rolling.has_state);
    REQUIRE(rolling.nttp_params.size() == 2);
    CHECK(rolling.nttp_params[0].name == "n");
    CHECK(rolling.nttp_params[0].source == "inferred");
    CHECK(rolling.nttp_params[1].name == "window");
    CHECK(rolling.nttp_params[1].source == "explicit");
    REQUIRE(rolling.methods.size() == 1);
    REQUIRE(rolling.methods[0].ports.size() == 2);
    CHECK(rolling.methods[0].ports[0].type == "Vec");
    REQUIRE(rolling.methods[0].ports[0].type_args.size() == 1);
    REQUIRE(std::holds_alternative<tapeout::PortTypeArgParam>(rolling.methods[0].ports[0].type_args[0]));
    CHECK(std::get<tapeout::PortTypeArgParam>(rolling.methods[0].ports[0].type_args[0]).name == "n");
    CHECK(rolling.methods[0].ports[1].type == "Vec");
    REQUIRE(rolling.methods[0].ports[1].type_args.size() == 1);
    REQUIRE(std::holds_alternative<tapeout::PortTypeArgParam>(rolling.methods[0].ports[1].type_args[0]));
    CHECK(std::get<tapeout::PortTypeArgParam>(rolling.methods[0].ports[1].type_args[0]).name == "n");
    REQUIRE(rolling.value_types.size() == 1);
    CHECK(rolling.value_types[0].name == "Vec");
    REQUIRE(rolling.value_types[0].nttp_params.size() == 1);
    CHECK(rolling.value_types[0].nttp_params[0].name == "d");

    const auto fill = tapeout::describe_family<describe_fixture::FillVec>();
    REQUIRE(fill.error.empty());
    REQUIRE(fill.nttp_params.size() == 1);
    CHECK(fill.nttp_params[0].name == "n");
    CHECK(fill.nttp_params[0].source == "explicit");
    REQUIRE(fill.methods[0].ports[1].type_args.size() == 1);
    REQUIRE(std::holds_alternative<tapeout::PortTypeArgParam>(fill.methods[0].ports[1].type_args[0]));
    CHECK(std::get<tapeout::PortTypeArgParam>(fill.methods[0].ports[1].type_args[0]).name == "n");

    const auto fixed = tapeout::describe<describe_fixture::FixedVec4>();
    REQUIRE(fixed.error.empty());
    REQUIRE(fixed.methods[0].ports[0].type_args.size() == 1);
    REQUIRE(std::holds_alternative<tapeout::NttpValueDesc>(fixed.methods[0].ports[0].type_args[0]));
    CHECK(std::get<tapeout::NttpValueDesc>(fixed.methods[0].ports[0].type_args[0]).scalar.u64_val == 4);
}

TEST_CASE("family contract diagnoses unrepresentable dependencies and specialization drift") {
    const auto offset = tapeout::describe_family<describe_fixture::BadOffsetVec>();
    CHECK_FALSE(offset.error.empty());
    CHECK(offset.error.find("unrepresentable") != std::string::npos);

    const auto sum = tapeout::describe_family<describe_fixture::BadSumVec>();
    CHECK_FALSE(sum.error.empty());
    CHECK(sum.error.find("unrepresentable") != std::string::npos);

    const auto state = tapeout::describe_family<describe_fixture::BadStateFamily>();
    CHECK_FALSE(state.error.empty());
    CHECK(state.error.find("has_state") != std::string::npos);

    const auto method = tapeout::describe_family<describe_fixture::BadMethodFamily>();
    CHECK_FALSE(method.error.empty());
    CHECK(method.error.find("method count") != std::string::npos);
}

namespace describe_fixture {

template <float S>
struct Scaled {
    double v = 0.0;
};

}  // namespace describe_fixture

template <float S>
struct tapeout::ValueSpec<describe_fixture::Scaled<S>> {
    static constexpr describe_fixture::Scaled<S> invalid() noexcept { return {}; }
    static constexpr void invalidate(describe_fixture::Scaled<S>& x) noexcept { x.v = 0.0; }
    static constexpr bool is_valid(const describe_fixture::Scaled<S>&) noexcept { return true; }
};

TAPEOUT_TEMPLATE(describe_fixture::Scaled, "describe_test.cpp", tapeout::Nttp<float, "s">);

namespace describe_fixture {

template <float S>
struct UseScaled {
    static void compute(tapeout::In<Scaled<S>, "x">, tapeout::Out<Scaled<S>, "out">) {}
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, UseScaled, compute)>;
};

template <ScaleConfig Cfg>
struct NonfiniteProbe {
    static void compute(tapeout::In<double, "x">, tapeout::Out<double, "out">) {}
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, NonfiniteProbe, compute)>;
};

template <std::size_t N>
struct DuplicateProbes {
    static void compute(tapeout::In<double, "x">, tapeout::Out<double, "out">) {}
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, DuplicateProbes, compute)>;
};

template <std::size_t N>
struct FFT {
    static_assert(std::has_single_bit(N), "FFT requires power-of-two N");
    std::array<double, N> scratch{};
    void compute(tapeout::In<Vec<N>, "x">, tapeout::Out<Vec<N>, "out">) {}
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, FFT, compute)>;
};

}  // namespace describe_fixture

TAPEOUT_TEMPLATE(describe_fixture::UseScaled, "describe_test.cpp",
                 tapeout::Nttp<float, "s", -0.0f, 0.0f>);
TAPEOUT_TEMPLATE(describe_fixture::NonfiniteProbe, "describe_test.cpp",
                 tapeout::Nttp<describe_fixture::ScaleConfig, "cfg",
                               describe_fixture::ScaleConfig{1.0, 0},
                               describe_fixture::ScaleConfig{std::numeric_limits<double>::infinity(), 0}>);
TAPEOUT_TEMPLATE(describe_fixture::DuplicateProbes, "describe_test.cpp",
                 tapeout::Nttp<std::size_t, "lanes", 8, 8>);
TAPEOUT_TEMPLATE(describe_fixture::FFT, "describe_test.cpp", tapeout::Nttp<std::size_t, "n", 8, 16>);

TEST_CASE("opposite signs of zero give distinct float probes for direct dependencies") {
    const auto d = tapeout::describe_family<describe_fixture::UseScaled>();
    REQUIRE(d.error.empty());
    REQUIRE(d.nttp_params.size() == 1);
    CHECK(d.nttp_params[0].name == "s");
    CHECK(d.nttp_params[0].source == "inferred");
    REQUIRE(d.methods.size() == 1);
    REQUIRE(d.methods[0].ports.size() == 2);
    REQUIRE(d.methods[0].ports[0].type_args.size() == 1);
    REQUIRE(std::holds_alternative<tapeout::PortTypeArgParam>(d.methods[0].ports[0].type_args[0]));
    CHECK(std::get<tapeout::PortTypeArgParam>(d.methods[0].ports[0].type_args[0]).name == "s");
    REQUIRE(d.methods[0].ports[1].type_args.size() == 1);
    REQUIRE(std::holds_alternative<tapeout::PortTypeArgParam>(d.methods[0].ports[1].type_args[0]));
    CHECK(std::get<tapeout::PortTypeArgParam>(d.methods[0].ports[1].type_args[0]).name == "s");
}

TEST_CASE("invalid author probes fail registration naming the parameter") {
    const auto nonfinite = tapeout::describe_family<describe_fixture::NonfiniteProbe>();
    CHECK(nonfinite.error.find("cfg") != std::string::npos);
    CHECK(nonfinite.error.find("finite reflection probes") != std::string::npos);

    const auto dup = tapeout::describe_family<describe_fixture::DuplicateProbes>();
    CHECK_FALSE(dup.error.empty());
    CHECK(dup.error.find("lanes") != std::string::npos);
}

TEST_CASE("author-supplied reflection probes register constrained families like FFT<N>") {
    const auto fft = tapeout::describe_family<describe_fixture::FFT>();
    REQUIRE(fft.error.empty());
    REQUIRE(fft.nttp_params.size() == 1);
    CHECK(fft.nttp_params[0].name == "n");
    CHECK(fft.nttp_params[0].source == "inferred");
    REQUIRE(fft.methods[0].ports[0].type_args.size() == 1);
    CHECK(std::get<tapeout::PortTypeArgParam>(fft.methods[0].ports[0].type_args[0]).name == "n");
    REQUIRE(fft.methods[0].ports[1].type_args.size() == 1);
    CHECK(std::get<tapeout::PortTypeArgParam>(fft.methods[0].ports[1].type_args[0]).name == "n");
    // Probes are reflection-only; FFT<32> remains a valid specialization.
    static_assert(sizeof(describe_fixture::FFT<32>) >= 32 * sizeof(double));
}

namespace describe_fixture {

struct NonConstexprEqCfg {
    std::uint64_t a;
    std::uint64_t b;
    bool operator==(const NonConstexprEqCfg& o) const { return a == o.a && b == o.b; }
};

struct AlwaysFalseEqCfg {
    std::uint64_t a;
    std::uint64_t b;
    constexpr bool operator==(const AlwaysFalseEqCfg&) const { return false; }
};

}  // namespace describe_fixture

TAPEOUT_TYPE(describe_fixture::NonConstexprEqCfg, "describe_test.cpp");
TAPEOUT_TYPE(describe_fixture::AlwaysFalseEqCfg, "describe_test.cpp");

namespace describe_fixture {

template <NonConstexprEqCfg C>
struct UseNonConstexprEqCfg {
    static void compute(tapeout::In<double, "x">, tapeout::Out<double, "out">) {}
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, UseNonConstexprEqCfg, compute)>;
};

template <AlwaysFalseEqCfg C>
struct UseDuplicateAggregateProbes {
    static void compute(tapeout::In<double, "x">, tapeout::Out<double, "out">) {}
    using tapeout_methods =
        tapeout::methods<TAPEOUT_METHOD(compute, UseDuplicateAggregateProbes, compute)>;
};

}  // namespace describe_fixture

TAPEOUT_TEMPLATE(
    describe_fixture::UseNonConstexprEqCfg, "describe_test.cpp",
    tapeout::Nttp<describe_fixture::NonConstexprEqCfg, "cfg",
                  describe_fixture::NonConstexprEqCfg{1, 10}, describe_fixture::NonConstexprEqCfg{1, 20}>);
TAPEOUT_TEMPLATE(
    describe_fixture::UseDuplicateAggregateProbes, "describe_test.cpp",
    tapeout::Nttp<describe_fixture::AlwaysFalseEqCfg, "cfg",
                  describe_fixture::AlwaysFalseEqCfg{1, 10}, describe_fixture::AlwaysFalseEqCfg{1, 10}>);

TEST_CASE("explicit aggregate probes use reflected field equality instead of user operator==") {
    const auto non_ce = tapeout::describe_family<describe_fixture::UseNonConstexprEqCfg>();
    REQUIRE(non_ce.error.empty());
    REQUIRE(non_ce.nttp_params.size() == 1);
    CHECK(non_ce.nttp_params[0].name == "cfg");

    const auto dup = tapeout::describe_family<describe_fixture::UseDuplicateAggregateProbes>();
    CHECK_FALSE(dup.error.empty());
    CHECK(dup.error.find("identical reflection probes") != std::string::npos);
}
