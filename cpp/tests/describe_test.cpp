#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "nodes/count.hpp"
#include "nodes/basic.hpp"
#include "nodes/structs.hpp"

#include <tapeout/constant.hpp>
#include <tapeout/describe.hpp>

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace describe_fixture {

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
    static void compute(tapeout::In<double, "input"> input, tapeout::Out<Samples, "samples"> samples) {
        samples.set({{*input, *input, *input, *input}});
    }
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
struct tapeout::AlwaysLoadable<std::array<int, 1>> : std::true_type {};

template <>
struct tapeout::ValueSpec<std::array<int, 2>> {
    static constexpr std::string_view name = "IntsTwo";
    static std::array<int, 2> invalid() noexcept { return {-1, -1}; }
    static void invalidate(std::array<int, 2>& v) noexcept { v = invalid(); }
    static bool is_valid(const std::array<int, 2>& v) noexcept { return v[0] >= 0; }
};

template <>
struct tapeout::AlwaysLoadable<std::array<int, 2>> : std::true_type {};

namespace describe_fixture {

using One = std::array<int, 1>;
using Two = std::array<int, 2>;

struct ArrayPair {
    static void compute(tapeout::In<std::array<int, 1>, "first"> first,
                        tapeout::In<std::array<int, 1>, "again"> again,
                        tapeout::Out<std::array<int, 2>, "both"> both) {
        both.set({(*first)[0], (*again)[0]});
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, ArrayPair, compute)>;
};

}  // namespace describe_fixture

template <>
struct tapeout::ValueSpec<unsigned int> {
    static unsigned int invalid() noexcept { return 0; }
    static void invalidate(unsigned int& v) noexcept { v = invalid(); }
    static bool is_valid(const unsigned int& v) noexcept { return v != 0; }
};

template <>
struct tapeout::AlwaysLoadable<unsigned int> : std::true_type {};

TAPEOUT_TYPE(std::uint32_t, "describe_test.cpp");

namespace describe_fixture {

struct UnsignedCount {
    static void compute(tapeout::In<unsigned int, "count"> n, tapeout::Out<double, "value"> value) { value.set(*n); }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, UnsignedCount, compute)>;
};

using tapeout::In;
using tapeout_test::BBO;

struct ManyBooks {
    static void compute(
        In<BBO, "book0">, In<BBO, "book1">, In<BBO, "book2">, In<BBO, "book3">, In<BBO, "book4">,
        In<BBO, "book5">, In<BBO, "book6">, In<BBO, "book7">, In<BBO, "book8">, In<BBO, "book9">,
        In<BBO, "book10">, In<BBO, "book11">, In<BBO, "book12">, In<BBO, "book13">, In<BBO, "book14">,
        In<BBO, "book15">, In<BBO, "book16">, In<BBO, "book17">, In<BBO, "book18">, In<BBO, "book19">,
        In<BBO, "book20">, In<BBO, "book21">, In<BBO, "book22">, In<BBO, "book23">, In<BBO, "book24">,
        In<BBO, "book25">, In<BBO, "book26">, In<BBO, "book27">, In<BBO, "book28">, In<BBO, "book29">,
        In<BBO, "book30">, In<BBO, "book31">, In<BBO, "book32">, In<BBO, "book33">, In<BBO, "book34">,
        In<BBO, "book35">, In<BBO, "book36">, In<BBO, "book37">, In<BBO, "book38">, In<BBO, "book39">,
        In<BBO, "book40">, In<BBO, "book41">, In<BBO, "book42">, In<BBO, "book43">, In<BBO, "book44">,
        In<BBO, "book45">, In<BBO, "book46">, In<BBO, "book47">, In<BBO, "book48">, In<BBO, "book49">,
        In<BBO, "book50">, In<BBO, "book51">, In<BBO, "book52">, In<BBO, "book53">, In<BBO, "book54">,
        In<BBO, "book55">, In<BBO, "book56">, In<BBO, "book57">, In<BBO, "book58">, In<BBO, "book59">,
        In<BBO, "book60">, In<BBO, "book61">, In<BBO, "book62">, In<BBO, "book63">, In<BBO, "book64">,
        In<BBO, "book65">, In<BBO, "book66">, In<BBO, "book67">, In<BBO, "book68">, In<BBO, "book69">,
        In<BBO, "book70">, In<BBO, "book71">, In<BBO, "book72">, In<BBO, "book73">, In<BBO, "book74">,
        In<BBO, "book75">, In<BBO, "book76">, In<BBO, "book77">, In<BBO, "book78">, In<BBO, "book79">,
        In<BBO, "book80">, In<BBO, "book81">, In<BBO, "book82">, In<BBO, "book83">, In<BBO, "book84">,
        In<BBO, "book85">, In<BBO, "book86">, In<BBO, "book87">, In<BBO, "book88">, In<BBO, "book89">,
        In<BBO, "book90">, In<BBO, "book91">, In<BBO, "book92">, In<BBO, "book93">, In<BBO, "book94">,
        In<BBO, "book95">, In<BBO, "book96">, In<BBO, "book97">, In<BBO, "book98">, In<BBO, "book99">,
        tapeout::Out<double, "mid"> result) {
        result.set(0.0);
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, ManyBooks, compute)>;
};

}  // namespace describe_fixture

TAPEOUT_TYPE(describe_fixture::Configured, "describe_test.cpp");
TAPEOUT_TYPE(describe_fixture::Samples, "describe_test.cpp");
TAPEOUT_TYPE(describe_fixture::SampleWindow, "describe_test.cpp");
TAPEOUT_TYPE(describe_fixture::One, "describe_test.cpp");
TAPEOUT_TYPE(describe_fixture::Two, "describe_test.cpp");
TAPEOUT_TYPE(describe_fixture::ArrayPair, "describe_test.cpp");
TAPEOUT_TYPE(describe_fixture::UnsignedCount, "describe_test.cpp");
TAPEOUT_TYPE(describe_fixture::ManyBooks, "describe_test.cpp");
TAPEOUT_TYPE(describe_fixture::Settings, "describe_test.cpp");
TAPEOUT_TYPE(describe_fixture::ReportRange, "describe_test.cpp");

using tapeout::MethodKind;
using tapeout::PortAccess;
using tapeout::PortKind;

namespace {

void check_port(const tapeout::PortDesc& port, const char* name, PortAccess access, PortKind kind, const char* type) {
    CHECK(port.name == name);
    CHECK(port.access == access);
    CHECK(port.kind == kind);
    CHECK(port.type == type);
}

}  // namespace

TEST_CASE("describe<Counter>") {
    const tapeout::NodeDesc d = tapeout::describe<tapeout_test::Counter>();
    CHECK(d.name == "Counter");
    CHECK(d.cpp_type == "tapeout_test::Counter");
    CHECK(d.has_state);

    REQUIRE(d.params.has_value());
    CHECK(d.params->cpp_type == "double");
    CHECK(d.params->cpp_header.empty());
    CHECK(d.params->type == "f64");
    CHECK(d.params->fields.empty());

    REQUIRE(d.methods.size() == 3);

    const tapeout::MethodDesc& init = d.methods[0];
    CHECK(init.kind == MethodKind::init);
    CHECK(init.name == "init");
    CHECK(init.is_static);
    CHECK(init.event_port.empty());
    REQUIRE(init.ports.size() == 2);
    check_port(init.ports[0], "initial", PortAccess::read, PortKind::param, "f64");
    check_port(init.ports[1], "value", PortAccess::write, PortKind::scalar, "F64");

    const tapeout::MethodDesc& inc = d.methods[1];
    CHECK(inc.kind == MethodKind::event);
    CHECK(inc.name == "on_increment");
    CHECK_FALSE(inc.is_static);
    CHECK(inc.event_port == "trigger");
    REQUIRE(inc.ports.size() == 2);
    check_port(inc.ports[0], "trigger", PortAccess::read, PortKind::event_payload, "Unit");
    check_port(inc.ports[1], "value", PortAccess::write, PortKind::scalar, "F64");

    const tapeout::MethodDesc& reset = d.methods[2];
    CHECK(reset.kind == MethodKind::event);
    CHECK(reset.name == "on_reset");
    CHECK_FALSE(reset.is_static);
    CHECK(reset.event_port == "new_value");
    REQUIRE(reset.ports.size() == 2);
    check_port(reset.ports[0], "new_value", PortAccess::read, PortKind::event_payload, "F64");
    check_port(reset.ports[1], "value", PortAccess::write, PortKind::scalar, "F64");

    REQUIRE(d.value_types.size() == 2);
    CHECK(d.value_types[0].name == "F64");
    CHECK(d.value_types[0].cpp_type == "double");
    CHECK(d.value_types[0].kind == "opaque");
    CHECK(d.value_types[1].name == "Unit");
    CHECK(d.value_types[1].cpp_type == "tapeout::Unit");
    CHECK(d.value_types[1].kind == "opaque");
}

TEST_CASE("describe<ThresholdAlert>") {
    const tapeout::NodeDesc d = tapeout::describe<tapeout_test::ThresholdAlert>();
    CHECK(d.name == "ThresholdAlert");
    CHECK(d.cpp_type == "tapeout_test::ThresholdAlert");
    CHECK_FALSE(d.has_state);
    CHECK_FALSE(d.params.has_value());

    REQUIRE(d.methods.size() == 1);
    const tapeout::MethodDesc& compute = d.methods[0];
    CHECK(compute.kind == MethodKind::compute);
    CHECK(compute.name == "compute");
    CHECK(compute.is_static);
    CHECK(compute.event_port.empty());
    REQUIRE(compute.ports.size() == 4);
    check_port(compute.ports[0], "threshold", PortAccess::read, PortKind::scalar, "F64");
    check_port(compute.ports[1], "value", PortAccess::read, PortKind::scalar, "F64");
    check_port(compute.ports[2], "output", PortAccess::write, PortKind::scalar, "F64");
    check_port(compute.ports[3], "alert", PortAccess::write, PortKind::event, "F64");

    REQUIRE(d.value_types.size() == 1);
    CHECK(d.value_types[0].name == "F64");
}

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

TEST_CASE("describe<Constant> struct param") {
    const tapeout::NodeDesc d = tapeout::describe<tapeout_test::Constant>();
    CHECK_FALSE(d.has_state);
    REQUIRE(d.params.has_value());
    CHECK(d.params->cpp_type == "tapeout_test::ConstantInit");
    CHECK(d.params->type == "struct");
    REQUIRE(d.params->fields.size() == 1);
    CHECK(d.params->fields[0].name == "value");
    CHECK(d.params->fields[0].type == "f64");
    REQUIRE(d.methods.size() == 1);
    check_port(d.methods[0].ports[0], "init_data", PortAccess::read, PortKind::param, "struct");
}

TEST_CASE("describe<Interleaved> keeps declared port order across reads and writes") {
    const tapeout::NodeDesc d = tapeout::describe<tapeout_test::Interleaved>();
    REQUIRE(d.methods.size() == 1);
    REQUIRE(d.methods[0].ports.size() == 3);
    check_port(d.methods[0].ports[0], "negated", PortAccess::write, PortKind::scalar, "F64");
    check_port(d.methods[0].ports[1], "input", PortAccess::read, PortKind::scalar, "F64");
    check_port(d.methods[0].ports[2], "doubled", PortAccess::write, PortKind::scalar, "F64");
}

TEST_CASE("describe<Pulse> has a Unit event output") {
    const tapeout::NodeDesc d = tapeout::describe<tapeout_test::Pulse>();
    REQUIRE(d.methods.size() == 1);
    REQUIRE(d.methods[0].ports.size() == 2);
    check_port(d.methods[0].ports[0], "input", PortAccess::read, PortKind::scalar, "F64");
    check_port(d.methods[0].ports[1], "pulse", PortAccess::write, PortKind::event, "Unit");
    REQUIRE(d.value_types.size() == 2);
    CHECK(d.value_types[1].name == "Unit");
    CHECK(d.value_types[1].kind == "opaque");
}

TEST_CASE("describe<MidPrice> lists BBO, Level and F64 once each, structs with their fields") {
    const tapeout::NodeDesc d = tapeout::describe<tapeout_test::MidPrice>();
    CHECK(d.name == "MidPrice");
    CHECK_FALSE(d.has_state);
    REQUIRE(d.methods.size() == 1);
    REQUIRE(d.methods[0].ports.size() == 2);
    check_port(d.methods[0].ports[0], "bbo", PortAccess::read, PortKind::scalar, "BBO");
    check_port(d.methods[0].ports[1], "mid", PortAccess::write, PortKind::scalar, "F64");

    const std::vector<tapeout::TypeDesc> expected{
        {"BBO", "tapeout_test::BBO", "nodes/structs.hpp", true, "struct", {{"bid", "Level"}, {"ask", "Level"}}},
        {"Level", "tapeout_test::Level", "nodes/structs.hpp", true, "struct", {{"price", "F64"}, {"size", "F64"}}},
        {"F64", "double", "tapeout/value.hpp", true, "opaque", {}},
    };
    CHECK(d.value_types == expected);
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

TEST_CASE("a struct with a field that is not a value type is opaque") {
    const tapeout::NodeDesc d = tapeout::describe<tapeout_test::LabelledReadingProducer>();
    const std::vector<tapeout::TypeDesc> expected{
        {"LabelledReading", "tapeout_test::LabelledReading", "nodes/structs.hpp", true, "opaque", {}},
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

TEST_CASE("a wide method uses port names from the types, not local parameter names") {
    const tapeout::NodeDesc d = tapeout::describe<describe_fixture::ManyBooks>();
    REQUIRE(d.methods.size() == 1);
    const auto& ports = d.methods[0].ports;
    REQUIRE(ports.size() == 101);
    check_port(ports[99], "book99", PortAccess::read, PortKind::scalar, "BBO");
    check_port(ports[100], "mid", PortAccess::write, PortKind::scalar, "F64");
    REQUIRE(d.value_types.size() == 3);
    CHECK(d.value_types[0].name == "BBO");
    CHECK(d.value_types[1].name == "Level");
    CHECK(d.value_types[2].name == "F64");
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
    check_port(d.methods[0].ports[0], "count", PortAccess::read, PortKind::scalar, "uint32_t");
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
    void compute(tapeout::In<double, "x"> x, tapeout::Out<double, "y"> y) const {
        double v = *x * Cfg.factor + static_cast<double>(Cfg.shift) + offset;
        if constexpr (Clamp) {
            if (v < 0.0) v = 0.0;
        }
        y.set(v);
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, ScaleAndShift, init),
                                             TAPEOUT_METHOD(compute, ScaleAndShift, compute)>;
};

template <std::uint64_t Window>
struct WindowSum {
    static_assert(Window > 0);
    std::array<double, Window> ring{};
    std::uint64_t pos = 0;
    std::uint64_t count = 0;
    double sum = 0.0;

    static WindowSum init() { return {}; }
    void compute(tapeout::In<double, "x"> x, tapeout::Out<double, "out"> out) {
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
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, WindowSum, init),
                                             TAPEOUT_METHOD(compute, WindowSum, compute)>;
};

struct ImmovableConstVal {
    double x = 0.0;
    constexpr ImmovableConstVal() = default;
    ImmovableConstVal(const ImmovableConstVal&) = delete;
    ImmovableConstVal& operator=(const ImmovableConstVal&) = delete;
    ImmovableConstVal(ImmovableConstVal&&) = delete;
    ImmovableConstVal& operator=(ImmovableConstVal&&) = delete;
};

}  // namespace describe_fixture

template <>
struct tapeout::ValueSpec<describe_fixture::ImmovableConstVal> {
    static constexpr describe_fixture::ImmovableConstVal invalid() noexcept { return {}; }
    static constexpr void invalidate(describe_fixture::ImmovableConstVal& v) noexcept { v.x = 0.0; }
    static constexpr bool is_valid(const describe_fixture::ImmovableConstVal& v) noexcept { return v.x == v.x; }
};

namespace describe_fixture {

template <double X>
struct ConstImmovable {
    static constexpr ConstImmovable init(tapeout::ConstOut<ImmovableConstVal, "out"> out);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, ConstImmovable, init)>;
};

template <double X>
constexpr ConstImmovable<X> ConstImmovable<X>::init(tapeout::ConstOut<ImmovableConstVal, "out"> out) {
    (*out).x = X;
    return {};
}

}  // namespace describe_fixture

TAPEOUT_TYPE(describe_fixture::ScaleConfig, "describe_test.cpp");
TAPEOUT_TYPE(describe_fixture::ImmovableConstVal, "describe_test.cpp");
TAPEOUT_TEMPLATE(describe_fixture::ScaleAndShift, "describe_test.cpp",
                 tapeout::Nttp<describe_fixture::ScaleConfig, "cfg">, tapeout::Nttp<bool, "clamp">);
TAPEOUT_TEMPLATE(describe_fixture::WindowSum, "describe_test.cpp", tapeout::Nttp<std::uint64_t, "window">);
TAPEOUT_TEMPLATE(describe_fixture::ConstImmovable, "describe_test.cpp", tapeout::Nttp<double, "x">);

namespace describe_fixture {

template <std::size_t N>
struct Vec {
    std::array<double, N> data{};
    bool valid = false;
};

}  // namespace describe_fixture

template <std::size_t N>
struct tapeout::ValueSpec<describe_fixture::Vec<N>> {
    static constexpr describe_fixture::Vec<N> invalid() noexcept { return {}; }
    static constexpr void invalidate(describe_fixture::Vec<N>& v) noexcept { v.valid = false; }
    static constexpr bool is_valid(const describe_fixture::Vec<N>& v) noexcept { return v.valid; }
};

template <std::size_t N>
struct tapeout::AlwaysLoadable<describe_fixture::Vec<N>> : std::true_type {};

TAPEOUT_TEMPLATE(describe_fixture::Vec, "describe_test.cpp",
                 tapeout::Nttp<std::size_t, "n", tapeout::min_inc<std::size_t>(1)>);

namespace describe_fixture {

template <std::size_t N>
struct FillVec {
    static void compute(tapeout::In<double, "v"> v, tapeout::Out<Vec<N>, "out"> out) {
        Vec<N> res{};
        res.data.fill(*v);
        res.valid = true;
        out.set(res);
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, FillVec, compute)>;
};

template <std::size_t N, std::size_t Window>
struct RollingVector {
    static_assert(N >= 1 && Window >= 1);
    std::array<double, N * Window> history{};
    std::size_t pos = 0;

    void compute(tapeout::In<Vec<N>, "x"> x, tapeout::Out<Vec<N>, "out"> out) {
        out.set(*x);
        pos = (pos + 1) % Window;
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, RollingVector, compute)>;
};

template <std::size_t N>
struct DotVec {
    static void compute(tapeout::In<Vec<N>, "a"> a, tapeout::In<Vec<N>, "b"> b,
                        tapeout::Out<double, "out"> out) {
        double acc = 0.0;
        for (std::size_t i = 0; i < N; ++i) acc += (*a).data[i] * (*b).data[i];
        out.set(acc);
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, DotVec, compute)>;
};

struct FixedVec4 {
    static void compute(tapeout::In<Vec<4>, "x"> x, tapeout::Out<Vec<4>, "out"> out) { out.set(*x); }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, FixedVec4, compute)>;
};

template <std::size_t N>
struct BadOffsetVec {
    static void compute(tapeout::In<Vec<N>, "x"> x, tapeout::Out<Vec<N + 1>, "out"> out) {
        (void)x;
        out.set(Vec<N + 1>{});
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, BadOffsetVec, compute)>;
};

template <std::size_t M, std::size_t N>
struct BadSumVec {
    static void compute(tapeout::In<Vec<M>, "a"> a, tapeout::In<Vec<N>, "b"> b,
                        tapeout::Out<Vec<M + N>, "out"> out) {
        (void)a;
        (void)b;
        out.set(Vec<M + N>{});
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, BadSumVec, compute)>;
};

template <std::size_t N>
struct BadStateFamily {
    std::array<double, N> buf{};
    void compute(tapeout::In<double, "x"> x, tapeout::Out<double, "out"> out) { out.set(*x + buf[0]); }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, BadStateFamily, compute)>;
};

template <>
struct BadStateFamily<3> {
    static void compute(tapeout::In<double, "x"> x, tapeout::Out<double, "out"> out) { out.set(*x); }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, BadStateFamily, compute)>;
};

template <std::size_t N>
struct BadMethodFamily {
    double acc = 0.0;
    void compute(tapeout::In<double, "x"> x, tapeout::Out<double, "out"> out) { out.set(*x + acc); }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, BadMethodFamily, compute)>;
};

template <>
struct BadMethodFamily<3> {
    double acc = 10.0;
    static BadMethodFamily init() { return {10.0}; }
    void compute(tapeout::In<double, "x"> x, tapeout::Out<double, "out"> out) { out.set(*x + acc); }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, BadMethodFamily, compute),
                                             TAPEOUT_METHOD(init, BadMethodFamily, init)>;
};

}  // namespace describe_fixture

TAPEOUT_TEMPLATE(describe_fixture::FillVec, "describe_test.cpp",
                 tapeout::Nttp<std::size_t, "n", tapeout::min_inc<std::size_t>(1)>);
TAPEOUT_TEMPLATE(describe_fixture::RollingVector, "describe_test.cpp",
                 tapeout::Nttp<std::size_t, "n", tapeout::min_inc<std::size_t>(1)>,
                 tapeout::Nttp<std::size_t, "window", tapeout::min_inc<std::size_t>(1)>);
TAPEOUT_TEMPLATE(describe_fixture::DotVec, "describe_test.cpp",
                 tapeout::Nttp<std::size_t, "n", tapeout::min_inc<std::size_t>(1)>);
TAPEOUT_TYPE(describe_fixture::FixedVec4, "describe_test.cpp");
TAPEOUT_TEMPLATE(describe_fixture::BadOffsetVec, "describe_test.cpp", tapeout::Nttp<std::size_t, "n">);
TAPEOUT_TEMPLATE(describe_fixture::BadSumVec, "describe_test.cpp",
                 tapeout::Nttp<std::size_t, "m">, tapeout::Nttp<std::size_t, "n">);
TAPEOUT_TEMPLATE(describe_fixture::BadStateFamily, "describe_test.cpp", tapeout::Nttp<std::size_t, "n">);
TAPEOUT_TEMPLATE(describe_fixture::BadMethodFamily, "describe_test.cpp", tapeout::Nttp<std::size_t, "n">);

TEST_CASE("ConstantF32 and ConstantF64 describe NTTP parameters and immutable ConstOut ports") {
    const auto d64 = tapeout::describe_family<tapeout::ConstantF64>();
    CHECK(d64.error.empty());
    CHECK(d64.name == "ConstantF64");
    CHECK(d64.cpp_type == "tapeout::ConstantF64");
    CHECK_FALSE(d64.has_state);
    CHECK_FALSE(d64.params.has_value());
    REQUIRE(d64.nttp_params.size() == 1);
    CHECK(d64.nttp_params[0].name == "value");
    CHECK(d64.nttp_params[0].source == "explicit");
    CHECK(d64.nttp_params[0].schema.type == "f64");
    CHECK(d64.nttp_params[0].schema.cpp_type == "double");
    REQUIRE(d64.methods.size() == 1);
    REQUIRE(d64.methods[0].ports.size() == 1);
    CHECK(d64.methods[0].ports[0].name == "output");
    CHECK(d64.methods[0].ports[0].immutable == true);

    constexpr double evaluated = [] {
        double out = tapeout::Value<double>::invalid();
        (void)tapeout::ConstantF64<3.5>::init(tapeout::ConstOut<double, "output">{out});
        return out;
    }();
    CHECK(evaluated == 3.5);

    const auto d32 = tapeout::describe_family<tapeout::ConstantF32>();
    CHECK(d32.error.empty());
    REQUIRE(d32.nttp_params.size() == 1);
    CHECK(d32.nttp_params[0].schema.type == "f32");
    CHECK(d32.methods[0].ports[0].immutable == true);

    const auto dimmov = tapeout::describe_family<describe_fixture::ConstImmovable>();
    CHECK(dimmov.error.empty());
    CHECK_FALSE(dimmov.has_state);
    REQUIRE(dimmov.nttp_params.size() == 1);
    CHECK(dimmov.methods[0].ports[0].immutable == true);
}

TEST_CASE("templated nodes support struct NTTPs, runtime Params, and NTTP-sized storage") {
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

    const auto w = tapeout::describe_family<describe_fixture::WindowSum>();
    CHECK(w.error.empty());
    CHECK(w.name == "WindowSum");
    CHECK(w.cpp_type == "describe_fixture::WindowSum");
    CHECK(w.has_state);
    REQUIRE(w.nttp_params.size() == 1);
    CHECK(w.nttp_params[0].name == "window");
    CHECK(w.nttp_params[0].source == "explicit");
    CHECK(w.nttp_params[0].schema.type == "u64");
}

TEST_CASE("family contract infers parameterized value type arguments and distinguishes fixed literals") {
    const auto rolling = tapeout::describe_family<describe_fixture::RollingVector>();
    REQUIRE(rolling.error.empty());
    CHECK(rolling.has_state);
    REQUIRE(rolling.nttp_params.size() == 2);
    CHECK(rolling.nttp_params[0].name == "n");
    CHECK(rolling.nttp_params[0].source == "inferred");
    REQUIRE(rolling.nttp_params[0].bounds.has_value());
    REQUIRE(rolling.nttp_params[0].bounds->min_inc.has_value());
    CHECK(rolling.nttp_params[0].bounds->min_inc->u64_val == 1);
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
    CHECK(rolling.value_types[0].nttp_params[0].name == "n");

    const auto fill = tapeout::describe_family<describe_fixture::FillVec>();
    REQUIRE(fill.error.empty());
    REQUIRE(fill.nttp_params.size() == 1);
    CHECK(fill.nttp_params[0].name == "n");
    CHECK(fill.nttp_params[0].source == "explicit");
    REQUIRE(fill.methods[0].ports[1].type_args.size() == 1);
    REQUIRE(std::holds_alternative<tapeout::PortTypeArgParam>(fill.methods[0].ports[1].type_args[0]));
    CHECK(std::get<tapeout::PortTypeArgParam>(fill.methods[0].ports[1].type_args[0]).name == "n");

    const auto dot = tapeout::describe_family<describe_fixture::DotVec>();
    REQUIRE(dot.error.empty());
    REQUIRE(dot.nttp_params.size() == 1);
    CHECK(dot.nttp_params[0].source == "inferred");
    CHECK(std::get<tapeout::PortTypeArgParam>(dot.methods[0].ports[0].type_args[0]).name == "n");
    CHECK(std::get<tapeout::PortTypeArgParam>(dot.methods[0].ports[1].type_args[0]).name == "n");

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

template <float S>
struct tapeout::AlwaysLoadable<describe_fixture::Scaled<S>> : std::true_type {};

TAPEOUT_TEMPLATE(describe_fixture::Scaled, "describe_test.cpp",
                 tapeout::Nttp<float, "s", tapeout::min_inc<float>(1e9f)>);

namespace describe_fixture {

template <float S>
struct UseScaledLargeBound {
    static void compute(tapeout::In<Scaled<S>, "x"> x, tapeout::Out<Scaled<S>, "out"> out) { out.set(*x); }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, UseScaledLargeBound, compute)>;
};

template <float S>
struct SingletonFloatBound {
    static void compute(tapeout::In<double, "x"> x, tapeout::Out<double, "out"> out) { out.set(*x + S); }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, SingletonFloatBound, compute)>;
};

template <float S>
struct MaxFloatBound {
    static void compute(tapeout::In<double, "x"> x, tapeout::Out<double, "out"> out) { out.set(*x + S); }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, MaxFloatBound, compute)>;
};

template <std::size_t N>
struct OutOfBoundsProbes {
    static void compute(tapeout::In<double, "x"> x, tapeout::Out<double, "out"> out) {
        out.set(*x + static_cast<double>(N));
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, OutOfBoundsProbes, compute)>;
};

template <std::size_t N>
struct DuplicateProbes {
    static void compute(tapeout::In<double, "x"> x, tapeout::Out<double, "out"> out) {
        out.set(*x + static_cast<double>(N));
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, DuplicateProbes, compute)>;
};

template <std::size_t N>
struct FFT {
    static_assert(std::has_single_bit(N), "FFT requires power-of-two N");
    std::array<double, N> scratch{};

    void compute(tapeout::In<Vec<N>, "x"> x, tapeout::Out<Vec<N>, "out"> out) {
        out.set(*x);
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, FFT, compute)>;
};

}  // namespace describe_fixture

TAPEOUT_TEMPLATE(describe_fixture::UseScaledLargeBound, "describe_test.cpp",
                 tapeout::Nttp<float, "s", tapeout::min_inc<float>(1e9f)>);
TAPEOUT_TEMPLATE(describe_fixture::SingletonFloatBound, "describe_test.cpp",
                 tapeout::Nttp<float, "scale", tapeout::range_inc<float>(1e9f, 1e9f)>);
TAPEOUT_TEMPLATE(describe_fixture::MaxFloatBound, "describe_test.cpp",
                 tapeout::Nttp<float, "hi_scale",
                               tapeout::min_inc<float>(std::numeric_limits<float>::max())>);
TAPEOUT_TEMPLATE(describe_fixture::OutOfBoundsProbes, "describe_test.cpp",
                 tapeout::Nttp<std::size_t, "width",
                               tapeout::min_inc<std::size_t>(10).with_probes(2, 4)>);
TAPEOUT_TEMPLATE(describe_fixture::DuplicateProbes, "describe_test.cpp",
                 tapeout::Nttp<std::size_t, "lanes", tapeout::probes<std::size_t>(8, 8)>);
TAPEOUT_TEMPLATE(describe_fixture::FFT, "describe_test.cpp",
                 tapeout::Nttp<std::size_t, "n",
                               tapeout::min_inc<std::size_t>(2).with_probes(8, 16)>);

TEST_CASE("large float bounds produce distinct probes and infer direct dependencies") {
    const auto d = tapeout::describe_family<describe_fixture::UseScaledLargeBound>();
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

TEST_CASE("unprobable bounds or invalid author probes fail registration naming the parameter") {
    const auto singleton = tapeout::describe_family<describe_fixture::SingletonFloatBound>();
    CHECK_FALSE(singleton.error.empty());
    CHECK(singleton.error.find("scale") != std::string::npos);

    const auto at_max = tapeout::describe_family<describe_fixture::MaxFloatBound>();
    CHECK_FALSE(at_max.error.empty());
    CHECK(at_max.error.find("hi_scale") != std::string::npos);

    const auto oob = tapeout::describe_family<describe_fixture::OutOfBoundsProbes>();
    CHECK_FALSE(oob.error.empty());
    CHECK(oob.error.find("width") != std::string::npos);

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
    REQUIRE(fft.nttp_params[0].bounds.has_value());
    REQUIRE(fft.nttp_params[0].bounds->min_inc.has_value());
    CHECK(fft.nttp_params[0].bounds->min_inc->u64_val == 2);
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

struct PartialEqCfg {
    std::uint64_t a;
    std::uint64_t b;
    constexpr bool operator==(const PartialEqCfg& o) const { return a == o.a; }
};

struct AlwaysFalseEqCfg {
    std::uint64_t a;
    std::uint64_t b;
    constexpr bool operator==(const AlwaysFalseEqCfg&) const { return false; }
};

}  // namespace describe_fixture

TAPEOUT_TYPE(describe_fixture::NonConstexprEqCfg, "describe_test.cpp");
TAPEOUT_TYPE(describe_fixture::PartialEqCfg, "describe_test.cpp");
TAPEOUT_TYPE(describe_fixture::AlwaysFalseEqCfg, "describe_test.cpp");

namespace describe_fixture {

template <NonConstexprEqCfg C>
struct UseNonConstexprEqCfg {
    static void compute(tapeout::In<double, "x"> x, tapeout::Out<double, "out"> out) {
        out.set(*x + static_cast<double>(C.a + C.b));
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, UseNonConstexprEqCfg, compute)>;
};

template <PartialEqCfg C>
struct UsePartialEqCfg {
    static void compute(tapeout::In<double, "x"> x, tapeout::Out<double, "out"> out) {
        out.set(*x + static_cast<double>(C.a + C.b));
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, UsePartialEqCfg, compute)>;
};

template <AlwaysFalseEqCfg C>
struct UseDuplicateAggregateProbes {
    static void compute(tapeout::In<double, "x"> x, tapeout::Out<double, "out"> out) {
        out.set(*x + static_cast<double>(C.a + C.b));
    }
    using tapeout_methods =
        tapeout::methods<TAPEOUT_METHOD(compute, UseDuplicateAggregateProbes, compute)>;
};

}  // namespace describe_fixture

TAPEOUT_TEMPLATE(
    describe_fixture::UseNonConstexprEqCfg, "describe_test.cpp",
    tapeout::Nttp<describe_fixture::NonConstexprEqCfg, "cfg",
                  tapeout::probes<describe_fixture::NonConstexprEqCfg>({1, 10}, {1, 20})>);
TAPEOUT_TEMPLATE(
    describe_fixture::UsePartialEqCfg, "describe_test.cpp",
    tapeout::Nttp<describe_fixture::PartialEqCfg, "cfg",
                  tapeout::probes<describe_fixture::PartialEqCfg>({1, 10}, {1, 20})>);
TAPEOUT_TEMPLATE(
    describe_fixture::UseDuplicateAggregateProbes, "describe_test.cpp",
    tapeout::Nttp<describe_fixture::AlwaysFalseEqCfg, "cfg",
                  tapeout::probes<describe_fixture::AlwaysFalseEqCfg>({1, 10}, {1, 10})>);

TEST_CASE("explicit aggregate probes use reflected field equality instead of user operator==") {
    const auto non_ce = tapeout::describe_family<describe_fixture::UseNonConstexprEqCfg>();
    REQUIRE(non_ce.error.empty());
    REQUIRE(non_ce.nttp_params.size() == 1);
    CHECK(non_ce.nttp_params[0].name == "cfg");

    const auto partial = tapeout::describe_family<describe_fixture::UsePartialEqCfg>();
    REQUIRE(partial.error.empty());
    REQUIRE(partial.nttp_params.size() == 1);
    CHECK(partial.nttp_params[0].name == "cfg");

    const auto dup = tapeout::describe_family<describe_fixture::UseDuplicateAggregateProbes>();
    CHECK_FALSE(dup.error.empty());
    CHECK(dup.error.find("identical reflection probes") != std::string::npos);
}

