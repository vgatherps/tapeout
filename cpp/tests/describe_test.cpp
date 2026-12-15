#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "nodes/count.hpp"
#include "nodes/basic.hpp"
#include "nodes/structs.hpp"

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
