#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include <tapeout/registry.hpp>

#include <array>
#include <fstream>
#include <ostream>
#include <sstream>
#include <streambuf>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace registry_fixture {

struct Bid {
    double price;
};

struct Ask {
    double price;
};

}  // namespace registry_fixture

#define TAPEOUT_TEST_LEVEL_SPEC(T)                                                                    \
    template <>                                                                                       \
    struct tapeout::ValueSpec<T> {                                                                    \
        static constexpr std::string_view name = "Level";                                             \
        static T invalid() noexcept { return {-1.0}; }                                                \
        static void invalidate(T& v) noexcept { v = invalid(); }                                      \
        static bool is_valid(const T& v) noexcept { return v.price >= 0.0; }                          \
    };                                                                                                \
    template <>                                                                                       \
    struct tapeout::Fields<T> : std::true_type {};
TAPEOUT_TEST_LEVEL_SPEC(registry_fixture::Bid)
TAPEOUT_TEST_LEVEL_SPEC(registry_fixture::Ask)
#undef TAPEOUT_TEST_LEVEL_SPEC

namespace registry_fixture {

struct BidQuoter {
    static void compute(tapeout::In<double, "price"> price, tapeout::Out<Bid, "level"> level) { level.set({*price}); }
    using tapeout_methods = tapeout::methods<tapeout::compute<&BidQuoter::compute>>;
};

struct AskQuoter {
    static void compute(tapeout::In<double, "price"> price, tapeout::Out<Ask, "level"> level) { level.set({*price}); }
    using tapeout_methods = tapeout::methods<tapeout::compute<&AskQuoter::compute>>;
};

}  // namespace registry_fixture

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

template <>
inline constexpr std::string_view tapeout::cpp_name<std::array<int, 1>> = "std::array";
template <>
inline constexpr std::string_view tapeout::cpp_name<std::array<int, 2>> = "std::array";

namespace registry_fixture {

struct ArrayPair {
    static void compute(tapeout::In<std::array<int, 1>, "first"> first,
                        tapeout::In<std::array<int, 1>, "again"> again,
                        tapeout::Out<std::array<int, 2>, "both"> both) {
        both.set({(*first)[0], (*again)[0]});
    }
    using tapeout_methods = tapeout::methods<tapeout::compute<&ArrayPair::compute>>;
};

}  // namespace registry_fixture

namespace {

std::string read_golden() {
    std::ifstream in(TAPEOUT_GOLDEN_REGISTRY, std::ios::binary);
    REQUIRE(in.good());
    std::ostringstream text;
    text << in.rdbuf();
    return text.str();
}

tapeout::NodeDesc node(std::string name, std::string cpp_type) {
    return {std::move(name), std::move(cpp_type), false, {}, {}, {}};
}

}  // namespace

TEST_CASE("registry text of the nodes registered in this program equals the golden file") {
    const tapeout::RegistryResult result = tapeout::registry_json(tapeout::registered_nodes());
    REQUIRE(result.error.empty());
    CHECK(result.json == read_golden());
}

TEST_CASE("dump_registry writes the golden text to out, nothing to err, and returns 0") {
    std::ostringstream out;
    std::ostringstream err;
    CHECK(tapeout::dump_registry(out, err) == 0);
    CHECK(out.str() == read_golden());
    CHECK(err.str().empty());
}

TEST_CASE("value types sharing a name with a different cpp_type or kind are an error listing them") {
    tapeout::NodeDesc first = node("First", "ns::First");
    first.value_types = {{"F64", "double", "opaque", {}}, {"Price", "ns::Price", "struct", {{"value", "F64"}}}};
    tapeout::NodeDesc second = node("Second", "ns::Second");
    second.value_types = {
        {"F64", "double", "opaque", {}}, {"F64", "other::F64", "opaque", {}}, {"Price", "ns::Price", "opaque", {}}};
    const std::vector<tapeout::NodeDesc> nodes{first, second};
    const tapeout::RegistryResult result = tapeout::registry_json(nodes);
    CHECK(result.json.empty());
    CHECK(result.error ==
          "Value types share the name 'F64': double (opaque), other::F64 (opaque). A value type name has one C++ "
          "type, kind and field list within a registry. Value types share the name 'Price': ns::Price (struct: value F64), "
          "ns::Price (opaque). A value type name has one C++ type, kind and field list within a registry.");
}

TEST_CASE("a struct value type of one name with different fields is an error") {
    tapeout::NodeDesc first = node("First", "ns::First");
    first.value_types = {{"Point", "ns::Point", "struct", {{"x", "F64"}, {"y", "F64"}}}};
    tapeout::NodeDesc second = node("Second", "ns::Second");
    second.value_types = {{"Point", "ns::Point", "struct", {{"x", "F64"}, {"z", "F64"}}}};
    const std::vector<tapeout::NodeDesc> nodes{first, second};
    const tapeout::RegistryResult result = tapeout::registry_json(nodes);
    CHECK(result.json.empty());
    CHECK(result.error ==
          "Value types share the name 'Point': ns::Point (struct: x F64, y F64), ns::Point (struct: x F64, z F64). "
          "A value type name has one C++ type, kind and field list within a registry.");
}

TEST_CASE("identical value types from several nodes are merged into one entry") {
    tapeout::NodeDesc first = node("First", "ns::First");
    first.value_types = {{"F64", "double", "opaque", {}}, {"Point", "ns::Point", "struct", {{"x", "F64"}, {"y", "F64"}}}};
    tapeout::NodeDesc second = node("Second", "ns::Second");
    second.value_types = {{"Point", "ns::Point", "struct", {{"x", "F64"}, {"y", "F64"}}}, {"F64", "double", "opaque", {}}};
    const std::vector<tapeout::NodeDesc> nodes{first, second};
    const tapeout::RegistryResult result = tapeout::registry_json(nodes);
    REQUIRE(result.error.empty());
    for (const std::string_view name : {"\"name\": \"F64\"", "\"name\": \"Point\""}) {
        const std::size_t at = result.json.find(name);
        REQUIRE(at != std::string::npos);
        CHECK(at == result.json.rfind(name));
    }
    CHECK(result.json.find(
              "    {\n"
              "      \"name\": \"Point\",\n"
              "      \"cpp_type\": \"ns::Point\",\n"
              "      \"kind\": \"struct\",\n"
              "      \"fields\": [\n"
              "        {\n"
              "          \"name\": \"x\",\n"
              "          \"type\": \"F64\"\n"
              "        },\n"
              "        {\n"
              "          \"name\": \"y\",\n"
              "          \"type\": \"F64\"\n"
              "        }\n"
              "      ]\n"
              "    }") != std::string::npos);
}

TEST_CASE("dump_registry reports a failed output stream") {
    std::ostringstream out;
    out.setstate(std::ios::badbit);
    std::ostringstream err;
    CHECK(tapeout::dump_registry(out, err) == 1);
    CHECK(err.str() == "Writing the registry text failed.\n");
}

TEST_CASE("nodes sharing a name are an error listing every cpp_type, independent of registration order") {
    const std::string expected =
        "Nodes share the name 'Add': a::Add, b::Add, c::Add. Node names must be unique within a registry.";
    const std::vector<tapeout::NodeDesc> forward{node("Add", "a::Add"), node("Mul", "a::Mul"), node("Add", "b::Add"),
                                                 node("Add", "c::Add")};
    const std::vector<tapeout::NodeDesc> backward{node("Add", "c::Add"), node("Add", "b::Add"), node("Mul", "a::Mul"),
                                                  node("Add", "a::Add")};
    for (const auto* nodes : {&forward, &backward}) {
        const tapeout::RegistryResult result = tapeout::registry_json(*nodes);
        CHECK(result.json.empty());
        CHECK(result.error == expected);
    }
}

TEST_CASE("every shared name gets its own sentence") {
    const std::vector<tapeout::NodeDesc> nodes{node("Mul", "b::Mul"), node("Add", "b::Add"), node("Mul", "a::Mul"),
                                               node("Add", "a::Add")};
    const tapeout::RegistryResult result = tapeout::registry_json(nodes);
    CHECK(result.json.empty());
    CHECK(result.error ==
          "Nodes share the name 'Add': a::Add, b::Add. Node names must be unique within a registry. "
          "Nodes share the name 'Mul': a::Mul, b::Mul. Node names must be unique within a registry.");
}

TEST_CASE("types are sorted by name whatever order they arrive in") {
    tapeout::NodeDesc desc = node("Mixed", "ns::Mixed");
    desc.value_types = {{"Unit", "tapeout::Unit", "opaque", {}}, {"F64", "double", "opaque", {}}};
    tapeout::NodeDesc other = node("Other", "ns::Other");
    other.value_types = {{"F64", "double", "opaque", {}}};
    const std::vector<tapeout::NodeDesc> nodes{desc, other};
    const tapeout::RegistryResult result = tapeout::registry_json(nodes);
    REQUIRE(result.error.empty());
    CHECK(result.json.find(
              "  \"types\": [\n"
              "    {\n"
              "      \"name\": \"F64\",\n"
              "      \"cpp_type\": \"double\",\n"
              "      \"kind\": \"opaque\"\n"
              "    },\n"
              "    {\n"
              "      \"name\": \"Unit\",\n"
              "      \"cpp_type\": \"tapeout::Unit\",\n"
              "      \"kind\": \"opaque\"\n"
              "    }\n"
              "  ],\n") != std::string::npos);
}

TEST_CASE("strings are escaped") {
    tapeout::NodeDesc desc = node("Odd", std::string("ns::\"q\"\\b\n\t\r\x01\x1f"));
    desc.methods.push_back({tapeout::MethodKind::compute, "compute", true, {}, {}});
    const std::vector<tapeout::NodeDesc> nodes{desc};
    const tapeout::RegistryResult result = tapeout::registry_json(nodes);
    REQUIRE(result.error.empty());
    CHECK(result.json.find(R"("cpp_type": "ns::\"q\"\\b\n\t\r\u0001\u001f")") != std::string::npos);
    CHECK(result.json ==
          "{\n"
          "  \"schema_version\": 2,\n"
          "  \"types\": [],\n"
          "  \"nodes\": [\n"
          "    {\n"
          "      \"name\": \"Odd\",\n"
          "      \"cpp_type\": \"ns::\\\"q\\\"\\\\b\\n\\t\\r\\u0001\\u001f\",\n"
          "      \"has_state\": false,\n"
          "      \"methods\": [\n"
          "        {\n"
          "          \"kind\": \"compute\",\n"
          "          \"name\": \"compute\",\n"
          "          \"static\": true,\n"
          "          \"ports\": []\n"
          "        }\n"
          "      ]\n"
          "    }\n"
          "  ]\n"
          "}\n");
}

TEST_CASE("two nodes using different C++ types of one value type name are an error in either order") {
    const tapeout::NodeDesc bid = tapeout::describe<registry_fixture::BidQuoter>();
    const tapeout::NodeDesc ask = tapeout::describe<registry_fixture::AskQuoter>();
    const std::string expected =
        "Value types share the name 'Level': registry_fixture::Ask (struct: price F64), registry_fixture::Bid (struct: "
        "price F64). A value type name has one C++ type, kind and field list within a registry.";
    for (const std::vector<tapeout::NodeDesc>& nodes :
         {std::vector<tapeout::NodeDesc>{bid, ask}, std::vector<tapeout::NodeDesc>{ask, bid}}) {
        const tapeout::RegistryResult result = tapeout::registry_json(nodes);
        CHECK(result.json.empty());
        CHECK(result.error == expected);
    }
}

TEST_CASE("registry_json on no nodes is valid text with empty types and nodes") {
    const tapeout::RegistryResult result = tapeout::registry_json({});
    REQUIRE(result.error.empty());
    CHECK(result.json == "{\n  \"schema_version\": 2,\n  \"types\": [],\n  \"nodes\": []\n}\n");
}

namespace {

// Accepts every write and fails when flushed.
class FailingSyncBuffer : public std::streambuf {
protected:
    int_type overflow(int_type c) override { return traits_type::not_eof(c); }
    std::streamsize xsputn(const char*, std::streamsize n) override { return n; }
    int sync() override { return -1; }
};

}  // namespace

TEST_CASE("dump_registry reports an output stream that fails when flushed") {
    FailingSyncBuffer buffer;
    std::ostream out(&buffer);
    std::ostringstream err;
    CHECK(tapeout::dump_registry(out, err) == 1);
    CHECK(err.str() == "Writing the registry text failed.\n");
}

TEST_CASE("one C++ type described under two value type names is an error") {
    tapeout::NodeDesc first = node("First", "ns::First");
    first.value_types = {{"Count", "int", "opaque", {}}};
    tapeout::NodeDesc second = node("Second", "ns::Second");
    second.value_types = {{"I32", "int", "opaque", {}}};
    for (const std::vector<tapeout::NodeDesc>& nodes :
         {std::vector<tapeout::NodeDesc>{first, second}, std::vector<tapeout::NodeDesc>{second, first}}) {
        const tapeout::RegistryResult result = tapeout::registry_json(nodes);
        CHECK(result.json.empty());
        CHECK(result.error ==
              "Value types share the C++ type 'int': Count, I32. A C++ type has one value type name within a "
              "registry.");
    }
}

TEST_CASE("a node whose two value types share a cpp_name is reported") {
    const std::vector<tapeout::NodeDesc> nodes{tapeout::describe<registry_fixture::ArrayPair>()};
    const tapeout::RegistryResult result = tapeout::registry_json(nodes);
    CHECK(result.json.empty());
    CHECK(result.error ==
          "Value types share the C++ type 'std::array': IntsOne, IntsTwo. A C++ type has one value type name within a "
          "registry.");
}
