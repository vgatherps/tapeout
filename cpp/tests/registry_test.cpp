#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "nodes/basic.hpp"
#include "nodes/overloads.hpp"

#include <tapeout/constant.hpp>
#include <tapeout/registry.hpp>

#include <nlohmann/json.hpp>

#include <cstddef>
#include <ostream>
#include <span>
#include <sstream>
#include <streambuf>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace registry_fixture {

template <std::size_t R, std::size_t C>
struct Echo {
    using Matrix = tapeout::Matrix<double, R, C>;
    static void compute(tapeout::In<Matrix, "x">, tapeout::Out<Matrix, "out">) {}
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, Echo, compute)>;
};

struct DynamicOutput {
    static void compute(tapeout::Out<tapeout::Matrix<double, 2>, "samples">) {}
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, DynamicOutput, compute)>;
};

struct DynamicEventOutput {
    static void compute(tapeout::EventOut<tapeout::Vector<double>, "samples">) {}
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, DynamicEventOutput, compute)>;
};

template <std::size_t N>
struct MissingShapes {
    static void compute(tapeout::Out<tapeout::Vector<double>, "first">,
                        tapeout::Out<tapeout::Vector<double>, "second">,
                        tapeout::Out<tapeout::Vector<double, 2 * N>, "pairs">) {}
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, MissingShapes, compute)>;
};

template <std::size_t N>
struct ComputedOutput {
    static void compute(tapeout::Out<tapeout::Vector<double, 2 * N>, "pairs">) {}
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, ComputedOutput, compute)>;
};

template <std::size_t N, std::size_t K>
struct Lists {
    static void compute(tapeout::ListIn<double, "prices">, tapeout::ListIn<double, "empty", 0>,
                        tapeout::ListIn<double, "values", N>, tapeout::ListIn<tapeout::Vector<double>, "vectors">,
                        tapeout::ListIn<tapeout::Matrix<double, 2>, "blocks", 4>,
                        tapeout::ListIn<tapeout::Vector<double, K>, "rows", N>) {}
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, Lists, compute)>;
};

template <std::size_t N>
struct ComputedLength {
    static void compute(tapeout::ListIn<double, "bins", N / 2 + 1>) {}
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, ComputedLength, compute)>;
};

template <std::size_t N>
struct ChangingList {
    using Input = std::conditional_t<N == 2, tapeout::ListIn<double, "xs">, tapeout::In<double, "xs">>;
    static void compute(Input) {}
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, ChangingList, compute)>;
};

template <std::size_t N>
struct ChangingRank {
    using Input = std::conditional_t<N == 2, tapeout::Vector<double, N>, tapeout::Matrix<double, N, 2>>;
    static void compute(tapeout::In<Input, "values">) {}
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, ChangingRank, compute)>;
};

struct Seed {
    static Seed init(tapeout::Param<tapeout_test::ConstantInit, "seed">) { return {}; }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, Seed, init)>;
};

}  // namespace registry_fixture

TAPEOUT_TEMPLATE(registry_fixture::Echo, "registry_test.cpp",
                 tapeout::Nttp<std::size_t, "rows", std::dynamic_extent, 4>,
                 tapeout::Nttp<std::size_t, "cols", 4, std::dynamic_extent>);
TAPEOUT_TYPE(registry_fixture::DynamicOutput, "registry_test.cpp");
TAPEOUT_TYPE(registry_fixture::DynamicEventOutput, "registry_test.cpp");
TAPEOUT_TEMPLATE(registry_fixture::MissingShapes, "registry_test.cpp", tapeout::Nttp<std::size_t, "n">);
TAPEOUT_TEMPLATE(registry_fixture::ComputedOutput, "registry_test.cpp", tapeout::Nttp<std::size_t, "n">);
TAPEOUT_TEMPLATE(registry_fixture::Lists, "registry_test.cpp", tapeout::Nttp<std::size_t, "n", 0, 4>,
                 tapeout::Nttp<std::size_t, "k">);
TAPEOUT_TEMPLATE(registry_fixture::ComputedLength, "registry_test.cpp", tapeout::Nttp<std::size_t, "n", 2, 6>);
TAPEOUT_TEMPLATE(registry_fixture::ChangingList, "registry_test.cpp", tapeout::Nttp<std::size_t, "n">);
TAPEOUT_TEMPLATE(registry_fixture::ChangingRank, "registry_test.cpp", tapeout::Nttp<std::size_t, "n">);
TAPEOUT_TYPE(registry_fixture::Seed, "registry_test.cpp");

namespace {

tapeout::NodeDesc node(std::string name, std::string cpp_type) {
    return {std::move(name), std::move(cpp_type), "nodes/test.hpp", false, {}, {}, {}, {}};
}

}  // namespace

TEST_CASE("a dynamic extent in either example can identify input and output size parameters") {
    const auto desc = tapeout::describe_family<registry_fixture::Echo>();
    const auto result = tapeout::registry_json({&desc, 1});
    REQUIRE(result.error.empty());
    const auto doc = nlohmann::json::parse(result.json);
    const auto& n = doc["nodes"][0];
    const auto& ports = n["methods"][0]["ports"];
    CHECK(ports[0]["dims"] == nlohmann::json::array({"rows", "cols"}));
    CHECK(ports[1]["dims"] == nlohmann::json::array({"rows", "cols"}));
    CHECK(n["nttp_params"][0]["source"] == "inferred");
    CHECK(n["nttp_params"][1]["source"] == "inferred");
}

TEST_CASE_TEMPLATE("a dynamic output dimension prevents the dump and names the port", Node,
                   registry_fixture::DynamicOutput, registry_fixture::DynamicEventOutput) {
    const auto desc = tapeout::describe<Node>();
    const auto result = tapeout::registry_json({&desc, 1});
    CHECK(result.json.empty());
    CHECK(result.error.find("samples") != std::string::npos);
    CHECK(result.error.find("dynamic dimension") != std::string::npos);
}

TEST_CASE("a family reports the first output missing a Shape") {
    const auto desc = tapeout::describe_family<registry_fixture::MissingShapes>();
    const auto result = tapeout::registry_json({&desc, 1});
    CHECK(result.error.find("'first'") != std::string::npos);
    CHECK(result.error.find("'second'") == std::string::npos);
}

TEST_CASE("a computed output dimension prevents the dump and names the port") {
    const auto desc = tapeout::describe_family<registry_fixture::ComputedOutput>();
    const auto result = tapeout::registry_json({&desc, 1});
    CHECK(result.json.empty());
    CHECK(result.error.find("port 'pairs' dimension 0 has an unrepresentable dependency") != std::string::npos);
    CHECK(result.error.find("Shape") != std::string::npos);
}

TEST_CASE("the registry reports open, literal and inferred lengths for scalar and tensor lists") {
    const auto desc = tapeout::describe_family<registry_fixture::Lists>();
    const auto result = tapeout::registry_json({&desc, 1});
    REQUIRE(result.error.empty());
    const auto doc = nlohmann::json::parse(result.json);
    const auto& n = doc.at("nodes").at(0);
    const auto& ports = n.at("methods").at(0).at("ports");
    for (int i : {0, 1, 2}) {
        CHECK(ports.at(i).at("kind") == "aggregate_scalar");
        CHECK_FALSE(ports.at(i).contains("dims"));
        CHECK(ports.at(i + 3).at("kind") == "aggregate_tensor");
    }
    CHECK(ports.at(0).at("length").is_null());
    CHECK(ports.at(1).at("length") == 0);
    CHECK(ports.at(2).at("length") == "n");
    CHECK(ports.at(3).at("length").is_null());
    CHECK(ports.at(3).at("dims") == nlohmann::json::array({nullptr}));
    CHECK(ports.at(4).at("length") == 4);
    CHECK(ports.at(4).at("ndim") == 2);
    CHECK(ports.at(4).at("dims") == nlohmann::json::array({2, nullptr}));
    CHECK(ports.at(5).at("length") == "n");
    CHECK(ports.at(5).at("dims") == nlohmann::json::array({"k"}));
    CHECK(n.at("nttp_params").at(0).at("source") == "inferred");
    CHECK(n.at("nttp_params").at(1).at("source") == "inferred");
}

TEST_CASE("a list length cannot require solving an expression for a template parameter") {
    const auto desc = tapeout::describe_family<registry_fixture::ComputedLength>();
    const auto result = tapeout::registry_json({&desc, 1});
    CHECK(result.json.empty());
    CHECK(result.error.find("port 'bins' length has an unrepresentable dependency") != std::string::npos);
}

TEST_CASE("a list cannot become a single input across specializations") {
    const auto desc = tapeout::describe_family<registry_fixture::ChangingList>();
    const auto result = tapeout::registry_json({&desc, 1});
    CHECK(result.error.find("port 'xs' interface varies") != std::string::npos);
}

TEST_CASE("a tensor input must keep its rank across specializations") {
    const auto desc = tapeout::describe_family<registry_fixture::ChangingRank>();
    const auto result = tapeout::registry_json({&desc, 1});
    CHECK(result.json.empty());
    CHECK(result.error.find("port 'values' interface varies") != std::string::npos);
}

TEST_CASE("struct parameters require their own include path, independent of the node") {
    auto desc = tapeout::describe<registry_fixture::Seed>();
    const auto result = tapeout::registry_json({&desc, 1});
    REQUIRE(result.error.empty());
    const auto doc = nlohmann::json::parse(result.json);
    CHECK(doc["nodes"][0]["cpp_header"] == "registry_test.cpp");
    CHECK(doc["nodes"][0]["params"]["cpp_header"] == "nodes/basic.hpp");

    REQUIRE(desc.params.has_value());
    for (const char* path : {"", "../invalid.hpp"}) {
        desc.params->cpp_header = path;
        const auto bad = tapeout::registry_json({&desc, 1});
        CHECK(bad.json.empty());
        CHECK(bad.error.find("Parameters of node 'Seed': cpp_header") != std::string::npos);
        CHECK(bad.error.find(nlohmann::json(path).dump()) != std::string::npos);
    }
}

TEST_CASE("registry rejects missing or unsafe include paths before writing JSON") {
    auto desc = node("Quoter", "ns::Quoter");
    for (const char* path : {"", "/x", "C:/x", "a\\x", "../x", "a/../x", "./x", "a//x", "a/", "x\"y", "x>y",
                             "x\n#include <y>"}) {
        CAPTURE(path);
        desc.cpp_header = path;
        const auto result = tapeout::registry_json({&desc, 1});
        CHECK(result.json.empty());
        CHECK(result.error.find("Quoter") != std::string::npos);
        CHECK(result.error.find("cpp_header") != std::string::npos);
        CHECK(result.error.find(nlohmann::json(path).dump()) != std::string::npos);
    }
}

TEST_CASE("conflicting value type definitions are reported independent of registration order") {
    auto first = node("First", "ns::First");
    auto second = node("Second", "ns::Second");

    SUBCASE("different cpp_type or kind") {
        first.value_types = {{"F64", "double", "tapeout/value.hpp", true, "opaque", {}},
                             {"Price", "ns::Price", "nodes/test.hpp", true, "struct", {{"value", "F64"}}}};
        second.value_types = {{"F64", "other::F64", "nodes/test.hpp", true, "opaque", {}},
                              {"Price", "ns::Price", "nodes/test.hpp", true, "opaque", {}}};
        const auto fwd = tapeout::registry_json(std::vector{first, second});
        const auto rev = tapeout::registry_json(std::vector{second, first});
        CHECK(fwd.json.empty());
        CHECK(fwd.error == rev.error);
        CHECK(fwd.error.find("share the name 'F64'") != std::string::npos);
        CHECK(fwd.error.find("double (opaque)") != std::string::npos);
        CHECK(fwd.error.find("other::F64 (opaque)") != std::string::npos);
        CHECK(fwd.error.find("share the name 'Price'") != std::string::npos);
        CHECK(fwd.error.find("ns::Price (struct: value F64)") != std::string::npos);
        CHECK(fwd.error.find("ns::Price (opaque)") != std::string::npos);
    }

    SUBCASE("different struct fields") {
        first.value_types = {{"Point", "ns::Point", "nodes/test.hpp", true, "struct", {{"x", "F64"}, {"y", "F64"}}}};
        second.value_types = {{"Point", "ns::Point", "nodes/test.hpp", true, "struct", {{"x", "F64"}, {"z", "F64"}}}};
        const auto result = tapeout::registry_json(std::vector{first, second});
        CHECK(result.json.empty());
        CHECK(result.error.find("share the name 'Point'") != std::string::npos);
        CHECK(result.error.find("ns::Point (struct: x F64, y F64)") != std::string::npos);
        CHECK(result.error.find("ns::Point (struct: x F64, z F64)") != std::string::npos);
    }

    SUBCASE("different header or assignability") {
        first.value_types = {{"Point", "ns::Point", "a.hpp", true, "opaque", {}}};
        second.value_types = first.value_types;
        SUBCASE("header") { second.value_types.front().cpp_header = "b.hpp"; }
        SUBCASE("assignability") { second.value_types.front().copy_assignable = false; }
        const auto result = tapeout::registry_json(std::vector{first, second});
        CHECK(result.json.empty());
        CHECK(result.error.find("Point") != std::string::npos);
        CHECK(result.error.find("a.hpp") != std::string::npos);
        CHECK(result.error.find(second.value_types[0].copy_assignable ? "b.hpp" : "not copy assignable") !=
              std::string::npos);
    }
}

TEST_CASE("identical value types from several nodes are merged and sorted by name") {
    tapeout::NodeDesc first = node("First", "ns::First");
    first.value_types = {{"Point", "ns::Point", "nodes/test.hpp", true, "struct", {{"x", "F64"}, {"y", "F64"}}},
                         {"F64", "double", "tapeout/value.hpp", true, "opaque", {}}};
    tapeout::NodeDesc second = node("Second", "ns::Second");
    second.value_types = {{"F64", "double", "tapeout/value.hpp", true, "opaque", {}},
                          {"Point", "ns::Point", "nodes/test.hpp", true, "struct", {{"x", "F64"}, {"y", "F64"}}}};
    const tapeout::RegistryResult result = tapeout::registry_json(std::vector{first, second});
    REQUIRE(result.error.empty());
    const nlohmann::json doc = nlohmann::json::parse(result.json);
    CHECK(doc["types"] == nlohmann::json::array({
                              {{"name", "F64"}, {"cpp_type", "double"}, {"kind", "opaque"},
                               {"cpp_header", "tapeout/value.hpp"}, {"copy_assignable", true}},
                              {{"name", "Point"},
                               {"cpp_type", "ns::Point"},
                               {"cpp_header", "nodes/test.hpp"},
                               {"copy_assignable", true},
                               {"kind", "struct"},
                               {"fields",
                                nlohmann::json::array({
                                    {{"name", "x"}, {"type", "F64"}},
                                    {{"name", "y"}, {"type", "F64"}},
                                })}},
                          }));
}

TEST_CASE("nodes sharing a name are an error listing every cpp_type, independent of registration order") {
    SUBCASE("single shared name") {
        const std::string expected =
            "Nodes share the name 'Add': a::Add, b::Add, c::Add. Node names must be unique within a registry.";
        const std::vector<tapeout::NodeDesc> forward{node("Add", "a::Add"), node("Mul", "a::Mul"),
                                                     node("Add", "b::Add"), node("Add", "c::Add")};
        const std::vector<tapeout::NodeDesc> backward{node("Add", "c::Add"), node("Add", "b::Add"),
                                                      node("Mul", "a::Mul"), node("Add", "a::Add")};
        for (const auto* nodes : {&forward, &backward}) {
            const tapeout::RegistryResult result = tapeout::registry_json(*nodes);
            CHECK(result.json.empty());
            CHECK(result.error == expected);
        }
    }

    SUBCASE("multiple shared names") {
        const std::vector<tapeout::NodeDesc> nodes{node("Mul", "b::Mul"), node("Add", "b::Add"),
                                                   node("Mul", "a::Mul"), node("Add", "a::Add")};
        const tapeout::RegistryResult result = tapeout::registry_json(nodes);
        CHECK(result.json.empty());
        CHECK(result.error ==
              "Nodes share the name 'Add': a::Add, b::Add. Node names must be unique within a registry. "
              "Nodes share the name 'Mul': a::Mul, b::Mul. Node names must be unique within a registry.");
    }
}

TEST_CASE("registration reports all bad headers and duplicate keys together") {
    auto a = node("Same", "a::Same");
    auto b = node("Same", "b::Same");
    a.cpp_header = "../bad.hpp";
    b.cpp_header = "/other.hpp";
    a.value_types = {{"Price", "a::Price", "", true, "opaque", {}}};
    b.value_types = {{"Price", "b::Price", "x>y", true, "opaque", {}}};
    const auto result = tapeout::registry_json(std::vector{a, b});
    CHECK(result.json.empty());
    for (const auto* detail : {"../bad.hpp", "/other.hpp", "cpp_header \"\"", "x>y", "share the name 'Same'",
                               "share the name 'Price'"}) {
        CHECK_MESSAGE(result.error.find(detail) != std::string::npos, detail);
    }
}

TEST_CASE("hand-authored arithmetic spellings survive registry export") {
    auto desc = node("Read", "ns::Read");
    desc.value_types = {{"F64", "double", "tapeout/value.hpp", true, "builtin", {}},
                        {"Index", "unsigned", "index.hpp", true, "opaque", {}}};
    const auto result = tapeout::registry_json({&desc, 1});
    REQUIRE(result.error.empty());
    const auto types = nlohmann::json::parse(result.json).at("types");
    CHECK(types.at(0).at("cpp_type") == "double");
    CHECK(types.at(1).at("cpp_type") == "unsigned");
}

TEST_CASE("hand-authored descriptors cannot inject source through a type name") {
    auto desc = node("Odd", "ns::X; fail()");
    desc.params = tapeout::ParamsDesc{"ns::Config<2>", "config.hpp", "struct", {}};
    desc.value_types = {{"Sample", "Box<int>", "box.hpp", true, "opaque", {}}};
    const auto result = tapeout::registry_json({&desc, 1});
    CHECK(result.json.empty());
    CHECK(result.error.find("Odd") != std::string::npos);
    CHECK(result.error.find("Sample") != std::string::npos);
    CHECK(result.error.find("ns::Config<2>") != std::string::npos);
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
    first.value_types = {{"Count", "int", "nodes/test.hpp", true, "opaque", {}}};
    tapeout::NodeDesc second = node("Second", "ns::Second");
    second.value_types = {{"I32", "int", "nodes/test.hpp", true, "opaque", {}}};
    for (const std::vector<tapeout::NodeDesc>& nodes :
         {std::vector<tapeout::NodeDesc>{first, second}, std::vector<tapeout::NodeDesc>{second, first}}) {
        const tapeout::RegistryResult result = tapeout::registry_json(nodes);
        CHECK(result.json.empty());
        CHECK(result.error ==
              "Value types share the C++ type 'int': Count, I32. A C++ type has one value type name within a "
              "registry.");
    }
}

TEST_CASE("registry order selects the exact static and member overloads from a public header") {
    using overloads::Adjust;
    const auto desc = tapeout::describe<Adjust>();
    const auto result = tapeout::registry_json({&desc, 1});
    REQUIRE(result.error.empty());
    const auto doc = nlohmann::json::parse(result.json);
    CHECK_FALSE(doc["nodes"][0]["params"].contains("cpp_header"));
    const auto& methods = doc["nodes"][0]["methods"];
    REQUIRE(methods.size() == 2);
    CHECK(methods[0]["name"] == "zero");
    CHECK(methods[0]["static"] == true);
    CHECK(methods[1]["name"] == "apply");
    CHECK(methods[1]["static"] == false);
    REQUIRE(doc["types"][1]["name"] == "Sample");
    CHECK(doc["types"][1]["copy_assignable"] == false);
    CHECK(doc["types"][1]["cpp_header"] == "nodes/sample.hpp");
    CHECK(doc["nodes"][0]["cpp_header"] == "nodes/overloads.hpp");

    double bias = 2.0;
    auto adjust = Adjust::tapeout_methods::pointer<0>(Adjust::Initial{bias});
    overloads::Sample sample{5.0};
    double result_value = 0.0;
    (adjust.*Adjust::tapeout_methods::pointer<1>)(Adjust::Input{sample}, Adjust::Output{result_value});
    CHECK(result_value == 7.0);
}

TEST_CASE("a constant family exports its output as immutable") {
    const auto desc = tapeout::describe_family<tapeout::ConstantF32>();
    const auto result = tapeout::registry_json({&desc, 1});
    REQUIRE(result.error.empty());
    const auto doc = nlohmann::json::parse(result.json);
    CHECK(doc["nodes"][0]["methods"][0]["ports"][0]["immutable"] == true);
}

TEST_CASE("nttp_params, type_args, and descriptor errors serialize to v2 JSON") {
    const tapeout::ParamsDesc cfg_schema{"ns::Cfg", "cfg.hpp", "struct",
                                         {{"std::uint64_t", {}, "u64", {}, "window"},
                                          {"double", {}, "f64", {}, "scale"}}};
    tapeout::NodeDesc desc = node("Family", "ns::Family");
    desc.nttp_params = {{"n", {"std::uint64_t", {}, "u64", {}}, "inferred"},
                        {"cfg", cfg_schema, "explicit"}};
    desc.value_types = {{"CfgBuf", "ns::CfgBuf", "cfg.hpp", true, "opaque", {}, {{"cfg", cfg_schema, "explicit"}}},
                        {"Vec", "ns::Vec", "vec.hpp", true, "opaque", {},
                         {{"n", {"std::uint64_t", {}, "u64", {}}, "explicit"}}}};
    tapeout::NttpScalarVal u64_4{"u64"};
    u64_4.u64_val = 4;
    tapeout::NttpScalarVal u64_3{"u64"};
    u64_3.u64_val = 3;
    tapeout::NttpScalarVal f64_25{"f64"};
    f64_25.f64_val = 2.5;
    desc.methods = {{tapeout::MethodKind::init, "init", true, "",
                     {{.name = "dyn", .access = tapeout::PortAccess::read, .kind = tapeout::PortKind::scalar,
                       .type = "Vec", .type_args = {tapeout::PortTypeArgParam{"n"}}},
                      {.name = "fixed", .access = tapeout::PortAccess::read, .kind = tapeout::PortKind::scalar,
                       .type = "Vec", .type_args = {tapeout::NttpValueDesc{"u64", u64_4, {}}}},
                      {.name = "out", .access = tapeout::PortAccess::write, .kind = tapeout::PortKind::scalar,
                       .type = "CfgBuf",
                       .type_args = {tapeout::NttpValueDesc{"struct", {}, {{"window", u64_3}, {"scale", f64_25}}}}}}}};

    const auto result = tapeout::registry_json({&desc, 1});
    REQUIRE(result.error.empty());
    const auto doc = nlohmann::json::parse(result.json);
    CHECK(doc["types"][0]["nttp_params"][0]["cpp_header"] == "cfg.hpp");
    CHECK_FALSE(doc["types"][0]["nttp_params"][0].contains("source"));
    CHECK(doc["types"][0]["nttp_params"][0]["fields"] ==
          nlohmann::json::array({{{"name", "window"}, {"type", "u64"}, {"cpp_type", "std::uint64_t"}},
                                 {{"name", "scale"}, {"type", "f64"}, {"cpp_type", "double"}}}));
    CHECK(doc["types"][1]["nttp_params"] ==
          nlohmann::json::array({{{"name", "n"}, {"cpp_type", "std::uint64_t"}, {"type", "u64"}}}));
    const auto& n = doc["nodes"][0];
    CHECK(n["nttp_params"][0] == nlohmann::json{{"name", "n"}, {"cpp_type", "std::uint64_t"}, {"type", "u64"},
                                                {"source", "inferred"}});
    CHECK(n["nttp_params"][1]["source"] == "explicit");
    const auto& ports = n["methods"][0]["ports"];
    CHECK(ports[0]["type_args"] == nlohmann::json::array({{{"kind", "parameter"}, {"value", "n"}}}));
    CHECK(ports[1]["type_args"] ==
          nlohmann::json::array({{{"kind", "literal"}, {"value", {{"kind", "u64"}, {"value", 4}}}}}));
    CHECK(ports[2]["type_args"] ==
          nlohmann::json::array({{{"kind", "literal"},
                                  {"value",
                                   {{"kind", "struct"},
                                    {"value",
                                     {{"window", {{"kind", "u64"}, {"value", 3}}},
                                      {"scale", {{"kind", "f64"}, {"value", 2.5}}}}}}}}}));

    desc.error = "unrepresentable family dependency";
    const auto bad = tapeout::registry_json({&desc, 1});
    CHECK(bad.json.empty());
    CHECK(bad.error == "unrepresentable family dependency");
}
