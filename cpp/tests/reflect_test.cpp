#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include <tapeout/reflect.hpp>

#include <string_view>
#include <type_traits>

namespace reflect_fixture {

namespace inner {

struct Sample {
    double alpha;
    float beta;
    bool gamma;

    void method() {}
    static void static_method() {}
    void operator[](int) {}
};

}  // namespace inner

template <class T>
struct Box {
    T value;
};

}  // namespace reflect_fixture

using reflect_fixture::Box;
using reflect_fixture::inner::Sample;

TEST_CASE("type_name") {
    CHECK(tapeout::type_name<Sample>() == "reflect_fixture::inner::Sample");
    CHECK(tapeout::type_name<double>() == "double");
    CHECK(tapeout::type_name<float>() == "float");
}

TEST_CASE("type_name keeps brackets inside template arguments") {
    CHECK(tapeout::type_name<Box<int[3]>>() == "reflect_fixture::Box<int[3]>");
}

TEST_CASE("unqualified and qualifier split at the last ::") {
    CHECK(tapeout::detail::unqualified(tapeout::type_name<Sample>()) == "Sample");
    CHECK(tapeout::detail::qualifier(tapeout::type_name<Sample>()) == "reflect_fixture::inner");
    CHECK(tapeout::detail::unqualified("Add") == "Add");
    CHECK(tapeout::detail::qualifier("Add").empty());
}

TEST_CASE("pretty_template_arg gives an empty view on an unexpected format") {
    using tapeout::detail::pretty_template_arg;
    CHECK(pretty_template_arg("auto f() [T = ns::X]", "T = ") == "ns::X");
    CHECK(pretty_template_arg("auto f() [U = ns::X]", "T = ").empty());
    CHECK(pretty_template_arg("auto f() T = ns::X", "T = ").empty());
    CHECK(pretty_template_arg("auto f() ] T = ns::X", "T = ").empty());
}

TEST_CASE("member_name") {
    CHECK(tapeout::member_name<&Sample::method>() == "method");
    CHECK(tapeout::member_name<&Sample::static_method>() == "static_method");
    CHECK(tapeout::member_name<&Sample::beta>() == "beta");
    CHECK(tapeout::member_name<&Sample::operator[]>() == "operator[]");
}

TEST_CASE("qualified names are identifiers joined by ::") {
    using tapeout::detail::is_qualified_name;
    CHECK(is_qualified_name("Add"));
    CHECK(is_qualified_name("ns::inner::Add"));
    CHECK(is_qualified_name("_x::y1"));
    CHECK_FALSE(is_qualified_name("ns::Box<int>"));
    CHECK_FALSE(is_qualified_name("(anonymous namespace)::N"));
    CHECK_FALSE(is_qualified_name("operator[]"));
    CHECK_FALSE(is_qualified_name("__elems_[0]"));
    CHECK_FALSE(is_qualified_name("my Counter"));
    CHECK_FALSE(is_qualified_name(""));
    CHECK_FALSE(is_qualified_name("ns::"));
    CHECK_FALSE(is_qualified_name("::ns"));
    CHECK_FALSE(is_qualified_name("ns:::X"));
    CHECK_FALSE(is_qualified_name("1st"));
}

TEST_CASE("field names, count and types") {
    CHECK(tapeout::field_count<Sample> == 3);
    constexpr auto names = tapeout::field_names<Sample>();
    REQUIRE(names.size() == 3);
    CHECK(names[0] == "alpha");
    CHECK(names[1] == "beta");
    CHECK(names[2] == "gamma");
    CHECK(std::is_same_v<tapeout::field_type<0, Sample>, double>);
    CHECK(std::is_same_v<tapeout::field_type<1, Sample>, float>);
    CHECK(std::is_same_v<tapeout::field_type<2, Sample>, bool>);
}
