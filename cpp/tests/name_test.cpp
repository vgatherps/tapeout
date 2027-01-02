#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include <tapeout/name.hpp>

#include <string_view>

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
    CHECK(is_qualified_name("::ns"));
    CHECK_FALSE(is_qualified_name("::::ns"));
    CHECK_FALSE(is_qualified_name("ns::struct"));
    CHECK_FALSE(is_qualified_name("ns:::X"));
    CHECK_FALSE(is_qualified_name("1st"));
}

TEST_CASE("Python hard keywords are detected and soft keywords or other spellings are not") {
    for (const std::string_view keyword : {"False", "None", "True", "and", "class", "def", "from", "in", "lambda", "yield"}) {
        CHECK_MESSAGE(tapeout::detail::is_python_keyword(keyword), keyword);
    }
    for (const std::string_view name :
         {"match", "case", "type", "_", "print", "self", "true", "none", "Class", "lambda_", "value", ""}) {
        CHECK_FALSE_MESSAGE(tapeout::detail::is_python_keyword(name), name);
    }
}
