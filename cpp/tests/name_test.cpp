#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include <tapeout/name.hpp>
#include <tapeout/value.hpp>

#include <array>
#include <cstdint>
#include <string>
#include <string_view>

TEST_CASE("builtin graph values have portable C++ spellings") {
    CHECK(tapeout::CppType<tapeout::Unit>::name == "tapeout::Unit");
    CHECK(tapeout::CppType<double>::name == "double");
    CHECK(tapeout::CppType<float>::name == "float");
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
    CHECK(is_qualified_name("::ns"));
    CHECK_FALSE(is_qualified_name("::::ns"));
    CHECK_FALSE(is_qualified_name("ns::struct"));
    CHECK_FALSE(is_qualified_name("ns:::X"));
    CHECK_FALSE(is_qualified_name("1st"));
}

TEST_CASE("every Python 3.12 hard keyword is detected") {
    const std::array<std::string_view, 35> keywords{
        "False", "None",   "True",    "and",      "as",   "assert", "async",  "await", "break",
        "class", "continue", "def",   "del",      "elif", "else",   "except", "finally", "for",
        "from",  "global", "if",      "import",   "in",   "is",     "lambda", "nonlocal", "not",
        "or",    "pass",   "raise",   "return",   "try",  "while",  "with",   "yield"};
    for (const std::string_view keyword : keywords) {
        CHECK_MESSAGE(tapeout::detail::is_python_keyword(keyword), keyword);
    }
}

TEST_CASE("soft keywords, builtins and other spellings are not hard keywords") {
    for (const std::string_view name : {"match", "case", "type", "_", "print", "self", "true", "none", "Class",
                                        "lambda_", "value", ""}) {
        CHECK_FALSE_MESSAGE(tapeout::detail::is_python_keyword(name), name);
    }
}
