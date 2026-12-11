#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include <tapeout/name.hpp>
#include <tapeout/value.hpp>

#include <array>
#include <cstdint>
#include <string>
#include <string_view>

namespace name_fixture {
struct Outer {
    struct Settings {};
};
}  // namespace name_fixture

template <>
inline constexpr std::string_view tapeout::cpp_name<unsigned int> = "std::uint32_t";

TEST_CASE("ordinary types use their qualified C++ spelling without a declaration") {
    CHECK(tapeout::cpp_name<name_fixture::Outer> == "name_fixture::Outer");
    CHECK(tapeout::cpp_name<name_fixture::Outer::Settings> == "name_fixture::Outer::Settings");
    CHECK(tapeout::cpp_name<tapeout::Unit> == "tapeout::Unit");
    CHECK(tapeout::cpp_name<bool> == "bool");
    CHECK(tapeout::cpp_name<double> == "double");
    CHECK(tapeout::cpp_name<float> == "float");
}

TEST_CASE("aliases keep their portable spellings instead of the underlying type") {
    CHECK(tapeout::cpp_name<std::int64_t> == "std::int64_t");
    CHECK(tapeout::cpp_name<std::uint64_t> == "std::uint64_t");
    CHECK(tapeout::cpp_name<std::string> == "std::string");
    CHECK(tapeout::cpp_name<unsigned int> == "std::uint32_t");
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
