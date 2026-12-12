#pragma once

#include <tapeout/type_name.hpp>

#include <array>
#include <string_view>

namespace tapeout::detail {

// Python 3.12 hard keywords.
inline constexpr std::array<std::string_view, 35> python_keywords{
    "False", "None",     "True", "and",    "as",     "assert", "async",  "await",   "break",
    "class", "continue", "def",  "del",    "elif",   "else",   "except", "finally", "for",
    "from",  "global",   "if",   "import", "in",     "is",     "lambda", "nonlocal", "not",
    "or",    "pass",     "raise", "return", "try",   "while",  "with",   "yield"};

constexpr bool is_python_keyword(std::string_view name) {
    for (const std::string_view keyword : python_keywords) {
        if (keyword == name) {
            return true;
        }
    }
    return false;
}

}  // namespace tapeout::detail
