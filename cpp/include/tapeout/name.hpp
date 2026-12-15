#pragma once

#include <array>
#include <cstddef>
#include <string_view>

namespace tapeout::detail {

template <std::size_t N>
struct FixedString {
    char data[N];

    constexpr FixedString(const char (&literal)[N]) {
        for (std::size_t i = 0; i < N; ++i) {
            data[i] = literal[i];
        }
    }

    constexpr std::string_view view() const { return {data, N - 1}; }
};

constexpr std::string_view unqualified(std::string_view name) {
    const std::size_t sep = name.rfind("::");
    return sep == std::string_view::npos ? name : name.substr(sep + 2);
}

constexpr bool valid_header(std::string_view path) {
    constexpr std::string_view allowed = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.+-";
    for (;;) {
        const auto slash = path.find('/');
        const auto part = path.substr(0, slash);
        if (part.empty() || part == "." || part == ".." || part.find_first_not_of(allowed) != std::string_view::npos) {
            return false;
        }
        if (slash == std::string_view::npos) {
            return true;
        }
        path.remove_prefix(slash + 1);
    }
}

constexpr bool is_identifier(std::string_view name) {
    if (name.empty()) {
        return false;
    }
    for (std::size_t i = 0; i < name.size(); ++i) {
        const char c = name[i];
        const bool letter = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
        const bool digit = c >= '0' && c <= '9';
        if (!letter && !(digit && i > 0)) {
            return false;
        }
    }
    return true;
}

constexpr bool is_qualified_name(std::string_view name) {
    constexpr std::string_view keywords[] = {
        "alignas", "alignof", "and", "and_eq", "asm", "auto", "bitand", "bitor", "bool", "break", "case", "catch",
        "char", "char8_t", "char16_t", "char32_t", "class", "compl", "concept", "const", "consteval", "constexpr",
        "constinit", "const_cast", "continue", "co_await", "co_return", "co_yield", "decltype", "default", "delete",
        "do", "double", "dynamic_cast", "else", "enum", "explicit", "export", "extern", "false", "float", "for",
        "friend", "goto", "if", "inline", "int", "long", "mutable", "namespace", "new", "noexcept", "not", "not_eq",
        "nullptr", "operator", "or", "or_eq", "private", "protected", "public", "register", "reinterpret_cast",
        "requires", "return", "short", "signed", "sizeof", "static", "static_assert", "static_cast", "struct",
        "switch", "template", "this", "thread_local", "throw", "true", "try", "typedef", "typeid", "typename",
        "union", "unsigned", "using", "virtual", "void", "volatile", "wchar_t", "while", "xor", "xor_eq"};
    if (name.starts_with("::")) {
        name.remove_prefix(2);
    }
    for (;;) {
        const auto sep = name.find("::");
        const auto part = name.substr(0, sep);
        if (!is_identifier(part)) {
            return false;
        }
        for (auto keyword : keywords) {
            if (part == keyword) {
                return false;
            }
        }
        if (sep == std::string_view::npos) {
            return true;
        }
        name.remove_prefix(sep + 2);
    }
}

constexpr bool is_scalar_spelling(std::string_view name) {
    constexpr std::string_view scalars[] = {
        "bool", "char", "signed char", "unsigned char", "wchar_t", "char8_t", "char16_t", "char32_t",
        "int", "signed", "signed int", "unsigned", "unsigned int",
        "short", "short int", "signed short", "signed short int", "unsigned short", "unsigned short int",
        "long", "long int", "signed long", "signed long int", "unsigned long", "unsigned long int",
        "long long", "long long int", "signed long long", "signed long long int",
        "unsigned long long", "unsigned long long int",
        "float", "double", "long double"};
    for (auto scalar : scalars) {
        if (name == scalar) {
            return true;
        }
    }
    return false;
}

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
