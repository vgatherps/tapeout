#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace tapeout {

namespace detail {

// Clang prints "... [T = <arg>]". The argument itself may contain brackets.
constexpr std::string_view pretty_template_arg(std::string_view pretty, std::string_view param) {
    const std::size_t found = pretty.find(param);
    const std::size_t end = pretty.rfind(']');
    if (found == std::string_view::npos || end == std::string_view::npos || end < found + param.size()) {
        return {};
    }
    const std::size_t begin = found + param.size();
    return pretty.substr(begin, end - begin);
}

constexpr std::string_view unqualified(std::string_view name) {
    const std::size_t sep = name.rfind("::");
    return sep == std::string_view::npos ? name : name.substr(sep + 2);
}

}  // namespace detail

template <class T>
constexpr std::string_view type_name() {
    return detail::pretty_template_arg(__PRETTY_FUNCTION__, "T = ");
}

// Override only when generated code needs a spelling the compiler loses, e.g. an alias for unsigned int.
// The type must be accessible from generated code. A name alone cannot establish public access.
template <class T>
inline constexpr std::string_view cpp_name = type_name<T>();

// Clang prints the underlying type, not the portable alias.
template <>
inline constexpr std::string_view cpp_name<std::int64_t> = "std::int64_t";
template <>
inline constexpr std::string_view cpp_name<std::uint64_t> = "std::uint64_t";
template <>
inline constexpr std::string_view cpp_name<std::string> = "std::string";

namespace detail::reflect_check {
struct NameProbe {};
static_assert(type_name<NameProbe>() == "tapeout::detail::reflect_check::NameProbe" && type_name<double>() == "double",
              "tapeout: unsupported __PRETTY_FUNCTION__ format for type names; supported compilers: Clang");
}  // namespace detail::reflect_check

}  // namespace tapeout
