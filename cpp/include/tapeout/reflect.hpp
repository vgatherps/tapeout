#pragma once

#include <tapeout/type_name.hpp>

#include <boost/pfr/core.hpp>
#include <boost/pfr/core_name.hpp>

#include <cstddef>
#include <string_view>

namespace tapeout {

namespace detail {

constexpr std::string_view qualifier(std::string_view name) {
    const std::size_t sep = name.rfind("::");
    return sep == std::string_view::npos ? std::string_view{} : name.substr(0, sep);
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

// Identifiers joined by "::".
constexpr bool is_qualified_name(std::string_view name) {
    const std::size_t sep = name.rfind("::");
    if (sep == std::string_view::npos) {
        return is_identifier(name);
    }
    return is_qualified_name(name.substr(0, sep)) && is_identifier(name.substr(sep + 2));
}

template <auto M>
constexpr std::string_view qualified_member_name() {
    const std::string_view arg = pretty_template_arg(__PRETTY_FUNCTION__, "M = ");
    return arg.starts_with('&') ? arg.substr(1) : arg;
}

}  // namespace detail

template <auto M>
constexpr std::string_view member_name() {
    return detail::unqualified(detail::qualified_member_name<M>());
}

template <class S>
inline constexpr std::size_t field_count = boost::pfr::tuple_size_v<S>;

template <std::size_t I, class S>
using field_type = boost::pfr::tuple_element_t<I, S>;

template <class S>
constexpr auto field_names() {
    return boost::pfr::names_as_array<S>();
}

namespace detail::reflect_check {
struct Probe {
    int field;
    void method();
    static void static_method();
};
template <class T>
struct ProbeBox {};

#define TAPEOUT_UNSUPPORTED_COMPILER                                                                            \
    "tapeout: this compiler formats __PRETTY_FUNCTION__ in a way tapeout does not support; supported compilers: " \
    "Clang"
static_assert(type_name<ProbeBox<int[2]>>() == "tapeout::detail::reflect_check::ProbeBox<int[2]>",
              TAPEOUT_UNSUPPORTED_COMPILER);
static_assert(qualified_member_name<&Probe::method>() == "tapeout::detail::reflect_check::Probe::method",
              TAPEOUT_UNSUPPORTED_COMPILER);
static_assert(member_name<&Probe::field>() == "field", TAPEOUT_UNSUPPORTED_COMPILER);
static_assert(member_name<&Probe::method>() == "method", TAPEOUT_UNSUPPORTED_COMPILER);
static_assert(member_name<&Probe::static_method>() == "static_method", TAPEOUT_UNSUPPORTED_COMPILER);
static_assert(field_names<Probe>()[0] == "field", TAPEOUT_UNSUPPORTED_COMPILER);
#undef TAPEOUT_UNSUPPORTED_COMPILER
}  // namespace detail::reflect_check

}  // namespace tapeout
