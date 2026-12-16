#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <type_traits>

namespace tapeout::detail {

// These are the parameter types the Python generator can validate, independent of graph values.
struct ParamScalar {
    std::string_view name;
    std::string_view cpp_type;
};

template <class T>
consteval ParamScalar param_scalar() {
    if constexpr (std::is_same_v<T, double>) return {"f64", "double"};
    if constexpr (std::is_same_v<T, float>) return {"f32", "float"};
    if constexpr (std::is_same_v<T, std::int64_t>) return {"i64", "std::int64_t"};
    if constexpr (std::is_same_v<T, std::uint64_t>) return {"u64", "std::uint64_t"};
    if constexpr (std::is_same_v<T, std::size_t>) {
        static_assert(sizeof(std::size_t) == sizeof(std::uint64_t),
                      "tapeout: std::size_t param requires 64-bit std::size_t");
        return {"u64", "std::size_t"};
    }
    if constexpr (std::is_same_v<T, bool>) return {"bool", "bool"};
    if constexpr (std::is_same_v<T, std::string>) return {"string", "std::string"};
    return {};
}

// Structural scalar types accepted as C++20 non-type template parameters on templated nodes.
// std::string is not a C++20 structural type; std::size_t maps to u64 on 64-bit platforms where
// it is distinct from std::uint64_t (e.g. Apple Clang on macOS).
template <class T>
consteval ParamScalar nttp_scalar() {
    if constexpr (std::is_same_v<T, double>) return {"f64", "double"};
    if constexpr (std::is_same_v<T, float>) return {"f32", "float"};
    if constexpr (std::is_same_v<T, std::int64_t>) return {"i64", "std::int64_t"};
    if constexpr (std::is_same_v<T, std::uint64_t>) return {"u64", "std::uint64_t"};
    if constexpr (std::is_same_v<T, std::size_t>) {
        static_assert(sizeof(std::size_t) == sizeof(std::uint64_t),
                      "tapeout: std::size_t NTTP requires 64-bit std::size_t");
        return {"u64", "std::size_t"};
    }
    if constexpr (std::is_same_v<T, bool>) return {"bool", "bool"};
    return {};
}

}  // namespace tapeout::detail
