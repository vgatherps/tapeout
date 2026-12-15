#pragma once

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
    if constexpr (std::is_same_v<T, bool>) return {"bool", "bool"};
    if constexpr (std::is_same_v<T, std::string>) return {"string", "std::string"};
    return {};
}

}  // namespace tapeout::detail
